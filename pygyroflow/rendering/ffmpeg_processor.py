"""PyAV-based video processor implementation.

Uses PyAV (Pythonic bindings for FFmpeg) for video decoding, filtering,
and encoding. Handles variable frame rate, missing audio streams, and
graceful resource cleanup.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np

from pygyroflow.types.errors import VideoIOError
from pygyroflow.rendering.video_processor import VideoProcessor, FrameCallback
from pygyroflow.rendering.audio_resampler import AudioResampler

log = logging.getLogger(__name__)

# Map from user-facing codec names to FFmpeg encoder names.
_CODEC_MAP: dict[str, str] = {
    "H.264/AVC": "libx264",
    "H.265/HEVC": "libx265",
    "ProRes": "prores_ks",
    "DNxHD": "dnxhd",
    "AV1": "libaom-av1",
    "VP9": "libvpx-vp9",
    "MPEG-4": "mpeg4",
}

# AV1 encoders, in preference order: libaom-av1 is the reference encoder but
# many FFmpeg builds ship only SVT-AV1. Resolved at open time.
_AV1_ENCODERS = ("libaom-av1", "libsvtav1")

# Default codec when an unknown name is given.
_DEFAULT_CODEC = "libx265"

# Still-image sequence output. The value is (encoder, pixel format); the
# muxer is FFmpeg's image2, which writes one file per frame using the
# "%0Nd" pattern in the output path. Audio does not apply.
_SEQUENCE_CODECS: dict[str, tuple[str, str]] = {
    "PNG Sequence": ("png", "rgb24"),
    "EXR Sequence": ("exr", "gbrpf32le"),
}

# Container format per output extension, for the atomic-write tmp file whose
# own ".tmp" suffix hides the real one from FFmpeg's format guessing.
_FORMAT_FOR_SUFFIX: dict[str, str] = {
    ".mp4": "mp4",
    ".mov": "mov",
    ".mkv": "matroska",
    ".webm": "webm",
    ".avi": "avi",
    ".m4v": "mp4",
    ".mpg": "mpeg",
    ".mpeg": "mpeg",
    ".ts": "mpegts",
}

# Pixel format per encoder.  Encoders are not interchangeable here: prores_ks
# only accepts 10-bit 4:2:2 (yuv422p10le), and hardcoding yuv420p for every
# codec makes avcodec_open2 fail with EINVAL.  The 8-bit encoders are happy
# with yuv420p.
_PIX_FMT_MAP: dict[str, str] = {
    "libx264": "yuv420p",
    "libx265": "yuv420p",
    "prores_ks": "yuv422p10le",
    "dnxhd": "yuv422p",
    "libaom-av1": "yuv420p",
    "libsvtav1": "yuv420p",
    "libvpx-vp9": "yuv420p",
    "mpeg4": "yuv420p",
}

# 10-bit variants for sources above 8 bits (C-02): a >8-bit source is carried
# through stabilization as uint16 and must not be quantized back down by the
# output stage. Codecs without a 10-bit format (dnxhd 8-bit, mpeg4) keep
# their 8-bit entry — the depth is lost at the encoder, as upstream does.
_PIX_FMT_MAP_10: dict[str, str] = {
    "libx264": "yuv420p10le",
    "libx265": "yuv420p10le",
    "libaom-av1": "yuv420p10le",
    "libsvtav1": "yuv420p10le",
    "libvpx-vp9": "yuv420p10le",
    "prores_ks": "yuv422p10le",
}

# Chroma subsample factors (sx, sy) for the planar 10-bit outputs — the
# 10-bit encode path builds frames plane-by-plane (see
# _rgb16_to_yuv_planes) and needs the chroma geometry per format.
_YUV10_SUBSAMPLE: dict[str, tuple[int, int]] = {
    "yuv420p10le": (2, 2),
    "yuv422p10le": (2, 1),
    "yuv444p10le": (1, 1),
}


def _rgb16_to_yuv_planes(
    img: np.ndarray, pix_fmt: str, matrix: str = "709"
) -> "av.VideoFrame":
    """Stabilized uint16 RGB → a planar 10-bit VideoFrame.

    Measured on this ffmpeg build (libswscale 9.1.100), the implicit
    rgb48le → yuv420p10le conversion collapses 58 luma levels to 9 — the
    depth the whole 10-bit chain preserves would be lost in the last step.
    So the 10-bit path converts via the ported pixel_formats matrix
    (limited range) and writes the planes directly, bypassing swscale.
    *matrix* selects the derivation constants ("709" or "2020") and must
    match the source's color tags.
    """
    import av

    h, w = img.shape[:2]
    if h % 2 or w % 2:
        img = img[: h - h % 2, : w - w % 2]
        h, w = img.shape[:2]

    from pygyroflow.stabilization.pixel_formats import rgb_to_yuv

    v = img.astype(np.float64) / 65535.0
    alpha = np.ones((h, w, 1))
    yuv = rgb_to_yuv(np.concatenate([v, alpha], axis=2), True, matrix=matrix)
    # 10-bit MPEG limited range: Y 64..940, UV 64..960.
    y = np.rint(yuv[..., 0] * 876.0 + 64.0).clip(0, 1023).astype(np.uint16)
    u = np.rint(yuv[..., 1] * 896.0 + 64.0).clip(0, 1023).astype(np.uint16)
    v_plane = np.rint(yuv[..., 2] * 896.0 + 64.0).clip(0, 1023).astype(np.uint16)

    sx, sy = _YUV10_SUBSAMPLE.get(pix_fmt, (2, 2))
    ch = h // sy
    cw = w // sx
    if sx > 1 or sy > 1:
        # 2x2 (or 2x1) box average via reshape-mean — even dims guaranteed.
        u = u[: sy * ch, : sx * cw].reshape(ch, sy, cw, sx).mean(axis=(1, 3))
        v_plane = v_plane[: sy * ch, : sx * cw].reshape(ch, sy, cw, sx).mean(axis=(1, 3))
    u = u.astype(np.uint16)
    v_plane = v_plane.astype(np.uint16)

    out = av.VideoFrame(w, h, pix_fmt)
    out.planes[0].update(np.ascontiguousarray(y).tobytes())
    out.planes[1].update(np.ascontiguousarray(u).tobytes())
    out.planes[2].update(np.ascontiguousarray(v_plane).tobytes())
    return out

# ProRes needs an explicit profile: prores_ks defaults to "proxy" (0), which
# is a quarter-resolution mezzanine — the wrong thing to hand someone who
# asked for ProRes output.  3 = HQ.
_ENCODER_PROFILE: dict[str, int] = {"prores_ks": 3}

# DNxHD refuses to open without an explicit bit rate (and only accepts
# specific bitrate/resolution/fps combos — 36 Mb/s is the canonical 8-bit
# 4:2:2 1080p entry). When the user gave no bitrate, this default applies.
_ENCODER_DEFAULT_BITRATE: dict[str, int] = {"dnxhd": 36_000_000}

# Encoders that accept an x264-family "preset" (encode speed vs. compression)
# and "crf" (constant-quality rate control) as private options at
# avcodec_open2. Feeding either to an encoder without that option fails the
# open with AVERROR_OPTION_NOT_FOUND, so unsupported codecs drop the knob
# with a warning instead of failing the render.
_ENCODER_PRESET_CODECS = {"libx264", "libx264rgb", "libx265", "libsvtav1"}
_ENCODER_CRF_CODECS = {"libx264", "libx264rgb", "libx265", "libsvtav1", "libaom-av1"}


def _encoder_available(name: str) -> bool:
    import av  # lazily imported by this module

    try:
        av.codec.Codec(name, "w")
        return True
    except Exception:
        return False


def _put_unless_failed(q, item, failed: list, stop=None) -> bool:
    """Put *item* on *q*, giving up if the consumer has died or *stop* is set.

    The queues are bounded, so a plain ``put`` blocks forever once one fills
    — and it fills for good as soon as the consumer exits.  Poll instead: the
    moment the pipeline is aborting the producer has to stop, not wait.
    """
    import queue

    while not failed and not (stop is not None and stop.is_set()):
        try:
            q.put(item, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False


def _drain(q) -> None:
    """Discard everything currently queued."""
    import queue

    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            return


def normalise_ranges(
    ranges: list[tuple[float, float]] | None,
    duration_ms: float,
) -> list[tuple[float | None, float | None]]:
    """Trim fractions -> per-range ``(start_ms|None, end_ms|None)``.

    Upstream's ``render`` does exactly this (rendering/mod.rs): a range that
    starts at 0 becomes ``None`` (no seek needed) and one that ends at 1.0
    becomes ``None`` (no cut needed). The distinction matters downstream —
    ``None`` means "to the end of the clip", not "to 0".
    """
    if not ranges:
        return []
    out: list[tuple[float | None, float | None]] = []
    for start, end in ranges:
        out.append(
            (
                start * duration_ms if start > 0.0 else None,
                end * duration_ms if end < 1.0 else None,
            )
        )
    return out


def split_range_ms(
    ranges: list[tuple[float, float]],
    duration_ms: float,
) -> list[tuple[float, float]]:
    """Same as :func:`normalise_ranges` but keeping both bounds concrete.

    Used where a range has to be named and measured (per-range exports), so
    the ``None`` shortcut is not available.
    """
    return [(start * duration_ms, end * duration_ms) for start, end in ranges]


class FrameRateControl:
    """How many output frames each input frame produces.

    Port of upstream's ``rate_control`` in the ``is_speed_changed`` branch of
    ``rendering/mod.rs``. It is how ``video_speed`` reaches the output at all:
    a speed above 1 drops frames (the clip plays faster, and stays the same
    duration at the same nominal fps), below 1 duplicates them (slow motion).

    The arithmetic is upstream's, including its phase: the first input frame
    of a speed-changed render is always dropped, because ``ramped`` starts at
    0 and the gate is ``ramped < final + interval/2``. That is a choice of
    *which* frames survive, not of how many.

    ``speed`` is a float, or a callable ``timestamp_ms -> float`` for a
    keyframed speed. ``None`` disables the whole thing.
    """

    def __init__(self, fps: float, speed=None) -> None:
        self._speed = speed
        self._interval_us = int(round(1_000_000.0 / fps)) if fps > 0 else 33_333
        self._prev_real_us = 0.0
        self._ramped_us = 0.0
        self._final_us = 0.0

    @property
    def active(self) -> bool:
        return self._speed is not None

    def repeats(self, timestamp_ms: float) -> int:
        """Output copies for the frame at *timestamp_ms*; 0 means drop it."""
        if self._speed is None:
            return 1
        speed = self._speed(timestamp_ms) if callable(self._speed) else self._speed
        if not speed or speed <= 0.0:
            speed = 1.0

        real_us = timestamp_ms * 1000.0
        current_us = (real_us - self._prev_real_us) / speed
        self._ramped_us += current_us
        self._prev_real_us = real_us

        # interval/2 because the frame we want sits in the middle of its
        # output slot, not at the end of it (upstream's comment).
        if self._ramped_us < self._final_us + self._interval_us / 2.0:
            return 0

        repeats = 1
        if current_us / self._interval_us >= 1.5:
            repeats = max(1, int(round(current_us / self._interval_us)))
        self._final_us += self._interval_us * repeats
        return repeats


def output_path_for_range(path: str, index: int) -> str:
    """``out.mp4`` -> ``out-002.mp4`` for the *index*-th trim range (1-based).

    Upstream inserts ``-{:0>3}`` before the last dot when exporting ranges
    separately (rendering/mod.rs).
    """
    import os

    folder, name = os.path.split(path)
    stem, dot, extension = name.rpartition(".")
    if not dot:
        return f"{name}-{index + 1:03d}"
    return os.path.join(folder, f"{stem}-{index + 1:03d}.{extension}")


class FfmpegProcessor(VideoProcessor):
    """Video processor backed by PyAV (FFmpeg).

    Typical usage::

        proc = FfmpegProcessor()
        info = proc.open_input("input.mp4")
        proc.create_output("output.mp4", info["width"], info["height"], info["fps"])
        proc.process_frames(my_stabilize_callback)
        proc.close()
    """

    def __init__(self) -> None:
        self._input_container: object | None = None
        self._output_container: object | None = None
        self._input_stream: object | None = None
        self._output_stream: object | None = None
        self._input_info: dict | None = None
        self._image_sequence = None
        self._frame_index: int = 0
        self._audio_pairs: list = []
        self._output_codec_name: str | None = None
        self._output_is_sequence: bool = False
        # (tmp_path, final_path) while a video output awaits its atomic
        # rename in close(); None for sequence outputs and before any
        # output exists.
        self._pending_rename: tuple[str, str] | None = None

    # ------------------------------------------------------------------
    # VideoProcessor interface
    # ------------------------------------------------------------------

    @property
    def input_info(self) -> dict | None:
        return self._input_info

    def open_input(self, path: str, fps: float | None = None) -> dict:
        """Open an input video (or image sequence) and return its metadata.

        *path* may be an image sequence — a directory, a printf pattern like
        ``shots/frame_%04d.exr``, or a single frame.  FFmpeg's image2 demuxer
        takes those as a pattern plus ``start_number``/``framerate`` options,
        so the sequence is resolved to that form here and *fps* supplies the
        rate (sequences have none of their own).
        """
        try:
            import av  # type: ignore[import-untyped]
        except ImportError as exc:
            raise VideoIOError(
                "PyAV is required for video I/O. Install with: pip install av"
            ) from exc

        from pygyroflow.rendering.image_sequence import (
            format_options,
            looks_like_image_sequence,
            resolve_image_sequence,
        )

        sequence = resolve_image_sequence(path) if looks_like_image_sequence(path) else None
        self._image_sequence = sequence

        try:
            if sequence is not None:
                self._input_container = av.open(
                    sequence.pattern,
                    format="image2" if sequence.is_sequence else None,
                    options=format_options(sequence, fps),
                )
            else:
                self._input_container = av.open(path)
        except av.error.InvalidDataError as exc:
            raise VideoIOError(f"Cannot open video file: {path}") from exc

        video_streams = self._input_container.streams.video
        if not video_streams:
            self._input_container.close()
            raise VideoIOError(f"No video stream found in: {path}")

        self._input_stream = video_streams[0]
        self._input_stream.thread_type = "AUTO"

        # Source bit depth (C-02): >8-bit sources are carried through
        # stabilization as uint16 (rgb48le) instead of being quantized to
        # 8-bit at decode, and the output stage picks a 10-bit pixel format
        # so the depth survives to the file.
        try:
            bits = max(
                (comp.bits for comp in self._input_stream.format.components),
                default=8,
            )
        except Exception:
            bits = 8
        self._input_high_bitdepth = bits > 8

        # Source color tags: DJI 10-bit (D-Log M / HLG) is BT.2020-tagged —
        # the encode-back must use the same matrix and the output file must
        # carry the tags, or editors read the render with shifted chroma.
        # Values are ffmpeg AVColor* ints; 2 = UNSPECIFIED.
        try:
            cc = self._input_stream.codec_context
            self._input_color = {
                "primaries": cc.color_primaries,
                "trc": cc.color_trc,
                "matrix": cc.colorspace,
            }
        except Exception:
            self._input_color = None

        # Compute fps safely -- some containers report None.
        fps = 30.0
        if self._input_stream.average_rate is not None:
            fps = float(self._input_stream.average_rate)
        elif self._input_stream.framerate is not None:
            fps = float(self._input_stream.framerate)

        # Duration in milliseconds.
        duration_ms = 0.0
        if self._input_stream.duration is not None:
            tb = float(self._input_stream.time_base)
            duration_ms = float(self._input_stream.duration) * tb * 1000.0
        elif self._input_container.duration is not None:
            duration_ms = float(self._input_container.duration) / 1000.0

        frame_count = self._input_stream.frames or 0
        if sequence is not None:
            # image2 reports no frame count; the files on disk are the truth.
            frame_count = sequence.frame_count
            if duration_ms <= 0 and fps > 0:
                duration_ms = frame_count / fps * 1000.0

        info = {
            "width": self._input_stream.width,
            "height": self._input_stream.height,
            "fps": fps,
            "frames": frame_count,
            "duration": duration_ms,
            "codec": (
                self._input_stream.codec_context.name
                if self._input_stream.codec_context
                else "unknown"
            ),
        }
        self._input_info = info
        self._frame_index = 0
        return info

    def _yuv_matrix(self) -> str:
        """RGB→YUV matrix for the encode-back, from the source's tags.

        BT.2020 (matrix 9 = ncl, 10 = cl, or bt2020 primaries with an
        unspecified matrix — the modern-player guess) selects the 2020
        constants; everything else stays 709, ffmpeg's own default for
        untagged HD+ content.
        """
        color = getattr(self, "_input_color", None) or {}
        matrix = color.get("matrix")
        if matrix in (9, 10):
            return "2020"
        if color.get("primaries") == 9:
            return "2020"
        return "709"

    def create_output(
        self,
        path: str,
        width: int,
        height: int,
        fps: float,
        codec: str = "H.265/HEVC",
        bitrate: float = 0.0,
        encoder_preset: str = "",
        crf: float = 0.0,
    ) -> None:
        """Set up the output encoder.

        Video outputs are written to ``<path>.tmp`` and renamed into place
        on :meth:`close` (upstream ``rendering/mod.rs`` does the same): a
        crash mid-render then leaves either nothing or a complete file,
        never a truncated half-video — and a re-run over an existing good
        file cannot destroy it. Sequence (image2) outputs skip this: their
        per-frame files are already granular.

        ``encoder_preset`` (x264-family encode-speed preset, e.g. "fast")
        and ``crf`` (constant-quality rate control, >0 enables) are passed
        through to encoders that accept them and dropped with a warning on
        the rest. CRF replaces the bit-rate target entirely — requesting
        both would leave some encoders in ABR — so an explicit bit rate is
        ignored while CRF is active.
        """
        self._final_output_path = path
        import av  # type: ignore[import-untyped]

        if self._input_container is None:
            raise VideoIOError("No input is open; call open_input() first")

        sequence = _SEQUENCE_CODECS.get(codec)
        self._output_is_sequence = sequence is not None
        from fractions import Fraction
        fps_frac = Fraction(fps).limit_denominator(100000)

        if sequence is not None:
            codec_name, pix_fmt = sequence
            if "%" not in path:
                raise VideoIOError(
                    f"{codec} output needs a printf pattern in the output "
                    f"path (e.g. 'frames/out_%05d.png'), got: {path}"
                )
        else:
            codec_name = _CODEC_MAP.get(codec, _DEFAULT_CODEC)
            if codec_name == "libaom-av1" and not _encoder_available("libaom-av1"):
                # AV1 fallback: reference encoder missing in this build → SVT
                codec_name = next(
                    (e for e in _AV1_ENCODERS if _encoder_available(e)),
                    codec_name,
                )
            pix_fmt = _PIX_FMT_MAP.get(codec_name, "yuv420p")
            if self._input_high_bitdepth:
                pix_fmt = _PIX_FMT_MAP_10.get(codec_name, pix_fmt)

        self._output_codec_name = codec_name
        write_path = path
        container_format = "image2" if sequence is not None else None
        if sequence is None:
            # Atomic video writes: encode into <path>.tmp, rename in
            # close(). The .tmp suffix hides the real extension, so the
            # container format must be named explicitly.
            suffix_format = _FORMAT_FOR_SUFFIX.get(
                os.path.splitext(path)[1].lower()
            )
            if suffix_format is not None:
                write_path = path + ".tmp"
                container_format = suffix_format
                self._pending_rename = (write_path, path)
            else:
                # Unknown extension: write directly rather than guess.
                log.warning(
                    "Unknown output extension %r; writing %s directly "
                    "(no atomic rename)", os.path.splitext(path)[1], path,
                )
                self._pending_rename = None
        else:
            self._pending_rename = None
        self._output_container = av.open(
            write_path, mode="w", format=container_format
        )
        # Carry the input's container metadata over (upstream copies it in
        # rendering): the rotation tag survives a re-encode, players pick
        # up title/creation data.
        if sequence is None and self._input_container is not None:
            try:
                for key, value in (self._input_container.metadata or {}).items():
                    if isinstance(value, str):
                        self._output_container.metadata[key] = value
            except Exception:
                log.debug("Could not copy container metadata", exc_info=True)
            # Timecode lives on a stream, not the container, for most
            # camera files: fall back to the first stream that carries one
            # when global metadata doesn't (upstream ffmpeg_processor.rs:292-296).
            try:
                if not self._output_container.metadata.get("timecode"):
                    for stream in self._input_container.streams:
                        tc = (stream.metadata or {}).get("timecode")
                        if tc:
                            self._output_container.metadata["timecode"] = tc
                            break
            except Exception:
                log.debug("Could not copy stream timecode", exc_info=True)
        # Encoder speed/quality knobs: preset passthrough and CRF rate
        # control, dropped with a warning on encoders that have no such
        # private option (avcodec_open2 would reject the whole open).
        codec_options: dict[str, str] = {}
        crf_active = False
        if crf > 0:
            if codec_name in _ENCODER_CRF_CODECS:
                codec_options["crf"] = str(int(crf))
                crf_active = True
                if bitrate > 0:
                    log.warning(
                        "crf=%g given; ignoring bitrate=%g (CRF is a "
                        "constant-quality mode)", crf, bitrate,
                    )
            else:
                log.warning(
                    "%s has no CRF option; ignoring crf=%g", codec_name, crf
                )
        if encoder_preset:
            if codec_name in _ENCODER_PRESET_CODECS:
                codec_options["preset"] = encoder_preset
            else:
                log.warning(
                    "%s has no preset option; ignoring preset=%r",
                    codec_name, encoder_preset,
                )

        self._output_stream = self._output_container.add_stream(
            codec_name, rate=fps_frac, options=codec_options or None
        )
        self._output_stream.width = width
        self._output_stream.height = height
        self._output_stream.pix_fmt = pix_fmt

        profile = _ENCODER_PROFILE.get(codec_name) if sequence is None else None
        if profile is not None:
            try:
                self._output_stream.codec_context.profile = profile
            except Exception:
                log.warning(
                    "Encoder %s accepted no profile %d; using its default",
                    codec_name, profile,
                )

        # Color tag propagation: a BT.2020 D-Log M render read as 709 by
        # the next editor shifts chroma, so real source tags flow to the
        # output's VUI. UNSPECIFIED (2) is not propagated — writing it
        # would be inventing metadata the source never had.
        if sequence is None:
            color = getattr(self, "_input_color", None) or {}
            cc = self._output_stream.codec_context
            try:
                if color.get("primaries") not in (None, 2):
                    cc.color_primaries = color["primaries"]
                if color.get("trc") not in (None, 2):
                    cc.color_trc = color["trc"]
                if color.get("matrix") not in (None, 2):
                    cc.colorspace = color["matrix"]
            except Exception:
                log.warning("Could not propagate color tags", exc_info=True)

        if crf_active:
            # Constant-quality mode: no bit-rate target alongside CRF.
            pass
        elif bitrate > 0:
            self._output_stream.bit_rate = int(bitrate * 1_000_000)
        elif codec_name in _ENCODER_DEFAULT_BITRATE:
            self._output_stream.bit_rate = _ENCODER_DEFAULT_BITRATE[codec_name]

    def prepare_audio(self) -> None:
        """Add output audio streams mirroring the input's audio streams.

        Must run before any packet is muxed (i.e. before ``process_frames``):
        the container header is written on the first mux, and streams added
        afterwards get a zero time base and cannot be muxed
        (``ValueError: Cannot rebase to zero time``).
        The actual audio packets are moved later by :meth:`copy_audio`.
        """
        if self._input_container is None or self._output_container is None:
            raise VideoIOError("Both input and output must be opened first")
        if self._output_is_sequence:
            # image2 has no audio stream to attach.
            return

        from pygyroflow.rendering.audio_resampler import prepare_audio_streams

        self._audio_pairs = prepare_audio_streams(
            self._input_container, self._output_container
        )

    def process_frames(
        self,
        callback: FrameCallback,
        ranges_ms: list[tuple[float | None, float | None]] | None = None,
        speed=None,
        progress_callback=None,
    ) -> None:
        """Decode all frames, apply *callback*, encode to output.

        The input decoder is explicitly flushed after the demux loop: with
        multi-threaded decode (``thread_type="AUTO"``) the decoder buffers
        up to ~thread-count frames that only come out on flush. The demux
        loop's ``dts is None`` packets are container flush markers and are
        skipped, so without this the trailing frames would be lost
        (~11 frames on a 438-frame GoPro clip).

        *ranges_ms* selects the parts of the clip to keep, in the shape
        :func:`normalise_ranges` returns. Frames outside every range are
        dropped and the survivors are written back-to-back, so the output has
        no gap where a range was cut out — the same thing upstream's
        ``ranges_ms`` does in ffmpeg_processor.rs (it seeks to each range's
        start and rebases the output timestamps).

        The callback still receives each kept frame's *original* timestamp
        and *original* index. That is deliberate: the stabilization transform
        for a frame has to come from where it sat in the source timeline, not
        from its position in the trimmed output.

        *speed* turns on :class:`FrameRateControl` — a float, or a callable
        ``timestamp_ms -> float`` for a keyframed speed. Frames it drops are
        never handed to the callback; frames it duplicates are handed over
        once and written out several times.
        """
        import av  # type: ignore[import-untyped]

        if self._input_container is None or self._output_container is None:
            raise VideoIOError("Both input and output must be opened first")

        self._frame_index = 0
        in_info = self._input_info or {}
        tb = float(self._input_stream.time_base)
        fallback_fps = in_info.get("fps", 30.0)

        def to_item(frame: av.VideoFrame, seq: int):
            # >8-bit sources travel as uint16 (rgb48le): stabilizing in
            # 8-bit would throw away the very depth the camera recorded
            # (C-02). PyAV reformats once per frame; swscale handles it.
            if self._input_high_bitdepth:
                img = frame.reformat(format="rgb48le").to_ndarray()
            else:
                img = frame.to_ndarray(format="rgb24")
            timestamp_ms = (
                float(frame.pts) * tb * 1000.0
                if frame.pts is not None
                else seq * (1000.0 / fallback_fps)
            )
            return img, timestamp_ms, seq

        ranges = list(ranges_ms or [])
        range_idx = 0
        skipped = 0
        rate_control = FrameRateControl(fallback_fps, speed)

        # A frame-count estimate for progress reporting: the decoder's
        # duration at the container fps. VFR clips and trim ranges make the
        # true count unknowable up front; the callback clamps to 1.0.
        # ``info["duration"]`` is in milliseconds (see open_input); taken
        # for seconds it made the estimate 1000x too large, so the fraction
        # never passed 0.1% — here, in --stdout-progress, and in the render
        # queue's progress, which passes it through unchanged.
        duration_ms = float(in_info.get("duration") or 0.0)
        estimated_total = int(duration_ms / 1000.0 * fallback_fps) if duration_ms else 0

        # Three-stage pipeline: decode thread -> stabilize (this thread) ->
        # encode thread. Both C stages release the GIL (PyAV / numpy /
        # x264), so they overlap with the Python-heavy stabilize stage.
        import queue
        import threading

        decode_q: "queue.Queue" = queue.Queue(maxsize=6)
        encode_q: "queue.Queue" = queue.Queue(maxsize=6)
        _DONE = object()

        # Set when the main loop gives up (encode failure, callback error).
        # Without it the decode thread keeps filling a queue nobody drains,
        # blocks forever on its own put, and the join below burns its full
        # timeout — 120 s of hang for a failure that was already known.
        stop = threading.Event()

        # Failures from either worker thread, read by the main loop.
        fail: list[BaseException] = []

        def decode_loop():
            seq = 0
            aborted = False
            try:
                for packet in self._input_container.demux(self._input_stream):
                    if stop.is_set():
                        aborted = True
                        break
                    if packet.dts is None:
                        continue
                    for frame in packet.decode():
                        if not _put_unless_failed(
                            decode_q, to_item(frame, seq), fail, stop
                        ):
                            aborted = True
                            return
                        seq += 1
                if not aborted:
                    # Flush the threaded decoder (trailing buffered frames).
                    for frame in self._input_stream.decode():
                        if not _put_unless_failed(
                            decode_q, to_item(frame, seq), fail, stop
                        ):
                            aborted = True
                            return
                        seq += 1
            except Exception as exc:  # surfaced to the main loop
                fail.append(exc)
                aborted = True
            finally:
                if aborted:
                    # The main loop is gone or going: drop what is queued so
                    # this put cannot block. On the normal path the queue
                    # still holds frames the main loop has not read yet —
                    # draining there would silently lose the tail.
                    _drain(decode_q)
                decode_q.put(_DONE)

        # Encoder failures (a bad pix_fmt, an unavailable encoder) happen on
        # the FIRST encode call inside this thread, not at add_stream. An
        # exception here used to die silently as "Exception in thread
        # pgf-encode": the main loop never saw it, so render() returned
        # normally, the CLI printed "Done: <path>", and no file existed.
        def encode_loop():
            try:
                while True:
                    item = encode_q.get()
                    if item is _DONE or isinstance(item, BaseException):
                        return
                    if item.dtype == np.uint16:
                        out_pix = self._output_stream.pix_fmt
                        if out_pix in _YUV10_SUBSAMPLE:
                            # 10-bit planar output: convert via the ported
                            # matrix (source's — 2020 for D-Log M / HLG) and
                            # write planes directly — the implicit rgb48le
                            # reformat loses most of the depth this chain
                            # just preserved.
                            out_frame = _rgb16_to_yuv_planes(
                                item, out_pix, self._yuv_matrix()
                            )
                        else:
                            out_frame = av.VideoFrame.from_ndarray(
                                item, format="rgb48le"
                            )
                    else:
                        out_frame = av.VideoFrame.from_ndarray(
                            item, format="rgb24"
                        )
                    for pkt in self._output_stream.encode(out_frame):
                        self._output_container.mux(pkt)
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                fail.append(exc)

        decoder = threading.Thread(target=decode_loop, name="pgf-decode", daemon=True)
        encoder = threading.Thread(target=encode_loop, name="pgf-encode", daemon=True)
        decoder.start()
        encoder.start()

        pipeline_error: BaseException | None = None
        try:
            while True:
                item = decode_q.get()
                if item is _DONE:
                    break
                if isinstance(item, Exception):
                    pipeline_error = item
                    break
                img, timestamp_ms, input_index = item
                if ranges:
                    # Retire every range this frame is already past, then
                    # decide against the one that is left.
                    while range_idx < len(ranges):
                        _, end = ranges[range_idx]
                        if end is not None and timestamp_ms > end:
                            range_idx += 1
                            continue
                        break
                    if range_idx >= len(ranges):
                        # Past the last range: nothing further can be kept,
                        # so stop decoding the tail. `stop` in finally
                        # unblocks the decode thread.
                        break
                    start, _ = ranges[range_idx]
                    if start is not None and timestamp_ms < start:
                        skipped += 1
                        continue
                repeats = rate_control.repeats(timestamp_ms)
                if repeats == 0:
                    skipped += 1
                    continue
                processed = callback(img, timestamp_ms, input_index)
                # Cast for encoding. uint16 stays uint16 — the 10-bit chain
                # (C-02) delivers uint16 frames and the encode loop picks
                # the frame format from the array dtype; forcing uint8 here
                # quantized every >8-bit render to flat white (clip to 255
                # → 255<<8 on readback). Float frames keep their historical
                # uint8 landing (EXR sequence output quantized the same way
                # before 10-bit support existed).
                if processed.dtype != np.uint8 and processed.dtype != np.uint16:
                    processed = np.clip(processed, 0, 255).astype(np.uint8)
                # A duplicate is the same array written again, which is what
                # upstream's repeat_times does — the encoder reads it once per
                # copy and nothing mutates it in between.
                failed = False
                for _ in range(repeats):
                    if not _put_unless_failed(encode_q, processed, fail):
                        # The encode side has recorded its failure. Just
                        # stop; it is reported as a VideoIOError after the
                        # workers are joined. Raising it here, raw, made the
                        # exception type depend on timing: when the decode
                        # thread saw the failure first, the loop ended on
                        # _DONE and raised the VideoIOError; when a slow
                        # stabilize step let this hand-over see it first, the
                        # caller got av.error.ArgumentError.
                        failed = True
                        break
                if failed:
                    break
                self._frame_index += repeats
                if progress_callback is not None and estimated_total > 0:
                    progress_callback(
                        min(1.0, self._frame_index / estimated_total)
                    )
        except BaseException as exc:
            pipeline_error = exc
            raise
        finally:
            stop.set()
            _drain(decode_q)  # unblock a decode thread parked on a full queue
            # Always release the encoder, even on stabilize errors. When the
            # encoder already died its queue can be full and the final put
            # would block forever, so drain it first.
            if pipeline_error is not None or fail:
                _drain(encode_q)
            encode_q.put(pipeline_error if pipeline_error is not None else _DONE)
            encoder.join(timeout=30.0)
            decoder.join(timeout=30.0)

        if pipeline_error is not None:
            raise pipeline_error

        if fail and not isinstance(fail[0], Exception):
            raise fail[0]

        if fail:
            raise VideoIOError(
                f"Encoder '{self._output_codec_name}' failed after "
                f"{self._frame_index} frame(s): {fail[0]}"
            ) from fail[0]

        log.info("Processed %d frames", self._frame_index)
        if skipped:
            detail = f"{len(ranges)} range(s)" if ranges else "video speed"
            log.info(
                "Dropped %d of %d decoded frame(s) (%s)",
                skipped, skipped + self._frame_index, detail,
            )

    def copy_audio(
        self,
        ranges_ms: list[tuple[float | None, float | None]] | None = None,
    ) -> None:
        """Mux audio packets into the streams added by ``prepare_audio``.

        Call after ``process_frames`` and before ``close``: the video demux
        only consumes video-stream packets, so audio packets are still
        unread when this runs. Direct stream copy is used when the output
        container supports the input codec, with an AAC re-encode fallback.

        *ranges_ms* must be the same trim used by :meth:`process_frames`, or
        the audio would keep the parts the video dropped.
        """
        if self._input_container is None or self._output_container is None:
            raise VideoIOError("Both input and output must be opened first")
        if not self._audio_pairs:
            return

        from pygyroflow.rendering.audio_resampler import mux_audio

        mux_audio(
            self._input_container,
            self._output_container,
            self._audio_pairs,
            ranges_ms=ranges_ms,
        )
        self._audio_pairs = []

    def close(self) -> None:
        """Flush the encoder and close containers."""
        try:
            import av  # type: ignore[import-untyped]  # noqa: F401
        except ImportError:
            # Nothing to clean up if PyAV was never used. The import is a
            # feature probe: close() itself only touches containers that
            # open_* created, which require PyAV to exist.
            self._output_container = None
            self._input_container = None
            self._output_stream = None
            self._input_stream = None
            return

        if self._output_container is not None and self._output_stream is not None:
            try:
                for pkt in self._output_stream.encode():
                    self._output_container.mux(pkt)
            except Exception:
                log.warning("Error flushing encoder", exc_info=True)

            try:
                self._output_container.close()
            except Exception:
                log.warning("Error closing output container", exc_info=True)

            # The atomic publish: only a fully flushed, closed container
            # gets renamed onto the final path. A failed flush leaves the
            # .tmp behind (garbage, but visibly so) instead of a truncated
            # file wearing the output's name.
            if self._pending_rename is not None:
                tmp_path, final_path = self._pending_rename
                self._pending_rename = None
                import os

                try:
                    if os.path.exists(tmp_path):
                        os.replace(tmp_path, final_path)
                except OSError:
                    log.error(
                        "Failed to publish %s (left at %s)",
                        final_path, tmp_path, exc_info=True,
                    )

        if self._input_container is not None:
            try:
                self._input_container.close()
            except Exception:
                log.warning("Error closing input container", exc_info=True)

        self._output_container = None
        self._input_container = None
        self._output_stream = None
        self._input_stream = None
