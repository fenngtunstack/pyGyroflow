"""ST-Map exporter -- per-pixel coordinate mapping export.

Generates an ST-coordinate map (undistortion lookup table) that encodes the
full stabilization transform as a pixel-to-pixel mapping.  Each output pixel's
R channel stores the normalized source X coordinate, G channel stores the
normalized source Y coordinate.  This can be consumed by external compositing
tools (Nuke, Fusion, After Effects) to reproduce the stabilization without
running the full Gyroflow pipeline.

Port of Gyroflow's ``core/stmap.rs``.

Output format follows Gyroflow convention:
  - R = source_x / width    (normalized [0, 1])
  - G = 1.0 - source_y / height  (Y-flipped for EXR coordinate system)
  - B = 0.0  (unused)
"""

from __future__ import annotations

import logging
import os
from enum import Enum
from typing import Optional, Callable

import numpy as np
from numpy.typing import NDArray

from pygyroflow.stabilization.frame_transform import FrameTransform
from pygyroflow.stabilization.compute_params import ComputeParams
from pygyroflow.stabilization.cpu_undistort import _rotate_and_distort
from pygyroflow.stabilization.distortion_models import from_name as _dm_from_name

logger = logging.getLogger(__name__)


def _remove_quietly(path: str) -> None:
    """Best-effort ``os.remove``; a file that is not there is fine too."""
    try:
        os.remove(path)
    except OSError:
        pass


# What to ask the exr encoder for, best first. The PyAV wheels' FFmpeg takes
# ``none`` and ``rle`` for this codec (the others need libraries it is not
# built with); RLE is lossless and takes a third off a 1080p map (24.9 MB →
# 16.8 MB). An encoder that rejects the option is opened without it.
_EXR_ENCODER_OPTIONS: tuple[dict | None, ...] = (
    {"compression": "rle"},
    None,
)


def _mux_exr(
    container, exr_img: NDArray[np.float32], options: dict | None = None
) -> None:
    """Encode one ST-map image into an open PyAV container as an EXR frame.

    ``gbrpf32le`` is three planes in G, B, R order. A plane row is padded
    up to ``plane.line_size``, so each plane is handed over as its own padded
    buffer rather than one packed image.
    """
    import av

    h, w = exr_img.shape[:2]
    stream = container.add_stream("exr", rate=1, options=options)
    # Through the codec context: PyAV 19 deprecates the VideoStream.width
    # & co. setters that forward to exactly these.
    context = stream.codec_context
    context.width, context.height, context.pix_fmt = w, h, "gbrpf32le"

    frame = av.VideoFrame(w, h, "gbrpf32le")
    for plane, data in zip(
        frame.planes, (exr_img[:, :, 1], exr_img[:, :, 2], exr_img[:, :, 0])
    ):
        padded = np.zeros((h, plane.line_size // 4), dtype="<f4")
        padded[:, :w] = data
        plane.update(padded.tobytes())
    frame.pts = 0

    for packet in stream.encode(frame):
        container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)


def _bgr_for_opencv(exr_img: NDArray[np.float32]) -> NDArray[np.float32]:
    """The ST-map image the way OpenCV's ``imwrite`` needs it.

    OpenCV takes a 3-channel array as B, G, R: channel 0 goes to the file's
    *blue*. The ST-map image is built in R, G, B order (the file convention),
    so handing it over as is put the x map in blue and left red at zero — a
    file with the right size that mapped every pixel to the left edge.
    """
    return np.ascontiguousarray(exr_img[:, :, ::-1])


def _with_opencv_exr(call):
    """Run *call* with OpenCV's EXR codec enabled.

    OpenCV hides the codec behind ``OPENCV_IO_ENABLE_OPENEXR`` (a
    security-motivated default-off). The flag is set just for the call and
    whatever was there before is put back.
    """
    old_val = os.environ.get("OPENCV_IO_ENABLE_OPENEXR")
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    try:
        return call()
    finally:
        if old_val is not None:
            os.environ["OPENCV_IO_ENABLE_OPENEXR"] = old_val
        else:
            os.environ.pop("OPENCV_IO_ENABLE_OPENEXR", None)


class STMapFormat(str, Enum):
    """Supported output formats for the ST-Map."""
    EXR = "exr"
    NPZ = "npz"       # NumPy compressed archive
    PNG16 = "png16"   # 16-bit PNG, R=X normalized, G=Y normalized


class STMapExporter:
    """ST-Map (Stabilization Map) exporter.

    Generates per-pixel coordinate mapping for the stabilization transform.
    Two map types are supported:

    - **Undistort map**: for each output pixel, stores the source pixel
      coordinate in the original (unstabilized) frame.  Used by GPU/CPU
      renderers to sample the input image.
    - **Distort map**: for each source pixel, stores where it maps to in
      the stabilized output frame.  Used by compositing tools to apply
      the stabilization in forward direction.

    Usage::

        exporter = STMapExporter(compute_params)
        exporter.export("undistort.exr", map_type="undistort")
        exporter.export("distort.exr", map_type="distort")
    """

    def __init__(
        self,
        params: ComputeParams,
        transform_factory: Optional[Callable[
            [ComputeParams, float, int], FrameTransform
        ]] = None,
    ):
        """Initialize the exporter with stabilization parameters.

        Args:
            params: ComputeParams snapshot with lens, gyro, and FOV data.
            transform_factory: Optional override for FrameTransform.at_timestamp.
                Defaults to FrameTransform.at_timestamp.
        """
        self._params = params
        self._transform_factory = (
            transform_factory or FrameTransform.at_timestamp
        )

    def compute_undistort_map(
        self,
        timestamp_ms: float = 0.0,
        frame: int = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> NDArray[np.float32]:
        """Compute the undistort coordinate map (output -> input).

        For each output pixel (x, y), computes the source coordinate in the
        original unstabilized frame using the stabilization transform.

        Args:
            timestamp_ms: Frame timestamp in milliseconds.
            frame: Frame index for FOV lookup.
            width: Override output width (defaults to params width).
            height: Override output height (defaults to params height).

        Returns:
            Float32 array of shape (H, W, 2) where [..., 0] is source X
            and [..., 1] is source Y in pixel coordinates.
        """
        params = self._params
        w = width or params.width
        h = height or params.height

        transform = self._transform_factory(params, timestamp_ms, frame)

        # Override dimensions to match requested output size
        transform.kernel_params.width = w
        transform.kernel_params.height = h
        transform.kernel_params.output_width = w
        transform.kernel_params.output_height = h

        kp = transform.kernel_params
        matrices = np.asarray(transform.matrices, dtype=np.float64)
        matrix_count = len(matrices)
        model = _dm_from_name(transform.distortion_model_name)

        # Output: (H, W, 2) -- source (x, y) per output pixel
        coord_map = np.zeros((h, w, 2), dtype=np.float32)

        # Full-image coordinate grids (vectorized).
        ys_grid, xs_grid = np.mgrid[0:h, 0:w].astype(np.float64)

        if matrix_count > 1:
            # Rolling shutter: trial-map with the center matrix to estimate
            # each pixel's source line, then evaluate with the per-pixel
            # matrix of that line — same semantics as the CPU renderer.
            horizontal_rs = (kp.flags & 16) == 16
            sx0, sy0, ok0 = _rotate_and_distort(
                xs_grid, ys_grid, matrices[matrix_count // 2], kp, model
            )
            est = np.rint(sx0 if horizontal_rs else sy0)
            fallback = xs_grid if horizontal_rs else ys_grid
            idx = np.clip(
                np.where(ok0, est, fallback), 0, matrix_count - 1
            ).astype(np.int64)
            src_x, src_y, valid = _rotate_and_distort(
                xs_grid, ys_grid, matrices[idx], kp, model
            )
        else:
            src_x, src_y, valid = _rotate_and_distort(
                xs_grid, ys_grid, matrices[0], kp, model
            )

        coord_map[:, :, 0] = np.where(valid, src_x, 0.0).astype(np.float32)
        coord_map[:, :, 1] = np.where(valid, src_y, 0.0).astype(np.float32)

        return coord_map

    def compute_distort_map(
        self,
        timestamp_ms: float = 0.0,
        frame: int = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> NDArray[np.float32]:
        """Compute the distort coordinate map (input -> output).

        Port of the ``dist`` half of ``generate_stmaps``
        (``stmap.rs:104-119``): for each pixel of the *input* frame, the
        full model — ``at_timestamp_for_points(..., use_fovs = True)`` +
        ``undistort_points`` at ``lens_correction_amount = 1.0`` — yields
        the stabilized-space coordinate. The old port approximated this
        with the inverse of ``matrices[0]``'s 3×3, which carries no lens,
        no per-row rolling shutter and no FOV scaling: any non-zero
        distortion produced a wrong map (gap item G-06).

        The whole grid goes through the points family in one call — it
        computes one rotation per row for rolling shutter exactly as the
        per-pixel upstream loop does, vectorised.

        Args:
            timestamp_ms: Frame timestamp in milliseconds.
            frame: Frame index for FOV lookup.
            width: Override source width (defaults to params width).
            height: Override source height (defaults to params height).

        Returns:
            Float32 array of shape (H, W, 2) where [..., 0] is output X
            and [..., 1] is output Y in pixel coordinates.
        """
        params = self._params
        w = width or params.width
        h = height or params.height

        from pygyroflow.stabilization.cpu_undistort import (
            undistort_points_with_rolling_shutter,
        )

        xs, ys = np.meshgrid(np.arange(w, dtype=np.float64),
                             np.arange(h, dtype=np.float64))
        points = np.column_stack([xs.ravel(), ys.ravel()])

        mapped = undistort_points_with_rolling_shutter(
            points, timestamp_ms, frame, params, 1.0, True,
        )
        mapped = np.asarray(mapped, dtype=np.float64).reshape(h, w, 2)

        from pygyroflow.stabilization.cpu_undistort import _POINT_FAILURE

        failure = np.isclose(mapped, _POINT_FAILURE).all(axis=-1)
        mapped[failure] = 0.0
        return mapped.astype(np.float32)

    def export(
        self,
        output_path: str,
        map_type: str = "undistort",
        fmt: Optional[str] = None,
        timestamp_ms: float = 0.0,
        frame: int = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        """Export ST-map to file.

        Args:
            output_path: Destination file path.  Format is auto-detected from
                extension (.exr, .npz, .png) unless ``fmt`` is given.
            map_type: "undistort" (output->input) or "distort" (input->output).
            fmt: Force output format ("exr", "npz", "png16").  None = auto-detect.
            timestamp_ms: Frame timestamp in milliseconds.
            frame: Frame index for FOV lookup.
            width: Override width (defaults to params dimensions).
            height: Override height (defaults to params dimensions).
        """
        # Compute coordinate map
        if map_type == "undistort":
            coord_map = self.compute_undistort_map(
                timestamp_ms, frame, width, height
            )
        elif map_type == "distort":
            coord_map = self.compute_distort_map(
                timestamp_ms, frame, width, height
            )
        else:
            raise ValueError(
                f"map_type must be 'undistort' or 'distort', got '{map_type}'"
            )

        # Determine format
        output_fmt = self._resolve_format(fmt, output_path)

        # Export
        if output_fmt == STMapFormat.EXR:
            self._write_exr(coord_map, output_path)
        elif output_fmt == STMapFormat.NPZ:
            self._write_npz(coord_map, output_path)
        elif output_fmt == STMapFormat.PNG16:
            self._write_png16(coord_map, output_path)
        else:
            raise ValueError(f"Unsupported format: {output_fmt}")

    def export_bytes(
        self,
        map_type: str = "undistort",
        fmt: str = "exr",
        timestamp_ms: float = 0.0,
        frame: int = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> bytes:
        """Export ST-map to in-memory bytes.

        Same as :meth:`export` but returns the serialized data instead of
        writing to disk.  Only supports EXR and NPZ formats.

        Args:
            map_type: "undistort" or "distort".
            fmt: "exr" or "npz".
            timestamp_ms: Frame timestamp.
            frame: Frame index.
            width: Override width.
            height: Override height.

        Returns:
            Serialized ST-map bytes.
        """
        if map_type == "undistort":
            coord_map = self.compute_undistort_map(
                timestamp_ms, frame, width, height
            )
        elif map_type == "distort":
            coord_map = self.compute_distort_map(
                timestamp_ms, frame, width, height
            )
        else:
            raise ValueError(f"Invalid map_type: {map_type}")

        output_fmt = STMapFormat(fmt)

        if output_fmt == STMapFormat.EXR:
            return self._encode_exr_bytes(coord_map)
        elif output_fmt == STMapFormat.NPZ:
            return self._encode_npz_bytes(coord_map)
        else:
            raise ValueError(f"In-memory export not supported for {output_fmt}")

    # ------------------------------------------------------------------ #
    #  Format detection                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _resolve_format(
        fmt: Optional[str], path: str
    ) -> STMapFormat:
        """Determine output format from explicit flag or file extension."""
        if fmt is not None:
            return STMapFormat(fmt.lower())

        ext = os.path.splitext(path)[1].lower()
        if ext == ".exr":
            return STMapFormat.EXR
        elif ext == ".npz":
            return STMapFormat.NPZ
        elif ext == ".png":
            return STMapFormat.PNG16
        else:
            # Default to NPZ for unknown extensions
            return STMapFormat.NPZ

    # ------------------------------------------------------------------ #
    #  EXR export (OpenCV, with PyAV as the fallback)                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_exr_image(coord_map: NDArray[np.float32]) -> NDArray[np.float32]:
        """Convert (H, W, 2) coord map to (H, W, 3) EXR image.

        Gyroflow convention:
          R = source_x / width  (normalized X)
          G = 1.0 - source_y / height  (Y-flipped, normalized)
          B = 0.0  (unused)
        """
        h, w = coord_map.shape[:2]
        exr_img = np.zeros((h, w, 3), dtype=np.float32)

        exr_img[:, :, 0] = coord_map[:, :, 0] / float(w)
        exr_img[:, :, 1] = 1.0 - coord_map[:, :, 1] / float(h)
        # B channel stays 0

        return exr_img

    def _write_exr(
        self, coord_map: NDArray[np.float32], path: str
    ) -> None:
        """Write coordinate map as an OpenEXR file.

        Two writers, the same pixels from either. OpenCV goes first: where
        its build has OpenEXR it writes ZIP, and a 1080p map comes out at
        0.2 MB against 16.8 MB for what PyAV's encoder can do (RLE at best).
        It is also the one that is missing: the opencv-python 5.x wheels are
        built without OpenEXR (``OpenEXR: NO``), and OpenCV 4's writer stays
        disabled for the rest of the process once anything in it has attempted
        an EXR write without ``OPENCV_IO_ENABLE_OPENEXR``. PyAV's FFmpeg has
        the ``exr`` codec regardless, so it stands in.
        """
        exr_img = self._build_exr_image(coord_map)

        for name, writer in (
            ("OpenCV", self._write_exr_opencv),
            ("PyAV", self._write_exr_pyav),
        ):
            try:
                writer(exr_img, path)
                return
            except Exception as exc:
                logger.debug("EXR write via %s failed: %s", name, exc)
                # A half-written file must not pass for the map.
                _remove_quietly(path)

        # Last resort: an NPZ beside the name that was asked for.
        logger.warning(
            "EXR write unavailable (neither OpenCV nor PyAV can encode EXR "
            "here). Falling back to NPZ format at: %s",
            path + ".npz",
        )
        self._write_npz(coord_map, path + ".npz")

    @staticmethod
    def _write_exr_pyav(exr_img: NDArray[np.float32], path: str) -> None:
        """Write EXR through PyAV (FFmpeg's ``exr`` encoder).

        PyAV opens the encoder at the first encode, so an option the build
        does not have only comes out there; the attempt is then thrown away
        (file included) and made again without it.
        """
        import av

        failure: Exception | None = None
        for options in _EXR_ENCODER_OPTIONS:
            try:
                with av.open(path, mode="w", format="image2") as container:
                    _mux_exr(container, exr_img, options)
                break
            except Exception as exc:
                _remove_quietly(path)
                failure = exc
        else:
            assert failure is not None
            raise failure
        logger.info("Wrote EXR ST-map: %s (%dx%d)", path, *exr_img.shape[:2])

    @staticmethod
    def _encode_exr_pyav_bytes(exr_img: NDArray[np.float32]) -> bytes:
        """Encode EXR in memory through PyAV.

        The image2 muxer names files by pattern and writes nothing to a
        stream; its pipe variant is the one for a ``BytesIO``.
        """
        import io

        import av

        failure: Exception | None = None
        for options in _EXR_ENCODER_OPTIONS:
            buffer = io.BytesIO()
            try:
                with av.open(buffer, mode="w", format="image2pipe") as container:
                    _mux_exr(container, exr_img, options)
                return buffer.getvalue()
            except Exception as exc:
                failure = exc
        assert failure is not None
        raise failure

    @staticmethod
    def _write_exr_opencv(exr_img: NDArray[np.float32], path: str) -> None:
        """Write EXR via OpenCV.

        OpenCV only does this with ``OPENCV_IO_ENABLE_OPENEXR=1`` and a build
        that has OpenEXR; see :meth:`_write_exr` for what happens otherwise.
        """
        import cv2

        success = _with_opencv_exr(lambda: cv2.imwrite(path, _bgr_for_opencv(exr_img)))
        if not success:
            raise RuntimeError("cv2.imwrite returned False for EXR")
        logger.info("Wrote EXR ST-map: %s (%dx%d)", path, *exr_img.shape[:2])

    def _encode_exr_bytes(
        self, coord_map: NDArray[np.float32]
    ) -> bytes:
        """Encode EXR to bytes — the same two writers as :meth:`_write_exr`."""
        exr_img = self._build_exr_image(coord_map)

        for name, encoder in (
            ("OpenCV", self._encode_exr_opencv_bytes),
            ("PyAV", self._encode_exr_pyav_bytes),
        ):
            try:
                return encoder(exr_img)
            except Exception as exc:
                logger.debug("EXR encoding via %s failed: %s", name, exc)
        raise RuntimeError("Neither OpenCV nor PyAV can encode EXR here")

    @staticmethod
    def _encode_exr_opencv_bytes(exr_img: NDArray[np.float32]) -> bytes:
        """Encode EXR to bytes via OpenCV's ``imencode``."""
        import cv2

        def encode():
            return cv2.imencode(".exr", _bgr_for_opencv(exr_img))

        success, buf = _with_opencv_exr(encode)
        if not success:
            raise RuntimeError("cv2.imencode failed for EXR")
        return buf.tobytes()

    # ------------------------------------------------------------------ #
    #  NPZ export                                                          #
    # ------------------------------------------------------------------ #

    def _write_npz(
        self, coord_map: NDArray[np.float32], path: str
    ) -> None:
        """Write coordinate map as NumPy compressed archive.

        Saves:
          - "coords": (H, W, 2) float32 array [source_x, source_y]
          - "metadata": structured array with width, height, map_type info
        """
        h, w = coord_map.shape[:2]
        metadata = np.array(
            [(w, h)], dtype=[("width", "i4"), ("height", "i4")]
        )

        np.savez_compressed(path, coords=coord_map, metadata=metadata)
        logger.info("Wrote NPZ ST-map: %s (%dx%d)", path, w, h)

    @staticmethod
    def _encode_npz_bytes(coord_map: NDArray[np.float32]) -> bytes:
        """Encode NPZ to in-memory bytes."""
        import io

        h, w = coord_map.shape[:2]
        metadata = np.array(
            [(w, h)], dtype=[("width", "i4"), ("height", "i4")]
        )

        buf = io.BytesIO()
        np.savez_compressed(buf, coords=coord_map, metadata=metadata)
        return buf.getvalue()

    # ------------------------------------------------------------------ #
    #  16-bit PNG export                                                   #
    # ------------------------------------------------------------------ #

    def _write_png16(
        self, coord_map: NDArray[np.float32], path: str
    ) -> None:
        """Write coordinate map as 16-bit PNG.

        Encodes normalized coordinates as 16-bit unsigned integers:
          R = uint16(source_x / width * 65535)
          G = uint16(source_y / height * 65535)
          B = 0

        Note: 16-bit PNG has limited precision (~1e-5 relative).  For
        high-precision work prefer EXR or NPZ.
        """
        import cv2

        h, w = coord_map.shape[:2]
        png_img = np.zeros((h, w, 3), dtype=np.uint16)

        # Normalize to [0, 1] then scale to 16-bit
        x_norm = np.clip(coord_map[:, :, 0] / float(w), 0.0, 1.0)
        y_norm = np.clip(coord_map[:, :, 1] / float(h), 0.0, 1.0)

        png_img[:, :, 0] = (x_norm * 65535).astype(np.uint16)
        png_img[:, :, 1] = (y_norm * 65535).astype(np.uint16)

        success = cv2.imwrite(path, png_img)
        if not success:
            raise RuntimeError(f"Failed to write PNG: {path}")

        logger.info("Wrote 16-bit PNG ST-map: %s (%dx%d)", path, w, h)
