"""Color pipeline: matrix selection + tag propagation for the 10-bit chain.

DJI's 10-bit workflows (D-Log M / HLG on Action / Pocket) are BT.2020-
container-tagged. Encoding them back through the 709 matrix shifts chroma,
and dropping the tags makes every downstream editor misread the render.
This pins: the 2020 constants, the tag-driven matrix selection, the VUI
propagation, and an end-to-end tags-survive-a-render check.
"""

from __future__ import annotations

import fractions

import numpy as np
import pytest


def _write_tagged_10bit(path, primaries=9, trc=16, matrix=9, frames=6, size=64):
    """A 10-bit clip with BT.2020/PQ tags (HDR10-style) — or untagged when
    primaries=2."""
    import av

    from pygyroflow.rendering.ffmpeg_processor import _rgb16_to_yuv_planes

    c = av.open(str(path), mode="w")
    s = c.add_stream("libx264", rate=30, options={"crf": "16"})
    s.width, s.height, s.pix_fmt = size, size, "yuv420p10le"
    cc = s.codec_context
    if primaries != 2:
        cc.color_primaries = primaries
    if trc != 2:
        cc.color_trc = trc
    if matrix != 2:
        cc.colorspace = matrix
    yy, xx = np.mgrid[0:size, 0:size]
    base = (600 + (xx + yy) * (400 // (2 * size - 2))).astype(np.uint16) * 64
    for i in range(frames):
        img = np.repeat(
            np.clip(base + i * 512, 0, 65535)[..., None], 3, axis=2
        )
        frame = _rgb16_to_yuv_planes(img, "yuv420p10le", matrix="2020")
        frame.pts = i
        frame.time_base = fractions.Fraction(1, 30)
        for pkt in s.encode(frame):
            c.mux(pkt)
    for pkt in s.encode(None):
        c.mux(pkt)
    c.close()


class TestMatrixConstants:
    def test_2020_constants_match_itu(self):
        from pygyroflow.stabilization.pixel_formats import (
            _KB_2020,
            _KR_2020,
            rgb_to_yuv,
        )

        assert _KR_2020 == pytest.approx(0.2627)
        assert _KB_2020 == pytest.approx(0.0593)
        # Pure green: Y = Kg — 709 and 2020 must disagree by the known delta.
        green = np.array([[[0.0, 1.0, 0.0, 1.0]]])
        y709 = rgb_to_yuv(green, False)[0, 0, 0]
        y2020 = rgb_to_yuv(green, False, matrix="2020")[0, 0, 0]
        assert y709 == pytest.approx(0.7152, abs=1e-4)
        assert y2020 == pytest.approx(1.0 - 0.2627 - 0.0593, abs=1e-4)
        assert abs(y709 - y2020) > 0.03  # the shift the old code ignored

    def test_default_matrix_is_709(self):
        from pygyroflow.stabilization.pixel_formats import rgb_to_yuv

        red = np.array([[[1.0, 0.0, 0.0, 1.0]]])
        assert rgb_to_yuv(red, False)[0, 0, 0] == pytest.approx(0.2126)
        assert rgb_to_yuv(red, False, matrix="709")[0, 0, 0] == pytest.approx(
            0.2126
        )


class TestMatrixSelection:
    def test_tagged_source_selects_2020(self, tmp_path):
        from pygyroflow.rendering import FfmpegProcessor

        src = tmp_path / "in2020.mp4"
        _write_tagged_10bit(src)
        proc = FfmpegProcessor()
        proc.open_input(str(src))
        assert proc._yuv_matrix() == "2020"

    def test_untagged_source_stays_709(self, tmp_path):
        from pygyroflow.rendering import FfmpegProcessor

        src = tmp_path / "in_untag.mp4"
        _write_tagged_10bit(src, primaries=2, trc=2, matrix=2)
        proc = FfmpegProcessor()
        proc.open_input(str(src))
        assert proc._yuv_matrix() == "709"

    def test_green_frame_uses_the_selected_matrix(self):
        """A pure-green frame's luma lands at the limited 10-bit value of
        the SELECTED matrix: 64 + limited(Kg*G)*876 — 496 (709) vs 476
        (2020). A gray frame would be matrix-blind (Y = the same value)."""
        from pygyroflow.rendering.ffmpeg_processor import _rgb16_to_yuv_planes

        green = np.zeros((16, 64, 3), dtype=np.uint16)
        green[..., 1] = int(0.7 * 65535)  # pure green at G=0.7
        for matrix, expect in (("709", 496), ("2020", 476)):
            frame = _rgb16_to_yuv_planes(green, "yuv420p10le", matrix=matrix)
            y = np.frombuffer(
                memoryview(frame.planes[0]), dtype=np.uint16
            ).reshape(16, 64)
            assert int(y.mean()) == pytest.approx(expect, abs=3), matrix


class TestTagPropagation:
    def test_tags_survive_to_output_stream(self, tmp_path):
        from pygyroflow.rendering import FfmpegProcessor

        src = tmp_path / "in2020.mp4"
        _write_tagged_10bit(src, primaries=9, trc=16, matrix=9)
        proc = FfmpegProcessor()
        proc.open_input(str(src))
        proc.create_output(str(tmp_path / "out.mp4"), 64, 64, 30.0,
                           codec="H.264/AVC")
        cc = proc._output_stream.codec_context
        assert cc.color_primaries == 9
        assert cc.color_trc == 16
        assert cc.colorspace == 9
        proc.process_frames(lambda img, ts, idx: img)
        proc.close()

    def test_unspecified_tags_not_invented(self, tmp_path):
        from pygyroflow.rendering import FfmpegProcessor

        src = tmp_path / "in_untag.mp4"
        _write_tagged_10bit(src, primaries=2, trc=2, matrix=2)
        proc = FfmpegProcessor()
        proc.open_input(str(src))
        proc.create_output(str(tmp_path / "out.mp4"), 64, 64, 30.0,
                           codec="H.264/AVC")
        cc = proc._output_stream.codec_context
        assert cc.color_primaries in (None, 2)
        proc.process_frames(lambda img, ts, idx: img)
        proc.close()


class TestEndToEndColorTags:
    def test_manager_render_keeps_color_tags(self, tmp_path):
        """The full manager.render path: BT.2020 tags in → BT.2020 tags in
        the rendered file."""
        import av

        from pygyroflow.gyro_source import FileMetadata
        from pygyroflow.manager import StabilizationManager
        from pygyroflow.types.time_types import TimeIMU

        src = tmp_path / "in2020.mp4"
        _write_tagged_10bit(src, frames=6)
        out = tmp_path / "stab2020.mp4"

        mgr = StabilizationManager()
        mgr.init_from_video_data(200.0, 30.0, 6, (64, 64))
        mgr.set_size(64, 64)
        mgr.set_output_size(64, 64)
        md = FileMetadata(detected_source="Synthetic", imu_orientation="XYZ")
        md.raw_imu = [
            TimeIMU(timestamp_ms=i * 5.0, gyro=np.array([0.0, 0.0, 20.0]), accl=None)
            for i in range(41)
        ]
        mgr.gyro.init_from_params(mgr.params.get_scaled_duration_ms())
        mgr.gyro.load_from_telemetry(md)
        mgr.recompute_blocking()
        mgr.render(str(src), str(out), {"codec": "H.264/AVC", "audio": False})

        c = av.open(str(out))
        cc = c.streams.video[0].codec_context
        primaries = cc.color_primaries
        c.close()
        assert primaries == 9, f"primaries lost in render: {primaries}"
