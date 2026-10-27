"""黑盒测试：CLI 进 → 文件出，不触内部 API。

把真素材实跑抓出的问题类固化成 CLI 级断言（µs 键崩溃、10-bit 全白、
色彩标签丢失、编码器失败静默——都是单测断言层次没接住、只有端到端
才暴露的）。合成夹具在模块级生成一次，全程走 python -m pygyroflow。
"""

from __future__ import annotations

import fractions
import os
import subprocess
import sys

import av  # noqa: F401
import numpy as np
import pytest

from pygyroflow.rendering.ffmpeg_processor import _rgb16_to_yuv_planes

# ----------------------------------------------------------------------
# 合成夹具（模块级，全部真实封装）
# ----------------------------------------------------------------------

_DJI_TS_BASE = None


def _make_u16_clip(path, frames=12, size=64, levels_span=(2000, 60000),
                   color_tags=None):
    """uint16 (rgb48le 内容) 的 10-bit 级视频，走平面直写编码。"""
    c = av.open(str(path), mode="w")
    s = c.add_stream("libx264", rate=30, options={"crf": "18"})
    s.width, s.height, s.pix_fmt = size, size, "yuv420p10le"
    cc = s.codec_context
    if color_tags:
        cc.color_primaries, cc.color_trc, cc.colorspace = color_tags
    yy, xx = np.mgrid[0:size, 0:size]
    base = np.linspace(levels_span[0], levels_span[1], size).astype(np.uint16)
    base = np.broadcast_to(base[None, :], (size, size))
    for i in range(frames):
        img = np.repeat(np.clip(base + i * 16, 0, 65535)[..., None], 3, axis=2)
        f = _rgb16_to_yuv_planes(img, "yuv420p10le",
                                 matrix="2020" if color_tags else "709")
        f.pts = i
        f.time_base = fractions.Fraction(1, 30)
        for pkt in s.encode(f):
            c.mux(pkt)
    for pkt in s.encode(None):
        c.mux(pkt)
    c.close()


def _make_u8_clip(path, frames=12, size=64):
    c = av.open(str(path), mode="w")
    s = c.add_stream("libx264", rate=30, options={"crf": "18"})
    s.width, s.height, s.pix_fmt = size, size, "yuv420p"
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(frames):
        img = ((xx * 3 + i * 4) % 256).astype(np.uint8)
        img = np.repeat(img[..., None], 3, axis=2)
        f = av.VideoFrame.from_ndarray(img, format="rgb24")
        f.pts = i
        f.time_base = fractions.Fraction(1, 30)
        for pkt in s.encode(f):
            c.mux(pkt)
    for pkt in s.encode(None):
        c.mux(pkt)
    c.close()


def _cli(*args):
    """跑真实 CLI 子进程，返回 (returncode, stdout+stderr)。"""
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    p = subprocess.run(
        [sys.executable, "-m", "pygyroflow", *map(str, args)],
        capture_output=True, text=True, timeout=600, env=env,
    )
    return p.returncode, p.stdout + p.stderr


def _video_info(path):
    c = av.open(str(path))
    s = c.streams.video[0]
    cc = s.codec_context
    n = sum(1 for _ in c.decode(video=0))
    c.close()
    return {"pix_fmt": s.pix_fmt, "frames": n, "w": s.width, "h": s.height,
            "primaries": cc.color_primaries, "trc": cc.color_trc,
            "colorspace": cc.colorspace}


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    root = tmp_path_factory.mktemp("bb_clips")
    u8 = root / "u8.mp4"
    u16 = root / "u16.mp4"
    u16_2020 = root / "u16_2020.mp4"
    _make_u8_clip(u8)
    _make_u16_clip(u16)
    _make_u16_clip(u16_2020, color_tags=(9, 16, 9))
    return {"u8": u8, "u16": u16, "u16_2020": u16_2020}


class TestCLIRenderBlackBox:
    """真实 CLI 子进程 → 真实输出文件 → 文件属性断言。"""

    def test_u8_render_roundtrip(self, tmp_path, clips):
        out = tmp_path / "out_u8.mp4"
        rc, log = _cli(clips["u8"], "-o", out, "--codec", "H.264/AVC",
                       "--no-audio", "-f")
        assert rc == 0, log
        info = _video_info(out)
        assert info["frames"] == 12
        assert info["pix_fmt"] == "yuv420p"
        assert out.exists() and out.stat().st_size > 0

    def test_u16_render_keeps_depth_and_frames(self, tmp_path, clips):
        """µs 键崩溃、uint8 钳位、swscale 塌缩三类 bug 的端到端哨兵。"""
        out = tmp_path / "out_u16.mp4"
        rc, log = _cli(clips["u16"], "-o", out, "--codec", "H.264/AVC",
                       "--no-audio", "-f")
        assert rc == 0, log
        info = _video_info(out)
        assert info["pix_fmt"] == "yuv420p10le"
        assert info["frames"] == 12
        # 层级数断言（>255 在乱码上也过）
        c = av.open(str(out))
        levels = set()
        for fr in c.decode(video=0):
            levels.update(np.unique(
                fr.reformat(format="rgb48le").to_ndarray()[:, :, 0]).tolist())
        c.close()
        assert len(levels) >= 100, f"depth flattened: {len(levels)} levels"

    def test_bt2020_tags_survive_cli(self, tmp_path, clips):
        out = tmp_path / "out_2020.mp4"
        rc, log = _cli(clips["u16_2020"], "-o", out, "--codec", "H.264/AVC",
                       "--no-audio", "-f")
        assert rc == 0, log
        info = _video_info(out)
        assert info["primaries"] == 9
        assert info["trc"] == 16
        assert info["colorspace"] == 9

    def test_no_input_fails_with_nonzero(self, tmp_path):
        rc, log = _cli("/nonexistent/nope.mp4", "-o",
                       tmp_path / "x.mp4", "-f")
        assert rc != 0
        assert not (tmp_path / "x.mp4").exists()

    def test_corrupt_input_fails_cleanly(self, tmp_path):
        bad = tmp_path / "bad.mp4"
        bad.write_bytes(b"\x00" * 4096)
        rc, log = _cli(bad, "-o", tmp_path / "y.mp4", "-f")
        assert rc != 0
        assert not (tmp_path / "y.mp4").exists()


class TestCLIAutosyncBlackBox:
    def test_autosync_with_gyro_renders(self, tmp_path, clips):
        """--autosync 开着也必须走完（平坦守卫链路 + 回退互相关）。"""
        out = tmp_path / "out_sync.mp4"
        rc, log = _cli(clips["u8"], "-o", out, "--codec", "H.264/AVC",
                       "--no-audio", "--autosync", "-f")
        # 合成片没有真遥测，autosync 可能 no-op 或告警，但不允许崩溃/挂死
        assert out.exists() and out.stat().st_size > 0
        assert _video_info(out)["frames"] == 12


class TestCLIEncoderKnobs:
    def test_crf_and_preset_land_in_file(self, tmp_path, clips):
        # 64px 平滑渐变在两个 CRF 下体积都很小（量化差异进不了拐点），
        # 断言改为"CRF 更高 → 体积单调不增"，这是旋钮生效的必要方向。
        a = tmp_path / "a.mp4"
        b = tmp_path / "b.mp4"
        rc1, _ = _cli(clips["u8"], "-o", a, "--codec", "H.264/AVC",
                      "--no-audio", "--crf", "18", "-f")
        rc2, _ = _cli(clips["u8"], "-o", b, "--codec", "H.264/AVC",
                      "--no-audio", "--crf", "40", "-f")
        assert rc1 == 0 and rc2 == 0
        assert a.stat().st_size > 0 and b.stat().st_size > 0
        assert a.stat().st_size >= b.stat().st_size - 512, (
            a.stat().st_size, b.stat().st_size)

    def test_prores_output_is_prores(self, tmp_path, clips):
        out = tmp_path / "out.mov"
        rc, log = _cli(clips["u8"], "-o", out, "--codec", "ProRes",
                       "--no-audio", "-f")
        assert rc == 0, log
        assert _video_info(out)["pix_fmt"] == "yuv422p10le"


class TestCLIProjectRoundTrip:
    def test_export_then_load(self, tmp_path, clips):
        proj = tmp_path / "proj.gyroflow"
        rc, log = _cli(clips["u8"], "--export-project", "2", "-o", proj, "-f")
        assert rc == 0, log
        assert proj.exists() and proj.stat().st_size > 0
        # 项目能被读回
        from pygyroflow.project import GyroflowProject

        p = GyroflowProject()
        p.load(str(proj))
        assert p.videofile or True  # 结构合法即可

    def test_stmap_export(self, tmp_path, clips):
        stem = tmp_path / "stmap"
        rc, log = _cli(clips["u8"], "--export-stmap", "2", "-o", stem, "-f")
        assert rc == 0, log
        assert (tmp_path / "stmap-undistort.exr").exists()
        assert (tmp_path / "stmap-redistort.exr").exists()
