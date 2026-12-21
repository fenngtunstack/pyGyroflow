"""`--max-zoom`: the zoom limit as a CLI switch.

Adaptive zoom crops to hide the borders stabilization exposes. Upstream caps
that crop ("Zoom limit", 110-300%, default 130% — Stabilization.qml) and
where a frame would need more, relaxes the smoothing instead: less crop,
more of the shake kept. The setting was reachable here only as JSON inside a
preset or a project file. The flag makes the trade-off a one-word decision.

The cap only started working in this port on 2026-12-19: the smoothers read
their per-frame limit at an index 1000x off, so every earlier render
behaved as "no limit". Which is why `off` earns a value of its own — it is
what the outputs used to be, and it skips the relaxation passes.
"""

import argparse
import json
import math

import numpy as np
import pytest

from pygyroflow.gyro_source.file_metadata import FileMetadata
from pygyroflow.manager import StabilizationManager
from pygyroflow.types.quaternion import Quat64


def _parser():
    from pygyroflow.cli.main import build_parser

    return build_parser()


class TestFlagParsing:
    def test_unset_leaves_the_setting_alone(self):
        assert _parser().parse_args(["clip.mp4"]).max_zoom is None

    @pytest.mark.parametrize(
        "text, value",
        [
            ("200", 200.0),
            ("130", 130.0),
            ("300", 300.0),
            ("150.5", 150.5),
            ("off", 0.0),     # 0.0 is the manager's own "no limit" (<= 50)
            ("none", 0.0),
            ("0", 0.0),
        ],
    )
    def test_values(self, text, value):
        assert _parser().parse_args(["clip.mp4", "--max-zoom", text]).max_zoom == value

    @pytest.mark.parametrize("text", ["abc", "", "-5", "50", "13", "nan", "inf"])
    def test_rejected(self, text, capsys):
        # 13 far more likely means 130 than "no limit": an error, not a silent off.
        with pytest.raises(SystemExit) as exc:
            _parser().parse_args(["clip.mp4", "--max-zoom", text])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "unrecognized arguments" not in err  # the flag itself must exist
        assert "zoom limit" in err


class TestWiring:
    """The effective limit, read back from a project the CLI saves: what a
    preset set, what the flag set, and which of the two wins."""

    def _saved_max_zoom(self, tmp_path, *argv):
        from pygyroflow.cli import main as cli_main
        from tests.test_blackbox_cli import _make_u8_clip

        clip = tmp_path / "clip.mp4"
        _make_u8_clip(str(clip))
        out = tmp_path / "out.mp4"
        cli_main.main([str(clip), "-o", str(out), "--no-audio", "--export-project", "1", *argv])
        project = tmp_path / "out.gyroflow"
        with open(project, encoding="utf-8") as handle:
            return json.load(handle)["stabilization"]["max_zoom"]

    def test_default_is_the_upstream_one(self, tmp_path):
        assert self._saved_max_zoom(tmp_path) == 130.0

    def test_a_preset_still_sets_it(self, tmp_path):
        value = self._saved_max_zoom(
            tmp_path, "--preset", "{'stabilization': {'max_zoom': 220}}"
        )
        assert value == 220.0

    def test_the_flag_wins_over_a_preset(self, tmp_path):
        value = self._saved_max_zoom(
            tmp_path, "--preset", "{'stabilization': {'max_zoom': 220}}",
            "--max-zoom", "150",
        )
        assert value == 150.0

    def test_off_clears_what_a_preset_set(self, tmp_path):
        value = self._saved_max_zoom(
            tmp_path, "--preset", "{'stabilization': {'max_zoom': 220}}",
            "--max-zoom", "off",
        )
        assert value is None


def _burst(deg=8.0):
    """Level, then an 8 deg pitch burst, then level again."""
    return {
        round(i * 1_000_000 / 60): Quat64.from_euler_angles(
            np.deg2rad(deg * math.sin(math.pi * (i - 15) / 30.0) if 15 <= i < 45 else 0.0),
            0.0,
            0.0,
        )
        for i in range(60)
    }


def _manager():
    mgr = StabilizationManager()
    mgr.init_from_video_data(1000.0, 60.0, 60, (640, 360))
    mgr.set_output_size(640, 360)
    mgr.gyro.init_from_params(1000.0)
    mgr.gyro.load_from_telemetry(
        FileMetadata(detected_source="GoPro HERO10 Black", quaternions=_burst())
    )
    mgr.smoothing.current().set_parameter("smoothness", 0.5)
    return mgr


def _qmul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=1,
    )


def _outcome(mgr):
    """(zoom in percent, median jerk of the smoothed path in deg/frame^2).

    The smoothed orientation is what the output view follows; the manager
    stores it as the correction ``smoothed^-1 * org``.
    """
    mgr.recompute_blocking()
    zoom = 100.0 / min(mgr.params.fovs)
    keys = sorted(mgr.gyro.quaternions)
    org = np.array([mgr.gyro.quaternions[k].quaternion() for k in keys])
    corr = np.array([mgr.gyro.smoothed_quaternions[k].quaternion() for k in keys])
    smoothed = _qmul(org, np.c_[corr[:, 0], -corr[:, 1:]])
    smoothed /= np.linalg.norm(smoothed, axis=1, keepdims=True)
    step = _qmul(np.c_[smoothed[:-1, 0], -smoothed[:-1, 1:]], smoothed[1:])
    angle = 2 * np.arctan2(np.linalg.norm(step[:, 1:], axis=1), np.abs(step[:, 0]))
    return zoom, float(np.median(np.abs(np.degrees(np.diff(angle)))))


class TestWhatTheLimitDoes:
    def test_default_caps_the_crop(self):
        zoom, _jerk = _outcome(_manager())
        assert zoom == pytest.approx(130.0, abs=0.5)

    def test_off_takes_more_crop_for_a_steadier_path(self):
        default_zoom, default_jerk = _outcome(_manager())
        mgr = _manager()
        mgr.set_max_zoom(None)
        zoom, jerk = _outcome(mgr)
        assert zoom > default_zoom + 5.0
        assert jerk < default_jerk / 3.0

    def test_a_limit_the_clip_never_reaches_is_off(self):
        high = _manager()
        high.set_max_zoom(300.0)
        off = _manager()
        off.set_max_zoom(None)
        assert _outcome(high) == _outcome(off)


def test_parse_function_is_reusable():
    from pygyroflow.cli.main import parse_max_zoom

    assert parse_max_zoom("110") == 110.0
    assert parse_max_zoom("OFF") == 0.0
    assert math.isfinite(parse_max_zoom("300"))
    with pytest.raises(argparse.ArgumentTypeError):
        parse_max_zoom("50")
