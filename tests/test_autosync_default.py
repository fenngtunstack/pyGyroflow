"""What the CLI does with auto-sync by default, and what happens when the
search cannot find a real offset.

GoPro HERO9+ writes its CORI/IORI orientation once per recorded frame, and
the parser stamps sample i at frame i — frame-aligned by construction. That
is why upstream never auto-syncs a file with "accurate timestamps"
(``has_accurate_timestamps`` is ``has_cori`` for GoPro, render_queue.rs
:1430-1438). This port's CLI synced unconditionally.

On the HERO10 clip behind issue #1 that cost 70 minutes of optical-flow
search and then applied **+254.66 ms**: the RS search's result was thrown
out by the contrast guard, and the cross-correlation fallback — fed a
handful of visual rotations — returned the rim of its window, unguarded.
A sweep over the rendered frames puts the real optimum at 0 ms (a
half-frame error quadruples the p99 jitter).
"""

import math

import numpy as np
import pytest

from pygyroflow.gyro_source.file_metadata import FileMetadata
from pygyroflow.manager import StabilizationManager
from pygyroflow.types.quaternion import Quat64


def _manager(source, n_quats, frame_count=60):
    mgr = StabilizationManager()
    mgr.init_from_video_data(1000.0, 60.0, frame_count, (640, 360))
    mgr.gyro.file_metadata = FileMetadata(
        detected_source=source,
        quaternions={i * 16683: Quat64.identity() for i in range(n_quats)},
    )
    return mgr


class TestFrameAlignedOrientation:
    @pytest.mark.parametrize(
        "source, n_quats, frames, expected",
        [
            ("GoPro HERO10 Black", 1384, 1384, True),
            ("GoPro HERO10 Black", 1384, 1383, False),  # not the per-frame stream
            ("DJI Osmo Nano", 1384, 1384, False),       # other cameras still get synced
            ("GoPro HERO6 Black", 0, 1384, False),      # raw IMU only: sync is needed
        ],
    )
    def test_predicate(self, source, n_quats, frames, expected):
        mgr = _manager(source, n_quats, frames)
        assert mgr.has_frame_aligned_orientation() is expected

    def test_no_frame_count_is_not_a_match(self):
        mgr = _manager("GoPro HERO10 Black", 1384, frame_count=1384)
        mgr.params.frame_count = 0  # containers that do not say
        assert mgr.has_frame_aligned_orientation() is False


class TestCliFlagIsTriState:
    def test_unspecified_forces_and_skips(self):
        from pygyroflow.cli.main import build_parser

        parser = build_parser()
        assert parser.parse_args(["clip.mp4"]).autosync is None
        assert parser.parse_args(["clip.mp4", "--autosync"]).autosync is True
        assert parser.parse_args(["clip.mp4", "--no-autosync"]).autosync is False

    @pytest.mark.parametrize(
        "flag, frame_aligned, decision",
        [
            (None, True, "skip-frame-aligned"),
            (None, False, "run"),
            (True, True, "run"),      # an explicit --autosync wins
            (False, False, "skip"),
            (False, True, "skip"),
        ],
    )
    def test_decision(self, flag, frame_aligned, decision):
        from pygyroflow.cli.main import autosync_decision

        assert autosync_decision(flag, frame_aligned) == decision


def _fallback_run(monkeypatch, fallback_offset, offset_method=2, initial=0.0, window=500.0):
    """``AutosyncProcess.run`` with every real search stubbed out, so only
    the correlation fallback and whatever guards it decide the result."""
    from pygyroflow.synchronization import find_offset as fo
    from pygyroflow.synchronization.autosync import AutosyncProcess

    monkeypatch.setattr(fo, "find_time_offset", lambda *a, **k: fallback_offset)
    proc = AutosyncProcess(
        camera_matrix=np.eye(3), fps=60.0, scaled_fps=60.0,
        of_method=2, pose_method=0, offset_method=offset_method,
    )
    frames = [(i * 16667, np.zeros((4, 4), np.uint8)) for i in range(12)]
    # Enough "visual rotations" to pass the >= 5 gate; where they come from
    # does not matter here.
    proc._feed_and_estimate = lambda *a, **k: None
    proc._pose_estimator.get_visual_rotations = lambda: [
        (i * 33333, np.ones(3)) for i in range(10)
    ]
    proc._offset_dispatch = lambda *a, **k: (None, None)  # every real search gave up
    return proc.run(
        frames, [(i * 5000, np.ones(3)) for i in range(200)],
        search_range_ms=window, initial_offset_ms=initial,
    )


class TestCorrelationFallbackEdgeGuard:
    """Once the real searches have given up, ``run`` falls back to a plain
    cross-correlation. A peak on the rim of the search window is the
    boundary, not a match — the rule the RS search already applies."""

    def test_offset_on_the_rim_is_rejected(self, monkeypatch):
        assert _fallback_run(monkeypatch, 254.66) is None

    def test_offset_inside_the_window_is_kept(self, monkeypatch):
        assert _fallback_run(monkeypatch, 8.0) == 8.0

    def test_the_rim_is_measured_from_the_initial_offset(self, monkeypatch):
        # 8 ms away from a +200 ms prior is well inside; 240 ms is the rim.
        assert _fallback_run(monkeypatch, 208.0, initial=200.0) == 208.0
        assert _fallback_run(monkeypatch, 440.0, initial=200.0) is None

    def test_non_finite_is_rejected(self, monkeypatch):
        assert _fallback_run(monkeypatch, math.nan) is None

    def test_methods_0_and_1_search_around_zero(self, monkeypatch):
        """Their fallback takes no initial offset, so the rim is ±window/2."""
        assert _fallback_run(monkeypatch, 200.0, offset_method=0, initial=200.0) == 200.0
        assert _fallback_run(monkeypatch, 260.0, offset_method=1) is None

    def test_the_boundary_itself_is_the_rim(self, monkeypatch):
        # 90% of ±250 ms is 225 ms: just inside is kept, 225 is not.
        assert _fallback_run(monkeypatch, 224.99) == 224.99
        assert _fallback_run(monkeypatch, 225.0) is None
        assert _fallback_run(monkeypatch, -225.0) is None

    def test_an_empty_window_matches_nothing(self, monkeypatch):
        assert _fallback_run(monkeypatch, 254.66, window=0.0) is None
        assert _fallback_run(monkeypatch, 0.0, window=0.0) is None


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """A tiny real video the CLI can render; it carries no telemetry, so
    the frame-aligned predicate is patched on the manager instead."""
    from tests.test_blackbox_cli import _make_u8_clip

    path = tmp_path_factory.mktemp("cli") / "clip.mp4"
    _make_u8_clip(str(path))
    return path


class TestCliWiring:
    """The decision has to reach ``synchronize``: skipped by default for a
    frame-aligned stream, run when forced, never run with ``--no-autosync``."""

    def _run(self, monkeypatch, tmp_path, clip, *extra):
        from pygyroflow.cli import main as cli_main

        calls = []
        monkeypatch.setattr(
            StabilizationManager, "has_frame_aligned_orientation", lambda self: True
        )
        monkeypatch.setattr(
            StabilizationManager, "synchronize", lambda self, *a, **k: calls.append(k) or 0.0
        )
        out = tmp_path / "out.mp4"
        cli_main.main([str(clip), "-o", str(out), "--codec", "H.264/AVC",
                       "--encoder-preset", "ultrafast", "--no-audio", "-f", *extra])
        assert out.exists() and out.stat().st_size > 0
        return calls

    def test_frame_aligned_stream_is_skipped_by_default(self, monkeypatch, tmp_path, clip, caplog):
        import logging

        with caplog.at_level(logging.INFO, logger="pygyroflow.cli.main"):
            calls = self._run(monkeypatch, tmp_path, clip)
        assert calls == []
        assert any("Auto-sync skipped" in r.getMessage() for r in caplog.records)

    def test_explicit_flag_forces_the_search(self, monkeypatch, tmp_path, clip):
        assert len(self._run(monkeypatch, tmp_path, clip, "--autosync")) == 1

    def test_no_autosync_never_searches(self, monkeypatch, tmp_path, clip):
        assert self._run(monkeypatch, tmp_path, clip, "--no-autosync") == []
