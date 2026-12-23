"""GUI smoke tests for the P4-6 wiring (offscreen).

Exercises the seams that used to be dead: the Max-zoom spinbox reaching
manager.set_max_zoom, and the play button driving the preview timer.
Requires PySide6; skipped when it is not installed or its Qt libraries
cannot be loaded (the CI runner has no libEGL.so.1, which QtWidgets links).
"""

from __future__ import annotations

import os

import pytest

pyside = pytest.importorskip("PySide6", reason="PySide6 not installed")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402

try:
    # PySide6 itself imports without its Qt libraries; QtWidgets loads them
    # and raises ImportError when libEGL.so.1 is missing (GitHub's runner).
    # Probe the module the fixtures need, so such an environment skips the
    # file instead of erroring in every test's setup.
    from pygyroflow.gui.main_window import MainWindow  # noqa: E402
except ImportError as exc:
    pytest.skip(f"PySide6 cannot be used here: {exc}", allow_module_level=True)


@pytest.fixture(scope="module")
def qapp():
    # Through create_app, not a bare QApplication: construction sets
    # setlocale(LC_ALL, "") and the system locale then breaks libav number
    # formatting for every test file that runs afterwards (audio encodes
    # fail with a UnicodeDecodeError masking the real error).
    app = MainWindow.create_app()
    yield app


@pytest.fixture()
def window(qapp):
    w = MainWindow()
    yield w
    w._playback_timer.stop()


class TestMaxZoomWiring:
    def test_spinbox_reaches_manager(self, window):
        window.settings_panel._max_zoom.setValue(7.5)
        assert window.manager.params.max_zoom == pytest.approx(7.5)

    def test_every_spinbox_change_reaches_manager(self, window):
        # Upstream's default max_zoom is Some(130.0) and the spinbox starts
        # at 5.0 — a no-op setValue emits nothing, so drive real changes.
        window.settings_panel._max_zoom.setValue(2.5)
        assert window.manager.params.max_zoom == pytest.approx(2.5)
        window.settings_panel._max_zoom.setValue(12.0)
        assert window.manager.params.max_zoom == pytest.approx(12.0)


class TestPlaybackLoop:
    def test_toggle_starts_and_stops_timer(self, window):
        window.manager.params.fps = 30.0
        window.timeline.set_frame_count(100)

        window.timeline._play_btn.setChecked(True)
        assert window._playback_timer.isActive()

        window.timeline._play_btn.setChecked(False)
        assert not window._playback_timer.isActive()

    def test_no_video_never_starts(self, window):
        window.manager.params.fps = 0.0  # nothing loaded
        window.timeline._play_btn.setChecked(True)
        assert not window._playback_timer.isActive()
        # Button state was walked back so the UI does not lie.
        assert window.timeline._play_btn.isChecked() is False

    def test_tick_advances_position(self, window, monkeypatch):
        window.manager.params.fps = 30.0
        window.timeline.set_frame_count(100)  # slider range must be real
        window.manager.params.frame_count = 100
        window._playback_frame = 10
        seeks = []
        monkeypatch.setattr(window, "_on_frame_seek", lambda f: seeks.append(f))
        window._on_playback_tick()
        assert window._playback_frame == 11
        assert seeks == [11]
        assert window.timeline._slider.value() == 11

    def test_tick_stops_at_the_end(self, window, monkeypatch):
        window.manager.params.fps = 30.0
        window.manager.params.frame_count = 10
        window._playback_frame = 9  # last frame
        stopped = []
        monkeypatch.setattr(window, "_stop_playback", lambda: stopped.append(1))
        window._on_playback_tick()
        assert stopped == [1]
        assert window._playback_frame == 9  # unchanged

    def test_manual_scrub_syncs_playback_frame(self, window):
        window._playback_frame = 0
        window._on_frame_seek(42)
        assert window._playback_frame == 42
