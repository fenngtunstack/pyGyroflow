"""The render progress fraction runs from 0 to 1.

``FfmpegProcessor.process_frames`` estimates a frame count up front — the
decoder's duration times the container fps — and reports
``frames_done / estimate``. The duration it reads back from ``open_input``
is in *milliseconds*; it was multiplied by fps as if it were seconds, so
every clip's estimate came out 1000x too large and the fraction never got
past 0.1% (a 30-frame clip topped out at 0.001). That fraction is what
``--stdout-progress`` prints and, unchanged, what the render queue hands to
the GUI's progress bar.
"""

import pytest


def _render(tmp_path, name, frames=12, fps=30, size=64):
    from pygyroflow.rendering import FfmpegProcessor
    from tests.test_e2e import build_synthetic_video

    src = tmp_path / f"{name}_in.mp4"
    out = tmp_path / f"{name}_out.mp4"
    build_synthetic_video(str(src), frames=frames, w=size, h=size, fps=fps, with_audio=False)
    proc = FfmpegProcessor()
    info = proc.open_input(str(src))
    proc.create_output(str(out), size, size, float(fps), codec="H.264/AVC",
                       encoder_preset="ultrafast")
    seen = []
    proc.process_frames(lambda img, timestamp_ms, index: img, progress_callback=seen.append)
    proc.close()
    return info, seen


def test_progress_ends_at_one(tmp_path):
    info, seen = _render(tmp_path, "a")
    assert info["duration"] == pytest.approx(400.0)  # ms, as open_input reports it
    assert len(seen) == 12
    assert seen == sorted(seen)
    assert seen[0] == pytest.approx(1 / 12)
    assert seen[-1] == 1.0


def test_progress_is_per_frame_not_per_millisecond(tmp_path):
    """The intermediate values are frame counts over a frame count."""
    _info, seen = _render(tmp_path, "b")
    assert seen[5] == pytest.approx(0.5)


def test_no_duration_reported_means_no_progress(tmp_path):
    """A container that does not say how long it is cannot be estimated;
    the callback then stays silent rather than dividing by zero."""
    from pygyroflow.rendering import FfmpegProcessor
    from tests.test_e2e import build_synthetic_video

    src = tmp_path / "c_in.mp4"
    out = tmp_path / "c_out.mp4"
    build_synthetic_video(str(src), frames=6, w=64, h=48, fps=30, with_audio=False)
    proc = FfmpegProcessor()
    proc.open_input(str(src))
    proc._input_info["duration"] = 0.0  # as some containers report it
    proc.create_output(str(out), 64, 48, 30.0, codec="H.264/AVC", encoder_preset="ultrafast")
    seen = []
    proc.process_frames(lambda img, timestamp_ms, index: img, progress_callback=seen.append)
    proc.close()
    assert seen == []
