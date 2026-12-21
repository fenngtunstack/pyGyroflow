"""The pre-integrated quaternion timeline stays in microseconds end to end.

`integration_method == 0` — every camera that ships its own orientation
stream (GoPro CORI*IORI, DJI, Sony, ...) — takes `load_from_telemetry`,
whereas the test suite mostly injects `gyro.quaternions` directly. Nothing
checked the unit of the keys that path stores.

fce3633 stored them in milliseconds. Every lookup is written against
microseconds, so on a 23 s clip each of these returned the clip's *final*
orientation for all but the first 23 ms — a constant rotation where the
stabilization should have been:

  - `GyroSource.get_quat_at_timestamp` looks up ``round(t_ms * 1000)``;
  - `frame_transform` builds its lookup table with
    ``np.asarray(keys, dtype=np.int64)`` and compares the same µs queries;
  - the integrators key their output ``int(t_ms * 1000)`` and a project
    file restores its quaternion blob in µs, right beside this stream.

The one reader that *did* assume ms was the smoothers' frame index: the port
of upstream's ``frame_at_timestamp(ts_us / 1000, fps)`` dropped the second
``/ 1000``, which is the IndexError in prerolled clips fce3633 was aimed at.
These tests pin the timeline to µs and that index to the right frame.
"""

import math

import numpy as np
import pytest

from pygyroflow.gyro_source import GyroSource
from pygyroflow.gyro_source.file_metadata import FileMetadata
from pygyroflow.manager import StabilizationManager
from pygyroflow.types.quaternion import Quat64

_FPS = 50.0
_FRAMES = 300
_STEP_US = int(1_000_000 / _FPS)


def _stream(frames=_FRAMES, start_us=0, swing_deg=4.0):
    """A pitch swing sampled once per video frame, keyed in microseconds."""
    return {
        start_us + i * _STEP_US: Quat64.from_euler_angles(
            np.deg2rad(swing_deg * np.sin(i / 7.0)), 0.0, 0.0
        )
        for i in range(frames)
    }


def _metadata(quaternions):
    return FileMetadata(
        detected_source="GoPro HERO10 Black", quaternions=quaternions
    )


def _source(quaternions, duration_ms=_FRAMES * 1000.0 / _FPS):
    source = GyroSource()
    source.init_from_params(duration_ms)
    source.load_from_telemetry(_metadata(quaternions))
    return source


def _angle(a, b):
    return 2.0 * math.degrees(math.acos(min(1.0, abs(float(np.dot(a, b))))))


class TestIngestedKeysAreMicroseconds:
    def test_keys_are_the_parsers_own(self):
        stream = _stream()
        source = _source(stream)
        assert source.integration_method == 0
        assert sorted(source.quaternions) == sorted(stream)

    def test_lookup_returns_the_stored_orientation_at_each_instant(self):
        """The whole clip, not just its first ``last_key / 1000`` ms."""
        stream = _stream()
        source = _source(stream)
        for i in (0, 1, 10, 137, 299):
            ts_us = i * _STEP_US
            got = source.org_quat_at_timestamp(ts_us / 1000.0).quaternion()
            assert np.allclose(got, stream[ts_us].quaternion(), atol=1e-12)

    def test_lookup_is_not_constant_across_the_clip(self):
        source = _source(_stream())
        head = source.org_quat_at_timestamp(500.0).quaternion()
        tail = source.org_quat_at_timestamp(4500.0).quaternion()
        assert _angle(head, tail) > 1.0

    def test_duration_is_the_stream_span_in_milliseconds(self):
        stream = _stream()
        source = _source(stream)
        n = len(stream)
        expected = (_FRAMES - 1) * 1000.0 / _FPS * (n + 1) / n
        assert source.duration_ms == pytest.approx(expected, rel=1e-9)

    def test_reintegration_keeps_microsecond_keys(self):
        """`integrate()` at method 0 rebuilds from file_metadata — the second
        place the unit was changed."""
        stream = _stream()
        source = _source(stream)
        source.imu_transforms.imu_orientation = "xYZ"  # any active transform
        source.apply_transforms()
        assert sorted(source.quaternions) == sorted(stream)

    def test_lookup_table_holds_the_stream_keys(self):
        """`ComputeParams.quat_lookup_table` casts keys to int64 — only
        lossless on a microsecond timeline."""
        from pygyroflow.stabilization.compute_params import ComputeParams

        # 200 Hz-like spacing: 5 ms apart, i.e. 5000 us apart.
        stream = {
            i * 5000: Quat64.from_euler_angles(
                np.deg2rad(4.0 * np.sin(i / 7.0)), 0.0, 0.0
            )
            for i in range(200)
        }
        keys, _ = ComputeParams(
            quaternions=_source(stream, duration_ms=1000.0).quaternions
        ).quat_lookup_table()
        assert keys.dtype == np.int64
        assert [int(k) for k in keys] == sorted(stream)


def _manager(stream, frames=_FRAMES, fps=_FPS):
    duration_ms = frames * 1000.0 / fps
    mgr = StabilizationManager()
    mgr.init_from_video_data(duration_ms, fps, frames, (640, 360))
    mgr.set_output_size(640, 360)
    mgr.gyro.init_from_params(duration_ms)
    mgr.gyro.load_from_telemetry(_metadata(stream))
    return mgr


class TestSampleFrameIndex:
    """The helper both smoothers map a sample to its video frame with."""

    @pytest.mark.parametrize(
        "ts_us, fps, frame",
        [
            (0, 59.94, 0),
            (16_683, 60000 / 1001, 1),            # HERO10: one frame in
            (23_069_225, 60000 / 1001, 1383),     # its last sample, its last frame
            (10_000, 25.0, 0),                   # 0.25 frame
            (19_999, 25.0, 0),                   # just short of the halfway point
            (21_000, 25.0, 1),                   # just past it
            # A 200 Hz stream at 25 fps lands exactly between two frames
            # every other sample (20 ms * 25 = 0.5). Rust's round halves
            # away from zero; Python's halves to even.
            (20_000, 25.0, 1),
            (100_000, 25.0, 3),
            (500_000, 25.0, 13),
            # Before the first frame the index goes negative — upstream's
            # `i32 as usize` then wraps to usize::MAX and `Vec::get` finds
            # nothing. Which is the caller's business; the index itself is
            # just the rounded value, halves away from zero on this side too.
            (-40_000, 25.0, -1),
            (-20_000, 25.0, -1),              # exactly half a frame before
            (-5_000, 25.0, 0),                # a fifth of a frame before
            (-1, 60000 / 1001, 0),
        ],
    )
    def test_matches_upstream(self, ts_us, fps, frame):
        from pygyroflow.smoothing.base import sample_frame_index

        assert sample_frame_index(ts_us, fps) == frame

    def test_the_tie_cases_are_exact_ties(self):
        """Guards the parametrisation above: these must stay exact halves
        in floating point, or they no longer tell the two roundings apart."""
        for ts_us in (20_000, 100_000, 500_000):
            x = (ts_us / 1000.0) * (25.0 / 1000.0)
            assert x == math.floor(x) + 0.5
            assert round(x) == math.floor(x)  # what Python's round would do
        assert (-20_000 / 1000.0) * (25.0 / 1000.0) == -0.5


class TestSmoothingIndexesTheRightFrame:
    """`DefaultAlgo` reads each sample's per-frame FOV limit at
    ``round(ts_ms * fps / 1000)``. With the /1000 missing on a µs key the
    index is 1000x the frame: past the end of the list for all but t = 0."""

    @staticmethod
    def _trace(mgr, limit):
        cp = mgr._build_compute_params()
        cp.smoothing_fov_limit_per_frame = limit
        smoothed = mgr.smoothing.smooth(
            mgr.gyro.quaternions, mgr.gyro.duration_ms, cp
        )
        return np.array([q.quaternion() for _, q in sorted(smoothed.items())])

    def test_a_limit_on_one_frame_changes_the_output(self):
        mgr = _manager(_stream())
        dip = [1.0] * _FRAMES
        dip[200] = 0.3
        assert not np.allclose(self._trace(mgr, dip), self._trace(mgr, []))

    def test_the_frame_the_limit_is_on_matters(self):
        mgr = _manager(_stream())
        early = [1.0] * _FRAMES
        early[20] = 0.3
        late = [1.0] * _FRAMES
        late[200] = 0.3
        assert not np.allclose(self._trace(mgr, early), self._trace(mgr, late))


class TestAdaptiveZoomSeesTheMotion:
    def test_the_per_frame_crop_follows_the_shake(self):
        """Adaptive zoom asks, for every frame, how far the stabilized frame
        is rotated, and crops accordingly. The camera here is level at both
        ends and shakes in the middle. With every lookup clamped to the
        clip's final sample that question has one answer for the whole
        clip: the shake is invisible and every frame gets the same crop."""

        def minimal_fovs(burst_deg):
            stream = {
                round(i * 1_000_000 / 60): Quat64.from_euler_angles(
                    np.deg2rad(
                        burst_deg * math.sin(math.pi * (i - 15) / 30.0)
                        if 15 <= i < 45 else 0.0
                    ),
                    0.0,
                    0.0,
                )
                for i in range(60)
            }
            mgr = _manager(stream, frames=60, fps=60.0)
            mgr.recompute_blocking()
            return mgr.params.minimal_fovs

        # A still camera keeps (very nearly) the full frame.
        assert min(minimal_fovs(0.0)) > 0.98

        burst = minimal_fovs(8.0)
        assert np.ptp(burst) > 0.05  # a crop per frame, not one for the clip
        assert min(burst) < 0.9  # and the shake does cost crop


class _SpyList(list):
    """A per-frame list that remembers every index it was read at."""

    def __init__(self, data):
        super().__init__(data)
        self.reads = []

    def __getitem__(self, index):
        self.reads.append(index)
        return super().__getitem__(index)


class TestNegativePrerollTimestamps:
    """Trimmed DJI/GoPro clips carry orientation samples from *before* the
    first frame, i.e. negative keys, and the frame index derived from them
    is negative. Python's negative indexing then either raises IndexError
    (the crash fce3633 was aimed at) or silently reads from the end of the
    list. Upstream's ``i32 as usize`` *wraps* a negative frame around to
    usize::MAX, so ``Vec::get`` finds nothing: a preroll sample gets no
    per-frame limit and no per-frame camera FOV. The smoothers keep the
    ``0 <= frame`` bound for exactly that."""

    PREROLL = 40  # samples, 800 ms
    N = _FRAMES + PREROLL

    def _stream_with_preroll(self):
        return _stream(frames=self.N, start_us=-self.PREROLL * _STEP_US)

    def test_recompute_does_not_raise(self):
        mgr = _manager(self._stream_with_preroll())
        mgr.params.max_zoom = 110.0
        mgr._smoothing_fov_limit_per_frame = [0.5]
        mgr.recompute_blocking()

    def test_preroll_samples_get_no_per_frame_limit(self):
        """Every frame is read by its own sample and by nothing else: the
        40 samples before frame 0 read nothing at all. (Clamping them to
        frame 0 would read index 0 forty-one times.)"""
        mgr = _manager(self._stream_with_preroll())
        limit = _SpyList([0.5] + [1.0] * self.N)
        with_limit = TestSmoothingIndexesTheRightFrame._trace(mgr, limit)
        without = TestSmoothingIndexesTheRightFrame._trace(mgr, [])
        assert limit.reads == list(range(_FRAMES))
        assert not np.allclose(with_limit, without)  # frame 0's limit is live

    def test_per_frame_camera_fov_skips_preroll_too(self):
        """A zoom lens gives one camera FOV per frame, and the same bound
        applies: in range it scales max velocity, before frame 0 upstream
        falls back to 1.0."""
        mgr = _manager(self._stream_with_preroll())
        trace = TestSmoothingIndexesTheRightFrame._trace
        baseline = trace(mgr, [])  # one camera FOV: ratio 1.0 everywhere
        original = mgr._build_compute_params
        fovs = _SpyList([60.0] * self.N)  # half the reference FOV, per frame

        def build_with_fovs():
            snapshot = original()
            snapshot.camera_diagonal_fovs = fovs
            return snapshot

        mgr._build_compute_params = build_with_fovs
        narrowed = trace(mgr, [])
        assert fovs.reads == list(range(_FRAMES))
        assert not np.allclose(narrowed, baseline)  # and it does scale, in range

    def test_preroll_does_not_index_from_the_end(self):
        """Python's negative indexing would read the clip's last frames."""
        mgr = _manager(self._stream_with_preroll())
        last_only = [1.0] * self.N
        last_only[-1] = 0.5
        with_limit = TestSmoothingIndexesTheRightFrame._trace(mgr, last_only)
        without = TestSmoothingIndexesTheRightFrame._trace(mgr, [1.0] * self.N)
        assert np.allclose(with_limit, without)
