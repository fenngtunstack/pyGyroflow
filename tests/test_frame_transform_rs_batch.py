"""Batched rolling-shutter row matrix construction.

``FrameTransform.at_timestamp`` built the per-row RS matrices in a pure
Python loop (dict bisect + slerp + ``np.linalg.inv`` per output row). The
batched replacement must agree with the loop's semantics; the reference
implementation here *is* the old loop, calling the original scalar helpers,
so any semantic drift shows up as a numeric diff instead of a silent change.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from pygyroflow.gyro_source.source import GyroSource
from pygyroflow.stabilization.frame_transform import (
    _offset_at_timestamp_batch,
    _quat_at_timestamp,
    _quats_at_timestamp_batch,
    _quats_at_timestamp_table,
    compute_row_matrices,
)
from pygyroflow.types.quaternion import Quat64


# ----------------------------------------------------------------------
# Reference implementation: the pre-vectorization loop, verbatim.
# ----------------------------------------------------------------------

def _reference_row_matrices(
    quats, smoothed_quats, offsets, org_keys,
    smoothed_quat_center, org_quat_center,
    image_rotation, new_k, *,
    timestamp_ms, start_ts, row_readout_time, num_rows,
    has_rolling_shutter, framebuffer_inverted, suppress_rotation,
):
    matrices = np.zeros((num_rows, 14), dtype=np.float32)
    for y in range(num_rows):
        quat_time = timestamp_ms if not has_rolling_shutter else start_ts + row_readout_time * y
        corrected = quat_time - GyroSource.offset_at_timestamp(offsets, quat_time)
        org_at_time = _quat_at_timestamp(quats, corrected * 1000.0, org_keys)
        quat = smoothed_quat_center * org_quat_center * org_at_time
        r = image_rotation @ quat.to_rotation_matrix()
        if framebuffer_inverted:
            r[0, 2] *= -1.0
            r[1, 2] *= -1.0
            r[2, 0] *= -1.0
            r[2, 1] *= -1.0
        else:
            r[0, 1] *= -1.0
            r[0, 2] *= -1.0
            r[1, 0] *= -1.0
            r[2, 0] *= -1.0
        if suppress_rotation:
            r = np.eye(3, dtype=np.float64)
            if not has_rolling_shutter:
                matrices[y, :] = 0.0
                matrices[y, 0] = 1.0
                matrices[y, 4] = 1.0
                matrices[y, 8] = 1.0
                continue
        combined = new_k @ r
        try:
            i_r = np.linalg.inv(combined)
        except np.linalg.LinAlgError:
            i_r = np.zeros((3, 3), dtype=np.float64)
        matrices[y, 0:3] = i_r[0, :]
        matrices[y, 3:6] = i_r[1, :]
        matrices[y, 6:9] = i_r[2, :]
    return matrices


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

def _random_quat_dict(n, seed, min_angle_deg=5.0):
    """Sorted-key dict of well-separated rotations (slerp trig branch)."""
    rng = np.random.default_rng(seed)
    keys = (np.arange(n) * 1000).tolist()
    vecs = rng.normal(size=(n, 3))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    angles = np.deg2rad(min_angle_deg + rng.uniform(0.0, 30.0, size=n))
    rots = Rotation.from_rotvec(vecs * angles[:, None])
    return {k: Quat64(r) for k, r in zip(keys, rots)}


def _near_parallel_quat_dict(n, seed):
    """Consecutive rotations differ by ~0.05 deg (slerp linear branch)."""
    rng = np.random.default_rng(seed)
    base = Rotation.from_rotvec(rng.normal(size=3) * 0.5)
    keys = (np.arange(n) * 1000).tolist()
    drift = Rotation.from_rotvec([0.001, 0.0, 0.0])
    out = {}
    cur = base
    for k in keys:
        out[k] = Quat64(cur)
        cur = cur * drift
    return out


def _new_k(seed=7):
    rng = np.random.default_rng(seed)
    k = np.array([[900.0, 0.0, 640.0], [0.0, 910.0, 360.0], [0.0, 0.0, 1.0]])
    # small perturbation keeps it generic yet well-conditioned
    return k + rng.uniform(-1.0, 1.0, size=(3, 3)) * np.array([[1, 1, 20], [1, 1, 20], [0, 0, 0]])


def _image_rotation(seed=11):
    rng = np.random.default_rng(seed)
    return Rotation.from_rotvec(rng.normal(size=3) * 0.1).as_matrix()


def _call_both(**kw):
    quats = kw["quaternions"]
    org_keys = sorted(quats.keys())
    ref = _reference_row_matrices(
        quats, kw["smoothed_quaternions"], kw["offsets"], org_keys,
        kw["smoothed_quat_center"], kw["org_quat_center"],
        kw["image_rotation"], kw["new_k"],
        timestamp_ms=kw["timestamp_ms"], start_ts=kw["start_ts"],
        row_readout_time=kw["row_readout_time"], num_rows=kw["num_rows"],
        has_rolling_shutter=kw["has_rolling_shutter"],
        framebuffer_inverted=kw["framebuffer_inverted"],
        suppress_rotation=kw["suppress_rotation"],
    )
    prod = compute_row_matrices(
        quats, kw["smoothed_quaternions"], kw["offsets"], org_keys,
        kw["smoothed_quat_center"], kw["org_quat_center"],
        kw["image_rotation"], kw["new_k"],
        timestamp_ms=kw["timestamp_ms"], start_ts=kw["start_ts"],
        row_readout_time=kw["row_readout_time"], num_rows=kw["num_rows"],
        has_rolling_shutter=kw["has_rolling_shutter"],
        framebuffer_inverted=kw["framebuffer_inverted"],
        suppress_rotation=kw["suppress_rotation"],
    )
    return ref, prod


def _default_args(**over):
    quats = _random_quat_dict(300, seed=1)
    smoothed = _random_quat_dict(300, seed=2, min_angle_deg=1.0)
    args = dict(
        quaternions=quats,
        smoothed_quaternions=smoothed,
        offsets={},
        smoothed_quat_center=Quat64(Rotation.from_rotvec([0.01, -0.02, 0.005])),
        org_quat_center=Quat64(Rotation.from_rotvec([-0.03, 0.01, 0.0])).inverse(),
        image_rotation=_image_rotation(),
        new_k=_new_k(),
        timestamp_ms=33.7,
        start_ts=33.7 - 0.008,
        row_readout_time=0.008 / 240,
        num_rows=240,
        has_rolling_shutter=True,
        framebuffer_inverted=False,
        suppress_rotation=False,
    )
    args.update(over)
    return args


# ----------------------------------------------------------------------
# Row matrices: batched vs the old loop
# ----------------------------------------------------------------------

class TestComputeRowMatrices:
    def test_rolling_shutter_matches_loop(self):
        args = _default_args()
        ref, prod = _call_both(**args)
        assert prod.shape == (240, 14)
        assert prod.dtype == np.float32
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)

    def test_global_shutter_matches_loop(self):
        args = _default_args(num_rows=1, has_rolling_shutter=False,
                             row_readout_time=0.0)
        ref, prod = _call_both(**args)
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)

    def test_framebuffer_inverted_matches_loop(self):
        args = _default_args(framebuffer_inverted=True)
        ref, prod = _call_both(**args)
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)

    def test_suppress_rotation_rs_matches_loop(self):
        args = _default_args(suppress_rotation=True)
        ref, prod = _call_both(**args)
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)

    def test_suppress_rotation_global_shutter_is_identity_rows(self):
        args = _default_args(suppress_rotation=True, num_rows=1,
                             has_rolling_shutter=False, row_readout_time=0.0)
        ref, prod = _call_both(**args)
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)
        np.testing.assert_allclose(prod[0, :9], np.eye(3).ravel(), rtol=0, atol=0)

    def test_with_sync_offsets_matches_loop(self):
        offsets = {10_000: 1.5, 60_000: -2.0, 120_000: 0.75}
        args = _default_args(offsets=offsets)
        ref, prod = _call_both(**args)
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)

    def test_sync_offset_clamp_matches_loop(self):
        # row timestamps far outside the offset curve: both sides must clamp
        offsets = {500_000: 3.0, 600_000: 4.0}
        args = _default_args(offsets=offsets)
        ref, prod = _call_both(**args)
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)

    def test_gyro_time_clamp_matches_loop(self):
        # row lookups before the first and after the last gyro key
        args = _default_args(timestamp_ms=0.0, start_ts=-0.01)
        ref, prod = _call_both(**args)
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)

    def test_near_parallel_slerp_branch_matches_loop(self):
        quats = _near_parallel_quat_dict(300, seed=3)
        smoothed = _near_parallel_quat_dict(300, seed=4)
        args = _default_args(quaternions=quats, smoothed_quaternions=smoothed)
        ref, prod = _call_both(**args)
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)

    def test_single_gyro_key(self):
        quats = {50_000: Quat64(Rotation.from_rotvec([0.1, 0.2, 0.3]))}
        args = _default_args(quaternions=quats)
        ref, prod = _call_both(**args)
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)


# ----------------------------------------------------------------------
# Batched quaternion lookup vs the scalar helper
# ----------------------------------------------------------------------

class TestQuatsAtTimestampBatch:
    def test_matches_scalar_across_range(self):
        quats = _random_quat_dict(200, seed=5)
        keys = sorted(quats.keys())
        ts = np.linspace(-500.0, 200_500.0, 401)  # includes both clamps
        batch = _quats_at_timestamp_batch(quats, keys, ts)
        for i, t in enumerate(ts):
            scalar = _quat_at_timestamp(quats, float(t), keys)
            np.testing.assert_allclose(
                batch[i], scalar._rot.as_quat(), rtol=0, atol=1e-12)

    def test_exact_key_hit_returns_key_value(self):
        quats = _random_quat_dict(50, seed=6)
        keys = sorted(quats.keys())
        ts = np.array([keys[10], keys[20]], dtype=np.float64)
        batch = _quats_at_timestamp_batch(quats, keys, ts)
        np.testing.assert_allclose(
            batch[0], quats[keys[10]]._rot.as_quat(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            batch[1], quats[keys[20]]._rot.as_quat(), rtol=0, atol=1e-12)


class TestOffsetAtTimestampBatch:
    def test_matches_scalar(self):
        offsets = {10_000: 1.5, 60_000: -2.0, 120_000: 0.75}
        ts = np.linspace(-5.0, 130.0, 300)
        batch = _offset_at_timestamp_batch(offsets, ts)
        for i, t in enumerate(ts):
            assert batch[i] == GyroSource.offset_at_timestamp(offsets, float(t))

    def test_empty_offsets_is_zero(self):
        batch = _offset_at_timestamp_batch({}, np.array([1.0, 2.0]))
        np.testing.assert_allclose(batch, 0.0, atol=0)

    def test_single_key(self):
        batch = _offset_at_timestamp_batch({42_000: 2.5}, np.array([1.0, 999.0]))
        np.testing.assert_allclose(batch, 2.5, atol=0)


# ----------------------------------------------------------------------
# ComputeParams lookup-table cache
# ----------------------------------------------------------------------

class TestQuatLookupTable:
    def test_table_matches_direct_batch(self):
        from pygyroflow.stabilization.compute_params import ComputeParams
        cp = ComputeParams()
        cp.quaternions = _random_quat_dict(50, seed=8)
        keys, vals = cp.quat_lookup_table()
        ts = np.array([20_000.5, 5_000.0, 999_999.0])
        from_table = _quats_at_timestamp_table(keys, vals, ts)
        from_dict = _quats_at_timestamp_batch(cp.quaternions, sorted(cp.quaternions), ts)
        np.testing.assert_allclose(from_table, from_dict, rtol=0, atol=0)

    def test_table_is_cached_per_instance(self):
        from pygyroflow.stabilization.compute_params import ComputeParams
        cp = ComputeParams()
        cp.quaternions = _random_quat_dict(50, seed=8)
        t1 = cp.quat_lookup_table()
        assert cp.quat_lookup_table() is t1

    def test_table_invalidates_on_dict_replacement(self):
        from pygyroflow.stabilization.compute_params import ComputeParams
        cp = ComputeParams()
        cp.quaternions = _random_quat_dict(50, seed=8)
        t1 = cp.quat_lookup_table()
        cp.quaternions = _random_quat_dict(60, seed=9)
        t2 = cp.quat_lookup_table()
        assert t2 is not t1
        assert len(t2[0]) == 60


class TestComputeRowMatricesWithTable:
    def test_precomputed_table_matches_dict_path(self):
        from pygyroflow.stabilization.compute_params import ComputeParams
        args = _default_args()
        cp = ComputeParams()
        cp.quaternions = args["quaternions"]
        table = cp.quat_lookup_table()
        org_keys = sorted(args["quaternions"].keys())
        prod = compute_row_matrices(
            args["quaternions"], args["smoothed_quaternions"], args["offsets"],
            org_keys, args["smoothed_quat_center"], args["org_quat_center"],
            args["image_rotation"], args["new_k"],
            timestamp_ms=args["timestamp_ms"], start_ts=args["start_ts"],
            row_readout_time=args["row_readout_time"], num_rows=args["num_rows"],
            has_rolling_shutter=args["has_rolling_shutter"],
            framebuffer_inverted=args["framebuffer_inverted"],
            suppress_rotation=args["suppress_rotation"],
            quat_table=table,
        )
        ref = _reference_row_matrices(
            args["quaternions"], args["smoothed_quaternions"], args["offsets"],
            org_keys, args["smoothed_quat_center"], args["org_quat_center"],
            args["image_rotation"], args["new_k"],
            timestamp_ms=args["timestamp_ms"], start_ts=args["start_ts"],
            row_readout_time=args["row_readout_time"], num_rows=args["num_rows"],
            has_rolling_shutter=args["has_rolling_shutter"],
            framebuffer_inverted=args["framebuffer_inverted"],
            suppress_rotation=args["suppress_rotation"],
        )
        np.testing.assert_allclose(prod, ref, rtol=0, atol=1e-6)
