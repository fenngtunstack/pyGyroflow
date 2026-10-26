"""The cpu_undistort map chain stays float32.

The RS path gathers a per-pixel (H, W, 14) matrix view; casting the matrix
stack to float64 first made that array ~929 MB per 4K frame — the main
reason 4K RS renders OOM on 8 GB machines. The stack's f32 is kept for
matrix_count > 1 and only the columns in use are gathered. The single-
matrix (global shutter) path used to stay f64 for byte-identical output;
it now runs f32 too, matching upstream's f32 map chain and halving the
chain's memory traffic.

The reference renders here recompute the map with an explicit f64 cast —
i.e. the old behaviour — so the production path may drift by at most the
f32 map precision (~1e-3 px) plus uint8 rounding: max diff <= 1.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from pygyroflow.stabilization import ComputeParams, FrameTransform, cpu_undistort
from pygyroflow.stabilization.cpu_undistort import (
    _coordinate_grid,
    _rotate_and_distort,
)
from pygyroflow.stabilization.distortion_models import from_name as model_from_name
from pygyroflow.types.quaternion import Quat64

_SIZE = 96
_COEFFS = [0.12, 0.03, -0.01, 0.002]


def _rs_transform(ibis: bool = False) -> FrameTransform:
    quats = {}
    for i in range(30):
        ang = 0.05 * (i - 15) / 15.0
        quats[i * 10000] = Quat64(
            Rotation.from_rotvec([0.02 * np.sin(ang), 0.05 * ang, 0.01 * ang])
        )
    cp = ComputeParams(
        width=_SIZE, height=_SIZE, output_width=_SIZE, output_height=_SIZE,
        frame_count=30, scaled_fps=100.0, scaled_duration_ms=300.0,
        quaternions=dict(quats), smoothed_quaternions=dict(quats),
        fovs=[1.0] * 30, fov_scale=1.0,
        camera_matrix=np.array([
            [_SIZE / 2.0, 0.0, _SIZE / 2.0],
            [0.0, _SIZE / 2.0, _SIZE / 2.0],
            [0.0, 0.0, 1.0],
        ]),
        distortion_coeffs=list(_COEFFS) + [0.0] * 8,
        frame_readout_time=0.02,
    )
    transform = FrameTransform.at_timestamp(cp, timestamp_ms=100.0, frame=10)
    assert transform.matrices.shape[0] == _SIZE, "RS path not taken"
    if ibis:
        transform.matrices[:, 9:14] = (0.2, 0.1, 0.05, 0.3, -0.1)
    transform.kernel_params.interpolation = 2  # shader numbering; CPU path unaffected
    return transform


def _reference_rs_render(frame: np.ndarray, transform: FrameTransform) -> np.ndarray:
    """The pre-f32 behaviour: full-f64 map computation, then cv2.remap."""
    import cv2

    kp = transform.kernel_params
    matrices = transform.matrices.astype(np.float64)
    model = model_from_name(transform.distortion_model_name)
    n = len(matrices)
    ibis_any = bool(np.any(matrices[:, 9:14] != 0.0))

    ys, xs = _coordinate_grid(kp.output_height, kp.output_width)
    xs = xs.astype(np.float64) + float(kp.translation2d[0])
    ys = ys.astype(np.float64) + float(kp.translation2d[1])

    center = matrices[n // 2]
    trial_x, trial_y, trial_valid = _rotate_and_distort(
        xs, ys, center, kp, model, ibis_active=ibis_any)
    horizontal = bool(kp.flags & 16)
    est = np.rint(trial_x) if horizontal else np.rint(trial_y)
    fallback = xs if horizontal else ys
    est = np.where(trial_valid, est, fallback)
    idx = np.clip(est, 0, n - 1).astype(np.int64)
    m = matrices[idx]
    src_x, src_y, valid = _rotate_and_distort(xs, ys, m, kp, model, ibis_active=ibis_any)

    map_x = src_x.astype(np.float32)
    map_y = src_y.astype(np.float32)
    fringe_x = (map_x >= kp.width - 1) & (map_x < kp.width)
    map_x[fringe_x] = np.float32(kp.width - 1) - np.float32(1e-4)
    fringe_y = (map_y >= kp.height - 1) & (map_y < kp.height)
    map_y[fringe_y] = np.float32(kp.height - 1) - np.float32(1e-4)
    sentinel = np.float32(-1e5)
    map_x = np.where(valid, map_x, sentinel)
    map_y = np.where(valid, map_y, sentinel)
    return cv2.remap(
        frame, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )


def _frame() -> np.ndarray:
    """Smooth gradient frame — like real footage, adjacent pixels correlate,
    so a 1/32-px sampling-weight flip moves a pixel by <= 1."""
    yy, xx = np.mgrid[0:_SIZE, 0:_SIZE]
    return np.stack([
        (xx * 255 // _SIZE + yy).astype(np.uint8),
        (yy * 255 // _SIZE + xx // 2).astype(np.uint8),
        ((xx + yy) // 2).astype(np.uint8),
    ], axis=-1)


def _noise_frame() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 255, (_SIZE, _SIZE, 3), dtype=np.uint8)


class TestRsF32Render:
    def test_rs_render_matches_f64_reference(self):
        transform = _rs_transform()
        frame = _frame()
        out = cpu_undistort(frame, transform, interpolation=0)
        ref = _reference_rs_render(frame, transform)
        diff = np.abs(out.astype(int) - ref.astype(int))
        assert diff.max() <= 1, f"max diff {diff.max()}"

    def test_rs_render_with_ibis_matches_f64_reference(self):
        transform = _rs_transform(ibis=True)
        frame = _frame()
        out = cpu_undistort(frame, transform, interpolation=0)
        ref = _reference_rs_render(frame, transform)
        diff = np.abs(out.astype(int) - ref.astype(int))
        assert diff.max() <= 1, f"max diff {diff.max()}"

    def test_noise_frame_only_rare_weight_flips(self):
        """The f32 map differs from f64 by ~1 ulp; cv2.remap quantizes the
        map to 1/32-px fixed-point weights, so a pixel whose quantization
        bucket flips jumps by gradient/32 — large only on noise frames.
        Real footage looks like the gradient frame above; this pins the
        noise-frame case to a rare, bounded number of flips."""
        transform = _rs_transform()
        frame = _noise_frame()
        out = cpu_undistort(frame, transform, interpolation=0)
        ref = _reference_rs_render(frame, transform)
        diff = np.abs(out.astype(int) - ref.astype(int)).max(axis=2)
        flips = int((diff > 2).sum())
        assert flips <= diff.size // 1000, f"{flips} pixels flipped"
        assert diff.max() <= 8, f"max diff {diff.max()}"

    def test_f32_map_stays_within_1e3_px_of_f64(self):
        transform = _rs_transform()
        kp = transform.kernel_params
        model = model_from_name(transform.distortion_model_name)
        ys, xs = _coordinate_grid(_SIZE, _SIZE)
        xs = xs + float(kp.translation2d[0])
        ys = ys + float(kp.translation2d[1])
        m = transform.matrices[_SIZE // 2]
        x32, y32, v32 = _rotate_and_distort(xs, ys, m, kp, model, ibis_active=False)
        x64, y64, v64 = _rotate_and_distort(
            xs.astype(np.float64), ys.astype(np.float64),
            m.astype(np.float64), kp, model, ibis_active=False)
        assert np.array_equal(v32, v64)
        err = np.hypot(x32.astype(np.float64) - x64, y32.astype(np.float64) - y64)
        assert np.nanmax(err) < 1e-3, f"map error {np.nanmax(err)} px"


class TestDistortPointsDtype:
    def test_fisheye_distort_points_preserves_f32(self):
        """f32 in -> f32 out: the f64 forced upcast doubled the map's memory
        traffic and negated the f32 gather savings."""
        from pygyroflow.stabilization.distortion_models.opencv_fisheye import (
            OpenCVFisheyeModel,
        )
        from tests.test_distortion_cv2_parity import _kp

        model = OpenCVFisheyeModel()
        kp = _kp(tuple(_COEFFS))
        x = np.linspace(-0.9, 0.9, 1000, dtype=np.float32)
        y = np.linspace(-0.9, 0.9, 1000, dtype=np.float32)
        z = np.ones(1000, dtype=np.float32)
        fx, fy = model.distort_points(x, y, z, kp)
        assert fx.dtype == np.float32 and fy.dtype == np.float32


class TestEdgePaintTolerance:
    def test_subpixel_map_noise_is_not_painted_as_oob(self):
        """f32 matrix data leaves the identity map's row 0 at y = -9.5e-7
        (f64 single-matrix path). A coordinate-based out-of-frame paint used
        to turn that row black on the f64 path while the f32 RS path kept it
        — the two paths must agree, and neither may paint background for a
        coordinate that edge replication samples happily (upstream clamps
        coordinates and paints only *invalid* pixels). Border rows carry
        Lanczos edge bleed, so compare the two paths, not the source frame.
        """
        from tests.test_e2e import inv_k_matrix, make_kernel_params, transform_with

        frame = _noise_frame()
        rows = []
        for stack_rows in (1, 48):
            m = np.zeros((stack_rows, 14), dtype=np.float32)
            for yy in range(stack_rows):
                m[yy, :9] = inv_k_matrix(40.0, 32.0, 24.0).ravel()
            kp = make_kernel_params()
            if stack_rows > 1:
                kp.matrix_count = stack_rows
            rows.append(cpu_undistort(frame, transform_with(m, kp), interpolation=2))
        single, rs = rows
        for tag, out in (("single(f64)", single), ("rs(f32)", rs)):
            black = int((out[0].max(axis=1) == 0).sum())
            assert black == 0, f"{tag}: row 0 has {black} background pixels"
        diff = np.abs(single[0].astype(int) - rs[0].astype(int))
        assert diff.max() <= 1, f"row 0 paths disagree by {diff.max()}"
