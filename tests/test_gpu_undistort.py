"""GPU undistort regression tests (real-hardware).

History: the GPU path went through several real bugs, each fixed and
verified on an Intel UHD 630 (Vulkan):
  1. ``_pack_to_u32`` bit-reinterpreted uint8 channels as float32
     (255 -> ~1.4e-43) — replaced by value-preserving f32 upload.
  2. The interpolation coefficients buffer defaulted to all-zeros
     (every bilinear weight 0) — now uploads the verbatim upstream
     488-entry COEFFS table.
  3. ``safe_area_rect`` stayed (0,0,0,0) while the shader's
     ``draw_safe_area`` dims pixels outside that rect by 0.5x — the
     frame transform now sets it to the full output frame.
  4. Spec-constant ``@id(100..103)`` annotations so pipeline constants
     (interpolation / channel counts / flags) actually bind.

With a real adapter the identity transform is BIT-EXACT vs cpu_undistort.
On machines without a usable adapter the test skips; on CI it is skipped
by policy (see ``_gpu_unavailable_reason``).
"""

from __future__ import annotations

import numpy as np
import pytest

from pygyroflow.types.quaternion import Quat64
from pygyroflow.stabilization import ComputeParams, FrameTransform, cpu_undistort
from pygyroflow.stabilization.cpu_undistort import CPU_TO_UPSTREAM_INTERPOLATION
from pygyroflow.stabilization.distortion_models import from_name as dm_from_name


def _gpu_unavailable_reason() -> str | None:
    """Why the GPU comparisons cannot run here; ``None`` when they can.

    They compare GPU output against the CPU path with tolerances measured on
    real adapters (an Intel UHD 630 over Vulkan; bit-exact on the identity
    transform). A software rasterizer is a different proposition: on this
    machine's llvmpipe, reached through wgpu 0.33's OpenGL backend, the
    fisheye comparison is off by 6/255 against a limit of 2. GitHub's
    runners have no GPU, and which software adapters, if any, their image
    exposes to wgpu is not something these tolerances should rest on: the
    ``ubuntu-latest`` image changes under a repository (GitHub announced its
    move to Ubuntu 26 for October 2026). So on CI the comparisons are
    skipped rather than left to whatever adapter the image happens to
    expose. The device-limit logic itself is covered without a GPU, in
    ``test_gpu_device_limits.py``.
    """
    import os

    if os.environ.get("GITHUB_ACTIONS") == "true":
        return "GPU comparisons need a real adapter (skipped on CI)"
    try:
        from pygyroflow.gpu import WgpuBackend

        if not WgpuBackend().available:
            return "No wgpu adapter that can host the shader"
    except Exception:
        return "No wgpu adapter that can host the shader"
    return None


def _patch_kernel_params(kp, out_w: int, channels: int) -> None:
    """Mirror manager.render()'s GPU kernel-param patching."""
    kp.output_stride = out_w * channels
    kp.max_pixel_value = 255.0
    kp.pixel_value_limit = 255.0
    kp.pix_element_count = channels
    kp.bytes_per_pixel = channels


pytestmark = pytest.mark.skipif(
    _gpu_unavailable_reason() is not None,
    reason=_gpu_unavailable_reason() or "GPU comparisons skipped",
)


class TestGpuUndistort:
    def test_gpu_matches_cpu_uint8_identity(self):
        """GPU undistort of a uint8 identity frame == cpu_undistort."""
        from pygyroflow.gpu import WgpuBackend

        size = 64
        channels = 3
        frame = np.random.default_rng(11).integers(0, 255, (size, size, channels), dtype=np.uint8)

        quats = {}
        for i in range(30):
            quats[i * 10000] = Quat64.from_euler_angles(0.0, 0.0, 0.0)
        cp = ComputeParams(
            width=size, height=size, output_width=size, output_height=size,
            frame_count=30, scaled_fps=100.0, scaled_duration_ms=300.0,
            quaternions=dict(quats), smoothed_quaternions=dict(quats),
            fovs=[1.0] * 30, fov_scale=1.0,
            camera_matrix=np.array([
                [size / 2.0, 0.0, size / 2.0],
                [0.0, size / 2.0, size / 2.0],
                [0.0, 0.0, 1.0],
            ]),
            distortion_coeffs=[0.0] * 12,
            frame_readout_time=0.0,
        )
        transform = FrameTransform.at_timestamp(cp, timestamp_ms=100.0, frame=10)
        # The two paths number their kernels differently; translate, or the
        # comparison is between two different filters.
        cpu_interp = 0
        transform.kernel_params.interpolation = CPU_TO_UPSTREAM_INTERPOLATION[cpu_interp]
        cpu_out = cpu_undistort(frame, transform, interpolation=cpu_interp)

        backend = WgpuBackend()
        kp = transform.kernel_params
        _patch_kernel_params(kp, size, channels)
        model = dm_from_name(transform.distortion_model_name)
        gpu_out = backend.undistort_frame(
            input_frame=frame,
            kernel_params=kp,
            matrices=transform.matrices,
            distortion_model_wgsl=model.wgsl_functions(),
        )

        assert gpu_out.shape == cpu_out.shape
        assert np.array_equal(gpu_out, cpu_out), (
            f"GPU vs CPU max diff {np.abs(gpu_out.astype(int) - cpu_out.astype(int)).max()}"
        )

    def test_gpu_fisheye_distortion_matches_cpu(self):
        """Nonzero fisheye coefficients: GPU vs CPU within rounding."""
        from pygyroflow.gpu import WgpuBackend

        size = 64
        channels = 3
        frame = np.random.default_rng(3).integers(0, 255, (size, size, channels), dtype=np.uint8)

        quats = {}
        for i in range(30):
            quats[i * 10000] = Quat64.from_euler_angles(0.0, 0.0, 0.0)
        cp = ComputeParams(
            width=size, height=size, output_width=size, output_height=size,
            frame_count=30, scaled_fps=100.0, scaled_duration_ms=300.0,
            quaternions=dict(quats), smoothed_quaternions=dict(quats),
            fovs=[1.0] * 30, fov_scale=1.0,
            camera_matrix=np.array([
                [size / 2.0, 0.0, size / 2.0],
                [0.0, size / 2.0, size / 2.0],
                [0.0, 0.0, 1.0],
            ]),
            distortion_coeffs=[0.15, -0.05, 0.02, -0.003] + [0.0] * 8,
            frame_readout_time=0.0,
        )
        transform = FrameTransform.at_timestamp(cp, timestamp_ms=100.0, frame=10)
        # The two paths number their kernels differently; translate, or the
        # comparison is between two different filters.
        cpu_interp = 0
        transform.kernel_params.interpolation = CPU_TO_UPSTREAM_INTERPOLATION[cpu_interp]
        cpu_out = cpu_undistort(frame, transform, interpolation=cpu_interp)

        backend = WgpuBackend()
        kp = transform.kernel_params
        _patch_kernel_params(kp, size, channels)
        model = dm_from_name(transform.distortion_model_name)
        gpu_out = backend.undistort_frame(
            input_frame=frame,
            kernel_params=kp,
            matrices=transform.matrices,
            distortion_model_wgsl=model.wgsl_functions(),
        )

        d = np.abs(gpu_out.astype(int) - cpu_out.astype(int))
        # fisheye Newton iterations run iteratively in WGSL vs our vectorized
        # numpy loop — allow small rounding differences
        assert d.max() <= 2, f"GPU vs CPU fisheye max diff {d.max()}"

class TestGpuInterpolation:
    """The interpolation kernel actually reaches the shader.

    Two independent faults made `--interpolation` a no-op on the GPU:
    `FrameTransform` wrote a hardcoded CPU-convention `2` into
    `KernelParams.interpolation` (the shader reads 2 as *bilinear*, so every
    GPU render was bilinear), and the pipeline cache keyed on the shader
    source alone, so the first kernel built was reused for the whole process
    no matter what constant was asked for.
    """

    SIZE = 96
    CHANNELS = 3

    @staticmethod
    def _scene():
        """A textured frame under a fractionally-sampling transform."""
        import cv2

        from pygyroflow.types.quaternion import Quat64

        size = TestGpuInterpolation.SIZE
        rng = np.random.default_rng(7)
        frame = cv2.GaussianBlur(
            rng.integers(0, 255, (size, size, 3), dtype=np.uint8), (3, 3), 0
        )
        quats = {
            i * 10000: Quat64.from_euler_angles(
                np.deg2rad(1.7), np.deg2rad(0.9), np.deg2rad(0.4)
            )
            for i in range(30)
        }
        cp = ComputeParams(
            width=size, height=size, output_width=size, output_height=size,
            frame_count=30, scaled_fps=100.0, scaled_duration_ms=300.0,
            fovs=[1.0] * 30, fov_scale=1.0,
            camera_matrix=np.array([
                [size / 2.0, 0.0, size / 2.0],
                [0.0, size / 2.0, size / 2.0],
                [0.0, 0.0, 1.0],
            ]),
            distortion_coeffs=[0.15, -0.05, 0.02, -0.003] + [0.0] * 8,
            frame_readout_time=0.0,
            quaternions=dict(quats),
            smoothed_quaternions={k: Quat64.identity() for k in quats},
        )
        return frame, cp

    @classmethod
    def _gpu_frame(cls, backend, frame, cp, upstream_interp):
        size, channels = cls.SIZE, cls.CHANNELS
        transform = FrameTransform.at_timestamp(cp, timestamp_ms=100.0, frame=10)
        kp = transform.kernel_params
        _patch_kernel_params(kp, size, channels)
        kp.interpolation = upstream_interp
        model = dm_from_name(transform.distortion_model_name)
        return backend.undistort_frame(
            input_frame=frame,
            kernel_params=kp,
            matrices=transform.matrices,
            distortion_model_wgsl=model.wgsl_functions(),
        )

    @staticmethod
    def _sharpness(img):
        import cv2

        return cv2.Laplacian(
            cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY), cv2.CV_64F
        ).var()

    def test_default_kernel_is_lanczos4(self):
        """Upstream's default, not the CPU path's 2."""
        from pygyroflow.types.enums import Interpolation

        frame, cp = self._scene()
        kp = FrameTransform.at_timestamp(cp, timestamp_ms=100.0, frame=10).kernel_params
        assert kp.interpolation == int(Interpolation.Lanczos4) == 8

    def test_constant_reaches_the_shader(self):
        """Wider kernels must produce wider kernels, not the same frame."""
        from pygyroflow.gpu import WgpuBackend

        frame, cp = self._scene()
        backend = WgpuBackend()
        bilinear = self._gpu_frame(backend, frame, cp, 2)
        lanczos = self._gpu_frame(backend, frame, cp, 8)
        assert np.abs(bilinear.astype(int) - lanczos.astype(int)).max() > 5

    def test_wider_kernel_is_sharper(self):
        from pygyroflow.gpu import WgpuBackend

        frame, cp = self._scene()
        backend = WgpuBackend()
        bilinear = self._gpu_frame(backend, frame, cp, 2)
        lanczos = self._gpu_frame(backend, frame, cp, 8)
        assert self._sharpness(lanczos) > self._sharpness(bilinear) * 1.2

    @pytest.mark.parametrize("cpu_interp", [0, 1, 2])
    def test_each_kernel_matches_its_cpu_counterpart(self, cpu_interp):
        """Translated through the documented mapping, GPU == CPU.

        Before the fix bicubic and Lanczos4 were off by ~20 levels, because
        the GPU sat on bilinear no matter what was requested.
        """
        from pygyroflow.gpu import WgpuBackend

        frame, cp = self._scene()
        upstream = CPU_TO_UPSTREAM_INTERPOLATION[cpu_interp]
        gpu_out = self._gpu_frame(WgpuBackend(), frame, cp, upstream)
        transform = FrameTransform.at_timestamp(cp, timestamp_ms=100.0, frame=10)
        cpu_out = cpu_undistort(frame, transform, interpolation=cpu_interp)
        assert np.abs(gpu_out.astype(int) - cpu_out.astype(int)).max() <= 3


class TestPackedU32Input:
    """P2-8 high tier: 8-bit frames upload as packed u32 words.

    The shader unpacks the exact integer channel values the planar f32
    upload carried, so both upload formats must decode to identical output
    — the packed path only saves upload traffic (3x for RGB, 4x grey),
    never changes results. The removed _pack_to_u32 failed exactly here:
    it reinterpreted u8 bytes as f32 bit patterns (255 -> 3.57e-43).
    """

    def _transform(self, coeffs=(0.08, 0.02, -0.005, 0.001), size=64, identity=False):
        quats = {
            i * 10000: Quat64.from_euler_angles(
                0.0 if identity else 0.001 * i, 0.0, 0.0)
            for i in range(30)
        }
        cp = ComputeParams(
            width=size, height=size, output_width=size, output_height=size,
            frame_count=30, scaled_fps=100.0, scaled_duration_ms=300.0,
            quaternions=dict(quats), smoothed_quaternions=dict(quats),
            fovs=[1.0] * 30, fov_scale=1.0,
            camera_matrix=np.array([
                [size / 2.0, 0.0, size / 2.0],
                [0.0, size / 2.0, size / 2.0],
                [0.0, 0.0, 1.0],
            ]),
            distortion_coeffs=list(coeffs) + [0.0] * 8,
            frame_readout_time=0.0,
        )
        return FrameTransform.at_timestamp(cp, timestamp_ms=100.0, frame=10)

    def test_packed_output_equals_f32_upload_output(self):
        from pygyroflow.gpu import WgpuBackend

        size = 64
        frame = np.random.default_rng(19).integers(0, 255, (size, size, 3), dtype=np.uint8)
        transform = self._transform(size=size)
        kp = transform.kernel_params
        kp.interpolation = 2
        _patch_kernel_params(kp, size, 3)
        backend = WgpuBackend()
        model = dm_from_name(transform.distortion_model_name)

        gpu_u8 = backend.undistort_frame(
            input_frame=frame, kernel_params=kp, matrices=transform.matrices,
            distortion_model_wgsl=model.wgsl_functions())
        gpu_f32 = backend.undistort_frame(
            input_frame=frame.astype(np.float32), kernel_params=kp,
            matrices=transform.matrices,
            distortion_model_wgsl=model.wgsl_functions())

        assert gpu_u8.dtype == np.uint8
        # Identical decode in, identical math => identical out (the f32
        # clip+cast replicates the u8 path's readback conversion).
        np.testing.assert_array_equal(
            gpu_u8, np.clip(gpu_f32, 0.0, 255.0).astype(np.uint8))

    def test_grey_packed_identity(self):
        """Grey 4-pixels-per-word packing decodes exactly: with an identity
        map the output must equal the input, same bar as the RGB identity
        test. (GPU vs CPU bilinear differ by rounding on non-identity maps
        — fixed-point weights here vs float there — so exact comparison is
        only meaningful at identity.)"""
        from pygyroflow.gpu import WgpuBackend

        size = 64
        frame = np.random.default_rng(23).integers(0, 255, (size, size), dtype=np.uint8)
        transform = self._transform(coeffs=(0.0,) * 4, size=size, identity=True)
        kp = transform.kernel_params
        kp.interpolation = CPU_TO_UPSTREAM_INTERPOLATION[0]
        _patch_kernel_params(kp, size, 1)
        backend = WgpuBackend()
        model = dm_from_name(transform.distortion_model_name)
        gpu_out = backend.undistort_frame(
            input_frame=frame, kernel_params=kp, matrices=transform.matrices,
            distortion_model_wgsl=model.wgsl_functions())
        np.testing.assert_array_equal(gpu_out.reshape(size, size), frame)

    def test_pack_words_layout(self):
        from pygyroflow.gpu.backend import _pack_u8_words

        rgb = np.random.default_rng(29).integers(0, 255, (5, 7, 3), dtype=np.uint8)
        words, stride = _pack_u8_words(rgb, 5, 7, 3)
        assert words.shape == (5, 7) and words.dtype == np.uint32 and stride == 7
        w0 = int(words[0, 0])
        assert (w0 & 0xFF) == rgb[0, 0, 0]
        assert (w0 >> 8) & 0xFF == rgb[0, 0, 1]
        assert (w0 >> 16) & 0xFF == rgb[0, 0, 2]
        assert (w0 >> 24) & 0xFF == 0

        grey = np.random.default_rng(31).integers(0, 255, (5, 7), dtype=np.uint8)
        gwords, gstride = _pack_u8_words(grey, 5, 7, 1)
        assert gstride == 2  # 7 pixels -> 2 words per row
        np.testing.assert_array_equal(gwords.view(np.uint8).reshape(5, 8)[:, :7], grey)
