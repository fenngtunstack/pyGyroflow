"""真机 GPU 验证脚本 — 在有真实 GPU 的机器上跑，输出现成可回传的报告。

用法（仓库根目录）::

    python tests/verify_gpu_hardware.py

五块内容：
  [1] 适配器指纹（llvmpipe/lavapipe/SwiftShader = 软件渲染，结果无效）
  [2] 正确性 6 项（identity 逐位 / 鱼眼容差 / 核对照 / u32 打包 /
      灰度平面 / u16 分支）
  [3] 性能 GPU vs CPU（512² 与 1080p，毫秒/帧）
  [4] 10-bit + GPU 组合（uint16 路径首次真机验证）
  [5] 汇总（整段回传即可）

不需要 pytest；每块独立 try/except，一块失败不影响其余。
"""

from __future__ import annotations

import sys
import time

import numpy as np

from pygyroflow.stabilization import ComputeParams, FrameTransform, cpu_undistort
from pygyroflow.types.quaternion import Quat64

RESULTS: list[tuple[str, str, bool, str]] = []  # (section, name, ok, detail)


def _adapter_info(ad) -> dict:
    """Adapter fingerprint across wgpu versions.

    0.32 renamed ``request_adapter_info()`` to the ``.info`` property —
    the getattr-with-default used to silently return an empty dict, which
    cascaded into SKIP for both the fingerprint and the perf assertions.
    Fallback chain: .info → request_adapter_info() → enumerate_adapters.
    """
    attempts = []
    info_attr = getattr(ad, "info", None)
    if info_attr is not None:
        attempts.append(lambda: info_attr if isinstance(info_attr, dict) else dict(info_attr))
    req = getattr(ad, "request_adapter_info", None)
    if req is not None:
        attempts.append(lambda: dict(req()))
    for get in attempts:
        try:
            info = get()
            if info:
                return info
        except Exception:
            continue
    try:
        import wgpu

        for a in wgpu.gpu.enumerate_adapters_sync():
            # enumerate 的适配器对象走同样的属性链；只查第一块
            #（request_adapter 选中的就是它，同一物理设备）。
            info_attr = getattr(a, "info", None)
            if info_attr is not None:
                info = info_attr if isinstance(info_attr, dict) else dict(info_attr)
                if info:
                    return info
            req = getattr(a, "request_adapter_info", None)
            if req is not None:
                try:
                    info = dict(req())
                    if info:
                        return info
                except Exception:
                    pass
            break
    except Exception:
        pass
    return {}


def record(section: str, name: str, ok: bool | None, detail: str = "") -> None:
    """ok=False → FAIL，ok=None → SKIP（环境不允许判定，不算失败）。"""
    if ok is None:
        mark = "SKIP"
    else:
        mark = "PASS" if ok else "FAIL"
    RESULTS.append((section, name, ok, detail))
    print(f"  [{mark}] {name}" + (f" — {detail}" if detail else ""))


def section(title: str) -> None:
    print(f"\n=== {title} ===")


# ----------------------------------------------------------------------
# 构造工具（与 tests/test_gpu_undistort.py 同款，自包含）
# ----------------------------------------------------------------------

def _transform(size, coeffs, pitch_rate=0.0):
    quats = {}
    for i in range(30):
        quats[i * 10000] = Quat64.from_euler_angles(pitch_rate * i * 0.001, 0.0, 0.0)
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


def _patch(kp, out_w, channels, max_val=255.0):
    kp.interpolation = 2  # shader 编号：bilinear
    kp.output_stride = out_w * channels
    kp.max_pixel_value = max_val
    kp.pixel_value_limit = max_val
    kp.pix_element_count = channels
    kp.bytes_per_pixel = channels


def _run_gpu(backend, frame, kp, matrices, wgsl):
    return backend.undistort_frame(
        input_frame=frame, kernel_params=kp, matrices=matrices,
        distortion_model_wgsl=wgsl)


# ----------------------------------------------------------------------

def main() -> int:
    print(__doc__)

    # ---- [0] 依赖 ----
    section("[0] 依赖")
    try:
        import wgpu  # noqa: F401
        record("[0]", "wgpu 导入", True, wgpu.__version__ if hasattr(wgpu, "__version__") else "")
    except ImportError as exc:
        record("[0]", "wgpu 导入", False, str(exc))
        print("\n没有 wgpu，后面的都跑不了。pip install wgpu 之后再来。")
        return 1
    try:
        import cv2  # noqa: F401
        record("[0]", "opencv 导入", True)
    except ImportError as exc:
        record("[0]", "opencv 导入", False, str(exc))

    # ---- [1] 适配器指纹 ----
    section("[1] 适配器指纹")
    adapter_info = {}
    try:
        import wgpu
        ad = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if ad is not None:
            adapter_info = _adapter_info(ad)
    except Exception as exc:
        record("[1]", "适配器请求", False, str(exc))

    blob = " ".join(str(v) for v in adapter_info.values()).lower()
    adapter_type = str(adapter_info.get("adapter_type", "")).lower()
    software_markers = ("llvmpipe", "lavapipe", "swiftshader", "software")
    is_software = any(m in blob for m in software_markers) or adapter_type == "cpu"
    if not adapter_info:
        # 本机 lavapipe 就是这种：拿不到指纹 = 无法证明是真硬件
        record("[1]", "适配器信息", None,
               "request_adapter_info 为空——无法自动判定，请人工确认设备名"
               "（真 GPU 的信息不会被隐藏）")
    elif is_software:
        record("[1]", "适配器信息", False,
               f"软件渲染器：{adapter_info}——结果无效")
    else:
        record("[1]", "适配器信息", True, str(adapter_info))
    for k, v in adapter_info.items():
        print(f"        {k} = {v}")

    from pygyroflow.gpu import WgpuBackend
    backend = WgpuBackend()
    if not backend.available:
        print("\n硬件适配器不可用，终止。")
        return 1

    from pygyroflow.stabilization.distortion_models import from_name as dm_from_name

    def wgsl_of(transform):
        return dm_from_name(transform.distortion_model_name).wgsl_functions()

    # ---- [2] 正确性 ----
    section("[2] 正确性（真 GPU）")
    size = 64
    rng = np.random.default_rng(11)

    # 2.1 identity 逐位
    try:
        t = _transform(size, [0.0] * 4)
        frame = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        kp = t.kernel_params
        _patch(kp, size, 3)
        gpu = _run_gpu(backend, frame, kp, t.matrices, wgsl_of(t))
        cpu = cpu_undistort(frame, t, interpolation=0)
        d = int(np.abs(gpu.astype(int) - cpu.astype(int)).max())
        record("[2]", "identity uint8 逐位一致", d == 0, f"max diff {d}")
    except Exception as exc:
        record("[2]", "identity uint8 逐位一致", False, repr(exc))

    # 2.2 鱼眼 ≤2（渐变帧：真实素材相邻像素相关；噪声帧的量化翻转
    # 可到 ~8，≤2 这条容差是按真实素材特性标定的）
    try:
        t = _transform(size, [0.08, 0.02, -0.005, 0.001])
        yy, xx = np.mgrid[0:size, 0:size]
        frame = np.stack([
            (xx * 255 // size + yy).astype(np.uint8),
            (yy * 255 // size + xx // 2).astype(np.uint8),
            ((xx + yy) // 2).astype(np.uint8),
        ], axis=-1)
        kp = t.kernel_params
        _patch(kp, size, 3)
        gpu = _run_gpu(backend, frame, kp, t.matrices, wgsl_of(t))
        cpu = cpu_undistort(frame, t, interpolation=0)
        d = int(np.abs(gpu.astype(int) - cpu.astype(int)).max())
        record("[2]", "鱼眼变换 vs CPU (≤2)", d <= 2, f"max diff {d}")
    except Exception as exc:
        record("[2]", "鱼眼变换 vs CPU (≤2)", False, repr(exc))

    # 2.3 packed u32 == f32 上传（P2-8 新路径）
    try:
        t = _transform(size, [0.08, 0.02, -0.005, 0.001])
        frame = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
        kp = t.kernel_params
        _patch(kp, size, 3)
        gpu_u8 = _run_gpu(backend, frame, kp, t.matrices, wgsl_of(t))
        gpu_f32 = _run_gpu(backend, frame.astype(np.float32), kp,
                           t.matrices, wgsl_of(t))
        same = np.array_equal(
            gpu_u8, np.clip(gpu_f32, 0, 255).astype(np.uint8))
        record("[2]", "u32 打包 == f32 上传（逐位）", same)
    except Exception as exc:
        record("[2]", "u32 打包 == f32 上传（逐位）", False, repr(exc))

    # 2.4 灰度平面路径
    try:
        t = _transform(size, [0.0] * 4, pitch_rate=0.0)
        frame = rng.integers(0, 255, (size, size), dtype=np.uint8)
        kp = t.kernel_params
        _patch(kp, size, 1)
        gpu = _run_gpu(backend, frame, kp, t.matrices, wgsl_of(t))
        cpu = cpu_undistort(frame, t, interpolation=0)
        same = np.array_equal(gpu.reshape(cpu.shape[:2]), cpu[:, :, 0])
        record("[2]", "灰度打包逐位一致", same)
    except Exception as exc:
        record("[2]", "灰度打包逐位一致", False, repr(exc))

    # 2.5 u16 分支（10-bit + GPU，真机首验）
    try:
        t = _transform(size, [0.08, 0.02, -0.005, 0.001])
        frame = rng.integers(2000, 60000, (size, size, 3), dtype=np.uint16)
        kp = t.kernel_params
        _patch(kp, size, 3, max_val=65535.0)
        gpu = _run_gpu(backend, frame, kp, t.matrices, wgsl_of(t))
        ok = gpu.dtype == np.uint16 and int(gpu.max()) > 255
        record("[2]", "uint16 分支 (10-bit)", ok,
               f"dtype {gpu.dtype}, max {int(gpu.max())}")
    except Exception as exc:
        record("[2]", "uint16 分支 (10-bit)", False, repr(exc))

    # ---- [3] 性能 GPU vs CPU ----
    section("[3] 性能（毫秒/帧，越小越好）")
    software_render = is_software or not adapter_info
    if software_render:
        print("  [SKIP] 性能对比 — 软件渲染器上 GPU 必然慢于 CPU"
              "（0.7x 左右），数字仅参考，真 GPU 上才会翻转")
    try:
        for w in (512, 1080):
            size = w
            t = _transform(size, [0.08, 0.02, -0.005, 0.001])
            frame = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
            kp = t.kernel_params
            _patch(kp, size, 3)
            # GPU
            _run_gpu(backend, frame, kp, t.matrices, wgsl_of(t))  # warmup
            n = 10 if size >= 1080 else 30
            t0 = time.perf_counter()
            for _ in range(n):
                _run_gpu(backend, frame, kp, t.matrices, wgsl_of(t))
            gpu_ms = (time.perf_counter() - t0) / n * 1000
            # CPU（同一变换，bilinear）
            cpu_undistort(frame, t, interpolation=0)  # warmup
            t0 = time.perf_counter()
            for _ in range(max(3, n // 3)):
                cpu_undistort(frame, t, interpolation=0)
            cpu_ms = (time.perf_counter() - t0) / max(3, n // 3) * 1000
            ok = None if software_render else gpu_ms < cpu_ms
            record("[3]", f"{size}x{size} GPU vs CPU", ok,
                   f"GPU {gpu_ms:.1f} ms | CPU {cpu_ms:.1f} ms | "
                   f"{cpu_ms / gpu_ms:.2f}x")
    except Exception as exc:
        record("[3]", "性能量测", False, repr(exc))

    # ---- [4] 10-bit + GPU（uint16 真实管线段） ----
    section("[4] 10-bit + GPU")
    try:
        size = 256
        t = _transform(size, [0.08, 0.02, -0.005, 0.001])
        # 10-bit 级渐变（u16 全量程）
        yy, xx = np.mgrid[0:size, 0:size]
        base = (3000 + (xx * 300 + yy * 100)).astype(np.uint16)
        frame = np.repeat(base[..., None], 3, axis=2)
        kp = t.kernel_params
        _patch(kp, size, 3, max_val=65535.0)
        out = _run_gpu(backend, frame, kp, t.matrices, wgsl_of(t))
        nlev = len(np.unique(out[:, :, 0]))
        flat = nlev <= 4
        record("[4]", "uint16 层级不塌缩", (not flat) and nlev >= 60,
               f"levels {nlev} (输入 {len(np.unique(base))})")
    except Exception as exc:
        record("[4]", "uint16 层级不塌缩", False, repr(exc))

    # ---- [5] 汇总 ----
    section("[5] 汇总")
    n_pass = sum(1 for r in RESULTS if r[2] is True)
    n_fail = sum(1 for r in RESULTS if r[2] is False)
    n_skip = sum(1 for r in RESULTS if r[2] is None)
    print(f"共 {len(RESULTS)} 项检查：{n_pass} PASS / {n_fail} FAIL / "
          f"{n_skip} SKIP")
    for sec, name, ok, detail in RESULTS:
        if ok is False:
            print(f"  ✗ [{sec}] {name}: {detail}")
    print("\n请把本脚本从 [1] 到 [5] 的完整输出整段回传（含适配器指纹与"
          "性能数字），据此更新 P2-8 台账的真机列。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
