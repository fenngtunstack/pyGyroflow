"""GPU undistortion backend using wgpu-py.

Provides WgpuBackend which wraps the full GPU pipeline for frame stabilization:
shader compilation, buffer management, compute pass dispatch, and result readback.
Falls back to CPU when wgpu is not available.
"""

from __future__ import annotations

import ctypes
import logging
from collections.abc import Mapping
from typing import Optional

import numpy as np

from pygyroflow.types.errors import GPUError
from pygyroflow.types.kernel_params import KernelParams
from pygyroflow.gpu.shader_builder import build_undistort_shader

log = logging.getLogger(__name__)

# WGSL shader override constants mapped to KernelParams fields.
# These correspond to @id(100)..@id(103) in the WGSL template.
_PIPELINE_CONSTANTS_KEYS = (
    "interpolation",
    "pix_element_count",
    "bytes_per_pixel",
    "flags",
)

# Storage buffers per shader stage that the bind group layouts bind. Upstream
# asks the device for exactly this many (wgpu.rs:193-196).
_STORAGE_BUFFERS_PER_STAGE = 6

# wgpu-py spells limits in kebab case, like the WebGPU spec, in the
# ``limits`` dicts of both the adapter and the device.
_STORAGE_BUFFERS_LIMIT = "max-storage-buffers-per-shader-stage"


def _limit_of(limits, key: str):
    """One limit out of a wgpu-py limits object — a dict, normally."""
    if isinstance(limits, Mapping):
        return limits.get(key)
    return getattr(limits, key, None)


def _required_limits(adapter) -> dict[str, int]:
    """Device limits to ask the adapter for.

    Upstream asks for what its layouts bind, clamped to what the adapter
    has — ``6.min(adapter_limits.max_storage_buffers_per_shader_stage)``
    (wgpu.rs:193-196). The clamp is not optional: asking for more than the
    adapter offers is itself a validation error on the request.

    An adapter that does not publish this limit gets the full request.
    """
    wanted = _STORAGE_BUFFERS_PER_STAGE
    available = _limit_of(
        getattr(adapter, "limits", None), _STORAGE_BUFFERS_LIMIT
    )
    if available is not None:
        wanted = min(wanted, int(available))
    return {_STORAGE_BUFFERS_LIMIT: wanted}


class WgpuBackend:
    """GPU undistortion backend using wgpu-py.

    Loads Gyroflow's WGSL shader and dispatches compute passes for frame
    stabilization.  Initialises lazily so importing this module never fails
    when wgpu is not installed.
    """

    def __init__(self, force_fallback: bool = False) -> None:
        """Initialize the wgpu backend.

        Args:
            force_fallback: If True, request a software/CPU fallback adapter
                (``force_fallback_adapter=True``). Used by headless tests
                without a physical GPU.
        """
        self._device: object | None = None
        self._queue: object | None = None
        self._pipeline_cache: dict[str, object] = {}
        # Per-frame work used to rebuild everything from scratch: the full
        # shader string + sha256, seven GPU buffer allocations, tobytes()
        # copies, and a bind group. Only the *contents* change per frame —
        # the buffers are keyed by size and refilled with queue.write_buffer.
        # Rendering one clip touches one size per kind, so the caches stay
        # tiny; the caps are a guard against unbounded growth across sizes
        # (same pattern as _GRID_CACHE in cpu_undistort).
        self._shader_code_cache: dict[tuple, str] = {}
        self._buffer_cache: dict[tuple, object] = {}
        self._bind_group_cache: dict[tuple, object] = {}
        self._initialized: bool = False
        self._available: Optional[bool] = None
        self._force_fallback: bool = force_fallback

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _ensure_initialized(self) -> None:
        """Lazy initialization of the wgpu device.

        Called automatically before GPU operations.  Sets ``_initialized``
        on success or raises :class:`~pygyroflow.types.errors.GPUError`.
        """
        if self._initialized:
            return

        try:
            import wgpu  # type: ignore[import-untyped]

            adapter = wgpu.gpu.request_adapter_sync(
                power_preference="high-performance",
                force_fallback_adapter=self._force_fallback,
            )
            if adapter is None:
                raise GPUError("No suitable GPU adapter found")

            self._device = adapter.request_device_sync(
                required_limits=_required_limits(adapter)
            )

            # The shader binds its six storage buffers per stage whatever the
            # device was granted — it is upstream's layout. On an adapter
            # with fewer (an old software renderer under wgpu-py 0.33 reports
            # 3) that only comes out at the first bind group layout, i.e.
            # mid-render; say so here instead, so `--gpu` falls back to the
            # CPU path rather than dying on frame one.
            granted = _limit_of(
                getattr(self._device, "limits", None), _STORAGE_BUFFERS_LIMIT
            )
            if granted is not None and int(granted) < _STORAGE_BUFFERS_PER_STAGE:
                self._device = None
                raise GPUError(
                    f"GPU adapter allows {granted} storage buffer(s) per "
                    f"shader stage; the undistort shader binds "
                    f"{_STORAGE_BUFFERS_PER_STAGE}"
                )

            self._queue = self._device.queue
            self._initialized = True
            self._available = True

            info = getattr(adapter, "request_adapter_info", lambda: {})()
            log.info("wgpu device initialized: %s", info)
        except ImportError:
            self._available = False
            raise GPUError(
                "wgpu-py is not installed. Install with: pip install wgpu"
            )
        except Exception as exc:
            self._available = False
            raise GPUError(f"Failed to initialize wgpu: {exc}") from exc

    @property
    def available(self) -> bool:
        """Return True if a wgpu device was successfully initialised."""
        if self._available is None:
            try:
                self._ensure_initialized()
            except GPUError as exc:
                # The caller only learns False from here; the reason — no
                # adapter, too small an adapter, wgpu missing — goes to the
                # log, or `--gpu` falls back to the CPU without a word why.
                log.info("wgpu device not available: %s", exc)
        return self._available is True

    # ------------------------------------------------------------------
    # Pipeline creation
    # ------------------------------------------------------------------

    def _get_or_create_pipeline(
        self,
        shader_code: str,
        pipeline_constants: dict[str, float],
    ) -> object:
        """Return a cached compute pipeline or create a new one.

        The cache key covers the shader source *and* the pipeline constants.
        Keying on the source alone meant the first pipeline built for a given
        distortion model was reused for the rest of the process, so every
        later change to a constant — the interpolation kernel above all — was
        silently dropped.
        """
        import hashlib

        key = hashlib.sha256(
            shader_code.encode()
            + repr(sorted(pipeline_constants.items())).encode()
        ).hexdigest()
        if key in self._pipeline_cache:
            return self._pipeline_cache[key]

        import wgpu  # type: ignore[import-untyped]

        shader_module = self._device.create_shader_module(code=shader_code)

        # Build bind group layout for the compute pipeline (buffer path).
        # Bindings mirror wgpu_undistort.wgsl:
        #   0: uniform   KernelParams
        #   1: storage-r matrices
        #   2: storage-r coeffs
        #   3: storage-r mesh_data
        #   4: storage-r drawing
        #   5: storage-r input_buffer
        #   6: storage-rw output_buffer
        bgl = self._device.create_bind_group_layout(
            entries=[
                {
                    "binding": i,
                    "visibility": wgpu.ShaderStage.COMPUTE,
                    "buffer": {
                        "type": wgpu.BufferBindingType.uniform
                        if i == 0
                        else (
                            wgpu.BufferBindingType.read_only_storage
                            if i != 6
                            else wgpu.BufferBindingType.storage
                        ),
                    },
                }
                for i in range(7)
            ]
        )

        pipeline_layout = self._device.create_pipeline_layout(
            bind_group_layouts=[bgl]
        )

        pipeline = self._device.create_compute_pipeline(
            layout=pipeline_layout,
            compute={
                "module": shader_module,
                "entry_point": "undistort_compute",
                "constants": pipeline_constants,
            },
        )

        self._pipeline_cache[key] = pipeline
        return pipeline

    # ------------------------------------------------------------------
    # Frame processing
    # ------------------------------------------------------------------

    def undistort_frame(
        self,
        input_frame: np.ndarray,
        kernel_params: KernelParams,
        matrices: np.ndarray,
        distortion_model_wgsl: str,
        digital_lens_wgsl: str = "",
        coeffs: np.ndarray | None = None,
        drawing_bytes: bytes = b"",
        mesh_data: np.ndarray | None = None,
    ) -> np.ndarray:
        """Process a single frame through the GPU compute pipeline.

        Args:
            input_frame: Input image, shape (H, W) or (H, W, C), dtype uint8/uint16/float32.
            kernel_params: Populated KernelParams struct (320 bytes).
            matrices: Transform matrices, shape (matrix_count, 14), dtype float32.
            distortion_model_wgsl: WGSL source for distort_point / undistort_point.
            digital_lens_wgsl: WGSL source for digital lens, or empty.
            coeffs: Pre-computed interpolation coefficients (484 floats).
            drawing_bytes: Drawing overlay data.
            mesh_data: Mesh correction data, flat float32 array.

        Returns:
            Stabilised output frame with same dtype and channel count.

        Raises:
            GPUError: If the GPU pipeline fails or wgpu is not available.
        """
        self._ensure_initialized()

        if input_frame.ndim == 2:
            # Greyscale -- treat as (H, W, 1)
            h, w = input_frame.shape
            channels = 1
        elif input_frame.ndim == 3:
            h, w, channels = input_frame.shape
        else:
            raise ValueError(
                f"input_frame must be 2D or 3D, got {input_frame.ndim}D"
            )

        import wgpu  # type: ignore[import-untyped]

        # Input upload format. All integer dtypes used to be promoted to f32
        # (12 B/px for RGB); the prior u32 attempt packed each uint8 into a
        # float32 BIT-PATTERN via view(), which corrupted values
        # (255 -> 3.57e-43). The packed path below is different: four channel
        # BYTES into one u32 word (r | g<<8 | b<<16), unpacked with shifts in
        # the shader — exact integer values, 3-4x less upload traffic. f32
        # upload remains for u16/f32 inputs.
        packed_u32 = input_frame.dtype == np.uint8
        if packed_u32:
            padded, stride_words = _pack_u8_words(input_frame, h, w, channels)
            # In packed mode params.stride counts u32 words per row (the
            # shader's read_input_at indexes words, not channel elements).
            original_stride = kernel_params.stride
            kernel_params.stride = stride_words
        else:
            padded = input_frame.astype(np.float32)

        scalar_type = "f32"

        out_h = kernel_params.output_height
        out_w = kernel_params.output_width

        # Build the shader (cached: the source only changes with the model).
        shader_key = (distortion_model_wgsl, digital_lens_wgsl, packed_u32)
        shader_code = self._shader_code_cache.get(shader_key)
        if shader_code is None:
            shader_code = build_undistort_shader(
                distortion_model_wgsl=distortion_model_wgsl,
                digital_lens_wgsl=digital_lens_wgsl,
                use_buffer_input=True,
                scalar_type=scalar_type,
                input_packed_u32=packed_u32,
            )
            if len(self._shader_code_cache) > 16:
                self._shader_code_cache.clear()
            self._shader_code_cache[shader_key] = shader_code

        # Pipeline constants matching WGSL @id overrides.
        constants = {}
        for i, name in enumerate(_PIPELINE_CONSTANTS_KEYS):
            constants[str(100 + i)] = float(getattr(kernel_params, name))

        pipeline = self._get_or_create_pipeline(shader_code, constants)

        def persistent_buffer(kind: str, nbytes: int, usage, init=b""):
            """Return a cached GPU buffer for (kind, nbytes), creating it on
            first use. Per-frame variation goes through queue.write_buffer,
            not through a new allocation. Sizes are exact — a binding's
            default size is the whole buffer, so rounding up here would
            change what the shader sees. *init* must cover the constant
            contents at creation: an unwritten GPU buffer is garbage, and
            several bindings here never get per-frame writes."""
            key = (kind, nbytes)
            buf = self._buffer_cache.get(key)
            if buf is None:
                buf = self._device.create_buffer(size=nbytes, usage=usage)
                if init:
                    # write_buffer rejects zero-length data, and buffers
                    # written per-frame don't need an init anyway.
                    self._queue.write_buffer(buf, 0, init)
                if len(self._buffer_cache) > 32:
                    self._buffer_cache.clear()
                self._buffer_cache[key] = buf
            return buf

        # Contents change per frame; the allocations do not.
        params_bytes = kernel_params.to_bytes()
        if packed_u32:
            # Restore the caller's struct — the patched stride only exists in
            # the serialized params above; sharing kp across calls must not
            # leak the word stride into a later f32-upload call.
            kernel_params.stride = original_stride
        in_bytes = padded.nbytes
        out_floats = (out_h, out_w, max(channels, 1))
        out_bytes = int(np.prod(out_floats)) * 4
        mat_bytes = matrices.nbytes if matrices.dtype == np.float32 else matrices.astype(np.float32).nbytes

        buf_input = persistent_buffer(
            "input", in_bytes,
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
        )
        # Zero-init once at allocation (the shader overwrites every output
        # pixel, but start clean the same way create_buffer_with_data did).
        buf_output = persistent_buffer(
            "output", out_bytes,
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
            | wgpu.BufferUsage.COPY_DST,
            init=b"\x00" * out_bytes,
        )
        buf_params = persistent_buffer(
            "params", len(params_bytes),
            wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        buf_matrices = persistent_buffer(
            "matrices", mat_bytes,
            wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
        )

        # Coefficients buffer (interpolation lookup table) — constant across
        # frames for the default table; custom tables allocate per call.
        # Upload as float32 (the size AND contents the shader binds).
        if coeffs is None:
            from pygyroflow.gpu.coeffs_table import COEFFS
            coeffs = COEFFS
        coeffs_f32 = np.ascontiguousarray(coeffs, dtype=np.float32)
        if coeffs is COEFFS:
            buf_coeffs = persistent_buffer(
                "coeffs", coeffs_f32.nbytes,
                wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                init=memoryview(coeffs_f32),
            )
        else:
            buf_coeffs = self._device.create_buffer_with_data(
                data=coeffs_f32.tobytes(),
                usage=wgpu.BufferUsage.STORAGE,
            )

        # Mesh data buffer — same policy as coeffs.
        if mesh_data is None:
            buf_mesh = persistent_buffer(
                "mesh", 1024 * 4,
                wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                init=b"\x00" * (1024 * 4),
            )
        else:
            mesh_f32 = np.ascontiguousarray(mesh_data, dtype=np.float32)
            buf_mesh = self._device.create_buffer_with_data(
                data=mesh_f32.tobytes(),
                usage=wgpu.BufferUsage.STORAGE,
            )

        # Drawing buffer (must be at least 16 bytes even if disabled) — the
        # empty case is the steady state for renders without overlays.
        if not drawing_bytes or len(drawing_bytes) < 16:
            buf_drawing = persistent_buffer(
                "drawing", 16,
                wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                init=b"\x00" * 16,
            )
        else:
            buf_drawing = self._device.create_buffer_with_data(
                data=drawing_bytes,
                usage=wgpu.BufferUsage.STORAGE,
            )

        # Staging buffer for CPU readback. No double-buffering: the API
        # returns frame N's pixels from call N, so the map has to complete
        # here either way — a second staging buffer would only add state.
        out_size = out_bytes
        staging = self._buffer_cache.get(("staging", out_size))
        if staging is None:
            staging = self._device.create_buffer(
                size=out_size,
                usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
            )
            if len(self._buffer_cache) > 32:
                self._buffer_cache.clear()
            self._buffer_cache[("staging", out_size)] = staging

        # Per-frame contents: upload without intermediate tobytes() copies
        # (write_buffer accepts anything buffer-compatible).
        self._queue.write_buffer(buf_input, 0, padded)
        self._queue.write_buffer(buf_params, 0, params_bytes)
        if matrices.dtype == np.float32:
            self._queue.write_buffer(buf_matrices, 0, matrices)
        else:
            self._queue.write_buffer(buf_matrices, 0, matrices.astype(np.float32))

        # Bind group: same buffers + same pipeline → reuse it. The key carries
        # the identities of the per-call buffers (custom coeffs/mesh/drawing
        # allocate fresh objects each frame) so a cached bind group can never
        # end up bound to a buffer whose contents were replaced elsewhere.
        bg_key = (
            id(pipeline),
            id(buf_coeffs), id(buf_mesh), id(buf_drawing),
            in_bytes, out_bytes, mat_bytes,
        )
        bind_group = self._bind_group_cache.get(bg_key)
        if bind_group is None:
            bind_group = self._device.create_bind_group(
                layout=pipeline.get_bind_group_layout(0),
                entries=[
                    {"binding": 0, "resource": {"buffer": buf_params}},
                    {"binding": 1, "resource": {"buffer": buf_matrices}},
                    {"binding": 2, "resource": {"buffer": buf_coeffs}},
                    {"binding": 3, "resource": {"buffer": buf_mesh}},
                    {"binding": 4, "resource": {"buffer": buf_drawing}},
                    {"binding": 5, "resource": {"buffer": buf_input}},
                    {"binding": 6, "resource": {"buffer": buf_output}},
                ],
            )
            if len(self._bind_group_cache) > 16:
                self._bind_group_cache.clear()
            self._bind_group_cache[bg_key] = bind_group

        # Dispatch compute pass.
        command_encoder = self._device.create_command_encoder()
        compute_pass = command_encoder.begin_compute_pass()
        compute_pass.set_pipeline(pipeline)
        compute_pass.set_bind_group(0, bind_group, [], None, None)
        workgroups_x = (out_w + 7) // 8
        workgroups_y = (out_h + 7) // 8
        compute_pass.dispatch_workgroups(workgroups_x, workgroups_y, 1)
        compute_pass.end()

        # Copy output to staging buffer for readback.
        command_encoder.copy_buffer_to_buffer(
            buf_output, 0, staging, 0, out_size
        )
        self._queue.submit([command_encoder.finish()])

        # Map and read back.
        staging.map_sync(mode=wgpu.MapMode.READ)
        data = staging.read_mapped()
        staging.unmap()
        result = np.frombuffer(data, dtype=np.float32).reshape(
            out_h, out_w, max(channels, 1)
        )

        # Cast back to original dtype.
        if input_frame.dtype == np.uint8:
            result = np.clip(result, 0, 255).astype(np.uint8)
        elif input_frame.dtype == np.uint16:
            result = np.clip(result, 0, 65535).astype(np.uint16)

        # Squeeze channel dim if input was greyscale.
        if input_frame.ndim == 2:
            result = result[:, :, 0]

        return result

    @staticmethod
    def undistort_frame_cpu_fallback(
        input_frame: np.ndarray,
        transform,
    ) -> np.ndarray:
        """CPU fallback when GPU is not available.

        ``transform`` is a stabilization.FrameTransform (carries both the
        matrices and the kernel params — the old signature passed them
        separately and crashed with TypeError on call).
        """
        from pygyroflow.stabilization.cpu_undistort import cpu_undistort

        return cpu_undistort(input_frame, transform)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _pack_u8_words(frame: np.ndarray, h: int, w: int, channels: int):
    """Pack an 8-bit frame into u32 words for the packed-input shader.

    Layout matches the shader's {input_packed_u32} block: little-endian
    words, channel i in byte i. 3-channel frames get a zero pad byte
    (copy is unavoidable — w*3 is not word aligned); 4-channel frames
    view directly; greyscale packs four pixels per word with each row
    padded to whole words. Returns (words, stride_words_per_row).

    This is byte packing, NOT the bit-reinterpret the removed _pack_to_u32
    did (u8 view()ed as f32 corrupted 255 into 3.57e-43)."""
    if channels == 4:
        contiguous = np.ascontiguousarray(frame)
        return contiguous.view(np.uint32).reshape(h, w), w
    if channels == 1:
        words_per_row = (w + 3) // 4
        buf = np.zeros((h, words_per_row * 4), dtype=np.uint8)
        buf[:, :w] = frame.reshape(h, w)
        return buf.view(np.uint32).reshape(h, words_per_row), words_per_row
    # 3 channels (the common decode path): pad each pixel to 4 bytes.
    padded = np.zeros((h, w, 4), dtype=np.uint8)
    padded[:, :, :3] = frame
    return padded.view(np.uint32).reshape(h, w), w

