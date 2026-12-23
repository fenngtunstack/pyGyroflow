"""The wgpu device is asked for the limits the shader needs, and refused
when it cannot get them.

The bind group layouts bind six storage buffers per shader stage — that is
upstream's layout (wgpu.rs:193-196), and upstream asks the device for six,
clamped to what the adapter offers. The port took the device with default
limits instead. What that default is depends on the wgpu version and the
adapter: wgpu-py 0.31 gave this machine's software renderer 16, wgpu-py 0.33
gives the very same renderer 3. With 3 the first bind group layout fails
validation::

    Too many bindings of type StorageBuffers in Stage ShaderStages
    (COMPUTE), limit is 3, count was 6

so a render got that far and died on its first frame. Now the request names
the limit, and a device that ends up with fewer than six is turned away at
initialisation — which is where ``--gpu`` falls back to the CPU, instead of
mid-render.

wgpu-py spells limits in kebab case and hands them out as dicts, both on
the adapter and on the device; the fakes here use exactly that shape.

No GPU is involved: wgpu is replaced by a fake that records the request.
"""

import sys
import types

import pytest

from pygyroflow.gpu.backend import WgpuBackend
from pygyroflow.types.errors import GPUError

LIMIT = "max-storage-buffers-per-shader-stage"


class _FakeAdapter:
    """What ``wgpu.gpu.request_adapter_sync`` returns, as far as the backend
    is concerned. *adapter_max* is what the adapter offers; *device_max* is
    what it then grants (``None``: whatever was asked for)."""

    def __init__(self, adapter_max=None, device_max=None, publish_limits=True):
        if publish_limits:
            self.limits = {LIMIT: adapter_max}
        self.device_max = device_max
        self.device_requests: list[dict] = []
        self.queue = object()

    def request_device_sync(self, **kwargs):
        self.device_requests.append(kwargs)
        asked = kwargs.get("required_limits", {}).get(LIMIT)
        granted = asked if self.device_max is None else self.device_max
        return types.SimpleNamespace(queue=self.queue, limits={LIMIT: granted})

    def request_adapter_info(self):
        return {"adapter": "fake"}


def _backend_with(monkeypatch, adapter) -> WgpuBackend:
    """A backend on *adapter* — and initialise it, so the request is made.

    ``available`` is lazy: nothing talks to wgpu until it is read.
    """
    fake = types.ModuleType("wgpu")
    fake.gpu = types.SimpleNamespace(request_adapter_sync=lambda **kwargs: adapter)
    monkeypatch.setitem(sys.modules, "wgpu", fake)
    backend = WgpuBackend()
    backend.available
    return backend


class TestTheRequest:
    @pytest.mark.parametrize(
        "adapter_max, requested",
        [
            (16, 6),  # wgpu-py 0.31 on this machine's renderer: plenty
            (32, 6),  # never more than the shader uses
            (6, 6),
            (3, 3),   # wgpu-py 0.33 on the same renderer: the most it has
        ],
    )
    def test_it_names_the_limit_and_stays_within_the_adapter(
        self, monkeypatch, adapter_max, requested
    ):
        adapter = _FakeAdapter(adapter_max=adapter_max, device_max=requested)

        _backend_with(monkeypatch, adapter)

        assert adapter.device_requests == [{"required_limits": {LIMIT: requested}}]

    def test_an_adapter_without_published_limits_gets_the_full_request(
        self, monkeypatch
    ):
        adapter = _FakeAdapter(publish_limits=False)
        adapter.device_max = 6

        _backend_with(monkeypatch, adapter)

        assert adapter.device_requests == [{"required_limits": {LIMIT: 6}}]

    def test_an_object_with_attributes_instead_of_a_dict_is_read_too(
        self, monkeypatch
    ):
        adapter = _FakeAdapter(publish_limits=False)
        adapter.limits = types.SimpleNamespace(
            **{"max-storage-buffers-per-shader-stage": 4}
        )
        adapter.device_max = 4

        _backend_with(monkeypatch, adapter)

        assert adapter.device_requests[0]["required_limits"] == {LIMIT: 4}


class TestWhatComesBack:
    def test_a_device_with_enough_is_usable(self, monkeypatch):
        adapter = _FakeAdapter(adapter_max=16, device_max=6)
        backend = _backend_with(monkeypatch, adapter)

        assert backend.available is True
        assert backend._queue is adapter.queue
        # Asked for once; later uses reuse the device.
        for _ in range(3):
            assert backend.available is True
        assert len(adapter.device_requests) == 1

    @pytest.mark.parametrize("granted", [3, 4, 5])
    def test_a_device_with_too_few_is_refused_at_init(self, monkeypatch, granted):
        """Not left to fail at the first bind group layout, mid-render."""
        adapter = _FakeAdapter(adapter_max=3, device_max=granted)

        backend = _backend_with(monkeypatch, adapter)

        assert backend.available is False
        assert backend._device is None

    def test_the_refusal_says_how_short_it_falls(self, monkeypatch):
        from pygyroflow.gpu import backend as backend_module

        adapter = _FakeAdapter(adapter_max=3, device_max=3)
        backend = _backend_with(monkeypatch, adapter)

        with pytest.raises(GPUError, match="allows 3 .* binds 6"):
            backend._ensure_initialized()
        assert backend_module._STORAGE_BUFFERS_PER_STAGE == 6

    def test_a_device_that_does_not_report_limits_is_taken_at_its_word(
        self, monkeypatch
    ):
        adapter = _FakeAdapter(adapter_max=16)
        adapter.request_device_sync = lambda **kwargs: types.SimpleNamespace(
            queue=adapter.queue
        )

        assert _backend_with(monkeypatch, adapter).available is True
