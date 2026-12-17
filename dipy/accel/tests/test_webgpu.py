import numpy.testing as npt
import pytest

from dipy.accel.webgpu import (
    default_device,
    find_device,
    have_wgpu,
    is_software_adapter,
    request_device,
    wgpu,
)

needs_wgpu = pytest.mark.skipif(not have_wgpu, reason="wgpu not installed")


def _adapter():
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        pytest.skip("no WebGPU adapter")
    return adapter


@needs_wgpu
def test_request_device_buffer_limits():
    adapter = _adapter()
    device = request_device(allow_software=True)
    for name in ("max-buffer-size", "max-storage-buffer-binding-size"):
        npt.assert_equal(device.limits[name], adapter.limits[name])


@needs_wgpu
def test_request_device_required_features():
    adapter = _adapter()
    npt.assert_raises(
        RuntimeError,
        request_device,
        features=("dipy-no-such-feature",),
        allow_software=True,
    )
    if "shader-f16" not in adapter.features:
        pytest.skip("adapter does not support shader-f16")
    device = request_device(features=("shader-f16",), allow_software=True)
    npt.assert_("shader-f16" in device.features)


@needs_wgpu
def test_request_device_optional_features():
    adapter = _adapter()
    absent = "dipy-no-such-feature"
    device = request_device(
        optional_features=(absent, "shader-f16"), allow_software=True
    )
    npt.assert_(absent not in device.features)
    npt.assert_equal("shader-f16" in device.features, "shader-f16" in adapter.features)


@needs_wgpu
def test_fallback_adapter_is_software():
    try:
        fallback = wgpu.gpu.request_adapter_sync(force_fallback_adapter=True)
    except RuntimeError:
        fallback = None
    if fallback is None:
        pytest.skip("no fallback adapter")
    npt.assert_(is_software_adapter(fallback))


@needs_wgpu
def test_request_device_rejects_software():
    if not is_software_adapter(_adapter()):
        pytest.skip("default adapter is a hardware GPU")
    npt.assert_raises(RuntimeError, request_device)


@needs_wgpu
def test_find_device():
    _adapter()
    npt.assert_(find_device(features=("dipy-no-such-feature",)) is None)
    npt.assert_(find_device(allow_software=True) is not None)


@needs_wgpu
def test_default_device_is_shared():
    device = default_device(required=False)
    if device is None:
        npt.assert_raises(RuntimeError, default_device)
    else:
        npt.assert_(default_device() is device)
