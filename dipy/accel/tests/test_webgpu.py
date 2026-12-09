import numpy.testing as npt
import pytest

from dipy.accel.webgpu import have_wgpu, is_software_adapter, request_device, wgpu


def _adapter():
    if not have_wgpu:
        pytest.skip("wgpu not installed")
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        pytest.skip("no WebGPU adapter")
    return adapter


def test_request_device_buffer_limits():
    adapter = _adapter()
    device = request_device(allow_software=True)
    for name in ("max-buffer-size", "max-storage-buffer-binding-size"):
        npt.assert_equal(device.limits[name], adapter.limits[name])


def test_request_device_features():
    adapter = _adapter()
    absent = "dipy-no-such-feature"
    npt.assert_raises(
        RuntimeError, request_device, features=(absent,), allow_software=True
    )
    device = request_device(
        optional_features=(absent, "shader-f16"), allow_software=True
    )
    npt.assert_(absent not in device.features)
    npt.assert_equal("shader-f16" in device.features, "shader-f16" in adapter.features)


def test_software_adapter():
    if not have_wgpu:
        pytest.skip("wgpu not installed")
    try:
        fallback = wgpu.gpu.request_adapter_sync(force_fallback_adapter=True)
    except RuntimeError:
        fallback = None
    if fallback is not None:
        npt.assert_(is_software_adapter(fallback))
    if is_software_adapter(_adapter()):
        npt.assert_raises(RuntimeError, request_device)
