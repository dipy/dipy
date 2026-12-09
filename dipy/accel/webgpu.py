"""WebGPU devices for DIPY's GPU code (tracking, MeshNet, Skyline)."""

from dipy.utils.optpkg import optional_package

wgpu, have_wgpu, _ = optional_package(
    "wgpu",
    min_version="0.31.0",
    trip_msg='WebGPU requires wgpu. Install it with: pip install "dipy[webgpu]"',
)

_BUFFER_LIMITS = ("max-buffer-size", "max-storage-buffer-binding-size")


def is_software_adapter(adapter):
    """Whether ``adapter`` emulates a GPU on the CPU (lavapipe, SwiftShader, WARP).

    Parameters
    ----------
    adapter : wgpu.GPUAdapter
        WebGPU adapter.

    Returns
    -------
    software : bool
    """
    adapter_type = str(adapter.info.get("adapter_type", "")).lower()
    return adapter_type in ("cpu", "software")


def request_device(*, features=(), optional_features=(), allow_software=False):
    """Request a WebGPU device on the most powerful GPU available.

    Buffer size limits are raised to the adapter's maximum: the WebGPU
    defaults (256 MiB buffers, 128 MiB storage bindings) are too small for
    whole-brain volumes.

    Parameters
    ----------
    features : sequence of str, optional
        Features the device must support.
    optional_features : sequence of str, optional
        Features enabled when the adapter supports them.
    allow_software : bool, optional
        Whether to accept an adapter that emulates a GPU on the CPU.

    Returns
    -------
    device : wgpu.GPUDevice

    Raises
    ------
    RuntimeError
        If no adapter is found, the adapter is a software implementation and
        ``allow_software`` is False, or it lacks one of ``features``.
    """
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        raise RuntimeError("No WebGPU adapter found.")
    name = adapter.info.get("device", "unknown")
    if not allow_software and is_software_adapter(adapter):
        raise RuntimeError(
            f"WebGPU adapter {name!r} is a software (CPU) implementation."
        )
    missing = [f for f in features if f not in adapter.features]
    if missing:
        raise RuntimeError(
            f"WebGPU adapter {name!r} does not support: {', '.join(missing)}."
        )
    enabled = [*features, *(f for f in optional_features if f in adapter.features)]
    return adapter.request_device_sync(
        required_features=enabled,
        required_limits={k: adapter.limits[k] for k in _BUFFER_LIMITS},
    )
