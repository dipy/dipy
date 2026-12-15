"""WebGPU devices for DIPY's GPU code (tracking, MeshNet, FFTs, Gibbs)."""

import functools

from dipy.utils.logging import logger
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


def find_device(*, features=(), optional_features=(), allow_software=False):
    """Request a WebGPU device as :func:`request_device`, or return None.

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
    device : wgpu.GPUDevice or None
        None, with the reason logged, if ``wgpu`` is not installed or no
        suitable adapter is found.
    """
    if not have_wgpu:
        logger.info("WebGPU is unavailable: wgpu is not installed.")
        return None
    try:
        return request_device(
            features=features,
            optional_features=optional_features,
            allow_software=allow_software,
        )
    except (RuntimeError, wgpu.GPUError) as e:
        logger.info(f"WebGPU is unavailable: {e}")
        return None


@functools.cache
def _shared_device():
    return find_device()


def default_device(*, required=True):
    """Return the WebGPU device shared by DIPY's GPU functions.

    Pipelines and constant buffers are cached per device, so functions that
    take ``device=None`` use this one rather than requesting a new device on
    each call.

    Parameters
    ----------
    required : bool, optional
        Whether to raise when no GPU is available, rather than return None.

    Returns
    -------
    device : wgpu.GPUDevice or None

    Raises
    ------
    RuntimeError
        If ``required`` and no GPU is available.
    """
    device = _shared_device()
    if device is None and required:
        raise RuntimeError(
            "No WebGPU GPU is available; the log at info level gives the reason."
        )
    return device


def encode_dispatch(encoder, pipeline, buffers, *, device, n_workgroups):
    """Record one compute pass of ``pipeline`` into ``encoder``.

    Parameters
    ----------
    encoder : wgpu.GPUCommandEncoder
        Command encoder that records the pass.
    pipeline : wgpu.GPUComputePipeline
        Pipeline whose bind group 0 is filled with ``buffers``.
    buffers : dict
        Buffer bound to each binding index of group 0.
    device : wgpu.GPUDevice
        Device owning the pipeline and the buffers.
    n_workgroups : int
        Workgroups to run, split over two grid dimensions when there are
        more than one dimension allows (65535).
    """
    group = device.create_bind_group(
        layout=pipeline.get_bind_group_layout(0),
        entries=[{"binding": i, "resource": {"buffer": b}} for i, b in buffers.items()],
    )
    x = min(n_workgroups, 65535)
    cpass = encoder.begin_compute_pass()
    cpass.set_pipeline(pipeline)
    cpass.set_bind_group(0, group)
    cpass.dispatch_workgroups(x, -(-n_workgroups // x), 1)
    cpass.end()
