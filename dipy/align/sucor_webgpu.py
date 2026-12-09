"""WebGPU backend of SuCor's fluid refinement (Stage 4).

A level of the refinement (see :mod:`dipy.align.sucor`) runs on the GPU in
float32: the difference of the two corrected images, its gradient in the
field, the Gaussian smoothing of the step and the denoise of the field. Each
step reads back two numbers per PE line, the line's sum of squared differences
and its largest step, which decide the step length and when the level ends.
"""

from importlib.resources import files

import numpy as np

from dipy.utils.logging import logger
from dipy.utils.optpkg import optional_package

wgpu, have_wgpu, _ = optional_package(
    "wgpu",
    trip_msg='SuCor on WebGPU requires wgpu. Install it with: pip install "dipy[webgpu]"',
)

WORKGROUP = 64  # as in sucor_kernels.wgsl
# the Params struct of sucor_kernels.wgsl
PARAMS = np.dtype(
    [
        ("s0", "<u4"),
        ("s1", "<u4"),
        ("n", "<u4"),
        ("row", "<u4"),
        ("axis", "<u4"),
        ("radius", "<u4"),
        ("tap0", "<u4"),
        ("n_axes", "<u4"),
        ("ax_a", "<u4"),
        ("ax_b", "<u4"),
        ("pad_u", "<u4", (2,)),
        ("g0", "<f4"),
        ("momentum", "<f4"),
        ("scale", "<f4"),
        ("delta", "<f4"),
        ("dt", "<f4"),
        ("pad_f", "<f4", (3,)),
    ]
)
# entry point -> the bindings it uses, by the names used in ``run_level``
PASSES = {
    "ssd_main": {0: "params", 1: "cdf", 2: "u", 3: "res", 4: "ga", 5: "gb"},
    "grad_main": {0: "params", 1: "cdf", 2: "u", 4: "ga", 5: "gb", 6: "mom"},
    "gauss_main": {0: "params", 7: "src", 8: "dst", 9: "taps"},
    "stats_main": {0: "params", 3: "res", 7: "src", 10: "stats"},
    "update_main": {0: "params", 2: "u", 7: "src"},
    "denoise_main": {0: "params", 7: "src", 8: "dst"},
}

_STATE = {}  # the device and its compiled kernels, made at the first use


def _setup():
    """Create and cache the WebGPU device and compute pipelines.

    Pipelines are cached once created. Failures are not cached so a later
    call can succeed if a GPU adapter becomes available.

    Returns
    -------
    device : wgpu.GPUDevice
        Initialized WebGPU logical device.
    pipelines : dict of str to wgpu.GPUComputePipeline
        Compiled compute pipeline for each entry point in ``PASSES``.

    Raises
    ------
    RuntimeError
        If ``wgpu`` is not installed, no hardware adapter is found, or shader
        compilation fails.
    """
    if "device" in _STATE:
        return _STATE["device"], _STATE["pipelines"]
    if not have_wgpu:
        raise RuntimeError("the wgpu package is not installed")
    try:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is None:
            raise RuntimeError("no WebGPU adapter found")
        info = adapter.info
        if str(info.get("adapter_type", "")).lower() in ("cpu", "software"):
            raise RuntimeError(
                f"the WebGPU adapter {info.get('device', 'unknown')!r} is a "
                "software (CPU) implementation"
            )
        # the default limits (256 MB buffers) are too small for large volumes
        limits = ("max-buffer-size", "max-storage-buffer-binding-size")
        device = adapter.request_device_sync(
            required_limits={k: adapter.limits[k] for k in limits}
        )
        source = files("dipy.align").joinpath("sucor_kernels.wgsl").read_text()
        module = device.create_shader_module(code=source)
        pipelines = {
            name: device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": name}
            )
            for name in PASSES
        }
    except Exception as e:
        raise RuntimeError(str(e)) from e
    logger.info(
        f"SuCor on WebGPU: {info.get('device', 'unknown')} "
        f"({info.get('backend_type', 'unknown')})"
    )
    _STATE["device"], _STATE["pipelines"] = device, pipelines
    return device, pipelines


def unavailable_reason():
    """Return why SuCor cannot run on WebGPU here, or None if available.

    Attempts to initialize a hardware WebGPU adapter and compile SuCor's
    compute shaders, returning a human-readable error message on failure.

    Returns
    -------
    str or None
        None when a hardware WebGPU adapter was found and the kernels
        compiled; otherwise the reason WebGPU cannot be used.

    See Also
    --------
    run_level : Execute one Stage-4 fluid-refinement level on WebGPU.
    """
    try:
        _setup()
    except RuntimeError as e:
        return str(e)
    return None


def _gaussian_taps(sigma):
    """Compute one-sided normalized 1-D Gaussian filter taps.

    Matches the kernel of ``scipy.ndimage.gaussian_filter1d`` truncated at
    four standard deviations.

    Parameters
    ----------
    sigma : float
        Standard deviation of the Gaussian kernel in voxels.

    Returns
    -------
    ndarray, shape (radius + 1,), float32
        Center tap followed by the positive-offset taps.
    """
    r = int(4.0 * sigma + 0.5)
    k = np.exp(-0.5 / (sigma * sigma) * np.arange(-r, r + 1, dtype=np.float64) ** 2)
    return (k / k.sum())[r:].astype(np.float32)


class _Level:
    """GPU buffers and compute passes for one Stage-4 refinement level.

    Parameters
    ----------
    device : wgpu.GPUDevice
        Active WebGPU logical device.
    pipelines : dict of str to wgpu.GPUComputePipeline
        Compiled compute pipelines keyed by WGSL entry point.
    shape : tuple of 3 ints
        PE-last volume shape ``(s0, s1, n)``.
    """

    def __init__(self, device, pipelines, shape):
        self.device, self.pipelines = device, pipelines
        self.shape = s0, s1, n = shape
        self.n_lines = s0 * s1
        self.n_voxels = self.n_lines * n
        self.buffers = []

    def buffer(self, *, data=None, nbytes=None, usage="STORAGE | COPY_SRC | COPY_DST"):
        """Allocate a GPU buffer, optionally initialized from host data.

        Parameters
        ----------
        data : array-like, optional
            Host array whose bytes are uploaded to the new buffer.
        nbytes : int, optional
            Size in bytes when ``data`` is None (clamped to at least 4).
        usage : str or int, optional
            WebGPU buffer usage flags.

        Returns
        -------
        wgpu.GPUBuffer
            Allocated GPU buffer tracked for cleanup by :meth:`close`.
        """
        if data is None:
            buf = self.device.create_buffer(size=max(int(nbytes), 4), usage=usage)
        else:
            buf = self.device.create_buffer_with_data(
                data=memoryview(np.ascontiguousarray(data)).cast("B"), usage=usage
            )
        self.buffers.append(buf)
        return buf

    def grid(self, count):
        """Compute a 2-D workgroup dispatch grid for ``count`` invocations.

        Parameters
        ----------
        count : int
            Total number of shader invocations required.

        Returns
        -------
        dispatch : tuple of 3 ints
            Workgroup counts ``(x, y, 1)`` respecting the 65535 per-axis limit.
        row : int
            Number of invocations per row (``x * WORKGROUP``).
        """
        groups = -(-count // WORKGROUP)
        x = min(max(groups, 1), 65535)
        return (x, -(-groups // x), 1), x * WORKGROUP

    def params(self, count, **values):
        """Create a uniform parameter buffer and dispatch grid for a pass.

        Parameters
        ----------
        count : int
            Number of shader invocations for the pass.
        **values : dict
            Field overrides written into the ``PARAMS`` structured array.

        Returns
        -------
        buf : wgpu.GPUBuffer
            Uniform buffer holding the packed ``PARAMS`` struct.
        grid : tuple of 3 ints
            Workgroup dispatch dimensions ``(x, y, 1)``.
        """
        grid, row = self.grid(count)
        p = np.zeros((), dtype=PARAMS)
        p["s0"], p["s1"], p["n"] = self.shape
        p["row"] = row
        for name, value in values.items():
            p[name] = value
        return self.buffer(data=p, usage="UNIFORM | COPY_DST"), grid

    def bind(self, name, resources):
        """Bind buffers to a named compute pipeline.

        Parameters
        ----------
        name : str
            Entry-point name in ``PASSES``.
        resources : dict
            Mapping from binding names to GPU buffers; ``resources["params"]``
            is the ``(buffer, grid)`` tuple returned by :meth:`params`.

        Returns
        -------
        pipeline : wgpu.GPUComputePipeline
            Compiled compute pipeline.
        group : wgpu.GPUBindGroup
            Bind group attaching ``resources`` at group index 0.
        grid : tuple of 3 ints
            Workgroup dispatch dimensions ``(x, y, 1)``.
        """
        pipeline = self.pipelines[name]
        params, grid = resources["params"]
        entries = [
            {
                "binding": i,
                "resource": {"buffer": params if key == "params" else resources[key]},
            }
            for i, key in PASSES[name].items()
        ]
        group = self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0), entries=entries
        )
        return pipeline, group, grid

    def run(self, passes):
        """Encode and submit a sequence of compute passes to the GPU queue.

        Parameters
        ----------
        passes : sequence of tuple
            Sequence of ``(pipeline, bind_group, grid)`` tuples from
            :meth:`bind`.
        """
        encoder = self.device.create_command_encoder()
        for pipeline, group, grid in passes:
            cpass = encoder.begin_compute_pass()
            cpass.set_pipeline(pipeline)
            cpass.set_bind_group(0, group)
            cpass.dispatch_workgroups(*grid)
            cpass.end()
        self.device.queue.submit([encoder.finish()])

    def read(self, buf, count):
        """Read ``count`` float32 elements back from a GPU buffer.

        Parameters
        ----------
        buf : wgpu.GPUBuffer
            Source GPU buffer with ``COPY_SRC`` usage.
        count : int
            Number of float32 elements to read.

        Returns
        -------
        ndarray, shape (count,), float32
            Host view of the buffer contents.
        """
        data = self.device.queue.read_buffer(buf, size=4 * count)
        return np.frombuffer(data, dtype=np.float32)

    def close(self):
        """Destroy all GPU buffers allocated by this level."""
        for buf in self.buffers:
            buf.destroy()


def run_level(
    cdf_a,
    cdf_b,
    u,
    *,
    sigmas,
    order,
    denoise_axes,
    delta,
    max_step,
    max_steps,
    momentum,
    patience,
    tol,
    denoise_every,
    denoise_iters,
    denoise_dt=0.2,
):
    """Run fluid-regularized descent for one Stage-4 level on the GPU.

    Executes the CDF-SSD residual, field gradient, Gaussian step smoothing,
    heavy-ball momentum update, and periodic Perona-Malik denoising passes in
    float32 on WebGPU until early stopping or ``max_steps``.

    Parameters
    ----------
    cdf_a, cdf_b : ndarray, shape (N, n + 1), float32
        CDFs of the PE+ and PE- lines of the level.
    u : ndarray, shape (s0, s1, n), float32
        Starting field, PE last, with ``s0 * s1 = N``.
    sigmas : sequence of 3 floats
        Gaussian smoothing of the step along each axis of ``u``, in voxels.
    order : sequence of int
        Axes of ``u`` in the order they are smoothed.
    denoise_axes : sequence of int
        Axes of ``u`` the denoise diffuses along.
    delta : float
        Edge scale of the denoise.
    max_step : float
        Largest change of the field in a step, in voxels.
    max_steps : int
        Most steps the level runs.
    momentum : float
        Heavy-ball momentum.
    patience : int
        The level ends after this many steps without a relative improvement
        of the sum of squared differences of ``tol``.
    tol : float
        That relative improvement.
    denoise_every : int
        Steps between two denoises.
    denoise_iters : int
        Diffusion steps of a denoise.
    denoise_dt : float, optional
        Time step of the diffusion.

    Returns
    -------
    u : ndarray, shape (s0, s1, n), float32
        The level's field.
    ssd0, ssd : float
        Mean squared difference at the start and at the last step.
    nit : int
        Steps run.

    See Also
    --------
    unavailable_reason : Check whether WebGPU is available for SuCor.
    """
    if denoise_iters % 2:
        raise ValueError("denoise_iters must be even")
    device, pipelines = _setup()
    lv = _Level(device, pipelines, u.shape)
    nv, nl = lv.n_voxels, lv.n_lines
    den = 4.0 * nv
    try:
        buf = {
            "cdf": lv.buffer(
                data=np.stack([cdf_a, cdf_b]).astype(np.float32, copy=False)
            ),
            "u": lv.buffer(data=np.ascontiguousarray(u, dtype=np.float32)),
            "mom": lv.buffer(data=np.zeros(nv, dtype=np.float32)),
            "stats": lv.buffer(nbytes=8 * nl),
        }
        for name in ("res", "ga", "gb", "t1", "t2"):
            buf[name] = lv.buffer(nbytes=4 * nv)

        voxels = lv.params(nv, g0=1.0 / den, momentum=momentum)
        step_passes = [
            lv.bind("ssd_main", {**buf, "params": voxels}),
            lv.bind("grad_main", {**buf, "params": voxels}),
        ]
        # the step: the momentum smoothed along each axis in turn
        axes = [ax for ax in order if float(sigmas[ax]) > 1e-15]
        taps = [_gaussian_taps(float(sigmas[ax])) for ax in axes]
        if axes:
            buf["taps"] = lv.buffer(data=np.concatenate(taps))
        smooth, tap0 = "mom", 0
        for ax, w in zip(axes, taps):
            dst = "t2" if smooth == "t1" else "t1"
            params = lv.params(nv, axis=ax, radius=len(w) - 1, tap0=tap0)
            step_passes.append(
                lv.bind(
                    "gauss_main",
                    {"params": params, "src": buf[smooth], "dst": buf[dst], **buf},
                )
            )
            smooth, tap0 = dst, tap0 + len(w)
        step_passes.append(
            lv.bind("stats_main", {"params": lv.params(nl), "src": buf[smooth], **buf})
        )

        update_params = lv.params(nv)
        update = lv.bind(
            "update_main", {"params": update_params, "src": buf[smooth], **buf}
        )
        scale_at = PARAMS.fields["scale"][1]

        # the denoise goes back and forth between the field and a spare buffer
        spare = "t2" if smooth == "t1" else "t1"
        dn = list(denoise_axes)
        dn_params = lv.params(
            nv,
            n_axes=len(dn),
            ax_a=dn[0] if dn else 0,
            ax_b=dn[1] if len(dn) > 1 else 0,
            delta=delta,
            dt=denoise_dt,
        )
        there = lv.bind(
            "denoise_main", {"params": dn_params, "src": buf["u"], "dst": buf[spare]}
        )
        back = lv.bind(
            "denoise_main", {"params": dn_params, "src": buf[spare], "dst": buf["u"]}
        )
        denoise = [there, back] * (denoise_iters // 2)

        ssd0 = ssd = None
        nit = 0
        best, since_best = float("inf"), 0
        for step in range(max_steps):
            lv.run(step_passes)
            stats = lv.read(buf["stats"], 2 * nl).reshape(nl, 2)
            ssd = float(stats[:, 0].sum(dtype=np.float64)) / den
            if step == 0:
                ssd0 = ssd
            g_max = stats[:, 1].max()
            scale = np.float32(max_step) / g_max if g_max > 1e-12 else np.float32(1)
            device.queue.write_buffer(
                update_params[0], scale_at, np.float32(scale).tobytes()
            )
            lv.run([update] + (denoise if (step + 1) % denoise_every == 0 else []))

            nit = step + 1
            if ssd < best * (1.0 - tol):
                best, since_best = ssd, 0
            else:
                since_best += 1
            if since_best >= patience:
                break
        out = lv.read(buf["u"], nv).reshape(u.shape).copy()
    finally:
        lv.close()
    return out, ssd0, ssd, nit
