"""Batched FFTs on WebGPU.

Three layers, each usable on its own:

- :func:`stockham_wgsl` generates the WGSL of an FFT that runs inside one
  workgroup, to fuse into other kernels (as the Gibbs ringing removal does).
- :func:`encode_fft` records an FFT along one axis of an array held in a GPU
  buffer, so that several transforms and other passes share one submission.
- :func:`fft`, :func:`ifft`, :func:`fft2`, :func:`ifft2`, :func:`fftn`,
  :func:`ifftn`, :func:`rfft` and :func:`irfft` transform numpy arrays, with
  the arguments of their :mod:`scipy.fft` namesakes.

Transforms run in single precision. Each line of a transform is loaded once
into workgroup memory, where every stage of a mixed-radix Stockham FFT runs
with twiddle factors computed in double precision on the host, as VkFFT
does. Lengths are limited to :data:`MAX_LENGTH`; lengths with a large prime
factor are slow, as that factor is transformed directly.
"""

import functools
import math

import numpy as np
from numpy.lib.array_utils import normalize_axis_index

from dipy.accel.webgpu import default_device, encode_dispatch, wgpu

MAX_LENGTH = 512

WGSL_CMUL = """
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
"""

_NORMS = (None, "backward", "ortho", "forward")


def factorize(n):
    """Return the radices of the stages of an FFT of length ``n``.

    Parameters
    ----------
    n : int
        Transform length.

    Returns
    -------
    radices : list of int
        Factors of ``n``: 4s, then 2s, then odd primes.
    """
    radices = []
    for r in (4, 2):
        while n % r == 0:
            radices.append(r)
            n //= r
    p = 3
    while n > 1:
        while n % p == 0:
            radices.append(p)
            n //= p
        p += 2
    return radices


def twiddles(n):
    """Return ``exp(-2 i pi k / n)`` for ``k < n``, computed in double precision.

    Parameters
    ----------
    n : int
        Transform length.

    Returns
    -------
    twiddles : ndarray (n,) of complex64
    """
    return np.exp(-2j * np.pi * np.arange(n) / n).astype(np.complex64)


def workgroup_size(n):
    """Return the workgroup size of the kernels transforming lines of length ``n``.

    Parameters
    ----------
    n : int
        Transform length.

    Returns
    -------
    size : int
        ``n`` rounded up to a multiple of 32, at most 256.
    """
    return min(256, -(-n // 32) * 32)


def stockham_wgsl(n):
    """Return the WGSL of a forward FFT of length ``n`` run by one workgroup.

    Parameters
    ----------
    n : int
        Transform length.

    Returns
    -------
    code : str
        WGSL statements reading ``buf0`` and ending with a workgroup barrier.
        They need ``lid``, constants ``N``, ``WG``, ``TPT = ceil(N / WG)``,
        workgroup arrays ``buf0``, ``buf1``, ``lut`` (:func:`twiddles`) of
        ``N`` ``vec2<f32>``, and ``cmul`` (:data:`WGSL_CMUL`).
    result : str
        Name of the workgroup array holding the spectrum, ``buf0`` or ``buf1``.
    """
    code = []
    bufs = ("buf0", "buf1")
    ns = 1
    radices = factorize(n)
    for i, r in enumerate(radices):
        src, dst = bufs[i % 2], bufs[(i + 1) % 2]
        nr = n // r
        code.append(f"""
  for (var q = 0u; q < TPT; q++) {{
    let t = lid + q * WG;
    if (t < N) {{
      let j = t % {nr}u;
      let m = t / {nr}u;
      let k = j % {ns}u;
      let step = (k + m * {ns}u) * {n // (ns * r)}u;
      var idx = 0u;
      var acc = vec2<f32>(0.0, 0.0);
      for (var r = 0u; r < {r}u; r++) {{
        acc += cmul({src}[j + r * {nr}u], lut[idx]);
        idx += step;
        if (idx >= N) {{
          idx -= N;
        }}
      }}
      {dst}[(j / {ns}u) * {ns * r}u + k + m * {ns}u] = acc;
    }}
  }}
  workgroupBarrier();""")
        ns *= r
    return "".join(code), bufs[len(radices) % 2]


def check_length(n):
    """Raise a ValueError if lines of length ``n`` cannot be transformed.

    Parameters
    ----------
    n : int
        Transform length.
    """
    if not 1 <= n <= MAX_LENGTH:
        raise ValueError(
            f"WebGPU FFTs support lengths from 1 to {MAX_LENGTH}, got {n}."
        )


@functools.cache
def twiddle_buffer(device, n):
    """Return a storage buffer holding :func:`twiddles` of ``n`` on ``device``.

    Parameters
    ----------
    device : wgpu.GPUDevice
        Device owning the buffer.
    n : int
        Transform length.

    Returns
    -------
    buffer : wgpu.GPUBuffer
    """
    return device.create_buffer_with_data(data=twiddles(n), usage="STORAGE")


@functools.cache
def _fft_pipeline(device, n, *, pair, inverse, magnitude):
    wg = workgroup_size(n)
    stages, result = stockham_wgsl(n)
    if pair:
        inputs = """@group(0) @binding(1) var<storage, read> in_a: array<f32>;
@group(0) @binding(2) var<storage, read> in_b: array<f32>;"""
        load = "vec2<f32>(in_a[off], in_b[off])"
    else:
        inputs = "@group(0) @binding(1) var<storage, read> in_c: array<vec2<f32>>;"
        load = "in_c[off]"
    out_type = "f32" if magnitude else "vec2<f32>"
    value = f"{result}[t]"
    if inverse:
        load = f"conj({load})"
        value = f"conj({value})"
    store = f"length({value}) * p.scale" if magnitude else f"{value} * p.scale"
    code = f"""
const N: u32 = {n}u;
const WG: u32 = {wg}u;
const TPT: u32 = {-(-n // wg)}u;

struct Params {{
  lines: u32,
  inner: u32,
  scale: f32,
  _pad: u32,
}};
@group(0) @binding(0) var<uniform> p: Params;
{inputs}
@group(0) @binding(3) var<storage, read_write> out: array<{out_type}>;
@group(0) @binding(4) var<storage, read> lut_in: array<vec2<f32>>;

var<workgroup> buf0: array<vec2<f32>, N>;
var<workgroup> buf1: array<vec2<f32>, N>;
var<workgroup> lut: array<vec2<f32>, N>;
{WGSL_CMUL}
fn conj(a: vec2<f32>) -> vec2<f32> {{
  return vec2<f32>(a.x, -a.y);
}}

@compute @workgroup_size(WG)
fn fft_lines(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {{
  let line = wid.y * nwg.x + wid.x;
  if (line >= p.lines) {{
    return;
  }}
  let base = (line / p.inner) * N * p.inner + line % p.inner;
  for (var q = 0u; q < TPT; q++) {{
    let t = lid + q * WG;
    if (t < N) {{
      let off = base + t * p.inner;
      buf0[t] = {load};
      lut[t] = lut_in[t];
    }}
  }}
  workgroupBarrier();
{stages}
  for (var q = 0u; q < TPT; q++) {{
    let t = lid + q * WG;
    if (t < N) {{
      out[base + t * p.inner] = {store};
    }}
  }}
}}
"""
    module = device.create_shader_module(code=code)
    return device.create_compute_pipeline(
        layout="auto", compute={"module": module, "entry_point": "fft_lines"}
    )


def line_params(shape, axis):
    """Return the lines along ``axis`` of a C-contiguous array of ``shape``.

    Parameters
    ----------
    shape : tuple of int
        Array shape.
    axis : int
        Axis of the lines.

    Returns
    -------
    lines : int
        Number of lines.
    inner : int
        Distance between two consecutive elements of a line, in elements.
    """
    axis = axis % len(shape)
    inner = math.prod(shape[axis + 1 :])
    return math.prod(shape) // shape[axis], inner


def encode_fft(
    encoder,
    src,
    dst,
    *,
    device,
    shape,
    axis,
    inverse=False,
    scale=1.0,
    magnitude=False,
):
    """Record an FFT along one axis of an array held in GPU buffers.

    Parameters
    ----------
    encoder : wgpu.GPUCommandEncoder
        Command encoder that records the transform.
    src : wgpu.GPUBuffer or tuple of two wgpu.GPUBuffer
        C-contiguous complex64 array, or two float32 arrays ``a`` and ``b``
        transformed as ``a + i b``.
    dst : wgpu.GPUBuffer
        Complex64 output array, float32 if ``magnitude``; not ``src``.
    device : wgpu.GPUDevice
        Device owning the buffers.
    shape : tuple of int
        Array shape.
    axis : int
        Axis transformed.
    inverse : bool, optional
        Whether to compute the unscaled inverse transform.
    scale : float, optional
        Factor applied to the result.
    magnitude : bool, optional
        Whether to store the magnitude of the result.
    """
    n = shape[axis]
    check_length(n)
    pair = isinstance(src, tuple)
    pipeline = _fft_pipeline(device, n, pair=pair, inverse=inverse, magnitude=magnitude)
    lines, inner = line_params(shape, axis)
    params = np.array([lines, inner, 0, 0], dtype=np.uint32)
    params[2:3] = np.array([scale], dtype=np.float32).view(np.uint32)
    uniform = device.create_buffer_with_data(data=params, usage="UNIFORM")
    inputs = dict(zip((1, 2), src)) if pair else {1: src}
    buffers = {0: uniform, **inputs, 3: dst, 4: twiddle_buffer(device, n)}
    encode_dispatch(encoder, pipeline, buffers, device=device, n_workgroups=lines)


def _scale(n, *, norm, inverse):
    if norm == "ortho":
        return 1 / math.sqrt(n)
    return 1 / n if inverse == (norm != "forward") else 1.0


def _resize(x, s, axes):
    for n, axis in zip(s, axes):
        if n < 1:
            raise ValueError(f"Invalid number of FFT data points ({n}).")
        size = x.shape[axis]
        if n < size:
            x = np.take(x, np.arange(n), axis=axis)
        elif n > size:
            pad = [(0, 0)] * x.ndim
            pad[axis] = (0, n - size)
            x = np.pad(x, pad)
    return x


def _c2c(x, *, s, axes, norm, inverse, device):
    if norm not in _NORMS:
        raise ValueError(f"norm must be one of {_NORMS}, got {norm!r}.")
    x = np.asarray(x)
    if axes is None:
        axes = range(x.ndim) if s is None else range(x.ndim - len(s), x.ndim)
    axes = [normalize_axis_index(a, x.ndim) for a in axes]
    if len(set(axes)) != len(axes):
        raise ValueError("axes must be unique.")
    if s is not None:
        if len(s) != len(axes):
            raise ValueError("s and axes must have the same length.")
        x = _resize(x, s, axes)
    x = np.ascontiguousarray(x, dtype=np.complex64)
    if x.size == 0:
        return x
    for axis in axes:
        check_length(x.shape[axis])
    device = device or default_device()
    usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC
    bufs = (
        device.create_buffer_with_data(data=x, usage=usage),
        device.create_buffer(size=x.nbytes, usage=usage),
    )
    try:
        encoder = device.create_command_encoder()
        for i, axis in enumerate(axes):
            encode_fft(
                encoder,
                bufs[i % 2],
                bufs[(i + 1) % 2],
                device=device,
                shape=x.shape,
                axis=axis,
                inverse=inverse,
                scale=_scale(x.shape[axis], norm=norm, inverse=inverse),
            )
        device.queue.submit([encoder.finish()])
        out = device.queue.read_buffer(bufs[len(axes) % 2])
        return np.frombuffer(out, dtype=np.complex64).reshape(x.shape).copy()
    finally:
        for buf in bufs:
            buf.destroy()


def fftn(x, *, s=None, axes=None, norm=None, device=None):
    """N-D discrete Fourier transform, as :func:`scipy.fft.fftn`.

    Parameters
    ----------
    x : array_like
        Input array, cast to complex64.
    s : sequence of int, optional
        Length of each transformed axis: the input is cropped or zero-padded.
    axes : sequence of int, optional
        Axes transformed: all, or the last ``len(s)`` ones when ``s`` is given.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode, see :mod:`scipy.fft`.
    device : wgpu.GPUDevice, optional
        Device running the transform: :func:`dipy.accel.webgpu.default_device`
        when not given.

    Returns
    -------
    out : ndarray of complex64
    """
    return _c2c(x, s=s, axes=axes, norm=norm, inverse=False, device=device)


def ifftn(x, *, s=None, axes=None, norm=None, device=None):
    """N-D inverse discrete Fourier transform, as :func:`scipy.fft.ifftn`.

    Parameters
    ----------
    x : array_like
        Input array, cast to complex64.
    s : sequence of int, optional
        Length of each transformed axis: the input is cropped or zero-padded.
    axes : sequence of int, optional
        Axes transformed: all, or the last ``len(s)`` ones when ``s`` is given.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode, see :mod:`scipy.fft`.
    device : wgpu.GPUDevice, optional
        Device running the transform: :func:`dipy.accel.webgpu.default_device`
        when not given.

    Returns
    -------
    out : ndarray of complex64
    """
    return _c2c(x, s=s, axes=axes, norm=norm, inverse=True, device=device)


def fft2(x, *, s=None, axes=(-2, -1), norm=None, device=None):
    """2-D discrete Fourier transform, as :func:`scipy.fft.fft2`.

    See :func:`fftn` for the parameters and the result.
    """
    return fftn(x, s=s, axes=axes, norm=norm, device=device)


def ifft2(x, *, s=None, axes=(-2, -1), norm=None, device=None):
    """2-D inverse discrete Fourier transform, as :func:`scipy.fft.ifft2`.

    See :func:`ifftn` for the parameters and the result.
    """
    return ifftn(x, s=s, axes=axes, norm=norm, device=device)


def fft(x, *, n=None, axis=-1, norm=None, device=None):
    """1-D discrete Fourier transform, as :func:`scipy.fft.fft`.

    Parameters
    ----------
    x : array_like
        Input array, cast to complex64.
    n : int, optional
        Length of the transformed axis: the input is cropped or zero-padded.
    axis : int, optional
        Axis transformed.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode, see :mod:`scipy.fft`.
    device : wgpu.GPUDevice, optional
        Device running the transform: :func:`dipy.accel.webgpu.default_device`
        when not given.

    Returns
    -------
    out : ndarray of complex64
    """
    s = None if n is None else (n,)
    return fftn(x, s=s, axes=(axis,), norm=norm, device=device)


def ifft(x, *, n=None, axis=-1, norm=None, device=None):
    """1-D inverse discrete Fourier transform, as :func:`scipy.fft.ifft`.

    See :func:`fft` for the parameters and the result.
    """
    s = None if n is None else (n,)
    return ifftn(x, s=s, axes=(axis,), norm=norm, device=device)


def rfft(x, *, n=None, axis=-1, norm=None, device=None):
    """1-D discrete Fourier transform of a real input, as :func:`scipy.fft.rfft`.

    Parameters
    ----------
    x : array_like
        Real input array.
    n : int, optional
        Length of the transformed axis: the input is cropped or zero-padded.
    axis : int, optional
        Axis transformed.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode, see :mod:`scipy.fft`.
    device : wgpu.GPUDevice, optional
        Device running the transform: :func:`dipy.accel.webgpu.default_device`
        when not given.

    Returns
    -------
    out : ndarray of complex64
        The ``n // 2 + 1`` non-negative frequency terms.
    """
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise TypeError("x must be a real sequence.")
    out = fft(x, n=n, axis=axis, norm=norm, device=device)
    half = out.shape[axis] // 2 + 1
    return np.take(out, np.arange(half), axis=axis)


def irfft(x, *, n=None, axis=-1, norm=None, device=None):
    """Inverse of :func:`rfft`, as :func:`scipy.fft.irfft`.

    Parameters
    ----------
    x : array_like
        Non-negative frequency terms of a Hermitian spectrum.
    n : int, optional
        Length of the output along ``axis``: ``2 * (m - 1)`` for ``m`` input
        terms when not given.
    axis : int, optional
        Axis transformed.
    norm : {"backward", "ortho", "forward"}, optional
        Normalization mode, see :mod:`scipy.fft`.
    device : wgpu.GPUDevice, optional
        Device running the transform: :func:`dipy.accel.webgpu.default_device`
        when not given.

    Returns
    -------
    out : ndarray of float32
    """
    x = np.moveaxis(np.asarray(x), axis, -1)
    if n is None:
        n = 2 * (x.shape[-1] - 1)
    if n < 1:
        raise ValueError(f"Invalid number of FFT data points ({n}).")
    x = _resize(x, (n // 2 + 1,), (-1,))
    mirror = np.conj(x[..., 1 : (n + 1) // 2][..., ::-1])
    full = np.concatenate([x, mirror], axis=-1)
    out = ifft(full, norm=norm, device=device).real
    return np.ascontiguousarray(np.moveaxis(out, -1, axis))
