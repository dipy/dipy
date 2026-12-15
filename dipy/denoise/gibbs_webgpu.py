"""WebGPU backend of :func:`dipy.denoise.gibbs.gibbs_removal`.

One workgroup corrects one line of an image: it transforms the line once,
then for each sub-voxel shift computes the lines shifted by +s and -s with a
single inverse FFT (the shifted spectra of a real line are Hermitian, so they
fit in the real and imaginary parts of one transform), all in workgroup
memory. The two corrected images are then combined in the Fourier domain
with :mod:`dipy.accel.webgpu_fft`, without leaving the GPU.
"""

import functools

import numpy as np
import scipy.fft

from dipy.accel.webgpu import default_device, encode_dispatch, wgpu
from dipy.accel.webgpu_fft import (
    WGSL_CMUL,
    check_length,
    encode_fft,
    line_params,
    stockham_wgsl,
    twiddle_buffer,
    workgroup_size,
)

# Bytes of float32 slices corrected per submission. Each chunk needs eight
# times as much GPU memory.
_CHUNK_BYTES = 2**25

_LINES = (
    """
const N: u32 = @N@u;
const WG: u32 = @WG@u;
const TPT: u32 = @TPT@u;
const EVEN: bool = @EVEN@;
const TWO_PI: f32 = 6.283185307179586;
const PI: f32 = 3.141592653589793;

struct Params {
  lines: u32,
  inner: u32,
  n_points: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> shifts: array<f32>;
@group(0) @binding(4) var<storage, read> lut_in: array<vec2<f32>>;

var<workgroup> buf0: array<vec2<f32>, N>;
var<workgroup> buf1: array<vec2<f32>, N>;
var<workgroup> lut: array<vec2<f32>, N>;
// lines shifted by +s in [0, N), by -s in [N, 2N)
var<workgroup> img: array<f32, 2u * N>;
"""
    + WGSL_CMUL
    + """
fn tv(off: u32, k: u32) -> f32 {
  var right = 0.0;
  var left = 0.0;
  for (var m = 0u; m < p.n_points; m++) {
    right += abs(img[off + (k + m + 1u) % N] - img[off + (k + m) % N]);
    left += abs(img[off + (k + N - m) % N] - img[off + (k + 2u * N - m - 1u) % N]);
  }
  return min(right, left);
}

@compute @workgroup_size(WG)
fn gibbs_lines(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let line = wid.y * nwg.x + wid.x;
  if (line >= p.lines) {
    return;
  }
  let base = (line / p.inner) * N * p.inner + line % p.inner;
  let nf = f32(N);
  let n_pos = (N - 1u) / 2u + 1u;

  var xs: array<f32, TPT>;
  var spec: array<vec2<f32>, TPT>;
  var isp: array<f32, TPT>;
  var isn: array<f32, TPT>;
  var tvp: array<f32, TPT>;
  var tvn: array<f32, TPT>;
  var sp: array<f32, TPT>;
  var sn: array<f32, TPT>;

  for (var q = 0u; q < TPT; q++) {
    let t = lid + q * WG;
    if (t < N) {
      let v = src[base + t * p.inner];
      xs[q] = v;
      buf0[t] = vec2<f32>(v, 0.0);
      img[t] = v;
      lut[t] = lut_in[t];
    }
  }
  workgroupBarrier();
@FORWARD@
  // read by every thread rather than shared, to fit N = 512 in 16 KiB
  let nyquist = @SPECTRUM@[N / 2u].x;
  // enforce the Hermitian symmetry of the spectrum of a real line, so that
  // the inverse transforms of its shifted copies are exactly real
  for (var q = 0u; q < TPT; q++) {
    let t = lid + q * WG;
    if (t < N) {
      let a = @SPECTRUM@[t];
      let b = @SPECTRUM@[(N - t) % N];
      spec[q] = 0.5 * vec2<f32>(a.x + b.x, a.y - b.y);
      let v = tv(0u, t);
      tvp[q] = v;
      tvn[q] = v;
      isp[q] = xs[q];
      isn[q] = xs[q];
      sp[q] = 0.0;
      sn[q] = 0.0;
    }
  }
  workgroupBarrier();

  for (var i = 0u; i < arrayLength(&shifts); i++) {
    let s = shifts[i];
    // Z = A + iB, with A and B the spectrum shifted by +s and -s: the
    // inverse transform of Z, computed as conj(fft(conj(Z))) / N, holds the
    // line shifted by +s in its real part and by -s in its imaginary part.
    // For even N, the Nyquist term has no Hermitian pair and adds
    // +-i nyquist sin(pi s) (-1)^k / N to both lines.
    var q2 = 0.0;
    if (EVEN) {
      let a = nyquist * sin(PI * s) / nf;
      q2 = a * a;
    }
    for (var q = 0u; q < TPT; q++) {
      let j = lid + q * WG;
      if (j < N) {
        var z: vec2<f32>;
        if (EVEN && j == N / 2u) {
          let g = spec[q].x * cos(PI * s);
          z = vec2<f32>(g, g);
        } else {
          let f = select(f32(j), f32(j) - nf, j >= n_pos) / nf;
          let th = TWO_PI * f * s;
          z = (cos(th) + sin(th))
            * vec2<f32>(spec[q].x - spec[q].y, spec[q].x + spec[q].y);
        }
        buf0[j] = vec2<f32>(z.x, -z.y);
      }
    }
    workgroupBarrier();
@FORWARD@
    for (var q = 0u; q < TPT; q++) {
      let k = lid + q * WG;
      if (k < N) {
        let z = @SPECTRUM@[k] / nf;
        img[k] = sqrt(z.x * z.x + q2);
        img[N + k] = sqrt(z.y * z.y + q2);
      }
    }
    workgroupBarrier();
    for (var q = 0u; q < TPT; q++) {
      let k = lid + q * WG;
      if (k < N) {
        let vp = tv(0u, k);
        if (tvp[q] > vp) {
          tvp[q] = vp;
          isp[q] = img[k];
          sp[q] = s;
        }
        let vn = tv(N, k);
        if (tvn[q] > vn) {
          tvn[q] = vn;
          isn[q] = img[N + k];
          sn[q] = s;
        }
      }
    }
  }

  for (var q = 0u; q < TPT; q++) {
    let k = lid + q * WG;
    if (k < N) {
      let total = sp[q] + sn[q];
      var out = xs[q];
      if (total != 0.0) {
        out = (isp[q] - isn[q]) / total * sn[q] + isn[q];
      }
      dst[base + k * p.inner] = out;
    }
  }
}
"""
)

_COMBINE = """
struct Shape {
  size: u32,
  m: u32,
  n: u32,
  _pad: u32,
};
@group(0) @binding(0) var<uniform> sh: Shape;
@group(0) @binding(1) var<storage, read> spec: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> w1: array<f32>;
@group(0) @binding(3) var<storage, read> w0: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<vec2<f32>>;

// spec = F1 + i F0, with F1 and F0 the spectra of real images: split them
// with F(-u, -v) = conj(F(u, v)), then weight them and scale for the
// unscaled inverse transform
@compute @workgroup_size(256)
fn combine(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let i = gid.y * nwg.x * 256u + gid.x;
  if (i >= sh.size) {
    return;
  }
  let mn = sh.m * sh.n;
  let uv = i % mn;
  let u = uv / sh.n;
  let v = uv % sh.n;
  let mirror = i - uv + ((sh.m - u) % sh.m) * sh.n + (sh.n - v) % sh.n;
  let a = spec[i];
  let b = spec[mirror];
  let bc = vec2<f32>(b.x, -b.y);
  let f1 = 0.5 * (a + bc);
  let d = 0.5 * (a - bc);
  let f0 = vec2<f32>(d.y, -d.x);
  out[i] = (f1 * w1[uv] + f0 * w0[uv]) / f32(mn);
}
"""


@functools.cache
def _lines_pipeline(device, n):
    wg = workgroup_size(n)
    forward, spectrum = stockham_wgsl(n)
    code = _LINES
    for key, value in (
        ("N", n),
        ("WG", wg),
        ("TPT", -(-n // wg)),
        ("EVEN", str(n % 2 == 0).lower()),
        ("FORWARD", forward),
        ("SPECTRUM", spectrum),
    ):
        code = code.replace(f"@{key}@", str(value))
    module = device.create_shader_module(code=code)
    return device.create_compute_pipeline(
        layout="auto", compute={"module": module, "entry_point": "gibbs_lines"}
    )


@functools.cache
def _combine_pipeline(device):
    module = device.create_shader_module(code=_COMBINE)
    return device.create_compute_pipeline(
        layout="auto", compute={"module": module, "entry_point": "combine"}
    )


def _uniform(device, values):
    data = np.array(values, dtype=np.uint32)
    return device.create_buffer_with_data(data=data, usage="UNIFORM")


def _encode_lines(encoder, src, dst, *, device, shape, axis, shifts, n_points):
    n = shape[axis]
    lines, inner = line_params(shape, axis)
    buffers = {
        0: _uniform(device, (lines, inner, n_points, 0)),
        1: src,
        2: dst,
        3: shifts,
        4: twiddle_buffer(device, n),
    }
    pipeline = _lines_pipeline(device, n)
    encode_dispatch(encoder, pipeline, buffers, device=device, n_workgroups=lines)


def gibbs_removal_webgpu(stack, *, G0, G1, shifts, n_points, device=None):
    """Suppress Gibbs ringing of a stack of 2D images on the GPU.

    Same correction as :func:`dipy.denoise.gibbs.gibbs_removal`, in float32.

    Parameters
    ----------
    stack : ndarray (S, M, N)
        Images.
    G0 : ndarray (M, N)
        Weights for the images corrected along axis 0.
    G1 : ndarray (M, N)
        Weights for the images corrected along axis 1.
    shifts : ndarray (K,)
        Sub-voxel shifts tried, in voxels.
    n_points : int
        Number of neighbours to access local TV.
    device : wgpu.GPUDevice, optional
        Device running the correction: :func:`dipy.accel.webgpu.default_device`
        when not given.

    Returns
    -------
    corrected : ndarray (S, M, N) of float32

    Raises
    ------
    TypeError
        If ``stack`` is complex.
    """
    if np.iscomplexobj(stack):
        raise TypeError("WebGPU Gibbs ringing removal needs real images.")
    n_slices, m, n = stack.shape
    check_length(m)
    check_length(n)
    device = device or default_device()
    # weighting the spectra by ifftshift(G) instead of weighting
    # fftshift(spectra) by G only changes the phase of the result, which the
    # final magnitude removes
    w1 = device.create_buffer_with_data(
        data=scipy.fft.ifftshift(G1).astype(np.float32), usage="STORAGE"
    )
    w0 = device.create_buffer_with_data(
        data=scipy.fft.ifftshift(G0).astype(np.float32), usage="STORAGE"
    )
    shift_buffer = device.create_buffer_with_data(
        data=np.asarray(shifts, dtype=np.float32), usage="STORAGE"
    )
    size = min(n_slices, max(1, _CHUNK_BYTES // (4 * m * n)))
    nbytes = 4 * size * m * n
    storage = wgpu.BufferUsage.STORAGE
    src = device.create_buffer(size=nbytes, usage=storage | wgpu.BufferUsage.COPY_DST)
    img1 = device.create_buffer(size=nbytes, usage=storage)
    img0 = device.create_buffer(size=nbytes, usage=storage)
    spec = device.create_buffer(size=2 * nbytes, usage=storage)
    weighted = device.create_buffer(size=2 * nbytes, usage=storage)
    result = device.create_buffer(
        size=nbytes, usage=storage | wgpu.BufferUsage.COPY_SRC
    )
    buffers = [w1, w0, shift_buffer, src, img1, img0, spec, weighted, result]
    corrected = np.empty(stack.shape, dtype=np.float32)
    try:
        for start in range(0, n_slices, size):
            chunk = np.ascontiguousarray(stack[start : start + size], dtype=np.float32)
            shape = chunk.shape
            device.queue.write_buffer(src, 0, chunk)
            encoder = device.create_command_encoder()
            lines = {
                "device": device,
                "shape": shape,
                "shifts": shift_buffer,
                "n_points": n_points,
            }
            _encode_lines(encoder, src, img1, axis=2, **lines)
            _encode_lines(encoder, src, img0, axis=1, **lines)
            ffts = {"device": device, "shape": shape}
            encode_fft(encoder, (img1, img0), spec, axis=2, **ffts)
            encode_fft(encoder, spec, weighted, axis=1, **ffts)
            combine = {
                0: _uniform(device, (chunk.size, m, n, 0)),
                1: weighted,
                2: w1,
                3: w0,
                4: spec,
            }
            encode_dispatch(
                encoder,
                _combine_pipeline(device),
                combine,
                device=device,
                n_workgroups=-(-chunk.size // 256),
            )
            encode_fft(encoder, spec, weighted, axis=1, inverse=True, **ffts)
            encode_fft(
                encoder, weighted, result, axis=2, inverse=True, magnitude=True, **ffts
            )
            device.queue.submit([encoder.finish()])
            out = device.queue.read_buffer(result, size=chunk.nbytes)
            corrected[start : start + size] = np.frombuffer(out, np.float32).reshape(
                shape
            )
    finally:
        for buffer in buffers:
            buffer.destroy()
    return corrected
