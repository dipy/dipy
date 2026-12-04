"""SuCor: susceptibility distortion correction of opposite phase-encoding EPI.

SuCor estimates one scalar displacement field along the phase-encoding (PE)
axis from a pair of EPI volumes acquired with opposite PE polarity (a
blip-up/blip-down b0 pair in diffusion MRI, or a spin-echo fieldmap pair in
functional MRI), and corrects every volume of the data with a mass-conserving
pullback of that field.

The pipeline (stage numbers as in the paper):

0. Inter-arm rigid alignment: head motion between the two acquisitions,
   estimated together with a smooth field.
1. Inter-arm gain: smooth intensity ratio of the two acquisitions.
2. Column-wise optimal transport: closed-form raw displacement field.
3. Charbonnier regularization: edge-preserving, B0-realistic field.
4. Edge-aware fluid CDF-SSD refinement: intensity polish with a heavy-ball
   optimizer, ended by a projection onto ``|du/dPE| < 1``.
5. Mass-conserving CDF pullback: the corrected images.

Throughout the field-estimation stages the PE axis is moved to the last
position ("PE-last"); lines along it are called columns. The estimation runs
in float64 (Stages 2 and 3) and float32 (Stages 0 and 4), and the corrected
images keep the dtype of the input.

The stages run on PyTorch, which is an optional dependency of DIPY.

:func:`sucor` runs the pipeline. :func:`apply_field` applies a field to other
data, :func:`rescale_field` adapts it to another readout time,
:func:`field_jacobian` gives its Jacobian and :func:`minus_to_plus` moves the
corrected PE- image onto the PE+ grid.
"""

import contextlib
import functools
import math
import os
import time

# PyTorch bundles an OpenMP runtime, and so do other wheels (DIPY's own macOS
# wheel bundles libomp). Whichever copy initializes second aborts the process
# with "OMP: Error #15" unless duplicates are allowed, so this is needed to
# import torch next to DIPY at all. On macOS only the runtime loaded first can
# then run a thread pool, which is why SuCor never starts torch's: see
# ``_threads``, and the Notes of ``sucor`` for what this means for callers.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from dipy.utils.logging import logger  # noqa: E402
from dipy.utils.multiproc import (  # noqa: E402
    determine_num_processes,
    get_usable_cpu_affinity,
)
from dipy.utils.optpkg import optional_package  # noqa: E402

__all__ = ["sucor", "apply_field", "rescale_field", "field_jacobian", "minus_to_plus"]

torch, have_torch, _ = optional_package("torch", min_version="2.2.0")
if have_torch:
    import torch.nn.functional as F
else:
    F = None


def _check_torch():
    if not have_torch:
        raise ImportError(
            "SuCor requires PyTorch (>= 2.2.0). Install it with "
            "'pip install torch' or 'pip install dipy[ml]'."
        )


# ============================================================================
# Constants
# ============================================================================

#: Levels of the fluid refinement (Stage 4), coarse to fine:
#: (subsampling, smoothing FWHM in mm, steps, sigma across PE, sigma along PE,
#: maximum step in voxels). Stage 0 runs the first two.
_FLUID_SCHEDULE = (
    (2, 4.0, 60, 3.0, 1.0, 0.4),
    (2, 2.0, 60, 2.0, 0.8, 0.3),
    (1, 1.0, 100, 1.5, 0.5, 0.2),
    (1, 0.0, 120, 1.0, 0.3, 0.15),
)

#: Stage 4 smooths each step along PE with at least this sigma (voxels of the
#: level). The field enters the SSD through edge averages (u_i + u_i+1) / 2,
#: which pass PE frequency f with gain cos(pi f): near the PE Nyquist frequency
#: the data barely constrain the field, and with the schedule's fine-level
#: sigma along PE the momentum accumulates what the gradient puts there
#: (row-to-row ripple). Stage 0 keeps the schedule's value.
_STAGE4_PE_SIGMA_MIN = 1.0

#: Heavy-ball momentum of Stage 4's optimizer.
_STAGE4_MOMENTUM = 0.95
#: Stage 0 runs the same optimizer on its two coarse levels at this momentum.
_STAGE0_MOMENTUM = 0.9
#: Stage 4 ends a level after this many steps without a relative SSD
#: improvement of ``_STAGE4_TOL``.
_STAGE4_PATIENCE = 15
_STAGE4_TOL = 1e-3
#: Step cap of a level, as a multiple of the schedule's count.
_STAGE4_MAX_SCALE = 4

#: Field denoise inside Stage 4: edge scale in units of the cross-PE gradient
#: noise, and diffusion iterations per denoise.
_DENOISE_TAU = 1.5
_DENOISE_ITERS = 4
#: Stage 4 steps between two denoises.
_DENOISE_EVERY = 10

#: Joint motion (Stage 0): Adam steps at the finest level, in radians and mm.
_JOINT_LR_ROT = 3e-4
_JOINT_LR_TRANS = 0.05

#: The two arms are resampled at x + u and x - u, so both maps are invertible
#: only where |du/dPE| < 1. ``_FOLD_EPS`` is the margin kept from that bound: the
#: smallest Jacobian either arm may have.
_FOLD_EPS = 0.01

#: Spline order of the rigid resample of the PE- arm onto the PE+ grid. That
#: resample only feeds the field estimation, and the arms must be blurred alike
#: there: trilinear smooths the resampled arm alone, cubic B-spline far less.
_ARM_RESAMPLE_ORDER = 3

_BLOCK_LINES = 1024  # PE lines per block of ``_FluidSSD.value_grad``
_BLOCK_WORKERS = 4  # threads that share its blocks


# ============================================================================
# Threads and devices
# ============================================================================


def _blas_single_thread(fn):
    """Run ``fn`` with the loaded BLAS libraries on one thread.

    The torch stages make only tiny BLAS calls, but each wakes a multithreaded
    BLAS pool whose threads then spin on the cores SuCor's own threads need.
    The BLAS thread count does not change the results. A no-op without
    threadpoolctl."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            return fn(*args, **kwargs)
        with threadpool_limits(limits=1, user_api="blas"):
            return fn(*args, **kwargs)

    return wrapper


def _resolve_device(device):
    """``device`` as a torch.device; "auto": CUDA, else Apple MPS, else CPU."""
    if device is None or str(device) == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


_POOLS = {}
_THREADS = [1]  # SuCor's thread count, set by ``_threads``


def _num_threads():
    return _THREADS[0]


def _pool():
    """A thread pool with SuCor's thread count, kept for reuse."""
    from concurrent.futures import ThreadPoolExecutor

    n = _num_threads()
    key = (os.getpid(), n)  # a forked worker makes its own
    if key not in _POOLS:
        _POOLS[key] = ThreadPoolExecutor(max_workers=n, thread_name_prefix="sucor")
    return _POOLS[key], n


def _on_slabs(job, n):
    """Run ``job(slice)`` over consecutive slices that cover ``range(n)``, one
    per thread, on the thread pool."""
    pool, nt = _pool()
    if nt == 1 or n < 2 * nt:
        job(slice(0, n))
        return
    cuts = _cuts(n, nt)
    list(pool.map(job, map(slice, cuts[:-1], cuts[1:])))


def _cuts(m, k):
    """Boundaries of ``k`` nearly equal consecutive parts of ``range(m)``."""
    return [int(round(i * m / k)) for i in range(k + 1)]


def _slabs(shape, ax, k):
    """Index tuples of up to ``k`` slabs that cover an array of ``shape``,
    cut along its longest axis other than ``ax``: an operation along ``ax``
    can run on each slab on its own."""
    cax = max((d for d in range(len(shape)) if d != ax), key=shape.__getitem__)
    cuts = _cuts(shape[cax], k)
    sl = [slice(None)] * len(shape)
    out = []
    for i in range(k):
        if cuts[i + 1] > cuts[i]:
            sl[cax] = slice(cuts[i], cuts[i + 1])
            out.append(tuple(sl))
    return out


def _resolve_num_threads(num_threads):
    """``num_threads`` as a count: the usable CPUs for ``None``, otherwise as
    :func:`dipy.utils.multiproc.determine_num_processes` reads it."""
    if num_threads is None:
        return len(get_usable_cpu_affinity())
    return determine_num_processes(num_threads)


@contextlib.contextmanager
def _threads(num_threads):
    """Context: SuCor on ``num_threads`` threads (default: the usable CPUs).

    The threads are SuCor's own pool (``_pool``), SciPy's FFT workers and the
    pullback's; torch's intra-op threading is off inside the context and
    restored on exit. Every CPU stage is cut into slabs or blocks of lines
    that the pool's threads work through with torch, NumPy and SciPy calls
    that release the GIL, so torch's OpenMP thread pool is never started.
    That keeps SuCor independent of the OpenMP runtimes in the process: where
    a second copy of torch's runtime is loaded (DIPY's own on macOS), threads
    started by torch's copy crash. The results do not depend on the thread
    count."""
    old, old_torch = _THREADS[0], torch.get_num_threads()
    _THREADS[0] = _resolve_num_threads(num_threads)
    torch.set_num_threads(1)
    try:
        yield
    finally:
        _THREADS[0] = old
        torch.set_num_threads(old_torch)


def _threaded(fn):
    """Run ``fn`` inside ``_threads``, set from its ``num_threads`` argument."""

    @functools.wraps(fn)
    def wrapper(*args, num_threads=None, **kwargs):
        _check_torch()
        with _threads(num_threads):
            return fn(*args, num_threads=num_threads, **kwargs)

    return wrapper


# ============================================================================
# Sum-conserving resampling of PE lines (Stages 2 and 5)
# ============================================================================


def _pe_edges(n):
    """Voxel edges of a PE line of ``n`` voxels, in voxel coordinates."""
    return np.arange(n + 1, dtype=np.float64) - 0.5


def _cdf_batch(rho):
    """CDF from density. rho: (N, n) -> cdf: (N, n + 1)."""
    N, n = rho.shape
    cdf = np.zeros((N, n + 1), dtype=np.float64)
    np.cumsum(np.clip(rho, 0.0, None), axis=1, out=cdf[:, 1:])
    return cdf


def _row_offsets(cdf_last):
    """Offsets that make the rows' CDFs one increasing sequence
    (``_inverse_cdf_batch``)."""
    offsets = np.zeros(len(cdf_last), dtype=np.float64)
    if len(cdf_last) > 1:
        offsets[1:] = np.cumsum(cdf_last[:-1] + 1.0)
    return offsets


def _inverse_cdf_batch(cdf, masses, edges, eps, offsets):
    """Batch generalized inverse CDF via an offset-searchsorted trick.

    ``offsets``: the rows' ``_row_offsets``; when the rows are a block of a
    larger batch, the whole batch's (the result depends on them in the last
    bits)."""
    N, n_plus_1 = cdf.shape
    m = masses.shape[1]

    masses = np.clip(masses, cdf[:, :1], cdf[:, -1:])

    cdf_flat = (cdf + offsets[:, None]).ravel()
    masses_flat = (masses + offsets[:, None]).ravel()

    idx_r_flat = np.searchsorted(cdf_flat, masses_flat, side="right")
    row_starts = (np.arange(N) * n_plus_1)[:, None]
    idx_r = np.clip(idx_r_flat.reshape(N, m) - row_starts, 1, n_plus_1 - 1)
    idx_l = idx_r - 1

    rows = np.arange(N)[:, None]
    m_l = cdf[rows, idx_l]
    m_r = cdf[rows, idx_r]
    w = (masses - m_l) / np.maximum(m_r - m_l, eps)
    return edges[idx_l] + w * (edges[idx_r] - edges[idx_l])


def _pushforward_batch(rho, mapped_edges, *, eps=1e-12):
    """Fold-aware pushforward. rho: (N, n), mapped_edges: (N, n + 1)."""
    N, n = rho.shape
    out = np.zeros((N, n), dtype=np.float64)

    mapped_edges = np.clip(mapped_edges, -0.5, n - 0.5)

    mass = np.maximum(rho, 0.0)
    left = mapped_edges[:, :-1]
    right = mapped_edges[:, 1:]
    lo = np.minimum(left, right)
    hi = np.maximum(left, right)
    width = hi - lo
    narrow = width <= eps
    width_safe = np.where(narrow, 1.0, width)
    nearest_k = np.floor(lo + 0.5).astype(np.intp)

    max_spread = min(
        int(np.ceil(np.max(np.abs(mapped_edges - _pe_edges(n)[None, :])))) + 2,
        n,
    )
    # Every source voxel j spreads its mass over the destination voxels
    # j + dk it overlaps.
    for dk in range(-max_spread, max_spread + 1):
        j0, j1 = max(0, -dk), min(n, n - dk)  # sources with j + dk on the grid
        if j1 <= j0:
            continue
        src = slice(j0, j1)
        k_sel = np.arange(j0 + dk, j1 + dk)
        bin_lo = k_sel - 0.5
        bin_hi = k_sel + 0.5

        overlap = np.maximum(
            0.0,
            np.minimum(hi[:, src], bin_hi[None, :])
            - np.maximum(lo[:, src], bin_lo[None, :]),
        )
        wide_contrib = mass[:, src] * overlap / width_safe[:, src]
        # a voxel squeezed to zero width puts all its mass where it lands
        narrow_match = nearest_k[:, src] == k_sel[None, :]
        narrow_contrib = np.where(narrow[:, src] & narrow_match, mass[:, src], 0.0)
        out[:, j0 + dk : j1 + dk] += np.where(
            narrow[:, src], narrow_contrib, wide_contrib
        )

    return out


def _flat_index(idx):
    """Indices into the raveled (N, n + 1) CDF array of its entries
    ``[row, idx[row]]``. One flat gather per volume is cheaper than indexing
    with a row and a column array."""
    N, m = idx.shape
    return idx + (np.arange(N, dtype=np.intp) * m)[:, None]


def _linear_weights(mapped_edges):
    """Where each mapped edge falls on the voxel grid: (flat index of the
    voxel edge on its left, of the one on its right, weight of the right one).

    This depends on the field only, so Stage 5 computes it once per arm and
    uses it for every volume."""
    n = mapped_edges.shape[1] - 1
    orig_edges = _pe_edges(n)
    me = np.clip(mapped_edges, orig_edges[0], orig_edges[-1])

    idx_r = np.searchsorted(orig_edges, me.ravel(), side="right").reshape(me.shape)
    idx_r = np.clip(idx_r, 1, n)
    idx_l = idx_r - 1
    w = (me - orig_edges[idx_l]) / np.maximum(
        orig_edges[idx_r] - orig_edges[idx_l], 1e-12
    )
    flat_l = _flat_index(idx_l)
    return flat_l, flat_l + 1, w


def _pullback_batch(rho, mapped_edges, *, weights=None):
    """Mass-conserving CDF pullback. rho: (N, n), mapped_edges: (N, n + 1).
    ``weights``: ``_linear_weights(mapped_edges)`` if already computed."""
    cdf = _cdf_batch(rho)
    if weights is None:
        weights = _linear_weights(mapped_edges)
    flat_l, flat_r, w = weights
    c_l = np.take(cdf, flat_l)
    c_r = np.take(cdf, flat_r)
    cdf_mapped = c_l + w * (c_r - c_l)
    return np.abs(np.diff(cdf_mapped, axis=1))


def _cubic_weights(mapped_edges):
    """``_linear_weights`` for ``_pullback_batch_cubic``: (flat index of the
    left edge of the voxel that holds each mapped edge, of its right edge,
    the four cubic Hermite basis values at its position in the voxel)."""
    n = mapped_edges.shape[1] - 1
    me = np.clip(mapped_edges, -0.5, n - 0.5)
    i = np.clip(np.floor(me + 0.5).astype(np.intp), 0, n - 1)
    t = me - (i - 0.5)
    t2 = t * t
    t3 = t2 * t
    flat = _flat_index(i)
    return (
        flat,
        flat + 1,
        2 * t3 - 3 * t2 + 1,
        t3 - 2 * t2 + t,
        -2 * t3 + 3 * t2,
        t3 - t2,
    )


def _pullback_batch_cubic(rho, mapped_edges, *, weights=None):
    """Mass-conserving pullback with a monotone cubic interpolant of the CDF.

    ``_pullback_batch`` interpolates the CDF linearly between voxel edges,
    which for a sub-voxel shift is linear interpolation of the image. Here the
    CDF is a cubic Hermite spline whose slope at each voxel edge is the
    harmonic mean of the two neighboring voxels (Fritsch and Carlson), zero
    next to an empty voxel. The CDF stays monotone, so the output is
    non-negative, and the output sum along the line still equals the input
    sum exactly. ``weights``: ``_cubic_weights(mapped_edges)`` if already
    computed."""
    r = np.clip(rho, 0.0, None)
    cdf = _cdf_batch(r)
    m = np.zeros_like(cdf)
    a, b = r[:, :-1], r[:, 1:]
    m[:, 1:-1] = np.where(
        (a > 0) & (b > 0), 2.0 * a * b / np.maximum(a + b, 1e-300), 0.0
    )
    m[:, 0] = r[:, 0]
    m[:, -1] = r[:, -1]
    if weights is None:
        weights = _cubic_weights(mapped_edges)
    flat_l, flat_r, h00, h10, h01, h11 = weights
    cm = (
        h00 * np.take(cdf, flat_l)
        + h10 * np.take(m, flat_l)
        + h01 * np.take(cdf, flat_r)
        + h11 * np.take(m, flat_r)
    )
    return np.abs(np.diff(cm, axis=1))


def _edges_from_field(field_lines):
    """Voxel-center displacements (N, n) -> voxel-edge displacements
    (N, n + 1).

    The two field-of-view end edges take the displacement of the interior
    edge next to them (see ``_FluidSSD._edges_field``)."""
    n = field_lines.shape[1]
    u = np.empty((field_lines.shape[0], n + 1), dtype=np.float64)
    u[:, 1:-1] = 0.5 * (field_lines[:, :-1] + field_lines[:, 1:])
    if n > 2:
        u[:, 0] = u[:, 1]
        u[:, -1] = u[:, -2]
    else:
        u[:, 0] = field_lines[:, 0]
        u[:, -1] = field_lines[:, -1]
    return u


# ============================================================================
# Stage 2: column-wise optimal transport
# ============================================================================


def _column_ot(a_lines, b_lines, *, eps=1e-8, mass_floor_pct=1.0):
    """Closed-form 1-D optimal transport displacement of every PE column.

    Each column of the PE+ (``a``) and PE- (``b``) images is treated as a
    non-negative 1-D measure along PE. Both are mapped onto their McCann
    midpoint, and the signed half-displacement is read off the two inverse
    CDFs.

    Parameters
    ----------
    a_lines, b_lines : ndarray (N, n)
        PE+ and PE- columns.
    eps : float, optional
        Numerical floor.
    mass_floor_pct : float, optional
        Columns whose larger mass is below this percentile of the non-empty
        columns are marked invalid and get zero displacement.

    Returns
    -------
    field_lines : ndarray (N, n)
        Voxel-center displacement, in voxels, scaled by the column confidence.
    line_conf : ndarray (N,)
        ``min(m_a, m_b) / max(m_a, m_b)`` per column.
    valid : ndarray (N,)
        Columns above the mass floor.
    """
    N, n = a_lines.shape
    edges = _pe_edges(n)
    ma = np.sum(a_lines, axis=1)
    mb = np.sum(b_lines, axis=1)
    m_max = np.maximum(ma, mb)

    nonzero = m_max[m_max > eps]
    floor = float(np.percentile(nonzero, mass_floor_pct)) if nonzero.size > 0 else eps
    valid = m_max > floor

    line_conf = np.zeros(N, dtype=np.float64)
    field0 = np.zeros((N, n), dtype=np.float64)

    idx_v = np.where(valid)[0]
    if len(idx_v) == 0:
        return field0, line_conf, valid

    ma_v, mb_v = ma[idx_v], mb[idx_v]
    line_conf[idx_v] = np.minimum(ma_v, mb_v) / np.maximum(np.maximum(ma_v, mb_v), eps)
    mbar = 0.5 * (ma_v + mb_v)
    field0[idx_v] = _column_ot_blocks(
        a_lines, b_lines, idx_v, ma_v, mb_v, mbar, line_conf, edges, eps
    )
    return field0, line_conf, valid


def _column_ot_blocks(a_lines, b_lines, idx_v, ma_v, mb_v, mbar, line_conf, edges, eps):
    """The valid lines' field, computed on blocks of lines in threads.

    Every operation is per line except the row offsets of
    ``_inverse_cdf_batch``, which are computed for the whole batch first, so
    the result does not depend on the blocks."""
    pool, nt = _pool()
    nv = len(idx_v)
    nb = max(nt, -(-nv // 1024))
    cuts = _cuts(nv, nb)
    blocks = [slice(cuts[i], cuts[i + 1]) for i in range(nb) if cuts[i + 1] > cuts[i]]

    def cdfs(sl):
        # both arms scaled to the line's mean mass, and their CDFs
        ra = a_lines[idx_v[sl]] * (mbar[sl] / np.maximum(ma_v[sl], eps))[:, None]
        rb = b_lines[idx_v[sl]] * (mbar[sl] / np.maximum(mb_v[sl], eps))[:, None]
        return ra, rb, _cdf_batch(ra), _cdf_batch(rb)

    first = list(pool.map(cdfs, blocks))
    off_a = _row_offsets(np.concatenate([f[2][:, -1] for f in first]))
    off_b = _row_offsets(np.concatenate([f[3][:, -1] for f in first]))

    def rest(k):
        sl = blocks[k]
        ra, rb, fa, fb = first[k]
        oa, ob = off_a[sl], off_b[sl]
        # transport maps between the arms, and the density halfway along them
        t_ab = _inverse_cdf_batch(fb, fa, edges, eps, ob)
        t_ba = _inverse_cdf_batch(fa, fb, edges, eps, oa)
        edges_row = edges[None, :]
        rho_mid = 0.5 * (
            _pushforward_batch(ra, 0.5 * (edges_row + t_ab), eps=eps)
            + _pushforward_batch(rb, 0.5 * (edges_row + t_ba), eps=eps)
        )
        mmid = np.sum(rho_mid, axis=1)
        renorm = mmid > eps
        rho_mid[renorm] *= (mbar[sl][renorm] / mmid[renorm])[:, None]
        # the field: half the difference of the maps from the midpoint to
        # each arm
        fm = _cdf_batch(rho_mid)
        s_to_a = _inverse_cdf_batch(fa, fm, edges, eps, oa)
        s_to_b = _inverse_cdf_batch(fb, fm, edges, eps, ob)
        u_edges = 0.5 * (s_to_a - s_to_b)
        u_centers = 0.5 * (u_edges[:, :-1] + u_edges[:, 1:])
        u_centers *= line_conf[idx_v[sl], None]
        return u_centers

    return np.concatenate(list(pool.map(rest, range(len(blocks)))), axis=0)


# ============================================================================
# Stage 3: Charbonnier regularization (FFT-preconditioned half-quadratic IRLS)
# ============================================================================
# Reductions are the only torch operations whose result could depend on the
# number of threads (a parallel sum splits its input by thread). They go
# through _tsum, which sums fixed-size chunks and then the chunk partials, an
# order that does not depend on the thread count. Medians use exact selection.


def _mad_std(x):
    """Standard deviation from the median absolute deviation."""
    return np.median(np.abs(x - np.median(x))) / 0.6745


def _cross_pe_grad_std(u):
    """MAD-based noise estimate of the gradients across the axes of ``u``
    other than the last."""
    gc = np.concatenate([np.diff(u, axis=ax).ravel() for ax in range(u.ndim - 1)])
    nz = gc[gc != 0]
    if len(nz) < 10:
        return 0.0
    return float(_mad_std(nz))


def _mad_noise(vals):
    if len(vals) < 10:
        return None
    return max(float(_mad_std(vals) / np.sqrt(2.0)), 1e-3)


def _estimate_field_noise(field0, valid_mask):
    """Per-axis MAD noise of the field from the finite differences that end
    on a voxel of ``valid_mask`` (an axis with too few differences: all axes
    pooled)."""
    ndim = field0.ndim
    fallback = max(
        float(np.std(field0[field0 != 0])) * 0.1 if np.any(field0 != 0) else 0.1,
        1e-3,
    )
    all_diffs = []
    per_axis = []
    for ax in range(ndim):
        sl = [slice(None)] * ndim
        sl[ax] = slice(1, None)
        vals = np.diff(field0, axis=ax)[valid_mask[tuple(sl)]]
        s = _mad_noise(vals)
        per_axis.append(s)
        if s is not None:
            all_diffs.append(vals)
    if not all_diffs:
        return [fallback] * ndim
    overall = _mad_noise(np.concatenate(all_diffs)) or fallback
    return [s if s is not None else overall for s in per_axis]


_TSUM_ROW = 4096
_SQRT2 = float(np.sqrt(2.0))


def _tsum(x, *, row=None):
    """Thread-count-independent sum of a float64 tensor: each row of ``row``
    elements (default: the last dimension) is reduced by one thread in a fixed
    order, then the row sums are reduced."""
    if row is None:
        row = x.shape[-1] if x.dim() > 1 else _TSUM_ROW
    x = x.reshape(-1)
    n = x.numel()
    if n % row:
        pad = (-n) % row
        x = torch.cat([x, x.new_zeros(pad)])
    return x.view(-1, row).sum(dim=1).sum()


def _tmean(x):
    return _tsum(x) / x.numel()


def _tmedian(x):
    """``np.median``: the middle value, or the mean of the two middle values."""
    x = x.reshape(-1)
    n = x.numel()
    hi = torch.kthvalue(x, n // 2 + 1).values
    if n % 2:
        return hi
    lo = torch.kthvalue(x, n // 2).values
    return (lo + hi) / 2.0


def _tdiff(u, ax):
    n = u.shape[ax]
    return u.narrow(ax, 1, n - 1) - u.narrow(ax, 0, n - 1)


def _t_diag_slices(u, ax0, ax1, direction):
    """(dst, src) views of a diagonal difference in the (ax0, ax1) plane:
    u[i+1, j+1] - u[i, j] (direction +1) or u[i+1, j] - u[i, j+1]
    (direction -1)."""
    n0, n1 = u.shape[ax0], u.shape[ax1]
    hi, lo = u.narrow(ax0, 1, n0 - 1), u.narrow(ax0, 0, n0 - 1)
    if direction == 1:
        return hi.narrow(ax1, 1, n1 - 1), lo.narrow(ax1, 0, n1 - 1)
    return hi.narrow(ax1, 0, n1 - 1), lo.narrow(ax1, 1, n1 - 1)


def _t_apply_artur_op(u, w_data, w_axis, w_diag, shape):
    """The operator of one reweighting step: the data term plus the weighted
    axis and diagonal difference operators.

    ``w_axis`` holds (lam * w, ax) and ``w_diag`` (0.25 * lam * w, ax0, ax1,
    direction), pre-scaled once per step, and each term is scattered straight
    into the output.

    On the CPU the operator runs on slabs of the first axis on the thread
    pool. A slab is computed with one more plane on each side, which gives
    every voxel inside it all of its terms, in the same order."""
    u = u.reshape(shape)
    n0 = shape[0]
    if u.device.type != "cpu" or len(shape) < 2:
        return _artur_op(u, w_data, w_axis, w_diag).reshape(-1)
    out = torch.empty_like(u)

    def job(sl):
        lo, hi = max(sl.start - 1, 0), min(sl.stop + 1, n0)

        def cut(w, ax):  # the weights of the differences inside [lo, hi)
            return w[lo : hi - 1] if ax == 0 else w[lo:hi]

        o = _artur_op(
            u[lo:hi],
            w_data[lo:hi],
            [(cut(lw, ax), ax) for lw, ax in w_axis],
            [(cut(lw, ax0), ax0, ax1, d) for lw, ax0, ax1, d in w_diag],
        )
        out[sl] = o[sl.start - lo : sl.stop - lo]

    _on_slabs(job, n0)
    return out.reshape(-1)


def _artur_op(u, w_data, w_axis, w_diag):
    shape = u.shape
    out = w_data * u
    for lw, ax in w_axis:
        n = shape[ax]
        g = lw * _tdiff(u, ax)
        out.narrow(ax, 0, n - 1).sub_(g)
        out.narrow(ax, 1, n - 1).add_(g)
    for lw, ax0, ax1, direction in w_diag:
        dst, src = _t_diag_slices(u, ax0, ax1, direction)
        g = lw * (dst - src)
        odst, osrc = _t_diag_slices(out, ax0, ax1, direction)
        odst.add_(g)
        osrc.sub_(g)
    return out


def _slab_map(fn, u, axes):
    """``fn(u)`` for an elementwise ``fn`` of differences of ``u`` along
    ``axes``, computed on slabs of another axis on the thread pool."""
    free = [d for d in range(u.ndim) if d not in axes]
    if u.device.type != "cpu" or not free:
        return fn(u)
    ax = max(free, key=u.shape.__getitem__)
    shape = list(u.shape)
    for d in axes:
        shape[d] -= 1
    out = torch.empty(shape, dtype=u.dtype)

    def job(sl):
        out.narrow(ax, sl.start, sl.stop - sl.start).copy_(
            fn(u.narrow(ax, sl.start, sl.stop - sl.start))
        )

    _on_slabs(job, u.shape[ax])
    return out


def _t_cross_pe_grad_std(u):
    """``_cross_pe_grad_std`` on a torch tensor."""
    gc = torch.cat([_tdiff(u, ax).reshape(-1) for ax in range(u.ndim - 1)])
    nz = gc[gc != 0]
    if nz.numel() < 10:
        return 0.0
    med = _tmedian(nz)
    return float(_tmedian(torch.abs(nz - med)) / 0.6745)


def _as_f64(a, dev):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=dev)


def _t_const_weight_symbol(shape, lams, w_axis_means, w_diag_means, dev):
    """Fourier symbol of the operator with every weight replaced by its mean.

    ``lams``: the regularization weight of each axis. The symbol is the
    preconditioner of the conjugate gradients and, with unit weights, the L2
    problem of the Morozov search. The cosine factors are evaluated in NumPy
    (they are tiny); the broadcast sums run in torch."""
    ndim = len(shape)
    K = torch.ones(shape, dtype=torch.float64, device=dev)
    for ax in range(ndim):
        k = np.fft.fftfreq(shape[ax]) * 2.0 * np.pi
        sym1d = 2.0 * (1.0 - np.cos(k))
        slc = [1] * ndim
        slc[ax] = shape[ax]
        K = K + (lams[ax] * w_axis_means[ax]) * _as_f64(sym1d, dev).reshape(slc)
    pair_idx = 0
    for i in range(ndim):
        for j in range(i + 1, ndim):
            lam_ij = np.sqrt(lams[i] * lams[j])
            k_i = np.fft.fftfreq(shape[i]) * 2.0 * np.pi
            k_j = np.fft.fftfreq(shape[j]) * 2.0 * np.pi
            w_plus, w_minus = w_diag_means[pair_idx]
            term = (
                0.5
                * lam_ij
                * (
                    w_plus * (1.0 - np.cos(k_i[:, None] + k_j[None, :]))
                    + w_minus * (1.0 - np.cos(k_i[:, None] - k_j[None, :]))
                )
            )
            slc = [1] * ndim
            slc[i] = shape[i]
            slc[j] = shape[j]
            K = K + _as_f64(term, dev).reshape(slc)
            pair_idx += 1
    return K


def _t_rfft(x, workers):
    if x.is_cuda:
        return torch.fft.rfftn(x)
    import scipy.fft as _sfft  # multithreaded pocketfft on CPU

    return torch.from_numpy(_sfft.rfftn(x.numpy(), workers=workers))


def _t_irfft(X, shape, workers):
    if X.is_cuda:
        return torch.fft.irfftn(X, s=shape)
    import scipy.fft as _sfft

    return torch.from_numpy(_sfft.irfftn(X.numpy(), s=shape, workers=workers))


def _rfft_half(K):
    """The rfft half of a real, even Fourier symbol."""
    return K[..., : K.shape[-1] // 2 + 1].contiguous()


def _t_morozov_lambda_l2(field0_t, valid_t, sigma_pe_target, pe_ratio):
    """Regularization weight by the discrepancy principle on the L2 problem
    (closed form in Fourier space): bisection on lambda until the cross-PE
    gradient noise of the solution matches ``sigma_pe_target``."""
    shape = tuple(field0_t.shape)
    ndim = len(shape)
    nw = _num_threads()
    f_hat = _t_rfft(field0_t * valid_t, nw)

    def solve(lam_perp):
        K = _t_const_weight_symbol(
            shape,
            [lam_perp] * (ndim - 1) + [lam_perp * pe_ratio],
            [1.0] * ndim,
            [(1.0, 1.0)] * (ndim * (ndim - 1) // 2),
            field0_t.device,
        )
        return _t_irfft(f_hat / torch.clamp(_rfft_half(K), min=1e-12), shape, nw)

    lo, hi = 1e-3, 1e4
    best_lam = 1.0
    for _ in range(20):
        mid = float(np.sqrt(lo * hi))
        gn = _t_cross_pe_grad_std(solve(mid))
        if abs(gn - sigma_pe_target) / max(sigma_pe_target, 1e-12) < 0.05:
            return mid
        if gn > sigma_pe_target:
            lo = mid
        else:
            hi = mid
        best_lam = mid
    return best_lam


def _t_pcg(matvec, psolve, b, x0, rtol, maxiter, *, row=None):
    """``scipy.sparse.linalg.cg``, step for step, on torch vectors."""

    def dot(a, c):
        return _tsum(a * c, row=row)

    x = x0.clone()
    bnrm2 = float(torch.sqrt(dot(b, b)))
    atol = rtol * bnrm2
    if bnrm2 == 0:
        return b.clone()
    r = b - matvec(x) if bool(torch.any(x != 0)) else b.clone()
    rho_prev, p = None, None
    for it in range(maxiter):
        if float(torch.sqrt(dot(r, r))) < atol:
            return x
        z = psolve(r)
        rho_cur = dot(r, z)
        if it > 0:
            p = p * (rho_cur / rho_prev) + z
        else:
            p = z.clone()
        q = matvec(p)
        alpha = rho_cur / dot(p, q)
        x = x + alpha * p
        r = r - alpha * q
        rho_prev = rho_cur
    return x


@_blas_single_thread
def _charbonnier_regularize(
    field0,
    valid_field,
    *,
    tau=1.5,
    n_artur=5,
    cg_maxiter=20,
    cg_tol=1e-4,
    device="cpu",
    verbose=False,
):
    r"""Edge-preserving regularization of a PE-last field (Stage 3).

    Minimizes

    .. math::

        E(u) = \frac{1}{2}\|u - u_0\|^2_{valid}
             + \sum_i \lambda_i \sum \phi(D_i u)
             + \frac{1}{2} \sum_{i<j} \sqrt{\lambda_i \lambda_j}
               \sum \phi(D^{\pm}_{ij} u / \sqrt{2})

    with the Charbonnier potential
    :math:`\phi(t) = (2/\delta)(\sqrt{\delta^2 + t^2} - \delta)`, axial
    differences :math:`D_i` and diagonal differences :math:`D^{\pm}_{ij}`
    (a diagonal step is :math:`\sqrt{2}` voxels long).
    The PE penalty is up-weighted by the squared ratio of the PE and cross-PE
    noise, :math:`\delta = \tau \sigma_\perp`, and :math:`\lambda_\perp`
    is set by the Morozov discrepancy principle on the constant-weight
    problem. The solver is half-quadratic IRLS with FFT-preconditioned
    conjugate gradients.

    Parameters
    ----------
    field0 : ndarray
        Raw field, PE axis last.
    valid_field : ndarray of bool
        Voxels whose data term is used.
    tau : float, optional
        Edge knee in units of the cross-PE field noise.
    n_artur : int, optional
        Maximum outer IRLS iterations.
    cg_maxiter : int, optional
        Conjugate-gradient iterations per IRLS step.
    cg_tol : float, optional
        Relative CG tolerance.
    device : str, optional
        Torch device with float64 support.
    verbose : bool, optional
        Log the IRLS progress.

    Returns
    -------
    field : ndarray
        The regularized field, PE axis last.

    Notes
    -----
    The energy is convex and the iteration starts from ``field0``.
    """
    dev = torch.device(device)
    shape = field0.shape
    ndim = field0.ndim

    per_axis = _estimate_field_noise(field0, valid_field)
    sigma_pe = per_axis[-1]
    sigma_cross = float(np.mean(per_axis[:-1]))
    delta = tau * sigma_cross
    pe_ratio = (sigma_pe / max(sigma_cross, 1e-8)) ** 2

    f0 = _as_f64(field0, dev)
    valid_f = _as_f64(valid_field.astype(np.float64), dev)

    def weight_fn(t):
        # Charbonnier IRLS weight: phi'(t) / (2 t)
        return 1.0 / (delta * torch.sqrt(delta * delta + t * t))

    lam_perp = _t_morozov_lambda_l2(f0, valid_f, sigma_pe, pe_ratio)
    lam_pe = lam_perp * pe_ratio
    lams = [lam_perp] * (ndim - 1) + [lam_pe]
    if verbose:
        logger.info(
            f"  charbonnier: lam_perp={lam_perp:.3e} lam_pe={lam_pe:.3e} "
            f"delta={delta:.3f}"
        )

    diag_pairs = [
        (i, j, d) for i in range(ndim) for j in range(i + 1, ndim) for d in (+1, -1)
    ]

    u = f0.clone()
    rhs = (valid_f * f0).reshape(-1)

    for it in range(n_artur):
        w_axis_list, w_axis_means = [], []
        for ax in range(ndim):
            w = _slab_map(lambda v, ax=ax: weight_fn(_tdiff(v, ax)), u, (ax,))
            w_axis_list.append((_slab_map(lambda v, ax=ax: lams[ax] * v, w, ()), ax))
            w_axis_means.append(float(_tmean(w)))

        w_diag_list, means = [], []
        for ax0, ax1, direction in diag_pairs:

            def diag_weight(v, *, ax0=ax0, ax1=ax1, direction=direction):
                dst, src = _t_diag_slices(v, ax0, ax1, direction)
                return weight_fn((dst - src) / _SQRT2)

            w = _slab_map(diag_weight, u, (ax0, ax1))
            lam = np.sqrt(lams[ax0] * lams[ax1])
            lw = _slab_map(lambda v, lam=lam: (0.25 * lam) * v, w, ())
            w_diag_list.append((lw, ax0, ax1, direction))
            means.append(float(_tmean(w)))
        # (+1, -1) of each pair of axes
        w_diag_means = list(zip(means[0::2], means[1::2]))

        matvec = functools.partial(
            _t_apply_artur_op,
            w_data=valid_f,
            w_axis=w_axis_list,
            w_diag=w_diag_list,
            shape=shape,
        )
        symbol = _t_const_weight_symbol(shape, lams, w_axis_means, w_diag_means, dev)
        precond = functools.partial(
            _fft_precond,
            inv_sym=_rfft_half(1.0 / torch.clamp(symbol, min=1e-8)),
            shape=shape,
            workers=_num_threads(),
        )

        u_new = _t_pcg(
            matvec, precond, rhs, u.reshape(-1), cg_tol, cg_maxiter, row=shape[-1]
        ).reshape(shape)
        change = float(torch.sqrt(_tmean((u_new - u) ** 2)))
        u = u_new
        if verbose:
            logger.info(
                f"  IRLS {it + 1}/{n_artur}: change={change:.5f} "
                f"xPE_noise={_t_cross_pe_grad_std(u):.4f}"
            )
        if change < 1e-5:
            break

    return u.cpu().numpy()


def _fft_precond(r, *, inv_sym, shape, workers):
    """The constant-weight Fourier preconditioner applied to the vector ``r``."""
    out = _t_irfft(_t_rfft(r.reshape(shape), workers) * inv_sym, shape, workers)
    return out.reshape(-1)


# ============================================================================
# Stage 4: fluid CDF-SSD refinement
# ============================================================================
# The field descends the sum of squared differences (SSD) between the two
# corrected images, each obtained by the sum-conserving pullback of Stage 5
# written in torch. Each step's gradient is smoothed by an anisotropic
# Gaussian (the fluid regularization) and scaled so that the largest field
# change is the level's maximum step; every ``_DENOISE_EVERY`` steps the field
# goes through an edge-aware diffusion. Coarse levels first.

_GAUSS_KERNELS = {}


def _gaussian_t(x, sigmas, *, order=None):
    """``_gaussian_mt`` on a torch tensor, on its device: separable,
    edge-replicated, truncated at 4 sigma as SciPy's.

    The accumulation is float32 (SciPy's is float64), so the result equals
    ``_gaussian_mt`` to rounding. Each axis is one 2-D convolution with a
    k x 1 kernel over a batch of slices."""
    nd = x.ndim
    y = x if nd == 3 else x.reshape((1,) * (3 - nd) + tuple(x.shape))
    off = 3 - nd
    for ax in range(nd) if order is None else order:
        sg = float(sigmas[ax])
        if not sg > 1e-15:
            continue
        key = (sg, str(x.device), x.dtype)
        w = _GAUSS_KERNELS.get(key)
        if w is None:
            r = int(4.0 * sg + 0.5)
            k = np.exp(-0.5 / (sg * sg) * np.arange(-r, r + 1, dtype=np.float64) ** 2)
            w = _GAUSS_KERNELS[key] = torch.as_tensor(
                k / k.sum(), dtype=x.dtype, device=x.device
            )
        r = (w.numel() - 1) // 2
        a = ax + off
        if a == 2:  # along the last axis: slices are (B, 1, H, W)
            z = F.conv2d(
                F.pad(y.unsqueeze(1), (r, r, 0, 0), mode="replicate"),
                w.view(1, 1, 1, -1),
            )
            y = z.squeeze(1)
        else:  # bring the axis to H, the other leading one to the batch
            z = (y if a == 1 else y.transpose(0, 1)).unsqueeze(1)
            z = F.conv2d(
                F.pad(z, (0, 0, r, r), mode="replicate"), w.view(1, 1, -1, 1)
            ).squeeze(1)
            y = z if a == 1 else z.transpose(0, 1)
    return y.reshape(x.shape)


def _gaussian_mt(x, sigmas, *, order=None):
    """``scipy.ndimage.gaussian_filter(x, sigmas, mode="nearest")`` with each
    axis' line filter run on slabs in threads (SciPy releases the GIL there).

    The code per line is the same, so the bits are the same. ``order``: the
    axes in the order they are filtered (default 0, 1, ...; the intermediate
    results are rounded to ``x.dtype``, so the order is part of the result)."""
    from scipy.ndimage import gaussian_filter1d

    pool, nt = _pool()
    cur, out = x, None
    for ax in range(x.ndim) if order is None else order:
        sg = float(sigmas[ax])
        if not sg > 1e-15:
            continue
        if out is None:
            out = np.empty(x.shape, dtype=x.dtype)

        def job(sl, *, cur=cur, ax=ax, sg=sg, out=out):
            gaussian_filter1d(cur[sl], sg, axis=ax, output=out[sl], mode="nearest")

        list(pool.map(job, _slabs(x.shape, ax, nt)))
        cur = out
    return x.copy() if out is None else out


def _fwhm_to_sigma(fwhm):
    return fwhm / math.sqrt(8 * math.log(2))


def _smooth(v, fwhm_mm, vox_mm):
    """Gaussian smoothing of a float32 volume, FWHM in mm."""
    if fwhm_mm <= 0:
        return v
    sig = _fwhm_to_sigma(fwhm_mm)
    return _gaussian_mt(v, [sig / d for d in vox_mm])


def _block_sub(v, ss):
    if ss <= 1:
        return v
    pads = [(0, (ss - s % ss) % ss) for s in v.shape]
    if any(p[1] for p in pads):
        v = np.pad(v, pads, mode="edge")
    a, b, c = v.shape
    return (
        v.reshape(a // ss, ss, b // ss, ss, c // ss, ss)
        .mean(axis=(1, 3, 5))
        .astype(np.float32)
    )


def _upsample(f, target):
    ft = torch.from_numpy(f)[None, None]
    return F.interpolate(ft, size=list(target), mode="trilinear", align_corners=True)[
        0, 0
    ].numpy()


def _pm_denoise(u, axes, delta, *, n_it=4, dt=0.2):
    """Edge-aware (Perona-Malik) diffusion of the field along ``axes`` (the
    cross-PE axes), with the Charbonnier conductance
    ``1 / sqrt(1 + (d / delta)^2)``.

    Flat regions diffuse while sharp displacement edges (air-tissue
    boundaries) are kept; the PE axis is left untouched. ``u``: torch tensor;
    a new tensor is returned."""
    if u.device.type == "cpu":
        # NumPy's operations (torch.sqrt is not correctly rounded in every
        # build, so NumPy keeps the field the same on every platform), on
        # slabs in threads: a slab is cut along an axis other than the one
        # differenced, so it needs no neighbors.
        pool, nt = _pool()
        un = u.numpy()
        nd = un.ndim
        for _ in range(n_it):
            upd = np.zeros_like(un)
            for ax in axes:
                lo = [slice(None)] * nd
                lo[ax] = slice(0, -1)
                hi = [slice(None)] * nd
                hi[ax] = slice(1, None)

                def job(sl, *, un=un, upd=upd, ax=ax, lo=tuple(lo), hi=tuple(hi)):
                    d = np.diff(un[sl], axis=ax)
                    flux = (1.0 / np.sqrt(1.0 + (d / delta) ** 2)) * d
                    up = upd[sl]
                    up[lo] += flux
                    up[hi] -= flux

                list(pool.map(job, _slabs(un.shape, ax, nt)))
            un = un + dt * upd
        return torch.from_numpy(un)
    for _ in range(n_it):
        upd = torch.zeros_like(u)
        for ax in axes:
            d = u.diff(dim=ax)
            flux = torch.rsqrt(1.0 + (d / delta) ** 2) * d
            m = d.shape[ax]
            upd.narrow(ax, 0, m).add_(flux)
            upd.narrow(ax, 1, m).sub_(flux)
        u = u + dt * upd
    return u


def _cdf_lines(img_lines):
    """Cumulative sums along the lines: (N, n) -> (N, n + 1)."""
    N, n = img_lines.shape
    cdf = torch.zeros(N, n + 1, device=img_lines.device, dtype=img_lines.dtype)
    cdf[:, 1:] = torch.cumsum(torch.clamp(img_lines, min=0.0), dim=1)
    return cdf


def _left_index(me, n):
    """Index (as float) of the voxel edge left of each mapped edge, and
    f + 0.5: what ``searchsorted(arange(n + 1) - 0.5, me).clamp(1, n) - 1``
    returns, without the search.

    With f = floor(me), the first edge not below me is f + 1 if
    me <= f + 0.5 and f + 2 otherwise; f + 0.5 is exact in floating point and
    so is the comparison. (Not floor(me + 0.5): in float32 that lands on the
    wrong side of an integer boundary for edges on or near the grid, which is
    everywhere the displacement is zero, and the refinement amplifies the
    difference.)"""
    f = torch.floor(me)
    thr = f + 0.5
    f.add_(me > thr).clamp_(0, n - 1)
    return f, thr


def _pullback_cached(cdf, mapped_edges, lo, hi):
    """Differentiable mass-conserving CDF pullback of the lines whose CDF is
    ``cdf`` (differentiable in ``mapped_edges`` and ``cdf``)."""
    n = cdf.shape[1] - 1
    me = torch.clamp(mapped_edges, lo, hi)
    with torch.no_grad():
        f, _ = _left_index(me, n)
        x_l = f - 0.5
        il = f.long()
    c_l = torch.gather(cdf, 1, il)
    c_r = torch.gather(cdf, 1, il + 1)
    w = me - x_l  # the edges are one voxel apart: no division
    cm = c_l + w * (c_r - c_l)
    return torch.abs(cm[:, 1:] - cm[:, :-1])


class _FluidSSD:
    """SSD between the two corrected images of one level and its gradient in
    the field, PE last.

    The PE+ image's CDF is computed once; so is the PE- image's unless that
    image changes at every step (joint motion, ``b_pe=None``)."""

    def __init__(self, a_pe, *, b_pe=None):
        self.shape = tuple(a_pe.shape)
        self.n = n = self.shape[-1]
        self.N = N = int(np.prod(self.shape[:-1]))
        dt, dev = a_pe.dtype, a_pe.device
        self.cdf_a = _cdf_lines(a_pe.reshape(N, n))
        self.cdf_b = None if b_pe is None else _cdf_lines(b_pe.reshape(N, n))
        orig = torch.arange(n + 1, device=dev, dtype=dt) - 0.5
        self.lo, self.hi = float(orig[0]), float(orig[-1])
        self.edges = orig.unsqueeze(0)
        self.den = 4.0 * N * n
        self.g0 = torch.ones((), device=dev, dtype=dt) / self.den

    def _edges_field(self, U):
        """Voxel-center displacements (N, n) -> voxel-edge displacements
        (N, n + 1)."""
        N, n = U.shape[0], self.n
        ue = torch.empty(N, n + 1, device=U.device, dtype=U.dtype)
        mid = ue[:, 1:-1]
        mid.copy_(U[:, :-1]).add_(U[:, 1:]).mul_(0.5)
        # The two FOV-end edges take the displacement of the interior edge
        # next to them, not of the end voxel: the interior edge averages
        # cancel the alternating component (+a, -a, ...) of a line, and end
        # edges that followed the end voxel would let the data at the FOV ends
        # drive that component along the whole line. Lines of 2 voxels have
        # no interior edge to copy and keep the end voxels.
        if n > 2:
            ue[:, 0] = ue[:, 1]
            ue[:, -1] = ue[:, -2]
        else:
            ue[:, 0] = U[:, 0]
            ue[:, -1] = U[:, -1]
        return ue

    def _half(self, cdf, raw):
        """One arm: (differences of the CDF at the mapped edges ``raw``, the
        CDF's slope there, where ``raw`` is inside the field of view)."""
        n = self.n
        me = torch.clamp(raw, self.lo, self.hi)
        f, buf = _left_index(me, n)
        il = f.long()
        torch.sub(f, 0.5, out=buf)  # x_l
        torch.sub(me, buf, out=buf)  # w
        c_l = torch.gather(cdf, 1, il)
        slope = torch.gather(cdf[:, 1:], 1, il).sub_(c_l)
        buf.mul_(slope).add_(c_l)  # CDF at the mapped edges
        D = buf[:, 1:] - buf[:, :-1]
        # eq: inside the clamp, where its gradient is 1
        return D, slope, raw.eq(me)

    def _back(self, D, slope, mask, per):
        N, n = D.shape[0], self.n
        gD = torch.sgn(D).mul_(per)
        gc = torch.zeros(N, n + 1, device=D.device, dtype=D.dtype)
        gc[:, 1:] = gD
        gc[:, :-1].sub_(gD)
        return gc.mul_(slope).mul_(mask)

    def _rows(self, U, cdf_a, cdf_b):
        """(residual a - b, gradient) of a block of lines; every operation is
        per line."""
        N, n = U.shape[0], self.n
        ue = self._edges_field(U)
        Da, sa, ma = self._half(cdf_a, self.edges + ue)
        Db, sb, mb = self._half(cdf_b, self.edges - ue)
        res = Da.abs() - Db.abs()
        per = res.mul(2.0).mul_(self.g0)
        gue = self._back(Da, sa, ma, per).add_(self._back(Db, sb, mb, per))
        g = torch.zeros(N, n, device=U.device, dtype=U.dtype)
        extrap = n > 2
        if extrap:
            # adjoint of the FOV-end edges of _edges_field: they are copies of
            # the interior edges next to them
            gue = gue.clone()
            gue[:, 1].add_(gue[:, 0])
            gue[:, -2].add_(gue[:, -1])
        h = gue[:, 1:-1] * 0.5
        g[:, :-1] = h
        g[:, 1:].add_(h)
        if not extrap:
            g[:, 0].add_(gue[:, 0])
            g[:, -1].add_(gue[:, -1])
        return res, g

    def value_grad(self, u):
        """(SSD as a 0-d tensor, gradient with u's shape), written out (no
        autograd graph). ``u``: contiguous, PE last.

        On the CPU the lines are processed in blocks on the thread pool: many
        of the operations here
        (gathers, strided copies) are serial in torch, and a pass over the
        whole volume per operation is bound by memory bandwidth, where a block
        stays in cache. The values do not depend on the blocks; the SSD is
        summed over the whole residual."""
        N, n = self.N, self.n
        U = u.reshape(N, n)
        rows = _BLOCK_LINES
        if u.device.type != "cpu" or N <= 2 * rows or _num_threads() == 1:
            res, g = self._rows(U, self.cdf_a, self.cdf_b)
            return (res**2).sum() / self.den, g.reshape(self.shape)
        pool, nt = _pool()
        nt = min(nt, _BLOCK_WORKERS)  # more threads contend (GIL, memory)
        res = torch.empty(N, n, dtype=u.dtype)
        g = torch.empty(N, n, dtype=u.dtype)
        cuts = _cuts(N, nt)

        def job(i):
            for r0 in range(cuts[i], cuts[i + 1], rows):
                sl = slice(r0, min(r0 + rows, cuts[i + 1]))
                res[sl], g[sl] = self._rows(U[sl], self.cdf_a[sl], self.cdf_b[sl])

        list(pool.map(job, range(nt)))
        return (res**2).sum() / self.den, g.reshape(self.shape)

    def _residual(self, u, b_pe, *, rows=slice(None)):
        """Difference of the two corrected images on the lines ``rows``, with
        the PE- image given; differentiable in ``u`` and ``b_pe``."""
        n = self.n
        ue = self._edges_field(u.reshape(-1, n))
        ca = _pullback_cached(self.cdf_a[rows], self.edges + ue, self.lo, self.hi)
        cb = _pullback_cached(
            _cdf_lines(b_pe.reshape(-1, n)), self.edges - ue, self.lo, self.hi
        )
        return ca - cb

    def value_autograd(self, u, b_pe):
        """SSD with the PE- image given at each step (joint motion), by
        autograd."""
        return (self._residual(u, b_pe) ** 2).sum() / self.den

    def value_grad_motion(self, u, pe, vol, world, spacing, rot, shift):
        """SSD when the PE- image is ``vol`` moved rigidly: sampled, for the
        point x of ``world``, at the voxel coordinates
        ``(rot @ x + shift) / spacing`` (the pullback out(x) = vol(A x)).
        ``u``: PE last; ``world``: (X, Y, Z, 3), original orientation, ``pe``
        its PE axis. Returns (SSD, gradient in ``u``, in ``rot``, in
        ``shift``).

        Below the SSD every operation is per voxel or per line, so the volume
        is differentiated in slabs on the thread pool, one slab per thread
        (more, smaller slabs contend for the GIL). The values do not depend on the
        slabs: the SSD and the two motion gradients are summed over the whole
        volume."""
        n, lead = self.n, self.shape[0]
        per = self.N // lead  # lines per index of the leading axis
        ax = 0 if pe != 0 else 1  # that axis in the original orientation
        res = torch.empty(self.N, n, dtype=u.dtype, device=u.device)
        gu = torch.empty_like(u)
        gy = torch.empty_like(world)
        grot = torch.empty(*world.shape, 3, dtype=world.dtype, device=world.device)

        def job(sl):
            m = sl.stop - sl.start
            rows = slice(sl.start * per, sl.stop * per)
            w = world.narrow(ax, sl.start, m)
            j = ((w[..., None, :] * rot).sum(-1) + shift) / spacing
            with torch.enable_grad():
                ub = u[sl].requires_grad_(True)
                j.requires_grad_(True)
                b = torch.movedim(_sample_coords(vol, j), pe, -1)
                r = self._residual(ub, b, rows=rows)
                gu[sl], gj = torch.autograd.grad((r**2).sum() / self.den, [ub, j])
            res[rows] = r.detach()
            # adjoint of the affine map, up to the sums over the volume
            g = gj / spacing
            gy.narrow(ax, sl.start, m).copy_(g)
            grot.narrow(ax, sl.start, m).copy_(g[..., None] * w[..., None, :])

        nt = _num_threads()
        with torch.no_grad():
            if u.device.type != "cpu" or nt == 1:
                job(slice(0, lead))
            else:
                cuts = _cuts(lead, min(lead, nt))
                pool, _ = _pool()
                list(pool.map(job, map(slice, cuts[:-1], cuts[1:])))
            ssd = (res**2).sum() / self.den
            return ssd, gu, grot.sum_to_size(3, 3), gy.sum_to_size(3)


# -- joint motion (Stage 0) --------------------------------------------------


def _rigid_from_params_t(rot, trans, center, pe_axis):
    """4x4 world transform (torch) from a rotation vector ``rot`` [3] and the
    cross-PE translation ``trans`` [2], rotating about ``center``."""
    w = rot
    th2 = (w * w).sum()
    K = torch.zeros(3, 3, dtype=rot.dtype)
    K = K.index_put(
        (torch.tensor([0, 0, 1, 1, 2, 2]), torch.tensor([1, 2, 0, 2, 0, 1])),
        torch.stack([-w[2], w[1], w[2], -w[0], -w[1], w[0]]),
    )
    th = torch.sqrt(th2 + 1e-30)
    a = torch.where(th2 < 1e-8, 1 - th2 / 6, torch.sin(th) / th)
    b = torch.where(th2 < 1e-8, 0.5 - th2 / 24, (1 - torch.cos(th)) / (th2 + 1e-30))
    R = (
        torch.eye(3, dtype=rot.dtype)
        + a * K
        + b * (K[:, :, None] * K[None, :, :]).sum(1)
    )
    cross = [k for k in range(3) if k != pe_axis]
    t = torch.zeros(3, dtype=rot.dtype).index_put((torch.tensor(cross),), trans)
    c = torch.as_tensor(center, dtype=rot.dtype)
    top = torch.cat([R, (t + c - (R * c).sum(1))[:, None]], dim=1)
    return torch.cat(
        [top, torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=rot.dtype)], dim=0
    )


def _trilinear_t(vol_t, j):
    """Trilinear interpolation of ``vol_t`` at voxel coordinates ``j``
    (..., 3), zero outside: ``F.grid_sample`` from gathers, for devices
    without the 3-D sampler. Differentiable in ``j`` and ``vol_t``."""
    shp = j.shape[:-1]
    j = j.reshape(-1, 3)
    n = vol_t.shape
    base = torch.floor(j).detach()
    f = j - base
    i0 = base.long()
    flat = vol_t.reshape(-1)
    out = None
    for da in (0, 1):
        for db in (0, 1):
            for dc in (0, 1):
                ia, ib, ic = i0[:, 0] + da, i0[:, 1] + db, i0[:, 2] + dc
                ok = (
                    (ia >= 0)
                    & (ia < n[0])
                    & (ib >= 0)
                    & (ib < n[1])
                    & (ic >= 0)
                    & (ic < n[2])
                )
                w = (
                    (f[:, 0] if da else 1 - f[:, 0])
                    * (f[:, 1] if db else 1 - f[:, 1])
                    * (f[:, 2] if dc else 1 - f[:, 2])
                ) * ok
                v = flat[
                    (ia.clamp(0, n[0] - 1) * n[1] + ib.clamp(0, n[1] - 1)) * n[2]
                    + ic.clamp(0, n[2] - 1)
                ]
                out = w * v if out is None else out + w * v
    return out.reshape(shp)


def _rigid_parts(A, like):
    """Rotation and translation of the 4x4 transform ``A``, with the dtype and
    device of ``like``. Differentiable in ``A``."""
    # the dtype, then the device (in two steps: MPS cannot hold the float64 on
    # the way)
    rot = A[:3, :3].to(like.dtype).to(like.device)
    return rot, A[:3, 3].to(like.dtype).to(like.device)


def _sample_coords(vol_t, j):
    """``vol_t`` interpolated at the voxel coordinates ``j`` (..., 3);
    trilinear, zero outside. Differentiable in ``j``."""
    if vol_t.device.type == "mps":  # no 3-D grid_sample there
        return _trilinear_t(vol_t, j.to(vol_t.dtype))
    n = torch.as_tensor(vol_t.shape, dtype=j.dtype, device=j.device)
    g = (2 * j / (n - 1) - 1).flip(-1).to(vol_t.dtype)
    return F.grid_sample(
        vol_t[None, None],
        g[None],
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0, 0]


# -- one level, all levels ---------------------------------------------------


def _run_level(
    field_lv,
    lr_t,
    rl_t,
    pe_axis,
    n_steps,
    sigma_cross,
    sigma_pe,
    max_step,
    *,
    momentum,
    patience,
    motion=None,
):
    """Fluid-regularized gradient descent on the CDF-SSD of one level.

    ``field_lv``: float32 field of the level, original orientation; ``lr_t``,
    ``rl_t``: the level's images (torch, on the device the level runs on).
    ``motion``: for a rigid motion of the PE- image estimated with the field
    (see ``_fluid_refine``), the tuple (function returning the current
    estimate's rotation and translation, the PE- volume they move, the world
    coordinates of the level's voxels, the volume's voxel size, optimizer
    that steps the estimate).

    The step direction is a heavy-ball average of the gradients,
    ``m <- momentum * m + g``, carried across the denoise steps. The level
    runs until the SSD has not improved by ``_STAGE4_TOL`` (relative) for
    ``patience`` steps, and at most ``_STAGE4_MAX_SCALE`` times the schedule's
    ``n_steps``: the number of steps is set by convergence.

    On the CPU the field does not depend on the thread count. On another
    device every step stays on the device; the smoothing is then a float32
    convolution and the result agrees with the CPU's to rounding, amplified by
    the iteration. Returns (field, diagnostics)."""
    dev = lr_t.device
    cpu = dev.type == "cpu"
    ndim = field_lv.ndim
    pe = pe_axis % ndim
    a_pe = torch.movedim(lr_t, pe, -1)
    b_pe = torch.movedim(rl_t, pe, -1)
    u = torch.from_numpy(
        np.array(np.moveaxis(field_lv, pe, -1), dtype=np.float32, order="C")
    ).to(dev)
    # position, PE last, of each original axis: the smoothing and the denoise
    # visit the axes in the original order (the intermediate rounding makes
    # the order part of the result)
    pos = [ndim - 1 if k == pe else k - (k > pe) for k in range(ndim)]
    sig = [sigma_cross] * ndim
    sig[ndim - 1] = sigma_pe
    pm_axes = [pos[k] for k in range(ndim) if k != pe]
    # Edge scale of the denoise: the noise of the field's gradients across PE
    # (``_cross_pe_grad_std`` leaves out the last axis, so PE goes there first).
    delta = max(_DENOISE_TAU * _cross_pe_grad_std(np.moveaxis(field_lv, pe, -1)), 0.05)

    max_steps = int(n_steps * _STAGE4_MAX_SCALE)

    fs = _FluidSSD(a_pe, b_pe=None if motion is not None else b_pe)
    if motion is not None:
        rigid, vol, world, spacing, motion_opt = motion

    ssd0 = ssd_last = None
    t0 = time.time()
    nit = 0
    m_acc = None
    best_ssd, since_best = float("inf"), 0
    for step in range(max_steps):
        if motion is None:
            with torch.no_grad():
                ssd, g = fs.value_grad(u)
        else:
            motion_opt.zero_grad()
            rot, shift = rigid()
            ssd, g, grot, gshift = fs.value_grad_motion(
                u, pe, vol, world, spacing, rot.detach(), shift.detach()
            )
            # on to the motion parameters
            torch.autograd.backward([rot, shift], [grot, gshift])
            motion_opt.step()
        ssd_last = float(ssd)
        if step == 0:
            ssd0 = ssd_last  # the first step's value is the start's

        with torch.no_grad():
            m_acc = g if m_acc is None else m_acc.mul_(momentum).add_(g)
            if cpu:
                gs = torch.from_numpy(_gaussian_mt(m_acc.numpy(), sig, order=pos))
            else:
                gs = _gaussian_t(m_acc, sig, order=pos)
            # a NumPy float32 scalar: the step scale below is float32 arithmetic
            g_max = gs.abs().max().cpu().numpy()[()]
            if g_max > 1e-12:
                gs.mul_(float(max_step / g_max))
            u -= gs
            if (step + 1) % _DENOISE_EVERY == 0:
                u = _pm_denoise(u, pm_axes, delta, n_it=_DENOISE_ITERS)

        nit = step + 1
        if ssd_last < best_ssd * (1.0 - _STAGE4_TOL):
            best_ssd, since_best = ssd_last, 0
        else:
            since_best += 1
        if since_best >= patience:
            break

    out = np.ascontiguousarray(torch.movedim(u.detach(), -1, pe).cpu().numpy())
    return out, {
        "ssd0": ssd0,
        "ssd": ssd_last,
        "nit": nit,
        "max_steps": max_steps,
        "early_stop": nit < max_steps,
        "dt": time.time() - t0,
    }


def _project_pe_bound(u, pe_axis, *, bound=None):
    """Least-squares projection of ``u`` onto
    ``{|u[i + 1] - u[i]| <= bound along PE}``.

    The forward-difference bound makes the voxel-center maps x +/- u monotone,
    and so (their averages) the edge maps of ``field_jacobian``: J and 2 - J
    are both >= 1 - bound. Each PE line is projected on its own, exactly: with
    v = u + bound * i the lower bound says v is non-decreasing (isotonic
    regression, pool-adjacent-violators), likewise the upper bound for
    u - bound * i, and Dykstra's alternation gives the projection onto both.
    It changes the field only around the violations and keeps every line's
    mean. Lines without a violation, in practice nearly all, are returned
    untouched. Returns (field, number of lines changed)."""
    from scipy.optimize import isotonic_regression

    c = (1.0 - _FOLD_EPS) if bound is None else float(bound)
    up = np.moveaxis(u, pe_axis, -1)
    n = up.shape[-1]
    tol = 1e-5  # float32 round-off of a projected field
    bad = (np.abs(np.diff(up, axis=-1)) > c + tol).any(axis=-1)
    if not bad.any():
        return u, 0
    out = np.moveaxis(u.copy(), pe_axis, -1)  # view on the copy
    ramp = c * np.arange(n, dtype=np.float64)
    lines = up[bad].astype(np.float64)
    for k in range(lines.shape[0]):
        y = lines[k]
        d = np.diff(y)
        lo, hi = (d < -c).any(), (d > c).any()
        if lo and not hi:
            y = isotonic_regression(y + ramp).x - ramp
        elif hi and not lo:
            y = ramp - isotonic_regression(ramp - y).x
        else:  # both bounds active on this line: Dykstra
            p = np.zeros(n)
            q = np.zeros(n)
            for _ in range(500):
                a = isotonic_regression(y + p + ramp).x - ramp
                p = y + p - a
                y_new = ramp - isotonic_regression(ramp - (a + q)).x
                q = a + q - y_new
                moved = np.abs(y_new - y).max()
                y = y_new
                if moved < 1e-7 and np.abs(np.diff(y)).max() <= c + 1e-9:
                    break
        # float32 round-off of the field must not put a difference back over
        # the bound
        y32 = y.astype(out.dtype)
        if np.abs(np.diff(y32.astype(np.float64))).max() >= 1.0:
            m = y.mean()
            y32 = (m + (y - m) * (1.0 - 1e-6)).astype(out.dtype)
        lines[k] = y32
    out[bad] = lines.astype(out.dtype)
    return np.moveaxis(out, -1, pe_axis), int(bad.sum())


@_blas_single_thread
def _fluid_refine(
    data_plus,
    data_minus,
    init_field,
    voxel_size,
    *,
    pe_axis=0,
    schedule=_FLUID_SCHEDULE,
    pe_sigma_min=_STAGE4_PE_SIGMA_MIN,
    momentum=_STAGE4_MOMENTUM,
    patience=_STAGE4_PATIENCE,
    project=True,
    motion_center=None,
    device="cpu",
    verbose=False,
):
    """Multi-scale fluid refinement of the field (Stage 4).

    Heavy-ball gradient descent on the SSD between the two CDF-corrected
    images, with the step smoothed by an anisotropic Gaussian (fluid
    regularization) and a Perona-Malik denoise of the field every
    ``_DENOISE_EVERY`` steps. Each level runs until the SSD stops improving.

    Parameters
    ----------
    data_plus, data_minus : ndarray (X, Y, Z)
        PE+ and PE- volumes, original orientation.
    init_field : ndarray (X, Y, Z)
        Starting displacement field, original orientation, in voxels.
    voxel_size : sequence of 3 floats
        Voxel sizes in mm.
    pe_axis : int, optional
        Phase-encoding axis.
    schedule : sequence of tuples, optional
        Multi-scale schedule, as ``_FLUID_SCHEDULE``.
    pe_sigma_min : float, optional
        Each step is smoothed along PE with at least this sigma (voxels of
        the level), whatever the schedule says.
    momentum : float, optional
        Heavy-ball momentum, in [0, 1).
    patience : int, optional
        A level ends after this many steps without a relative SSD improvement
        of ``_STAGE4_TOL``.
    project : bool, optional
        Project the final field onto ``|du/dPE| <= 1 - _FOLD_EPS``, so that the
        maps of both arms stay invertible.
    motion_center : sequence of 3 floats, optional
        Head centroid in world mm. If given, a rigid motion of ``data_minus``
        about it is estimated with the field at every level (Stage 0) and
        returned as ``info["joint_A"]`` (pullback convention: the aligned
        image is ``data_minus(A x)``).
    device : str or torch.device, optional
        Torch device.
    verbose : bool, optional
        Log each level.

    Returns
    -------
    field : ndarray (X, Y, Z)
        Refined field (float32).
    info : dict
        Per-level diagnostics (``levels``), the run time (``total_time``) and
        ``fold_lines``, the number of PE lines the projection changed.
    """
    device = _resolve_device(device)
    shape = data_plus.shape
    pe = pe_axis % len(shape)

    sf = 100.0 / (0.5 * (float(data_plus.mean()) + float(data_minus.mean())))
    lr_sc = (data_plus * sf).astype(np.float32)
    rl_sc = (data_minus * sf).astype(np.float32)

    # C order: the block averages below sum in memory order, so the layout is
    # part of the result
    field = np.ascontiguousarray(init_field, dtype=np.float32)
    levels = []
    t_start = time.time()
    joint = motion_center is not None
    if joint:
        # the rigid grid's precision
        gdt = torch.float32 if device.type == "mps" else torch.float64
        th_rot = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        th_trans = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        spacing = torch.tensor([float(v) for v in voxel_size], dtype=gdt, device=device)

    for lvl, params in enumerate(schedule):
        ss, fwhm, n_steps, sig_c, sig_pe, max_step = params
        sig_pe = max(sig_pe, pe_sigma_min)
        vox_ss = [v * ss for v in voxel_size]
        lr_lv = _smooth(_block_sub(lr_sc, ss), fwhm, vox_ss)
        rl_lv = _smooth(_block_sub(rl_sc, ss), fwhm, vox_ss)

        field_lv = _smooth(_block_sub(field, ss), fwhm, vox_ss) / ss
        lr_t = torch.from_numpy(lr_lv).to(device)
        rl_t = torch.from_numpy(rl_lv).to(device)

        motion = None
        if joint:
            # World coordinates (mm) of the level's voxel centers. The PE-
            # image is interpolated (trilinear) from the full grid, not from
            # the level's: at zero motion a subsampled level's voxel centers
            # lie midway between full-grid voxels, where the smoothing that
            # interpolation adds is stationary. On the level's own grid that
            # smoothing is zero at zero motion and grows with the shift, so
            # the SSD has a local maximum there and a motion-free pair reports
            # a spurious rotation.
            sp_lv = torch.tensor(vox_ss, dtype=gdt, device=device)
            off_lv = torch.tensor(
                [(ss - 1) / 2.0 * v for v in voxel_size], dtype=gdt, device=device
            )
            idx = torch.stack(
                torch.meshgrid(
                    *[torch.arange(n, dtype=gdt, device=device) for n in rl_lv.shape],
                    indexing="ij",
                ),
                -1,
            )
            world = idx * sp_lv + off_lv
            if ss == 1:
                vol = rl_t
            else:
                vol = torch.from_numpy(_smooth(rl_sc, fwhm, voxel_size)).to(device)

            def rigid(*, world=world):
                A = _rigid_from_params_t(th_rot, th_trans, motion_center, pe)
                return _rigid_parts(A, world)

            # Adam restarts at every level
            motion_opt = torch.optim.Adam(
                [
                    {"params": [th_rot], "lr": _JOINT_LR_ROT * ss},
                    {"params": [th_trans], "lr": _JOINT_LR_TRANS * ss},
                ]
            )
            motion = (rigid, vol, world, spacing, motion_opt)
        field_lv, info = _run_level(
            field_lv,
            lr_t,
            rl_t,
            pe,
            n_steps,
            sig_c,
            sig_pe,
            max_step,
            momentum=momentum,
            patience=patience,
            motion=motion,
        )
        info.update(level=lvl + 1, ss=ss, fwhm=fwhm)
        levels.append(info)

        if verbose:
            es = " STOP" if info["early_stop"] else ""
            logger.info(
                f"  [{lvl + 1}/{len(schedule)}] ss={ss} fwhm={fwhm:.0f} "
                f"ssd {info['ssd0']:.1f}->{info['ssd']:.1f} "
                f"iter={info['nit']}/{info['max_steps']}{es} dt={info['dt']:.1f}s"
            )

        field = _upsample(field_lv, shape) * ss if ss > 1 else field_lv

    fold_lines = 0
    if project:  # after the last upsampling
        field, fold_lines = _project_pe_bound(field, pe)
    out = {
        "levels": levels,
        "total_time": time.time() - t_start,
        "fold_lines": fold_lines,
    }
    if joint:
        with torch.no_grad():
            out["joint_A"] = _rigid_from_params_t(
                th_rot, th_trans, motion_center, pe
            ).numpy()
    return field, out


# ============================================================================
# Stage 0: inter-arm motion
#
# Susceptibility displacement is odd under a PE-polarity flip, while bulk
# subject motion between the two runs is even. The shared-field model can
# represent only the odd part, so motion between the acquisitions would be
# read by the transport step as spurious displacement.
# ============================================================================


def _head_mask(vol):
    return vol > 0.075 * np.percentile(vol, 99)


def _voxel_affine(A, voxel_size):
    """The world (mm) affine ``A`` as an affine between voxel coordinates of
    a grid with ``voxel_size``."""
    aff = np.diag([float(v) for v in voxel_size] + [1.0])
    return np.linalg.inv(aff) @ np.asarray(A, np.float64) @ aff


def _apply_world_affine(vol, A, ref_shape, voxel_size, *, order=_ARM_RESAMPLE_ORDER):
    """Resample ``vol`` through world affine ``A`` onto the ``ref_shape`` grid
    (pullback: out(x) = vol(A x), zero outside).

    ``order`` is the spline order; cubic overshoot below zero is clipped,
    since the transport stages need non-negative images."""
    from scipy.ndimage import affine_transform

    M = _voxel_affine(A, voxel_size)
    out = affine_transform(
        np.asarray(vol, np.float32),
        M[:3, :3],
        offset=M[:3, 3],
        output_shape=tuple(ref_shape),
        order=order,
        mode="grid-constant",
        cval=0.0,
    )
    return np.maximum(out, 0.0, out=out) if order > 1 else out


def _field_in_moving_frame(field, A, voxel_size):
    """The field (PE+ frame) resampled into the PE- arm's own frame.

    The aligned PE- arm is ``b(A x)``, so the PE- point ``y`` is the PE+ point
    ``A^-1 y``. The field is a scalar that moves with the head, and each arm
    displaces it along its own PE axis, so it is sampled and not rotated.
    Cubic B-spline, edge values extended past the field of view."""
    from scipy.ndimage import affine_transform

    Minv = np.linalg.inv(_voxel_affine(A, voxel_size))
    return affine_transform(
        np.asarray(field, np.float64),
        Minv[:3, :3],
        offset=Minv[:3, 3],
        output_shape=field.shape,
        order=3,
        mode="nearest",
    )


def minus_to_plus(data_minus, affine, voxel_size):
    """Move the corrected PE- output of :func:`sucor` onto the PE+ grid.

    :func:`sucor` returns the PE- image in its own frame. This applies the
    rigid transform between the two acquisitions (cubic B-spline, per
    volume), for comparing or combining the two outputs voxel by voxel. It is
    a second interpolation of the PE- data, so use it for comparison and keep
    the image in its own frame as the corrected one.

    Parameters
    ----------
    data_minus : ndarray, shape (X, Y, Z) or (X, Y, Z, T)
        Corrected PE- image.
    affine : array, shape (4, 4), or None
        Rigid transform between the acquisitions: ``info["minus_affine"]`` of
        the :func:`sucor` call, or None if it has none (no motion was
        removed).
    voxel_size : sequence of 3 floats
        Voxel sizes in mm.

    Returns
    -------
    moved : ndarray
        ``data_minus`` on the PE+ grid, or ``data_minus`` itself when
        ``affine`` is None.

    See Also
    --------
    sucor
    """
    if affine is None:
        return data_minus
    img = np.asarray(data_minus)
    grid = img.shape[:3]
    vols = img.reshape(*grid, -1)
    out = np.empty(vols.shape, dtype=img.dtype)
    for k in range(vols.shape[-1]):
        out[..., k] = _apply_world_affine(vols[..., k], affine, grid, voxel_size)
    return out.reshape(img.shape)


def _rigid_size(A):
    """(translation in mm, rotation in degrees) of a world rigid transform."""
    t = float(np.linalg.norm(A[:3, 3]))
    cos_t = np.clip((np.trace(A[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)
    return t, float(np.degrees(np.arccos(cos_t)))


def _estimate_arm_alignment(
    data_plus,
    data_minus,
    voxel_size,
    *,
    pe_axis=0,
    tol_mm=0.3,
    tol_deg=0.15,
    device="cpu",
    verbose=False,
):
    """Rigid transform aligning the PE- arm onto the PE+ arm (Stage 0).

    Registering the two raw arms cannot separate motion from distortion,
    because the odd distortion itself pulls them apart. Here five rigid
    parameters are optimized together with the field on the two coarse levels
    of Stage 4, started from a zero field: at those levels the field is
    smooth, cannot imitate the motion, and the residual between the corrected
    arms identifies it. The parameters are a rotation vector about the head
    centroid and the translation across PE. The uniform translation along PE
    is fixed at zero, because it equals a constant added to the field.

    Parameters
    ----------
    data_plus, data_minus : ndarray, shape (X, Y, Z)
        PE+ and PE- volumes.
    voxel_size : sequence of 3 floats
        Voxel sizes in mm.
    pe_axis : int, optional
        Phase-encoding axis.
    tol_mm, tol_deg : float, optional
        Motion below both is not removed.
    device : str or torch.device, optional
        Torch device.
    verbose : bool, optional
        Log each level.

    Returns
    -------
    A : ndarray, shape (4, 4), or None
        World affine mapping the PE- arm into the PE+ arm's frame (pullback
        convention: the aligned arm is ``data_minus(A x)``), or ``None`` if
        the motion is below tolerance.
    diag : dict
        Translation (mm) and rotation (degrees) found.
    """
    pe = pe_axis % data_plus.ndim
    a = np.clip(np.asarray(data_plus, np.float64), 0.0, None)
    b = np.clip(np.asarray(data_minus, np.float64), 0.0, None)
    c_head = np.argwhere(_head_mask(a)).mean(0) * np.asarray(voxel_size, float)
    _, info = _fluid_refine(
        a,
        b,
        np.zeros_like(a),
        voxel_size,
        pe_axis=pe,
        schedule=_FLUID_SCHEDULE[:2],
        pe_sigma_min=0.0,  # the schedule's own
        momentum=_STAGE0_MOMENTUM,
        project=False,
        motion_center=c_head,
        device=device,
        verbose=verbose,
    )
    A = np.asarray(info["joint_A"], np.float64)
    tot_mm, tot_deg = _rigid_size(A)
    diag = {
        "total_trans_mm": tot_mm,
        "total_rot_deg": tot_deg,
        "affine": A.tolist(),
    }
    if tot_mm < tol_mm and tot_deg < tol_deg:
        diag["affine"] = None
        return None, diag
    return A, diag


# ============================================================================
# Stage 1: inter-arm gain
# ============================================================================


def _block_mean(vol, ds):
    """Block-average by an integer factor (a remainder at the far faces is
    cropped)."""
    if ds <= 1:
        return vol
    sh = [(s // ds) * ds for s in vol.shape[:3]]
    v = vol[: sh[0], : sh[1], : sh[2]]
    return v.reshape(sh[0] // ds, ds, sh[1] // ds, ds, sh[2] // ds, ds).mean(
        axis=(1, 3, 5)
    )


def _smooth_log_ratio(ca, cb, voxel_size, fwhm_mm):
    """Head-masked, normalized-convolution smoothing of log(ca / cb), tapered
    to 0 outside the head."""
    from scipy.ndimage import binary_erosion

    m = binary_erosion(_head_mask(0.5 * (ca + cb)), iterations=3)
    sig = [_fwhm_to_sigma(fwhm_mm) / float(v) for v in voxel_size]
    lr = np.where(m, np.log(np.maximum(ca, 1e-6) / np.maximum(cb, 1e-6)), 0.0)
    den = gaussian_filter(m.astype(np.float64), sig)
    g = gaussian_filter(lr, sig) / np.maximum(den, 1e-3)
    return g * np.clip(den / 0.2, 0.0, 1.0)


def _estimate_arm_gain(
    data_plus,
    data_minus,
    voxel_size,
    *,
    pe_axis=0,
    fwhm_mm=24.0,
    downsample=2,
    tau=1.5,
    device="cpu",
):
    """Smooth multiplicative gain between the arms, as ``log(g+ / g-)`` (Stage 1).

    The two arms are separate acquisitions, so their receive (and at 7 T
    transmit) profiles differ smoothly. Column-wise transport normalizes each
    column's mass and would read a gain gradient along PE as a displacement
    drift. A regularized, refined correction does not reproduce that drift,
    so the smooth ratio of the corrected pair recovers the gain. The
    correction (Stages 2-5) runs once on block-averaged arms.

    Parameters
    ----------
    data_plus, data_minus : ndarray, shape (X, Y, Z)
        PE+ and PE- volumes, motion-aligned.
    voxel_size : sequence of 3 floats
        Voxel sizes in mm.
    pe_axis : int, optional
        Phase-encoding axis.
    fwhm_mm : float, optional
        Smoothing of the log ratio.
    downsample : int, optional
        Block-averaging factor of the correction.
    tau : float, optional
        As in :func:`sucor`, for that inner correction.
    device : str or torch.device, optional
        Torch device.

    Returns
    -------
    log_gain : ndarray, shape (X, Y, Z)
        Logarithm of the gain ratio of the two arms.
    diag : dict
        ``rms_log_gain``: its root mean square inside the head.
    """
    from scipy.ndimage import zoom

    pe = pe_axis % data_plus.ndim
    ds = max(1, int(downsample))
    a_ds, b_ds = _block_mean(data_plus, ds), _block_mean(data_minus, ds)
    vox_ds = [float(v) * ds for v in voxel_size]
    field, _ = _estimate_field(
        np.asarray(a_ds, np.float64),
        np.asarray(b_ds, np.float64),
        pe,
        vox_ds,
        tau=tau,
        refine=True,
        device=_resolve_device(device),
        verbose=False,
    )
    ca = _apply_field_to_data(a_ds, field, pe, +1)
    cb = _apply_field_to_data(b_ds, field, pe, -1)
    g = _smooth_log_ratio(
        np.asarray(ca, np.float64), np.asarray(cb, np.float64), vox_ds, fwhm_mm
    )
    if ds > 1:
        g = zoom(
            g,
            [n / m for n, m in zip(data_plus.shape, g.shape)],
            order=1,
            mode="nearest",
        )
    head = _head_mask(data_plus + data_minus)
    return g, {"rms_log_gain": float(np.sqrt(np.mean(g[head] ** 2)))}


# ============================================================================
# Stage 5: correction
# ============================================================================

#: Interpolation of the CDF along PE: (weights of a field, pullback with them).
_INTERPOLATORS = {
    "linear": (_linear_weights, _pullback_batch),
    "cubic": (_cubic_weights, _pullback_batch_cubic),
}


def _check_interpolation(interpolation):
    if interpolation not in _INTERPOLATORS:
        raise ValueError(
            f"interpolation must be 'linear' or 'cubic', not {interpolation!r}"
        )


def _pe_last(field, pe_axis):
    """``field`` as float64 with the PE axis last."""
    return np.moveaxis(np.asarray(field, np.float64), pe_axis, -1)


def _jacobian_pe_last(field_pe_last):
    """Voxel-centerd Jacobian of the PE+ pullback, with the edge
    discretization of ``_pullback_batch``."""
    n = field_pe_last.shape[-1]
    u_edges = _edges_from_field(field_pe_last.reshape(-1, n))
    return (1.0 + np.diff(u_edges, axis=1)).reshape(field_pe_last.shape)


def _inverse_mapped_width(mapped_edges, n):
    """1 / width of every voxel after its two edges are mapped (and kept inside
    the field of view), and 0 where that width is zero. Multiplying a
    sum-conserving pullback by it removes the Jacobian factor: each output
    voxel is then the mean of the signal over the interval it is drawn from,
    in place of the sum."""
    width = np.abs(np.diff(np.clip(mapped_edges, -0.5, n - 0.5), axis=1))
    return np.divide(1.0, width, out=np.zeros_like(width), where=width > 1e-9)


def _apply_weights_to_volume(
    vol, pe_axis, weights, pullback, out_dtype, *, inverse_width=None
):
    """CDF pullback of one 3-D volume (float64 internally, ``out_dtype`` out)
    with an arm's interpolation ``weights``. If ``inverse_width``
    (``_inverse_mapped_width``) is given, the result is multiplied by it, which
    leaves out the Jacobian factor."""
    a = np.ascontiguousarray(np.moveaxis(vol, pe_axis, -1), dtype=np.float64)
    c_lines = pullback(a.reshape(-1, a.shape[-1]), None, weights=weights)
    if inverse_width is not None:
        c_lines *= inverse_width
    out = np.moveaxis(c_lines.reshape(a.shape), -1, pe_axis)
    if np.issubdtype(out_dtype, np.integer):
        info = np.iinfo(out_dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(out_dtype, copy=False)


def _num_workers(n_voxels_3d, num_threads):
    """Thread count for the 4-D pullback: at most ``num_threads`` (default: the
    usable CPUs, capped at 8) and few enough that the float64 working sets
    (about 32 bytes per voxel each) fit in available memory."""
    from dipy.utils.parallel import _available_ram

    n = _resolve_num_threads(num_threads)
    if num_threads is None:
        n = min(8, n)
    try:
        avail = float(_available_ram())
    except Exception:
        return max(1, n)
    per_worker = n_voxels_3d * 8 * 4
    return max(1, min(n, int(0.7 * avail // max(per_worker, 1))))


def _apply_field_to_data(
    data,
    field_pe_last,
    pe_axis,
    sign,
    *,
    interpolation="linear",
    num_threads=None,
    jacobian_modulation=True,
):
    """Apply one 3-D field to a volume or to every volume of a series.

    ``sign``: +1 for data acquired with the PE+ polarity, -1 for PE-. The
    interpolation weights are computed once; volumes run in parallel threads
    (NumPy releases the GIL in the pullback). ``jacobian_modulation=False``
    leaves out the Jacobian factor (``_inverse_mapped_width``)."""
    from concurrent.futures import ThreadPoolExecutor

    get_weights, pullback = _INTERPOLATORS[interpolation]
    n = field_pe_last.shape[-1]
    u_edges = _edges_from_field(field_pe_last.reshape(-1, n))
    mapped_edges = _pe_edges(n)[None, :] + sign * u_edges
    weights = get_weights(mapped_edges)
    inverse_width = (
        None if jacobian_modulation else _inverse_mapped_width(mapped_edges, n)
    )
    if data.ndim == 3:
        return _apply_weights_to_volume(
            data, pe_axis, weights, pullback, data.dtype, inverse_width=inverse_width
        )
    out = np.empty(data.shape, dtype=data.dtype)

    def job(v):
        out[..., v] = _apply_weights_to_volume(
            data[..., v],
            pe_axis,
            weights,
            pullback,
            data.dtype,
            inverse_width=inverse_width,
        )

    n_workers = _num_workers(int(np.prod(data.shape[:3])), num_threads)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(job, range(data.shape[-1])))
    return out


def apply_field(
    data,
    field,
    *,
    pe_axis=0,
    pe_direction="plus",
    interpolation="linear",
    num_threads=None,
    jacobian_modulation=True,
):
    """Correct EPI data with a SuCor displacement field.

    Mass-conserving pullback of the cumulative sum along PE
    :footcite:p:`Chang1992`:
    ``corrected(x) = data(x + s u(x)) |1 + s du/dx|`` with ``s = +1`` for data
    acquired with the PE+ polarity and ``s = -1`` for PE-. The pullback with
    the opposite sign is its (approximate) inverse, so
    ``apply_field(image, field, pe_direction="minus")`` simulates the PE+
    distortion of an undistorted ``image``.

    Parameters
    ----------
    data : ndarray, shape (X, Y, Z) or (X, Y, Z, T)
        EPI data, on the same grid as ``field``.
    field : ndarray, shape (X, Y, Z)
        Displacement along PE, in voxels (as returned by :func:`sucor`).
    pe_axis : int, optional
        Phase-encoding axis of the voxel array.
    pe_direction : {'plus', 'minus'}, optional
        PE polarity of ``data`` relative to the field.
    interpolation : {'linear', 'cubic'}, optional
        Interpolation of the cumulative sum along PE: linear, or a monotone
        cubic that is sharper. Both conserve the sum along each line and give
        non-negative output.
    num_threads : int, optional
        Threads for 4-D data. Default: the usable CPUs (at most 8). Negative
        values count back from the number of CPUs.
    jacobian_modulation : bool, optional
        Keep the Jacobian factor ``|1 + s du/dx|``, which conserves the signal
        sum along each PE line. This is right for spin-echo EPI. In
        gradient-echo data such as BOLD the signal of a voxel also depends on
        the dephasing within it, so the sum is not conserved: with False each
        output voxel is the mean of the signal over the interval it is drawn
        from.

    Returns
    -------
    corrected : ndarray
        Same shape and dtype as ``data``.

    See Also
    --------
    sucor, rescale_field, field_jacobian

    References
    ----------
    .. footbibliography::
    """
    if pe_direction not in ("plus", "minus"):
        raise ValueError(
            f"pe_direction must be 'plus' or 'minus', not {pe_direction!r}"
        )
    _check_interpolation(interpolation)
    data = np.asarray(data)
    if data.shape[:3] != np.shape(field):
        raise ValueError(f"data {data.shape} and field {np.shape(field)} differ")
    pe = pe_axis % 3
    return _apply_field_to_data(
        data,
        _pe_last(field, pe),
        pe,
        +1 if pe_direction == "plus" else -1,
        interpolation=interpolation,
        num_threads=num_threads,
        jacobian_modulation=jacobian_modulation,
    )


def rescale_field(field, scale, *, pe_axis=0):
    """Rescale a SuCor field for data with another EPI readout time.

    The displacement in voxels is proportional to the total readout time of
    the EPI acquisition. A field estimated from one acquisition (e.g. a
    spin-echo fieldmap pair) corrects another one on the same grid (e.g. a
    BOLD series) after multiplication by the ratio of their total readout
    times. The rescaled field is projected onto ``|du/dPE| <= 0.99`` again, so
    that it stays invertible.

    Parameters
    ----------
    field : ndarray, shape (X, Y, Z)
        Displacement along PE, in voxels (as returned by :func:`sucor`).
    scale : float
        Total readout time of the data the field will be applied to, divided
        by that of the pair it was estimated from.
    pe_axis : int, optional
        Phase-encoding axis of the voxel array.

    Returns
    -------
    rescaled : ndarray, shape (X, Y, Z)
        The field for :func:`apply_field`.

    See Also
    --------
    sucor, apply_field
    """
    pe = pe_axis % 3
    rescaled, _ = _project_pe_bound(_pe_last(field, pe) * scale, -1)
    return np.moveaxis(rescaled, -1, pe)


def field_jacobian(field, *, pe_axis=0):
    """Jacobian ``1 + du/dx_PE`` of the PE+ correction.

    Uses the edge discretization of the pullback. Values <= 0 mark folding;
    the PE- Jacobian is ``2 - J``.

    Parameters
    ----------
    field : ndarray, shape (X, Y, Z)
        Displacement along PE, in voxels.
    pe_axis : int, optional
        Phase-encoding axis of the voxel array.

    Returns
    -------
    jacobian : ndarray, shape (X, Y, Z)
        Jacobian of the PE+ correction at each voxel.

    See Also
    --------
    sucor, apply_field
    """
    pe = pe_axis % 3
    return np.moveaxis(_jacobian_pe_last(_pe_last(field, pe)), -1, pe)


# ============================================================================
# Full pipeline
# ============================================================================


def _estimate_field(a_est, b_est, pe, voxel_size, *, tau, refine, device, verbose):
    """Stages 2-4 on a motion-aligned, gain-matched pair (float64, original
    orientation).

    Called by :func:`sucor` and, on block-averaged arms, by Stage 1. Returns
    (field with PE as the last axis, float64; Stage 4's diagnostics or
    None)."""
    a = np.clip(np.moveaxis(a_est, pe, -1), 0.0, None)
    b = np.clip(np.moveaxis(b_est, pe, -1), 0.0, None)
    n = a.shape[-1]

    if verbose:
        logger.info("Stage 2: column-wise optimal transport ...")
    t0 = time.time()
    field0_lines, _, valid = _column_ot(a.reshape(-1, n), b.reshape(-1, n))
    field0 = field0_lines.reshape(a.shape)
    valid_field = np.broadcast_to(
        valid.reshape(a.shape[:-1])[..., None], field0.shape
    ).copy()
    if verbose:
        logger.info(f"  {time.time() - t0:.1f}s")

    # Stage 3: the Charbonnier energy is convex, so a cold start from the
    # transport field needs no pre-smoother. Lines without a transport
    # estimate are filled from their neighbors.
    if verbose:
        logger.info("Stage 3: Charbonnier regularization ...")
    t0 = time.time()
    field = _charbonnier_regularize(
        field0,
        valid_field,
        tau=tau,
        # float64 work: on the CPU where the device has none (MPS)
        device=torch.device("cpu") if device.type == "mps" else device,
        verbose=verbose,
    )
    if verbose:
        logger.info(f"  {time.time() - t0:.1f}s")

    info = None
    if refine:
        if verbose:
            logger.info("Stage 4: fluid refinement ...")
        field_refined, info = _fluid_refine(
            np.moveaxis(a, -1, pe),
            np.moveaxis(b, -1, pe),
            np.moveaxis(field, -1, pe),
            voxel_size,
            pe_axis=pe,
            device=device,
            verbose=verbose,
        )
        field = np.moveaxis(field_refined.astype(np.float64), pe, -1)
    return field, info


@_threaded  # the CPU parts run on any device
def sucor(
    data_plus,
    data_minus,
    voxel_size,
    *,
    pe_axis=0,
    b0_ref=0,
    tau=1.5,
    refine=True,
    align_arms=True,
    harmonize_gain=True,
    field_scale=1.0,
    interpolation="linear",
    device="cpu",
    num_threads=None,
    return_info=False,
    verbose=False,
):
    """Susceptibility distortion correction of an opposite-PE EPI pair.

    EPI images are displaced along the phase-encoding (PE) axis by the
    susceptibility-induced field, in opposite directions for opposite PE
    polarities :footcite:p:`Chang1992`, :footcite:p:`Andersson2003`. The
    displacement field is estimated from one PE+/PE- volume pair (the b0
    pair in diffusion MRI, or a spin-echo fieldmap pair in fMRI), then
    applied to every volume of the data with a mass-conserving pullback.

    The field is kept invertible for both acquisitions,
    ``|du/dPE| <= 0.99``: it is projected onto that bound at the end of the
    estimation, and again after it is resampled into the PE- acquisition's
    frame.

    Parameters
    ----------
    data_plus, data_minus : ndarray, shape (X, Y, Z) or (X, Y, Z, T)
        Data acquired with opposite PE polarity, on the same grid. The two
        may have different numbers of volumes, for example a diffusion series
        and a single b0 image; a 3-D input is used as it is.
    voxel_size : sequence of 3 floats
        Voxel sizes in mm.
    pe_axis : int, optional
        Phase-encoding axis of the voxel array.
    b0_ref : int, optional
        Volume of 4-D inputs the field is estimated from. It should have the
        same contrast in both series (a b0 in diffusion MRI).
    tau : float, optional
        Edge knee of the Charbonnier regularization of the field, in units of
        the field noise across PE. Lower gives a sharper, noisier field.
    refine : bool, optional
        Refine the regularized field on the image intensities (Stage 4).
    align_arms : bool, optional
        Estimate and remove rigid motion between the two acquisitions
        (Stage 0).
    harmonize_gain : bool, optional
        Estimate and remove the smooth intensity ratio of the two
        acquisitions before the field estimation (Stage 1). The field is
        applied to the original data.
    field_scale : float, optional
        Factor the estimated field is multiplied by before the data are
        corrected. The displacement in voxels is proportional to the total
        readout time of the EPI acquisition, so this is the readout time of
        the data to correct divided by that of the volumes the field is
        estimated from, when the two differ. The rescaled field is projected
        onto the invertibility bound again, and it is the field returned.
    interpolation : {'linear', 'cubic'}, optional
        Interpolation of the cumulative sum along PE in the correction:
        linear, or a monotone cubic that is sharper. Both conserve the sum
        along each line and give non-negative output.
    device : {'cpu', 'cuda', 'mps', 'auto'}, optional
        Torch device. Stages 0 and 4 run on the device; Stage 3 needs float64
        and stays on the CPU with MPS; Stages 2 and 5 run on the CPU. On the
        CPU the field does not depend on the thread count; on a GPU it agrees
        with the CPU's to rounding, amplified by the iteration.
    num_threads : int, optional
        CPU threads. Default: all usable CPUs. Negative values count back
        from the number of CPUs.
    return_info : bool, optional
        Also return a dict of diagnostics.
    verbose : bool, optional
        Log the progress of each stage.

    Returns
    -------
    corrected_plus, corrected_minus : ndarray
        Corrected data, same shape and dtype as the input. Each is in the
        frame of its own acquisition: with motion, ``corrected_minus`` is the
        PE- data corrected with the field resampled into that frame, not
        moved onto the PE+ grid (:func:`minus_to_plus` does that).
    field : ndarray, shape (X, Y, Z)
        Displacement along PE in voxels, PE+ frame.
    info : dict
        Only if ``return_info``. ``arm_alignment`` (Stage 0; its ``affine``
        is None when the motion was below tolerance and not removed),
        ``arm_gain`` (Stage 1), ``stage4`` (per-level ``iters`` and ``ssd``;
        ``fold_lines``, the PE lines changed by the projection that ends
        Stage 4), ``fold_lines`` (the same without Stage 4) and, when Stage 0
        removed motion, ``minus_affine``, ``field_minus``,
        ``fold_minus_pct_raw`` and ``fold_minus_lines``.

    See Also
    --------
    apply_field, rescale_field, field_jacobian, minus_to_plus

    Notes
    -----
    Requires PyTorch. To correct data other than the pair itself, such as a
    BOLD series acquired with one PE polarity, apply the returned field with
    :func:`apply_field`, after :func:`rescale_field` if the total readout
    times differ.

    SuCor runs its CPU threads in its own pool and keeps PyTorch's threading
    off during a call, so it is safe next to DIPY's OpenMP functions. Your own
    code in the same process is not covered. On macOS, PyTorch and DIPY each
    load their own copy of the OpenMP runtime, and only the copy loaded first
    can run more than one thread:

    - if DIPY is imported first (``import dipy.align.sucor`` does this),
      multi-threaded PyTorch code crashes: call ``torch.set_num_threads(1)``
      before it, or import ``torch`` before DIPY;
    - if ``torch`` is imported first, DIPY's OpenMP functions (those with a
      ``num_threads`` argument, such as ``nlmeans``) hang with more than one
      thread: pass ``num_threads=1`` to them.

    This does not apply where both use one shared runtime. On Linux,
    multi-threaded PyTorch code ran next to DIPY without this problem.

    References
    ----------
    .. footbibliography::
    """
    _check_interpolation(interpolation)
    if not field_scale > 0:
        raise ValueError(f"field_scale must be positive, not {field_scale!r}")
    device = _resolve_device(device)
    t_total = time.time()
    voxel_size = [float(v) for v in voxel_size]

    a_full = np.asarray(data_plus)
    b_full = np.asarray(data_minus)
    if a_full.ndim not in (3, 4) or b_full.ndim not in (3, 4):
        raise ValueError("data must be 3-D or 4-D")
    if a_full.shape[:3] != b_full.shape[:3]:
        raise ValueError(
            f"data_plus {a_full.shape[:3]} and data_minus {b_full.shape[:3]} "
            "are on different grids"
        )
    # The two inputs may have different numbers of volumes, e.g. a diffusion
    # series and a single b0 image with the opposite phase encoding.
    a_raw = (a_full[..., b0_ref] if a_full.ndim == 4 else a_full).astype(np.float64)
    b_raw = (b_full[..., b0_ref] if b_full.ndim == 4 else b_full).astype(np.float64)
    pe = pe_axis % 3
    info = {}

    # Stage 0: remove PE-even inter-arm motion. ``b_est`` is the PE- arm on
    # the PE+ grid; it only feeds the field estimation.
    A_align = None
    a_est, b_est = a_raw, b_raw
    if align_arms:
        if verbose:
            logger.info("Stage 0: inter-arm alignment ...")
        t0 = time.time()
        A_align, info["arm_alignment"] = _estimate_arm_alignment(
            a_raw, b_raw, voxel_size, pe_axis=pe, device=device, verbose=verbose
        )
        if A_align is not None:
            b_est = _apply_world_affine(b_raw, A_align, a_raw.shape, voxel_size).astype(
                np.float64
            )
        if verbose:
            diag = info["arm_alignment"]
            what = "removed" if A_align is not None else "found, below tolerance"
            logger.info(
                f"  {diag['total_trans_mm']:.2f} mm / "
                f"{diag['total_rot_deg']:.2f} deg {what} "
                f"({time.time() - t0:.1f}s)"
            )

    # Stage 1: remove the smooth inter-arm gain, the other PE-even nuisance.
    if harmonize_gain:
        if verbose:
            logger.info("Stage 1: inter-arm gain ...")
        t0 = time.time()
        log_gain, info["arm_gain"] = _estimate_arm_gain(
            a_est, b_est, voxel_size, pe_axis=pe, tau=tau, device=device
        )
        if verbose:
            logger.info(
                f"  rms log-gain {info['arm_gain']['rms_log_gain']:.3f} "
                f"({time.time() - t0:.1f}s)"
            )
        a_est = a_est * np.exp(-0.5 * log_gain)
        b_est = b_est * np.exp(0.5 * log_gain)

    # Stages 2-4: the field, PE last.
    field, s4 = _estimate_field(
        a_est,
        b_est,
        pe,
        voxel_size,
        tau=tau,
        refine=refine,
        device=device,
        verbose=verbose,
    )
    if refine:
        info["stage4"] = {
            "iters": [lv["nit"] for lv in s4["levels"]],
            "ssd": [lv["ssd"] for lv in s4["levels"]],
            "fold_lines": s4["fold_lines"],
            "s": s4["total_time"],
        }
    # Rescale the field for another readout time before it is applied: the
    # displacement in voxels is proportional to the total readout time. Stage 4
    # ends with the fold projection; a rescaled field, or Stage 3's when Stage 4
    # is skipped, is projected here.
    if field_scale != 1.0:
        field = field * field_scale
    if field_scale != 1.0 or not refine:
        field, info["fold_lines"] = _project_pe_bound(field, -1)

    # The PE- arm is corrected in its own frame: the field is resampled there
    # and pulled back along that arm's own PE columns, so the returned image
    # has one interpolation of the raw data and its displacement runs along
    # the PE axis it was acquired with.
    field_minus = field
    if A_align is not None:
        fm = _field_in_moving_frame(np.moveaxis(field, -1, pe), A_align, voxel_size)
        if return_info:
            jm = _jacobian_pe_last(np.moveaxis(fm, pe, -1))
            info["fold_minus_pct_raw"] = 100.0 * float(((jm <= 0) | (jm >= 2)).mean())
        # resampling in the rotated frame can refold
        fm, info["fold_minus_lines"] = _project_pe_bound(fm, pe)
        fm = np.ascontiguousarray(fm)
        field_minus = np.moveaxis(fm, pe, -1)
        info["field_minus"] = fm
        info["minus_affine"] = A_align.tolist()

    # Stage 5: apply the field to all volumes.
    if verbose:
        logger.info("Stage 5: CDF pullback ...")
    t0 = time.time()
    apply_kw = {"interpolation": interpolation, "num_threads": num_threads}
    corrected_plus = _apply_field_to_data(a_full, field, pe, +1, **apply_kw)
    corrected_minus = _apply_field_to_data(b_full, field_minus, pe, -1, **apply_kw)
    if verbose:
        jac = _jacobian_pe_last(field)
        n_fold = int((jac <= 0).sum())
        logger.info(f"  {time.time() - t0:.1f}s")
        logger.info(
            f"  Jacobian: min={jac.min():.2f}, max={jac.max():.2f}, "
            f"folded={100.0 * n_fold / jac.size:.3f}% ({n_fold} voxels)"
        )
        logger.info(f"Total: {time.time() - t_total:.1f}s")

    out = (corrected_plus, corrected_minus, np.moveaxis(field, -1, pe))
    return (*out, info) if return_info else out
