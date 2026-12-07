"""Eddy-current and motion correction of a diffusion series, without a
reference scan.

Every volume is compared with a prediction of that same volume, made from all
the other volumes by a Gaussian process over the gradient directions and
b-values. The prediction has the contrast of the volume it predicts, so a
high-b volume is never registered to a b0. For each volume the code estimates
a rigid motion and a displacement field along the phase-encoding (PE) axis for
the eddy currents (linear in space by default, or quadratic), and corrects the
volume for the susceptibility field, the motion and the eddy field in one
resampling. Prediction and estimation are repeated a few times.

The rigid motion is found by least squares, together with a displacement along
PE that is linear in position. Without that displacement the fit would take
part of the eddy distortion for a rotation of the head.

The Gaussian process has no settings to choose: its parameters are fitted to
each dataset by maximising the marginal likelihood.

The susceptibility field comes from :func:`dipy.align.sucor.sucor`.
:func:`eddy_correct_pair` corrects the two series of an opposite-PE
acquisition, and :func:`eddy_correct_series` one series given its field.
"""

from concurrent.futures import ProcessPoolExecutor
import contextlib
import ctypes
import ctypes.util
import mmap
import multiprocessing as mp
from multiprocessing import resource_tracker, shared_memory
import os
import sys
import time

import numpy as np
from scipy.linalg import polar
from scipy.ndimage import gaussian_filter, zoom
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from tqdm import tqdm

import dipy.align.sucor as _S
from dipy.align.sucor_kernels import (
    gradient_normal_equations,
    joint_resample,
    pullback_field,
    rigid_eddy_normal_equations,
)
from dipy.utils.logging import logger
from dipy.utils.optpkg import optional_package

threadpoolctl, have_threadpoolctl, _ = optional_package("threadpoolctl")

__all__ = [
    "eddy_correct_pair",
    "eddy_correct_series",
    "estimate_volume_eddy_field",
    "mean_b0_pair",
]


# ============================================================================
# Gaussian-process q-space predictor
# ============================================================================


def _angular_gram(bvecs):
    """Angle between every pair of gradient directions, ignoring their sign (g and -g
    count as the same direction).

    Returns theta[i, j] = arccos(|<g_i, g_j>|) in radians. Volumes without a direction
    (b0) have no meaningful angle; the caller relates them to other volumes by b-value
    alone."""
    g = np.asarray(bvecs, dtype=np.float64)
    if g.shape[0] == 3:
        g = g.T  # -> (N, 3)
    norm = np.linalg.norm(g, axis=1, keepdims=True)
    unit = g / np.where(norm > 1e-8, norm, 1.0)
    dots = np.clip(np.abs(unit @ unit.T), 0.0, 1.0)
    theta = np.arccos(dots)
    return theta, (norm[:, 0] > 1e-8)  # theta, is_directional


def _qspace_kernel(theta, bvals, is_dir, l_ang, l_b, mix):
    """How strongly the signals of two volumes are related (the covariance, for unit
    signal variance).

        k(i,j) = [(1-mix) + mix * exp(-theta^2 / (2 l_ang^2))]
                 * exp(-(b_i-b_j)^2 / (2 l_b^2))

    ``mix`` sets the weight of the angular term, which applies only when both volumes
    have a direction; pairs that involve a b0 are related by b-value alone. `theta`
    already ignores the sign of the directions."""
    b = np.asarray(bvals, dtype=np.float64)
    db = (b[:, None] - b[None, :]) / max(l_b, 1e-6)
    bterm = np.exp(-0.5 * db * db)
    ang = np.exp(-0.5 * (theta / max(l_ang, 1e-6)) ** 2)
    # the angular term applies only when both volumes have a gradient direction
    dd = is_dir[:, None] & is_dir[None, :]
    ater = np.where(dd, (1.0 - mix) + mix * ang, 1.0)
    return ater * bterm


def _fit_gp_hyperparams(S_sub, theta, bvals, is_dir):
    """Fit (l_ang, l_b, mix, noise) by maximising the marginal likelihood.

    The kernel is the same for every voxel, so the likelihood of a sample of voxels
    depends only on K and on the matrix G = S_sub @ S_sub.T / n_vox. The signal variance
    has a closed form. Returns a dict of the fitted values."""
    N = S_sub.shape[0]
    nv = S_sub.shape[1]
    G = (S_sub @ S_sub.T) / nv  # (N, N) empirical covariance

    def nll(logp):
        l_ang, l_b, noise = np.exp(logp[0]), np.exp(logp[1]), np.exp(logp[2])
        mix = 1.0 / (1.0 + np.exp(-logp[3]))  # sigmoid -> (0,1)
        K = _qspace_kernel(theta, bvals, is_dir, l_ang, l_b, mix)
        K = K + noise * np.eye(N)
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e12
        # profile signal variance s2 = tr(K^{-1} G) / N ; NLL up to const:
        #   N/2 logdet K + nv*N/2 log(s2) + const
        Kinv_G = np.linalg.solve(K, G)
        s2 = np.trace(Kinv_G) / N
        if not np.isfinite(s2) or s2 <= 0:
            return 1e12
        logdet = 2.0 * np.log(np.diag(L)).sum()
        return 0.5 * logdet + 0.5 * N * np.log(s2)

    # starting point: angular scale 0.5 rad, b-value scale from the spread of the
    # b-values, small noise
    b_spread = max(np.std(bvals), 1.0)
    x0 = np.array([np.log(0.5), np.log(b_spread), np.log(0.05), 0.0])
    bounds = [
        (np.log(0.1), np.log(2.0)),
        (np.log(b_spread * 0.2), np.log(b_spread * 5)),
        (np.log(1e-3), np.log(1.0)),
        (-4.0, 4.0),
    ]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    p = res.x
    return {
        "l_ang": float(np.exp(p[0])),
        "l_b": float(np.exp(p[1])),
        "noise": float(np.exp(p[2])),
        "mix": float(1.0 / (1.0 + np.exp(-p[3]))),
    }


def _masked_signal(signal, midx):
    """The masked voxels of an (X, Y, Z, N) series in float64, as (N, n_vox). The memory
    layout is that of ``np.asarray(signal, float64)[mask].T`` (the last digits of the
    results below depend on it), but the 4-D float64 copy is never made."""
    N = signal.shape[-1]
    return (
        np.ascontiguousarray(signal)
        .reshape(-1, N)[midx]
        .astype(np.float64, copy=False)
        .T
    )


def _gp_leave_one_out(S, bvals, bvecs, *, max_fit_voxels=4000, rng_seed=0):
    """Predict every DWI volume from all the other volumes (leave-one-out Gaussian
    process).

    ``S`` is the masked signal (N, n_vox); it is overwritten. The kernel parameters are
    fitted on a random sample of at most ``max_fit_voxels`` voxels. Returns
    ``(loo, hyper)``, with ``loo`` of shape (N, n_vox).

    The covariance K is the same for every voxel, so it is factored once and the
    predictions of all volumes come from one solve and one matrix product (Rasmussen &
    Williams, eq. 5.12):

        alpha = Kinv @ (S - mu)
        loo = mu + (S - mu) - alpha / diag(Kinv)
    """
    N = S.shape[0]
    mu = S.mean(axis=0, keepdims=True)  # per-voxel mean over volumes
    Sc = np.subtract(S, mu, out=S)  # centred
    del S

    theta, is_dir = _angular_gram(bvecs)
    nv = Sc.shape[1]
    rng = np.random.default_rng(rng_seed)
    idx = rng.choice(nv, size=min(max_fit_voxels, nv), replace=False)
    hyper = _fit_gp_hyperparams(Sc[:, idx], theta, bvals, is_dir)

    K = _qspace_kernel(theta, bvals, is_dir, hyper["l_ang"], hyper["l_b"], hyper["mix"])
    K = K + hyper["noise"] * np.eye(N)
    Kinv = np.linalg.inv(K)
    diag = np.diag(Kinv)[:, None]  # (N, 1)
    loo = Kinv @ Sc  # alpha, (N, n_vox)
    loo /= diag
    np.subtract(Sc, loo, out=loo)  # LOO residual prediction (centred)
    del Sc
    loo += mu  # add the per-voxel mean back
    return loo, hyper


# ============================================================================
# Per-volume eddy PE-displacement field (aligns one volume to its prediction)
# ============================================================================


def _decompose_affine(aff, pe_axis):
    """Split a 4x4 voxel-space transform into a rigid part (rotation and translation,
    used for the motion and to rotate the b-vectors) and one number for the eddy
    currents (the stretch along PE).

    The 3x3 part is factored as R @ S, with R a rotation and S a symmetric stretch
    (polar decomposition). The rigid part keeps R and the translation; the eddy number
    is S[pe, pe] - 1."""
    A = np.asarray(aff, dtype=np.float64)
    R, S = polar(A[:3, :3])  # lin = R @ S
    if np.linalg.det(R) < 0:  # guard against reflection
        R[:, 0] *= -1.0
        S[0, :] *= -1.0
    rigid = np.eye(4)
    rigid[:3, :3] = R
    rigid[:3, 3] = A[:3, 3]
    eddy_lin = float(S[pe_axis, pe_axis] - 1.0)
    return rigid, eddy_lin


def _accelerate_blas_setter():
    """Apple Accelerate's BLASSetThreading (macOS 15+), or None elsewhere."""
    if sys.platform != "darwin":
        return None
    library = ctypes.util.find_library("Accelerate")
    try:
        fn = ctypes.CDLL(library).BLASSetThreading
    except (OSError, AttributeError, TypeError):
        return None
    fn.argtypes, fn.restype = [ctypes.c_int], ctypes.c_int
    return fn


def worker_process_context():
    """How the per-volume worker processes are started.

    Forked where that is safe (nothing is imported again, and arrays are shared without
    copying), spawned otherwise. On macOS, some matrix products of Apple's Accelerate
    library run through Grand Central Dispatch; once the parent has made one, the same
    call crashes in a forked child. Forked workers are safe only if they can switch
    Accelerate to one thread (``worker_blas_single_thread``), which needs macOS 15."""
    try:
        fork = mp.get_context("fork")
    except ValueError:
        return mp.get_context()
    if sys.platform == "darwin" and _accelerate_blas_setter() is None:
        return mp.get_context("spawn")
    return fork


def worker_blas_single_thread():
    """Limit BLAS to one thread inside a pool worker (each worker has its own volume, so
    more threads would only compete). The environment variables cover OpenBLAS, MKL and
    OpenMP libraries loaded later. Accelerate is switched directly, which also keeps
    forked workers on macOS safe (see ``worker_process_context``). Call it only in
    workers: in the parent it would slow the caller's own BLAS."""
    for _v in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[_v] = "1"
    setter = _accelerate_blas_setter()
    if setter is not None:
        setter(1)  # BLAS_THREADING_SINGLE_THREADED


def _edges_from_centers(field_centers, n):
    """(N, n) centre field -> (N, n+1) edge field (SuCor's convention)."""
    fr = field_centers.reshape(-1, n)
    ue = np.empty((fr.shape[0], n + 1))
    ue[:, 1:-1] = 0.5 * (fr[:, :-1] + fr[:, 1:])
    ue[:, 0] = fr[:, 0]
    ue[:, -1] = fr[:, -1]
    return ue


# Arrays that depend only on the grid (voxel coordinates, polynomial basis). They are
# built once and reused for every volume, one entry per kind: {kind: (key, array)}.
# ``eddy_correct_series`` fills this before it starts its worker processes, which then
# share the arrays, and empties it at the end.
_CACHE = {}


def _cached_array(kind, key, build):
    """The array of ``kind`` for ``key`` from ``_CACHE``; ``build()`` makes it when the
    stored one is for another key."""
    hit = _CACHE.get(kind)
    if hit is None or hit[0] != key:
        hit = _CACHE[kind] = (key, build())
    return hit[1]


def _poly_basis(sh, order):
    """Polynomial basis (Nvox, k) of a PE-last volume shape."""

    def build():
        cn = [((np.arange(s) - s / 2.0) / (s / 2.0)) for s in sh]
        grids = np.meshgrid(*cn, indexing="ij")
        cols = [np.ones(int(np.prod(sh)))] + [g.ravel() for g in grids]
        if order == "quadratic":
            d = len(sh)
            cols += [
                (grids[i] * grids[j]).ravel() for i in range(d) for j in range(i, d)
            ]
        return np.stack(cols, axis=1)  # (Nvox, k)

    return _cached_array("basis", (tuple(sh), order), build)


def _poly_basis_edges(sh, order):
    """The basis at the cell edges of every PE line, as rows ((lines * (n + 1)), k)."""

    def build():
        B = _poly_basis(sh, order)
        n, k = sh[-1], B.shape[1]
        basis_lines = B.reshape(-1, n, k)
        basis_edges = np.empty((basis_lines.shape[0], n + 1, k))
        basis_edges[:, 1:-1] = 0.5 * (basis_lines[:, :-1] + basis_lines[:, 1:])
        basis_edges[:, 0] = basis_lines[:, 0]
        basis_edges[:, -1] = basis_lines[:, -1]
        return basis_edges.reshape(-1, k)

    return _cached_array("basis_edges", (tuple(sh), order), build)


def _pullback(cdf, u_centers, *, rows=None):
    """PE lines resampled through the center field ``u_centers`` (all lines), given
    the lines' CDF (``sucor._cdf_batch``). ``rows``: the lines to resample, default
    all. As ``sucor._pullback_batch``, without a search: the voxel edges are at
    j - 0.5, so the edge to the left of a moved edge is found by rounding."""
    n = u_centers.shape[1]
    out = np.empty((cdf.shape[0] if rows is None else rows.size, n))
    pullback_field(cdf, u_centers, rows, out)
    return out


def _least_squares(A, b):
    """Least-squares solution of A x = b (minimum norm if A is rank deficient)."""
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _register_low_order_field(a, p, n, edges, order, mask_last, *, n_gn=3, cdf=None):
    """Estimate a low-order eddy field along PE by registration: find the few polynomial
    coefficients for which the resampled acquired volume is closest to the prediction. A
    large displacement makes the fit worse, so the field stays bounded, unlike
    transport, which turns differences in contrast and noise into large displacements.

    Solved by Gauss-Newton steps. The eddy field is small, so pullback(acq, e+u) ~=
    warped - du . d(warped)/dPE, and each step is a weighted least-squares solve in
    closed form. This takes about ``n_gn`` resamplings where a general-purpose solver
    needs about 40, and it is the step that decides the speed.

    ``cdf``: ``sucor._cdf_batch`` of the acquired lines, if the caller has it. Only the
    PE lines that hold a masked voxel are resampled during the fit, the basis is cached
    per shape, and the quadratic derivative is formed on the masked voxels only."""
    sh = a.shape  # (*other, n), PE last
    B = _poly_basis(sh, order)  # (Nvox, k)
    k = B.shape[1]
    a_lines = a.reshape(-1, n)
    midx = np.flatnonzero(mask_last.reshape(-1))
    if midx.size < k + 1:  # too little brain signal
        return np.zeros(sh)
    if cdf is None:
        cdf = _S._cdf_batch(a_lines)
    n_lines = a_lines.shape[0]
    line = midx // n  # PE line of every masked voxel
    rows = np.flatnonzero(mask_last.reshape(-1, n).any(axis=1))
    if rows.size < 0.9 * n_lines:
        # fit on the lines that hold a masked voxel: positions of the masked voxels
        # there
        new_row = np.empty(n_lines, dtype=np.intp)
        new_row[rows] = np.arange(rows.size)
        m_sub = midx + (new_row[line] - line) * n
    else:
        rows, m_sub = None, midx
    p_m = p.reshape(-1)[midx]
    edge_row = edges[None, :]

    def pull(u_c):
        """Pullback of the fitted lines through the centre field u_c (all lines)."""
        return _pullback(cdf, u_c, rows=rows)

    coef = np.zeros(k)
    if order == "quadratic":
        # This fit resamples each line by its mapped voxel edges, so its derivative
        # includes the change in voxel width, which the linear fit below leaves out.
        BE = _poly_basis_edges(sh, order)
        e_lo = midx + line  # row of BE: left edge of each masked voxel
        be_lo = BE[e_lo]
        be_hi = BE[e_lo + 1]
        a_flat = a_lines.reshape(-1)
        line_n = line * n
        displacement = updated = None  # those of the accepted coefficients
        for _ in range(n_gn):
            if displacement is None:
                displacement = (B @ coef).reshape(-1, n)
                updated = pull(displacement)
            pos_flat = (edge_row + _edges_from_centers(displacement, n)).reshape(-1)
            rhs_m = p_m - updated.reshape(-1)[m_sub]
            old_error = np.mean(rhs_m**2)
            cols = []
            for e in (e_lo, e_lo + 1):  # acquired sample at the mapped edge
                pos = pos_flat[e]
                s = a_flat[line_n + np.clip(np.floor(pos + 0.5).astype(int), 0, n - 1)]
                s[(pos <= edges[0]) | (pos >= edges[-1])] = 0.0
                cols.append(s)
            J = cols[1][:, None] * be_hi - cols[0][:, None] * be_lo
            dcoef = _least_squares(J, rhs_m)
            if not np.all(np.isfinite(dcoef)):
                break
            for step in (1.0, 0.5, 0.25, 0.125):
                candidate = coef + step * dcoef
                cand_disp = (B @ candidate).reshape(-1, n)
                if np.min(1 + np.diff(cand_disp, axis=1)) <= 0.05:
                    continue
                cand_upd = pull(cand_disp)
                if np.mean((p_m - cand_upd.reshape(-1)[m_sub]) ** 2) < old_error:
                    coef, displacement, updated = candidate, cand_disp, cand_upd
                    break
            else:
                break
        return (
            (B @ coef).reshape(sh) if displacement is None else displacement.reshape(sh)
        )
    Bm = B[midx]
    normal, rhs = np.empty((k, k)), np.empty(k)
    for _ in range(n_gn):
        warped = pull((B @ coef).reshape(-1, n))
        # The linear fit approximates the derivative by the image gradient. Its
        # least-squares step is solved from the normal equations (k by k).
        gradient_normal_equations(warped, m_sub, Bm, p_m, normal, rhs)
        dcoef = _least_squares(normal, rhs)
        if not np.all(np.isfinite(dcoef)):
            break
        coef = coef + dcoef
    return (B @ coef).reshape(sh)


def estimate_volume_eddy_field(acq, pred, pe_axis, *, field_model="linear"):
    """Estimate the eddy field along PE that brings a volume onto its prediction.

    The field is low-order in space and is fitted by registration. Transport
    between the volume and its prediction failed on real data (fields of about
    48 voxels), because the two differ in contrast and noise.

    Parameters
    ----------
    acq : ndarray, shape (X, Y, Z)
        Acquired volume.
    pred : ndarray, shape (X, Y, Z)
        Prediction of that volume, on the same grid.
    pe_axis : int
        Phase-encoding axis of the voxel array.
    field_model : {'linear', 'quadratic'}, optional
        Form of the eddy field in space.

    Returns
    -------
    corrected : ndarray, shape (X, Y, Z)
        ``acq`` resampled through the field, in the dtype of ``acq``.
    field : ndarray
        Displacement along PE in voxels, with the PE axis last.
    """
    if field_model not in ("linear", "quadratic"):
        raise ValueError(
            f'field_model must be "linear" or "quadratic", not {field_model!r}'
        )
    a = np.clip(
        np.ascontiguousarray(np.moveaxis(np.asarray(acq, float), pe_axis, -1)),
        0.0,
        None,
    )
    p = np.clip(
        np.ascontiguousarray(np.moveaxis(np.asarray(pred, float), pe_axis, -1)),
        0.0,
        None,
    )
    n = a.shape[-1]
    edges = np.arange(n + 1, dtype=np.float64) - 0.5
    # One CDF of the acquired lines serves the fit and the final resampling.
    cdf = _S._cdf_batch(a.reshape(-1, n))
    field = _register_low_order_field(
        a, p, n, edges, field_model, p > 0.05 * p.max(), cdf=cdf
    )
    c_lines = _pullback(cdf, field.reshape(-1, n))
    corrected = np.moveaxis(c_lines.reshape(a.shape), -1, pe_axis)
    out_dtype = np.asarray(acq).dtype
    if np.issubdtype(out_dtype, np.integer):
        lim = np.iinfo(out_dtype)
        corrected = np.clip(np.rint(corrected), lim.min, lim.max)
    return corrected.astype(out_dtype, copy=False), field


# ============================================================================
# Outer loop: GP-predict -> per-volume rigid + eddy field -> resample -> iterate
# ============================================================================

_VOL_CTX = {}

# Large arrays of a series, shared with the pool that ``eddy_correct_series``
# keeps for all iterations. With worker processes the arrays are in shared
# memory (``_SharedBlocks``), so no volume is copied between processes. Keys:
# series, corrected (X, Y, Z, N); pred, sc0_d (N, ...), volume first so that a
# worker reads its volume from one block of memory.
_POOL = {}

# The shared-memory blocks a spawned worker has attached to, kept open for as
# long as the worker uses the arrays in ``_POOL``.
_ATTACHED = []


class _SharedBlocks:
    """Shared memory holding arrays that the parent and its worker processes
    read and write.

    Forked workers inherit the arrays, so the memory is anonymous
    (``named=False``): it needs no file in ``/dev/shm``, which in a container
    is often too small for a series. Spawned workers, which is what Windows
    and older macOS use, attach by name to ``multiprocessing.shared_memory``
    blocks (``named=True``, then :func:`_attach_blocks`)."""

    def __init__(self, *, named):
        self._named = named
        self._blocks = {}

    def new(self, key, shape, dtype):
        """A zero-filled array of ``shape`` and ``dtype`` in a new block."""
        dtype = np.dtype(dtype)
        nbytes = max(int(np.prod(shape)) * dtype.itemsize, 1)
        if self._named:
            block = shared_memory.SharedMemory(create=True, size=nbytes)
            buffer = block.buf
        else:
            block = buffer = mmap.mmap(-1, nbytes)  # shared and anonymous
        self._blocks[key] = (block, tuple(shape), dtype.str)
        arr = np.ndarray(shape, dtype=dtype, buffer=buffer)
        arr.fill(0)
        return arr

    def spec(self):
        """What a spawned worker needs to attach: ``{key: (name, shape,
        dtype)}``. Only named blocks have one."""
        return {
            key: (block.name, shape, dtype)
            for key, (block, shape, dtype) in self._blocks.items()
        }

    def __bool__(self):
        return bool(self._blocks)

    def release(self):
        """Free the blocks. Arrays that still point into one keep it mapped
        until they are gone, but a named block loses its name now."""
        for block, _, _ in self._blocks.values():
            with contextlib.suppress(BufferError):
                block.close()
            if self._named:
                with contextlib.suppress(FileNotFoundError):
                    block.unlink()
        self._blocks = {}


def _attach_blocks(spec):
    """The arrays of ``spec`` (``_SharedBlocks.spec``), in a spawned worker."""
    arrays = {}
    for key, (name, shape, dtype) in spec.items():
        try:
            # the parent owns the block: do not track it here (Python 3.13)
            block = shared_memory.SharedMemory(name=name, track=False)
        except TypeError:
            block = shared_memory.SharedMemory(name=name)
            with contextlib.suppress(Exception):
                resource_tracker.unregister(block._name, "shared_memory")
        _ATTACHED.append(block)
        arrays[key] = np.ndarray(shape, dtype=np.dtype(dtype), buffer=block.buf)
    return arrays


def _set_context(ctx):
    """Store the read-only context of a series for ``_correct_volume``."""
    _VOL_CTX.pop("_fields", None)
    _VOL_CTX.update(ctx)


def _volume_worker_init(ctx, spec):
    """Set up a pool worker: one BLAS thread (the workers already use every core, one
    volume each), then the context. ``spec``: the shared arrays a spawned worker
    attaches to; None in a forked worker, which has inherited them in ``_POOL``."""
    worker_blas_single_thread()
    if have_threadpoolctl:
        _VOL_CTX["_tpl"] = threadpoolctl.threadpool_limits(limits=1)
    _set_context(ctx)
    if spec is not None:
        _POOL.clear()
        _POOL.update(sc0_d=None)
        _POOL.update(_attach_blocks(spec))


def _context_fields(c):
    """(susceptibility field, its PE gradient) of a worker context, both C-contiguous
    float64; computed once per context (the gradient is a central difference along
    PE)."""
    f = c.get("_fields")
    if f is None:
        susc = np.ascontiguousarray(c["susc_field"], dtype=np.float64)
        f = c["_fields"] = (
            susc,
            np.ascontiguousarray(np.gradient(susc, axis=c["pe_axis"])),
        )
    return f


def _joint_resample(raw_vol, susc, susc_grad, A, pe_axis):
    """Correct a raw volume for motion and susceptibility in one trilinear
    interpolation.

    Each voxel x of the output grid is moved by the motion ``A`` (voxel space) to x1,
    then along PE by the susceptibility field at x1. The raw volume is sampled there and
    multiplied by |1 + d(field)/d(pe)| at x1; samples outside the volume take its edge
    values. ``A`` None means no motion; the field and its gradient are then used as
    stored, without interpolating them. ``susc`` and ``susc_grad`` (the field's PE
    gradient, the same for every volume): C-contiguous float64."""
    raw_vol = np.ascontiguousarray(raw_vol, dtype=np.float64)
    out = np.empty(raw_vol.shape)
    if A is not None:
        A = np.ascontiguousarray(A, dtype=np.float64)
    joint_resample(raw_vol, susc, susc_grad, A, pe_axis, out)
    return out


_RIGID_DS = 2  # rigid motion is estimated on volumes downsampled by this factor


def _downsample(vol):
    """``vol`` on a grid ``_RIGID_DS`` times coarser (linear interpolation)."""
    return zoom(vol, 1.0 / _RIGID_DS, order=1)


# (Gaussian sigma in voxels, subsampling) of each level of the rigid registration
_RIGID_LEVELS = ((1.5, 2), (0.0, 1))


def _rigid_about(rotvec, shift, center):
    """World affine of a rotation about ``center`` followed by a translation."""
    A = np.eye(4)
    A[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    A[:3, 3] = center - A[:3, :3] @ center + shift
    return A


def _register_rigid(moving, static, affine, pe_axis, *, max_iter=20, tol=1e-3):
    """Rigid motion that brings ``moving`` onto ``static``, by Gauss-Newton on the sum
    of squared differences. A displacement along PE that is linear in position and
    an intensity scale are fitted with it and discarded
    (``rigid_eddy_normal_equations``). Without the scale, a volume that is brighter
    or darker than its prediction, such as the only b0 of a series, is misplaced.

    Both volumes are on the grid of ``affine``. Returns the world affine A with
    ``moving(A x) ~ static(x)``, the convention of
    :func:`dipy.align.affine_registration`. The fit uses the voxels where ``static``
    is above 5% of its maximum, and stops when a step moves no point of a 60 mm
    sphere by more than about ``tol`` mm.
    """
    moving = np.ascontiguousarray(moving, dtype=np.float64)
    static = np.ascontiguousarray(static, dtype=np.float64)
    affine = np.ascontiguousarray(affine, dtype=np.float64)
    inverse = np.ascontiguousarray(np.linalg.inv(affine))
    center = affine[:3, :3] @ ((np.array(static.shape) - 1) / 2.0) + affine[:3, 3]
    pe = affine[:3, pe_axis] / np.linalg.norm(affine[:3, pe_axis])
    A = np.eye(4)
    shear = np.zeros(3)
    normal = np.empty((9, 9))
    rhs = np.empty(9)
    for sigma, step in _RIGID_LEVELS:
        mov = gaussian_filter(moving, sigma) if sigma > 0 else moving
        sta = gaussian_filter(static, sigma) if sigma > 0 else static
        threshold = 0.05 * sta[::step, ::step, ::step].max()
        grad = np.ascontiguousarray(np.gradient(mov))
        for _ in range(max_iter):
            rigid_eddy_normal_equations(
                mov, grad, sta, step, threshold, affine, inverse, A, shear, pe,
                center, normal, rhs,
            )  # fmt: skip
            normal[np.diag_indices(9)] *= 1.0 + 1e-6
            d = np.linalg.solve(normal, rhs)
            A = _rigid_about(d[:3], d[3:6], center) @ A
            shear += d[6:]
            moved = np.linalg.norm(d[:3]) + np.linalg.norm(d[6:])
            if moved * 60.0 + np.linalg.norm(d[3:6]) < tol:
                break
    return A


def _correct_volume_susceptibility_only(v):
    """Correct raw volume v for susceptibility only (no motion, no eddy field). The
    result does not change between iterations, so it is computed once: it is the first
    ``corrected`` volume, and its downsampled copy is the image that the rigid
    registration moves in every iteration. Reads and writes _POOL."""
    sh = _POOL
    susc, grad = _context_fields(_VOL_CTX)
    raw_v = sh["series"][..., v].astype(np.float64)
    s0 = _joint_resample(raw_v, susc, grad, None, _VOL_CTX["pe_axis"])
    sh["corrected"][..., v] = s0  # cast to float32 on assignment
    if sh["sc0_d"] is not None:
        sh["sc0_d"][v] = _downsample(s0)
    return v


def _correct_volume(c, raw_v, pred_v, sc0_d):
    """Rigid motion + eddy PE field of one volume against its GP prediction.
    ``sc0_d``: the downsampled susceptibility-only volume, or None to compute it.
    Returns (corrected volume (float64), rotation, mean |eddy field|)."""
    pe, affine = c["pe_axis"], c["affine"]
    susc, grad = _context_fields(c)
    raw_v = raw_v.astype(np.float64)
    if c["do_rigid"]:
        if sc0_d is None:
            sc0_d = _downsample(_joint_resample(raw_v, susc, grad, None, pe))
        # The head motion is one rigid transform in world space, so it is estimated on
        # volumes downsampled by ``_RIGID_DS`` (about 8 times fewer voxels) and applied
        # at full resolution.
        aff_d = affine.copy()
        aff_d[:3, :3] = affine[:3, :3] * _RIGID_DS  # coarser voxels
        try:
            A_world = _register_rigid(sc0_d, _downsample(pred_v), aff_d, pe)
            A_vox = np.linalg.inv(affine) @ A_world @ affine  # world->full-res voxel
        except np.linalg.LinAlgError:  # nothing to fit, such as an empty prediction
            A_vox = np.eye(4)
        rigid, _ = _decompose_affine(A_vox, pe)
        R = rigid[:3, :3].copy()
    else:
        A_vox = None  # identity
        R = np.eye(3)
    sc = _joint_resample(raw_v, susc, grad, A_vox, pe)  # rigid+susceptibility
    corrected_v, eddy_field = estimate_volume_eddy_field(
        sc, pred_v, pe, field_model=c["field_model"]
    )
    return corrected_v, R, float(np.abs(eddy_field).mean())


def _correct_volume_in_worker(v):
    """Correct volume ``v`` for ``eddy_correct_series`` (``_correct_volume``).
    The arrays come from ``_POOL`` and the corrected volume is written there."""
    sh = _POOL
    sc0_d = None if sh["sc0_d"] is None else sh["sc0_d"][v]
    corrected_v, R, mean_u = _correct_volume(
        _VOL_CTX, sh["series"][..., v], sh["pred"][v], sc0_d
    )
    sh["corrected"][..., v] = corrected_v  # cast to float32 on assignment
    return v, R, mean_u


def eddy_correct_series(
    series,
    bvals,
    bvecs,
    susc_field,
    pe_axis,
    *,
    affine=None,
    n_iter=2,
    num_processes=None,
    do_rigid=True,
    mask=None,
    b0_threshold=50.0,
    field_model="linear",
    verbose=False,
):
    """Eddy-current and motion correction of one diffusion series.

    Every volume is predicted from the others, corrected against its
    prediction, and the two steps are repeated ``n_iter`` times. Each volume
    is corrected for the susceptibility field, its rigid motion and its eddy
    field in one resampling.

    Parameters
    ----------
    series : ndarray, shape (X, Y, Z, N)
        Raw diffusion series of one PE polarity.
    bvals : array-like, shape (N,)
        b-values.
    bvecs : array-like, shape (3, N) or (N, 3)
        Gradient directions.
    susc_field : ndarray, shape (X, Y, Z)
        Displacement along PE in voxels that corrects the series, as returned
        by :func:`dipy.align.sucor.sucor` for the PE+ series (its negative
        for the PE- series). Zeros correct eddy currents and motion only.
    pe_axis : int
        Phase-encoding axis of the voxel array.
    affine : array, shape (4, 4), optional
        Voxel-to-world affine of the series, used by the rigid registration.
        Default: the identity.
    n_iter : int, optional
        Number of prediction and correction rounds.
    num_processes : int, optional
        Worker processes, one volume each. Default: the usable CPUs.
    do_rigid : bool, optional
        Estimate the rigid motion of every volume. Without it only the eddy
        field is estimated.
    mask : ndarray of bool, shape (X, Y, Z), optional
        Voxels used for the prediction. Default: a threshold of the mean b0.
    b0_threshold : float, optional
        Volumes with a b-value below this are the b0 volumes of the default
        mask.
    field_model : {'linear', 'quadratic'}, optional
        Form of the eddy field in space.
    verbose : bool, optional
        Show a progress bar that counts the volumes of every round, and log a
        summary of each round.

    Returns
    -------
    corrected : ndarray, shape (X, Y, Z, N), float32
        Corrected series.
    bvecs_rot : ndarray, shape (3, N)
        Gradient directions rotated by the motion of their volume.
    info : dict
        ``iter_updates`` (mean absolute eddy displacement of every round),
        ``hyper`` (fitted Gaussian-process parameters), ``timing``,
        ``n_workers`` and ``field_model``.

    See Also
    --------
    eddy_correct_pair, dipy.align.sucor.sucor
    """
    n_workers, b0_thresh = num_processes, b0_threshold
    series = np.asarray(series)  # volumes go to float64 one at a time
    X, Y, Z, N = series.shape
    bvecs = np.asarray(bvecs, dtype=np.float64)
    if bvecs.shape[0] != 3:
        bvecs = bvecs.T
    if affine is None:
        affine = np.eye(4)
    if field_model not in ("linear", "quadratic"):
        raise ValueError(
            f'field_model must be "linear" or "quadratic", not {field_model!r}'
        )
    susc = np.ascontiguousarray(susc_field, dtype=np.float64)

    n_workers = _S._resolve_num_threads(n_workers)
    n_workers = max(1, min(int(n_workers), N))
    mpctx = worker_process_context()  # fork unless unsafe (old macOS)
    use_fork = n_workers > 1 and mpctx.get_start_method() == "fork"
    ctx = {
        "pe_axis": pe_axis,
        "susc_field": susc,
        "affine": affine,
        "do_rigid": do_rigid,
        "field_model": field_model,
    }
    _context_fields(ctx)  # the field's PE gradient, once
    info = {"iter_updates": [], "n_workers": n_workers, "field_model": field_model}

    # Built once here so that forked workers share it: the polynomial basis.
    sh_last = tuple(np.moveaxis(np.empty((X, Y, Z), dtype=bool), pe_axis, -1).shape)
    _poly_basis(sh_last, field_model)
    if field_model == "quadratic":
        _poly_basis_edges(sh_last, field_model)

    d_shape = tuple(
        int(round(s * (1.0 / _RIGID_DS))) for s in (X, Y, Z)
    )  # scipy zoom's
    blocks = _SharedBlocks(named=not use_fork)
    sc0_d = None
    spec = None
    timing = info["timing"] = {"init": 0.0, "gp": [], "volumes": []}
    ex = None
    try:
        if n_workers > 1:
            corrected = blocks.new("corrected", series.shape, np.float32)
            pred = blocks.new("pred", (N, X, Y, Z), np.float64)
            if do_rigid:
                sc0_d = blocks.new("sc0_d", (N,) + d_shape, np.float64)
            if not use_fork:
                # spawned workers do not inherit the raw series: share a copy
                blocks.new("series", series.shape, series.dtype)[...] = series
                spec = blocks.spec()
        else:
            corrected = np.empty(series.shape, dtype=np.float32)
            pred = np.zeros((N, X, Y, Z), dtype=np.float64)
            if do_rigid:
                sc0_d = np.empty((N,) + d_shape, dtype=np.float64)
        _POOL.clear()
        _POOL.update(series=series, corrected=corrected, pred=pred, sc0_d=sc0_d)
        t0 = time.time()
        if n_workers > 1:
            ex = ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=mpctx,
                initializer=_volume_worker_init,
                initargs=(ctx, spec),
            )

        # First pass: correct every volume for susceptibility only (no motion, no eddy
        # field). Its downsampled copy is the image that the rigid registration moves in
        # every iteration.
        def progress(volumes, description):
            """``volumes`` behind a bar that counts them, shown if ``verbose``."""
            return tqdm(volumes, total=N, desc=description, disable=not verbose)

        if ex is not None:
            first_pass = ex.map(
                _correct_volume_susceptibility_only, range(N), chunksize=1
            )
            list(progress(first_pass, "Susceptibility"))
        else:
            _set_context(ctx)
            for v in progress(range(N), "Susceptibility"):
                _correct_volume_susceptibility_only(v)
        if mask is None:
            b0 = corrected[..., np.asarray(bvals) < b0_thresh]
            ref = b0.mean(-1) if b0.size else corrected.mean(-1)
            mask = ref > 0.08 * ref.max()
        midx = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
        timing["init"] = time.time() - t0

        bvecs_rot = bvecs.copy()
        for it in range(n_iter):
            t0 = time.time()
            loo, hyper = _gp_leave_one_out(
                _masked_signal(corrected, midx), bvals, bvecs
            )
            for v in range(N):  # zero outside the mask from the start
                pred[v].reshape(-1)[midx] = loo[v]
            del loo
            t_gp = time.time() - t0
            t1 = time.time()
            round_name = f"Eddy and motion {it + 1}/{n_iter}"
            if ex is not None:
                results = ex.map(_correct_volume_in_worker, range(N), chunksize=1)
                res = list(progress(results, round_name))
            else:
                # one BLAS thread per volume, as in the workers; the caller's setting is
                # restored
                volumes = progress(range(N), round_name)
                res = _S._blas_single_thread(
                    lambda volumes=volumes: [
                        _correct_volume_in_worker(v) for v in volumes
                    ]
                )()
            upd = 0.0
            for v, R, mean_u in res:
                if np.linalg.norm(bvecs[:, v]) > 1e-6:
                    bvecs_rot[:, v] = R @ bvecs[:, v]
                upd += mean_u
            upd /= N
            info["iter_updates"].append(upd)
            timing["gp"].append(t_gp)
            timing["volumes"].append(time.time() - t1)
            if verbose:
                logger.info(
                    f"  eddy iter {it + 1}/{n_iter}: GP {t_gp:.1f}s, "
                    f"volumes {time.time() - t1:.1f}s ({n_workers}w), "
                    f"mean|eddy|={upd:.3f}"
                )
        if blocks:
            corrected = corrected.copy()  # out of the shared memory
    finally:
        if ex is not None:
            ex.shutdown()
        _POOL.clear()
        _CACHE.clear()
        pred = sc0_d = None  # let go of the shared memory before freeing it
        blocks.release()
    info["hyper"] = hyper
    return corrected, bvecs_rot, info


def mean_b0_pair(data_plus, data_minus, bvals_plus, bvals_minus):
    """Mean b0 volume of each series of an opposite-PE pair.

    A volume counts as a b0 when its b-value is within 100 of the smallest
    b-value of either series.

    Parameters
    ----------
    data_plus, data_minus : ndarray, shape (X, Y, Z, N)
        The two diffusion series.
    bvals_plus, bvals_minus : array-like
        Their b-values.

    Returns
    -------
    b0_plus, b0_minus : ndarray, shape (X, Y, Z), float64
        Mean b0 of each series, for :func:`dipy.align.sucor.sucor`.
    """
    plus_full, minus_full = data_plus, data_minus
    bvals_plus, bvals_minus = np.asarray(bvals_plus), np.asarray(bvals_minus)
    thr = float(min(bvals_plus.min(), bvals_minus.min())) + 100.0
    return (
        np.asarray(plus_full)[..., bvals_plus < thr].mean(-1).astype(np.float64),
        np.asarray(minus_full)[..., bvals_minus < thr].mean(-1).astype(np.float64),
    )


def eddy_correct_pair(
    data_plus,
    data_minus,
    bvals_plus,
    bvecs_plus,
    bvals_minus,
    bvecs_minus,
    field,
    pe_axis,
    voxel_size,
    *,
    affine=None,
    minus_affine=None,
    n_iter=2,
    num_processes=None,
    verbose=False,
):
    """Eddy-current, motion and susceptibility correction of an opposite-PE pair.

    Runs :func:`eddy_correct_series` on each series. The PE- series is first
    moved onto the PE+ grid by ``minus_affine``, so both corrected series are
    on the PE+ grid.

    Parameters
    ----------
    data_plus, data_minus : ndarray, shape (X, Y, Z, N)
        The two raw diffusion series, on the same grid. They may have
        different numbers of volumes.
    bvals_plus, bvals_minus : array-like
        Their b-values.
    bvecs_plus, bvecs_minus : array-like, shape (3, N) or (N, 3)
        Their gradient directions.
    field : ndarray, shape (X, Y, Z)
        Susceptibility field on the PE+ grid, from
        :func:`dipy.align.sucor.sucor`. The PE- series gets its negative.
    pe_axis : int
        Phase-encoding axis of the voxel array.
    voxel_size : sequence of 3 floats
        Voxel sizes in mm.
    affine : array, shape (4, 4), optional
        Voxel-to-world affine of the PE+ series. Default: the identity.
    minus_affine : array, shape (4, 4), optional
        Rigid motion between the two acquisitions: ``info["minus_affine"]``
        of the :func:`dipy.align.sucor.sucor` call. None if there is none.
    n_iter : int, optional
        Number of prediction and correction rounds.
    num_processes : int, optional
        Worker processes, one volume each. Default: the usable CPUs.
    verbose : bool, optional
        Show a progress bar that counts the volumes of every round, and log a
        summary of each round.

    Returns
    -------
    corrected_plus, corrected_minus : ndarray, float32
        The two corrected series, both on the PE+ grid.
    bvecs_plus_rot, bvecs_minus_rot : ndarray, shape (3, N)
        Their gradient directions, rotated by the motion of each volume.

    See Also
    --------
    eddy_correct_series, mean_b0_pair, dipy.align.sucor.sucor
    """
    plus_full, minus_full = np.asarray(data_plus), np.asarray(data_minus)
    minus_series = minus_full
    if minus_affine is not None:
        A = np.asarray(minus_affine, dtype=np.float64)
        minus_series = np.empty(
            plus_full.shape[:3] + minus_full.shape[3:], dtype=np.float32
        )

        def move(k):
            minus_series[..., k] = _S._apply_world_affine(
                minus_full[..., k], A, plus_full.shape[:3], voxel_size
            )

        # one volume per thread: the resampling releases the GIL
        with _S._threads(num_processes):
            list(_S._pool()[0].map(move, range(minus_full.shape[-1])))
    kw = {
        "affine": affine,
        "n_iter": n_iter,
        "num_processes": num_processes,
        "do_rigid": True,
        "verbose": verbose,
    }
    if verbose:
        logger.info(f"PE+ series, {plus_full.shape[-1]} volumes")
    plus_ec, rot_plus, _ = eddy_correct_series(
        plus_full, bvals_plus, bvecs_plus, field, pe_axis, **kw
    )
    if verbose:
        logger.info(f"PE- series, {minus_series.shape[-1]} volumes")
    minus_ec, rot_minus, _ = eddy_correct_series(
        minus_series, bvals_minus, bvecs_minus, -np.asarray(field), pe_axis, **kw
    )
    return plus_ec, minus_ec, rot_plus, rot_minus
