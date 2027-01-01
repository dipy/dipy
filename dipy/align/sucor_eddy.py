"""Eddy-current and motion correction of a diffusion series, without a
reference scan.

Every volume is compared with a prediction of that same volume, made from all
the other volumes by a Gaussian process over the gradient directions and
b-values. The prediction has the contrast of the volume it predicts, so a
high-b volume is never registered to a b0. For each volume the code estimates
a rigid motion and a displacement field along the phase-encoding (PE) axis for
the eddy currents (linear in space by default, or quadratic). The raw volume is
corrected for eddy displacement, rigid motion and susceptibility distortion in
a single composed trilinear interpolation with exact chain-rule Jacobian
modulation. Prediction and estimation are repeated a few times.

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
import threading
import time

import numpy as np
from scipy.linalg import cho_solve, polar
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from dipy.accel.multiproc import determine_num_processes
from dipy.accel.parallel import blas_single_thread, threadpool_controller
import dipy.align.sucor as _S
from dipy.align.sucor_kernels import (
    gradient_normal_equations,
    joint_resample,
    pullback_field,
    rigid_eddy_normal_equations,
)
from dipy.core.gradients import extract_b0, mask_non_weighted_bvals
from dipy.segment.threshold import otsu
from dipy.utils.logging import logger

__all__ = [
    "bvec_rotation",
    "eddy_correct_pair",
    "apply_eddy_correction",
    "eddy_correct_series",
    "estimate_volume_eddy_field",
    "mean_b0_pair",
]


# ============================================================================
# Gaussian-process q-space predictor
# ============================================================================


def _bvecs_3xn(bvecs, n):
    """Gradient directions as a (3, N) float64 array.

    Parameters
    ----------
    bvecs : array-like, shape (3, N) or (N, 3)
        Gradient directions. A 3 by 3 array is read as (3, N), the layout of
        ``.bvec`` files.
    n : int
        Number of volumes, N.

    Returns
    -------
    bvecs : ndarray, shape (3, N)
    """
    g = np.asarray(bvecs, dtype=np.float64)
    if g.shape == (3, n):
        return g
    if g.shape == (n, 3):
        return g.T
    raise ValueError(f"bvecs must have shape (3, {n}) or ({n}, 3), not {g.shape}")


def _angular_gram(bvecs):
    """Angle between every pair of gradient directions, ignoring their sign.

    Parameters
    ----------
    bvecs : ndarray, shape (3, N)
        Gradient directions; g and -g count as the same direction.

    Returns
    -------
    theta : ndarray, shape (N, N)
        ``arccos(|<g_i, g_j>|)`` in radians. Volumes without a direction (b0)
        have no meaningful angle; the caller relates them to other volumes by
        b-value alone.
    is_directional : ndarray of bool, shape (N,)
        Volumes that have a direction.
    """
    g = np.asarray(bvecs, dtype=np.float64).T  # (N, 3)
    norm = np.linalg.norm(g, axis=1, keepdims=True)
    unit = g / np.where(norm > 1e-8, norm, 1.0)
    dots = np.clip(np.abs(unit @ unit.T), 0.0, 1.0)
    theta = np.arccos(dots)
    return theta, (norm[:, 0] > 1e-8)


def _qspace_kernel(theta, bvals, is_dir, l_ang, l_b, mix):
    """Covariance of the signals of every two volumes, for unit signal variance.

        k(i,j) = [(1-mix) + mix * exp(-sin(theta)^2 / (2 l_ang^2))]
                 * exp(-(b_i-b_j)^2 / (2 l_b^2))

    Because ``sin(theta)^2 = 1 - <g_i, g_j>^2 = 0.5 * ||g_i g_i^T - g_j g_j^T||_F^2``
    is a squared Euclidean distance on the antipodally symmetric embedding
    ``g -> g g^T``, the angular factor is unconditionally positive
    semi-definite for every ``l_ang > 0`` while matching
    ``exp(-theta^2 / (2 l_ang^2))`` at small angles.

    Parameters
    ----------
    theta : ndarray, shape (N, N)
        Angles between the directions (``_angular_gram``).
    bvals : array-like, shape (N,)
        Diffusion b-values for each volume.
    is_dir : ndarray of bool, shape (N,)
        Volumes that have a direction. The angular term applies only when
        both volumes have one; a b0 and a DWI share only the ``1 - mix`` term.
    l_ang, l_b : float
        Length scales of the angle (radians) and of the b-value.
    mix : float
        Weight of the angular term, in (0, 1).

    Returns
    -------
    K : ndarray, shape (N, N)
    """
    b = np.asarray(bvals, dtype=np.float64)
    db = (b[:, None] - b[None, :]) / max(l_b, 1e-6)
    bterm = np.exp(-0.5 * db * db)
    ang = np.exp(-0.5 * (np.sin(theta) / max(l_ang, 1e-6)) ** 2)
    dd = is_dir[:, None] & is_dir[None, :]
    ater = (1.0 - mix) + mix * np.where(dd, ang, ~is_dir[:, None] & ~is_dir[None, :])
    return ater * bterm


def _fit_gp_hyperparams(S_sub, theta, bvals, is_dir):
    """Fit the kernel parameters by maximising the marginal likelihood.

    The kernel is the same for every voxel, so the likelihood of a sample of
    voxels depends only on K and on the matrix G = S_sub @ S_sub.T / n_vox.
    The signal variance has a closed form.

    Parameters
    ----------
    S_sub : ndarray, shape (N, n_vox)
        Centred signal of a sample of voxels.
    theta, bvals, is_dir : ndarray
        As in ``_qspace_kernel``.

    Returns
    -------
    hyper : dict
        ``l_ang``, ``l_b``, ``mix`` and ``noise``.
    """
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
        s2 = np.trace(cho_solve((L, True), G)) / N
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
    """The masked voxels of a series in float64.

    The memory layout is that of ``np.asarray(signal, float64)[mask].T`` (the
    last digits of the results depend on it), but the 4-D float64 copy is never
    made.

    Parameters
    ----------
    signal : ndarray, shape (X, Y, Z, N)
        Series.
    midx : ndarray of int
        Flat indices of the masked voxels.

    Returns
    -------
    S : ndarray, shape (N, n_vox)
    """
    N = signal.shape[-1]
    return (
        np.ascontiguousarray(signal)
        .reshape(-1, N)[midx]
        .astype(np.float64, copy=False)
        .T
    )


def _gp_leave_one_out(S, bvals, bvecs, *, max_fit_voxels=4000, rng_seed=0):
    """Predict every volume from all the other volumes with a Gaussian process.

    The covariance K is the same for every voxel, so it is factored once and
    the predictions of all volumes come from one solve and one matrix product
    (Rasmussen & Williams, eq. 5.12). With mu the mean of all N volumes and
    Sc = S - mu:

        alpha = Kinv @ Sc
        loo = mu + Sc - alpha / diag(Kinv) - Sc * r / (N - 1)
        r = (Kinv @ 1) / diag(Kinv)

    The last term takes the predicted volume out of the mean: the prediction
    of volume v is that of a process whose mean is the mean of the other
    volumes, so nothing of v is in its own prediction.

    Parameters
    ----------
    S : ndarray, shape (N, n_vox)
        Masked signal. It is overwritten.
    bvals : array-like, shape (N,)
        Diffusion b-values for each volume.
    bvecs : ndarray, shape (3, N)
        Gradient directions.
    max_fit_voxels : int, optional
        The kernel parameters are fitted on a random sample of at most this
        many voxels.
    rng_seed : int, optional
        Seed of that sample.

    Returns
    -------
    loo : ndarray, shape (N, n_vox)
        Prediction of every volume.
    hyper : dict
        Fitted kernel parameters (``_fit_gp_hyperparams``).
    """
    N = S.shape[0]
    mu = S.mean(axis=0, keepdims=True)
    Sc = np.subtract(S, mu, out=S)
    del S

    theta, is_dir = _angular_gram(bvecs)
    nv = Sc.shape[1]
    rng = np.random.default_rng(rng_seed)
    idx = rng.choice(nv, size=min(max_fit_voxels, nv), replace=False)
    hyper = _fit_gp_hyperparams(Sc[:, idx], theta, bvals, is_dir)

    K = _qspace_kernel(theta, bvals, is_dir, hyper["l_ang"], hyper["l_b"], hyper["mix"])
    K = K + hyper["noise"] * np.eye(N)
    L = np.linalg.cholesky(K)
    Kinv = cho_solve((L, True), np.eye(N))
    diag = np.diag(Kinv)[:, None]  # (N, 1)
    loo = Kinv @ Sc  # alpha, (N, n_vox)
    loo /= diag
    np.subtract(Sc, loo, out=loo)  # prediction about the mean of all volumes
    Sc *= Kinv.sum(axis=1, keepdims=True) / (diag * max(N - 1, 1))
    loo -= Sc  # about the mean of the other volumes
    del Sc
    loo += mu
    return loo, hyper


# ============================================================================
# Per-volume eddy PE-displacement field (aligns one volume to its prediction)
# ============================================================================


def bvec_rotation(A_vox, affine):
    """Rotation that takes the b-vector of a raw volume to that of the corrected one.

    The head in the raw volume is rotated by the rotation R of ``A_vox``, and
    a gradient g of the scanner is R.T g for the corrected volume, as in
    :func:`dipy.core.gradients.reorient_bvecs`. R is the rotation (polar
    factor) of the motion in millimetres along the voxel axes of ``affine``,
    which is the frame of ``.bvec`` files. In those files the first component
    is negated when the determinant of the affine is positive, and so is the
    rotation here.

    Parameters
    ----------
    A_vox : ndarray, shape (4, 4)
        Voxel-space motion of the correction: ``corrected(x) = raw(A_vox x)``.
    affine : ndarray, shape (4, 4)
        Voxel-to-world affine of the series.

    Returns
    -------
    rotation : ndarray, shape (3, 3)
        R.T, in the frame of ``.bvec`` files.
    """
    lin = np.asarray(affine, dtype=np.float64)[:3, :3]
    size = np.linalg.norm(lin, axis=0)
    R, _ = polar(np.asarray(A_vox)[:3, :3] * size[:, None] / size[None, :])
    if np.linalg.det(R) < 0:  # guard against reflection
        R[:, 0] *= -1.0
    if np.linalg.det(lin) > 0:
        flip = np.array([-1.0, 1.0, 1.0])
        R = R * flip[:, None] * flip[None, :]
    return R.T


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


def _worker_process_context(*, start_method=None):
    """How the per-volume worker processes are started.

    Workers are forked where they can then be held to one BLAS thread: nothing
    is imported again, and the arrays are shared without a copy. Spawned
    workers start in a single-thread environment
    (``_single_thread_environment``).

    On macOS, some matrix products of Apple's Accelerate library run through
    Grand Central Dispatch; once the parent has made one, the same call
    crashes in a forked child. Forked workers are safe only if they can
    switch Accelerate to one thread (``_worker_blas_single_thread``), which
    needs macOS 15.

    Parameters
    ----------
    start_method : {'fork', 'spawn', 'forkserver'}, optional
        Use this one. If None, it is chosen as described.

    Returns
    -------
    context : multiprocessing context
    """
    if start_method is not None:
        return mp.get_context(start_method)
    try:
        fork = mp.get_context("fork")
    except ValueError:
        return mp.get_context()
    if sys.platform == "darwin" and _accelerate_blas_setter() is None:
        return mp.get_context("spawn")
    return fork


_THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@contextlib.contextmanager
def _single_thread_environment():
    """Context: the environment asks BLAS and OpenMP libraries for one thread.

    A library reads these variables when it is loaded, so they limit the
    worker processes that are spawned inside the context, and nothing in the
    calling process, whose libraries are loaded already."""
    old = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    os.environ.update(dict.fromkeys(_THREAD_VARIABLES, "1"))
    try:
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _worker_blas_single_thread():
    """Limit BLAS to one thread inside a pool worker.

    Each worker has its own volume, so more threads would only compete.
    threadpoolctl limits the libraries that are loaded; Accelerate is switched
    directly, which also keeps forked workers on macOS safe (see
    ``_worker_process_context``). Call it only in workers: in the parent it
    would slow the caller's own BLAS."""
    # kept for the life of the worker
    _VOL_CTX["_tpl"] = threadpool_controller().limit(limits=1)
    setter = _accelerate_blas_setter()
    if setter is not None:
        setter(1)  # BLAS_THREADING_SINGLE_THREADED


# Arrays that depend only on the grid (voxel coordinates, polynomial basis). They are
# built once and reused for every volume, one entry per kind: {kind: (key, array)}.
# ``eddy_correct_series`` fills this before it starts its worker processes, which then
# share the arrays, and empties it at the end.
_CACHE = {}
_CACHE_LOCK = threading.Lock()


def _cached_array(kind, key, build):
    """Return a cached grid-dependent array, building it on cache miss.

    Parameters
    ----------
    kind : str
        Cache entry key (for example ``"basis"`` or ``"basis_edges"``).
    key : hashable
        Shape/model cache key identifying the cached array.
    build : callable
        Zero-argument factory producing the array on cache miss.

    Returns
    -------
    ndarray
        Cached or newly built array.
    """
    with _CACHE_LOCK:
        hit = _CACHE.get(kind)
        if hit is not None and hit[0] == key:
            return hit[1]
    arr = build()
    with _CACHE_LOCK:
        _CACHE[kind] = (key, arr)
    return arr


def _poly_basis(sh, order):
    """Build or retrieve the spatial polynomial basis for a PE-last volume.

    Parameters
    ----------
    sh : tuple of int
        PE-last volume shape.
    order : {'linear', 'quadratic'}
        Polynomial degree of the eddy-current displacement model.

    Returns
    -------
    ndarray, shape (Nvox, k)
        Design matrix of normalized spatial coordinates.
    """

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
    """Build or retrieve the polynomial basis at PE-line voxel cell edges.

    Parameters
    ----------
    sh : tuple of int
        PE-last volume shape ``(*other, n)``.
    order : {'linear', 'quadratic'}
        Polynomial degree of the eddy-current displacement model.

    Returns
    -------
    ndarray, shape (n_lines * (n + 1), k)
        Basis matrix evaluated at cell edges along every PE line.
    """

    def build():
        B = _poly_basis(sh, order)
        n, k = sh[-1], B.shape[1]
        basis_lines = B.reshape(-1, n, k)
        basis_edges = np.empty((basis_lines.shape[0], n + 1, k))
        basis_edges[:, 1:-1] = 0.5 * (basis_lines[:, :-1] + basis_lines[:, 1:])
        if n > 2:  # the end edges as in ``sucor._edges_from_field``
            basis_edges[:, 0] = basis_edges[:, 1]
            basis_edges[:, -1] = basis_edges[:, -2]
        else:
            basis_edges[:, 0] = basis_lines[:, 0]
            basis_edges[:, -1] = basis_lines[:, -1]
        return basis_edges.reshape(-1, k)

    return _cached_array("basis_edges", (tuple(sh), order), build)


def _pullback(cdf, u_centers, *, rows=None):
    """PE lines resampled through a displacement field, conserving their sums.

    As ``sucor._pullback_batch`` with the edges of
    ``sucor._edges_from_field``, without a search: the voxel edges are at
    j - 0.5, so the edge to the left of a moved edge is found by rounding.

    Parameters
    ----------
    cdf : ndarray, shape (N, n + 1)
        CDF of the lines (``sucor._cdf_batch``).
    u_centers : ndarray, shape (N, n)
        Displacement at the voxel centers of all lines, in voxels.
    rows : ndarray of int, optional
        The lines to resample. If None, all of them.

    Returns
    -------
    out : ndarray, shape (len(rows), n)
    """
    n = u_centers.shape[1]
    out = np.empty((cdf.shape[0] if rows is None else rows.size, n))
    pullback_field(cdf, u_centers, rows, out)
    return out


def _least_squares(A, b):
    """Solve the linear least-squares problem ``A x = b``.

    Returns the minimum-norm solution when ``A`` is rank-deficient.

    Parameters
    ----------
    A : ndarray, shape (M, N)
        Coefficient matrix.
    b : ndarray, shape (M,)
        Right-hand side vector.

    Returns
    -------
    ndarray, shape (N,)
        Least-squares solution vector.
    """
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _register_low_order_field(a, p, n, edges, order, mask_last, *, n_gn=3, cdf=None):
    """Estimate a low-order eddy field along PE by registration.

    The few polynomial coefficients are found for which the resampled acquired
    volume is closest to the prediction. A large displacement makes the fit
    worse, so the field stays bounded, unlike transport, which turns differences
    in contrast and noise into large displacements.

    Solved by Gauss-Newton steps. The eddy field is small, so pullback(acq, e+u)
    ~= warped - du . d(warped)/dPE, and each step is a weighted least-squares
    solve in closed form. This takes about ``n_gn`` resamplings where a
    general-purpose solver needs about 40, and it is the step that decides the
    speed. Only the PE lines that hold a masked voxel are resampled during the
    fit, the basis is cached per shape, and the quadratic derivative is formed on
    the masked voxels only.

    Parameters
    ----------
    a, p : ndarray, shape (..., n)
        Acquired volume and its prediction, PE last, non-negative.
    n : int
        Length of a PE line.
    edges : ndarray, shape (n + 1,)
        Voxel edges of a PE line.
    order : {'linear', 'quadratic'}
        Form of the field in space.
    mask_last : ndarray of bool, shape (..., n)
        Voxels the fit uses.
    n_gn : int, optional
        Number of Gauss-Newton steps.
    cdf : ndarray, shape (N, n + 1), optional
        ``sucor._cdf_batch`` of the acquired lines. If None, it is computed.

    Returns
    -------
    field : ndarray, shape (..., n)
        Displacement along PE in voxels.
    coef : ndarray, shape (k,)
        Coefficients of ``field`` on the basis of :func:`_poly_basis`.
    """
    sh = a.shape  # (*other, n), PE last
    B = _poly_basis(sh, order)  # (Nvox, k)
    k = B.shape[1]
    a_lines = a.reshape(-1, n)
    midx = np.flatnonzero(mask_last.reshape(-1))
    if midx.size < k + 1:  # too little brain signal
        return np.zeros(sh), np.zeros(k)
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
            pos_flat = (edge_row + _S._edges_from_field(displacement)).reshape(-1)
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
        field = (
            (B @ coef).reshape(sh) if displacement is None else displacement.reshape(sh)
        )
        return field, coef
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
    return (B @ coef).reshape(sh), coef


def _fit_volume_eddy_field(acq, pred, pe_axis, *, field_model="linear"):
    """Fit a low-order PE eddy field bringing ``acq`` onto ``pred``.

    Parameters
    ----------
    acq : ndarray, shape (X, Y, Z)
        Acquired volume.
    pred : ndarray, shape (X, Y, Z)
        Gaussian-process prediction of ``acq`` on the same grid.
    pe_axis : int
        Phase-encoding axis of the voxel array.
    field_model : {'linear', 'quadratic'}, optional
        Spatial polynomial order of the eddy field.

    Returns
    -------
    field : ndarray
        Estimated PE displacement field in voxels, PE axis last.
    coef : ndarray, shape (k,)
        Coefficients of ``field`` on the basis of :func:`_poly_basis`.
    cdf : ndarray, shape (N_lines, n + 1)
        Cumulative distribution functions of the PE lines of ``acq``.
    a_shape : tuple of int
        PE-last shape of ``acq``.

    Raises
    ------
    ValueError
        If ``field_model`` is neither ``"linear"`` nor ``"quadratic"``.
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
    cdf = _S._cdf_batch(a.reshape(-1, n))
    field, coef = _register_low_order_field(
        a, p, n, edges, field_model, p > 0.05 * p.max(), cdf=cdf
    )
    return field, coef, cdf, a.shape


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

    See Also
    --------
    eddy_correct_series : Full iterative eddy-current and motion correction.
    """
    pe_axis = _S._check_pe_axis(pe_axis)
    field, _, cdf, a_shape = _fit_volume_eddy_field(
        acq, pred, pe_axis, field_model=field_model
    )
    n = a_shape[-1]
    c_lines = _pullback(cdf, field.reshape(-1, n))
    corrected = np.moveaxis(c_lines.reshape(a_shape), -1, pe_axis)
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
# Forked workers inherit ``_POOL``, so one multi-process call fills it at a time.
# Global lock serializes concurrent multi-process calls; each already uses
# available cores.
_POOL_LOCK = threading.Lock()

# The shared-memory blocks a spawned worker has attached to, kept open for as
# long as the worker uses the arrays in ``_POOL``.
_ATTACHED = []


class _SharedBlocks:
    """Shared memory blocks holding arrays accessed by parent and workers.

    Forked workers inherit the arrays, so the memory is anonymous
    (``named=False``): it needs no file in ``/dev/shm``, which in a container
    is often too small for a series. Spawned workers, which is what Windows
    and older macOS use, attach by name to ``multiprocessing.shared_memory``
    blocks (``named=True``, then :func:`_attach_blocks`).

    Parameters
    ----------
    named : bool
        If True, allocate named POSIX/Windows shared-memory blocks for
        spawned workers; if False, use anonymous shared ``mmap`` blocks.
    """

    def __init__(self, *, named):
        self._named = named
        self._blocks = {}

    def new(self, key, shape, dtype):
        """Allocate a zero-filled shared array of ``shape`` and ``dtype``.

        Parameters
        ----------
        key : str
            Identifier stored in the block registry.
        shape : tuple of int
            Array shape.
        dtype : numpy.dtype or str
            Array data type.

        Returns
        -------
        ndarray
            Zero-initialized NumPy view backed by shared memory.
        """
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
        """Return attachment descriptors for spawned worker processes.

        Only valid when ``named=True``.

        Returns
        -------
        dict of str to tuple
            Mapping ``{key: (name, shape, dtype_str)}``.
        """
        return {
            key: (block.name, shape, dtype)
            for key, (block, shape, dtype) in self._blocks.items()
        }

    def __bool__(self):
        """Return True if at least one shared block is currently allocated."""
        return bool(self._blocks)

    def release(self):
        """Close and unlink all allocated shared-memory blocks.

        Arrays that still reference a block keep it mapped until garbage
        collected, while named blocks are unlinked immediately.
        """
        for block, _, _ in self._blocks.values():
            with contextlib.suppress(BufferError):
                block.close()
            if self._named:
                with contextlib.suppress(FileNotFoundError):
                    block.unlink()
        self._blocks = {}


def _attach_blocks(spec):
    """Attach a spawned worker process to named shared-memory blocks.

    Parameters
    ----------
    spec : dict of str to tuple
        Attachment descriptors from :meth:`_SharedBlocks.spec`.

    Returns
    -------
    dict of str to ndarray
        NumPy views mapped onto the shared-memory blocks.
    """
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
    """Store the read-only series context used by worker functions.

    Parameters
    ----------
    ctx : dict
        Series parameters (``pe_axis``, ``susc_field``, ``affine``,
        ``prealign``, ``correct_motion``, and ``field_model``).
    """
    _VOL_CTX.pop("_fields", None)
    _VOL_CTX.update(ctx)


def _volume_worker_init(ctx, spec):
    """Set up a pool worker: the context, then one BLAS thread.

    The workers already use every core, one volume each.

    Parameters
    ----------
    ctx : dict
        Context of the series (``_set_context``).
    spec : dict or None
        The shared arrays a spawned worker attaches to. None in a forked worker,
        which has inherited them in ``_POOL``.
    """
    _set_context(ctx)
    _worker_blas_single_thread()
    if spec is not None:
        _POOL.clear()
        _POOL.update(sc0_d=None)
        _POOL.update(_attach_blocks(spec))


def _context_fields(c):
    """Return the cached susceptibility field and its PE gradient for a context.

    Both arrays are C-contiguous float64 and computed once per context; the
    gradient is a central difference along the phase-encoding axis.

    Parameters
    ----------
    c : dict
        Worker series context dictionary.

    Returns
    -------
    susc : ndarray, shape (X, Y, Z), float64
        Contiguous susceptibility displacement field.
    grad : ndarray, shape (X, Y, Z), float64
        Central-difference PE gradient of ``susc``.
    """
    f = c.get("_fields")
    if f is None:
        susc = np.ascontiguousarray(c["susc_field"], dtype=np.float64)
        f = c["_fields"] = (
            susc,
            np.ascontiguousarray(np.gradient(susc, axis=c["pe_axis"])),
        )
    return f


def _joint_resample(raw_vol, susc, susc_grad, A, pe_axis, *, eddy=None, eddy_grad=None):
    """Correct a raw volume for eddy, motion and susceptibility in one interpolation.

    Each voxel x of the output grid is moved along PE by ``eddy`` (if given) to x',
    then by the motion ``A`` to x1, then along PE by the susceptibility field at x1.
    The raw volume is sampled there (trilinear) and multiplied by
    ``|1 + d(susc)/d(pe)|`` at x1 (and ``|1 + d(eddy)/d(pe)|`` at x if ``eddy_grad``
    is given); samples outside the volume take its edge values.

    Parameters
    ----------
    raw_vol : ndarray, shape (X, Y, Z)
        Raw volume.
    susc, susc_grad : ndarray, shape (X, Y, Z)
        Susceptibility field and its PE gradient, C-contiguous float64. The
        gradient is the same for every volume.
    A : ndarray, shape (4, 4), or None
        Motion, in voxel space. None means no motion; when ``eddy`` is also None,
        the field and its gradient are used as stored, without interpolating them.
    pe_axis : int
        Phase-encoding axis.
    eddy, eddy_grad : ndarray, shape (X, Y, Z), optional
        Eddy displacement along PE in voxels, and its PE gradient.

    Returns
    -------
    out : ndarray, shape (X, Y, Z), float64
    """
    raw_vol = np.ascontiguousarray(raw_vol, dtype=np.float64)
    out = np.empty(raw_vol.shape)
    if A is not None:
        A = np.ascontiguousarray(A, dtype=np.float64)
    if eddy is not None:
        eddy = np.ascontiguousarray(eddy, dtype=np.float64)
    if eddy_grad is not None:
        eddy_grad = np.ascontiguousarray(eddy_grad, dtype=np.float64)
    joint_resample(raw_vol, susc, susc_grad, A, pe_axis, out, eddy, eddy_grad)
    return out


_RIGID_DS = 2  # rigid motion is estimated on volumes downsampled by this factor


def _downsample(vol):
    """Downsample a 3-D volume by ``_RIGID_DS`` using linear interpolation.

    Parameters
    ----------
    vol : ndarray, shape (X, Y, Z)
        Input 3-D volume.

    Returns
    -------
    ndarray
        Downsampled volume.
    """
    return zoom(vol, 1.0 / _RIGID_DS, order=1)


def _downsampled_shape(shape):
    """Compute the grid shape produced by :func:`_downsample`.

    Parameters
    ----------
    shape : tuple of int
        Original 3-D volume shape.

    Returns
    -------
    tuple of int
        Downsampled 3-D volume shape.
    """
    return tuple(int(round(s * (1.0 / _RIGID_DS))) for s in shape)


def _downsampled_affine(affine, shape):
    """Compute the voxel-to-world affine of a downsampled volume.

    ``scipy.ndimage.zoom`` puts the first and last voxel of the coarse grid
    on those of the fine grid, so coarse voxels are
    ``(s - 1) / (s_coarse - 1)`` fine voxels apart along an axis of length
    ``s``.

    Parameters
    ----------
    affine : ndarray, shape (4, 4)
        Original voxel-to-world affine matrix.
    shape : tuple of int
        Original 3-D volume shape.

    Returns
    -------
    ndarray, shape (4, 4)
        Voxel-to-world affine for the downsampled grid.
    """
    coarse = np.array(_downsampled_shape(shape), dtype=np.float64)
    ratio = (np.array(shape, dtype=np.float64) - 1) / np.maximum(coarse - 1, 1)
    out = np.array(affine, dtype=np.float64)
    out[:3, :3] = out[:3, :3] * ratio
    return out


# (Gaussian sigma in voxels, subsampling) of each level of the rigid registration
_RIGID_LEVELS = ((1.5, 2), (0.0, 1))


def _rigid_about(rotvec, shift, center):
    """Build a 4x4 world affine for a rotation about ``center`` plus shift.

    Parameters
    ----------
    rotvec : array-like, shape (3,)
        Axis-angle rotation vector in radians.
    shift : array-like, shape (3,)
        Translation vector in millimetres.
    center : array-like, shape (3,)
        Center of rotation in millimetres.

    Returns
    -------
    ndarray, shape (4, 4)
        Homogeneous rigid transformation matrix.
    """
    A = np.eye(4)
    A[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    A[:3, 3] = center - A[:3, :3] @ center + shift
    return A


def _motion_cost(*, moving, points, affine_inv, motion, shear, pe, center):
    """Sum of squared differences of the rigid model at the best scale.

    The model is the one of ``rigid_eddy_normal_equations``, on the same
    static voxels, except that a voxel the model maps outside the moving
    volume is kept, with the edge value of the moving volume, instead of
    being left out. Moving the head out of the field of view therefore
    cannot lower the cost by dropping voxels from the sum.

    Parameters
    ----------
    moving : ndarray, shape (X, Y, Z)
        Volume the model samples.
    points : tuple of ndarray
        ``(world, values)``: world coordinates, shape (N, 3), and values of
        the static volume, shape (N,), at the voxels of the fit.
    affine_inv : ndarray, shape (4, 4)
        World-to-voxel affine of the grid.
    motion : ndarray, shape (4, 4)
        Rigid motion, in world space.
    shear : ndarray, shape (3,)
        Gradient of the PE displacement, in world space.
    pe, center : ndarray, shape (3,)
        Unit PE vector and center of the rotation, in world space.

    Returns
    -------
    float
        Cost of the model.
    """
    world, values = points
    sheared = world + ((world - center) @ shear)[:, None] * pe
    moved = sheared @ motion[:3, :3].T + motion[:3, 3]
    voxels = moved @ affine_inv[:3, :3].T + affine_inv[:3, 3]
    model = (1.0 + shear @ pe) * map_coordinates(
        moving, voxels.T, order=1, mode="nearest"
    )
    uu = model @ model
    scale = (model @ values) / uu if uu > 0 else 1.0
    return float(np.sum((scale * model - values) ** 2))


def _fit_volume_motion(moving, static, affine, pe_axis, *, max_iter=20, tol=1e-3):
    """Rigid head motion that brings ``moving`` onto ``static``.

    Levenberg-Marquardt on the sum of squared differences. A displacement along
    PE that is linear in position and an intensity scale are fitted jointly
    with the motion and discarded (``rigid_eddy_normal_equations``), so eddy
    shear is not mistaken for head rotation. Without the scale, a volume that
    is brighter or darker than its prediction, such as the only b0 of a
    series, is misplaced. The fit uses the voxels where ``static`` is above its
    Otsu threshold and 5% of its maximum: at high b-values, the noise floor of
    the background is above 5% of the maximum, and fitting it misplaces the
    head. A step is kept only when it lowers :func:`_motion_cost`,
    which keeps the voxels moved out of the field of view, so the motion
    found never fits worse than no motion. Undamped Gauss-Newton
    steps diverged on volumes that constrain the motion poorly, such as a
    slab of a few slices or a low-SNR high b-value shell.

    Parameters
    ----------
    moving, static : ndarray, shape (X, Y, Z)
        Volumes on the grid of ``affine``.
    affine : ndarray, shape (4, 4)
        Voxel-to-world affine of that grid.
    pe_axis : int
        Phase-encoding axis.
    max_iter : int, optional
        Most steps of a level.
    tol : float, optional
        A level stops when a step moves no point of a 60 mm sphere by more than
        about this many mm.

    Returns
    -------
    A : ndarray, shape (4, 4)
        World affine with ``moving(A x) ~ static(x)``, the convention of
        :func:`dipy.align.affine_registration`.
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
        sub = sta[::step, ::step, ::step]
        threshold = max(0.05 * sub.max(), otsu(sub))
        index = np.argwhere(sub > threshold) * step
        points = (
            index @ affine[:3, :3].T + affine[:3, 3],
            sta[tuple(index.T)],
        )
        terms = {"moving": mov, "points": points, "affine_inv": inverse}
        terms.update(pe=pe, center=center)
        cost = _motion_cost(motion=A, shear=shear, **terms)
        damping = 1e-6
        grad = np.ascontiguousarray(np.gradient(mov))
        for _ in range(max_iter):
            rigid_eddy_normal_equations(
                mov, grad, sta, step, threshold, affine, inverse, A, shear, pe,
                center, normal, rhs,
            )  # fmt: skip
            diagonal = np.diag(normal).copy()
            while damping < 1e6:
                damped = normal.copy()
                damped[np.diag_indices(9)] += damping * diagonal
                d = np.linalg.solve(damped, rhs)
                A_new = _rigid_about(d[:3], d[3:6], center) @ A
                shear_new = shear + d[6:]
                new_cost = _motion_cost(motion=A_new, shear=shear_new, **terms)
                if new_cost < cost:
                    break
                damping *= 10
            else:
                break
            A, shear, cost = A_new, shear_new, new_cost
            moved = np.linalg.norm(d[:3]) + np.linalg.norm(d[6:])
            if damping <= 1e-3 and moved * 60.0 + np.linalg.norm(d[3:6]) < tol:
                break
            damping = max(damping / 10, 1e-6)
    return A


def _correct_volume_susceptibility_only(v, *, sh=_POOL, ctx=_VOL_CTX):
    """Correct raw volume ``v`` for susceptibility distortion only.

    The volume is not moved and gets no eddy field; the ``prealign`` of the
    series is applied. The result does not change between iterations, so it is
    computed once: it is the first ``corrected`` volume, and its downsampled
    copy is the image that the rigid registration moves in every iteration.

    Parameters
    ----------
    v : int
        Volume index in the 4-D series.
    sh : dict, optional
        Shared array mapping (defaults to module-level ``_POOL``).
    ctx : dict, optional
        Worker context mapping (defaults to module-level ``_VOL_CTX``).

    Returns
    -------
    int
        Processed volume index ``v``.
    """
    susc, grad = _context_fields(ctx)
    raw_v = sh["series"][..., v].astype(np.float64)
    s0 = _joint_resample(raw_v, susc, grad, ctx["prealign"], ctx["pe_axis"])
    sh["corrected"][..., v] = s0  # cast to float32 on assignment
    if sh["sc0_d"] is not None:
        sh["sc0_d"][v] = _downsample(s0)
    return v


def _correct_volume(c, raw_v, pred_v, sc0_d, b0, *, motion=None):
    """Rigid motion and eddy field of one volume against its prediction.

    Parameters
    ----------
    c : dict
        Context of the series (``_set_context``).
    raw_v, pred_v : ndarray, shape (X, Y, Z)
        Raw volume and its prediction.
    sc0_d : ndarray or None
        The downsampled susceptibility-only volume (``correct_motion``).
    b0 : bool
        The volume is a b0: it gets no eddy field.
    motion : ndarray, shape (4, 4), optional
        Voxel transform from the output grid to the raw volume to use instead
        of fitting one, as this function returns it.

    Returns
    -------
    corrected : ndarray, shape (X, Y, Z), float64
        Corrected volume.
    rotation : ndarray, shape (3, 3)
        Rotation of its b-vector (``bvec_rotation``).
    mean_eddy : float
        Mean absolute eddy displacement, in voxels.
    motion : ndarray, shape (4, 4)
        Voxel transform from the output grid to the raw volume.
    coef : ndarray or None
        Coefficients of the eddy field (:func:`_poly_basis`); None for a b0.
    """
    pe, affine, prealign = c["pe_axis"], c["affine"], c["prealign"]
    susc, grad = _context_fields(c)
    raw_v = np.asarray(raw_v, dtype=np.float64)
    if motion is not None:
        A_vox = motion
    # a lone b0 has no volume of its contrast to be registered to
    elif c["correct_motion"] and not (b0 and c["n_b0"] == 1):
        # The head motion is one rigid transform in world space, so it is estimated on
        # volumes downsampled by ``_RIGID_DS`` (about 8 times fewer voxels) and applied
        # at full resolution.
        aff_d = _downsampled_affine(affine, raw_v.shape)
        try:
            A_world = _fit_volume_motion(sc0_d, _downsample(pred_v), aff_d, pe)
            A_vox = np.linalg.inv(affine) @ A_world @ affine  # world->full-res voxel
        except np.linalg.LinAlgError:  # nothing to fit, such as an empty prediction
            A_vox = np.eye(4)
        if prealign is not None:
            # the registered volume already went through ``prealign``
            A_vox = prealign @ A_vox
    else:
        A_vox = prealign  # None: identity
    R = np.eye(3) if A_vox is None else bvec_rotation(A_vox, affine)
    motion = np.eye(4) if A_vox is None else A_vox
    if b0:  # no diffusion gradient, no eddy field
        return _joint_resample(raw_v, susc, grad, A_vox, pe), R, 0.0, motion, None
    sc = _joint_resample(
        raw_v, susc, grad, A_vox, pe
    )  # rigid+susceptibility for eddy fit
    eddy_field, coef, _, _ = _fit_volume_eddy_field(
        sc, pred_v, pe, field_model=c["field_model"]
    )
    eddy_vol = np.ascontiguousarray(np.moveaxis(eddy_field, -1, pe))
    eddy_grad = np.ascontiguousarray(np.gradient(eddy_vol, axis=pe, edge_order=2))
    corrected_v = _joint_resample(
        raw_v, susc, grad, A_vox, pe, eddy=eddy_vol, eddy_grad=eddy_grad
    )
    return corrected_v, R, float(np.abs(eddy_field).mean()), motion, coef


def _correct_volume_in_worker(v, *, sh=_POOL, ctx=_VOL_CTX):
    """Correct volume ``v`` in-place inside a worker or serial loop.

    Reads from and writes to ``sh`` using :func:`_correct_volume`. The
    motion of the volume is fitted, unless ``sh["motion"][v]`` holds one.

    Parameters
    ----------
    v : int
        Volume index in the 4-D series.
    sh : dict, optional
        Shared array mapping (defaults to module-level ``_POOL``).
    ctx : dict, optional
        Worker context mapping (defaults to module-level ``_VOL_CTX``).

    Returns
    -------
    v : int
        Processed volume index.
    R : ndarray, shape (3, 3)
        Gradient-vector rotation matrix for volume ``v``.
    mean_u : float
        Mean absolute eddy displacement in voxels.
    motion : ndarray, shape (4, 4)
        Voxel transform from the output grid to the raw volume.
    coef : ndarray or None
        Coefficients of the eddy field of volume ``v``; None for a b0.
    """
    sc0_d = None if sh["sc0_d"] is None else sh["sc0_d"][v]
    given = sh["motion"][v]
    corrected_v, R, mean_u, motion, coef = _correct_volume(
        ctx,
        sh["series"][..., v],
        sh["pred"][v],
        sc0_d,
        ctx["is_b0"][v],
        motion=None if np.isnan(given[0, 0]) else np.array(given),
    )
    sh["corrected"][..., v] = corrected_v  # cast to float32 on assignment
    return v, R, mean_u, motion, coef


def eddy_correct_series(
    series,
    bvals,
    bvecs,
    susc_field,
    pe_axis,
    *,
    affine=None,
    prealign=None,
    n_iter=2,
    num_processes=None,
    correct_motion=True,
    field_model="linear",
    min_motion_correlation=0.5,
    start_method=None,
    verbose=False,
):
    """Eddy-current and motion correction of one diffusion series.

    Every volume is predicted from the others, corrected against its
    prediction, and the two steps are repeated ``n_iter`` times
    :footcite:p:`Chigurupati2026`. Each raw volume is corrected for its eddy
    field, rigid motion and susceptibility field in one composed
    interpolation with chain-rule Jacobian modulation.

    Parameters
    ----------
    series : ndarray, shape (X, Y, Z, N)
        Raw diffusion series of one PE polarity.
    bvals : array-like, shape (N,)
        Diffusion b-values for each volume. Those <= 50 are b0s: they get no
        eddy field, and a lone b0 is not moved.
    bvecs : array-like, shape (3, N) or (N, 3)
        Gradient directions in the convention of ``.bvec`` files: along
        the voxel axes, with the first component negated when the
        determinant of ``affine`` is positive. The returned directions
        are in the same convention. A 3 by 3 array is read as (3, N).
    susc_field : ndarray, shape (X, Y, Z)
        Displacement along PE in voxels that corrects the series, as returned
        by :func:`dipy.align.sucor.sucor` for the PE+ series (its negative
        for the PE- series). Zeros correct eddy currents and motion only.
        It is on the grid of the raw series.
    pe_axis : int
        Phase-encoding axis of the voxel array.
    affine : array, shape (4, 4), optional
        Voxel-to-world affine of the series, used by the rigid registration.
        If None, the identity: voxels of 1 mm along the world axes.
    prealign : array, shape (4, 4), optional
        Voxel-space rigid transform from the output grid to the grid of the
        raw series, applied in the same interpolation as the correction: the
        corrected volume at x comes from the raw series at ``prealign @ x``.
        The b-vectors are rotated for it too. None: the two grids are the
        same.
    n_iter : int, optional
        Number of prediction and correction rounds, at least 1.
    num_processes : int, optional
        Worker processes, one volume each. If None, as many as there are
        usable CPUs.
    correct_motion : bool, optional
        Estimate the rigid head motion of every volume. Without it only the
        eddy field is estimated.
    field_model : {'linear', 'quadratic'}, optional
        Form of the eddy field in space.
    min_motion_correlation : float, optional
        Below this correlation with its prediction, inside the head, a volume
        does not constrain its motion: it takes the motion of the closest
        volume, in acquisition order, that does. At low SNR, such as b=3500
        on a 3 T scanner, the fit otherwise turns the head to match broad
        intensity differences with the prediction.
    start_method : {'fork', 'spawn', 'forkserver'}, optional
        How the worker processes are started. If None, they are forked where
        that is safe, and spawned elsewhere.
    verbose : bool, optional
        Show a progress bar that counts the volumes of every round, and log a
        summary of each round.

    Returns
    -------
    corrected : ndarray, shape (X, Y, Z, N), float32
        Corrected series.
    bvecs_rot : ndarray, shape (3, N)
        Gradient directions of the corrected volumes: each one is rotated by
        the inverse of the rotation that the correction found in its volume,
        as :func:`dipy.core.gradients.reorient_bvecs` does.
    info : dict
        ``iter_updates`` (mean absolute eddy displacement of every round),
        ``hyper`` (fitted Gaussian-process parameters), ``timing``,
        ``n_workers``, ``field_model``, ``affines``, shape (N, 4, 4): the
        world transform of each volume from the corrected grid to the raw
        series in the last round, as ``motion_correction`` returns them, and
        ``eddy_coefs``, shape (N, k): the polynomial coefficients of the eddy
        field of each volume in the last round, zeros for the b0s. With the
        affines they correct another series of the same grid
        (:func:`apply_eddy_correction`). ``motion_carried``: the volumes
        whose motion was taken from another one in the last round
        (``min_motion_correlation``).

    See Also
    --------
    eddy_correct_pair : Correct an opposite-PE pair of diffusion series.
    dipy.align.sucor.sucor : Estimate the susceptibility displacement field.

    References
    ----------
    .. footbibliography::
    """
    n_workers = num_processes
    series = np.asarray(series)  # volumes go to float64 one at a time
    X, Y, Z, N = series.shape
    pe_axis = _S._check_pe_axis(pe_axis)
    bvecs = _bvecs_3xn(bvecs, N)
    affine = np.eye(4) if affine is None else np.asarray(affine, dtype=np.float64)
    if n_iter < 1:
        raise ValueError(f"n_iter must be at least 1, not {n_iter}")
    if prealign is not None:
        prealign = np.ascontiguousarray(prealign, dtype=np.float64)
    if field_model not in ("linear", "quadratic"):
        raise ValueError(
            f'field_model must be "linear" or "quadratic", not {field_model!r}'
        )
    susc = np.ascontiguousarray(susc_field, dtype=np.float64)

    n_workers = determine_num_processes(n_workers)
    n_workers = max(1, min(int(n_workers), N))
    mpctx = _worker_process_context(start_method=start_method)
    use_fork = n_workers > 1 and mpctx.get_start_method() == "fork"
    # b0s (DIPY's b <= 50) get no eddy field, and a lone b0 is not moved
    is_b0 = mask_non_weighted_bvals(np.asarray(bvals), 50)
    ctx = {
        "is_b0": is_b0,
        "n_b0": int(is_b0.sum()),
        "pe_axis": pe_axis,
        "susc_field": susc,
        "affine": affine,
        "prealign": prealign,
        "correct_motion": correct_motion,
        "field_model": field_model,
    }
    _context_fields(ctx)  # the field's PE gradient, once
    info = {"iter_updates": [], "n_workers": n_workers, "field_model": field_model}

    # Built once here so that forked workers share it: the polynomial basis.
    sh_last = tuple(np.moveaxis(np.empty((X, Y, Z), dtype=bool), pe_axis, -1).shape)
    _poly_basis(sh_last, field_model)
    if field_model == "quadratic":
        _poly_basis_edges(sh_last, field_model)

    d_shape = _downsampled_shape((X, Y, Z))
    blocks = _SharedBlocks(named=not use_fork)
    sc0_d = None
    spec = None
    timing = info["timing"] = {"init": 0.0, "gp": [], "volumes": []}
    ex = None
    if n_workers > 1:
        _POOL_LOCK.acquire()
    try:
        if n_workers > 1:
            corrected = blocks.new("corrected", series.shape, np.float32)
            pred = blocks.new("pred", (N, X, Y, Z), np.float32)
            given = blocks.new("motion", (N, 4, 4), np.float64)
            if correct_motion:
                sc0_d = blocks.new("sc0_d", (N,) + d_shape, np.float64)
            if not use_fork:
                # spawned workers do not inherit the raw series: share a copy
                blocks.new("series", series.shape, series.dtype)[...] = series
                spec = blocks.spec()
        else:
            corrected = np.empty(series.shape, dtype=np.float32)
            pred = np.zeros((N, X, Y, Z), dtype=np.float32)
            given = np.empty((N, 4, 4))
            if correct_motion:
                sc0_d = np.empty((N,) + d_shape, dtype=np.float64)
        # the serial path keeps its arrays local, so concurrent calls stay apart
        state = _POOL if n_workers > 1 else {}
        state.update(
            series=series, corrected=corrected, pred=pred, sc0_d=sc0_d, motion=given
        )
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
            # the executor starts its workers here: spawned ones take their
            # BLAS thread count from the environment
            with _single_thread_environment():
                first_pass = ex.map(
                    _correct_volume_susceptibility_only, range(N), chunksize=1
                )
            list(progress(first_pass, "Susceptibility"))
        else:
            for v in progress(range(N), "Susceptibility"):
                _correct_volume_susceptibility_only(v, sh=state, ctx=ctx)
        ref = (
            extract_b0(corrected, is_b0, strategy="mean")
            if is_b0.any()
            else corrected.mean(-1)
        )
        midx = np.flatnonzero((ref > 0.08 * ref.max()).reshape(-1))
        timing["init"] = time.time() - t0

        # directions of the corrected volumes: they are what the prediction
        # relates the volumes by
        if prealign is None:
            bvecs_rot = bvecs.copy()
        else:
            bvecs_rot = bvec_rotation(prealign, affine) @ bvecs
        for it in range(n_iter):
            t0 = time.time()
            with blas_single_thread():
                loo, hyper = _gp_leave_one_out(
                    _masked_signal(corrected, midx), bvals, bvecs_rot * ~is_b0
                )
            correlation = np.ones(N)
            for v in range(N):  # zero outside the mask from the start
                pred[v].reshape(-1)[midx] = loo[v]
                correlation[v] = np.corrcoef(
                    loo[v], corrected[..., v].reshape(-1)[midx]
                )[0, 1]
            del loo
            carried = np.zeros(N, dtype=bool)
            lone_b0 = carried.copy()
            if correct_motion:
                carried = ~(correlation >= min_motion_correlation)
                lone_b0 = is_b0 & (is_b0.sum() == 1)
                carried &= ~lone_b0
                if not np.any(~carried & ~lone_b0):
                    carried[:] = False
            given[...] = np.nan
            t_gp = time.time() - t0
            t1 = time.time()
            round_name = f"Eddy and motion {it + 1}/{n_iter}"
            res = []
            bar = tqdm(total=N, desc=round_name, disable=not verbose)
            for todo in (np.flatnonzero(~carried), np.flatnonzero(carried)):
                if res:
                    fitted = np.array([r[0] for r in res if not lone_b0[r[0]]])
                    motions = {r[0]: r[3] for r in res}
                    for v in todo:
                        given[v] = motions[fitted[np.argmin(np.abs(fitted - v))]]
                if ex is not None:
                    results = ex.map(_correct_volume_in_worker, todo, chunksize=1)
                else:
                    # one BLAS thread per volume, as in the workers; the caller's
                    # setting is restored
                    with blas_single_thread():
                        results = [
                            _correct_volume_in_worker(v, sh=state, ctx=ctx)
                            for v in todo
                        ]
                for result in results:
                    res.append(result)
                    bar.update()
            bar.close()
            upd = 0.0
            affines = np.empty((N, 4, 4))
            eddy_coefs = np.zeros((N, _poly_basis(sh_last, field_model).shape[1]))
            for v, R, mean_u, motion, coef in res:
                affines[v] = affine @ motion @ np.linalg.inv(affine)
                if coef is not None:
                    eddy_coefs[v] = coef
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
        with _CACHE_LOCK:
            _CACHE.clear()
        pred = sc0_d = state = None  # let go of the shared memory before freeing it
        if n_workers > 1:
            _POOL.clear()
            _VOL_CTX.clear()
            _POOL_LOCK.release()
        blocks.release()
    info["hyper"] = hyper
    info["affines"] = affines
    info["motion_carried"] = np.flatnonzero(carried)
    info["eddy_coefs"] = eddy_coefs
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
    b0_plus : ndarray, shape (X, Y, Z), float64
        Mean b0 volume of the PE+ series.
    b0_minus : ndarray, shape (X, Y, Z), float64
        Mean b0 volume of the PE- series.

    See Also
    --------
    eddy_correct_pair : Correct an opposite-PE pair of diffusion series.
    dipy.align.sucor.sucor : Estimate a susceptibility field from a b0 pair.
    """
    bvals_plus, bvals_minus = np.asarray(bvals_plus), np.asarray(bvals_minus)
    thr = float(min(bvals_plus.min(), bvals_minus.min())) + 100.0
    return (
        extract_b0(np.asarray(data_plus), bvals_plus < thr, strategy="mean").astype(
            np.float64, copy=False
        ),
        extract_b0(np.asarray(data_minus), bvals_minus < thr, strategy="mean").astype(
            np.float64, copy=False
        ),
    )


def apply_eddy_correction(
    series, susc_field, pe_axis, affines, eddy_coefs, *, affine=None, mask=None
):
    """Correct a series with the transforms ``eddy_correct_series`` found.

    Each volume goes through its eddy field, rigid motion and the
    susceptibility field in one interpolation, as in
    :func:`eddy_correct_series`. This corrects, for example, the raw series
    with the transforms estimated on its denoised copy.

    Parameters
    ----------
    series : ndarray, shape (X, Y, Z, N)
        Series on the grid the transforms were estimated on.
    susc_field : ndarray, shape (X, Y, Z)
        Displacement along PE in voxels, as given to
        :func:`eddy_correct_series`.
    pe_axis : int
        Phase-encoding axis of the voxel array.
    affines : ndarray, shape (N, 4, 4)
        World transform of each volume, ``info["affines"]`` of
        :func:`eddy_correct_series`.
    eddy_coefs : ndarray, shape (N, k)
        Eddy field coefficients of each volume, ``info["eddy_coefs"]``: 4
        columns for a linear field, 10 for a quadratic one.
    affine : array, shape (4, 4), optional
        Voxel-to-world affine of the series. If None, the identity.
    mask : ndarray of bool, shape (X, Y, Z), optional
        Voxels to return. If None, the whole grid.

    Returns
    -------
    corrected : ndarray, float32
        Corrected series, shape (X, Y, Z, N), or (n_mask, N) with ``mask``.
    """
    series = np.asarray(series)
    shape, n = series.shape[:3], series.shape[-1]
    pe_axis = _S._check_pe_axis(pe_axis)
    affine = np.eye(4) if affine is None else np.asarray(affine, dtype=np.float64)
    eddy_coefs = np.asarray(eddy_coefs, dtype=np.float64)
    models = {4: "linear", 10: "quadratic"}
    if (
        eddy_coefs.ndim != 2
        or eddy_coefs.shape[0] != n
        or (eddy_coefs.shape[1] not in models)
    ):
        raise ValueError(
            f"eddy_coefs must have shape ({n}, 4) or ({n}, 10), not {eddy_coefs.shape}"
        )
    susc, grad = _context_fields({"susc_field": susc_field, "pe_axis": pe_axis})
    sh_last = tuple(np.moveaxis(np.empty(shape, dtype=bool), pe_axis, -1).shape)
    basis = _poly_basis(sh_last, models[eddy_coefs.shape[-1]])
    to_vox = np.linalg.inv(affine)
    out_shape = (int(np.count_nonzero(mask)),) if mask is not None else shape
    corrected = np.empty((*out_shape, n), dtype=np.float32)
    for v in range(n):
        motion = to_vox @ np.asarray(affines[v], dtype=np.float64) @ affine
        eddy = eddy_grad = None
        if np.any(eddy_coefs[v]):
            eddy = np.ascontiguousarray(
                np.moveaxis((basis @ eddy_coefs[v]).reshape(sh_last), -1, pe_axis)
            )
            eddy_grad = np.ascontiguousarray(
                np.gradient(eddy, axis=pe_axis, edge_order=2)
            )
        volume = _joint_resample(
            series[..., v], susc, grad, motion, pe_axis, eddy=eddy, eddy_grad=eddy_grad
        )
        corrected[..., v] = volume if mask is None else volume[mask]
    return corrected


def eddy_correct_pair(
    data_plus,
    data_minus,
    bvals_plus,
    bvecs_plus,
    bvals_minus,
    bvecs_minus,
    field,
    pe_axis,
    *,
    affine=None,
    voxel_size=None,
    minus_affine=None,
    n_iter=2,
    num_processes=None,
    verbose=False,
):
    """Eddy-current, motion and susceptibility correction of an opposite-PE pair.

    Runs :func:`eddy_correct_series` :footcite:p:`Chigurupati2026` on each
    series. The PE- series is corrected with the field in its own frame,
    along the PE axis it was acquired with, and the motion between the two
    acquisitions (``minus_affine``) is part of the same interpolation, so
    both corrected series are on the PE+ grid.

    Parameters
    ----------
    data_plus, data_minus : ndarray, shape (X, Y, Z, N)
        The two raw diffusion series, on the same grid. They may have
        different numbers of volumes.
    bvals_plus : array-like, shape (N_plus,)
        Diffusion b-values of ``data_plus``.
    bvecs_plus : array-like, shape (3, N_plus) or (N_plus, 3)
        Gradient directions of ``data_plus``, in the convention of ``.bvec``
        files (see :func:`eddy_correct_series`).
    bvals_minus : array-like, shape (N_minus,)
        Diffusion b-values of ``data_minus``.
    bvecs_minus : array-like, shape (3, N_minus) or (N_minus, 3)
        Gradient directions of ``data_minus``, in the convention of ``.bvec``
        files.
    field : ndarray, shape (X, Y, Z)
        Susceptibility field on the PE+ grid, from
        :func:`dipy.align.sucor.sucor`. The PE- series gets its negative.
    pe_axis : int
        Phase-encoding axis of the voxel array.
    affine : array, shape (4, 4), optional
        Voxel-to-world affine of the PE+ series. If None, voxels of
        ``voxel_size`` along the world axes.
    voxel_size : sequence of 3 floats, optional
        Voxel sizes in mm that :func:`dipy.align.sucor.sucor` was called
        with. If None, those of ``affine``, or 1 mm when that is None too.
    minus_affine : array, shape (4, 4), optional
        Rigid motion between the two acquisitions: ``info["minus_affine"]``
        of the :func:`dipy.align.sucor.sucor` call. None if there is none.
    n_iter : int, optional
        Number of prediction and correction rounds.
    num_processes : int, optional
        Worker processes, one volume each. If None, as many as there are
        usable CPUs.
    verbose : bool, optional
        Show a progress bar that counts the volumes of every round, and log a
        summary of each round.

    Returns
    -------
    corrected_plus, corrected_minus : ndarray, float32
        The two corrected series, both on the PE+ grid.
    bvecs_plus_rot, bvecs_minus_rot : ndarray, shape (3, N)
        Their gradient directions, rotated for the motion of each volume
        and, for the PE- series, for the motion between the acquisitions.

    See Also
    --------
    eddy_correct_series : Correct a single diffusion series given a field.
    mean_b0_pair : Compute mean b0 volumes for an opposite-PE pair.
    dipy.align.sucor.sucor : Estimate the susceptibility displacement field.

    References
    ----------
    .. footbibliography::
    """
    plus_full, minus_full = np.asarray(data_plus), np.asarray(data_minus)
    field = np.asarray(field)
    pe_axis = _S._check_pe_axis(pe_axis)
    if affine is None:
        voxel_size = (1.0, 1.0, 1.0) if voxel_size is None else voxel_size
        affine = np.diag([float(v) for v in voxel_size] + [1.0])
    else:
        affine = np.asarray(affine, dtype=np.float64)
        if voxel_size is None:
            voxel_size = np.linalg.norm(affine[:3, :3], axis=0)
    field_minus, prealign = field, None
    if minus_affine is not None:
        # as ``sucor`` corrects the PE- image: the field in that series' frame
        A = np.asarray(minus_affine, dtype=np.float64)
        prealign = _S._voxel_affine(A, voxel_size)
        field_minus = _S._field_in_moving_frame(field, A, voxel_size)
        field_minus, _ = _S._project_pe_bound(field_minus, pe_axis)
    kw = {
        "affine": affine,
        "n_iter": n_iter,
        "num_processes": num_processes,
        "correct_motion": True,
        "verbose": verbose,
    }
    if verbose:
        logger.info(f"PE+ series, {plus_full.shape[-1]} volumes")
    plus_ec, rot_plus, _ = eddy_correct_series(
        plus_full, bvals_plus, bvecs_plus, field, pe_axis, **kw
    )
    if verbose:
        logger.info(f"PE- series, {minus_full.shape[-1]} volumes")
    minus_ec, rot_minus, _ = eddy_correct_series(
        minus_full,
        bvals_minus,
        bvecs_minus,
        -np.asarray(field_minus),
        pe_axis,
        prealign=prealign,
        **kw,
    )
    return plus_ec, minus_ec, rot_plus, rot_minus
