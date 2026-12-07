# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False

"""Multithreaded local PCA denoising kernel used by ``genpca``."""

from cython.parallel cimport prange, threadid
from libc.math cimport sqrt
from libc.stdint cimport uintptr_t
from libc.stdlib cimport free, malloc

import numpy as np

cimport numpy as cnp
from scipy.linalg.cython_blas cimport dgemm, dsyrk, sgemm, ssyrk
from scipy.linalg.cython_lapack cimport (
    dlarfg,
    dorm2r,
    dstein,
    dsterf,
    dsyevd,
    slarfg,
    sorm2r,
    sstein,
    ssterf,
    ssyevd,
)

from dipy.utils.omp import determine_num_threads
from dipy.utils.omp cimport restore_default_num_threads, set_num_threads

cnp.import_array()

ctypedef fused floating:
    float
    double


cdef struct Geometry:
    int nx
    int ny
    int nz
    int dim
    int px
    int py
    int pz
    int n
    int m
    bint gram
    bint has_sigma
    double tau2


cdef inline void _syrk(bint gram, int n, int dim, int m, floating *xc,
                       floating *a) noexcept nogil:
    cdef char uplo = b"L"
    cdef char trans
    cdef int k
    cdef floating alpha = 1.0 / n
    cdef floating beta = 0.0
    if gram:
        trans = b"N"
        k = dim
    else:
        trans = b"T"
        k = n
    if floating is float:
        ssyrk(&uplo, &trans, &m, &k, &alpha, xc, &n, &beta, a, &m)
    else:
        dsyrk(&uplo, &trans, &m, &k, &alpha, xc, &n, &beta, a, &m)


cdef inline void _gemm(char transa, char transb, int m, int n, int k,
                       floating *a, int lda, floating *b, int ldb,
                       floating *c, int ldc) noexcept nogil:
    cdef floating alpha = 1.0
    cdef floating beta = 0.0
    if floating is float:
        sgemm(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta,
              c, &ldc)
    else:
        dgemm(&transa, &transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta,
              c, &ldc)


cdef inline void _tridiag(int m, floating *a, floating *d, floating *e,
                          floating *tau) noexcept nogil:
    """Reduce the lower triangle of ``a`` to tridiagonal form.

    Same algorithm, outputs and reflector storage as LAPACK ``sytd2`` with
    ``uplo="L"``, so ``sterf``, ``stein`` and ``orm2r`` apply unchanged. The
    symmetric matrix-vector product and rank-2 update are done in place
    instead of with ``symv`` / ``syr2``: OpenBLAS takes a process-wide lock
    in ``symv`` to get a scratch buffer, which serialises the OpenMP workers.
    ``tau`` doubles as scratch for ``w``, as in LAPACK.
    """
    cdef int i, r, c, nl
    cdef int one = 1
    cdef floating taui, alpha, vc, wc, t
    cdef floating *v
    cdef floating *b
    cdef floating *w
    for i in range(m - 1):
        nl = m - 1 - i
        v = a + (i + 1) + i * m
        if floating is float:
            slarfg(&nl, v, v + 1 if nl > 1 else v, &one, &taui)
        else:
            dlarfg(&nl, v, v + 1 if nl > 1 else v, &one, &taui)
        e[i] = v[0]
        if taui != 0:
            v[0] = 1
            b = a + (i + 1) + (i + 1) * m
            w = tau + i
            for r in range(nl):
                w[r] = 0
            for c in range(nl):
                vc = v[c]
                t = 0
                w[c] += b[c + c * m] * vc
                for r in range(c + 1, nl):
                    w[r] += b[r + c * m] * vc
                    t += b[r + c * m] * v[r]
                w[c] += t
            t = 0
            for r in range(nl):
                w[r] *= taui
                t += w[r] * v[r]
            alpha = -0.5 * taui * t
            for r in range(nl):
                w[r] += alpha * v[r]
            for c in range(nl):
                vc = v[c]
                wc = w[c]
                for r in range(c, nl):
                    b[r + c * m] -= v[r] * wc + w[r] * vc
            v[0] = e[i]
        d[i] = a[i + i * m]
        tau[i] = taui
    d[m - 1] = a[(m - 1) + (m - 1) * m]


cdef inline int _sterf(int m, floating *d, floating *e) noexcept nogil:
    cdef int info = 0
    if floating is float:
        ssterf(&m, d, e, &info)
    else:
        dsterf(&m, d, e, &info)
    return info


cdef inline int _stein(int m, int k, floating *d, floating *e, floating *w,
                       floating *z, floating *work, int *iwork) noexcept nogil:
    cdef int *iblock = iwork
    cdef int *isplit = iwork + m
    cdef int *ifail = iwork + 2 * m
    cdef int *iw = iwork + 3 * m
    cdef int info = 0
    cdef int q
    for q in range(k):
        iblock[q] = 1
    isplit[0] = m
    if floating is float:
        sstein(&m, d, e, &k, w, iblock, isplit, z, &m, work, iw, ifail, &info)
    else:
        dstein(&m, d, e, &k, w, iblock, isplit, z, &m, work, iw, ifail, &info)
    return info


cdef inline int _syevd(int m, floating *a, floating *w, floating *work,
                       int lwork, int *iwork, int liwork) noexcept nogil:
    cdef char jobz = b"V"
    cdef char uplo = b"L"
    cdef int info = 0
    if floating is float:
        ssyevd(&jobz, &uplo, &m, a, &m, w, work, &lwork, iwork, &liwork,
               &info)
    else:
        dsyevd(&jobz, &uplo, &m, a, &m, w, work, &lwork, iwork, &liwork,
               &info)
    return info


cdef inline int _ormtr(int m, int ncols, floating *a, floating *tau,
                       floating *c, floating *work, int lwork) noexcept nogil:
    # Same as ``ormtr(side="L", uplo="L", trans="N")``, unblocked: the
    # blocked path goes through level-3 BLAS, and each call takes the
    # OpenBLAS global buffer lock, which serialises the OpenMP workers.
    cdef char side = b"L"
    cdef char trans = b"N"
    cdef int mq = m - 1
    cdef int info = 0
    if mq < 1:
        return 0
    if floating is float:
        sorm2r(&side, &trans, &mq, &ncols, &mq, a + 1, &m, tau, c + 1, &m,
               work, &info)
    else:
        dorm2r(&side, &trans, &mq, &ncols, &mq, a + 1, &m, tau, c + 1, &m,
               work, &info)
    return info


cdef inline double _nonneg(double x) noexcept nogil:
    return x if x > 0 else 0.0


cdef double _classify(floating *eigvals, int m, int n,
                      int *ncomps) noexcept nogil:
    """Noise variance from ascending eigenvalues, see ``pca_classifier``.

    Needs ``m >= 1`` and ``n >= 2``.
    """
    cdef int start = m - (n - 1) if m > n - 1 else 0
    cdef floating *L = eigvals + start
    cdef int mt = m - start
    cdef int c
    cdef double s = 0.0
    cdef double r
    cdef double l0 = _nonneg(L[0]) if mt > 0 else 0.0
    for c in range(mt):
        s += _nonneg(L[c])
    c = mt - 1
    while c > 0:
        r = _nonneg(L[c]) - l0 - 4.0 * sqrt((c + 1.0) / n) * s / (c + 1.0)
        if not r > 0:
            break
        s = _nonneg(s - _nonneg(L[c]))
        c -= 1
    ncomps[0] = c + 1
    return s / (c + 1.0)


def pca_classifier(L, nvoxels):
    """Classify the PCA eigenvalues related to noise and estimate its variance.

    The eigenvalues are those of a positive semi-definite matrix, so negative
    values are round-off and treated as zeros.

    Parameters
    ----------
    L : array (n,)
        Array containing the PCA eigenvalues in ascending order.
    nvoxels : int
        Number of voxels used to compute L. Must be at least 2.

    Returns
    -------
    var : float
        Estimation of the noise variance.
    ncomps : int
        Number of eigenvalues related to noise.

    Raises
    ------
    ValueError
        If ``L`` is empty or ``nvoxels`` is below 2.

    Notes
    -----
    This is based on the algorithm described in :footcite:p:`Veraart2016c`.
    The stopping condition uses the variance of equation (12), not
    equation (11), and the eigenvalues are in ascending order.

    References
    ----------
    .. footbibliography::
    """
    cdef double[::1] eig = np.ascontiguousarray(L, dtype=np.float64)
    cdef int ncomps = 0
    cdef double var
    if eig.shape[0] == 0:
        raise ValueError("At least one eigenvalue is required.")
    if nvoxels < 2:
        raise ValueError(f"nvoxels must be at least 2, got {nvoxels}.")
    var = _classify(&eig[0], <int>eig.shape[0], <int>nvoxels, &ncomps)
    return var, ncomps


cdef void _denoise_voxel(floating *arr, Geometry *g, int i, int j, int k,
                         double sigma2, floating *ws, int *iws, int lwork,
                         floating *theta, floating *thetax,
                         floating *var_acc) noexcept nogil:
    cdef int n = g.n
    cdef int dim = g.dim
    cdef int m = g.m
    cdef floating *xc = ws
    cdef floating *a = xc + n * dim
    cdef floating *mean = a + m * m
    cdef floating *d = mean + dim
    cdef floating *e = d + m
    cdef floating *tau = e + m
    cdef floating *ev = tau + m
    cdef floating *e2 = ev + m
    cdef floating *w = e2 + m
    cdef floating *z = w + m
    cdef floating *tmp = z + m * m
    cdef floating *xest = tmp + n * dim
    cdef floating *work = xest + n * dim
    cdef int *iwork = iws
    cdef int a0, b0, c0, s, q, row, kept, nkeep, info, ncomp
    cdef floating *vecs = z
    cdef Py_ssize_t base
    cdef double this_var, tau_thr, th, acc

    s = 0
    for a0 in range(i - g.px, i + g.px + 1):
        for b0 in range(j - g.py, j + g.py + 1):
            for c0 in range(k - g.pz, k + g.pz + 1):
                base = ((<Py_ssize_t>a0 * g.ny + b0) * g.nz + c0) * dim
                for q in range(dim):
                    xc[s + q * n] = arr[base + q]
                s += 1

    for q in range(dim):
        acc = 0
        for s in range(n):
            acc += xc[s + q * n]
        mean[q] = <floating>(acc / n)
        for s in range(n):
            xc[s + q * n] = xc[s + q * n] - mean[q]

    _syrk(g.gram, n, dim, m, xc, a)
    _tridiag(m, a, d, e, tau)
    for q in range(m):
        ev[q] = d[q]
        e2[q] = e[q]
    _sterf(m, ev, e2)
    for q in range(m):
        # The matrix is positive semi-definite: negative eigenvalues are
        # round-off.
        if ev[q] < 0:
            ev[q] = 0

    if g.has_sigma:
        this_var = sigma2
    else:
        this_var = _classify(ev, m, n, &ncomp)
    tau_thr = g.tau2 * this_var

    kept = 0
    for q in range(m):
        if not ev[q] < tau_thr:
            kept += 1
    nkeep = kept
    if g.gram and not (0 < tau_thr):
        # The covariance has dim - n extra null eigenvalues, kept by genpca
        # whenever 0 is not below the threshold.
        nkeep = kept + dim - m

    if kept == m:
        for q in range(n * dim):
            xest[q] = xc[q]
    elif kept == 0:
        for q in range(n * dim):
            xest[q] = 0
    else:
        info = _stein(m, kept, d, e, ev + m - kept, z, work, iwork)
        if info == 0:
            _ormtr(m, kept, a, tau, z, work, lwork)
        else:
            # Inverse iteration can fail to converge on tight clusters; fall
            # back to a full divide-and-conquer solve.
            _syrk(g.gram, n, dim, m, xc, a)
            _syevd(m, a, w, work, lwork, iwork, 12 * m)
            vecs = a + (m - kept) * m
        if g.gram:
            _gemm(c"T", c"N", kept, dim, n, vecs, m, xc, n, tmp, kept)
            _gemm(c"N", c"N", n, dim, kept, vecs, m, tmp, kept, xest, n)
        else:
            _gemm(c"N", c"N", n, kept, dim, xc, n, vecs, m, tmp, n)
            _gemm(c"N", c"T", n, dim, kept, tmp, n, vecs, m, xest, n)

    th = 1.0 / (1.0 + nkeep)
    s = 0
    for a0 in range(i - g.px, i + g.px + 1):
        for b0 in range(j - g.py, j + g.py + 1):
            for c0 in range(k - g.pz, k + g.pz + 1):
                row = (a0 * g.ny + b0) * g.nz + c0
                theta[row] += <floating>th
                if var_acc != NULL:
                    var_acc[row] += <floating>(this_var * th)
                base = <Py_ssize_t>row * dim
                for q in range(dim):
                    thetax[base + q] += <floating>(
                        (xest[s + q * n] + mean[q]) * th)
                s += 1


cdef void _run(floating[:, :, :, ::1] arr, cnp.uint8_t[:, :, ::1] mask,
               double[:, :, ::1] sigma2, Geometry g, int num_threads,
               floating[:, :, ::1] theta, floating[:, :, :, ::1] thetax,
               floating *var_acc):
    cdef int n = g.n
    cdef int m = g.m
    # Large enough for syevd; orm2r (m) and stein (5 * m) need less.
    cdef int lwork = 1 + 6 * m + 2 * m * m
    cdef Py_ssize_t wsize = (3 * n * g.dim + 2 * m * m + g.dim + 7 * m
                             + lwork)
    cdef Py_ssize_t iwsize = 12 * m
    cdef int bx = 2 * g.px if g.px > 0 else 1
    cdef int by = 2 * g.py if g.py > 0 else 1
    cdef int ci0 = g.px
    cdef int cj0 = g.py
    cdef int ni = g.nx - 2 * g.px
    cdef int nj = g.ny - 2 * g.py
    cdef int nbi = (ni + bx - 1) // bx
    cdef int nbj = (nj + by - 1) // by
    cdef int color, pi, pj, nci, ncj, b, tid, bi, bj, i, j, k
    cdef int i_end, j_end
    cdef bint use_sigma = g.has_sigma
    cdef floating *ws
    cdef void *ws_raw
    cdef int *iws = <int*>malloc(num_threads * iwsize * sizeof(int))
    # Every thread workspace starts on a 64-byte boundary. Some BLAS builds
    # (seen with Accelerate in single precision) round differently with the
    # buffer alignment, which made the output depend on thread scheduling.
    wsize = (wsize + 15) // 16 * 16
    ws_raw = malloc(num_threads * wsize * sizeof(floating) + 64)
    if ws_raw == NULL or iws == NULL:
        free(ws_raw)
        free(iws)
        raise MemoryError()
    ws = <floating*>((<uintptr_t>ws_raw + 63) & ~(<uintptr_t>63))

    with nogil:
        # Same-colour blocks are 2 * patch_radius apart, so the patches of
        # concurrently processed voxels never overlap and accumulation is
        # race-free and independent of the number of threads.
        for color in range(4):
            pi = color // 2
            pj = color % 2
            nci = (nbi - pi + 1) // 2
            ncj = (nbj - pj + 1) // 2
            for b in prange(nci * ncj, schedule="dynamic",
                            num_threads=num_threads):
                tid = threadid()
                bi = 2 * (b // ncj) + pi
                bj = 2 * (b % ncj) + pj
                i_end = ci0 + (bi + 1) * bx
                if i_end > ci0 + ni:
                    i_end = ci0 + ni
                j_end = cj0 + (bj + 1) * by
                if j_end > cj0 + nj:
                    j_end = cj0 + nj
                for i in range(ci0 + bi * bx, i_end):
                    for j in range(cj0 + bj * by, j_end):
                        for k in range(g.pz, g.nz - g.pz):
                            if not mask[i, j, k]:
                                continue
                            _denoise_voxel(
                                &arr[0, 0, 0, 0], &g, i, j, k,
                                sigma2[i, j, k] if use_sigma else 0.0,
                                ws + tid * wsize, iws + tid * iwsize, lwork,
                                &theta[0, 0, 0], &thetax[0, 0, 0, 0],
                                var_acc)
    free(ws_raw)
    free(iws)


def local_pca_denoise(arr, mask, patch_radius, tau_factor, *, sigma2=None,
                      return_var=False, num_threads=None):
    """Accumulate local PCA patch estimates with an OpenMP kernel.

    Parameters
    ----------
    arr : ndarray (X, Y, Z, N)
        Real-valued C-contiguous float32 or float64 data.
    mask : ndarray (X, Y, Z)
        Boolean mask of the patch centers to process.
    patch_radius : ndarray (3,)
        Patch radius along each spatial axis.
    tau_factor : float
        Eigenvalue threshold factor.
    sigma2 : ndarray (X, Y, Z), optional
        Known noise variance. If None, it is estimated from the eigenvalues
        with random matrix theory.
    return_var : bool, optional
        If True, also accumulate the estimated noise variance.
    num_threads : int, optional
        Number of OpenMP threads. See
        :func:`dipy.utils.omp.determine_num_threads`.

    Returns
    -------
    theta : ndarray (X, Y, Z)
        Sum of the patch weights covering each voxel.
    thetax : ndarray (X, Y, Z, N)
        Weighted sum of the patch estimates covering each voxel.
    var_acc : ndarray (X, Y, Z) or None
        Weighted sum of the noise variances, if ``return_var``.
    """
    cdef Geometry g
    cdef double[:, :, ::1] s2
    cdef cnp.ndarray var_acc = None
    dtype = arr.dtype
    g.nx, g.ny, g.nz, g.dim = arr.shape
    g.px, g.py, g.pz = (int(p) for p in patch_radius)
    g.n = (2 * g.px + 1) * (2 * g.py + 1) * (2 * g.pz + 1)
    g.gram = g.n < g.dim
    g.m = g.n if g.gram else g.dim
    g.has_sigma = sigma2 is not None
    g.tau2 = float(tau_factor) ** 2
    if g.has_sigma:
        s2 = np.ascontiguousarray(sigma2, dtype=np.float64)
    else:
        s2 = np.zeros((1, 1, 1))
    mask = np.ascontiguousarray(mask, dtype=bool).view(np.uint8)
    theta = np.zeros(arr.shape[:3], dtype=dtype)
    thetax = np.zeros(arr.shape, dtype=dtype)
    if return_var:
        var_acc = np.zeros(arr.shape[:3], dtype=dtype)

    threads_to_use = determine_num_threads(num_threads)
    set_num_threads(threads_to_use)
    try:
        if dtype == np.float32:
            _run[float](arr, mask, s2, g, threads_to_use, theta, thetax,
                        <float*>cnp.PyArray_DATA(var_acc)
                        if return_var else NULL)
        else:
            _run[double](arr, mask, s2, g, threads_to_use, theta, thetax,
                         <double*>cnp.PyArray_DATA(var_acc)
                         if return_var else NULL)
    finally:
        if num_threads is not None:
            restore_default_num_threads()
    return theta, thetax, var_acc
