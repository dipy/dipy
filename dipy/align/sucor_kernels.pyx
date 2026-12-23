# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
"""Line kernels for SUCOR's transport, fluid refinement and eddy correction.

Every kernel works on PE lines: rows of a C-contiguous (N, n) array, PE last.
The lines are independent and the kernels release the GIL, so the caller runs
blocks of lines in threads; nothing a line computes depends on the blocks.
Sums over lines are returned per line and added up by the caller, in a fixed
order.

The kernels index without bounds checks, so each one checks the shapes of its
arguments first and raises ``ValueError`` if they do not fit.
"""

from libc.math cimport fabs, floor
from libc.stdlib cimport free, malloc

ctypedef fused real:
    float
    double


cdef int _require(bint ok, str what) except -1:
    """Raise ``ValueError(what)`` unless ``ok``."""
    if not ok:
        raise ValueError(what)
    return 0


def cdf_lines(const real[:, ::1] img, real[:, ::1] cdf):
    """Cumulative sums of the non-negative part of each line.

    Parameters
    ----------
    img : array, shape (N, n)
        Lines.
    cdf : array, shape (N, n + 1)
        Output: ``cdf[i, k]`` is the sum of ``max(img[i, :k], 0)``. The sum
        is accumulated in double precision.
    """
    cdef Py_ssize_t i, k, N = img.shape[0], n = img.shape[1]
    cdef double acc
    cdef real v
    _require(cdf.shape[0] == N and cdf.shape[1] == n + 1,
             "cdf must have shape (N, n + 1)")
    with nogil:
        for i in range(N):
            acc = 0
            cdf[i, 0] = 0
            for k in range(n):
                v = img[i, k]
                if v > 0:
                    acc += v
                cdf[i, k + 1] = <real> acc


def inverse_cdf_lines(const double[:, ::1] cdf, const double[:, ::1] masses,
                      double[:, ::1] out, double eps):
    """Invert each CDF independently on the unit-spaced voxel edges.

    Map zero and total mass to the first and last edges of the signal.
    Interior ties use the right edge of the plateau.

    Parameters
    ----------
    cdf : array, shape (N, n + 1)
        Cumulative masses at voxel edges, starting at zero.
    masses : array, shape (N, n + 1)
        Query CDF normalized to the same total mass per line.
    out : array, shape (N, n + 1)
        Output coordinates, with the first edge at -0.5.
    eps : float
        Denominator floor on flat segments.
    """
    cdef Py_ssize_t i, j, k, left, N = cdf.shape[0], n = cdf.shape[1] - 1
    cdef double mass, total, width
    _require(n >= 1 and masses.shape[0] == N and masses.shape[1] == n + 1
             and out.shape[0] == N and out.shape[1] == n + 1,
             "incompatible inverse CDF shapes")
    with nogil:
        for i in range(N):
            left = 0
            total = cdf[i, n]
            for j in range(n + 1):
                mass = masses[i, j]
                # The two totals agree by construction but can round apart.
                if mass == masses[i, n] or mass >= total:
                    break
                while left < n - 1 and cdf[i, left + 1] <= mass:
                    left += 1
                width = max(cdf[i, left + 1] - cdf[i, left], eps)
                out[i, j] = left - 0.5 + (mass - cdf[i, left]) / width
            while left < n and cdf[i, left] < total:
                left += 1
            for k in range(j, n + 1):
                out[i, k] = left - 0.5


cdef inline real _edge_displacement(const real* u, Py_ssize_t e,
                                    Py_ssize_t n) noexcept nogil:
    """Displacement at voxel edge ``e`` (``0 <= e <= n``) from voxel centers.

    Interior edges average the two voxels they separate. The two field-of-view
    end edges copy the adjacent interior edge when ``n > 2`` (canceling the
    alternating checkerboard component along a line); for ``n <= 2`` they take
    the end voxel's displacement.
    """
    if e == 0:
        return (u[0] + u[1]) * <real> 0.5 if n > 2 else u[0]
    if e == n:
        return (u[n - 2] + u[n - 1]) * <real> 0.5 if n > 2 else u[n - 1]
    return (u[e - 1] + u[e]) * <real> 0.5


cdef inline real _sample_cdf_edge(const real* cdf, Py_ssize_t e, real disp,
                                  Py_ssize_t n, real* slope_out, real* w_out,
                                  Py_ssize_t* il_out) noexcept nogil:
    """Linearly sample ``cdf`` at the mapped voxel edge ``e - 0.5 + disp``.

    The voxel edge left of the mapped edge ``me`` is ``floor(me)`` or one
    more, decided by comparing ``me`` with ``floor(me) + 0.5``, which is
    exact. (``floor(me + 0.5)`` is not: in float32 it lands on the wrong side
    for edges on the grid, which is everywhere the displacement is zero.)
    Optionally writes the local CDF slope (0 where the mapped edge left the
    field of view), interpolation weight, and left voxel-edge index.
    """
    cdef real raw = (e - <real> 0.5) + disp
    cdef real lo = -0.5, hi = n - 0.5, top = <real> (n - 1)
    cdef real me = raw
    cdef real f, w, cl, slope
    cdef Py_ssize_t il
    if me < lo:
        me = lo
    if me > hi:
        me = hi
    f = <real> floor(me)
    if me > f + <real> 0.5:
        f = f + 1
    if f < 0:
        f = 0
    if f > top:
        f = top
    il = <Py_ssize_t> f
    w = me - (f - <real> 0.5)
    cl = cdf[il]
    slope = cdf[il + 1] - cl
    if slope_out != NULL:
        slope_out[0] = slope if raw == me else 0
    if w_out != NULL:
        w_out[0] = w
        il_out[0] = il
    return w * slope + cl


cdef inline void _arm(const real* cdf, const real* ue, real sign, Py_ssize_t n,
                      real* cm, real* sm, real* w_out,
                      Py_ssize_t* il_out) noexcept nogil:
    """One arm of a line. ``cm[e]``: the CDF at the mapped edge
    ``e - 0.5 + sign * ue[e]``, linear between voxel edges. ``sm[e]``: the
    CDF's slope there, 0 where the mapped edge left the field of view.
    ``w_out``, ``il_out`` (or NULL): the interpolation weight and the index of
    the voxel edge on the left."""
    cdef Py_ssize_t e
    if w_out != NULL:
        for e in range(n + 1):
            cm[e] = _sample_cdf_edge(
                cdf, e, sign * ue[e], n, &sm[e], &w_out[e], &il_out[e]
            )
    else:
        for e in range(n + 1):
            cm[e] = _sample_cdf_edge(
                cdf, e, sign * ue[e], n, &sm[e], <real*> NULL, NULL
            )


cdef inline double _line(const real* cdf_a, const real* cdf_b, const real* u,
                         real* g, Py_ssize_t n, real g0, real* ue, real* cma,
                         real* cmb, real* sa, real* sb, real* w_b,
                         Py_ssize_t* il_b) noexcept nogil:
    """Sum of squared differences of the two corrected lines and, in ``g``,
    ``g0`` times its gradient in the displacements ``u``.

    ``ue`` ... ``sb``: scratch of n + 1 values each. On return ``cmb[e]``
    holds the gradient in the PE- arm's CDF value at mapped edge ``e``, with
    the sign flipped, and ``w_b``, ``il_b`` (if not NULL) say where that
    edge is."""
    cdef Py_ssize_t e, k
    cdef real da, db, res, per, ga, gb, prev_a = 0, prev_b = 0, gcb, v
    cdef double ssd = 0

    for e in range(n + 1):
        ue[e] = _edge_displacement(u, e, n)

    _arm(cdf_a, ue, 1, n, cma, sa, NULL, NULL)
    _arm(cdf_b, ue, -1, n, cmb, sb, w_b, il_b)

    # From here ``ue`` holds the gradient in the edge displacements.
    for e in range(n + 1):
        if e < n:
            da = cma[e + 1] - cma[e]
            db = cmb[e + 1] - cmb[e]
            res = fabs(da) - fabs(db)
            ssd += (<double> res) * res
            per = (res * 2) * g0
            ga = per if da > 0 else (-per if da < 0 else 0)
            gb = per if db > 0 else (-per if db < 0 else 0)
        else:
            ga = 0
            gb = 0
        gcb = prev_b - gb
        ue[e] = (prev_a - ga) * sa[e] + gcb * sb[e]
        cmb[e] = gcb
        prev_a = ga
        prev_b = gb

    if n > 2:  # adjoint of the two copied end edges
        ue[1] = ue[1] + ue[0]
        ue[n - 1] = ue[n - 1] + ue[n]
    for k in range(n):
        v = 0
        if k <= n - 2:
            v = ue[k + 1] * <real> 0.5
        if k >= 1:
            v = v + ue[k] * <real> 0.5
        g[k] = v
    if n <= 2:
        g[0] = g[0] + ue[0]
        g[n - 1] = g[n - 1] + ue[n]
    return ssd


def ssd_grad(const real[:, ::1] cdf_a, const real[:, ::1] cdf_b, const real[:, ::1] u,
             real[:, ::1] g, double[::1] line_ssd, double den):
    """Squared differences of the two corrected images and their gradient.

    The PE+ lines are pulled back at ``x + u`` and the PE- lines at
    ``x - u`` (sum-conserving, from their CDFs).

    Parameters
    ----------
    cdf_a, cdf_b : array, shape (N, n + 1)
        CDFs of the PE+ and PE- lines (``cdf_lines``).
    u : array, shape (N, n)
        Displacement of each voxel, in voxels.
    g : array, shape (N, n)
        Output: gradient in ``u`` of the sum of squared differences divided
        by ``den``.
    line_ssd : array, shape (N,)
        Output: sum of squared differences of each line.
    den : float
        Normalization of the gradient.
    """
    cdef Py_ssize_t i, N = u.shape[0], n = u.shape[1], m = n + 1
    cdef real g0 = <real> (1.0 / den)
    cdef real* buf
    _require(n >= 1 and cdf_a.shape[0] == N and cdf_a.shape[1] == m
             and cdf_b.shape[0] == N and cdf_b.shape[1] == m,
             "the CDFs must have shape (N, n + 1)")
    _require(g.shape[0] == N and g.shape[1] == n and line_ssd.shape[0] == N,
             "g must have shape (N, n) and line_ssd (N,)")
    buf = <real*> malloc(5 * m * sizeof(real))
    if buf == NULL:
        raise MemoryError()
    with nogil:
        for i in range(N):
            line_ssd[i] = _line(&cdf_a[i, 0], &cdf_b[i, 0], &u[i, 0], &g[i, 0],
                                n, g0, buf, buf + m, buf + 2 * m, buf + 3 * m,
                                buf + 4 * m, NULL, NULL)
    free(buf)


def ssd_grad_motion(const real[:, ::1] cdf_a, const real[:, ::1] u,
                    const real[:, :, ::1] vol,
                    const double[:, ::1] rot, const double[::1] shift,
                    const double[::1] spacing, const double[::1] step,
                    const double[::1] origin,
                    int pe, Py_ssize_t first, Py_ssize_t n_cross,
                    real[:, ::1] g, double[::1] line_ssd,
                    double[:, ::1] line_motion, double den):
    """``ssd_grad`` with the PE- image sampled from a rigidly moved volume.

    The voxel with index ``i`` of the level's grid lies at the point
    ``x = i * step + origin`` (mm). The PE- image there is ``vol`` at the
    voxel coordinates ``(rot @ x + shift) / spacing``, trilinear, zero
    outside.

    Parameters
    ----------
    cdf_a : array, shape (N, n + 1)
        CDF of the PE+ lines.
    u : array, shape (N, n)
        Displacement of each voxel, in voxels.
    vol : array, shape (X, Y, Z)
        PE- volume, original orientation.
    rot : array, shape (3, 3)
        Rotation.
    shift : array, shape (3,)
        Translation, in mm.
    spacing : array, shape (3,)
        Voxel size of ``vol``, in mm.
    step, origin : array, shape (3,)
        Voxel size and first voxel center of the level's grid, in mm.
    pe : int
        PE axis of the original orientation.
    first : int
        Index, among all the lines of the level, of the first line given.
    n_cross : int
        Length of the second cross-PE axis of the level's grid: line
        ``i`` of the level has the cross-PE indices
        ``(i // n_cross, i % n_cross)``.
    g : array, shape (N, n)
        Output: gradient in ``u`` of the sum of squared differences divided
        by ``den``.
    line_ssd : array, shape (N,)
        Output: sum of squared differences of each line.
    line_motion : array, shape (N, 12)
        Output, per line, the gradient of the same in ``shift`` (3 values)
        and in ``rot`` (9 values, row by row).
    den : float
        Normalization of the gradients.
    """
    cdef Py_ssize_t i, k, d, e, il, od, N = u.shape[0], n = u.shape[1]
    cdef Py_ssize_t m = n + 1
    cdef Py_ssize_t X = vol.shape[0], Y = vol.shape[1], Z = vol.shape[2]
    cdef Py_ssize_t a0, a1, a2, c0, c1, ia, ib, ic, da, db, dc
    cdef Py_ssize_t ax0 = 1 if pe == 0 else 0
    cdef real g0 = <real> (1.0 / den)
    cdef double acc, val, d0, d1, d2, w0, w1, w2, v, gb
    cdef double x[3]
    cdef double j[3]
    cdef double t[3]
    cdef real* buf
    cdef Py_ssize_t* ilb
    cdef double* xs
    cdef real* b
    cdef real* cdfb
    cdef real* wb
    cdef double* dj
    cdef double* gcdf
    cdef double* gm
    _require(0 <= pe <= 2, "pe must be 0, 1 or 2")
    _require(n >= 1 and n_cross >= 1 and first >= 0,
             "n and n_cross must be at least 1, and first at least 0")
    _require(cdf_a.shape[0] == N and cdf_a.shape[1] == m,
             "cdf_a must have shape (N, n + 1)")
    _require(g.shape[0] == N and g.shape[1] == n and line_ssd.shape[0] == N
             and line_motion.shape[0] == N and line_motion.shape[1] == 12,
             "g must have shape (N, n), line_ssd (N,) and line_motion (N, 12)")
    _require(rot.shape[0] == 3 and rot.shape[1] == 3 and shift.shape[0] == 3
             and spacing.shape[0] == 3 and step.shape[0] == 3
             and origin.shape[0] == 3,
             "rot must have shape (3, 3); shift, spacing, step and origin (3,)")
    buf = <real*> malloc((8 * m) * sizeof(real))
    ilb = <Py_ssize_t*> malloc(m * sizeof(Py_ssize_t))
    xs = <double*> malloc((6 * n + m) * sizeof(double))
    if buf == NULL or ilb == NULL or xs == NULL:
        free(buf)
        free(ilb)
        free(xs)
        raise MemoryError()
    b = buf + 5 * m
    cdfb = buf + 6 * m
    wb = buf + 7 * m
    dj = xs + 3 * n
    gcdf = xs + 6 * n
    with nogil:
        for i in range(N):
            c0 = (first + i) // n_cross
            c1 = (first + i) % n_cross
            # the PE- line: the moved volume at the line's voxels
            acc = 0
            cdfb[0] = 0
            for k in range(n):
                for d in range(3):
                    od = k if d == pe else (c0 if d == ax0 else c1)
                    x[d] = od * step[d] + origin[d]
                    xs[3 * k + d] = x[d]
                for d in range(3):
                    j[d] = (rot[d, 0] * x[0] + rot[d, 1] * x[1]
                            + rot[d, 2] * x[2] + shift[d]) / spacing[d]
                    t[d] = floor(j[d])
                a0 = <Py_ssize_t> t[0]
                a1 = <Py_ssize_t> t[1]
                a2 = <Py_ssize_t> t[2]
                for d in range(3):
                    t[d] = j[d] - t[d]
                val = 0
                d0 = 0
                d1 = 0
                d2 = 0
                for da in range(2):
                    ia = a0 + da
                    if ia < 0 or ia >= X:
                        continue
                    w0 = t[0] if da else 1 - t[0]
                    for db in range(2):
                        ib = a1 + db
                        if ib < 0 or ib >= Y:
                            continue
                        w1 = t[1] if db else 1 - t[1]
                        for dc in range(2):
                            ic = a2 + dc
                            if ic < 0 or ic >= Z:
                                continue
                            w2 = t[2] if dc else 1 - t[2]
                            v = vol[ia, ib, ic]
                            val += w0 * w1 * w2 * v
                            d0 += w1 * w2 * v if da else -w1 * w2 * v
                            d1 += w0 * w2 * v if db else -w0 * w2 * v
                            d2 += w0 * w1 * v if dc else -w0 * w1 * v
                b[k] = <real> val
                dj[3 * k] = d0
                dj[3 * k + 1] = d1
                dj[3 * k + 2] = d2
                if b[k] > 0:
                    acc += b[k]
                cdfb[k + 1] = <real> acc

            line_ssd[i] = _line(&cdf_a[i, 0], cdfb, &u[i, 0], &g[i, 0], n, g0,
                                buf, buf + m, buf + 2 * m, buf + 3 * m,
                                buf + 4 * m, wb, ilb)

            # Back through the PE- line: its CDF at the mapped edges, the
            # cumulative sum, the interpolation, the rigid map.
            for e in range(m):
                gcdf[e] = 0
            for e in range(m):
                il = ilb[e]
                v = -(<double> buf[2 * m + e])
                gcdf[il] += v * (1 - wb[e])
                gcdf[il + 1] += v * wb[e]
            gm = &line_motion[i, 0]
            for d in range(12):
                gm[d] = 0
            acc = 0
            for k in range(n - 1, -1, -1):
                acc += gcdf[k + 1]
                if b[k] < 0:
                    continue
                for d in range(3):
                    gb = acc * dj[3 * k + d] / spacing[d]
                    gm[d] += gb
                    gm[3 + 3 * d] += gb * xs[3 * k]
                    gm[4 + 3 * d] += gb * xs[3 * k + 1]
                    gm[5 + 3 * d] += gb * xs[3 * k + 2]
    free(buf)
    free(ilb)
    free(xs)


def upsample_trilinear(const real[:, :, ::1] f, real[:, :, ::1] out,
                       Py_ssize_t first, Py_ssize_t factor):
    """Trilinear resampling of a block-averaged volume onto the fine grid.

    Voxel ``k`` of the input is the mean of the fine voxels ``k * factor`` to
    ``(k + 1) * factor - 1``, so its center is at ``k * factor + (factor - 1)
    / 2`` and the fine voxel ``p`` reads the input at ``(p - (factor - 1) /
    2) / factor``. Positions outside the input take its edge values.

    Parameters
    ----------
    f : array, shape (X, Y, Z)
        Input volume.
    out : array, shape (P, Y2, Z2)
        Output: the planes ``first`` to ``first + P - 1`` of the resampled
        volume.
    first : int
        Index, along the first axis of the resampled volume, of the first
        plane of ``out``.
    factor : int
        Number of fine voxels per input voxel along every axis.
    """
    cdef Py_ssize_t X = f.shape[0], Y = f.shape[1], Z = f.shape[2]
    cdef Py_ssize_t P = out.shape[0], Q = out.shape[1], R = out.shape[2]
    cdef Py_ssize_t p, q, r, i0, i1, j0, j1, k0, k1
    cdef real scale = <real> 1 / <real> factor
    cdef real shift = <real> (factor - 1) / <real> (2 * factor)
    cdef real x, y, z, x1, y1, z1, x0, y0, z0
    _require(factor >= 1 and first >= 0,
             "factor must be at least 1 and first at least 0")
    _require(X >= 1 and Y >= 1 and Z >= 1, "f must not be empty")
    with nogil:
        for p in range(P):
            x = scale * <real> (first + p) - shift
            x = 0 if x < 0 else (<real> (X - 1) if x > X - 1 else x)
            i0 = <Py_ssize_t> x
            i1 = i0 + 1 if i0 < X - 1 else i0
            x1 = x - i0
            x0 = 1 - x1
            for q in range(Q):
                y = scale * <real> q - shift
                y = 0 if y < 0 else (<real> (Y - 1) if y > Y - 1 else y)
                j0 = <Py_ssize_t> y
                j1 = j0 + 1 if j0 < Y - 1 else j0
                y1 = y - j0
                y0 = 1 - y1
                for r in range(R):
                    z = scale * <real> r - shift
                    z = 0 if z < 0 else (<real> (Z - 1) if z > Z - 1 else z)
                    k0 = <Py_ssize_t> z
                    k1 = k0 + 1 if k0 < Z - 1 else k0
                    z1 = z - k0
                    z0 = 1 - z1
                    out[p, q, r] = (
                        x0 * (y0 * (z0 * f[i0, j0, k0] + z1 * f[i0, j0, k1])
                              + y1 * (z0 * f[i0, j1, k0] + z1 * f[i0, j1, k1]))
                        + x1 * (y0 * (z0 * f[i1, j0, k0] + z1 * f[i1, j0, k1])
                                + y1 * (z0 * f[i1, j1, k0] + z1 * f[i1, j1, k1]))
                    )


# ----------------------------------------------------------------------------
# Eddy-current correction (dipy.align.sucor_eddy), float64
# ----------------------------------------------------------------------------


cdef inline double _sample_extended(const double* v, Py_ssize_t X, Py_ssize_t Y,
                                    Py_ssize_t Z, double x, double y,
                                    double z) noexcept nogil:
    """Trilinear sample of a volume at (x, y, z), edge values extended.

    The weights and the order of the sum are those of
    ``scipy.ndimage.map_coordinates(order=1, mode="nearest")``."""
    cdef Py_ssize_t i0, i1, j0, j1, k0, k1
    cdef double x0, x1, y0, y1, z0, z1, acc
    x = 0 if x < 0 else (<double> (X - 1) if x > X - 1 else x)
    y = 0 if y < 0 else (<double> (Y - 1) if y > Y - 1 else y)
    z = 0 if z < 0 else (<double> (Z - 1) if z > Z - 1 else z)
    i0 = <Py_ssize_t> floor(x)
    j0 = <Py_ssize_t> floor(y)
    k0 = <Py_ssize_t> floor(z)
    x0 = 1 - (x - i0)
    x1 = 1 - x0
    y0 = 1 - (y - j0)
    y1 = 1 - y0
    z0 = 1 - (z - k0)
    z1 = 1 - z0
    i1 = i0 + 1 if i0 < X - 1 else i0
    j1 = j0 + 1 if j0 < Y - 1 else j0
    k1 = k0 + 1 if k0 < Z - 1 else k0
    acc = v[(i0 * Y + j0) * Z + k0] * x0 * y0 * z0
    acc += v[(i0 * Y + j0) * Z + k1] * x0 * y0 * z1
    acc += v[(i0 * Y + j1) * Z + k0] * x0 * y1 * z0
    acc += v[(i0 * Y + j1) * Z + k1] * x0 * y1 * z1
    acc += v[(i1 * Y + j0) * Z + k0] * x1 * y0 * z0
    acc += v[(i1 * Y + j0) * Z + k1] * x1 * y0 * z1
    acc += v[(i1 * Y + j1) * Z + k0] * x1 * y1 * z0
    acc += v[(i1 * Y + j1) * Z + k1] * x1 * y1 * z1
    return acc


cdef inline Py_ssize_t _mirror_index(Py_ssize_t k, Py_ssize_t N) noexcept nogil:
    """Mirror-reflect index ``k`` into ``[0, N - 1]`` (matching scipy ``mode='mirror'``)."""
    if N <= 1:
        return 0
    while k < 0 or k >= N:
        if k < 0:
            k = -k
        if k >= N:
            k = 2 * (N - 1) - k
    return k


cdef inline double _sample_cubic_extended(const double* c, Py_ssize_t X,
                                          Py_ssize_t Y, Py_ssize_t Z,
                                          double x, double y,
                                          double z) noexcept nogil:
    """Cubic B-spline sample of prefiltered coefficients ``c`` at (x, y, z).

    Out-of-bounds coordinates are clamped to ``[0, N - 1]`` and stencil taps
    are mirror-reflected, matching
    ``scipy.ndimage.map_coordinates(raw, clipped_coords, order=3, mode="mirror")``
    when ``c = scipy.ndimage.spline_filter(raw, order=3, mode="mirror")``."""
    cdef Py_ssize_t i, j, k, a, b, row_base
    cdef Py_ssize_t ix[4]
    cdef Py_ssize_t iy[4]
    cdef Py_ssize_t iz[4]
    cdef double wx[4]
    cdef double wy[4]
    cdef double wz[4]
    cdef double t, om, acc, acc_y, acc_z
    x = 0.0 if x < 0.0 else (<double> (X - 1) if x > X - 1 else x)
    y = 0.0 if y < 0.0 else (<double> (Y - 1) if y > Y - 1 else y)
    z = 0.0 if z < 0.0 else (<double> (Z - 1) if z > Z - 1 else z)

    i = <Py_ssize_t> floor(x)
    t = x - i
    om = 1.0 - t
    wx[0] = (om * om * om) / 6.0
    wx[1] = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0
    wx[2] = (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0
    wx[3] = (t * t * t) / 6.0
    ix[0] = _mirror_index(i - 1, X)
    ix[1] = _mirror_index(i, X)
    ix[2] = _mirror_index(i + 1, X)
    ix[3] = _mirror_index(i + 2, X)

    j = <Py_ssize_t> floor(y)
    t = y - j
    om = 1.0 - t
    wy[0] = (om * om * om) / 6.0
    wy[1] = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0
    wy[2] = (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0
    wy[3] = (t * t * t) / 6.0
    iy[0] = _mirror_index(j - 1, Y)
    iy[1] = _mirror_index(j, Y)
    iy[2] = _mirror_index(j + 1, Y)
    iy[3] = _mirror_index(j + 2, Y)

    k = <Py_ssize_t> floor(z)
    t = z - k
    om = 1.0 - t
    wz[0] = (om * om * om) / 6.0
    wz[1] = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0
    wz[2] = (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0
    wz[3] = (t * t * t) / 6.0
    iz[0] = _mirror_index(k - 1, Z)
    iz[1] = _mirror_index(k, Z)
    iz[2] = _mirror_index(k + 1, Z)
    iz[3] = _mirror_index(k + 2, Z)

    acc = 0.0
    for a in range(4):
        acc_y = 0.0
        for b in range(4):
            row_base = (ix[a] * Y + iy[b]) * Z
            acc_z = (
                c[row_base + iz[0]] * wz[0]
                + c[row_base + iz[1]] * wz[1]
                + c[row_base + iz[2]] * wz[2]
                + c[row_base + iz[3]] * wz[3]
            )
            acc_y += wy[b] * acc_z
        acc += wx[a] * acc_y
    return acc


def joint_resample(const double[:, :, ::1] raw, const double[:, :, ::1] field,
                   const double[:, :, ::1] field_grad, const double[:, ::1] motion,
                   int pe_axis, double[:, :, ::1] out,
                   const double[:, :, ::1] eddy=None,
                   const double[:, :, ::1] eddy_grad=None,
                   int order=1):
    """Correct a raw volume for eddy, motion and susceptibility in one
    interpolation.

    Each voxel x of the output is moved along PE by ``eddy`` (if given) to x',
    then by ``motion`` (if given) to x1, then along the PE axis by ``field``
    at x1; the raw volume is sampled there and multiplied by
    ``|1 + field_grad(x1)| * |1 + eddy_grad(x)|``. Negative values (including
    cubic spline undershoot) are clamped to zero.

    Parameters
    ----------
    raw : array, shape (X, Y, Z)
        Raw volume when ``order=1``, or cubic B-spline coefficients
        (``scipy.ndimage.spline_filter(vol, order=3, mode='mirror')``) when
        ``order=3``.
    field, field_grad : array, shape (X, Y, Z)
        Susceptibility displacement along PE in voxels, and its PE derivative.
    motion : array, shape (4, 4), or None
        Voxel-space affine. None: no motion; when ``eddy`` is also None, the
        field and its derivative are read directly at the voxel.
    pe_axis : int
        Phase-encoding axis.
    out : array, shape (X, Y, Z)
        Output.
    eddy, eddy_grad : array, shape (X, Y, Z), optional
        Eddy displacement along PE in voxels, and its PE derivative.
    order : int, optional
        Interpolation order for ``raw``: 1 (trilinear) or 3 (cubic B-spline).
    """
    cdef Py_ssize_t X = raw.shape[0], Y = raw.shape[1], Z = raw.shape[2]
    cdef Py_ssize_t i, j, k, idx
    cdef bint moved = motion is not None
    cdef bint has_eddy = eddy is not None
    cdef bint has_eddy_grad = eddy_grad is not None
    cdef bint cubic = order == 3
    cdef double m[12]
    cdef double x[3]
    cdef double f, g, e, jac, val, bx, by, bz, mpe0, mpe1, mpe2
    cdef const double* pr
    cdef const double* pf
    cdef const double* pg
    cdef const double* pe_ptr = NULL
    cdef const double* peg_ptr = NULL
    _require(0 <= pe_axis <= 2, "pe_axis must be 0, 1 or 2")
    _require(order == 1 or order == 3, "order must be 1 or 3")
    _require(X >= 1 and Y >= 1 and Z >= 1, "raw must not be empty")
    for i in range(3):
        _require(field.shape[i] == raw.shape[i]
                 and field_grad.shape[i] == raw.shape[i]
                 and out.shape[i] == raw.shape[i],
                 "raw, field, field_grad and out must have the same shape")
        if has_eddy:
            _require(eddy.shape[i] == raw.shape[i],
                     "eddy must have the same shape as raw")
        if has_eddy_grad:
            _require(eddy_grad.shape[i] == raw.shape[i],
                     "eddy_grad must have the same shape as raw")
    _require(not moved or (motion.shape[0] == 4 and motion.shape[1] == 4),
             "motion must have shape (4, 4)")
    pr = &raw[0, 0, 0]
    pf = &field[0, 0, 0]
    pg = &field_grad[0, 0, 0]
    if has_eddy:
        pe_ptr = &eddy[0, 0, 0]
    if has_eddy_grad:
        peg_ptr = &eddy_grad[0, 0, 0]
    mpe0 = mpe1 = mpe2 = 0.0
    if moved:
        for i in range(3):
            for j in range(4):
                m[4 * i + j] = motion[i, j]
        mpe0 = m[pe_axis]
        mpe1 = m[4 + pe_axis]
        mpe2 = m[8 + pe_axis]
    with nogil:
        for i in range(X):
            for j in range(Y):
                if moved:
                    bx = m[0] * i + m[1] * j + m[3]
                    by = m[4] * i + m[5] * j + m[7]
                    bz = m[8] * i + m[9] * j + m[11]
                for k in range(Z):
                    if has_eddy:
                        idx = (i * Y + j) * Z + k
                        e = pe_ptr[idx]
                        if moved:
                            x[0] = bx + m[2] * k + e * mpe0
                            x[1] = by + m[6] * k + e * mpe1
                            x[2] = bz + m[10] * k + e * mpe2
                        else:
                            x[0] = <double> i
                            x[1] = <double> j
                            x[2] = <double> k
                            x[pe_axis] += e
                        f = _sample_extended(pf, X, Y, Z, x[0], x[1], x[2])
                        g = _sample_extended(pg, X, Y, Z, x[0], x[1], x[2])
                        jac = fabs(1.0 + g)
                        if has_eddy_grad:
                            jac *= fabs(1.0 + peg_ptr[idx])
                        x[pe_axis] += f
                        if cubic:
                            val = _sample_cubic_extended(pr, X, Y, Z, x[0], x[1], x[2]) * jac
                        else:
                            val = _sample_extended(pr, X, Y, Z, x[0], x[1], x[2]) * jac
                        out[i, j, k] = val if val > 0.0 else 0.0
                    else:
                        if moved:
                            x[0] = bx + m[2] * k
                            x[1] = by + m[6] * k
                            x[2] = bz + m[10] * k
                            f = _sample_extended(pf, X, Y, Z, x[0], x[1], x[2])
                            g = _sample_extended(pg, X, Y, Z, x[0], x[1], x[2])
                        else:
                            x[0] = <double> i
                            x[1] = <double> j
                            x[2] = <double> k
                            f = field[i, j, k]
                            g = field_grad[i, j, k]
                        x[pe_axis] += f
                        jac = fabs(1.0 + g)
                        if cubic:
                            val = _sample_cubic_extended(pr, X, Y, Z, x[0], x[1], x[2]) * jac
                        else:
                            val = _sample_extended(pr, X, Y, Z, x[0], x[1], x[2]) * jac
                        out[i, j, k] = val if val > 0.0 else 0.0


def pullback_field(const double[:, ::1] cdf, const double[:, ::1] u,
                   const Py_ssize_t[::1] rows,
                   double[:, ::1] out):
    """Sum-conserving resampling of PE lines through a displacement field.

    Voxel ``k`` of a line covers ``[k - 0.5, k + 0.5]``. Each voxel edge is
    moved by the displacement there, the mean of the two voxels it separates.
    The two end edges take the displacement of the interior edge next to
    them, as in ``dipy.align.sucor._edges_from_field`` (a line of one or two
    voxels: that of their voxel). The output voxel is the integral of the
    line between its two moved edges.

    Parameters
    ----------
    cdf : array, shape (N, n + 1)
        Cumulative sums of the lines (``cdf_lines``).
    u : array, shape (N, n)
        Displacement at the voxel centers, in voxels.
    rows : array of int, shape (R,), or None
        Lines to resample. None: all of them.
    out : array, shape (R, n)
        Output.
    """
    cdef Py_ssize_t n = u.shape[1], R = out.shape[0]
    cdef Py_ssize_t r, i, e
    cdef bint subset = rows is not None
    cdef double ue, c, prev
    _require(n >= 1 and cdf.shape[0] == u.shape[0] and cdf.shape[1] == n + 1,
             "cdf must have shape (N, n + 1) for u of shape (N, n)")
    _require(out.shape[1] == n, "out must have n columns")
    if subset:
        _require(rows.shape[0] == R, "out must have one row per entry of rows")
        for r in range(R):
            _require(0 <= rows[r] < u.shape[0], "rows has an index out of range")
    else:
        _require(R == u.shape[0], "out must have the shape of u")
    with nogil:
        for r in range(R):
            i = rows[r] if subset else r
            prev = 0
            for e in range(n + 1):
                ue = _edge_displacement(&u[i, 0], e, n)
                c = _sample_cdf_edge(
                    &cdf[i, 0], e, ue, n, <double*> NULL, <double*> NULL, NULL
                )
                if e > 0:
                    out[r, e - 1] = fabs(c - prev)
                prev = c


def gradient_normal_equations(const double[:, ::1] warped, const Py_ssize_t[::1] where,
                              const double[:, ::1] basis, const double[::1] target,
                              double[:, ::1] normal, double[::1] rhs):
    """Normal equations of one Gauss-Newton step of the linear eddy fit.

    The step solves, over the masked voxels, ``g * (basis @ d) = target -
    warped`` in the least-squares sense, where ``g`` is the derivative of
    ``warped`` along its lines (central differences, one-sided at the ends).

    Parameters
    ----------
    warped : array, shape (R, n), n >= 2
        Resampled lines.
    where : array of int, shape (M,)
        Flat index into ``warped`` of each masked voxel.
    basis : array, shape (M, K)
        Basis functions at the masked voxels.
    target : array, shape (M,)
        Values the lines are fitted to, at the masked voxels.
    normal : array, shape (K, K)
        Output: ``A.T @ A`` with ``A = g[:, None] * basis``.
    rhs : array, shape (K,)
        Output: ``A.T @ (target - warped)``.
    """
    cdef Py_ssize_t n = warped.shape[1], M = where.shape[0], K = basis.shape[1]
    cdef Py_ssize_t q, r, c, a, b
    cdef double g, res, ga
    _require(n >= 2, "warped must have at least 2 columns")
    _require(basis.shape[0] == M and target.shape[0] == M,
             "basis and target must have one row per entry of where")
    _require(normal.shape[0] == K and normal.shape[1] == K
             and rhs.shape[0] == K,
             "normal must have shape (K, K) and rhs (K,)")
    for q in range(M):
        _require(0 <= where[q] < warped.shape[0] * n,
                 "where has an index out of range")
    with nogil:
        for a in range(K):
            rhs[a] = 0
            for b in range(K):
                normal[a, b] = 0
        for q in range(M):
            r = where[q] // n
            c = where[q] % n
            if c == 0:
                g = warped[r, 1] - warped[r, 0]
            elif c == n - 1:
                g = warped[r, n - 1] - warped[r, n - 2]
            else:
                g = (warped[r, c + 1] - warped[r, c - 1]) / 2.0
            res = target[q] - warped[r, c]
            for a in range(K):
                ga = g * basis[q, a]
                rhs[a] += ga * res
                for b in range(a, K):
                    normal[a, b] += ga * (g * basis[q, b])
        for a in range(K):
            for b in range(a):
                normal[a, b] = normal[b, a]


def rigid_eddy_normal_equations(const double[:, :, ::1] moving,
                                const double[:, :, :, ::1] gradient,
                                const double[:, :, ::1] static, Py_ssize_t step,
                                double threshold, const double[:, ::1] grid2world,
                                const double[:, ::1] world2grid,
                                const double[:, ::1] motion, const double[::1] shear,
                                const double[::1] pe, const double[::1] center,
                                double[:, ::1] normal, double[::1] rhs):
    """Normal equations of one Gauss-Newton step of the rigid registration.

    The model of the static volume at the world point x is ``scale * (1 +
    shear @ pe) * moving(motion @ (x + (shear @ (x - center)) * pe))``: a
    displacement along the PE direction that is linear in position, with its
    change of intensity, then a rigid motion. The step has nine unknowns: a
    rotation vector about ``center``, a translation, and an increment of
    ``shear``. ``scale`` is not an unknown of the step: it is set to the value
    that fits the two volumes best at the current motion and shear.
    The sum of squared differences is taken over every ``step``-th voxel of
    the static volume that is above ``threshold`` and that the model maps
    inside the moving volume.

    The gradient of the moving volume is given, not derived from the
    interpolation. The derivative of the trilinear interpolant would also
    follow the drop of the noise between grid points, where the interpolation
    averages voxels, and the fit would move noisy volumes there.

    Parameters
    ----------
    moving, static : array, shape (X, Y, Z)
        Volumes on the same grid.
    gradient : array, shape (3, X, Y, Z)
        Derivatives of ``moving`` along its three axes, per voxel.
    step : int
        Subsampling of the static grid.
    threshold : float
        Static voxels at or below it are left out.
    grid2world, world2grid : array, shape (4, 4)
        Voxel-to-world affine of the grid, and its inverse.
    motion : array, shape (4, 4)
        Current rigid motion, in world space.
    shear : array, shape (3,)
        Current gradient of the PE displacement, in world space.
    pe : array, shape (3,)
        Unit vector of the PE axis, in world space.
    center : array, shape (3,)
        Center of the rotation, in world space.
    normal : array, shape (9, 9)
        Output: ``J.T @ J``.
    rhs : array, shape (9,)
        Output: ``-J.T @ residual``.

    Returns
    -------
    scale : float
        Intensity scale of the model.
    """
    cdef Py_ssize_t X = moving.shape[0], Y = moving.shape[1]
    cdef Py_ssize_t Z = moving.shape[2]
    cdef Py_ssize_t i, j, k, ii, jj, kk, a, b
    cdef double g2w[12]
    cdef double w2g[12]
    cdef double A[12]
    cdef double q[3]
    cdef double e[3]
    cdef double c[3]
    cdef double Re[3]
    cdef double x[3]
    cdef double r0[3]
    cdef double xp[3]
    cdef double rp[3]
    cdef double v[3]
    cdef double gv[3]
    cdef double gw[3]
    cdef double J[9]
    cdef double s, d, jac, m, gd, u, scale
    cdef double uu = 0, us = 0
    cdef double Ju[9]
    cdef double Js[9]
    cdef const double* pm
    cdef const double* pg
    cdef Py_ssize_t size = X * Y * Z
    _require(step >= 1, "step must be at least 1")
    _require(size >= 1, "moving must not be empty")
    _require(gradient.shape[0] == 3, "gradient must have shape (3, X, Y, Z)")
    for i in range(3):
        _require(static.shape[i] == moving.shape[i]
                 and gradient.shape[i + 1] == moving.shape[i],
                 "moving, static and gradient must be on the same grid")
    _require(grid2world.shape[0] >= 3 and grid2world.shape[1] == 4
             and world2grid.shape[0] >= 3 and world2grid.shape[1] == 4
             and motion.shape[0] >= 3 and motion.shape[1] == 4,
             "grid2world, world2grid and motion must have shape (4, 4)")
    _require(shear.shape[0] == 3 and pe.shape[0] == 3 and center.shape[0] == 3,
             "shear, pe and center must have shape (3,)")
    _require(normal.shape[0] == 9 and normal.shape[1] == 9
             and rhs.shape[0] == 9,
             "normal must have shape (9, 9) and rhs (9,)")
    pm = &moving[0, 0, 0]
    pg = &gradient[0, 0, 0, 0]
    for i in range(3):
        q[i] = shear[i]
        e[i] = pe[i]
        c[i] = center[i]
        for j in range(4):
            g2w[4 * i + j] = grid2world[i, j]
            w2g[4 * i + j] = world2grid[i, j]
            A[4 * i + j] = motion[i, j]
    with nogil:
        for a in range(3):
            Re[a] = A[4 * a] * e[0] + A[4 * a + 1] * e[1] + A[4 * a + 2] * e[2]
        jac = 1.0 + q[0] * e[0] + q[1] * e[1] + q[2] * e[2]
        for a in range(9):
            Ju[a] = 0
            Js[a] = 0
            for b in range(9):
                normal[a, b] = 0
        for ii in range((X + step - 1) // step):
            i = ii * step
            for jj in range((Y + step - 1) // step):
                j = jj * step
                for kk in range((Z + step - 1) // step):
                    k = kk * step
                    s = static[i, j, k]
                    if not s > threshold:
                        continue
                    d = 0
                    for a in range(3):
                        x[a] = (g2w[4 * a] * i + g2w[4 * a + 1] * j
                                + g2w[4 * a + 2] * k + g2w[4 * a + 3])
                        r0[a] = x[a] - c[a]
                        d += r0[a] * q[a]
                    for a in range(3):
                        x[a] += d * e[a]
                    for a in range(3):
                        xp[a] = (A[4 * a] * x[0] + A[4 * a + 1] * x[1]
                                 + A[4 * a + 2] * x[2] + A[4 * a + 3])
                        rp[a] = xp[a] - c[a]
                    for a in range(3):
                        v[a] = (w2g[4 * a] * xp[0] + w2g[4 * a + 1] * xp[1]
                                + w2g[4 * a + 2] * xp[2] + w2g[4 * a + 3])
                    if (v[0] < 0 or v[0] > X - 1 or v[1] < 0 or v[1] > Y - 1
                            or v[2] < 0 or v[2] > Z - 1):
                        continue
                    m = _sample_extended(pm, X, Y, Z, v[0], v[1], v[2])
                    for a in range(3):
                        gv[a] = _sample_extended(pg + a * size, X, Y, Z,
                                                 v[0], v[1], v[2])
                    gd = 0
                    for a in range(3):
                        gw[a] = (gv[0] * w2g[a] + gv[1] * w2g[4 + a]
                                 + gv[2] * w2g[8 + a])
                        gd += gw[a] * Re[a]
                    J[0] = jac * (rp[1] * gw[2] - rp[2] * gw[1])
                    J[1] = jac * (rp[2] * gw[0] - rp[0] * gw[2])
                    J[2] = jac * (rp[0] * gw[1] - rp[1] * gw[0])
                    for a in range(3):
                        J[3 + a] = jac * gw[a]
                        J[6 + a] = jac * gd * r0[a] + m * e[a]
                    u = jac * m
                    uu += u * u
                    us += u * s
                    for a in range(9):
                        Ju[a] += J[a] * u
                        Js[a] += J[a] * s
                        for b in range(a, 9):
                            normal[a, b] += J[a] * J[b]
        # with the scale, the Jacobian is scale * J and the residual
        # scale * u - s
        scale = us / uu if uu > 0 else 1.0
        for a in range(9):
            rhs[a] = scale * (Js[a] - scale * Ju[a])
            for b in range(a, 9):
                normal[a, b] *= scale * scale
                normal[b, a] = normal[a, b]
    return scale
