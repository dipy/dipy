# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: nonecheck=False
# cython: cdivision=True
"""
FORCE Core Cython Module

Low-level signal generation for multi-compartment diffusion simulations.
"""

import numpy as np
cimport numpy as cnp
from libc.math cimport exp

ctypedef cnp.float64_t DTYPE_t
ctypedef cnp.uint8_t LABEL_t

# Diffusivity ranges (configurable via set_diffusivity_ranges)
cdef double WM_D_PAR_MIN = 2.0e-3
cdef double WM_D_PAR_MAX = 3.0e-3
cdef double WM_D_PERP_MIN = 0.3e-3
cdef double WM_D_PERP_MAX = 1.5e-3
cdef double GM_D_MIN = 0.7e-3
cdef double GM_D_MAX = 1.2e-3
cdef double CSF_D = 3.0e-3

# Minimum angular separation (degrees) between simulated fiber populations.
DEFAULT_TWO_FIBER_MIN_ANGLE = 30.0
DEFAULT_THREE_FIBER_MIN_ANGLE = 60.0


def set_diffusivity_ranges(
    wm_d_par_range=(2.0e-3, 3.0e-3),
    wm_d_perp_range=(0.3e-3, 1.5e-3),
    gm_d_iso_range=(0.7e-3, 1.2e-3),
    csf_d=3.0e-3,
):
    """
    Update the diffusivity ranges used by the simulators.

    Parameters
    ----------
    wm_d_par_range : tuple or float
        White matter parallel diffusivity range (min, max) in mm^2/s.
        If a single float, uses fixed value.
    wm_d_perp_range : tuple or float
        White matter perpendicular diffusivity range in mm^2/s.
    gm_d_iso_range : tuple or float
        Gray matter isotropic diffusivity range in mm^2/s.
    csf_d : float
        CSF isotropic diffusivity in mm^2/s.

    Returns
    -------
    ranges : dict
        ``(min, max)`` per range argument, and ``csf_d`` as a float.
    """
    global WM_D_PAR_MIN, WM_D_PAR_MAX, WM_D_PERP_MIN, WM_D_PERP_MAX
    global GM_D_MIN, GM_D_MAX, CSF_D

    def _validate_val_or_pair(name, val):
        try:
            if hasattr(val, "__len__") and len(val) == 2:
                lo, hi = float(val[0]), float(val[1])
            else:
                lo = hi = float(val)
        except Exception as e:
            raise ValueError(f"{name} must be a float or (min, max) pair") from e
        if lo > hi:
            raise ValueError(f"{name} min must be <= max")
        return lo, hi

    WM_D_PAR_MIN, WM_D_PAR_MAX = _validate_val_or_pair("wm_d_par_range", wm_d_par_range)
    (
        WM_D_PERP_MIN,
        WM_D_PERP_MAX,
    ) = _validate_val_or_pair("wm_d_perp_range", wm_d_perp_range)
    GM_D_MIN, GM_D_MAX = _validate_val_or_pair("gm_d_iso_range", gm_d_iso_range)
    CSF_D = float(csf_d)
    return {
        "wm_d_par_range": (WM_D_PAR_MIN, WM_D_PAR_MAX),
        "wm_d_perp_range": (WM_D_PERP_MIN, WM_D_PERP_MAX),
        "gm_d_iso_range": (GM_D_MIN, GM_D_MAX),
        "csf_d": CSF_D,
    }


cdef inline double get_dperp_extra(double d_par, double f_intra) noexcept:
    """
    Compute extra-axonal perpendicular diffusivity using tortuosity model.

    Parameters
    ----------
    d_par : double
        Parallel diffusivity.
    f_intra : double
        Intra-axonal volume fraction.

    Returns
    -------
    d_perp : double
        Extra-axonal perpendicular diffusivity.
    """
    return d_par * (1.0 - f_intra) / (1.0 + f_intra)


cdef inline double fa_stick_zeppelin(
    double d_par, double d_perp, double f_intra
) noexcept:
    """
    Compute microFA for stick-zeppelin model.

    Calculates microscopic fractional anisotropy for a mixture of
    sticks (Da, 0, 0) and zeppelins (Da, dperp_ex, dperp_ex).

    Parameters
    ----------
    d_par : double
        Parallel diffusivity.
    d_perp : double
        Perpendicular diffusivity.
    f_intra : double
        Intra-axonal volume fraction.

    Returns
    -------
    ufa : double
        Microscopic fractional anisotropy.
    """
    cdef double e = 1.0 - f_intra
    cdef double num = d_par - e * d_perp
    cdef double den = (d_par * d_par + 2.0 * (e * e) * d_perp * d_perp) ** 0.5
    return num / den


cdef inline double _sample_uniform_or_fixed(double lo, double hi) noexcept:
    """Sample uniformly from [lo, hi] or return fixed value if lo == hi."""
    if lo == hi:
        return lo
    else:
        return float(np.random.uniform(lo, hi))


cdef inline double sample_wm_d_par() noexcept:
    """Sample white matter parallel diffusivity."""
    return _sample_uniform_or_fixed(WM_D_PAR_MIN, WM_D_PAR_MAX)


cdef inline double sample_wm_d_perp() noexcept:
    """Sample white matter perpendicular diffusivity."""
    return _sample_uniform_or_fixed(WM_D_PERP_MIN, WM_D_PERP_MAX)


cdef inline double sample_gm_d_iso() noexcept:
    """Sample gray matter isotropic diffusivity."""
    return _sample_uniform_or_fixed(GM_D_MIN, GM_D_MAX)


cdef Py_ssize_t _closest_direction(
    cnp.ndarray[DTYPE_t, ndim=2] target_sphere,
    cnp.ndarray[DTYPE_t, ndim=1] vec
) noexcept:
    """
    Find the closest direction on a sphere to a given vector.

    Parameters
    ----------
    target_sphere : ndarray (N, 3)
        Unit sphere vertices.
    vec : ndarray (3,)
        Target direction vector.

    Returns
    -------
    idx : int
        Index of the closest direction.
    """
    cdef Py_ssize_t i, n = target_sphere.shape[0]
    cdef double best = 1e300
    cdef double dist, dx, dy, dz
    cdef Py_ssize_t best_idx = 0
    cdef const double[:, :] ts_mv = target_sphere

    for i in range(n):
        dx = ts_mv[i, 0] - vec[0]
        dy = ts_mv[i, 1] - vec[1]
        dz = ts_mv[i, 2] - vec[2]
        dist = dx * dx + dy * dy + dz * dz
        if dist < best:
            best = dist
            best_idx = i

    return best_idx


def angle_between(v1, v2):
    """
    Compute the angle between two vectors.

    Parameters
    ----------
    v1 : ndarray (3,)
        First vector.
    v2 : ndarray (3,)
        Second vector.

    Returns
    -------
    angle : float
        Angle between the two vectors in radians.
    """
    cos_theta = np.clip(np.dot(v1, v2), -1.0, 1.0)
    return np.arccos(cos_theta)


def is_angle_valid(angle, *, threshold=30):
    """
    Check if an angle satisfies minimum separation constraint.

    Parameters
    ----------
    angle : float
        Angle to check in radians.
    threshold : float, optional
        Minimum separation threshold in degrees.

    Returns
    -------
    is_valid : bool
        True if the angle satisfies the separation constraint.
    """
    angle_degrees = np.degrees(angle)
    return not (
        (-1 * threshold <= angle_degrees <= threshold) or
        (180 - threshold <= angle_degrees <= 180 + threshold)
    )


cdef class FiberSignalTable:
    """Evaluate dispersed stick and zeppelin signals from a Chebyshev table.

    The zeppelin uses ``exp(-b |g|^2 d_perp)``, so non-unit gradient
    directions give the exact quadratic form ``g^T D g``.

    Parameters
    ----------
    coef : ndarray (n_dirs, n_odi, M, n_coef)
        Output of :func:`dipy.sims.force.fiber_signal_table`.
    odfs : ndarray (n_dirs, n_odi, n_dirs)
        Normalized fiber ODFs the table was built from.
    bvals : ndarray (M,)
        B-values.
    bvecs : ndarray (M, 3)
        Gradient directions.
    d_min : float
        Lower end of the table's diffusivity interval.
    d_max : float
        Upper end of the table's diffusivity interval.
    """
    cdef const double[:, :, :, ::1] coef
    cdef double[::1] b_iso
    cdef readonly object odfs
    cdef readonly double d_min, d_max
    cdef double[::1] t_in
    cdef double[::1] t_ex
    cdef double[::1] iso_ex

    def __init__(self, coef, odfs, bvals, bvecs, double d_min, double d_max):
        if not d_max > d_min:
            raise ValueError("d_max must be greater than d_min")
        self.coef = coef
        bvals = np.asarray(bvals, dtype=np.float64)
        bvecs = np.asarray(bvecs, dtype=np.float64)
        self.b_iso = np.ascontiguousarray(bvals * np.sum(bvecs**2, axis=1))
        if self.coef.shape[2] != self.b_iso.shape[0]:
            raise ValueError("coef and bvals disagree on the number of measurements")
        if tuple(odfs.shape[:2]) != (self.coef.shape[0], self.coef.shape[1]):
            raise ValueError("coef and odfs disagree on the direction/ODI grid")
        self.odfs = odfs
        self.d_min = d_min
        self.d_max = d_max
        self.t_in = np.empty(self.coef.shape[3], dtype=np.float64)
        self.t_ex = np.empty(self.coef.shape[3], dtype=np.float64)
        self.iso_ex = np.empty(self.b_iso.shape[0], dtype=np.float64)

    @property
    def n_measurements(self):
        return self.b_iso.shape[0]

    cdef void _basis(self, double d, double[::1] out) noexcept:
        """Chebyshev polynomials T_0..T_n at ``d`` mapped onto [-1, 1]."""
        cdef Py_ssize_t j
        cdef double span = self.d_max - self.d_min
        cdef double x = (2.0 * d - (self.d_max + self.d_min)) / span
        if x > 1.0:
            x = 1.0
        elif x < -1.0:
            x = -1.0
        out[0] = 1.0
        if out.shape[0] > 1:
            out[1] = x
        for j in range(2, out.shape[0]):
            out[j] = 2.0 * x * out[j - 1] - out[j - 2]

    cdef void set_diffusivities(self, double d_par, double d_perp) noexcept:
        """Prepare the series for the voxel's shared WM diffusivities."""
        cdef Py_ssize_t m
        self._basis(d_par, self.t_in)
        self._basis(d_par - d_perp, self.t_ex)
        for m in range(self.b_iso.shape[0]):
            self.iso_ex[m] = exp(-self.b_iso[m] * d_perp)

    cdef void add_fiber(
        self,
        Py_ssize_t idx,
        Py_ssize_t odi_idx,
        double f_in,
        double weight,
        double[::1] S
    ) noexcept:
        """Add ``weight * (f_in * stick + (1 - f_in) * zeppelin)`` to ``S``."""
        cdef Py_ssize_t m, j
        cdef Py_ssize_t n_coef = self.coef.shape[3]
        cdef double acc_in, acc_ex, c
        for m in range(self.coef.shape[2]):
            acc_in = 0.0
            acc_ex = 0.0
            for j in range(n_coef):
                c = self.coef[idx, odi_idx, m, j]
                acc_in += self.t_in[j] * c
                acc_ex += self.t_ex[j] * c
            S[m] += weight * (f_in * acc_in + (1.0 - f_in) * self.iso_ex[m] * acc_ex)


cpdef tuple generate_single_fiber(
    cnp.ndarray[DTYPE_t, ndim=2] target_sphere,
    FiberSignalTable fiber_table,
    cnp.ndarray[DTYPE_t, ndim=1] odi_list,
    bint tortuosity
):
    """
    Generate diffusion signal for a single fiber population.

    Parameters
    ----------
    target_sphere : ndarray (N, 3)
        Unit sphere vertices.
    fiber_table : FiberSignalTable
        Tabulated dispersed-fiber signals for the acquisition.
    odi_list : ndarray
        List of orientation dispersion index values.
    tortuosity : bool
        Whether to use tortuosity constraint.

    Returns
    -------
    tuple
        (signal, labels, num_fibers, dispersion, placeholder,
         neurite_density, odf, d_par, d_perp, fractions, f_ins)
    """
    cdef:
        Py_ssize_t n_dirs = target_sphere.shape[0]
        double f_intra = float(np.random.uniform(0.6, 0.9))
        double f_extra = 1.0 - f_intra
        double d_par = sample_wm_d_par()
        double d_perp_extra
        double S0 = 100.0
        int idx, odi_idx

    if tortuosity:
        d_perp_extra = get_dperp_extra(d_par, f_intra)
    else:
        d_perp_extra = sample_wm_d_perp()

    labels = np.zeros(n_dirs, dtype=np.uint8)

    idx = int(np.random.randint(0, n_dirs))
    true_stick = target_sphere[idx]

    # Same RNG draw as np.random.choice(odi_list), but yields the grid index.
    odi_idx = int(np.random.choice(odi_list.shape[0]))
    factor = float(odi_list[odi_idx])

    fodf_gt = fiber_table.odfs[idx, odi_idx]

    S = np.zeros(fiber_table.n_measurements, dtype=np.float64)
    fiber_table.set_diffusivities(d_par, d_perp_extra)
    fiber_table.add_fiber(idx, odi_idx, f_intra, 1.0, S)

    nearest = _closest_direction(target_sphere, true_stick)
    labels[nearest] = 1

    return (
        S * S0,
        labels,
        1,
        factor,
        0.0,
        1.0 * f_intra,
        fodf_gt,
        d_par,
        f_extra * d_perp_extra,
        [1.0, 0.0, 0.0],
        [f_intra],
    )


cpdef tuple generate_two_fibers(
    cnp.ndarray[DTYPE_t, ndim=2] target_sphere,
    FiberSignalTable fiber_table,
    cnp.ndarray[DTYPE_t, ndim=1] odi_list,
    bint tortuosity,
    double min_crossing_angle=DEFAULT_TWO_FIBER_MIN_ANGLE
):
    """
    Generate diffusion signal for two crossing fiber populations.

    Parameters
    ----------
    target_sphere : ndarray (N, 3)
        Unit sphere vertices.
    fiber_table : FiberSignalTable
        Tabulated dispersed-fiber signals for the acquisition.
    odi_list : ndarray
        List of orientation dispersion index values.
    tortuosity : bool
        Whether to use tortuosity constraint.
    min_crossing_angle : float, optional
        Minimum separation between the two fibers, in degrees.

    Returns
    -------
    tuple
        Signal and associated parameters.
    """
    cdef:
        Py_ssize_t n_dirs = target_sphere.shape[0]
        double S0 = 100.0
        double d_par, d_perp_extra
        double fiber_frac1
        double wm_nd, wm_d_perp
        int i
        int idx0, idx1, odi_idx

    f_in = np.random.uniform(0.6, 0.9, 2).astype(np.float64)
    fiber_frac1 = float(np.random.uniform(0.2, 0.8))
    fiber_fractions = [fiber_frac1, 1.0 - fiber_frac1]

    d_par = sample_wm_d_par()
    if tortuosity:
        d_perp_extra = get_dperp_extra(d_par, float(f_in[0]))
    else:
        d_perp_extra = sample_wm_d_perp()

    labels = np.zeros(n_dirs, dtype=np.uint8)

    _MAX_ANGLE_TRIES = 10000
    index = np.random.randint(0, n_dirs, 2)
    _angle_tries = 0
    while not is_angle_valid(
        angle_between(target_sphere[index[0]], target_sphere[index[1]]),
        threshold=min_crossing_angle
    ):
        index = np.random.randint(0, n_dirs, 2)
        _angle_tries += 1
        if _angle_tries >= _MAX_ANGLE_TRIES:
            raise RuntimeError(
                "Could not find two fiber directions separated by at least "
                f"{min_crossing_angle:g} degrees after {_MAX_ANGLE_TRIES} "
                "attempts. Consider using a finer sphere or a smaller "
                "min_crossing_angle."
            )

    idx0 = int(index[0])
    idx1 = int(index[1])
    true_stick1 = target_sphere[idx0]
    true_stick2 = target_sphere[idx1]

    # Same RNG draw as np.random.choice(odi_list), but yields the grid index.
    odi_idx = int(np.random.choice(odi_list.shape[0]))
    factor = float(odi_list[odi_idx])

    S = np.zeros(fiber_table.n_measurements, dtype=np.float64)
    fodf = np.zeros(n_dirs, dtype=np.float64)
    fiber_table.set_diffusivities(d_par, d_perp_extra)

    for i in range(2):
        fodf += fiber_fractions[i] * fiber_table.odfs[int(index[i]), odi_idx]
        fiber_table.add_fiber(
            int(index[i]), odi_idx, float(f_in[i]), fiber_fractions[i], S
        )

    labels[_closest_direction(target_sphere, true_stick1)] = 1
    labels[_closest_direction(target_sphere, true_stick2)] = 1

    wm_nd = fiber_fractions[0] * float(f_in[0]) + fiber_fractions[1] * float(f_in[1])
    wm_d_perp = (
        fiber_fractions[0] * (1.0 - float(f_in[0])) * d_perp_extra
        + fiber_fractions[1] * (1.0 - float(f_in[1])) * d_perp_extra
    )

    return (
        S * S0,
        labels,
        2,
        factor,
        0.0,
        wm_nd,
        fodf,
        d_par,
        wm_d_perp,
        [fiber_frac1, 1.0 - fiber_frac1, 0.0],
        f_in.tolist(),
    )


cpdef tuple generate_three_fibers(
    cnp.ndarray[DTYPE_t, ndim=2] target_sphere,
    FiberSignalTable fiber_table,
    cnp.ndarray[DTYPE_t, ndim=1] odi_list,
    bint tortuosity,
    double min_crossing_angle=DEFAULT_THREE_FIBER_MIN_ANGLE
):
    """
    Generate diffusion signal for three crossing fiber populations.

    Parameters
    ----------
    target_sphere : ndarray (N, 3)
        Unit sphere vertices.
    fiber_table : FiberSignalTable
        Tabulated dispersed-fiber signals for the acquisition.
    odi_list : ndarray
        List of orientation dispersion index values.
    tortuosity : bool
        Whether to use tortuosity constraint.
    min_crossing_angle : float, optional
        Minimum pairwise separation between the three fibers, in degrees.

    Returns
    -------
    tuple
        Signal and associated parameters.
    """
    cdef:
        Py_ssize_t n_dirs = target_sphere.shape[0]
        double S0 = 100.0
        double d_par, d_perp_extra
        double wm_nd = 0.0
        double wm_d_perp = 0.0
        int k
        int idx0, idx1, idx2, odi_idx

    f_in = np.random.uniform(0.6, 0.9, 3).astype(np.float64)
    fiber_fracs = np.random.dirichlet([1.0, 1.0, 1.0]).astype(np.float64)
    while np.any(fiber_fracs < 0.2):
        fiber_fracs = np.random.dirichlet([1.0, 1.0, 1.0]).astype(np.float64)

    d_par = sample_wm_d_par()
    if tortuosity:
        d_perp_extra = get_dperp_extra(d_par, float(f_in[0]))
    else:
        d_perp_extra = sample_wm_d_perp()

    labels = np.zeros(n_dirs, dtype=np.uint8)

    _MAX_ANGLE_TRIES = 10000
    index = np.random.randint(0, n_dirs, 3)
    _angle_tries = 0
    while (
        not is_angle_valid(
            angle_between(target_sphere[index[0]], target_sphere[index[1]]),
            threshold=min_crossing_angle
        )
        or not is_angle_valid(
            angle_between(target_sphere[index[0]], target_sphere[index[2]]),
            threshold=min_crossing_angle
        )
        or not is_angle_valid(
            angle_between(target_sphere[index[1]], target_sphere[index[2]]),
            threshold=min_crossing_angle
        )
    ):
        index = np.random.randint(0, n_dirs, 3)
        _angle_tries += 1
        if _angle_tries >= _MAX_ANGLE_TRIES:
            raise RuntimeError(
                "Could not find three fiber directions pairwise separated "
                f"by at least {min_crossing_angle:g} degrees after "
                f"{_MAX_ANGLE_TRIES} attempts. Consider using a finer sphere "
                "or a smaller min_crossing_angle."
            )

    idx0 = int(index[0])
    idx1 = int(index[1])
    idx2 = int(index[2])

    true_stick1 = target_sphere[idx0]
    true_stick2 = target_sphere[idx1]
    true_stick3 = target_sphere[idx2]

    # Same RNG draw as np.random.choice(odi_list), but yields the grid index.
    odi_idx = int(np.random.choice(odi_list.shape[0]))
    factor = float(odi_list[odi_idx])

    fodf = np.zeros(n_dirs, dtype=np.float64)
    S = np.zeros(fiber_table.n_measurements, dtype=np.float64)
    fiber_table.set_diffusivities(d_par, d_perp_extra)

    for k in range(3):
        fodf += fiber_fracs[k] * fiber_table.odfs[int(index[k]), odi_idx]
        fiber_table.add_fiber(
            int(index[k]), odi_idx, float(f_in[k]), float(fiber_fracs[k]), S
        )

    labels[_closest_direction(target_sphere, true_stick1)] = 1
    labels[_closest_direction(target_sphere, true_stick2)] = 1
    labels[_closest_direction(target_sphere, true_stick3)] = 1

    for k in range(3):
        wm_nd += fiber_fracs[k] * float(f_in[k])
        wm_d_perp += fiber_fracs[k] * (1.0 - float(f_in[k])) * d_perp_extra

    return (
        S * S0,
        labels,
        3,
        factor,
        0.0,
        wm_nd,
        fodf,
        d_par,
        wm_d_perp,
        fiber_fracs.tolist(),
        f_in.tolist(),
    )


cpdef tuple create_wm_signal(
    int num_fib,
    cnp.ndarray[DTYPE_t, ndim=2] target_sphere,
    FiberSignalTable fiber_table,
    cnp.ndarray[DTYPE_t, ndim=1] odi_list,
    bint tortuosity,
    double two_fiber_min_angle=DEFAULT_TWO_FIBER_MIN_ANGLE,
    double three_fiber_min_angle=DEFAULT_THREE_FIBER_MIN_ANGLE
):
    """
    Create white matter signal with specified number of fibers.

    Parameters
    ----------
    num_fib : int
        Number of fiber populations (1, 2, or 3).
    target_sphere : ndarray (N, 3)
        Unit sphere vertices.
    fiber_table : FiberSignalTable
        Tabulated dispersed-fiber signals for the acquisition.
    odi_list : ndarray
        List of orientation dispersion index values.
    tortuosity : bool
        Whether to use tortuosity constraint.
    two_fiber_min_angle : float, optional
        Minimum separation for two-fiber configurations, in degrees.
    three_fiber_min_angle : float, optional
        Minimum pairwise separation for three-fiber configurations, in degrees.

    Returns
    -------
    tuple
        Signal and associated parameters.
    """
    if num_fib == 1:
        return generate_single_fiber(
            target_sphere, fiber_table, odi_list, tortuosity
        )
    elif num_fib == 2:
        return generate_two_fibers(
            target_sphere, fiber_table, odi_list, tortuosity, two_fiber_min_angle
        )
    elif num_fib == 3:
        return generate_three_fibers(
            target_sphere, fiber_table, odi_list, tortuosity, three_fiber_min_angle
        )
    else:
        raise ValueError("num_fib must be 1, 2 or 3")


cpdef tuple create_gm_signal(
    cnp.ndarray[DTYPE_t, ndim=1] bvals,
    cnp.ndarray[DTYPE_t, ndim=2] target_sphere
):
    """
    Create gray matter isotropic diffusion signal.

    Parameters
    ----------
    bvals : ndarray
        B-values.
    target_sphere : ndarray (N, 3)
        Unit sphere vertices.

    Returns
    -------
    tuple
        (signal, labels, num_fibers, dispersion, placeholder,
         neurite_density, odf, d_par, d_perp)
    """
    cdef:
        Py_ssize_t n_dirs = target_sphere.shape[0]
        double d = sample_gm_d_iso()

    signal = np.exp(-bvals * d) * 100.0
    labels = np.zeros(n_dirs, dtype=np.uint8)
    gm_odf = np.ones(n_dirs, dtype=np.float64) / float(n_dirs)

    return (
        signal,
        labels,
        0,
        1.0,
        0.0,
        0.0,
        gm_odf,
        d,
        d,
    )


cpdef tuple create_csf_signal(
    cnp.ndarray[DTYPE_t, ndim=1] bvals,
    cnp.ndarray[DTYPE_t, ndim=2] target_sphere
):
    """
    Create CSF free water diffusion signal.

    Parameters
    ----------
    bvals : ndarray
        B-values.
    target_sphere : ndarray (N, 3)
        Unit sphere vertices.

    Returns
    -------
    tuple
        (signal, labels, num_fibers, placeholder, free_water_fraction,
         placeholder, odf, d_par, d_perp)
    """
    cdef:
        Py_ssize_t n_dirs = target_sphere.shape[0]
        double d = CSF_D

    signal = np.exp(-bvals * d) * 100.0
    labels = np.zeros(n_dirs, dtype=np.uint8)
    csf_odf = np.zeros(n_dirs, dtype=np.float64)

    return (
        signal,
        labels,
        0,
        1.0,
        1.0,
        0.0,
        csf_odf,
        d,
        d,
    )


cpdef tuple create_mixed_signal(
    cnp.ndarray[DTYPE_t, ndim=2] target_sphere,
    FiberSignalTable fiber_table,
    cnp.ndarray[DTYPE_t, ndim=1] odi_list,
    cnp.ndarray[DTYPE_t, ndim=1] bvals,
    double wm_threshold,
    bint tortuosity,
    double two_fiber_min_angle=DEFAULT_TWO_FIBER_MIN_ANGLE,
    double three_fiber_min_angle=DEFAULT_THREE_FIBER_MIN_ANGLE
):
    """
    Create mixed WM/GM/CSF tissue signal.

    This is the main simulation function that generates realistic
    voxel signals with mixed tissue contributions.

    Parameters
    ----------
    target_sphere : ndarray (N, 3)
        Unit sphere vertices.
    fiber_table : FiberSignalTable
        Tabulated dispersed-fiber signals for the acquisition.
    odi_list : ndarray
        List of orientation dispersion index values.
    bvals : ndarray
        B-values.
    wm_threshold : float
        Minimum WM fraction to include fiber labels.
    tortuosity : bool
        Whether to use tortuosity constraint.
    two_fiber_min_angle : float, optional
        Minimum separation for two-fiber configurations, in degrees.
    three_fiber_min_angle : float, optional
        Minimum pairwise separation for three-fiber configurations, in degrees.

    Returns
    -------
    tuple
        (signal, labels, num_fibers, dispersion, wm_fraction,
         gm_fraction, csf_fraction, neurite_density, odf,
         ufa_wm, ufa_voxel, fiber_fractions, wm_disp,
         wm_d_par, wm_d_perp, gm_d_par, csf_d_par, f_ins)
    """
    cdef:
        Py_ssize_t n_dirs = target_sphere.shape[0]
        double wm_fraction
        double gm_fraction
        double csf_fraction
        int num_fiber
        double odi
        double nd
        double ufa_wm = 0.0
        double ufa_voxel
        int k

    fractions = np.random.dirichlet([2.0, 1.0, 1.0]).astype(np.float64)
    wm_fraction = float(fractions[0])
    gm_fraction = float(fractions[1])
    csf_fraction = float(fractions[2])

    num_fiber = int(np.random.choice([1, 2, 3], p=[0.1, 0.2, 0.7]))

    wm_result = create_wm_signal(
        num_fiber,
        target_sphere,
        fiber_table,
        odi_list,
        tortuosity,
        two_fiber_min_angle,
        three_fiber_min_angle,
    )
    wm_signal = wm_result[0]
    wm_label = wm_result[1]
    wm_num_fib = wm_result[2]
    wm_disp = wm_result[3]
    wm_nd = wm_result[5]
    wm_odf = wm_result[6]
    wm_d_par = wm_result[7]
    wm_d_perp = wm_result[8]
    fracs = wm_result[9]
    f_ins = wm_result[10]

    gm_result = create_gm_signal(bvals, target_sphere)
    gm_signal = gm_result[0]
    gm_disp = gm_result[3]
    gm_nd = gm_result[5]
    gm_d_par = gm_result[7]

    csf_result = create_csf_signal(bvals, target_sphere)
    csf_signal = csf_result[0]
    csf_d_par = csf_result[7]

    odi = (
        wm_fraction
        * float(wm_disp)
        + gm_fraction
        * float(gm_disp)
        + csf_fraction
        * 1.0
    )
    nd = wm_fraction * float(wm_nd) + gm_fraction * float(gm_nd)

    combined_signal = (
        wm_fraction * wm_signal
        + gm_fraction * gm_signal
        + csf_fraction * csf_signal
    )

    if wm_fraction > wm_threshold:
        combined_odf = 50.0 * wm_fraction * wm_odf
    else:
        wm_label = np.zeros(n_dirs, dtype=np.uint8)
        combined_odf = np.zeros(n_dirs, dtype=np.float16)

    for k in range(wm_num_fib):
        ufa_wm += fa_stick_zeppelin(
            float(wm_d_par),
            float(wm_d_perp),
            float(f_ins[k]),
        ) * float(fracs[k])

    ufa_voxel = ufa_wm * wm_fraction

    frac_arr = np.zeros(3, dtype=np.float32)
    for k in range(min(3, len(fracs))):
        frac_arr[k] = float(fracs[k])

    f_ins_arr = np.zeros(3, dtype=np.float32)
    for k in range(min(3, len(f_ins))):
        f_ins_arr[k] = float(f_ins[k])

    return (
        combined_signal,
        wm_label,
        wm_num_fib,
        odi,
        wm_fraction,
        gm_fraction,
        csf_fraction,
        nd,
        combined_odf.astype(np.float16),
        float(ufa_wm),
        float(ufa_voxel),
        frac_arr,
        float(wm_disp),
        float(wm_d_par),
        float(wm_d_perp),
        float(gm_d_par),
        float(csf_d_par),
        f_ins_arr,
    )
