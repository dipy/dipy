from functools import partial
from pathlib import Path

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from scipy.special import erfc

from dipy.io.utils import save_buan_profiles_hdf5
from dipy.segment.clustering import QuickBundles
from dipy.segment.metricspeed import AveragePointwiseEuclideanMetric
from dipy.tracking.streamline import (
    Streamlines,
    length,
    orient_by_streamline,
    set_number_of_points,
    transform_streamlines,
    values_from_volume,
)
from dipy.utils.deprecator import warning_for_keywords


def peak_values(bundle, peaks, dt, pname, bname, subject, group_id, ind, dir_name):
    """Peak_values function finds the generalized fractional anisotropy (gfa)
        and quantitative anisotropy (qa) values from peaks object (eg: csa) for
        every point on a streamline used while tracking and saves it in hd5
        file.

    Parameters
    ----------
    bundle : string
        Name of bundle being analyzed
    peaks : peaks
        contains peak directions and values
    dt : DataFrame
        DataFrame to be populated
    pname : string
        Name of the dti metric
    bname : string
        Name of bundle being analyzed.
    subject : string
        subject number as a string (e.g. 10001)
    group_id : integer
        which group subject belongs to 1 patient and 0 for control
    ind : integer list
        ind tells which disk number a point belong.
    dir_name : string
        path of output directory

    """

    gfa = peaks.gfa
    anatomical_measures(
        bundle, gfa, dt, pname + "_gfa", bname, subject, group_id, ind, dir_name
    )

    qa = peaks.qa[..., 0]
    anatomical_measures(
        bundle, qa, dt, pname + "_qa", bname, subject, group_id, ind, dir_name
    )


def anatomical_measures(
    bundle, metric, dt, pname, bname, subject, group_id, ind, dir_name
):
    """Calculates dti measure (eg: FA, MD) per point on streamlines and
        save it in hd5 file.

    Parameters
    ----------
    bundle : string
        Name of bundle being analyzed
    metric : matrix of float values
        dti metric e.g. FA, MD
    dt : DataFrame
        DataFrame to be populated
    pname : string
        Name of the dti metric
    bname : string
        Name of bundle being analyzed.
    subject : string
        subject number as a string (e.g. 10001)
    group_id : integer
        which group subject belongs to 1 for patient and 0 control
    ind : integer list
        ind tells which disk number a point belong.
    dir_name : string
        path of output directory

    """
    values = map_coordinates(metric, bundle.get_data().T, order=1)
    n_values = len(values)

    dt["streamline"] = np.repeat(np.arange(len(bundle)), bundle._lengths)
    dt["disk"] = np.asarray(ind)[:n_values] + 1
    dt["subject"] = [subject] * n_values
    dt[pname] = values
    dt["group"] = [group_id] * n_values

    file_name = f"{bname}_{pname}"

    save_buan_profiles_hdf5(Path(dir_name) / file_name, dt)


def assignment_map(target_bundle, model_bundle, no_disks):
    """
    Calculates assignment maps of the target bundle with reference to
    model bundle centroids.

    See :footcite:p:`Chandio2020a` for further details about the method.

    Parameters
    ----------
    target_bundle : Streamlines
        target bundle extracted from subject data in common space
    model_bundle : Streamlines
        atlas bundle used as reference
    no_disks : integer, optional
        Number of disks used for dividing bundle into disks.

    Returns
    -------
    dist : ndarray
        Distance of each target bundle point to its nearest model bundle
        centroid point.
    indx : ndarray
        Assignment map of the target bundle streamline point indices to the
        model bundle centroid points.

    References
    ----------
    .. footbibliography::

    """

    mbundle_streamlines = set_number_of_points(model_bundle, nb_points=no_disks)

    metric = AveragePointwiseEuclideanMetric()
    qb = QuickBundles(threshold=85.0, metric=metric)
    clusters = qb.cluster(mbundle_streamlines)
    centroids = Streamlines(clusters.centroids)

    dist, indx = cKDTree(centroids.get_data(), 1).query(
        target_bundle.get_data(), k=1, workers=-1
    )

    return dist, indx


def _disk_weighted_means(values, dist, indx, no_disks):
    """Inverse-distance-weighted mean of ``values`` within each disk.

    Parameters
    ----------
    values : ndarray, shape (n_points,)
        Metric value at each bundle point.
    dist : ndarray, shape (n_points,)
        Distance of each point to its assigned centroid point.
    indx : ndarray, shape (n_points,)
        Disk index assigned to each point.
    no_disks : int
        Number of disks.

    Returns
    -------
    profile : ndarray, shape (no_disks,)
        Weighted mean per disk, NaN for disks without valid points.

    """
    valid = ~np.isnan(values)
    indx = np.asarray(indx)[valid]
    weights = 1 / (np.asarray(dist)[valid] + 1e-8)
    # Points assigned to a secondary model cluster get indices >= no_disks;
    # they are dropped by the slicing below, as in the original per-disk loop.
    weighted_sum = np.bincount(
        indx, weights=weights * values[valid], minlength=no_disks
    )
    weight_sum = np.bincount(indx, weights=weights, minlength=no_disks)
    weighted_sum, weight_sum = weighted_sum[:no_disks], weight_sum[:no_disks]
    profile = np.full(no_disks, np.nan)
    occupied = weight_sum > 0
    profile[occupied] = weighted_sum[occupied] / weight_sum[occupied]
    return profile


def buan_profile(
    model_bundle, bundle, orig_bundle, metric, affine, *, no_disks=100, assignment=None
):
    """
    Create BUAN weighted mean bundle profiles (lite).

    See :footcite:p:`Chandio2020a` and :footcite:p:`chandio2024bundle`
    for further details about the method.

    Parameters
    ----------
    model_bundle : Streamlines
        The atlas/template bundle used as the along-tract reference.
        Must be in the same space as ``bundle`` (common/MNI space).
    bundle : Streamlines
        The subject bundle in common space (e.g., MNI). Used for segment
        assignment against the model centroids.
    orig_bundle : Streamlines
        The same subject bundle in native/world (RAS) space. Used for
        sampling the metric volume. Must correspond point-for-point to
        ``bundle``.
    metric : ndarray
        3-D scalar volume (e.g., FA) in the same voxel space as ``affine``.
    affine : ndarray
        Voxel-to-world affine of the metric volume (as returned by
        ``nib.load(...).affine``). Used to convert ``orig_bundle`` from
        world to voxel coordinates for metric interpolation.
    no_disks : int, optional
        Number of alongtract segments/disks used for dividing bundle into
        segments.
    assignment : tuple of ndarray, optional
        ``(dist, indx)`` as returned by
        ``assignment_map(bundle, model_bundle, no_disks)``. Pass it to reuse
        the same assignment across several metrics; it is computed when
        omitted.

    Returns
    -------
    bundle_profile : ndarray, shape (no_disks,)
        Inverse-distance-weighted mean metric value for each disk segment.
        Disks with no valid data points are set to NaN.

    References
    ----------
    .. footbibliography::

    """

    if len(model_bundle) == 0 or len(bundle) == 0 or len(orig_bundle) == 0:
        raise ValueError("One of the bundles contains no streamlines")

    if assignment is None:
        assignment = assignment_map(bundle, model_bundle, no_disks)
    dist, indx = assignment
    transformed_orig_bundle = transform_streamlines(orig_bundle, np.linalg.inv(affine))
    values = map_coordinates(metric, transformed_orig_bundle.get_data().T, order=1)

    return _disk_weighted_means(values, dist, indx, no_disks)


def _random_intercept_reml(log_gamma, n, s, q, g, n_obs):
    """Profiled REML criterion of ``y ~ group + (1 | subject)`` per segment.

    Parameters
    ----------
    log_gamma : ndarray, shape (n_segments,)
        Log of the ratio between the random-intercept variance and the
        residual variance. ``-inf`` gives a zero random-intercept variance.
    n, s, q : ndarray, shape (n_segments, n_subjects)
        Number of observations, sum and sum of squares of the response for
        each subject in each segment.
    g : ndarray, shape (n_subjects,)
        Group indicator of each subject.
    n_obs : ndarray, shape (n_segments,)
        Number of observations in each segment.

    Returns
    -------
    criterion : ndarray, shape (n_segments,)
        Negative profiled REML log-likelihood, up to a constant.
    beta : ndarray, shape (n_segments, 2)
        Generalized least squares intercept and group effect.
    rvr : ndarray, shape (n_segments,)
        Generalized residual sum of squares.

    """
    gamma = np.exp(log_gamma)[:, None]
    d = 1 + n * gamma
    w = n / d
    sd = s / d
    a = w.sum(axis=1)
    b = w @ g
    c = w @ (g * g)
    u = sd.sum(axis=1)
    v = sd @ g
    yvy = np.sum(q - gamma * s * sd, axis=1)
    det = a * c - b * b
    beta = np.stack([(c * u - b * v) / det, (a * v - b * u) / det], axis=1)
    rvr = yvy - beta[:, 0] * u - beta[:, 1] * v
    criterion = 0.5 * ((n_obs - 2) * np.log(rvr) + np.log(d).sum(axis=1) + np.log(det))
    return criterion, beta, rvr


def _reml_criterion(log_gamma, n, s, q, g, n_obs):
    """Negative profiled REML log-likelihood only.

    Parameters
    ----------
    log_gamma : ndarray, shape (n_segments,)
        Log of the ratio between the random-intercept variance and the
        residual variance.
    n, s, q : ndarray, shape (n_segments, n_subjects)
        Number of observations, sum and sum of squares of the response for
        each subject in each segment.
    g : ndarray, shape (n_subjects,)
        Group indicator of each subject.
    n_obs : ndarray, shape (n_segments,)
        Number of observations in each segment.

    Returns
    -------
    criterion : ndarray, shape (n_segments,)
        First output of :func:`_random_intercept_reml`.

    """
    return _random_intercept_reml(log_gamma, n, s, q, g, n_obs)[0]


def _group_effect_variance(log_gamma, n, s, g, n_obs, beta, rvr):
    """Variance of the group effect from the observed REML information.

    The covariance of the fixed effects is the inverse of the joint Hessian
    of the REML log-likelihood with respect to the fixed effects and the
    variance ratio. Near a zero random-intercept variance the cross terms are
    not negligible, so the simpler ``scale * inv(X' V^-1 X)`` would understate
    the variance.

    When the joint Hessian is not positive definite, which happens when the
    variance ratio is on the zero boundary, it is not an information matrix.
    The fixed-effect block alone is used then, which gives
    ``scale * inv(X' X)``.

    Parameters
    ----------
    log_gamma : ndarray, shape (n_segments,)
        Log variance ratio at the REML optimum.
    n, s : ndarray, shape (n_segments, n_subjects)
        Number of observations and sum of the response per subject.
    g : ndarray, shape (n_subjects,)
        Group indicator of each subject.
    n_obs : ndarray, shape (n_segments,)
        Number of observations in each segment.
    beta : ndarray, shape (n_segments, 2)
        Intercept and group effect at the REML optimum.
    rvr : ndarray, shape (n_segments,)
        Generalized residual sum of squares at the REML optimum.

    Returns
    -------
    var_beta : ndarray, shape (n_segments,)
        Variance of the group effect.

    """
    gamma = np.exp(log_gamma)[:, None]
    d = 1 + n * gamma
    x = np.stack([np.ones_like(g), g], axis=1)
    xx = x[:, :, None] * x[:, None, :]
    e = s - n * (beta[:, :1] + beta[:, 1:] * g)
    n_res = (n_obs - 2)[:, None]

    xvx = np.tensordot(n / d, xx, axes=1)
    dxvx = np.tensordot(-(n**2) / d**2, xx, axes=1)
    d2xvx = np.tensordot(2 * n**3 / d**3, xx, axes=1)
    inv_xvx = np.linalg.inv(xvx)
    first = inv_xvx @ dxvx

    # Second derivatives of the REML deviance with respect to (beta, gamma).
    rvr_g = -np.sum(e * e / d**2, axis=1)
    rvr_gg = 2 * np.sum(n * e * e / d**3, axis=1)
    h = np.empty((len(n), 3, 3))
    h[:, :2, :2] = 2 * n_res[:, :, None] * xvx / rvr[:, None, None]
    h[:, :2, 2] = 2 * n_res * ((n * e / d**2) @ x) / rvr[:, None]
    h[:, 2, :2] = h[:, :2, 2]
    h[:, 2, 2] = (
        n_res[:, 0] * (rvr_gg / rvr - (rvr_g / rvr) ** 2)
        - np.sum(n**2 / d**2, axis=1)
        + np.trace(inv_xvx @ d2xvx, axis1=1, axis2=2)
        - np.trace(first @ first, axis1=1, axis2=2)
    )
    var_joint = 2 * np.linalg.inv(h)[:, 1, 1]
    var_fixed = 2 * np.linalg.inv(h[:, :2, :2])[:, 1, 1]
    # On the zero-variance boundary the deviance can be concave along the
    # variance ratio. Inverting that Hessian shrinks the variance of the group
    # effect by orders of magnitude instead of inflating it.
    positive = np.all(np.linalg.eigvalsh(h) > 0, axis=1)
    return np.where(positive, var_joint, var_fixed)


def _reml_group_pvalues(n, s, q, g, n_obs):
    """Fit the REML random-intercept model and test the group effect.

    The REML criterion is evaluated on a coarse grid of log variance ratios
    first, so that the golden-section refinement starts inside the bracket of
    the global minimum instead of assuming a unimodal criterion. A zero
    random-intercept variance is kept when it is at least as good as the
    refined optimum.

    Parameters
    ----------
    n, s, q : ndarray, shape (n_segments, n_subjects)
        Number of observations, sum and sum of squares of the response for
        each subject in each segment. Each segment must have a positive
        residual variance.
    g : ndarray, shape (n_subjects,)
        Group indicator of each subject.
    n_obs : ndarray, shape (n_segments,)
        Number of observations in each segment.

    Returns
    -------
    pvalues : ndarray, shape (n_segments,)
        Two-sided Wald p-value of the group effect in each segment.

    """
    n_segments = len(n)
    criterion = partial(_reml_criterion, n=n, s=s, q=q, g=g, n_obs=n_obs)

    grid = np.arange(-25.0, 12.5, 0.5)
    grid_values = np.stack([criterion(np.full(n_segments, t)) for t in grid])
    best = np.argmin(grid_values, axis=0)
    lo = grid[np.maximum(best - 1, 0)]
    hi = grid[np.minimum(best + 1, len(grid) - 1)]

    inv_phi = (np.sqrt(5) - 1) / 2
    x1 = hi - inv_phi * (hi - lo)
    x2 = lo + inv_phi * (hi - lo)
    f1, f2 = criterion(x1), criterion(x2)
    for _ in range(60):
        left = f1 < f2
        hi = np.where(left, x2, hi)
        lo = np.where(left, lo, x1)
        x2_new = np.where(left, x1, lo + inv_phi * (hi - lo))
        x1_new = np.where(left, hi - inv_phi * (hi - lo), x2)
        f_new = criterion(np.where(left, x1_new, x2_new))
        f1, f2 = np.where(left, f_new, f2), np.where(left, f1, f_new)
        x1, x2 = x1_new, x2_new
    log_gamma = (lo + hi) / 2

    at_zero = criterion(np.full(n_segments, -np.inf))
    log_gamma = np.where(at_zero <= criterion(log_gamma), -np.inf, log_gamma)

    _, beta, rvr = _random_intercept_reml(log_gamma, n, s, q, g, n_obs)
    var_beta = _group_effect_variance(log_gamma, n, s, g, n_obs, beta, rvr)
    return erfc(np.abs(beta[:, 1]) / np.sqrt(2 * var_beta))


def lmm_group_pvalues(values, group, subject, segment, *, n_segments=None):
    """Group-effect p-values of a random-intercept linear mixed model.

    Fits ``values ~ group + (1 | subject)`` by restricted maximum likelihood
    (REML) independently within each along-tract segment and returns the Wald
    p-value of the group effect, as used by BUAN :footcite:p:`Chandio2020a`.
    The model is the one of ``statsmodels.formula.api.mixedlm(...).fit()``.

    The group indicator is constant within a subject, so the REML criterion
    only depends on the per-subject count, sum and sum of squares of the
    response. It is minimized over the variance ratio of each segment with a
    vectorized grid search refined by golden-section search, which is orders
    of magnitude faster than a generic mixed model solver.

    Parameters
    ----------
    values : array_like, shape (n_points,)
        Response (e.g. FA) at each point.
    group : array_like, shape (n_points,)
        Group of the subject each point belongs to (0 for control, 1 for
        patient).
    subject : array_like, shape (n_points,)
        Subject label of each point.
    segment : array_like of int, shape (n_points,)
        Zero-based segment (disk) index of each point. Points with an index
        outside ``[0, n_segments)`` are ignored.
    n_segments : int, optional
        Number of segments. When not given, it is the largest segment index
        plus one.

    Returns
    -------
    pvalues : ndarray, shape (n_segments,)
        Two-sided Wald p-value of the group effect in each segment. It is NaN
        in segments where the response has no residual variance, e.g. when
        it is constant.

    Raises
    ------
    ValueError
        If no point is valid, if a segment has fewer than 10 valid points or
        fewer than two subjects in one of the two groups, or if the group of
        a subject is not constant.

    Notes
    -----
    Points with a NaN or infinite value or group are dropped before fitting,
    as the formula interface of ``statsmodels`` does.

    References
    ----------
    .. footbibliography::

    """
    values = np.asarray(values, dtype=float)
    group = np.asarray(group, dtype=float)
    segment = np.asarray(segment)
    subject = np.asarray(subject)
    if n_segments is None:
        n_segments = int(segment.max()) + 1 if segment.size else 0

    keep = (
        np.isfinite(values)
        & np.isfinite(group)
        & (segment >= 0)
        & (segment < n_segments)
    )
    if not keep.any():
        raise ValueError(
            "No valid point: all values are NaN or all segment indices are "
            f"outside [0, {n_segments})"
        )
    values, group, segment = values[keep], group[keep], segment[keep]
    _, subject = np.unique(subject[keep], return_inverse=True)
    n_subjects = subject.max() + 1
    key = segment.astype(np.intp) * n_subjects + subject
    size = n_segments * n_subjects

    n = np.bincount(key, minlength=size).reshape(n_segments, n_subjects)
    n_obs = n.sum(axis=1)
    small = np.flatnonzero(n_obs < 10)
    if small.size:
        raise ValueError(
            "Dataset for Linear Mixed Model is too small: fewer than 10 valid "
            f"points in segment(s) {small.tolist()}"
        )

    n_per_subject = np.bincount(subject, minlength=n_subjects)
    g = np.bincount(subject, weights=group, minlength=n_subjects) / n_per_subject
    if not np.allclose(g[subject], group):
        raise ValueError("The group of each subject must be constant")
    levels = np.unique(g)
    if len(levels) != 2:
        raise ValueError(f"Expected two groups, found {len(levels)}")
    present = (n > 0).astype(int)
    per_group = np.stack([present @ (g == lvl) for lvl in levels], axis=1)
    lacking = np.flatnonzero(np.any(per_group < 2, axis=1))
    if lacking.size:
        raise ValueError(
            "Each segment needs at least two subjects with valid points in each "
            "of the two groups, which is not the case of segment(s) "
            f"{lacking.tolist()}"
        )

    n = n.astype(float)
    s = np.bincount(key, weights=values, minlength=size).reshape(n.shape)
    q = np.bincount(key, weights=values * values, minlength=size).reshape(n.shape)

    # Without residual variance (e.g. a constant segment) the REML criterion
    # is unbounded and the group effect cannot be tested.
    with np.errstate(divide="ignore", invalid="ignore"):
        _, _, rss = _random_intercept_reml(
            np.full(n_segments, -np.inf), n, s, q, g, n_obs
        )
    fit = rss > 1e-12 * q.sum(axis=1)
    pvalues = np.full(n_segments, np.nan)
    if fit.any():
        pvalues[fit] = _reml_group_pvalues(n[fit], s[fit], q[fit], g, n_obs[fit])
    return pvalues


def _as_streamlines(bundle):
    """Return ``bundle`` as a Streamlines object."""
    if isinstance(bundle, Streamlines):
        return bundle
    return Streamlines(bundle)


def get_centroid(bundle, *, n_points=50, threshold=100.0):
    """Compute a representative QuickBundles centroid for a bundle.

    Parameters
    ----------
    bundle : Streamlines
        Input streamline bundle.
    n_points : int, optional
        Number of points used to resample streamlines before clustering.
    threshold : float, optional
        QuickBundles clustering threshold.

    Returns
    -------
    centroid : ndarray, shape (n_points, 3)
        Representative centroid streamline.

    """
    bundle = _as_streamlines(bundle)
    if len(bundle) == 0:
        raise ValueError("Bundle contains no streamlines")

    resampled = set_number_of_points(bundle, nb_points=n_points)
    metric = AveragePointwiseEuclideanMetric()
    qb = QuickBundles(threshold=threshold, metric=metric)
    clusters = qb.cluster(resampled)
    centroids = Streamlines(clusters.centroids)

    if len(centroids) == 0:
        raise ValueError("QuickBundles did not generate a centroid")

    return centroids[np.argmax(length(centroids))]


def get_n_segment_by_length(bundle, *, segment_length=5.0):
    """Estimate the number of along-tract segments from bundle length.

    Parameters
    ----------
    bundle : Streamlines
        Input streamline bundle.
    segment_length : float, optional
        Desired segment length in millimeters.

    Returns
    -------
    n_segments : int
        Number of along-tract segments.

    """
    if segment_length <= 0:
        raise ValueError("segment_length must be greater than zero")

    bundle_lengths = length(bundle)
    if bundle_lengths.size == 0:
        raise ValueError("Bundle contains no streamlines")

    return max(int(np.round(np.mean(bundle_lengths) / segment_length)), 1)


def _resample_curve_by_arclength(points, n_points):
    """Resample a 3D curve uniformly by arc length."""
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        raise ValueError("At least two points are required")

    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(distances)))
    total_length = cumulative[-1]

    if total_length == 0:
        return np.repeat(points[:1], n_points, axis=0)

    target = np.linspace(0.0, total_length, n_points)
    return np.column_stack(
        [np.interp(target, cumulative, points[:, dim]) for dim in range(3)]
    )


def compute_robust_centroid(
    bundle,
    *,
    segment_length=5.0,
    n_segments=None,
    threshold=100.0,
    extrapolate_prop=0.3,
    method="linear",
):
    """Compute a centroid that covers the full extent of a bundle.

    Parameters
    ----------
    bundle : Streamlines
        Atlas or model bundle.
    segment_length : float, optional
        Desired along-tract segment length in millimeters.
    n_segments : int, optional
        Number of along-tract segments. If provided, this takes precedence
        over ``segment_length``.
    threshold : float, optional
        QuickBundles threshold used to estimate the initial centroid.
    extrapolate_prop : float, optional
        Maximum fraction of the centroid length used for endpoint extension.
    method : {"linear", "spline"}, optional
        Endpoint extension method.

    Returns
    -------
    centroid : ndarray, shape (n_segments, 3)
        Centroid sampled uniformly by arc length.

    """
    bundle = _as_streamlines(bundle)
    if len(bundle) == 0:
        raise ValueError("Bundle contains no streamlines")
    if method not in {"linear", "spline"}:
        raise ValueError("method must be either 'linear' or 'spline'")

    centroid = get_centroid(bundle, n_points=100, threshold=threshold)
    all_points = bundle.get_data()

    start_tangent = centroid[1] - centroid[0]
    end_tangent = centroid[-1] - centroid[-2]
    start_norm = np.linalg.norm(start_tangent)
    end_norm = np.linalg.norm(end_tangent)

    if start_norm == 0 or end_norm == 0:
        if n_segments is None:
            n_segments = get_n_segment_by_length(bundle, segment_length=segment_length)
        return _resample_curve_by_arclength(centroid, n_segments)

    start_tangent /= start_norm
    end_tangent /= end_norm

    start_projection = (all_points - centroid[0]) @ start_tangent
    end_projection = (all_points - centroid[-1]) @ end_tangent
    start_extension = max(0.0, -np.min(start_projection))
    end_extension = max(0.0, np.max(end_projection))

    centroid_length = np.sum(np.linalg.norm(np.diff(centroid, axis=0), axis=1))
    max_extension = extrapolate_prop * centroid_length
    start_extension = min(start_extension, max_extension)
    end_extension = min(end_extension, max_extension)

    if method == "linear":
        start_point = centroid[0] - start_tangent * start_extension
        end_point = centroid[-1] + end_tangent * end_extension
        extended = np.vstack((start_point, centroid, end_point))
    else:
        tck, _ = splprep(centroid.T, s=0, k=min(3, len(centroid) - 1))
        start_fraction = start_extension / centroid_length
        end_fraction = end_extension / centroid_length
        t_extended = np.linspace(-start_fraction, 1.0 + end_fraction, 500)
        extended = np.asarray(splev(t_extended, tck)).T

    extended_length = np.sum(np.linalg.norm(np.diff(extended, axis=0), axis=1))
    if n_segments is None:
        n_segments = max(int(np.round(extended_length / segment_length)), 1)

    return _resample_curve_by_arclength(extended, n_segments)


def create_radial_bins(
    radial_distance, *, radial_length=5.0, n_radial=None, merge_threshold=0.2
):
    """Create bins from signed radial distances.

    Parameters
    ----------
    radial_distance : ndarray, shape (n_points,)
        Signed radial position of each atlas point.
    radial_length : float, optional
        Desired radial-bin width in millimeters.
    n_radial : int, optional
        Number of radial bins. If provided, automatic edge-bin merging is
        disabled.
    merge_threshold : float, optional
        Edge bins holding fewer points than ``merge_threshold`` times the
        median count of non-empty bins are merged into their neighbor.

    Returns
    -------
    radial_index : ndarray
        Radial-bin index for each point.
    n_radial : int
        Final number of radial bins.
    radial_edges : ndarray
        Radial-bin boundaries.

    """
    radial_distance = np.asarray(radial_distance, dtype=float)
    if radial_distance.size == 0:
        raise ValueError("radial_distance cannot be empty")

    r_min = np.min(radial_distance)
    r_max = np.max(radial_distance)

    if n_radial is not None:
        n_bins = max(int(n_radial), 1)
    else:
        if radial_length <= 0:
            raise ValueError("radial_length must be greater than zero")
        n_bins = max(int(np.ceil((r_max - r_min) / radial_length)), 1)

    radial_edges = np.linspace(r_min, r_max, n_bins + 1)
    radial_index = np.digitize(radial_distance, radial_edges) - 1
    radial_index = np.clip(radial_index, 0, n_bins - 1)

    if n_radial is None and n_bins > 1:
        counts = np.bincount(radial_index, minlength=n_bins)
        nonzero = counts[counts > 0]
        threshold = np.median(nonzero) * merge_threshold
        remove_first = counts[0] < threshold
        remove_last = counts[-1] < threshold

        if n_bins == 2 and remove_first and remove_last:
            # Both bins are edge bins: merge only the sparser one, otherwise
            # no bin would remain.
            remove_last = counts[-1] < counts[0]
            remove_first = not remove_last

        if remove_first:
            radial_index[radial_index == 0] = 1
            radial_edges = radial_edges[1:]

        if remove_last:
            last_index = n_bins - 1
            radial_index[radial_index == last_index] = last_index - 1
            radial_edges = radial_edges[:-1]

        if remove_first or remove_last:
            n_bins = len(radial_edges) - 1
            radial_index = np.digitize(radial_distance, radial_edges) - 1
            radial_index = np.clip(radial_index, 0, n_bins - 1)

    return radial_index, len(radial_edges) - 1, radial_edges


def get_grid_from_atlas(
    atlas_bundle,
    *,
    segment_length=5.0,
    radial_length=5.0,
    n_segments=None,
    n_radial=None,
    threshold=100.0,
    use_robust_centroid=True,
    robust_method="linear",
):
    """Construct a SPECTRA grid from an atlas bundle.

    Parameters
    ----------
    atlas_bundle : Streamlines
        Atlas or template bundle used to define the SPECTRA grid.
    segment_length : float, optional
        Desired along-tract segment length in millimeters.
    radial_length : float, optional
        Desired radial-bin width in millimeters.
    n_segments : int, optional
        Number of along-tract segments.
    n_radial : int, optional
        Number of radial bins. If ``n_segments`` is given without
        ``n_radial``, a single radial bin is used (1D profile).
    threshold : float, optional
        QuickBundles threshold used to estimate the atlas centroid.
    use_robust_centroid : bool, optional
        If True, use an extended centroid that covers the bundle endpoints.
    robust_method : {"linear", "spline"}, optional
        Endpoint extension method used by ``compute_robust_centroid``.

    Returns
    -------
    s_index : ndarray
        Along-tract assignment for each atlas point.
    r_index : ndarray
        Radial assignment for each atlas point.
    centroid : ndarray
        Atlas centroid.
    radial_vectors : ndarray
        Radial direction at each along-tract segment.
    radial_edges : ndarray
        Radial-bin boundaries.
    segment_length_actual : float
        Mean spacing between neighboring centroid points.
    radial_length_actual : float
        Mean radial-bin width.

    """
    atlas_bundle = _as_streamlines(atlas_bundle)
    if len(atlas_bundle) == 0:
        raise ValueError("Atlas bundle contains no streamlines")

    # 1D mode: a fixed number of segments without a radial size means one bin
    if n_segments is not None and n_radial is None:
        n_radial = 1

    if use_robust_centroid:
        centroid = compute_robust_centroid(
            atlas_bundle,
            segment_length=segment_length,
            n_segments=n_segments,
            threshold=threshold,
            method=robust_method,
        )
    else:
        if n_segments is None:
            n_segments = get_n_segment_by_length(
                atlas_bundle, segment_length=segment_length
            )
        centroid = get_centroid(atlas_bundle, n_points=n_segments, threshold=threshold)

    n_segments_actual = len(centroid)
    atlas_points = atlas_bundle.get_data()
    tree = cKDTree(centroid, copy_data=True)
    _, s_index = tree.query(atlas_points, k=1)

    centroid_length = np.sum(np.linalg.norm(np.diff(centroid, axis=0), axis=1))
    segment_length_actual = centroid_length / max(n_segments_actual - 1, 1)

    tangents = np.gradient(centroid, axis=0)
    tangent_norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangent_norms[tangent_norms == 0] = 1.0
    tangents /= tangent_norms

    radial_vectors = np.zeros((n_segments_actual, 3), dtype=float)
    for segment in range(n_segments_actual):
        points = atlas_points[s_index == segment]
        if len(points) < 2:
            continue

        delta = points - centroid[segment]
        tangent = tangents[segment]
        projected = delta - np.outer(delta @ tangent, tangent)
        covariance = projected.T @ projected
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        radial_vectors[segment] = eigenvectors[:, np.argmax(eigenvalues)]

    radial_norms = np.linalg.norm(radial_vectors, axis=1)
    valid = radial_norms > 0
    if not np.any(valid):
        raise ValueError("Unable to determine radial directions from atlas geometry")

    valid_indices = np.flatnonzero(valid)
    for segment in range(n_segments_actual):
        if valid[segment]:
            continue
        nearest = valid_indices[np.argmin(np.abs(valid_indices - segment))]
        radial_vectors[segment] = radial_vectors[nearest]

    for segment in range(1, n_segments_actual):
        if np.dot(radial_vectors[segment], radial_vectors[segment - 1]) < 0:
            radial_vectors[segment] *= -1

    radial_vectors = gaussian_filter1d(radial_vectors, sigma=1, axis=0)
    radial_norms = np.linalg.norm(radial_vectors, axis=1, keepdims=True)
    radial_norms[radial_norms == 0] = 1.0
    radial_vectors /= radial_norms

    delta = atlas_points - centroid[s_index]
    radial_distance = np.sum(delta * radial_vectors[s_index], axis=1)
    r_index, n_radial_actual, radial_edges = create_radial_bins(
        radial_distance, radial_length=radial_length, n_radial=n_radial
    )
    radial_length_actual = (radial_edges[-1] - radial_edges[0]) / max(
        n_radial_actual, 1
    )

    return (
        s_index,
        r_index,
        centroid,
        radial_vectors,
        radial_edges,
        segment_length_actual,
        radial_length_actual,
    )


def parameterize_bundle(
    bundle,
    centroid,
    radial_vectors,
    radial_edges,
    *,
    mask_threshold=0.2,
    min_count=50,
    max_count=200,
):
    """Map a bundle onto a SPECTRA grid.

    Parameters
    ----------
    bundle : Streamlines
        Subject bundle in the same space as the atlas bundle.
    centroid : ndarray, shape (n_segments, 3)
        Atlas centroid.
    radial_vectors : ndarray, shape (n_segments, 3)
        Atlas radial directions.
    radial_edges : ndarray
        Atlas radial-bin boundaries.
    mask_threshold : float, optional
        Fraction of the median non-empty cell count below which a cell is
        considered sparse.
    min_count : int, optional
        Lower bound of the sparse-cell count cutoff.
    max_count : int, optional
        Upper bound of the sparse-cell count cutoff.

    Returns
    -------
    s_index : ndarray
        Along-tract assignment for each bundle point.
    r_index : ndarray
        Radial assignment for each bundle point.
    s_distance : ndarray
        Distance from each bundle point to the nearest centroid point.
    valid_mask : ndarray
        Boolean mask identifying points retained for profiling.
    counts : ndarray
        Number of points in each SPECTRA grid cell.

    """
    bundle = _as_streamlines(bundle)
    if len(bundle) == 0:
        raise ValueError("Bundle contains no streamlines")

    points = bundle.get_data()
    n_segments = len(centroid)
    n_radial = len(radial_edges) - 1

    tree = cKDTree(centroid, copy_data=True)
    s_distance, s_index = tree.query(points, k=1)

    delta = points - centroid[s_index]
    radial_distance = np.sum(delta * radial_vectors[s_index], axis=1)
    r_index = np.digitize(radial_distance, radial_edges) - 1

    valid_mask = (r_index >= 0) & (r_index < n_radial)
    r_index = np.clip(r_index, 0, n_radial - 1)

    bin_ids = s_index * n_radial + r_index
    counts_flat = np.bincount(bin_ids, minlength=n_segments * n_radial)
    nonzero = counts_flat[counts_flat > 0]

    if nonzero.size:
        sparse_threshold = np.clip(
            np.median(nonzero) * mask_threshold, min_count, max_count
        )
        sparse_bins = np.flatnonzero(counts_flat < sparse_threshold)
        if sparse_bins.size:
            valid_mask[np.isin(bin_ids, sparse_bins)] = False

    counts = counts_flat.reshape(n_segments, n_radial)
    return s_index, r_index, s_distance, valid_mask, counts


class SpectraGrid:
    """SPECTRA grid defined by an atlas bundle.

    See :footcite:p:`Feng2026SPECTRA` for further details about the method.

    The grid is built once from the atlas bundle and can then be applied to
    any number of subject bundles, so users do not have to carry the centroid,
    radial vectors and radial edges between function calls.

    Parameters
    ----------
    atlas_bundle : Streamlines
        Atlas or template bundle used to define the grid.
    segment_length : float, optional
        Desired along-tract segment length in millimeters.
    radial_length : float, optional
        Desired radial-bin width in millimeters.
    n_segments : int, optional
        Number of along-tract segments.
    n_radial : int, optional
        Number of radial bins. If ``n_segments`` is given without
        ``n_radial``, a single radial bin is used (1D profile).
    threshold : float, optional
        QuickBundles threshold used to estimate the atlas centroid.
    use_robust_centroid : bool, optional
        If True, use an extended centroid that covers the bundle endpoints.
    robust_method : {"linear", "spline"}, optional
        Endpoint extension method used by ``compute_robust_centroid``.

    Attributes
    ----------
    centroid : ndarray, shape (n_segments, 3)
        Atlas centroid.
    radial_vectors : ndarray, shape (n_segments, 3)
        Radial direction at each along-tract segment.
    radial_edges : ndarray, shape (n_radial + 1,)
        Radial-bin boundaries.
    n_segments : int
        Number of along-tract segments.
    n_radial : int
        Number of radial bins.
    segment_length_actual : float
        Mean spacing between neighboring centroid points.
    radial_length_actual : float
        Mean radial-bin width.

    References
    ----------
    .. footbibliography::

    """

    def __init__(
        self,
        atlas_bundle,
        *,
        segment_length=5.0,
        radial_length=5.0,
        n_segments=None,
        n_radial=None,
        threshold=100.0,
        use_robust_centroid=True,
        robust_method="linear",
    ):
        (
            _,
            _,
            self.centroid,
            self.radial_vectors,
            self.radial_edges,
            self.segment_length_actual,
            self.radial_length_actual,
        ) = get_grid_from_atlas(
            atlas_bundle,
            segment_length=segment_length,
            radial_length=radial_length,
            n_segments=n_segments,
            n_radial=n_radial,
            threshold=threshold,
            use_robust_centroid=use_robust_centroid,
            robust_method=robust_method,
        )
        self.n_segments = len(self.centroid)
        self.n_radial = len(self.radial_edges) - 1

    def assign(self, bundle, **kwargs):
        """Assign bundle points to the grid.

        Parameters
        ----------
        bundle : Streamlines
            Subject bundle in the same space as the atlas bundle.
        **kwargs : dict, optional
            Sparse-cell masking options passed to ``parameterize_bundle``
            (``mask_threshold``, ``min_count``, ``max_count``).

        Returns
        -------
        s_index, r_index, s_distance, valid_mask, counts
            See ``parameterize_bundle``.

        """
        return parameterize_bundle(
            bundle, self.centroid, self.radial_vectors, self.radial_edges, **kwargs
        )

    def profile(self, bundle, orig_bundle, metric, affine, **kwargs):
        """Create a two-dimensional SPECTRA profile of a subject bundle.

        Parameters
        ----------
        bundle : Streamlines
            Subject bundle in the atlas space. Used for grid assignment.
        orig_bundle : Streamlines
            Corresponding subject bundle in native/world space. Must
            correspond point-for-point to ``bundle``.
        metric : ndarray
            3D scalar volume sampled along ``orig_bundle``.
        affine : ndarray, shape (4, 4)
            Voxel-to-world affine of ``metric``.
        **kwargs : dict, optional
            Sparse-cell masking options passed to ``parameterize_bundle``.

        Returns
        -------
        profile : ndarray, shape (n_segments, n_radial)
            Mean metric value in each grid cell.

        """
        bundle = _as_streamlines(bundle)
        orig_bundle = _as_streamlines(orig_bundle)
        if len(bundle) == 0 or len(orig_bundle) == 0:
            raise ValueError("One of the bundles contains no streamlines")

        s_index, r_index, _, valid_mask, _ = self.assign(bundle, **kwargs)
        return grid_profile(
            orig_bundle,
            s_index,
            r_index,
            valid_mask,
            self.n_segments,
            self.n_radial,
            metric,
            affine,
        )


def spectra_assignment_map(
    target_bundle,
    model_bundle,
    *,
    segment_length=5.0,
    radial_length=5.0,
    n_segments=None,
    n_radial=None,
    threshold=100.0,
    use_robust_centroid=True,
    robust_method="linear",
):
    """Assign bundle points to an atlas-defined SPECTRA grid.

    See :footcite:p:`Feng2026SPECTRA` for further details about the method.

    Parameters
    ----------
    target_bundle : Streamlines
        Subject bundle in common space.
    model_bundle : Streamlines
        Atlas bundle used to define the SPECTRA grid.
    segment_length : float, optional
        Desired along-tract segment length in millimeters.
    radial_length : float, optional
        Desired radial-bin width in millimeters.
    n_segments : int, optional
        Number of along-tract segments.
    n_radial : int, optional
        Number of radial bins.
    threshold : float, optional
        QuickBundles threshold used to estimate the atlas centroid.
    use_robust_centroid : bool, optional
        If True, use an extended centroid that covers the bundle endpoints.
    robust_method : {"linear", "spline"}, optional
        Endpoint extension method used by ``compute_robust_centroid``.

    Returns
    -------
    s_index : ndarray
        Along-tract assignment for each target-bundle point.
    r_index : ndarray
        Radial assignment for each target-bundle point.
    s_distance : ndarray
        Distance from each target-bundle point to the nearest centroid point.
    valid_mask : ndarray
        Boolean mask identifying points retained for profiling.
    counts : ndarray
        Number of points in each SPECTRA grid cell.

    References
    ----------
    .. footbibliography::

    """
    grid = SpectraGrid(
        model_bundle,
        segment_length=segment_length,
        radial_length=radial_length,
        n_segments=n_segments,
        n_radial=n_radial,
        threshold=threshold,
        use_robust_centroid=use_robust_centroid,
        robust_method=robust_method,
    )
    return grid.assign(target_bundle)


def grid_profile(
    orig_bundle,
    s_index,
    r_index,
    valid_mask,
    n_segments,
    n_radial,
    metric,
    affine,
):
    """Compute mean metric values within a SPECTRA grid.

    Parameters
    ----------
    orig_bundle : Streamlines
        Subject bundle in the metric volume's world space.
    s_index : ndarray
        Along-tract assignment for each bundle point.
    r_index : ndarray
        Radial assignment for each bundle point.
    valid_mask : ndarray
        Boolean mask identifying points retained for profiling.
    n_segments : int
        Number of along-tract segments.
    n_radial : int
        Number of radial bins.
    metric : ndarray
        3D scalar volume sampled along the bundle.
    affine : ndarray, shape (4, 4)
        Voxel-to-world affine of ``metric``.

    Returns
    -------
    profile : ndarray, shape (n_segments, n_radial)
        Mean metric value in each SPECTRA grid cell.

    """
    orig_bundle = _as_streamlines(orig_bundle)
    affine_r = np.linalg.inv(affine)
    transformed_orig_bundle = Streamlines(transform_streamlines(orig_bundle, affine_r))
    values = map_coordinates(metric, transformed_orig_bundle.get_data().T, order=1)

    valid = valid_mask & np.isfinite(values)
    s_valid = s_index[valid]
    r_valid = r_index[valid]
    values_valid = values[valid]
    bin_ids = s_valid * n_radial + r_valid

    metric_sum = np.bincount(
        bin_ids, weights=values_valid, minlength=n_segments * n_radial
    )
    counts = np.bincount(bin_ids, minlength=n_segments * n_radial)

    profile = np.full(n_segments * n_radial, np.nan, dtype=float)
    occupied = counts > 0
    profile[occupied] = metric_sum[occupied] / counts[occupied]

    return profile.reshape(n_segments, n_radial)


def spectra_profile(
    model_bundle,
    bundle,
    orig_bundle,
    metric,
    affine,
    *,
    segment_length=5.0,
    radial_length=5.0,
    n_segments=None,
    n_radial=None,
    threshold=100.0,
    use_robust_centroid=True,
    robust_method="linear",
):
    """Create a two-dimensional SPECTRA bundle profile.

    See :footcite:p:`Feng2026SPECTRA` for further details about the method.

    Parameters
    ----------
    model_bundle : Streamlines
        Atlas bundle used to define the SPECTRA grid. Must be in the same
        space as ``bundle``.
    bundle : Streamlines
        Subject bundle in common space. Used for SPECTRA grid assignment.
    orig_bundle : Streamlines
        Corresponding subject bundle in native/world space. Must correspond
        point-for-point to ``bundle``.
    metric : ndarray
        3D scalar volume sampled along ``orig_bundle``.
    affine : ndarray, shape (4, 4)
        Voxel-to-world affine of ``metric``.
    segment_length : float, optional
        Desired along-tract segment length in millimeters.
    radial_length : float, optional
        Desired radial-bin width in millimeters.
    n_segments : int, optional
        Number of along-tract segments.
    n_radial : int, optional
        Number of radial bins.
    threshold : float, optional
        QuickBundles threshold used to estimate the atlas centroid.
    use_robust_centroid : bool, optional
        If True, use an extended centroid that covers the bundle endpoints.
    robust_method : {"linear", "spline"}, optional
        Endpoint extension method used by ``compute_robust_centroid``.

    Returns
    -------
    profile : ndarray
        Two-dimensional bundle profile with shape ``(n_segments, n_radial)``.

    References
    ----------
    .. footbibliography::

    """
    model_bundle = _as_streamlines(model_bundle)
    if len(model_bundle) == 0:
        raise ValueError("One of the bundles contains no streamlines")

    grid = SpectraGrid(
        model_bundle,
        segment_length=segment_length,
        radial_length=radial_length,
        n_segments=n_segments,
        n_radial=n_radial,
        threshold=threshold,
        use_robust_centroid=use_robust_centroid,
        robust_method=robust_method,
    )
    return grid.profile(bundle, orig_bundle, metric, affine)


@warning_for_keywords()
def gaussian_weights(bundle, *, n_points=100, return_mahalnobis=False, stat=np.mean):
    """
    Calculate weights for each streamline/node in a bundle, based on a
    Mahalanobis distance from the core the bundle, at that node (mean, per
    default).

    Parameters
    ----------
    bundle : Streamlines
        The streamlines to weight.
    n_points : int, optional
        The number of points to resample to. *If the `bundle` is an array, this
        input is ignored*.
    return_mahalanobis : bool, optional
        Whether to return the Mahalanobis distance instead of the weights.
    stat : callable, optional.
        The statistic used to calculate the central tendency of streamlines in
        each node. Can be one of {`np.mean`, `np.median`} or other functions
        that have similar API.`

    Returns
    -------
    w : array of shape (n_streamlines, n_points)
        Weights for each node in each streamline, calculated as its relative
        inverse of the Mahalanobis distance, relative to the distribution of
        coordinates at that node position across streamlines.

    """
    # Resample to same length for each streamline:
    bundle = set_number_of_points(bundle, nb_points=n_points)

    # This is the output
    w = np.zeros((len(bundle), n_points))

    # If there's only one fiber here, it gets the entire weighting:
    if len(bundle) == 1:
        if return_mahalnobis:
            return np.array([np.nan])
        else:
            return np.array([1])

    for node in range(n_points):
        # This should come back as a 3D covariance matrix with the spatial
        # variance covariance of this node across the different streamlines
        # This is a 3-by-3 array:
        node_coords = bundle._data[node::n_points]
        c = np.cov(node_coords.T, ddof=0)
        # Reorganize as an upper diagonal matrix for expected Mahalanobis
        # input:
        c = np.array(
            [[c[0, 0], c[0, 1], c[0, 2]], [0, c[1, 1], c[1, 2]], [0, 0, c[2, 2]]]
        )
        # Calculate the mean or median of this node as well
        # delta = node_coords - np.mean(node_coords, 0)
        m = stat(node_coords, 0)
        # In the special case where all the streamlines have the exact same
        # coordinate in this node, the covariance matrix is all zeros, so
        # we can't calculate the Mahalanobis distance, we will instead give
        # each streamline an identical weight, equal to the number of
        # streamlines:
        if np.allclose(c, 0):
            w[:, node] = len(bundle)
            continue
        # Weights are the inverse of the Mahalanobis distance
        delta = node_coords - m
        w[:, node] = np.sqrt(np.einsum("ij,jk,ik->i", delta, np.linalg.inv(c), delta))
    if return_mahalnobis:
        return w
    # weighting is inverse to the distance (the further you are, the less you
    # should be weighted)
    w = 1 / w
    # Normalize before returning, so that the weights in each node sum to 1:
    return w / np.sum(w, 0)


@warning_for_keywords()
def afq_profile(
    data,
    bundle,
    affine,
    *,
    n_points=100,
    profile_stat=np.average,
    orient_by=None,
    weights=None,
    **weights_kwarg,
):
    """
    Calculates a summarized profile of data for a bundle or tract
    along its length.

    Follows the approach outlined in :footcite:p:`Yeatman2012`.

    Parameters
    ----------
    data : 3D volume
        The statistic to sample with the streamlines.

    bundle : StreamLines class instance
        The collection of streamlines (possibly already resampled into an array
         for each to have the same length) with which we are resampling. See
         Note below about orienting the streamlines.
    affine : array_like (4, 4)
        The mapping from voxel coordinates to streamline points.
        The voxel_to_rasmm matrix, typically from a NIFTI file.
    n_points: int, optional
        The number of points to sample along the bundle. Default: 100.
    orient_by: streamline, optional
        A streamline to use as a standard to orient all of the streamlines in
        the bundle according to.
    weights : 1D array or 2D array or callable, optional
        Weight each streamline (1D) or each node (2D) when calculating the
        tract-profiles. Must sum to 1 across streamlines (in each node if
        relevant). If callable, this is a function that calculates weights.
        When using ``gaussian_weights`` directly, its node count matches
        ``n_points``. Other callables receive the bundle and ``weights_kwarg``.
    profile_stat : callable, optional
        The statistic used to average the profile across streamlines.
        If weights is not None, this must take weights as a keyword argument.
        The default, np.average, is the same as np.mean but takes weights
        as a keyword argument.
    weights_kwarg : key-word arguments
        Additional key-word arguments to pass to the weight-calculating
        function. Only to be used if weights is a callable.

    Returns
    -------
    ndarray : a 1D array with the profile of `data` along the length of
        `bundle`

    Notes
    -----
    Before providing a bundle as input to this function, you will need to make
    sure that the streamlines in the bundle are all oriented in the same
    orientation relative to the bundle (use :func:`orient_by_streamline`).

    References
    ----------
    .. footbibliography::

    """
    if orient_by is not None:
        bundle = orient_by_streamline(bundle, orient_by)
    if affine is None:
        affine = np.eye(4)
    if len(bundle) == 0:
        raise ValueError("The bundle contains no streamlines")

    # Resample each streamline to the same number of points:
    fgarray = set_number_of_points(bundle, nb_points=n_points)

    # Extract the values
    values = np.array(values_from_volume(data, fgarray, affine))

    if weights is not None:
        if callable(weights):
            if weights is gaussian_weights:
                weights_kwarg["n_points"] = n_points
            weights = weights(bundle, **weights_kwarg)
        else:
            # We check that weights *always sum to 1 across streamlines*:
            if not np.allclose(np.sum(weights, 0), np.ones(n_points)):
                raise ValueError(
                    "The sum of weights across streamlines", " must be equal to 1"
                )

        return profile_stat(values, weights=weights, axis=0)
    else:
        return profile_stat(values, axis=0)
