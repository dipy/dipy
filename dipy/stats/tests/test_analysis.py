import numpy as np
import numpy.testing as npt
import pytest
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import mahalanobis

from dipy.stats.analysis import (
    SpectraGrid,
    afq_profile,
    assignment_map,
    buan_profile,
    compute_robust_centroid,
    create_radial_bins,
    gaussian_weights,
    get_grid_from_atlas,
    lmm_group_pvalues,
    parameterize_bundle,
    spectra_assignment_map,
    spectra_profile,
)
from dipy.tracking.streamline import Streamlines, set_number_of_points


def test_gaussian_weights():
    # Some bogus x,y,z coordinates
    x = np.arange(10).astype(float)
    y = np.arange(10).astype(float)
    z = np.arange(10).astype(float)

    # Create a distribution for which we can predict the weights we would
    # expect to get:
    bundle = Streamlines([np.array([x, y, z]).T + 1, np.array([x, y, z]).T - 1])
    # In this case, all nodes receives an equal weight of 0.5:
    w = gaussian_weights(bundle, n_points=10)
    npt.assert_almost_equal(w, np.ones((len(bundle), 10)) * 0.5)

    # Test when asked to return Mahalanobis, instead of weights
    w = gaussian_weights(bundle, n_points=10, return_mahalnobis=True)
    npt.assert_almost_equal(w, np.ones((len(bundle), 10)))

    # Here, some nodes are twice as far from the mean as others
    bundle = Streamlines(
        [
            np.array([x, y, z]).T + 2,
            np.array([x, y, z]).T + 1,
            np.array([x, y, z]).T - 1,
            np.array([x, y, z]).T - 2,
        ]
    )
    w = gaussian_weights(bundle, n_points=10)

    # And their weights should be halved:
    npt.assert_almost_equal(w[0], w[1] / 2)
    npt.assert_almost_equal(w[-1], w[2] / 2)

    # Test the situation where all the streamlines have an identical node:
    arr1 = np.array([x, y, z]).T + 2
    arr2 = np.array([x, y, z]).T + 1
    arr3 = np.array([x, y, z]).T - 1
    arr4 = np.array([x, y, z]).T - 2

    arr1[0] = np.array([1, 1, 1])
    arr2[0] = np.array([1, 1, 1])
    arr3[0] = np.array([1, 1, 1])
    arr4[0] = np.array([1, 1, 1])

    bundle_w_id_node = Streamlines([arr1, arr2, arr3, arr4])
    w = gaussian_weights(Streamlines(bundle_w_id_node), n_points=10)
    # For this case, the result should be a weight of 1/n_streamlines in that
    # node for all streamlines:
    npt.assert_equal(
        w[:, 0], np.ones(len(bundle_w_id_node)) * 1 / len(bundle_w_id_node)
    )

    # Test the situation where all the streamlines are copies of each other:
    bundle_w_copies = Streamlines([bundle[0], bundle[0], bundle[0], bundle[0]])
    w = gaussian_weights(bundle_w_copies, n_points=10)
    # In this case, the entire array should be equal to 1/n_streamlines:
    npt.assert_equal(w, np.ones(w.shape) * 1 / len(bundle_w_id_node))

    # Test with bundle of length 1:
    bundle_len_1 = Streamlines([bundle[0]])
    w = gaussian_weights(bundle_len_1, n_points=10)
    npt.assert_equal(w, np.ones(w.shape))

    bundle_len_1 = Streamlines([bundle[0]])
    w = gaussian_weights(bundle_len_1, n_points=10, return_mahalnobis=True)
    npt.assert_equal(w, np.ones(w.shape) * np.nan)


def test_afq_profile():
    data = np.ones((10, 10, 10))
    bundle = Streamlines()
    bundle.extend(np.array([[[0, 0.0, 0], [1, 0.0, 0.0], [2, 0.0, 0.0]]]))
    bundle.extend(np.array([[[0, 0.0, 0.0], [1, 0.0, 0], [2, 0, 0.0]]]))

    profile = afq_profile(data, bundle, np.eye(4))
    npt.assert_equal(profile, np.ones(100))

    profile = afq_profile(data, bundle, np.eye(4), n_points=10, weights=None)
    npt.assert_equal(profile, np.ones(10))

    profile = afq_profile(
        data, bundle, np.eye(4), weights=gaussian_weights, stat=np.median
    )

    npt.assert_equal(profile, np.ones(100))

    profile = afq_profile(
        data,
        bundle,
        np.eye(4),
        orient_by=bundle[0],
        weights=gaussian_weights,
        stat=np.median,
    )

    npt.assert_equal(profile, np.ones(100))

    profile = afq_profile(data, bundle, np.eye(4), n_points=10, weights=None)
    npt.assert_equal(profile, np.ones(10))

    profile = afq_profile(
        data, bundle, np.eye(4), n_points=10, weights=np.ones((2, 10)) * 0.5
    )
    npt.assert_equal(profile, np.ones(10))

    profile = afq_profile(data, bundle, np.eye(4), n_points=10, stat=np.median)
    npt.assert_equal(profile, np.ones(10))

    # Disallow setting weights that don't sum to 1 across fibers/nodes:
    npt.assert_raises(
        ValueError,
        afq_profile,
        data,
        bundle,
        np.eye(4),
        n_points=10,
        weights=np.ones((2, 10)) * 0.6,
    )

    # Test using an affine:
    affine = np.eye(4)
    affine[:, 3] = [-1, 100, -20, 1]
    # Transform the streamlines:
    bundle._data = bundle._data + affine[:3, 3]
    profile = afq_profile(data, bundle, affine, n_points=10, weights=None)

    npt.assert_equal(profile, np.ones(10))

    # Test for error-handling:
    empty_bundle = Streamlines([])
    npt.assert_raises(ValueError, afq_profile, data, empty_bundle, np.eye(4))


def test_afq_profile_gaussian_weights_node_count():
    data = np.ones((10, 10, 10))
    streamline = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    bundle = Streamlines([streamline, streamline.copy()])
    profile = afq_profile(
        data,
        bundle,
        np.eye(4),
        n_points=10,
        weights=gaussian_weights,
        stat=np.median,
    )
    npt.assert_allclose(profile, np.ones(10))


def test_afq_profile_custom_weight_callable():
    data = np.ones((10, 10, 10))
    streamline = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    bundle = Streamlines([streamline, streamline.copy()])

    def weights(streamlines):
        return np.full(len(streamlines), 1 / len(streamlines))

    profile = afq_profile(data, bundle, np.eye(4), n_points=10, weights=weights)
    npt.assert_allclose(profile, np.ones(10))


def test_buan_profile():
    data = np.ones((40, 40, 40), dtype=float)

    # Create 10 streamlines
    n_pts = 20
    x = np.linspace(5, 34, n_pts)
    y0 = 20.0
    z0 = 20.0
    base = np.vstack([x, np.ones(n_pts) * y0, np.ones(n_pts) * z0]).T

    bundle = Streamlines([base + np.array([0, i, 0]) for i in range(10)])
    model_bundle = Streamlines([base + np.array([0, -i, 0]) for i in range(10)])
    orig_bundle = Streamlines([base + np.array([0, i, 0]) for i in range(10)])

    affine = np.eye(4)

    profile = buan_profile(model_bundle, bundle, orig_bundle, data, affine, no_disks=10)
    npt.assert_equal(profile.shape, (10,))
    npt.assert_almost_equal(profile, np.ones(10))

    # Test with a different number of disks/segments
    profile = buan_profile(model_bundle, bundle, orig_bundle, data, affine, no_disks=5)
    npt.assert_equal(profile.shape, (5,))
    npt.assert_almost_equal(profile, np.ones(5))

    # Test NaN handling: if data is all NaNs, output should be all NaNs
    data_nan = np.ones((40, 40, 40), dtype=float) * np.nan
    profile = buan_profile(
        model_bundle, bundle, orig_bundle, data_nan, affine, no_disks=10
    )
    npt.assert_equal(profile.shape, (10,))
    npt.assert_equal(np.all(np.isnan(profile)), True)

    # Test error-handling: empty bundle should raise
    empty_bundle = Streamlines([])
    npt.assert_raises(
        ValueError,
        buan_profile,
        model_bundle,
        empty_bundle,
        empty_bundle,
        data,
        affine,
        no_disks=10,
    )


def test_gaussian_weights_matches_mahalanobis():
    rng = np.random.default_rng(1234)
    n_points = 15
    bundle = Streamlines(
        [
            np.cumsum(rng.normal(size=(n_points, 3)), axis=0) + rng.normal(size=3)
            for _ in range(40)
        ]
    )
    resampled = set_number_of_points(bundle, nb_points=n_points)

    expected = np.zeros((len(bundle), n_points))
    for node in range(n_points):
        node_coords = resampled._data[node::n_points]
        c = np.triu(np.cov(node_coords.T, ddof=0))
        m = np.mean(node_coords, 0)
        for fn in range(len(bundle)):
            expected[fn, node] = mahalanobis(node_coords[fn], m, np.linalg.inv(c))

    w = gaussian_weights(bundle, n_points=n_points, return_mahalnobis=True)
    npt.assert_allclose(w, expected, rtol=1e-10)

    w = gaussian_weights(bundle, n_points=n_points)
    npt.assert_allclose(w, (1 / expected) / np.sum(1 / expected, 0), rtol=1e-10)


def test_buan_profile_matches_per_disk_loop():
    rng = np.random.default_rng(42)
    data = rng.random((40, 40, 40))
    data[:12] = np.nan

    n_pts = 30
    x = np.linspace(5, 34, n_pts)
    base = np.vstack([x, np.full(n_pts, 20.0), np.full(n_pts, 20.0)]).T
    bundle = Streamlines(
        [base + rng.normal(scale=2, size=(n_pts, 3)) for _ in range(25)]
    )
    model_bundle = Streamlines([base + np.array([0, i, 0]) for i in range(10)])
    affine = np.eye(4)

    for no_disks in (5, 10, 40):
        dist, indx = assignment_map(bundle, model_bundle, no_disks)
        values = map_coordinates(data, bundle.get_data().T, order=1)
        weights = 1 / (dist + 1e-8)
        expected = np.full(no_disks, np.nan)
        for i in range(no_disks):
            mask = (indx == i) & ~np.isnan(values)
            if np.any(mask):
                expected[i] = np.sum(weights[mask] * values[mask]) / np.sum(
                    weights[mask]
                )

        profile = buan_profile(
            model_bundle, bundle, bundle, data, affine, no_disks=no_disks
        )
        npt.assert_allclose(profile, expected, rtol=1e-10)
        assert np.isnan(profile).any()

        reused = buan_profile(
            model_bundle,
            bundle,
            bundle,
            data,
            affine,
            no_disks=no_disks,
            assignment=(dist, indx),
        )
        npt.assert_array_equal(reused, profile)


def test_compute_robust_centroid():
    x = np.linspace(0, 20, 21)
    bundle = Streamlines(
        [
            np.column_stack((x, np.full_like(x, y), np.zeros_like(x)))
            for y in [-2, -1, 0, 1, 2]
        ]
    )

    centroid = compute_robust_centroid(bundle, n_segments=10)

    assert centroid.shape == (10, 3)
    npt.assert_allclose(centroid[:, 1], 0, atol=1e-6)
    npt.assert_allclose(centroid[:, 2], 0, atol=1e-6)


def test_create_radial_bins():
    radial_distance = np.array([-2, -1, 0, 1, 2])

    r_index, n_radial, r_edges = create_radial_bins(radial_distance, n_radial=3)

    assert n_radial == 3
    assert len(r_edges) == 4
    assert np.all(r_index >= 0)
    assert np.all(r_index < n_radial)


def test_get_grid_from_atlas():
    x = np.linspace(0, 20, 21)
    bundle = Streamlines(
        [
            np.column_stack((x, np.full_like(x, y), np.zeros_like(x)))
            for y in [-2, -1, 0, 1, 2]
        ]
    )

    result = get_grid_from_atlas(bundle, n_segments=10, n_radial=3)
    s_index, r_index, centroid, radial_vectors, r_edges, s_len, r_len = result

    assert centroid.shape == (10, 3)
    assert radial_vectors.shape == (10, 3)
    assert len(r_edges) == 4
    assert np.all(s_index >= 0)
    assert np.all(s_index < 10)
    assert np.all(r_index >= 0)
    assert np.all(r_index < 3)
    assert s_len > 0
    assert r_len > 0

    npt.assert_allclose(np.linalg.norm(radial_vectors, axis=1), 1, atol=1e-6)


def test_parameterize_bundle():
    x = np.linspace(0, 20, 21)

    model_bundle = Streamlines(
        [
            np.column_stack((x, np.full_like(x, y), np.zeros_like(x)))
            for y in [-2, -1, 0, 1, 2]
        ]
    )

    target_bundle = Streamlines(
        [np.column_stack((x, np.full_like(x, y), np.zeros_like(x))) for y in [-1, 0, 1]]
    )

    result = get_grid_from_atlas(model_bundle, n_segments=10, n_radial=3)
    _, _, centroid, radial_vectors, r_edges, _, _ = result

    s_index, r_index, dist, valid_mask, counts = parameterize_bundle(
        target_bundle, centroid, radial_vectors, r_edges
    )

    n_points = sum(len(streamline) for streamline in target_bundle)

    assert len(s_index) == n_points
    assert len(r_index) == n_points
    assert len(dist) == n_points
    assert len(valid_mask) == n_points
    assert counts.shape == (10, 3)

    assert np.all(s_index >= 0)
    assert np.all(s_index < 10)
    assert np.all(r_index >= 0)
    assert np.all(r_index < 3)
    assert np.all(dist >= 0)


def test_spectra_assignment_map():
    x = np.linspace(0, 20, 21)

    model_bundle = Streamlines(
        [
            np.column_stack((x, np.full_like(x, y), np.zeros_like(x)))
            for y in [-2, -1, 0, 1, 2]
        ]
    )

    target_bundle = Streamlines(
        [np.column_stack((x, np.full_like(x, y), np.zeros_like(x))) for y in [-1, 0, 1]]
    )

    s_index, r_index, dist, valid_mask, counts = spectra_assignment_map(
        target_bundle, model_bundle, n_segments=10, n_radial=3
    )

    n_points = sum(len(streamline) for streamline in target_bundle)

    assert len(s_index) == n_points
    assert len(r_index) == n_points
    assert len(dist) == n_points
    assert len(valid_mask) == n_points
    assert counts.shape == (10, 3)

    assert np.all(s_index >= 0)
    assert np.all(s_index < 10)
    assert np.all(r_index >= 0)
    assert np.all(r_index < 3)


def test_spectra_radial_assignment():
    x = np.linspace(0, 20, 21)

    model_bundle = Streamlines(
        [
            np.column_stack((x, np.full_like(x, y), np.zeros_like(x)))
            for y in [-2, -1, 0, 1, 2]
        ]
    )

    lower = np.column_stack((x, np.full_like(x, -1.5), np.zeros_like(x)))
    upper = np.column_stack((x, np.full_like(x, 1.5), np.zeros_like(x)))

    target_bundle = Streamlines([lower, upper])

    _, r_index, _, _, _ = spectra_assignment_map(
        target_bundle, model_bundle, n_segments=10, n_radial=3
    )

    n_points = len(x)
    lower_index = r_index[:n_points]
    upper_index = r_index[n_points:]

    assert np.median(lower_index) != np.median(upper_index)


def test_spectra_profile():
    x = np.linspace(2, 22, 101)

    model_bundle = Streamlines(
        [
            np.column_stack((x, np.full_like(x, y), np.full_like(x, 10)))
            for y in np.linspace(8, 12, 61)
        ]
    )

    bundle = Streamlines(
        [
            np.column_stack((x, np.full_like(x, y), np.full_like(x, 10)))
            for y in np.linspace(8.5, 11.5, 61)
        ]
    )

    metric = np.full((30, 30, 30), 2.5)

    profile = spectra_profile(
        model_bundle,
        bundle,
        bundle,
        metric,
        np.eye(4),
        n_segments=10,
        n_radial=3,
    )

    assert profile.shape == (10, 3)

    valid = np.isfinite(profile)

    assert np.any(valid)
    npt.assert_allclose(profile[valid], 2.5)


def _spectra_bundle(seed=0, n=60):
    rng = np.random.default_rng(seed)
    lines = [
        np.c_[
            np.linspace(0, 50, 60),
            rng.normal(0, 3, 60),
            rng.normal(0, 3, 60),
        ]
        + 25
        for _ in range(n)
    ]
    return lines


def test_create_radial_bins_empty_bin_labels():
    # An empty interior bin must not shift labels away from the edges
    dist = np.concatenate([[-5] * 2, [-2] * 100, [2] * 100, [4] * 100, [5]]).astype(
        float
    )
    index, n_bins, edges = create_radial_bins(dist, radial_length=2.0)
    npt.assert_array_equal(edges, [-3, -1, 1, 3, 5])
    assert n_bins == 4
    expected = np.clip(np.digitize(dist, edges) - 1, 0, n_bins - 1)
    npt.assert_array_equal(index, expected)
    assert index[dist == 4][0] == 3


def test_create_radial_bins_median_ignores_empty_bins():
    # Most bins are empty: the median of all bins would be 0 and nothing
    # would ever be merged. Non-empty median (100) merges the 2-point bin.
    dist = np.concatenate([[0.0] * 2, [10.0] * 100, [20.0] * 100, [40.0] * 100])
    _, n_bins, edges = create_radial_bins(dist, radial_length=5.0, merge_threshold=0.2)
    assert edges[0] > dist.min()
    # a threshold of 0 never merges
    _, n_none, edges_none = create_radial_bins(
        dist, radial_length=5.0, merge_threshold=0.0
    )
    assert n_none == n_bins + 1
    assert edges_none[0] == dist.min()


def test_create_radial_bins_n_radial_no_merge():
    dist = np.concatenate([[0.0] * 2, [10.0] * 100, [20.0] * 100])
    _, n_bins, edges = create_radial_bins(dist, n_radial=4)
    assert n_bins == 4
    assert len(edges) == 5


def test_get_grid_from_atlas_threshold_and_1d_mode():
    atlas = Streamlines(_spectra_bundle())
    out = get_grid_from_atlas(atlas, n_segments=8, threshold=50.0)
    centroid, edges = out[2], out[4]
    assert len(centroid) == 8
    # n_segments without n_radial gives a single radial bin
    assert len(edges) - 1 == 1
    # radial_length is honoured when n_segments is not set
    out2 = get_grid_from_atlas(atlas, radial_length=2.0)
    assert len(out2[4]) - 1 > 1


def test_parameterize_bundle_count_limits():
    atlas = Streamlines(_spectra_bundle())
    _, _, centroid, rvec, edges, _, _ = get_grid_from_atlas(atlas, n_segments=6)
    # huge min_count masks every cell
    *_, valid, _ = parameterize_bundle(
        atlas, centroid, rvec, edges, min_count=10**9, max_count=10**9
    )
    assert not valid.any()
    # zero limits mask no cell; only points outside the radial edges (e.g.
    # exactly on the last edge or in merged-away bins) remain invalid
    *_, valid, _ = parameterize_bundle(
        atlas, centroid, rvec, edges, mask_threshold=0.0, min_count=0, max_count=0
    )
    assert valid.mean() > 0.95


def test_spectra_accepts_lists_and_ndarrays():
    lines = _spectra_bundle()
    metric = np.ones((90, 60, 60))
    ref = spectra_profile(
        Streamlines(lines), Streamlines(lines), Streamlines(lines), metric, np.eye(4)
    )
    from_lists = spectra_profile(lines, lines, lines, metric, np.eye(4))
    npt.assert_allclose(ref, from_lists, equal_nan=True)
    assign = spectra_assignment_map(lines, lines, n_segments=5)
    assert len(assign[0]) == sum(len(x) for x in lines)


def test_spectra_empty_bundle_raises():
    lines = _spectra_bundle()
    metric = np.ones((90, 60, 60))
    with pytest.raises(ValueError):
        spectra_profile([], lines, lines, metric, np.eye(4))
    with pytest.raises(ValueError):
        SpectraGrid(lines).profile([], lines, metric, np.eye(4))


def test_spectra_grid_class():
    lines = _spectra_bundle()
    metric = np.ones((90, 60, 60))
    grid = SpectraGrid(lines, segment_length=5.0, radial_length=5.0)
    assert grid.centroid.shape == (grid.n_segments, 3)
    assert grid.radial_vectors.shape == (grid.n_segments, 3)
    assert len(grid.radial_edges) == grid.n_radial + 1
    assert grid.segment_length_actual > 0
    assert grid.radial_length_actual > 0

    s_idx, r_idx, s_dist, valid, counts = grid.assign(lines)
    assert counts.shape == (grid.n_segments, grid.n_radial)
    assert len(s_idx) == len(r_idx) == len(s_dist) == len(valid)

    profile = grid.profile(lines, lines, metric, np.eye(4))
    assert profile.shape == (grid.n_segments, grid.n_radial)
    npt.assert_allclose(profile[np.isfinite(profile)], 1.0)

    # functional wrapper gives identical results
    func = spectra_profile(lines, lines, lines, metric, np.eye(4))
    npt.assert_allclose(profile, func, equal_nan=True)


def test_create_radial_bins_two_sparse_edge_bins():
    # Both bins fall below the merge threshold: only one may be merged away
    index, n_bins, edges = create_radial_bins(
        [0, 0, 1, 10, 10, 9], radial_length=5, merge_threshold=5
    )
    assert n_bins == 1
    npt.assert_array_equal(index, 0)
    npt.assert_array_equal(edges, [5, 10])


def test_parameterize_bundle_counts_are_raw_occupancy():
    lines = _spectra_bundle()
    atlas = Streamlines(lines)
    _, _, centroid, rvec, edges, _, _ = get_grid_from_atlas(
        atlas, n_segments=6, n_radial=4
    )
    edges = edges[1:-1]
    s_idx, r_idx, _, valid, counts = parameterize_bundle(
        atlas, centroid, rvec, edges, min_count=200, max_count=200
    )
    # some points are masked, but counts still hold every assigned point
    assert not valid.all()
    assert counts.sum() == len(s_idx)
    expected = np.bincount(
        s_idx * counts.shape[1] + r_idx, minlength=counts.size
    ).reshape(counts.shape)
    npt.assert_array_equal(counts, expected)


def _lmm_data(rng, *, n_subjects=12, n_segments=6, effect=0.0, subject_sd=0.03):
    group = np.repeat([0, 1], n_subjects // 2)
    subject_mean = 0.5 + effect * group + rng.normal(scale=subject_sd, size=n_subjects)
    rows = []
    for sub in range(n_subjects):
        n_points = rng.integers(40, 120)
        segment = rng.integers(0, n_segments, size=n_points)
        value = subject_mean[sub] + rng.normal(scale=0.1, size=n_points)
        rows.append(
            (value, np.full(n_points, group[sub]), np.full(n_points, sub), segment)
        )
    return [np.concatenate(col) for col in zip(*rows)]


def test_lmm_group_pvalues():
    rng = np.random.default_rng(3)
    values, group, subject, segment = _lmm_data(rng, effect=0.2)
    p = lmm_group_pvalues(values, group, subject, segment, n_segments=6)
    npt.assert_equal(p.shape, (6,))
    assert np.all(p < 1e-3)

    values, group, subject, segment = _lmm_data(rng, effect=0.0)
    p = lmm_group_pvalues(values, group, subject, segment, n_segments=6)
    assert np.all((p > 0) & (p <= 1))

    # Out-of-range segments are ignored, string subject labels are accepted.
    p_str = lmm_group_pvalues(
        np.append(values, 5.0),
        np.append(group, 0),
        np.append(subject.astype(str), "0"),
        np.append(segment, 6),
        n_segments=6,
    )
    npt.assert_allclose(p_str, p)

    # No or large between-subject variance, a subject missing from a segment.
    for subject_sd in (0.0, 1.0):
        data = _lmm_data(rng, subject_sd=subject_sd)
        p = lmm_group_pvalues(*data, n_segments=6)
        assert np.all((p > 0) & (p <= 1))
    keep = ~((subject == 0) & (segment == 0))
    p = lmm_group_pvalues(
        values[keep], group[keep], subject[keep], segment[keep], n_segments=6
    )
    assert np.all((p > 0) & (p <= 1))

    with pytest.raises(ValueError, match="too small"):
        lmm_group_pvalues(values, group, subject, segment, n_segments=7)
    with pytest.raises(ValueError, match="two subjects"):
        keep = subject >= 5
        lmm_group_pvalues(
            values[keep], group[keep], subject[keep], segment[keep], n_segments=6
        )
    bad_group = group.copy()
    bad_group[0] = 1 - bad_group[0]
    with pytest.raises(ValueError, match="constant"):
        lmm_group_pvalues(values, bad_group, subject, segment, n_segments=6)


def test_lmm_group_pvalues_reference():
    # Reference p-values from statsmodels MixedLM ("fa ~ group",
    # groups=subject, REML) refined with Nelder-Mead then BFGS until the REML
    # log-likelihood stopped improving. The default statsmodels fit stops
    # earlier on these flat likelihoods and is less accurate.
    expected = [
        1.0610017113e-03,
        4.7657722406e-04,
        2.9825235964e-03,
        1.5462117486e-03,
        2.0929044261e-07,
        1.0784694816e-02,
    ]
    rng = np.random.default_rng(7)
    values, group, subject, segment = _lmm_data(rng, effect=0.05)
    p = lmm_group_pvalues(values, group, subject, segment, n_segments=6)
    npt.assert_allclose(p, expected, rtol=1e-5)
