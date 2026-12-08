import warnings

import numpy as np
from numpy.testing import assert_almost_equal, assert_equal, assert_raises

from dipy.data import get_fnames
from dipy.io.streamline import load_tractogram
from dipy.segment.bundles import (
    RecoBundles,
    bundle_adjacency,
    bundle_shape_similarity,
    bundle_shape_similarity_matrix,
    check_range,
)
from dipy.segment.clustering import qbx_and_merge
from dipy.testing.decorators import set_random_number_generator
from dipy.tracking.distances import bundles_distances_mam, bundles_distances_mdf
from dipy.tracking.streamline import Streamlines, length, set_number_of_points


def setup_module():
    global f, f1, f2, f3, fornix

    fname = get_fnames(name="fornix")
    fornix = load_tractogram(fname, "same", bbox_valid_check=False).streamlines

    f = Streamlines(fornix)
    f1 = f.copy()

    f2 = f1[:20].copy()
    f2._data += np.array([50, 0, 0])

    f3 = f1[200:].copy()
    f3._data += np.array([100, 0, 0])

    f.extend(f2)
    f.extend(f3)


def test_rb_check_defaults():
    rb = RecoBundles(f, greater_than=0, clust_thr=10)

    rec_trans, rec_labels = rb.recognize(
        model_bundle=f2, model_clust_thr=5.0, reduction_thr=10
    )

    msg = "Streamlines do not have the same number of points. *"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(f2, f[rec_labels])

    # check if the bundle is recognized correctly
    if len(f2) == len(rec_labels):
        for row in D:
            assert_equal(row.min(), 0)

    refine_trans, refine_labels = rb.refine(
        model_bundle=f2,
        pruned_streamlines=rec_trans,
        model_clust_thr=5.0,
        reduction_thr=10,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(f2, f[refine_labels])

    # check if the bundle is recognized correctly
    for row in D:
        assert_equal(row.min(), 0)


def test_rb_disable_slr():
    rb = RecoBundles(f, greater_than=0, clust_thr=10)

    rec_trans, rec_labels = rb.recognize(
        model_bundle=f2, model_clust_thr=5.0, reduction_thr=10, slr=False
    )

    msg = "Streamlines do not have the same number of points. *"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(f2, f[rec_labels])

    # check if the bundle is recognized correctly
    if len(f2) == len(rec_labels):
        for row in D:
            assert_equal(row.min(), 0)

    refine_trans, refine_labels = rb.refine(
        model_bundle=f2,
        pruned_streamlines=rec_trans,
        model_clust_thr=5.0,
        reduction_thr=10,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(f2, f[refine_labels])

    # check if the bundle is recognized correctly
    for row in D:
        assert_equal(row.min(), 0)


@set_random_number_generator(42)
def test_rb_slr_threads(rng=None):
    rb_multi = RecoBundles(f, greater_than=0, clust_thr=10, rng=rng)
    rec_trans_multi_threads, _ = rb_multi.recognize(
        model_bundle=f2,
        model_clust_thr=5.0,
        reduction_thr=10,
        slr=True,
        num_threads=None,
    )

    rb_single = RecoBundles(
        f, greater_than=0, clust_thr=10, rng=np.random.default_rng(42)
    )
    rec_trans_single_thread, _ = rb_single.recognize(
        model_bundle=f2, model_clust_thr=5.0, reduction_thr=10, slr=True, num_threads=1
    )

    msg = "Streamlines do not have the same number of points. *"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(rec_trans_multi_threads, rec_trans_single_thread)

    # check if the bundle is recognized correctly
    # multi-threading prevent an exact match
    for row in D:
        assert_almost_equal(row.min(), 0, decimal=4)


def test_rb_refine_slr_threads():
    def refine(*, num_threads):
        rb = RecoBundles(f, greater_than=0, clust_thr=10, rng=np.random.default_rng(42))
        rec_trans, _ = rb.recognize(
            model_bundle=f2, model_clust_thr=5.0, reduction_thr=10, slr=False
        )
        refine_trans, _ = rb.refine(
            model_bundle=f2,
            pruned_streamlines=rec_trans,
            model_clust_thr=5.0,
            reduction_thr=10,
            slr=True,
            num_threads=num_threads,
        )
        return refine_trans

    # 0 is rejected by determine_num_threads, so the error only surfaces if
    # refine really forwards num_threads to the SLR metric.
    assert_raises(ValueError, refine, num_threads=0)

    refine_trans_multi_threads = refine(num_threads=None)
    refine_trans_single_thread = refine(num_threads=1)

    msg = "Streamlines do not have the same number of points. *"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(
            refine_trans_multi_threads, refine_trans_single_thread
        )

    # multi-threading prevent an exact match
    for row in D:
        assert_almost_equal(row.min(), 0, decimal=4)


def test_rb_no_verbose_and_mam():
    rb = RecoBundles(f, greater_than=0, clust_thr=10, verbose=False)

    rec_trans, rec_labels = rb.recognize(
        model_bundle=f2,
        model_clust_thr=5.0,
        reduction_thr=10,
        slr=True,
        pruning_distance="mam",
    )

    msg = "Streamlines do not have the same number of points. *"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(f2, f[rec_labels])

    # check if the bundle is recognized correctly
    if len(f2) == len(rec_labels):
        for row in D:
            assert_equal(row.min(), 0)

    refine_trans, refine_labels = rb.refine(
        model_bundle=f2,
        pruned_streamlines=rec_trans,
        model_clust_thr=5.0,
        reduction_thr=10,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(f2, f[refine_labels])

    # check if the bundle is recognized correctly
    for row in D:
        assert_equal(row.min(), 0)


def test_rb_clustermap():
    cluster_map = qbx_and_merge(f, thresholds=[40, 25, 20, 10])

    rb = RecoBundles(
        f, greater_than=0, less_than=1000000, cluster_map=cluster_map, clust_thr=10
    )
    rec_trans, rec_labels = rb.recognize(
        model_bundle=f2, model_clust_thr=5.0, reduction_thr=10
    )

    msg = "Streamlines do not have the same number of points. *"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(f2, f[rec_labels])

    # check if the bundle is recognized correctly
    if len(f2) == len(rec_labels):
        for row in D:
            assert_equal(row.min(), 0)

    refine_trans, refine_labels = rb.refine(
        model_bundle=f2,
        pruned_streamlines=rec_trans,
        model_clust_thr=5.0,
        reduction_thr=10,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(f2, f[refine_labels])

    # check if the bundle is recognized correctly
    for row in D:
        assert_equal(row.min(), 0)


def test_rb_no_neighb():
    # what if no neighbors are found? No recognition

    b = Streamlines(fornix)
    b1 = b.copy()

    b2 = b1[:20].copy()
    b2._data += np.array([100, 0, 0])

    b3 = b1[:20].copy()
    b3._data += np.array([300, 0, 0])

    b.extend(b3)

    rb = RecoBundles(b, greater_than=0, clust_thr=10)

    rec_trans, rec_labels = rb.recognize(
        model_bundle=b2, model_clust_thr=5.0, reduction_thr=10
    )

    if len(rec_trans) > 0:
        refine_trans, refine_labels = rb.refine(
            model_bundle=b2,
            pruned_streamlines=rec_trans,
            model_clust_thr=5.0,
            reduction_thr=10,
        )

        assert_equal(len(refine_labels), 0)
        assert_equal(len(refine_trans), 0)

    else:
        assert_equal(len(rec_labels), 0)
        assert_equal(len(rec_trans), 0)


def test_rb_reduction_mam():
    rb = RecoBundles(f, greater_than=0, clust_thr=10, verbose=True)

    rec_trans, rec_labels = rb.recognize(
        model_bundle=f2,
        model_clust_thr=5.0,
        reduction_thr=10,
        reduction_distance="mam",
        slr=True,
        slr_metric="asymmetric",
        pruning_distance="mam",
    )

    msg = "Streamlines do not have the same number of points. *"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(f2, f[rec_labels])

    # check if the bundle is recognized correctly
    if len(f2) == len(rec_labels):
        for row in D:
            assert_equal(row.min(), 0)

    refine_trans, refine_labels = rb.refine(
        model_bundle=f2,
        pruned_streamlines=rec_trans,
        model_clust_thr=5.0,
        reduction_thr=10,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        D = bundles_distances_mam(f2, f[refine_labels])

    # check if the bundle is recognized correctly
    for row in D:
        assert_equal(row.min(), 0)


def test_bundle_adjacency():
    b0 = set_number_of_points(f1[:60], nb_points=20)
    b1 = set_number_of_points(f1[40:], nb_points=20)
    b1._data += np.array([2.0, 0, 0])

    for threshold in (1, 4, 8):
        d01 = bundles_distances_mdf(b0, b1)
        n0 = sum(np.min(d01[i]) < threshold for i in range(len(b0)))
        n1 = sum(np.min(d01[:, j]) < threshold for j in range(len(b1)))
        expected = 0.5 * (n0 / len(b0) + n1 / len(b1))

        assert_almost_equal(bundle_adjacency(b0, b1, threshold), expected)
        assert_almost_equal(bundle_adjacency(b1, b0, threshold), expected)

    assert_equal(bundle_adjacency(b0, b0, 1e-3), 1.0)


def test_rb_length_filter():
    lengths = np.asarray(length(f))
    gt, lt = np.percentile(lengths, [20, 80])
    rb = RecoBundles(f, greater_than=gt, less_than=lt, clust_thr=10, verbose=False)

    expected = np.flatnonzero((lengths > gt) & (lengths < lt))
    assert_equal(rb.filtered_indices, expected)
    assert_equal(rb.nb_streamlines, len(expected))
    assert_equal(rb.streamlines.get_data(), f[expected].get_data())


def test_bundle_shape_similarity_matrix():
    fornix = load_tractogram(
        get_fnames(name="fornix"), "same", bbox_valid_check=False
    ).streamlines
    f = Streamlines(fornix)
    shifted = f.copy()
    shifted._data += np.array([8.0, 0, 0])
    bundles = [f, shifted, Streamlines()]

    matrix = bundle_shape_similarity_matrix(
        iter(bundles), np.random.default_rng(0), threshold=6
    )
    assert_equal(matrix.shape, (3, 3))
    assert_equal(matrix, matrix.T)
    assert_almost_equal(np.diag(matrix)[:2], 1)
    assert_equal(matrix[2], 0)
    assert 0 < matrix[0, 1] < 1

    # Same clustering for both bundles as bundle_shape_similarity
    assert_almost_equal(
        matrix[0, 1],
        bundle_shape_similarity(f, shifted, np.random.default_rng(0), threshold=6),
    )
    assert_equal(bundle_shape_similarity(f, Streamlines(), np.random.default_rng(0)), 0)


def test_check_range():
    streamline = np.array([[0, 0, 0], [3, 0, 0], [3, 4, 0]], dtype=float)
    assert check_range(streamline, gt=6, lt=8) is True
    assert check_range(streamline, gt=7, lt=8) is False
    assert check_range(streamline, gt=6, lt=7) is False
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert check_range(streamline, 6, 8) is True
    assert any(issubclass(x.category, UserWarning) for x in w)
