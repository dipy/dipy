import warnings

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_array_almost_equal,
    assert_equal,
    assert_raises,
)
import pytest

from dipy.core.gradients import generate_bvecs, gradient_table
from dipy.denoise import patch2self as p2s
from dipy.sims.voxel import multi_tensor
from dipy.testing import (
    assert_greater,
    assert_greater_equal,
    assert_less,
    assert_less_equal,
)
from dipy.testing.decorators import set_random_number_generator
from dipy.utils.optpkg import optional_package

sklearn, has_sklearn, _ = optional_package("sklearn")
needs_sklearn = pytest.mark.skipif(not has_sklearn, reason="Requires sklearn")


@needs_sklearn
@set_random_number_generator(1234)
def test_patch2self_random_noise(rng=None):
    S0 = 30 + 2 * rng.standard_normal((20, 20, 20, 50))

    bvals = np.repeat(30, 50)

    # shift = True
    for version in [1, 3]:
        extra_args = {"patch_radius": (0, 0, 0)} if version == 1 else {}
        S0den_shift = p2s.patch2self(
            S0,
            bvals,
            model="ols",
            shift_intensity=True,
            version=version,
            **extra_args,
        )

        assert_greater_equal(S0den_shift.min(), S0.min())
        assert_less_equal(np.round(S0den_shift.mean()), 30)

        # clip = True
        msg = "Both `clip_negative_vals` and `shift_intensity` .*"
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
            S0den_clip = p2s.patch2self(
                S0,
                bvals,
                model="ols",
                clip_negative_vals=True,
                version=version,
                **extra_args,
            )

        assert_greater(S0den_clip.min(), S0.min())
        assert_equal(np.round(S0den_clip.mean()), 30)

        # both clip and shift = True, and int patch_radius
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
            S0den_clip = p2s.patch2self(
                S0,
                bvals,
                model="ols",
                clip_negative_vals=True,
                shift_intensity=True,
                version=version,
                **extra_args,
            )

        assert_greater(S0den_clip.min(), S0.min())
        assert_equal(np.round(S0den_clip.mean()), 30)

        # both clip and shift = False
        S0den_clip = p2s.patch2self(
            S0,
            bvals,
            model="ols",
            clip_negative_vals=False,
            shift_intensity=False,
            version=version,
            **extra_args,
        )

        assert_greater(S0den_clip.min(), S0.min())
        assert_equal(np.round(S0den_clip.mean()), 30)


@needs_sklearn
@set_random_number_generator(1234)
def test_patch2self_boundary(rng=None):
    # patch2self preserves boundaries
    S0 = 100 + np.zeros((20, 20, 20, 20))
    noise = 2 * rng.standard_normal((20, 20, 20, 20))
    S0 += noise
    S0[:10, :10, :10, :10] = 300 + noise[:10, :10, :10, :10]

    bvals = np.repeat(100, 20)
    for version in [1, 3]:
        extra_args = {"patch_radius": (0, 0, 0)} if version == 1 else {}
        p2s.patch2self(S0, bvals, **extra_args)
        assert_greater(S0[9, 9, 9, 9], 290)
        assert_less(S0[10, 10, 10, 10], 110)


def rfiw_phantom(gtab, snr=None, rng=None):
    """rectangle fiber immersed in water"""
    # define voxel index
    slice_ind = np.zeros((10, 10, 8))
    slice_ind[4:7, 4:7, :] = 1
    slice_ind[4:7, 7, :] = 2
    slice_ind[7, 7, :] = 3
    slice_ind[7, 4:7, :] = 4
    slice_ind[7, 3, :] = 5
    slice_ind[4:7, 3, :] = 6
    slice_ind[3, 3, :] = 7
    slice_ind[3, 4:7, :] = 8
    slice_ind[3, 7, :] = 9

    # Define tissue diffusion parameters
    # Restricted diffusion
    ADr = 0.99e-3
    RDr = 0.0
    # Hindered diffusion
    ADh = 2.26e-3
    RDh = 0.87e-3
    # S0 value for tissue
    S1 = 50
    # Fraction between Restricted and Hindered diffusion
    fia = 0.51

    # Define water diffusion
    Dwater = 3e-3
    S2 = 100  # S0 value for water

    # Define tissue volume fraction for each voxel type (in index order)
    f = np.array([0.0, 1.0, 0.6, 0.18, 0.30, 0.15, 0.50, 0.35, 0.70, 0.42])

    # Define S0 for each voxel (in index order)
    S0 = S1 * f + S2 * (1 - f)

    # multi tensor simulations assume that each water pull as constant S0
    # since I am assuming that tissue and water voxels have different S0,
    # tissue volume fractions have to be adjusted to the measured f values when
    # constant S0 are assumed constant. Doing this correction, simulations will
    # be analogous to simulates that S0 are different for each media. (For more
    # details on this contact the phantom designer)
    f1 = f * S1 / S0

    mevals = np.array([[ADr, RDr, RDr], [ADh, RDh, RDh], [Dwater, Dwater, Dwater]])
    angles = [(0, 0, 1), (0, 0, 1), (0, 0, 1)]
    dwi = np.zeros(slice_ind.shape + (gtab.bvals.size,))
    for i in range(10):
        fractions = [
            f1[i] * fia * 100,
            f1[i] * (1 - fia) * 100,
            (1 - f1[i]) * 100,
        ]
        sig, direction = multi_tensor(
            gtab, mevals, S0=S0[i], angles=angles, fractions=fractions, snr=None
        )
        dwi[slice_ind == i, :] = sig
    if snr is None:
        return dwi
    else:
        sigma = S2 * 1.0 / snr
        n1 = rng.normal(0, sigma, size=dwi.shape)
        n2 = rng.normal(0, sigma, size=dwi.shape)
        return [
            np.sqrt((dwi / np.sqrt(2) + n1) ** 2 + (dwi / np.sqrt(2) + n2) ** 2),
            sigma,
        ]


@needs_sklearn
@set_random_number_generator(4321)
def test_phantom(rng=None):
    # generate a gradient table for phantom data
    directions8 = generate_bvecs(8)
    directions30 = generate_bvecs(20)
    directions60 = generate_bvecs(30)
    # Create full dataset parameters
    # (6 b-values = 0, 8 directions for b-value 300, 30 directions for b-value
    # 1000 and 60 directions for b-value 2000)
    bvals = np.hstack(
        (np.zeros(6), 300 * np.ones(8), 1000 * np.ones(20), 2000 * np.ones(30))
    )
    bvecs = np.vstack((np.zeros((6, 3)), directions8, directions30, directions60))
    gtab = gradient_table(bvals, bvecs=bvecs)

    dwi, sigma = rfiw_phantom(gtab, snr=10, rng=rng)
    dwi_den1 = p2s.patch2self(dwi, model="ridge", bvals=bvals, alpha=1.0, version=1)

    assert_less(np.max(dwi_den1) / sigma, np.max(dwi) / sigma)
    dwi_den2 = p2s.patch2self(dwi, model="ridge", bvals=bvals, alpha=0.7, version=1)

    assert_less(np.max(dwi_den2) / sigma, np.max(dwi) / sigma)
    assert_array_almost_equal(dwi_den1, dwi_den2, decimal=0)

    assert_raises(ValueError, p2s.patch2self, dwi, model="empty", bvals=bvals)

    # Try this with a sigma volume, instead of a scalar
    dwi_den = p2s.patch2self(dwi, bvals=bvals, model="ols", version=1)

    assert_less(np.max(dwi_den) / sigma, np.max(dwi) / sigma)


@needs_sklearn
def test_validate_patch_radius_and_version():
    data = np.random.rand(5, 5, 5, 10)
    bvals = np.zeros(10)

    test_cases = [
        {
            "patch_radius": 1,
            "version": 1,
            "tmp_dir": None,
            "expect_fail": False,
        },
        {
            "patch_radius": (1, 1, 1),
            "version": 1,
            "tmp_dir": None,
            "expect_fail": False,
        },
        {
            "patch_radius": (0, 0, 0),
            "version": 1,
            "tmp_dir": None,
            "expect_fail": False,
        },
        {
            "patch_radius": (0, 0, 0),
            "version": 3,
            "tmp_dir": None,
            "expect_fail": False,
        },
        {"patch_radius": 1, "version": 3, "tmp_dir": None, "expect_fail": True},
        {
            "patch_radius": (1, 1, 1),
            "version": 3,
            "tmp_dir": None,
            "expect_fail": True,
        },
        {
            "patch_radius": (0, 0, 0),
            "version": 3,
            "tmp_dir": "/nonexistent_dir",
            "expect_fail": True,
        },
        {
            "patch_radius": 1,
            "version": 1,
            "tmp_dir": "/some_temp_dir",
            "expect_fail": True,
        },
    ]

    for case in test_cases:
        patch_radius = case["patch_radius"]
        version = case["version"]
        tmp_dir = case["tmp_dir"]
        expect_fail = case["expect_fail"]

        if expect_fail:
            # Expecting a ValueError for this case
            with pytest.raises(ValueError):
                p2s.patch2self(
                    data,
                    bvals,
                    patch_radius=patch_radius,
                    version=version,
                    tmp_dir=tmp_dir,
                )
        else:
            # Expecting success
            try:
                result = p2s.patch2self(
                    data,
                    bvals,
                    patch_radius=patch_radius,
                    version=version,
                    tmp_dir=tmp_dir,
                )
                assert result.shape == data.shape, (
                    f"Shape mismatch with patch_radius={patch_radius}, "
                    f"version={version}, tmp_dir={tmp_dir}"
                )
            except ValueError:
                pytest.fail(
                    f"Unexpected ValueError with patch_radius={patch_radius}, "
                    f"version={version}, tmp_dir={tmp_dir}"
                )


@needs_sklearn
def test_single_slice_data():
    for version in [1, 3]:
        # Create single-slice 4D data with shape (64, 64, 1, 10)
        single_slice_data = np.random.rand(64, 64, 1, 10).astype(np.float32)
        bvals = np.array([0] * 5 + [1000] * 5)  # Simulate bvals for testing

        # Run the Patch2Self function
        denoised_data = p2s.patch2self(single_slice_data, bvals, version=version)

        assert denoised_data.shape == single_slice_data.shape, (
            f"Expected shape {single_slice_data.shape} for version {version}, "
            f"but got {denoised_data.shape}."
        )


@needs_sklearn
@set_random_number_generator(2026)
def test_patch2self_small_data_edge_cases(rng=None):
    data = (30 + 2 * rng.standard_normal((4, 4, 4, 5))).astype(np.float64)
    bvals = np.array([0, 1000, 1000, 1000, 1000])

    with pytest.warns(UserWarning, match="less than 10 3D volumes"):
        out = p2s.patch2self(data, bvals, model="ols", version=3)

    assert_equal(out.shape, data.shape)
    assert np.all(np.isfinite(out))


@needs_sklearn
@set_random_number_generator(2025)
def test_patch2self_v3_preserves_out_dtype_and_precision_invariance(rng=None):
    shape = (10, 10, 6, 13)
    base = 30.0 + 2.0 * rng.standard_normal(shape)
    bvals = np.repeat(1000.0, shape[-1])

    data32 = base.astype(np.float32)
    data64 = base.astype(np.float64)

    state = np.random.get_state()
    try:
        np.random.seed(2025)
        den32 = p2s.patch2self(data32, bvals, model="ridge", alpha=1.0, version=3)

        np.random.seed(2025)
        den64 = p2s.patch2self(data64, bvals, model="ridge", alpha=1.0, version=3)
    finally:
        np.random.set_state(state)

    assert_equal(den32.dtype, np.float32)
    assert_equal(den64.dtype, np.float64)

    m32 = den32.reshape(-1, shape[-1]).mean(axis=0)
    m64 = den64.reshape(-1, shape[-1]).mean(axis=0)
    s32 = den32.reshape(-1, shape[-1]).std(axis=0)
    s64 = den64.reshape(-1, shape[-1]).std(axis=0)

    assert_allclose(m32, m64, rtol=2e-2, atol=1.25)
    assert_allclose(s32, s64, rtol=1e-1, atol=1.0)


@needs_sklearn
def test_patch_radius_requires_scalar_or_3_tuple():
    data = np.random.rand(5, 5, 5, 10)
    bvals = np.zeros(10)

    with pytest.raises(
        ValueError, match="patch_radius must be a scalar or a 3-element array."
    ):
        p2s.patch2self(data, bvals, patch_radius=(1, 1), version=1)


@needs_sklearn
@set_random_number_generator(2026)
def test_fit_denoising_model_copy_x_is_keyword_only(rng=None):
    train = rng.standard_normal((4, 3, 8))

    with pytest.raises(TypeError, match="positional|keyword-only"):
        p2s._fit_denoising_model(train, 0, "ridge", 1.0, False)

    model, cur_x = p2s._fit_denoising_model(
        train,
        0,
        "ridge",
        1.0,
        copy_X=False,
    )
    assert_equal(cur_x.shape, ((train.shape[0] - 1) * train.shape[1], train.shape[2]))
    assert hasattr(model, "coef_")


@needs_sklearn
@set_random_number_generator(2026)
def test_fit_denoising_model_accepts_non_linear_base_estimator(rng=None):
    from sklearn.dummy import DummyRegressor

    train = rng.standard_normal((4, 3, 8))
    fit, cur_x = p2s._fit_denoising_model(
        train, 0, DummyRegressor(strategy="mean"), 0.0
    )
    assert hasattr(fit, "predict")
    pred = fit.predict(cur_x.T)
    assert_equal(pred.shape[0], cur_x.shape[1])


@needs_sklearn
def test_fit_denoising_model_rejects_non_estimator():
    train = np.zeros((4, 3, 8))
    with pytest.raises(ValueError, match="sklearn.base.BaseEstimator"):
        p2s._fit_denoising_model(train, 0, object(), 0.0)


def test_apply_post_processing_shift_intensity_uses_original_data():
    # Regression test: shift was previously computed as min(arr) - min(arr) == 0,
    # which silently disabled shift_intensity. The fix uses the original data
    # minimum so the denoised volume is shifted back to the input baseline.
    rng = np.random.default_rng(0)
    data = rng.uniform(50.0, 100.0, size=(3, 3, 3, 4))
    denoised = data - 30.0  # has a lower per-volume minimum than `data`

    out = p2s._apply_post_processing(
        data, denoised.copy(), shift_intensity=True, clip_negative_vals=False
    )

    for i in range(data.shape[-1]):
        assert_allclose(out[..., i].min(), data[..., i].min())


def test_apply_post_processing_shift_intensity_no_op_when_baselines_match():
    data = np.full((2, 2, 2, 3), 5.0)
    denoised = data.copy()
    out = p2s._apply_post_processing(
        data, denoised.copy(), shift_intensity=True, clip_negative_vals=False
    )
    assert_allclose(out, denoised)


@needs_sklearn
def test_patch_radius_accepts_numpy_array():
    data = np.random.rand(5, 5, 5, 10)
    bvals = np.zeros(10)

    # Scalar ndarray
    out_scalar = p2s.patch2self(data, bvals, patch_radius=np.array(1), version=1)
    assert_equal(out_scalar.shape, data.shape)

    # 3-element ndarray
    out_arr = p2s.patch2self(data, bvals, patch_radius=np.array([1, 1, 1]), version=1)
    assert_equal(out_arr.shape, data.shape)

    # Wrong length ndarray should raise
    with pytest.raises(
        ValueError, match="patch_radius must be a scalar or a 3-element array."
    ):
        p2s.patch2self(data, bvals, patch_radius=np.array([1, 1]), version=1)


@needs_sklearn
@pytest.mark.parametrize("model", ["ols", "ridge", "lasso"])
def test_patch2self_v1_models_and_verbose(model):
    rng = np.random.default_rng(2026)
    data = rng.random((5, 5, 5, 12))
    bvals = np.concatenate([np.zeros(2), np.full(10, 1000.0)])

    out = p2s.patch2self(data, bvals, model=model, version=1, alpha=0.5, verbose=True)
    assert_equal(out.shape, data.shape)


@needs_sklearn
@set_random_number_generator(2026)
def test_patch2self_v3_b0_passthrough_when_b0_denoising_disabled(rng=None):
    # Regression test: when b0_denoising=False, the previous code copied
    # data_tmp[..., b0_counter] which indexed the wrong volume whenever the
    # b0s were not the leading volumes. The fix indexes by vol_idx so each
    # b0 slot is filled with its own original volume.
    data = (30 + 2 * rng.standard_normal((6, 6, 4, 12))).astype(np.float64)
    bvals = np.array(
        [1000, 1000, 0, 1000, 1000, 0, 1000, 1000, 0, 1000, 1000, 0],
        dtype=float,
    )

    out = p2s.patch2self(
        data,
        bvals,
        model="ols",
        version=3,
        b0_denoising=False,
        shift_intensity=False,
    )

    b0_indices = np.where(bvals == 0)[0]
    for idx in b0_indices:
        assert_allclose(out[..., idx], data[..., idx])


@needs_sklearn
@set_random_number_generator(2026)
def test_patch2self_v3_volumes_count_not_divisible_by_5(rng=None):
    # Regression test for the buffer-flush bug: when data_shape[-1] % 5 != 0,
    # the previous code computed denoised_arr_idx and full_result_idx using
    # different bases, leaving a tail of zero volumes in the output.
    data = (30 + 2 * rng.standard_normal((6, 6, 4, 13))).astype(np.float64)
    bvals = np.repeat(1000.0, 13)

    out = p2s.patch2self(data, bvals, model="ols", version=3)

    assert_equal(out.shape, data.shape)
    for i in range(out.shape[-1]):
        assert out[..., i].std() > 0, (
            f"Volume {i} was not written to the output buffer."
        )


@needs_sklearn
@set_random_number_generator(2026)
def test_patch2self_v3_small_spatial_uses_minimum_chunk_size(rng=None):
    # Regression test: vol_denoise computed `p = data_tmp.shape[0] // 10`,
    # which became 0 when the flattened spatial dimension had < 10 voxels and
    # caused an empty inner loop. The fix uses `max(..., 1)`.
    data = (30 + 2 * rng.standard_normal((10, 10, 10, 12))).astype(np.float64)
    bvals = np.repeat(1000.0, 12)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = p2s.patch2self(data, bvals, model="ols", version=3)

    assert_equal(out.shape, data.shape)
    assert np.all(np.isfinite(out))
    for i in range(out.shape[-1]):
        assert out[..., i].std() > 0


def _leave_one_volume_out_reference(data, bvals, make_model):
    # Independent Patch2Self v1 reference for patch_radius=0: each volume is
    # predicted from the other volumes of its group (b0 or DWI).
    out = np.empty(data.shape, dtype=np.float64)
    for idx in (np.flatnonzero(bvals <= 50), np.flatnonzero(bvals > 50)):
        X = data[..., idx].reshape(-1, idx.size)
        for j, vol in enumerate(idx):
            keep = np.arange(idx.size) != j
            fit = make_model().fit(X[:, keep], X[:, j])
            out[..., vol] = fit.predict(X[:, keep]).reshape(data.shape[:3])
    return out


def _offset_volumes(rng):
    # Every volume has a different, non-zero mean, so predicting from centred
    # predictors shifts each denoised volume by a large constant.
    data = 100 + 20 * rng.standard_normal((6, 6, 6, 12)) + 50 * np.arange(12)
    bvals = np.concatenate([np.zeros(2), np.full(10, 1000.0)])
    return data, bvals


@needs_sklearn
@pytest.mark.parametrize("gram", [True, False])
def test_patch2self_v1_ols_matches_linear_regression(gram):
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(2026)
    data, bvals = _offset_volumes(rng)
    expected = _leave_one_volume_out_reference(data, bvals, LinearRegression)

    out = p2s.patch2self(
        data,
        bvals,
        model="ols",
        version=1,
        gram=gram,
        shift_intensity=False,
        clip_negative_vals=False,
    )
    assert_allclose(out, expected, rtol=0, atol=1e-6)


@needs_sklearn
@pytest.mark.parametrize("copy_X", [True, False])
def test_patch2self_v1_custom_estimator_matches_reference(copy_X):
    # Regression test: an estimator created with copy_X=False centres the
    # predictors in place while fitting. Predicting from that same array
    # returned every denoised volume shifted by a constant.
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(2026)
    data, bvals = _offset_volumes(rng)
    expected = _leave_one_volume_out_reference(data, bvals, LinearRegression)

    out = p2s.patch2self(
        data,
        bvals,
        model=LinearRegression(copy_X=copy_X),
        version=1,
        shift_intensity=False,
        clip_negative_vals=False,
    )
    assert_allclose(out, expected, rtol=0, atol=1e-6)
