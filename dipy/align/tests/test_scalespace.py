import warnings

import numpy as np
from numpy.testing import assert_array_almost_equal, assert_array_equal, assert_raises
import scipy as sp

from dipy.align.imwarp import get_direction_and_spacings
from dipy.align.scalespace import IsotropicScaleSpace, ScaleSpace
from dipy.align.tests.test_imwarp import get_synthetic_warped_circle
from dipy.testing.decorators import set_random_number_generator


def test_scale_space():
    num_levels = 3
    for test_class in [ScaleSpace, IsotropicScaleSpace]:
        for dim in [2, 3]:
            print(dim, test_class)
            if dim == 2:
                moving, static = get_synthetic_warped_circle(1)
            else:
                moving, static = get_synthetic_warped_circle(30)
            input_spacing = np.array([1.1, 1.2, 1.5])[:dim]
            grid2world = np.diag(tuple(input_spacing) + (1.0,))

            original = moving
            if test_class is ScaleSpace:
                ss = test_class(
                    original,
                    num_levels,
                    image_grid2world=grid2world,
                    input_spacing=input_spacing,
                )
            elif test_class is IsotropicScaleSpace:
                factors = [4, 2, 1]
                sigmas = [3.0, 1.0, 0.0]
                ss = test_class(
                    original,
                    factors,
                    sigmas,
                    image_grid2world=grid2world,
                    input_spacing=input_spacing,
                )
            for level in range(num_levels):
                # Verify sigmas and images are consistent
                sigmas = ss.get_sigmas(level)
                expected = sp.ndimage.gaussian_filter(original, sigmas)
                expected = (expected - expected.min()) / (
                    expected.max() - expected.min()
                )
                actual = ss.get_image(level)
                assert_array_almost_equal(actual, expected)

                # Verify scalings and spacings are consistent
                spacings = ss.get_spacing(level)
                scalings = ss.get_scaling(level)
                expected = ss.get_spacing(0) * scalings
                actual = ss.get_spacing(level)
                assert_array_almost_equal(actual, expected)

                # Verify affine and affine_inv are consistent
                affine = ss.get_affine(level)
                affine_inv = ss.get_affine_inv(level)
                expected = np.eye(1 + dim)
                actual = affine.dot(affine_inv)
                assert_array_almost_equal(actual, expected)

                # Verify affine consistent with spacings
                exp_dir, expected_sp = get_direction_and_spacings(affine, dim)
                actual_sp = spacings
                assert_array_almost_equal(actual_sp, expected_sp)


@set_random_number_generator(2022966)
def test_scale_space_exceptions(rng=None):
    target_shape = (32, 32)
    # create a random image
    image = np.ndarray(target_shape, dtype=np.float32)
    ns = np.size(image)
    image[...] = rng.integers(0, 10, ns).reshape(tuple(target_shape))
    zeros = (image == 0).astype(np.int32)

    ss = ScaleSpace(image, 3)
    for invalid_level in [-1, 3, 4]:
        assert_raises(ValueError, ss.get_image, invalid_level)

    # Verify that the mask is correctly applied, when requested
    ss = ScaleSpace(image, 3, mask0=True)
    for level in range(3):
        img = ss.get_image(level)
        z = (img == 0).astype(np.int32)
        assert_array_equal(zeros, z)


def test_isotropic_scale_space_last_sigma_applied():
    # Level 0 is full resolution and must be smoothed with the last sigma,
    # not left as the raw image.
    rng = np.random.default_rng(0)
    image = rng.random((32, 32, 32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        ss = IsotropicScaleSpace(image, [4, 2], [3, 1])

    expected = sp.ndimage.gaussian_filter(image, 1.0)
    expected = (expected - expected.min()) / (expected.max() - expected.min())
    assert_array_almost_equal(ss.get_image(0), expected, decimal=5)
    assert_array_almost_equal(ss.get_sigmas(0), np.ones(3))


def test_isotropic_scale_space_zero_last_sigma_unchanged():
    # With a last sigma of 0, level 0 stays the normalised raw image.
    rng = np.random.default_rng(1)
    image = rng.random((32, 32, 32))
    ss = IsotropicScaleSpace(image, [4, 2, 1], [3, 1, 0])

    expected = (image - image.min()) / (image.max() - image.min())
    assert_array_almost_equal(ss.get_image(0), expected, decimal=5)


def test_isotropic_scale_space_warns_on_last_factor_not_one():
    image = np.random.default_rng(2).random((16, 16, 16))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        IsotropicScaleSpace(image, [4, 2], [3, 1])
    messages = [str(w.message) for w in record]
    assert any("last factor is not 1" in m for m in messages)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        IsotropicScaleSpace(image, [4, 2, 1], [3, 1, 0])
    assert not any("last factor is not 1" in str(w.message) for w in record)
