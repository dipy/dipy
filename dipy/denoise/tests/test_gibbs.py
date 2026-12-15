import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_array_almost_equal,
    assert_array_equal,
    assert_array_less,
    assert_raises,
)
import pytest

from dipy.accel.webgpu import default_device
from dipy.denoise.gibbs import (
    _gibbs_removal_1d,
    _gibbs_removal_2d,
    _image_tv,
    gibbs_removal,
)
from dipy.testing.decorators import set_random_number_generator


def setup_module():
    """Module-level setup"""
    global image_gibbs, image_gt, image_cor, Nre

    # Produce a 2D image
    Nori = 32
    image = np.zeros((6 * Nori, 6 * Nori))
    image[Nori : 2 * Nori, Nori : 2 * Nori] = 1
    image[Nori : 2 * Nori, 4 * Nori : 5 * Nori] = 1
    image[2 * Nori : 3 * Nori, Nori : 3 * Nori] = 1
    image[3 * Nori : 4 * Nori, 2 * Nori : 3 * Nori] = 2
    image[3 * Nori : 4 * Nori, 4 * Nori : 5 * Nori] = 1
    image[4 * Nori : 5 * Nori, 3 * Nori : 5 * Nori] = 3

    # Corrupt image with gibbs ringing
    c = np.fft.fft2(image)
    c = np.fft.fftshift(c)
    c_crop = c[48:144, 48:144]
    image_gibbs = abs(np.fft.ifft2(c_crop) / 4)

    # Produce ground truth
    Nre = 16
    image_gt = np.zeros((6 * Nre, 6 * Nre))
    image_gt[Nre : 2 * Nre, Nre : 2 * Nre] = 1
    image_gt[Nre : 2 * Nre, 4 * Nre : 5 * Nre] = 1
    image_gt[2 * Nre : 3 * Nre, Nre : 3 * Nre] = 1
    image_gt[3 * Nre : 4 * Nre, 2 * Nre : 3 * Nre] = 2
    image_gt[3 * Nre : 4 * Nre, 4 * Nre : 5 * Nre] = 1
    image_gt[4 * Nre : 5 * Nre, 3 * Nre : 5 * Nre] = 3

    # Suppressing gibbs artefacts
    image_cor = _gibbs_removal_2d(image_gibbs)


def test_parallel():
    # Only relevant for 3d or 4d inputs

    # Make input data
    input_2d = image_gibbs.copy()
    input_3d = np.stack([input_2d, input_2d], axis=2)
    input_4d = np.stack([input_3d, input_3d], axis=3)

    # Test 3d case
    output_3d_parallel = gibbs_removal(
        input_3d, inplace=False, num_processes=2, device="cpu"
    )
    output_3d_no_parallel = gibbs_removal(
        input_3d, inplace=False, num_processes=1, device="cpu"
    )
    assert_array_almost_equal(output_3d_parallel, output_3d_no_parallel)

    # Test 4d case
    output_4d_parallel = gibbs_removal(
        input_4d, inplace=False, num_processes=2, device="cpu"
    )
    output_4d_no_parallel = gibbs_removal(
        input_4d, inplace=False, num_processes=1, device="cpu"
    )
    assert_array_almost_equal(output_4d_parallel, output_4d_no_parallel)

    # Test num_processes=None case
    output_4d_all_cpu = gibbs_removal(
        input_4d, inplace=False, num_processes=None, device="cpu"
    )
    assert_array_almost_equal(output_4d_all_cpu, output_4d_no_parallel)


def test_inplace():
    # Make input data
    input_2d = image_gibbs.copy()
    input_3d = np.stack([input_2d, input_2d], axis=2)
    input_4d = np.stack([input_3d, input_3d], axis=3)

    # Test 2d cases
    output_2d = gibbs_removal(input_2d, inplace=False)
    assert_raises(AssertionError, assert_array_almost_equal, input_2d, output_2d)

    output_2d = gibbs_removal(input_2d, inplace=True)
    assert_array_almost_equal(input_2d, output_2d)

    # Test 3d case
    output_3d = gibbs_removal(input_3d, inplace=False)
    assert_raises(AssertionError, assert_array_almost_equal, input_3d, output_3d)

    output_3d = gibbs_removal(input_3d, inplace=True)
    assert_array_almost_equal(input_3d, output_3d)

    # Test 4d case
    output_4d = gibbs_removal(input_4d, inplace=False)
    assert_raises(AssertionError, assert_array_almost_equal, input_4d, output_4d)

    output_4d = gibbs_removal(input_4d, inplace=True)
    assert_array_almost_equal(input_4d, output_4d)


def test_gibbs_2d():
    # Correction of gibbs ringing have to be closer to gt than denoised image
    diff_raw = np.mean(abs(image_gibbs - image_gt))
    diff_cor = np.mean(abs(image_cor - image_gt))
    assert_(diff_raw > diff_cor)

    # Test if gibbs_removal works for 2D data
    image_cor2 = gibbs_removal(image_gibbs, inplace=False, device="cpu")
    assert_array_almost_equal(image_cor2, image_cor)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gibbs_stack_matches_slices(dtype):
    stack = np.stack([image_gibbs, image_gibbs.T[::-1], 2.0 * image_gibbs[:, ::-1]])
    stack = stack.astype(dtype)
    expected = np.stack([_gibbs_removal_2d(s) for s in stack])
    # batched FFTs may round differently from single ones (pocketfft SIMD paths)
    assert_allclose(_gibbs_removal_2d(stack), expected, rtol=1e-5, atol=1e-6)


@set_random_number_generator()
def test_gibbs_threads_do_not_change_results(rng):
    vol = rng.random((64, 64, 70), dtype=np.float32)  # two stacks of slices
    assert_allclose(
        gibbs_removal(vol, inplace=False, num_processes=2, device="cpu"),
        gibbs_removal(vol, inplace=False, num_processes=3, device="cpu"),
        rtol=1e-6,
        atol=1e-6,
    )


def test_gibbs_unsigned_input():
    data = (100 * np.stack([image_gibbs, image_gibbs.T], axis=2)).astype(np.uint16)
    assert_array_equal(
        gibbs_removal(data, inplace=False),
        gibbs_removal(data.astype(np.float32), inplace=False).astype(np.uint16),
    )


def test_gibbs_3d():
    image3d = np.zeros((6 * Nre, 6 * Nre, 2))
    image3d[:, :, 0] = image_gibbs
    image3d[:, :, 1] = image_gibbs

    image3d_cor = gibbs_removal(image3d, slice_axis=2, device="cpu")
    assert_array_almost_equal(image3d_cor[:, :, 0], image_cor)
    assert_array_almost_equal(image3d_cor[:, :, 1], image_cor)


def test_gibbs_4d():
    image4d = np.zeros((6 * Nre, 6 * Nre, 2, 2))
    image4d[:, :, 0, 0] = image_gibbs
    image4d[:, :, 1, 0] = image_gibbs
    image4d[:, :, 0, 1] = image_gibbs
    image4d[:, :, 1, 1] = image_gibbs

    image4d_cor = gibbs_removal(image4d, device="cpu")
    assert_array_almost_equal(image4d_cor[:, :, 0, 0], image_cor)
    assert_array_almost_equal(image4d_cor[:, :, 1, 0], image_cor)
    assert_array_almost_equal(image4d_cor[:, :, 0, 1], image_cor)
    assert_array_almost_equal(image4d_cor[:, :, 1, 1], image_cor)


def test_swapped_gibbs_2d():
    # 2D case: In this case slice_axis is a dummy variable. Since data is
    # already a single 2D image, to axis swapping is required
    image_cor0 = gibbs_removal(image_gibbs, slice_axis=0, inplace=False, device="cpu")
    assert_array_almost_equal(image_cor0, image_cor)

    image_cor1 = gibbs_removal(image_gibbs, slice_axis=1, inplace=False, device="cpu")
    assert_array_almost_equal(image_cor1, image_cor)

    image_cor2 = gibbs_removal(image_gibbs, slice_axis=2, inplace=False, device="cpu")
    assert_array_almost_equal(image_cor2, image_cor)


def test_swapped_gibbs_3d():
    image3d = np.zeros((6 * Nre, 2, 6 * Nre))
    image3d[:, 0, :] = image_gibbs
    image3d[:, 1, :] = image_gibbs

    image3d_cor = gibbs_removal(image3d, slice_axis=1, device="cpu")
    assert_array_almost_equal(image3d_cor[:, 0, :], image_cor)
    assert_array_almost_equal(image3d_cor[:, 1, :], image_cor)

    image3d = np.zeros((2, 6 * Nre, 6 * Nre))
    image3d[0, :, :] = image_gibbs
    image3d[1, :, :] = image_gibbs

    image3d_cor = gibbs_removal(image3d, slice_axis=0, device="cpu")
    assert_array_almost_equal(image3d_cor[0, :, :], image_cor)
    assert_array_almost_equal(image3d_cor[1, :, :], image_cor)


def test_swapped_gibbs_4d():
    image4d = np.zeros((2, 6 * Nre, 6 * Nre, 2))
    image4d[0, :, :, 0] = image_gibbs
    image4d[1, :, :, 0] = image_gibbs
    image4d[0, :, :, 1] = image_gibbs
    image4d[1, :, :, 1] = image_gibbs

    image4d_cor = gibbs_removal(image4d, slice_axis=0, device="cpu")
    assert_array_almost_equal(image4d_cor[0, :, :, 0], image_cor)
    assert_array_almost_equal(image4d_cor[1, :, :, 0], image_cor)
    assert_array_almost_equal(image4d_cor[0, :, :, 1], image_cor)
    assert_array_almost_equal(image4d_cor[1, :, :, 1], image_cor)


def test_gibbs_errors():
    assert_raises(ValueError, gibbs_removal, np.ones((2, 2, 2, 2, 2)))
    assert_raises(ValueError, gibbs_removal, np.ones(2))
    assert_raises(ValueError, gibbs_removal, np.ones((2, 2, 2)), slice_axis=3)
    assert_raises(TypeError, gibbs_removal, image_gibbs.copy(), inplace="True")
    # Test for valid num_processes
    assert_raises(TypeError, gibbs_removal, image_gibbs.copy(), num_processes="1")
    assert_raises(ValueError, gibbs_removal, image_gibbs.copy(), num_processes=0)
    # Test for valid input dimensionality
    assert_raises(ValueError, gibbs_removal, np.ones(2))  # 1D
    assert_raises(ValueError, gibbs_removal, np.ones((2, 2, 2, 2, 2)))  # 5D
    # Images smaller than n_points + 1 along an in-plane axis
    assert_raises(ValueError, gibbs_removal, np.ones((3, 8)), n_points=3)
    assert_raises(ValueError, gibbs_removal, np.ones((8, 8, 3)), slice_axis=0)
    assert_raises(ValueError, gibbs_removal, image_gibbs.copy(), n_points=0)


def test_gibbs_subfunction():
    # This complementary test is to make sure that Gibbs suppression
    # sub-functions are properly implemented

    # Testing correction along axis 0
    image_a0 = _gibbs_removal_1d(image_gibbs, axis=0)
    # After this step tv along axis 0 should provide lower values than along
    # axis 1
    tv0_a0_r, tv0_a0_l = _image_tv(image_a0, axis=0)
    tv0_a0 = np.minimum(tv0_a0_r, tv0_a0_l)
    tv1_a0_r, tv1_a0_l = _image_tv(image_a0, axis=1)
    tv1_a0 = np.minimum(tv1_a0_r, tv1_a0_l)
    # Let's check that
    mean_tv0 = np.mean(abs(tv0_a0))
    mean_tv1 = np.mean(abs(tv1_a0))
    assert_(mean_tv0 < mean_tv1)

    # Testing correction along axis 1
    image_a1 = _gibbs_removal_1d(image_gibbs, axis=1)
    # After this step tv along axis 1 should provide higher values than along
    # axis 0
    tv0_a1_r, tv0_a1_l = _image_tv(image_a1, axis=0)
    tv0_a1 = np.minimum(tv0_a1_r, tv0_a1_l)
    tv1_a1_r, tv1_a1_l = _image_tv(image_a1, axis=1)
    tv1_a1 = np.minimum(tv1_a1_r, tv1_a1_l)
    # Let's check that
    mean_tv0 = np.mean(abs(tv0_a1))
    mean_tv1 = np.mean(abs(tv1_a1))
    assert_(mean_tv0 > mean_tv1)


def test_non_square_image():
    # Produce non-square 2D image
    Nori = 32
    img = np.zeros((6 * Nori, 6 * Nori))
    img[Nori : 2 * Nori, Nori : 2 * Nori] = 1
    img[2 * Nori : 3 * Nori, Nori : 3 * Nori] = 1
    img[3 * Nori : 4 * Nori, 2 * Nori : 3 * Nori] = 2
    img[4 * Nori : 5 * Nori, 3 * Nori : 5 * Nori] = 3

    # Corrupt image with gibbs ringing
    c = np.fft.fft2(img)
    c = np.fft.fftshift(c)
    c_crop = c[48:144, :]
    img_gibbs = abs(np.fft.ifft2(c_crop) / 2)

    # Produce ground truth
    Nre = 16
    img_gt = np.zeros((6 * Nre, 6 * Nori))
    img_gt[Nre : 2 * Nre, Nori : 2 * Nori] = 1
    img_gt[2 * Nre : 3 * Nre, Nori : 3 * Nori] = 1
    img_gt[3 * Nre : 4 * Nre, 2 * Nori : 3 * Nori] = 2
    img_gt[4 * Nre : 5 * Nre, 3 * Nori : 5 * Nori] = 3

    # Suppressing gibbs artefacts
    img_cor = gibbs_removal(img_gibbs, inplace=False)

    # Correction of gibbs ringing have to be closer to gt than denoised image
    diff_raw = np.mean(abs(img_gibbs - img_gt))
    diff_cor = np.mean(abs(img_cor - img_gt))
    assert_(diff_raw > diff_cor)


@pytest.fixture(scope="module")
def webgpu():
    device = default_device(required=False)
    if device is None:
        pytest.skip("no WebGPU GPU available")
    return device


@pytest.mark.parametrize("slice_axis", [0, 2])
def test_gibbs_webgpu_matches_cpu(webgpu, slice_axis):
    image = image_gibbs[:, 3:]
    vol = np.stack([image, 2 * image[::-1], 3 * image[:, ::-1]], axis=slice_axis)
    vol = np.stack([vol, vol + 1], axis=3)
    cpu = gibbs_removal(vol, slice_axis=slice_axis, inplace=False, device="cpu")
    gpu = gibbs_removal(vol, slice_axis=slice_axis, inplace=False, device="webgpu")
    # float32 rounding can flip the shift picked for a near tie
    diff = np.abs(gpu - cpu) / np.abs(cpu).max()
    assert_array_less(np.median(diff), 1e-5)
    assert_array_less(np.percentile(diff, 99), 1e-3)


def test_gibbs_webgpu_2d(webgpu):
    image_gpu = gibbs_removal(image_gibbs, inplace=False, device="webgpu")
    assert_allclose(image_gpu, image_cor, atol=1e-2)


def test_gibbs_device_errors():
    assert_raises(ValueError, gibbs_removal, image_gibbs, device="cuda")
    assert_raises(ValueError, gibbs_removal, np.ones((8, 513)), device="webgpu")
    assert_raises(TypeError, gibbs_removal, image_gibbs + 1j, device="webgpu")


@pytest.mark.parametrize("case", ["large", "complex"])
def test_gibbs_auto_uses_cpu(case):
    if case == "large":
        image = np.tile(image_gibbs[:8], (1, 6))[:, :520]
    else:
        image = image_gibbs * np.exp(0.5j)
    assert_array_equal(
        gibbs_removal(image, inplace=False),
        gibbs_removal(image, inplace=False, device="cpu"),
    )
