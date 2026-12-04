import importlib
import sys
import warnings

import numpy as np
import numpy.testing as npt
import pytest

from dipy.data import get_fnames
from dipy.nn.evac import EVACPlus, prepare_img
from dipy.utils.optpkg import optional_package

tf, have_tf, _ = optional_package("tensorflow", min_version="2.18.0")
if have_tf:
    with warnings.catch_warnings():
        msg = ".*uses TensorFlow.*install PyTorch.*"
        warnings.filterwarnings("ignore", message=msg, category=DeprecationWarning)
        from dipy.nn.tf.evac import EVACPlus as TFEVACPlus


def _test_data():
    data = np.load(get_fnames(name="evac_test_data"))
    return data["input"], data["output"]


def test_default_weights():
    input_arr, output_arr = _test_data()
    evac_model = EVACPlus(device="cpu")
    npt.assert_equal(evac_model.device, "cpu")
    results_arr = evac_model.predict(input_arr[0], np.eye(4), return_prob=True)
    npt.assert_almost_equal(results_arr, output_arr[0], decimal=2)

    mask = evac_model.predict(input_arr[0], np.eye(4))
    npt.assert_array_equal(np.unique(mask), [0, 1])


@pytest.mark.parametrize("batch_size", [1, 2])
def test_default_weights_batch(batch_size):
    input_arr, output_arr = _test_data()
    evac_model = EVACPlus(device="cpu")
    fake_affine = np.array([np.eye(4)] * len(input_arr))
    results_arr = evac_model.predict(
        list(input_arr), fake_affine, batch_size=batch_size, return_prob=True
    )
    npt.assert_almost_equal(results_arr, output_arr, decimal=2)


@pytest.mark.skipif(not have_tf, reason="Requires TensorFlow")
def test_default_weights_tf():
    input_arr, output_arr = _test_data()
    evac_model = TFEVACPlus()
    results_arr = evac_model.predict(input_arr[0], np.eye(4), return_prob=True)
    npt.assert_almost_equal(results_arr, output_arr[0], decimal=2)


def test_prepare_img():
    image = np.random.default_rng(0).random((32, 16, 48, 3))
    inputs = prepare_img(image)
    npt.assert_equal(len(inputs), 5)
    for level, x in enumerate(inputs):
        npt.assert_equal(x.dtype, np.float32)
        npt.assert_equal(x.shape, (3, 1) + tuple(s // 2**level for s in (32, 16, 48)))
    npt.assert_array_equal(inputs[0][:, 0], np.moveaxis(image, -1, 0).astype("f4"))


def test_wrong_inputs():
    npt.assert_raises(ValueError, EVACPlus, device="webgpu")
    with pytest.warns(DeprecationWarning, match="use_cuda"):
        npt.assert_raises(ValueError, EVACPlus, use_cuda=True, device="cpu")
    evac_model = EVACPlus(device="cpu", num_threads=1)
    npt.assert_raises(
        ValueError, evac_model.load_model_weights, get_fnames(name="mindgrab_weights")
    )
    T1 = np.ones((3, 32, 32, 32))
    fake_affine = np.array([np.eye(4), np.eye(4), np.eye(4)])
    npt.assert_raises(ValueError, evac_model.predict, T1, fake_affine)


def test_deprecated_torch_module():
    sys.modules.pop("dipy.nn.torch.evac", None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        module = importlib.import_module("dipy.nn.torch.evac")

    with pytest.warns(DeprecationWarning, match="dipy.nn.evac.EVACPlus") as record:
        npt.assert_(module.EVACPlus is EVACPlus)
    npt.assert_equal(record[0].filename, __file__)

    with pytest.warns(DeprecationWarning, match="dipy.nn.torch.vnet3d.Model"):
        from dipy.nn.torch.evac import Model
    npt.assert_(Model is importlib.import_module("dipy.nn.torch.vnet3d").Model)

    npt.assert_raises(AttributeError, getattr, module, "not_an_attribute")
