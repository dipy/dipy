import numpy as np
import numpy.testing as npt
import pytest

from dipy.nn.torch.utils import run_torch_model
from dipy.testing.decorators import set_random_number_generator
from dipy.utils.optpkg import optional_package

torch, have_torch, _ = optional_package("torch", min_version="2.2.0")

pytestmark = pytest.mark.skipif(not have_torch, reason="Requires Torch")


def linear_model(rng, dtype):
    model = torch.nn.Linear(3, 2).to(getattr(torch, dtype))
    with torch.no_grad():
        model.weight.copy_(torch.from_numpy(rng.standard_normal((2, 3))))
        model.bias.copy_(torch.from_numpy(rng.standard_normal(2)))
    return model.eval()


def linear_reference(model, x):
    weight = model.weight.detach().numpy()
    return x @ weight.T + model.bias.detach().numpy()


@pytest.mark.parametrize("model_dtype", ["float32", "float64"])
@pytest.mark.parametrize("input_dtype", [np.float32, np.float64, np.int64])
@set_random_number_generator()
def test_run_torch_model_casts_to_model_dtype(model_dtype, input_dtype, rng=None):
    model = linear_model(rng, model_dtype)
    x = rng.integers(-5, 5, (4, 3)).astype(input_dtype)

    out = run_torch_model(model, x)

    assert out.dtype == np.dtype(model_dtype)
    npt.assert_allclose(
        out, linear_reference(model, x.astype(model_dtype)), rtol=1e-5, atol=1e-6
    )


@set_random_number_generator()
def test_run_torch_model_accepts_tensors(rng=None):
    model = linear_model(rng, "float32")
    x = rng.standard_normal((4, 3)).astype(np.float32)

    out = run_torch_model(model, torch.from_numpy(x))

    npt.assert_allclose(out, linear_reference(model, x), rtol=1e-5, atol=1e-6)


@set_random_number_generator()
def test_run_torch_model_accepts_negative_strides(rng=None):
    model = linear_model(rng, "float32")
    x = rng.standard_normal((4, 3)).astype(np.float32)[::-1]

    out = run_torch_model(model, x)

    npt.assert_allclose(out, linear_reference(model, x), rtol=1e-5, atol=1e-6)


@set_random_number_generator()
def test_run_torch_model_multiple_inputs(rng=None):
    class WeightedSum(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self, a, b):
            return a + self.scale * b

    a = rng.standard_normal((2, 3)).astype(np.float32)
    b = rng.standard_normal((2, 3)).astype(np.float32)

    npt.assert_allclose(
        run_torch_model(WeightedSum(), a, b), a + 2 * b, rtol=1e-6, atol=1e-6
    )


def test_run_torch_model_runs_in_inference_mode():
    class InferenceModeProbe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return torch.zeros_like(x) + float(torch.is_inference_mode_enabled())

    out = run_torch_model(InferenceModeProbe(), np.zeros(3))

    npt.assert_array_equal(out, np.ones(3))
    assert not torch.is_inference_mode_enabled()
