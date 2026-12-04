from itertools import product

import numpy as np
import numpy.testing as npt
import pytest

from dipy.nn.vnet3d import BLOCKS, evac_forward_cpu, pack_evac_weights
from dipy.testing.decorators import set_random_number_generator
from dipy.utils.optpkg import optional_package

torch, have_torch, _ = optional_package("torch", min_version="2.2.0")
if have_torch:
    from dipy.nn.torch.vnet3d import Model

# Wide enough for the convolutions to take both the packed path, up to four
# input channels, and the plain one.
SCALE = 4
SHAPE = (32, 16, 48)


def random_state(rng, *, scale=SCALE):
    """Random weights with the shapes of an EVAC+ state dict."""

    def weight(*shape):
        fan_in = np.prod(shape[1:])
        return (rng.standard_normal(shape) / np.sqrt(fan_in)).astype(np.float32)

    def vector(n, *, center=0):
        return (center + 0.1 * rng.standard_normal(n)).astype(np.float32)

    state = {}
    for name, n_in, width, n_layers, kind, n_passed in BLOCKS:
        n_out = width * scale
        for i in range(n_layers):
            conv = f"{name}.layer_list.{6 * i}"
            norm = f"{name}.layer_list.{6 * i + 3}"
            state[f"{conv}.weight"] = weight(n_out, n_in, 5, 5, 5)
            state[f"{conv}.bias"] = vector(n_out)
            state[f"{norm}.weight"] = vector(n_out, center=1)
            state[f"{norm}.bias"] = vector(n_out)
            n_in = n_out
        if kind == "down":
            state[f"{name}.layer_list2.0.weight"] = weight(1, n_passed, 2, 2, 2)
        elif kind == "up":
            state[f"{name}.layer_list2.0.weight"] = weight(n_passed, 1, 2, 2, 2)
        if kind != "none":
            state[f"{name}.layer_list2.0.bias"] = vector(1, center=0.5)
    state["conv_pred.weight"] = weight(2, 1, 1, 1, 1)
    state["conv_pred.bias"] = vector(2)
    return state


def random_volumes(rng, *, shape=SHAPE):
    """Input volume and its four coarser versions."""
    return [
        rng.random(tuple(s // 2**level for s in shape)).astype(np.float32)
        for level in range(5)
    ]


def reference_evac(volumes, state):
    """Straightforward float64 forward pass, with PyTorch semantics."""

    def w(name):
        return state[name].astype(np.float64)

    def conv_norm_relu(x, conv, norm):
        weight = w(f"{conv}.weight")
        padded = np.pad(x, ((0, 0),) + ((2, 2),) * 3)
        out = w(f"{conv}.bias")[:, None, None, None]
        for a, b, c in product(range(5), repeat=3):
            patch = padded[
                :, a : a + x.shape[1], b : b + x.shape[2], c : c + x.shape[3]
            ]
            out = out + np.einsum("oi,izyx->ozyx", weight[:, :, a, b, c], patch)
        out = (out - out.mean(axis=0)) / np.sqrt(out.var(axis=0) + 1e-5)
        out = out * w(f"{norm}.weight")[:, None, None, None]
        return np.maximum(out + w(f"{norm}.bias")[:, None, None, None], 0)

    def block(x, passed, spec):
        name, _, _, n_layers, kind, _ = spec
        for i in range(n_layers):
            x = conv_norm_relu(
                x, f"{name}.layer_list.{6 * i}", f"{name}.layer_list.{6 * i + 3}"
            )
        fwd = x.sum(axis=0, keepdims=True) + passed
        if kind == "none":
            return fwd, fwd
        weight = w(f"{name}.layer_list2.0.weight")
        bias = w(f"{name}.layer_list2.0.bias")[0]
        if kind == "down":
            out = np.zeros((1,) + tuple(s // 2 for s in fwd.shape[1:]))
            for a, b, c in product(range(2), repeat=3):
                out[0] += np.einsum(
                    "i,izyx->zyx", weight[0, :, a, b, c], fwd[:, a::2, b::2, c::2]
                )
        else:
            out = np.zeros((1,) + tuple(2 * s for s in fwd.shape[1:]))
            for a, b, c in product(range(2), repeat=3):
                out[0, a::2, b::2, c::2] = np.einsum(
                    "i,izyx->zyx", weight[:, 0, a, b, c], fwd
                )
        return fwd, np.maximum(out + bias, 0)

    inputs = [v[None].astype(np.float64) for v in volumes]
    x = inputs[0]
    skips = []
    for level, spec in enumerate(BLOCKS[:4], start=1):
        fwd, x = block(x, x, spec)
        skips.append(fwd)
        x = np.concatenate((x, inputs[level]))
    _, up = block(x, x, BLOCKS[4])
    for spec in BLOCKS[5:]:
        x = np.concatenate((skips.pop(), up))
        _, up = block(x, up, spec)
    logits = np.einsum("o,zyx->ozyx", w("conv_pred.weight").ravel(), up[0])
    logits = logits + w("conv_pred.bias")[:, None, None, None]
    logits = np.exp(logits - logits.max(axis=0))
    return logits / logits.sum(axis=0)


@set_random_number_generator()
def test_evac_forward_cpu(rng=None):
    state = random_state(rng)
    volumes = random_volumes(rng)

    expected = reference_evac(volumes, state)
    result = evac_forward_cpu(volumes, state, num_threads=1)
    npt.assert_equal(result.dtype, np.float32)
    npt.assert_equal(result.shape, (2,) + SHAPE)
    npt.assert_allclose(result, expected, rtol=1e-4, atol=1e-5)

    packed = pack_evac_weights(state)
    for num_threads in (2, -1):
        npt.assert_array_equal(
            evac_forward_cpu(volumes, packed, num_threads=num_threads), result
        )


@set_random_number_generator()
def test_evac_forward_cpu_wrong_inputs(rng=None):
    state = random_state(rng, scale=1)
    volumes = random_volumes(rng)

    npt.assert_raises(ValueError, evac_forward_cpu, volumes[:4], state)
    npt.assert_raises(ValueError, evac_forward_cpu, volumes[1:] + volumes[:1], state)
    cropped = [volumes[0][:24]] + volumes[1:]
    npt.assert_raises(ValueError, evac_forward_cpu, cropped, state)
    npt.assert_raises(ValueError, evac_forward_cpu, volumes, state, num_threads=0)

    npt.assert_raises(ValueError, pack_evac_weights, {"conv_pred.bias": 0})
    missing = dict(state)
    del missing["block3.layer_list.6.weight"]
    npt.assert_raises(ValueError, pack_evac_weights, missing)
    extra = dict(state, **{"block1.layer_list.0.running_mean": np.zeros(1)})
    npt.assert_raises(ValueError, pack_evac_weights, extra)
    wrong = dict(state)
    wrong["up_block2.layer_list2.0.weight"] = np.zeros((2, 1, 2, 2, 2))
    npt.assert_raises(ValueError, pack_evac_weights, wrong)


@pytest.mark.skipif(not have_torch, reason="Requires Torch")
@set_random_number_generator()
def test_torch_matches_cpu(rng=None):
    torch.manual_seed(int(rng.integers(2**31)))
    model = Model(model_scale=SCALE).eval()
    state = {k: v.numpy() for k, v in model.state_dict().items()}
    volumes = random_volumes(rng)

    with torch.no_grad():
        expected = model(*[torch.from_numpy(v[None, None]) for v in volumes])
    npt.assert_allclose(
        evac_forward_cpu(volumes, state), expected[0].numpy(), rtol=1e-4, atol=1e-5
    )
