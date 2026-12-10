import math

import numpy as np
import numpy.testing as npt
import pytest
import scipy.fft

from dipy.accel import webgpu_fft
from dipy.accel.webgpu import default_device, have_wgpu

LENGTHS = (1, 2, 3, 5, 8, 12, 30, 96, 127, 145, 174, 256, 512)


@pytest.fixture(scope="module")
def device():
    if not have_wgpu:
        pytest.skip("wgpu not installed")
    try:
        return default_device()
    except RuntimeError as e:
        pytest.skip(str(e))


def _random(shape, rng, *, complex_=True):
    x = rng.standard_normal(shape)
    if complex_:
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(np.complex64 if complex_ else np.float32)


def _assert_close(actual, desired):
    npt.assert_equal(actual.shape, desired.shape)
    scale = max(np.abs(desired).max(), 1e-30)
    npt.assert_array_less(np.abs(actual - desired).max() / scale, 1e-5)


@pytest.mark.parametrize("n", [1, 7, 12, 96, 145, 512, 2 * 3 * 5 * 7])
def test_factorize(n):
    radices = webgpu_fft.factorize(n)
    npt.assert_equal(math.prod(radices), n)
    npt.assert_(all(r == 4 or all(r % d for d in range(2, r)) for r in radices))


@pytest.mark.parametrize("n", LENGTHS)
@pytest.mark.parametrize("name", ["fft", "ifft"])
@pytest.mark.parametrize("norm", [None, "ortho", "forward"])
def test_fft_matches_scipy(device, n, name, norm):
    x = _random((3, n, 5), np.random.default_rng(n))
    actual = getattr(webgpu_fft, name)(x, axis=1, norm=norm, device=device)
    _assert_close(actual, getattr(scipy.fft, name)(x, axis=1, norm=norm))


@pytest.mark.parametrize("name", ["fftn", "ifftn", "fft2", "ifft2"])
def test_fftn_matches_scipy(device, name):
    x = _random((4, 30, 17), np.random.default_rng(0))
    for s, axes in [(None, None), ((32, 10), (0, 2)), ((20, 40), None)]:
        if name.endswith("2") and axes is None:
            axes = (-2, -1)
        actual = getattr(webgpu_fft, name)(x, s=s, axes=axes, device=device)
        _assert_close(actual, getattr(scipy.fft, name)(x, s=s, axes=axes))


@pytest.mark.parametrize("n", [None, 1, 17, 145, 146])
def test_rfft_irfft_match_scipy(device, n):
    x = _random((6, 145, 3), np.random.default_rng(1), complex_=False)
    spectrum = scipy.fft.rfft(x, n=n, axis=1)
    _assert_close(webgpu_fft.rfft(x, n=n, axis=1, device=device), spectrum)
    _assert_close(
        webgpu_fft.irfft(spectrum, n=n, axis=1, device=device),
        scipy.fft.irfft(spectrum, n=n, axis=1),
    )


def test_fft_errors():
    x = np.ones((2, webgpu_fft.MAX_LENGTH + 1))
    npt.assert_raises(ValueError, webgpu_fft.fft, x)
    npt.assert_raises(ValueError, webgpu_fft.fft, x, n=0)
    npt.assert_raises(ValueError, webgpu_fft.fft, x[:, :8], norm="unitary")
    npt.assert_raises(ValueError, webgpu_fft.fftn, x[:, :8], s=(8,), axes=(0, 1))
    npt.assert_raises(TypeError, webgpu_fft.rfft, x[:, :8] + 1j)
