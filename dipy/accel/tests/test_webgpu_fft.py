import math

import numpy as np
import numpy.testing as npt
import pytest
import scipy.fft

from dipy.accel import webgpu_fft
from dipy.accel.webgpu import default_device, wgpu

LENGTHS = (1, 2, 3, 5, 8, 12, 30, 96, 127, 145, 174, 256, 512)


@pytest.fixture(scope="module")
def device():
    device = default_device(required=False)
    if device is None:
        pytest.skip("no WebGPU GPU available")
    return device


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


@pytest.mark.parametrize(
    "shape, axis, expected",
    [((4, 5, 6), 0, (30, 30)), ((4, 5, 6), 1, (24, 6)), ((4, 5, 6), -1, (20, 1))],
)
def test_line_params(shape, axis, expected):
    npt.assert_equal(webgpu_fft.line_params(shape, axis), expected)


@pytest.mark.parametrize(
    "n, expected", [(1, 32), (32, 32), (33, 64), (145, 160), (256, 256), (512, 256)]
)
def test_workgroup_size(n, expected):
    npt.assert_equal(webgpu_fft.workgroup_size(n), expected)


@pytest.mark.parametrize("n", [2, 7, 512])
def test_twiddles(n):
    actual = webgpu_fft.twiddles(n)
    npt.assert_equal(actual.dtype, np.complex64)
    npt.assert_allclose(actual, scipy.fft.fft(np.eye(n)[1]), atol=1e-6)


@pytest.mark.parametrize("n", [1, 8, 12, 145])
def test_stockham_wgsl(n):
    code, result = webgpu_fft.stockham_wgsl(n)
    stages = len(webgpu_fft.factorize(n))
    npt.assert_equal(code.count("workgroupBarrier();"), stages)
    npt.assert_equal(result, f"buf{stages % 2}")


def test_twiddle_buffer(device):
    buffer = webgpu_fft.twiddle_buffer(device, 12)
    npt.assert_(webgpu_fft.twiddle_buffer(device, 12) is buffer)
    npt.assert_equal(buffer.size, 12 * 8)


@pytest.mark.parametrize("inverse", [False, True])
def test_encode_fft_pair_magnitude(device, inverse):
    rng = np.random.default_rng(2)
    a, b = (rng.standard_normal((3, 12)).astype(np.float32) for _ in range(2))
    usage = wgpu.BufferUsage.STORAGE
    src = tuple(device.create_buffer_with_data(data=v, usage=usage) for v in (a, b))
    dst = device.create_buffer(size=a.nbytes, usage=usage | wgpu.BufferUsage.COPY_SRC)
    encoder = device.create_command_encoder()
    webgpu_fft.encode_fft(
        encoder,
        src,
        dst,
        device=device,
        shape=a.shape,
        axis=1,
        inverse=inverse,
        scale=0.5,
        magnitude=True,
    )
    device.queue.submit([encoder.finish()])
    actual = np.frombuffer(device.queue.read_buffer(dst), np.float32).reshape(a.shape)
    z = a + 1j * b
    spectrum = 12 * scipy.fft.ifft(z, axis=1) if inverse else scipy.fft.fft(z, axis=1)
    _assert_close(actual, 0.5 * np.abs(spectrum))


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
    npt.assert_raises(np.exceptions.AxisError, webgpu_fft.fft, x[:, :8], axis=5)
    npt.assert_raises(np.exceptions.AxisError, webgpu_fft.fft, np.float64(1.0))
    npt.assert_raises(ValueError, webgpu_fft.fftn, x[:, :8], axes=(1, -1))
