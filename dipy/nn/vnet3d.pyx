# cython: boundscheck=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: wraparound=False
"""CPU inference of the EVAC+ V-net, without any deep learning framework.

Activations are stored channel-last in volumes zero padded by two voxels on
each side, shape (D + 4, H + 4, W + 4, C), so that the 5x5x5 convolutions run
as sums of BLAS matrix products, see ``dipy/nn/conv3d.pxd``. The layers that
handle at most three channels run with NumPy.
"""

import numpy as np
from scipy.special import expit

from cython.parallel cimport prange
from libc.math cimport sqrt

from dipy.nn.conv3d cimport conv_taps, conv_taps_packed
from dipy.nn.unet3d import weight_from_state
from dipy.utils.omp import determine_num_threads


cdef float LAYER_NORM_EPS = <float>1e-5
KERNEL_SIZE = 5
PAD = KERNEL_SIZE // 2
# Up to this number of input channels, the convolutions pack the taps along x.
PACK_MAX_CHANNELS = 4
# Number of times the V-net halves the volume size.
DEPTH = 4
# Name, input channels, width as a multiple of the model scale, number of
# convolutions, resampling and channels of the skipped connection of each
# block, in the order of the forward pass.
BLOCKS = (
    ("block1", 1, 1, 1, "down", 1),
    ("block2", 2, 2, 2, "down", 2),
    ("block3", 2, 4, 3, "down", 2),
    ("block4", 2, 8, 3, "down", 2),
    ("block5", 2, 16, 3, "up", 2),
    ("up_block1", 3, 8, 3, "up", 1),
    ("up_block2", 3, 4, 3, "up", 1),
    ("up_block3", 3, 2, 2, "up", 1),
    ("up_block4", 2, 1, 1, "none", 1),
)
# Index of the convolution and of the layer normalization of each layer in
# ``Block.layer_list``: convolution, dropout, move, normalization, move, ReLU.
LAYER_STRIDE = 6
NORM_INDEX = 3


cdef void _bias_norm_relu(float[:, :, :, ::1] buf, float[::1] bias,
                          float[::1] gamma, float[::1] beta, int pad,
                          int n_threads) noexcept nogil:
    """Bias, layer normalization over the channels and ReLU, in place.

    The padding is set to zero.
    """
    cdef:
        Py_ssize_t nz = buf.shape[0]
        Py_ssize_t ny = buf.shape[1]
        Py_ssize_t nx = buf.shape[2]
        Py_ssize_t nc = buf.shape[3]
        Py_ssize_t z, y, x, c
        double mean, var, diff, inv_std
        float value

    for z in prange(nz, num_threads=n_threads, schedule="static"):
        for y in range(ny):
            for x in range(nx):
                if z < pad or z >= nz - pad or y < pad or y >= ny - pad \
                        or x < pad or x >= nx - pad:
                    for c in range(nc):
                        buf[z, y, x, c] = 0
                    continue
                mean = 0
                for c in range(nc):
                    buf[z, y, x, c] = buf[z, y, x, c] + bias[c]
                    mean = mean + buf[z, y, x, c]
                mean = mean / nc
                var = 0
                for c in range(nc):
                    diff = buf[z, y, x, c] - mean
                    var = var + diff * diff
                inv_std = 1 / sqrt(var / nc + LAYER_NORM_EPS)
                for c in range(nc):
                    value = <float>((buf[z, y, x, c] - mean) * inv_std
                                    * gamma[c] + beta[c])
                    buf[z, y, x, c] = value if value > 0 else 0


def _conv_layer(src, layer, n_threads):
    """5x5x5 convolution, layer normalization and ReLU.

    Parameters
    ----------
    src : np.ndarray (D + 4, H + 4, W + 4, C)
        Padded input.
    layer : tuple of np.ndarray
        Packed kernel (125, C, n_out), bias, normalization weight and
        normalization bias, each (n_out,).
    n_threads : int
        Number of OpenMP threads.

    Returns
    -------
    np.ndarray (D + 4, H + 4, W + 4, n_out)
        Padded output.
    """
    cdef:
        float[:, :, :, ::1] c_src = src
        float[:, :, :, ::1] c_dst
        float[:, ::1] c_packed
        float[:, :, ::1] c_kernel
        float[::1] c_bias = layer[1]
        float[::1] c_gamma = layer[2]
        float[::1] c_beta = layer[3]
        int threads = n_threads
        int size = KERNEL_SIZE
        int pad = PAD

    kernel = layer[0]
    n_in = src.shape[3]
    dst = np.empty(src.shape[:3] + (kernel.shape[2],), dtype=np.float32)
    c_dst = dst
    if n_in <= PACK_MAX_CHANNELS:
        c_kernel = kernel.reshape(size * size, size * n_in, -1)
        c_packed = np.empty(
            (src.size // n_in - size + 1, size * n_in), dtype=np.float32
        )
        with nogil:
            conv_taps_packed(c_src, c_packed, c_kernel, c_dst, size, threads)
    else:
        c_kernel = kernel
        with nogil:
            conv_taps(c_src, c_kernel, c_dst, size, False)
    with nogil:
        _bias_norm_relu(c_dst, c_bias, c_gamma, c_beta, pad, threads)
    return dst


def _pad(x):
    """Zero pad a channel-last volume by ``PAD`` voxels on each side.

    Parameters
    ----------
    x : np.ndarray (D, H, W, C)
        Volume.

    Returns
    -------
    np.ndarray (D + 4, H + 4, W + 4, C)
        Padded volume, as float32.
    """
    return np.pad(
        np.asarray(x, dtype=np.float32), ((PAD, PAD),) * 3 + ((0, 0),)
    )


def _interior(x):
    """Remove the padding of a channel-last volume.

    Parameters
    ----------
    x : np.ndarray (D + 4, H + 4, W + 4, C)
        Padded volume.

    Returns
    -------
    np.ndarray (D, H, W, C)
        View of the volume without padding.
    """
    return x[PAD:-PAD, PAD:-PAD, PAD:-PAD]


def _down(x, kernel, bias):
    """2x2x2 convolution with stride 2 and one output channel, then ReLU.

    Parameters
    ----------
    x : np.ndarray (D + 4, H + 4, W + 4, C)
        Padded input.
    kernel : np.ndarray (8 * C,)
        Kernel indexed ((a, b, c), input channel), where (a, b, c) is the
        position of the input voxel in its 2x2x2 block.
    bias : float
        Bias.

    Returns
    -------
    np.ndarray (D // 2 + 4, H // 2 + 4, W // 2 + 4, 1)
        Padded output.
    """
    x = _interior(x)
    d, h, w, c = x.shape
    blocks = x.reshape(d // 2, 2, h // 2, 2, w // 2, 2, c)
    blocks = blocks.transpose(0, 2, 4, 1, 3, 5, 6).reshape(-1, 8 * c)
    y = (blocks @ kernel + bias).reshape(d // 2, h // 2, w // 2, 1)
    return _pad(np.maximum(y, 0))


def _up(x, kernel, bias):
    """2x2x2 transposed convolution with stride 2 and one output channel,
    then ReLU.

    Parameters
    ----------
    x : np.ndarray (D + 4, H + 4, W + 4, C)
        Padded input.
    kernel : np.ndarray (C, 8)
        Kernel indexed (input channel, (a, b, c)), where (a, b, c) is the
        position of the output voxel in its 2x2x2 block.
    bias : float
        Bias.

    Returns
    -------
    np.ndarray (2 * D + 4, 2 * H + 4, 2 * W + 4, 1)
        Padded output.
    """
    x = _interior(x)
    d, h, w, _ = x.shape
    y = (x @ kernel + bias).reshape(d, h, w, 2, 2, 2)
    y = y.transpose(0, 3, 1, 4, 2, 5).reshape(2 * d, 2 * h, 2 * w, 1)
    return _pad(np.maximum(y, 0))


def _block(x, passed, block, n_threads):
    """Block of the V-net.

    Parameters
    ----------
    x : np.ndarray (D + 4, H + 4, W + 4, C)
        Padded input.
    passed : np.ndarray (D + 4, H + 4, W + 4, P)
        Padded skipped connection.
    block : dict
        Packed weights of the block.
    n_threads : int
        Number of OpenMP threads.

    Returns
    -------
    fwd : np.ndarray (D + 4, H + 4, W + 4, P)
        Sum over the channels of the convolutions, added to ``passed``.
    out : np.ndarray
        ``fwd`` after the downsampling or upsampling layer, if any.
    """
    for layer in block["layers"]:
        x = _conv_layer(x, layer, n_threads)
    fwd = x.sum(axis=-1, keepdims=True, dtype=np.float32) + passed
    if block["type"] == "down":
        return fwd, _down(fwd, block["kernel"], block["bias"])
    if block["type"] == "up":
        return fwd, _up(fwd, block["kernel"], block["bias"])
    return fwd, fwd


def pack_evac_weights(state):
    """Pack the PyTorch weights of EVAC+ for ``evac_forward_cpu``.

    Parameters
    ----------
    state : dict
        State dict of ``dipy.nn.torch.vnet3d.Model``, parameter names mapped to
        arrays.

    Returns
    -------
    dict
        Packed weights, keyed by block name.
    """
    if "block1.layer_list.0.weight" not in state:
        raise ValueError("The state dict does not hold EVAC+ weights")
    scale = np.shape(state["block1.layer_list.0.weight"])[0]
    expected = {"conv_pred.weight", "conv_pred.bias"}
    packed = {}
    for name, n_in, width, n_layers, kind, n_passed in BLOCKS:
        n_out = width * scale
        layers = []
        for i in range(n_layers):
            conv = f"{name}.layer_list.{LAYER_STRIDE * i}"
            norm = f"{name}.layer_list.{LAYER_STRIDE * i + NORM_INDEX}"
            names = (f"{conv}.weight", f"{conv}.bias", f"{norm}.weight",
                     f"{norm}.bias")
            expected.update(names)
            weight = weight_from_state(
                state, names[0], (n_out, n_in) + (KERNEL_SIZE,) * 3
            )
            kernel = np.ascontiguousarray(
                weight.transpose(2, 3, 4, 1, 0).reshape(-1, n_in, n_out)
            )
            layers.append(
                (kernel,)
                + tuple(weight_from_state(state, n, (n_out,)) for n in names[1:])
            )
            n_in = n_out
        packed[name] = {"layers": layers, "type": kind}
        if kind == "none":
            continue
        names = (f"{name}.layer_list2.0.weight", f"{name}.layer_list2.0.bias")
        expected.update(names)
        if kind == "down":
            weight = weight_from_state(state, names[0], (1, n_passed, 2, 2, 2))
            kernel = weight[0].transpose(1, 2, 3, 0).reshape(-1)
        else:
            weight = weight_from_state(state, names[0], (n_passed, 1, 2, 2, 2))
            kernel = weight[:, 0].reshape(n_passed, 8)
        packed[name]["kernel"] = np.ascontiguousarray(kernel)
        packed[name]["bias"] = weight_from_state(state, names[1], (1,))[0]
    if set(state) != expected:
        raise ValueError("The state dict does not hold EVAC+ weights")
    weight = weight_from_state(state, "conv_pred.weight", (2, 1, 1, 1, 1)).ravel()
    bias = weight_from_state(state, "conv_pred.bias", (2,))
    packed["pred"] = (weight[0] - weight[1], bias[0] - bias[1])
    return packed


def evac_forward_cpu(volumes, weights, *, num_threads=None):
    """Run the EVAC+ V-net on the CPU.

    Same network as ``dipy.nn.torch.vnet3d.Model`` :footcite:p:`Park2024`: four
    encoder blocks and a bottom block taking the input resampled at each
    level, then four decoder blocks taking the skipped connections. Each block
    chains 5x5x5 convolutions followed by a layer normalization over the
    channels and a ReLU, sums its output over the channels and adds the
    skipped connection, then resamples with a 2x2x2 convolution with stride 2
    or a 2x2x2 transposed convolution with stride 2.

    Parameters
    ----------
    volumes : sequence of np.ndarray
        The input volume (D, H, W), then the input resampled at 2, 4, 8 and 16
        times its voxel size, (D // 2, H // 2, W // 2) and so on. D, H and W
        should be multiples of 16.
    weights : dict
        PyTorch state dict of the network, or the output of
        ``pack_evac_weights``.
    num_threads : int, optional
        Number of threads of the OpenMP loops. If None, the value of the
        ``OMP_NUM_THREADS`` environment variable is used if set, otherwise
        all available cores. If < 0, the maximal number of threads minus
        $|num_threads + 1|$ is used (enter -1 to use as many threads as
        possible). 0 raises an error. The matrix products use the threads of
        the BLAS library.

    Returns
    -------
    np.ndarray (2, D, H, W)
        Probability of the brain, then of the background, as float32.

    References
    ----------
    .. footbibliography::
    """
    volumes = [np.asarray(v, dtype=np.float32) for v in volumes]
    if len(volumes) != DEPTH + 1:
        raise ValueError(
            f"volumes should hold {DEPTH + 1} volumes, got {len(volumes)}"
        )
    shape = volumes[0].shape
    factor = 2 ** DEPTH
    if len(shape) != 3 or any(s % factor for s in shape):
        raise ValueError(
            f"The first volume should be 3D with a shape multiple of {factor}, "
            f"got {shape}"
        )
    for level, volume in enumerate(volumes[1:], start=1):
        expected = tuple(s // 2 ** level for s in shape)
        if volume.shape != expected:
            raise ValueError(
                f"Volume {level} should have shape {expected}, got {volume.shape}"
            )
    if "block1" not in weights:
        weights = pack_evac_weights(weights)
    threads = determine_num_threads(num_threads)

    inputs = [_pad(v[..., None]) for v in volumes]
    x = inputs[0]
    skips = []
    for level, name in enumerate(("block1", "block2", "block3", "block4"), 1):
        fwd, x = _block(x, x, weights[name], threads)
        skips.append(fwd)
        x = np.concatenate([x, inputs[level]], axis=-1)
    _, up = _block(x, x, weights["block5"], threads)
    for name in ("up_block1", "up_block2", "up_block3", "up_block4"):
        x = np.concatenate([skips.pop(), up], axis=-1)
        _, up = _block(x, up, weights[name], threads)

    scale, offset = weights["pred"]
    brain = expit(scale * _interior(up)[..., 0] + offset)
    return np.stack([brain, 1 - brain]).astype(np.float32)
