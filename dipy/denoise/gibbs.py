from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import scipy.fft

from dipy.accel.multiproc import determine_num_processes
from dipy.accel.webgpu import default_device, have_wgpu
from dipy.accel.webgpu_fft import MAX_LENGTH
from dipy.denoise.gibbs_webgpu import gibbs_removal_webgpu
from dipy.utils.deprecator import warning_for_keywords
from dipy.utils.logging import logger

_fft = scipy.fft

# Bytes of float data per stack of slices processed together: large enough
# for the operations to outweigh thread overhead, small enough to bound the
# memory of a chunk (about 20 arrays of its size) and to give several chunks
# per volume. float64 stacks hold half the voxels of float32 ones.
_CHUNK_BYTES = 2**20


def _tv_last_axis(x, ptv, ntv, *, pad, diff):
    """Compute the TV of ``x`` along its last axis, from right and left
    neighbours, with circular boundaries.

    Parameters
    ----------
    x : ndarray (..., N)
        Images whose TV is computed along the last axis.
    ptv : ndarray (..., N)
        Output: TV from the right neighbours of each point.
    ntv : ndarray (..., N)
        Output: TV from the left neighbours of each point.
    pad : ndarray (..., N + 2 * (n_points + 1))
        Work buffer holding ``x`` padded circularly on both sides. Its length
        sets ``n_points``, the number of neighbours in the TV.
    diff : ndarray (..., N + 2 * n_points + 1)
        Work buffer for the absolute differences of neighbours in ``pad``.

    Notes
    -----
    ``ptv`` and ``ntv`` are overwritten; the buffers let the 90 calls in
    :func:`_gibbs_removal_1d` reuse memory.
    """
    n = x.shape[-1]
    p = (pad.shape[-1] - n) // 2
    pad[..., :p] = x[..., n - p :]
    pad[..., p : p + n] = x
    pad[..., p + n :] = x[..., :p]
    np.subtract(pad[..., 1:], pad[..., :-1], out=diff)
    np.absolute(diff, out=diff)
    np.copyto(ptv, diff[..., p : p + n])
    np.copyto(ntv, diff[..., p - 1 : p - 1 + n])
    for k in range(1, p - 1):
        ptv += diff[..., p + k : p + k + n]
        ntv += diff[..., p - 1 - k : p - 1 - k + n]


@warning_for_keywords()
def _image_tv(x, *, axis=0, n_points=3):
    """Computes total variation (TV) of images across a given axis and
    along two directions.

    Parameters
    ----------
    x : ndarray (..., M, N)
        Image, or stack of images along the leading axes.
    axis : int (0 or 1)
        Image axis along which TV is calculated.
    n_points : int
        Number of points to be included in TV calculation.

    Returns
    -------
    ptv : ndarray (..., M, N)
        Total variation calculated from the right neighbours of each point.
    ntv : ndarray (..., M, N)
        Total variation calculated from the left neighbours of each point.

    """
    xs = x if axis else np.swapaxes(x, -1, -2)
    n = xs.shape[-1]
    p = n_points + 1
    ptv = np.empty(xs.shape, dtype=xs.dtype)
    ntv = np.empty_like(ptv)
    pad = np.empty(xs.shape[:-1] + (n + 2 * p,), dtype=xs.dtype)
    _tv_last_axis(xs, ptv, ntv, pad=pad, diff=np.empty_like(pad[..., 1:]))

    if axis:
        return ptv, ntv
    else:
        return np.swapaxes(ptv, -1, -2), np.swapaxes(ntv, -1, -2)


@warning_for_keywords()
def _gibbs_removal_1d(x, *, axis=0, n_points=3):
    """Suppresses Gibbs ringing along a given axis using fourier sub-shifts.

    Parameters
    ----------
    x : ndarray (..., M, N)
        Image, or stack of images along the leading axes.
    axis : int (0 or 1)
        Image axis along which Gibbs oscillations are suppressed.
    n_points : int, optional
        Number of neighbours to access local TV (see note).

    Returns
    -------
    xc : ndarray (..., M, N)
        Images with suppressed Gibbs oscillations along the given axis.

    Notes
    -----
    This function suppresses the effects of Gibbs oscillations based on the
    analysis of local total variation (TV). Although artefact correction is
    done based on two adjacent points for each voxel, total variation should be
    accessed in a larger range of neighbours. The number of neighbours to be
    considered in TV calculation can be adjusted using the parameter n_points.

    """
    dtype_float = np.promote_types(x.real.dtype, np.float32)

    ssamp = np.linspace(0.02, 0.9, num=45, dtype=dtype_float)

    xs = x.copy() if axis else np.swapaxes(x, -1, -2).copy()
    if xs.dtype.kind == "u":
        # differences of unsigned values wrap around
        xs = xs.astype(dtype_float)

    # TV for shift zero (baseline)
    tvr, tvl = _image_tv(xs, axis=1, n_points=n_points)
    tvp = np.minimum(tvr, tvl)
    tvn = tvp.copy()

    # Find optimal shift for gibbs removal
    isp = xs.copy()
    isn = xs.copy()
    sp = np.zeros(xs.shape, dtype=dtype_float)
    sn = np.zeros(xs.shape, dtype=dtype_float)
    n = xs.shape[-1]
    c = _fft.fft(xs, axis=-1)
    k = _fft.fftfreq(n, 1 / (2.0j * np.pi))
    k = k.astype(c.dtype, copy=False)
    shifted = np.empty_like(c)
    img = np.empty(xs.shape, dtype=c.real.dtype)
    ptv = np.empty_like(img)
    ntv = np.empty_like(img)
    tvs = np.empty_like(img)
    pad = np.empty(xs.shape[:-1] + (n + 2 * (n_points + 1),), dtype=img.dtype)
    diff = np.empty_like(pad[..., 1:])
    better = np.empty(xs.shape, dtype=bool)
    for s in ssamp:
        ks = k * s
        for sign, img_s, shift, tv in ((1, isp, sp, tvp), (-1, isn, sn, tvn)):
            np.multiply(c, np.exp(sign * ks), out=shifted)
            np.absolute(_fft.ifft(shifted, axis=-1, overwrite_x=True), out=img)
            _tv_last_axis(img, ptv, ntv, pad=pad, diff=diff)
            np.minimum(ptv, ntv, out=tvs)
            np.greater(tv, tvs, out=better)
            # unsafe: integer input keeps the truncating assignment it always had
            np.copyto(img_s, img, where=better, casting="unsafe")
            np.copyto(shift, s, where=better)
            np.copyto(tv, tvs, where=better, casting="unsafe")

    # check non-zero sub-voxel shifts
    idx = np.nonzero(sp + sn)

    # use positive and negative optimal sub-voxel shifts to interpolate to
    # original grid points
    xs[idx] = (isp[idx] - isn[idx]) / (sp[idx] + sn[idx]) * sn[idx] + isn[idx]

    return xs if axis else np.swapaxes(xs, -1, -2)


def _weights(shape):
    """Computes the weights necessary to combine two images processed by
    the 1D Gibbs removal procedure along two different axes.

    See :footcite:p:`Kellner2016` for further details about the method.

    Parameters
    ----------
    shape : tuple
        shape of the image.

    Returns
    -------
    G0 : 2D ndarray
        Weights for the image corrected along axis 0.
    G1 : 2D ndarray
        Weights for the image corrected along axis 1.

    References
    ----------
    .. footbibliography::

    """
    G0 = np.zeros(shape)
    G1 = np.zeros(shape)
    k0 = np.linspace(-np.pi, np.pi, num=shape[0])
    k1 = np.linspace(-np.pi, np.pi, num=shape[1])

    # Middle points
    K1, K0 = np.meshgrid(k1[1:-1], k0[1:-1])
    cosk0 = 1.0 + np.cos(K0)
    cosk1 = 1.0 + np.cos(K1)
    G1[1:-1, 1:-1] = cosk0 / (cosk0 + cosk1)
    G0[1:-1, 1:-1] = cosk1 / (cosk0 + cosk1)

    # Boundaries
    G1[1:-1, 0] = G1[1:-1, -1] = 1
    G1[0, 0] = G1[-1, -1] = G1[0, -1] = G1[-1, 0] = 1 / 2
    G0[0, 1:-1] = G0[-1, 1:-1] = 1
    G0[0, 0] = G0[-1, -1] = G0[0, -1] = G0[-1, 0] = 1 / 2

    return G0, G1


@warning_for_keywords()
def _gibbs_removal_2d(image, *, n_points=3, G0=None, G1=None):
    """Suppress Gibbs ringing of a 2D image :footcite:p:`Kellner2016`,
    :footcite:p:`NetoHenriques2018`.

    Parameters
    ----------
    image : ndarray (..., M, N)
        2D image, or stack of 2D images along the leading axes.
    n_points : int, optional
        Number of neighbours to access local TV (see note). Default is
        set to 3.
    G0 : 2D ndarray, optional
        Weights for the image corrected along axis 0. If not given, the
        function estimates them using the function :func:`_weights`.
    G1 : 2D ndarray, optional
        Weights for the image corrected along axis 1. If not given, the
        function estimates them using the function :func:`_weights`.

    Returns
    -------
    imagec : ndarray (..., M, N)
        Images with reduced Gibbs oscillations.

    Notes
    -----
    This function suppresses the effects of Gibbs oscillations based on the
    analysis of local total variation (TV). Although artefact correction is
    done based on two adjacent points for each voxel, total variation should be
    accessed in a larger range of neighbours. The number of neighbours to be
    considered in TV calculation can be adjusted using the parameter n_points.

    References
    ----------
    .. footbibliography::

    """
    if G0 is None or G1 is None:
        G0, G1 = _weights(image.shape[-2:])

    img_c1 = _gibbs_removal_1d(image, axis=1, n_points=n_points)
    img_c0 = _gibbs_removal_1d(image, axis=0, n_points=n_points)

    axes = (-2, -1)
    C1 = _fft.fftshift(_fft.fft2(img_c1), axes=axes)
    C0 = _fft.fftshift(_fft.fft2(img_c0), axes=axes)
    imagec = abs(_fft.ifft2(C1 * G1 + C0 * G0))

    return imagec


def _select_device(shape):
    """Return 'webgpu' if a GPU can correct images of ``shape``, else 'cpu'."""
    if not have_wgpu or max(shape) > MAX_LENGTH:
        return "cpu"
    try:
        default_device()
    except RuntimeError as e:
        logger.info(f"Gibbs ringing removal runs on the CPU: {e}")
        return "cpu"
    return "webgpu"


def _gibbs_removal_chunk(sl, *, vol, n_points, G0, G1):
    """Suppress Gibbs ringing of the slices ``vol[sl]`` in place."""
    vol[sl] = _gibbs_removal_2d(vol[sl], n_points=n_points, G0=G0, G1=G1)


@warning_for_keywords()
def gibbs_removal(
    vol, *, slice_axis=2, n_points=3, inplace=True, num_processes=1, device="auto"
):
    """Suppresses Gibbs ringing artefacts of images volumes.

    See :footcite:p:`Kellner2016` and :footcite:p:`NetoHenriques2018` for
    further details about the method.

    Parameters
    ----------
    vol : ndarray ([X, Y]), ([X, Y, Z]) or ([X, Y, Z, g])
        Matrix containing one volume (3D) or multiple (4D) volumes of images.
    slice_axis : int (0, 1, or 2)
        Data axis corresponding to the number of acquired slices.
    n_points : int, optional
        Number of neighbour points to access local TV (see note).
    inplace : bool, optional
        If True, the input data is replaced with results. Otherwise, returns
        a new array.
    num_processes : int or None, optional
        Number of threads that process stacks of slices. This only applies to
        3D or 4D `data` arrays. If < 0 the maximal number of cores minus
        ``num_processes + 1`` is used (enter -1 to use as many cores as
        possible). 0 raises an error.
    device : {'auto', 'cpu', 'webgpu'}, optional
        Where the correction runs. 'webgpu' runs it on the GPU in single
        precision, for images of at most 512 voxels per side; results differ
        from the CPU ones by float32 rounding, which can change the sub-voxel
        shift picked for a few voxels. 'auto' uses 'webgpu' when a GPU is
        available and the images fit, else 'cpu'.

    Returns
    -------
    vol : ndarray ([X, Y]), ([X, Y, Z]) or ([X, Y, Z, g])
        Matrix containing one volume (3D) or multiple (4D) volumes of corrected
        images.

    Notes
    -----
    For 4D matrix last element should always correspond to the number of
    diffusion gradient directions.

    References
    ----------
    .. footbibliography::

    """
    nd = vol.ndim

    # check matrix dimension
    if nd > 4:
        raise ValueError("Data have to be a 4D, 3D or 2D matrix")
    elif nd < 2:
        raise ValueError("Data is not an image")

    if not isinstance(inplace, bool):
        raise TypeError("inplace must be a boolean.")

    if device not in ("auto", "cpu", "webgpu"):
        raise ValueError(f"device must be 'auto', 'cpu' or 'webgpu', got {device!r}.")

    num_processes = determine_num_processes(num_processes)

    # check the axis corresponding to different slices
    # 1) This axis cannot be larger than 2
    if slice_axis > 2:
        raise ValueError(
            "Different slices have to be organized along"
            "one of the 3 first matrix dimensions"
        )

    # 2) Reorder axis to allow iteration over the first axis
    elif nd == 3:
        vol = np.moveaxis(vol, slice_axis, 0)
    elif nd == 4:
        vol = np.moveaxis(vol, (slice_axis, 3), (0, 1))

    if nd == 4:
        inishap = vol.shape
        vol = vol.reshape((inishap[0] * inishap[1], inishap[2], inishap[3]))

    if min(vol.shape[-2:]) < n_points + 1:
        raise ValueError("Image dimensions must be at least n_points + 1.")

    # Produce weighting functions for 2D Gibbs removal
    shap = vol.shape
    if device == "auto":
        device = _select_device(shap[-2:])
    G0, G1 = _weights(shap[-2:])

    # Copy data if not inplace
    if not inplace:
        vol = vol.copy()

    # Run Gibbs removal of 2D images
    if device == "webgpu":
        stack = vol[None] if nd == 2 else vol
        stack[...] = gibbs_removal_webgpu(stack, G0=G0, G1=G1, n_points=n_points)
    elif nd == 2:
        vol[:, :] = _gibbs_removal_2d(vol, n_points=n_points, G0=G0, G1=G1)
    else:
        n_slices = shap[0]
        itemsize = np.promote_types(vol.real.dtype, np.float32).itemsize
        size = max(1, _CHUNK_BYTES // (vol[0].size * itemsize))
        chunks = [slice(i, i + size) for i in range(0, n_slices, size)]

        run = partial(_gibbs_removal_chunk, vol=vol, n_points=n_points, G0=G0, G1=G1)
        with ThreadPoolExecutor(max_workers=num_processes) as pool:
            list(pool.map(run, chunks))

    # Reshape data to original format
    if nd == 3:
        vol = np.moveaxis(vol, 0, slice_axis)
    if nd == 4:
        vol = vol.reshape(inishap)
        vol = np.moveaxis(vol, (0, 1), (slice_axis, 3))

    return vol
