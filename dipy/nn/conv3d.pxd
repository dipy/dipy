# Building blocks shared by the CPU kernels of the 3D convolutional networks.
#
# Activations are stored channel-last in volumes zero padded by ``size // 2``
# voxels on each side, shape (D + 2p, H + 2p, W + 2p, C). In the flattened
# padded volume, the ``size ** 3`` taps of a convolution are fixed offsets, so
# the convolution is a sum of matrix products over contiguous rows, computed
# with BLAS ``sgemm``. The rows mapped to the padding receive meaningless
# values, which the caller zeroes before the next convolution.

from cython.parallel cimport prange
from scipy.linalg.cython_blas cimport sgemm


cdef inline void conv_taps(float[:, :, :, ::1] src, float[:, :, ::1] kernel,
                           float[:, :, :, ::1] dst, int size,
                           bint accumulate) noexcept nogil:
    """Zero-padded ``size``-cubed convolution with stride 1.

    The result is added to ``dst`` if ``accumulate``, otherwise it replaces
    it. ``src`` and ``dst`` share the padded spatial shape, ``kernel`` is
    indexed (tap, input channel, output channel) with the taps in C order of
    their (z, y, x) offsets.
    """
    cdef:
        char no_transpose = b"N"
        int pad = size // 2
        int hp = <int>src.shape[1]
        int wp = <int>src.shape[2]
        int n_in = <int>src.shape[3]
        int n_out = <int>dst.shape[3]
        int n_rows = ((<int>src.shape[0] - 2 * pad - 1) * hp * wp
                      + (hp - 2 * pad - 1) * wp + wp - 2 * pad)
        int tap, offset
        float one = 1, beta
        float *out = &dst[0, 0, 0, 0] + pad * (hp * wp + wp + 1) * n_out
        float *inp = &src[0, 0, 0, 0]

    for tap in range(size * size * size):
        offset = ((tap // (size * size)) * hp * wp
                  + (tap // size % size) * wp + tap % size)
        beta = 1 if accumulate or tap > 0 else 0
        sgemm(&no_transpose, &no_transpose, &n_out, &n_rows, &n_in, &one,
              &kernel[tap, 0, 0], &n_out, inp + offset * n_in, &n_in, &beta,
              out, &n_out)


cdef inline void conv_taps_packed(float[:, :, :, ::1] src, float[:, ::1] packed,
                                  float[:, :, ::1] kernel,
                                  float[:, :, :, ::1] dst, int size,
                                  int n_threads) noexcept nogil:
    """Zero-padded ``size``-cubed convolution with stride 1, for few input
    channels.

    With few input channels, the matrix products of ``conv_taps`` are too
    thin to be fast. The ``size`` taps along x are first copied side by side
    in ``packed``, of shape (D * H * W - size + 1, size * C) for the padded
    shape (D, H, W) of ``src``, so that the matrix products are ``size``
    times thicker. ``kernel`` is indexed ((z, y) offsets, (x offset, input
    channel), output channel), the memory layout of the ``conv_taps`` kernel.
    """
    cdef:
        char no_transpose = b"N"
        int pad = size // 2
        int hp = <int>src.shape[1]
        int wp = <int>src.shape[2]
        int n_in = <int>src.shape[3]
        int width = size * n_in
        int n_out = <int>dst.shape[3]
        int n_rows = ((<int>src.shape[0] - 2 * pad - 1) * hp * wp
                      + (hp - 2 * pad - 1) * wp + wp - 2 * pad)
        int tap, offset
        Py_ssize_t row, col
        float one = 1, beta
        float *out = &dst[0, 0, 0, 0] + pad * (hp * wp + wp + 1) * n_out
        float *inp = &src[0, 0, 0, 0]

    for row in prange(packed.shape[0], num_threads=n_threads,
                      schedule="static"):
        for col in range(width):
            packed[row, col] = inp[row * n_in + col]
    for tap in range(size * size):
        offset = (tap // size) * hp * wp + (tap % size) * wp
        beta = 0 if tap == 0 else 1
        sgemm(&no_transpose, &no_transpose, &n_out, &n_rows, &width, &one,
              &kernel[tap, 0, 0], &n_out, &packed[offset, 0], &width, &beta,
              out, &n_out)
