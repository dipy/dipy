"""Pairwise mass and spatial moments for contiguous registration images."""

from contextvars import copy_context

import numpy as np
from cython.parallel cimport prange
from libc.math cimport fabs, isfinite

from dipy.accel.omp import determine_num_threads


def _probe_reduction():
    """Distinguish a single pairwise tree from a fold over pairwise blocks."""
    np.setbufsize(128)
    modes = []
    for dtype in (np.float32, np.float64):
        # In either dtype, adding one to this magnitude loses the unit.
        large = 2.0**60
        a = np.zeros(512, dtype=dtype)
        a[0], a[256], a[384] = large, -large, 1
        # The tree loses the unit in its right half. The block fold
        # cancels the large values before adding the final unit.
        result = a.sum()
        if result not in (0, 1):
            return None
        modes.append("blocks" if result else "tree")
        # Also check the eight-lane leaf order against a scalar fold.
        a[1], a[8] = 1, -large
        if a[:128].sum() != 1:
            return None
    return modes[0] if modes[0] == modes[1] else None


# NumPy's buffer size is context-local. Never change the importing context.
_REDUCTION = copy_context().run(_probe_reduction)


ctypedef fused pixel:
    float
    double


cdef struct Moments:
    double mass
    double z
    double y
    double x
    double scale


cdef inline void _combine(Moments *a, Moments *b, const pixel *image) noexcept nogil:
    # Only the denominator rounds to the input dtype at every tree node.
    a.mass = <pixel>(a.mass + b.mass)
    a.z += b.z
    a.y += b.y
    a.x += b.x
    a.scale += b.scale


cdef void _reduce(const pixel *image, Py_ssize_t start, Py_ssize_t n,
                  Py_ssize_t ny, Py_ssize_t nx, Moments *out) noexcept nogil:
    cdef Moments right
    cdef Py_ssize_t k, i, x, y, z, count
    cdef int j
    cdef pixel mass[8]
    cdef double mx[8]
    cdef double my[8]
    cdef double mz[8]
    cdef double v, scale = 0
    if n > 128:
        k = (n // 16) * 8
        _reduce(image, start, k, ny, nx, out)
        _reduce(image, start + k, n - k, ny, nx, &right)
        _combine(out, &right, image)
        return

    # Eight independent lanes per leaf, then a balanced sum and a scalar tail.
    for j in range(8):
        mass[j] = 0
        mx[j] = my[j] = mz[j] = 0
    z = start // (ny * nx)
    y = (start // nx) % ny
    x = start % nx
    i = 0
    while i < n - n % 8:
        count = min(nx - x, n - n % 8 - i)
        for k in range(count):
            j = (i + k) & 7
            v = image[start + i + k]
            mass[j] += <pixel>v
            mx[j] += (x + k) * v
            my[j] += y * v
            mz[j] += z * v
            scale += fabs(v)
        i += count
        x += count
        if x == nx:
            x = 0
            y += 1
            if y == ny:
                y = 0
                z += 1
    j = 1
    while j < 8:
        k = 0
        while k < 8:
            mass[k] += mass[k+j]
            mx[k] += mx[k+j]
            my[k] += my[k+j]
            mz[k] += mz[k+j]
            k += 2*j
        j *= 2
    for k in range(i, n):
        v = image[start + k]
        mass[0] += <pixel>v
        mx[0] += x * v
        my[0] += y * v
        mz[0] += z * v
        scale += fabs(v)
        x += 1
        if x == nx:
            x = 0
            y += 1
            if y == ny:
                y = 0
                z += 1
    out.mass = mass[0]
    out.x = mx[0]
    out.y = my[0]
    out.z = mz[0]
    out.scale = scale


def center_3d(const pixel[:, :, ::1] image, num_threads):
    """Match the active NumPy reduction or defer to SciPy via None."""
    cdef Py_ssize_t n = image.size, ny = image.shape[1], nx = image.shape[2]
    cdef Py_ssize_t blocks = 1, i, step, lo, hi, first, count, capacity
    cdef Py_ssize_t width = 0
    cdef Moments total
    cdef const pixel *src
    if not n or _REDUCTION is None:
        return None
    if _REDUCTION == "blocks":
        # The caller may change the buffer size after importing DIPY.
        width = np.getbufsize()
        blocks = 1 + (n - 1) // width
    else:
        while n // blocks >= 32768:
            blocks *= 2
    cdef int threads = min(determine_num_threads(num_threads), blocks,
                           max(1, n // 65536))
    # Bound scratch space even for the smallest NumPy buffers.
    capacity = min(blocks, 16384) if width else blocks
    storage = np.empty(capacity * sizeof(Moments), dtype=np.uint8)
    cdef unsigned char[::1] buf = storage
    cdef Moments *partial = <Moments *>&buf[0]
    cdef Py_ssize_t[::1] offset
    src = &image[0, 0, 0]
    if width:
        total.mass = total.x = total.y = total.z = total.scale = 0
        first = 0
        while first < blocks:
            count = min(capacity, blocks - first)
            for i in prange(count, nogil=True, num_threads=threads, schedule="static"):
                lo = (first + i) * width
                _reduce(src, lo, min(width, n - lo), ny, nx, &partial[i])
            # Fold in the original order, including across batch boundaries.
            for i in range(count):
                _combine(&total, &partial[i], src)
            first += count
    else:
        # Split the same tree at a fixed depth regardless of the thread count.
        offset = np.empty(blocks + 1, dtype=np.intp)
        offset[0], offset[blocks] = 0, n
        step = blocks
        while step > 1:
            i = 0
            while i < blocks:
                lo, hi = offset[i], offset[i + step]
                offset[i + step // 2] = lo + ((hi - lo) // 16) * 8
                i += step
            step //= 2
        for i in prange(blocks, nogil=True, num_threads=threads, schedule="static"):
            _reduce(src, offset[i], offset[i+1] - offset[i], ny, nx, &partial[i])
        step = 1
        while step < blocks:
            i = 0
            while i < blocks:
                _combine(&partial[i], &partial[i+step], src)
                i += 2*step
            step *= 2
        total = partial[0]
    # Let SciPy handle overflow, including NumPy error reporting.
    if not (isfinite(total.mass) and isfinite(total.x) and
            isfinite(total.y) and isfinite(total.z)):
        return None
    if not (fabs(total.mass) > 1e-6 * total.scale):
        return None
    return total.z / total.mass, total.y / total.mass, total.x / total.mass
