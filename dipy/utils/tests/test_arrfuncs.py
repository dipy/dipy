"""Testing array utilities."""

import sys

import numpy as np
from numpy.testing import (
    assert_array_almost_equal,
    assert_array_equal,
    assert_equal,
    assert_raises,
)

from dipy.testing import assert_false, assert_true
from dipy.testing.decorators import set_random_number_generator
from dipy.utils.arrfuncs import as_native_array, normalize_tuple, pinv

NATIVE_ORDER = "<" if sys.byteorder == "little" else ">"
SWAPPED_ORDER = ">" if sys.byteorder == "little" else "<"


def test_as_native():
    arr = np.arange(5)  # native
    assert_equal(arr.dtype.byteorder, "=")
    narr = as_native_array(arr)
    assert_true(arr is narr)
    sdt = arr.view(arr.dtype.newbyteorder("s"))
    barr = arr.astype(sdt.dtype)
    assert_equal(barr.dtype.byteorder, SWAPPED_ORDER)
    narr = as_native_array(barr)
    assert_false(barr is narr)
    assert_array_equal(barr, narr)
    assert_equal(narr.dtype.byteorder, NATIVE_ORDER)


@set_random_number_generator()
def test_pinv(rng=None):
    arr = rng.standard_normal((4, 4, 4, 3, 7))
    _pinv = pinv(arr)
    for i in range(4):
        for j in range(4):
            for k in range(4):
                assert_array_almost_equal(_pinv[i, j, k], np.linalg.pinv(arr[i, j, k]))


def test_normalize_tuple():
    assert_equal(normalize_tuple(2), (2, 2, 2))
    assert_equal(normalize_tuple([2]), (2, 2, 2))
    assert_equal(normalize_tuple(np.array([2, 2, 1])), (2, 2, 1))
    assert_equal(normalize_tuple(0.5, size=2), (0.5, 0.5))
    assert_true(isinstance(normalize_tuple([2, 2, 1]), tuple))

    for bad in ([], [2, 2], [1, 2, 3, 4], [[1, 2, 3]]):
        assert_raises(ValueError, normalize_tuple, bad)
