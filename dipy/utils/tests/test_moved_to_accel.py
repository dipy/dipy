import importlib

import numpy.testing as npt
import pytest


@pytest.mark.parametrize(
    "module, name",
    [
        ("parallel", "paramap"),
        ("multiproc", "determine_num_processes"),
        ("omp", "determine_num_threads"),
    ],
)
def test_moved_to_accel(module, name):
    old = importlib.import_module(f"dipy.utils.{module}")
    new = importlib.import_module(f"dipy.accel.{module}")
    with pytest.warns(DeprecationWarning, match=f"dipy.accel.{module}.{name}"):
        npt.assert_(getattr(old, name) is getattr(new, name))
    npt.assert_raises(AttributeError, getattr, old, "not_an_attribute")
