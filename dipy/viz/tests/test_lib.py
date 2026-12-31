"""Tests for the optional packages of dipy.viz."""

from packaging.version import Version
import pytest

from dipy.utils.tripwire import TripWireError
from dipy.viz import lib


def test_fury_flags_follow_installed_version():
    version = Version(pytest.importorskip("fury").__version__)

    assert lib.has_fury is (version >= Version("2.2.1"))
    assert lib.has_fury_legacy is (Version("0.10.0") <= version <= Version("1.0.0"))


@pytest.mark.skipif(not lib.has_matplotlib, reason="Requires Matplotlib")
def test_pyplot_draws_a_figure():
    fig = lib.plt.figure()
    lib.plt.close(fig)

    assert isinstance(fig, lib.matplotlib.figure.Figure)


@pytest.mark.skipif(lib.has_basemap, reason="Basemap is installed")
def test_missing_package_raises_on_use():
    with pytest.raises(TripWireError, match="mpl_toolkits.basemap"):
        _ = lib.bm.Basemap
