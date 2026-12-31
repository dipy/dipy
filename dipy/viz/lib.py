"""Optional packages of ``dipy.viz`` and the versions it requires."""

from importlib.util import find_spec

from dipy.utils.optpkg import lazy_import, optional_package

FURY_MIN_VERSION = "2.2.1"

fury, has_fury, _ = optional_package(
    "fury",
    min_version=FURY_MIN_VERSION,
    trip_msg=(
        f"DIPY visualization requires FURY {FURY_MIN_VERSION} or higher. "
        "Install or upgrade it with pip install -U fury. See https://fury.gl/"
    ),
)
# The deprecated VTK-based Horizon and panel modules only run on FURY 0.x.
_, has_fury_legacy, _ = optional_package(
    "fury", min_version="0.10.0", max_version="1.0.0"
)

imgui_bundle, has_imgui, _ = optional_package("imgui_bundle", min_version="1.93.0")
glfw, _, _ = optional_package("glfw")
wgpu, _, _ = optional_package("wgpu")
_, has_pygfx, _ = optional_package("pygfx")
Image, _, _ = optional_package("PIL.Image")

matplotlib, has_matplotlib, _ = optional_package("matplotlib")
# pyplot and basemap are loaded on first use: executing pyplot picks a backend.
plt = lazy_import("matplotlib.pyplot") if has_matplotlib else matplotlib
has_basemap = has_matplotlib and find_spec("mpl_toolkits.basemap") is not None
if has_basemap:
    bm = lazy_import("mpl_toolkits.basemap")
else:
    bm, _, _ = optional_package("mpl_toolkits.basemap")
