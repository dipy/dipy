"""Assets, colors and sizes shared by the Skyline UI."""

from dipy.utils.assets import asset_home, fetch_asset
from dipy.utils.optpkg import optional_package

imgui_bundle, has_imgui, _ = optional_package("imgui_bundle", min_version="1.93.0")
if has_imgui:
    imgui = imgui_bundle.imgui

fury, has_fury, _ = optional_package("fury", min_version="2.2.0")
if has_fury:
    from PIL import Image
else:
    Image = fury


SKYLINE_HOME = asset_home("dipy-skyline")
if not SKYLINE_HOME.exists():
    SKYLINE_HOME.mkdir(parents=True, exist_ok=True)

ASSETS = SKYLINE_HOME / "assets"
if not ASSETS.exists():
    ASSETS.mkdir(parents=True, exist_ok=True)

FONTS = ASSETS / "fonts"
if not FONTS.exists():
    FONTS.mkdir(parents=True, exist_ok=True)

IMAGES = ASSETS / "images"
if not IMAGES.exists():
    IMAGES.mkdir(parents=True, exist_ok=True)

LOGO = fetch_asset("dipy-skyline", "images/dipy-logo.png")
LOGO_SMALL = IMAGES / "dipy-logo-small.png"

if has_fury:
    logo_small_ok = False
    if LOGO_SMALL.exists():
        with Image.open(LOGO_SMALL) as img_small_existing:
            logo_small_ok = img_small_existing.size == (64, 64)

    if not logo_small_ok:
        with Image.open(LOGO) as img:
            img_small = img.convert("RGBA").resize((64, 64), Image.Resampling.LANCZOS)
        img_small.save(LOGO_SMALL, format="PNG", optimize=True)


FONT = fetch_asset("dipy-skyline", "fonts/Inter_18pt-Regular.ttf")
FONT_AWESOME = fetch_asset("dipy-skyline", "fonts/fontawesome-webfont.ttf")


def hex_to_rgba(hex_color, *, alpha=1.0):
    """Convert a hex color code to an RGBA tuple.

    Parameters
    ----------
    hex_color : str
        Hex color code, with or without a leading ``#``.
    alpha : float, optional
        Alpha channel value as a fraction in ``[0, 1]``.

    Returns
    -------
    tuple of float
        ``(r, g, b, alpha)`` with each channel a fraction in ``[0, 1]``.
    """

    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16) / 255.0
    g = int(hex_color[2:4], 16) / 255.0
    b = int(hex_color[4:6], 16) / 255.0
    return (r, g, b, alpha)


SIDEBAR_WIDTH = 360

FONT_SIZE = 15.0
FONT_SIZE_SMALL = 13.0
FONT_SIZE_TITLE = 22.0

# The panel stays a neutral grey: a tinted surround shifts how the grey levels of
# an image are perceived. The accent marks the selection and what is switched on.
THEME = {
    "surface": hex_to_rgba("#212226"),
    "control": hex_to_rgba("#303237"),
    "control_hover": hex_to_rgba("#3B3D43"),
    "border": hex_to_rgba("#3F4147"),
    "track": hex_to_rgba("#54575F"),
    "text": hex_to_rgba("#ECECEA"),
    "text_muted": hex_to_rgba("#A9ABB1"),
    "accent": hex_to_rgba("#EE942E"),
    "on_accent": hex_to_rgba("#1A1A1A"),
    "selection": hex_to_rgba("#EE942E", alpha=0.07),
}

# Direction colors of diffusion MRI: red left-right, green front-back, blue
# up-down. Lightened from the pure hues to stay legible on the panel.
AXIS_COLORS = (
    hex_to_rgba("#F0716B"),
    hex_to_rgba("#6CC275"),
    hex_to_rgba("#7FA6F5"),
)
DIRECTION_SWATCH = tuple(color[:3] for color in AXIS_COLORS)


def apply_style():
    """Set the Skyline colors, spacing and rounding on the current ImGui context."""
    style = imgui.get_style()
    style.window_padding = (16, 12)
    style.frame_padding = (8, 5)
    style.item_spacing = (8, 4)
    style.window_rounding = 8.0
    style.window_border_size = 1.0
    style.popup_rounding = 8.0
    style.popup_border_size = 1.0
    style.frame_rounding = 6.0
    style.scrollbar_size = 10.0
    style.scrollbar_rounding = 5.0
    style.disabled_alpha = 0.45

    transparent = (0.0, 0.0, 0.0, 0.0)
    colors = {
        imgui.Col_.text: THEME["text"],
        imgui.Col_.text_disabled: THEME["text_muted"],
        imgui.Col_.text_selected_bg: (*THEME["accent"][:3], 0.4),
        imgui.Col_.input_text_cursor: THEME["accent"],
        imgui.Col_.window_bg: THEME["surface"],
        imgui.Col_.child_bg: transparent,
        imgui.Col_.popup_bg: THEME["surface"],
        imgui.Col_.border: THEME["border"],
        imgui.Col_.separator: THEME["border"],
        imgui.Col_.frame_bg: THEME["control"],
        imgui.Col_.frame_bg_hovered: THEME["control_hover"],
        imgui.Col_.frame_bg_active: THEME["control_hover"],
        imgui.Col_.button: THEME["control"],
        imgui.Col_.button_hovered: THEME["control_hover"],
        imgui.Col_.button_active: THEME["control_hover"],
        imgui.Col_.header: THEME["selection"],
        imgui.Col_.header_hovered: THEME["control_hover"],
        imgui.Col_.header_active: THEME["control_hover"],
        imgui.Col_.title_bg: THEME["control"],
        imgui.Col_.title_bg_active: THEME["control"],
        imgui.Col_.scrollbar_bg: transparent,
        imgui.Col_.scrollbar_grab: THEME["border"],
        imgui.Col_.scrollbar_grab_hovered: THEME["track"],
        imgui.Col_.scrollbar_grab_active: THEME["track"],
        imgui.Col_.modal_window_dim_bg: (0.0, 0.0, 0.0, 0.5),
    }
    for index, color in colors.items():
        style.set_color_(index, color)
