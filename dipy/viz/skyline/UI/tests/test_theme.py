import hashlib

import pytest

from dipy.utils.optpkg import optional_package

_, has_fury, _ = optional_package("fury", min_version="2.2.0")
if not has_fury:
    pytest.skip("Requires fury>=2.2.0", allow_module_level=True)
else:
    from PIL import Image

    from dipy.utils.assets import ASSET_SHA256
    from dipy.viz.skyline.UI import theme


@pytest.mark.parametrize(
    "hex_color,expected",
    [
        ("#000000", (0.0, 0.0, 0.0, 1.0)),
        ("#FFFFFF", (1.0, 1.0, 1.0, 1.0)),
        ("#FF0000", (1.0, 0.0, 0.0, 1.0)),
        ("#00FF00", (0.0, 1.0, 0.0, 1.0)),
        ("#0000FF", (0.0, 0.0, 1.0, 1.0)),
    ],
)
def test_hex_to_rgba_primary_colors(hex_color, expected):
    assert theme.hex_to_rgba(hex_color) == expected


def test_hex_to_rgba_accepts_hex_without_the_leading_hash():
    assert theme.hex_to_rgba("EE942E") == theme.hex_to_rgba("#EE942E")


def test_hex_to_rgba_scales_each_channel_by_255():
    assert theme.hex_to_rgba("#804020") == pytest.approx(
        (128 / 255.0, 64 / 255.0, 32 / 255.0, 1.0)
    )


def test_hex_to_rgba_carries_the_alpha_through():
    assert theme.hex_to_rgba("#838383", alpha=0.12)[3] == 0.12


def test_theme_entries_are_rgba_tuples_in_unit_range():
    for name, color in theme.THEME.items():
        assert len(color) == 4, name
        assert all(0.0 <= channel <= 1.0 for channel in color), name


def _contrast(color_a, color_b):
    """WCAG contrast ratio of two sRGB colors."""

    def luminance(color):
        linear = [
            c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
            for c in color[:3]
        ]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    dark, light = sorted((luminance(color_a), luminance(color_b)))
    return (light + 0.05) / (dark + 0.05)


@pytest.mark.parametrize(
    "text, background",
    [
        ("text", "surface"),
        ("text", "control_hover"),
        ("text_muted", "surface"),
        ("text_muted", "control"),
        ("on_accent", "accent"),
        ("accent", "control"),
    ],
)
def test_text_is_readable_on_its_background(text, background):
    assert _contrast(theme.THEME[text], theme.THEME[background]) >= 4.5


def test_axis_letters_are_readable_on_the_panel():
    for color in theme.AXIS_COLORS:
        assert _contrast(color, theme.THEME["surface"]) >= 4.5


def test_asset_directories_exist():
    assert theme.SKYLINE_HOME.is_dir()
    assert theme.ASSETS.is_dir()
    assert theme.FONTS.is_dir()
    assert theme.IMAGES.is_dir()
    assert theme.ASSETS.parent == theme.SKYLINE_HOME
    assert theme.FONTS.parent == theme.ASSETS
    assert theme.IMAGES.parent == theme.ASSETS


def test_fonts_are_downloaded_and_non_empty():
    assert theme.FONT.is_file()
    assert theme.FONT_AWESOME.is_file()
    assert theme.FONT.stat().st_size > 0
    assert theme.FONT_AWESOME.stat().st_size > 0


def test_logo_is_kept_as_downloaded_and_small_logo_is_resized():
    assert theme.LOGO.is_file()
    assert theme.LOGO_SMALL.is_file()
    digest = hashlib.sha256(theme.LOGO.read_bytes()).hexdigest()
    assert digest == ASSET_SHA256["dipy-skyline/images/dipy-logo.png"]
    with Image.open(theme.LOGO_SMALL) as logo_small:
        assert logo_small.size == (64, 64)
