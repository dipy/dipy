"""FURY's public colormap functions."""

from dipy.utils.optpkg import optional_package

fury, has_fury, _ = optional_package("fury", min_version="2.2.0")
if has_fury:
    from fury.colormap import (
        boys2rgb,
        colors_to_uint8,
        create_colormap,
        distinguishable_colormap,
        get_cmap,
        get_xyz_coords,
        hex_to_rgb,
        hsv2rgb,
        lab2rgb,
        lab2xyz,
        line_colors,
        map_scalars_to_lut,
        normalize_colors,
        orient2rgb,
        rgb2hsv,
        rgb2lab,
        rgb2xyz,
        scalars_to_lut_indices,
        xyz2lab,
        xyz2rgb,
    )

    __all__ = [
        "boys2rgb",
        "colors_to_uint8",
        "create_colormap",
        "distinguishable_colormap",
        "get_cmap",
        "get_xyz_coords",
        "hex_to_rgb",
        "hsv2rgb",
        "lab2rgb",
        "lab2xyz",
        "line_colors",
        "map_scalars_to_lut",
        "normalize_colors",
        "orient2rgb",
        "rgb2hsv",
        "rgb2lab",
        "rgb2xyz",
        "scalars_to_lut_indices",
        "xyz2lab",
        "xyz2rgb",
    ]
