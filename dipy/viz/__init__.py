"""Visualization tools.

Functions and classes for visualizing diffusion MRI data,
streamlines, and tensors (powered by FURY and Matplotlib).
"""

# Init file for visualization package
# Allow import, but disable doctests if we don't have fury
from dipy.viz.lib import fury, has_fury

if has_fury:
    from fury import ui, window

    from dipy.viz import actor, colormap
    from dipy.viz.horizon.app import horizon
    from dipy.viz.skyline.app import skyline, skyline_from_files
