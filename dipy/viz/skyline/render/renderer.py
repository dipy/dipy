"""Shared FURY window factory and base class for Skyline visualizations."""

import os
from pathlib import Path
import sys

import numpy as np

from dipy.core.gradients import get_orientation_from_affine
from dipy.utils.logging import logger
from dipy.utils.optpkg import optional_package
from dipy.viz.skyline.UI.elements import (
    ROW_HEIGHT,
    disclosure,
    fit_text,
    icon_button,
    render_layer_row,
    slice_controls,
)
from dipy.viz.skyline.UI.theme import LOGO_SMALL

fury_trip_msg = (
    "Skyline requires Fury version 2.2.0 or higher."
    " Please upgrade Fury by `pip install -U fury` to use Skyline."
)
fury, has_fury_v2, _ = optional_package(
    "fury",
    min_version="2.2.0",
    trip_msg=fury_trip_msg,
)

if has_fury_v2:
    from PIL import Image
    from fury import window
    import glfw
else:
    window = fury
    Image = fury
    glfw = fury

imgui_bundle, has_imgui, _ = optional_package("imgui_bundle", min_version="1.93.0")
if has_imgui:
    imgui = imgui_bundle.imgui
    icons_fontawesome_6 = imgui_bundle.icons_fontawesome_6


def affine_voxel_sizes(affine):
    """Return voxel sizes from an affine matrix.

    Parameters
    ----------
    affine : ndarray
        Voxel-to-world affine.

    Returns
    -------
    ndarray
        Per-axis voxel sizes from the affine columns.
    """
    return np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)


def format_affine_info(affine):
    """Build the shared "voxel sizes + order + affine" block for info panels.

    Parameters
    ----------
    affine : array_like
        Voxel-to-world affine.

    Returns
    -------
    str
        "Voxel Sizes: <sizes>\\nVoxel Order: <code>\\nAffine:\\n<matrix>".
    """
    affine = np.asarray(affine)
    voxel_sizes = affine_voxel_sizes(affine)
    voxel_order = get_orientation_from_affine(affine)
    affine_str = np.array2string(np.round(affine, 2), separator=" ", prefix="")
    return (
        f"Voxel Sizes: {np.round(voxel_sizes, 1)}\n"
        f"Voxel Order: {voxel_order}\n"
        f"Affine:\n{affine_str}"
    )


def slice_slider_bounds(shape, *, affine=None):
    """Return affine-aware integer bounds for slice sliders.

    Parameters
    ----------
    shape : tuple(int, int, int)
        Original spatial data shape.
    affine : ndarray, optional
        Voxel-to-world affine used to position slices in world coordinates.

    Returns
    -------
    tuple(tuple(int, int), tuple(int, int), tuple(int, int))
        Per-axis inclusive slider bounds.
    """
    spatial_shape = np.asarray(shape[:3], dtype=float)
    if affine is None:
        max_bounds = spatial_shape
    else:
        voxel_sizes = affine_voxel_sizes(affine)
        max_bounds = np.where(
            voxel_sizes >= 1.0, spatial_shape * voxel_sizes, spatial_shape
        )

    max_bounds = np.maximum(np.ceil(max_bounds - 1e-12).astype(int), 0)
    return tuple((0, int(max_bound)) for max_bound in max_bounds)


def slice_state_from_slider_values(slider_values, *, affine=None):
    """Convert slice slider values to slicing state coordinates.

    Parameters
    ----------
    slider_values : array-like
        Per-axis values displayed by the slice sliders.
    affine : ndarray, optional
        Voxel-to-world affine used by the visualization.

    Returns
    -------
    ndarray
        Slicing state in world coordinates when affine is provided, otherwise
        voxel coordinates.
    """
    slider_values = np.asarray(slider_values[:3], dtype=float)
    if affine is None:
        return slider_values

    voxel_sizes = affine_voxel_sizes(affine)
    scaled_axes = voxel_sizes >= 1.0
    voxel_values = slider_values.copy()
    np.divide(
        slider_values,
        voxel_sizes,
        out=voxel_values,
        where=scaled_axes,
    )
    return (np.asarray(affine) @ np.r_[voxel_values, 1.0])[:3]


def slice_slider_values_from_state(state, *, affine=None):
    """Convert slicing state coordinates to slice slider values.

    Parameters
    ----------
    state : array-like
        Current slicing state in world coordinates when affine is provided,
        otherwise voxel coordinates.
    affine : ndarray, optional
        Voxel-to-world affine used by the visualization.

    Returns
    -------
    ndarray
        Per-axis values to display in slice sliders.
    """
    state = np.asarray(state[:3], dtype=float)
    if affine is None:
        return state

    voxel_values = voxel_values_from_slice_state(state, affine=affine)
    voxel_sizes = affine_voxel_sizes(affine)
    return np.where(voxel_sizes >= 1.0, voxel_values * voxel_sizes, voxel_values)


def voxel_values_from_slice_state(state, *, affine=None):
    """Convert slicing state coordinates to voxel coordinates.

    Parameters
    ----------
    state : array-like
        Current slicing state in world coordinates when affine is provided,
        otherwise voxel coordinates.
    affine : ndarray, optional
        Voxel-to-world affine used by the visualization.

    Returns
    -------
    ndarray
        Per-axis voxel coordinates.
    """
    state = np.asarray(state[:3], dtype=float)
    if affine is None:
        return state

    return (np.linalg.inv(np.asarray(affine)) @ np.r_[state, 1.0])[:3]


class Visualization:
    """Base class for a single visualization layer in the Skyline sidebar.

    Parameters
    ----------
    path : str or Path
        Path to the resource on disk.
    render_callback : callable, optional
        Callback used to request a render/update.
    """

    # Layer types whose less used settings are shown. Shared by all layers, so
    # that the choice holds while selecting others.
    _more_open = set()

    def __init__(self, path, render_callback):
        """Initialize the visualization layer.

        Parameters
        ----------
        path : str or Path
            Path to the resource on disk.
        render_callback : callable, optional
            Callback used to request a render/update.
        """
        self._render_callback = render_callback
        self._scene_op_callback = None
        self.path = path if path is not None else "Unnamed Visualization"
        if self.__class__.__name__ == "ROI3D":
            self.name = f"ROI ({Path(self.path).name})"
        elif self.__class__.__name__ == "SHGlyph3D":
            self.name = f"ODFs ({Path(self.path).name})"
        else:
            self.name = Path(self.path).name
        self.active = False
        self._visible = True
        self._info = self._populate_info()

    def render(self):
        """Request a window redraw through :attr:`_render_callback` when set."""
        if self._render_callback is not None:
            self._render_callback()

    def apply_scene_op(self, func, *args, **kwargs):
        """Run ``func`` immediately or defer it via :attr:`_scene_op_callback`.

        Parameters
        ----------
        func : callable
            Scene-mutating callable to run, either directly or through the
            deferral callback.
        *args
            Positional arguments forwarded to ``func``.
        **kwargs
            Keyword arguments forwarded to ``func``.
        """
        if self._scene_op_callback is not None:
            self._scene_op_callback(func, *args, **kwargs)
            return
        func(*args, **kwargs)

    def _set_actor_visible(self, visible):
        """Show or hide the actor by setting its ``visible`` attribute.

        Parameters
        ----------
        visible : bool
            Whether the actor should be visible.
        """
        self.actor.visible = visible

    @property
    def actor(self):
        """The FURY actor rendered for this visualization.

        Returns
        -------
        object
            The visualization's underlying FURY actor object.

        Raises
        ------
        NotImplementedError
            If the method is not implemented in the subclass.
        """
        raise NotImplementedError("Subclasses must implement the actor property.")

    @property
    def viz_type(self):
        """The visualization type identifier derived from the subclass name.

        Returns
        -------
        str or None
            One of ``"image"``, ``"surface"``, ``"peak"``, ``"roi"``,
            ``"tractography"``, or ``"sh_glyph"`` depending on the concrete
            subclass, or None if the subclass name is not recognized.
        """
        name = self.__class__.__name__
        if name == "Image3D":
            return "image"
        elif name == "Surface":
            return "surface"
        elif name == "Peak3D":
            return "peak"
        elif name == "ROI3D":
            return "roi"
        elif name in ("Streamline3D", "ClusterStreamline3D"):
            return "tractography"
        elif name == "SHGlyph3D":
            return "sh_glyph"
        return None

    @property
    def swatch(self):
        """Colors this layer has in the scene, for its key in the layer list.

        Returns
        -------
        sequence of tuple of float or None
            RGB colors in ``[0, 1]``, or None when the layer has no color key.
        """
        return None

    def render_row(self, is_selected, *, group_visible=True, indent=False):
        """Draw this layer in the layer list.

        Parameters
        ----------
        is_selected : bool
            Whether the settings of this layer are shown.
        group_visible : bool, optional
            Whether the parent group is visible. When False, the actor is
            hidden regardless of the individual visibility toggle.
        indent : bool, optional
            Whether the row is below a group heading.

        Returns
        -------
        is_selected : bool
            True if the layer was selected already or was clicked this frame.
        should_enable_group : bool
            True if a hidden group must be re-enabled because visibility was toggled.
        """
        viz_type = self.viz_type
        if viz_type is None:
            logger.warning(
                f"Visualization type '{self.__class__.__name__}' is not recognized. "
                "UI rendering may not be fully functional for this visualization."
            )
        new_visible, is_clicked = render_layer_row(
            self.name,
            kind=viz_type,
            is_selected=is_selected,
            is_visible=self._visible and group_visible,
            swatch=self.swatch,
            indent=indent,
        )

        should_enable_group = False
        if group_visible:
            self._visible = new_visible
        elif new_visible:
            # Group is hidden but user clicked visibility ON
            # Enable the group and show this item
            self._visible = True
            should_enable_group = True
        # If group hidden and user kept it off (new_visible=False), do nothing

        self.apply_scene_op(self._set_actor_visible, self._visible and group_visible)
        self.active = is_clicked
        return is_selected or is_clicked, should_enable_group

    def render_settings(self):
        """Draw the name and controls of this layer.

        Less used controls stay under *More* until it is opened.

        Returns
        -------
        bool
            True if the user asked to remove the layer.
        """
        start = imgui.get_cursor_screen_pos()
        width = imgui.get_content_region_avail().x
        buttons_x = start.x + width - 2 * ROW_HEIGHT
        name = fit_text(self.name, buttons_x - start.x - 8.0)
        text_y = start.y + (ROW_HEIGHT - imgui.get_text_line_height()) * 0.5
        imgui.set_cursor_screen_pos((start.x, text_y))
        imgui.text(name)
        if name != self.name and imgui.is_item_hovered():
            imgui.set_tooltip(self.name)
        imgui.set_cursor_screen_pos((buttons_x, start.y))
        icon_button("info", icons_fontawesome_6.ICON_FA_CIRCLE_INFO, self._info.strip())
        imgui.same_line(0, 0)
        is_removed = icon_button(
            "remove",
            icons_fontawesome_6.ICON_FA_TRASH_CAN,
            "Remove this layer from the view. The file is not deleted.",
        )
        imgui.dummy((0, 2))
        self.render_widgets()
        if self._has_more_widgets:
            is_open = self.viz_type in self._more_open
            if disclosure("More", is_open) != is_open:
                self._more_open.symmetric_difference_update({self.viz_type})
            if self.viz_type in self._more_open:
                self.render_more_widgets()
        return is_removed

    @property
    def _has_more_widgets(self):
        """Whether this type of layer has less used settings."""
        return type(self).render_more_widgets is not Visualization.render_more_widgets

    def render_more_widgets(self):
        """Render the less used control widgets, shown under *More*."""

    def _render_slice_widgets(self, shape, apply_position):
        """Draw the slice controls of a layer that is not synchronized.

        Parameters
        ----------
        shape : tuple of int
            Spatial shape of the volume.
        apply_position : callable
            Scene operation that moves the actor to :attr:`state`.
        """
        values = np.array(
            slice_slider_values_from_state(self.state, affine=self.affine)
        )
        position, visibility, _ = slice_controls(
            values,
            slice_slider_bounds(shape, affine=self.affine),
            self._slice_visibility,
        )
        if position is not None:
            axis, value = position
            values[axis] = value
            self.state = slice_state_from_slider_values(values, affine=self.affine)
            self.apply_scene_op(apply_position)
        if visibility != self._slice_visibility:
            self.set_slice_visibility(visibility)

    def render_widgets(self):
        """Render control widgets for visualization.

        Raises
        ------
        NotImplementedError
            If the method is not implemented in the subclass.
        """
        raise NotImplementedError(
            "Subclasses must implement the render_widgets method."
        )

    def _populate_info(self):
        """Build the info string shown in the sidebar for this visualization.

        Returns
        -------
        str
            The visualization's display name; subclasses override this to
            include additional details such as affine and voxel information.
        """
        return self.name


def _keep_drawing(show_m):
    """Draw continuously and skip re-entrant draws (stopgap until FURY re-arms draws).

    "continuous" survives frames cancelled by wgpu (``DrawCancelled``, e.g. macOS
    occlusion); the guard stops a native file dialog's nested event loop from
    starting a second ImGui frame inside the first.

    Parameters
    ----------
    show_m : ShowManager
        Manager modified in place.
    """
    show_m.window.set_update_mode("continuous")
    draw_function = show_m._draw_function
    drawing = False

    def draw_once():
        nonlocal drawing
        if drawing:
            return
        drawing = True
        try:
            draw_function()
        finally:
            drawing = False

    show_m._draw_function = draw_once


def create_window(
    *,
    visualizer_type="standalone",
    size=(1200, 1000),
    screen_config=None,
    title="DIPY SKYLINE",
):
    """Create a FURY ShowManager based on the visualizer type.

    Used to host the main scene, optional ImGui overlay, and multi-viewport
    layouts in Skyline.

    Parameters
    ----------
    visualizer_type : {"standalone", "gui", "jupyter", "stealth"}, optional
        Type of visualizer to create:

        - "standalone": a standalone window with full interactivity.
        - "gui": a Qt-based GUI window.
        - "jupyter": an inline Jupyter notebook visualizer.
        - "stealth": an offscreen visualizer without GUI.
    size : tuple of int, optional
        Window size in pixels as ``(width, height)``.
    screen_config : list, optional
        Defines the screen layout. Can be a list of integers (vertical/horizontal
        sections) or a list of explicit bounding box tuples (x, y, w, h).
    title : str, optional
        Window title; in stealth mode may be combined with ``out_dir`` upstream.

    Returns
    -------
    ShowManager
        An instance of FURY's ShowManager configured according to the
        specified visualizer type.

    Notes
    -----
    If ``visualizer_type`` is not one of the recognized values, the error is
    logged and the process exits via ``sys.exit(1)`` instead of raising a
    Python exception.

    Successful window creation sets ``FURY_OFFSCREEN`` to ``1`` for stealth
    or removes the key otherwise. Direct callers must restore their own
    previous environment value or absence.

    Non-stealth windows use the "continuous" update mode so a frame cancelled by the GPU
    surface (for example while occluded on macOS) cannot stop redraws.
    """
    if visualizer_type == "standalone":
        window_type = "default"
    elif visualizer_type == "gui":
        window_type = "qt"
    elif visualizer_type == "jupyter":
        window_type = "jupyter"
    elif visualizer_type == "stealth":
        window_type = "offscreen"
    else:
        logger.error(
            f"Visualizer type '{visualizer_type}' is not recognized. "
            "Please provide one of the following: "
            "'standalone', 'gui', 'jupyter', 'stealth'."
        )
        sys.exit(1)

    if visualizer_type != "stealth":
        show_m = window.ShowManager(
            title=title,
            size=size,
            window_type=window_type,
            screen_config=screen_config,
            imgui=True,
            imgui_draw_function=lambda: None,
        )
        # This is until the next FURY release, which will rearm the draw automatically on cancelled frames.
        _keep_drawing(show_m)
        if window_type == "default":
            with Image.open(LOGO_SMALL) as img:
                img = img.convert("RGBA")
                glfw.set_window_icon(show_m.window._window, 1, [(img)])
                glfw.poll_events()
                img.close()
        logger.info(
            "Created visualizer currently assumes Neurological convention for axes."
        )

    else:
        show_m = window.ShowManager(
            title=title,
            size=size,
            window_type=window_type,
            screen_config=screen_config,
            imgui=False,
        )
    if visualizer_type == "stealth":
        os.environ["FURY_OFFSCREEN"] = "1"
    else:
        os.environ.pop("FURY_OFFSCREEN", None)
    return show_m


def set_drop_callback(show_m, callback):
    """Call a function with the paths of files dropped on a standalone window.

    Parameters
    ----------
    show_m : ShowManager
        Window created by ``create_window`` with ``visualizer_type="standalone"``.
    callback : callable
        Called as ``callback(paths)`` with the list of dropped paths, from the
        render loop. Replaces a previous callback.
    """
    glfw.set_drop_callback(
        show_m.window._window, lambda _window, paths: callback(paths)
    )


def focus_window(show_m):
    """Bring a standalone Skyline window to the front.

    Parameters
    ----------
    show_m : ShowManager
        Window created by ``create_window`` with ``visualizer_type="standalone"``.

    Notes
    -----
    A minimized window is restored first. The operating system may refuse to
    give the focus to a window of a process that is not in the foreground.
    """
    handle = show_m.window._window
    if glfw.get_window_attrib(handle, glfw.ICONIFIED):
        glfw.restore_window(handle)
    glfw.focus_window(handle)


def is_window_focused(show_m):
    """Tell whether a standalone Skyline window has the keyboard focus.

    Parameters
    ----------
    show_m : ShowManager
        Window created by ``create_window`` with ``visualizer_type="standalone"``.

    Returns
    -------
    bool
        True when the window is the one the user is typing in.
    """
    return bool(glfw.get_window_attrib(show_m.window._window, glfw.FOCUSED))
