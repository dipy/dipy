"""NIfTI-backed volume slicers with linked UI controls for Skyline."""

import nibabel as nib
import numpy as np

from dipy.core.geometry import polygon_mask
from dipy.io.utils import has_rgb_dtype, is_rgb_compatible_data, unpack_rgb_array
from dipy.utils.logging import logger
from dipy.utils.optpkg import optional_package
from dipy.viz.skyline.UI.elements import (
    dropdown,
    render_group,
    segmented_switch,
    thin_slider,
    toggle_button,
    two_disk_slider,
)
from dipy.viz.skyline.UI.theme import THEME
from dipy.viz.skyline.render.renderer import (
    Visualization,
    format_affine_info,
    slice_slider_bounds,
    slice_slider_values_from_state,
    slice_state_from_slider_values,
    voxel_values_from_slice_state,
)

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
    from fury.actor import (
        set_group_opacity,
        set_group_visibility,
        show_slices,
        volume_slicer,
    )
    from fury.colormap import distinguishable_colormap, rgb2lab
    from fury.lib import gfx

imgui_bundle, has_imgui, _ = optional_package("imgui_bundle", min_version="1.93.0")
if has_imgui:
    imgui = imgui_bundle.imgui


def create_image_visualization(
    input,
    idx,
    *,
    interpolation="linear",
    render_callback=None,
    opacity=100,
    rgb=None,
    value_percentiles=(2, 98),
    colormap="Gray",
    sync_callabck=None,
    pick_callback=None,
):
    """Create an Image3D visualization from already-loaded image data.

    Parameters
    ----------
    input : tuple
        Tuple of ``(data, affine, filename)`` or ``(data, affine)`` where
        ``data`` is a nibabel image or ndarray. The filename is a display label.
    idx : int
        Index of the image for naming purposes when filename is not provided.
    interpolation : str, optional
        Interpolation method for volume rendering. Options are "linear" or "nearest".
    render_callback : callable, optional
        Callback function to be called after rendering.
    opacity : int, optional
        Opacity of the volume rendering.
    rgb : bool or None, optional
        ``None``: auto-detect from structured NIfTI ``DT_RGB24``
        dtype; show toggle for other 4D volumes with 3 or 4 channels.
        ``True``: force RGB mode.  ``False``: never treat as RGB.
    value_percentiles : tuple, optional
        Percentiles for intensity value range. For example, (2, 98) will set the
        intensity range to be between the 2nd and 98th percentiles of the image
        intensities.
    colormap : str, optional
        The colormap to use for rendering. Options include "Gray", "Inferno", "Magma",
        "Plasma", and "Viridis". This parameter is ignored if rgb=True.
    sync_callabck : callable, optional
        Callback function to synchronize slice positions across visualizations.
    pick_callback : callable, optional
        Called as ``pick_callback(image, world_point)`` after a voxel is picked.

    Returns
    -------
    Image3D
        The created Image3D object.

    Raises
    ------
    ValueError
        If the input is not a tuple of length 2 or 3.
    """
    if not isinstance(input, tuple) or len(input) not in (2, 3):
        raise ValueError(
            "Input must be a tuple containing (data, affine, filename) or "
            "(data, affine) for image visualization."
        )

    if len(input) == 2:
        data, affine = input
        filename = f"Image_{idx}"
    else:
        data, affine, filename = input

    return Image3D(
        filename,
        data,
        affine=affine,
        interpolation=interpolation,
        render_callback=render_callback,
        opacity=opacity,
        rgb=rgb,
        value_percentiles=value_percentiles,
        colormap=colormap,
        sync_callabck=sync_callabck,
        pick_callback=pick_callback,
    )


def _lift(polygon, axis, position):
    """Place a 2D polygon in voxel space on the plane ``axis == position``.

    The polygon coordinates run along the two other axes in cyclic order, so
    that their cross product points along ``+axis``.
    """
    points = np.empty((len(polygon), 3))
    points[:, [(axis + 1) % 3, (axis + 2) % 3]] = polygon
    points[:, axis] = position
    return points


def _lift(polygon, axis, position):
    """Place a 2D polygon in voxel space on the plane ``axis == position``.

    The polygon coordinates run along the two other axes in cyclic order, so
    that their cross product points along ``+axis``.
    """
    points = np.empty((len(polygon), 3))
    points[:, [(axis + 1) % 3, (axis + 2) % 3]] = polygon
    points[:, axis] = position
    return points


def contrasting_color(candidates, background, *, min_contrast=60):
    """Pick the first color that stands out against background colors.

    Parameters
    ----------
    candidates : iterable of array-like
        RGB(A) colors in ``[0, 1]``, by preference; consumed up to the pick.
    background : ndarray, shape (N, 3)
        RGB colors in ``[0, 1]`` to stand out from.
    min_contrast : float, optional
        CIE-Lab distance to every background color from which a color stands out.

    Returns
    -------
    array-like
        The first candidate that stands out, else the farthest one.
    """
    background = rgb2lab(background)
    best, best_distance = None, -1.0
    for color in candidates:
        lab = rgb2lab(np.asarray(color, dtype=float)[None, :3])
        distance = np.linalg.norm(background - lab, axis=1).min()
        if distance >= min_contrast:
            return color
        if distance > best_distance:
            best, best_distance = color, distance
    return best


class Image3D(Visualization):
    """A NIfTI-backed volume slicer with linked opacity and colormap controls.

    Renders orthogonal image slices with ``fury.actor.volume_slicer`` and
    exposes opacity, slice position, intensity range, colormap, and (for
    non-RGB 4D data) directional-volume controls through ``render_widgets``.

    Parameters
    ----------
    name : str
        Display name used in the Skyline UI.
    volume : nibabel.spatialimages.SpatialImage or ndarray
        Input image or array with shape ``(X, Y, Z)`` or ``(X, Y, Z, N)``.
    affine : ndarray, optional
        Rendering affine; uses the image affine when omitted for image inputs.
    interpolation : str, optional
        Slice interpolation mode (``"linear"`` or ``"nearest"``).
    render_callback : callable, optional
        Callback used to request a render/update.
    opacity : int, optional
        Slice opacity in percent, expected in ``[0, 100]``.
    rgb : bool or None, optional
        ``None``: auto-detect from structured NIfTI ``DT_RGB24``
        dtype; show toggle for other 4D volumes with 3 or 4 channels.
        ``True``: force RGB mode.  ``False``: never treat as RGB.
        Colormap and directional-volume controls are ignored when RGB.
    value_percentiles : tuple(float, float), optional
        Low/high percentiles used to compute scalar intensity limits.
    colormap : str, optional
        Colormap used for scalar volumes; ignored when ``rgb`` is True.
    sync_callabck : callable, optional
        Callback used to synchronize state across views.
    pick_callback : callable, optional
        Called as ``pick_callback(image, world_point)`` after a voxel is picked
        while synchronization is on.
    """

    def __init__(
        self,
        name,
        volume,
        *,
        affine=None,
        interpolation="linear",
        render_callback=None,
        opacity=100,
        rgb=None,
        value_percentiles=(2, 98),
        colormap="Gray",
        sync_callabck=None,
        pick_callback=None,
    ):
        """Initialize the volume slicer visualization.

        Parameters
        ----------
        name : str
            Display name used in the Skyline UI.
        volume : nibabel.spatialimages.SpatialImage or ndarray
            Input image or array with shape ``(X, Y, Z)`` or ``(X, Y, Z, N)``.
        affine : ndarray, optional
            Rendering affine; uses the image affine when omitted for image inputs.
        interpolation : str, optional
            Slice interpolation mode (``"linear"`` or ``"nearest"``).
        render_callback : callable, optional
            Callback used to request a render/update.
        opacity : int, optional
            Slice opacity in percent, expected in ``[0, 100]``.
        rgb : bool or None, optional
            ``None``: auto-detect from structured NIfTI ``DT_RGB24``
            dtype; show toggle for other 4D volumes with 3 or 4 channels.
            ``True``: force RGB mode.  ``False``: never treat as RGB.
        value_percentiles : tuple(float, float), optional
            Low/high percentiles used to compute scalar intensity limits.
        colormap : str, optional
            Colormap used for scalar volumes; ignored when ``rgb`` is True.
        sync_callabck : callable, optional
            Callback used to synchronize state across views.
        pick_callback : callable, optional
            Called as ``pick_callback(image, world_point)`` after a voxel is
            picked while synchronization is on.
        """
        self._img = (
            volume if isinstance(volume, nib.spatialimages.SpatialImage) else None
        )
        if self._img is not None:
            self.dwi = np.asanyarray(self._img.dataobj)
            self.affine = self._img.affine if affine is None else affine
        else:
            self.dwi = volume
            self.affine = affine
        self._rgb_user = rgb
        if rgb is None:
            rgb = has_rgb_dtype(self.dwi)
        self.dwi = unpack_rgb_array(self.dwi)
        self._rgb_capable = is_rgb_compatible_data(self.dwi)

        if rgb and not self._rgb_capable:
            logger.error(
                "RGB mode requires a 4D volume whose last dimension "
                "is 3 (RGB) or 4 (RGBA). Falling back to rgb=False."
            )
            rgb = False
        self.rgb = rgb

        self._has_directions = self.dwi.ndim == 4 and not rgb

        self._volume_idx = 0
        self.interpolation = interpolation or "linear"
        self._value_percentiles = value_percentiles
        self._colormap_options = (
            "Gray",
            "Inferno",
            "Magma",
            "Plasma",
            "Viridis",
            "Cool",
            "Hot",
            "Bone",
            "Copper",
            "Pink",
            "Spring",
            "Summer",
            "Autumn",
            "Winter",
            "Jet",
            "Cividis",
            "Distinct",
            "Divergent",
        )
        self.colormap = colormap
        self._picked_voxel = None
        self._picked_intensity = None
        self._draw_callbacks = None
        self._stroke = None
        self._slice_visibility = [True, True, True]
        self._synchronize = True
        self._sync_callabck = sync_callabck
        self._pick_callback = pick_callback
        super().__init__(name, render_callback)

        self._create_slicer_actor()
        self.opacity = opacity

    def _pick_voxel(self, event):
        """Record the picked voxel from a pointer event and sync it.

        Parameters
        ----------
        event : Event
            Interaction event from the renderer callback.
        """
        voxel = tuple(int(i) for i in event.pick_info["index"])
        self._picked_voxel = voxel
        if self._synchronize and self._pick_callback is not None:
            world_point = (
                voxel
                if self.affine is None
                else nib.affines.apply_affine(self.affine, voxel)
            )
            self._pick_callback(self, world_point)

    def update_pick(self, world_point):
        """Pick the voxel at a world point picked in another view.

        Only applies when :attr:`_synchronize` is enabled. The pick is cleared
        when the point lies outside this volume.

        Parameters
        ----------
        world_point : array-like
            Picked point in world coordinates (voxel coordinates without an
            affine).
        """
        if not self._synchronize:
            return
        voxel = np.rint(
            voxel_values_from_slice_state(world_point, affine=self.affine)
        ).astype(int)
        inside = np.all((voxel >= 0) & (voxel < self.dwi.shape[:3]))
        self._picked_voxel = tuple(int(i) for i in voxel) if inside else None

    @property
    def picked_intensity(self):
        """Intensity at the picked voxel in the active direction.

        Returns
        -------
        ndarray or None
            Value of :attr:`active_volume` at the picked voxel, or None before
            any pick.
        """
        if self._picked_voxel is None:
            return None
        return self.active_volume[self._picked_voxel]

    def start_roi_drawing(self, on_preview, on_done):
        """Turn left-button strokes on a slice into ROIs.

        Parameters
        ----------
        on_preview : callable
            Called with the world segment ``(2, 3)`` from the last stroke point
            back to the first while the stroke is drawn, then with None once it
            ends.
        on_done : callable
            Called as ``on_done(image, mask, outline)`` when a stroke ends.
            ``mask`` is a uint8 volume marking the voxels of the slice inside
            the closed stroke, ``outline`` the world polygon ``(N, 3)``.
        """
        self._draw_callbacks = (on_preview, on_done)

    def stop_roi_drawing(self):
        """Stop turning strokes into ROIs."""
        self._draw_callbacks = None
        self._stroke = None

    def _draw_stroke(self, event):
        """Collect pointer events of a stroke and finish it on release.

        The pointer is not captured, so the events still bubble to the canvas,
        where fury's drawing mode draws the stroke itself.

        Parameters
        ----------
        event : PointerEvent
            Pointer event of one slice plane; the plane is the event target.
        """
        if self._draw_callbacks is None:
            return
        if event.type == "pointer_up":
            self.finish_roi_stroke()
            return
        if event.type == "pointer_down":
            if event.button != 1:
                return
            axis = self._slicer.children.index(event.target)
            self._stroke = (axis, event.pick_info["index"][axis], [])
        elif self._stroke is None:
            return
        axis, index, points = self._stroke
        on_preview = self._draw_callbacks[0]
        affine = np.eye(4) if self.affine is None else self.affine
        info = event.pick_info
        if info.get("world_object") is event.target and "index" in info:
            voxel = np.add(info["index"], info["voxel_coord"])
            points.append(voxel[[(axis + 1) % 3, (axis + 2) % 3]])
        if len(points) > 1:
            closing = _lift(np.asarray([points[-1], points[0]]), axis, index)
            on_preview(closing @ affine[:3, :3].T + affine[:3, 3])

    def finish_roi_stroke(self):
        """End the stroke in progress and report the ROI it closes, if any.

        Does nothing when no stroke is in progress, so it can be called on every
        pointer release, also when the pointer left the slice.
        """
        if self._stroke is None:
            return
        axis, index, points = self._stroke
        on_preview, on_done = self._draw_callbacks
        affine = np.eye(4) if self.affine is None else self.affine
        self._stroke = None
        on_preview(None)
        polygon = np.asarray(points)
        keep = np.any(polygon != np.roll(polygon, 1, axis=0), axis=1)
        polygon = polygon[keep]
        if len(polygon) < 3:
            return
        mask = np.zeros(self.dwi.shape[:3], dtype=np.uint8)
        plane = np.moveaxis(mask, [(axis + 1) % 3, (axis + 2) % 3, axis], [0, 1, 2])
        plane[..., index] = polygon_mask(polygon, plane.shape[:2])
        if not mask.any():
            return
        outline = _lift(polygon, axis, index) @ affine[:3, :3].T + affine[:3, 3]
        on_done(self, mask, outline)

    def start_roi_drawing(self, on_preview, on_done):
        """Turn left-button strokes on a slice into ROIs.

        Parameters
        ----------
        on_preview : callable
            Called with the world segment ``(2, 3)`` from the last stroke point
            back to the first while the stroke is drawn, then with None once it
            ends.
        on_done : callable
            Called as ``on_done(image, mask, outline)`` when a stroke ends.
            ``mask`` is a uint8 volume marking the voxels of the slice inside
            the closed stroke, ``outline`` the world polygon ``(N, 3)``.
        """
        self._draw_callbacks = (on_preview, on_done)

    def stop_roi_drawing(self):
        """Stop turning strokes into ROIs."""
        self._draw_callbacks = None
        self._stroke = None

    def _draw_stroke(self, event):
        """Collect pointer events of a stroke and finish it on release.

        The pointer is not captured, so the events still bubble to the canvas,
        where fury's drawing mode draws the stroke itself.

        Parameters
        ----------
        event : PointerEvent
            Pointer event of one slice plane; the plane is the event target.
        """
        if self._draw_callbacks is None:
            return
        if event.type == "pointer_up":
            self.finish_roi_stroke()
            return
        if event.type == "pointer_down":
            if event.button != 1:
                return
            axis = self._slicer.children.index(event.target)
            self._stroke = (axis, event.pick_info["index"][axis], [])
        elif self._stroke is None:
            return
        axis, index, points = self._stroke
        on_preview = self._draw_callbacks[0]
        affine = np.eye(4) if self.affine is None else self.affine
        info = event.pick_info
        if info.get("world_object") is event.target and "index" in info:
            voxel = np.add(info["index"], info["voxel_coord"])
            points.append(voxel[[(axis + 1) % 3, (axis + 2) % 3]])
        if len(points) > 1:
            closing = _lift(np.asarray([points[-1], points[0]]), axis, index)
            on_preview(closing @ affine[:3, :3].T + affine[:3, 3])

    def finish_roi_stroke(self):
        """End the stroke in progress and report the ROI it closes, if any.

        Does nothing when no stroke is in progress, so it can be called on every
        pointer release, also when the pointer left the slice.
        """
        if self._stroke is None:
            return
        axis, index, points = self._stroke
        on_preview, on_done = self._draw_callbacks
        affine = np.eye(4) if self.affine is None else self.affine
        self._stroke = None
        on_preview(None)
        polygon = np.asarray(points)
        keep = np.any(polygon != np.roll(polygon, 1, axis=0), axis=1)
        polygon = polygon[keep]
        if len(polygon) < 3:
            return
        mask = np.zeros(self.dwi.shape[:3], dtype=np.uint8)
        plane = np.moveaxis(mask, [(axis + 1) % 3, (axis + 2) % 3, axis], [0, 1, 2])
        plane[..., index] = polygon_mask(polygon, plane.shape[:2])
        if not mask.any():
            return
        outline = _lift(polygon, axis, index) @ affine[:3, :3].T + affine[:3, 3]
        on_done(self, mask, outline)

    def _create_slicer_actor(self):
        """Create the volume-slicer actor for the active volume.

        Builds a new ``volume_slicer`` for :attr:`active_volume`, applies the
        current colormap, recomputes the bounds and slice state, attaches the
        voxel-pick handler, shows the initial slices, and requests a render.
        """
        volume = self.active_volume
        previous_slicer = getattr(self, "_slicer", None)
        visible = previous_slicer.visible if previous_slicer is not None else True
        self._slicer = volume_slicer(
            volume,
            affine=self.affine,
            interpolation=self.interpolation,
            alpha_mode="bayer",
            depth_write=True,
        )
        self._slicer.visible = visible

        self._apply_colormap(self.colormap)
        self.bounds = self._slicer.get_bounding_box()
        if getattr(self, "state", None) is None:
            self.state = np.mean(self.bounds, axis=0)
        else:
            self.state = np.clip(self.state, self.bounds[0], self.bounds[1])
        self._slicer.add_event_handler(self._pick_voxel, "pointer_down")
        for plane in self._slicer.children:
            plane.add_event_handler(
                self._draw_stroke, "pointer_down", "pointer_move", "pointer_up"
            )
        self._apply_slice_position()
        self._apply_slice_visibility()
        self.render()

    def _is_divergent_colormap(self):
        """Return whether the active colormap is the divergent colormap.

        Returns
        -------
        bool
            True when the active colormap is divergent.
        """
        return self.colormap.lower() == "divergent"

    def _is_distinct_colormap(self):
        """Return whether the active colormap is the distinct colormap.

        Returns
        -------
        bool
            True when the active colormap is distinct.
        """
        return self.colormap.lower() == "distinct"

    def _value_range_from_percentile(self, volume):
        """Compute the scalar intensity range of ``volume`` from percentiles.

        Parameters
        ----------
        volume : ndarray
            Input image volume with shape ``(X, Y, Z)`` or ``(X, Y, Z, N)``.

        Returns
        -------
        vmin : float
            Intensity value at the lower percentile in :attr:`_value_percentiles`.
        vmax : float
            Intensity value at the upper percentile in :attr:`_value_percentiles`.
        """
        p_low, p_high = self._value_percentiles
        vmin, vmax = np.percentile(volume, (p_low, p_high))
        return vmin, vmax

    def _apply_colormap(self, colormap):
        """Apply ``colormap`` to the slicer actor and update the intensity range.

        Recomputes :attr:`value_range` from the active volume, then assigns
        the colormap to every slice actor's material. ``"Gray"`` uses the raw
        scalar clim; ``"Divergent"`` maps a signed range centered on zero and
        switches interpolation to nearest-neighbor; ``"Distinct"`` assigns a
        discrete per-label colormap and also switches interpolation to
        nearest-neighbor; any other name is looked up on ``fury.lib.gfx.cm``.

        Parameters
        ----------
        colormap : str
            Name of the colormap to apply.
        """
        self.colormap = colormap
        self.value_range = self._value_range_from_percentile(self.active_volume)
        if self.colormap.lower() == "gray":
            for actor in self._slicer.children:
                actor.material.map = None
                actor.material.clim = self.value_range
        elif self.colormap.lower() == "divergent":
            map_colors = np.array([[0, 0, 1], [1, 0, 0]], dtype=np.float32)
            map = gfx.cm.create_colormap(map_colors, n=2)
            max_abs = np.max(np.abs(self.active_volume))
            if max_abs == 0:
                max_abs = 1.0
            for actor in self._slicer.children:
                actor.material.map = map
                actor.material.clim = (-float(max_abs), float(max_abs))
                self.interpolation = "nearest"
                actor.material.interpolation = "nearest"
        elif self.colormap.lower() == "distinct":
            map_colors = np.asarray(
                distinguishable_colormap(nb_colors=256), dtype=np.float32
            )
            map = gfx.cm.create_colormap(map_colors, n=256)
            for actor in self._slicer.children:
                actor.material.map = map
                actor.material.interpolation = "nearest"
                self.interpolation = "nearest"
                actor.material.clim = self.value_range
        else:
            for actor in self._slicer.children:
                actor.material.map = getattr(gfx.cm, self.colormap.lower())
                actor.material.clim = self.value_range

    @property
    def actor(self):
        """The volume-slicer actor rendering the current slices.

        Returns
        -------
        VolumeSlicer
            The actor of the image visualization.
        """
        return self._slicer

    @property
    def active_volume(self):
        """The 3D volume currently used for slicing and display.

        Returns
        -------
        ndarray
            ``dwi[..., volume_idx]`` when the source data has a fourth
            (directional) axis and RGB mode is disabled, otherwise ``dwi``.
        """
        return self.dwi[..., self._volume_idx] if self._has_directions else self.dwi

    @property
    def display_colors(self):
        """Colors the slices are drawn with.

        Returns
        -------
        ndarray, shape (N, 3)
            The colormap's RGB colors in ``[0, 1]``, or for an RGB image a sample
            of its voxel colors.
        """
        if self.rgb:
            volume = self.active_volume
            shape = volume.shape[:3]
            sample = np.unravel_index(
                np.linspace(0, np.prod(shape) - 1, 4096).astype(int), shape
            )
            low, high = self.value_range
            return np.clip((volume[sample][:, :3] - low) / max(high - low, 1e-6), 0, 1)
        colormap = self._slicer.children[0].material.map
        if colormap is None:
            return np.repeat(np.linspace(0, 1, 256)[:, None], 3, axis=1)
        return colormap.texture.data[:, :3]

    def _populate_info(self):
        """Build the informational text describing the loaded volume.

        Returns
        -------
        str
            Multi-line text with volume dimensions, direction count (if
            any), data type, and affine information (if available).
        """
        np.set_printoptions(suppress=True, precision=2)
        shape = self._img.shape if self._img is not None else self.dwi.shape
        dtype = self._img.get_data_dtype() if self._img is not None else self.dwi.dtype
        info = f"Dimensions: {shape[:3]}"
        if self._has_directions:
            info += f"\nDirections: {self.dwi.shape[3]}"
        info += f"\nData Type: {dtype}"
        if self.affine is not None:
            info += "\n" + format_affine_info(self.affine)

        np.set_printoptions()
        return info

    def update_state(self, new_state):
        """Synchronize slice positions and volume index from another view.

        Only applies when :attr:`_synchronize` is enabled. Updates the
        displayed slices to ``new_state[:3]``; if a fourth value is present
        and the volume has that many directions, also switches the active
        directional volume, rebuilding the slicer actor.

        Parameters
        ----------
        new_state : array-like
            New synchronized state as ``(x, y, z)`` or
            ``(x, y, z, volume_idx)``.
        """
        if self._synchronize:
            self.state = new_state[:3]
            self.apply_scene_op(self._apply_slice_position)
            if (
                len(new_state) == 4
                and self._has_directions
                and self.dwi.shape[-1] > new_state[3]
            ):
                new_volume_idx = int(new_state[3])
                if new_volume_idx != self._volume_idx:
                    self._volume_idx = new_volume_idx
                    self.apply_scene_op(self._create_slicer_actor)

    def _set_opacity(self, opacity):
        """Set the slice opacity and toggle depth-write and blend mode.

        Below 100% opacity, depth writes are disabled and the alpha mode
        switches to ``"blend"``; at 100% opacity, depth writes are
        re-enabled and the mode switches back to ``"bayer"``.

        Parameters
        ----------
        opacity : int
            Slice opacity in percent, expected in ``[0, 100]``.
        """
        set_group_opacity(self._slicer, opacity / 100.0)
        if opacity < 100:
            for actor in self._slicer.children:
                actor.material.depth_write = False
                actor.material.alpha_mode = "blend"
        else:
            for actor in self._slicer.children:
                actor.material.depth_write = True
                actor.material.alpha_mode = "bayer"

    def set_slice_visibility(self, visibility):
        """Set X/Y/Z slice visibility independently of slice synchronization.

        Parameters
        ----------
        visibility : sequence of bool
            Three per-axis visibility flags.
        """
        self._slice_visibility = list(visibility)
        self.apply_scene_op(self._apply_slice_visibility)

    def _apply_slice_visibility(self):
        """Apply the current per-axis visibility to the slicer actor."""
        if self._slicer is None:
            return
        set_group_visibility(self._slicer, tuple(self._slice_visibility))

    def _apply_slice_position(self):
        """Apply the current slice positions to the slicer actor."""
        show_slices(self._slicer, self.state)

    def _set_clim(self, value_range):
        """Set the scalar display range on every slice actor's material.

        No-op if the slicer actor has not been created yet.

        Parameters
        ----------
        value_range : tuple(float, float)
            Scalar range used for display intensity limits.
        """
        if self._slicer is None:
            return
        for actor in self._slicer.children:
            actor.material.clim = value_range

    def _set_interpolation(self, interpolation):
        """Set the slice interpolation mode on every slice actor's material.

        No-op if the slicer actor has not been created yet.

        Parameters
        ----------
        interpolation : str
            Slice interpolation mode (``"linear"`` or ``"nearest"``).
        """

        if self._slicer is None:
            return
        for actor in self._slicer.children:
            actor.material.interpolation = interpolation
        self.interpolation = interpolation

    def render_widgets(self):
        """Draw the ImGui controls for opacity, slices, colormap, and voxel info.

        Renders toggles for slice synchronization and RGB mode, an opacity
        slider, per-axis slice position sliders (hidden while synchronized, as
        the global slice controls drive them), an intensity percentile
        slider, a directional-volume slider (for non-RGB 4D data), a
        colormap dropdown, picked voxel/intensity text, and an interpolation
        switch. Committed changes queue scene updates via
        :meth:`apply_scene_op` and, when synchronization is enabled, forward
        the new state through ``sync_callabck``.
        """
        changed, new = toggle_button(self._synchronize, label="Synchronize Slices")
        if changed:
            self._synchronize = new

        if self._rgb_capable and self._rgb_user is not False:
            imgui.same_line()
            changed, new = toggle_button(self.rgb, label="RGB")
            if changed:
                self.rgb = new
                self._has_directions = not new
                self.apply_scene_op(self._create_slicer_actor)

        changed, new = thin_slider(
            "Opacity",
            self.opacity,
            0,
            100,
            value_type="int",
            text_format=".0f",
            value_unit="%",
            step=1,
        )
        if changed:
            self.opacity = new
            self.apply_scene_op(self._set_opacity, self.opacity)

        imgui.spacing()

        if not self._synchronize:
            axis_labels = ("X", "Y", "Z")
            slider_bounds = slice_slider_bounds(self.dwi.shape[:3], affine=self.affine)
            slider_state = slice_slider_values_from_state(
                self.state, affine=self.affine
            )
            slicers = []
            for axis, label in enumerate(axis_labels):
                min_bound, max_bound = slider_bounds[axis]
                slicers.append(
                    (
                        thin_slider,
                        (label, slider_state[axis], min_bound, max_bound),
                        {
                            "value_type": "float",
                            "text_format": ".0f",
                            "step": 1,
                            "show_toggle": True,
                            "toggle": self._slice_visibility[axis],
                        },
                    )
                )
            render_data = render_group("Slice", slicers)
            visibility = self._slice_visibility.copy()
            for idx, (changed, new, toggle) in enumerate(render_data):
                if changed:
                    slider_state[idx] = round(new)
                    self.state = slice_state_from_slider_values(
                        slider_state, affine=self.affine
                    )
                    self.apply_scene_op(self._apply_slice_position)
                visibility[idx] = toggle
            if visibility != self._slice_visibility:
                self.set_slice_visibility(visibility)

            imgui.spacing()
        volume_for_range = (
            self.dwi[..., self._volume_idx] if self._has_directions else self.dwi
        )
        if not self._is_divergent_colormap():
            intensity_changed, new_percentiles = two_disk_slider(
                "Intensities",
                self._value_percentiles,
                0,
                100,
                text_format=".1f",
                step=1,
                min_gap=0.1,
                display_values=self.value_range,
            )
            if intensity_changed:
                self._value_percentiles = new_percentiles
                self.value_range = self._value_range_from_percentile(volume_for_range)
                self.apply_scene_op(self._set_clim, self.value_range)

        if self._has_directions and not self.rgb:
            imgui.spacing()
            volume_changed, new_idx = thin_slider(
                "Directions",
                self._volume_idx,
                0,
                self.dwi.shape[3] - 1,
                value_type="int",
                text_format=".0f",
                step=1,
            )
            if volume_changed:
                self._volume_idx = int(new_idx)
                if self._synchronize and self._sync_callabck is not None:
                    self._sync_callabck(
                        self, np.asarray([*self.state, self._volume_idx])
                    )
                self.apply_scene_op(self._create_slicer_actor)

        imgui.spacing()
        colormap_changed, new_cmap = dropdown(
            "Colormap", self._colormap_options, self.colormap, height=26
        )
        if colormap_changed:
            self.apply_scene_op(self._apply_colormap, new_cmap)

        imgui.spacing()

        voxel = str(self._picked_voxel) if self._picked_voxel is not None else ""
        picked_intensity = self.picked_intensity
        intensity = (
            np.array2string(picked_intensity, precision=2, separator=", ")
            if picked_intensity is not None
            else ""
        )
        value_color = THEME["primary"]
        label_color = THEME["text"]
        intesity_pos_x = imgui.get_content_region_avail().x * 0.5
        imgui.push_id("voxel_info")
        imgui.text_colored(label_color, "Voxel ")
        imgui.same_line()
        imgui.text_colored(value_color, voxel)
        imgui.same_line()
        imgui.set_cursor_pos_x(intesity_pos_x)
        imgui.text_colored(label_color, "Intensity ")
        imgui.same_line()
        imgui.text_colored(value_color, intensity)
        imgui.pop_id()

        imgui.spacing()
        imgui.spacing()
        changed, new = segmented_switch(
            "Interpolation",
            ["Linear", "Nearest"],
            self.interpolation.title(),
        )
        if changed:
            self.apply_scene_op(self._set_interpolation, new.lower())

        imgui.spacing()


if not has_fury_v2:
    create_image_visualization = Image3D = fury
