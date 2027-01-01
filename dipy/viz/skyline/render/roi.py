"""Binary ROI masks meshed as translucent contours."""

from itertools import islice
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, label, zoom

from dipy.align.imaffine import AffineMap
from dipy.io.image import save_nifti
from dipy.utils.logging import logger
from dipy.utils.optpkg import optional_package
from dipy.viz.skyline.UI.elements import (
    color_picker,
    colors_equal,
    downloader,
    thin_slider,
)
from dipy.viz.skyline.render.image import contrasting_color
from dipy.viz.skyline.render.renderer import Visualization, format_affine_info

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
    from fury.actor import Group, contour_from_roi, set_group_opacity

imgui_bundle, has_imgui, _ = optional_package("imgui_bundle", min_version="1.93.0")
if has_imgui:
    imgui = imgui_bundle.imgui


ROI_STROKE_COLORS = ((1, 1, 0), (1, 0, 1), (0, 1, 1), (0, 1, 0), (1, 0, 0), (1, 1, 1))


def pencil_color(*, background=None):
    """Pick the pencil color for drawing an ROI.

    Parameters
    ----------
    background : ndarray, shape (N, 3), optional
        RGB colors in ``[0, 1]`` to stand out from.

    Returns
    -------
    tuple
        RGB color in ``[0, 1]``; yellow without a background.
    """
    if background is None:
        return ROI_STROKE_COLORS[0]
    return contrasting_color(ROI_STROKE_COLORS, background)


def drawn_roi_color(palette, background, *, tries=10):
    """Take the next palette color that stands out for a hand-drawn ROI.

    Parameters
    ----------
    palette : iterator of array-like
        RGB(A) colors in ``[0, 1]``; consumed up to the pick.
    background : ndarray, shape (N, 3)
        RGB colors in ``[0, 1]`` to stand out from.
    tries : int, optional
        Palette colors examined before settling for the farthest one.

    Returns
    -------
    array-like
        The picked color.
    """
    return contrasting_color(islice(palette, tries), background)


def save_roi(fname, roi, reference_shape, reference_affine, *, affine=None):
    """Save a binary ROI on the voxel grid of a reference image.

    The mask is linearly interpolated onto that grid, thresholded at 0.5 and
    written as ``uint8``.

    Parameters
    ----------
    fname : str or Path
        Output path; its extension is set to ``.nii.gz``.
    roi : ndarray, shape (X, Y, Z)
        ROI mask; non-zero voxels belong to the ROI.
    reference_shape : tuple of int
        Spatial shape of the reference image.
    reference_affine : ndarray, shape (4, 4) or None
        Voxel-to-world affine of the reference image; None is the identity.
    affine : ndarray, shape (4, 4), optional
        Voxel-to-world affine of ``roi``; identity when omitted.

    Returns
    -------
    Path
        Written file.
    """
    affine = np.eye(4) if affine is None else affine
    reference_affine = np.eye(4) if reference_affine is None else reference_affine
    path = Path(f"{str(fname).removesuffix('.gz').removesuffix('.nii')}.nii.gz")
    mask = (roi > 0).astype(np.uint8)
    if mask.shape != tuple(reference_shape) or not np.allclose(
        affine, reference_affine
    ):
        resampler = AffineMap(
            None,
            domain_grid_shape=reference_shape,
            domain_grid2world=reference_affine,
            codomain_grid_shape=mask.shape,
            codomain_grid2world=affine,
        )
        mask = (resampler.transform(mask) >= 0.5).astype(np.uint8)
    if not mask.any():
        logger.warning(f"{path} is empty: no ROI voxel lands on the reference grid.")
    save_nifti(path, mask, reference_affine)
    return path


def create_roi_visualization(
    input,
    idx,
    *,
    opacity=100,
    color=(1, 0, 0),
    render_callback=None,
):
    """Create an ROI3D visualization from already-loaded ROI data.

    Parameters
    ----------
    input : tuple
        Tuple of ``(roi, affine, filename)`` or ``(roi, affine)`` holding an
        already-loaded binary ROI mask array and its affine, with an
        optional filename.
    idx : int
        Index of the ROI for naming purposes if filename is not provided.
    opacity : int, optional
        Opacity of the ROI rendering.
    color : tuple, optional
        Color of the ROI rendering.
    render_callback : callable, optional
        Callback function to be called after rendering.

    Returns
    -------
    ROI3D
        The created ROI3D object.

    Raises
    ------
    ValueError
        If the input is not a tuple of length 2 or 3.
    """
    if not isinstance(input, tuple) or len(input) not in (2, 3):
        raise ValueError(
            "Input must be a tuple containing (roi, affine, filename) or "
            "(roi, affine) for ROI visualization."
        )

    if len(input) == 2:
        roi, affine = input
        filename = f"ROI_{idx}"
    else:
        roi, affine, filename = input

    return ROI3D(
        filename,
        roi,
        affine=affine,
        color=color,
        opacity=opacity,
        render_callback=render_callback,
    )


class ROI3D(Visualization):
    """A binary ROI mask rendered as a translucent contour surface.

    Only the first volume along the last axis is used when ``roi`` is 4D. The
    contour is centred on the voxel centres, like the image slices.

    Parameters
    ----------
    name : str
        Display name used in the Skyline UI.
    roi : ndarray
        Binary ROI mask array used to build the contour surface.
    affine : ndarray, optional
        Voxel-to-world affine used to position the contour in world
        coordinates.
    opacity : int, optional
        Contour opacity in percent, expected in ``[0, 100]``.
    color : tuple(float, float, float), optional
        RGB color of the contour surface, in ``[0, 1]``.
    render_callback : callable, optional
        Callback used to request a render/update.
    outline : ndarray, optional
        World polygon ``(N, 3)`` of a hand-drawn ROI; the last point joins the first.

    Raises
    ------
    ValueError
        If ``roi`` is ``None`` or not an ``ndarray``.
    """

    def __init__(
        self,
        name,
        roi,
        *,
        affine=None,
        opacity=100,
        color=(1, 0, 0),
        render_callback=None,
        outline=None,
    ):
        """Initialize the ROI contour visualization.

        Parameters
        ----------
        name : str
            Display name used in the Skyline UI.
        roi : ndarray
            Binary ROI mask array used to build the contour surface.
        affine : ndarray, optional
            Voxel-to-world affine used to position the contour in world
            coordinates.
        opacity : int, optional
            Contour opacity in percent, expected in ``[0, 100]``.
        color : tuple(float, float, float), optional
            RGB color of the contour surface, in ``[0, 1]``.
        render_callback : callable, optional
            Callback used to request a render/update.
        outline : ndarray, optional
            World polygon ``(N, 3)`` of a hand-drawn ROI; the last point joins
            the first.

        Raises
        ------
        ValueError
            If ``roi`` is ``None`` or not an ``ndarray``.
        """
        self.outline = outline
        self.roi = roi
        if self.roi is None:
            raise ValueError("ROI data cannot be None for ROI visualization.")
        elif not isinstance(self.roi, np.ndarray):
            raise ValueError("ROI data must be a numpy array for ROI visualization.")

        if self.roi.ndim == 4:
            logger.info(
                "Input has 4 dims, taking the first volume for ROI visualization."
            )
            self.roi = self.roi[..., 0]
        self.affine = affine
        self.opacity = opacity
        self.color = color
        self._draft_color = color
        self._color_picker_open = False
        self._color_picker_popup_id = f"roi_color_picker_popup##{name}"
        # Set by the viewer: returns the image whose grid a saved ROI adopts.
        self._reference_callback = None
        self._create_roi_actor()
        super().__init__(name, render_callback)

    def _create_roi_actor(self, *, iterations=10, upsampling=3, max_voxels=100_000):
        """Create the translucent contour actor for the ROI mask.

        Builds a Taubin-smoothed contour with ``fury.actor.contour_from_roi``,
        sets the alpha blend mode, and disables depth writing when opacity is
        below 100%.

        Parameters
        ----------
        iterations : int, optional
            Taubin smoothing passes.
        upsampling : int, optional
            Factor by which a part is refined before meshing.
        max_voxels : int, optional
            Bounding box size of a part above which it is not refined, as meshing
            would take seconds.
        """
        # contour_from_roi spans voxel i over [i, i + 1], image slices over
        # [i - 0.5, i + 0.5]; shift so the contour is centred on its voxels.
        centred = np.eye(4)
        centred[:3, 3] = -0.5
        affine = centred if self.affine is None else self.affine @ centred
        labels, _ = label(self.roi > 0)
        self._roi_surface = Group()
        for index, box in enumerate(find_objects(labels), start=1):
            part = labels[box] == index
            to_roi = np.eye(4)
            to_roi[:3, 3] = [axis.start for axis in box]
            if part.size <= max_voxels:
                to_roi[:3, :3] /= upsampling
                part = zoom(
                    part.astype(np.float32),
                    upsampling,
                    order=1,
                    mode="grid-constant",
                    grid_mode=True,
                )
                part = part >= 0.5
            contour = contour_from_roi(
                part,
                affine=affine @ to_roi,
                color=self.color,
                opacity=self.opacity / 100.0,
                iterations=iterations,
            )
            meshes = list(contour.children)
            contour.clear()
            self._roi_surface.add(*meshes)
        for actor in self._roi_surface.children:
            actor.material.alpha_mode = "blend"
            if self.opacity < 100:
                actor.material.depth_write = False

    def _set_opacity(self, opacity):
        """Set the contour opacity and toggle depth writing.

        Sets the group opacity to ``opacity / 100`` and disables depth
        writing below 100% opacity.

        Parameters
        ----------
        opacity : int
            Contour opacity in percent, expected in ``[0, 100]``.
        """
        set_group_opacity(self._roi_surface, opacity / 100.0)
        for actor in self._roi_surface.children:
            actor.material.depth_write = opacity >= 100

    def _populate_info(self):
        """Build the informational text describing the ROI mask.

        Returns
        -------
        str
            Multi-line text with the ROI shape, dtype, voxel count, and
            affine information (if available).
        """
        info = f"ROI shape: {self.roi.shape}\nROI dtype: {self.roi.dtype}\n"
        info += f"Total voxels in ROI: {np.sum(self.roi > 0)}\n"
        if self.outline is not None:
            info += f"Outline: {len(self.outline)} points\n"
        if self.affine is not None:
            info += format_affine_info(self.affine) + "\n"
        return info

    @property
    def actor(self):
        """The contour actor rendering the ROI mask.

        Returns
        -------
        Contour
            The actor of the ROI visualization.
        """
        return self._roi_surface

    @property
    def header_color(self):
        """Color of the square identifying this ROI in its sidebar header.

        Returns
        -------
        array-like
            RGB(A) color of the contour in ``[0, 1]``.
        """
        return self.color

    def _save_dialog_closed(self, *, filenames=None, rois=None, shm_coeffs=None):
        """Save the ROI on the reference image grid to the chosen path.

        Parameters
        ----------
        filenames : None, optional
            Unused; kept for callback signature compatibility.
        rois : str or None, optional
            Path chosen in the save dialog; None when it was cancelled.
        shm_coeffs : None, optional
            Unused; kept for callback signature compatibility.
        """
        if rois is None:
            return
        reference = self._reference_callback()
        try:
            path = save_roi(
                rois,
                self.roi,
                reference.dwi.shape[:3],
                reference.affine,
                affine=self.affine,
            )
        except OSError as err:
            logger.error(f"Could not save the ROI to {rois}: {err}")
            return
        logger.info(f"Saved ROI to {path}")

    def render_widgets(self):
        """Draw the ImGui controls for contour opacity, color and saving.

        Committing a new color rebuilds the contour actor. The save button
        appears only for a hand-drawn ROI inside a viewer and needs a loaded image.
        """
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
        color = np.asarray(self.color) * 255
        color = color.astype(np.uint8)
        selected_color = self._draft_color if self._color_picker_open else self.color
        changed, new_color, is_open = color_picker(
            selected_color=selected_color,
            tooltip="Pick ROI color",
            label=color,
            popup_id=self._color_picker_popup_id,
        )
        if is_open and not self._color_picker_open:
            self._draft_color = self.color
        if changed:
            self._draft_color = new_color
        if self._color_picker_open and not is_open:
            if not colors_equal(self._draft_color, self.color):
                self.color = self._draft_color
                self.apply_scene_op(self._create_roi_actor)
                self.render()
            self._draft_color = self.color
        self._color_picker_open = is_open

        if self.outline is None or self._reference_callback is None:
            return
        imgui.same_line(0, 16)
        reference = self._reference_callback()
        imgui.begin_disabled(reference is None)
        downloader(
            "ROI",
            callback=self._save_dialog_closed,
            extension="*.nii.gz",
            type="roi",
            file_name=f"{self.path}.nii.gz",
        )
        imgui.end_disabled()
        if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
            imgui.set_tooltip(
                "Load an image to save the ROI"
                if reference is None
                else f"Save on the grid of {reference.name}"
            )


if not has_fury_v2:
    create_roi_visualization = ROI3D = fury
