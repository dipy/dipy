"""Skyline viewer application entry points.

Expose the ``Skyline`` class and the ``skyline``/``skyline_from_files``
functions used to construct and launch the FURY-based multi-modal viewer.
"""

import os
import time

import numpy as np

from dipy.desktop.constants import MAX_FILES
from dipy.desktop.dialogs import window_title
from dipy.desktop.ipc import WindowServer
from dipy.desktop.links import checked_file
from dipy.io.utils import split_filename_extension
from dipy.utils.logging import logger
from dipy.viz import actor as viz_actor
from dipy.viz.lib import fury, has_fury
from dipy.viz.skyline.UI.manager import UIWindow
from dipy.viz.skyline.UI.theme import LOGO_SMALL, SIDEBAR_WIDTH
from dipy.viz.skyline.compute import process_async_callbacks, run_async
from dipy.viz.skyline.io import _valid_shm_coeffs, _validate_sh_basis, load_files

if has_fury:
    from fury.actor import Actor, line, show_slices
    from fury.colormap import distinguishable_colormap
    from fury.io import load_image_as_wgpu_texture_view
    from fury.lib import loop
    from fury.window import set_camera_from_axis, update_camera

    from dipy.viz.skyline.render.image import Image3D, create_image_visualization
    from dipy.viz.skyline.render.peak import Peak3D, create_peak_visualization
    from dipy.viz.skyline.render.renderer import (
        create_window,
        focus_window,
        is_window_focused,
        set_drop_callback,
        slice_slider_bounds,
        slice_slider_values_from_state,
        slice_state_from_slider_values,
    )
    from dipy.viz.skyline.render.roi import ROI3D, create_roi_visualization
    from dipy.viz.skyline.render.sh_slicer import SHGlyph3D, create_shm_visualization
    from dipy.viz.skyline.render.streamline import (
        ClusterStreamline3D,
        Streamline3D,
        create_streamline_visualization,
    )
    from dipy.viz.skyline.render.surface import Surface, create_surface_visualization

_WINDOW_POLL_SECONDS = 0.25
# Side each slice is seen from, and the direction then up on the screen: sagittal
# from the left, coronal from behind and axial from above, so that left stays on
# the left (neurological convention).
_SLICE_VIEWS = (
    ((-1, 0, 0), (0, 0, 1)),
    ((0, -1, 0), (0, 0, 1)),
    ((0, 0, 1), (0, 1, 0)),
)


class Skyline:
    """The Skyline viewer, hosting the FURY scene, UI, and visualizations.

    Parameters
    ----------
    visualizer_type : {"standalone", "gui", "jupyter", "stealth"}, optional
        Kind of window to create. The options map to FURY window types via
        ``create_window``:

        - "standalone": a default interactive window.
        - "gui": a Qt-based window.
        - "jupyter": an inline Jupyter notebook window.
        - "stealth": an offscreen window with no GUI, used for scripted
          snapshots.

        An unrecognized value logs an error and terminates the process.
        ``DIPY_OFFSCREEN=1`` or ``true`` (case-insensitive) forces stealth.
        Otherwise, ``visualizer_type`` controls rendering.
    images : list of tuple, optional
        ``(data, affine)`` or ``(data, affine, filename)`` tuples where
        ``data`` is a nibabel image or ndarray and ``filename`` is a display label.
    peaks : list of tuple, optional
        (peak_dirs, affine, filename, peak_values) tuples; see
        `create_peak_visualization`.
    rois : list of tuple, optional
        Already-loaded ROI data to show at startup, as ``(roi, affine)`` or
        ``(roi, affine, filename)`` tuples.
    surfaces : list of tuple, optional
        Already-loaded surface data to show at startup, as
        ``(vertices, faces)`` or ``(vertices, faces, filename)`` tuples.
    tractograms : list of tuple, optional
        Already-loaded tractogram data to show at startup, as ``(sft,)`` or
        ``(sft, filename)`` tuples, where ``sft`` is a
        ``StatefulTractogram``. Entries with no streamlines are skipped
        with a warning.
    sh_coeffs : list of tuple, optional
        Already-loaded spherical harmonic coefficient data to show at
        startup, as ``(coeffs, affine)``, ``(coeffs, affine, filename)`` or
        ``(coeffs, affine, filename, basis_type)`` tuples. ``coeffs`` must
        be a 4D ndarray with a symmetric SH count, or a full SH count when the
        fourth tuple element is ``"standard"``. Invalid entries are logged
        and skipped.
    sh_basis : str, optional
        Input convention for ODF files and unlabelled arrays: ``"descoteaux07"``
        (latest), ``"descoteaux07_legacy"`` (old DIPY), ``"tournier07"``
        (MRtrix 0.2), or ``"tournier19"`` (MRtrix3). A fourth tuple element
        overrides this selection.
        Unsupported values are logged and use latest Descoteaux07.
    is_cluster : bool, optional
        Whether to cluster the tractograms.
    streamlines_as_tubes : bool, optional
        Whether to render tractograms as ``"Tube"`` instead of ``"Line"``.
        Lines are the default because tubes can be slow for large tractograms.
    glass_brain : bool, optional
        Whether to render surfaces black with the ``"basic"`` material at
        25% opacity and default the background to white.
    bg_color : tuple of float, optional
        Background color of the scene as an RGB tuple in ``[0, 1]``. If
        None, it is white when ``glass_brain`` is True, otherwise black.
    tract_colors : str or tuple of float or None, optional
        Coloring scheme for the tractograms: ``"direction"`` for
        directionally colored streamlines, ``"random"`` for the next color
        from a distinguishable colormap per tractogram, an RGB(A) tuple in
        ``[0, 1]``, or a string of three space-separated numbers parsed to
        such a tuple. If None, ``"direction"`` is used.
    cluster_thr : float, optional
        Final distance threshold, in mm, used by ``qbx_and_merge`` when
        clustering is enabled; small-animal data may need a smaller value
        such as 2.0.
    cluster_size_thr : int, optional
        Clusters with size less than ``cluster_size_thr`` are hidden. If
        None, the 50th percentile of the cluster size distribution is
        used.
    cluster_length_thr : float, optional
        Clusters with average length less than ``cluster_length_thr`` mm
        are hidden. If None, the 25th percentile of the cluster length
        distribution is used.
    buan_pvals : str, optional
        File path for BUAN p-values used for BUAN-based coloring of
        tractograms.
    rgb : bool or None, optional
        ``None``: auto-detect from structured NIfTI ``DT_RGB24``
        dtype; show toggle for other 4D volumes with 3 or 4 channels.
        ``True``: force RGB mode.  ``False``: never treat as RGB.
    initial_filenames : list of str, optional
        File paths loaded asynchronously into the viewer on startup. If
        neither preloaded data nor initial files are given and a UI
        exists, the file dialog opens on start.
    initial_rois : list of str, optional
        ROI file paths loaded asynchronously into the viewer on startup.
    initial_peaks : list of str, optional
        List of ``.pam5`` or NIfTI (.nii, .nii.gz) peak file paths to load
        into the Skyline viewer on startup.
    initial_shm_coeffs : list of str, optional
        Spherical harmonic coefficient file paths loaded asynchronously
        into the viewer on startup.
    out_dir : str or Path, optional
        Directory for the offscreen output image; created if missing.
    out_stealth_png : str, optional
        Output image name used as the offscreen window title. Applies when
        stealth mode is requested or ``DIPY_OFFSCREEN`` is ``1``/``true``.

    Notes
    -----
    Window creation sets ``FURY_OFFSCREEN`` to ``1`` for stealth or removes
    the key otherwise. Skyline restores its previous value or absence after
    setup/start returns or raises.
    """

    def __init__(
        self,
        *,
        visualizer_type="standalone",
        images=None,
        peaks=None,
        rois=None,
        surfaces=None,
        tractograms=None,
        sh_coeffs=None,
        sh_basis="descoteaux07",
        is_cluster=False,
        streamlines_as_tubes=False,
        glass_brain=False,
        bg_color=None,
        tract_colors=None,
        cluster_thr=15.0,
        cluster_size_thr=None,
        cluster_length_thr=None,
        buan_pvals=None,
        rgb=None,
        initial_filenames=None,
        initial_rois=None,
        initial_peaks=None,
        initial_shm_coeffs=None,
        out_dir=None,
        out_stealth_png=None,
    ):
        """Initialize the Skyline viewer.

        Blocks in ``self.window.start()`` until the window is closed.

        Parameters
        ----------
        visualizer_type : {"standalone", "gui", "jupyter", "stealth"}, optional
            Kind of window to create. The options map to FURY window types via
            ``create_window``:

            - "standalone": a default interactive window.
            - "gui": a Qt-based window.
            - "jupyter": an inline Jupyter notebook window.
            - "stealth": an offscreen window with no GUI, used for scripted
              snapshots.

            An unrecognized value logs an error and terminates the process.
            ``DIPY_OFFSCREEN=1`` or ``true`` (case-insensitive) forces stealth.
            Otherwise, ``visualizer_type`` controls rendering.
        images : list of tuple, optional
            ``(data, affine)`` or ``(data, affine, filename)`` tuples where
            ``data`` is a nibabel image or ndarray and ``filename`` a display label.
        peaks : list of tuple, optional
            (peak_dirs, affine, filename, peak_values) tuples; see
            `create_peak_visualization`.
        rois : list of tuple, optional
            Already-loaded ROI data to show at startup, as ``(roi, affine)`` or
            ``(roi, affine, filename)`` tuples.
        surfaces : list of tuple, optional
            Already-loaded surface data to show at startup, as
            ``(vertices, faces)`` or ``(vertices, faces, filename)`` tuples.
        tractograms : list of tuple, optional
            Already-loaded tractogram data to show at startup, as ``(sft,)`` or
            ``(sft, filename)`` tuples, where ``sft`` is a
            ``StatefulTractogram``. Entries with no streamlines are skipped
            with a warning.
        sh_coeffs : list of tuple, optional
            Already-loaded spherical harmonic coefficient data to show at
            startup, as ``(coeffs, affine)``, ``(coeffs, affine, filename)`` or
            ``(coeffs, affine, filename, basis_type)`` tuples. ``coeffs`` must
            be a 4D ndarray with a symmetric SH count, or a full SH count when the
            fourth tuple element is ``"standard"``. Invalid entries are logged
            and skipped.
        sh_basis : str, optional
            Input convention for ODF files and unlabelled arrays: ``"descoteaux07"``
            (latest), ``"descoteaux07_legacy"`` (old DIPY), ``"tournier07"``
            (MRtrix 0.2), or ``"tournier19"`` (MRtrix3). A fourth tuple element
            overrides this selection.
            Unsupported values are logged and use latest Descoteaux07.
        is_cluster : bool, optional
            Whether to cluster the tractograms.
        streamlines_as_tubes : bool, optional
            Whether to render tractograms as ``"Tube"`` instead of ``"Line"``.
            Lines are the default because tubes can be slow for large tractograms.
        glass_brain : bool, optional
            Whether to render surfaces black with the ``"basic"`` material at
            25% opacity and default the background to white.
        bg_color : tuple of float, optional
            Background color of the scene as an RGB tuple in ``[0, 1]``. If
            None, it is white when ``glass_brain`` is True, otherwise black.
        tract_colors : str or tuple of float or None, optional
            Coloring scheme for the tractograms: ``"direction"`` for
            directionally colored streamlines, ``"random"`` for the next color
            from a distinguishable colormap per tractogram, an RGB(A) tuple in
            ``[0, 1]``, or a string of three space-separated numbers parsed to
            such a tuple. If None, ``"direction"`` is used.
        cluster_thr : float, optional
            Final distance threshold, in mm, used by ``qbx_and_merge`` when
            clustering is enabled; small-animal data may need a smaller value
            such as 2.0.
        cluster_size_thr : int, optional
            Clusters with size less than ``cluster_size_thr`` are hidden. If
            None, the 50th percentile of the cluster size distribution is
            used.
        cluster_length_thr : float, optional
            Clusters with average length less than ``cluster_length_thr`` mm
            are hidden. If None, the 25th percentile of the cluster length
            distribution is used.
        buan_pvals : str, optional
            File path for BUAN p-values used for BUAN-based coloring of
            tractograms.
        rgb : bool or None, optional
            ``None``: auto-detect from structured NIfTI ``DT_RGB24``
            dtype; show toggle for other 4D volumes with 3 or 4 channels.
            ``True``: force RGB mode.  ``False``: never treat as RGB.
        initial_filenames : list of str, optional
            File paths loaded asynchronously into the viewer on startup. If
            neither preloaded data nor initial files are given and a UI
            exists, the file dialog opens on start.
        initial_rois : list of str, optional
            ROI file paths loaded asynchronously into the viewer on startup.
        initial_peaks : list of str, optional
            List of ``.pam5`` or NIfTI (.nii, .nii.gz) peak file paths to load
            into the Skyline viewer on startup.
        initial_shm_coeffs : list of str, optional
            Spherical harmonic coefficient file paths loaded asynchronously
            into the viewer on startup.
        out_dir : str or Path, optional
            Directory for the offscreen output image; created if missing.
        out_stealth_png : str, optional
            Output image name used as the offscreen window title. Applies when
            stealth mode is requested or ``DIPY_OFFSCREEN`` is ``1``/``true``.

        Notes
        -----
        Window creation sets ``FURY_OFFSCREEN`` to ``1`` for stealth or removes
        the key otherwise. Skyline restores its previous value or absence after
        setup/start returns or raises.
        """
        sh_basis = _validate_sh_basis(sh_basis)
        self.size = (1200, 1000)
        self.ui_size = (SIDEBAR_WIDTH, self.size[1])
        dipy_offscreen_requested = os.environ.get("DIPY_OFFSCREEN", "").lower() in (
            "1",
            "true",
        )
        self._visualizer_type = (
            "stealth" if dipy_offscreen_requested else visualizer_type
        )
        self._direct_load = True
        self._rgb = rgb
        self._cluster_thr = cluster_thr
        self._cluster_size_thr = cluster_size_thr
        self._cluster_length_thr = cluster_length_thr
        self._buan_pvals = buan_pvals
        self._sh_basis = sh_basis
        self._window_server = None
        self._pending_open_paths = []
        self._shown_files = []
        previous_fury_offscreen = os.environ.get("FURY_OFFSCREEN")
        try:
            if self._visualizer_type != "stealth":
                if self._visualizer_type == "standalone":
                    self._window_server = WindowServer.start()
                self.window = create_window(
                    visualizer_type=self._visualizer_type,
                    size=self.size,
                    screen_config=[
                        (
                            self.ui_size[0],
                            0,
                            self.size[0] - self.ui_size[0],
                            self.size[1],
                        ),
                    ],
                )
                viz_actor.gizmo(self.window)
            else:
                title = "DIPY SKYLINE"
                if out_stealth_png is not None:
                    title = split_filename_extension(out_stealth_png)[0]
                if out_dir is not None and out_dir != "":
                    os.makedirs(out_dir, exist_ok=True)
                    title = os.path.join(out_dir, title)
                self.window = create_window(
                    visualizer_type=self._visualizer_type, size=self.size, title=title
                )
            self.window.renderer.add_event_handler(self._end_roi_stroke, "pointer_up")
            if bg_color is None:
                bg_color = (1, 1, 1) if glass_brain else (0, 0, 0)
            self._bg_color = bg_color
            self.window.screens[0].scene.background = self._bg_color
            # Without the size of the view, which follows the window.
            self._initial_camera = {
                key: value
                for key, value in self.window.screens[0].camera.get_state().items()
                if key not in ("width", "height")
            }

            if tract_colors is None:
                tract_colors = "direction"
            elif isinstance(tract_colors, str) and len(tract_colors.split(" ")) == 3:
                tract_colors = tuple(map(float, tract_colors.split(" ")))
            self._tract_colors = tract_colors

            self._image_visualizations = []
            self._peak_visualizations = []
            self._roi_visualizations = []
            self._surface_visualizations = []
            self._tractogram_visualizations = []
            self._sh_glyph_visualizations = []
            self._pending_loaded_files = []
            self._pending_tractogram_switches = []
            self._loading_total = 0
            self._loading_done = 0
            self._is_drawing_ui = False
            self._refresh_requested = False
            self._pending_bg_color = None
            self._pending_sync_requests = []
            self._pending_scene_ops = []
            self._is_cluster = is_cluster
            self._streamlines_as_tubes = streamlines_as_tubes
            self._glass_brain = glass_brain
            self.window.renderer.add_event_handler(self.handle_key_events, "key_down")
            self.window.resize_callback(self.handle_resize)
            self._color_gen = distinguishable_colormap()
            self.active_image = None
            self._slice_focus_viz = None
            self.roi_drawing = False
            self._roi_preview = None
            self._drawn_roi_count = 0

            if self._visualizer_type != "stealth":
                gpu_texture = load_image_as_wgpu_texture_view(
                    str(LOGO_SMALL), self.window.device
                )
                logo_tex_ref = self.window._imgui.backend.register_texture(gpu_texture)
                self.UI_window = UIWindow(
                    "Image Controls",
                    size=self.ui_size,
                    render_callback=self.request_refresh,
                    logo_tex_ref=logo_tex_ref,
                    file_dialog_callback=self._append_visualization,
                    bg_color_callback=self._update_background_color,
                    snapshot_callback=self._save_snapshot,
                    sh_basis=sh_basis,
                    slice_controls_callback=self._get_global_slice_controls,
                    slice_position_callback=self._set_global_slice_position,
                    slice_visibility_callback=self._set_global_slice_visibility,
                    draw_roi_callback=self.set_roi_drawing,
                    face_slice_callback=self._face_slice,
                    accepts_drops=self._visualizer_type == "standalone",
                    bg_color=tuple(self._bg_color),
                    toggle_callback=self._fit_view_to_sidebar,
                    reset_view_callback=self.reset_view,
                )
                self.window._imgui.set_gui(self.draw_ui)
                if self._visualizer_type == "standalone":
                    set_drop_callback(self.window, self.handle_drop)
                    loop.call_later(_WINDOW_POLL_SECONDS, self._poll_window_server)
            else:
                self.UI_window = None

            initial_loaded_files = {
                "images": images or [],
                "peaks": peaks or [],
                "rois": rois or [],
                "surfaces": surfaces or [],
                "tractograms": tractograms or [],
                "shm_coeffs": sh_coeffs or [],
            }
            has_initial_visualizations = any(initial_loaded_files.values())
            has_initial_files = any(
                (initial_filenames, initial_rois, initial_peaks, initial_shm_coeffs)
            )

            if has_initial_visualizations:
                self._queue_loaded_visualizations(initial_loaded_files)

            if has_initial_files:
                self._append_visualization(
                    filenames=initial_filenames,
                    rois=initial_rois,
                    peaks=initial_peaks,
                    shm_coeffs=initial_shm_coeffs,
                )
            elif not has_initial_visualizations and self.UI_window is not None:
                self.UI_window.request_file_dialog = True

            if self._visualizer_type == "stealth":
                self._wait_for_loading_in_stealth_mode()

            self.before_render()
            self._direct_load = False
            self.window.start()
        finally:
            if self._window_server is not None:
                self._window_server.close()
                self._pending_open_paths.extend(self._window_server.receive())
            if self._pending_open_paths:
                logger.warning(
                    "Skyline closed before opening: "
                    f"{', '.join(self._pending_open_paths)}"
                )
            if previous_fury_offscreen is None:
                os.environ.pop("FURY_OFFSCREEN", None)
            else:
                os.environ["FURY_OFFSCREEN"] = previous_fury_offscreen

    def _wait_for_loading_in_stealth_mode(self):
        """Block until all queued and pending visualizations finish loading.

        Repeatedly runs the async callback queue and drains pending loaded
        files so stealth-mode snapshots are not taken before every
        requested visualization has been created.
        """
        while self._pending_loaded_files or (
            self._loading_total > 0 and self._loading_done < self._loading_total
        ):
            process_async_callbacks()
            self._drain_pending_visualizations()
            time.sleep(0.01)

    def _refresh_actors(self):
        """Sync the main scene's actors with the current visualizations.

        Removes actors that no longer belong to any visualization and adds
        actors for visualizations not yet present in the scene.
        """
        all_actors = [v.actor for v in self.visualizations]

        strokes = self.window._strokes
        for actor in list(self.window.screens[0].scene.main_scene.children):
            if (
                not isinstance(actor, Actor)
                or actor is self._roi_preview
                or actor in strokes
            ):
                continue
            if not any(a == actor for a in all_actors):
                self.window.screens[0].scene.main_scene.remove(actor)
        for a in all_actors:
            if a not in self.window.screens[0].scene.main_scene.children:
                self.window.screens[0].scene.main_scene.add(a)

    def _refresh_ui(self):
        """Drop tracked visualizations whose UI section was closed.

        A visualization removed from the UI (for example via its close
        button) no longer has a matching section id, so it is unregistered
        from the viewer as well. If the UI then selects an image, that image
        becomes the active one.
        """
        is_removed = False
        for viz in self.visualizations:
            viz_id = f"{viz.path}:{viz.name}"
            if viz_id not in self.UI_window.sections:
                self._remove_visualization(viz)
                is_removed = True
        if is_removed:
            for image in self._image_visualizations:
                if f"{image.path}:{image.name}" == self.UI_window.selected_section:
                    self.active_image = image

    def _arrange_image_actors(self):
        """Show the active image above the other images, from any side.

        The slices of all images share their planes, so those of the active image
        move slightly toward the camera. Translucent images ignore depth, so among
        several of them the active one is drawn last. Otherwise it keeps its usual
        order, as it would also cover translucent surfaces in front of it.
        """
        for viz in self._image_visualizations:
            if viz.active:
                self.active_image = viz
        count = len(self._image_visualizations)
        translucent = [viz for viz in self._image_visualizations if viz.opacity < 100]
        camera_position = self.window.screens[0].camera.world.position
        for viz in self._image_visualizations:
            position = viz.state
            render_order = 0
            if viz is self.active_image:
                side = np.where(camera_position < viz.state, -1, 1)
                position = viz.state + side * count * 0.005
                if viz in translucent and len(translucent) > 1:
                    # Below the ROI outline being drawn, which uses 1.
                    render_order = 0.5
            show_slices(viz.actor, position)
            for plane in viz.actor.children:
                plane.render_order = render_order

    def _poll_window_server(self):
        """Keep a standalone window up to date and receive files from launches.

        Runs on the render loop every ``_WINDOW_POLL_SECONDS`` and reschedules
        itself. When the displayed files change, the window title follows.
        While the window has the focus it counts as the one used last, which
        is where launches open their files. Files that arrive are queued and
        the window comes to the front. Once the window is closed it stops the
        server, so that later requests fail and the launcher opens a new
        window instead. Without a server, only the title is kept up to date.
        """
        server = self._window_server
        if self.window.window.get_closed():
            if server is not None:
                server.close()
            return
        if server is not None:
            if is_window_focused(self.window):
                server.touch()
            paths = server.receive()
            if paths:
                self._pending_open_paths.extend(
                    path for path in paths if path not in self._pending_open_paths
                )
                focus_window(self.window)
        names = [visualization.name for visualization in self.visualizations]
        if names != self._shown_files:
            self._shown_files = names
            self.window.window.set_title(window_title(names))
        loop.call_later(_WINDOW_POLL_SECONDS, self._poll_window_server)

    def handle_drop(self, paths):
        """Queue the files dropped on the window for loading.

        Files that Skyline cannot open are skipped, logged and, when the UI
        exists, listed in a dialog. The others load once loading is idle, like
        the files received from other launches. At most ``MAX_FILES`` files
        wait in the queue; the rest are ignored.

        Parameters
        ----------
        paths : list of str
            Paths of the dropped files and folders.
        """
        errors = []
        ignored = 0
        for text in paths:
            try:
                path = str(checked_file(text))
            except ValueError as err:
                errors.append(str(err))
                continue
            if path in self._pending_open_paths:
                continue
            if len(self._pending_open_paths) >= MAX_FILES:
                ignored += 1
            else:
                self._pending_open_paths.append(path)
        if ignored:
            errors.append(
                f"Skyline opens at most {MAX_FILES} files at a time; {ignored} ignored."
            )
        for error in errors:
            logger.warning(error)
        if errors and self.UI_window is not None:
            self.UI_window.show_error(errors)

    def _open_pending_files(self):
        """Load the files received from other launches once loading is idle.

        A batch in progress owns the loading counters, so the received files
        wait until it finishes.
        """
        if self._pending_open_paths and self._loading_total == 0:
            paths, self._pending_open_paths = self._pending_open_paths, []
            self._append_visualization(filenames=paths)

    def draw_ui(self):
        """Draw the ImGui overlay for a single frame.

        Invoked as the ImGui GUI callback. Renders the UI window, then
        drains pending tractogram switches, visualizations, synchronization
        requests, and scene operations queued while drawing, applying a
        pending background color change and refreshing if required.
        """
        process_async_callbacks()
        self._open_pending_files()
        self._is_drawing_ui = True
        try:
            self.UI_window.request_file_dialog = (
                len(self.visualizations) == 0
                and self._loading_total == 0
                and not self._pending_open_paths
            )
            self.UI_window.render()
        finally:
            self._is_drawing_ui = False

        self._process_tractogram_switches()
        self._drain_pending_visualizations()
        self._flush_pending_sync_requests()
        self._flush_pending_scene_ops()
        if self._pending_bg_color is not None:
            self.window.screens[0].scene.background = self._pending_bg_color
            self._bg_color = self._pending_bg_color
            self._pending_bg_color = None
            self._refresh_requested = True
        self.active_image and self._arrange_image_actors()
        if self._refresh_requested:
            self.before_render()

    def request_refresh(self):
        """Flag the viewer for a refresh on the next UI frame.

        The actual actor sync and render happen later, either at the end of
        the current ``draw_ui`` call or on the next ``before_render`` call.
        """
        self._refresh_requested = True

    def _scene_op_key(self, func):
        """Build a stable key for deferred scene operation coalescing.

        Parameters
        ----------
        func : callable
            Deferred scene operation callable.

        Returns
        -------
        tuple or None
            Comparable key for the operation, or None when unavailable.
        """
        method = getattr(func, "__func__", None)
        owner = getattr(func, "__self__", None)
        if method is not None and owner is not None:
            return (id(owner), method.__name__)
        name = getattr(func, "__name__", None)
        if name is not None:
            return (None, name)
        return None

    def enqueue_scene_op(self, func, *args, **kwargs):
        """Run or defer a scene-mutating callable.

        Runs ``func`` immediately unless the UI is currently drawing, in
        which case the call is queued for ``_flush_pending_scene_ops`` and
        coalesced with any previously queued call sharing the same bound
        method or function name.

        Parameters
        ----------
        func : callable
            Scene-mutating callable to run or defer.
        *args : tuple
            Positional arguments forwarded to ``func``.
        **kwargs : dict
            Keyword arguments forwarded to ``func``.
        """
        if self._is_drawing_ui:
            op_key = self._scene_op_key(func)
            if op_key is not None:
                for idx in range(len(self._pending_scene_ops) - 1, -1, -1):
                    old_func, _, _ = self._pending_scene_ops[idx]
                    if self._scene_op_key(old_func) == op_key:
                        self._pending_scene_ops[idx] = (func, args, kwargs)
                        self.request_refresh()
                        return
            self._pending_scene_ops.append((func, args, kwargs))
            self.request_refresh()
            return
        func(*args, **kwargs)
        self.request_refresh()

    def _perform_refresh(self):
        """Update the UI bookkeeping and scene actors.

        Does not render; callers that need the change visible must follow
        up with ``_render_window``.
        """
        if self._visualizer_type != "stealth":
            self._refresh_ui()
        self._refresh_actors()

    def _perform_refresh_and_render(self):
        """Perform a refresh, clear the refresh flag, and render the window."""
        self._perform_refresh()
        self._refresh_requested = False
        self._render_window()

    def _render_window(self):
        """Render the window, unless the UI is currently being drawn.

        Rendering while ``draw_ui`` is running is skipped because the
        surrounding ImGui frame already triggers a render.
        """
        if self._is_drawing_ui:
            return
        self.window.render()

    def _queue_loaded_visualizations(self, loaded_files, *, message="Loading Files..."):
        """Queue a batch of already-loaded visualization data for creation.

        The batch is consumed later by ``_drain_pending_visualizations``.

        Parameters
        ----------
        loaded_files : dict
            Mapping with the ``"images"``, ``"peaks"``, ``"rois"``,
            ``"surfaces"``, ``"tractograms"``, and ``"shm_coeffs"`` keys,
            each holding a list of loaded-data tuples.
        message : str, optional
            Message text shown to the user.
        """
        self._pending_loaded_files.append(loaded_files)
        self._loading_total += 1
        self._loading_done += 1
        self.loader(True, message=message)

    def _flush_pending_sync_requests(self):
        """Apply state-synchronization requests queued while drawing the UI.

        Requests are re-checked at flush time in case the source
        visualization had synchronization toggled off while queued.
        """
        if not self._pending_sync_requests:
            return
        pending = self._pending_sync_requests.copy()
        self._pending_sync_requests.clear()
        for source_viz, new_state in pending:
            # Re-check source sync at flush time: user may have toggled it off
            # while the request was queued.
            self._synchronize_visualizations_from_source(source_viz, new_state)
        self.active_image and self._arrange_image_actors()
        self._refresh_requested = True

    def _flush_pending_scene_ops(self):
        """Apply scene operations queued while drawing the UI.

        Each queued callable is invoked with its stored arguments; failures
        are logged rather than propagated so one broken operation does not
        block the others.
        """
        if not self._pending_scene_ops:
            return
        pending = self._pending_scene_ops.copy()
        self._pending_scene_ops.clear()
        for func, args, kwargs in pending:
            try:
                func(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                logger.exception(
                    "Failed to apply deferred scene operation %s: %s",
                    getattr(func, "__qualname__", repr(func)),
                    e,
                )
        self._refresh_requested = True

    def _get_global_slice_reference(self):
        """Return the registered synchronized slice reference."""
        eligible = [
            viz
            for viz in self.visualizations
            if isinstance(viz, (Image3D, Peak3D, SHGlyph3D)) and viz._synchronize
        ]
        if self.active_image in eligible:
            return self.active_image
        if self._slice_focus_viz in eligible:
            return self._slice_focus_viz
        return eligible[-1] if eligible else None

    def _get_global_slice_controls(self):
        """Return the reference, slider values, bounds, and visibility."""
        datasets = (
            self._image_visualizations
            + self._peak_visualizations
            + self._sh_glyph_visualizations
        )
        if not datasets:
            return None
        visibility = [
            any(viz._slice_visibility[axis] for viz in datasets) for axis in range(3)
        ]
        reference = self._get_global_slice_reference()
        if reference is None:
            return None, None, None, visibility
        if isinstance(reference, Image3D):
            shape = reference.dwi.shape[:3]
        elif isinstance(reference, Peak3D):
            shape = reference.peaks.shape[:3]
        else:
            shape = reference.shape
        values = slice_slider_values_from_state(
            reference.state, affine=reference.affine
        )
        bounds = slice_slider_bounds(shape, affine=reference.affine)
        return reference.name, values, bounds, visibility

    def reset_view(self):
        """Look at the scene as when it was opened.

        This undoes rotating, zooming and panning. The slices stay where they
        are, and the layers keep their settings.
        """
        self.enqueue_scene_op(self._reset_camera)

    def _reset_camera(self):
        """Restore the orientation of the 3D view and frame the scene."""
        screen = self.window.screens[0]
        # Pausing also stops a movement that is still slowing down.
        with screen.controller.pause():
            screen.camera.set_state(self._initial_camera)
            update_camera(screen.camera, size=screen.size, target=screen.scene)

    def _set_global_slice_position(self, axis, value):
        """Move synchronized slices in the reference's slider coordinates.

        Parameters
        ----------
        axis : int
            X/Y/Z axis index.
        value : float
            Slice slider coordinate.
        """
        reference = self._get_global_slice_reference()
        if reference is None:
            return
        values = slice_slider_values_from_state(
            reference.state, affine=reference.affine
        ).copy()
        values[axis] = round(value)
        new_state = slice_state_from_slider_values(values, affine=reference.affine)
        reference.update_state(new_state)
        self._synchronize_visualizations(reference, new_state)
        self.request_refresh()

    def _set_global_slice_visibility(self, axis, visible):
        """Set one slice axis across all datasets, regardless of synchronization.

        Parameters
        ----------
        axis : int
            X/Y/Z axis index.
        visible : bool
            Whether to show this axis.
        """
        for viz in (
            self._image_visualizations
            + self._peak_visualizations
            + self._sh_glyph_visualizations
        ):
            visibility = viz._slice_visibility.copy()
            visibility[axis] = visible
            if visibility != viz._slice_visibility:
                viz.set_slice_visibility(visibility)
        self.request_refresh()

    def _face_slice(self, axis):
        """Turn the camera to look straight at the slice of an axis.

        The side never flips on repeated calls, which would silently mirror left
        and right.

        Parameters
        ----------
        axis : int
            X/Y/Z axis index.
        """
        self.enqueue_scene_op(self._turn_camera_to_slice, axis)

    def _turn_camera_to_slice(self, axis):
        """Point the camera of the 3D view at the slice of an axis.

        Parameters
        ----------
        axis : int
            X/Y/Z axis index.
        """
        direction, view_up = _SLICE_VIEWS[axis]
        screen = self.window.screens[0]
        # Pausing also stops a movement that is still slowing down.
        with screen.controller.pause():
            set_camera_from_axis(
                screen, direction, view_up=view_up, flip_on_repeat=False
            )

    def _get_reference_slice_state(self):
        """Return a snapshot of the current slice pose for load-time alignment.

        Returns
        -------
        np.ndarray or list or tuple or None
            Snapshot of slice state from an existing synchronizable visualization,
            or None when no such visualization exists (first load). For an image
            with directions, the current direction is appended as a fourth value.
        """
        if self.active_image is not None:
            return self._reference_state_of(self.active_image)
        if self._slice_focus_viz is not None:
            if self._slice_focus_viz not in self.visualizations:
                self._slice_focus_viz = None
            else:
                return self._reference_state_of(self._slice_focus_viz)
        for viz in reversed(self.visualizations):
            if isinstance(viz, (Image3D, Peak3D, SHGlyph3D)):
                return self._reference_state_of(viz)
        return None

    def _reference_state_of(self, viz):
        """Return the slice state of ``viz``, with its direction if it has one.

        Parameters
        ----------
        viz : Visualization
            Visualization to take the reference state from.

        Returns
        -------
        np.ndarray
            Slice position, followed by the direction index for an image with
            directions.
        """
        state = np.asarray(viz.state, dtype=float)
        if isinstance(viz, Image3D) and viz._has_directions:
            state = np.asarray([*state, viz._volume_idx], dtype=float)
        return self._snapshot_state(state)

    def _apply_reference_slice_state_to_new_visualizations(
        self, reference_state, n_img_before, n_peak_before, n_sh_before
    ):
        """Apply a pre-load slice pose to visualizations created in this batch.

        Parameters
        ----------
        reference_state : array-like or None
            Snapshot from ``_get_reference_slice_state`` before loading, or None.
        n_img_before : int
            Length of ``_image_visualizations`` before ``_load_visualiations``.
        n_peak_before : int
            Length of ``_peak_visualizations`` before ``_load_visualiations``.
        n_sh_before : int
            Length of ``_sh_glyph_visualizations`` before ``_load_visualiations``.
        """
        if reference_state is None:
            return
        new_visualizations = (
            self._image_visualizations[n_img_before:]
            + self._peak_visualizations[n_peak_before:]
            + self._sh_glyph_visualizations[n_sh_before:]
        )
        for viz in new_visualizations:
            viz.update_state(reference_state)

    def _drain_pending_visualizations(self):
        """Consume one queued batch of loaded files into visualizations.

        Pops the oldest pending batch, creates its visualizations while
        preserving the current slice pose, refreshes the scene actors,
        recenters the camera on the updated scene bounds, and hides the
        loader once every queued batch has been consumed.
        """
        if self._pending_loaded_files:
            loaded_files = self._pending_loaded_files.pop(0)
            n_img_before = len(self._image_visualizations)
            n_peak_before = len(self._peak_visualizations)
            n_sh_before = len(self._sh_glyph_visualizations)
            reference_slice_state = self._get_reference_slice_state()
            global_slice_controls = self._get_global_slice_controls()
            self._load_visualiations(
                loaded_files["images"],
                loaded_files["peaks"],
                loaded_files["rois"],
                loaded_files["surfaces"],
                loaded_files["tractograms"],
                loaded_files["shm_coeffs"],
                is_cluster=loaded_files.get("is_cluster_override"),
                async_clustering=loaded_files.get("async_clustering_override"),
            )
            if reference_slice_state is None:
                # Each layer starts at its own middle, which can differ.
                reference_slice_state = self._get_reference_slice_state()
            self._apply_reference_slice_state_to_new_visualizations(
                reference_slice_state,
                n_img_before,
                n_peak_before,
                n_sh_before,
            )
            if global_slice_controls is not None:
                visibility = global_slice_controls[3]
                for viz in (
                    self._image_visualizations[n_img_before:]
                    + self._peak_visualizations[n_peak_before:]
                    + self._sh_glyph_visualizations[n_sh_before:]
                ):
                    viz.set_slice_visibility(visibility)

            self._refresh_actors()
            if (
                self.window.screens[0].scene.main_scene.get_world_bounding_sphere()
                is not None
            ):
                update_camera(
                    self.window.screens[0].camera,
                    target=self.window.screens[0].scene,
                )
            self.active_image and self._arrange_image_actors()

        if (
            self._loading_total > 0
            and self._loading_done >= self._loading_total
            and not self._pending_loaded_files
        ):
            self.loader(False)
            self._loading_total = 0
            self._loading_done = 0

    def before_render(self):
        """Refresh and render, or defer to a request if mid-UI-draw.

        Called after the constructor's initial load and whenever a change
        needs to be shown outside of the ``draw_ui`` frame callback.
        """
        if self._is_drawing_ui:
            self.request_refresh()
            return
        self._perform_refresh_and_render()

    def handle_resize(self, size):
        """Update cached layout state after the window is resized.

        Registered as the window's resize callback.

        Parameters
        ----------
        size : tuple of int
            New window size, in pixels, as ``(width, height)``.
        """
        self.size = size
        self.ui_size = (SIDEBAR_WIDTH, self.size[1])
        self.UI_window.size = self.ui_size
        left = self.UI_window.width
        self.window._screen_config = [(left, 0, self.size[0] - left, self.size[1])]
        self._render_window()

    def _fit_view_to_sidebar(self):
        """Give the 3D view the space the sidebar frees or takes."""

        def fit():
            # FURY frames the scene again when the space changes.
            camera = self.window.screens[0].camera
            state = camera.get_state()
            self.window._resize(self.size)
            camera.set_state(state)

        self.enqueue_scene_op(fit)

    def handle_key_events(self, event):
        """Forward a key event to clustered tractogram visualizations.

        Registered as the renderer's ``"key_down"`` event handler.

        Parameters
        ----------
        event : Event
            Interaction event from the renderer callback.
        """
        for viz in self._tractogram_visualizations:
            if isinstance(viz, ClusterStreamline3D):
                viz.handle_key_events(event)

    def _add_visualization(self, viz):
        """Register a visualization in its per-type list and in the UI.

        Skips registration and logs a warning if a visualization with the
        same path/name id is already present.

        Parameters
        ----------
        viz : Visualization
            Visualization instance to register.

        Raises
        ------
        TypeError
            If ``viz`` is not an instance of a supported visualization type.
        """
        viz_id = f"{viz.path}:{viz.name}"
        if self.UI_window is not None and viz_id in self.UI_window.sections:
            logger.warning(
                f"Visualization with id '{viz_id}' already exists. Skipping."
            )
            return
        if isinstance(viz, Image3D):
            self._image_visualizations.append(viz)
        elif isinstance(viz, Peak3D):
            self._peak_visualizations.append(viz)
        elif isinstance(viz, ROI3D):
            self._roi_visualizations.append(viz)
        elif isinstance(viz, Surface):
            self._surface_visualizations.append(viz)
        elif isinstance(viz, (Streamline3D, ClusterStreamline3D)):
            self._tractogram_visualizations.append(viz)
        elif isinstance(viz, SHGlyph3D):
            self._sh_glyph_visualizations.append(viz)
        else:
            raise TypeError("Unsupported visualization type")
        viz._scene_op_callback = self.enqueue_scene_op
        if self.roi_drawing and isinstance(viz, Image3D):
            viz.start_roi_drawing(self._show_roi_preview, self._add_drawn_roi)
        if self.UI_window is not None:
            self.UI_window.add(
                viz_id,
                viz.render_row,
                settings_renderer=viz.render_settings,
                viz_type=viz.viz_type,
            )

    def set_roi_drawing(self, active):
        """Turn free-hand ROI drawing on the loaded images on or off.

        While on, fury's drawing mode shows the pencil and pauses the camera
        controller, and a left-button stroke on an image slice adds an
        ``ROI3D`` of the closed stroke. It stays off while no image is loaded.

        Parameters
        ----------
        active : bool
            Whether to draw.
        """
        self.roi_drawing = bool(active) and bool(self._image_visualizations)
        self.enqueue_scene_op(self._sync_fury_drawing)
        for image in self._image_visualizations:
            if self.roi_drawing:
                image.start_roi_drawing(self._show_roi_preview, self._add_drawn_roi)
            else:
                image.stop_roi_drawing()
        if not self.roi_drawing:
            self.enqueue_scene_op(self._show_roi_preview, None)
        if self.UI_window is not None:
            self.UI_window.roi_drawing = self.roi_drawing

    def _sync_fury_drawing(self):
        """Match fury's drawing mode, which shows the pencil, to ``roi_drawing``."""
        if self.roi_drawing:
            self.window.enable_drawing(color=(1, 1, 0))
        else:
            self.window.disable_drawing()

    def _end_roi_stroke(self, event):
        """Close the stroke on every image and remove the line fury drew for it.

        Runs on every pointer release, so a stroke released off its slice ends
        too and one that started off the images leaves no line behind.

        Parameters
        ----------
        event : PointerEvent
            Pointer release on the canvas.
        """
        for image in self._image_visualizations:
            image.finish_roi_stroke()
        if self.roi_drawing:
            self.window.clear_drawing()

    def _show_roi_preview(self, segment):
        """Show the segment that would close the stroke, or clear it.

        Fury's drawing mode already draws the stroke itself.

        Parameters
        ----------
        segment : ndarray, shape (2, 3) or None
            World points from the last stroke point back to the first; None
            clears the preview.
        """
        scene = self.window.screens[0].scene.main_scene
        if self._roi_preview is not None:
            scene.remove(self._roi_preview)
            self._roi_preview = None
        if segment is not None:
            self._roi_preview = line([segment], colors=(1, 1, 0.6))
            self._roi_preview.material.dash_pattern = (1, 2)
            self._roi_preview.material.depth_test = False
            self._roi_preview.render_order = 1
            # fury.actor.line anchors the actor at its first point, which would
            # shift these already-absolute vertices.
            self._roi_preview.local.position = (0, 0, 0)
            scene.add(self._roi_preview)
        self.request_refresh()

    def _add_drawn_roi(self, image, mask, outline):
        """Add a finished stroke as an ROI on the image it was drawn on.

        Parameters
        ----------
        image : Image3D
            Image whose slice was drawn on.
        mask : ndarray
            Binary ROI volume on the grid of ``image``.
        outline : ndarray, shape (N, 3)
            World polygon of the stroke.
        """
        roi = ROI3D(
            f"drawn_roi_{self._drawn_roi_count}",
            mask,
            affine=image.affine,
            color=next(self._color_gen),
            render_callback=self.request_refresh,
            outline=outline,
        )
        self._drawn_roi_count += 1
        self._add_visualization(roi)
        self.request_refresh()

    def _load_visualiations(
        self,
        images,
        peaks,
        rois,
        surfaces,
        tractograms,
        sh_coeffs,
        *,
        is_cluster=None,
        async_clustering=None,
    ):
        """Create and register visualizations from batches of loaded data.

        Each argument is a list of loaded-data tuples in the shape produced
        by ``io.load_files`` (see ``Skyline`` for the tuple forms). Sets the
        last loaded image active and opens the file dialog if no
        visualization ends up loaded.

        Parameters
        ----------
        images : list of tuple, optional
            ``(data, affine)`` or ``(data, affine, filename)`` tuples where
            ``data`` is a nibabel image or ndarray and ``filename`` a display label.
        peaks : list of tuple, optional
            (peak_dirs, affine, filename, peak_values) tuples; see
            `create_peak_visualization`.
        rois : list of tuple, optional
            Loaded ROI data, as ``(roi, affine)`` or
            ``(roi, affine, filename)`` tuples.
        surfaces : list of tuple, optional
            Loaded surface data, as ``(vertices, faces)`` or
            ``(vertices, faces, filename)`` tuples.
        tractograms : list of tuple, optional
            Loaded tractogram data, as ``(sft,)`` or ``(sft, filename)``
            tuples. Entries with no streamlines are skipped with a warning.
        sh_coeffs : list of tuple, optional
            Loaded spherical harmonic coefficient data, as
            ``(coeffs, affine)``, ``(coeffs, affine, filename)`` or
            ``(coeffs, affine, filename, basis_type)`` tuples. Entries whose
            ``coeffs`` is not a 4D ndarray with a valid SH count are logged and
            skipped. Explicit ``"standard"`` tuples use a full SH count;
            other inputs use a symmetric count.
        is_cluster : bool, optional
            Overrides ``self._is_cluster`` for the tractograms in this batch.
        async_clustering : bool, optional
            Overrides the default async-clustering choice for the
            tractograms in this batch.
        """
        for idx, input in enumerate(images or []):
            image3d = create_image_visualization(
                input,
                idx,
                render_callback=self.request_refresh,
                sync_callabck=self._synchronize_visualizations,
                pick_callback=self._synchronize_picked_voxel,
                rgb=self._rgb,
            )
            self._add_visualization(image3d)
        for idx, input in enumerate(peaks or []):
            peak3d = create_peak_visualization(
                input,
                idx,
                render_callback=self.request_refresh,
            )
            self._add_visualization(peak3d)
        for idx, input in enumerate(rois or []):
            color = next(self._color_gen)
            roi3d = create_roi_visualization(
                input,
                idx,
                color=color,
                render_callback=self.request_refresh,
            )
            self._add_visualization(roi3d)
        for idx, input in enumerate(surfaces or []):
            color = next(self._color_gen) if not self._glass_brain else (0, 0, 0)
            opacity = 25 if self._glass_brain else 100
            surface3d = create_surface_visualization(
                input,
                idx,
                color=color,
                material="basic" if self._glass_brain else "phong",
                opacity=opacity,
                render_callback=self.request_refresh,
            )
            self._add_visualization(surface3d)
        for idx, input in enumerate(tractograms or []):
            if isinstance(input, tuple):
                sft = input[0]
                filename = f"Streamlines {idx}"
                if len(input) == 2:
                    filename = input[1]
                if len(sft.streamlines) <= 0:
                    logger.warning(
                        f"The provide file: {filename} does not "
                        "contain any streamlines."
                    )
                    continue
            tractogram3d = create_streamline_visualization(
                input,
                idx,
                is_cluster=is_cluster if is_cluster is not None else self._is_cluster,
                thr=self._cluster_thr,
                line_type="Tube" if self._streamlines_as_tubes else "Line",
                render_callback=self.request_refresh,
                colormap=self._color_gen,
                tract_colors=self._tract_colors,
                switch_render_callback=self._update_tractogram_rendering,
                loader=self.loader,
                size_threshold=self._cluster_size_thr,
                length_threshold=self._cluster_length_thr,
                buan_pvals_file=self._buan_pvals,
                async_clustering=(
                    async_clustering
                    if async_clustering is not None
                    else self._direct_load and self._visualizer_type != "stealth"
                ),
            )
            self._add_visualization(tractogram3d)
        for idx, input in enumerate(sh_coeffs or []):
            if isinstance(input, tuple):
                coeffs = input[0]
                filename = f"ODFs {idx}"
                if len(input) >= 3:
                    filename = input[2]
                full_basis = len(input) == 4 and input[3] == "standard"
                if not _valid_shm_coeffs(coeffs, filename, full_basis=full_basis):
                    continue
            sh3d = create_shm_visualization(
                input,
                idx,
                render_callback=self.request_refresh,
                scale=1.0,
                l_max=8,
                basis_type=self._sh_basis,
            )
            self._add_visualization(sh3d)

        if self._image_visualizations:
            self._image_visualizations[-1].active = True
            self.active_image = self._image_visualizations[-1]

        if len(self.visualizations) == 0 and self.UI_window is not None:
            self.UI_window.request_file_dialog = True

    def _append_visualization(
        self, *, filenames=None, rois=None, peaks=None, shm_coeffs=None, sh_basis=None
    ):
        """Load files from disk asynchronously and queue them for display.

        Each path is loaded in its own background task via
        ``io.load_files``; each completed task's result is appended to
        ``self._pending_loaded_files`` for ``_drain_pending_visualizations``
        to consume on a later frame.

        Parameters
        ----------
        filenames : list of str, optional
            Paths to images, peaks, surfaces, or tractograms to load.
        rois : list of str, optional
            Paths to ROI files to load.
        peaks : list, optional
            List of ``.pam5`` or NIfTI (.nii, .nii.gz) peak file paths.
        shm_coeffs : list of str, optional
            Paths to spherical harmonic coefficient files to load.
        sh_basis : str or None, optional
            Source convention for this batch, or the viewer's input default.
            Unsupported values are logged and use latest Descoteaux07.
        """
        batch_sh_basis = self._sh_basis if sh_basis is None else sh_basis
        batch_sh_basis = _validate_sh_basis(batch_sh_basis)
        total_files = (
            len(filenames or [])
            + len(rois or [])
            + len(peaks or [])
            + len(shm_coeffs or [])
        )
        if total_files == 0:
            return

        self._loading_total = total_files
        self._loading_done = 0

        def load_files_task(filenames, rois, peaks, shm_coeffs):
            return load_files(
                filenames,
                rois=rois,
                peaks=peaks,
                shm_coeffs=shm_coeffs,
                sh_basis=batch_sh_basis,
            )

        def on_files_loaded(loaded_files, exception):
            self._loading_done += 1
            if exception is None and loaded_files is not None:
                self._pending_loaded_files.append(loaded_files)

        self.loader(True, message="Loading Files...")
        for filename in filenames or []:
            run_async(
                load_files_task,
                on_files_loaded,
                filenames=[filename],
                rois=[],
                peaks=[],
                shm_coeffs=[],
            )
        for roi in rois or []:
            run_async(
                load_files_task,
                on_files_loaded,
                filenames=[],
                rois=[roi],
                peaks=[],
                shm_coeffs=[],
            )
        for peak in peaks or []:
            run_async(
                load_files_task,
                on_files_loaded,
                filenames=[],
                rois=[],
                peaks=[peak],
                shm_coeffs=[],
            )
        for shm in shm_coeffs or []:
            run_async(
                load_files_task,
                on_files_loaded,
                filenames=[],
                rois=[],
                peaks=[],
                shm_coeffs=[shm],
            )

    def _remove_visualization(self, viz):
        """Unregister a visualization from its per-type tracking list.

        Also clears ``self._slice_focus_viz`` if it pointed at ``viz`` and
        opens the file dialog if no visualization remains.

        Parameters
        ----------
        viz : Visualization
            Visualization instance to unregister.

        Raises
        ------
        TypeError
            If ``viz`` is not an instance of a supported visualization type.
        """
        if isinstance(viz, Image3D):
            self._image_visualizations.remove(viz)
            if not self._image_visualizations:
                self.set_roi_drawing(False)
            if viz is self.active_image:
                self.active_image = (
                    self._image_visualizations[-1]
                    if self._image_visualizations
                    else None
                )
                if self.active_image is not None:
                    self.active_image.active = True
        elif isinstance(viz, Peak3D):
            self._peak_visualizations.remove(viz)
        elif isinstance(viz, ROI3D):
            self._roi_visualizations.remove(viz)
        elif isinstance(viz, Surface):
            self._surface_visualizations.remove(viz)
        elif isinstance(viz, (Streamline3D, ClusterStreamline3D)):
            self._tractogram_visualizations.remove(viz)
        elif isinstance(viz, SHGlyph3D):
            self._sh_glyph_visualizations.remove(viz)
        else:
            raise TypeError("Unsupported visualization type")

        if viz is self._slice_focus_viz:
            self._slice_focus_viz = None
        if viz is self.active_image:
            self.active_image = (
                self._image_visualizations[-1] if self._image_visualizations else None
            )
            for image in self._image_visualizations:
                image.active = image is self.active_image

        if len(self.visualizations) == 0 and self.UI_window is not None:
            self.UI_window.request_file_dialog = True

    @staticmethod
    def _snapshot_state(new_state):
        """Copy a slice state so later mutation cannot affect the snapshot.

        Parameters
        ----------
        new_state : array-like
            New synchronized state for this visualization.

        Returns
        -------
        np.ndarray
            The snapshot state of the visualization.
        """
        if hasattr(new_state, "copy"):
            return new_state.copy()
        if isinstance(new_state, list):
            return list(new_state)
        if isinstance(new_state, tuple):
            return tuple(new_state)
        return new_state

    def _synchronize_visualizations_from_source(self, source_viz, new_state):
        """Push a new slice state from ``source_viz`` to other visualizations.

        Parameters
        ----------
        source_viz : Visualization
            Visualization whose state change is being propagated.
        new_state : array-like
            New synchronized state for this visualization.
        """
        # Source-side guard: only push if this view has sync enabled.
        if not getattr(source_viz, "_synchronize", True):
            return

        for viz in self.visualizations:
            if viz is not source_viz and isinstance(viz, (Image3D, Peak3D, SHGlyph3D)):
                # Target-side guard is inside each viz's update_state.
                viz.update_state(new_state)

    def _synchronize_visualizations(self, source_viz, new_state):
        """Propagate a slice-state change reported by a visualization.

        Called by visualizations as their state-change callback. Updates
        the slice-focus visualization, then either queues the request for
        ``_flush_pending_sync_requests`` when the UI is mid-draw, or
        propagates it immediately otherwise.

        Parameters
        ----------
        source_viz : Visualization
            Visualization whose state change is being reported.
        new_state : array-like
            New synchronized state for this visualization.
        """
        if not getattr(source_viz, "_synchronize", True):
            return

        if isinstance(source_viz, (Image3D, Peak3D, SHGlyph3D)):
            self._slice_focus_viz = source_viz

        new_state = self._snapshot_state(new_state)

        if self._is_drawing_ui:
            self._pending_sync_requests.append((source_viz, new_state))
            self.request_refresh()
            return
        self._synchronize_visualizations_from_source(source_viz, new_state)
        self.active_image and self._arrange_image_actors()

    def _synchronize_picked_voxel(self, source_viz, world_point):
        """Show a voxel picked in ``source_viz`` in every other image.

        Parameters
        ----------
        source_viz : Image3D
            Image the voxel was picked in.
        world_point : array-like
            Picked point in world coordinates.
        """
        for image in self._image_visualizations:
            if image is not source_viz:
                image.update_pick(world_point)
        self.request_refresh()

    def _update_background_color(self, new_color):
        """Apply or defer a background color change from the UI.

        Parameters
        ----------
        new_color : tuple of float
            New scene background color as an RGB tuple in ``[0, 1]``.
        """
        if self._is_drawing_ui:
            self._pending_bg_color = new_color
            self.request_refresh()
            return
        self._bg_color = new_color
        self.window.screens[0].scene.background = self._bg_color
        self._render_window()

    def _process_tractogram_switches(self):
        """Apply queued clustered/unclustered tractogram mode switches.

        For each queued switch, removes the old visualization from the
        scene and UI, then asynchronously re-creates it in the requested
        mode via a deferred ``run_async`` call.
        """
        if not self._pending_tractogram_switches:
            return
        pending = self._pending_tractogram_switches.copy()
        self._pending_tractogram_switches.clear()
        for viz, is_clustered in pending:
            if viz not in self._tractogram_visualizations:
                continue
            viz_id = f"{viz.path}:{viz.name}"
            sft = viz.sft
            path = viz.path

            if self.UI_window is not None:
                self.UI_window.remove(viz_id)
            # Remove the old visualization object immediately so mode switches
            # replace state instead of coexisting under the same UI id.
            self._remove_visualization(viz)
            self.request_refresh()

            self._loading_total = 1
            self._loading_done = 0

            def _delay():
                pass

            def _on_delay_done(
                _, exception, *, _sft=sft, _path=path, _is_clustered=is_clustered
            ):
                self._loading_done += 1
                self._pending_loaded_files.append(
                    {
                        "images": [],
                        "peaks": [],
                        "rois": [],
                        "surfaces": [],
                        "tractograms": [(_sft, _path)],
                        "shm_coeffs": [],
                        "is_cluster_override": _is_clustered,
                        "async_clustering_override": True,
                    }
                )

            run_async(_delay, _on_delay_done)

    def _update_tractogram_rendering(self, streamline_viz, is_clustered):
        """Queue a clustered/unclustered mode switch for a tractogram.

        Parameters
        ----------
        streamline_viz : Visualization
            Streamline visualization whose rendering mode changed.
        is_clustered : bool
            Whether the visualization should switch to clustered mode.
        """
        for viz in self._tractogram_visualizations:
            if viz is streamline_viz and isinstance(
                viz, (Streamline3D, ClusterStreamline3D)
            ):
                self._pending_tractogram_switches.append((viz, is_clustered))
                break

    def loader(self, show, *, message=None):
        """Show or hide the UI's loading indicator.

        Parameters
        ----------
        show : bool
            Whether to show the UI element/loader.
        message : str, optional
            Message text shown to the user.
        """
        if self.UI_window is not None:
            self.UI_window.update_loader(show=show, message=message)

    def _save_snapshot(self, snapshot_path):
        """Save a snapshot image using the ShowManager.

        Parameters
        ----------
        snapshot_path : str
            Target file path where the PNG snapshot will be saved.
        """
        _, extension = split_filename_extension(snapshot_path)
        if extension == "":
            snapshot_path = f"{snapshot_path}.png"

        logger.info(f"Saving snapshot to {snapshot_path}")
        self.enqueue_scene_op(self.window.snapshot, fname=snapshot_path)

    @property
    def visualizations(self):
        """Return every visualization currently tracked by the viewer.

        Returns
        -------
        list
            The list of visualizations in the Skyline viewer.
        """
        return (
            self._image_visualizations
            + self._peak_visualizations
            + self._roi_visualizations
            + self._surface_visualizations
            + self._tractogram_visualizations
            + self._sh_glyph_visualizations
        )


def skyline_from_files(
    fnames,
    *,
    rois=None,
    peaks=None,
    shm_coeffs=None,
    sh_basis="descoteaux07",
    is_cluster=False,
    streamlines_as_tubes=False,
    glass_brain=False,
    bg_color=None,
    tract_colors=None,
    cluster_thr=15.0,
    cluster_size_thr=None,
    cluster_length_thr=None,
    buan_pvals=None,
    stealth=False,
    rgb=None,
    out_dir=None,
    out_stealth_png=None,
):
    """Launch the Skyline GUI from file paths.

    Loads every path in the background and constructs the corresponding
    ``Skyline`` viewer, forwarding ``fnames``/``rois``/``shm_coeffs`` as
    ``initial_filenames``/``initial_rois``/``initial_shm_coeffs``.

    Parameters
    ----------
    fnames : list of str
        File paths to be loaded into the Skyline viewer.

        Supported file types include:

        - NIfTI images (.nii, .nii.gz)
        - Peaks (.pam5)
        - Surfaces (.pial, .gii, .gii.gz)
        - Tractograms (.trk, .trx, .dpy, .tck, .vtk, .vtp, .fib)

        Unsupported extensions are logged and skipped; ``.npy`` entries are
        ignored.
    rois : list of str, optional
        File paths for ROIs to be loaded into the Skyline viewer. Only
        NIfTI images (.nii, .nii.gz) are supported; other extensions are
        logged and skipped.
    peaks : list, optional
        Tuple of path for each peaks file (.pam5, or NIfTI with shape
        (X, Y, Z, 3*N) or (X, Y, Z, N, 3)) to be added to the Skyline viewer.
    shm_coeffs : list of str, optional
        File paths for spherical harmonics coefficients (``.pam5``, ``.nii``,
        or ``.nii.gz``). Unsupported extensions are logged and skipped.
    sh_basis : str, optional
        Input convention for PAM and NIfTI ODFs: ``"descoteaux07"`` (latest),
        ``"descoteaux07_legacy"`` (old DIPY), ``"tournier07"`` (MRtrix 0.2),
        or ``"tournier19"`` (MRtrix3).
        Unsupported values are logged and use latest Descoteaux07.
    is_cluster : bool, optional
        Whether to cluster the tractograms.
    streamlines_as_tubes : bool, optional
        Whether to render tractograms as ``"Tube"`` instead of ``"Line"``.
        Lines are the default because tubes can be slow for large tractograms.
    glass_brain : bool, optional
        Whether to render surfaces black with the ``"basic"`` material at
        25% opacity and default the background to white.
    bg_color : tuple of float, optional
        Background color of the scene as an RGB tuple in ``[0, 1]``. If
        None, it is white when ``glass_brain`` is True, otherwise black.
    tract_colors : str or tuple of float or None, optional
        Coloring scheme for the tractograms: ``"direction"`` for
        directionally colored streamlines, ``"random"`` for the next color
        from a distinguishable colormap per tractogram, an RGB(A) tuple in
        ``[0, 1]``, or a string of three space-separated numbers parsed to
        such a tuple. If None, ``"direction"`` is used.
    cluster_thr : float, optional
        Final distance threshold, in mm, used by ``qbx_and_merge`` when
        clustering is enabled; small-animal data may need a smaller value
        such as 2.0.
    cluster_size_thr : int, optional
        Clusters with size less than ``cluster_size_thr`` are hidden. If
        None, the 50th percentile of the cluster size distribution is
        used.
    cluster_length_thr : float, optional
        Clusters with average length less than ``cluster_length_thr`` mm
        are hidden. If None, the 25th percentile of the cluster length
        distribution is used.
    buan_pvals : str, optional
        File path for BUAN p-values used for BUAN-based coloring of
        tractograms.
    stealth : bool, optional
        Request offscreen capture. ``DIPY_OFFSCREEN=1`` or ``true``
        (case-insensitive) forces capture; otherwise, ``stealth`` controls rendering.
    rgb : bool or None, optional
        ``None``: auto-detect from structured NIfTI ``DT_RGB24``
        dtype; show toggle for other 4D volumes with 3 or 4 channels.
        ``True``: force RGB mode.  ``False``: never treat as RGB.
    out_dir : str or Path, optional
        Directory for the offscreen output image; created if missing.
    out_stealth_png : str, optional
        Output image name used as the offscreen window title. Applies when
        ``stealth`` is True or ``DIPY_OFFSCREEN`` is ``1``/``true``.

    Returns
    -------
    Skyline
        The constructed viewer, returned once construction returns from
        its blocking ``self.window.start()`` call.

    Notes
    -----
    Window creation sets ``FURY_OFFSCREEN`` to ``1`` for stealth or removes
    the key otherwise. Skyline restores its previous value or absence after
    setup/start returns or raises.
    """
    visualizer_type = "stealth" if stealth else "standalone"

    return skyline(
        visualizer_type=visualizer_type,
        initial_filenames=fnames,
        initial_rois=rois,
        initial_peaks=peaks,
        initial_shm_coeffs=shm_coeffs,
        sh_basis=sh_basis,
        is_cluster=is_cluster,
        streamlines_as_tubes=streamlines_as_tubes,
        glass_brain=glass_brain,
        bg_color=bg_color,
        tract_colors=tract_colors,
        cluster_thr=cluster_thr,
        cluster_size_thr=cluster_size_thr,
        cluster_length_thr=cluster_length_thr,
        buan_pvals=buan_pvals,
        rgb=rgb,
        out_dir=out_dir,
        out_stealth_png=out_stealth_png,
    )


def skyline(
    *,
    visualizer_type="standalone",
    images=None,
    peaks=None,
    rois=None,
    surfaces=None,
    tractograms=None,
    sh_coeffs=None,
    sh_basis="descoteaux07",
    is_cluster=False,
    streamlines_as_tubes=False,
    glass_brain=False,
    bg_color=None,
    tract_colors=None,
    cluster_thr=15.0,
    cluster_size_thr=None,
    cluster_length_thr=None,
    buan_pvals=None,
    rgb=None,
    initial_filenames=None,
    initial_rois=None,
    initial_peaks=None,
    initial_shm_coeffs=None,
    out_dir=None,
    out_stealth_png=None,
):
    """Launch the Skyline GUI.

    Constructs and returns a ``Skyline`` viewer with the given data.

    Parameters
    ----------
    visualizer_type : {"standalone", "gui", "jupyter", "stealth"}, optional
        Kind of window to create. The options map to FURY window types via
        ``create_window``:

        - "standalone": a default interactive window.
        - "gui": a Qt-based window.
        - "jupyter": an inline Jupyter notebook window.
        - "stealth": an offscreen window with no GUI, used for scripted
          snapshots.

        An unrecognized value logs an error and terminates the process.
        ``DIPY_OFFSCREEN=1`` or ``true`` (case-insensitive) forces stealth.
        Otherwise, ``visualizer_type`` controls rendering.
    images : list of tuple, optional
        ``(data, affine)`` or ``(data, affine, filename)`` tuples where
        ``data`` is a nibabel image or ndarray and ``filename`` is a display label.
    peaks : list of tuple, optional
        (peak_dirs, affine, filename, peak_values) tuples; see
        `create_peak_visualization`.
    rois : list of tuple, optional
        Already-loaded ROI data to show at startup, as ``(roi, affine)`` or
        ``(roi, affine, filename)`` tuples.
    surfaces : list of tuple, optional
        Already-loaded surface data to show at startup, as
        ``(vertices, faces)`` or ``(vertices, faces, filename)`` tuples.
    tractograms : list of tuple, optional
        Already-loaded tractogram data to show at startup, as ``(sft,)`` or
        ``(sft, filename)`` tuples, where ``sft`` is a
        ``StatefulTractogram``. Entries with no streamlines are skipped
        with a warning.
    sh_coeffs : list of tuple, optional
        Already-loaded spherical harmonic coefficient data to show at
        startup, as ``(coeffs, affine)``, ``(coeffs, affine, filename)`` or
        ``(coeffs, affine, filename, basis_type)`` tuples. ``coeffs`` must
        be a 4D ndarray with a symmetric SH count, or a full SH count when the
        fourth tuple element is ``"standard"``. Invalid entries are logged
        and skipped.
    sh_basis : str, optional
        Input convention for ODF files and unlabelled arrays: ``"descoteaux07"``
        (latest), ``"descoteaux07_legacy"`` (old DIPY), ``"tournier07"``
        (MRtrix 0.2), or ``"tournier19"`` (MRtrix3). A fourth tuple element
        overrides this selection.
        Unsupported values are logged and use latest Descoteaux07.
    is_cluster : bool, optional
        Whether to cluster the tractograms.
    streamlines_as_tubes : bool, optional
        Whether to render tractograms as ``"Tube"`` instead of ``"Line"``.
        Lines are the default because tubes can be slow for large tractograms.
    glass_brain : bool, optional
        Whether to render surfaces black with the ``"basic"`` material at
        25% opacity and default the background to white.
    bg_color : tuple of float, optional
        Background color of the scene as an RGB tuple in ``[0, 1]``. If
        None, it is white when ``glass_brain`` is True, otherwise black.
    tract_colors : str or tuple of float or None, optional
        Coloring scheme for the tractograms: ``"direction"`` for
        directionally colored streamlines, ``"random"`` for the next color
        from a distinguishable colormap per tractogram, an RGB(A) tuple in
        ``[0, 1]``, or a string of three space-separated numbers parsed to
        such a tuple. If None, ``"direction"`` is used.
    cluster_thr : float, optional
        Final distance threshold, in mm, used by ``qbx_and_merge`` when
        clustering is enabled; small-animal data may need a smaller value
        such as 2.0.
    cluster_size_thr : int, optional
        Clusters with size less than ``cluster_size_thr`` are hidden. If
        None, the 50th percentile of the cluster size distribution is
        used.
    cluster_length_thr : float, optional
        Clusters with average length less than ``cluster_length_thr`` mm
        are hidden. If None, the 25th percentile of the cluster length
        distribution is used.
    buan_pvals : str, optional
        File path for BUAN p-values used for BUAN-based coloring of
        tractograms.
    rgb : bool or None, optional
        ``None``: auto-detect from structured NIfTI ``DT_RGB24``
        dtype; show toggle for other 4D volumes with 3 or 4 channels.
        ``True``: force RGB mode.  ``False``: never treat as RGB.
    initial_filenames : list of str, optional
        File paths loaded asynchronously into the viewer on startup. If
        neither preloaded data nor initial files are given and a UI
        exists, the file dialog opens on start.
    initial_rois : list of str, optional
        ROI file paths loaded asynchronously into the viewer on startup.
    initial_peaks : list, optional
        List of ``.pam5`` or NIfTI (.nii, .nii.gz) peak file paths to load
        into the Skyline viewer on startup.
    initial_shm_coeffs : list of str, optional
        Spherical harmonic coefficient file paths loaded asynchronously
        into the viewer on startup.
    out_dir : str or Path, optional
        Directory for the offscreen output image; created if missing.
    out_stealth_png : str, optional
        Output image name used as the offscreen window title. Applies when
        stealth mode is requested or ``DIPY_OFFSCREEN`` is ``1``/``true``.

    Returns
    -------
    Skyline
        The constructed viewer, returned once construction returns from
        its blocking ``self.window.start()`` call.

    Notes
    -----
    Window creation sets ``FURY_OFFSCREEN`` to ``1`` for stealth or removes
    the key otherwise. Skyline restores its previous value or absence after
    setup/start returns or raises.

    Global visibility affects all slice datasets; positions affect synchronized
    datasets only. Individual visibility changes remain local.
    Titles select layers; trailing arrows toggle expansion.
    """
    return Skyline(
        visualizer_type=visualizer_type,
        images=images,
        peaks=peaks,
        rois=rois,
        surfaces=surfaces,
        tractograms=tractograms,
        sh_coeffs=sh_coeffs,
        is_cluster=is_cluster,
        streamlines_as_tubes=streamlines_as_tubes,
        glass_brain=glass_brain,
        bg_color=bg_color,
        tract_colors=tract_colors,
        cluster_thr=cluster_thr,
        cluster_size_thr=cluster_size_thr,
        cluster_length_thr=cluster_length_thr,
        buan_pvals=buan_pvals,
        rgb=rgb,
        initial_filenames=initial_filenames,
        initial_rois=initial_rois,
        initial_peaks=initial_peaks,
        initial_shm_coeffs=initial_shm_coeffs,
        sh_basis=sh_basis,
        out_dir=out_dir,
        out_stealth_png=out_stealth_png,
    )


if not has_fury:
    Skyline = skyline = skyline_from_files = fury
