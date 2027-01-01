"""Skyline sidebar: files and tools, slices, layer list, and layer settings."""

from collections.abc import Callable
from functools import partial
import math

from dipy.viz.lib import has_imgui, imgui_bundle
from dipy.viz.skyline.UI.elements import (
    LAYER_ICON_SIZE,
    ROW_HEIGHT,
    TOOL_SIZE,
    button,
    color_picker,
    colors_equal,
    draw_layer_icon,
    dropdown,
    loading,
    open_confirmation_dialog,
    render_file_dialog,
    render_group_header,
    slice_controls,
    tool_button,
)
from dipy.viz.skyline.UI.theme import (
    FONT,
    FONT_AWESOME,
    FONT_SIZE,
    FONT_SIZE_TITLE,
    SIDEBAR_WIDTH,
    THEME,
    apply_style,
)
from dipy.viz.skyline.io import SH_BASES, _validate_sh_basis

if has_imgui:
    imgui = imgui_bundle.imgui
    icons_fontawesome_6 = imgui_bundle.icons_fontawesome_6
    # Panels drawn over the 3D view.
    _OVERLAY_FLAGS = (
        imgui.WindowFlags_.no_decoration
        | imgui.WindowFlags_.no_move
        | imgui.WindowFlags_.no_saved_settings
        | imgui.WindowFlags_.no_focus_on_appearing
    )


_GROUP_ORDER = ["image", "tractography", "peak", "sh_glyph", "roi", "surface"]
_GROUP_LABELS = {
    "image": "Images",
    "tractography": "Tractograms",
    "peak": "Peaks",
    "sh_glyph": "ODFs",
    "roi": "ROIs",
    "surface": "Surfaces",
}
# Kind of layer, extensions shown in the menu, dialog filter and callback type of
# each kind of file. The ODF entry is a submenu, since it also needs an SH basis.
_FILE_KINDS = (
    ("image", ".nii  .nii.gz", "*.nii *.gz", "viz"),
    (
        "tractography",
        ".trx  .trk  .tck  ...",
        "*.trx *.trk *.tck *.fib *.dpy *.vtp *.vtk",
        "viz",
    ),
    ("peak", ".pam5  .nii  .nii.gz", "*.pam5 *.nii *.gz", "peak"),
    ("sh_glyph", ".pam5  .nii  .nii.gz", "*.pam5 *.nii *.gz", "shm_coeff"),
    ("roi", ".nii  .nii.gz", "*.nii *.gz", "roi"),
    ("surface", ".pial  .gii  .gii.gz", "*.pial *.gii *.gz", "viz"),
)
_SH_BASIS_LABELS = (
    "Descoteaux07",
    "Descoteaux07 (legacy)",
    "Tournier07 (MRtrix 0.2)",
    "Tournier19 (MRtrix3)",
)
_ERROR_TITLE = "Cannot Open Files"
_MAX_ERROR_LINES = 8
_PADDING = 16.0
# Share of the space below the slices that a long layer list may take, so that
# the settings below it always start at the same place.
_LAYERS_SHARE = 0.55


def _error_dialog_text(messages):
    """Join the first error lines of the dialog and count the others.

    Parameters
    ----------
    messages : list of str
        All error lines.

    Returns
    -------
    str
        At most ``_MAX_ERROR_LINES`` lines, then how many were left out.
    """
    lines = messages[:_MAX_ERROR_LINES]
    if len(messages) > len(lines):
        lines.append(f"... and {len(messages) - len(lines)} more, see the log")
    return "\n".join(lines)


def _is_shortcut_pressed(key):
    """Tell whether a key is pressed for the sidebar itself.

    Parameters
    ----------
    key : imgui.Key
        Key of the shortcut.

    Returns
    -------
    bool
        False while the key belongs to a text field or an open popup.
    """
    return (
        imgui.is_key_pressed(key, False)
        and not imgui.get_io().want_text_input
        and not imgui.is_popup_open("", imgui.PopupFlags_.any_popup)
    )


def _begin_zone(name, *, height=0.0):
    """Begin one of the stacked zones of the sidebar.

    Parameters
    ----------
    name : str
        ImGui identifier.
    height : float, optional
        Height in pixels; 0 fits the content.
    """
    child_flags = imgui.ChildFlags_.always_use_window_padding
    if height <= 0:
        child_flags |= imgui.ChildFlags_.auto_resize_y
    imgui.push_style_var(imgui.StyleVar_.window_padding, (_PADDING, 12.0))
    imgui.begin_child(name, (0, height), child_flags)
    imgui.pop_style_var()


class UIManager:
    """Registry of named :class:`UIWindow` instances for the Skyline scene."""

    def __init__(self):
        """Initialize the window registry with no windows."""
        self.windows = {}

    def add_window(self, window_name, window_instance):
        """Register ``window_instance`` under ``window_name``.

        Parameters
        ----------
        window_name : str
            Dictionary key for later lookup.
        window_instance : UIWindow
            Arbitrary window object owned by the caller.
        """
        self.windows[window_name] = window_instance


class UIWindow:
    """Sidebar window listing the layers, with the settings of the selected one.

    Parameters
    ----------
    title : str
        Title text shown in the UI.
    default_open : bool, optional
        Whether the sidebar starts shown.
    flags : int, optional
        Extra ``imgui.WindowFlags_`` bitmask combined with the built-in flags.
    pos : tuple(int, int), optional
        Window position in screen coordinates.
    size : tuple(int, int), optional
        Window size in pixels.
    logo_tex_ref : TextureId, optional
        Texture reference for the logo drawn in the title area.
    render_callback : callable, optional
        Callback used to request a render/update.
    file_dialog_callback : callable, optional
        Callback invoked after file selection.
    bg_color_callback : callable, optional
        Callback invoked when background color changes.
    snapshot_callback : callable, optional
        Callback invoked when a snapshot path is selected.
    sh_basis : str, optional
        Initial input SH convention for ODF imports, selected from ``SH_BASES``.
        Unsupported values are logged and use latest Descoteaux07.
    slice_controls_callback : callable, optional
        Getter for the global slice reference, coordinates, bounds, and visibility.
    slice_position_callback : callable, optional
        Command accepting a slice axis index and slider coordinate.
    slice_visibility_callback : callable, optional
        Command accepting a slice axis index and visibility flag.
    draw_roi_callback : callable, optional
        Command accepting whether ROI drawing is on.
    face_slice_callback : callable, optional
        Command turning the camera to face the slice of an axis index.
    accepts_drops : bool, optional
        Whether files can be dropped on the window.
    bg_color : tuple of float, optional
        Initial RGB background color of the 3D view.
    toggle_callback : callable, optional
        Called after the sidebar is shown or hidden; :attr:`is_open` tells which.
    reset_view_callback : callable, optional
        Command restoring the orientation and zoom of the view.
    """

    def __init__(
        self,
        title,
        *,
        default_open=True,
        flags=0,
        pos=(0, 0),
        size=(SIDEBAR_WIDTH, 400),
        logo_tex_ref=None,
        render_callback=None,
        file_dialog_callback=None,
        bg_color_callback=None,
        snapshot_callback=None,
        sh_basis="descoteaux07",
        slice_controls_callback=None,
        slice_position_callback=None,
        slice_visibility_callback=None,
        draw_roi_callback=None,
        face_slice_callback=None,
        accepts_drops=False,
        bg_color=(0, 0, 0),
        toggle_callback=None,
        reset_view_callback=None,
    ):
        """Initialize the sidebar window.

        Parameters
        ----------
        title : str
            Title text shown in the UI.
        default_open : bool, optional
            Whether the sidebar starts shown.
        flags : int, optional
            Extra ``imgui.WindowFlags_`` bitmask combined with the built-in flags.
        pos : tuple(int, int), optional
            Window position in screen coordinates.
        size : tuple(int, int), optional
            Window size in pixels.
        logo_tex_ref : TextureId, optional
            Texture reference for the logo drawn in the title area.
        render_callback : callable, optional
            Callback used to request a render/update.
        file_dialog_callback : callable, optional
            Callback invoked after file selection.
        bg_color_callback : callable, optional
            Callback invoked when background color changes.
        snapshot_callback : callable, optional
            Callback invoked when a snapshot path is selected.
        sh_basis : str, optional
            Initial input SH convention for ODF imports, selected from ``SH_BASES``.
            Unsupported values are logged and use latest Descoteaux07.
        slice_controls_callback : callable, optional
            Getter for global slice controls.
        slice_position_callback : callable, optional
            Command accepting a slice axis index and slider coordinate.
        slice_visibility_callback : callable, optional
            Command accepting a slice axis index and visibility flag.
        draw_roi_callback : callable, optional
            Command accepting whether ROI drawing is on.
        face_slice_callback : callable, optional
            Command turning the camera to face the slice of an axis index.
        accepts_drops : bool, optional
            Whether files can be dropped on the window.
        bg_color : tuple of float, optional
            Initial RGB background color of the 3D view.
        toggle_callback : callable, optional
            Called after the sidebar is shown or hidden; :attr:`is_open` tells
            which.
        reset_view_callback : callable, optional
            Command restoring the orientation and zoom of the view.
        """
        self._sh_basis = _validate_sh_basis(sh_basis)
        self.title = title
        self.is_open = default_open
        self.flags = flags
        self.pos = pos
        self.size = size
        self._sections = {}
        self.selected_section = None
        self._scroll_to_selection = False
        self._layers_height = float("inf")
        self._group_open = {}
        self._group_visible = {}
        self._slice_controls_callback = slice_controls_callback
        self._slice_position_callback = slice_position_callback
        self._slice_visibility_callback = slice_visibility_callback
        self._face_slice_callback = face_slice_callback
        self.accepts_drops = accepts_drops
        self._toggle_callback = toggle_callback
        self._reset_view_callback = reset_view_callback
        self.logo_tex_ref = logo_tex_ref
        self._title_text = "DIPY Skyline"
        self._show_loader = False
        self._error_messages = []
        self._loading_message = "Loading..."
        self.render_callback = render_callback
        if render_callback is None or not isinstance(render_callback, Callable):
            self.render_callback = lambda: None
        self.file_dialog_callback = file_dialog_callback
        if file_dialog_callback is None or not isinstance(
            file_dialog_callback, Callable
        ):
            self.file_dialog_callback = lambda: None
        self.bg_color_callback = bg_color_callback
        if bg_color_callback is None or not isinstance(bg_color_callback, Callable):
            self.bg_color_callback = lambda: None
        self.snapshot_callback = snapshot_callback
        if snapshot_callback is None or not isinstance(snapshot_callback, Callable):
            self.snapshot_callback = lambda: None
        self.draw_roi_callback = draw_roi_callback
        if draw_roi_callback is None or not isinstance(draw_roi_callback, Callable):
            self.draw_roi_callback = lambda active: None
        self.roi_drawing = False
        self._bg_color = bg_color
        self._draft_color = self._bg_color
        self._color_picker_open = False
        self._color_picker_popup_id = f"bg_color_picker_popup##{title}"
        self._is_dialog_open = False

        # Use direct imgui API to avoid font atlas rebuilds that cause
        # texture ID collisions on macOS
        io = imgui.get_io()
        io.fonts.clear()
        io.fonts.add_font_from_file_ttf(str(FONT), FONT_SIZE)
        fa_cfg = imgui.ImFontConfig()
        fa_cfg.merge_mode = True
        fa_cfg.pixel_snap_h = True
        fa_cfg.glyph_min_advance_x = FONT_SIZE
        io.fonts.add_font_from_file_ttf(str(FONT_AWESOME), FONT_SIZE, fa_cfg)
        apply_style()

        self.request_file_dialog = False

    def add(self, name, row_renderer, *, settings_renderer=None, viz_type=None):
        """Register a layer, select it and make sure that it is shown.

        Parameters
        ----------
        name : str
            Unique key, usually ``f"{path}:{display_name}"``.
        row_renderer : callable
            ``row_renderer(is_selected, group_visible=...)`` draws the layer in the
            list; see :meth:`Visualization.render_row`.
        settings_renderer : callable, optional
            Draws the settings of the layer and returns True to remove it; see
            :meth:`Visualization.render_settings`.
        viz_type : str or None, optional
            One of the keys in ``_GROUP_ORDER`` used to cluster the sidebar.
        """
        self._sections[name] = (row_renderer, settings_renderer, viz_type)
        if viz_type in _GROUP_LABELS:
            self._group_open[viz_type] = True
            if not self._group_visible.get(viz_type, True):
                self._show_only(name, viz_type)
        self.selected_section = name
        self._scroll_to_selection = True

    def _show_only(self, name, viz_type):
        """Show a hidden group again, with a single layer visible.

        Parameters
        ----------
        name : str
            Layer to show.
        viz_type : str
            Type of the layers of the group.
        """
        self._group_visible[viz_type] = True
        for other_name, (row_renderer, _, other_type) in self._sections.items():
            if other_type == viz_type and other_name != name:
                row_renderer.__self__._visible = False

    def remove(self, name):
        """Drop a layer and select the next one of the list if it was selected.

        Parameters
        ----------
        name : str
            Key previously passed to :meth:`add`.
        """
        if name in self._sections:
            order = [key for _, items in self._grouped_sections() for key, _ in items]
            index = order.index(name)
            del self._sections[name]
            if self.selected_section == name:
                order.remove(name)
                self.selected_section = (
                    order[min(index, len(order) - 1)] if order else None
                )
        if self.roi_drawing and not self.has_images:
            self.toggle_roi_drawing()

    def _grouped_sections(self):
        """Return the layers by group, in display order.

        Returns
        -------
        list of tuple(str or None, list of tuple(str, callable))
            Type and ``(name, row_renderer)`` pairs of each group that has layers;
            layers of unknown type come last, under None.
        """
        grouped = {viz_type: [] for viz_type in (*_GROUP_ORDER, None)}
        for name, (row_renderer, _, viz_type) in self._sections.items():
            key = viz_type if viz_type in _GROUP_LABELS else None
            grouped[key].append((name, row_renderer))
        return [(viz_type, items) for viz_type, items in grouped.items() if items]

    @property
    def has_images(self):
        """Whether an image layer is registered.

        Returns
        -------
        bool
            True when ROI drawing has an image to draw on.
        """
        return any(viz_type == "image" for _, _, viz_type in self._sections.values())

    def toggle_roi_drawing(self):
        """Switch ROI drawing on or off and report it to ``draw_roi_callback``.

        Does nothing to switch it on while no image is loaded.
        """
        if not self.roi_drawing and not self.has_images:
            return
        self.roi_drawing = not self.roi_drawing
        self.draw_roi_callback(self.roi_drawing)

    @property
    def width(self):
        """Width in pixels the sidebar takes from the 3D view.

        Returns
        -------
        float
            0 while the sidebar is hidden.
        """
        return self.size[0] if self.is_open else 0

    def toggle(self):
        """Show or hide the sidebar."""
        self.is_open = not self.is_open
        if self._toggle_callback is not None:
            self._toggle_callback()

    def render(self):
        """Draw the sidebar, the panels over the 3D view and the dialogs."""
        if _is_shortcut_pressed(imgui.Key.tab):
            self.toggle()
        if self.is_open:
            self._render_sidebar()
        else:
            self._render_show_button()

        if self.request_file_dialog and not self._show_loader:
            self._render_welcome()
        if self.roi_drawing:
            self._render_drawing_hint()

        if self._show_loader and not imgui.is_popup_open("LoadingOverlay"):
            imgui.open_popup("LoadingOverlay")
        loading("LoadingOverlay", self._loading_message, self._show_loader)
        if self._error_messages and not self._show_loader:
            if not imgui.is_popup_open(_ERROR_TITLE):
                imgui.open_popup(_ERROR_TITLE)
            state = open_confirmation_dialog(
                _ERROR_TITLE,
                _error_dialog_text(self._error_messages),
                okay_text="Okay",
                cancel_text=None,
            )
            if state == "okay":
                self._error_messages = []

    def _view_center_x(self):
        """Return the horizontal center of the 3D view.

        Returns
        -------
        float
            Position in screen pixels, beside the sidebar.
        """
        left = self.pos[0] + self.width
        return left + (imgui.get_io().display_size.x - left) * 0.5

    def _render_show_button(self):
        """Draw the button that brings the hidden sidebar back."""
        imgui.set_next_window_pos((self.pos[0] + 12.0, self.pos[1] + 12.0))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (4.0, 4.0))
        imgui.begin(
            "Show panel",
            None,
            _OVERLAY_FLAGS | imgui.WindowFlags_.always_auto_resize,
        )
        imgui.pop_style_var()
        if tool_button(
            "Show panel", icons_fontawesome_6.ICON_FA_ANGLES_RIGHT, "Or press Tab"
        ):
            self.toggle()
        imgui.end()

    def _render_sidebar(self):
        """Draw the header, the slices, the layers and the settings."""
        width, height = self.size
        imgui.set_next_window_pos(self.pos)
        imgui.set_next_window_size(self.size, imgui.Cond_.always)
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar_.window_rounding, 0.0)
        imgui.push_style_var(imgui.StyleVar_.window_border_size, 0.0)
        imgui.begin(
            self.title,
            None,
            self.flags
            | imgui.WindowFlags_.no_decoration
            | imgui.WindowFlags_.no_move
            | imgui.WindowFlags_.no_scroll_with_mouse
            | imgui.WindowFlags_.no_bring_to_front_on_focus,
        )
        imgui.pop_style_var(3)

        self._render_header()
        self._render_slices()
        if self._sections:
            # When another layer is clicked, the settings of the previous one are
            # drawn once more, so that a value being typed there is applied.
            settings_name = self.selected_section
            self._render_layers()
            self._render_settings(settings_name)
        x, y = self.pos
        imgui.get_window_draw_list().add_line(
            (x + width - 1, y),
            (x + width - 1, y + height),
            imgui.get_color_u32(THEME["border"]),
        )
        imgui.end()

    def _render_header(self):
        """Draw the logo, the Open button and the tools."""
        _begin_zone("header")
        draw_list = imgui.get_window_draw_list()
        start = imgui.get_cursor_screen_pos()
        width = imgui.get_content_region_avail().x
        logo_size = 32.0
        draw_list.add_image(
            self.logo_tex_ref, start, (start.x + logo_size, start.y + logo_size)
        )
        imgui.push_font(None, FONT_SIZE_TITLE)
        title_y = start.y + (logo_size - imgui.get_text_line_height()) * 0.5
        draw_list.add_text(
            (start.x + logo_size + 10.0, round(title_y)),
            imgui.get_color_u32(THEME["text"]),
            self._title_text,
        )
        imgui.pop_font()

        open_width = 84.0
        open_top = start.y + (logo_size - ROW_HEIGHT) * 0.5
        imgui.set_cursor_screen_pos((start.x + width - open_width, open_top))
        if button(
            "Open",
            icon=icons_fontawesome_6.ICON_FA_FOLDER_OPEN,
            width=open_width,
            primary=True,
            tooltip="Add images, tractograms, peaks, ODFs, ROIs or surfaces",
        ):
            imgui.open_popup("open_menu")
        imgui.set_next_window_pos(
            (start.x + width - open_width, open_top + ROW_HEIGHT + 6.0)
        )
        if imgui.begin_popup("open_menu"):
            self._render_open_menu()
            imgui.end_popup()

        imgui.dummy((0, 4))
        self._render_toolbar()
        imgui.end_child()

    def _render_toolbar(self):
        """Draw the tools: drawing first, then the view and its export."""
        gap = 4.0
        hint = "Outline a region on an image slice"
        if self.roi_drawing:
            hint = "Click or press Esc to stop"
        elif not self.has_images:
            hint = "Load an image first"
        if tool_button(
            "Draw ROI",
            icons_fontawesome_6.ICON_FA_PEN,
            hint,
            active=self.roi_drawing,
            enabled=self.has_images,
        ):
            self.toggle_roi_drawing()

        imgui.same_line(0, gap)
        start = imgui.get_cursor_screen_pos()
        imgui.get_window_draw_list().add_line(
            (start.x + 4.0, start.y + 6.0),
            (start.x + 4.0, start.y + TOOL_SIZE - 6.0),
            imgui.get_color_u32(THEME["border"]),
        )
        imgui.dummy((8.0, TOOL_SIZE))

        if self._reset_view_callback is not None:
            imgui.same_line(0, gap)
            hint = "Go back to the original orientation and zoom"
            if tool_button(
                "Reset view",
                icons_fontawesome_6.ICON_FA_ARROW_ROTATE_LEFT,
                hint if self._sections else "Load something first",
                enabled=bool(self._sections),
            ):
                self._reset_view_callback()

        imgui.same_line(0, gap)
        if tool_button(
            "Snapshot",
            icons_fontawesome_6.ICON_FA_CAMERA,
            "Save the 3D view as a PNG file",
        ):
            render_file_dialog(
                title="Save Snapshot",
                name="PNG Files (*.png)",
                extensions="*.png",
                multiselect=False,
                callback=self._snapshot_dialog_closed,
                dialog_type="save",
                file_name="snapshot.png",
                type="viz",
            )
        imgui.same_line(0, gap)
        self._render_background_picker()

        imgui.same_line()
        hide_x = imgui.get_window_width() - _PADDING - TOOL_SIZE
        imgui.set_cursor_pos_x(hide_x)
        if tool_button(
            "Hide panel",
            icons_fontawesome_6.ICON_FA_ANGLES_LEFT,
            "Or press Tab",
        ):
            self.toggle()

    def _render_background_picker(self):
        """Draw the background color button."""
        changed, color, is_open = color_picker(
            label="Background",
            icon=icons_fontawesome_6.ICON_FA_FILL_DRIP,
            selected_color=(
                self._draft_color if self._color_picker_open else self._bg_color
            ),
            tooltip="Change the color behind the 3D view",
            popup_id=self._color_picker_popup_id,
        )
        if is_open and not self._color_picker_open:
            self._draft_color = self._bg_color
        if changed:
            self._draft_color = color
        if self._color_picker_open and not is_open:
            if not colors_equal(self._draft_color, self._bg_color):
                self._update_bg_color(self._draft_color)
            self._draft_color = self._bg_color
        self._color_picker_open = is_open

    def _render_open_menu(self):
        """Draw one menu entry per kind of file."""
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (12.0, 12.0))
        # Menu entries draw their own text, so spaces make room for the icon.
        icon_width = LAYER_ICON_SIZE + 10.0
        room = " " * math.ceil(icon_width / imgui.calc_text_size(" ").x)
        draw_list = imgui.get_window_draw_list()
        icon_top = (imgui.get_text_line_height() - LAYER_ICON_SIZE) * 0.5
        for viz_type, shown_extensions, extensions, kind in _FILE_KINDS:
            label = _GROUP_LABELS[viz_type]
            start = imgui.get_cursor_screen_pos()
            if kind == "shm_coeff":
                self._render_odf_menu(label, room, extensions)
            elif imgui.menu_item(room + label, shown_extensions, False)[0]:
                self._open_files(label, extensions, self._file_dialog_closed, kind)
            draw_layer_icon(draw_list, (start.x, start.y + icon_top), viz_type)
        imgui.pop_style_var()

    def _render_odf_menu(self, label, room, extensions):
        """Draw the ODF submenu, where the SH basis of the files is declared.

        Parameters
        ----------
        label : str
            Menu label.
        room : str
            Spaces that leave room for the icon.
        extensions : str
            Dialog filter.
        """
        if not imgui.begin_menu(room + label):
            return
        current_label = _SH_BASIS_LABELS[SH_BASES.index(self._sh_basis)]
        changed, selected_label = dropdown(
            "Input SH basis", _SH_BASIS_LABELS, current_label, width=220
        )
        if changed:
            self._sh_basis = SH_BASES[_SH_BASIS_LABELS.index(selected_label)]
        imgui.text_disabled("The basis the files were written in.")
        if imgui.menu_item("Select files...", "", False)[0]:
            self._open_files(
                label,
                extensions,
                partial(self._file_dialog_closed, sh_basis=self._sh_basis),
                "shm_coeff",
            )
        imgui.end_menu()

    def _open_files(self, label, extensions, callback, kind):
        """Open the native file dialog for one kind of file.

        Parameters
        ----------
        label : str
            Kind of file, for the dialog title.
        extensions : str
            Dialog filter.
        callback : callable
            Receives the selection.
        kind : str
            Callback convention of :func:`render_file_dialog`.
        """
        self.request_file_dialog = False
        self._is_dialog_open = True
        render_file_dialog(
            title=f"Open {label}",
            name=f"{label} ({extensions})",
            extensions=extensions,
            callback=callback,
            type=kind,
        )

    def _render_welcome(self):
        """Explain over the empty 3D view how to load data."""
        imgui.set_next_window_pos(
            (self._view_center_x(), imgui.get_io().display_size.y * 0.46),
            imgui.Cond_.always,
            (0.5, 0.5),
        )
        imgui.set_next_window_size((420, 0))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (28.0, 24.0))
        imgui.begin("Welcome", None, _OVERLAY_FLAGS)
        imgui.pop_style_var()
        imgui.push_font(None, 21.0)
        imgui.text("Open your data")
        imgui.pop_font()
        imgui.dummy((0, 2))
        if self.accepts_drops:
            message = (
                "Drop files anywhere in this window, or choose what to open. "
                "Dropped NIfTI files open as images."
            )
        else:
            message = "Choose what to open. You can add more files at any time."
        imgui.push_style_color(imgui.Col_.text, THEME["text_muted"])
        imgui.text_wrapped(message)
        imgui.pop_style_color()
        imgui.dummy((0, 8))
        imgui.separator()
        imgui.dummy((0, 6))
        self._render_open_menu()
        imgui.end()

    def _render_drawing_hint(self):
        """Tell how to draw while the camera is paused, and how to stop."""
        imgui.set_next_window_pos(
            (self._view_center_x(), 16.0), imgui.Cond_.always, (0.5, 0.0)
        )
        imgui.push_style_var(imgui.StyleVar_.window_padding, (14.0, 8.0))
        imgui.begin(
            "Drawing ROI",
            None,
            _OVERLAY_FLAGS | imgui.WindowFlags_.always_auto_resize,
        )
        imgui.pop_style_var()
        imgui.align_text_to_frame_padding()
        imgui.text("Hold the left mouse button and outline a region on a slice.")
        imgui.same_line(0, 16)
        done = button("Done", shortcut="Esc", width=88.0)
        if done or _is_shortcut_pressed(imgui.Key.escape):
            self.toggle_roi_drawing()
        imgui.end()

    def _render_slices(self):
        """Draw the axis controls shared by all synchronized layers."""
        if (
            self._slice_controls_callback is None
            or self._slice_position_callback is None
            or self._slice_visibility_callback is None
        ):
            return
        controls = self._slice_controls_callback()
        if controls is None:
            return
        reference_name, values, bounds, visibility = controls
        has_reference = reference_name is not None
        _begin_zone("slices")
        if not has_reference:
            imgui.push_style_color(imgui.Col_.text, THEME["text_muted"])
            imgui.text_wrapped(
                "To move the slices here, turn on Synchronize slices under More "
                "in the settings of a layer."
            )
            imgui.pop_style_color()
            imgui.dummy((0, 2))
        position, new_visibility, faced = slice_controls(
            values if has_reference else (0.0, 0.0, 0.0),
            bounds if has_reference else ((0, 1),) * 3,
            visibility,
            enabled=has_reference,
            can_face=self._face_slice_callback is not None,
            reference=reference_name,
        )
        for axis in range(3):
            if new_visibility[axis] != visibility[axis]:
                self._slice_visibility_callback(axis, new_visibility[axis])
        if position is not None:
            self._slice_position_callback(*position)
        if faced is not None:
            self._face_slice_callback(faced)
        imgui.end_child()

    def _render_layers(self):
        """Draw the layer list, which doubles as the color key of the 3D view."""
        available = imgui.get_content_region_avail().y
        height = min(self._layers_height, available * _LAYERS_SHARE)
        imgui.push_style_var(imgui.StyleVar_.window_padding, (8.0, 8.0))
        imgui.begin_child(
            "layers", (0, height), imgui.ChildFlags_.always_use_window_padding
        )
        imgui.pop_style_var()
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (8.0, 2.0))
        for viz_type, items in self._grouped_sections():
            if viz_type is None:
                for name, row_renderer in items:
                    self._render_layer(name, row_renderer)
                continue
            is_visible = self._group_visible.get(viz_type, True)
            # A heading only helps to handle several layers together.
            is_group = len(items) > 1
            if is_group:
                was_visible = is_visible
                is_open, is_visible = render_group_header(
                    _GROUP_LABELS[viz_type],
                    is_open=self._group_open.get(viz_type, True),
                    is_visible=is_visible,
                    count=len(items),
                )
                self._group_open[viz_type] = is_open
                self._group_visible[viz_type] = is_visible
                if not is_open:
                    if is_visible != was_visible:
                        for _, row_renderer in items:
                            viz = row_renderer.__self__
                            viz.apply_scene_op(
                                viz._set_actor_visible, viz._visible and is_visible
                            )
                    continue
            for name, row_renderer in items:
                if self._render_layer(
                    name, row_renderer, group_visible=is_visible, indent=is_group
                ):
                    self._show_only(name, viz_type)
                    is_visible = True
        imgui.pop_style_var()
        self._layers_height = imgui.get_cursor_pos_y() + 8.0
        imgui.end_child()

    def _render_layer(self, name, row_renderer, **kwargs):
        """Draw one layer of the list and select it when it is clicked.

        Parameters
        ----------
        name : str
            Section name.
        row_renderer : callable
            Row renderer passed to :meth:`add`.
        **kwargs : dict
            Forwarded to ``row_renderer``.

        Returns
        -------
        bool
            True if the hidden group of the layer must be shown.
        """
        imgui.push_id(name)
        is_selected = name == self.selected_section
        is_selected, should_enable_group = row_renderer(is_selected, **kwargs)
        if is_selected:
            self.selected_section = name
            if self._scroll_to_selection:
                imgui.set_scroll_here_y()
                self._scroll_to_selection = False
        imgui.pop_id()
        return should_enable_group

    def _render_settings(self, name):
        """Draw the settings of a layer in the rest of the sidebar.

        Parameters
        ----------
        name : str
            Section name.
        """
        settings_renderer = self._sections[name][1] if name in self._sections else None
        if settings_renderer is None:
            return
        start = imgui.get_cursor_screen_pos()
        imgui.get_window_draw_list().add_line(
            (start.x + _PADDING, start.y),
            (start.x + self.size[0] - _PADDING, start.y),
            imgui.get_color_u32(THEME["border"]),
        )
        # One zone per layer, so that each keeps its own scroll position.
        _begin_zone(f"settings##{name}", height=imgui.get_content_region_avail().y)
        imgui.push_id(name)
        is_removed = settings_renderer()
        imgui.pop_id()
        imgui.end_child()
        if is_removed:
            self.remove(name)
            self.render_callback()

    @property
    def sections(self):
        """Registered layers.

        Returns
        -------
        dict
            ``(row_renderer, settings_renderer, viz_type)`` tuples keyed by name.
        """
        return self._sections

    def _file_dialog_closed(
        self, *, filenames=None, rois=None, peaks=None, shm_coeffs=None, sh_basis=None
    ):
        """Forward dialog results to :attr:`file_dialog_callback` if present.

        Parameters
        ----------
        filenames : list or None, optional
            Selected visualization paths.
        rois : list or None, optional
            Selected ROI paths.
        peaks : list or None, optional
            Selected peak paths.
        shm_coeffs : list or None, optional
            Selected SH coefficient paths.
        sh_basis : str or None, optional
            Input convention captured when the ODF picker opened.
        """
        self._is_dialog_open = False
        if not any((filenames, rois, peaks, shm_coeffs)):
            return
        if self.file_dialog_callback is not None:
            selection = {
                "filenames": filenames,
                "rois": rois,
                "peaks": peaks,
                "shm_coeffs": shm_coeffs,
            }
            if shm_coeffs:
                selection["sh_basis"] = sh_basis
            self.file_dialog_callback(**selection)

    def _update_bg_color(self, new_color):
        """Store the sidebar's background picker color and notify the host scene.

        Parameters
        ----------
        new_color : tuple of float
            RGB triplet in ``[0, 1]``.
        """
        self._bg_color = new_color
        if self.bg_color_callback is not None:
            self.bg_color_callback(new_color)

    def _snapshot_dialog_closed(self, *, filenames=None, rois=None, shm_coeffs=None):
        """Forward snapshot path to :attr:`snapshot_callback` when selected.

        Parameters
        ----------
        filenames : list, str, or None, optional
            Selected save target path(s) from the dialog.
        rois : list or None, optional
            Unused; kept for callback signature compatibility.
        shm_coeffs : list or None, optional
            Unused; kept for callback signature compatibility.
        """
        if self.snapshot_callback is None or filenames is None:
            return
        if isinstance(filenames, str):
            snapshot_path = filenames
        elif len(filenames) > 0:
            snapshot_path = filenames[0]
        else:
            return
        self.snapshot_callback(snapshot_path)

    def show_error(self, messages):
        """Queue lines for the modal error dialog.

        Parameters
        ----------
        messages : list of str
            Lines added to those the dialog already holds.
        """
        self._error_messages.extend(messages)

    def update_loader(self, *, show, message=None):
        """Toggle the modal loading overlay.

        Parameters
        ----------
        show : bool
            When True, ensure the loading popup is opened.
        message : str, optional
            User-facing status string.
        """
        self._show_loader = show
        if message is not None:
            self._loading_message = message
