"""Reusable ImGui controls styled for the Skyline sidebar."""

from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from dipy.utils.logging import logger
from dipy.utils.optpkg import optional_package
from dipy.viz.skyline.UI.theme import AXIS_COLORS, FONT_SIZE_SMALL, THEME

imgui_bundle, has_imgui, _ = optional_package("imgui_bundle", min_version="1.93.0")
if has_imgui:
    imgui = imgui_bundle.imgui
    icons_fontawesome_6 = imgui_bundle.icons_fontawesome_6
    imspinner = imgui_bundle.imspinner
    pfd = imgui_bundle.portable_file_dialogs


ROW_HEIGHT = 28.0
TOOL_SIZE = 32.0
LABEL_WIDTH = 104.0
VALUE_WIDTH = 56.0
THUMB_RADIUS = 6.0
SLICE_NAMES = (("X", "Sagittal"), ("Y", "Coronal"), ("Z", "Axial"))
LAYER_ICON_SIZE = 18.0
# What each kind of layer is called when hovering its icon.
LAYER_NAMES = {
    "image": "Image",
    "tractography": "Tractogram",
    "peak": "Peaks",
    "sh_glyph": "ODFs",
    "roi": "ROI",
    "surface": "Surface",
}

_NUMERIC_INPUT_EDITING = {}

_NUMERIC_INPUT_DRAFT = {}
_LAST_DIR = Path("~").expanduser() / ".dipy"


def _ensure_last_dir():
    """Return a valid directory for native file dialogs.

    Ensures ``_LAST_DIR`` points to an existing directory. If the path points to
    a file, its parent directory is used. If directory creation fails, falls
    back to the user home directory.

    Returns
    -------
    pathlib.Path
        Existing directory to use as dialog start location.
    """

    global _LAST_DIR

    try:
        if _LAST_DIR.is_file():
            _LAST_DIR = _LAST_DIR.parent
        _LAST_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.warning(
            f"Could not initialize skyline dialog directory at {_LAST_DIR}: {exc}"
        )
        _LAST_DIR = Path.home()

    return _LAST_DIR


def _set_last_dir(path):
    """Update ``_LAST_DIR`` using a selected file path.

    Parameters
    ----------
    path : str or pathlib.Path
        Selected file path returned by the file dialog.
    """
    global _LAST_DIR
    _LAST_DIR = Path(path).parent


def colors_equal(color_a, color_b):
    """Return True when two RGB-like values represent the same color.

    This function ignores the alpha channel.

    Parameters
    ----------
    color_a : tuple
        First color to compare.
    color_b : tuple
        Second color to compare.

    Returns
    -------
    bool
        True when the two colors are equal, False otherwise.
    """
    if isinstance(color_a, str) and isinstance(color_b, str):
        return color_a == color_b
    elif isinstance(color_a, str) or isinstance(color_b, str):
        return False

    color_a_arr = np.asarray(color_a)
    color_b_arr = np.asarray(color_b)
    if color_a_arr.ndim != 1 or color_b_arr.ndim != 1:
        return False

    return np.array_equal(color_a_arr[:3], color_b_arr[:3])


def normalize_picker_color(color, *, fallback=(1.0, 0.0, 0.0)):
    """Return an RGB tuple suitable for ImGui color picker widgets.

    Parameters
    ----------
    color : tuple
        Color to normalize.
    fallback : tuple, optional
        Fallback color to return if the input color is not valid.

    Returns
    -------
    tuple
        An RGB tuple suitable for ImGui color picker widgets.
    """
    if isinstance(color, str):
        return fallback

    color_arr = np.asarray(color)
    if color_arr.ndim != 1 or color_arr.size < 3:
        return fallback

    return tuple(float(channel) for channel in color_arr[:3])


def render_file_dialog(
    *,
    title="Select File(s)",
    name="All File(s)",
    extensions="*.*",
    multiselect=True,
    callback=None,
    dialog_type="open",
    file_name="save_file",
    type="viz",
):
    """Open a native file dialog and forward the result to ``callback``.

    Parameters
    ----------
    title : str, optional
        Dialog window title.
    name : str, optional
        Filter label shown in the dialog.
    extensions : str, optional
        Extension filter string (platform-specific, e.g. ``"*.nii *.gz"``).
    multiselect : bool, optional
        Allow multiple paths when ``dialog_type`` is ``"open"``.
    callback : callable or None, optional
        Invoked with keyword arguments matching the selected ``type``, or with
        ``None`` when the dialog is cancelled (BUAN branch uses a single argument).
    dialog_type : {"open", "save"}, optional
        Whether to pick existing files or choose a save location.
    file_name : str, optional
        Default file name for save dialogs.
    type : str, optional
        Callback convention: ``"viz"`` (``filenames=``), ``"roi"`` (``rois=``),
        ``"peak"`` (``peaks=``), ``"shm_coeff"`` (``shm_coeffs=``), or
        ``"buan_pvals"`` (raw list/None).
    """
    dialog_dir = _ensure_last_dir()
    if dialog_type == "open":
        dialog = pfd.open_file(
            title,
            str(dialog_dir),
            [name, extensions],
            pfd.opt.multiselect if multiselect else pfd.opt.none,
        )
    elif dialog_type == "save":
        dialog = pfd.save_file(
            title,
            str(dialog_dir / file_name),
            [name, extensions],
        )
    if dialog.result():
        selected_files = dialog.result()
        if callback is not None:
            if type == "viz":
                callback(filenames=selected_files)
            elif type == "roi":
                callback(rois=selected_files)
            elif type == "peak":
                callback(peaks=selected_files)
            elif type == "shm_coeff":
                callback(shm_coeffs=selected_files)
            elif type == "buan_pvals":
                callback(selected_files)
        _set_last_dir(selected_files[0])
    if not dialog.result() and dialog.kill() and callback is not None:
        if type == "buan_pvals":
            callback(None)
        else:
            callback(filenames=None, rois=None, shm_coeffs=None)


def _color(name, *, alpha=None):
    """Return a theme color as a packed ImGui color.

    Parameters
    ----------
    name : str
        Key of ``THEME``.
    alpha : float, optional
        Replacement alpha.

    Returns
    -------
    int
        Packed color, faded inside ``imgui.begin_disabled``.
    """
    color = THEME[name]
    return imgui.get_color_u32(color if alpha is None else (*color[:3], alpha))


@lru_cache(maxsize=512)
def _ellipsize(text, width, font_size):
    """Shorten ``text`` in its middle so that it fits in ``width``.

    File names differ mostly at their start and end, so both are kept.

    Parameters
    ----------
    text : str
        Text to fit.
    width : int
        Available width in pixels.
    font_size : float
        Current font size; only part of the cache key.

    Returns
    -------
    str
        ``text`` unchanged when it fits.
    """
    if imgui.calc_text_size(text).x <= width:
        return text
    low, high = 0, len(text)
    while low < high:
        kept = (low + high + 1) // 2
        candidate = f"{text[: kept - kept // 2]}...{text[len(text) - kept // 2 :]}"
        if imgui.calc_text_size(candidate).x <= width:
            low = kept
        else:
            high = kept - 1
    return f"{text[: low - low // 2]}...{text[len(text) - low // 2 :]}"


def fit_text(text, width):
    """Shorten ``text`` to ``width`` pixels in the current font.

    Parameters
    ----------
    text : str
        Text to fit.
    width : float
        Available width in pixels.

    Returns
    -------
    str
        ``text``, with its middle replaced by an ellipsis when it is too long.
    """
    return _ellipsize(text, int(width), imgui.get_font_size())


def _draw_text(x, top, height, text, color):
    """Draw text vertically centered in a row.

    Parameters
    ----------
    x, top : float
        Left and top of the row in screen pixels.
    height : float
        Row height.
    text : str
        Text to draw.
    color : int
        Packed color.
    """
    y = round(top + (height - imgui.get_text_line_height()) * 0.5)
    imgui.get_window_draw_list().add_text((round(x), y), color, text)


def _row_label(label):
    """Draw the label of a control and move the cursor to the control column.

    Parameters
    ----------
    label : str
        Label; the part after ``##`` is hidden, and a hidden label takes no space.
    """
    visible_label = label.split("##", 1)[0]
    if not visible_label:
        return
    start = imgui.get_cursor_screen_pos()
    _draw_text(
        start.x,
        start.y,
        ROW_HEIGHT,
        fit_text(visible_label, LABEL_WIDTH - 8),
        _color("text_muted"),
    )
    imgui.set_cursor_screen_pos((start.x + LABEL_WIDTH, start.y))


def draw_swatch(draw_list, pos, size, colors, *, rounding=3.0, alpha=1.0):
    """Draw a color key: one color, or several side by side.

    Parameters
    ----------
    draw_list : imgui.ImDrawList
        Target draw list.
    pos, size : tuple of float
        Top-left corner and size in pixels.
    colors : sequence of tuple of float
        RGB colors in ``[0, 1]``, drawn as equal vertical strips.
    rounding : float, optional
        Corner radius.
    alpha : float, optional
        Opacity of the colors.
    """
    x, y = pos
    width, height = size
    count = len(colors)
    for index, color in enumerate(colors):
        if count == 1:
            corners = imgui.ImDrawFlags_.round_all
        elif index == 0:
            corners = imgui.ImDrawFlags_.round_left
        elif index == count - 1:
            corners = imgui.ImDrawFlags_.round_right
        else:
            corners = imgui.ImDrawFlags_.round_none
        rgba = (float(color[0]), float(color[1]), float(color[2]), alpha)
        draw_list.add_rect_filled(
            (x + width * index / count, y),
            (x + width * (index + 1) / count, y + height),
            imgui.get_color_u32(rgba),
            rounding,
            corners,
        )
    draw_list.add_rect(
        (x, y), (x + width, y + height), _color("track"), rounding, thickness=1.0
    )


def _icon_shapes():
    """Compute the outlines of the layer icons that are not fonts or boxes.

    Returns
    -------
    dict
        Lists of points relative to the center of the icon, in clockwise order
        for the filled shapes, as ImGui needs to smooth their edges.
    """
    along = np.linspace(-1.0, 1.0, 24)
    wave = -2.4 * np.sin(np.pi * 0.5 * along)
    strands = [np.c_[7.8 * along, wave + shift] for shift in (-4.6, 0.0, 4.6)]

    sticks = []
    for angle in np.radians([-30.0, 90.0, 30.0]):
        end = 7.4 * np.array([np.cos(angle), np.sin(angle)])
        sticks.append([-end, end])

    lobes = []
    around = np.linspace(-np.pi / 2, np.pi / 2, 30)[1:-1]
    for direction, length in ((-30.0, 8.6), (60.0, 6.6)):
        radius = length * np.cos(around) ** 3
        lobes.append(
            [
                radius[:, None] * np.c_[np.cos(angles), np.sin(angles)]
                for angles in (
                    around + np.radians(direction),
                    around + np.radians(direction + 180.0),
                )
            ]
        )

    around = np.linspace(0.0, 2 * np.pi, 40, endpoint=False)
    radius = 6.7 + 0.9 * np.sin(2 * around + 0.6) + 0.6 * np.sin(3 * around)
    region = radius[:, None] * np.c_[1.05 * np.cos(around), np.sin(around)]
    return {"strands": strands, "sticks": sticks, "lobes": lobes, "region": region}


_ICON_SHAPES = _icon_shapes()


def _icon_color(color):
    """Soften a scene color, so that pure hues do not glare in the layer list.

    Parameters
    ----------
    color : tuple of float
        RGB color in ``[0, 1]``.

    Returns
    -------
    tuple of float
        RGB color of the same hue, light enough to stand out on the panel.
    """
    channels = [float(channel) for channel in color[:3]]
    lift = max(0.0, 0.45 - max(channels))
    channels = [channel + lift for channel in channels]
    high = max(channels)
    saturation = (high - min(channels)) / high
    keep = min(1.0, 0.62 / saturation) if saturation else 1.0
    scale = min(1.0, 0.92 / high)
    return tuple(scale * (high - keep * (high - channel)) for channel in channels)


def draw_layer_icon(draw_list, pos, kind, *, colors=None, alpha=1.0):
    """Draw the icon of a kind of layer in the colors of the layer.

    Parameters
    ----------
    draw_list : imgui.ImDrawList
        Target draw list.
    pos : tuple of float
        Top-left corner; the icon is ``LAYER_ICON_SIZE`` wide and high.
    kind : str
        One of the keys of ``LAYER_NAMES``. Other kinds get a plain color key.
    colors : sequence of tuple of float, optional
        RGB colors of the layer in ``[0, 1]``; muted text color by default. They
        are softened, except the colormap of images.
    alpha : float, optional
        Opacity of the icon.
    """
    colors = colors or (THEME["text_muted"][:3],)
    x, y = pos
    center = np.array(pos) + LAYER_ICON_SIZE * 0.5

    def place(points):
        return [tuple(point) for point in (center + points).tolist()]

    def pick(*, index=0, opacity=1.0):
        # Three marks sample the whole range of a longer list of colors.
        color = _icon_color(colors[index * (len(colors) - 1) // 2])
        return imgui.get_color_u32((*color, opacity * alpha))

    def stroke(points, color, thickness):
        points = place(points)
        draw_list.add_polyline(points, color, thickness, 0)
        for end in (points[0], points[-1]):
            draw_list.add_circle_filled(end, thickness * 0.5, color, 12)

    if kind == "image":
        # A framed picture, with its sun and mountains cut out of the colormap.
        left, top, width, height = x + 2.0, y + 3.5, 14.0, 11.0
        shades = [
            imgui.get_color_u32((*(float(c) for c in color[:3]), alpha))
            for color in (colors if len(colors) > 1 else (*colors, *colors))
        ]
        step = width / (len(shades) - 1)
        for index, (start, end) in enumerate(zip(shades, shades[1:])):
            draw_list.add_rect_filled_multi_color(
                (left + step * index, top),
                (left + step * (index + 1), top + height),
                start,
                end,
                end,
                start,
            )
        cut = imgui.get_color_u32((*THEME["surface"][:3], 1.0))
        peaks = ((-5.8, 4.3), (-2.0, -1.2), (0.8, 2.4), (2.4, 0.6), (5.8, 4.3))
        draw_list.add_concave_poly_filled(place(peaks), cut)
        draw_list.add_circle_filled((x + 12.7, y + 6.6), 1.4, cut)
        frame = imgui.get_color_u32((*THEME["text_muted"][:3], alpha))
        draw_list.add_rect(
            (left - 1.0, top - 1.0),
            (left + width + 1.0, top + height + 1.0),
            frame,
            3.0,
            thickness=1.5,
        )
    elif kind == "surface":
        glyph = icons_fontawesome_6.ICON_FA_BRAIN
        imgui.push_font(None, LAYER_ICON_SIZE - 1.5)
        size = imgui.calc_text_size(glyph)
        # Font icons sit slightly above the middle of their line.
        corner = (center[0] - size.x * 0.5, center[1] - size.y * 0.5 + 0.5)
        draw_list.add_text(corner, pick(), glyph)
        imgui.pop_font()
    elif kind == "tractography":
        for index, strand in enumerate(_ICON_SHAPES["strands"]):
            stroke(strand, pick(index=index), 1.6)
    elif kind == "peak":
        for index, stick in enumerate(_ICON_SHAPES["sticks"]):
            stroke(stick, pick(index=index), 1.9)
    elif kind == "sh_glyph":
        for index, pair in zip((0, 2), _ICON_SHAPES["lobes"]):
            for lobe in pair:
                draw_list.add_concave_poly_filled(place(lobe), pick(index=index))
    elif kind == "roi":
        region = place(_ICON_SHAPES["region"])
        draw_list.add_concave_poly_filled(region, pick(opacity=0.28))
        draw_list.add_polyline(region, pick(), 1.6, imgui.ImDrawFlags_.closed)
    else:
        draw_swatch(
            draw_list, (x, y + 3.0), (LAYER_ICON_SIZE, 12.0), colors, alpha=alpha
        )


def button(
    label,
    *,
    icon=None,
    swatch=None,
    shortcut=None,
    width=0,
    height=ROW_HEIGHT,
    primary=False,
    flat=False,
    active=False,
    enabled=True,
    tooltip=None,
):
    """Draw a push button.

    Parameters
    ----------
    label : str
        Button text; the part after ``##`` is hidden.
    icon : str, optional
        Icon glyph drawn before the text.
    swatch : sequence of tuple of float, optional
        Colors drawn before the text instead of an icon.
    shortcut : str, optional
        Keyboard shortcut shown at the right end.
    width : float, optional
        Width in pixels; 0 fits the content.
    height : float, optional
        Height in pixels.
    primary : bool, optional
        Fill the button with the accent color.
    flat : bool, optional
        Draw the background only while the button is hovered.
    active : bool, optional
        Show the button as switched on.
    enabled : bool, optional
        Whether the button reacts.
    tooltip : str, optional
        Text shown on hover, also while disabled.

    Returns
    -------
    bool
        True on the frame the button is released.
    """
    text = label.split("##", 1)[0]
    text_width = imgui.calc_text_size(text).x if text else 0.0
    lead_width = 0.0
    if swatch is not None:
        lead_width = 18.0
    elif icon is not None:
        lead_width = imgui.calc_text_size(icon).x
    gap = 6.0 if lead_width and text else 0.0
    content_width = lead_width + gap + text_width
    if width <= 0:
        width = content_width + 20.0

    imgui.begin_disabled(not enabled)
    clicked = imgui.invisible_button(label, (width, height))
    hovered = imgui.is_item_hovered()
    start = imgui.get_item_rect_min()
    end = imgui.get_item_rect_max()
    draw_list = imgui.get_window_draw_list()

    if primary:
        background = _color("accent", alpha=0.85 if hovered else 1.0)
        foreground = _color("on_accent")
    else:
        background = _color("control_hover" if hovered else "control")
        foreground = _color("accent" if active else "text")
    if hovered or not flat:
        draw_list.add_rect_filled(start, end, background, 6.0)
    if active:
        draw_list.add_rect(start, end, _color("accent"), 6.0, thickness=1.0)

    if shortcut is None:
        x = start.x + (width - content_width) * 0.5
    else:
        x = start.x + 10.0
        _draw_text(
            end.x - 10.0 - imgui.calc_text_size(shortcut).x,
            start.y,
            height,
            shortcut,
            _color("text_muted"),
        )
    if swatch is not None:
        draw_swatch(draw_list, (x, start.y + (height - 12.0) * 0.5), (18, 12), swatch)
    elif icon is not None:
        _draw_text(x, start.y, height, icon, foreground)
    _draw_text(x + lead_width + gap, start.y, height, text, foreground)
    imgui.end_disabled()

    if tooltip and imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
        imgui.set_tooltip(tooltip)
    return clicked


def tool_button(name, icon, hint, *, active=False, enabled=True):
    """Draw a square button of the toolbar.

    Parameters
    ----------
    name : str
        Name of the tool, shown on hover since the button only has an icon.
    icon : str
        Icon glyph.
    hint : str
        What the tool does, or why it is disabled; shown below the name.
    active : bool, optional
        Whether the tool is switched on.
    enabled : bool, optional
        Whether the tool can be used.

    Returns
    -------
    bool
        True on the frame the button is released.
    """
    clicked = button(
        f"##{name}",
        icon=icon,
        width=TOOL_SIZE,
        height=TOOL_SIZE,
        flat=True,
        active=active,
        enabled=enabled,
    )
    if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled):
        # Below the row, so that it never covers the next tools.
        rect_min = imgui.get_item_rect_min()
        imgui.set_next_window_pos((rect_min.x, rect_min.y + TOOL_SIZE + 6.0))
        imgui.set_tooltip(f"{name}\n{hint}")
    return clicked


def icon_button(item_id, icon, tooltip):
    """Draw a square button holding only an icon.

    Parameters
    ----------
    item_id : str
        ImGui identifier.
    icon : str
        Icon glyph.
    tooltip : str
        Name of the action, shown on hover.

    Returns
    -------
    bool
        True on the frame the button is pressed.
    """
    imgui.invisible_button(item_id, (ROW_HEIGHT, ROW_HEIGHT))
    hovered = imgui.is_item_hovered()
    start = imgui.get_item_rect_min()
    if hovered:
        imgui.get_window_draw_list().add_rect_filled(
            start, imgui.get_item_rect_max(), _color("control_hover"), 6.0
        )
        imgui.set_tooltip(tooltip)
    _draw_text(
        start.x + (ROW_HEIGHT - imgui.calc_text_size(icon).x) * 0.5,
        start.y,
        ROW_HEIGHT,
        icon,
        _color("text" if hovered else "text_muted"),
    )
    return imgui.is_item_clicked()


def visibility_button(item_id, visible, *, name="layer"):
    """Draw the eye that shows or hides something in the 3D view.

    Parameters
    ----------
    item_id : str
        ImGui identifier.
    visible : bool
        Current visibility.
    name : str, optional
        What is shown or hidden, for the tooltip.

    Returns
    -------
    bool
        Updated visibility.
    """
    icon = (
        icons_fontawesome_6.ICON_FA_EYE
        if visible
        else icons_fontawesome_6.ICON_FA_EYE_SLASH
    )
    tooltip = f"Hide {name}" if visible else f"Show {name}"
    if icon_button(item_id, icon, tooltip):
        return not visible
    return visible


def open_confirmation_dialog(
    title,
    message,
    *,
    okay_text="Okay",
    cancel_text="Cancel",
):
    """Drive a modal confirmation popup for the current frame.

    Parameters
    ----------
    title : str
        Popup identifier; must be stable across frames.
    message : str
        Body text shown inside the modal.
    okay_text : str, optional
        Label for the confirm button.
    cancel_text : str or None, optional
        Label for the dismiss button; None shows only the confirm button.

    Returns
    -------
    str
        One of ``"open"``, ``"already_open"``, ``"okay"``, or ``"cancel"`` depending
        on popup and button state for this frame.
    """
    state = "open" if not imgui.is_popup_open(title) else "already_open"
    opened, _ = imgui.begin_popup_modal(
        title,
        None,
        imgui.WindowFlags_.no_resize | imgui.WindowFlags_.always_auto_resize,
    )
    if not opened:
        return state

    imgui.text(message)
    imgui.dummy((0, 4))
    padding = imgui.get_style().frame_padding.x * 2.0
    button_width = max(88.0, imgui.calc_text_size(okay_text).x + padding)
    buttons_width = button_width
    if cancel_text is not None:
        cancel_width = max(88.0, imgui.calc_text_size(cancel_text).x + padding)
        buttons_width += cancel_width + 8.0
    imgui.set_cursor_pos_x((imgui.get_window_width() - buttons_width) * 0.5)
    imgui.push_style_color(imgui.Col_.button, THEME["accent"])
    imgui.push_style_color(imgui.Col_.button_hovered, THEME["accent"])
    imgui.push_style_color(imgui.Col_.button_active, THEME["accent"])
    imgui.push_style_color(imgui.Col_.text, THEME["on_accent"])
    if imgui.button(okay_text, (button_width, 0)):
        state = "okay"
        imgui.close_current_popup()
    imgui.pop_style_color(4)
    if cancel_text is not None:
        imgui.same_line(0, 8)
        if imgui.button(cancel_text, (cancel_width, 0)):
            state = "cancel"
            imgui.close_current_popup()
    imgui.end_popup()
    return state


def loading(title, message, show):
    """Show or hide a centered modal loading indicator.

    Parameters
    ----------
    title : str
        ImGui popup id used for the overlay modal.
    message : str
        Status line shown under the spinner.
    show : bool
        When False the modal is closed on the next draw.
    """
    text_width = imgui.calc_text_size(message).x
    spinner_radius = 14.0
    min_width = max(text_width, spinner_radius * 2) + 48.0

    flags = (
        imgui.WindowFlags_.no_title_bar
        | imgui.WindowFlags_.no_resize
        | imgui.WindowFlags_.always_auto_resize
    )
    imgui.set_next_window_size_constraints(
        (min_width, 0),
        (float("inf"), float("inf")),
    )
    opened, _ = imgui.begin_popup_modal(title, None, flags)
    if not opened:
        return

    window_width = imgui.get_window_width()
    imgui.dummy((0, 4))
    imgui.set_cursor_pos_x((window_width - spinner_radius * 2) * 0.5)
    imspinner.spinner_arc_rotation(
        "spinner_id", spinner_radius, 3.0, imgui.ImColor(THEME["accent"])
    )
    imgui.dummy((0, 4))
    imgui.set_cursor_pos_x((window_width - text_width) * 0.5)
    imgui.text(message)
    if not show:
        imgui.close_current_popup()
    imgui.end_popup()


def warning_message(message):
    """Draw a warning icon followed by a message.

    Parameters
    ----------
    message : str
        Warning to display on the current ImGui line.
    """
    imgui.text_colored(
        THEME["accent"], icons_fontawesome_6.ICON_FA_TRIANGLE_EXCLAMATION
    )
    imgui.same_line(0, 6)
    imgui.text(message)


def color_picker(
    *,
    label="",
    text=None,
    icon=None,
    selected_color=(0, 0, 0),
    swatch=None,
    tooltip="Pick color",
    popup_id="color_picker_popup",
):
    """Draw a button showing a color that opens a color picker.

    Parameters
    ----------
    label : str, optional
        Row label drawn before the button.
    text : str, optional
        Button text. If None, the hexadecimal code of the color.
    icon : str, optional
        Icon glyph. When given, a toolbar button named ``label`` is drawn instead
        of a row.
    selected_color : tuple, optional
        Previously selected color.
    swatch : sequence of tuple of float, optional
        Colors shown on the button when they are not the single
        ``selected_color``.
    tooltip : str, optional
        Tooltip to show when hovering the button.
    popup_id : str, optional
        Stable popup identifier for this color picker instance.

    Returns
    -------
    tuple
        A tuple containing the changed state, the color, and the open state.
        ``changed`` is True if the user edited the color this frame,
        ``color`` contains RGB values in ``[0, 1]`` after any edit, and
        ``is_open`` is True when the color picker popup is currently open.
    """
    changed = False
    color = selected_color
    is_open = False
    if icon is not None:
        clicked = tool_button(label, icon, tooltip)
    else:
        _row_label(label)
        if text is None:
            channels = [round(float(channel) * 255) for channel in selected_color[:3]]
            text = "#{:02X}{:02X}{:02X}".format(*channels)
        clicked = button(
            f"{text}##{popup_id}", swatch=swatch or [selected_color], tooltip=tooltip
        )
    if clicked:
        imgui.open_popup(popup_id)
    if imgui.begin_popup(popup_id):
        is_open = True
        changed, color = imgui.color_picker3(
            "",
            imgui.ImVec4(selected_color[0], selected_color[1], selected_color[2], 1.0),
            imgui.ColorEditFlags_.no_side_preview,
        )
        color = np.array([color[0], color[1], color[2]])
        imgui.end_popup()

    return changed, color, is_open


def downloader(
    label,
    callback,
    *,
    extension="*.*",
    type="viz",
    file_name="save.txt",
    enabled=True,
    tooltip=None,
    width=0,
):
    """Draw a button that opens a save dialog.

    Parameters
    ----------
    label : str
        Text to display on the button.
    callback : function
        Function to call when the button is clicked. Should return the content to
        be saved.
    extension : str, optional
        File extension for the saved file.
    type : str, optional
        Type of file being downloaded, used to determine callback behavior.

        - "viz": Visualization files
        - "roi": Region of Interest files
        - "shm_coeff": Spherical Harmonics Coefficients files
        - "buan_colors": BUAN color mapping files
    file_name : str, optional
        File name suggested in the save dialog.
    enabled : bool, optional
        Whether there is something to save.
    tooltip : str, optional
        Text shown on hover.
    width : float, optional
        Button width in pixels; 0 fits the content.
    """
    if button(
        label,
        icon=icons_fontawesome_6.ICON_FA_DOWNLOAD,
        enabled=enabled,
        tooltip=tooltip,
        width=width,
    ):
        render_file_dialog(
            title=label,
            name=f"{label} ({extension})",
            extensions=extension,
            multiselect=False,
            callback=callback,
            dialog_type="save",
            file_name=file_name,
            type=type,
        )


def uploader(
    label,
    callback,
    *,
    extension="*.*",
    multiselect=False,
    selected=False,
    type="viz",
    width=0,
):
    """Draw a button that opens a file selection dialog.

    Parameters
    ----------
    label : str
        Text to display on the button.
    callback : function
        Function to call with the selected file(s) when the button is clicked.
    extension : str, optional
        File extension filter for the file dialog.
    multiselect : bool, optional
        Whether to allow selecting multiple files.
    selected : bool or str, optional
        Name of the loaded file, shown instead of ``label``.
    type : str, optional
        Type of file being uploaded, used to determine callback behavior.

        - "viz": Visualization files
        - "roi": Region of Interest files
        - "shm_coeff": Spherical Harmonics Coefficients files
        - "buan_colors": BUAN color mapping files
    width : float, optional
        Button width in pixels; 0 fits the content.
    """
    text = label
    if selected:
        text = fit_text(str(selected), width - 48.0) if width > 0 else str(selected)
    if button(
        f"{text}##{label}",
        icon=icons_fontawesome_6.ICON_FA_UPLOAD,
        active=bool(selected),
        tooltip=str(selected) if selected else None,
        width=width,
    ):
        render_file_dialog(
            title=f"Select {label}",
            name=f"{label} ({extension})",
            extensions=extension,
            multiselect=multiselect,
            callback=callback,
            type=type,
        )


def toggle_button(value, *, label=""):
    """Draw a switch, with an optional label that is clickable too.

    Parameters
    ----------
    value : bool
        Current state of the toggle.
    label : str
        Text at the left end of the row; the switch is then at its right end.

    Returns
    -------
    tuple
        The tuple of the state (changed, value).
    """
    track_width, track_height = 32.0, 18.0
    row_width = imgui.get_content_region_avail().x if label else track_width
    imgui.invisible_button(f"##toggle_{label}", (row_width, ROW_HEIGHT))
    hovered = imgui.is_item_hovered()
    changed = imgui.is_item_clicked()
    if changed:
        value = not value

    start = imgui.get_item_rect_min()
    end = imgui.get_item_rect_max()
    if label:
        _draw_text(start.x, start.y, ROW_HEIGHT, label, _color("text_muted"))
    draw_list = imgui.get_window_draw_list()
    left = end.x - track_width
    top = start.y + (ROW_HEIGHT - track_height) * 0.5
    radius = track_height * 0.5
    track_color = "accent" if value else ("control_hover" if hovered else "control")
    draw_list.add_rect_filled(
        (left, top), (end.x, top + track_height), _color(track_color), radius
    )
    if not value:
        draw_list.add_rect(
            (left, top),
            (end.x, top + track_height),
            _color("track"),
            radius,
            thickness=1.0,
        )
    knob_x = end.x - radius if value else left + radius
    draw_list.add_circle_filled(
        (knob_x, top + radius),
        radius - 4.0,
        _color("on_accent" if value else "text"),
    )
    return changed, value


def disclosure(label, is_open):
    """Draw the heading that shows or hides the controls below it.

    Parameters
    ----------
    label : str
        Heading.
    is_open : bool
        Whether the controls are shown.

    Returns
    -------
    bool
        Updated state.
    """
    width = imgui.get_content_region_avail().x
    imgui.invisible_button(f"##disclosure_{label}", (width, ROW_HEIGHT))
    if imgui.is_item_clicked():
        is_open = not is_open
    start = imgui.get_item_rect_min()
    color = _color("text" if imgui.is_item_hovered() else "text_muted")
    icon = (
        icons_fontawesome_6.ICON_FA_CHEVRON_DOWN
        if is_open
        else icons_fontawesome_6.ICON_FA_CHEVRON_RIGHT
    )
    _draw_text(start.x, start.y, ROW_HEIGHT, label, color)
    text_width = imgui.calc_text_size(label).x
    imgui.push_font(None, 10.0)
    _draw_text(start.x + text_width + 8.0, start.y, ROW_HEIGHT, icon, color)
    imgui.pop_font()
    return is_open


def render_group_header(label, *, is_open=True, is_visible=True, count=1):
    """Draw the heading of a group of layers.

    Parameters
    ----------
    label : str
        Group name.
    is_open : bool, optional
        Whether the group is expanded.
    is_visible : bool, optional
        Whether the group is shown in the 3D view.
    count : int, optional
        Number of layers in the group.

    Returns
    -------
    is_open : bool
        Updated expanded state.
    is_visible : bool
        Updated visibility.
    """
    imgui.push_id(label)
    row_width = imgui.get_content_region_avail().x
    imgui.invisible_button("group", (row_width - ROW_HEIGHT - 8.0, ROW_HEIGHT))
    if imgui.is_item_clicked():
        is_open = not is_open
    start = imgui.get_item_rect_min()
    color = _color("text" if imgui.is_item_hovered() else "text_muted")
    icon = (
        icons_fontawesome_6.ICON_FA_CHEVRON_DOWN
        if is_open
        else icons_fontawesome_6.ICON_FA_CHEVRON_RIGHT
    )
    imgui.push_font(None, 10.0)
    _draw_text(start.x + 8.0, start.y, ROW_HEIGHT, icon, color)
    imgui.pop_font()
    imgui.push_font(None, FONT_SIZE_SMALL)
    text = label if is_open else f"{label} ({count})"
    _draw_text(start.x + 24.0, start.y, ROW_HEIGHT, text, color)
    imgui.pop_font()
    imgui.same_line(0, 0)
    is_visible = visibility_button("group_eye", is_visible, name=f"all {label}")
    imgui.pop_id()
    return is_open, is_visible


def render_layer_row(
    label,
    *,
    kind=None,
    is_selected=False,
    is_visible=True,
    swatch=None,
    indent=False,
):
    """Draw one layer of the layer list.

    Parameters
    ----------
    label : str
        Layer name.
    kind : str, optional
        Kind of layer, one of the keys of ``LAYER_NAMES``, for its icon.
    is_selected : bool, optional
        Whether the settings of this layer are shown.
    is_visible : bool, optional
        Whether the layer is shown in the 3D view.
    swatch : sequence of tuple of float, optional
        Colors the layer has in the 3D view.
    indent : bool, optional
        Whether the layer is below a group heading.

    Returns
    -------
    is_visible : bool
        Updated visibility.
    is_clicked : bool
        True on the frame the row, except its eye, is pressed.
    """
    imgui.push_id(label)
    row_width = imgui.get_content_region_avail().x
    label_width = row_width - ROW_HEIGHT - 8.0
    imgui.invisible_button("layer", (label_width, ROW_HEIGHT))
    is_clicked = imgui.is_item_clicked()
    hovered = imgui.is_item_hovered()
    start = imgui.get_item_rect_min()
    draw_list = imgui.get_window_draw_list()
    if is_selected or hovered:
        draw_list.add_rect_filled(
            start,
            (start.x + row_width, start.y + ROW_HEIGHT),
            _color("selection" if is_selected else "control"),
            6.0,
        )
    x = start.x + (24.0 if indent else 8.0)
    draw_layer_icon(
        draw_list,
        (x, start.y + (ROW_HEIGHT - LAYER_ICON_SIZE) * 0.5),
        kind,
        colors=swatch,
        alpha=1.0 if is_visible else 0.4,
    )
    text_x = x + LAYER_ICON_SIZE + 10.0
    text = fit_text(label, start.x + label_width - text_x)
    if hovered:
        if kind in LAYER_NAMES and imgui.get_mouse_pos().x < text_x:
            imgui.set_tooltip(LAYER_NAMES[kind])
        elif text != label:
            imgui.set_tooltip(label)
    _draw_text(
        text_x,
        start.y,
        ROW_HEIGHT,
        text,
        _color("text" if is_visible else "text_muted"),
    )
    imgui.same_line(0, 0)
    is_visible = visibility_button("eye", is_visible)
    imgui.pop_id()
    return is_visible, is_clicked


def create_numeric_input(
    label,
    value,
    *,
    value_type="int",
    step=1,
    format="%.3f",
    width=106,
    height=ROW_HEIGHT,
):
    """Render a themed numeric spinner with editable value field.

    Parameters
    ----------
    label : str
        Label rendered to the left. Use ``##id`` to hide visible text.
    value : int or float
        Current numeric value.
    value_type : {"int", "float"}, optional
        Numeric type enforced for the value.
    step : int or float, optional
        Increment/decrement amount used by spinner clicks.
    format : str, optional
        Display format used for floating-point values.
    width : int, optional
        Width of the input box in pixels.
    height : int, optional
        Height of the input box in pixels.

    Returns
    -------
    tuple(bool, int or float)
        Whether the value changed and the resulting numeric value.
    """
    if value_type not in {"int", "float"}:
        raise ValueError("value_type must be either 'int' or 'float'")

    if value_type == "int":
        if isinstance(value, float):
            logger.warning(
                "Value converted to int for integer input."
                " Please provide value_type as 'float' if float is intended."
            )
        current = round(value)
        step_amount = max(1, round(step))
    else:
        current = float(value)
        step_amount = float(step) if step > 0 else 1.0

    def _coerce_numeric(val):
        if value_type == "int":
            return round(val)
        return float(val)

    def _format_display(val):
        if value_type == "int":
            return str(round(val))
        try:
            if "%" in format:
                return format % float(val)
            return f"{float(val):{format}}"
        except (ValueError, TypeError):
            return str(float(val))

    imgui.push_id(label)

    _row_label(label)

    edit_key = imgui.get_id("##numeric_input_edit_state")
    editing_prev = _NUMERIC_INPUT_EDITING.get(edit_key, False)
    draft_value = _NUMERIC_INPUT_DRAFT.get(edit_key, current)
    if not editing_prev:
        draft_value = current

    control_width = width if width and width > 0 else imgui.get_content_region_avail().x
    control_width = max(96.0, float(control_width))
    control_height = max(float(height), imgui.get_frame_height())
    imgui.invisible_button("##numeric_input", (control_width, control_height), 0)

    frame_min = imgui.get_item_rect_min()
    frame_max = imgui.get_item_rect_max()
    draw_list = imgui.get_window_draw_list()
    is_emphasized = imgui.is_item_active() or editing_prev
    chrome_color = _color("text_muted")

    arrow_col_width = max(20.0, min(26.0, control_width * 0.26))
    separator_x = frame_max.x - arrow_col_width
    middle_y = (frame_min.y + frame_max.y) * 0.5

    draw_list.add_rect_filled(frame_min, frame_max, _color("control"), 6.0)
    if is_emphasized:
        draw_list.add_rect(frame_min, frame_max, _color("accent"), 6.0, thickness=1.0)

    top_arrow_min = imgui.ImVec2(separator_x, frame_min.y)
    top_arrow_max = imgui.ImVec2(frame_max.x, middle_y)
    bottom_arrow_min = imgui.ImVec2(separator_x, middle_y)
    bottom_arrow_max = imgui.ImVec2(frame_max.x, frame_max.y)
    value_min = imgui.ImVec2(frame_min.x, frame_min.y)
    value_max = imgui.ImVec2(separator_x, frame_max.y)

    # Not for clicks in a popup drawn over the field.
    clicked = imgui.is_mouse_clicked(
        imgui.MouseButton_.left
    ) and imgui.is_window_hovered(imgui.HoveredFlags_.allow_when_blocked_by_active_item)
    increase = clicked and imgui.is_mouse_hovering_rect(top_arrow_min, top_arrow_max)
    decrease = clicked and imgui.is_mouse_hovering_rect(
        bottom_arrow_min, bottom_arrow_max
    )
    clicked_value = clicked and imgui.is_mouse_hovering_rect(value_min, value_max)

    base_value = draft_value if (editing_prev or clicked_value) else current
    new_value = (
        base_value + (step_amount if increase else 0) - (step_amount if decrease else 0)
    )

    value_area_width = max(separator_x - frame_min.x, 1.0)
    preview_text = _format_display(new_value)
    preview_size = imgui.calc_text_size(preview_text)
    editor_inner_width = max(value_area_width - 12.0, 10.0)
    text_pad_x = max(0.0, (editor_inner_width - preview_size.x) * 0.5)
    text_pad_y = imgui.get_style().frame_padding.y
    editor_height = imgui.get_frame_height()
    editor_y = frame_min.y + (control_height - editor_height) * 0.5

    imgui.set_cursor_screen_pos((frame_min.x + 6.0, editor_y))
    imgui.push_item_width(editor_inner_width)
    imgui.push_style_var(imgui.StyleVar_.frame_border_size, 0.0)
    imgui.push_style_var(imgui.StyleVar_.frame_rounding, 0.0)
    imgui.push_style_var(imgui.StyleVar_.frame_padding, (text_pad_x, text_pad_y))
    imgui.push_style_color(imgui.Col_.frame_bg, (0, 0, 0, 0))
    imgui.push_style_color(imgui.Col_.frame_bg_hovered, (0, 0, 0, 0))
    imgui.push_style_color(imgui.Col_.frame_bg_active, (0, 0, 0, 0))

    if clicked_value:
        imgui.set_keyboard_focus_here()

    if value_type == "int":
        typed_changed, typed_value = imgui.input_int(
            "##numeric_input_editor",
            int(new_value),
            step=0,
            step_fast=0,
        )
        new_value = int(typed_value)
    else:
        typed_changed, typed_value = imgui.input_float(
            "##numeric_input_editor",
            float(new_value),
            step=0.0,
            step_fast=0.0,
            format=format,
        )
        new_value = float(typed_value)
    editor_focused = imgui.is_item_active() or imgui.is_item_focused()

    step_changed = increase or decrease
    new_value = _coerce_numeric(new_value)

    enter_pressed = imgui.is_key_pressed(imgui.Key.enter)
    keypad_enter = getattr(imgui.Key, "keypad_enter", None)
    if keypad_enter is not None:
        enter_pressed = enter_pressed or imgui.is_key_pressed(keypad_enter)

    commit_on_blur = editing_prev and not editor_focused and not clicked_value
    commit_value = enter_pressed or commit_on_blur
    in_edit_session = editing_prev or clicked_value or editor_focused

    if in_edit_session:
        _NUMERIC_INPUT_DRAFT[edit_key] = new_value
        if step_changed:
            changed = new_value != current
            output_value = new_value if changed else current
            _NUMERIC_INPUT_EDITING[edit_key] = True
            _NUMERIC_INPUT_DRAFT[edit_key] = output_value
        elif commit_value:
            changed = new_value != current
            output_value = new_value
            _NUMERIC_INPUT_EDITING[edit_key] = False
            _NUMERIC_INPUT_DRAFT.pop(edit_key, None)
        else:
            changed = False
            output_value = current
            _NUMERIC_INPUT_EDITING[edit_key] = True
    else:
        changed = (step_changed or typed_changed) and new_value != current
        output_value = new_value if changed else current
        _NUMERIC_INPUT_EDITING[edit_key] = False
        _NUMERIC_INPUT_DRAFT.pop(edit_key, None)

    imgui.pop_style_color(3)
    imgui.pop_style_var(3)
    imgui.pop_item_width()

    imgui.push_font(None, 9.0)
    half_height = middle_y - frame_min.y
    for icon, top in (
        (icons_fontawesome_6.ICON_FA_CHEVRON_UP, frame_min.y + 2.0),
        (icons_fontawesome_6.ICON_FA_CHEVRON_DOWN, middle_y - 2.0),
    ):
        icon_x = separator_x + (arrow_col_width - imgui.calc_text_size(icon).x) * 0.5
        _draw_text(icon_x, top, half_height, icon, chrome_color)
    imgui.pop_font()

    imgui.pop_id()
    return changed, output_value


def segmented_switch(label, options, value, *, width=0):
    """Draw a control choosing one of a few options.

    Parameters
    ----------
    label : str
        Label of the row.
    options : list of str
        Labels for each segment in the switch.
    value : str
        Currently selected option. If not found in ``options``, the first option
        is used.
    width : int, optional
        Total width for the switch. If 0 or negative, uses the available width.

    Returns
    -------
    tuple(bool, str)
        Whether the selection changed and the resulting option value.
    """
    if not options:
        return False, value

    imgui.push_id(label)
    value_options = [option.title() for option in options]
    current_value = value if value in value_options else options[0]
    new_value = current_value
    _row_label(label)

    total_width = width if width > 0 else imgui.get_content_region_avail().x
    segment_width = total_width / len(options)
    start = imgui.get_cursor_screen_pos()
    draw_list = imgui.get_window_draw_list()
    draw_list.add_rect_filled(
        start,
        (start.x + total_width, start.y + ROW_HEIGHT),
        _color("control"),
        6.0,
    )
    for index, option in enumerate(value_options):
        if index:
            imgui.same_line(0, 0)
        if imgui.invisible_button(option, (segment_width, ROW_HEIGHT)):
            new_value = option
        is_selected = option == current_value
        rect_min = imgui.get_item_rect_min()
        rect_max = imgui.get_item_rect_max()
        if is_selected:
            segment_min = (rect_min.x + 2.0, rect_min.y + 2.0)
            segment_max = (rect_max.x - 2.0, rect_max.y - 2.0)
            draw_list.add_rect_filled(segment_min, segment_max, _color("track"), 4.0)
        emphasized = is_selected or imgui.is_item_hovered()
        _draw_text(
            rect_min.x + (segment_width - imgui.calc_text_size(options[index]).x) * 0.5,
            rect_min.y,
            ROW_HEIGHT,
            options[index],
            _color("text" if emphasized else "text_muted"),
        )
    imgui.pop_id()

    return new_value != current_value, new_value


def dropdown(label, options, value, *, width=0, preview=None):
    """Draw a dropdown list.

    Parameters
    ----------
    label : str
        Label of the row.
    options : list[str]
        Available options displayed in the dropdown.
    value : str
        Currently selected option. If not present in ``options``, the first
        option is used.
    width : int, optional
        Width of the dropdown in pixels. If 0 or negative, uses available space.
    preview : callable, optional
        ``preview(option)`` returns the RGB colors drawn next to an option.

    Returns
    -------
    tuple(bool, str)
        Whether the selection changed and the resulting option value.
    """
    if not options:
        return False, value

    imgui.push_id(label)
    _row_label(label)
    current_value = value if value in options else options[0]
    new_value = current_value
    swatch_size = (44.0, 10.0)
    text_offset = swatch_size[0] + 8.0 if preview is not None else 0.0

    combo_start = imgui.get_cursor_screen_pos()
    combo_width = width if width > 0 else imgui.get_content_region_avail().x
    imgui.set_next_item_width(combo_width)
    text_height = imgui.get_text_line_height()
    imgui.push_style_var(
        imgui.StyleVar_.frame_padding, (10.0, (ROW_HEIGHT - text_height) * 0.5)
    )
    opened = imgui.begin_combo(
        "##dropdown",
        "",
        imgui.ComboFlags_.height_large | imgui.ComboFlags_.no_arrow_button,
    )
    imgui.pop_style_var()

    # Inside an open combo the last item is no longer the frame.
    frame_min = combo_start
    frame_max = (combo_start.x + combo_width, combo_start.y + ROW_HEIGHT)
    if opened:
        for option in options:
            is_selected = option == current_value
            row = imgui.get_cursor_screen_pos()
            if imgui.selectable(f"##{option}", is_selected, 0, (0, ROW_HEIGHT - 4.0))[
                0
            ]:
                new_value = option
            if preview is not None:
                draw_swatch(
                    imgui.get_window_draw_list(),
                    (row.x + 2.0, row.y + (ROW_HEIGHT - 4.0 - swatch_size[1]) * 0.5),
                    swatch_size,
                    preview(option),
                    rounding=2.0,
                )
            _draw_text(
                row.x + 2.0 + text_offset,
                row.y,
                ROW_HEIGHT - 4.0,
                option,
                _color("text"),
            )
            if is_selected:
                imgui.set_item_default_focus()
        imgui.end_combo()

    if preview is not None:
        draw_swatch(
            imgui.get_window_draw_list(),
            (frame_min.x + 10.0, frame_min.y + (ROW_HEIGHT - swatch_size[1]) * 0.5),
            swatch_size,
            preview(current_value),
            rounding=2.0,
        )
    arrow_icon = icons_fontawesome_6.ICON_FA_CHEVRON_DOWN
    imgui.push_font(None, 11.0)
    arrow_x = frame_max[0] - 10.0 - imgui.calc_text_size(arrow_icon).x
    _draw_text(arrow_x, frame_min.y, ROW_HEIGHT, arrow_icon, _color("text_muted"))
    imgui.pop_font()
    text_x = frame_min.x + 10.0 + text_offset
    _draw_text(
        text_x,
        frame_min.y,
        ROW_HEIGHT,
        fit_text(current_value, arrow_x - text_x - 6.0),
        _color("text"),
    )
    imgui.pop_id()
    return new_value != current_value, new_value


def _value_field(value, width, *, text_format, value_unit):
    """Draw the value of a slider as a field that also accepts typing.

    Parameters
    ----------
    value : float
        Current value.
    width : float
        Field width in pixels.
    text_format : str
        Python format specification of the value, such as ``".2f"``.
    value_unit : str or None
        Suffix of the value.

    Returns
    -------
    tuple(bool, float)
        Whether a new value was typed and that value.
    """
    unit = value_unit or ""
    text = f"{value:{text_format}}{unit}"
    editing = imgui.internal.get_active_id() == imgui.get_id("##value")
    pad_x = 4.0
    if not editing:
        pad_x = max(0.0, width - imgui.calc_text_size(text).x)
    pad_y = (ROW_HEIGHT - 4.0 - imgui.get_text_line_height()) * 0.5
    start = imgui.get_cursor_screen_pos()
    imgui.set_cursor_screen_pos((start.x, start.y + 2.0))
    imgui.set_next_item_width(width)
    imgui.push_style_var(imgui.StyleVar_.frame_padding, (pad_x, pad_y))
    imgui.push_style_color(imgui.Col_.frame_bg, (0.0, 0.0, 0.0, 0.0))
    changed, value = imgui.input_float(
        "##value",
        float(value),
        0.0,
        0.0,
        f"%{text_format}{unit.replace('%', '%%')}",
        imgui.InputTextFlags_.auto_select_all,
    )
    imgui.pop_style_color()
    imgui.pop_style_var()
    if imgui.is_item_hovered():
        imgui.set_mouse_cursor(imgui.MouseCursor_.text_input)
    return changed, value


def _draw_track(left, right, y, covered_left, covered_right, color):
    """Draw the track of a slider with its covered part.

    Parameters
    ----------
    left, right : float
        Ends of the track in screen pixels.
    y : float
        Center line.
    covered_left, covered_right : float
        Ends of the colored part.
    color : int
        Packed color of the colored part.
    """
    draw_list = imgui.get_window_draw_list()
    half = 1.5
    draw_list.add_rect_filled(
        (left, y - half), (right, y + half), _color("track"), half
    )
    draw_list.add_rect_filled(
        (covered_left, y - half), (covered_right, y + half), color, half
    )


def _draw_thumb(x, y, *, hovered, active, focused):
    """Draw the thumb of a slider.

    Parameters
    ----------
    x, y : float
        Center in screen pixels.
    hovered, active, focused : bool
        Interaction state; the focus ring tells that arrow keys move the thumb.
    """
    draw_list = imgui.get_window_draw_list()
    radius = THUMB_RADIUS + (1.0 if hovered or active else 0.0)
    if focused:
        draw_list.add_circle((x, y), radius + 2.5, _color("accent"), 0, 1.5)
    draw_list.add_circle_filled((x, y), radius, _color("text"))


def thin_slider(
    label,
    value,
    min_value,
    max_value,
    *,
    width=0,
    step=1.0,
    text_format=".3f",
    value_type="float",
    value_unit=None,
    color=None,
    wheel=False,
    value_width=VALUE_WIDTH,
):
    """Draw a slider followed by its value, which can be typed.

    Parameters
    ----------
    label : str
        Label of the row.
    value : float
        Current slider value.
    min_value : float
        Lower bound for the slider.
    max_value : float
        Upper bound for the slider.
    width : int, optional
        Width of the track and value in pixels. If 0 or negative, uses the
        available width.
    step : float, optional
        Increment of the arrow keys and of the mouse wheel.
    text_format : str, optional
        Format specification passed when displaying values.
    value_type : {"float", "int"}, optional
        Numeric type enforced for the slider value.
    value_unit : str or None, optional
        Optional unit suffix appended to the value display.
    color : tuple of float, optional
        RGBA color of the covered part of the track; the accent by default.
    wheel : bool, optional
        Whether the mouse wheel over the track moves the slider. Keep it off
        inside scrolling panels.
    value_width : float, optional
        Width of the value in pixels.

    Returns
    -------
    tuple
        ``(changed, value)``.
    """
    if value_type not in {"float", "int"}:
        raise ValueError("value_type must be either 'float' or 'int'")
    if value_type == "int" and isinstance(value, float):
        logger.warning(
            "Value converted to int for integer slider."
            " Please provide value_type as 'float' if float is intended."
        )

    imgui.push_id(label)
    _row_label(label)
    total_width = width if width > 0 else imgui.get_content_region_avail().x
    track_width = max(40.0, total_width - value_width - 4.0)
    imgui.invisible_button("##track", (track_width, ROW_HEIGHT))
    rect_min = imgui.get_item_rect_min()
    left = rect_min.x + THUMB_RADIUS
    right = rect_min.x + track_width - THUMB_RADIUS
    y_center = rect_min.y + ROW_HEIGHT * 0.5
    hovered = imgui.is_item_hovered()
    active = imgui.is_item_active()
    focused = imgui.is_item_focused()

    lower = float(min_value)
    upper = float(max_value)

    def convert_value(val):
        val = max(lower, min(upper, float(val)))
        if value_type == "int":
            return max(math.ceil(lower), min(math.floor(upper), round(val)))
        return val

    original = convert_value(value)
    current = float(original)
    step_amount = float(step)
    if value_type == "int":
        step_amount = max(1.0, round(step_amount))
    if active:
        ratio = (imgui.get_mouse_pos().x - left) / max(1.0, right - left)
        current = lower + min(max(ratio, 0.0), 1.0) * (upper - lower)
    if focused and imgui.is_key_pressed(imgui.Key.left_arrow):
        current -= step_amount
    if focused and imgui.is_key_pressed(imgui.Key.right_arrow):
        current += step_amount
    if wheel and hovered:
        # Trackpads send fractions of a step, which rounding would drop.
        state = imgui.get_state_storage()
        wheel_key = imgui.get_id("##wheel")
        turned = state.get_float(wheel_key, 0.0) + imgui.get_io().mouse_wheel
        steps = math.trunc(turned)
        state.set_float(wheel_key, turned - steps)
        current += step_amount * steps
    current = convert_value(current)

    ratio = (current - lower) / (upper - lower) if upper != lower else 0.0
    thumb_x = left + (right - left) * ratio
    track_color = _color("accent") if color is None else imgui.get_color_u32(color)
    _draw_track(left, right, y_center, left, thumb_x, track_color)
    _draw_thumb(thumb_x, y_center, hovered=hovered, active=active, focused=focused)

    imgui.same_line(0, 4)
    typed, typed_value = _value_field(
        current, value_width, text_format=text_format, value_unit=value_unit
    )
    if typed:
        current = convert_value(typed_value)
    imgui.pop_id()
    return current != original, current


def two_disk_slider(
    label,
    values,
    min_value,
    max_value,
    *,
    width=0,
    step=1.0,
    text_format=".3f",
    value_type="float",
    value_unit=None,
    min_gap=0.0,
    display_values=None,
):
    """Draw a range slider: label and range on one line, the track below.

    Parameters
    ----------
    label : str
        Label of the control.
    values : tuple[float, float]
        Current lower and upper values for the range.
    min_value : float
        Lower bound for the slider.
    max_value : float
        Upper bound for the slider.
    width : int, optional
        Widget width in pixels. If 0 or negative, uses the available width.
    step : float, optional
        Increment applied when using keyboard arrows.
    text_format : str, optional
        Format specification passed when displaying values.
    value_type : {"float", "int"}, optional
        Numeric type enforced for the slider values.
    value_unit : str or None, optional
        Optional unit suffix appended to the value display.
    min_gap : float, optional
        Minimum allowed gap between the two thumbs.
    display_values : tuple[float, float] or None, optional
        Optional values shown in the text readout instead of the slider values.
        Useful for displaying absolute values while the thumbs operate on
        percentiles.

    Returns
    -------
    tuple(bool, tuple[float or int, float or int])
        Whether the slider values changed and the resulting numeric range.
    """
    if value_type not in {"float", "int"}:
        raise ValueError("value_type must be either 'float' or 'int'")
    if len(values) != 2:
        raise ValueError("values must be a 2-item iterable (low, high)")
    if value_type == "int" and any(isinstance(v, float) for v in values):
        logger.warning(
            "Values converted to int for integer slider."
            " Please provide value_type as 'float' if float is intended."
        )

    imgui.push_id(label)
    total_width = width if width > 0 else imgui.get_content_region_avail().x
    total_width = max(40.0, total_width)
    text_row_height = 22.0
    imgui.invisible_button("##range", (total_width, text_row_height + 20.0))
    start = imgui.get_item_rect_min()
    left = start.x + THUMB_RADIUS
    right = start.x + total_width - THUMB_RADIUS
    y_center = start.y + text_row_height + 8.0
    hovered = imgui.is_item_hovered()
    active = imgui.is_item_active()
    focused = imgui.is_item_focused()

    lower = float(min_value)
    upper = float(max_value)

    def convert_value(val):
        if value_type == "int":
            return max(math.ceil(lower), min(math.floor(upper), round(val)))
        return float(val)

    def position(val):
        ratio = (val - lower) / (upper - lower) if upper != lower else 0.0
        return left + (right - left) * min(max(ratio, 0.0), 1.0)

    low, high = sorted(max(lower, min(upper, float(val))) for val in values)
    original = (convert_value(low), convert_value(high))
    step_amount = float(step)
    if value_type == "int":
        step_amount = max(1.0, round(step_amount))

    state = imgui.get_state_storage()
    thumb_key = imgui.get_id("##active_thumb")
    mouse_x = imgui.get_mouse_pos().x
    nearest = 0 if abs(mouse_x - position(low)) <= abs(mouse_x - position(high)) else 1
    if imgui.is_item_clicked():
        state.set_int(thumb_key, nearest)
    active_thumb = state.get_int(thumb_key, 0) if active else -1
    if active:
        ratio = (mouse_x - left) / max(1.0, right - left)
        dragged = lower + min(max(ratio, 0.0), 1.0) * (upper - lower)
        if active_thumb == 0:
            low = min(dragged, high - min_gap)
        else:
            high = max(dragged, low + min_gap)
    if focused and imgui.is_key_pressed(imgui.Key.left_arrow):
        low = max(lower, low - step_amount)
    if focused and imgui.is_key_pressed(imgui.Key.right_arrow):
        low = min(high - min_gap, low + step_amount)
    if focused and imgui.is_key_pressed(imgui.Key.down_arrow):
        high = max(low + min_gap, high - step_amount)
    if focused and imgui.is_key_pressed(imgui.Key.up_arrow):
        high = min(upper, high + step_amount)
    low = convert_value(low)
    high = convert_value(max(high, low + min_gap))

    unit = value_unit if value_unit is not None and display_values is None else ""
    shown_low, shown_high = (
        display_values if display_values is not None else (low, high)
    )
    readout = f"{shown_low:{text_format}}{unit} to {shown_high:{text_format}}{unit}"
    readout_x = start.x + total_width - imgui.calc_text_size(readout).x
    _draw_text(readout_x, start.y, text_row_height, readout, _color("text"))
    visible_label = fit_text(label.split("##", 1)[0], readout_x - start.x - 8.0)
    _draw_text(start.x, start.y, text_row_height, visible_label, _color("text_muted"))

    _draw_track(left, right, y_center, position(low), position(high), _color("accent"))
    for index, val in enumerate((low, high)):
        _draw_thumb(
            position(val),
            y_center,
            hovered=hovered and not active and nearest == index,
            active=active_thumb == index,
            focused=focused and active_thumb in (-1, index),
        )
    imgui.pop_id()
    return (low, high) != original, (low, high)


def slice_controls(
    values, bounds, visibility, *, enabled=True, can_face=False, reference=None
):
    """Draw one row per slice axis: its name, position and eye.

    Parameters
    ----------
    values : sequence of float
        Slice positions along X, Y and Z.
    bounds : sequence of tuple of float
        Lowest and highest position of each axis.
    visibility : sequence of bool
        Whether each slice is shown.
    enabled : bool, optional
        Whether the positions can be changed.
    can_face : bool, optional
        Whether the names are buttons that turn the camera to face the slice.
    reference : str, optional
        Layer in whose coordinates the positions are, told on hover.

    Returns
    -------
    position : tuple(int, int) or None
        Axis moved this frame and its new position.
    visibility : list of bool
        Updated visibility.
    faced : int or None
        Axis whose name was clicked.
    """
    position = None
    faced = None
    visibility = list(visibility)
    # One width for all rows keeps the ends of the tracks aligned.
    digits = max(len(f"{bound:.0f}") for limits in bounds for bound in limits)
    value_width = imgui.calc_text_size("0" * digits).x + 8.0
    for axis, (letter, name) in enumerate(SLICE_NAMES):
        imgui.push_id(axis)
        name_width = 76.0
        if can_face:
            if imgui.invisible_button("name", (name_width, ROW_HEIGHT)):
                faced = axis
            hovered = imgui.is_item_hovered()
            if hovered:
                rect_min = imgui.get_item_rect_min()
                imgui.get_window_draw_list().add_rect_filled(
                    (rect_min.x - 6.0, rect_min.y),
                    imgui.get_item_rect_max(),
                    _color("control_hover"),
                    6.0,
                )
                tooltip = f"Look straight at the {name.lower()} slice"
                if reference is not None:
                    tooltip += f"\nPositions are in the coordinates of {reference}"
                imgui.set_tooltip(tooltip)
        else:
            imgui.dummy((name_width, ROW_HEIGHT))
        start = imgui.get_item_rect_min()
        _draw_text(
            start.x,
            start.y,
            ROW_HEIGHT,
            letter,
            imgui.get_color_u32(AXIS_COLORS[axis]),
        )
        _draw_text(start.x + 16.0, start.y, ROW_HEIGHT, name, _color("text"))
        imgui.same_line(0, 4)
        imgui.begin_disabled(not enabled)
        current = round(values[axis])
        changed, value = thin_slider(
            "##position",
            float(current),
            *bounds[axis],
            width=imgui.get_content_region_avail().x - ROW_HEIGHT - 4.0,
            text_format=".0f",
            color=AXIS_COLORS[axis],
            wheel=can_face,
            value_width=value_width,
        )
        imgui.end_disabled()
        if changed and round(value) != current:
            position = (axis, round(value))
        imgui.same_line(0, 4)
        visibility[axis] = visibility_button(
            "eye", visibility[axis], name=f"{name.lower()} slice"
        )
        imgui.pop_id()
    return position, visibility, faced
