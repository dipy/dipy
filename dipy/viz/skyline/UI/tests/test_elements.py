"""Tests for the Skyline ImGui widgets.

Widgets are drawn in real ImGui frames and driven with real mouse events fed
through ``ImGuiIO``; the assertions are on what the widgets actually return for
that input.
"""

import numpy as np
import pytest

from dipy.viz.lib import has_fury, has_imgui

if not has_fury:
    pytest.skip("Requires FURY", allow_module_level=True)
else:
    from dipy.viz.skyline.UI import elements
    from dipy.viz.skyline.UI.elements import (
        LAYER_NAMES,
        colors_equal,
        normalize_picker_color,
    )


if has_imgui:
    from imgui_bundle import imgui

    from dipy.viz.skyline.UI.elements import (
        LAYER_ICON_SIZE,
        button,
        color_picker,
        create_numeric_input,
        disclosure,
        downloader,
        draw_layer_icon,
        dropdown,
        fit_text,
        loading,
        open_confirmation_dialog,
        render_group_header,
        render_layer_row,
        segmented_switch,
        slice_controls,
        thin_slider,
        toggle_button,
        two_disk_slider,
        uploader,
        warning_message,
    )

requires_imgui = pytest.mark.skipif(
    not has_imgui, reason="Requires imgui_bundle>=1.93.0"
)

# Hit points measured from a real frame drawn at the harness origin (50, 50).
# Layer, group and slice rows end with their eye, at the right of the window.
ROW_BODY = (120, 64)
ROW_EYE = (472, 64)
# ``create_numeric_input`` with a hidden label draws its spinner column here.
SPINNER_UP = (145, 56)
SPINNER_DOWN = (145, 72)
# ``thin_slider(label="", width=200)``: the track, then the editable value. A
# visible label shifts both right, so the interactive tests draw an empty label.
SLIDER_TRACK_LEFT = (54, 64)
SLIDER_TRACK_MID = (120, 64)
SLIDER_TRACK_RIGHT = (185, 64)
SLIDER_VALUE = (235, 64)


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0), True),
        ((1, 0, 0), (1.0, 0.0, 0.0), True),
        (np.array([0.5, 0.25, 1.0]), (0.5, 0.25, 1.0), True),
        ((1.0, 0.0, 0.0, 0.5), (1.0, 0.0, 0.0, 1.0), True),
        (np.array([1, 2, 3, 4]), (1, 2, 3), True),
    ],
)
def test_colors_equal_numeric_sequences(a, b, expected):
    """``colors_equal`` matches RGB regardless of alpha or container type."""
    assert colors_equal(a, b) is expected


def test_colors_equal_plain_strings():
    """``colors_equal`` compares two string operands with lexicographic equality."""
    assert colors_equal("direction", "direction") is True
    assert colors_equal("direction", "random") is False


def test_colors_equal_mixed_string_and_sequence_false():
    """``colors_equal`` is False when only one operand is a string color name."""
    assert colors_equal("direction", (1.0, 0.0, 0.0)) is False
    assert colors_equal((1.0, 0.0, 0.0), "direction") is False


def test_colors_equal_rejects_non_vector_shapes():
    """``colors_equal`` returns False for non-1D array-like inputs."""
    assert colors_equal(np.zeros((2, 3)), np.zeros((2, 3))) is False


@pytest.mark.parametrize(
    "color,fallback,expected",
    [
        ((0.25, 0.5, 0.75), None, (0.25, 0.5, 0.75)),
        (np.array([0.0, 1.0, 0.0, 0.9]), None, (0.0, 1.0, 0.0)),
        ("direction", (0.1, 0.2, 0.3), (0.1, 0.2, 0.3)),
        ((), (0.0, 0.5, 1.0), (0.0, 0.5, 1.0)),
        (np.array([0.1, 0.2]), (1.0, 1.0, 0.0), (1.0, 1.0, 0.0)),
    ],
)
def test_normalize_picker_color(color, fallback, expected):
    """``normalize_picker_color`` returns RGB floats or the supplied fallback."""
    if fallback is None:
        assert normalize_picker_color(color) == expected
    else:
        assert normalize_picker_color(color, fallback=fallback) == expected


def test_normalize_picker_color_default_fallback():
    """String inputs use the default red fallback when none is passed."""
    assert normalize_picker_color("direction") == (1.0, 0.0, 0.0)


@requires_imgui
def test_ensure_last_dir_creates_missing_directory(tmp_path):
    missing_dir = tmp_path / "new" / ".dipy"
    original_last_dir = elements._LAST_DIR
    elements._LAST_DIR = missing_dir

    try:
        resolved_dir = elements._ensure_last_dir()

        assert resolved_dir == missing_dir
        assert missing_dir.exists()
        assert missing_dir.is_dir()
    finally:
        elements._LAST_DIR = original_last_dir


@requires_imgui
def test_ensure_last_dir_uses_parent_when_last_dir_is_file(tmp_path):
    file_path = tmp_path / "last_location.txt"
    file_path.write_text("placeholder")
    original_last_dir = elements._LAST_DIR
    elements._LAST_DIR = file_path

    try:
        resolved_dir = elements._ensure_last_dir()

        assert resolved_dir == file_path.parent
        assert resolved_dir.exists()
        assert resolved_dir.is_dir()
    finally:
        elements._LAST_DIR = original_last_dir


@requires_imgui
def test_set_last_dir_remembers_the_containing_directory(tmp_path):
    original_last_dir = elements._LAST_DIR
    selected = tmp_path / "scan.nii.gz"
    selected.write_bytes(b"")

    try:
        elements._set_last_dir(str(selected))

        assert elements._LAST_DIR == tmp_path
        assert elements._ensure_last_dir() == tmp_path
    finally:
        elements._LAST_DIR = original_last_dir


@requires_imgui
def test_imgui_add_rect_exposes_thickness_keyword():
    """The installed bindings accept the ``thickness`` keyword we rely on."""
    signature = elements.imgui.ImDrawList.add_rect.__doc__ or ""

    assert "thickness" in signature
    assert "flags" in signature


@requires_imgui
def test_toggle_button_is_unchanged_without_input(ui):
    assert ui.draw(lambda: toggle_button(False, label="Show")) == (False, False)
    assert ui.draw(lambda: toggle_button(True)) == (False, True)


@requires_imgui
def test_toggle_button_turns_on_when_clicked(ui):
    assert ui.click(lambda: toggle_button(False, label="Show")) == (True, True)


@requires_imgui
def test_toggle_button_turns_off_when_clicked(ui):
    assert ui.click(lambda: toggle_button(True)) == (True, False)


@requires_imgui
def test_warning_message_draws_without_returning_a_value(ui):
    assert ui.draw(lambda: warning_message("Large tractogram")) is None


@requires_imgui
def test_downloader_and_uploader_draw_their_labels(ui):
    calls = []

    assert ui.draw(lambda: downloader("Save", calls.append)) is None
    assert ui.draw(lambda: uploader("BUAN", calls.append)) is None
    assert ui.draw(lambda: uploader("BUAN", calls.append, selected="pvals.npy")) is None
    assert calls == []


@requires_imgui
def test_color_picker_is_closed_until_clicked(ui):
    changed, color, is_open = ui.draw(
        lambda: color_picker(selected_color=(1.0, 0.0, 0.0), popup_id="p")
    )

    assert (changed, is_open) == (False, False)
    assert color == (1.0, 0.0, 0.0)


@requires_imgui
def test_color_picker_opens_its_popup_on_click(ui):
    changed, color, is_open = ui.press_release(
        lambda: color_picker(
            label="Color", selected_color=(0.2, 0.4, 0.6), popup_id="p"
        ),
        at=(190, 64),
    )

    assert is_open is True
    assert changed is False
    np.testing.assert_allclose(color, (0.2, 0.4, 0.6), atol=1e-3)


@requires_imgui
@pytest.mark.parametrize("enabled", [True, False])
def test_button_reports_a_click_only_while_enabled(ui, enabled):
    def render():
        return button("Open", width=80, enabled=enabled)

    assert ui.press_release(render, at=(90, 64)) is enabled


@requires_imgui
@pytest.mark.parametrize("is_visible", [True, False])
def test_layer_row_click_selects_without_changing_visibility(ui, is_visible):
    result = ui.click(
        lambda: render_layer_row("fa.nii.gz", is_visible=is_visible), at=ROW_BODY
    )

    assert result == (is_visible, True)


@requires_imgui
@pytest.mark.parametrize("is_visible", [True, False])
def test_layer_row_eye_toggles_visibility_without_selecting(ui, is_visible):
    result = ui.click(
        lambda: render_layer_row(
            "fa.nii.gz", is_visible=is_visible, swatch=[(1, 0, 0), (0, 0, 1)]
        ),
        at=ROW_EYE,
    )

    assert result == (not is_visible, False)


@requires_imgui
@pytest.mark.parametrize("kind", [*LAYER_NAMES, None])
@pytest.mark.parametrize(
    "colors", [None, [(0, 0, 0)], [(0.1 * i, 0, 1) for i in range(9)]]
)
def test_every_kind_of_layer_has_an_icon_within_its_box(ui, kind, colors):
    def render():
        draw_list = imgui.get_window_draw_list()
        before = len(draw_list.vtx_buffer)
        draw_layer_icon(draw_list, (60, 60), kind, colors=colors)
        return [
            (vertex.pos.x, vertex.pos.y)
            for vertex in list(draw_list.vtx_buffer)[before:]
        ]

    points = np.array(ui.draw(render))

    assert len(points)
    # Antialiasing may add a pixel around the icon.
    assert points.min() >= 58.5
    assert points.max() <= 60 + LAYER_ICON_SIZE + 1.5


@requires_imgui
def test_group_header_click_collapses_and_its_eye_hides(ui):
    def render():
        return render_group_header("Images", count=2)

    assert ui.click(render, at=ROW_BODY) == (False, True)
    assert ui.click(render, at=ROW_EYE) == (True, False)


@requires_imgui
def test_disclosure_toggles_when_clicked(ui):
    assert ui.draw(lambda: disclosure("More", False)) is False
    assert ui.click(lambda: disclosure("More", False)) is True
    assert ui.click(lambda: disclosure("More", True)) is False


@requires_imgui
def test_fit_text_keeps_both_ends_of_a_long_name(ui):
    name = "sub-01_ses-02_space-T1w_desc-preproc_fa.nii.gz"

    short, width = ui.draw(
        lambda: (fit_text(name, 160), imgui.calc_text_size(fit_text(name, 160)).x)
    )

    start, end = short.split("...")
    assert name.startswith(start) and name.endswith(end)
    assert start and end
    assert width <= 160
    assert ui.draw(lambda: fit_text("fa.nii", 160)) == "fa.nii"


@requires_imgui
def test_slice_controls_report_the_moved_hidden_and_faced_axis(ui):
    def render(**kwargs):
        return slice_controls(
            (5.0, 5.0, 5.0), ((0, 10),) * 3, [True] * 3, can_face=True, **kwargs
        )

    unchanged = (None, [True, True, True], None)
    name, track_start = (90, 64), (136, 64)
    assert ui.draw(render) == unchanged
    assert ui.click(render, at=ROW_EYE) == (None, [False, True, True], None)
    assert ui.press_release(render, at=name) == (None, [True] * 3, 0)
    assert ui.click(render, at=track_start) == ((0, 0), [True] * 3, None)
    assert ui.click(lambda: render(enabled=False), at=track_start) == unchanged


@requires_imgui
def test_slow_scrolling_over_a_slice_adds_up(ui):
    position = [5]

    def render():
        moved, _, _ = slice_controls(
            (position[0], 5, 5), ((0, 20),) * 3, [True] * 3, can_face=True
        )
        if moved is not None:
            position[0] = moved[1]

    for _ in range(3):
        ui.draw(render, mouse=(150, 64))
    for _ in range(16):
        ui.io.add_mouse_wheel_event(0.0, 0.25)
        ui.draw(render, mouse=(150, 64))

    assert position == [9]


@requires_imgui
def test_numeric_input_ignores_clicks_in_a_popup_over_it(ui):
    def render():
        result = create_numeric_input("##b", 5, width=106)
        if not imgui.is_popup_open("cover"):
            imgui.open_popup("cover")
        imgui.set_next_window_pos((40, 40))
        if imgui.begin_popup("cover"):
            imgui.dummy((200, 60))
            imgui.end_popup()
        return result

    assert ui.click(render, at=SPINNER_UP) == (False, 5)


@requires_imgui
def test_numeric_input_is_unchanged_without_input(ui):
    assert ui.draw(lambda: create_numeric_input("##a", 5)) == (False, 5)


@requires_imgui
def test_numeric_input_up_arrow_increments(ui):
    assert ui.click(
        lambda: create_numeric_input("##b", 5, width=106), at=SPINNER_UP
    ) == (True, 6)


@requires_imgui
def test_numeric_input_down_arrow_decrements(ui):
    assert ui.click(
        lambda: create_numeric_input("##c", 5, width=106), at=SPINNER_DOWN
    ) == (True, 4)


@requires_imgui
def test_numeric_input_honours_the_step(ui):
    assert ui.click(
        lambda: create_numeric_input("##d", 10, step=5, width=106), at=SPINNER_UP
    ) == (True, 15)


@requires_imgui
def test_numeric_input_float_step_produces_a_float(ui):
    changed, value = ui.click(
        lambda: create_numeric_input(
            "##e", 1.5, value_type="float", step=0.25, width=106
        ),
        at=SPINNER_UP,
    )

    assert changed is True
    assert value == pytest.approx(1.75)


@requires_imgui
def test_numeric_input_clamps_a_non_positive_float_step_to_one(ui):
    changed, value = ui.click(
        lambda: create_numeric_input("##f", 1.0, value_type="float", step=0, width=106),
        at=SPINNER_UP,
    )

    assert (changed, value) == (True, 2.0)


@requires_imgui
def test_numeric_input_warns_when_a_float_is_given_to_an_int_field(ui, caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        changed, value = ui.draw(lambda: create_numeric_input("##g", 2.6))

    assert (changed, value) == (False, 3)
    assert "converted to int for integer input" in caplog.text


@requires_imgui
def test_numeric_input_rejects_an_unknown_value_type(ui):
    with pytest.raises(ValueError, match="value_type must be either"):
        ui.draw(lambda: create_numeric_input("##h", 1, value_type="complex"))


@requires_imgui
def test_segmented_switch_is_unchanged_without_input(ui):
    assert ui.draw(lambda: segmented_switch("Type", ["Line", "Tube"], "Line")) == (
        False,
        "Line",
    )


@requires_imgui
def test_segmented_switch_selects_another_segment(ui):
    def render():
        return segmented_switch("Type", ["Line", "Tube"], "Line")

    ui.draw(render)
    rect_min, rect_max = ui.last_rect
    last_segment = ((rect_min.x + rect_max.x) * 0.5, (rect_min.y + rect_max.y) * 0.5)

    assert ui.press_release(render, at=last_segment) == (True, "Tube")


@requires_imgui
def test_segmented_switch_keeps_the_current_segment(ui):
    def render():
        return segmented_switch("Type", ["Line", "Tube"], "Tube")

    ui.draw(render)
    rect_min, rect_max = ui.last_rect
    last_segment = ((rect_min.x + rect_max.x) * 0.5, (rect_min.y + rect_max.y) * 0.5)

    assert ui.press_release(render, at=last_segment) == (False, "Tube")


@requires_imgui
def test_segmented_switch_returns_early_without_options(ui):
    assert ui.draw(lambda: segmented_switch("Type", [], "Line")) == (False, "Line")


@requires_imgui
def test_segmented_switch_falls_back_to_the_first_option(ui):
    assert ui.draw(lambda: segmented_switch("Type", ["Line", "Tube"], "Ribbon")) == (
        False,
        "Line",
    )


@requires_imgui
def test_segmented_switch_accepts_a_fixed_width(ui):
    assert ui.draw(
        lambda: segmented_switch("Type", ["Line", "Tube"], "Line", width=180)
    ) == (False, "Line")


@requires_imgui
def test_dropdown_is_unchanged_without_input(ui):
    assert ui.draw(lambda: dropdown("Colormap", ["Gray", "Jet"], "Gray")) == (
        False,
        "Gray",
    )


@requires_imgui
def test_dropdown_returns_early_without_options(ui):
    assert ui.draw(lambda: dropdown("Colormap", [], "Gray")) == (False, "Gray")


@requires_imgui
def test_dropdown_falls_back_to_the_first_option(ui):
    assert ui.draw(lambda: dropdown("Colormap", ["Gray", "Jet"], "Plasma")) == (
        False,
        "Gray",
    )


@requires_imgui
def test_dropdown_previews_only_the_current_option_until_it_opens(ui):
    previewed = []

    def preview(option):
        previewed.append(option)
        return [(0, 0, 0), (1, 1, 1)]

    assert ui.draw(
        lambda: dropdown("Colormap", ["Gray", "Jet"], "Jet", width=200, preview=preview)
    ) == (False, "Jet")
    assert set(previewed) == {"Jet"}


@requires_imgui
def test_dropdown_opens_its_list_on_click(ui):
    def render():
        dropdown("Colormap", ["Gray", "Jet", "Viridis"], "Gray", width=200)
        return imgui.is_popup_open("", imgui.PopupFlags_.any_popup)

    assert ui.draw(render) is False
    ui.click(render, at=(200, 64))
    assert ui.draw(render) is True


@requires_imgui
def test_dropdown_selects_the_clicked_option(ui):
    options = ["Gray", "Jet", "Viridis"]
    selected = []

    def render():
        changed, value = dropdown("Colormap", options, "Gray", width=200)
        if changed:
            selected.append(value)

    ui.click(render, at=(200, 64))
    ui.draw(render)
    ui.press_release(render, at=(200, 126))

    assert selected == ["Jet"]


@requires_imgui
def test_thin_slider_is_unchanged_without_input(ui):
    assert ui.draw(lambda: thin_slider("Opacity", 50.0, 0.0, 100.0, width=200)) == (
        False,
        50.0,
    )


@requires_imgui
def test_thin_slider_snaps_to_the_minimum_at_the_track_start(ui):
    changed, value = ui.click(
        lambda: thin_slider("", 50.0, 0.0, 100.0, width=200),
        at=SLIDER_TRACK_LEFT,
    )

    assert changed is True
    assert value == 0.0


@requires_imgui
def test_thin_slider_value_grows_from_left_to_right(ui):
    def render():
        return thin_slider("", 50.0, 0.0, 100.0, width=200)

    left = ui.click(render, at=SLIDER_TRACK_LEFT)[1]
    middle = ui.click(render, at=SLIDER_TRACK_MID)[1]
    right = ui.click(render, at=SLIDER_TRACK_RIGHT)[1]

    assert left < middle < right
    assert 0.0 <= left and right <= 100.0


@requires_imgui
def test_thin_slider_respects_a_shifted_range(ui):
    changed, value = ui.click(
        lambda: thin_slider("", 0.0, -90.0, 90.0, width=200),
        at=SLIDER_TRACK_LEFT,
    )

    assert (changed, value) == (True, -90.0)


@requires_imgui
def test_thin_slider_returns_integers_for_an_int_slider(ui):
    changed, value = ui.click(
        lambda: thin_slider("", 5, 0, 10, width=200, value_type="int"),
        at=SLIDER_TRACK_LEFT,
    )

    assert changed is True
    assert isinstance(value, int)
    assert value == 0


@requires_imgui
def test_thin_slider_warns_when_a_float_is_given_to_an_int_slider(ui, caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        ui.draw(lambda: thin_slider("Slice", 5.5, 0, 10, width=200, value_type="int"))

    assert "converted to int for integer slider" in caplog.text


@requires_imgui
def test_thin_slider_rejects_an_unknown_value_type(ui):
    with pytest.raises(ValueError, match="value_type must be either"):
        ui.draw(lambda: thin_slider("X", 1.0, 0.0, 2.0, value_type="decimal"))


@requires_imgui
@pytest.mark.parametrize("typed, expected", [("42", 42.0), ("900", 100.0)])
def test_thin_slider_accepts_a_typed_value_within_its_bounds(ui, typed, expected):
    state = {"value": 50.0}

    def render():
        changed, state["value"] = thin_slider(
            "", state["value"], 0.0, 100.0, width=200, text_format=".0f"
        )
        return changed

    ui.press_release(render, at=SLIDER_VALUE)
    for character in typed:
        ui.io.add_input_character(ord(character))
        ui.draw(render)
    ui.io.add_key_event(imgui.Key.enter, True)
    for _ in range(3):
        ui.draw(render)

    assert state["value"] == expected


@requires_imgui
@pytest.mark.parametrize("leave", ["enter", "click elsewhere"])
def test_thin_slider_keeps_its_precision_when_nothing_is_typed(ui, leave):
    state = {"value": 0.35321}

    def render():
        changed, value = thin_slider(
            "", state["value"], 0.1, 0.5, width=200, text_format=".2f"
        )
        if changed:
            state["value"] = value

    ui.press_release(render, at=SLIDER_VALUE)
    if leave == "enter":
        ui.io.add_key_event(imgui.Key.enter, True)
    else:
        ui.press_release(render, at=(300, 400))
    for _ in range(3):
        ui.draw(render)

    assert state["value"] == 0.35321


@requires_imgui
@pytest.mark.parametrize(
    "wheel, expected", [(True, (True, 52.0)), (False, (False, 50.0))]
)
def test_thin_slider_follows_the_wheel_only_when_asked(ui, wheel, expected):
    def render():
        return thin_slider("", 50.0, 0.0, 100.0, width=200, step=2, wheel=wheel)

    for _ in range(3):
        ui.draw(render, mouse=SLIDER_TRACK_MID)
    ui.io.add_mouse_wheel_event(0.0, 1.0)

    assert ui.draw(render) == expected


@requires_imgui
def test_thin_slider_uses_the_available_width_by_default(ui):
    assert ui.draw(lambda: thin_slider("Opacity", 25.0, 0.0, 100.0)) == (False, 25.0)


@requires_imgui
def test_two_disk_slider_is_unchanged_without_input(ui):
    assert ui.draw(
        lambda: two_disk_slider("Range", (20.0, 80.0), 0.0, 100.0, width=200)
    ) == (False, (20.0, 80.0))


@requires_imgui
def test_two_disk_slider_moves_the_nearest_thumb(ui):
    changed, (low, high) = ui.click(
        lambda: two_disk_slider("Range", (20.0, 80.0), 0.0, 100.0, width=200)
    )

    assert changed is True
    assert low > 20.0
    assert high == 80.0
    assert low < high


@requires_imgui
def test_two_disk_slider_keeps_the_thumbs_apart(ui):
    changed, (low, high) = ui.click(
        lambda: two_disk_slider(
            "Range", (20.0, 80.0), 0.0, 100.0, width=200, min_gap=40.0
        )
    )

    assert changed is True
    assert high - low >= 40.0


@requires_imgui
def test_two_disk_slider_returns_integers_for_an_int_range(ui):
    changed, (low, high) = ui.click(
        lambda: two_disk_slider("Size", (2, 8), 0, 10, width=200, value_type="int")
    )

    assert changed is True
    assert isinstance(low, int) and isinstance(high, int)


@requires_imgui
def test_two_disk_slider_warns_when_floats_are_given_to_an_int_range(ui, caplog):
    import logging

    with caplog.at_level(logging.WARNING):
        ui.draw(
            lambda: two_disk_slider(
                "Size", (2.5, 8.5), 0, 10, width=200, value_type="int"
            )
        )

    assert "converted to int for integer slider" in caplog.text


@requires_imgui
def test_two_disk_slider_rejects_an_unknown_value_type(ui):
    with pytest.raises(ValueError, match="value_type must be either"):
        ui.draw(lambda: two_disk_slider("R", (0.0, 1.0), 0.0, 1.0, value_type="ratio"))


@requires_imgui
def test_two_disk_slider_rejects_a_malformed_range(ui):
    with pytest.raises(ValueError, match="values must be a 2-item iterable"):
        ui.draw(lambda: two_disk_slider("R", (0.0, 0.5, 1.0), 0.0, 1.0))


@requires_imgui
def test_two_disk_slider_shows_display_values_and_a_unit(ui):
    assert ui.draw(
        lambda: two_disk_slider(
            "Length",
            (25.0, 75.0),
            0.0,
            100.0,
            width=200,
            value_unit="mm",
            display_values=(12.5, 87.5),
        )
    ) == (False, (25.0, 75.0))


@requires_imgui
def test_two_disk_slider_uses_the_available_width_by_default(ui):
    assert ui.draw(lambda: two_disk_slider("Range", (10.0, 90.0), 0.0, 100.0)) == (
        False,
        (10.0, 90.0),
    )


@requires_imgui
def test_loading_overlay_can_be_shown_and_hidden(ui):
    from imgui_bundle import imgui

    def show():
        imgui.open_popup("LoadingOverlay")
        return loading("LoadingOverlay", "Loading Files...", True)

    assert ui.draw(show) is None
    assert ui.draw(lambda: loading("LoadingOverlay", "Loading Files...", True)) is None
    assert ui.draw(lambda: loading("LoadingOverlay", "Loading Files...", False)) is None


@requires_imgui
def test_confirmation_dialog_reports_the_popup_state(ui):
    from imgui_bundle import imgui

    def opener():
        imgui.open_popup("Confirm##switch")

    assert ui.draw(lambda: open_confirmation_dialog("Confirm##switch", "Sure?")) == (
        "open"
    )
    ui.draw(opener)
    assert ui.draw(lambda: open_confirmation_dialog("Confirm##switch", "Sure?")) == (
        "already_open"
    )


@requires_imgui
def test_confirmation_dialog_accepts_custom_button_labels(ui):
    from imgui_bundle import imgui

    def opener():
        imgui.open_popup("Confirm##labels")

    ui.draw(opener)
    state = ui.draw(
        lambda: open_confirmation_dialog(
            "Confirm##labels", "Switch to tubes?", okay_text="Switch", cancel_text="No"
        )
    )

    assert state == "already_open"


@requires_imgui
def test_confirmation_dialog_without_cancel_centers_the_okay_button(ui):
    from imgui_bundle import imgui

    title = "Confirm##single"

    def dialog():
        return open_confirmation_dialog(title, "Sure?", cancel_text=None)

    def probe():
        dialog()
        popup = imgui.internal.find_window_by_name(title)
        padding = imgui.get_style().window_padding.y
        return (
            popup.pos.x + popup.size.x / 2,
            popup.pos.y + popup.size.y - padding - imgui.get_frame_height() / 2,
        )

    ui.draw(lambda: imgui.open_popup(title))
    for _ in range(3):
        ui.draw(dialog)
    position = ui.draw(probe)
    for _ in range(3):
        ui.draw(dialog, mouse=position)
    ui.draw(dialog, mouse=position, press=True)

    assert ui.draw(dialog, mouse=position) == "okay"
