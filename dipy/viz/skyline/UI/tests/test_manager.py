"""Tests for the Skyline sidebar, driven through real ImGui frames.

``UIWindow.render`` is executed against a live ImGui context, with the sections
supplied by a real offscreen ``Skyline`` viewer, so the sidebar draws the same
widgets it draws in the application.
"""

import logging
import time

import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest

from dipy.io.image import save_nifti
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.reconst.shm import real_sh_descoteaux, real_sh_tournier
from dipy.viz.lib import has_fury, has_imgui
from dipy.viz.skyline.compute import process_async_callbacks

if not (has_fury and has_imgui):
    pytest.skip(
        "Requires FURY and imgui_bundle",
        allow_module_level=True,
    )
else:
    from fury.actor import show_slices
    from fury.utils import create_sh_basis_matrix
    from imgui_bundle import imgui

    from dipy.viz.skyline.UI.elements import ROW_HEIGHT
    from dipy.viz.skyline.UI.manager import (
        _ERROR_TITLE,
        _GROUP_LABELS,
        _GROUP_ORDER,
        _MAX_ERROR_LINES,
        UIManager,
        UIWindow,
        _error_dialog_text,
    )
    from dipy.viz.skyline.app import skyline

AFFINE = np.eye(4)
SHAPE = (8, 9, 10)

# Hit points measured from real frames of the 400 pixels wide sidebar of
# ``_window``, without the slices unless told otherwise.
RESET_VIEW = (80, 70)
FIRST_GROUP_EYE = (370, 124)
SLICE_ROW_STEP = 32
# In the settings drawn by ``ui.draw``.
COLOR_BUTTON = (140, 128)
CLUSTER_BUTTONS = {
    "Select all": (130, 100),
    "Deselect all": (370, 100),
    "Expand": (130, 132),
    "Collapse": (370, 132),
    "Hide others": (130, 164),
    "Show all": (370, 164),
}


@pytest.fixture(scope="module")
def viewer(tmp_path_factory):
    """One real offscreen viewer holding every visualization type."""
    out_dir = tmp_path_factory.mktemp("skyline_ui")
    rng = np.random.default_rng(0)
    data = rng.random(SHAPE).astype(np.float32)
    mask = (data > 0.5).astype(np.uint8)
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32)
    lines = [
        np.array([[index * 0.1, 0.5 * t, 0.25 * t] for t in range(8)])
        for index in range(8)
    ]
    reference = nib.Nifti1Image(np.zeros(SHAPE, dtype=np.float32), AFFINE)
    sft = StatefulTractogram(lines, reference, Space.RASMM)

    peak_dirs = np.zeros((3, 3, 3, 5, 3), dtype=np.float32)
    peak_dirs[..., 0, 0] = 1.0
    peak_values = np.ones((3, 3, 3, 5), dtype=np.float32)

    n_coeffs = sum(2 * ell + 1 for ell in range(0, 9, 2))
    coeffs = np.zeros((2, 2, 2, n_coeffs), dtype=np.float32)
    coeffs[..., 0] = 1.0

    return skyline(
        visualizer_type="stealth",
        images=[(data, AFFINE, "vol.nii.gz")],
        peaks=[(peak_dirs, AFFINE, "peaks.pam5", peak_values)],
        rois=[(mask, AFFINE, "roi.nii.gz")],
        surfaces=[(vertices, faces, "surf.gii")],
        tractograms=[(sft, "tracts.trk")],
        sh_coeffs=[(coeffs, AFFINE, "odf")],
        out_dir=str(out_dir),
        out_stealth_png="sidebar.png",
    )


@pytest.fixture
def import_viewer(tmp_path):
    coeffs = np.tile(np.array([4, 0, 0.2, 0, -0.1, 0], dtype=np.float32), (2, 2, 2, 1))
    return skyline(
        visualizer_type="stealth",
        sh_coeffs=[(coeffs, AFFINE, "existing_odf")],
        out_dir=str(tmp_path),
        out_stealth_png="import.png",
    )


@pytest.fixture
def overlapping_images_viewer(tmp_path):
    data = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
    return skyline(
        visualizer_type="stealth",
        images=[
            (data, AFFINE, "first.nii.gz"),
            (data + 1, AFFINE, "second.nii.gz"),
        ],
        out_dir=str(tmp_path),
        out_stealth_png="overlapping.png",
    )


@pytest.fixture
def cluster_viewer(tmp_path):
    """Viewer with an ROI and four clusters of one streamline each."""
    lines = [
        np.array([[4.0 * index, 0.5 * t, 0.25 * t] for t in range(8)])
        for index in range(4)
    ]
    reference = nib.Nifti1Image(np.zeros((20, 8, 8), dtype=np.float32), AFFINE)
    return skyline(
        visualizer_type="stealth",
        tractograms=[(StatefulTractogram(lines, reference, Space.RASMM), "t.trk")],
        rois=[(np.ones(SHAPE, dtype=np.uint8), AFFINE, "roi.nii.gz")],
        is_cluster=True,
        cluster_thr=3.0,
        cluster_size_thr=0,
        cluster_length_thr=0,
        out_dir=str(tmp_path),
    )


def _window(**kwargs):
    kwargs.setdefault("logo_tex_ref", imgui.ImTextureRef())
    kwargs.setdefault("size", (400, 900))
    return UIWindow(kwargs.pop("title", "Image Controls"), **kwargs)


def _populate(window, viewer):
    for viz in viewer.visualizations:
        window.add(
            f"{viz.path}:{viz.name}",
            viz.render_row,
            settings_renderer=viz.render_settings,
            viz_type=viz.viz_type,
        )
    return window


def _row(is_selected, **kwargs):
    """Row of a layer that is never clicked."""
    return is_selected, False


def _click(ui, render, position):
    """Press and release the left button in frames of a top-level window."""
    for _ in range(3):
        ui.frame(render, mouse=position)
    ui.frame(render, mouse=position, press=True)
    for _ in range(2):
        ui.frame(render, mouse=position)


def _finish_loading(viewer):
    deadline = time.monotonic() + 10
    while viewer._loading_total and time.monotonic() < deadline:
        process_async_callbacks()
        viewer._drain_pending_visualizations()
        time.sleep(0.01)


def test_ui_manager_registers_windows_by_name(ui):
    manager = UIManager()
    window = _window()

    manager.add_window("sidebar", window)

    assert manager.windows == {"sidebar": window}


def test_ui_manager_starts_empty():
    assert UIManager().windows == {}


def test_uiwindow_defaults(ui):
    window = _window()

    assert window.title == "Image Controls"
    assert window.is_open is True
    assert window.pos == (0, 0)
    assert window.size == (400, 900)
    assert window.sections == {}
    assert window.selected_section is None
    assert window.request_file_dialog is False
    assert window._bg_color == (0, 0, 0)
    assert window._color_picker_popup_id == "bg_color_picker_popup##Image Controls"
    assert window._is_dialog_open is False


def test_uiwindow_replaces_missing_callbacks_with_no_ops(ui):
    window = _window()

    assert window.render_callback() is None
    assert window.file_dialog_callback() is None
    assert window.bg_color_callback() is None
    assert window.snapshot_callback() is None


def test_uiwindow_replaces_non_callable_callbacks_with_no_ops(ui):
    window = _window(
        render_callback="not callable",
        file_dialog_callback=3,
        bg_color_callback=None,
        snapshot_callback=[],
    )

    assert window.render_callback() is None
    assert window.file_dialog_callback() is None
    assert window.bg_color_callback() is None
    assert window.snapshot_callback() is None


def test_uiwindow_keeps_supplied_callbacks(ui):
    calls = []
    window = _window(render_callback=lambda: calls.append("render"))

    window.render_callback()

    assert calls == ["render"]


def test_add_selects_the_new_layer_and_opens_its_group(ui):
    window = _window()
    window.add("a:a", _row, viz_type="image")
    window._group_open["roi"] = False

    window.add("b:b", _row, viz_type="roi")

    assert list(window.sections) == ["a:a", "b:b"]
    assert window.selected_section == "b:b"
    assert window._group_open["roi"] is True


@pytest.mark.parametrize(
    "selected, removed, expected",
    [
        ("img2", "img2", "tract"),
        ("roi", "roi", "tract"),
        ("img1", "roi", "img1"),
    ],
)
def test_remove_selects_the_next_layer_of_the_list(ui, selected, removed, expected):
    window = _window()
    # Added in another order than the list shows them.
    for name, viz_type in (
        ("roi", "roi"),
        ("img1", "image"),
        ("tract", "tractography"),
        ("img2", "image"),
    ):
        window.add(name, _row, viz_type=viz_type)
    window.selected_section = selected

    window.remove(removed)

    assert removed not in window.sections
    assert window.selected_section == expected


def test_removing_the_only_layer_clears_the_selection(ui):
    window = _window()
    window.add("a:b", _row, viz_type="image")

    window.remove("a:b")

    assert window.sections == {}
    assert window.selected_section is None


def test_remove_is_a_noop_for_an_unknown_section(ui):
    window = _window()

    window.remove("never added")

    assert window.sections == {}


@pytest.mark.parametrize(
    "sh_basis, vector, evaluate_basis, legacy",
    [
        ("descoteaux07", [4, 0, 0.2, 0, -0.1, 0], real_sh_descoteaux, False),
        (
            "descoteaux07_legacy",
            [4, 0, -0.2, 0, -0.1, 0],
            real_sh_descoteaux,
            True,
        ),
        (
            "tournier07",
            [4, 0, -0.1 * np.sqrt(2), 0, -0.2 * np.sqrt(2), 0],
            real_sh_tournier,
            True,
        ),
        ("tournier19", [4, 0, -0.1, 0, -0.2, 0], real_sh_tournier, False),
    ],
)
def test_file_dialog_closed_imports_odfs_with_declared_basis(
    ui, tmp_path, import_viewer, sh_basis, vector, evaluate_basis, legacy
):
    data = np.tile(np.array(vector, dtype=np.float32), (2, 2, 2, 1))
    path = str(tmp_path / "selected_odf.nii.gz")
    save_nifti(path, data, AFFINE)
    existing_coeffs = import_viewer._sh_glyph_visualizations[0]._slicer.coeffs_4d.copy()
    existing_info = import_viewer._sh_glyph_visualizations[0]._info
    assert "Input SH basis: descoteaux07" in existing_info
    window = _populate(
        _window(
            file_dialog_callback=import_viewer._append_visualization, sh_basis=sh_basis
        ),
        import_viewer,
    )
    window._is_dialog_open = True
    ui.frame(window.render)
    window._sh_basis = (
        "descoteaux07_legacy" if sh_basis == "descoteaux07" else "descoteaux07"
    )

    window._file_dialog_closed(shm_coeffs=[path], sh_basis=sh_basis)
    _finish_loading(import_viewer)
    ui.frame(_populate(window, import_viewer).render)

    assert window._is_dialog_open is False
    glyphs = {glyph.path: glyph for glyph in import_viewer._sh_glyph_visualizations}
    assert set(glyphs) == {"existing_odf", path}
    assert f"Input SH basis: {sh_basis}" in glyphs[path]._info
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    vertices = np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )
    if legacy:
        with pytest.warns(PendingDeprecationWarning, match="The legacy .* basis"):
            source_basis, _, _ = evaluate_basis(2, theta, phi, legacy=True)
    else:
        source_basis, _, _ = evaluate_basis(2, theta, phi, legacy=False)
    standard_basis = create_sh_basis_matrix(vertices, 2)
    npt.assert_allclose(
        glyphs[path]._slicer.coeffs_4d @ standard_basis.T,
        data @ source_basis.T,
        atol=1e-6,
        rtol=1e-5,
    )
    npt.assert_array_equal(glyphs["existing_odf"]._slicer.coeffs_4d, existing_coeffs)
    assert glyphs["existing_odf"]._info == existing_info


def test_file_dialog_closed_imports_non_odf_selections(
    ui, tmp_path, import_viewer, caplog
):
    image = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
    roi = np.zeros(SHAPE, dtype=np.uint8)
    roi[2:5, 3:6, 4:7] = 1
    peak_dirs = np.zeros((2, 2, 2, 1, 3), dtype=np.float32)
    peak_dirs[..., 0] = 1
    image_path = str(tmp_path / "image.nii.gz")
    roi_path = str(tmp_path / "roi.nii.gz")
    peak_path = str(tmp_path / "peaks.nii.gz")
    for path, data in ((image_path, image), (roi_path, roi), (peak_path, peak_dirs)):
        save_nifti(path, data, AFFINE)
    existing_coeffs = import_viewer._sh_glyph_visualizations[0]._slicer.coeffs_4d.copy()
    existing_info = import_viewer._sh_glyph_visualizations[0]._info
    window = _populate(
        _window(file_dialog_callback=import_viewer._append_visualization), import_viewer
    )
    window._is_dialog_open = True
    ui.frame(window.render)

    with caplog.at_level(logging.ERROR):
        window._file_dialog_closed(
            filenames=[image_path],
            rois=[roi_path],
            peaks=[peak_path],
            sh_basis="unknown",
        )
        _finish_loading(import_viewer)
    ui.frame(_populate(window, import_viewer).render)

    assert window._is_dialog_open is False
    assert {viz.path for viz in import_viewer.visualizations} == {
        "existing_odf",
        image_path,
        roi_path,
        peak_path,
    }
    npt.assert_array_equal(import_viewer._image_visualizations[0].dwi, image)
    npt.assert_array_equal(import_viewer._roi_visualizations[0].roi, roi)
    npt.assert_array_equal(import_viewer._peak_visualizations[0].peaks, peak_dirs)
    npt.assert_array_equal(
        import_viewer._sh_glyph_visualizations[0]._slicer.coeffs_4d, existing_coeffs
    )
    assert import_viewer._sh_glyph_visualizations[0]._info == existing_info
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


@pytest.mark.parametrize("selection", [None, []])
def test_file_dialog_closed_cancellation_preserves_visualizations(
    ui, import_viewer, selection, caplog
):
    existing_visualizations = tuple(import_viewer.visualizations)
    existing_coeffs = import_viewer._sh_glyph_visualizations[0]._slicer.coeffs_4d.copy()
    existing_info = import_viewer._sh_glyph_visualizations[0]._info
    window = _populate(
        _window(file_dialog_callback=import_viewer._append_visualization), import_viewer
    )
    window._is_dialog_open = True
    ui.frame(window.render)

    with caplog.at_level(logging.ERROR):
        window._file_dialog_closed(
            filenames=selection,
            rois=selection,
            peaks=selection,
            shm_coeffs=selection,
            sh_basis="unknown",
        )
        _finish_loading(import_viewer)
    ui.frame(window.render)

    assert window._is_dialog_open is False
    assert tuple(import_viewer.visualizations) == existing_visualizations
    npt.assert_array_equal(
        import_viewer._sh_glyph_visualizations[0]._slicer.coeffs_4d, existing_coeffs
    )
    assert import_viewer._sh_glyph_visualizations[0]._info == existing_info
    assert not any(record.levelno >= logging.ERROR for record in caplog.records)


def test_update_bg_color_stores_and_notifies(ui):
    seen = []
    window = _window(bg_color_callback=seen.append)

    window._update_bg_color((0.2, 0.4, 0.6))

    assert window._bg_color == (0.2, 0.4, 0.6)
    assert seen == [(0.2, 0.4, 0.6)]


@pytest.mark.parametrize(
    "filenames,expected",
    [
        (["/tmp/skyline_snapshot.png"], "/tmp/skyline_snapshot.png"),
        ("/tmp/skyline_snapshot.png", "/tmp/skyline_snapshot.png"),
        (["/tmp/first.png", "/tmp/second.png"], "/tmp/first.png"),
    ],
)
def test_snapshot_dialog_closed_forwards_the_selected_path(ui, filenames, expected):
    captured = []
    window = _window(snapshot_callback=captured.append)

    window._snapshot_dialog_closed(filenames=filenames, rois=None, shm_coeffs=None)

    assert captured == [expected]


@pytest.mark.parametrize("filenames", [None, []])
def test_snapshot_dialog_closed_ignores_a_cancelled_dialog(ui, filenames):
    captured = []
    window = _window(snapshot_callback=captured.append)

    window._snapshot_dialog_closed(filenames=filenames)

    assert captured == []


def test_update_loader_toggles_the_overlay_and_message(ui):
    window = _window()

    window.update_loader(show=True, message="Loading Files...")

    assert window._show_loader is True
    assert window._loading_message == "Loading Files..."

    window.update_loader(show=False)

    assert window._show_loader is False
    assert window._loading_message == "Loading Files..."


def _error_dialog_is_open(ui, window):
    ui.frame(window.render)
    return ui.frame(lambda: (window.render(), imgui.is_popup_open(_ERROR_TITLE))[1])


def _error_dialog_okay_position(ui, window):
    for _ in range(3):
        ui.frame(window.render)

    def probe():
        window.render()
        dialog = imgui.internal.find_window_by_name(_ERROR_TITLE)
        padding = imgui.get_style().window_padding.y
        return (
            dialog.pos.x + dialog.size.x / 2,
            dialog.pos.y + dialog.size.y - padding - imgui.get_frame_height() / 2,
        )

    return ui.frame(probe)


def test_show_error_opens_a_dialog(ui):
    window = _window()
    assert not _error_dialog_is_open(ui, window)

    window.show_error(["Skyline cannot open 'FA.NII'"])

    assert _error_dialog_is_open(ui, window)


def test_show_error_keeps_the_lines_already_shown(ui):
    window = _window()

    window.show_error(["first"])
    window.show_error(["second"])

    assert window._error_messages == ["first", "second"]


def test_okay_closes_the_error_dialog(ui):
    window = _window()
    window.show_error(["Skyline cannot open 'FA.NII'"])
    position = _error_dialog_okay_position(ui, window)
    assert _error_dialog_is_open(ui, window)

    for _ in range(3):
        ui.frame(window.render, mouse=position)
    ui.frame(window.render, mouse=position, press=True)
    ui.frame(window.render, mouse=position)

    assert not _error_dialog_is_open(ui, window)
    assert window._error_messages == []


def test_okay_closes_the_error_dialog_while_the_file_menu_is_requested(ui):
    window = _window()
    window.request_file_dialog = True
    window.show_error(["Skyline cannot open 'notes.txt'"])
    position = _error_dialog_okay_position(ui, window)

    for _ in range(3):
        ui.frame(window.render, mouse=position)
    ui.frame(window.render, mouse=position, press=True)
    ui.frame(window.render, mouse=position)

    assert window._error_messages == []


def test_error_dialog_waits_for_the_loader(ui):
    window = _window()
    window.update_loader(show=True)
    window.show_error(["Skyline cannot open 'FA.NII'"])
    assert not _error_dialog_is_open(ui, window)

    window.update_loader(show=False)

    assert _error_dialog_is_open(ui, window)


def test_error_dialog_text_lists_every_line_within_the_limit():
    messages = [f"error {index}" for index in range(_MAX_ERROR_LINES)]

    assert _error_dialog_text(messages) == "\n".join(messages)


def test_error_dialog_text_counts_the_lines_over_the_limit():
    messages = [f"error {index}" for index in range(_MAX_ERROR_LINES + 5)]

    lines = _error_dialog_text(messages).splitlines()

    assert lines[:-1] == messages[:_MAX_ERROR_LINES]
    assert lines[-1] == "... and 5 more, see the log"


@pytest.mark.parametrize("name", ["notes.txt", "FA.NII"])
def test_dropping_a_file_skyline_cannot_open_shows_a_dialog(
    ui, import_viewer, tmp_path, name
):
    window = _window()
    import_viewer.UI_window = window
    assert not _error_dialog_is_open(ui, window)
    (tmp_path / name).write_text("x")

    import_viewer.handle_drop([str(tmp_path / name)])

    assert _error_dialog_is_open(ui, window)


def test_render_draws_an_empty_sidebar(ui):
    window = _window()

    ui.frame(window.render)
    ui.frame(window.render)

    assert window.sections == {}


def test_render_emits_geometry(ui):
    window = _window()

    ui.frame(window.render)
    ui.frame(window.render)
    draw_data = imgui.get_draw_data()

    assert draw_data.total_vtx_count > 0


def test_render_draws_every_visualization_section(ui, viewer):
    window = _populate(_window(), viewer)

    for _ in range(3):
        ui.frame(window.render)

    assert len(window.sections) == len(viewer.visualizations)


def test_render_draws_the_settings_of_every_visualization_type(ui, viewer):
    window = _populate(_window(), viewer)
    vertex_counts = []

    for name in window.sections:
        window.selected_section = name
        for _ in range(3):
            ui.frame(window.render)
        assert window.selected_section == name
        vertex_counts.append(imgui.get_draw_data().total_vtx_count)

    window.selected_section = None
    for _ in range(3):
        ui.frame(window.render)
    assert min(vertex_counts) > imgui.get_draw_data().total_vtx_count
    assert {viz_type for *_, viz_type in window.sections.values()} == {
        "image",
        "peak",
        "roi",
        "surface",
        "tractography",
        "sh_glyph",
    }


def test_clicking_an_image_row_selects_it_and_brings_it_to_the_front(
    ui, overlapping_images_viewer
):
    viewer = overlapping_images_viewer
    first, second = viewer._image_visualizations
    window = _window()
    header_geometry = {}
    section_names = {}
    base_poses = {}

    def slice_planes(image):
        return np.asarray(
            [
                child.plane if hasattr(child, "plane") else child.material.plane
                for child in image.actor.children
            ]
        )

    def register_image(image):
        section_name = f"{image.path}:{image.name}"
        section_names[image] = section_name

        def render_image(is_selected, **kwargs):
            start = imgui.get_cursor_screen_pos()
            header_geometry[image] = (start.x, start.y)
            return image.render_row(is_selected, **kwargs)

        window.add(
            section_name,
            render_image,
            settings_renderer=image.render_settings,
            viz_type="image",
        )
        show_slices(image.actor, image.state)
        base_poses[image] = slice_planes(image).copy()

    register_image(first)
    register_image(second)
    viewer._arrange_image_actors()

    def render():
        window.render()
        viewer._arrange_image_actors()

    def click_row(image):
        for _ in range(3):
            ui.frame(render)
        x, y = header_geometry[image]
        position = (x + 70, y + 14)
        for _ in range(3):
            ui.frame(render, mouse=position)
        ui.frame(render, mouse=position, press=True)
        ui.frame(render, mouse=position)

    def assert_front_and_base(front, back):
        assert viewer.active_image is front
        np.testing.assert_allclose(slice_planes(back), base_poses[back])
        np.testing.assert_allclose(slice_planes(front)[:, :3], base_poses[front][:, :3])
        np.testing.assert_allclose(
            slice_planes(front)[:, 3], base_poses[front][:, 3] + 0.01
        )

    click_row(first)
    assert_front_and_base(first, second)
    assert window.selected_section == section_names[first]

    click_row(second)
    assert_front_and_base(second, first)
    assert window.selected_section == section_names[second]


def test_only_groups_of_several_layers_get_a_heading(ui):
    window = _window()
    tops = {}
    indents = {}

    def add(name, viz_type):
        def row(is_selected, **kwargs):
            tops[name] = imgui.get_cursor_pos_y()
            indents[name] = kwargs["indent"]
            imgui.dummy((0, ROW_HEIGHT))
            return is_selected, False

        window.add(name, row, viz_type=viz_type)

    for name, viz_type in (("a", "image"), ("b", "image"), ("c", "roi")):
        add(name, viz_type)
    ui.frame(window.render)
    row_step = tops["b"] - tops["a"]
    top_below_heading = tops["a"]

    assert tops["c"] - tops["b"] == row_step
    assert indents == {"a": True, "b": True, "c": False}
    window.remove("b")
    ui.frame(window.render)
    assert top_below_heading - tops["a"] == row_step
    assert set(_GROUP_LABELS) == set(_GROUP_ORDER)


def test_the_last_layer_of_a_collapsed_group_stays_in_the_list(ui):
    window = _window()
    drawn = []

    def row(is_selected, **kwargs):
        drawn.append(kwargs["indent"])
        return is_selected, False

    window.add("a", row, viz_type="image")
    window.add("b", row, viz_type="image")
    window._group_open["image"] = False
    ui.frame(window.render)
    assert drawn == []

    window.remove("b")
    ui.frame(window.render)

    assert drawn == [False]


def test_reset_view_button_needs_a_layer(ui):
    resets = []
    window = _window(reset_view_callback=lambda: resets.append(True))
    _click(ui, window.render, RESET_VIEW)
    assert resets == []

    window.add("tracts", _row, viz_type="tractography")
    _click(ui, window.render, RESET_VIEW)
    assert resets == [True]


def test_tab_and_the_buttons_hide_and_show_the_sidebar(ui):
    widths = []
    window = _window(toggle_callback=lambda: widths.append(window.width))
    window.add("a", _row, viz_type="image")

    def press_tab():
        ui.io.add_key_event(imgui.Key.tab, True)
        ui.frame(window.render)
        ui.io.add_key_event(imgui.Key.tab, False)
        ui.frame(window.render)

    press_tab()
    assert widths == [0]
    assert _is_drawn("Show panel")
    assert not _is_drawn("Image Controls")

    # A hidden sidebar must always offer a way back to the mouse.
    _click(ui, window.render, (32, 32))

    assert widths == [0, 400]
    assert _is_drawn("Image Controls")
    assert not _is_drawn("Show panel")


def test_tab_leaves_the_sidebar_open_under_a_popup(ui):
    window = _window()

    def render():
        window.render()
        if not imgui.is_popup_open("picker"):
            imgui.open_popup("picker")
        if imgui.begin_popup("picker"):
            imgui.end_popup()

    for _ in range(2):
        ui.frame(render)
    ui.io.add_key_event(imgui.Key.tab, True)
    ui.frame(render)

    assert window.is_open


@pytest.mark.parametrize("key", ["tab", "escape"])
def test_shortcuts_leave_the_sidebar_alone_in_a_text_field(ui, key):
    window = _window()
    window.add("vol", _row, viz_type="image")
    window.toggle_roi_drawing()

    def render():
        window.render()
        imgui.begin("editor")
        if not imgui.is_any_item_active():
            imgui.set_keyboard_focus_here()
        imgui.input_text("text", "typing")
        imgui.end()

    for _ in range(3):
        ui.frame(render)
    ui.io.add_key_event(getattr(imgui.Key, key), True)
    ui.frame(render)

    assert window.is_open
    assert window.roi_drawing


def test_each_layer_keeps_the_scroll_position_of_its_settings(ui):
    window = _window()
    scrolled = {}

    def add(name):
        def settings():
            scrolled[name] = imgui.get_scroll_y()
            imgui.dummy((0, 3000))

        window.add(name, _row, settings_renderer=settings, viz_type="image")

    add("a")
    add("b")
    for _ in range(3):
        ui.frame(window.render, mouse=(200, 700))
    ui.io.add_mouse_wheel_event(0.0, -3.0)
    for _ in range(3):
        ui.frame(window.render)
    position = scrolled["b"]
    assert position > 0

    window.selected_section = "a"
    for _ in range(2):
        ui.frame(window.render)
    assert scrolled["a"] == 0
    window.selected_section = "b"
    for _ in range(2):
        ui.frame(window.render)
    assert scrolled["b"] == position


def test_scrolling_the_layer_list_does_not_change_its_height(ui):
    window = _window()

    def row(is_selected, **kwargs):
        imgui.dummy((0, ROW_HEIGHT))
        return is_selected, False

    for index in range(40):
        window.add(str(index), row, viz_type="roi")
    window._scroll_to_selection = False
    for _ in range(3):
        ui.frame(window.render, mouse=(200, 200))
    height = window._layers_height
    ui.io.add_mouse_wheel_event(0.0, -5.0)
    for _ in range(3):
        ui.frame(window.render)

    assert window._layers_height == height


def test_clicking_another_layer_draws_the_previous_settings_once_more(ui):
    clicked = []
    drawn = []
    window = _window()
    for name in ("a", "b"):
        window.add(
            name,
            lambda is_selected, *, _name=name, **_: (
                is_selected or _name in clicked,
                False,
            ),
            settings_renderer=lambda _name=name: drawn.append(_name),
            viz_type="image",
        )

    ui.frame(window.render)
    clicked.append("a")
    ui.frame(window.render)
    clicked.clear()
    ui.frame(window.render)

    assert drawn == ["b", "b", "a"]


def test_the_eye_of_a_collapsed_group_hides_its_layers(ui, overlapping_images_viewer):
    window = _populate(_window(), overlapping_images_viewer)
    window._group_open["image"] = False
    actors = [viz.actor for viz in overlapping_images_viewer.visualizations]

    for visible in (False, True):
        _click(ui, window.render, FIRST_GROUP_EYE)
        assert [actor.visible for actor in actors] == [visible, visible]


def test_a_layer_loaded_into_a_hidden_group_is_the_only_one_shown(
    ui, overlapping_images_viewer
):
    first, second = overlapping_images_viewer._image_visualizations
    window = _window()
    window.add("first", first.render_row, viz_type="image")
    window._group_visible["image"] = False
    ui.frame(window.render)
    assert not first.actor.visible

    window.add("second", second.render_row, viz_type="image")
    ui.frame(window.render)

    assert second.actor.visible
    assert not first.actor.visible


def test_the_image_selected_after_a_removal_is_the_active_one(ui, tmp_path):
    data = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
    viewer = skyline(
        visualizer_type="stealth",
        images=[(data, AFFINE, name) for name in ("first", "second", "third")],
        out_dir=str(tmp_path),
    )
    first, second, _ = viewer._image_visualizations
    viewer.UI_window = window = _populate(_window(), viewer)
    viewer.active_image = first
    window.selected_section = f"{first.path}:{first.name}"

    window.remove(window.selected_section)
    viewer._refresh_ui()

    assert window.selected_section == f"{second.path}:{second.name}"
    assert viewer.active_image is second


@pytest.mark.parametrize("selected", ["another layer", "in a collapsed group"])
def test_a_changed_threshold_applies_once_it_settles(ui, cluster_viewer, selected):
    cluster = cluster_viewer._tractogram_visualizations[0]
    window = _populate(_window(), cluster_viewer)
    if selected == "another layer":
        viz = cluster_viewer._roi_visualizations[0]
    else:
        viz = cluster
        window.add("other.trk", _row, viz_type="tractography")
        window._group_open["tractography"] = False
    window.selected_section = f"{viz.path}:{viz.name}"
    cluster._pending_thr = 10.0
    cluster._thr_changed_at = time.monotonic()

    ui.frame(window.render)
    assert len(cluster._clusters) == 4
    cluster._thr_changed_at -= 1.0
    ui.frame(window.render)

    assert cluster.thr == 10.0
    assert len(cluster._clusters) < 4


def test_cluster_buttons_act_on_the_selected_clusters(ui, cluster_viewer):
    cluster = cluster_viewer._tractogram_visualizations[0]

    def press(label):
        ui.press_release(cluster.render_widgets, at=CLUSTER_BUTTONS[label])

    def values(key):
        return [state[key] for state in cluster._cluster_state.values()]

    def shown():
        return [centroid.visible for centroid in cluster._cluster_state]

    assert len(cluster._cluster_state) == 4

    # Disabled while nothing is selected, as it would hide everything.
    press("Hide others")
    assert shown() == [True] * 4
    press("Select all")
    assert values("selected") == [True] * 4
    press("Expand")
    assert values("expanded") == [True] * 4
    press("Collapse")
    assert values("expanded") == [False] * 4
    press("Deselect all")
    assert values("selected") == [False] * 4

    next(iter(cluster._cluster_state.values()))["selected"] = True
    press("Hide others")
    assert shown() == [True, False, False, False]
    press("Show all")
    assert shown() == [True] * 4


def test_more_adds_settings_to_every_kind_of_layer(ui, viewer, cluster_viewer):
    layers = [*viewer.visualizations, *cluster_viewer._tractogram_visualizations]
    kinds = set()

    for viz in layers:

        def drawn_height(viz=viz):
            top = imgui.get_cursor_pos_y()
            viz.render_settings()
            return imgui.get_cursor_pos_y() - top

        if not viz._has_more_widgets:
            continue
        kinds.add(type(viz).__name__)
        closed = ui.draw(drawn_height)
        viz._more_open.add(viz.viz_type)
        try:
            assert ui.draw(drawn_height) > closed, viz.name
        finally:
            viz._more_open.clear()

    assert kinds == {
        "Image3D",
        "Peak3D",
        "SHGlyph3D",
        "Streamline3D",
        "ClusterStreamline3D",
    }


def test_closing_the_color_picker_unchanged_keeps_the_direction_colors(ui, viewer):
    tracts = viewer._tractogram_visualizations[0]

    ui.press_release(tracts.render_widgets, at=COLOR_BUTTON)
    ui.draw(tracts.render_widgets)
    assert tracts._color_picker_open
    ui.press_release(tracts.render_widgets, at=(480, 880))
    ui.draw(tracts.render_widgets)

    assert not tracts._color_picker_open
    assert tracts.color == "direction"


@pytest.mark.parametrize("text, buan", [("#0000FF", False), ("By p-value", True)])
def test_reset_colors_button_restores_the_original_colors(
    ui, viewer, tmp_path, text, buan
):
    tracts = viewer._tractogram_visualizations[0]
    if buan:
        np.save(tmp_path / "pvalues.npy", np.linspace(0, 1, 20))
        tracts.handle_color_change([str(tmp_path / "pvalues.npy")])
    else:
        tracts.color = tracts._draft_color = (0.0, 0.0, 1.0)
    # The button follows the color button: a swatch, a gap, the text and margins.
    text_width = ui.draw(lambda: imgui.calc_text_size(text).x)
    left = 120 + 18 + 6 + text_width + 20 + 4

    ui.press_release(tracts.render_widgets, at=(left + ROW_HEIGHT / 2, COLOR_BUTTON[1]))

    assert tracts.color == "direction"
    assert tracts._buan_pvals_file is None
    assert tracts._buan_pvals_data is None


@pytest.mark.parametrize("kind", ["_image_visualizations", "_peak_visualizations"])
def test_more_stays_open_when_selecting_another_layer(ui, slice_viewer, kind):
    layers = getattr(slice_viewer, kind)
    first, last = layers[0], layers[-1]

    def drawn_height(viz):
        def render():
            top = imgui.get_cursor_pos_y()
            viz.render_settings()
            return imgui.get_cursor_pos_y() - top

        return ui.draw(render)

    closed = drawn_height(first)
    first._more_open.add(first.viz_type)
    try:
        assert drawn_height(first) > closed
        assert drawn_height(last) == drawn_height(first)
    finally:
        first._more_open.clear()
    assert drawn_height(last) == closed


def test_render_draws_sections_with_an_unrecognised_type(ui):
    window = _window()
    calls = []

    def section(is_selected, **kwargs):
        calls.append(kwargs)
        return is_selected, False

    window.add("misc:thing", section, viz_type="not-a-known-group")

    for _ in range(2):
        ui.frame(window.render)

    assert calls == [{}, {}]
    assert window._group_open == {}


def _removed_settings():
    """Settings whose remove button is pressed."""
    return True


def test_render_removes_the_selected_layer_when_its_settings_ask(ui):
    refreshes = []
    window = _window(render_callback=lambda: refreshes.append("refresh"))
    window.add("kept:Image", _row, viz_type="image")
    window.add(
        "gone:Image", _row, settings_renderer=_removed_settings, viz_type="image"
    )

    ui.frame(window.render)
    ui.frame(window.render)

    assert list(window.sections) == ["kept:Image"]
    assert window.selected_section == "kept:Image"
    assert refreshes == ["refresh"]


def test_render_removes_layers_without_a_render_callback(ui):
    window = _window()
    window.add(
        "gone:Image", _row, settings_renderer=_removed_settings, viz_type="image"
    )

    ui.frame(window.render)
    ui.frame(window.render)

    assert window.sections == {}


def test_render_shows_the_loading_overlay(ui):
    window = _window()
    window.update_loader(show=True, message="Loading Files...")

    for _ in range(3):
        ui.frame(window.render)

    assert window._show_loader is True


def _is_drawn(name):
    window = imgui.internal.find_window_by_name(name)
    return window is not None and window.active


def test_welcome_panel_is_shown_only_while_files_are_requested(ui):
    window = _window()
    window.request_file_dialog = True
    ui.frame(window.render)
    assert _is_drawn("Welcome")

    window.update_loader(show=True)
    for _ in range(2):
        ui.frame(window.render)
    assert not _is_drawn("Welcome")

    window.update_loader(show=False)
    window.request_file_dialog = False
    for _ in range(2):
        ui.frame(window.render)
    assert not _is_drawn("Welcome")


def test_escape_ends_roi_drawing(ui):
    states = []
    window = _window(draw_roi_callback=states.append)
    window.add("vol", _row, viz_type="image")
    window.toggle_roi_drawing()
    ui.frame(window.render)
    assert _is_drawn("Drawing ROI")

    ui.io.add_key_event(imgui.Key.escape, True)
    ui.frame(window.render)

    assert states == [True, False]
    assert window.roi_drawing is False


def test_showing_one_layer_of_a_hidden_group_shows_only_that_layer(
    ui, overlapping_images_viewer
):
    first, second = overlapping_images_viewer._image_visualizations
    window = _populate(_window(), overlapping_images_viewer)
    window._group_visible["image"] = False
    for _ in range(3):
        ui.frame(window.render)
    assert not first.actor.visible and not second.actor.visible

    row = {}
    render_row = first.render_row

    def spy(is_selected, **kwargs):
        start = imgui.get_cursor_screen_pos()
        row["eye"] = (start.x + imgui.get_content_region_avail().x - 14, start.y + 14)
        return render_row(is_selected, **kwargs)

    first.render_row = spy
    try:
        name = f"{first.path}:{first.name}"
        _, settings, viz_type = window._sections[name]
        window._sections[name] = (spy, settings, viz_type)
        for _ in range(2):
            ui.frame(window.render)
        for _ in range(3):
            ui.frame(window.render, mouse=row["eye"])
        ui.frame(window.render, mouse=row["eye"], press=True)
        ui.frame(window.render, mouse=row["eye"])
    finally:
        del first.render_row

    assert window._group_visible["image"] is True
    assert first.actor.visible
    assert not second.actor.visible


def test_render_tracks_the_background_color_picker_state(ui):
    window = _window()

    ui.frame(window.render)
    ui.frame(window.render)

    assert window._color_picker_open is False
    assert window._draft_color == window._bg_color


@pytest.fixture
def slice_viewer(tmp_path):
    data = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
    peaks = np.zeros((*SHAPE, 1, 3), dtype=np.float32)
    peaks[..., 0, 0] = 1
    coeffs = np.zeros((*SHAPE, 45), dtype=np.float32)
    coeffs[..., 0] = 1
    return skyline(
        visualizer_type="stealth",
        images=[(data, AFFINE, "first"), (data + 1, AFFINE, "second")],
        peaks=[(peaks, AFFINE, "peaks", np.ones((*SHAPE, 1), dtype=np.float32))],
        sh_coeffs=[(coeffs, AFFINE, "odf")],
        out_dir=str(tmp_path),
    )


# A hint above the slices moves them down while no layer is synchronized.
@pytest.mark.parametrize("synchronized, sagittal_y", [(True, 128), (False, 168)])
def test_global_slices_remain_interactive_with_collapsed_groups(
    ui, slice_viewer, synchronized, sagittal_y
):
    sagittal_eye = (370, sagittal_y)
    viewer = slice_viewer
    first, second = viewer._image_visualizations
    peak = viewer._peak_visualizations[0]
    glyph = viewer._sh_glyph_visualizations[0]
    for viz in viewer.visualizations:
        viz._synchronize = synchronized
    peak._synchronize = False
    before = [np.array(viz.state).copy() for viz in viewer.visualizations]
    window = _populate(
        _window(
            slice_controls_callback=viewer._get_global_slice_controls,
            slice_position_callback=viewer._set_global_slice_position,
            slice_visibility_callback=viewer._set_global_slice_visibility,
        ),
        viewer,
    )
    window._group_open.update(image=False, peak=False, sh_glyph=False)
    selection = window.selected_section
    groups = window._group_open.copy()

    def render():
        viewer._is_drawing_ui = True
        try:
            window.render()
        finally:
            viewer._is_drawing_ui = False
        viewer._flush_pending_sync_requests()
        viewer._flush_pending_scene_ops()
        viewer._arrange_image_actors()

    def assert_visibility(expected):
        for image in (first, second):
            assert [child.visible for child in image.actor.children] == expected
        for chunk in peak.actor.children:
            assert list(chunk.material.visibility) == expected
        material = glyph._slicer._glyph_actor.material
        assert [material.vis_x, material.vis_y, material.vis_z] == expected

    for _ in range(3):
        ui.frame(render)
    assert_visibility([True, True, True])
    _click(ui, render, sagittal_eye)
    assert_visibility([False, True, True])
    first.set_slice_visibility([True, True, True])
    ui.frame(render)
    assert viewer._get_global_slice_controls()[3] == [True, True, True]
    assert [child.visible for child in second.actor.children] == [False, True, True]
    assert glyph._slicer._glyph_actor.material.vis_x == 0
    _click(ui, render, sagittal_eye)
    assert_visibility([False, True, True])
    _click(ui, render, sagittal_eye)
    assert_visibility([True, True, True])

    # Rows are: name (76), track, value (one digit and 8), eye (28), with gaps of
    # 4, between margins of 16. The thumb stays 6 inside the track.
    value_width = ui.draw(lambda: imgui.calc_text_size("0").x) + 8
    track_left = 16 + 80 + 6
    track_right = 400 - 16 - 32 - value_width - 4 - 6
    slider_position = (
        track_left + (track_right - track_left) / SHAPE[1],
        sagittal_y + SLICE_ROW_STEP,
    )
    _click(ui, render, slider_position)
    if synchronized:
        for viz in (first, second, glyph):
            assert viz.state[1] == 1
        np.testing.assert_allclose(first.actor.children[1].material.plane[3], 1.001)
        np.testing.assert_allclose(second.actor.children[1].material.plane[3], 1.011)
        assert glyph._slicer._glyph_actor.material.active_slice_y == 1
    else:
        for viz, state in zip(viewer.visualizations, before):
            np.testing.assert_array_equal(viz.state, state)
    np.testing.assert_array_equal(peak.state, before[2])
    for chunk in peak.actor.children:
        np.testing.assert_array_equal(chunk.cross_section, np.round(before[2]))
    assert window.selected_section == selection
    assert window._group_open == groups


def _add_image_section(window):
    window.add("vol.nii.gz:vol", _row, viz_type="image")


def test_toggle_roi_drawing_needs_a_loaded_image(ui):
    states = []
    window = _window(draw_roi_callback=states.append)

    window.toggle_roi_drawing()

    assert window.roi_drawing is False
    assert states == []


def test_toggle_roi_drawing_flips_and_reports_the_state(ui):
    states = []
    window = _window(draw_roi_callback=states.append)
    _add_image_section(window)

    window.toggle_roi_drawing()
    window.toggle_roi_drawing()

    assert states == [True, False]
    assert window.roi_drawing is False


def test_removing_the_last_image_turns_roi_drawing_off(ui):
    states = []
    window = _window(draw_roi_callback=states.append)
    _add_image_section(window)
    window.add("roi:roi", _row, viz_type="roi")
    window.toggle_roi_drawing()

    window.remove("roi:roi")
    assert window.roi_drawing is True
    window.remove("vol.nii.gz:vol")

    assert window.roi_drawing is False
    assert states == [True, False]


@pytest.mark.parametrize(
    "kind",
    ["_image_visualizations", "_peak_visualizations", "_sh_glyph_visualizations"],
)
def test_synchronized_views_hide_their_own_slice_sliders(ui, slice_viewer, kind):
    viz = getattr(slice_viewer, kind)[0]

    def drawn_height():
        def render():
            top = imgui.get_cursor_pos_y()
            viz.render_more_widgets()
            return imgui.get_cursor_pos_y() - top

        return ui.draw(render)

    viz._synchronize = False
    own_sliders = drawn_height()
    viz._synchronize = True
    global_sliders_only = drawn_height()

    assert own_sliders - global_sliders_only >= 3 * 26
