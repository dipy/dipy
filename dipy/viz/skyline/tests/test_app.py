"""Real end-to-end tests for the Skyline viewer.

Every test drives a genuine offscreen (``stealth``) ``Skyline`` instance built
from real volumes, tractograms, peaks and surfaces. Nothing here fabricates a
stand-in for the viewer or its visualizations.
"""

import gc
import logging
import os
import time
import weakref

import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest

from dipy.data import default_sphere
from dipy.desktop.constants import MAX_FILES
from dipy.direction.peaks import PeaksAndMetrics
from dipy.io.image import save_nifti
from dipy.io.peaks import load_pam, save_pam
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import save_tractogram
from dipy.reconst.shm import real_sh_descoteaux, real_sh_tournier
from dipy.viz.lib import Image, has_fury, has_pygfx
from dipy.viz.skyline.compute import process_async_callbacks

if has_pygfx:
    from fury.actor import Line
    from fury.window import render_screens, set_camera_from_axis, update_camera
    from pygfx.objects import KeyboardEvent, PointerEvent

if not has_fury:
    pytest.skip("Requires FURY", allow_module_level=True)
else:
    from fury.lib import PointerEvent

    from dipy.viz import skyline, skyline_from_files
    from dipy.viz.skyline.UI.manager import UIWindow
    from dipy.viz.skyline.UI.theme import SIDEBAR_WIDTH
    from dipy.viz.skyline.app import Skyline
    from dipy.viz.skyline.render.image import Image3D
    from dipy.viz.skyline.render.peak import Peak3D
    from dipy.viz.skyline.render.roi import ROI3D
    from dipy.viz.skyline.render.sh_slicer import SHGlyph3D
    from dipy.viz.skyline.render.streamline import ClusterStreamline3D, Streamline3D
    from dipy.viz.skyline.render.surface import Surface

AFFINE = np.eye(4)
SHAPE = (8, 9, 10)


class _FailingBeforeRenderSkyline(Skyline):
    def before_render(self):
        super().before_render()
        raise RuntimeError("before-render failure")


def _volume(seed=0, shape=SHAPE):
    return np.random.default_rng(seed).random(shape).astype(np.float32)


def _image_input(name="vol.nii.gz", seed=0, shape=SHAPE):
    return (_volume(seed=seed, shape=shape), AFFINE, name)


def _roi_input(name="roi.nii.gz"):
    return ((_volume(seed=1) > 0.5).astype(np.uint8), AFFINE, name)


def _surface_input(name="surf.gii"):
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32)
    return (vertices, faces, name)


def _streamlines(n_lines=6):
    rng = np.random.default_rng(7)
    lines = []
    for index in range(n_lines):
        start = rng.random(3) * 2.0
        direction = np.array([1.0, 0.5, 0.25]) * (1 + index * 0.1)
        lines.append(np.array([start + direction * t for t in range(8)]))
    return lines


def _sft(n_lines=6):
    reference = nib.Nifti1Image(np.zeros(SHAPE, dtype=np.float32), AFFINE)
    return StatefulTractogram(_streamlines(n_lines), reference, Space.RASMM)


def _tractogram_input(name="tracts.trk", n_lines=6):
    return (_sft(n_lines), name)


def _peak_input(name="peaks.pam5"):
    dirs = np.zeros((3, 3, 3, 5, 3), dtype=np.float32)
    dirs[..., 0, 0] = 1.0
    return (dirs, AFFINE, name, np.ones((3, 3, 3, 5), dtype=np.float32))


def _sh_coeffs(shape=(2, 2, 2), l_max=8):
    n_coeffs = sum(2 * ell + 1 for ell in range(0, l_max + 1, 2))
    coeffs = np.zeros((*shape, n_coeffs), dtype=np.float32)
    coeffs[..., 0] = 1.0
    return coeffs


def _sh_input(name="odf"):
    return (_sh_coeffs(), AFFINE, name)


def _pam5_with_sh_coeffs(path, coeffs):
    n_vertices = default_sphere.vertices.shape[0]
    pam = PeaksAndMetrics()
    pam.affine = AFFINE
    pam.peak_dirs = np.zeros((2, 2, 2, 5, 3), dtype=np.float32)
    pam.peak_dirs[..., 0, 0] = 1.0
    pam.peak_values = np.ones((2, 2, 2, 5), dtype=np.float32)
    pam.peak_indices = np.zeros((2, 2, 2, 5), dtype=np.int32)
    pam.shm_coeff = coeffs
    pam.sphere = default_sphere
    pam.B = np.zeros((coeffs.shape[-1], n_vertices), dtype=np.float32)
    pam.total_weight = 0.5
    pam.ang_thr = 45.0
    pam.gfa = np.zeros((2, 2, 2), dtype=np.float32)
    pam.qa = np.zeros((2, 2, 2, 5), dtype=np.float32)
    pam.odf = np.zeros((2, 2, 2, n_vertices), dtype=np.float32)
    save_pam(str(path), pam, affine=AFFINE)


@pytest.fixture
def make_skyline(tmp_path):
    """Build real offscreen ``Skyline`` viewers that render into ``tmp_path``."""

    def _make(**kwargs):
        kwargs.setdefault("visualizer_type", "stealth")
        kwargs.setdefault("out_dir", str(tmp_path))
        return skyline(**kwargs)

    return _make


@pytest.fixture
def image_skyline(make_skyline):
    return make_skyline(images=[_image_input()])


SHIFTED_SCALED_AFFINE = np.array(
    [
        [2.0, 0.0, 0.0, 2.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, -2.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


@pytest.fixture
def two_grids_skyline(make_skyline):
    """An identity-grid image and a 2 mm shifted grid image of the same space."""
    shifted = (_volume(seed=1), SHIFTED_SCALED_AFFINE, "shifted.nii.gz")
    viewer = make_skyline(images=[_image_input("identity.nii.gz"), shifted])
    return viewer, *viewer._image_visualizations


def _click(image, voxel):
    image.actor.handle_event(
        PointerEvent(type="pointer_down", x=0, y=0, pick_info={"index": voxel})
    )


def test_stealth_viewer_writes_the_requested_png(tmp_path, make_skyline):
    make_skyline(images=[_image_input()], out_stealth_png="shot.png")

    assert (tmp_path / "shot.png").is_file()
    assert (tmp_path / "shot.png").stat().st_size > 0


def test_stealth_viewers_are_collected_after_capture(tmp_path, make_skyline):
    for iteration in range(3):
        filename = f"capture-{iteration}.png"
        viewer = make_skyline(images=[_image_input()], out_stealth_png=filename)
        with Image.open(tmp_path / filename) as image:
            pixels = np.asarray(image.convert("RGB"))
            assert np.any(pixels != pixels[0, 0])
        del pixels
        watched = [
            weakref.ref(viewer),
            weakref.ref(viewer.window),
            weakref.ref(viewer.window.renderer),
            weakref.ref(viewer.window.window),
        ]
        assert viewer.window.window.get_closed()
        del viewer
        gc.collect()
        assert all(ref() is None for ref in watched)


def test_stealth_viewer_defaults_to_the_dipy_skyline_filename(tmp_path, make_skyline):
    make_skyline(images=[_image_input()])

    assert (tmp_path / "DIPY SKYLINE.png").is_file()


def test_stealth_viewer_creates_a_missing_output_directory(tmp_path):
    out_dir = tmp_path / "nested" / "renders"

    skyline(
        visualizer_type="stealth",
        images=[_image_input()],
        out_dir=str(out_dir),
        out_stealth_png="shot.png",
    )

    assert (out_dir / "shot.png").is_file()


def test_stealth_viewer_has_no_sidebar(image_skyline):
    assert image_skyline.UI_window is None
    assert image_skyline._visualizer_type == "stealth"


@pytest.mark.parametrize(
    "dipy_value, fury_value, requested_type",
    [
        (None, None, "stealth"),
        ("0", "0", "stealth"),
        ("false", "1", "stealth"),
        ("1", "0", "standalone"),
        ("TrUe", "false", "gui"),
        ("true", None, "jupyter"),
    ],
)
def test_offscreen_environment_precedence(
    tmp_path, dipy_value, fury_value, requested_type
):
    previous_dipy = os.environ.get("DIPY_OFFSCREEN")
    previous_fury = os.environ.get("FURY_OFFSCREEN")
    try:
        for key, value in (
            ("DIPY_OFFSCREEN", dipy_value),
            ("FURY_OFFSCREEN", fury_value),
        ):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

        viewer = skyline(
            visualizer_type=requested_type,
            images=[(np.arange(64).reshape(4, 4, 4), AFFINE, "volume")],
            out_dir=str(tmp_path),
            out_stealth_png="offscreen.png",
        )

        assert viewer.UI_window is None
        assert os.environ.get("DIPY_OFFSCREEN") == dipy_value
        assert os.environ.get("FURY_OFFSCREEN") == fury_value
        with Image.open(tmp_path / "offscreen.png") as image:
            assert any(low != high for low, high in image.getextrema()[:3])
    finally:
        for key, value in (
            ("DIPY_OFFSCREEN", previous_dipy),
            ("FURY_OFFSCREEN", previous_fury),
        ):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.mark.parametrize("fury_value", [None, "TrUe"])
def test_offscreen_environment_restored_before_start_failure(tmp_path, fury_value):
    previous_dipy = os.environ.get("DIPY_OFFSCREEN")
    previous_fury = os.environ.get("FURY_OFFSCREEN")
    viewer = _FailingBeforeRenderSkyline.__new__(_FailingBeforeRenderSkyline)
    try:
        os.environ.pop("DIPY_OFFSCREEN", None)
        if fury_value is None:
            os.environ.pop("FURY_OFFSCREEN", None)
        else:
            os.environ["FURY_OFFSCREEN"] = fury_value

        with pytest.raises(RuntimeError, match="before-render failure"):
            viewer.__init__(
                visualizer_type="stealth",
                images=[(np.arange(64).reshape(4, 4, 4), AFFINE, "volume")],
                out_dir=str(tmp_path),
                out_stealth_png="offscreen.png",
            )

        assert os.environ.get("FURY_OFFSCREEN") == fury_value
    finally:
        try:
            if hasattr(viewer, "window"):
                viewer.window.close()
        finally:
            for key, value in (
                ("DIPY_OFFSCREEN", previous_dipy),
                ("FURY_OFFSCREEN", previous_fury),
            ):
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def test_default_background_is_black(image_skyline):
    assert image_skyline._bg_color == (0, 0, 0)
    assert image_skyline.window.screens[0].scene.background == (0, 0, 0)


def test_glass_brain_switches_the_background_to_white(make_skyline):
    viewer = make_skyline(surfaces=[_surface_input()], glass_brain=True)

    assert viewer._bg_color == (1, 1, 1)
    assert viewer.window.screens[0].scene.background == (1, 1, 1)


def test_explicit_background_color_wins_over_glass_brain(make_skyline):
    viewer = make_skyline(glass_brain=True, bg_color=(0.2, 0.4, 0.6))

    assert viewer._bg_color == (0.2, 0.4, 0.6)


def test_tract_colors_default_to_direction(image_skyline):
    assert image_skyline._tract_colors == "direction"


def test_tract_colors_string_triplet_is_parsed_into_floats(make_skyline):
    viewer = make_skyline(tract_colors="1 0 0.5")

    assert viewer._tract_colors == (1.0, 0.0, 0.5)


def test_tract_colors_named_option_is_kept_as_is(make_skyline):
    viewer = make_skyline(tract_colors="random")

    assert viewer._tract_colors == "random"


def test_every_input_type_becomes_its_own_visualization(make_skyline):
    viewer = make_skyline(
        images=[_image_input()],
        peaks=[_peak_input()],
        rois=[_roi_input()],
        surfaces=[_surface_input()],
        tractograms=[_tractogram_input()],
        sh_coeffs=[_sh_input()],
    )

    assert [type(viz) for viz in viewer.visualizations] == [
        Image3D,
        Peak3D,
        ROI3D,
        Surface,
        Streamline3D,
        SHGlyph3D,
    ]


def test_visualizations_property_concatenates_the_per_type_lists(make_skyline):
    viewer = make_skyline(
        images=[_image_input("a.nii.gz"), _image_input("b.nii.gz", seed=2)],
        rois=[_roi_input()],
    )

    assert viewer.visualizations == (
        viewer._image_visualizations + viewer._roi_visualizations
    )
    assert len(viewer._image_visualizations) == 2


def test_last_loaded_image_becomes_the_active_one(make_skyline):
    viewer = make_skyline(
        images=[_image_input("a.nii.gz"), _image_input("b.nii.gz", seed=2)]
    )

    assert viewer.active_image is viewer._image_visualizations[-1]
    assert viewer.active_image.active is True
    assert viewer.active_image.path == "b.nii.gz"


def test_viewer_without_input_has_no_visualizations(make_skyline):
    viewer = make_skyline()

    assert viewer.visualizations == []
    assert viewer.active_image is None


def test_rgb_volumes_are_loaded_as_color_images(make_skyline):
    rgb = np.random.default_rng(3).random((*SHAPE, 3)).astype(np.float32)

    viewer = make_skyline(images=[(rgb, AFFINE, "rgb.nii.gz")], rgb=True)

    assert viewer._rgb is True
    assert len(viewer._image_visualizations) == 1


def test_incompatible_rgb_falls_back_to_scalar_mode(make_skyline, caplog):
    with caplog.at_level(logging.ERROR):
        viewer = make_skyline(images=[_image_input()], rgb=True)

    image = viewer._image_visualizations[0]
    assert image.rgb is False
    assert "Falling back to rgb=False" in caplog.text


def test_clustered_tractograms_build_cluster_visualizations(make_skyline):
    viewer = make_skyline(
        tractograms=[_tractogram_input(n_lines=12)], is_cluster=True, cluster_thr=2.0
    )

    assert len(viewer._tractogram_visualizations) == 1
    assert isinstance(viewer._tractogram_visualizations[0], ClusterStreamline3D)


@pytest.mark.parametrize(
    "kwargs, line_type",
    [
        ({}, "Line"),
        ({"streamlines_as_tubes": False}, "Line"),
        ({"streamlines_as_tubes": True}, "Tube"),
    ],
)
def test_tractograms_render_as_lines_by_default(make_skyline, kwargs, line_type):
    viewer = make_skyline(tractograms=[_tractogram_input()], **kwargs)

    assert viewer._tractogram_visualizations[0]._line_type == line_type


@pytest.mark.parametrize("sh_coeffs", [None, []])
def test_load_visualizations_skips_empty_sh_coefficients(image_skyline, sh_coeffs):
    image_skyline._load_visualiations([], [], [], [], [], sh_coeffs)

    assert image_skyline._sh_glyph_visualizations == []


def test_load_visualizations_builds_one_glyph_per_coefficient_volume(image_skyline):
    image_skyline._load_visualiations([], [], [], [], [], [_sh_input("unit_odf")])

    assert len(image_skyline._sh_glyph_visualizations) == 1
    glyph = image_skyline._sh_glyph_visualizations[0]
    assert isinstance(glyph, SHGlyph3D)
    assert glyph.path == "unit_odf"
    assert glyph.shape == (2, 2, 2)
    assert glyph.viz_type == "sh_glyph"


@pytest.mark.parametrize("shape", [(2, 2, 45), (2, 2, 2, 7)])
def test_load_visualizations_skips_malformed_sh_coefficients(
    image_skyline, caplog, shape
):
    invalid = (np.zeros(shape, dtype=np.float32), AFFINE, "invalid_odf")
    with caplog.at_level(logging.ERROR):
        image_skyline._load_visualiations([], [], [], [], [], [invalid])
    assert image_skyline._sh_glyph_visualizations == []
    assert "invalid_odf" in caplog.text


def test_load_visualizations_warns_on_empty_tractograms(image_skyline, caplog):
    reference = nib.Nifti1Image(np.zeros(SHAPE, dtype=np.float32), AFFINE)
    empty = (StatefulTractogram([], reference, Space.RASMM), "empty.trk")

    with caplog.at_level(logging.WARNING):
        image_skyline._load_visualiations([], [], [], [], [empty], [])

    assert image_skyline._tractogram_visualizations == []
    assert "does not contain any streamlines" in caplog.text


def test_remove_visualization_rejects_unknown_types(image_skyline):
    with pytest.raises(TypeError, match="Unsupported visualization type"):
        image_skyline._remove_visualization(object())


def test_remove_visualization_drops_it_from_the_right_list(make_skyline):
    viewer = make_skyline(images=[_image_input()], rois=[_roi_input()])
    roi = viewer._roi_visualizations[0]
    active_image = viewer.active_image

    viewer._remove_visualization(roi)

    assert viewer._roi_visualizations == []
    assert roi not in viewer.visualizations
    assert len(viewer._image_visualizations) == 1
    assert viewer.active_image is active_image


def test_remove_visualization_clears_the_slice_focus(make_skyline):
    viewer = make_skyline(images=[_image_input()], sh_coeffs=[_sh_input()])
    glyph = viewer._sh_glyph_visualizations[0]
    viewer._slice_focus_viz = glyph

    viewer._remove_visualization(glyph)

    assert viewer._slice_focus_viz is None
    assert viewer._sh_glyph_visualizations == []


def test_remove_the_last_visualization_in_stealth_mode(image_skyline):
    image = image_skyline._image_visualizations[0]
    removed = weakref.ref(image)
    image_skyline._remove_visualization(image)
    image_skyline._refresh_actors()
    del image
    gc.collect()

    assert image_skyline.visualizations == []
    assert image_skyline.active_image is None
    assert image_skyline._get_reference_slice_state() is None
    assert removed() is None


@pytest.mark.parametrize("removing_index", [0, 2])
def test_image_removal_preserves_a_registered_reference(make_skyline, removing_index):
    viewer = make_skyline(
        images=[_image_input(name, shape=(*SHAPE, 5)) for name in ("a", "b", "c")]
    )
    states = np.asarray([[1, 2, 3, 1], [2, 3, 4, 2], [4, 5, 6, 4]], dtype=float)
    for image, state in zip(viewer._image_visualizations, states):
        image.update_state(state)
    del image
    expected = viewer._image_visualizations[2 if removing_index == 0 else 1]
    reference = viewer._reference_state_of(expected).copy()
    initial_flags = [image.active for image in viewer._image_visualizations]
    removed_image = viewer._image_visualizations[removing_index]
    removed = weakref.ref(removed_image)
    viewer._remove_visualization(removed_image)
    viewer._refresh_actors()
    del removed_image
    gc.collect()

    assert removed() is None
    assert viewer.active_image is expected
    assert expected in viewer._image_visualizations
    assert expected.active
    if removing_index == 0:
        assert [
            image.active for image in viewer._image_visualizations
        ] == initial_flags[1:]
    npt.assert_array_equal(viewer._get_reference_slice_state(), reference)
    surviving_states = [
        viewer._reference_state_of(image).copy()
        for image in viewer._image_visualizations
    ]
    viewer._queue_loaded_visualizations(
        {
            "images": [_image_input("d", shape=(*SHAPE, 5))],
            "peaks": [],
            "rois": [],
            "surfaces": [],
            "tractograms": [],
            "shm_coeffs": [],
        }
    )
    viewer._drain_pending_visualizations()

    new_image = viewer._image_visualizations[-1]
    npt.assert_array_equal(new_image.state, reference[:3])
    assert new_image._volume_idx == reference[3]
    for image, state in zip(viewer._image_visualizations[:-1], surviving_states):
        npt.assert_array_equal(viewer._reference_state_of(image), state)


def test_last_image_removal_uses_surviving_odf_reference(make_skyline):
    viewer = make_skyline(images=[_image_input()], sh_coeffs=[_sh_input()])
    image = viewer.active_image
    image.update_state(np.asarray([4, 5, 6], dtype=float))
    glyph = viewer._sh_glyph_visualizations[0]
    reference = np.asarray([1, 0, 1], dtype=float)
    glyph.update_state(reference)
    viewer._remove_visualization(image)
    viewer._refresh_actors()

    assert viewer.active_image is None
    npt.assert_array_equal(viewer._get_reference_slice_state(), reference)
    viewer._queue_loaded_visualizations(
        {
            "images": [_image_input("replacement")],
            "peaks": [],
            "rois": [],
            "surfaces": [],
            "tractograms": [],
            "shm_coeffs": [],
        }
    )
    viewer._drain_pending_visualizations()

    npt.assert_array_equal(viewer.active_image.state, reference)
    npt.assert_array_equal(glyph.state, reference)


def test_enqueue_scene_op_runs_immediately_outside_the_ui_draw(image_skyline):
    calls = []
    image_skyline._refresh_requested = False

    image_skyline.enqueue_scene_op(calls.append, "now")

    assert calls == ["now"]
    assert image_skyline._pending_scene_ops == []
    assert image_skyline._refresh_requested is True


def test_enqueue_scene_op_defers_while_the_ui_is_drawing(image_skyline):
    calls = []
    image_skyline._is_drawing_ui = True

    image_skyline.enqueue_scene_op(calls.append, "later")

    assert calls == []
    assert len(image_skyline._pending_scene_ops) == 1
    assert image_skyline._refresh_requested is True


def test_enqueue_scene_op_coalesces_repeated_calls_to_one_bound_method(image_skyline):
    image = image_skyline._image_visualizations[0]
    image_skyline._is_drawing_ui = True

    image_skyline.enqueue_scene_op(image.update_state, np.array([1.0, 1.0, 1.0]))
    image_skyline.enqueue_scene_op(image.update_state, np.array([2.0, 2.0, 2.0]))

    assert len(image_skyline._pending_scene_ops) == 1
    _, args, _ = image_skyline._pending_scene_ops[0]
    npt.assert_array_equal(args[0], np.array([2.0, 2.0, 2.0]))


def test_enqueue_scene_op_keeps_same_named_methods_of_different_owners(make_skyline):
    viewer = make_skyline(
        images=[_image_input("a.nii.gz"), _image_input("b.nii.gz", seed=2)]
    )
    first, second = viewer._image_visualizations
    viewer._is_drawing_ui = True

    viewer.enqueue_scene_op(first.update_state, np.array([1.0, 1.0, 1.0]))
    viewer.enqueue_scene_op(second.update_state, np.array([2.0, 2.0, 2.0]))

    assert len(viewer._pending_scene_ops) == 2


def test_flush_pending_scene_ops_runs_and_clears_the_queue(image_skyline):
    calls = []
    image_skyline._is_drawing_ui = True
    image_skyline.enqueue_scene_op(calls.append, "first")
    image_skyline.enqueue_scene_op(lambda: calls.append("second"))
    image_skyline._is_drawing_ui = False
    image_skyline._refresh_requested = False

    image_skyline._flush_pending_scene_ops()

    assert calls == ["first", "second"]
    assert image_skyline._pending_scene_ops == []
    assert image_skyline._refresh_requested is True


def test_flush_pending_scene_ops_survives_a_failing_operation(image_skyline, caplog):
    calls = []

    def boom():
        raise RuntimeError("scene op failed")

    image_skyline._is_drawing_ui = True
    image_skyline.enqueue_scene_op(boom)
    image_skyline.enqueue_scene_op(calls.append, "still runs")
    image_skyline._is_drawing_ui = False

    with caplog.at_level(logging.ERROR):
        image_skyline._flush_pending_scene_ops()

    assert calls == ["still runs"]
    assert "Failed to apply deferred scene operation" in caplog.text


def test_flush_pending_scene_ops_is_a_noop_when_nothing_is_queued(image_skyline):
    image_skyline._refresh_requested = False

    image_skyline._flush_pending_scene_ops()

    assert image_skyline._refresh_requested is False


def test_scene_op_key_identifies_bound_methods_by_owner_and_name(make_skyline):
    viewer = make_skyline(
        images=[_image_input("a.nii.gz"), _image_input("b.nii.gz", seed=2)]
    )
    first, second = viewer._image_visualizations

    assert viewer._scene_op_key(first.update_state) == viewer._scene_op_key(
        first.update_state
    )
    assert viewer._scene_op_key(first.update_state) != viewer._scene_op_key(
        second.update_state
    )


def test_scene_op_key_falls_back_to_the_function_name(image_skyline):
    def plain_function():
        pass

    assert image_skyline._scene_op_key(plain_function) == (None, "plain_function")


def test_scene_op_key_is_none_for_anonymous_callables(image_skyline):
    class Callable:
        def __call__(self):
            pass

    assert image_skyline._scene_op_key(Callable()) is None


def test_synchronize_visualizations_pushes_the_state_to_the_other_views(make_skyline):
    viewer = make_skyline(images=[_image_input()], sh_coeffs=[_sh_input()])
    image = viewer._image_visualizations[0]
    glyph = viewer._sh_glyph_visualizations[0]
    new_state = np.array([2.0, 3.0, 4.0], dtype=np.float32)

    viewer._synchronize_visualizations(image, new_state)

    npt.assert_allclose(glyph.state, new_state)
    assert viewer._slice_focus_viz is image


def test_synchronize_visualizations_ignores_a_source_with_sync_disabled(make_skyline):
    viewer = make_skyline(images=[_image_input()], sh_coeffs=[_sh_input()])
    image = viewer._image_visualizations[0]
    glyph = viewer._sh_glyph_visualizations[0]
    before = np.array(glyph.state, dtype=float).copy()
    image._synchronize = False

    viewer._synchronize_visualizations(image, np.array([5.0, 5.0, 5.0]))

    npt.assert_allclose(glyph.state, before)
    assert viewer._slice_focus_viz is None


def test_synchronize_visualizations_queues_a_copy_while_drawing(make_skyline):
    viewer = make_skyline(images=[_image_input()], sh_coeffs=[_sh_input()])
    image = viewer._image_visualizations[0]
    glyph = viewer._sh_glyph_visualizations[0]
    before = np.array(glyph.state, dtype=float).copy()
    new_state = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    viewer._is_drawing_ui = True

    viewer._synchronize_visualizations(image, new_state)

    assert len(viewer._pending_sync_requests) == 1
    queued_source, queued_state = viewer._pending_sync_requests[0]
    assert queued_source is image
    npt.assert_array_equal(queued_state, new_state)
    assert queued_state is not new_state
    npt.assert_allclose(glyph.state, before)
    assert viewer._refresh_requested is True


def test_flush_pending_sync_requests_applies_the_queued_state(make_skyline):
    viewer = make_skyline(images=[_image_input()], sh_coeffs=[_sh_input()])
    image = viewer._image_visualizations[0]
    glyph = viewer._sh_glyph_visualizations[0]
    viewer._is_drawing_ui = True
    viewer._synchronize_visualizations(image, np.array([3.0, 3.0, 3.0], np.float32))
    viewer._is_drawing_ui = False

    viewer._flush_pending_sync_requests()

    assert viewer._pending_sync_requests == []
    npt.assert_allclose(glyph.state, np.array([3.0, 3.0, 3.0]))


def test_flush_pending_sync_requests_is_a_noop_when_empty(image_skyline):
    image_skyline._refresh_requested = False

    image_skyline._flush_pending_sync_requests()

    assert image_skyline._refresh_requested is False


@pytest.mark.parametrize(
    "state,expected_type",
    [
        (np.array([1.0, 2.0, 3.0]), np.ndarray),
        ([1.0, 2.0, 3.0], list),
        ((1.0, 2.0, 3.0), tuple),
    ],
)
def test_snapshot_state_copies_containers(state, expected_type):
    snapshot = Skyline._snapshot_state(state)

    assert isinstance(snapshot, expected_type)
    npt.assert_array_equal(np.asarray(snapshot), np.asarray(state))
    if not isinstance(state, tuple):
        assert snapshot is not state


def test_snapshot_state_returns_scalars_unchanged():
    assert Skyline._snapshot_state(7) == 7


def test_get_reference_slice_state_is_none_without_visualizations(make_skyline):
    viewer = make_skyline()

    assert viewer._get_reference_slice_state() is None


def test_get_reference_slice_state_prefers_the_active_image(make_skyline):
    viewer = make_skyline(
        images=[_image_input("a.nii.gz"), _image_input("b.nii.gz", seed=2)]
    )
    viewer.active_image.state = np.array([4.0, 5.0, 6.0])

    reference = viewer._get_reference_slice_state()

    npt.assert_allclose(reference, np.array([4.0, 5.0, 6.0]))


def test_get_reference_slice_state_follows_the_slice_focus(make_skyline):
    viewer = make_skyline(sh_coeffs=[_sh_input()])
    glyph = viewer._sh_glyph_visualizations[0]
    glyph.state = np.array([2.0, 3.0, 4.0])
    viewer._slice_focus_viz = glyph

    npt.assert_allclose(viewer._get_reference_slice_state(), np.array([2.0, 3.0, 4.0]))


def test_get_reference_slice_state_falls_back_to_the_last_sliceable(make_skyline):
    viewer = make_skyline(
        sh_coeffs=[_sh_input("first"), _sh_input("second")],
    )
    first, second = viewer._sh_glyph_visualizations
    first.state = np.array([0.0, 0.0, 0.0])
    second.state = np.array([7.0, 8.0, 9.0])

    npt.assert_allclose(viewer._get_reference_slice_state(), np.array([7.0, 8.0, 9.0]))


def test_get_reference_slice_state_drops_a_stale_focus(make_skyline):
    viewer = make_skyline(sh_coeffs=[_sh_input()])
    removed = viewer._sh_glyph_visualizations[0]
    viewer._slice_focus_viz = removed
    viewer._remove_visualization(removed)
    viewer._slice_focus_viz = removed

    assert viewer._get_reference_slice_state() is None
    assert viewer._slice_focus_viz is None


def test_get_reference_slice_state_ignores_surfaces_and_rois(make_skyline):
    viewer = make_skyline(rois=[_roi_input()], surfaces=[_surface_input()])

    assert viewer._get_reference_slice_state() is None


def test_apply_reference_state_only_touches_newly_loaded_views(make_skyline):
    viewer = make_skyline(images=[_image_input("old.nii.gz")])
    old = viewer._image_visualizations[0]
    old_state = np.array(old.state, dtype=float).copy()
    n_before = len(viewer._image_visualizations)
    viewer._load_visualiations([_image_input("new.nii.gz", seed=5)], [], [], [], [], [])
    new = viewer._image_visualizations[-1]
    reference = np.array([1.0, 2.0, 3.0])

    viewer._apply_reference_slice_state_to_new_visualizations(reference, n_before, 0, 0)

    npt.assert_allclose(new.state, reference)
    npt.assert_allclose(old.state, old_state)


def test_apply_reference_state_is_a_noop_without_a_reference(image_skyline):
    image = image_skyline._image_visualizations[0]
    before = np.array(image.state, dtype=float).copy()

    image_skyline._apply_reference_slice_state_to_new_visualizations(None, 0, 0, 0)

    npt.assert_allclose(image.state, before)


def test_new_visualizations_inherit_the_current_slice_position(make_skyline, tmp_path):
    viewer = make_skyline(images=[_image_input("first.nii.gz")])
    viewer.active_image.state = np.array([3.0, 4.0, 5.0])

    viewer._queue_loaded_visualizations(
        {
            "images": [_image_input("second.nii.gz", seed=9)],
            "peaks": [],
            "rois": [],
            "surfaces": [],
            "tractograms": [],
            "shm_coeffs": [],
        }
    )
    viewer._drain_pending_visualizations()

    assert len(viewer._image_visualizations) == 2
    npt.assert_allclose(viewer._image_visualizations[-1].state, [3.0, 4.0, 5.0])


def test_new_visualizations_inherit_the_current_direction(make_skyline):
    shape = (*SHAPE, 5)
    viewer = make_skyline(images=[_image_input("first.nii.gz", shape=shape)])
    viewer.active_image._volume_idx = 3

    viewer._queue_loaded_visualizations(
        {
            "images": [_image_input("second.nii.gz", seed=9, shape=shape)],
            "peaks": [],
            "rois": [],
            "surfaces": [],
            "tractograms": [],
            "shm_coeffs": [],
        }
    )
    viewer._drain_pending_visualizations()

    assert viewer._image_visualizations[-1]._volume_idx == 3


def test_new_visualizations_keep_their_direction_when_it_is_out_of_range(make_skyline):
    viewer = make_skyline(images=[_image_input("first.nii.gz", shape=(*SHAPE, 5))])
    viewer.active_image._volume_idx = 4

    viewer._queue_loaded_visualizations(
        {
            "images": [_image_input("second.nii.gz", seed=9, shape=(*SHAPE, 3))],
            "peaks": [],
            "rois": [],
            "surfaces": [],
            "tractograms": [],
            "shm_coeffs": [],
        }
    )
    viewer._drain_pending_visualizations()

    assert viewer._image_visualizations[-1]._volume_idx == 0


def test_drain_pending_visualizations_resets_the_loading_counters(image_skyline):
    image_skyline._queue_loaded_visualizations(
        {
            "images": [],
            "peaks": [],
            "rois": [],
            "surfaces": [],
            "tractograms": [_tractogram_input()],
            "shm_coeffs": [],
        }
    )
    assert image_skyline._loading_total == 1

    image_skyline._drain_pending_visualizations()

    assert image_skyline._pending_loaded_files == []
    assert image_skyline._loading_total == 0
    assert image_skyline._loading_done == 0
    assert len(image_skyline._tractogram_visualizations) == 1


def test_update_background_color_applies_immediately(image_skyline):
    image_skyline._update_background_color((0.3, 0.6, 0.9))

    assert image_skyline._bg_color == (0.3, 0.6, 0.9)
    assert image_skyline.window.screens[0].scene.background == (0.3, 0.6, 0.9)


def test_update_background_color_is_deferred_while_drawing(image_skyline):
    image_skyline._is_drawing_ui = True

    image_skyline._update_background_color((0.5, 0.5, 0.5))

    assert image_skyline._pending_bg_color == (0.5, 0.5, 0.5)
    assert image_skyline._bg_color == (0, 0, 0)
    assert image_skyline._refresh_requested is True


def test_save_snapshot_writes_a_png(tmp_path, image_skyline):
    target = tmp_path / "snapshot.png"

    image_skyline._save_snapshot(str(target))

    assert target.is_file()
    assert target.stat().st_size > 0


def test_save_snapshot_appends_a_png_extension(tmp_path, image_skyline):
    image_skyline._save_snapshot(str(tmp_path / "scene"))

    assert (tmp_path / "scene.png").is_file()


def test_save_snapshot_is_deferred_while_drawing(tmp_path, image_skyline):
    target = tmp_path / "deferred.png"
    image_skyline._is_drawing_ui = True

    image_skyline._save_snapshot(str(target))

    assert not target.exists()
    assert len(image_skyline._pending_scene_ops) == 1

    image_skyline._is_drawing_ui = False
    image_skyline._flush_pending_scene_ops()

    assert target.is_file()


def test_loader_is_a_noop_without_a_sidebar(image_skyline):
    image_skyline.loader(True, message="Loading Files...")

    assert image_skyline.UI_window is None


def test_request_refresh_sets_the_refresh_flag(image_skyline):
    image_skyline._refresh_requested = False

    image_skyline.request_refresh()

    assert image_skyline._refresh_requested is True


def test_before_render_only_requests_a_refresh_while_drawing(image_skyline):
    image_skyline._is_drawing_ui = True
    image_skyline._refresh_requested = False

    image_skyline.before_render()

    assert image_skyline._refresh_requested is True


def test_before_render_clears_the_refresh_flag_when_idle(image_skyline):
    image_skyline._refresh_requested = True

    image_skyline.before_render()

    assert image_skyline._refresh_requested is False


def test_refresh_actors_keeps_the_scene_in_sync_with_the_visualizations(make_skyline):
    viewer = make_skyline(images=[_image_input()], surfaces=[_surface_input()])
    surface = viewer._surface_visualizations[0]

    assert surface.actor in viewer.window.screens[0].scene.main_scene.children

    viewer._remove_visualization(surface)
    viewer._refresh_actors()

    assert surface.actor not in viewer.window.screens[0].scene.main_scene.children


def test_update_tractogram_rendering_queues_a_mode_switch(make_skyline):
    viewer = make_skyline(tractograms=[_tractogram_input(n_lines=12)])
    tractogram = viewer._tractogram_visualizations[0]

    viewer._update_tractogram_rendering(tractogram, True)

    assert viewer._pending_tractogram_switches == [(tractogram, True)]


def test_update_tractogram_rendering_ignores_unknown_visualizations(make_skyline):
    viewer = make_skyline(tractograms=[_tractogram_input()])
    other = make_skyline(tractograms=[_tractogram_input()])._tractogram_visualizations[
        0
    ]

    viewer._update_tractogram_rendering(other, True)

    assert viewer._pending_tractogram_switches == []


def test_process_tractogram_switches_replaces_the_visualization(make_skyline):
    viewer = make_skyline(tractograms=[_tractogram_input(n_lines=12)], cluster_thr=2.0)
    tractogram = viewer._tractogram_visualizations[0]
    viewer._update_tractogram_rendering(tractogram, True)

    viewer._process_tractogram_switches()

    assert viewer._pending_tractogram_switches == []
    assert tractogram not in viewer._tractogram_visualizations
    assert viewer._loading_total == 1

    viewer._wait_for_loading_in_stealth_mode()

    assert len(viewer._tractogram_visualizations) == 1
    assert isinstance(viewer._tractogram_visualizations[0], ClusterStreamline3D)


def test_process_tractogram_switches_is_a_noop_when_nothing_is_queued(image_skyline):
    image_skyline._process_tractogram_switches()

    assert image_skyline._pending_tractogram_switches == []


@pytest.fixture
def cluster_skyline(make_skyline):
    viewer = make_skyline(
        tractograms=[_tractogram_input(n_lines=12)], is_cluster=True, cluster_thr=2.0
    )
    assert isinstance(viewer._tractogram_visualizations[0], ClusterStreamline3D)
    return viewer


def _cluster_states(cluster):
    return list(cluster._cluster_state.values())


def test_key_a_selects_every_cluster(cluster_skyline):
    cluster = cluster_skyline._tractogram_visualizations[0]

    cluster_skyline.handle_key_events(KeyboardEvent(type="key_down", key="a"))

    assert all(state["selected"] for state in _cluster_states(cluster))


def test_key_d_deselects_every_cluster(cluster_skyline):
    cluster = cluster_skyline._tractogram_visualizations[0]
    cluster_skyline.handle_key_events(KeyboardEvent(type="key_down", key="a"))

    cluster_skyline.handle_key_events(KeyboardEvent(type="key_down", key="d"))

    assert not any(state["selected"] for state in _cluster_states(cluster))


def test_key_e_expands_the_selected_clusters(cluster_skyline):
    cluster = cluster_skyline._tractogram_visualizations[0]
    cluster_skyline.handle_key_events(KeyboardEvent(type="key_down", key="a"))

    cluster_skyline.handle_key_events(KeyboardEvent(type="key_down", key="e"))

    states = _cluster_states(cluster)
    assert all(state["expanded"] for state in states)
    assert all(state["cluster_actor"] is not None for state in states)


def test_key_c_collapses_the_expanded_clusters(cluster_skyline):
    cluster = cluster_skyline._tractogram_visualizations[0]
    cluster_skyline.handle_key_events(KeyboardEvent(type="key_down", key="a"))
    cluster_skyline.handle_key_events(KeyboardEvent(type="key_down", key="e"))

    cluster_skyline.handle_key_events(KeyboardEvent(type="key_down", key="c"))

    states = _cluster_states(cluster)
    assert not any(state["expanded"] for state in states)
    assert all(state["cluster_actor"] is None for state in states)


def test_unbound_keys_leave_the_clusters_untouched(cluster_skyline):
    cluster = cluster_skyline._tractogram_visualizations[0]
    before = [dict(state) for state in _cluster_states(cluster)]

    cluster_skyline.handle_key_events(KeyboardEvent(type="key_down", key="z"))

    assert [dict(state) for state in _cluster_states(cluster)] == before


def test_handle_key_events_ignores_non_cluster_tractograms(make_skyline):
    viewer = make_skyline(tractograms=[_tractogram_input()])

    viewer.handle_key_events(KeyboardEvent(type="key_down", key="a"))

    assert isinstance(viewer._tractogram_visualizations[0], Streamline3D)


def test_skyline_from_files_loads_real_files_offscreen(tmp_path):
    volume_path = tmp_path / "vol.nii.gz"
    save_nifti(str(volume_path), _volume(), AFFINE)
    roi_path = tmp_path / "roi.nii.gz"
    save_nifti(str(roi_path), _roi_input()[0], AFFINE)
    tract_path = tmp_path / "tracts.trk"
    save_tractogram(_sft(), str(tract_path), bbox_valid_check=False)

    viewer = skyline_from_files(
        [str(volume_path), str(tract_path)],
        rois=[str(roi_path)],
        stealth=True,
        out_dir=str(tmp_path),
        out_stealth_png="from_files.png",
    )

    assert (tmp_path / "from_files.png").is_file()
    assert len(viewer._image_visualizations) == 1
    assert len(viewer._roi_visualizations) == 1
    assert len(viewer._tractogram_visualizations) == 1


def test_skyline_from_files_reports_unsupported_files(tmp_path, caplog):
    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("nothing to load")

    with caplog.at_level(logging.ERROR):
        viewer = skyline_from_files(
            [str(unsupported)],
            stealth=True,
            out_dir=str(tmp_path),
            out_stealth_png="empty.png",
        )

    assert viewer.visualizations == []
    assert "is not supported in Skyline" in caplog.text


def test_skyline_from_files_loads_nifti_peaks_and_odfs(tmp_path):
    peaks_data = np.zeros((3, 3, 3, 6), dtype=np.float32)
    peaks_data[..., ::3] = 1.0
    peaks_path = tmp_path / "peaks.nii.gz"
    save_nifti(str(peaks_path), peaks_data, AFFINE)

    odf_path = tmp_path / "odf.nii.gz"
    save_nifti(str(odf_path), _sh_coeffs(shape=(3, 3, 3)), AFFINE)

    viewer = skyline_from_files(
        [],
        peaks=[str(peaks_path)],
        shm_coeffs=[str(odf_path)],
        sh_basis="tournier19",
        stealth=True,
        out_dir=str(tmp_path),
        out_stealth_png="nifti.png",
    )

    assert (tmp_path / "nifti.png").is_file()
    assert len(viewer._peak_visualizations) == 1
    assert isinstance(viewer._peak_visualizations[0], Peak3D)
    assert len(viewer._sh_glyph_visualizations) == 1
    assert isinstance(viewer._sh_glyph_visualizations[0], SHGlyph3D)
    assert viewer._image_visualizations == []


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
def test_skyline_declared_odfs_preserve_sampled_function(
    make_skyline, sh_basis, vector, evaluate_basis, legacy
):
    coeffs = np.tile(np.array(vector, dtype=np.float32), (2, 2, 2, 1))
    original = coeffs.copy()
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    if legacy:
        with pytest.warns(PendingDeprecationWarning, match="The legacy .* basis"):
            source_basis, _, _ = evaluate_basis(2, theta, phi, legacy=True)
    else:
        source_basis, _, _ = evaluate_basis(2, theta, phi, legacy=False)
    viewer = make_skyline(sh_coeffs=[(coeffs, AFFINE)], sh_basis=sh_basis)
    destination_basis, _, _ = real_sh_tournier(
        2, theta, phi, full_basis=True, legacy=False
    )
    latest_basis, _, _ = real_sh_descoteaux(2, theta, phi, legacy=False)
    expected = np.array([4, 0, 0.2, 0, -0.1, 0]) @ latest_basis.T
    npt.assert_allclose(
        original @ source_basis.T,
        np.broadcast_to(expected, (2, 2, 2, 3)),
        atol=1e-6,
        rtol=1e-5,
    )
    npt.assert_allclose(
        viewer._sh_glyph_visualizations[0]._slicer.coeffs_4d @ destination_basis.T,
        original @ source_basis.T,
        atol=1e-6,
        rtol=1e-5,
    )
    npt.assert_array_equal(coeffs, original)
    glyph = viewer._sh_glyph_visualizations[0]
    assert f"Input SH basis: {sh_basis}" in glyph._info.splitlines()


@pytest.mark.parametrize("extension", [".nii", ".nii.gz", ".pam5"])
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
def test_skyline_from_files_preserves_odf_source_basis(
    tmp_path, sh_basis, vector, evaluate_basis, legacy, extension
):
    coeffs = np.tile(np.array(vector, dtype=np.float32), (2, 2, 2, 1))
    path = tmp_path / (sh_basis + extension)
    if extension == ".pam5":
        _pam5_with_sh_coeffs(path, coeffs)
        saved_coeffs = load_pam(str(path)).shm_coeff
    else:
        save_nifti(str(path), coeffs, AFFINE)
        saved_coeffs = np.asanyarray(nib.load(str(path)).dataobj)
    npt.assert_array_equal(saved_coeffs, coeffs)
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    if legacy:
        with pytest.warns(PendingDeprecationWarning, match="The legacy .* basis"):
            source_basis, _, _ = evaluate_basis(2, theta, phi, legacy=True)
    else:
        source_basis, _, _ = evaluate_basis(2, theta, phi, legacy=False)
    destination_basis, _, _ = real_sh_tournier(
        2, theta, phi, full_basis=True, legacy=False
    )
    viewer = skyline_from_files(
        [],
        shm_coeffs=[str(path)],
        sh_basis=sh_basis,
        stealth=True,
        out_dir=str(tmp_path),
    )
    assert len(viewer._sh_glyph_visualizations) == 1
    glyph = viewer._sh_glyph_visualizations[0]
    npt.assert_allclose(
        glyph._slicer.coeffs_4d @ destination_basis.T,
        saved_coeffs @ source_basis.T,
        atol=1e-6,
        rtol=1e-5,
    )
    assert glyph.path == str(path)
    assert f"Input SH basis: {sh_basis}" in glyph._info.splitlines()


def test_skyline_logs_unknown_basis_and_uses_descoteaux(make_skyline, caplog):
    coeffs = np.tile(np.array([4, 0, 0.2, 0, -0.1, 0], dtype=np.float32), (2, 2, 2, 1))
    with caplog.at_level(logging.ERROR):
        viewer = make_skyline(sh_basis="mrtrix", sh_coeffs=[(coeffs, AFFINE)])
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    source, _, _ = real_sh_descoteaux(2, theta, phi, legacy=False)
    destination, _, _ = real_sh_tournier(2, theta, phi, full_basis=True, legacy=False)
    npt.assert_allclose(
        viewer._sh_glyph_visualizations[0]._slicer.coeffs_4d @ destination.T,
        coeffs @ source.T,
        atol=1e-6,
    )
    assert any(
        record.levelno == logging.ERROR and "mrtrix" in record.getMessage()
        for record in caplog.records
    )


def test_queued_odf_imports_preserve_each_batch_convention(
    tmp_path, make_skyline, caplog
):
    latest = np.array([4, 0, 0.2, 0, -0.1, 0], dtype=np.float32)
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    basis, _, _ = real_sh_descoteaux(2, theta, phi, legacy=False)
    standard_tournier, _, _ = real_sh_tournier(
        2, theta, phi, full_basis=True, legacy=False
    )
    viewer = make_skyline(sh_coeffs=[(np.tile(latest, (2, 2, 2, 1)), AFFINE)])
    initial_coeffs = viewer._sh_glyph_visualizations[0]._slicer.coeffs_4d.copy()
    initial_info = viewer._sh_glyph_visualizations[0]._info
    assert "Input SH basis: descoteaux07" in initial_info.splitlines()
    source_by_path = {}
    expected_by_path = {}
    for batch_index, (label, vector) in enumerate(
        (
            ("descoteaux07_legacy", [4, 0, -0.2, 0, -0.1, 0]),
            (
                "tournier07",
                [4, 0, -0.1 * np.sqrt(2), 0, -0.2 * np.sqrt(2), 0],
            ),
            ("tournier19", [4, 0, -0.1, 0, -0.2, 0]),
            ("unknown", latest),
        ),
        start=1,
    ):
        path = str(tmp_path / (label + ".nii.gz"))
        batch_scale = 1 + batch_index / 4
        source = np.array(vector, dtype=np.float32) * batch_scale
        save_nifti(path, np.tile(source, (2, 2, 2, 1)), AFFINE)
        expected_by_path[path] = (latest * batch_scale) @ basis.T
        source_by_path[path] = "descoteaux07" if label == "unknown" else label
        viewer._append_visualization(shm_coeffs=[path], sh_basis=label)
    deadline = time.monotonic() + 10
    while (
        len(viewer._sh_glyph_visualizations) <= len(expected_by_path)
        and time.monotonic() < deadline
    ):
        process_async_callbacks()
        viewer._drain_pending_visualizations()
        time.sleep(0.01)
    assert {glyph.path for glyph in viewer._sh_glyph_visualizations[1:]} == set(
        expected_by_path
    )
    npt.assert_array_equal(
        viewer._sh_glyph_visualizations[0]._slicer.coeffs_4d, initial_coeffs
    )
    assert viewer._sh_glyph_visualizations[0]._info == initial_info
    for glyph in viewer._sh_glyph_visualizations[1:]:
        full = glyph._slicer.coeffs_4d[0, 0, 0]
        npt.assert_allclose(
            full @ standard_tournier.T, expected_by_path[glyph.path], atol=1e-6
        )
        assert (
            f"Input SH basis: {source_by_path[glyph.path]}" in glyph._info.splitlines()
        )
    assert any(
        record.levelno == logging.ERROR and "unknown" in record.getMessage()
        for record in caplog.records
    )


def test_explicit_standard_odfs_override_viewer_source_basis(make_skyline):
    coeffs = np.zeros((2, 2, 2, 81), dtype=np.float32)
    coeffs[..., 0] = 4
    coeffs[..., 5] = 0.2
    coeffs[..., 7] = -0.1
    original = coeffs.copy()
    viewer = make_skyline(
        sh_coeffs=[(coeffs, AFFINE, "standard_odf", "standard")],
        sh_basis="descoteaux07_legacy",
    )
    glyph = viewer._sh_glyph_visualizations[0]
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    basis, _, _ = real_sh_tournier(8, theta, phi, full_basis=True, legacy=False)
    npt.assert_allclose(
        glyph._slicer.coeffs_4d @ basis.T, original @ basis.T, atol=1e-6
    )
    npt.assert_array_equal(coeffs, original)
    assert "Input SH basis: standard" in glyph._info.splitlines()


def test_explicit_standard_odfs_reject_symmetric_only_count(image_skyline, caplog):
    coeffs = np.zeros((2, 2, 2, 45), dtype=np.float32)
    coeffs[..., 0] = 4
    with caplog.at_level(logging.ERROR):
        image_skyline._load_visualiations(
            [], [], [], [], [], [(coeffs, AFFINE, "invalid_standard", "standard")]
        )
    assert image_skyline._sh_glyph_visualizations == []
    assert "invalid_standard" in caplog.text


def _assert_slice_visibility(viz, expected):
    assert viz._slice_visibility == list(expected)
    if isinstance(viz, Image3D):
        assert [child.visible for child in viz.actor.children] == list(expected)
    elif isinstance(viz, Peak3D):
        for child in viz.actor.children:
            assert tuple(child.material.visibility) == tuple(expected)
    else:
        material = viz._slicer._glyph_actor.material
        assert (material.vis_x, material.vis_y, material.vis_z) == tuple(expected)


def test_global_positions_move_queued_actors_without_changing_direction(make_skyline):
    viewer = make_skyline(
        images=[
            _image_input("a.nii.gz"),
            _image_input("b.nii.gz", shape=(*SHAPE, 3)),
            _image_input("fixed.nii.gz"),
        ],
        peaks=[_peak_input()],
        sh_coeffs=[_sh_input()],
    )
    first, direction_image, fixed = viewer._image_visualizations
    fixed._synchronize = False
    fixed_state = np.array(fixed.state).copy()
    fixed_planes = [child.material.plane.copy() for child in fixed.actor.children]
    direction_image.update_state(np.array([2, 2, 2, 2]))
    viewer._is_drawing_ui = True
    for axis in range(3):
        viewer._set_global_slice_position(axis, 1)
    viewer._is_drawing_ui = False
    viewer._flush_pending_sync_requests()
    viewer._flush_pending_scene_ops()

    for viz in (
        first,
        direction_image,
        *viewer._peak_visualizations,
        *viewer._sh_glyph_visualizations,
    ):
        npt.assert_allclose(viz.state, [1, 1, 1])
    for image in (first, direction_image):
        npt.assert_allclose(
            [child.material.plane[3] for child in image.actor.children],
            np.ones(3) + 1e-3,
        )
    for chunk in viewer._peak_visualizations[0].actor.children:
        npt.assert_allclose(chunk.cross_section, [1, 1, 1])
    material = viewer._sh_glyph_visualizations[0]._slicer._glyph_actor.material
    npt.assert_allclose(
        [material.active_slice_x, material.active_slice_y, material.active_slice_z],
        [1, 1, 1],
    )
    assert direction_image._volume_idx == 2
    npt.assert_allclose(fixed.state, fixed_state)
    npt.assert_allclose(
        [child.material.plane for child in fixed.actor.children], fixed_planes
    )


def test_global_visibility_uses_latest_action_across_all_renderers(make_skyline):
    viewer = make_skyline(
        images=[_image_input(shape=(*SHAPE, 3))],
        peaks=[_peak_input()],
        sh_coeffs=[_sh_input()],
    )
    image, peak, glyph = viewer.visualizations
    peak._synchronize = False
    states = [np.array(viz.state).copy() for viz in viewer.visualizations]
    image._visible = False
    image.actor.visible = False

    viewer._is_drawing_ui = True
    viewer._set_global_slice_visibility(0, False)
    assert viewer._get_global_slice_controls()[3] == [False, True, True]
    viewer._is_drawing_ui = False
    viewer._flush_pending_scene_ops()
    for viz in viewer.visualizations:
        _assert_slice_visibility(viz, [False, True, True])

    glyph.set_slice_visibility([True, True, True])
    _assert_slice_visibility(image, [False, True, True])
    _assert_slice_visibility(peak, [False, True, True])
    _assert_slice_visibility(glyph, [True, True, True])
    assert viewer._get_global_slice_controls()[3] == [True, True, True]

    viewer._set_global_slice_visibility(0, False)
    image.update_state(np.array([*image.state, 1]))
    _assert_slice_visibility(image, [False, True, True])
    for viz in viewer.visualizations:
        _assert_slice_visibility(viz, [False, True, True])
    viewer._set_global_slice_visibility(0, True)
    for viz, state in zip(viewer.visualizations, states):
        _assert_slice_visibility(viz, [True, True, True])
        npt.assert_allclose(viz.state, state)
    assert image._visible is False
    assert image.actor.visible is False
    assert image._volume_idx == 1


def test_global_positions_use_affine_coordinates_and_target_snapping(make_skyline):
    affine = np.diag([2.0, 1.0, 3.0, 1.0])
    affine[:3, 3] = [10, 20, 30]
    viewer = make_skyline(
        images=[(_volume(), affine, "reference")],
        peaks=[_peak_input()],
        sh_coeffs=[_sh_input()],
    )
    for axis, value in enumerate((8, 2, 9)):
        viewer._set_global_slice_position(axis, value)
    npt.assert_allclose(viewer.active_image.state, [18, 22, 39])
    name, values, bounds, _ = viewer._get_global_slice_controls()
    assert name == "reference"
    npt.assert_allclose(values, [8, 2, 9])
    assert bounds == ((0, 16), (0, 9), (0, 30))
    for chunk in viewer._peak_visualizations[0].actor.children:
        npt.assert_allclose(chunk.cross_section, [2, 2, 2])
    material = viewer._sh_glyph_visualizations[0]._slicer._glyph_actor.material
    npt.assert_allclose(
        [material.active_slice_x, material.active_slice_y, material.active_slice_z],
        [1, 1, 1],
    )


@pytest.mark.parametrize("dataset_type", ["peaks", "sh_coeffs"])
def test_global_controls_work_without_images_or_synchronized_reference(
    make_skyline, dataset_type
):
    data = _peak_input() if dataset_type == "peaks" else _sh_input()
    viewer = make_skyline(**{dataset_type: [data]})
    viz = viewer.visualizations[0]
    assert viewer._get_global_slice_reference() is viz
    viewer._set_global_slice_position(0, 1)
    assert viz.state[0] == 1
    viz._synchronize = False
    before = np.array(viz.state).copy()
    viewer._set_global_slice_position(0, 0)
    viewer._set_global_slice_visibility(0, False)
    assert viewer._get_global_slice_controls() == (
        None,
        None,
        None,
        [False, True, True],
    )
    _assert_slice_visibility(viz, [False, True, True])
    npt.assert_allclose(viz.state, before)


def test_global_reference_excludes_removed_and_unsynchronized_datasets(make_skyline):
    viewer = make_skyline(
        images=[_image_input("a"), _image_input("b")],
        peaks=[_peak_input()],
        sh_coeffs=[_sh_input()],
    )
    first, second = viewer._image_visualizations
    peak = viewer._peak_visualizations[0]
    glyph = viewer._sh_glyph_visualizations[0]
    assert viewer._get_global_slice_reference() is second
    second._synchronize = False
    viewer._slice_focus_viz = peak
    assert viewer._get_global_slice_reference() is peak
    peak._synchronize = False
    assert viewer._get_global_slice_reference() is glyph
    viewer._remove_visualization(second)
    assert viewer.active_image is first
    assert first.active is True
    assert viewer._get_global_slice_reference() is first
    viewer._slice_focus_viz = second
    viewer._remove_visualization(first)
    assert viewer.active_image is None
    assert viewer._get_global_slice_reference() is glyph
    viewer._remove_visualization(peak)
    viewer._remove_visualization(glyph)
    assert viewer._get_global_slice_controls() is None


@pytest.mark.parametrize(
    "axis, right, up",
    [
        (0, (0, -1, 0), (0, 0, 1)),
        (1, (1, 0, 0), (0, 0, 1)),
        (2, (1, 0, 0), (0, 1, 0)),
    ],
)
def test_facing_a_slice_never_mirrors_the_view(image_skyline, axis, right, up):
    camera = image_skyline.window.screens[0].camera

    for _ in range(2):
        image_skyline._face_slice(axis)
        npt.assert_allclose(camera.world.right, right, atol=1e-5)
        npt.assert_allclose(camera.world.up, up, atol=1e-5)


def test_facing_a_slice_stops_a_moving_view(image_skyline):
    screen = image_skyline.window.screens[0]
    screen.controller.rotate((0.4, 0.4), screen.viewport.rect, animate=True)
    render_screens(image_skyline.window.renderer, image_skyline.window.screens)

    image_skyline._face_slice(1)
    for _ in range(3):
        time.sleep(0.02)
        render_screens(image_skyline.window.renderer, image_skyline.window.screens)

    npt.assert_allclose(screen.camera.world.forward, (0, 1, 0), atol=1e-5)


def test_reset_view_restores_the_original_3d_view_only(make_skyline):
    viewer = make_skyline(
        images=[_image_input()], rois=[_roi_input()], tractograms=[_tractogram_input()]
    )
    screen = viewer.window.screens[0]
    original = screen.camera.get_state()
    viewer._set_global_slice_position(2, 2)
    slices = np.array(viewer.active_image.state)
    rect = screen.viewport.rect

    screen.controller.rotate((0.9, 0.7), rect)
    screen.controller.rotate((-0.5, 0.8), rect)
    screen.controller.pan((40, 25), rect)
    screen.controller.zoom((0.6, 0.6), rect)
    # A movement that is still slowing down must not undo the reset.
    screen.controller.rotate((0.4, 0.4), rect, animate=True)
    assert not np.allclose(screen.camera.get_state()["rotation"], original["rotation"])
    viewer.reset_view()
    for _ in range(3):
        render_screens(viewer.window.renderer, viewer.window.screens)

    for key, value in screen.camera.get_state().items():
        if original[key] is None:
            assert value is None, key
        else:
            npt.assert_allclose(value, original[key], atol=1e-4, err_msg=key)
    npt.assert_array_equal(viewer.active_image.state, slices)


def test_reset_view_fits_a_window_resized_before_loading(make_skyline):
    viewer = make_skyline()
    screen = viewer.window.screens[0]
    # What FURY does when an empty window is resized.
    update_camera(screen.camera, size=(500, 1000), target=screen.scene)
    viewer._queue_loaded_visualizations(
        {
            "images": [_image_input()],
            "peaks": [],
            "shm_coeffs": [],
            "rois": [],
            "surfaces": [],
            "tractograms": [],
        }
    )
    viewer._drain_pending_visualizations()
    opened = screen.camera.get_state()

    viewer.reset_view()

    for key in ("width", "height", "position"):
        npt.assert_allclose(screen.camera.get_state()[key], opened[key], atol=1e-4)


@pytest.fixture
def sidebar(image_skyline):
    """Real sidebar of an offscreen viewer, which has none by itself."""
    imgui = pytest.importorskip("imgui_bundle").imgui
    context = imgui.create_context()
    try:
        image_skyline.UI_window = UIWindow(
            "Image Controls",
            size=image_skyline.ui_size,
            toggle_callback=image_skyline._fit_view_to_sidebar,
        )
        image_skyline.window.resize_callback(image_skyline.handle_resize)
        yield image_skyline.UI_window
    finally:
        imgui.destroy_context(context)


def test_hiding_or_showing_the_sidebar_keeps_the_view(image_skyline, sidebar):
    width = image_skyline.size[0]
    screen = image_skyline.window.screens[0]
    rect = screen.viewport.rect
    screen.controller.rotate((0.9, 0.7), rect)
    screen.controller.rotate((-0.5, 0.8), rect)
    screen.controller.pan((30, 10), rect)
    screen.controller.zoom((0.5, 0.5), rect)
    before = screen.camera.get_state()

    for sidebar_width in (0, SIDEBAR_WIDTH):
        sidebar.toggle()

        assert screen.viewport.rect[2] == width - sidebar_width
        npt.assert_equal(screen.camera.get_state(), before)


def test_new_slice_datasets_inherit_aggregate_visibility(make_skyline):
    viewer = make_skyline(images=[_image_input("original")])
    viewer._set_global_slice_visibility(0, False)
    original = viewer.active_image
    viewer._queue_loaded_visualizations(
        {
            "images": [_image_input("new")],
            "peaks": [_peak_input()],
            "shm_coeffs": [_sh_input()],
            "rois": [],
            "surfaces": [],
            "tractograms": [],
        }
    )
    viewer._drain_pending_visualizations()
    for viz in viewer.visualizations:
        _assert_slice_visibility(viz, [False, True, True])
    viewer._sh_glyph_visualizations[0].set_slice_visibility([True, True, True])
    viewer._queue_loaded_visualizations(
        {
            "images": [_image_input("mixed")],
            "peaks": [],
            "shm_coeffs": [],
            "rois": [],
            "surfaces": [],
            "tractograms": [],
        }
    )
    viewer._drain_pending_visualizations()
    _assert_slice_visibility(viewer._image_visualizations[-1], [True, True, True])
    _assert_slice_visibility(original, [False, True, True])


def test_global_position_preserves_unsynchronized_shared_state_without_affine(
    make_skyline,
):
    viewer = make_skyline(
        images=[(_volume(), None, name) for name in ("reference", "fixed", "source")]
    )
    reference, fixed, source = viewer._image_visualizations
    source.update_state(np.array([2.0, 2.0, 2.0]))
    viewer._synchronize_visualizations(source, source.state)
    fixed._synchronize = False
    source._synchronize = False
    before = np.array(fixed.state).copy()
    before_planes = np.array([child.material.plane for child in fixed.actor.children])

    viewer._set_global_slice_position(0, 1)

    npt.assert_allclose(reference.state, [1, 2, 2])
    npt.assert_array_equal(fixed.state, before)
    npt.assert_array_equal(
        [child.material.plane for child in fixed.actor.children], before_planes
    )
    for image in viewer._image_visualizations:
        image.active = image is fixed
    viewer._arrange_image_actors()
    assert viewer.active_image is fixed
    npt.assert_allclose(
        [child.material.plane[3] for child in fixed.actor.children],
        before_planes[:, 3] + len(viewer._image_visualizations) * 0.005,
    )


def test_layers_opened_together_start_at_the_same_slices(make_skyline):
    shifted = (_volume(seed=1), SHIFTED_SCALED_AFFINE, "shifted.nii.gz")
    viewer = make_skyline(
        images=[_image_input(), shifted], peaks=[_peak_input()], sh_coeffs=[_sh_input()]
    )
    middle = np.mean(viewer.active_image.bounds, axis=0)

    for viz in viewer.visualizations:
        npt.assert_allclose(viz.state[:3], middle, err_msg=viz.name)


@pytest.mark.parametrize(
    "white_opacity, black_opacity", [(100, 100), (50, 50), (50, 100)]
)
@pytest.mark.parametrize(
    "direction, view_up",
    [
        ((-1, 0, 0), (0, 0, 1)),
        ((1, 0, 0), (0, 0, 1)),
        ((0, -1, 0), (0, 0, 1)),
        ((0, 1, 0), (0, 0, 1)),
        ((0, 0, -1), (0, 1, 0)),
        ((0, 0, 1), (0, 1, 0)),
    ],
)
def test_the_active_image_is_on_top_from_every_side(
    make_skyline, direction, view_up, white_opacity, black_opacity
):
    # The corners differ, as they must not decide which image is on top.
    shifted = (_volume(), np.diag([1.5, 1.5, 1.5, 1.0]), "black.nii.gz")
    viewer = make_skyline(images=[_image_input("white.nii.gz"), shifted])
    white, black = viewer._image_visualizations
    white._set_clim((-2, -1))
    black._set_clim((2, 3))
    for image, opacity in ((white, white_opacity), (black, black_opacity)):
        image.opacity = opacity
        image._set_opacity(opacity)
    screen = viewer.window.screens[0]
    set_camera_from_axis(screen, direction, view_up=view_up, flip_on_repeat=False)

    levels = []
    for active in (white, black, white):
        for image in (white, black):
            image.active = image is active
        viewer._arrange_image_actors()
        render_screens(viewer.window.renderer, viewer.window.screens)
        pixels = np.asarray(viewer.window.renderer.snapshot())
        height, width = pixels.shape[:2]
        # Beside the center, where the two other slices are seen edge-on.
        crop = pixels[height // 2 - 30 : height // 2 - 10]
        levels.append(crop[:, width // 2 - 30 : width // 2 - 10, 0].mean())

    assert levels[0] > levels[1] + 30
    npt.assert_allclose(levels[2], levels[0], atol=1)


def test_a_second_image_does_not_fade_a_translucent_surface(make_skyline):
    vertices = np.array(
        [[-9, -9, 30], [20, -9, 30], [-9, 20, 30], [20, 20, 30]], dtype=np.float32
    )
    faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32)
    levels = []
    for names in (("a",), ("a", "b")):
        viewer = make_skyline(
            images=[_image_input(name) for name in names],
            surfaces=[(vertices, faces, "surf.gii")],
        )
        viewer._surface_visualizations[0]._set_opacity(50)
        for image in viewer._image_visualizations:
            image._set_clim((2, 3))
        viewer.active_image.opacity = 60
        viewer.active_image._set_opacity(60)
        viewer._arrange_image_actors()
        render_screens(viewer.window.renderer, viewer.window.screens)
        pixels = np.asarray(viewer.window.renderer.snapshot())
        height, width = pixels.shape[:2]
        crop = pixels[height // 2 - 30 : height // 2 - 10]
        levels.append(crop[:, width // 2 - 30 : width // 2 - 10, :3].mean())

    assert levels[0] > 10
    npt.assert_allclose(levels[1], levels[0], atol=1)


def _wait_for_images(viewer, count):
    deadline = time.monotonic() + 10
    while len(viewer._image_visualizations) < count and time.monotonic() < deadline:
        process_async_callbacks()
        viewer._drain_pending_visualizations()
        time.sleep(0.01)


def test_files_received_from_other_launches_load_into_the_viewer(
    make_skyline, tmp_path
):
    path = tmp_path / "second.nii.gz"
    save_nifti(str(path), _volume(seed=3), AFFINE)
    viewer = make_skyline(images=[_image_input()])
    viewer._pending_open_paths = [str(path)]

    viewer._open_pending_files()

    assert viewer._pending_open_paths == []
    _wait_for_images(viewer, 2)
    assert len(viewer._image_visualizations) == 2
    assert viewer._image_visualizations[-1].name == "second.nii.gz"


def test_dropped_files_load_into_the_viewer(make_skyline, tmp_path):
    path = tmp_path / "dropped.nii.gz"
    save_nifti(str(path), _volume(seed=4), AFFINE)
    viewer = make_skyline(images=[_image_input()])

    viewer.handle_drop([str(path), str(path)])

    assert viewer._pending_open_paths == [str(path)]
    viewer._open_pending_files()
    _wait_for_images(viewer, 2)
    assert viewer._image_visualizations[-1].name == "dropped.nii.gz"


@pytest.mark.parametrize(
    ("kind", "reason"),
    [
        ("text", "unsupported file type"),
        ("upper", "lower case"),
        ("folder", "no such file"),
        ("relative", "must be absolute"),
    ],
)
def test_dropped_files_skyline_cannot_open_are_skipped_with_a_warning(
    make_skyline, tmp_path, caplog, kind, reason
):
    good = tmp_path / "good.nii.gz"
    save_nifti(str(good), _volume(seed=4), AFFINE)
    bad = {
        "text": tmp_path / "notes.txt",
        "upper": tmp_path / "UPPER.NII.GZ",
        "folder": tmp_path / "folder.nii.gz",
        "relative": "rel.nii.gz",
    }[kind]
    if kind in ("text", "upper"):
        bad.write_text("x")
    elif kind == "folder":
        bad.mkdir()
    viewer = make_skyline()

    with caplog.at_level(logging.WARNING):
        viewer.handle_drop([str(bad), str(good)])

    assert viewer._pending_open_paths == [str(good)]
    assert "Skyline cannot open" in caplog.text
    assert reason in caplog.text


def _touch_files(tmp_path, count):
    paths = [tmp_path / f"file{index}.nii.gz" for index in range(count)]
    for path in paths:
        path.touch()
    return [str(path) for path in paths]


@pytest.mark.parametrize("batches", [(MAX_FILES + 1,), (MAX_FILES - 1, 3)])
def test_dropping_more_than_the_file_limit_keeps_the_first_files(
    make_skyline, tmp_path, caplog, batches
):
    paths = _touch_files(tmp_path, sum(batches))
    viewer = make_skyline()

    with caplog.at_level(logging.WARNING):
        start = 0
        for size in batches:
            viewer.handle_drop(paths[start : start + size])
            start += size

    assert viewer._pending_open_paths == paths[:MAX_FILES]
    assert f"at most {MAX_FILES} files" in caplog.text


def test_dropping_a_queued_file_again_does_not_count_against_the_limit(
    make_skyline, tmp_path, caplog
):
    paths = _touch_files(tmp_path, MAX_FILES)
    viewer = make_skyline()
    viewer.handle_drop(paths)

    with caplog.at_level(logging.WARNING):
        viewer.handle_drop(paths[:1])

    assert viewer._pending_open_paths == paths
    assert "at most" not in caplog.text


def test_roi_drawing_pauses_the_camera_controller(image_skyline):
    window = image_skyline.window
    controller = window.screens[0].controller

    image_skyline.set_roi_drawing(True)
    assert window.drawing_enabled is True
    assert controller.enabled is False
    image_skyline.set_roi_drawing(False)

    assert window.drawing_enabled is False
    assert controller.enabled is True


def test_roi_drawing_needs_an_image(make_skyline):
    viewer = make_skyline(rois=[_roi_input()])

    viewer.set_roi_drawing(True)

    assert viewer.roi_drawing is False
    assert viewer.window.drawing_enabled is False
    assert viewer.window.screens[0].controller.enabled is True


def test_drawn_stroke_becomes_an_roi_visualization(
    image_skyline, rectangle, draw_stroke
):
    image_skyline.set_roi_drawing(True)

    draw_stroke(image_skyline.active_image, rectangle)

    (roi,) = image_skyline._roi_visualizations
    assert isinstance(roi, ROI3D)
    assert roi.roi.sum() == 6
    assert len(roi.outline) == 4
    npt.assert_allclose(roi.affine, image_skyline.active_image.affine)


def test_stroke_is_ignored_while_drawing_is_off(image_skyline, rectangle, draw_stroke):
    draw_stroke(image_skyline.active_image, rectangle)

    assert image_skyline._roi_visualizations == []


def test_each_drawn_stroke_gets_its_own_roi_name(image_skyline, rectangle, draw_stroke):
    image_skyline.set_roi_drawing(True)

    draw_stroke(image_skyline.active_image, rectangle)
    draw_stroke(image_skyline.active_image, rectangle + 1)

    names = [roi.path for roi in image_skyline._roi_visualizations]
    assert len(set(names)) == 2


def test_image_added_while_drawing_yields_an_roi_from_a_stroke(
    image_skyline, rectangle, draw_stroke
):
    image_skyline.set_roi_drawing(True)
    second = Image3D("second.nii.gz", _volume(seed=2), affine=AFFINE)

    image_skyline._add_visualization(second)
    draw_stroke(second, rectangle)

    (roi,) = image_skyline._roi_visualizations
    assert roi.roi.sum() == 6


def test_refresh_keeps_the_roi_preview_in_the_scene(image_skyline):
    image_skyline.set_roi_drawing(True)
    image_skyline._show_roi_preview(np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0]]))
    preview = image_skyline._roi_preview
    scene = image_skyline.window.screens[0].scene.main_scene

    image_skyline._perform_refresh()

    assert preview in scene.children


def test_roi_preview_is_a_dotted_segment_over_an_opaque_slice(image_skyline):
    window = image_skyline.window
    behind = image_skyline.active_image.state[2] - 0.5
    segment = np.array([[1.5, 1.5, behind], [6.5, 1.5, behind]])

    image_skyline._show_roi_preview(segment)

    preview = image_skyline._roi_preview
    assert preview.material.dash_pattern
    npt.assert_allclose(preview.geometry.positions.data, segment)
    render_screens(window.renderer, window.screens)
    pixels = np.asarray(window.snapshot())[..., :3]
    assert np.sum(np.all(pixels == (255, 255, 153), axis=-1)) > 100


def _scene_lines(viewer):
    scene = viewer.window.screens[0].scene.main_scene
    return list(scene.iter(lambda obj: isinstance(obj, Line)))


def _release_at(viewer, fraction):
    x, y, width, height = viewer.window.screens[0].viewport.rect
    viewer.window.renderer.dispatch_event(
        PointerEvent(
            type="pointer_up",
            x=x + fraction * width,
            y=y + fraction * height,
            button=1,
        )
    )


def test_fury_draws_the_stroke_while_it_is_drawn(image_skyline, rectangle, draw_stroke):
    image_skyline.set_roi_drawing(True)

    draw_stroke(
        image_skyline.active_image,
        rectangle,
        window=image_skyline.window,
        release=False,
    )
    image_skyline._perform_refresh()

    fury_stroke, closing = sorted(
        _scene_lines(image_skyline), key=lambda obj: bool(obj.material.dash_pattern)
    )
    assert closing.material.dash_pattern
    assert len(fury_stroke.geometry.positions.data) >= len(rectangle)


def test_a_released_stroke_leaves_only_the_roi(image_skyline, rectangle, draw_stroke):
    image_skyline.set_roi_drawing(True)

    draw_stroke(image_skyline.active_image, rectangle, window=image_skyline.window)

    assert len(image_skyline._roi_visualizations) == 1
    assert _scene_lines(image_skyline) == []


def test_a_stroke_released_off_its_slice_still_ends(
    image_skyline, rectangle, draw_stroke
):
    image_skyline.set_roi_drawing(True)
    draw_stroke(
        image_skyline.active_image,
        rectangle,
        window=image_skyline.window,
        release=False,
    )

    _release_at(image_skyline, 0.99)

    assert len(image_skyline._roi_visualizations) == 1
    assert _scene_lines(image_skyline) == []


def test_a_stroke_started_off_the_images_leaves_no_line(image_skyline):
    image_skyline.set_roi_drawing(True)
    window = image_skyline.window
    x, y, width, height = window.screens[0].viewport.rect

    for kind, fraction in (("pointer_down", 0.05), ("pointer_move", 0.1)):
        window.renderer.dispatch_event(
            PointerEvent(
                type=kind,
                x=x + fraction * width,
                y=y + fraction * height,
                button=1,
                buttons=(1,),
            )
        )
    assert len(_scene_lines(image_skyline)) == 1
    _release_at(image_skyline, 0.1)

    assert _scene_lines(image_skyline) == []
    assert image_skyline._roi_visualizations == []


def test_roi_drawing_off_during_ui_draw_defers_clearing_the_preview(
    image_skyline,
):
    image_skyline.set_roi_drawing(True)
    image_skyline._show_roi_preview(np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0]]))
    preview = image_skyline._roi_preview
    scene = image_skyline.window.screens[0].scene.main_scene

    image_skyline._is_drawing_ui = True
    image_skyline.set_roi_drawing(False)
    assert preview in scene.children
    image_skyline._is_drawing_ui = False
    image_skyline._flush_pending_scene_ops()

    assert image_skyline._roi_preview is None
    assert preview not in scene.children


def test_removing_the_last_image_ends_roi_drawing(image_skyline):
    image_skyline.set_roi_drawing(True)

    image_skyline._remove_visualization(image_skyline.active_image)

    assert image_skyline.roi_drawing is False
    assert image_skyline.window.screens[0].controller.enabled is True


def test_picked_voxel_syncs_to_the_same_world_point_in_other_images(
    two_grids_skyline,
):
    _, identity, shifted = two_grids_skyline

    _click(identity, (4, 6, 6))
    assert identity._picked_voxel == (4, 6, 6)
    assert shifted._picked_voxel == (1, 3, 4)
    npt.assert_array_equal(shifted.picked_intensity, shifted.dwi[1, 3, 4])

    _click(shifted, (2, 3, 3))
    assert identity._picked_voxel == (6, 6, 4)
    npt.assert_array_equal(identity.picked_intensity, identity.dwi[6, 6, 4])


def test_picked_voxel_outside_another_image_clears_its_pick(two_grids_skyline):
    _, identity, shifted = two_grids_skyline
    _click(shifted, (2, 3, 3))
    assert identity._picked_voxel == (6, 6, 4)

    _click(shifted, (3, 3, 3))

    assert shifted._picked_voxel == (3, 3, 3)
    assert identity._picked_voxel is None
    assert identity.picked_intensity is None


@pytest.mark.parametrize("source_sync, target_sync", [(False, True), (True, False)])
def test_picked_voxel_does_not_sync_when_either_view_has_sync_off(
    two_grids_skyline, source_sync, target_sync
):
    _, identity, shifted = two_grids_skyline
    identity._synchronize = source_sync
    shifted._synchronize = target_sync

    _click(identity, (4, 6, 6))

    assert identity._picked_voxel == (4, 6, 6)
    assert shifted._picked_voxel is None
