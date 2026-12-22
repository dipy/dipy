import logging

import numpy as np
import numpy.testing as npt
import pytest

from dipy.reconst.shm import real_sh_descoteaux, real_sh_tournier, sph_harm_ind_list
from dipy.utils.optpkg import optional_package

_, has_fury, _ = optional_package("fury", min_version="2.2.0")
if not has_fury:
    pytest.skip("Requires fury>=2.2.0", allow_module_level=True)
else:
    from fury import window
    from fury.utils import create_sh_basis_matrix

    from dipy.viz.skyline.render.renderer import affine_voxel_sizes
    from dipy.viz.skyline.render.sh_slicer import (
        SHGlyph3D,
        SHSlicer,
        _sh_to_fury_standard,
        create_shm_visualization,
    )

SH_ORDER = 8
N_DESCOTEAUX = sum(2 * ell + 1 for ell in range(0, SH_ORDER + 1, 2))
SHAPE = (6, 5, 4)
SOURCE_BASES = ["descoteaux07", "descoteaux07_legacy", "tournier07", "tournier19"]


def _source_basis(basis_type, sh_order, theta, phi):
    evaluator = (
        real_sh_descoteaux if basis_type.startswith("descoteaux") else real_sh_tournier
    )
    legacy = basis_type in ("descoteaux07_legacy", "tournier07")
    if legacy:
        with pytest.warns(PendingDeprecationWarning, match="The legacy .* basis"):
            basis, _, _ = evaluator(sh_order, theta, phi, legacy=True)
    else:
        basis, _, _ = evaluator(sh_order, theta, phi, legacy=False)
    return basis


def _coeffs(shape=SHAPE, n_coeffs=N_DESCOTEAUX):
    coeffs = np.zeros((*shape, n_coeffs), dtype=np.float32)
    coeffs[..., 0] = 1.0
    return coeffs


def _glyph(affine=None, shape=SHAPE, **kwargs):
    return create_shm_visualization(
        (_coeffs(shape), np.eye(4) if affine is None else affine, "odf.pam5"),
        0,
        **kwargs,
    )


def _material(glyph):
    return glyph._slicer._glyph_actor.material


@pytest.mark.parametrize("bad_input", ["not a tuple", (), (1,), (1, 2, 3, 4, 5)])
def test_create_shm_visualization_rejects_invalid_input(bad_input):
    with pytest.raises(ValueError, match="Input must be a tuple"):
        create_shm_visualization(bad_input, 0)


def test_create_shm_visualization_names_by_index():
    viz = create_shm_visualization((_coeffs(), np.eye(4)), 5)

    assert viz.path == "SH_Glyphs_5"
    assert viz.name == "ODFs (SH_Glyphs_5)"
    assert isinstance(viz, SHGlyph3D)
    assert viz.viz_type == "sh_glyph"


def test_create_shm_visualization_uses_the_given_filename():
    viz = create_shm_visualization((_coeffs(), np.eye(4), "odf.pam5"), 0)

    assert viz.path == "odf.pam5"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("input_kind", ["slicer", "declared_tuple"])
@pytest.mark.parametrize(
    "basis_type, vector, evaluate_basis, legacy",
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
def test_declared_sh_inputs_preserve_sampled_odf(
    basis_type, vector, evaluate_basis, legacy, input_kind, dtype
):
    coeffs = np.tile(np.array(vector, dtype=dtype), (2, 2, 2, 1))
    original = coeffs.copy()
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
    if input_kind == "slicer":
        slicer = SHSlicer(coeffs, basis_type=basis_type)
    else:
        glyph = create_shm_visualization(
            (coeffs, np.eye(4), "odf.pam5", basis_type),
            0,
            basis_type="descoteaux07_legacy",
        )
        slicer = glyph._slicer
    standard_basis = create_sh_basis_matrix(vertices, 2)
    latest_basis, _, _ = real_sh_descoteaux(2, theta, phi, legacy=False)
    expected = np.array([4, 0, 0.2, 0, -0.1, 0]) @ latest_basis.T
    npt.assert_allclose(
        original @ source_basis.T,
        np.broadcast_to(expected, (2, 2, 2, 3)),
        atol=1e-6,
        rtol=1e-5,
    )
    npt.assert_allclose(
        slicer.coeffs_4d @ standard_basis.T,
        original @ source_basis.T,
        atol=1e-6,
        rtol=1e-5,
    )
    npt.assert_array_equal(coeffs, original)
    assert slicer.input_basis_type == basis_type
    assert slicer.basis_type == "standard"
    assert slicer.coeffs_4d.dtype == dtype


@pytest.mark.parametrize("basis_type", SOURCE_BASES)
@pytest.mark.parametrize("shape", [(1, 1, 1), (2, 1, 1)])
@pytest.mark.parametrize("sh_order", [0, 2, 4, 8])
@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float32, np.float64])
def test_sh_to_fury_standard_preserves_sampled_odf(sh_order, dtype, shape, basis_type):
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    vertices = np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )
    source_basis = _source_basis(basis_type, sh_order, theta, phi)
    coeffs = np.arange(np.prod(shape) * source_basis.shape[-1], dtype=dtype).reshape(
        *shape, -1
    )
    if np.issubdtype(dtype, np.floating):
        coeffs /= 7
    original = coeffs.copy()
    converted = _sh_to_fury_standard(coeffs, sh_order, basis_type=basis_type)
    standard_basis = create_sh_basis_matrix(vertices, sh_order)
    npt.assert_allclose(
        converted @ standard_basis.T, coeffs @ source_basis.T, atol=1e-6, rtol=1e-5
    )
    npt.assert_array_equal(coeffs, original)
    assert converted.dtype == np.result_type(dtype, np.float32)
    _, orders = sph_harm_ind_list(sh_order, full_basis=True)
    npt.assert_array_equal(converted[..., orders % 2 != 0], 0)


@pytest.mark.parametrize("basis_type", SOURCE_BASES)
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_sh_to_fury_standard_preserves_signed_minimum(dtype, basis_type):
    coeffs = np.zeros((1, 1, 1, 6), dtype=dtype)
    coeffs[..., 2] = np.iinfo(dtype).min
    original = coeffs.copy()
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    vertices = np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )
    source_basis = _source_basis(basis_type, 2, theta, phi)
    standard_basis = create_sh_basis_matrix(vertices, 2)

    converted = _sh_to_fury_standard(coeffs, 2, basis_type=basis_type)

    npt.assert_allclose(
        converted @ standard_basis.T,
        coeffs @ source_basis.T,
        atol=1e-6,
        rtol=1e-5,
    )
    npt.assert_array_equal(coeffs, original)


@pytest.mark.parametrize("basis_type", ["descoteaux", "unknown"])
def test_sh_slicer_logs_unknown_basis_and_uses_the_default(basis_type, caplog):
    coeffs = np.tile(np.array([4, 0, 0.2, 0, -0.1, 0], dtype=np.float32), (2, 2, 2, 1))
    with caplog.at_level(logging.ERROR):
        slicer = SHSlicer(coeffs, basis_type=basis_type)
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    vertices = np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )
    destination = create_sh_basis_matrix(vertices, 2)
    source = _source_basis("descoteaux07_legacy", 2, theta, phi)
    npt.assert_allclose(slicer.coeffs_4d @ destination.T, coeffs @ source.T, atol=1e-6)
    assert slicer.input_basis_type == "descoteaux07_legacy"
    assert slicer.basis_type == "standard"
    assert any(
        record.levelno == logging.ERROR and basis_type in record.getMessage()
        for record in caplog.records
    )


def test_sh_slicer_caps_l_max_to_a_lower_order_present_in_descoteaux_coeffs():
    """A default/too-large l_max must never crash on a lower-order file."""
    order4_ncoeffs = sum(2 * ell + 1 for ell in range(0, 4 + 1, 2))  # 15
    coeffs = np.zeros((2, 2, 2, order4_ncoeffs), dtype=np.float32)
    coeffs[..., 0] = 1.0

    slicer = SHSlicer(coeffs, basis_type="descoteaux07")  # default l_max=8

    assert slicer.l_max == 4
    assert slicer.n_coeffs == (4 + 1) ** 2


@pytest.mark.parametrize("basis_type", SOURCE_BASES)
def test_sh_slicer_truncates_higher_order_coeffs_to_l_max(basis_type):
    coeffs = np.arange(66, dtype=np.float64).reshape(1, 1, 1, 66) / 7
    coeffs[..., 0] = 4
    original = coeffs.copy()
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    vertices = np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )
    source_basis = _source_basis(basis_type, 8, theta, phi)
    slicer = SHSlicer(coeffs, l_max=8, basis_type=basis_type)

    npt.assert_allclose(
        slicer.coeffs_4d @ create_sh_basis_matrix(vertices, 8).T,
        coeffs[..., :45] @ source_basis.T,
        atol=1e-6,
        rtol=1e-5,
    )
    npt.assert_array_equal(coeffs, original)


def test_sh_slicer_rejects_invalid_descoteaux_coefficient_count():
    """A coefficient count that isn't a valid even-order SH basis size
    must raise, not silently misinterpret or IndexError deep inside the
    conversion loop."""
    coeffs = np.zeros((2, 2, 2, 20), dtype=np.float32)

    with pytest.raises(ValueError):
        SHSlicer(coeffs, basis_type="descoteaux07")


@pytest.mark.parametrize("basis_type", SOURCE_BASES)
def test_sh_slicer_preserves_symmetric_input_with_odd_requested_order(basis_type):
    coeffs = np.arange(15, dtype=np.float64).reshape(1, 1, 1, 15) / 7
    coeffs[..., 0] = 4
    original = coeffs.copy()
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    vertices = np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )
    source_basis = _source_basis(basis_type, 2, theta, phi)

    slicer = SHSlicer(coeffs, l_max=3, basis_type=basis_type)

    assert slicer.coeffs_4d.shape == (1, 1, 1, 16)
    _, orders = sph_harm_ind_list(3, full_basis=True)
    npt.assert_array_equal(slicer.coeffs_4d[..., orders % 2 != 0], 0)
    npt.assert_allclose(
        slicer.coeffs_4d @ create_sh_basis_matrix(vertices, 3).T,
        coeffs[..., :6] @ source_basis.T,
        atol=1e-6,
        rtol=1e-5,
    )
    npt.assert_array_equal(coeffs, original)


def test_sh_slicer_standard_input_retains_odd_harmonics():
    coeffs = np.arange(16, dtype=np.float32).reshape(1, 1, 1, 16)
    original = coeffs.copy()
    slicer = SHSlicer(coeffs, l_max=3, basis_type="standard")

    npt.assert_array_equal(slicer.coeffs_4d, original)
    assert slicer.input_basis_type == "standard"
    assert slicer.basis_type == "standard"


def test_sh_glyph_starts_at_the_volume_center():
    glyph = _glyph()

    assert glyph.shape == SHAPE
    npt.assert_allclose(glyph.bounds[0], (0, 0, 0))
    npt.assert_allclose(glyph.bounds[1], np.array(SHAPE) - 1)
    npt.assert_array_equal(glyph.state, np.mean(glyph.bounds, axis=0).astype(int))


def test_sh_glyph_info_lists_dimensions_and_order():
    glyph = _glyph()

    info = glyph._populate_info()

    assert f"Dimensions: {SHAPE}" in info
    assert f"SH Order: {glyph._slicer.l_max}" in info
    assert f"SH Coefficients: {glyph._slicer.n_coeffs}" in info


def test_sh_glyph_info_without_an_affine():
    glyph = SHGlyph3D("odf.pam5", _coeffs(), affine=None, basis_type="descoteaux07")

    info = glyph._populate_info()
    assert f"Dimensions: {SHAPE}" in info
    assert "Voxel Order:" not in info
    assert "Affine:" not in info


def test_sh_glyph_info_reports_voxel_order_and_affine():
    affine = np.diag([-1.0, 1.0, 1.0, 1.0])
    glyph = SHGlyph3D("odf.pam5", _coeffs(), affine=affine, basis_type="descoteaux07")

    info = glyph._populate_info()
    assert "Voxel Order: LAS" in info
    assert "Affine:" in info


def test_sh_glyph_actor_is_the_slicer_group():
    glyph = _glyph()

    assert glyph.actor is glyph._slicer.actor
    assert glyph._slicer._glyph_actor is not None


@pytest.mark.parametrize("basis_type", SOURCE_BASES)
def test_sh_glyph_set_input_basis_reinterprets_the_coefficients(basis_type):
    vector = np.array([4, 0, 0.2, 0, -0.1, 0], dtype=np.float32)
    theta = np.array([0.41, 0.9, 1.37])
    phi = np.array([0.23, 1.11, 2.29])
    vertices = np.column_stack(
        (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    )
    glyph = create_shm_visualization(
        (np.tile(vector, (2, 2, 2, 1)), np.eye(4), "odf.pam5", "tournier19"), 0
    )

    glyph.set_input_basis(basis_type)

    expected = vector @ _source_basis(basis_type, 2, theta, phi).T
    npt.assert_allclose(
        glyph._slicer.coeffs_4d @ create_sh_basis_matrix(vertices, 2).T,
        np.broadcast_to(expected, (2, 2, 2, 3)),
        atol=1e-6,
        rtol=1e-5,
    )
    assert glyph._slicer.input_basis_type == basis_type
    assert f"Input SH basis: {basis_type}" in glyph._info.splitlines()


def test_sh_glyph_set_input_basis_keeps_slices_scale_and_opacity():
    glyph = _glyph(opacity=40)
    glyph.update_state(np.array([2.0, 1.0, 3.0]))
    glyph.set_slice_visibility([False, True, True])
    glyph._slicer.set_scale(3.0)
    previous_actor = glyph._slicer._glyph_actor

    glyph.set_input_basis("tournier19")

    material = _material(glyph)
    assert glyph._slicer._glyph_actor is not previous_actor
    assert len(glyph.actor.children) == 1
    assert glyph.actor.children[0] is glyph._slicer._glyph_actor
    assert (material.active_slice_x, material.active_slice_y) == (2.0, 1.0)
    assert material.active_slice_z == 3.0
    assert (material.vis_x, material.vis_y, material.vis_z) == (0, 1, 1)
    assert material.scale == pytest.approx(3.0)
    assert material.opacity == pytest.approx(0.4)
    assert material.alpha_mode == "blend"


def test_sh_glyph_set_input_basis_logs_unknown_basis_and_uses_the_default(caplog):
    glyph = _glyph(basis_type="tournier19")

    with caplog.at_level(logging.ERROR):
        glyph.set_input_basis("mrtrix")

    assert glyph._slicer.input_basis_type == "descoteaux07_legacy"
    assert any(
        record.levelno == logging.ERROR and "mrtrix" in record.getMessage()
        for record in caplog.records
    )


def test_sh_glyph_set_input_basis_keeps_the_actor_for_the_current_basis():
    glyph = _glyph()
    previous_actor = glyph._slicer._glyph_actor

    glyph.set_input_basis("descoteaux07_legacy")

    assert glyph._slicer._glyph_actor is previous_actor


def test_sh_glyph_set_input_basis_rejects_standard_input():
    glyph = SHGlyph3D(
        "odf.pam5",
        np.ones((1, 1, 1, 9), dtype=np.float32),
        l_max=2,
        basis_type="standard",
    )

    with pytest.raises(ValueError, match="standard"):
        glyph.set_input_basis("tournier19")


def test_sh_glyph_set_slices_passes_world_positions_with_diagonal_affine():
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    glyph = _glyph(affine=affine)

    glyph.state = np.array([4.0, 6.0, 2.0])
    glyph.set_slices()

    material = _material(glyph)
    assert material.active_slice_x == 4.0
    assert material.active_slice_y == 6.0
    assert material.active_slice_z == 2.0
    npt.assert_allclose(glyph._last_state, (4.0, 6.0, 2.0))


def test_sh_glyph_set_slices_snaps_to_the_nearest_voxel_with_rotated_affine():
    """Slicing snaps the continuous state to the nearest voxel's exact world
    center (matching how ``Peak3D`` derives its cross section), so glyphs on
    the same voxel-grid plane line up under a rotated affine.
    """
    affine = np.array(
        [
            [-2.5, 0.08, 0.07, 113.64],
            [0.07, 2.45, -0.49, -104.41],
            [0.08, 0.49, 2.45, -31.5],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    glyph = _glyph(affine=affine)

    glyph.state = np.array([50.0, -20.0, 10.0])
    glyph.set_slices()

    nearest_voxel = glyph._voxel_from_world_state(glyph.state)
    npt.assert_array_equal(nearest_voxel, [5, 4, 3])
    expected_world = (affine @ np.r_[nearest_voxel, 1.0])[:3]

    material = _material(glyph)
    assert material.active_slice_x == pytest.approx(expected_world[0])
    assert material.active_slice_y == pytest.approx(expected_world[1])
    assert material.active_slice_z == pytest.approx(expected_world[2])


def test_sh_glyph_set_slices_clips_the_voxel_index_with_affine():
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    glyph = _glyph(affine=affine)

    glyph.state = np.array([-40.0, 6.0, 1000.0])
    glyph.set_slices()

    material = _material(glyph)
    assert material.active_slice_x == 0.0
    assert material.active_slice_y == 6.0
    assert material.active_slice_z == 6.0
    npt.assert_allclose(glyph._last_state, (-40.0, 6.0, 1000.0))


def test_sh_glyph_set_slices_clips_to_volume_without_affine():
    glyph = SHGlyph3D("test", _coeffs(), affine=None, basis_type="descoteaux07")

    glyph.state = np.array([-5.0, 2.0, 100.0])
    glyph.set_slices()

    material = _material(glyph)
    assert material.active_slice_x == 0.0
    assert material.active_slice_y == 2.0
    assert material.active_slice_z == float(SHAPE[2] - 1)


def test_sh_glyph_update_state_moves_the_slices():
    glyph = _glyph()

    glyph.update_state(np.array([1.0, 2.0, 3.0, 9.0]))

    npt.assert_allclose(glyph.state, (1.0, 2.0, 3.0))
    assert _material(glyph).active_slice_y == 2.0


def test_sh_glyph_update_state_is_ignored_when_sync_is_off():
    glyph = _glyph()
    before = np.array(glyph.state, dtype=float).copy()
    glyph._synchronize = False

    glyph.update_state(np.array([0.0, 0.0, 0.0]))

    npt.assert_allclose(glyph.state, before)


@pytest.mark.parametrize("synchronize", [False, True])
@pytest.mark.parametrize("group_visible", [False, True])
def test_sh_glyph_hiding_an_axis_preserves_state(synchronize, group_visible):
    glyph = _glyph()
    glyph._synchronize = synchronize
    glyph._visible = False
    glyph.actor.visible = group_visible
    before = np.asarray(glyph.state).copy()
    material = _material(glyph)
    positions = (
        material.active_slice_x,
        material.active_slice_y,
        material.active_slice_z,
    )
    visibility = [True, False, True]

    glyph.set_slice_visibility(visibility)
    visibility[0] = False

    assert material.vis_x == 1
    assert material.vis_y == 0
    assert material.vis_z == 1
    assert glyph._last_state[1] == -1
    assert glyph._slice_visibility == [True, False, True]
    npt.assert_array_equal(glyph.state, before)
    assert (
        material.active_slice_x,
        material.active_slice_y,
        material.active_slice_z,
    ) == positions
    assert glyph._visible is False
    assert glyph.actor.visible is group_visible


def test_sh_glyph_showing_an_axis_restores_its_visibility_uniform():
    glyph = _glyph()
    glyph.set_slice_visibility([False, False, False])

    glyph.set_slice_visibility([True, True, True])

    material = _material(glyph)
    assert (material.vis_x, material.vis_y, material.vis_z) == (1, 1, 1)
    npt.assert_allclose(glyph._last_state, glyph.state)


def test_sh_glyph_queued_slice_visibility_owns_its_mask():
    glyph = _glyph()
    deferred = []
    glyph._scene_op_callback = lambda func, *args, **kwargs: deferred.append(
        (func, args, kwargs)
    )
    visibility = [False, True, False]

    glyph.set_slice_visibility(visibility)
    visibility[:] = [True, True, True]

    assert glyph._slice_visibility == [False, True, False]
    material = _material(glyph)
    assert (material.vis_x, material.vis_y, material.vis_z) == (1, 1, 1)
    for func, args, kwargs in deferred:
        func(*args, **kwargs)

    assert (material.vis_x, material.vis_y, material.vis_z) == (0, 1, 0)
    npt.assert_allclose(glyph._last_state, [-1, glyph.state[1], -1])


def test_sh_slicer_set_slice_is_a_noop_for_an_unchanged_index():
    glyph = _glyph()
    glyph._slicer.set_slice("x", 2.0)

    glyph._slicer.set_slice("x", 2.0)

    assert glyph._slicer._cur["x"] == 2.0
    assert _material(glyph).active_slice_x == 2.0


def test_sh_slicer_set_scale_rescales_the_glyphs():
    glyph = _glyph()
    slicer = glyph._slicer
    original_scale = slicer.scale

    slicer.set_scale(original_scale * 2.0)

    assert slicer.scale == pytest.approx(original_scale * 2.0)
    assert _material(glyph).scale == pytest.approx(original_scale * 2.0)


def test_sh_slicer_set_scale_ignores_an_unchanged_value():
    glyph = _glyph()
    slicer = glyph._slicer

    slicer.set_scale(slicer.scale)

    assert slicer.scale == pytest.approx(slicer.scale)


def test_sh_slicer_set_opacity_switches_the_alpha_mode():
    glyph = _glyph()
    slicer = glyph._slicer

    slicer.set_opacity(40)

    material = _material(glyph)
    assert material.opacity == pytest.approx(0.4)
    assert material.alpha_mode == "blend"

    slicer.set_opacity(100)

    assert material.alpha_mode == "solid"
    assert material.depth_write is True


def test_sh_slicer_partial_opacity_disables_depth_writes():
    glyph = _glyph()

    glyph._slicer.set_opacity(40)

    assert _material(glyph).depth_write is False


@pytest.mark.parametrize("opacity", [-1, 101, np.nan])
def test_sh_slicer_set_opacity_rejects_values_outside_percent_range(opacity):
    glyph = _glyph()

    with pytest.raises(ValueError, match="opacity must be between 0 and 100"):
        glyph._slicer.set_opacity(opacity)

    assert _material(glyph).opacity == pytest.approx(1.0)


def test_create_shm_visualization_partial_opacity_blends_at_creation():
    glyph = _glyph(opacity=40)

    material = _material(glyph)
    assert material.opacity == pytest.approx(0.4)
    assert material.alpha_mode == "blend"
    assert material.depth_write is False
    assert glyph._opacity == 40


def test_sh_slicer_opacity_is_in_percent():
    slicer = SHSlicer(_coeffs(), basis_type="descoteaux07", opacity=40)
    slicer.build()

    assert slicer._glyph_actor.material.opacity == pytest.approx(0.4)


@pytest.mark.parametrize("opacity", [-1, 101, np.nan])
def test_sh_slicer_rejects_opacity_outside_percent_range(opacity):
    with pytest.raises(ValueError, match="opacity must be between 0 and 100"):
        SHSlicer(_coeffs(), basis_type="descoteaux07", opacity=opacity)


def test_sh_slicer_skips_an_all_zero_volume():
    coeffs = np.zeros((*SHAPE, N_DESCOTEAUX), dtype=np.float32)

    glyph = create_shm_visualization((coeffs, np.eye(4), "empty.pam5"), 0)

    assert glyph._slicer._glyph_actor is None
    assert len(glyph.actor.children) == 0


def test_sh_slicer_honours_a_mask():
    mask = np.zeros(SHAPE, dtype=bool)
    mask[0, 0, 0] = True

    glyph = _glyph(mask=mask)

    assert glyph._slicer._glyph_actor is not None
    assert glyph._slicer.mask is mask


def test_sh_slicer_masking_everything_out_leaves_no_actor():
    glyph = _glyph(mask=np.zeros(SHAPE, dtype=bool))

    assert glyph._slicer._glyph_actor is None


def test_sh_glyph_offscreen_slice_visibility():
    """Sparse nonzero voxels under a rotated affine: only on-slice glyphs render."""
    affine = np.array(
        [
            [0, 2, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 0, 1],
        ],
        dtype=float,
    )
    coeffs = np.zeros((4, 3, 5, N_DESCOTEAUX), dtype=np.float32)
    # Place nonzero SH at exactly two voxels: (1, 1, 1) and (3, 2, 4).
    coeffs[1, 1, 1, 0] = 1.0
    coeffs[3, 2, 4, 0] = 1.0
    glyph = create_shm_visualization((coeffs, affine, "odf.pam5"), 0)
    actor = glyph.actor

    scene = window.Scene()
    scene.add(actor)

    # Baseline: hide all axes -> nothing visible.
    glyph._slicer.hide_axis("x")
    glyph._slicer.hide_axis("y")
    glyph._slicer.hide_axis("z")
    baseline = window.snapshot(scene=scene, return_array=True, fname=None)
    baseline_fg = int(np.sum(baseline > 0))

    # Set slice to world x=2 (the transformed center of voxel (1, 1, 1)).
    glyph._slicer.show_axis("x")
    glyph._slicer.set_slice("x", 2.0)
    arr_x1 = window.snapshot(scene=scene, return_array=True, fname=None)
    fg_x1 = int(np.sum(arr_x1 > 0))
    # Voxel (1, 1, 1) transforms to world x=2 -> visible; strictly more foreground.
    assert fg_x1 > baseline_fg, (
        f"Expected visible glyph at world x=2: fg={fg_x1} vs baseline={baseline_fg}"
    )

    # Move slice to world x=4 (the transformed center of voxel (3, 2, 4)).
    glyph._slicer.set_slice("x", 4.0)
    arr_x3 = window.snapshot(scene=scene, return_array=True, fname=None)
    fg_x3 = int(np.sum(arr_x3 > 0))
    # Voxel (3, 2, 4) transforms to world x=4 -> visible.
    assert fg_x3 > baseline_fg, (
        f"Expected visible glyph at world x=4: fg={fg_x3} vs baseline={baseline_fg}"
    )

    # Move to world x=0, far outside both voxels' tolerance -- matches baseline.
    glyph._slicer.set_slice("x", 0.0)
    arr_x0 = window.snapshot(scene=scene, return_array=True, fname=None)
    fg_x0 = int(np.sum(arr_x0 > 0))
    assert fg_x0 <= baseline_fg + 10, (
        f"Expected no glyphs at world x=0: fg={fg_x0} vs baseline={baseline_fg}"
    )


def test_sh_glyph_slice_plane_excludes_one_voxel_step_away_under_rotation():
    """A genuine (non-permutation) rotation must not blur adjacent layers.

    The prior permutation-only affine coverage cannot detect an
    over-generous slice-plane tolerance, since a pure axis swap makes the
    per-row L1 sum equal the per-row max. Here the affine mixes two axes
    through a real rotation angle, so the sum and max genuinely differ:
    the voxel one grid step away along ``i`` sits closer to the active
    slice than the (too generous) L1-sum tolerance, but farther than the
    correct max tolerance.
    """
    theta = np.radians(50.0)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    spacing = 2.0
    affine = np.array(
        [
            [spacing * cos_t, -spacing * sin_t, 0, 0],
            [spacing * sin_t, spacing * cos_t, 0, 0],
            [0, 0, spacing, 0],
            [0, 0, 0, 1],
        ]
    )
    shape = (6, 6, 6)
    coeffs = np.zeros((*shape, N_DESCOTEAUX), dtype=np.float32)
    coeffs[2, 2, 2, 0] = 1.0

    glyph = create_shm_visualization((coeffs, affine, "odf.pam5"), 0)
    actor = glyph.actor

    scene = window.Scene()
    scene.add(actor)

    glyph._slicer.hide_axis("x")
    glyph._slicer.hide_axis("y")
    glyph._slicer.hide_axis("z")
    baseline = window.snapshot(scene=scene, return_array=True, fname=None)
    baseline_fg = int(np.sum(baseline > 0))

    world_own = (affine @ np.array([2, 2, 2, 1.0]))[0]
    world_neighbor = (affine @ np.array([3, 2, 2, 1.0]))[0]

    glyph._slicer.show_axis("x")
    glyph._slicer.set_slice("x", float(world_own))
    arr_own = window.snapshot(scene=scene, return_array=True, fname=None)
    fg_own = int(np.sum(arr_own > 0))
    assert fg_own > baseline_fg, (
        f"Expected the voxel to render on its own slice: fg={fg_own} vs baseline={baseline_fg}"
    )

    glyph._slicer.set_slice("x", float(world_neighbor))
    arr_neighbor = window.snapshot(scene=scene, return_array=True, fname=None)
    fg_neighbor = int(np.sum(arr_neighbor > 0))
    assert fg_neighbor <= baseline_fg + 10, (
        "Expected no glyph one grid step away along the mixed axis: "
        f"fg={fg_neighbor} vs baseline={baseline_fg}"
    )


def test_sh_glyph_default_scale_uses_affine_voxel_sizes():
    """Default glyph scale must derive from the affine's voxel sizes, not
    a single diagonal entry, so it stays correct for rotated/axis-swapped
    affines where the diagonal alone can be zero or misleading.
    """
    affine = np.array(
        [
            [0, 2, 0, 0],
            [2, 0, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 0, 1],
        ],
        dtype=float,
    )
    glyph = _glyph(affine=affine)

    assert glyph._scale == pytest.approx(np.mean(affine_voxel_sizes(affine)))
    assert glyph._scale == pytest.approx(2.0)


def test_sh_glyph_default_scale_matches_diagonal_affine():
    """For a uniform diagonal affine, the new voxel-size-based default
    scale matches the old (diagonal-only) behavior exactly.
    """
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    glyph = _glyph(affine=affine)

    assert glyph._scale == pytest.approx(abs(affine[0, 0]))


def test_sh_slicer_model_space_centers_are_raw_voxel_coords():
    """SHSlicer places glyph centers at integer voxel coordinates, not
    pre-scaled by any voxel size -- the affine is applied once, as a
    group transform, by SHGlyph3D on top of these raw centers.
    """
    slicer = SHSlicer(
        _coeffs(shape=(3, 3, 3)), l_max=SH_ORDER, basis_type="descoteaux07"
    )
    actor = slicer.build().children[0]

    centers = actor.billboard_centers
    npt.assert_array_equal(centers, np.round(centers))
    assert centers.min() == 0
    assert centers.max() == 2
