"""Tests of SUCOR, the opposite-PE susceptibility distortion correction."""

import threading

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_array_equal,
    assert_equal,
    assert_raises,
)
import pytest
from scipy.ndimage import affine_transform, shift as ndshift

from dipy.align import sucor_webgpu
import dipy.align.sucor as sc
from dipy.align.sucor_kernels import upsample_trilinear
from dipy.testing.decorators import set_random_number_generator

VOX = [2.0, 2.0, 2.0]
PE = 0


@pytest.fixture(autouse=True)
def _sucor_threads():
    """Tests that call the stages directly need the thread setup ``sucor``
    does."""
    with sc._threads(2):
        yield


@set_random_number_generator(0)
def _phantom(*, shape=(40, 46, 34), rng=None):
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = [s // 2 for s in shape]
    r = np.sqrt(
        ((zz - c[0]) / 13.0) ** 2
        + ((yy - c[1]) / 15.0) ** 2
        + ((xx - c[2]) / 10.0) ** 2
    )
    v = np.zeros(shape, np.float64)
    v[r < 1.0] = 100.0
    v[r < 0.6] = 170.0
    # asymmetric internal structure, so that rigid motion is identifiable
    v[c[0] // 2 : c[0], c[1] : c[1] + 7, :] += 55.0
    v[:, :, c[2] : c[2] + 5] += 25.0 * (r[:, :, c[2] : c[2] + 5] < 1.0)
    return v + rng.normal(0, 0.8, shape)


def _smooth_field(shape, *, peak=3.0):
    """A smooth, sinus-like PE displacement concentrated inferiorly."""
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = [s / 2 for s in shape]
    g = np.exp(
        -(
            ((zz - c[0] * 0.6) / 7.0) ** 2
            + ((yy - c[1] * 0.7) / 9.0) ** 2
            + ((xx - c[2]) / 12.0) ** 2
        )
    )
    return peak * g


def _make_pair(*, motion_mm=(0.0, 0.0, 0.0)):
    """An opposite-PE pair that SUCOR's own pullback inverts: the inverse of
    the pullback by +u is the pullback by -u, so the distorted PE+ arm is
    built with the PE- correction and vice versa."""
    gt = _phantom()
    field = _smooth_field(gt.shape)
    plus = sc.apply_field(gt, field, pe_axis=PE, pe_direction="minus")
    minus = sc.apply_field(gt, field, pe_axis=PE, pe_direction="plus")
    if any(motion_mm):
        minus = ndshift(minus, np.array(motion_mm) / np.array(VOX), order=1)
    return plus, minus, field, gt


def _self_nrmse(a, b):
    m = (a > 0.08 * a.max()) | (b > 0.08 * b.max())
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)) / np.mean(np.abs(a[m])))


def _sucor(plus, minus, **kw):
    kw.setdefault("pe_axis", PE)
    return sc.sucor(plus, minus, VOX, **kw)


# ---------------------------------------------------------------------------
# Transport and pullback
# ---------------------------------------------------------------------------


@set_random_number_generator(1)
def test_pullback_conserves_mass_and_is_identity_at_zero(rng=None):
    rho = rng.uniform(0, 5, (50, 30))
    edges = np.arange(31, dtype=np.float64) - 0.5
    assert_allclose(
        sc._pullback_batch(rho, np.tile(edges, (50, 1))), rho, rtol=1e-12, atol=1e-12
    )
    # a smooth, fold-free displacement; the end edges stay put
    u = rng.uniform(-2, 2, (50, 1)) * np.sin(np.pi * np.arange(31) / 30)[None]
    out = sc._pullback_batch(rho, edges[None, :] + u)
    assert_allclose(out.sum(1), rho.sum(1), rtol=1e-12)


@set_random_number_generator(2)
def test_pullback_ties_land_on_the_grid(rng=None):
    """Edges that sit exactly on the grid (zero displacement, everywhere in the
    background) must be found on the side the NumPy pullback uses, so that a
    zero field leaves both images as they are; a closed-form floor(x + 0.5)
    lands on the other side in float32."""
    for dtype, tol in ((np.float32, 1e-4), (np.float64, 1e-12)):
        a = rng.uniform(0, 5, (4, 5, 16)).astype(dtype)
        b = rng.uniform(0, 5, (4, 5, 16)).astype(dtype)
        fs = sc._FluidSSD(a, b_pe=b)
        val, _ = fs.value_grad(np.zeros_like(a))
        direct = ((a.astype(np.float64) - b) ** 2).sum() / fs.den
        assert_allclose(val, direct, rtol=tol)


@set_random_number_generator(3)
def test_cubic_pullback_conserves_mass_and_is_nonnegative(rng=None):
    rho = rng.uniform(0, 5, (50, 30))
    rho[:, 10:13] = 0.0
    edges = np.arange(31, dtype=np.float64) - 0.5
    u = rng.uniform(-2, 2, (50, 1)) * np.sin(np.pi * np.arange(31) / 30)[None]
    out = sc._pullback_batch_cubic(rho, edges[None, :] + u)
    assert_allclose(out.sum(1), rho.sum(1), rtol=1e-12)
    assert out.min() >= 0.0
    assert_allclose(
        sc._pullback_batch_cubic(rho, np.tile(edges, (50, 1))), rho, atol=1e-12
    )


def _numeric_grad(f, x, *, eps=1e-6):
    """Central differences of the scalar ``f`` in every entry of ``x``."""
    g = np.empty(x.shape)
    for i in np.ndindex(x.shape):
        up, down = x.copy(), x.copy()
        up[i] += eps
        down[i] -= eps
        g[i] = (f(up) - f(down)) / (2 * eps)
    return g


@set_random_number_generator(4)
def test_ssd_gradient_matches_finite_differences(rng=None):
    for shape in ((3, 4, 9), (2, 3, 2)):
        a = rng.uniform(0, 5, shape)
        b = rng.uniform(0, 5, shape)
        u = rng.uniform(-0.4, 0.4, shape)
        u[0, 0] *= 20  # edges of this line leave the field of view
        fs = sc._FluidSSD(a, b_pe=b)
        _, grad = fs.value_grad(u)
        ref = _numeric_grad(lambda v, fs=fs: fs.value_grad(v)[0], u)
        assert_allclose(grad, ref, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("pe", [0, 1, 2])
@set_random_number_generator(6)
def test_joint_motion_gradient_matches_finite_differences(pe, rng=None):
    """The gradient of the SSD in the field and in the rigid motion of the
    PE- image, and its independence of the thread count."""
    shape = (7, 6, 5)
    a = rng.uniform(0, 5, shape)
    vol = rng.uniform(0, 5, shape)
    spacing = np.array([2.0, 1.5, 1.0])
    origin = np.array([0.4, 0.0, -0.3])
    center = [8.0, 5.0, 3.0]
    u = np.ascontiguousarray(np.moveaxis(rng.uniform(-0.4, 0.4, shape), pe, -1))
    rot_v = np.array([0.02, -0.03, 0.01])
    trans = np.array([0.3, -0.2])
    fs = sc._FluidSSD(np.moveaxis(a, pe, -1))

    def value(uu, rv, tr):
        A = sc._pe_pair_rigid_transform(rv, tr, center, pe)
        return fs.value_grad_motion(
            uu, pe, vol, A[:3, :3], A[:3, 3], spacing, spacing, origin
        )

    val, gu, g_rot, g_shift = value(u, rot_v, trans)
    g_rv, g_tr = sc._pe_pair_rigid_grads(rot_v, center, pe, g_rot, g_shift)
    assert_allclose(
        gu, _numeric_grad(lambda v: value(v, rot_v, trans)[0], u), rtol=1e-5, atol=1e-9
    )
    assert_allclose(
        g_rv, _numeric_grad(lambda v: value(u, v, trans)[0], rot_v), rtol=1e-5
    )
    assert_allclose(
        g_tr, _numeric_grad(lambda v: value(u, rot_v, v)[0], trans), rtol=1e-5
    )
    for nt in (1, 5):
        with sc._threads(nt):
            other = value(u, rot_v, trans)
        assert_equal(other[0], val)
        for x, y in zip(other[1:], (gu, g_rot, g_shift)):
            assert_array_equal(x, y)


def test_rotation_derivative():
    for w in (np.array([0.3, -0.2, 0.5]), np.array([2e-5, -1e-5, 3e-5]), np.zeros(3)):
        R, dR = sc._rotation(w)
        assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        for k in range(3):
            e = np.zeros(3)
            e[k] = 1e-6
            ref = (sc._rotation(w + e)[0] - sc._rotation(w - e)[0]) / 2e-6
            assert_allclose(dR[k], ref, atol=1e-8)


@set_random_number_generator(0)
def test_upsampling_undoes_the_block_average_of_a_linear_ramp(rng=None):
    # even and odd lengths, which the block average pads
    for shape, ss in (((12, 8, 16), 2), ((13, 9, 15), 2), ((16, 12, 20), 4)):
        z, y, x = np.indices(shape, dtype=np.float32)
        f = 2 * z - y + 0.5 * x
        out = sc._upsample(sc._block_mean(f, ss), shape, ss)
        # a ramp comes back between the centers of the first and last blocks
        inside = tuple(slice(ss, (n // ss - 1) * ss) for n in shape)
        assert_allclose(out[inside], f[inside], atol=1e-4)
    f = rng.random((5, 4, 6)).astype(np.float32)
    same = np.empty_like(f)
    upsample_trilinear(f, same, 0, 1)
    assert_array_equal(same, f)


def test_rigid_size_does_not_depend_on_the_origin():
    center = np.array([120.0, 90.0, 80.0])
    A = sc._pe_pair_rigid_transform(np.array([0.0, 0.0, 0.002]), np.zeros(2), center, 0)
    mm, deg = sc._rigid_size(A, center)
    assert mm < 1e-9
    assert_allclose(deg, np.degrees(0.002), rtol=1e-6)
    A = sc._pe_pair_rigid_transform(np.zeros(3), np.array([3.0, -4.0]), center, 0)
    assert_allclose(sc._rigid_size(A, center), (5.0, 0.0), atol=1e-6)


@set_random_number_generator(5)
def test_fold_projection_bounds_the_pe_gradient(rng=None):
    u = np.cumsum(rng.normal(0, 0.8, (5, 6, 40)), axis=-1).astype(np.float32)
    u[0] = 0.01 * rng.normal(size=(6, 40))  # lines within the bound
    bound = 1.0 - sc._FOLD_EPS
    assert np.abs(np.diff(u[1:], axis=-1)).max() > 1.0
    p, n_lines = sc._project_pe_bound(u, -1)
    assert n_lines == 24
    assert np.abs(np.diff(p.astype(np.float64), axis=-1)).max() < 1.0
    assert_array_equal(p[0], u[0])
    assert_allclose(p.mean(-1), u.mean(-1), atol=1e-5)
    jac = sc.field_jacobian(p, pe_axis=2)
    assert jac.min() > 0.0 and jac.max() < 2.0
    # the projection is the closest field within the bound: projecting again
    # changes nothing
    p2, n2 = sc._project_pe_bound(p, -1)
    assert n2 == 0 and p2 is p
    # the bound holds even when the alternation is cut short
    cut, _ = sc._project_pe_bound(u, -1, max_iter=1)
    assert np.abs(np.diff(cut.astype(np.float64), axis=-1)).max() <= bound + 1e-5
    assert_allclose(cut.mean(-1), u.mean(-1), atol=1e-5)


def test_column_ot_empty_tails():
    """Empty tails should respect both line reordering and PE reversal."""
    a = np.array([[1, 0, 0, 0, 0], [4, 4, 4, 4, 4], [1, 1, 0, 0, 0]], dtype=float)
    b = a.copy()
    b[-1] = [0, 1, 6, 0, 0]
    field, _, _ = sc._column_ot(a, b)
    reversed_field, _, _ = sc._column_ot(a[::-1], b[::-1])
    assert_array_equal(field, reversed_field[::-1])
    flipped, _, _ = sc._column_ot(a[:, ::-1], b[:, ::-1])
    assert_allclose(field, -flipped[:, ::-1], rtol=0, atol=1e-15)


def test_column_ot_recovers_a_uniform_shift():
    """Columns holding a profile and its copy shifted by 2 voxels: the
    half-displacement is 1 voxel wherever the profile has mass. The weakest
    column falls below the mass floor and gets no displacement."""
    n = 60
    x = np.arange(n, dtype=np.float64)
    prof = np.exp(-(((x - 30) / 6.0) ** 2))
    scale = np.arange(1.0, 11.0)[:, None]
    a = scale * np.interp(x - 1.0, x, prof)
    b = scale * np.interp(x + 1.0, x, prof)
    f, conf, valid = sc._column_ot(a, b)
    assert not valid[0] and valid[1:].all()
    assert_array_equal(f[0], 0.0)
    assert_allclose(conf[1:], 1.0, atol=1e-6)
    core = prof > 0.2
    assert_allclose(f[1:, core], 1.0, atol=0.05)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def test_sucor_recovers_the_field_and_the_image():
    plus, minus, field, gt = _make_pair()
    c_plus, c_minus, f, info = _sucor(plus, minus, return_info=True)
    jac = sc.field_jacobian(f, pe_axis=PE)
    assert_equal(c_plus.shape, plus.shape)
    assert_equal(c_plus.dtype, plus.dtype)
    m = field > 0.2 * field.max()
    assert np.corrcoef(f[m], field[m])[0, 1] > 0.9
    assert _self_nrmse(c_plus, c_minus) < 0.5 * _self_nrmse(plus, minus)
    assert _self_nrmse(c_plus, gt) < 0.5 * _self_nrmse(plus, gt)
    assert "arm_alignment" in info and "arm_gain" in info
    assert len(info["stage4"]["iters"]) == len(sc._FLUID_SCHEDULE)
    assert jac.min() > 0.0 and jac.max() < 2.0


def test_sucor_recovers_field_with_unequal_reference_gains():
    plus, minus, field, gt = _make_pair(motion_mm=(0.0, 2.0, 0.0))
    _, corrected_minus, estimated = _sucor(plus, minus / 3)
    head = gt > 0.08 * gt.max()
    assert np.sqrt(np.mean((estimated[head] - field[head]) ** 2)) < 0.2
    assert_allclose(corrected_minus.sum(), minus.sum() / 3, rtol=1e-5)


def test_sucor_handles_any_pe_axis():
    """The same pair with its PE axis moved gives the same field, moved."""
    plus, minus, _, _ = _make_pair()
    kw = {"refine": False, "align_arms": False, "harmonize_gain": False}
    _, _, f0 = _sucor(plus, minus, **kw)
    _, _, f2 = sc.sucor(
        np.moveaxis(plus, 0, 2), np.moveaxis(minus, 0, 2), VOX, pe_axis=2, **kw
    )
    assert_allclose(np.moveaxis(f2, 2, 0), f0, atol=1e-10)


def test_4d_series_uses_the_b0_field():
    plus, minus, _, _ = _make_pair()
    kw = {"refine": False, "align_arms": False, "harmonize_gain": False}
    c3 = _sucor(plus, minus, **kw)
    c4 = _sucor(
        np.stack([plus, 0.5 * plus], -1), np.stack([minus, 0.5 * minus], -1), **kw
    )
    assert_array_equal(c4[2], c3[2])
    assert_allclose(c4[0][..., 0], c3[0])
    assert_allclose(c4[1][..., 1], 0.5 * c3[1], rtol=1e-12, atol=1e-10)


def test_rescaled_field_corrects_other_data():
    """The fMRI use: the pair's field, rescaled for another readout time,
    corrects data of one PE polarity."""
    plus, minus, _, _ = _make_pair()
    _, _, f = _sucor(plus, minus, refine=False, align_arms=False)
    half = sc.rescale_field(f, 0.5, pe_axis=PE)
    assert_allclose(half, 0.5 * f)
    target = np.stack([plus, 2.0 * plus], -1).astype(np.float32)
    out = sc.apply_field(target, half, pe_axis=PE, pe_direction="plus")
    assert_equal(out.shape, target.shape)
    assert_equal(out.dtype, np.float32)
    assert_allclose(out[..., 1], 2.0 * out[..., 0], rtol=1e-5, atol=1e-3)
    # a larger readout time steepens the field; it is kept invertible
    scale = 2.0 / np.abs(np.diff(f, axis=PE)).max()
    jac = sc.field_jacobian(sc.rescale_field(f, scale, pe_axis=PE), pe_axis=PE)
    assert jac.min() > 0.0 and jac.max() < 2.0


def test_reference_volume_of_each_series():
    plus, minus, _, _ = _make_pair()
    kw = {"refine": False, "align_arms": False}
    _, _, expected = _sucor(plus, minus, **kw)
    # the field comes from volume 1 of one series and volume 0 of the other
    series = np.stack([0.5 * plus, plus], -1)
    out_plus, out_minus, field = _sucor(series, minus[..., None], b0_ref=(1, 0), **kw)
    assert_array_equal(field, expected)
    assert_equal(out_plus.shape, series.shape)
    assert_equal(out_minus.shape, minus.shape + (1,))
    assert_raises(ValueError, _sucor, series, minus[..., None], b0_ref=1, **kw)


def test_results_do_not_depend_on_the_thread_count():
    """Every stage, with motion between the arms so that Stage 0 acts."""
    plus, minus, _, _ = _make_pair(motion_mm=(0.0, -3.0, 4.0))
    r1 = _sucor(plus, minus, num_threads=1)
    r3 = _sucor(plus, minus, num_threads=3)
    for x, y in zip(r1, r3):
        assert_array_equal(x, y)
    assert sc._num_threads() == 2  # the fixture's, restored


@set_random_number_generator(1)
def test_regularization_does_not_depend_on_the_thread_count(rng=None):
    """Stage 3 on a grid where SciPy's threaded FFT changes its last digits
    with the number of workers."""
    shape = (40, 36, 48)
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    field0 = 3.0 * np.exp(-(x**2 + y**2) / 0.3) * np.cos(2 * z)
    field0 += rng.normal(0, 0.4, shape)
    valid = np.ones(shape, dtype=bool)
    valid[:6, :5] = False
    out = []
    for nt in (1, 4):
        with sc._threads(nt):
            out.append(sc._charbonnier_regularize(field0, valid))
    assert_array_equal(out[0], out[1])


def test_no_thread_outlives_a_call():
    def sucor_threads():
        return [t for t in threading.enumerate() if t.name.startswith("sucor")]

    a, b, _, _ = _make_pair()
    before = len(sucor_threads())  # the fixture's pool, if it was used
    sc.sucor(a, b, VOX, pe_axis=PE, align_arms=False, num_threads=3)
    assert len(sucor_threads()) == before
    # another thread does not see this thread's count
    seen = []
    worker = threading.Thread(target=lambda: seen.append(sc._num_threads()))
    worker.start()
    worker.join()
    assert seen == [1]


def test_device():
    plus, minus, _, _ = _make_pair()
    assert_raises(ValueError, sc.sucor, plus, minus, VOX, device="cuda")
    if sucor_webgpu.unavailable_reason() is not None:
        assert_raises(RuntimeError, sc.sucor, plus, minus, VOX, device="webgpu")
        assert_equal(sc._resolve_device("auto"), "cpu")


@pytest.mark.skipif(
    sucor_webgpu.unavailable_reason() is not None, reason="No WebGPU device"
)
def test_webgpu_level_agrees_with_the_cpu():
    """A level of the refinement on the GPU: the CPU's field to rounding,
    which the iteration amplifies."""
    plus, minus, field, _ = _make_pair()
    scale = 100.0 / plus.mean()
    a, b = (plus * scale).astype(np.float32), (minus * scale).astype(np.float32)
    start = np.zeros(a.shape, dtype=np.float32)
    for pe in (0, 2):
        args = (
            np.moveaxis(start, 0, pe),
            np.moveaxis(a, 0, pe),
            np.moveaxis(b, 0, pe),
            pe,
            10,
            1.5,
            1.0,
            0.2,
        )
        kw = {"momentum": 0.95, "patience": 15}
        f_cpu, d_cpu = sc._run_level(*args, device="cpu", **kw)
        f_gpu, d_gpu = sc._run_level(*args, device="webgpu", **kw)
        assert_equal(d_gpu["nit"], d_cpu["nit"])
        assert_allclose(d_gpu["ssd"], d_cpu["ssd"], rtol=1e-4)
        assert np.abs(f_cpu).max() > 1.0
        assert_allclose(f_gpu, f_cpu, atol=1e-3)


def test_apply_field_without_the_jacobian_factor():
    """Gradient-echo use: each output voxel is the mean of the signal it is
    drawn from, so a uniform image stays uniform under any field."""
    shape = (24, 20, 16)
    z = np.linspace(-1, 1, shape[PE]).reshape([-1 if k == PE else 1 for k in range(3)])
    field = np.broadcast_to(1.5 * np.exp(-(z**2) / 0.1), shape).copy()
    flat = np.full(shape, 100.0)
    inside = (slice(None),) * PE + (slice(4, -4),)

    summed = sc.apply_field(flat, field, pe_axis=PE)
    assert np.abs(summed[inside] - 100.0).max() > 5.0
    # the sum along each PE line is conserved with the factor (the field is
    # not exactly zero at the two ends of the line)
    assert_allclose(summed.sum(PE), flat.sum(PE), rtol=1e-4)

    mean = sc.apply_field(flat, field, pe_axis=PE, jacobian_modulation=False)
    assert_allclose(mean[inside], 100.0, rtol=1e-10)
    # the two differ by the Jacobian of the correction
    jac = sc.field_jacobian(field, pe_axis=PE)
    assert_allclose(summed[inside], (mean * jac)[inside], rtol=1e-10)

    # read-only inputs (memmaps) reach the kernels uncopied when PE is last
    ro = [np.moveaxis(a, PE, -1).copy() for a in (flat, field)]
    for a in ro:
        a.flags.writeable = False
    assert_allclose(
        sc.apply_field(*ro, pe_axis=2), np.moveaxis(summed, PE, -1), rtol=1e-10
    )


def test_input_validation():
    plus, minus, _, _ = _make_pair()
    assert_raises(ValueError, sc.sucor, plus, minus[:-1], VOX)
    assert_raises(ValueError, sc.sucor, plus[0], minus[0], VOX)
    assert_raises(ValueError, sc.apply_field, plus, plus[:-1], pe_direction="plus")
    assert_raises(ValueError, sc.apply_field, plus, plus, pe_direction="up")
    assert_raises(ValueError, sc.sucor, plus, minus, VOX, interpolation="nearest")
    assert_raises(ValueError, sc.apply_field, plus, plus, interpolation="nearest")
    # a pair without signal, or with values that are not finite
    assert_raises(ValueError, sc.sucor, plus, np.zeros_like(minus), VOX)
    bad = plus.astype(np.float64)
    bad[3, 3, 3] = np.nan
    assert_raises(ValueError, sc.sucor, bad, minus, VOX)


# ---------------------------------------------------------------------------
# Stage 0: inter-arm motion
# ---------------------------------------------------------------------------


def test_alignment_is_a_noop_without_motion():
    plus, minus, _, _ = _make_pair()
    _, diag = sc._estimate_arm_alignment(plus, minus, VOX, pe_axis=PE)
    assert diag["total_trans_mm"] < 1.0, diag


def test_alignment_recovers_cross_pe_translation():
    motion = (0.0, -3.0, 4.0)  # mm, nothing along PE (axis 0)
    plus, minus, _, _ = _make_pair(motion_mm=motion)
    A, diag = sc._estimate_arm_alignment(plus, minus, VOX, pe_axis=PE)
    assert A is not None
    assert abs(diag["total_trans_mm"] - np.linalg.norm(motion)) < 1.0, diag


def test_pe_parallel_translation_is_a_gauge_freedom():
    """A shift along PE equals a constant added to the field; Stage 0 must not
    chase it, and the correction stays self-consistent."""
    plus, minus, _, _ = _make_pair(motion_mm=(5.0, 0.0, 0.0))
    _, diag = sc._estimate_arm_alignment(plus, minus, VOX, pe_axis=PE)
    assert diag["total_trans_mm"] < 1.0, diag
    c = _sucor(plus, minus, refine=False, harmonize_gain=False)
    assert _self_nrmse(c[0], c[1]) < 0.25


def test_alignment_improves_the_correction_under_motion():
    plus, minus, _, _ = _make_pair(motion_mm=(4.0, -3.0, 0.0))
    off = _sucor(plus, minus, refine=False, align_arms=False)
    on = _sucor(plus, minus, refine=False, return_info=True)
    e_off = _self_nrmse(off[0], off[1])
    moved = sc.minus_to_plus(on[1], on[3]["minus_affine"], VOX)
    e_on = _self_nrmse(on[0], moved)
    assert e_on < 0.7 * e_off, (e_off, e_on)


def test_minus_arm_is_corrected_in_its_own_frame():
    motion = (0.0, -3.0, 4.0)
    plus, minus, field, gt = _make_pair(motion_mm=motion)
    c1, c2, f, info = _sucor(plus, minus, return_info=True)
    assert info.get("minus_affine") is not None
    shift_vox = np.array(motion) / np.array(VOX)
    gt_minus = ndshift(gt, shift_vox, order=1)
    e_minus, e_plus = _self_nrmse(c2, gt_minus), _self_nrmse(c1, gt)
    assert e_minus < 1.25 * e_plus, (e_minus, e_plus)
    assert e_minus < 0.5 * _self_nrmse(c2, gt), "PE- image was moved onto PE+"
    m = ndshift(field, shift_vox, order=1) > 0.2 * field.max()
    f_shift = ndshift(f, shift_vox, order=1)
    assert np.corrcoef(info["field_minus"][m], f_shift[m])[0, 1] > 0.99
    assert _self_nrmse(c1, sc.minus_to_plus(c2, info["minus_affine"], VOX)) < 0.25


def test_still_pair_uses_one_field():
    """Stage 0 finds a few tenths of a millimeter and of a degree on a still
    pair. Below its tolerances that is not removed, and then both arms are
    corrected with the same field."""
    plus, minus, _, _ = _make_pair()
    A, diag = sc._estimate_arm_alignment(
        plus, minus, VOX, pe_axis=PE, tol_mm=1.0, tol_deg=1.0
    )
    assert A is None and diag["affine"] is None
    info = _sucor(
        plus,
        minus,
        refine=False,
        align_arms=False,
        harmonize_gain=False,
        return_info=True,
    )[3]
    assert "field_minus" not in info and "minus_affine" not in info
    assert sc.minus_to_plus(minus, info.get("minus_affine"), VOX) is minus


def test_alignment_recovers_a_rotation():
    plus, minus, _, _ = _make_pair()
    th = np.deg2rad(3.0)
    c = (np.array(minus.shape) - 1) / 2.0
    rot = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(th), -np.sin(th)], [0.0, np.sin(th), np.cos(th)]]
    )
    minus = np.clip(affine_transform(minus, rot, offset=c - rot @ c, order=3), 0, None)
    A, diag = sc._estimate_arm_alignment(plus, minus, VOX, pe_axis=PE)
    assert A is not None
    assert abs(diag["total_rot_deg"] - 3.0) < 0.7, diag


def test_cubic_resampler_runs_the_pipeline():
    plus, minus, field, _ = _make_pair()
    kw = {"refine": False, "align_arms": False, "harmonize_gain": False}
    lin = _sucor(plus, minus, **kw)
    cub = _sucor(plus, minus, interpolation="cubic", **kw)
    assert_array_equal(lin[2], cub[2])
    assert not np.array_equal(lin[0], cub[0])
    assert cub[0].min() >= 0.0 and cub[1].min() >= 0.0


# ---------------------------------------------------------------------------
# Stage 1: inter-arm gain
# ---------------------------------------------------------------------------


@set_random_number_generator(0)
def test_gain_ratio_recovers_a_smooth_log_gain(rng=None):
    """The Stage 1 estimator's core: the masked, normalized-convolution
    smoothing of log(ca / cb) returns a smooth gain inside the head."""
    n = 64
    z, y, x = np.meshgrid(*[np.arange(n) - n / 2 + 0.5] * 3, indexing="ij")
    head = (x**2 + y**2 + z**2) < (0.4 * n) ** 2
    cb = np.where(head, 100.0 + rng.normal(0, 1, head.shape), 0.0)
    true = 0.2 * z / n
    g = sc._smooth_log_ratio(cb * np.exp(true), cb, [2.0] * 3, fwhm_mm=12.0)
    core = (x**2 + y**2 + z**2) < (0.25 * n) ** 2
    assert np.sqrt(np.mean((g - true)[core] ** 2)) < 0.01


def test_gain_stage_runs_by_default_and_can_be_switched_off():
    plus, minus, _, _ = _make_pair()
    x = (np.arange(plus.shape[0]) - plus.shape[0] / 2.0) / plus.shape[0]
    minus = minus * np.exp(0.4 * x)[:, None, None]
    kw = {"refine": False, "align_arms": False, "return_info": True}
    _, _, f_on, on = _sucor(plus, minus, **kw)
    _, _, f_off, off = _sucor(plus, minus, harmonize_gain=False, **kw)
    assert "arm_gain" in on and "arm_gain" not in off
    assert not np.array_equal(f_on, f_off)


# ---------------------------------------------------------------------------
# Observability and uncertainty
# ---------------------------------------------------------------------------


def test_field_compression_one_sided_no_dilution():
    f = np.zeros((10, 6, 6), dtype=np.float64)
    f[5:, :, :] = 0.95
    comp = sc.field_compression(f, pe_axis=0)
    assert comp.shape == f.shape and comp.dtype == np.float32
    assert np.isclose(comp[4, 3, 3], 0.95, atol=1e-5)
    assert np.isclose(comp[5, 3, 3], 0.95, atol=1e-5)
    assert comp[0, 3, 3] == 0.0
    comp1 = sc.field_compression(np.moveaxis(f, 0, 1), pe_axis=1)
    assert np.allclose(comp1, np.moveaxis(comp, 0, 1))


@set_random_number_generator(3)
def test_estimate_uncertainty_observability_and_sampling(rng=None):
    plus, minus, _, _ = _make_pair()
    plus_n = np.clip(plus + rng.normal(0.0, 2.0, plus.shape), 0.0, None)
    minus_n = np.clip(minus + rng.normal(0.0, 2.0, minus.shape), 0.0, None)
    kw = {
        "pe_axis": 0,
        "refine": False,
        "align_arms": False,
        "harmonize_gain": False,
    }
    obs = sc.estimate_uncertainty(plus_n, minus_n, [2.0, 2.0, 2.0], **kw)
    assert obs["compression"].shape == plus.shape
    assert obs["pileup_mask"].dtype == bool
    assert obs["misfit"].shape == plus.shape
    assert obs["field_sd"] is None

    r1 = sc.estimate_uncertainty(
        plus_n, minus_n, [2.0, 2.0, 2.0], n_samples=2, seed=11, **kw
    )
    r2 = sc.estimate_uncertainty(
        plus_n, minus_n, [2.0, 2.0, 2.0], n_samples=2, seed=11, **kw
    )
    assert r1["field_sd"].shape == plus.shape
    assert r1["field_sd"].dtype == np.float32
    assert r1["noise_sigma"] > 0.0
    assert float(r1["field_sd"].max()) > 0.0
    assert_array_equal(r1["field_sd"], r2["field_sd"])

    pytest.raises(
        ValueError, sc.estimate_uncertainty, plus, minus, [2, 2, 2], n_samples=1
    )
    pytest.raises(
        ValueError,
        sc.estimate_uncertainty,
        plus,
        minus,
        [2, 2, 2],
        pileup_threshold=0.0,
    )

    # Pre-computed field with explicit noise_sigma and without corr_plus/corr_minus
    _, _, f_est, info_est = sc.sucor(
        plus_n, minus_n, [2.0, 2.0, 2.0], return_info=True, **kw
    )
    obs_pre = sc.estimate_uncertainty(
        plus_n,
        minus_n,
        [2.0, 2.0, 2.0],
        field=f_est,
        info=info_est,
        n_samples=2,
        noise_sigma=1.0,
        seed=5,
        **kw,
    )
    assert obs_pre["noise_sigma"] == 1.0
    assert obs_pre["field_sd"].shape == plus.shape

    # Misfit measures the reference pair at its own readout time, even when
    # field_scale != 1 (both when estimating fresh and when passing scaled
    # outputs from sucor), while compression maps the rescaled field.
    for scale in (0.6, 1.5):
        obs_scaled = sc.estimate_uncertainty(
            plus_n, minus_n, [2.0, 2.0, 2.0], field_scale=scale, **kw
        )
        assert_array_equal(obs_scaled["misfit"], obs["misfit"])
        cp_s, cm_s, f_s, info_s = sc.sucor(
            plus_n, minus_n, [2.0, 2.0, 2.0], field_scale=scale, return_info=True, **kw
        )
        assert_array_equal(
            obs_scaled["compression"], sc.field_compression(f_s, pe_axis=0)
        )
        obs_from_scaled = sc.estimate_uncertainty(
            plus_n,
            minus_n,
            [2.0, 2.0, 2.0],
            field=f_s,
            corr_plus=cp_s,
            corr_minus=cm_s,
            info=info_s,
            field_scale=scale,
            **kw,
        )
        assert_array_equal(obs_from_scaled["misfit"], obs["misfit"])
        assert_array_equal(obs_from_scaled["compression"], obs_scaled["compression"])

    # Edge cases: length-1 PE axis compression and tiny volume noise estimate
    assert_array_equal(sc.field_compression(np.ones((1, 4, 4)), pe_axis=0), 0.0)
    assert (
        sc._noise_sigma_second_diff(np.ones((4, 4, 2)), np.ones((4, 4, 2), bool)) == 0.0
    )
    assert (
        sc._noise_sigma_second_diff(np.ones((4, 4, 4)), np.zeros((4, 4, 4), bool))
        == 0.0
    )


def test_device_resolution_and_webgpu_error_paths():
    assert_raises(ValueError, sc._resolve_device, "tpu")
    assert_equal(sc._resolve_device("cpu"), "cpu")
    assert sc._resolve_device("auto") in ("cpu", "webgpu")
    if sucor_webgpu.unavailable_reason() is not None:
        assert_raises(RuntimeError, sc._resolve_device, "webgpu")

    assert_raises(
        ValueError,
        sucor_webgpu.run_level,
        np.zeros((2, 5), np.float32),
        np.zeros((2, 5), np.float32),
        np.zeros((1, 2, 4), np.float32),
        sigmas=(1.0, 1.0, 1.0),
        order=(0, 1, 2),
        denoise_axes=(0, 1),
        delta=0.1,
        max_step=0.1,
        max_steps=1,
        momentum=0.9,
        patience=1,
        tol=1e-3,
        denoise_every=1,
        denoise_iters=3,
    )


def test_invalid_pe_axis_raises():
    vol = np.ones((4, 4, 4), dtype=np.float64)
    field = np.zeros((4, 4, 4), dtype=np.float64)
    for exc, bad_values in ((ValueError, (-1, -3, 3, 5)), (TypeError, (True, 1.5))):
        for bad in bad_values:
            assert_raises(exc, sc.sucor, vol, vol, VOX, pe_axis=bad)
            assert_raises(exc, sc.sucor_bold, vol, vol, vol, VOX, pe_axis=bad)
            assert_raises(exc, sc.apply_field, vol, field, pe_axis=bad)
            assert_raises(exc, sc.rescale_field, field, 1.0, pe_axis=bad)
            assert_raises(exc, sc.field_jacobian, field, pe_axis=bad)
            assert_raises(exc, sc.field_compression, field, pe_axis=bad)
            assert_raises(exc, sc.estimate_uncertainty, vol, vol, VOX, pe_axis=bad)


def test_sucor_bold():
    plus, minus, _, _ = _make_pair()
    bold_4d = np.stack([plus, 0.9 * plus], axis=-1).astype(np.float32)
    kw = {"pe_axis": PE, "refine": False, "align_arms": False, "harmonize_gain": False}

    # Gradient-echo default omits Jacobian modulation; matches manual pipeline
    corr_ge, field_ge = sc.sucor_bold(bold_4d, plus, minus, VOX, field_scale=0.6, **kw)
    _, _, field_ref = sc.sucor(plus, minus, VOX, field_scale=0.6, **kw)
    assert_array_equal(field_ge, field_ref)
    assert corr_ge.shape == bold_4d.shape
    assert corr_ge.dtype == bold_4d.dtype
    expected_ge = sc.apply_field(
        bold_4d, field_ref, pe_axis=PE, pe_direction="plus", jacobian_modulation=False
    )
    assert_allclose(corr_ge, expected_ge, rtol=1e-6, atol=1e-5)

    # Spin-echo BOLD (jacobian_modulation=True) matches sucor() on PE+
    corr_se, _ = sc.sucor_bold(
        bold_4d,
        bold_4d[..., 0],
        minus,
        VOX,
        field_scale=0.6,
        jacobian_modulation=True,
        **kw,
    )
    expected_se, _, _ = sc.sucor(bold_4d, minus, VOX, field_scale=0.6, **kw)
    assert_array_equal(corr_se, expected_se)

    # PE- BOLD with inter-arm motion uses the PE- frame field automatically
    moved_minus = ndshift(minus, (0.0, -1.5, 2.0), order=1)
    corr_m, field_m, info_m = sc.sucor_bold(
        moved_minus,
        plus,
        moved_minus,
        VOX,
        pe_axis=PE,
        bold_pe_direction="minus",
        jacobian_modulation=True,
        refine=False,
        harmonize_gain=False,
        return_info=True,
    )
    _, expected_m, field_p, info_p = sc.sucor(
        plus,
        moved_minus,
        VOX,
        pe_axis=PE,
        refine=False,
        harmonize_gain=False,
        return_info=True,
    )
    assert_array_equal(corr_m, expected_m)
    assert_array_equal(field_m, info_p["field_minus"])
    assert_array_equal(info_m["field_plus"], field_p)

    # Validation errors
    assert_raises(
        ValueError, sc.sucor_bold, plus, plus, minus, VOX, bold_pe_direction="invalid"
    )
    assert_raises(ValueError, sc.sucor_bold, plus[..., 0], plus, minus, VOX)
    assert_raises(ValueError, sc.sucor_bold, plus[:10, :10, :10], plus, minus, VOX)
