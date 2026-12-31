"""Tests of the eddy-current and motion correction that goes with SUCOR."""

import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_equal, assert_raises
from scipy.ndimage import affine_transform, gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation

from dipy.align import sucor_eddy
import dipy.align.sucor as sc
from dipy.align.sucor_kernels import (
    gradient_normal_equations,
    joint_resample,
    pullback_field,
    rigid_eddy_normal_equations,
)


def _blob(shape, *, seed=0):
    rng = np.random.default_rng(seed)
    return gaussian_filter(rng.standard_normal(shape), 3.0) + 5.0


def test_bvecs_layout():
    g = np.arange(12.0).reshape(3, 4)
    assert_equal(sucor_eddy._bvecs_3xn(g, 4), g)
    assert_equal(sucor_eddy._bvecs_3xn(g.T, 4), g)
    square = np.arange(9.0).reshape(3, 3)
    assert_equal(sucor_eddy._bvecs_3xn(square, 3), square)  # read as (3, N)
    assert_raises(ValueError, sucor_eddy._bvecs_3xn, g, 5)


def test_leave_one_out_prediction_leaves_the_volume_out():
    """The prediction of a volume is that of a Gaussian process fitted to the
    other volumes, about their mean: the volume itself is nowhere in it."""
    rng = np.random.default_rng(0)
    n_vol, n_vox = 9, 40
    bvals = np.array([0.0, 0.0] + [1000.0] * (n_vol - 2))
    bvecs = rng.standard_normal((3, n_vol))
    bvecs /= np.linalg.norm(bvecs, axis=0)
    bvecs[:, :2] = 0.0
    S = rng.random((n_vol, n_vox)) * 3.0 + np.where(bvals > 0, 4.0, 9.0)[:, None]
    loo, hyper = sucor_eddy._gp_leave_one_out(S.copy(), bvals, bvecs)
    theta, is_dir = sucor_eddy._angular_gram(bvecs)
    K = sucor_eddy._qspace_kernel(
        theta, bvals, is_dir, hyper["l_ang"], hyper["l_b"], hyper["mix"]
    ) + hyper["noise"] * np.eye(n_vol)
    for v in range(n_vol):
        others = np.arange(n_vol) != v
        mean = S[others].mean(axis=0)
        expected = mean + K[v, others] @ np.linalg.solve(
            K[np.ix_(others, others)], S[others] - mean
        )
        assert_allclose(loo[v], expected, rtol=1e-9, atol=1e-9)
    # Positive semi-definite across dense spherical directions, b0s, and length scales
    rng_psd = np.random.default_rng(7)
    n_dir = 60
    bvals_psd = np.array([0.0, 0.0, 0.0] + [1000.0] * 30 + [2000.0] * 30)
    bvecs_psd = rng_psd.standard_normal((3, n_dir + 3))
    bvecs_psd /= np.linalg.norm(bvecs_psd, axis=0)
    bvecs_psd[:, :3] = 0.0
    theta_psd, is_dir_psd = sucor_eddy._angular_gram(bvecs_psd)
    for l_ang in (0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 5.0):
        for mix in (0.0, 0.5, 1.0):
            K = sucor_eddy._qspace_kernel(
                theta_psd, bvals_psd, is_dir_psd, l_ang, 1000.0, mix
            )
            assert np.linalg.eigvalsh(K).min() > -1e-12


def test_downsampled_affine_is_the_grid_of_the_downsampled_volume():
    """A linear ramp in world coordinates reads the same on the coarse grid."""
    shape = (15, 22, 9)  # odd lengths: the coarse voxels are not 2 fine ones apart
    affine = np.diag([1.5, 2.0, 2.5, 1.0])
    affine[:3, 3] = [3.0, -4.0, 7.0]
    idx = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), axis=-1)
    world = idx @ affine[:3, :3].T + affine[:3, 3]
    ramp = world @ np.array([0.3, -0.2, 0.5])
    coarse = sucor_eddy._downsample(ramp)
    assert_equal(coarse.shape, sucor_eddy._downsampled_shape(shape))
    aff_d = sucor_eddy._downsampled_affine(affine, shape)
    idx_d = np.stack(np.meshgrid(*map(np.arange, coarse.shape), indexing="ij"), axis=-1)
    world_d = idx_d @ aff_d[:3, :3].T + aff_d[:3, 3]
    assert_allclose(coarse, world_d @ np.array([0.3, -0.2, 0.5]), atol=1e-9)


def test_single_thread_environment_is_restored():
    import os

    name = sucor_eddy._THREAD_VARIABLES[0]
    before = os.environ.get(name)
    with sucor_eddy._single_thread_environment():
        assert all(os.environ[v] == "1" for v in sucor_eddy._THREAD_VARIABLES)
    assert os.environ.get(name) == before


def test_kernels_check_their_arguments():
    vol = np.zeros((4, 5, 6))
    out = np.empty_like(vol)
    assert_raises(ValueError, joint_resample, vol, vol, vol, None, 3, out)
    assert_raises(ValueError, joint_resample, vol, vol[:3], vol, None, 0, out)
    assert_raises(ValueError, joint_resample, vol, vol, vol, None, 0, out, vol[:3])
    assert_raises(ValueError, joint_resample, vol, vol, vol, None, 0, out, vol, vol[:3])
    cdf, u = np.zeros((3, 6)), np.zeros((3, 5))
    rows = np.array([0, 3], dtype=np.intp)
    assert_raises(ValueError, pullback_field, cdf, u, rows, np.empty((2, 5)))
    assert_raises(ValueError, pullback_field, cdf[:, :5], u, None, np.empty((3, 5)))


def test_bvec_rotation():
    theta = 0.05
    c, s = np.cos(theta), np.sin(theta)
    R = np.eye(4)
    R[:2, :2] = [[c, -s], [s, c]]
    R[:3, 3] = [1.5, -0.7, 0.3]
    g = np.array([1.0, 0.0, 0.0])
    # corrected(x) = raw(R x): the gradient turns by the inverse rotation, as
    # in dipy.core.gradients.reorient_bvecs
    las = np.diag([-2.0, 2.0, 2.0, 1.0])
    assert_allclose(sucor_eddy.bvec_rotation(R, las) @ g, [c, -s, 0], atol=1e-12)
    # b-vector files have the first component negated for a positive
    # determinant
    ras = np.diag([2.0, 2.0, 2.0, 1.0])
    assert_allclose(sucor_eddy.bvec_rotation(R, ras) @ g, [c, s, 0], atol=1e-12)
    # anisotropic voxels: a rotation in millimetres is not one between voxels
    aniso = np.diag([-1.0, 1.0, 3.0, 1.0])
    Rx = np.eye(4)
    Rx[1:3, 1:3] = [[c, -s], [s, c]]
    A_vox = np.linalg.inv(aniso) @ Rx @ aniso
    assert_allclose(sucor_eddy.bvec_rotation(A_vox, aniso), Rx[:3, :3].T, atol=1e-12)


def test_joint_resample():
    vol = _blob((20, 22, 18))
    zero = np.zeros_like(vol)
    out = sucor_eddy._joint_resample(vol, zero, zero, np.eye(4), 0)
    inside = (slice(2, -2),) * 3
    assert_allclose(out[inside], vol[inside], atol=1e-6)

    # a volume displaced by a constant along PE comes back with that field
    vol = _blob((24, 24, 20), seed=1)
    coords = np.indices(vol.shape, dtype=np.float64)
    coords[0] -= 1.7
    raw = map_coordinates(vol, coords, order=1, mode="nearest")
    field = np.full_like(vol, 1.7)
    out = sucor_eddy._joint_resample(raw, field, np.gradient(field, axis=0), None, 0)
    inside = (slice(3, -3),) * 3
    assert np.corrcoef(out[inside].ravel(), vol[inside].ravel())[0, 1] > 0.99


def test_joint_resample_matches_separate_interpolations():
    # one pass of the kernel against the three interpolations it stands for
    rng = np.random.default_rng(3)
    shape = (14, 16, 12)
    vol = _blob(shape, seed=2)
    A = np.eye(4)
    A[:3, :3] += rng.normal(0, 0.02, (3, 3))
    A[:3, 3] = [0.6, -4.3, 2.1]  # some samples leave the volume
    for pe in range(3):
        field = gaussian_filter(rng.normal(0, 8, shape), 2.0)
        grad = np.ascontiguousarray(np.gradient(field, axis=pe))
        x = np.indices(shape, dtype=np.float64).reshape(3, -1)
        x = A[:3, :3] @ x + A[:3, 3:4]
        f_at = map_coordinates(field, x, order=1, mode="nearest")
        g_at = map_coordinates(grad, x, order=1, mode="nearest")
        x[pe] += f_at
        expected = map_coordinates(vol, x, order=1, mode="nearest") * np.abs(1 + g_at)
        out = sucor_eddy._joint_resample(vol, field, grad, A, pe)
        assert_allclose(out.reshape(-1), expected, rtol=1e-10, atol=1e-10)
        # without motion the field is read at the voxels
        x = np.indices(shape, dtype=np.float64).reshape(3, -1)
        x[pe] += field.reshape(-1)
        expected = map_coordinates(vol, x, order=1, mode="nearest")
        expected *= np.abs(1 + grad.reshape(-1))
        out = sucor_eddy._joint_resample(vol, field, grad, None, pe)
        assert_allclose(out.reshape(-1), expected, rtol=1e-12, atol=1e-12)


def test_joint_resample_composed_eddy_motion_susceptibility():
    rng = np.random.default_rng(11)
    shape = (14, 16, 12)
    vol = _blob(shape, seed=9)
    A = np.eye(4)
    A[:3, :3] += rng.normal(0, 0.02, (3, 3))
    A[:3, 3] = [0.5, -1.2, 0.8]
    for pe in range(3):
        field = gaussian_filter(rng.normal(0, 6, shape), 2.0)
        grad = np.ascontiguousarray(np.gradient(field, axis=pe))
        eddy = gaussian_filter(rng.normal(0, 2, shape), 2.5)
        eddy_grad = np.ascontiguousarray(np.gradient(eddy, axis=pe, edge_order=2))

        for motion in (A, None):
            x = np.indices(shape, dtype=np.float64).reshape(3, -1)
            x[pe] += eddy.reshape(-1)
            if motion is not None:
                x = motion[:3, :3] @ x + motion[:3, 3:4]
            f_at = map_coordinates(field, x, order=1, mode="nearest")
            g_at = map_coordinates(grad, x, order=1, mode="nearest")
            x[pe] += f_at
            expected = (
                map_coordinates(vol, x, order=1, mode="nearest")
                * np.abs(1.0 + g_at)
                * np.abs(1.0 + eddy_grad.reshape(-1))
            )
            out = sucor_eddy._joint_resample(
                vol, field, grad, motion, pe, eddy=eddy, eddy_grad=eddy_grad
            )
            assert_allclose(out.reshape(-1), expected, rtol=1e-10, atol=1e-10)


def test_pullback():
    rng = np.random.default_rng(4)
    lines = rng.random((30, 17)) + 0.1
    cdf = sc._cdf_batch(lines)
    # no displacement: the lines come back
    assert_allclose(sucor_eddy._pullback(cdf, np.zeros_like(lines)), lines, atol=1e-12)
    # a shift by one voxel moves the lines by one voxel
    out = sucor_eddy._pullback(cdf, np.ones_like(lines))
    assert_allclose(out[:, :-1], lines[:, 1:], atol=1e-12)
    assert_allclose(out[:, -1], 0.0, atol=1e-12)
    # a field that keeps the line's ends in place conserves each line's sum
    # (an end edge moves with the interior edge next to it)
    u = gaussian_filter(rng.normal(0, 2.0, lines.shape), (0, 2.0))
    u[:, [0, 1, -2, -1]] = 0.0
    u[:, 1:-1] *= 0.3  # monotonic mapping
    out = sucor_eddy._pullback(cdf, u)
    assert_allclose(out.sum(1), lines.sum(1), rtol=1e-12)
    # a subset of the lines
    rows = np.array([3, 4, 11, 29])
    assert_equal(sucor_eddy._pullback(cdf, u, rows=rows), out[rows])


def test_gradient_normal_equations():
    rng = np.random.default_rng(5)
    warped = rng.random((12, 9))
    where = np.flatnonzero(rng.random(warped.size) < 0.6)
    basis = rng.normal(size=(where.size, 4))
    target = rng.random(where.size)
    normal, rhs = np.empty((4, 4)), np.empty(4)
    gradient_normal_equations(warped, where, basis, target, normal, rhs)
    A = np.gradient(warped, axis=1).reshape(-1)[where, None] * basis
    assert_allclose(normal, A.T @ A, rtol=1e-12)
    assert_allclose(rhs, A.T @ (target - warped.reshape(-1)[where]), rtol=1e-11)


def _rigid_problem():
    """A volume, and the same volume after a rigid motion and a displacement along
    PE that is linear in position: (static, moving, affine, motion, shear)."""
    static = np.zeros((40, 44, 36))
    static[6:-6, 6:-6, 6:-6] = _blob((28, 32, 24), seed=3) - 4.0
    static = gaussian_filter(static, 1.5)
    affine = np.diag([2.5, 2.5, 2.5, 1.0])
    affine[:3, 3] = [-40.0, -50.0, -30.0]
    center = affine[:3, :3] @ ((np.array(static.shape) - 1) / 2.0) + affine[:3, 3]
    motion = sucor_eddy._rigid_about(
        np.deg2rad([1.0, -2.0, 1.5]), np.array([1.0, -0.5, 0.8]), center
    )
    shear = np.array([0.01, 0.02, -0.015])
    # static(x) = (1 + shear[0]) * moving(motion @ (x + (shear @ (x - center)) * pe))
    grid = np.argwhere(np.ones(static.shape, dtype=bool))
    y = grid @ affine[:3, :3].T + affine[:3, 3]
    z = (y - motion[:3, 3]) @ motion[:3, :3]
    x = z - np.outer(((z - center) @ shear) / (1 + shear[0]), [1.0, 0.0, 0.0])
    vox = (x - affine[:3, 3]) / 2.5
    moving = map_coordinates(static, vox.T, order=3, mode="nearest")
    return static, moving.reshape(static.shape) / (1 + shear[0]), affine, motion, shear


def test_fit_volume_motion_with_a_linear_distortion():
    static, moving, affine, motion, _ = _rigid_problem()
    A = sucor_eddy._fit_volume_motion(moving, static, affine, 0)
    # the two transforms send the corners of the volume to the same places
    corners = np.array(
        [[i, j, k, 1.0] for i in (0, 39) for j in (0, 43) for k in (0, 35)]
    )
    world = corners @ affine.T
    assert_allclose(world @ A.T, world @ motion.T, atol=0.1)  # mm
    # nor does the brightness of the moving volume matter
    A = sucor_eddy._fit_volume_motion(3.0 * moving, static, affine, 0)
    assert_allclose(world @ A.T, world @ motion.T, atol=0.1)
    # identical volumes do not move
    A = sucor_eddy._fit_volume_motion(static, static, affine, 0)
    assert_allclose(A, np.eye(4), atol=1e-9)


def test_fit_volume_motion_stays_near_the_head_in_a_noise_floor():
    # at SNR 1 the Rician floor of the background is above 5% of the maximum:
    # fitted, it turned the head by more than 100 degrees
    shape = (40, 40, 24)
    rng = np.random.default_rng(0)
    head = 0.4 * _dwi_series(shape, np.zeros(1), seed=0)[..., 0]
    moved = _moved(head, _rotation_about_center(shape, 3.0))
    moving = np.abs(moved + rng.normal(0, 40, shape) + 1j * rng.normal(0, 40, shape))
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    A = sucor_eddy._fit_volume_motion(
        sucor_eddy._downsample(moving),
        sucor_eddy._downsample(head + 40),
        sucor_eddy._downsampled_affine(affine, shape),
        1,
    )
    assert np.degrees(Rotation.from_matrix(A[:3, :3]).magnitude()) < 20


def test_rigid_eddy_normal_equations():
    static, moving, affine, _, _ = _rigid_problem()
    grad = np.ascontiguousarray(np.gradient(moving))
    inverse = np.linalg.inv(affine)
    center = affine[:3, :3] @ ((np.array(static.shape) - 1) / 2.0) + affine[:3, 3]
    pe = np.array([1.0, 0.0, 0.0])
    threshold = 0.05 * static.max()
    A = sucor_eddy._rigid_about(np.array([0.01, 0.02, -0.01]), np.full(3, 0.7), center)
    shear = np.array([0.004, -0.002, 0.003])

    def reference(step):
        sub = static[::step, ::step, ::step]
        keep = sub > threshold
        x = (np.argwhere(keep) * step) @ affine[:3, :3].T + affine[:3, 3]
        r0 = x - center
        xp = (x + np.outer(r0 @ shear, pe)) @ A[:3, :3].T + A[:3, 3]
        v = (xp @ inverse[:3, :3].T + inverse[:3, 3]).T
        inside = np.all((v >= 0) & (v <= np.array(moving.shape)[:, None] - 1), axis=0)
        m = map_coordinates(moving, v, order=1, mode="nearest")
        gw = np.stack(
            [map_coordinates(g, v, order=1, mode="nearest") for g in grad], axis=1
        )
        gw = gw @ inverse[:3, :3]
        jac = 1.0 + shear @ pe
        along_pe = gw @ (A[:3, :3] @ pe)
        J = np.concatenate(
            [
                jac * np.cross(xp - center, gw),
                jac * gw,
                jac * along_pe[:, None] * r0 + np.outer(m, pe),
            ],
            axis=1,
        )[inside]
        u, t = (jac * m)[inside], sub[keep][inside]
        scale = (u @ t) / (u @ u)
        return scale**2 * (J.T @ J), -scale * (J.T @ (scale * u - t)), scale

    normal, rhs = np.empty((9, 9)), np.empty(9)
    for step in (1, 2):
        scale = rigid_eddy_normal_equations(
            moving, grad, static, step, threshold, affine, inverse, A, shear, pe,
            center, normal, rhs,
        )  # fmt: skip
        want_normal, want_rhs, want_scale = reference(step)
        assert_allclose(scale, want_scale, rtol=1e-12)
        assert_allclose(normal, want_normal, rtol=1e-9)
        assert_allclose(rhs, want_rhs, rtol=1e-9, atol=1e-9 * abs(want_rhs).max())


def test_quadratic_field_recovers_a_nonlinear_warp():
    shape = (24, 25, 20)
    rng = np.random.default_rng(19)
    clean = gaussian_filter(rng.uniform(0.5, 1.5, shape), 1.1) + 0.3
    x, y, z = np.indices(shape, dtype=float)
    xn = (x - shape[0] / 2) / (shape[0] / 2)
    zn = (z - shape[2] / 2) / (shape[2] / 2)

    def yn(pos):
        return (pos - shape[1] / 2) / (shape[1] / 2)

    field = 0.15 + 0.8 * xn * yn(y) + 0.65 * zn * zn - 0.5 * yn(y) ** 2
    # invert raw position = corrected position + field(corrected)
    raw_y = y.copy()
    for _ in range(12):
        raw_y = y - (
            0.15 + 0.8 * xn * yn(raw_y) + 0.65 * zn * zn - 0.5 * yn(raw_y) ** 2
        )
    derivative = (0.8 * xn - yn(raw_y)) / (shape[1] / 2)
    raw = map_coordinates(clean, [x, raw_y, z], order=1, mode="nearest")
    raw /= 1 + derivative

    estimate = sucor_eddy.estimate_volume_eddy_field
    lin_corr, lin_field = estimate(raw, clean, 1, field_model="linear")
    quad_corr, quad_field = estimate(raw, clean, 1, field_model="quadratic")
    inside_last = (slice(3, -3), slice(3, -3), slice(4, -4))
    inside = (slice(3, -3), slice(4, -4), slice(3, -3))
    expected = np.moveaxis(field[inside], 1, -1)
    lin_error = np.mean((lin_field[inside_last] - expected) ** 2)
    quad_error = np.mean((quad_field[inside_last] - expected) ** 2)
    assert quad_error < 0.6 * lin_error
    assert np.mean((quad_corr[inside] - clean[inside]) ** 2) < np.mean(
        (lin_corr[inside] - clean[inside]) ** 2
    )
    assert_raises(ValueError, estimate, raw, clean, 1, field_model="cubic")


def test_mean_b0_pair():
    rng = np.random.default_rng(0)
    plus = rng.random((4, 5, 6, 5))
    minus = rng.random((4, 5, 6, 3))
    b0_plus, b0_minus = sucor_eddy.mean_b0_pair(
        plus, minus, [5, 1000, 0, 2000, 95], [1000, 10, 3000]
    )
    assert_allclose(b0_plus, plus[..., [0, 2, 4]].mean(-1))
    assert_allclose(b0_minus, minus[..., 1])


def _dwi_series(shape, bvals, *, seed=4):
    """A textured ellipsoid on a dark background, dimmer in the weighted
    volumes, with noise of 1% of its signal."""
    grid = np.indices(shape, dtype=np.float64)
    center = (np.array(shape) - 1) / 2.0
    radius = np.sqrt(
        sum(((grid[i] - center[i]) / (0.36 * shape[i])) ** 2 for i in range(3))
    )
    rng = np.random.default_rng(seed)
    texture = gaussian_filter(rng.standard_normal(shape), 2.0)
    base = 100.0 * (1 + 0.3 * texture / texture.std())
    base /= 1 + np.exp((radius - 1) / 0.08)
    return np.stack(
        [base * (1.0 - 0.3 * (b > 0)) + rng.normal(0, 1.0, shape) for b in bvals],
        axis=-1,
    )


def _moved(volume, A):
    """volume(A x), with A between voxel coordinates."""
    return affine_transform(volume, A[:3, :3], offset=A[:3, 3], order=3, mode="nearest")


def _rotation_about_center(shape, degrees):
    A = np.eye(4)
    A[:3, :3] = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
    center = (np.array(shape) - 1) / 2.0
    A[:3, 3] = center - A[:3, :3] @ center
    return A


def test_bvecs_follow_the_rotation_of_their_volume():
    shape = (24, 24, 16)
    bvals = np.array([0.0, 0.0] + [1000.0] * 8)
    rng = np.random.default_rng(3)
    bvecs = rng.standard_normal((3, 10))
    bvecs /= np.linalg.norm(bvecs, axis=0)
    bvecs[:, :2] = 0.0
    series = _dwi_series(shape, bvals)
    clean = series[..., 5].copy()
    B = _rotation_about_center(shape, 6.0)
    series[..., 5] = _moved(clean, B)  # raw(x) = clean(B x)
    affine = np.diag([-1.25, 1.25, 1.25, 1.0])
    corrected, rotated, info = sucor_eddy.eddy_correct_series(
        series, bvals, bvecs, np.zeros(shape), 0, affine=affine, num_processes=1
    )
    inside = (slice(4, -4), slice(4, -4), slice(3, -3))

    def error(volume):
        return np.sqrt(np.mean((volume[inside] - clean[inside]) ** 2))

    assert error(corrected[..., 5]) < 0.6 * error(series[..., 5])
    # the correction reads the raw volume at inv(B) x, so the gradient turns
    # by B: the inverse of the rotation found, as reorient_bvecs
    expected = B[:3, :3] @ bvecs[:, 5]
    wrong = B[:3, :3].T @ bvecs[:, 5]
    assert np.linalg.norm(rotated[:, 5] - expected) < 0.25 * np.linalg.norm(
        wrong - expected
    )
    others = [v for v in range(2, 10) if v != 5]
    assert_allclose(rotated[:, others], bvecs[:, others], atol=0.04)
    # each world affine maps the corrected grid onto the raw one, as those of
    # motion_correction: here inv(B) in voxels
    assert_equal(info["affines"].shape, (10, 4, 4))
    found = np.linalg.inv(affine) @ info["affines"][5] @ affine
    # about 1 degree: the prediction of so small a series pulls toward 0
    assert_allclose(found[:3, :3], np.linalg.inv(B)[:3, :3], atol=0.02)
    assert_allclose(found[:3, 3], np.linalg.inv(B)[:3, 3], atol=0.2)
    assert_raises(
        ValueError,
        sucor_eddy.eddy_correct_series,
        series, bvals, bvecs, np.zeros(shape), 0, n_iter=0,
    )  # fmt: skip


def test_transforms_correct_another_series_of_the_grid():
    shape = (24, 24, 16)
    bvals = np.array([0.0, 0.0] + [1000.0] * 8)
    rng = np.random.default_rng(7)
    bvecs = rng.standard_normal((3, 10))
    bvecs[:, :2] = 0.0
    series = _dwi_series(shape, bvals)
    series[..., 5] = _moved(series[..., 5], _rotation_about_center(shape, 5.0))
    coords = np.indices(shape, dtype=np.float64)
    coords[0] += 0.7
    series[..., 7] = map_coordinates(series[..., 7], coords, order=1, mode="nearest")
    field = 0.6 * np.exp(-(((np.indices(shape)[0] - 12.0) / 6.0) ** 2))
    affine = np.diag([-1.25, 1.25, 1.25, 1.0])
    mask = np.zeros(shape, dtype=bool)
    mask[4:-4, 4:-4, 3:-3] = True
    for model, k in (("linear", 4), ("quadratic", 10)):
        corrected, _, info = sucor_eddy.eddy_correct_series(
            series, bvals, bvecs, field, 0, affine=affine, n_iter=1,
            num_processes=1, field_model=model,
        )  # fmt: skip
        assert_equal(info["eddy_coefs"].shape, (10, k))
        assert_equal(info["eddy_coefs"][:2], 0)
        assert np.abs(info["eddy_coefs"][7]).max() > 0.1
        again = sucor_eddy.apply_eddy_correction(
            series, field, 0, info["affines"], info["eddy_coefs"], affine=affine
        )
        assert_allclose(again, corrected, atol=1e-4)
        inside = sucor_eddy.apply_eddy_correction(
            series, field, 0, info["affines"], info["eddy_coefs"], affine=affine,
            mask=mask,
        )  # fmt: skip
        assert_allclose(inside, corrected[mask], atol=1e-4)
    assert_raises(
        ValueError,
        sucor_eddy.apply_eddy_correction,
        series, field, 0, info["affines"], info["eddy_coefs"][:, :3],
    )  # fmt: skip


def test_lone_b0_is_not_moved():
    # predicted from the DWIs alone, a lone b0 was warped to their contrast
    shape = (24, 24, 16)
    bvals = np.array([0.0] + [1000.0] * 6)
    rng = np.random.default_rng(5)
    bvecs = rng.standard_normal((3, 7))
    series = _dwi_series(shape, bvals)
    corrected, _, info = sucor_eddy.eddy_correct_series(
        series, bvals, bvecs, np.zeros(shape), 0, n_iter=1, num_processes=1
    )
    assert_allclose(corrected[..., 0], series[..., 0], atol=1e-3)
    assert_equal(info["affines"][0], np.eye(4))


def test_volumes_their_prediction_does_not_explain_keep_a_neighbor_motion():
    shape = (24, 24, 16)
    bvals = np.array([0.0, 0.0] + [1000.0] * 8)
    rng = np.random.default_rng(6)
    bvecs = rng.standard_normal((3, 10))
    series = _dwi_series(shape, bvals)
    series[..., 6] = 70.0 + rng.normal(0, 20.0, shape)
    _, _, info = sucor_eddy.eddy_correct_series(
        series, bvals, bvecs, np.zeros(shape), 0, n_iter=1, num_processes=1
    )
    assert_equal(info["motion_carried"], [6])
    neighbors = [info["affines"][5], info["affines"][7]]
    assert any(np.array_equal(info["affines"][6], a) for a in neighbors)
    _, _, info = sucor_eddy.eddy_correct_series(
        series,
        bvals,
        bvecs,
        np.zeros(shape),
        0,
        n_iter=1,
        num_processes=1,
        min_motion_correlation=-1,
    )
    assert_equal(info["motion_carried"], [])


def test_pair_puts_the_minus_series_on_the_plus_grid():
    shape, vox = (24, 24, 16), [1.25, 1.25, 1.25]
    bvals = np.array([0.0, 0.0] + [1000.0] * 4)
    bvecs = np.zeros((3, 6))
    bvecs[:, 2:] = [[1, 0, 0, 0.6], [0, 1, 0, 0.8], [0, 0, 1, 0]]
    plus = _dwi_series(shape, bvals)
    # the PE- series is the PE+ one with the head turned and shifted across PE:
    # plus(x) = minus(M x), which is what minus_affine says (in millimetres)
    M = _rotation_about_center(shape, 4.0)
    M[1, 3] += 1.4
    M_inv = np.linalg.inv(M)
    minus = np.stack([_moved(plus[..., k], M_inv) for k in range(6)], axis=-1)
    scale = np.diag(vox + [1.0])
    minus_affine = scale @ M @ np.linalg.inv(scale)
    args = (plus, minus, bvals, bvecs, bvals, bvecs, np.zeros(shape), 0)
    # the voxel sizes come from the affine
    kw = {"affine": np.diag([-1.25, 1.25, 1.25, 1.0]), "n_iter": 1, "num_processes": 1}
    _, off, rot_plus, rot_off = sucor_eddy.eddy_correct_pair(*args, **kw)
    plus_ec, on, _, rot_on = sucor_eddy.eddy_correct_pair(
        *args, minus_affine=minus_affine.tolist(), **kw
    )
    inside = (slice(4, -4), slice(4, -4), slice(3, -3))

    def error(series):
        return np.sqrt(np.mean((series[inside] - plus_ec[inside]) ** 2))

    assert error(on) < 0.5 * error(off)
    # the b-vectors of the PE- series turn by the inverse of the rotation
    # between the acquisitions (4 degrees move a unit vector by 0.07)
    assert_allclose(rot_plus, bvecs, atol=0.02)
    assert_allclose(rot_on, M[:3, :3].T @ bvecs, atol=0.02)
    assert np.abs(rot_on - bvecs).max() > 0.04


_SERIES = """
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from dipy.align import sucor_eddy

rng = np.random.default_rng(3)
base = gaussian_filter(np.random.default_rng(4).standard_normal((24, 24, 16)), 3.0)
base += 5.0
bvals = np.array([0.0, 0.0] + [1000.0] * 8)
bvecs = rng.standard_normal((3, 10))
bvecs /= np.linalg.norm(bvecs, axis=0)
bvecs[:, :2] = 0.0
series = np.stack(
    [base * (1.0 - 0.3 * (b > 0)) + rng.normal(0, 0.05, base.shape) for b in bvals],
    axis=-1,
)
coords = np.indices(base.shape, dtype=np.float64)
coords[0] += 0.8
series[..., 4] = map_coordinates(series[..., 4], coords, order=1, mode="nearest")
field = 0.8 * np.exp(-((np.indices(base.shape)[0] - 12.0) / 6.0) ** 2)
kw = dict(affine=np.diag([1.25, 1.25, 1.25, 1.0]), n_iter=1)


def run(num_processes, **extra):
    return sucor_eddy.eddy_correct_series(
        series, bvals, bvecs, field, 0, num_processes=num_processes, **{**kw, **extra}
    )
"""


def _run_script(body, *, tmp_path=None):
    """Run in a new interpreter: on macOS, worker processes forked after DIPY
    has started threads in the parent can crash. With ``tmp_path``
    the script is run from a file, which spawned workers need."""
    command = [sys.executable, "-c", _SERIES + body]
    if tmp_path is not None:
        script = tmp_path / "eddy_script.py"
        script.write_text(_SERIES + body)
        command = [sys.executable, str(script)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    assert_equal(result.returncode, 0, err_msg=result.stderr[-2000:])
    return result.stdout.strip().splitlines()[-1]


def test_worker_processes_do_not_change_the_result():
    # every pooled run comes before the serial ones (see _run_script)
    out = _run_script(
        """
c3, b3, i3 = run(3, n_iter=2)
q3, _, j3 = run(3, correct_motion=False, field_model="quadratic")
c1, b1, i1 = run(1, n_iter=2)
q1, _, j1 = run(1, correct_motion=False, field_model="quadratic")
same = (
    np.array_equal(c1, c3)
    and np.array_equal(b1, b3)
    and i1["iter_updates"] == i3["iter_updates"]
    and np.array_equal(q1, q3)
    and j1["iter_updates"] == j3["iter_updates"]
)
shapes = c1.shape == series.shape and c1.dtype == np.float32 and b1.shape == (3, 10)
# the b0 volumes have no direction to rotate
print("OK" if same and shapes and np.array_equal(b1[:, :2], bvecs[:, :2]) else "NO")
"""
    )
    assert_equal(out, "OK")


def test_worker_processes_after_a_serial_run():
    out = _run_script(
        """
from concurrent.futures import ThreadPoolExecutor
s1 = run(1)
s3 = run(3)
# concurrent serial calls, as for subjects in a thread pool, keep apart
with ThreadPoolExecutor(2) as tp:
    t1 = list(tp.map(lambda _: run(1), range(2)))
# pooled image, pooled bvecs, then those of the two threaded runs
print(*(int(np.array_equal(s1[k], s[k])) for s in (s3, *t1) for k in (0, 1)))
"""
    )
    assert_equal(out, "1 1 1 1 1 1")


def test_spawned_worker_processes(tmp_path):
    # the start method of Windows and of macOS before 15: the workers attach to
    # the shared arrays by name instead of inheriting them
    out = _run_script(
        """
import warnings

if __name__ == "__main__":
    warnings.simplefilter("error")
    s3 = run(3, start_method="spawn")
    s1 = run(1)
    same = np.array_equal(s1[0], s3[0]) and np.array_equal(s1[1], s3[1])
    print("OK" if same else "NO")
""",
        tmp_path=tmp_path,
    )
    assert_equal(out, "OK")


def test_eddy_quadratic_int16_and_validation():
    base = _blob((18, 18, 14), seed=7) * 20.0
    field = np.zeros_like(base)
    field[4:-4, 4:-4, 3:-3] = 0.4
    warped = sc.apply_field(base, field, pe_axis=0, pe_direction="minus")
    acq_i16 = np.rint(warped).astype(np.int16)

    corr_q, field_q = sucor_eddy.estimate_volume_eddy_field(
        acq_i16, base, 0, field_model="quadratic"
    )
    assert_equal(corr_q.dtype, np.int16)
    assert_equal(corr_q.shape, base.shape)
    assert_equal(field_q.shape, (18, 14, 18))

    assert_raises(
        ValueError,
        sucor_eddy.estimate_volume_eddy_field,
        acq_i16,
        base,
        0,
        field_model="cubic",
    )


def test_bvec_rotation_reflection_and_positive_det():
    # Reflection matrix triggers det(R) < 0 guard; positive det affine flips X
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    refl = np.diag([-1.0, 1.0, 1.0, 1.0])
    R = sucor_eddy.bvec_rotation(refl, aff)
    assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) > 0.0


def test_shared_blocks_and_worker_helpers():
    # Named shared memory blocks + _attach_blocks
    blocks = sucor_eddy._SharedBlocks(named=True)
    assert not blocks
    arr = blocks.new("x", (4, 4), np.float32)
    assert blocks
    arr[...] = 3.5
    spec = blocks.spec()
    attached = sucor_eddy._attach_blocks(spec)
    try:
        assert_allclose(attached["x"], 3.5)
    finally:
        for blk in sucor_eddy._ATTACHED:
            blk.close()
        sucor_eddy._ATTACHED.clear()
        blocks.release()

    # Anonymous mmap shared blocks
    anon = sucor_eddy._SharedBlocks(named=False)
    arr_a = anon.new("y", (3, 3), np.float64)
    arr_a[...] = 2.0
    assert_allclose(arr_a, 2.0)
    anon.release()

    # Worker multiprocessing context selection
    ctx_spawn = sucor_eddy._worker_process_context(start_method="spawn")
    assert_equal(ctx_spawn.get_start_method(), "spawn")
    assert sucor_eddy._worker_process_context().get_start_method() in (
        "fork",
        "spawn",
        "forkserver",
    )


def test_eddy_series_and_pair_inprocess_options():
    rng = np.random.default_rng(11)
    base = _blob((16, 16, 12), seed=12)
    bvals = np.array([0.0, 0.0] + [1000.0] * 6)
    bvecs = rng.standard_normal((3, 8))
    bvecs /= np.linalg.norm(bvecs, axis=0)
    bvecs[:, :2] = 0.0
    series = np.stack(
        [
            base * (1.0 - 0.25 * (b > 0)) + rng.normal(0.0, 0.05, base.shape)
            for b in bvals
        ],
        axis=-1,
    )
    field = np.zeros_like(base)

    # Invalid field_model or pe_axis raises
    assert_raises(
        ValueError,
        sucor_eddy.eddy_correct_series,
        series,
        bvals,
        bvecs,
        field,
        0,
        field_model="bad",
    )
    for exc, bad_values in ((ValueError, (-1, 3, 5)), (TypeError, (True,))):
        for bad in bad_values:
            assert_raises(
                exc,
                sucor_eddy.eddy_correct_series,
                series,
                bvals,
                bvecs,
                field,
                bad,
            )
            assert_raises(
                exc,
                sucor_eddy.estimate_volume_eddy_field,
                base,
                base,
                bad,
            )

    # Quadratic model + correct_motion=False + verbose=True
    c_q, b_q, info_q = sucor_eddy.eddy_correct_series(
        series,
        bvals,
        bvecs,
        field,
        0,
        n_iter=1,
        num_processes=1,
        correct_motion=False,
        field_model="quadratic",
        verbose=True,
    )
    assert_equal(c_q.shape, series.shape)
    assert_equal(b_q.shape, (3, 8))
    assert_equal(info_q["field_model"], "quadratic")

    # eddy_correct_pair with affine=None and verbose=True
    p_ec, m_ec, bp, bm = sucor_eddy.eddy_correct_pair(
        series,
        series,
        bvals,
        bvecs,
        bvals,
        bvecs,
        field,
        0,
        affine=None,
        voxel_size=(2.0, 2.0, 2.0),
        n_iter=1,
        num_processes=1,
        verbose=True,
    )
    assert_equal(p_ec.shape, series.shape)
    assert_equal(m_ec.shape, series.shape)
    assert_equal(bp.shape, (3, 8))
    assert_equal(bm.shape, (3, 8))

    # In-process spawned worker pool (records coverage for _SharedBlocks / worker init)
    c_sp, b_sp, info_sp = sucor_eddy.eddy_correct_series(
        series,
        bvals,
        bvecs,
        field,
        0,
        n_iter=1,
        num_processes=2,
        start_method="spawn",
    )
    assert_equal(c_sp.shape, series.shape)
    assert_equal(b_sp.shape, (3, 8))
    assert_equal(info_sp["n_workers"], 2)
