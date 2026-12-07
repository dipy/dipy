"""Tests of the eddy-current and motion correction that goes with SuCor."""

import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_equal, assert_raises
from scipy.ndimage import gaussian_filter, map_coordinates

from dipy.align import sucor_eddy
import dipy.align.sucor as sc
from dipy.align.sucor_kernels import (
    gradient_normal_equations,
    rigid_eddy_normal_equations,
)


def _blob(shape, *, seed=0):
    rng = np.random.default_rng(seed)
    return gaussian_filter(rng.standard_normal(shape), 3.0) + 5.0


def test_decompose_affine():
    theta = 0.05
    c, s = np.cos(theta), np.sin(theta)
    R = np.eye(4)
    R[:2, :2] = [[c, -s], [s, c]]
    R[:3, 3] = [1.5, -0.7, 0.3]
    # a rigid transform comes back as it is, with no stretch along PE
    rigid, stretch = sucor_eddy._decompose_affine(R, 0)
    assert_allclose(rigid, R, atol=1e-6)
    assert abs(stretch) < 1e-6

    # a stretch along PE is not part of the rigid transform
    A = np.eye(4)
    A[0, 0] = 1.08
    rigid, stretch = sucor_eddy._decompose_affine(A, 0)
    assert_allclose(stretch, 0.08, atol=1e-6)
    assert_allclose(rigid[:3, :3], np.eye(3), atol=1e-6)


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
    u = gaussian_filter(rng.normal(0, 2.0, lines.shape), (0, 2.0))
    u[:, [0, -1]] = 0.0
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


def test_rigid_registration_with_a_linear_distortion():
    static, moving, affine, motion, _ = _rigid_problem()
    A = sucor_eddy._register_rigid(moving, static, affine, 0)
    # the two transforms send the corners of the volume to the same places
    corners = np.array(
        [[i, j, k, 1.0] for i in (0, 39) for j in (0, 43) for k in (0, 35)]
    )
    world = corners @ affine.T
    assert_allclose(world @ A.T, world @ motion.T, atol=0.1)  # mm
    # nor does the brightness of the moving volume matter
    A = sucor_eddy._register_rigid(3.0 * moving, static, affine, 0)
    assert_allclose(world @ A.T, world @ motion.T, atol=0.1)
    # identical volumes do not move
    A = sucor_eddy._register_rigid(static, static, affine, 0)
    assert_allclose(A, np.eye(4), atol=1e-9)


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


def test_pair_moves_the_minus_series_onto_the_plus_grid(monkeypatch):
    rng = np.random.default_rng(1)
    shape, vox = (12, 14, 10), [1.25, 1.25, 1.25]
    plus = rng.random((*shape, 3)).astype(np.float32)
    minus = rng.random((*shape, 3)).astype(np.float32)
    bvals, bvecs = np.array([0.0, 1000.0, 1000.0]), np.eye(3)
    A = np.eye(4)
    A[1, 3] = 1.7
    seen = []

    def series_stub(series, bvals, bvecs, field, pe_axis, **kwargs):
        seen.append((series, field))
        return series, np.zeros((3, 3)), {}

    monkeypatch.setattr(sucor_eddy, "eddy_correct_series", series_stub)
    field = rng.random(shape)
    args = (plus, minus, bvals, bvecs, bvals, bvecs, field, 0, vox)
    sucor_eddy.eddy_correct_pair(*args, minus_affine=A.tolist())
    assert seen[0][0] is plus
    for k in range(3):
        expect = sc._apply_world_affine(minus[..., k].astype(np.float64), A, shape, vox)
        assert_allclose(seen[1][0][..., k], expect.astype(np.float32))
    # the PE- series is corrected with the opposite field
    assert_allclose(seen[1][1], -field)

    seen.clear()
    sucor_eddy.eddy_correct_pair(*args)
    assert seen[1][0] is minus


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
kw = dict(affine=np.diag([1.25, 1.25, 1.25, 1.0]), n_iter=2)


def run(num_processes, **extra):
    return sucor_eddy.eddy_correct_series(
        series, bvals, bvecs, field, 0, num_processes=num_processes, **kw, **extra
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
    result = subprocess.run(command, capture_output=True, text=True, timeout=900)
    assert_equal(result.returncode, 0, err_msg=result.stderr[-2000:])
    return result.stdout.strip().splitlines()[-1]


def test_worker_processes_do_not_change_the_result():
    # every pooled run comes before the serial ones (see _run_script)
    out = _run_script(
        """
c3, b3, i3 = run(3)
d3, _, _ = run(3, do_rigid=False)
q3, _, j3 = run(3, do_rigid=False, field_model="quadratic")
c1, b1, i1 = run(1)
d1, _, _ = run(1, do_rigid=False)
q1, _, j1 = run(1, do_rigid=False, field_model="quadratic")
same = (
    np.array_equal(c1, c3)
    and np.array_equal(b1, b3)
    and i1["iter_updates"] == i3["iter_updates"]
    and np.array_equal(d1, d3)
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
s1 = run(1)
s3 = run(3)
print("OK" if np.array_equal(s1[0], s3[0]) and np.array_equal(s1[1], s3[1]) else "NO")
"""
    )
    assert_equal(out, "OK")


def test_spawned_worker_processes(tmp_path):
    # the start method of Windows and of macOS before 15: the workers attach to
    # the shared arrays by name instead of inheriting them
    out = _run_script(
        """
import multiprocessing as mp
import warnings

sucor_eddy.worker_process_context = lambda: mp.get_context("spawn")
if __name__ == "__main__":
    warnings.simplefilter("error")
    s3 = run(3)
    q3 = run(3, do_rigid=False, field_model="quadratic")
    s1 = run(1)
    q1 = run(1, do_rigid=False, field_model="quadratic")
    same = (
        np.array_equal(s1[0], s3[0])
        and np.array_equal(s1[1], s3[1])
        and np.array_equal(q1[0], q3[0])
    )
    print("OK" if same else "NO")
""",
        tmp_path=tmp_path,
    )
    assert_equal(out, "OK")
