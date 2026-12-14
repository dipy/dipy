"""Testing utility functions"""

from itertools import permutations
import random

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_almost_equal,
    assert_array_equal,
    assert_equal,
    assert_raises,
)
import pytest
from scipy.spatial.transform import Rotation

from dipy.core.geometry import (
    cart2sphere,
    cart_distance,
    circumradius,
    clamp_axes_to_cone,
    compose_matrix,
    compose_transformations,
    decompose_matrix,
    dist_to_corner,
    is_hemispherical,
    lambert_equal_area_projection_polar,
    nearest_pos_semi_def,
    perpendicular_directions,
    rodrigues_axis_rotation,
    sphere2cart,
    sphere_distance,
    tangent_frames,
    tangent_retract,
    vec2vec_rotmat,
    vector_cosine,
    vector_norm,
)
from dipy.core.sphere_stats import random_uniform_on_sphere
from dipy.testing.decorators import set_random_number_generator
from dipy.testing.spherepoints import sphere_points


def test_vector_norm():
    A = np.array([[1, 0, 0], [3, 4, 0], [0, 5, 12], [1, 2, 3]])
    expected = np.array([1, 5, 13, np.sqrt(14)])
    assert_array_almost_equal(vector_norm(A), expected)
    expected = expected.reshape(4, 1)
    assert_array_almost_equal(vector_norm(A, keepdims=True), expected)
    assert_array_almost_equal(vector_norm(A.T, axis=0, keepdims=True), expected.T)


def test_sphere_cart():
    # test arrays of points
    rs, thetas, phis = cart2sphere(*sphere_points.T)
    xyz = sphere2cart(rs, thetas, phis)
    assert_array_almost_equal(xyz, sphere_points.T)
    # test radius estimation
    big_sph_pts = sphere_points * 10.4
    rs, thetas, phis = cart2sphere(*big_sph_pts.T)
    assert_array_almost_equal(rs, 10.4)
    xyz = sphere2cart(rs, thetas, phis)
    assert_array_almost_equal(xyz, big_sph_pts.T, decimal=6)
    # test that result shapes match
    x, y, z = big_sph_pts.T
    r, theta, phi = cart2sphere(x[:1], y[:1], z)
    assert_equal(r.shape, theta.shape)
    assert_equal(r.shape, phi.shape)
    x, y, z = sphere2cart(r[:1], theta[:1], phi)
    assert_equal(x.shape, y.shape)
    assert_equal(x.shape, z.shape)
    # test a scalar point
    pt = sphere_points[3]
    r, theta, phi = cart2sphere(*pt)
    xyz = sphere2cart(r, theta, phi)
    assert_array_almost_equal(xyz, pt)

    # Test full circle on x=1, y=1, z=1
    x, y, z = sphere2cart(*cart2sphere(1.0, 1.0, 1.0))
    assert_array_almost_equal((x, y, z), (1.0, 1.0, 1.0))


def test_invert_transform():
    n = 100.0
    theta = np.arange(n) / n * np.pi  # Limited to 0,pi
    phi = (np.arange(n) / n - 0.5) * 2 * np.pi  # Limited to 0,2pi
    x, y, z = sphere2cart(1, theta, phi)  # Let's assume they're all unit vecs
    r, new_theta, new_phi = cart2sphere(x, y, z)  # Transform back

    assert_array_almost_equal(theta, new_theta)
    assert_array_almost_equal(phi, new_phi)


@pytest.mark.parametrize("axis", [[0, 0, 1], [0, 0, 4], [1, 2, 3]])
@pytest.mark.parametrize("angle", [0, -90, -30, -1e-32, 1e-32, 30, 90])
def test_rodrigues_axis_rotation(axis, angle):
    unit_axis = np.asarray(axis) / np.linalg.norm(axis)
    expected = Rotation.from_rotvec(unit_axis * np.deg2rad(angle)).as_matrix()
    actual = rodrigues_axis_rotation(axis, angle)

    assert_allclose(actual, expected, atol=1e-14)
    assert_allclose(actual.T @ actual, np.eye(3), atol=1e-14)
    assert_allclose(np.linalg.det(actual), 1, atol=1e-14)


@pytest.mark.parametrize("angle", [-1e-32, 1e-32])
def test_rodrigues_axis_rotation_small_angle(angle):
    actual = rodrigues_axis_rotation([0, 0, 4], angle)
    theta = np.deg2rad(angle)

    # Retain the first-order rotation rather than rounding to the identity.
    assert_allclose(actual[1, 0], theta, atol=0)
    assert_allclose(actual[0, 1], -theta, atol=0)


@pytest.mark.parametrize("angle", [-90, 90, -1e-32, 1e-32])
def test_rodrigues_axis_rotation_zero_axis(angle):
    with pytest.raises(ValueError, match="non-zero"):
        rodrigues_axis_rotation([0, 0, 0], angle)


def test_nearest_pos_semi_def():
    B = np.diag(np.array([1, 2, 3]))
    assert_array_almost_equal(B, nearest_pos_semi_def(B))
    B = np.diag(np.array([0, 2, 3]))
    assert_array_almost_equal(B, nearest_pos_semi_def(B))
    B = np.diag(np.array([0, 0, 3]))
    assert_array_almost_equal(B, nearest_pos_semi_def(B))
    B = np.diag(np.array([-1, 2, 3]))
    Bpsd = np.array([[0.0, 0.0, 0.0], [0.0, 1.75, 0.0], [0.0, 0.0, 2.75]])
    assert_array_almost_equal(Bpsd, nearest_pos_semi_def(B))
    B = np.diag(np.array([-1, -2, 3]))
    Bpsd = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    assert_array_almost_equal(Bpsd, nearest_pos_semi_def(B))
    B = np.diag(np.array([-1.0e-11, 0, 1000]))
    Bpsd = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1000.0]])
    assert_array_almost_equal(Bpsd, nearest_pos_semi_def(B))
    B = np.diag(np.array([-1, -2, -3]))
    Bpsd = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert_array_almost_equal(Bpsd, nearest_pos_semi_def(B))


def test_cart_distance():
    a = [0, 1]
    b = [1, 0]
    assert_array_almost_equal(cart_distance(a, b), np.sqrt(2))
    assert_array_almost_equal(cart_distance([1, 0], [-1, 0]), 2)
    pts1 = [2, 1, 0]
    pts2 = [0, 1, -2]
    assert_array_almost_equal(cart_distance(pts1, pts2), np.sqrt(8))
    pts2 = [[0, 1, -2], [-2, 1, 0]]
    assert_array_almost_equal(cart_distance(pts1, pts2), [np.sqrt(8), 4])


def test_sphere_distance():
    # make a circle, go around...
    radius = 3.2
    n = 5000
    n2 = n // 2
    # pi at point n2 in array
    angles = np.linspace(0, np.pi * 2, n, endpoint=False)
    x = np.sin(angles) * radius
    y = np.cos(angles) * radius
    # dists around half circle, including pi
    half_x = x[: n2 + 1]
    half_y = y[: n2 + 1]
    half_dists = np.sqrt(np.diff(half_x) ** 2 + np.diff(half_y) ** 2)
    # approximate distances from 0 to pi (not including 0)
    csums = np.cumsum(half_dists)
    # concatenated with distances from pi to 0 again
    cdists = np.r_[0, csums, csums[-2::-1]]
    # check approximation close to calculated
    sph_d = sphere_distance([0, radius], np.c_[x, y])
    assert_array_almost_equal(cdists, sph_d)
    # Now check with passed radius
    sph_d = sphere_distance([0, radius], np.c_[x, y], radius=radius)
    assert_array_almost_equal(cdists, sph_d)
    # Check points not on surface raises error when asked for
    assert_raises(ValueError, sphere_distance, [1, 0], [0, 2])
    # Not when check is disabled
    sphere_distance([1, 0], [0, 2], radius=None, check_radius=False)
    # Error when radii don't match passed radius
    assert_raises(ValueError, sphere_distance, [1, 0], [0, 1], radius=2.0)


@pytest.mark.parametrize("radius", [None, 2.0])
def test_sphere_distance_corresponding_rows(radius):
    pts1 = 2 * np.eye(3)
    pts2 = [[2, 0, 0], [2, 0, 0], [0, 0, -2]]
    distances = sphere_distance(pts1, pts2, radius=radius)
    assert_equal(distances.shape, (3,))
    assert_array_almost_equal(distances, [0, np.pi, 2 * np.pi])


def test_sphere_distance_same_rows():
    rng = np.random.default_rng(42)
    pts = rng.normal(size=(1000, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    assert_array_almost_equal(sphere_distance(pts, pts), np.zeros(1000))


@pytest.mark.parametrize(
    "function, expected",
    [(sphere_distance, [0, np.pi / 2, np.pi / 2]), (vector_cosine, [1, 0, 0])],
)
@pytest.mark.parametrize("shape", [(3,), (1, 3)])
@pytest.mark.parametrize("swap", [False, True])
def test_vector_geometry_broadcast(function, expected, shape, swap):
    vectors = np.eye(3)
    vector = np.array([1, 0, 0]).reshape(shape)
    args = (vectors, vector) if swap else (vector, vectors)
    result = function(*args)
    assert_equal(result.shape, (3,))
    assert_array_almost_equal(result, expected)


@pytest.mark.parametrize("function", [vector_cosine, sphere_distance])
def test_vector_geometry_coordinate_mismatch(function):
    with pytest.raises(ValueError, match="not aligned"):
        function([np.sqrt(3)], [1, 1, 1])


@pytest.mark.parametrize(
    "function, kwargs",
    [(vector_cosine, {}), (sphere_distance, {"check_radius": False})],
)
@pytest.mark.parametrize(
    "vecs1, vecs2",
    [
        ([0, 0], [0, 0]),
        ([0, 0], [1, 0]),
        ([1, 0], [0, 0]),
        ([[1, 0], [0, 0]], [1, 0]),
    ],
)
def test_vector_geometry_zero_length(function, kwargs, vecs1, vecs2):
    with (
        np.errstate(divide="raise", invalid="raise"),
        pytest.raises(ValueError, match="zero-length"),
    ):
        function(vecs1, vecs2, **kwargs)


@set_random_number_generator()
def test_vector_cosine(rng=None):
    a = [0, 1]
    b = [1, 0]
    assert_array_almost_equal(vector_cosine(a, b), 0)
    assert_array_almost_equal(vector_cosine([1, 0], [-1, 0]), -1)
    assert_array_almost_equal(vector_cosine([1, 0], [1, 1]), 1 / np.sqrt(2))
    assert_array_almost_equal(vector_cosine([2, 0], [-4, 0]), -1)
    pts1 = [2, 1, 0]
    pts2 = [-2, -1, 0]
    assert_array_almost_equal(vector_cosine(pts1, pts2), -1)
    pts2 = [[-2, -1, 0], [2, 1, 0]]
    assert_array_almost_equal(vector_cosine(pts1, pts2), [-1, 1])
    # test relationship with correlation
    # not the same if non-zero vector mean
    a = rng.uniform(size=(100,))
    b = rng.uniform(size=(100,))
    cc = np.corrcoef(a, b)[0, 1]
    vcos = vector_cosine(a, b)
    assert not np.allclose(cc, vcos)
    # is the same if zero vector mean
    a_dm = a - np.mean(a)
    b_dm = b - np.mean(b)
    vcos = vector_cosine(a_dm, b_dm)
    assert_array_almost_equal(cc, vcos)


def test_vector_cosine_corresponding_rows():
    vecs1 = [[1, 0], [2, 0], [0, 3]]
    vecs2 = [[4, 0], [0, 5], [0, -6]]
    cosines = vector_cosine(vecs1, vecs2)
    assert_equal(cosines.shape, (3,))
    assert_array_almost_equal(cosines, [1, 0, -1])
    assert_array_almost_equal(vector_cosine(vecs1, vecs1), np.ones(3))


def test_lambert_equal_area_projection_polar():
    theta = np.repeat(np.pi / 3, 10)
    phi = np.linspace(0, 2 * np.pi, 10)
    # points sit on circle with co-latitude pi/3 (60 degrees)
    leap = lambert_equal_area_projection_polar(theta, phi)
    assert_array_almost_equal(
        np.sqrt(np.sum(leap**2, axis=1)),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    )
    # points map onto the circle of radius 1


def test_lambert_equal_area_projection_cart():
    xyz = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    )
    # points sit on +/-1 on all 3 axes

    r, theta, phi = cart2sphere(*xyz.T)

    leap = lambert_equal_area_projection_polar(theta, phi)
    r2 = np.sqrt(2)
    assert_array_almost_equal(
        np.sqrt(np.sum(leap**2, axis=1)), np.array([r2, r2, 0, r2, r2, 2])
    )
    # x and y =+/-1 map onto circle of radius sqrt(2)
    # z=1 maps to origin, and z=-1 maps to (an arbitrary point on) the
    # outer circle of radius 2


def test_circumradius():
    assert_array_almost_equal(
        np.sqrt(0.5),
        circumradius(np.array([0, 2, 0]), np.array([2, 0, 0]), np.array([0, 0, 0])),
    )


def test_vec2vec_rotmat():
    a = np.array([1, 0, 0])
    for b in np.array([[0, 0, 1], [-1, 0, 0], [1, 0, 0]]):
        R = vec2vec_rotmat(a, b)
        assert_array_almost_equal(np.dot(R, a), b)

    # These vectors are not unit norm
    c = np.array([0.33950729, 0.92041729, 0.1938216])
    d = np.array([0.40604787, 0.97518325, 0.2057731])
    R1 = vec2vec_rotmat(c, d)

    c_norm = c / np.linalg.norm(c)
    d_norm = d / np.linalg.norm(d)
    R2 = vec2vec_rotmat(c_norm, d_norm)

    assert_array_almost_equal(R1, R2, decimal=1)
    assert_array_almost_equal(np.diag(R1), np.diag(R2), decimal=3)

    # we are catching collinear vectors
    # but in the case where they are not
    # exactly collinear and slightly different
    # the cosine can be larger than 1 or smaller than
    # -1 and therefore we have to catch that issue
    e = np.array([1.0001, 0, 0])
    f = np.array([1.001, 0.01, 0])
    R3 = vec2vec_rotmat(e, f)

    g = np.array([1.001, 0.0, 0])
    R4 = vec2vec_rotmat(e, g)

    assert_array_almost_equal(R3, R4, decimal=1)

    assert_array_almost_equal(np.diag(R3), np.diag(R4), decimal=3)


def test_compose_transformations():
    A = np.eye(4)
    A[0, -1] = 10

    B = np.eye(4)
    B[0, -1] = -20

    C = np.eye(4)
    C[0, -1] = 10

    CBA = compose_transformations(A, B, C)

    assert_array_equal(CBA, np.eye(4))

    assert_raises(ValueError, compose_transformations, A)


@set_random_number_generator()
def test_compose_decompose_matrix(rng=None):
    for translate in permutations(40 * rng.random(3), 3):
        for angles in permutations(np.deg2rad(90 * rng.random(3)), 3):
            for shears in permutations(3 * rng.random(3), 3):
                for scale in permutations(3 * rng.random(3), 3):
                    mat = compose_matrix(
                        translate=translate, angles=angles, shear=shears, scale=scale
                    )
                    sc, sh, ang, trans, _ = decompose_matrix(mat)

                    assert_array_almost_equal(translate, trans)
                    assert_array_almost_equal(angles, ang)

                    assert_array_almost_equal(shears, sh)
                    assert_array_almost_equal(scale, sc)


def test_perpendicular_directions():
    num = 35

    vectors_v = np.zeros((4, 3))

    for v in range(4):
        theta = random.uniform(0, np.pi)
        phi = random.uniform(0, 2 * np.pi)
        vectors_v[v] = sphere2cart(1.0, theta, phi)
    vectors_v[3] = [1, 0, 0]

    for vector_v in vectors_v:
        pd = perpendicular_directions(vector_v, num=num, half=False)

        # see if length of pd is equal to the number of intended samples
        assert_equal(num, len(pd))

        # check if all directions are perpendicular to vector v
        for d in pd:
            cos_angle = np.dot(d, vector_v)
            assert_almost_equal(cos_angle, 0)

        # check if directions are sampled by multiples of 2*pi / num
        delta_a = 2.0 * np.pi / num
        for d in pd[1:]:
            angle = np.arccos(np.dot(pd[0], d))
            rest = angle % delta_a
            if rest > delta_a * 0.99:  # To correct cases of negative error
                rest = rest - delta_a
            assert_almost_equal(rest, 0)


def _rotation_from_angles(r):
    R = np.array(
        [[1, 0, 0], [0, np.cos(r[0]), np.sin(r[0])], [0, -np.sin(r[0]), np.cos(r[0])]]
    )

    R = np.dot(
        R,
        np.array(
            [
                [np.cos(r[1]), 0, np.sin(r[1])],
                [0, 1, 0],
                [-np.sin(r[1]), 0, np.cos(r[1])],
            ]
        ),
    )

    R = np.dot(
        R,
        np.array(
            [
                [np.cos(r[2]), np.sin(r[2]), 0],
                [-np.sin(r[2]), np.cos(r[2]), 0],
                [0, 0, 1],
            ]
        ),
    )
    R = np.linalg.inv(R)
    return R


@set_random_number_generator()
def test_dist_to_corner(rng=None):
    affine = np.eye(4)
    # Calculate the distance with the pythagorean theorem:
    pythagoras = np.sqrt(np.sum((np.diag(affine)[:-1] / 2) ** 2))
    # Compare to calculation with this function:
    assert_array_almost_equal(dist_to_corner(affine), pythagoras)
    # Apply a rotation to the matrix, just to demonstrate the calculation is
    # robust to that:
    R = _rotation_from_angles(rng.random(3) * np.pi)
    new_aff = np.vstack([np.dot(R, affine[:3, :]), [0, 0, 0, 1]])
    assert_array_almost_equal(dist_to_corner(new_aff), pythagoras)


def test_is_hemispherical():
    # Smoke test the ValueError for non-3D vectors
    assert_raises(ValueError, is_hemispherical, np.array([[1, 2, 3, 4], [5, 6, 7, 8]]))

    # Test on hemispherical input
    xyz = random_uniform_on_sphere(n=100, coords="xyz")
    xyz = xyz[xyz[:, 2] > 0]
    assert_equal(is_hemispherical(xyz)[0], True)

    # Test on spherical input
    xyz = random_uniform_on_sphere(n=100, coords="xyz")
    assert_equal(is_hemispherical(xyz)[0], False)

    # Smoke test the ValueError for non unit-vectors
    assert_raises(ValueError, is_hemispherical, xyz * 2.0)


@set_random_number_generator(7)
def test_tangent_frames(rng=None):
    dirs = rng.normal(size=(4, 5, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs[0, 0] = [0.0, 0.0, 1.0]
    frames = tangent_frames(dirs)
    assert frames.shape == (4, 5, 2, 3)
    basis = np.concatenate([dirs[..., None, :], frames], axis=-2)
    gram = np.einsum("...ia,...ja->...ij", basis, basis)
    assert_array_almost_equal(gram, np.broadcast_to(np.eye(3), gram.shape))
    assert_array_equal(tangent_frames(np.zeros(3))[0], 0.0)


def test_tangent_retract():
    z = np.array([0.0, 0.0, 1.0])
    frames = tangent_frames(z)
    moved = tangent_retract(z, frames, np.array([1.0, 0.0]))
    assert_almost_equal(np.linalg.norm(moved), 1.0)
    assert_almost_equal(np.degrees(np.arccos(moved @ z)), 45.0)
    assert_almost_equal(moved @ frames[1], 0.0)
    assert_array_equal(tangent_retract(np.zeros(3), np.zeros((2, 3)), np.zeros(2)), 0)


def test_clamp_axes_to_cone():
    center = np.array([[0.0, 0.0, 1.0]] * 3)
    angle = np.radians([10.0, 40.0, 170.0])
    axes = np.stack([np.sin(angle), np.zeros(3), np.cos(angle)], axis=-1)
    clamped = clamp_axes_to_cone(axes, center, np.radians(25.0))
    angles = np.degrees(np.arccos(np.sum(clamped * center, axis=-1)))
    # 170 degrees is the axis 10 degrees from the center, sign flipped.
    assert_array_almost_equal(angles, [10.0, 25.0, 10.0])
    assert_array_almost_equal(clamped[2], -axes[2])
    assert_array_almost_equal(clamped[1, 1], 0.0)
