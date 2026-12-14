"""Tests for FORCE simulation module."""

import numpy as np
from numpy.polynomial import chebyshev
import pytest

from dipy.sims._force_core import (
    FiberSignalTable,
    generate_single_fiber,
    set_diffusivity_ranges,
)
from dipy.sims.force import (
    DEFAULT_FORCE_SEED,
    DEFAULT_NUM_ODI_VALUES,
    DEFAULT_ODI_RANGE,
    dispersion_lut,
    fiber_signal_table,
    get_default_diffusivity_config,
    init_worker,
    resolve_num_odi_values,
    smallest_shell_bval,
    validate_diffusivity_config,
)
from dipy.sims.voxel import all_tensor_evecs
from dipy.testing.decorators import set_random_number_generator


def test_init_worker_base_seed_deprecated():
    """The removed base_seed argument remains available during deprecation."""
    import random

    numpy_state = np.random.get_state()
    random_state = random.getstate()
    try:
        with pytest.warns(DeprecationWarning, match='"base_seed" was deprecated'):
            init_worker(base_seed=42)
    finally:
        np.random.set_state(numpy_state)
        random.setstate(random_state)


def test_dispersion_lut_structure():
    """Test dispersion_lut returns correct structure."""
    sphere = np.random.randn(10, 3)
    sphere = sphere / np.linalg.norm(sphere, axis=1, keepdims=True)
    odi_list = np.array([0.1, 0.2, 0.3])

    result = dispersion_lut(sphere, odi_list)

    assert isinstance(result, dict)
    assert len(result) == 10
    for i in range(10):
        assert i in result
        assert isinstance(result[i], dict)
        for odi in odi_list:
            assert odi in result[i]


@pytest.mark.parametrize("b_max", [3000.0, 10000.0])
@set_random_number_generator(3)
def test_fiber_signal_table_matches_tensor_sum(b_max, rng=None):
    """Series reproduce stick and zeppelin sums over the dispersed ODF."""
    sphere = rng.normal(size=(40, 3))
    sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
    odi_list = np.array([0.01, 0.1, 0.3])
    lut = dispersion_lut(sphere, odi_list)
    odfs = np.array(
        [[lut[i][o] / np.sum(lut[i][o]) for o in odi_list] for i in range(40)]
    )
    bvals = np.r_[0.0, np.linspace(500.0, b_max, 20)]
    bvecs = rng.normal(size=(21, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1, keepdims=True)
    d_range = (-0.5e-3, 3e-3)

    coef = fiber_signal_table(bvals, bvecs, sphere, odfs, d_range)

    def series(i, j, d):
        x = (2 * d - sum(d_range)) / (d_range[1] - d_range[0])
        return chebyshev.chebval(x, coef[i, j].T)

    # (direction, ODI index, d_par, d_perp); the last has d_perp > d_par.
    cases = [(0, 0, 3e-3, 0.3e-3), (7, 1, 2e-3, 1.5e-3), (31, 2, 2.4e-3, 2.9e-3)]
    for i, j, d_par, d_perp in cases:
        stick = np.zeros(len(bvals))
        zeppelin = np.zeros(len(bvals))
        for n, v in enumerate(sphere):
            R = all_tensor_evecs(v)
            D = R @ np.diag([d_par, d_perp, d_perp]) @ R.T
            stick += odfs[i, j, n] * np.exp(-bvals * d_par * (bvecs @ v) ** 2)
            zeppelin += odfs[i, j, n] * np.exp(
                -bvals * np.einsum("mi,ij,mj->m", bvecs, D, bvecs)
            )
        np.testing.assert_allclose(series(i, j, d_par), stick, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            np.exp(-bvals * d_perp) * series(i, j, d_par - d_perp),
            zeppelin,
            rtol=0,
            atol=1e-9,
        )


@pytest.mark.parametrize(
    "change, match",
    [
        ({"bvals": np.array([0.0, np.nan])}, "bvals must be finite"),
        ({"bvecs": np.array([[1.0, 0, 0], [np.inf, 0, 0]])}, "bvecs must be finite"),
        ({"d_range": (0.0, np.inf)}, "d_range must be finite and increasing"),
        ({"d_range": (3e-3, 1e-3)}, "d_range must be finite and increasing"),
        ({"atol": np.nan}, "atol must be finite and positive"),
        ({"max_degree": np.inf}, "max_degree must be an integer >= 16"),
        ({"max_degree": 8}, "max_degree must be an integer >= 16"),
    ],
)
def test_fiber_signal_table_rejects_invalid_input(change, match):
    """Invalid inputs raise instead of looping or returning NaN coefficients."""
    sphere = np.eye(3)
    kwargs = {
        "bvals": np.array([0.0, 1000.0]),
        "bvecs": np.array([[1.0, 0, 0], [0, 1.0, 0]]),
        "sphere_vertices": sphere,
        "odfs": np.full((3, 1, 3), 1 / 3),
        "d_range": (0.0, 3e-3),
    }
    kwargs.update(change)
    options = {k: kwargs.pop(k) for k in ("atol", "max_degree") if k in kwargs}
    with pytest.raises(ValueError, match=match):
        fiber_signal_table(*kwargs.values(), **options)


@set_random_number_generator(5)
def test_single_fiber_signal_matches_tensor_sum_non_unit_bvecs(rng=None):
    """Tabulated fiber signal equals the multi-tensor sum it replaces.

    Gradient directions from files are rarely unit length; the zeppelin must
    still match ``g^T D g``.
    """
    sphere = rng.normal(size=(40, 3))
    sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
    odi_list = np.array([0.01, 0.1, 0.3])
    lut = dispersion_lut(sphere, odi_list)
    odfs = np.array(
        [[lut[i][o] / np.sum(lut[i][o]) for o in odi_list] for i in range(40)]
    )
    bvals = np.r_[0.0, np.linspace(500.0, 3000.0, 20)]
    bvecs = rng.normal(size=(21, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1, keepdims=True)
    bvecs *= 1 + rng.uniform(-2e-5, 2e-5, size=(21, 1))
    bvecs[0] = 0
    d_range = (0.0, 3e-3)
    table = FiberSignalTable(
        fiber_signal_table(bvals, bvecs, sphere, odfs, d_range),
        odfs,
        bvals,
        bvecs,
        *d_range,
    )

    state = np.random.get_state()
    try:
        set_diffusivity_ranges()
        for seed in range(5):
            np.random.seed(seed)
            signal = generate_single_fiber(sphere, table, odi_list, False)[0]
            # Replay the generator's draws in order.
            np.random.seed(seed)
            f_in = np.random.uniform(0.6, 0.9)
            d_par = np.random.uniform(2.0e-3, 3.0e-3)
            d_perp = np.random.uniform(0.3e-3, 1.5e-3)
            idx = np.random.randint(0, 40)
            odi_idx = np.random.choice(len(odi_list))
            expected = np.zeros(len(bvals))
            compartments = (((d_par, 0, 0), f_in), ((d_par, d_perp, d_perp), 1 - f_in))
            for n, v in enumerate(sphere):
                R = all_tensor_evecs(v)
                for evals, frac in compartments:
                    D = R @ np.diag(evals) @ R.T
                    quad = np.einsum("mi,ij,mj->m", bvecs, D, bvecs)
                    expected += frac * odfs[idx, odi_idx, n] * np.exp(-bvals * quad)
            np.testing.assert_allclose(signal, 100 * expected, rtol=0, atol=1e-7)
    finally:
        np.random.set_state(state)


def test_validate_diffusivity_config_valid():
    """Test validation of valid diffusivity config."""
    config = get_default_diffusivity_config()
    assert validate_diffusivity_config(config) is True


def test_validate_diffusivity_config_missing_key():
    """Test validation fails for missing keys."""
    config = {"wm_d_par_range": (2e-3, 3e-3)}
    with pytest.raises(ValueError, match="Missing required key"):
        validate_diffusivity_config(config)


def test_validate_diffusivity_config_invalid_range():
    """Test validation fails for invalid range."""
    config = get_default_diffusivity_config()
    config["wm_d_par_range"] = (3e-3, 2e-3)  # min > max
    with pytest.raises(ValueError, match="min must be <= max"):
        validate_diffusivity_config(config)


def test_get_default_diffusivity_config():
    """Test default config has all required keys."""
    config = get_default_diffusivity_config()

    assert "wm_d_par_range" in config
    assert "wm_d_perp_range" in config
    assert "gm_d_iso_range" in config
    assert "csf_d" in config

    # Check reasonable values
    assert config["csf_d"] > 0
    assert config["wm_d_par_range"][0] > 0
    assert config["wm_d_par_range"][1] >= config["wm_d_par_range"][0]


def test_smallest_shell_bval():
    """Test smallest shell b-value finding for n=1 (default)."""
    bvals = np.array([0, 0, 1000, 1000, 2000, 2000, 3000])

    min_shell, mask = smallest_shell_bval(bvals)

    assert len(min_shell) == 1
    assert min_shell[0] == 1000
    assert mask.sum() == 2
    assert mask[2] and mask[3]
    # Other shells must NOT be in the mask
    assert not mask[4] and not mask[5] and not mask[6]


def test_smallest_shell_bval_n2():
    """Test smallest_shell_bval returns two smallest shells with n=2."""
    bvals = np.array([0, 0, 1000, 1000, 2000, 2000, 3000, 3000])

    min_shells, mask = smallest_shell_bval(bvals, n=2)

    assert len(min_shells) == 2
    assert min_shells[0] == 1000
    assert min_shells[1] == 2000
    # b0s excluded from shell mask
    assert not mask[0] and not mask[1]
    # Both shells selected
    assert mask[2] and mask[3]  # b=1000
    assert mask[4] and mask[5]  # b=2000
    # Largest shell excluded
    assert not mask[6] and not mask[7]


def test_smallest_shell_bval_n_too_large():
    """Test smallest_shell_bval raises when n exceeds available shells."""
    bvals = np.array([0, 1000, 2000])
    with pytest.raises(ValueError, match="unique shells found"):
        smallest_shell_bval(bvals, n=3)


def test_smallest_shell_bval_no_nonzero():
    """Test smallest_shell_bval raises for all-zero bvals."""
    bvals = np.array([0, 0, 10, 20, 30])  # all below threshold
    with pytest.raises(ValueError, match="No non-b0 volumes"):
        smallest_shell_bval(bvals)


def test_save_load_force_simulations(tmp_path):
    """Test saving and loading FORCE simulations."""
    from dipy.sims.force import load_force_simulations, save_force_simulations

    # Create test simulations
    test_sims = {
        "signals": np.random.randn(10, 100).astype(np.float32),
        "labels": np.random.randint(0, 2, (10, 50)).astype(np.uint8),
        "fa": np.random.rand(10).astype(np.float32),
    }

    output_path = tmp_path / "test_sims.npz"
    save_force_simulations(test_sims, str(output_path))

    # Load and verify
    loaded = load_force_simulations(str(output_path))

    assert set(loaded.keys()) == set(test_sims.keys())
    for key in test_sims:
        np.testing.assert_array_equal(loaded[key], test_sims[key])


def _make_gtab(shells):
    """Build a minimal GradientTable with 6 isotropic directions per shell.

    Parameters
    ----------
    shells : list of int
        Non-zero b-values (one shell per entry). Two b0 volumes are prepended.
    """
    from dipy.core.gradients import gradient_table

    # 6 directions on a hemisphere (roughly isotropic)
    dirs = np.array(
        [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ],
        dtype=float,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    bvals = [0, 0]
    bvecs = [[0, 0, 0], [0, 0, 0]]
    for b in shells:
        bvals.extend([b] * 6)
        bvecs.extend(dirs.tolist())

    return gradient_table(np.array(bvals, dtype=float), bvecs=np.array(bvecs))


def test_generate_force_simulations_compute_dti():
    """generate_force_simulations with compute_dti=True returns FA/MD/RD."""
    from dipy.sims.force import generate_force_simulations

    gtab = _make_gtab([1000])
    sims = generate_force_simulations(
        gtab,
        num_simulations=20,
        batch_size=20,
        num_cpus=1,
        compute_dti=True,
        compute_dki=False,
        verbose=False,
    )

    for key in ("fa", "md", "rd"):
        assert key in sims, f"Key '{key}' missing from simulations"
        arr = sims[key]
        assert arr.shape == (20,), f"Expected shape (20,) for '{key}', got {arr.shape}"
        assert np.any(arr != 0), f"'{key}' is all-zeros – DTI fitting appears skipped"

    # DKI keys must NOT be present
    for key in ("ak", "rk", "mk", "kfa"):
        assert key not in sims, f"DKI key '{key}' should be absent"


def test_generate_force_simulations_compute_dki():
    """generate_force_simulations with compute_dki=True returns AK/RK/MK/KFA."""
    from dipy.sims.force import generate_force_simulations

    # DKI requires at least 2 non-zero shells
    gtab = _make_gtab([1000, 2000])
    sims = generate_force_simulations(
        gtab,
        num_simulations=20,
        batch_size=20,
        num_cpus=1,
        compute_dti=True,
        compute_dki=True,
        verbose=False,
    )

    dki_keys = ("ak", "rk", "mk", "kfa")
    for key in dki_keys:
        assert key in sims, f"Key '{key}' missing from simulations"
        arr = sims[key]
        assert arr.shape == (20,), f"Expected shape (20,) for '{key}', got {arr.shape}"
        assert np.any(arr != 0), f"'{key}' is all-zeros – DKI fitting appears skipped"

    # DTI keys also present when compute_dti=True
    for key in ("fa", "md", "rd"):
        assert key in sims, f"DTI key '{key}' missing"


def test_generate_force_simulations_no_dti_no_dki():
    """generate_force_simulations with both flags False omits metric keys."""
    from dipy.sims.force import generate_force_simulations

    gtab = _make_gtab([1000])
    sims = generate_force_simulations(
        gtab,
        num_simulations=10,
        batch_size=10,
        num_cpus=1,
        compute_dti=False,
        compute_dki=False,
        verbose=False,
    )

    for key in ("fa", "md", "rd", "ak", "rk", "mk", "kfa"):
        if key in ("fa", "md", "rd"):
            # These keys exist but should be all zeros (initialised to zeros,
            # never filled when compute_dti=False)
            assert key in sims
            assert np.all(sims[key] == 0), f"'{key}' should be zero when DTI disabled"
        else:
            assert key not in sims, f"DKI key '{key}' should be absent"


@pytest.mark.parametrize(
    "tortuosity, diffusivity_config, expected",
    [
        # f_in >= 0.6 caps the tortuous d_perp at d_par / 4.
        (True, None, (1.5e-3, 3.0e-3)),
        # d_perp is drawn independently: d_par_min - d_perp_max.
        (False, None, (0.5e-3, 3.0e-3)),
        (
            False,
            {
                "wm_d_par_range": (1.5e-3, 2.5e-3),
                "wm_d_perp_range": (0.2e-3, 0.8e-3),
                "gm_d_iso_range": (0.7e-3, 1.2e-3),
                "csf_d": 3.0e-3,
            },
            (0.7e-3, 2.5e-3),
        ),
    ],
)
def test_generate_force_simulations_table_range(
    tortuosity, diffusivity_config, expected, monkeypatch
):
    """The table spans every d_par and d_par - d_perp the simulator draws."""
    from dipy.sims import force

    ranges = []

    def record_range(bvals, bvecs, sphere_vertices, odfs, d_range, **kwargs):
        ranges.append(d_range)
        return fiber_signal_table(
            bvals, bvecs, sphere_vertices, odfs, d_range, **kwargs
        )

    monkeypatch.setattr(force, "fiber_signal_table", record_range)
    force.generate_force_simulations(
        _make_gtab([1000]),
        num_simulations=20,
        batch_size=20,
        num_cpus=1,
        tortuosity=tortuosity,
        diffusivity_config=diffusivity_config,
        compute_dti=False,
        verbose=False,
    )

    assert len(ranges) == 1
    np.testing.assert_allclose(ranges[0], expected, rtol=1e-12)


def test_resolve_num_odi_values_autoscale():
    """None autoscales the ODI grid to keep sampling density constant."""
    # Default range resolves to the historical fixed grid (backward compatible).
    assert (
        resolve_num_odi_values(DEFAULT_ODI_RANGE, num_odi_values=None)
        == DEFAULT_NUM_ODI_VALUES
    )

    # Doubling the span roughly doubles the number of grid points.
    assert resolve_num_odi_values((0.01, 0.6), num_odi_values=None) == 19

    # Narrower span -> fewer points; wider -> more.
    n_narrow = resolve_num_odi_values((0.05, 0.15), num_odi_values=None)
    n_wide = resolve_num_odi_values((0.01, 0.9), num_odi_values=None)
    assert n_narrow < DEFAULT_NUM_ODI_VALUES < n_wide

    # A degenerate (zero-width) range still yields a valid grid (>= 2).
    assert resolve_num_odi_values((0.2, 0.2), num_odi_values=None) == 2


def test_resolve_num_odi_values_explicit_and_invalid():
    """An explicit count is passed through; counts < 2 are rejected."""
    # Explicit value is honored regardless of the range.
    assert resolve_num_odi_values((0.01, 0.9), num_odi_values=7) == 7
    assert resolve_num_odi_values(DEFAULT_ODI_RANGE, num_odi_values=3) == 3

    for bad in (1, 0, -5):
        with pytest.raises(ValueError, match="must be >= 2"):
            resolve_num_odi_values(DEFAULT_ODI_RANGE, num_odi_values=bad)


def test_generate_force_simulations_honors_odi_grid():
    """A resolve error for num_odi_values < 2 propagates through generation."""
    from dipy.sims.force import generate_force_simulations

    gtab = _make_gtab([1000])
    with pytest.raises(ValueError, match="must be >= 2"):
        generate_force_simulations(
            gtab,
            num_simulations=10,
            batch_size=10,
            num_cpus=1,
            num_odi_values=1,
            verbose=False,
        )


def _library_crossing_angles(sims, num_fibers):
    """Antipodal-symmetric angles between the labelled fibers of *num_fibers* voxels."""
    from dipy.data import default_sphere

    vertices = default_sphere.vertices
    angles = []
    for labels in sims["labels"][sims["num_fibers"] == num_fibers]:
        dirs = vertices[np.flatnonzero(labels == 1)]
        for i in range(len(dirs)):
            for j in range(i + 1, len(dirs)):
                cos = np.clip(np.dot(dirs[i], dirs[j]), -1.0, 1.0)
                angles.append(np.rad2deg(np.arccos(abs(cos))))
    return np.asarray(angles)


def test_generate_force_simulations_default_min_crossing_angles():
    """By default the library holds no crossing below 30 (two) or 60 (three) degrees."""
    from dipy.sims.force import generate_force_simulations

    gtab = _make_gtab([1000, 2000])
    sims = generate_force_simulations(
        gtab, num_simulations=300, batch_size=100, num_cpus=1, verbose=False
    )

    two = _library_crossing_angles(sims, 2)
    three = _library_crossing_angles(sims, 3)
    assert two.size and three.size
    assert two.min() >= 30.0
    assert three.min() >= 60.0


def test_generate_force_simulations_relaxed_min_crossing_angles():
    """Lowering the limits lets shallow crossings into the library."""
    from dipy.sims.force import generate_force_simulations

    gtab = _make_gtab([1000, 2000])
    sims = generate_force_simulations(
        gtab,
        num_simulations=300,
        batch_size=100,
        num_cpus=1,
        two_fiber_min_angle=0.0,
        three_fiber_min_angle=0.0,
        verbose=False,
    )

    two = _library_crossing_angles(sims, 2)
    three = _library_crossing_angles(sims, 3)
    assert two.size and three.size
    assert two.min() < 30.0
    assert three.min() < 60.0


def test_generate_force_simulations_seed_reproducible():
    """Identical seeds reproduce the library; different seeds do not."""
    from dipy.sims.force import generate_force_simulations

    gtab = _make_gtab([1000])
    kwargs = {
        "num_simulations": 40,
        "batch_size": 10,
        "num_cpus": 1,
        "compute_dti": False,
        "verbose": False,
    }

    sims_a = generate_force_simulations(gtab, seed=42, **kwargs)
    sims_b = generate_force_simulations(gtab, seed=42, **kwargs)
    for key in ("signals", "labels", "num_fibers", "wm_fraction", "nd"):
        np.testing.assert_array_equal(sims_a[key], sims_b[key])

    # The default seed is applied when none is given, so two default runs
    # are also identical.
    sims_c = generate_force_simulations(gtab, **kwargs)
    sims_d = generate_force_simulations(gtab, **kwargs)
    np.testing.assert_array_equal(sims_c["signals"], sims_d["signals"])

    # A different seed yields a different library.
    sims_e = generate_force_simulations(gtab, seed=43, **kwargs)
    assert not np.array_equal(sims_a["signals"], sims_e["signals"])

    # seed=None draws fresh entropy on every run.
    sims_f = generate_force_simulations(gtab, seed=None, **kwargs)
    sims_g = generate_force_simulations(gtab, seed=None, **kwargs)
    assert not np.array_equal(sims_f["signals"], sims_g["signals"])


@pytest.mark.parametrize("seed", [DEFAULT_FORCE_SEED, None])
def test_generate_force_simulations_preserves_numpy_rng_state(seed):
    """Serial generation does not alter the caller's global NumPy RNG."""
    from dipy.sims.force import generate_force_simulations

    state = np.random.get_state()
    try:
        np.random.seed(1234)
        expected = np.random.random(5)
        np.random.seed(1234)

        generate_force_simulations(
            _make_gtab([1000]),
            num_simulations=10,
            batch_size=10,
            num_cpus=1,
            seed=seed,
            compute_dti=False,
            verbose=False,
        )

        np.testing.assert_array_equal(np.random.random(5), expected)
    finally:
        np.random.set_state(state)


def test_seeded_serial_generation_skips_worker_initialization(monkeypatch):
    """A deterministic batch seed makes worker initialization unnecessary."""
    from dipy.sims.force import generate_force_simulations

    def fail_if_called():
        pytest.fail("init_worker should not run for seeded serial generation")

    monkeypatch.setattr("dipy.sims.force.init_worker", fail_if_called)
    generate_force_simulations(
        _make_gtab([1000]),
        num_simulations=10,
        batch_size=10,
        num_cpus=1,
        seed=42,
        compute_dti=False,
        verbose=False,
    )


def test_generate_force_simulations_seed_independent_of_num_cpus():
    """The same seed gives the same library for any worker count."""
    from dipy.sims.force import generate_force_simulations

    gtab = _make_gtab([1000])
    kwargs = {
        "num_simulations": 40,
        "batch_size": 10,
        "seed": 42,
        "compute_dti": False,
        "verbose": False,
    }

    serial = generate_force_simulations(gtab, num_cpus=1, **kwargs)
    parallel = generate_force_simulations(gtab, num_cpus=2, **kwargs)
    for key in ("signals", "labels", "num_fibers", "wm_fraction", "nd"):
        np.testing.assert_array_equal(serial[key], parallel[key])


def test_generate_force_simulations_batches_draw_distinct_streams():
    """Each batch draws from its own stream, so batches are not clones."""
    from dipy.sims.force import generate_force_simulations

    gtab = _make_gtab([1000])
    sims = generate_force_simulations(
        gtab,
        num_simulations=40,
        batch_size=10,
        num_cpus=1,
        compute_dti=False,
        verbose=False,
    )

    batches = sims["signals"].reshape(4, 10, -1)
    for i in range(len(batches)):
        for j in range(i + 1, len(batches)):
            assert not np.array_equal(batches[i], batches[j]), (
                f"Batches {i} and {j} are identical – the same seed was "
                "propagated to every batch"
            )


@pytest.mark.parametrize(
    "kwargs",
    [{"two_fiber_min_angle": 90.0}, {"three_fiber_min_angle": -1.0}],
)
def test_generate_force_simulations_invalid_min_crossing_angle(kwargs):
    """Angles outside [0, 90) degrees are rejected."""
    from dipy.sims.force import generate_force_simulations

    gtab = _make_gtab([1000])
    with pytest.raises(ValueError, match="must be in .0, 90. degrees"):
        generate_force_simulations(
            gtab, num_simulations=10, batch_size=10, num_cpus=1, verbose=False, **kwargs
        )
