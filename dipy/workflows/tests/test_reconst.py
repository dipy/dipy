import json
import logging
import re
import warnings

import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest

from dipy.core.gradients import gradient_table
from dipy.data import default_sphere, get_fnames
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti, load_nifti_data, save_nifti
from dipy.io.peaks import load_pam
from dipy.reconst.shm import descoteaux07_legacy_msg, sph_harm_ind_list
from dipy.sims.force import (
    DEFAULT_FORCE_SEED,
    DEFAULT_NUM_ODI_VALUES,
    DEFAULT_ODI_RANGE,
    get_default_diffusivity_config,
)
from dipy.sims.voxel import multi_tensor
from dipy.testing.decorators import set_random_number_generator
from dipy.utils.optpkg import optional_package
from dipy.workflows.reconst import (
    ReconstCSDFlow,
    ReconstForceFlow,
    ReconstForecastFlow,
    ReconstGQIFlow,
    ReconstOdffpFlow,
    ReconstPowermapFlow,
    ReconstQBallBaseFlow,
    ReconstRUMBAFlow,
    ReconstSFMFlow,
)

_, has_sklearn, _ = optional_package("sklearn")
_, has_ray, _ = optional_package("ray")
logging.getLogger().setLevel(logging.INFO)


def simulate_multitensor_data(gtab):
    dwi = np.zeros((2, 2, 2, len(gtab.bvals)))
    # Diffusion of tissue and water compartments are constant for all voxel
    mevals = np.array([[0.0017, 0.0003, 0.0003], [0.003, 0.003, 0.003]])
    # volume fractions
    GTF = np.array([[[0.06, 0.71], [0.33, 0.91]], [[0.0, 0.0], [0.0, 0.0]]])
    for i in range(2):
        for j in range(2):
            gtf = GTF[0, i, j]
            S, p = multi_tensor(
                gtab,
                mevals,
                S0=100,
                angles=[(90, 0), (90, 0)],
                fractions=[(1 - gtf) * 100, gtf * 100],
                snr=None,
            )
            dwi[0, i, j] = S
    return dwi


def test_reconst_rumba(tmp_path):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=descoteaux07_legacy_msg,
            category=PendingDeprecationWarning,
        )
        reconst_flow_core(tmp_path, ReconstRUMBAFlow, n_iter=2)


@pytest.mark.skipif(not has_sklearn, reason="Requires sklearn")
def test_reconst_sfm(tmp_path):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=descoteaux07_legacy_msg,
            category=PendingDeprecationWarning,
        )
        reconst_flow_core(tmp_path, ReconstSFMFlow)


def test_reconst_gqi(tmp_path):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=descoteaux07_legacy_msg,
            category=PendingDeprecationWarning,
        )
        reconst_flow_core(tmp_path, ReconstGQIFlow)


def test_reconst_forecast(tmp_path):
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=descoteaux07_legacy_msg,
            category=PendingDeprecationWarning,
        )
        reconst_flow_core(tmp_path, ReconstForecastFlow, use_multishell_data=True)


@pytest.mark.parametrize("flow", [ReconstGQIFlow, ReconstCSDFlow, ReconstQBallBaseFlow])
def test_reconst_default_sh_coeffs(tmp_path, flow):
    """The SH coefficients are written by default, tagged as ODF SH."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    volume = volume[:5, :5, :5]
    data_path = tmp_path / "tmp_data.nii.gz"
    save_nifti(data_path, volume, affine)
    mask_path = tmp_path / "tmp_mask.nii.gz"
    save_nifti(mask_path, np.ones(volume.shape[:3], dtype=np.uint8), affine)

    reconst_flow = flow()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=descoteaux07_legacy_msg,
            category=PendingDeprecationWarning,
        )
        reconst_flow.run(data_path, bval_path, bvec_path, mask_path, out_dir=tmp_path)

    sh_img = nib.load(tmp_path / "shm.nii.gz")
    npt.assert_equal(sh_img.header["intent_name"], b"dipy_odf_sh")
    pam = load_pam(tmp_path / "peaks.pam5")
    npt.assert_allclose(sh_img.get_fdata(), pam.shm_coeff, atol=1e-6)
    assert not (tmp_path / "peaks_dirs.nii.gz").exists()


def reconst_flow_core(tmp_path, flow, *, use_multishell_data=None, **kwargs):
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    if use_multishell_data:
        bvals, bvecs = read_bvals_bvecs(bval_path, bvec_path)

        # FW model requires multishell data
        bvals_2s = np.concatenate((bvals, bvals * 1.5), axis=0)
        bvecs_2s = np.concatenate((bvecs, bvecs), axis=0)
        gtab_2s = gradient_table(bvals_2s, bvecs=bvecs_2s)
        bval_path = tmp_path / bval_path.name
        bvec_path = tmp_path / bvec_path.name
        np.savetxt(bval_path, bvals_2s)
        np.savetxt(bvec_path, bvecs_2s)

        volume = simulate_multitensor_data(gtab_2s)
        data_path = tmp_path / "dwi.nii.gz"
        mask = np.ones_like(volume[..., 0], dtype=bool)
        mask_path = tmp_path / "mask.nii.gz"
        save_nifti(mask_path, mask.astype(np.int32), np.eye(4))
        save_nifti(data_path, volume, np.eye(4))
    else:
        volume, affine = load_nifti(data_path)
        volume = volume[:5, :5, :5]
        data_path = tmp_path / "tmp_data.nii.gz"
        save_nifti(data_path, volume, affine)
        mask = np.ones_like(volume[:, :, :, 0])
        mask_path = tmp_path / "tmp_mask.nii.gz"
        save_nifti(mask_path, mask.astype(np.uint8), affine)

    reconst_flow = flow()
    for sh_order_max in [8]:
        reconst_flow.run(
            data_path,
            bval_path,
            bvec_path,
            mask_path,
            sh_order_max=sh_order_max,
            out_dir=tmp_path,
            extract_pam_values=True,
            **kwargs,
        )

        gfa_path = reconst_flow.last_generated_outputs["out_gfa"]
        gfa_data = load_nifti_data(gfa_path)
        npt.assert_equal(gfa_data.shape, volume.shape[:-1])

        peaks_dir_path = reconst_flow.last_generated_outputs["out_peaks_dir"]
        peaks_dir_data = load_nifti_data(peaks_dir_path)
        npt.assert_equal(peaks_dir_data.shape[-1], 15)
        npt.assert_equal(peaks_dir_data.shape[:-1], volume.shape[:-1])

        peaks_idx_path = reconst_flow.last_generated_outputs["out_peaks_indices"]
        peaks_idx_data = load_nifti_data(peaks_idx_path)
        npt.assert_equal(peaks_idx_data.shape[-1], 5)
        npt.assert_equal(peaks_idx_data.shape[:-1], volume.shape[:-1])

        peaks_vals_path = reconst_flow.last_generated_outputs["out_peaks_values"]
        peaks_vals_data = load_nifti_data(peaks_vals_path)
        npt.assert_equal(peaks_vals_data.shape[-1], 5)
        npt.assert_equal(peaks_vals_data.shape[:-1], volume.shape[:-1])

        shm_path = reconst_flow.last_generated_outputs["out_shm"]
        shm_data = load_nifti_data(shm_path)
        npt.assert_equal(nib.load(shm_path).header["intent_name"], b"dipy_odf_sh")
        # Test that the number of coefficients is what you would expect
        # given the order of the sh basis:
        npt.assert_equal(
            shm_data.shape[-1], sph_harm_ind_list(sh_order_max)[0].shape[0]
        )
        npt.assert_equal(shm_data.shape[:-1], volume.shape[:-1])

        pam = load_pam(reconst_flow.last_generated_outputs["out_pam"])
        npt.assert_allclose(pam.peak_dirs.reshape(peaks_dir_data.shape), peaks_dir_data)

        npt.assert_allclose(pam.peak_values, peaks_vals_data)
        npt.assert_allclose(pam.peak_indices, peaks_idx_data)
        npt.assert_allclose(pam.shm_coeff, shm_data, atol=1e-7)
        npt.assert_allclose(pam.gfa, gfa_data)


def test_reconst_powermap_basic(tmp_path):
    """Test ReconstPowermapFlow basic functionality and parameter variations."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*descoteaux07 SH basis.*",
            category=PendingDeprecationWarning,
        )

        data_path, bval_path, bvec_path = get_fnames(name="small_64D")
        volume, affine = load_nifti(data_path)
        mask = np.ones_like(volume[:, :, :, 0], dtype=bool)
        mask_path = tmp_path / "tmp_mask.nii.gz"
        save_nifti(mask_path, mask.astype(np.uint8), affine)

        reconst_flow = ReconstPowermapFlow()

        # Test basic functionality with default parameters
        reconst_flow.run(
            data_path,
            bval_path,
            bvec_path,
            mask_path,
            out_dir=tmp_path,
        )

        powermap_path = reconst_flow.last_generated_outputs["out_powermap"]
        assert powermap_path.exists(), "Powermap file was not created"
        powermap_data = load_nifti_data(powermap_path)
        npt.assert_equal(powermap_data.shape, volume.shape[:-1])
        assert np.all(powermap_data >= 0), "Powermap should be non-negative"
        assert not np.all(powermap_data == 0), "Powermap should not be all zeros"
        assert np.isfinite(powermap_data).all(), "Powermap should contain finite values"

        # Test different SH orders
        for sh_order in [4, 6]:
            reconst_flow.run(
                data_path,
                bval_path,
                bvec_path,
                mask_path,
                sh_order_max=sh_order,
                out_dir=tmp_path,
                out_powermap=f"powermap_sh{sh_order}.nii.gz",
            )
            powermap_path = reconst_flow.last_generated_outputs["out_powermap"]
            assert powermap_path.exists()

        # Test different power values and norm factors
        for power in [1, 3]:
            reconst_flow.run(
                data_path,
                bval_path,
                bvec_path,
                mask_path,
                power=power,
                out_dir=tmp_path,
                out_powermap=f"powermap_power{power}.nii.gz",
            )
            powermap_path = reconst_flow.last_generated_outputs["out_powermap"]
            assert powermap_path.exists()

        # Test with smoothing
        reconst_flow.run(
            data_path,
            bval_path,
            bvec_path,
            mask_path,
            smooth=0.006,
            out_dir=tmp_path,
            out_powermap="powermap_smooth.nii.gz",
        )
        powermap_path = reconst_flow.last_generated_outputs["out_powermap"]
        assert powermap_path.exists()

        # Test non_negative=False
        reconst_flow.run(
            data_path,
            bval_path,
            bvec_path,
            mask_path,
            non_negative=False,
            out_dir=tmp_path,
            out_powermap="powermap_negative_allowed.nii.gz",
        )
        powermap_path = reconst_flow.last_generated_outputs["out_powermap"]
        assert powermap_path.exists()
        assert reconst_flow.get_short_name() == "powermap"


def test_reconst_powermap_with_shm_files(tmp_path):
    """Test ReconstPowermapFlow with precomputed SH coefficients."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*descoteaux07 SH basis.*",
            category=PendingDeprecationWarning,
        )

        data_path, bval_path, bvec_path = get_fnames(name="small_64D")
        volume, affine = load_nifti(data_path)
        mask = np.ones_like(volume[:, :, :, 0], dtype=bool)
        mask_path = tmp_path / "tmp_mask.nii.gz"
        save_nifti(mask_path, mask.astype(np.uint8), affine)

        # Generate SH coefficients using GQI
        reconst_flow = ReconstGQIFlow()
        reconst_flow.run(
            data_path,
            bval_path,
            bvec_path,
            mask_path,
            sh_order_max=6,
            extract_pam_values=True,
            out_dir=tmp_path,
        )

        shm_path = reconst_flow.last_generated_outputs["out_shm"]
        pam_path = reconst_flow.last_generated_outputs["out_pam"]

        # Test with NIfTI SH file
        powermap_flow = ReconstPowermapFlow()
        powermap_flow.run(
            data_path,
            bval_path,
            bvec_path,
            mask_path,
            shm_files=shm_path,
            out_dir=tmp_path,
            out_powermap="powermap_from_shm.nii.gz",
        )
        powermap_path = powermap_flow.last_generated_outputs["out_powermap"]
        assert powermap_path.exists()
        powermap_data = load_nifti_data(powermap_path)
        npt.assert_equal(powermap_data.shape, volume.shape[:-1])

        # Test with PAM file
        powermap_flow.run(
            data_path,
            bval_path,
            bvec_path,
            mask_path,
            shm_files=pam_path,
            out_dir=tmp_path,
            out_powermap="powermap_from_pam.nii.gz",
        )
        powermap_path = powermap_flow.last_generated_outputs["out_powermap"]
        assert powermap_path.exists()


def test_reconst_powermap_edge_cases(tmp_path):
    """Test ReconstPowermapFlow error handling and edge cases."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*descoteaux07 SH basis.*",
            category=PendingDeprecationWarning,
        )

        data_path, bval_path, bvec_path = get_fnames(name="small_64D")
        volume, affine = load_nifti(data_path)
        mask = np.ones_like(volume[:, :, :, 0], dtype=bool)
        mask_path = tmp_path / "tmp_mask.nii.gz"
        save_nifti(mask_path, mask.astype(np.uint8), affine)

        reconst_flow = ReconstPowermapFlow()

        # Test with invalid SH file extension
        invalid_shm_path = tmp_path / "invalid.txt"
        invalid_shm_path.write_text("dummy content")
        with pytest.raises(ValueError, match="SH coefficients file must be"):
            reconst_flow.run(
                data_path,
                bval_path,
                bvec_path,
                mask_path,
                shm_files=str(invalid_shm_path),
                out_dir=tmp_path,
            )

        # Test with invalid sh_basis (should fallback to default)
        reconst_flow.run(
            data_path,
            bval_path,
            bvec_path,
            mask_path,
            sh_basis="invalid_basis",
            out_dir=tmp_path,
            out_powermap="powermap_invalid_basis.nii.gz",
        )
        powermap_path = reconst_flow.last_generated_outputs["out_powermap"]
        assert powermap_path.exists()

        # Test different norm factors produce different results
        norm_factors = [0.00001, 0.001]
        powermaps = []
        for i, norm_factor in enumerate(norm_factors):
            reconst_flow.run(
                data_path,
                bval_path,
                bvec_path,
                mask_path,
                norm_factor=norm_factor,
                out_dir=tmp_path,
                out_powermap=f"powermap_norm{i}.nii.gz",
            )
            powermap_path = reconst_flow.last_generated_outputs["out_powermap"]
            powermap_data = load_nifti_data(powermap_path)
            assert np.all(powermap_data >= 0), "Powermap should be non-negative"
            assert np.isfinite(powermap_data).all(), "All values should be finite"
            powermaps.append(powermap_data)

        # Different norm factors should produce different results
        assert not np.allclose(powermaps[0], powermaps[1], rtol=0.1), (
            "Different norm factors should produce different results"
        )


# ---------------------------------------------------------------------------
# FORCE workflow tests
# ---------------------------------------------------------------------------


_FORCE_NUM_SIMULATIONS = 100
_FORCE_SHAPE = (3, 3, 2)
_FORCE_METRICS = [
    "fa",
    "md",
    "rd",
    "wm_fraction",
    "gm_fraction",
    "csf_fraction",
    "num_fibers",
    "dispersion",
    "nd",
    "uncertainty",
    "ambiguity",
]


def _save_force_inputs(tmp_path, dwi, affine, bval_path, bvec_path):
    """Save ``dwi`` and a full mask; return the positional arguments of the flow."""
    dwi_path = tmp_path / "dwi.nii.gz"
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(dwi_path, dwi, affine)
    save_nifti(mask_path, np.ones(dwi.shape[:3], dtype=np.uint8), affine)
    return str(dwi_path), str(bval_path), str(bvec_path), str(mask_path)


@pytest.fixture
def force_registry(tmp_path, monkeypatch):
    """Registry file of a FORCE library cache private to the test."""
    home = tmp_path / "dipy_home"
    home.mkdir()
    monkeypatch.setenv("DIPY_HOME", str(home))
    return home / "force_simulations" / "cache_registry.json"


@pytest.fixture
def force_args(tmp_path, force_registry):
    """Flow arguments for a small ``small_64D`` crop, with an isolated cache."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    return _save_force_inputs(
        tmp_path, volume[:3, :3, :2], affine, bval_path, bvec_path
    )


def _run_force(args, out_dir, **kwargs):
    kwargs.setdefault("num_simulations", _FORCE_NUM_SIMULATIONS)
    kwargs.setdefault("num_cpus", 1)
    kwargs.setdefault("engine", "serial")
    flow = ReconstForceFlow()
    with pytest.warns(
        PendingDeprecationWarning, match=re.escape(descoteaux07_legacy_msg)
    ):
        flow.run(*args, n_neighbors=5, out_dir=str(out_dir), **kwargs)
    return flow.last_generated_outputs


def test_reconst_force_basic(force_args, force_registry, tmp_path):
    """ReconstForceFlow generates a library, fits it and writes the outputs."""
    outputs = _run_force(force_args, tmp_path)

    for metric in _FORCE_METRICS:
        out_path = outputs[f"out_{metric}"]
        assert out_path.exists(), f"Missing output: {metric}"
        data_arr = load_nifti_data(out_path)
        npt.assert_equal(data_arr.shape, _FORCE_SHAPE)
        assert np.isfinite(data_arr).all(), f"Non-finite values in {metric}"

    registry = json.loads(force_registry.read_text())
    assert [e["num_simulations"] for e in registry] == [_FORCE_NUM_SIMULATIONS]
    assert [e["seed"] for e in registry] == [DEFAULT_FORCE_SEED]


def test_reconst_force_sh_coeffs(force_args, tmp_path):
    """The SH coefficients of the library ODFs are saved next to the peaks."""
    outputs = _run_force(force_args, tmp_path)

    sh_img = nib.load(outputs["out_shm"])
    npt.assert_equal(sh_img.shape, _FORCE_SHAPE + (45,))
    npt.assert_equal(sh_img.header["intent_name"], b"dipy_odf_sh")
    pam = load_pam(outputs["out_pam"])
    npt.assert_allclose(sh_img.get_fdata(), pam.shm_coeff, atol=1e-6)


def test_reconst_force_select_metrics(force_args, tmp_path):
    """save_metrics limits which output files are written."""
    outputs = _run_force(
        force_args,
        tmp_path,
        save_metrics=["fa", "md"],
        out_fa="only_fa.nii.gz",
        out_md="only_md.nii.gz",
    )

    assert outputs["out_fa"].exists()
    assert outputs["out_md"].exists()


@set_random_number_generator()
def test_reconst_force_dki_metrics(force_registry, tmp_path, rng=None):
    """DKI metrics are saved when compute_kurtosis=True on two-shell data."""
    n_dirs = 6
    dirs = default_sphere.vertices[:n_dirs]
    bvals = np.array([0.0] + [1000.0] * n_dirs + [2000.0] * n_dirs)
    bvecs = np.vstack(([0.0, 0.0, 0.0], dirs, dirs))
    bval_path = tmp_path / "dwi.bval"
    bvec_path = tmp_path / "dwi.bvec"
    np.savetxt(bval_path, bvals[None], fmt="%g")
    np.savetxt(bvec_path, bvecs.T, fmt="%.8f")
    dwi = rng.uniform(0.2, 1.0, _FORCE_SHAPE + (len(bvals),))
    args = _save_force_inputs(tmp_path, dwi, np.eye(4), bval_path, bvec_path)

    outputs = _run_force(args, tmp_path, compute_kurtosis=True)

    for metric in ["mk", "ak", "rk", "kfa"]:
        out_path = outputs[f"out_{metric}"]
        assert out_path.exists(), f"Missing DKI output: {metric}"
        data_arr = load_nifti_data(out_path)
        npt.assert_equal(data_arr.shape, _FORCE_SHAPE)
        assert np.isfinite(data_arr).all(), f"Non-finite values in {metric}"


@pytest.mark.skipif(has_ray, reason="ray is installed, so no fallback happens")
def test_reconst_force_ray_fallback(force_args, tmp_path):
    """engine='ray' falls back to serial when ray is not available."""
    outputs = _run_force(force_args, tmp_path, engine="ray", save_metrics=["fa"])

    assert outputs["out_fa"].exists()


@set_random_number_generator()
def test_reconst_force_seed(force_args, force_registry, tmp_path, rng=None):
    """The seed option reaches library generation and its cache key."""
    seed = int(rng.integers(1, 2**31))
    _run_force(force_args, tmp_path, seed=seed, save_metrics=["fa"])

    registry = json.loads(force_registry.read_text())
    assert [e["seed"] for e in registry] == [seed]


def test_reconst_force_prior_range_options(force_args, force_registry, tmp_path):
    """CLI prior-range options shape the generated library."""
    _run_force(
        force_args,
        tmp_path,
        odi_range=[0.01, 0.6],
        num_odi_values=8,
        wm_d_par_range=[0.0021, 0.0029],
        csf_d=0.0028,
        save_metrics=["fa"],
    )

    (entry,) = json.loads(force_registry.read_text())
    npt.assert_allclose(entry["odi_range"], (0.01, 0.6))
    assert entry["num_odi_values"] == 8
    cfg = entry["diffusivity_config"]
    npt.assert_allclose(cfg["wm_d_par_range"], (0.0021, 0.0029))
    npt.assert_allclose(cfg["csf_d"], 0.0028)
    npt.assert_allclose(cfg["wm_d_perp_range"], (0.3e-3, 1.5e-3))  # default kept
    npt.assert_allclose(cfg["gm_d_iso_range"], (0.7e-3, 1.2e-3))  # default kept


def test_reconst_force_defaults_leave_priors_unset(
    force_args, force_registry, tmp_path
):
    """With no range options, the library uses the default priors."""
    _run_force(force_args, tmp_path, save_metrics=["fa"])

    (entry,) = json.loads(force_registry.read_text())
    npt.assert_allclose(entry["odi_range"], DEFAULT_ODI_RANGE)
    assert entry["num_odi_values"] == DEFAULT_NUM_ODI_VALUES
    for key, value in get_default_diffusivity_config().items():
        npt.assert_allclose(entry["diffusivity_config"][key], value)


def test_reconst_force_tortuosity(force_args, tmp_path):
    """The tortuosity option changes the perpendicular diffusivities."""
    rd = {}
    for tortuosity in (False, True):
        outputs = _run_force(
            force_args,
            tmp_path / f"tortuosity_{tortuosity}",
            tortuosity=tortuosity,
            use_cache=False,
            save_metrics=["rd"],
        )
        rd[tortuosity] = load_nifti_data(outputs["out_rd"])

    assert not np.allclose(rd[False], rd[True])


def test_reconst_force_invalid_range_options(force_args, tmp_path):
    """Malformed range options raise a clear ValueError before fitting."""
    flow = ReconstForceFlow()

    with pytest.raises(ValueError, match="exactly two values"):
        flow.run(*force_args, odi_range=[0.1], out_dir=str(tmp_path))  # one value

    with pytest.raises(ValueError, match="must not exceed max"):
        flow.run(*force_args, wm_d_par_range=[0.003, 0.002], out_dir=str(tmp_path))


def test_reconst_odffp(tmp_path):
    """ReconstOdffpFlow generates a dictionary, matches and saves outputs."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    volume = volume[:3, :3, :2]
    data_path = tmp_path / "dwi.nii.gz"
    save_nifti(data_path, volume, affine)
    mask = np.ones(volume.shape[:3], dtype=np.uint8)
    mask[0, 0, 0] = 0
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, mask, affine)

    flow = ReconstOdffpFlow()
    flow.run(
        str(data_path),
        str(bval_path),
        str(bvec_path),
        str(mask_path),
        dict_size=300,
        max_peaks_num=2,
        max_chunk_size=300,
        seed=0,
        save_dict=True,
        extract_pam_values=True,
        out_dir=str(tmp_path),
    )
    outputs = flow.last_generated_outputs

    pam = load_pam(outputs["out_pam"])
    npt.assert_equal(pam.peak_dirs.shape, volume.shape[:3] + (2, 3))
    npt.assert_equal(pam.shm_coeff.shape, volume.shape[:3] + (45,))
    npt.assert_array_almost_equal(pam.affine, affine)
    # The voxel outside the mask has no peaks.
    npt.assert_array_equal(pam.peak_dirs[0, 0, 0], 0)

    num_fibers = load_nifti_data(outputs["out_num_fibers"])
    npt.assert_equal(num_fibers.shape, volume.shape[:3])
    npt.assert_equal(num_fibers[0, 0, 0], 0)
    assert num_fibers.min() >= 0
    assert num_fibers.max() <= 2

    free_water = load_nifti_data(outputs["out_free_water"])
    npt.assert_equal(free_water.shape, volume.shape[:3])
    assert np.all((free_water >= 0) & (free_water <= 1))

    peaks_dir = load_nifti_data(outputs["out_peaks_dir"])
    npt.assert_equal(peaks_dir.shape, volume.shape[:3] + (6,))
    for key, last_dim in [
        ("out_peaks_values", 2),
        ("out_peaks_indices", 2),
        ("out_qa", 2),
        ("out_shm", 45),
    ]:
        arr = load_nifti_data(outputs[key])
        npt.assert_equal(arr.shape, volume.shape[:3] + (last_dim,))
    gfa = load_nifti_data(outputs["out_gfa"])
    npt.assert_equal(gfa.shape, volume.shape[:3])
    assert np.all((gfa >= 0) & (gfa <= 1))
    qa = load_nifti_data(outputs["out_qa"])
    assert np.all(qa >= 0)
    assert qa[mask.astype(bool), 0].max() > 0
    # Amplitudes are kept by default: main peaks are not all 1.
    peak_values = load_nifti_data(outputs["out_peaks_values"])
    assert np.unique(peak_values[mask.astype(bool), 0]).size > 1
    assert (tmp_path / "odf_dict.npz").exists()

    # The predicted signal is the fingerprint signal scaled by the measured b0.
    predicted = load_nifti_data(outputs["out_predicted_signal"])
    npt.assert_equal(predicted.shape, volume.shape)
    npt.assert_array_equal(predicted[0, 0, 0], 0)
    bvals, _ = read_bvals_bvecs(bval_path, bvec_path)
    b0s = bvals <= 50
    in_mask = mask.astype(bool)
    b0_mean = volume[..., b0s].mean(axis=-1)
    npt.assert_allclose(
        predicted[..., b0s][in_mask], b0_mean[in_mask][:, None], rtol=1e-5
    )

    # Reusing the saved dictionary reproduces the matching exactly, whatever
    # the seed.
    out_dir = tmp_path / "reuse"
    out_dir.mkdir()
    flow = ReconstOdffpFlow()
    flow.run(
        str(data_path),
        str(bval_path),
        str(bvec_path),
        str(mask_path),
        dict_file=outputs["out_dict"],
        seed=1,
        out_dir=str(out_dir),
    )
    reused = load_pam(flow.last_generated_outputs["out_pam"])
    npt.assert_array_equal(reused.peak_dirs, pam.peak_dirs)
    npt.assert_array_equal(reused.peak_values, pam.peak_values)
    npt.assert_array_equal(reused.shm_coeff, pam.shm_coeff)
    sh_img = nib.load(flow.last_generated_outputs["out_shm"])
    npt.assert_equal(sh_img.header["intent_name"], b"dipy_odf_sh")
    npt.assert_allclose(sh_img.get_fdata(), reused.shm_coeff, atol=1e-6)


def test_reconst_odffp_invalid_interval(tmp_path):
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    flow = ReconstOdffpFlow()
    with pytest.raises(ValueError):
        flow.run(
            str(data_path),
            str(bval_path),
            str(bvec_path),
            str(data_path),
            p_iso=[0.5],
            out_dir=str(tmp_path),
        )
    with pytest.raises(ValueError):
        flow.run(
            str(data_path),
            str(bval_path),
            str(bvec_path),
            str(data_path),
            d_a=[2.5, 1.5],
            out_dir=str(tmp_path),
        )
