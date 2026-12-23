import logging
import warnings

import numpy as np
import numpy.testing as npt
import pytest

from dipy.core.gradients import gradient_table
from dipy.data import default_sphere, get_fnames
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti, load_nifti_data, save_nifti
from dipy.io.peaks import load_pam
from dipy.reconst.dti import TensorModel
from dipy.reconst.shm import descoteaux07_legacy_msg, sph_harm_ind_list
from dipy.sims.voxel import multi_tensor
from dipy.utils.optpkg import optional_package
from dipy.workflows.base import IntrospectiveArgumentParser
from dipy.workflows.reconst import (
    ReconstForceFlow,
    ReconstForecastFlow,
    ReconstGQIFlow,
    ReconstOdffpFlow,
    ReconstPowermapFlow,
    ReconstRUMBAFlow,
    ReconstSFMFlow,
)

_, has_sklearn, _ = optional_package("sklearn")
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


def test_reconst_rumba_roi_radii(tmp_path):
    parser = IntrospectiveArgumentParser()
    parser.add_workflow(ReconstRUMBAFlow())
    for cli, expected in ((["2"], [2]), (["2", "2", "1"], [2, 2, 1])):
        args = parser.parse_args(["dwi", "bval", "bvec", "mask", "--roi_radii", *cli])
        npt.assert_equal(args.roi_radii, expected)

    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, np.ones(volume.shape[:3], dtype=np.uint8), affine)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=descoteaux07_legacy_msg,
            category=PendingDeprecationWarning,
        )
        ReconstRUMBAFlow().run(
            data_path,
            bval_path,
            bvec_path,
            mask_path,
            roi_radii=[2],
            sh_order_max=4,
            n_iter=2,
            parallel=False,
            sphere_name="repulsion100",
            out_dir=tmp_path,
        )
    npt.assert_(any(tmp_path.glob("peaks.pam5")))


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


def _make_fake_simulations(n_gradients, *, n_sims=100):
    """Build a minimal simulations dict for FORCE tests.

    Parameters
    ----------
    n_gradients : int
        Number of DWI gradients (determines signal length).
    n_sims : int
        Number of library entries.

    Returns
    -------
    sims : dict
        Minimal simulations dict accepted by FORCEModel._prepare_library.
    """
    rng = np.random.default_rng(42)
    n_dirs = len(default_sphere.vertices)
    sims = {
        "signals": rng.random((n_sims, n_gradients)).astype(np.float32),
        "fa": rng.random(n_sims).astype(np.float32),
        "md": rng.random(n_sims).astype(np.float32) * 3e-3,
        "rd": rng.random(n_sims).astype(np.float32) * 1e-3,
        "wm_fraction": rng.random(n_sims).astype(np.float32),
        "gm_fraction": rng.random(n_sims).astype(np.float32),
        "csf_fraction": rng.random(n_sims).astype(np.float32),
        "num_fibers": rng.integers(0, 3, n_sims).astype(np.float32),
        "dispersion": rng.random(n_sims).astype(np.float32),
        "nd": rng.random(n_sims).astype(np.float32),
        "labels": rng.integers(0, 2, (n_sims, n_dirs)).astype(np.int8),
        "fraction_array": rng.random((n_sims, 3)).astype(np.float32),
    }
    return sims


def _make_fake_simulations_dki(n_gradients, *, n_sims=100):
    """Like _make_fake_simulations but with DKI fields."""
    sims = _make_fake_simulations(n_gradients, n_sims=n_sims)
    rng = np.random.default_rng(99)
    sims.update(
        {
            "ak": rng.random(n_sims).astype(np.float32),
            "rk": rng.random(n_sims).astype(np.float32),
            "mk": rng.random(n_sims).astype(np.float32),
            "kfa": rng.random(n_sims).astype(np.float32),
        }
    )
    return sims


def _patch_generate(monkeypatch, fake_sims):
    """Patch FORCEModel.generate to inject fake_sims without running simulations."""

    def _fake_generate(self, **kwargs):
        self.simulations = fake_sims
        self._prepare_library()
        return self

    monkeypatch.setattr("dipy.reconst.force.FORCEModel.generate", _fake_generate)


def test_reconst_force_basic(monkeypatch, tmp_path):
    """ReconstForceFlow runs and produces expected output files."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask = np.ones(volume.shape[:3], dtype=np.uint8)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, mask, affine)

    bvals, _ = read_bvals_bvecs(bval_path, bvec_path)
    n_gradients = len(bvals)

    _patch_generate(monkeypatch, _make_fake_simulations(n_gradients))

    flow = ReconstForceFlow()
    flow.run(
        str(data_path),
        str(bval_path),
        str(bvec_path),
        str(mask_path),
        n_neighbors=5,
        engine="serial",
        out_dir=str(tmp_path),
    )

    for metric in [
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
    ]:
        out_path = flow.last_generated_outputs[f"out_{metric}"]
        assert out_path.exists(), f"Missing output: {metric}"
        data_arr = load_nifti_data(out_path)
        npt.assert_equal(data_arr.shape, volume.shape[:3])
        assert np.isfinite(data_arr).all(), f"Non-finite values in {metric}"


def test_reconst_force_s0(monkeypatch, tmp_path):
    """ReconstForceFlow saves an S0 map that agrees with the DTI S0 estimate."""
    monkeypatch.setenv("DIPY_HOME", str(tmp_path / "dipy_home"))
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, np.ones(volume.shape[:3], dtype=np.uint8), affine)
    bvals, bvecs = read_bvals_bvecs(bval_path, bvec_path)
    gtab = gradient_table(bvals, bvecs=bvecs)
    dti_s0 = TensorModel(gtab, return_S0_hat=True).fit(volume).S0_hat

    flow = ReconstForceFlow()
    with pytest.warns(PendingDeprecationWarning, match=descoteaux07_legacy_msg):
        flow.run(
            str(data_path),
            str(bval_path),
            str(bvec_path),
            str(mask_path),
            num_simulations=500,
            num_cpus=1,
            save_metrics=["s0"],
            out_dir=str(tmp_path),
        )

    s0 = load_nifti_data(flow.last_generated_outputs["out_s0"])
    npt.assert_equal(s0.shape, volume.shape[:3])
    assert np.corrcoef(s0.ravel(), dti_s0.ravel())[0, 1] > 0.98
    npt.assert_allclose(np.median(s0 / dti_s0), 1, atol=0.1)


def test_reconst_force_select_metrics(monkeypatch, tmp_path):
    """save_metrics limits which output files are written."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask = np.ones(volume.shape[:3], dtype=np.uint8)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, mask, affine)

    bvals, _ = read_bvals_bvecs(bval_path, bvec_path)
    _patch_generate(monkeypatch, _make_fake_simulations(len(bvals)))

    flow = ReconstForceFlow()
    flow.run(
        str(data_path),
        str(bval_path),
        str(bvec_path),
        str(mask_path),
        n_neighbors=5,
        engine="serial",
        save_metrics=["fa", "md"],
        out_dir=str(tmp_path),
        out_fa="only_fa.nii.gz",
        out_md="only_md.nii.gz",
    )

    assert flow.last_generated_outputs["out_fa"].exists()
    assert flow.last_generated_outputs["out_md"].exists()


def test_reconst_force_dki_metrics(monkeypatch, tmp_path):
    """DKI metrics are saved when compute_kurtosis=True."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask = np.ones(volume.shape[:3], dtype=np.uint8)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, mask, affine)

    bvals, _ = read_bvals_bvecs(bval_path, bvec_path)
    _patch_generate(monkeypatch, _make_fake_simulations_dki(len(bvals)))

    flow = ReconstForceFlow()
    flow.run(
        str(data_path),
        str(bval_path),
        str(bvec_path),
        str(mask_path),
        n_neighbors=5,
        engine="serial",
        compute_kurtosis=True,
        out_dir=str(tmp_path),
    )

    for metric in ["mk", "ak", "rk", "kfa"]:
        out_path = flow.last_generated_outputs[f"out_{metric}"]
        assert out_path.exists(), f"Missing DKI output: {metric}"
        data_arr = load_nifti_data(out_path)
        npt.assert_equal(data_arr.shape, volume.shape[:3])


def test_reconst_force_kurtosis_skipped_without_compute_kurtosis(
    monkeypatch, tmp_path, caplog
):
    """Kurtosis asked without compute_kurtosis is skipped, naming the flag."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, np.ones(volume.shape[:3], dtype=np.uint8), affine)

    bvals, _ = read_bvals_bvecs(bval_path, bvec_path)
    _patch_generate(monkeypatch, _make_fake_simulations(len(bvals)))

    flow = ReconstForceFlow()
    with caplog.at_level(logging.WARNING, logger="dipy"):
        flow.run(
            str(data_path),
            str(bval_path),
            str(bvec_path),
            str(mask_path),
            n_neighbors=5,
            engine="serial",
            save_metrics=["fa", "mk"],
            out_dir=str(tmp_path),
        )

    assert flow.last_generated_outputs["out_fa"].exists()
    assert not flow.last_generated_outputs["out_mk"].exists()
    assert "Metric 'mk' not saved: kurtosis needs compute_kurtosis=True" in (
        caplog.text
    )


def test_reconst_force_single_shell_writes_no_kurtosis(tmp_path, caplog):
    """Single-shell data cannot give kurtosis: no map of NaN is written."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, np.ones(volume.shape[:3], dtype=np.uint8), affine)

    flow = ReconstForceFlow()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=descoteaux07_legacy_msg,
            category=PendingDeprecationWarning,
        )
        with (
            pytest.warns(UserWarning, match="non-zero b-value shell"),
            caplog.at_level(logging.WARNING, logger="dipy"),
        ):
            flow.run(
                str(data_path),
                str(bval_path),
                str(bvec_path),
                str(mask_path),
                num_simulations=500,
                use_cache=False,
                compute_kurtosis=True,
                engine="serial",
                out_dir=str(tmp_path),
            )

    outputs = flow.last_generated_outputs
    for metric in ["mk", "ak", "rk", "kfa"]:
        npt.assert_equal(outputs[f"out_{metric}"].exists(), False)
    assert "kurtosis needs at least two non-zero b-value shells" in caplog.text
    assert np.isfinite(load_nifti_data(outputs["out_fa"])).all()


def test_reconst_force_ray_fallback(monkeypatch, tmp_path):
    """engine='ray' falls back to serial when ray is not available."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask = np.ones(volume.shape[:3], dtype=np.uint8)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, mask, affine)

    bvals, _ = read_bvals_bvecs(bval_path, bvec_path)
    _patch_generate(monkeypatch, _make_fake_simulations(len(bvals)))

    # Simulate ray being unavailable
    monkeypatch.setattr(
        "dipy.utils.optpkg.optional_package",
        lambda name, *a, **kw: (
            (None, False, None) if name == "ray" else optional_package(name, *a, **kw)
        ),
    )

    flow = ReconstForceFlow()
    flow.run(
        str(data_path),
        str(bval_path),
        str(bvec_path),
        str(mask_path),
        n_neighbors=5,
        engine="ray",
        save_metrics=["fa"],
        out_dir=str(tmp_path),
    )

    out_path = flow.last_generated_outputs["out_fa"]
    assert out_path.exists()


def _patch_generate_capture(monkeypatch, fake_sims):
    """Patch generate to record its kwargs and inject fake_sims."""
    captured = {}

    def _fake_generate(self, **kwargs):
        captured.update(kwargs)
        self.simulations = fake_sims
        self._prepare_library()
        return self

    monkeypatch.setattr("dipy.reconst.force.FORCEModel.generate", _fake_generate)
    return captured


def test_reconst_force_prior_range_options(monkeypatch, tmp_path):
    """CLI prior-range options are assembled and threaded into generate()."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask = np.ones(volume.shape[:3], dtype=np.uint8)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, mask, affine)

    bvals, _ = read_bvals_bvecs(bval_path, bvec_path)
    captured = _patch_generate_capture(monkeypatch, _make_fake_simulations(len(bvals)))

    flow = ReconstForceFlow()
    flow.run(
        str(data_path),
        str(bval_path),
        str(bvec_path),
        str(mask_path),
        n_neighbors=5,
        engine="serial",
        odi_range=[0.01, 0.6],
        num_odi_values=8,
        wm_d_par_range=[0.0021, 0.0029],
        csf_d=0.0028,
        tortuosity=True,
        save_metrics=["fa"],
        out_dir=str(tmp_path),
    )

    # ODI grid options are threaded through verbatim.
    npt.assert_allclose(captured["odi_range"], (0.01, 0.6))
    assert captured["num_odi_values"] == 8
    assert captured["tortuosity"] is True

    # diffusivity_config: overridden keys applied, unset keys keep defaults.
    cfg = captured["diffusivity_config"]
    npt.assert_allclose(cfg["wm_d_par_range"], (0.0021, 0.0029))
    npt.assert_allclose(cfg["csf_d"], 0.0028)
    npt.assert_allclose(cfg["wm_d_perp_range"], (0.3e-3, 1.5e-3))  # default kept
    npt.assert_allclose(cfg["gm_d_iso_range"], (0.7e-3, 1.2e-3))  # default kept


def test_reconst_force_defaults_leave_priors_unset(monkeypatch, tmp_path):
    """With no range options, generate() receives defaults (config=None)."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask = np.ones(volume.shape[:3], dtype=np.uint8)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, mask, affine)

    bvals, _ = read_bvals_bvecs(bval_path, bvec_path)
    captured = _patch_generate_capture(monkeypatch, _make_fake_simulations(len(bvals)))

    flow = ReconstForceFlow()
    flow.run(
        str(data_path),
        str(bval_path),
        str(bvec_path),
        str(mask_path),
        n_neighbors=5,
        save_metrics=["fa"],
        out_dir=str(tmp_path),
    )

    # No overrides -> no explicit config or odi_range forwarded.
    assert captured["diffusivity_config"] is None
    assert captured["num_odi_values"] is None
    assert "odi_range" not in captured


def test_reconst_force_invalid_range_options(monkeypatch, tmp_path):
    """Malformed range options raise a clear ValueError before fitting."""
    data_path, bval_path, bvec_path = get_fnames(name="small_64D")
    volume, affine = load_nifti(data_path)
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, np.ones(volume.shape[:3], dtype=np.uint8), affine)

    _patch_generate(monkeypatch, _make_fake_simulations(len(volume)))
    flow = ReconstForceFlow()

    with pytest.raises(ValueError, match="exactly two values"):
        flow.run(
            str(data_path),
            str(bval_path),
            str(bvec_path),
            str(mask_path),
            odi_range=[0.1],  # only one value
            out_dir=str(tmp_path),
        )

    with pytest.raises(ValueError, match="must not exceed max"):
        flow.run(
            str(data_path),
            str(bval_path),
            str(bvec_path),
            str(mask_path),
            wm_d_par_range=[0.003, 0.002],  # min > max
            out_dir=str(tmp_path),
        )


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
