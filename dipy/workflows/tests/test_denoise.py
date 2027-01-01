from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
from scipy.ndimage import gaussian_filter

from dipy.data import get_fnames
from dipy.denoise.gibbs import gibbs_removal
from dipy.io.image import load_nifti, load_nifti_data, save_nifti
from dipy.testing import assert_false, assert_greater, assert_less, assert_true
from dipy.testing.decorators import set_random_number_generator
from dipy.utils.optpkg import optional_package
from dipy.workflows.denoise import (
    DenoiseFlow,
    GibbsRingingFlow,
    LPCAFlow,
    MPPCAFlow,
    NLMeansFlow,
    Patch2SelfFlow,
    choose_denoising_method,
    estimate_dwi_snr,
    estimate_shell_snr,
    select_denoising_method,
)

sklearn, has_sklearn, _ = optional_package("sklearn")
needs_sklearn = pytest.mark.skipif(
    not has_sklearn, reason=sklearn._msg if not has_sklearn else ""
)


def test_nlmeans_flow(tmp_path):
    data_path, _, _ = get_fnames()
    volume, affine = load_nifti(data_path)

    nlmeans_flow = NLMeansFlow()

    nlmeans_flow.run(data_path, out_dir=tmp_path)
    assert_true(Path(nlmeans_flow.last_generated_outputs["out_denoised"]).is_file())

    nlmeans_flow._force_overwrite = True
    nlmeans_flow.run(data_path, sigma=4, out_dir=tmp_path)
    denoised_path = nlmeans_flow.last_generated_outputs["out_denoised"]
    assert_true(Path(denoised_path).is_file())
    denoised_data, denoised_affine = load_nifti(denoised_path)
    npt.assert_equal(denoised_data.shape, volume.shape)
    npt.assert_array_almost_equal(denoised_affine, affine)


@set_random_number_generator()
def test_nlmeans_flow_multiple_inputs(tmp_path, rng=None):
    signal = np.zeros((16, 16, 16, 4))
    signal[4:12, 4:12, 4:12] = 100
    for subject, noise in (("sub-01", 5), ("sub-02", 40)):
        sub_dir = tmp_path / subject
        sub_dir.mkdir()
        data = np.sqrt(
            (signal + noise * rng.standard_normal(signal.shape)) ** 2
            + (noise * rng.standard_normal(signal.shape)) ** 2
        )
        save_nifti(sub_dir / "dwi.nii.gz", data, np.eye(4))

    flow = NLMeansFlow(output_strategy="append")
    flow.run(str(tmp_path / "sub-*" / "dwi.nii.gz"), num_threads=1, out_dir="batch")

    for subject in ("sub-01", "sub-02"):
        flow = NLMeansFlow()
        flow.run(
            tmp_path / subject / "dwi.nii.gz",
            num_threads=1,
            out_dir=tmp_path / "single" / subject,
        )
        npt.assert_array_equal(
            load_nifti_data(tmp_path / subject / "batch" / "dwi_nlmeans.nii.gz"),
            load_nifti_data(flow.last_generated_outputs["out_denoised"]),
        )


@needs_sklearn
def test_patch2self_flow(tmp_path):
    data_path, fbvals, _ = get_fnames()

    patch2self_flow = Patch2SelfFlow()
    patch2self_flow.run(
        data_path, fbvals, patch_radius=(0, 0, 0), out_dir=tmp_path, ver=1
    )
    assert_true(Path(patch2self_flow.last_generated_outputs["out_denoised"]).is_file())
    patch2self_flow = Patch2SelfFlow()
    patch2self_flow.run(
        data_path, fbvals, patch_radius=(0, 0, 0), out_dir=tmp_path, ver=3
    )
    assert_true(Path(patch2self_flow.last_generated_outputs["out_denoised"]).is_file())


def test_lpca_flow(tmp_path):
    data_path, fbvals, fbvecs = get_fnames()

    lpca_flow = LPCAFlow()
    lpca_flow.run(data_path, fbvals, fbvecs, out_dir=tmp_path)
    assert_true(Path(lpca_flow.last_generated_outputs["out_denoised"]).is_file())


@set_random_number_generator()
def test_lpca_flow_multiple_inputs(tmp_path, rng=None):
    bvals = np.r_[0, np.full(19, 1000)]
    bvecs = rng.standard_normal((20, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1)[:, None]
    bvecs[0] = 0
    for subject, noise in (("sub-01", 2), ("sub-02", 10)):
        sub_dir = tmp_path / subject
        sub_dir.mkdir()
        data = 100 + noise * rng.standard_normal((10, 10, 10, 20))
        save_nifti(sub_dir / "dwi.nii.gz", data, np.eye(4))
        np.savetxt(sub_dir / "dwi.bval", bvals)
        np.savetxt(sub_dir / "dwi.bvec", bvecs.T)

    flow = LPCAFlow(output_strategy="append")
    flow.run(
        str(tmp_path / "sub-*" / "dwi.nii.gz"),
        str(tmp_path / "sub-*" / "dwi.bval"),
        str(tmp_path / "sub-*" / "dwi.bvec"),
        out_dir="batch",
    )

    for subject in ("sub-01", "sub-02"):
        sub_dir = tmp_path / subject
        flow = LPCAFlow()
        flow.run(
            sub_dir / "dwi.nii.gz",
            sub_dir / "dwi.bval",
            sub_dir / "dwi.bvec",
            out_dir=tmp_path / "single" / subject,
        )
        npt.assert_array_equal(
            load_nifti_data(sub_dir / "batch" / "dwi_lpca.nii.gz"),
            load_nifti_data(flow.last_generated_outputs["out_denoised"]),
        )


@set_random_number_generator()
def test_mppca_flow(tmp_path, rng=None):
    S0 = 100 + 2 * rng.standard_normal((22, 23, 30, 20))
    data_path = tmp_path / "random_noise.nii.gz"
    save_nifti(data_path, S0, np.eye(4))

    mppca_flow = MPPCAFlow()
    mppca_flow.run(data_path, out_dir=tmp_path)
    assert_true(Path(mppca_flow.last_generated_outputs["out_denoised"]).is_file())
    assert_false(Path(mppca_flow.last_generated_outputs["out_sigma"]).is_file())

    mppca_flow._force_overwrite = True
    mppca_flow.run(data_path, return_sigma=True, pca_method="svd", out_dir=tmp_path)
    assert_true(Path(mppca_flow.last_generated_outputs["out_denoised"]).is_file())
    assert_true(Path(mppca_flow.last_generated_outputs["out_sigma"]).is_file())

    denoised_path = mppca_flow.last_generated_outputs["out_denoised"]
    denoised_data = load_nifti_data(denoised_path)
    assert_greater(denoised_data.min(), S0.min())
    assert_less(denoised_data.max(), S0.max())
    npt.assert_equal(np.round(denoised_data.mean()), 100)


def test_gibbs_flow(tmp_path):
    def generate_slice():
        Nori = 32
        image = np.zeros((6 * Nori, 6 * Nori))
        image[Nori : 2 * Nori, Nori : 2 * Nori] = 1
        image[Nori : 2 * Nori, 4 * Nori : 5 * Nori] = 1
        image[2 * Nori : 3 * Nori, Nori : 3 * Nori] = 1
        image[3 * Nori : 4 * Nori, 2 * Nori : 3 * Nori] = 2
        image[3 * Nori : 4 * Nori, 4 * Nori : 5 * Nori] = 1
        image[4 * Nori : 5 * Nori, 3 * Nori : 5 * Nori] = 3

        # Corrupt image with gibbs ringing
        c = np.fft.fft2(image)
        c = np.fft.fftshift(c)
        c_crop = c[48:144, 48:144]
        image_gibbs = abs(np.fft.ifft2(c_crop) / 4)
        return image_gibbs

    image4d = np.zeros((96, 96, 2, 2))
    image4d[:, :, 0, 0] = generate_slice()
    image4d[:, :, 1, 0] = generate_slice()
    image4d[:, :, 0, 1] = generate_slice()
    image4d[:, :, 1, 1] = generate_slice()
    data_path = tmp_path / "random_noise.nii.gz"
    save_nifti(data_path, image4d, np.eye(4))

    gibbs_flow = GibbsRingingFlow()
    gibbs_flow.run(data_path, out_dir=tmp_path)
    assert_true(Path(gibbs_flow.last_generated_outputs["out_unring"]).is_file())

    gibbs_flow = GibbsRingingFlow()
    gibbs_flow.run(data_path, device="cpu", out_dir=tmp_path, out_unring="cpu.nii.gz")
    unring = load_nifti_data(gibbs_flow.last_generated_outputs["out_unring"])
    expected = gibbs_removal(image4d, inplace=False, device="cpu")
    npt.assert_allclose(unring, expected, rtol=1e-6)


def test_select_denoising_method():
    method, _ = select_denoising_method(n_volumes=1, n_dwi=0, shell_snr={})
    npt.assert_equal(method, "nlmeans")
    method, _ = select_denoising_method(n_volumes=5, n_dwi=4, shell_snr={None: 50.0})
    npt.assert_equal(method, "nlmeans")
    method, _ = select_denoising_method(n_volumes=21, n_dwi=20, shell_snr={None: 50.0})
    npt.assert_equal(method, "mppca")
    method, _ = select_denoising_method(n_volumes=65, n_dwi=64, shell_snr={None: 3.0})
    npt.assert_equal(method, "mppca")
    method, _ = select_denoising_method(
        n_volumes=65, n_dwi=64, shell_snr={None: np.nan}
    )
    npt.assert_equal(method, "patch2self")
    method, _ = select_denoising_method(n_volumes=65, n_dwi=64, shell_snr={None: 20.0})
    npt.assert_equal(method, "patch2self")
    method, _ = select_denoising_method(
        n_volumes=21, n_dwi=20, shell_snr={None: 20.0}, min_directions=10
    )
    npt.assert_equal(method, "patch2self")
    method, _ = select_denoising_method(
        n_volumes=65, n_dwi=64, shell_snr={None: 3.0}, min_snr=2.0
    )
    npt.assert_equal(method, "patch2self")
    method, reason = select_denoising_method(
        n_volumes=129, n_dwi=128, shell_snr={1000: 20.0, 3000: 4.0}
    )
    npt.assert_equal(method, "mppca")
    npt.assert_equal(reason, "estimated SNR 4.0 at b=3000 < 5.0")
    method, reason = select_denoising_method(
        n_volumes=129, n_dwi=128, shell_snr={1000: 20.0, 3000: 6.0}
    )
    npt.assert_equal(method, "patch2self")
    npt.assert_equal(
        reason,
        "128 diffusion-weighted volumes, estimated SNR 20.0 at b=1000, 6.0 at b=3000",
    )


@set_random_number_generator()
def test_choose_denoising_method(rng=None):
    data = rng.normal(100, 1, size=(10, 10, 10, 40)).astype(np.float32)
    bvals = np.r_[0, np.full(39, 1000.0)]
    npt.assert_equal(choose_denoising_method(data=data, bvals=bvals)[0], "patch2self")
    method, reason = choose_denoising_method(data=data, bvals=None)
    npt.assert_equal(method, "mppca")
    npt.assert_equal(reason, "no b-values file for 'patch2self'")
    npt.assert_equal(
        choose_denoising_method(data=data, bvals=bvals, min_directions=50)[0],
        "mppca",
    )
    npt.assert_equal(
        choose_denoising_method(data=data[..., 0], bvals=None)[0], "nlmeans"
    )
    method, reason = choose_denoising_method(
        data=data, bvals=np.r_[np.zeros(15), np.full(25, 1000.0)]
    )
    npt.assert_equal(method, "mppca")
    npt.assert_equal(reason, "25 diffusion-weighted volumes < 30")
    noisy = np.zeros((20, 20, 10, 40), dtype=np.float32)
    noisy[5:15, 5:15, 2:8, :20] = 100
    noisy[5:15, 5:15, 2:8, 20:] = 5
    noisy = gaussian_filter(noisy, sigma=(2, 2, 2, 0))
    noisy += 2 * rng.standard_normal(noisy.shape).astype(np.float32)
    two_shells = np.r_[0, np.full(19, 1000.0), np.full(20, 3000.0)]
    snr = estimate_shell_snr(data=noisy, bvals=two_shells)
    npt.assert_equal(sorted(snr), [1000, 3000])
    assert_greater(snr[1000], 5 * snr[3000])
    method, reason = choose_denoising_method(
        data=noisy, bvals=two_shells, min_directions=10, min_snr=snr[3000] + 0.1
    )
    npt.assert_equal(method, "mppca")
    assert_true(reason.endswith(f"at b=3000 < {snr[3000] + 0.1}"))
    method, reason = choose_denoising_method(data=data, bvals=bvals, method="NLMeans")
    npt.assert_equal(method, "nlmeans")
    npt.assert_equal(reason, "requested in the configuration")


@set_random_number_generator()
def test_estimate_dwi_snr(rng=None):
    data = np.zeros((20, 20, 10, 6), dtype=np.float32)
    data[5:15, 5:15, 2:8, :] = 100
    data = gaussian_filter(data, sigma=(2, 2, 2, 0))
    data += 2 * rng.standard_normal(data.shape).astype(np.float32)
    b0s_mask = np.array([True, False, False, False, False, False])
    snr = estimate_dwi_snr(data=data, b0s_mask=b0s_mask)
    assert_greater(snr, 10)
    assert_less(snr, 50)
    assert_true(np.isnan(estimate_dwi_snr(data=data, b0s_mask=np.ones(6, bool))))
    bvals = np.array([0, 1000, 1000, 1010, 2000, 2000])
    snr = estimate_shell_snr(data=data, bvals=bvals)
    npt.assert_equal(sorted(snr), [1000, 2000])
    npt.assert_allclose(
        snr[1000], estimate_dwi_snr(data=data[..., 1:4], b0s_mask=np.zeros(3, bool))
    )
    npt.assert_equal(list(estimate_shell_snr(data=data, bvals=None)), [None])
    npt.assert_equal(estimate_shell_snr(data=data, bvals=np.zeros(6)), {})


@set_random_number_generator()
def test_denoise_flow(tmp_path, rng=None):
    data = 100 + 2 * rng.standard_normal((22, 23, 10, 20))
    data_path = tmp_path / "few_dirs.nii.gz"
    save_nifti(data_path, data, np.eye(4))
    bvals = np.r_[0, np.full(19, 1000)]
    bval_path = tmp_path / "few_dirs.bval"
    np.savetxt(bval_path, bvals)

    flow = DenoiseFlow()
    flow.run(data_path, bvalues_files=bval_path, out_dir=tmp_path)
    denoised_path = Path(flow.last_generated_outputs["out_denoised"])
    assert_true(denoised_path.is_file())
    npt.assert_equal(load_nifti_data(denoised_path).shape, data.shape)

    flow = DenoiseFlow()
    flow.run(data_path, out_dir=tmp_path / "no_bvals")
    assert_true(Path(flow.last_generated_outputs["out_denoised"]).is_file())

    flow = DenoiseFlow()
    flow.run(data_path, method="nlmeans", out_dir=tmp_path / "nlmeans")
    assert_true(Path(flow.last_generated_outputs["out_denoised"]).is_file())

    data3d_path = tmp_path / "vol.nii.gz"
    save_nifti(data3d_path, data[..., 0], np.eye(4))
    flow = DenoiseFlow()
    flow.run(data3d_path, out_dir=tmp_path / "vol")
    assert_true(Path(flow.last_generated_outputs["out_denoised"]).is_file())

    flow = DenoiseFlow()
    with pytest.raises(SystemExit):
        flow.run(data_path, method="patch2self", out_dir=tmp_path / "p2s")
    flow = DenoiseFlow()
    with pytest.raises(SystemExit):
        flow.run(data_path, method="unknown", out_dir=tmp_path / "unknown")


@set_random_number_generator()
def test_denoise_flow_multiple_inputs(tmp_path, rng=None):
    bvals = np.r_[0, np.full(19, 1000)]
    for subject in ("sub-01", "sub-02"):
        sub_dir = tmp_path / subject
        sub_dir.mkdir()
        data = 100 + 2 * rng.standard_normal((12, 12, 8, 20))
        save_nifti(sub_dir / "dwi.nii.gz", data, np.eye(4))
        np.savetxt(sub_dir / "dwi.bval", bvals)

    flow = DenoiseFlow(output_strategy="append")
    flow.run(
        str(tmp_path / "sub-*" / "dwi.nii.gz"),
        bvalues_files=str(tmp_path / "sub-*" / "dwi.bval"),
        out_dir="denoised",
    )
    for subject in ("sub-01", "sub-02"):
        out_path = tmp_path / subject / "denoised" / "dwi_denoised.nii.gz"
        assert_true(out_path.is_file())

    flow = DenoiseFlow()
    with pytest.raises(SystemExit):
        flow.run(
            str(tmp_path / "sub-*" / "dwi.nii.gz"),
            bvalues_files=tmp_path / "sub-01" / "dwi.bval",
            out_dir=tmp_path / "mismatch",
        )

    flow = DenoiseFlow()
    with pytest.raises(SystemExit):
        flow.run(
            tmp_path / "sub-01" / "dwi.nii.gz",
            bvalues_files=tmp_path / "missing.bval",
            out_dir=tmp_path / "missing",
        )


@set_random_number_generator()
def test_denoise_flow_auto_without_bvals(tmp_path, rng=None):
    data = 100 + 2 * rng.standard_normal((12, 12, 8, 20))
    data_path = tmp_path / "dwi.nii.gz"
    save_nifti(data_path, data, np.eye(4))

    flow = DenoiseFlow()
    flow.run(data_path, min_directions=10, min_snr=1.0, out_dir=tmp_path)
    assert_true(Path(flow.last_generated_outputs["out_denoised"]).is_file())


@needs_sklearn
def test_denoise_flow_patch2self(tmp_path):
    data_path, fbvals, _ = get_fnames()
    flow = DenoiseFlow()
    flow.run(
        data_path,
        bvalues_files=fbvals,
        method="patch2self",
        min_directions=10,
        out_dir=tmp_path,
    )
    assert_true(Path(flow.last_generated_outputs["out_denoised"]).is_file())


@set_random_number_generator(7)
def test_mppca_flow_mask(tmp_path, rng=None):
    data = 100 + 20 * rng.standard_normal((16, 15, 12, 40))
    data_path = tmp_path / "dwi.nii.gz"
    save_nifti(data_path, data, np.eye(4))
    mask = np.zeros(data.shape[:3], dtype=np.uint8)
    mask[5:11, 4:10, 3:9] = 1
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, mask, np.eye(4))
    inside = mask.astype(bool)

    for flow_cls, extra in ((MPPCAFlow, {}), (DenoiseFlow, {"method": "mppca"})):
        full_flow = flow_cls()
        full_flow.run(
            data_path, out_dir=tmp_path / f"{flow_cls.__name__}_full", **extra
        )
        full = load_nifti_data(full_flow.last_generated_outputs["out_denoised"])

        flow = flow_cls()
        flow.run(
            data_path,
            mask_files=mask_path,
            out_dir=tmp_path / f"{flow_cls.__name__}_mask",
            **extra,
        )
        masked = load_nifti_data(flow.last_generated_outputs["out_denoised"])
        npt.assert_array_almost_equal(masked[inside], full[inside], decimal=4)
        npt.assert_array_almost_equal(masked[~inside], data[~inside], decimal=4)

    bad_mask_path = tmp_path / "bad_mask.nii.gz"
    save_nifti(bad_mask_path, np.ones((4, 4, 4), dtype=np.uint8), np.eye(4))
    flow = MPPCAFlow()
    with pytest.raises(SystemExit):
        flow.run(data_path, mask_files=bad_mask_path, out_dir=tmp_path / "bad")


@set_random_number_generator(11)
def test_lpca_flow_mask(tmp_path, rng=None):
    n_vols = 20
    bvals = np.r_[0, np.full(n_vols - 1, 1000)]
    bvecs = rng.standard_normal((n_vols, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1)[:, None]
    bvecs[0] = 0
    bval_path = tmp_path / "dwi.bval"
    bvec_path = tmp_path / "dwi.bvec"
    np.savetxt(bval_path, bvals)
    np.savetxt(bvec_path, bvecs.T)

    data = 100 + 20 * rng.standard_normal((12, 11, 10, n_vols))
    data_path = tmp_path / "dwi.nii.gz"
    save_nifti(data_path, data, np.eye(4))
    mask = np.zeros(data.shape[:3], dtype=np.uint8)
    mask[4:8, 3:8, 3:7] = 1
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, mask, np.eye(4))
    inside = mask.astype(bool)

    kwargs = {"sigma": 20.0, "patch_radius": 1}
    full_flow = LPCAFlow()
    full_flow.run(data_path, bval_path, bvec_path, out_dir=tmp_path / "full", **kwargs)
    full = load_nifti_data(full_flow.last_generated_outputs["out_denoised"])

    flow = LPCAFlow()
    flow.run(
        data_path,
        bval_path,
        bvec_path,
        mask_files=mask_path,
        num_threads=2,
        out_dir=tmp_path / "mask",
        **kwargs,
    )
    masked = load_nifti_data(flow.last_generated_outputs["out_denoised"])
    npt.assert_array_almost_equal(masked[inside], full[inside], decimal=4)
    npt.assert_array_almost_equal(masked[~inside], data[~inside], decimal=4)


@set_random_number_generator(13)
def test_mppca_flow_mask_count_mismatch(tmp_path, rng=None):
    for subject in ("sub-01", "sub-02"):
        sub_dir = tmp_path / subject
        sub_dir.mkdir()
        data = 100 + 2 * rng.standard_normal((8, 8, 8, 20))
        save_nifti(sub_dir / "dwi.nii.gz", data, np.eye(4))
    mask_path = tmp_path / "mask.nii.gz"
    save_nifti(mask_path, np.ones((8, 8, 8), dtype=np.uint8), np.eye(4))

    flow = MPPCAFlow()
    with pytest.raises(SystemExit):
        flow.run(
            str(tmp_path / "sub-*" / "dwi.nii.gz"),
            mask_files=mask_path,
            out_dir=tmp_path / "out",
        )
