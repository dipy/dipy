from ast import literal_eval
from pathlib import Path
import sys
from warnings import warn

import nibabel as nib
import numpy as np

from dipy.core.gradients import (
    gradient_table,
    gradient_table_from_bvals_bvecs,
    mask_non_weighted_bvals,
    unique_bvals_tolerance,
)
from dipy.core.ndindex import ndindex
from dipy.core.sphere import HemiSphere
from dipy.data import default_sphere, get_sphere
from dipy.direction.peaks import (
    peak_directions,
    peaks_from_model,
    reshape_peaks_for_visualization,
)
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti, load_nifti_data, save_nifti
from dipy.io.peaks import (
    load_pam,
    niftis_to_pam,
    pam_to_niftis,
    save_pam,
    tensor_to_pam,
)
from dipy.io.utils import nifti1_symmat
from dipy.reconst import mapmri
from dipy.reconst.csdeconv import (
    ConstrainedSDTModel,
    ConstrainedSphericalDeconvModel,
    auto_response_ssst,
)
from dipy.reconst.dki import DiffusionKurtosisModel, split_dki_param
from dipy.reconst.dsi import DiffusionSpectrumDeconvModel, DiffusionSpectrumModel
from dipy.reconst.dti import (
    TensorModel,
    axial_diffusivity,
    color_fa,
    fractional_anisotropy,
    geodesic_anisotropy,
    lower_triangular,
    mean_diffusivity,
    mode as get_mode,
    radial_diffusivity,
)
from dipy.reconst.forecast import ForecastModel
from dipy.reconst.fwdti import FreeWaterTensorModel, common_fit_methods
from dipy.reconst.gqi import GeneralizedQSamplingModel
from dipy.reconst.ivim import IvimModel
from dipy.reconst.mcsd import (
    MultiShellDeconvModel,
    multi_shell_fiber_response,
    response_from_mask_msmt,
)
from dipy.reconst.odffp import OdffpDictionary, OdffpModel, odffp_peaks
from dipy.reconst.rumba import RumbaSDModel
from dipy.reconst.sfm import SparseFascicleModel
from dipy.reconst.shm import (
    CsaOdfModel,
    OpdtModel,
    QballModel,
    anisotropic_power,
    normalize_data,
    order_from_ncoef,
    smooth_pinv,
    sph_harm_lookup,
)
from dipy.segment.tissue import TissueClassifierHMRF
from dipy.sims.force import DEFAULT_FORCE_SEED
from dipy.utils.deprecator import deprecated_params, warning_for_keywords
from dipy.utils.logging import logger
from dipy.workflows.workflow import Workflow


class ReconstMAPMRIFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "mapmri"

    def run(
        self,
        data_files,
        bvals_files,
        bvecs_files,
        small_delta,
        big_delta,
        b0_threshold=50.0,
        laplacian=True,
        positivity=True,
        bval_threshold=2000,
        save_metrics=(),
        laplacian_weighting=0.05,
        radial_order=6,
        sphere_name=None,
        relative_peak_threshold=0.5,
        min_separation_angle=25,
        npeaks=5,
        normalize_peaks=False,
        extract_pam_values=False,
        out_dir="",
        out_rtop="rtop.nii.gz",
        out_lapnorm="lapnorm.nii.gz",
        out_msd="msd.nii.gz",
        out_qiv="qiv.nii.gz",
        out_rtap="rtap.nii.gz",
        out_rtpp="rtpp.nii.gz",
        out_ng="ng.nii.gz",
        out_perng="perng.nii.gz",
        out_parng="parng.nii.gz",
        out_pam="mapmri_peaks.pam5",
        out_peaks_dir="mapmri_peaks_dirs.nii.gz",
        out_peaks_values="mapmri_peaks_values.nii.gz",
        out_peaks_indices="mapmri_peaks_indices.nii.gz",
    ):
        """Workflow for fitting the MAPMRI model (with optional Laplacian
        regularization). Generates rtop, lapnorm, msd, qiv, rtap, rtpp,
        non-gaussian (ng), parallel ng, perpendicular ng saved in a nifti
        format in input files provided by `data_files` and saves the nifti
        files to an output directory specified by `out_dir`.

        In order for the MAPMRI workflow to work in the way
        intended either the Laplacian or positivity or both must
        be set to True.

        Parameters
        ----------
        data_files : string or Path
            Path to the input volume.
        bvals_files : string or Path
            Path to the bval files.
        bvecs_files : string or Path
            Path to the bvec files.
        small_delta : float
            Small delta value used in generation of gradient table of provided
            bval and bvec.
        big_delta : float
            Big delta value used in generation of gradient table of provided
            bval and bvec.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        laplacian : bool, optional
            Regularize using the Laplacian of the MAP-MRI basis.
        positivity : bool, optional
            Constrain the propagator to be positive.
        bval_threshold : float, optional
            Sets the b-value threshold to be used in the scale factor
            estimation. In order for the estimated non-Gaussianity to have
            meaning this value should set to a lower value (b<2000 s/mm^2)
            such that the scale factors are estimated on signal points that
            reasonably represent the spins at Gaussian diffusion.
        save_metrics : variable string, optional
            List of metrics to save.
            Possible values: rtop, laplacian_signal, msd, qiv, rtap, rtpp,
            ng, perng, parng
        laplacian_weighting : float, optional
            Weighting value used in fitting the MAPMRI model in the Laplacian
            and both model types.
        radial_order : unsigned int, optional
            Even value used to set the order of the basis.
        sphere_name : string, optional
            Sphere name on which to reconstruct the fODFs.
        relative_peak_threshold : float, optional
            Only return peaks greater than ``relative_peak_threshold * m``
            where m is the largest peak.
        min_separation_angle : float, optional
            The minimum distance between directions. If two peaks are too close
            only the larger of the two is returned.
        npeaks : int, optional
            Maximum number of peaks found.
        normalize_peaks : bool, optional
            If true, all peak values are calculated relative to `max(odf)`.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        out_dir : string or Path, optional
            Output directory.
        out_rtop : string, optional
            Name of the rtop to be saved.
        out_lapnorm : string, optional
            Name of the norm of Laplacian signal to be saved.
        out_msd : string, optional
            Name of the msd to be saved.
        out_qiv : string, optional
            Name of the qiv to be saved.
        out_rtap : string, optional
            Name of the rtap to be saved.
        out_rtpp : string, optional
            Name of the rtpp to be saved.
        out_ng : string, optional
            Name of the Non-Gaussianity to be saved.
        out_perng :  string, optional
            Name of the Non-Gaussianity perpendicular to be saved.
        out_parng : string, optional
            Name of the Non-Gaussianity parallel to be saved.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.

        """
        io_it = self.get_io_iterator()
        for (
            dwi,
            bval,
            bvec,
            out_rtop,
            out_lapnorm,
            out_msd,
            out_qiv,
            out_rtap,
            out_rtpp,
            out_ng,
            out_perng,
            out_parng,
            opam,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
        ) in io_it:
            logger.info(f"Computing MAPMRI metrics for {dwi}")
            data, affine = load_nifti(dwi)

            bvals, bvecs = read_bvals_bvecs(bval, bvec)
            # If all b-values are smaller or equal to the b0 threshold, it is
            # assumed that no thresholding is requested
            if any(mask_non_weighted_bvals(bvals, b0_threshold)):
                if b0_threshold < bvals.min():
                    warn(
                        f"b0_threshold (value: {b0_threshold}) is too low, "
                        "increase your b0_threshold. It should be higher than the "
                        f"first b0 value ({bvals.min()}).",
                        stacklevel=2,
                    )
            gtab = gradient_table(
                bvals=bvals,
                bvecs=bvecs,
                small_delta=small_delta,
                big_delta=big_delta,
                b0_threshold=b0_threshold,
            )

            if not save_metrics:
                save_metrics = [
                    "rtop",
                    "laplacian_signal",
                    "msd",
                    "qiv",
                    "rtap",
                    "rtpp",
                    "ng",
                    "perng",
                    "parng",
                ]

            kwargs = {
                "laplacian_regularization": laplacian,
                "positivity_constraint": positivity,
            }
            map_model_aniso = mapmri.MapmriModel(
                gtab,
                radial_order=radial_order,
                laplacian_weighting=laplacian_weighting,
                bval_threshold=bval_threshold,
                **kwargs,
            )
            mapfit_aniso = map_model_aniso.fit(data)

            for name, fname, func in [
                ("rtop", out_rtop, mapfit_aniso.rtop),
                (
                    "laplacian_signal",
                    out_lapnorm,
                    mapfit_aniso.norm_of_laplacian_signal,
                ),
                ("msd", out_msd, mapfit_aniso.msd),
                ("qiv", out_qiv, mapfit_aniso.qiv),
                ("rtap", out_rtap, mapfit_aniso.rtap),
                ("rtpp", out_rtpp, mapfit_aniso.rtpp),
                ("ng", out_ng, mapfit_aniso.ng),
                ("perng", out_perng, mapfit_aniso.ng_perpendicular),
                ("parng", out_parng, mapfit_aniso.ng_parallel),
            ]:
                if name in save_metrics:
                    r = func()
                    save_nifti(fname, r.astype(np.float32), affine)

            logger.info(f"MAPMRI saved in {Path(out_dir).resolve()}")

            sphere = default_sphere
            if sphere_name:
                sphere = get_sphere(sphere_name)

            shape = data.shape[:-1]
            peak_dirs = np.zeros(shape + (npeaks, 3))
            peak_values = np.zeros(shape + (npeaks,))
            peak_indices = np.zeros((shape + (npeaks,)), dtype=np.int32)
            peak_indices.fill(-1)

            odf = mapfit_aniso.odf(sphere)
            for idx in ndindex(shape):
                # Get peaks of odf
                direction, pk, ind = peak_directions(
                    odf[idx],
                    sphere,
                    relative_peak_threshold=relative_peak_threshold,
                    min_separation_angle=min_separation_angle,
                )

                # Calculate peak metrics
                if pk.shape[0] != 0:
                    n = min(npeaks, pk.shape[0])

                    peak_dirs[idx][:n] = direction[:n]
                    peak_indices[idx][:n] = ind[:n]
                    peak_values[idx][:n] = pk[:n]

                    if normalize_peaks:
                        peak_values[idx][:n] /= pk[0]
                        peak_dirs[idx] *= peak_values[idx][:, None]

            pam = niftis_to_pam(
                affine, peak_dirs, peak_values, peak_indices, odf=odf, sphere=sphere
            )
            save_pam(opam, pam)

            if extract_pam_values:
                pam_to_niftis(
                    pam,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    reshape_dirs=True,
                )


class ReconstPowermapFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "powermap"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        *,
        shm_files=None,
        sh_order_max=8,
        b0_threshold=50.0,
        bvecs_tol=0.01,
        norm_factor=0.00001,
        power=2,
        non_negative=True,
        smooth=0.0,
        sh_basis="descoteaux07",
        out_dir="",
        out_powermap="powermap.nii.gz",
    ):
        """Workflow for generating anisotropic powermap from diffusion data.

        This workflow generates an anisotropic powermap as introduced by
        :footcite:t:`DellAcqua2014`. The anisotropic powermap can be used as a
        pseudo-T1 for tissue classification when a T1 image is not available.

        The anisotropic powermap is computed by extracting the anisotropic power
        from the spherical harmonic coefficients.

        Parameters
        ----------
        input_files : string or Path
            Path to the input diffusion volumes. This path may contain wildcards
            to process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvectors files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once.
        shm_files : string or Path, optional
            Path to the spherical harmonic coefficient files. This file may be a nifti
            file (shm.nii.gz) containing the SH coefficients or a pam file (``*.pam5``)
            containing the SH coefficients.
        sh_order_max : int, optional
            Maximum spherical harmonic order.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Threshold used to check that norm(bvec) = 1 +/- bvecs_tol.
        norm_factor : float, optional
            The value to normalize the ap values.
        power : int, optional
            The degree to which power maps are calculated.
        non_negative : bool, optional
            Whether to rectify the resulting map to be non-negative.
        smooth : float, optional
            The amount of smoothing to apply to the SH coefficients before
            computing the anisotropic powermap. This is a smoothing factor
            applied to the SH coefficients, which can help reduce noise in the
            resulting powermap. A value of 0.0 means no smoothing is applied.
        sh_basis : string, optional
            The spherical harmonic basis to use for the computation.
        out_dir : string or Path, optional
            Output directory. Default is current directory.
        out_powermap : string, optional
            Name of the anisotropic powermap volume to be saved.

        References
        ----------
        .. footbibliography::
        """
        io_it = self.get_io_iterator()

        for (
            dwi,
            bval,
            bvec,
            mask,
            out_powermap,
        ) in io_it:
            logger.info(f"Computing Anisotropic Powermap from {dwi}...")
            data, affine = load_nifti(dwi)
            bvals, bvecs = read_bvals_bvecs(bval, bvec)

            mask_data = load_nifti_data(mask)
            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )
            if shm_files is not None:
                shm_path = Path(shm_files)
                if shm_path.suffix == ".pam5":
                    logger.info(f"Loading SH coefficients from {shm_files}...")
                    pam = load_pam(shm_files)
                    if not hasattr(pam, "shm_coeff") or not isinstance(
                        pam.shm_coeff, np.ndarray
                    ):
                        raise ValueError(
                            "The SH coefficients in the PAM file are not found."
                        )
                    shm_coeff_data = pam.shm_coeff
                elif shm_path.suffix in [".nii", ".gz"] or str(shm_path).endswith(
                    ".nii.gz"
                ):
                    logger.info(f"Loading SH coefficients from {shm_files}...")
                    shm_coeff_data = load_nifti_data(shm_files)
                else:
                    raise ValueError(
                        "The SH coefficients file must be a PAM file (*.pam5) "
                        "or a NIfTI file (*.nii or *.nii.gz)."
                    )
            else:
                gtab2 = gradient_table_from_bvals_bvecs(
                    gtab.bvals[np.where(1 - gtab.b0s_mask)[0]],
                    gtab.bvecs[np.where(1 - gtab.b0s_mask)[0]],
                )
                normed_data = normalize_data(data, gtab.b0s_mask)
                normed_data = normed_data[..., np.where(1 - gtab.b0s_mask)[0]]

                normed_data = normed_data * mask_data[..., None]

                signal_native_pts = HemiSphere(xyz=gtab2.bvecs)
                if sh_basis not in sph_harm_lookup:
                    logger.warning(
                        f"sh_basis {sh_basis} not found in sph_harm_lookup. "
                        "Using 'descoteaux07' instead."
                    )
                    sh_basis = "descoteaux07"
                sph_harm_basis = sph_harm_lookup.get(sh_basis)

                Ba, m, n = sph_harm_basis(
                    sh_order_max, signal_native_pts.theta, signal_native_pts.phi
                )
                L = -n * (n + 1)
                invB = smooth_pinv(Ba, np.sqrt(smooth) * L)

                # fit SH basis to DWI signal
                shm_coeff_data = np.dot(normed_data, invB.T)

            powermap = anisotropic_power(
                shm_coeff_data,
                norm_factor=norm_factor,
                power=power,
                non_negative=non_negative,
            )
            logger.info(f"Saving anisotropic powermap to {out_powermap}...")
            save_nifti(out_powermap, powermap.astype(np.float32), affine)
            logger.info("Anisotropic powermap saved successfully!")


class ReconstDtiFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "dti"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        fit_method="WLS",
        b0_threshold=50,
        bvecs_tol=0.01,
        npeaks=1,
        sigma=None,
        save_metrics=None,
        nifti_tensor=True,
        extract_pam_values=False,
        out_dir="",
        out_tensor="tensors.nii.gz",
        out_fa="fa.nii.gz",
        out_ga="ga.nii.gz",
        out_rgb="rgb.nii.gz",
        out_md="md.nii.gz",
        out_ad="ad.nii.gz",
        out_rd="rd.nii.gz",
        out_mode="mode.nii.gz",
        out_evec="evecs.nii.gz",
        out_eval="evals.nii.gz",
        out_pam="peaks.pam5",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_sphere="sphere.txt",
        out_qa="qa.nii.gz",
        out_s0="s0.nii.gz",
    ):
        """Workflow for tensor reconstruction and for computing DTI metrics
        using Weighted  Least-Squares.

        Performs a tensor reconstruction :footcite:p:`Basser1994b`,
        :footcite:p:`Basser1996` on the files by 'globing' ``input_files`` and
        saves the DTI metrics in a directory specified by ``out_dir``.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvectors files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once.
        fit_method : string, optional
            can be one of the following:
            'WLS' for weighted least squares :footcite:p:`Chung2006`
            'LS' or 'OLS' for ordinary least squares :footcite:p:`Chung2006`
            'NLLS' for non-linear least-squares
            'RT' or 'restore' or 'RESTORE' for RESTORE robust tensor fitting
            :footcite:p:`Chang2005`.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Threshold used to check that norm(bvec) = 1 +/- bvecs_tol
        npeaks : int, optional
            Number of peaks/eigen vectors to save in each voxel. DTI generates
            3 eigen values and eigen vectors. The principal eigenvector is
            saved by default.
        sigma : float, optional
            An estimate of the variance. :footcite:t:`Chang2005` recommend to
            use 1.5267 * std(background_noise), where background_noise is
            estimated from some part of the image known to contain no signal
            (only noise) b-vectors are unit vectors.
        save_metrics : variable string, optional
            List of metrics to save.
            Possible values: fa, ga, rgb, md, ad, rd, mode, tensor, evec, eval, s0
        nifti_tensor : bool, optional
            Whether the tensor is saved in the standard Nifti format or in an
            alternate format that is used by other software (e.g., FSL): a
            4-dimensional volume (shape (i, j, k, 6)) with
            Dxx, Dxy, Dxz, Dyy, Dyz, Dzz on the last dimension.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        out_dir : string or Path, optional
            Output directory.
        out_tensor : string, optional
            Name of the tensors volume to be saved.
            Per default, this will be saved following the nifti standard:
            with the tensor elements as Dxx, Dxy, Dyy, Dxz, Dyz, Dzz on the
            last (5th) dimension of the volume (shape: (i, j, k, 1, 6)). If
            `nifti_tensor` is False, this will be saved in an alternate format
            that is used by other software (e.g., FSL): a
            4-dimensional volume (shape (i, j, k, 6)) with Dxx, Dxy, Dxz, Dyy,
            Dyz, Dzz on the last dimension.
        out_fa : string, optional
            Name of the fractional anisotropy volume to be saved.
        out_ga : string, optional
            Name of the geodesic anisotropy volume to be saved.
        out_rgb : string, optional
            Name of the color fa volume to be saved.
        out_md : string, optional
            Name of the mean diffusivity volume to be saved.
        out_ad : string, optional
            Name of the axial diffusivity volume to be saved.
        out_rd : string, optional
            Name of the radial diffusivity volume to be saved.
        out_mode : string, optional
            Name of the mode volume to be saved.
        out_evec : string, optional
            Name of the eigenvectors volume to be saved.
        out_eval : string, optional
            Name of the eigenvalues to be saved.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.
        out_qa : string, optional
            Name of the Quantitative Anisotropy to be saved.
        out_s0 : string, optional
            Name of the S0 estimate to be saved.

        References
        ----------
        .. footbibliography::

        """
        save_metrics = save_metrics or []

        io_it = self.get_io_iterator()

        for (
            dwi,
            bval,
            bvec,
            mask,
            otensor,
            ofa,
            oga,
            orgb,
            omd,
            oad,
            orad,
            omode,
            oevecs,
            oevals,
            opam,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            osphere,
            oqa,
            os0,
        ) in io_it:
            logger.info(f"Computing DTI metrics for {dwi}")
            data, affine = load_nifti(dwi)

            if mask is not None:
                mask = load_nifti_data(mask).astype(bool)

            optional_args = {}
            if fit_method in ["RT", "restore", "RESTORE", "NLLS"]:
                optional_args["sigma"] = sigma
            if "s0" in save_metrics or not save_metrics:
                optional_args["return_S0_hat"] = True

            tenfit, tenmodel, _ = self.get_fitted_tensor(
                data,
                mask,
                bval,
                bvec,
                b0_threshold=b0_threshold,
                bvecs_tol=bvecs_tol,
                fit_method=fit_method,
                optional_args=optional_args,
            )

            if not save_metrics:
                save_metrics = [
                    "fa",
                    "md",
                    "rd",
                    "ad",
                    "ga",
                    "rgb",
                    "mode",
                    "evec",
                    "eval",
                    "tensor",
                    "s0",
                ]

            FA = fractional_anisotropy(tenfit.evals)
            FA[np.isnan(FA)] = 0
            FA = np.clip(FA, 0, 1)

            if "tensor" in save_metrics:
                tensor_vals = lower_triangular(tenfit.quadratic_form)

                if nifti_tensor:
                    ten_img = nifti1_symmat(tensor_vals, affine=affine)
                else:
                    alt_order = [0, 1, 3, 2, 4, 5]
                    ten_img = nib.Nifti1Image(
                        tensor_vals[..., alt_order].astype(np.float32), affine
                    )

                nib.save(ten_img, otensor)

            if "fa" in save_metrics:
                save_nifti(ofa, FA.astype(np.float32), affine)

            if "ga" in save_metrics:
                GA = geodesic_anisotropy(tenfit.evals)
                save_nifti(oga, GA.astype(np.float32), affine)

            if "rgb" in save_metrics:
                RGB = color_fa(FA, tenfit.evecs)
                save_nifti(orgb, RGB, affine, as_decfa=True)

            if "md" in save_metrics:
                MD = mean_diffusivity(tenfit.evals)
                save_nifti(omd, MD.astype(np.float32), affine)

            if "ad" in save_metrics:
                AD = axial_diffusivity(tenfit.evals)
                save_nifti(oad, AD.astype(np.float32), affine)

            if "rd" in save_metrics:
                RD = radial_diffusivity(tenfit.evals)
                save_nifti(orad, RD.astype(np.float32), affine)

            if "mode" in save_metrics:
                MODE = get_mode(tenfit.quadratic_form)
                save_nifti(omode, MODE.astype(np.float32), affine)

            if "evec" in save_metrics:
                save_nifti(oevecs, tenfit.evecs.astype(np.float32), affine)

            if "eval" in save_metrics:
                save_nifti(oevals, tenfit.evals.astype(np.float32), affine)

            if "s0" in save_metrics:
                if hasattr(tenfit, "S0_hat"):
                    save_nifti(os0, tenfit.S0_hat.astype(np.float32), affine)
                else:
                    warn(
                        "S0 estimate not available for this fit method. "
                        "Please use a different fit method or set "
                        "`return_S0_hat=True`.",
                        stacklevel=2,
                    )

            if save_metrics:
                msg = f"DTI metrics saved to {Path(out_dir).resolve()}"
                logger.info(msg)
                for metric in save_metrics:
                    logger.info(self.last_generated_outputs[f"out_{metric}"])

            pam = tensor_to_pam(
                tenfit.evals.astype(np.float32),
                tenfit.evecs.astype(np.float32),
                affine,
                sphere=default_sphere,
                generate_peaks_indices=False,
                npeaks=npeaks,
            )

            save_pam(opam, pam)

            if extract_pam_values:
                pam_to_niftis(
                    pam,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_sphere=osphere,
                    fname_qa=oqa,
                    reshape_dirs=True,
                )

    def get_fitted_tensor(
        self,
        data,
        mask,
        bval,
        bvec,
        b0_threshold=50,
        bvecs_tol=0.01,
        fit_method="WLS",
        optional_args=None,
    ):
        logger.info("Tensor estimation...")
        bvals, bvecs = read_bvals_bvecs(bval, bvec)
        gtab = gradient_table(
            bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
        )

        tenmodel = TensorModel(gtab, fit_method=fit_method, **optional_args)
        tenfit = tenmodel.fit(data, mask=mask)

        return tenfit, tenmodel, gtab


class ReconstDsiFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "dsi"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        qgrid_size=17,
        r_start=2.1,
        r_end=6.0,
        r_step=0.2,
        filter_width=32,
        remove_convolution=False,
        normalize_peaks=False,
        sphere_name=None,
        relative_peak_threshold=0.5,
        min_separation_angle=25,
        sh_order_max=8,
        extract_pam_values=False,
        parallel=False,
        num_processes=None,
        out_dir="",
        out_pam="peaks.pam5",
        out_shm="shm.nii.gz",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_gfa="gfa.nii.gz",
        out_sphere="sphere.txt",
        out_b="B.nii.gz",
        out_qa="qa.nii.gz",
    ):
        """Diffusion Spectrum Imaging (DSI) reconstruction workflow.

        In DSI, the diffusion signal is sampled on a Cartesian grid in q-space.
        When using remove_convolution=True, the convolution on the DSI propagator that
        is caused by the truncation of the q-space in the DSI sampling is removed.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvectors files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once.
        qgrid_size : int, optional
            has to be an odd number. Sets the size of the q_space grid.
            For example if qgrid_size is 17 then the shape of the grid will be
            ``(17, 17, 17)``.
        r_start : float, optional
            ODF is sampled radially in the PDF. This parameters shows where the
            sampling should start.
        r_end : float, optional
            Radial endpoint of ODF sampling
        r_step : float, optional
            Step size of the ODf sampling from r_start to r_end
        filter_width : float, optional
            Strength of the hanning filter
        remove_convolution : bool, optional
            Whether to remove the convolution on the DSI propagator that is
            caused by the truncation of the q-space in the DSI sampling.
        normalize_peaks : bool, optional
            Whether to normalize the peaks
        sphere_name : string, optional
            Sphere name on which to reconstruct the fODFs.
        relative_peak_threshold : float, optional
            Only return peaks greater than ``relative_peak_threshold * m``
            where m is the largest peak.
        min_separation_angle : float, optional
            The minimum distance between directions. If two peaks are too close
            only the larger of the two is returned.
        sh_order_max : int, optional
            Spherical harmonics order (l) used in the DKI fit.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        parallel : bool, optional
            Whether to use parallelization in peak-finding during the
            calibration procedure.
        num_processes : int, optional
            If `parallel` is True, the number of subprocesses to use
            (default multiprocessing.cpu_count()). If < 0 the maximal number
            of cores minus ``num_processes + 1`` is used (enter -1 to use as
            many cores as possible). 0 raises an error.
        out_dir : string or Path, optional
            Output directory.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_shm : string, optional
            Name of the spherical harmonics volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_gfa : string, optional
            Name of the generalized FA volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.
        out_b : string, optional
            Name of the B Matrix to be saved.
        out_qa : string, optional
            Name of the Quantitative Anisotropy to be saved.
        """
        io_it = self.get_io_iterator()

        if remove_convolution:
            filter_width = np.inf

        for (
            dwi,
            bval,
            bvec,
            mask,
            opam,
            oshm,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            ogfa,
            osphere,
            ob,
            oqa,
        ) in io_it:
            logger.info(f"Computing DSI Model for {dwi}")
            data, affine = load_nifti(dwi)

            bvals, bvecs = read_bvals_bvecs(bval, bvec)
            gtab = gradient_table(bvals, bvecs=bvecs)
            mask = load_nifti_data(mask).astype(bool)

            DSIModel = (
                DiffusionSpectrumDeconvModel
                if remove_convolution
                else DiffusionSpectrumModel
            )
            dsi_model = DSIModel(
                gtab,
                qgrid_size=qgrid_size,
                r_start=r_start,
                r_end=r_end,
                r_step=r_step,
                filter_width=filter_width,
                normalize_peaks=normalize_peaks,
            )

            peaks_sphere = default_sphere
            if sphere_name is not None:
                peaks_sphere = get_sphere(name=sphere_name)

            peaks_dsi = peaks_from_model(
                model=dsi_model,
                data=data,
                sphere=peaks_sphere,
                relative_peak_threshold=relative_peak_threshold,
                min_separation_angle=min_separation_angle,
                mask=mask,
                return_sh=True,
                sh_order_max=sh_order_max,
                normalize_peaks=normalize_peaks,
                parallel=parallel,
                num_processes=num_processes,
            )
            peaks_dsi.affine = affine

            save_pam(opam, peaks_dsi)

            logger.info("DSI computation completed.")

            if extract_pam_values:
                pam_to_niftis(
                    peaks_dsi,
                    fname_shm=oshm,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_gfa=ogfa,
                    fname_sphere=osphere,
                    fname_b=ob,
                    fname_qa=oqa,
                    reshape_dirs=True,
                )

            logger.info(f"DSI metrics saved to {Path(out_dir).resolve()}")


class ReconstCSDFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "csd"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        *,
        use_msmt=False,
        t1_file=None,
        wm_file=None,
        gm_file=None,
        csf_file=None,
        iso=3,
        beta=0.1,
        bval_tol=20,
        b0_threshold=50.0,
        bvecs_tol=0.01,
        roi_center=None,
        roi_radii=10,
        fa_thr=0.7,
        frf=None,
        sphere_name=None,
        relative_peak_threshold=0.5,
        min_separation_angle=25,
        sh_order_max=8,
        parallel=False,
        extract_pam_values=False,
        num_processes=None,
        out_dir="",
        out_pam="peaks.pam5",
        out_shm="shm.nii.gz",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_gfa="gfa.nii.gz",
        out_sphere="sphere.txt",
        out_b="B.nii.gz",
        out_qa="qa.nii.gz",
    ):
        """Constrained spherical deconvolution.

        See :footcite:p:`Tournier2007` for further details about the method.
        See :footcite:p:`Jeurissen2014` if you use the MSMT method. This method extends
        the SSST-CSD introduced in :footcite:p:`Tournier2007`.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvectors files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once.
        use_msmt : bool, optional
            If True, use the Multi-Shell Multi-Tissue method.
        t1_file : string or Path, optional
            Path to the T1 file. If not available, an anisotropic map will be computed.
            Option available only for ``--use_msmt`` or ``use_msmt=True``.
        wm_file : string or Path, optional
            Path to the WM mask. If not provided, HMRF tissue classifier will be
            used on the T1 image to obtain the WM mask. Option available
            only for ``--use_msmt`` or ``use_msmt=True``
        gm_file : string or Path, optional
            Path to the GM mask. If not provided, HMRF tissue classifier will be
            used on the T1 image to obtain the GM mask. Option available only
            for ``--use_msmt`` or ``use_msmt=True``
        csf_file : string or Path, optional
            Path to the CSF mask. If not provided, HMRF tissue classifier will be
            used on the T1 image to obtain the CSF mask. Option available only
            for ``--use_msmt`` or ``use_msmt=True``
        iso : int, optional
            Number of isotropic compartments for running the MSMT-CSD.
            Currently fixed at 3 (WM, GM, CSF); values below 3 are rejected.
        beta : float, optional
            The smoothness factor of the tissue segmentation during MSMT-CSD.
            Good performance is achieved with values between 0 and 0.5.
        bval_tol : int, optional
            Tolerance gap for b-values clustering in MSMT-CSD.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Bvecs should be unit vectors.
        roi_center : variable int, optional
            Center of ROI in data. If center is None, it is assumed that it is
            the center of the volume with shape `data.shape[:3]`.
        roi_radii : int or array-like, optional
            radii of cuboid ROI in voxels.
        fa_thr : float, optional
            FA threshold for calculating the response function.
        frf : variable float, optional
            Fiber response function can be for example inputted as 15 4 4
            (from the command line) or [15, 4, 4] from a Python script to be
            converted to float and multiplied by 10**-4 . If None
            the fiber response function will be computed automatically.
        sphere_name : string, optional
            Sphere name on which to reconstruct the fODFs.
        relative_peak_threshold : float, optional
            Only return peaks greater than ``relative_peak_threshold * m``
            where m is the largest peak.
        min_separation_angle : float, optional
            The minimum distance between directions. If two peaks are too close
            only the larger of the two is returned.
        sh_order_max : int, optional
            Spherical harmonics order (l) used in the CSA fit.
        parallel : bool, optional
            Whether to use parallelization in peak-finding during the
            calibration procedure.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        num_processes : int, optional
            If `parallel` is True, the number of subprocesses to use
            (default multiprocessing.cpu_count()). If < 0 the maximal number
            of cores minus ``num_processes + 1`` is used (enter -1 to use as
            many cores as possible). 0 raises an error.
        out_dir : string, optional
            Output directory.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_shm : string, optional
            Name of the spherical harmonics volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_gfa : string, optional
            Name of the generalized FA volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.
        out_b : string, optional
            Name of the B Matrix to be saved.
        out_qa : string, optional
            Name of the Quantitative Anisotropy to be saved.


        References
        ----------
        .. footbibliography::
        """
        io_it = self.get_io_iterator()

        model = MultiShellDeconvModel if use_msmt else ConstrainedSphericalDeconvModel

        if use_msmt and iso < 3:
            msg = f"With MSMT, the minimum number of compartments is 3, got {iso}"
            logger.error(msg)
            return sys.exit(1)

        peaks_sphere = default_sphere
        if sphere_name is not None:
            peaks_sphere = get_sphere(name=sphere_name)

        for (
            dwi,
            bval,
            bvec,
            maskfile,
            opam,
            oshm,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            ogfa,
            osphere,
            ob,
            oqa,
        ) in io_it:
            logger.info(f"Loading {dwi}")
            data, affine = load_nifti(dwi)

            bvals, bvecs = read_bvals_bvecs(bval, bvec)

            # If all b-values are smaller or equal to the b0 threshold, it is
            # assumed that no thresholding is requested
            if any(mask_non_weighted_bvals(bvals, b0_threshold)):
                if b0_threshold < bvals.min():
                    warn(
                        f"b0_threshold (value: {b0_threshold}) is too low, "
                        "increase your b0_threshold. It should be higher than the "
                        f"first b0 value ({bvals.min()}).",
                        stacklevel=2,
                    )
            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )
            mask_vol = load_nifti_data(maskfile).astype(bool)

            n_params = ((sh_order_max + 1) * (sh_order_max + 2)) / 2
            if data.shape[-1] < n_params:
                logger.warning(
                    f"sh_order_max={sh_order_max} requires at least "
                    f"{int(n_params)} DWI volumes, but only "
                    f"{data.shape[-1]} are available. Searching for the best "
                    "sh_order_max that can be used with the current data..."
                )
                best_order = order_from_ncoef(data.shape[-1])
                if best_order % 2 != 0:
                    best_order -= 1
                while (
                    best_order >= 2
                    and ((best_order + 1) * (best_order + 2)) / 2 > data.shape[-1]
                ):
                    best_order -= 2
                if best_order < 2:
                    logger.error(
                        f"Not enough DWI volumes ({data.shape[-1]}) to compute "
                        "fiber ODFs. A minimum of 6 unique DWI volumes "
                        "(sh_order_max=2) is required."
                    )
                    return sys.exit(1)
                sh_order_max = best_order
                logger.warning(f"sh_order_max automatically set to {sh_order_max}.")

            model_args = {"gtab": gtab, "sh_order_max": sh_order_max}
            if not use_msmt:
                if frf is None:
                    logger.info("Computing response function")
                    if roi_center is not None:
                        logger.info(f"Response ROI center:\n{roi_center}")
                        logger.info(f"Response ROI radii:\n{roi_radii}")
                    response, ratio = auto_response_ssst(
                        gtab,
                        data,
                        roi_center=roi_center,
                        roi_radii=roi_radii,
                        fa_thr=fa_thr,
                    )
                    response = list(response)

                else:
                    logger.info("Using response function")
                    if isinstance(frf, str):
                        l01 = np.array(literal_eval(frf), dtype=np.float64)
                    else:
                        l01 = np.array(frf, dtype=np.float64)

                    l01 *= 10**-4
                    response = np.array([l01[0], l01[1], l01[1]])
                    ratio = l01[1] / l01[0]
                    response = (response, ratio)

                model_args["response"] = response
                logger.info(
                    f"Eigenvalues for the frf of the input data are :{response[0]}"
                )
                logger.info(f"Ratio for smallest to largest eigen value is {ratio}")

            else:
                need_tissue_classification = (
                    sum(x is not None for x in [wm_file, gm_file, csf_file]) < iso
                )
                need_powermap = t1_file is None and need_tissue_classification
                wm = np.ones(data.shape[:3])
                gm = np.ones(data.shape[:3])
                csf = np.ones(data.shape[:3])
                anat_affine = affine
                if need_tissue_classification:
                    if need_powermap:
                        logger.info(
                            "No T1 image provided, computing anisotropic power map"
                        )
                        dwi_mask = ~gtab.b0s_mask
                        normed_data = normalize_data(data, gtab.b0s_mask)
                        normed_data = normed_data[..., dwi_mask]
                        normed_data = normed_data * mask_vol[..., None]

                        signal_native_pts = HemiSphere(xyz=gtab.bvecs[dwi_mask])
                        sh_basis = "descoteaux07"
                        sph_harm_basis = sph_harm_lookup.get(sh_basis)

                        Ba, m, n = sph_harm_basis(
                            sh_order_max, signal_native_pts.theta, signal_native_pts.phi
                        )
                        L = -n * (n + 1)
                        # no Laplace-Beltrami regularization for power map
                        smooth = 0.0
                        # L2 power norm as in Duy et al. 2016
                        power = 2
                        # small offset to avoid log(0) in anisotropic_power
                        norm_factor = 0.00001
                        non_negative = True
                        invB = smooth_pinv(Ba, np.sqrt(smooth) * L)

                        # fit SH basis to DWI signal
                        shm_coeff_data = np.dot(normed_data, invB.T)

                        anat = anisotropic_power(
                            shm_coeff_data,
                            norm_factor=norm_factor,
                            power=power,
                            non_negative=non_negative,
                        )
                    else:
                        logger.info(f"Loading T1 image from {t1_file}")
                        anat, anat_affine = load_nifti(t1_file)

                    logger.info(
                        "Computing tissue classifier from anatomical image using "
                        "the HMRF method."
                    )
                    hmrf = TissueClassifierHMRF()
                    _, final_segmentation, _ = hmrf.classify(anat, iso, beta)

                    csf = np.where(final_segmentation == 1, 1, 0)
                    gm = np.where(final_segmentation == 2, 1, 0)
                    wm = np.where(final_segmentation == 3, 1, 0)

                for fname_in, fname_out, label, tissue in zip(
                    [wm_file, gm_file, csf_file],
                    [
                        Path(out_dir) / "wm_mask.nii.gz",
                        Path(out_dir) / "gm_mask.nii.gz",
                        Path(out_dir) / "csf_mask.nii.gz",
                    ],
                    ["WM", "GM", "CSF"],
                    [wm, gm, csf],
                ):
                    if fname_in is not None:
                        mask_tissue, mask_affine = load_nifti(fname_in)
                        tissue *= mask_tissue
                        anat_affine = mask_affine

                    save_nifti(str(fname_out), tissue.astype(np.uint8), anat_affine)
                    logger.info(f"{label} mask saved to {fname_out}")

                response_wm, response_gm, response_csf = response_from_mask_msmt(
                    gtab, data, wm, gm, csf
                )
                ubvals = unique_bvals_tolerance(gtab.bvals)
                response_mcsd = multi_shell_fiber_response(
                    sh_order_max=sh_order_max,
                    bvals=ubvals,
                    wm_rf=response_wm,
                    gm_rf=response_gm,
                    csf_rf=response_csf,
                )
                model_args["response"] = response_mcsd
                model_args["reg_sphere"] = peaks_sphere
                model_args["iso"] = response_mcsd.iso
                model_args["tol"] = bval_tol

            logger.info("CSD computation started.")
            csd_model = model(**model_args)

            peaks_csd = peaks_from_model(
                model=csd_model,
                data=data,
                sphere=peaks_sphere,
                relative_peak_threshold=relative_peak_threshold,
                min_separation_angle=min_separation_angle,
                mask=mask_vol,
                return_sh=True,
                sh_order_max=sh_order_max,
                normalize_peaks=True,
                parallel=parallel,
                num_processes=num_processes,
            )
            peaks_csd.affine = affine

            save_pam(opam, peaks_csd)

            logger.info("CSD computation completed.")

            if extract_pam_values:
                pam_to_niftis(
                    peaks_csd,
                    fname_shm=oshm,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_gfa=ogfa,
                    fname_sphere=osphere,
                    fname_b=ob,
                    fname_qa=oqa,
                    reshape_dirs=True,
                )

            dname_ = Path(opam).parent
            if dname_ == "":
                logger.info("Pam5 file saved in current directory")
            else:
                logger.info(f"Pam5 file saved in {dname_}")

            return io_it


class ReconstQBallBaseFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "qballbase"

    @deprecated_params("sh_order", new_name="sh_order_max", since="1.9", until="2.0")
    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        *,
        method="csa",
        smooth=0.006,
        min_signal=1e-5,
        assume_normed=False,
        b0_threshold=50.0,
        bvecs_tol=0.01,
        sphere_name=None,
        relative_peak_threshold=0.5,
        min_separation_angle=25,
        sh_order_max=8,
        parallel=False,
        extract_pam_values=False,
        num_processes=None,
        out_dir="",
        out_pam="peaks.pam5",
        out_shm="shm.nii.gz",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_sphere="sphere.txt",
        out_gfa="gfa.nii.gz",
        out_b="B.nii.gz",
        out_qa="qa.nii.gz",
    ):
        """Constant Solid Angle.

        See :footcite:p:`Aganj2009` for further details about the method.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvectors files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once. (default: No mask used)
        method : string, optional
            Method to use for the reconstruction. Can be one of the following:
            'csa' for Constant Solid Angle reconstruction
            'qball' for Q-Ball reconstruction
            'opdt' for Orientation Probability Density Transform reconstruction
        smooth : float, optional
            The regularization parameter of the model.
        min_signal : float, optional
            During fitting, all signal values less than `min_signal` are
            clipped to `min_signal`. This is done primarily to avoid values
            less than or equal to zero when taking logs.
        assume_normed : bool, optional
            If True, clipping and normalization of the data with respect to the
            mean B0 signal are skipped during mode fitting. This is an advanced
            feature and should be used with care.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Threshold used so that norm(bvec)=1.
        sphere_name : string, optional
            Sphere name on which to reconstruct the fODFs.
        relative_peak_threshold : float, optional
            Only return peaks greater than ``relative_peak_threshold * m``
            where m is the largest peak.
        min_separation_angle : float, optional
            The minimum distance between directions. If two peaks are too close
            only the larger of the two is returned.
        sh_order_max : int, optional
            Spherical harmonics order (l) used in the CSA fit.
        parallel : bool, optional
            Whether to use parallelization in peak-finding during the
            calibration procedure.
        extract_pam_values : bool, optional
            Whether or not to save pam volumes as single nifti files.
        num_processes : int, optional
            If `parallel` is True, the number of subprocesses to use
            (default multiprocessing.cpu_count()). If < 0 the maximal number
            of cores minus ``num_processes + 1`` is used (enter -1 to use as
            many cores as possible). 0 raises an error.
        out_dir : string or Path, optional
            Output directory.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_shm : string, optional
            Name of the spherical harmonics volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.
        out_gfa : string, optional
            Name of the generalized FA volume to be saved.
        out_b : string, optional
            Name of the B Matrix to be saved.
        out_qa : string, optional
            Name of the Quantitative Anisotropy to be saved.

        References
        ----------
        .. footbibliography::

        """
        io_it = self.get_io_iterator()

        if method.lower() not in ["csa", "qball", "opdt"]:
            raise ValueError(
                f"Method {method} not recognized. "
                "Please choose between 'csa', 'qball', 'opdt'."
            )

        model_list = {
            "csa": CsaOdfModel,
            "qball": QballModel,
            "opdt": OpdtModel,
        }

        for (
            dwi,
            bval,
            bvec,
            maskfile,
            opam,
            oshm,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            osphere,
            ogfa,
            ob,
            oqa,
        ) in io_it:
            logger.info(f"Loading {dwi}")
            data, affine = load_nifti(dwi)

            bvals, bvecs = read_bvals_bvecs(bval, bvec)
            # If all b-values are smaller or equal to the b0 threshold, it is
            # assumed that no thresholding is requested
            if any(mask_non_weighted_bvals(bvals, b0_threshold)):
                if b0_threshold < bvals.min():
                    warn(
                        f"b0_threshold (value: {b0_threshold}) is too low, "
                        "increase your b0_threshold. It should be higher than the "
                        f"first b0 value ({bvals.min()}).",
                        stacklevel=2,
                    )
            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )
            mask_vol = load_nifti_data(maskfile).astype(bool)

            peaks_sphere = default_sphere
            if sphere_name is not None:
                peaks_sphere = get_sphere(name=sphere_name)

            logger.info(f"Starting {method.upper()} computations {dwi}")

            qball_base_model = model_list[method.lower()](
                gtab,
                sh_order_max,
                smooth=smooth,
                min_signal=min_signal,
                assume_normed=assume_normed,
            )

            peaks_qballbase = peaks_from_model(
                model=qball_base_model,
                data=data,
                sphere=peaks_sphere,
                relative_peak_threshold=relative_peak_threshold,
                min_separation_angle=min_separation_angle,
                mask=mask_vol,
                return_sh=True,
                sh_order_max=sh_order_max,
                normalize_peaks=True,
                parallel=parallel,
                num_processes=num_processes,
            )
            peaks_qballbase.affine = affine

            save_pam(opam, peaks_qballbase)

            logger.info(f"Finished {method.upper()} {dwi}")

            if extract_pam_values:
                pam_to_niftis(
                    peaks_qballbase,
                    fname_shm=oshm,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_sphere=osphere,
                    fname_gfa=ogfa,
                    fname_b=ob,
                    fname_qa=oqa,
                    reshape_dirs=True,
                )

            dname_ = Path(opam).parent
            if dname_ == "":
                logger.info("Pam5 file saved in current directory")
            else:
                logger.info(f"Pam5 file saved in {dname_}")

            return io_it


class ReconstDkiFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "dki"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        fit_method="WLS",
        b0_threshold=50.0,
        sigma=None,
        save_metrics=None,
        extract_pam_values=False,
        npeaks=5,
        out_dir="",
        out_dt_tensor="dti_tensors.nii.gz",
        out_fa="fa.nii.gz",
        out_ga="ga.nii.gz",
        out_rgb="rgb.nii.gz",
        out_md="md.nii.gz",
        out_ad="ad.nii.gz",
        out_rd="rd.nii.gz",
        out_mode="mode.nii.gz",
        out_evec="evecs.nii.gz",
        out_eval="evals.nii.gz",
        out_dk_tensor="dki_tensors.nii.gz",
        out_mk="mk.nii.gz",
        out_ak="ak.nii.gz",
        out_rk="rk.nii.gz",
        out_pam="peaks.pam5",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_sphere="sphere.txt",
    ):
        """Workflow for Diffusion Kurtosis reconstruction and for computing
        DKI metrics.

        Performs a DKI reconstruction :footcite:p:`Tabesh2011`,
        :footcite:p:`Jensen2005` on the files by 'globing' ``input_files`` and
        saves the DKI metrics in a directory specified by ``out_dir``.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once. (default: No mask used)
        fit_method : string, optional
            can be one of the following:
            'OLS' or 'ULLS' for ordinary least squares
            'WLS' or 'UWLLS' for weighted ordinary least squares
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        sigma : float, optional
            An estimate of the variance. :footcite:t:`Chang2005` recommend to
            use 1.5267 * std(background_noise), where background_noise is
            estimated from some part of the image known to contain no signal
            (only noise)
        save_metrics : variable string, optional
            List of metrics to save.
            Possible values: fa, ga, rgb, md, ad, rd, mode, tensor, evec, eval
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        npeaks : int, optional
            Number of peaks to fit in each voxel.
        out_dir : string or Path, optional
            Output directory.
        out_dt_tensor : string, optional
            Name of the diffusion tensor volume to be saved.
        out_fa : string, optional
            Name of the fractional anisotropy volume to be saved.
        out_ga : string, optional
            Name of the geodesic anisotropy volume to be saved.
        out_rgb : string, optional
            Name of the color fa volume to be saved.
        out_md : string, optional
            Name of the mean diffusivity volume to be saved.
        out_ad : string, optional
            Name of the axial diffusivity volume to be saved.
        out_rd : string, optional
            Name of the radial diffusivity volume to be saved.
        out_mode : string, optional
            Name of the mode volume to be saved.
        out_evec : string, optional
            Name of the eigenvectors volume to be saved.
        out_eval : string, optional
            Name of the eigenvalues to be saved.
        out_dk_tensor : string, optional
            Name of the kurtosis tensor volume to be saved.
        out_mk : string, optional
            Name of the mean kurtosis to be saved.
        out_ak : string, optional
            Name of the axial kurtosis to be saved.
        out_rk : string, optional
            Name of the radial kurtosis to be saved.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.

        References
        ----------
        .. footbibliography::

        """
        save_metrics = save_metrics or []

        io_it = self.get_io_iterator()

        for (
            dwi,
            bval,
            bvec,
            mask,
            otensor,
            ofa,
            oga,
            orgb,
            omd,
            oad,
            orad,
            omode,
            oevecs,
            oevals,
            odk_tensor,
            omk,
            oak,
            ork,
            opam,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            osphere,
        ) in io_it:
            logger.info(f"Computing DKI metrics for {dwi}")
            data, affine = load_nifti(dwi)

            if mask is not None:
                mask = load_nifti_data(mask).astype(bool)

            optional_args = {}
            if fit_method in ["RT", "restore", "RESTORE", "NLLS"]:
                optional_args["sigma"] = sigma

            dkfit, dkmodel, _ = self.get_fitted_tensor(
                data,
                mask,
                bval,
                bvec,
                b0_threshold=b0_threshold,
                fit_method=fit_method,
                optional_args=optional_args,
            )

            if not save_metrics:
                save_metrics = [
                    "mk",
                    "rk",
                    "ak",
                    "fa",
                    "md",
                    "rd",
                    "ad",
                    "ga",
                    "rgb",
                    "mode",
                    "evec",
                    "eval",
                    "dt_tensor",
                    "dk_tensor",
                ]

            evals, evecs, kt = split_dki_param(dkfit.model_params)
            FA = fractional_anisotropy(evals)
            FA[np.isnan(FA)] = 0
            FA = np.clip(FA, 0, 1)

            if "dt_tensor" in save_metrics:
                tensor_vals = lower_triangular(dkfit.quadratic_form)
                correct_order = [0, 1, 3, 2, 4, 5]
                tensor_vals_reordered = tensor_vals[..., correct_order]
                save_nifti(otensor, tensor_vals_reordered.astype(np.float32), affine)

            if "dk_tensor" in save_metrics:
                save_nifti(odk_tensor, dkfit.kt.astype(np.float32), affine)

            if "fa" in save_metrics:
                save_nifti(ofa, FA.astype(np.float32), affine)

            if "ga" in save_metrics:
                GA = geodesic_anisotropy(dkfit.evals)
                save_nifti(oga, GA.astype(np.float32), affine)

            if "rgb" in save_metrics:
                RGB = color_fa(FA, dkfit.evecs)
                save_nifti(orgb, RGB, affine, as_decfa=True)

            if "md" in save_metrics:
                MD = mean_diffusivity(dkfit.evals)
                save_nifti(omd, MD.astype(np.float32), affine)

            if "ad" in save_metrics:
                AD = axial_diffusivity(dkfit.evals)
                save_nifti(oad, AD.astype(np.float32), affine)

            if "rd" in save_metrics:
                RD = radial_diffusivity(dkfit.evals)
                save_nifti(orad, RD.astype(np.float32), affine)

            if "mode" in save_metrics:
                MODE = get_mode(dkfit.quadratic_form)
                save_nifti(omode, MODE.astype(np.float32), affine)

            if "evec" in save_metrics:
                save_nifti(oevecs, dkfit.evecs.astype(np.float32), affine)

            if "eval" in save_metrics:
                save_nifti(oevals, dkfit.evals.astype(np.float32), affine)

            if "mk" in save_metrics:
                save_nifti(omk, dkfit.mk().astype(np.float32), affine)

            if "ak" in save_metrics:
                save_nifti(oak, dkfit.ak().astype(np.float32), affine)

            if "rk" in save_metrics:
                save_nifti(ork, dkfit.rk().astype(np.float32), affine)

            logger.info(f"DKI metrics saved in {Path(oevals).parent}")

            pam = tensor_to_pam(
                dkfit.evals.astype(np.float32),
                dkfit.evecs.astype(np.float32),
                affine,
                sphere=default_sphere,
                generate_peaks_indices=False,
                npeaks=npeaks,
            )

            save_pam(opam, pam)

            if extract_pam_values:
                pam_to_niftis(
                    pam,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_sphere=osphere,
                    reshape_dirs=True,
                )

    def get_fitted_tensor(
        self,
        data,
        mask,
        bval,
        bvec,
        b0_threshold=50,
        fit_method="WLS",
        optional_args=None,
    ):
        logger.info("Diffusion kurtosis estimation...")
        bvals, bvecs = read_bvals_bvecs(bval, bvec)
        # If all b-values are smaller or equal to the b0 threshold, it is
        # assumed that no thresholding is requested
        if any(mask_non_weighted_bvals(bvals, b0_threshold)):
            if b0_threshold < bvals.min():
                warn(
                    f"b0_threshold (value: {b0_threshold}) is too low, "
                    "increase your b0_threshold. It should be higher than the "
                    f"first b0 value ({bvals.min()}).",
                    stacklevel=2,
                )

        gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=b0_threshold)
        dkmodel = DiffusionKurtosisModel(gtab, fit_method=fit_method, **optional_args)
        dkfit = dkmodel.fit(data, mask=mask)

        return dkfit, dkmodel, gtab


class ReconstIvimFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "ivim"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        split_b_D=400,
        split_b_S0=200,
        b0_threshold=0,
        save_metrics=None,
        out_dir="",
        out_S0_predicted="S0_predicted.nii.gz",
        out_perfusion_fraction="perfusion_fraction.nii.gz",
        out_D_star="D_star.nii.gz",
        out_D="D.nii.gz",
    ):
        """Workflow for Intra-voxel Incoherent Motion reconstruction and for
        computing IVIM metrics.

        Performs a IVIM reconstruction :footcite:p:`LeBihan1988`,
        :footcite:p:`Stejskal1965` on the files by 'globing' ``input_files`` and
        saves the IVIM metrics in a directory specified by ``out_dir``.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once. (default: No mask used)
        split_b_D : int, optional
            Value to split the bvals to estimate D for the two-stage process of
            fitting.
        split_b_S0 : int, optional
            Value to split the bvals to estimate S0 for the two-stage process
            of fitting.
        b0_threshold : int, optional
            Threshold value for the b0 bval.
        save_metrics : variable string, optional
            List of metrics to save.
            Possible values: S0_predicted, perfusion_fraction, D_star, D
        out_dir : string or Path, optional
            Output directory.
        out_S0_predicted : string, optional
            Name of the S0 signal estimated to be saved.
        out_perfusion_fraction : string, optional
            Name of the estimated volume fractions to be saved.
        out_D_star : string, optional
            Name of the estimated pseudo-diffusion parameter to be saved.
        out_D : string, optional
            Name of the estimated diffusion parameter to be saved.

        References
        ----------
        .. footbibliography::
        """
        save_metrics = save_metrics or []

        io_it = self.get_io_iterator()

        for (
            dwi,
            bval,
            bvec,
            mask,
            oS0_predicted,
            operfusion_fraction,
            oD_star,
            oD,
        ) in io_it:
            logger.info(f"Computing IVIM metrics for {dwi}")
            data, affine = load_nifti(dwi)

            if mask is not None:
                mask = load_nifti_data(mask).astype(bool)

            ivimfit, _ = self.get_fitted_ivim(
                data, mask, bval, bvec, b0_threshold=b0_threshold
            )

            if not save_metrics:
                save_metrics = ["S0_predicted", "perfusion_fraction", "D_star", "D"]

            if "S0_predicted" in save_metrics:
                save_nifti(
                    oS0_predicted, ivimfit.S0_predicted.astype(np.float32), affine
                )

            if "perfusion_fraction" in save_metrics:
                save_nifti(
                    operfusion_fraction,
                    ivimfit.perfusion_fraction.astype(np.float32),
                    affine,
                )

            if "D_star" in save_metrics:
                save_nifti(oD_star, ivimfit.D_star.astype(np.float32), affine)

            if "D" in save_metrics:
                save_nifti(oD, ivimfit.D.astype(np.float32), affine)

            logger.info(f"IVIM metrics saved in {Path(oD).parent}")

    @warning_for_keywords()
    def get_fitted_ivim(self, data, mask, bval, bvec, *, b0_threshold=50):
        logger.info("Intra-Voxel Incoherent Motion Estimation...")
        bvals, bvecs = read_bvals_bvecs(bval, bvec)
        # If all b-values are smaller or equal to the b0 threshold, it is
        # assumed that no thresholding is requested
        if any(mask_non_weighted_bvals(bvals, b0_threshold)):
            if b0_threshold < bvals.min():
                warn(
                    f"b0_threshold (value: {b0_threshold}) is too low, "
                    "increase your b0_threshold. It should be higher than the "
                    f"first b0 value ({bvals.min()}).",
                    stacklevel=2,
                )

        gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=b0_threshold)
        ivimmodel = IvimModel(gtab)
        ivimfit = ivimmodel.fit(data, mask=mask)

        return ivimfit, gtab


class ReconstRUMBAFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "rumba"

    @deprecated_params("sh_order", new_name="sh_order_max", since="1.9", until="2.0")
    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        *,
        b0_threshold=50.0,
        bvecs_tol=0.01,
        roi_center=None,
        roi_radii=10,
        fa_thr=0.7,
        extract_pam_values=False,
        sh_order_max=8,
        parallel=True,
        num_processes=None,
        gm_response=0.8e-3,
        csf_response=3.0e-3,
        n_iter=600,
        recon_type="smf",
        n_coils=1,
        R=1,
        voxelwise=True,
        use_tv=False,
        sphere_name="repulsion724",
        verbose=False,
        relative_peak_threshold=0.5,
        min_separation_angle=25,
        out_dir="",
        out_pam="peaks.pam5",
        out_shm="shm.nii.gz",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_gfa="gfa.nii.gz",
        out_sphere="sphere.txt",
        out_b="B.nii.gz",
        out_qa="qa.nii.gz",
    ):
        """Reconstruct the fiber local orientations using the Robust and
        Unbiased Model-BAsed Spherical Deconvolution (RUMBA-SD) model.

        The fiber response function (FRF) is computed using the single-shell,
        single-tissue model, and the voxel-wise fitting procedure is used for
        RUMBA-SD :footcite:p:`CanalesRodriguez2015`.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvectors files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Bvecs should be unit vectors.
        roi_center : variable int, optional
            Center of ROI in data. If center is None, it is assumed that it is
            the center of the volume with shape `data.shape[:3]`.
        roi_radii : variable int, optional
            radii of cuboid ROI in voxels.
        fa_thr : float, optional
            FA threshold to compute the WM response function.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        sh_order_max : int, optional
            Spherical harmonics order (l) used in the RUMBA fit.
        parallel : bool, optional
            Whether to use parallelization in peak-finding during the
            calibration procedure.
        num_processes : int, optional
            If `parallel` is True, the number of subprocesses to use
            (default multiprocessing.cpu_count()). If < 0 the maximal number
            of cores minus ``num_processes + 1`` is used (enter -1 to use as
            many cores as possible). 0 raises an error.
        gm_response : float, optional
            Mean diffusivity for GM compartment. If `None`, then grey
            matter volume fraction is not computed.
        csf_response : float, optional
            Mean diffusivity for CSF compartment. If `None`, then CSF
            volume fraction is not computed.
        n_iter : int, optional
            Number of iterations for fODF estimation. Must be a positive int.
        recon_type : str, optional
            MRI reconstruction method type: spatial matched filter (`smf`) or
            sum-of-squares (`sos`). SMF reconstruction generates Rician noise
            while SoS reconstruction generates Noncentral Chi noise.
        n_coils : int, optional
            Number of coils in MRI scanner -- only relevant in SoS
            reconstruction. Must be a positive int. Default: 1
        R : int, optional
            Acceleration factor of the acquisition. For SIEMENS,
            R = iPAT factor. For GE, R = ASSET factor. For PHILIPS,
            R = SENSE factor. Typical values are 1 or 2. Must be a positive
            integer.
        voxelwise : bool, optional
            If true, performs a voxelwise fit. If false, performs a global fit
            on the entire brain at once. The global fit requires a 4D brain
            volume in `fit`.
        use_tv : bool, optional
            If true, applies total variation regularization. This only takes
            effect in a global fit (`voxelwise` is set to `False`). TV can only
            be applied to 4D brain volumes with no singleton dimensions.
        sphere_name : str, optional
            Sphere name on which to reconstruct the fODFs.
        verbose : bool, optional
            If true, logs updates on estimated signal-to-noise ratio after each
            iteration. This only takes effect in a global fit (`voxelwise` is
            set to `False`).
        relative_peak_threshold : float, optional
            Only return peaks greater than ``relative_peak_threshold * m``
             where m is the largest peak.
        min_separation_angle : float, optional
            The minimum distance between directions. If two peaks are too close
            only the larger of the two is returned.
        out_dir : string or Path, optional
            Output directory.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_shm : string, optional
            Name of the spherical harmonics volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_gfa : string, optional
            Name of the generalized FA volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.
        out_b : string, optional
            Name of the B Matrix to be saved.
        out_qa : string, optional
            Name of the Quantitative Anisotropy to be saved.

        References
        ----------
        .. footbibliography::
        """

        io_it = self.get_io_iterator()

        for (
            dwi,
            bval,
            bvec,
            maskfile,
            opam,
            oshm,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            ogfa,
            osphere,
            ob,
            oqa,
        ) in io_it:
            # Read the data
            logger.info(f"Loading {dwi}")
            data, affine = load_nifti(dwi)

            bvals, bvecs = read_bvals_bvecs(bval, bvec)

            mask_vol = load_nifti_data(maskfile).astype(bool)

            # If all b-values are smaller or equal to the b0 threshold, it is
            # assumed that no thresholding is requested
            if any(mask_non_weighted_bvals(bvals, b0_threshold)):
                if b0_threshold < bvals.min():
                    warn(
                        f"b0_threshold (value: {b0_threshold}) is too low, "
                        "increase your b0_threshold. It should be higher than the "
                        f"first b0 value ({bvals.min()}).",
                        stacklevel=2,
                    )

            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )

            sphere = get_sphere(name=sphere_name)

            # Compute the FRF
            wm_response, _ = auto_response_ssst(
                gtab, data, roi_center=roi_center, roi_radii=roi_radii, fa_thr=fa_thr
            )

            # Instantiate the RUMBA-SD reconstruction model
            rumba = RumbaSDModel(
                gtab,
                wm_response=wm_response[0],
                gm_response=gm_response,
                csf_response=csf_response,
                n_iter=n_iter,
                recon_type=recon_type,
                n_coils=n_coils,
                R=R,
                voxelwise=voxelwise,
                use_tv=use_tv,
                sphere=sphere,
                verbose=verbose,
            )

            rumba_peaks = peaks_from_model(
                model=rumba,
                data=data,
                sphere=sphere,
                relative_peak_threshold=relative_peak_threshold,
                min_separation_angle=min_separation_angle,
                mask=mask_vol,
                return_sh=True,
                sh_order_max=sh_order_max,
                normalize_peaks=True,
                parallel=parallel,
                num_processes=num_processes,
            )

            logger.info("Peak computation completed.")

            rumba_peaks.affine = affine

            save_pam(opam, rumba_peaks)

            if extract_pam_values:
                pam_to_niftis(
                    rumba_peaks,
                    fname_shm=oshm,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_gfa=ogfa,
                    fname_sphere=osphere,
                    fname_b=ob,
                    fname_qa=oqa,
                    reshape_dirs=True,
                )

            dname_ = Path(opam).parent
            if dname_ == "":
                logger.info("Pam5 file saved in current directory")
            else:
                logger.info(f"Pam5 file saved in {dname_}")

            return io_it


class ReconstSDTFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "sdt"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        *,
        ratio=None,
        roi_center=None,
        roi_radii=10,
        fa_thr=0.7,
        sphere_name=None,
        sh_order_max=8,
        lambda_=1.0,
        tau=0.1,
        b0_threshold=50.0,
        bvecs_tol=0.01,
        relative_peak_threshold=0.5,
        min_separation_angle=25,
        parallel=False,
        extract_pam_values=False,
        num_processes=None,
        out_dir="",
        out_pam="peaks.pam5",
        out_shm="shm.nii.gz",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_gfa="gfa.nii.gz",
        out_sphere="sphere.txt",
        out_b="B.nii.gz",
        out_qa="qa.nii.gz",
    ):
        """Workflow for Spherical Deconvolution Transform (SDT)

        See :footcite:p:`Descoteaux2009` for further details about the method.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once. (default: No mask used)
        ratio : float, optional
            Ratio of the smallest to largest eigenvalue used in the response
            function estimation. If None, the response function will be
            estimated automatically.
        roi_center : variable int, optional
            Center of ROI in data. If center is None, it is assumed that it is
            the center of the volume with shape `data.shape[:3]`.
        roi_radii : variable int, optional
            radii of cuboid ROI in voxels.
        fa_thr : float, optional
            FA threshold to compute the WM response function.
        sphere_name : str, optional
            Sphere name on which to reconstruct the fODFs.
        sh_order_max : int, optional
            Maximum spherical harmonics order (l) used in the SDT fit.
        lambda_ : float, optional
            Regularization parameter.
        tau : float, optional
            Diffusion time.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Bvecs should be unit vectors.
        relative_peak_threshold : float, optional
            Only return peaks greater than ``relative_peak_threshold * m``
            where m is the largest peak.
        min_separation_angle : float, optional
            The angle tolerance between directions.
        parallel : bool, optional
            Whether to use parallelization in peak-finding.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        num_processes : int, optional
            If `parallel` is True, the number of subprocesses to use
        out_dir : string or Path, optional
            Output directory.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_shm : string, optional
            Name of the spherical harmonics volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_gfa : string, optional
            Name of the generalized FA volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.
        out_b : string, optional
            Name of the B Matrix to be saved.
        out_qa : string, optional
            Name of the Quantitative Anisotropy to be saved.

        References
        ----------
        .. footbibliography::
        """
        io_it = self.get_io_iterator()

        for (
            dwi,
            bval,
            bvec,
            maskfile,
            opam,
            oshm,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            ogfa,
            osphere,
            ob,
            oqa,
        ) in io_it:
            logger.info(f"Loading {dwi}")
            data, affine = load_nifti(dwi)
            bvals, bvecs = read_bvals_bvecs(bval, bvec)

            # If all b-values are smaller or equal to the b0 threshold, it is
            # assumed that no thresholding is requested
            if any(mask_non_weighted_bvals(bvals, b0_threshold)):
                if b0_threshold < bvals.min():
                    warn(
                        f"b0_threshold (value: {b0_threshold}) is too low, "
                        "increase your b0_threshold. It should be higher than the "
                        f"first b0 value ({bvals.min()}).",
                        stacklevel=2,
                    )
            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )
            mask_vol = load_nifti_data(maskfile).astype(bool)

            n_params = ((sh_order_max + 1) * (sh_order_max + 2)) / 2
            if data.shape[-1] < n_params:
                raise ValueError(
                    f"You need at least {n_params} unique DWI volumes to "
                    f"compute fiber odfs. You currently have: {data.shape[-1]}"
                    " DWI volumes."
                )

            if ratio is None:
                logger.info("Computing response function")
                _, ratio = auto_response_ssst(
                    gtab,
                    data,
                    roi_center=roi_center,
                    roi_radii=roi_radii,
                    fa_thr=fa_thr,
                )

            logger.info(f"Ratio for smallest to largest eigen value is {ratio}")

            peaks_sphere = default_sphere
            if sphere_name is not None:
                peaks_sphere = get_sphere(name=sphere_name)

            logger.info("SDT computation started.")
            sdt_model = ConstrainedSDTModel(
                gtab,
                ratio,
                sh_order_max=sh_order_max,
                reg_sphere=peaks_sphere,
                lambda_=lambda_,
                tau=tau,
            )

            peaks_sdt = peaks_from_model(
                model=sdt_model,
                data=data,
                sphere=peaks_sphere,
                relative_peak_threshold=relative_peak_threshold,
                min_separation_angle=min_separation_angle,
                mask=mask_vol,
                return_sh=True,
                sh_order_max=sh_order_max,
                normalize_peaks=True,
                parallel=parallel,
                num_processes=num_processes,
            )
            peaks_sdt.affine = affine

            save_pam(opam, peaks_sdt)

            logger.info("SDT computation completed.")

            if extract_pam_values:
                pam_to_niftis(
                    peaks_sdt,
                    fname_shm=oshm,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_gfa=ogfa,
                    fname_sphere=osphere,
                    fname_b=ob,
                    fname_qa=oqa,
                    reshape_dirs=True,
                )

            dname_ = Path(opam).parent
            if dname_ == "":
                logger.info("Pam5 file saved in current directory")
            else:
                logger.info(f"Pam5 file saved in {dname_}")

            return io_it


class ReconstSFMFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "sfm"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        *,
        sphere_name=None,
        response=None,
        solver="ElasticNet",
        l1_ratio=0.5,
        alpha=0.001,
        seed=42,
        b0_threshold=50.0,
        bvecs_tol=0.01,
        sh_order_max=8,
        relative_peak_threshold=0.5,
        min_separation_angle=25,
        parallel=False,
        extract_pam_values=False,
        num_processes=None,
        out_dir="",
        out_pam="peaks.pam5",
        out_shm="shm.nii.gz",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_gfa="gfa.nii.gz",
        out_sphere="sphere.txt",
        out_b="B.nii.gz",
        out_qa="qa.nii.gz",
    ):
        """Workflow for Sparse Fascicle Model (SFM)

        See :footcite:p:`Rokem2015` for further details about the method.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
        sphere_name : string, optional
            Sphere name on which to reconstruct the fODFs.
        response : variable int, optional
            Response function to use. If None, the response function will be
            defined automatically.
        solver : str, optional
            This will determine the algorithm used to solve the set of linear
            equations underlying this model. It needs to be one of the following:
            {'ElasticNet', 'NNLS'}
        l1_ratio : float, optional
            The ElasticNet mixing parameter, with 0 <= l1_ratio <= 1. For l1_ratio = 0
            the penalty is an L2 penalty. For l1_ratio = 1 it is an L1 penalty. For
            0 < l1_ratio < 1, the penalty is a combination of L1 and L2.
        alpha : float, optional
            Sets the balance between least-squares error and L1/L2
            regularization in ElasticNet :footcite:p`Zou2005`.
        seed : int, optional
            Seed for the random number generator.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Bvecs should be unit vectors.
        sh_order_max : int, optional
            Maximum spherical harmonics order (l) used in the SFM fit.
        relative_peak_threshold : float, optional
            Only return peaks greater than ``relative_peak_threshold * m``
            where m is the largest peak.
        min_separation_angle : float, optional
            The angle tolerance between directions.
        parallel : bool, optional
            Whether to use parallelization in peak-finding.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        num_processes : int, optional
            If `parallel` is True, the number of subprocesses to use
        out_dir : string or Path, optional
            Output directory.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_shm : string, optional
            Name of the spherical harmonics volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_gfa : string, optional
            Name of the generalized FA volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.
        out_b : string, optional
            Name of the B Matrix to be saved.
        out_qa : string, optional
            Name of the Quantitative Anisotropy to be saved.

        References
        ----------
        .. footbibliography::
        """
        io_it = self.get_io_iterator()
        response = response or (0.0015, 0.0005, 0.0005)

        for (
            dwi,
            bval,
            bvec,
            maskfile,
            opam,
            oshm,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            ogfa,
            osphere,
            ob,
            oqa,
        ) in io_it:
            logger.info(f"Loading {dwi}")
            data, affine = load_nifti(dwi)
            bvals, bvecs = read_bvals_bvecs(bval, bvec)

            # If all b-values are smaller or equal to the b0 threshold, it is
            # assumed that no thresholding is requested
            if any(mask_non_weighted_bvals(bvals, b0_threshold)):
                if b0_threshold < bvals.min():
                    warn(
                        f"b0_threshold (value: {b0_threshold}) is too low, "
                        "increase your b0_threshold. It should be higher than the "
                        f"first b0 value ({bvals.min()}).",
                        stacklevel=2,
                    )
            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )
            mask_vol = load_nifti_data(maskfile).astype(bool)

            n_params = ((sh_order_max + 1) * (sh_order_max + 2)) / 2
            if data.shape[-1] < n_params:
                raise ValueError(
                    f"You need at least {n_params} unique DWI volumes to "
                    f"compute fiber odfs. You currently have: {data.shape[-1]}"
                    " DWI volumes."
                )

            peaks_sphere = (
                default_sphere if sphere_name is None else get_sphere(name=sphere_name)
            )

            logger.info("SFM computation started.")
            sfm_model = SparseFascicleModel(
                gtab,
                sphere=peaks_sphere,
                response=response,
                solver=solver,
                l1_ratio=l1_ratio,
                alpha=alpha,
                seed=seed,
            )

            peaks_sfm = peaks_from_model(
                model=sfm_model,
                data=data,
                sphere=peaks_sphere,
                relative_peak_threshold=relative_peak_threshold,
                min_separation_angle=min_separation_angle,
                mask=mask_vol,
                return_sh=True,
                sh_order_max=sh_order_max,
                normalize_peaks=True,
                parallel=parallel,
                num_processes=num_processes,
            )
            peaks_sfm.affine = affine

            save_pam(opam, peaks_sfm)

            logger.info("SFM computation completed.")

            if extract_pam_values:
                pam_to_niftis(
                    peaks_sfm,
                    fname_shm=oshm,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_gfa=ogfa,
                    fname_sphere=osphere,
                    fname_b=ob,
                    fname_qa=oqa,
                    reshape_dirs=True,
                )

            dname_ = Path(opam).parent
            msg = (
                "Pam5 file saved in current directory"
                if dname_ == ""
                else f"Pam5 file saved in {dname_}"
            )
            logger.info(msg)

            return io_it


class ReconstGQIFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "gqi"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        *,
        method="gqi2",
        sampling_length=1.2,
        normalize_peaks=False,
        sphere_name=None,
        b0_threshold=50.0,
        bvecs_tol=0.01,
        sh_order_max=8,
        relative_peak_threshold=0.5,
        min_separation_angle=25,
        parallel=False,
        extract_pam_values=False,
        num_processes=None,
        out_dir="",
        out_pam="peaks.pam5",
        out_shm="shm.nii.gz",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_gfa="gfa.nii.gz",
        out_sphere="sphere.txt",
        out_b="B.nii.gz",
        out_qa="qa.nii.gz",
    ):
        """Workflow for Generalized Q-Sampling Imaging (GQI)

        See :footcite:p:`Yeh2010` for further details about the method.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        mask_files : string
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once.
        method : str, optional
            Method used to compute the ODFs. It can be 'standard' or 'gqi2'.
        sampling_length : float, optional
            The maximum length of the sampling fibers.
        normalize_peaks : bool, optional
            If True, the peaks are normalized to 1.
        sphere_name : str, optional
            Sphere name on which to reconstruct the fODFs.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Bvecs should be unit vectors.
        sh_order_max : int, optional
            Maximum spherical harmonics order (l) used in the SFM fit.
        relative_peak_threshold : float, optional
            Only return peaks greater than ``relative_peak_threshold * m``
            where m is the largest peak.
        min_separation_angle : float, optional
            The angle tolerance between directions.
        parallel : bool, optional
            Whether to use parallelization in peak-finding.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        num_processes : int, optional
            If `parallel` is True, the number of subprocesses to use
        out_dir : string or Path, optional
            Output directory.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_shm : string, optional
            Name of the spherical harmonics volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_gfa : string, optional
            Name of the generalized FA volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.
        out_b : string, optional
            Name of the B Matrix to be saved.
        out_qa : string, optional
            Name of the Quantitative Anisotropy to be saved.

        References
        ----------
        .. footbibliography::
        """
        io_it = self.get_io_iterator()

        for (
            dwi,
            bval,
            bvec,
            maskfile,
            opam,
            oshm,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            ogfa,
            osphere,
            ob,
            oqa,
        ) in io_it:
            logger.info(f"Loading {dwi}")
            data, affine = load_nifti(dwi)
            bvals, bvecs = read_bvals_bvecs(bval, bvec)

            # If all b-values are smaller or equal to the b0 threshold, it is
            # assumed that no thresholding is requested
            if any(mask_non_weighted_bvals(bvals, b0_threshold)):
                if b0_threshold < bvals.min():
                    warn(
                        f"b0_threshold (value: {b0_threshold}) is too low, "
                        "increase your b0_threshold. It should be higher than the "
                        f"first b0 value ({bvals.min()}).",
                        stacklevel=2,
                    )
            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )
            mask_vol = load_nifti_data(maskfile).astype(bool)

            n_params = ((sh_order_max + 1) * (sh_order_max + 2)) / 2
            if data.shape[-1] < n_params:
                raise ValueError(
                    f"You need at least {n_params} unique DWI volumes to "
                    f"compute fiber odfs. You currently have: {data.shape[-1]}"
                    " DWI volumes."
                )

            peaks_sphere = (
                default_sphere if sphere_name is None else get_sphere(name=sphere_name)
            )

            logger.info("GQI computation started.")
            gqi_model = GeneralizedQSamplingModel(
                gtab,
                method=method,
                sampling_length=sampling_length,
                normalize_peaks=normalize_peaks,
            )

            peaks_gqi = peaks_from_model(
                model=gqi_model,
                data=data,
                sphere=peaks_sphere,
                relative_peak_threshold=relative_peak_threshold,
                min_separation_angle=min_separation_angle,
                mask=mask_vol,
                return_sh=True,
                sh_order_max=sh_order_max,
                normalize_peaks=normalize_peaks,
                parallel=parallel,
                num_processes=num_processes,
            )
            peaks_gqi.affine = affine

            save_pam(opam, peaks_gqi)

            logger.info("GQI computation completed.")

            if extract_pam_values:
                pam_to_niftis(
                    peaks_gqi,
                    fname_shm=oshm,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_gfa=ogfa,
                    fname_sphere=osphere,
                    fname_b=ob,
                    fname_qa=oqa,
                    reshape_dirs=True,
                )

            dname_ = Path(opam).parent
            msg = (
                "Pam5 file saved in current directory"
                if dname_ == ""
                else f"Pam5 file saved in {dname_}"
            )
            logger.info(msg)

            return io_it


class ReconstForecastFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "forecast"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        *,
        lambda_lb=1e-3,
        dec_alg="CSD",
        lambda_csd=1.0,
        sphere_name=None,
        b0_threshold=50.0,
        bvecs_tol=0.01,
        sh_order_max=8,
        relative_peak_threshold=0.5,
        min_separation_angle=25,
        parallel=False,
        extract_pam_values=False,
        num_processes=None,
        out_dir="",
        out_pam="peaks.pam5",
        out_shm="shm.nii.gz",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_gfa="gfa.nii.gz",
        out_sphere="sphere.txt",
        out_b="B.nii.gz",
        out_qa="qa.nii.gz",
    ):
        """Workflow for Fiber ORientation Estimated using Continuous Axially Symmetric
        Tensors (FORECAST).

        FORECAST :footcite:p:`Anderson2005`, :footcite:p:`Kaden2016a`,
        :footcite:p:`Zucchelli2017` is a Spherical Deconvolution reconstruction
        model for multi-shell diffusion data which enables the calculation of a
        voxel adaptive response function using the Spherical Mean Technique (SMT)
        :footcite:p:`Kaden2016a`, :footcite:p:`Zucchelli2017`.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvalues files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once. (default: No mask used)
        lambda_lb : float, optional
            Regularization parameter for the Laplacian-Beltrami operator.
        dec_alg : str, optional
            Spherical deconvolution algorithm. The possible values are Weighted Least
            Squares ('WLS'),
            Positivity Constraints using CVXPY ('POS') and the Constraint
            Spherical Deconvolution algorithm ('CSD').
        lambda_csd : float, optional
            Regularization parameter for the CSD algorithm.
        sphere_name : str, optional
            Sphere name on which to reconstruct the fODFs.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Bvecs should be unit vectors.
        sh_order_max : int, optional
            Maximum spherical harmonics order (l) used in the SFM fit.
        relative_peak_threshold : float, optional
            Only return peaks greater than ``relative_peak_threshold * m``
            where m is the largest peak.
        min_separation_angle : float, optional
            The angle tolerance between directions.
        parallel : bool, optional
            Whether to use parallelization in peak-finding.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        num_processes : int, optional
            If `parallel` is True, the number of subprocesses to use
        out_dir : string or Path, optional
            Output directory.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_shm : string, optional
            Name of the spherical harmonics volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_gfa : string, optional
            Name of the generalized FA volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.
        out_b : string, optional
            Name of the B Matrix to be saved.
        out_qa : string, optional
            Name of the Quantitative Anisotropy to be saved.

        References
        ----------
        .. footbibliography::
        """
        io_it = self.get_io_iterator()

        for (
            dwi,
            bval,
            bvec,
            maskfile,
            opam,
            oshm,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            ogfa,
            osphere,
            ob,
            oqa,
        ) in io_it:
            logger.info(f"Loading {dwi}")
            data, affine = load_nifti(dwi)
            bvals, bvecs = read_bvals_bvecs(bval, bvec)

            # If all b-values are smaller or equal to the b0 threshold, it is
            # assumed that no thresholding is requested
            if any(mask_non_weighted_bvals(bvals, b0_threshold)):
                if b0_threshold < bvals.min():
                    warn(
                        f"b0_threshold (value: {b0_threshold}) is too low, "
                        "increase your b0_threshold. It should be higher than the "
                        f"first b0 value ({bvals.min()}).",
                        stacklevel=2,
                    )
            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )
            mask_vol = load_nifti_data(maskfile).astype(bool)

            n_params = ((sh_order_max + 1) * (sh_order_max + 2)) / 2
            if data.shape[-1] < n_params:
                raise ValueError(
                    f"You need at least {n_params} unique DWI volumes to "
                    f"compute fiber odfs. You currently have: {data.shape[-1]}"
                    " DWI volumes."
                )

            peaks_sphere = (
                default_sphere if sphere_name is None else get_sphere(name=sphere_name)
            )

            logger.info("FORECAST computation started.")
            forecast_model = ForecastModel(
                gtab,
                sh_order_max=sh_order_max,
                lambda_lb=lambda_lb,
                dec_alg=dec_alg,
                sphere=peaks_sphere.vertices,
                lambda_csd=lambda_csd,
            )

            peaks_forecast = peaks_from_model(
                model=forecast_model,
                data=data,
                sphere=peaks_sphere,
                relative_peak_threshold=relative_peak_threshold,
                min_separation_angle=min_separation_angle,
                mask=mask_vol,
                return_sh=True,
                sh_order_max=sh_order_max,
                normalize_peaks=True,
                parallel=parallel,
                num_processes=num_processes,
            )
            peaks_forecast.affine = affine

            save_pam(opam, peaks_forecast)

            logger.info("FORECAST computation completed.")

            if extract_pam_values:
                pam_to_niftis(
                    peaks_forecast,
                    fname_shm=oshm,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_gfa=ogfa,
                    fname_sphere=osphere,
                    fname_b=ob,
                    fname_qa=oqa,
                    reshape_dirs=True,
                )

            dname_ = Path(opam).parent
            msg = (
                "Pam5 file saved in current directory"
                if dname_ == ""
                else f"Pam5 file saved in {dname_}"
            )
            logger.info(msg)

            return io_it


class ReconstFwdtiFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "fwdti"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        fit_method="NLS",
        b0_threshold=50,
        bvecs_tol=0.01,
        npeaks=1,
        sigma=None,
        save_metrics=None,
        nifti_tensor=True,
        extract_pam_values=False,
        out_dir="",
        out_tensor="fwdti_tensors.nii.gz",
        out_fa="fwdti_fa.nii.gz",
        out_ga="fwdti_ga.nii.gz",
        out_rgb="fwdti_rgb.nii.gz",
        out_md="fwdti_md.nii.gz",
        out_ad="fwdti_ad.nii.gz",
        out_rd="fwdti_rd.nii.gz",
        out_mode="fwdti_mode.nii.gz",
        out_evec="fwdti_evecs.nii.gz",
        out_eval="fwdti_evals.nii.gz",
        out_pam="fwdti_peaks.pam5",
        out_peaks_dir="fwdti_peaks_dirs.nii.gz",
        out_peaks_values="fwdti_peaks_values.nii.gz",
        out_peaks_indices="fwdti_peaks_indices.nii.gz",
        out_sphere="fwdti_sphere.txt",
        out_qa="fwdti_qa.nii.gz",
    ):
        """Workflow for Free Water Elimination Diffusion Tensor Model.

        Performs a Free Water Elimination Diffusion Tensor reconstruction
        :footcite:p:`NetoHenriques2017` on the files by 'globing' ``input_files`` and
        saves the DTI metrics in a directory specified by ``out_dir``.

        Parameters
        ----------
        input_files : string
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvectors files at once.
        mask_files : string
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once.
        fit_method : string, optional
            Controls the method used to fit the FW-DTI model. You can choose between a
            simpler linear approach (WLS) or a more complex non-linear approach (NLS).
            Both methods are described in :footcite:p:`NetoHenriques2017`.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Threshold used to check that norm(bvec) = 1 +/- bvecs_tol
        npeaks : int, optional
            Number of peaks/eigen vectors to save in each voxel. DTI generates
            3 eigen values and eigen vectors. The principal eigenvector is
            saved by default.
        sigma : float, optional
            An estimate of the variance. :footcite:t:`Chang2005` recommend to
            use 1.5267 * std(background_noise), where background_noise is
            estimated from some part of the image known to contain no signal
            (only noise) b-vectors are unit vectors.
        save_metrics : variable string, optional
            List of metrics to save.
            Possible values: fa, ga, rgb, md, ad, rd, mode, tensor, evec, eval
        nifti_tensor : bool, optional
            Whether the tensor is saved in the standard Nifti format or in an
            alternate format that is used by other software (e.g., FSL): a
            4-dimensional volume (shape (i, j, k, 6)) with
            Dxx, Dxy, Dxz, Dyy, Dyz, Dzz on the last dimension.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        out_dir : string, optional
            Output directory. (default current directory)
        out_tensor : string, optional
            Name of the tensors volume to be saved.
            Per default, this will be saved following the nifti standard:
            with the tensor elements as Dxx, Dxy, Dyy, Dxz, Dyz, Dzz on the
            last (5th) dimension of the volume (shape: (i, j, k, 1, 6)). If
            `nifti_tensor` is False, this will be saved in an alternate format
            that is used by other software (e.g., FSL): a
            4-dimensional volume (shape (i, j, k, 6)) with Dxx, Dxy, Dxz, Dyy,
            Dyz, Dzz on the last dimension.
        out_fa : string, optional
            Name of the fractional anisotropy volume to be saved.
        out_ga : string, optional
            Name of the geodesic anisotropy volume to be saved.
        out_rgb : string, optional
            Name of the color fa volume to be saved.
        out_md : string, optional
            Name of the mean diffusivity volume to be saved.
        out_ad : string, optional
            Name of the axial diffusivity volume to be saved.
        out_rd : string, optional
            Name of the radial diffusivity volume to be saved.
        out_mode : string, optional
            Name of the mode volume to be saved.
        out_evec : string, optional
            Name of the eigenvectors volume to be saved.
        out_eval : string, optional
            Name of the eigenvalues to be saved.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_sphere : string, optional
            Sphere vertices name to be saved.
        out_qa : string, optional
            Name of the Quantitative Anisotropy to be saved.

        References
        ----------
        .. footbibliography::

        """
        save_metrics = save_metrics or []

        io_it = self.get_io_iterator()

        if fit_method.upper() not in common_fit_methods:
            raise ValueError(
                f"Unknown fit method {fit_method}. "
                f"Supported methods are {common_fit_methods}"
            )

        optional_args = {}
        if fit_method.upper() in ["NLS", "NLLS"]:
            optional_args["sigma"] = sigma

        for (
            dwi,
            bval,
            bvec,
            mask,
            otensor,
            ofa,
            oga,
            orgb,
            omd,
            oad,
            orad,
            omode,
            oevecs,
            oevals,
            opam,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            osphere,
            oqa,
        ) in io_it:
            logger.info(f"Computing FWDTI metrics for {dwi}")
            data, affine = load_nifti(dwi)

            if mask is not None:
                mask = load_nifti_data(mask).astype(bool)

            bvals, bvecs = read_bvals_bvecs(bval, bvec)
            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )

            fwdti_model = FreeWaterTensorModel(
                gtab, fit_method=fit_method, **optional_args
            )
            fwdti_fit = fwdti_model.fit(data, mask=mask)

            if not save_metrics:
                save_metrics = [
                    "fa",
                    "md",
                    "rd",
                    "ad",
                    "ga",
                    "rgb",
                    "mode",
                    "evec",
                    "eval",
                    "tensor",
                ]

            FA = fwdti_fit.fa
            FA[np.isnan(FA)] = 0
            FA = np.clip(FA, 0, 1)

            if "tensor" in save_metrics:
                tensor_vals = lower_triangular(fwdti_fit.quadratic_form)

                if nifti_tensor:
                    ten_img = nifti1_symmat(tensor_vals, affine=affine)
                else:
                    alt_order = [0, 1, 3, 2, 4, 5]
                    ten_img = nib.Nifti1Image(
                        tensor_vals[..., alt_order].astype(np.float32), affine
                    )

                nib.save(ten_img, otensor)

            if "fa" in save_metrics:
                save_nifti(ofa, FA.astype(np.float32), affine)

            if "ga" in save_metrics:
                GA = geodesic_anisotropy(fwdti_fit.evals)
                save_nifti(oga, GA.astype(np.float32), affine)

            if "rgb" in save_metrics:
                RGB = color_fa(FA, fwdti_fit.evecs)
                save_nifti(orgb, RGB, affine, as_decfa=True)

            if "md" in save_metrics:
                MD = mean_diffusivity(fwdti_fit.evals)
                save_nifti(omd, MD.astype(np.float32), affine)

            if "ad" in save_metrics:
                AD = axial_diffusivity(fwdti_fit.evals)
                save_nifti(oad, AD.astype(np.float32), affine)

            if "rd" in save_metrics:
                RD = radial_diffusivity(fwdti_fit.evals)
                save_nifti(orad, RD.astype(np.float32), affine)

            if "mode" in save_metrics:
                MODE = get_mode(fwdti_fit.quadratic_form)
                save_nifti(omode, MODE.astype(np.float32), affine)

            if "evec" in save_metrics:
                save_nifti(oevecs, fwdti_fit.evecs.astype(np.float32), affine)

            if "eval" in save_metrics:
                save_nifti(oevals, fwdti_fit.evals.astype(np.float32), affine)

            if save_metrics:
                msg = f"FWDTI metrics saved to {Path(out_dir).resolve()}"
                logger.info(msg)
                for metric in save_metrics:
                    logger.info(self.last_generated_outputs[f"out_{metric}"])

            pam = tensor_to_pam(
                fwdti_fit.evals.astype(np.float32),
                fwdti_fit.evecs.astype(np.float32),
                affine,
                sphere=default_sphere,
                generate_peaks_indices=False,
                npeaks=npeaks,
            )

            save_pam(opam, pam)

            if extract_pam_values:
                pam_to_niftis(
                    pam,
                    fname_peaks_dir=opeaks_dir,
                    fname_peaks_values=opeaks_values,
                    fname_peaks_indices=opeaks_indices,
                    fname_sphere=osphere,
                    fname_qa=oqa,
                    reshape_dirs=True,
                )


class ReconstForceFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "force"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        b0_threshold=50,
        bvecs_tol=0.01,
        penalty=1e-5,
        n_neighbors=50,
        use_exact=False,
        posterior_beta=2000.0,
        compute_odf=False,
        max_angle=25.0,
        max_step_angle=8.0,
        match_dof=12,
        max_basis_condition=20.0,
        max_uncertainty=15.0,
        fill_relative_peak_threshold=0.5,
        fill_min_separation_angle=25.0,
        coherence_angle=5.0,
        robust_angle=25.0,
        continuity_alpha=0.25,
        continuity_power=4.0,
        max_link_angle=45.0,
        num_simulations=500000,
        wm_threshold=0.5,
        tortuosity=False,
        odi_range=None,
        num_odi_values=None,
        wm_d_par_range=None,
        wm_d_perp_range=None,
        gm_d_iso_range=None,
        csf_d=None,
        num_cpus=-1,
        seed=DEFAULT_FORCE_SEED,
        use_cache=True,
        compute_kurtosis=False,
        engine="serial",
        save_metrics=None,
        verbose=False,
        out_dir="",
        out_fa="fa.nii.gz",
        out_md="md.nii.gz",
        out_rd="rd.nii.gz",
        out_wm_fraction="wm_fraction.nii.gz",
        out_gm_fraction="gm_fraction.nii.gz",
        out_csf_fraction="csf_fraction.nii.gz",
        out_num_fibers="num_fibers.nii.gz",
        out_dispersion="dispersion.nii.gz",
        out_nd="nd.nii.gz",
        out_ufa="ufa.nii.gz",
        out_uncertainty="uncertainty.nii.gz",
        out_ambiguity="ambiguity.nii.gz",
        out_mk="mk.nii.gz",
        out_ak="ak.nii.gz",
        out_rk="rk.nii.gz",
        out_kfa="kfa.nii.gz",
        out_entropy="entropy.nii.gz",
        out_predicted_signal="predicted_signal.nii.gz",
        out_pam="peaks.pam5",
        out_micro_uncertainty_dir="microstructure_uncertainty",
        out_micro_ambiguity_dir="microstructure_ambiguity",
    ):
        """Workflow for FORCE microstructure reconstruction.

        Performs FORCE (FORward matching for Complex microstructure Estimation)
        reconstruction :footcite:p:`Shah2026` on the files by 'globing'
        ``input_files`` and saves the FORCE metrics in a directory specified
        by ``out_dir``.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvectors files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Threshold used to check that norm(bvec) = 1 +/- bvecs_tol.
        penalty : float, optional
            Penalty weight for fiber complexity in the FORCE model.
        n_neighbors : int, optional
            Number of neighbors for signal matching.
        use_exact : bool, optional
            Use best match instead of posterior averaging.
        posterior_beta : float, optional
            Softmax temperature for posterior averaging.
        compute_odf : bool, optional
            Compute posterior ODF maps.
        max_angle : float, optional
            Largest rotation of a fiber axis away from its library axis, in
            degrees.
        max_step_angle : float, optional
            Largest rotation of a fiber axis in one Gauss-Newton iteration of
            the alignment, in degrees.
        match_dof : int, optional
            Effective number of parameters absorbed by the match when the
            residual is turned into a noise level.
        max_basis_condition : float, optional
            Largest condition number accepted for the spherical harmonic basis
            of a shell; shells with a worse basis are not used to align fibers.
        max_uncertainty : float, optional
            Peaks whose axis the data leave uncertain by more than this (RMS,
            in degrees) are not reported.
        fill_relative_peak_threshold : float, optional
            Relative peak threshold of the posterior-ODF peaks given to
            white-matter voxels left without a peak.
        fill_min_separation_angle : float, optional
            Minimum angle, in degrees, between those posterior-ODF peaks.
        coherence_angle : float, optional
            Expected angle, in degrees, between a fiber and its continuation in
            the next voxel; sets the strength of the continuity term.
        robust_angle : float, optional
            Scale, in degrees, of the robust (Welsch) continuity penalty.
        continuity_alpha : float, optional
            Baseline weight of the fiber-continuity kernel
            ``alpha + (1 - alpha) |offset . axis|^power``.
        continuity_power : float, optional
            Exponent of the fiber-continuity kernel.
        max_link_angle : float, optional
            Fibers of neighboring voxels further apart than this, in degrees,
            are not linked.
        num_simulations : int, optional
            Number of simulated voxels for the simulation library.
        wm_threshold : float, optional
            Minimum white-matter signal fraction for a simulated voxel to be
            assigned fiber-orientation labels when building the library. Also
            the white-matter fraction above which voxels left without a peak
            take the peaks of their posterior ODF.
        tortuosity : bool, optional
            Constrain the white-matter perpendicular diffusivity through the
            tortuosity model instead of sampling ``wm_d_perp_range``
            independently.
        odi_range : variable float, optional
            Two values ``min max`` giving the orientation-dispersion-index
            prior range sampled when building the simulation library. If not
            set, the FORCE default ``0.01 0.3`` is used.
        num_odi_values : int, optional
            Number of points in the ODI sampling grid. If not set, the grid is
            autoscaled from ``odi_range`` so its sampling density matches the
            default grid (10 points across ``0.01 0.3``).
        wm_d_par_range : variable float, optional
            Two values ``min max`` (in mm^2/s) for the white-matter parallel
            (axial) diffusivity prior. If not set, defaults to
            ``0.002 0.003``.
        wm_d_perp_range : variable float, optional
            Two values ``min max`` (in mm^2/s) for the white-matter
            perpendicular (radial) diffusivity prior. Ignored when
            ``tortuosity`` is set. If not set, defaults to ``0.0003 0.0015``.
        gm_d_iso_range : variable float, optional
            Two values ``min max`` (in mm^2/s) for the gray-matter isotropic
            diffusivity prior. If not set, defaults to ``0.0007 0.0012``.
        csf_d : float, optional
            Fixed CSF isotropic diffusivity in mm^2/s. If not set, defaults to
            ``0.003``.
        num_cpus : int, optional
            Number of CPU cores for simulation generation. Use -1 to use
            all available cores.
        seed : int, optional
            Random seed for reproducible simulation-library generation.
            Identical seeds yield identical libraries for any ``num_cpus``.
        use_cache : bool, optional
            Load cached simulations if available.
        compute_kurtosis : bool, optional
            Compute kurtosis metrics (mk, ak, rk, kfa) during simulation.
        engine : string, optional
            Parallel engine for fitting: "ray" or "serial". If "ray" is
            requested but not installed, falls back to "serial" with a warning.
        save_metrics : variable string, optional
            List of metrics to save. Possible values: fa, md, rd, wm_fraction,
            gm_fraction, csf_fraction, num_fibers, dispersion, nd, ufa, uncertainty,
            ambiguity, mk, ak, rk, kfa, entropy, predicted_signal.
            If not set, all available metrics are saved.
        verbose : bool, optional
            Whether to print verbose messages during processing.
        out_dir : string or Path, optional
            Output directory.
        out_fa : string, optional
            Name of the fractional anisotropy volume to be saved.
        out_md : string, optional
            Name of the mean diffusivity volume to be saved.
        out_rd : string, optional
            Name of the radial diffusivity volume to be saved.
        out_wm_fraction : string, optional
            Name of the white matter fraction volume to be saved.
        out_gm_fraction : string, optional
            Name of the gray matter fraction volume to be saved.
        out_csf_fraction : string, optional
            Name of the CSF fraction volume to be saved.
        out_num_fibers : string, optional
            Name of the number of fibers volume to be saved.
        out_dispersion : string, optional
            Name of the orientation dispersion volume to be saved.
        out_nd : string, optional
            Name of the neurite density volume to be saved.
        out_ufa : string, optional
            Name of the micro-FA volume to be saved.
        out_uncertainty : string, optional
            Name of the uncertainty volume to be saved.
        out_ambiguity : string, optional
            Name of the ambiguity volume to be saved.
        out_mk : string, optional
            Name of the mean kurtosis volume to be saved (requires compute_kurtosis).
        out_ak : string, optional
            Name of the axial kurtosis volume to be saved (requires compute_kurtosis).
        out_rk : string, optional
            Name of the radial kurtosis volume to be saved (requires compute_kurtosis).
        out_kfa : string, optional
            Name of the kurtosis FA volume to be saved (requires compute_kurtosis).
        out_entropy : string, optional
            Name of the entropy volume to be saved (requires use_posterior).
        out_predicted_signal : string, optional
            Name of the predicted signal volume to be saved.
        out_pam : string, optional
            Name of the peaks file to be saved (in .pam5 format).
        out_micro_uncertainty_dir : string, optional
            Name of the subdirectory for per-microstructure uncertainty maps
            (weighted IQR of posterior density, normalized by prior range).
            Maps saved: fa, md, rd, wm_fraction, gm_fraction, csf_fraction,
            num_fibers, dispersion, nd, ufa, mk, ak, rk, kfa.
        out_micro_ambiguity_dir : string, optional
            Name of the subdirectory for per-microstructure ambiguity maps
            (FWHM of posterior density, normalized by prior range).
            Maps saved: fa, md, rd, wm_fraction, gm_fraction, csf_fraction,
            num_fibers, dispersion, nd, ufa, mk, ak, rk, kfa.

        References
        ----------
        .. footbibliography::

        """
        from dipy.reconst.force import MICRO_PARAMS, FORCEModel
        from dipy.sims.force import get_default_diffusivity_config
        from dipy.utils.optpkg import optional_package

        use_posterior = not use_exact
        save_metrics = save_metrics or []

        # Assemble the simulation-library prior overrides. Any range left
        # unset falls back to the FORCE defaults (see
        # ``get_default_diffusivity_config``), so the defaults are unchanged
        # unless the user explicitly passes one of these options.
        def _as_range(name, value):
            values = tuple(float(v) for v in value)
            if len(values) != 2:
                raise ValueError(
                    f"'{name}' expects exactly two values (min max); "
                    f"got {len(values)}: {value}."
                )
            if values[0] > values[1]:
                raise ValueError(
                    f"'{name}' min ({values[0]}) must not exceed max ({values[1]})."
                )
            return values

        diffusivity_overrides = {
            "wm_d_par_range": wm_d_par_range,
            "wm_d_perp_range": wm_d_perp_range,
            "gm_d_iso_range": gm_d_iso_range,
            "csf_d": csf_d,
        }
        if any(v is not None for v in diffusivity_overrides.values()):
            diffusivity_config = get_default_diffusivity_config()
            for key, value in diffusivity_overrides.items():
                if value is None:
                    continue
                diffusivity_config[key] = (
                    float(value) if key == "csf_d" else _as_range(key, value)
                )
        else:
            diffusivity_config = None

        gen_range_kwargs = {}
        if odi_range is not None:
            gen_range_kwargs["odi_range"] = _as_range("odi_range", odi_range)

        if engine == "ray":
            _, has_ray, _ = optional_package("ray")
            if not has_ray:
                logger.warning(
                    "Ray is not installed. Falling back to serial engine. "
                    "Install ray with: pip install ray"
                )
                engine = "serial"

        io_it = self.get_io_iterator()

        for (
            dwi,
            bval,
            bvec,
            mask,
            ofa,
            omd,
            ord_,
            owm_fraction,
            ogm_fraction,
            ocsf_fraction,
            onum_fibers,
            odispersion,
            ond,
            oufa,
            ouncertainty,
            oambiguity,
            omk,
            oak,
            ork,
            okfa,
            oentropy,
            opredicted_signal,
            opeaks,
            omicro_unc_dir,
            omicro_amb_dir,
        ) in io_it:
            logger.info(f"Computing FORCE metrics for {dwi}")
            data, affine = load_nifti(dwi)

            bvals, bvecs = read_bvals_bvecs(bval, bvec)
            gtab = gradient_table(
                bvals,
                bvecs=bvecs,
                b0_threshold=b0_threshold,
                atol=bvecs_tol,
            )

            if mask is not None:
                mask = load_nifti_data(mask).astype(bool)

            model = FORCEModel(
                gtab,
                penalty=penalty,
                n_neighbors=n_neighbors,
                use_posterior=use_posterior,
                posterior_beta=posterior_beta,
                compute_odf=compute_odf,
                max_angle=max_angle,
                max_step_angle=max_step_angle,
                match_dof=match_dof,
                max_basis_condition=max_basis_condition,
                verbose=verbose,
            )

            logger.info("Generating FORCE simulation library...")
            model.generate(
                num_simulations=num_simulations,
                num_cpus=num_cpus,
                seed=seed,
                use_cache=use_cache,
                compute_dki=compute_kurtosis,
                wm_threshold=wm_threshold,
                tortuosity=tortuosity,
                num_odi_values=num_odi_values,
                diffusivity_config=diffusivity_config,
                verbose=verbose,
                **gen_range_kwargs,
            )

            logger.info("Fitting FORCE model...")
            force_fit = model.fit(
                data,
                mask=mask,
                engine=engine,
                n_jobs=-1,
                verbose=verbose,
            )
            from dipy.io.peaks import save_pam
            from dipy.reconst.force import force_peaks

            logger.info("Extracting peaks...")
            res_peaks = force_peaks(
                force_fit,
                mask=mask,
                voxel_size=nib.affines.voxel_sizes(affine),
                max_uncertainty=max_uncertainty,
                wm_threshold=wm_threshold,
                fill_relative_peak_threshold=fill_relative_peak_threshold,
                fill_min_separation_angle=fill_min_separation_angle,
                coherence_angle=coherence_angle,
                robust_angle=robust_angle,
                continuity_alpha=continuity_alpha,
                continuity_power=continuity_power,
                max_link_angle=max_link_angle,
            )

            save_pam(opeaks, res_peaks, affine=affine)

            always_metrics = [
                "fa",
                "md",
                "rd",
                "wm_fraction",
                "gm_fraction",
                "csf_fraction",
                "num_fibers",
                "dispersion",
                "nd",
                "ufa",
                "uncertainty",
                "ambiguity",
                "predicted_signal",
            ]
            conditional_metrics = []
            if compute_kurtosis:
                conditional_metrics.extend(["mk", "ak", "rk", "kfa"])
            if use_posterior:
                conditional_metrics.append("entropy")

            metrics_to_save = save_metrics or (always_metrics + conditional_metrics)

            output_map = {
                "fa": (ofa, force_fit.fa),
                "md": (omd, force_fit.md),
                "rd": (ord_, force_fit.rd),
                "wm_fraction": (owm_fraction, force_fit.wm_fraction),
                "gm_fraction": (ogm_fraction, force_fit.gm_fraction),
                "csf_fraction": (ocsf_fraction, force_fit.csf_fraction),
                "num_fibers": (onum_fibers, force_fit.num_fibers),
                "dispersion": (odispersion, force_fit.dispersion),
                "nd": (ond, force_fit.nd),
                "ufa": (oufa, force_fit.ufa_voxel),
                "uncertainty": (ouncertainty, force_fit.uncertainty),
                "ambiguity": (oambiguity, force_fit.ambiguity),
                "mk": (omk, force_fit.mk),
                "ak": (oak, force_fit.ak),
                "rk": (ork, force_fit.rk),
                "kfa": (okfa, force_fit.kfa),
                "entropy": (oentropy, force_fit.entropy),
                "predicted_signal": (opredicted_signal, force_fit.predicted_signal),
            }

            for metric in metrics_to_save:
                if metric not in output_map:
                    logger.warning(f"Unknown metric '{metric}', skipping.")
                    continue
                out_path, data_arr = output_map[metric]
                if data_arr is None:
                    logger.warning(
                        f"Metric '{metric}' not available for this configuration, "
                        "skipping."
                    )
                    continue
                save_nifti(out_path, data_arr.astype(np.float32), affine)

            micro_unc_map = {
                p: getattr(force_fit, f"uncertainty_{p}", None) for p in MICRO_PARAMS
            }
            micro_amb_map = {
                p: getattr(force_fit, f"ambiguity_{p}", None) for p in MICRO_PARAMS
            }

            unc_dir = Path(omicro_unc_dir)
            amb_dir = Path(omicro_amb_dir)
            unc_dir.mkdir(parents=True, exist_ok=True)
            amb_dir.mkdir(parents=True, exist_ok=True)

            for param in MICRO_PARAMS:
                u_data = micro_unc_map.get(param)
                if u_data is not None and np.issubdtype(
                    getattr(u_data, "dtype", type(None)), np.floating
                ):
                    save_nifti(
                        str(unc_dir / f"{param}.nii.gz"),
                        u_data.astype(np.float32),
                        affine,
                    )
                a_data = micro_amb_map.get(param)
                if a_data is not None and np.issubdtype(
                    getattr(a_data, "dtype", type(None)), np.floating
                ):
                    save_nifti(
                        str(amb_dir / f"{param}.nii.gz"),
                        a_data.astype(np.float32),
                        affine,
                    )

            logger.info(
                f"Per-microstructure uncertainty maps saved to {unc_dir.resolve()}"
            )
            logger.info(
                f"Per-microstructure ambiguity maps saved to {amb_dir.resolve()}"
            )

            logger.info(f"FORCE metrics saved to {Path(out_dir).resolve()}")


class ReconstOdffpFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "odffp"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        mask_files,
        *,
        b0_threshold=50.0,
        bvecs_tol=0.01,
        dict_file=None,
        dict_size=1000000,
        max_peaks_num=3,
        equal_fibers=False,
        p_iso=None,
        p_fib=None,
        f_in=None,
        d_iso=None,
        d_a=None,
        d_e=None,
        d_r=None,
        max_chunk_size=10000,
        assert_faster_d_a=False,
        tortuosity_approximation=False,
        seed=42,
        sphere_name=None,
        sampling_length=1.2,
        penalty=1e-5,
        sh_order_max=8,
        keep_negative_odf=False,
        zero_baseline_odf=False,
        output_measured_odf=False,
        matching_precision="float32",
        num_threads=None,
        engine="serial",
        n_jobs=-1,
        vox_per_chunk=None,
        save_dict=False,
        normalize_peaks=False,
        extract_pam_values=False,
        verbose=False,
        out_dir="",
        out_pam="peaks.pam5",
        out_dict="odf_dict.npz",
        out_num_fibers="num_fibers.nii.gz",
        out_free_water="free_water.nii.gz",
        out_predicted_signal="predicted_signal.nii.gz",
        out_shm="shm.nii.gz",
        out_peaks_dir="peaks_dirs.nii.gz",
        out_peaks_values="peaks_values.nii.gz",
        out_peaks_indices="peaks_indices.nii.gz",
        out_gfa="gfa.nii.gz",
        out_qa="qa.nii.gz",
    ):
        """Workflow for ODF-Fingerprinting (ODF-FP) reconstruction.

        Performs ODF-FP :footcite:p:`Baete2019,Filipiak2022` on the files by
        'globing' ``input_files`` and saves the peaks and the microstructure
        maps in a directory specified by ``out_dir``.

        The ODF of every voxel is reconstructed with GQI and matched against a
        dictionary of ODF fingerprints simulated from a multi-compartment
        model. The dictionary is generated for the gradient table of the input
        data, or loaded from ``dict_file`` when it was saved by a previous run
        with ``save_dict``.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string or Path
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvectors files at once.
        mask_files : string or Path
            Path to the input masks. This path may contain wildcards to use
            multiple masks at once.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Threshold used to check that norm(bvec) = 1 +/- bvecs_tol.
        dict_file : string, optional
            Path to a dictionary archive (``.npz``) saved by a previous run
            with ``save_dict``. If set, the dictionary is loaded instead of
            generated. It must have been generated with the same gradient
            table and sphere as the current run.
        dict_size : int, optional
            Number of fingerprints in the generated dictionary.
        max_peaks_num : int, optional
            Maximum number of fiber compartments in a fingerprint.
        equal_fibers : bool, optional
            Use identical microstructure parameters for all fibers of a
            fingerprint.
        p_iso : variable float, optional
            Two values ``min max`` for the free-water volume fraction. If not
            set, defaults to ``0 1``.
        p_fib : variable float, optional
            Two values ``min max`` for each fiber-compartment volume fraction.
            If not set, defaults to ``0 1``.
        f_in : variable float, optional
            Two values ``min max`` for the intra-axonal signal fraction. If
            not set, defaults to ``0 1``.
        d_iso : variable float, optional
            Two values ``min max`` (in um^2/ms) for the free-water isotropic
            diffusivity. If not set, defaults to ``2 3``.
        d_a : variable float, optional
            Two values ``min max`` (in um^2/ms) for the intra-axonal
            diffusivity. If not set, defaults to ``1.5 2.5``.
        d_e : variable float, optional
            Two values ``min max`` (in um^2/ms) for the extra-axonal axial
            diffusivity. If not set, defaults to ``1.5 2.5``.
        d_r : variable float, optional
            Two values ``min max`` (in um^2/ms) for the extra-axonal radial
            diffusivity. If not set, defaults to ``0.5 1.5``.
        max_chunk_size : int, optional
            Maximum number of fingerprints simulated at once.
        assert_faster_d_a : bool, optional
            Reject fingerprints whose intra-axonal diffusivity is smaller than
            their extra-axonal axial diffusivity.
        tortuosity_approximation : bool, optional
            Derive the extra-axonal radial diffusivity from the intra-axonal
            fraction and diffusivity with the tortuosity approximation.
        seed : int, optional
            Random seed used to generate the dictionary. The same seed always
            yields the same dictionary.
        sphere_name : string, optional
            Name of the full symmetric sphere on which the dictionary and the
            measured ODFs are sampled. If not set, ``repulsion724`` is used.
        sampling_length : float, optional
            Sampling length of the GQI model used to reconstruct the ODFs.
        penalty : float, optional
            Model-complexity penalty applied to fingerprints with more fibers
            during matching, in the interval [0, 0.1].
        sh_order_max : int, optional
            Maximum spherical harmonics order (l) used for alignment,
            matching and to store the matched ODFs.
        keep_negative_odf : bool, optional
            Keep negative ODF samples instead of setting them to zero before
            normalization.
        zero_baseline_odf : bool, optional
            Subtract the minimum of each ODF before normalization.
        output_measured_odf : bool, optional
            Store the measured (GQI) ODF of each voxel instead of the matched
            dictionary ODF.
        matching_precision : string, optional
            Floating-point precision used for fingerprint matching:
            ``float32`` or ``float64``.
        num_threads : int, optional
            Number of threads used by the matching kernels. If not set, the
            default number of OpenMP threads is used.
        engine : string, optional
            Parallel engine for fitting: "ray" or "serial". If "ray" is
            requested but not installed, falls back to "serial" with a warning.
        n_jobs : int, optional
            Number of processes used by the "ray" engine. Use -1 to use all
            available cores.
        vox_per_chunk : int, optional
            Number of voxels matched per batch. If not set, an engine-specific
            default is used.
        save_dict : bool, optional
            Save the generated dictionary to ``out_dict`` so it can be reused
            with ``dict_file``.
        normalize_peaks : bool, optional
            Divide the peak values of each voxel by its main-peak value. By
            default the peak values are the quantitative anisotropy: the ODF
            amplitude above its isotropic floor, scaled so that the largest
            peak in the volume is 1.
        extract_pam_values : bool, optional
            Save or not to save pam volumes as single nifti files.
        verbose : bool, optional
            Whether to print verbose messages during processing.
        out_dir : string or Path, optional
            Output directory.
        out_pam : string, optional
            Name of the peaks volume to be saved.
        out_dict : string, optional
            Name of the dictionary archive to be saved (requires save_dict).
        out_num_fibers : string, optional
            Name of the number of fibers volume to be saved.
        out_free_water : string, optional
            Name of the free-water fraction volume to be saved.
        out_predicted_signal : string, optional
            Name of the predicted signal volume to be saved.
        out_shm : string, optional
            Name of the spherical harmonics volume to be saved.
        out_peaks_dir : string, optional
            Name of the peaks directions volume to be saved.
        out_peaks_values : string, optional
            Name of the peaks values volume to be saved.
        out_peaks_indices : string, optional
            Name of the peaks indices volume to be saved.
        out_gfa : string, optional
            Name of the generalized FA volume to be saved.
        out_qa : string, optional
            Name of the quantitative anisotropy volume to be saved.

        References
        ----------
        .. footbibliography::

        """
        from dipy.utils.optpkg import optional_package

        def _as_interval(name, value):
            values = tuple(float(v) for v in value)
            if len(values) != 2:
                raise ValueError(
                    f"'{name}' expects exactly two values (min max); "
                    f"got {len(values)}: {value}."
                )
            if values[0] > values[1]:
                raise ValueError(
                    f"'{name}' min ({values[0]}) must not exceed max ({values[1]})."
                )
            return values

        # Any interval left unset falls back to the OdffpDictionary default.
        generate_kwargs = {
            "dict_size": dict_size,
            "max_peaks_num": max_peaks_num,
            "equal_fibers": equal_fibers,
            "max_chunk_size": max_chunk_size,
            "assert_faster_D_a": assert_faster_d_a,
            "tortuosity_approximation": tortuosity_approximation,
        }
        intervals = {
            "p_iso": p_iso,
            "p_fib": p_fib,
            "f_in": f_in,
            "D_iso": d_iso,
            "D_a": d_a,
            "D_e": d_e,
            "D_r": d_r,
        }
        for key, value in intervals.items():
            if value is not None:
                generate_kwargs[key] = _as_interval(key, value)

        if engine == "ray":
            _, has_ray, _ = optional_package("ray")
            if not has_ray:
                logger.warning(
                    "Ray is not installed. Falling back to serial engine. "
                    "Install ray with: pip install ray"
                )
                engine = "serial"

        io_it = self.get_io_iterator()

        for (
            dwi,
            bval,
            bvec,
            maskfile,
            opam,
            odict,
            onum_fibers,
            ofree_water,
            opredicted_signal,
            oshm,
            opeaks_dir,
            opeaks_values,
            opeaks_indices,
            ogfa,
            oqa,
        ) in io_it:
            logger.info(f"Loading {dwi}")
            data, affine = load_nifti(dwi)
            bvals, bvecs = read_bvals_bvecs(bval, bvec)
            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )
            mask = load_nifti_data(maskfile).astype(bool)

            sphere = get_sphere(
                name="repulsion724" if sphere_name is None else sphere_name
            )
            odf_recon_model = GeneralizedQSamplingModel(
                gtab, sampling_length=sampling_length
            )

            if dict_file is not None:
                logger.info(f"Loading ODF-FP dictionary from {dict_file}")
                odf_dict = OdffpDictionary(gtab, sphere=sphere, dict_file=dict_file)
            else:
                logger.info(
                    f"Generating ODF-FP dictionary with {dict_size} fingerprints..."
                )
                odf_dict = OdffpDictionary(gtab, sphere=sphere)
                odf_dict.generate(
                    odf_recon_model=odf_recon_model,
                    rng=np.random.default_rng(seed),
                    **generate_kwargs,
                )
                if save_dict:
                    odf_dict.save(dict_file=odict)
                    logger.info(f"ODF-FP dictionary saved to {odict}")

            logger.info("ODF-FP matching started.")
            model = OdffpModel(
                gtab,
                odf_dict,
                penalty=penalty,
                sh_order_max=sh_order_max,
                drop_negative_odf=not keep_negative_odf,
                zero_baseline_odf=zero_baseline_odf,
                output_dict_odf=not output_measured_odf,
                matching_precision=matching_precision,
                num_threads=num_threads,
                odf_recon_model=odf_recon_model,
            )
            fit_kwargs = {"engine": engine, "n_jobs": n_jobs, "verbose": verbose}
            if vox_per_chunk is not None:
                fit_kwargs["vox_per_chunk"] = vox_per_chunk
            odffp_fit = model.fit(data, mask=mask, **fit_kwargs)

            peaks = odffp_peaks(
                odffp_fit, sh_order_max=sh_order_max, normalize_peaks=normalize_peaks
            )
            peaks.affine = affine
            save_pam(opam, peaks, affine=affine)
            logger.info("ODF-FP matching completed.")

            # Microstructure of the matched fingerprints.
            dict_idx = np.asarray(odffp_fit.dict_idx).astype(int)
            num_fibers = np.where(mask, odf_dict.peaks_per_voxel[dict_idx], 0)
            save_nifti(onum_fibers, num_fibers.astype(np.int32), affine)

            free_water = np.zeros(mask.shape, dtype=np.float32)
            free_water[mask] = np.asarray(odffp_fit.compartment_volume)[mask][:, 0]
            save_nifti(ofree_water, free_water, affine)

            # Signal of the matched fingerprints, scaled by the measured b0.
            if np.any(gtab.b0s_mask):
                s0 = data[..., gtab.b0s_mask].mean(axis=-1)
            else:
                s0 = np.ones(mask.shape)
            predicted = model.predict(odffp_fit, S0=np.where(mask, s0, 0.0))
            save_nifti(opredicted_signal, predicted.astype(np.float32), affine)

            if extract_pam_values:
                save_nifti(oshm, peaks.shm_coeff, affine)
                save_nifti(opeaks_dir, reshape_peaks_for_visualization(peaks), affine)
                save_nifti(opeaks_values, peaks.peak_values, affine)
                save_nifti(opeaks_indices, peaks.peak_indices, affine)
                save_nifti(ogfa, peaks.gfa, affine)
                save_nifti(oqa, peaks.qa, affine)

            logger.info(f"ODF-FP results saved to {Path(opam).parent.resolve()}")
