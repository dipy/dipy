from collections.abc import Sequence
import shutil
import sys

import numpy as np

from dipy.core.gradients import (
    get_bval_indices,
    gradient_table,
    mask_non_weighted_bvals,
    unique_bvals_tolerance,
)
from dipy.denoise.gibbs import gibbs_removal
from dipy.denoise.localpca import localpca, mppca
from dipy.denoise.nlmeans import nlmeans
from dipy.denoise.noise_estimate import estimate_sigma
from dipy.denoise.patch2self import patch2self
from dipy.denoise.pca_noise_estimate import pca_noise_estimate
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti, save_nifti
from dipy.segment.threshold import otsu
from dipy.utils.logging import logger
from dipy.workflows.multi_io import resolve_matching_files
from dipy.workflows.utils import load_mask
from dipy.workflows.workflow import Workflow

DENOISING_METHODS = ("auto", "patch2self", "mppca", "nlmeans")


def estimate_dwi_snr(*, data, b0s_mask):
    """Estimate the mean SNR of the diffusion-weighted volumes.

    The noise standard deviation is estimated per volume with
    :func:`dipy.denoise.noise_estimate.estimate_sigma`. The signal is the
    mean of the diffusion-weighted volumes inside a foreground mask obtained
    by Otsu thresholding of the mean volume.

    Parameters
    ----------
    data : ndarray
        4D diffusion data.
    b0s_mask : ndarray
        Boolean array of length ``data.shape[-1]``, True for b0 volumes.

    Returns
    -------
    float
        Mean SNR over the diffusion-weighted volumes. ``inf`` when the noise
        estimate is zero, ``nan`` when there is no diffusion-weighted volume.
    """
    dwi_mask = ~b0s_mask
    if not dwi_mask.any():
        return np.nan
    dwi = data[..., dwi_mask]
    mean_vol = dwi.mean(axis=-1)
    foreground = mean_vol > otsu(mean_vol)
    if not foreground.any():
        return np.nan
    sigma = estimate_sigma(dwi).mean()
    signal = dwi[foreground].mean()
    if sigma == 0:
        return np.inf
    return float(signal / sigma)


def estimate_shell_snr(*, data, bvals, b0_threshold=50, tol=20):
    """Estimate the SNR of each diffusion-weighted shell.

    Parameters
    ----------
    data : ndarray
        4D diffusion data.
    bvals : ndarray or None
        b-values, one per volume. ``None`` treats every volume as one
        diffusion-weighted shell.
    b0_threshold : float, optional
        b-value at or below which a volume counts as a b0.
    tol : float, optional
        Largest b-value difference within a shell.

    Returns
    -------
    dict
        ``median b-value of the shell -> SNR`` from
        :func:`estimate_dwi_snr`, the key ``None``
        for the single shell of ``bvals=None``; empty without a
        diffusion-weighted volume.
    """
    if bvals is None:
        return {
            None: estimate_dwi_snr(data=data, b0s_mask=np.zeros(data.shape[-1], bool))
        }
    bvals = np.asarray(bvals, dtype=float)
    dwi = ~mask_non_weighted_bvals(bvals, b0_threshold)
    if not dwi.any():
        return {}
    snr = {}
    for shell in unique_bvals_tolerance(bvals[dwi], tol=tol):
        volumes = np.intersect1d(
            get_bval_indices(bvals, shell, tol=tol), np.flatnonzero(dwi)
        )
        snr[int(round(np.median(bvals[volumes])))] = estimate_dwi_snr(
            data=data[..., volumes], b0s_mask=np.zeros(len(volumes), bool)
        )
    return snr


def _shell_text(*, bval):
    return "" if bval is None else f" at b={bval}"


def select_denoising_method(
    *, n_volumes, n_dwi, shell_snr, min_volumes=10, min_directions=30, min_snr=5.0
):
    """Choose a denoising method from the data characteristics.

    Patch2Self regresses each volume on all the others, so it needs many
    diffusion-weighted volumes with enough signal to learn from. With few
    directions and low SNR the regression shrinks every volume toward their
    common mean and the angular contrast is lost. MP-PCA works on local
    patches and degrades more gracefully in that regime. Non-local means is
    the fallback for 3D data or a handful of volumes, where PCA methods have
    no redundancy to exploit.

    The criteria are checked in order and the first one that matches decides:
    ``min_volumes`` (non-local means), then ``min_directions`` (MP-PCA), then
    ``min_snr`` in any shell (MP-PCA). Patch2Self is returned when none of
    them matches.

    Parameters
    ----------
    n_volumes : int
        Number of volumes in the data (1 for 3D data).
    n_dwi : int
        Number of diffusion-weighted (non-b0) volumes.
    shell_snr : dict
        ``b-value -> estimated SNR`` of each diffusion-weighted shell, from
        :func:`estimate_shell_snr`. A ``nan`` SNR is not checked.
    min_volumes : int, optional
        Below this number of volumes, use non-local means.
    min_directions : int, optional
        Minimum number of diffusion-weighted volumes for Patch2Self.
    min_snr : float, optional
        Minimum SNR of every shell for Patch2Self.

    Returns
    -------
    method : str
        One of ``'patch2self'``, ``'mppca'`` or ``'nlmeans'``.
    reason : str
        Human readable justification of the choice.
    """
    if n_volumes < min_volumes:
        return "nlmeans", f"{n_volumes} volume(s) < {min_volumes}"
    if n_dwi < min_directions:
        return "mppca", f"{n_dwi} diffusion-weighted volumes < {min_directions}"
    measured = {b: s for b, s in shell_snr.items() if not np.isnan(s)}
    if measured:
        bval, snr = min(measured.items(), key=lambda item: item[1])
        if snr < min_snr:
            text = f"estimated SNR {snr:.1f}{_shell_text(bval=bval)} < {min_snr}"
            return "mppca", text
    reason = f"{n_dwi} diffusion-weighted volumes"
    if measured:
        reason += ", estimated SNR " + ", ".join(
            f"{s:.1f}{_shell_text(bval=b)}" for b, s in measured.items()
        )
    return "patch2self", reason


def choose_denoising_method(
    *,
    data,
    bvals,
    b0_threshold=50,
    method="auto",
    min_volumes=10,
    min_directions=30,
    min_snr=5.0,
):
    """Denoising method ``dipy_denoise`` applies to a dataset.

    Parameters
    ----------
    data : ndarray
        3D or 4D data to denoise.
    bvals : ndarray or None
        b-values, one per volume. ``None`` treats every volume as
        diffusion-weighted and rules out Patch2Self.
    b0_threshold : float, optional
        b-value at or below which a volume counts as a b0.
    method : str, optional
        Requested method, case-insensitive. Anything but ``'auto'`` is
        returned lowercased, without checking that it names a method.
    min_volumes : int, optional
        See :func:`select_denoising_method`.
    min_directions : int, optional
        See :func:`select_denoising_method`.
    min_snr : float, optional
        See :func:`select_denoising_method`; checked in every shell.

    Returns
    -------
    method : str
        Lowercased method: for ``'auto'``, one of ``'patch2self'``,
        ``'mppca'`` or ``'nlmeans'``; otherwise the requested one, such as
        ``'lpca'``.
    reason : str
        Human readable justification of the choice.
    """
    method = method.lower()
    if method != "auto":
        return method, "requested in the configuration"
    n_volumes = data.shape[3] if data.ndim == 4 else 1
    b0s_mask = np.zeros(n_volumes, dtype=bool)
    if bvals is not None:
        b0s_mask = mask_non_weighted_bvals(np.asarray(bvals), b0_threshold)
    shell_snr = (
        estimate_shell_snr(data=data, bvals=bvals, b0_threshold=b0_threshold)
        if data.ndim == 4
        else {}
    )
    chosen, reason = select_denoising_method(
        n_volumes=n_volumes,
        n_dwi=int((~b0s_mask).sum()),
        shell_snr=shell_snr,
        min_volumes=min_volumes,
        min_directions=min_directions,
        min_snr=min_snr,
    )
    if chosen == "patch2self" and bvals is None:
        chosen, reason = "mppca", "no b-values file for 'patch2self'"
    return chosen, reason


class DenoiseFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "denoise"

    def run(
        self,
        input_files,
        *,
        bvalues_files=None,
        mask_files=None,
        method="auto",
        b0_threshold=50,
        min_volumes=10,
        min_directions=30,
        min_snr=5.0,
        patch_radius=2,
        model="ols",
        ver=3,
        clip_negative_vals=False,
        sigma=0.0,
        block_radius=5,
        rician=True,
        num_threads=None,
        out_dir="",
        out_denoised="dwi_denoised.nii.gz",
    ):
        """Denoise diffusion data, selecting the method from the data.

        With ``method='auto'``, the method is chosen per input file from the
        number of volumes, the number of diffusion-weighted volumes and an
        estimate of their SNR. See :footcite:p:`Fadnavis2020`,
        :footcite:p:`Veraart2016a` and :footcite:p:`Descoteaux2008a` for the
        underlying methods.

        An explicit ``method`` takes precedence over the selection thresholds:
        ``min_volumes``, ``min_directions`` and ``min_snr`` are only read with
        ``method='auto'``. In that case the criteria are checked in the
        following order and the first one that matches decides:

        1. fewer than ``min_volumes`` volumes: 'nlmeans';
        2. fewer than ``min_directions`` diffusion-weighted volumes: 'mppca';
        3. estimated SNR below ``min_snr`` in any shell: 'mppca';
        4. otherwise 'patch2self', or 'mppca' when no ``bvalues_files`` is
           given.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : variable string or Path, optional
            Path to the b-values files, one per input volume. Required for
            'patch2self' and used by 'auto' to separate b0 volumes from
            diffusion-weighted ones. Without it, 'auto' treats every volume
            as diffusion-weighted.
        mask_files : variable string or Path, optional
            Path to the brain masks, one per input volume. Voxels outside the
            mask keep their original values.
        method : string, optional
            Denoising method: 'auto', 'patch2self', 'mppca' or 'nlmeans'.
            Any value other than 'auto' forces that method and the
            ``min_volumes``, ``min_directions`` and ``min_snr`` thresholds are
            ignored.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        min_volumes : int, optional
            'auto' only. Below this number of volumes, 'nlmeans' is used.
            Checked first: it takes precedence over ``min_directions`` and
            ``min_snr``.
        min_directions : int, optional
            'auto' only. Minimum number of diffusion-weighted volumes for
            'patch2self'; otherwise 'mppca' is used. Checked after
            ``min_volumes`` and before ``min_snr``.
        min_snr : float, optional
            'auto' only. Minimum estimated SNR of every diffusion-weighted
            shell for 'patch2self'; otherwise 'mppca' is used. Checked last,
            only when ``min_volumes`` and ``min_directions`` are both
            satisfied.
        patch_radius : variable int, optional
            Radius of the local patch for 'mppca' and 'nlmeans'.
        model : string, optional
            Linear model for 'patch2self': 'ols', 'ridge' or 'lasso'.
        ver : int, optional
            Version of the Patch2Self algorithm, 1 or 3.
        clip_negative_vals : bool, optional
            'patch2self' only. Set negative values after denoising to 0.
        sigma : float, optional
            'nlmeans' only. Noise standard deviation; 0 estimates it from the
            data.
        block_radius : int, optional
            'nlmeans' only. Block size is ``2 x block_radius + 1``.
        rician : bool, optional
            'nlmeans' only. Assume Rician rather than Gaussian noise.
        num_threads : int, optional
            'mppca' and 'nlmeans' only. Number of OpenMP threads
            to use for parallel processing. If None, uses all available CPU
            threads. Set to 1 to disable parallel processing.
        out_dir : string or Path, optional
            Output directory.
        out_denoised : string, optional
            Name of the resulting denoised volume.

        References
        ----------
        .. footbibliography::

        """
        method = method.lower()
        if method not in DENOISING_METHODS:
            logger.error(
                f"Unknown denoising method '{method}'. "
                f"Choose one of: {', '.join(DENOISING_METHODS)}."
            )
            sys.exit(1)

        if isinstance(patch_radius, list) and len(patch_radius) == 1:
            patch_radius = int(patch_radius[0])

        io_it = self.get_io_iterator()
        n_inputs = len(io_it.inputs[0]) if io_it else 0
        bvalues_files = resolve_matching_files(
            bvalues_files, n_inputs=n_inputs, label="b-values"
        )
        mask_files = resolve_matching_files(mask_files, n_inputs=n_inputs, label="mask")

        for idx, (fpath, odenoised) in enumerate(io_it):
            if self._skip:
                shutil.copy(fpath, odenoised)
                logger.warning("Denoising skipped for now.")
                continue

            logger.info(f"Denoising {fpath}")
            data, affine, image = load_nifti(fpath, return_img=True)
            n_volumes = data.shape[-1] if data.ndim == 4 else 1

            bvals = None
            if bvalues_files is not None:
                bvals, _ = read_bvals_bvecs(bvalues_files[idx], None)
                if len(bvals) != n_volumes:
                    logger.error(
                        f"{len(bvals)} b-values for {n_volumes} volumes in {fpath}."
                    )
                    sys.exit(1)
            mask = load_mask(mask_files, idx=idx, data=data)

            if method == "auto" and data.ndim == 4 and bvalues_files is None:
                logger.warning(
                    "No b-values file given: treating every volume as "
                    "diffusion-weighted for method selection."
                )
            chosen, reason = choose_denoising_method(
                data=data,
                bvals=bvals,
                b0_threshold=b0_threshold,
                method=method,
                min_volumes=min_volumes,
                min_directions=min_directions,
                min_snr=min_snr,
            )
            if method == "auto":
                logger.info(f"Selected '{chosen}' denoising ({reason})")
            else:
                logger.info(f"Using '{chosen}' denoising")

            if chosen == "patch2self":
                if bvals is None:
                    logger.error("'patch2self' requires a b-values file.")
                    sys.exit(1)
                extra_args = {"patch_radius": patch_radius} if ver == 1 else {}
                denoised_data = patch2self(
                    data,
                    bvals,
                    model=model,
                    b0_threshold=b0_threshold,
                    clip_negative_vals=clip_negative_vals,
                    version=ver,
                    **extra_args,
                )
            elif chosen == "mppca":
                denoised_data = mppca(
                    data, mask=mask, patch_radius=patch_radius, num_threads=num_threads
                )
            else:
                sigma_used = sigma
                if not sigma_used:
                    logger.info("Estimating sigma")
                    sigma_used = estimate_sigma(data)
                    logger.debug(f"Found sigma {sigma_used}")
                denoised_data = nlmeans(
                    data,
                    sigma=sigma_used,
                    mask=mask,
                    patch_radius=patch_radius,
                    block_radius=block_radius,
                    rician=rician,
                    num_threads=num_threads,
                )

            if mask is not None:
                denoised_data[~mask] = data[~mask]
            save_nifti(odenoised, denoised_data, affine, hdr=image.header)
            logger.info("Denoised volume saved as %s", odenoised)


class Patch2SelfFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "patch2self"

    def run(
        self,
        input_files,
        bval_files,
        model="ols",
        b0_threshold=50,
        alpha=1.0,
        verbose=False,
        patch_radius=0,
        skip_b0_denoising=False,
        clip_negative_vals=False,
        skip_shift_intensity=False,
        ver=3,
        out_dir="",
        out_denoised="dwi_patch2self.nii.gz",
    ):
        """Workflow for Patch2Self denoising method.

        See :footcite:p:`Fadnavis2020` for further details about the method.
        See :footcite:p:`Fadnavis2024` for further details about the new method.

        It applies patch2self denoising :footcite:p:`Fadnavis2020` on each file
        found by 'globing' ``input_file`` and ``bval_file``. It saves the
        results in a directory specified by ``out_dir``.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bval_files : string or Path
            bval file associated with the diffusion data.
        model : string, or initialized linear model object, optional
            This will determine the algorithm used to solve the set of linear
            equations underlying this model. If it is a string it needs to be
            one of the following: {'ols', 'ridge', 'lasso'}. Otherwise,
            it can be an object that inherits from
            `dipy.optimize.SKLearnLinearSolver` or an object with a similar
            interface from Scikit-Learn:
            `sklearn.linear_model.LinearRegression`,
            `sklearn.linear_model.Lasso` or `sklearn.linear_model.Ridge`
            and other objects that inherit from `sklearn.base.RegressorMixin`.
        b0_threshold : int, optional
            Threshold for considering volumes as b0.
        alpha : float, optional
            Regularization parameter only for ridge regression model.
        verbose : bool, optional
            Show progress of Patch2Self and time taken.
        patch_radius : variable int, optional
            The radius of the local patch to be taken around each voxel
        skip_b0_denoising : bool, optional
            Skips denoising b0 volumes if set to True.
        clip_negative_vals : bool, optional
            Sets negative values after denoising to 0 using `np.clip`.
        skip_shift_intensity : bool, optional
            Skips shifting the distribution of intensities per volume to give
            non-negative values if set to True.
        ver : int, optional
            Version of the Patch2Self algorithm to use between  1 or 3.
        out_dir : string or Path, optional
            Output directory.
        out_denoised : string, optional
            Name of the resulting denoised volume

        References
        ----------
        .. footbibliography::

        """
        b0_denoising = not skip_b0_denoising
        shift_intensity = not skip_shift_intensity
        io_it = self.get_io_iterator()
        if isinstance(patch_radius, list) and len(patch_radius) == 1:
            patch_radius = int(patch_radius[0])
        for fpath, bvalpath, odenoised in io_it:
            if self._skip:
                shutil.copy(fpath, odenoised)
                logger.warning("Denoising skipped for now.")
            else:
                logger.info(f"Denoising {fpath}")
                data, affine, image = load_nifti(fpath, return_img=True)
                bvals = np.loadtxt(bvalpath)
                extra_args = {"patch_radius": patch_radius} if ver == 1 else {}
                denoised_data = patch2self(
                    data,
                    bvals,
                    model=model,
                    b0_threshold=b0_threshold,
                    alpha=alpha,
                    verbose=verbose,
                    b0_denoising=b0_denoising,
                    clip_negative_vals=clip_negative_vals,
                    shift_intensity=shift_intensity,
                    version=ver,
                    **extra_args,
                )
                save_nifti(odenoised, denoised_data, affine, hdr=image.header)

                logger.info("Denoised volumes saved as %s", odenoised)


class NLMeansFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "nlmeans"

    def run(
        self,
        input_files,
        sigma=(0,),
        patch_radius=1,
        block_radius=5,
        rician=True,
        num_threads=None,
        method="blockwise",
        out_dir="",
        out_denoised="dwi_nlmeans.nii.gz",
    ):
        """Workflow wrapping the nlmeans denoising method.

        It applies nlmeans denoise :footcite:p:`Descoteaux2008a` on each file
        found by 'globing' ``input_files`` and saves the results in a directory
        specified by ``out_dir``.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        sigma : variable float, optional
            Sigma parameter to pass to the nlmeans algorithm.
            if this value is 0, we estimate a sigma.
        patch_radius : int, optional
            patch size is ``2 x patch_radius + 1``.
        block_radius : int, optional
            block size is ``2 x block_radius + 1``.
        rician : bool, optional
            If True the noise is estimated as Rician, otherwise Gaussian noise
            is assumed.
        num_threads : int, optional
            Number of OpenMP threads to use for parallel processing. If None,
            uses all available CPU threads. Set to 1 to disable parallel processing.
        method : str, optional
            Algorithm method to use: 'classic' or 'blockwise'.
        out_dir : string or Path, optional
            Output directory.
        out_denoised : string, optional
            Name of the resulting denoised volume.

        References
        ----------
        .. footbibliography::

        """
        if isinstance(sigma, (Sequence, np.ndarray)) and len(sigma) == 1:
            sigma = float(sigma[0])

        io_it = self.get_io_iterator()
        for fpath, odenoised in io_it:
            if self._skip:
                shutil.copy(fpath, odenoised)
                logger.warning("Denoising skipped for now.")
            else:
                logger.info(f"Denoising {fpath}")
                data, affine, image = load_nifti(fpath, return_img=True)

                sigma_used = sigma
                if isinstance(sigma, float) and sigma == 0:
                    logger.info("Estimating sigma")
                    sigma_used = estimate_sigma(data)
                    logger.debug(f"Found sigma {sigma_used}")

                denoised_data = nlmeans(
                    data,
                    sigma=sigma_used,
                    patch_radius=patch_radius,
                    block_radius=block_radius,
                    rician=rician,
                    num_threads=num_threads,
                    method=method,
                )
                save_nifti(odenoised, denoised_data, affine, hdr=image.header)

                logger.info("Denoised volume saved as %s", odenoised)


class LPCAFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "lpca"

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        sigma=0,
        b0_threshold=50,
        bvecs_tol=0.01,
        patch_radius=2,
        pca_method="eig",
        tau_factor=2.3,
        mask_files=None,
        num_threads=None,
        out_dir="",
        out_denoised="dwi_lpca.nii.gz",
    ):
        r"""Workflow wrapping LPCA denoising method.

        See :footcite:p:`Veraart2016a` for further details about the method.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        bvalues_files : string or Path
            Path to the bvalues files. This path may contain wildcards to use
            multiple bvalues files at once.
        bvectors_files : string
            Path to the bvectors files. This path may contain wildcards to use
            multiple bvectors files at once.
        sigma : float, optional
            Standard deviation of the noise estimated from the data.
            0 means sigma value estimation following the algorithm in
            :footcite:t:`Manjon2013`.
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Threshold used to check that norm(bvec) = 1 +/- bvecs_tol
            b-vectors are unit vectors.
        patch_radius : int, optional
            The radius of the local patch to be taken around each voxel (in
            voxels) For example, for a patch radius with value 2, and assuming
            the input image is a 3D image, the denoising will take place in
            blocks of 5x5x5 voxels.
        pca_method : string, optional
            Use either eigenvalue decomposition ('eig') or singular value
            decomposition ('svd') for principal component analysis. The default
            method is 'eig' which is faster. However, occasionally 'svd' might
            be more accurate.
        tau_factor : float, optional
            Thresholding of PCA eigenvalues is done by nulling out eigenvalues
            that are smaller than:

            .. math::

                    \tau = (\tau_{factor} \sigma)^2

            $\tau_{factor}$ can be change to adjust the relationship between the
            noise standard deviation and the threshold $\tau$. If
            $\tau_{factor}$ is set to None, it will be automatically calculated
            using the Marcenko-Pastur distribution :footcite:p`Veraart2016b`.
        mask_files : variable string or Path, optional
            Path to the brain masks, one per input volume. Voxels outside the
            mask keep their original values.
        num_threads : int, optional
            Number of OpenMP threads to use for parallel processing. If None,
            uses all available CPU threads. Set to 1 to disable parallel processing.
        out_dir : string or Path, optional
            Output directory.
        out_denoised : string, optional
            Name of the resulting denoised volume.

        References
        ----------
        .. footbibliography::

        """
        io_it = self.get_io_iterator()
        if isinstance(patch_radius, list) and len(patch_radius) == 1:
            patch_radius = int(patch_radius[0])
        mask_files = resolve_matching_files(
            mask_files, n_inputs=len(io_it.inputs[0]) if io_it else 0, label="mask"
        )
        for idx, (dwi, bval, bvec, odenoised) in enumerate(io_it):
            logger.info("Denoising %s", dwi)
            data, affine, image = load_nifti(dwi, return_img=True)
            mask = load_mask(mask_files, idx=idx, data=data)

            sigma_used = sigma
            if not sigma:
                logger.info("Estimating sigma")
                bvals, bvecs = read_bvals_bvecs(bval, bvec)
                gtab = gradient_table(
                    bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
                )
                sigma_used = pca_noise_estimate(data, gtab, correct_bias=True, smooth=3)
                logger.debug("Found sigma %s", sigma_used)

            denoised_data = localpca(
                data,
                sigma=sigma_used,
                mask=mask,
                patch_radius=patch_radius,
                pca_method=pca_method,
                tau_factor=tau_factor,
                num_threads=num_threads,
            )
            if mask is not None:
                denoised_data[~mask] = data[~mask]
            save_nifti(odenoised, denoised_data, affine, hdr=image.header)

            logger.info("Denoised volume saved as %s", odenoised)


class MPPCAFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "mppca"

    def run(
        self,
        input_files,
        patch_radius=2,
        pca_method="eig",
        return_sigma=False,
        mask_files=None,
        num_threads=None,
        out_dir="",
        out_denoised="dwi_mppca.nii.gz",
        out_sigma="dwi_sigma.nii.gz",
    ):
        r"""Workflow wrapping Marcenko-Pastur PCA denoising method.

        See :footcite:p:`Veraart2016a` for further details about the method.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        patch_radius : variable int, optional
            The radius of the local patch to be taken around each voxel (in
            voxels) For example, for a patch radius with value 2, and assuming
            the input image is a 3D image, the denoising will take place in
            blocks of 5x5x5 voxels.
        pca_method : string, optional
            Use either eigenvalue decomposition ('eig') or singular value
            decomposition ('svd') for principal component analysis. The default
            method is 'eig' which is faster. However, occasionally 'svd' might
            be more accurate.
        return_sigma : bool, optional
            If true, a noise standard deviation estimate based on the
            Marcenko-Pastur distribution is returned :footcite:p:`Veraart2016b`.
        mask_files : variable string or Path, optional
            Path to the brain masks, one per input volume. Voxels outside the
            mask keep their original values and get a zero sigma.
        num_threads : int, optional
            Number of OpenMP threads to use for parallel processing. If None,
            uses all available CPU threads. Set to 1 to disable parallel processing.
        out_dir : string or Path, optional
            Output directory.
        out_denoised : string, optional
            Name of the resulting denoised volume.
        out_sigma : string, optional
            Name of the resulting sigma volume.

        References
        ----------
        .. footbibliography::

        """
        io_it = self.get_io_iterator()
        if isinstance(patch_radius, list) and len(patch_radius) == 1:
            patch_radius = int(patch_radius[0])

        mask_files = resolve_matching_files(
            mask_files, n_inputs=len(io_it.inputs[0]) if io_it else 0, label="mask"
        )
        for idx, (dwi, odenoised, osigma) in enumerate(io_it):
            logger.info("Denoising %s", dwi)
            data, affine, image = load_nifti(dwi, return_img=True)
            mask = load_mask(mask_files, idx=idx, data=data)

            denoised_data, sigma = mppca(
                data,
                mask=mask,
                patch_radius=patch_radius,
                pca_method=pca_method,
                return_sigma=True,
                num_threads=num_threads,
            )
            if mask is not None:
                denoised_data[~mask] = data[~mask]

            save_nifti(odenoised, denoised_data, affine, hdr=image.header)
            logger.info("Denoised volume saved as %s", odenoised)
            if return_sigma:
                save_nifti(osigma, sigma, affine, hdr=image.header)
                logger.info("Sigma volume saved as %s", osigma)


class GibbsRingingFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "gibbs_ringing"

    def run(
        self,
        input_files,
        slice_axis=2,
        n_points=3,
        num_processes=1,
        device="auto",
        out_dir="",
        out_unring="dwi_unring.nii.gz",
    ):
        r"""Workflow for applying Gibbs Ringing method.

        See :footcite:p:`Kellner2016` and :footcite:p:`NetoHenriques2018` for
        further details about the method.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        slice_axis : int, optional
            Data axis corresponding to the number of acquired slices.
            Could be (0, 1, or 2): for example, a value of 2 would mean the
            third axis.
        n_points : int, optional
            Number of neighbour points to access local TV (see note).
        num_processes : int or None, optional
            Number of threads that process stacks of slices. Only applies to
            3D or 4D `data` arrays. If < 0 the maximal number of cores minus
            ``num_processes + 1`` is used (enter -1 to use as many cores as
            possible). 0 raises an error.
        device : string, optional
            'cpu', 'webgpu' (GPU, float32, real images up to 512 voxels per
            side) or 'auto' ('webgpu' when available and it applies, else 'cpu').
        out_dir : string or Path, optional
            Output directory.
        out_unring : string, optional
            Name of the resulting denoised volume.

        References
        ----------
        .. footbibliography::

        """
        io_it = self.get_io_iterator()
        for dwi, ounring in io_it:
            logger.info("Unringing %s", dwi)
            data, affine, image = load_nifti(dwi, return_img=True)

            unring_data = gibbs_removal(
                data,
                slice_axis=slice_axis,
                n_points=n_points,
                num_processes=num_processes,
                device=device,
            )

            save_nifti(ounring, unring_data, affine, hdr=image.header)
            logger.info("Unringed volume saved as %s", ounring)
