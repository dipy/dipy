from pathlib import Path
from warnings import warn

import nibabel as nib
import numpy as np

from dipy.align import affine_registration, motion_correction
from dipy.align.imaffine import AffineMap
from dipy.align.imwarp import DiffeomorphicMap, SymmetricDiffeomorphicRegistration
from dipy.align.metrics import CCMetric, EMMetric, MIMetric, SSDMetric
from dipy.align.reslice import isotropic_voxel_size, reslice
from dipy.align.streamlinear import slr_with_qbx
from dipy.align.streamwarp import bundlewarp
from dipy.align.sucor import (
    apply_field,
    estimate_uncertainty,
    field_compression,
    field_jacobian,
    rescale_field,
    sucor,
)
from dipy.align.sucor_eddy import eddy_correct_pair, mean_b0_pair
from dipy.core.gradients import (
    gradient_table,
    mask_non_weighted_bvals,
    reorient_bvecs,
)
from dipy.io.bids import phase_encoding_axis, read_sidecar
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti, save_nifti, save_qa_metric
from dipy.io.stateful_tractogram import StatefulTractogram
from dipy.io.streamline import load_tractogram, save_tractogram
from dipy.tracking.streamline import set_number_of_points, transform_streamlines
from dipy.utils.deprecator import deprecated_params, warning_for_keywords
from dipy.utils.logging import logger
from dipy.utils.optpkg import optional_package
from dipy.workflows.utils import handle_b0_idx, handle_vol_idx
from dipy.workflows.workflow import Workflow

pd, have_pd, _ = optional_package("pandas")


def check_dimensions(static, moving):
    """Check the dimensions of the input images.

    Parameters
    ----------
    static : 2D or 3D array
        the image to be used as reference during optimization.

    moving: 2D or 3D array
        the image to be used as "moving" during optimization. It is
        necessary to pre-align the moving image to ensure its domain
        lies inside the domain of the deformation fields. This is assumed
        to be accomplished by "pre-aligning" the moving image towards the
        static using an affine transformation given by the
        'starting_affine' matrix.

    """
    if len(static.shape) != len(moving.shape):
        raise ValueError(
            "Dimension mismatch: The input images must have same number of dimensions."
        )

    if len(static.shape) > 3 and len(moving.shape) > 3:
        raise ValueError(
            "Dimension mismatch: One of the input should be 2D or 3D dimensions."
        )


class ResliceFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "reslice"

    @warning_for_keywords()
    @deprecated_params(["vox_factor"], since="1.13", until="1.15")
    def run(
        self,
        input_files,
        *,
        new_vox_size=None,
        order=1,
        mode="constant",
        cval=0,
        num_processes=1,
        vox_factor=None,
        out_dir="",
        out_resliced="resliced.nii.gz",
    ):
        """Reslice data to a new voxel resolution with automatic or manual sizing.

        This workflow resamples volumetric data to a specified voxel size or
        automatically determines an isotropic resolution that preserves the
        original voxel volume, so the resliced image keeps roughly the same
        number of voxels and the same signal per voxel.

        Parameters
        ----------
        input_files : string or Path
            Path to the input volumes. This path may contain wildcards to
            process multiple inputs at once.
        new_vox_size : variable float, optional
            New voxel size as (x, y, z) in mm. If None, an isotropic voxel
            size is computed from the original voxel volume
            ``V = x * y * z``: the geometric mean ``V ** (1 / 3)`` is snapped
            to the grid value whose cubed volume is closest to ``V``. The grid
            is 0.25mm for voxels between 1 and 10mm and 0.025mm for voxels
            between 0.1 and 1mm (e.g. 1x1x3mm gives 1.5mm, 0.1x0.1x0.2mm
            gives 0.125mm, 2x2x2mm is kept as is).
        order : str, optional
            Interpolation order. Integer values 0–5 select spline order via
            scipy (0 nearest, 1 trilinear, …). String values ``'lanczos'`` or
            ``'lanczos2'`` select a 2-lobe Lanczos kernel; ``'lanczos3'``
            selects a 3-lobe Lanczos kernel. Use 0 to avoid smoothing.
        mode : string, optional
            Points outside the boundaries of the input are filled according
            to the given mode 'constant', 'nearest', 'reflect' or 'wrap'.
        cval : float, optional
            Fill value for points outside the input boundaries when
            mode='constant'.
        num_processes : int, optional
            Split the calculation to a pool of children processes. This only
            applies to 4D `data` arrays. Default is 1. If < 0 the maximal
            number of cores minus ``num_processes + 1`` is used (enter -1 to
            use as many cores as possible). 0 raises an error.
        vox_factor : float, optional
            .. deprecated:: 1.13.0
               This parameter is ignored and will be removed in 1.15.0. The
               automatic voxel size now preserves the original voxel volume.

            Former interpolation factor for automatic voxel size calculation.
        out_dir : string, optional
            Output directory for saving results.
        out_resliced : string, optional
            Filename for the resliced output volume.

        """

        if isinstance(order, str) and order.lstrip("-").isdigit():
            order = int(order)

        io_it = self.get_io_iterator()
        corrected_outputs = list(self.flat_outputs)

        for i, (inputfile, outpfile) in enumerate(io_it):
            img = nib.load(inputfile)
            zooms = img.header.get_zooms()[:3]
            logger.info(f"Processing {inputfile}")

            if new_vox_size is None:
                new_vox_size_to_use = [isotropic_voxel_size(zooms)] * 3
                logger.warning(
                    f"new_vox_size not provided. Automatically calculated as "
                    f"{new_vox_size_to_use} to preserve the original voxel "
                    f"volume of {float(np.prod(zooms)):.4f}mm^3 "
                    f"(voxel size {tuple(float(z) for z in zooms)})."
                )
            else:
                new_vox_size_to_use = new_vox_size

            new_vox_size_to_use = np.asarray(new_vox_size_to_use)
            zooms_spatial = np.asarray(zooms[:3])

            if np.allclose(zooms_spatial, new_vox_size_to_use, rtol=1e-3, atol=1e-3):
                logger.info(
                    f"Voxel size {tuple(zooms)} already matches target "
                    f"{tuple(new_vox_size_to_use)}. Skipping reslicing, "
                    f"returning original path."
                )
                corrected_outputs[i] = Path(inputfile)
                img.uncache()
                continue
            else:
                data = np.asanyarray(img.dataobj)
                affine = img.affine
                img.uncache()
                new_data, new_affine = reslice(
                    data,
                    affine,
                    zooms,
                    new_zooms=new_vox_size_to_use,
                    order=order,
                    mode=mode,
                    cval=cval,
                    num_processes=num_processes,
                )
                save_nifti(outpfile, new_data, new_affine)
                logger.info(f"Resliced file save in {outpfile}")

        if corrected_outputs != self.flat_outputs:
            self.update_flat_outputs(corrected_outputs, io_it)


class SlrWithQbxFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "slrwithqbx"

    def run(
        self,
        static_files,
        moving_files,
        x0="affine",
        rm_small_clusters=50,
        qbx_thr=(40, 30, 20, 15),
        num_threads=None,
        greater_than=50,
        less_than=250,
        nb_pts=20,
        progressive=True,
        bbox_valid_check=True,
        remove_invalid_streamlines=False,
        out_dir="",
        out_moved="moved.trx",
        out_affine="affine.txt",
        out_stat_centroids="static_centroids.trx",
        out_moving_centroids="moving_centroids.trx",
        out_moved_centroids="moved_centroids.trx",
    ):
        """Streamline-based linear registration.

        For efficiency we apply the registration on cluster centroids and
        remove small clusters.

        See :footcite:p:`Garyfallidis2014b`, :footcite:p:`Garyfallidis2015`,
        :footcite:p:`Garyfallidis2018` for further details.

        Parameters
        ----------
        static_files : string or Path
            List of reference/fixed bundle tractograms.
        moving_files : string or Path
            List of target bundle tractograms that will be moved/registered to
            match the static bundles.
        x0 : string, optional
            rigid, similarity or affine transformation model.
        rm_small_clusters : int, optional
            Remove clusters that have less than `rm_small_clusters`.
        qbx_thr : variable int, optional
            Thresholds for QuickBundlesX.
        num_threads : int, optional
            Number of threads to be used for OpenMP parallelization. If None
            (default) the value of OMP_NUM_THREADS environment variable is
            used if it is set, otherwise all available threads are used. If
            < 0 the maximal number of threads minus $|num_threads + 1|$ is used
            (enter -1 to use as many threads as possible). 0 raises an error.
            Only metrics using OpenMP will use this variable.
        greater_than : int, optional
            Keep streamlines that have length greater than
            this value.
        less_than : int, optional
            Keep streamlines have length less than this value.
        nb_pts : int, optional
            Number of points for discretizing each streamline.
        progressive : boolean, optional
            True to enable progressive registration.
        bbox_valid_check : boolean, optional
            Verification for negative voxel coordinates or values above the volume
            dimensions.
        remove_invalid_streamlines : bool, optional
            If True, streamlines outside the volume bounding box are removed
            before saving. When enabled, ``bbox_valid_check`` is automatically
            set to False.
        out_dir : string, optional
            Output directory.
        out_moved : string, optional
            Filename of moved tractogram.
        out_affine : string, optional
            Filename of affine for SLR transformation.
        out_stat_centroids : string, optional
            Filename of static centroids.
        out_moving_centroids : string, optional
            Filename of moving centroids.
        out_moved_centroids : string, optional
            Filename of moved centroids.

        Notes
        -----
        The order of operations is the following. First short or long
        streamlines are removed. Second the tractogram or a random selection
        of the tractogram is clustered with QuickBundlesX. Then SLR
        :footcite:p:`Garyfallidis2015` is applied.

        References
        ----------
        .. footbibliography::
        """

        io_it = self.get_io_iterator()

        logger.info("QuickBundlesX clustering is in use")
        logger.info(f"QBX thresholds {qbx_thr}")

        for (
            static_file,
            moving_file,
            out_moved_file,
            out_affine_file,
            static_centroids_file,
            moving_centroids_file,
            moved_centroids_file,
        ) in io_it:
            logger.info(f"Loading static file {static_file}")
            logger.info(f"Loading moving file {moving_file}")

            static_obj = load_tractogram(
                static_file, "same", bbox_valid_check=bbox_valid_check
            )
            moving_obj = load_tractogram(
                moving_file, "same", bbox_valid_check=bbox_valid_check
            )

            if not len(static_obj.streamlines):
                logger.error(f"Static file {static_file} is empty")
                continue
            if not len(moving_obj.streamlines):
                logger.error(f"Moving file {moving_file} is empty")
                continue

            try:
                moved, affine, centroids_static, centroids_moving = slr_with_qbx(
                    static_obj.streamlines,
                    moving_obj.streamlines,
                    x0=x0,
                    rm_small_clusters=rm_small_clusters,
                    greater_than=greater_than,
                    less_than=less_than,
                    qbx_thr=qbx_thr,
                    progressive=progressive,
                    nb_pts=nb_pts,
                    num_threads=num_threads,
                )
            except Exception as e:
                logger.error(f"SLR with QBX failed: {e}")
                logger.warning(
                    "Skipping this pair of tractograms, continuing with next pair."
                )
                continue

            logger.info(f"Saving output file {out_moved_file}")

            new_tractogram = StatefulTractogram(
                moved,
                moving_obj,
                moving_obj.space,
            )
            if remove_invalid_streamlines:
                new_tractogram.remove_invalid_streamlines()
            save_tractogram(
                new_tractogram,
                str(out_moved_file),
                bbox_valid_check=bbox_valid_check and not remove_invalid_streamlines,
            )

            logger.info(f"Saving output file {out_affine_file}")
            np.savetxt(out_affine_file, affine)

            logger.info(f"Saving output file {static_centroids_file}")
            new_tractogram = StatefulTractogram(
                centroids_static,
                moving_obj,
                moving_obj.space,
            )
            if remove_invalid_streamlines:
                new_tractogram.remove_invalid_streamlines()
            save_tractogram(
                new_tractogram,
                str(static_centroids_file),
                bbox_valid_check=bbox_valid_check and not remove_invalid_streamlines,
            )

            logger.info(f"Saving output file {moving_centroids_file}")
            new_tractogram = StatefulTractogram(
                centroids_moving,
                moving_obj,
                moving_obj.space,
            )
            if remove_invalid_streamlines:
                new_tractogram.remove_invalid_streamlines()
            save_tractogram(
                new_tractogram,
                str(moving_centroids_file),
                bbox_valid_check=bbox_valid_check and not remove_invalid_streamlines,
            )

            centroids_moved = transform_streamlines(centroids_moving, affine)

            logger.info(f"Saving output file {moved_centroids_file}")

            new_tractogram = StatefulTractogram(
                centroids_moved,
                moving_obj,
                moving_obj.space,
            )
            if remove_invalid_streamlines:
                new_tractogram.remove_invalid_streamlines()
            save_tractogram(
                new_tractogram,
                str(moved_centroids_file),
                bbox_valid_check=bbox_valid_check and not remove_invalid_streamlines,
            )


class ImageRegistrationFlow(Workflow):
    """
    The registration workflow allows the user to use only one type of
    registration (such as center of mass or rigid body registration only).

    Alternatively, a registration can be done in a progressive manner.
    For example, using affine registration with progressive set to 'True'
    will involve center of mass, translation, rigid body and full affine
    registration. Whereas, when progressive is False the registration will
    include only center of mass and affine registration. The progressive
    registration will be slower but will improve the quality.

    This can be controlled by using the progressive flag (True by default).
    """

    def run(
        self,
        static_image_files,
        moving_image_files,
        transform="affine",
        nbins=32,
        sampling_prop=None,
        metric="mi",
        radius=4,
        level_iters=(1000, 500, 100),
        sigmas=(3.0, 1.0, 0.0),
        factors=(4, 2, 1),
        progressive=True,
        save_metric=False,
        static_vol_idx=None,
        moving_vol_idx=None,
        out_dir="",
        out_moved="moved.nii.gz",
        out_affine="affine.txt",
        out_quality="quality_metric.txt",
    ):
        """
        Parameters
        ----------
        static_image_files : string or Path
            Path to the static image file.
        moving_image_files : string or Path
            Path to the moving image file.
        transform : string, optional
            ``'com'``: center of mass; ``'trans'``: translation; ``'rigid'``:
            rigid body; ``'rigid_isoscaling'``: rigid body + isotropic scaling,
            ``'rigid_scaling'``: rigid body + scaling; ``'affine'``: full affine
            including translation, rotation, shearing and scaling.
        nbins : int, optional
            Number of bins to discretize the joint and marginal PDF
            for the mutual information metric.
        sampling_prop : float, optional
            Proportion of voxels used to calculate the PDF for the mutual
            information metric. Must be in the interval (0, 1]. None uses all
            voxels.
        metric : string, optional
            Similarity metric. Supported values are ``'mi'`` for mutual
            information and ``'cc'`` for local cross-correlation.
        radius : int, optional
            Radius of the square (2D) or cubic (3D) neighborhood used by the
            local cross-correlation metric.
        level_iters : variable int, optional
            The number of iterations at each scale of the scale space.
            `level_iters[0]` corresponds to the coarsest scale,
            `level_iters[-1]` the finest, where n is the length of the
            sequence.
        sigmas : variable floats, optional
            Custom smoothing parameter to build the scale space (one parameter
            for each scale).
        factors : variable floats, optional
            Custom scale factors to build the scale space (one factor for each scale).
        progressive : boolean, optional
            Enable/Disable the progressive registration.
        save_metric : boolean, optional
            If true, quality assessment metric are saved in
            'quality_metric.txt'.
        static_vol_idx : str, optional
            1D array representing indices of ``axis=-1`` of a 4D
            `static` input volume. From the command line use something like
            `3 4 5 6`. From script use something like `[3, 4, 5, 6]`. This
            input is required for 4D volumes.
        moving_vol_idx : str, optional
            1D array representing indices of ``axis=-1`` of a 4D
            `moving` input volume. From the command line use something like
            `3 4 5 6`. From script use something like `[3, 4, 5, 6]`. This
            input is required for 4D volumes.
        out_dir : string or Path, optional
            Directory to save the transformed image and the affine matrix
        out_moved : string, optional
            Name for the saved transformed image.
        out_affine : string, optional
            Name for the saved affine matrix.
        out_quality : string, optional
            Name of the file containing the saved quality metric.
        """
        if tuple(level_iters) == (1000, 500, 100):
            logger.info(
                "Default level_iters have been updated to [1000, 500, 100] for "
                "performance improvement. Identical results are expected. In case "
                "of any discrepancy, you can revert to the previous default by "
                "setting level_iters=[10000, 1000, 100]."
            )

        io_it = self.get_io_iterator()
        transform = transform.lower()
        metric = metric.upper()
        supported_metrics = {"CC", "MI"}
        if metric not in supported_metrics:
            supported = ", ".join(sorted(supported_metrics))
            raise ValueError(
                f"Unsupported affine metric {metric!r}. Supported metrics are: "
                f"{supported}."
            )

        if metric == "MI":
            metric_kwargs = {
                "nbins": nbins,
                "sampling_proportion": sampling_prop,
            }
        else:
            metric_kwargs = {"radius": radius}

        if progressive:
            pipeline_opt = {
                "com": ["center_of_mass"],
                "trans": ["center_of_mass", "translation"],
                "rigid": ["center_of_mass", "translation", "rigid"],
                "rigid_isoscaling": [
                    "center_of_mass",
                    "translation",
                    "rigid_isoscaling",
                ],
                "rigid_scaling": ["center_of_mass", "translation", "rigid_scaling"],
                "affine": ["center_of_mass", "translation", "rigid", "affine"],
            }
        else:
            pipeline_opt = {
                "com": ["center_of_mass"],
                "trans": ["center_of_mass", "translation"],
                "rigid": ["center_of_mass", "rigid"],
                "rigid_isoscaling": ["center_of_mass", "rigid_isoscaling"],
                "rigid_scaling": ["center_of_mass", "rigid_scaling"],
                "affine": ["center_of_mass", "affine"],
            }

        static_vol_idx = handle_vol_idx(static_vol_idx)

        moving_vol_idx = handle_vol_idx(moving_vol_idx)

        pipeline = pipeline_opt.get(transform)

        if pipeline is None:
            raise ValueError(
                "Invalid transformation:"
                " Please see program's help"
                " for allowed values of"
                " transformation."
            )

        for static_img, mov_img, moved_file, affine_matrix_file, qual_val_file in io_it:
            # Load the data from the input files and store into objects.
            static, static_grid2world = load_nifti(static_img)
            moving, moving_grid2world = load_nifti(mov_img)

            if static_vol_idx is not None:
                static = static[..., static_vol_idx].mean(axis=-1)
            if moving_vol_idx is not None:
                moving = moving[..., moving_vol_idx].mean(axis=-1)

            check_dimensions(static, moving)

            starting_affine = None

            # If only center of mass is selected do not return metric
            if pipeline == ["center_of_mass"]:
                moved_image, affine_matrix = affine_registration(
                    moving,
                    static,
                    moving_affine=moving_grid2world,
                    static_affine=static_grid2world,
                    pipeline=pipeline,
                    starting_affine=starting_affine,
                    metric=metric,
                    level_iters=level_iters,
                    sigmas=sigmas,
                    factors=factors,
                    **metric_kwargs,
                )
            else:
                moved_image, affine_matrix, xopt, fopt = affine_registration(
                    moving,
                    static,
                    moving_affine=moving_grid2world,
                    static_affine=static_grid2world,
                    pipeline=pipeline,
                    starting_affine=starting_affine,
                    metric=metric,
                    level_iters=level_iters,
                    sigmas=sigmas,
                    factors=factors,
                    ret_metric=True,
                    **metric_kwargs,
                )

                """
                Saving the moved image file and the affine matrix.
                """
                logger.info(f"Optimal parameters: {xopt}")
                logger.info(f"Similarity metric: {fopt}")

                if save_metric:
                    save_qa_metric(qual_val_file, xopt, fopt)

            save_nifti(moved_file, moved_image, static_grid2world)
            np.savetxt(affine_matrix_file, affine_matrix)


class ApplyTransformFlow(Workflow):
    def run(
        self,
        static_image_files,
        moving_image_files,
        transform_map_file,
        transform_type="affine",
        interpolation="linear",
        out_dir="",
        out_file="transformed.nii.gz",
    ):
        """
        Parameters
        ----------
        static_image_files : string or Path
            Path of the static image file.
        moving_image_files : string or Path
            Path of the moving image(s). It can be a single image or a
            folder containing multiple images.
        transform_map_file : string or Path
            For the affine case, it should be a text(``*.txt``) file containing
            the affine matrix. For the diffeomorphic case,
            it should be a nifti file containing the mapping displacement
            field in each voxel with this shape (x, y, z, 3, 2).
        transform_type : string, optional
            Select the transformation type to apply between 'affine' or
            'diffeomorphic'.
        interpolation : string, optional
            the type of interpolation to be used, either 'linear'
            (for k-linear interpolation) or 'nearest' for nearest neighbor.
        out_dir : string or Path, optional
            Directory to save the transformed files.
        out_file : string, optional
            Name of the transformed file.
            It is recommended to use the flag --mix-names to
            prevent the output files from being overwritten.

        """
        if transform_type.lower() not in ["affine", "diffeomorphic"]:
            raise ValueError(
                "Invalid transformation type: Please"
                " provide a valid transform like 'affine'"
                " or 'diffeomorphic'"
            )

        if interpolation.lower() not in ["linear", "nearest"]:
            raise ValueError(
                "Invalid interpolation type: Please "
                "provide 'linear' or 'nearest' as "
                "valid option."
            )

        io = self.get_io_iterator()

        for static_image_file, moving_image_file, transform_file, out_file in io:
            # Loading the image data from the input files into object.
            static_image, static_grid2world = load_nifti(static_image_file)
            moving_image, moving_grid2world = load_nifti(moving_image_file)

            # Doing a sanity check for validating the dimensions of the input
            # images.
            if static_image.ndim > moving_image.ndim:
                static_image = static_image[..., 0]
            if static_image.ndim < moving_image.ndim:
                moving_image_full = moving_image
                moving_image = moving_image[..., 0]
            else:
                moving_image_full = None
            check_dimensions(static_image, moving_image)

            if transform_type.lower() == "affine":
                # Loading the affine matrix.
                affine_matrix = np.loadtxt(transform_file)

                # Setting up the affine transformation object.
                mapping = AffineMap(
                    affine=affine_matrix,
                    domain_grid_shape=static_image.shape,
                    domain_grid2world=static_grid2world,
                    codomain_grid_shape=moving_image.shape,
                    codomain_grid2world=moving_grid2world,
                )

            elif transform_type.lower() == "diffeomorphic":
                # Loading the diffeomorphic map.
                disp_data, disp_affine = load_nifti(transform_file)

                mapping = DiffeomorphicMap(
                    3,
                    disp_data.shape[:3],
                    disp_grid2world=np.linalg.inv(disp_affine),
                    domain_shape=static_image.shape,
                    domain_grid2world=static_grid2world,
                    codomain_shape=moving_image.shape,
                    codomain_grid2world=moving_grid2world,
                )

                mapping.forward = disp_data[..., 0]
                mapping.backward = disp_data[..., 1]
                mapping.is_inverse = True

            # Transforming the image
            if moving_image_full is None:
                transformed = mapping.transform(
                    moving_image, interpolation=interpolation
                )
            else:
                transformed = np.concatenate(
                    [
                        mapping.transform(moving_image, interpolation=interpolation)[
                            ..., None
                        ]
                        for moving_image in moving_image_full
                    ],
                    axis=-1,
                )

            save_nifti(out_file, transformed, affine=static_grid2world)


class SynRegistrationFlow(Workflow):
    def run(
        self,
        static_image_files,
        moving_image_files,
        prealign_file="",
        inv_static=False,
        level_iters=(10, 10, 5),
        metric="cc",
        mopt_sigma_diff=2.0,
        mopt_radius=4,
        mopt_smooth=0.0,
        mopt_inner_iter=0,
        mopt_q_levels=256,
        mopt_double_gradient=True,
        mopt_step_type="",
        mopt_nbins=32,
        step_length=0.25,
        ss_sigma_factor=0.2,
        opt_tol=1e-5,
        inv_iter=20,
        inv_tol=1e-3,
        out_dir="",
        out_warped="warped_moved.nii.gz",
        out_inv_static="inc_static.nii.gz",
        out_field="displacement_field.nii.gz",
    ):
        """
        Parameters
        ----------
        static_image_files : string or Path
            Path of the static image file.
        moving_image_files : string or Path
            Path to the moving image file.
        prealign_file : string or Path, optional
            The text file containing pre alignment information via an affine matrix.
        inv_static : boolean, optional
            Apply the inverse mapping to the static image.
        level_iters : variable int, optional
            The number of iterations at each level of the gaussian pyramid.
        metric : string, optional
            The metric to be used.
            metric available: cc (Cross Correlation), ssd (Sum Squared
            Difference), em (Expectation-Maximization), mi (Mutual Information).
        mopt_sigma_diff : float, optional
            Metric option applied on Cross correlation (CC).
            The standard deviation of the Gaussian smoothing kernel to be
            applied to the update field at each iteration.
        mopt_radius : int, optional
            Metric option applied on Cross correlation (CC).
            the radius of the squared (cubic) neighborhood at each voxel to
            be considered to compute the cross correlation.
        mopt_smooth : float, optional
            Smoothness parameter for Sum Squared Difference (SSD),
            Expectation Maximization (EM), and Mutual Information (MI).
            Controls deformation-field smoothness for SSD and EM, and the
            Gaussian standard deviation for update-field smoothing for MI.
            Larger values produce smoother fields.
        mopt_inner_iter : int, optional
            Metric option applied on Sum Squared Difference (SSD) and
            Expectation Maximization (EM). This is number of iterations to be
            performed at each level of the multi-resolution Gauss-Seidel
            optimization algorithm (this is not the number of steps per
            Gaussian Pyramid level, that parameter must be set for the
            optimizer, not the metric). Default 5 for EM, 10 for SSD.
        mopt_q_levels : int, optional
            Metric option applied on Expectation Maximization (EM).
            Number of quantization levels (Default: 256 for EM)
        mopt_double_gradient : bool, optional
            Metric option applied on Expectation Maximization (EM).
            if True, the gradient of the expected static image under the moving
            modality will be added to the gradient of the moving image,
            similarly, the gradient of the expected moving image under the
            static modality will be added to the gradient of the static image.
        mopt_step_type : string, optional
            Metric option applied on Sum Squared Difference (SSD) and
            Expectation Maximization (EM). The optimization schedule to be
            used in the multi-resolution Gauss-Seidel optimization algorithm
            (not used if Demons Step is selected). Possible value:
            ('gauss_newton', 'demons'). default: 'gauss_newton' for EM,
            'demons' for SSD.
        mopt_nbins : int, optional
            Number of histogram bins for Mutual Information (MI).
        step_length : float, optional
            the length of the maximum displacement vector of the update
            displacement field at each iteration.
        ss_sigma_factor : float, optional
            parameter of the scale-space smoothing kernel. For example, the
            std. dev. of the kernel will be factor*(2^i) in the isotropic case
            where i = 0, 1, ..., n_scales is the scale.
        opt_tol : float, optional
            the optimization will stop when the estimated derivative of the
            energy profile w.r.t. time falls below this threshold.
        inv_iter : int, optional
            the number of iterations to be performed by the displacement field
            inversion algorithm.
        inv_tol : float, optional
            the displacement field inversion algorithm will stop iterating
            when the inversion error falls below this threshold.
        out_dir : string or Path, optional
            Directory to save the transformed files.
        out_warped : string, optional
            Name of the warped file.
        out_inv_static : string, optional
            Name of the file to save the static image after applying the
            inverse mapping.
        out_field : string, optional
            Name of the file to save the diffeomorphic map.

        """
        io_it = self.get_io_iterator()
        metric = metric.lower()
        if metric not in ["ssd", "cc", "em", "mi"]:
            raise ValueError(
                "Invalid similarity metric: Please"
                " provide a valid metric like 'ssd', 'cc', 'em', 'mi'"
            )

        logger.info("Starting Diffeomorphic Registration")
        logger.info(f"Using {metric.upper()} Metric")

        # Init parameter if they are not setup
        init_param = {
            "ssd": {
                "mopt_smooth": 4.0,
                "mopt_inner_iter": 10,
                "mopt_step_type": "demons",
            },
            "em": {
                "mopt_smooth": 1.0,
                "mopt_inner_iter": 5,
                "mopt_step_type": "gauss_newton",
            },
            "mi": {"mopt_smooth": 0.0},
        }

        mopt_smooth = (
            mopt_smooth
            if mopt_smooth or metric == "cc"
            else init_param[metric]["mopt_smooth"]
        )
        mopt_inner_iter = (
            mopt_inner_iter
            if mopt_inner_iter or metric in ["cc", "mi"]
            else init_param[metric]["mopt_inner_iter"]
        )

        # If using the 'cc' or 'mi' metric, force the `mopt_step_type`
        # parameter to an empty value since neither metric uses it; for the
        # rest of the metrics, `step_type` will be initialized to its
        # corresponding default value in `init_param`.
        if metric in ["cc", "mi"]:
            mopt_step_type = ""

        for (
            static_file,
            moving_file,
            owarped_file,
            oinv_static_file,
            omap_file,
        ) in io_it:
            logger.info(f"Loading static file {static_file}")
            logger.info(f"Loading moving file {moving_file}")

            # Loading the image data from the input files into object.
            static_image, static_grid2world = load_nifti(static_file)
            moving_image, moving_grid2world = load_nifti(moving_file)

            # Sanity check for the input image dimensions.
            check_dimensions(static_image, moving_image)

            # Loading the affine matrix.
            prealign = np.loadtxt(prealign_file) if prealign_file else None

            # Note that `step_type` is initialized to the default value in
            # `init_param` for the metric that was not specified as a
            # parameter or if the `mopt_step_type` is empty.
            l_metric = {
                "ssd": SSDMetric(
                    static_image.ndim,
                    smooth=mopt_smooth,
                    inner_iter=mopt_inner_iter,
                    step_type=mopt_step_type
                    if (mopt_step_type and mopt_step_type.strip()) and metric == "ssd"
                    else init_param["ssd"]["mopt_step_type"],
                ),
                "cc": CCMetric(
                    static_image.ndim, sigma_diff=mopt_sigma_diff, radius=mopt_radius
                ),
                "em": EMMetric(
                    static_image.ndim,
                    smooth=mopt_smooth,
                    inner_iter=mopt_inner_iter,
                    step_type=mopt_step_type
                    if (mopt_step_type and mopt_step_type.strip()) and metric == "em"
                    else init_param["em"]["mopt_step_type"],
                    q_levels=mopt_q_levels,
                    double_gradient=mopt_double_gradient,
                ),
                "mi": MIMetric(static_image.ndim, nbins=mopt_nbins, smooth=mopt_smooth),
            }

            current_metric = l_metric.get(metric.lower())

            sdr = SymmetricDiffeomorphicRegistration(
                metric=current_metric,
                level_iters=level_iters,
                step_length=step_length,
                ss_sigma_factor=ss_sigma_factor,
                opt_tol=opt_tol,
                inv_iter=inv_iter,
                inv_tol=inv_tol,
            )

            mapping = sdr.optimize(
                static_image,
                moving_image,
                static_grid2world=static_grid2world,
                moving_grid2world=moving_grid2world,
                prealign=prealign,
            )

            mapping_data = np.array([mapping.forward.T, mapping.backward.T]).T
            warped_moving = mapping.transform(moving_image)
            mapping.is_inverse = True
            inv_static = mapping.transform(static_image)

            # Saving
            logger.info(f"Saving warped {owarped_file}")
            save_nifti(owarped_file, warped_moving, static_grid2world)
            logger.info(
                f"Saving inverse static (backward warp applied to static) {oinv_static_file}"
            )
            save_nifti(oinv_static_file, inv_static, static_grid2world)
            logger.info(f"Saving diffeomorphic map {omap_file}")
            save_nifti(omap_file, mapping_data, mapping.codomain_world2grid)


class MotionCorrectionFlow(Workflow):
    """
    The Motion Correction workflow allows the user to align between-volumes
    DWI dataset.
    """

    def run(
        self,
        input_files,
        bvalues_files,
        bvectors_files,
        b0_threshold=50,
        bvecs_tol=0.01,
        level_iters=(1000, 500, 100),
        metric="mi",
        nbins=32,
        sampling_prop=None,
        radius=4,
        out_dir="",
        out_moved="moved.nii.gz",
        out_affine="affine.txt",
        out_bvecs="moved.bvec",
    ):
        """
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
        b0_threshold : float, optional
            Threshold used to find b0 volumes.
        bvecs_tol : float, optional
            Threshold used to check that norm(bvec) = 1 +/- bvecs_tol
            b-vectors are unit vectors
        level_iters : variable int, optional
            The number of iterations at each level of the Gaussian pyramid.
        metric : string, optional
            Similarity metric. Supported values are ``'mi'`` for mutual
            information and ``'cc'`` for local cross-correlation.
        nbins : int, optional
            Number of bins to discretize the joint and marginal PDF
            for the mutual information metric.
        sampling_prop : float, optional
            Proportion of voxels used to calculate the PDF for the mutual
            information metric. Must be in the interval (0, 1]. None uses all
            voxels.
        radius : int, optional
            Neighborhood radius for local cross-correlation.
        out_dir : string or Path, optional
            Directory to save the transformed image and the affine matrix.
        out_moved : string, optional
            Name for the saved transformed image.
        out_affine : string, optional
            Name for the saved affine matrix.
        out_bvecs : string, optional
            Name for the saved reoriented b-vectors.
        """
        if tuple(level_iters) == (1000, 500, 100):
            logger.info(
                "Default level_iters have been updated to [1000, 500, 100] for "
                "performance improvement. Identical results are expected. In case "
                "of any discrepancy, you can revert to the previous default by "
                "setting level_iters=[10000, 1000, 100]."
            )

        metric = metric.upper()
        if metric not in {"MI", "CC"}:
            raise ValueError(f"Unsupported affine metric {metric!r}. Use MI or CC.")
        metric_kwargs = (
            {"nbins": nbins, "sampling_proportion": sampling_prop}
            if metric == "MI"
            else {"radius": radius}
        )
        io_it = self.get_io_iterator()

        for dwi, bval, bvec, omoved, oafffine, obvecs in io_it:
            # Load the data from the input files and store into objects.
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
                        f"lowest b0 value ({bvals.min()}).",
                        stacklevel=2,
                    )
            gtab = gradient_table(
                bvals, bvecs=bvecs, b0_threshold=b0_threshold, atol=bvecs_tol
            )

            reg_img, reg_affines = motion_correction(
                data=data,
                gtab=gtab,
                affine=affine,
                level_iters=level_iters,
                metric=metric,
                **metric_kwargs,
            )

            reoriented_gtab = reorient_bvecs(
                gtab, reg_affines[..., ~gtab.b0s_mask], atol=bvecs_tol
            )

            # Saving the corrected image file
            save_nifti(omoved, reg_img.get_fdata(), affine)
            # Write the affine matrix array to disk
            with open(oafffine, "w") as outfile:
                outfile.write(f"# Array shape: {reg_affines.shape}\n")
                for affine_slice in reg_affines:
                    np.savetxt(outfile, affine_slice, fmt="%-7.2f")
                    outfile.write("# New slice\n")
            np.savetxt(obvecs, reoriented_gtab.bvecs.T, fmt="%.8f")
            logger.info(f"Reoriented b-vectors saved as {obvecs}")


class BundleWarpFlow(Workflow):
    @classmethod
    def get_short_name(cls):
        return "bundlewarp"

    def run(
        self,
        static_file,
        moving_file,
        dist=None,
        alpha=0.3,
        beta=20,
        max_iter=15,
        affine=True,
        bbox_valid_check=True,
        out_dir="",
        out_linear_moved="linearly_moved.trx",
        out_nonlinear_moved="nonlinearly_moved.trx",
        out_warp_transform="warp_transform.npy",
        out_warp_kernel="warp_kernel.npy",
        out_dist="distance_matrix.npy",
        out_matched_pairs="matched_pairs.npy",
    ):
        """BundleWarp: streamline-based nonlinear registration.

        BundleWarp :footcite:p:`Chandio2023` is a nonrigid registration method
        for deformable registration of white matter tracts.

        Parameters
        ----------
        static_file : string or Path
            Path to the static (reference) .trx file.
        moving_file : string or Path
            Path to the moving (target to be registered) .trx file.
        dist : string, optional
            Path to the precalculated distance matrix file.
        alpha : float, optional
            Represents the trade-off between regularizing the deformation and
            having points match very closely. Lower value of alpha means high
            deformations. It is represented with λ in BundleWarp paper. NOTE:
            setting alpha<=0.01 will result in highly deformable registration
            that could extremely modify the original anatomy of the moving
            bundle.
        beta : int, optional
            Represents the strength of the interaction between points
            Gaussian kernel size.
        max_iter : int, optional
            Maximum number of iterations for deformation process in ml-CPD
            method.
        affine : boolean, optional
            If False, use rigid registration as starting point.
        bbox_valid_check : boolean, optional
            Verification for negative voxel coordinates or values above the volume
            dimensions.
        out_dir : string or Path, optional
            Output directory.
        out_linear_moved : string, optional
            Filename of linearly moved bundle.
        out_nonlinear_moved : string, optional
            Filename of nonlinearly moved (warped) bundle.
        out_warp_transform : string, optional
            Filename of warp transformations generated by BundleWarp.
        out_warp_kernel : string, optional
            Filename of regularization gaussian kernel generated by BundleWarp.
        out_dist : string, optional
            Filename of MDF distance matrix.
        out_matched_pairs : string, optional
            Filename of matched pairs; streamline correspondences between two
            bundles.

        References
        ----------
        .. footbibliography::
        """

        logger.info(f"Loading static file {static_file}")
        logger.info(f"Loading moving file {moving_file}")

        static_obj = load_tractogram(
            static_file, "same", bbox_valid_check=bbox_valid_check
        )
        moving_obj = load_tractogram(
            moving_file, "same", bbox_valid_check=bbox_valid_check
        )

        static = static_obj.streamlines
        moving = moving_obj.streamlines

        static = set_number_of_points(static, nb_points=20)
        moving = set_number_of_points(moving, nb_points=20)

        deformed_bundle, affine_bundle, _, mp, warp = bundlewarp(
            static,
            moving,
            dist=dist,
            alpha=alpha,
            beta=beta,
            max_iter=max_iter,
            affine=affine,
        )

        logger.info(f"Saving output file {out_linear_moved}")
        new_tractogram = StatefulTractogram(
            affine_bundle,
            moving_obj,
            moving_obj.space,
        )
        save_tractogram(
            new_tractogram,
            str(Path(out_dir) / out_linear_moved),
            bbox_valid_check=bbox_valid_check,
        )

        logger.info(f"Saving output file {out_nonlinear_moved}")
        new_tractogram = StatefulTractogram(
            deformed_bundle, moving_obj, moving_obj.space
        )
        save_tractogram(
            new_tractogram,
            str(Path(out_dir) / out_nonlinear_moved),
            bbox_valid_check=bbox_valid_check,
        )

        logger.info(f"Saving output file {out_warp_transform}")
        np.save(Path(out_dir) / out_warp_transform, np.array(warp["transforms"]))

        logger.info(f"Saving output file {out_warp_kernel}")
        np.save(Path(out_dir) / out_warp_kernel, np.array(warp["gaussian_kernel"]))

        logger.info(f"Saving output file {out_dist}")
        np.save(Path(out_dir) / out_dist, dist)

        logger.info(f"Saving output file {out_matched_pairs}")
        np.save(Path(out_dir) / out_matched_pairs, mp)


def _sidecar_metadata(*, nifti_path):
    """Metadata of the JSON sidecars of ``nifti_path`` in its folder."""
    # absolute, not resolve: annexed images are symlinks away from their JSON
    path = Path(nifti_path).absolute()
    return read_sidecar(root=path.parent, path=path)[1]


def _readout_time(*, nifti_path):
    """Read TotalReadoutTime (s) from the BIDS JSON sidecar of a NIfTI file.

    Parameters
    ----------
    nifti_path : str or Path
        Path to the NIfTI image.

    Returns
    -------
    float or None
        Total readout time in seconds, or None if no sidecar or numeric value
        is present.
    """
    metadata = _sidecar_metadata(nifti_path=nifti_path)
    try:
        return float(metadata["TotalReadoutTime"])
    except (KeyError, TypeError, ValueError):
        return None


def _sidecar_pe_axis(*, nifti_path):
    """Read the phase-encoding axis from the BIDS JSON sidecar of a NIfTI file.

    Parameters
    ----------
    nifti_path : str or Path
        Path to the NIfTI image.

    Returns
    -------
    int or None
        Voxel axis index (0, 1, or 2), or None if no sidecar gives one.
    """
    metadata = _sidecar_metadata(nifti_path=nifti_path)
    # dcm2niix writes PhaseEncodingAxis when it cannot tell the polarity
    for key in ("PhaseEncodingDirection", "PhaseEncodingAxis"):
        if metadata.get(key):
            return phase_encoding_axis(direction=metadata[key])
    return None


def _header_pe_axis(*, nifti_path):
    """Read the phase-encoding axis from the NIfTI header ``dim_info`` field.

    Parameters
    ----------
    nifti_path : str or Path
        Path to the NIfTI image.

    Returns
    -------
    int or None
        Phase-encoding dimension index (0, 1, or 2), or None if unset.
    """
    get_dim_info = getattr(nib.load(nifti_path).header, "get_dim_info", None)
    return None if get_dim_info is None else get_dim_info()[1]


def _phase_encoding_axis(*, pe_axis, pe_direction, nifti_paths):
    """Phase-encoding axis of the images ``nifti_paths``, and where it is from.

    In order: ``pe_direction``, ``pe_axis``, the JSON sidecars of the images,
    their NIfTI headers. Sidecars that give both images the same
    ``PhaseEncodingDirection`` are refused.

    Parameters
    ----------
    pe_axis : int or None
        Axis given by the user.
    pe_direction : str or None
        BIDS ``PhaseEncodingDirection`` given by the user.
    nifti_paths : sequence of str or Path
        The images of one opposite-PE pair.

    Returns
    -------
    axis : int
        0, 1 or 2.
    source : str
        What gave the axis, for the log.

    Raises
    ------
    ValueError
        If the axis is not given and cannot be read, if the images
        disagree about it, or if their sidecars give the same polarity.
    """
    names = " and ".join(str(p) for p in nifti_paths)
    plus_dir, minus_dir = (
        _sidecar_metadata(nifti_path=p).get("PhaseEncodingDirection")
        for p in nifti_paths
    )
    if plus_dir and plus_dir == minus_dir:
        raise ValueError(
            f"The sidecars of {names} give the same phase-encoding direction "
            f"{plus_dir!r}; SuCor needs opposite polarities."
        )
    if pe_direction:
        return phase_encoding_axis(direction=pe_direction), "pe_direction"
    if pe_axis is not None:
        if pe_axis not in (0, 1, 2):
            raise ValueError(f"pe_axis must be 0, 1 or 2, not {pe_axis!r}")
        return int(pe_axis), "pe_axis"
    for source, read in (
        ("JSON sidecar", _sidecar_pe_axis),
        ("NIfTI header", _header_pe_axis),
    ):
        found = [(p, read(nifti_path=p)) for p in nifti_paths]
        found = [(p, axis) for p, axis in found if axis is not None]
        if len({axis for _, axis in found}) > 1:
            raise ValueError(
                f"The {source}s of {names} give different phase-encoding axes "
                f"({', '.join(str(axis) for _, axis in found)}); an opposite-PE "
                "pair shares its axis. Give pe_axis or pe_direction."
            )
        if found:
            return int(found[0][1]), f"the {source} of {found[0][0]}"
    raise ValueError(
        f"The phase-encoding axis is in neither the JSON sidecars nor the NIfTI "
        f"headers of {names}. Give pe_axis or pe_direction."
    )


def _bold_polarity(*, bold_file, pair, pe_axis):
    """'minus' if the sidecars put ``bold_file`` at the polarity of the second
    image of ``pair``, or opposite the first; else 'plus'. Only directions
    along ``pe_axis`` count."""
    bold_dir, plus_dir, minus_dir = (
        d
        if (d := _sidecar_metadata(nifti_path=p).get("PhaseEncodingDirection"))
        and phase_encoding_axis(direction=d) == pe_axis
        else None
        for p in (bold_file, *pair)
    )
    if bold_dir and (bold_dir == minus_dir or (plus_dir and bold_dir != plus_dir)):
        return "minus"
    return "plus"


def _check_same_grid(img, other, *, tol_mm=0.1):
    """Raise unless two images sample the same voxel grid.

    SuCor pairs voxels by index, so the grid corners must agree within
    ``tol_mm``, which absorbs header rounding but not a real shift. Affines
    are taken in mm, so other declared spatial units are refused.

    Parameters
    ----------
    img : nibabel.spatialimages.SpatialImage
        Reference NIfTI image.
    other : nibabel.spatialimages.SpatialImage
        Image to validate against ``img``.
    tol_mm : float, optional
        Maximum allowed corner distance in millimetres.

    Raises
    ------
    ValueError
        If spatial units are not millimetres, spatial shapes differ, or voxel
        grid corners differ by more than ``tol_mm``.
    """
    for im in (img, other):
        unit = im.header.get_xyzt_units()[0]
        if unit not in ("mm", "unknown"):
            raise ValueError(f"{im.get_filename()} declares {unit}; give mm.")
    shape = img.shape[:3]
    if other.shape[:3] != shape:
        raise ValueError(
            f"{other.get_filename()} has grid {other.shape[:3]}, "
            f"{img.get_filename()} has {shape}."
        )
    corners = np.array(np.meshgrid(*[(0, n - 1) for n in shape])).reshape(3, -1).T
    # apply_affine is linear in the matrix
    diff = img.affine - other.affine
    gap = np.linalg.norm(nib.affines.apply_affine(diff, corners), axis=1).max()
    if gap > tol_mm:
        raise ValueError(
            f"{other.get_filename()} and {img.get_filename()} differ in position "
            f"by up to {gap:.2f} mm; resample them to one grid first."
        )


def _readout_scale(*, t_estimate, t_apply):
    """Return the readout-time scale factor between two EPI acquisitions.

    The displacement in voxels scales linearly with the readout time, so a
    field estimated on one acquisition and applied to another is multiplied
    by ``t_apply / t_estimate``. Both None gives 1.0 (no rescaling).

    Parameters
    ----------
    t_estimate : float or None
        Total readout time (s) of the pair used to estimate the field.
    t_apply : float or None
        Total readout time (s) of the data the field is applied to.

    Returns
    -------
    float
        Multiplicative scale factor ``t_apply / t_estimate``, or ``1.0`` when
        both inputs are None.

    Raises
    ------
    ValueError
        If only one readout time is known or either value is non-positive.
    """
    if t_estimate is None and t_apply is None:
        return 1.0
    if t_estimate is None or t_apply is None:
        have, miss = (
            ("apply", "estimate") if t_estimate is None else ("estimate", "apply")
        )
        raise ValueError(
            f"The readout time is known for the {have} side but not the {miss} "
            f"side, so no rescale ratio can be formed. Give {miss}_readout (or "
            "a TotalReadoutTime sidecar for that input), or neither."
        )
    if t_estimate <= 0 or t_apply <= 0:
        raise ValueError(
            f"Readout times must be > 0 (estimate={t_estimate}, apply={t_apply})."
        )
    return t_apply / t_estimate


class SuCorFlow(Workflow):
    """Workflow for SuCor susceptibility and eddy-current distortion correction.

    Wraps :func:`dipy.align.sucor.sucor` and
    :func:`dipy.align.sucor_eddy.eddy_correct_pair` for CLI execution via
    ``dipy_correct_sucor``.

    See Also
    --------
    dipy.align.sucor.sucor : Core susceptibility distortion correction.
    dipy.align.sucor_eddy.eddy_correct_pair : Paired eddy and motion correction.
    """

    @classmethod
    def get_short_name(cls):
        """Return the short workflow identifier.

        Used by DIPY's workflow runner to construct default output names.

        Returns
        -------
        str
            Short name ``'sucor'``.

        See Also
        --------
        SuCorFlow.run : Execute the SuCor workflow.
        """
        return "sucor"

    def run(
        self,
        input_files_plus,
        input_files_minus,
        *,
        bold_file=None,
        bold_pe_direction=None,
        bold_jacobian=False,
        pe_axis=None,
        pe_direction=None,
        b0_ref=0,
        estimate_readout=None,
        apply_readout=None,
        tau=1.5,
        interpolation="linear",
        skip_refine=False,
        skip_align_arms=False,
        skip_harmonize_gain=False,
        eddy=False,
        eddy_iters=2,
        bvalues_files_plus=None,
        bvectors_files_plus=None,
        bvalues_files_minus=None,
        bvectors_files_minus=None,
        device="cpu",
        num_threads=None,
        observability=False,
        uncertainty_samples=0,
        pileup_threshold=0.85,
        uncertainty_seed=0,
        out_dir="",
        out_plus="sucor_plus.nii.gz",
        out_minus="sucor_minus.nii.gz",
        out_bold="sucor_bold.nii.gz",
        out_field="sucor_field.nii.gz",
        out_jacobian="sucor_jacobian.nii.gz",
        out_eddy_plus="sucor_eddy_plus.nii.gz",
        out_eddy_minus="sucor_eddy_minus.nii.gz",
        out_bvecs_plus="sucor_eddy_plus.bvec",
        out_bvecs_minus="sucor_eddy_minus.bvec",
        out_compression="sucor_compression.nii.gz",
        out_pileup_mask="sucor_pileup_mask.nii.gz",
        out_misfit="sucor_misfit.nii.gz",
        out_field_sd="sucor_field_sd.nii.gz",
    ):
        """Susceptibility distortion correction of opposite phase-encoding EPI.

        SuCor estimates a displacement field along the phase-encoding (PE)
        axis from a pair of EPI volumes acquired with opposite PE polarity and
        corrects the data with a mass-conserving pullback of that field (see
        :func:`dipy.align.sucor.sucor`).

        In diffusion MRI, give the two DWI series: the field is estimated from
        volume ``b0_ref`` of the pair, and both series are corrected. In
        functional MRI, give the spin-echo fieldmap pair and ``bold_file``:
        the field is estimated from the fieldmap pair and applied to the BOLD
        series.

        Parameters
        ----------
        input_files_plus : str or Path
            Path to the PE+ (blip-up) series or fieldmap. This path may
            contain wildcards to process multiple inputs at once.
        input_files_minus : str or Path
            Path to the PE- (blip-down) series or fieldmap, one per PE+ input,
            on the PE+ grid within 0.1 mm, with affines in mm.
        bold_file : str or Path, optional
            Path to the fMRI BOLD series to correct, on the fieldmap grid.
            If given, only the BOLD series is corrected. It is a single file,
            used with every input pair.
        bold_pe_direction : str, optional
            Phase-encoding polarity of the fMRI BOLD series, 'plus' (as
            ``input_files_plus``) or 'minus'. The series is taken to lie in
            the head pose of the input of that polarity. By default, 'minus'
            if its sidecar ``PhaseEncodingDirection`` is that of
            ``input_files_minus`` or opposite that of ``input_files_plus``,
            else 'plus'.
        bold_jacobian : bool, optional
            If True, keep the Jacobian factor when the BOLD series is
            resampled, which conserves the signal sum along PE (appropriate
            for spin-echo BOLD). By default the factor is omitted because
            gradient-echo signal is not conserved under distortion.
        pe_axis : int, optional
            Phase-encoding axis of the voxel array (0, 1 or 2). If neither
            ``pe_axis`` nor ``pe_direction`` is given, the axis is read from
            the BIDS JSON sidecars of the pair (``PhaseEncodingDirection``,
            ``PhaseEncodingAxis``) and, without them, from the NIfTI headers
            (the phase dimension of ``dim_info``). It is an error if none of
            these gives it.
        pe_direction : str, optional
            Phase-encoding direction as BIDS writes it in
            ``PhaseEncodingDirection``: 'i', 'j' or 'k', with or without a
            trailing '-'. If given, it sets the phase-encoding axis in place
            of ``pe_axis``.
        b0_ref : int, optional
            Volume of 4-D inputs used to estimate the field. With
            ``bvalues_files_plus`` or ``bvalues_files_minus``, the first b0
            of that series is used if this volume is not a b0.
        estimate_readout : float, optional
            Total readout time (s) of the pair the field is estimated from.
            By default read from the BIDS JSON sidecar of the first input
            that has one.
        apply_readout : float, optional
            Total readout time (s) of the data the field is applied to: the
            BOLD series in fMRI, the two input series otherwise. By default
            read from the BIDS JSON sidecar of the BOLD series; without a
            BOLD series it is ``estimate_readout``, because the field then
            corrects the pair it is estimated from. The field is multiplied
            by ``apply_readout / estimate_readout``; with neither known it
            is not rescaled, and with only one known an error is raised.
        tau : float, optional
            Edge knee of the field regularization, in units of the field
            noise across PE. Lower gives a sharper, noisier field.
        interpolation : str, optional
            Interpolation of the correction along PE: 'linear', or 'cubic'
            (monotone cubic, sharper). Both conserve the signal sum along
            each PE line.
        skip_refine : bool, optional
            Skip the refinement of the field on the image intensities
            (faster, less polished correction).
        skip_align_arms : bool, optional
            Skip the removal of rigid motion between the two acquisitions.
        skip_harmonize_gain : bool, optional
            Skip the removal of the smooth intensity ratio of the two
            acquisitions.
        eddy : bool, optional
            Diffusion MRI only: also correct eddy currents and the motion of
            every volume, together with the susceptibility distortion (see
            :func:`dipy.align.sucor_eddy.eddy_correct_pair`).
            Needs the two full series and the four gradient files. The
            susceptibility field is then estimated from the mean b0 of each
            series, ``out_plus`` and ``out_minus`` are those two corrected
            mean b0 images, and the corrected series are ``out_eddy_plus`` and
            ``out_eddy_minus``, both on the grid of the PE+ series.
        eddy_iters : int, optional
            With ``eddy``: number of rounds in which every volume is predicted
            from the others and corrected against its prediction.
        bvalues_files_plus : str or Path, optional
            Path to the b-values file of ``input_files_plus``. Required for
            ``eddy``; without ``eddy`` it is used to check ``b0_ref``.
        bvectors_files_plus : str or Path, optional
            With ``eddy``: path to the b-vectors file of ``input_files_plus``.
        bvalues_files_minus : str or Path, optional
            Path to the b-values file of ``input_files_minus``. Required for
            ``eddy``; without ``eddy`` it is used to check ``b0_ref``.
        bvectors_files_minus : str or Path, optional
            With ``eddy``: path to the b-vectors file of ``input_files_minus``.
        device : str, optional
            Where the field refinement runs: 'cpu', 'webgpu' (a GPU, with
            the wgpu package) or 'auto' (the GPU where one is found).
        num_threads : int, optional
            Number of CPU threads. If None, all usable CPUs. With ``eddy`` it
            is also the number of worker processes, one volume each.
        observability : bool, optional
            If True, also write per-voxel physical observability maps
            (``out_compression``, ``out_pileup_mask``, ``out_misfit``).
        uncertainty_samples : int, optional
            Number of noise-perturbed solves (0 to skip, or >= 2) to estimate
            per-voxel field standard deviation (``out_field_sd``) alongside
            the observability maps.
        pileup_threshold : float, optional
            Threshold in ``(0, 1]`` on one-sided max ``|du/dx_PE|`` for
            ``out_pileup_mask`` (default 0.85).
        uncertainty_seed : int, optional
            Random seed for noise perturbations when ``uncertainty_samples >= 2``.
        out_dir : str or Path, optional
            Output directory.
        out_plus : str, optional
            Name of the corrected PE+ series. Corrected series keep the header
            (e.g. TR) of their input.
        out_minus : str, optional
            Name of the corrected PE- series. It stays in the PE- run's frame.
        out_bold : str, optional
            Name of the corrected BOLD series (fMRI).
        out_field : str, optional
            Name of the displacement field (voxels along PE) applied to the
            PE+ data, or to the BOLD series.
        out_jacobian : str, optional
            Name of the Jacobian map ``1 + du/dx_PE`` (``1 - du/dx_PE`` for a
            'minus' BOLD series); values <= 0 mark folding.
        out_eddy_plus : str, optional
            With ``eddy``: name of the corrected PE+ series.
        out_eddy_minus : str, optional
            With ``eddy``: name of the corrected PE- series, on the PE+ grid.
        out_bvecs_plus : str, optional
            With ``eddy``: name of the b-vectors of the PE+ series, rotated by
            the motion of each volume.
        out_bvecs_minus : str, optional
            With ``eddy``: name of the rotated b-vectors of the PE- series.
        out_compression : str, optional
            With ``observability`` or ``uncertainty_samples >= 2``: name of the
            one-sided maximum PE compression map of the applied field.
        out_pileup_mask : str, optional
            With ``observability`` or ``uncertainty_samples >= 2``: name of the
            binary pile-up mask where compression >= ``pileup_threshold``.
        out_misfit : str, optional
            With ``observability`` or ``uncertainty_samples >= 2``: name of the
            smoothed relative residual between corrected opposite-PE b0 images,
            in the frame of ``input_files_plus``.
        out_field_sd : str, optional
            With ``uncertainty_samples >= 2``: name of the per-voxel field
            standard deviation map (voxels), in the frame of
            ``input_files_plus``.

        See Also
        --------
        dipy.align.sucor.sucor : Core susceptibility distortion correction.
        dipy.align.sucor_eddy.eddy_correct_pair : Paired eddy and motion correction.
        """
        if bold_pe_direction not in (None, "plus", "minus"):
            raise ValueError(
                f"bold_pe_direction must be 'plus' or 'minus', not "
                f"{bold_pe_direction!r}"
            )
        if uncertainty_samples < 0 or uncertainty_samples == 1:
            raise ValueError("uncertainty_samples must be 0 or at least 2.")
        if not (0.0 < float(pileup_threshold) <= 1.0):
            raise ValueError("pileup_threshold must lie in (0, 1].")
        requested_pe_axis = pe_axis
        gradient_files = (
            bvalues_files_plus,
            bvectors_files_plus,
            bvalues_files_minus,
            bvectors_files_minus,
        )
        if eddy:
            if bold_file:
                raise ValueError("eddy corrects diffusion series; drop bold_file.")
            if not all(gradient_files):
                raise ValueError(
                    "eddy needs bvalues_files_plus, bvectors_files_plus, "
                    "bvalues_files_minus and bvectors_files_minus."
                )
            if eddy_iters < 1:
                raise ValueError("eddy_iters must be 1 or more.")
        io_it = self.get_io_iterator()
        for (
            fplus,
            fminus,
            oplus,
            ominus,
            obold,
            ofield,
            ojac,
            oeddy_plus,
            oeddy_minus,
            obvec_plus,
            obvec_minus,
            ocomp,
            opileup,
            omisfit,
            ofield_sd,
        ) in io_it:
            eddy_out = (oeddy_plus, oeddy_minus, obvec_plus, obvec_minus)
            unc_out = (ocomp, opileup, omisfit, ofield_sd)
            pe_axis, source = _phase_encoding_axis(
                pe_axis=requested_pe_axis,
                pe_direction=pe_direction,
                nifti_paths=(fplus, fminus),
            )
            logger.info(f"Phase-encoding axis {pe_axis}, from {source}")
            logger.info(f"Loading {fplus} and {fminus}")
            data_plus, affine_plus, img_plus = load_nifti(fplus, return_img=True)
            data_minus, affine_minus, img_minus = load_nifti(fminus, return_img=True)
            _check_same_grid(img_plus, img_minus)
            if bold_file:
                img_bold = nib.load(bold_file)  # header only until the field is fit
                _check_same_grid(img_plus, img_bold)
                if _sidecar_pe_axis(nifti_path=bold_file) not in (None, pe_axis):
                    raise ValueError(
                        f"The sidecar of {bold_file} gives a phase-encoding axis "
                        f"other than {pe_axis}, the axis of the pair."
                    )
            t_plus = _readout_time(nifti_path=fplus)
            t_minus = _readout_time(nifti_path=fminus)
            if t_plus and t_minus and abs(t_plus - t_minus) / t_plus > 0.01:
                logger.warning(
                    f"The sidecar readout times of the pair differ ({t_plus:.6f} s "
                    f"vs {t_minus:.6f} s); an opposite-PE pair should share them."
                )
            # each readout time is its option, else the first sidecar that has one
            pair_times = [t for t in (t_plus, t_minus) if t is not None]
            t_est = estimate_readout
            if t_est is None and pair_times:
                t_est = pair_times[0]
            t_app = apply_readout
            if t_app is None:
                # without a BOLD series the field corrects the pair it is
                # estimated from, at that pair's readout time
                t_app = _readout_time(nifti_path=bold_file) if bold_file else t_est
            scale = _readout_scale(t_estimate=t_est, t_apply=t_app)
            if scale != 1.0:
                logger.info(
                    f"Readout rescale: estimate {t_est:.6f} s, apply "
                    f"{t_app:.6f} s, field x {scale:.5f}"
                )

            unc_kwargs = {
                "observability": observability,
                "uncertainty_samples": uncertainty_samples,
                "pileup_threshold": pileup_threshold,
                "uncertainty_seed": uncertainty_seed,
                "unc_out": unc_out,
            }

            if eddy:
                self._run_eddy(
                    data_plus,
                    data_minus,
                    affine_plus,
                    affine_minus,
                    gradient_files,
                    (oplus, ominus, ofield, ojac, *eddy_out),
                    hdrs=(img_plus.header, img_minus.header),
                    pe_axis=pe_axis,
                    eddy_iters=eddy_iters,
                    num_threads=num_threads,
                    sucor_kwargs={
                        "tau": tau,
                        "refine": not skip_refine,
                        "align_arms": not skip_align_arms,
                        "harmonize_gain": not skip_harmonize_gain,
                        "interpolation": interpolation,
                        "device": device,
                        "field_scale": scale,
                    },
                    **unc_kwargs,
                )
                continue

            # sucor returns its input dtype: integer data would be rounded and
            # clipped, so resample it as float (as the BOLD series)
            data_plus, data_minus = (
                np.asarray(d, dtype=np.result_type(d, np.float32))
                for d in (data_plus, data_minus)
            )
            vox_plus = nib.affines.voxel_sizes(affine_plus)
            b0_ref_pair = (
                handle_b0_idx(b0_ref, bvalues_files_plus),
                handle_b0_idx(b0_ref, bvalues_files_minus),
            )
            c_plus, c_minus, field, info = sucor(
                data_plus,
                data_minus,
                vox_plus,
                pe_axis=pe_axis,
                b0_ref=b0_ref_pair,
                tau=tau,
                refine=not skip_refine,
                align_arms=not skip_align_arms,
                harmonize_gain=not skip_harmonize_gain,
                # the BOLD series gets the rescaled field below; the fieldmap
                # pair, which is not saved, keeps its own
                field_scale=1.0 if bold_file else scale,
                interpolation=interpolation,
                device=device,
                num_threads=num_threads,
                return_info=True,
                verbose=True,
            )
            saved_field = field
            bold_pe = bold_pe_direction
            if bold_file and bold_pe is None:
                bold_pe = _bold_polarity(
                    bold_file=bold_file, pair=(fplus, fminus), pe_axis=pe_axis
                )
            minus_bold = bold_file and bold_pe == "minus"
            if bold_file:
                # a BOLD series lies in the pose of the arm of its polarity
                if minus_bold:
                    saved_field = info.get("field_minus", field)
                if scale != 1.0:
                    field = rescale_field(field, scale, pe_axis=pe_axis)
                    saved_field = rescale_field(saved_field, scale, pe_axis=pe_axis)
                corrected = apply_field(
                    np.asarray(img_bold.dataobj, dtype=np.float32),
                    saved_field,
                    pe_axis=pe_axis,
                    pe_direction=bold_pe,
                    interpolation=interpolation,
                    num_threads=num_threads,
                    jacobian_modulation=bold_jacobian,
                )
                save_nifti(
                    obold,
                    corrected,
                    img_bold.affine,
                    hdr=img_bold.header,
                    dtype=np.float32,
                )
                logger.info(f"Corrected BOLD series saved as {obold}")
            else:
                save_nifti(
                    oplus, c_plus, affine_plus, hdr=img_plus.header, dtype=np.float32
                )
                save_nifti(
                    ominus,
                    c_minus,
                    affine_minus,
                    hdr=img_minus.header,
                    dtype=np.float32,
                )
                logger.info(f"Corrected series saved as {oplus} and {ominus}")
            jacobian = field_jacobian(saved_field, pe_axis=pe_axis)
            if minus_bold:
                jacobian = 2 - jacobian
            save_nifti(ofield, saved_field.astype(np.float32), affine_plus)
            save_nifti(ojac, jacobian.astype(np.float32), affine_plus)
            logger.info(f"Field and Jacobian saved as {ofield} and {ojac}")
            self._save_uncertainty(
                data_plus,
                data_minus,
                vox_plus,
                affine_plus,
                field,
                c_plus,
                c_minus,
                info,
                pe_axis=pe_axis,
                b0_ref=b0_ref_pair,
                tau=tau,
                refine=not skip_refine,
                align_arms=not skip_align_arms,
                harmonize_gain=not skip_harmonize_gain,
                field_scale=scale,
                interpolation=interpolation,
                device=device,
                num_threads=num_threads,
                applied_field=saved_field,
                **unc_kwargs,
            )

    def _save_uncertainty(
        self,
        data_plus,
        data_minus,
        voxel_size,
        affine,
        field,
        corr_plus,
        corr_minus,
        info,
        *,
        pe_axis,
        b0_ref=0,
        observability,
        uncertainty_samples,
        pileup_threshold,
        uncertainty_seed,
        unc_out,
        tau,
        refine,
        align_arms,
        harmonize_gain,
        field_scale,
        interpolation,
        device,
        num_threads,
        applied_field=None,
    ):
        """Compute and save observability and field-uncertainty maps if requested.

        Parameters
        ----------
        data_plus, data_minus : ndarray
            Input PE+ and PE- volumes or series.
        voxel_size : sequence of 3 floats
            Voxel sizes in millimetres.
        affine : ndarray, shape (4, 4)
            Voxel-to-world affine for saved maps.
        field : ndarray, shape (X, Y, Z)
            Estimated displacement field in the PE+ frame.
        corr_plus, corr_minus : ndarray or None
            Corrected PE+ and PE- images when already computed.
        info : dict
            Diagnostics dictionary returned by :func:`dipy.align.sucor.sucor`.
        pe_axis : int
            Phase-encoding axis of the voxel array.
        b0_ref : int or tuple of int, optional
            Reference volume index or pair of indices.
        observability : bool
            Whether to save compression, pile-up mask and misfit maps.
        uncertainty_samples : int
            Number of noise-perturbed solves (0 to skip, or >= 2).
        pileup_threshold : float
            Compression threshold in ``(0, 1]`` for the binary pile-up mask.
        uncertainty_seed : int
            Random seed for noise perturbations.
        unc_out : tuple of 4 paths
            Output paths ``(out_compression, out_pileup_mask, out_misfit,
            out_field_sd)``.
        tau : float
            Edge knee passed to :func:`dipy.align.sucor.estimate_uncertainty`.
        refine, align_arms, harmonize_gain : bool
            Stage flags passed to :func:`dipy.align.sucor.estimate_uncertainty`.
        field_scale : float
            Readout-time scale factor.
        interpolation : str
            Pullback interpolation order ('linear' or 'cubic').
        device : str
            Execution device ('cpu', 'webgpu', or 'auto').
        num_threads : int or None
            Number of CPU threads.
        applied_field : ndarray, shape (X, Y, Z), optional
            Field actually applied (e.g., PE- frame field for a minus BOLD
            series), used to compute compression and pile-up maps.
        """
        if not (observability or uncertainty_samples >= 2):
            return
        ocomp, opileup, omisfit, ofield_sd = unc_out
        unc = estimate_uncertainty(
            data_plus,
            data_minus,
            voxel_size,
            field=field,
            corr_plus=corr_plus,
            corr_minus=corr_minus,
            info=info,
            pe_axis=pe_axis,
            b0_ref=b0_ref,
            n_samples=uncertainty_samples,
            pileup_threshold=pileup_threshold,
            seed=uncertainty_seed,
            tau=tau,
            refine=refine,
            align_arms=align_arms,
            harmonize_gain=harmonize_gain,
            field_scale=field_scale,
            interpolation=interpolation,
            device=device,
            num_threads=num_threads,
        )
        if applied_field is not None:
            # a minus BOLD series gets the PE- frame field: map what was applied
            unc["compression"] = field_compression(applied_field, pe_axis=pe_axis)
            unc["pileup_mask"] = unc["compression"] >= pileup_threshold
        save_nifti(ocomp, unc["compression"].astype(np.float32), affine)
        save_nifti(opileup, unc["pileup_mask"].astype(np.uint8), affine)
        save_nifti(omisfit, unc["misfit"].astype(np.float32), affine)
        logger.info(f"Observability maps saved as {ocomp}, {opileup}, {omisfit}")
        if unc["field_sd"] is not None:
            save_nifti(ofield_sd, unc["field_sd"].astype(np.float32), affine)
            logger.info(f"Field uncertainty s.d. saved as {ofield_sd}")

    def _run_eddy(
        self,
        data_plus,
        data_minus,
        affine,
        affine_minus,
        gradient_files,
        outputs,
        *,
        pe_axis,
        eddy_iters,
        num_threads,
        sucor_kwargs,
        observability=False,
        uncertainty_samples=0,
        pileup_threshold=0.85,
        uncertainty_seed=0,
        unc_out=None,
        hdrs,
    ):
        """Susceptibility, eddy-current and motion correction of two series.

        The field is estimated by SuCor from the mean b0 of each series. Then
        every volume is predicted from the others and corrected against its
        prediction for its rigid motion and its eddy field, together with the
        susceptibility field, and this is repeated ``eddy_iters`` times.

        Parameters
        ----------
        data_plus, data_minus : ndarray, shape (X, Y, Z, N)
            The two diffusion series.
        affine : array, shape (4, 4)
            Voxel-to-world affine of the PE+ series.
        affine_minus : array, shape (4, 4)
            Voxel-to-world affine of the PE- series, for its corrected mean
            b0, which stays in the frame of that series. The corrected PE-
            series is on the PE+ grid.
        gradient_files : tuple of 4 paths
            b-values and b-vectors files of the PE+ series, then of the PE-
            series.
        outputs : tuple of 8 paths
            Corrected mean b0 of each series, field, Jacobian, corrected
            series of each polarity and their rotated b-vectors.
        pe_axis : int
            Phase-encoding axis of the voxel array.
        eddy_iters : int
            Number of prediction and correction rounds.
        num_threads : int or None
            CPU threads of SuCor and worker processes of the eddy correction.
        sucor_kwargs : dict
            Other arguments of :func:`dipy.align.sucor.sucor`.
        observability : bool, optional
            Whether to save observability maps.
        uncertainty_samples : int, optional
            Number of noise-perturbed solves (0 or >= 2).
        pileup_threshold : float, optional
            Compression threshold for the binary pile-up mask.
        uncertainty_seed : int, optional
            Random seed for noise perturbations.
        unc_out : tuple of str or None, optional
            Output names of the observability and uncertainty maps.
        hdrs : tuple of Nifti1Header
            Headers of the PE+ and PE- series, which keep their timing in the
            corrected series; both are saved on the PE+ grid.
        """
        if data_plus.ndim != 4 or data_minus.ndim != 4:
            raise ValueError("eddy needs two 4-D diffusion series.")
        (
            oplus,
            ominus,
            ofield,
            ojac,
            oeddy_plus,
            oeddy_minus,
            obvec_plus,
            obvec_minus,
        ) = outputs
        bvals_plus, bvecs_plus = read_bvals_bvecs(*gradient_files[:2])
        bvals_minus, bvecs_minus = read_bvals_bvecs(*gradient_files[2:])
        voxel_size = [float(v) for v in nib.affines.voxel_sizes(affine)]

        b0_plus, b0_minus = mean_b0_pair(data_plus, data_minus, bvals_plus, bvals_minus)
        c_plus, c_minus, field, info = sucor(
            b0_plus,
            b0_minus,
            voxel_size,
            pe_axis=pe_axis,
            num_threads=num_threads,
            return_info=True,
            verbose=True,
            **sucor_kwargs,
        )
        save_nifti(oplus, c_plus.astype(np.float32, copy=False), affine)
        save_nifti(ominus, c_minus.astype(np.float32, copy=False), affine_minus)
        save_nifti(ofield, field.astype(np.float32), affine)
        save_nifti(
            ojac, field_jacobian(field, pe_axis=pe_axis).astype(np.float32), affine
        )
        logger.info(f"Corrected mean b0 images saved as {oplus} and {ominus}")
        logger.info(f"Field and Jacobian saved as {ofield} and {ojac}")
        if unc_out is not None:
            self._save_uncertainty(
                b0_plus,
                b0_minus,
                voxel_size,
                affine,
                field,
                c_plus,
                c_minus,
                info,
                pe_axis=pe_axis,
                observability=observability,
                uncertainty_samples=uncertainty_samples,
                pileup_threshold=pileup_threshold,
                uncertainty_seed=uncertainty_seed,
                unc_out=unc_out,
                num_threads=num_threads,
                **sucor_kwargs,
            )

        logger.info(f"Eddy-current and motion correction, {eddy_iters} rounds")
        eddy_plus, eddy_minus, rot_plus, rot_minus = eddy_correct_pair(
            data_plus,
            data_minus,
            bvals_plus,
            bvecs_plus,
            bvals_minus,
            bvecs_minus,
            field,
            pe_axis,
            affine=affine,
            voxel_size=voxel_size,
            minus_affine=info.get("minus_affine"),
            n_iter=eddy_iters,
            num_processes=num_threads,
            verbose=True,
        )
        save_nifti(oeddy_plus, eddy_plus, affine, hdr=hdrs[0], dtype=np.float32)
        # the PE- timing with the PE+ qform and sform, which nibabel would
        # otherwise drop when the two differ within the grid tolerance
        hdr_minus = hdrs[1].copy()
        hdr_minus.set_qform(*hdrs[0].get_qform(coded=True))
        hdr_minus.set_sform(*hdrs[0].get_sform(coded=True))
        save_nifti(oeddy_minus, eddy_minus, affine, hdr=hdr_minus, dtype=np.float32)
        np.savetxt(obvec_plus, rot_plus)
        np.savetxt(obvec_minus, rot_minus)
        logger.info(f"Corrected series saved as {oeddy_plus} and {oeddy_minus}")
        logger.info(f"Rotated b-vectors saved as {obvec_plus} and {obvec_minus}")
