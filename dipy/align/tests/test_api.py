import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest

from dipy.align import (
    affine,
    affine_registration,
    center_of_mass,
    motion_correction,
    read_mapping,
    register_dwi_series,
    register_dwi_to_template,
    register_series,
    rigid,
    rigid_isoscaling,
    rigid_scaling,
    streamline_registration,
    syn_registration,
    translation,
    write_mapping,
)
from dipy.align.imaffine import AffineMap
from dipy.align.imwarp import DiffeomorphicMap
from dipy.align.transforms import RigidTransform3D
import dipy.core.gradients as dpg
import dipy.data as dpd
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import save_tractogram
from dipy.testing.decorators import set_random_number_generator
from dipy.tracking.utils import transform_tracking_output


def setup_module():
    global \
        subset_b0, \
        subset_dwi_data, \
        subset_t2, \
        subset_b0_img, \
        subset_t2_img, \
        gtab, \
        hardi_affine, \
        MNI_T2_affine
    MNI_T2 = dpd.read_mni_template()
    hardi_img, gtab = dpd.read_stanford_hardi()
    MNI_T2_data = MNI_T2.get_fdata()
    MNI_T2_affine = MNI_T2.affine
    hardi_data = hardi_img.get_fdata()
    hardi_affine = hardi_img.affine
    b0 = hardi_data[..., gtab.b0s_mask]
    mean_b0 = np.mean(b0, -1)

    # We select some arbitrary chunk of data so this goes quicker:
    subset_b0 = mean_b0[40:45, 40:45, 40:45]
    subset_dwi_data = nib.Nifti1Image(hardi_data[40:45, 40:45, 40:45], hardi_affine)
    subset_t2 = MNI_T2_data[40:50, 40:50, 40:50]
    subset_b0_img = nib.Nifti1Image(subset_b0, hardi_affine)
    subset_t2_img = nib.Nifti1Image(subset_t2, MNI_T2_affine)


def test_syn_registration(tmp_path):
    warped_moving, mapping = syn_registration(
        subset_b0,
        subset_t2,
        moving_affine=hardi_affine,
        static_affine=MNI_T2_affine,
        step_length=0.1,
        metric="CC",
        dim=3,
        level_iters=[5, 5, 5],
        sigma_diff=2.0,
        radius=1,
        prealign=None,
    )

    npt.assert_equal(warped_moving.shape, subset_t2.shape)
    mapping_fname = tmp_path / "mapping.nii.gz"
    write_mapping(mapping, mapping_fname)
    file_mapping = read_mapping(mapping_fname, subset_b0_img, subset_t2_img)

    # Test that it has the same effect on the data:
    warped_from_file = file_mapping.transform(subset_b0)
    npt.assert_equal(warped_from_file, warped_moving)

    # Test that it is, attribute by attribute, identical:
    for k in mapping.__dict__:
        npt.assert_(
            np.all(mapping.__getattribute__(k) == file_mapping.__getattribute__(k))
        )


def test_register_dwi_to_template():
    # Default is syn registration:
    warped_b0, mapping = register_dwi_to_template(
        subset_dwi_data,
        gtab,
        template=subset_t2_img,
        level_iters=[2, 2, 1],
        sigma_diff=2.0,
        radius=1,
    )
    npt.assert_(isinstance(mapping, DiffeomorphicMap))
    npt.assert_equal(warped_b0.shape, subset_t2_img.shape)

    # Use affine registration (+ don't provide a template and inputs as
    # strings):
    fdata, fbval, fbvec = dpd.get_fnames(name="small_64D")
    warped_data, affine_mat = register_dwi_to_template(
        fdata,
        (fbval, fbvec),
        reg_method="aff",
        level_iters=[2, 2, 1],
        sigmas=[3, 1, 0],
        factors=[4, 2, 1],
    )
    npt.assert_(isinstance(affine_mat, np.ndarray))
    npt.assert_(affine_mat.shape == (4, 4))


def test_affine_registration():
    moving = subset_b0
    static = subset_b0
    moving_affine = static_affine = np.eye(4)

    # Test without returning metric
    xformed, affine_mat = affine_registration(
        moving=moving,
        static=static,
        moving_affine=moving_affine,
        static_affine=static_affine,
        level_iters=[2, 1],
        sigmas=[3, 1],
        factors=[2, 1],
    )

    # We don't ask for much:
    npt.assert_almost_equal(affine_mat[:3, :3], np.eye(3), decimal=1)

    # Test affine registration with cross-correlation
    xformed, affine_mat = affine_registration(
        moving=moving,
        static=static,
        moving_affine=moving_affine,
        static_affine=static_affine,
        pipeline=["translation"],
        metric="cc",
        level_iters=[2],
        sigmas=[0],
        factors=[1],
        radius=1,
    )
    npt.assert_almost_equal(affine_mat, np.eye(4), decimal=1)

    # [center_of_mass] + ret_metric=True should raise an error
    with pytest.raises(ValueError):
        xformed, affine_mat = affine_registration(
            moving=moving,
            static=static,
            moving_affine=moving_affine,
            static_affine=static_affine,
            pipeline=["center_of_mass"],
            ret_metric=True,
        )

    # Define list of methods
    reg_methods = [
        "center_of_mass",
        "translation",
        "rigid",
        "rigid_isoscaling",
        "rigid_scaling",
        "affine",
        center_of_mass,
        translation,
        rigid,
        rigid_isoscaling,
        rigid_scaling,
        affine,
    ]

    # Test methods individually (without returning any metric)
    for func in reg_methods:
        xformed, affine_mat = affine_registration(
            moving=moving,
            static=static,
            moving_affine=moving_affine,
            static_affine=static_affine,
            level_iters=[2, 1],
            sigmas=[3, 1],
            factors=[2, 1],
            pipeline=[func],
        )
        npt.assert_almost_equal(affine_mat[:3, :3], np.eye(3), decimal=1)

    # Bad method
    with pytest.raises(ValueError, match=r"^pipeline\[0\] must be one.*foo.*"):
        affine_registration(
            moving=moving,
            static=static,
            moving_affine=moving_affine,
            static_affine=static_affine,
            pipeline=["foo"],
        )

    # Test methods individually (returning quality metric)
    expected_nparams = [0, 3, 6, 7, 9, 12] * 2
    assert len(expected_nparams) == len(reg_methods)
    for i, func in enumerate(reg_methods):
        if func in ("center_of_mass", center_of_mass):
            # can't return metric
            with pytest.raises(ValueError, match="cannot return any quality"):
                affine_registration(
                    moving=moving,
                    static=static,
                    moving_affine=moving_affine,
                    static_affine=static_affine,
                    pipeline=[func],
                    ret_metric=True,
                )
            continue

        xformed, affine_mat, xopt, fopt = affine_registration(
            moving=moving,
            static=static,
            moving_affine=moving_affine,
            static_affine=static_affine,
            level_iters=[2, 1],
            sigmas=[3, 1],
            factors=[2, 1],
            pipeline=[func],
            ret_metric=True,
        )
        npt.assert_equal(len(xopt), expected_nparams[i])
        npt.assert_equal(isinstance(fopt, (int, float)), True)

    with pytest.raises(ValueError):
        xformed, affine_mat = affine_registration(moving, static)

    # Not supported transform names should raise an error
    npt.assert_raises(
        ValueError,
        affine_registration,
        moving,
        static,
        moving_affine=moving_affine,
        static_affine=static_affine,
        pipeline=["wrong_transform"],
    )

    # If providing nifti image objects, don't need to provide affines:
    moving_img = nib.Nifti1Image(moving, moving_affine)
    static_img = nib.Nifti1Image(static, static_affine)
    xformed, affine_mat = affine_registration(moving_img, static_img)
    npt.assert_almost_equal(affine_mat[:3, :3], np.eye(3), decimal=1)

    # Using strings with full paths as inputs also works:
    t1_name, b0_name = dpd.get_fnames(name="syn_data")
    moving = b0_name
    static = t1_name
    xformed, affine_mat = affine_registration(
        moving, static, level_iters=[5, 5], sigmas=[3, 1], factors=[4, 2]
    )
    npt.assert_almost_equal(affine_mat[:3, :3], np.eye(3), decimal=1)


def test_single_transforms():
    moving = subset_b0
    static = subset_b0
    moving_affine = static_affine = np.eye(4)

    reg_methods = [
        center_of_mass,
        translation,
        rigid_isoscaling,
        rigid_scaling,
        rigid,
        affine,
    ]

    for func in reg_methods:
        xformed, affine_mat = func(
            moving,
            static,
            moving_affine=moving_affine,
            static_affine=static_affine,
            level_iters=[5, 5],
            sigmas=[3, 1],
            factors=[2, 1],
        )
        # We don't ask for much:
        npt.assert_almost_equal(affine_mat[:3, :3], np.eye(3), decimal=1)


@pytest.mark.parametrize("metric, metric_kwargs", [("MI", {}), ("CC", {"radius": 1})])
def test_register_series(metric, metric_kwargs):
    fdata, fbval, fbvec = dpd.get_fnames(name="small_64D")
    img = nib.load(fdata)
    gtab = dpg.gradient_table(fbval, bvecs=fbvec)
    ref_idx = np.where(gtab.b0s_mask)[0][0]
    xformed, affines = register_series(
        img,
        ref_idx,
        level_iters=[500, 100],
        metric=metric,
        **metric_kwargs,
    )
    npt.assert_(np.all(affines[..., ref_idx] == np.eye(4)))
    npt.assert_(np.all(xformed[..., ref_idx] == img.get_fdata()[..., ref_idx]))


@pytest.mark.parametrize("metric, metric_kwargs", [("MI", {}), ("CC", {"radius": 1})])
def test_register_dwi_series_and_motion_correction(tmp_path, metric, metric_kwargs):
    fdata, fbval, fbvec = dpd.get_fnames(name="small_64D")

    # Use an abbreviated data-set:
    img = nib.load(fdata)
    data = img.get_fdata()[..., :10]
    nib.save(nib.Nifti1Image(data, img.affine), tmp_path / "data.nii.gz")
    # Save a subset:
    bvals = np.loadtxt(fbval)
    bvecs = np.loadtxt(fbvec)
    np.savetxt(tmp_path / "bvals.txt", bvals[:10])
    np.savetxt(tmp_path / "bvecs.txt", bvecs[:10])
    gtab = dpg.gradient_table(tmp_path / "bvals.txt", bvecs=tmp_path / "bvecs.txt")
    reg_img, reg_affines = register_dwi_series(
        data,
        gtab,
        affine=img.affine,
        level_iters=[500, 100],
        metric=metric,
        **metric_kwargs,
    )
    reg_img_2, reg_affines_2 = motion_correction(
        data,
        gtab,
        affine=img.affine,
        level_iters=[500, 100],
        metric=metric,
        **metric_kwargs,
    )
    npt.assert_(isinstance(reg_img, nib.Nifti1Image))

    npt.assert_array_equal(reg_img.get_fdata(), reg_img_2.get_fdata())
    npt.assert_array_equal(reg_affines, reg_affines_2)


@pytest.mark.parametrize(
    "optimizer_options, max_error",
    # The default ftol=1e-3 stops the optimizer early (~2 mm here).
    [(None, 3.0), ({"gtol": 1e-4}, 1.0)],
)
def test_motion_correction_recovers_rigid_motion(optimizer_options, max_error):
    dwi_fname, _, _ = dpd.get_fnames(name="sherbrooke_3shell")
    data, affine_mat = load_nifti(dwi_fname)
    b0 = data[24:104, 24:104, 10:50, 0].astype(np.float64)

    # Small head motions (radians, mm) applied to copies of the b0.
    motions = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.03, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, -0.04, 0.02, 0.0, -1.5, 0.5],
        [0.02, 0.02, -0.03, 0.5, 1.0, -1.0],
    ]
    transform = RigidTransform3D()
    true_affines = [transform.param_to_matrix(np.array(m)) for m in motions]
    series = np.stack(
        [
            AffineMap(
                T,
                domain_grid_shape=b0.shape,
                domain_grid2world=affine_mat,
                codomain_grid_shape=b0.shape,
                codomain_grid2world=affine_mat,
            ).transform(b0)
            for T in true_affines
        ],
        axis=-1,
    )
    gtab = dpg.gradient_table(np.zeros(len(motions)), bvecs=np.zeros((len(motions), 3)))

    _, reg_affines = motion_correction(
        series, gtab, affine=affine_mat, optimizer_options=optimizer_options
    )

    # Volume i samples the b0 at T_i x, so it is registered back by inv(T_i).
    # Compare where both transforms send the corners of the volume, in mm.
    corners = np.array(np.meshgrid(*[[0, n - 1] for n in b0.shape], indexing="ij"))
    corners = affine_mat @ np.vstack([corners.reshape(3, -1), np.ones(8)])
    for i, T in enumerate(true_affines):
        error = (reg_affines[..., i] - np.linalg.inv(T)) @ corners
        npt.assert_array_less(np.abs(error[:3]), max_error)


@set_random_number_generator()
def test_streamline_registration(tmp_path, rng=None):
    sl1 = [
        np.array([[0, 0, 0], [0, 0, 0.5], [0, 0, 1], [0, 0, 1.5]]),
        np.array([[0, 0, 0], [0, 0.5, 0.5], [0, 1, 1]]),
    ]
    affine_mat = np.eye(4)
    affine_mat[:3, 3] = rng.standard_normal(3)
    sl2 = list(transform_tracking_output(sl1, affine_mat))
    aligned, matrix = streamline_registration(sl2, sl1)
    npt.assert_almost_equal(matrix, np.linalg.inv(affine_mat))
    npt.assert_almost_equal(aligned[0], sl1[0])
    npt.assert_almost_equal(aligned[1], sl1[1])

    # We assume the two tracks come from the same space, but it might have
    # some affine associated with it:
    base_aff = np.eye(4) * rng.random()
    base_aff[:3, 3] = np.array([1, 2, 3])
    base_aff[3, 3] = 1

    for use_aff in [None, base_aff]:
        fname1 = tmp_path / "sl1.trx"
        fname2 = tmp_path / "sl2.trx"
        if use_aff is not None:
            img = nib.Nifti1Image(np.zeros((2, 2, 2)), use_aff)
            # Move the streamlines to this other space, and report it:
            tgm1 = StatefulTractogram(
                transform_tracking_output(sl1, np.linalg.inv(use_aff)),
                img,
                Space.VOX,
            )

            save_tractogram(tgm1, fname1, bbox_valid_check=False)

            tgm2 = StatefulTractogram(
                transform_tracking_output(sl2, np.linalg.inv(use_aff)),
                img,
                Space.VOX,
            )

            save_tractogram(tgm2, fname2, bbox_valid_check=False)

        else:
            img = nib.Nifti1Image(np.zeros((2, 2, 2)), np.eye(4))
            tgm1 = StatefulTractogram(sl1, img, Space.RASMM)
            tgm2 = StatefulTractogram(sl2, img, Space.RASMM)
            save_tractogram(tgm1, fname1, bbox_valid_check=False)
            save_tractogram(tgm2, fname2, bbox_valid_check=False)

        aligned, matrix = streamline_registration(fname2, fname1)
        npt.assert_almost_equal(aligned[0], sl1[0], decimal=5)
        npt.assert_almost_equal(aligned[1], sl1[1], decimal=5)


def test_register_dwi_series_multi_b0():
    # Test if register_dwi_series works with multiple b0 images
    dwi_fname, dwi_bval_fname, dwi_bvec_fname = dpd.get_fnames(name="sherbrooke_3shell")
    data, affine = load_nifti(dwi_fname)
    data = data[:20, :20, :20]
    bvals, bvecs = read_bvals_bvecs(dwi_bval_fname, dwi_bvec_fname)

    data_small = data[..., :3]
    data_small = np.concatenate([data[..., :1], data_small], axis=-1)
    bvals_small = np.concatenate([bvals[:1], bvals[:3]], axis=0)
    bvecs_small = np.concatenate([bvecs[:1], bvecs[:3]], axis=0)
    gtab = dpg.gradient_table(bvals_small, bvecs=bvecs_small)
    _ = motion_correction(data_small, gtab, affine=affine)
