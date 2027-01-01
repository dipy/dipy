import logging
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest
from scipy import ndimage
from scipy.linalg import polar

from dipy.align.sucor import apply_field, field_compression
from dipy.align.tests.test_imwarp import get_synthetic_warped_circle
from dipy.align.tests.test_parzenhist import setup_random_transform
from dipy.align.tests.test_sucor_eddy import _dwi_series
from dipy.align.transforms import regtransforms
from dipy.core.gradients import gradient_table
from dipy.data import get_fnames
from dipy.io.bids import phase_encoding_axis
from dipy.io.image import load_nifti, load_nifti_data, save_nifti
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import load_tractogram, save_tractogram
from dipy.testing.decorators import set_random_number_generator
from dipy.tracking.streamline import Streamlines
from dipy.utils.optpkg import optional_package
from dipy.workflows.align import (
    ApplyTransformFlow,
    BundleWarpFlow,
    EddyCorrectionFlow,
    ImageRegistrationFlow,
    MotionCorrectionFlow,
    ResliceFlow,
    SUCORFlow,
    SlrWithQbxFlow,
    SynRegistrationFlow,
    _bold_polarity,
    _readout_scale,
    _readout_time,
    load_affines,
    save_affines,
)
from dipy.workflows.utils import (
    handle_b0_idx,
    resolve_phase_encoding_axis,
    sidecar_pe_axis,
)

_, have_pd, _ = optional_package("pandas")


def test_reslice(tmp_path):
    data_path, _, _ = get_fnames(name="small_25")
    volume = load_nifti_data(data_path)

    reslice_flow = ResliceFlow()
    reslice_flow.run(data_path, new_vox_size=[1.5, 1.5, 1.5], out_dir=tmp_path)

    out_path = reslice_flow.last_generated_outputs["out_resliced"]
    resliced = load_nifti_data(out_path)

    npt.assert_equal(resliced.shape[0] > volume.shape[0], True)
    npt.assert_equal(resliced.shape[1] > volume.shape[1], True)
    npt.assert_equal(resliced.shape[2] > volume.shape[2], True)
    npt.assert_equal(resliced.shape[-1], volume.shape[-1])


def test_reslice_auto_voxsize(tmp_path, caplog):
    """Test ResliceFlow with automatic voxel size calculation."""
    data_path, _, _ = get_fnames(name="small_25")
    volume = load_nifti_data(data_path)

    with caplog.at_level(logging.WARNING, logger="dipy"):
        reslice_flow = ResliceFlow()
        reslice_flow.run(data_path, out_dir=tmp_path)

    warning_records = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warning_records) > 0, "Expected WARNING level log message"
    assert any(
        "new_vox_size not provided" in record.message for record in warning_records
    ), "Expected warning about auto-calculation"
    assert any("preserve the original voxel" in r.message for r in warning_records), (
        "Expected warning to explain the volume-preserving rule"
    )

    out_path = reslice_flow.last_generated_outputs["out_resliced"]
    resliced = load_nifti_data(out_path)

    npt.assert_equal(resliced.shape[-1], volume.shape[-1])


def test_reslice_positional_new_vox_size_warns(tmp_path):
    """Test that a positional new_vox_size warns and is still honoured."""
    data_path, _, _ = get_fnames(name="small_25")
    reslice_flow = ResliceFlow()
    with pytest.warns(UserWarning, match="new_vox_size"):
        reslice_flow.run(data_path, (2.0, 2.0, 2.0), out_dir=tmp_path)

    out_path = reslice_flow.last_generated_outputs["out_resliced"]
    _, _, new_zooms = load_nifti(out_path, return_voxsize=True)
    npt.assert_almost_equal(new_zooms[:3], [2.0] * 3)


def test_reslice_vox_factor_deprecated(tmp_path):
    """Test that vox_factor triggers a deprecation warning and is ignored."""
    data_path, _, _ = get_fnames(name="small_25")
    volume = load_nifti_data(data_path)

    with pytest.warns(DeprecationWarning, match="vox_factor"):
        reslice_flow = ResliceFlow()
        reslice_flow.run(data_path, vox_factor=0.5, out_dir=tmp_path)

    out_path = reslice_flow.last_generated_outputs["out_resliced"]
    resliced = load_nifti_data(out_path)

    npt.assert_equal(resliced.shape[-1], volume.shape[-1])


def test_reslice_skip_when_matching(tmp_path, caplog):
    """Test ResliceFlow skips reslicing when voxel size already matches."""
    import logging

    data_path, _, _ = get_fnames(name="small_25")
    volume = load_nifti_data(data_path)
    _, _, zooms = load_nifti(data_path, return_voxsize=True)

    with caplog.at_level(logging.INFO, logger="dipy"):
        reslice_flow = ResliceFlow()
        reslice_flow.run(data_path, new_vox_size=list(zooms[:3]), out_dir=tmp_path)

    info_records = [r for r in caplog.records if r.levelname == "INFO"]
    assert any("Skipping reslicing" in record.message for record in info_records), (
        "Expected INFO message about skipping. "
        f"Found: {[r.message for r in info_records]}"
    )
    assert any("already matches target" in record.message for record in info_records), (
        "Expected INFO message about matching voxel size"
    )

    out_path = reslice_flow.last_generated_outputs["out_resliced"]
    resliced = load_nifti_data(out_path)

    npt.assert_equal(resliced.shape, volume.shape)


def test_reslice_skip_idempotent(tmp_path, caplog):
    """Test ResliceFlow is idempotent when force option is used."""

    data_path, _, _ = get_fnames(name="small_25")
    _, _, zooms = load_nifti(data_path, return_voxsize=True)
    target_vox = list(zooms[:3])

    with caplog.at_level(logging.INFO, logger="dipy"):
        ResliceFlow().run(data_path, new_vox_size=target_vox, out_dir=tmp_path)

    caplog.clear()

    with caplog.at_level(logging.INFO, logger="dipy"):
        ResliceFlow(force=True).run(
            data_path, new_vox_size=target_vox, out_dir=tmp_path
        )

    info_messages = [r.message for r in caplog.records if r.levelname == "INFO"]
    assert any("already linked" in m or "Skipping" in m for m in info_messages), (
        f"Expected idempotent skip message on second run. Found: {info_messages}"
    )


def test_reslice_skip_returns_original_path(tmp_path, caplog):
    """Test ResliceFlow returns original input path when voxel size matches."""
    data_path, _, _ = get_fnames(name="small_25")
    data, affine, zooms = load_nifti(data_path, return_voxsize=True)

    nii_path = tmp_path / "input.nii"
    nib.save(nib.Nifti1Image(data, affine), str(nii_path))

    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with caplog.at_level(logging.INFO, logger="dipy"):
        reslice_flow = ResliceFlow()
        reslice_flow.run(
            str(nii_path), new_vox_size=list(zooms[:3]), out_dir=str(out_dir)
        )

    out_path = Path(reslice_flow.last_generated_outputs["out_resliced"])
    assert out_path.resolve() == nii_path.resolve(), (
        f"Expected original input path {nii_path}, got {out_path}"
    )

    resliced = np.array(load_nifti_data(str(out_path)))
    npt.assert_equal(resliced.shape, data.shape)


@pytest.mark.parametrize(
    "orig_zooms, expected_vox",
    [
        ((1.0, 1.0, 3.0), 1.5),
        ((2.0, 2.0, 2.5), 2.25),
        ((0.9, 0.9, 4.0), 1.5),
        ((0.1, 0.1, 0.2), 0.125),
    ],
)
def test_reslice_auto_voxsize_preserves_volume(
    caplog, tmp_path, orig_zooms, expected_vox
):
    """Auto voxel size matches the original voxel volume."""
    data = np.random.rand(12, 12, 6).astype(np.float32)
    img = nib.Nifti1Image(data, np.diag(list(orig_zooms) + [1.0]))
    in_path = tmp_path / "vol.nii.gz"
    nib.save(img, str(in_path))

    with caplog.at_level(logging.WARNING, logger="dipy"):
        reslice_flow = ResliceFlow()
        reslice_flow.run(str(in_path), out_dir=str(tmp_path / "out"))

    out_path = reslice_flow.last_generated_outputs["out_resliced"]
    _, _, new_zooms = load_nifti(out_path, return_voxsize=True)
    npt.assert_almost_equal(new_zooms[:3], [expected_vox] * 3)


@pytest.mark.parametrize("orig_vox", [2.0, 2.5, 5.0])
def test_reslice_auto_voxsize_isotropic_skipped(caplog, tmp_path, orig_vox):
    """Isotropic input is never up- or down-sampled by the auto rule."""
    data = np.random.rand(10, 10, 10).astype(np.float32)
    img = nib.Nifti1Image(data, np.diag([orig_vox] * 3 + [1.0]))
    in_path = tmp_path / "vol.nii.gz"
    nib.save(img, str(in_path))

    with caplog.at_level(logging.INFO, logger="dipy"):
        reslice_flow = ResliceFlow()
        reslice_flow.run(str(in_path), out_dir=str(tmp_path / "out"))

    messages = " ".join(r.message for r in caplog.records)
    assert "Skipping reslicing" in messages, messages
    out_path = Path(reslice_flow.last_generated_outputs["out_resliced"])
    assert out_path.resolve() == in_path.resolve()


def test_slr_flow(tmp_path, caplog):
    data_path = get_fnames(name="fornix")

    sft = load_tractogram(data_path, "same", bbox_valid_check=False)
    sft.streamlines._data += np.array([50, 0, 0])
    moved_path = tmp_path / "moved.trx"
    save_tractogram(sft, moved_path, bbox_valid_check=False)

    slr_flow = SlrWithQbxFlow(force=True)
    slr_flow.run(data_path, moved_path, out_dir=tmp_path, bbox_valid_check=False)

    out_path = slr_flow.last_generated_outputs["out_moved"]

    npt.assert_equal(Path(out_path).is_file(), True)

    sft = sft.from_sft(np.array([]), sft)
    empty_path = tmp_path / "empty.trk"
    save_tractogram(sft, empty_path, bbox_valid_check=False)

    slr_flow = SlrWithQbxFlow(force=True)

    # Test empty static file
    with caplog.at_level(logging.ERROR, logger="dipy"):
        slr_flow.run(
            empty_path,
            moved_path,
            out_dir=tmp_path,
            bbox_valid_check=False,
        )

    error_records = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(error_records) > 0, "Expected ERROR level log message"
    error_msg = f"Static file {empty_path} is empty"
    assert any(err.msg in error_msg for err in error_records)

    caplog.clear()

    # Test empty moving file
    with caplog.at_level(logging.ERROR, logger="dipy"):
        slr_flow.run(
            data_path,
            empty_path,
            out_dir=tmp_path,
            bbox_valid_check=False,
        )

    error_records = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(error_records) > 0, "Expected ERROR level log message"
    error_msg = f"Moving file {empty_path} is empty"
    assert any(err.msg in error_msg for err in error_records)


def test_slr_flow_empty_after_length_filtering(tmp_path, caplog):
    """Test that SlrWithQbxFlow logs error when all streamlines are filtered
    out by length constraints.
    """
    data_path = get_fnames(name="fornix")

    sft = load_tractogram(data_path, "same", bbox_valid_check=False)
    moved_path = tmp_path / "moved.trx"
    save_tractogram(sft, moved_path, bbox_valid_check=False)

    slr_flow = SlrWithQbxFlow(force=True)

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="dipy"):
        slr_flow.run(
            data_path,
            moved_path,
            out_dir=tmp_path,
            bbox_valid_check=False,
            greater_than=1000,
            less_than=np.inf,
        )

    error_records = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(error_records) > 0, "Expected ERROR level log message"
    assert any("SLR with QBX failed" in err.message for err in error_records)

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="dipy"):
        slr_flow.run(
            data_path,
            moved_path,
            out_dir=tmp_path,
            bbox_valid_check=False,
            greater_than=0,
            less_than=1,
        )

    error_records = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(error_records) > 0, "Expected ERROR level log message"
    assert any("SLR with QBX failed" in err.message for err in error_records)


def test_slr_flow_remove_invalid_streamlines(tmp_path):
    """Test that SlrWithQbxFlow removes out-of-bounds streamlines when
    remove_invalid_streamlines=True and does not raise a ValueError on save.
    """
    data_path = get_fnames(name="fornix")

    sft = load_tractogram(data_path, "same", bbox_valid_check=False)
    sft.streamlines._data += np.array([50, 0, 0])
    moved_path = tmp_path / "moved.trx"
    save_tractogram(sft, moved_path, bbox_valid_check=False)

    slr_flow = SlrWithQbxFlow(force=True)
    slr_flow.run(
        data_path,
        moved_path,
        out_dir=tmp_path,
        bbox_valid_check=False,
        remove_invalid_streamlines=True,
    )

    out_path = slr_flow.last_generated_outputs["out_moved"]
    assert Path(out_path).is_file()

    result_sft = load_tractogram(out_path, "same", bbox_valid_check=True)
    assert len(result_sft.streamlines) >= 0


@set_random_number_generator(1234)
def test_image_registration(tmp_path, rng=None):
    static, moving, static_g2w, moving_g2w, smask, mmask, M = setup_random_transform(
        transform=regtransforms[("AFFINE", 3)], rfactor=0.1, rng=rng
    )

    save_nifti(tmp_path / "b0.nii.gz", data=static, affine=static_g2w)
    save_nifti(tmp_path / "t1.nii.gz", data=moving, affine=moving_g2w)
    # simulate three direction DWI by repeating b0 three times
    save_nifti(
        tmp_path / "dwi.nii.gz",
        data=np.repeat(static[..., None], 3, axis=-1),
        affine=static_g2w,
    )

    static_image_file = tmp_path / "b0.nii.gz"
    moving_image_file = tmp_path / "t1.nii.gz"
    dwi_image_file = tmp_path / "dwi.nii.gz"

    image_registration_flow = ImageRegistrationFlow()
    apply_trans = ApplyTransformFlow()

    def read_distance(qual_fname):
        with open(tmp_path / qual_fname) as f:
            return float(f.readlines()[-1])

    def test_com():
        out_moved = tmp_path / "com_moved.nii.gz"
        out_affine = tmp_path / "com_affine.txt"

        image_registration_flow._force_overwrite = True
        image_registration_flow.run(
            static_image_file,
            moving_image_file,
            transform="com",
            out_dir=tmp_path,
            out_moved=out_moved,
            out_affine=out_affine,
        )
        check_existence(out_moved, out_affine)

    def test_translation():
        out_moved = tmp_path / "trans_moved.nii.gz"
        out_affine = tmp_path / "trans_affine.txt"

        image_registration_flow._force_overwrite = True
        image_registration_flow.run(
            static_image_file,
            moving_image_file,
            transform="trans",
            out_dir=tmp_path,
            out_moved=out_moved,
            out_affine=out_affine,
            save_metric=True,
            level_iters=[100, 10, 1],
            out_quality="trans_q.txt",
        )

        dist = read_distance("trans_q.txt")
        npt.assert_almost_equal(float(dist), -0.42097809101318934, 1)
        check_existence(out_moved, out_affine)

    def test_translation_cc():
        out_moved = tmp_path / "trans_cc_moved.nii.gz"
        out_affine = tmp_path / "trans_cc_affine.txt"

        image_registration_flow._force_overwrite = True
        image_registration_flow.run(
            static_image_file,
            moving_image_file,
            transform="trans",
            metric="cc",
            out_dir=tmp_path,
            out_moved=out_moved,
            out_affine=out_affine,
            save_metric=True,
            level_iters=[100, 10, 1],
            out_quality="trans_cc_q.txt",
        )

        dist = read_distance("trans_cc_q.txt")
        # L-BFGS-B relies on BLAS/LAPACK internally, and the local-window
        # CC landscape is rough enough that platform-level numerical
        # differences (e.g. Apple Accelerate vs OpenBLAS) can steer the
        # optimizer to a slightly different local optimum. Use a
        # relative tolerance instead of a tight absolute one so this
        # stays meaningful without being platform-flaky.
        npt.assert_allclose(float(dist), -189758.99583579277, rtol=1e-3)
        check_existence(out_moved, out_affine)

    def test_rigid_cc():
        out_moved = tmp_path / "rigid_cc_moved.nii.gz"
        out_affine = tmp_path / "rigid_cc_affine.txt"

        image_registration_flow._force_overwrite = True
        image_registration_flow.run(
            static_image_file,
            moving_image_file,
            transform="rigid",
            metric="cc",
            out_dir=tmp_path,
            out_moved=out_moved,
            out_affine=out_affine,
            save_metric=True,
            level_iters=[100, 10, 1],
            out_quality="rigid_cc_q.txt",
        )

        dist = read_distance("rigid_cc_q.txt")
        # Same cross-platform BLAS/LAPACK caveat as test_translation_cc,
        # amplified here since the rigid transform's Jacobian depends on
        # the rotation parameters (not constant like translation).
        npt.assert_allclose(float(dist), -198329.15149667568, rtol=1e-3)
        check_existence(out_moved, out_affine)

    def test_rigid():
        out_moved = tmp_path / "rigid_moved.nii.gz"
        out_affine = tmp_path / "rigid_affine.txt"

        image_registration_flow._force_overwrite = True
        image_registration_flow.run(
            static_image_file,
            moving_image_file,
            transform="rigid",
            out_dir=tmp_path,
            out_moved=out_moved,
            out_affine=out_affine,
            save_metric=True,
            level_iters=[100, 10, 1],
            out_quality="rigid_q.txt",
        )

        dist = read_distance("rigid_q.txt")
        npt.assert_almost_equal(dist, -0.7246454252101615, 1)
        check_existence(out_moved, out_affine)

    def test_rigid_isoscaling():
        out_moved = tmp_path / "rigid_isoscaling_moved.nii.gz"
        out_affine = tmp_path / "rigid_isoscaling_affine.txt"

        image_registration_flow._force_overwrite = True
        image_registration_flow.run(
            static_image_file,
            moving_image_file,
            transform="rigid_isoscaling",
            out_dir=tmp_path,
            out_moved=out_moved,
            out_affine=out_affine,
            save_metric=True,
            level_iters=[100, 10, 1],
            out_quality="rigid_isoscaling_q.txt",
        )

        dist = read_distance("rigid_isoscaling_q.txt")
        npt.assert_almost_equal(dist, -0.7357104551669915, 1)
        check_existence(out_moved, out_affine)

    def test_rigid_scaling():
        out_moved = tmp_path / "rigid_scaling_moved.nii.gz"
        out_affine = tmp_path / "rigid_scaling_affine.txt"

        image_registration_flow._force_overwrite = True
        image_registration_flow.run(
            static_image_file,
            moving_image_file,
            transform="rigid_scaling",
            out_dir=tmp_path,
            out_moved=out_moved,
            out_affine=out_affine,
            save_metric=True,
            level_iters=[100, 10, 1],
            out_quality="rigid_scaling_q.txt",
        )

        dist = read_distance("rigid_scaling_q.txt")
        npt.assert_almost_equal(dist, -0.698688892993124, 1)
        check_existence(out_moved, out_affine)

    def test_affine():
        out_moved = tmp_path / "affine_moved.nii.gz"
        out_affine = tmp_path / "affine_affine.txt"

        image_registration_flow._force_overwrite = True
        image_registration_flow.run(
            static_image_file,
            moving_image_file,
            transform="affine",
            out_dir=tmp_path,
            out_moved=out_moved,
            out_affine=out_affine,
            save_metric=True,
            level_iters=[100, 10, 1],
            out_quality="affine_q.txt",
        )

        dist = read_distance("affine_q.txt")
        npt.assert_almost_equal(dist, -0.7317371886943095, 1)
        check_existence(out_moved, out_affine)

    # Creating the erroneous behavior
    def test_err():
        image_registration_flow._force_overwrite = True
        npt.assert_raises(
            ValueError,
            image_registration_flow.run,
            static_image_file,
            moving_image_file,
            transform="notransform",
        )

        image_registration_flow._force_overwrite = True
        npt.assert_raises(
            ValueError,
            image_registration_flow.run,
            static_image_file,
            moving_image_file,
            metric="wrong_metric",
        )

    def check_existence(movedfile, affine_mat_file):
        assert Path(movedfile).exists()
        assert Path(affine_mat_file).exists()
        return True

    def test_4D_static():
        out_moved = tmp_path / "trans_moved.nii.gz"
        out_affine = tmp_path / "trans_affine.txt"

        image_registration_flow._force_overwrite = True
        kwargs = {
            "static_image_files": dwi_image_file,
            "moving_image_files": moving_image_file,
            "transform": "trans",
            "out_dir": tmp_path,
            "out_moved": out_moved,
            "out_affine": out_affine,
            "save_metric": True,
            "level_iters": [100, 10, 1],
            "out_quality": "trans_q.txt",
        }
        with pytest.raises(ValueError, match="Dimension mismatch"):
            image_registration_flow.run(**kwargs)

        image_registration_flow.run(static_vol_idx=0, **kwargs)

        dist = read_distance("trans_q.txt")
        npt.assert_almost_equal(float(dist), -0.42097809101318934, 1)
        check_existence(out_moved, out_affine)

        apply_trans.run(
            static_image_files=dwi_image_file,
            moving_image_files=moving_image_file,
            out_dir=tmp_path,
            transform_map_file=out_affine,
        )

        # Checking for the transformed volume shape
        volume = load_nifti_data(tmp_path / "transformed.nii.gz")
        assert volume.ndim == 3

    def test_4D_moving():
        out_moved = tmp_path / "trans_moved.nii.gz"
        out_affine = tmp_path / "trans_affine.txt"

        image_registration_flow._force_overwrite = True

        kwargs = {
            "static_image_files": static_image_file,
            "moving_image_files": dwi_image_file,
            "transform": "trans",
            "out_dir": tmp_path,
            "out_moved": out_moved,
            "out_affine": out_affine,
            "save_metric": True,
            "level_iters": [100, 10, 1],
            "out_quality": "trans_q.txt",
        }
        with pytest.raises(ValueError, match="Dimension mismatch"):
            image_registration_flow.run(**kwargs)

        image_registration_flow.run(moving_vol_idx=0, **kwargs)

        dist = read_distance("trans_q.txt")
        npt.assert_almost_equal(float(dist), -1.0002607616786339, 1)
        check_existence(out_moved, out_affine)

        apply_trans.run(
            static_image_files=static_image_file,
            moving_image_files=dwi_image_file,
            out_dir=tmp_path,
            transform_map_file=out_affine,
            out_file="transformed2.nii.gz",
        )

        # Checking for the transformed volume shape
        volume = load_nifti_data(tmp_path / "transformed2.nii.gz")
        assert volume.ndim == 4

    test_com()
    test_translation()
    test_translation_cc()
    test_rigid_cc()
    test_rigid()
    test_rigid_isoscaling()
    test_rigid_scaling()
    test_affine()
    test_err()
    test_4D_static()
    test_4D_moving()


def test_apply_transform_type_error():
    flow = ApplyTransformFlow()
    npt.assert_raises(
        ValueError,
        flow.run,
        "my_fake_static.nii.gz",
        "my_fake_moving.nii.gz",
        "my_fake_map.nii.gz",
        transform_type="wrong_type",
    )


def test_apply_transform_interp_error():
    flow = ApplyTransformFlow()
    npt.assert_raises(
        ValueError,
        flow.run,
        "my_fake_static.nii.gz",
        "my_fake_moving.nii.gz",
        "my_fake_map.nii.gz",
        transform_type="affine",
        interpolation="wrong_interp",
    )


def test_apply_affine_transform(tmp_path):
    factors = {
        ("TRANSLATION", 3): (2.0, None, np.array([2.3, 4.5, 1.7])),
        ("RIGID", 3): (0.1, None, np.array([0.1, 0.15, -0.11, 2.3, 4.5, 1.7])),
        ("RIGIDISOSCALING", 3): (
            0.1,
            None,
            np.array([0.1, 0.15, -0.11, 2.3, 4.5, 1.7, 0.8]),
        ),
        ("RIGIDSCALING", 3): (
            0.1,
            None,
            np.array([0.1, 0.15, -0.11, 2.3, 4.5, 1.7, 0.8, 0.9, 1.1]),
        ),
        ("AFFINE", 3): (
            0.1,
            None,
            np.array(
                [
                    0.99,
                    -0.05,
                    0.03,
                    1.3,
                    0.05,
                    0.99,
                    -0.10,
                    2.5,
                    -0.07,
                    0.10,
                    0.99,
                    -1.4,
                ]
            ),
        ),
    }

    image_registration_flow = ImageRegistrationFlow()
    apply_trans = ApplyTransformFlow()

    for i in factors:
        static, moving, static_g2w, moving_g2w, smask, mmask, M = (
            setup_random_transform(transform=regtransforms[i], rfactor=factors[i][0])
        )

        stat_file = str(i[0]) + "_static.nii.gz"
        mov_file = str(i[0]) + "_moving.nii.gz"

        save_nifti(tmp_path / stat_file, data=static, affine=static_g2w)

        save_nifti(tmp_path / mov_file, data=moving, affine=moving_g2w)

        static_image_file = tmp_path / str(i[0] + "_static.nii.gz")
        moving_image_file = tmp_path / str(i[0] + "_moving.nii.gz")

        out_moved = tmp_path / str(i[0] + "_moved.nii.gz")
        out_affine = tmp_path / str(i[0] + "_affine.txt")

        if str(i[0]) == "TRANSLATION":
            transform_type = "trans"
        elif str(i[0]) == "RIGIDISOSCALING":
            transform_type = "rigid_isoscaling"
        elif str(i[0]) == "RIGIDSCALING":
            transform_type = "rigid_scaling"
        else:
            transform_type = str(i[0]).lower()

        image_registration_flow.run(
            static_image_file,
            moving_image_file,
            transform=transform_type,
            out_dir=tmp_path,
            out_moved=out_moved,
            out_affine=out_affine,
            level_iters=[1, 1, 1],
            save_metric=False,
        )

        # Checking for the created moved file.
        assert Path(out_moved).exists()
        assert Path(out_affine).exists()

    images = tmp_path / "*moving*"
    apply_trans.run(
        static_image_file,
        images,
        out_dir=tmp_path,
        transform_map_file=out_affine,
    )

    # Checking for the transformed file.
    assert Path(tmp_path / "transformed.nii.gz").exists()

    apply_trans.run(
        static_image_file,
        images,
        out_dir=tmp_path,
        transform_map_file=out_affine,
        out_file="transformed_linear.nii.gz",
    )

    assert Path(tmp_path / "transformed_linear.nii.gz").exists()

    apply_trans.run(
        static_image_file,
        images,
        out_dir=tmp_path,
        transform_map_file=out_affine,
        interpolation="nearest",
        out_file="transformed_nearest.nii.gz",
    )

    assert Path(tmp_path / "transformed_nearest.nii.gz").exists()


@pytest.mark.parametrize("metric, metric_kwargs", [("mi", {}), ("cc", {"radius": 1})])
def test_motion_correction(tmp_path, metric, metric_kwargs):
    data_path, fbvals_path, fbvecs_path = get_fnames(name="small_64D")

    # Use an abbreviated data-set:
    img = nib.load(data_path)
    data = img.get_fdata()[..., :10]
    nib.save(nib.Nifti1Image(data, img.affine), tmp_path / "data.nii.gz")
    # Save a subset:
    bvals = np.loadtxt(fbvals_path)
    bvecs = np.loadtxt(fbvecs_path)
    np.savetxt(tmp_path / "bvals.txt", bvals[:10])
    np.savetxt(tmp_path / "bvecs.txt", bvecs[:10])

    motion_correction_flow = MotionCorrectionFlow()

    motion_correction_flow._force_overwrite = True
    motion_correction_flow.run(
        str(tmp_path / "data.nii.gz"),
        str(tmp_path / "bvals.txt"),
        str(tmp_path / "bvecs.txt"),
        level_iters=[500, 100],
        metric=metric,
        out_dir=tmp_path,
        **metric_kwargs,
    )
    out_path = motion_correction_flow.last_generated_outputs["out_moved"]
    corrected = load_nifti_data(out_path)

    npt.assert_equal(corrected.shape, data.shape)
    npt.assert_equal(corrected.min(), data.min())
    npt.assert_equal(corrected.max(), data.max())

    bvecs_path = motion_correction_flow.last_generated_outputs["out_bvecs"]
    new_bvecs = np.loadtxt(bvecs_path)
    gtab = gradient_table(bvals[:10], bvecs=bvecs[:10])

    npt.assert_equal(new_bvecs.shape, (3, 10))
    npt.assert_allclose(new_bvecs[:, gtab.b0s_mask], 0, atol=1e-12)
    npt.assert_allclose(
        np.linalg.norm(new_bvecs[:, ~gtab.b0s_mask], axis=0), 1.0, atol=1e-6
    )
    npt.assert_(
        not np.allclose(new_bvecs.T[~gtab.b0s_mask], gtab.bvecs[~gtab.b0s_mask])
    )

    affine_path = motion_correction_flow.last_generated_outputs["out_affine"]
    affines = load_affines(affine_path)
    rotations = [polar(affines[:3, :3, i])[0] for i in range(10)]
    expected = np.array([rot.T @ vec for rot, vec in zip(rotations, gtab.bvecs)])
    npt.assert_allclose(
        new_bvecs.T[~gtab.b0s_mask], expected[~gtab.b0s_mask], atol=1e-4
    )


def test_syn_registration_flow(tmp_path):
    moving_data, static_data = get_synthetic_warped_circle(40)
    moving_data[..., :10] = 0
    moving_data[..., -1:-11:-1] = 0
    static_data[..., :10] = 0
    static_data[..., -1:-11:-1] = 0

    syn_flow = SynRegistrationFlow()

    static_img = nib.Nifti1Image(static_data.astype(float), np.eye(4))
    fname_static = tmp_path / "tmp_static.nii.gz"
    nib.save(static_img, fname_static)

    moving_img = nib.Nifti1Image(moving_data.astype(float), np.eye(4))
    fname_moving = tmp_path / "tmp_moving.nii.gz"
    nib.save(moving_img, fname_moving)

    positional_args = [fname_static, fname_moving]

    # Test the cc metric
    metric_optional_args = {
        "metric": "cc",
        "mopt_sigma_diff": 2.0,
        "mopt_radius": 4,
    }
    optimizer_optional_args = {
        "level_iters": [10, 10, 5],
        "step_length": 0.25,
        "opt_tol": 1e-5,
        "inv_iter": 20,
        "inv_tol": 1e-3,
        "ss_sigma_factor": 0.2,
    }

    all_args = dict(metric_optional_args, **optimizer_optional_args)
    syn_flow.run(*positional_args, out_dir=tmp_path, **all_args)

    warped_path = syn_flow.last_generated_outputs["out_warped"]
    npt.assert_equal(Path(warped_path).is_file(), True)
    warped_map_path = syn_flow.last_generated_outputs["out_field"]
    npt.assert_equal(Path(warped_map_path).is_file(), True)

    # Test the mi metric
    metric_optional_args = {
        "metric": "mi",
        "mopt_nbins": 16,
        "mopt_smooth": 0.0,
    }
    optimizer_optional_args = {
        "level_iters": [10, 10, 5],
        "step_length": 0.25,
        "opt_tol": 1e-5,
        "inv_iter": 20,
        "inv_tol": 1e-3,
        "ss_sigma_factor": 0.2,
    }

    all_args = dict(metric_optional_args, **optimizer_optional_args)
    syn_flow.run(*positional_args, out_dir=tmp_path, **all_args)

    warped_path = syn_flow.last_generated_outputs["out_warped"]
    npt.assert_equal(Path(warped_path).is_file(), True)
    warped_map_path = syn_flow.last_generated_outputs["out_field"]
    npt.assert_equal(Path(warped_map_path).is_file(), True)

    # Test the ssd metric
    metric_optional_args = {
        "metric": "ssd",
        "mopt_smooth": 4.0,
        "mopt_inner_iter": 5,
        "mopt_step_type": "demons",
    }
    optimizer_optional_args = {
        "level_iters": [200, 100, 50, 25],
        "step_length": 0.5,
        "opt_tol": 1e-4,
        "inv_iter": 40,
        "inv_tol": 1e-3,
        "ss_sigma_factor": 0.2,
    }

    all_args = dict(metric_optional_args, **optimizer_optional_args)
    syn_flow.run(*positional_args, out_dir=tmp_path, **all_args)

    warped_path = syn_flow.last_generated_outputs["out_warped"]
    npt.assert_equal(Path(warped_path).is_file(), True)
    warped_map_path = syn_flow.last_generated_outputs["out_field"]
    npt.assert_equal(Path(warped_map_path).is_file(), True)

    # Test the em metric
    metric_optional_args = {
        "metric": "em",
        "mopt_smooth": 1.0,
        "mopt_inner_iter": 5,
        "mopt_step_type": "gauss_newton",
    }
    optimizer_optional_args = {
        "level_iters": [200, 100, 50, 25],
        "step_length": 0.5,
        "opt_tol": 1e-4,
        "inv_iter": 40,
        "inv_tol": 1e-3,
        "ss_sigma_factor": 0.2,
    }

    all_args = dict(metric_optional_args, **optimizer_optional_args)
    syn_flow.run(*positional_args, out_dir=tmp_path, **all_args)

    warped_path = syn_flow.last_generated_outputs["out_warped"]
    npt.assert_equal(Path(warped_path).is_file(), True)
    warped_map_path = syn_flow.last_generated_outputs["out_field"]
    npt.assert_equal(Path(warped_map_path).is_file(), True)


@pytest.mark.skipif(not have_pd, reason="Requires pandas")
def test_bundlewarp_flow(tmp_path):
    data_path = get_fnames(name="fornix")

    fornix = load_tractogram(data_path, "same", bbox_valid_check=False).streamlines

    f = Streamlines(fornix)
    f1 = f.copy()

    f1_path = tmp_path / "f1.trk"
    sft = StatefulTractogram(f1, data_path, Space.RASMM)
    save_tractogram(sft, f1_path, bbox_valid_check=False)

    f2 = f1.copy()
    f2._data += np.array([50, 0, 0])

    f2_path = tmp_path / "f2.trk"
    sft = StatefulTractogram(f2, data_path, Space.RASMM)
    save_tractogram(sft, f2_path, bbox_valid_check=False)

    bw_flow = BundleWarpFlow(force=True)
    bw_flow.run(f1_path, f2_path, out_dir=tmp_path, bbox_valid_check=False)

    out_linearly_moved = tmp_path / "linearly_moved.trx"
    out_nonlinearly_moved = tmp_path / "nonlinearly_moved.trx"

    assert out_linearly_moved.exists()
    assert out_nonlinearly_moved.exists()


def _sucor_pair(tmp_path, *, nvol=2, sidecars=None):
    """A small opposite-PE pair (PE axis 0) with a known field, saved as NIfTI."""
    shape = (36, 40, 30)
    z, y, x = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    r = np.sqrt((z / 0.8) ** 2 + (y / 0.85) ** 2 + (x / 0.75) ** 2)
    gt = np.where(r < 1, 100.0, 0.0) + np.where(r < 0.55, 60.0, 0.0)
    gt[: shape[0] // 2, shape[1] // 2 : shape[1] // 2 + 6] += (
        40.0 * (r < 1)[: shape[0] // 2, shape[1] // 2 : shape[1] // 2 + 6]
    )
    field = 2.5 * np.exp(-((z + 0.3) ** 2 + y**2 + x**2) / 0.3)
    plus = apply_field(gt, field, pe_axis=0, pe_direction="minus")
    minus = apply_field(gt, field, pe_axis=0, pe_direction="plus")
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    paths = []
    for name, vol in (("plus", plus), ("minus", minus)):
        data = np.stack([vol * (1.0 - 0.3 * k) for k in range(nvol)], -1)
        path = tmp_path / f"{name}.nii.gz"
        save_nifti(path, data.astype(np.float32), affine)
        if sidecars is not None:
            (tmp_path / f"{name}.json").write_text(
                f'{{"TotalReadoutTime": {sidecars[name]}}}'
            )
        paths.append(path)
    return paths, field, affine


def test_sucor_flow_dmri(tmp_path):
    (fplus, fminus), field, affine = _sucor_pair(tmp_path)
    for path in (fplus, fminus):
        # int16 on disk, as scanners write it, with a repetition time
        img = nib.Nifti1Image(
            np.rint(nib.load(path).get_fdata()).astype(np.int16), affine
        )
        img.header.set_zooms((2.0, 2.0, 2.0, 2.4))
        nib.save(img, path)
    flow = SUCORFlow()
    flow._force_overwrite = True
    flow.run(str(fplus), str(fminus), pe_axis=0, out_dir=tmp_path)
    out = flow.last_generated_outputs
    c_plus, aff = load_nifti(out["out_plus"])
    c_minus = load_nifti_data(out["out_minus"])
    f = load_nifti_data(out["out_field"])
    jac = load_nifti_data(out["out_jacobian"])
    npt.assert_equal(c_plus.shape, (36, 40, 30, 2))
    npt.assert_equal(c_minus.shape, (36, 40, 30, 2))
    npt.assert_equal(f.shape, field.shape)
    npt.assert_equal(jac.shape, field.shape)
    npt.assert_array_equal(aff, affine)
    # integer input is resampled as float and preserves int16 on disk via header scaling
    npt.assert_equal(nib.load(out["out_plus"]).get_data_dtype(), np.int16)
    npt.assert_(np.any(c_plus != np.rint(c_plus)))
    # the corrected series keeps the repetition time of its input
    npt.assert_equal(nib.load(out["out_plus"]).header.get_zooms()[3], 2.4)
    npt.assert_(not Path(out["out_bold"]).exists())
    m = field > 0.2 * field.max()
    npt.assert_(np.corrcoef(f[m], field[m])[0, 1] > 0.9)

    # voxels are paired by index, so a pair on shifted grids is refused
    shifted = tmp_path / "shifted.nii.gz"
    moved = affine.copy()
    moved[0, 3] += 12.0
    save_nifti(shifted, load_nifti_data(fminus), moved)
    # affines are read in mm: a header in metres is refused
    in_metres = tmp_path / "metres.nii.gz"
    img = nib.Nifti1Image(load_nifti_data(fminus), affine)
    img.header.set_xyzt_units("meter")
    nib.save(img, in_metres)
    for pair in ((fplus, shifted), (fplus, fminus, shifted), (fplus, in_metres)):
        npt.assert_raises(
            ValueError,
            flow.run,
            str(pair[0]),
            str(pair[1]),
            bold_file=str(pair[2]) if len(pair) > 2 else None,
            pe_axis=0,
            out_dir=tmp_path,
        )


def test_sucor_flow_series_with_a_single_reverse_b0(tmp_path):
    (fplus, fminus), field, affine = _sucor_pair(tmp_path, nvol=3)
    minus = load_nifti_data(fminus)
    b0_rev = tmp_path / "b0_rev.nii.gz"
    save_nifti(b0_rev, minus[..., 0], affine)
    flow = SUCORFlow()
    flow._force_overwrite = True
    flow.run(str(fplus), str(b0_rev), pe_axis=0, out_dir=tmp_path)
    out = flow.last_generated_outputs
    npt.assert_equal(load_nifti_data(out["out_plus"]).shape, (36, 40, 30, 3))
    npt.assert_equal(load_nifti_data(out["out_minus"]).shape, (36, 40, 30))
    f = load_nifti_data(out["out_field"])
    m = field > 0.2 * field.max()
    npt.assert_(np.corrcoef(f[m], field[m])[0, 1] > 0.9)


def test_sucor_flow_takes_the_first_b0(tmp_path):
    (fplus, fminus), _, _ = _sucor_pair(tmp_path, nvol=3)
    fbval = tmp_path / "dwi.bval"
    np.savetxt(fbval, np.array([1000.0, 0.0, 0.0])[None], fmt="%g")
    npt.assert_equal(handle_b0_idx(0, fbval), 1)
    npt.assert_equal(handle_b0_idx(2, fbval), 2)
    npt.assert_equal(handle_b0_idx(0, None), 0)
    # a one-volume series: its b-values file reads back as a scalar
    np.savetxt(fbval, [0.0], fmt="%g")
    npt.assert_equal(handle_b0_idx(0, fbval), 0)
    np.savetxt(fbval, np.array([1000.0, 0.0, 0.0])[None], fmt="%g")
    fields = {}
    for name, kwargs in (
        ("from_bvals", {"bvalues_files_plus": fbval, "bvalues_files_minus": fbval}),
        ("given", {"b0_ref": 1}),
        ("volume_0", {}),
    ):
        flow = SUCORFlow()
        flow._force_overwrite = True
        flow.run(
            str(fplus),
            str(fminus),
            pe_axis=0,
            skip_refine=True,
            skip_align_arms=True,
            out_dir=tmp_path / name,
            **kwargs,
        )
        fields[name] = load_nifti_data(flow.last_generated_outputs["out_field"])
    npt.assert_array_equal(fields["from_bvals"], fields["given"])
    npt.assert_(np.abs(fields["from_bvals"] - fields["volume_0"]).max() > 0)


_EDDY_FLOW = """
import sys
from pathlib import Path
import nibabel as nib
import numpy as np
from dipy.workflows.tests.test_align import _sucor_pair
from dipy.io.image import load_nifti, load_nifti_data
from dipy.workflows.align import SUCORFlow

tmp = Path(sys.argv[1])
# 3 volumes: a square .bvec file, which is ambiguous in layout
(fplus, fminus), field, affine = _sucor_pair(tmp, nvol=3)
for path, tr in ((fplus, 2.4), (fminus, 3.5)):
    img = nib.load(path)
    img.header.set_zooms((2.0, 2.0, 2.0, tr))
    nib.save(nib.Nifti1Image(img.get_fdata(), affine, img.header), path)
bvals = np.array([0.0, 1000.0, 1000.0])
bvecs = np.array([[0, 0, 0], [1, 0, 0], [0.6, 0.8, 0]])
np.savetxt(tmp / "dwi.bval", bvals[None], fmt="%g")
np.savetxt(tmp / "dwi.bvec", bvecs.T, fmt="%g")
flow = SUCORFlow()
flow._force_overwrite = True
flow.run(
    str(fplus),
    str(fminus),
    pe_axis=0,
    eddy=True,
    eddy_iters=1,
    bvalues_files_plus=str(tmp / "dwi.bval"),
    bvectors_files_plus=str(tmp / "dwi.bvec"),
    bvalues_files_minus=str(tmp / "dwi.bval"),
    bvectors_files_minus=str(tmp / "dwi.bvec"),
    skip_refine=True,
    num_threads=2,
    out_dir=tmp,
)
out = flow.last_generated_outputs
series, aff = load_nifti(out["out_plus"])
ok = (
    series.shape == (36, 40, 30, 3)
    and load_nifti_data(out["out_minus"]).shape == (36, 40, 30, 3)
    and np.array_equal(aff, affine)
    and np.allclose(np.loadtxt(out["out_bvecs_plus"]), bvecs.T, atol=0.05)
    and np.allclose(np.loadtxt(out["out_bvecs_minus"]), bvecs.T, atol=0.05)
    and np.allclose(np.loadtxt(out["out_bvals_plus"]), bvals)
    and np.allclose(np.loadtxt(out["out_bvals_minus"]), bvals)
    and np.isfinite(series).all()
    # each series keeps the repetition time of its own acquisition
    and nib.load(out["out_plus"]).header.get_zooms()[3] == np.float32(2.4)
    and nib.load(out["out_minus"]).header.get_zooms()[3] == np.float32(3.5)
)
f = load_nifti_data(out["out_field"])
m = field > 0.2 * field.max()
print("OK" if ok and np.corrcoef(f[m], field[m])[0, 1] > 0.9 else "NO")
"""


def test_sucor_flow_eddy(tmp_path):
    # in a new interpreter: on macOS, worker processes forked after other
    # tests have started threads in this one can crash
    result = subprocess.run(
        [sys.executable, "-c", _EDDY_FLOW, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    npt.assert_equal(result.returncode, 0, err_msg=result.stderr[-2000:])
    npt.assert_equal(result.stdout.strip().splitlines()[-1], "OK")

    (fplus, fminus), _, _ = _sucor_pair(tmp_path)
    # eddy needs the four gradient files, and is not for BOLD
    npt.assert_raises(
        ValueError, SUCORFlow().run, str(fplus), str(fminus), pe_axis=0, eddy=True
    )
    npt.assert_raises(
        ValueError,
        SUCORFlow().run,
        str(fplus),
        str(fminus),
        pe_axis=0,
        eddy=True,
        bold_file=str(fplus),
    )


def test_sucor_flow_pe_direction(tmp_path):
    for code, axis in (("i", 0), ("i-", 0), ("j", 1), ("j-", 1), ("k", 2)):
        npt.assert_equal(phase_encoding_axis(direction=code), axis)
    # only what BIDS allows: one of i, j, k and at most one trailing '-'
    for code in ("x", "", "j+", "j--", "-j", "ij", "1"):
        npt.assert_raises(ValueError, phase_encoding_axis, direction=code)

    # pe_direction wins over pe_axis: the pair is distorted along axis 0
    (fplus, fminus), field, _ = _sucor_pair(tmp_path)
    flow = SUCORFlow()
    flow._force_overwrite = True
    flow.run(str(fplus), str(fminus), pe_axis=2, pe_direction="i-", out_dir=tmp_path)
    f = load_nifti_data(flow.last_generated_outputs["out_field"])
    m = field > 0.2 * field.max()
    npt.assert_(np.corrcoef(f[m], field[m])[0, 1] > 0.9)


def _set_phase_dim(path, axis):
    """Write ``axis`` as the phase dimension of the NIfTI header of ``path``."""
    img = nib.load(path)
    data = np.asarray(img.dataobj)
    img.header.set_dim_info(phase=axis)
    nib.save(nib.Nifti1Image(data, img.affine, img.header), path)


def test_sucor_flow_reads_the_phase_encoding_axis(tmp_path):
    (fplus, fminus), field, _ = _sucor_pair(tmp_path)
    pair = (fplus, fminus)
    sidecars = [tmp_path / "plus.json", tmp_path / "minus.json"]

    # in neither the sidecars nor the headers: it has to be given
    npt.assert_raises(
        ValueError,
        resolve_phase_encoding_axis,
        pe_axis=None,
        pe_direction=None,
        nifti_paths=pair,
    )
    npt.assert_raises(ValueError, SUCORFlow().run, str(fplus), str(fminus))
    npt.assert_raises(
        ValueError,
        resolve_phase_encoding_axis,
        pe_axis=3,
        pe_direction=None,
        nifti_paths=pair,
    )

    # the NIfTI header, of either image
    _set_phase_dim(fminus, 0)
    axis, source = resolve_phase_encoding_axis(
        pe_axis=None, pe_direction=None, nifti_paths=pair
    )
    npt.assert_equal(axis, 0)
    npt.assert_("NIfTI header" in source)
    flow = SUCORFlow()
    flow._force_overwrite = True
    flow.run(str(fplus), str(fminus), skip_refine=True, out_dir=tmp_path)
    f = load_nifti_data(flow.last_generated_outputs["out_field"])
    m = field > 0.2 * field.max()
    npt.assert_(np.corrcoef(f[m], field[m])[0, 1] > 0.9)
    _set_phase_dim(fplus, 1)
    npt.assert_raises(
        ValueError,
        resolve_phase_encoding_axis,
        pe_axis=None,
        pe_direction=None,
        nifti_paths=pair,
    )

    # the sidecars come before the headers, and what is given before both
    sidecars[0].write_text('{"PhaseEncodingDirection": "k"}')
    axis, source = resolve_phase_encoding_axis(
        pe_axis=None, pe_direction=None, nifti_paths=pair
    )
    npt.assert_equal(axis, 2)
    npt.assert_("JSON sidecar" in source)
    sidecars[1].write_text('{"PhaseEncodingAxis": "k"}')
    npt.assert_equal(
        resolve_phase_encoding_axis(pe_axis=None, pe_direction=None, nifti_paths=pair)[
            0
        ],
        2,
    )
    npt.assert_equal(
        resolve_phase_encoding_axis(pe_axis=1, pe_direction=None, nifti_paths=pair)[0],
        1,
    )
    npt.assert_equal(
        resolve_phase_encoding_axis(pe_axis=1, pe_direction="i-", nifti_paths=pair)[0],
        0,
    )
    sidecars[1].write_text('{"PhaseEncodingDirection": "j-"}')
    npt.assert_raises(
        ValueError,
        resolve_phase_encoding_axis,
        pe_axis=None,
        pe_direction=None,
        nifti_paths=pair,
    )
    # the same polarity twice is not a pair, even with the axis given
    sidecars[1].write_text('{"PhaseEncodingDirection": "k"}')
    npt.assert_raises(
        ValueError,
        resolve_phase_encoding_axis,
        pe_axis=2,
        pe_direction=None,
        nifti_paths=pair,
    )


def test_sucor_sidecars_of_names_that_are_not_bids(tmp_path):
    # two series in one folder: each has the sidecar of its own name
    for name, direction, readout in (("AP_dwi", "j-", 0.05), ("PA_dwi", "i", 0.07)):
        (tmp_path / f"{name}.nii.gz").write_bytes(b"")
        (tmp_path / f"{name}.json").write_text(
            f'{{"PhaseEncodingDirection": "{direction}", '
            f'"TotalReadoutTime": {readout}}}'
        )
    npt.assert_equal(sidecar_pe_axis(nifti_path=tmp_path / "AP_dwi.nii.gz"), 1)
    npt.assert_equal(sidecar_pe_axis(nifti_path=tmp_path / "PA_dwi.nii.gz"), 0)
    npt.assert_equal(_readout_time(nifti_path=tmp_path / "AP_dwi.nii.gz"), 0.05)
    npt.assert_equal(_readout_time(nifti_path=tmp_path / "PA_dwi.nii.gz"), 0.07)
    # nor the sidecar of another series of the same suffix
    npt.assert_equal(_readout_time(nifti_path=tmp_path / "XX_dwi.nii.gz"), None)
    # nor a BIDS sidecar of the suffix alone
    (tmp_path / "dwi.json").write_text('{"TotalReadoutTime": 0.09}')
    npt.assert_equal(_readout_time(nifti_path=tmp_path / "XX_dwi.nii.gz"), None)
    # a BOLD opposite the plus arm is minus, without a direction for the minus
    (tmp_path / "PA_dwi.json").write_text("{}")
    (tmp_path / "bold.json").write_text('{"PhaseEncodingDirection": "j"}')
    pair = (tmp_path / "AP_dwi.nii.gz", tmp_path / "PA_dwi.nii.gz")
    bold = tmp_path / "bold.nii.gz"
    npt.assert_equal(_bold_polarity(bold_file=bold, pair=pair, pe_axis=1), "minus")
    # a sidecar on another axis (stale, overridden by pe_axis) says nothing
    (tmp_path / "AP_dwi.json").write_text('{"PhaseEncodingDirection": "i"}')
    npt.assert_equal(_bold_polarity(bold_file=bold, pair=pair, pe_axis=1), "plus")

    # SUCORFlow refuses a BOLD file whose sidecar declares another PE axis
    mismatch_dir = tmp_path / "mismatch"
    mismatch_dir.mkdir()
    (fplus, fminus), _, _ = _sucor_pair(mismatch_dir, nvol=1)
    bold_other = mismatch_dir / "bold_other.nii.gz"
    save_nifti(bold_other, load_nifti_data(fplus), nib.load(fplus).affine)
    (mismatch_dir / "bold_other.json").write_text('{"PhaseEncodingDirection": "j"}')
    npt.assert_raises(
        ValueError,
        SUCORFlow().run,
        str(fplus),
        str(fminus),
        bold_file=str(bold_other),
        pe_axis=0,
    )


def test_sucor_flow_fmri_rescales_by_readout(tmp_path):
    (fplus, fminus), _, affine = _sucor_pair(
        tmp_path, nvol=1, sidecars={"plus": 0.1, "minus": 0.1}
    )
    bold = load_nifti_data(fplus)[..., 0][..., None] * np.ones(3)
    fbold = tmp_path / "bold.nii.gz"
    save_nifti(fbold, bold.astype(np.float32), affine)
    (tmp_path / "bold.json").write_text('{"TotalReadoutTime": 0.05}')

    outs = {}
    for scaled in (False, True):
        flow = SUCORFlow()
        flow._force_overwrite = True
        d = tmp_path / str(scaled)
        kwargs = {} if scaled else {"estimate_readout": 1.0, "apply_readout": 1.0}
        flow.run(
            str(fplus),
            str(fminus),
            bold_file=str(fbold),
            pe_axis=0,
            skip_refine=True,
            out_dir=d,
            **kwargs,
        )
        out = flow.last_generated_outputs
        outs[scaled] = load_nifti_data(out["out_field"])
        npt.assert_equal(load_nifti_data(out["out_bold"]).shape, bold.shape)
        npt.assert_(not Path(out["out_plus"]).exists())
    # the saved field is the one applied to the BOLD series: halved except on
    # the few PE lines where the fold projection (which comes after rescaling)
    # changed the unscaled field
    halved = np.isclose(outs[True], 0.5 * outs[False], rtol=1e-6, atol=1e-6)
    npt.assert_(halved.mean() > 0.99)

    # the BOLD series is resampled without the Jacobian factor by default
    corrected = load_nifti_data(out["out_bold"])
    expected = apply_field(bold, outs[True], jacobian_modulation=False)
    npt.assert_allclose(corrected, expected, rtol=1e-5, atol=1e-3)
    flow = SUCORFlow()
    flow._force_overwrite = True
    flow.run(
        str(fplus),
        str(fminus),
        bold_file=str(fbold),
        bold_jacobian=True,
        pe_axis=0,
        skip_refine=True,
        out_dir=tmp_path / "jacobian",
    )
    kept = load_nifti_data(flow.last_generated_outputs["out_bold"])
    npt.assert_allclose(kept, apply_field(bold, outs[True]), rtol=1e-5, atol=1e-3)
    npt.assert_(np.abs(kept - corrected).max() > 1.0)


def test_sucor_flow_minus_bold_is_in_the_pose_of_the_minus_input(tmp_path):
    (fplus, fminus), _, affine = _sucor_pair(tmp_path, nvol=1)
    # head motion between the arms, across PE
    moved = ndimage.shift(load_nifti_data(fminus), (0, -1.5, 2.0, 0), order=1)
    save_nifti(fminus, moved.astype(np.float32), affine)
    # the BOLD polarity comes from the sidecars
    (tmp_path / "plus.json").write_text('{"PhaseEncodingDirection": "i"}')
    (tmp_path / "minus.json").write_text('{"PhaseEncodingDirection": "i-"}')
    outs = {}
    for name, bold in (("pair", {}), ("bold", {"bold_file": str(fminus)})):
        flow = SUCORFlow()
        flow._force_overwrite = True
        flow.run(
            str(fplus),
            str(fminus),
            pe_axis=0,
            bold_jacobian=True,
            skip_refine=True,
            uncertainty=True,
            out_dir=tmp_path / name,
            **bold,
        )
        outs[name] = flow.last_generated_outputs
    npt.assert_array_equal(
        load_nifti_data(outs["bold"]["out_bold"]),
        load_nifti_data(outs["pair"]["out_minus"]),
    )
    npt.assert_allclose(
        load_nifti_data(outs["bold"]["out_misfit"]),
        load_nifti_data(outs["pair"]["out_misfit"]),
        atol=1e-6,
        rtol=1e-5,
    )
    # compression maps the field that was applied, in the PE- frame
    npt.assert_allclose(
        load_nifti_data(outs["bold"]["out_compression"]),
        field_compression(load_nifti_data(outs["bold"]["out_field"]), pe_axis=0),
        atol=1e-6,
    )


def test_sucor_flow_dmri_readout_options(tmp_path):
    (fplus, fminus), _, _ = _sucor_pair(tmp_path, nvol=1)
    fields, corrected = {}, {}
    for name, kwargs in (
        ("as_is", {}),
        ("halved", {"estimate_readout": 0.1, "apply_readout": 0.05}),
        ("estimate_only", {"estimate_readout": 0.1}),
    ):
        flow = SUCORFlow()
        flow._force_overwrite = True
        flow.run(
            str(fplus),
            str(fminus),
            pe_axis=0,
            skip_refine=True,
            out_dir=tmp_path / name,
            **kwargs,
        )
        out = flow.last_generated_outputs
        fields[name] = load_nifti_data(out["out_field"])
        corrected[name] = load_nifti_data(out["out_plus"])
    # the two series are corrected with the rescaled field, which is the one
    # saved. It is half the other one except on the few PE lines where the fold
    # projection, which comes after the rescaling, changed the field.
    halved = np.isclose(fields["halved"], 0.5 * fields["as_is"], rtol=1e-6, atol=1e-6)
    npt.assert_(halved.mean() > 0.99)
    expected = apply_field(load_nifti_data(fplus), fields["halved"])
    npt.assert_allclose(corrected["halved"], expected, rtol=1e-5, atol=1e-3)
    npt.assert_(np.abs(corrected["halved"] - corrected["as_is"]).max() > 1.0)
    # the readout time of the pair alone changes nothing: the field corrects
    # the pair it is estimated from
    npt.assert_array_equal(fields["estimate_only"], fields["as_is"])
    # the readout time of the data alone gives no ratio
    npt.assert_raises(
        ValueError,
        SUCORFlow().run,
        str(fplus),
        str(fminus),
        pe_axis=0,
        apply_readout=0.05,
    )


def test_sucor_readout_scale():
    npt.assert_equal(_readout_scale(t_estimate=None, t_apply=None), 1.0)
    npt.assert_allclose(_readout_scale(t_estimate=0.05, t_apply=0.1), 2.0)
    npt.assert_raises(ValueError, _readout_scale, t_estimate=0.05, t_apply=None)
    npt.assert_raises(ValueError, _readout_scale, t_estimate=None, t_apply=0.05)
    npt.assert_raises(ValueError, _readout_scale, t_estimate=0.0, t_apply=0.05)


def test_sucor_flow_observability_and_uncertainty(tmp_path):
    (fplus, fminus), _, _ = _sucor_pair(tmp_path, nvol=1)
    flow = SUCORFlow()
    flow._force_overwrite = True
    flow.run(
        str(fplus),
        str(fminus),
        pe_axis=0,
        skip_refine=True,
        skip_align_arms=True,
        skip_harmonize_gain=True,
        uncertainty=True,
        out_dir=tmp_path / "unc",
    )
    out = flow.last_generated_outputs
    for key in ("out_compression", "out_pileup_mask", "out_misfit", "out_field_sd"):
        arr = load_nifti_data(out[key])
        npt.assert_equal(arr.shape, load_nifti_data(fplus).shape[:3])

    # Pair mode with field_scale != 1 keeps the same reference-pair misfit
    flow_scaled = SUCORFlow()
    flow_scaled._force_overwrite = True
    flow_scaled.run(
        str(fplus),
        str(fminus),
        pe_axis=0,
        skip_refine=True,
        skip_align_arms=True,
        skip_harmonize_gain=True,
        estimate_readout=0.04,
        apply_readout=0.06,
        uncertainty=True,
        out_dir=tmp_path / "unc_scaled",
    )
    out_scaled = flow_scaled.last_generated_outputs
    npt.assert_allclose(
        load_nifti_data(out_scaled["out_misfit"]),
        load_nifti_data(out["out_misfit"]),
        atol=1e-6,
        rtol=1e-4,
    )

    npt.assert_raises(
        ValueError,
        SUCORFlow().run,
        str(fplus),
        str(fminus),
        pe_axis=0,
        bold_pe_direction="invalid",
    )


def test_sucor_flow_eddy_and_validation(tmp_path):
    npt.assert_equal(SUCORFlow.get_short_name(), "sucor")

    rng = np.random.default_rng(19)
    shape = (18, 18, 14)
    base = ndimage.gaussian_filter(rng.standard_normal(shape), 2.5) + 5.0
    bvals = np.array([0.0, 0.0] + [1000.0] * 6)
    bvecs = rng.standard_normal((3, 8))
    bvecs /= np.linalg.norm(bvecs, axis=0)
    bvecs[:, :2] = 0.0
    series = np.stack(
        [base * (1.0 - 0.2 * (b > 0)) + rng.normal(0.0, 0.05, shape) for b in bvals],
        axis=-1,
    ).astype(np.float32)

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    fplus = tmp_path / "dwi_plus.nii.gz"
    fminus = tmp_path / "dwi_minus.nii.gz"
    save_nifti(fplus, series, affine)
    save_nifti(fminus, series, affine)
    # Write slightly differing sidecar readout times to cover warning branch
    (tmp_path / "dwi_plus.json").write_text('{"TotalReadoutTime": 0.05}')
    (tmp_path / "dwi_minus.json").write_text('{"TotalReadoutTime": 0.06}')

    bval_p = tmp_path / "plus.bval"
    bvec_p = tmp_path / "plus.bvec"
    bval_m = tmp_path / "minus.bval"
    bvec_m = tmp_path / "minus.bvec"
    np.savetxt(bval_p, bvals[None], fmt="%.1f")
    np.savetxt(bvec_p, bvecs, fmt="%.6f")
    np.savetxt(bval_m, bvals[None], fmt="%.1f")
    np.savetxt(bvec_m, bvecs, fmt="%.6f")

    # Validation errors for eddy options
    npt.assert_raises(
        ValueError,
        SUCORFlow().run,
        str(fplus),
        str(fminus),
        pe_axis=0,
        eddy=True,
        bold_file=str(fplus),
    )
    npt.assert_raises(
        ValueError,
        SUCORFlow().run,
        str(fplus),
        str(fminus),
        pe_axis=0,
        eddy=True,
    )
    npt.assert_raises(
        ValueError,
        SUCORFlow().run,
        str(fplus),
        str(fminus),
        pe_axis=0,
        eddy=True,
        eddy_iters=0,
        bvalues_files_plus=str(bval_p),
        bvectors_files_plus=str(bvec_p),
        bvalues_files_minus=str(bval_m),
        bvectors_files_minus=str(bvec_m),
    )

    # Full SUCORFlow eddy run (with uncertainty enabled)
    flow = SUCORFlow()
    flow._force_overwrite = True
    flow.run(
        str(fplus),
        str(fminus),
        pe_axis=0,
        skip_refine=True,
        skip_align_arms=True,
        skip_harmonize_gain=True,
        eddy=True,
        eddy_iters=1,
        num_threads=1,
        uncertainty=True,
        bvalues_files_plus=str(bval_p),
        bvectors_files_plus=str(bvec_p),
        bvalues_files_minus=str(bval_m),
        bvectors_files_minus=str(bvec_m),
        out_dir=tmp_path / "eddy_out",
    )
    out = flow.last_generated_outputs
    npt.assert_equal(load_nifti_data(out["out_plus"]).shape, series.shape)
    npt.assert_equal(load_nifti_data(out["out_minus"]).shape, series.shape)
    npt.assert_equal(np.loadtxt(out["out_bvecs_plus"]).shape, (3, 8))
    npt.assert_equal(np.loadtxt(out["out_bvecs_minus"]).shape, (3, 8))
    npt.assert_equal(np.loadtxt(out["out_bvals_plus"]).shape, (8,))
    npt.assert_equal(np.loadtxt(out["out_bvals_minus"]).shape, (8,))
    npt.assert_equal(load_nifti_data(out["out_compression"]).shape, shape)
    npt.assert_equal(load_nifti_data(out["out_field_sd"]).shape, shape)

    # Auto-discover sibling .bval/.bvec files when omitted with eddy=True
    np.savetxt(tmp_path / "dwi_plus.bval", bvals[None], fmt="%.1f")
    np.savetxt(tmp_path / "dwi_plus.bvec", bvecs, fmt="%.6f")
    np.savetxt(tmp_path / "dwi_minus.bval", bvals[None], fmt="%.1f")
    np.savetxt(tmp_path / "dwi_minus.bvec", bvecs, fmt="%.6f")
    flow_auto = SUCORFlow()
    flow_auto._force_overwrite = True
    flow_auto.run(
        str(fplus),
        str(fminus),
        pe_axis=0,
        skip_refine=True,
        skip_align_arms=True,
        skip_harmonize_gain=True,
        eddy=True,
        eddy_iters=1,
        num_threads=1,
        out_dir=tmp_path / "eddy_auto",
    )
    out_auto = flow_auto.last_generated_outputs
    npt.assert_allclose(
        load_nifti_data(out_auto["out_plus"]),
        load_nifti_data(out["out_plus"]),
        atol=1e-6,
    )
    npt.assert_allclose(
        load_nifti_data(out_auto["out_minus"]),
        load_nifti_data(out["out_minus"]),
        atol=1e-6,
    )

    # 3-D input with eddy=True raises ValueError
    f3d = tmp_path / "vol3d.nii.gz"
    save_nifti(f3d, base.astype(np.float32), affine)
    npt.assert_raises(
        ValueError,
        SUCORFlow().run,
        str(f3d),
        str(f3d),
        pe_axis=0,
        eddy=True,
        eddy_iters=1,
        num_threads=1,
        bvalues_files_plus=str(bval_p),
        bvectors_files_plus=str(bvec_p),
        bvalues_files_minus=str(bval_m),
        bvectors_files_minus=str(bvec_m),
        out_dir=tmp_path / "eddy_3d",
    )

    # Grid shape mismatch raises ValueError
    f_small = tmp_path / "small.nii.gz"
    save_nifti(f_small, base[:10, :10, :10].astype(np.float32), affine)
    npt.assert_raises(
        ValueError,
        SUCORFlow().run,
        str(f3d),
        str(f_small),
        pe_axis=0,
    )

    # handle_b0_idx edge cases (no b0s warning, out-of-range fallback)
    no_b0 = tmp_path / "no_b0.bval"
    np.savetxt(no_b0, np.array([[1000.0, 1000.0, 1000.0]]))
    npt.assert_equal(handle_b0_idx(0, no_b0), 0)
    b0_late = tmp_path / "late_b0.bval"
    np.savetxt(b0_late, np.array([[1000.0, 0.0, 1000.0]]))
    npt.assert_equal(handle_b0_idx(0, b0_late), 1)
    npt.assert_equal(handle_b0_idx(1, None), 1)


def _eddy_inputs(tmp_path):
    """A DWI series with a lone b0, its gradient files and a 1-voxel field
    along axis 0, in voxels and in mm."""
    shape = (24, 24, 16)
    bvals = np.array([0.0] + [1000.0] * 6)
    rng = np.random.default_rng(5)
    bvecs = rng.standard_normal((3, 7))
    bvecs /= np.linalg.norm(bvecs, axis=0)
    bvecs[:, 0] = 0
    affine = np.diag([1.25, 1.25, 1.25, 1.0])
    paths = {
        "dwi": tmp_path / "dwi.nii.gz",
        "bvals": tmp_path / "dwi.bval",
        "bvecs": tmp_path / "dwi.bvec",
        "field_vox": tmp_path / "field_vox.nii.gz",
        "field_mm": tmp_path / "field_mm.nii.gz",
    }
    series = _dwi_series(shape, bvals).astype(np.float32)
    save_nifti(paths["dwi"], series, affine)
    np.savetxt(paths["bvals"], bvals[None])
    np.savetxt(paths["bvecs"], bvecs)
    save_nifti(paths["field_vox"], np.ones(shape, np.float32), affine)
    save_nifti(paths["field_mm"], np.full(shape, 1.25, np.float32), affine)
    return {k: str(v) for k, v in paths.items()}, series, bvals


def test_eddy_correction_flow(tmp_path):
    paths, series, bvals = _eddy_inputs(tmp_path)
    corrected = {}
    for units in ("mm", "voxels"):
        out_dir = tmp_path / units
        flow = EddyCorrectionFlow()
        flow.run(
            paths["dwi"],
            paths["bvals"],
            paths["bvecs"],
            field_file=paths[f"field_{'mm' if units == 'mm' else 'vox'}"],
            field_units=units,
            pe_direction="i",
            eddy_iters=1,
            num_processes=1,
            out_dir=str(out_dir),
        )
        corrected[units] = load_nifti_data(out_dir / "eddy_corrected.nii.gz")

    # the field gives where each voxel is read in the raw series: the lone
    # b0, neither moved nor eddy-corrected, is the raw one shifted by a voxel
    npt.assert_allclose(
        corrected["mm"][:-1, ..., 0], series[1:, ..., 0], rtol=1e-5, atol=1e-3
    )
    npt.assert_allclose(corrected["mm"], corrected["voxels"], atol=1e-3)

    out_dir = tmp_path / "voxels"
    npt.assert_equal(np.loadtxt(out_dir / "eddy_corrected.bval"), bvals)
    npt.assert_equal(np.loadtxt(out_dir / "eddy_corrected.bvec").shape, (3, 7))
    text = (out_dir / "eddy_affine.txt").read_text()
    npt.assert_equal(text.splitlines()[0], "# Array shape: (4, 4, 7)")
    affines = load_affines(out_dir / "eddy_affine.txt")
    npt.assert_equal(affines[..., 0], np.eye(4))


def test_eddy_correction_flow_rejects_bad_inputs(tmp_path):
    paths, _, _ = _eddy_inputs(tmp_path)
    args = (paths["dwi"], paths["bvals"], paths["bvecs"])
    small = tmp_path / "small_field.nii.gz"
    save_nifti(small, np.zeros((4, 4, 4), np.float32), np.eye(4))
    for kwargs in (
        # no sidecar and no phase dimension in the header
        {},
        {"pe_direction": "i", "field_file": str(small)},
        {"pe_direction": "i", "field_file": paths["field_mm"], "field_units": "cm"},
    ):
        npt.assert_raises(
            ValueError, EddyCorrectionFlow().run, *args, out_dir=str(tmp_path), **kwargs
        )


def test_save_load_affines_round_trip(tmp_path):
    rng = np.random.default_rng(1234)
    affines = np.repeat(np.eye(4)[..., None], 3, axis=-1)
    affines[:3, :, :] += rng.uniform(-5, 5, size=(3, 4, 3)).round(6)
    fname = tmp_path / "affines.txt"
    save_affines(fname, affines)

    lines = fname.read_text().splitlines()
    npt.assert_equal(lines[0], "# Array shape: (4, 4, 3)")
    npt.assert_equal(lines.count("# New slice"), 4)
    npt.assert_allclose(load_affines(fname), affines, atol=1e-6)
    npt.assert_equal(load_affines(str(fname)).shape, (4, 4, 3))
