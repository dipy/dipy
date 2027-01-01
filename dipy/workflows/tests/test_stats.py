#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

from dipy.data import get_fnames
from dipy.io.image import load_nifti, save_nifti
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import load_tractogram, save_tractogram
from dipy.stats.analysis import lmm_group_pvalues
from dipy.testing import assert_true
from dipy.testing.decorators import set_random_number_generator
from dipy.tracking.streamline import Streamlines
from dipy.utils.optpkg import optional_package
from dipy.workflows.stats import (
    BundleAnalysisTractometryFlow,
    BundleShapeAnalysis,
    LinearMixedModelsFlow,
    SNRinCCFlow,
    buan_bundle_profiles,
)

pd, have_pandas, _ = optional_package("pandas")
_, have_tables, _ = optional_package("tables")
_, have_matplotlib, _ = optional_package("matplotlib")


def test_stats(tmp_path):
    data_path, bval_path, bvec_path = get_fnames(name="small_101D")
    volume, affine = load_nifti(data_path)
    mask = np.ones_like(volume[:, :, :, 0], dtype=np.uint8)
    mask_path = tmp_path / "tmp_mask.nii.gz"
    save_nifti(mask_path, mask, affine)

    snr_flow = SNRinCCFlow(force=True)
    args = [data_path, bval_path, bvec_path, mask_path]
    snr_flow.run(*args, out_dir=tmp_path)

    assert_true((tmp_path / "product.json").exists())
    assert_true(os.stat(tmp_path / "product.json").st_size != 0)
    assert_true((tmp_path / "cc.nii.gz").exists())
    assert_true(os.stat(tmp_path / "cc.nii.gz").st_size != 0)
    assert_true((tmp_path / "mask_noise.nii.gz").exists())
    assert_true(os.stat(tmp_path / "mask_noise.nii.gz").st_size != 0)

    snr_flow._force_overwrite = True
    snr_flow.run(*args, out_dir=tmp_path)
    assert_true((tmp_path / "product.json").exists())
    assert_true(os.stat(tmp_path / "product.json").st_size != 0)
    assert_true((tmp_path / "cc.nii.gz").exists())
    assert_true(os.stat(tmp_path / "cc.nii.gz").st_size != 0)
    assert_true((tmp_path / "mask_noise.nii.gz").exists())
    assert_true(os.stat(tmp_path / "mask_noise.nii.gz").st_size != 0)

    snr_flow._force_overwrite = True
    snr_flow.run(*args, bbox_threshold=(0.5, 1, 0, 0.15, 0, 0.2), out_dir=tmp_path)
    assert_true((tmp_path / "product.json").exists())
    assert_true(os.stat(tmp_path / "product.json").st_size != 0)
    assert_true((tmp_path / "cc.nii.gz").exists())
    assert_true(os.stat(tmp_path / "cc.nii.gz").st_size != 0)
    assert_true((tmp_path / "mask_noise.nii.gz").exists())
    assert_true(os.stat(tmp_path / "mask_noise.nii.gz").st_size != 0)


@pytest.mark.skipif(
    not have_pandas or not have_tables or not have_matplotlib,
    reason="Requires Pandas, PyTables and matplotlib",
)
@set_random_number_generator()
def test_buan_bundle_profiles(tmp_path, rng=None):
    data_path = get_fnames(name="fornix")
    fornix = load_tractogram(data_path, "same", bbox_valid_check=False).streamlines

    f = Streamlines(fornix)

    mb = tmp_path / "model_bundles"

    os.mkdir(mb)

    sft = StatefulTractogram(f, data_path, Space.RASMM)
    save_tractogram(sft, Path(mb) / "temp.trk", bbox_valid_check=False)

    rb = tmp_path / "rec_bundles"
    os.mkdir(rb)

    sft = StatefulTractogram(f, data_path, Space.RASMM)
    save_tractogram(sft, Path(rb) / "temp.trk", bbox_valid_check=False)

    ob = tmp_path / "org_bundles"
    os.mkdir(ob)

    sft = StatefulTractogram(f, data_path, Space.RASMM)
    save_tractogram(sft, Path(ob) / "temp.trk", bbox_valid_check=False)

    dt = tmp_path / "anatomical_measures"
    os.mkdir(dt)

    fa = rng.random((255, 255, 255))

    save_nifti(Path(dt) / "fa.nii.gz", fa, affine=np.eye(4))

    out_dir = tmp_path / "output"
    os.mkdir(out_dir)

    buan_bundle_profiles(
        mb,
        rb,
        ob,
        dt,
        group_id=1,
        subject="10001",
        no_disks=100,
        out_dir=out_dir,
    )

    assert_true((out_dir / "temp_fa.h5").exists())


@pytest.mark.skipif(
    not have_pandas or not have_tables or not have_matplotlib,
    reason="Requires Pandas, PyTables and matplotlib",
)
@set_random_number_generator()
def test_bundle_analysis_tractometry_flow(tmp_path, rng=None):
    data_path = get_fnames(name="fornix")
    fornix = load_tractogram(data_path, "same", bbox_valid_check=False).streamlines

    f = Streamlines(fornix)

    mb = tmp_path / "model_bundles"
    sub = tmp_path / "subjects"

    os.mkdir(mb)
    sft = StatefulTractogram(f, data_path, Space.RASMM)
    save_tractogram(sft, Path(mb) / "temp.trk", bbox_valid_check=False)

    os.mkdir(sub)

    os.mkdir(Path(sub) / "patient")

    os.mkdir(Path(sub) / "control")

    p = sub / "patient" / "10001"
    os.mkdir(p)

    c = sub / "control" / "20002"
    os.mkdir(c)

    for pre in [p, c]:
        os.mkdir(Path(pre) / "rec_bundles")

        sft = StatefulTractogram(f, data_path, Space.RASMM)
        save_tractogram(
            sft,
            Path(pre) / "rec_bundles" / "temp.trk",
            bbox_valid_check=False,
        )
        os.mkdir(Path(pre) / "org_bundles")

        sft = StatefulTractogram(f, data_path, Space.RASMM)
        save_tractogram(
            sft,
            Path(pre) / "org_bundles" / "temp.trk",
            bbox_valid_check=False,
        )
        os.mkdir(Path(pre) / "anatomical_measures")

        fa = rng.random((255, 255, 255))

        save_nifti(
            Path(pre) / "anatomical_measures" / "fa.nii.gz",
            fa,
            affine=np.eye(4),
        )

    out_dir = tmp_path / "output"
    os.mkdir(out_dir)

    ba_flow = BundleAnalysisTractometryFlow()

    ba_flow.run(mb, sub, out_dir=out_dir)

    assert_true(Path(Path(out_dir) / "temp_fa.h5").exists())

    dft = pd.read_hdf(Path(out_dir) / "temp_fa.h5")

    # assert_true(dft.bundle.unique() == "temp")

    assert_true(set(dft.subject.unique()) == {"10001", "20002"})


@pytest.mark.skipif(
    not have_pandas or not have_tables or not have_matplotlib,
    reason="Requires Pandas, PyTables and matplotlib",
)
def test_linear_mixed_models_flow(tmp_path):
    out_dir = tmp_path / "output"
    os.mkdir(out_dir)

    rng = np.random.default_rng(0)
    subject = np.repeat(np.arange(8), 50)
    group = (subject >= 4).astype(int)
    disk = np.tile(np.arange(1, 6), 80)
    fa = 0.5 + 0.1 * group + rng.normal(scale=0.03, size=8)[subject]
    fa += rng.normal(scale=0.05, size=fa.size)
    df = pd.DataFrame(
        {"disk": disk, "fa": fa, "subject": subject.astype(str), "group": group}
    )
    store = pd.HDFStore(Path(out_dir) / "temp_fa.h5")
    store.append("fa", df, data_columns=True)
    store.close()

    lmm_flow = LinearMixedModelsFlow()

    out_dir2 = tmp_path / "output2"
    os.mkdir(out_dir2)

    input_path = Path(out_dir) / "*"

    lmm_flow.run(input_path, no_disks=5, out_dir=out_dir2)

    pvalues = np.load(Path(out_dir2) / "temp_fa_pvalues.npy")
    expected = lmm_group_pvalues(fa, group, subject, disk - 1, n_segments=5)
    npt.assert_allclose(pvalues, expected)
    assert np.all((pvalues > 0) & (pvalues < 0.05))
    npt.assert_allclose(
        np.load(Path(out_dir2) / "temp_fa_pvalues_log.npy"), -np.log10(pvalues)
    )
    assert_true(Path(Path(out_dir2) / "temp_fa.png").exists())

    # test error
    d2 = {
        "disk": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5] * 1,
        "fa": [0.21, 0.234, 0.44, 0.44, 0.5, 0.23, 0.55, 0.34, 0.76, 0.34] * 1,
        "subject": [
            "10001",
            "10001",
            "10001",
            "10001",
            "10001",
            "20002",
            "20002",
            "20002",
            "20002",
            "20002",
        ]
        * 1,
        "group": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1] * 1,
    }

    df = pd.DataFrame(data=d2)

    out_dir3 = tmp_path / "output3"
    os.mkdir(out_dir3)

    store = pd.HDFStore(Path(out_dir3) / "temp_fa.h5")
    store.append("fa", df, data_columns=True)
    store.close()

    out_dir4 = tmp_path / "output4"
    os.mkdir(out_dir4)

    input_path = Path(out_dir3) / "f*"
    # OS error raised if path is wrong or file does not exist
    npt.assert_raises(OSError, lmm_flow.run, input_path, no_disks=5, out_dir=out_dir4)

    input_path = Path(out_dir3) / "*"
    # value error raised if length of data frame is less than 100
    npt.assert_raises(
        ValueError, lmm_flow.run, input_path, no_disks=5, out_dir=out_dir4
    )


@set_random_number_generator()
def test_bundle_analysis_tractometry_flow_single_subject(tmp_path, rng=None):
    data_path = get_fnames(name="fornix")
    fornix = load_tractogram(data_path, "same", bbox_valid_check=False).streamlines

    f = Streamlines(fornix)

    mb = tmp_path / "model_bundles"
    os.mkdir(mb)
    sft = StatefulTractogram(f, data_path, Space.RASMM)
    save_tractogram(sft, Path(mb) / "temp.trk", bbox_valid_check=False)

    # Single-subject directory directly contains rec_bundles/, org_bundles/,
    # and anatomical_measures/ (no patient/control subdirs)
    single_sub = tmp_path / "10001"
    os.mkdir(single_sub)

    os.mkdir(single_sub / "rec_bundles")
    sft = StatefulTractogram(f, data_path, Space.RASMM)
    save_tractogram(
        sft, single_sub / "rec_bundles" / "temp.trk", bbox_valid_check=False
    )

    os.mkdir(single_sub / "org_bundles")
    sft = StatefulTractogram(f, data_path, Space.RASMM)
    save_tractogram(
        sft, single_sub / "org_bundles" / "temp.trk", bbox_valid_check=False
    )

    os.mkdir(single_sub / "anatomical_measures")
    fa = rng.random((40, 40, 40))
    save_nifti(
        single_sub / "anatomical_measures" / "fa.nii.gz",
        fa,
        affine=np.eye(4),
    )

    out_dir = tmp_path / "output"
    os.mkdir(out_dir)

    ba_flow = BundleAnalysisTractometryFlow()
    ba_flow.run(mb, single_sub, out_dir=out_dir)

    assert_true(Path(out_dir / "temp_fa_profile.npy").exists())

    for name in ("md", "rd"):
        save_nifti(
            single_sub / "anatomical_measures" / f"{name}.nii.gz",
            fa,
            affine=np.eye(4),
        )
    picked = tmp_path / "picked"
    BundleAnalysisTractometryFlow().run(
        mb, single_sub, metric_names=["fa", "md"], out_dir=picked
    )
    npt.assert_equal(
        sorted(f.name for f in picked.glob("*.npy")),
        ["temp_fa_profile.npy", "temp_md_profile.npy"],
    )
    with pytest.raises(SystemExit):
        BundleAnalysisTractometryFlow().run(
            mb, single_sub, metric_names=["s0"], out_dir=tmp_path / "missing"
        )


@pytest.mark.skipif(
    not have_pandas or not have_tables or not have_matplotlib,
    reason="Requires Pandas, PyTables and matplotlib",
)
@set_random_number_generator()
def test_bundle_shape_analysis_flow(tmp_path, rng=None):
    data_path = get_fnames(name="fornix")
    fornix = load_tractogram(data_path, "same", bbox_valid_check=False).streamlines

    f = Streamlines(fornix)

    mb = tmp_path / "model_bundles"
    sub = tmp_path / "subjects"

    os.mkdir(mb)
    sft = StatefulTractogram(f, data_path, Space.RASMM)
    save_tractogram(sft, Path(mb) / "temp.trk", bbox_valid_check=False)

    os.mkdir(sub)

    os.mkdir(sub / "patient")

    os.mkdir(sub / "control")

    p = sub / "patient" / "10001"
    os.mkdir(p)

    c = sub / "control" / "20002"
    os.mkdir(c)

    for pre in [p, c]:
        os.mkdir(Path(pre) / "rec_bundles")

        sft = StatefulTractogram(f, data_path, Space.RASMM)
        save_tractogram(
            sft,
            Path(pre) / "rec_bundles" / "temp.trk",
            bbox_valid_check=False,
        )
        os.mkdir(Path(pre) / "org_bundles")

        sft = StatefulTractogram(f, data_path, Space.RASMM)
        save_tractogram(
            sft,
            Path(pre) / "org_bundles" / "temp.trk",
            bbox_valid_check=False,
        )
        os.mkdir(Path(pre) / "anatomical_measures")

        fa = rng.random((255, 255, 255))

        save_nifti(
            Path(pre) / "anatomical_measures" / "fa.nii.gz",
            fa,
            affine=np.eye(4),
        )

    out_dir = tmp_path / "output"
    os.mkdir(out_dir)

    sm_flow = BundleShapeAnalysis()

    sm_flow.run(sub, out_dir=out_dir)

    assert_true(Path(Path(out_dir) / "temp.npy").exists())
    ba_matrix = np.load(Path(out_dir) / "temp.npy")
    npt.assert_equal(ba_matrix.shape, (2, 2))
    npt.assert_array_equal(ba_matrix, ba_matrix.T)
    npt.assert_array_equal(np.diag(ba_matrix), [1.0, 1.0])
