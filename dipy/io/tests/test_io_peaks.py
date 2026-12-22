from pathlib import Path

import h5py
import numpy as np
import numpy.testing as npt

from dipy.core.gradients import gradient_table
from dipy.core.subdivide_octahedron import create_unit_sphere
from dipy.data import default_sphere, get_fnames
from dipy.direction.peaks import PeaksAndMetrics
from dipy.io.image import load_nifti
from dipy.io.peaks import (
    load_pam,
    niftis_to_pam,
    pam_to_niftis,
    save_pam,
    tensor_to_pam,
)
import dipy.reconst.dti as dti
from dipy.testing.decorators import set_random_number_generator


def generate_default_pam(rng):
    pam = PeaksAndMetrics()
    pam.affine = np.eye(4)
    pam.peak_dirs = rng.random((10, 10, 10, 5, 3))
    pam.peak_values = np.zeros((10, 10, 10, 5))
    pam.peak_indices = np.zeros((10, 10, 10, 5))
    pam.shm_coeff = np.zeros((10, 10, 10, 45))
    pam.sphere = default_sphere
    pam.B = np.zeros((45, default_sphere.vertices.shape[0]))
    pam.total_weight = 0.5
    pam.ang_thr = 60
    pam.gfa = np.zeros((10, 10, 10))
    pam.qa = np.zeros((10, 10, 10, 5))
    pam.odf = np.zeros((10, 10, 10, default_sphere.vertices.shape[0]))
    return pam


@set_random_number_generator()
def test_io_peaks(tmp_path, rng=None):
    fname = tmp_path / "test.pam5"

    pam = generate_default_pam(rng)
    save_pam(fname, pam)
    pam2 = load_pam(fname, verbose=False)
    npt.assert_array_equal(pam.peak_dirs, pam2.peak_dirs)

    pam2.affine = None

    fname2 = tmp_path / "test2.pam5"
    save_pam(fname2, pam2, affine=np.eye(4))
    pam2_res = load_pam(fname2, verbose=True)
    npt.assert_array_equal(pam.peak_dirs, pam2_res.peak_dirs)

    pam3 = load_pam(fname2, verbose=False)

    for attr in [
        "peak_dirs",
        "peak_values",
        "peak_indices",
        "gfa",
        "qa",
        "shm_coeff",
        "B",
        "odf",
    ]:
        npt.assert_array_equal(getattr(pam3, attr), getattr(pam, attr))

    npt.assert_equal(pam3.total_weight, pam.total_weight)
    npt.assert_equal(pam3.ang_thr, pam.ang_thr)
    npt.assert_array_almost_equal(pam3.sphere.vertices, pam.sphere.vertices)

    fname3 = tmp_path / "test3.pam5"
    pam4 = PeaksAndMetrics()
    npt.assert_raises((ValueError, AttributeError), save_pam, fname3, pam4)

    fname4 = tmp_path / "test4.pam5"
    del pam.affine
    save_pam(fname4, pam, affine=None)

    fname5 = tmp_path / "test5.pkm"
    npt.assert_raises(IOError, save_pam, fname5, pam)

    pam.affine = np.eye(4)
    fname6 = tmp_path / "test6.pam5"
    save_pam(fname6, pam, verbose=True)

    del pam.shm_coeff
    save_pam(tmp_path / fname6, pam, verbose=False)

    pam.shm_coeff = np.zeros((10, 10, 10, 45))
    del pam.odf
    save_pam(fname6, pam)
    pam_tmp = load_pam(fname6, verbose=True)
    npt.assert_equal(pam_tmp.odf, None)

    fname7 = tmp_path / "test7.paw"
    npt.assert_raises(OSError, load_pam, fname7)

    del pam.shm_coeff
    save_pam(fname6, pam, verbose=True)

    fname_shm = tmp_path / "shm.nii.gz"
    fname_dirs = tmp_path / "peaks_dirs.nii.gz"
    fname_values = tmp_path / "peaks_values.nii.gz"
    fname_indices = tmp_path / "peaks_indices.nii.gz"
    fname_gfa = tmp_path / "gfa.nii.gz"
    fname_sphere = tmp_path / "sphere.txt"
    fname_b = tmp_path / "B.nii.gz"
    fname_qa = tmp_path / "qa.nii.gz"

    pam.shm_coeff = np.ones((10, 10, 10, 45))
    pam_to_niftis(
        pam,
        fname_shm=fname_shm,
        fname_peaks_dir=fname_dirs,
        fname_peaks_values=fname_values,
        fname_peaks_indices=fname_indices,
        fname_gfa=fname_gfa,
        fname_sphere=fname_sphere,
        fname_b=fname_b,
        fname_qa=fname_qa,
        reshape_dirs=False,
    )

    for name in [
        "shm.nii.gz",
        "peaks_dirs.nii.gz",
        "peaks_values.nii.gz",
        "gfa.nii.gz",
        "peaks_indices.nii.gz",
        "shm.nii.gz",
    ]:
        npt.assert_(
            Path(tmp_path / name).is_file(),
            f"{tmp_path / name} file does not exist",
        )


@set_random_number_generator()
def test_io_save_pam_error(tmp_path, rng=None):
    fname = "test.pam5"

    pam = PeaksAndMetrics()

    npt.assert_raises(IOError, save_pam, tmp_path / "test.pam", pam)
    npt.assert_raises((ValueError, AttributeError), save_pam, tmp_path / fname, pam)

    pam.affine = np.eye(4)
    pam.peak_dirs = rng.random((10, 10, 10, 5, 3))
    pam.peak_values = np.zeros((10, 10, 10, 5))
    pam.peak_indices = np.zeros((10, 10, 10, 5))
    pam.shm_coeff = np.zeros((10, 10, 10, 45))
    pam.sphere = default_sphere
    pam.B = np.zeros((45, default_sphere.vertices.shape[0]))
    pam.total_weight = 0.5
    pam.ang_thr = 60
    pam.gfa = np.zeros((10, 10, 10))
    pam.qa = np.zeros((10, 10, 10, 5))
    pam.odf = np.zeros((10, 10, 10, default_sphere.vertices.shape[0]))


def test_io_peaks_sh_basis(tmp_path):
    pam = niftis_to_pam(
        affine=np.eye(4),
        peak_dirs=np.zeros((2, 2, 2, 5, 3)),
        peak_values=np.zeros((2, 2, 2, 5)),
        peak_indices=np.zeros((2, 2, 2, 5)),
        shm_coeff=np.zeros((2, 2, 2, 15)),
        sh_basis="tournier19",
        sphere=default_sphere,
        B=np.zeros((15, default_sphere.vertices.shape[0])),
        total_weight=0.5,
        ang_thr=60,
        gfa=np.zeros((2, 2, 2)),
        qa=np.zeros((2, 2, 2, 5)),
    )
    npt.assert_equal(pam.sh_basis, "tournier19")
    save_pam(tmp_path / "with_basis.pam5", pam)
    npt.assert_equal(load_pam(tmp_path / "with_basis.pam5").sh_basis, "tournier19")

    pam.sh_basis = None
    save_pam(tmp_path / "default_basis.pam5", pam)
    npt.assert_equal(
        load_pam(tmp_path / "default_basis.pam5").sh_basis, "descoteaux07_legacy"
    )

    pam.shm_coeff = None
    pam.sh_basis = "tournier19"
    save_pam(tmp_path / "no_sh.pam5", pam)
    loaded = load_pam(tmp_path / "no_sh.pam5")
    npt.assert_equal(loaded.shm_coeff, None)
    npt.assert_equal(loaded.sh_basis, None)


@set_random_number_generator()
def test_io_peaks_version(tmp_path, rng=None):
    fname = tmp_path / "test.pam5"
    pam = generate_default_pam(rng)
    save_pam(fname, pam)
    with h5py.File(fname, "r+") as f:
        npt.assert_equal(f.attrs["version"], "0.0.2")
        f.attrs["version"] = "0.0.1"
        del f["pam"]["sh_basis"]

    loaded = load_pam(fname)
    npt.assert_array_equal(loaded.peak_dirs, pam.peak_dirs)
    npt.assert_equal(loaded.sh_basis, None)

    with h5py.File(fname, "r+") as f:
        f.attrs["version"] = "0.0.3"
    npt.assert_raises(OSError, load_pam, fname)


def test_io_niftis_to_pam(tmp_path):
    pam = niftis_to_pam(
        affine=np.eye(4),
        peak_dirs=np.random.rand(10, 10, 10, 5, 3),
        peak_values=np.zeros((10, 10, 10, 5)),
        peak_indices=np.zeros((10, 10, 10, 5)),
        shm_coeff=np.zeros((10, 10, 10, 45)),
        sh_basis="descoteaux07_legacy",
        sphere=default_sphere,
        gfa=np.zeros((10, 10, 10)),
        B=np.zeros((45, default_sphere.vertices.shape[0])),
        qa=np.zeros((10, 10, 10, 5)),
        odf=np.zeros((10, 10, 10, default_sphere.vertices.shape[0])),
        total_weight=0.5,
        ang_thr=60,
        pam_file=tmp_path / "test15.pam5",
    )

    npt.assert_equal(pam.peak_dirs.shape, (10, 10, 10, 5, 3))
    npt.assert_(Path(tmp_path / "test15.pam5").is_file())


def test_tensor_to_pam(tmp_path):
    fdata, fbval, fbvec = get_fnames(name="small_25")
    gtab = gradient_table(fbval, bvecs=fbvec)
    data, affine = load_nifti(fdata)
    dm = dti.TensorModel(gtab)
    df = dm.fit(data)
    df.evals[0, 0, 0] = np.array([0, 0, 0])
    sphere = create_unit_sphere(recursion_level=4)
    odf = df.odf(sphere)

    fname = "test_tt.pam5"
    pam = tensor_to_pam(
        evals=df.evals,
        evecs=df.evecs,
        affine=affine,
        sphere=sphere,
        odf=odf,
        pam_file=tmp_path / fname,
    )
    npt.assert_(Path(tmp_path / fname).is_file())
    save_pam(tmp_path / "test_tt_2.pam5", pam)
    pam2 = load_pam(tmp_path / "test_tt_2.pam5")

    npt.assert_array_equal(pam.peak_values, pam2.peak_values)
    npt.assert_array_equal(pam.peak_dirs, pam2.peak_dirs)
    npt.assert_array_almost_equal(pam.peak_indices, pam2.peak_indices)
    del pam


def test_tensor_to_pam_sh_basis(tmp_path):
    pam = tensor_to_pam(
        evals=np.ones((2, 2, 2, 3)),
        evecs=np.tile(np.eye(3), (2, 2, 2, 1, 1)),
        affine=np.eye(4),
        shm_coeff=np.zeros((2, 2, 2, 15)),
        sh_basis="tournier07",
        sphere=default_sphere,
        total_weight=0.5,
        ang_thr=60,
        gfa=np.zeros((2, 2, 2)),
        qa=np.zeros((2, 2, 2, 3)),
        B=np.zeros((15, default_sphere.vertices.shape[0])),
        pam_file=tmp_path / "tt_basis.pam5",
    )
    npt.assert_equal(pam.sh_basis, "tournier07")
    npt.assert_equal(load_pam(tmp_path / "tt_basis.pam5").sh_basis, "tournier07")
