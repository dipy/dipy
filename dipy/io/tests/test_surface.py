import itertools
from urllib.error import HTTPError, URLError

import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest

from dipy.data import get_fnames
from dipy.io.surface import load_surface, save_surface
from dipy.io.utils import Origin, Space
from dipy.utils.optpkg import optional_package

_, have_polyxios, _ = optional_package("polyxios", min_version="0.2.0")

FOLDERS_GII = ["ascii", "base64", "gzip_base64"]
FILENAMES_GII = ["pial.L.surf.gii", "smoothwm.L.surf.gii"]

FOLDERS = ["big_affine_freesurfer", "small_affine_freesurfer"]
HEMISPHERES = ["lh", "rh"]
TYPES = ["pial", "smoothwm", "orig"]

SPACES = [Space.RASMM, Space.LPSMM, Space.VOXMM, Space.VOX]
ORIGINS = [Origin.NIFTI, Origin.TRACKVIS]

pytestmark = pytest.mark.network


def setup_module():
    global FILEPATH_DIX, POINTS_DATA, STREAMLINES_DATA
    try:
        FILEPATH_DIX = get_fnames(name="real_data_io")
    except (HTTPError, URLError) as e:
        FILEPATH_DIX, POINTS_DATA, STREAMLINES_DATA = None, None, None
        error_msg = f'"Tests Data failed to download." Reason: {e}'
        pytest.skip(error_msg, allow_module_level=True)
        return


@pytest.mark.skipif(not have_polyxios, reason="Requires polyxios")
def test_pial_load_save(tmp_path):
    data_raw = nib.freesurfer.read_geometry(FILEPATH_DIX["naf_lh.pial"])

    sfs = load_surface(
        FILEPATH_DIX["naf_lh.pial"], FILEPATH_DIX["naf_mni_masked.nii.gz"]
    )

    # Change the space/origin, should not affect the saved pial
    sfs.to_vox()
    sfs.to_corner()

    save_surface(sfs, tmp_path / "lh.pial", ref_pial=FILEPATH_DIX["naf_lh.pial"])
    data_save = nib.freesurfer.read_geometry(tmp_path / "lh.pial")
    npt.assert_almost_equal(data_raw[0], data_save[0], decimal=5)


@pytest.mark.skipif(not have_polyxios, reason="Requires polyxios")
@pytest.mark.parametrize("space,origin", list(itertools.product(SPACES, ORIGINS)))
def test_vtk_matching_space(tmp_path, space, origin):
    sfs = load_surface(
        FILEPATH_DIX["naf_lh.pial"], FILEPATH_DIX["naf_mni_masked.nii.gz"]
    )
    sfs.to_rasmm()
    sfs.to_center()
    ref_vertices = sfs.vertices.copy()

    save_surface(sfs, tmp_path / "tmp.vtk", to_space=space, to_origin=origin)
    sfs = load_surface(
        tmp_path / "tmp.vtk",
        FILEPATH_DIX["naf_mni_masked.nii.gz"],
        from_space=space,
        from_origin=origin,
    )

    sfs.to_rasmm()
    sfs.to_center()
    save_vertices = sfs.vertices.copy()
    npt.assert_almost_equal(ref_vertices, save_vertices, decimal=5)


@pytest.mark.skipif(not have_polyxios, reason="Requires polyxios")
@pytest.mark.parametrize(
    "_type,fname,space,origin",
    list(itertools.product(FOLDERS_GII, FILENAMES_GII, SPACES, ORIGINS)),
)
def test_gifti_matching_space(tmp_path, _type, fname, space, origin):
    if _type == "gzip_base64":
        fname += ".gz"
    sfs = load_surface(FILEPATH_DIX[fname], FILEPATH_DIX["anat.nii.gz"])
    sfs.to_rasmm()
    sfs.to_center()
    ref_vertices = sfs.vertices.copy()

    save_surface(sfs, tmp_path / "tmp.gii", to_space=space, to_origin=origin)
    sfs = load_surface(
        tmp_path / "tmp.gii",
        FILEPATH_DIX["anat.nii.gz"],
        from_space=space,
        from_origin=origin,
    )

    sfs.to_rasmm()
    sfs.to_center()
    save_vertices = sfs.vertices.copy()
    npt.assert_almost_equal(ref_vertices, save_vertices, decimal=5)


@pytest.mark.skipif(not have_polyxios, reason="Requires polyxios")
@pytest.mark.parametrize(
    "dataset,hemisphere,type", list(itertools.product(FOLDERS, HEMISPHERES, TYPES))
)
def test_freesurfer_density_operation(tmp_path, dataset, hemisphere, type):
    prefix = "baf" if dataset == "big_affine_freesurfer" else "saf"
    fname = f"{prefix}_{hemisphere}.{type}"
    sfs = load_surface(FILEPATH_DIX[fname], FILEPATH_DIX[f"{prefix}_t1.nii.gz"])

    assert sfs.is_bbox_in_vox_valid()

    data = np.zeros(sfs.dimensions, dtype=np.uint32)

    sfs.to_vox()
    sfs.to_corner()

    # Compute density map in the numpy grid
    for vertex in sfs.vertices:
        coord = tuple(vertex.astype(np.int32))
        data[coord] += 1

    nib.save(
        nib.Nifti1Image(data, sfs.affine),
        tmp_path / f"{hemisphere}_{type}.nii.gz",
    )

    # Compute the barycenter of the density map and compare it to the
    # approximate barycenter
    barycenter = np.mean(np.argwhere(data), axis=0)
    if dataset == "small_affine_freesurfer":
        approx_barycenter = [141, 100, 82] if hemisphere == "lh" else [80, 101, 83]
    elif dataset == "big_affine_freesurfer":
        approx_barycenter = [139, 96, 80] if hemisphere == "lh" else [79, 97, 78]

    npt.assert_(np.linalg.norm(barycenter - approx_barycenter) < 2.0)
