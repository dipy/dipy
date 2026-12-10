import contextlib
import importlib
from inspect import getmembers, isfunction
import logging
from pathlib import Path
import shutil
import sys
from tempfile import mkstemp

import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest

from dipy.core.geometry import euler_matrix
import dipy.core.gradients as grad
from dipy.data import default_sphere, get_fnames
from dipy.data.fetcher import dipy_home
from dipy.direction.peaks import PeaksAndMetrics
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti, save_nifti
from dipy.io.peaks import load_pam, save_pam
from dipy.io.streamline import load_tractogram
from dipy.io.utils import nifti1_symmat
from dipy.reconst import dti, utils as reconst_utils
from dipy.reconst.shm import convert_sh_descoteaux_tournier
from dipy.testing import assert_true, assert_warns
from dipy.utils.deprecator import ArgsDeprecationWarning
from dipy.utils.optpkg import optional_package
from dipy.utils.tripwire import TripWireError
from dipy.workflows.base import _strip_rst_markup, format_key_value_table
from dipy.workflows.io import (
    ConcatenateTractogramFlow,
    ConvertSHFlow,
    ConvertTensorsFlow,
    ConvertTractogramFlow,
    ExtractB0Flow,
    ExtractShellFlow,
    ExtractVolumeFlow,
    FetchFlow,
    IoInfoFlow,
    MathFlow,
    NiftisToPamFlow,
    PamToNiftisFlow,
    SplitFlow,
    TensorToPamFlow,
    format_data_names_table,
)

ne, have_ne, _ = optional_package("numexpr")
_, have_polyxios, _ = optional_package("polyxios", min_version="0.2.0")

fname_log = mkstemp()[1]

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(message)s",
    filename=fname_log,
    filemode="w",
)

is_big_endian = "big" in sys.byteorder.lower()


OBLIQUE_LAS = euler_matrix(0.3, -0.2, 0.1) @ np.diag([-2.0, 2.0, 2.0, 1.0])


def test_io_info(tmp_path, caplog):
    fimg, fbvals, fbvecs = get_fnames(name="small_101D")
    io_info_flow = IoInfoFlow()
    io_info_flow.run([fimg, fbvals, fbvecs])

    fimg, fbvals, fbvecs = get_fnames(name="small_25")
    io_info_flow = IoInfoFlow()
    io_info_flow.run([fimg, fbvals, fbvecs])
    io_info_flow.run([fimg, fbvals, fbvecs], b0_threshold=20, bvecs_tol=0.001)

    filepath_dix, _, _ = get_fnames(name="gold_standard_io")
    if not is_big_endian:
        io_info_flow = IoInfoFlow()
        io_info_flow.run(str(filepath_dix["gs_streamlines.trx"]))

    io_info_flow = IoInfoFlow()
    io_info_flow.run(str(filepath_dix["gs_streamlines.trk"]))

    io_info_flow = IoInfoFlow()
    npt.assert_raises(
        SystemExit, io_info_flow.run, str(filepath_dix["gs_streamlines.tck"])
    )

    io_info_flow = IoInfoFlow()
    npt.assert_raises(OSError, io_info_flow.run, "fake.vtk")

    io_info_flow = IoInfoFlow()
    npt.assert_raises(OSError, io_info_flow.run, "fake.vtk")

    io_info_flow = IoInfoFlow()
    io_info_flow.run(
        str(filepath_dix["gs_streamlines.tck"]),
        reference=str(filepath_dix["gs_volume.nii"]),
    )

    pam = generate_random_pam()
    pam_fname = tmp_path / "test_info.pam5"
    save_pam(pam_fname, pam)
    io_info_flow = IoInfoFlow()
    with caplog.at_level(logging.INFO, logger="dipy"):
        io_info_flow.run(pam_fname)

    npt.assert_equal("PAM5 version" in caplog.text, True)
    npt.assert_equal("Volume dimensions" in caplog.text, True)
    npt.assert_equal("Peaks per voxel" in caplog.text, True)
    npt.assert_equal("Affine matrix" in caplog.text, True)

    with open(fname_log) as file:
        lines = file.readlines()
        try:
            npt.assert_equal(lines[-3], "INFO Total number of unit bvectors 25\n")
        except IndexError:  # logging maybe disabled in IDE setting
            pass


def test_io_info_pam_missing_fields(tmp_path, caplog):
    pam = PeaksAndMetrics()
    pam.peak_dirs = np.zeros((5, 5, 5, 3, 3))
    pam.peak_values = np.zeros((5, 5, 5, 3))
    pam.peak_indices = np.zeros((5, 5, 5, 3))
    pam.sphere = default_sphere
    # save_pam wraps these in np.array(...) so they cannot be None on disk
    pam.total_weight = 0.0
    pam.ang_thr = 0.0
    # All of these will be omitted from the PAM5 file and reload as None
    pam.affine = None
    pam.shm_coeff = None
    pam.B = None
    pam.gfa = None
    pam.qa = None
    pam.odf = None

    pam_fname = tmp_path / "minimal.pam5"
    save_pam(pam_fname, pam)
    io_info_flow = IoInfoFlow()
    with caplog.at_level(logging.INFO, logger="dipy"):
        io_info_flow.run(pam_fname)

    lines = caplog.text.splitlines()
    for label in [
        "Voxel size",
        "Voxel order",
        "SH coefficients shape",
        "SH order",
        "B matrix shape",
        "GFA shape",
        "QA shape",
        "ODF shape",
        "Affine matrix",
    ]:
        matching = [line for line in lines if label in line and "Not available" in line]
        npt.assert_equal(len(matching) > 0, True)


@pytest.mark.parametrize("channels", ["RGB", "RGBA"])
def test_io_info_rgb(tmp_path, caplog, channels):
    red = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    rgb_data = np.empty((2, 3, 4, len(channels)), dtype=np.uint8)
    rgb_data[..., 0] = red
    rgb_data[..., 1] = 50
    rgb_data[..., 2] = 100
    fname = tmp_path / "color.nii.gz"
    color_dtype = np.dtype([(name, "uint8") for name in channels])
    if channels == "RGB":
        save_nifti(fname, rgb_data, np.eye(4), as_decfa=True)
    else:
        rgb_data[..., 3] = 200
        raw = np.empty(red.shape, dtype=color_dtype)
        for index, name in enumerate(channels):
            raw[name] = rgb_data[..., index]
        nib.save(nib.Nifti1Image(raw, np.eye(4)), fname)

    io_info_flow = IoInfoFlow()
    with caplog.at_level(logging.INFO, logger="dipy"):
        io_info_flow.run(fname)

    properties = {}
    for record in caplog.records:
        label, separator, value = record.getMessage().partition(":")
        if separator:
            properties[label.strip()] = value.strip()
    assert properties["Dimensions"] == "(2, 3, 4)"
    assert properties["Data type"] == str(color_dtype)
    encoding = "DT_RGB24" if channels == "RGB" else "DT_RGBA32"
    assert properties["Color encoding"] == f"{channels} ({encoding})"
    assert float(properties["min"]) == 0
    assert float(properties["max"]) == 23
    assert float(properties["mean"]) == 11.5
    assert float(properties["median"]) == 11.5
    assert float(properties["2nd percentile"]) == np.percentile(red, 2)
    assert float(properties["98th percentile"]) == np.percentile(red, 98)


@pytest.mark.parametrize("shape", [(2, 3, 4), (2, 3, 4, 3), (2, 3, 4, 4)])
def test_io_info_numeric_has_no_color_encoding(tmp_path, caplog, shape):
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    fname = tmp_path / "numeric.nii.gz"
    save_nifti(fname, data, np.eye(4))

    with caplog.at_level(logging.INFO, logger="dipy"):
        IoInfoFlow().run(fname)

    assert "Color encoding:" not in caplog.text
    dimensions = next(
        record.getMessage().partition(":")[2].strip()
        for record in caplog.records
        if record.getMessage().startswith("Dimensions:")
    )
    assert dimensions == str(shape)


def test_io_fetch(tmp_path):
    fetch_flow = FetchFlow()
    fetch_flow.run(["bundle_fa_hcp"])
    npt.assert_equal(Path(dipy_home / "bundle_fa_hcp").is_dir(), True)

    fetch_flow.run(["bundle_fa_hcp"], out_dir=tmp_path)
    npt.assert_equal(Path(dipy_home / "bundle_fa_hcp").is_dir(), True)


def test_io_fetch_fetcher_datanames():
    available_data = FetchFlow.get_fetcher_datanames()

    module_path = "dipy.data.fetcher"
    if module_path in sys.modules:
        fetcher_module = importlib.reload(sys.modules[module_path])
    else:
        fetcher_module = importlib.import_module(module_path)

    ignored_fetchers = ["fetch_data"]
    fetcher_list = {
        name.replace("fetch_", ""): func
        for name, func in getmembers(fetcher_module, isfunction)
        if name.lower().startswith("fetch_") and name.lower() not in ignored_fetchers
    }

    num_expected_fetch_methods = len(fetcher_list)
    npt.assert_equal(len(available_data), num_expected_fetch_methods)
    npt.assert_equal(
        all(dataset_name in available_data.keys() for dataset_name in fetcher_list),
        True,
    )


def test_io_fetch_list_outputs_table(caplog, monkeypatch):
    fetch_flow = FetchFlow()

    def _fetch_foo():
        """Foo dataset description."""

    def _fetch_bar():
        """Bar dataset description."""

    monkeypatch.setattr(
        FetchFlow,
        "get_fetcher_datanames",
        staticmethod(lambda: {"foo": _fetch_foo, "bar": _fetch_bar}),
    )

    with caplog.at_level(logging.INFO, logger="dipy"):
        fetch_flow.run(["list"])

    table_lines = [
        line for line in caplog.text.splitlines() if line.strip().startswith("|")
    ]
    npt.assert_equal(any("Dataset" in line for line in table_lines), True)
    npt.assert_equal(any("Description" in line for line in table_lines), True)
    npt.assert_equal(any("foo" in line for line in table_lines), True)
    npt.assert_equal(any("bar" in line for line in table_lines), True)
    npt.assert_equal(
        any("Foo dataset description." in line for line in table_lines), True
    )
    npt.assert_equal(
        any("Bar dataset description." in line for line in table_lines), True
    )
    npt.assert_equal("foo, bar" in caplog.text, False)


def test_format_key_value_table():
    # Basic rendering: headers and content appear in output
    table = format_key_value_table(
        {"foo": "Foo description", "bar": "x" * 200},
        key_header="Dataset",
        value_header="Description",
    )
    table_lines = table.splitlines()
    npt.assert_equal(any("Dataset" in line for line in table_lines), True)
    npt.assert_equal(any("Description" in line for line in table_lines), True)
    npt.assert_equal(any("foo" in line for line in table_lines), True)
    npt.assert_equal(any("Foo description" in line for line in table_lines), True)
    # Long value wraps across multiple lines
    npt.assert_equal(sum("x" in line for line in table_lines) > 1, True)

    # sort=True (default): rows appear in alphabetical key order
    table_sorted = format_key_value_table(
        {"zebra": "last", "apple": "first"},
        key_header="Key",
        value_header="Value",
    )
    sorted_lines = [
        line for line in table_sorted.splitlines() if "apple" in line or "zebra" in line
    ]
    npt.assert_equal(len(sorted_lines), 2)
    npt.assert_equal("apple" in sorted_lines[0], True)
    npt.assert_equal("zebra" in sorted_lines[1], True)

    # sort=False: rows appear in insertion order
    table_unsorted = format_key_value_table(
        {"zebra": "last", "apple": "first"},
        key_header="Key",
        value_header="Value",
        sort=False,
    )
    unsorted_lines = [
        line
        for line in table_unsorted.splitlines()
        if "apple" in line or "zebra" in line
    ]
    npt.assert_equal(len(unsorted_lines), 2)
    npt.assert_equal("zebra" in unsorted_lines[0], True)
    npt.assert_equal("apple" in unsorted_lines[1], True)

    # Newlines in values are preserved as separate output rows
    multiline = format_key_value_table(
        {"key": "first line\nsecond line"},
        key_header="Key",
        value_header="Value",
    )
    npt.assert_equal(any("first line" in line for line in multiline.splitlines()), True)
    npt.assert_equal(
        any("second line" in line for line in multiline.splitlines()), True
    )

    # Leading whitespace on a value line is preserved in the rendered row
    indented = format_key_value_table(
        {"key": "    indented text"},
        key_header="Key",
        value_header="Value",
    )
    npt.assert_equal(
        any("    indented text" in line for line in indented.splitlines()), True
    )


def test_strip_rst_markup():
    # Plain text passes through untouched
    npt.assert_equal(_strip_rst_markup("hello world"), "hello world")

    # RST inline roles are stripped, content preserved
    npt.assert_equal(_strip_rst_markup(":math:`x = 1`"), "x = 1")
    npt.assert_equal(_strip_rst_markup(":footcite:`Smith2020`"), "Smith2020")

    # LaTeX brace commands are stripped, content preserved
    npt.assert_equal(_strip_rst_markup(r"\text{bvec}"), "bvec")
    npt.assert_equal(_strip_rst_markup(r"\mathbf{x}"), "x")

    # Known LaTeX symbols are replaced with Unicode equivalents
    npt.assert_equal(_strip_rst_markup(r"a \pm b"), "a ± b")
    npt.assert_equal(_strip_rst_markup(r"\mu"), "μ")

    # All three rules combined in one expression
    npt.assert_equal(
        _strip_rst_markup(r":math:`norm(\text{bvec}) = 1 \pm \text{bvecs_tol}`"),
        "norm(bvec) = 1 ± bvecs_tol",
    )

    # Unknown LaTeX symbols are left as-is
    npt.assert_equal(_strip_rst_markup(r"\unknown"), r"\unknown")


def test_format_data_names_table():
    def _fetch_foo():
        """Foo dataset description."""

    def _fetch_no_doc():
        pass

    table = format_data_names_table({"foo": _fetch_foo, "no_doc": _fetch_no_doc})
    table_lines = table.splitlines()

    npt.assert_equal(any("Dataset" in line for line in table_lines), True)
    npt.assert_equal(any("Description" in line for line in table_lines), True)
    npt.assert_equal(any("foo" in line for line in table_lines), True)
    npt.assert_equal(any("no_doc" in line for line in table_lines), True)
    npt.assert_equal(
        any("Foo dataset description." in line for line in table_lines), True
    )
    npt.assert_equal(
        any("| no_doc" in line and "| -" in line for line in table_lines), True
    )


def test_split_flow(tmp_path):
    split_flow = SplitFlow()
    data_path, _, _ = get_fnames()
    volume, affine = load_nifti(data_path)
    split_flow.run(data_path, out_dir=tmp_path)
    assert_true(Path(split_flow.last_generated_outputs["out_split"]).is_file())
    split_flow._force_overwrite = True
    split_flow.run(data_path, vol_idx=0, out_dir=tmp_path)
    split_path = split_flow.last_generated_outputs["out_split"]
    assert_true(Path(split_path).is_file())
    split_data, split_affine = load_nifti(split_path)
    npt.assert_equal(split_data.shape, volume[..., 0].shape)
    npt.assert_array_almost_equal(split_affine, affine)


def _gold_standard_tractograms():
    """Two gold standard tractograms, in formats that carry their own header.

    ``.tck``, ``.fib``, ``.dpy`` and ``.vtk`` need an explicit ``reference``;
    that path is covered by ``test_concatenate_flow_reference_after_trk``.

    ``tractogram_files`` takes several inputs, so these are passed as one list
    argument. Spreading them over the signature instead would silently fill
    ``reference``, ``delete_dpv`` and ``delete_dps``.
    """
    data_path, _, _ = get_fnames(name="gold_standard_io")
    return [
        str(data_path["gs_streamlines.trk"]),
        str(data_path["gs_streamlines.trx"]),
    ]


_STREAMLINES_EACH = 13


def _written_output(flow):
    """Return the one file the flow reports, checking that it was written.

    ``extension`` is not an ``out_`` parameter any more, so a run reports
    exactly one output, and that output is the file on disk.
    """
    outputs = flow.last_generated_outputs
    npt.assert_equal(sorted(outputs), ["out_tractogram"])
    fname = Path(outputs["out_tractogram"])
    assert_true(fname.is_file(), msg=f"{fname} was reported but not written")
    return fname


def test_concatenate_flow(tmp_path):
    inputs = _gold_standard_tractograms()
    concatenate_flow = ConcatenateTractogramFlow()
    concatenate_flow.run(inputs, out_dir=tmp_path)

    fname = _written_output(concatenate_flow)
    npt.assert_equal(fname.name, "concatenated_tractogram.trx")
    npt.assert_equal(
        len(load_tractogram(fname, "same")), len(inputs) * _STREAMLINES_EACH
    )


def test_concatenate_flow_single_input(tmp_path):
    inputs = _gold_standard_tractograms()[:1]
    concatenate_flow = ConcatenateTractogramFlow()
    concatenate_flow.run(inputs, out_dir=tmp_path)

    fname = _written_output(concatenate_flow)
    npt.assert_equal(len(load_tractogram(fname, "same")), _STREAMLINES_EACH)


@pytest.mark.parametrize("n_inputs", [1, 2])
def test_concatenate_flow_writes_one_file_per_run(tmp_path, n_inputs):
    out_dir = tmp_path / f"n{n_inputs}"
    concatenate_flow = ConcatenateTractogramFlow()
    concatenate_flow.run(_gold_standard_tractograms()[:n_inputs], out_dir=out_dir)

    npt.assert_equal(len(concatenate_flow.flat_outputs), n_inputs)
    npt.assert_equal(len(set(map(str, concatenate_flow.flat_outputs))), 1)
    npt.assert_equal(
        sorted(path.name for path in out_dir.iterdir()),
        ["concatenated_tractogram.trx"],
    )


needs_polyxios = pytest.mark.skipif(not have_polyxios, reason="Requires polyxios")


@pytest.mark.parametrize(
    "extension",
    [
        "trk",
        "trx",
        "tck",
        pytest.param("fib", marks=needs_polyxios),
        "dpy",
        pytest.param("vtk", marks=needs_polyxios),
    ],
)
def test_concatenate_flow_every_valid_extension(tmp_path, extension):
    out_dir = tmp_path / extension
    concatenate_flow = ConcatenateTractogramFlow()
    concatenate_flow.run(
        _gold_standard_tractograms(), extension=extension, out_dir=out_dir
    )

    fname = _written_output(concatenate_flow)
    npt.assert_equal(fname.name, f"concatenated_tractogram.{extension}")
    npt.assert_equal(sorted(path.name for path in out_dir.iterdir()), [fname.name])


@pytest.mark.parametrize("extension", ["TRX", "TrX", "trX"])
def test_concatenate_flow_extension_is_case_insensitive(tmp_path, extension):
    out_dir = tmp_path / extension
    concatenate_flow = ConcatenateTractogramFlow()
    concatenate_flow.run(
        _gold_standard_tractograms(), extension=extension, out_dir=out_dir
    )
    npt.assert_equal(
        _written_output(concatenate_flow).name, "concatenated_tractogram.trx"
    )


@pytest.mark.parametrize("extension", ["nii.gz", ".trx", "", "   ", "txt", "trk.gz"])
def test_concatenate_flow_rejects_invalid_extensions(tmp_path, extension):
    out_dir = tmp_path / "invalid"
    concatenate_flow = ConcatenateTractogramFlow()
    npt.assert_raises(
        ValueError,
        concatenate_flow.run,
        _gold_standard_tractograms(),
        extension=extension,
        out_dir=out_dir,
    )
    assert_true(not out_dir.exists())


def test_concatenate_flow_default_out_dir(tmp_path):
    inputs = _gold_standard_tractograms()
    with contextlib.chdir(tmp_path):
        ConcatenateTractogramFlow().run(inputs)

    npt.assert_equal(
        sorted(path.name for path in tmp_path.iterdir()),
        ["concatenated_tractogram.trx"],
    )
    for source in inputs:
        npt.assert_equal(
            list(Path(source).parent.glob("concatenated_tractogram.*")), []
        )


def test_concatenate_flow_mix_names(tmp_path):
    concatenate_flow = ConcatenateTractogramFlow(mix_names=True)
    concatenate_flow.run(_gold_standard_tractograms(), out_dir=tmp_path)

    fname = _written_output(concatenate_flow)
    assert_true(fname.name.endswith("concatenated_tractogram.trx"))
    assert_true(len(fname.name) > len("concatenated_tractogram.trx"))


def test_concatenate_flow_custom_out_tractogram(tmp_path):
    concatenate_flow = ConcatenateTractogramFlow()
    concatenate_flow.run(
        _gold_standard_tractograms(), out_tractogram="merged", out_dir=tmp_path
    )
    npt.assert_equal(_written_output(concatenate_flow).name, "merged.trx")


def test_concatenate_flow_extension(tmp_path):
    inputs = _gold_standard_tractograms()

    concatenate_flow = ConcatenateTractogramFlow()
    concatenate_flow.run(inputs, extension="trk", out_dir=tmp_path)
    npt.assert_equal(
        _written_output(concatenate_flow).name, "concatenated_tractogram.trk"
    )

    concatenate_flow = ConcatenateTractogramFlow()
    npt.assert_raises(
        ValueError,
        concatenate_flow.run,
        inputs,
        extension="nii.gz",
        out_dir=tmp_path / "invalid",
    )


def test_concatenate_flow_out_extension_deprecated(tmp_path):
    concatenate_flow = ConcatenateTractogramFlow()
    assert_warns(
        ArgsDeprecationWarning,
        concatenate_flow.run,
        _gold_standard_tractograms(),
        out_extension="trk",
        out_dir=tmp_path,
    )
    npt.assert_equal(
        _written_output(concatenate_flow).name, "concatenated_tractogram.trk"
    )


def test_concatenate_flow_rejects_both_parameter_names(tmp_path):
    concatenate_flow = ConcatenateTractogramFlow()
    npt.assert_raises(
        TypeError,
        concatenate_flow.run,
        _gold_standard_tractograms(),
        extension="trk",
        out_extension="trx",
        out_dir=tmp_path,
    )


def test_concatenate_flow_overwrite(tmp_path):
    inputs = _gold_standard_tractograms()

    existing = tmp_path / "concatenated_tractogram.trx"
    existing.write_bytes(b"not a tractogram")

    concatenate_flow = ConcatenateTractogramFlow()
    concatenate_flow.run(inputs, out_dir=tmp_path)
    npt.assert_equal(existing.read_bytes(), b"not a tractogram")

    concatenate_flow = ConcatenateTractogramFlow(force=True)
    concatenate_flow.run(inputs, out_dir=tmp_path)
    npt.assert_equal(
        len(load_tractogram(existing, "same")), len(inputs) * _STREAMLINES_EACH
    )


@pytest.mark.parametrize("extension", ["trk", "trx"])
def test_concatenate_flow_overwrite_respects_the_extension(tmp_path, extension):
    other = "trx" if extension == "trk" else "trk"
    bystander = tmp_path / f"concatenated_tractogram.{other}"
    bystander.write_bytes(b"leave me alone")

    concatenate_flow = ConcatenateTractogramFlow()
    concatenate_flow.run(
        _gold_standard_tractograms(), extension=extension, out_dir=tmp_path
    )

    npt.assert_equal(
        _written_output(concatenate_flow).name,
        f"concatenated_tractogram.{extension}",
    )
    npt.assert_equal(bystander.read_bytes(), b"leave me alone")


def test_concatenate_flow_reference_after_trk(tmp_path):
    data_path, _, _ = get_fnames(name="gold_standard_io")
    concatenate_flow = ConcatenateTractogramFlow()
    concatenate_flow.run(
        [data_path["gs_streamlines.trk"], data_path["gs_streamlines.tck"]],
        reference=data_path["gs_volume.nii"],
        delete_dpv=True,
        delete_dps=True,
        out_dir=tmp_path,
    )
    _fname = Path(concatenate_flow.last_generated_outputs["out_tractogram"])
    assert_true(_fname.name.endswith(".trx"))
    assert_true(_fname.is_file())

    trx = load_tractogram(_fname, "same")
    npt.assert_equal(len(trx), 26)


def test_convert_sh_flow(tmp_path):
    filepath_in = tmp_path / "sh_coeff_img.nii.gz"
    filename_out = "sh_coeff_img_converted.nii.gz"
    filepath_out = tmp_path / filename_out

    # Create an input image
    dim0, dim1, dim2 = 2, 3, 3  # spatial dimensions of array
    num_sh_coeffs = 15  # 15 sh coeffs means l_max is 4
    img_in = np.arange(dim0 * dim1 * dim2 * num_sh_coeffs, dtype=float).reshape(
        dim0, dim1, dim2, num_sh_coeffs
    )
    save_nifti(filepath_in, img_in, np.eye(4))

    # Compute expected result to compare against later
    expected_img_out = convert_sh_descoteaux_tournier(img_in)

    # Run the workflow and load the output
    workflow = ConvertSHFlow()
    workflow.run(
        filepath_in,
        out_dir=tmp_path,
        out_file=filename_out,
    )
    img_out, _ = load_nifti(filepath_out)

    # Compare
    npt.assert_array_almost_equal(img_out, expected_img_out)

    # With a direction, the SH are also reoriented with an oblique LAS affine
    save_nifti(filepath_in, img_in, OBLIQUE_LAS)
    _, affine = load_nifti(filepath_in)  # as stored in the header
    for to_mrtrix, legacy in ((False, None), (True, False)):
        ConvertSHFlow(force=True).run(
            filepath_in,
            to_mrtrix=to_mrtrix,
            from_mrtrix=not to_mrtrix,
            legacy=legacy,
            out_dir=tmp_path,
            out_file=filename_out,
        )
        expected_img_out = convert_sh_descoteaux_tournier(
            img_in, affine=affine, to_mrtrix=to_mrtrix, legacy=legacy is not False
        )
        npt.assert_array_almost_equal(load_nifti(filepath_out)[0], expected_img_out)
    npt.assert_raises(
        ValueError, ConvertSHFlow().run, filepath_in, to_mrtrix=True, from_mrtrix=True
    )
    npt.assert_raises(ValueError, ConvertSHFlow().run, filepath_in, legacy=False)


def test_convert_tractogram_flow(tmp_path):
    data_path, _, _ = get_fnames(name="gold_standard_io")
    input_files = [
        v
        for k, v in data_path.items()
        if k
        in [
            "gs_streamlines.tck",
        ]
    ]

    convert_tractogram_flow = ConvertTractogramFlow(mix_names=True)
    convert_tractogram_flow.run(
        input_files, reference=str(data_path["gs_volume.nii"]), out_dir=tmp_path
    )

    convert_tractogram_flow._force_overwrite = True
    npt.assert_raises(
        ValueError, convert_tractogram_flow.run, input_files, out_dir=tmp_path
    )

    if not is_big_endian:
        assert_warns(
            UserWarning,
            convert_tractogram_flow.run,
            str(data_path["gs_streamlines.trx"]),
            out_dir=tmp_path,
            out_tractogram="gs_converted.trx",
        )


def test_convert_tensors_flow(tmp_path):
    filepath_in = tmp_path / "tensors_img.nii.gz"
    filename_out = "tensors_converted.nii.gz"
    filepath_out = tmp_path / filename_out

    # Create an input image
    fdata, fbval, fbvec = get_fnames(name="small_25")
    data, affine = load_nifti(fdata)
    gtab = grad.gradient_table(fbval, bvecs=fbvec)
    tenmodel = dti.TensorModel(gtab)
    tenfit = tenmodel.fit(data)

    tensor_vals = dti.lower_triangular(tenfit.quadratic_form)
    ten_img = nifti1_symmat(tensor_vals, affine=affine)

    save_nifti(filepath_in, ten_img.get_fdata().squeeze(), affine)

    # Compute expected result to compare against later
    expected_img_out = reconst_utils.convert_tensors(
        ten_img.get_fdata(), "dipy", "mrtrix"
    )

    # Run the workflow and load the output
    workflow = ConvertTensorsFlow()
    workflow.run(
        filepath_in,
        from_format="dipy",
        to_format="mrtrix",
        out_dir=tmp_path,
        out_tensor=filename_out,
    )

    img_out, _ = load_nifti(filepath_out)
    npt.assert_array_almost_equal(img_out, expected_img_out)

    # The tensors are also reoriented with an oblique LAS affine
    save_nifti(filepath_in, tensor_vals, OBLIQUE_LAS)
    _, affine = load_nifti(filepath_in)  # as stored in the header
    ConvertTensorsFlow(force=True).run(
        filepath_in,
        from_format="dipy",
        to_format="mrtrix",
        out_dir=tmp_path,
        out_tensor=filename_out,
    )
    expected_img_out = reconst_utils.convert_tensors(
        tensor_vals, "dipy", "mrtrix", affine=affine
    )
    npt.assert_array_almost_equal(load_nifti(filepath_out)[0], expected_img_out)


def generate_random_pam():
    pam = PeaksAndMetrics()
    pam.affine = np.eye(4)
    pam.peak_dirs = np.random.rand(15, 15, 15, 5, 3)
    pam.peak_values = np.zeros((15, 15, 15, 5))
    pam.peak_indices = np.zeros((15, 15, 15, 5))
    pam.shm_coeff = np.zeros((15, 15, 15, 45))
    pam.sphere = default_sphere
    pam.B = np.zeros((45, default_sphere.vertices.shape[0]))
    pam.total_weight = 0.5
    pam.ang_thr = 60
    pam.gfa = np.zeros((10, 10, 10))
    pam.qa = np.zeros((10, 10, 10, 5))
    pam.odf = np.zeros((10, 10, 10, default_sphere.vertices.shape[0]))
    return pam


def test_niftis_to_pam_flow(tmp_path):
    pam = generate_random_pam()
    fname = tmp_path / "test.pam5"
    save_pam(fname, pam)

    args = [fname, tmp_path]
    flow = PamToNiftisFlow()
    flow.run(*args)

    args = [
        flow.last_generated_outputs["out_peaks_dir"],
        flow.last_generated_outputs["out_peaks_values"],
        flow.last_generated_outputs["out_peaks_indices"],
    ]

    flow2 = NiftisToPamFlow()
    flow2.run(*args, out_dir=tmp_path)
    pam_file = flow2.last_generated_outputs["out_pam"]
    assert_true(Path(pam_file).is_file())

    res_pam = load_pam(pam_file)
    npt.assert_array_equal(pam.affine, res_pam.affine)
    npt.assert_array_almost_equal(pam.peak_dirs, res_pam.peak_dirs)
    npt.assert_array_almost_equal(pam.peak_values, res_pam.peak_values)
    npt.assert_array_almost_equal(pam.peak_indices, res_pam.peak_indices)


def test_tensor_to_pam_flow(tmp_path):
    fdata, fbval, fbvec = get_fnames(name="small_25")
    gtab = grad.gradient_table(fbval, bvecs=fbvec)
    data, affine = load_nifti(fdata)
    dm = dti.TensorModel(gtab)
    df = dm.fit(data)
    df.evals[0, 0, 0] = np.array([0, 0, 0])

    f_mevals, f_mevecs = (tmp_path / "evals.nii.gz", tmp_path / "evecs.nii.gz")
    save_nifti(f_mevals, df.evals, affine)
    save_nifti(f_mevecs, df.evecs, affine)

    args = [f_mevals, f_mevecs]
    flow = TensorToPamFlow()
    flow.run(*args, out_dir=tmp_path)
    pam_file = flow.last_generated_outputs["out_pam"]
    assert_true(Path(pam_file).is_file())

    pam = load_pam(pam_file)
    npt.assert_array_equal(pam.affine, affine)
    npt.assert_array_almost_equal(pam.peak_dirs[..., :3, :], df.evecs)
    npt.assert_array_almost_equal(pam.peak_values[..., :3], df.evals)


def test_pam_to_niftis_flow(tmp_path):
    pam = generate_random_pam()

    fname = tmp_path / "test.pam5"
    save_pam(fname, pam)

    args = [fname, tmp_path]
    flow = PamToNiftisFlow()
    flow.run(*args)
    assert_true(Path(flow.last_generated_outputs["out_peaks_dir"]).is_file())
    assert_true(Path(flow.last_generated_outputs["out_peaks_values"]).is_file())
    assert_true(Path(flow.last_generated_outputs["out_peaks_indices"]).is_file())
    assert_true(Path(flow.last_generated_outputs["out_shm"]).is_file())
    assert_true(Path(flow.last_generated_outputs["out_gfa"]).is_file())
    assert_true(Path(flow.last_generated_outputs["out_sphere"]).is_file())


def test_math(tmp_path):
    data_path, _, _ = get_fnames(name="small_101D")
    data_path_a = tmp_path / "data_a.nii.gz"
    data_path_b = tmp_path / "data_b.nii.gz"
    shutil.copy(data_path, data_path_a)
    shutil.copy(data_path, data_path_b)

    data, _ = load_nifti(data_path)
    operations = ["vol1*3", "vol1+vol2+vol3", "5*vol1-vol2-vol3", "vol3*2 + vol2"]
    kwargs = [{"dtype": "i"}, {"dtype": "float32"}, {}, {}]

    if have_ne:
        for op, kwarg in zip(operations, kwargs):
            math_flow = MathFlow()
            math_flow.run(
                op,
                [data_path_a, data_path_b, data_path],
                out_dir=tmp_path,
                **kwarg,
            )
            out_path = tmp_path / "math_out.nii.gz"
            out_data, _ = load_nifti(out_path)
            npt.assert_array_equal(out_data, data * 3)
            if kwarg:
                npt.assert_equal(out_data.dtype, np.dtype(kwarg["dtype"]))

        # Test broadcasting 3D/4D
        data_3d = np.ones(data.shape[:-1]) * 15
        data_3d_path = tmp_path / "data_3d.nii.gz"
        save_nifti(data_3d_path, data_3d, np.eye(4))
        math_flow = MathFlow()
        math_flow.run(
            "vol1*vol2",
            [data_path_a, data_3d_path],
            disable_check=True,
            out_dir=tmp_path,
        )

        # Test boolean data type
        data_bool = np.ones(data.shape, dtype=np.uint8)
        data_bool_2 = np.zeros(data.shape, dtype=np.uint8)
        data_bool_path = tmp_path / "data_bool.nii.gz"
        data_bool_2_path = tmp_path / "data_bool_2.nii.gz"
        save_nifti(data_bool_path, data_bool, np.eye(4))
        save_nifti(data_bool_2_path, data_bool_2, np.eye(4))
        math_flow = MathFlow()
        math_flow.run(
            "vol1*vol2",
            [data_bool_path, data_bool_2_path],
            disable_check=True,
            dtype="bool",
            out_dir=tmp_path,
        )
        out_path = tmp_path / "math_out.nii.gz"
        out_data, _ = load_nifti(out_path)
        npt.assert_array_equal(out_data, data_bool * data_bool_2)
        npt.assert_equal(out_data.dtype, np.uint8)

    else:
        math_flow = MathFlow()
        npt.assert_raises(TripWireError, math_flow.run, "vol1*3", [data_path_a])


@pytest.mark.skipif(not have_ne, reason="numexpr not installed")
def test_math_error(tmp_path):
    data_path, _, _ = get_fnames(name="small_101D")
    data_path_2, _, _ = get_fnames(name="small_64D")
    data_path_a = tmp_path / "data_a.nii.gz"
    data_path_b = tmp_path / "data_b.gz"
    data_path_c = tmp_path / "data_c.nii"
    shutil.copy(data_path, data_path_a)
    shutil.copy(data_path, data_path_b)

    math_flow = MathFlow()
    npt.assert_raises(
        SyntaxError, math_flow.run, "vol1*", [data_path_a], out_dir=tmp_path
    )
    npt.assert_raises(
        SystemExit,
        math_flow.run,
        "vol1*2",
        [data_path_a],
        dtype="k",
        out_dir=tmp_path,
    )
    npt.assert_raises(
        SystemExit, math_flow.run, "vol1*2", [data_path_b], out_dir=tmp_path
    )
    npt.assert_raises(
        SystemExit, math_flow.run, "vol1*2", [data_path_c], out_dir=tmp_path
    )
    npt.assert_raises(
        SystemExit, math_flow.run, "vol1*vol3", [data_path_a], out_dir=tmp_path
    )
    npt.assert_raises(
        SystemExit,
        math_flow.run,
        "vol1*vol2",
        [data_path, data_path_2],
        out_dir=tmp_path,
    )


def test_extract_b0_flow(tmp_path):
    fdata, fbval, fbvec = get_fnames(name="small_25")
    data, affine = load_nifti(fdata)
    b0_data = data[..., 0]
    b0_path = tmp_path / "b0_expected.nii.gz"
    save_nifti(b0_path, b0_data, affine)

    extract_b0_flow = ExtractB0Flow()
    extract_b0_flow.run(fdata, fbval, out_dir=tmp_path, strategy="first")
    npt.assert_equal(
        extract_b0_flow.last_generated_outputs["out_b0"], tmp_path / "b0.nii.gz"
    )
    res, _ = load_nifti(extract_b0_flow.last_generated_outputs["out_b0"])
    npt.assert_array_equal(res, b0_data)


def test_extract_shell_flow(tmp_path):
    fdata, fbval, fbvec = get_fnames(name="small_25")
    data, affine = load_nifti(fdata)

    extract_shell_flow = ExtractShellFlow()
    extract_shell_flow.run(
        fdata, fbval, fbvec, bvals_to_extract="2000", out_dir=tmp_path
    )
    res, _ = load_nifti(tmp_path / "shell_2000.nii.gz")
    npt.assert_array_equal(res, data[..., 1:])

    extract_shell_flow._force_overwrite = True
    extract_shell_flow.run(
        fdata,
        fbval,
        fbvec,
        bvals_to_extract="0, 2000",
        group_shells=False,
        out_dir=tmp_path,
    )
    npt.assert_equal(Path(tmp_path / "shell_0.nii.gz").is_file(), True)
    npt.assert_equal(Path(tmp_path / "shell_2000.nii.gz").is_file(), True)
    res0, _ = load_nifti(tmp_path / "shell_0.nii.gz")
    res2000, _ = load_nifti(tmp_path / "shell_2000.nii.gz")
    npt.assert_array_equal(np.squeeze(res0), data[..., 0])
    npt.assert_array_equal(res2000[..., 9], data[..., 10])


def test_extract_shell_flow_gradients(tmp_path):
    rng = np.random.default_rng(0)
    # Four directions per shell: a 3x3 b-vectors file is ambiguous to read back.
    bvals = np.array([0, *[1000] * 4, *[2000] * 4, 3000], dtype=float)
    bvecs = rng.standard_normal((bvals.size, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1, keepdims=True)
    bvecs[bvals == 0] = 0
    data = rng.random((4, 4, 4, bvals.size)).astype(np.float32)
    fdata = tmp_path / "dwi.nii.gz"
    fbval = tmp_path / "dwi.bval"
    fbvec = tmp_path / "dwi.bvec"
    save_nifti(fdata, data, np.eye(4))
    np.savetxt(fbval, bvals[None], fmt="%d")
    np.savetxt(fbvec, bvecs.T, fmt="%.8f")

    out_dir = tmp_path / "out"
    flow = ExtractShellFlow()
    flow.run(fdata, fbval, fbvec, bvals_to_extract="0,1000", out_dir=out_dir)
    keep = np.isin(bvals, [0, 1000])
    res, _ = load_nifti(out_dir / "shell_0_1000.nii.gz")
    res_bvals, res_bvecs = read_bvals_bvecs(
        out_dir / "shell_0_1000.bval", out_dir / "shell_0_1000.bvec"
    )
    npt.assert_array_equal(res, data[..., keep])
    npt.assert_array_equal(res_bvals, bvals[keep])
    npt.assert_almost_equal(res_bvecs, bvecs[keep], decimal=7)
    # A single shell file is reported under its real, suffixed name.
    npt.assert_equal(
        flow.last_generated_outputs,
        {
            "out_shell": out_dir / "shell_0_1000.nii.gz",
            "out_bval": out_dir / "shell_0_1000.bval",
            "out_bvec": out_dir / "shell_0_1000.bvec",
        },
    )

    flow._force_overwrite = True
    flow.run(
        fdata,
        fbval,
        fbvec,
        bvals_to_extract="1000,2000",
        group_shells=False,
        out_dir=out_dir,
        out_bval="sub.bval",
        out_bvec="sub.bvec",
    )
    for b in (1000, 2000):
        keep = bvals == b
        res, _ = load_nifti(out_dir / f"shell_{b}.nii.gz")
        res_bvals, res_bvecs = read_bvals_bvecs(
            out_dir / f"sub_{b}.bval", out_dir / f"sub_{b}.bvec"
        )
        npt.assert_array_equal(res, data[..., keep])
        npt.assert_array_equal(res_bvals, bvals[keep])
        npt.assert_almost_equal(res_bvecs, bvecs[keep], decimal=7)
        npt.assert_equal(res.shape[-1], res_bvals.size)
    # Several shell files per output: the declared names are kept.
    npt.assert_equal(
        Path(flow.last_generated_outputs["out_bval"]), out_dir / "sub.bval"
    )


def test_extract_volume_flow(tmp_path):
    fdata, _, _ = get_fnames(name="small_25")
    data, affine = load_nifti(fdata)

    extract_volume_flow = ExtractVolumeFlow()
    extract_volume_flow.run(fdata, vol_idx="0-3,5", out_dir=tmp_path)
    res, _ = load_nifti(extract_volume_flow.last_generated_outputs["out_vol"])
    npt.assert_equal(res.shape[-1], 5)

    extract_volume_flow._force_overwrite = True
    extract_volume_flow.run(fdata, vol_idx="0-3,5", grouped=False, out_dir=tmp_path)
    npt.assert_equal(Path(tmp_path / "volume_2.nii.gz").is_file(), True)
    npt.assert_equal(Path(tmp_path / "volume_5.nii.gz").is_file(), True)
    res2, _ = load_nifti(tmp_path / "volume_2.nii.gz")
    res5, _ = load_nifti(tmp_path / "volume_5.nii.gz")
    npt.assert_array_equal(res2, data[..., 2])
    npt.assert_array_equal(res5, data[..., 5])
