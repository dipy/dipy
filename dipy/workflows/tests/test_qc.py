from functools import partial
import glob
import html
import http.client
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import unquote, urlencode
from urllib.request import Request, urlopen
import warnings
import zipfile

import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest
from scipy.ndimage import gaussian_filter
import trx.trx_file_memmap as tmm

from dipy.align.tests.test_sucor_eddy import (
    _dwi_series,
    _moved,
    _rotation_about_center,
)
from dipy.core.gradients import gradient_table
from dipy.desktop.constants import MAX_FILES, MAX_LINK_FILES
from dipy.desktop.links import skyline_argument, skyline_targets
from dipy.io.gradients import read_bvals_bvecs
from dipy.io.image import load_nifti, save_nifti
from dipy.io.stateful_tractogram import Space, StatefulTractogram
from dipy.io.streamline import save_tractogram
from dipy.reconst.dti import TensorModel, fractional_anisotropy, tensor_prediction
from dipy.testing.decorators import set_random_number_generator
from dipy.workflows import qc, report
from dipy.workflows.align import EddyCorrectionFlow, load_affines, save_affines
from dipy.workflows.cli import cli_flows
from dipy.workflows.combined_workflow import (
    _ReportHandler as ReportHandler,
    _ReportServer as ReportServer,
    execute_semantic_pipeline,
)
from dipy.workflows.qc_rules import stage_rules


def _flow_class(cli):
    module, name = cli_flows[cli]
    return getattr(importlib.import_module(module), name)


def _statuses(result):
    return {m["name"]: m["status"] for m in result["metrics"]}


def _phantom(out_dir):
    """Write a noisy spherical DWI phantom with 2 b0 and 12 b=1000 volumes."""
    rng = np.random.default_rng(42)
    shape = (24, 24, 16)
    grid = np.indices(shape).astype(float)
    center = (np.array(shape) - 1)[:, None, None, None] / 2
    brain = np.sqrt((((grid - center) / [[[[9]]], [[[9]]], [[[6]]]]) ** 2).sum(0)) < 1

    bvecs = rng.normal(size=(12, 3))
    bvecs /= np.linalg.norm(bvecs, axis=1, keepdims=True)
    bvecs = np.vstack([np.zeros((2, 3)), bvecs])
    bvals = np.array([0, 0] + [1000] * 12, dtype=float)
    tensor = np.diag([1.5e-3, 0.4e-3, 0.4e-3])
    adc = np.einsum("ij,jk,ik->i", bvecs, tensor, bvecs)
    signal = 1000 * np.exp(-bvals * adc)
    data = brain[..., None] * signal + rng.normal(scale=20, size=shape + (14,))

    paths = {
        "dwi": str(Path(out_dir) / "dwi.nii.gz"),
        "bvals": str(Path(out_dir) / "dwi.bval"),
        "bvecs": str(Path(out_dir) / "dwi.bvec"),
    }
    save_nifti(paths["dwi"], np.abs(data).astype(np.float32), np.diag([2.5] * 3 + [1]))
    np.savetxt(paths["bvals"], bvals[None], fmt="%d")
    np.savetxt(paths["bvecs"], bvecs.T, fmt="%.6f")
    return paths


def test_ssim_3d():
    rng = np.random.default_rng(0)
    a = rng.random((20, 20, 20))
    npt.assert_almost_equal(qc.ssim_3d(a=a, b=a), 1.0)
    low = qc.ssim_3d(a=a, b=a + 0.1 * rng.random(a.shape))
    high = qc.ssim_3d(a=a, b=a + 0.5 * rng.random(a.shape))
    assert 1.0 > low > high


def test_radial_amplitude_spectrum():
    rng = np.random.default_rng(0)
    smooth = np.add.outer(
        np.add.outer(np.arange(16.0), np.arange(16.0)), np.arange(16.0)
    )
    freqs, smooth_amp = qc.radial_amplitude_spectrum(volume=smooth)
    _, noise_amp = qc.radial_amplitude_spectrum(volume=rng.random(smooth.shape))
    low = freqs < 0.1
    assert (
        smooth_amp[low].sum() / smooth_amp.sum()
        > noise_amp[low].sum() / noise_amp.sum()
    )


def test_brain_mask_qc():
    with TemporaryDirectory() as out_dir:
        paths = _phantom(out_dir)
        mask = np.zeros((24, 24, 16), dtype=np.uint8)
        mask[2:6, 2:6, 2:6] = 1
        mask[15:20, 15:20, 8:12] = 1
        mask_path = str(Path(out_dir) / "mask.nii.gz")
        save_nifti(mask_path, mask, np.diag([2.5] * 3 + [1]))

        result = qc.run_stage_qc(
            cli="dipy_brain_mask",
            outputs={"out_mask": mask_path},
            inputs={"input_files": paths["dwi"]},
            io_config=paths,
        )
        statuses = _statuses(result)
        npt.assert_equal(
            _metric_value(result, "Masking method"),
            qc.MASK_METHOD_LABELS["mindgrab"],
        )
        assert statuses["Connected components"] == "WARN"
        assert statuses["Fraction of field of view"] == "PASS"
        assert result["status"] == "WARN"

        # 64 + 100 voxels of 15.625 mm3: far too small for a brain
        checked = qc.apply_rules(qc=result, rules=stage_rules(cli="dipy_brain_mask"))
        broken = {r["rule"]: r["value"] for r in checked["broken"]}
        npt.assert_equal(
            set(broken), {"min_volume_ml", "min_largest_component", "max_flat_face"}
        )
        npt.assert_almost_equal(broken["min_volume_ml"], 164 * 15.625 / 1000)
        npt.assert_almost_equal(broken["min_largest_component"], 100 / 164)
        npt.assert_equal(checked["status"], "FAIL")


def test_flat_face_fraction():
    grid = np.indices((40, 40, 30)) - np.array([19.5, 19.5, 14.5])[:, None, None, None]
    brain = ((grid / np.array([16, 16, 12])[:, None, None, None]) ** 2).sum(0) < 1
    npt.assert_equal(qc.flat_face_fraction(mask=brain) < 0.3, True)

    # a cut through the middle leaves a face as wide as the brain
    cut = brain.copy()
    cut[..., 15:] = False
    npt.assert_almost_equal(qc.flat_face_fraction(mask=cut), 1.0)

    # a mask ending at the field of view edge is cut as well
    npt.assert_almost_equal(qc.flat_face_fraction(mask=brain[..., :15]), 1.0)
    npt.assert_equal(qc.flat_face_fraction(mask=np.zeros((4, 4, 4), bool)), 0.0)


def test_run_stage_qc_error():
    result = qc.run_stage_qc(cli="dipy_brain_mask", outputs={}, inputs={}, io_config={})
    assert result["status"] == "ERROR"
    assert "KeyError" in result["error"]


def test_generic_qc_flags_non_finite():
    with TemporaryDirectory() as out_dir:
        data = np.ones((8, 8, 8), dtype=np.float32)
        data[0, 0, 0] = np.nan
        path = str(Path(out_dir) / "map.nii.gz")
        save_nifti(path, data, np.eye(4))
        # dipy_fit_csd saves its B matrix as a 2D NIfTI
        matrix = str(Path(out_dir) / "B.nii.gz")
        save_nifti(matrix, np.ones((45, 362), dtype=np.float32), np.eye(4))
        result = qc.run_stage_qc(
            cli="dipy_unknown",
            outputs={"out_map": path, "out_b": matrix},
            inputs={},
            io_config={},
        )
        assert result["status"] != "ERROR", result["error"]
        assert _statuses(result) == {"out_map: non-finite voxels": "WARN"}


def _save_streamlines(*, path, streamlines, reference):
    sft = StatefulTractogram(streamlines, reference, Space.RASMM)
    save_tractogram(sft, str(path), bbox_valid_check=False)
    return str(path)


def test_streamline_qc():
    with TemporaryDirectory() as out_dir:
        out_dir = Path(out_dir)
        ref = str(out_dir / "ref.nii.gz")
        save_nifti(ref, np.zeros((40, 40, 40), dtype=np.float32), np.eye(4))
        line = np.linspace(0, 30, 31)
        bundle_a = [np.c_[line, np.full(31, y), np.full(31, 5.0)] for y in range(12)]
        bundle_b = [np.c_[np.full(4, 5.0), np.full(4, 5.0), [0, 1, 2, 3.0]]] * 3

        tractogram = _save_streamlines(
            path=out_dir / "tracts.trx", streamlines=bundle_a + bundle_b, reference=ref
        )
        result = qc.run_stage_qc(
            cli="dipy_track",
            outputs={"out_tractogram": tractogram},
            inputs={},
            io_config={},
        )
        assert _statuses(result)["Streamlines"] == "PASS"
        assert _statuses(result)["Streamlines shorter than 10 mm"] == "PASS"
        assert len(result["figures"]) == (2 if qc.has_mpl else 0)

        checked = qc.apply_rules(qc=result, rules=stage_rules(cli="dipy_track"))
        values = {r["rule"]: r["value"] for r in checked["rules"]}
        npt.assert_equal(values["min_streamlines"], 15)
        npt.assert_almost_equal(values["max_short_fraction"], 3 / 15)
        npt.assert_almost_equal(values["min_median_length_mm"], 30)
        npt.assert_equal(values["min_long_fraction"], 0)
        npt.assert_equal(
            {r["rule"] for r in checked["broken"]},
            {"min_streamlines", "min_long_fraction"},
        )

        affine = str(out_dir / "affine.txt")
        np.savetxt(affine, np.eye(4))
        result = qc.run_stage_qc(
            cli="dipy_slr",
            outputs={
                "out_affine": affine,
                "out_moved": tractogram,
                "out_stat_centroids": tractogram,
                "out_moving_centroids": tractogram,
                "out_moved_centroids": tractogram,
            },
            inputs={"static_files": tractogram},
            io_config={},
        )
        statuses = _statuses(result)
        assert statuses["Scale"] == "PASS"
        assert statuses["Centroid distance after"] == "PASS"

        atlas_dir = out_dir / "atlas"
        atlas_dir.mkdir()
        for name in ("AF_L", "CST"):
            (atlas_dir / f"{name}.trk").touch()
        rec_dir = out_dir / "rec_bundles"
        rec_dir.mkdir()
        first = _save_streamlines(
            path=rec_dir / "moved_AF_L__recognized.trx",
            streamlines=bundle_a,
            reference=ref,
        )
        _save_streamlines(
            path=rec_dir / "moved_CST__recognized.trx",
            streamlines=bundle_b,
            reference=ref,
        )
        result = qc.run_stage_qc(
            cli="dipy_recobundles",
            outputs={"out_dir": str(rec_dir), "out_recognized_transf": first},
            inputs={},
            io_config={"bundle_atlas_dir": str(atlas_dir)},
        )
        statuses = _statuses(result)
        assert statuses["AF_L (mean length 30 mm)"] == "PASS"
        assert statuses["CST (mean length 3 mm)"] == "WARN"


@pytest.mark.skipif(not qc.has_mpl, reason="Requires matplotlib")
def test_streamlines_figure_notes_subsample():
    line = np.c_[np.linspace(0, 30, 5), np.zeros(5), np.zeros(5)]
    streamlines = [line + [0, y, 0] for y in range(4500)]

    figure = qc._streamlines_figure(title="T", groups=[("t", streamlines)])
    assert "3,000 out of 4,500 streamlines" in figure["note"]
    figure = qc._streamlines_figure(title="T", groups=[("t", streamlines[:10])])
    assert "note" not in figure

    record = _stage_record(name="track", cli="dipy_track", status="PASS")
    record["qc"]["figures"] = [{"title": "T", "data_uri": "", "note": "<sample>"}]
    section = report.render_stage_section(
        record=record, number=1, anchor="s", page_dir="."
    )
    assert '<div class="figure-note">&lt;sample&gt;</div>' in section


def test_pipeline_writes_stage_reports():
    with TemporaryDirectory() as out_dir:
        io_config = {**_phantom(out_dir), "out_dir": out_dir}
        config = {
            "General": {"name": "qc_test"},
            "io": io_config,
            "pipeline": [
                {
                    "name": "data_info",
                    "cli": "dipy_info",
                    "input_files": ["${io.dwi}", "${io.bvals}", "${io.bvecs}"],
                },
                {
                    "name": "gibbs",
                    "cli": "dipy_gibbs_ringing",
                    "input_files": "${io.dwi}",
                },
                {
                    "name": "reslice",
                    "cli": "dipy_reslice",
                    "input_files": "${gibbs.out_unring}",
                    "new_vox_size": [2.0],
                },
                {
                    "name": "b0_extraction",
                    "cli": "dipy_extract_b0",
                    "input_files": "${reslice.out_resliced}",
                    "bvalues_files": "${io.bvals}",
                },
                {
                    "name": "brain_mask",
                    "cli": "dipy_brain_mask",
                    "input_files": "${reslice.out_resliced}",
                    "bvalues_files": "${io.bvals}",
                    "method": "median_otsu",
                },
                {
                    "name": "dti_fit",
                    "cli": "dipy_fit_dti",
                    "input_files": "${reslice.out_resliced}",
                    "bvalues_files": "${io.bvals}",
                    "bvectors_files": "${io.bvecs}",
                    "mask_files": "${brain_mask.out_mask}",
                    "out_dir": f"{out_dir}/dti",
                },
            ],
        }
        report_path = str(Path(out_dir) / "pipeline_report.html")
        execute_semantic_pipeline(
            config=config,
            io_config=io_config,
            report_path=report_path,
            continue_on_error=True,
        )

        reports_dir = Path(out_dir) / "reports"
        names = [s["name"] for s in config["pipeline"]]
        records = report.load_stage_records(
            reports_dir=str(reports_dir), stage_names=names
        )
        for index, (name, record) in enumerate(zip(names, records), start=1):
            base = report.stage_basename(index=index, stage_name=name)
            assert (reports_dir / f"{base}.html").exists()
            assert record["qc"]["status"] != "ERROR", record["qc"]["error"]
            assert record["qc"]["metrics"]
        assert (reports_dir / "index.html").exists()

        info = (reports_dir / "01_data_info.html").read_text(encoding="utf-8")
        assert "2 b0 and 12 diffusion-weighted" in info

        page = (reports_dir / "02_gibbs.html").read_text(encoding="utf-8")
        sources = re.findall(r'src="([^"]*)"', page)
        assert bool(sources) is bool(qc.has_mpl)
        assert all(src.startswith("data:image/png;base64,") for src in sources)

        final = Path(report_path).read_text(encoding="utf-8")
        for index, name in enumerate(names, start=1):
            assert (
                f'id="{report.stage_basename(index=index, stage_name=name)}"' in final
            )
        assert "reports/04_b0_extraction.html" in final


def test_output_buttons():
    with TemporaryDirectory() as out_dir:
        volume = str(Path(out_dir) / "fa.nii.gz")
        save_nifti(volume, np.zeros((4, 4, 4), dtype=np.float32), np.eye(4))
        text = str(Path(out_dir) / "affine.txt")
        np.savetxt(text, np.eye(4))

        items = report._output_items(
            outputs={"out_fa": volume, "out_affine": text, "out_dir": out_dir},
            page_dir=out_dir,
        )
        (onclick,) = re.findall(r'onclick="qcOpen\(([^"]*)\)"', items)
        (key,), command, url = json.loads(f"[{html.unescape(onclick)}]")
        assert key == "fa.nii.gz"
        assert command == report.skyline_command(paths=[volume])
        assert skyline_targets(url) == [Path(volume)]
        assert 'href="affine.txt"' in items
        assert items.count("qc-open") == 2


def test_output_buttons_quote_paths(tmp_path):
    windows = os.name == "nt"
    # Windows forbids \ < > ? in file names, its paths still hold backslashes
    folder = tmp_path / ("o'brien & y" if windows else "o'brien \\ <x> & y")
    folder.mkdir()
    volume = str(folder / "fa.nii.gz")
    save_nifti(volume, np.zeros((4, 4, 4), dtype=np.float32), np.eye(4))
    text = str(folder / ("a b#c.txt" if windows else "a b#c?.txt"))
    np.savetxt(text, np.eye(4))

    items = report._output_items(
        outputs={"out_fa": volume, "out_affine": text}, page_dir=str(tmp_path)
    )
    (onclick,) = re.findall(r'onclick="qcOpen\(([^"]*)\)"', items)
    (key,), command, url = json.loads(f"[{html.unescape(onclick)}]")
    assert key == f"{folder.name}/fa.nii.gz"
    assert command == report.skyline_command(paths=[volume])
    assert skyline_targets(url) == [Path(volume)]
    (href,) = re.findall(r'class="qc-open" href="([^"]*)"', items)
    assert (
        unquote(html.unescape(href)) == Path(os.path.relpath(text, tmp_path)).as_posix()
    )
    assert "#" not in href and "?" not in href and " " not in href
    assert "<x>" not in items


def test_skyline_command_loads_exactly_the_file(tmp_path):
    # Skyline expands its inputs as glob patterns and the command is pasted
    # in a shell: spaces and glob characters must reach it unchanged.
    name = "sub [01] o'brien" if os.name == "nt" else "sub [01]*? o'brien"
    folder = tmp_path / name
    folder.mkdir()
    (folder / "fa.nii.gz").write_bytes(b"")
    (tmp_path / "sub 0 o'brien").mkdir()
    volume = str(folder / "fa.nii.gz")

    argument = skyline_argument(path=volume)
    assert glob.glob(argument) == [volume]

    command = report.skyline_command(paths=[volume])
    words = command.split(" ", 1) if os.name == "nt" else shlex.split(command)
    assert words[0] == "dipy_skyline"
    unquoted = words[1].strip('"') if os.name == "nt" else words[1]
    assert unquoted == argument


def _serve(*, out_dir, token, launcher=None, entry=None):
    """Start a report server on a free port; return it and its base URL."""
    handler = partial(
        ReportHandler, directory=out_dir, token=token, launcher=launcher, entry=entry
    )
    httpd = ReportServer(("127.0.0.1", 0), handler)
    Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def _post(url, pairs=(), **fields):
    data = urlencode([*pairs, *fields.items()])
    return urlopen(Request(url, data=data.encode()))


def test_report_server_port_cannot_be_taken_by_another_socket():
    with TemporaryDirectory() as out_dir:
        httpd, _ = _serve(out_dir=out_dir, token="secret")
        try:
            port = httpd.server_address[1]
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as other:
                other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                with npt.assert_raises(OSError):
                    other.bind(("127.0.0.1", port))
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_report_server_refuses_foreign_path():
    with TemporaryDirectory() as out_dir:
        httpd, base = _serve(out_dir=out_dir, token="secret")
        try:
            with npt.assert_raises(HTTPError) as cm:
                _post(f"{base}/qc-open", path="/etc/hosts", token="secret")
            assert cm.exception.code == 403
            assert "not a file served by this report" in cm.exception.read().decode()
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_report_server_launches_only_files_inside_its_root(tmp_path):
    out_dir = tmp_path / "report"
    sibling_dir = tmp_path / "report-old"
    bin_dir = tmp_path / "bin"
    for folder in (out_dir, sibling_dir, bin_dir):
        folder.mkdir()
    volume = out_dir / "fa.nii.gz"
    second = out_dir / "md.nii.gz"
    outside = sibling_dir / "fa.nii.gz"
    for fname in (volume, second, outside):
        save_nifti(str(fname), np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))

    if os.name == "nt":
        skyline = bin_dir / "dipy_skyline.bat"
        skyline.write_text("@exit /b 0\n", encoding="utf-8")
    else:
        skyline = bin_dir / "dipy_skyline"
        skyline.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    skyline.chmod(0o755)

    httpd, base = _serve(out_dir=str(out_dir), token="secret", launcher=[str(skyline)])
    try:
        for target in (str(outside), "../report-old/fa.nii.gz", str(volume)):
            with npt.assert_raises(HTTPError) as cm:
                _post(f"{base}/qc-open", path=target, token="secret")
            assert cm.exception.code == 403

        reply = _post(f"{base}/qc-open", path="fa.nii.gz", token="secret")
        assert reply.status == 200
        assert reply.read().decode() == "Skyline launched on fa.nii.gz."

        def post_many(*paths):
            fields = [("path", p) for p in paths] + [("token", "secret")]
            return urlopen(Request(f"{base}/qc-open", data=urlencode(fields).encode()))

        reply = post_many("fa.nii.gz", "md.nii.gz")
        assert reply.read().decode() == "Skyline launched on 2 files."
        with npt.assert_raises(HTTPError) as cm:
            post_many("fa.nii.gz", "../report-old/fa.nii.gz")
        assert cm.exception.code == 403
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_report_server_refuses_whole_request_for_one_bad_file(tmp_path):
    save_nifti(str(tmp_path / "fa.nii.gz"), np.zeros((2, 2, 2), np.float32), np.eye(4))
    httpd, base = _serve(out_dir=str(tmp_path), token="secret", launcher=["unused"])
    try:
        requests = {
            "unknown file": ([("path", "fa.nii.gz"), ("path", "/etc/hosts")], 403),
            "no file": ([], 400),
            "too many files": (
                [("path", f"{i}.nii.gz") for i in range(MAX_FILES + 1)],
                400,
            ),
        }
        for name, (pairs, code) in requests.items():
            with npt.assert_raises(HTTPError, msg=name) as cm:
                _post(f"{base}/qc-open", [*pairs, ("token", "secret")])
            assert cm.exception.code == code, name
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_report_server_reads_the_token_of_a_long_request(tmp_path):
    save_nifti(str(tmp_path / "fa.nii.gz"), np.zeros((2, 2, 2), np.float32), np.eye(4))
    httpd, base = _serve(out_dir=str(tmp_path), token="secret", launcher=["unused"])
    try:
        names = [f"{'x' * 3000}{i}.nii.gz" for i in range(MAX_FILES)]
        pairs = [("token", "secret"), *(("path", name) for name in names)]
        with npt.assert_raises(HTTPError) as cm:
            _post(f"{base}/qc-open", pairs)
        assert cm.exception.code == 403
        assert "is not a file served by this report" in cm.exception.read().decode()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_output_buttons_name_files_from_the_served_root(tmp_path):
    # A pipeline run with a relative out_dir records paths relative to where
    # it ran; the server only knows paths relative to the output directory.
    out_dir = tmp_path / "run" / "out"
    (out_dir / "reports").mkdir(parents=True)
    (out_dir / "dwi").mkdir()
    volume = out_dir / "dwi" / "fa.nii.gz"
    save_nifti(str(volume), np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))
    cwd = Path.cwd()
    os.chdir(tmp_path / "run")
    try:
        items = report._output_items(
            outputs={"out_fa": "out/dwi/fa.nii.gz"}, page_dir="out/reports"
        )
    finally:
        os.chdir(cwd)
    (onclick,) = re.findall(r'onclick="qcOpen\(([^"]*)\)"', items)
    (key,), command, url = json.loads(f"[{html.unescape(onclick)}]")
    assert key == "dwi/fa.nii.gz"
    assert command == report.skyline_command(paths=[volume])
    assert skyline_targets(url) == [volume]
    assert report.skyline_files(root=out_dir) == {key: volume}


def test_report_server_requires_its_token():
    with TemporaryDirectory() as out_dir:
        page = os.path.join(out_dir, "report.html")
        with open(page, "w", encoding="utf-8") as f:
            f.write("<html><head><title>r</title></head><body></body></html>")
        volume = os.path.join(out_dir, "fa.nii.gz")
        save_nifti(volume, np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))

        for token in ("secret", None):
            httpd, base = _serve(out_dir=out_dir, token=token, entry=page)
            try:
                served = urlopen(f"{base}/report.html").read().decode()
                meta = f'<meta name="dipy-qc-token" content="{token}">'
                assert (meta in served) is (token is not None)
                assert "<title>r</title>" in served
                for request, code in (
                    (lambda base=base: urlopen(f"{base}/qc-open?path={volume}"), 405),
                    (lambda base=base: _post(f"{base}/qc-open", path=volume), 403),
                    (
                        lambda base=base: _post(
                            f"{base}/qc-open", path=volume, token="x"
                        ),
                        403,
                    ),
                    (
                        lambda base=base: _post(
                            f"{base}/qc-open", path=volume, token=""
                        ),
                        403,
                    ),
                ):
                    with npt.assert_raises(HTTPError) as cm:
                        request()
                    assert cm.exception.code == code
            finally:
                httpd.shutdown()
                httpd.server_close()

        with open(page, encoding="utf-8") as f:
            assert "dipy-qc-token" not in f.read()


def test_report_server_gives_the_token_only_to_report_pages(tmp_path):
    page = "<html><head><title>r</title></head><body></body></html>"
    (tmp_path / "reports").mkdir()
    (tmp_path / "sub-01" / "dwi" / "reports").mkdir(parents=True)
    entry = tmp_path / "opened.html"
    pages = {
        "opened.html": True,
        "reports/index.html": True,
        "reports/01_dti.html": True,
        "sub-01/dwi/reports/01_dti.html": True,
        "sub-01/dwi/20260101_000000_pipeline_report.html": True,
        "reports/evil.html": False,
        "sub-01/dwi/evil.html": False,
        "evil.html": False,
        "index.html": False,
    }
    for name in pages:
        (tmp_path / name).write_text(page, encoding="utf-8")
    handler = partial(
        ReportHandler, directory=str(tmp_path), token="secret", entry=entry
    )
    httpd = ReportServer(("127.0.0.1", 0), handler)
    Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        for name, carries_token in pages.items():
            with urlopen(f"{base}/{name}") as response:
                served = response.read().decode()
                sandbox = response.headers.get("Content-Security-Policy")
                sniffing = response.headers.get("X-Content-Type-Options")
            assert ('name="dipy-qc-token"' in served) is carries_token, name
            assert "<title>r</title>" in served
            assert sniffing == "nosniff", name
            assert sandbox == (
                "frame-ancestors 'none'" if carries_token else "sandbox allow-scripts"
            )
    finally:
        httpd.shutdown()
        httpd.server_close()


def _request(base, *, method, path, headers=None, body=None):
    """Send one request with chosen headers; return the status and the body."""
    connection = http.client.HTTPConnection(base.removeprefix("http://"), timeout=10)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.read().decode()
    finally:
        connection.close()


def test_report_server_answers_only_requests_sent_to_its_own_address():
    with TemporaryDirectory() as out_dir:
        page = os.path.join(out_dir, "report.html")
        with open(page, "w", encoding="utf-8") as f:
            f.write("<html><head><title>r</title></head><body></body></html>")
        httpd, base = _serve(out_dir=out_dir, token="secret", entry=page)
        try:
            for method in ("GET", "HEAD", "POST"):
                status, body = _request(
                    base,
                    method=method,
                    path="/report.html" if method != "POST" else "/qc-open",
                    headers={"Host": "evil.example"},
                )
                assert status == 403
                assert "secret" not in body

            status, body = _request(base, method="GET", path="/report.html")
            assert status == 200 and "secret" in body

            forwarded = "localhost:9"
            status, body = _request(
                base, method="GET", path="/report.html", headers={"Host": forwarded}
            )
            assert status == 200

            status, _ = _request(
                base,
                method="GET",
                path="/report.html",
                headers={"Host": "evil.example:9"},
            )
            assert status == 403
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_report_server_refuses_a_launch_sent_by_a_foreign_origin(tmp_path):
    httpd, base = _serve(out_dir=str(tmp_path), token="secret")
    body = urlencode({"token": "secret", "path": "missing.nii.gz"})
    try:
        for origin in ("http://evil.example", "null", "http://127.0.0.1:1"):
            status, message = _request(
                base,
                method="POST",
                path="/qc-open",
                headers={"Origin": origin},
                body=body,
            )
            assert status == 403
            assert "does not come from a page of this report" in message

        status, message = _request(
            base,
            method="POST",
            path="/qc-open",
            headers={"Origin": base},
            body=body,
        )
        assert status == 403
        assert "missing.nii.gz" in message
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_report_server_port_cannot_be_shared_with_another_process():
    with TemporaryDirectory() as out_dir:
        httpd, _ = _serve(out_dir=out_dir, token="secret")
        try:
            with socket.socket() as other:
                other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                with pytest.raises(OSError):
                    other.bind(("127.0.0.1", httpd.server_address[1]))
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_report_server_refuses_a_negative_content_length():
    with TemporaryDirectory() as out_dir:
        httpd, base = _serve(out_dir=out_dir, token="secret")
        try:
            status, _ = _request(
                base,
                method="POST",
                path="/qc-open",
                headers={"Content-Length": "-1"},
            )
            assert status == 403
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_skyline_files_leaves_out_links_to_files_outside_the_root(tmp_path):
    out_dir = tmp_path / "report"
    out_dir.mkdir()
    inside = out_dir / "fa.nii.gz"
    outside = tmp_path / "secret.nii.gz"
    for volume in (inside, outside):
        save_nifti(str(volume), np.zeros((2, 2, 2), dtype=np.float32), np.eye(4))
    try:
        (out_dir / "linked.nii.gz").symlink_to(outside)
    except OSError:
        pytest.skip("symbolic links need a privilege on this system")

    assert report.skyline_files(root=out_dir) == {"fa.nii.gz": inside}


@pytest.mark.skipif(os.name != "nt", reason="the command is quoted for Windows shells")
def test_skyline_command_keeps_windows_shell_metacharacters_inert(tmp_path):
    folder = tmp_path / "a&b %PATH% $x ^y"
    folder.mkdir()
    volume = folder / "fa.nii.gz"
    volume.write_bytes(b"")

    command = report.skyline_command(paths=[volume])

    assert command.startswith('dipy_skyline "') and command.endswith('"')
    assert "%" not in command and "$" not in command
    assert glob.glob(command.removeprefix('dipy_skyline "').removesuffix('"')) == [
        str(volume)
    ]


PENDING = 'class="stage-badge badge-pending"'


def _reject_constant(constant):
    raise AssertionError(f"non-standard JSON constant {constant}")


def _stage_record(*, name, cli, status, duration=1.0):
    return {
        "name": name,
        "cli": cli,
        "duration": duration,
        "outputs": {},
        "qc": qc.qc_result(status=status),
    }


def _final_report(*, out_dir, config, stage_names, run_id=None, config_file=None):
    return Path(
        report.generate_html_report(
            config=config,
            config_file_path=config_file or str(out_dir / "config.toml"),
            execution_info={"execution_order": stage_names, "stages": []},
            output_path=str(out_dir / "pipeline_report.html"),
            reports_dir=str(out_dir / "reports"),
            run_id=run_id,
        )
    ).read_text(encoding="utf-8")


def test_report_escapes_user_strings(tmp_path):
    evil = "<script>alert(1)</script>"
    names = ["denoise"]
    report.write_stage_report(
        reports_dir=str(tmp_path / "reports"),
        stage_names=names,
        index=1,
        record=_stage_record(name="denoise", cli=f"dipy_x{evil}", status="PASS"),
        pipeline_name=evil,
    )
    config = {
        "General": {"name": evil, "description": evil, "author": evil},
        "io": {"out_dir": evil, "dwi": evil, "bvals": evil, "bvecs": evil},
    }
    page = _final_report(
        out_dir=tmp_path,
        config=config,
        stage_names=names,
        config_file=str(tmp_path / f"{evil}.toml"),
    )
    stage_page = (tmp_path / "reports" / "01_denoise.html").read_text(encoding="utf-8")
    for text in (page, stage_page):
        assert evil not in text
        assert html.escape(evil) in text


def test_report_links_are_relative_urls(tmp_path):
    conf_dir = tmp_path / "my conf"
    conf_dir.mkdir()
    config_file = conf_dir / "pipe#1.toml"
    config_file.write_text("", encoding="utf-8")
    out_dir = tmp_path / "out"
    names = ["denoise"]
    report.write_stage_report(
        reports_dir=str(out_dir / "reports"),
        stage_names=names,
        index=1,
        record=_stage_record(name="denoise", cli="dipy_denoise", status="PASS"),
        pipeline_name="p",
    )
    page = _final_report(
        out_dir=out_dir,
        config={"General": {"name": "p"}},
        stage_names=names,
        config_file=str(config_file),
    )
    assert 'href="../my%20conf/pipe%231.toml"' in page
    assert 'href="reports/01_denoise.html"' in page

    batch = tmp_path / "batch"
    run_dir = batch / "sub 01"
    (run_dir / "reports").mkdir(parents=True)
    (run_dir / "reports" / "index.html").write_text("", encoding="utf-8")
    path = report.generate_batch_report(
        results=[{"label": "r", "out_dir": str(run_dir), "status": "completed"}],
        output_path=str(batch / "summary.html"),
        pipeline_name="p",
        bids_dir=str(tmp_path),
    )
    assert (
        Path(path)
        .read_text(encoding="utf-8")
        .count('href="sub%2001/reports/index.html"')
        == 2
    )


def test_report_ignores_records_of_other_runs(tmp_path):
    reports_dir = str(tmp_path / "reports")
    names = ["denoise", "brain_mask"]

    def write(*, index, status, run_id):
        report.write_stage_report(
            reports_dir=reports_dir,
            stage_names=names,
            index=index,
            record=_stage_record(name=names[index - 1], cli="dipy_x", status=status),
            pipeline_name="p",
            run_id=run_id,
        )

    write(index=1, status="PASS", run_id="first")
    write(index=2, status="PASS", run_id="first")
    write(index=1, status="FAIL", run_id="second")

    records = report.load_stage_records(
        reports_dir=reports_dir, stage_names=names, run_id="second"
    )
    assert records[0]["qc"]["status"] == "FAIL"
    assert records[0]["run_id"] == "second"
    assert records[1] is None
    assert all(report.load_stage_records(reports_dir=reports_dir, stage_names=names))

    page = _final_report(
        out_dir=tmp_path, config={}, stage_names=names, run_id="second"
    )
    assert PENDING in page
    assert 'id="02_brain_mask"' not in page
    index = Path(
        report.write_index(
            reports_dir=reports_dir,
            stage_names=names,
            pipeline_name="p",
            run_id="second",
        )
    ).read_text(encoding="utf-8")
    assert PENDING in index

    page = _final_report(out_dir=tmp_path, config={}, stage_names=names)
    assert PENDING not in page
    assert 'id="02_brain_mask"' in page


def test_non_finite_values_stay_out_of_json(tmp_path):
    before = np.zeros((16, 16, 16, 2), dtype=np.float32)
    before[4:12, 4:12, 4:12] = np.random.default_rng(0).uniform(
        50, 100, size=(8, 8, 8, 2)
    )
    after = before.copy()
    after[4:12, 4:12, 4:12] *= 0.9
    paths = {}
    for name, data in (("before", before), ("after", after)):
        paths[name] = str(tmp_path / f"{name}.nii.gz")
        save_nifti(paths[name], data, np.eye(4))
    bvals = str(tmp_path / "dwi.bval")
    np.savetxt(bvals, [[0, 0]], fmt="%d")

    result = qc.run_stage_qc(
        cli="dipy_denoise",
        outputs={"out_denoised": paths["after"]},
        inputs={"input_files": paths["before"], "bvalues_files": bvals},
        io_config={},
    )
    snrs = {m["name"]: m for m in result["metrics"] if m["name"].startswith("SNR")}
    assert [m["status"] for m in snrs.values()] == ["INFO", "INFO"]
    assert [m["value"] for m in snrs.values()] == [None, None]
    json.dumps(result, allow_nan=False)

    record = {**_stage_record(name="denoise", cli="x", status="PASS"), "qc": result}
    record["duration"] = math.nan
    page = report.write_stage_report(
        reports_dir=str(tmp_path / "reports"),
        stage_names=["denoise"],
        index=1,
        record=record,
        pipeline_name="p",
    )
    text = (tmp_path / "reports" / "01_denoise.json").read_text(encoding="utf-8")
    json.loads(text, parse_constant=_reject_constant)
    assert "N/A" in Path(page).read_text(encoding="utf-8")


def _dti_phantom(out_dir):
    """Phantom plus brain mask and DTI eigenvalues/eigenvectors of a WLS fit."""
    paths = _phantom(out_dir)
    data, affine = load_nifti(paths["dwi"])
    bvals, bvecs = read_bvals_bvecs(paths["bvals"], paths["bvecs"])
    mask = data[..., 0] > 500
    fit = TensorModel(gradient_table(bvals, bvecs=bvecs)).fit(data, mask=mask)
    for name, volume in (
        ("mask", mask.astype(np.uint8)),
        ("evals", fit.evals.astype(np.float32)),
        ("evecs", fit.evecs.astype(np.float32)),
    ):
        paths[name] = str(Path(out_dir) / f"{name}.nii.gz")
        save_nifti(paths[name], volume, affine)
    return paths


def _metric_value(result, name):
    return next(m["value"] for m in result["metrics"] if m["name"] == name)


def _measure(result, key):
    return next(
        m["measures"][key] for m in result["metrics"] if key in m.get("measures", {})
    )


def test_dti_qc_uses_stage_gradients(tmp_path):
    paths = _dti_phantom(tmp_path)
    wrong_bvecs = str(tmp_path / "wrong.bvec")
    bvecs = np.loadtxt(paths["bvecs"])
    np.savetxt(wrong_bvecs, bvecs[[1, 2, 0]], fmt="%.6f")
    outputs = {"out_eval": paths["evals"], "out_evec": paths["evecs"]}
    inputs = {"input_files": paths["dwi"], "mask_files": paths["mask"]}
    name = "Tensor fit residual (median NRMSE)"

    stage = qc.run_stage_qc(
        cli="dipy_fit_dti",
        outputs=outputs,
        inputs={
            **inputs,
            "bvalues_files": paths["bvals"],
            "bvectors_files": [paths["bvecs"]],
            "b0_threshold": 50,
        },
        io_config={"bvals": paths["bvals"], "bvecs": wrong_bvecs},
    )
    io_only = qc.run_stage_qc(
        cli="dipy_fit_dti",
        outputs=outputs,
        inputs=inputs,
        io_config={"bvals": paths["bvals"], "bvecs": wrong_bvecs},
    )
    assert _statuses(stage)[name] == "PASS"
    assert _metric_value(stage, name) < _metric_value(io_only, name)


def test_dti_qc_counts_nonfinite_map_voxels(tmp_path):
    paths = _dti_phantom(tmp_path)
    mask, affine = load_nifti(paths["mask"])
    mask = mask > 0
    fa = np.where(mask, 0.3, 0).astype(np.float32)
    inputs = {"input_files": paths["dwi"], "mask_files": paths["mask"]}
    name = "Brain voxels with NaN or infinite map values"
    rules = stage_rules(cli="dipy_fit_dti")

    def check(volume):
        path = str(tmp_path / "fa.nii.gz")
        save_nifti(path, volume, affine)
        return qc.apply_rules(
            qc=qc.run_stage_qc(
                cli="dipy_fit_dti",
                outputs={"out_fa": path},
                inputs=inputs,
                io_config={},
            ),
            rules=rules,
        )

    result = check(fa)
    assert _metric_value(result, name) == "FA 0"
    assert _statuses(result)[name] == "PASS"
    assert not result["broken"]

    fa[~mask] = np.nan
    assert not check(fa)["broken"]

    inside = np.argwhere(mask)
    fa[tuple(inside[: len(inside) // 10].T)] = np.nan
    fa[tuple(inside[-1])] = np.inf
    result = check(fa)
    assert _metric_value(result, name) == f"FA {len(inside) // 10 + 1}"
    assert _statuses(result)[name] == "WARN"
    assert [r["rule"] for r in result["broken"]] == ["max_nonfinite_fraction"]


def test_dti_qc_measures_snr_in_corpus_callosum(tmp_path):
    paths = _dti_phantom(tmp_path)
    evals, affine = load_nifti(paths["evals"])
    fa = str(tmp_path / "fa.nii.gz")
    save_nifti(fa, fractional_anisotropy(evals).astype(np.float32), affine)
    outputs = {"out_fa": fa, "out_eval": paths["evals"], "out_evec": paths["evecs"]}
    inputs = {
        "input_files": paths["dwi"],
        "mask_files": paths["mask"],
        "bvalues_files": paths["bvals"],
        "bvectors_files": paths["bvecs"],
    }
    name = "b0 SNR in the corpus callosum"
    rules = stage_rules(cli="dipy_fit_dti")

    def check(dwi):
        return qc.apply_rules(
            qc=qc.run_stage_qc(
                cli="dipy_fit_dti",
                outputs=outputs,
                inputs={**inputs, "input_files": dwi},
                io_config={},
            ),
            rules=rules,
        )

    result = check(paths["dwi"])
    npt.assert_allclose(_metric_value(result, name), 1000 / (20 / np.sqrt(2)), rtol=0.2)
    assert _statuses(result)[name] == "PASS"
    shells = _metric_value(
        result, "Diffusion-weighted SNR in the corpus callosum (worst – best)"
    )
    worst, best = map(float, shells.removeprefix("b=1000: ").split(" – "))
    assert worst < best

    data, _ = load_nifti(paths["dwi"])
    rng = np.random.default_rng(3)
    data[..., :2] += rng.normal(scale=800, size=data[..., :2].shape)
    noisy = str(tmp_path / "noisy.nii.gz")
    save_nifti(noisy, data.astype(np.float32), affine)
    result = check(noisy)
    assert _metric_value(result, name) < rules["min_snr_cc_b0"]
    assert _statuses(result)[name] == "WARN"
    assert "min_snr_cc_b0" in [r["rule"] for r in result["broken"]]


def test_dti_qc_finds_corpus_callosum_on_a_permuted_grid(tmp_path):
    paths = _dti_phantom(tmp_path)
    evals, affine = load_nifti(paths["evals"])
    fa = str(tmp_path / "fa.nii.gz")
    save_nifti(fa, fractional_anisotropy(evals).astype(np.float32), affine)
    names = [
        "b0 SNR in the corpus callosum",
        "Diffusion-weighted SNR in the corpus callosum (worst – best)",
    ]

    def cc_metrics(files):
        result = qc.run_stage_qc(
            cli="dipy_fit_dti",
            outputs={
                "out_fa": files["fa"],
                "out_eval": files["evals"],
                "out_evec": files["evecs"],
            },
            inputs={
                "input_files": files["dwi"],
                "mask_files": files["mask"],
                "bvalues_files": paths["bvals"],
                "bvectors_files": files["bvecs"],
            },
            io_config={},
        )
        return [_metric_value(result, name) for name in names]

    ras = {**paths, "fa": fa}
    perm = [2, 0, 1]
    permuted_affine = affine.copy()
    permuted_affine[:3, :3] = affine[:3, perm]
    permuted_affine[:3, 0] *= -1
    shape = load_nifti(paths["dwi"])[0].shape
    permuted_affine[:3, 3] -= permuted_affine[:3, 0] * (shape[perm[0]] - 1)
    permuted = {}
    for key in ("dwi", "mask", "evals", "evecs", "fa"):
        volume, _ = load_nifti(ras[key])
        volume = np.moveaxis(volume, perm, [0, 1, 2])[::-1]
        if key == "evecs":
            volume = volume[..., perm, :]
            volume[..., 0, :] *= -1
        permuted[key] = str(tmp_path / f"permuted_{key}.nii.gz")
        save_nifti(permuted[key], volume, permuted_affine)
    bvecs = np.loadtxt(paths["bvecs"])[perm]
    bvecs[0] *= -1
    permuted["bvecs"] = str(tmp_path / "permuted.bvec")
    np.savetxt(permuted["bvecs"], bvecs, fmt="%.6f")

    expected = cc_metrics(ras)
    found = cc_metrics(permuted)
    npt.assert_allclose(found[0], expected[0], rtol=1e-5)
    assert found[1] == expected[1]


def test_dti_residual_matches_full_volume_computation(tmp_path):
    paths = _dti_phantom(tmp_path)
    result = qc.run_stage_qc(
        cli="dipy_fit_dti",
        outputs={"out_eval": paths["evals"], "out_evec": paths["evecs"]},
        inputs={"input_files": paths["dwi"], "mask_files": paths["mask"]},
        io_config={"bvals": paths["bvals"], "bvecs": paths["bvecs"]},
    )

    data = load_nifti(paths["dwi"])[0].astype(np.float32)
    mask = load_nifti(paths["mask"])[0] > 0
    evals = load_nifti(paths["evals"])[0].astype(np.float32)
    evecs = load_nifti(paths["evecs"])[0].astype(np.float32)
    bvals, bvecs = read_bvals_bvecs(paths["bvals"], paths["bvecs"])
    b0 = np.flatnonzero(bvals <= 50)
    s0 = data[..., b0].mean(-1)
    params = np.concatenate([evals, evecs.reshape(evecs.shape[:3] + (9,))], axis=-1)
    gtab = gradient_table(bvals, bvecs=bvecs, b0_threshold=50)
    predicted = np.zeros_like(data)
    predicted[mask] = tensor_prediction(params[mask], gtab, s0[mask])
    measured, model = data[mask], predicted[mask]
    measured = measured / np.maximum(measured[:, b0].mean(-1, keepdims=True), 1e-6)
    model = model / np.maximum(model[:, b0].mean(-1, keepdims=True), 1e-6)
    nrmse = np.sqrt(np.mean((model - measured) ** 2, axis=-1)) / np.maximum(
        measured.mean(axis=-1), 1e-6
    )
    nrmse_map = np.zeros(mask.shape, dtype=np.float32)
    nrmse_map[mask] = nrmse
    expected = float(np.nanmedian(nrmse_map[mask]))

    npt.assert_equal(
        _metric_value(result, "Tensor fit residual (median NRMSE)"), expected
    )


def test_foreground_mask_of_a_constant_volume():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for value in (0.0, 3.5):
            mask = qc.foreground_mask(volume=np.full((4, 4, 4), value))
            npt.assert_equal(mask.any(), False)
    volume = np.zeros((4, 4, 4))
    volume[1:3, 1:3, 1:3] = 10
    npt.assert_equal(qc.foreground_mask(volume=volume), volume > 0)


def test_force_qc_uses_stage_bvals(tmp_path):
    paths = _dti_phantom(tmp_path)
    result = qc.run_stage_qc(
        cli="dipy_fit_force",
        outputs={"out_predicted_signal": paths["dwi"]},
        inputs={
            "input_files": paths["dwi"],
            "mask_files": paths["mask"],
            "bvalues_files": paths["bvals"],
        },
        io_config={},
    )
    assert result["status"] != "ERROR", result["error"]
    npt.assert_equal(_metric_value(result, "Signal matching error (median NRMSE)"), 0.0)


@pytest.mark.parametrize(
    "cli, key", [("dipy_correct_biasfield", "corrected"), ("dipy_reslice", "resliced")]
)
def test_nonfinite_metric_flags_nan_voxels(tmp_path, cli, key):
    paths = _phantom(tmp_path)
    data, affine = load_nifti(paths["dwi"])
    name = "Non-finite voxels (NaN or infinite)"

    def check(volume):
        out = str(tmp_path / f"{key}.nii.gz")
        save_nifti(out, volume.astype(np.float32), affine)
        result = qc.run_stage_qc(
            cli=cli,
            outputs={f"out_{key}": out},
            inputs={"input_files": paths["dwi"], "bvalues_files": paths["bvals"]},
            io_config={},
        )
        assert result["status"] != "ERROR", result["error"]
        return result

    clean = check(data)
    assert _metric_value(clean, name) == 0
    assert _statuses(clean)[name] == "PASS"
    data[3, 4, 5, 6], data[1, 1, 1, 7] = np.nan, np.inf
    broken = check(data)
    assert _metric_value(broken, name) == 2
    assert _statuses(broken)[name] == "FAIL"


def test_bias_correction_qc_measures_the_bias_field(tmp_path):
    paths = _phantom(tmp_path)
    data, affine = load_nifti(paths["dwi"])
    head = qc.foreground_mask(volume=data[..., :2].mean(-1))
    field = np.broadcast_to(
        np.linspace(1.0, 2.0, data.shape[0])[:, None, None], data.shape[:3]
    ).copy()

    def bias_range(field):
        save_nifti(str(tmp_path / "field.nii.gz"), field.astype(np.float32), affine)
        save_nifti(str(tmp_path / "corrected.nii.gz"), data / field[..., None], affine)
        result = qc.run_stage_qc(
            cli="dipy_correct_biasfield",
            outputs={
                "out_corrected": str(tmp_path / "corrected.nii.gz"),
                "out_bias_field": str(tmp_path / "field.nii.gz"),
            },
            inputs={"input_files": paths["dwi"], "bvalues_files": paths["bvals"]},
            io_config={},
        )
        assert result["status"] != "ERROR", result["error"]
        ratio = _metric_value(result, "Bias field range (foreground)")
        npt.assert_almost_equal(_measure(result, "bias_range"), ratio)
        return ratio

    smooth = bias_range(field)
    assert 1.5 < smooth < 2.0
    # a few voxels at the edge of the head do not set it: their max / min is 20
    field.flat[np.flatnonzero(head)[: head.sum() // 200]] = 20.0
    npt.assert_allclose(bias_range(field), smooth, rtol=0.05)


def test_force_qc_measures_multi_fiber_white_matter(tmp_path):
    paths = _dti_phantom(tmp_path)
    _, affine = load_nifti(paths["mask"])
    shape = load_nifti(paths["mask"])[0].shape
    fa = np.zeros(shape, dtype=np.float32)
    fa[:12] = 0.6
    fa[12:] = 0.1
    fibers = np.ones(shape, dtype=np.float32)
    fibers[:6] = 2
    fibers[12:] = 3
    outputs = {}
    for name, volume in (("fa", fa), ("num_fibers", fibers)):
        outputs[f"out_{name}"] = str(tmp_path / f"{name}.nii.gz")
        save_nifti(outputs[f"out_{name}"], volume, affine)
    result = qc.run_stage_qc(
        cli="dipy_fit_force",
        outputs=outputs,
        inputs={"input_files": paths["dwi"], "mask_files": paths["mask"]},
        io_config={},
    )
    assert result["status"] != "ERROR", result["error"]
    mask = load_nifti(paths["mask"])[0] > 0
    expected = mask[:6].sum() / mask[:12].sum()
    npt.assert_almost_equal(_measure(result, "multi_fiber_fraction"), expected)
    fa_min = qc.QC_THRESHOLDS["white_matter_fa"]
    name = f"White matter voxels (FA > {fa_min:g}) with 2+ fibers"
    npt.assert_almost_equal(_metric_value(result, name), 100 * expected)


def test_label_bundles_qc_counts_bundles_lost_in_native_space(tmp_path):
    ref = str(tmp_path / "ref.nii.gz")
    save_nifti(ref, np.zeros((40, 40, 40), dtype=np.float32), np.eye(4))
    line = np.linspace(0, 30, 31)
    bundle = [np.c_[line, np.full(31, y), np.full(31, 5.0)] for y in range(12)]
    out_dir = tmp_path / "org_bundles"
    out_dir.mkdir()
    for name, size in (("AF_L", 12), ("CST_R", 3)):
        _save_streamlines(
            path=out_dir / f"{name}__recognized_orig.trx",
            streamlines=bundle[:size],
            reference=ref,
        )
    labels = []
    for name in ("AF_L", "CST_R", "UF_L"):
        labels.append(tmp_path / f"{name}__labels.npy")
        np.save(labels[-1], np.arange(12 if name != "UF_L" else 4))

    result = qc.run_stage_qc(
        cli="dipy_labelsbundles",
        outputs={"out_dir": str(out_dir)},
        inputs={"labels_files": str(tmp_path / "*__labels.npy")},
        io_config={},
    )
    assert result["status"] != "ERROR", result["error"]
    name = "Recognized bundles lost in native space"
    assert _metric_value(result, name) == 1
    assert _statuses(result)[name] == "WARN"
    assert _measure(result, "missing_bundles") == 1


def test_median_otsu_gets_brain_mask_qc(tmp_path):
    paths = _dti_phantom(tmp_path)
    result = qc.run_stage_qc(
        cli="dipy_median_otsu",
        outputs={"out_mask": paths["mask"], "out_masked": paths["dwi"]},
        inputs={"input_files": paths["dwi"], "bvalues_files": [paths["bvals"]]},
        io_config={},
    )
    assert result["status"] != "ERROR", result["error"]
    assert _statuses(result)["Connected components"] == "PASS"
    npt.assert_equal(
        _metric_value(result, "Masking method"), qc.MASK_METHOD_LABELS["median_otsu"]
    )


def test_b0_extraction_qc_on_3d_input(tmp_path):
    volume = np.zeros((16, 16, 16), dtype=np.float32)
    volume[4:12, 4:12, 4:12] = np.linspace(100, 200, 8)[None, None, :]
    path = str(tmp_path / "b0.nii.gz")
    save_nifti(path, volume, np.eye(4))
    bvals = str(tmp_path / "b0.bval")
    np.savetxt(bvals, [[0]], fmt="%d")
    result = qc.run_stage_qc(
        cli="dipy_extract_b0",
        outputs={},
        inputs={"input_files": path},
        io_config={"bvals": bvals},
    )
    npt.assert_almost_equal(_metric_value(result, "CV of b0 mean intensity"), 0)


def _extracted_dir(streamlines):
    """Folder a compressed ``.trx`` was extracted to, from its memmap."""
    return Path(streamlines._data.filename).parent


def test_trx_tractograms_are_closed(tmp_path):
    ref = str(tmp_path / "ref.nii.gz")
    save_nifti(ref, np.zeros((40, 40, 40), dtype=np.float32), np.eye(4))
    line = np.linspace(0, 30, 31)
    streamlines = [np.c_[line, np.full(31, y), np.full(31, 5.0)] for y in range(12)]
    sft = StatefulTractogram(streamlines, ref, Space.RASMM)
    path = str(tmp_path / "tracts.trx")
    tmm.save(tmm.TrxFile.from_sft(sft), path, compression_standard=zipfile.ZIP_DEFLATED)

    with qc._open_streamlines(path=path) as loaded:
        assert len(loaded) == 12
        extracted = _extracted_dir(loaded)
        assert extracted.name.startswith("trx_")
        assert extracted.is_dir()
    assert not extracted.exists()

    result = qc.run_stage_qc(
        cli="dipy_track", outputs={"out_tractogram": path}, inputs={}, io_config={}
    )
    assert _statuses(result)["Streamlines"] == "PASS"


def test_qc_reads_files_with_glob_characters(tmp_path):
    folder = tmp_path / ("sub[01]" if os.name == "nt" else "sub[01]*?")
    folder.mkdir()
    paths = _dti_phantom(folder)
    result = qc.run_stage_qc(
        cli="dipy_brain_mask",
        outputs={"out_mask": paths["mask"]},
        inputs={"input_files": paths["dwi"], "bvalues_files": paths["bvals"]},
        io_config={},
    )
    assert result["status"] != "ERROR", result["error"]
    assert _statuses(result)["Connected components"] == "PASS"


def test_streamlines_of_every_format_are_in_rasmm(tmp_path):
    affine = np.array(
        [[2.0, 0, 0, -30], [0, 1.5, 0, -20], [0, 0, 2.5, -10], [0, 0, 0, 1]]
    )
    ref = str(tmp_path / "ref.nii.gz")
    save_nifti(ref, np.zeros((40, 40, 40), dtype=np.float32), affine)
    line = np.linspace(0, 30, 31)
    streamlines = [np.c_[line, np.full(31, y), np.full(31, 5.0)] for y in range(12)]
    streamlines += [np.c_[np.full(4, 5.0), np.full(4, 5.0), [0, 1, 2, 3.0]]] * 3

    results = {}
    for ext in ("trk", "tck", "trx"):
        path = _save_streamlines(
            path=tmp_path / f"tracts.{ext}", streamlines=streamlines, reference=ref
        )
        with qc._open_streamlines(path=path) as loaded:
            npt.assert_allclose(
                np.concatenate(list(loaded)), np.concatenate(streamlines), atol=1e-4
            )
        result = qc.run_stage_qc(
            cli="dipy_track", outputs={"out_tractogram": path}, inputs={}, io_config={}
        )
        assert result["status"] != "ERROR", result["error"]
        results[ext] = {m["name"]: m["value"] for m in result["metrics"]}
    assert results["tck"] == results["trk"] == results["trx"]


def _b0_last_pair(tmp_path):
    """Before/after DWI pair whose only b0 is the last volume.

    The b0 is identical in both files while the first, diffusion-weighted
    volume is not, so a QC that misses the b-values and falls back on
    volume 0 sees a difference that the b0 does not have.
    """
    rng = np.random.default_rng(0)
    before = np.zeros((16, 16, 16, 2), dtype=np.float32)
    before[4:12, 4:12, 4:12, 0] = rng.uniform(50, 100, size=(8, 8, 8))
    before[4:12, 4:12, 4:12, 1] = 100
    after = before.copy()
    after[4:12, 4:12, 4:12, 0] = rng.uniform(50, 100, size=(8, 8, 8))
    paths = {}
    for name, data in (("before", before), ("after", after)):
        paths[name] = str(tmp_path / f"{name}.nii.gz")
        save_nifti(paths[name], data, np.eye(4))
    paths["bvals"] = str(tmp_path / "dwi.bval")
    np.savetxt(paths["bvals"], [[1000, 0]], fmt="%d")
    return paths


def test_qc_reads_workflow_specific_bval_names(tmp_path):
    paths = _b0_last_pair(tmp_path)
    result = qc.run_stage_qc(
        cli="dipy_denoise_patch2self",
        outputs={"out_denoised": paths["after"]},
        inputs={"input_files": paths["before"], "bval_files": paths["bvals"]},
        io_config={},
    )
    npt.assert_almost_equal(_metric_value(result, "SSIM before/after (mean b0)"), 1)

    result = qc.run_stage_qc(
        cli="dipy_correct_biasfield",
        outputs={"out_corrected": paths["after"]},
        inputs={"input_files": paths["before"], "bval": paths["bvals"]},
        io_config={},
    )
    npt.assert_almost_equal(
        _metric_value(result, "Intensity CV before (foreground)"), 0
    )


def test_qc_gradient_names_match_workflows():
    params = {
        cli: set(inspect.signature(_flow_class(cli).run).parameters)
        for cli in qc.QC_FUNCS
    }
    for cli, names in params.items():
        bvals = [p for p in names if p.startswith("bval")]
        bvecs = [p for p in names if p.startswith("bvec") and p != "bvecs_tol"]
        assert set(bvals) <= set(qc.BVAL_PARAMS), cli
        assert set(bvecs) <= set(qc.BVEC_PARAMS), cli


def test_bundle_names_with_glob_characters_in_atlas_dir(tmp_path):
    ref = str(tmp_path / "ref.nii.gz")
    save_nifti(ref, np.zeros((40, 40, 40), dtype=np.float32), np.eye(4))
    line = np.linspace(0, 30, 31)
    bundle = [np.c_[line, np.full(31, y), np.full(31, 5.0)] for y in range(12)]
    atlas_dir = tmp_path / "atlas[v1]"
    atlas_dir.mkdir()
    (atlas_dir / "AF_L.trk").touch()
    rec_dir = tmp_path / "rec_bundles"
    rec_dir.mkdir()
    _save_streamlines(
        path=rec_dir / "moved_AF_L__recognized.trx", streamlines=bundle, reference=ref
    )

    result = qc.run_stage_qc(
        cli="dipy_recobundles",
        outputs={"out_dir": str(rec_dir)},
        inputs={},
        io_config={"bundle_atlas_dir": str(atlas_dir)},
    )
    assert _statuses(result) == {
        "Bundles with at least 10 streamlines": "PASS",
        "AF_L (mean length 30 mm)": "PASS",
    }

    result = qc.run_stage_qc(
        cli="dipy_recobundles",
        outputs={"out_dir": str(rec_dir)},
        inputs={},
        io_config={},
    )
    assert _statuses(result) == {
        "Bundles with at least 10 streamlines": "PASS",
        "moved_AF_L (mean length 30 mm)": "PASS",
    }


def test_truncated_stage_record_is_pending(tmp_path):
    reports_dir = tmp_path / "reports"
    names = ["denoise", "brain_mask"]
    for index, name in enumerate(names, start=1):
        report.write_stage_report(
            reports_dir=str(reports_dir),
            stage_names=names,
            index=index,
            record=_stage_record(name=name, cli="dipy_x", status="PASS"),
            pipeline_name="p",
        )
    record = reports_dir / "02_brain_mask.json"
    record.write_text(record.read_text()[:20], encoding="utf-8")
    assert not list(reports_dir.glob("*.tmp"))

    records = report.load_stage_records(reports_dir=str(reports_dir), stage_names=names)
    assert records[0] is not None and records[1] is None
    page = _final_report(out_dir=tmp_path, config={}, stage_names=names)
    assert PENDING in page


def test_info_qc_reports_gradients_and_acquisition(tmp_path):
    paths = _phantom(tmp_path)
    sidecar = tmp_path / "dwi.json"
    sidecar.write_text(
        json.dumps({"Manufacturer": "GE", "EchoTime": 0.089, "SliceTiming": [0, 1]}),
        encoding="utf-8",
    )
    result = qc.run_stage_qc(
        cli="dipy_info",
        outputs={},
        inputs={"input_files": [paths["dwi"], paths["bvals"], paths["bvecs"]]},
        io_config={},
    )
    assert result["status"] == "PASS", result["error"]
    assert _metric_value(result, "Shells") == "b=0 × 2, b=1000 × 12"
    assert _metric_value(result, "b0 volumes") == 2
    assert _metric_value(result, "Distinct gradient directions") == 12
    assert _metric_value(result, "Acquisition: Manufacturer") == "GE"
    npt.assert_almost_equal(_metric_value(result, "Acquisition: Echo time (TE)"), 89)
    assert not any("SliceTiming" in m["name"] for m in result["metrics"])
    assert "2 b0 and 12 diffusion-weighted" in result["summary"]
    assert "acquired on GE (TE 89 ms)" in result["summary"]

    short = str(tmp_path / "short.bval")
    np.savetxt(short, np.zeros((1, 3)), fmt="%d")
    result = qc.run_stage_qc(
        cli="dipy_info",
        outputs={},
        inputs={"input_files": [paths["dwi"], short]},
        io_config={},
    )
    assert _statuses(result)["b-values"] == "FAIL"


def test_info_qc_measures_neighboring_dwi_correlation(tmp_path):
    paths = _phantom(tmp_path)
    inputs = {"input_files": [paths["dwi"], paths["bvals"], paths["bvecs"]]}
    name = "Neighboring DWI correlation (NDC)"
    rules = stage_rules(cli="dipy_info")

    result = qc.apply_rules(
        qc=qc.run_stage_qc(cli="dipy_info", outputs={}, inputs=inputs, io_config={}),
        rules=rules,
    )
    ndc = _metric_value(result, name)
    assert ndc >= qc.QC_THRESHOLDS["ndc"]
    assert _statuses(result)[name] == "PASS"
    assert not result["broken"]

    scaled = str(tmp_path / "scaled.bvec")
    np.savetxt(scaled, 2 * np.loadtxt(paths["bvecs"]), fmt="%.6f")
    result = qc.run_stage_qc(
        cli="dipy_info",
        outputs={},
        inputs={"input_files": [paths["dwi"], paths["bvals"], scaled]},
        io_config={},
    )
    npt.assert_almost_equal(_metric_value(result, name), ndc)

    data, affine = load_nifti(paths["dwi"])
    rng = np.random.default_rng(0)
    data[..., 2:] = rng.permuted(data[..., 2:].reshape(-1, 12), axis=0).reshape(
        data[..., 2:].shape
    )
    shuffled = str(tmp_path / "shuffled.nii.gz")
    save_nifti(shuffled, data, affine)
    result = qc.apply_rules(
        qc=qc.run_stage_qc(
            cli="dipy_info",
            outputs={},
            inputs={"input_files": [shuffled, paths["bvals"], paths["bvecs"]]},
            io_config={},
        ),
        rules=rules,
    )
    assert _metric_value(result, name) < rules["min_ndc"]
    assert _statuses(result)[name] == "WARN"
    assert "min_ndc" in [r["rule"] for r in result["broken"]]


def test_info_qc_flags_outlier_slices(tmp_path):
    paths = _phantom(tmp_path)
    data, affine = load_nifti(paths["dwi"])
    brain = data[..., 0] > 500
    rng = np.random.default_rng(1)
    data[..., 2:] = brain[..., None] * 450 + np.abs(
        rng.normal(scale=20, size=data[..., 2:].shape)
    )
    name = "Volumes with outlier slices (dropout or spikes)"
    rules = stage_rules(cli="dipy_info")

    def broken(result):
        return [r["rule"] for r in result["broken"]]

    def check(volume, sidecar=None):
        path = tmp_path / "dwi.nii.gz"
        save_nifti(str(path), volume, affine)
        json_path = tmp_path / "dwi.json"
        json_path.unlink(missing_ok=True)
        if sidecar:
            json_path.write_text(json.dumps(sidecar), encoding="utf-8")
        return qc.apply_rules(
            qc=qc.run_stage_qc(
                cli="dipy_info",
                outputs={},
                inputs={"input_files": [str(path), paths["bvals"], paths["bvecs"]]},
                io_config={},
            ),
            rules=rules,
        )

    result = check(data)
    assert _metric_value(result, name) == "none"
    assert _statuses(result)[name] == "PASS"

    dropout = data.copy()
    dropout[:, :, 8, 5] *= 0.4
    result = check(dropout)
    assert _metric_value(result, name) == "5 (slice 8)"
    assert _statuses(result)[name] == "WARN"
    assert "max_slice_outlier_fraction" not in broken(result)

    dropout[:, :, 7, 9] *= 1.6
    assert _metric_value(check(dropout), name) == "5 (slice 8); 9 (slice 7)"

    dropout[:, :, 4:12, 2:] *= 0.4
    dropout[..., 2:4] = data[..., 2:4]
    result = check(dropout)
    assert "max_slice_outlier_fraction" in broken(result)

    sagittal = data.copy()
    sagittal[12, :, :, 5] *= 0.4
    assert _metric_value(check(sagittal), name) == "none"
    result = check(sagittal, sidecar={"SliceEncodingDirection": "i-"})
    assert _metric_value(result, name) == "5 (slice 12)"


def test_info_qc_with_a_trace_weighted_volume(tmp_path):
    # GE scanners append the trace-weighted image: b > 0 with a zero b-vector
    paths = _phantom(tmp_path)
    data, affine = load_nifti(paths["dwi"])
    bvals, bvecs = read_bvals_bvecs(paths["bvals"], paths["bvecs"])
    brain = data[..., 0] > 500
    rng = np.random.default_rng(1)
    data[..., 2:] = brain[..., None] * 450 + np.abs(
        rng.normal(scale=20, size=data[..., 2:].shape)
    )
    data[:, :, 8, 5] *= 0.4
    data = np.insert(data, 2, data[..., 3:].mean(axis=-1), axis=-1)
    bvals, bvecs = np.insert(bvals, 2, 1000), np.insert(bvecs, 2, 0, axis=0)
    dwi = tmp_path / "trace.nii.gz"
    save_nifti(str(dwi), data, affine)
    np.savetxt(tmp_path / "trace.bval", bvals[None], fmt="%d")
    np.savetxt(tmp_path / "trace.bvec", bvecs.T, fmt="%.6f")
    result = qc.run_stage_qc(
        cli="dipy_info",
        outputs={},
        inputs={
            "input_files": [
                str(dwi),
                str(tmp_path / "trace.bval"),
                str(tmp_path / "trace.bvec"),
            ]
        },
        io_config={},
    )
    assert result["status"] != "ERROR", result["error"]
    assert _metric_value(result, "Trace-weighted volumes") == 1
    assert _metric_value(result, "Distinct gradient directions") == 12
    assert _metric_value(result, "Non-unit b-vectors (diffusion-weighted)") == 0
    assert _metric_value(result, "Shells") == "b=0 × 2, b=1000 × 12"
    assert np.isfinite(_metric_value(result, "Neighboring DWI correlation (NDC)"))
    name = "Volumes with outlier slices (dropout or spikes)"
    assert _metric_value(result, name) == "6 (slice 8)"
    assert "2 b0, 12 diffusion-weighted and 1 trace-weighted" in result["summary"]


def test_denoise_qc_names_the_algorithm(tmp_path):
    paths = _phantom(tmp_path)
    inputs = {"input_files": paths["dwi"], "bvalues_files": paths["bvals"]}
    outputs = {"out_denoised": paths["dwi"]}
    result = qc.run_stage_qc(
        cli="dipy_denoise", outputs=outputs, inputs=inputs, io_config={}
    )
    assert _metric_value(result, "Denoising algorithm") == "MP-PCA"
    assert result["summary"].startswith("Denoised with MP-PCA (12 diffusion")

    result = qc.run_stage_qc(
        cli="dipy_denoise",
        outputs=outputs,
        inputs={**inputs, "method": "nlmeans"},
        io_config={},
    )
    assert _metric_value(result, "Denoising algorithm") == "Non-local means"
    result = qc.run_stage_qc(
        cli="dipy_denoise_patch2self", outputs=outputs, inputs=inputs, io_config={}
    )
    assert _metric_value(result, "Denoising algorithm") == "Patch2Self"


def _write_motion_affines(path, affines):
    """Write per-volume affines the way dipy_correct_motion does."""
    save_affines(path, np.moveaxis(np.asarray(affines), 0, -1))


def test_motion_qc_explains_head_motion(tmp_path):
    affines = [np.eye(4) for _ in range(6)]
    for k in range(1, 6):
        affines[k][:3, 3] = [0.0513 * k, 0, 0]
    affines[4][:3, 3] = [0.1123, 1.2345, 0]
    path = str(tmp_path / "affine.txt")
    _write_motion_affines(path, affines)
    npt.assert_allclose(np.moveaxis(load_affines(path), -1, 0), affines)

    result = qc.run_stage_qc(
        cli="dipy_correct_motion",
        outputs={"out_affine": path},
        inputs={},
        io_config={},
    )
    statuses = _statuses(result)
    assert _metric_value(result, "Volumes that moved more than 0.5 mm") == "4, 5"
    assert "volume 0)" in _metric_value(result, "Largest head rotation")
    assert statuses["Volumes that moved more than 0.5 mm"] == "WARN"
    assert statuses["Largest head shift"] == "PASS"
    assert all(m.get("help") for m in result["metrics"])
    assert result["summary"].startswith("Volumes 4, 5 moved more than 0.5 mm")
    assert "two decimals" not in result["summary"]

    rounded = str(tmp_path / "rounded.txt")
    with open(rounded, "w") as f:
        for affine_slice in np.moveaxis(np.asarray(affines), 0, -1):
            np.savetxt(f, affine_slice, fmt="%-7.2f")
    result = qc.run_stage_qc(
        cli="dipy_correct_motion",
        outputs={"out_affine": rounded},
        inputs={},
        io_config={},
    )
    assert _statuses(result)["Mean framewise displacement"] == "INFO"
    assert "two decimals" in result["summary"]
    checked = qc.apply_rules(qc=result, rules={"max_mean_fd_mm": 1.0})
    assert checked["rules"][0]["ok"] is None


@pytest.mark.parametrize("cli", ["dipy_correct_motion", "dipy_correct_eddy"])
def test_motion_qc_mean_framewise_displacement_rule(tmp_path, cli):
    affines = [np.eye(4) for _ in range(5)]
    for k in range(1, 5):
        affines[k][:3, 3] = [2.3123 * (k % 2), 0, 0]
    path = str(tmp_path / "affine.txt")
    _write_motion_affines(path, affines)
    result = qc.apply_rules(
        qc=qc.run_stage_qc(
            cli=cli,
            outputs={"out_affine": path},
            inputs={},
            io_config={},
        ),
        rules=stage_rules(cli=cli),
    )
    npt.assert_almost_equal(
        _metric_value(result, "Mean framewise displacement"), 2.3123
    )
    assert _statuses(result)["Mean framewise displacement"] == "WARN"
    assert "max_mean_fd_mm" in [r["rule"] for r in result["broken"]]


def test_motion_qc_checks_bvecs_follow_the_rotation(tmp_path):
    theta = np.radians(8.0)
    rotation = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )
    affines = [np.eye(4) for _ in range(5)]
    for k in range(2, 5):
        affines[k][:3, :3] = rotation
    affine_path = str(tmp_path / "affine.txt")
    _write_motion_affines(affine_path, affines)
    bvals = np.array([0, 1000, 1000, 1000, 1000])
    bvecs = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1.0]])
    norms = np.array([1, 1.0006, 0.9997, 1.0005, 0.9998])
    np.savetxt(tmp_path / "dwi.bval", bvals[None])
    np.savetxt(tmp_path / "dwi.bvec", (bvecs * norms[:, None]).T)
    rotated = bvecs.copy()
    rotated[2:] = bvecs[2:] @ rotation
    inputs = {
        "bvalues_files": str(tmp_path / "dwi.bval"),
        "bvectors_files": str(tmp_path / "dwi.bvec"),
    }

    def check(written):
        out_bvecs = tmp_path / "moved.bvec"
        np.savetxt(out_bvecs, written.T)
        result = qc.apply_rules(
            qc=qc.run_stage_qc(
                cli="dipy_correct_motion",
                outputs={"out_affine": affine_path, "out_bvecs": str(out_bvecs)},
                inputs=inputs,
                io_config={},
            ),
            rules=stage_rules(cli="dipy_correct_motion"),
        )
        assert result["status"] != "ERROR", result["error"]
        return result

    good = check(rotated)
    assert _metric_value(good, "b-vectors follow the head rotation") < 1e-3
    assert "bvecs_reoriented" not in [r["rule"] for r in good["broken"]]
    bad = check(bvecs)
    npt.assert_almost_equal(
        _metric_value(bad, "b-vectors follow the head rotation"), 8.0, decimal=3
    )
    assert "bvecs_reoriented" in [r["rule"] for r in bad["broken"]]


@pytest.mark.parametrize("det_sign", [-1.0, 1.0])
def test_eddy_qc_reads_bvecs_in_the_frame_of_bvec_files(tmp_path, det_sign):
    # .bvec files follow the voxel axes, the first component negated when the
    # determinant of the affine is positive: a rotation about z turns the
    # other way there for either sign
    shape = (24, 24, 16)
    bvals = np.array([0.0, 0.0] + [1000.0] * 8)
    rng = np.random.default_rng(3)
    bvecs = rng.standard_normal((3, 10))
    bvecs /= np.linalg.norm(bvecs, axis=0)
    bvecs[:, :2] = 0
    series = _dwi_series(shape, bvals)
    rotation = _rotation_about_center(shape, 6.0)
    for v in (5, 6, 7):
        series[..., v] = _moved(series[..., v].copy(), rotation)
    dwi = tmp_path / "dwi.nii.gz"
    save_nifti(dwi, series.astype(np.float32), np.diag([2.0 * det_sign, 2, 2, 1]))
    np.savetxt(tmp_path / "dwi.bval", bvals[None], fmt="%d")
    np.savetxt(tmp_path / "dwi.bvec", bvecs, fmt="%.6f")
    inputs = {
        "bvalues_files": str(tmp_path / "dwi.bval"),
        "bvectors_files": str(tmp_path / "dwi.bvec"),
    }
    flow = EddyCorrectionFlow()
    flow.run(dwi, *inputs.values(), pe_axis=1, num_processes=1, out_dir=tmp_path)

    result = qc.apply_rules(
        qc=qc.run_stage_qc(
            cli="dipy_correct_eddy",
            outputs=flow.last_generated_outputs,
            inputs=inputs,
            io_config={},
        ),
        rules=stage_rules(cli="dipy_correct_eddy"),
    )
    assert result["status"] != "ERROR", result["error"]
    assert re.search(r"volume [567]\)", _metric_value(result, "Largest head rotation"))
    assert _metric_value(result, "b-vectors follow the head rotation") < 0.1
    assert "bvecs_reoriented" not in [r["rule"] for r in result["broken"]]


def test_eddy_qc_measures_the_raw_dwi_with_the_eddy_transforms(tmp_path):
    shape = (24, 24, 16)
    bvals = np.array([0.0, 0.0, 0.0] + [1000.0] * 8)
    rng = np.random.default_rng(3)
    bvecs = rng.standard_normal((3, 11))
    bvecs /= np.linalg.norm(bvecs, axis=0)
    bvecs[:, :3] = 0
    series = _dwi_series(shape, bvals) + rng.normal(0, 0.3, shape + (11,))
    rotation = _rotation_about_center(shape, 8.0)
    for v in (5, 6, 7, 8):
        series[..., v] = _moved(series[..., v].copy(), rotation)
    affine = np.diag([2.0, 2, 2, 1])
    raw, smooth = tmp_path / "raw.nii.gz", tmp_path / "smooth.nii.gz"
    save_nifti(raw, series.astype(np.float32), affine)
    # stands for the denoised series the correction runs on
    save_nifti(smooth, gaussian_filter(series, (1, 1, 1, 0)), affine)
    np.savetxt(tmp_path / "dwi.bval", bvals[None], fmt="%d")
    np.savetxt(tmp_path / "dwi.bvec", bvecs, fmt="%.6f")
    inputs = {
        "input_files": str(smooth),
        "bvalues_files": str(tmp_path / "dwi.bval"),
        "bvectors_files": str(tmp_path / "dwi.bvec"),
        "pe_axis": 1,
    }
    flow = EddyCorrectionFlow()
    flow.run(
        str(smooth), *list(inputs.values())[1:3], pe_axis=1, num_processes=1,
        out_dir=tmp_path,
    )  # fmt: skip
    outputs = flow.last_generated_outputs

    def check(io_config):
        result = qc.run_stage_qc(
            cli="dipy_correct_eddy", outputs=outputs, inputs=inputs, io_config=io_config
        )
        assert result["status"] != "ERROR", result["error"]
        return result

    name = "NDC of the raw DWI after eddy correction"
    assert name not in _statuses(check({}))
    result = check({"dwi": str(raw)})
    metric = next(m for m in result["metrics"] if m["name"] == name)
    ndc_raw = float(re.search(r"Raw DWI: ([0-9.]*[0-9])", metric["help"]).group(1))
    assert metric["value"] > ndc_raw + 0.01
    assert metric["value"] < 0.999
    shells = _metric_value(
        result, "SNR and CNR per shell (raw DWI after eddy correction)"
    )
    assert re.fullmatch(r"b=1000: SNR [0-9.]+, CNR [0-9.]+", shells)
    assert 0 <= _measure(result, "eddy_slice_outlier_fraction") <= 1


def _off_center_head(path):
    """Write a b0 whose head sits off the grid centre; return its centroid."""
    shape, grid = (20, 24, 16), np.diag([2.0, 2.0, 2.0, 1.0])
    grid[:3, 3] = [30, -80, 10]
    ijk = np.indices(shape)
    head = np.sum((ijk - np.array([6, 7, 5])[:, None, None, None]) ** 2, axis=0) <= 9
    series = np.repeat((1000.0 * head)[..., None], 5, axis=-1)
    save_nifti(path, series.astype(np.float32), grid)
    return nib.affines.apply_affine(grid, np.argwhere(head).mean(axis=0))


def _motion_qc(*, tmp_path, cli, image_key, moved, affines):
    path = str(tmp_path / "affine.txt")
    _write_motion_affines(path, affines)
    return qc.apply_rules(
        qc=qc.run_stage_qc(
            cli=cli,
            outputs={"out_affine": path, image_key: moved},
            inputs={},
            io_config={},
        ),
        rules=stage_rules(cli=cli),
    )


@pytest.mark.parametrize(
    "cli, image_key",
    [("dipy_correct_motion", "out_moved"), ("dipy_correct_eddy", "out_corrected")],
)
def test_motion_qc_ignores_eddy_scaling_about_the_isocenter(tmp_path, cli, image_key):
    # eddy-current fields vanish at the magnet isocenter, the world origin:
    # the head, far from it, is not moved by their scaling
    moved = str(tmp_path / "moved.nii.gz")
    _off_center_head(moved)

    def check(factors):
        return _motion_qc(
            tmp_path=tmp_path,
            cli=cli,
            image_key=image_key,
            moved=moved,
            affines=[np.diag([1.0, f, 1.0, 1.0]) for f in factors],
        )

    eddy = check([1.0, 0.9612, 0.9731, 0.9587, 0.9688])
    npt.assert_almost_equal(_metric_value(eddy, "Mean framewise displacement"), 0)
    npt.assert_almost_equal(_measure(eddy, "shift_mm"), 0)
    assert eddy["broken"] == []
    shrunk = check([1.0, 0.8812, 0.8731, 0.8787, 0.8846])
    expected = ["min_scale"] if "min_scale" in stage_rules(cli=cli) else []
    assert [r["rule"] for r in shrunk["broken"]] == expected


@pytest.mark.parametrize(
    "cli, image_key",
    [("dipy_correct_motion", "out_moved"), ("dipy_correct_eddy", "out_corrected")],
)
def test_motion_qc_turns_rotations_into_displacement(tmp_path, cli, image_key):
    # a rotation about the head centroid moves no point of the head on
    # average, but a point HEAD_RADIUS_MM away by radius × angle
    moved = str(tmp_path / "moved.nii.gz")
    head = _off_center_head(moved)
    theta = np.radians(1.5)
    rotation = np.eye(4)
    rotation[:2, :2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    rotation[:3, 3] = head - rotation[:3, :3] @ head
    result = _motion_qc(
        tmp_path=tmp_path,
        cli=cli,
        image_key=image_key,
        moved=moved,
        affines=[np.eye(4), np.eye(4), rotation, rotation, np.eye(4)],
    )
    npt.assert_almost_equal(_measure(result, "shift_mm"), 0, decimal=4)
    npt.assert_almost_equal(_measure(result, "rotation_deg"), 1.5, decimal=4)
    npt.assert_almost_equal(
        _metric_value(result, "Mean framewise displacement"),
        2 * qc.HEAD_RADIUS_MM * theta / 4,
        decimal=4,
    )
    assert _metric_value(result, "Volumes that moved more than 0.5 mm") == "2, 4"


@pytest.mark.parametrize(
    "cli, image_key, status",
    [
        ("dipy_correct_motion", "out_moved", "WARN"),
        ("dipy_correct_eddy", "out_corrected", "PASS"),
    ],
)
def test_eddy_qc_flags_mean_framewise_displacement_above_1_mm(
    tmp_path, cli, image_key, status
):
    moved = str(tmp_path / "moved.nii.gz")
    _off_center_head(moved)
    affines = [np.eye(4) for _ in range(5)]
    for k in (1, 3):
        affines[k][0, 3] = 0.7123
    result = _motion_qc(
        tmp_path=tmp_path, cli=cli, image_key=image_key, moved=moved, affines=affines
    )
    npt.assert_almost_equal(
        _metric_value(result, "Mean framewise displacement"), 0.7123
    )
    assert _statuses(result)["Mean framewise displacement"] == status


def test_motion_qc_counts_large_framewise_displacements(tmp_path):
    def check(jumps):
        affines = [np.eye(4) for _ in range(10)]
        for k in jumps:
            affines[k][:3, 3] = [2.5123, 0, 0]
        return _motion_qc(
            tmp_path=tmp_path,
            cli="dipy_correct_motion",
            image_key="out_moved",
            moved="",
            affines=affines,
        )

    once = check([9])
    npt.assert_almost_equal(_measure(once, "large_fd_fraction"), 1 / 9)
    assert once["broken"] == []
    twice = check([5])
    npt.assert_almost_equal(_measure(twice, "large_fd_fraction"), 2 / 9)
    assert twice["broken"] == []
    four = check([3, 6])
    npt.assert_almost_equal(_measure(four, "large_fd_fraction"), 4 / 9)
    assert [r["rule"] for r in four["broken"]] == ["max_large_fd_fraction"]


def test_align_qc_overlays_the_images(tmp_path):
    paths = _phantom(tmp_path)
    data, affine = load_nifti(paths["dwi"])
    static = str(tmp_path / "b0.nii.gz")
    save_nifti(static, data[..., 0], affine)
    shifted = str(tmp_path / "shifted.nii.gz")
    save_nifti(shifted, np.roll(data[..., 0], 4, axis=0), affine)

    def align(moved):
        result = qc.run_stage_qc(
            cli="dipy_align_affine",
            outputs={"out_moved": moved},
            inputs={"static_image_files": static, "moving_image_files": moved},
            io_config={},
        )
        assert result["status"] != "ERROR", result["error"]
        assert len(result["figures"]) == (2 if qc.has_mpl else 0)
        return result

    def nmi(moved):
        return _metric_value(align(moved), "Normalized mutual information")

    assert nmi(static) > nmi(shifted)
    if qc.has_mpl:
        t1 = str(tmp_path / "t1w_dwispace.nii.gz")
        save_nifti(t1, data[..., 0], affine)
        assert "the T1" in align(t1)["figures"][0]["note"]
        assert "T1" not in align(shifted)["figures"][0]["note"]

    flat = str(tmp_path / "flat.nii.gz")
    save_nifti(flat, np.full(data.shape[:3], 7, dtype=np.float32), affine)
    result = qc.run_stage_qc(
        cli="dipy_align_affine",
        outputs={"out_moved": shifted},
        inputs={"static_image_files": flat, "moving_image_files": shifted},
        io_config={},
    )
    assert result["status"] != "ERROR", result["error"]
    assert _metric_value(result, "Normalized mutual information").startswith(
        "not measured"
    )


def test_dti_qc_names_the_volume_to_remove(tmp_path):
    paths = _phantom(tmp_path)
    data, affine = load_nifti(paths["dwi"])
    bvals, bvecs = read_bvals_bvecs(paths["bvals"], paths["bvecs"])
    mask = data[..., 0] > 500
    data[..., 7] *= np.where(mask, 0.4, 1.0).astype(data.dtype)
    save_nifti(paths["dwi"], data, affine)
    fit = TensorModel(gradient_table(bvals, bvecs=bvecs)).fit(data, mask=mask)
    outputs = {}
    for name, volume in (
        ("mask", mask.astype(np.uint8)),
        ("eval", fit.evals.astype(np.float32)),
        ("evec", fit.evecs.astype(np.float32)),
    ):
        outputs[f"out_{name}"] = str(tmp_path / f"{name}.nii.gz")
        save_nifti(outputs[f"out_{name}"], volume, affine)

    result = qc.run_stage_qc(
        cli="dipy_fit_dti",
        outputs=outputs,
        inputs={"input_files": paths["dwi"], "mask_files": outputs["out_mask"]},
        io_config={"bvals": paths["bvals"], "bvecs": paths["bvecs"]},
    )
    name = "Volumes that do not fit the tensor model"
    assert _metric_value(result, name).startswith("7 (")
    assert _statuses(result)[name] == "WARN"
    assert result["summary"].startswith("Volume 7 does not fit the tensor model")
    assert "fit_method='RESTORE'" in result["summary"]


def test_tracking_qc_reports_the_method(tmp_path):
    ref = str(tmp_path / "ref.nii.gz")
    save_nifti(ref, np.zeros((40, 40, 40), dtype=np.float32), np.eye(4))
    line = np.linspace(0, 30, 31)
    tractogram = _save_streamlines(
        path=tmp_path / "tracts.trx",
        streamlines=[np.c_[line, np.full(31, y), np.full(31, 5.0)] for y in range(5)],
        reference=ref,
    )
    outputs = {"out_tractogram": tractogram}
    result = qc.run_stage_qc(cli="dipy_track", outputs=outputs, inputs={}, io_config={})
    assert _metric_value(result, "Tracking method").startswith("Deterministic")
    assert _metric_value(result, "Seeds per voxel") == 1
    result = qc.run_stage_qc(
        cli="dipy_track",
        outputs=outputs,
        inputs={"tracking_method": "eudx", "seed_density": 2},
        io_config={},
    )
    assert result["summary"].startswith("Tracking method: EuDX")
    assert _metric_value(result, "Seeds per voxel") == 8


@pytest.mark.skipif(not qc.has_mpl, reason="Requires matplotlib")
def test_streamlines_figure_balances_groups():
    line = np.c_[np.linspace(0, 30, 5), np.zeros(5), np.zeros(5)]
    big = [line + [0, y, 0] for y in range(5000)]
    small = [line + [0, 0, z] for z in range(500)]
    figure = qc._streamlines_figure(
        title="T",
        groups=[("big", big), ("small", small)],
        colors=[qc.ATLAS_COLOR, qc.MOVED_COLOR],
        balanced=True,
    )
    assert "2,000 out of 5,500 streamlines" in figure["note"]
    assert "same number from each group" in figure["note"]


def test_stage_summary_and_metric_help_are_rendered():
    record = _stage_record(name="motion", cli="dipy_correct_motion", status="PASS")
    record["qc"]["summary"] = "Head motion is <low>."
    record["qc"]["metrics"] = [
        {
            "name": "Shift",
            "value": 1.0,
            "unit": "mm",
            "status": "PASS",
            "rule": "",
            "help": "How far <the> head moved.",
        }
    ]
    section = report.render_stage_section(
        record=record, number=1, anchor="s", page_dir="."
    )
    assert '<p class="qc-summary">Head motion is &lt;low&gt;.</p>' in section
    assert '<div class="metric-help">How far &lt;the&gt; head moved.</div>' in section


def test_one_skyline_button_opens_every_output(tmp_path):
    outputs = {}
    for name in ("fa", "md"):
        outputs[f"out_{name}"] = str(tmp_path / f"{name}.nii.gz")
        save_nifti(outputs[f"out_{name}"], np.zeros((2, 2, 2)), np.eye(4))
    outputs["out_affine"] = str(tmp_path / "affine.txt")
    np.savetxt(outputs["out_affine"], np.eye(4))

    items = report._output_items(outputs=outputs, page_dir=str(tmp_path))
    (onclick,) = re.findall(r'onclick="qcOpen\(([^"]*)\)"', items)
    keys, command, url = json.loads(f"[{html.unescape(onclick)}]")
    assert keys == ["fa.nii.gz", "md.nii.gz"]
    volumes = [Path(outputs["out_fa"]), Path(outputs["out_md"])]
    assert command == report.skyline_command(paths=volumes)
    assert skyline_targets(url) == volumes
    assert "Open all 2 files in Skyline" in items
    assert items.count("<button") == 1

    many = {}
    for k in range(MAX_LINK_FILES + 2):
        many[f"out_{k}"] = str(tmp_path / f"map{k}.nii")
        save_nifti(many[f"out_{k}"], np.zeros((2, 2, 2)), np.eye(4))
    items = report._output_items(outputs=many, page_dir=str(tmp_path))
    (onclick,) = re.findall(r'onclick="qcOpen\(([^"]*)\)"', items)
    assert len(json.loads(f"[{html.unescape(onclick)}]")[0]) == MAX_LINK_FILES
    label = f"Open the first {MAX_LINK_FILES} of {MAX_LINK_FILES + 2} files in Skyline"
    assert label in items


@set_random_number_generator(0)
def test_volume_outliers_compare_each_shell(rng=None):
    # a low b shell keeps more signal, hence larger residuals, than the others
    bvals = np.array([0] * 2 + [300] * 6 + [1000] * 10 + [2000] * 10, dtype=float)
    noise = np.where(bvals == 300, 30.0, 10.0)
    predicted = np.full((2000, bvals.size), 500.0)
    measured = predicted + rng.normal(size=predicted.shape) * noise

    metrics, _, _ = qc._volume_outliers(
        measured=measured,
        predicted=predicted,
        bvals=bvals,
        b0_threshold=50,
        fit_method="WLS",
    )
    npt.assert_equal(metrics[0]["value"], "none")

    measured[:600, 20] += 200
    metrics, _, _ = qc._volume_outliers(
        measured=measured,
        predicted=predicted,
        bvals=bvals,
        b0_threshold=50,
        fit_method="WLS",
    )
    assert metrics[0]["value"].startswith("20 (")
    npt.assert_almost_equal(metrics[0]["measures"]["outlier_volumes"], 1 / 26)
