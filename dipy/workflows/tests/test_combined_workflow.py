from datetime import UTC, date, datetime, time, timedelta, timezone
import hashlib
import html
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import warnings

import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest
from scipy.ndimage import shift

from dipy.io.bids import DWIRun
from dipy.io.image import load_nifti, save_nifti
from dipy.utils.deprecator import ArgsDeprecationWarning
from dipy.utils.logging import file_handler
from dipy.workflows import interactive, report, templates
from dipy.workflows.combined_workflow import (
    PipelineError,
    _classify_inputs,
    _fill_io_section,
    _fill_phase_encoding,
    _load_stage_state,
    _load_timing_cache,
    _pipeline_fingerprint,
    _planned_stage_outputs,
    _raise_on_qc_stops,
    _resolve_atlas_paths,
    _save_timing_cache,
    _stage_params_fingerprint,
    _stages_missing_outputs,
    _validate_io_refs,
    _validate_mask_file,
    _write_bids_derivative_links,
    _write_pipeline_config,
    _write_resolved_config,
    build_dependency_graph,
    check_start_stage,
    detect_output_conflicts,
    discover_stage_outputs,
    estimate_pipeline_disk_usage,
    execute_semantic_pipeline,
    extract_variable_references,
    optional_stages_to_skip,
    resolve_output_conflicts,
    resolve_stage_parameters,
    topological_sort,
    validate_pipeline_config,
    visualize_pipeline_dag,
)
from dipy.workflows.denoise import NLMeansFlow
from dipy.workflows.qc_rules import default_rules
from dipy.workflows.stage_isolation import execute_stage_isolated
from dipy.workflows.tests.test_qc import _phantom
from dipy.workflows.tests.test_qc_rules import _uncommented
from dipy.workflows.toml_io import format_toml_config


def _denoise_mask_config():
    """Two stage pipeline: NLMeans denoising feeding a threshold mask."""
    return {
        "General": {"name": "test"},
        "pipeline": [
            {
                "name": "denoise",
                "cli": "dipy_denoise_nlmeans",
                "input_files": "${io.dwi}",
            },
            {
                "name": "mask",
                "cli": "dipy_mask",
                "input_files": "${denoise.out_denoised}",
                "lb": 15,
            },
        ],
    }


def _write_mask(path, *, fraction, values=(0, 1)):
    """Write a mask whose first ``fraction`` of slices hold ``values[1]``."""
    data = np.full((10, 10, 10), values[0], dtype=np.float32)
    data[: int(10 * fraction)] = values[1]
    save_nifti(path, data, np.eye(4))
    return path


def test_extract_variable_references():
    npt.assert_equal(
        extract_variable_references("${io.dwi} and ${denoise.out_denoised}"),
        {"io.dwi", "denoise.out_denoised"},
    )
    npt.assert_equal(extract_variable_references("no reference"), set())
    npt.assert_equal(extract_variable_references(42), set())


def test_build_dependency_graph():
    stages = [
        {"name": "a", "cli": "x", "input_files": "${io.dwi}"},
        {"name": "b", "cli": "x", "input_files": "${a.out_file}"},
        {"name": "c", "cli": "x", "inputs": ["${a.out_file}", "${b.out_file}"]},
        {"name": "d", "cli": "x", "options": {"ref": "${c.out_file}"}},
    ]

    deps = build_dependency_graph(stages)

    npt.assert_equal("a" in deps, False)
    npt.assert_equal(deps["b"], {"a"})
    npt.assert_equal(deps["c"], {"a", "b"})
    npt.assert_equal(deps["d"], {"c"})


def test_topological_sort():
    stages = [{"name": n} for n in ("c", "b", "a")]
    order = topological_sort(stages, {"c": {"b"}, "b": {"a"}})
    npt.assert_equal(order, ["a", "b", "c"])

    npt.assert_raises(
        ValueError, topological_sort, stages, {"a": {"b"}, "b": {"a"}, "c": {"a"}}
    )


def test_visualize_pipeline_dag():
    stages = [{"name": "a", "cli": "cli_a"}, {"name": "b", "cli": "cli_b"}]
    text = visualize_pipeline_dag(stages, {"b": {"a"}}, ["a", "b"])

    npt.assert_equal("a (cli_a) ← [no dependencies]" in text, True)
    npt.assert_equal("b (cli_b) ← [a]" in text, True)


def test_resolve_stage_parameters():
    stage = {
        "input_files": "${io.dwi}",
        "mask": "${mask.out_mask}",
        "list": ["${io.bvals}", 3],
        "nested": {"ref": "${mask.out_mask}"},
        "lb": 15,
    }
    resolved = resolve_stage_parameters(
        stage,
        {"mask": {"out_mask": "/out/mask.nii.gz"}},
        {"dwi": "/in/dwi.nii.gz", "bvals": "/in/dwi.bval"},
    )

    npt.assert_equal(resolved["input_files"], "/in/dwi.nii.gz")
    npt.assert_equal(resolved["mask"], "/out/mask.nii.gz")
    npt.assert_equal(resolved["list"], ["/in/dwi.bval", 3])
    npt.assert_equal(resolved["nested"], {"ref": "/out/mask.nii.gz"})
    npt.assert_equal(resolved["lb"], 15)

    npt.assert_raises(
        ValueError,
        resolve_stage_parameters,
        {"input_files": "${mask.out_missing}"},
        {"mask": {"out_mask": "/out/mask.nii.gz"}},
        {},
    )

    # a lone [io] reference keeps the type of the value
    resolved = resolve_stage_parameters(
        {"lb": "${io.lb}", "vox": "${io.vox}", "name": "lb_${io.lb}"},
        {},
        {"lb": 15, "vox": [2.0, 2.0, 2.0]},
    )
    npt.assert_equal(resolved, {"lb": 15, "vox": [2.0, 2.0, 2.0], "name": "lb_15"})


def test_validate_pipeline_config():
    is_valid, errors = validate_pipeline_config(_denoise_mask_config()["pipeline"])
    npt.assert_equal(is_valid, True)
    npt.assert_equal(errors, [])

    stages = [
        {"name": "no_cli"},
        {"name": "bad_cli", "cli": "dipy_does_not_exist"},
        {"name": "denoise", "cli": "dipy_denoise_nlmeans", "input_files": "${dwi}"},
        {
            "name": "mask",
            "cli": "dipy_mask",
            "input_files": "${ghost.out_file}",
            "lb": "${denoise.out_missing}",
            "ub": "${denoise.out_dir}",
        },
        {"name": "typo", "cli": "dipy_mask", "input_files": "x", "lbb": 1},
    ]
    is_valid, errors = validate_pipeline_config(stages)

    npt.assert_equal(is_valid, False)
    npt.assert_equal(len(errors), 7)
    for expected in (
        "'no_cli' missing 'cli'",
        "Unknown CLI: dipy_does_not_exist",
        "missing dot notation",
        "unknown stage 'ghost'",
        "Unknown output 'out_missing'",
        "'typo': Unknown parameters for dipy_mask: ['lbb']",
        "'typo': Missing required parameters for dipy_mask: ['lb']",
    ):
        npt.assert_equal(any(expected in e for e in errors), True)


def test_validate_pipeline_config_parameter_tables():
    stages = [
        {
            "name": "mask",
            "cli": "dipy_mask",
            "inputs": {"input_files": "${io.dwi}"},
            "params": {"lb": 15},
            "optional": True,
        }
    ]
    npt.assert_equal(validate_pipeline_config(stages), (True, []))

    stages[0]["params"] = {"lbb": 15}
    is_valid, errors = validate_pipeline_config(stages)
    npt.assert_equal(is_valid, False)
    npt.assert_equal(len(errors), 2)


def test_optional_stages_to_skip():
    stages = [
        {"name": "b0", "cli": "x", "input_files": "${io.dwi}"},
        {
            "name": "t1_reg",
            "cli": "x",
            "static": "${b0.out_b0}",
            "moving": ["${io.t1w}"],
            "optional": True,
        },
        {
            "name": "t1_seg",
            "cli": "x",
            "input": "${t1_reg.out_moved}",
            "optional": True,
        },
        {"name": "dti", "cli": "x", "input_files": "${io.dwi}"},
    ]
    order = ["b0", "t1_reg", "t1_seg", "dti"]

    npt.assert_equal(
        optional_stages_to_skip(
            pipeline_stages=stages,
            execution_order=order,
            io_config={"dwi": "dwi.nii.gz", "t1w": "t1.nii.gz"},
        ),
        {},
    )

    skipped = optional_stages_to_skip(
        pipeline_stages=stages,
        execution_order=order,
        io_config={"dwi": "dwi.nii.gz", "t1w": ""},
    )
    npt.assert_equal(
        skipped,
        {
            "t1_reg": "no value for io.t1w",
            "t1_seg": "needs the skipped stage(s) t1_reg",
        },
    )

    del stages[2]["optional"]
    with pytest.raises(PipelineError) as error:
        optional_stages_to_skip(
            pipeline_stages=stages, execution_order=order, io_config={"dwi": "a"}
        )
    npt.assert_equal(error.value.stage, "t1_seg")


def test_optional_stage_fallback():
    stages = [
        {"name": "motion", "cli": "x", "input_files": "${io.dwi}"},
        {
            "name": "distortion",
            "cli": "x",
            "input_files": "${motion.out_moved}",
            "reverse": "${io.dwi_opp_phase}",
            "optional": True,
            "fallback": {"out_plus": "${motion.out_moved}"},
        },
        {"name": "bias", "cli": "x", "input_files": "${distortion.out_plus}"},
    ]
    order = ["motion", "distortion", "bias"]

    # the stage after the skipped one reads its fallback, and is not optional
    skipped = optional_stages_to_skip(
        pipeline_stages=stages, execution_order=order, io_config={"dwi": "a"}
    )
    npt.assert_equal(skipped, {"distortion": "no value for io.dwi_opp_phase"})

    # an output without a fallback still stops the run
    stages[2]["field"] = "${distortion.out_field}"
    with pytest.raises(PipelineError) as error:
        optional_stages_to_skip(
            pipeline_stages=stages, execution_order=order, io_config={"dwi": "a"}
        )
    npt.assert_equal(error.value.stage, "bias")


def test_optional_stage_runs_whatever_its_fallback_refers_to():
    stages = [
        {
            "name": "from_t1",
            "cli": "x",
            "t1": "${io.t1w}",
            "optional": True,
        },
        {
            "name": "from_pair",
            "cli": "x",
            "input_files": "${io.dwi}",
            "optional": True,
            "fallback": {
                "out_plus": "${from_t1.out_corrected}",
                "out_note": "${io.note}",
            },
        },
    ]
    # from_t1 is skipped and has no fallback, and io.note has no value: both
    # are named only in the fallback of from_pair, which has all its inputs
    skipped = optional_stages_to_skip(
        pipeline_stages=stages,
        execution_order=["from_t1", "from_pair"],
        io_config={"dwi": "a"},
    )
    npt.assert_equal(skipped, {"from_t1": "no value for io.t1w"})
    # running from_pair resolves only its inputs, not its unused fallback
    npt.assert_(
        _stage_params_fingerprint(
            stage_config=stages[1],
            resolved_outputs={},
            io_config={"dwi": "a"},
            known_stages=("from_t1", "from_pair"),
        )
        is not None
    )


def test_optional_stage_unless():
    stages = [
        {"name": "motion", "cli": "x", "input_files": "${io.dwi}"},
        {
            "name": "from_t1",
            "cli": "x",
            "input_files": "${motion.out_moved}",
            "t1": "${io.t1w}",
            "optional": True,
            "unless": "${io.dwi_opp_phase}",
            "fallback": {"out_corrected": "${motion.out_moved}"},
        },
        {
            "name": "from_pair",
            "cli": "x",
            "input_files": "${motion.out_moved}",
            "reverse": "${io.dwi_opp_phase}",
            "optional": True,
            "fallback": {"out_plus": "${from_t1.out_corrected}"},
        },
        {"name": "bias", "cli": "x", "input_files": "${from_pair.out_plus}"},
    ]
    order = ["motion", "from_t1", "from_pair", "bias"]

    def skips(**io):
        return optional_stages_to_skip(
            pipeline_stages=stages, execution_order=order, io_config={"dwi": "a", **io}
        )

    # exactly one of the two alternatives runs, the pair first
    npt.assert_equal(
        skips(t1w="t", dwi_opp_phase="r"),
        {"from_t1": "not needed with io.dwi_opp_phase"},
    )
    npt.assert_equal(skips(t1w="t"), {"from_pair": "no value for io.dwi_opp_phase"})
    npt.assert_equal(skips(dwi_opp_phase="r"), {"from_t1": "no value for io.t1w"})
    npt.assert_equal(
        skips(),
        {
            "from_t1": "no value for io.t1w",
            "from_pair": "no value for io.dwi_opp_phase",
        },
    )


def test_validate_pipeline_config_unless():
    stage = {
        "name": "b0",
        "cli": "dipy_extract_b0",
        "input_files": "${io.dwi}",
        "bvalues_files": "${io.bvals}",
        "optional": True,
        "unless": "${io.other}",
    }
    npt.assert_equal(validate_pipeline_config([stage]), (True, []))

    is_valid, errors = validate_pipeline_config([{**stage, "optional": False}])
    npt.assert_equal(is_valid, False)
    npt.assert_equal("'unless' needs 'optional = true'" in errors[0], True)

    is_valid, errors = validate_pipeline_config([{**stage, "unless": "other"}])
    npt.assert_equal(is_valid, False)
    npt.assert_equal("'unless' takes references to [io] entries" in errors[0], True)


def test_validate_pipeline_config_fallback():
    stage = {
        "name": "b0",
        "cli": "dipy_extract_b0",
        "input_files": "${io.other}",
        "bvalues_files": "${io.bvals}",
        "optional": True,
        "fallback": {"out_b0": "${io.dwi}"},
    }
    npt.assert_equal(validate_pipeline_config([stage]), (True, []))

    is_valid, errors = validate_pipeline_config(
        [{**stage, "fallback": {"out_nothing": "${io.dwi}"}}]
    )
    npt.assert_equal(is_valid, False)
    npt.assert_equal("unknown outputs ['out_nothing']" in errors[0], True)

    is_valid, errors = validate_pipeline_config([{**stage, "optional": False}])
    npt.assert_equal(is_valid, False)
    npt.assert_equal("needs 'optional = true'" in errors[0], True)


def test_execute_pipeline_optional_fallback():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        config = {
            "pipeline": [
                {
                    "name": "other_b0",
                    "cli": "dipy_extract_b0",
                    "input_files": "${io.other}",
                    "bvalues_files": "${io.bvals}",
                    "out_b0": "other_b0.nii.gz",
                    "optional": True,
                    "fallback": {"out_b0": "${io.dwi}"},
                },
                {
                    "name": "b0",
                    "cli": "dipy_extract_b0",
                    "input_files": "${other_b0.out_b0}",
                    "bvalues_files": "${io.bvals}",
                },
            ]
        }
        info = execute_semantic_pipeline(
            config=config, io_config={**paths, "other": "", "out_dir": tmp}
        )
        npt.assert_equal(info["stages"][0]["skipped"], "optional")
        npt.assert_equal(info["stages"][0]["outputs"], {})
        npt.assert_equal(os.path.exists(os.path.join(tmp, "other_b0.nii.gz")), False)
        # the next stage ran on the fallback, the DWI itself
        npt.assert_equal(info["stages"][1]["success"], True)
        npt.assert_equal("skipped" in info["stages"][1], False)
        npt.assert_equal(os.path.exists(info["stages"][1]["outputs"]["out_b0"]), True)


def test_detect_and_resolve_output_conflicts():
    config = {
        "pipeline": [
            {"name": "d1", "cli": "dipy_denoise_nlmeans"},
            {"name": "d2", "cli": "dipy_denoise_nlmeans"},
            {"name": "d3", "cli": "dipy_denoise_nlmeans", "out_dir": "other"},
            {
                "name": "d4",
                "cli": "dipy_denoise_nlmeans",
                "out_denoised": "explicit.nii.gz",
            },
        ]
    }

    conflicts = detect_output_conflicts(pipeline_stages=config["pipeline"])
    npt.assert_equal(conflicts, {"out_denoised": ["d1", "d2"]})

    warnings = resolve_output_conflicts(config=config, conflicts=conflicts)
    npt.assert_equal(len(warnings), 2)
    npt.assert_equal(config["pipeline"][0]["out_denoised"], "denoised_d1.nii.gz")
    npt.assert_equal(config["pipeline"][1]["out_denoised"], "denoised_d2.nii.gz")
    npt.assert_equal("out_denoised" in config["pipeline"][2], False)
    npt.assert_equal(detect_output_conflicts(pipeline_stages=config["pipeline"]), {})


def test_detect_output_conflicts_reads_parameter_tables():
    stages = [
        {"name": "d1", "cli": "dipy_denoise_nlmeans"},
        {"name": "d2", "cli": "dipy_denoise_nlmeans", "params": {"out_dir": "o"}},
        {
            "name": "d3",
            "cli": "dipy_denoise_nlmeans",
            "params": {"out_denoised": "mine.nii.gz"},
        },
    ]
    npt.assert_equal(detect_output_conflicts(pipeline_stages=stages), {})


def test_format_toml_config_roundtrip():
    config = {
        "General": {"name": "roundtrip", "version": 2},
        "io": {"dwi": "C:\\data\\dwi.nii.gz", "out_dir": "."},
        "pipeline": [
            {
                "name": "denoise",
                "cli": "dipy_denoise_nlmeans",
                "input_files": "${io.dwi}",
                "rician": True,
                "sigma": 1.5,
                "patch_radius": 1,
            }
        ],
    }

    npt.assert_equal(tomllib.loads(format_toml_config(config)), config)

    config["qc_rules"] = {
        "dipy_track": {"min_streamlines": 10, "min_long_fraction": False},
        "dipy_recobundles": {"required_bundles": ["CST_L"]},
    }
    text = format_toml_config(config)
    assert "[qc_rules.dipy_track]" in text
    npt.assert_equal(tomllib.loads(text), config)


def _rules_config(*, denoise_rules):
    """Denoising feeding a mask, next to a mask of the raw data."""
    return {
        "General": {"name": "rules"},
        "pipeline": [
            {
                "name": "denoise",
                "cli": "dipy_denoise_nlmeans",
                "input_files": "${io.dwi}",
                "qc_rules": denoise_rules,
            },
            {
                "name": "mask",
                "cli": "dipy_mask",
                "input_files": "${denoise.out_denoised}",
                "lb": 15,
            },
            {
                "name": "raw_mask",
                "cli": "dipy_mask",
                "input_files": "${io.dwi}",
                "lb": 15,
                "out_mask": "raw_mask.nii.gz",
            },
        ],
    }


def test_broken_qc_rule_stops_the_dependent_stages_only(tmp_path):
    paths = _phantom(tmp_path)
    io_config = {**paths, "out_dir": str(tmp_path)}
    # SSIM is at most 1: this rule always breaks
    unreachable = {"min_ssim": 1.5, "min_snr_ratio": False}

    info = execute_semantic_pipeline(
        config=_rules_config(denoise_rules=unreachable), io_config=io_config
    )
    npt.assert_equal(list(info["qc_stops"]), ["denoise"])
    assert info["qc_stops"]["denoise"][0].startswith("min_ssim: ")
    npt.assert_equal(info["blocked"], {"mask": "denoise"})
    assert not (tmp_path / "mask.nii.gz").exists()
    assert (tmp_path / "raw_mask.nii.gz").exists()

    reports = tmp_path / "reports"
    denoise_page = (reports / "01_denoise.html").read_text(encoding="utf-8")
    assert "This stage broke hard QC rule." in denoise_page
    assert "[qc_rules.dipy_denoise_nlmeans]" in denoise_page
    index = info["execution_order"].index("mask") + 1
    mask_page = (reports / f"{index:02d}_mask.html").read_text(encoding="utf-8")
    assert "Not Computed" in mask_page
    assert "stage &#x27;denoise&#x27; broke its hard QC rule(s)" in mask_page
    assert "--continue_on_error" in mask_page

    with pytest.raises(PipelineError, match="--continue_on_error") as error:
        _raise_on_qc_stops(execution_info=info, continue_on_error=False)
    npt.assert_equal(error.value.stage, "denoise")
    _raise_on_qc_stops(execution_info=info, continue_on_error=True)

    # relaxing the rule unblocks the stage without running denoising again
    info = execute_semantic_pipeline(
        config=_rules_config(denoise_rules={"min_ssim": 0.0, "min_snr_ratio": False}),
        io_config=io_config,
    )
    npt.assert_equal(info["qc_stops"], {})
    npt.assert_equal(info["blocked"], {})
    stages = {s["name"]: s for s in info["stages"]}
    npt.assert_equal(stages["denoise"].get("skipped"), "restart")
    assert (tmp_path / "mask.nii.gz").exists()


def test_broken_qc_rule_blocks_the_stages_skipped_by_start(tmp_path):
    paths = _phantom(tmp_path)
    io_config = {**paths, "out_dir": str(tmp_path)}
    config = _rules_config(denoise_rules={"min_ssim": 0.0, "min_snr_ratio": False})
    config["pipeline"].append(
        {
            "name": "mask_again",
            "cli": "dipy_mask",
            "input_files": "${mask.out_mask}",
            "lb": 0.5,
            "out_mask": "mask_again.nii.gz",
        }
    )
    execute_semantic_pipeline(config=config, io_config=io_config)
    assert (tmp_path / "mask.nii.gz").exists()

    config["pipeline"][0]["qc_rules"]["min_ssim"] = 1.5
    info = execute_semantic_pipeline(
        config=config, io_config=io_config, start="mask_again"
    )
    npt.assert_equal(list(info["qc_stops"]), ["denoise"])
    npt.assert_equal(info["blocked"], {"mask": "denoise", "mask_again": "denoise"})
    stages = {s["name"]: s for s in info["stages"]}
    npt.assert_equal(stages["mask"]["skipped"], "blocked")
    npt.assert_equal(stages["raw_mask"]["skipped"], "restart")


def test_continue_on_error_computes_the_dependent_stages(tmp_path):
    paths = _phantom(tmp_path)
    info = execute_semantic_pipeline(
        config=_rules_config(denoise_rules={"min_ssim": 1.5}),
        io_config={**paths, "out_dir": str(tmp_path)},
        continue_on_error=True,
    )
    assert "denoise" in info["qc_stops"]
    npt.assert_equal(info["blocked"], {})
    assert (tmp_path / "mask.nii.gz").exists()


def test_broken_input_check_stops_the_stages_reading_its_inputs(tmp_path):
    paths = _phantom(tmp_path)
    t1 = tmp_path / "t1.nii.gz"
    shutil.copy(paths["dwi"], t1)
    config = {
        "General": {"name": "input_check"},
        "pipeline": [
            {
                "name": "data_info",
                "cli": "dipy_info",
                "input_files": ["${io.dwi}", "${io.bvals}", "${io.bvecs}"],
                "qc_rules": {"min_directions": 1000},
            },
            {
                "name": "denoise",
                "cli": "dipy_denoise_nlmeans",
                "input_files": "${io.dwi}",
                "qc_rules": {"min_snr_ratio": False},
            },
            {
                "name": "mask",
                "cli": "dipy_mask",
                "input_files": "${denoise.out_denoised}",
                "lb": 15,
            },
            {
                "name": "t1_mask",
                "cli": "dipy_mask",
                "input_files": "${io.t1}",
                "lb": 15,
                "out_mask": "t1_mask.nii.gz",
            },
        ],
    }
    io_config = {**paths, "t1": str(t1), "out_dir": str(tmp_path)}

    info = execute_semantic_pipeline(config=config, io_config=io_config)
    npt.assert_equal(list(info["qc_stops"]), ["data_info"])
    npt.assert_equal(info["blocked"], {"denoise": "data_info", "mask": "data_info"})
    assert not (tmp_path / "mask.nii.gz").exists()
    assert (tmp_path / "t1_mask.nii.gz").exists()

    info = execute_semantic_pipeline(
        config=config, io_config=io_config, continue_on_error=True
    )
    npt.assert_equal(info["blocked"], {})
    assert (tmp_path / "mask.nii.gz").exists()


def test_invalid_qc_rules_fail_validation(tmp_path):
    paths = _phantom(tmp_path)
    with pytest.raises(PipelineError, match="unknown rule 'min_ssimm'"):
        execute_semantic_pipeline(
            config=_rules_config(denoise_rules={"min_ssimm": 0.5}),
            io_config={**paths, "out_dir": str(tmp_path)},
        )


def test_timing_cache():
    with TemporaryDirectory() as tmp:
        npt.assert_equal(_load_timing_cache(out_dir=tmp, fingerprint="abc"), {})

        _save_timing_cache(out_dir=tmp, fingerprint="abc", timing_data={"a": 1.5})
        npt.assert_equal(_load_timing_cache(out_dir=tmp, fingerprint="abc"), {"a": 1.5})
        npt.assert_equal(_load_timing_cache(out_dir=tmp, fingerprint="xyz"), {})


def test_pipeline_fingerprint():
    stages = _denoise_mask_config()["pipeline"]
    first = _pipeline_fingerprint(pipeline_stages=stages, io_config={"dwi": "a"})

    npt.assert_equal(len(first), 16)
    npt.assert_equal(
        _pipeline_fingerprint(pipeline_stages=stages, io_config={"dwi": "a"}), first
    )
    npt.assert_equal(
        _pipeline_fingerprint(pipeline_stages=stages, io_config={"dwi": "b"}) != first,
        True,
    )


def test_classify_inputs():
    with TemporaryDirectory() as tmp:
        found = _classify_inputs(
            input_files=[
                "cfg.toml",
                "dwi.nii.gz",
                "dwi.BVAL",
                "dwi.bvecs",
                "unknown.xyz",
            ],
            bids_mode=False,
        )
        npt.assert_equal(found["config_file"], "cfg.toml")
        npt.assert_equal(found["dwi"], "dwi.nii.gz")
        npt.assert_equal(found["bvals"], "dwi.BVAL")
        npt.assert_equal(found["bvecs"], "dwi.bvecs")
        npt.assert_equal(found["output_dir"], None)

        # TractoFlow, HCP and plain-text names carry no gradient extension
        for bval, bvec in [
            ("bval", "bvec"),
            ("data/bvals", "data/bvecs"),
            ("sub_bvals.txt", "sub_bvecs.txt"),
        ]:
            found = _classify_inputs(input_files=[bval, bvec], bids_mode=False)
            npt.assert_equal((found["bvals"], found["bvecs"]), (bval, bvec))

        report = _classify_inputs(
            input_files=["a_report.html", "dwi.nii.gz"], bids_mode=False
        )
        npt.assert_equal(report["report"], "a_report.html")

        out = os.path.join(tmp, "out")
        bids = _classify_inputs(input_files=[out, "participant"], bids_mode=True)
        npt.assert_equal(bids["output_dir"], out)
        npt.assert_equal(bids["analysis_level"], "participant")


def test_fill_io_section():
    with TemporaryDirectory() as tmp:
        config = {"io": {"dwi": "old.nii.gz", "bvals": "keep.bval"}}
        out_dir = os.path.join(tmp, "out")

        io_config = _fill_io_section(
            config=config,
            overrides={"dwi": "new.nii.gz", "bvals": None, "t1w": ""},
            out_dir=out_dir,
            out_report="report.toml",
        )

        npt.assert_equal(io_config["dwi"], "new.nii.gz")
        npt.assert_equal(io_config["bvals"], "keep.bval")
        npt.assert_equal("t1w" in io_config, False)
        npt.assert_equal(io_config["out_report"], os.path.join(out_dir, "report.toml"))
        npt.assert_equal(os.path.isdir(out_dir), True)


def test_validate_io_refs():
    with TemporaryDirectory() as tmp:
        dwi = os.path.join(tmp, "dwi.nii.gz")
        open(dwi, "w", encoding="utf-8").close()
        config = {
            "pipeline": [
                {
                    "name": "s",
                    "cli": "x",
                    "input_files": "${io.dwi}",
                    "bvals": "${io.bvals}",
                    "bvecs": "${io.bvecs}",
                    "pe": "${io.pe_dir}",
                    "report": "${io.out_report}",
                }
            ]
        }
        io_config = {"dwi": dwi, "bvals": "", "bvecs": os.path.join(tmp, "nope")}

        missing, invalid = _validate_io_refs(config=config, io_config=io_config)

        npt.assert_equal(missing, [("io.bvals", "bvals")])
        npt.assert_equal(invalid, [("io.bvecs", os.path.join(tmp, "nope"))])

        # inputs of optional stages may be left empty, but not point nowhere
        config["pipeline"].append(
            {"name": "t1", "cli": "x", "moving": "${io.t1w}", "optional": True}
        )
        io_config.update(bvals=dwi, bvecs=dwi)
        npt.assert_equal(
            _validate_io_refs(config=config, io_config=io_config), ([], [])
        )
        io_config["t1w"] = os.path.join(tmp, "t1.nii.gz")
        npt.assert_equal(
            _validate_io_refs(config=config, io_config=io_config),
            ([], [("io.t1w", os.path.join(tmp, "t1.nii.gz"))]),
        )

        # numbers and lists given to stage parameters are no paths
        del io_config["t1w"]
        config["pipeline"].append(
            {"name": "m", "cli": "x", "lb": "${io.lb}", "vox": "${io.vox}"}
        )
        io_config.update(lb=15, vox=[2.0, 2.0, 2.0])
        npt.assert_equal(
            _validate_io_refs(config=config, io_config=io_config), ([], [])
        )


def test_validate_mask_file():
    with TemporaryDirectory() as tmp:
        _validate_mask_file(
            mask_file=_write_mask(os.path.join(tmp, "ok.nii.gz"), fraction=0.5)
        )

        # a tight brain mask on a large field of view covers little of it
        log_file = os.path.join(tmp, "run.log")
        with file_handler(log_file, level=logging.INFO):
            _validate_mask_file(
                mask_file=_write_mask(os.path.join(tmp, "small.nii.gz"), fraction=0.1)
            )
        with open(log_file, encoding="utf-8") as f:
            npt.assert_equal("covers only 10.0% of the volume" in f.read(), True)

        for name, kwargs, message in (
            ("empty.nii.gz", {"fraction": 0}, "is empty"),
            ("labels.nii.gz", {"fraction": 0.5, "values": (2, 1)}, "not binary"),
        ):
            with pytest.raises(PipelineError, match=message):
                _validate_mask_file(
                    mask_file=_write_mask(os.path.join(tmp, name), **kwargs)
                )

        with pytest.raises(PipelineError, match="Cannot load mask file"):
            _validate_mask_file(mask_file=os.path.join(tmp, "missing.nii.gz"))


def test_resolve_atlas_paths_without_download():
    config = {"pipeline": [{"name": "denoise", "cli": "dipy_denoise_nlmeans"}]}
    io_config = {}
    _resolve_atlas_paths(config=config, io_config=io_config)
    npt.assert_equal(io_config, {})

    config = {"pipeline": [{"name": "slr", "cli": "dipy_slr"}]}
    io_config = {"atlas_tractogram": "atlas.trk", "bundle_atlas_dir": "bundles"}
    _resolve_atlas_paths(config=config, io_config=io_config)
    npt.assert_equal(
        io_config, {"atlas_tractogram": "atlas.trk", "bundle_atlas_dir": "bundles"}
    )


def test_discover_stage_outputs():
    with TemporaryDirectory() as tmp:
        stage = {"name": "denoise", "cli": "dipy_denoise_nlmeans"}
        io_config = {"out_dir": tmp}

        npt.assert_equal(
            discover_stage_outputs(
                stage_name="denoise", stage_config=stage, io_config=io_config
            ),
            {"out_dir": tmp},
        )

        open(os.path.join(tmp, "dwi_nlmeans.nii.gz"), "w", encoding="utf-8").close()
        open(os.path.join(tmp, "custom.nii.gz"), "w", encoding="utf-8").close()

        found = discover_stage_outputs(
            stage_name="denoise", stage_config=stage, io_config=io_config
        )
        npt.assert_equal(found["out_denoised"], os.path.join(tmp, "dwi_nlmeans.nii.gz"))

        found = discover_stage_outputs(
            stage_name="denoise",
            stage_config={**stage, "out_denoised": "custom.nii.gz"},
            io_config=io_config,
        )
        npt.assert_equal(found["out_denoised"], os.path.join(tmp, "custom.nii.gz"))

        npt.assert_equal(
            discover_stage_outputs(
                stage_name="x", stage_config={"cli": "nope"}, io_config=io_config
            ),
            {},
        )


@pytest.mark.parametrize("name", templates.list_predefined_pipelines())
def test_predefined_pipelines_are_valid(name):
    config = tomllib.loads(templates.get_predefined_pipeline(pipeline_name=name))
    stages = config["pipeline"]

    is_valid, errors = validate_pipeline_config(stages)
    npt.assert_equal(errors, [])
    npt.assert_equal(is_valid, True)

    order = topological_sort(stages, build_dependency_graph(stages))
    npt.assert_equal(sorted(order), sorted(s["name"] for s in stages))
    npt.assert_equal(
        len(templates.get_pipeline_description(pipeline_name=name)) > 0, True
    )


def test_preprocessing_matches_full():
    def stages(name):
        text = templates.get_predefined_pipeline(pipeline_name=name)
        return tomllib.loads(text)["pipeline"]

    preprocessing = stages("preprocessing")
    npt.assert_equal(stages("full")[: len(preprocessing)], preprocessing)


def test_template_lookup_and_listing():
    npt.assert_raises(KeyError, templates.get_predefined_pipeline, pipeline_name="x")
    npt.assert_raises(KeyError, templates.get_pipeline_description, pipeline_name="x")

    every = templates.list_predefined_pipelines()
    npt.assert_equal(every, list(templates.PREDEFINED_PIPELINES))
    npt.assert_equal(
        templates.list_predefined_pipelines(log_level=logging.DEBUG), every
    )
    npt.assert_equal(
        templates.list_predefined_pipelines(log_level=logging.INFO), ["full"]
    )

    text = templates.list_pipelines_with_descriptions()
    for name in every:
        npt.assert_equal(f"  {name}" in text, True)
    short = templates.list_pipelines_with_descriptions(log_level=logging.INFO)
    npt.assert_equal("  full" in short, True)
    npt.assert_equal("  denoise" in short, False)


def test_execute_pipeline_rejects_bad_configs():
    io_config = {"out_dir": "."}

    with pytest.raises(PipelineError, match="No \\[\\[pipeline\\]\\]"):
        execute_semantic_pipeline(config={"pipeline": []}, io_config=io_config)

    with pytest.raises(PipelineError, match="Did you mean: mask"):
        execute_semantic_pipeline(
            config=_denoise_mask_config(), io_config=io_config, start="masq"
        )

    bad = _denoise_mask_config()
    bad["pipeline"][1]["input_files"] = "${denoise.out_missing}"
    npt.assert_raises(
        PipelineError, execute_semantic_pipeline, config=bad, io_config=io_config
    )

    cycle = _denoise_mask_config()
    cycle["pipeline"][0]["input_files"] = "${mask.out_mask}"
    npt.assert_raises(
        PipelineError, execute_semantic_pipeline, config=cycle, io_config=io_config
    )


def test_execute_pipeline_dry_run_resolves_conflicts():
    with TemporaryDirectory() as tmp:
        config = {
            "pipeline": [
                {"name": "d1", "cli": "dipy_denoise_nlmeans", "input_files": "a"},
                {"name": "d2", "cli": "dipy_denoise_nlmeans", "input_files": "b"},
            ]
        }
        config_file = os.path.join(tmp, "pipeline.toml")

        info = execute_semantic_pipeline(
            config=config,
            io_config={"out_dir": tmp},
            config_file_path=config_file,
            dry_run=True,
            overwrite_config=True,
        )

        npt.assert_equal(info["dry_run"], True)
        npt.assert_equal(info["stages"], [])
        npt.assert_equal(info["execution_order"], ["d1", "d2"])
        with open(config_file, "rb") as f:
            saved = tomllib.load(f)
        npt.assert_equal(
            [s["out_denoised"] for s in saved["pipeline"]],
            ["denoised_d1.nii.gz", "denoised_d2.nii.gz"],
        )
        npt.assert_equal(os.listdir(tmp), ["pipeline.toml"])


def test_execute_pipeline_runs_and_resumes():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        out_dir = os.path.join(tmp, "out")
        os.makedirs(out_dir)
        io_config = {"dwi": paths["dwi"], "out_dir": out_dir}

        info = execute_semantic_pipeline(
            continue_on_error=True, config=_denoise_mask_config(), io_config=io_config
        )

        npt.assert_equal([s["name"] for s in info["stages"]], ["denoise", "mask"])
        npt.assert_equal(all(s["success"] for s in info["stages"]), True)
        npt.assert_equal(any("skipped" in s for s in info["stages"]), False)
        npt.assert_equal(os.path.exists(info["report"]), True)
        npt.assert_equal(
            os.path.exists(os.path.join(out_dir, "reports", "index.html")), True
        )
        mask_file = info["stages"][1]["outputs"]["out_mask"]
        npt.assert_equal(os.path.exists(mask_file), True)
        npt.assert_equal(
            set(
                _load_timing_cache(
                    out_dir=out_dir,
                    fingerprint=_pipeline_fingerprint(
                        pipeline_stages=_denoise_mask_config()["pipeline"],
                        io_config=io_config,
                    ),
                )
            ),
            {"denoise", "mask"},
        )

        # existing outputs are reused instead of recomputed
        mtime = os.path.getmtime(mask_file)
        info = execute_semantic_pipeline(
            continue_on_error=True, config=_denoise_mask_config(), io_config=io_config
        )
        npt.assert_equal(
            [s.get("skipped") for s in info["stages"]], ["restart", "restart"]
        )
        npt.assert_equal(os.path.getmtime(mask_file), mtime)

        # --start runs its stage even though its outputs exist
        info = execute_semantic_pipeline(
            continue_on_error=True,
            config=_denoise_mask_config(),
            io_config=io_config,
            start="mask",
        )
        npt.assert_equal([s.get("skipped") for s in info["stages"]], ["restart", None])
        npt.assert_equal(os.path.getmtime(mask_file) > mtime, True)

        # --start skips earlier stages and wires their outputs from disk
        info = execute_semantic_pipeline(
            continue_on_error=True,
            config=_denoise_mask_config(),
            io_config=io_config,
            start="mask",
            force=True,
        )
        npt.assert_equal(info["stages"][0]["skipped"], "restart")
        npt.assert_equal(
            info["stages"][0]["outputs"]["out_denoised"],
            os.path.join(out_dir, "dwi_nlmeans.nii.gz"),
        )
        npt.assert_equal("skipped" in info["stages"][1], False)
        npt.assert_equal(info["execution_order"], ["denoise", "mask"])


def test_start_reruns_earlier_stages_with_missing_outputs(tmp_path):
    paths = _phantom(tmp_path)
    io_config = {**paths, "out_dir": str(tmp_path)}
    execute_semantic_pipeline(
        continue_on_error=True, config=_denoise_mask_config(), io_config=io_config
    )
    denoised = tmp_path / "dwi_nlmeans.nii.gz"
    denoised.unlink()

    info = execute_semantic_pipeline(
        continue_on_error=True,
        config=_denoise_mask_config(),
        io_config=io_config,
        start="mask",
    )
    npt.assert_equal([s.get("skipped") for s in info["stages"]], [None, None])
    assert denoised.exists()


def test_execute_pipeline_uses_user_mask():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        out_dir = os.path.join(tmp, "out")
        os.makedirs(out_dir)
        user_mask = os.path.join(tmp, "user_mask.nii.gz")
        save_nifti(user_mask, np.ones((24, 24, 16), np.uint8), np.diag([2.5] * 3 + [1]))

        info = execute_semantic_pipeline(
            continue_on_error=True,
            config=_denoise_mask_config(),
            io_config={"dwi": paths["dwi"], "mask": user_mask, "out_dir": out_dir},
        )

        mask_stage = info["stages"][1]
        npt.assert_equal(mask_stage["skipped"], "user_mask")
        npt.assert_equal(mask_stage["outputs"]["out_mask"], user_mask)
        npt.assert_equal(os.path.exists(os.path.join(out_dir, "mask.nii.gz")), False)

        # a mask on another grid, e.g. made from a T1 at 1.25 mm, is an error
        # raised before any stage runs, rather than resampled or a failure
        # further on
        t1_mask = os.path.join(tmp, "t1_mask.nii.gz")
        save_nifti(t1_mask, np.ones((48, 48, 32), np.uint8), np.diag([1.25] * 3 + [1]))
        t1_out = os.path.join(tmp, "t1_out")
        os.makedirs(t1_out)
        with pytest.raises(PipelineError, match="is not on the grid of the input"):
            execute_semantic_pipeline(
                config=_denoise_mask_config(),
                io_config={"dwi": paths["dwi"], "mask": t1_mask, "out_dir": t1_out},
            )
        npt.assert_equal(
            os.path.exists(os.path.join(t1_out, "dwi_nlmeans.nii.gz")), False
        )


def test_execute_pipeline_reslices_user_mask_after_reslice():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        out_dir = os.path.join(tmp, "out")
        os.makedirs(out_dir)
        user_mask = os.path.join(tmp, "user_mask.nii.gz")
        save_nifti(user_mask, np.ones((24, 24, 16), np.uint8), np.diag([2.5] * 3 + [1]))
        config = {
            "pipeline": [
                {
                    "name": "native",
                    "cli": "dipy_mask",
                    "input_files": "${io.dwi}",
                    "lb": 15,
                },
                {
                    "name": "reslice",
                    "cli": "dipy_reslice",
                    "input_files": "${io.dwi}",
                    "params": {"new_vox_size": [5.0, 5.0, 5.0]},
                },
                {
                    "name": "resliced",
                    "cli": "dipy_mask",
                    "input_files": "${reslice.out_resliced}",
                    "lb": 15,
                },
            ]
        }

        info = execute_semantic_pipeline(
            config=config,
            io_config={"dwi": paths["dwi"], "mask": user_mask, "out_dir": out_dir},
        )

        outputs = {s["name"]: s["outputs"] for s in info["stages"]}
        # a mask stage ahead of the reslice keeps the native-grid mask
        npt.assert_equal(outputs["native"]["out_mask"], user_mask)
        # one fed by the reslice gets the mask on the resliced grid
        mask, mask_affine = load_nifti(outputs["resliced"]["out_mask"])
        dwi, dwi_affine = load_nifti(outputs["reslice"]["out_resliced"])
        npt.assert_equal(
            outputs["resliced"]["out_mask"],
            os.path.join(out_dir, "user_mask_resliced.nii.gz"),
        )
        npt.assert_equal(mask.shape, dwi.shape[:3])
        npt.assert_array_almost_equal(mask_affine, dwi_affine)


def test_user_mask_replaces_the_masks_of_the_dwi_only(tmp_path):
    paths = _phantom(tmp_path)
    data, affine = load_nifti(paths["dwi"])
    t1w = tmp_path / "t1w.nii.gz"
    save_nifti(t1w, data[..., 0], affine)
    mask = np.zeros(data.shape[:3], np.uint8)
    mask[:12] = 1
    user_mask = tmp_path / "user_mask.nii.gz"
    save_nifti(user_mask, mask, affine)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    # the mask stages of the full template and the stages reading them
    config = {
        "pipeline": [
            {
                "name": "brain_mask",
                "cli": "dipy_median_otsu",
                "input_files": "${io.dwi}",
                "bvalues_files": "${io.bvals}",
                "save_masked": True,
            },
            {
                "name": "b0_extraction",
                "cli": "dipy_extract_b0",
                "input_files": "${brain_mask.out_masked}",
                "bvalues_files": "${io.bvals}",
            },
            {
                "name": "t1_brain_mask",
                "cli": "dipy_median_otsu",
                "input_files": "${io.t1w}",
                "save_masked": True,
                "out_mask": "t1w_brain_mask.nii.gz",
                "out_masked": "t1w_brain.nii.gz",
            },
            {
                "name": "t1_threshold",
                "cli": "dipy_mask",
                "input_files": "${t1_brain_mask.out_masked}",
                "lb": 15,
                "out_mask": "t1w_threshold.nii.gz",
            },
        ]
    }

    info = execute_semantic_pipeline(
        config=config,
        io_config={
            **paths,
            "t1w": str(t1w),
            "mask": str(user_mask),
            "out_dir": str(out_dir),
        },
        continue_on_error=True,
    )

    stages = {s["name"]: s for s in info["stages"]}
    npt.assert_equal(stages["brain_mask"]["skipped"], "user_mask")
    npt.assert_equal(stages["brain_mask"]["outputs"]["out_mask"], str(user_mask))
    masked, _ = load_nifti(stages["brain_mask"]["outputs"]["out_masked"])
    npt.assert_array_equal(masked, data * mask[..., None])
    b0, _ = load_nifti(stages["b0_extraction"]["outputs"]["out_b0"])
    npt.assert_equal(np.any(b0[:12]), True)
    npt.assert_array_equal(b0[12:], 0)
    # the T1 mask is not on the grid of the DWI, nor of the same image
    npt.assert_equal("skipped" in stages["t1_brain_mask"], False)
    assert (out_dir / "t1w_brain_mask.nii.gz").exists()
    assert (out_dir / "t1w_threshold.nii.gz").exists()


def test_skipped_optional_stage_is_blocked_by_its_fallback(tmp_path):
    paths = _phantom(tmp_path)
    config = {
        "pipeline": [
            {
                "name": "denoise",
                "cli": "dipy_denoise_nlmeans",
                "input_files": "${io.dwi}",
                "qc_rules": {"min_ssim": 1.5, "min_snr_ratio": False},
            },
            {
                "name": "distortion",
                "cli": "dipy_extract_b0",
                "input_files": "${io.other}",
                "bvalues_files": "${io.bvals}",
                "optional": True,
                "fallback": {"out_b0": "${denoise.out_denoised}"},
            },
            {
                "name": "mask",
                "cli": "dipy_mask",
                "input_files": "${distortion.out_b0}",
                "lb": 15,
            },
            {
                "name": "field",
                "cli": "dipy_extract_b0",
                "input_files": "${denoise.out_denoised}",
                "bvalues_files": "${io.other}",
                "optional": True,
                "fallback": {"out_b0": "${io.dwi}"},
            },
            {
                "name": "raw_mask",
                "cli": "dipy_mask",
                "input_files": "${field.out_b0}",
                "lb": 15,
                "out_mask": "raw_mask.nii.gz",
            },
        ]
    }
    io_config = {**paths, "other": "", "out_dir": str(tmp_path)}

    for start in (None, "mask"):
        info = execute_semantic_pipeline(
            config=config, io_config=io_config, start=start
        )
        npt.assert_equal(list(info["qc_stops"]), ["denoise"])
        npt.assert_equal(info["blocked"], {"distortion": "denoise", "mask": "denoise"})
        assert not (tmp_path / "mask.nii.gz").exists()
        assert (tmp_path / "raw_mask.nii.gz").exists()


def test_start_reruns_no_skipped_optional_stage():
    stages = [
        {"name": "denoise", "cli": "dipy_denoise_nlmeans", "input_files": "${io.dwi}"},
        {
            "name": "b0",
            "cli": "dipy_extract_b0",
            "input_files": "${io.dwi}",
            "bvalues_files": "${io.bvals}",
        },
        {
            "name": "distortion",
            "cli": "dipy_extract_b0",
            "input_files": "${b0.out_b0}",
            "bvalues_files": "${io.other}",
            "optional": True,
            "fallback": {"out_b0": "${denoise.out_denoised}"},
        },
        {"name": "mask", "cli": "dipy_mask", "input_files": "${distortion.out_b0}"},
    ]
    kwargs = {
        "pipeline_stages": stages,
        "execution_order": [s["name"] for s in stages],
        "start": "mask",
        "optional_skips": {"distortion": "no value for io.other"},
    }
    npt.assert_equal(_stages_missing_outputs(**kwargs, discovered={}), ["denoise"])
    discovered = {"denoise": {"out_denoised": "dwi_nlmeans.nii.gz"}}
    npt.assert_equal(_stages_missing_outputs(**kwargs, discovered=discovered), [])


def test_written_configs_list_the_default_rules_commented_out(tmp_path):
    config = _denoise_mask_config()
    path = _write_pipeline_config(
        config=config, out_dir=str(tmp_path), timestamp="t", pipeline_name="p"
    )
    text = Path(path).read_text(encoding="utf-8")
    npt.assert_equal(tomllib.loads(text), config)
    npt.assert_equal(
        tomllib.loads(_uncommented(text))["qc_rules"],
        default_rules(clis=["dipy_denoise_nlmeans", "dipy_mask"]),
    )

    config["qc_rules"] = {"dipy_denoise_nlmeans": {"min_ssim": 0.5}}
    path = _write_resolved_config(
        config=config, config_file_path=path, out_dir=str(tmp_path), overwrite=True
    )
    text = Path(path).read_text(encoding="utf-8")
    npt.assert_equal(tomllib.loads(text), config)
    npt.assert_equal(
        tomllib.loads(_uncommented(text))["qc_rules"],
        config["qc_rules"],
    )


def test_execute_pipeline_passes_only_set_parameters():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        config = {
            "pipeline": [
                {
                    "name": "mask",
                    "cli": "dipy_median_otsu",
                    "input_files": "${io.dwi}",
                    "bvalues_files": "${io.bvals}",
                }
            ]
        }

        # median_otsu deprecates its autocrop argument, which is never set here
        with warnings.catch_warnings():
            warnings.simplefilter("error", ArgsDeprecationWarning)
            info = execute_semantic_pipeline(
                continue_on_error=True,
                config=config,
                io_config={**paths, "out_dir": tmp},
            )
        npt.assert_equal(os.path.exists(info["stages"][0]["outputs"]["out_mask"]), True)


def test_execute_pipeline_stage_failure():
    with TemporaryDirectory() as tmp:
        io_config = {"dwi": os.path.join(tmp, "missing.nii.gz"), "out_dir": tmp}

        with pytest.raises(PipelineError) as error:
            execute_semantic_pipeline(
                continue_on_error=True,
                config=_denoise_mask_config(),
                io_config=io_config,
            )

        npt.assert_equal(error.value.stage, "denoise")
        npt.assert_equal(
            os.path.exists(os.path.join(tmp, "reports", "index.html")), True
        )


def test_execute_pipeline_failed_rerun_hides_previous_reports():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        out_dir = os.path.join(tmp, "out")
        os.makedirs(out_dir)
        reports_dir = os.path.join(out_dir, "reports")

        execute_semantic_pipeline(
            continue_on_error=True,
            config=_denoise_mask_config(),
            io_config={"dwi": paths["dwi"], "out_dir": out_dir},
        )
        first = report.load_stage_records(
            reports_dir=reports_dir, stage_names=["denoise", "mask"]
        )
        npt.assert_equal(first[0]["run_id"], first[1]["run_id"])

        with pytest.raises(PipelineError):
            execute_semantic_pipeline(
                continue_on_error=True,
                config=_denoise_mask_config(),
                io_config={
                    "dwi": os.path.join(tmp, "missing.nii.gz"),
                    "out_dir": out_dir,
                },
                force=True,
            )

        denoise, _ = report.load_stage_records(
            reports_dir=reports_dir, stage_names=["denoise", "mask"]
        )
        npt.assert_equal(denoise["qc"]["status"], "FAIL")
        npt.assert_equal(denoise["run_id"] != first[0]["run_id"], True)
        npt.assert_equal(
            report.load_stage_record(
                reports_dir=reports_dir,
                index=2,
                stage_name="mask",
                run_id=denoise["run_id"],
            ),
            None,
        )
        with open(os.path.join(reports_dir, "index.html"), encoding="utf-8") as f:
            npt.assert_equal("PENDING" in f.read(), True)


def test_execute_pipeline_turns_a_workflow_exit_into_a_stage_failure():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        config = {
            "pipeline": [
                {
                    "name": "mask",
                    "cli": "dipy_median_otsu",
                    "input_files": "${io.dwi}",
                    # two b-value files for one image: the workflow calls sys.exit
                    "bvalues_files": ["${io.bvals}", "${io.bvals}"],
                }
            ]
        }

        with pytest.raises(PipelineError, match="exited with code 1") as error:
            execute_semantic_pipeline(
                continue_on_error=True,
                config=config,
                io_config={**paths, "out_dir": tmp},
            )

        npt.assert_equal(error.value.stage, "mask")
        (record,) = report.load_stage_records(
            reports_dir=os.path.join(tmp, "reports"), stage_names=["mask"]
        )
        npt.assert_equal(record["qc"]["status"], "FAIL")


def test_write_bids_derivative_links_never_replaces_outputs():
    with TemporaryDirectory() as tmp:
        run = _dwi_run(os.path.join(tmp, "ds"))
        deriv = os.path.join(tmp, "deriv")
        run_dir = os.path.join(deriv, "sub-01", "dwi")
        os.makedirs(run_dir)
        named = os.path.join(run_dir, "sub-01_desc-FA_dwimap.nii.gz")
        taken = os.path.join(run_dir, "sub-01_desc-brain_mask.nii.gz")
        other_mask = os.path.join(run_dir, "mask.nii.gz")
        for path, content in ((named, "fa"), (taken, "md"), (other_mask, "mask")):
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)

        execution_info = {
            "stages": [
                {
                    "name": "dti_fit",
                    "cli": "dipy_fit_dti",
                    # out_md is written under the name of the mask derivative
                    "outputs": {"out_fa": named, "out_md": taken},
                },
                {
                    "name": "brain_mask",
                    "cli": "dipy_median_otsu",
                    "outputs": {"out_mask": other_mask},
                },
            ]
        }
        created = _write_bids_derivative_links(
            run=run, deriv_root=deriv, execution_info=execution_info
        )

        for path, content in ((named, "fa"), (taken, "md"), (other_mask, "mask")):
            npt.assert_equal(os.path.islink(path), False)
            with open(path, encoding="utf-8") as f:
                npt.assert_equal(f.read(), content)
        npt.assert_equal(named in created, True)
        npt.assert_equal(taken in created, False)
        npt.assert_equal(
            os.path.exists(os.path.join(run_dir, "sub-01_desc-FA_dwimap.json")), True
        )


def test_execute_pipeline_keeps_only_written_outputs():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        data, affine = load_nifti(paths["dwi"])
        mask = os.path.join(tmp, "mask.nii.gz")
        save_nifti(mask, np.ones(data.shape[:3], dtype=np.uint8), affine)
        config = {
            "pipeline": [
                {
                    "name": "dti",
                    "cli": "dipy_fit_dti",
                    "input_files": "${io.dwi}",
                    "bvalues_files": "${io.bvals}",
                    "bvectors_files": "${io.bvecs}",
                    "mask_files": mask,
                    "save_metrics": ["fa", "md"],
                }
            ]
        }

        info = execute_semantic_pipeline(
            continue_on_error=True, config=config, io_config={**paths, "out_dir": tmp}
        )

        outputs = info["stages"][0]["outputs"]
        npt.assert_equal({"out_fa", "out_md"} <= set(outputs), True)
        npt.assert_equal("out_rd" in outputs, False)
        npt.assert_equal(all(os.path.exists(path) for path in outputs.values()), True)
        (record,) = report.load_stage_records(
            reports_dir=os.path.join(tmp, "reports"), stage_names=["dti"]
        )
        npt.assert_equal(set(record["outputs"]), set(outputs))


def test_full_pipeline_skips_t1_registration_without_t1():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        config = tomllib.loads(templates.get_predefined_pipeline(pipeline_name="full"))
        io_config = {**config["io"], **paths, "pe_dir": "j", "out_dir": tmp}

        info = execute_semantic_pipeline(
            config=config, io_config=io_config, dry_run=True
        )
        no_opposite_pe = {"distortion_correction": "no value for io.dwi_opp_phase"}
        npt.assert_equal(
            info["optional_skips"],
            {
                **no_opposite_pe,
                "synb0_correction": "no value for io.t1w",
                "t1_brain_mask": "no value for io.t1w",
                "t1_registration": "needs the skipped stage(s) t1_brain_mask",
            },
        )

        io_config["t1w"] = paths["dwi"]
        info = execute_semantic_pipeline(
            config=config, io_config=io_config, dry_run=True
        )
        npt.assert_equal(info["optional_skips"], no_opposite_pe)


def test_phase_encoding_is_looked_up_as_the_sucor_flow_does(tmp_path):
    affine = np.eye(4)
    for name in ("AP_dwi", "PA_dwi", "T1"):
        save_nifti(tmp_path / f"{name}.nii.gz", np.zeros((4, 4, 4), "f4"), affine)
    dwi, opposite = str(tmp_path / "AP_dwi.nii.gz"), str(tmp_path / "PA_dwi.nii.gz")
    t1 = str(tmp_path / "T1.nii.gz")

    def filled(**io):
        io_config = {"dwi": dwi, **io}
        warning = _fill_phase_encoding(io_config=io_config)
        return io_config["pe_dir"], warning is not None

    # nothing says it: 'j' is assumed, with a warning
    npt.assert_equal(filled(dwi_opp_phase=opposite), ("j", True))
    npt.assert_equal(filled(t1w=t1), ("j", True))
    npt.assert_equal(filled(), ("j", True))
    # the axis alone, as dcm2niix writes it when it cannot tell the polarity;
    # the eddy-current correction needs it without a second image too
    (tmp_path / "AP_dwi.json").write_text('{"PhaseEncodingAxis": "i"}')
    npt.assert_equal(filled(t1w=t1), ("i", False))
    npt.assert_equal(filled(dwi_opp_phase=opposite), ("i", False))
    npt.assert_equal(filled(), ("i", False))
    # a value in the [io] section is kept
    npt.assert_equal(filled(t1w=t1, pe_dir="k-"), ("k-", False))
    # the phase dimension of the NIfTI header of the DWI alone
    (tmp_path / "AP_dwi.json").unlink()
    img = nib.load(dwi)
    img.header.set_dim_info(phase=2)
    nib.save(nib.Nifti1Image(img.get_fdata(), affine, img.header), dwi)
    npt.assert_equal(filled(), ("k", False))
    save_nifti(dwi, np.zeros((4, 4, 4), "f4"), affine)
    # the sidecar of the other image of the pair is enough
    (tmp_path / "PA_dwi.json").write_text('{"PhaseEncodingDirection": "i-"}')
    npt.assert_equal(filled(dwi_opp_phase=opposite), ("i", False))
    # an annexed (DataLad) image: its sidecar is next to the link
    annexed = tmp_path / "annex" / "AP_dwi.nii.gz"
    annexed.parent.mkdir()
    link = tmp_path / "AP_dwi.nii.gz"
    link.rename(annexed)
    try:
        link.symlink_to(annexed)
    except OSError:
        pytest.skip("symbolic links are not permitted")
    (tmp_path / "AP_dwi.json").write_text('{"PhaseEncodingAxis": "k"}')
    npt.assert_equal(filled(t1w=t1), ("k", False))


def test_pipeline_warnings_reach_the_report(tmp_path):
    paths = _phantom(tmp_path)
    config = {
        "pipeline": [
            {
                "name": "data_info",
                "cli": "dipy_info",
                "input_files": ["${io.dwi}", "${io.bvals}", "${io.bvecs}"],
            },
            {"name": "mask", "cli": "dipy_mask", "input_files": "${io.dwi}", "lb": 15},
            {"name": "mask2", "cli": "dipy_mask", "input_files": "${io.dwi}", "lb": 9},
        ]
    }
    warning = "Phase encoding <unknown>: 'j' is assumed."
    report_path = tmp_path / "report.html"

    info = execute_semantic_pipeline(
        config=config,
        io_config={**paths, "out_dir": str(tmp_path)},
        report_path=str(report_path),
        warnings=[warning],
    )

    # renaming the clashing outputs keeps the input warnings
    npt.assert_equal(info["warnings"], [warning])
    npt.assert_equal(len(info["renamed_outputs"]), 2)
    page = report_path.read_text(encoding="utf-8")
    summary = page.index('<section id="summary">')
    shown = page.index("Phase encoding &lt;unknown&gt;: &#x27;j&#x27; is assumed.")
    assert summary < shown < page.index('<section id="configuration">')
    # the renamed outputs are information, under the references
    renamed = page.index(html.escape(info["renamed_outputs"][0]))
    assert page.index("<h2>Information</h2>") < renamed
    assert page.index("<h2>References</h2>") < page.index("<h2>Information</h2>")
    npt.assert_equal(page.count("<strong>Warning:</strong>"), 1)


@pytest.mark.parametrize("pipeline_name", ["preprocessing", "full"])
def test_pipelines_correct_distortion_with_an_opposite_pe_image(pipeline_name):
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        config = tomllib.loads(
            templates.get_predefined_pipeline(pipeline_name=pipeline_name)
        )
        io_config = {**config["io"], **paths, "t1w": paths["dwi"], "out_dir": tmp}

        # the images alone are not enough: the PE axis must be known
        io_config["dwi_opp_phase"] = paths["dwi"]
        info = execute_semantic_pipeline(
            config=config, io_config=io_config, dry_run=True
        )
        npt.assert_equal(
            info["optional_skips"],
            {
                "distortion_correction": "no value for io.pe_dir",
                "synb0_correction": "no value for io.pe_dir",
            },
        )

        # with an opposite-PE image SUCOR estimates the field, Synb0-SyN is
        # left out, and the eddy-current correction applies the field and
        # corrects the motion
        io_config["pe_dir"] = "j-"
        info = execute_semantic_pipeline(
            config=config, io_config=io_config, dry_run=True
        )
        npt.assert_equal(
            info["optional_skips"],
            {"synb0_correction": "not needed with io.dwi_opp_phase"},
        )
        npt.assert_equal("dipy_correct_motion" in json.dumps(config), False)
        order = info["execution_order"]
        npt.assert_equal(
            order.index("gibbs")
            < order.index("synb0_correction")
            < order.index("distortion_correction")
            < order.index("eddy_correction")
            < order.index("bias_correction"),
            True,
        )
        # the fields are estimated on the raw grid the eddy correction reads
        stages = {stage["name"]: stage for stage in config["pipeline"]}
        for name, key in (
            ("synb0_correction", "dwi_files"),
            ("distortion_correction", "input_files_plus"),
            ("eddy_correction", "input_files"),
        ):
            npt.assert_equal(stages[name][key], "${gibbs.out_unring}")

        # without one, Synb0-SyN estimates the field from the T1 image
        io_config["dwi_opp_phase"] = ""
        info = execute_semantic_pipeline(
            config=config, io_config=io_config, dry_run=True
        )
        npt.assert_equal(
            info["optional_skips"],
            {"distortion_correction": "no value for io.dwi_opp_phase"},
        )

        # with neither, eddy currents and motion are corrected without a field
        io_config["t1w"] = ""
        info = execute_semantic_pipeline(
            config=config, io_config=io_config, dry_run=True
        )
        no_field = {"synb0_correction": "no value for io.t1w"}
        if pipeline_name == "full":
            no_field.update(
                t1_brain_mask="no value for io.t1w",
                t1_registration="needs the skipped stage(s) t1_brain_mask",
            )
        npt.assert_equal(
            info["optional_skips"],
            {**no_field, "distortion_correction": "no value for io.dwi_opp_phase"},
        )


def test_execute_pipeline_optional_t1_registration():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        data, affine = load_nifti(paths["dwi"])
        t1w = os.path.join(tmp, "t1w.nii.gz")
        save_nifti(t1w, shift(data[..., 0], (1.5, -1, 0.5)).astype(np.float32), affine)
        config = {
            "pipeline": [
                {
                    "name": "b0_extraction",
                    "cli": "dipy_extract_b0",
                    "input_files": "${io.dwi}",
                    "bvalues_files": "${io.bvals}",
                },
                {
                    "name": "t1_registration",
                    "cli": "dipy_align_affine",
                    "static_image_files": "${b0_extraction.out_b0}",
                    "moving_image_files": "${io.t1w}",
                    "transform": "rigid",
                    "optional": True,
                },
            ]
        }

        skipped_dir = os.path.join(tmp, "no_t1")
        os.makedirs(skipped_dir)
        info = execute_semantic_pipeline(
            continue_on_error=True,
            config=config,
            io_config={**paths, "t1w": "", "out_dir": skipped_dir},
        )
        npt.assert_equal(info["stages"][1]["skipped"], "optional")
        npt.assert_equal(
            os.path.exists(os.path.join(skipped_dir, "moved.nii.gz")), False
        )
        with open(
            os.path.join(skipped_dir, "reports", "index.html"), encoding="utf-8"
        ) as f:
            npt.assert_equal("badge-optional" in f.read(), True)

        out_dir = os.path.join(tmp, "with_t1")
        os.makedirs(out_dir)
        info = execute_semantic_pipeline(
            continue_on_error=True,
            config=config,
            io_config={**paths, "t1w": t1w, "out_dir": out_dir},
        )
        npt.assert_equal("skipped" in info["stages"][1], False)
        # the 2.5 mm voxels of the phantom turn the voxel shift into millimetres
        npt.assert_array_almost_equal(
            np.loadtxt(info["stages"][1]["outputs"]["out_affine"])[:3, 3],
            [3.75, -2.5, 1.25],
            decimal=0,
        )


def test_stage_isolation_keeps_openmp_out_of_the_child():
    # the spawned child imports this module first: it must not load any of
    # DIPY's compiled extensions, which link the libomp torch crashes on
    code = (
        "import sys, dipy.workflows.stage_isolation; "
        "print(sorted(name for name, module in list(sys.modules.items()) "
        "if name.startswith('dipy') "
        "and str(getattr(module, '__file__', '') or '').endswith(('.so', '.pyd'))))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    npt.assert_equal(result.stdout.strip(), "[]")


def test_execute_stage_isolated():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        outputs = execute_stage_isolated(
            module_name="dipy.workflows.mask",
            class_name="MaskFlow",
            init_params={},
            run_params={"input_files": paths["dwi"], "lb": 15, "out_dir": tmp},
        )
        npt.assert_equal(os.path.exists(os.path.join(tmp, "mask.nii.gz")), True)
        npt.assert_equal(outputs is not None, True)


def test_execute_stage_isolated_reports_child_errors():
    with TemporaryDirectory() as tmp:
        log_file = os.path.join(tmp, "run.log")
        missing = os.path.join(tmp, "nope.nii.gz")

        with (
            file_handler(log_file, level=logging.INFO),
            pytest.raises(RuntimeError, match="File not found") as error,
        ):
            execute_stage_isolated(
                module_name="dipy.workflows.mask",
                class_name="MaskFlow",
                init_params={},
                run_params={"input_files": missing, "lb": 1},
            )
        npt.assert_equal("Traceback" in str(error.value), True)

        # the child appends to the log files of the parent
        with open(log_file, encoding="utf-8") as f:
            text = f.read()
        npt.assert_equal(
            "Isolated stage dipy.workflows.mask.MaskFlow failed" in text, True
        )
        npt.assert_equal(missing in text, True)

        # a child killed before reporting does not hang the parent
        with pytest.raises(RuntimeError, match="without reporting a result"):
            execute_stage_isolated(
                module_name="os", class_name="abort", init_params={}, run_params={}
            )


def test_format_toml_config_nested_values():
    config = {
        "General": {"name": 'quote " and \\ backslash', "tags": ["a", "b"]},
        "io": {"dwi": "C:\\data\\dwi.nii.gz", "flag": False, "empty": ""},
        "pipeline": [
            {
                "name": "track",
                "cli": "dipy_track",
                "inputs": {"pam_files": "${csd.out_pam}", "nested": {"x": 1}},
                "params": {"seed_density": 2, "level_iters": [1000, 500]},
                "bvalues_files": ["${io.bvals}"],
                "optional": True,
                "sigma": 1e-3,
                "skipped": None,
            }
        ],
    }

    parsed = tomllib.loads(format_toml_config(config))
    expected = json.loads(json.dumps(config))
    del expected["pipeline"][0]["skipped"]
    npt.assert_equal(parsed, expected)
    npt.assert_equal(
        tomllib.loads(format_toml_config({"pipeline": [{"name": "a", "x": (1, 2)}]})),
        {"pipeline": [{"name": "a", "x": [1, 2]}]},
    )


def test_validate_pipeline_config_nested_references():
    stages = [
        {"name": "denoise", "cli": "dipy_denoise_nlmeans", "input_files": "${io.dwi}"},
        {
            "name": "mask",
            "cli": "dipy_mask",
            "inputs": {"input_files": ["${ghost.out_file}"]},
            "params": {"lb": "${denoise.out_missing}"},
        },
    ]
    is_valid, errors = validate_pipeline_config(stages)

    npt.assert_equal(is_valid, False)
    npt.assert_equal(any("unknown stage 'ghost'" in e for e in errors), True)
    npt.assert_equal(any("Unknown output 'out_missing'" in e for e in errors), True)


def test_resolve_stage_parameters_rejects_stages_without_outputs():
    stage = {"input_files": "${denoise.out_denoised}"}

    with pytest.raises(PipelineError, match="stage 'denoise' has no outputs"):
        resolve_stage_parameters(stage, {}, {}, known_stages=["denoise", "mask"])

    # without the list of stages, unknown references are left for validation
    npt.assert_equal(resolve_stage_parameters(stage, {}, {}), stage)


def test_check_start_stage():
    check_start_stage(start=None, stage_names=["a"])
    check_start_stage(start="a", stage_names=["a"])
    with pytest.raises(PipelineError, match="Did you mean: mask"):
        check_start_stage(start="masq", stage_names=["denoise", "mask"])


def test_discover_stage_outputs_ignores_lookalikes():
    with TemporaryDirectory() as tmp:
        stage = {"name": "denoise", "cli": "dipy_denoise_nlmeans"}
        io_config = {"out_dir": tmp}

        # a dangling BIDS link and a file whose name ends like an output
        os.symlink(
            os.path.join(tmp, "gone.nii.gz"),
            os.path.join(tmp, "sub-01_desc-denoised_dwi.nii.gz"),
        )
        open(os.path.join(tmp, "my_denoised.nii.gz"), "w", encoding="utf-8").close()
        open(os.path.join(tmp, "denoised.nii.gz"), "w", encoding="utf-8").close()
        npt.assert_equal(
            discover_stage_outputs(
                stage_name="denoise", stage_config=stage, io_config=io_config
            ),
            {"out_dir": tmp},
        )

        # the default name is found only when it resolves to a file
        default = os.path.join(tmp, "dwi_nlmeans.nii.gz")
        os.symlink(os.path.join(tmp, "gone.nii.gz"), default)
        npt.assert_equal(
            "out_denoised"
            in discover_stage_outputs(
                stage_name="denoise", stage_config=stage, io_config=io_config
            ),
            False,
        )

        # names set under params and resolved against [io] are honoured
        dti = {
            "name": "dti",
            "cli": "dipy_fit_dti",
            "params": {"out_fa": "${io.prefix}_fa.nii.gz"},
        }
        open(os.path.join(tmp, "kfa.nii.gz"), "w", encoding="utf-8").close()
        found = discover_stage_outputs(
            stage_name="dti", stage_config=dti, io_config={**io_config, "prefix": "s"}
        )
        npt.assert_equal("out_fa" in found, False)
        open(os.path.join(tmp, "s_fa.nii.gz"), "w", encoding="utf-8").close()
        found = discover_stage_outputs(
            stage_name="dti", stage_config=dti, io_config={**io_config, "prefix": "s"}
        )
        npt.assert_equal(found["out_fa"], os.path.join(tmp, "s_fa.nii.gz"))


def test_fill_io_section_resets_run_keys():
    with TemporaryDirectory() as tmp:
        config = {"io": {"t1w": "other_t1.nii.gz", "session": "9", "atlas": "a"}}

        io_config = _fill_io_section(
            config=config,
            overrides={"t1w": None, "session": "", "atlas": None},
            out_dir=tmp,
            out_report="report.toml",
            reset_keys={"t1w", "session"},
        )

        npt.assert_equal(io_config["t1w"], "")
        npt.assert_equal(io_config["session"], "")
        npt.assert_equal(io_config["atlas"], "a")


def test_execute_pipeline_dry_run_keeps_user_config():
    with TemporaryDirectory() as tmp:
        out_dir = os.path.join(tmp, "out")
        config_file = os.path.join(tmp, "mine.toml")
        text = (
            "[[pipeline]]\n"
            'name = "d1"\ncli = "dipy_denoise_nlmeans"\ninput_files = "a"\n\n'
            "[[pipeline]]\n"
            'name = "d2"\ncli = "dipy_denoise_nlmeans"\ninput_files = "b"\n'
        )
        with open(config_file, "w", encoding="utf-8") as f:
            f.write(text)
        with open(config_file, "rb") as f:
            config = tomllib.load(f)

        execute_semantic_pipeline(
            config=config,
            io_config={"out_dir": out_dir},
            config_file_path=config_file,
            dry_run=True,
        )

        with open(config_file, encoding="utf-8") as f:
            npt.assert_equal(f.read(), text)
        with open(os.path.join(out_dir, "mine_resolved.toml"), "rb") as f:
            saved = tomllib.load(f)
        npt.assert_equal(
            [s["out_denoised"] for s in saved["pipeline"]],
            ["denoised_d1.nii.gz", "denoised_d2.nii.gz"],
        )


def test_execute_pipeline_user_mask_wins_over_previous_outputs():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        out_dir = os.path.join(tmp, "out")
        os.makedirs(out_dir)
        config = {
            "pipeline": [
                {
                    "name": "mask",
                    "cli": "dipy_median_otsu",
                    "input_files": "${io.dwi}",
                    "bvalues_files": "${io.bvals}",
                },
                {
                    "name": "dti",
                    "cli": "dipy_fit_dti",
                    "input_files": "${io.dwi}",
                    "bvalues_files": "${io.bvals}",
                    "bvectors_files": "${io.bvecs}",
                    "mask_files": "${mask.out_mask}",
                    "save_metrics": ["fa"],
                },
            ]
        }

        info = execute_semantic_pipeline(
            continue_on_error=True,
            config=config,
            io_config={**paths, "out_dir": out_dir},
        )
        auto_mask = info["stages"][0]["outputs"]["out_mask"]
        npt.assert_equal(os.path.exists(auto_mask), True)
        fa = info["stages"][1]["outputs"]["out_fa"]
        mtime = os.path.getmtime(fa)

        data, affine = load_nifti(paths["dwi"])
        user_mask = os.path.join(tmp, "user_mask.nii.gz")
        save_nifti(user_mask, np.ones(data.shape[:3], dtype=np.uint8), affine)
        info = execute_semantic_pipeline(
            continue_on_error=True,
            config=config,
            io_config={**paths, "mask": user_mask, "out_dir": out_dir},
        )

        npt.assert_equal(info["stages"][0]["skipped"], "user_mask")
        npt.assert_equal(info["stages"][0]["outputs"]["out_mask"], user_mask)
        # the fit reads the user mask, so its earlier outputs are recomputed
        npt.assert_equal("skipped" in info["stages"][1], False)
        npt.assert_equal(os.path.getmtime(fa) > mtime, True)


def test_execute_pipeline_reruns_stages_downstream_of_a_rerun():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        out_dir = os.path.join(tmp, "out")
        os.makedirs(out_dir)
        io_config = {"dwi": paths["dwi"], "out_dir": out_dir}

        execute_semantic_pipeline(
            continue_on_error=True, config=_denoise_mask_config(), io_config=io_config
        )

        # the denoised volume is gone: denoise runs again, and so must mask
        mask_file = os.path.join(out_dir, "mask.nii.gz")
        mtime = os.path.getmtime(mask_file)
        os.remove(os.path.join(out_dir, "dwi_nlmeans.nii.gz"))
        info = execute_semantic_pipeline(
            continue_on_error=True, config=_denoise_mask_config(), io_config=io_config
        )
        npt.assert_equal([s.get("skipped") for s in info["stages"]], [None, None])
        npt.assert_equal(os.path.getmtime(mask_file) > mtime, True)

        # a stage whose parameters changed runs again, its inputs do not
        changed = _denoise_mask_config()
        changed["pipeline"][1]["lb"] = 10
        info = execute_semantic_pipeline(
            continue_on_error=True, config=changed, io_config=io_config
        )
        npt.assert_equal([s.get("skipped") for s in info["stages"]], ["restart", None])

        info = execute_semantic_pipeline(
            continue_on_error=True, config=changed, io_config=io_config
        )
        npt.assert_equal(
            [s.get("skipped") for s in info["stages"]], ["restart", "restart"]
        )

        # outputs written to a directory the first run created are reused
        nested = _denoise_mask_config()
        nested["pipeline"][0]["out_dir"] = "${io.out_dir}/denoised"
        for expected in ([None, None], ["restart", "restart"]):
            info = execute_semantic_pipeline(
                continue_on_error=True, config=nested, io_config=io_config
            )
            npt.assert_equal([s.get("skipped") for s in info["stages"]], expected)


def _dwi_run(root):
    """A DWIRun of a one subject dataset rooted at ``root``."""
    dwi = os.path.join(root, "sub-01", "dwi", "sub-01_dwi.nii.gz")
    os.makedirs(os.path.dirname(dwi))
    return DWIRun(root=root, dwi=dwi, entities={"sub": "01"})


def test_write_bids_derivative_links():
    with TemporaryDirectory() as tmp:
        run = _dwi_run(os.path.join(tmp, "ds"))
        deriv = os.path.join(tmp, "deriv")
        run_dir = os.path.join(deriv, "sub-01", "dwi")
        outputs = {}
        for stage in ("dti", "force", "tracking"):
            os.makedirs(os.path.join(run_dir, stage))
            outputs[stage] = {}
            for key, name in (
                ("out_fa", "fa.nii.gz"),
                ("out_md", "md.nii.gz"),
                ("out_tractogram", "tractogram.trx"),
                ("out_mask", "mask"),
            ):
                path = os.path.join(run_dir, stage, name)
                open(path, "w", encoding="utf-8").close()
                outputs[stage][key] = path

        execution_info = {
            "stages": [
                {"name": "dti_fit", "cli": "dipy_fit_dti", "outputs": outputs["dti"]},
                {
                    "name": "force_fit",
                    "cli": "dipy_fit_force",
                    "outputs": {"out_fa": outputs["force"]["out_fa"]},
                },
                {
                    "name": "track_csd",
                    "cli": "dipy_track",
                    "outputs": {
                        "out_tractogram": outputs["tracking"]["out_tractogram"]
                    },
                },
            ]
        }
        del outputs["dti"]["out_tractogram"]

        created = _write_bids_derivative_links(
            run=run, deriv_root=deriv, execution_info=execution_info
        )

        npt.assert_equal(
            sorted(os.path.basename(link) for link in created),
            [
                "sub-01_desc-FAdti_dwimap.nii.gz",
                "sub-01_desc-FAforce_dwimap.nii.gz",
                "sub-01_desc-MD_dwimap.nii.gz",
                "sub-01_desc-brain_mask",
                "sub-01_desc-trackcsd_tractography.trx",
            ],
        )
        npt.assert_equal(
            os.path.realpath(
                os.path.join(run_dir, "sub-01_desc-FAforce_dwimap.nii.gz")
            ),
            os.path.realpath(outputs["force"]["out_fa"]),
        )

        with open(
            os.path.join(run_dir, "sub-01_desc-FAdti_dwimap.json"), encoding="utf-8"
        ) as f:
            sidecar = json.load(f)
        npt.assert_equal(
            sidecar["RawSources"], ["bids:raw:sub-01/dwi/sub-01_dwi.nii.gz"]
        )
        npt.assert_equal(sidecar["GeneratedByStage"]["name"], "dti_fit")
        # an output without extension still gets a named sidecar
        npt.assert_equal(
            os.path.exists(os.path.join(run_dir, "sub-01_desc-brain_mask.json")), True
        )


def _all_choices():
    """Answers selecting every preprocessing step and reconstruction."""
    preprocessing = {
        "denoise_patch2self": True,
        "reslice": True,
        "gibbs": True,
        "motion_correction": True,
        "bias_correction": True,
        "mask": True,
    }
    methods = ["dti", "force", "dki", "csd", "csa", "gqi", "mapmri"]
    return preprocessing, methods


def test_interactive_pipeline_config_is_valid():
    preprocessing, methods = _all_choices()
    config = interactive.pipeline_config_from_choices(
        preprocessing=preprocessing,
        recon_methods=methods,
        brain_extraction_method="median_otsu",
        tracking_methods=["dti", "csd"],
        mapmri_timing=(0.0157, 0.0365),
    )
    stages = config["pipeline"]

    npt.assert_equal(validate_pipeline_config(stages), (True, []))
    npt.assert_equal(
        [s["name"] for s in stages[:7]],
        [
            "data_info",
            "denoise_patch2self",
            "gibbs",
            "motion",
            "bias",
            "reslice",
            "mask",
        ],
    )
    # the order documented in the full template, after denoising; the
    # interactive builder takes no phase encoding, so it has no distortion
    # correction, and corrects the motion where the template corrects eddy
    # currents and motion
    full = tomllib.loads(templates.get_predefined_pipeline(pipeline_name="full"))
    distortion = ("synb0_correction", "distortion_correction")
    full_clis = [
        "dipy_correct_motion" if s["cli"] == "dipy_correct_eddy" else s["cli"]
        for s in full["pipeline"]
        if s["name"] not in distortion
    ]
    npt.assert_equal([s["cli"] for s in stages[2:6]], full_clis[2:6])

    # every stage after motion correction reads the rotated b-vectors
    after_motion = stages[4:]
    for stage in after_motion:
        for key in ("bvec", "bvectors_files", "bvecs_files"):
            if key in stage:
                npt.assert_equal(stage[key], "${motion.out_bvecs}")
    npt.assert_equal(
        any("${io.bvecs}" in json.dumps(stage) for stage in after_motion), False
    )

    with pytest.raises(ValueError, match="MAPMRI"):
        interactive.pipeline_config_from_choices(
            preprocessing=preprocessing,
            recon_methods=["dti", "mapmri"],
            brain_extraction_method="median_otsu",
            tracking_methods=[],
        )


def _interactive_call(expression, answers):
    """Evaluate an interactive prompt in a child fed ``answers`` on stdin."""
    code = (
        "import json; from dipy.workflows import interactive; "
        f"print('RESULT=' + json.dumps({expression}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        input=answers,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        check=True,
    )
    line = next(x for x in result.stdout.splitlines() if "RESULT=" in x)
    return json.loads(line.split("RESULT=", 1)[1])


def test_interactive_prompts_read_answers():
    # the recommended defaults include the brain mask the fits rely on
    selected = _interactive_call(
        "interactive.interactive_preprocessing_selection()", "\n"
    )
    npt.assert_equal(selected["mask"], True)
    npt.assert_equal(selected["denoise_patch2self"], True)

    timing = _interactive_call(
        "interactive.interactive_mapmri_timing()", "abc\n0.0157\n-1\n0.0365\n"
    )
    npt.assert_equal(timing, [0.0157, 0.0365])


def test_interactive_synthseg_check_does_not_load_torch():
    code = (
        "import sys; from dipy.workflows import interactive; "
        "interactive.check_synthseg_available(); print('torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    npt.assert_equal(result.stdout.strip(), "False")


def test_interactive_menu_offers_the_recommended_pipeline():
    data_chars = interactive.DataCharacteristics(
        num_bvals=2,
        unique_bvals=[0, 1000],
        is_single_shell=True,
        is_multi_shell=False,
        supports_dki=False,
        recommended_pipeline="tractography",
        recommended_methods=["dti", "csd"],
    )

    npt.assert_equal(
        interactive.pipeline_menu(data_chars=data_chars, log_level=logging.INFO),
        ["tractography", "full"],
    )
    npt.assert_equal(
        interactive.pipeline_menu(data_chars=data_chars, log_level=logging.DEBUG),
        templates.list_predefined_pipelines(),
    )


def test_format_toml_config_dates_and_times():
    config = {
        "General": {
            "day": date(1979, 5, 27),
            "clock": time(7, 32, 0, 500000),
            "local": datetime(1979, 5, 27, 7, 32),  # noqa: DTZ001
            "utc": datetime(1979, 5, 27, 7, 32, tzinfo=UTC),
            "offset": datetime(
                1979, 5, 27, 0, 32, 0, 999999, tzinfo=timezone(timedelta(hours=-7))
            ),
            "list": [date(2024, 5, 1), time(0, 0)],
        }
    }
    npt.assert_equal(tomllib.loads(format_toml_config(config)), config)

    parsed = tomllib.loads("[General]\nwhen = 2024-05-01T10:00:00+02:00\n")
    npt.assert_equal(tomllib.loads(format_toml_config(parsed)), parsed)

    with pytest.raises(TypeError, match="time of day with an offset"):
        format_toml_config({"t": time(7, 32, tzinfo=UTC)})


def test_config_files_are_utf8_whatever_the_locale():
    code = (
        "import locale, sys\n"
        "from dipy.workflows import combined_workflow as cw\n"
        "encoding = locale.getpreferredencoding(False)\n"
        "assert '\\u2192'.encode(encoding, 'replace') == b'?', encoding\n"
        "out = sys.argv[1]\n"
        "config = {'General': {'name': 'a \\u2192 b'}}\n"
        "path = cw._write_pipeline_config(config=config, out_dir=out, "
        "timestamp='t', pipeline_name='p')\n"
        "path = cw._write_resolved_config(config=config, config_file_path=path, "
        "out_dir=out, overwrite=False)\n"
        "cw._save_stage_state(out_dir=out, stage_state={'s \\u2192': {}})\n"
        "assert cw._load_stage_state(out_dir=out) == {'s \\u2192': {}}\n"
        "cw._save_timing_cache(out_dir=out, fingerprint='f', "
        "timing_data={'s \\u2192': 1.0})\n"
        "assert cw._load_timing_cache(out_dir=out, fingerprint='f') == "
        "{'s \\u2192': 1.0}\n"
        "print(path)\n"
    )
    # under the C locale, Linux decodes a non-ASCII -c argument to surrogates
    assert code.isascii()
    env = {**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0"}
    env.pop("PYTHONUTF8", None)
    with TemporaryDirectory() as tmp:
        result = subprocess.run(
            [sys.executable, "-X", "utf8=0", "-c", code, tmp],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            check=False,
        )
        npt.assert_equal(result.returncode, 0, err_msg=result.stderr)
        with open(result.stdout.splitlines()[-1], "rb") as f:
            npt.assert_equal(
                tomllib.loads(f.read().decode("utf-8"))["General"]["name"],
                "a \u2192 b",
            )


def _three_stage_config():
    """Bias field correction, named-mixing denoising and a no-op reslicing.

    Each stage writes an output its default name does not predict: the bias
    field correction renames its output, the denoising prefixes it with the
    input names and the reslicing returns its input, the volume already
    having the target voxel size.
    """
    return {
        "General": {"name": "test"},
        "pipeline": [
            {
                "name": "bias",
                "cli": "dipy_correct_biasfield",
                "input_files": "${io.dwi}",
                "bval": "${io.bvals}",
                "bvec": "${io.bvecs}",
                "method": "bspline",
            },
            {
                "name": "denoise",
                "cli": "dipy_denoise_nlmeans",
                "input_files": "${bias.out_corrected}",
                "mix_names": True,
            },
            {
                "name": "reslice",
                "cli": "dipy_reslice",
                "input_files": "${denoise.out_denoised}",
                "new_vox_size": [2.5],
            },
            {
                "name": "b0",
                "cli": "dipy_extract_b0",
                "input_files": "${reslice.out_resliced}",
                "bvalues_files": "${io.bvals}",
            },
        ],
    }


def test_execute_pipeline_resumes_stages_with_unpredictable_outputs():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        out_dir = os.path.join(tmp, "out")
        io_config = {**paths, "out_dir": out_dir}

        info = execute_semantic_pipeline(
            continue_on_error=True, config=_three_stage_config(), io_config=io_config
        )
        npt.assert_equal([s.get("skipped") for s in info["stages"]], [None] * 4)
        outputs = {s["name"]: s["outputs"] for s in info["stages"]}
        denoised = os.path.join(out_dir, "dwi_biasfield_corrected__dwi_nlmeans.nii.gz")
        npt.assert_equal(
            str(outputs["bias"]["out_corrected"]),
            os.path.join(out_dir, "dwi_biasfield_corrected.nii.gz"),
        )
        npt.assert_equal(str(outputs["denoise"]["out_denoised"]), denoised)
        npt.assert_equal(str(outputs["reslice"]["out_resliced"]), denoised)

        state = _load_stage_state(out_dir=out_dir)
        npt.assert_equal(
            state["reslice"]["outputs"],
            {"out_resliced": os.path.basename(denoised)},
        )

        b0 = os.path.join(out_dir, "b0.nii.gz")
        mtime = os.path.getmtime(b0)
        info = execute_semantic_pipeline(
            continue_on_error=True, config=_three_stage_config(), io_config=io_config
        )
        npt.assert_equal([s.get("skipped") for s in info["stages"]], ["restart"] * 4)
        npt.assert_equal(info["stages"][2]["outputs"]["out_resliced"], denoised)
        npt.assert_equal(os.path.getmtime(b0), mtime)

        info = execute_semantic_pipeline(
            continue_on_error=True,
            config=_three_stage_config(),
            io_config=io_config,
            start="b0",
        )
        npt.assert_equal(
            [s.get("skipped") for s in info["stages"]], ["restart"] * 3 + [None]
        )
        npt.assert_equal(info["stages"][1]["outputs"]["out_denoised"], denoised)

        # a recorded output deleted since is computed again
        os.remove(denoised)
        info = execute_semantic_pipeline(
            continue_on_error=True, config=_three_stage_config(), io_config=io_config
        )
        npt.assert_equal(
            [s.get("skipped") for s in info["stages"]], ["restart", None, None, None]
        )


def _denoise_dti_config(*, patch_radius, mask):
    return {
        "General": {"name": "test"},
        "pipeline": [
            {
                "name": "denoise",
                "cli": "dipy_denoise_nlmeans",
                "input_files": "${io.dwi}",
                "patch_radius": patch_radius,
            },
            {
                "name": "dti",
                "cli": "dipy_fit_dti",
                "input_files": "${denoise.out_denoised}",
                "bvalues_files": "${io.bvals}",
                "bvectors_files": "${io.bvecs}",
                "mask_files": mask,
                "save_metrics": ["fa"],
            },
        ],
    }


def test_execute_pipeline_reruns_stages_left_behind_by_a_failed_run():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        mask = os.path.join(tmp, "mask.nii.gz")
        save_nifti(mask, np.ones((24, 24, 16), np.uint8), np.diag([2.5] * 3 + [1]))
        out_dir = os.path.join(tmp, "out")
        io_config = {**paths, "out_dir": out_dir}
        fa = os.path.join(out_dir, "fa.nii.gz")
        denoised = os.path.join(out_dir, "dwi_nlmeans.nii.gz")

        execute_semantic_pipeline(
            continue_on_error=True,
            config=_denoise_dti_config(patch_radius=1, mask=mask),
            io_config=io_config,
        )

        # denoise runs again with new parameters, then dti fails
        with open(paths["bvecs"], encoding="utf-8") as f:
            bvecs = f.read()
        with open(paths["bvecs"], "w", encoding="utf-8") as f:
            f.write("garbage\n")
        with pytest.raises(PipelineError) as error:
            execute_semantic_pipeline(
                continue_on_error=True,
                config=_denoise_dti_config(patch_radius=2, mask=mask),
                io_config=io_config,
            )
        npt.assert_equal(error.value.stage, "dti")
        npt.assert_equal(os.path.getmtime(fa) < os.path.getmtime(denoised), True)
        npt.assert_equal(_load_stage_state(out_dir=out_dir)["dti"]["invalid"], True)

        # dti, computed from the previous denoised volume, cannot be reused
        with open(paths["bvecs"], "w", encoding="utf-8") as f:
            f.write(bvecs)
        info = execute_semantic_pipeline(
            continue_on_error=True,
            config=_denoise_dti_config(patch_radius=2, mask=mask),
            io_config=io_config,
        )
        npt.assert_equal([s.get("skipped") for s in info["stages"]], ["restart", None])
        npt.assert_equal(os.path.getmtime(fa) > os.path.getmtime(denoised), True)
        npt.assert_equal("invalid" in _load_stage_state(out_dir=out_dir)["dti"], False)

        info = execute_semantic_pipeline(
            continue_on_error=True,
            config=_denoise_dti_config(patch_radius=2, mask=mask),
            io_config=io_config,
        )
        npt.assert_equal(
            [s.get("skipped") for s in info["stages"]], ["restart", "restart"]
        )


def test_execute_pipeline_refuses_to_overwrite_its_inputs():
    def digest(path):
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    config = {
        "General": {"name": "test"},
        "pipeline": [
            {
                "name": "denoise",
                "cli": "dipy_denoise_nlmeans",
                "input_files": "${io.dwi}",
            }
        ],
    }
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        execute_semantic_pipeline(
            continue_on_error=True, config=config, io_config={**paths, "out_dir": tmp}
        )
        denoised = os.path.join(tmp, "dwi_nlmeans.nii.gz")
        before = digest(denoised)

        # the denoised volume fed back as the input of the same pipeline
        with pytest.raises(PipelineError, match="would overwrite its input file"):
            execute_semantic_pipeline(
                continue_on_error=True,
                config=config,
                io_config={**paths, "dwi": denoised, "out_dir": tmp},
            )
        npt.assert_equal(digest(denoised), before)

        # an [io] file the stage does not read is protected as well
        with pytest.raises(PipelineError, match="io.bvals"):
            execute_semantic_pipeline(
                continue_on_error=True,
                config=config,
                io_config={**paths, "bvals": denoised, "out_dir": tmp},
            )
        npt.assert_equal(digest(denoised), before)


def test_planned_stage_outputs_follow_the_naming_options():
    workflow_class = NLMeansFlow
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        run_params = {"input_files": paths["dwi"], "out_dir": tmp}
        npt.assert_equal(
            _planned_stage_outputs(
                workflow_class=workflow_class, init_params={}, run_params=run_params
            ),
            [os.path.join(os.path.abspath(tmp), "dwi_nlmeans.nii.gz")],
        )
        npt.assert_equal(
            _planned_stage_outputs(
                workflow_class=workflow_class,
                init_params={"mix_names": True},
                run_params={**run_params, "out_denoised": "d.nii.gz"},
            ),
            [os.path.join(os.path.abspath(tmp), "dwi__d.nii.gz")],
        )
        npt.assert_equal(
            _planned_stage_outputs(
                workflow_class=workflow_class,
                init_params={},
                run_params={"input_files": os.path.join(tmp, "missing.nii.gz")},
            ),
            [],
        )


def test_execute_pipeline_trusts_no_output_after_an_unreadable_state():
    with TemporaryDirectory() as tmp:
        paths = _phantom(tmp)
        out_dir = os.path.join(tmp, "out")
        io_config = {"dwi": paths["dwi"], "out_dir": out_dir}
        execute_semantic_pipeline(
            continue_on_error=True, config=_denoise_mask_config(), io_config=io_config
        )

        state = os.path.join(out_dir, "pipeline_state.json")
        with open(state, "w", encoding="utf-8") as f:
            f.write('{"stages": {"denoise": ')
        info = execute_semantic_pipeline(
            continue_on_error=True, config=_denoise_mask_config(), io_config=io_config
        )
        npt.assert_equal([s.get("skipped") for s in info["stages"]], [None, None])
        npt.assert_equal(
            sorted(_load_stage_state(out_dir=out_dir)), ["denoise", "mask"]
        )
        npt.assert_equal([f for f in os.listdir(out_dir) if f.endswith(".tmp")], [])

        info = execute_semantic_pipeline(
            continue_on_error=True, config=_denoise_mask_config(), io_config=io_config
        )
        npt.assert_equal(
            [s.get("skipped") for s in info["stages"]], ["restart", "restart"]
        )


def test_disk_estimate_follows_the_grid_and_the_tracking(tmp_path):
    paths = _phantom(tmp_path)
    stages = tomllib.loads(templates.get_predefined_pipeline(pipeline_name="full"))[
        "pipeline"
    ]
    io_config = {"dwi": paths["dwi"]}
    total, itemized = estimate_pipeline_disk_usage(
        pipeline_stages=stages, io_config=io_config
    )
    sizes = {(stage, name): size for stage, name, size in itemized}
    npt.assert_equal(total, sum(sizes.values()))
    tractogram = sizes[("tracking", "out_tractogram.trx")]
    npt.assert_equal(sizes[("register", "moved.trx")], tractogram)
    npt.assert_equal(tractogram, max(sizes.values()))
    # the phantom is float32: reslicing its 2.5 mm voxels to 2.5 mm keeps size
    npt.assert_equal(
        sizes[("reslice", "resliced.nii.gz")], sizes[("gibbs", "dwi_unring.nii.gz")]
    )

    def tracking_size(**options):
        changed = [{**s, **options} if s["name"] == "tracking" else s for s in stages]
        _, items = estimate_pipeline_disk_usage(
            pipeline_stages=changed, io_config=io_config
        )
        return {(a, b): c for a, b, c in items}[("tracking", "out_tractogram.trx")]

    npt.assert_equal(tracking_size(seed_density=1) * 8, tractogram)
    npt.assert_equal(tracking_size(step_size=0.25), 2 * tractogram)

    resliced = [
        {**s, "new_vox_size": 1.25} if s["name"] == "reslice" else s for s in stages
    ]
    _, items = estimate_pipeline_disk_usage(
        pipeline_stages=resliced, io_config=io_config
    )
    finer = {(a, b): c for a, b, c in items}
    npt.assert_allclose(
        finer[("reslice", "resliced.nii.gz")] / sizes[("reslice", "resliced.nii.gz")],
        8,
        rtol=0.01,
    )
    npt.assert_equal(
        estimate_pipeline_disk_usage(pipeline_stages=stages, io_config={}), (0, [])
    )


def test_disk_estimate_reads_the_parameter_tables(tmp_path):
    paths = _phantom(tmp_path)
    stages = tomllib.loads(templates.get_predefined_pipeline(pipeline_name="full"))[
        "pipeline"
    ]

    def estimate(changed):
        _, items = estimate_pipeline_disk_usage(
            pipeline_stages=changed, io_config={"dwi": paths["dwi"]}
        )
        return {(a, b): c for a, b, c in items}

    def nest(name, params):
        return [
            {
                **{k: v for k, v in s.items() if k not in params},
                "params": params,
            }
            if s["name"] == name
            else s
            for s in stages
        ]

    flat = estimate(stages)
    tracking = estimate(
        nest("tracking", {"seed_density": 1, "out_tractogram": "t.trx"})
    )
    npt.assert_equal(
        tracking[("tracking", "t.trx")] * 8, flat[("tracking", "out_tractogram.trx")]
    )
    resliced = estimate(nest("reslice", {"new_vox_size": 1.25}))
    npt.assert_allclose(
        resliced[("reslice", "resliced.nii.gz")] / flat[("reslice", "resliced.nii.gz")],
        8,
        rtol=0.01,
    )
