import re
import tomllib

import numpy as np
import numpy.testing as npt

from dipy.workflows import templates
from dipy.workflows.qc import _metric, apply_rules, qc_result
from dipy.workflows.qc_rules import (
    QC_RULES,
    check_rules,
    config_rule_errors,
    default_rules,
    format_rule,
    format_rules_toml,
    rule_measure,
    rule_overrides,
    stage_rules,
)


def test_rule_measure_strips_the_kind_prefix():
    npt.assert_equal(rule_measure(rule="min_streamlines"), "streamlines")
    npt.assert_equal(rule_measure(rule="max_short_fraction"), "short_fraction")
    npt.assert_equal(rule_measure(rule="required_bundles"), "bundles")
    npt.assert_equal(rule_measure(rule="same_grid"), "same_grid")


def test_check_rules_kinds():
    rules = {
        "min_streamlines": 100,
        "max_scale": 1.3,
        "min_scale": 0.7,
        "required_bundles": ["CST_L", "CST_R"],
        "same_grid": True,
        "max_short_fraction": 0.5,
    }
    measures = {
        "streamlines": 80,
        "scale": [0.9, 1.4, 1.0],
        "bundles": ["CST_L", "AF_L"],
        "same_grid": True,
    }
    results = {r["rule"]: r for r in check_rules(rules=rules, measures=measures)}

    npt.assert_equal(results["min_streamlines"]["ok"], False)
    # a measure holding several values is judged on its worst one
    npt.assert_equal(results["max_scale"]["value"], 1.4)
    npt.assert_equal(results["max_scale"]["ok"], False)
    npt.assert_equal(results["min_scale"]["value"], 0.9)
    npt.assert_equal(results["min_scale"]["ok"], True)
    npt.assert_equal(results["required_bundles"]["value"], "CST_R")
    npt.assert_equal(results["required_bundles"]["ok"], False)
    npt.assert_equal(results["same_grid"]["ok"], True)
    # a measure the QC could not compute is not checked, never broken
    npt.assert_equal(results["max_short_fraction"]["ok"], None)

    npt.assert_equal(
        format_rule(result=results["min_streamlines"]), "min_streamlines: 80 < 100"
    )
    npt.assert_equal(
        format_rule(result=results["required_bundles"]),
        "required_bundles: missing CST_R",
    )
    npt.assert_equal(
        format_rule(result=results["max_short_fraction"]),
        "max_short_fraction: not measured",
    )


def test_stage_rules_precedence():
    rules = stage_rules(
        cli="dipy_track",
        config_rules={
            "dipy_track": {"min_streamlines": 10, "min_long_fraction": False}
        },
        stage_rules={"min_streamlines": 5},
    )
    npt.assert_equal(rules["min_streamlines"], 5)
    npt.assert_equal("min_long_fraction" in rules, False)
    npt.assert_equal(
        rules["max_short_fraction"], QC_RULES["dipy_track"]["max_short_fraction"]
    )
    npt.assert_equal(stage_rules(cli="dipy_unknown"), {})


def test_config_rule_errors():
    config = {
        "qc_rules": {
            "dipy_track": {"min_streamline": 3, "max_short_fraction": "half"},
            "dipy_unknown": {},
        },
        "pipeline": [
            {"name": "info", "cli": "dipy_info", "qc_rules": {"min_b0_volumes": False}},
            {
                "name": "bundles",
                "cli": "dipy_recobundles",
                "qc_rules": {"required_bundles": "CST_L"},
            },
        ],
    }
    errors = config_rule_errors(config=config)
    npt.assert_equal(len(errors), 4)
    assert any("unknown rule 'min_streamline'" in e for e in errors)
    assert any("'max_short_fraction' takes a number" in e for e in errors)
    assert any("no hard QC rule exists for 'dipy_unknown'" in e for e in errors)
    assert any("Stage 'bundles'" in e and "list of names" in e for e in errors)
    npt.assert_equal(config_rule_errors(config={"pipeline": []}), [])


def _uncommented(text):
    return re.sub(r"(?m)^# (\[qc_rules\.|[a-z0-9_]+ = )", r"\1", text)


def test_default_rules_round_trip_through_toml():
    clis = ["dipy_info", "dipy_mask", "dipy_track", "dipy_recobundles"]
    text = format_rules_toml(clis=clis)
    # commented out, the defaults document the rules without freezing them
    npt.assert_equal(tomllib.loads(text), {})
    parsed = tomllib.loads(_uncommented(text))["qc_rules"]
    npt.assert_equal(parsed, default_rules(clis=clis))
    npt.assert_equal(list(parsed), ["dipy_info", "dipy_track", "dipy_recobundles"])
    assert text.startswith("# Hard QC rules.")


def test_default_rules_keep_their_type_through_toml():
    text = format_rules_toml(clis=["dipy_reslice", "dipy_track"], skip={"dipy_track"})
    parsed = tomllib.loads(_uncommented(text))["qc_rules"]
    npt.assert_equal(list(parsed), ["dipy_reslice"])
    limit = parsed["dipy_reslice"]["max_fov_shift_voxels"]
    npt.assert_equal((type(limit), limit), (float, 1.0))
    npt.assert_equal(format_rules_toml(clis=["dipy_track"], skip={"dipy_track"}), "")


def test_templates_document_the_rules_of_their_stages():
    for name, entry in templates.PREDEFINED_PIPELINES.items():
        npt.assert_equal(
            "qc_rules" in tomllib.loads(entry["config"]), False, err_msg=name
        )
        config = tomllib.loads(_uncommented(entry["config"]))
        clis = {stage["cli"] for stage in config["pipeline"]}
        npt.assert_equal(
            set(config["qc_rules"]), clis & set(QC_RULES), err_msg=f"template {name}"
        )
        npt.assert_equal(config_rule_errors(config=config), [])
    assert re.search(r"--continue_on_error", templates.FULL_PIPELINE)


def test_rule_overrides_lists_the_values_that_differ_from_the_defaults():
    default = QC_RULES["dipy_correct_motion"]["max_mean_fd_mm"]
    config = {
        "qc_rules": {
            "dipy_correct_motion": {"max_mean_fd_mm": default + 0.5},
            "dipy_info": dict(QC_RULES["dipy_info"]),
        },
        "pipeline": [
            {
                "name": "track",
                "cli": "dipy_track",
                "qc_rules": {"min_streamlines": False},
            }
        ],
    }
    overrides = rule_overrides(config=config)
    npt.assert_equal(len(overrides), 2)
    assert overrides[0].startswith("[qc_rules.dipy_correct_motion]: max_mean_fd_mm = ")
    assert f"(default {default!r})" in overrides[0]
    assert overrides[1].startswith("Stage 'track' qc_rules: min_streamlines = false")
    npt.assert_equal(rule_overrides(config={"pipeline": []}), [])


def test_apply_rules_follows_the_rules_of_this_run():
    qc = qc_result(
        metrics=[
            _metric(name="Streamlines", value=80, measures={"streamlines": 80}),
            _metric(name="Short", value=10, ok=True, measures={"short_fraction": 0.1}),
        ]
    )
    broken = apply_rules(qc=qc, rules={"min_streamlines": 100})
    npt.assert_equal(broken["status"], "FAIL")
    npt.assert_equal([r["rule"] for r in broken["broken"]], ["min_streamlines"])

    # a result read back from a run with stricter rules is judged again
    relaxed = apply_rules(qc=broken, rules={"min_streamlines": 50})
    npt.assert_equal(relaxed["status"], "PASS")
    npt.assert_equal(relaxed["broken"], [])

    # a QC that failed to run checks nothing, so its stage cannot go on
    error = apply_rules(
        qc=qc_result(error="boom", status="ERROR"), rules={"min_streamlines": 1}
    )
    npt.assert_equal(error["status"], "ERROR")
    npt.assert_equal([r["rule"] for r in error["broken"]], ["qc_completed"])
    npt.assert_equal(format_rule(result=error["broken"][0]), "qc_completed: no")
    no_rules = apply_rules(qc=qc_result(error="boom", status="ERROR"), rules={})
    npt.assert_equal(no_rules["broken"], [])


def test_non_finite_measures_break_their_rule():
    rules = {
        "min_ndc": 0.4,
        "max_scale": 1.3,
        "min_scale": 0.7,
        "max_short_fraction": 0.5,
    }
    qc = qc_result(
        metrics=[
            _metric(
                name="NDC",
                value=np.nan,
                measures={
                    "ndc": np.float64(np.nan),
                    "scale": [1.0, np.inf, 0.9],
                    "short_fraction": [],
                },
            )
        ]
    )
    npt.assert_equal(qc["metrics"][0]["measures"]["ndc"], "nan")
    results = {r["rule"]: r for r in apply_rules(qc=qc, rules=rules)["rules"]}

    npt.assert_equal(results["min_ndc"]["ok"], False)
    npt.assert_equal(
        format_rule(result=results["min_ndc"]), "min_ndc: nan is not a finite number"
    )
    # the order of the values does not hide a non-finite one
    for rule in ("max_scale", "min_scale"):
        npt.assert_equal(results[rule]["value"], "inf")
        npt.assert_equal(results[rule]["ok"], False)
    reversed_scale = check_rules(
        rules={"min_scale": 0.7}, measures={"scale": ["nan", 2.0]}
    ) + check_rules(rules={"min_scale": 0.7}, measures={"scale": [2.0, "nan"]})
    npt.assert_equal([r["ok"] for r in reversed_scale], [False, False])
    # an empty sequence holds no measure
    npt.assert_equal(results["max_short_fraction"]["ok"], None)


def test_eddy_rules_are_tuned_apart_from_the_motion_rules():
    eddy = QC_RULES["dipy_correct_eddy"]
    npt.assert_equal(eddy is QC_RULES["dipy_correct_motion"], False)
    # the eddy-current correction estimates a rigid motion, with no scale
    npt.assert_equal({"min_scale", "max_scale"} & set(eddy), set())
    rules = stage_rules(
        cli="dipy_correct_eddy",
        config_rules={"dipy_correct_motion": {"max_mean_fd_mm": 9.0}},
    )
    npt.assert_equal(rules["max_mean_fd_mm"], eddy["max_mean_fd_mm"])
