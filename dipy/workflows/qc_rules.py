"""Hard QC rules of the dipy_auto pipelines.

A hard rule bounds a measure computed by the QC of a stage. When a stage
breaks one of its rules, the stages depending on it are not computed, unless
``dipy_auto`` runs with ``--continue_on_error``.

Rules are named after the measure they check:

- ``min_<measure> = x``: the measure must be at least ``x``. For a measure
  holding several values (the three scales of an affine), the smallest one.
- ``max_<measure> = x``: the measure must be at most ``x``, the largest one
  for several values.
- ``required_<measure> = [names]``: the measure, a list of names, must hold
  every name given.
- ``<measure> = true``: the measure, a yes/no check, must hold.

Setting a rule to ``false`` turns it off. The defaults below are overridden
by a ``[qc_rules.<cli>]`` table of the pipeline configuration, itself
overridden by a ``qc_rules`` table inside a ``[[pipeline]]`` stage.
"""

import copy
import math

from dipy.workflows.toml_io import format_toml_config, toml_value

_DENOISE_RULES = {
    "min_ssim": 0.75,
    "min_snr_ratio": 0.85,
    "max_nonfinite_voxels": 0,
}

_MOTION_RULES = {
    "max_shift_mm": 8.0,
    "max_rotation_deg": 8.0,
    "max_mean_fd_mm": 2.0,
    "max_large_fd_fraction": 0.30,
    "min_scale": 0.9,
    "max_scale": 1.1,
    "bvecs_reoriented": True,
}

# Calibrated apart from _MOTION_RULES: dipy_correct_eddy registers each volume
# to its prediction, not to the b0, and its motion is rigid, with no scale.
_EDDY_RULES = {
    "max_shift_mm": 8.0,
    "max_rotation_deg": 8.0,
    "max_mean_fd_mm": 2.0,
    "max_large_fd_fraction": 0.30,
    "bvecs_reoriented": True,
}

_MASK_RULES = {
    "min_volume_ml": 700,
    "max_volume_ml": 2400,
    "min_largest_component": 0.90,
    "max_fov_fraction": 0.70,
    "max_flat_face": 0.30,
}

_BUNDLE_RULES = {
    "min_bundle_fraction": 0.60,
    "required_bundles": ["CST_L", "CST_R", "CC_ForcepsMajor"],
}

QC_RULES = {
    "dipy_info": {
        "bvals_match_volumes": True,
        "bvecs_match_volumes": True,
        "min_b0_volumes": 1,
        "max_non_unit_bvecs": 0,
        "min_directions": 6,
        "min_ndc": 0.25,
        "max_slice_outlier_fraction": 0.02,
    },
    "dipy_denoise": _DENOISE_RULES,
    "dipy_denoise_patch2self": _DENOISE_RULES,
    "dipy_denoise_mppca": _DENOISE_RULES,
    "dipy_denoise_lpca": _DENOISE_RULES,
    "dipy_denoise_nlmeans": _DENOISE_RULES,
    "dipy_gibbs_ringing": {"min_ssim": 0.90, "max_nonfinite_voxels": 0},
    "dipy_correct_motion": _MOTION_RULES,
    "dipy_correct_eddy": _EDDY_RULES,
    "dipy_correct_biasfield": {
        "max_cv_ratio": 1.10,
        "max_bias_range": 4.0,
        "max_nonfinite_voxels": 0,
    },
    "dipy_reslice": {"max_fov_shift_voxels": 1.0, "max_nonfinite_voxels": 0},
    "dipy_extract_b0": {"min_b0_volumes": 1, "max_b0_cv": 0.40},
    "dipy_brain_mask": _MASK_RULES,
    "dipy_median_otsu": _MASK_RULES,
    "dipy_align_affine": {
        "same_grid": True,
        "max_rotation_deg": 30.0,
        "max_translation_mm": 40.0,
    },
    "dipy_fit_dti": {
        "max_fa_outside": 0.01,
        "min_fa_median": 0.08,
        "max_fa_median": 0.65,
        "max_residual_nrmse": 0.40,
        "max_outlier_volumes": 0.30,
        "max_nonfinite_fraction": 0.001,
        "min_snr_cc_b0": 2.5,
    },
    "dipy_fit_force": {
        "min_fa_median": 0.08,
        "max_fa_median": 0.65,
        "max_matching_nrmse": 0.40,
        "max_multi_fiber_fraction": 0.80,
        "max_nonfinite_fraction": 0.001,
    },
    "dipy_track": {
        "min_streamlines": 20000,
        "max_short_fraction": 0.60,
        "min_median_length_mm": 12.0,
        "min_long_fraction": 0.05,
    },
    "dipy_slr": {
        "min_scale": 0.7,
        "max_scale": 1.3,
        "max_centroid_ratio": 1.0,
        "max_centroid_distance_mm": 25.0,
        "max_rotation_deg": 45.0,
    },
    "dipy_recobundles": _BUNDLE_RULES,
    "dipy_labelsbundles": {"max_missing_bundles": 0},
    "dipy_buan_profiles": {"min_profiles": 1, "max_nan_fraction": 0.20},
}

_PREFIXES = ("min_", "max_", "required_")


def rule_measure(*, rule):
    """Name of the measure a rule checks.

    Parameters
    ----------
    rule : str
        Rule name, such as ``min_streamlines``.

    Returns
    -------
    str
        Measure name, such as ``streamlines``.
    """
    for prefix in _PREFIXES:
        if rule.startswith(prefix):
            return rule.removeprefix(prefix)
    return rule


def rule_errors(*, cli, rules, where):
    """List the problems of a table of rule overrides.

    Parameters
    ----------
    cli : str
        CLI the rules apply to.
    rules : object
        Overrides read from the configuration, expected to be a table.
    where : str
        Location of the table, used in the messages.

    Returns
    -------
    list of str
        One message per unknown CLI or rule, or ill-typed limit.
    """
    if not isinstance(rules, dict):
        return [f"{where}: expected a table of rules, got {rules!r}"]
    if cli not in QC_RULES:
        return [
            (
                f"{where}: no hard QC rule exists for '{cli}'. CLIs with rules: "
                f"{', '.join(sorted(QC_RULES))}"
            )
        ]
    errors = []
    defaults = QC_RULES[cli]
    for rule, limit in rules.items():
        if rule not in defaults:
            errors.append(
                f"{where}: unknown rule '{rule}' for {cli}. Known rules: "
                f"{', '.join(defaults)}"
            )
        elif limit is False:
            continue
        elif rule.startswith("required_"):
            if not (isinstance(limit, list) and all(isinstance(v, str) for v in limit)):
                errors.append(f"{where}: '{rule}' takes a list of names or false")
        elif rule.startswith(("min_", "max_")):
            if isinstance(limit, bool) or not isinstance(limit, (int, float)):
                errors.append(f"{where}: '{rule}' takes a number or false")
        elif limit is not True:
            errors.append(f"{where}: '{rule}' takes true or false")
    return errors


def _rule_tables(config):
    """Walk the rule override tables of a pipeline configuration.

    Parameters
    ----------
    config : dict
        Pipeline configuration, read for its ``qc_rules`` table, when it is
        a table, and the ``qc_rules`` of its ``[[pipeline]]`` stages.

    Yields
    ------
    where : str
        Location of the table, for messages.
    cli : str
        CLI the rules apply to.
    rules : object
        Overrides read from the configuration.
    """
    tables = config.get("qc_rules", {})
    if isinstance(tables, dict):
        for cli, rules in tables.items():
            yield f"[qc_rules.{cli}]", cli, rules
    for stage in config.get("pipeline", []):
        if "qc_rules" in stage:
            yield (
                f"Stage '{stage.get('name')}' qc_rules",
                stage.get("cli", ""),
                stage["qc_rules"],
            )


def config_rule_errors(*, config):
    """List the problems of every rule override of a pipeline configuration.

    Parameters
    ----------
    config : dict
        Pipeline configuration, read for its ``qc_rules`` table and the
        ``qc_rules`` of its ``[[pipeline]]`` stages.

    Returns
    -------
    list of str
        One message per problem.
    """
    tables = config.get("qc_rules", {})
    if not isinstance(tables, dict):
        return [f"[qc_rules]: expected a table, got {tables!r}"]
    return [
        error
        for where, cli, rules in _rule_tables(config)
        for error in rule_errors(cli=cli, rules=rules, where=where)
    ]


def stage_rules(*, cli, config_rules=None, stage_rules=None):
    """Hard QC rules of a stage, defaults merged with the overrides.

    Parameters
    ----------
    cli : str
        Stage CLI.
    config_rules : dict, optional
        The ``qc_rules`` table of the configuration, ``cli -> {rule: limit}``.
    stage_rules : dict, optional
        The ``qc_rules`` table of the stage, ``rule -> limit``.

    Returns
    -------
    dict
        ``rule -> limit`` of the enabled rules.
    """
    rules = {
        **copy.deepcopy(QC_RULES.get(cli, {})),
        **((config_rules or {}).get(cli) or {}),
        **(stage_rules or {}),
    }
    return {rule: limit for rule, limit in rules.items() if limit is not False}


def _extreme(*, value, rule):
    """Value a ``min_`` or ``max_`` rule compares: the worst of a sequence.

    A non-finite value is the worst and comes back as text, such as
    ``"nan"``; ``None`` when nothing was measured.
    """
    seq = value if isinstance(value, (list, tuple)) else [value]
    values = [float(v) for v in seq if v is not None]
    for v in values:
        if not math.isfinite(v):
            return str(v)
    if not values:
        return None
    return min(values) if rule.startswith("min_") else max(values)


def check_rules(*, rules, measures):
    """Check the measures of a stage against its hard rules.

    A rule whose measure was not computed, because the QC could not compute
    it on this data, is reported as not checked and never fails. A NaN or
    infinite measure breaks its ``min_`` or ``max_`` rule.

    Parameters
    ----------
    rules : dict
        ``rule -> limit``, from ``stage_rules``.
    measures : dict
        ``measure -> value`` computed by the stage QC.

    Returns
    -------
    list of dict
        One ``{"rule", "value", "limit", "ok"}`` record per rule, ``ok``
        being None for a rule not checked.
    """
    results = []
    for rule, limit in rules.items():
        value = measures.get(rule_measure(rule=rule))
        bound = rule.startswith(("min_", "max_"))
        if bound and value is not None:
            value = _extreme(value=value, rule=rule)
        if value is None:
            results.append({"rule": rule, "value": None, "limit": limit, "ok": None})
            continue
        if rule.startswith("required_"):
            missing = sorted(set(limit) - set(value))
            shown, ok = ", ".join(missing) or "none missing", not missing
        elif bound:
            shown = value
            ok = not isinstance(value, str) and (
                value >= limit if rule.startswith("min_") else value <= limit
            )
        else:
            shown, ok = bool(value), bool(value)
        results.append({"rule": rule, "value": shown, "limit": limit, "ok": bool(ok)})
    return results


def format_rule_value(*, value):
    """Rule value or limit as text, for logs and reports.

    Parameters
    ----------
    value : object
        Value measured or limit of a rule, from ``check_rules``.

    Returns
    -------
    str
        Floats to 4 significant digits, lists joined, yes/no for booleans.
    """
    if value is None:
        return "not measured"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


def format_rule(*, result):
    """One-line description of a rule check, for logs and reports.

    Parameters
    ----------
    result : dict
        Record from ``check_rules``.

    Returns
    -------
    str
        Such as ``min_streamlines: 3120 < 50000``.
    """
    rule, value, limit = result["rule"], result["value"], result["limit"]
    if result["ok"] is None:
        return f"{rule}: not measured"
    if rule.startswith("required_"):
        return f"{rule}: missing {value}"
    if rule.startswith(("min_", "max_")):
        if isinstance(value, str):
            return f"{rule}: {value} is not a finite number"
        sign = {
            (True, True): "≥",
            (True, False): "<",
            (False, True): "≤",
            (False, False): ">",
        }[(rule.startswith("min_"), result["ok"])]
        return (
            f"{rule}: {format_rule_value(value=value)} {sign} "
            f"{format_rule_value(value=limit)}"
        )
    return f"{rule}: {format_rule_value(value=value)}"


def default_rules(*, clis):
    """Default rules of the CLIs of a pipeline, for its ``qc_rules`` table.

    Parameters
    ----------
    clis : iterable of str
        CLIs of the pipeline; those without rules are left out.

    Returns
    -------
    dict
        ``cli -> {rule: limit}``, in the order of ``clis``.
    """
    return {
        cli: copy.deepcopy(QC_RULES[cli])
        for cli in dict.fromkeys(clis)
        if cli in QC_RULES
    }


_RULES_HEADER = """\
# Hard QC rules. When a stage breaks one, the stages that depend on it are
# not computed; run with --continue_on_error to compute them anyway.
# min_<x> / max_<x> bound a measure, <x> = true requires a check to pass,
# required_<x> lists names that must be found; false turns a rule off.
# The defaults below are commented out: uncomment a table header and the
# lines to change, the other rules follow the defaults of the DIPY that runs.
# A stage can override them with its own table: qc_rules = { min_ssim = 0.7 }
"""


def format_rules_toml(*, clis, skip=()):
    """Commented-out ``[qc_rules.<cli>]`` tables of the default rules of CLIs.

    Commented out, the defaults document the rules without freezing them: a
    configuration only sets the rules it uncomments, and follows the
    defaults of the DIPY version that runs it for the others.

    Parameters
    ----------
    clis : iterable of str
        CLIs of the pipeline; those without rules are left out.
    skip : collection of str, optional
        CLIs left out, such as those whose rules the configuration sets.

    Returns
    -------
    str
        A comment explaining the rules, then the tables, empty when no CLI
        has rules.
    """
    rules = default_rules(clis=[cli for cli in clis if cli not in skip])
    if not rules:
        return ""
    text = format_toml_config({"qc_rules": rules}).rstrip("\n")
    return _RULES_HEADER + "\n".join(
        f"# {line}" if line else line for line in text.split("\n")
    )


def rule_overrides(*, config):
    """List the rules a pipeline configuration sets to another limit than
    the default.

    A configuration written by an older DIPY may hold limits that were
    changed since; listing them tells a deliberate override from a stale
    copy.

    Parameters
    ----------
    config : dict
        Pipeline configuration, read for its ``qc_rules`` table and the
        ``qc_rules`` of its ``[[pipeline]]`` stages.

    Returns
    -------
    list of str
        One message per rule whose limit differs from the default.
    """
    messages = []
    for where, cli, rules in _rule_tables(config):
        defaults = QC_RULES.get(cli, {})
        for rule, limit in (rules or {}).items():
            if rule in defaults and limit != defaults[rule]:
                messages.append(
                    f"{where}: {rule} = {toml_value(value=limit)} "
                    f"(default {toml_value(value=defaults[rule])})"
                )
    return messages
