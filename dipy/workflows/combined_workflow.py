"""Semantic Pipeline Execution System for DIPY Workflows.

This module implements a flexible pipeline system based on semantic naming
and automatic DAG-based wiring. The pipeline:
- Uses semantic stage names
- Automatically infers data flow from output→input name matching
- Executes stages in topological order based on dependencies
- Supports interactive mode for dynamic pipeline construction
- Supports flexible TOML configuration via [[pipeline]] sections
"""

from collections import Counter, defaultdict, deque
import copy
from datetime import date, datetime, time as clock_time
import difflib
from functools import partial
import hashlib
import hmac
import http.server
import importlib
import inspect
import json
import os

# PyTorch wheels on macOS bundle their own libomp.dylib, which conflicts with
# the conda/Homebrew libomp.dylib loaded by scipy/numpy.  Both are LLVM libomp
# (the same implementation), so duplicate-loading is safe: the second
# initialisation becomes a no-op and there is no thread-pool corruption risk.
# This must be set before any import that transitively loads libomp (e.g.
# importlib.import_module("dipy.workflows.segment") pulls in all of torch).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from pathlib import Path
import re
import secrets
import shutil
import sys
import time
import traceback
import urllib.parse
import uuid
import webbrowser

import numpy as np

from dipy.align.imaffine import AffineMap
from dipy.align.reslice import isotropic_voxel_size
from dipy.data import fetch_30_bundle_atlas_hcp842
from dipy.desktop.constants import MAX_FILES
from dipy.desktop.environment import missing_viz_requirements, open_in_skyline
from dipy.desktop.ipc import exclusive_address_use
from dipy.desktop.registration import ensure_app_registered
from dipy.io.bids import (
    BIDS_ENTITY_ORDER,
    build_entity_name,
    derivative_path,
    find_dwi_runs,
    list_sessions,
    list_subjects,
    looks_like_dataset,
    phase_encoding_info,
    split_extension,
    validate_dataset,
    write_dataset_description,
)
from dipy.io.image import load_nifti, load_nifti_data, save_nifti
from dipy.io.utils import is_header_compatible, split_filename_extension
from dipy.utils.logging import file_handler, logger
from dipy.utils.optpkg import optional_package
from dipy.workflows import interactive, report, templates
from dipy.workflows.cli import cli_flows
from dipy.workflows.multi_io import _resolve_path_or_pattern, connect_output_paths
from dipy.workflows.qc import apply_rules, qc_result, run_stage_qc
from dipy.workflows.qc_rules import (
    config_rule_errors,
    format_rule,
    format_rules_toml,
    rule_overrides,
    stage_rules,
)
from dipy.workflows.stage_isolation import execute_stage_isolated
from dipy.workflows.utils import resolve_phase_encoding_axis, sidecar_metadata
from dipy.workflows.workflow import Workflow

try:  # standard module since Python 3.11
    import tomllib as toml
except ImportError:
    toml, have_toml, _ = optional_package("tomli")


class PipelineError(RuntimeError):
    """Raised when a pipeline cannot be built or fails during execution.

    Callers running a single pipeline translate this into ``sys.exit(1)``;
    callers running a batch of pipelines catch it to isolate the failure to
    one dataset entry.

    Parameters
    ----------
    message : str
        Human readable description of the failure.
    stage : str, optional
        Name of the pipeline stage that failed, when the failure happened
        during the execution of a stage.

    Attributes
    ----------
    stage : str or None
        Name of the failing stage.
    """

    def __init__(self, message, *, stage=None):
        super().__init__(message)
        self.stage = stage


def _pipeline_fingerprint(*, pipeline_stages, io_config):
    """Compute a short hash identifying a pipeline and its input configuration.

    Parameters
    ----------
    pipeline_stages : list
        List of stage configuration dicts from ``[[pipeline]]`` sections.
    io_config : dict
        I/O configuration dict (``[io]`` section), including input file paths
        and output directory.

    Returns
    -------
    str
        16-character hex digest of the combined pipeline and I/O configuration.
    """
    content = json.dumps({"pipeline": pipeline_stages, "io": io_config}, sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _load_timing_cache(*, out_dir, fingerprint):
    """Load per-stage timing from disk.

    Parameters
    ----------
    out_dir : str
        Pipeline output directory.
    fingerprint : str
        Pipeline fingerprint to validate cache freshness.

    Returns
    -------
    dict
        Mapping of stage name to duration in seconds. Returns ``{}`` if the
        cache is missing or belongs to a different pipeline.
    """
    path = os.path.join(out_dir, "pipeline_timing.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("_fingerprint") != fingerprint:
            logger.debug("Timing cache fingerprint mismatch — discarding.")
            return {}
        return {k: v for k, v in data.items() if not k.startswith("_")}
    except Exception:
        return {}


def _save_timing_cache(*, out_dir, fingerprint, timing_data):
    """Persist per-stage timing with a pipeline fingerprint.

    Parameters
    ----------
    out_dir : str
        Pipeline output directory.
    fingerprint : str
        Pipeline fingerprint to embed in the cache file.
    timing_data : dict
        Mapping of stage name to duration in seconds.
    """
    path = os.path.join(out_dir, "pipeline_timing.json")
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"_fingerprint": fingerprint, **timing_data}, f, indent=2)
    except Exception as e:
        logger.debug(f"Could not save timing cache: {e}")


def _toml_key(*, key):
    """Write a TOML key, quoting it when it is not a bare key.

    Parameters
    ----------
    key : str
        Key to write.

    Returns
    -------
    str
        The key in TOML syntax.
    """
    key = str(key)
    if re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return key
    return _toml_value(value=key)


def _toml_value(*, value):
    """Write a value in TOML syntax.

    Strings become basic strings, lists and tuples arrays and dictionaries
    inline tables. ``None`` has no TOML counterpart: it is dropped from
    arrays and tables, and :func:`format_toml_config` skips keys holding it.

    Parameters
    ----------
    value : bool, int, float, str, os.PathLike, date, time, list, tuple or dict
        Value to write. Dates and times, which ``tomllib`` reads from TOML
        date-time literals, are written back as such literals.

    Returns
    -------
    str
        The value in TOML syntax.

    Raises
    ------
    TypeError
        If the value has no TOML representation.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if np.isnan(value):
            return "nan"
        if np.isinf(value):
            return "inf" if value > 0 else "-inf"
        return repr(value)
    if isinstance(value, (str, os.PathLike)):
        # JSON escapes are a subset of TOML basic string escapes, apart from
        # DEL, which TOML forbids unescaped.
        return json.dumps(os.fspath(value), ensure_ascii=False).replace(
            "\x7f", "\\u007F"
        )
    if isinstance(value, clock_time) and value.utcoffset() is not None:
        raise TypeError(f"TOML has no time of day with an offset: {value!r}")
    if isinstance(value, (date, clock_time)):
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        items = [_toml_value(value=item) for item in value if item is not None]
        return f"[{', '.join(items)}]"
    if isinstance(value, dict):
        items = [
            f"{_toml_key(key=key)} = {_toml_value(value=item)}"
            for key, item in value.items()
            if item is not None
        ]
        return f"{{ {', '.join(items)} }}" if items else "{}"
    raise TypeError(f"Cannot write a {type(value).__name__} value to TOML: {value!r}")


def _toml_entries(*, table, first=()):
    """Write the ``key = value`` lines of a table.

    Parameters
    ----------
    table : dict
        Table to write. Keys holding ``None`` are skipped.
    first : sequence of str
        Keys written before the others, when present.

    Returns
    -------
    list of str
        One line per key.
    """
    keys = [key for key in first if key in table]
    keys += [key for key in table if key not in keys]
    return [
        f"{_toml_key(key=key)} = {_toml_value(value=table[key])}"
        for key in keys
        if table[key] is not None
    ]


def format_toml_config(config):
    """Format configuration as readable TOML string.

    Top-level dictionaries become ``[table]`` sections, ``[General]`` and
    ``[io]`` first, and lists of dictionaries become arrays of tables, such
    as the ``[[pipeline]]`` sections whose ``name`` and ``cli`` are written
    first. A dictionary inside a top-level table becomes a ``[table.key]``
    sub-table, such as ``[qc_rules.dipy_track]``; deeper ones, and those
    inside arrays of tables, are written as inline tables, so that the
    output always parses back to ``config``, ``None`` values aside.

    Parameters
    ----------
    config : dict
        Configuration dictionary.

    Returns
    -------
    str
        Formatted TOML string.
    """

    def is_table_array(value):
        return (
            isinstance(value, list)
            and bool(value)
            and all(isinstance(item, dict) for item in value)
        )

    plain = {
        key: value
        for key, value in config.items()
        if not isinstance(value, dict) and not is_table_array(value)
    }
    tables = [key for key in ("General", "io") if isinstance(config.get(key), dict)]
    tables += [
        key
        for key, value in config.items()
        if isinstance(value, dict) and key not in tables
    ]
    arrays = [key for key, value in config.items() if is_table_array(value)]

    lines = _toml_entries(table=plain)
    if lines:
        lines.append("")

    for key in tables:
        entries = {k: v for k, v in config[key].items() if not isinstance(v, dict)}
        if entries or not config[key]:
            lines.append(f"[{_toml_key(key=key)}]")
            lines.extend(_toml_entries(table=entries))
            lines.append("")
        for sub, table in config[key].items():
            if isinstance(table, dict):
                lines.append(f"[{_toml_key(key=key)}.{_toml_key(key=sub)}]")
                lines.extend(_toml_entries(table=table))
                lines.append("")

    for key in arrays:
        for item in config[key]:
            lines.append(f"[[{_toml_key(key=key)}]]")
            lines.extend(_toml_entries(table=item, first=("name", "cli")))
            lines.append("")

    return "\n".join(lines)


def _format_config_with_rules(*, config):
    """Format a configuration followed by the default rules of its stages.

    Parameters
    ----------
    config : dict
        Pipeline configuration.

    Returns
    -------
    str
        :func:`format_toml_config` text, then the commented-out default
        rules of the CLIs of its stages whose ``[qc_rules.<cli>]`` table it
        does not hold, see :func:`~dipy.workflows.qc_rules.format_rules_toml`.
    """
    text = format_toml_config(config)
    tables = config.get("qc_rules", {})
    rules = format_rules_toml(
        clis=[
            stage.get("cli", "")
            for stage in config.get("pipeline", [])
            if stage.get("cli", "") not in tables
        ]
    )
    return f"{text}\n{rules}\n" if rules else text


# =============================================================================
# Semantic Pipeline Directed Acyclic Graph (DAG)  Functions
# =============================================================================


def extract_variable_references(value):
    """Extract variable references from a value.

    Finds all ${...} patterns in strings.

    Parameters
    ----------
    value : any
        Value to search (typically string).

    Returns
    -------
    set
        Set of variable references (e.g., {'io.dwi', 'denoise.out_denoised'}).
    """
    if not isinstance(value, str):
        return set()
    return set(re.findall(r"\$\{([^}]+)\}", value))


def _stage_references(*, stage):
    """Collect the variable references of a stage, nested values included.

    Parameters
    ----------
    stage : dict
        Stage configuration from a ``[[pipeline]]`` section.

    Returns
    -------
    set of str
        References found in every value but ``name`` and ``cli``, walking
        lists and dictionaries.
    """
    refs = set()
    pending = [value for key, value in stage.items() if key not in ("name", "cli")]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
        else:
            refs.update(extract_variable_references(value))
    return refs


def introspect_workflow_outputs(cli_name: str):
    """Introspect a workflow to discover its output parameters.

    Parameters
    ----------
    cli_name : str
        CLI command name (e.g., 'dipy_denoise_nlmeans').

    Returns
    -------
    set
        Set of output parameter names (e.g., {'out_denoised'}).
    """
    if cli_name not in cli_flows:
        raise ValueError(f"Unknown CLI: {cli_name}")

    module_name, class_name = cli_flows[cli_name]
    module = importlib.import_module(module_name)
    workflow_class = getattr(module, class_name)

    sig = inspect.signature(workflow_class.run)

    outputs = set()
    for param_name in sig.parameters:
        if param_name.startswith("out_") and param_name != "out_dir":
            outputs.add(param_name)

    return outputs


def _stage_parameter_errors(*, stage):
    """List the parameters of a stage that its workflow cannot accept.

    A stage may set any argument of the workflow ``run`` or ``__init__``
    methods, at its top level or under its ``inputs`` and ``params`` tables,
    and must set every ``run`` argument that has no default.

    Parameters
    ----------
    stage : dict
        Stage configuration from a ``[[pipeline]]`` section, with a ``cli``
        known to ``cli_flows``.

    Returns
    -------
    list of str
        One message per unknown or missing parameter.
    """
    module_name, class_name = cli_flows[stage["cli"]]
    workflow_class = getattr(importlib.import_module(module_name), class_name)
    run_params = inspect.signature(workflow_class.run).parameters
    init_params = inspect.signature(workflow_class.__init__).parameters
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)

    given = _stage_run_params(resolved_config=stage)

    unknown = sorted(
        key for key in given if key not in run_params and key not in init_params
    )
    missing = [
        name
        for name, param in run_params.items()
        if name != "self"
        and param.default is inspect.Parameter.empty
        and param.kind not in variadic
        and name not in given
    ]

    errors = []
    if unknown:
        errors.append(
            f"Stage '{stage['name']}': Unknown parameters for {stage['cli']}: {unknown}"
        )
    if missing:
        errors.append(
            f"Stage '{stage['name']}': Missing required parameters for "
            f"{stage['cli']}: {missing}"
        )
    return errors


def validate_pipeline_config(pipeline_stages):
    """Validate pipeline configuration for correct input/output references.

    Checks that every stage names a known CLI, sets only parameters its
    workflow accepts along with all the required ones, and references
    existing outputs of other stages.

    Parameters
    ----------
    pipeline_stages : list
        List of stage configurations from [[pipeline]] sections.

    Returns
    -------
    tuple
        (is_valid, list of error messages)
    """
    errors = []
    stage_outputs = {}

    for stage in pipeline_stages:
        stage_name = stage["name"]
        cli_name = stage.get("cli")

        if not cli_name:
            errors.append(f"Stage '{stage_name}' missing 'cli' parameter")
            continue

        try:
            outputs = introspect_workflow_outputs(cli_name)
            stage_outputs[stage_name] = outputs
            errors.extend(_stage_parameter_errors(stage=stage))
        except ValueError as e:
            errors.append(f"Stage '{stage_name}': {e!s}")
        except Exception as e:
            errors.append(
                f"Stage '{stage_name}': Failed to introspect CLI '{cli_name}': {e!s}"
            )

    for stage in pipeline_stages:
        stage_name = stage["name"]

        for ref in sorted(_stage_references(stage=stage)):
            if "." not in ref:
                errors.append(
                    f"Stage '{stage_name}': Invalid reference "
                    f"'${{{ref}}}' (missing dot notation)"
                )
                continue

            ref_stage, ref_output = ref.split(".", 1)

            if ref_stage == "io":
                continue

            if ref_stage not in stage_outputs:
                errors.append(
                    f"Stage '{stage_name}': References unknown stage "
                    f"'{ref_stage}' in '${{{ref}}}'"
                )
                continue

            available_outputs = stage_outputs[ref_stage]
            if ref_output == "out_dir":
                pass  # out_dir is always a valid reference on any stage
            elif ref_output not in available_outputs:
                errors.append(
                    f"Stage '{stage_name}': Unknown output '{ref_output}' "
                    f"from stage '{ref_stage}'. Available: "
                    f"{sorted(available_outputs)}"
                )

        if "unless" in stage:
            unless_refs = _stage_references(stage={"unless": stage["unless"]})
            if not stage.get("optional", False):
                errors.append(
                    f"Stage '{stage_name}': 'unless' needs 'optional = true', as "
                    "it skips the stage"
                )
            if not unless_refs or any(not ref.startswith("io.") for ref in unless_refs):
                errors.append(
                    f"Stage '{stage_name}': 'unless' takes references to [io] "
                    'entries, such as "${io.dwi_opp_phase}"'
                )

        fallback = stage.get("fallback")
        if fallback is None:
            continue
        if not isinstance(fallback, dict):
            errors.append(f"Stage '{stage_name}': 'fallback' must be a table")
            continue
        if not stage.get("optional", False):
            errors.append(
                f"Stage '{stage_name}': 'fallback' needs 'optional = true', as it "
                "only applies when the stage is skipped"
            )
        unknown = sorted(set(fallback) - set(stage_outputs.get(stage_name, ())))
        if unknown and stage_name in stage_outputs:
            errors.append(
                f"Stage '{stage_name}': 'fallback' names unknown outputs "
                f"{unknown}. Available: {sorted(stage_outputs[stage_name])}"
            )

    return len(errors) == 0, errors


def _stage_inputs(*, stage):
    """The entries of a stage that it reads when it runs.

    Parameters
    ----------
    stage : dict
        Stage configuration from a ``[[pipeline]]`` section.

    Returns
    -------
    dict
        ``stage`` without ``unless`` and ``fallback``: a ``fallback`` is read
        only when the stage is skipped, so what it refers to does not decide
        whether the stage can run.
    """
    return {k: v for k, v in stage.items() if k not in ("unless", "fallback")}


def _unset_io_inputs(*, stage, io_config):
    """List the ``[io]`` entries a stage references but that hold no value.

    Parameters
    ----------
    stage : dict
        Stage configuration from a ``[[pipeline]]`` section.
    io_config : dict
        Values of the ``[io]`` section.

    Returns
    -------
    list of str
        Sorted ``[io]`` keys, excluding the ``out_*`` ones. The ``unless``
        and ``fallback`` entries are not inputs of the stage.
    """
    refs = _stage_references(stage=_stage_inputs(stage=stage))
    keys = {ref.split(".", 1)[1] for ref in refs if ref.startswith("io.")}
    return sorted(
        key
        for key in keys
        if not key.startswith("out_") and not str(io_config.get(key, "") or "").strip()
    )


def _unless_keys(*, stage):
    """The ``[io]`` keys named by the ``unless`` entry of a stage.

    Parameters
    ----------
    stage : dict
        Stage configuration from a ``[[pipeline]]`` section.

    Returns
    -------
    list of str
        Sorted ``[io]`` keys, empty when the stage has no ``unless``.
    """
    refs = _stage_references(stage={"unless": stage.get("unless")})
    return sorted(ref.split(".", 1)[1] for ref in refs if ref.startswith("io."))


def _reads_without_fallback(*, stage, skipped_stage):
    """Tell whether a stage reads an output a skipped stage has no fallback for.

    Parameters
    ----------
    stage : dict
        Stage configuration from a ``[[pipeline]]`` section.
    skipped_stage : dict
        Configuration of a skipped optional stage ``stage`` depends on.

    Returns
    -------
    bool
        True when a reference of ``stage`` to ``skipped_stage`` names an
        output absent from its ``fallback`` table.
    """
    prefix = f"{skipped_stage['name']}."
    fallback = skipped_stage.get("fallback") or {}
    return any(
        ref[len(prefix) :] not in fallback
        for ref in _stage_references(stage=_stage_inputs(stage=stage))
        if ref.startswith(prefix)
    )


def optional_stages_to_skip(*, pipeline_stages, execution_order, io_config):
    """Find the optional stages that cannot run with the inputs at hand.

    A stage marked ``optional = true`` is skipped when an ``[io]`` entry it
    references is empty, for instance a T1 registration run without a T1
    image. An optional stage reading the outputs of a skipped stage is
    skipped too, unless the skipped stage gives a ``fallback`` for every
    output read: those outputs then stand for the fallback values, so the
    stages after it run as if it had been left out of the pipeline.

    An optional stage with an ``unless`` entry is also skipped when every
    ``[io]`` entry named there has a value. This is how one of two
    alternative stages is left out when the inputs of the other are given.

    Parameters
    ----------
    pipeline_stages : list
        List of stage configurations from [[pipeline]] sections.
    execution_order : list of str
        Stage names in execution order, from :func:`topological_sort`.
    io_config : dict
        Values of the ``[io]`` section.

    Returns
    -------
    dict
        Mapping of skipped stage name to the reason it is skipped.

    Raises
    ------
    PipelineError
        If a stage that is not optional reads an output of a skipped stage
        that has no fallback.
    """
    stage_map = {stage["name"]: stage for stage in pipeline_stages}
    dependencies = build_dependency_graph(pipeline_stages)
    skipped = {}

    for name in execution_order:
        stage = stage_map[name]
        unset = _unset_io_inputs(stage=stage, io_config=io_config)
        upstream = sorted(
            dep
            for dep in dependencies.get(name, set()) & skipped.keys()
            if _reads_without_fallback(stage=stage, skipped_stage=stage_map[dep])
        )

        unless = _unless_keys(stage=stage)
        replaced = unless and all(
            str(io_config.get(key, "") or "").strip() for key in unless
        )

        if stage.get("optional", False) and unset:
            skipped[name] = f"no value for {', '.join(f'io.{k}' for k in unset)}"
        elif stage.get("optional", False) and replaced:
            skipped[name] = f"not needed with {', '.join(f'io.{k}' for k in unless)}"
        elif upstream and stage.get("optional", False):
            skipped[name] = f"needs the skipped stage(s) {', '.join(upstream)}"
        elif upstream:
            raise PipelineError(
                f"Stage '{name}' needs the outputs of the skipped optional "
                f"stage(s) {', '.join(upstream)}; mark it optional or provide "
                "the missing inputs",
                stage=name,
            )

    return skipped


def build_dependency_graph(pipeline_stages):
    """Build dependency graph from pipeline stages.

    Parameters
    ----------
    pipeline_stages : list
        List of stage configurations from [[pipeline]] sections.

    Returns
    -------
    dict
        Mapping of stage_name -> set of stages it depends on.
    """
    stage_names = {stage["name"] for stage in pipeline_stages}
    dependencies = defaultdict(set)

    for stage in pipeline_stages:
        name = stage["name"]

        for ref in _stage_references(stage=stage):
            parts = ref.split(".")
            if len(parts) >= 2:
                dep_stage = parts[0]
                if dep_stage in stage_names:
                    dependencies[name].add(dep_stage)

    return dependencies


def topological_sort(stages, dependencies):
    """Compute topological order of stages using Kahn's algorithm.

    Parameters
    ----------
    stages : list
        List of stage configurations.
    dependencies : dict
        Stage dependencies from build_dependency_graph().

    Returns
    -------
    list
        List of stage names in execution order.

    Raises
    ------
    ValueError
        If the graph contains cycles.
    """
    stage_names = [stage["name"] for stage in stages]

    in_degree = dict.fromkeys(stage_names, 0)
    for name, deps in dependencies.items():
        in_degree[name] = len(deps)

    queue = deque([name for name in stage_names if in_degree[name] == 0])
    result = []

    while queue:
        stage = queue.popleft()
        result.append(stage)

        for name, deps in dependencies.items():
            if stage in deps:
                in_degree[name] -= 1
                if in_degree[name] == 0:
                    queue.append(name)

    if len(result) != len(stage_names):
        raise ValueError(
            f"Pipeline contains cycles! Processed "
            f"{len(result)}/{len(stage_names)} stages."
        )

    return result


def visualize_pipeline_dag(
    stages,
    dependencies,
    execution_order,
):
    """Generate ASCII visualization of pipeline DAG.

    Parameters
    ----------
    stages : list
        Pipeline stages.
    dependencies : dict
        Stage dependencies.
    execution_order : list
        Execution order from topological_sort().

    Returns
    -------
    str
        Formatted pipeline visualization.
    """
    lines = ["Your Diffusion Pipeline:", "=" * 60]

    for stage_name in execution_order:
        # Get CLI for this stage
        stage = next(s for s in stages if s["name"] == stage_name)
        cli_name = stage.get("cli", "unknown")

        deps = dependencies.get(stage_name, set())
        if deps:
            dep_str = ", ".join(sorted(deps))
            lines.append(f"  {stage_name} ({cli_name}) ← [{dep_str}]")
        else:
            lines.append(f"  {stage_name} ({cli_name}) ← [no dependencies]")

    lines.append("=" * 60)
    return "\n".join(lines)


def resolve_stage_parameters(
    stage_config, resolved_outputs, io_config, *, known_stages=()
):
    """Resolve variable references in stage parameters.

    Parameters
    ----------
    stage_config : dict
        Stage configuration with potential ${} references.
    resolved_outputs : dict
        Mapping of stage_name -> {output_param -> file_path}.
    io_config : dict
        IO configuration from [io] section.
    known_stages : collection of str, optional
        Names of every stage of the pipeline. A reference to one of them
        that has no entry in ``resolved_outputs`` is an error instead of
        being left unresolved.

    Returns
    -------
    dict
        Stage configuration with all variables resolved.

    Raises
    ------
    ValueError
        If a reference names an output its stage did not produce.
    PipelineError
        If a reference names a stage of ``known_stages`` without outputs.
    """

    def resolve_value(value):
        """Recursively resolve variables."""
        if isinstance(value, str):
            whole = re.fullmatch(r"\$\{io\.([^}]+)\}", value)
            if whole:  # a lone [io] reference keeps the type of the value
                return io_config.get(whole.group(1), "")
            matches = re.findall(r"\$\{([^}]+)\}", value)
            for match in matches:
                parts = match.split(".")

                if parts[0] == "io":
                    io_key = ".".join(parts[1:])
                    replacement = io_config.get(io_key, "")
                    value = value.replace(f"${{{match}}}", str(replacement))

                elif parts[0] in known_stages and parts[0] not in resolved_outputs:
                    raise PipelineError(
                        f"Cannot resolve '${{{match}}}': stage '{parts[0]}' has "
                        "no outputs. It was not run and none of its outputs were "
                        "found on disk."
                    )

                elif parts[0] in resolved_outputs:
                    stage_name = parts[0]
                    output_param = ".".join(parts[1:])

                    if output_param in resolved_outputs[stage_name]:
                        replacement = resolved_outputs[stage_name][output_param]
                        logger.debug(f"Resolving ${{{match}}} -> {replacement}")
                        value = value.replace(f"${{{match}}}", str(replacement))
                    else:
                        available = list(resolved_outputs[stage_name].keys())
                        raise ValueError(
                            f"Unknown output '{output_param}' from "
                            f"stage '{stage_name}'. Available: {available}"
                        )

        elif isinstance(value, dict):
            return {k: resolve_value(v) for k, v in value.items()}
        elif isinstance(value, list):
            return [resolve_value(v) for v in value]

        return value

    return resolve_value(stage_config)


# =============================================================================
# Output Conflict Detection and Resolution
# =============================================================================


def get_workflow_output_params(*, cli_command):
    """Dynamically discover output parameters for a workflow CLI.

    Uses inspect to examine the workflow's run() method signature
    and identify output parameters whose names start with ``out_``.

    Parameters
    ----------
    cli_command : str
        CLI command name (e.g., 'dipy_fit_csa').

    Returns
    -------
    list[str]
        List of output parameter names.

    Examples
    --------
    >>> get_workflow_output_params(cli_command="dipy_fit_csa")
    ['out_pam', 'out_shm', 'out_peaks_dir', 'out_peaks_values', 'out_peaks_indices', 'out_sphere', 'out_gfa', 'out_b', 'out_qa']
    """
    try:
        # Get workflow class from cli_flows
        if cli_command not in cli_flows:
            logger.debug(f"Unknown CLI command: {cli_command}")
            return []

        workflow_info = cli_flows[cli_command]

        # cli_flows contains tuples of (module_name, class_name)
        # Import the workflow class dynamically
        if isinstance(workflow_info, tuple):
            module_name, class_name = workflow_info
            module = importlib.import_module(module_name)
            workflow_class = getattr(module, class_name)
        else:
            # Fallback if it's already a class
            workflow_class = workflow_info

        # Inspect the run() method signature
        run_method = getattr(workflow_class, "run", None)
        if not run_method:
            logger.debug(f"No run() method found for {cli_command}")
            return []

        sig = inspect.signature(run_method)

        # Identify output parameters
        # Convention: parameters starting with 'out_' are outputs
        # Exclude 'out_dir' as it's a directory parameter, not an output file
        output_params = [
            param_name
            for param_name in sig.parameters
            if param_name.startswith("out_") and param_name != "out_dir"
        ]

        return output_params

    except Exception as e:
        logger.debug(f"Error inspecting {cli_command}: {e}")
        return []


def detect_output_conflicts(*, pipeline_stages):
    """Detect if multiple stages would produce conflicting output filenames.

    Only considers it a conflict if stages write to the same directory.
    Stages with different out_dir values do not conflict.

    Parameters
    ----------
    pipeline_stages : list
        List of stage configurations from [[pipeline]] sections.

    Returns
    -------
    dict
        Mapping of output_param -> list of stage_names that would conflict.
        Only includes parameters with actual conflicts (len > 1).

    Examples
    --------
    >>> stages = [
    ...     {"name": "csa_fit", "cli": "dipy_fit_csa"},
    ...     {"name": "csd_fit", "cli": "dipy_fit_csd"}
    ... ]
    >>> conflicts = detect_output_conflicts(pipeline_stages=stages)
    >>> conflicts
    {'out_pam': ['csa_fit', 'csd_fit'], 'out_shm': ['csa_fit', 'csd_fit'], 'out_peaks_dir': ['csa_fit', 'csd_fit'], 'out_peaks_values': ['csa_fit', 'csd_fit'], 'out_peaks_indices': ['csa_fit', 'csd_fit'], 'out_sphere': ['csa_fit', 'csd_fit'], 'out_gfa': ['csa_fit', 'csd_fit'], 'out_b': ['csa_fit', 'csd_fit'], 'out_qa': ['csa_fit', 'csd_fit']}
    """
    # Track which stages produce which output parameters
    # Map: (output_param, out_dir) -> list of (stage_name, cli)
    output_producers = defaultdict(list)

    for stage in pipeline_stages:
        stage_name = stage.get("name")
        cli = stage.get("cli")

        if not cli:
            continue

        params = _stage_run_params(resolved_config=stage)
        # Get the output directory for this stage (None means use default)
        stage_out_dir = params.get("out_dir", None)

        # Dynamically get output parameters for this CLI
        output_params = get_workflow_output_params(cli_command=cli)

        for output_param in output_params:
            # Skip if stage already has explicit output parameter
            # (user manually specified to avoid conflict)
            if output_param in params:
                continue

            # Key by both output_param AND out_dir
            # Only stages writing to the same directory can conflict
            key = (output_param, stage_out_dir)
            output_producers[key].append((stage_name, cli))

    # Find actual conflicts (multiple stages producing same output to same dir)
    conflicts = {}
    for (output_param, _), producers in output_producers.items():
        if len(producers) > 1:
            # Extract just the stage names
            stage_names = [stage_name for stage_name, _ in producers]
            conflicts[output_param] = stage_names

    return conflicts


def resolve_output_conflicts(*, config, conflicts):
    """Resolve output filename conflicts by adding stage-specific names.

    Modifies the config in-place to add explicit output parameters with
    stage-specific filenames following the pattern:
    {base_name}_{stage_name}.{original_extension}

    Parameters
    ----------
    config : dict
        Pipeline configuration dictionary.
    conflicts : dict
        Conflict mapping from detect_output_conflicts().

    Returns
    -------
    list[str]
        List of warning messages about renamed outputs.

    Examples
    --------
    >>> config = {"pipeline": [
    ...     {"name": "csa_fit", "cli": "dipy_fit_csa"},
    ...     {"name": "csd_fit", "cli": "dipy_fit_csd"}
    ... ]}
    >>> conflicts = {"out_pam": ["csa_fit", "csd_fit"]}
    >>> warnings = resolve_output_conflicts(config=config, conflicts=conflicts)
    >>> config["pipeline"][0]["out_pam"]
    'pam_csa_fit.pam5'
    >>> config["pipeline"][1]["out_pam"]
    'pam_csd_fit.pam5'
    """
    warnings = []
    pipeline_stages = config.get("pipeline", [])

    # Build stage lookup for quick access
    stage_map = {stage["name"]: stage for stage in pipeline_stages}

    # For each conflicting output parameter
    for output_param, conflicting_stages in conflicts.items():
        # Determine base filename from parameter name
        # out_pam -> pam, out_fa -> fa, etc.
        base_name = output_param.replace("out_", "")

        # Add explicit output parameter to each conflicting stage
        for stage_name in conflicting_stages:
            if stage_name not in stage_map:
                continue

            stage = stage_map[stage_name]
            cli_name = stage.get("cli")

            # Get original extension from workflow default
            original_extension = "nii.gz"  # default fallback
            try:
                if cli_name and cli_name in cli_flows:
                    module_name, class_name = cli_flows[cli_name]
                    module = importlib.import_module(module_name)
                    workflow_class = getattr(module, class_name)
                    sig = inspect.signature(workflow_class.run)
                    param = sig.parameters.get(output_param)

                    if param and param.default != inspect.Parameter.empty:
                        default_filename = param.default
                        # Extract extension from default filename
                        # e.g., "peaks.pam5" -> "pam5"
                        if "." in default_filename:
                            original_extension = default_filename.split(".", 1)[1]
            except Exception as e:
                logger.debug(
                    f"Could not get extension for {output_param} in {cli_name}: {e}"
                )

            # Create stage-specific filename preserving original extension
            # Pattern: {base_name}_{stage_name}.{original_extension}
            # Example: pam_csa_fit.pam5, fa_dti_fit.nii.gz
            new_filename = f"{base_name}_{stage_name}.{original_extension}"

            # Add explicit output parameter to stage config
            stage[output_param] = new_filename

            # Log warning about renaming
            cli = stage.get("cli", "unknown")
            warning_msg = (
                f"Stage '{stage_name}' ({cli}): "
                f"Renamed output '{output_param}' to '{new_filename}' "
                f"to avoid conflict with other stages"
            )
            warnings.append(warning_msg)

    return warnings


# Stages built on PyTorch run through stage_isolation, away from the libomp
# that DIPY's OpenMP extensions load in this process.
_ISOLATED_STAGE_CLIS = frozenset(["dipy_brain_mask"])

_STAGE_KEYS = (
    "name",
    "cli",
    "inputs",
    "params",
    "optional",
    "fallback",
    "unless",
    "qc_rules",
)


def _stage_run_params(*, resolved_config):
    """Merge the ``inputs``, ``params`` and top-level keys of a stage config.

    Parameters
    ----------
    resolved_config : dict
        Stage configuration with variables resolved.

    Returns
    -------
    dict
        Workflow parameters, ``param -> value``.
    """
    return {
        **resolved_config.get("inputs", {}),
        **resolved_config.get("params", {}),
        **{
            key: value
            for key, value in resolved_config.items()
            if key not in _STAGE_KEYS
        },
    }


def _open_command(*, path):
    """Shell command that opens a file with the platform's default viewer.

    Parameters
    ----------
    path : str
        File to open.

    Returns
    -------
    str
        Command to paste in a terminal.
    """
    opener = {"darwin": "open", "win32": "start"}.get(sys.platform, "xdg-open")
    return f'{opener} "{path}"'


def _write_stage_qc(
    *,
    record,
    stage_map,
    resolved_outputs,
    io_config,
    stage_names,
    pipeline_name,
    config_rules=None,
    run_id=None,
    error=None,
):
    """Run the QC of a stage, check its hard rules and write its page.

    Never raises: a QC or a page that cannot be written is logged, and a QC
    or rule check that fails breaks the ``qc_completed`` rule.

    Parameters
    ----------
    record : dict
        Stage info (``name``, ``cli``, ``duration``, ``outputs``, ...).
    stage_map : dict
        Mapping of stage name -> stage configuration.
    resolved_outputs : dict
        Mapping of stage_name -> {output_param -> file_path}.
    io_config : dict
        IO configuration.
    stage_names : list of str
        All stage names in execution order.
    pipeline_name : str
        Pipeline name shown in the page header.
    config_rules : dict, optional
        The ``qc_rules`` table of the configuration, ``cli -> {rule: limit}``.
    run_id : str, optional
        Identifier of the current pipeline invocation, stored in the stage
        record so that the index ignores records left by earlier runs.
    error : str, optional
        Traceback of a failed stage; the page then reports a FAIL.

    Returns
    -------
    dict
        QC result, with the hard rule checks under ``rules`` and ``broken``.
    """
    name = record["name"]
    index = stage_names.index(name) + 1
    reports_dir = os.path.join(io_config.get("out_dir", "."), "reports")
    try:
        previous = report.load_stage_record(
            reports_dir=reports_dir, index=index, stage_name=name
        )
        if error is not None:
            qc = qc_result(error=error, status="FAIL")
        elif record.get("skipped") == "blocked":
            qc = qc_result(status="INFO", summary=record["reason"])
        elif record.get("skipped") == "restart" and previous is not None:
            qc = previous["qc"]
        elif record.get("skipped") == "optional":
            qc = qc_result(status="INFO")
        else:
            try:
                resolved = resolve_stage_parameters(
                    _stage_inputs(stage=stage_map[name]), resolved_outputs, io_config
                )
            except ValueError:
                resolved = stage_map[name]
            inputs = _stage_run_params(resolved_config=resolved)
            qc = run_stage_qc(
                cli=record.get("cli"),
                outputs=record.get("outputs", {}),
                inputs=inputs,
                io_config=io_config,
            )
    except Exception:
        logger.warning(f"QC of stage '{name}' failed:\n{traceback.format_exc()}")
        qc = qc_result(error=traceback.format_exc(), status="ERROR")
    if error is None and record.get("skipped") not in ("blocked", "optional"):
        rules = stage_rules(
            cli=record.get("cli", ""),
            config_rules=config_rules,
            stage_rules=stage_map[name].get("qc_rules"),
        )
        try:
            qc = apply_rules(qc=qc, rules=rules)
        except Exception:
            logger.warning(
                f"Could not check the QC rules of stage '{name}':\n"
                f"{traceback.format_exc()}"
            )
            qc = apply_rules(
                qc=qc_result(error=traceback.format_exc(), status="ERROR"),
                rules=rules,
            )
    try:
        page = report.write_stage_report(
            reports_dir=reports_dir,
            stage_names=stage_names,
            index=index,
            record={**record, "qc": qc},
            pipeline_name=pipeline_name,
            run_id=run_id,
        )
        report.write_index(
            reports_dir=reports_dir,
            stage_names=stage_names,
            pipeline_name=pipeline_name,
            run_id=run_id,
        )
        logger.info(f"QC report [{qc['status']}]: {page}")
        logger.info(f"  Open it now: {_open_command(path=page)}  (or double-click it)")
    except Exception:
        logger.warning(
            f"Could not write the QC report of stage '{name}':\n"
            f"{traceback.format_exc()}"
        )
    return qc


def _written_outputs(*, stage_name, outputs):
    """Keep the outputs a stage run actually wrote.

    A workflow reports every output it could write, including those that
    depend on its options (the kurtosis maps of FORCE without
    ``compute_kurtosis``, the DTI maps left out of ``save_metrics``...).
    Files that do not exist are dropped so that reports, QC, resumption and
    downstream stages only ever see real outputs.

    Parameters
    ----------
    stage_name : str
        Name of the stage, for the log.
    outputs : dict
        Mapping of output parameter name to path, as reported by the
        workflow.

    Returns
    -------
    dict
        The outputs whose files or folders exist.
    """
    written, skipped = {}, []
    for key, path in outputs.items():
        if isinstance(path, (str, os.PathLike)) and not os.path.exists(path):
            skipped.append(key)
        else:
            written[key] = path
    if skipped:
        logger.debug(
            f"Stage '{stage_name}' did not write {', '.join(sorted(skipped))} "
            "(not requested by its options)"
        )
    return written


def execute_pipeline_stage(
    *,
    stage_name,
    stage_config,
    resolved_outputs,
    io_config,
    force=False,
    known_stages=(),
):
    """Execute a single pipeline stage.

    Parameters
    ----------
    stage_name : str
        Name of the stage.
    stage_config : dict
        Stage configuration.
    resolved_outputs : dict
        Previously resolved outputs from upstream stages.
    io_config : dict
        IO configuration.
    force : bool
        If ``True``, overwrite existing output files. Overrides any
        stage-level ``force`` setting from the configuration.
    known_stages : collection of str, optional
        Names of every stage of the pipeline, see
        :func:`resolve_stage_parameters`.

    Returns
    -------
    dict
        Mapping of output_param -> file_path for this stage.

    Raises
    ------
    PipelineError
        If a file the stage would write is one of its inputs or a file of
        the ``[io]`` section.
    """
    cli_name = stage_config["cli"]

    if cli_name not in cli_flows:
        raise ValueError(f"Unknown CLI: {cli_name}")

    workflow_params = _stage_run_params(
        resolved_config=resolve_stage_parameters(
            _stage_inputs(stage=stage_config),
            resolved_outputs,
            io_config,
            known_stages=known_stages,
        )
    )

    module_name, class_name = cli_flows[cli_name]
    module = importlib.import_module(module_name)
    workflow_class = getattr(module, class_name)

    # Extract __init__ parameters (mix_names, force, output_strategy, skip)
    init_sig = inspect.signature(workflow_class.__init__)
    init_params = {}
    init_param_names = {"mix_names", "force", "output_strategy", "skip"}

    for param_name in init_param_names:
        if param_name in workflow_params:
            init_params[param_name] = workflow_params.pop(param_name)
            logger.debug(
                f"Using __init__ param: {param_name}={init_params[param_name]}"
            )
        elif param_name in init_sig.parameters:
            # Use default from signature
            param = init_sig.parameters[param_name]
            if param.default != inspect.Parameter.empty:
                init_params[param_name] = param.default

    # Pipeline-level --force overrides any stage-level force setting
    if force and "force" in init_sig.parameters:
        init_params["force"] = True
        logger.debug(f"Stage '{stage_name}': force overwrite enabled")

    # Get run() parameters
    sig = inspect.signature(workflow_class.run)
    valid_params = {
        name: param.default if param.default is not inspect.Parameter.empty else None
        for name, param in sig.parameters.items()
        if name != "self"
    }

    out_dir = io_config.get("out_dir", ".")
    if "out_dir" in valid_params and "out_dir" not in workflow_params:
        workflow_params["out_dir"] = out_dir

    invalid_params = set(workflow_params.keys()) - set(valid_params.keys())
    if invalid_params:
        raise ValueError(
            f"Invalid parameters for {cli_name}: {invalid_params}. "
            f"Valid: {list(valid_params.keys())}"
        )

    # Defaults are left to the workflow: passing them explicitly would trip
    # the deprecation of arguments nobody set, and fail once they expire.
    final_params = workflow_params

    protected = _protected_files(run_params=final_params, io_config=io_config)
    for planned in _planned_stage_outputs(
        workflow_class=workflow_class, init_params=init_params, run_params=final_params
    ):
        owner = protected.get(os.path.realpath(planned))
        if owner is not None:
            raise PipelineError(
                f"Stage '{stage_name}' would overwrite its input file {planned} "
                f"(from '{owner}'). Give the stage another output name or "
                "output directory, or move the input file elsewhere.",
                stage=stage_name,
            )

    isolated = cli_name in _ISOLATED_STAGE_CLIS
    if isolated:
        logger.debug(
            f"Stage '{stage_name}' uses PyTorch — running in isolated subprocess"
        )

    logger.info(f"Executing stage '{stage_name}' using {cli_name}...")
    t_start = time.perf_counter()

    try:
        if isolated:
            last_outputs = execute_stage_isolated(
                module_name=module_name,
                class_name=class_name,
                init_params=init_params,
                run_params=final_params,
            )
        else:
            workflow = workflow_class(**init_params)
            # Several workflows report bad inputs with sys.exit; turn it into
            # a stage failure so that the pipeline and a BIDS batch go on.
            try:
                workflow.run(**final_params)
            except SystemExit as e:
                raise RuntimeError(
                    f"{cli_name} exited with code {e.code}; see the messages above"
                ) from None
            last_outputs = getattr(workflow, "last_generated_outputs", None)

        stage_outputs = {}
        if last_outputs is not None:
            if isinstance(last_outputs, dict):
                stage_outputs = last_outputs
                logger.debug(f"Stage '{stage_name}' outputs (dict): {stage_outputs}")
            elif isinstance(last_outputs, list):
                outputs = introspect_workflow_outputs(cli_name)
                sorted_params = sorted(outputs)
                logger.debug(
                    f"Stage '{stage_name}' - sorted params: {sorted_params}, "
                    f"files: {last_outputs}"
                )
                for out_param, out_file in zip(sorted_params, last_outputs):
                    stage_outputs[out_param] = out_file
                logger.debug(f"Stage '{stage_name}' outputs (zipped): {stage_outputs}")

        stage_outputs = _written_outputs(stage_name=stage_name, outputs=stage_outputs)
        if "out_dir" in final_params:
            stage_outputs["out_dir"] = final_params["out_dir"]

        duration = time.perf_counter() - t_start
        logger.info(f"Completed stage '{stage_name}' in {duration:.2f} seconds")

        return stage_outputs

    except Exception as e:
        logger.error(f"Error executing stage '{stage_name}': {e}")
        raise


def discover_stage_outputs(*, stage_name, stage_config, io_config, record=None):
    """Discover outputs from a previously executed stage.

    When ``record`` lists the files a run of the stage wrote, those files are
    the outputs: a workflow may rename its outputs, prefix them with its
    input names or return an input untouched. Otherwise only the exact file
    names a run of the stage writes are considered: the names set in its
    configuration, or else the defaults of its workflow, inside the stage
    output directory. A file elsewhere whose name merely resembles an output
    is never taken for one.

    Parameters
    ----------
    stage_name : str
        Name of the stage.
    stage_config : dict
        Stage configuration.
    io_config : dict
        IO configuration.
    record : dict, optional
        Record of the stage in the pipeline state, see
        :func:`_load_stage_state`.

    Returns
    -------
    dict
        Dictionary mapping output parameter names to the existing files,
        plus ``out_dir``.
    """
    cli_name = stage_config.get("cli")
    if not cli_name or cli_name not in cli_flows:
        return {}

    module_name, class_name = cli_flows[cli_name]
    try:
        workflow_class = getattr(importlib.import_module(module_name), class_name)
        run_params = inspect.signature(workflow_class.run).parameters
    except Exception as e:
        logger.debug(f"Could not introspect {cli_name}: {e}")
        return {}

    # The configured names still carry their ${io.*} references at this point.
    configured = resolve_stage_parameters(
        _stage_run_params(resolved_config=stage_config), {}, io_config
    )
    out_dir = configured.get("out_dir") or io_config.get("out_dir", ".")
    discovered = {}

    recorded = (record or {}).get("outputs")
    if isinstance(recorded, dict):
        candidates = {
            key: os.path.join(io_config.get("out_dir", "."), path)
            for key, path in recorded.items()
        }
    else:
        candidates = {}
        for output_param in introspect_workflow_outputs(cli_name):
            filename = configured.get(output_param)
            if not filename:
                default = run_params[output_param].default
                if default is inspect.Parameter.empty or not default:
                    continue
                filename = default
            candidates[output_param] = os.path.join(out_dir, str(filename))

    for output_param, full_path in candidates.items():
        if os.path.exists(full_path):
            discovered[output_param] = full_path
            logger.debug(f"Stage '{stage_name}': found {output_param} at {full_path}")

    if out_dir:
        discovered["out_dir"] = out_dir

    return discovered


def _planned_stage_outputs(*, workflow_class, init_params, run_params):
    """Predict the files a workflow run will write.

    The prediction follows the naming of the workflow input/output iterator:
    the ``out_*`` names given or defaulted, placed after the output strategy
    and prefixed with the input names when ``mix_names`` is set. Workflows
    renaming their outputs while they run are not followed.

    Parameters
    ----------
    workflow_class : type
        Workflow class of the stage.
    init_params : dict
        Arguments the workflow is constructed with.
    run_params : dict
        Arguments the workflow runs with.

    Returns
    -------
    list of str
        Absolute paths of the planned outputs, empty when they cannot be
        predicted.
    """
    signature = inspect.signature(workflow_class.run).parameters
    positional = [
        name
        for name, param in signature.items()
        if name != "self" and param.default is inspect.Parameter.empty
    ]
    out_names = [
        run_params.get(name, param.default)
        for name, param in signature.items()
        if name.startswith("out_") and name != "out_dir"
    ]
    if not out_names or any(name not in run_params for name in positional):
        return []
    try:
        inputs = []
        for name in positional:
            value = run_params[name]
            values = value if isinstance(value, (list, tuple)) else [value]
            inputs.append([p for v in values for p in _resolve_path_or_pattern(v)])
        if not all(inputs):
            return []
        default_out_dir = signature["out_dir"].default if "out_dir" in signature else ""
        _, outputs = connect_output_paths(
            inputs,
            run_params.get("out_dir", default_out_dir) or "",
            [str(name) for name in out_names],
            output_strategy=init_params.get("output_strategy", "absolute"),
            mix_names=bool(init_params.get("mix_names", False)),
        )
    except Exception as e:
        logger.debug(f"Could not predict the outputs of {workflow_class}: {e}")
        return []
    return [os.path.abspath(path) for group in outputs for path in group]


def _protected_files(*, run_params, io_config):
    """Real paths of the existing files a stage reads or the user provided.

    Parameters
    ----------
    run_params : dict
        Arguments the stage workflow runs with.
    io_config : dict
        IO configuration.

    Returns
    -------
    dict
        Mapping of real path to the parameter or ``[io]`` key naming it.
    """
    protected = {}

    def collect(*, label, value):
        if isinstance(value, dict):
            for key, item in value.items():
                collect(label=f"{label}.{key}", value=item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(label=label, value=item)
        elif isinstance(value, (str, os.PathLike)) and os.path.isfile(value):
            protected.setdefault(os.path.realpath(value), label)

    for key, value in io_config.items():
        collect(label=f"io.{key}", value=value)
    for key, value in run_params.items():
        if not (key.startswith("out_") and key != "out_dir"):
            collect(label=key, value=value)
    return protected


# Sizes of the pipeline outputs, fitted on full_pipeline runs of 9 subjects
# (GE 3T, 21 volumes, 0.86 to 1 mm in-plane, 1.25 to 1.5 mm after reslicing).
# gzip keeps about 35 % of integer images and 58 % of float images.
_GZIP_RATIO = {"i": 0.35, "u": 0.35, "f": 0.58}
# A brain occupies about 1.45 L, the volume of the diffusion maps that are
# zero outside the brain mask.
_BRAIN_VOLUME_MM3 = 1.45e6
# Bytes of one compressed brain-masked float32 map per voxel of the grid.
_MASKED_MAP_BYTES = 0.7
# Bytes per voxel of the grid of a PAM5 file, by reconstruction.
_PAM_BYTES = {"dipy_fit_force": 540, "dipy_fit_dti": 40}
_PAM_BYTES_DEFAULT = 300
# Bytes of tractogram per seed and per mm of step size: streamlines that
# survive the stopping criterion, times their number of points.
_TRACTOGRAM_BYTES_PER_SEED_MM = 500
# Share of a whole-brain tractogram that bundle recognition keeps.
_BUNDLE_SHARE = 0.3
_REPORT_BYTES = 1_500_000

# Kind of an output, by CLI and output parameter: ``dwi`` (a 4D copy of the
# diffusion data), ``volume`` (a 3D image covering the whole field of view),
# ``map`` (a brain-masked 3D map; the number is its components), ``mask``,
# ``pam``, ``tractogram``, ``bundles`` or ``none``.
_OUTPUT_KINDS = {
    "dipy_denoise": {"out_denoised": "dwi"},
    "dipy_gibbs_ringing": {"out_unring": "dwi"},
    "dipy_correct_motion": {"out_moved": "dwi"},
    "dipy_correct_eddy": {"out_corrected": "dwi"},
    "dipy_correct_biasfield": {"out_corrected": "dwi", "out_bias_field": "volume"},
    "dipy_correct_synb0_syn": {"out_corrected": "dwi", "out_field": "volume"},
    "dipy_reslice": {"out_resliced": "dwi"},
    "dipy_extract_b0": {"out_b0": "volume"},
    "dipy_brain_mask": {"out_mask": "mask", "out_masked": "volume"},
    "dipy_median_otsu": {"out_mask": "mask", "out_masked": "dwi"},
    "dipy_align_affine": {"out_moved": "volume"},
    "dipy_fit_force": {"out_predicted_signal": "dwi", "out_pam": "pam"},
    "dipy_track": {"out_tractogram": "tractogram"},
    "dipy_slr": {"out_moved": "tractogram"},
    "dipy_recobundles": {"out_recognized_transf": "bundles"},
    "dipy_labelsbundles": {"out_bundle": "bundles"},
}
_MAP_COMPONENTS = {
    "out_tensor": 12,
    "out_evec": 9,
    "out_eval": 3,
    "out_peaks_dir": 3,
    "out_rgb": 1,
    "out_peaks_indices": 0,
    "out_sphere": 0,
}
# On-disk item size of the float outputs of the workflows that do not keep
# the input data type. Everything else is written as float32.
_FLOAT64_CLIS = (
    "dipy_correct_motion",
    "dipy_correct_biasfield",
    "dipy_extract_b0",
    "dipy_align_affine",
)


def _dwi_geometry(*, dwi_path):
    """Grid, voxel size, volume count and data type of the DWI header."""
    _, _, img = load_nifti(dwi_path, return_img=True, as_ndarray=False)
    shape = img.shape
    return (
        tuple(int(n) for n in shape[:3]),
        np.asarray(img.header.get_zooms()[:3], dtype=float),
        int(shape[3]) if len(shape) > 3 else 1,
        np.dtype(img.header.get_data_dtype()),
    )


def _resliced_grid(*, shape, zooms, params):
    """Grid and voxel size after a ``dipy_reslice`` stage run with ``params``."""
    new = params.get("new_vox_size")
    if new is None and params.get("vox_factor"):
        new = zooms * float(params["vox_factor"])
    elif new is None:
        new = [isotropic_voxel_size(tuple(zooms))] * 3
    new = np.broadcast_to(np.asarray(new, dtype=float), (3,))
    grid = np.ceil(np.asarray(shape) * zooms / new).astype(int)
    return tuple(int(n) for n in grid), new


def _output_bytes(*, kind, cli, grid, zooms, n_vols, dtype, tracking):
    """Compressed size of one output of a given kind on a given grid."""
    n_vox = int(np.prod(grid))
    keeps_dtype = cli in ("dipy_denoise", "dipy_gibbs_ringing")
    if kind == "dwi":
        out = (
            dtype
            if keeps_dtype
            else np.dtype(np.float64 if cli in _FLOAT64_CLIS else np.float32)
        )
        return int(n_vox * n_vols * out.itemsize * _GZIP_RATIO.get(out.kind, 0.58))
    if kind == "volume":
        itemsize = 8 if cli in _FLOAT64_CLIS else 4
        return int(n_vox * itemsize * _GZIP_RATIO["f"])
    if kind == "mask":
        return n_vox // 25
    if kind == "pam":
        return n_vox * _PAM_BYTES.get(cli, _PAM_BYTES_DEFAULT)
    if kind in ("tractogram", "bundles"):
        brain = min(n_vox, _BRAIN_VOLUME_MM3 / float(np.prod(zooms)))
        seeds = brain * int(tracking.get("seed_density", 1)) ** 3
        size = (
            seeds
            * _TRACTOGRAM_BYTES_PER_SEED_MM
            / float(tracking.get("step_size", 0.5))
        )
        return int(size * (_BUNDLE_SHARE if kind == "bundles" else 1))
    if isinstance(kind, (int, float)):
        return int(n_vox * _MASKED_MAP_BYTES * kind)
    return 0


def estimate_pipeline_disk_usage(*, pipeline_stages, io_config):
    """Estimate total disk space required by pipeline output files.

    A header-only load of the DWI file gives the grid, the number of volumes
    and the data type, and the grid is updated after a ``dipy_reslice``
    stage. Each output is then sized after its kind: a 4D copy of the
    diffusion data, a whole field-of-view volume, a brain-masked map, a PAM5
    file, a whole-brain tractogram (from the seed count and the step size of
    the tracking stage) or a set of bundles. The constants are fitted on
    real runs and land within about 25 % of the disk use of those runs.

    Parameters
    ----------
    pipeline_stages : list
        List of stage configurations from [[pipeline]] sections, in
        execution order.
    io_config : dict
        IO configuration dictionary with at least ``dwi`` and ``out_dir``.

    Returns
    -------
    tuple
        ``(total_bytes, itemized)`` where *total_bytes* is the integer sum of
        all estimated output sizes and *itemized* is a list of
        ``(stage_name, filename, bytes)`` tuples — one per output parameter,
        plus one for the QC reports.
    """
    dwi_path = io_config.get("dwi", "")
    if not (dwi_path and os.path.exists(dwi_path)):
        return 0, []
    try:
        grid, zooms, n_vols, dtype = _dwi_geometry(dwi_path=dwi_path)
    except Exception as exc:
        logger.debug(f"Could not read DWI header for disk estimation: {exc}")
        return 0, []
    tracking = _stage_run_params(
        resolved_config=next(
            (s for s in pipeline_stages if s.get("cli") == "dipy_track"), {}
        )
    )

    itemized = []
    for stage in pipeline_stages:
        stage_name = stage.get("name", "unknown")
        cli_name = stage.get("cli")
        if not cli_name or cli_name not in cli_flows:
            continue
        try:
            module_name, class_name = cli_flows[cli_name]
            workflow_class = getattr(importlib.import_module(module_name), class_name)
            sig = inspect.signature(workflow_class.run)
        except Exception as exc:
            logger.debug(f"Could not introspect {cli_name} for disk estimation: {exc}")
            continue
        params = _stage_run_params(resolved_config=stage)
        if cli_name == "dipy_reslice":
            grid, zooms = _resliced_grid(shape=grid, zooms=zooms, params=params)

        kinds = _OUTPUT_KINDS.get(cli_name, {})
        for param_name, param in sig.parameters.items():
            if not param_name.startswith("out_") or param_name == "out_dir":
                continue
            if param.default is inspect.Parameter.empty:
                filename = f"{param_name.replace('out_', '', 1)}.nii.gz"
            else:
                filename = str(params.get(param_name, param.default))
            kind = kinds.get(param_name)
            if kind is None:
                kind = (
                    _MAP_COMPONENTS.get(param_name, 1)
                    if filename.endswith((".nii", ".nii.gz"))
                    else "pam"
                    if filename.endswith(".pam5")
                    else "none"
                )
            item_bytes = _output_bytes(
                kind=kind,
                cli=cli_name,
                grid=grid,
                zooms=zooms,
                n_vols=n_vols,
                dtype=dtype,
                tracking=tracking,
            )
            itemized.append((stage_name, filename, item_bytes))

    itemized.append(("reports", "reports/", _REPORT_BYTES * len(pipeline_stages)))
    return sum(b for _, _, b in itemized), itemized


def check_start_stage(*, start, stage_names):
    """Check that the stage given to ``--start`` exists.

    Parameters
    ----------
    start : str or None
        Stage name given to ``--start``. Nothing is checked when None.
    stage_names : sequence of str
        Names of the pipeline stages.

    Raises
    ------
    PipelineError
        If ``start`` names no stage, with the closest names as suggestions.
    """
    if start is None or start in stage_names:
        return
    suggestions = difflib.get_close_matches(start, stage_names, n=3, cutoff=0.6)
    msg = f"Stage '{start}' not found in pipeline."
    if suggestions:
        msg += f" Did you mean: {', '.join(suggestions)}?"
    msg += f" Available stages: {', '.join(stage_names)}"
    raise PipelineError(msg)


def _write_resolved_config(*, config, config_file_path, out_dir, overwrite):
    """Save a configuration whose output conflicts were resolved.

    Parameters
    ----------
    config : dict
        Pipeline configuration with the renamed outputs.
    config_file_path : str
        Configuration file the run was started from.
    out_dir : str
        Output directory of the run.
    overwrite : bool
        Whether ``config_file_path`` was written by this run and may be
        replaced. Otherwise it belongs to the user and is left untouched:
        the configuration goes to ``<out_dir>/<name>_resolved.toml``.

    Returns
    -------
    str
        Path of the written configuration.
    """
    target = config_file_path
    if not overwrite:
        stem = os.path.basename(config_file_path)
        stem = stem.removesuffix(".toml")
        target = os.path.join(out_dir, f"{stem}_resolved.toml")
        os.makedirs(out_dir, exist_ok=True)

    with open(target, "w", encoding="utf-8") as f:
        f.write(_format_config_with_rules(config=config))
    return target


_STAGE_STATE_FILE = "pipeline_state.json"


def _load_stage_state(*, out_dir, stage_names=()):
    """Load the record of the stages run in ``out_dir``.

    Parameters
    ----------
    out_dir : str
        Pipeline output directory.
    stage_names : collection of str, optional
        Stages marked ``invalid`` when the saved record exists but cannot be
        read, so that none of their outputs is trusted.

    Returns
    -------
    dict
        Mapping of stage name to a dict holding ``params``, the fingerprint
        of the parameters its outputs were computed with, ``outputs``, the
        files it wrote as ``output_param -> path`` with paths relative to
        ``out_dir`` when inside it, and ``invalid``, set while its outputs
        cannot be trusted: from the moment it or an upstream stage starts
        running again until it completes. ``{}`` when nothing was saved.
    """
    path = os.path.join(out_dir, _STAGE_STATE_FILE)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            stages = json.load(f)["stages"]
        if not isinstance(stages, dict) or not all(
            isinstance(record, dict) for record in stages.values()
        ):
            raise ValueError("unexpected content")
        return stages
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning(
            f"Could not read {path} ({e}): every stage runs again, as none of "
            "the outputs in that directory can be trusted."
        )
        return {name: {"invalid": True} for name in stage_names}


def _save_stage_state(*, out_dir, stage_state):
    """Persist the record of the stages run in ``out_dir``.

    The record is replaced atomically, so that a run interrupted while
    saving it leaves the previous record intact.

    Parameters
    ----------
    out_dir : str
        Pipeline output directory.
    stage_state : dict
        Mapping of stage name to its record, see :func:`_load_stage_state`.
    """
    path = os.path.join(out_dir, _STAGE_STATE_FILE)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        os.makedirs(out_dir, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"stages": stage_state}, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as e:
        logger.warning(f"Could not save the stage state to {path}: {e}")


def _recorded_outputs(*, outputs, out_dir):
    """Paths of the files a stage run wrote, as saved in the stage state.

    Parameters
    ----------
    outputs : dict
        Mapping of output_param -> file_path returned by the stage.
    out_dir : str
        Pipeline output directory, holding the stage state.

    Returns
    -------
    dict
        Mapping of output_param -> path of the existing files, relative to
        ``out_dir`` when inside it, absolute otherwise.
    """
    base = os.path.abspath(out_dir)
    recorded = {}
    for key, path in outputs.items():
        if key == "out_dir" or not isinstance(path, (str, os.PathLike)):
            continue
        if not os.path.isfile(path):
            continue
        path = os.path.abspath(path)
        try:
            inside = os.path.commonpath([path, base]) == base
        except ValueError:
            inside = False
        recorded[key] = os.path.relpath(path, base) if inside else path
    return recorded


def _downstream_stages(*, stage_name, dependencies):
    """Stages depending on a stage, directly or through other stages.

    Parameters
    ----------
    stage_name : str
        Name of the stage.
    dependencies : dict
        Mapping of stage name to the set of stages it depends on.

    Returns
    -------
    set of str
        Names of the dependent stages.
    """
    found = set()
    queue = deque([stage_name])
    while queue:
        current = queue.popleft()
        for name, upstream in dependencies.items():
            if current in upstream and name not in found:
                found.add(name)
                queue.append(name)
    return found


def _check_user_mask_grid(*, mask_file, io_config):
    """Check that a user-provided mask is on the grid of the input DWI.

    A mask on another grid, e.g. made from a T1, is not resampled: that would
    hide a misalignment. It is rejected before any stage runs.

    Parameters
    ----------
    mask_file : str
        Path to the user-provided mask.
    io_config : dict
        IO configuration, whose ``dwi`` entry is the input DWI.

    Raises
    ------
    PipelineError
        If the shape or affine of the mask differ from those of the DWI.
    """
    dwi_file = io_config.get("dwi")
    if not isinstance(dwi_file, (str, os.PathLike)) or not Path(dwi_file).is_file():
        return
    if not is_header_compatible(mask_file, dwi_file):
        raise PipelineError(
            f"User-provided mask {mask_file} is not on the grid of the input DWI "
            f"{dwi_file}. Resample or register the mask to the DWI first."
        )


def _reads_the_dwi(*, pipeline_stages):
    """Stages whose data traces back to the input DWI.

    Only the ``input_files*`` entries are followed, so that a T1 brain mask,
    or a mask of a T1 moved to diffusion space, is not taken for a DWI one.

    Parameters
    ----------
    pipeline_stages : list of dict
        Stage configurations from the ``[[pipeline]]`` sections.

    Returns
    -------
    set of str
        Names of the stages whose ``input_files*`` entries lead to ``io.dwi``.
    """
    stage_map = {stage["name"]: stage for stage in pipeline_stages}
    memo = {}

    def reads(name):
        if name not in memo:
            memo[name] = False
            params = _stage_run_params(
                resolved_config=_stage_inputs(stage=stage_map[name])
            )
            data = {k: v for k, v in params.items() if k.startswith("input_files")}
            memo[name] = any(
                ref == "io.dwi"
                or (ref.split(".", 1)[0] in stage_map and reads(ref.split(".", 1)[0]))
                for ref in _stage_references(stage=data)
            )
        return memo[name]

    return {name for name in stage_map if reads(name)}


def _user_mask_on_grid(*, mask_file, data_file, stage_name, out_dir):
    """Bring a user-provided mask onto the grid of the data of a mask stage.

    The user mask is on the grid of the input DWI; when an earlier stage
    reslices the DWI, it is resampled onto the new grid (nearest neighbour).

    Parameters
    ----------
    mask_file : str
        Path to the user-provided mask.
    data_file : str
        Data the replaced mask stage reads.
    stage_name : str
        Name of the mask stage the user mask replaces.
    out_dir : str
        Directory the resampled mask is written to.

    Returns
    -------
    str
        ``mask_file`` when it is already on the grid of ``data_file``.
        Otherwise the resampled mask, ``<mask name>_<stage name>``.
    """
    if is_header_compatible(mask_file, data_file):
        return mask_file

    _, data_affine, data_img = load_nifti(data_file, return_img=True, as_ndarray=False)
    mask, mask_affine = load_nifti(mask_file)

    on_grid = AffineMap(
        np.eye(4),
        domain_grid_shape=data_img.shape[:3],
        domain_grid2world=data_affine,
        codomain_grid_shape=mask.shape[:3],
        codomain_grid2world=mask_affine,
    ).transform(mask.astype(np.float64), interpolation="nearest")
    name, ext = split_filename_extension(mask_file)
    out_file = str(Path(out_dir) / f"{name}_{stage_name}{ext}")
    save_nifti(out_file, (on_grid > 0).astype(np.uint8), data_affine)
    logger.info(
        f"Resampled the user-provided mask onto the grid of {data_file}: {out_file}"
    )
    return out_file


def _user_mask_outputs(
    *, mask_file, stage_name, stage_config, resolved_outputs, io_config, masked
):
    """Outputs of a mask stage replaced by a user-provided mask.

    Parameters
    ----------
    mask_file : str
        Path to the user-provided mask.
    stage_name : str
        Name of the mask stage the user mask replaces.
    stage_config : dict
        Configuration of that stage.
    resolved_outputs : dict
        Mapping of stage_name -> {output_param -> file_path}.
    io_config : dict
        IO configuration.
    masked : bool
        Whether to write the data of the stage times the mask, for a later
        stage reading its ``out_masked``.

    Returns
    -------
    dict
        ``out_mask``, the user mask on the grid of the data of the stage,
        and with ``masked`` its ``out_masked``, written to the output
        directory as ``<data name>_masked_<stage name>``. ``out_mask`` is
        ``mask_file`` alone when the input of the stage is not a single file.
    """
    params = _stage_run_params(
        resolved_config=resolve_stage_parameters(
            stage_config, resolved_outputs, io_config
        )
    )
    data_file = params.get("input_files")
    if not isinstance(data_file, (str, os.PathLike)) or not Path(data_file).is_file():
        return {"out_mask": mask_file}
    out_dir = io_config.get("out_dir", ".")
    outputs = {
        "out_mask": _user_mask_on_grid(
            mask_file=mask_file,
            data_file=data_file,
            stage_name=stage_name,
            out_dir=out_dir,
        )
    }
    if masked:
        data, affine, img = load_nifti(data_file, return_img=True)
        mask = load_nifti_data(outputs["out_mask"]) > 0
        name, ext = split_filename_extension(data_file)
        out_file = str(Path(out_dir) / f"{name}_masked_{stage_name}{ext}")
        mask = mask.reshape(mask.shape + (1,) * (data.ndim - mask.ndim))
        save_nifti(out_file, data * mask, affine, hdr=img.header)
        outputs["out_masked"] = out_file
    return outputs


def _stages_missing_outputs(
    *, pipeline_stages, execution_order, start, discovered, optional_skips
):
    """Stages before ``start`` that must run again for their missing outputs.

    A stage runs again when a later stage reads one of its outputs that is
    not on disk, transitively: the outputs it reads in turn must be there
    too. A skipped optional stage never runs; the stages its ``fallback``
    refers to stand for it.

    Parameters
    ----------
    pipeline_stages : list of dict
        Stage configurations from the ``[[pipeline]]`` sections.
    execution_order : list of str
        Stage names in execution order.
    start : str
        Name of the stage the run starts from.
    discovered : dict
        Mapping of each stage before ``start`` to the outputs found on disk,
        see :func:`discover_stage_outputs`.
    optional_skips : collection of str
        Names of the skipped optional stages.

    Returns
    -------
    list of str
        Names of the stages to run again, in execution order.
    """
    start_idx = execution_order.index(start)
    refs = {
        s["name"]: _stage_references(stage={"fallback": s.get("fallback")})
        if s["name"] in optional_skips
        else _stage_references(stage=_stage_inputs(stage=s))
        for s in pipeline_stages
    }
    readers = set(execution_order[start_idx:])
    rerun = []
    for name in reversed(execution_order[:start_idx]):
        needed = {
            ref.split(".", 1)[1]
            for reader in readers
            for ref in refs[reader]
            if ref.split(".", 1)[0] == name
        }
        if not needed:
            continue
        if name in optional_skips:
            readers.add(name)
        elif needed - discovered.get(name, {}).keys():
            rerun.append(name)
            readers.add(name)
    return rerun[::-1]


def _check_gates(*, pipeline_stages, execution_order):
    """Input checks each stage waits on, through the inputs they both read.

    An input check reads only ``[io]`` inputs and runs a workflow without
    output parameters, such as ``dipy_info``. No stage references it, so its
    broken hard QC rules would stop nothing: it gates instead every later
    stage reading one of its inputs.

    Parameters
    ----------
    pipeline_stages : list of dict
        Stage configurations from the ``[[pipeline]]`` sections.
    execution_order : list of str
        Stage names in execution order.

    Returns
    -------
    dict
        Mapping of stage name to the set of input checks gating it.
    """
    position = {name: i for i, name in enumerate(execution_order)}
    refs = {s["name"]: _stage_references(stage=s) for s in pipeline_stages}
    checks = []
    for stage in pipeline_stages:
        try:
            outputs = introspect_workflow_outputs(stage.get("cli", ""))
        except (ValueError, ImportError):
            continue
        name = stage["name"]
        reads_io_only = all(ref.startswith("io.") for ref in refs[name])
        if not outputs and reads_io_only and name in position:
            checks.append(name)

    gates = defaultdict(set)
    for check in checks:
        for name, stage_refs in refs.items():
            if (
                name in position
                and position[name] > position[check]
                and stage_refs & refs[check]
            ):
                gates[name].add(check)
    return gates


def _stage_params_fingerprint(
    *, stage_config, resolved_outputs, io_config, known_stages
):
    """Hash the parameters a stage runs with, its input files included.

    Absolute and existing paths are normalized, so that the same file
    reached through an executed or a discovered upstream stage, or through a
    symbolic link, hashes alike whether or not it exists yet.

    Parameters
    ----------
    stage_config : dict
        Stage configuration.
    resolved_outputs : dict
        Mapping of stage_name -> {output_param -> file_path}.
    io_config : dict
        IO configuration.
    known_stages : collection of str
        Names of every stage of the pipeline.

    Returns
    -------
    str or None
        16-character hex digest, None when the parameters cannot be resolved.
    """
    try:
        params = _stage_run_params(
            resolved_config=resolve_stage_parameters(
                _stage_inputs(stage=stage_config),
                resolved_outputs,
                io_config,
                known_stages=known_stages,
            )
        )
    except Exception:
        return None

    def normalize(value):
        if isinstance(value, dict):
            return {k: normalize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(v) for v in value]
        if isinstance(value, os.PathLike):
            value = os.fspath(value)
        if isinstance(value, str) and (os.path.isabs(value) or os.path.exists(value)):
            return os.path.realpath(value)
        return value

    content = json.dumps(
        {"cli": stage_config.get("cli"), "params": normalize(params)},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def execute_semantic_pipeline(
    *,
    config,
    io_config,
    config_file_path=None,
    report_path=None,
    start=None,
    dry_run=False,
    force=False,
    overwrite_config=False,
    continue_on_error=False,
    warnings=None,
):
    """Execute pipeline using semantic DAG-based approach.

    Parameters
    ----------
    config : dict
        Full pipeline configuration.
    io_config : dict
        IO configuration.
    config_file_path : str, optional
        Path to configuration file for report linking.
    report_path : str, optional
        Path for the HTML report file. Defaults to
        ``pipeline_report.html`` in the output directory.
    start : str, optional
        Stage name to start execution from. Earlier stages will be skipped,
        but their outputs must exist on disk.
    dry_run : bool
        If True, only show execution plan.
    force : bool
        If ``True``, overwrite existing output files for every stage.
    overwrite_config : bool
        Whether ``config_file_path`` was written by this run, so that it can
        be updated when output conflicts are resolved. A configuration of
        the user is never modified: the resolved one is written to the
        output directory instead, and the report links to it.
    continue_on_error : bool, optional
        Compute the stages depending on a stage that broke a hard QC rule,
        instead of marking them as not computed.
    warnings : list of str, optional
        Warnings about the inputs, shown in the report.

    Returns
    -------
    dict
        Execution information with the keys ``stages``, ``total_time``,
        ``dag_visualization``, ``execution_order``, ``optional_skips``
        (skipped optional stage name to reason), ``qc_stops`` (name of each
        stage that broke a hard QC rule to the broken rules), ``blocked``
        (name of each stage not computed to the stage that broke a rule),
        ``warnings``, ``report`` and ``dry_run``.

    Raises
    ------
    PipelineError
        If the configuration has no stage or is invalid, its hard QC rules
        are unknown or ill-typed, ``start`` names no
        stage, the execution order cannot be computed, a required stage
        depends on a skipped optional stage, the output directory lacks free
        space, or a stage fails.
    """
    pipeline_stages = config.get("pipeline", [])
    if not pipeline_stages:
        raise PipelineError("No [[pipeline]] sections found in configuration")

    stage_names = [s["name"] for s in pipeline_stages]
    check_start_stage(start=start, stage_names=stage_names)

    logger.info(f"Building pipeline with {len(pipeline_stages)} stages...")

    is_valid, validation_errors = validate_pipeline_config(pipeline_stages)
    if not is_valid:
        logger.error("=" * 70)
        logger.error("Pipeline Configuration Validation Failed")
        logger.error("=" * 70)
        for error in validation_errors:
            logger.error(f"  ✗ {error}")
        logger.error("=" * 70)
        logger.error("Please update your configuration file to fix these errors.")
        raise PipelineError(
            f"Pipeline configuration validation failed: {'; '.join(validation_errors)}"
        )

    rule_problems = config_rule_errors(config=config)
    if rule_problems:
        for problem in rule_problems:
            logger.error(f"  ✗ {problem}")
        raise PipelineError(f"Invalid QC rules: {'; '.join(rule_problems)}")
    overrides = rule_overrides(config=config)
    if overrides:
        logger.warning(
            "The configuration sets these QC rules to another limit than the "
            "default; delete a line to follow the default, which may have "
            "changed since the configuration was written:"
        )
        for override in overrides:
            logger.warning(f"  • {override}")

    logger.info("✓ Pipeline configuration validated successfully")

    dependencies = build_dependency_graph(pipeline_stages)

    try:
        execution_order = topological_sort(pipeline_stages, dependencies)
    except ValueError as e:
        logger.error(f"Failed to compute execution order: {e}")
        raise PipelineError(f"Failed to compute execution order: {e}") from e

    dag_viz = visualize_pipeline_dag(pipeline_stages, dependencies, execution_order)
    logger.info(dag_viz)
    logger.info(f"Execution order: {' → '.join(execution_order)}")

    optional_skips = optional_stages_to_skip(
        pipeline_stages=pipeline_stages,
        execution_order=execution_order,
        io_config=io_config,
    )
    gates = _check_gates(
        pipeline_stages=pipeline_stages, execution_order=execution_order
    )
    for stage_name, reason in optional_skips.items():
        logger.info(f"Skipping optional stage '{stage_name}': {reason}")

    # Detect and resolve output filename conflicts
    conflicts = detect_output_conflicts(pipeline_stages=pipeline_stages)
    if conflicts:
        logger.info("=" * 60)
        logger.info("Detecting output filename conflicts...")
        logger.info("=" * 60)

        # Show detected conflicts
        for output_param, conflicting_stages in conflicts.items():
            logger.info(
                f"Conflict detected for '{output_param}': "
                f"{', '.join(conflicting_stages)}"
            )

        # Resolve conflicts by renaming outputs
        warnings = resolve_output_conflicts(config=config, conflicts=conflicts)

        # Log warnings about renamed outputs
        logger.warning("=" * 60)
        logger.warning("Output files renamed to avoid conflicts:")
        logger.warning("=" * 60)
        for warning in warnings:
            logger.warning(f"  ⚠ {warning}")
        logger.warning("=" * 60)

        if config_file_path:
            config_file_path = _write_resolved_config(
                config=config,
                config_file_path=config_file_path,
                out_dir=io_config.get("out_dir", "."),
                overwrite=overwrite_config,
            )
            logger.info(
                f"Configuration with resolved conflicts saved to: {config_file_path}"
            )

    # ------------------------------------------------------------------
    # Disk space estimation (always shown, including dry-run)
    # ------------------------------------------------------------------
    total_bytes, disk_itemized = estimate_pipeline_disk_usage(
        pipeline_stages=pipeline_stages, io_config=io_config
    )

    def _fmt_bytes(b):
        if b >= 1_000_000_000:
            return f"{b / 1_000_000_000:.1f} GB"
        if b >= 1_000_000:
            return f"{b / 1_000_000:.0f} MB"
        if b >= 1_000:
            return f"{b / 1_000:.0f} KB"
        return f"{b} B"

    if disk_itemized:
        logger.info("=" * 60)
        logger.info(
            "Estimated disk usage (every output a stage can write, optional ones "
            "included; the tractograms dominate and vary between subjects):"
        )
        col1 = max(len(s) for s, _, _ in disk_itemized)
        col2 = max(len(f) for _, f, _ in disk_itemized)
        for stage_name, filename, item_bytes in disk_itemized:
            size_str = f"~{_fmt_bytes(item_bytes)}" if item_bytes else "negligible"
            logger.info(f"  {stage_name:<{col1}}  {filename:<{col2}}  {size_str}")
        logger.info(f"  {'TOTAL':<{col1}}  {'': <{col2}}  ~{_fmt_bytes(total_bytes)}")
        out_dir_check = io_config.get("out_dir", ".")
        try:
            free_bytes = shutil.disk_usage(out_dir_check).free
            free_str = _fmt_bytes(free_bytes)
            avail_label = f"Available on {out_dir_check}:"
            pad = col1 + col2 + 4
            if free_bytes < total_bytes:
                logger.error(f"  {avail_label:<{pad}}  {free_str}")
                logger.error(
                    f"Insufficient disk space: need ~{_fmt_bytes(total_bytes)}, "
                    f"have {free_str} on '{out_dir_check}'"
                )
                raise PipelineError(
                    f"Insufficient disk space: need ~{_fmt_bytes(total_bytes)}, "
                    f"have {free_str} on '{out_dir_check}'"
                )
            elif free_bytes < int(total_bytes * 1.5):
                logger.warning(f"  {avail_label:<{pad}}  {free_str}  ⚠ LOW MARGIN")
            else:
                logger.info(f"  {avail_label:<{pad}}  {free_str}  ✓")
        except PipelineError:
            raise
        except Exception as exc:
            logger.debug(f"Could not check free disk space on '{out_dir_check}': {exc}")
        logger.info("=" * 60)

    if dry_run:
        logger.info("[Dry run mode] Pipeline plan shown above - no execution performed")
        return {
            "stages": [],
            "total_time": 0.0,
            "dag_visualization": dag_viz,
            "execution_order": list(execution_order),
            "optional_skips": optional_skips,
            "qc_stops": {},
            "blocked": {},
            "warnings": list(warnings or []),
            "report": None,
            "dry_run": True,
        }

    logger.info("=" * 60)
    logger.info("Starting Diffusion Pipeline Execution")
    logger.info("=" * 60)

    resolved_outputs = {}
    stage_map = {stage["name"]: stage for stage in pipeline_stages}
    stages_info = []
    full_execution_order = list(execution_order)  # preserve before --start trimming

    out_dir = io_config.get("out_dir", ".")
    fingerprint = _pipeline_fingerprint(
        pipeline_stages=pipeline_stages, io_config=io_config
    )
    timing_cache = _load_timing_cache(out_dir=out_dir, fingerprint=fingerprint)
    reports_dir = os.path.join(out_dir, "reports")
    run_id = uuid.uuid4().hex
    write_qc = partial(
        _write_stage_qc,
        stage_map=stage_map,
        resolved_outputs=resolved_outputs,
        io_config=io_config,
        stage_names=full_execution_order,
        pipeline_name=config.get("General", {}).get("name", "Pipeline"),
        config_rules=config.get("qc_rules", {}),
        run_id=run_id,
    )
    qc_stops, blocked = {}, {}

    def note_rules(*, stage_name, qc):
        """Record the hard QC rules a stage broke and log them."""
        if not (qc and qc.get("broken")):
            return
        qc_stops[stage_name] = [format_rule(result=r) for r in qc["broken"]]
        log = logger.warning if continue_on_error else logger.error
        log(f"Stage '{stage_name}' broke hard QC rule(s):")
        for line in qc_stops[stage_name]:
            log(f"  ✗ {line}")
        log(
            "Stages depending on it are computed anyway (--continue_on_error)."
            if continue_on_error
            else "Stages depending on it will not be computed. Check its "
            "report, change the rule under [qc_rules], or rerun with "
            "--continue_on_error."
        )

    def blocking_origins(*, upstreams):
        """Stages that broke a hard QC rule and stop a reader of ``upstreams``."""
        return sorted(
            {
                blocked.get(upstream, upstream)
                for upstream in upstreams
                if upstream in blocked
                or (upstream in qc_stops and not continue_on_error)
            }
        )

    def block(*, stage_name, origin):
        """Record a stage not computed since ``origin`` broke a hard QC rule."""
        blocked[stage_name] = origin
        reason = (
            f"Not computed: stage '{origin}' broke its hard QC rule(s) "
            f"({'; '.join(qc_stops[origin])}). Check its report, or "
            "force it with the flag --continue_on_error."
        )
        logger.warning(f"Stage '{stage_name}' {reason[0].lower()}{reason[1:]}")
        resolved_outputs.pop(stage_name, None)
        stage_state[stage_name] = {**stage_state.get(stage_name, {}), "invalid": True}
        _save_stage_state(out_dir=out_dir, stage_state=stage_state)
        stages_info.append(
            {
                "name": stage_name,
                "cli": stage_map[stage_name].get("cli"),
                "duration": 0.0,
                "success": False,
                "outputs": {},
                "skipped": "blocked",
                "reason": reason,
                "blocked_by": origin,
            }
        )
        write_qc(record=stages_info[-1])

    def skip_optional(*, stage_name):
        """Record a skipped optional stage, its fallback standing for its outputs.

        The stages the fallback refers to stand for it, so it is blocked when
        one of them is.
        """
        fallback = stage_map[stage_name].get("fallback")
        origins = blocking_origins(
            upstreams={
                ref.split(".", 1)[0]
                for ref in _stage_references(stage={"fallback": fallback})
            }
        )
        if origins:
            block(stage_name=stage_name, origin=origins[0])
            return
        if fallback:
            resolved_outputs[stage_name] = resolve_stage_parameters(
                fallback, resolved_outputs, io_config, known_stages=stage_names
            )
        stages_info.append(
            {
                "name": stage_name,
                "cli": stage_map[stage_name].get("cli"),
                "duration": 0.0,
                "success": True,
                "outputs": {},
                "skipped": "optional",
                "reason": optional_skips[stage_name],
            }
        )
        write_qc(record=stages_info[-1])

    stage_state = _load_stage_state(out_dir=out_dir, stage_names=stage_names)

    if start:
        start_idx = execution_order.index(start)
        discovered_outputs = {
            name: discover_stage_outputs(
                stage_name=name,
                stage_config=stage_map[name],
                io_config=io_config,
                record=stage_state.get(name, {}),
            )
            for name in execution_order[:start_idx]
        }
        rerun = _stages_missing_outputs(
            pipeline_stages=pipeline_stages,
            execution_order=execution_order,
            start=start,
            discovered=discovered_outputs,
            optional_skips=optional_skips,
        )
        skipped_stages = [s for s in execution_order[:start_idx] if s not in rerun]

        if rerun:
            logger.warning(
                f"Running again before '{start}', since later stages read "
                f"their missing outputs: {' → '.join(rerun)}"
            )
        if skipped_stages:
            logger.info("=" * 60)
            logger.info(f"Resuming from stage '{start}'")
            logger.info(f"Skipping stages: {' → '.join(skipped_stages)}")
            logger.info("=" * 60)

            for skipped_stage in skipped_stages:
                if skipped_stage in optional_skips:
                    skip_optional(stage_name=skipped_stage)
                    continue
                stage_config = stage_map[skipped_stage]
                record = stage_state.get(skipped_stage, {})
                discovered = discovered_outputs[skipped_stage]
                if record.get("invalid"):
                    logger.warning(
                        f"The outputs of skipped stage '{skipped_stage}' are out "
                        "of date: it or a stage it depends on ran again without "
                        "it completing since."
                    )

                if discovered:
                    resolved_outputs[skipped_stage] = discovered
                    logger.info(
                        f"Discovered outputs from '{skipped_stage}': "
                        f"{list(discovered.keys())}"
                    )
                else:
                    logger.warning(
                        f"No outputs found for skipped stage '{skipped_stage}'. "
                        f"This may cause errors if later stages depend on it."
                    )

                stages_info.append(
                    {
                        "name": skipped_stage,
                        "cli": stage_config.get("cli"),
                        "duration": timing_cache.get(skipped_stage),
                        "success": True,
                        "outputs": resolved_outputs.get(skipped_stage, {}),
                        "skipped": "restart",
                    }
                )
                note_rules(
                    stage_name=skipped_stage, qc=write_qc(record=stages_info[-1])
                )

        execution_order = rerun + execution_order[start_idx:]
        logger.info(f"Executing stages: {' → '.join(execution_order)}")
        logger.info("")

    # The user mask replaces the DWI mask stages after the --start block, so
    # that it wins over their outputs found on disk too.
    user_mask_stages = set()
    user_mask = io_config.get("mask")
    if user_mask:
        _check_user_mask_grid(mask_file=user_mask, io_config=io_config)
        read_refs = set().union(*(_stage_references(stage=s) for s in pipeline_stages))
        for sname in sorted(_reads_the_dwi(pipeline_stages=pipeline_stages)):
            try:
                stage_outputs = introspect_workflow_outputs(stage_map[sname]["cli"])
            except Exception:
                continue
            if "out_mask" not in stage_outputs:
                continue
            user_mask_stages.add(sname)
            if sname not in execution_order:  # skipped by --start: data on disk
                resolved_outputs[sname] = _user_mask_outputs(
                    mask_file=user_mask,
                    stage_name=sname,
                    stage_config=stage_map[sname],
                    resolved_outputs=resolved_outputs,
                    io_config=io_config,
                    masked=f"{sname}.out_masked" in read_refs,
                )
            logger.info(
                f"Skipping stage '{sname}' — using user-provided mask: {user_mask}"
            )

    executed = set()

    for stage_name in execution_order:
        stage_config = stage_map[stage_name]
        stage_start = time.perf_counter()

        if stage_name in optional_skips:
            skip_optional(stage_name=stage_name)
            continue

        origins = blocking_origins(
            upstreams=dependencies.get(stage_name, set()) | gates.get(stage_name, set())
        )
        if origins:
            block(stage_name=stage_name, origin=origins[0])
            continue

        if stage_name in user_mask_stages:
            # the data of the stage exists only now, e.g. a resliced DWI
            resolved_outputs[stage_name] = _user_mask_outputs(
                mask_file=user_mask,
                stage_name=stage_name,
                stage_config=stage_config,
                resolved_outputs=resolved_outputs,
                io_config=io_config,
                masked=f"{stage_name}.out_masked" in read_refs,
            )
            stages_info.append(
                {
                    "name": stage_name,
                    "cli": stage_config.get("cli"),
                    "duration": 0.0,
                    "success": True,
                    "outputs": resolved_outputs[stage_name],
                    "skipped": "user_mask",
                }
            )
            note_rules(stage_name=stage_name, qc=write_qc(record=stages_info[-1]))
            continue

        params_fingerprint = _stage_params_fingerprint(
            stage_config=stage_config,
            resolved_outputs=resolved_outputs,
            io_config=io_config,
            known_stages=stage_names,
        )
        rerun_upstream = sorted(dependencies.get(stage_name, set()) & executed)
        previous = stage_state.get(stage_name, {})
        params_changed = params_fingerprint is None or (
            "params" in previous and previous["params"] != params_fingerprint
        )
        invalid = bool(previous.get("invalid"))

        if stage_name == start:
            logger.info(f"Stage '{stage_name}' runs again: execution starts there.")
        elif not force and not rerun_upstream and not params_changed and not invalid:
            already_done = discover_stage_outputs(
                stage_name=stage_name,
                stage_config=stage_config,
                io_config=io_config,
                record=previous,
            )
            if "outputs" in previous:
                expected = set(previous["outputs"])
            else:
                try:
                    expected = introspect_workflow_outputs(stage_config.get("cli", ""))
                except Exception:
                    expected = set()
            if already_done and expected and already_done.keys() >= expected:
                resolved_outputs[stage_name] = already_done
                stages_info.append(
                    {
                        "name": stage_name,
                        "cli": stage_config.get("cli"),
                        "duration": timing_cache.get(stage_name),
                        "success": True,
                        "outputs": already_done,
                        "skipped": "restart",
                    }
                )
                logger.info(f"Stage '{stage_name}' outputs already exist, skipping.")
                note_rules(stage_name=stage_name, qc=write_qc(record=stages_info[-1]))
                continue
        elif not force and rerun_upstream:
            logger.info(
                f"Stage '{stage_name}' runs again: its input stage(s) "
                f"{', '.join(rerun_upstream)} ran in this invocation."
            )
        elif not force and invalid and not params_changed:
            logger.info(
                f"Stage '{stage_name}' runs again: its outputs are out of date, "
                "it or a stage it depends on ran again without it completing."
            )
        elif not force and params_fingerprint is not None:
            logger.info(
                f"Stage '{stage_name}' runs again: its parameters changed since "
                "its outputs were written."
            )

        # Until this stage completes, neither its outputs nor those of the
        # stages fed by them match their inputs, whatever stops the run.
        for name in {stage_name} | _downstream_stages(
            stage_name=stage_name, dependencies=dependencies
        ):
            stage_state[name] = {**stage_state.get(name, {}), "invalid": True}
        _save_stage_state(out_dir=out_dir, stage_state=stage_state)

        try:
            # The decision to run was taken above. Without force, a workflow
            # finding any of its outputs on disk would silently do nothing.
            outputs = execute_pipeline_stage(
                stage_name=stage_name,
                stage_config=stage_config,
                resolved_outputs=resolved_outputs,
                io_config=io_config,
                force=True,
                known_stages=stage_names,
            )
            resolved_outputs[stage_name] = outputs
            executed.add(stage_name)
            if params_fingerprint is not None:
                stage_state[stage_name] = {
                    "params": params_fingerprint,
                    "outputs": _recorded_outputs(outputs=outputs, out_dir=out_dir),
                }
                _save_stage_state(out_dir=out_dir, stage_state=stage_state)

            stage_duration = time.perf_counter() - stage_start
            stages_info.append(
                {
                    "name": stage_name,
                    "cli": stage_config.get("cli"),
                    "duration": stage_duration,
                    "success": True,
                    "outputs": outputs,
                }
            )
            note_rules(stage_name=stage_name, qc=write_qc(record=stages_info[-1]))
            timing_cache[stage_name] = stage_duration
            _save_timing_cache(
                out_dir=out_dir, fingerprint=fingerprint, timing_data=timing_cache
            )

            if outputs:
                logger.debug(f"Stage '{stage_name}' outputs: {outputs}")

        except Exception as e:
            logger.error(f"Pipeline failed at stage '{stage_name}': {e!s}")
            logger.error(traceback.format_exc())
            write_qc(
                record={
                    "name": stage_name,
                    "cli": stage_config.get("cli"),
                    "duration": time.perf_counter() - stage_start,
                    "success": False,
                    "outputs": {},
                },
                error=traceback.format_exc(),
            )
            raise PipelineError(
                f"Pipeline failed at stage '{stage_name}': {e}", stage=stage_name
            ) from e

    total_time = sum(
        s["duration"] for s in stages_info if s.get("duration") is not None
    )

    logger.info("=" * 60)
    if not qc_stops:
        logger.info("Pipeline Completed Successfully!")
    elif blocked:
        logger.error(
            f"Pipeline stopped by hard QC rules at stage(s) {', '.join(qc_stops)}; "
            f"not computed: {', '.join(blocked)}"
        )
    else:
        logger.warning(
            f"Pipeline completed, but stage(s) {', '.join(qc_stops)} broke hard "
            "QC rules"
        )
    logger.info("=" * 60)

    execution_info = {
        "stages": stages_info,
        "total_time": total_time,
        "dag_visualization": dag_viz,
        "execution_order": full_execution_order,
        "optional_skips": optional_skips,
        "qc_stops": qc_stops,
        "blocked": blocked,
        "warnings": list(warnings or []),
        "report": None,
        "dry_run": False,
    }

    if report_path is None:
        report_path = os.path.join(
            io_config.get("out_dir", "."), "pipeline_report.html"
        )

    try:
        report_path = report.generate_html_report(
            config=config,
            config_file_path=config_file_path,
            execution_info=execution_info,
            output_path=report_path,
            reports_dir=reports_dir,
            run_id=run_id,
        )
        execution_info["report"] = report_path
        logger.info(f"HTML report generated: {report_path}")
        logger.info(f"Per-stage QC reports: {os.path.join(reports_dir, 'index.html')}")
        logger.info("Open them in a browser, or serve with: dipy_auto <report.html>")
    except Exception as e:
        logger.warning(f"Failed to generate HTML report: {e}")
        logger.debug(traceback.format_exc())

    return execution_info


def _raise_on_qc_stops(*, execution_info, continue_on_error, label=None):
    """Fail a run whose stages broke hard QC rules.

    Parameters
    ----------
    execution_info : dict
        Result of ``execute_semantic_pipeline``.
    continue_on_error : bool
        Whether the run computed the stages depending on a stage that broke
        a rule; it then does not fail.
    label : str, optional
        Acquisition label prefixed to the message.

    Raises
    ------
    PipelineError
        If a stage broke a hard QC rule and ``continue_on_error`` is False.
    """
    stops = execution_info["qc_stops"]
    if not stops or continue_on_error:
        return
    first = next(iter(stops))
    blocked = execution_info["blocked"]
    raise PipelineError(
        f"{label + ': ' if label else ''}stage(s) {', '.join(stops)} broke hard "
        "QC rules"
        + (f"; not computed: {', '.join(blocked)}" if blocked else "")
        + ". Open the report to check them, or rerun with --continue_on_error.",
        stage=first,
    )


_ANALYSIS_LEVELS = ("participant", "group")

_BIDS_DERIVATIVE_MAP = {
    "out_fa": ("FA", "dwimap"),
    "out_md": ("MD", "dwimap"),
    "out_rd": ("RD", "dwimap"),
    "out_ad": ("AD", "dwimap"),
    "out_denoised": ("denoised", "dwi"),
    "out_mask": ("brain", "mask"),
    "out_tractogram": (None, "tractography"),
}


def _gradient_kind(*, path):
    """Whether a file holds b-values or b-vectors, from its name.

    Parameters
    ----------
    path : Path
        File path.

    Returns
    -------
    str or None
        ``"bvals"``, ``"bvecs"`` or None. Besides the ``.bval(s)`` and
        ``.bvec(s)`` extensions, names without extension or with ``.txt``
        ending in ``bval(s)`` or ``bvec(s)`` count, such as the ``bval`` of
        TractoFlow or the ``bvals`` of HCP.
    """
    suffix = path.suffix.lower()
    for kind in ("bval", "bvec"):
        names = (kind, f"{kind}s")
        if suffix.lstrip(".") in names:
            return f"{kind}s"
        if suffix in ("", ".txt") and path.stem.lower().endswith(names):
            return f"{kind}s"
    return None


def _classify_inputs(*, input_files, bids_mode):
    """Sort the positional arguments of ``dipy_auto`` by kind.

    Recognised by extension: ``.toml`` configurations, DWI NIfTI files,
    b-value and b-vector files (also ``bval(s)`` and ``bvec(s)`` names
    without extension) and HTML reports. A directory holding a
    ``dataset_description.json`` or a ``sub-*`` entry is a BIDS dataset
    root; in BIDS mode a second directory is the output directory and the
    literal ``participant`` or ``group`` is the analysis level.

    Parameters
    ----------
    input_files : sequence of str
        Positional arguments as given on the command line.
    bids_mode : bool
        Whether ``--bids`` was passed, which enables the BIDS-App style
        positional arguments.

    Returns
    -------
    dict
        Keys ``config_file``, ``dwi``, ``bvals``, ``bvecs``, ``report``,
        ``bids_dir``, ``output_dir`` and ``analysis_level``.
    """
    found = {
        "config_file": None,
        "dwi": None,
        "bvals": None,
        "bvecs": None,
        "report": None,
        "bids_dir": None,
        "output_dir": None,
        "analysis_level": None,
    }

    for entry in input_files:
        path = Path(entry)
        name_lower = path.name.lower()
        full_suffix = "".join(path.suffixes).lower()

        if re.match(r".*report.*\.html$", name_lower):
            found["report"] = found["report"] or entry
        elif full_suffix == ".toml":
            found["config_file"] = entry
        elif full_suffix in (".nii.gz", ".nii"):
            found["dwi"] = entry
        elif _gradient_kind(path=path) == "bvals":
            found["bvals"] = entry
        elif _gradient_kind(path=path) == "bvecs":
            found["bvecs"] = entry
        elif name_lower in _ANALYSIS_LEVELS and not path.exists():
            found["analysis_level"] = name_lower
        elif found["bids_dir"] is None and looks_like_dataset(path=entry):
            found["bids_dir"] = entry
        elif bids_mode and found["output_dir"] is None:
            found["output_dir"] = entry
        else:
            logger.warning(f"Unrecognized file type, ignoring: {entry}")

    return found


def _fill_io_section(*, config, overrides, out_dir, out_report, reset_keys=()):
    """Apply input overrides to the ``[io]`` section of a configuration.

    Parameters
    ----------
    config : dict
        Pipeline configuration, modified in place.
    overrides : dict
        Values to write into the ``[io]`` section. Empty values are
        ignored, so a configuration file keeps its own paths, except for
        the keys of ``reset_keys``.
    out_dir : str
        Output directory of the run.
    out_report : str
        Name of the report file inside ``out_dir``.
    reset_keys : collection of str, optional
        Keys of ``overrides`` that describe one acquisition, such as its T1
        image or session in a BIDS batch. They are always written, an empty
        value clearing what the configuration holds, so that an acquisition
        never inherits the inputs of another.

    Returns
    -------
    dict
        The ``[io]`` section, with an absolute ``out_dir`` that exists.
    """
    config.setdefault("io", {})
    io_config = config["io"]

    for key, value in overrides.items():
        if value in (None, "") and key in reset_keys:
            existing = io_config.get(key, "")
            if existing not in (None, ""):
                logger.warning(f"Clearing {key}: {existing} (none for this run)")
            io_config[key] = ""
            continue
        if value in (None, ""):
            continue
        existing = io_config.get(key, "")
        if existing and existing != value:
            logger.warning(f"Overriding {key}: {existing} → {value}")
        io_config[key] = value

    io_config["out_dir"] = os.path.abspath(out_dir or io_config.get("out_dir", "."))
    io_config["out_report"] = os.path.join(io_config["out_dir"], out_report)
    os.makedirs(io_config["out_dir"], exist_ok=True)

    return io_config


def _fill_phase_encoding(*, io_config):
    """Find the phase encoding of the diffusion file when ``pe_dir`` has no value.

    The eddy-current and distortion corrections work along the
    phase-encoding axis. It is looked up as ``dipy_correct_sucor`` does: in
    the JSON sidecar of the diffusion file, then in the sidecar of the image
    with the opposite phase encoding, if given, and in the NIfTI headers.
    Found nowhere, it is assumed to be 'j', the axis of most axial
    acquisitions, as QSIPrep does for TORTOISE.

    Parameters
    ----------
    io_config : dict
        Values of the ``[io]`` section, modified in place.

    Returns
    -------
    str or None
        Warning for the report when the axis is assumed, else None.
    """
    if io_config.get("pe_dir"):
        return None
    opposite = io_config.get("dwi_opp_phase")
    dwi = Path(str(io_config.get("dwi", "")))
    metadata = sidecar_metadata(nifti_path=dwi)
    pe_dir = metadata.get("PhaseEncodingDirection") or metadata.get("PhaseEncodingAxis")
    source = "the JSON sidecar of the DWI"
    if not pe_dir:
        try:
            axis, source = resolve_phase_encoding_axis(
                pe_axis=None,
                pe_direction=None,
                nifti_paths=(dwi, opposite) if opposite else (dwi,),
            )
            pe_dir = "ijk"[axis]
        except (OSError, ValueError) as e:
            logger.debug(f"Phase encoding not found: {e}")
    if pe_dir:
        io_config["pe_dir"] = pe_dir
        logger.info(f"Phase encoding '{pe_dir}', from {source}")
        return None
    io_config["pe_dir"] = "j"
    warning = (
        "The phase-encoding axis of the DWI is unknown: it is not in its JSON "
        "sidecar or NIfTI header, nor set with pe_dir in the [io] section. "
        "Axis 'j' (anterior-posterior, as in most axial acquisitions) is "
        "assumed for the eddy-current and susceptibility distortion "
        "corrections. If the data were acquired along another axis, set "
        "pe_dir and run again."
    )
    logger.warning(warning)
    return warning


def _write_pipeline_config(*, config, out_dir, timestamp, pipeline_name):
    """Write the configuration a run is about to execute.

    Parameters
    ----------
    config : dict
        Pipeline configuration.
    out_dir : str
        Directory to write into.
    timestamp : str
        Timestamp prefixed to the file name.
    pipeline_name : str
        Pipeline name used in the file name.

    Returns
    -------
    str
        Absolute path of the written configuration.
    """
    config_file = os.path.join(out_dir, f"{timestamp}_{pipeline_name}_pipeline.toml")

    with open(config_file, "w", encoding="utf-8") as f:
        f.write(_format_config_with_rules(config=config))

    logger.info(f"Configuration saved to: {config_file}")
    return config_file


def _resolve_atlas_paths(*, config, io_config):
    """Download the HCP atlas when a stage needs it and no path was given.

    Parameters
    ----------
    config : dict
        Pipeline configuration.
    io_config : dict
        The ``[io]`` section, updated in place with the atlas paths.

    Raises
    ------
    PipelineError
        If the atlas is required but cannot be fetched.
    """
    needs_atlas = any(
        stage.get("cli", "") in ("dipy_slr", "dipy_recobundles")
        for stage in config.get("pipeline", [])
    )

    if not needs_atlas:
        return

    atlas_tractogram = io_config.get("atlas_tractogram", "")
    bundle_atlas_dir = io_config.get("bundle_atlas_dir", "")

    if atlas_tractogram and bundle_atlas_dir:
        return

    logger.info("Atlas required for SLR/RecoBundles but not provided.")
    logger.info("Downloading HCP 30-bundle atlas...")

    try:
        _, atlas_base = fetch_30_bundle_atlas_hcp842()
    except Exception as e:
        logger.error(f"Failed to download atlas: {e}")
        logger.error(
            "Please provide atlas paths manually using --atlas_tractogram "
            "and --bundle_atlas_dir"
        )
        raise PipelineError(f"Failed to download atlas: {e}") from e

    if not atlas_tractogram:
        io_config["atlas_tractogram"] = os.path.join(
            atlas_base, "Atlas_30_Bundles", "whole_brain", "whole_brain_MNI.trk"
        )
        logger.info(f"Atlas tractogram: {io_config['atlas_tractogram']}")

    if not bundle_atlas_dir:
        io_config["bundle_atlas_dir"] = os.path.join(
            atlas_base, "Atlas_30_Bundles", "bundles"
        )
        logger.info(f"Bundle atlas directory: {io_config['bundle_atlas_dir']}")


def _bids_run_out_dirs(*, runs, deriv_root):
    """Give each acquisition its own output directory.

    Several acquisitions of the same session share a datatype directory and
    would overwrite each other, since stage output names carry no entity.
    Those get a subdirectory named after the entities that tell them apart;
    a lone acquisition writes straight into the datatype directory.

    Parameters
    ----------
    runs : sequence of DWIRun
        Acquisitions to process.
    deriv_root : str
        Root of the derivative dataset.

    Returns
    -------
    list of str
        One output directory per acquisition, in the same order.
    """
    datatype_dirs = [derivative_path(deriv_root=deriv_root, run=run) for run in runs]
    counts = Counter(datatype_dirs)
    out_dirs = []

    for run, datatype_dir in zip(runs, datatype_dirs):
        if counts[datatype_dir] == 1:
            out_dirs.append(datatype_dir)
            continue

        extra = "_".join(
            f"{key}-{run.entities[key]}"
            for key in BIDS_ENTITY_ORDER
            if key in run.entities and key not in ("sub", "ses")
        )
        out_dirs.append(
            os.path.join(datatype_dir, extra or split_extension(filename=run.dwi)[0])
        )

    return out_dirs


def _bids_label(*, text):
    """Reduce a text to the alphanumeric characters a BIDS label allows.

    Parameters
    ----------
    text : str
        Text to reduce, such as a stage name.

    Returns
    -------
    str
        ``text`` without its non-alphanumeric characters.
    """
    return re.sub(r"[^A-Za-z0-9]", "", text)


def _write_bids_derivative_links(*, run, deriv_root, execution_info):
    """Expose headline outputs under BIDS-style names.

    A symlink (a copy where symlinks are unavailable) is created at the
    datatype level for each output of ``_BIDS_DERIVATIVE_MAP``, with a JSON
    sidecar recording its provenance. Nothing is moved, so stage
    resumption and the QC reports keep working on the original paths. When
    several stages produce the same output, such as the FA of both the DTI
    and the FORCE fits, the stage name is appended to the ``desc`` entity
    (``desc-FAdti``, ``desc-FAforce``) so that no link replaces another.

    Parameters
    ----------
    run : DWIRun
        Resolved diffusion acquisition.
    deriv_root : str
        Root of the derivative dataset.
    execution_info : dict
        Return value of :func:`execute_semantic_pipeline`.

    Returns
    -------
    list of str
        Paths of the links that were created.
    """
    datatype_dir = derivative_path(deriv_root=deriv_root, run=run)
    entities = {
        key: value
        for key, value in run.entities.items()
        if key not in ("suffix", "extension")
    }
    created = []

    linked = [
        (stage, key, os.fspath(value))
        for stage in execution_info.get("stages", [])
        for key, value in (stage.get("outputs") or {}).items()
        if key in _BIDS_DERIVATIVE_MAP
        and isinstance(value, (str, os.PathLike))
        and os.path.isfile(value)
    ]
    producers = Counter(key for _, key, _ in linked)
    stage_files = {
        os.path.realpath(value)
        for stage in execution_info.get("stages", [])
        for value in (stage.get("outputs") or {}).values()
        if isinstance(value, (str, os.PathLike)) and os.path.isfile(value)
    }

    for stage, key, path in linked:
        description, bids_suffix = _BIDS_DERIVATIVE_MAP[key]
        _, extension = split_extension(filename=path)
        stage_label = _bids_label(text=re.sub(r"_fit$", "", stage.get("name") or ""))

        if description is None:
            description = stage_label or "dipy"
        elif producers[key] > 1:
            description += stage_label

        link_entities = dict(entities)
        link_entities["desc"] = description

        name = build_entity_name(
            entities=link_entities, suffix=bids_suffix, extension=extension
        )
        link = os.path.join(datatype_dir, name)

        if os.path.realpath(link) == os.path.realpath(path):
            logger.debug(f"{path} already has its BIDS name, nothing to link")
        elif not os.path.islink(link) and os.path.realpath(link) in stage_files:
            logger.warning(
                f"Not linking {path} to {link}: that name is taken by another "
                "output of the pipeline"
            )
            continue
        else:
            try:
                if os.path.lexists(link):
                    os.unlink(link)
                os.symlink(os.path.relpath(path, datatype_dir), link)
            except OSError:
                shutil.copy2(path, link)

        sidecar = {
            "Sources": [f"bids::{Path(os.path.relpath(path, deriv_root)).as_posix()}"],
            "RawSources": [
                f"bids:raw:{Path(os.path.relpath(run.dwi, run.root)).as_posix()}"
            ],
            "GeneratedByStage": {
                "name": stage.get("name"),
                "cli": stage.get("cli"),
                "output": key,
            },
        }
        sidecar_name = f"{split_extension(filename=name)[0]}.json"
        with open(os.path.join(datatype_dir, sidecar_name), "w", encoding="utf-8") as f:
            json.dump(sidecar, f, indent=4)

        created.append(link)
        logger.info(f"BIDS derivative: {os.path.basename(link)} → {path}")

    return created


def _write_batch_summary(*, results, deriv_root, timestamp, pipeline_name, bids_dir):
    """Write the JSON and HTML summaries of a BIDS batch.

    Parameters
    ----------
    results : list of dict
        One record per processed acquisition.
    deriv_root : str
        Root of the derivative dataset.
    timestamp : str
        Timestamp shared by every artifact of the batch.
    pipeline_name : str
        Name of the pipeline that was run.
    bids_dir : str
        Root of the source BIDS dataset.

    Returns
    -------
    json_path : str
        Path of the JSON summary.
    html_path : str or None
        Path of the HTML summary, None when it could not be generated.
    """
    json_path = os.path.join(deriv_root, f"{timestamp}_batch_summary.json")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "pipeline": pipeline_name,
                "bids_dir": bids_dir,
                "deriv_root": deriv_root,
                "timestamp": timestamp,
                "runs": results,
            },
            f,
            indent=4,
        )

    logger.info(f"Batch summary: {json_path}")
    html_path = os.path.join(deriv_root, f"{timestamp}_batch_summary.html")

    try:
        report.generate_batch_report(
            results=results,
            output_path=html_path,
            pipeline_name=pipeline_name,
            bids_dir=bids_dir,
        )
        logger.info(f"Batch report: {html_path}")
    except Exception as e:
        logger.warning(f"Failed to generate the batch report: {e}")
        logger.debug(traceback.format_exc())
        html_path = None

    return json_path, html_path


_NON_PATH_IO_KEYS = frozenset(
    {
        "pe_dir",
        "total_readout_time",
        "effective_echo_spacing",
        "echo_time",
        "repetition_time",
        "subject",
        "session",
        "entities",
        "out_report",
    }
)


def _validate_io_refs(*, config, io_config):
    """Check that every ``${io.x}`` reference of a pipeline resolves to a file.

    Keys listed in ``_NON_PATH_IO_KEYS`` hold scalar metadata rather than
    paths and are never checked against the filesystem, nor are values that
    are not strings, such as numbers given to stage parameters. An empty
    entry used only by optional stages is not an error: those stages are
    skipped.

    Parameters
    ----------
    config : dict
        Full pipeline configuration.
    io_config : dict
        Values of the ``[io]`` section.

    Returns
    -------
    missing : list of tuple
        ``(reference, key)`` pairs whose ``[io]`` entry is absent or empty.
    invalid : list of tuple
        ``(reference, path)`` pairs whose ``[io]`` entry does not exist.
    """
    required_refs = set()
    optional_refs = set()

    for stage in config.get("pipeline", []):
        for ref in _stage_references(stage=stage):
            if not ref.startswith("io."):
                continue
            io_key = ref.split(".", 1)[1]
            if io_key.startswith("out_") or io_key in _NON_PATH_IO_KEYS:
                continue
            if stage.get("optional", False):
                optional_refs.add((ref, io_key))
            else:
                required_refs.add((ref, io_key))

    missing = []
    invalid = []

    for ref, io_key in sorted(required_refs | optional_refs):
        value = io_config.get(io_key, "")
        if value is not None and not isinstance(value, (str, os.PathLike)):
            continue  # a number or a list, e.g. a parameter value, is no path
        path = str(value or "")
        if not path.strip():
            if (ref, io_key) in required_refs:
                missing.append((ref, io_key))
        elif not os.path.exists(path):
            invalid.append((ref, path))

    return missing, invalid


def _log_io_validation_errors(*, missing, invalid, label=None):
    """Report the outcome of :func:`_validate_io_refs` to the log.

    Parameters
    ----------
    missing : list of tuple
        ``(reference, key)`` pairs with no value in the ``[io]`` section.
    invalid : list of tuple
        ``(reference, path)`` pairs pointing at a missing file.
    label : str, optional
        Dataset entry the errors belong to, prefixed to the header when
        several entries are processed in one run.
    """
    header = (
        "Input Validation Failed"
        if label is None
        else (f"Input Validation Failed for {label}")
    )
    logger.error("=" * 70)
    logger.error(header)
    logger.error("=" * 70)

    if missing:
        logger.error("✗ Missing input file definitions in [io] section:")
        for ref, io_key in missing:
            logger.error(f"  • {io_key} (required by ${{{ref}}})")

        logger.error("Please provide input files using one of these methods:")
        logger.error("  1. Edit the config file and set paths in the [io] section")
        logger.error("  2. Pass them as positional arguments, for instance:")
        logger.error("     dipy_auto dwi.nii.gz dwi.bval dwi.bvec")
        logger.error("  3. Run over a BIDS dataset: dipy_auto <bids_dir> --bids")

    if invalid:
        logger.error("✗ Input files do not exist:")
        for ref, path in invalid:
            logger.error(f"  • {path} (from ${{{ref}}})")

    logger.error("=" * 70)


def _validate_mask_file(*, mask_file):
    """Validate that a mask file is binary and holds brain voxels.

    A mask covering less than 25 % of the volume only draws a warning: a
    tight brain mask on a large field of view legitimately covers less.

    Parameters
    ----------
    mask_file : str
        Path to the NIfTI mask file.

    Raises
    ------
    PipelineError
        If the file cannot be loaded, is not binary, or is empty.
    """
    try:
        data = load_nifti_data(mask_file)
    except Exception as e:
        raise PipelineError(f"Cannot load mask file '{mask_file}': {e}") from e

    unique_vals = np.unique(data)
    non_zero = unique_vals[unique_vals != 0]
    if len(non_zero) > 1:
        raise PipelineError(
            f"Mask '{mask_file}' is not binary: "
            f"found {len(unique_vals)} unique values ({unique_vals[:8]}...)."
        )

    coverage = float((data > 0).sum()) / data.size
    if coverage == 0:
        raise PipelineError(f"Mask '{mask_file}' is empty: no voxel is non-zero.")
    if coverage < 0.25:
        logger.warning(
            f"Mask '{mask_file}' covers only {coverage:.1%} of the volume; "
            "check that it is not cropping the brain."
        )

    logger.info(f"✓ Mask validated: binary, {coverage:.1%} coverage — {mask_file}")


# =============================================================================
# AutoFlow Workflow
# =============================================================================
_MAX_REQUEST_BYTES = 1 << 20


class _ReportHandler(http.server.SimpleHTTPRequestHandler):
    """Serve a report and launch Skyline on the files it lists.

    The pages of a pipeline report, and the page the server was started for,
    are served with a ``<meta name="dipy-qc-token">`` tag holding the server
    token, which their buttons send back with the files to open in a
    ``POST /qc-open`` request. A launch requires that token and an ``Origin``
    that is this server, so that no other web page can trigger one. Every
    other response is sent with ``Content-Security-Policy: sandbox
    allow-scripts`` and ``X-Content-Type-Options: nosniff``, so that an HTML
    or SVG file planted in the served folder runs without the origin of the
    report and cannot read the token from its pages; the pages with the token
    cannot be framed. Whoever can write to the folder, or to its ``reports``
    folders, can still make a page that gets the token.
    The request names the files by their
    :func:`~dipy.workflows.report.skyline_key`, and only files Skyline can
    display under the served directory are known. The response body is the
    message the page shows when the launch fails. Anything else is served
    statically.

    Parameters
    ----------
    *args
        Positional arguments of :class:`http.server.SimpleHTTPRequestHandler`.
    token : str, optional
        Secret a launch request must carry. Without it, every launch request
        is refused.
    launcher : list of str, optional
        Command prefix that opens files in Skyline; the file paths are appended.
        When None, the serving interpreter is used and a launch is refused with
        a 404 when its viewer packages are missing. A custom launcher may run
        another environment, so it is not checked.
    entry : str or Path, optional
        Page the server was started for, which is served with the token like
        the pages of a pipeline report. Without it, only those pages are.
    **kwargs
        Keyword arguments of :class:`http.server.SimpleHTTPRequestHandler`.
    """

    timeout = 10

    def __init__(self, *args, token=None, launcher=None, entry=None, **kwargs):
        # The base class handles the request from its constructor.
        self.token = token
        self.launcher = launcher
        self.entry = None if entry is None else Path(entry).resolve()
        self._sends_token = False
        super().__init__(*args, **kwargs)

    def _carries_token(self, page):
        """Tell whether a page is served with the token.

        Parameters
        ----------
        page : str
            File of an HTML page under the served directory.

        Returns
        -------
        bool
            True for the page the server was started for and for the pages a
            pipeline report writes under ``reports/``. Any other HTML file, for
            instance one planted in the folder, is served without the token.
        """
        if not page.endswith((".html", ".htm")):
            return False
        page = Path(page).resolve()
        return page == self.entry or report.is_report_page(
            root=self.directory, page=page
        )

    def _host_is_local(self):
        """Refuse the request, and return False, unless it was sent to this server.

        A web page whose DNS name was rebound to this machine sends its own
        name in ``Host``; answering it would let that page read the report.
        Any port is accepted, so that a forwarded port still works.
        """
        try:
            hostname = urllib.parse.urlsplit(
                f"//{self.headers.get('Host', '')}"
            ).hostname
        except ValueError:
            hostname = None
        if hostname in ("127.0.0.1", "localhost"):
            return True
        self.send_error(403, "This request does not come from a page of this report.")
        return False

    def _origin_is_local(self):
        """Refuse the request, and return False, if a foreign page sent it.

        Browsers name the page that sends a ``POST`` in ``Origin``, which has
        to be the address the request went to; a page in a sandbox sends
        ``null``. A request without it does not come from a page and still
        has to carry the token.
        """
        origin = self.headers.get("Origin")
        if origin is None or origin == f"http://{self.headers.get('Host')}":
            return True
        self.send_error(403, "This request does not come from a page of this report.")
        return False

    def end_headers(self):
        """Finish the headers, restricting every response.

        A response that carries no token is sandboxed; one that does cannot be
        framed by another page.
        """
        self.send_header("X-Content-Type-Options", "nosniff")
        if self._sends_token:
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        else:
            self.send_header("Content-Security-Policy", "sandbox allow-scripts")
        super().end_headers()

    def do_HEAD(self):
        if self._host_is_local():
            super().do_HEAD()

    def do_GET(self):
        if not self._host_is_local():
            return
        if urllib.parse.urlparse(self.path).path == "/qc-open":
            self._reply(405, "Skyline is launched with a POST request.")
            return

        page = self.translate_path(self.path)
        if os.path.isdir(page) and self.path.split("?", 1)[0].endswith("/"):
            page = os.path.join(page, "index.html")
        if self.token and os.path.isfile(page) and self._carries_token(page):
            self._send_page(page=page)
        else:
            super().do_GET()

    def do_POST(self):
        if not (self._host_is_local() and self._origin_is_local()):
            return
        if urllib.parse.urlparse(self.path).path != "/qc-open":
            self._reply(404, "Not found.")
            return

        try:
            length = max(
                0, min(int(self.headers.get("Content-Length") or 0), _MAX_REQUEST_BYTES)
            )
        except ValueError:
            length = 0
        fields = urllib.parse.parse_qs(
            self.rfile.read(length).decode("utf-8", errors="replace")
        )
        token = fields.get("token", [""])[0].encode()
        targets = list(dict.fromkeys(fields.get("path", [])))

        if not self.token or not hmac.compare_digest(token, self.token.encode()):
            self._reply(403, "This request does not come from a page of this report.")
            return
        if not targets:
            self._reply(400, "No file to open.")
            return
        if len(targets) > MAX_FILES:
            self._reply(400, f"At most {MAX_FILES} files can be opened at once.")
            return

        # A lookup, so that no file path is ever built from the request.
        served = report.skyline_files(root=self.directory)
        unknown = next((target for target in targets if target not in served), None)
        if unknown is not None:
            self._reply(403, f"'{unknown}' is not a file served by this report.")
        elif self.launcher is None and (missing := missing_viz_requirements()):
            self._reply(
                404,
                "Skyline needs packages that are not installed: "
                f'{", ".join(missing)}. Run "dipy_skyline --setup" in the '
                "environment serving this report.",
            )
        else:
            paths = [served[target] for target in targets]
            open_in_skyline(paths, launcher=self.launcher)
            if len(paths) == 1:
                self._reply(200, f"Skyline launched on {paths[0].name}.")
            else:
                self._reply(200, f"Skyline launched on {len(paths)} files.")

    def _send_page(self, *, page):
        with open(page, "rb") as f:
            body = f.read()
        meta = f'<meta name="dipy-qc-token" content="{self.token}">'.encode()
        body, found = re.subn(
            rb"<head(\s[^>]*)?>",
            lambda m: m.group(0) + meta,
            body,
            count=1,
            flags=re.IGNORECASE,
        )
        if not found:
            body = meta + body
        self._sends_token = True
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _reply(self, code, message):
        body = message.encode()
        self.send_response(code)
        if code == 405:
            self.send_header("Allow", "POST")
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _ReportServer(http.server.ThreadingHTTPServer):
    """Threaded HTTP server that refuses to share its port.

    On Windows, ``SO_REUSEADDR``, which ``HTTPServer`` sets, lets another
    process bind the same port and receive the requests, token included.
    Dropping it is not enough there, since a process that sets it can still
    take the port, so ``SO_EXCLUSIVEADDRUSE`` is set before binding.
    """

    allow_reuse_address = False

    def server_bind(self):
        """Bind the socket, exclusively on Windows."""
        exclusive_address_use(self.socket)
        super().server_bind()


def _serve_html_report(*, report_path):
    """Serve an HTML pipeline report via a local HTTP server and open it.

    The server is rooted at the pipeline output directory, so that a stage
    page under ``reports/`` can still reach the outputs it links to. It opens
    the default browser and blocks until the user presses Ctrl+C.

    Parameters
    ----------
    report_path : str or Path
        Path to the HTML report file (e.g., ``pipeline_report.html``).
    """
    report_path = Path(report_path).resolve()
    root = report.served_root(page_dir=report_path.parent)
    report_dir = str(root)
    report_name = str(report_path.relative_to(root))

    handler = partial(
        _ReportHandler,
        directory=report_dir,
        token=secrets.token_urlsafe(32),
        entry=report_path,
    )
    host = "127.0.0.1"
    port = 8000
    while True:
        try:
            httpd = _ReportServer((host, port), handler)
            break
        except OSError:
            port += 1

    url = f"http://localhost:{port}/{report_name}"
    logger.info(f"Serving report at: {url}")
    logger.info("Press Ctrl+C to stop the server.")
    webbrowser.open(url)
    with httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            logger.info("Server stopped.")


# =============================================================================
# AutoFlow Workflow
# =============================================================================
# TODO:
# - Done: handle maskfile, check binary, % of white voxels.
# - Add opposite phase encoding (AP/PA)
# - Done: handle incorrect --start name.
# - Done: Create dipy_brain_mask workflow and add to pipelines
#   (SynthSeg, median_otsu, PUMBA, EVAC+)
# - Done: Create dipy_denoise and use it in the pipelines
# - dipy cluster qbx


class AutoFlow(Workflow):
    """Automatic pipeline execution workflow with semantic DAG-based wiring.

    This workflow supports:
    - Semantic pipeline specification via [[pipeline]] TOML sections
    - Automatic DAG construction and topological execution
    - Interactive mode for dynamic pipeline construction
    - Predefined pipeline templates
    - Dry-run mode for testing configurations

    Its input files are optional on the command line, so that
    ``dipy_auto --list_pipelines`` works on its own; ``run`` reports missing
    inputs itself.
    """

    inputs_are_optional = True

    @classmethod
    def get_short_name(cls):
        """Return short name for the workflow.

        Returns
        -------
        str
            Short name 'auto'.
        """
        return "auto"

    def run(
        self,
        input_files,
        t1_file=None,
        mask_file=None,
        dwi_opp_phase_file=None,
        bids=False,
        bids_folder=None,
        participant_label=None,
        session_label=None,
        acquisition_label=None,
        run_label=None,
        stop_on_error=False,
        continue_on_error=False,
        atlas_tractogram=None,
        bundle_atlas_dir=None,
        interactive_mode=False,
        pipeline_type=None,
        start=None,
        dry_run=False,
        list_pipelines=False,
        register_skyline=False,
        out_dir="",
        out_report="reports.toml",
    ):
        """Run diffusion pipelines based on configuration files.

        Parameters
        ----------
        input_files : variable str
            Input files passed to the pipeline. File types are detected
            automatically from their extensions (case-insensitive):

            - ``.toml`` — pipeline configuration file.
            - ``.nii`` / ``.nii.gz`` — DWI NIfTI file.
            - ``.bval`` / ``.bvals`` — b-values file.
            - ``.bvec`` / ``.bvecs`` — b-vectors file.
            - ``*report*.html`` — HTML report; all other inputs are ignored
              and the report is served via a local HTTP server.

            With ``--bids``, the arguments follow the BIDS-App convention
            instead: ``dipy_auto <bids_dir> [<output_dir>] [participant]``.
        t1_file : str, optional
            Path to the T1 file. Resolved from the dataset with ``--bids``.
        mask_file : str, optional
            Path to the brain mask file.
        dwi_opp_phase_file : str, optional
            Path to the opposite phase DWI file (for phase correction).
            Resolved from the fieldmaps of the dataset with ``--bids``.
        bids : bool, optional
            Treat the inputs as a BIDS dataset and run the pipeline on every
            diffusion acquisition it contains, writing BIDS derivatives.
        bids_folder : str, optional
            Path to the BIDS dataset root, as an alternative to passing it
            positionally. Requires ``--bids``.
        participant_label : variable str, optional
            Subject labels to process, with or without the ``sub-`` prefix.
            All subjects are processed when omitted.
        session_label : variable str, optional
            Session labels to process, with or without the ``ses-`` prefix.
        acquisition_label : variable str, optional
            ``acq-`` labels to process.
        run_label : variable str, optional
            ``run-`` labels to process.
        stop_on_error : bool, optional
            Stop a BIDS batch at the first acquisition that fails instead of
            reporting it and carrying on.
        continue_on_error : bool, optional
            Compute the stages that depend on a stage breaking a hard QC
            rule (the ``[qc_rules]`` of the configuration). Without it,
            they are marked as not computed and the run exits with an error.
        atlas_tractogram : str, optional
            Path to atlas tractogram for registration (dipy_slr).
            If not provided and dipy_slr is in the pipeline, will auto-download
            HCP 30-bundle atlas.
        bundle_atlas_dir : str, optional
            Path to bundle atlas directory for segmentation (dipy_recobundles).
            If not provided and dipy_recobundles is in the pipeline,
            will auto-download HCP 30-bundle atlas.
        interactive_mode : bool, optional
            Enable interactive mode for pipeline customization.
        pipeline_type : str, optional
            Predefined pipeline type: 'preprocessing', 'dti_only',
            'tractography' or 'full'. Use --list-pipelines to see all available
            pipelines.
        start : str, optional
            Stage name to start execution from. Earlier stages will be skipped,
            but their outputs must exist on disk. Use this to resume a failed
            pipeline or re-run later stages with different parameters.
        dry_run : bool, optional
            Show execution plan without running commands.
        list_pipelines : bool, optional
            List all available predefined pipelines and exit.
        register_skyline : bool, optional
            Register Skyline as a desktop application of the user, so that the
            *Open in Skyline* buttons of the reports work, unless a working
            registration of any environment exists. Skipped on Linux without a
            graphical session.
        out_dir : str, optional
            Output directory. When omitted, the ``out_dir`` of the ``[io]``
            section of the configuration, or the current directory. With
            ``--bids``, the root of the derivative dataset, defaulting to
            ``<bids_dir>/derivatives/dipy``.
        out_report : str, optional
            Path to the report file.
        """
        if list_pipelines:
            current_log_level = logger.getEffectiveLevel()
            logger.info(
                templates.list_pipelines_with_descriptions(log_level=current_log_level)
            )
            return

        if not input_files:
            logger.error(
                "No input given. Pass a configuration file and the DWI, b-value "
                "and b-vector files, a BIDS dataset, or an HTML report "
                "(see dipy_auto --help). To see the available pipelines: "
                "dipy_auto --list_pipelines"
            )
            sys.exit(2)

        inputs = _classify_inputs(input_files=input_files, bids_mode=bids)

        if register_skyline:
            ensure_app_registered()

        if inputs["report"]:
            logger.info(
                f"HTML report detected: {inputs['report']}. "
                "Ignoring all other inputs and opening report."
            )
            _serve_html_report(report_path=inputs["report"])
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        bids_dir = bids_folder or inputs["bids_dir"]

        if bids_dir and not bids:
            logger.error("=" * 70)
            logger.error(
                f"BIDS dataset detected at {bids_dir} but --bids was not given"
            )
            logger.error("=" * 70)
            logger.error("Re-run in BIDS mode:")
            logger.error(f"  dipy_auto {bids_dir} <output_dir> participant --bids")
            logger.error(
                "Optional filters: --participant_label 01 02 --session_label 1 "
                "--acquisition_label b1000 --run_label 1"
            )
            logger.error("=" * 70)
            sys.exit(1)

        if bids:
            if not bids_dir:
                logger.error(
                    "--bids requires a BIDS dataset directory: "
                    "dipy_auto <bids_dir> [<output_dir>] participant --bids"
                )
                sys.exit(1)

            if inputs["analysis_level"] == "group":
                logger.error(
                    "Group level analysis is not implemented. Use the "
                    "'participant' analysis level."
                )
                sys.exit(1)

            conflicting = {
                "DWI file": inputs["dwi"],
                "b-values file": inputs["bvals"],
                "b-vectors file": inputs["bvecs"],
                "--t1_file": t1_file,
                "--mask_file": mask_file,
                "--dwi_opp_phase_file": dwi_opp_phase_file,
            }
            conflicting = {k: v for k, v in conflicting.items() if v}

            if conflicting:
                logger.error(
                    "Single subject inputs cannot be combined with --bids; "
                    "they are resolved from the dataset instead:"
                )
                for name, value in conflicting.items():
                    logger.error(f"  • {name}: {value}")
                sys.exit(1)

            if interactive_mode:
                logger.error("--interactive_mode is not supported with --bids")
                sys.exit(1)

            deriv_root = (
                inputs["output_dir"]
                or out_dir
                or os.path.join(bids_dir, "derivatives", "dipy")
            )

            return self._run_bids_batch(
                bids_dir=os.path.abspath(bids_dir),
                deriv_root=os.path.abspath(deriv_root),
                config_file=inputs["config_file"],
                pipeline_type=pipeline_type,
                participant_label=participant_label,
                session_label=session_label,
                acquisition_label=acquisition_label,
                run_label=run_label,
                atlas_tractogram=atlas_tractogram,
                bundle_atlas_dir=bundle_atlas_dir,
                start=start,
                dry_run=dry_run,
                stop_on_error=stop_on_error,
                continue_on_error=continue_on_error,
                out_report=out_report,
                timestamp=timestamp,
            )

        return self._run_single(
            config_file=inputs["config_file"],
            dwi_file=inputs["dwi"],
            bvals_file=inputs["bvals"],
            bvecs_file=inputs["bvecs"],
            t1_file=t1_file,
            mask_file=mask_file,
            dwi_opp_phase_file=dwi_opp_phase_file,
            atlas_tractogram=atlas_tractogram,
            bundle_atlas_dir=bundle_atlas_dir,
            interactive_mode=interactive_mode,
            pipeline_type=pipeline_type,
            start=start,
            dry_run=dry_run,
            out_dir=os.path.abspath(out_dir) if out_dir else "",
            out_report=out_report,
            timestamp=timestamp,
            continue_on_error=continue_on_error,
        )

    def _load_pipeline_config(
        self, *, config_file, pipeline_type, interactive_mode=False, bvals_file=None
    ):
        """Load the pipeline configuration from a file or a template.

        Parameters
        ----------
        config_file : str or None
            Path to a TOML configuration. When None, a predefined template
            is used.
        pipeline_type : str or None
            Name of the predefined pipeline. None selects ``full``.
        interactive_mode : bool, optional
            Build the pipeline interactively instead of using a template.
        bvals_file : str, optional
            b-values file analysed by the interactive builder.

        Returns
        -------
        config : dict
            Parsed configuration.
        pipeline_name : str
            Name used for the generated configuration file.
        """
        if config_file is not None:
            config_file = os.path.abspath(config_file)

            if not config_file.endswith(".toml"):
                logger.error(f"Configuration file must be TOML: {config_file}")
                sys.exit(1)

            logger.info(f"Running pipeline from {os.path.basename(config_file)}")

            try:
                with open(config_file, "rb") as f:
                    config = toml.load(f)
            except FileNotFoundError:
                logger.error(f"Configuration file not found: {config_file}")
                sys.exit(1)
            except Exception as e:
                logger.error(f"Error decoding TOML file: {e}")
                sys.exit(1)

            name = config.get("General", {}).get("name", "custom")
            return config, name

        if interactive_mode and pipeline_type:
            logger.warning("Both --interactive and --pipeline_type specified.")
            choice = input(
                "Choose: [1] Use interactive mode, [2] Use pipeline_type: "
            ).strip()
            if choice == "1":
                pipeline_type = None
            elif choice == "2":
                interactive_mode = False
            else:
                logger.error("Invalid choice. Defaulting to pipeline_type.")
                interactive_mode = False

        if interactive_mode:
            if not bvals_file or not os.path.exists(bvals_file):
                logger.error(
                    "Interactive mode requires a b-values file to analyze "
                    "data characteristics."
                )
                sys.exit(1)

            try:
                data_chars = interactive.analyze_bvals(bvals_file=bvals_file)
                interactive.print_data_summary(data_chars=data_chars)
                selected_pipeline = interactive.interactive_pipeline_selection(
                    data_chars=data_chars
                )

                if selected_pipeline is None:
                    logger.info("Building custom pipeline interactively...")
                    config = interactive.build_interactive_pipeline_config(
                        data_chars=data_chars
                    )
                    return config, "interactive"

                pipeline_type = selected_pipeline
            except Exception as e:
                logger.error(f"Error in interactive mode: {e}")
                traceback.print_exc()
                sys.exit(1)

        if pipeline_type:
            try:
                logger.info(f"Loading predefined pipeline: {pipeline_type}")
                config_str = templates.get_predefined_pipeline(
                    pipeline_name=pipeline_type
                )
            except KeyError:
                logger.error(f"Unknown pipeline type: {pipeline_type}")
                current_log_level = logger.getEffectiveLevel()
                logger.info(
                    templates.list_pipelines_with_descriptions(
                        log_level=current_log_level
                    )
                )
                sys.exit(1)
            except Exception as e:
                logger.error(f"Error loading predefined pipeline: {e}")
                sys.exit(1)
        else:
            logger.info("Using default 'full' pipeline")
            try:
                config_str = templates.get_predefined_pipeline(pipeline_name="full")
            except Exception as e:
                logger.error(f"Error loading default pipeline: {e}")
                sys.exit(1)

        return toml.loads(config_str), pipeline_type or "default"

    def _run_single(
        self,
        *,
        config_file,
        dwi_file,
        bvals_file,
        bvecs_file,
        t1_file,
        mask_file,
        dwi_opp_phase_file,
        atlas_tractogram,
        bundle_atlas_dir,
        interactive_mode,
        pipeline_type,
        start,
        dry_run,
        out_dir,
        out_report,
        timestamp,
        continue_on_error=False,
    ):
        """Run one pipeline on one set of input files.

        Parameters
        ----------
        config_file : str or None
            Path to a TOML configuration, or None to use a template.
        dwi_file, bvals_file, bvecs_file : str or None
            Diffusion input files.
        t1_file, mask_file, dwi_opp_phase_file : str or None
            Optional companion images.
        atlas_tractogram, bundle_atlas_dir : str or None
            Atlas paths, downloaded when needed and not provided.
        interactive_mode : bool
            Build the pipeline interactively.
        pipeline_type : str or None
            Name of the predefined pipeline.
        start : str or None
            Stage to start execution from.
        dry_run : bool
            Show the execution plan without running it.
        out_dir : str
            Output directory. When empty, the ``out_dir`` of the ``[io]``
            section is used, the current directory if it has none.
        out_report : str
            Name of the report file inside ``out_dir``.
        timestamp : str
            Timestamp prefixed to the generated artifacts.
        continue_on_error : bool, optional
            Compute the stages depending on a stage that broke a hard QC
            rule. Without it the run exits with an error when a rule breaks.
        """
        config, pipeline_name = self._load_pipeline_config(
            config_file=config_file,
            pipeline_type=pipeline_type,
            interactive_mode=interactive_mode,
            bvals_file=bvals_file,
        )

        if "pipeline" not in config or not isinstance(config["pipeline"], list):
            logger.error("Configuration missing [[pipeline]] sections")
            logger.error("Expected TOML structure with [[pipeline]] array sections")
            sys.exit(1)

        if mask_file:
            try:
                _validate_mask_file(mask_file=mask_file)
            except PipelineError as e:
                logger.error(str(e))
                sys.exit(1)

        io_config = _fill_io_section(
            config=config,
            overrides={
                "dwi": dwi_file,
                "bvals": bvals_file,
                "bvecs": bvecs_file,
                "t1w": t1_file,
                "mask": mask_file,
                "dwi_opp_phase": dwi_opp_phase_file,
                "atlas_tractogram": atlas_tractogram,
                "bundle_atlas_dir": bundle_atlas_dir,
            },
            out_dir=out_dir,
            out_report=out_report,
        )

        out_dir = io_config["out_dir"]
        log_file_path = os.path.join(out_dir, f"{timestamp}_dipy_auto.log")
        with file_handler(log_file_path, level=logger.getEffectiveLevel()):
            logger.info(f"Log file: {log_file_path}")
            pe_warning = _fill_phase_encoding(io_config=io_config)

            generated_config = config_file is None
            if generated_config:
                config_file = _write_pipeline_config(
                    config=config,
                    out_dir=out_dir,
                    timestamp=timestamp,
                    pipeline_name=pipeline_name,
                )

            try:
                _resolve_atlas_paths(config=config, io_config=io_config)
                missing, invalid = _validate_io_refs(config=config, io_config=io_config)
                if missing or invalid:
                    _log_io_validation_errors(missing=missing, invalid=invalid)
                    raise PipelineError("Input validation failed")

                logger.info("✓ All input files validated successfully")
                logger.info("Pipeline Configuration Summary:")
                logger.info(f"  Config file: {os.path.basename(config_file)}")
                logger.info(f"  Output directory: {io_config['out_dir']}")
                logger.info(f"  Number of stages: {len(config['pipeline'])}")
                logger.info(f"  Dry run: {dry_run}")
                logger.info("")

                execution_info = execute_semantic_pipeline(
                    config=config,
                    io_config=io_config,
                    config_file_path=config_file,
                    report_path=os.path.join(
                        io_config["out_dir"], f"{timestamp}_pipeline_report.html"
                    ),
                    start=start,
                    dry_run=dry_run,
                    force=self._force_overwrite,
                    overwrite_config=generated_config,
                    continue_on_error=continue_on_error,
                    warnings=[pe_warning] if pe_warning else None,
                )
                _raise_on_qc_stops(
                    execution_info=execution_info,
                    continue_on_error=continue_on_error,
                )
            except PipelineError as e:
                logger.error(str(e))
                sys.exit(1)

    def _run_bids_batch(
        self,
        *,
        bids_dir,
        deriv_root,
        config_file,
        pipeline_type,
        participant_label,
        session_label,
        acquisition_label,
        run_label,
        atlas_tractogram,
        bundle_atlas_dir,
        start,
        dry_run,
        stop_on_error,
        out_report,
        timestamp,
        continue_on_error=False,
    ):
        """Run one pipeline on every diffusion acquisition of a BIDS dataset.

        Each acquisition is processed independently into
        ``<deriv_root>/sub-X[/ses-Y]/dwi``, and a failure is reported in the
        batch summary instead of stopping the batch.

        Parameters
        ----------
        bids_dir : str
            Root of the BIDS dataset.
        deriv_root : str
            Root of the derivative dataset to write into.
        config_file : str or None
            Path to a TOML configuration, or None to use a template.
        pipeline_type : str or None
            Name of the predefined pipeline.
        participant_label, session_label, acquisition_label, run_label : \
sequence of str or None
            Entity filters restricting the acquisitions to process.
        atlas_tractogram, bundle_atlas_dir : str or None
            Atlas paths, downloaded when needed and not provided.
        start : str or None
            Stage to start execution from.
        dry_run : bool
            Show the execution plan of every run without running it.
        stop_on_error : bool
            Stop the batch at the first failing acquisition.
        out_report : str
            Name of the report file inside each run directory.
        timestamp : str
            Timestamp shared by every artifact of the batch.
        continue_on_error : bool, optional
            Compute the stages depending on a stage that broke a hard QC
            rule. Without it an acquisition breaking a rule is reported as
            failed.

        Returns
        -------
        list of dict
            One result record per acquisition.
        """
        try:
            description = validate_dataset(root=bids_dir)
        except ValueError as e:
            logger.error(str(e))
            sys.exit(1)

        logger.info(f"BIDS dataset: {description.get('Name', bids_dir)}")

        runs = find_dwi_runs(
            root=bids_dir,
            participant_label=participant_label,
            session_label=session_label,
            acquisition_label=acquisition_label,
            run_label=run_label,
        )

        if not runs:
            logger.error(f"No diffusion acquisition matched in {bids_dir}")
            for name, value in (
                ("--participant_label", participant_label),
                ("--session_label", session_label),
                ("--acquisition_label", acquisition_label),
                ("--run_label", run_label),
            ):
                if value:
                    logger.error(f"  {name} {' '.join(str(v) for v in value)}")
            subjects = list_subjects(root=bids_dir)
            logger.error(f"Subjects present: {', '.join(subjects) or 'none'}")
            for subject in subjects:
                sessions = list_sessions(root=bids_dir, subject=subject)
                if sessions:
                    logger.error(f"  sub-{subject} sessions: {', '.join(sessions)}")
            sys.exit(1)

        base_config, pipeline_name = self._load_pipeline_config(
            config_file=config_file, pipeline_type=pipeline_type
        )

        if "pipeline" not in base_config or not isinstance(
            base_config["pipeline"], list
        ):
            logger.error("Configuration missing [[pipeline]] sections")
            logger.error("Expected TOML structure with [[pipeline]] array sections")
            sys.exit(1)

        try:
            check_start_stage(
                start=start,
                stage_names=[stage.get("name") for stage in base_config["pipeline"]],
            )
        except PipelineError as e:
            logger.error(str(e))
            sys.exit(1)

        os.makedirs(deriv_root, exist_ok=True)
        write_dataset_description(
            path=deriv_root,
            source_datasets=[bids_dir],
            pipeline_name=pipeline_name,
        )

        batch_log = os.path.join(deriv_root, f"{timestamp}_dipy_auto.log")
        with file_handler(batch_log, level=logger.getEffectiveLevel()):
            logger.info(f"Batch log file: {batch_log}")
            logger.info(f"Derivatives root: {deriv_root}")
            logger.info(f"{len(runs)} diffusion acquisition(s) to process:")
            for run in runs:
                logger.info(f"  {run.label}")

            results = []
            run_out_dirs = _bids_run_out_dirs(runs=runs, deriv_root=deriv_root)

            for index, (run, run_out_dir) in enumerate(
                zip(runs, run_out_dirs), start=1
            ):
                logger.info("")
                logger.info("=" * 70)
                logger.info(f"[{index}/{len(runs)}] {run.label}")
                logger.info("=" * 70)

                result = self._run_bids_entry(
                    run=run,
                    run_out_dir=run_out_dir,
                    base_config=base_config,
                    deriv_root=deriv_root,
                    pipeline_name=pipeline_name,
                    atlas_tractogram=atlas_tractogram,
                    bundle_atlas_dir=bundle_atlas_dir,
                    start=start,
                    dry_run=dry_run,
                    out_report=out_report,
                    timestamp=timestamp,
                    continue_on_error=continue_on_error,
                )
                results.append(result)

                if result["status"] == "failed" and stop_on_error:
                    logger.error(f"Stopping batch after {run.label} (--stop_on_error)")
                    break

            _write_batch_summary(
                results=results,
                deriv_root=deriv_root,
                timestamp=timestamp,
                pipeline_name=pipeline_name,
                bids_dir=bids_dir,
            )

            failed = [r for r in results if r["status"] == "failed"]
            succeeded = [r for r in results if r["status"] == "completed"]

            logger.info("")
            logger.info("=" * 70)
            logger.info(
                f"Batch finished: {len(results)} run(s), {len(succeeded)} succeeded, "
                f"{len(failed)} failed"
            )
            for result in failed:
                stage = result["failed_stage"]
                where = f" at stage '{stage}'" if stage else ""
                logger.error(f"  ✗ {result['label']} failed{where}: {result['error']}")
            logger.info("=" * 70)

            if failed:
                sys.exit(1)

            return results

    def _run_bids_entry(
        self,
        *,
        run,
        run_out_dir,
        base_config,
        deriv_root,
        pipeline_name,
        atlas_tractogram,
        bundle_atlas_dir,
        start,
        dry_run,
        out_report,
        timestamp,
        continue_on_error=False,
    ):
        """Run the pipeline on one diffusion acquisition of a BIDS dataset.

        Parameters
        ----------
        run : DWIRun
            Resolved diffusion acquisition.
        run_out_dir : str
            Output directory of this acquisition.
        base_config : dict
            Configuration shared by the batch. Copied before use.
        deriv_root : str
            Root of the derivative dataset.
        pipeline_name : str
            Name used for the generated configuration file.
        atlas_tractogram, bundle_atlas_dir : str or None
            Atlas paths, downloaded when needed and not provided.
        start : str or None
            Stage to start execution from.
        dry_run : bool
            Show the execution plan without running it.
        out_report : str
            Name of the report file inside the run directory.
        timestamp : str
            Timestamp shared by every artifact of the batch.
        continue_on_error : bool, optional
            Compute the stages depending on a stage that broke a hard QC
            rule. Without it the acquisition is reported as failed when a
            rule breaks.

        Returns
        -------
        dict
            Record with the keys ``label``, ``subject``, ``session``,
            ``entities``, ``out_dir``, ``status``, ``failed_stage``,
            ``error``, ``duration``, ``metadata`` and ``report``.
        """
        metadata = phase_encoding_info(run=run)
        record = {
            "label": run.label,
            "subject": run.subject,
            "session": run.session,
            "entities": dict(run.entities),
            "out_dir": run_out_dir,
            "status": "failed",
            "failed_stage": None,
            "error": None,
            "duration": 0.0,
            "metadata": metadata,
            "report": None,
        }

        started = time.perf_counter()
        os.makedirs(run_out_dir, exist_ok=True)

        try:
            with file_handler(
                os.path.join(run_out_dir, f"{timestamp}_dipy_auto.log"),
                level=logger.getEffectiveLevel(),
            ):
                config = copy.deepcopy(base_config)
                run_inputs = {
                    "dwi": run.dwi,
                    "bvals": run.bval,
                    "bvecs": run.bvec,
                    "t1w": run.t1w,
                    "mask": None,
                    "dwi_opp_phase": run.fmap_epi,
                    "bids_folder": run.root,
                    "subject": run.subject,
                    "session": run.session,
                    "entities": run.label,
                    "pe_dir": metadata.get("PhaseEncodingDirection")
                    or metadata.get("PhaseEncodingAxis"),
                    "total_readout_time": metadata.get("TotalReadoutTime"),
                    "effective_echo_spacing": metadata.get("EffectiveEchoSpacing"),
                    "echo_time": metadata.get("EchoTime"),
                    "repetition_time": metadata.get("RepetitionTime"),
                }
                io_config = _fill_io_section(
                    config=config,
                    overrides={
                        **run_inputs,
                        "atlas_tractogram": atlas_tractogram,
                        "bundle_atlas_dir": bundle_atlas_dir,
                    },
                    out_dir=run_out_dir,
                    out_report=out_report,
                    reset_keys=run_inputs.keys(),
                )

                if not run.is_complete:
                    raise PipelineError(
                        f"{run.label}: no b-value or b-vector file found next to "
                        f"{run.dwi}"
                    )
                pe_warning = _fill_phase_encoding(io_config=io_config)

                config_path = _write_pipeline_config(
                    config=config,
                    out_dir=run_out_dir,
                    timestamp=timestamp,
                    pipeline_name=pipeline_name,
                )

                _resolve_atlas_paths(config=config, io_config=io_config)

                missing, invalid = _validate_io_refs(config=config, io_config=io_config)
                if missing or invalid:
                    _log_io_validation_errors(
                        missing=missing, invalid=invalid, label=run.label
                    )
                    raise PipelineError(f"{run.label}: input validation failed")

                execution_info = execute_semantic_pipeline(
                    config=config,
                    io_config=io_config,
                    config_file_path=config_path,
                    report_path=os.path.join(
                        run_out_dir, f"{timestamp}_pipeline_report.html"
                    ),
                    start=start,
                    dry_run=dry_run,
                    force=self._force_overwrite,
                    overwrite_config=True,
                    continue_on_error=continue_on_error,
                    warnings=[pe_warning] if pe_warning else None,
                )

                record["report"] = execution_info["report"]

                if not dry_run:
                    try:
                        _write_bids_derivative_links(
                            run=run,
                            deriv_root=deriv_root,
                            execution_info=execution_info,
                        )
                    except Exception as e:
                        raise PipelineError(
                            f"{run.label}: writing the BIDS derivatives failed: {e}",
                            stage="bids_export",
                        ) from e

                _raise_on_qc_stops(
                    execution_info=execution_info,
                    continue_on_error=continue_on_error,
                    label=run.label,
                )
                record["status"] = "completed"
        except PipelineError as e:
            logger.error(str(e))
            record["error"] = str(e)
            record["failed_stage"] = e.stage
        except SystemExit as e:
            record["error"] = f"exited with code {e.code}"
            logger.error(f"{run.label} failed: {record['error']}")
            logger.debug(traceback.format_exc())
        except Exception as e:
            logger.error(f"{run.label} failed: {e}")
            logger.debug(traceback.format_exc())
            record["error"] = str(e)

        record["duration"] = time.perf_counter() - started
        return record
