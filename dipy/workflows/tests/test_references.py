import importlib
from pathlib import Path
import re

import pytest

from dipy.data import DATA_DIR
from dipy.reconst import dti
from dipy.reconst.dti import fractional_anisotropy, geodesic_anisotropy
from dipy.reconst.shm import CsaOdfModel, OpdtModel
from dipy.workflows import references, report
from dipy.workflows.cli import cli_extra_args, cli_flows
from dipy.workflows.reconst import ReconstDtiFlow, ReconstMAPMRIFlow
from dipy.workflows.references import (
    format_references,
    pinned_arguments,
    workflow_citation_keys,
)
from dipy.workflows.report import generate_methods_section
from dipy.workflows.workflow import Workflow


class BranchingFlow(Workflow):
    def run(self, in_file, flag=False, method="csa"):
        """Flow whose citations depend on the pinned arguments.

        Parameters
        ----------
        in_file : string
            Input file.
        flag : bool, optional
            Select the geodesic anisotropy.
        method : string, optional
            Select the ODF model.
        """
        anisotropy = geodesic_anisotropy if flag else fractional_anisotropy
        if method == "opdt":
            anisotropy = OpdtModel
        models = {"csa": CsaOdfModel, "opdt": OpdtModel}
        return anisotropy, models[method]


class ModuleAttributeFlow(Workflow):
    def run(self, in_file):
        """Flow reaching library code through a module attribute."""
        return dti.geodesic_anisotropy


class UnevaluableBranchFlow(Workflow):
    def run(self, in_file, flag=False):
        """Flow whose branch test raises when evaluated with a pinned value."""
        if flag > "a":
            return geodesic_anisotropy
        return CsaOdfModel


class MissingImportFlow(Workflow):
    def run(self, in_file):
        """Flow importing a module that is not installed."""
        from dipy_not_installed import helper

        return helper, geodesic_anisotropy


class RelativeImportFlow(Workflow):
    def run(self, in_file):
        """Flow importing library code with a relative import."""
        from ...reconst.dti import isotropic

        return isotropic


def test_workflow_citation_keys_follow_called_library_code():
    keys = workflow_citation_keys(ReconstDtiFlow)
    # Cited by dipy.reconst.dti.geodesic_anisotropy, not by the workflow itself.
    assert {"Batchelor2005", "Arsigny2006"} <= keys


@pytest.mark.parametrize(
    "pinned, present, absent",
    [
        ({}, {"Batchelor2005", "Aganj2009", "TristanVega2010"}, set()),
        (
            {"flag": True, "method": "csa"},
            {"Batchelor2005", "Aganj2009"},
            {"TristanVega2010"},
        ),
        (
            {"flag": False, "method": "opdt"},
            {"TristanVega2010"},
            {"Batchelor2005", "Aganj2009"},
        ),
    ],
)
def test_workflow_citation_keys_skip_ruled_out_branches(pinned, present, absent):
    keys = workflow_citation_keys(BranchingFlow, pinned=pinned)
    assert present <= keys
    assert not absent & keys


def test_pinned_arguments_of_shared_flows():
    assert pinned_arguments(cli_extra_args["dipy_fit_opdt"]) == {"method": "opdt"}
    assert pinned_arguments(cli_extra_args["dipy_fit_msmtcsd"]) == {"use_msmt": True}
    assert pinned_arguments(None) == {}


def test_format_references():
    (entry,) = format_references({"Aganj2010"})
    assert "Aganj" in entry
    assert "(2010)" in entry
    assert "Reconstruction of the orientation distribution function" in entry


def test_format_every_bibliography_entry():
    text = (Path(DATA_DIR) / "references.bib").read_text(encoding="utf-8")
    keys = re.findall(r"^@\w+\{([^,\s]+),$", text, re.MULTILINE)
    assert len(keys) == len(re.findall(r"^@\w+\{", text, re.MULTILINE))

    for entry in format_references(keys):
        assert not re.search(r"[\\{}$]|\.\.|[?!]\.", entry), entry


@pytest.mark.parametrize(
    "key, present, absent",
    [
        (
            "Chigurupati2024",
            "style transfer and nonrigid registration. Proceedings of the "
            "International Society for Magnetic Resonance in Medicine (ISMRM).",
            "",
        ),
        (
            "Tuch2002",
            "Massachusetts Institute of Technology. http://hdl.handle.net/1721.1/8348",
            "",
        ),
        ("Amirbekian2016", "University of California San Francisco.", "http"),
        ("Rheault2015", "Francois Rheault", "\\"),
    ],
)
def test_format_references_of_unusual_entries(key, present, absent):
    (entry,) = format_references({key})
    assert present in entry
    if absent:
        assert absent not in entry


def test_format_references_skips_unknown_keys():
    (entry,) = format_references({"NoSuchKey2099", "Aganj2010"})
    assert "Aganj" in entry


def test_format_references_of_incomplete_entries(monkeypatch):
    monkeypatch.setattr(
        references,
        "_load_bibliography",
        lambda: {
            "a_empty": {},
            "b_title": {"title": "A title"},
            "c_no_year": {"author": "Doe, J.", "title": "Title"},
            "d_no_author": {"year": "2001", "title": "Title"},
        },
    )
    assert format_references(["a_empty", "b_title", "c_no_year", "d_no_author"]) == [
        "A title.",
        "Doe, J. Title.",
        "(2001). Title.",
    ]


@pytest.mark.parametrize("cli_name", sorted(cli_flows))
def test_every_cited_key_has_a_bibliography_entry(cli_name):
    module_name, class_name = cli_flows[cli_name]
    flow = getattr(importlib.import_module(module_name), class_name)
    pinned = pinned_arguments(cli_extra_args.get(cli_name))
    keys = workflow_citation_keys(flow, pinned=pinned)
    assert len(format_references(keys)) == len(keys)


@pytest.mark.parametrize(
    "cli_name, present, absent",
    [
        ("dipy_fit_dti", "Batchelor", ""),
        ("dipy_fit_opdt", "Tristan-Vega", ""),
        ("dipy_fit_csa", "Aganj", "Tristan-Vega"),
    ],
)
def test_report_lists_references_of_the_stages_run(cli_name, present, absent):
    html = generate_methods_section(
        records=[{"cli": cli_name, "name": "stage"}], pipeline_name="test"
    )
    assert "Garyfallidis" in html
    assert present in html
    if absent:
        assert absent not in html


def test_report_survives_an_unknown_citation_key(monkeypatch):
    monkeypatch.setattr(
        report,
        "workflow_citation_keys",
        lambda flow, *, pinned: {"NoSuchKey2099", "Aganj2009"},
    )
    html = generate_methods_section(
        records=[{"cli": "dipy_fit_csa", "name": "stage"}], pipeline_name="test"
    )
    assert "Aganj" in html
    assert "NoSuchKey2099" not in html


def test_workflow_citation_keys_without_source():
    def run(self, in_file):
        """Flow cited with :footcite:p:`Aganj2009`, built without source."""

    flow = type("NoSourceFlow", (Workflow,), {"run": run})
    assert workflow_citation_keys(flow) == {"Aganj2009"}


def test_workflow_citation_keys_follow_module_attributes():
    assert "Batchelor2005" in workflow_citation_keys(ModuleAttributeFlow)
    assert "Avram2015" in workflow_citation_keys(ReconstMAPMRIFlow)


def test_workflow_citation_keys_keep_branches_that_cannot_be_evaluated():
    keys = workflow_citation_keys(UnevaluableBranchFlow, pinned={"flag": True})
    assert {"Batchelor2005", "Aganj2009"} <= keys


def test_workflow_citation_keys_skip_modules_that_cannot_be_imported():
    assert "Batchelor2005" in workflow_citation_keys(MissingImportFlow)


def test_workflow_citation_keys_resolve_relative_imports():
    assert "Ennis2006" in workflow_citation_keys(RelativeImportFlow)
