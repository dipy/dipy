import importlib

import pytest

from dipy.reconst import dti
from dipy.reconst.dti import fractional_anisotropy, geodesic_anisotropy
from dipy.reconst.shm import CsaOdfModel, OpdtModel
from dipy.utils.bibliography import format_references
from dipy.workflows.cli import cli_extra_args, cli_flows
from dipy.workflows.reconst import ReconstDsiFlow, ReconstDtiFlow, ReconstMAPMRIFlow
from dipy.workflows.references import pinned_arguments, workflow_citation_keys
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


class UnrelatedDictFlow(Workflow):
    def run(self, in_file, method="csa"):
        """Flow whose dict is not subscripted by an argument."""
        lookup = {"csa": CsaOdfModel, "opdt": OpdtModel}
        return lookup["opdt"]


class SharedDictFlow(Workflow):
    def run(self, in_file, method="csa"):
        """Flow whose dict is indexed by an argument and by a constant."""
        models = {"csa": CsaOdfModel, "opdt": OpdtModel}
        return models[method], models["opdt"]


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


def test_workflow_citation_keys_keep_dicts_not_indexed_by_an_argument():
    keys = workflow_citation_keys(UnrelatedDictFlow, pinned={"method": "csa"})
    assert "TristanVega2010" in keys


def test_workflow_citation_keys_keep_dicts_used_beyond_the_pinned_index():
    keys = workflow_citation_keys(SharedDictFlow, pinned={"method": "csa"})
    assert {"Aganj2009", "TristanVega2010"} <= keys


def test_pinned_arguments_of_shared_flows():
    assert pinned_arguments(cli_extra_args["dipy_fit_opdt"]) == {"method": "opdt"}
    assert pinned_arguments(cli_extra_args["dipy_fit_msmtcsd"]) == {"use_msmt": True}
    assert pinned_arguments(None) == {}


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
        ("dipy_correct_sucor", "Chigurupati", ""),
        ("dipy_correct_eddy", "Chigurupati", ""),
    ],
)
def test_report_lists_references_of_the_stages_run(cli_name, present, absent):
    html = generate_methods_section(
        records=[{"cli": cli_name, "name": "stage"}], pipeline_name="test"
    )
    assert present in html
    if absent:
        assert absent not in html


def test_workflow_citation_keys_without_source():
    def run(self, in_file):
        """Flow cited with :footcite:p:`Aganj2009`, built without source."""

    flow = type("NoSourceFlow", (Workflow,), {"run": run})
    assert workflow_citation_keys(flow) == {"Aganj2009"}


@pytest.mark.parametrize(
    "flow, pinned, key",
    [
        # Cited by the model's ``__init__`` docstring, not by its class docstring.
        (ReconstDsiFlow, {"remove_convolution": True}, "CanalesRodriguez2010"),
        (ReconstMAPMRIFlow, {}, "Ozarslan2013"),
    ],
)
def test_workflow_citation_keys_include_model_init_references(flow, pinned, key):
    assert key in workflow_citation_keys(flow, pinned=pinned)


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
