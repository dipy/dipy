import inspect
import logging
from pathlib import Path
import sys

import numpy.testing as npt

from dipy.utils.deprecator import ExpiredDeprecationError, deprecated_params
from dipy.utils.logging import logger
from dipy.utils.optpkg import optional_package
from dipy.workflows.base import (
    IntrospectiveArgumentParser,
    add_default_args_to_docstring,
    get_args_default,
    none_or_dtype,
)
from dipy.workflows.cli import cli_extra_args, cli_flows
from dipy.workflows.docstring_parser import NumpyDocString
from dipy.workflows.flow_runner import run_flow
from dipy.workflows.reconst import (
    ReconstDtiFlow,
    ReconstQBallBaseFlow,
    ReconstRUMBAFlow,
)
from dipy.workflows.references import pinned_arguments
from dipy.workflows.tests.workflow_tests_utils import (
    DummyCombinedWorkflow,
    DummyFlow,
    DummyVariableTypeErrorWorkflow,
    DummyVariableTypeWorkflow,
    DummyWorkflow1,
    DummyWorkflowOptionalStr,
)
from dipy.workflows.workflow import Workflow


class MultiLineReferenceFlow(Workflow):
    def run(self, in_file):
        """Flow with hand-written references over several lines.

        Parameters
        ----------
        in_file : string
            fake input

        References
        ----------
        First author, a title that
        wraps onto a second line.

        Second author, another title.

        .. footbibliography::
        """


def test_none_or_dtype():
    # test None
    for typ in [int, float, str, tuple, list]:
        dec = none_or_dtype(typ)
        npt.assert_equal(dec("None"), "None")
        npt.assert_equal(dec("none"), "None")

    dec = none_or_dtype(int)
    npt.assert_raises(ValueError, dec, "my value")
    npt.assert_equal(dec(4), 4)

    dec = none_or_dtype(str)
    npt.assert_equal(dec(4), "4")
    npt.assert_equal(dec("my value"), "my value")
    npt.assert_equal(dec([4]), "[4]")

    dec = none_or_dtype(float)
    npt.assert_raises(ValueError, dec, "my value")
    for val in [
        (4,),
        [
            4,
        ],
    ]:
        npt.assert_raises(TypeError, dec, val)
    npt.assert_equal(dec(True), 1.0)
    npt.assert_equal(dec(4), 4.0)
    npt.assert_equal(dec(4.0), 4.0)

    dec = none_or_dtype(bool)
    dec = none_or_dtype(tuple)


def test_variable_type(tmp_path):
    open(tmp_path / "test", "w").close()
    open(tmp_path / "test1", "w").close()
    open(tmp_path / "test2", "w").close()

    sys.argv = [sys.argv[0]]
    pos_results = [tmp_path / "test", tmp_path / "test1", tmp_path / "test2", 12]
    inputs = inputs_from_results(pos_results)
    sys.argv.extend(inputs)
    dcwf = DummyVariableTypeWorkflow()
    _, positional_res, positional_res2 = run_flow(dcwf)
    npt.assert_equal(positional_res2, 12)

    for k, v in zip(positional_res, pos_results[:-1]):
        npt.assert_equal(Path(k), v)

    dcwf = DummyVariableTypeErrorWorkflow()
    npt.assert_raises(ValueError, run_flow, dcwf)


def test_iap():
    sys.argv = [sys.argv[0]]
    pos_keys = [
        "positional_str",
        "positional_bool",
        "positional_int",
        "positional_float",
    ]

    opt_keys = [
        "optional_str",
        "optional_bool",
        "optional_int",
        "optional_float",
        "optional_int_2",
        "optional_float_2",
    ]

    pos_results = ["test", 0, 10, 10.2]
    opt_results = ["opt_test", True, 20, 20.2, None, None]

    inputs = inputs_from_results(opt_results, opt_keys, optional=True)
    inputs.extend(inputs_from_results(pos_results))

    sys.argv.extend(inputs)
    parser = IntrospectiveArgumentParser()
    dummy_flow = DummyFlow()
    parser.add_workflow(dummy_flow)
    args = parser.get_flow_args()
    all_keys = pos_keys + opt_keys
    all_results = pos_results + opt_results

    # Test if types and order are respected
    for k, v in zip(all_keys, all_results):
        npt.assert_equal(args[k], v)

    # Test if **args really fits dummy_flow's arguments
    return_values = dummy_flow.run(**args)
    npt.assert_array_equal(return_values, all_results + [2.0])


def test_optional_str():
    # Test optional and variable str argument exists but does not have a value
    sys.argv = [sys.argv[0]]
    inputs = ["--optional_str_1"]
    sys.argv.extend(inputs)
    parser = IntrospectiveArgumentParser()
    dummy_flow = DummyWorkflowOptionalStr()
    parser.add_workflow(dummy_flow)
    args = parser.get_flow_args()
    all_keys = ["optional_str_1"]
    all_results = [[]]
    # Test if types and order are respected
    for k, v in zip(all_keys, all_results):
        npt.assert_equal(args[k], v)
    # Test if **args really fits dummy_flow's arguments
    return_values = dummy_flow.run(**args)
    npt.assert_equal(return_values, all_results + ["default"])

    # Test optional and variable str argument exists and has a value
    sys.argv = [sys.argv[0]]
    inputs = ["--optional_str_1", "test"]
    sys.argv.extend(inputs)
    parser = IntrospectiveArgumentParser()
    dummy_flow = DummyWorkflowOptionalStr()
    parser.add_workflow(dummy_flow)
    args = parser.get_flow_args()
    all_keys = ["optional_str_1"]
    all_results = [["test"]]
    # Test if types and order are respected
    for k, v in zip(all_keys, all_results):
        npt.assert_equal(args[k], v)
    # Test if **args really fits dummy_flow's arguments
    return_values = dummy_flow.run(**args)
    npt.assert_equal(return_values, all_results + ["default"])

    # Test optional str empty arguments
    sys.argv = [sys.argv[0]]
    inputs = ["--optional_str_2"]
    sys.argv.extend(inputs)
    parser = IntrospectiveArgumentParser()
    dummy_flow = DummyWorkflowOptionalStr()
    parser.add_workflow(dummy_flow)
    with npt.assert_raises(SystemExit) as cm:
        parser.get_flow_args()
    npt.assert_equal(cm.exception.code, 2)


def test_iap_epilog_and_description():
    parser = IntrospectiveArgumentParser()
    dummy_flow = DummyWorkflow1()
    parser.add_workflow(dummy_flow)
    assert "dummy references" in parser.epilog
    assert "Workflow used to test combined" in parser.description


def test_iap_epilog_keeps_hand_written_references_apart():
    parser = IntrospectiveArgumentParser()
    parser.add_workflow(MultiLineReferenceFlow())
    assert (
        "First author, a title that\nwraps onto a second line.\n\n"
        "Second author, another title."
    ) in parser.epilog
    assert "footbibliography" not in parser.epilog


def test_iap_epilog_lists_library_references():
    parser = IntrospectiveArgumentParser()
    parser.add_workflow(ReconstDtiFlow())
    assert "Batchelor" in parser.epilog
    assert "Arsigny" in parser.epilog
    assert "footbibliography" not in parser.epilog
    assert parser.epilog.rstrip().endswith("Frontiers in Neuroinformatics, 1-18, 2014.")


def test_iap_epilog_follows_the_pinned_arguments():
    epilogs = {}
    for cli_name in ("dipy_fit_csa", "dipy_fit_opdt"):
        parser = IntrospectiveArgumentParser()
        parser.add_workflow(
            ReconstQBallBaseFlow(),
            pinned=pinned_arguments(cli_extra_args[cli_name]),
        )
        epilogs[cli_name] = parser.epilog
    assert "Tristan-Vega" not in epilogs["dipy_fit_csa"]
    assert "Tristan-Vega" in epilogs["dipy_fit_opdt"]


def test_flow_runner():
    old_argv = sys.argv
    sys.argv = [sys.argv[0]]

    opt_keys = [
        "param_combined",
        "dwf1.param1",
        "dwf2.param2",
        "force",
        "out_strat",
        "mix_names",
    ]

    pos_results = ["dipy.txt"]
    opt_results = [30, 10, 20, True, "absolute", True]

    inputs = inputs_from_results(opt_results, opt_keys, optional=True)
    inputs.extend(inputs_from_results(pos_results))

    sys.argv.extend(inputs)

    dcwf = DummyCombinedWorkflow()
    param1, param2, combined = run_flow(dcwf)

    # generic flow params
    assert dcwf._force_overwrite
    assert dcwf._output_strategy == "absolute"
    assert dcwf._mix_names

    # sub flow params
    assert param1 == 10
    assert param2 == 20

    # parent flow param
    assert combined == 30

    sys.argv = old_argv


def inputs_from_results(results, keys=None, optional=False):
    prefix = "--"
    inputs = []
    for idx, result in enumerate(results):
        if keys is not None:
            inputs.append(prefix + keys[idx])
        if optional and str(result) in ["True", "False"]:
            continue
        inputs.append(str(result))

    return inputs


def test_add_default_args_to_docstring():
    # --- Test 1: Adds default values correctly ---
    def func1(a, b=10, c="hello"):
        """Sample function."""

    npds1 = {"Parameters": [("a", "int", []), ("b", "int", []), ("c", "str", [])]}
    add_default_args_to_docstring(npds1, func1)
    assert npds1["Parameters"][1][2] == ["(default: 10)"]
    assert npds1["Parameters"][2][2] == ["(default: hello)"]

    # --- Test 2: Ignores non-default parameters ---
    def func2(x, y):
        """Function without defaults."""

    npds2 = {"Parameters": [("x", "int", []), ("y", "int", [])]}

    add_default_args_to_docstring(npds2, func2)

    assert npds2["Parameters"][0][2] == []
    assert npds2["Parameters"][1][2] == []

    # --- Test 3: Handles 'out_dir' special case ---
    def func3(out_dir="."):
        """Handles out_dir default properly."""

    npds3 = {"Parameters": [("out_dir", "str", [])]}

    add_default_args_to_docstring(npds3, func3)

    assert npds3["Parameters"][0][2] == ["(default:  current directory)"]

    # --- Test 4: Handles empty docstring parameters ---
    def func4(a=42):
        """Function with an empty parameter list in docstring."""

    npds4 = {"Parameters": []}  # No parameters in docstring

    add_default_args_to_docstring(npds4, func4)

    assert npds4["Parameters"] == []  # Should remain unchanged

    # --- Test 5: Missing parameter in docstring ---
    def func5(a=42, b="test"):
        """Function with some missing parameters in docstring."""

    npds5 = {
        "Parameters": [
            ("a", "int", [])  # 'b' is missing
        ]
    }

    add_default_args_to_docstring(npds5, func5)

    assert npds5["Parameters"][0][2] == ["(default: 42)"]  # Only 'a' updated
    assert len(npds5["Parameters"]) == 1  # 'b' should not be added automatically

    # --- Test 6: Handles multi-line parameter descriptions ---
    def func6(alpha=0.5, beta=0.3):
        """Function with multi-line parameter descriptions.

        Parameters
        ----------
        alpha : float
            Learning rate parameter.
            This value controls step size.
        beta : float
            Another parameter with
            multiple lines of description.
        """

    npds6 = {
        "Parameters": [
            (
                "alpha",
                "float",
                ["Learning rate parameter.", "This value controls step size."],
            ),
            (
                "beta",
                "float",
                ["Another parameter with", "multiple lines of description."],
            ),
        ]
    }

    add_default_args_to_docstring(npds6, func6)

    assert npds6["Parameters"][0][2] == [
        "Learning rate parameter.",
        "This value controls step size.",
        "(default: 0.5)",
    ]
    assert npds6["Parameters"][1][2] == [
        "Another parameter with",
        "multiple lines of description.",
        "(default: 0.3)",
    ]


def test_workflow_docstring_matches_signature():
    # ``IntrospectiveArgumentParser.add_workflow`` documents each command line
    # argument with the docstring ``Parameters`` entry in the same position, so
    # an entry that is missing, extra or out of order silently attaches the
    # wrong help text and default value to an argument.
    mismatched = []
    for cli_name, (mod_name, flow_name) in cli_flows.items():
        mod, have_mod, _ = optional_package(mod_name)
        if not have_mod:
            continue

        run_method = getattr(mod, flow_name).run
        args, _ = get_args_default(run_method)
        npds = NumpyDocString(inspect.getdoc(run_method))
        documented_args = [param[0] for param in npds["Parameters"]]

        if documented_args != args:
            mismatched.append(
                f"{cli_name} ({mod_name}.{flow_name}):"
                f"\n  arguments  {args}"
                f"\n  documented {documented_args}"
            )

    npt.assert_equal(
        mismatched,
        [],
        err_msg="Docstring parameters do not match the command line "
        "arguments:\n" + "\n".join(mismatched),
    )


def test_boolean_optional_action_tri_state():
    """BooleanOptionalAction: bool or None param yields --tristate/--no-tristate/absent."""

    class TriStateFlow(Workflow):
        def run(self, input_file, *, tristate=None, flag=False):
            """Test tri-state bool and normal store_true flag.

            Parameters
            ----------
            input_file : str
                Input file.
            tristate : bool or None, optional
                Tri-state bool param.
            flag : bool, optional
                Normal bool flag.
            """
            return tristate, flag

    # absent: tristate filtered (None), flag present as False
    parser = IntrospectiveArgumentParser()
    parser.add_workflow(TriStateFlow())
    parsed = parser.get_flow_args(["dummy.txt"])
    assert "tristate" not in parsed, "absent tristate must be filtered (None)"
    assert parsed.get("flag", False) is False

    # --tristate: True present in result
    parser = IntrospectiveArgumentParser()
    parser.add_workflow(TriStateFlow())
    parsed = parser.get_flow_args(["dummy.txt", "--tristate"])
    assert parsed["tristate"] is True

    # --no-tristate: False must remain present (not filtered)
    parser = IntrospectiveArgumentParser()
    parser.add_workflow(TriStateFlow())
    parsed = parser.get_flow_args(["dummy.txt", "--no-tristate"])
    assert "tristate" in parsed, "--no-tristate result must not be filtered"
    assert parsed["tristate"] is False

    # --flag: ordinary store_true still works
    parser = IntrospectiveArgumentParser()
    parser.add_workflow(TriStateFlow())
    parsed = parser.get_flow_args(["dummy.txt", "--flag"])
    assert parsed["flag"] is True


def test_deprecated_param_cli_alias(caplog):
    """A renamed parameter keeps its old command line name, hidden from help."""

    class RenamedParamFlow(Workflow):
        @deprecated_params("out_extension", new_name="extension", since="1.13")
        def run(self, input_file, *, extension="trx"):
            """Test a renamed parameter.

            Parameters
            ----------
            input_file : str
                Input file.
            extension : str, optional
                Extension of the result.
            """
            return extension

    flow = RenamedParamFlow()

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    parsed = parser.get_flow_args(["dummy.txt", "--extension", "trk"])
    npt.assert_equal(parsed["extension"], "trk")
    assert "out_extension" not in parsed

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    with caplog.at_level(logging.WARNING, logger=logger.name):
        parsed = parser.get_flow_args(["dummy.txt", "--out_extension", "trk"])
    npt.assert_equal(parsed["extension"], "trk")
    assert "out_extension" not in parsed
    assert '"--out_extension" was deprecated' in caplog.text
    assert 'Use argument "--extension" instead' in caplog.text
    npt.assert_equal(flow.run(**parsed), "trk")

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    assert "--extension" in parser.format_help()
    assert "out_extension" not in parser.format_help()


def test_deprecated_param_cli_alias_store_true(caplog):
    """A renamed boolean flag reaches ``run`` under the new name only."""

    class RenamedFlagFlow(Workflow):
        @deprecated_params("out_report", new_name="report", since="1.13")
        def run(self, input_file, *, report=False):
            """Test a renamed boolean parameter.

            Parameters
            ----------
            input_file : str
                Input file.
            report : bool, optional
                Whether to write a report.
            """
            return report

    flow = RenamedFlagFlow()

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    with caplog.at_level(logging.WARNING, logger=logger.name):
        parsed = parser.get_flow_args(["dummy.txt", "--out_report"])
    npt.assert_equal(parsed["report"], True)
    assert "out_report" not in parsed
    assert '"--out_report" was deprecated' in caplog.text
    npt.assert_equal(flow.run(**parsed), True)

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    parsed = parser.get_flow_args(["dummy.txt"])
    npt.assert_equal(parsed["report"], False)
    npt.assert_equal(flow.run(**parsed), False)

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    assert "--report" in parser.format_help()
    assert "out_report" not in parser.format_help()


def test_deprecated_param_cli_alias_boolean_optional(caplog):
    """A renamed tri-state boolean keeps both the --flag and --no-flag forms."""

    class RenamedTriStateFlow(Workflow):
        @deprecated_params("out_overwrite", new_name="overwrite", since="1.13")
        def run(self, input_file, *, overwrite=None):
            """Test a renamed tri-state boolean parameter.

            Parameters
            ----------
            input_file : str
                Input file.
            overwrite : bool, optional
                Whether to overwrite existing results.
            """
            return overwrite

    flow = RenamedTriStateFlow()

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    with caplog.at_level(logging.WARNING, logger=logger.name):
        parsed = parser.get_flow_args(["dummy.txt", "--out_overwrite"])
    npt.assert_equal(parsed["overwrite"], True)
    assert "out_overwrite" not in parsed
    assert '"--out_overwrite" was deprecated' in caplog.text
    npt.assert_equal(flow.run(**parsed), True)

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=logger.name):
        parsed = parser.get_flow_args(["dummy.txt", "--no-out_overwrite"])
    npt.assert_equal(parsed["overwrite"], False)
    assert '"--no-out_overwrite" was deprecated' in caplog.text
    assert 'Use argument "--no-overwrite" instead' in caplog.text
    npt.assert_equal(flow.run(**parsed), False)

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    usage = parser.format_usage()
    assert "--overwrite | --no-overwrite" in usage
    assert "out_overwrite" not in usage
    assert "out_overwrite" not in parser.format_help()


def _renamed_extension_flow(until):
    class RenamedParamFlow(Workflow):
        @deprecated_params(
            "out_extension", new_name="extension", since="1.0", until=until
        )
        def run(self, input_file, *, extension="trx"):
            """Test a renamed parameter.

            Parameters
            ----------
            input_file : str
                Input file.
            extension : str, optional
                Extension of the result.
            """
            return extension

    return RenamedParamFlow()


def test_deprecated_param_cli_alias_spellings(caplog):
    """``--old=value`` warns, the new name does not."""
    flow = _renamed_extension_flow(until="")

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    with caplog.at_level(logging.WARNING, logger=logger.name):
        parsed = parser.get_flow_args(["dummy.txt", "--out_extension=trk"])
    npt.assert_equal(parsed["extension"], "trk")
    assert '"--out_extension" was deprecated' in caplog.text

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=logger.name):
        parsed = parser.get_flow_args(["dummy.txt", "--extension", "trk"])
    npt.assert_equal(parsed["extension"], "trk")
    assert "deprecated" not in caplog.text

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=logger.name):
        parser.get_flow_args(["--", "--out_extension"])
    assert "deprecated" not in caplog.text


def test_deprecated_param_cli_alias_expired():
    """Past ``until``, the old option raises like the Python argument does."""
    flow = _renamed_extension_flow(until="1.1")

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    with npt.assert_raises(ExpiredDeprecationError):
        parser.get_flow_args(["dummy.txt", "--out_extension", "trk"])
    with npt.assert_raises(ExpiredDeprecationError):
        flow.run("dummy.txt", out_extension="trk")

    parser = IntrospectiveArgumentParser()
    parser.add_workflow(flow)
    npt.assert_equal(
        parser.get_flow_args(["dummy.txt", "--extension", "trk"])["extension"], "trk"
    )


def test_deprecated_param_cli_alias_reconst_sh_order(caplog):
    """The existing sh_order -> sh_order_max renames work on the command line."""
    for flow in (ReconstQBallBaseFlow(), ReconstRUMBAFlow()):
        parser = IntrospectiveArgumentParser()
        parser.add_workflow(flow)
        argv = ["dwi.nii.gz", "dwi.bval", "dwi.bvec", "mask.nii.gz"]
        argv += ["--sh_order", "6"]
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=logger.name):
            parsed = parser.get_flow_args(argv)
        npt.assert_equal(parsed["sh_order_max"], 6)
        assert "sh_order" not in parsed
        assert '"--sh_order" was deprecated' in caplog.text
        assert 'Use argument "--sh_order_max" instead' in caplog.text
        assert "--sh_order " not in parser.format_help()
