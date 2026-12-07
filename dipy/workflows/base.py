import argparse
import contextlib
import inspect
import re
import shutil
import sys
import textwrap

from dipy.utils.bibliography import format_references
from dipy.utils.deprecator import check_deprecated_param
from dipy.utils.logging import logger
from dipy.workflows.docstring_parser import NumpyDocString
from dipy.workflows.references import workflow_citation_keys

_LATEX_SYMBOLS = {
    r"\pm": "±",
    r"\mu": "μ",
}


def _strip_rst_markup(text):
    """Convert RST and LaTeX inline markup to plain text for CLI display.

    Workflow docstrings are written in reStructuredText with embedded LaTeX
    so they render correctly in Sphinx HTML. When those docstrings are
    surfaced in argparse ``--help`` output, the raw markup is unreadable.
    This helper applies three substitutions, in order:

    1. Strip RST inline roles, keeping the content
       (e.g. ``:math:`x = 1``` → ``x = 1``).
    2. Strip LaTeX commands that wrap content in braces, keeping the content
       (e.g. ``\\text{bvec}`` → ``bvec``).
    3. Replace known standalone LaTeX symbols with their Unicode equivalents
       (see ``_LATEX_SYMBOLS``).

    Only the returned string is modified; the original docstring on the
    function is untouched, so Sphinx HTML rendering is unaffected.

    Parameters
    ----------
    text : str
        Docstring fragment that may contain RST roles or LaTeX commands.

    Returns
    -------
    str
        Plain-text version safe to display in a terminal.
    """
    text = re.sub(r":[a-z]+:`([^`]*)`", r"\1", text)
    text = re.sub(r"\\[a-z]+\{([^}]*)\}", r"\1", text)
    for cmd, sym in _LATEX_SYMBOLS.items():
        text = text.replace(cmd, sym)
    return text


def format_key_value_table(data, key_header="Key", value_header="Value", *, sort=True):
    """Format key-value pairs as a simple ASCII table.

    Parameters
    ----------
    data : dict
        Key-value pairs to display in the table.
    key_header : str, optional
        Header title for the key column.
    value_header : str, optional
        Header title for the value column.
    sort : bool, optional
        Whether to sort data alphabetically by key.

    Returns
    -------
    str
        Key-value pairs formatted as an ASCII table.
    """
    items = sorted(data.items()) if sort else list(data.items())
    key_width = max([len(key_header), *[len(key) for key, _ in items]])
    terminal_width = shutil.get_terminal_size(fallback=(120, 20)).columns
    value_width = max(len(value_header), min(120, terminal_width - key_width - 7))
    separator = f"+-{'-' * key_width}-+-{'-' * value_width}-+"
    rows = [
        separator,
        f"| {key_header:<{key_width}} | {value_header:<{value_width}} |",
        separator,
    ]

    for key, value in items:
        wrapped_value = []
        for line in value.split("\n"):
            stripped = line.lstrip()
            indent = line[: len(line) - len(stripped)]
            available = max(value_width - len(indent), 10)
            wrapped_value.extend(
                indent + w for w in (textwrap.wrap(stripped, width=available) or [""])
            )
        wrapped_value = wrapped_value or [""]
        rows.append(f"| {key:<{key_width}} | {wrapped_value[0]:<{value_width}} |")
        rows.extend(
            f"| {'':<{key_width}} | {extra_line:<{value_width}} |"
            for extra_line in wrapped_value[1:]
        )
    rows.append(separator)
    return "\n".join(rows)


def add_default_args_to_docstring(npds, func):
    """Add default arguments to the docstring of a function.

    Parameters
    ----------
    npds : list
        List of parameters from the docstring.
    func : function
        Function to inspect.
    """
    signature = inspect.signature(func)
    defaults = {
        param.name: param.default
        for param in signature.parameters.values()
        if param.default is not param.empty
    }
    if defaults.get("out_dir") in ["", " ", "."]:
        defaults["out_dir"] = " current directory"

    for i, param in enumerate(npds["Parameters"]):
        if param[0] not in defaults:
            continue
        param[2].append(f"(default: {defaults[param[0]]})")
        npds["Parameters"][i] = (param[0], param[1], param[2])


def get_args_default(func):
    sig_object = inspect.signature(func)
    params = sig_object.parameters.values()
    names = [param.name for param in params if param.name != "self"]
    defaults = [
        param.default for param in params if param.default is not inspect._empty
    ]

    return names, defaults


def none_or_dtype(dtype):
    """Check None presence before type casting."""
    local_type = dtype

    def inner(value):
        if value in ["None", "none"]:
            return "None"
        return local_type(value)

    return inner


class IntrospectiveArgumentParser(argparse.ArgumentParser):
    def __init__(
        self,
        prog=None,
        usage=None,
        description=None,
        epilog=None,
        parents=(),
        formatter_class=argparse.RawTextHelpFormatter,
        prefix_chars="-",
        fromfile_prefix_chars=None,
        argument_default=None,
        conflict_handler="resolve",
        add_help=True,
    ):
        """Augmenting the argument parser to allow automatic creation of
        arguments from workflows

        Parameters
        ----------
        prog : None
            The name of the program. (default: sys.argv[0])
        usage : None
            A usage message. (default: auto-generated from arguments)
        description : str
            A description of what the program does.
        epilog : str
            Text following the argument descriptions.
        parents : list
            Parsers whose arguments should be copied into this one.
        formatter_class : obj
            HelpFormatter class for printing help messages.
        prefix_chars : str
            Characters that prefix optional arguments.
        fromfile_prefix_chars : None
            Characters that prefix files containing additional arguments.
        argument_default : None
            The default value for all arguments.
        conflict_handler : str
            String indicating how to handle conflicts.
        add_help : bool
            Add a -h/-help option.
        """

        iap = IntrospectiveArgumentParser
        if epilog is None:
            epilog = (
                "References: \n"
                "Garyfallidis, E., M. Brett, B. Amirbekian, A. Rokem,"
                " S. Van Der Walt, M. Descoteaux, and I. Nimmo-Smith. Dipy, a"
                " library for the analysis of diffusion MRI data. Frontiers"
                " in Neuroinformatics, 1-18, 2014."
            )

        super(iap, self).__init__(
            prog=prog,
            usage=usage,
            description=description,
            epilog=epilog,
            parents=parents,
            formatter_class=formatter_class,
            prefix_chars=prefix_chars,
            fromfile_prefix_chars=fromfile_prefix_chars,
            argument_default=argument_default,
            conflict_handler=conflict_handler,
            add_help=add_help,
        )

        self.doc = None
        self._deprecated_options = {}

    def add_workflow(self, workflow, *, pinned=None):
        """Take a workflow object and use introspection to extract the
        parameters, types and docstrings of its run method. Then add these
        parameters to the current arparser's own params to parse. If the
        workflow is of type combined_workflow, the optional input parameters
        of its sub workflows will also be added.

        Parameters
        ----------
        workflow : dipy.workflows.workflow.Workflow
            Workflow from which to infer parameters.
        pinned : dict, optional
            Argument values fixed by the command line; references of the
            branches they rule out are left out of the epilog.

        Returns
        -------
        sub_flow_optionals : dictionary of all sub workflow optional parameters
        """

        doc = inspect.getdoc(workflow.run)
        npds = NumpyDocString(doc)
        add_default_args_to_docstring(npds, workflow.run)
        self.doc = npds["Parameters"]
        summary = " ".join(npds["Summary"])
        extended = "\n".join(npds["Extended Summary"])
        self.description = f"{summary}\n\n{extended}"

        hand_written = "\n".join(
            line for line in npds["References"] if ".. footbibliography::" not in line
        ).strip()
        references = [hand_written] if hand_written else []
        references += format_references(
            workflow_citation_keys(type(workflow), pinned=pinned)
        )
        if references:
            ref_text = "\n\n".join(references)
            ref_idx = self.epilog.find("References: \n") + len("References: \n")
            self.epilog = (
                f"{self.epilog[:ref_idx]}{ref_text}\n\n{self.epilog[ref_idx:]}"
            )

        self._output_params = [
            param for param in npds["Parameters"] if "out_" in param[0]
        ]
        self._positional_params = [
            param
            for param in npds["Parameters"]
            if "optional" not in param[1] and "out_" not in param[0]
        ]
        self._optional_params = [
            param for param in npds["Parameters"] if "optional" in param[1]
        ]

        args, defaults = get_args_default(workflow.run)

        output_args = self.add_argument_group("output arguments(optional)")

        len_args = len(args)
        len_defaults = len(defaults)
        nb_positional_variable = 0

        if len_args != len(self.doc):
            raise ValueError(
                f"{self.prog}: the docstring documents {len(self.doc)} parameters "
                f"but there are {len_args} command line arguments. Every argument "
                "must be documented."
            )

        documented_args = [param[0] for param in self.doc]
        if documented_args != args:
            mismatches = "\n".join(
                f"  argument {i}: {arg!r} is documented as {documented!r}"
                for i, (arg, documented) in enumerate(zip(args, documented_args))
                if arg != documented
            )
            raise ValueError(
                f"{self.prog}: docstring parameters are matched to command line "
                "arguments by position, so both must list the same names in the "
                f"same order.\n{mismatches}"
            )

        renamed_params = {}
        for param in getattr(workflow.run, "__deprecated_params__", ()):
            if param.new_name is not None:
                renamed_params.setdefault(param.new_name, []).append(param)

        for i, arg in enumerate(args):
            prefix = ""
            is_optional = i >= len_args - len_defaults
            if is_optional:
                prefix = "--"

            typestr = self.doc[i][1]
            dtype, isnarg = self._select_dtype(typestr)
            help_msg = _strip_rst_markup("\n".join(self.doc[i][2]))

            _args = [f"{prefix}{arg}"]
            _kwargs = {"help": help_msg, "type": dtype, "action": "store"}

            renamed = renamed_params.get(arg, []) if is_optional else []
            _args += [f"--{param.old_name}" for param in renamed]

            if is_optional:
                default_idx = i - (len_args - len_defaults)
                default_val = defaults[default_idx]
                _kwargs["metavar"] = dtype.__name__
                if dtype is bool and default_val is None:
                    _kwargs["action"] = argparse.BooleanOptionalAction
                    _kwargs["default"] = None
                    del _kwargs["type"]
                    del _kwargs["metavar"]
                elif dtype is bool:
                    _kwargs["action"] = "store_true"
                    self.set_defaults(**{arg: False})
                    del _kwargs["type"]
                    del _kwargs["metavar"]
            elif dtype is bool:
                _kwargs["type"] = int
                _kwargs["choices"] = [0, 1]

            if dtype is tuple:
                _kwargs["type"] = str

            if isnarg:
                if is_optional or getattr(workflow, "inputs_are_optional", False):
                    _kwargs["nargs"] = "*"
                else:
                    _kwargs["nargs"] = "+"
                if not is_optional:
                    nb_positional_variable += 1

            if "out_" in arg:
                action = output_args.add_argument(*_args, **_kwargs)
            else:
                if _kwargs["action"] not in (
                    "store_true",
                    argparse.BooleanOptionalAction,
                ):
                    _kwargs["type"] = none_or_dtype(_kwargs["type"])
                action = self.add_argument(*_args, **_kwargs)

            for param in renamed:
                for dashes in ("--", "--no-"):
                    old_option = f"{dashes}{param.old_name}"
                    if old_option in action.option_strings:
                        self._deprecated_options[old_option] = (
                            param,
                            f"{dashes}{param.new_name}",
                        )

        if nb_positional_variable > 1:
            raise ValueError(
                self.prog + " : All positional arguments present"
                " are gathered into a list. It does not make"
                "much sense to have more than one positional"
                " argument with 'variable string' as dtype."
                " Please, ensure that 'variable (type)'"
                " appears only once as a positional argument."
            )

        return self.add_sub_flow_args(workflow.get_sub_runs())

    def add_sub_flow_args(self, sub_flows):
        """Take an array of workflow objects and use introspection to extract
        the parameters, types and docstrings of their run method. Only the
        optional input parameters are extracted for these as they are treated
        as sub workflows.

        Parameters
        ----------
        sub_flows : array of dipy.workflows.workflow.Workflow
            Workflows to inspect.

        Returns
        -------
        sub_flow_optionals : dictionary of all sub workflow optional parameters
        """

        sub_flow_optionals = {}
        for name, flow, short_name in sub_flows:
            sub_flow_optionals[name] = {}
            doc = inspect.getdoc(flow)
            npds = NumpyDocString(doc)
            _doc = npds["Parameters"]

            args, defaults = get_args_default(flow)

            len_args = len(args)
            len_defaults = len(defaults)

            flow_args = self.add_argument_group(f"{name} arguments(optional)")

            for i, arg_name in enumerate(args):
                is_not_optional = i < len_args - len_defaults
                if "out_" in arg_name or is_not_optional:
                    continue

                arg_name = f"{short_name}.{arg_name}"
                sub_flow_optionals[name][arg_name] = None
                prefix = "--"
                typestr = _doc[i][1]
                dtype, isnarg = self._select_dtype(typestr)
                help_msg = _strip_rst_markup("\n".join(_doc[i][2]))

                _args = [f"{prefix}{arg_name}"]
                _kwargs = {
                    "help": help_msg,
                    "type": dtype,
                    "action": "store",
                    "metavar": dtype.__name__,
                }

                default_idx = i - (len_args - len_defaults)
                default_val = defaults[default_idx]
                if dtype is bool and default_val is None:
                    _kwargs["action"] = argparse.BooleanOptionalAction
                    _kwargs["default"] = None
                    del _kwargs["type"]
                    del _kwargs["metavar"]
                elif dtype is bool:
                    _kwargs["action"] = "store_true"
                    self.set_defaults(**{arg_name: False})
                    del _kwargs["type"]
                    del _kwargs["metavar"]

                if dtype is tuple:
                    _kwargs["type"] = str

                if isnarg:
                    _kwargs["nargs"] = "*"

                if _kwargs["action"] not in (
                    "store_true",
                    argparse.BooleanOptionalAction,
                ):
                    _kwargs["type"] = none_or_dtype(_kwargs["type"])
                flow_args.add_argument(*_args, **_kwargs)

        return sub_flow_optionals

    def _select_dtype(self, text):
        """Analyses a docstring parameter line and returns the good argparser
        type.

        Parameters
        ----------
        text : string
            Parameter text line to inspect.

        Returns
        -------
        arg_type : The type found by inspecting the text line.

        is_nargs : Whether or not this argument is nargs
        (arparse's multiple values argument)
        """
        text = text.lower()
        nargs_str = "variable"
        is_nargs = nargs_str in text
        arg_type = None

        if "str" in text:
            arg_type = str
        if "int" in text:
            arg_type = int
        if "float" in text:
            arg_type = float
        if "bool" in text:
            arg_type = bool
        if "tuple" in text:
            arg_type = tuple

        return arg_type, is_nargs

    def get_flow_args(self, args=None, namespace=None):
        """Return the parsed arguments as a dictionary that will be used
        as a workflow's run method arguments.
        """

        ns_args = self.parse_args(args, namespace)
        self._log_deprecated_options(sys.argv[1:] if args is None else args)
        dct = vars(ns_args)
        res = {k: v for k, v in dct.items() if v is not None}
        res.update({k: None for k, v in res.items() if v == "None"})
        return res

    def _log_deprecated_options(self, args):
        """Log the deprecation of each old option name used in ``args``.

        Raises the deprecation error instead once the option has expired.
        """
        for token in args:
            if token == "--":
                break
            if not token.startswith("--"):
                continue
            option = token.split("=", 1)[0]
            if option in self._deprecated_options:
                param, new_option = self._deprecated_options[option]
                logger.warning(
                    check_deprecated_param(
                        param, old_label=option, new_label=new_option
                    )
                )

    @contextlib.contextmanager
    def _hide_deprecated_options(self):
        """Leave the old names of renamed parameters out of usage and help."""
        saved = [(action, action.option_strings) for action in self._actions]
        for action in self._actions:
            action.option_strings = [
                o for o in action.option_strings if o not in self._deprecated_options
            ]
        try:
            yield
        finally:
            for action, option_strings in saved:
                action.option_strings = option_strings

    def format_usage(self):
        with self._hide_deprecated_options():
            return super().format_usage()

    def format_help(self):
        """Generate help message with table-formatted argument sections."""
        with self._hide_deprecated_options():
            return self._format_help()

    def _format_help(self):
        parts = [self.format_usage()]

        if self.description:
            parts.append(self.description)

        for action_group in self._action_groups:
            visible = [
                a for a in action_group._group_actions if a.help != argparse.SUPPRESS
            ]
            if not visible:
                continue

            table_data = {}
            for action in visible:
                if action.option_strings:
                    arg_name = ", ".join(action.option_strings)
                    if action.metavar:
                        arg_name += f" <{action.metavar}>"
                else:
                    arg_name = action.dest
                table_data[arg_name] = action.help or ""

            parts.append(f"{action_group.title}:")
            parts.append(
                format_key_value_table(
                    table_data, "Argument", "Description", sort=False
                )
            )

        if self.epilog:
            parts.append(self.epilog)

        return "\n\n".join(parts) + "\n"

    def update_argument(self, *args, **kargs):
        self.add_argument(*args, **kargs)

    def show_argument(self, dest):
        for act in self._actions[1:]:
            if act.dest == dest:
                logger.info(act)

    def add_epilogue(self):
        pass

    def add_description(self):
        pass

    @property
    def output_parameters(self):
        return self._output_params

    @property
    def positional_parameters(self):
        return self._positional_params

    @property
    def optional_parameters(self):
        return self._optional_params
