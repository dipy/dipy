"""pytest initialization."""

import importlib
import os
import re
import warnings

import numpy as np
import pytest

""" Set numpy print options to "legacy" for new versions of numpy
 If imported into a file, pytest will run this before any doctests.

References
----------
https://github.com/numpy/numpy/commit/710e0327687b9f7653e5ac02d222ba62c657a718
https://github.com/numpy/numpy/commit/734b907fc2f7af6e40ec989ca49ee6d87e21c495
https://github.com/nipy/nibabel/pull/556
"""

os.environ["RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO"] = "0"

np.set_printoptions(legacy="1.13")

warnings.simplefilter(action="default", category=FutureWarning)
# List of files that pytest should ignore
collect_ignore = ["testing/decorators.py", "bench*.py", "**/benchmarks/*"]


def pytest_addoption(parser):
    parser.addoption(
        "--warnings-as-errors",
        action="store_true",
        help="Make all uncaught warnings into errors.",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "network: test that downloads data unless it is already in DIPY_HOME",
    )


def _have_werrors(config):
    """Return True if warnings should be treated as errors."""
    if config.getoption("--warnings-as-errors", False):
        return True
    return os.environ.get("DIPY_WERRORS", "").lower() in ("1", "true")


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    if _have_werrors(session.config):
        # Check if there were any warnings during the test session
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter and reporter.stats.get("warnings", None):
            session.exitstatus = 2


@pytest.hookimpl
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    have_werrors = _have_werrors(config)
    have_warnings = terminalreporter.stats.get("warnings", None)
    if have_warnings and have_werrors:
        terminalreporter.ensure_newline()
        terminalreporter.section("Werrors", sep="=", red=True, bold=True)
        terminalreporter.line(
            "Warnings as errors: Activated. \n"
            f"{len(have_warnings)} warnings were raised and "
            "treated as errors. \n"
        )


def pytest_collect_file(parent, file_path):
    if file_path.suffix in [".pyx", ".so"] and file_path.name.startswith("test"):
        return PyxFile.from_parent(parent, path=file_path)


class PyxFile(pytest.File):
    def collect(self):
        try:
            path_str = self.path.as_posix()
            match = re.search(r"(dipy/[^\/]+/tests/test_\w+)", path_str)
            mod_name = match.group(1) if match else None
            if mod_name is None:
                raise PyxException(f"Could not find test module for {self.path}.")
            mod_name = mod_name.replace("/", ".")
            mod = importlib.import_module(mod_name)
            for name in dir(mod):
                item = getattr(mod, name)
                if callable(item) and name.startswith("test_"):
                    yield PyxItem.from_parent(self, name=name, test_func=item, mod=mod)
        except ImportError as e:
            msg = (
                f"Import failed for {self.path}. Make sure you cython file "
                "has been compiled."
            )
            raise PyxException(msg, self.path, 0) from e


class PyxItem(pytest.Item):
    def __init__(self, *, test_func, mod, **kwargs):
        super().__init__(**kwargs)
        self.mod = mod
        self.test_func = test_func
        self.own_markers.extend(getattr(test_func, "pytestmark", []))

    def runtest(self):
        """Called to execute the test item."""
        self.test_func()

    def repr_failure(self, excinfo):
        """Called when self.runtest() raises an exception."""
        return excinfo.value.args[0]

    def reportinfo(self):
        return self.path, 0, f"test: {self.name}"


class PyxException(Exception):
    """Custom exception for error reporting."""
