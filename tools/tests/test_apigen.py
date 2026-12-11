"""Tests for the API documentation generator used by ``doc/tools``.

The fixtures below build a throwaway package on disk rather than using
``dipy`` itself, so the tests run without the compiled package installed.
"""

import importlib
import importlib.util
from pathlib import Path
import re
import sys
import textwrap
import types

import pytest

_APIGEN = Path(__file__).resolve().parents[2] / "doc" / "tools" / "apigen.py"
_spec = importlib.util.spec_from_file_location("apigen", _APIGEN)
apigen = importlib.util.module_from_spec(_spec)
sys.modules["apigen"] = apigen
_spec.loader.exec_module(apigen)


def write(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding="utf8")


@pytest.fixture
def fakepkg(tmp_path, monkeypatch):
    """An importable package shaped like ``dipy.align``.

    ``fakepkg.sub`` re-exports everything from the private ``fakepkg.sub._impl``
    and from the public ``fakepkg.sub.helpers``, which is the layout that
    produced the private paths in ``objects.inv`` reported in dipy#2290.
    """
    root = tmp_path / "fakepkg"
    write(root / "__init__.py", "")
    write(
        root / "sub" / "__init__.py",
        """
        from fakepkg.sub import helpers
        from fakepkg.sub._impl import Mapper, register, rigid
        from fakepkg.sub.helpers import documented_elsewhere

        __all__ = [
            "Mapper",
            "register",
            "rigid",
            "documented_elsewhere",
            "helpers",
            "_private_name",
        ]

        _private_name = 1
        """,
    )
    write(
        root / "sub" / "_impl.py",
        """
        from functools import partial


        class Mapper:
            pass


        def register(kind=None):
            pass


        rigid = partial(register, kind="rigid")
        """,
    )
    write(
        root / "sub" / "helpers.py",
        """
        def documented_elsewhere():
            pass
        """,
    )
    write(
        root / "edge" / "__init__.py",
        """
        from fractions import Fraction as Ratio

        from fakepkg.edge._extra import cached, caller
        from fakepkg.edge.fast import fast_path
        from fakepkg.hidden.tools import hidden_tool

        __all__ = ["Ratio", "cached", "caller", "fast_path", "hidden_tool"]
        """,
    )
    write(
        root / "edge" / "_extra.py",
        """
        from functools import lru_cache


        class _Caller:
            def __call__(self):
                pass


        caller = _Caller()


        @lru_cache(maxsize=None)
        def cached():
            pass
        """,
    )
    write(
        root / "edge" / "fast.py",
        """
        try:
            from _fakepkg_missing_accel import fast_path
        except ImportError:

            def fast_path():
                pass
        """,
    )
    write(root / "hidden" / "__init__.py", "")
    write(
        root / "hidden" / "tools.py",
        """
        def hidden_tool():
            pass
        """,
    )
    write(root / "setup.py", "raise AssertionError('must never be imported')")
    write(root / "tests" / "__init__.py", "")

    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [n for n in sys.modules if n == "fakepkg" or n.startswith("fakepkg.")]:
        del sys.modules[name]
    importlib.invalidate_caches()
    yield root
    for name in [n for n in sys.modules if n == "fakepkg" or n.startswith("fakepkg.")]:
        del sys.modules[name]


NO_SKIP = ["^$"]


@pytest.fixture
def writer(fakepkg):
    return apigen.ApiDocWriter("fakepkg", object_skip_patterns=NO_SKIP)


def test_private_modules_are_not_discovered(writer):
    """``module_skip_patterns`` has to apply to names found during the walk.

    ``discover_modules`` used to ask ``_survives_exclude`` about the
    ``"package"`` patterns only, so the default ``"\\._"`` rule never ran and
    private modules got their own API page -- the cause of dipy#2290.
    """
    modules = writer.discover_modules()

    assert "fakepkg.sub._impl" not in modules
    assert not [mod for mod in modules if "._" in mod]
    assert "fakepkg.sub" in modules
    assert "fakepkg.sub.helpers" in modules


def test_default_skip_patterns_still_apply(writer):
    modules = writer.discover_modules()

    assert "fakepkg.setup" not in modules
    assert "fakepkg.tests" not in modules


def test_module_skip_patterns_are_honoured(fakepkg):
    writer = apigen.ApiDocWriter(
        "fakepkg", module_skip_patterns=["\\.helpers$"], object_skip_patterns=NO_SKIP
    )

    assert "fakepkg.sub.helpers" not in writer.discover_modules()


def test_reexporting_package_falls_back_to_all(writer):
    """A package whose ``__init__`` only imports has nothing in its own tree.

    Skipping the private module is not enough on its own: without this
    fallback the objects it holds would be documented nowhere.
    """
    functions, classes, constants = writer._parse_module_with_import("fakepkg.sub")

    assert functions == ["register", "rigid"]
    assert classes == ["Mapper"]
    assert constants == []


def test_all_fallback_skips_names_documented_elsewhere(writer):
    """Two names for one object would put a duplicate in ``objects.inv``."""
    functions, _, _ = writer._parse_module_with_import("fakepkg.sub")

    assert "documented_elsewhere" not in functions


def test_all_fallback_skips_submodules_and_private_names(writer):
    """Packages that list submodules in ``__all__`` must not document them."""
    functions, classes, constants = writer._parse_module_with_import("fakepkg.sub")
    found = functions + classes + constants

    assert "helpers" not in found
    assert "_private_name" not in found


def test_all_fallback_respects_object_skip_patterns(fakepkg):
    writer = apigen.ApiDocWriter("fakepkg", object_skip_patterns=["^Mapper$"])
    _, classes, _ = writer._parse_module_with_import("fakepkg.sub")

    assert classes == []


def test_module_with_own_definitions_is_untouched(writer):
    """The fallback only runs when the syntax tree turned up nothing."""
    functions, classes, constants = writer._parse_module_with_import("fakepkg.sub._impl")

    assert functions == ["register", "rigid"]
    assert classes == ["Mapper"]
    assert constants == []


def test_all_fallback_skips_objects_from_other_libraries(writer):
    """``dipy.tracking.Streamlines`` is nibabel's ``ArraySequence``.

    Documenting it under the re-exporting package publishes the other
    library's docstring as if it were ours.
    """
    _, classes, _ = writer._parse_module_with_import("fakepkg.edge")

    assert "Ratio" not in classes


def test_all_fallback_keeps_partials_of_package_functions(writer):
    """A ``partial`` reports ``functools`` as its module; look at ``.func``."""
    functions, _, _ = writer._parse_module_with_import("fakepkg.sub")

    assert "rigid" in functions


def test_all_fallback_does_not_treat_callable_instances_as_functions(writer):
    """Only real functions get ``autofunction``, not any object with __call__."""
    functions, _, _ = writer._parse_module_with_import("fakepkg.edge")

    assert "caller" not in functions


def test_all_fallback_files_wrapped_routines_as_functions(writer):
    """``lru_cache`` returns a routine that is not a ``FunctionType``."""
    functions, _, constants = writer._parse_module_with_import("fakepkg.edge")

    assert "cached" in functions
    assert "cached" not in constants


def test_all_fallback_files_cython_functions_as_functions():
    """Cython functions are neither ``FunctionType`` nor ``BuiltinFunctionType``.

    Needs the compiled ``dipy``, so it is skipped where only ``pytest`` is
    installed.
    """
    distances = pytest.importorskip("dipy.tracking.distances")
    func = distances.add_3vecs
    if type(func).__name__ != "cython_function_or_method":
        pytest.skip(f"add_3vecs is a {type(func).__name__} in this build")

    mod = types.ModuleType("dipy.reexport")
    mod.__all__ = ["add_3vecs"]
    mod.add_3vecs = func
    writer = apigen.ApiDocWriter("dipy", object_skip_patterns=NO_SKIP)
    writer.module_skip_patterns.append("\\.tracking\\.distances$")
    assert "dipy.tracking.distances" not in writer.discover_modules()

    functions, classes, constants = writer._parse_all(mod, re.compile("^$"))

    assert functions == ["add_3vecs"]
    assert classes == constants == []


def test_all_fallback_keeps_names_their_home_page_does_not_document(writer):
    """A public ``__module__`` is not proof the object is documented there.

    ``fast_path`` is defined inside ``try/except ImportError``, which the
    syntax-tree parser of ``fakepkg.edge.fast`` does not look into.
    """
    assert "fast_path" not in writer._parse_module_with_import("fakepkg.edge.fast")[0]

    functions, _, _ = writer._parse_module_with_import("fakepkg.edge")

    assert "fast_path" in functions


def test_all_fallback_keeps_names_from_excluded_packages(fakepkg):
    """A home module removed by ``package_skip_patterns`` gets no page."""
    writer = apigen.ApiDocWriter(
        "fakepkg",
        package_skip_patterns=["\\.tests$", "\\.setup$", "^\\.hidden"],
        object_skip_patterns=NO_SKIP,
    )
    assert "fakepkg.hidden.tools" not in writer.discover_modules()

    functions, _, _ = writer._parse_module_with_import("fakepkg.edge")

    assert "hidden_tool" in functions
