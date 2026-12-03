"""Attempt to generate templates for module reference with Sphinx.

To include extension modules, first identify them as valid in the
``_uri2path`` method, then handle them in the ``_parse_module_with_import``
script.

Notes
-----
This parsing is based on the import and introspection of modules.
Previously functions and classes were found by parsing the text of .py files.

Extension modules should be discovered and included as well.

This is a modified version of a script originally shipped with the PyMVPA
project, then adapted for use first in NIPY and then in skimage. PyMVPA
is an MIT-licensed project.

"""

import ast
from functools import partial
from importlib import import_module
from inspect import getmodule, ismethod
import os
import re
from types import BuiltinFunctionType, FunctionType, ModuleType

# suppress print statements (warnings for empty files)
DEBUG = True


class ApiDocWriter:
    """Automatic detection and parsing of API docs to Sphinx-parsable reST format."""

    # only separating first two levels
    rst_section_levels = ["*", "=", "-", "~", "^"]

    def __init__(
        self,
        package_name,
        rst_extension=".rst",
        package_skip_patterns=None,
        module_skip_patterns=None,
        object_skip_patterns=None,
        other_defines=True,
    ):
        r"""Initialize package for parsing.

        Parameters
        ----------
        package_name : string
            Name of the top-level package.  *package_name* must be the
            name of an importable package
        rst_extension : string, optional
            Extension for reST files, default '.rst'
        package_skip_patterns : None or sequence of {strings, regexps}
            Sequence of strings giving URIs of packages to be excluded
            Operates on the package path, starting at (including) the
            first dot in the package path, after *package_name* - so,
            if *package_name* is ``sphinx``, then ``sphinx.util`` will
            result in ``.util`` being passed for searching by these
            regexps.  If is None, gives default. Default is:
            ['\.tests$']
        module_skip_patterns : None or sequence
            Sequence of strings giving URIs of modules to be excluded
            Operates on the module name including preceding URI path,
            back to the first dot after *package_name*.  For example
            ``sphinx.util.console`` results in the string to search of
            ``.util.console``
            If is None, gives default. Default is:
            ['\.setup$', '\._']
        object_skip_patterns: None or sequence of {strings, regexps}
            skip some specific class or function
        other_defines : {True, False}, optional
            Whether to include classes and functions that are imported in a
            particular module but not defined there.

        """
        if package_skip_patterns is None:
            package_skip_patterns = ["\\.tests$"]
        if module_skip_patterns is None:
            module_skip_patterns = ["\\.setup$", "\\._"]
        if object_skip_patterns is None:
            object_skip_patterns = []

        self.root_path = ""
        self.written_modules = None
        self._package_name = None
        self.package_name = package_name
        self.rst_extension = rst_extension
        self.package_skip_patterns = package_skip_patterns
        self.module_skip_patterns = module_skip_patterns
        self.object_skip_patterns = object_skip_patterns
        self.other_defines = other_defines
        self._parsing_all = set()

    def get_package_name(self):
        return self._package_name

    def set_package_name(self, package_name):
        """Set package_name.

        >>> docwriter = ApiDocWriter('sphinx')
        >>> import sphinx
        >>> docwriter.root_path == sphinx.__path__[0]
        True
        >>> docwriter.package_name = 'docutils'
        >>> import docutils
        >>> docwriter.root_path == docutils.__path__[0]
        True

        """
        # It's also possible to imagine caching the module parsing here
        self._package_name = package_name
        root_module = self._import(package_name)
        if root_module.__path__:
            self.root_path = root_module.__path__[-1]

        if not self.root_path or 'editable_loader' in self.root_path.lower():
            self.root_path = os.path.dirname(root_module.__file__)
        self.written_modules = None

    package_name = property(
        get_package_name, set_package_name, None, "get/set package_name"
    )

    @staticmethod
    def _import(name):
        """Import namespace package."""
        mod = __import__(name)
        components = name.split(".")
        for comp in components[1:]:
            mod = getattr(mod, comp)
        return mod

    @staticmethod
    def _get_object_name(line):
        """Get second token in line.

        Examples
        --------
        >>> docwriter = ApiDocWriter('sphinx')
        >>> docwriter._get_object_name("  def func():  ")
        'func'
        >>> docwriter._get_object_name("  class Klass:  ")
        'Klass'
        >>> docwriter._get_object_name("  class Klass:  ")
        'Klass'

        """
        name = line.split()[1].split("(")[0].strip()
        # in case we have classes which are not derived from object
        # ie. old style classes
        return name.rstrip(":")

    def _uri2path(self, uri):
        """Convert uri to absolute filepath.

        Parameters
        ----------
        uri : string
            URI of python module to return path for

        Returns
        -------
        path : None or string
            Returns None if there is no valid path for this URI
            Otherwise returns absolute file system path for URI

        Examples
        --------
        >>> docwriter = ApiDocWriter('sphinx')
        >>> import sphinx
        >>> modpath = sphinx.__path__[0]
        >>> res = docwriter._uri2path('sphinx.builder')
        >>> res == os.path.join(modpath, 'builder.py')
        True
        >>> res = docwriter._uri2path('sphinx')
        >>> res == os.path.join(modpath, '__init__.py')
        True
        >>> docwriter._uri2path('sphinx.does_not_exist')

        """
        if uri == self.package_name:
            return os.path.join(self.root_path, "__init__.py")
        path = uri.replace(self.package_name + ".", "")
        path = path.replace(".", os.path.sep)
        path = os.path.join(self.root_path, path)
        # XXX maybe check for extensions as well?
        if os.path.exists(path + ".py"):  # file
            path += ".py"
        elif os.path.exists(path + ".pyx"):  # file
            path += ".pyx"
        elif os.path.exists(os.path.join(path, "__init__.py")):
            path = os.path.join(path, "__init__.py")
        else:
            return None
        return path

    def _path2uri(self, dirpath):
        """Convert directory path to uri."""
        package_dir = self.package_name.replace(".", os.path.sep)
        relpath = dirpath.replace(self.root_path, package_dir)
        if relpath.startswith(os.path.sep):
            relpath = relpath[1:]
        return relpath.replace(os.path.sep, ".")

    def _parse_module(self, uri):
        """Parse module defined in *uri*."""
        filename = self._uri2path(uri)
        if filename is None:
            print(filename, "erk")
            # nothing that we could handle here.
            return ([], [])

        f = open(filename, "rt")
        functions, classes = self._parse_lines(f)
        f.close()
        return functions, classes

    def _parse_module_with_import(self, uri):
        """Look for functions and classes in an importable module.

        Parameters
        ----------
        uri : str
            The name of the module to be parsed. This module needs to be
            importable.

        Returns
        -------
        functions : list of str
            A list of (public) function names in the module.
        classes : list of str
            A list of (public) class names in the module.
        constants : list of str
            A list of (public) constant names in the module.

        """
        mod = import_module(uri)
        patterns = f"(?:{'|'.join(self.object_skip_patterns)})"
        pat = re.compile(patterns)

        if mod.__file__.endswith('.py'):
            with open(mod.__file__, encoding="utf8") as fi:
                node = ast.parse(fi.read())

            functions = []
            classes = []
            constants = []
            for n in node.body:
                if not hasattr(n, "name"):
                    if not isinstance(n, ast.Assign):
                        continue

                if isinstance(n, ast.ClassDef):
                    if n.name.startswith("_") or pat.search(n.name):
                        continue
                    classes.append(n.name)
                elif isinstance(n, ast.FunctionDef):
                    if n.name.startswith("_") or pat.search(n.name):
                        continue
                    functions.append(n.name)
                # Specific condition for vtk and fury
                elif isinstance(n, ast.Assign):
                    try:
                        if isinstance(n.value, ast.Call):
                            if hasattr(n.targets[0], "id"):
                                func_name = n.targets[0].id
                            else:
                                continue

                            if func_name.startswith("_") or pat.search(func_name) or  \
                               isinstance(n.targets[0], ast.Tuple):
                                continue
                            if not callable(getattr(mod, func_name, None)):
                                continue
                            if isinstance(n.value, (ast.Constant, ast.Dict, ast.Tuple)):
                                constants.append(n.targets[0].id)
                                continue
                            functions.append(n.targets[0].id)
                        elif hasattr(n.value, "attr"):
                            if n.value.attr.startswith("vtk"):
                                classes.append(n.targets[0].id)
                    except Exception as e:
                        print(mod.__file__)
                        print(n.lineno)
                        print(n.targets[0])
                        print(str(e))

            is_package = os.path.basename(mod.__file__) == "__init__.py"
            if is_package and not (functions or classes or constants):
                functions, classes, constants = self._parse_all(mod, pat)

            return functions, classes, constants
        else:
            # find all public objects in the module.
            obj_strs = [obj for obj in dir(mod) if not obj.startswith("_")]
            functions = []
            classes = []
            constants = []
            for obj_str in obj_strs:
                # Apply object_skip_patterns (same as the .py AST path above)
                if pat.search(obj_str):
                    continue
                # find the actual object from its string representation
                if obj_str not in mod.__dict__:
                    continue
                obj = mod.__dict__[obj_str]
                # Check if function / class defined in module
                if not self.other_defines and not getmodule(obj) == mod:
                    continue
                # figure out if obj is a function or class
                if (hasattr(obj, "func_name") or isinstance(obj, BuiltinFunctionType) or
                   ismethod(obj) or isinstance(obj, FunctionType)):
                    functions.append(obj_str)
                else:
                    try:
                        issubclass(obj, object)
                        classes.append(obj_str)
                    except TypeError:
                        # not a function or class
                        pass
            return functions, classes, constants

    def _parse_lines(self, linesource):
        """Parse lines of text for functions and classes."""
        functions = []
        classes = []
        for line in linesource:
            if line.startswith("def ") and line.count("("):
                # exclude private stuff
                name = self._get_object_name(line)
                if not name.startswith("_"):
                    functions.append(name)
            elif line.startswith("class "):
                # exclude private stuff
                name = self._get_object_name(line)
                if not name.startswith("_"):
                    classes.append(name)
            else:
                pass
        functions.sort()
        classes.sort()
        return functions, classes

    def generate_api_doc(self, uri):
        """Make autodoc documentation template string for a module.

        Parameters
        ----------
        uri : string
            python location of module - e.g 'sphinx.builder'

        Returns
        -------
        head : string
            Module name, table of contents.
        body : string
            Function and class docstrings.

        """
        # get the names of all classes and functions
        functions, classes, constants = self._parse_module_with_import(uri)
        if not len(functions) and not len(classes) and DEBUG:
            # Only warn if module has no docstring either
            try:
                from importlib import import_module
                mod = import_module(uri)
                if not getattr(mod, "__doc__", None) or not mod.__doc__.strip():
                    print("WARNING: Empty -", uri)  # dbg
            except Exception:
                print("WARNING: Empty -", uri)  # dbg

        # Make a shorter version of the uri that omits the package name for
        # titles
        uri_short = re.sub(r"^%s\." % self.package_name, "", uri)

        head = ".. AUTO-GENERATED FILE -- DO NOT EDIT!\n\n"
        body = ""

        # Set the chapter title to read 'module' for all modules except for the
        # main packages
        if "." in uri_short:
            title = "Module: :mod:`" + uri_short + "`"
            head += title + "\n" + self.rst_section_levels[2] * len(title)
        else:
            title = ":mod:`" + uri_short + "`"
            head += title + "\n" + self.rst_section_levels[1] * len(title)

        head += "\n.. automodule:: " + uri + "\n"

        head += "\n.. currentmodule:: " + uri + "\n"

        body += "\n.. currentmodule:: " + uri + "\n\n"

        for c in constants:
            # must NOT exclude from index to keep cross-refs working
            body += c + "\n"
            body += self.rst_section_levels[3] * len(c) + "\n"
            body += "\n.. autodata:: " + c + "\n"
            body += "   :no-value:\n"
            body += "   :annotation:\n"

            body += "\n\n"

        for c in classes:
            body += f"\n:class:`{c}`\n{self.rst_section_levels[3] * (len(c) + 9)}\n\n"
            body += "\n.. autoclass:: " + c + "\n"
            # must NOT exclude from index to keep cross-refs working
            body += "  :members:\n" "  :show-inheritance:\n" "\n"
        head += ".. autosummary::\n\n"
        for f in constants + classes + functions:
            head += "   " + f + "\n"
        head += "\n\n"

        for f in functions:
            # must NOT exclude from index to keep cross-refs working
            body += f + "\n"
            body += self.rst_section_levels[3] * len(f) + "\n"
            body += "\n.. autofunction:: " + f + "\n"
            body += "\n\n"

        return head, body

    def _parse_all(self, mod, pat):
        """Classify the names a module re-exports through ``__all__``.

        Used for packages whose ``__init__.py`` only imports from submodules,
        so that their public API is documented under the name callers import
        rather than under the private module where the objects are defined.

        Parameters
        ----------
        mod : module
            The imported module.
        pat : compiled regexp
            The ``object_skip_patterns`` matcher.

        Returns
        -------
        functions : list of str
        classes : list of str
        constants : list of str

        """
        functions = []
        classes = []
        constants = []
        self._parsing_all.add(mod.__name__)
        try:
            for name in getattr(mod, "__all__", []):
                if name.startswith("_") or pat.search(name):
                    continue
                obj = getattr(mod, name, None)
                if obj is None or isinstance(obj, ModuleType):
                    continue
                home = getattr(obj.func if isinstance(obj, partial) else obj,
                               "__module__", None)
                if isinstance(home, str):
                    if not (home == self.package_name
                            or home.startswith(f"{self.package_name}.")):
                        continue
                    if self._documents(home, getattr(obj, "__name__", name)):
                        continue
                if isinstance(obj, type):
                    classes.append(name)
                elif isinstance(obj, (FunctionType, BuiltinFunctionType, partial)):
                    functions.append(name)
                else:
                    constants.append(name)
        finally:
            self._parsing_all.discard(mod.__name__)
        return functions, classes, constants

    def _documents(self, uri, name):
        """Return True if the page generated for module *uri* documents *name*.

        Parameters
        ----------
        uri : str
            Dotted module name.
        name : str
            Object name to look for on that module's page.

        Returns
        -------
        bool
            False when *uri* gets no page (private, or removed by a skip
            pattern), when its parser does not emit *name*, or when *uri* is
            the module currently being classified.

        """
        if uri in self._parsing_all or uri not in self.discover_modules():
            return False
        functions, classes, constants = self._parse_module_with_import(uri)
        return name in functions or name in classes or name in constants

    def _survives_exclude(self, matchstr, match_type):
        r"""Return True if *matchstr* does not match patterns.

        ``self.package_name`` removed from front of string if present

        Examples
        --------
        >>> dw = ApiDocWriter('sphinx')
        >>> dw._survives_exclude('sphinx.okpkg', 'package')
        True
        >>> dw.package_skip_patterns.append('^\\.badpkg$')
        >>> dw._survives_exclude('sphinx.badpkg', 'package')
        False
        >>> dw._survives_exclude('sphinx.badpkg', 'module')
        True
        >>> dw._survives_exclude('sphinx.badmod', 'module')
        True
        >>> dw.module_skip_patterns.append('^\\.badmod$')
        >>> dw._survives_exclude('sphinx.badmod', 'module')
        False

        """
        if match_type == "module":
            patterns = self.module_skip_patterns
        elif match_type == "package":
            patterns = self.package_skip_patterns
        else:
            raise ValueError(f"Cannot interpret match type '{match_type}'")
        # Match to URI without package name
        L = len(self.package_name)
        if matchstr[:L] == self.package_name:
            matchstr = matchstr[L:]
        for pat in patterns:
            try:
                _ = pat.search
            except AttributeError:
                pat = re.compile(pat)
            if pat.search(matchstr):
                return False

        return True

    def discover_modules(self):
        r"""Return module sequence discovered from ``self.package_name``.

        Parameters
        ----------
        None

        Returns
        -------
        mods : sequence
            Sequence of module names within ``self.package_name``

        Examples
        --------
        >>> dw = ApiDocWriter('sphinx')
        >>> mods = dw.discover_modules()
        >>> 'sphinx.util' in mods
        True
        >>> dw.package_skip_patterns.append('\.util$')
        >>> 'sphinx.util' in dw.discover_modules()
        False

        """
        modules = [self.package_name]
        # raw directory parsing
        for dirpath, dirnames, filenames in os.walk(self.root_path):
            # Check directory names for packages
            root_uri = self._path2uri(os.path.join(self.root_path, dirpath))

            # Normally, we'd only iterate over dirnames, but since
            # dipy does not import a whole bunch of modules we'll
            # include those here as well (the *.py filenames).
            filenames = [os.path.splitext(f)[0] for f in filenames
                         if (f.endswith(".py") and not f.startswith("__init__")) or
                         f.endswith(".pyx")]

            for subpkg_name in dirnames + filenames:
                package_uri = ".".join((root_uri, subpkg_name))
                package_path = self._uri2path(package_uri)
                if (
                    package_path
                    and self._survives_exclude(package_uri, "package")
                    and self._survives_exclude(package_uri, "module")
                ):
                    modules.append(package_uri)

        return sorted(modules)

    def write_modules_api(self, modules, outdir):
        # upper-level modules
        ulms = [
            ".".join(m.split(".")[:2]) if m.count(".") >= 1 else m.split(".")[0]
            for m in modules
        ]

        from collections import OrderedDict

        module_by_ulm = OrderedDict()

        for v, k in zip(modules, ulms):
            if k in module_by_ulm:
                module_by_ulm[k].append(v)
            else:
                module_by_ulm[k] = [v]

        written_modules = []

        for ulm, mods in module_by_ulm.items():
            print(f"Generating docs for {ulm}:")
            document_head = []
            document_body = []

            for m in mods:
                print(f"  -> {m}")
                head, body = self.generate_api_doc(m)

                document_head.append(head)
                document_body.append(body)

            out_module = ulm + self.rst_extension
            outfile = os.path.join(outdir, out_module)
            fileobj = open(outfile, "wt")

            fileobj.writelines(document_head + document_body)
            fileobj.close()
            written_modules.append(out_module)

        self.written_modules = written_modules

    def write_api_docs(self, outdir):
        """Generate API reST files.

        Parameters
        ----------
        outdir : string
            Directory name in which to store files
            We create automatic filenames for each module

        Returns
        -------
        None

        Notes
        -----
        Sets self.written_modules to list of written modules

        """
        if not os.path.exists(outdir):
            os.mkdir(outdir)
        # compose list of modules
        modules = self.discover_modules()
        self.write_modules_api(modules, outdir)

    def write_index(self, outdir, froot="gen", relative_to=None):
        """Make a reST API index file from written files.

        Parameters
        ----------
        path : string
            Filename to write an index to
        outdir : string
            Directory to which to write generated index file
        froot : string, optional
            root (filename without extension) of filename to write to
            Defaults to 'gen'.  We add ``self.rst_extension``.
        relative_to : string
            path to which written filenames are relative.  This
            component of the written file path will be removed from
            outdir, in the generated index.  Default is None, meaning,
            leave the path as it is.

        """
        if self.written_modules is None:
            raise ValueError("No modules written")
        # Get full filename path
        path = os.path.join(outdir, froot + self.rst_extension)
        # Path written into index is relative to rootpath
        if relative_to is not None:
            relpath = (outdir + os.path.sep).replace(relative_to + os.path.sep, "")
        else:
            relpath = outdir
        idx = open(path, "wt")
        w = idx.write
        w(".. AUTO-GENERATED FILE -- DO NOT EDIT!\n\n")

        title = "API Reference"
        w(title + "\n")
        w("=" * len(title) + "\n\n")
        w(".. toctree::\n\n")
        for f in self.written_modules:
            w("   %s\n" % os.path.join(relpath, f))
        idx.close()
