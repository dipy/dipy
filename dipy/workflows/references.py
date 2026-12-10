import ast
from functools import cache
import importlib
import inspect
from pathlib import Path
import re
import textwrap

_BIBLIOGRAPHY = (
    Path(__file__).resolve().parents[1] / "data" / "files" / "references.bib"
)
_FOOTCITE = re.compile(r":footcite:(?:[pt]:)?`([^`]+)`")
_ENTRY = re.compile(r"^@\w+\{([^,\s]+),\n(.*?)\n\}", re.DOTALL | re.MULTILINE)
_FIELD_START = re.compile(r"(\w+)\s*=\s*\{")
_VENUES = ("journal", "booktitle", "howpublished", "school", "publisher")
_ACCENT = re.compile(r"\\(?:['\"`^~=.]|[cuvHkr](?=[\s{]))\s*(?:\{(\w)\}|(\w))")
_LETTERS = {r"\o{}": "ø", r"{\o}": "ø", r"\O{}": "Ø", r"{\O}": "Ø", r"$\ast$": "*"}


class _Prune(ast.NodeTransformer):
    """Drop the branches of a workflow that its pinned arguments rule out."""

    def __init__(self, pinned):
        self.pinned = pinned

    def _branch(self, node):
        """Select the branch of a conditional that the pinned arguments take.

        Parameters
        ----------
        node : ast.If or ast.IfExp
            Conditional to evaluate.

        Returns
        -------
        str or None
            ``"body"`` or ``"orelse"``; None when the test uses unpinned names or
            cannot be evaluated.
        """
        names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
        if not names or not names <= self.pinned.keys():
            return None
        test = compile(ast.Expression(node.test), "<test>", "eval")
        try:
            return "body" if eval(test, {"__builtins__": {}}, self.pinned) else "orelse"
        except Exception:
            return None

    def visit_If(self, node):
        branch = self._branch(node)
        if branch is None:
            return self.generic_visit(node)
        return self.generic_visit(ast.Module(getattr(node, branch), [])).body

    def visit_IfExp(self, node):
        branch = self._branch(node)
        if branch is None:
            return self.generic_visit(node)
        return self.visit(getattr(node, branch))

    def visit_Dict(self, node):
        """Keep the entry a pinned value selects; matches any dict by its keys."""
        node = self.generic_visit(node)
        keys = [k.value if isinstance(k, ast.Constant) else None for k in node.keys]
        if all(isinstance(k, str) for k in keys):
            for value in self.pinned.values():
                if value in keys:
                    i = keys.index(value)
                    node.keys, node.values = [node.keys[i]], [node.values[i]]
                    break
        return node


def pinned_arguments(extra_args):
    """Return the values a command line fixes for workflow arguments.

    Parameters
    ----------
    extra_args : dict or None
        Argument specifications given to ``run_flow``.

    Returns
    -------
    dict
        Argument name to its default value.
    """
    return {name: spec["default"] for name, spec in (extra_args or {}).items()}


def _cited_keys(doc):
    """Return the bibliography keys cited with ``footcite`` in a docstring.

    Parameters
    ----------
    doc : str or None
        Docstring to search.

    Returns
    -------
    set of str
        Bibliography keys.
    """
    return {
        key.strip() for keys in _FOOTCITE.findall(doc or "") for key in keys.split(",")
    }


def _resolve(node, scope):
    """Look up a name, or a dotted attribute of modules, in a namespace.

    Parameters
    ----------
    node : ast.AST
        Expression to resolve.
    scope : dict
        Name to object.

    Returns
    -------
    object or None
        None when ``node`` is neither form or the lookup fails.
    """
    if isinstance(node, ast.Name):
        return scope.get(node.id)
    if isinstance(node, ast.Attribute):
        owner = _resolve(node.value, scope)
        if inspect.ismodule(owner):
            return getattr(owner, node.attr, None)
    return None


def _called_library_objects(flow, pinned):
    """List the DIPY library functions and classes a workflow class refers to.

    Names resolve in the workflow's module and its method-level imports, and
    through module attributes such as ``mapmri.MapmriModel``. Unimportable
    modules are skipped; a class without source refers to nothing.

    Parameters
    ----------
    flow : type
        Workflow class.
    pinned : dict
        Argument values fixed by the command line.

    Returns
    -------
    list
        Objects defined outside ``dipy.workflows``.
    """
    try:
        source = inspect.getsource(flow)
    except OSError:
        return []
    flow_module = importlib.import_module(flow.__module__)
    scope = dict(vars(flow_module))
    tree = _Prune(pinned).visit(ast.parse(textwrap.dedent(source)))
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.ImportFrom):
            name = "." * node.level + (node.module or "")
            try:
                module = importlib.import_module(name, flow_module.__package__)
            except ImportError:
                continue
            for alias in node.names:
                scope[alias.asname or alias.name] = getattr(module, alias.name, None)

    objects = (
        _resolve(node, scope)
        for node in nodes
        if isinstance(node, (ast.Name, ast.Attribute))
    )
    return [
        obj
        for obj in objects
        if (inspect.isroutine(obj) or inspect.isclass(obj))
        and (obj.__module__ or "").startswith("dipy.")
        and not obj.__module__.startswith("dipy.workflows")
    ]


def workflow_citation_keys(flow, *, pinned=None):
    """Collect the bibliography keys of a workflow.

    Parameters
    ----------
    flow : type
        Workflow class.
    pinned : dict, optional
        Argument values fixed by the command line, from `pinned_arguments`.

    Returns
    -------
    set of str
        Keys cited by ``flow.run`` and by the library code it uses.
    """
    keys = _cited_keys(inspect.getdoc(flow.run))
    for obj in _called_library_objects(flow, pinned or {}):
        keys |= _cited_keys(inspect.getdoc(obj))
    return keys


def _parse_fields(body):
    """Split the body of a BibTeX entry into a dict of brace-delimited fields.

    Parameters
    ----------
    body : str
        Text of the entry after its key.

    Returns
    -------
    dict
        Field name to value.
    """
    fields = {}
    pos = 0
    while match := _FIELD_START.search(body, pos):
        depth, pos = 1, match.end()
        while depth:
            depth += (body[pos] == "{") - (body[pos] == "}")
            pos += 1
        fields[match.group(1)] = " ".join(body[match.end() : pos - 1].split())
    return fields


@cache
def _load_bibliography():
    """Parse the bibliography file into a dict of its entries' fields."""
    text = _BIBLIOGRAPHY.read_text(encoding="utf-8")
    return {key: _parse_fields(body) for key, body in _ENTRY.findall(text)}


def _plain(text):
    """Strip BibTeX accents, math and braces from a field value.

    Parameters
    ----------
    text : str
        Field value.

    Returns
    -------
    str
        Plain text.
    """
    for latex, letter in _LETTERS.items():
        text = text.replace(latex, letter)
    text = _ACCENT.sub(lambda m: m[1] or m[2], text).replace("\\&", "&")
    return text.replace("$", "").replace("{", "").replace("}", "")


def _sentence(text):
    """End a plain-text field with a period unless it has end punctuation.

    Parameters
    ----------
    text : str
        Plain-text field.

    Returns
    -------
    str
        Punctuated text.
    """
    return text if text.endswith((".", "?", "!")) else f"{text}."


def format_references(keys):
    """Format bibliography entries as plain text citations.

    Parameters
    ----------
    keys : iterable of str
        Keys of ``dipy/data/files/references.bib``.

    Returns
    -------
    list of str
        One citation per key, sorted by key; keys missing from the bibliography
        are skipped.
    """
    bibliography = _load_bibliography()
    citations = []
    for key in sorted(keys):
        fields = bibliography.get(key)
        if fields is None:
            continue
        authors = [
            _plain(a) for a in re.split(r"\s+and\s+", fields.get("author", "")) if a
        ]
        if len(authors) > 3:
            authors = [f"{authors[0]} et al."]
        byline = ", ".join(authors)
        if "year" in fields:
            byline = f"{byline} ({fields['year']})".strip()
        parts = [_sentence(byline)] if byline else []
        if "title" in fields:
            parts.append(_sentence(_plain(fields["title"])))
        venue = next((fields[n] for n in _VENUES if n in fields), "")
        if venue:
            parts.append(_sentence(_plain(venue)))
        if fields.get("url"):
            parts.append(fields["url"].replace("\\_", "_"))
        if parts:
            citations.append(" ".join(parts))
    return citations
