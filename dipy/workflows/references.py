import ast
import importlib
import inspect
import textwrap

from dipy.utils.bibliography import cited_keys

_UNKNOWN = object()


class _Prune(ast.NodeTransformer):
    """Drop the branches of a workflow that its pinned arguments rule out."""

    def __init__(self, pinned):
        self.pinned = pinned
        self.selectors = {}

    def _evaluate(self, expr):
        """Evaluate an expression of pinned names.

        Parameters
        ----------
        expr : ast.expr
            Expression to evaluate.

        Returns
        -------
        object
            Its value; ``_UNKNOWN`` when it uses unpinned names or raises.
        """
        names = {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}
        if not names or not names <= self.pinned.keys():
            return _UNKNOWN
        code = compile(ast.Expression(expr), "<pinned>", "eval")
        try:
            return eval(code, {"__builtins__": {}}, self.pinned)
        except Exception:
            return _UNKNOWN

    def _branch(self, node):
        """Select the branch of a conditional that the pinned arguments take.

        Parameters
        ----------
        node : ast.If or ast.IfExp
            Conditional to evaluate.

        Returns
        -------
        str or None
            ``"body"`` or ``"orelse"``; None when the test cannot be evaluated.
        """
        test = self._evaluate(node.test)
        if test is _UNKNOWN:
            return None
        return "body" if test else "orelse"

    def visit_Module(self, node):
        indexed = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                value = self._evaluate(sub.slice)
                if value is not _UNKNOWN:
                    self.selectors[sub.value.id] = value
                    indexed.add(id(sub.value))
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Name)
                and isinstance(sub.ctx, ast.Load)
                and id(sub) not in indexed
            ):
                self.selectors.pop(sub.id, None)
        return self.generic_visit(node)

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

    def visit_Assign(self, node):
        """Keep the entry of an assigned dict that a pinned subscript selects."""
        node = self.generic_visit(node)
        if not isinstance(node.value, ast.Dict):
            return node
        table = node.value
        keys = [k.value if isinstance(k, ast.Constant) else None for k in table.keys]
        for target in node.targets:
            selected = self.selectors.get(getattr(target, "id", None), _UNKNOWN)
            if selected is not _UNKNOWN and selected in keys:
                i = keys.index(selected)
                table.keys, table.values = [table.keys[i]], [table.values[i]]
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


def _resolve(node, scope):
    """Look up a name or a dotted module attribute in a namespace.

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
    """List the library functions and classes outside ``dipy.workflows`` a flow uses.

    Names resolve in the flow's module and its method-level imports, also through
    module attributes. Unimportable modules are skipped.

    Parameters
    ----------
    flow : type
        Workflow class.
    pinned : dict
        Argument values fixed by the command line.

    Returns
    -------
    list
        Functions and classes found.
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
        Keys cited by ``flow.run`` and by the library code it uses, including the
        ``__init__`` docstrings of the classes.
    """
    keys = cited_keys(inspect.getdoc(flow.run))
    for obj in _called_library_objects(flow, pinned or {}):
        keys |= cited_keys(inspect.getdoc(obj))
        if inspect.isclass(obj):
            keys |= cited_keys(inspect.getdoc(obj.__init__))
    return keys
