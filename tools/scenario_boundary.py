# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Count the sites in each benchmark module that break a rule of the scenario
boundary, and fail when a count rises above tests/fixtures/boundary_census.json.

A benchmark module is a file of src/prism_bench/scenarios/ other than base.py and
the registry, __init__.py. Each rule reads the module's syntax tree:

- verdict: a call or a `raise` of `VerifyMismatch` or of a subclass of it that the
  module defines, or such a class passed to a call other than `isinstance`,
  `issubclass`, `cast`, and `setattr` with a literal name, each through a reference,
  as a use says below, and a call that passes `ErrorKind.VERIFY_MISMATCH`, as
  `ScenarioError(ErrorKind.VERIFY_MISMATCH, ...)` does.
- comm: in `verify`, `exchange`, or `judge` of a scenario class, which is a class
  that the registry's `REGISTRY` names or a class of the module that a base of one
  names, or in a function, lambda, or method that one of them names, each read of
  the comm, of a context's `step`, which meets every rank as the comm does, or of
  a member of either where no read inside it is one, such as `ctx.comm`,
  `ctx.step`, `getattr(x, "comm")`, or an attribute or a module global bound to
  `ctx.comm.gather`, and each `cast` to `RunContext` or a comm type. A method of
  another class is no root, even under one of those names, and joins the closure
  only when a member of the closure names it. A name names each function bound to
  it and what each value bound to it names, and an attribute names each method,
  and what each value bound to an attribute of its name names, on any object. A
  value names each lambda in it and what each name and attribute in it names,
  other than a callee, whose result the value holds instead. The `comm` of a
  module that an import binds is no comm. Anywhere in the module, a context, its
  comm, or a member of the comm kept past the call that received it: assigned to
  an attribute, a subscript, or a global, added to one by a method that `ADDS`
  names, passed to `setattr`, or held so by a lambda, a nested function, a
  container, a `partial`, an instance of a class of the module, or a `cast`, and
  the annotation of an attribute, a class field, or a module global that declares
  one. A parameter named `ctx` or `comm` holds one whatever its annotation, and a
  context or comm type counts under every name that a binding gives it.
  `check_alive` is a member like any other, so a liveness probe that a verify
  needs must reach `Workers` as a plain callable that the runner provides, never
  as the comm or a member of it.
- catch: a bare `except`, or an `except` of `Exception` or `BaseException`, whose
  body does not end in `raise`, and a `with` of `suppress` of one of them, which
  absorbs what a broad handler does, or one handed to `enter_context`. A body ends
  in `raise` when its last statement is a `raise`, or an `if` whose branches each
  end so, and no `return`, and no `break` or `continue` of a loop around the body,
  leaves it first.
- promise: a use of `shared_target` or `common_promises`.
- close: a use of `os.close`, `os.closerange`, or a `close` method, and a `with` of
  `open`, `os.fdopen`, an `.open(...)` method, or `closing`, or one handed to
  `enter_context`. The close helpers of src/prism_bench/storage/faults.py and
  posix.py have other names, so a call of one is no site.
- deleted: a use of a helper that `DELETED` names.
- floor: a running maximum kept by hand. A plain or annotated assignment counts
  at its line when its value is a call of the name `max` with a positional
  argument that matches a target. An `if` counts at its line when its test, or a
  direct operand of `and` in its test, is one comparison of the form `A < B`,
  `A <= B`, `B > A`, or `B >= A` and its body directly holds a plain assignment
  `A = B` with one target. Expressions match when they have the same source apart
  from load or store context. A reader that bounds a value it read by the highest
  it read of the same unit keeps that value in `Floor` of
  src/prism_bench/scenarios/base.py. The rule leaves unhandled a helper that
  returns the raised value (`top = raised(top, v)`), a comparison that reads
  the maximum through a call the assignment does not repeat
  (`if v >= top.get(i, -1): top[i] = v`), a conditional expression
  (`top = v if v > top else top`), `max` under another name, and an assignment
  nested deeper in the `if`'s body.
- fork: a use of `fork`, `forkpty`, or `_exit`, as `os.fork()` and `os._exit(0)`,
  so that a benchmark forks a process and ends it only in `Workers`.
- prefix: a use of a helper that `PREFIX` names.
- result: each `in` or `not in` comparison whose right operand is child text,
  and each call of `startswith`, `endswith`, `find`, `rfind`, `index`,
  `rindex`, `count`, `search`, or `match` whose receiver or an argument is
  child text, but no `fullmatch` and no equality; each call of `run_child`
  whose `expect` is a literal tuple, list, or set that holds an int literal
  other than 0; and each expression statement that calls `execute` with a
  string or f-string that starts `PRAGMA journal_mode`, in any case, which
  drops SQLite's reply. Child text is an attribute `stdout`, `stderr`,
  `stderr_tail`, or `message` of any value, `str()` of a name that an
  `except` of `ChildFailed` or `ScenarioError` binds, a method call on, a
  subscript of, or a conditional expression or f-string that holds child
  text, and a name, a loop target, or a comprehension target that a
  function binds to child text.

A use is a call of a reference, or a reference passed to a call, also as an
element of a literal tuple, list, or set or a value of a literal dict that is
passed, where a reference is a name, an attribute, a `getattr` with a literal name,
or a subscript, and stands for the dotted names that the next paragraph gives it.
A `cast` of a reference is used where the reference would be. A `with` item or an
`enter_context` argument counts as each value bound to it and each value it holds,
as a subscript holds the items of its container.

Each rule follows a name or an attribute to every value bound to it, by Python's
scopes. A name that a function binds is its own, unless `global` or `nonlocal` gives
it to the module or to an enclosing function, and a name that it reads without
binding it is the enclosing function's or the module's. A comprehension's targets
are its own. A default, a decorator, an annotation, and a base of a class are read
in the scope around their function or class. An attribute of `self` belongs to the
class of its method, with the names that the class body binds, and to every base and
subclass of the class in the module, and an attribute of another name belongs to
that name. A binding is an import, a `def` or `class`, an assignment, a class field,
a parameter's default, a loop or comprehension target, or `setattr` with a literal
name. A value that is a name, an attribute, a subscript, a `getattr` with a literal
name, or a `cast` is followed to what it stands for. Any other value, such as a
lambda or what a call returns, gives no name, and neither does a parameter without a
default, a class field without a value, or a function that a function defines. A
name or an attribute also stands for itself as written when nothing binds it, a
`class` binds it, or a `def` of the module or of a class binds it. So a name or an
attribute bound only to a lambda, to what a call returns, such as a `partial`, to a
function that a function defines, as a parameter without a default or a class field
without a value, or to an alias of such a name or attribute stands for no name. A
target that is a name stands for each item of what it iterates, and a name inside a
tuple target for its part of each item of a literal tuple, list, or set. An item of
a literal tuple, list, or set is each element, and of a literal dict each key for a
loop and each value for a subscript, and an item of a name or an attribute is an
item of each value bound to it. A subscript stands for the items of its container. A
site counts when any binding breaks the rule, so a second binding never hides one,
and a binding in one function never reaches a name of another. A method is known by
its name alone, since the tree holds no types.

The rules leave these forms unhandled:

- a context manager other than `suppress` that absorbs every error, such as a
  class whose `__exit__` returns true, a `partial` of `suppress`, or a lambda
  that `ExitStack.push` takes.
- a context or a comm held by a weak reference, a dict key, the element or the
  target of a comprehension, a repeated list such as `[ctx] * 2`,
  `dict.fromkeys`, or `__setitem__`.
- a default of a positional-only parameter, as `def f(fd, end=os.close, /)`.
- a helper in a mapping that `**` unpacks into a literal dict, as
  `OPS["end"](fd)` after `OPS = {**BASE}`.
- a value that a function of the module returns, such as a context it wraps, a
  file it opens for a `with`, or a class it returns for a `raise` or an `except`.
- a value passed to a parameter without a default, such as a context or a comm
  member that a helper of the module keeps through a parameter that is neither
  named `ctx` or `comm` nor annotated with a context or comm type, or a comm
  member handed to a class of another module, such as `Workers`.
- text that reaches a helper through a parameter.
- `verify`, `exchange`, or `judge` that a registered class inherits from a class
  of another benchmark module, as in `class Planted(swarm.Base): pass`.
- `ctx.__getattribute__("comm")` and `object.__getattribute__(ctx, "comm")`.
- the `comm` of an object that an imported module holds, as in
  `runner.ACTIVE.comm`, which reads as the comm of a module.
- a read through `self` of an attribute bound through the class name, as
  `self.hub.barrier()` after `P.hub = ctx.comm`, whose keep still counts.
- an assignment to the `kind` of an error, as
  `err.kind = ErrorKind.VERIFY_MISMATCH`.
- a member bound through one name of an object and read through another, as
  `b.end(fd)` or `for row in a: row.end(fd)` after `a = b` and `a.end = os.close`.
- a container read through a method, as `OPS.get("end")` and `OPS.values()`,
  filled by a subscript assignment, as `OPS["end"] = os.close`, or unpacked by a
  tuple target from a value other than a literal tuple, list, or set, as
  `for name, end in OPS.items()`.
- `async def`, `async for`, and `async with`, which the rules read as no
  function, loop, or `with`: the names that an `async def` binds, its parameters
  included, belong to the scope around it, an `async for` target stands for no
  item, and the close and catch rules read no `async with` item.
- a process that `multiprocessing` or `concurrent.futures` starts, whose fork and
  exit happen inside the library.

`python tools/scenario_boundary.py` prints the counts and exits 1 when one rose
above the census. `--sites` prints each site as `<path>:<line>: <rule>`. `--write`
lowers the census to the tree, each count to the smaller of the two, drops the
modules that are gone, and exits 1 when a count rose. It never raises a count or
adds a module, so a change that widens a rule raises the counts it adds by hand.
tools/new_scenario.py adds the row of the module it writes.
"""

import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar, cast

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = "src/prism_bench/scenarios"
REGISTRY = f"{SCENARIOS}/__init__.py"
CENSUS = "tests/fixtures/boundary_census.json"
OUTSIDE = frozenset({"base.py", "__init__.py"})
RULES = (
    "verdict",
    "comm",
    "catch",
    "promise",
    "close",
    "deleted",
    "floor",
    "fork",
    "prefix",
    "result",
)
DELETED = frozenset(
    {
        "_agreed",
        "_any_failed",
        "_first_failure",
        "_raise_strongest",
        "_violated",
        "any_failed",
        "end_verify",
        "failed_reads",
        "first_example",
        "join_faulted",
        "judge_tally",
        "keep_mismatch",
        "met_faults",
        "raise_strongest",
        "record_checks",
        "run_checks",
        "strongest",
        "witness",
        "witness_doc",
        "witness_error",
        "witness_mismatch",
        "witness_violation",
    }
)
"""The helpers that end a verify, keep a finding until a later error, or agree on
or pick the error that a run reports, inside a benchmark module."""
PREFIX = frozenset({"read_before", "prefix_proves_nothing"})
"""The helpers that judge the bytes a cut read returned before its fault by hand,
or declare that they prove nothing, in place of a `prefix` judge of `Check.read`
that judges them, inside a benchmark module."""
PROMISE = frozenset({"shared_target", "common_promises"})
FORKS = frozenset({"fork", "forkpty", "_exit"})
MEETS = frozenset({"comm", "step"})
"""The attributes of a context that meet other ranks, the comm and `step`."""
ROOTS = frozenset({"verify", "exchange", "judge"})
CONTEXTS = frozenset({"RunContext", "VerifyContext", "JudgeContext"})
COMM_CONTEXTS = frozenset({"RunContext"})
"""The context types that hold the comm."""
COMMS = frozenset({"Comm", "TcpHubComm", "LocalComm"})
CLASS_TESTS = frozenset({"isinstance", "issubclass", "cast"})
"""The calls that take a class without building an instance of it."""
BROAD = frozenset({"Exception", "BaseException"})
CHILD_TEXT = frozenset({"stdout", "stderr", "stderr_tail", "message"})
"""The attributes that count as child text."""
CHILD_ERRORS = frozenset({"ChildFailed", "ScenarioError"})
"""The exceptions whose string form counts as child text."""
PARTIAL_MATCH = frozenset(
    {
        "startswith",
        "endswith",
        "find",
        "rfind",
        "index",
        "rindex",
        "count",
        "search",
        "match",
    }
)
"""The calls that can match part of child text."""
# The calls whose result holds their arguments, beside the classes of a module, and
# the methods that add their arguments to the container they are called on.
KEEPS = frozenset(
    {
        "ChainMap",
        "OrderedDict",
        "SimpleNamespace",
        "defaultdict",
        "deque",
        "dict",
        "frozenset",
        "list",
        "partial",
        "set",
        "tuple",
    }
)
ADDS = frozenset(
    {
        "add",
        "append",
        "appendleft",
        "extend",
        "extendleft",
        "insert",
        "setdefault",
        "update",
    }
)
# The methods a call or a `with` of an instance runs without naming them.
IMPLICIT = ("__init__", "__post_init__", "__call__", "__enter__", "__exit__")
_FUNCTIONS = (ast.FunctionDef, ast.Lambda)
_SCOPES = (ast.FunctionDef, ast.Lambda, ast.ClassDef)
_DEFS = (ast.FunctionDef, ast.ClassDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_LOOPS = (ast.For, ast.While)
# The nodes that `_Module._bind_names` reads a binding of a name from.
_BINDERS = (
    ast.For,
    ast.arguments,
    ast.Import,
    ast.ImportFrom,
    *_DEFS,
    ast.arg,
    ast.Assign,
    ast.AnnAssign,
    ast.NamedExpr,
    ast.ExceptHandler,
    ast.MatchAs,
    ast.MatchStar,
    ast.MatchMapping,
)

Census = dict[str, dict[str, int]]
"""Counts by benchmark module file name, then by rule in `RULES` order."""


@dataclass(frozen=True)
class Site:
    """One site of a module that breaks `rule`, at `line`."""

    rule: str
    line: int


def scan(source: str, scenarios: frozenset[str]) -> list[Site]:
    """Return every site of the module `source` that breaks a rule, by line, where
    `scenarios` names the module's classes that the registry names."""
    module = _Module(ast.parse(source), scenarios)
    found = [
        *module.verdict(),
        *module.comm(),
        *module.catch(),
        *module.uses("promise", PROMISE),
        *module.close(),
        *module.uses("deleted", DELETED),
        *module.floor(),
        *module.uses("fork", FORKS),
        *module.uses("prefix", PREFIX),
        *module.result(),
    ]
    return sorted(found, key=lambda s: (s.line, RULES.index(s.rule)))


def counts(source: str, scenarios: frozenset[str]) -> dict[str, int]:
    """Return how many sites of the module `source` break each rule, where
    `scenarios` names the module's classes that the registry names."""
    found = Counter(site.rule for site in scan(source, scenarios))
    return {rule: found[rule] for rule in RULES}


def benchmark_modules(root: Path) -> list[Path]:
    """Return the benchmark modules of the tree at `root`, sorted."""
    paths = sorted((root / SCENARIOS).glob("*.py"))
    return [path for path in paths if path.name not in OUTSIDE]


def registered(root: Path) -> dict[str, frozenset[str]]:
    """Return the classes that the `REGISTRY` literal of the registry at `root`
    names, by the file name of their module. Raises `ValueError` when no annotated
    assignment of the registry binds `REGISTRY`."""
    for node in ast.parse((root / REGISTRY).read_text()).body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "REGISTRY"
            and node.value is not None
        ):
            entries: dict[str, str] = ast.literal_eval(node.value)
            break
    else:
        raise ValueError(f"{REGISTRY} binds no annotated REGISTRY")
    classes: dict[str, set[str]] = defaultdict(set)
    for path in entries.values():
        module, _, cls = path.partition(":")
        classes[f"{module.rsplit('.', 1)[-1]}.py"].add(cls)
    return {name: frozenset(names) for name, names in classes.items()}


def census(root: Path) -> Census:
    """Return the counts of every benchmark module of the tree at `root`."""
    classes = registered(root)
    return {
        path.name: counts(path.read_text(), classes.get(path.name, frozenset()))
        for path in benchmark_modules(root)
    }


def risen(found: Census, limits: Mapping[str, Mapping[str, int]]) -> list[str]:
    """Return one line per count of `found` above its limit in `limits`, as
    `<module> <rule> <count> > <limit>`. A module or a rule that `limits` lacks has
    the limit 0."""
    return [
        f"{module} {rule} {count} > {limit}"
        for module, row in found.items()
        for rule, count in row.items()
        if count > (limit := limits.get(module, {}).get(rule, 0))
    ]


def lowered(found: Census, limits: Mapping[str, Mapping[str, int]]) -> Census:
    """Return `limits` lowered to `found`: each count of a module in both to the
    smaller of the two, with no module that `found` lacks and none that `limits`
    lacks."""
    return {
        module: {rule: min(row[rule], limits[module].get(rule, 0)) for rule in RULES}
        for module, row in found.items()
        if module in limits
    }


def census_text(rows: Census) -> str:
    """Return `rows` as the census file holds them, one module per line, sorted."""
    body = ",\n".join(
        f"  {json.dumps(module)}: {json.dumps(rows[module])}" for module in sorted(rows)
    )
    return "{\n" + body + "\n}\n"


@dataclass(frozen=True)
class _Binding:
    """One binding of a name or an attribute: `import` of the dotted name `path`,
    `value` of the expression `node`, `item` of the container `node`, as a loop
    or comprehension binds its target, `def` of the function or class `node`,
    `except` of the handler `node`, or `other`, a parameter or any other target.
    The last two stand for no name."""

    kind: str
    node: ast.AST | None = None
    path: str = ""


_OTHER = _Binding("other")
_Key = tuple[Hashable, tuple[str, ...]]
"""An attribute: the owner of its root name, then the names read from that root."""
_T = TypeVar("_T")


class _Module:
    """The syntax tree of one module, walked once: each node in walk order with its
    parent, its scope, and the span of its descendants, every binding of each name
    by the scope that owns it, and every binding of each attribute by its owner."""

    def __init__(self, tree: ast.Module, scenarios: frozenset[str]) -> None:
        self.tree = tree
        self.scenarios = scenarios
        self.nodes: list[ast.AST] = []
        self.parent: dict[int, ast.AST] = {}
        self.scope: dict[int, ast.AST] = {}
        self.span: dict[int, tuple[int, int]] = {}
        self.kinds: dict[type[ast.AST], list[ast.AST]] = defaultdict(list)
        self._index(tree)
        self._names: dict[int, dict[str, list[_Binding]]] = defaultdict(dict)
        self._globals: dict[int, set[str]] = defaultdict(set)
        self._nonlocals: dict[int, set[str]] = defaultdict(set)
        self._comprehended: dict[int, dict[str, list[_Binding]]] = {}
        self._attrs: dict[_Key, list[_Binding]] = defaultdict(list)
        self._lookups: dict[tuple[int, str], ast.AST | None] = {}
        self._found: dict[int, tuple[ast.AST | None, list[_Binding]]] = {}
        self._done: dict[Hashable, object] = {}
        self._running: dict[Hashable, int] = {}
        self._lowest: list[int] = []
        self._inside: list[list[Hashable]] = []
        self._cycle: dict[Hashable, tuple[object, int]] = {}
        self._held: dict[int, frozenset[str]] = {}
        self._vars: dict[int, Hashable] = {}
        self._bind_names()
        self._family = self._families()
        self._classes = frozenset(
            c.name for c in self._of(ast.ClassDef) if isinstance(c, ast.ClassDef)
        )
        self._bind_attributes()
        # Every method and every value bound to an attribute, by the attribute's
        # name, since a read of an attribute may reach any of them.
        self._members: dict[str, list[ast.AST]] = defaultdict(list)
        for (_, parts), bindings in self._attrs.items():
            self._members[parts[-1]] += [b.node for b in bindings if b.node is not None]
        self.references = [
            node
            for node in self._of(ast.Name, ast.Attribute, ast.Subscript, ast.Call)
            if self._reads(node)
        ]

    def _index(self, tree: ast.Module) -> None:
        """Record each node in walk order, with its parent and its scope, and the
        span of the nodes inside each function, lambda, and class. The parts that
        `_outside` names belong to the scope around the function or class."""
        nodes, parent, scope_of = self.nodes, self.parent, self.scope
        span, kinds, children = self.span, self.kinds, ast.iter_child_nodes

        def visit(node: ast.AST, scope: ast.AST) -> None:
            first = len(nodes)
            nodes.append(node)
            kinds[type(node)].append(node)
            scope_of[id(node)] = scope
            inner = node if isinstance(node, _SCOPES) else scope
            around = scope if inner is node else scope_of[id(scope)]
            outside = _outside(node)
            for child in children(node):
                parent[id(child)] = node
                visit(child, around if child in outside else inner)
            if inner is node:
                span[id(node)] = (first, len(nodes))

        visit(tree, tree)

    def _walk(self, node: ast.AST) -> list[ast.AST]:
        """Return the function, lambda, or class `node` and every node inside
        it."""
        first, last = self.span[id(node)]
        return self.nodes[first:last]

    def _own(self, function: ast.AST) -> list[ast.AST]:
        """Return the nodes inside `function`, without the nodes inside the
        functions, lambdas, and classes it defines."""
        first, last = self.span[id(function)]
        own, at = [], first + 1
        while at < last:
            node = self.nodes[at]
            own.append(node)
            at = self.span[id(node)][1] if isinstance(node, _SCOPES) else at + 1
        return own

    def _of(self, *kinds: type[ast.AST]) -> list[ast.AST]:
        return [node for kind in kinds for node in self.kinds[kind]]

    def _bind_names(self) -> None:
        """Record every binding of each name in the scope that owns it: an import,
        a `def` or `class`, a parameter and its default, an assignment, a loop
        target, and any other target, with `global` and `nonlocal` moving a binding
        to the scope they name, and each comprehension's own targets."""
        for node in self._of(ast.Global, ast.Nonlocal):
            assert isinstance(node, ast.Global | ast.Nonlocal)
            table = self._globals if isinstance(node, ast.Global) else self._nonlocals
            table[id(self.scope[id(node)])].update(node.names)
        comprehended: set[int] = set()
        for comp in self._of(*_COMPREHENSIONS):
            assert isinstance(comp, _COMPREHENSIONS)
            own: dict[str, list[_Binding]] = defaultdict(list)
            for gen in comp.generators:
                for place, binding in _loop_bindings(gen.target, gen.iter):
                    comprehended.add(id(place))
                    own[place.id].append(binding)
            self._comprehended[id(comp)] = dict(own)
        for node in self._of(*_BINDERS):
            scope = self.scope[id(node)]
            if isinstance(node, ast.For):
                for place, binding in _loop_bindings(node.target, node.iter):
                    self._add(scope, place.id, binding)
            elif isinstance(node, ast.arguments):
                for arg, default in _defaults(node):
                    self._add(scope, arg.arg, _Binding("value", default))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.partition(".")[0]
                    path = alias.name if alias.asname else top
                    self._add(scope, alias.asname or top, _Binding("import", path=path))
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    path = f"{node.module}.{alias.name}" if node.module else alias.name
                    binding = _Binding("import", path=path)
                    self._add(scope, alias.asname or alias.name, binding)
            elif isinstance(node, _DEFS):
                self._add(scope, node.name, _Binding("def", node))
            elif isinstance(node, ast.arg):
                self._add(scope, node.arg, _OTHER)
            elif isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    for part, value in _pairs(target, node.value):
                        if isinstance(part, ast.Name) and value is not None:
                            self._add(scope, part.id, _Binding("value", value))
            elif isinstance(node, ast.ExceptHandler):
                if node.name is not None:
                    self._add(scope, node.name, _Binding("except", node))
            elif isinstance(node, ast.MatchAs | ast.MatchStar):
                if node.name is not None:
                    self._add(scope, node.name, _OTHER)
            elif isinstance(node, ast.MatchMapping) and node.rest is not None:
                self._add(scope, node.rest, _OTHER)
        for node in self._of(ast.Name):
            assert isinstance(node, ast.Name)
            if not isinstance(node.ctx, ast.Load) and id(node) not in comprehended:
                self._add(self.scope[id(node)], node.id, _OTHER)
        scopes = {id(node): node for node in self._of(*_SCOPES)}
        for key, names in list(self._nonlocals.items()):
            for name in names:
                moved = self._names[key].pop(name, [])
                owner = self._enclosing_owner(scopes[key], name)
                if owner is not None:
                    self._names[id(owner)].setdefault(name, []).extend(moved)

    def _add(self, scope: ast.AST, name: str, binding: _Binding) -> None:
        if name in self._globals[id(scope)]:
            scope = self.tree
        self._names[id(scope)].setdefault(name, []).append(binding)

    def _enclosing_owner(self, scope: ast.AST, name: str) -> ast.AST | None:
        """Return the function around `scope` that owns the `nonlocal` name."""
        at = self.scope[id(scope)]
        while at is not self.tree:
            if not isinstance(at, ast.ClassDef) and name in self._names[id(at)]:
                return at
            at = self.scope[id(at)]
        return None

    def _lookup(self, scope: ast.AST, name: str) -> ast.AST | None:
        """Return the scope whose bindings of `name` a read in `scope` sees: its
        own, or else the closest function around it or the module, never a class
        around it. None means a builtin or an undefined name."""
        key = (id(scope), name)
        if key not in self._lookups:
            found: ast.AST | None = None
            if name in self._globals[id(scope)]:
                found = self.tree if name in self._names[id(self.tree)] else None
            else:
                at, first = scope, True
                while found is None:
                    own = name in self._names[id(at)]
                    if own and (first or not isinstance(at, ast.ClassDef)):
                        found = at
                    if at is self.tree:
                        break
                    at, first = self.scope[id(at)], False
            self._lookups[key] = found
        return self._lookups[key]

    def _bindings(self, node: ast.Name) -> tuple[ast.AST | None, list[_Binding]]:
        """Return the scope that owns the name `node` reads and every binding of it
        there, or a comprehension and its own target."""
        if id(node) not in self._found:
            comp = self._comprehension(node)
            if comp is not None:
                self._found[id(node)] = (comp, self._comprehended[id(comp)][node.id])
            else:
                where = self._lookup(self.scope[id(node)], node.id)
                got = [] if where is None else self._names[id(where)][node.id]
                self._found[id(node)] = (where, got)
        return self._found[id(node)]

    def _comprehension(self, node: ast.Name) -> ast.AST | None:
        """Return the comprehension whose own target `node` reads, or None. The
        first iterable of a comprehension is read outside it."""
        scope, up = self.scope[id(node)], self.parent.get(id(node))
        child: ast.AST = node
        through: ast.AST | None = None
        while up is not None and up is not scope:
            if isinstance(up, ast.comprehension) and child is up.iter:
                through = up
            elif isinstance(up, _COMPREHENSIONS):
                if (
                    through is not up.generators[0]
                    and node.id in self._comprehended[id(up)]
                ):
                    return up
                through = None
            child, up = up, self.parent.get(id(up))
        return None

    def _families(self) -> dict[int, int]:
        """Return the family of each class, by id: a class and every class of the
        module that a base names share one, since `self` in a method of one may be
        an instance of the other."""
        classes = [c for c in self._of(ast.ClassDef) if isinstance(c, ast.ClassDef)]
        root = {id(c): id(c) for c in classes}

        def find(key: int) -> int:
            while root[key] != key:
                key = root[key] = root[root[key]]
            return key

        named: dict[str, list[ast.ClassDef]] = defaultdict(list)
        for cls in classes:
            named[cls.name].append(cls)
        for cls in classes:
            for base in cls.bases:
                for other in named.get(_name(base), ()):
                    root[find(id(cls))] = find(id(other))
        return {id(c): find(id(c)) for c in classes}

    def _bind_attributes(self) -> None:
        """Record every binding of each attribute: an assignment to it, `setattr`
        with a literal name, and a name that a class body binds, which is an
        attribute of every instance of the class."""
        for node in self._of(ast.Assign, ast.AnnAssign):
            assert isinstance(node, ast.Assign | ast.AnnAssign)
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for place, part in _pairs(target, node.value):
                    chain = _target_chain(place)
                    if chain is not None:
                        binding = _OTHER if part is None else _Binding("value", part)
                        self._attach(*chain, binding)
        for cls in self._of(ast.ClassDef):
            assert isinstance(cls, ast.ClassDef)
            owner = ("class", self._family[id(cls)])
            for item in cls.body:
                if isinstance(item, _DEFS):
                    self._attrs[(owner, (item.name,))].append(_Binding("def", item))
                elif isinstance(item, ast.Assign | ast.AnnAssign):
                    targets = (
                        item.targets if isinstance(item, ast.Assign) else [item.target]
                    )
                    for target in targets:
                        for place, part in _pairs(target, item.value):
                            if isinstance(place, ast.Name):
                                binding = (
                                    _OTHER if part is None else _Binding("value", part)
                                )
                                self._attrs[(owner, (place.id,))].append(binding)
        # A setattr callee is resolved through the attributes bound so far, so
        # drop what the resolution kept before every attribute is bound.
        for node in self._of(ast.Call):
            assert isinstance(node, ast.Call)
            if (set_to := self._setattr(node)) is not None:
                obj, attr, given = set_to
                chain = (obj, ()) if isinstance(obj, ast.Name) else _target_chain(obj)
                if chain is not None:
                    root, parts = chain
                    self._attach(root, (*parts, attr), _Binding("value", given))
        self._done.clear()

    def _attach(
        self, root: ast.Name, parts: tuple[str, ...], binding: _Binding
    ) -> None:
        for owner in self._owners(root):
            self._attrs[(owner, parts)].append(binding)

    def _setattr(self, node: ast.Call) -> tuple[ast.expr, str, ast.expr] | None:
        """Return the object, the literal name, and the value when `node` is
        `setattr(obj, "name", value)`, `obj.__setattr__("name", value)`, or
        `object.__setattr__(obj, "name", value)`, else None."""
        args, func = node.args, node.func
        if len(args) == 3 and self._leaf_in(
            func, frozenset({"setattr", "__setattr__"})
        ):
            obj, name, value = args
        elif (
            isinstance(func, ast.Attribute)
            and func.attr == "__setattr__"
            and len(args) == 2
        ):
            obj, (name, value) = func.value, args
        else:
            return None
        if isinstance(name, ast.Constant) and isinstance(name.value, str):
            return obj, name.value, value
        return None

    def _memo(self, key: Hashable, compute: Callable[[], _T], bottom: _T) -> _T:
        """Return what `compute` gives for `key`, computing it once. A call for a
        key whose computation is still running gets `bottom`, which ends a cycle of
        bindings. A result that took `bottom`, directly or through another such
        result, for a key that an outer computation runs serves the other calls
        inside that computation, so each key of a cycle is computed once in it,
        and is dropped when that computation ends, so a later call computes the
        key in full."""
        if key in self._done:
            return cast(_T, self._done[key])
        depth = self._running.get(key)
        if depth is not None:
            self._lowest[-1] = min(self._lowest[-1], depth)
            return bottom
        if key in self._cycle:
            value, depth = self._cycle[key]
            self._lowest[-1] = min(self._lowest[-1], depth)
            return cast(_T, value)
        depth = len(self._lowest)
        self._running[key] = depth
        self._lowest.append(depth)
        self._inside.append([])
        try:
            value = compute()
        finally:
            del self._running[key]
            lowest = self._lowest.pop()
            inside = self._inside.pop()
        if lowest < depth:
            self._lowest[-1] = min(self._lowest[-1], lowest)
            for held in inside:
                kept, low = self._cycle[held]
                self._cycle[held] = (kept, min(low, lowest))
            self._cycle[key] = (value, lowest)
            self._inside[-1] += [*inside, key]
        else:
            self._done[key] = value
            for held in inside:
                del self._cycle[held]
        return value

    def _var(self, node: ast.AST) -> Hashable:
        """Return the key of what `node` reads, the same for every node that reads
        it: the scope or comprehension that owns a name, with the name, and the
        key of the root name of an attribute with the names read from it, else
        the node itself, so a `cast` never shares the key of the value it reads."""
        key = self._vars.get(id(node))
        if key is None:
            if isinstance(node, ast.Name):
                where = self._bindings(node)[0]
                key = (0 if where is None else id(where), node.id)
            elif isinstance(node, ast.Attribute) and (chain := self._chain(node)):
                key = (self._var(chain[0]), chain[1])
            else:
                key = id(node)
            self._vars[id(node)] = key
        return key

    def _owners(self, root: ast.Name) -> frozenset[Hashable]:
        """Return the owners of the attributes of the name `root`: the name in the
        scope that owns it, and the family of the class when it is the first
        parameter of a method."""
        where = self._bindings(root)[0]
        found: set[Hashable] = {("name", 0 if where is None else id(where), root.id)}
        cls = self._self_class(root, where)
        if cls is not None:
            found.add(("class", self._family[id(cls)]))
        return frozenset(found)

    def _self_class(self, root: ast.Name, where: ast.AST | None) -> ast.ClassDef | None:
        """Return the class whose method `where` takes the name `root` as its
        first parameter, `self` or `cls`, or None."""
        if not isinstance(where, ast.FunctionDef):
            return None
        cls = self.parent.get(id(where))
        if not isinstance(cls, ast.ClassDef):
            return None
        decorators = {_name(d) for d in where.decorator_list}
        first = [a.arg for a in (*where.args.posonlyargs, *where.args.args)][:1]
        if "staticmethod" in decorators or first != [root.id]:
            return None
        return cls

    def _reads(self, node: ast.AST) -> bool:
        """Return whether `node` is a name, an attribute, a subscript, or a
        `getattr` that reads a value."""
        if isinstance(node, ast.Name | ast.Attribute | ast.Subscript):
            return isinstance(node.ctx, ast.Load)
        return self._getattr_name(node) is not None

    def refs(self, node: ast.expr) -> frozenset[str]:
        """Return each dotted name that `node` may stand for after its bindings,
        with `?` for a part no name gives, and for a subscript what an item of its
        container may stand for. It is empty when `node` is no name, attribute,
        subscript, `getattr` with a literal name, or `cast`."""

        def refs() -> frozenset[str]:
            if isinstance(node, ast.Name):
                return self._follow(self._bindings(node)[1], frozenset({node.id}))
            if isinstance(node, ast.Attribute):
                return self._member_refs(node, node.value, node.attr)
            if (name := self._getattr_name(node)) is not None:
                assert isinstance(node, ast.Call)
                return self._member_refs(node, node.args[0], name)
            if (value := self._cast_value(node)) is not None:
                return self.refs(value)
            if isinstance(node, ast.Subscript):
                return self._item_refs(node.value, keys=False)
            return frozenset()

        return self._memo(("refs", self._var(node)), refs, frozenset())

    def _member_refs(
        self, node: ast.expr, owner: ast.expr, name: str
    ) -> frozenset[str]:
        """Return the dotted names that the member `name` of `owner` may stand
        for: what `_follow` gives for its bindings, with its name as written
        after the last name of each dotted name of `owner`. The rules read no
        more than the last two names of a dotted name, so a chain of attributes
        keeps no more."""
        plain = frozenset(
            f"{base.rsplit('.', 1)[-1]}.{name}"
            for base in self.refs(owner) or frozenset({"?"})
        )
        return self._follow(self._chain_bindings(node), plain)

    def _follow(
        self, bindings: list[_Binding], plain: frozenset[str]
    ) -> frozenset[str]:
        """Return the dotted names that `bindings` give: each import's path, what
        each alias stands for, and what an item of a container may stand for,
        and `plain`, the name as written, when there is no binding, a `class`
        binds it, or a `def` of the module or of a class binds it. Any other
        value, a parameter, and a function that a function defines give no name.
        An alias that gives no name adds none, so a cycle of aliases gives each
        name what the other bindings in it give, in any order."""
        found: set[str] = set()
        keep = not bindings
        for binding in bindings:
            value = binding.node
            if binding.kind == "import":
                found.add(binding.path)
            elif binding.kind == "def":
                keep = keep or not self._local_function(value)
            elif binding.kind == "item" and isinstance(value, ast.expr):
                found |= self._item_refs(value, keys=True)
            elif binding.kind == "value" and isinstance(value, ast.expr):
                found |= self.refs(value)
        return frozenset(found | plain) if keep else frozenset(found)

    def _local_function(self, node: ast.AST | None) -> bool:
        """Return whether `node` is a function that a function or lambda defines."""
        return isinstance(node, ast.FunctionDef) and isinstance(
            self.scope[id(node)], _FUNCTIONS
        )

    def _chain(self, node: ast.expr) -> tuple[ast.Name, tuple[str, ...]] | None:
        """Return the root name of `node` and the attribute names read from it,
        through `getattr` with a literal name and `cast`, or None."""
        parts: list[str] = []
        while True:
            if isinstance(node, ast.Attribute):
                parts.append(node.attr)
                node = node.value
            elif (name := self._getattr_name(node)) is not None:
                assert isinstance(node, ast.Call)
                parts.append(name)
                node = node.args[0]
            elif (value := self._cast_value(node)) is not None:
                node = value
            elif isinstance(node, ast.Name):
                return node, tuple(reversed(parts))
            else:
                return None

    def _chain_bindings(self, node: ast.expr) -> list[_Binding]:
        """Return every binding of the attribute `node`, by each owner of its root
        name, or none when `node` is no attribute of a name."""
        chain = self._chain(node)
        if chain is None:
            return []
        root, parts = chain
        return [b for o in self._owners(root) for b in self._attrs.get((o, parts), ())]

    def _values(self, node: ast.expr) -> list[ast.expr]:
        """Return the value of each assignment to the name or attribute `node`,
        and each item of each container that a loop binds it to."""
        if isinstance(node, ast.Name):
            bindings = self._bindings(node)[1]
        else:
            bindings = self._chain_bindings(node)
        found: list[ast.expr] = []
        for binding in bindings:
            if binding.kind == "value" and isinstance(binding.node, ast.expr):
                found.append(binding.node)
            elif binding.kind == "item" and isinstance(binding.node, ast.expr):
                found += self._items(binding.node, keys=True)
        return found

    def _items(self, node: ast.expr, keys: bool) -> tuple[ast.expr, ...]:
        """Return what an item of the container `node` may be, each once, as a
        loop gets it when `keys` is true and as a subscript gets it otherwise:
        each element of a literal tuple, list, or set, and each key or each value
        of a literal dict, through a star, which a loop reads, a `cast`, the
        branches of a conditional, the operands of `and` and `or`, a subscript,
        and the values bound to a name or an attribute."""

        def items() -> tuple[ast.expr, ...]:
            if isinstance(node, ast.Tuple | ast.List | ast.Set):
                return tuple(
                    item
                    for e in node.elts
                    for item in (
                        self._items(e.value, keys=True)
                        if isinstance(e, ast.Starred)
                        else (e,)
                    )
                )
            if isinstance(node, ast.Dict):
                pairs = zip(node.keys, node.values)
                return tuple(
                    key if keys else held for key, held in pairs if key is not None
                )
            if (value := self._cast_value(node)) is not None:
                return self._items(value, keys)
            if isinstance(node, ast.IfExp):
                return (*self._items(node.body, keys), *self._items(node.orelse, keys))
            if isinstance(node, ast.BoolOp):
                return tuple(item for v in node.values for item in self._items(v, keys))
            if isinstance(node, ast.Subscript):
                return tuple(
                    inner
                    for item in self._items(node.value, keys=False)
                    for inner in self._items(item, keys)
                )
            return tuple(
                item for v in self._values(node) for item in self._items(v, keys)
            )

        what = "keys" if keys else "values"
        return self._memo(
            (what, self._var(node)), lambda: tuple(dict.fromkeys(items())), ()
        )

    def _item_refs(self, container: ast.expr, keys: bool) -> frozenset[str]:
        """Return the dotted names that an item of `container` may stand for, as
        `_items` gets it."""
        return frozenset(
            path for item in self._items(container, keys) for path in self.refs(item)
        )

    def _leaf_in(self, node: ast.expr, names: frozenset[str]) -> bool:
        """Return whether the last name of a dotted name `node` stands for is one
        of `names`."""
        return any(path.rsplit(".", 1)[-1] in names for path in self.refs(node))

    def _getattr_name(self, node: ast.AST) -> str | None:
        """Return `name` when `node` is `getattr(x, "name", ...)`, else None."""
        if not (isinstance(node, ast.Call) and len(node.args) >= 2):
            return None
        name = node.args[1]
        if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
            return None
        getattr_ = self._leaf_in(node.func, frozenset({"getattr"}))
        return name.value if getattr_ else None

    def _cast_value(self, node: ast.AST) -> ast.expr | None:
        """Return `x` when `node` is `cast(T, x)`, else None."""
        if not (isinstance(node, ast.Call) and len(node.args) == 2):
            return None
        return node.args[1] if self._leaf_in(node.func, frozenset({"cast"})) else None

    def _is_cast_to(self, node: ast.AST, types: frozenset[str]) -> bool:
        if self._cast_value(node) is None:
            return False
        assert isinstance(node, ast.Call)
        return self._names_type(node.args[0], types)

    def _receiver(self, node: ast.expr) -> tuple[ast.Call, bool] | None:
        """Return the call that `node` is the callee or an argument of, with
        whether it is the callee, through a `cast` of `node`, a star, a keyword,
        and an element of a literal tuple, list, or set or a value of a literal
        dict, or None when `node` reaches no call so."""
        at: ast.AST = node
        up = self.parent[id(node)]
        while (
            self._cast_value(up) is at
            or isinstance(up, ast.Starred | ast.keyword)
            or (isinstance(up, ast.Tuple | ast.List | ast.Set) and at in up.elts)
            or (isinstance(up, ast.Dict) and at in up.values)
        ):
            at, up = up, self.parent[id(up)]
        return (up, up.func is at) if isinstance(up, ast.Call) else None

    def uses(self, rule: str, names: frozenset[str]) -> Iterator[Site]:
        """Yield each call of one of `names`, and each reference that passes one
        to a call."""
        for node in self.references:
            assert isinstance(node, ast.expr)
            if self._leaf_in(node, names) and self._receiver(node) is not None:
                yield Site(rule, node.lineno)

    def verdict(self) -> Iterator[Site]:
        classes = frozenset({"VerifyMismatch"})
        defined = [c for c in self._of(ast.ClassDef) if isinstance(c, ast.ClassDef)]
        while grown := {
            c.name
            for c in defined
            if c.name not in classes and any(self._leaf_in(b, classes) for b in c.bases)
        }:
            classes |= grown

        for node in self._of(ast.Call, ast.Raise):
            if isinstance(node, ast.Call):
                passed = [*node.args, *(k.value for k in node.keywords)]
                if self._leaf_in(node.func, classes) or any(map(self._kind, passed)):
                    yield Site("verdict", node.lineno)
            elif (
                isinstance(node, ast.Raise)
                and node.exc is not None
                and self._leaf_in(node.exc, classes)
            ):
                yield Site("verdict", node.lineno)
        for node in self.references:
            assert isinstance(node, ast.expr)
            got = self._receiver(node) if self._leaf_in(node, classes) else None
            if (
                got is not None
                and not got[1]
                and not self._leaf_in(got[0].func, CLASS_TESTS)
                and self._setattr(got[0]) is None
            ):
                yield Site("verdict", node.lineno)

    def _kind(self, node: ast.expr) -> bool:
        """Return whether `node` is `ErrorKind.VERIFY_MISMATCH`, by its name, by
        `ErrorKind("verify_mismatch")`, or by `ErrorKind["VERIFY_MISMATCH"]`, or a
        name, attribute, or subscript bound to or holding one."""

        def kind() -> bool:
            if self._leaf_in(node, frozenset({"VERIFY_MISMATCH"})):
                return True
            if isinstance(node, ast.Call) and node.args:
                owner, key = node.func, node.args[0]
            elif isinstance(node, ast.Subscript) and self._leaf_in(
                node.value, frozenset({"ErrorKind"})
            ):
                owner, key = node.value, node.slice
            else:
                bound = (
                    self._items(node.value, keys=False)
                    if isinstance(node, ast.Subscript)
                    else self._values(node)
                )
                return any(map(self._kind, bound))
            return (
                self._leaf_in(owner, frozenset({"ErrorKind"}))
                and isinstance(key, ast.Constant)
                and key.value in ("verify_mismatch", "VERIFY_MISMATCH")
            )

        return self._memo(("kind", self._var(node)), kind, False)

    def catch(self) -> Iterator[Site]:
        for node in self._of(ast.ExceptHandler):
            assert isinstance(node, ast.ExceptHandler)
            reraises = _always_raises(node.body) and not _escapes(node.body)
            if self._broad(node.type) and not reraises:
                yield Site("catch", node.lineno)
        for context in self._contexts():
            if self._suppresses(context):
                yield Site("catch", context.lineno)

    def _contexts(self) -> Iterator[ast.expr]:
        """Yield the context manager of each `with` item and each one handed to
        `enter_context`."""
        for node in self._of(ast.With, ast.Call):
            if isinstance(node, ast.With):
                yield from (item.context_expr for item in node.items)
            elif (
                isinstance(node, ast.Call)
                and self._leaf_in(node.func, frozenset({"enter_context"}))
                and node.args
            ):
                yield node.args[0]

    def _suppresses(self, node: ast.expr) -> bool:
        """Return whether `node` is `suppress` of a broad class, which absorbs every
        error that the class covers, also inside what `_parts` holds and in a
        value bound to it."""

        def suppresses() -> bool:
            if isinstance(node, ast.Call):
                suppress = self._leaf_in(node.func, frozenset({"suppress"}))
                return suppress and any(map(self._broad, node.args))
            return any(map(self._suppresses, [*self._parts(node), *self._values(node)]))

        return self._memo(("suppresses", self._var(node)), suppresses, False)

    def _broad(self, caught: ast.expr | None) -> bool:
        """Return whether `caught` is bare or names `Exception` or `BaseException`,
        also inside what `_parts` holds and in a value bound to it."""
        if caught is None:
            return True

        def broad() -> bool:
            if self._leaf_in(caught, BROAD):
                return True
            return any(map(self._broad, [*self._parts(caught), *self._values(caught)]))

        return self._memo(("broad", self._var(caught)), broad, False)

    def close(self) -> Iterator[Site]:
        for node in self.references:
            assert isinstance(node, ast.expr)
            paths = self.refs(node)
            closes = any(
                p == "os.closerange" or p.rsplit(".", 1)[-1] == "close" for p in paths
            )
            if closes and self._receiver(node) is not None:
                yield Site("close", node.lineno)
        for context in self._contexts():
            if self._opens(context):
                yield Site("close", context.lineno)

    def result(self) -> Iterator[Site]:
        """Yield each partial match, accepted nonzero exit, or dropped mode reply."""
        for node in self._of(ast.Compare, ast.Call, ast.Expr):
            if isinstance(node, ast.Compare):
                for op, right in zip(node.ops, node.comparators):
                    if isinstance(op, ast.In | ast.NotIn) and self._child_text(right):
                        yield Site("result", node.lineno)
            elif isinstance(node, ast.Call):
                if self._leaf_in(node.func, PARTIAL_MATCH) and (
                    (
                        isinstance(node.func, ast.Attribute)
                        and self._child_text(node.func.value)
                    )
                    or any(map(self._child_text, node.args))
                    or any(self._child_text(arg.value) for arg in node.keywords)
                ):
                    yield Site("result", node.lineno)
                if any(
                    arg.arg == "expect"
                    and isinstance(arg.value, ast.Tuple | ast.List | ast.Set)
                    and any(map(_nonzero_int, arg.value.elts))
                    for arg in node.keywords
                ) and self._leaf_in(node.func, frozenset({"run_child"})):
                    yield Site("result", node.lineno)
            elif (
                isinstance(node, ast.Expr)
                and isinstance(call := node.value, ast.Call)
                and call.args
                and _journal_pragma(call.args[0])
                and self._leaf_in(call.func, frozenset({"execute"}))
            ):
                yield Site("result", node.lineno)

    def _child_text(self, node: ast.expr) -> bool:
        """Return whether `node` holds child output or the words of a failed child."""

        def child_text() -> bool:
            if isinstance(node, ast.Attribute):
                return node.attr in CHILD_TEXT
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and self._child_text(
                    node.func.value
                ):
                    return True
                return (
                    len(node.args) == 1
                    and isinstance(name := node.args[0], ast.Name)
                    and self._leaf_in(node.func, frozenset({"str"}))
                    and self._child_exception(name)
                )
            if isinstance(node, ast.Subscript):
                return self._child_text(node.value)
            if isinstance(node, ast.FormattedValue):
                return self._child_text(node.value) or (
                    node.format_spec is not None and self._child_text(node.format_spec)
                )
            if isinstance(node, ast.IfExp):
                return self._child_text(node.body) or self._child_text(node.orelse)
            if isinstance(node, ast.JoinedStr):
                return any(map(self._child_text, node.values))
            if isinstance(node, ast.Name):
                return any(
                    isinstance(value := binding.node, ast.expr)
                    and (
                        self._child_text(value)
                        or (
                            binding.kind == "item"
                            and any(
                                map(self._child_text, self._items(value, keys=True))
                            )
                        )
                    )
                    for binding in self._bindings(node)[1]
                )
            return False

        return self._memo(("child text", self._var(node)), child_text, False)

    def _child_exception(self, name: ast.Name) -> bool:
        """Return whether an `except` of a child error binds `name`."""

        def caught() -> bool:
            return any(
                isinstance(handler := binding.node, ast.ExceptHandler)
                and handler.type is not None
                and self._child_error(handler.type)
                for binding in self._bindings(name)[1]
            )

        return self._memo(("child exception", self._var(name)), caught, False)

    def _child_error(self, node: ast.expr) -> bool:
        """Return whether `node` names a child error, including in a tuple."""
        if isinstance(node, ast.Tuple):
            return any(map(self._child_error, node.elts))
        return self._leaf_in(node, CHILD_ERRORS)

    def _opens(self, node: ast.expr) -> bool:
        """Return whether `node` opens a file that its `with` closes, also inside
        what `_parts` holds and in a value bound to it."""

        def opens() -> bool:
            if isinstance(node, ast.Call):
                return any(
                    p == "os.fdopen" or p.rsplit(".", 1)[-1] in ("open", "closing")
                    for p in self.refs(node.func)
                )
            return any(map(self._opens, [*self._parts(node), *self._values(node)]))

        return self._memo(("opens", self._var(node)), opens, False)

    def comm(self) -> Iterator[Site]:
        seen: set[int] = set()
        for function in self._verify_closure():
            for node in self._walk(function):
                if id(node) not in seen:
                    seen.add(id(node))
                    if self._reaches_comm(node):
                        yield Site("comm", getattr(node, "lineno", 0))
        yield from self._kept()

    def _reaches_comm(self, node: ast.AST) -> bool:
        """Return whether `node` reads the comm or a member of it where no read
        inside it does, as `ctx.comm`, `ctx.step`, `getattr(x, "comm")`, an
        attribute bound to `ctx.comm.gather`, or a module global bound to the
        comm, or casts to a type that `COMM_CONTEXTS` or `COMMS` names."""
        if self._is_cast_to(node, COMM_CONTEXTS | COMMS):
            return True
        if isinstance(node, ast.Name):
            return (
                isinstance(node.ctx, ast.Load)
                and self._bindings(node)[0] is self.tree
                and self._comm_value(node)
            )
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            inner: ast.expr = node.value
        elif self._getattr_name(node) is not None:
            assert isinstance(node, ast.Call)
            inner = node.args[0]
        else:
            return False
        return self._comm_value(node) and not self._comm_value(inner)

    def _comm_value(self, node: ast.AST) -> bool:
        """Return whether `node` is the comm or a member of it: `.comm` or `.step`
        of a name that no import binds (`MEETS`), `getattr(x, "comm")` or
        `getattr(x, "step")`, an attribute of either, a name or an attribute bound
        to one, a `cast` of one or to a comm type, and a container, a `partial`,
        or an instance of a class of the module that holds one."""

        def comm() -> bool:
            attr = (
                node.attr
                if isinstance(node, ast.Attribute)
                else self._getattr_name(node)
            )
            if attr is not None:
                assert isinstance(node, ast.Attribute | ast.Call)
                inner = node.value if isinstance(node, ast.Attribute) else node.args[0]
                return (
                    (attr in MEETS and not self._imported(inner))
                    or self._comm_value(inner)
                    or self._bound_comm(node)
                )
            if isinstance(node, ast.Name):
                return self._bound_comm(node)
            if (value := self._cast_value(node)) is not None:
                return self._is_cast_to(node, COMMS) or self._comm_value(value)
            return any(map(self._comm_value, self._parts(node)))

        return self._memo(("comm", self._var(node)), comm, False)

    def _bound_comm(self, node: ast.expr) -> bool:
        return any(map(self._comm_value, self._values(node)))

    def _imported(self, node: ast.expr) -> bool:
        """Return whether only imports bind the root name of `node`, a module."""
        chain = self._chain(node)
        if chain is None:
            return False
        bindings = self._bindings(chain[0])[1]
        return bool(bindings) and all(b.kind == "import" for b in bindings)

    def _parts(self, node: ast.AST) -> list[ast.expr]:
        """Return the values that `node` holds or passes on: the items of a
        container, the branches of a conditional, the operands of `and` and `or`,
        what a walrus, a star, or a subscript reads, and the arguments of a call
        that keeps them."""
        if isinstance(node, ast.Tuple | ast.List | ast.Set):
            return list(node.elts)
        if isinstance(node, ast.Dict):
            return list(node.values)
        if isinstance(node, ast.IfExp):
            return [node.body, node.orelse]
        if isinstance(node, ast.BoolOp):
            return list(node.values)
        if isinstance(node, ast.NamedExpr | ast.Starred | ast.Subscript):
            return [node.value]
        if isinstance(node, ast.Call) and self._keeps_args(node):
            return [*node.args, *(k.value for k in node.keywords)]
        return []

    def _keeps_args(self, node: ast.Call) -> bool:
        """Return whether the result of the call `node` holds its arguments: a
        container that `KEEPS` names, a `partial`, or an instance of a class of the
        module."""
        return self._leaf_in(node.func, KEEPS | self._classes)

    def _scenario_classes(self) -> list[ast.ClassDef]:
        """Return the classes of the module that `scenarios` names, and each class
        of the module that a base of one of them names."""
        named: dict[str, list[ast.ClassDef]] = defaultdict(list)
        for cls in self._of(ast.ClassDef):
            assert isinstance(cls, ast.ClassDef)
            named[cls.name].append(cls)
        todo = [cls for name in self.scenarios for cls in named.get(name, ())]
        found: dict[int, ast.ClassDef] = {}
        while todo:
            cls = todo.pop()
            if id(cls) not in found:
                found[id(cls)] = cls
                for base in cls.bases:
                    todo += named.get(_name(base), ())
        return list(found.values())

    def _verify_closure(self) -> list[ast.AST]:
        """Return `verify`, `exchange`, and `judge` of every scenario class, and
        each function, lambda, and method that a member of the closure names, as
        the comm rule of the module docstring follows them."""
        todo: list[ast.AST] = []
        for cls in self._scenario_classes():
            for item in cls.body:
                if isinstance(item, _DEFS) and item.name in ROOTS:
                    todo += self._def_functions(item)
                elif isinstance(item, ast.Assign | ast.AnnAssign) and item.value:
                    targets = (
                        item.targets if isinstance(item, ast.Assign) else [item.target]
                    )
                    if any(isinstance(t, ast.Name) and t.id in ROOTS for t in targets):
                        todo.append(item.value)
        closure: dict[int, ast.AST] = {}
        seen: set[int] = set()
        while todo:
            node = todo.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, _FUNCTIONS):
                closure[id(node)] = node
                reads = self._walk(node)
            else:
                reads = self._value_reads(node)
            for read in reads:
                todo += self._named(read)
        return list(closure.values())

    def _value_reads(self, value: ast.AST) -> list[ast.AST]:
        """Return the nodes of `value` other than a callee. A lambda inside it is
        one of them, so its reads join the closure with it."""
        return [
            node
            for node in ast.walk(value)
            if not (
                isinstance(up := self.parent.get(id(node)), ast.Call)
                and up.func is node
            )
        ]

    def _named(self, node: ast.AST) -> list[ast.AST]:
        """Return the functions and values that `node` names: a lambda itself, the
        functions and values bound to a name it reads, and the methods and values
        bound to an attribute of the name that an attribute or a `getattr` reads,
        on any object."""
        if isinstance(node, ast.Lambda):
            return [node]
        bound: list[ast.AST | None]
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            bound = [
                binding.node
                for binding in self._bindings(node)[1]
                if binding.kind != "except"
            ]
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            bound = [*self._members.get(node.attr, ())]
        elif (name := self._getattr_name(node)) is not None:
            bound = [*self._members.get(name, ())]
        else:
            return []
        return [f for b in bound if b is not None for f in self._def_functions(b)]

    def _def_functions(self, node: ast.AST) -> list[ast.AST]:
        """Return the function `node`, or the methods that an instance of the
        class `node`, or of a class of its family, runs unnamed."""
        if not isinstance(node, ast.ClassDef):
            return [node]
        family = self._family[id(node)]
        return [
            item
            for cls in self._of(ast.ClassDef)
            if isinstance(cls, ast.ClassDef) and self._family[id(cls)] == family
            for item in cls.body
            if isinstance(item, ast.FunctionDef) and item.name in IMPLICIT
        ]

    def _kept(self) -> Iterator[Site]:
        """Yield each place that keeps a context, a comm, or a member of the comm
        past the call that received it, or declares an attribute, a class field,
        or a module global of a context or comm type."""
        for node in self._of(ast.Assign, ast.AugAssign, ast.AnnAssign):
            assert isinstance(node, ast.Assign | ast.AugAssign | ast.AnnAssign)
            scope = self.scope[id(node)]
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            kept = any(self._keeps(t) for t in targets)
            declared = isinstance(node, ast.AnnAssign) and self._names_type(
                node.annotation, CONTEXTS | COMMS
            )
            if declared and (kept or not isinstance(scope, _FUNCTIONS)):
                yield Site("comm", node.lineno)
                continue
            if kept and node.value is not None and self._holds(node.value, scope):
                yield Site("comm", node.lineno)
        for node in self._of(ast.Call):
            assert isinstance(node, ast.Call)
            scope, func = self.scope[id(node)], node.func
            passed = [*node.args, *(k.value for k in node.keywords)]
            if (set_to := self._setattr(node)) is not None:
                passed = [set_to[2]]
            elif not (
                isinstance(func, ast.Attribute)
                and func.attr in ADDS
                and self._keeps(func.value)
            ):
                continue
            if any(self._holds(value, scope) for value in passed):
                yield Site("comm", node.lineno)

    def _keeps(self, target: ast.expr) -> bool:
        """Return whether a value assigned to `target`, or added to it, outlives
        the call: an attribute, a subscript, or a name of the module."""
        if isinstance(target, ast.Tuple | ast.List):
            return any(self._keeps(t) for t in target.elts)
        if isinstance(target, ast.Starred):
            return self._keeps(target.value)
        if isinstance(target, ast.Name):
            return self._bindings(target)[0] is self.tree and not isinstance(
                self.scope[id(target)], ast.Module
            )
        return isinstance(target, ast.Attribute | ast.Subscript)

    def _held_names(self, scope: ast.AST) -> frozenset[str]:
        """Return the names that hold a context or a comm in the function `scope`:
        its parameters of those types or named `ctx` or `comm`, those of the
        function around it that it does not shadow, its own names that a value
        holding one is assigned, added, or given as a default to, or that a `for`
        loop binds to an item of a container that holds one, and the functions it
        defines that read one. Outside a function no name holds one."""
        if not isinstance(scope, _FUNCTIONS):
            return frozenset()
        if (known := self._held.get(id(scope))) is not None:
            return known
        up = self.scope[id(scope)]
        while not isinstance(up, (*_FUNCTIONS, ast.Module)):
            up = self.scope[id(up)]
        params = _params(scope.args)
        names = set(self._held_names(up)) - {p.arg for p in params}
        for p in params:
            typed = p.annotation is not None and self._names_type(
                p.annotation, CONTEXTS | COMMS
            )
            if typed or p.arg in ("ctx", "comm"):
                names.add(p.arg)
        own = self._own(scope)
        flows = [(arg.arg, default) for arg, default in _defaults(scope.args)]
        for node in own:
            if isinstance(node, ast.For):
                for name, binding in _loop_bindings(node.target, node.iter):
                    if isinstance(binding.node, ast.expr):
                        flows.append((name.id, binding.node))
            elif isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    for place, part in _pairs(target, node.value):
                        if isinstance(place, ast.Name) and node.value is not None:
                            flows.append((place.id, part or node.value))
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ADDS
                and isinstance(node.func.value, ast.Name)
            ):
                receiver = node.func.value.id
                passed = [*node.args, *(k.value for k in node.keywords)]
                flows += [(receiver, value) for value in passed]
        while grown := {
            name
            for name, value in flows
            if name not in names and self._holds_named(value, frozenset(names))
        }:
            names |= grown
        held = frozenset(names)
        self._held[id(scope)] = held | {
            node.name
            for node in own
            if isinstance(node, ast.FunctionDef) and self._captures(node, held)
        }
        return self._held[id(scope)]

    def _captures(self, function: ast.AST, held: frozenset[str]) -> bool:
        """Return whether `function` reads a name of `held` that it does not
        shadow, or the comm or a member of it, or casts to a context or comm
        type."""
        assert isinstance(function, _FUNCTIONS)
        free = held - {p.arg for p in _params(function.args)}
        return any(
            (isinstance(n, ast.Name) and n.id in free)
            or self._is_cast_to(n, CONTEXTS | COMMS)
            or (self._reads(n) and self._comm_value(n))
            for n in self._walk(function)
        )

    def _holds(self, value: ast.expr, scope: ast.AST) -> bool:
        """Return whether `value`, in `scope`, is or holds a context or a comm."""
        return self._holds_named(value, self._held_names(scope))

    def _holds_named(self, value: ast.expr, held: frozenset[str]) -> bool:
        """Return whether `value` is or holds a context, the comm, or a member of
        it, where the names of `held` hold a context or the comm: one of them, a
        lambda that reads one, a `cast` of one or to a context or comm type, and
        what `_parts` holds."""
        if isinstance(value, ast.Name) and value.id in held:
            return True
        if isinstance(value, ast.Lambda):
            return self._captures(value, held)
        if (inner := self._cast_value(value)) is not None:
            typed = self._is_cast_to(value, CONTEXTS | COMMS)
            return typed or self._holds_named(inner, held)
        if any(self._holds_named(part, held) for part in self._parts(value)):
            return True
        return self._comm_value(value)

    def _names_type(self, node: ast.expr, types: frozenset[str]) -> bool:
        """Return whether the annotation or type `node` names one of `types` under
        any name that a binding gives it, also inside a union, a subscript, or a
        string."""
        return self._type_in(node, self.scope.get(id(node), self.tree), types)

    def _type_in(self, node: ast.expr, scope: ast.AST, types: frozenset[str]) -> bool:
        """Return whether `node`, read in `scope`, holds an attribute named like
        one of `types`, or a name that stands for a dotted name whose last name is
        one, also inside a string that parses."""
        for part in ast.walk(node):
            if isinstance(part, ast.Attribute) and part.attr in types:
                return True
            if isinstance(part, ast.Name):
                where = self._lookup(scope, part.id)
                bindings = [] if where is None else self._names[id(where)][part.id]
                paths = self._follow(bindings, frozenset({part.id}))
                if any(path.rsplit(".", 1)[-1] in types for path in paths):
                    return True
            elif isinstance(part, ast.Constant) and isinstance(part.value, str):
                try:
                    parsed = ast.parse(part.value, mode="eval").body
                except SyntaxError:
                    continue
                if self._type_in(parsed, scope, types):
                    return True
        return False

    def floor(self) -> Iterator[Site]:
        """Yield each running maximum kept by hand, at its assignment or `if`."""
        for assignment in self._of(ast.Assign, ast.AnnAssign):
            assert isinstance(assignment, ast.Assign | ast.AnnAssign)
            value = assignment.value
            if not (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id == "max"
            ):
                continue
            targets = (
                assignment.targets
                if isinstance(assignment, ast.Assign)
                else [assignment.target]
            )
            args = {ast.unparse(arg) for arg in value.args}
            if any(ast.unparse(target) in args for target in targets):
                yield Site("floor", assignment.lineno)

        for branch in self._of(ast.If):
            assert isinstance(branch, ast.If)
            test = branch.test
            operands = (
                test.values
                if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)
                else [test]
            )
            increases = set()
            for operand in operands:
                if not isinstance(operand, ast.Compare) or len(operand.ops) != 1:
                    continue
                left, right = operand.left, operand.comparators[0]
                op = operand.ops[0]
                if isinstance(op, ast.Lt | ast.LtE):
                    increases.add((ast.unparse(left), ast.unparse(right)))
                elif isinstance(op, ast.Gt | ast.GtE):
                    increases.add((ast.unparse(right), ast.unparse(left)))
            if increases and any(
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and (ast.unparse(stmt.targets[0]), ast.unparse(stmt.value)) in increases
                for stmt in branch.body
            ):
                yield Site("floor", branch.lineno)


def _pairs(
    target: ast.expr, value: ast.expr | None
) -> Iterator[tuple[ast.expr, ast.expr | None]]:
    """Yield each target inside `target` with its part of `value`, or with None
    when a tuple unpacks it from a value that is no tuple of the same length."""
    if isinstance(target, ast.Tuple | ast.List):
        if isinstance(value, ast.Tuple | ast.List) and len(value.elts) == len(
            target.elts
        ):
            for t, v in zip(target.elts, value.elts):
                yield from _pairs(t, v)
        else:
            for t in target.elts:
                yield from _pairs(t, None)
    elif isinstance(target, ast.Starred):
        yield from _pairs(target.value, None)
    else:
        yield target, value


def _outside(node: ast.AST) -> list[ast.AST]:
    """Return the parts of a function, lambda, or class, or of a signature, that
    Python evaluates in the scope around the function or class: the decorators,
    the bases and keywords of a class, the return annotation, and each default and
    parameter annotation."""
    if isinstance(node, ast.FunctionDef):
        return [*node.decorator_list, *([node.returns] if node.returns else [])]
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *node.keywords]
    if isinstance(node, ast.arguments):
        return [*node.defaults, *(d for d in node.kw_defaults if d is not None)]
    if isinstance(node, ast.arg) and node.annotation is not None:
        return [node.annotation]
    return []


def _defaults(args: ast.arguments) -> Iterator[tuple[ast.arg, ast.expr]]:
    """Yield each parameter of `args` other than a positional-only one that has a
    default, with the default."""
    yield from zip(reversed(args.args), reversed(args.defaults))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if default is not None:
            yield arg, default


def _loop_bindings(
    target: ast.expr, iterable: ast.expr
) -> Iterator[tuple[ast.Name, _Binding]]:
    """Yield each name that a loop or comprehension target binds, with its binding:
    an item of `iterable` for a target that is a name, and for a name inside a
    tuple target the part that `_pairs` gives it of each item of a literal
    `iterable`, or no value."""
    if isinstance(target, ast.Name):
        yield target, _Binding("item", iterable)
        return
    items: Sequence[ast.expr | None] = [None]
    if isinstance(iterable, ast.Tuple | ast.List | ast.Set):
        items = iterable.elts
    for item in items:
        for place, part in _pairs(target, item):
            if isinstance(place, ast.Name):
                yield place, _OTHER if part is None else _Binding("value", part)


def _target_chain(node: ast.expr) -> tuple[ast.Name, tuple[str, ...]] | None:
    """Return the root name of the attribute `node` and the names read from it,
    or None when `node` is no attribute of a name."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not (parts and isinstance(node, ast.Name)):
        return None
    return node, tuple(reversed(parts))


def _nonzero_int(node: ast.expr) -> bool:
    """Return whether `node` is a nonzero int literal, including a negative one."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return (
        isinstance(node, ast.Constant) and type(node.value) is int and node.value != 0
    )


def _journal_pragma(node: ast.expr) -> bool:
    """Return whether `node` is a string or f-string starting `PRAGMA journal_mode`."""
    if isinstance(node, ast.JoinedStr) and node.values:
        node = node.values[0]
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.lower().startswith("pragma journal_mode")
    )


def _name(node: ast.expr) -> str:
    """Return the name that `node` is, or "" when it is no name."""
    return node.id if isinstance(node, ast.Name) else ""


def _params(args: ast.arguments) -> list[ast.arg]:
    extra = [a for a in (args.vararg, args.kwarg) if a is not None]
    return [*args.posonlyargs, *args.args, *args.kwonlyargs, *extra]


def _always_raises(body: Sequence[ast.stmt]) -> bool:
    """Return whether `body` ends in `raise` on every path through its last
    statement."""
    if not body:
        return False
    last = body[-1]
    if isinstance(last, ast.Raise):
        return True
    if isinstance(last, ast.If):
        return _always_raises(last.body) and _always_raises(last.orelse)
    return False


def _escapes(body: Iterable[ast.stmt]) -> bool:
    """Return whether a `return`, or a `break` or `continue` of a loop around
    `body`, leaves `body` before its end."""

    def leaves(node: ast.AST, in_loop: bool) -> bool:
        if isinstance(node, ast.Return):
            return True
        if isinstance(node, ast.Break | ast.Continue):
            return not in_loop
        if isinstance(node, _SCOPES):
            return False
        inner = in_loop or isinstance(node, _LOOPS)
        return any(leaves(child, inner) for child in ast.iter_child_nodes(node))

    return any(leaves(stmt, False) for stmt in body)


def _table(rows: Census) -> str:
    width = max(map(len, rows), default=6)
    lines = [" ".join([f"{'module':<{width}}", *(f"{r:>8}" for r in RULES)])]
    for module in sorted(rows):
        lines.append(
            " ".join([f"{module:<{width}}", *(f"{rows[module][r]:>8}" for r in RULES)])
        )
    totals = [sum(row[r] for row in rows.values()) for r in RULES]
    lines.append(" ".join([f"{'total':<{width}}", *(f"{n:>8}" for n in totals)]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the counts, each site with `--sites`, or lower the census with
    `--write`, and return 1 when a count rose above the census, else 0."""
    parser = argparse.ArgumentParser(
        description="Count the scenario boundary sites of each benchmark module."
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="the tree to read")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sites", action="store_true", help="print each site")
    group.add_argument("--write", action="store_true", help="lower the census")
    args = parser.parse_args(argv)
    root: Path = args.root
    found = census(root)
    limits: Census = json.loads((root / CENSUS).read_text())
    if args.sites:
        classes = registered(root)
        for path in benchmark_modules(root):
            for site in scan(path.read_text(), classes.get(path.name, frozenset())):
                print(f"{path.relative_to(root)}:{site.line}: {site.rule}")
    elif args.write:
        (root / CENSUS).write_text(census_text(lowered(found, limits)))
    else:
        print(_table(found))
    rose = risen(found, limits)
    for line in rose:
        print(f"scenario_boundary: risen above the census: {line}", file=sys.stderr)
    return 1 if rose else 0


if __name__ == "__main__":
    sys.exit(main())
