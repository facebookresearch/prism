# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Each `open`, `.open`, `.read_text` or `.read_bytes` call in a function or module
code that names a shipped path, or in a function that a call passes one to, must
match `ALLOWED`, except in `read_shipped`. A shipped path is `resources.files`,
`__file__`, or a module constant bound from one. The scan matches names, so a
shipped path that reaches a read any other way, such as through a local, a return
value or a second call, escapes it."""

import ast
from collections import Counter
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFS = ast.FunctionDef | ast.AsyncFunctionDef
READS = {"read_text", "read_bytes", "open"}
ALLOWED: dict[tuple[str, str], tuple[int, str]] = {
    ("src/prism_bench/remote/bundle.py", "build_bundle"): (1, "writes a tar in memory"),
    ("src/prism_bench/scenarios/fio.py", "read_job"): (1, "reads the user's job file"),
}


def _scoped(node: ast.AST, prefix: str = "") -> Iterator[tuple[str, ast.AST]]:
    yield prefix, node
    for child in ast.iter_child_nodes(node):
        if isinstance(node, DEFS | ast.ClassDef) and child in node.body:
            yield from _scoped(child, f"{prefix}{node.name}.")
        elif not isinstance(child, ast.expr_context):
            yield from _scoped(child, prefix)


def _ref(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else ""


def _shipped_reads(trees: dict[str, ast.Module]) -> dict[tuple[str, str], int]:
    scopes = {path: list(_scoped(tree)) for path, tree in trees.items()}
    globals_ = [n for nodes in scopes.values() for scope, n in nodes if not scope]
    names = {"__file__", "resources.files"}
    for n in (n for nodes in scopes.values() for _, n in nodes):
        for a in n.names if isinstance(n, ast.Import | ast.ImportFrom) else []:
            full = f"{getattr(n, 'module', '')}.{a.name}".strip(".")
            if full == "importlib.resources":
                names.add(f"{a.asname or 'resources'}.files")
    size = 0
    while size != len(names):
        size = len(names)
        for n in globals_:
            if isinstance(n, ast.ImportFrom):
                seen = names | {"files"} if n.module == "importlib.resources" else names
                names.update(a.asname or a.name for a in n.names if a.name in seen)
            elif isinstance(n, ast.Assign | ast.AnnAssign) and n.value:
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                if not names.isdisjoint(map(_ref, ast.walk(n.value))):
                    names.update(t.id for t in targets if isinstance(t, ast.Name))
    shipped: set[str] = set()
    functions: dict[str, tuple[str, str]] = {}
    reads: Counter[str] = Counter()
    for path, nodes in scopes.items():
        mod = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
        module, package = mod.removesuffix(".__init__"), mod.rpartition(".")[0]
        imports = {}
        for n in (n for _, n in nodes if isinstance(n, ast.ImportFrom)):
            owner = resolve_name("." * n.level + (n.module or ""), package)
            for a in n.names:
                imports[a.asname or a.name] = f"{owner}.{a.name}"
        here = names | {k for k in imports if imports[k] == "importlib.resources.files"}
        uses = {p for p, n in nodes if _ref(n) in here}
        shipped.update(f"{module}.{p}".removesuffix(".") for p in uses)
        functions[module] = path, ""
        for prefix, n in nodes:
            scope = f"{module}.{prefix}".removesuffix(".")
            if isinstance(n, DEFS) and n.name != "read_shipped":
                functions[f"{module}.{prefix}{n.name}"] = path, prefix + n.name
            if isinstance(n, ast.Call):
                ref = _ref(n.func)
                if ref == "open" or getattr(n.func, "attr", "") in READS:
                    reads[scope] += 1
                args = n.args + [k.value for k in n.keywords] if prefix in uses else []
                if ref and any(here.intersection(map(_ref, ast.walk(a))) for a in args):
                    shipped.add(imports.get(ref, f"{module}.{ref}"))
    return {s: reads[n] for n, s in functions.items() if n in shipped and reads[n]}


def test_every_shipped_read_is_named_or_allowed() -> None:
    paths = sorted((ROOT / "src/prism_bench").rglob("*.py"))
    trees = {p.relative_to(ROOT).as_posix(): ast.parse(p.read_bytes()) for p in paths}
    allowed = {site: count for site, (count, _) in ALLOWED.items()}
    assert _shipped_reads(trees) == allowed


def test_every_form_of_shipped_read_counts() -> None:
    path = "src/prism_bench/m.py"
    src = """from .n import DATA as ALIAS
from importlib import resources as res
ROOT = __file__
def inline(): return resources.files("p").read_text()
def own(): return ROOT.read_bytes()
class Page:
    def render(self): return ALIAS.open()
def passed(p): return open(p)
def renamed(): return res.files("p").read_text()
def aliased():
    import importlib.resources as _ir
    return _ir.files("p").read_bytes()
def user(p): return p.read_text()
passed(ROOT)
open(ROOT)"""
    trees = {path: ast.parse(src), "src/prism_bench/n.py": ast.parse("DATA = __file__")}
    found = ("", "inline", "own", "Page.render", "passed", "renamed", "aliased")
    expected = {n: 1 for n in found}
    assert _shipped_reads(trees) == {(path, n): c for n, c in expected.items()}
