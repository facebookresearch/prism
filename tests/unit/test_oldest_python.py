# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Code that Python 3.10, the oldest that `requires-python` in pyproject.toml
names, cannot run, found by parsing it, so a newer interpreter finds it too."""

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECKING = ("TYPE_CHECKING", "typing.TYPE_CHECKING")


def _dotted(node: ast.AST) -> str | None:
    """Return `node` as `name` or `name.attr` when it is a name or an attribute
    of a name, else None."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return node.id if isinstance(node, ast.Name) else None


def _unevaluated(tree: ast.Module) -> set[int]:
    """Return the ids of the nodes of `tree` that Python never evaluates: those of
    an `if TYPE_CHECKING:` block, and, when the module imports `annotations` from
    `__future__`, those of its annotations."""
    lazy = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body
    )
    roots: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _dotted(node.test) in CHECKING:
            roots += node.body
        elif not lazy:
            continue
        elif isinstance(node, ast.arg) and node.annotation is not None:
            roots.append(node.annotation)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns:
            roots.append(node.returns)
        elif isinstance(node, ast.AnnAssign):
            roots.append(node.annotation)
    return {id(inner) for root in roots for inner in ast.walk(root)}


def _array_subscripts(path: Path) -> Iterator[str]:
    """Yield `<path>:<line>` for each subscript of `array` or `array.array` in
    `path` that Python evaluates."""
    text = path.read_text()
    # Formatted code writes no space before a subscript's bracket.
    if "array[" not in text:
        return
    tree = ast.parse(text, str(path))
    skipped = _unevaluated(tree)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and id(node) not in skipped
            and _dotted(node.value) in ("array", "array.array")
        ):
            yield f"{path.relative_to(ROOT)}:{node.lineno}"


@pytest.mark.integration
def test_no_module_subscripts_array_at_run_time() -> None:
    """No module of src, tests, or tools evaluates a subscript of `array.array`,
    which Python accepts only from 3.12 on, so on 3.10 and 3.11 a module-level
    alias such as `Frame = tuple[dict[str, Any], array[int]]` makes every import
    of its module raise `TypeError`. The test skips the annotations of a module
    that imports `annotations` from `__future__`, which Python keeps as
    strings. Reading every module of src, tests, and tools, and parsing each that
    holds `array[`, takes over 2 s on CI, so it runs with the integration tests."""
    found = [
        hit
        for top in ("src", "tests", "tools")
        for path in sorted((ROOT / top).rglob("*.py"))
        for hit in _array_subscripts(path)
    ]

    assert found == []
