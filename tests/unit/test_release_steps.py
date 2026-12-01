# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Check that scenario releases pass multiple steps to `call_each`."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _step_calls(node: ast.AST, *, in_loop: bool = False) -> int:
    """Count the bare calls under `node`, outside nested defs and classes, and
    count a call in a loop as two."""
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return 2 if in_loop else 1
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return 0
    in_loop = in_loop or isinstance(node, (ast.For, ast.AsyncFor, ast.While))
    return sum(
        _step_calls(child, in_loop=in_loop) for child in ast.iter_child_nodes(node)
    )


def _multi_step_releases(source: str, filename: str) -> list[str]:
    return [
        f"{filename}:{method.lineno}: {cls.name}.release"
        for cls in ast.walk(ast.parse(source, filename))
        if isinstance(cls, ast.ClassDef)
        for method in cls.body
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
        and method.name == "release"
        and sum(_step_calls(stmt) for stmt in method.body) > 1
    ]


def test_scenario_releases_group_multiple_steps() -> None:
    """Every scenario release with multiple step calls passes them to `call_each`."""
    violations = [
        site
        for path in sorted((ROOT / "src/prism_bench/scenarios").rglob("*.py"))
        for site in _multi_step_releases(path.read_text(), str(path.relative_to(ROOT)))
    ]
    assert not violations, "Pass multiple steps to call_each:\n" + "\n".join(violations)


def test_release_scan_counts_bare_calls_and_loops() -> None:
    """The scan flags sequential and looped calls and counts a `call_each` call
    as one step."""
    source = """\
class Sequential:
    def release(self):
        if self.workers:
            with self.context:
                self.stop()
        try:
            self.close()
        finally:
            pass

class ForLoop:
    def release(self):
        for home in self.homes:
            home.disconnect()

class WhileLoop:
    def release(self):
        while self.homes:
            self.homes.pop().disconnect()

class Grouped:
    def release(self):
        call_each([partial(self.stop, ctx), self.close])
"""
    assert _multi_step_releases(source, "example.py") == [
        "example.py:2: Sequential.release",
        "example.py:12: ForLoop.release",
        "example.py:17: WhileLoop.release",
    ]
