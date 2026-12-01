# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""No module in src/ or tools/ waits by select(2), which refuses an fd at or above
FD_SETSIZE, 1024, as the last sockets of a rank with 1024 workers are. The scan
finds `select.select` and `selectors.SelectSelector` reached through a name that
an import binds to the module, under any alias, and either one imported by name.
It does not see one reached through `getattr` or `importlib`, or one whose module
an import names only after a backslash that continues the import's line."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

WAITS = {"select": "select", "selectors": "SelectSelector"}
"""The select(2) wait of each module, by the module's name."""

_MAY_WAIT = re.compile(r"^\s*(?:import|from)\s[^\n]*\bselect", re.MULTILINE)
"""An import line that names `select` or `selectors`, which each form of a wait
needs, so a module without one needs no parse."""


def select_waits(source: str, name: str) -> list[str]:
    """Return `<name>:<line> <form>` for each select(2) wait of `source`, in line
    order."""
    if not _MAY_WAIT.search(source):
        return []
    tree = ast.parse(source)
    modules = {
        alias.asname or alias.name: alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name in WAITS
    }
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in WAITS:
            hits += [
                (node.lineno, f"from {node.module} import {alias.name}")
                for alias in node.names
                if alias.name == WAITS[node.module]
            ]
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = modules.get(node.value.id)
            if module is not None and node.attr == WAITS[module]:
                hits.append((node.lineno, f"{node.value.id}.{node.attr}"))
    return [f"{name}:{line} {form}" for line, form in sorted(hits)]


PLANTED = """\
import select
import select as io_wait
import selectors
from select import poll, select as pick
from selectors import DefaultSelector, SelectSelector

select.select([], [], [], 0)
io_wait.select([], [], [], 0)
wait = select.select
selectors.SelectSelector()
select.poll()
selectors.DefaultSelector()
"""
"""A module that waits by select(2) in each form the scan finds, beside the poll
and epoll waits it allows."""


def test_the_scan_finds_each_form_of_a_select_wait() -> None:
    assert select_waits(PLANTED, "planted.py") == [
        "planted.py:4 from select import select",
        "planted.py:5 from selectors import SelectSelector",
        "planted.py:7 select.select",
        "planted.py:8 io_wait.select",
        "planted.py:9 select.select",
        "planted.py:10 selectors.SelectSelector",
    ]


def test_no_module_waits_by_select() -> None:
    paths = sorted([*(ROOT / "src").rglob("*.py"), *(ROOT / "tools").rglob("*.py")])
    waits = [
        wait
        for path in paths
        for wait in select_waits(path.read_text(), str(path.relative_to(ROOT)))
    ]
    assert (len(paths) > 100, waits) == (True, [])
