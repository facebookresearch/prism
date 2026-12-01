# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The remote scripts parse in every shell `sh -s` may be. macOS runs them with
bash 3.2 as `/bin/sh`, which ends a multi-line `$(` at the `)` of a case pattern,
so a case inside one must open each pattern with `(`, as POSIX allows."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted(
    [
        *(ROOT / "src/prism_bench/remote/scripts").glob("*.sh"),
        *(ROOT / "tests/support/fakeslurm").iterdir(),
    ]
)
CASE = re.compile(r"\bcase\s.*?\sin\b(.*)")
PATTERN = re.compile(r"^\s*[^\s(#;][^)]*\)")
COMMENT = re.compile(r"(^|\s)#.*")


def bare_patterns(text: str) -> list[int]:
    """Line numbers of case patterns without `(` inside a multi-line `$(`."""
    found: list[int] = []
    depth = 0
    in_case = False
    for number, line in enumerate(text.splitlines(), 1):
        code = line.split(" #", 1)[0]
        rest = code
        if depth and (opened := CASE.search(code)):
            in_case, rest = True, opened.group(1)
        if depth and in_case and PATTERN.match(rest):
            found.append(number)
        if re.search(r"\besac\b", code):
            in_case = False
        if code.rstrip().endswith("$("):
            depth += 1
        elif depth and code.strip() == ")":
            depth -= 1
    return found


def test_no_bare_case_pattern_in_a_command_substitution() -> None:
    found = {
        str(path.relative_to(ROOT)): lines
        for path in SCRIPTS
        if (lines := bare_patterns(path.read_text()))
    }
    assert found == {}


def test_the_scan_finds_a_bare_pattern() -> None:
    text = (
        "x=$(\n  for a in *; do\n    case $a in *[!a-z]*) continue ;; esac\n  done\n)\n"
    )
    fixed = text.replace("in *[", "in (*[")
    assert (bare_patterns(text), bare_patterns(fixed)) == ([3], [])


def input_dups(text: str) -> list[int]:
    """Line numbers of an input dup or close of an fd, `N<&M`, `<&M`, or `N<&-`,
    outside comments."""
    return [
        number
        for number, line in enumerate(text.splitlines(), 1)
        if "<&" in COMMENT.sub("", line)
    ]


def test_no_remote_script_dups_or_closes_an_fd_for_input() -> None:
    """When bash 3.2 or 4.2 reads a script on stdin, an input dup of stdin gets
    the same read buffer, so later redirects and closes of the two fds free it
    twice."""
    found = {
        str(path.relative_to(ROOT)): lines
        for path in sorted((ROOT / "src/prism_bench/remote/scripts").glob("*.sh"))
        if (lines := input_dups(path.read_text()))
    }
    assert found == {}


def test_the_scan_finds_each_input_dup_and_close() -> None:
    text = (
        'main "$@" 3<&0 </dev/null\n'
        "line=$(head -n 1 <&3)\n"
        'submit "$1" 3<&-\n'
        "# a comment may name 3<&0\n"
        "exec 4>&-\n"
    )
    assert input_dups(text) == [1, 2, 3]
