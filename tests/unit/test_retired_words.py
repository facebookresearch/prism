# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Retired wording stays out of the tree's text files and a report's pages.

Besides the words of `RETIRED`, a line may not hold `RETIRED_PHRASE`, the old
name of the Benchmarks menu's `Featured benchmarks` option or its old URL key
`@crit`.

The tree scan checks every line of every regular file that decodes as UTF-8,
tests included, except:
- symlinks, and a file named `.git`, which names a worktree's git dir by path;
- at any depth, the directories named in `SKIP_NAMES`, which are `.git`,
  caches, virtual envs, `prism-work`, `out`, `prism-out` and `frames`, and the
  directories whose names end in `.egg-info` or start with `evals`;
- at the top only, the directories named in `TOP_SKIP_NAMES`;
- CHANGELOG.md from the first `## ` heading after `## Unreleased`, the released
  sections, which keep the earlier wording;
- tools/fault_matrix.py and tests/faults/test_fault_matrix.py, which name a
  fault's detection class, and this file, which names the retired words;
- the lines of `EXACT_LINES`: the detection classes in tools/gen_docs.py and a
  docstring of tests/unit/test_gen_docs.py, and the saved `?kpi=` link in two
  lines of tests/unit/test_overview.py.

The report scan checks every line of the regular files of a three-system report
by the same name, symlink and UTF-8 rules, with no other exception.
"""

import os
import re
from collections.abc import Iterator
from itertools import groupby, pairwise
from pathlib import Path

import pytest
from support.catalog_fixtures import report
from test_overview import system

ROOT = Path(__file__).resolve().parents[2]
RETIRED = {"grade", "grades", "graded", "grading", "ungraded"}
RETIRED_PHRASE = re.compile(r"(?i:critical[ _-]+set)|(?i:critica)lS(?i:et)|@crit\b")
SKIP_NAMES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".hypothesis",
    ".venv",
    "venv",
    "prism-work",
    "out",
    "prism-out",
    "frames",
}
# Skipped only at the top of the tree: src/prism_bench/dist and tests/agent_evals/qualify are tracked.
TOP_SKIP_NAMES = {"build", "dist", "demo", "work", "dash", "qualify"}
SKIP_FILES = {
    "tools/fault_matrix.py",
    "tests/faults/test_fault_matrix.py",
    "tests/unit/test_retired_words.py",
}
EXACT_LINES = {
    "tools/gen_docs.py": {
        "def _detection_row(label: str, grades: Counter[str]) -> str:",
        'attributed = grades["caught"] + grades["counted"]',
        'detected = attributed + grades["not attributed"]',
        'counts = [detected, attributed, grades["not attributed"], grades["gap"]]',
        'counts += [grades["absorbed"], grades["n/a"]]',
        "of each benchmark's cells (`fault_matrix.grade`), and the reason of each",
        "grades = Counter(map(fault_matrix.grade, cells.values()))",
        "summary.append(_detection_row(page, grades))",
        "total += grades",
    },
    "tests/unit/test_gen_docs.py": {'benchmark\'s cells by grade."""'},
    "tests/unit/test_overview.py": {
        'for query in ("?", "?hide=b", "?hide=c", "?kpi=grade")',
        'for query in ("?", "?kpi=grade"):',
    },
}


def _skip_dir(name: str, top: bool) -> bool:
    return (
        name in SKIP_NAMES
        or (top and name in TOP_SKIP_NAMES)
        or name.endswith(".egg-info")
        or name.startswith("evals")
    )


def _files(root: Path) -> Iterator[Path]:
    for directory, dirs, files in os.walk(root, followlinks=False):
        parent = Path(directory)
        top = parent == root
        dirs[:] = [
            name
            for name in dirs
            if not _skip_dir(name, top) and not (parent / name).is_symlink()
        ]
        for name in files:
            # A worktree's .git is a file that names its git dir by path.
            if name == ".git":
                continue
            path = parent / name
            if not path.is_symlink() and path.is_file():
                yield path


def _has_retired_word(line: str) -> bool:
    """Whether a word of `line`, split at each character that is not a letter or
    digit and at each lower-to-upper case step, is in `RETIRED`."""
    if "grad" not in line.lower():
        return False
    for is_word, chars in groupby(line, lambda c: c.isalpha() or c.isdigit()):
        if not is_word:
            continue
        word = "".join(chars)
        cuts = [
            i
            for i, (a, b) in enumerate(pairwise(word), 1)
            if a.islower() and b.isupper()
        ]
        if any(
            word[a:b].lower() in RETIRED for a, b in pairwise([0, *cuts, len(word)])
        ):
            return True
    return False


def test_the_retired_word_rule_splits_at_token_boundaries() -> None:
    """A retired word counts whole or as a camelCase part, never inside a longer
    word such as `degraded`, `upgrade` or `linear-gradient`."""
    assert _has_retired_word("gradeCount")
    assert _has_retired_word("test_rule_24_grades")
    assert _has_retired_word("Decision-grade rows")
    assert _has_retired_word("an ungraded row")
    assert not _has_retired_word("degraded timing")
    assert not _has_retired_word("upgrade")
    assert not _has_retired_word("linear-gradient")


def _word_boundary(line: str, index: int) -> bool:
    """Whether `index` of `line` starts or ends a word: an end of the line, a
    character on either side that is not a letter or digit, or a lower-to-upper
    case step."""
    if index in (0, len(line)):
        return True
    left, right = line[index - 1], line[index]
    return (
        not (left.isalpha() or left.isdigit())
        or not (right.isalpha() or right.isdigit())
        or (left.islower() and right.isupper())
    )


def _has_retired_phrase(line: str) -> bool:
    """Whether `line` holds the whole key `@crit` or the retired phrase as whole
    words joined by spaces, underscores, hyphens, or a lower-to-upper case step."""
    return any(
        _word_boundary(line, match.start()) and _word_boundary(line, match.end())
        for match in RETIRED_PHRASE.finditer(line)
    )


def test_the_retired_phrase_rule_splits_at_token_boundaries() -> None:
    """The retired phrase matches across spaces, underscores, hyphens, or a
    camelCase boundary. The key `@crit` matches whole. A longer word or a comma
    between the words prevents a match."""
    assert _has_retired_phrase("Critical set")
    assert _has_retired_phrase("CRITICAL_SET")
    assert _has_retired_phrase("test_board_falls_back_to_the_critical_set")
    assert _has_retired_phrase("a Critical  Set")
    assert _has_retired_phrase("criticalSet")
    assert _has_retired_phrase("critical-set")
    assert _has_retired_phrase("pick=@crit")
    assert _has_retired_phrase("`@crit`,")
    assert not _has_retired_phrase("critical settings")
    assert not _has_retired_phrase("Serialized critical sections")
    assert not _has_retired_phrase("critical, set")
    assert not _has_retired_phrase("noncritical set")
    assert not _has_retired_phrase("@critical")
    assert not _has_retired_phrase("non-critical-settings")


def test_the_tree_scan_reads_and_skips_by_place(tmp_path: Path) -> None:
    """Over a tree that holds the word in each place, the scan reads the
    Unreleased changelog section, the dist and qualify directories below the top,
    and files named like a skipped directory, and skips the released section, the
    dist and qualify directories at the top, a skipped directory at any depth,
    and a .git file. The tree also holds the retired phrase and the old URL key
    in one file each."""
    # Under out, which the census skips, so a basetemp inside the checkout stays clean.
    root = tmp_path / "out" / "tree"
    files = {
        "CHANGELOG.md": "# Changelog\n\n## Unreleased\n\n- a grade\n\n## 0.1.0\n\n- a grade\n",
        "dist/a.md": "grade\n",
        "qualify/a.md": "grade\n",
        "src/pkg/dist/a.md": "grade\n",
        "tests/agent_evals/qualify/a.md": "grade\n",
        "tests/agent_evals/evals_notes.md": "grade\n",
        "docs/frames": "grade\n",
        "docs/menu.md": "Critical set\n",
        "docs/url.md": "?pick=@crit\n",
        "docs/figures/map/frames/a.md": "grade\n",
        ".git": "gitdir: /w/worktrees/grade\n",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    assert sorted(_hits(root, root, {})) == [
        "CHANGELOG.md:5",
        "docs/frames:1",
        "docs/menu.md:1",
        "docs/url.md:1",
        "src/pkg/dist/a.md:1",
        "tests/agent_evals/evals_notes.md:1",
        "tests/agent_evals/qualify/a.md:1",
    ]


def _hits(root: Path, base: Path, pending: dict[str, set[str]]) -> list[str]:
    hits = []
    for path in _files(root):
        file = path.relative_to(base).as_posix()
        if file in SKIP_FILES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lowered = text.lower()
        if "grad" not in lowered and "crit" not in lowered and file not in pending:
            continue
        allowed = pending.get(file, set())
        unreleased = False
        for number, line in enumerate(text.splitlines(), 1):
            if file == "CHANGELOG.md" and line.startswith("## "):
                if unreleased:
                    break
                unreleased = line == "## Unreleased"
            if line.strip() in allowed:
                allowed.remove(line.strip())
            elif _has_retired_word(line) or _has_retired_phrase(line):
                hits.append(f"{file}:{number}")
    return hits


def test_retired_words_are_absent_from_the_tree() -> None:
    """Scan the tree with the exceptions of the module docstring, and fail when
    a line of `EXACT_LINES` matches no line of its file."""
    pending = {file: lines.copy() for file, lines in EXACT_LINES.items()}
    hits = _hits(ROOT, ROOT, pending)
    assert not hits, "Retired words on these lines:\n" + "\n".join(sorted(hits))
    stale = [f"{file}: {line}" for file, lines in pending.items() for line in lines]
    assert not stale, "Exceptions without a matching line:\n" + "\n".join(sorted(stale))


@pytest.mark.integration
def test_retired_words_are_absent_from_a_report(tmp_path: Path) -> None:
    """Scan the files of a three-system report, which can take 4 s to build on a
    loaded host, so this test runs with the integration suite."""
    out = report(tmp_path, a=system("a"), b=system("b"), c=system("c"))
    hits = _hits(out, tmp_path, {})
    assert not hits, "Retired words on these lines:\n" + "\n".join(sorted(hits))
