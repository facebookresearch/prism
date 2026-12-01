# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Fail the unit suite on a comment or bare string under `src/`, `tests/`, or
`tools/` with a sentence that matches a history idiom in `_IDIOMS`. `ALLOWED`
exempts a sentence, and a row that matches none fails too."""

import ast
import io
import re
import tokenize
from collections.abc import Iterator
from pathlib import Path

ALLOWED: dict[tuple[str, str], str] = {}
"""Map each exempt (path, sentence) pair to its reason."""

_IDIOMS = {
    "before-comma": re.compile(r"^\W*(?:Before|Previously|Formerly),"),
    "commit-opener": re.compile(r"^\W*(?:At|Before|Until|Since) `[0-9a-f]{7,40}`,"),
    "did-before": re.compile(
        r"\bas (?:each|it|they|the \w+) (?:did|had it) before(?=\s*[,.;:!)\"']|\s*\Z)"
    ),
    "earlier-still": re.compile(r"\bearlier still\b"),
}
_MAY_HAVE_HISTORY = re.compile(
    rb"(?:Before|Previously|Formerly),|did\s+(?:#\s*)?before"
    rb"|had\s+(?:#\s*)?it\s+(?:#\s*)?before|earlier\s+(?:#\s*)?still"
    rb"|(?:At|Before|Until|Since)\s+(?:#\s*)?`[0-9a-f]{7,40}`,"
)
_SENTENCE_END = re.compile(r"""(?<=[.!?])["'”’`)}\]]*\s+(?=\S)|\Z""")
_Hit = tuple[str, int, str, str]


def _matches(block: str, path: str, line: int) -> Iterator[_Hit]:
    start = len(block) - len(block.lstrip())
    for end in _SENTENCE_END.finditer(block):
        stop = end.end()
        first = block[stop : stop + 1]
        if first and not (first.isupper() or first.isdigit() or first in "`\"'“‘([{"):
            continue
        sentence = " ".join(block[start:stop].split())
        for idiom, pattern in _IDIOMS.items():
            if pattern.search(sentence):
                yield path, line + block.count("\n", 0, start), idiom, sentence
                break
        start = stop


def _prose(source: str, path: str) -> Iterator[tuple[int, str]]:
    for node in ast.walk(ast.parse(source, filename=path)):
        match node:
            case ast.Expr(value=ast.Constant(value=str() as text), lineno=line):
                yield line, text

    block: list[str] = []
    first, column = 0, -1
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        line, col = token.start
        if line != first + len(block) or col != column:
            if block:
                yield first, "\n".join(block)
            first, column, block = line, col, []
        block.append(token.string[1:])
    if block:
        yield first, "\n".join(block)


def _scan(root: Path) -> list[_Hit]:
    hits: list[_Hit] = []
    for area in ("tests", "src", "tools"):
        for path in (root / area).rglob("*.py"):
            raw = path.read_bytes()
            if not _MAY_HAVE_HISTORY.search(raw):
                continue
            name = path.relative_to(root).as_posix()
            for line, block in _prose(raw.decode("utf-8"), name):
                hits.extend(_matches(block, name, line))
    return sorted(hits)


def _problems(hits: list[_Hit], allowed: dict[tuple[str, str], str]) -> list[str]:
    """Report sentences missing an exemption and exemptions missing a sentence."""
    seen = {(path, sentence) for path, _, _, sentence in hits}
    return [
        f"{path}:{line}: {sentence}"
        for path, line, _, sentence in hits
        if (path, sentence) not in allowed
    ] + [
        f"stale ALLOWED row: {path}: {sentence} ({allowed[path, sentence]})"
        for path, sentence in sorted(allowed.keys() - seen)
    ]


def test_tree_has_no_history() -> None:
    problems = _problems(_scan(Path(__file__).resolve().parents[2]), ALLOWED)
    assert not problems, "\n".join(problems)


def test_scan_reports_history_sentences(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "commit.py").write_bytes(
        b'"""Return the record on build `aaaaaaaaaaaa`.\n\n'
        b'At `be0a5f0e5`, `null` read as a missing param."""\n'
    )
    (src / "commit_wrap.py").write_bytes(b"# At\n# `0123abc`, the check ran twice.\n")
    (src / "doc.py").write_bytes(
        b'''def example():
    """Before the phase starts, the runner prepares the cache.
    Before, the test waited for the writer.
    The rank reads the file it wrote before the phase.
    The test reads the file as it did before any check.
    The readers agree, as each did
    before."""
    # Before, the test read the file twice.
    # The test read the file as it did
      # before.
    fixture = "Before, this string is assigned."
    "(Previously, the test used one rank.)"
'''
    )
    (src / "wrap.py").write_bytes(b'"""The rule holds, as it had\nit\nbefore."""\n')
    (src / "notes.py").write_bytes(b'# A rule.)\n# "The check ran earlier\n# still."\n')
    assert _scan(tmp_path) == [
        (
            "src/commit.py",
            3,
            "commit-opener",
            "At `be0a5f0e5`, `null` read as a missing param.",
        ),
        (
            "src/commit_wrap.py",
            1,
            "commit-opener",
            "At `0123abc`, the check ran twice.",
        ),
        ("src/doc.py", 3, "before-comma", "Before, the test waited for the writer."),
        ("src/doc.py", 6, "did-before", "The readers agree, as each did before."),
        ("src/doc.py", 8, "before-comma", "Before, the test read the file twice."),
        ("src/doc.py", 12, "before-comma", "(Previously, the test used one rank.)"),
        ("src/notes.py", 2, "earlier-still", '"The check ran earlier still."'),
        ("src/wrap.py", 1, "did-before", "The rule holds, as it had it before."),
    ]


def test_stale_keep_rows(tmp_path: Path) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "planted.py").write_bytes(b"# Before, the test used one reader.\n")
    allowed = {
        ("tools/planted.py", "Before, the test used one reader."): "matching row",
        ("tools/planted.py", "Before, the test used one writer."): "stale row",
    }
    assert _problems(_scan(tmp_path), allowed) == [
        "stale ALLOWED row: tools/planted.py: Before, the test used one writer. (stale row)"
    ]
