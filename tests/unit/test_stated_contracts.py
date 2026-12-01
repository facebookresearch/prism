# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Each public statement of a contract says what the code does. The visibility
pages call a poll's latency its poll time and bound the delay from the publish to
the first read only by its bracket. Every statement of the one-JSON-document
`--json` contract names `prism launch` and `prism remote follow` with what each
prints, and `prism launch` passes each rank's stdout through. One section of the
docs says why a process stays live after SIGKILL. Outside it, of the docs, the
Unreleased section of CHANGELOG.md, and the files of `scanned_files`, each read as
raw text, no file but this one holds a sentence that names SIGKILL beside a word of
`CAUSE`. Every table of the graphs page sits in a box that scrolls it inside its
grid column. A sentence outside docs/timing-protocol.md that mentions the true
wall, rate, or delay names that page, whose proof states the clock premise. No
public doc but CHANGELOG.md names in code a helper that `tools/scenario_boundary.py`
counts as deleted, or says that a scenario raises `VerifyMismatch`."""

import json
import re
import shlex
import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from check_headers import CHECKED_DIRS, checked_files
from scenario_boundary import DELETED
from support.catalog_fixtures import controls, metadata, report
from support.fake_dom import dom
from support.node import needs_node
from test_caption_outcomes import board as polled_board
from test_caption_outcomes import polled
from test_doc_links import DOC_SET, ROOT

from prism_bench import cli, runner
from prism_bench.record import RunRecord
from prism_bench.remote import facts
from prism_bench.remote.exec import StepResult, run_step
from prism_bench.scenarios.selftest import SleepScenario

SOURCES = sorted(
    p for pattern in ("src/**/*.py", "src/**/*.js") for p in ROOT.glob(pattern)
)
SENTENCE = re.compile(r"(?<=[.!?])\s+")


def hits(pattern: re.Pattern[str], paths: list[Path]) -> list[str]:
    """Return `path:line` for each sentence of `paths` that `pattern` matches."""
    found = []
    for path in paths:
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if any(pattern.search(s) for s in SENTENCE.split(line)):
                found.append(f"{path.relative_to(ROOT)}:{n}")
    return found


@pytest.mark.parametrize(
    "pattern",
    [
        # The op's latency runs from after the collective behind the publish to the
        # end of the seeing try, so it is not the delay that `bracket` bounds.
        pytest.param(
            re.compile(r"visibility delay", re.IGNORECASE), id="visibility-delay"
        ),
        pytest.param(
            re.compile(r"latenc[^.]*\b(?:is|are) the [\w' ]*\bdelays?\b"),
            id="latency-is-the-delay",
        ),
        # Only the bracket bounds the delay from below, as `delay_lower`.
        pytest.param(
            re.compile(r"^(?!.*\bbracket)(?=.*\b(?:delays?|p50)\b).*\blower bound\b"),
            id="delay-lower-bound",
        ),
    ],
)
def test_poll_time_is_never_called_a_delay(pattern: re.Pattern[str]) -> None:
    assert hits(pattern, [*DOC_SET, *SOURCES]) == []


def test_visibility_pages_state_what_the_poll_time_bounds() -> None:
    """Both pages say that the poll time bounds the delay from neither side, and
    name the bracket that does."""
    pages = sorted(ROOT.glob("src/prism_bench/scenarios/docs/*.md"))
    stated = [
        p.name
        for p in pages
        if "neither a lower nor an upper bound on the delay" in p.read_text()
    ]
    assert stated == ["coord.visibility.md", "swarm.board.md"]


OWNER = ("docs/launch-your-own.md", "What SIGKILL cannot end")
"""The file and section of the one statement of what SIGKILL cannot end."""
KILL = re.compile(
    r"\bSIGKILL|\bkill\W+(?:s\W+)?(?:9|KILL)\b|\bsignal\W+9\b", re.IGNORECASE
)
"""SIGKILL, also as signal 9 and as the `kill -9`, `kill -KILL`, or `kill -s KILL`
that sends it. Any run of characters that are not word characters may separate the
words of a form, such as a line break with the comment mark after it, or the quotes
and `+` between two string literals."""
CAUSE = re.compile(
    r"(?i:\bmounts?\b|\bnfs\b|\blustre\b|\bstorage\b|\bwrite\W*back\b|\bdirty\b"
    r"|\b(?:un)?killable\b|\buninterruptib|\btask_[a-z_]+|\bhung\b|\bhangs?\b"
    r"|\bservers?\b|\bdisks?\b|\bdevices?\b|\bI/O\b|\bfile\W*systems?\b|\bfsync"
    r"|\boff\W+the\W+bus\b)"
    r"|`D`|\bD\W+state\b|\bstate\W+D\b|\bin\W+D\b"
)
"""A word that says why a process stays live after the kill signal. As in `KILL`,
any run of characters that are not word characters may separate the words of a
phrase, such as `off the bus`."""
PARAGRAPH = re.compile(r"\n[ \t]*\n")
"""A blank line, which ends a paragraph."""
MARK = re.compile(r"^[ \t]*(?:#+|//+|/\*+|\*+/?|;+)", re.MULTILINE)
"""A comment mark that starts a line: `#`, `//`, `/*`, the `*` or `*/` of a block
comment, or the `;` of a fio job file."""
HEADING = re.compile(r"^#+(.*)", re.MULTILINE)
"""A Markdown heading, as any line that starts with `#`."""
DATA = (".fio", ".md", ".txt", ".yaml")
"""The suffixes of the files, such as fio job files, plans, and the leak patterns,
that the guard reads beside the code files of `checked_files`."""


def scanned_files(root: Path) -> list[Path]:
    """Return the files under src, tests, and tools of `root` that the guard reads:
    those of `checked_files`, then each other file whose suffix `DATA` lists, sorted."""
    code = checked_files(root)
    data = (p for d in CHECKED_DIRS for p in (root / d).rglob("*") if p.suffix in DATA)
    return [*code, *sorted(set(data) - set(code))]


CODE = scanned_files(ROOT)
SELF = "tests/unit/test_stated_contracts.py"
SELF_FOUND = 5
"""How many sentences that name SIGKILL beside a word of `CAUSE` this file holds.
Its planted cases name them on purpose and cannot pin their own text, so an edit of
them may change the count."""


def hinted(text: str) -> bool:
    """Return whether `text` holds `kill` or `signal` in any case, as each form of
    `KILL` does however its words wrap."""
    low = text.lower()
    return "kill" in low or "signal" in low


def sigkill_causes(paths: list[Path], root: Path) -> list[str]:
    """Return `path: sentence` for each sentence of `paths` that names SIGKILL, as
    `KILL` finds it, beside a word of `CAUSE`, outside the `OWNER` section. Each
    file is read as raw text, code and strings included, and of CHANGELOG.md only
    the Unreleased section, since the section of a released version quotes the docs
    of that version. A blank line ends a paragraph. Each paragraph is split into
    sentences once each run of whitespace, and each comment mark of `MARK`, is one
    space, so a sentence that wraps counts whole."""
    found = []
    for path in paths:
        rel = str(path.relative_to(root))
        text = path.read_text()
        if path.name == "CHANGELOG.md":
            text = text.split("\n## ")[1]
        if not hinted(text):
            continue
        heading = ""
        for paragraph in PARAGRAPH.split(text):
            if path.suffix == ".md":
                heading = [heading, *HEADING.findall(paragraph)][-1].strip()
            if (rel, heading) == OWNER or not hinted(paragraph):
                continue
            for sentence in SENTENCE.split(" ".join(MARK.sub(" ", paragraph).split())):
                if KILL.search(sentence) and CAUSE.search(sentence):
                    found.append(f"{rel}: {sentence}")
    return found


def test_one_section_says_what_sigkill_cannot_end() -> None:
    """Outside `OWNER`, of the public docs, the Unreleased section of CHANGELOG.md,
    and the files of `scanned_files`, no file but this one holds a sentence that
    names SIGKILL beside a word of `CAUSE`, and this file holds `SELF_FOUND` of
    them. The message lists every such sentence."""
    found = sigkill_causes(sorted({*DOC_SET, *CODE}), ROOT)
    others: dict[str, tuple[str, ...]] = {}
    for f in found:
        path, sentence = f.split(": ", 1)
        if path != SELF:
            others[path] = (*others.get(path, ()), sentence)
    mine = sum(f.startswith(f"{SELF}: ") for f in found)
    assert (others, mine) == ({}, SELF_FOUND), found


DOC = "docs/launch-your-own.md"
LOG = "CHANGELOG.md"


@pytest.mark.parametrize(
    ("path", "text", "found"),
    [
        pytest.param(
            DOC,
            "## Budget\n\nA rank on a `hard`\nNFS mount outlives SIGKILL.\n",
            [f"{DOC}: A rank on a `hard` NFS mount outlives SIGKILL."],
            id="wrapped",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nA rank in the `D` state outlives SIGKILL.\n",
            [f"{DOC}: A rank in the `D` state outlives SIGKILL."],
            id="d-state",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nA process in state D outlives SIGKILL.\n",
            [f"{DOC}: A process in state D outlives SIGKILL."],
            id="state-d",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nA rank in fsync(2) on a hung filesystem outlives SIGKILL.\n",
            [f"{DOC}: A rank in fsync(2) on a hung filesystem outlives SIGKILL."],
            id="hung-filesystem",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nSIGKILL does not end a rank whose file server stopped.\n",
            [f"{DOC}: SIGKILL does not end a rank whose file server stopped."],
            id="server",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nUninterruptible sleep keeps a rank live after sigkill.\n",
            [f"{DOC}: Uninterruptible sleep keeps a rank live after sigkill."],
            id="case",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nA rank in TASK_UNINTERRUPTIBLE outlives SIGKILL.\n",
            [f"{DOC}: A rank in TASK_UNINTERRUPTIBLE outlives SIGKILL."],
            id="task-state",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nAn unkillable rank outlives SIGKILL.\n",
            [f"{DOC}: An unkillable rank outlives SIGKILL."],
            id="unkillable",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nA `kill -9` cannot end a rank on a dead disk.\n",
            [f"{DOC}: A `kill -9` cannot end a rank on a dead disk."],
            id="kill-9",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nA `kill -s KILL` cannot end a rank on Lustre.\n",
            [f"{DOC}: A `kill -s KILL` cannot end a rank on Lustre."],
            id="kill-s",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nSignal 9 does not end a rank with dirty pages.\n",
            [f"{DOC}: Signal 9 does not end a rank with dirty pages."],
            id="signal-9",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nA rank blocked on I/O outlives SIGKILL.\n",
            [f"{DOC}: A rank blocked on I/O outlives SIGKILL."],
            id="io",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nA rank on a dead device outlives SIGKILL.\n",
            [f"{DOC}: A rank on a dead device outlives SIGKILL."],
            id="device",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nA rank stuck in the kernel outlives SIGKILL.\n",
            [],
            id="stuck-in-the-kernel",
        ),
        pytest.param(
            DOC,
            "## What SIGKILL cannot end\n\nA rank on a `hard`\nNFS mount outlives"
            " SIGKILL.\n",
            [],
            id="owner",
        ),
        pytest.param(
            LOG,
            "# Changelog\n\n## Unreleased\n\n- A rank on NFS outlives SIGKILL.\n\n"
            "## 0.1.0\n\n- A rank on a mount outlives SIGKILL.\n",
            [f"{LOG}: - A rank on NFS outlives SIGKILL."],
            id="changelog-released",
        ),
        pytest.param(
            DOC,
            "## Budget\n\nA `kill\n-9` cannot end a rank on a dead disk.\n",
            [f"{DOC}: A `kill -9` cannot end a rank on a dead disk."],
            id="kill-9-wraps",
        ),
        pytest.param(
            "tools/m.py",
            "# A rank on NFS outlives signal\n# 9 here.\nX = 1\n",
            ["tools/m.py: A rank on NFS outlives signal 9 here."],
            id="signal-9-wraps",
        ),
        pytest.param(
            "tools/m.sh",
            "# A rank on NFS outlives kill\n# -9 here.\n",
            ["tools/m.sh: A rank on NFS outlives kill -9 here."],
            id="kill-9-wraps-in-a-comment",
        ),
        pytest.param(
            "src/m.js",
            "// A rank on NFS outlives kill -s\n// KILL here.\n",
            ["src/m.js: A rank on NFS outlives kill -s KILL here."],
            id="kill-s-wraps",
        ),
        pytest.param(
            "src/m.py",
            'HELP = (\n    "A rank on NFS outlives kill "\n    "-9 here."\n)\n',
            ['src/m.py: HELP = ( "A rank on NFS outlives kill " "-9 here." )'],
            id="kill-9-in-two-strings",
        ),
        pytest.param(
            "src/m.js",
            'const help = "A rank on NFS outlives signal " +\n  "9 here.";\n',
            ['src/m.js: const help = "A rank on NFS outlives signal " + "9 here.";'],
            id="signal-9-in-two-strings",
        ),
        pytest.param(
            "tools/m.sh",
            'echo "A rank on NFS outlives kill -s \\\nKILL here."\n',
            ['tools/m.sh: echo "A rank on NFS outlives kill -s \\ KILL here."'],
            id="kill-s-continued-line",
        ),
        pytest.param(
            DOC,
            "## Budget\n\n> A rank on NFS outlives kill\n> -9 here.\n",
            [f"{DOC}: > A rank on NFS outlives kill > -9 here."],
            id="kill-9-wraps-in-a-quote",
        ),
        pytest.param(
            "src/m.py",
            'X = ("A rank on a file "\n     "system outlives SIGKILL.")\n',
            ['src/m.py: X = ("A rank on a file " "system outlives SIGKILL.")'],
            id="cause-in-two-strings",
        ),
        pytest.param(
            "tools/m.c",
            "/* A rank on NFS outlives kill\n * -KILL here. */\n",
            ["tools/m.c: A rank on NFS outlives kill -KILL here."],
            id="kill-kill-wraps",
        ),
        pytest.param(
            "src/m.py",
            '"""A rank."""\n\n# A SIGKILLed rank on a\n# hung mount stays.\nX = 1\n',
            ["src/m.py: A SIGKILLed rank on a hung mount stays."],
            id="wrapped-comment",
        ),
        pytest.param(
            "src/m.py",
            'HELP = (\n    "A rank on NFS "\n    "outlives SIGKILL."\n)\n',
            ['src/m.py: HELP = ( "A rank on NFS " "outlives SIGKILL." )'],
            id="src-string",
        ),
        pytest.param(
            "tests/m.py",
            'def f():\n    """A rank on NFS\n    outlives SIGKILL."""\n\n'
            '    g("A rank on NFS outlives SIGKILL.")\n',
            [
                'tests/m.py: def f(): """A rank on NFS outlives SIGKILL."""',
                'tests/m.py: g("A rank on NFS outlives SIGKILL.")',
            ],
            id="test-strings",
        ),
        pytest.param(
            "tools/m.py",
            "# A rank.\nX = 1  # A rank on NFS\nY = 2  # outlives SIGKILL.\n",
            ["tools/m.py: X = 1 # A rank on NFS Y = 2 # outlives SIGKILL."],
            id="comment-after-code",
        ),
        pytest.param(
            "tools/m.py",
            "x = 1  # A rank on NFS\n# outlives SIGKILL.\n",
            ["tools/m.py: x = 1 # A rank on NFS outlives SIGKILL."],
            id="comment-after-code-wraps",
        ),
        pytest.param(
            "tools/m.sh",
            "# A rank on NFS\n# outlives SIGKILL.\n",
            ["tools/m.sh: A rank on NFS outlives SIGKILL."],
            id="shell-comment",
        ),
        pytest.param(
            "tools/m.sh",
            "x=1 # A rank on NFS\ny=2 # outlives SIGKILL.\n",
            ["tools/m.sh: x=1 # A rank on NFS y=2 # outlives SIGKILL."],
            id="shell-comment-after-code",
        ),
        pytest.param(
            "tests/support/fake/m",
            "#!/bin/sh\n# A rank on NFS outlives SIGKILL.\nexit 0\n",
            ["tests/support/fake/m: !/bin/sh A rank on NFS outlives SIGKILL."],
            id="script",
        ),
        pytest.param(
            "src/m.js",
            "// A rank on NFS outlives\n// SIGKILL.\nconst x = 1;\n",
            ["src/m.js: A rank on NFS outlives SIGKILL."],
            id="js-comment",
        ),
        pytest.param(
            "src/m.js",
            "/**\n * A rank on NFS\n * outlives SIGKILL.\n */\nconst x = 1;\n",
            ["src/m.js: A rank on NFS outlives SIGKILL."],
            id="js-block-comment",
        ),
        pytest.param(
            "src/m.js",
            "const x = 1; // A rank on NFS outlives SIGKILL.\n",
            ["src/m.js: const x = 1; // A rank on NFS outlives SIGKILL."],
            id="js-comment-after-code",
        ),
        pytest.param(
            "tools/m.c",
            "/* A rank on NFS outlives SIGKILL. */\nint x;\n",
            ["tools/m.c: A rank on NFS outlives SIGKILL."],
            id="c-comment",
        ),
        pytest.param(
            "src/m.fio",
            "; A rank on NFS outlives signal\n; 9.\n[global]\nsize=1M\n",
            ["src/m.fio: A rank on NFS outlives signal 9."],
            id="fio-job",
        ),
        pytest.param(
            "tests/golden/fio/m.fio",
            "; A rank on NFS outlives signal\n; 9.\n[global]\nsize=1M\n",
            ["tests/golden/fio/m.fio: A rank on NFS outlives signal 9."],
            id="golden-fio-job",
        ),
        pytest.param(
            "tests/agent_evals/qualify/m.yaml",
            "# A rank on NFS outlives SIGKILL.\nschema: prism.plan/v1\n",
            ["tests/agent_evals/qualify/m.yaml: A rank on NFS outlives SIGKILL."],
            id="plan",
        ),
        pytest.param(
            "tools/leak_patterns.txt",
            "# A rank on NFS outlives SIGKILL.\nhost[0-9]+\n",
            ["tools/leak_patterns.txt: A rank on NFS outlives SIGKILL."],
            id="leak-patterns",
        ),
        pytest.param(
            "tools/xcheck/README.md",
            "# Kit\n\nA rank on NFS outlives SIGKILL.\n",
            ["tools/xcheck/README.md: A rank on NFS outlives SIGKILL."],
            id="tool-readme",
        ),
        pytest.param(
            "tools/m.sh",
            "cat <<EOF\nDon't run it twice.\nEOF\n# A rank on NFS outlives SIGKILL.\n"
            "echo 'x'\n",
            ["tools/m.sh: EOF A rank on NFS outlives SIGKILL."],
            id="heredoc-apostrophe",
        ),
        pytest.param(
            "tools/m.sh",
            "cat <<EOF\nDon't run it twice.\nEOF\n"
            'wait "$pid"  # A rank on NFS outlives SIGKILL.\n'
            "echo 'x'\n",
            ['tools/m.sh: EOF wait "$pid" # A rank on NFS outlives SIGKILL.'],
            id="heredoc-apostrophe-comment-after-code",
        ),
        pytest.param(
            "tools/m.sh",
            "echo don\\'t\n# A rank on NFS outlives SIGKILL. It's fine # ok\n",
            ["tools/m.sh: echo don\\'t A rank on NFS outlives SIGKILL."],
            id="escaped-quote",
        ),
        pytest.param(
            "tools/m.sh",
            "x=$'a\\'b'\n# A rank on NFS outlives SIGKILL.\necho 'y'\n",
            ["tools/m.sh: x=$'a\\'b' A rank on NFS outlives SIGKILL."],
            id="ansi-c-quote",
        ),
        pytest.param(
            "tools/m.sh",
            "awk '\n# A rank on NFS outlives SIGKILL.\n{ print }\n' f\n",
            ["tools/m.sh: awk ' A rank on NFS outlives SIGKILL."],
            id="awk-program",
        ),
        pytest.param(
            "tests/m.js",
            "const r = /`/;\n// A rank on NFS outlives SIGKILL. The ` mark // here.\n",
            ["tests/m.js: const r = /`/; A rank on NFS outlives SIGKILL."],
            id="js-regex-backtick",
        ),
        pytest.param(
            "tests/m.js",
            "const r = /`/;\nf(); // A rank on NFS outlives SIGKILL.\nconst s = `x`;\n",
            ["tests/m.js: const r = /`/; f(); // A rank on NFS outlives SIGKILL."],
            id="js-regex-backtick-comment-after-code",
        ),
        pytest.param(
            "tests/m.js",
            "const r = /`/;\n/**\n * A rank on NFS outlives SIGKILL.\n */\n"
            "const s = `x`;\n",
            ["tests/m.js: const r = /`/; A rank on NFS outlives SIGKILL."],
            id="js-regex-backtick-block-comment",
        ),
        pytest.param(
            "tests/m.py",
            'X = "a \\\n(b"\n\n\ndef f() -> None:\n'
            '    """A rank on NFS outlives SIGKILL."""\n',
            ['tests/m.py: def f() -> None: """A rank on NFS outlives SIGKILL."""'],
            id="continued-string",
        ),
        pytest.param(
            "tools/m.py",
            "X = '''A rank on NFS outlives SIGKILL.\n",
            ["tools/m.py: X = '''A rank on NFS outlives SIGKILL."],
            id="unterminated-string",
        ),
    ],
)
def test_sigkill_causes_finds_a_planted_sentence(
    tmp_path: Path, path: str, text: str, found: list[str]
) -> None:
    """A planted sentence that names SIGKILL beside a word of `CAUSE` is found
    outside the owning section, wrapped or not, with the code of its paragraph
    before it, in each kind of file that `scanned_files` reads, also after a quote
    that no other quote closes, and is not found in that section, without such a
    word, or in the section of a released version."""
    page = tmp_path / path
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(text)
    top = path.split("/")[0] in CHECKED_DIRS
    paths = scanned_files(tmp_path) if top else [page]
    assert sigkill_causes(paths, tmp_path) == found


def test_true_time_bounds_name_the_proof() -> None:
    """Each sentence outside docs/timing-protocol.md that mentions the true wall,
    rate, or delay names that page, whose proof assumes that no clock gains or loses
    time during a phase."""
    proof = ROOT / "docs" / "timing-protocol.md"
    pattern = re.compile(r"^(?!.*timing-protocol\.md).*\btrue (?:wall|rate|delay)\b")
    assert hits(pattern, [p for p in [*DOC_SET, *SOURCES] if p != proof]) == []


FIELDS = frozenset(
    name
    for model in RunRecord.model_json_schema()["$defs"].values()
    for name in model.get("properties", {})
)
"""Every field name of a run record. A helper of `DELETED` that shares one, as
`witness` shares the field of a hazards block, counts only as a method of a
context, `ctx.witness` or `RunContext.witness`."""
SPAN = re.compile(r"`+([^`\n]+)`+")
RAISES = re.compile(r"\brais(?:e[sd]?|ing)\b(?:\s+\S+){0,2}?\s+`VerifyMismatch`")
"""A sentence that has something raise `VerifyMismatch`, with at most two words
between, as in "verify raises a `VerifyMismatch`"."""


def retired(paths: list[Path], root: Path) -> list[str]:
    """Return `<path>:<line>: <name>` for each code span of `paths` that names a
    helper of `DELETED`, and `<path>:<line>: raises VerifyMismatch` for each match
    of `RAISES`, in the order they appear. Each paragraph is read as one line, so
    a name, a span, or a sentence that a line wrap splits still counts, and
    `<line>` is the line where the match starts."""
    names = {
        name: re.compile(
            rf"\b(?:ctx|RunContext)\.\s*{name}\b" if name in FIELDS else rf"\b{name}\b"
        )
        for name in sorted(DELETED)
    }
    found = []
    for path in paths:
        text = path.read_text()
        # One space per lone newline keeps every offset, so a match's line is the
        # count of newlines before it.
        flat = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        where = path.relative_to(root)
        marks = [
            (span.start(), name)
            for span in SPAN.finditer(flat)
            for name, pattern in names.items()
            if pattern.search(span.group(1))
        ]
        marks += [(m.start(), "raises VerifyMismatch") for m in RAISES.finditer(flat)]
        for at, name in sorted(marks):
            line = text.count("\n", 0, at) + 1
            found.append(f"{where}:{line}: {name}")
    return found


@pytest.mark.parametrize(
    ("text", "found"),
    [
        pytest.param(
            "Verify ends with `coord.witness_violation`, then `end_verify`\n"
            "and `judge_tally`.\n\nA scenario raises\n`VerifyMismatch` on wrong data.\n",
            [
                "page.md:1: witness_violation",
                "page.md:1: end_verify",
                "page.md:2: judge_tally",
                "page.md:4: raises VerifyMismatch",
            ],
            id="names-and-a-wrapped-raise",
        ),
        pytest.param(
            "Keep each mismatch with `ctx.\nwitness` and pick the error\nwith "
            "`errors.strongest`.\n",
            ["page.md:1: witness", "page.md:3: strongest"],
            id="wrapped-span",
        ),
        pytest.param(
            "Verify raises a\n`VerifyMismatch` for each file.\n",
            ["page.md:1: raises VerifyMismatch"],
            id="a-word-between",
        ),
        pytest.param(
            "Each `hazards` block names a `witness`, as\n"
            "`phases[].hazards.append.witness`.\n",
            [],
            id="the-witness-field",
        ),
        pytest.param(
            "A scenario raises no error for a finding, and the boundary counts each\n"
            "`VerifyMismatch` that a benchmark module builds or raises.\n",
            [],
            id="no-raise-of-it",
        ),
    ],
)
def test_retired_finds_a_helper_across_a_line_wrap(
    tmp_path: Path, text: str, found: list[str]
) -> None:
    """`retired` finds a helper of `DELETED` named in code and a sentence that has
    something raise `VerifyMismatch`, also where a line wrap splits the span or
    the sentence, and finds neither the `witness` field nor a sentence where
    `VerifyMismatch` is no object of a raise."""
    page = tmp_path / "page.md"
    page.write_text(text)
    assert retired([page], tmp_path) == found


def test_no_doc_teaches_a_retired_verdict_helper() -> None:
    """`tools/scenario_boundary.py` counts each helper of `DELETED` against a
    benchmark module, so no public doc but CHANGELOG.md names one in code, and
    none says that a scenario raises `VerifyMismatch`, since a check records wrong
    data and `verdict.outcome` decides what it does to the run (`retired`)."""
    docs = [p for p in DOC_SET if p.name != "CHANGELOG.md"]
    assert retired(docs, ROOT) == []


LAUNCH_AND_FOLLOW = (
    "`prism launch`",
    "`prism remote follow`",
    "passes each rank's stdout through unchanged",
    "#follow)",
)
SIGNAL_EXCLUSION = "unless a signal stops it or its stdout is closed"
LAUNCH_FOLLOW_AND_SIGNAL = (*LAUNCH_AND_FOLLOW, SIGNAL_EXCLUSION)
# Each line that states the one-JSON-document contract, and what it must name.
JSON_CONTRACT = {
    ".agents/skills/prism-qualify/SKILL.md": (
        "every command but `prism launch`",
        "passes each rank's stdout through unchanged",
    ),
    "AGENTS.md": LAUNCH_FOLLOW_AND_SIGNAL,
    "docs/compatibility.md": LAUNCH_FOLLOW_AND_SIGNAL,
    "docs/quickstart.md": LAUNCH_FOLLOW_AND_SIGNAL,
    "docs/remote.md": (
        "Each `prism remote` command",
        "`remote follow`",
        "#follow)",
        SIGNAL_EXCLUSION,
    ),
}
MANY = r"(?:every command|[Ee]ach command|a command other than|[Ee]ach `prism remote` command)"
STATES_CONTRACT = re.compile(rf"one JSON document.*{MANY}|{MANY}.*one JSON document")


def test_json_contract_names_each_exception() -> None:
    """Every Markdown line that states the `--json` contract for many commands is
    a row of `JSON_CONTRACT`, and names the exceptions that row asks for."""
    lines = {
        str(p.relative_to(ROOT)): line
        for p in DOC_SET
        for line in p.read_text().splitlines()
        if STATES_CONTRACT.search(line)
    }
    assert sorted(lines) == sorted(JSON_CONTRACT)
    missing = {
        path: [want for want in JSON_CONTRACT[path] if want not in line]
        for path, line in lines.items()
    }
    assert missing == {path: [] for path in JSON_CONTRACT}


FOLLOW_END = re.compile(
    r"`stop` event, the report document, or (?:an|the) error document"
)


def test_follow_json_contract_names_signal_and_closed_stdout_exceptions() -> None:
    counts: dict[str, int] = {}
    missing = []
    for p in DOC_SET:
        path = str(p.relative_to(ROOT))
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if not FOLLOW_END.search(line):
                continue
            counts[path] = counts.get(path, 0) + 1
            if any(
                FOLLOW_END.search(sentence) and SIGNAL_EXCLUSION not in sentence
                for sentence in SENTENCE.split(line)
            ):
                missing.append(f"{path}:{n}")
    assert counts == {"AGENTS.md": 1, "docs/remote.md": 2}
    assert missing == []


JSON_STDOUT_CLAIMS = (
    (
        "AGENTS.md",
        (
            "With `--json`, a command other than `prism launch` and `prism remote follow` "
            f"prints exactly one JSON document on stdout, even on an error, {SIGNAL_EXCLUSION}."
        ),
    ),
    *(
        (
            file,
            (
                "With `--json`, every command but `prism launch` and `prism remote follow` "
                f"prints one JSON document on stdout, errors included, {SIGNAL_EXCLUSION}."
            ),
        )
        for file in ("docs/compatibility.md", "docs/quickstart.md")
    ),
)
FAILED_RECORD_CLAIMS = (
    (
        "docs/terms.md",
        (
            "After the ranks agree on a failure, rank 0 tries to write a record with "
            "`status` `failed` or `skipped`, as [Error model](design.md#error-model) describes."
        ),
    ),
    (
        "docs/terms.md",
        (
            "A job that runs twice, such as on a retry, can write two records "
            "with one `job_id` and two `run_id`s."
        ),
    ),
    (
        "docs/design.md",
        (
            "Rank 0 then tries to write a record whose `status` is `skipped` for an exit 3 "
            "kind and `failed` for any other kind."
        ),
    ),
    (
        "AGENTS.md",
        (
            "If rank 0 writes the record, its `error` holds `kind`, `message`, the failed "
            "`rank`, and `capability`."
        ),
    ),
)
FAILED_JSON = (
    (
        "AGENTS.md",
        (
            "With `--json`, a failed `prism run` after its ranks share a run id prints "
            "its record instead, or the unsaved record if rank 0 could not write it."
        ),
    ),
    (
        "docs/design.md",
        (
            "With `--json`, rank 0 prints the record, whose `status` and `error` hold "
            "the outcome, or the unsaved record if the write failed."
        ),
    ),
)
FAILED_TEXT = (
    "Without `--json`, rank 0 prints the record's path only when it wrote the record.",
    "It then prints one row per completed phase even if the write failed.",
)
OUTPUT_PAGES = ("AGENTS.md", "docs/design.md")
OLD_RECORD_CLAIMS = (
    (
        "Once the ranks share a run id, rank 0 writes the record even when the job fails, "
        "with `status` `failed` or `skipped`."
    ),
    "A failure keeps the record once the ranks share a run id.",
    "A failed `prism run` after its ranks share a run id prints its record instead",
    (
        "rank 0 prints the record, as JSON with `--json`, whose `status` and `error` "
        "hold the outcome."
    ),
    (
        "Rank 0 then writes a record whose `status` is `skipped` for an exit 3 kind "
        "and `failed` for any other kind,"
    ),
    "At the end of every run `Comm.finish` carries",
    "writes the record again, and answers each rank with the record's error",
    (
        "A job that runs twice, such as on a retry, writes two records "
        "with one `job_id` and two `run_id`s."
    ),
    (
        "and rank 0 writes a record whose `error` holds `kind`, `message`, the failed "
        "`rank`, and `capability`"
    ),
    (
        "`run_job` runs one job on every rank under the timing protocol of "
        "docs/timing-protocol.md and writes its record, failed or not,"
    ),
    (
        "On SIGTERM a rank stops as [What a stopped run leaves](#what-a-stopped-run-leaves) "
        "says and exits 143 without a record."
    ),
)


def test_no_unconditional_record_claims() -> None:
    texts = {str(path.relative_to(ROOT)): path.read_text() for path in DOC_SET}
    texts["src/prism_bench/runner.py"] = runner.__doc__ or ""
    found: list[str] = []
    for path, source in texts.items():
        prose = " ".join(source.split())
        found.extend(
            f"{path}: {claim}" for claim in OLD_RECORD_CLAIMS if claim in prose
        )
    assert found == []


def missing_claims(*claims: tuple[str, str]) -> list[tuple[str, str]]:
    return [
        (file, claim)
        for file, claim in claims
        if claim not in (ROOT / file).read_text()
    ]


def test_remote_probe_sigint_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    access = shlex.quote(str(tmp_path / "missing-access"))
    args = ["remote", "probe", "--exec", access, "--json"]
    assert cli.main(args) == 3
    assert json.loads(capsys.readouterr().out)["error"]["kind"] == "missing_dependency"

    original = run_step

    def interrupt(*args: Any, **kwargs: Any) -> StepResult:
        signal.raise_signal(signal.SIGINT)
        return original(*args, **kwargs)

    monkeypatch.setattr(facts, "run_step", interrupt)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        code = cli.main(args)
    finally:
        signal.signal(signal.SIGINT, previous)
    printed = capsys.readouterr()
    assert (code, printed.out, printed.err.splitlines()[-1]) == (
        130,
        "",
        "prism: interrupted",
    )
    stdout_cell = (
        "| Exactly one JSON document: the command's document, or the error document. "
        "A command that a signal stops prints no JSON document. |"
    )
    assert missing_claims(("docs/remote.md", stdout_cell)) == []


def sleep_cli(tmp_path: Path, out: Path, as_json: bool) -> list[str]:
    """Make the target and return the arguments."""
    target = tmp_path / "t"
    target.mkdir()
    return [
        "run",
        "selftest.sleep",
        "--target",
        str(target),
        "--out",
        str(out),
        "--set",
        "ops=2",
        "--set",
        "sleep_ns=1000",
        *(["--json"] if as_json else []),
    ]


@pytest.mark.parametrize(
    ("method", "saved"),
    [
        pytest.param("run_phase", [], id="mid-phase"),
        pytest.param("teardown", [("ok", "pending", False)], id="teardown"),
    ],
)
def test_sigterm_record_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    method: str,
    saved: list[tuple[str, str, bool]],
) -> None:
    original = getattr(SleepScenario, method)

    def stop(*args: Any) -> None:
        original(*args)
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(SleepScenario, method, stop)
    out = tmp_path / "out"
    args = sleep_cli(tmp_path, out, as_json=True)
    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        code = cli.main(args)
    finally:
        signal.signal(signal.SIGTERM, previous)
    printed = capsys.readouterr()
    assert (code, printed.out, printed.err.splitlines()[-1]) == (
        143,
        "",
        "prism: terminated",
    )
    records = [json.loads(p.read_text()) for p in out.glob("*.json")]
    assert [
        (r["status"], r["teardown"], r["findings_complete"]) for r in records
    ] == saved
    missing = missing_claims(
        *JSON_STDOUT_CLAIMS,
        ("AGENTS.md", "A `prism run` that a signal stops prints no JSON document."),
        (
            "docs/design.md",
            'A run that SIGTERM stops prints no JSON document, as the "Four exits have no kind" paragraph below says.',
        ),
        (
            "docs/terms.md",
            "A signal can stop the run before rank 0 writes a record, as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) describes.",
        ),
        (
            "docs/design.md",
            (
                "Once the ranks share a run id, rank 0 writes the record even when the run fails, "
                "unless a signal stops rank 0 before it writes one, "
                "as [What a stopped run leaves](launch-your-own.md#what-a-stopped-run-leaves) says, or the write fails."
            ),
        ),
        (
            "docs/design.md",
            (
                "At the end of the run, on every path but SIGTERM and an exception the runner does not catch, "
                "`Comm.finish` carries each other rank's stage times and the findings it holds to rank 0,"
            ),
        ),
        (
            "docs/launch-your-own.md",
            "On SIGTERM a rank stops as [What a stopped run leaves](#what-a-stopped-run-leaves) says and exits 143.",
        ),
        (
            "docs/launch-your-own.md",
            "The rank writes no record, so only a record written before teardown remains.",
        ),
    )
    assert missing == []


@pytest.mark.parametrize("as_json", [True, False], ids=["json", "text"])
def test_unwritable_record_contract(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], as_json: bool
) -> None:
    file = tmp_path / "afile"
    file.write_text("x")
    out = file / "records"
    assert cli.main(sleep_cli(tmp_path, out, as_json)) == 4
    printed = capsys.readouterr()
    assert list(out.glob("*.json")) == []
    assert printed.err.splitlines()[-1].startswith(
        "prism: error: cannot write the record to"
    )
    if as_json:
        record = json.loads(printed.out)
        assert (record["status"], record["error"]["kind"]) == ("failed", "io_error")
        output_claims: tuple[tuple[str, str], ...] = FAILED_JSON
    else:
        [row] = printed.out.splitlines()
        assert row.startswith("sleep  2 ops")
        output_claims = tuple(
            (page, claim) for page in OUTPUT_PAGES for claim in FAILED_TEXT
        )
    missing = missing_claims(
        *FAILED_RECORD_CLAIMS,
        (
            "docs/design.md",
            (
                "If all record writes fail in an otherwise passing run, `prism run` "
                "exits 4 with kind `io_error` and leaves no record file."
            ),
        ),
        (
            "docs/design.md",
            "rank 0 decides the run again, tries to write the record again,",
        ),
        *output_claims,
        *(JSON_STDOUT_CLAIMS if as_json else ()),
    )
    assert missing == []


@pytest.mark.parametrize(
    ("as_json", "code", "status"),
    [
        pytest.param(True, 0, "ok", id="healthy-json"),
        pytest.param(False, 0, "ok", id="healthy-text"),
        pytest.param(True, 4, "failed", id="failed-json"),
        pytest.param(False, 4, "failed", id="failed-text"),
    ],
)
def test_saved_record_contract(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    as_json: bool,
    code: int,
    status: str,
) -> None:
    out = tmp_path / "out"
    args = sleep_cli(tmp_path, out, as_json)
    if status == "failed":
        args.extend(("--set", "fail_rank=0"))
    assert cli.main(args) == code
    printed = capsys.readouterr()
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (record["status"], record["teardown"]) == (status, "done")
    if as_json:
        assert json.loads(printed.out) == record
    elif status == "ok":
        printed_path, row = printed.out.splitlines()
        assert printed_path == str(path)
        assert row.startswith("sleep  2 ops")
    else:
        assert printed.out.splitlines() == [str(path)]
    if status == "failed":
        assert record["error"]["kind"] == "scenario_error"
        assert (
            printed.err.splitlines()[-1]
            == "prism: error: selftest.sleep fails as fail_rank asks"
        )
        output_claims = (
            FAILED_JSON
            if as_json
            else tuple((page, FAILED_TEXT[0]) for page in OUTPUT_PAGES)
        )
        claims = (*FAILED_RECORD_CLAIMS, *output_claims)
    else:
        assert record["error"] is None
        claims = (
            (
                "AGENTS.md",
                "On success, rank 0 prints the saved record with `--json` or its path and one row per phase without `--json`.",
            ),
        )
    assert missing_claims(*claims, *(JSON_STDOUT_CLAIMS if as_json else ())) == []


def test_launch_help_names_the_pass_through(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        cli.main(["launch", "-h"])
    help_text = " ".join(capsys.readouterr().out.split())
    assert (
        "--json print a launcher error as JSON; each rank's stdout passes through "
        "unchanged, so COMMAND needs its own --json to print JSON"
    ) in help_text


# It starts two rank processes, so it runs in the integration step.
@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "parse", "want"),
    [
        pytest.param(
            "echo rank $PRISM_RANK says hi",
            str,
            ["rank 0 says hi", "rank 1 says hi"],
            id="text",
        ),
        pytest.param(
            'echo "{\\"rank\\": $PRISM_RANK}"',
            json.loads,
            [{"rank": 0}, {"rank": 1}],
            id="one-document-per-rank",
        ),
    ],
)
def test_launch_passes_rank_stdout_through(
    script: str,
    parse: Callable[[str], Any],
    want: list[Any],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """With `--json`, `prism launch` prints no document of its own on success, and
    stdout holds what the two ranks printed, in either order."""
    assert cli.main(["launch", "--ranks", "2", "--json", "--", "sh", "-c", script]) == 0
    out = capfd.readouterr().out.splitlines()
    assert sorted((parse(line) for line in out), key=str) == want


def busy(records: list[RunRecord]) -> list[RunRecord]:
    return [r.model_copy(update={"client_idle": False}) for r in records]


@needs_node
@pytest.mark.parametrize(
    ("make", "search", "tables"),
    [
        # The note column and the busy client caveat make the widest lead table.
        # The poll time ladder and the cumulative chart add their Numbers tables.
        pytest.param(
            lambda root: polled(root, busy(polled_board()), 0),
            "?view=bench&b=swarm.board",
            ["nums", "checks", "nums", "nums", "nums"],
            id="board-dossier",
        ),
        pytest.param(
            lambda root: report(root, a=metadata(1), b=metadata(2)),
            "?view=bench&b=metadata.create",
            [
                "nums",
                "nums",
                "nums",
                "nums",
                "nums",
                "nums",
                "nums",
                "nums",
                "nums",
                "nums",
            ],
            id="metadata-dossier",
        ),
        pytest.param(
            lambda root: report(root, a=controls(1), b=controls(2)),
            "?view=bench&b=selftest.sleep",
            ["nums controls", "nums", "nums"],
            id="controls-dossier",
        ),
        pytest.param(
            lambda root: report(root, a=metadata(1), b=metadata(2)),
            "?view=board",
            ["nums"],
            id="board-tiles",
        ),
    ],
)
def test_every_table_scrolls_inside_its_column(
    make: Callable[[Path], Path], search: str, tables: list[str], tmp_path: Path
) -> None:
    """A grid column is as wide as its track, so a table of unwrapped cells can be
    wider than it. Each table sits in a `scroll` box, which scrolls it sideways,
    and never draws over the next column, such as the side panel's chips."""
    page = (make(tmp_path) / "explorer" / "graphs.html").read_text()
    assert ".scroll{overflow-x:auto}" in page
    boxed: list[str] = []
    loose: list[str] = []

    def visit(node: dict[str, Any], scrolls: bool) -> None:
        if node["tag"] == "table":
            (boxed if scrolls else loose).append(node["attrs"].get("class", ""))
        inside = scrolls or node["attrs"].get("class") == "scroll"
        for kid in node["children"]:
            if "tag" in kid:
                visit(kid, inside)

    visit(dom(page, "families", search), False)
    assert (boxed, loose) == (tables, [])
