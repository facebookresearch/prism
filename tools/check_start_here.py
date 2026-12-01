# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Check docs/start-here.md: run its console blocks in order from a fresh clone in a
temp dir, compare the output the page shows with the output the commands print, and
parse its cluster commands with the CLI parser.

Usage: `python tools/check_start_here.py [--repo PATH]`. It exits 1 on a failed
command, a mismatched output, or a cluster command the CLI does not parse.
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from prism_bench.cli import build_parser
from prism_bench.errors import UsageError

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "start-here.md"
CLONE_URL = "https://github.com/facebookresearch/prism"
# The page's working directory for the local part. The check moves it to a temp dir.
START = "/tmp/prism-start"
FENCE = re.compile(r"^```(\S*)(?: (\S+))?$")
MARK = "@@start-here@@"
HEXNUM = re.compile(r"[0-9a-f]*[0-9][0-9a-f]*")
# The time and hex of a run id (`new_run_id` in prism_bench/record.py), as one
# token, since its 8 hex digits can all be letters, such as `bcaaebab`, where
# HEXNUM needs a decimal digit.
RUN_ID = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}")
# `op_rate` in prism_bench/units.py prints `99.5` below 100 and `12,237`
# from 100.
GROUPED = re.compile(r"N(?:[.,]N)+")
DURATION = re.compile(r"N (?:ns|us|µs|ms|s)\b")
# The units that `bps` in prism_bench/dashboard/common.py switches among.
RATE = re.compile(r"N [kMGT]?B/s\b")
# What a loaded host can add to a line the page shows: the caveats that make an
# answer's point hollow (`HOLLOW_CAVEATS` in prism_bench/summary.py),
# and the reasons `repeat_value` in prism_bench/plan/evaluate.py gives a side of
# the side-by-side table for the same causes.
_HOLLOW = "(?:busy client|degraded timing|work exhausted)"
_REJECTED = "(?:client not idle|degraded timing|work exhausted)"
HOLLOW = rf", hollow: {_HOLLOW}(?:, {_HOLLOW})*"
_SIDE = rf"\S+: {_REJECTED}(?:, {_REJECTED})*"
REASONS = rf"{_SIDE}(?:; {_SIDE})*"
# A hollow point's answer line has no latency clause (`_latency_clause` in
# prism_bench/dashboard/run_page.py), matched here after `normalize`.
LATENCY = re.compile(r", [^,]* (?:pN|max) N T against pN N T \(Nx\)(?: at .*)?$")
UNDER_REPEATS = re.compile(r", hollow: under N repeats$")


@dataclass
class Command:
    """One `$ ` line of a console block and the output lines the page shows for it."""

    line: int
    text: str
    shown: list[str] = field(default_factory=list)


@dataclass
class Page:
    """The page in document order: shell commands and file writes in `script`, the
    console commands to compare, and the `prism` lines of other blocks to parse."""

    script: list[str]
    commands: list[Command]
    parse_only: list[tuple[int, str]]


def read_page(text: str) -> Page:
    """Return the `Page` of Markdown `text`. A `console` block runs each `$ ` line,
    and the lines up to the next `$ ` line are its shown output. A block whose info
    string has a second word, such as ```` ```yaml plan.yaml ````, writes its body to
    that path. Every other block only has its lines that start with `prism ` parsed."""
    page = Page([], [], [])
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        start = FENCE.match(lines[i])
        i += 1
        if start is None:
            continue
        body_at = i
        while lines[i] != "```":
            i += 1
        body = lines[body_at:i]
        i += 1
        lang, path = start.groups()
        if path is not None:
            heredoc = [f"cat > {shlex.quote(path)} <<'{MARK}'", *body, MARK]
            page.script.append("\n".join(heredoc))
        elif lang == "console":
            for n, line in enumerate(body, body_at + 1):
                if line.startswith("$ "):
                    page.commands.append(Command(n, line[2:]))
                    page.script.append(_step(line[2:]))
                else:
                    page.commands[-1].shown.append(line)
        else:
            page.parse_only += [
                (n, line)
                for n, line in enumerate(body, body_at + 1)
                if line.startswith("prism ")
            ]
    return page


def _step(command: str) -> str:
    """Return the script lines that run `command` with stderr to the log, print the
    marker with the exit code, and end the script when the code is not 0."""
    return (
        f'{{ {command}\n}} 2>>"$CHECK_ERR"; rc=$?\n'
        f'echo "{MARK} $rc"; [ "$rc" -eq 0 ] || exit "$rc"'
    )


def normalize(line: str) -> str:
    """Return `line` with each number or hex id as `N`, each duration unit as `T`,
    each `bps` rate unit, such as `MB/s`, as `R`, and runs of spaces as one, so two
    runs of one command print the same text. A number with digit groups or decimals,
    such as `1,204,551` or `1.11`, is one `N`, and so is the time and hex of a run
    id, such as `20261101T002852Z-556f1ea9`."""
    numbers = GROUPED.sub("N", HEXNUM.sub("N", RUN_ID.sub("N", line)))
    return " ".join(RATE.sub("N R", DURATION.sub("N T", numbers)).split())


def matches(shown: list[str], actual: list[str]) -> bool:
    """Whether `actual` lines are the `shown` lines after `normalize`, where a shown
    line `...` stands for any lines, and a shown line that ends in ` ...` matches a
    line that starts with the text before it. Trailing blank lines do not count.

    A loaded host can degrade a run's timing, so a shown line also matches the
    line with the timing qualifiers PRISM adds then: an answer line that ends in
    `, hollow: <caveats>` instead of its latency clause, and a reasons cell, the
    last, of `<run>: <reasons>` where the page shows `-`. Only the load-dependent
    caveats and reasons count, such as `degraded timing`."""
    pattern = ""
    for line in _trim(shown):
        if line == "...":
            pattern += r"(?:[^\n]*\n)*?"
        elif line.endswith(" ..."):
            pattern += re.escape(normalize(line[:-4])) + r"[^\n]*\n"
        else:
            pattern += _loaded(normalize(line)) + r"\n"
    text = "".join(normalize(line) + "\n" for line in _trim(actual))
    return re.fullmatch(pattern, text) is not None


def _loaded(line: str) -> str:
    """Return the pattern of the normalized shown `line` or the same line with the
    timing qualifiers of a loaded host, as `matches` describes."""
    # The load caveats replace `under 3 repeats` (`_latency_clause` in run_page.py).
    solid = UNDER_REPEATS.sub("", LATENCY.sub("", line))
    forms = [re.escape(line), re.escape(solid) + HOLLOW]
    if line.endswith(" -"):
        forms.append(re.escape(line[:-1]) + REASONS)
    return f"(?:{'|'.join(forms)})"


def _trim(lines: list[str]) -> list[str]:
    end = len(lines)
    while end and not lines[end - 1].strip():
        end -= 1
    return lines[:end]


def parses(line: str) -> bool:
    """Whether the CLI parser accepts the `prism` command `line`."""
    try:
        build_parser().parse_args(shlex.split(line)[1:])
    except UsageError:
        return False
    return True


def run(page: Page, workdir: Path) -> tuple[list[str], float]:
    """Run the script of `page` in `workdir` under bash, with stdin empty and
    without the caller's `VIRTUAL_ENV`, `PYTHONPATH`, `PYTHONHOME`, and `PRISM_*`
    variables, so the clone's venv imports the clone's code, and return the
    failures and the seconds it took. The script also runs without the caller's
    `GIT_*` variables, so a `GIT_DIR`, `GIT_WORK_TREE`, or `GIT_INDEX_FILE` that
    the caller exports never points git at the caller's repository. It runs with
    no global or system git config, so the caller's git settings do not change the
    clone."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")
        and not k.startswith(("PRISM_", "GIT_"))
    }
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["CHECK_ERR"] = str(workdir / "stderr.log")
    # Keeps the check's local queue apart from the user's own campaigns.
    env["PRISM_LOCAL_SPOOL"] = str(workdir / "spool")
    began = time.monotonic()
    proc = subprocess.run(
        ["bash", "-c", "\n".join(page.script)],
        cwd=workdir,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    seconds = time.monotonic() - began
    results: list[tuple[int, list[str]]] = []
    out: list[str] = []
    for line in proc.stdout.splitlines():
        if line.startswith(f"{MARK} "):
            results.append((int(line.split()[1]), out))
            out = []
        else:
            out.append(line)
    failures = []
    if len(results) < len(page.commands) and all(c == 0 for c, _ in results):
        cmd = page.commands[len(results)]
        failures.append(f"line {cmd.line}: the script ended in: {cmd.text}")
    for cmd, (code, lines) in zip(page.commands, results):
        if code != 0:
            log = (workdir / "stderr.log").read_text().splitlines()[-15:]
            failures.append(
                f"line {cmd.line}: exit {code}: {cmd.text}\n" + "\n".join(log)
            )
        elif cmd.shown and not matches(cmd.shown, lines):
            failures.append(
                f"line {cmd.line}: output differs: {cmd.text}\n--- shown\n"
                + "\n".join(cmd.shown)
                + "\n--- printed\n"
                + "\n".join(lines)
            )
    return failures, seconds


def main() -> int:
    """Check the page, print each failure and then a summary line, and return 1 on
    any failure, else 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", default=str(ROOT), help="the repository to clone (default: this one)"
    )
    args = parser.parse_args()
    workdir = Path(tempfile.mkdtemp(prefix="start-here-"))
    # The clone keeps the directory name `prism` that the URL gives it.
    text = PAGE.read_text().replace(CLONE_URL, f"{shlex.quote(args.repo)} prism")
    page = read_page(text.replace(START, str(workdir / "start")))
    failures = [
        f"line {n}: the CLI does not parse: {line}"
        for n, line in page.parse_only
        if not parses(line)
    ]
    try:
        ran, seconds = run(page, workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    failures += ran
    for failure in failures:
        print(failure)
    compared = sum(1 for c in page.commands if c.shown)
    print(
        f"start-here: {len(page.commands)} commands, {compared} outputs compared, "
        f"{len(page.parse_only)} cluster commands parsed, {len(failures)} failures, "
        f"{seconds:.1f} s"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
