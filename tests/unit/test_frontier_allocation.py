# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A capacity frontier claims one CPU allocation across every counted repeat of
every level it spans, for the whole of each repeat's steady phase, so `prism
report` states one only where that is proved: CPU policy readings that pass
every check and whose collector states that no limit changed since before the
phase. Readings agree only at the instants they were taken, so a known
allocation, equal endpoint readings, or a rank that read every limit prove
nothing alone. A detected change or an unproved allocation stops the frontier
and keeps the measured levels, and every view states the same judgment."""

import hashlib
import json
import os
import re
import struct
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from support.explorer_runs import built_runs
from support.fakes import SharedClock
from support.policy import proved, site, stable_readings
from support.records import T0, make_phase, make_record
from test_agent import PARAMS
from test_cpu_policy import (
    ABSENT,
    HIDDEN,
    HINT,
    INODE,
    LAYOUT_HINT,
    MOVED_HINT,
    WATCH_HINT,
    WRITTEN_HINT,
    Side,
    collect,
    collector_site,
    cpu_max,
    edit,
    write_side,
)
from test_host_allocation import HOSTS, fake_host, kernel_lists
from test_judgment_evidence import evidence, graphs, report, table

from prism_bench.dashboard.compare_page import compare_view
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.run_page import run_view
from prism_bench.plan import JobSpec
from prism_bench.record import RunRecord, SideFile
from prism_bench.runner import run_job
from prism_bench.scenarios import cpu
from prism_bench.scenarios.agent import AgentSession
from prism_bench.summary import (
    ScalingRepeat,
    Summary,
    build_summary,
    scaling_confounds,
)

QUOTA_1 = "100000 100000"
QUOTA_2 = "200000 100000"
KEPT = "at least 2 agents/node (highest level tested; 4 not run) at 1 CPUs per rank"
CHANGED = "allocation unproved: cpu_policy quota changed"
BETWEEN_GAP = "cpu_policy policy changed between readings"
BETWEEN = f"allocation unproved: {BETWEEN_GAP}"
STABILITY = "allocation stability unproved"
CHAIN = "allocation unproved: cpu_policy chain mismatch"
UNBOUND = "allocation unproved: cpu_policy cgroup not bound"
UNBRACKETED = "allocation unproved: cpu_policy not bracketed"
MISMATCH = "allocation unproved: cpu_policy namespace root mismatch"
UNPROVED = f"allocation unproved: {HIDDEN}"
V1 = "allocation unproved: cgroup v1"
WRITTEN = "allocation unproved: cgroup limit written during the run"
UNRECORDED = "allocation unproved: cgroup limit writes not recorded"
MOVES_UNRECORDED = "allocation unproved: cgroup moves not recorded"
MOVED = "allocation unproved: rank moved between cgroups during the run"
SHARES = "cpu.weight or cpu.idle written during the run"
LIMITS_CHANGED = "allocation unproved: cgroup limits changed"
NO_CGROUP = "allocation unproved: no cgroup"
PARENT_INODE = 4026532400
"""The inode number of the cgroup above a namespace root."""
VISIBLE = (cpu_max(QUOTA_1),)
"""The `cpu_max_ancestors` of a rank that read every ancestor, one with a 1-CPU
quota."""
VIEWS = ("text", "json", "csv", "run", "evidence", "dossier")


def _stated(line: str) -> tuple[str, str, str, str]:
    """The sweep text, level 2's verdict, its confound, and its busy clients, as
    one answer line states them."""
    found = re.search(r"agents per node on \S+: (.*?); levels (.*)", line)
    assert found
    level = next(x for x in found.group(2).split("; ") if x.startswith("2 "))
    verdict, _, parts = level.partition(" (")
    confound = re.search(r"confounded: (.*)\)$", parts)
    busy = re.search(r"\d+ busy client", parts)
    return (
        found.group(1),
        verdict,
        "" if confound is None else confound.group(1),
        "" if busy is None else busy.group(0),
    )


def _level(text: str, level: dict[str, Any]) -> tuple[str, str, str, str]:
    busy = f"{level['busy']} busy client" if level["busy"] else ""
    return text, f"2 {level['verdict']}", level["confound"] or "", busy


def _views(
    tmp_path: Path, side: Side, busy: bool, site: bool = True, wait: int | None = None
) -> dict[str, Any]:
    """Run `prism report --out` over a 1 and 2 agent sweep, 3 repeats a level,
    of one rank in a cgroup namespace under `side`, with the readings of its
    collector and, when `site`, `--site` naming a site profile that configures
    it, every level 2 record on a busy client when `busy`, and each raw doc
    given a `run_delay_ns` of `wait` per agent by `_with_wait`. Return what
    each view states of the sweep, level 2's marks, the levels' verdicts and
    efficiencies, the graphs page's rates, the phases' caveats that name the
    collector, and whether each `confounded sweep` finding ends with the
    hint."""
    jobs = write_side(tmp_path, "half", side, 0)
    collect(tmp_path, "half", side, jobs, 0)
    if wait is not None:
        _with_wait(tmp_path / "half", wait)
    for path in sorted((tmp_path / "half").glob("*.json")):
        doc = json.loads(path.read_text())
        if busy and doc["params"]["agents_per_rank"] == 2:
            path.write_text(json.dumps(doc | {"client_idle": False}))
    out = tmp_path / "out"
    argv = ["report", str(tmp_path / "half")]
    if (tmp_path / "policy").exists():
        argv += ["--policy", str(tmp_path / "policy")]
    if site:
        argv += collector_site(tmp_path)
    with built_runs() as runs:
        text = report(argv, out)
    (line,) = [x for x in text.splitlines() if "agents per node on" in x]
    s = json.loads((out / "summary.json").read_text())
    (row,) = s["agent_scaling"]
    (exported,) = table(out, "agent_scaling")
    levels = [json.loads(x) for x in exported["levels"].split(";")]
    (run,) = [run_view(r) for r in runs]
    (answer,) = [a for b in run.benchmarks for a in b.answers if "agents per" in a]
    stated = re.search(r"agents per node on .*?\)(?= Evidence ledger)", evidence(out))
    assert stated
    (part,) = [
        p
        for b in graphs(out)["benchmarks"]
        if b["name"] == "agent.session"
        for p in b["parts"]
        if p["id"] == "steady"
    ]
    (caption,) = [c for c in part["captions"] if "agents per node on" in c]
    compared = compare_view(
        runs, Summary.model_validate_json((out / "summary.json").read_text())
    )
    rates = [
        (r["held"]["agents_per_rank"], m["value"], m["hollow"])
        for d in [part["lead"], *part["support"]]
        if d["spec"]["id"].endswith(":ops_per_s:none")
        for r in d["spec"]["rows"]
        for m in r["marks"]
    ]
    return {
        "views": {
            "text": _stated(line),
            "json": _level(row["text"], row["levels"][1]),
            "csv": _level(exported["text"], levels[1]),
            "run": _stated(answer),
            "evidence": _stated(stated.group(0)),
            "dossier": _stated(caption),
        },
        "solid": {
            "run": [
                p.solid
                for b in run.benchmarks
                for q in b.parts
                if q.id == "steady"
                for p in q.points
                if p.at["agents_per_rank"] == "2"
            ],
            "compare": [
                p.solid
                for b in compared.benchmarks
                for q in b.parts
                if q.id == "steady"
                for p in q.points
                if p.at["agents_per_rank"] == "2"
            ],
            "graphs": [not hollow for n, _, hollow in rates if n == "2"],
        },
        "curve": (
            [lv["verdict"] for lv in row["levels"]],
            [lv["efficiency"]["median"] for lv in row["levels"]],
            [(n, value) for n, value, _ in rates],
        ),
        "caveats": sorted(
            {
                c
                for p in s["phases"]
                for c in p["caveats"]
                if "collector" in c or "cpu.weight" in c
            }
        ),
        "hinted": [
            next((h for h in HINTS if f["detail"].endswith(h)), "")
            for f in s["findings"]
            if f["kind"] == "confounded sweep"
        ],
    }


def _with_wait(folder: Path, wait: int) -> None:
    """Give each raw doc of the records under `folder` a `run_delay_ns` of
    `wait` ns for each of its agents, as a build that reads the run-queue wait
    writes it, and give its record the doc's new digest."""
    for path in sorted(folder.glob("*.json")):
        r = RunRecord.model_validate_json(path.read_text())
        files = []
        for f in r.side_files or []:
            doc = json.loads((folder / f.path).read_text())
            doc["cpu"]["run_delay_ns"] = [wait] * len(doc["agent_ops"])
            raw = json.dumps(doc).encode()
            (folder / f.path).write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            files.append(f.model_copy(update={"sha256": digest}))
        path.write_text(r.model_copy(update={"side_files": files}).model_dump_json())


def _other_job(first: dict[str, Any], last: dict[str, Any]) -> None:
    """Rename the levels below the host root of both documents to another
    job's chain of the same depth and quotas, `/other/task`."""
    for doc in (first, last):
        doc["levels"][1]["path"] = "/other"
        doc["levels"][2]["path"] = "/other/task"


def _stop_above(first: dict[str, Any], last: dict[str, Any]) -> None:
    """Drop the last level of both documents, so they stop at the parent of
    the namespace root, and name that parent's inode."""
    for doc in (first, last):
        doc["levels"].pop()
        doc["root_inode"] = PARENT_INODE


HINTS = (HINT, LAYOUT_HINT, WRITTEN_HINT, WATCH_HINT, MOVED_HINT)
"""The hints a sweep's text can end with."""


def stopped(level_1: str, level_2: str, hint: str = HINT) -> tuple[str, str, str, str]:
    """What every view states of a sweep stopped at level 1: the text with
    `hint`, level 2's pass verdict, its confound, and no busy client."""
    return (f"confounded at 1: {level_1}{hint}", "2 pass", level_2, "")


def unread(layout: str) -> tuple[str, str, str, str]:
    """What every view states of a sweep stopped at level 1 on a cgroup
    layout that no collector reads: the text with the layout's hint, level
    2's pass verdict, its confound, and no busy client."""
    return (f"confounded at 1: {layout}{LAYOUT_HINT}", "2 pass", layout, "")


CASES: list[tuple[str, Side, bool, tuple[str, str, str, str], bool]] = [
    (
        "valid-stable-evidence",
        Side(pod=QUOTA_1),
        False,
        (KEPT, "2 pass", "", ""),
        True,
    ),
    (
        "every-limit-visible-with-stable-evidence",
        Side(pod=QUOTA_1, ancestors=VISIBLE),
        False,
        (KEPT, "2 pass", "", ""),
        True,
    ),
    (
        "detected-change",
        Side(pod=QUOTA_1, change=edit(2, "cpu.max", QUOTA_2, "last")),
        False,
        stopped(CHANGED, CHANGED),
        False,
    ),
    (
        "equal-endpoints-with-recorded-intervening-change",
        Side(pod=QUOTA_1, between=edit(2, "cpu.max", QUOTA_2)),
        False,
        stopped(BETWEEN, BETWEEN),
        False,
    ),
    (
        "missing-stability-proof",
        Side(pod=QUOTA_1, since=None),
        False,
        stopped(STABILITY, STABILITY),
        False,
    ),
    (
        "every-limit-visible-without-readings",
        Side(ancestors=VISIBLE, collector="none"),
        False,
        stopped(STABILITY, STABILITY),
        False,
    ),
    (
        "every-limit-visible-with-detected-change",
        Side(
            pod=QUOTA_1,
            ancestors=VISIBLE,
            change=edit(2, "cpu.max", QUOTA_2, "last"),
        ),
        False,
        stopped(CHANGED, CHANGED),
        False,
    ),
    (
        "every-limit-visible-collector-failed",
        Side(ancestors=VISIBLE, collector="failed"),
        False,
        stopped(
            "allocation unproved: cpu_policy collector failed",
            "allocation unproved: cpu_policy collector failed",
        ),
        False,
    ),
    (
        "hidden-ancestors-without-readings",
        Side(pod=QUOTA_1, collector="none"),
        False,
        stopped(UNPROVED, UNPROVED),
        False,
    ),
    (
        "stated-change-before-the-start-without-skew",
        Side(pod=QUOTA_1, since=T0 - timedelta(milliseconds=4)),
        False,
        (KEPT, "2 pass", "", ""),
        True,
    ),
    (
        "stated-change-within-the-skew-of-the-start",
        Side(pod=QUOTA_1, since=T0 - timedelta(milliseconds=4), skew_ns=8_000_000),
        False,
        stopped(BETWEEN, f"allocation unproved: level 1 {BETWEEN_GAP}"),
        False,
    ),
    (
        "busy-client-control",
        Side(pod=QUOTA_1),
        True,
        (KEPT, "2 pass", "", "3 busy client"),
        True,
    ),
    (
        "own-quota-below-the-namespace-root-read-to-the-rank",
        Side(own=QUOTA_1),
        False,
        (KEPT, "2 pass", "", ""),
        True,
    ),
    (
        "own-quota-below-the-namespace-root-read-to-the-rank-older-build",
        Side(own=QUOTA_1, writes=ABSENT),
        False,
        stopped(MOVES_UNRECORDED, MOVES_UNRECORDED, WATCH_HINT),
        False,
    ),
    (
        "every-limit-visible-older-build",
        Side(pod=QUOTA_1, ancestors=VISIBLE, writes=ABSENT),
        False,
        stopped(MOVES_UNRECORDED, MOVES_UNRECORDED, WATCH_HINT),
        False,
    ),
    (
        "own-quota-below-the-namespace-root-levels-stop-at-it-older-build",
        Side(own=QUOTA_1, reach=False, writes=ABSENT),
        False,
        stopped(UNRECORDED, UNRECORDED, WATCH_HINT),
        False,
    ),
    (
        "levels-stop-at-the-namespace-root-own-levels-held-inside",
        Side(own=QUOTA_1, reach=False, writes=0),
        False,
        (KEPT, "2 pass", "", ""),
        True,
    ),
    (
        "levels-stop-at-the-namespace-root-own-level-written",
        Side(own=QUOTA_1, reach=False, writes=1),
        False,
        stopped(WRITTEN, WRITTEN, WRITTEN_HINT),
        False,
    ),
    (
        "own-levels-held-inside-levels-without-statement",
        Side(own=QUOTA_1, reach=False, writes=0, since=None),
        False,
        stopped(STABILITY, STABILITY),
        False,
    ),
    (
        "own-levels-held-inside-own-cgroup-made-anew",
        Side(own=QUOTA_1, reach=False, writes=0, held=False),
        False,
        stopped(LIMITS_CHANGED, LIMITS_CHANGED),
        False,
    ),
    (
        "own-level-writes-unknown",
        Side(own=QUOTA_1, reach=False, writes=None),
        False,
        stopped(UNRECORDED, UNRECORDED, WATCH_HINT),
        False,
    ),
    (
        "own-level-writes-unknown-levels-without-statement",
        Side(own=QUOTA_1, reach=False, writes=None, since=None),
        False,
        stopped(STABILITY, STABILITY),
        False,
    ),
    (
        "every-limit-visible-levels-of-another-chain",
        Side(pod=QUOTA_1, ancestors=VISIBLE, reach=False),
        False,
        stopped(UNBOUND, UNBOUND),
        False,
    ),
    (
        "every-limit-visible-levels-of-another-job",
        Side(ancestors=VISIBLE, change=_other_job),
        False,
        stopped(CHAIN, CHAIN),
        False,
    ),
    (
        "every-limit-visible-parent-quota-unseen-by-the-collector",
        Side(ancestors=VISIBLE, change=edit(1, "cpu.max", "max 100000")),
        False,
        stopped(MISMATCH, MISMATCH),
        False,
    ),
    (
        "only-the-first-reading-states-the-limits-held",
        Side(pod=QUOTA_1, first_since=True),
        False,
        stopped(STABILITY, STABILITY),
        False,
    ),
    (
        "last-reading-inside-the-skew-after-the-end",
        Side(
            pod=QUOTA_1,
            skew_ns=600_000_000,
            last_after=timedelta(milliseconds=300),
        ),
        False,
        (
            f"unknown beyond 1 at 1 CPUs per rank; confounded at 2: {UNBRACKETED}{HINT}",
            "2 pass",
            UNBRACKETED,
            "",
        ),
        False,
    ),
    (
        "own-cgroup-is-the-namespace-root-levels-end-at-it",
        Side(pod=QUOTA_1, ancestors=(None,), own_inode=INODE, reach=False),
        False,
        (KEPT, "2 pass", "", ""),
        True,
    ),
    (
        "own-cgroup-is-the-namespace-root-levels-stop-above-it",
        Side(
            pod=QUOTA_1,
            ancestors=(None,),
            own_inode=INODE,
            reach=False,
            change=_stop_above,
        ),
        False,
        stopped(UNBOUND, UNBOUND),
        False,
    ),
    (
        "cgroup-v1-quotas-with-stable-readings",
        Side(pod=QUOTA_1, v1=True),
        False,
        unread(V1),
        False,
    ),
    (
        "cgroup-v1-every-limit-visible-with-stable-readings",
        Side(pod=QUOTA_1, ancestors=VISIBLE, v1=True),
        False,
        unread(V1),
        False,
    ),
]


@pytest.mark.parametrize(
    ("side", "busy", "expected", "kept"),
    [c[1:] for c in CASES],
    ids=[c[0] for c in CASES],
)
def test_frontier_needs_a_proved_stable_allocation(
    tmp_path: Path,
    side: Side,
    busy: bool,
    expected: tuple[str, str, str, str],
    kept: bool,
) -> None:
    """A sweep in a cgroup namespace whose readings bracket every repeat, agree
    on the hidden 1-CPU quota, and state that no limit changed since before
    the run states its frontier at 1 CPU per rank, and so does one whose rank
    read every limit and has the same readings. A last reading of a 2-CPU
    quota, an intervening reading of one between equal endpoints, a collector
    that failed, no stability statement, a rank that read every limit with no
    readings, and hidden limits with no readings each leave the allocation
    unproved: level 1 is confounded with the reason, the text and the finding
    end with the hint, and no frontier is stated, while both levels keep
    their pass verdicts, efficiencies, and rates. A stated change 4 ms before
    the first repeat's start keeps the frontier, and stops it when the ranks'
    skew bound of 8 ms puts that change inside the work. Level 2 repeats on a
    busy client keep the frontier and name the caveat. The text report,
    `summary.json`, the CSV, the run page, the evidence page, and the Dossier
    state the same judgment, and the run, compare, and graphs pages draw level
    2 solid exactly when the frontier spans it. A rank that read its quotas
    from cgroup v1 gets no readings, so its level names that layout and the
    hint says where a collector can decide it. Levels that stop at the
    namespace root above the rank's own cgroup state nothing of the cgroups
    below it: the rank's watch of their limit files proves them only when it
    saw no write over the record, so a write, no count, an unchanged count
    with no statement for the levels, or a rank whose own reads saw its
    cgroup change each stop the frontier with their reason."""
    got = _views(tmp_path, side, busy)
    assert got["views"] == dict.fromkeys(VIEWS, expected)
    assert got["solid"] == {"run": [kept], "compare": [kept], "graphs": [kept]}
    assert got["curve"] == (["pass", "pass"], [1.0, 1.0], [("1", 25.0), ("2", 50.0)])
    hint = next(h for h in HINTS if expected[0].endswith(h)) if not kept else ""
    assert got["hinted"] == ([] if kept else [hint])


WAITED: list[tuple[str, Side, tuple[str, str, str, str]]] = [
    (
        "missing-stability-proof",
        Side(pod=QUOTA_1, since=None, held=True),
        stopped(STABILITY, STABILITY),
    ),
    (
        "every-limit-visible-without-readings",
        Side(ancestors=VISIBLE, collector="none", held=True),
        stopped(STABILITY, STABILITY),
    ),
    ("cgroup-v1", Side(pod=QUOTA_1, ancestors=VISIBLE, v1=True, held=True), unread(V1)),
    (
        "own-level-written",
        Side(own=QUOTA_1, reach=False, writes=1, held=True),
        stopped(WRITTEN, WRITTEN, WRITTEN_HINT),
    ),
    ("moved", Side(pod=QUOTA_1, procs=1, held=True), stopped(MOVED, MOVED, MOVED_HINT)),
    ("valid-stable-evidence", Side(pod=QUOTA_1, held=True), (KEPT, "2 pass", "", "")),
]


@pytest.mark.parametrize(
    ("side", "expected"), [c[1:] for c in WAITED], ids=[c[0] for c in WAITED]
)
def test_cpu_wait_never_stands_in_for_a_proved_allocation(
    tmp_path: Path, side: Side, expected: tuple[str, str, str, str]
) -> None:
    """Every agent waited 0.6 s for a CPU in its 60 s steady phase, 1%, yet a
    level whose allocation is not proved never extends the frontier: no
    stability statement, a rank that read every limit with no readings, a
    cgroup v1 quota, a limit write that the rank's watch saw, and a move each
    stop the scan at level 1 with the reason and hint they give with no
    `run_delay_ns`. Stable readings keep the frontier at 1 CPU per rank. No
    view names the wait, and the summary has no `frontier_path` and no
    `cpu_wait_share`."""
    kept = expected[0] == KEPT
    got = _views(tmp_path, side, False, wait=round(0.6 * SECOND))
    assert got["views"] == dict.fromkeys(VIEWS, expected)
    assert got["solid"] == {"run": [kept], "compare": [kept], "graphs": [kept]}
    (row,) = json.loads((tmp_path / "out" / "summary.json").read_text())[
        "agent_scaling"
    ]
    waits = [sorted(lv).count("cpu_wait_share") for lv in row["levels"]]
    assert ("frontier_path" in row, waits) == (False, [0, 0])


def test_no_frontier_without_site(tmp_path: Path) -> None:
    """Without `--site`, nothing ties the readings to the collector that the
    site configures, so readings that would prove the 1-CPU allocation held
    give no allocation and no frontier: level 1 is confounded by the hidden
    allocation, the text and the finding end with the hint, which names
    `--site`, the cells keep the caveat, and the curve stays."""
    got = _views(tmp_path, Side(pod=QUOTA_1), False, site=False)
    assert got["views"] == dict.fromkeys(VIEWS, stopped(UNPROVED, UNPROVED))
    assert got["solid"] == {"run": [False], "compare": [False], "graphs": [False]}
    assert got["curve"] == (["pass", "pass"], [1.0, 1.0], [("1", 25.0), ("2", 50.0)])
    assert got["hinted"] == [HINT]
    assert got["caveats"] == ["collector unverified without --site"]


@pytest.mark.parametrize(
    ("shares", "caveats"),
    [(0, []), (1, [SHARES])],
    ids=["no-share-write", "share-written"],
)
def test_a_share_write_warns_and_keeps_the_frontier(
    tmp_path: Path, shares: int, caveats: list[str]
) -> None:
    """A write to a level's `cpu.weight`, `cpu.weight.nice`, or `cpu.idle` sets
    a share of CPU time under contention, not a limit, so the sweep keeps its
    frontier, and each phase names the write as a warning."""
    got = _views(tmp_path, Side(pod=QUOTA_1, shares=shares), False)
    assert got["views"] == dict.fromkeys(VIEWS, (KEPT, "2 pass", "", ""))
    assert (got["solid"]["run"], got["caveats"]) == ([True], caveats)


IN_MODIFY, IN_UNMOUNT, IN_Q_OVERFLOW = 0x2, 0x2000, 0x4000
"""inotify(7) event masks, in the kernel's format."""
LOST = stopped(UNRECORDED, UNRECORDED, WATCH_HINT)
"""What every view states of a sweep whose rank's watch lost an event."""


def _event(wd: int, mask: int) -> bytes:
    """One `struct inotify_event` without a name, as the kernel queues it."""
    return struct.pack("iIII", wd, mask, 0, 0)


def _write_quota(group: Path) -> bytes:
    """Write the watched `cpu.max`, for which the kernel queues `IN_MODIFY`,
    and plant nothing."""
    (group / "cpu.max").write_text("max 100000\n")
    return b""


def _unlink_weight(group: Path) -> bytes:
    """Remove the watched `cpu.weight`, after which the kernel queues
    `IN_IGNORED` for its watch, and plant nothing."""
    (group / "cpu.weight").unlink()
    return b""


NONE = (None, None, None)
"""The counts of a watch that lost an event: none recorded."""
Happen = Callable[[Path], bytes]
WATCHED: dict[str, tuple[bool, Happen, tuple[int | None, ...], tuple[str, ...]]] = {
    "healthy-optional-file-absent": (
        True,
        lambda g: b"",
        (0, 0, 0),
        (KEPT, "2 pass", "", ""),
    ),
    "quota-written-optional-file-absent": (
        True,
        _write_quota,
        (1, 0, 0),
        stopped(WRITTEN, WRITTEN, WRITTEN_HINT),
    ),
    "overflow-every-file-present": (
        False,
        lambda g: _event(-1, IN_Q_OVERFLOW),
        NONE,
        LOST,
    ),
    "overflow-optional-file-absent": (
        True,
        lambda g: _event(-1, IN_Q_OVERFLOW),
        NONE,
        LOST,
    ),
    "write-then-overflow": (
        True,
        lambda g: _event(1, IN_MODIFY) + _event(-1, IN_Q_OVERFLOW),
        NONE,
        LOST,
    ),
    "watched-file-removed": (True, _unlink_weight, NONE, LOST),
    "file-system-unmounted": (True, lambda g: _event(1, IN_UNMOUNT), NONE, LOST),
    "write-on-no-watch": (True, lambda g: _event(999, IN_MODIFY), NONE, LOST),
}
"""For each case of `test_lost_watch_events_prove_no_stability`: whether the
optional `cpu.weight.nice` is absent, what happens after the watch is armed,
returning the events it plants at the head of the queue, the limit, share,
and membership counts the watch then gives, and what every view states."""


@pytest.mark.parametrize("case", list(WATCHED))
def test_lost_watch_events_prove_no_stability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A rank's watch of its cgroup files counts only writes to files it
    watches. A file a level lacks gets no watch, so its failed call is no
    descriptor an event can name. An overflow, which drops the events after
    it, a watch the kernel removed, an unmounted file system, or an event on
    a descriptor it never armed means writes may have gone unseen, so every
    count reads as not recorded, never 0 and never a share write alone, and
    the sweep states no frontier. A healthy watch keeps it, and a real quota
    write stops it as a write."""
    absent, happen, counts, stated = WATCHED[case]
    group = tmp_path / "cgroup"
    group.mkdir()
    for name in (*cpu.LIMIT_FILES, *cpu.SHARE_FILES, *cpu.MEMBER_FILES):
        (group / name).write_text("")
    if absent:
        (group / "cpu.weight.nice").unlink()
    monkeypatch.setattr(cpu, "v2_mount", lambda: SimpleNamespace(point=group))
    watch = cpu.LimitWatch(group)
    planted = [happen(group)]
    real_read = os.read

    def read(fd: int, size: int) -> bytes:
        if fd == watch._fd and planted[0]:
            head, planted[0] = planted[0], b""
            return head
        return real_read(fd, size)

    monkeypatch.setattr(os, "read", read)
    got = (watch.writes(), watch.share_writes(), watch.member_writes())
    watch.close()
    monkeypatch.undo()
    writes, shares, procs = got
    side = Side(own=QUOTA_1, reach=False, writes=writes)
    if shares is not None and procs is not None:
        side = Side(own=QUOTA_1, reach=False, writes=writes, shares=shares, procs=procs)
    (tmp_path / "report").mkdir()
    views = _views(tmp_path / "report", side, False)
    kept = stated[0] == KEPT
    assert got == counts
    assert views["views"] == dict.fromkeys(VIEWS, stated)
    assert views["solid"] == {view: [kept] for view in ("run", "compare", "graphs")}


SECOND = 10**9
PROVED = "at least 4 nodes (highest level tested; 8 not run) at 64 CPUs per rank"
NO_PEAK = "No peak or knee: the line starts at 1 node, where the point is hollow"


def _sweep(
    episodes: int,
    cpus: dict[int, list[int]],
    stable: bool,
    degraded: tuple[int, ...] = (),
    one_unproved: bool = False,
    probe_at: tuple[int, ...] = (1, 2, 4),
) -> list[Any]:
    """Build a 1, 2, and 4 node sweep of `agent.session`, 3 repeats a level,
    each record with a startup and a steady phase per episode and, with one
    episode, an `op-read` probe, every rank's steady raw doc showing a rank
    that read every limit on `cpus[level][repeat]` CPUs, with a stable verdict
    when `stable`, every steady phase of the levels `degraded` with degraded
    timing, the last rank of each level above 1 without the stable verdict
    when `one_unproved`, the probe only in the records of the levels
    `probe_at`, and return the summary and its run view."""
    records, raws = [], {}
    suffixes = [""] if episodes == 1 else [f"-{e}" for e in range(episodes)]
    for i, level in enumerate((1, 2, 4)):
        for repeat in range(3):
            start = T0 + timedelta(minutes=3 * i + repeat)
            phases = []
            for e, sfx in enumerate(suffixes):
                at_s = start + timedelta(seconds=80 * e)
                phases += [
                    make_phase(
                        [(n, 10 * SECOND, 0, 100) for n in range(level)],
                        name=f"startup{sfx}",
                        started_at=at_s,
                    ),
                    make_phase(
                        [(n, 60 * SECOND, 0, 6000) for n in range(level)],
                        name=f"steady{sfx}",
                        started_at=at_s + timedelta(seconds=10),
                    ).model_copy(
                        update={
                            "timing_quality": "degraded"
                            if level in degraded
                            else "good"
                        }
                    ),
                ]
            if episodes == 1 and level in probe_at:
                phases.append(
                    make_phase(
                        [(n, 10 * SECOND, 0, 500) for n in range(level)],
                        name="op-read",
                        started_at=start + timedelta(seconds=70),
                    )
                )
            params = {"agents_per_rank": 4, "iterations": 30000, "episodes": episodes}
            r = make_record(
                *phases, scenario="agent.session", params=params, started_at=start
            )
            n = cpus[level][repeat]
            cpu = {
                "busy_pct": 1.0,
                "cpus": 64,
                "allowed_cpus": n,
                "cpu_max": {"quota_us": None, "period_us": 100000},
                "cpu_max_ancestors": [],
                "cgroup": "0::/job",
                "cgroup_ns_root": False,
            }
            doc = {"agent_ops": [1500] * 4, "cpu": proved(cpu) if stable else cpu}
            docs = [doc] * level
            if one_unproved and level > 1:
                docs[-1] = {"agent_ops": [1500] * 4, "cpu": cpu}
            raws[r.run_id] = {f"steady{sfx}": docs for sfx in suffixes}
            records.append(r)
    s = build_summary(records, raws=raws)
    (run,) = build_explorer(s, {r.run_id + ".json": r for r in records})
    return [s, run_view(run)]


SAME = {level: [64, 64, 64] for level in (1, 2, 4)}
MIXED = {1: [64, 64, 32], 2: [64, 64, 64], 4: [64, 64, 64]}
HOLLOW = f"confounded: {STABILITY}"
LEVEL_1_MIXED = "allocation unproved: level 1 effective_cpus differs (32 + 64)"
UNCOUNTED = "0 of 3 repeats count, 3 degraded timing"
PARTS: dict[str, tuple[int, dict[int, list[int]], bool, tuple[int, ...], Any]] = {
    "proved": (
        1,
        SAME,
        True,
        (),
        (
            [("steady", PROVED)],
            {"startup": [""] * 3, "steady": [""] * 3, "op-read": [""] * 3},
            "Peak 400 steps/s at 4 nodes",
        ),
    ),
    "unproved": (
        1,
        SAME,
        False,
        (),
        (
            [("steady", f"confounded at 1: {STABILITY}{HINT}")],
            {"startup": [HOLLOW] * 3, "steady": [HOLLOW] * 3, "op-read": [HOLLOW] * 3},
            NO_PEAK,
        ),
    ),
    "episodes-unproved": (
        2,
        SAME,
        False,
        (),
        (
            [
                ("steady-0", f"confounded at 1: {STABILITY}{HINT}"),
                ("steady-1", f"confounded at 1: {STABILITY}{HINT}"),
            ],
            {
                "startup-0": [HOLLOW] * 3,
                "steady-0": [HOLLOW] * 3,
                "startup-1": [HOLLOW] * 3,
                "steady-1": [HOLLOW] * 3,
            },
            NO_PEAK,
        ),
    ),
    "level-1-mixed": (
        1,
        MIXED,
        True,
        (),
        (
            [
                (
                    "steady",
                    "confounded at 1: effective_cpus differs (32 + 64)",
                )
            ],
            {
                part: [
                    "confounded: effective_cpus differs (32 + 64)",
                    f"confounded: {LEVEL_1_MIXED}",
                    f"confounded: {LEVEL_1_MIXED}",
                ]
                for part in ("startup", "steady", "op-read")
            },
            NO_PEAK,
        ),
    ),
    "level-2-uncounted": (
        1,
        SAME,
        True,
        (2,),
        (
            [("steady", "unknown beyond 1 at 64 CPUs per rank")],
            {
                "startup": ["", f"steady hollow: {UNCOUNTED}", ""],
                "steady": ["", UNCOUNTED, ""],
                "op-read": ["", f"steady hollow: {UNCOUNTED}", ""],
            },
            "Peak below 2 nodes, where the point is hollow: 100 steps/s at 1 node",
        ),
    ),
}


@pytest.mark.parametrize("case", list(PARTS))
def test_every_part_of_a_level_takes_its_allocation_judgment(case: str) -> None:
    """A 1, 2, and 4 node sweep whose ranks read every limit and whose verdicts
    state the limits held keeps its frontier, and every part of the run page,
    startup, steady, and the read probe, draws each level solid. Without the
    statement, every level is confounded, and so is each point of each other
    part of the same records, so no part peaks across an unproved allocation,
    and the steady line says that its first point is hollow. With two
    episodes, each steady phase is its own sweep with its own judgment. A
    level 1 that ran on 32 and 64 CPUs confounds the levels above it, which
    every part then draws hollow. A level 2 whose steady repeats all have
    degraded timing is hollow, and so is each point of each other part of
    its records, with the reason, since no repeat of it judges their
    allocation."""
    episodes, cpus, stable, degraded, (texts, hollow, peak) = PARTS[case]
    s, run = _sweep(episodes, cpus, stable, degraded)
    assert [(a.phase, a.text) for a in s.agent_scaling if a.sweep == "nodes"] == texts
    (bench,) = run.benchmarks
    assert {p.id: [pt.hollow for pt in p.points] for p in bench.parts} == hollow
    steady = next(p for p in bench.parts if p.id.startswith("steady"))
    lines = [ln for w in steady.sweeps if w.x == "nodes" for ln in w.lines]
    assert [ln.peak for ln in lines] == [peak]
    if peak == NO_PEAK:
        assert [ln.knee for ln in lines] == [""]


def test_every_rank_must_prove_that_its_allocation_held() -> None:
    """A 1, 2, and 4 node sweep whose level 1 rank proves that its limits held
    but whose last rank at 2 and 4 nodes has no such verdict states no
    frontier beyond 1 node, since one rank whose limits may have changed
    makes the repeat's allocation unproved, and every part draws those
    levels hollow."""
    s, run = _sweep(1, SAME, True, one_unproved=True)
    assert [a.text for a in s.agent_scaling if a.sweep == "nodes"] == [
        f"unknown beyond 1 at 64 CPUs per rank; confounded at 2: {STABILITY}{HINT}"
    ]
    (bench,) = run.benchmarks
    assert {p.id: [pt.hollow for pt in p.points] for p in bench.parts} == {
        part: ["", HOLLOW, HOLLOW] for part in ("startup", "steady", "op-read")
    }


def test_a_lone_point_states_why_it_is_hollow() -> None:
    """A read probe that ran only in the 4-node records of a sweep whose
    allocation is unproved draws one point, hollow with its level's
    confound, and the run page's answer for that part states that reason."""
    _, run = _sweep(1, SAME, False, probe_at=(4,))
    (bench,) = run.benchmarks
    (part,) = [p for p in bench.parts if p.id == "op-read"]
    assert ([pt.hollow for pt in part.points], part.answers) == (
        [HOLLOW],
        [(None, f"200 ops/s at 4 ranks on 4 nodes, 3 repeats, hollow: {HOLLOW}")],
    )


HYBRID = {
    "busy_pct": 1.0,
    "cpus": 64,
    "allowed_cpus": 64,
    "cpu_max": {"quota_us": None, "period_us": 100000},
    "cpu_max_ancestors": [],
    "cgroup": "0::/job",
    "cgroup_ns_root": False,
    "cgroup_layout": "hybrid",
}
"""The `cpu` doc of a rank on a hybrid host that read every limit, on 64
CPUs, without its `quota_cgroup`."""
NO_CGROUP_CPU = {
    "busy_pct": 1.0,
    "cpus": 64,
    "allowed_cpus": 64,
    "cpu_max": None,
    "cgroup": None,
    "cgroup_layout": "none",
}
"""The `cpu` doc of a rank on a host without cgroups, on 64 CPUs."""
V1_UNREAD = {
    "busy_pct": 1.0,
    "cpus": 64,
    "allowed_cpus": 64,
    "cpu_max": None,
    "cgroup": "4:cpu,cpuacct:/job",
    "cgroup_layout": "v1",
}
"""The `cpu` doc of a rank on a cgroup v1 host that could not read its
quota."""


@pytest.mark.parametrize(
    ("cpu", "text"),
    [
        (NO_CGROUP_CPU, f"confounded at 1: {NO_CGROUP}{LAYOUT_HINT}"),
        (HYBRID | {"quota_cgroup": "v1"}, f"confounded at 1: {V1}{LAYOUT_HINT}"),
        (V1_UNREAD, f"confounded at 1: {V1}{LAYOUT_HINT}"),
        (
            HYBRID | {"quota_cgroup": "v2"},
            (
                "at least 2 agents/node (highest level tested; 4 not run) at 64 "
                "CPUs per rank"
            ),
        ),
    ],
    ids=[
        "no-cgroup-host",
        "hybrid-host-v1-quota",
        "v1-host-quota-unread",
        "hybrid-host-v2-quota-control",
    ],
)
def test_a_layout_that_no_collector_reads_names_itself(
    cpu: dict[str, Any], text: str
) -> None:
    """A 1 and 2 agent sweep of one rank whose raw docs even hold a stable
    verdict states no frontier on a host without cgroups or with a cgroup v1
    quota, read or not, since no collector reads those layouts. Level 1 names
    the layout,
    and the text ends with where a collector can decide it. A hybrid host
    whose quota is a cgroup v2 limit keeps its frontier."""
    records, raws = [], {}
    for i, agents in enumerate((1, 2)):
        for repeat in range(3):
            start = T0 + timedelta(minutes=3 * i + repeat)
            phase = make_phase(
                [(0, 60 * SECOND, 0, 1500 * agents)], name="steady", started_at=start
            )
            params = {"agents_per_rank": agents, "iterations": 30000}
            r = make_record(
                phase, scenario="agent.session", params=params, started_at=start
            )
            doc = {"agent_ops": [1500] * agents, "cpu": proved(cpu)}
            raws[r.run_id] = {"steady": [doc]}
            records.append(r)
    (row,) = build_summary(records, raws=raws).agent_scaling
    assert row.text == text


def _layout(
    nodes: list[list[int]],
    paths: list[str] | None = None,
    agents: list[int] | None = None,
) -> list[Any]:
    """Build an `agent.session` run of 3 repeats per entry of `nodes`, each
    entry the node of each rank, on the target of its entry of `paths`, one
    target when None, with the `agents_per_rank` of its entry of `agents`, 4
    when None, every record with a startup and a steady
    phase, and every rank's steady raw doc showing a rank on 64 CPUs that
    read every limit, with a stable verdict. Return its sweeps, each part's
    hollow reasons, and each line's peak and knee."""
    records, raws = [], {}
    for i, ranks in enumerate(nodes):
        for repeat in range(3):
            start = T0 + timedelta(minutes=3 * i + repeat)
            phases = [
                make_phase(
                    [(n, 10 * SECOND, 0, 100) for n in ranks],
                    name="startup",
                    started_at=start,
                ),
                make_phase(
                    [(n, 60 * SECOND, 0, 6000) for n in ranks],
                    name="steady",
                    started_at=start + timedelta(seconds=10),
                ),
            ]
            per_rank = 4 if agents is None else agents[i]
            params = {"agents_per_rank": per_rank, "iterations": 30000}
            r = make_record(
                *phases,
                scenario="agent.session",
                params=params,
                started_at=start,
                path="/mnt/fixture" if paths is None else paths[i],
            )
            cpu = {
                "busy_pct": 1.0,
                "cpus": 64,
                "allowed_cpus": 64,
                "cpu_max": {"quota_us": None, "period_us": 100000},
                "cpu_max_ancestors": [],
                "cgroup": "0::/job",
                "cgroup_ns_root": False,
            }
            doc = {"agent_ops": [1500] * per_rank, "cpu": proved(cpu)}
            raws[r.run_id] = {"steady": [doc]}
            raws[r.run_id]["steady"] *= len(ranks)
            records.append(r)
    s = build_summary(records, raws=raws)
    (explored,) = build_explorer(s, {r.run_id + ".json": r for r in records})
    (bench,) = run_view(explored).benchmarks
    return [
        [(a.sweep, a.text) for a in s.agent_scaling],
        {p.id: [pt.hollow for pt in p.points] for p in bench.parts},
        {
            (p.id, w.x): [(ln.peak, ln.knee) for ln in w.lines]
            for p in bench.parts
            for w in p.sweeps
        },
    ]


UNJUDGED = ["no sweep judgment"] * 3
NONE_SOLID = "No peak or knee: the line starts at {}, where the point is hollow"
LAYOUTS: dict[str, tuple[list[list[int]], Any]] = {
    "2-ranks-per-node-on-1-2-4-nodes": (
        [[0, 0], [0, 0, 1, 1], [0, 0, 1, 1, 2, 2, 3, 3]],
        [
            [],
            {"startup": UNJUDGED, "steady": UNJUDGED},
            {
                ("startup", "ranks"): [(NONE_SOLID.format("2 ranks"), "")],
                ("startup", "nodes"): [(NONE_SOLID.format("1 node"), "")],
                ("steady", "ranks"): [(NONE_SOLID.format("2 ranks"), "")],
                ("steady", "nodes"): [(NONE_SOLID.format("1 node"), "")],
            },
        ],
    ),
    "1-2-4-ranks-on-one-node": (
        [[0], [0, 0], [0, 0, 0, 0]],
        [
            [],
            {"startup": UNJUDGED, "steady": UNJUDGED},
            {
                ("startup", "ranks"): [(NONE_SOLID.format("1 rank"), "")],
                ("steady", "ranks"): [(NONE_SOLID.format("1 rank"), "")],
            },
        ],
    ),
    "1-rank-on-1-node-alone": (
        [[0]],
        [[], {"startup": [""], "steady": [""]}, {}],
    ),
    "1-rank-per-node-control": (
        [[0], [0, 1], [0, 1, 2, 3]],
        [
            [("nodes", PROVED)],
            {"startup": [""] * 3, "steady": [""] * 3},
            {
                ("startup", "ranks"): [
                    (
                        "Peak 40.0 starts/s at 4 ranks",
                        "No supported decrease: no step falls beyond the spread",
                    )
                ],
                ("startup", "nodes"): [
                    (
                        "Peak 40.0 starts/s at 4 nodes",
                        "No supported decrease: no step falls beyond the spread",
                    )
                ],
                ("steady", "ranks"): [
                    (
                        "Peak 400 steps/s at 4 ranks",
                        "No supported decrease: no step falls beyond the spread",
                    )
                ],
                ("steady", "nodes"): [
                    (
                        "Peak 400 steps/s at 4 nodes",
                        "No supported decrease: no step falls beyond the spread",
                    )
                ],
            },
        ],
    ),
}


@pytest.mark.parametrize("case", list(LAYOUTS))
def test_points_that_no_sweep_judges_give_no_peak(case: str) -> None:
    """A run with 2 ranks on each of 1, 2, and 4 nodes, or 1, 2, and 4 ranks
    on one node, forms no sweep, so no rule compares the allocation of its
    points, even with every rank's allocation proved. Every startup and
    steady point is hollow with `no sweep judgment`, and no line of the run
    page peaks. One rank on each of 1, 2, and 4 nodes forms a sweep that
    keeps its frontier, and every point stays solid. One rank on one node
    alone draws one point per phase, which makes no scaling call, so it
    stays solid."""
    nodes, expected = LAYOUTS[case]
    assert _layout(nodes) == expected


def test_points_at_one_rank_and_node_count_stay_solid() -> None:
    """2 ranks on 2 nodes at 1 and 4 agents per rank form no sweep, but their
    points differ in params only, so no view draws them on a ranks or nodes
    line, they make no scaling call, and each stays solid."""
    got = _layout([[0, 1], [0, 1]], agents=[1, 4])
    assert got == [[], {"startup": ["", ""], "steady": ["", ""]}, {}]


def test_lone_points_of_two_targets_stay_solid() -> None:
    """One rank on one node on each of two targets draws one point per phase
    and target, and points of two targets form no line, so each stays
    solid."""
    got = _layout([[0], [0]], ["/mnt/a", "/mnt/b"])
    assert got == [[], {"startup": ["", ""], "steady": ["", ""]}, {}]


def _startup_views(tmp_path: Path, since: Any, probe_s: int) -> list[Any]:
    """Run `prism report` over the 1 and 2 agent sweep of `Side`, 1-CPU pod
    quota, each record with an 8 s startup phase at its start, its steady
    phase 10 s after it, and, with `probe_s`, an `op-read` probe of that many
    seconds from the steady phase's end, each phase with the steady phase's
    raw doc, whose collector states that no limit changed since `since`.
    Return the sweep's text and each part's hollow reasons."""
    side = Side(pod=QUOTA_1, startup=10, since=since)
    jobs = write_side(tmp_path, "half", side, 0)
    collect(tmp_path, "half", side, jobs, 0)
    for path in sorted((tmp_path / "half").glob("*.json")):
        r = RunRecord.model_validate_json(path.read_text())
        startup = make_phase(
            [(k, 8 * SECOND, 0, 100) for k in range(len(r.phases[0].per_rank))],
            name="startup",
            started_at=r.started_at,
        )
        phases = [startup, *r.phases]
        if probe_s:
            ranks = range(len(r.phases[0].per_rank))
            probe = make_phase(
                [(k, probe_s * SECOND, 0, 100) for k in ranks],
                name="op-read",
                started_at=r.phases[0].started_at + timedelta(seconds=60),
            )
            phases.append(probe)
        (kept,) = r.side_files or []
        raw = (path.parent / kept.path).read_bytes()
        files = [kept]
        for phase in phases[:1] + phases[2:]:
            rel = f"{r.run_id}-agent/r0-{phase.name}.json"
            (path.parent / rel).write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            files.append(SideFile(path=rel, kind="raw", sha256=digest))
        update = {"phases": phases, "side_files": files}
        path.write_text(r.model_copy(update=update).model_dump_json())
    out = tmp_path / "out"
    argv = ["report", str(tmp_path / "half"), "--policy", str(tmp_path / "policy")]
    with built_runs() as runs:
        report([*argv, *collector_site(tmp_path)], out)
    (row,) = json.loads((out / "summary.json").read_text())["agent_scaling"]
    (run,) = [run_view(r) for r in runs]
    (bench,) = [b for b in run.benchmarks if b.parts]
    return [row["text"], {p.id: [pt.hollow for pt in p.points] for p in bench.parts}]


@pytest.mark.parametrize(
    ("since", "probe_s", "expected"),
    [
        (
            T0 - timedelta(hours=1),
            0,
            [KEPT, {"startup": ["", ""], "steady": ["", ""]}],
        ),
        (
            T0 + timedelta(seconds=6),
            0,
            [
                f"confounded at 1: {STABILITY}{HINT}",
                {"startup": [f"confounded: {STABILITY}"] * 2, "steady": [HOLLOW] * 2},
            ],
        ),
        (
            T0 - timedelta(hours=1),
            60,
            [
                f"confounded at 1: {STABILITY}{HINT}",
                {
                    "startup": [f"confounded: {STABILITY}"] * 2,
                    "steady": [HOLLOW] * 2,
                    "op-read": [f"confounded: {STABILITY}"] * 2,
                },
            ],
        ),
    ],
    ids=[
        "unchanged-since-before-the-records",
        "changed-during-startup",
        "last-reading-before-a-later-probe-ends",
    ],
)
def test_stability_covers_every_phase_of_a_record(
    tmp_path: Path, since: Any, probe_s: int, expected: list[Any]
) -> None:
    """A collector that states no change since before the records keeps the
    frontier, and every startup and steady point is solid. One that states a
    change 6 s after T0, inside each record's startup phase and before its
    steady phase, proves no limit for the whole record, so the sweep is
    confounded by `allocation stability unproved` and the startup points,
    which take their level's judgment, are hollow too. So is a record whose
    last reading, which brackets its steady phase, comes before the end of a
    60 s read probe after it."""
    assert _startup_views(tmp_path, since, probe_s) == expected


def _phase_writes_text(tmp_path: Path, writes: dict[str, int]) -> str:
    """Run `prism report` over the 1 and 2 agent sweep of one rank whose
    collector's levels stop at its namespace root, each record with a 5 s
    `startup` phase at its start and a 5 s `op-read` probe 60 s after its
    steady phase starts, whose raw docs give the rank's `limit_writes` as
    `writes` names it by phase. Return the sweep's text."""
    side = Side(pod=QUOTA_1, own=QUOTA_1, reach=False, startup=10, writes=0)
    jobs = write_side(tmp_path, "half", side, 0)
    collect(tmp_path, "half", side, jobs, 0)
    for path in sorted((tmp_path / "half").glob("*.json")):
        r = RunRecord.model_validate_json(path.read_text())
        (steady,) = r.phases
        ranks = range(len(steady.per_rank))
        startup = make_phase(
            [(k, 5 * SECOND, 0, 100) for k in ranks],
            name="startup",
            started_at=r.started_at,
        )
        probe = make_phase(
            [(k, 5 * SECOND, 0, 100) for k in ranks],
            name="op-read",
            started_at=steady.started_at + timedelta(seconds=60),
        )
        (kept,) = r.side_files or []
        doc = json.loads((path.parent / kept.path).read_text())
        files = []
        for name in ("startup", "steady", "op-read"):
            doc["cpu"]["limit_writes"] = writes[name]
            raw = json.dumps(doc).encode()
            rel = f"{r.run_id}-agent/r0-{name}.json"
            (path.parent / rel).write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            files.append(SideFile(path=rel, kind="raw", sha256=digest))
        update = {"phases": [startup, steady, probe], "side_files": files}
        path.write_text(r.model_copy(update=update).model_dump_json())
    out = tmp_path / "out"
    argv = ["report", str(tmp_path / "half"), "--policy", str(tmp_path / "policy")]
    report([*argv, *collector_site(tmp_path)], out)
    (row,) = json.loads((out / "summary.json").read_text())["agent_scaling"]
    text: str = row["text"]
    return text


@pytest.mark.parametrize(
    ("writes", "expected"),
    [
        ({"startup": 0, "steady": 0, "op-read": 0}, KEPT),
        (
            {"startup": 0, "steady": 0, "op-read": 1},
            f"confounded at 1: {WRITTEN}{WRITTEN_HINT}",
        ),
    ],
    ids=["no-write-in-any-phase", "write-during-a-later-probe"],
)
def test_own_levels_held_for_every_phase_of_a_record(
    tmp_path: Path, writes: dict[str, int], expected: str
) -> None:
    """A rank's watch counts writes from setup, so the record's own levels held
    only when the count read after its last phase is 0. A write during the
    probe after the steady phase leaves the steady judgment unproved, though
    the steady phase's own doc counts none, since the startup and probe
    points take that judgment."""
    assert _phase_writes_text(tmp_path, writes) == expected


def _rewrite(rel: str) -> Callable[[Path, list[int]], None]:
    """Write the file `rel` of the rank's own cgroup with the text it holds,
    as a move back into the cgroup does."""

    def move(own: Path, pids: list[int]) -> None:
        with open(own / rel, "r+") as f:
            text = f.read()
            f.seek(0)
            f.write(text)

    return move


MOVES: dict[str, Callable[[Path, list[int]], None]] = {
    "no-move": lambda own, pids: None,
    "rank-moved-out-and-back": _rewrite("cgroup.procs"),
    "thread-moved-out-and-back": _rewrite("cgroup.threads"),
    "rank-moved-out-left-there": lambda own, pids: kernel_lists(own, pids[1:]),
    "agent-moved-out-left-there": lambda own, pids: kernel_lists(own, pids[:2]),
}
"""What happens to the rank's own cgroup, given its directory and the pids of
the rank and its agents, while each level 2 steady phase runs."""


QUICK = {"iterations": 1000, "duration_s": 0.05, "think_ms": 0.3}
"""Params whose steady phase ends at its 0.05 s stonewall on the runs'
`SharedClock`, which only the seeded think gaps and the runner's sleeps move:
the 1 agent level runs a fixed 175 steps, past the 100 its p99 needs,
and since the think gaps of an agent's first 1000 steps sum to about 0.3 s,
no agent runs all its iterations, so every repeat counts on any host."""


@pytest.mark.parametrize(
    "move",
    [
        pytest.param(m, marks=pytest.mark.integration)
        if m != "thread-moved-out-and-back"
        else m
        for m in MOVES
    ],
)
def test_a_rank_moved_between_cgroups_proves_no_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, move: str
) -> None:
    """The runner runs a 1 and 2 agent sweep, 1 repeat a level, of a rank in
    the cgroup `/a/b` below a 4-CPU quota on `/a`, whose readings prove that
    every limit held. Moved out of its cgroup and back during each level 2
    steady phase, by its process or by one thread, it runs under other
    limits for a while that no reading and no read of its own chain sees, so
    its watch of its own `cgroup.procs` and `cgroup.threads` names the move.
    Moved out and left there, or with an agent moved out, its own
    `cgroup.procs` no longer lists it at the phase's end. Each gives level 2
    the confound and the finding its hint, where the unmoved sweep has no
    confound at either level. The runs read a `SharedClock`, so a loaded or
    stalled host changes no step count, and the test reads only the
    confounds, since the verdicts compare rates of a fake clock. Each case runs the
    sweep's two agent.session jobs and a report over their records. Its
    `agent-moved-out-left-there` case took over 2 s on CI and its `no-move`,
    `rank-moved-out-and-back`, and `rank-moved-out-left-there` cases took 1.5 s or
    more in each of two local 2-CPU runs, so they run with the integration tests."""
    root = tmp_path / "root"
    fake_host(root, monkeypatch, HOSTS["v2"])
    # The node facts read the fake host too, and need a CPU model to compare.
    (root / "proc/cpuinfo").write_text("model name\t: Test CPU\n")
    own = root / "sys/fs/cgroup/a/b"
    fork, run = AgentSession._fork_agents, AgentSession.run_phase

    def forked(self: AgentSession, ctx: Any, params: Any) -> None:
        fork(self, ctx, params)
        kernel_lists(own, [os.getpid(), *self._workers.pids])

    def phase(self: AgentSession, spec: Any, ctx: Any, params: Any, rec: Any) -> None:
        if spec.name == "steady" and params.agents_per_rank == 2:
            MOVES[move](own, [os.getpid(), *self._workers.pids])
        run(self, spec, ctx, params, rec)

    monkeypatch.setattr(AgentSession, "_fork_agents", forked)
    monkeypatch.setattr(AgentSession, "run_phase", phase)
    target, records = tmp_path / "target", tmp_path / "records"
    target.mkdir()
    for agents in (1, 2):
        params = {**PARAMS, "agents_per_rank": agents, **QUICK}
        spec = JobSpec(
            job_id=f"j{agents}",
            scenario="agent.session",
            params=params,
            target=str(target),
            ranks=1,
            repeat_index=0,
        )
        seen = set(records.glob("*.json"))
        clock = SharedClock()
        code = run_job(
            spec.scenario,
            spec.target,
            params,
            records,
            environ={},
            clock=clock,
            sleep=clock.advance,
            job=spec,
        )
        (path,) = set(records.glob("*.json")) - seen
        record = RunRecord.model_validate_json(path.read_text())
        raw = records / f"{record.run_id}-agent/r0-steady.json"
        cpu = json.loads(raw.read_text())["cpu"]
        stable_readings(tmp_path / "policy", record, cpu)
        assert code == 0
    argv = ["report", str(records), "--policy", str(tmp_path / "policy")]
    report([*argv, *site(tmp_path)], tmp_path / "report")
    summary = json.loads((tmp_path / "report/summary.json").read_text())
    (row,) = summary["agent_scaling"]
    confounds = [lv["confound"] for lv in row["levels"]]
    found = [
        f["detail"].partition(": ")[2]
        for f in summary["findings"]
        if f["kind"] == "confounded sweep"
    ]
    if move == "no-move":
        assert (confounds, found) == ([None, None], [])
    else:
        assert (confounds, found) == ([None, MOVED], [f"at 2 {MOVED}{MOVED_HINT}"])


FACTS = frozenset({("EPYC", 64, "6.9")})
"""The `CLIENT_FACTS` of a sweep level's one node."""


def _repeats(
    *unproved: str | None,
    client: frozenset[tuple[Any, ...]] | None = FACTS,
    cpus: float = 64.0,
) -> list[ScalingRepeat]:
    """Three counted repeats at `cpus` CPUs a rank, each with the next of the
    `unproved` gaps in turn."""
    return [
        ScalingRepeat(
            45.0,
            30,
            0.9,
            True,
            cpus=(cpus,),
            client=client,
            unproved=unproved[i % len(unproved)],
        )
        for i in range(3)
    ]


def _gap(confound: str) -> str:
    return confound.partition(": ")[2]


@pytest.mark.parametrize(
    ("level_1", "level_2", "hints"),
    [
        (_repeats(None), _repeats(STABILITY), [HINT]),
        (_repeats(None), _repeats(_gap(MOVED)), [MOVED_HINT]),
        (
            _repeats(None),
            _repeats(_gap(WRITTEN), client=frozenset({("Xeon", 32, "6.9")})),
            [WRITTEN_HINT],
        ),
        (
            _repeats(None),
            _repeats(_gap(WRITTEN), _gap(CHANGED)),
            [WRITTEN_HINT, HINT],
        ),
        (_repeats(None), _repeats(_gap(UNRECORDED)), [WATCH_HINT]),
        (_repeats(None), _repeats(_gap(MOVES_UNRECORDED)), [WATCH_HINT]),
        (
            _repeats(None),
            _repeats(_gap(UNRECORDED), _gap(MOVES_UNRECORDED)),
            [WATCH_HINT],
        ),
        (_repeats(_gap(MOVED)), _repeats(None), [MOVED_HINT]),
        (_repeats(None), _repeats(None, cpus=32.0), []),
    ],
    ids=[
        "collector-gap",
        "moved",
        "written-beside-client-facts",
        "written-beside-a-collector-gap",
        "limit-writes-missing",
        "moves-missing",
        "both-records-missing",
        "level-1-moved",
        "no-allocation-gap",
    ],
)
def test_each_gap_of_a_level_takes_its_own_hint(
    level_1: list[ScalingRepeat], level_2: list[ScalingRepeat], hints: list[str]
) -> None:
    """A level's confound ends with the hint of each gap in it once, in order:
    the collector hint for a gap that a collector decides, and the rank's own
    hint for a move, a limit write, or a missing watch, whatever client
    facts follow the allocation's gaps."""
    hints_2 = scaling_confounds({1: level_1, 2: level_2})[2].hints
    assert ["; " + h for h in hints_2] == hints
