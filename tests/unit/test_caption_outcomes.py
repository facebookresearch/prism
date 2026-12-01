# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every page states what the records observed: a limit or cause sentence only
from a nonzero outcome count, a Numbers table for every figure that draws data,
no facet column without marks, client context beside each answer, and an
inconclusive check apart from a broken one."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from support.catalog_fixtures import (
    MIB,
    SECOND,
    check,
    data,
    rec,
    repeats,
    replicate,
    report,
    view_of,
)
from support.catalog_fixtures import board as board_repeats
from support.fake_dom import with_job_script
from support.hazards import LOCK, with_hazards
from support.node import needs_node
from support.records import T0, make_phase, make_record
from test_compare_page import compared
from test_compare_page import dom as compare_dom
from test_drawer import graphs, head, system
from test_graphs_page import (
    built_page,
    dom,
    drawn,
    graphs_view,
    side,
    text,
    walk,
)
from test_overview import AMD, facts_report, label_marks, row
from test_run_page import drawn as run_drawn
from test_run_page import explore, job_html

from prism_bench.cli import main
from prism_bench.dashboard.compare_page import render_compare
from prism_bench.dashboard.glossary import GLOSSARY
from prism_bench.dashboard.run_page import render_run
from prism_bench.errors import ErrorKind
from prism_bench.plan.model import NeighborSpec
from prism_bench.record import (
    ErrorInfo,
    HistogramRecord,
    IntervalRecord,
    Pass,
    PhaseHazards,
    RunRecord,
    SemanticsCheck,
    SideFile,
)
from prism_bench.scenarios import load_scenario
from prism_bench.summary import FINDINGS

CONTINUOUS = "poll interval 0 (continuous polling)"
LATE = "polls did not see the new state within the {} s timeout"
# The ladder row note of the five records, whose fewest ops are 16, under
# p99's floor of 100.
FLOOR = "p99 n/a · 16 ops"
P50S = tuple(30 * 10**9 - ms * 10**6 for ms in (25, 20, 15, 10, 3))
POLLS = (9, 9, 14, 14, 14)
LIMIT = re.compile(r"limit|timeout|ran to|because|could not|saturat", re.IGNORECASE)
COUNT = re.compile(r"^([1-9][\d,]*) of [\d,]+ ")


@needs_node
def test_outcome_share_names_placements_with_counts_above_trials(
    tmp_path: Path,
) -> None:
    records = [
        make_record(
            with_hazards(
                make_phase([(i, 10**9, 0, 100) for i in range(nodes)], name="lock"),
                PhaseHazards(
                    lock_wait=LOCK.model_copy(
                        update={"contenders": contenders, "starved": starved}
                    )
                ),
            ),
            scenario="coord.lock",
            run_id=f"lock-{nodes}",
        )
        for nodes, contenders, starved in [(2, 2, 1), (4, 32, 33), (8, 256, 257)]
    ]
    nodes, _ = drawn(
        built_page(tmp_path, a=records), "?view=bench&b=coord.lock", read_url=False
    )
    assert [
        text(n)
        for n in nodes
        if n["attrs"].get("class") == "note"
        and text(n).startswith(("No counts were recorded", "Outcome counts skipped"))
    ] == [
        (
            "Outcome counts skipped at 4r·4n (starved 33 exceeds 32 contenders), "
            "8r·8n (starved 257 exceeds 256 contenders)."
        )
    ]


def with_p50(r: RunRecord, p50: int) -> RunRecord:
    (phase,) = r.phases
    latency = phase.latency.model_copy(update={"p50_ns": p50})
    return r.model_copy(
        update={"phases": [phase.model_copy(update={"latency": latency})]}
    )


def visibility(
    params: dict[str, Any], late: dict[int, tuple[int, int]] | None = None
) -> list[RunRecord]:
    """The five records at `params`; `late[i]` gives record i's violations and
    timed-out polls."""
    late = late or {}
    return [
        with_p50(
            rec(
                "coord.visibility",
                "visibility",
                8,
                2,
                2,
                params=params,
                semantics=(
                    check("visible_within_timeout", True, n, *late.get(i, (0, 0))),
                ),
            ),
            p50,
        )
        for i, (p50, n) in enumerate(zip(P50S, POLLS, strict=True))
    ]


def board(**params: Any) -> list[RunRecord]:
    """Three swarm.board records at `params` too; the first has one poll that
    timed out before any read, which both close_to_open and
    visible_within_timeout count, beside 120 race reads with 3 torn ones."""
    out = []
    for i in range(3):
        t = 1 if i == 0 else 0
        sem = (
            check("close_to_open", False, 40, 0, t),
            check("visible_within_timeout", False, 40, t),
            check("atomic_replace", False, 120, 3),
        )
        r = rec(
            "swarm.board",
            "visibility",
            2,
            2,
            20,
            params={"poll_interval_ms": 100, "timeout_s": 10, **params},
            semantics=sem,
        )
        out.append(with_p50(r, 10**6))
    return out


def specs(view: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    for b in view["benchmarks"]:
        for p in b["parts"]:
            for d in (p["lead"], *p["support"]):
                yield b["name"], d["spec"]


def sentences(view: dict[str, Any]) -> list[str]:
    """Every footnote, caption, and catalog caption of the page's charts."""
    out = []
    for b in view["benchmarks"]:
        for p in b["parts"]:
            out += p["captions"] + p["footnotes"]
            for d in (p["lead"], *p["support"]):
                out += d["spec"].get("footnotes", []) + [d.get("caption") or ""]
    return [s for s in out if s]


@needs_node
@pytest.mark.parametrize("placements", [(2,), (2, 4)], ids=["dots", "scale"])
def test_tree_copy_caption_distinguishes_copy_and_link_methods(
    tmp_path: Path, placements: tuple[int, ...]
) -> None:
    out = report(
        tmp_path,
        a=[
            r
            for nodes in placements
            for r in repeats(
                3,
                "workflow.copy_tree",
                "copy",
                nodes,
                nodes,
                10,
                nbytes=5 * MIB,
                params={"method": "copy"},
            )
        ],
    )
    nodes, _ = drawn(out, "?view=bench&b=workflow.copy_tree", read_url=False)
    assert (
        "The rate counts the payload bytes of the copied files. "
        "With method reflink, or copy_file_range on a filesystem that shares blocks, "
        "the copy shares those bytes instead of moving them. With method hardlink, it counts no bytes."
        in [text(n) for n in nodes if n["attrs"].get("class") == "caption"]
    )
    assert (
        "Left out: A line through method names, a skipped method shown as zero, "
        "files/s inferred from p50, and logical GB/s shown as wire bandwidth."
        in [text(n) for n in nodes if n["tag"] == "p"]
    )


def ladder(view: dict[str, Any], benchmark: str) -> dict[str, Any]:
    """The first poll time ladder of `benchmark`, never its delay ladder."""
    (spec,) = [
        s
        for name, s in specs(view)
        if name == benchmark and s["type"] == "ladder" and s["x"]["metric"] == "latency"
    ][:1]
    return spec


def two_timeouts() -> list[RunRecord]:
    """Five records at timeout_s 1 with no late poll, and five at timeout_s 90
    whose every poll is late, with p50 90 s so the rows differ."""
    late = {i: (n, 0) for i, n in enumerate(POLLS)}
    slow = visibility({"timeout_s": 90, "duration_s": 30}, late)
    return visibility({"timeout_s": 1, "duration_s": 30}) + [
        with_p50(r, 90 * 10**9) for r in slow
    ]


@pytest.mark.parametrize(
    ("records", "refs", "notes", "rows"),
    [
        (
            visibility({"timeout_s": 90, "duration_s": 30}),
            ["timeout 90 s"],
            [CONTINUOUS],
            [("a", {}, FLOOR)],
        ),
        (
            visibility({"timeout_s": 30}),
            ["timeout 30 s"],
            [CONTINUOUS],
            [("a", {}, FLOOR)],
        ),
        (
            visibility({"timeout_s": 90, "duration_s": 30}, {2: (2, 0)}),
            ["timeout 90 s"],
            [CONTINUOUS],
            [("a", {}, f"{FLOOR} · 2 of 60 {LATE.format(90)}")],
        ),
        (
            visibility({"timeout_s": 90, "duration_s": 30}, {0: (0, 1)}),
            ["timeout 90 s"],
            [CONTINUOUS],
            [("a", {}, f"{FLOOR} · 1 of 60 {LATE.format(90)}")],
        ),
        (
            board(),
            ["poll interval 100 ms", "timeout 10 s"],
            [],
            [("a", {}, f"p99 n/a · 40 ops · 1 of 120 {LATE.format(10)}")],
        ),
        (
            board(duration_s=30),
            ["poll interval 100 ms", "timeout 10 s", "duration 30 s"],
            [],
            [("a", {}, f"p99 n/a · 40 ops · 1 of 120 {LATE.format(10)}")],
        ),
        (
            two_timeouts(),
            [],
            [CONTINUOUS],
            [
                ("a", {"timeout_s": "1"}, FLOOR),
                ("a", {"timeout_s": "90"}, f"{FLOOR} · 60 of 60 {LATE.format(90)}"),
            ],
        ),
    ],
    ids=[
        "near-duration",
        "near-timeout",
        "violations",
        "timed-out",
        "board",
        "board-duration",
        "two-timeouts",
    ],
)
def test_limit_notes_come_from_outcome_counts(
    tmp_path: Path,
    records: list[RunRecord],
    refs: list[str],
    notes: list[str],
    rows: list[tuple[str, dict[str, str], str]],
) -> None:
    """The reference lines stay drawn, but for the `duration_s` line of
    coord.visibility, whose polls run past it, and only a ladder row whose own
    cell has late polls of `visible_within_timeout` names the timeout, never
    from a p50 within 2% of `duration_s` or `timeout_s`, and never from another
    held value's cells. No sentence on the page names a limit or a cause
    without a nonzero count in front of it."""
    view = graphs_view(report(tmp_path, a=records))
    lead = ladder(view, records[0].scenario)
    assert [r["label"] for r in lead["refs"]] == refs
    assert lead["footnotes"] == notes
    assert [(r["label"], r["held"], r["note"]) for r in lead["rows"]] == rows
    parts = [part for r in lead["rows"] for part in r["note"].split(" · ")]
    for s in [*sentences(view), *parts]:
        if LIMIT.search(s) and s != CONTINUOUS:
            assert COUNT.match(s), s


def lead_table(nodes: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The rows of the numbers table under the Dossier lead, by column, each with
    its `note` rows joined by " | ", "" without one. A note row spans
    the table under the last of the rows that share its note, and a head is
    right-aligned when every cell under it, note rows aside, is."""
    (table, *_) = [n for n in nodes if n["attrs"].get("class") == "nums"]
    head, *trs = table["children"]
    heads = [text(c) for c in head["children"]]
    body = [tr for tr in trs if tr["attrs"].get("class") != "rownote"]
    assert [
        "num" in (c["attrs"].get("class") or "").split() for c in head["children"]
    ] == [
        bool(body)
        and all(tr["children"][i]["attrs"].get("class") == "num" for tr in body)
        for i in range(len(heads))
    ]
    rows: list[dict[str, str]] = []
    for tr in trs:
        cells = [text(c) for c in tr["children"]]
        if tr["attrs"].get("class") == "rownote":
            (cell,) = tr["children"]
            assert (cell["attrs"]["colspan"], cell["attrs"]["class"]) == (
                str(len(heads)),
                "wrap",
            )
            rows[-1]["note"] = " | ".join(filter(None, (rows[-1]["note"], text(cell))))
        else:
            rows.append({**dict(zip(heads, cells, strict=True)), "note": ""})
    return rows


@needs_node
def test_ladder_draws_only_its_rows_counts(tmp_path: Path) -> None:
    """The Dossier ladder opens at timeout_s 1, whose polls were never late,
    so no drawn text counts the late polls that only the timeout_s 90 rows have.
    The numbers table under it gives the drawn row's note, its p99 under the
    floor, in the p99 column, and no note row repeats it."""
    nodes, _ = drawn(
        report(tmp_path, a=two_timeouts()), "?view=bench&b=coord.visibility"
    )
    figs = [
        n for n in nodes if n["tag"] == "figure" and "Visibility poll time" in text(n)
    ]
    assert figs
    assert not [n for n in nodes if "new state within" in (n.get("text") or "")]
    assert [(f"p99 {r['p99']}", r["note"]) for r in lead_table(nodes)] == [(FLOOR, "")]


@needs_node
def test_numbers_table_shows_each_cells_witness(tmp_path: Path) -> None:
    """Under the coord.lock check matrix, each cell's witness note shows the
    first example of a promised violation, else of a promised timeout, else of
    an unpromised violation, else of an unpromised timeout, the order of the
    check matrix's verdict. So the 2r cell shows its first record's promised
    timeout over that record's unpromised violation, the 4r cell shows its
    later records' promised violation over its first record's promised timeout
    and the unpromised violation listed before it, the 8r cell shows its later
    records' unpromised violation over its first record's unpromised timeout,
    and the 16r cell, which saw neither, leaves it empty. Each check matrix
    cell shows the example its property's rows rank first in the same order,
    so the broken 4r fcntl_exclusion cell shows the violation, not the
    timeout listed before it. coord.append, whose
    records describe none, has no such note. The graphs page links the
    term."""

    def lock(ranks: int, *sems: tuple[SemanticsCheck, ...]) -> list[RunRecord]:
        return [rec("coord.lock", "lock", ranks, 2, 500, semantics=s) for s in sems]

    def seen(
        prop: str, promised: bool, violations: int, timed_out: int, text: str
    ) -> SemanticsCheck:
        c = check(prop, promised, 1000, violations, timed_out)
        return c.model_copy(update={"example": text})

    stalled = seen("append_atomic", True, 0, 1, "rank 1 timed out")
    first = seen("fcntl_exclusion", False, 2, 0, "rank 1 saw 41 after 40")
    timeout = seen("fcntl_exclusion", True, 0, 1, "rank 2 timed out")
    torn = seen("append_atomic", False, 1, 0, "torn")
    held = seen("fcntl_exclusion", True, 1, 0, "rank 3 saw 9 after 9")
    slow = seen("append_atomic", False, 0, 1, "rank 5 timed out")
    clean = (check("fcntl_exclusion", False, 1000),)
    append = (check("append_atomic", False, 400),)
    out = report(
        tmp_path,
        a=[
            *lock(2, (first, stalled), (first,), (first,)),
            *lock(4, (timeout,), (torn, held), (torn, held)),
            *lock(8, (slow,), (first,), (first,)),
            *lock(16, clean, clean, clean),
            *repeats(3, "coord.append", "append", 2, 2, 500, semantics=append),
        ],
    )
    nodes, _ = drawn(out, "?view=bench&b=coord.lock")
    assert [(r["scale"], r["note"]) for r in lead_table(nodes)] == [
        ("2r·2n", "witness: append_atomic: rank 1 timed out"),
        ("4r·2n", "witness: fcntl_exclusion: rank 3 saw 9 after 9"),
        ("8r·2n", "witness: fcntl_exclusion: rank 1 saw 41 after 40"),
        ("16r·2n", ""),
    ]
    (matrix,) = [
        s
        for name, s in specs(graphs_view(out))
        if name == "coord.lock" and s["type"] == "checks"
    ][:1]
    assert [
        (r["property"], c["place"], c["state"], c["example"])
        for r in matrix["rows"]
        for c in r["cells"]
    ] == [
        ("fcntl_exclusion", "2r·2n", "info", "rank 1 saw 41 after 40"),
        ("fcntl_exclusion", "4r·2n", "broken", "rank 3 saw 9 after 9"),
        ("fcntl_exclusion", "8r·2n", "info", "rank 1 saw 41 after 40"),
        ("fcntl_exclusion", "16r·2n", "held", None),
        ("append_atomic", "2r·2n", "inconclusive", "rank 1 timed out"),
        ("append_atomic", "4r·2n", "info", "torn"),
        ("append_atomic", "8r·2n", "info", "rank 5 timed out"),
    ]
    nodes, _ = drawn(out, "?view=bench&b=coord.append")
    assert [list(r)[-2:] for r in lead_table(nodes)] == [["caveats", "note"]]
    page = (out / "explorer" / "graphs.html").read_text()
    assert 'href="glossary.html#witness"' in page


def hist(counts: dict[int, int]) -> dict[str, Any]:
    return {
        "scheme": "log2-linear-32",
        "counts": {str(b): n for b, n in counts.items()},
    }


def polled(
    root: Path,
    records: list[RunRecord],
    stale: int,
    timeouts: int = 0,
    lower: int = 600,
    upper: int = 700,
) -> Path:
    """Report `records` whose polling ranks write 44 polls a record to their raw
    side files, `2 * stale` of them with a stale first try and `2 * timeouts`
    timed out, every other poll's delay upper bound in bucket `upper`, by
    default 700, 62,914,560 to 63,963,135 ns, and its lower bound in bucket
    `lower`, by default 600, 7,340,032 to 7,471,103 ns. The polling ranks are
    ranks 0 and 1 of a swarm.board record and the four partners, ranks 4 to 7,
    of an 8-rank coord.visibility record."""
    (root / "a").mkdir()
    ranks = (4, 5, 6, 7) if records[0].scenario == "coord.visibility" else (0, 1)
    share = len(ranks) // 2
    timeouts //= share
    seen = 44 // len(ranks) - timeouts
    doc = {
        "polls": 44 // len(ranks),
        "first_try_stale": stale // share,
        "stale_tries": stale // share,
        "timeouts": timeouts,
        "delay_upper": hist({upper: seen}),
        "delay_lower": hist({lower: seen}),
        "width": hist({700: seen}),
        "try": hist({600: seen}),
        "witness": {},
    }
    body = json.dumps(doc)
    digest = hashlib.sha256(body.encode()).hexdigest()
    sub = records[0].scenario.split(".")[0]
    for r in records:
        sides = []
        for rank in ranks:
            path = f"{r.run_id}-{sub}/r{rank}-visibility.json"
            (root / "a" / path).parent.mkdir(parents=True, exist_ok=True)
            (root / "a" / path).write_text(body)
            sides.append(SideFile(path=path, kind="raw", sha256=digest))
        r = r.model_copy(update={"side_files": sides})
        (root / "a" / f"{r.run_id}.json").write_text(r.model_dump_json())
    argv = ["report", "--run", f"a={root / 'a'}", "--out", str(root / "out")]
    assert main([*argv, "--json"]) == 0
    return root / "out"


FRESH = "saw the new state on the first try · delay p50 upper bound 64.0 ms"
NO_SAMPLE = (
    "saw nothing new by the timeout or saw it only on a try that started at or after "
    "it, so they give no delay sample"
)


def torn_board(prop: str = "close_to_open") -> list[RunRecord]:
    """The three board repeats, each with 3 of 44 checks of `prop` that found a
    torn read, which also ended its poll on the first try."""
    sem = [
        check(prop, True, 44, 3),
        check("visible_within_timeout", False, 44),
    ]
    return [r.model_copy(update={"semantics": sem}) for r in board_repeats(44)]


@needs_node
@pytest.mark.parametrize(
    ("records", "stale", "timeouts", "note", "tile"),
    [
        (
            board_repeats(44),
            0,
            0,
            (
                f"p99 n/a · 44 ops · 132 of 132 polls {FRESH} is the method's round "
                "plus one try"
            ),
            "ap50 1 ms",
        ),
        (
            board_repeats(44),
            1,
            0,
            (
                "p99 n/a · 44 ops · 6 of 132 polls missed the new state on the first "
                "try · delay p50 7.34 ms to 64.0 ms, the lower a bucket floor, low by "
                "at most 1/32, and the upper a bucket top, high by at most 1/32"
            ),
            "ap50 1 ms",
        ),
        (
            visibility({"poll": "scandir", "timeout_s": 90}),
            0,
            0,
            (
                f"{FLOOR} · 220 of 220 polls {FRESH} is the method's round plus one "
                "listing"
            ),
            "ap50 30 s",
        ),
        (
            visibility({"poll": "dir_mtime", "timeout_s": 90}),
            0,
            0,
            (
                f"{FLOOR} · 220 of 220 polls {FRESH} is the method's round plus one "
                "directory stat and one listing"
            ),
            "ap50 30 s",
        ),
        (
            visibility({"poll_interval_ms": 100, "timeout_s": 90}),
            0,
            0,
            (
                f"{FLOOR} · 220 of 220 polls {FRESH} is the method's round, the wait "
                "for the poll's first try, and one try"
            ),
            "ap50 30 s",
        ),
        (
            torn_board(),
            0,
            0,
            (
                "p99 n/a · 44 ops · 132 of 132 polls ended on the first try · delay "
                "p50 upper bound 64.0 ms is the method's round plus one try · 9 of "
                "132 close_to_open checks found a torn or wrong read"
            ),
            "ap50 1 ms",
        ),
        (
            torn_board("write_visible"),
            0,
            0,
            (
                "p99 n/a · 44 ops · 132 of 132 polls ended on the first try · delay "
                "p50 upper bound 64.0 ms is the method's round plus one try · 9 of "
                "132 write_visible checks, over the visibility polls and race reads, "
                "found a torn or wrong read"
            ),
            "ap50 1 ms",
        ),
        (
            visibility({"timeout_s": 90}),
            0,
            6,
            (
                f"{FLOOR} · 160 of 220 polls saw the new state on the first try "
                f"before the timeout · 60 of 220 polls {NO_SAMPLE} · no delay p90, "
                "p99, max, since their ranks fall among the timed-out polls · delay "
                "p50 upper bound 64.0 ms is the method's round plus one try"
            ),
            "ap50 30 s",
        ),
        (
            visibility({"timeout_s": 90}),
            0,
            12,
            (
                f"{FLOOR} · 100 of 220 polls saw the new state on the first try "
                f"before the timeout · 120 of 220 polls {NO_SAMPLE} · no delay p50, "
                "p90, p99, max, since their ranks fall among the timed-out polls"
            ),
            "ap50 30 s",
        ),
        (
            board_repeats(44),
            1,
            1,
            (
                "p99 n/a · 44 ops · 6 of 132 polls missed the new state on the first "
                f"try · 6 of 132 polls {NO_SAMPLE} · no delay p99, max, since their "
                "ranks fall among the timed-out polls · delay p50 7.34 ms to 64.0 ms, "
                "the lower a bucket floor, low by at most 1/32, and the upper a bucket "
                "top, high by at most 1/32"
            ),
            "ap50 1 ms",
        ),
    ],
    ids=[
        "first-try-fresh",
        "first-try-stale",
        "scandir",
        "dir-mtime",
        "poll-interval",
        "first-try-torn",
        "first-try-torn-held",
        "first-try-late",
        "first-try-late-p50-censored",
        "stale-and-late",
    ],
)
def test_visibility_ladder_counts_first_tries(
    tmp_path: Path,
    records: list[RunRecord],
    stale: int,
    timeouts: int,
    note: str,
    tile: str,
) -> None:
    """A visibility ladder reads poll time, not a delay. With no stale first
    try its row states the count and that the delay bound is the method's own
    cost; with stale first tries it gives the bracket, its lower end a bucket's
    floor and its upper end a bucket's top. Under `poll=scandir` a try is one listing, under `poll=dir_mtime` a
    first try that saw the change one directory stat and one listing, and under a
    coord.visibility `poll_interval_ms` the bound also holds the wait before the
    first try. A torn read also ends a poll on its first try, so beside a failed
    close_to_open check the row says the polls ended, not that they saw the new
    state, and a held writer's write_visible check, which also counts race reads,
    says so. A poll that saw nothing new by the timeout, or saw it only on a try
    that started at or after it, counts in the record's `timeouts`, so the row
    counts those polls and names the delay ranks they censor, and gives the p50
    bound only when the p50 is not censored. The numbers table under the lead holds the same note, the
    p99 under its floor in the p99 column and the rest in the note row, and the
    answer tile the poll time p50, the headline, with no note."""
    out = polled(tmp_path, records, stale, timeouts)
    name = records[0].scenario
    poll = ladder(graphs_view(out), name)
    assert poll["title"].startswith("Visibility poll time · ")
    assert [r["note"] for r in poll["rows"]] == [note]
    nodes, _ = drawn(out, f"?view=bench&b={name}")
    table_note = note
    if "close_to_open checks found" in note:
        table_note += " | witness: close_to_open: rank 1 saw 41 after 40"
    if "write_visible checks" in note:
        table_note += " | witness: write_visible: rank 1 saw 41 after 40"
    assert [f"p99 {r['p99']} · {r['note']}" for r in lead_table(nodes)] == [table_note]
    (answer,) = [n for n in side(nodes) if n["attrs"].get("class") == "answer"]
    assert text(answer).strip().startswith(tile)
    assert "polls" not in text(answer)


@needs_node
def test_board_sweep_keeps_each_cells_poll_notes(tmp_path: Path) -> None:
    """A two-placement board sweep has three repeats with six late polls each.
    The lead names each cell's late count and carries its observations through
    to the first statistic and the numbers table."""
    records = [
        r
        for ranks in (2, 4)
        for r in repeats(
            3,
            "swarm.board",
            "visibility",
            ranks,
            2,
            22,
            params={"boards": 1, "poll_interval_ms": 100, "timeout_s": 10},
            semantics=(check("visible_within_timeout", True, 44, 0, 6),),
        )
    ]
    doc = {
        "polls": 44,
        "first_try_stale": 0,
        "stale_tries": 0,
        "timeouts": 6,
        "delay_upper": hist({700: 38}),
        "delay_lower": hist({600: 38}),
        "width": hist({700: 38}),
        "try": hist({600: 38}),
        "witness": {},
    }
    empty = {
        **doc,
        **dict.fromkeys(("delay_upper", "delay_lower", "width", "try"), hist({})),
        "polls": 0,
        "timeouts": 0,
    }
    raws = {
        r.run_id: {"visibility": [None, doc, *([empty] * (r.ranks.world_size - 2))]}
        for r in records
    }
    out = built_page(tmp_path, None, raws, a=records)
    (card,) = [
        part
        for b in graphs_view(out)["benchmarks"]
        if b["name"] == "swarm.board"
        for part in b["parts"]
    ]
    lead = card["lead"]["spec"]
    tail = "did not see the new state within the 10 s timeout"
    assert [f for f in lead["footnotes"] if tail in f] == [
        f"18 of 132 polls of a at 2r·2n {tail}",
        f"18 of 132 polls of a at 4r·2n {tail}",
    ]
    note = (
        "18 of 132 polls did not see the new state within the 10 s timeout · "
        "114 of 132 polls saw the new state on the first try before the timeout · "
        "18 of 132 polls saw nothing new by the timeout or saw it only on a try that "
        "started at or after it, so they give no delay sample · no delay p90, p99, "
        "max, since their ranks fall among the timed-out polls · delay p50 upper "
        "bound 64.0 ms is the method's round plus one try"
    )
    assert [(s["stat"], [p["note"] for p in s["points"]]) for s in lead["series"]] == [
        ("p50", [note] * 2),
        ("p90", [None] * 2),
        ("max", [None] * 2),
    ]
    nodes, _ = drawn(out, "?view=bench&b=swarm.board", read_url=False)
    assert [(r["scale"], r["note"]) for r in lead_table(nodes)] == [
        ("2r·2n", note),
        ("4r·2n", note),
    ]


def test_poll_lower_bound_reads_its_bucket_floor(tmp_path: Path) -> None:
    """Seen polls whose delay bounds both fall in bucket 827, 989,855,744 to
    1,006,632,959 ns, give the lower bound the bucket's floor, so it never
    reads above the delay it bounds, and the upper bound the bucket's top, and
    the ladder note names which edge each end is."""
    out = polled(tmp_path, board_repeats(44), 1, lower=827, upper=827)
    cells = json.loads((out / "summary.json").read_text())["cells"]
    (cell,) = [c for c in cells if c["direction"] == "all"]
    assert (cell["delay_lower_p50_ns"], cell["delay_p50_ns"]) == (
        989_855_744,
        1_006_632_959,
    )
    (row,) = ladder(graphs_view(out), "swarm.board")["rows"]
    assert row["note"] == (
        "p99 n/a · 44 ops · 6 of 132 polls missed the new state on the first try"
        " · delay p50 990 ms to 1.01 s, the lower a bucket floor, low by at most"
        " 1/32, and the upper a bucket top, high by at most 1/32"
    )


def swarm(extra: bool) -> list[RunRecord]:
    """swarm.sqlite at 2 and 8 ranks, share=private with wal and share=file
    with delete, 3 repeats each; with `extra`, also share=private with delete,
    so share no longer moves with journal."""
    pairs = [("private", "wal"), ("file", "delete")] + [("private", "delete")] * extra
    return [
        r
        for ranks in (2, 8)
        for share, journal in pairs
        for r in repeats(
            3,
            "swarm.sqlite",
            "txn",
            ranks,
            2,
            500,
            duration_ns=SECOND,
            params={"share": share, "journal": journal},
        )
    ]


def facet_chart(view: dict[str, Any]) -> dict[str, Any]:
    (spec, *_) = [
        s
        for name, s in specs(view)
        if name == "swarm.sqlite" and (s.get("facets") or {}).get("param") == "journal"
    ]
    return spec


def file_delete_only() -> list[RunRecord]:
    """swarm.sqlite at 2 and 8 ranks with share=file and journal=delete only."""
    return [
        r
        for ranks in (2, 8)
        for r in repeats(
            3,
            "swarm.sqlite",
            "txn",
            ranks,
            2,
            500,
            duration_ns=SECOND,
            params={"share": "file", "journal": "delete"},
        )
    ]


@needs_node
@pytest.mark.parametrize(
    ("systems", "query", "held", "columns", "note"),
    [
        (
            {"a": swarm(False)},
            "",
            [],
            [("journal delete", 8), ("journal wal", 8)],
            None,
        ),
        (
            {"a": swarm(True)},
            "",
            [("share", "private", ["file", "private"])],
            [("journal delete", 8), ("journal wal", 8)],
            None,
        ),
        (
            {"a": file_delete_only(), "b": swarm(False)},
            "&hide=b",
            [],
            [("journal delete", 8)],
            "Not drawn: journal wal, no shown cell",
        ),
    ],
    ids=["moves", "control", "hidden-system"],
)
def test_no_facet_column_draws_empty(
    tmp_path: Path,
    systems: dict[str, list[RunRecord]],
    query: str,
    held: list[tuple[str, str, list[str]]],
    columns: list[tuple[str, int]],
    note: str | None,
) -> None:
    """A param that takes one value in each journal column stays free, and when
    it varies inside a column it stays held. A column with no series at the held
    value, or whose only series belong to a hidden system, is named, not drawn,
    so every drawn column has marks."""
    out = report(tmp_path, **systems)
    spec = facet_chart(graphs_view(out))
    assert [(h["param"], h["default"], h["values"]) for h in spec["held"]] == held
    nodes, _ = drawn(out, f"?view=bench&b=swarm.sqlite{query}")
    (lead, *_) = [n for n in nodes if n["attrs"].get("class") == "fig"]
    rows = [n for n in walk(lead) if n["attrs"].get("class") == "facets"]
    assert [len(row["children"]) for row in rows] == [1] * len(columns)
    got = [
        (
            next(text(h) for h in walk(col) if h["tag"] == "h5"),
            len([m for m in walk(col) if "data-pin" in m["attrs"]]),
        )
        for row in rows
        for col in row["children"]
        if col["attrs"].get("class") == "facet"
    ]
    assert got == columns
    for r in (n for n in nodes if n["attrs"].get("class") == "facets"):
        for col in (k for k in walk(r) if k["attrs"].get("class") == "facet"):
            assert [m for m in walk(col) if "data-pin" in m["attrs"]], text(col)
    notes = {text(n) for n in nodes if text(n).startswith("Not drawn: journal")}
    assert notes == ({note} if note else set())


def table_rows(fig: dict[str, Any]) -> list[list[str]]:
    (twin,) = [n for n in walk(fig) if n["tag"] == "details"]
    (table,) = [n for n in walk(twin) if n["tag"] == "table"]
    return [[text(c) for c in tr["children"]] for tr in table["children"]][1:]


def note_rows(fig: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Each note row of figure `fig`'s Numbers table, as its text, the columns its
    one cell spans, and that cell's class."""
    (twin,) = [n for n in walk(fig) if n["tag"] == "details"]
    (table,) = [n for n in walk(twin) if n["tag"] == "table"]
    return [
        (text(cell), cell["attrs"]["colspan"], cell["attrs"]["class"])
        for tr in table["children"]
        if tr["attrs"].get("class") == "rownote"
        for cell in tr["children"]
    ]


def draws(fig: dict[str, Any]) -> bool:
    return any(n["tag"] in ("polyline", "circle", "path", "use") for n in walk(fig))


@pytest.fixture(scope="module")
def drawer_page(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, dict[str, Any]]:
    return graphs(report(tmp_path_factory.mktemp("k2"), a=system(1), b=system(2)))


@needs_node
@pytest.mark.parametrize(
    ("pool", "cdf"),
    [
        (
            "",
            [
                ["a #1", "median repeat", "5.11 ms", "500", "100%"],
                ["b", "median repeat", "2.56 ms", "1,000", "100%"],
            ],
        ),
        (
            "&pool=1",
            [
                ["a #1", "pooled 3 repeats", "4.06 ms", "600", "40%"],
                ["a #1", "pooled 3 repeats", "5.11 ms", "1,100", "73.3%"],
                ["a #1", "pooled 3 repeats", "6.03 ms", "1,500", "100%"],
                ["b", "pooled 3 repeats", "2.03 ms", "1,200", "40%"],
                ["b", "pooled 3 repeats", "2.56 ms", "2,200", "73.3%"],
                ["b", "pooled 3 repeats", "3.01 ms", "3,000", "100%"],
            ],
        ),
    ],
    ids=["single", "pooled"],
)
def test_every_drawer_figure_has_its_numbers(
    drawer_page: tuple[str, dict[str, Any]], pool: str, cdf: list[list[str]]
) -> None:
    """Each drawer figure that draws data holds one Numbers table whose rows are
    its drawn points: the CDF steps of the shown cohort, which Pool switches with
    the lines, each interval, and each slow op. A figure that draws nothing has
    no table."""
    html, view = drawer_page
    pins = "&".join(
        f"pin={head(view, b, s)}"
        for b, s in (
            ("metadata.create", "a"),
            ("metadata.create", "b"),
            ("workflow.tar", "a"),
        )
    )
    nodes = list(walk(drawn_drawer(html, f"?drawer=open&{pins}{pool}")))
    figs = [n for n in nodes if n["tag"] == "figure"]
    assert len(figs) == 8
    for fig in figs:
        assert any(n["tag"] == "details" for n in walk(fig)) is draws(fig)
    create = [f for f in figs if draws(f)][:4]
    assert table_rows(create[0]) == cdf
    rate = table_rows(create[1])
    assert len(rate) == 24
    assert rate[0] == ["a #1", "0.1", "400 creates/s", "100 ms"]
    assert rate[12] == ["b", "0.1", "800 creates/s", "100 ms"]
    assert table_rows(create[3]) == [
        ["a #1", "0.3", "9 ms"],
        ["a #1", "0.8", "12 ms"],
        ["b", "0.3", "9 ms"],
        ["b", "0.8", "12 ms"],
    ]


@needs_node
def test_support_ladder_numbers_carry_row_notes(tmp_path: Path) -> None:
    """A support ladder's Numbers table follows the rows of each drawn row's
    marks with the note that drawn row ends with, here the p99 left under its
    floor, once, in a row of its own whose one cell spans the table's 7 columns
    and wraps as text."""
    out = report(
        tmp_path,
        a=repeats(
            3,
            "coord.claim",
            "claim",
            2,
            2,
            20,
            semantics=(check("rename_exclusive", True, 40),),
        ),
        b=repeats(
            3,
            "coord.claim",
            "claim",
            2,
            2,
            40,
            semantics=(check("rename_exclusive", True, 80),),
        ),
    )
    nodes, _ = drawn(out, "?view=bench&b=coord.claim")
    (fig,) = [n for n in nodes if n["tag"] == "figure" and "Claim latency" in text(n)]
    assert table_rows(fig) == [
        ["a", "2r·2n · p50", "50 ms", "50 ms", "50 ms", "3", ""],
        ["a", "2r·2n · p90", "50 ms", "50 ms", "50 ms", "3", ""],
        ["p99 n/a · 40 ops"],
        ["b", "2r·2n · p50", "25 ms", "25 ms", "25 ms", "3", ""],
        ["b", "2r·2n · p90", "25 ms", "25 ms", "25 ms", "3", ""],
        ["p99 n/a · 80 ops"],
    ]
    assert note_rows(fig) == [
        ("p99 n/a · 40 ops", "7", "wrap"),
        ("p99 n/a · 80 ops", "7", "wrap"),
    ]


def drawn_drawer(html: str, search: str) -> dict[str, Any]:
    node: dict[str, Any] = dom(html, search, "drawer")
    return node


@needs_node
def test_run_timeline_has_numbers() -> None:
    """The job page's timeline has one row per interval, `n/a` where a rate chart
    draws no partial interval."""
    iv = IntervalRecord(
        width_ns=10**8,
        ops=[2295, 705],
        bytes=[2_295_000, 705_000],
        errors={"EIO": [0, 3]},
        latency_p50_ns=[40_000, 41_000],
        latency_p99_ns=[90_000, 95_000],
    )
    phase = make_phase([(0, 127_910_761, sum(iv.bytes), sum(iv.ops))])
    html = job_html(explore(make_record(phase.model_copy(update={"intervals": iv}))))
    box = run_drawn(html, "timeline-charts", "")
    (twin, *_) = [k for k in box["children"] if k["tag"] == "details"]
    rows = table_rows(twin)
    assert [r[0] for r in rows] == ["100 ms", "128 ms"]
    assert rows[1][1:] == ["n/a", "n/a", "41 µs", "95 µs", "3"]
    assert rows[0][3:] == ["40 µs", "90 µs", "0"]


STEPS = {1: {359: 1000, 378: 1000, 398: 1000}, 2: {391: 1000, 410: 1000, 430: 1000}}
"""Two 3-step CDFs of 3,000 ops under `log2-linear-32`, 1,000 ops at each of 40,
60, and 95 µs for scale 1, in buckets whose tops are 40,959, 60,415, and 96,255 ns,
and at twice those latencies for scale 2, tops 81,919, 120,831, and 192,511 ns."""


def stepped(run_id: str, hour: int, scale: int) -> RunRecord:
    """A `data.write` record of 3,000 ops on one rank whose histogram is
    `STEPS[scale]`."""
    start = T0 + timedelta(hours=hour)
    phase = make_phase([(0, 127_910_761, 3_000_000, 3000)], started_at=start)
    histogram = HistogramRecord(scheme="log2-linear-32", counts=STEPS[scale])
    latency = phase.latency.model_copy(update={"histogram": histogram})
    phase = phase.model_copy(update={"latency": latency})
    return make_record(phase, run_id=run_id, started_at=start)


@needs_node
def test_cdf_numbers_give_every_step() -> None:
    """The Numbers table of the run page's CDF and of the compare page's CDF gives
    each drawn step's latency bound, cumulative ops, and share, per line, so a
    reader can check every point the chart draws."""
    a, b = stepped("a0", 0, 1), stepped("b0", 1, 2)
    html = render_run([explore(a)])
    assert table_rows(run_drawn(html, "cdf-chart", "")) == [
        ["all", "41 µs", "1,000", "33.3%"],
        ["all", "60.4 µs", "2,000", "66.7%"],
        ["all", "96.3 µs", "3,000", "100%"],
    ]
    page = render_compare(*compared(a=[a], b=[b]))
    assert table_rows(compare_dom(page, "?runs=a,b", "cdf-chart")) == [
        ["a", "41 µs", "1,000", "33.3%"],
        ["a", "60.4 µs", "2,000", "66.7%"],
        ["a", "96.3 µs", "3,000", "100%"],
        ["b", "81.9 µs", "1,000", "33.3%"],
        ["b", "121 µs", "2,000", "66.7%"],
        ["b", "193 µs", "3,000", "100%"],
    ]


@needs_node
@pytest.mark.parametrize("b_repeats", [3, 2], ids=["solid", "hollow"])
def test_each_answer_links_its_client_facts(tmp_path: Path, b_repeats: int) -> None:
    """With CPU model, CPU count, and kernel differing, the Dossier header,
    every answer tile, and the pair phrase name them, whether
    both sides are solid or b's 2 repeats make it hollow. Each tile's facts
    link opens the job page of the record and phase the drawer draws, whose
    node facts it then shows."""
    changed = {i: {**AMD, "kernel": "7.0.0"} for i in range(2)}
    out = facts_report(tmp_path, {"b": changed}, b_repeats)
    facts = ["node_facts.cpu_model", "node_facts.cpus", "node_facts.kernel"]
    v = view_of(row(out, "metadata.create"), "a", "b")
    assert v is not None
    assert v["confounds"] == facts
    page = (out / "explorer" / "graphs.html").read_text()
    assert label_marks(walk(dom(page, "?pick=metadata.create", "overview"))) == [
        ("≠", "confounded: node_facts.cpu_model, node_facts.cpus, node_facts.kernel")
    ]
    words = "CPU model, CPU count, kernel"
    nodes, _ = drawn(out, "?view=bench&b=metadata.create")
    chips = [text(n) for n in nodes if n["attrs"].get("class") == "chip confounds"]
    assert chips[0].startswith(f"≠ {words} differ · ")
    panel = side(nodes)
    ratio = [text(n) for n in panel if n["attrs"].get("class") == "note ratio"]
    assert ratio == [f"a 2× higher than b · {words} differ too"]
    tiles = [n for n in panel if n["attrs"].get("class") == "answer"]
    assert len(tiles) == 2
    for tile in tiles:
        (link,) = [n for n in walk(tile) if n["attrs"].get("class") == "facts"]
        assert f"≠ {words} differ" in text(tile)
        url = urlsplit(link["attrs"]["href"])
        assert url.path == "job.html" and url.fragment == "nodes-view"
        q = parse_qs(url.query)
        rid = q["rid"][0]
        page = exported_job(out / "explorer", rid)
        assert text(run_drawn(page, "sub", f"?{url.query}")) == rid
        assert "Kernel" in text(run_drawn(page, "nodes-view", f"?{url.query}"))


def two_sizes(hour: int, slow_ms: int) -> RunRecord:
    """data.read on 2 ranks of 2 nodes whose phase 0 reads 10 files of 64 KiB a
    rank in 100 ms and phase 1 10 files of 64 MiB a rank in `slow_ms` ms, as one
    record reads every `file_size` of its params."""
    start = T0 + timedelta(hours=hour)
    phases = [
        make_phase(
            [(node, ms * 10**6, 10 * size, 10) for node in range(2)],
            name=f"read-{size}",
            started_at=start + timedelta(seconds=i),
        )
        for i, (size, ms) in enumerate(((64 * 1024, 100), (64 * MIB, slow_ms)))
    ]
    record = make_record(
        *phases,
        scenario="data.read",
        params={"file_size": [64 * 1024, 64 * MIB], "io_mode": "direct"},
        started_at=start,
    )
    return record.model_copy(update={"workload": load_scenario("data.read").workload})


@needs_node
def test_facts_link_opens_the_job_behind_the_cells_value(tmp_path: Path) -> None:
    """Each record holds a 64 KiB and a 64 MiB phase. The 64 MiB cell's value is
    the lower median of its repeats' throughputs, that of the job that read
    in 800 ms, so its facts link names phase 1 of that job, and its run link
    focuses the 64 MiB point. Nodes shows the job's node facts table."""
    _, view = graphs(report(tmp_path, a=[two_sizes(0, 500), two_sizes(1, 800)]))
    (link,) = [
        t["facts"] for k, t in view["pins"].items() if k.endswith(":read-67108864")
    ]
    url = urlsplit(link)
    rid = "data.read-20261001T130000Z-00000000"
    assert parse_qs(url.query) == {"rid": [rid], "ph": ["1"]}
    explorer = tmp_path / "out" / "explorer"
    page = exported_job(explorer, rid)
    search = f"?{url.query}#{url.fragment}"
    assert text(run_drawn(page, "sub", search)) == rid
    assert "Kernel" in text(run_drawn(page, "nodes-view", search))
    (label,) = run_drawn(page, "phases", search)["children"]
    (select,) = label["children"]
    assert [p["text"] for p in select["children"]] == [
        "read · file_size 64 KiB",
        "read · file_size 64 MiB",
    ]
    link = run_drawn(page, "run-link", search)["attrs"]["href"]
    focus = run_drawn(
        (explorer / "run.html").read_text(), "focus", f"?{urlsplit(link).query}"
    )
    assert focus["children"][0]["text"] == (
        "Focused point: file_size 64 MiB. Click a mark or a row of the cell table "
        "to focus another."
    )


def exported_job(explorer: Path, rid: str) -> str:
    return with_job_script(
        (explorer / "job.html").read_text(),
        rid,
        (explorer / "jobs" / f"{rid}.js").read_text(),
    )


def test_hollow_cells_join_no_clean_set(tmp_path: Path) -> None:
    """The hollow cell of a, the first run, links b and c only through itself,
    so b beside c ranks nothing. A confound link of a hollow cell names a
    difference and leaves the pair outside the clean set."""
    out = report(
        tmp_path,
        a=repeats(2, "metadata.create", "create", 2, 2, 500),
        b=repeats(3, "metadata.create", "create", 2, 2, 400),
        c=repeats(3, "metadata.create", "create", 2, 2, 300),
    )
    r = row(replicate(out), "metadata.create")
    views = {k: view_of(r, *k.split("|")) or {} for k in ("b|c", "a|b|c")}
    got = {k: v["members"] for k, v in views.items()}
    assert got == {"b|c": [], "a|b|c": []}


def lock(violations: int, timed_out: int, promised: bool = True) -> list[RunRecord]:
    """Three coord.lock repeats at 2r·2n, each with one fcntl_exclusion check of
    1,000 events."""
    sem = (check("fcntl_exclusion", promised, 1000, violations, timed_out),)
    return repeats(3, "coord.lock", "lock", 2, 2, 100, semantics=sem)


def retried_lock() -> list[RunRecord]:
    """`lock(0, 0)` with job ids, where job j0's first attempt failed with 1
    promised fcntl_exclusion violation in 1,000 events before the passing
    attempt that `prism remote submit --retry failed` ran, which supersedes it."""
    sem = (check("fcntl_exclusion", True, 1000, 1),)
    first = rec("coord.lock", "lock", 2, 2, 100, semantics=sem)
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="violated", rank=0)
    first = first.model_copy(
        update={"job_id": "j0", "status": "failed", "error": error}
    )
    passed = [
        r.model_copy(update={"job_id": f"j{i}"}) for i, r in enumerate(lock(0, 0))
    ]
    return [first, *passed]


BADGE = re.compile(r'class="badge (\w+)"[^>]*>([^<]+)<')
INCONCLUSIVE = (
    "Promise inconclusive: fcntl_exclusion in coord.lock on a at 2r·2n, 12 of "
    "3,000 checks timed out; the property was not observed to break"
)


@needs_node
@pytest.mark.parametrize(
    ("systems", "cells", "band", "claim", "kinds"),
    [
        (
            {"a": lock(0, 4), "b": lock(0, 0)},
            {
                "a": ("!", "12 / 3k ! timed out", True),
                "b": ("✓", "0 / 3k ✓", False),
            },
            INCONCLUSIVE,
            (
                "Promise inconclusive: fcntl_exclusion on a, checks timed out with no "
                "violation"
            ),
            [
                (
                    "promise inconclusive",
                    "1 promised property timed out with no violation on a",
                )
            ],
        ),
        (
            {"a": lock(0, 4), "b": lock(2, 0)},
            {
                "a": ("!", "12 / 3k ! timed out", True),
                "b": ("✕", "6 / 3k ✕", True),
            },
            "Promise broken: fcntl_exclusion in coord.lock on b at 2r·2n, 6 of 3,000",
            "Promise broken: fcntl_exclusion on b",
            [
                ("promise broken", "1 promised property broke on b"),
                (
                    "promise inconclusive",
                    "1 promised property timed out with no violation on a",
                ),
            ],
        ),
        (
            {"a": lock(1, 4)},
            {"a": ("✕", "3 / 3k ✕ · 12 timed out", True)},
            (
                "Promise broken: fcntl_exclusion in coord.lock on a at 2r·2n, 3 of "
                "3,000, 12 timed out"
            ),
            "Promise broken: fcntl_exclusion on a",
            [("promise broken", "1 promised property broke on a")],
        ),
        (
            {"a": retried_lock()},
            {"a": ("✕", "1 / 4k ✕", True)},
            "Promise broken: fcntl_exclusion in coord.lock on a at 2r·2n, 1 of 4,000",
            "Promise broken: fcntl_exclusion on a",
            [("promise broken", "1 promised property broke on a")],
        ),
    ],
    ids=["inconclusive", "beside-broken", "both", "superseded-attempt"],
)
def test_inconclusive_and_broken_render_apart(
    tmp_path: Path,
    systems: dict[str, list[RunRecord]],
    cells: dict[str, tuple[str, str, bool]],
    band: str,
    claim: str,
    kinds: list[tuple[str, str]],
) -> None:
    """A promised check with timeouts and no violation reads `!`, `timed out`,
    and inconclusive in its cell, the verdict band, the Board and Dossier
    claims, the findings, and the evidence page, never broken; one with a
    violation reads `✕` and broken, and the rail takes the worst. Both fail the
    promises gate. A violation in an attempt that a passing retry of its job
    superseded reads broken on every page, as the gate and the findings count
    it."""
    out = report(tmp_path, **systems)
    got = {
        c["system"]: (c["check"]["glyph"], c["check"]["text"], c["critical"])
        for c in row(out, "coord.lock")["cells"]
    }
    assert got == cells
    ov = graphs_view(out)["overview"]
    assert ov["verdicts"]["2r·2n"]["sentence"] == band
    worst = "✕" if any(g == "✕" for g, _, _ in cells.values()) else "!"
    for search in ("?view=bench&b=coord.lock", "?view=board"):
        nodes, _ = drawn(out, search)
        own = [n.get("text") or "" for n in nodes]
        claims = {t for t in own if t.startswith("Promise ")}
        assert claims == {claim}
        page = (out / "explorer" / "graphs.html").read_text()
        (item,) = [
            n
            for n in walk(dom(page, search, "rail"))
            if n["attrs"].get("data-name") == "coord.lock"
        ]
        glyphs = [text(k) for k in walk(item) if k["attrs"].get("class") == "glyph"]
        assert glyphs == [worst]
    summary = json.loads((out / "summary.json").read_text())
    found = [(f["kind"], f["title"]) for f in summary["findings"]]
    assert [f for f in found if f[0].startswith("promise")] == kinds
    evidence = (out / "evidence.html").read_text()
    inconclusive = [k for k, _ in kinds if k == "promise inconclusive"]
    assert ("neither that it held nor that it broke" in evidence) == bool(inconclusive)
    broken = any(k == "promise broken" for k, _ in kinds)
    assert ("promised property broke" in evidence) == broken


def test_one_glyph_per_check_state_on_both_pages(tmp_path: Path) -> None:
    """One corpus with a promised timeout, an unpromised violation, a promised
    violation, and an unpromised timeout: each system's scoreboard glyph leads
    its evidence page badge, so a glyph means one state on every page."""
    out = report(
        tmp_path,
        a=lock(0, 4),
        b=lock(2, 0, promised=False),
        c=lock(2, 0),
        d=lock(0, 4, promised=False),
    )
    graphs = {c["system"]: c["check"]["glyph"] for c in row(out, "coord.lock")["cells"]}
    evidence = (out / "evidence.html").read_text()
    start = evidence.index('id="posix"')
    section = evidence[start : evidence.index("</table>", start)]
    badges = [b for b in BADGE.findall(section) if "not checked" not in b[1]]
    assert badges == [
        ("crit", "! timed out, promised"),
        ("warn", "ⓘ violated, not promised"),
        ("crit", "✕ violated, promised"),
        ("warn", "ⓘ timed out, not promised"),
    ]
    assert graphs == {"a": "!", "b": "ⓘ", "c": "✕", "d": "ⓘ"}
    assert [w[0] for _, w in badges] == [graphs[s] for s in "abcd"]


def stat_marks(
    view: dict[str, Any],
) -> tuple[set[tuple[bool, tuple[str, ...]]], set[str]]:
    """The (hollow, caveats) of every metadata.stat mark, and every string of
    its benchmark's view."""
    marks, strings = set(), set()

    def visit(o: Any) -> None:
        if isinstance(o, dict):
            if "hollow" in o and "caveats" in o:
                marks.add((o["hollow"], tuple(o["caveats"])))
            for v in o.values():
                visit(v)
        elif isinstance(o, list):
            for v in o:
                visit(v)
        elif isinstance(o, str):
            strings.add(o)

    visit([b for b in view["benchmarks"] if b["name"] == "metadata.stat"])
    return marks, strings


CROSS = "ranks stat files another node created"
STAT_PEER = 1


def stat_runs(places: list[tuple[int, int]], peer: int) -> list[RunRecord]:
    """Three metadata.stat repeats at each (ranks, nodes) with `stat_peer`."""
    params = {"stat_peer": peer, "hot": False, "layout": "per_rank"}
    return [
        r
        for ranks, nodes in places
        for r in repeats(3, "metadata.stat", "stat", ranks, nodes, 500, params=params)
    ]


def stat_victims() -> list[RunRecord]:
    """Three neighbor jobs of 8 ranks on 2 nodes under `same_nodes`: job ranks 0,
    1, 4, and 5 run metadata.stat with `stat_peer` 1, as group ranks 0 to 3, in
    a quiet_pre and a contended pass, and the other four run data.write."""
    out = []
    for r in stat_runs([(8, 2)], STAT_PEER):
        (phase,) = r.phases
        shares = sorted(phase.per_rank, key=lambda k: k.rank in (0, 1, 4, 5))
        roles = [
            ("write-1048576", "neighbor", shares[:4], None),
            ("stat", "victim", shares[4:], "quiet_pre"),
            ("stat", "victim", shares[4:], "contended"),
        ]
        phases = [
            phase.model_copy(
                update={
                    "name": name,
                    "per_rank": k,
                    "world_size": 4,
                    "role": role,
                    "pass_": pass_,
                }
            )
            for name, role, k, pass_ in roles
        ]
        spec = NeighborSpec(ranks=4, scenario="data.write", placement="same_nodes")
        out.append(r.model_copy(update={"phases": phases, "neighbor": spec}))
    return out


def stat_two_targets() -> list[RunRecord]:
    """Three metadata.stat repeats of 8 ranks on 2 nodes on a list of two
    targets, one a node, so each target's group of 4 sits on one node."""
    out = []
    for r in stat_runs([(8, 2)], STAT_PEER):
        (phase,) = r.phases
        shares = [k.model_copy(update={"target": k.node}) for k in phase.per_rank]
        paths = ["/mnt/a", "/mnt/b"]
        targets = [
            r.target.model_copy(update={"path": p, "path_template": p}) for p in paths
        ]
        out.append(
            r.model_copy(
                update={
                    "phases": [phase.model_copy(update={"per_rank": shares})],
                    "targets": targets,
                    "target_list": paths,
                }
            )
        )
    return out


@pytest.mark.parametrize(
    ("records", "marks", "caption"),
    [
        (stat_runs([(8, 2)], 4), {(False, ())}, None),
        (stat_runs([(8, 2)], 1), {(True, (f"2 of 8 {CROSS}",))}, None),
        (stat_runs([(4, 1)], 1), {(True, (f"0 of 4 {CROSS}",))}, None),
        (stat_runs([(12, 2)], 4), {(True, (f"8 of 12 {CROSS}",))}, None),
        (
            stat_runs([(8, 2), (16, 4)], 1),
            {(True, (f"2 of 8 {CROSS}",)), (True, (f"4 of 16 {CROSS}",))},
            (
                "Hollow marks, ranks that stat files another node created: 2 of 8 at "
                "8r·2n, 4 of 16 at 16r·4n"
            ),
        ),
        (stat_runs([(8, 2), (16, 4)], 4), {(False, ())}, None),
        (stat_victims(), {(True, (f"2 of 4 {CROSS}",))}, None),
        (stat_two_targets(), {(True, (f"0 of 8 {CROSS}",))}, None),
    ],
    ids=[
        "peer-equals-ranks-per-node",
        "8r2n",
        "one-node",
        "most-cross-node",
        "scale",
        "scale-solid",
        "same-nodes-victims",
        "two-targets",
    ],
)
def test_stat_peer_marks_count_cross_node_ranks(
    tmp_path: Path,
    records: list[RunRecord],
    marks: set[tuple[bool, tuple[str, ...]]],
    caption: str | None,
) -> None:
    """A metadata.stat peer point counts, from the rank rows' nodes, the ranks
    that stat files another node created, and is hollow only when some rank
    stats its own node's files; a scale chart's caption gives each count. The
    count follows the scenario's numbering inside each group of one role and
    one target, so a neighbor job's victims, which hold job ranks 0, 1, 4, and
    5, and a target list each report. No text names a cache that no record
    measured."""
    got, strings = stat_marks(graphs_view(report(tmp_path, a=records)))
    assert got == marks
    assert {c for c in strings if c.startswith("Hollow marks")} == (
        {caption} if caption else set()
    )
    assert not [c for c in strings if "mostly client cache" in c]


CAUSE_WORDS = re.compile(
    r"means the storage (cannot|bandwidth)|cannot keep up|could not keep up|"
    r"limits the load|points to a metadata server|which shows (clients|slow)|"
    r"include its load|not caused by|result about the storage|storage can serve|"
    r"moved too much|storage itself changed|"
    r"did not overlap as the phase assumes, so|shorter than the transfer, so|"
    r"because the filesystem was nearly full|own load changed|not a storage limit|"
    r"interpreter as much as"
)
REPO = Path(__file__).parents[2]
PROSE = [
    *sorted((REPO / "src/prism_bench/scenarios/docs").glob("*.md")),
    *sorted((REPO / "docs").glob("*.md")),
    REPO / "AGENTS.md",
    REPO / "README.md",
    *sorted((REPO / ".agents/skills").glob("*/SKILL.md")),
]


def test_no_doc_names_a_cause_no_record_measured() -> None:
    """No benchmark page, doc, or skill reads a cause off a scaling or tail
    shape, a missed rate, a busy client, a byte deficit, a spread of ratios,
    a df reading beside an error, or a baseline drift."""
    hits = [
        f"{page.relative_to(REPO)}: {line}"
        for page in PROSE
        for line in page.read_text().splitlines()
        if CAUSE_WORDS.search(line)
    ]
    assert hits == []


def test_findings_state_outcomes_on_every_page(tmp_path: Path) -> None:
    """A busy client's finding says what the idle window saw and that its
    effect was not measured, on the evidence page and in summary.json, as the
    glossary does; no finding consequence or glossary entry names a cause that
    no record measured."""
    recs = data(1)
    recs[0] = recs[0].model_copy(update={"client_idle": False})
    out = report(tmp_path, a=recs)
    busy = (
        "Another process used the target during the 1 s idle window before the "
        "run. Its effect on these numbers was not measured."
    )
    summary = json.loads((out / "summary.json").read_text())
    found = [f for f in summary["findings"] if f["kind"] == "client not idle"]
    assert [f["consequence"] for f in found] == [busy]
    evidence = (out / "evidence.html").read_text()
    assert busy in evidence
    assert not CAUSE_WORDS.search(evidence)
    words = [c for *_, c in FINDINGS.values()] + list(GLOSSARY.values())
    assert [w for w in words if CAUSE_WORDS.search(w)] == []


def read_beside_writes(nodes: int) -> list[RunRecord]:
    """Three neighbor jobs with two reader ranks per node and two writers
    sharing the nodes. Each reader reads 64 MiB in both passes. The slower
    reader on each node takes 2 s in the quiet pass and 4 s in the contended pass."""
    size = 64 * 2**20
    readers = 2 * nodes
    passes: tuple[tuple[Pass, int], ...] = (("quiet_pre", 2), ("contended", 4))
    out = []
    for r in repeats(3, "data.read", f"read-{size}", readers, nodes, 1, nbytes=size):
        (phase,) = r.phases
        victim = [
            make_phase(
                [
                    (rank // 2, SECOND * (slow if rank % 2 else 1), size, 1)
                    for rank in range(readers)
                ],
                name=phase.name,
                role="victim",
                pass_=p,
                started_at=phase.started_at,
            )
            for p, slow in passes
        ]
        rival = make_phase(
            [(rank % nodes, SECOND, size, 1) for rank in range(2)],
            first_rank=readers,
            name=f"write-{size}",
            role="neighbor",
            started_at=phase.started_at,
        )
        job = make_record(
            *victim,
            rival,
            scenario="data.read",
            run_id=r.run_id,
            started_at=r.started_at,
        )
        out.append(
            job.model_copy(
                update={
                    "neighbor": NeighborSpec(
                        ranks=2, scenario="data.write", placement="same_nodes"
                    )
                }
            )
        )
    return out


def test_rank_spread_counts_only_its_victim_pass(tmp_path: Path) -> None:
    """At both placements, half the readers read 64 MiB in 1 s. The other half
    set the lower median rate, 32 MiB/s in quiet_pre and 16 MiB/s in contended.
    The slowest ratios are both 1 and the fastest are 2 and 4. Pooling the
    passes would give 32 MiB/s as the median and ratios of 0.5 and 2.
    """
    view = graphs_view(
        report(tmp_path, a=read_beside_writes(1) + read_beside_writes(2))
    )
    scale = [
        spec
        for name, spec in specs(view)
        if name == "data.read" and spec.get("panel") == "spread"
    ]
    assert {s["part"] for s in scale if s["y"]["metric"] == "throughput_bps"} == {
        "read victim quiet_pre",
        "read victim contended",
    }
    spread = {s["part"]: s for s in scale if s["y"]["metric"] == "rank_spread"}
    assert {
        part: {
            line["stat"]: [(p["nodes"], p["median"]) for p in line["points"]]
            for line in s["series"]
        }
        for part, s in spread.items()
    } == {
        "read victim quiet_pre": {
            "slowest rank": [(1, 1.0), (2, 1.0)],
            "fastest rank": [(1, 2.0), (2, 2.0)],
        },
        "read victim contended": {
            "slowest rank": [(1, 1.0), (2, 1.0)],
            "fastest rank": [(1, 4.0), (2, 4.0)],
        },
    }
    assert {
        part: s["series"][0]["points"][0]["note"] for part, s in spread.items()
    } == {
        "read victim quiet_pre": (
            "repeat 1 of 3, rank 1 on h0 at 1×, straggler_ratio 2 (duration ratio)"
        ),
        "read victim contended": (
            "repeat 1 of 3, rank 1 on h0 at 1×, straggler_ratio 4 (duration ratio)"
        ),
    }


def test_failed_runs_promised_violation_keeps_its_matrix_cell(tmp_path: Path) -> None:
    """lustre's only swarm.board record failed with 30 of 500,000 promised
    atomic_replace violations, so no cell holds it, yet its matrix column at
    2r·2n reads broken 30 / 500,000 in its one run, and the coverage counts
    lustre."""
    params = {"poll_interval_ms": 100, "timeout_s": 10}
    held = (check("atomic_replace", True, 1000),)
    nfs = repeats(
        3, "swarm.board", "visibility", 2, 2, 20, params=params, semantics=held
    )
    broke = (check("atomic_replace", True, 500_000, 30),)
    bad = rec("swarm.board", "visibility", 2, 2, 20, params=params, semantics=broke)
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="torn", rank=0)
    bad = bad.model_copy(update={"status": "failed", "error": error})
    view = graphs_view(report(tmp_path, nfs=nfs, lustre=[bad]))
    (matrix,) = [
        s for name, s in specs(view) if name == "swarm.board" and s["type"] == "checks"
    ][:1]
    got = {
        (row["property"], c["system"], c["place"]): (
            c["state"],
            c["violations"],
            c["checked"],
            c["event_runs"],
            c["runs"],
            c["superseded_runs"],
        )
        for row in matrix["rows"]
        for c in row["cells"]
    }
    assert got == {
        ("atomic_replace", "nfs", "2r·2n"): ("held", 0, 3000, 0, 3, 0),
        ("atomic_replace", "lustre", "2r·2n"): ("broken", 30, 500_000, 1, 1, 0),
    }
    assert matrix["coverage"]["have"] == ["nfs", "lustre"]


def test_matrix_cell_gives_misses_by_call(tmp_path: Path) -> None:
    """lustre's swarm.board check counts its readers' calls, so its matrix cell
    carries each syscall's misses over that syscall's calls, which the page shows
    in place of violations over checked, and nfs's check, which counts no calls,
    carries none."""
    params = {"poll_interval_ms": 100, "timeout_s": 10}
    held = (check("atomic_replace", True, 1000),)
    nfs = repeats(
        1, "swarm.board", "visibility", 2, 2, 20, params=params, semantics=held
    )
    counted = check("atomic_replace", True, 7_004_750, 4_750).model_copy(
        update={
            "calls": {"stat": 47_500_000, "open": 7_000_000, "read": 7_000_000},
            "misses": {"stat ENOENT": 4_750, "open ENOENT": 0, "read ENOENT": 0},
        }
    )
    bad = rec(
        "swarm.board", "visibility", 2, 2, 20, params=params, semantics=(counted,)
    )
    view = graphs_view(report(tmp_path, nfs=nfs, lustre=[bad]))
    (matrix,) = [
        s for name, s in specs(view) if name == "swarm.board" and s["type"] == "checks"
    ][:1]
    got = {c["system"]: c["misses"] for row in matrix["rows"] for c in row["cells"]}
    assert got == {
        "nfs": None,
        "lustre": "stat ENOENT 4,750 in 47,500,000 calls (100 per 1M); open ENOENT "
        "0 in 7,000,000 calls; read ENOENT 0 in 7,000,000 calls",
    }


def test_counted_and_plain_checks_split_alike_on_every_surface(
    tmp_path: Path,
) -> None:
    """lustre's atomic_replace has one swarm.board check that counts its
    readers' calls, 4,750 stats that found no board, and one that counts none,
    2 violations in 5,000 checks. Every surface splits them alike: the plain
    check's violations over its checks, then each syscall's misses over that
    syscall's calls, never 4,752 violations over 7,009,750 checks."""
    params = {"poll_interval_ms": 100, "timeout_s": 10}
    counted = check("atomic_replace", True, 7_004_750, 4_750).model_copy(
        update={
            "calls": {"stat": 47_500_000, "open": 7_000_000, "read": 7_000_000},
            "misses": {"stat ENOENT": 4_750, "open ENOENT": 0, "read ENOENT": 0},
        }
    )
    plain = check("atomic_replace", True, 5_000, 2)
    lustre = [
        rec("swarm.board", "visibility", 2, 2, 20, params=params, semantics=(c,))
        for c in (counted, plain)
    ]
    out = report(tmp_path, lustre=lustre)
    counts = (
        "2 of 5,000 checks; stat ENOENT 4,750 in 47,500,000 calls (100 per 1M); "
        "open ENOENT 0 in 7,000,000 calls; read ENOENT 0 in 7,000,000 calls"
    )
    view = graphs_view(out)
    (matrix,) = [
        s for name, s in specs(view) if name == "swarm.board" and s["type"] == "checks"
    ][:1]
    assert [c["misses"] for r in matrix["rows"] for c in r["cells"]] == [counts]
    assert row(out, "swarm.board")["cells"][0]["check"] == {
        "glyph": "✕",
        "text": "4.75k / 47.5M stat · 2 / 5k ✕",
        "detail": f"atomic_replace: {counts}",
        "property": "atomic_replace",
        "where": [],
    }
    assert view["overview"]["verdicts"]["2r·2n"]["sentence"] == (
        f"Promise broken: atomic_replace in swarm.board on lustre at 2r·2n, {counts}"
    )
    summary = json.loads((out / "summary.json").read_text())
    assert [
        f["detail"] for f in summary["findings"] if f["kind"] == "promise broken"
    ] == [
        (
            f"swarm.board atomic_replace at 2r·2n: {counts}, first: rank 1 saw 41 "
            "after 40"
        )
    ]
    badges = re.findall(
        r'title="(atomic_replace on [^"]*)"', (out / "evidence.html").read_text()
    )
    assert badges == [f"atomic_replace on lustre: {counts}"]


@needs_node
def test_superseded_attempts_violation_keeps_its_matrix_cell(tmp_path: Path) -> None:
    """Job j0's failed first attempt broke fcntl_exclusion once and its retry
    passed, so the matrix cell counts both attempts, as the `POSIX promises
    held` gate does: broken 1 / 4,000 in 1 of its 4 runs, a superseded
    attempt, and the cell's words say both."""
    out = report(tmp_path, a=retried_lock())
    (matrix,) = [
        s
        for name, s in specs(graphs_view(out))
        if name == "coord.lock" and s["type"] == "checks"
    ][:1]
    got = [
        (
            c["state"],
            c["violations"],
            c["checked"],
            c["event_runs"],
            c["runs"],
            c["superseded_runs"],
        )
        for row in matrix["rows"]
        for c in row["cells"]
    ]
    assert got == [("broken", 1, 4000, 1, 4, 1)]
    gate = next(
        g
        for g in json.loads((out / "summary.json").read_text())["gates"]
        if g["gate"] == "POSIX promises held"
    )
    assert (gate["passed"], gate["total"], gate["state"]) == (3, 4, "fail")
    nodes, _ = drawn(out, "?view=bench&b=coord.lock")
    (td,) = [
        n for n in nodes if n["tag"] == "td" and "check " in n["attrs"].get("class", "")
    ]
    assert text(td) == "✕ 1 / 4,000 · in 1 of 4 runs · in 1 superseded attemptpromised"


def test_held_estale_reaches_the_poll_note(tmp_path: Path) -> None:
    """A swarm.board record under check=held whose readers met 10 pread ESTALE
    in phase visibility: the ladder row names them as errors that judged no
    poll, beside the 20 polls the check judged."""
    held = check("visible_within_timeout", True, 20).model_copy(
        update={"faults": {"pread ESTALE": 10}}
    )
    r = rec(
        "swarm.board",
        "visibility",
        2,
        2,
        10,
        params={"check": "held", "publish": "append", "timeout_s": 10},
        semantics=(held,),
    )
    lead = ladder(graphs_view(report(tmp_path, a=[r])), "swarm.board")
    assert [row["note"] for row in lead["rows"]] == [
        (
            "p99 n/a · 20 ops · the readers also met storage errors that judged "
            "no poll: pread ESTALE 10"
        )
    ]


def test_poll_at_the_timeout_is_not_past_it(tmp_path: Path) -> None:
    """A coord.visibility record at timeout_s 1.001 whose two polls each took
    1,001,000,000 ns, exactly the deadline the scenario sets, though 1.001 * 1e9
    is 1000999999.9999999: no repeat ran a poll past the timeout."""
    r = make_record(
        make_phase([(0, 2_002_000_000, 0, 2)], name="visibility"),
        scenario="coord.visibility",
        run_id="t0",
        params={"timeout_s": 1.001},
        semantics=[check("visible_within_timeout", True, 2)],
    )
    lead = ladder(graphs_view(report(tmp_path, a=[r])), "coord.visibility")
    assert [row["note"] for row in lead["rows"]] == ["p90, p99 n/a · 2 ops"]


def test_poll_past_the_timeout_is_stated_not_equated(tmp_path: Path) -> None:
    """A coord.visibility record at timeout_s 1 whose two polls took 8 s and
    whose 2 of 2 visible_within_timeout checks failed: the row says the polls
    did not see the new state within the timeout and that the repeat ran a poll
    past it, never that their latency is the timeout."""
    r = make_record(
        make_phase([(0, 8 * SECOND, 0, 0), (1, 8 * SECOND, 0, 2)], name="visibility"),
        scenario="coord.visibility",
        run_id="t0",
        params={"timeout_s": 1},
        semantics=[check("visible_within_timeout", False, 2, 2)],
    )
    lead = ladder(graphs_view(report(tmp_path, a=[r])), "coord.visibility")
    assert [row["note"] for row in lead["rows"]] == [
        (
            "p90, p99 n/a · 2 ops · 2 of 2 polls did not see the new state within "
            "the 1 s timeout · 1 of 1 repeats ran a poll past the 1 s timeout"
        )
    ]


def test_poll_past_the_timeout_needs_no_late_poll(tmp_path: Path) -> None:
    """A coord.visibility record at timeout_s 1 whose two polls took 4 s each,
    while its 2 visible_within_timeout checks found no violation and no
    timeout: the row says the repeat ran a poll past the timeout and counts no
    late poll, since a try that started in time can return after the
    deadline."""
    r = make_record(
        make_phase([(0, 8 * SECOND, 0, 2)], name="visibility"),
        scenario="coord.visibility",
        run_id="t0",
        params={"timeout_s": 1},
        semantics=[check("visible_within_timeout", True, 2)],
    )
    lead = ladder(graphs_view(report(tmp_path, a=[r])), "coord.visibility")
    assert [row["note"] for row in lead["rows"]] == [
        "p90, p99 n/a · 2 ops · 1 of 1 repeats ran a poll past the 1 s timeout"
    ]


def test_doc_states_the_poll_past_test_apart_from_the_rows_words(
    tmp_path: Path,
) -> None:
    """docs/dashboards.md states the test of a poll past the timeout, a repeat's
    latency max above `round(timeout_s * 10**9)` ns, in a sentence of its own,
    then the words the row adds, as a coord.visibility row at timeout_s 1 with
    a 4 s poll gives them, then why the row adds them without a late poll."""
    doc = (Path(__file__).parents[2] / "docs" / "dashboards.md").read_text()
    item = next(x for x in doc.splitlines() if "round(timeout_s * 10**9)" in x)
    test, words, why, _ = item.strip().removeprefix("- ").split(". ")
    assert "round(timeout_s * 10**9)" in test
    assert "<k> of <r>" not in test
    template = re.search(r"`(<k> of <r> repeats [^`]*)`", words)
    assert template is not None
    assert "round(" not in words
    filled = template[1].replace("<k>", "1").replace("<r>", "1").replace("<s>", "1")
    assert "a poll's last try can return long after `timeout_s`" in why
    r = make_record(
        make_phase([(0, 8 * SECOND, 0, 2)], name="visibility"),
        scenario="coord.visibility",
        run_id="t0",
        params={"timeout_s": 1},
        semantics=[check("visible_within_timeout", True, 2)],
    )
    lead = ladder(graphs_view(report(tmp_path, a=[r])), "coord.visibility")
    assert [row["note"].endswith(filled) for row in lead["rows"]] == [True]
