# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The delay views of the poll benchmarks swarm.board and coord.visibility: the
delay ladder by read pattern with its recorded timer lines, the cumulative chart,
the quiet pair, the scoreboard's delay row, the read-pattern answer lines, and the
messaging lines and table of coord.visibility."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support.node import needs_node
from support.records import T0, make_phase, make_record
from test_graphs_page import drawn, graphs_view, side, text, walk

from prism_bench.cli import main
from prism_bench.dashboard.common import messaging_lines
from prism_bench.record import NodeCounters, NodeMount, RunRecord, SideFile
from prism_bench.report import messaging_table
from prism_bench.summary import CellRow

TOP_595 = 6_815_743
TOP_840 = 1_375_731_711
TOP_841 = 1_409_286_143
TOP_842 = 1_442_840_575
NFS = {"acregmin": "3", "acregmax": "60", "acdirmin": "30", "lookupcache": "all"}
BOARD = {"timeout_s": 120, "publish": "append", "quiet_ms": 0}
_minutes = iter(range(10_000))

Records = list[tuple[RunRecord, dict[str, Any] | None]]


def doc(polls: int, upper: dict[int, int], stale: int = 0) -> dict[str, Any]:
    """A reader's poll doc: `polls` polls, `stale` of them stale on the first
    try, those that `upper` does not count timed out, each seen poll's delay
    upper bound in the `log2-linear-32` buckets of `upper`."""

    def hist(counts: dict[int, int]) -> dict[str, Any]:
        return {
            "scheme": "log2-linear-32",
            "counts": {str(b): n for b, n in counts.items()},
        }

    seen = sum(upper.values())
    return {
        "polls": polls,
        "first_try_stale": stale,
        "stale_tries": stale,
        "timeouts": polls - seen,
        "delay_upper": hist(upper),
        "delay_lower": hist({5: seen}),
        "width": hist(upper),
        "try": hist(upper),
        "witness": {},
    }


# Three repeats of 100 polls whose p99, rank 99, falls in buckets 840, 841,
# and 842, and whose first tries all missed the new state.
SLOW = [
    doc(100, {840: 100}, 100),
    doc(100, {840: 98, 841: 2}, 100),
    doc(100, {840: 70, 842: 30}, 100),
]
FAST = [doc(100, {595: 100})] * 3


def cell(
    scenario: str,
    params: dict[str, Any],
    docs: list[dict[str, Any]] | list[None],
    options: Sequence[dict[str, str] | None] | None = None,
    delegreturns: tuple[int, int] | None = None,
    phase_name: str = "visibility",
    ranks: int = 2,
    fs_type: str = "nfs4",
) -> Records:
    """One record per entry of `docs`, each a run of phase `phase_name` with
    `ranks` ranks on 2 nodes of a target of `fs_type` whose readers wrote that
    doc, with each entry of `options`, `NFS` by default, as its nodes'
    `effective_options`, and `delegreturns` as its nodes' counts."""
    out = []
    for d, opts in zip(docs, options or [NFS] * len(docs), strict=True):
        per_rank = [(i * 2 // ranks, 10**9, 0, 1) for i in range(ranks)]
        phase = make_phase(per_rank, name=phase_name)
        if delegreturns is not None:
            counts = [
                NodeCounters(
                    node=n,
                    cpu_busy_pct=None,
                    net=None,
                    mem_used_bytes=None,
                    delegreturns=k,
                )
                for n, k in enumerate(delegreturns)
            ]
            phase = phase.model_copy(update={"node_counters": counts})
        r = make_record(
            phase,
            scenario=scenario,
            params=params,
            started_at=T0 + timedelta(minutes=next(_minutes)),
            fs_type=fs_type,
        )
        mount = NodeMount(source="srv:/x", options={}, effective_options=opts)
        facts = [f.model_copy(update={"mounts": [mount]}) for f in r.node_facts or []]
        out.append((r.model_copy(update={"node_facts": facts}), d))
    return out


def board(
    check: str, docs: list[dict[str, Any]] | list[None], **params: Any
) -> Records:
    return cell("swarm.board", {**BOARD, "check": check, **params}, docs)


def report(root: Path, **runs: Records) -> Path:
    """Write each run's records, each with its doc, when it has one, as the raw
    side file of every rank but rank 0, the readers of one board, and report
    them into `root / "out"`."""
    argv = ["report"]
    for name, records in runs.items():
        for r, d in records:
            if d is None:
                (root / name).mkdir(parents=True, exist_ok=True)
                (root / name / f"{r.run_id}.json").write_text(r.model_dump_json())
                continue
            body = json.dumps(d)
            sha = hashlib.sha256(body.encode()).hexdigest()
            family = r.scenario.split(".")[0]
            sides = []
            for rank in range(1, r.ranks.world_size):
                path = f"{r.run_id}-{family}/r{rank}-{r.phases[0].name}.json"
                (root / name / path).parent.mkdir(parents=True, exist_ok=True)
                (root / name / path).write_text(body)
                sides.append(SideFile(path=path, kind="raw", sha256=sha))
            r = r.model_copy(update={"side_files": sides})
            (root / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={root / name}"]
    assert main([*argv, "--out", str(root / "out")]) == 0
    return root / "out"


def charts(out: Path, benchmark: str) -> list[dict[str, Any]]:
    """The lead and support specs of `benchmark`'s first part."""
    (b,) = [b for b in graphs_view(out)["benchmarks"] if b["name"] == benchmark]
    part = b["parts"][0]
    return [d["spec"] for d in (part["lead"], *part["support"])]


def delay(out: Path, benchmark: str) -> dict[str, Any]:
    """The delay ladder of `benchmark`'s first part, its first support chart."""
    (spec,) = [
        s for s in charts(out, benchmark) if s.get("x", {}).get("metric") == "delay"
    ]
    return spec


def rows(spec: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (
            r["panel"],
            r["label"],
            [(m["stat"], m["value"]) for m in r["marks"]],
            r["note"],
        )
        for r in spec["rows"]
    ]


def score(out: Path, benchmark: str) -> dict[str, Any]:
    (row,) = [
        r
        for r in graphs_view(out)["overview"]["boards"]["2r·2n"]
        if r["benchmark"] == benchmark
    ]
    return dict(row)


@needs_node
def test_delay_ladder_rows_and_timers(tmp_path: Path) -> None:
    """The board card leads with the poll time ladder, which the scoreboard row
    reads, and its first support chart is the delay ladder, a panel per read
    pattern, each mark the median over repeats of one repeat's delay, each row
    ending with its first tries, and a tick at the acregmin and acdirmin its
    records hold, never at acregmax. The answer tile reads the poll time p50,
    the headline, so no tile shows a delay under a poll time label."""
    out = report(
        tmp_path,
        nfs_a=[*board("size", SLOW), *board("digest", FAST), *board("held", FAST)],
    )
    poll, lead, *_ = charts(out, "swarm.board")
    assert lead["title"] == (
        "Visibility observation delay, upper bound r − a (reader clock) · median of "
        "repeat p50, p99, max · per poll · log"
    )
    fresh = (
        "first read stale: 0 of 300 polls · 1 reader node · every poll ended on "
        "its first try, so the bound is the method's round plus one try"
    )
    fast = [("p50", TOP_595), ("p99", TOP_595), ("max", TOP_595)]
    assert rows(lead) == [
        ("reopen", "nfs_a", fast, fresh),
        ("held fd", "nfs_a", fast, fresh),
        (
            "stat poll",
            "nfs_a",
            [("p50", TOP_840), ("p99", TOP_841), ("max", TOP_841)],
            "first read stale: 300 of 300 polls · 1 reader node",
        ),
    ]
    assert [(f["system"], f["value"], f["label"]) for f in lead["refs"]] == [
        (None, 120e9, "timeout 120 s"),
        ("nfs_a", 3e9, "acregmin 3 s"),
        ("nfs_a", 30e9, "acdirmin 30 s"),
    ]
    assert lead["footnotes"] == []
    assert poll["title"].startswith("Visibility poll time · ")
    (b,) = [b for b in graphs_view(out)["benchmarks"] if b["name"] == "swarm.board"]
    assert b["parts"][0]["unit"] == "ns"
    assert [r["label"] for r in score(out, "swarm.board")["variants"]] == [
        "swarm.board · visibility latency p50 · reopen ↓",
        "swarm.board · visibility latency p50 · held fd ↓",
    ]
    nodes, _ = drawn(out, "?view=bench&b=swarm.board")
    (tile,) = [n for n in side(nodes) if n["attrs"].get("class") == "answer"]
    assert text(tile).strip().startswith("nfs_ap50 ")


@pytest.mark.parametrize(
    ("docs", "marks", "floor"),
    [
        (
            [*SLOW, doc(100, {840: 98})],
            [("p50", TOP_840)],
            "p99 > 120 s in a repeat · max > 120 s in a repeat",
        ),
        (
            [doc(72, {840: 72})] * 3,
            [("p50", TOP_840), ("max", TOP_840)],
            "p99 n/a · needs 100 polls a repeat",
        ),
    ],
    ids=["censored", "floored"],
)
def test_delay_censored_and_floored(
    tmp_path: Path, docs: list[dict[str, Any]], marks: list[Any], floor: str
) -> None:
    """A delay whose rank falls among a repeat's timed-out polls has no mark and
    reads past the timeout; one with too few polls names the polls it needs."""
    out = report(tmp_path, nfs_a=[*board("size", docs), *board("digest", FAST)])
    (row,) = [r for r in delay(out, "swarm.board")["rows"] if r["panel"] == "stat poll"]
    assert [(m["stat"], m["value"]) for m in row["marks"]] == marks
    assert (row["floor"], row["note"].split(" · first read")[0]) == (floor, floor)


LATE = [doc(100, {840: 30}, 70)] * 3
"""Three repeats whose polls mostly timed out, each with a stale first try, so
p50, p99, and max all fall among the timeouts."""
ALL_LATE = "p50 > 120 s in a repeat · p99 > 120 s in a repeat · max > 120 s in a repeat"


@needs_node
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-reopen"])
def test_delay_row_all_censored(tmp_path: Path, beside: bool) -> None:
    """A cell whose every delay falls among a repeat's timed-out polls keeps its
    row in the delay ladder, with no mark and each censored stat as the
    system's reason, alone or beside a read pattern with marks, and the
    Dossier draws the row in that ladder."""
    records = [*board("size", LATE), *(board("digest", FAST) if beside else [])]
    out = report(tmp_path, nfs_a=records)
    lead = delay(out, "swarm.board")
    late = {
        "panel": "stat poll",
        "marks": [],
        "note": "first read stale: 210 of 300 polls · 1 reader node",
        "missing": {"nfs_a": ALL_LATE},
        "floor": ALL_LATE,
    }
    assert [
        {k: r[k] for k in late} for r in lead["rows"] if r["panel"] == "stat poll"
    ] == [late]
    nodes, _ = drawn(out, "?view=bench&b=swarm.board")
    (fig,) = [
        n
        for n in nodes
        if n["tag"] == "figure" and text(n).startswith("Visibility observation delay")
    ]
    assert "⊘ nfs_a p50 > 120 s in" in text(fig)


UNSET = "no timer line for nfs_a: its records hold no one set of mount options"


@pytest.mark.parametrize(
    ("options", "digest", "refs", "notes"),
    [
        ([NFS, NFS | {"acregmin": "1"}, NFS], None, [], [UNSET]),
        ([NFS] * 3, [NFS | {"acregmin": "1"}] * 3, [], [UNSET]),
        ([{}] * 3, None, [], []),
    ],
    ids=["records-differ", "patterns-differ", "no-timer-options"],
)
def test_delay_timer_refs(
    tmp_path: Path,
    options: list[dict[str, str]],
    digest: list[dict[str, str]] | None,
    refs: list[str],
    notes: list[str],
) -> None:
    """A timer tick comes only from the records' mount options, and one tick
    marks a system's rows in every read pattern's panel: records that differ
    within a cell or between two read patterns' cells draw none and say so
    once, and options without timers draw none."""
    records = [
        *cell("swarm.board", {**BOARD, "check": "size"}, SLOW, options),
        *cell("swarm.board", {**BOARD, "check": "digest"}, FAST, digest or options),
    ]
    out = report(tmp_path, nfs_a=records)
    lead = delay(out, "swarm.board")
    assert [f["label"] for f in lead["refs"] if f["system"]] == refs
    assert lead["footnotes"] == notes


@pytest.mark.parametrize(
    ("fs_type", "notes"),
    [("nfs4", [UNSET]), ("ext4", [])],
    ids=["nfs", "node-local"],
)
def test_delay_timer_note_needs_a_client_cache(
    tmp_path: Path, fs_type: str, notes: list[str]
) -> None:
    """Records without mount options draw no timer tick. On NFS the ladder says
    so, while a node-local filesystem, which has no client attribute cache,
    gets no footnote."""
    records = cell(
        "swarm.board", {**BOARD, "check": "size"}, SLOW, [None] * 3, fs_type=fs_type
    )
    lead = delay(report(tmp_path, nfs_a=records), "swarm.board")
    assert [f["label"] for f in lead["refs"] if f["system"]] == []
    assert lead["footnotes"] == notes


@pytest.mark.parametrize(
    ("counts", "words"),
    [
        ((0, 240), "delegation returns by node: 0: 0 · 1: 240"),
        (
            (0, 0),
            (
                "delegation returns by node: 0: 0 · 1: 0 (none counted; this does "
                "not show none were granted)"
            ),
        ),
    ],
    ids=["returned", "none-counted"],
)
def test_delay_row_ends(tmp_path: Path, counts: tuple[int, int], words: str) -> None:
    """A row ends with its cell's delegation returns by node, and a count of 0
    says that it does not show none were granted."""
    records = cell("swarm.board", {**BOARD, "check": "size"}, SLOW, delegreturns=counts)
    (row,) = delay(report(tmp_path, nfs_a=records), "swarm.board")["rows"]
    assert row["note"] == (
        f"first read stale: 300 of 300 polls · 1 reader node · {words}"
    )


@needs_node
def test_cumulative_points(tmp_path: Path) -> None:
    """Each step of the cumulative line is its count over every poll, so the line
    ends at the 300 of 320 polls that saw the new state, and the panel names the
    20 that timed out."""
    docs = [
        doc(100, {840: 100}),
        doc(100, {840: 95, 841: 5}),
        doc(120, {840: 70, 842: 30}),
    ]
    out = report(tmp_path, nfs_a=[*board("size", docs), *board("digest", FAST)])
    (cumulative,) = [s for s in charts(out, "swarm.board") if s["type"] == "cumulative"]
    assert cumulative["panels"] == ["reopen", "stat poll"]
    (line,) = [x for x in cumulative["lines"] if x["panel"] == "stat poll"]
    assert line["points"] == [
        [TOP_840, 265 / 320],
        [TOP_841, 270 / 320],
        [TOP_842, 300 / 320],
    ]
    (b,) = [b for b in graphs_view(out)["benchmarks"] if b["name"] == "swarm.board"]
    (table,) = [
        d["table"]
        for d in b["parts"][0]["support"]
        if d["spec"]["type"] == "cumulative"
    ]
    assert [(r["x"], r["median"], r["note"]) for r in table][-3:] == [
        ("stat poll · 2r·2n · 1.38 s", 265 / 320 * 100, "20 of 320 polls timed out"),
        ("stat poll · 2r·2n · 1.41 s", 270 / 320 * 100, "20 of 320 polls timed out"),
        ("stat poll · 2r·2n · 1.44 s", 300 / 320 * 100, "20 of 320 polls timed out"),
    ]
    nodes, _ = drawn(out, "?view=bench&b=swarm.board")
    (fig,) = [n for n in nodes if n["tag"] == "figure" and "Share of polls" in text(n)]
    assert "nfs_a: 20 of 320 polls timed out" in text(fig)


ELSEWHERE = "nfs_b: no cell at publish replace"


@needs_node
@pytest.mark.parametrize(
    ("search", "fell", "notes", "cover"),
    [
        (
            "",
            [],
            "nfs_a: 0 of 300 polls timed out · nfs_c: 0 of 300 polls timed out",
            f"2 of 3 selected systems have this cell at 2r·2n · {ELSEWHERE}",
        ),
        (
            "&hide=nfs_c",
            [],
            "nfs_a: 0 of 300 polls timed out",
            f"1 of 2 selected systems has this cell at 2r·2n · {ELSEWHERE}",
        ),
        (
            "&place=4r·2n",
            ["At 2r·2n: no line at 4r·2n"],
            "nfs_a: 0 of 300 polls timed out · nfs_c: 0 of 300 polls timed out",
            f"2 of 3 selected systems have this cell at 2r·2n · {ELSEWHERE}",
        ),
    ],
    ids=["held", "hidden", "fell-back"],
)
def test_cumulative_follows_the_selection(
    tmp_path: Path, search: str, fell: list[str], notes: str, cover: str
) -> None:
    """The cumulative chart draws the shown systems' lines at the held
    `publish replace` and the picked placement, else the one with lines, which
    it names. It draws only the panels that hold a line, so the reopen panel of
    `publish append` stays out, and names a system whose lines are all at
    another held value."""
    out = report(
        tmp_path,
        nfs_a=[
            *board("size", FAST, publish="replace"),
            *board("size", SLOW),
            *board("digest", FAST),
        ],
        nfs_b=board("size", FAST),
        nfs_c=[
            *board("size", FAST, publish="replace"),
            *cell("coord.visibility", {"poll": "open", "timeout_s": 90}, FAST, ranks=4),
        ],
    )
    nodes, _ = drawn(out, f"?view=bench&b=swarm.board{search}")
    (fig,) = [n for n in nodes if n["tag"] == "figure" and "Share of polls" in text(n)]
    inside = list(walk(fig))
    assert [text(n) for n in inside if n.get("tag") == "h5"] == ["stat poll"]
    found = [text(n) for n in inside if n.get("attrs", {}).get("class") == "note"]
    assert found[: len(fell) + 2] == [*fell, notes, cover]


def test_cumulative_panels_follow_read_patterns(tmp_path: Path) -> None:
    """The cumulative chart's panels take the read patterns' order, not the
    order of its lines, which follow the placements: 2r·2n ran only the stat
    poll, 4r·2n both."""
    params = {**BOARD, "check": "size"}
    records = [
        *cell("swarm.board", params, FAST),
        *cell("swarm.board", params, FAST, ranks=4),
        *cell("swarm.board", {**params, "check": "digest"}, FAST, ranks=4),
    ]
    out = report(tmp_path, nfs_a=records)
    (cumulative,) = [s for s in charts(out, "swarm.board") if s["type"] == "cumulative"]
    assert [x["place"] for x in cumulative["lines"]] == ["2r·2n", "4r·2n", "4r·2n"]
    assert cumulative["panels"] == ["reopen", "stat poll"]


def test_visibility_row_and_ladder_name_patterns(tmp_path: Path) -> None:
    """coord.visibility reads its poll time at `poll=open` and names the panels
    of its delay ladder and cumulative chart by the record's methods, in value
    order. swarm.board, which has no record, keeps its headline read pattern. A
    record without its readers' poll docs leaves out the delay ladder and the
    cumulative chart."""
    records = [
        r
        for p in ("stat", "open", "dir_mtime", "scandir")
        for r in cell("coord.visibility", {"poll": p, "timeout_s": 90}, FAST)
    ]
    out = report(tmp_path, nfs_a=records)
    words = ["dir mtime", "open", "listing", "name stat"]
    assert [r["panel"] for r in delay(out, "coord.visibility")["rows"]] == words
    (cumulative,) = [
        s for s in charts(out, "coord.visibility") if s["type"] == "cumulative"
    ]
    assert cumulative["panels"] == words
    assert score(out, "coord.visibility")["label"] == (
        "coord.visibility · latency p50 · open ↓"
    )
    assert score(out, "swarm.board")["label"] == (
        "swarm.board · visibility latency p50 · stat poll ↓"
    )
    bare = [
        make_record(
            make_phase([(0, 10**9, 0, 1), (1, 10**9, 0, 1)], name="visibility"),
            scenario="coord.visibility",
            started_at=T0 + timedelta(minutes=next(_minutes)),
        )
        for _ in range(3)
    ]
    (tmp_path / "bare").mkdir()
    for r in bare:
        (tmp_path / "bare" / f"{r.run_id}.json").write_text(r.model_dump_json())
    argv = ["report", "--run", f"b={tmp_path / 'bare'}", "--out", str(tmp_path / "o")]
    assert main([*argv, "--json"]) == 0
    (b,) = [
        b
        for b in graphs_view(tmp_path / "o")["benchmarks"]
        if b["name"] == "coord.visibility"
    ]
    assert {
        "delay ladder omitted: no per-repeat delays in these records",
        "cumulative omitted: no per-poll delays in these records",
    } <= set(b["parts"][0]["footnotes"])


def test_control_cells_leave_the_delay_ladder(tmp_path: Path) -> None:
    """A dir_mtime poll never sees a touch or a nested_create, so neither the
    delay nor the poll time ladder draws a row of those control cells, and the
    delay ladder says why in a footnote. Its `open` row of each event sits
    behind the event select."""
    records = [
        r
        for e in ("touch", "nested_create")
        for p in ("dir_mtime", "open")
        for r in cell("coord.visibility", {"poll": p, "event": e}, FAST)
    ]
    out = report(tmp_path, nfs_a=records)
    poll = charts(out, "coord.visibility")[0]
    lead = delay(out, "coord.visibility")
    assert [r["panel"] for r in lead["rows"]] == ["open", "open"]
    assert [r["held"] for r in poll["rows"]] == [
        {"event": "nested_create"},
        {"event": "touch"},
    ]
    assert [(h["param"], h["values"]) for h in lead["held"]] == [
        ("event", ["nested_create", "touch"])
    ]
    assert lead["footnotes"] == [
        "poll interval 0 (continuous polling)",
        (
            "2 control cells not drawn: a dir mtime poll never sees a touch or a "
            "nested_create, which leave the mtime of the directory it watches as "
            "it was"
        ),
    ]


def test_herd_chart_draws_delay_p99_by_pollers_per_rank(tmp_path: Path) -> None:
    """The coord.visibility card supports its ladder with the herd chart, the
    median over repeats of each repeat's delay p99 against pollers per rank."""
    records = [
        r
        for n, docs in ((1, FAST), (8, SLOW))
        for r in cell(
            "coord.visibility", {"pairing": "cross_node", "pollers_per_rank": n}, docs
        )
    ]
    specs = charts(report(tmp_path, nfs_a=records), "coord.visibility")
    (herd,) = [s for s in specs if s.get("x", {}).get("param") == "pollers_per_rank"]
    assert herd["y"]["metric"] == "delay_repeat_p99_ns"
    assert [(p["x"], p["median"]) for p in herd["series"][0]["points"]] == [
        (1.0, TOP_595),
        (8.0, TOP_841),
    ]


def test_herd_chart_reads_delay_as_time_lower_is_better(tmp_path: Path) -> None:
    """The herd chart of coord.visibility plots each cell's delay p99 in ns, on
    a time axis where lower is better, never as a byte rate."""
    records = [
        r
        for n, docs in ((1, FAST), (8, SLOW))
        for r in cell(
            "coord.visibility", {"pairing": "cross_node", "pollers_per_rank": n}, docs
        )
    ]
    specs = charts(report(tmp_path, nfs_a=records), "coord.visibility")
    (herd,) = [s for s in specs if s.get("x", {}).get("param") == "pollers_per_rank"]
    assert (herd["y"]["metric"], herd["y"]["unit"], herd["y"]["direction"]) == (
        "delay_repeat_p99_ns",
        "ns",
        "lower",
    )
    assert [p["median"] for p in herd["series"][0]["points"]] == [TOP_595, TOP_841]


def test_quiet_ms_is_a_held_select(tmp_path: Path) -> None:
    """Quiet 0 and 30 s share the visibility card, the delay ladder holds
    `quiet_ms` at its headline 0, and the quiet pair draws the delay max at 0,
    open, then at 30 s, filled. The pair draws although only `publish=append`
    ran both quiet levels, and its `publish=replace` row has the one it ran."""
    out = report(
        tmp_path,
        nfs_a=[
            *board("size", FAST, publish="replace"),
            *board("size", FAST),
            *board("size", SLOW, quiet_ms=30000),
        ],
    )
    (b,) = [b for b in graphs_view(out)["benchmarks"] if b["name"] == "swarm.board"]
    assert [p["id"] for p in b["parts"]] == ["visibility"]
    support = charts(out, "swarm.board")
    assert delay(out, "swarm.board")["held"] == [
        {"param": "publish", "values": ["append", "replace"], "default": "replace"},
        {"param": "quiet_ms", "values": ["0", "30000"], "default": "0"},
    ]
    (pair,) = [s for s in support if s["type"] == "pair"]
    assert (pair["title"], pair["x"]["unit"]) == (
        "Visibility delay max · by quiet: 0 vs 30000 · log",
        "ns",
    )
    assert [
        (r["held"], [(m["stat"], m["value"], m["open"]) for m in r["marks"]])
        for r in pair["rows"]
    ] == [
        ({"publish": "replace"}, [("0", TOP_595, True)]),
        ({"publish": "append"}, [("0", TOP_595, True), ("30000", TOP_841, False)]),
    ]


def test_pattern_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The text report gives one line per target and set of other params under
    which two or more read patterns ran, naming the set when a target has two,
    with a censored delay past the timeout, none for one pattern alone, and
    none from the race phase's tries."""
    replace = {**BOARD, "publish": "replace"}
    race = [doc(0, {})] * 3
    records = [
        *cell("swarm.board", {**BOARD, "check": "held"}, race, phase_name="race"),
        *board("size", SLOW),
        *board("digest", [*FAST[:2], doc(100, {595: 98})]),
        *cell("swarm.board", {**replace, "check": "size"}, SLOW),
        *cell("swarm.board", {**replace, "check": "digest"}, FAST),
        *cell("coord.visibility", {"poll": "open", "timeout_s": 90}, FAST),
    ]
    report(tmp_path, nfs_a=records)
    lines = [
        line.strip()
        for line in capsys.readouterr().out.splitlines()
        if "read patterns" in line
    ]
    stale = "stat poll p50 1.38 s, p99 1.41 s, 300 of 300 first reads stale"
    tail = "(observation delay upper bound, reader clock)"
    assert lines == [
        (
            "swarm.board read patterns on nfs_a at publish append: reopen p50 6.82 "
            f"ms, p99 > 120 s in a repeat, 0 of 300 first reads stale; {stale} {tail}"
        ),
        (
            "swarm.board read patterns on nfs_a at publish replace: reopen p50 6.82 "
            f"ms, p99 6.82 ms, 0 of 300 first reads stale; {stale} {tail}"
        ),
    ]


def test_pattern_line_names_no_set_of_one_pattern(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A target's line names no set when its other set ran one read pattern,
    which gives no line."""
    replace = {**BOARD, "publish": "replace"}
    records = [
        *board("size", SLOW),
        *board("digest", FAST),
        *cell("swarm.board", {**replace, "check": "size"}, SLOW),
    ]
    report(tmp_path, nfs_a=records)
    lines = [
        line.strip()
        for line in capsys.readouterr().out.splitlines()
        if "read patterns" in line
    ]
    assert lines == [
        (
            "swarm.board read patterns on nfs_a: reopen p50 6.82 ms, p99 6.82 ms, 0 "
            "of 300 first reads stale; stat poll p50 1.38 s, p99 1.41 s, 300 of 300 "
            "first reads stale (observation delay upper bound, reader clock)"
        )
    ]


def test_pattern_line_leaves_out_what_polls_cannot_give(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A delay under its floor is left out of its clause, and a target whose
    records hold no readers' poll docs gets no line, nor does one whose records
    name a single read pattern beside records that name none."""
    report(
        tmp_path,
        nfs_a=[*board("size", [doc(72, {840: 72})] * 3), *board("digest", FAST)],
        nfs_b=[*board("size", [None] * 3), *board("digest", [None] * 3)],
        nfs_c=[*cell("swarm.board", BOARD, FAST), *board("digest", FAST)],
    )
    lines = [
        line.strip()
        for line in capsys.readouterr().out.splitlines()
        if "read patterns" in line
    ]
    assert lines == [
        (
            "swarm.board read patterns on nfs_a: reopen p50 6.82 ms, p99 6.82 ms, 0 "
            "of 300 first reads stale; stat poll p50 1.38 s, 0 of 216 first reads "
            "stale (observation delay upper bound, reader clock)"
        )
    ]


def test_pattern_line_per_placement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """swarm.board's `placement` param and the rank layout each set a line of
    their own, so a same-node control never replaces the cross-node result,
    and each line names the layout and the `placement` it ran at."""
    cross = {**BOARD, "placement": "cross_node"}
    records = [
        *board("size", SLOW, placement="cross_node"),
        *board("digest", FAST, placement="cross_node"),
        *board("size", FAST, placement="same_node"),
        *board("digest", FAST, placement="same_node"),
        *cell("swarm.board", {**cross, "check": "size"}, FAST, ranks=4),
        *cell("swarm.board", {**cross, "check": "digest"}, SLOW, ranks=4),
    ]
    report(tmp_path, nfs_a=records)
    lines = [
        line.strip()
        for line in capsys.readouterr().out.splitlines()
        if "read patterns" in line
    ]
    fast = "p50 6.82 ms, p99 6.82 ms"
    slow = "p50 1.38 s, p99 1.41 s"
    head = "swarm.board read patterns on nfs_a at"
    tail = "(observation delay upper bound, reader clock)"
    assert lines == [
        (
            f"{head} 2r·2n · placement cross_node: reopen {fast}, 0 of 300 first "
            f"reads stale; stat poll {slow}, 300 of 300 first reads stale {tail}"
        ),
        (
            f"{head} 2r·2n · placement same_node: reopen {fast}, 0 of 300 first "
            f"reads stale; stat poll {fast}, 0 of 300 first reads stale {tail}"
        ),
        (
            f"{head} 4r·2n · placement cross_node: reopen {slow}, 900 of 900 "
            f"first reads stale; stat poll {fast}, 0 of 900 first reads stale "
            f"{tail}"
        ),
    ]


TOP_13S = 13_153_337_343
"""The largest ns of the bucket that holds 13.15 s."""


def visibility_row(**fields: Any) -> CellRow:
    """A coord.visibility cell row on `nfs` at 2r·2n of 250 polls, all stale on
    the first try and seen with every delay and `missed_by` at `TOP_13S`, with
    `fields` over those."""
    return CellRow.model_construct(
        **{
            "scenario": "coord.visibility",
            "target_label": "nfs",
            "world_size": 2,
            "num_nodes": 2,
            "polls": 250,
            "first_try_stale": 250,
            "timeouts": 0,
            "delay_censored": [],
            "delay_p50_ns": TOP_13S,
            "delay_p99_ns": TOP_13S,
            "delay_max_ns": TOP_13S,
            "missed_by_p99_ns": TOP_13S,
            "missed_by_max_ns": TOP_13S,
            "lost_wakeups": 0,
            **fields,
        }
    )


OPEN = {"event": "create", "poll": "open", "pairing": "cross_node"}
SEEN = "coord.visibility: create seen by open on nfs at 2r·2n cross-node pairs"
STALE = "250 of 250 polls stale on the first try"


@pytest.mark.parametrize(
    ("params", "row", "line"),
    [
        pytest.param(
            OPEN,
            visibility_row(),
            f"{SEEN}: {STALE}; delay p50 13.2 s, p99 13.2 s; cadence continuous; "
            "storage added p99 13.2 s",
            id="known-answer",
        ),
        pytest.param(
            OPEN,
            visibility_row(missed_by_p99_ns=None, delay_p99_ns=None),
            f"{SEEN}: {STALE}; delay p50 13.2 s, p99 n/a; cadence continuous; "
            "storage added max 13.2 s",
            id="below-the-p99-floor",
        ),
        pytest.param(
            {"event": "nested_create", "poll": "dir_mtime", "timeout_s": 5},
            visibility_row(
                target_label="ext4",
                polls=20,
                first_try_stale=20,
                timeouts=20,
                delay_censored=["p50", "p90", "p99", "max"],
                missed_by_p99_ns=None,
                missed_by_max_ns=None,
            ),
            "coord.visibility: nested_create seen by dir mtime on ext4 at 2r·2n "
            "cross-node pairs: 20 of 20 polls stale on the first try; delay p50 > "
            "5 s, p99 > 5 s; cadence continuous; storage added n/a; 0 lost "
            "wake-ups; 20 timed out; control: never seen by design",
            id="control",
        ),
        pytest.param(
            {
                "poll": "dir_mtime",
                "pairing": "fan_out",
                "pollers_per_rank": 8,
                "poll_interval_ms": 60_000,
            },
            visibility_row(
                world_size=8, cadence_wait_p50_ns=46_800_000_000, lost_wakeups=1
            ),
            "coord.visibility: create seen by dir mtime on nfs at 8r·2n fan-out "
            f"herd, 8 pollers/rank: {STALE}; delay p50 13.2 s, p99 13.2 s; cadence "
            "every 60.0 s (wait p50 46.8 s); storage added p99 13.2 s; 1 lost "
            "wake-up",
            id="herd-at-a-cadence",
        ),
    ],
)
def test_messaging_line(params: dict[str, Any], row: CellRow, line: str) -> None:
    """A coord.visibility cell's messaging line words it from that cell alone,
    with the defaults for the params it leaves out."""
    assert messaging_lines([(row, params)]) == [line]


def test_messaging_line_needs_pooled_polls() -> None:
    """A swarm.board cell, and a coord.visibility cell whose polls a missing
    raw doc left out, give no messaging line and no messaging table."""
    cells = [
        (visibility_row(scenario="swarm.board"), {}),
        (visibility_row(polls=None), OPEN),
    ]
    assert (messaging_lines(cells), messaging_table(cells)) == ([], [])


def test_messaging_table_rows() -> None:
    """The messaging patterns table gives a row per cell, sorted by target,
    event, pattern, and layout, with `-` for lost wake-ups outside
    `poll=dir_mtime` and `control` as a control cell's note."""
    nested = {"event": "nested_create", "poll": "dir_mtime", "timeout_s": 5}
    control = visibility_row(
        target_label="ext4",
        timeouts=250,
        delay_censored=["p50", "p99", "max"],
        missed_by_p99_ns=None,
        missed_by_max_ns=None,
    )
    listing = visibility_row(first_try_stale=0, missed_by_p99_ns=0)
    cells: list[tuple[CellRow, dict[str, Any]]] = [
        (visibility_row(), OPEN),
        (control, nested),
        (listing, {**OPEN, "poll": "scandir"}),
    ]
    assert messaging_table(cells) == [
        (
            "target  layout                  event          pattern    cadence     "
            "polls  first_stale  p50     p99     max     storage_added  "
            "lost_wakeups  timeouts  note"
        ),
        (
            "ext4    2r·2n cross-node pairs  nested_create  dir mtime  continuous  "
            "250    250          > 5 s   > 5 s   > 5 s   n/a            0             "
            "250       control"
        ),
        (
            "nfs     2r·2n cross-node pairs  create         listing    continuous  "
            "250    0            13.2 s  13.2 s  13.2 s  p99 0 ns       -             "
            "0"
        ),
        (
            "nfs     2r·2n cross-node pairs  create         open       continuous  "
            "250    250          13.2 s  13.2 s  13.2 s  p99 13.2 s     -             "
            "0"
        ),
    ]


def test_messaging_section_in_text_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The text report's answers give a coord.visibility cell's messaging line
    and, after them, its row of the messaging patterns table."""
    keys = {
        "missed_by": {"scheme": "log2-linear-32", "counts": {"0": 100}},
        "cadence_wait": {"scheme": "log2-linear-32", "counts": {"500": 100}},
        "gate_opens": 0,
        "lost_wakeups": 0,
        "mtime_equal_timeouts": 0,
        "gone_by_estale": 0,
        "unprimed": 0,
    }
    records = cell("coord.visibility", OPEN, [doc(100, {595: 100}) | keys] * 3)
    report(tmp_path, nfs_a=records)
    out = capsys.readouterr().out.splitlines()
    line = (
        "coord.visibility: create seen by open on nfs_a at 2r·2n cross-node pairs: "
        "0 of 300 polls stale on the first try; delay p50 6.82 ms, p99 6.82 ms; "
        "cadence continuous; storage added p99 0 ns"
    )
    assert f"  {line}" in out
    row = out[out.index("messaging patterns") + 2]
    assert row.startswith("nfs_a   2r·2n cross-node pairs  create  open")
