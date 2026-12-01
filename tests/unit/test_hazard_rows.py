# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The run summary's `hazards` rows, the words of `summary.hazard_clause` and
`summary.hazard_line` (docs/summary.md, `hazards`), and the graphs page's
`hazards` notes and the evidence page's section that show them, on hand-built
hazard blocks."""

import csv
import json
import re
from datetime import timedelta
from pathlib import Path
from typing import get_args

import pytest
from support.catalog_fixtures import report
from support.dashboard import section
from support.hazards import (
    LABELS,
    LOCK,
    LOCK_WITNESS,
    LOST_WITNESS,
    RACE,
    STALE,
    append_outcome,
    check,
    local_a,
    nfs_a,
    with_hazards,
)
from support.node import needs_node
from support.records import T0, make_phase, make_record
from test_graphs_page import drawn, text

from prism_bench.cli import main
from prism_bench.dashboard.chart_rules import Outcome
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.graphs_page import graphs_view
from prism_bench.dashboard.page import render_evidence
from prism_bench.errors import ErrorKind
from prism_bench.export import write_csv
from prism_bench.record import (
    AppendNode,
    AppendOutcome,
    ErrorInfo,
    Leftovers,
    LockWait,
    PhaseHazards,
    PhaseRecord,
    RunRecord,
    SemanticsCheck,
    SqliteOutcome,
    StaleRead,
)
from prism_bench.summary import (
    _HAZARD_KINDS,
    HazardBlock,
    Summary,
    build_summary,
    hazard_clause,
)

CHECKOUT_LEFT = Leftovers(
    fallbacks=2,
    retries=31,
    silly_renamed=1,
    enotempty=0,
    witness="r1 exp/r1-0/.nfs000001 left after git worktree remove",
)
NOTHING_LEFT = CHECKOUT_LEFT.model_copy(
    update={"fallbacks": 0, "retries": 0, "silly_renamed": 0, "witness": None}
)
SQLITE = SqliteOutcome(
    writers=4,
    busy_retries=0,
    readers=2,
    reads=1234,
    reader_busy_retries=1,
    read_p50_ns=210_000,
    read_p99_ns=1_900_000,
    read_max_ns=3_100_000,
    wal_bytes_max=4_120_032,
)
BUCKET_TOPS = LOCK.model_copy(
    update={
        "wait_p50_ns": 23_622_320_127,
        "wait_p99_ns": 50_465_865_727,
        "wait_p999_ns": 50_465_865_727,
        "wait_max_ns": 50_123_456_789,
        "waits_over_1s": 18_000,
        "waits_over_10s": 14_000,
        "contenders": 12_000,
        "acquisitions": 20_000,
        "starved": 12_000,
        "jain_fairness": 0.81,
        "hold_p50_ns": 10_354_687,
    }
)


def appends(
    *lost: int | None, semantics: list[SemanticsCheck] | None = None
) -> list[RunRecord]:
    """Return one `coord.append` record on `nfs4:/mnt/nfs_a` per entry of `lost`,
    a minute apart, each with an `append_outcome` of that many lost appends, or
    without hazards for None."""
    phase = make_phase([(0, 10**8, 0, 50), (1, 10**8, 0, 50)], name="append")
    return [
        make_record(
            with_hazards(
                phase, None if n is None else PhaseHazards(append=append_outcome(n))
            ),
            scenario="coord.append",
            started_at=T0 + timedelta(minutes=i),
            path="/mnt/nfs_a",
            fs_type="nfs4",
            semantics=semantics or [],
        )
        for i, n in enumerate(lost)
    ]


def node_appends(losses: dict[int, int]) -> AppendOutcome:
    """Return appends of 500 records per node with the given losses."""
    appended, lost = 500 * len(losses), sum(losses.values())
    return AppendOutcome(
        writers=len(losses),
        appended=appended,
        lost=lost,
        torn=0,
        duplicated=0,
        out_of_order=0,
        foreign=0,
        lost_share=lost / appended,
        by_node=[
            AppendNode(
                node=node,
                writers=1,
                appended=500,
                lost=count,
                torn=0,
                duplicated=0,
                out_of_order=0,
                lost_share=count / 500,
            )
            for node, count in losses.items()
        ],
        witness={},
    )


FIVE_NODE_APPENDS = node_appends({0: 500, 1: 500, 2: 500, 3: 250, 4: 500})


@pytest.fixture
def five_node_report(tmp_path: Path) -> Path:
    """Write the report of one append job with one writer per node."""
    phase = make_phase([(i, 10**9, 32_000, 500) for i in range(5)], name="append")
    record = make_record(
        with_hazards(phase, PhaseHazards(append=FIVE_NODE_APPENDS)),
        scenario="coord.append",
        path="/mnt/nfs_a",
        fs_type="nfs4",
    )
    return report(tmp_path, a=[record])


def summarize(records: list[RunRecord]) -> Summary:
    """Return the summary of `records`, their targets named by `LABELS`."""
    targets = {f"{r.target.fs_type}:{r.target.path_template}" for r in records}
    return build_summary(
        records, labels={k: v for k, v in LABELS.items() if k in targets}
    )


def lines(records: list[RunRecord]) -> list[str]:
    """Return the `hazard_lines` of the one run of `records`."""
    (run,) = build_explorer(
        summarize(records), {f"r{i}.json": r for i, r in enumerate(records)}
    )
    return run.hazard_lines


def lock(contenders: int, wait_max_ns: int) -> LockWait:
    """Return a lock wait block of `contenders` with one acquisition each, one of
    whose waits was over 1 s."""
    return LOCK.model_copy(
        update={
            "contenders": contenders,
            "acquisitions": contenders,
            "wait_p50_ns": None,
            "wait_max_ns": wait_max_ns,
            "waits_over_1s": 1,
            "waits_over_10s": 0,
            "hold_p50_ns": None,
            "jain_fairness": None,
            "starved": contenders,
        }
    )


def stale(
    polls: int, first: int, timeouts: int, method: str, **delays: int | None
) -> StaleRead:
    """Return a stale read block of one reader that made `polls` polls by
    `method`, `first` of them stale at the first try, with the delay quantiles of
    `delays` over those of `STALE`."""
    return STALE.model_copy(
        update={
            "method": method,
            "polls": polls,
            "first_try_stale": first,
            "first_try_stale_share": first / polls,
            "timeouts": timeouts,
            "pollers": 1,
            "poller_spread": None,
            **delays,
        }
    )


@pytest.mark.parametrize(
    ("block", "clause"),
    [
        pytest.param(
            append_outcome(50),
            "lost 50 of 100 appends (node 0 lost 50 of 50, node 1 lost 0 of 50)",
            id="append-by-node",
        ),
        pytest.param(
            AppendOutcome(
                writers=1,
                appended=12,
                lost=4,
                torn=2,
                duplicated=1,
                out_of_order=1,
                foreign=1,
                lost_share=4 / 12,
                by_node=[
                    AppendNode(
                        node=0,
                        writers=1,
                        appended=12,
                        lost=4,
                        torn=2,
                        duplicated=1,
                        out_of_order=1,
                        lost_share=4 / 12,
                    )
                ],
                witness={},
            ),
            "lost 4 of 12 appends, torn 2, duplicated 1, foreign 1, out of order 1",
            id="append-one-node-every-kind",
        ),
        pytest.param(
            append_outcome(0, appended=4000),
            "0 of 4,000 appends lost, torn, or duplicated",
            id="append-none",
        ),
        pytest.param(
            append_outcome(0).model_copy(update={"torn": 2}),
            "lost 0 of 100 appends, torn 2",
            id="append-torn-only",
        ),
        pytest.param(
            FIVE_NODE_APPENDS,
            "lost 2,250 of 2,500 appends (nodes 0-2 lost 500 of 500 each, "
            "node 3 lost 250 of 500, node 4 lost 500 of 500)",
            id="append-runs-of-nodes",
        ),
        pytest.param(
            node_appends({0: 500, 1: 500, 3: 500}),
            "lost 1,500 of 1,500 appends (nodes 0-1 lost 500 of 500 each, "
            "node 3 lost 500 of 500)",
            id="append-runs-skip-a-missing-node",
        ),
        pytest.param(
            node_appends({0: 0, 1: 0, 2: 500}),
            "lost 500 of 1,500 appends (nodes 0-1 lost 0 of 500 each, "
            "node 2 lost 500 of 500)",
            id="append-runs-one-losing-node",
        ),
        pytest.param(
            LOCK,
            "lock wait p50 at most 2.03 ms, max 11.0 s; 2 waits over 1 s, 1 over 10 s; "
            "1 of 3 contenders starved "
            "(one wait at least half their time in the phase); "
            "fairness 0.72; holds p50 at most 1.02 ms",
            id="lock",
        ),
        pytest.param(
            lock(1, 1_500_000_000),
            "lock wait max 1.50 s; 1 wait over 1 s, 0 over 10 s; "
            "1 of 1 contenders starved (one wait at least half their time in the "
            "phase)",
            id="lock-one-contender",
        ),
        pytest.param(
            BUCKET_TOPS,
            "lock wait p50 at most 23.6 s, p99 at most 50.5 s, p99.9 at most 50.5 s, "
            "max 50.1 s; 18,000 waits over 1 s, 14,000 over 10 s; 12,000 of 12,000 "
            "contenders starved (one wait at least half their time in the phase); "
            "fairness 0.81; holds p50 at most 10.4 ms",
            id="lock-bucket-top-above-max",
        ),
        pytest.param(
            STALE,
            "6 of 8 first stat polls stale (delay p50 at most 3.02 s, "
            "max at most 3.02 s); poller spread 4.0x",
            id="stale",
        ),
        pytest.param(
            stale(
                36_000,
                36_000,
                0,
                "stat",
                delay_p50_ns=2_348_810_239,
                delay_p99_ns=2_348_810_239,
                delay_max_ns=2_348_810_239,
            ),
            "36,000 of 36,000 first stat polls stale (delay p50 at most 2.35 s, "
            "p99 at most 2.35 s, max at most 2.35 s)",
            id="stale-many-polls",
        ),
        pytest.param(
            stale(2640, 0, 0, "reopen", delay_p50_ns=3_473_407).model_copy(
                update={"poller_spread": 1.5}
            ),
            "0 of 2,640 first reopen polls stale",
            id="no-stale-poll-hides-delay-and-small-spread",
        ),
        pytest.param(
            stale(
                4, 4, 2, "open", delay_p50_ns=3_473_407, delay_max_ns=None
            ).model_copy(update={"delay_censored": ["max"]}),
            "4 of 4 first open polls stale (delay p50 at most 3.47 ms); 2 timed out",
            id="stale-censored",
        ),
        pytest.param(RACE, "4 readers, poller spread 234.4x", id="race"),
        pytest.param(
            RACE.model_copy(update={"pollers": 1_500}),
            "1,500 readers, poller spread 234.4x",
            id="race-many-readers",
        ),
        pytest.param(
            CHECKOUT_LEFT,
            "leftovers: fallbacks 2, retries 31, .nfs names 1",
            id="checkout-leftovers",
        ),
        pytest.param(
            NOTHING_LEFT.model_copy(update={"enotempty": 3, "silly_renamed": 3}),
            "leftovers: ENOTEMPTY or EBUSY 3, .nfs names 3",
            id="publish-leftovers",
        ),
        pytest.param(NOTHING_LEFT, "no leftovers", id="no-leftovers"),
        pytest.param(
            RACE.model_copy(update={"pollers": 1, "poller_spread": None}),
            "fewer than 2 readers polled",
            id="race-one-reader",
        ),
        pytest.param(
            SQLITE.model_copy(update={"read_p99_ns": None}),
            "writers 4, busy retries 0; readers 2, reads 1,234, busy retries 1, "
            "read p50 at most 210 µs, max 3.10 ms; WAL up to 4,120,032 B",
            id="sqlite-readers",
        ),
        pytest.param(
            SQLITE,
            "writers 4, busy retries 0; readers 2, reads 1,234, busy retries 1, "
            "read p50 at most 210 µs, p99 at most 1.90 ms, max 3.10 ms; "
            "WAL up to 4,120,032 B",
            id="sqlite-readers-p99",
        ),
        pytest.param(
            SqliteOutcome(
                writers=8,
                busy_retries=1234,
                readers=0,
                reads=0,
                reader_busy_retries=0,
                read_p50_ns=None,
                read_p99_ns=None,
                read_max_ns=None,
                wal_bytes_max=None,
            ),
            "writers 8, busy retries 1,234; no readers",
            id="sqlite-sessions",
        ),
    ],
)
def test_hazard_clause(
    block: AppendOutcome | LockWait | StaleRead | Leftovers | SqliteOutcome,
    clause: str,
) -> None:
    assert hazard_clause(block) == clause


def test_docs_quote_the_first_run_of_nodes_of_the_five_node_case() -> None:
    """docs/summary.md and CHANGELOG.md give the first run of nodes of
    `FIVE_NODE_APPENDS` as their example of consecutive nodes read as one
    clause."""
    run = "nodes 0-2 lost 500 of 500 each"
    assert f"({run}, " in hazard_clause(FIVE_NODE_APPENDS)
    root = Path(__file__).parents[2]
    assert f"as `{run}`," in (root / "docs" / "summary.md").read_text()
    assert f"such as `{run}`," in (root / "CHANGELOG.md").read_text()


def test_every_reader_groups_consecutive_equal_nodes(
    five_node_report: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The summary, CSV, evidence, run page, and text report group equal nodes."""
    out = five_node_report
    summary = json.loads((out / "summary.json").read_text())
    with (out / "csv" / "hazards.csv").open(newline="") as file:
        (row,) = csv.DictReader(file)
    evidence = section((out / "evidence.html").read_text(), "Unpromised hazards")
    (evidence_row,) = re.findall(r"<tr><td>.*?</tr>", evidence)
    cells = re.findall(r"<td>(.*?)</td>", evidence_row)
    page = (out / "explorer" / "run.html").read_text()
    embedded = re.search(r'id="run-views">(.*?)</script>', page)
    assert embedded is not None
    (run,) = json.loads(embedded[1])["runs"]
    (benchmark,) = run["benchmarks"]
    (hazard_line,) = [
        line for line in benchmark["answers"] if " append hazards on " in line
    ]
    capsys.readouterr()
    assert main(["report", str(out.parent / "a")]) == 0
    table = capsys.readouterr().out.split("\nhazards\n", 1)[1]
    outcome = re.split(r" {2,}", table.splitlines()[1])[-2]
    clause = (
        "lost 2,250 of 2,500 appends (nodes 0-2 lost 500 of 500 each, "
        "node 3 lost 250 of 500, node 4 lost 500 of 500)"
    )
    assert {
        "summary": summary["hazards"][0]["text"],
        "CSV": row["text"],
        "evidence": cells[6],
        "run page": hazard_line,
        "text report": outcome,
    } == {
        "summary": clause,
        "CSV": clause,
        "evidence": clause,
        "run page": (
            "coord.append ranks=5 append hazards on a: lost 2,250 of 2,500 appends "
            "(nodes 0-2 lost 500 of 500 each, node 3 lost 250 of 500, "
            "node 4 lost 500 of 500)"
        ),
        "text report": clause,
    }


@needs_node
def test_the_dossier_note_groups_nodes_as_the_summary_text_does(
    five_node_report: Path,
) -> None:
    """The Dossier's append note groups consecutive nodes with equal counts."""
    nodes, _ = drawn(five_node_report, "?view=bench&b=coord.append", read_url=False)
    assert [
        text(n) for n in nodes if n["tag"] == "td" and text(n).startswith("hazards: ⓘ ")
    ] == [
        (
            "hazards: ⓘ lost 2,250 of 2,500 appends (nodes 0-2 lost 500 of 500 each, "
            "node 3 lost 250 of 500, node 4 lost 500 of 500)"
        )
    ]


def test_unplotted_lock_hazards_read_bucket_tops_as_at_most() -> None:
    """One lock repeat records a p99.9 bucket top above the exact maximum.
    The hazard note names the bound and the waits the chart leaves out."""
    phase = make_phase([(0, 10**9, 0, 4)], name="lock")
    record = make_record(
        with_hazards(phase, PhaseHazards(lock_wait=BUCKET_TOPS)), scenario="coord.lock"
    )
    (row,) = build_summary([record]).hazards
    assert row.unplotted_text(
        {
            "wait_p50_ns",
            "wait_p99_ns",
            "hold_p50_ns",
            "hold_p99_ns",
            "starved",
            "jain_fairness",
        }
    ) == (
        "lock wait p99.9 at most 50.5 s, max 50.1 s; "
        "18,000 waits over 1 s, 14,000 over 10 s"
    )


def test_hazard_kinds_cover_every_block() -> None:
    """`_HAZARD_KINDS` has one entry for each `HazardBlock` type and no other."""
    assert set(_HAZARD_KINDS) == set(get_args(HazardBlock))


@pytest.mark.parametrize(
    ("lost", "worst", "affected", "text"),
    [
        (
            [20, 50, 0],
            50,
            2,
            (
                "lost 50 of 100 appends (node 0 lost 50 of 50, node 1 lost 0 of 50) "
                "(worst of 3 repeats, in 2 of 3)"
            ),
        ),
        (
            [50, 50],
            50,
            2,
            (
                "lost 50 of 100 appends (node 0 lost 50 of 50, node 1 lost 0 of 50) "
                "(worst of 2 repeats)"
            ),
        ),
        (
            [0, 0],
            0,
            0,
            "0 of 100 appends lost, torn, or duplicated (worst of 2 repeats)",
        ),
    ],
)
def test_hazard_rows_worst_repeat(
    tmp_path: Path, lost: list[int], worst: int, affected: int, text: str
) -> None:
    """A row words its worst repeat, the one with the most appends lost, and says
    in how many repeats it counted any when only some did, in `summary.json` and
    `csv/hazards.csv`."""
    summary = summarize(appends(*lost))
    (row,) = summary.hazards
    assert isinstance(row.worst, AppendOutcome)
    assert (row.kind, row.repeats, row.recorded, row.affected_repeats) == (
        "append",
        len(lost),
        len(lost),
        affected,
    )
    assert (row.worst.lost, row.text) == (worst, text)
    write_csv(summary, tmp_path)
    with (tmp_path / "csv" / "hazards.csv").open() as f:
        (written,) = csv.DictReader(f)
    assert (written["kind"], written["text"]) == ("append", row.text)


SHORT_WAIT = LOCK.model_copy(
    update={"wait_max_ns": 900_000_000, "waits_over_1s": 0, "waits_over_10s": 0}
)


@pytest.mark.parametrize(
    ("scenario", "phase", "blocks", "affected", "text"),
    [
        pytest.param(
            "coord.lock",
            "lock",
            [
                PhaseHazards(lock_wait=SHORT_WAIT.model_copy(update={"starved": 0})),
                PhaseHazards(lock_wait=LOCK),
            ],
            1,
            "lock wait p50 at most 2.03 ms, max 11.0 s; 2 waits over 1 s, 1 over 10 s; "
            "1 of 3 contenders starved (one wait at least half their time in the "
            "phase); fairness 0.72; holds p50 at most 1.02 ms "
            "(worst of 2 repeats, in 1 of 2)",
            id="lock",
        ),
        pytest.param(
            "coord.lock",
            "lock",
            [PhaseHazards(lock_wait=SHORT_WAIT), PhaseHazards(lock_wait=LOCK)],
            2,
            "lock wait p50 at most 2.03 ms, max 11.0 s; 2 waits over 1 s, 1 over 10 s; "
            "1 of 3 contenders starved (one wait at least half their time in the "
            "phase); fairness 0.72; holds p50 at most 1.02 ms "
            "(worst of 2 repeats)",
            id="lock-starved-counts",
        ),
        pytest.param(
            "swarm.board",
            "visibility",
            [
                PhaseHazards(stale_read=stale(8, 0, 0, "stat")),
                PhaseHazards(stale_read=STALE),
            ],
            1,
            "6 of 8 first stat polls stale (delay p50 at most 3.02 s, "
            "max at most 3.02 s); poller spread 4.0x (worst of 2 repeats, in 1 of 2)",
            id="stale",
        ),
        pytest.param(
            "swarm.board",
            "race",
            [
                PhaseHazards(stale_read=RACE.model_copy(update={"poller_spread": 2.0})),
                PhaseHazards(stale_read=RACE),
            ],
            0,
            "4 readers, poller spread 234.4x (worst of 2 repeats)",
            id="race-by-poller-spread",
        ),
        pytest.param(
            "swarm.checkout",
            "remove",
            [
                PhaseHazards(leftovers=CHECKOUT_LEFT),
                PhaseHazards(leftovers=NOTHING_LEFT),
            ],
            1,
            "leftovers: fallbacks 2, retries 31, .nfs names 1 "
            "(worst of 2 repeats, in 1 of 2)",
            id="leftovers-fallbacks",
        ),
        pytest.param(
            "swarm.publish",
            "reap",
            [
                PhaseHazards(leftovers=NOTHING_LEFT),
                PhaseHazards(
                    leftovers=NOTHING_LEFT.model_copy(update={"enotempty": 1})
                ),
            ],
            1,
            "leftovers: ENOTEMPTY or EBUSY 1 (worst of 2 repeats, in 1 of 2)",
            id="leftovers-enotempty",
        ),
    ],
)
def test_hazard_rows_worst_repeat_per_kind(
    scenario: str, phase: str, blocks: list[PhaseHazards], affected: int, text: str
) -> None:
    """A lock row counts a repeat as affected by a wait over 1 s or a starved
    contender, a stale read row by a stale first try, a leftovers row by a
    fallback or a removal that met ENOTEMPTY or EBUSY, and a race row, which polls
    nothing, takes the repeat with the largest poller spread as its worst."""
    measured = make_phase([(0, 10**9, 0, 4)], name=phase)
    records = [
        make_record(
            with_hazards(measured, b),
            scenario=scenario,
            started_at=T0 + timedelta(minutes=i),
            path="/mnt/nfs_a",
            fs_type="nfs4",
        )
        for i, b in enumerate(blocks)
    ]
    # The `remove` phase of swarm.checkout also gets a `lock_wait` row, which
    # these blocks leave unrecorded.
    (row,) = [h for h in summarize(records).hazards if h.recorded]
    assert (row.affected_repeats, row.text) == (affected, text)


@pytest.mark.parametrize(
    ("lost", "text"),
    [
        pytest.param(
            [None],
            "hazards not recorded (records from a build before PRISM counted them)",
            id="none-recorded",
        ),
        pytest.param(
            [50, None],
            "lost 50 of 100 appends (node 0 lost 50 of 50, node 1 lost 0 of 50); "
            "not recorded in 1 of 2 repeats",
            id="some-recorded",
        ),
    ],
)
def test_hazard_not_recorded(lost: list[int | None], text: str) -> None:
    """A repeat whose phase has no `hazards` block, from an older build, counts
    as not recorded."""
    assert [h.text for h in summarize(appends(*lost)).hazards] == [text]


def test_hazard_line_names_uncovered_check() -> None:
    """With no block recorded, no clause covers the unpromised `append_atomic`
    check, so the target's line names it."""
    records = appends(None, semantics=[check("append_atomic", False, 100, 50)])
    assert lines(records) == [
        (
            "hazards on nfs_a: 0 promised violations; unpromised: append_atomic 50 of 100 "
            "broken in coord.append at 2r·2n"
        ),
    ]


def test_hazard_line_literal() -> None:
    """Each target gets one line: its promised violations, then the short clause
    of each kind its rows count, labelled by benchmark and placement, or
    `none counted`."""
    assert lines(nfs_a() + local_a()) == [
        "hazards on local_a: 0 promised violations; unpromised: none counted",
        (
            "hazards on nfs_a: 0 promised violations; unpromised: lost 50 of 100 "
            "appends in coord.append at 2r·2n, lock wait max 11.0 s in coord.lock at "
            "3r·1n, 6 of 8 first stat polls stale (delay p50 at most 3.02 s) in "
            "swarm.board at 2r·1n"
        ),
    ]


@pytest.mark.parametrize(
    ("lost", "line"),
    [
        (
            3000,
            (
                "hazards on local_a: 3,000 promised violations (append_atomic 3,000 of 12,000); "
                "unpromised: 0 of 4,000 appends lost"
            ),
        ),
        (
            1,
            (
                "hazards on local_a: 1 promised violation (append_atomic 1 of 12,000); "
                "unpromised: 0 of 4,000 appends lost"
            ),
        ),
    ],
)
def test_hazard_line_counts_failed_promised(lost: int, line: str) -> None:
    """The promised violations count the failed records too, since a promised
    violation fails its run, while the hazard row reads the `ok` repeats."""
    phase = make_phase([(0, 10**8, 0, 4000)], name="append")
    records = [
        make_record(
            with_hazards(phase, PhaseHazards(append=append_outcome(n, 4000))),
            scenario="coord.append",
            started_at=T0 + timedelta(minutes=i),
            path="/mnt/local_a",
            status="ok" if i else "failed",
            error=None
            if i
            else ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="lost", rank=0),
            semantics=[check("append_atomic", True, 4000, n)],
        )
        for i, n in enumerate([lost, 0, 0])
    ]
    assert lines(records) == [line]


def test_hazard_line_one_clause_per_kind() -> None:
    """A target's line gives one clause per kind, its worst row's."""
    phase = make_phase([(0, 10**9, 0, 10)], name="lock")
    records = [
        make_record(
            with_hazards(phase, PhaseHazards(lock_wait=lock(3, wait))),
            scenario="coord.lock",
            params={"ops_per_rank": ops},
            started_at=T0 + timedelta(minutes=ops),
            path="/mnt/nfs_a",
            fs_type="nfs4",
        )
        for ops, wait in ((10, 2_000_000_000), (20, 11_000_000_000))
    ]
    summary = summarize(records)
    assert len(summary.hazards) == 2
    assert lines(records) == [
        (
            "hazards on nfs_a: 0 promised violations; unpromised: lock wait max 11.0 s "
            "in coord.lock at 1r·1n"
        ),
    ]


def test_unpromised_checks_join_line() -> None:
    """An unpromised check with violations joins the line after the clauses,
    unless a clause of its kind covers it, as stale polls cover
    `visible_within_timeout`."""
    visibility = make_phase([(0, 10**9, 0, 2640)], name="visibility")
    polls = stale(2640, 2, 2, "reopen", delay_p50_ns=3_473_407)
    record = make_record(
        with_hazards(visibility, PhaseHazards(stale_read=polls)),
        scenario="swarm.board",
        path="/mnt/nfs_a",
        fs_type="nfs4",
        semantics=[
            check("no_estale", False, 2640, 12),
            check("visible_within_timeout", False, 2640, 2),
        ],
    )
    assert lines([record]) == [
        (
            "hazards on nfs_a: 0 promised violations; unpromised: "
            "2 of 2,640 first reopen polls stale (delay p50 at most 3.47 ms) in "
            "swarm.board at 1r·1n, "
            "no_estale 12 of 2,640 broken in swarm.board at 1r·1n"
        )
    ]


def test_hazard_line_skips_superseded_records() -> None:
    """The line counts the checks of the selected records only, so a failed run
    that a later run of its job replaced adds no promised violation."""
    phase = make_phase([(0, 10**8, 0, 100)], name="append")
    records = [
        make_record(
            with_hazards(phase, PhaseHazards(append=append_outcome(n))),
            scenario="coord.append",
            job_id="j1",
            started_at=T0 + timedelta(minutes=i),
            path="/mnt/local_a",
            status="ok" if i else "failed",
            error=None
            if i
            else ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="lost", rank=0),
            semantics=[check("append_atomic", True, 100, n)],
        )
        for i, n in enumerate([5, 0])
    ]
    assert lines(records) == [
        "hazards on local_a: 0 promised violations; unpromised: 0 of 100 appends lost",
    ]


def test_hazard_line_short_stale_clause() -> None:
    """The short stale clause gives the delay only when a first try was stale,
    since the bound otherwise measures the poll method, and a `race` phase,
    which polls nothing, gives no clause even when its poller spread ranks it
    worst."""
    visibility = make_phase([(0, 10**9, 0, 2640)], name="visibility")
    race = make_phase([(0, 10**9, 0, 4)], name="race")
    polls = stale(2640, 0, 0, "reopen", delay_p50_ns=3_473_407)
    record = make_record(
        with_hazards(visibility, PhaseHazards(stale_read=polls)),
        with_hazards(race, PhaseHazards(stale_read=RACE)),
        scenario="swarm.board",
        path="/mnt/nfs_a",
        fs_type="nfs4",
    )
    assert lines([record]) == [
        (
            "hazards on nfs_a: 0 promised violations; unpromised: "
            "0 of 2,640 first reopen polls stale"
        )
    ]


def outcomes(
    records: list[RunRecord],
) -> dict[tuple[str, str], list[dict[Outcome, str]]]:
    """Return the `outcomes` of each row of each numbers table of the graphs page of
    `records`, by benchmark and part."""
    summary = summarize(records)
    runs = build_explorer(summary, {f"r{i}.json": r for i, r in enumerate(records)})
    view = graphs_view(runs, summary, "hazards")
    return {
        (b.name, p.id): [n.outcomes for n in p.numbers]
        for b in view.benchmarks
        for p in b.parts
    }


def test_numbers_table_hazard_notes() -> None:
    """Each numbers row whose cell and phase recorded a hazard block gives its
    row's text in the `hazards` outcome note, after ⓘ when some repeat counts an
    outcome, as a `race` phase never does, and a cell that recorded none gives
    no outcome note."""
    clause = {
        "append": "lost 50 of 100 appends (node 0 lost 50 of 50, node 1 lost 0 of 50)",
        "lock": (
            "lock wait p50 at most 2.03 ms, max 11.0 s; 2 waits over 1 s, 1 over 10 s; "
            "1 of 3 contenders starved (one wait at least half their time in the "
            "phase); fairness 0.72; holds p50 at most 1.02 ms"
        ),
        "visibility": (
            "6 of 8 first stat polls stale (delay p50 at most 3.02 s, "
            "max at most 3.02 s); poller spread 4.0x"
        ),
    }
    found = outcomes(nfs_a())
    assert {k: v for k, v in found.items() if k[0] != "swarm.board"} == {
        ("coord.append", "append"): [{"hazards": f"ⓘ {clause['append']}"}],
        ("coord.lock", "lock"): [{"hazards": f"ⓘ {clause['lock']}"}],
    }
    board = {k[1].split()[0]: v for k, v in found.items() if k[0] == "swarm.board"}
    assert board == {
        "visibility": [{"hazards": f"ⓘ {clause['visibility']}"}],
        "race": [{"hazards": "4 readers, poller spread 234.4x"}],
    }
    assert outcomes(appends(None)) == {("coord.append", "append"): [{}]}


STALE_WITNESS = "reader r1 board b0 round 0: first try missed the new state"


def evidence_hazards(records: list[RunRecord]) -> str:
    """Return the Unpromised hazards section of the evidence page of `records`."""
    return section(render_evidence(summarize(records)), "Unpromised hazards")


def test_evidence_lists_unpromised_hazards() -> None:
    """The evidence page's Unpromised hazards section gives the hazard line of
    each target with a hazard row or a check of a selected record, then a row per
    hazards row with its placement and its worst repeat's text and witness,
    `-` when no repeat recorded a block. It is left out without a hazards row."""
    plain = make_record(make_phase([(0, 10**9, 0, 10)]), started_at=T0)
    body = evidence_hazards(nfs_a() + local_a() + [plain])
    assert re.findall(r"<li>(.*?)</li>", body) == [
        "hazards on local_a: 0 promised violations; unpromised: none counted",
        (
            "hazards on nfs_a: 0 promised violations; unpromised: lost 50 of 100 "
            "appends in coord.append at 2r·2n, lock wait max 11.0 s in coord.lock at "
            "3r·1n, 6 of 8 first stat polls stale (delay p50 at most 3.02 s) in "
            "swarm.board at 2r·1n"
        ),
    ]
    rows = [
        re.findall(r"<td>(.*?)</td>", tr) for tr in re.findall(r"<tr>(.*?)</tr>", body)
    ]
    assert [r[:6] + r[7:] for r in rows[1:]] == [
        ["nfs_a", "coord.append", "2r·2n", "append", "append", "1", LOST_WITNESS],
        ["nfs_a", "coord.lock", "3r·1n", "lock", "lock wait", "1", LOCK_WITNESS],
        ["nfs_a", "swarm.board", "2r·1n", "race", "stale read", "1", "-"],
        [
            "nfs_a",
            "swarm.board",
            "2r·1n",
            "visibility",
            "stale read",
            "1",
            STALE_WITNESS,
        ],
    ]
    assert rows[2][6] == LOCK_TEXT
    assert re.findall(r"<tr><td>.*?</tr>", evidence_hazards(appends(None))) == [
        (
            "<tr><td>nfs_a</td><td>coord.append</td><td>2r·2n</td><td>append</td>"
            "<td>append</td><td>1</td><td>hazards not recorded (records from a build "
            "before PRISM counted them)</td><td>-</td></tr>"
        ),
    ]
    assert "Unpromised hazards" not in render_evidence(summarize(local_a()))


def test_evidence_hazard_line_skips_superseded_records() -> None:
    """The evidence page's hazard line counts the checks of the selected records
    only, as the run page's does."""
    phase = make_phase([(0, 10**8, 0, 100)], name="append")
    records = [
        make_record(
            with_hazards(phase, PhaseHazards(append=append_outcome(n))),
            scenario="coord.append",
            job_id="j1",
            started_at=T0 + timedelta(minutes=i),
            path="/mnt/local_a",
            status="ok" if i else "failed",
            error=None
            if i
            else ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="lost", rank=0),
            semantics=[check("append_atomic", True, 100, n)],
        )
        for i, n in enumerate([5, 0])
    ]
    assert re.findall(r"<li>(.*?)</li>", evidence_hazards(records)) == [
        "hazards on local_a: 0 promised violations; unpromised: 0 of 100 appends lost",
    ]


def test_hazard_rows_follow_the_recording_phases() -> None:
    """Only the phases that record a block get its row: `fork` and `remove` of
    swarm.checkout, `reap` of swarm.publish, and `update` of swarm.state under
    `style=lock_replace`, the default, but not under `style=link`, which takes no
    lock."""

    def phase(name: str, hazards: PhaseHazards | None = None) -> PhaseRecord:
        return with_hazards(make_phase([(0, 10**9, 0, 4)], name=name), hazards)

    waited = PhaseHazards(lock_wait=LOCK)
    records = [
        make_record(
            phase("fork", waited),
            phase("commit"),
            phase("remove", waited.model_copy(update={"leftovers": CHECKOUT_LEFT})),
            scenario="swarm.checkout",
        ),
        make_record(
            phase("publish"),
            phase("reap", PhaseHazards(leftovers=NOTHING_LEFT)),
            scenario="swarm.publish",
            started_at=T0 + timedelta(minutes=1),
        ),
        make_record(
            phase("update", waited),
            scenario="swarm.state",
            started_at=T0 + timedelta(minutes=2),
        ),
        make_record(
            phase("update"),
            scenario="swarm.state",
            params={"style": "link"},
            started_at=T0 + timedelta(minutes=3),
        ),
    ]
    rows = build_summary(records).hazards
    assert [(h.scenario, h.phase, h.kind, h.recorded) for h in rows] == [
        ("swarm.checkout", "fork", "lock_wait", 1),
        ("swarm.checkout", "remove", "lock_wait", 1),
        ("swarm.checkout", "remove", "leftovers", 1),
        ("swarm.publish", "reap", "leftovers", 1),
        ("swarm.state", "update", "lock_wait", 1),
    ]


@pytest.mark.parametrize(
    ("scenario", "phase", "hazards", "clauses"),
    [
        pytest.param(
            "swarm.state",
            "update",
            PhaseHazards(lock_wait=LOCK),
            "lock wait max 11.0 s in swarm.state at 1r·1n",
            id="state",
        ),
        pytest.param(
            "swarm.checkout",
            "remove",
            PhaseHazards(lock_wait=LOCK, leftovers=CHECKOUT_LEFT),
            "lock wait max 11.0 s in swarm.checkout at 1r·1n, "
            "removals with leftovers 2 in swarm.checkout at 1r·1n",
            id="checkout",
        ),
        pytest.param(
            "swarm.publish",
            "reap",
            PhaseHazards(leftovers=NOTHING_LEFT),
            "no leftovers",
            id="publish",
        ),
        pytest.param(
            "swarm.publish",
            "reap",
            PhaseHazards(leftovers=NOTHING_LEFT.model_copy(update={"enotempty": 3})),
            "removals with leftovers 3 in swarm.publish at 1r·1n",
            id="publish-enotempty",
        ),
    ],
)
def test_hazard_line_swarm_clauses(
    scenario: str, phase: str, hazards: PhaseHazards, clauses: str
) -> None:
    """The line of a swarm.state, swarm.checkout, or swarm.publish record gives
    the short clause of each block it records."""
    record = make_record(
        with_hazards(make_phase([(0, 10**9, 0, 4)], name=phase), hazards),
        scenario=scenario,
        path="/mnt/nfs_a",
        fs_type="nfs4",
    )
    assert lines([record]) == [
        f"hazards on nfs_a: 0 promised violations; unpromised: {clauses}"
    ]


def sqlite_records(
    params: dict[str, object], *outcomes: SqliteOutcome
) -> list[RunRecord]:
    """Return one `swarm.sqlite` record with `params` on `nfs4:/mnt/nfs_a` per
    entry of `outcomes`, a minute apart, each with that `sqlite` block."""
    phase = make_phase([(0, 10**9, 0, 4)], name="txn")
    return [
        make_record(
            with_hazards(phase, PhaseHazards(sqlite=b)),
            scenario="swarm.sqlite",
            params=params,
            started_at=T0 + timedelta(minutes=i),
            path="/mnt/nfs_a",
            fs_type="nfs4",
        )
        for i, b in enumerate(outcomes)
    ]


@pytest.mark.parametrize(
    ("params", "kinds"),
    [
        pytest.param({}, [], id="default"),
        pytest.param({"share": "private", "sessions_per_rank": 1}, [], id="one"),
        pytest.param({"share": "host"}, [("lock_wait", 0), ("sqlite", 1)], id="host"),
        pytest.param(
            {"sessions_per_rank": 2}, [("lock_wait", 0), ("sqlite", 1)], id="sessions"
        ),
    ],
)
def test_sqlite_rows_follow_the_mode(
    params: dict[str, object], kinds: list[tuple[str, int]]
) -> None:
    """A swarm.sqlite cell gets `lock_wait` and `sqlite` rows only under
    `share=host` or with `sessions_per_rank` above 1, the modes that record them,
    so a record of the default mode, from any build, gets none."""
    rows = summarize(sqlite_records(params, SQLITE)).hazards
    assert [(h.kind, h.recorded) for h in rows] == kinds


def test_sqlite_worst_repeat() -> None:
    """The worst repeat has the most busy retries, then the largest read p99, a
    repeat with a busy retry is affected, and the evidence page gives the row no
    witness."""
    retried = SQLITE.model_copy(update={"busy_retries": 3, "read_p99_ns": 500_000})
    records = sqlite_records(
        {"share": "host"},
        SQLITE,
        retried,
        retried.model_copy(update={"read_p99_ns": 600_000}),
    )
    (row,) = [h for h in summarize(records).hazards if h.kind == "sqlite"]
    text = (
        "writers 4, busy retries 3; readers 2, reads 1,234, busy retries 1, "
        "read p50 at most 210 µs, p99 at most 600 µs, max 3.10 ms; WAL up to "
        "4,120,032 B "
        "(worst of 3 repeats, in 2 of 3)"
    )
    assert (row.affected_repeats, row.text) == (2, text)
    assert (
        "<tr><td>nfs_a</td><td>swarm.sqlite</td><td>1r·1n</td><td>txn</td>"
        f"<td>sqlite</td><td>3</td><td>{text}</td><td>-</td></tr>"
    ) in re.findall(r"<tr><td>.*?</tr>", evidence_hazards(records))


def test_sqlite_worst_repeat_without_p99() -> None:
    """Of two repeats with no busy retries, one whose readers read too few times
    for a p99 ranks below one with a p99."""
    records = sqlite_records(
        {"share": "host"}, SQLITE.model_copy(update={"read_p99_ns": None}), SQLITE
    )
    (row,) = [h for h in summarize(records).hazards if h.kind == "sqlite"]
    assert row.worst == SQLITE


@pytest.mark.parametrize(
    ("retries", "line"),
    [
        (
            2,
            (
                "hazards on nfs_a: 0 promised violations; unpromised: busy retries 2 "
                "in swarm.sqlite at 1r·1n"
            ),
        ),
        (0, "hazards on nfs_a: 0 promised violations; unpromised: no busy retries"),
    ],
)
def test_sqlite_line(retries: int, line: str) -> None:
    records = sqlite_records(
        {"share": "host"}, SQLITE.model_copy(update={"busy_retries": retries})
    )
    assert lines(records) == [line]


LOCK_TEXT = (
    "lock wait p50 at most 2.03 ms, max 11.0 s; 2 waits over 1 s, 1 over 10 s; "
    "1 of 3 contenders starved (one wait at least half their time in the phase); "
    "fairness 0.72; holds p50 at most 1.02 ms"
)


@pytest.mark.parametrize(
    ("scenario", "params", "phase", "hazards", "text"),
    [
        pytest.param(
            "swarm.sqlite",
            {"share": "host"},
            "txn",
            PhaseHazards(lock_wait=LOCK, sqlite=SQLITE),
            f"ⓘ {LOCK_TEXT} · writers 4, busy retries 0; readers 2, reads 1,234, "
            "busy retries 1, read p50 at most 210 µs, p99 at most 1.90 ms, "
            "max 3.10 ms; WAL up to 4,120,032 B",
            id="sqlite-host",
        ),
        pytest.param(
            "swarm.checkout",
            {},
            "remove",
            PhaseHazards(lock_wait=LOCK, leftovers=CHECKOUT_LEFT),
            f"ⓘ {LOCK_TEXT} · ⓘ leftovers: fallbacks 2, retries 31, .nfs names 1",
            id="checkout-remove",
        ),
    ],
)
def test_numbers_table_joins_a_phases_hazard_rows(
    scenario: str,
    params: dict[str, str],
    phase: str,
    hazards: PhaseHazards,
    text: str,
) -> None:
    """A swarm.sqlite txn cell under share=host and a swarm.checkout remove cell
    each record two blocks in one phase, so the numbers row gives both rows'
    texts in the `hazards` outcome note, in kind order, each with ⓘ only when it
    counts an outcome."""
    record = make_record(
        with_hazards(make_phase([(0, 10**9, 0, 4)], name=phase), hazards),
        scenario=scenario,
        params=params,
        path="/mnt/nfs_a",
        fs_type="nfs4",
    )
    assert outcomes([record]) == {(scenario, phase): [{"hazards": text}]}
