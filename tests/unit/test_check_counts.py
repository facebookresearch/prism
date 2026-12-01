# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""POSIX check counts and words as the pages of `prism report --out` print them
from one set of `semantics` rows: the scoreboard line, the Dossier's check
matrix, the run page's POSIX checks and answers, the run
index, the text report, and the issues register, each target of a run counted
apart. Every record here is synthetic."""

import io
import json
import re
from contextlib import redirect_stdout
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support import fake_dom
from support.catalog_fixtures import SECOND, check, rec, report
from support.node import needs_node
from support.records import T0, make_phase, make_record
from test_failed_only_checks import classes, text, walk
from test_overview import cells, row, view

from prism_bench.cli import main
from prism_bench.errors import ErrorKind
from prism_bench.record import ErrorInfo, RunRecord, SemanticsCheck
from prism_bench.scenarios import load_scenario
from prism_bench.summary import build_summary


def dossier(out: Path, benchmark: str, query: str = "") -> list[dict[str, Any]]:
    page = (out / "explorer" / "graphs.html").read_text()
    search = f"?view=bench&b={benchmark}{query}"
    return list(walk(fake_dom.dom(page, "families", search)))


def matrix(out: Path, benchmark: str, query: str = "") -> list[list[str]]:
    """The rows of the Dossier's check matrix, without its header."""
    nodes = dossier(out, benchmark, query)
    (table,) = [n for n in nodes if n["tag"] == "table" and "checks" in classes(n)]
    rows = [
        [text(c) for c in tr["children"]] for tr in walk(table) if tr["tag"] == "tr"
    ]
    return rows[1:]


def run_page(out: Path, element: str, benchmark: str) -> list[dict[str, Any]]:
    page = (out / "explorer" / "run.html").read_text()
    return list(walk(fake_dom.dom(page, element, f"?run=a&b={benchmark}")))


def run_checks(out: Path, benchmark: str) -> list[list[str]]:
    """The run page's POSIX checks rows, without the header."""
    nodes = run_page(out, "checks-view", benchmark)
    return [[text(c) for c in tr["children"]] for tr in nodes if tr["tag"] == "tr"][1:]


@needs_node
def test_unpromised_violation_counts_every_repeat(tmp_path: Path) -> None:
    """Five repeats check excl_create without a promise and one finds 3
    violations, so every page counts all 23,904 checks, never the 4,529 of the
    one repeat, and the matrix names the 1 run of 5 that violated it."""
    found = [(4_812, 0), (4_967, 0), (4_529, 3), (4_693, 0), (4_903, 0)]
    records = [
        rec(
            "coord.lock",
            "lock",
            2,
            2,
            50,
            params={"lock_kind": "excl_file"},
            semantics=(check("excl_create", False, n, v),),
        )
        for n, v in found
    ]
    out = report(tmp_path, a=records)
    assert matrix(out, "coord.lock") == [
        ["excl_create", "ⓘ 3 / 23,904 · in 1 of 5 runsnot promised"]
    ]
    assert [r[3:7] for r in run_checks(out, "coord.lock")] == [
        ["no", "ⓘ not promised", "23,904", "3"]
    ]
    answers = [text(n) for n in run_page(out, "answer-list", "coord.lock")]
    assert "coord.lock: violated, not promised: excl_create at 2r·2n, 3 of 23,904" in (
        answers
    )


BAND = "Promise broken: atomic_replace in coord.replace on a at 2r·2n"


@pytest.mark.parametrize(
    ("semantics", "line", "band"),
    [
        (
            (
                check("atomic_replace", True, 6),
                check("no_estale", True, 86_420),
                check("close_to_open", True, 86_420),
            ),
            "0 / 86.4k ✓",
            None,
        ),
        (
            (
                check("close_to_open", True, 1_500),
                check("atomic_replace", True, 410, 6),
            ),
            "6 / 410 ✕",
            f"{BAND}, 6 of 410",
        ),
        (
            (
                check("close_to_open", True, 2, 1),
                check("atomic_replace", True, 1_000_000, 1_000),
            ),
            "1k / 1M ✕",
            (
                "2 promises broken: close_to_open in coord.replace on a at 2r·2n, 1 of"
                f" 2 · {BAND.removeprefix('Promise broken: ')}, 1,000 of 1,000,000"
            ),
        ),
    ],
    ids=["held", "broken", "two-broken"],
)
def test_scoreboard_line_counts_the_deciding_property(
    tmp_path: Path,
    semantics: tuple[SemanticsCheck, ...],
    line: str,
    band: str | None,
) -> None:
    """Two properties that judge the same 86,420 reads count them once, as the
    one with the most checks, never the 6 of the first by name. A broken line
    counts the 410 reads of the property that broke, never them plus another
    property's 1,500 checks. Of two broken properties the line counts the one
    with the most violations, 1,000 of 1,000,000 over 1 of 2, and the verdict
    band names both, the larger share of violated checks first."""
    records = [rec("coord.replace", "replace", 2, 2, 50, semantics=semantics)]
    out = report(tmp_path, a=records)
    assert cells(row(out, "coord.replace"), "check")["a"]["text"] == line
    assert view(out)["overview"]["verdicts"]["2r·2n"]["sentence"] == band


@needs_node
def test_one_host_pass_reads_on_one_host_with_exact_counts(tmp_path: Path) -> None:
    """a's promised fcntl_exclusion held 16,843 times and b's unpromised one
    1,005 times, each on one host: the matrix prints both counts exactly and
    `on one host`, draws only a's promised pass green, and a's run page reads
    `held on one host`."""
    out = report(
        tmp_path,
        **{
            name: [
                rec(
                    "coord.lock",
                    "lock",
                    2,
                    1,
                    50,
                    params={"lock_kind": "fcntl"},
                    semantics=(check("fcntl_exclusion", promised, checked),),
                )
            ]
            for name, promised, checked in (("a", True, 16_843), ("b", False, 1_005))
        },
    )
    tds = [
        (classes(n), text(n))
        for n in dossier(out, "coord.lock")
        if n["tag"] == "td" and "check" in classes(n)
    ]
    assert tds == [
        (["check", "held", "promised"], "✓ 0 / 16,843 · on one hostpromised"),
        (["check", "held"], "✓ 0 / 1,005 · on one hostnot promised"),
    ]
    assert [r[4] for r in run_checks(out, "coord.lock")] == ["✓ held on one host"]


@needs_node
@pytest.mark.parametrize(
    ("num_nodes", "nodes", "node_hosts", "result", "cell", "hosts"),
    [
        pytest.param(
            2,
            ["h0"],
            ["h0", "h0"],
            "✓ held on one host",
            "✓ 0 / 40 · on one hostpromised",
            1,
            id="two-nodes-one-host",
        ),
        pytest.param(
            2,
            ["h0", "h1"],
            ["h0", "h1"],
            "✓ held",
            "✓ 0 / 40promised",
            2,
            id="two-hosts",
        ),
        pytest.param(
            1,
            ["h0"],
            ["h0"],
            "✓ held on one host",
            "✓ 0 / 40 · on one hostpromised",
            1,
            id="one-node",
        ),
        pytest.param(
            2, [], [], "✓ held", "✓ 0 / 40promised", 2, id="no-hosts-two-nodes"
        ),
        pytest.param(
            1,
            [],
            [],
            "✓ held on one host",
            "✓ 0 / 40 · on one hostpromised",
            1,
            id="no-hosts-one-node",
        ),
    ],
)
def test_held_check_names_one_host_on_every_page(
    tmp_path: Path,
    num_nodes: int,
    nodes: list[str],
    node_hosts: list[str],
    result: str,
    cell: str,
    hosts: int,
) -> None:
    """The pages add `on one host` to a held check on one host, and the summary
    counts distinct hosts. Both use the node count if the record names no hosts."""
    record = rec(
        "coord.lock",
        "lock",
        2,
        num_nodes,
        50,
        params={"lock_kind": "fcntl"},
        semantics=(check("fcntl_exclusion", True, 40),),
    )
    record = record.model_copy(
        update={
            "ranks": record.ranks.model_copy(
                update={"nodes": nodes, "node_hosts": node_hosts}
            )
        }
    )
    out = report(tmp_path, a=[record])
    assert [r[4] for r in run_checks(out, "coord.lock")] == [result]
    tds = [
        (classes(n), text(n))
        for n in dossier(out, "coord.lock")
        if n["tag"] == "td" and "check" in classes(n)
    ]
    assert tds == [(["check", "held", "promised"], cell)]
    badges = re.findall(
        r'<span class="badge [^"]+" title="fcntl_exclusion on [^"]*">([^<]*)</span>',
        (out / "evidence.html").read_text(),
    )
    assert badges == [result]
    assert [
        s["hosts"] for s in json.loads((out / "summary.json").read_text())["semantics"]
    ] == [hosts]


@needs_node
@pytest.mark.parametrize(
    ("runs", "query", "rows"),
    [
        (
            [(2, 1, 1_000, 0), (2, 4, 2_000, 13)],
            "",
            [
                ["atomic_replaceagents per rank 1", "✓ 0 / 1,000promised"],
                ["atomic_replaceagents per rank 4", "✕ 13 / 2,000promised"],
            ],
        ),
        (
            [(2, 4, 2_000, 13)],
            "",
            [["atomic_replace", "✕ 13 / 2,000promised"]],
        ),
        (
            [(2, 1, 1_000, 0), (8, 1, 4_000, 0), (8, 4, 9_000, 2)],
            "&place=2r%C2%B72n",
            [["atomic_replaceagents per rank 1", "✓ 0 / 1,000promised"]],
        ),
    ],
    ids=["two-levels", "one-level", "level-elsewhere"],
)
def test_agents_levels_get_a_matrix_row_each(
    tmp_path: Path,
    runs: list[tuple[int, int, int, int]],
    query: str,
    rows: list[list[str]],
) -> None:
    """agent.session ran 1 and 4 agents a rank at 2r·2n, so the matrix gives each
    level its row, and the 13 violations at 4 agents a rank never read over the
    checks of both levels. Records of one level name no level, and at 2r·2n,
    where only 8r·2n ran 4 agents a rank, the matrix draws no empty row for
    that level."""
    out = report(
        tmp_path,
        a=[
            rec(
                "agent.session",
                "steady",
                ranks,
                2,
                20,
                params={"agents_per_rank": agents},
                semantics=(check("atomic_replace", True, checked, violations),),
            )
            for ranks, agents, checked, violations in runs
        ],
    )
    assert matrix(out, "agent.session", query) == rows


@needs_node
def test_claim_stragglers_names_claims_and_counts_them_whole(tmp_path: Path) -> None:
    r = make_record(
        make_phase([(0, SECOND, 0, 1_008), (1, SECOND, 0, 992)], name="claim"),
        scenario="coord.claim",
        semantics=(check("rename_exclusive", True, 2_000),),
    ).model_copy(update={"workload": load_scenario("coord.claim").workload})
    out = report(tmp_path, a=[r])
    (ranks,) = [
        n
        for n in dossier(out, "coord.claim")
        if n["tag"] == "div"
        and any(c["tag"] == "h6" and text(c) == "Slowest ranks" for c in n["children"])
    ]
    column = [text(n["children"][4]) for n in walk(ranks) if n["tag"] == "tr"]
    assert column == ["claims", "992", "1,008"]
    assert "1,010" not in column


def test_promise_items_name_their_benchmark() -> None:
    """atomic_replace broke in agent.session and in swarm.board on one target and
    held in coord.replace: the issues register titles one property in two
    benchmarks, counts each benchmark's checks apart, its worst first, and
    leaves the held one out."""
    records = [
        make_record(
            make_phase([(0, SECOND, 0, 10)], name=phase),
            scenario=scenario,
            run_id=f"r{i}",
            semantics=(check("atomic_replace", True, checked, violations),),
        )
        for i, (scenario, phase, checked, violations) in enumerate(
            [
                ("agent.session", "steady", 64_381_207, 59),
                ("swarm.board", "visibility", 1_329, 11),
                ("coord.replace", "replace", 19_355, 0),
            ]
        )
    ]
    (found,) = [
        f for f in build_summary(records).findings if f.kind == "promise broken"
    ]
    assert (found.title, found.scopes, found.detail) == (
        "1 promised property broke in 2 benchmarks on ext4:/mnt/fixture",
        ["agent.session atomic_replace", "swarm.board atomic_replace"],
        (
            "agent.session atomic_replace at 1r·1n: 59 of 64,381,207, first: rank 1 "
            "saw 41 after 40"
        ),
    )


STALE = SemanticsCheck(
    property="atomic_replace",
    promised=True,
    checked=1_000,
    violations=100,
    example="reader 1 found no board",
    calls={"stat": 20_000, "open": 1_000, "read": 1_000},
    misses={"stat ENOENT": 100},
)
FRESH = SemanticsCheck(
    property="atomic_replace",
    promised=True,
    checked=500,
    violations=0,
    example=None,
    calls={"stat": 5_000, "open": 500, "read": 500},
)
STALE_CALLS = (
    "stat ENOENT 100 in 20,000 calls (5,000 per 1M); "
    "open ENOENT 0 in 1,000 calls; read ENOENT 0 in 1,000 calls"
)


def board(fs_type: str, path: str, minute: int, sem: SemanticsCheck) -> RunRecord:
    """A swarm.board race record of 4 ranks on 1 node on `path`, started `minute`
    minutes after T0, holding `sem`, failed with `verify_mismatch` when `sem` has
    violations."""
    start = T0 + timedelta(minutes=minute)
    broke = sem.violations > 0
    record = make_record(
        make_phase([(0, SECOND, 0, 10)] * 4, name="race", started_at=start),
        scenario="swarm.board",
        run_id=f"board-{minute}",
        started_at=start,
        path=path,
        fs_type=fs_type,
        status="failed" if broke else "ok",
        error=ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="torn", rank=1)
        if broke
        else None,
        semantics=(sem,),
    )
    return record.model_copy(update={"workload": load_scenario("swarm.board").workload})


@pytest.fixture(scope="module")
def two_targets(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """One run of swarm.board at 4r·1n on two targets, reported without `--run`:
    lustre broke atomic_replace in 100 of its 20,000 stats, and local held it in
    its 5,000. Returns the `--out` directory and the text report."""
    root = tmp_path_factory.mktemp("targets")
    (root / "records").mkdir()
    for r in (
        board("lustre", "/mnt/lustre", 0, STALE),
        board("xfs", "/mnt/local", 1, FRESH),
    ):
        (root / "records" / f"{r.run_id}.json").write_text(r.model_dump_json())
    argv = ["report", str(root / "records"), "--out", str(root / "out")]
    argv += ["--label", "lustre:/mnt/lustre=lustre", "--label", "xfs:/mnt/local=local"]
    printed = io.StringIO()
    with redirect_stdout(printed):
        assert main(argv) == 0
    return root / "out", printed.getvalue()


def test_answer_and_index_count_the_target_that_broke(
    two_targets: tuple[Path, str],
) -> None:
    """lustre broke atomic_replace and local held it at the same placement, so
    the text report's answer and the run index count lustre's 20,000 stats
    alone, never them plus local's 5,000, and name lustre."""
    out, printed = two_targets
    answer = (
        "swarm.board: target lustre: promise broken: atomic_replace at 4r·1n, "
        f"{STALE_CALLS}, in 1 failed run"
    )
    assert [line.strip() for line in printed.splitlines() if ": promise " in line] == [
        answer
    ]
    index = (out / "explorer" / "index.html").read_text()
    (health,) = re.findall(r"<td>(Promise broken: .*?)</td>", index)
    assert health.split("<br>")[:2] == [
        (
            "Promise broken: atomic_replace in swarm.board on lustre at 4r·1n, "
            f"{STALE_CALLS}"
        ),
        "1 of 2 records finished, 1 failed, 1 with a kept defect",
    ]


def test_a_check_line_names_its_target_as_the_benchmarks_lines_do(
    tmp_path: Path,
) -> None:
    """A check answer line names its target only when its benchmark's records
    name two or more, as the benchmark's part and failure lines do. swarm.board
    broke atomic_replace on lustre alone in a run that also holds a local record
    of data.write, so its line names no target, while the run index, whose lines
    span benchmarks, names lustre."""
    other = make_record(
        make_phase([(0, SECOND, 0, 10)], started_at=T0 + timedelta(minutes=1)),
        run_id="write-1",
        started_at=T0 + timedelta(minutes=1),
        path="/mnt/local",
        fs_type="xfs",
    )
    (tmp_path / "records").mkdir()
    for r in (board("lustre", "/mnt/lustre", 0, STALE), other):
        (tmp_path / "records" / f"{r.run_id}.json").write_text(r.model_dump_json())
    argv = ["report", str(tmp_path / "records"), "--out", str(tmp_path / "out")]
    argv += ["--label", "lustre:/mnt/lustre=lustre", "--label", "xfs:/mnt/local=local"]
    printed = io.StringIO()
    with redirect_stdout(printed):
        assert main(argv) == 0
    lines = [line.strip() for line in printed.getvalue().splitlines()]
    answer = (
        f"swarm.board: promise broken: atomic_replace at 4r·1n, {STALE_CALLS}, "
        "in 1 failed run"
    )
    assert [line for line in lines if ": promise " in line] == [answer]
    index = (tmp_path / "out" / "explorer" / "index.html").read_text()
    (health,) = re.findall(r"<td>(Promise broken: .*?)</td>", index)
    assert health.split("<br>")[0] == (
        "Promise broken: atomic_replace in swarm.board on lustre at 4r·1n, "
        f"{STALE_CALLS}"
    )


@needs_node
def test_run_page_gives_each_target_its_checks(two_targets: tuple[Path, str]) -> None:
    """The run page's Health strip counts lustre's checks alone and names lustre,
    and its POSIX checks give each target its own row, named in a Target column
    and in the example note."""
    out, _ = two_targets
    page = (out / "explorer" / "run.html").read_text()
    strip = walk(fake_dom.dom(page, "strip", "?b=swarm.board"))
    assert [text(n) for n in strip if n["tag"] == "li"][:2] == [
        (
            "Promise broken: atomic_replace in swarm.board on lustre at 4r·1n, "
            f"{STALE_CALLS}"
        ),
        "1 of 2 records finished, 1 failed, 1 with a kept defect",
    ]
    nodes = list(walk(fake_dom.dom(page, "checks-view", "?b=swarm.board")))
    rows = [[text(c) for c in tr["children"]] for tr in nodes if tr["tag"] == "tr"]
    assert rows == [
        [
            "Property",
            "Target",
            "Placement",
            "Cell",
            "Promised",
            "Outcome",
            "Checked",
            "Violations",
            "Timed out",
            "Misses by call",
            "Records",
        ],
        [
            "atomic_replace",
            "local",
            "4r·1n",
            "-",
            "yes",
            "✓ held on one host",
            "500",
            "0",
            "0",
            (
                "open ENOENT 0 in 500 calls; read ENOENT 0 in 500 calls; "
                "stat ENOENT 0 in 5,000 calls"
            ),
            "1 ok",
        ],
        [
            "atomic_replace",
            "lustre",
            "4r·1n",
            "-",
            "yes",
            "✕ broken",
            "1,000",
            "100",
            "0",
            STALE_CALLS,
            "1 failed",
        ],
    ]
    assert [text(n) for n in nodes if n["tag"] == "p"] == [
        "atomic_replace on lustre at 4r·1n: reader 1 found no board"
    ]


GATE_NOTE = (
    "The POSIX promises held gate counts the promised checks of an ok record that "
    "judged an event, and of any other record only those that broke or timed out."
)
"""The sentence of the run page's checks note and the graphs page's check matrix
that says what the gate counts."""


def test_check_notes_state_what_the_gate_counts(tmp_path: Path) -> None:
    """A held promised check of an `ok` record counts toward the `POSIX promises
    held` gate, and the notes under the run page's checks and the graphs page's
    check matrix say so."""
    held = rec(
        "coord.lock",
        "lock",
        2,
        2,
        1000,
        semantics=(check("fcntl_exclusion", True, 50),),
    )
    out = report(tmp_path, a=[held])
    gates = json.loads((out / "summary.json").read_text())["gates"]
    [gate] = [g for g in gates if g["gate"] == "POSIX promises held"]
    assert (gate["passed"], gate["total"]) == (1, 1)
    assert GATE_NOTE in (out / "explorer" / "run.html").read_text()
    assert GATE_NOTE in (out / "explorer" / "graphs.html").read_text()
