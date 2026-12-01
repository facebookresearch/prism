# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""How the pages of `prism report --out` name broken promises and word a plan
verdict: the graphs page's verdict band, KPI tiles, Board, and pair phrase, the
evidence page's decision, the run page's Health strip, and the run index. Every
record here is synthetic."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from support import fake_dom
from support.catalog_fixtures import check, rec, report
from support.explorer_runs import built_runs
from support.node import needs_node
from test_failed_only_checks import classes, text, walk
from test_overview import view

from prism_bench.dashboard.run_page import run_view
from prism_bench.errors import ErrorKind
from prism_bench.plan.evaluate import CriterionResult
from prism_bench.record import ErrorInfo, RunRecord, SemanticsCheck
from prism_bench.summary import criteria_count, criteria_outcome


def one(scenario: str, phase: str, prop: str, checked: int, bad: int) -> RunRecord:
    """A record at 2r·2n whose one check of `prop` is promised."""
    return rec(scenario, phase, 2, 2, 50, semantics=(check(prop, True, checked, bad),))


@pytest.fixture(scope="module")
def broken(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Four promises broken on a and b at 2r·2n, from 1 in 1,000 to 600 in 1,000,
    a failed coord.replace record of a, and an unpromised append_atomic that b
    broke."""
    failed = one("coord.replace", "replace", "atomic_replace", 100, 50).model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="torn", rank=1),
        }
    )
    loose = check("append_atomic", False, 20_000, 10_000)
    return report(
        tmp_path_factory.mktemp("broken"),
        a=[one("coord.lock", "lock", "fcntl_exclusion", 1_000, 1), failed],
        b=[
            one("coord.lock", "lock", "fcntl_exclusion", 1_000, 600),
            one("metadata.create", "create", "atomic_replace", 1_000, 200),
            rec("coord.append", "append", 2, 2, 50, semantics=(loose,)),
        ],
    )


def test_band_names_three_broken_promises_by_violated_share(broken: Path) -> None:
    """The band names the promises with the largest share of violated checks
    first, 600 of 1,000 before 50 of 100 before 200 of 1,000, never by system
    name or count, and the fourth, 1 of 1,000, as `+1 more promise`."""
    ov = view(broken)["overview"]
    assert ov["verdicts"]["2r·2n"]["sentence"] == (
        "4 promises broken: fcntl_exclusion in coord.lock on b at 2r·2n, 600 of 1,000"
        " · atomic_replace in coord.replace on a at 2r·2n, 50 of 100"
        " · atomic_replace in metadata.create on b at 2r·2n, 200 of 1,000"
        " · +1 more promise"
    )


def test_posix_tile_counts_the_unpromised_properties_that_broke(broken: Path) -> None:
    """b broke append_atomic, which its mount does not promise, so the POSIX tile,
    which counts promised checks only, says so under its count."""
    ov = view(broken)["overview"]
    (posix,) = [k for k in ov["kpis"]["2r·2n"] if k["id"] == "posix"]
    assert (posix["value"], posix["note"]) == ("0 / 4", "ⓘ 1 unpromised property broke")


@needs_node
def test_run_page_health_leads_with_each_broken_promise(broken: Path) -> None:
    """b's run page Health strip opens with one red item per promised property that
    broke, over every record of the run, the largest violated share first. The record
    item that follows counts the two selected records in cells where a promise broke as
    with a kept defect, and warns."""
    page = (broken / "explorer" / "run.html").read_text()
    strip = fake_dom.dom(page, "strip", "?run=b&b=coord.lock")
    items = [(classes(n), text(n)) for n in walk(strip) if n["tag"] == "li"]
    assert items[:3] == [
        (
            ["fail"],
            "Promise broken: fcntl_exclusion in coord.lock at 2r·2n, 600 of 1,000",
        ),
        (
            ["fail"],
            "Promise broken: atomic_replace in metadata.create at 2r·2n, 200 of 1,000",
        ),
        (["warn"], "3 of 3 records finished, 2 with a kept defect"),
    ]


def test_run_index_leads_with_each_broken_promise(broken: Path) -> None:
    """The run index's Health cell of each run opens with the lines of its run page's
    red items, a's failed coord.replace record included. The record line that follows
    counts the selected records in cells with a kept defect, a's failed coord.replace
    record and its coord.lock record among them."""
    index = (broken / "explorer" / "index.html").read_text()
    cells = re.findall(r"<td>(Promise broken: .*?)</td>", index)
    assert [c.split("<br>")[:3] for c in cells] == [
        [
            "Promise broken: atomic_replace in coord.replace at 2r·2n, 50 of 100",
            "Promise broken: fcntl_exclusion in coord.lock at 2r·2n, 1 of 1,000",
            "1 of 2 records finished, 1 failed, 2 with a kept defect",
        ],
        [
            "Promise broken: fcntl_exclusion in coord.lock at 2r·2n, 600 of 1,000",
            "Promise broken: atomic_replace in metadata.create at 2r·2n, 200 of 1,000",
            "3 of 3 records finished, 2 with a kept defect",
        ],
    ]


def test_every_page_counts_a_promise_at_the_placement_that_broke(
    tmp_path: Path,
) -> None:
    """a's coord.lock broke fcntl_exclusion in 30 of 1,000 checks at 4r·1n,
    where 2 more timed out, in 10 of 10,000 at 8r·2n, and in 4 of 10,000 at
    8r·8n. It held at 2r·2n, where 5 of 2,000 checks timed out. The band at a
    placement where it broke counts that placement. The band elsewhere, the
    Health strip, the run index, and the issues register count the placement
    with the largest share of violated checks and name it, never 44 of 23,000
    over all four. Every line words the counts and timeouts alike and ends with
    the two other placements where it broke, never 2r·2n, where checks only
    timed out."""
    lock = [
        rec("coord.lock", "lock", ranks, nodes, 50, semantics=(check(*broke),))
        for ranks, nodes, broke in (
            (4, 1, ("fcntl_exclusion", True, 1_000, 30, 2)),
            (2, 2, ("fcntl_exclusion", True, 2_000, 0, 5)),
            (8, 2, ("fcntl_exclusion", True, 10_000, 10)),
            (8, 8, ("fcntl_exclusion", True, 10_000, 4)),
        )
    ]
    with built_runs() as runs:
        out = report(tmp_path, a=lock)
    band = "Promise broken: fcntl_exclusion in coord.lock on a at"
    more = "+2 more placements"
    counts = f"30 of 1,000, 2 timed out, {more}"
    worst = f"4r·1n, {counts}"
    assert {p: v["sentence"] for p, v in view(out)["overview"]["verdicts"].items()} == {
        "2r·2n": f"{band} {worst}",
        "4r·1n": f"{band} {worst}",
        "8r·2n": f"{band} 8r·2n, 10 of 10,000, {more}",
        "8r·8n": f"{band} 8r·8n, 4 of 10,000, {more}",
    }
    line = f"Promise broken: fcntl_exclusion in coord.lock at {worst}"
    (run,) = runs
    assert run_view(run).strip[0] == ("fail", line)
    index = (out / "explorer" / "index.html").read_text()
    cells = re.findall(r"<td>(Promise broken: .*?)</td>", index)
    assert [c.split("<br>")[0] for c in cells] == [line]
    summary = json.loads((out / "summary.json").read_text())
    assert [
        f["detail"] for f in summary["findings"] if f["kind"] == "promise broken"
    ] == [
        f"coord.lock fcntl_exclusion at 4r·1n: {counts}, first: rank 1 saw 41 after 40"
    ]


def test_decision_names_critical_findings_promises_first(broken: Path) -> None:
    """The evidence page names the critical findings before any tail stall, the
    broken promises first though the issues register lists a failed record
    before them, and counts the ones it leaves out."""
    page = (broken / "evidence.html").read_text()
    found = re.search(r'<p class="lede">(Critical: [^<]*)</p>', page)
    assert found
    assert found[1] == (
        "Critical: 2 promised properties broke in 2 benchmarks on a; 2 promised "
        "properties broke in 2 benchmarks on b; 1 record failed on a; and 1 more. "
        "Read the issues register before any number."
    )


def result(metric: str, verdict: str, **fields: Any) -> CriterionResult:
    """A result of job `create` at ranks 4, a criterion with `fields`, else one
    that judges the cell's records."""
    unset = dict.fromkeys(("phase", "aggregate", "observed", "op", "value", "unit"))
    return CriterionResult.model_validate(
        {
            "job": "create",
            "cell": {"ranks": 4},
            "target": "a",
            "baseline_target": None,
            "repeats": 3,
            "metric": metric,
            "verdict": verdict,
            "reason": None,
            **unset,
            **fields,
        }
    )


RATE = {"phase": "create", "aggregate": "median", "op": ">=", "unit": "ops/s"}
SLOW = result("ops_per_s", "fail", observed=40_500.0, value=100_000, **RATE)
FAST = result("ops_per_s", "pass", observed=40_500.0, value=1_000, **RATE)
NULL = result("ops_per_s", "inconclusive", value=1_000, reason="null metric", **RATE)
BROKE = result("semantics", "fail", reason="promised property violated")
TORN = result("verify", "fail", reason="verify mismatch")
UNSURE = result("semantics", "inconclusive", reason="promised property inconclusive")
UNRUN = result("records", "inconclusive", reason="missing record")
EIGHT = {"cell": {"ranks": 8}, "reason": "split target"}
SPLIT = result("records", "inconclusive", **EIGHT)
ASTRAY = result("ops_per_s", "inconclusive", value=1_000, **EIGHT, **RATE)
FIRST = "metadata.create create ops_per_s"


@pytest.mark.parametrize(
    ("results", "count", "first"),
    [
        pytest.param(
            [FAST, NULL, SLOW],
            "1 failed, 1 inconclusive, 1 passed of 3 criterion cells",
            f"{FIRST} at ranks=4: median of 3 repeats, 40,500 ops/s against >= "
            "100,000 ops/s",
            id="first-failed",
        ),
        pytest.param(
            [FAST, NULL],
            "0 failed, 1 inconclusive, 1 passed of 2 criterion cells",
            f"{FIRST} at ranks=4: median of 3 repeats, unknown against >= 1,000 "
            "ops/s, null metric",
            id="first-inconclusive",
        ),
        pytest.param(
            [FAST],
            "0 failed, 0 inconclusive, 1 passed of 1 criterion cell",
            None,
            id="passed",
        ),
        pytest.param(
            [BROKE, TORN],
            "no criteria of its own, built-in checks failed in 1 cell",
            "metadata.create semantics at ranks=4: promised property violated",
            id="built-in-failed",
        ),
        pytest.param(
            [UNSURE, TORN],
            "no criteria of its own, built-in checks failed in 1 cell",
            "metadata.create verify at ranks=4: verify mismatch",
            id="built-in-cell-once",
        ),
        pytest.param(
            [FAST, UNSURE, UNRUN],
            "0 failed, 0 inconclusive, 1 passed of 1 criterion cell, built-in checks "
            "were inconclusive in 1 cell, 1 cell has a repeat without an ok record",
            "metadata.create semantics at ranks=4: promised property inconclusive",
            id="built-in-inconclusive",
        ),
        pytest.param(
            [],
            "no criteria of its own, built-in checks passed",
            None,
            id="built-in-passed",
        ),
        pytest.param(
            [UNRUN],
            "no criteria of its own, 1 cell has a repeat without an ok record",
            None,
            id="unrun",
        ),
        pytest.param(
            [FAST, ASTRAY, UNRUN, SPLIT],
            "0 failed, 1 inconclusive, 1 passed of 2 criterion cells, 1 cell has a "
            "repeat without an ok record, 1 cell has a plan target mapped to more "
            "than one filesystem or path",
            f"{FIRST} at ranks=8: median of 3 repeats, unknown against >= 1,000 "
            "ops/s, split target",
            id="split-target",
        ),
    ],
)
def test_criteria_words(
    results: list[CriterionResult], count: str, first: str | None
) -> None:
    """The count words a plan's own criterion cells apart from the built-in
    semantics and verify checks, which count each cell once, and the cells
    without an ok record apart from those whose every repeat has one but whose
    plan target split. The outcome names the first failed result in plan
    order, else the first inconclusive one, never a `records` one, after its
    benchmark in the words of the issues register and the Dossier."""
    scenarios = {"create": "metadata.create"}
    assert criteria_count(results) == count
    assert criteria_outcome(results, scenarios) == (
        count if first is None else f"{count}; first: {first}"
    )


def lock_plan(tmp_path: Path, checked: int, bad: int, code: int) -> Path:
    """Report one coord.lock record whose promised fcntl_exclusion judged
    `checked` events with `bad` violations as `plan_report` does."""
    return plan_report(
        tmp_path, code, [one("coord.lock", "lock", "fcntl_exclusion", checked, bad)]
    )


def plan_report(tmp_path: Path, code: int, *repeats: list[RunRecord]) -> Path:
    """Report the coord.lock records of each of `repeats`, a later one a retry of
    the repeat, against a plan without criteria of its own that runs coord.lock
    at 2 ranks once per repeat, check that `prism report` exits `code`, and
    return its `--out`."""
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        "schema: prism.plan/v1\nname: p\nintent: check one lock\n"
        "targets: {a: /mnt/fixture}\njobs:\n- {name: lock, scenario: coord.lock, "
        f"target: a, ranks: 2, repeat: {len(repeats)}}}\n"
    )
    out = tmp_path / "out"
    from prism_bench.cli import main
    from prism_bench.plan.expand import expand, load_plan

    specs = [s for _, _, s in expand(load_plan(plan), require_paths=False)]
    (tmp_path / "r").mkdir()
    for spec, records in zip(specs, repeats, strict=True):
        for record in records:
            doc = record.model_copy(update={"job_id": spec.job_id}).model_dump_json()
            (tmp_path / "r" / f"{record.run_id}.json").write_text(doc)
    argv = ["report", str(tmp_path / "r"), "--plan", str(plan), "--out", str(out)]
    assert main(argv) == code
    return out


def test_band_gives_the_plan_sentence_beside_a_broken_promise(tmp_path: Path) -> None:
    """A plan without criteria of its own whose one cell broke a promise reads
    both: the broken promise, then the plan verdict, which names the failed
    built-in checks and never calls them criteria."""
    out = lock_plan(tmp_path, 1_000, 3, 5)
    sentence = view(out)["overview"]["verdicts"]["2r·2n"]["sentence"]
    assert sentence == (
        "Promise broken: fcntl_exclusion in coord.lock on a at 2r·2n, 3 of 1,000. "
        "Plan verdict: FAIL, no criteria of its own, built-in checks failed in 1 "
        "cell; first: coord.lock semantics: promised property violated"
    )


def test_built_in_check_is_named_once_and_never_a_criterion(tmp_path: Path) -> None:
    """A plan without criteria of its own whose coord.lock check broke names the
    broken promise once, as the `promise broken` finding and the Health strip's
    first item, with no plan criterion finding or strip item, and its `plan
    criteria pass` gate says that its one miss is a built-in check."""
    with built_runs() as runs:
        out = lock_plan(tmp_path, 1_000, 3, 5)
    summary = json.loads((out / "summary.json").read_text())
    assert [f["title"] for f in summary["findings"]] == [
        "1 promised property broke on a",
        "1 workload ran fewer than 3 times on a",
    ]
    (gate,) = [g for g in summary["gates"] if g["gate"] == "plan criteria pass"]
    assert (gate["state"], gate["passed"], gate["total"], gate["detail"]) == (
        "fail",
        0,
        1,
        "1 built-in check failed or inconclusive",
    )
    (run,) = runs
    strip = run_view(run).strip
    assert [words for _, words in strip if "coord.lock" in words] == [
        "Promise broken: fcntl_exclusion in coord.lock at 2r·2n, 3 of 1,000"
    ]


@pytest.mark.parametrize(
    ("checked", "bad", "code", "decision"),
    [
        pytest.param(
            1_000,
            0,
            0,
            (
                "qualification pass",
                "Every plan criterion and built-in check held on these records.",
                "The plan passes: no criteria of its own, built-in checks passed",
            ),
            id="pass",
        ),
        pytest.param(
            1_000,
            3,
            5,
            (
                "qualification fail",
                (
                    "A plan criterion or built-in check failed. The issues register "
                    "names it."
                ),
                (
                    "The plan fails: no criteria of its own, built-in checks failed "
                    "in 1 cell"
                ),
            ),
            id="fail",
        ),
        pytest.param(
            0,
            0,
            5,
            (
                "qualification inconclusive",
                "The records cannot decide the plan. The issues register names why.",
                (
                    "The plan is inconclusive: no criteria of its own, built-in "
                    "checks were inconclusive in 1 cell"
                ),
            ),
            id="inconclusive",
        ),
    ],
)
def test_evidence_class_agrees_with_a_plan_without_criteria(
    tmp_path: Path, checked: int, bad: int, code: int, decision: tuple[str, ...]
) -> None:
    """The evidence page's class and its meaning sit beside the verdict
    sentence. For a plan without criteria of its own, the meaning names the
    built-in checks that decided it, as the sentence does, and never says that a
    plan criterion held or failed alone."""
    page = (lock_plan(tmp_path, checked, bad, code) / "evidence.html").read_text()
    found = re.search(
        r"<b>(qualification \w+)</b><p>([^<]*)</p>.*?<h1>([^<]*)</h1>", page, re.DOTALL
    )
    assert found is not None
    assert found.groups() == decision


def unchecked(records: str = "") -> tuple[str, str, str]:
    """The `promise not checked` finding of a's coord.lock at 2r·2n, then
    `records`, which counts the records when some other record judged events."""
    return (
        "info",
        "1 promised property not checked on a",
        f"coord.lock fcntl_exclusion at 2r·2n: not checked{records}",
    )


@pytest.mark.parametrize(
    ("repeats", "code", "promises"),
    [
        pytest.param([[(2, 2, 0, 0)]], None, [unchecked()], id="alone"),
        pytest.param([[(2, 2, 0, 0)]], 5, [unchecked()], id="alone-plan"),
        pytest.param(
            [[(2, 2, 0, 0)], [(2, 2, 1_000, 0)]],
            None,
            [unchecked(" in 1 of 2 records")],
            id="sibling",
        ),
        pytest.param(
            [[(2, 2, 0, 0)], [(2, 2, 1_000, 0)], [(2, 2, 1_000, 0)]],
            5,
            [unchecked(" in 1 of 3 records")],
            id="sibling-plan",
        ),
        pytest.param(
            [[(4, 1, 1_000, 3)], [(2, 2, 0, 0)]],
            None,
            [
                (
                    "critical",
                    "1 promised property broke on a",
                    (
                        "coord.lock fcntl_exclusion at 4r·1n: 3 of 1,000, first: rank "
                        "1 saw 41 after 40"
                    ),
                )
            ],
            id="beside-broken",
        ),
        pytest.param([[(2, 2, 0, 0), (2, 1, 1_000, 0)]], 0, [], id="replaced-plan"),
        pytest.param(
            [[(2, 1, 1_000, 0), (2, 2, 0, 0)]], 5, [unchecked()], id="retried-plan"
        ),
    ],
)
def test_unchecked_promise_has_one_finding_with_or_without_a_plan(
    tmp_path: Path,
    repeats: list[list[tuple[int, int, int, int]]],
    code: int | None,
    promises: list[tuple[str, str, str]],
) -> None:
    """Each repeat holds coord.lock records at `(ranks, nodes)` whose promised
    fcntl_exclusion judged `checked` events with `bad` violations, reported
    without a plan when `code` is None, else against a plan that runs one job
    once per repeat and exits `code`, a later record of a repeat its retry. Each
    selected record that judged no event counts in one `promise not checked`
    item, also beside a sibling repeat that judged events, as the plan judges
    each repeat. A replaced attempt counts in no item and in no record count,
    and a property that broke at another placement reads only as broken."""
    records = [
        [
            rec(
                "coord.lock",
                "lock",
                ranks,
                nodes,
                50,
                semantics=(check("fcntl_exclusion", True, checked, bad),),
            )
            for ranks, nodes, checked, bad in repeat
        ]
        for repeat in repeats
    ]
    if code is None:
        out = report(tmp_path, a=[r for repeat in records for r in repeat])
    else:
        out = plan_report(tmp_path, code, *records)
    found = json.loads((out / "summary.json").read_text())["findings"]
    assert [
        (f["severity"], f["title"], f["detail"])
        for f in found
        if f["kind"].startswith("promise")
    ] == promises


def one_system(tmp_path: Path) -> Path:
    """a alone at 2r·2n, with three benchmarks and no plan."""
    return report(
        tmp_path,
        a=[
            rec(name, phase, 2, 2, 50)
            for name, phase in (
                ("metadata.create", "create"),
                ("metadata.stat", "stat"),
                ("data.read", "read"),
            )
        ],
    )


@needs_node
def test_one_system_reads_no_comparison_count(tmp_path: Path) -> None:
    """With one system shown, the Clean comparisons tile reads `n/a` and
    why, and pressing it keeps every scoreboard row. The Board keeps its
    fallback with a line that says why."""
    page = (one_system(tmp_path) / "explorer" / "graphs.html").read_text()
    nodes = list(walk(fake_dom.dom(page, "overview", "?")))
    tiles = [text(n) for n in nodes if n["attrs"].get("class") == "kpi"]
    assert [t for t in tiles if t.startswith("Clean comparisons")] == [
        "Clean comparisonsn/aneeds 2 systems",
    ]
    assert [text(n) for n in nodes if n["attrs"].get("class") == "sentence"] == [""]
    pressed = walk(fake_dom.dom(page, "overview", "?kpi=clean"))
    assert [text(n) for n in pressed if classes(n) == ["famrow"]] == [
        "Metadata",
        "Data",
    ]
    board = list(walk(fake_dom.dom(page, "families", "?view=board")))
    line = "Fewer than 2 systems shown, so no tile compares systems"
    assert [text(n) for n in board if n["attrs"].get("class") == "note pickline"] == [
        f"{line}; showing the featured benchmarks"
    ]


@needs_node
@pytest.mark.parametrize(
    ("loose", "phrase"),
    [
        (
            check("fcntl_exclusion", False, 1_000, 4),
            "b 2× faster than a · ⓘ fcntl_exclusion violated on b, not promised",
        ),
        (check("fcntl_exclusion", False, 1_000, timed_out=4), "b 2× faster than a"),
    ],
    ids=["violated", "timed-out"],
)
def test_pair_phrase_names_an_unpromised_break(
    tmp_path: Path, loose: SemanticsCheck, phrase: str
) -> None:
    """b's lock is faster, and its fcntl_exclusion, which its mount does not
    promise, broke or only timed out. The Dossier's pair phrase still ranks the
    two, and names the property only when it broke."""
    out = report(
        tmp_path,
        a=[rec("coord.lock", "lock", 2, 2, 50) for _ in range(3)],
        b=[rec("coord.lock", "lock", 2, 2, 100, semantics=(loose,)) for _ in range(3)],
    )
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = walk(fake_dom.dom(page, "families", "?view=bench&b=coord.lock"))
    assert [text(n) for n in nodes if classes(n) == ["note", "ratio"]] == [phrase]


CREATE_PLAN = """schema: prism.plan/v1
name: p
intent: judge creates
targets: {a: /mnt/fixture}
jobs:
- name: create
  scenario: metadata.create
  target: a
  ranks: 2
  repeat: 1
  matrix: {fsync_dir: [false, true]}
criteria:
- {job: create, phase: create, metric: ops_per_s, op: '>=', value: 100000,
   unit: ops/s, aggregate: median}
- {job: create, phase: create, metric: latency.p99_ns, op: '<=', value: 1,
   unit: s, aggregate: max}
"""


@pytest.fixture(scope="module")
def judged(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Report one metadata.create record per fsync_dir cell, of 40 creates in 1 s
    with fsync_dir false and 120 with it true, the latter with a promised
    excl_create check that broke, against a plan that asks 100,000 ops/s and a
    p99, which needs 100 ops, of at most 1 s, and return its `--out`."""
    from prism_bench.cli import main
    from prism_bench.plan.expand import expand, load_plan

    root = tmp_path_factory.mktemp("judged")
    (root / "plan.yaml").write_text(CREATE_PLAN)
    (root / "r").mkdir()
    for _, _, spec in expand(load_plan(root / "plan.yaml"), require_paths=False):
        fsync = spec.params["fsync_dir"]
        broke = (check("excl_create", True, 10, 1),) if fsync else ()
        ops = 60 if fsync else 20
        params = {"fsync_dir": fsync}
        record = rec(
            "metadata.create", "create", 2, 1, ops, params=params, semantics=broke
        )
        record = record.model_copy(update={"job_id": spec.job_id})
        (root / "r" / f"{record.run_id}.json").write_text(record.model_dump_json())
    out = root / "out"
    argv = ["report", str(root / "r"), "--plan", str(root / "plan.yaml")]
    assert main([*argv, "--out", str(out)]) == 5
    return out


LINES = [
    (
        "✗ fail",
        (
            "create ops_per_s at fsync_dir=false: median of 1 repeat, 40.0 ops/s "
            "against >= 100,000 ops/s"
        ),
    ),
    (
        "? inconclusive",
        (
            "create latency.p99_ns at fsync_dir=false: max of 1 repeat, unknown "
            "against <= 1.00 s, null metric"
        ),
    ),
    (
        "✗ fail",
        (
            "create ops_per_s at fsync_dir=true: median of 1 repeat, 120 ops/s "
            "against >= 100,000 ops/s"
        ),
    ),
    (
        "✓ pass",
        (
            "create latency.p99_ns at fsync_dir=true: max of 1 repeat, 16.7 ms "
            "against <= 1.00 s"
        ),
    ),
]
"""The badge and the line of each criterion result of the `judged` report, in
plan order: each cell's ops_per_s and p99 results."""
KEPT = (
    "✗ fail",
    (
        "metadata.create fsync_dir=true ranks=2 on a: kept excl_create broken, which "
        "no later attempt that passes undoes"
    ),
)
"""The badge and the line of the cell whose promise broke, after the criteria."""


def test_dossier_lists_every_criterion_cell(judged: Path) -> None:
    """The graphs page gives metadata.create one line per result of the plan's
    own criteria, every cell of both in plan order, with its verdict, badge,
    phase and metric, cell, aggregate over its repeats, observed value against
    the bound, and reason, then the kept defect of the cell whose promise
    broke, in place of the built-in semantics result."""
    verdicts = ["fail", "inconclusive", "fail", "pass", "fail"]
    assert view(judged)["criteria"] == {
        "metadata.create": [[v, *line] for v, line in zip(verdicts, [*LINES, KEPT])]
    }


def test_docs_quote_the_plan_verdict_of_the_band(judged: Path) -> None:
    """The band gives the broken promise and the plan verdict. docs/dashboards.md
    quotes the verdict with its criterion counts and first failed result."""
    sentence = view(judged)["overview"]["verdicts"]["2r·1n"]["sentence"]
    assert sentence == (
        "Promise broken: excl_create in metadata.create on a at 2r·1n, 1 of 10. "
        "Plan verdict: FAIL, 2 failed, 1 inconclusive, 1 passed of 4 criterion cells, "
        "built-in checks failed in 1 cell; first: metadata.create create ops_per_s "
        "at fsync_dir=false: median of 1 repeat, 40.0 ops/s against >= 100,000 ops/s"
    )
    _, verdict = sentence.split(". ", 1)
    doc = (Path(__file__).parents[2] / "docs" / "dashboards.md").read_text()
    assert f"`{verdict}`" in doc


@needs_node
def test_dossier_draws_criteria_under_the_question(judged: Path) -> None:
    """The metadata.create Dossier draws the lines in its header, each after its
    badge."""
    page = (judged / "explorer" / "graphs.html").read_text()
    nodes = list(walk(fake_dom.dom(page, "families", "?view=bench&b=metadata.create")))
    (head,) = [n for n in nodes if classes(n) == ["dhead"]]
    (listed,) = [n for n in walk(head) if classes(n) == ["criteria"]]
    items = [
        tuple(text(k) for k in li["children"])
        for li in walk(listed)
        if li["tag"] == "li"
    ]
    assert items == [*LINES, KEPT]


def test_health_strip_gives_failed_and_inconclusive_criteria(judged: Path) -> None:
    """The run page's Health strip gives each criterion finding after the
    broken promises, red for a failed one and amber for an inconclusive one,
    with its first item in the Dossier's words after the benchmark, and `First`
    only when the finding has more than one. The broken excl_create promise is
    no plan criterion, so the failed finding counts the plan's own two.
    docs/dashboards.md quotes the failed item as its example."""
    page = (judged / "explorer" / "run.html").read_text()
    found = re.search(r'id="run-views">(.*?)</script>', page, re.DOTALL)
    assert found
    (run,) = json.loads(found.group(1))["runs"]
    assert run["strip"][:3] == [
        ["fail", "Promise broken: excl_create in metadata.create at 2r·1n, 1 of 10"],
        ["fail", f"2 plan criteria failed. First: metadata.create {LINES[0][1]}"],
        ["warn", f"1 plan criterion inconclusive: metadata.create {LINES[1][1]}"],
    ]
    doc = (Path(__file__).parents[2] / "docs" / "dashboards.md").read_text()
    assert f"`2 plan criteria failed. First: metadata.create {LINES[0][1]}`" in doc


def test_evidence_rows_name_benchmark_metric_and_ledger_cell(judged: Path) -> None:
    """Each row of the evidence page's criteria table names its benchmark, its
    phase and metric, and its cell as the ledger words it, with the numbers the
    pages print."""
    page = (judged / "evidence.html").read_text()
    assert (
        "<tr><td>metadata.create</td><td>create</td><td>create ops_per_s</td>"
        "<td>fsync_dir=false</td><td>median</td><td>40.0 ops/s</td><td>&gt;=</td>"
        "<td>100,000 ops/s</td>"
    ) in page
    assert "metadata.create fsync_dir=false ranks=2" in page
