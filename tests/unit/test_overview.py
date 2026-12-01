# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The Overview of the graphs page: the check summaries, the clean set, ranking,
the shades and ties, the pair phrase, the coverage reasons, the KPI tiles, the
verdict band, and, under node, the rail, the keys, and the URL it keeps."""

import itertools
import json
import re
from collections.abc import Iterable, Iterator
from datetime import timedelta
from itertools import permutations
from pathlib import Path
from typing import Any, Literal

import pytest
from support import catalog_fixtures, fake_dom
from support.catalog_fixtures import (
    graphs_report,
    identity_records,
    repeats,
    replicate,
    view_of,
)
from support.catalog_fixtures import report as catalog_report
from support.node import find_node, needs_node
from support.records import T0, make_phase, make_record, ran_job
from test_board_placements import no_latency

from prism_bench.cli import main
from prism_bench.dashboard import graphs_page
from prism_bench.dashboard import overview as overview_module
from prism_bench.dashboard.catalog import RAIL_FAMILIES
from prism_bench.dashboard.chart_rules import moved, parts_of
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.overview import (
    Placement,
    ScoreRow,
    default_placement,
)
from prism_bench.errors import ErrorKind
from prism_bench.plan.evaluate import confounds
from prism_bench.plan.expand import expand
from prism_bench.plan.model import NeighborSpec, QualificationPlan
from prism_bench.record import (
    ErrorInfo,
    ModuleIdentity,
    NodeFacts,
    NodeMount,
    RevisitRecord,
    RunRecord,
    ScanLatency,
    SemanticsCheck,
)
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.summary import (
    Aggregate,
    CellRow,
    ReplicationMetric,
    ReplicationRow,
    ReplicationState,
    Summary,
    build_summary,
    lead_groups,
    target_identity,
)

FIO_MIXED = Path(__file__).resolve().parents[1] / "fixtures/records/fio-mixed.json"
_HOUR = iter(range(10_000))


def rec(
    scenario: str,
    phase: str,
    ranks: int,
    nodes: int,
    ops: int,
    fs: str,
    *,
    platform: str = "Linux",
    semantics: tuple[SemanticsCheck, ...] = (),
    skipped: bool = False,
) -> RunRecord:
    """A record of `scenario` whose ranks each run `ops` ops in 1 s, on `nodes`
    nodes, on a target of type `fs`, with its own start hour."""
    start = T0 + timedelta(hours=next(_HOUR))
    per = ranks // nodes
    r = make_record(
        make_phase(
            [(i // per, 10**9, 0, ops) for i in range(ranks)],
            name=phase,
            started_at=start,
        ),
        scenario=scenario,
        run_id=f"{scenario}-{start:%Y%m%dT%H%M%SZ}-00000000",
        started_at=start,
        fs_type=fs,
        semantics=semantics,
        status="skipped" if skipped else "ok",
        error=ErrorInfo(kind=ErrorKind.MISSING_DEPENDENCY, message="no", rank=0)
        if skipped
        else None,
    )
    return r.model_copy(
        update={"tool": r.tool.model_copy(update={"platform": platform})}
    )


def check(
    prop: str, promised: bool, checked: int, violations: int, timed_out: int = 0
) -> SemanticsCheck:
    return SemanticsCheck(
        property=prop,  # type: ignore[arg-type]
        promised=promised,
        checked=checked,
        violations=violations,
        example=None,
        timed_out=timed_out,
    )


def system(name: str) -> list[RunRecord]:
    """The records of system `name`: metadata.create at 2r·2n and 8r·2n, a at
    8r·8n too, coord.lock with checks on its first repeat, and the rows the rules
    below read."""
    fs = {"a": "ext4", "b": "xfs", "c": "btrfs"}[name]
    plat = "Linux-6" if name == "c" else "Linux"
    rate = {"a": 5000, "b": 2500, "c": 1250}[name]
    out = []
    for i in range(3):
        out.append(rec("metadata.create", "create", 2, 2, rate, fs, platform=plat))
        out.append(rec("metadata.create", "create", 8, 2, rate, fs, platform=plat))
        lock = {
            "a": check("fcntl_exclusion", True, 167000, 0),
            "b": check("fcntl_exclusion", True, 54000, 2),
            "c": check("fcntl_exclusion", False, 1000, 3),
        }[name]
        lock_ops = {"a": 1000, "b": 2000, "c": 500}[name]
        checks = (lock,) if i == 0 else ()
        out.append(rec("coord.lock", "lock", 2, 2, lock_ops, fs, semantics=checks))
        if name != "c":
            out.append(rec("metadata.delete", "delete", 2, 2, rate, fs))
        if name != "a":
            out.append(rec("metadata.mkdir", "mkdir", 2, 2, rate, fs))
    if name == "a":
        out += [rec("metadata.create", "create", 8, 8, rate, fs) for _ in range(3)]
        out += [rec("metadata.stat", "stat", 2, 2, rate, fs) for _ in range(3)]
        out += [rec("selftest.sleep", "sleep", 2, 2, 100, fs) for _ in range(3)]
    if name == "c":
        out.append(rec("metadata.delete", "delete", 2, 2, 1, fs, skipped=True))
    for _ in range(2):
        out.append(rec("metadata.rename", "rename", 2, 2, rate, fs))
    return out


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Runs a, b, and c, in that order, through `prism report --out`, with every
    cell replicated, and only the files that `graphs_report` writes."""
    runs = {name: system(name) for name in "abc"}
    return replicate(graphs_report(tmp_path_factory.mktemp("overview"), **runs))


def view(out: Path) -> dict[str, Any]:
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page, re.DOTALL)
    assert found
    return dict(json.loads(found.group(1)))


def row(out: Path, benchmark: str, place: str = "2r·2n") -> dict[str, Any]:
    return next(
        r for r in view(out)["overview"]["boards"][place] if r["benchmark"] == benchmark
    )


def cells(r: dict[str, Any], key: str) -> dict[str, Any]:
    return {c["system"]: c[key] for c in r["cells"]}


def charts(expr: str) -> Any:
    """Return the JSON value of `expr` that node computes after loading chart.js."""
    if find_node() is None:
        pytest.skip("needs node: set PRISM_NODE or put node on PATH")
    return fake_dom.charts(expr)


def shades(found: dict[str, Any], direction: str) -> dict[str, int]:
    """Return the q step of each of `found`, by name, as `charts.shadeSteps`
    ranks them for the page."""
    (steps,) = shades_of([found], direction)
    return steps


def shades_of(rows: Iterable[dict[str, Any]], direction: str) -> list[dict[str, int]]:
    """Return `shades` of each of `rows`, from one run of node."""
    calls = [
        json.dumps(
            [
                [n, a.model_dump() if isinstance(a, Aggregate) else a]
                for n, a in r.items()
            ]
        )
        for r in rows
    ]
    lower = json.dumps(direction == "lower")
    found = charts(f"[{', '.join(f'charts.shadeSteps({c}, {lower})' for c in calls)}]")
    return [dict(steps) for steps in found]


def shaded(r: dict[str, Any], key: str) -> dict[str, Any]:
    """Return row r's view of the shown systems `key` as the page reads it: the
    confounds and the q step of each cell the view ranks."""
    v = view_of(r, *key.split("|"))
    assert v is not None
    found = {c["system"]: c["agg"] for c in r["cells"] if c["system"] in v["members"]}
    steps = shades(found, "lower" if r["lower"] else "higher")
    return {"confounds": v["confounds"], "shades": steps}


def test_rule_20_check_summaries_read_the_records(report: Path) -> None:
    """Promised 0 of 167,000, promised 2 of 54,000, and unpromised 3 of 1,000."""
    lock = row(report, "coord.lock")
    assert cells(lock, "check") == {
        "a": {
            "glyph": "✓",
            "text": "0 / 167k ✓",
            "detail": "",
            "property": "",
            "where": [],
        },
        "b": {
            "glyph": "✕",
            "text": "2 / 54k ✕",
            "detail": "fcntl_exclusion: 2 of 54,000",
            "property": "fcntl_exclusion",
            "where": [],
        },
        "c": {
            "glyph": "ⓘ",
            "text": "3 / 1k ⓘ",
            "detail": "fcntl_exclusion: 3 of 1,000",
            "property": "fcntl_exclusion",
            "where": [],
        },
    }


@pytest.mark.parametrize(
    ("semantics", "expected"),
    [
        ((check("fcntl_exclusion", True, 0, 0),), ("?", "not checked")),
        (
            (
                check("fcntl_exclusion", True, 0, 0),
                check("close_to_open", False, 1000, 0),
            ),
            ("?", "not checked"),
        ),
        (
            (
                check("fcntl_exclusion", True, 1000, 0),
                check("close_to_open", False, 500, 0),
            ),
            ("✓", "0 / 3k ✓"),
        ),
    ],
    ids=["only_promised", "unpromised_checked", "promised_checked"],
)
def test_rule_20_held_reads_the_promised_rows(
    tmp_path: Path, semantics: tuple[SemanticsCheck, ...], expected: tuple[str, str]
) -> None:
    """Over 3 repeats: a promise that checked nothing reads `not checked`, even
    when an unpromised property checked 1,000 events cleanly, and a held line
    counts the promised 3,000 events, not the unpromised 1,500."""
    (tmp_path / "a").mkdir()
    for _ in range(3):
        r = rec("coord.lock", "lock", 2, 2, 1000, "ext4", semantics=semantics)
        (tmp_path / "a" / f"{r.run_id}.json").write_text(r.model_dump_json())
    assert (
        main(
            [
                "report",
                "--run",
                f"a={tmp_path / 'a'}",
                "--out",
                str(tmp_path / "out"),
                "--json",
            ]
        )
        == 0
    )
    lock = row(tmp_path / "out", "coord.lock")
    glyph, text = expected
    assert cells(lock, "check") == {
        "a": {"glyph": glyph, "text": text, "detail": "", "property": "", "where": []}
    }


def test_rule_21_every_checked_benchmark_has_a_glyph(report: Path) -> None:
    rail = {r["name"]: r["check"] for r in view(report)["overview"]["rail"]}
    assert rail["coord.lock"] == "✕"
    assert {n for n, g in rail.items() if g != "—"} == {"coord.lock"}


def test_rule_22_a_broken_promise_gets_no_fill(report: Path) -> None:
    """b has the lowest p99, 0.5 ms, and a promised violation: it keeps its value
    and gets no shade, and a and c share the clean set's two steps."""
    lock = row(report, "coord.lock")
    assert cells(lock, "critical") == {"a": False, "b": True, "c": False}
    assert cells(lock, "value")["b"] == "500 µs"
    assert shaded(lock, "a|b|c")["shades"] == {"a": 5, "c": 1}


def test_rule_22_a_promised_timeout_fails_the_promise(tmp_path: Path) -> None:
    """b's promised check has 7 timeouts and no violation, so it fails the `POSIX
    promises held` gate, critical and unfilled, but reads inconclusive, `!` and
    `timed out`, in its cell and the verdict band, never the broken glyph `✕`
    or the word broken."""
    argv = ["report"]
    for name, fs, timed_out in (("a", "ext4", 0), ("b", "xfs", 7)):
        (tmp_path / name).mkdir()
        for i in range(3):
            sem = () if i else (check("fcntl_exclusion", True, 5000, 0, timed_out),)
            r = rec("coord.lock", "lock", 2, 2, 1000, fs, semantics=sem)
            (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    assert main([*argv, "--out", str(tmp_path / "out"), "--json"]) == 0
    replicate(tmp_path / "out")
    lock = row(tmp_path / "out", "coord.lock")
    assert cells(lock, "check") == {
        "a": {
            "glyph": "✓",
            "text": "0 / 5k ✓",
            "detail": "",
            "property": "",
            "where": [],
        },
        "b": {
            "glyph": "!",
            "text": "7 / 5k ! timed out",
            "detail": "fcntl_exclusion: 0 of 5,000, 7 timed out",
            "property": "",
            "where": [],
        },
    }
    assert cells(lock, "critical") == {"a": False, "b": True}
    assert shaded(lock, "a|b")["shades"] == {"a": 3}
    ov = view(tmp_path / "out")["overview"]
    assert ov["verdicts"][ov["default"]]["sentence"] == (
        "Promise inconclusive: fcntl_exclusion in coord.lock on b at 2r·2n, 7 of "
        "5,000 checks timed out; the property was not observed to break"
    )


def layouts(
    tmp_path: Path,
    broken: tuple[int, ...],
    wide: int = 0,
    promised: bool = True,
    failed: bool = False,
    held: tuple[int, ...] = (),
    far: bool = False,
) -> Path:
    """A report of metadata.create on a and b at 2r·2n, 3 repeats of each
    `layout`, b's `private` repeats with an atomic_replace check of 1000 events,
    `promised` or not, and the violations of `broken`, one per repeat, and with
    `wide`, the same at 8r·2n with `wide` violations each. With `failed`, each
    of those repeats with a violation failed on it with `verify_mismatch`. With
    `held`, b's `shared` repeats each hold a promised atomic_replace check of
    1000 events with the timeouts of `held`, one per repeat. With `far`, a also
    runs each layout at 8r·2n and b runs metadata.stat there. The headline row reads
    `layout shared`."""
    argv = ["report"]
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="torn", rank=0)
    for name, fs in (("a", "ext4"), ("b", "xfs")):
        (tmp_path / name).mkdir()
        places = (2, 8) if wide or (far and name == "a") else (2,)
        for i, ranks in itertools.product(range(3), places):
            for layout in ("shared", "private"):
                bad = name == "b" and layout == "private"
                n = broken[i] if ranks == 2 else wide
                sem = (check("atomic_replace", promised, 1000, n),) if bad else ()
                if held and name == "b" and layout == "shared":
                    sem = (check("atomic_replace", True, 1000, 0, held[i]),)
                r = rec("metadata.create", "create", ranks, 2, 1000, fs, semantics=sem)
                r = r.model_copy(update={"params": {**r.params, "layout": layout}})
                if failed and bad and n:
                    r = r.model_copy(update={"status": "failed", "error": error})
                (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        if far and name == "b":
            r = rec("metadata.stat", "stat", 8, 2, 1000, fs)
            (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    assert main([*argv, "--out", str(tmp_path / "out"), "--json"]) == 0
    return tmp_path / "out"


@needs_node
@pytest.mark.parametrize("failed", [False, True], ids=["ok", "failed"])
def test_a_promise_broken_in_another_variant_marks_the_row_and_names_it(
    tmp_path: Path, failed: bool
) -> None:
    """b breaks its promise only in its `layout private` repeats, so the
    headline row's b cell, `layout shared`, whose records have no checks, is
    critical with b's count over every repeat at the placement, its line,
    tooltip, and Board claim name `layout private`, and the rail's glyph is ✕,
    as the Dossier's matrix reads. The `layout private` row's own records broke
    it, so its line names no variant, also when they all failed and left that
    row no cell of b."""
    out = layouts(tmp_path, (3, 1, 4), failed=failed)
    create = row(out, "metadata.create")
    assert create["variant_words"] == ["layout shared"]
    assert cells(create, "check") == {
        "a": None,
        "b": {
            "glyph": "✕",
            "text": "8 / 3k ✕",
            "detail": "atomic_replace: 8 of 3,000",
            "property": "atomic_replace",
            "where": ["layout private"],
        },
    }
    assert cells(create, "critical") == {"a": False, "b": True}
    page = (out / "explorer" / "graphs.html").read_text()
    rail = list(walk(dom(page, "?b=metadata.create", "rail")))
    (item,) = [
        n
        for n in rail
        if n["attrs"].get("class") == "rail-row"
        and n["attrs"].get("data-name") == "metadata.create"
    ]
    glyphs = [text(n) for n in walk(item) if n["attrs"].get("class") == "glyph"]
    assert glyphs == ["✕"]
    board = list(walk(dom(page, "?open=metadata.create", "overview")))
    lines = [
        (text(n), n["attrs"]["title"])
        for n in board
        if n["attrs"].get("class") == "l2 crit"
    ]
    assert lines == [
        ("layout private: 8 / 3k ✕", "layout private:\natomic_replace: 8 of 3,000"),
        ("promise broken 8 / 3k ✕", "atomic_replace: 8 of 3,000"),
    ]
    tiles = walk(dom(page, "?view=board&pick=metadata.create", "families"))
    claims = [text(n) for n in tiles if n["attrs"].get("class") == "claim"]
    assert claims == ["Promise broken: atomic_replace on b in layout private"]


@needs_node
def test_a_line_that_names_a_variant_counts_only_its_records(tmp_path: Path) -> None:
    """b's `layout shared` repeats each hold a promised atomic_replace check of
    1000 events, the first with 7 timeouts, and its `layout private` repeats
    break it 3, 1, and 4 times. The headline row's b cell names `layout private`
    and counts only those repeats' 3,000 checks, not the checks and timeouts of
    its own repeats."""
    out = layouts(tmp_path, (3, 1, 4), held=(7, 0, 0))
    assert cells(row(out, "metadata.create"), "check")["b"] == {
        "glyph": "✕",
        "text": "8 / 3k ✕",
        "detail": "atomic_replace: 8 of 3,000",
        "property": "atomic_replace",
        "where": ["layout private"],
    }
    page = (out / "explorer" / "graphs.html").read_text()
    board = list(walk(dom(page, "?open=metadata.create", "overview")))
    lines = [
        (text(n), n["attrs"]["title"])
        for n in board
        if n["attrs"].get("class") == "l2 crit"
    ]
    assert lines == [
        ("layout private: 8 / 3k ✕", "layout private:\natomic_replace: 8 of 3,000"),
        ("promise broken 8 / 3k ✕", "atomic_replace: 8 of 3,000"),
    ]


@needs_node
def test_the_nearest_placement_names_the_variant_that_broke_it(
    tmp_path: Path,
) -> None:
    """b breaks its promise in its `layout private` repeats at 2r·2n, and only a
    runs metadata.create at 8r·2n. There b's `layout shared` cell has no record, and its
    fill names `layout private` in place of `promise broken`, as its tooltip does.
    The `layout private` row's own records broke the promise, so its fill reads
    `promise broken`."""
    out = layouts(tmp_path, (3, 1, 4), far=True)
    page = (out / "explorer" / "graphs.html").read_text()
    board = list(walk(dom(page, "?place=8r·2n&open=metadata.create", "overview")))
    lines = [
        (text(n), n["attrs"]["title"])
        for n in board
        if n["attrs"].get("class") == "l2 crit"
    ]
    nearest = "no record at 8r·2n; the nearest placement with a broken promise is 2r·2n"
    assert lines == [
        (
            "no record here · 2r·2n: layout private ✕",
            f"{nearest}\nlayout private:\natomic_replace: 8 of 3,000",
        ),
        (
            "no record here · 2r·2n: promise broken ✕",
            f"{nearest}\natomic_replace: 8 of 3,000",
        ),
    ]


@needs_node
def test_a_broken_claim_names_the_property_its_line_counts(tmp_path: Path) -> None:
    """Each of b's coord.lock repeats breaks close_to_open once and then
    fcntl_exclusion 5 times, so b's line counts fcntl_exclusion, the property
    with the most violations, and the Board's claim names that property, not
    the first one its records list."""
    argv = ["report"]
    sem = (
        check("close_to_open", True, 1000, 1),
        check("fcntl_exclusion", True, 1000, 5),
    )
    for name, fs, checks in (("a", "ext4", ()), ("b", "xfs", sem)):
        (tmp_path / name).mkdir()
        for _ in range(3):
            r = rec("coord.lock", "lock", 2, 2, 1000, fs, semantics=checks)
            (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    assert main([*argv, "--out", str(tmp_path / "out"), "--json"]) == 0
    lock = cells(row(tmp_path / "out", "coord.lock"), "check")["b"]
    assert (lock["text"], lock["property"]) == ("15 / 3k ✕", "fcntl_exclusion")
    page = (tmp_path / "out" / "explorer" / "graphs.html").read_text()
    tiles = walk(dom(page, "?view=board&pick=coord.lock", "families"))
    claims = [text(n) for n in tiles if n["attrs"].get("class") == "claim"]
    assert claims == ["Promise broken: fcntl_exclusion on b"]


@needs_node
def test_the_rail_glyph_reads_the_variant_rows(tmp_path: Path) -> None:
    """b's unpromised violations sit in its `layout private` variant, beside a
    headline row with no checks, so the rail's glyph is `ⓘ`, not `—`."""
    out = layouts(tmp_path, (3, 0, 4), promised=False)
    assert cells(row(out, "metadata.create"), "check") == {"a": None, "b": None}
    page = (out / "explorer" / "graphs.html").read_text()
    (item,) = [
        n
        for n in walk(dom(page, "", "rail"))
        if n["attrs"].get("data-name") == "metadata.create"
    ]
    glyphs = [text(n) for n in walk(item) if n["attrs"].get("class") == "glyph"]
    assert glyphs == ["ⓘ"]


def test_the_broken_promise_sentence_counts_every_repeat(tmp_path: Path) -> None:
    """The verdict sentence at each placement counts b's atomic_replace over its
    3 repeats there, 3 + 0 + 4 of 3 x 1000 at 2r·2n and 3 x 9 at 8r·2n, as the
    Dossier's check matrix does, never the worst repeat's 4 of 1000, and never
    the other placement's larger count, which it notes as `+1 more placement`."""
    ov = view(layouts(tmp_path, (3, 0, 4), wide=9))["overview"]
    assert {p: v["sentence"] for p, v in ov["verdicts"].items()} == {
        "2r·2n": "Promise broken: atomic_replace in metadata.create on b at 2r·2n, "
        "7 of 3,000, +1 more placement",
        "8r·2n": "Promise broken: atomic_replace in metadata.create on b at 8r·2n, "
        "27 of 3,000, +1 more placement",
    }


BROKEN_AT_8R = (
    "Promise broken: atomic_replace in metadata.create on b at 8r·2n, 3 of 1,200"
)


@pytest.mark.parametrize(
    ("near", "at_2r", "at_8r"),
    [
        (check("atomic_replace", True, 40, 0, 2), BROKEN_AT_8R, BROKEN_AT_8R),
        (
            check("atomic_replace", True, 40, 1),
            (
                "Promise broken: atomic_replace in metadata.create on b at 2r·2n, "
                "1 of 40, +1 more placement"
            ),
            f"{BROKEN_AT_8R}, +1 more placement",
        ),
    ],
    ids=["timed-out-here", "broken-here"],
)
def test_verdict_band_leads_with_a_broken_promise(
    tmp_path: Path, near: SemanticsCheck, at_2r: str, at_8r: str
) -> None:
    """b's atomic_replace broke at 8r·2n, 1 of 400 in each of 3 repeats, and at
    2r·2n its first repeat holds `near`. The band names a broken group before one
    at the shown placement, so at 2r·2n it never reads inconclusive beside b's
    `promise broken` finding, and among broken groups it names the shown one,
    with `+1 more placement` when the promise also broke at the other one."""
    argv = ["report"]
    for name, fs in (("a", "ext4"), ("b", "xfs")):
        (tmp_path / name).mkdir()
        for i, ranks in itertools.product(range(3), (2, 8)):
            sem: tuple[SemanticsCheck, ...] = ()
            if name == "b" and ranks == 8:
                sem = (check("atomic_replace", True, 400, 1),)
            elif name == "b" and i == 0:
                sem = (near,)
            r = rec("metadata.create", "create", ranks, 2, 1000, fs, semantics=sem)
            (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    assert main([*argv, "--out", str(tmp_path / "out"), "--json"]) == 0
    ov = view(tmp_path / "out")["overview"]
    assert {p: v["sentence"] for p, v in ov["verdicts"].items()} == {
        "2r·2n": at_2r,
        "8r·2n": at_8r,
    }


def test_a_check_that_counts_calls_reads_misses_over_that_calls_count(
    tmp_path: Path,
) -> None:
    """b's atomic_replace check counts its readers' calls, and every violation is
    a stat that found no board, so its cell reads the stat misses over the stat
    calls, 4,750 of 47,500,000, and the verdict sentence gives each syscall's
    misses over its own calls, never 4,750 over the 7,004,750 judged reads."""
    argv = ["report"]
    counted = check("atomic_replace", True, 7_004_750, 4_750).model_copy(
        update={
            "calls": {"stat": 47_500_000, "open": 7_000_000, "read": 7_000_000},
            "misses": {"stat ENOENT": 4_750, "open ENOENT": 0, "read ENOENT": 0},
        }
    )
    for name, fs, sem in (("a", "ext4", ()), ("b", "xfs", (counted,))):
        (tmp_path / name).mkdir()
        r = rec("metadata.create", "create", 2, 2, 1000, fs, semantics=sem)
        (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    assert main([*argv, "--out", str(tmp_path / "out"), "--json"]) == 0
    out = tmp_path / "out"
    assert cells(row(out, "metadata.create"), "check") == {
        "a": None,
        "b": {
            "glyph": "✕",
            "text": "4.75k / 47.5M stat ✕",
            "detail": "atomic_replace: stat ENOENT 4,750 in 47,500,000 calls "
            "(100 per 1M); open ENOENT 0 in 7,000,000 calls; read ENOENT 0 in "
            "7,000,000 calls",
            "property": "atomic_replace",
            "where": [],
        },
    }
    sentences = {p: v["sentence"] for p, v in view(out)["overview"]["verdicts"].items()}
    assert sentences == {
        "2r·2n": "Promise broken: atomic_replace in metadata.create on b at 2r·2n, "
        "stat ENOENT 4,750 in 47,500,000 calls (100 per 1M); open ENOENT 0 in "
        "7,000,000 calls; read ENOENT 0 in 7,000,000 calls"
    }


@pytest.mark.parametrize(
    ("direction", "spreads", "expected"),
    [
        (
            "higher",
            [(41.2e3, 38e3, 44e3), (17.1e3, 16e3, 18e3), (16.5e3, 15e3, 17.5e3)],
            {"a": 5, "b": 1, "c": 1},
        ),
        (
            "lower",
            [(41.2e3, 38e3, 44e3), (17.1e3, 16e3, 18e3), (16.5e3, 15e3, 17.5e3)],
            {"a": 1, "b": 5, "c": 5},
        ),
        ("higher", [(10, 5, 15), (12, 9, 20), (14, 13, 30)], {"a": 3, "b": 3, "c": 3}),
        ("higher", [(10, 9, 11), (20, 19, 21), (30, 29, 31)], {"a": 1, "b": 3, "c": 5}),
        (
            "higher",
            [(10, 9, 13), (12, 11, 15), (14, 14.5, 17)],
            {"a": 3, "b": 3, "c": 3},
        ),
        ("higher", [(10, 5, 20), (25, 20, 30)], {"a": 3, "b": 3}),
        (
            "higher",
            [(10, 9, 11), (12, 11.5, 12.5), (20, 0, 25)],
            {"a": 3, "b": 3, "c": 3},
        ),
    ],
)
def test_rule_23_ties_share_a_shade(
    direction: Any, spreads: list[tuple[float, float, float]], expected: dict[str, int]
) -> None:
    """b and c overlap, so two groups: a q5, b and c q1. Overlap chains: c
    overlaps b, b overlaps a, a and c do not, one group. Ranges that touch at 20
    overlap. c's 0-25 joins a and b, which do not overlap each other."""
    found = {
        n: Aggregate(median=m, min=lo, max=hi) for n, (m, lo, hi) in zip("abc", spreads)
    }
    assert shades(found, direction) == expected


@pytest.mark.parametrize(
    ("direction", "low", "expected"),
    [
        ("higher", 1, {"x": 3, "y": 3, "z": 3}),
        ("lower", 1, {"x": 3, "y": 3, "z": 3}),
        ("higher", 9, {"x": 5, "y": 3, "z": 1}),
        ("lower", 9, {"x": 1, "y": 3, "z": 5}),
    ],
)
def test_rule_23_overlap_groups_span_the_row(
    direction: Any, low: float, expected: dict[str, int]
) -> None:
    """Medians 30, 20, 10 with ranges 29-31, 19-21, and `low`-40 or 9-11. The
    wide 1-40 range overlaps both others though their medians are not adjacent,
    so the row is one group; disjoint ranges keep three steps. Every input order
    gives the same steps."""
    spreads = {
        "x": (30, 29, 31),
        "y": (20, 19, 21),
        "z": (10, low, 40 if low == 1 else 11),
    }
    orders = [
        {
            n: Aggregate(median=spreads[n][0], min=spreads[n][1], max=spreads[n][2])
            for n in order
        }
        for order in permutations(spreads)
    ]
    assert shades_of(orders, direction) == [expected] * 6


@pytest.mark.parametrize(
    ("low", "expected"),
    [(1, {"x": 3, "y": 3, "z": 3}), (9, {"x": 5, "y": 3, "z": 1})],
)
def test_rule_23_report_shades_overlap_groups_over_the_row(
    tmp_path: Path, low: int, expected: dict[str, int]
) -> None:
    """Through `prism report`, metadata.create repeats at 29k, 30k, and 31k
    creates/s on x, 19k to 21k on y, and z at 10k median with `low`k to 40k or
    9k to 11k: z's wide range overlaps x and y, so one shade; disjoint ranges
    keep three."""
    rates = {
        "x": (29, 30, 31),
        "y": (19, 20, 21),
        "z": (low, 10, 40 if low == 1 else 11),
    }
    out = catalog_fixtures.report(
        tmp_path,
        **{
            name: [
                catalog_fixtures.rec("metadata.create", "create", 2, 2, k * 500)
                for k in ks
            ]
            for name, ks in rates.items()
        },
    )
    replicate(out)
    assert shaded(row(out, "metadata.create"), "x|y|z")["shades"] == expected


def test_rule_23_shades_only_the_clean_set(report: Path) -> None:
    """c differs from a in `tool.platform`, so only a and b are clean at 8r·2n,
    and the view names the platform."""
    create = row(report, "metadata.create", "8r·2n")
    assert shaded(create, "a|b|c") == {
        "confounds": ["tool.platform"],
        "shades": {"a": 5, "b": 1},
    }


US, MS, MBS = 1e3, 1e6, 1e6


@pytest.mark.parametrize(
    ("a", "b", "lower", "groups"),
    [
        # Corpus coord.lock latency p99 at 2r·1n: btrfs 30.9-333 µs holds tmpfs's
        # 70.7-110 µs, so the 2.68x median ratio is no lead.
        (
            (107 * US, 70.7 * US, 110 * US),
            (287 * US, 30.9 * US, 333 * US),
            True,
            [["btrfs", "tmpfs"]],
        ),
        (
            (129 * US, 118 * US, 140 * US),
            (243 * US, 203 * US, 286 * US),
            True,
            [["tmpfs"], ["btrfs"]],
        ),
        # Corpus checkpoint.dcp_load latency max at 2r·1n and 1r·1n.
        (
            (454 * MS, 409 * MS, 505 * MS),
            (403 * MS, 372 * MS, 466 * MS),
            True,
            [["btrfs", "tmpfs"]],
        ),
        (
            (446 * MS, 425 * MS, 938 * MS),
            (330 * MS, 326 * MS, 381 * MS),
            True,
            [["btrfs"], ["tmpfs"]],
        ),
        # Corpus checkpoint.dcp_load_full throughput per node at 2r·1n, higher
        # better, and a disjoint pair either way round.
        (
            (11.3 * MBS, 10 * MBS, 11.9 * MBS),
            (11.6 * MBS, 11.5 * MBS, 12.6 * MBS),
            False,
            [["btrfs", "tmpfs"]],
        ),
        (
            (40e3, 38e3, 44e3),
            (17e3, 16e3, 18e3),
            False,
            [["tmpfs"], ["btrfs"]],
        ),
        (
            (17e3, 16e3, 18e3),
            (40e3, 38e3, 44e3),
            False,
            [["btrfs"], ["tmpfs"]],
        ),
        # Ranges that touch overlap.
        (
            (10, 5, 20),
            (25, 20, 30),
            False,
            [["btrfs", "tmpfs"]],
        ),
    ],
)
def test_lead_groups_tie_overlapping_ranges(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    lower: bool,
    groups: list[list[str]],
) -> None:
    """`charts.leadGroups`, the one rule of a lead, and its Python port
    `summary.lead_groups` tie a pair whose min-max ranges overlap in one group
    and put the better of a disjoint pair first."""
    pair = [
        ["tmpfs", dict(zip(("median", "min", "max"), a))],
        ["btrfs", dict(zip(("median", "min", "max"), b))],
    ]
    values = {
        name: Aggregate(median=x[0], min=x[1], max=x[2])
        for name, x in (("tmpfs", a), ("btrfs", b))
    }
    assert [sorted(g) for g in lead_groups(values, lower)] == groups
    expr = f"charts.leadGroups({json.dumps(pair)}, {json.dumps(lower)})"
    assert [sorted(g) for g in charts(expr)] == groups


@needs_node
def test_rule_23_two_shown_systems_name_the_pair(report: Path) -> None:
    """At 8r·2n a creates 4x c's rate and b 2x, each range apart, so each pair
    reads a lead in its first cell, and a beside c and b beside c, which no
    `comparisons` row joins, name the platform they differ in; coord.lock has
    checks, so no phrase."""
    page = (report / "explorer" / "graphs.html").read_text()
    found = []
    for hide in "cba":
        board = walk(
            dom(
                page,
                f"?hide={hide}&place=8r·2n&pick=metadata.create,coord.lock",
                "overview",
            )
        )
        found.append(
            [
                text(n)
                for n in board
                if n["attrs"].get("class") == "l2" and "than" in text(n)
            ]
        )
    assert found == [
        ["a 2× higher than b"],
        ["a 4× higher than c · platform differs too"],
        ["b 2× higher than c · platform differs too"],
    ]


@pytest.mark.parametrize(
    ("confounds", "same_nodes", "clean"),
    [
        (["fs_type", "nconnect"], True, True),
        (["fs_type", "tool.platform"], True, False),
        (["ranks.world_size"], True, False),
        (["vary unchanged: fs_type"], True, False),
        (["ranks.nodes"], True, True),
        (["ranks.nodes"], False, False),
        (["fs_type", "scenario_version"], True, False),
        (["client.kernel"], True, False),
        (["actimeo"], True, False),
    ],
)
def test_rule_24_target_identity(
    confounds: list[str], same_nodes: bool, clean: bool
) -> None:
    """Only `fs_type` and the targets' own mount option keys are target
    identity; `actimeo` is not a key these targets set."""
    keys = {"nconnect", "rsize"}
    assert all(target_identity(c, same_nodes, keys) for c in confounds) is clean


def test_rule_24_only_clean_solid_sets_rank(report: Path) -> None:
    """a and b differ in `fs_type` only and rank. c alone against a differs in
    `tool.platform` and gets no fill. Two repeats are hollow and get no fill. A
    row without a's cell pairs b with c, the first run that has the cell, as
    docs/summary.md says."""
    create = row(report, "metadata.create", "8r·2n")
    assert shaded(create, "a|c") == {
        "confounds": ["tool.platform"],
        "shades": {},
    }
    assert shaded(row(report, "metadata.rename"), "a|b|c")["shades"] == {}
    mkdir = row(report, "metadata.mkdir")
    assert shaded(mkdir, "b|c") == {"confounds": [], "shades": {"b": 5, "c": 1}}
    assert shaded(mkdir, "a|b|c") == {"confounds": [], "shades": {}}


@pytest.mark.parametrize(
    ("caveat", "update", "hollow", "clean", "reason"),
    [
        ("imbalanced", {"concurrency_ratio": 0.5}, False, ["a", "b"], "1 campaign"),
        ("degraded timing", {"timing_quality": "degraded"}, True, [], None),
    ],
)
def test_only_a_hollow_caveat_hollows_a_cell_on_every_page(
    tmp_path: Path,
    caveat: str,
    update: dict[str, Any],
    hollow: bool,
    clean: list[str],
    reason: str | None,
) -> None:
    """System a's three 2r·2n metadata.create repeats ran at a concurrency ratio
    of 0.5, which gives the caveat imbalanced, or with degraded timing, and b's
    three are clean. An imbalanced phase's rate still holds, so the a cell is
    solid on the run page and on the Overview, joins b in the clean set, and the
    pair ranks after replication. Degraded timing makes the cell hollow on
    both pages, so the pair ranks no system even after replication. The
    Overview lists the caveat either way."""
    a = []
    for _ in range(3):
        r = rec("metadata.create", "create", 2, 2, 1000, "ext4")
        a.append(
            r.model_copy(update={"phases": [r.phases[0].model_copy(update=update)]})
        )
    b = [rec("metadata.create", "create", 2, 2, 2000, "xfs") for _ in range(3)]
    out = catalog_report(tmp_path, a=a, b=b)
    page = (out / "explorer" / "run.html").read_text()
    found = re.search(r'id="run-views">(.*?)</script>', page, re.DOTALL)
    assert found
    (run,) = [x for x in json.loads(found.group(1))["runs"] if x["name"] == "a"]
    (point,) = run["benchmarks"][0]["parts"][0]["points"]
    assert (point["caveats"], point["hollow"], point["solid"]) == (
        caveat,
        caveat if hollow else "",
        not hollow,
    )
    create = row(out, "metadata.create")
    assert cells(create, "hollow") == {"a": hollow, "b": False}
    assert caveat in cells(create, "tip")["a"].split(", ")
    assert create["clean"] == clean
    v = view_of(create, "a", "b")
    assert v is not None
    assert v["members"] == []
    assert v["unreplicated"] == reason
    replicated = view_of(row(replicate(out), "metadata.create"), "a", "b")
    assert replicated is not None
    assert replicated["members"] == clean


FACTS = NodeFacts(
    node=0,
    kernel="6.8.0-1",
    cpu_model="Intel(R) Xeon(R) CPU @ 2.00GHz",
    cpus=112,
    mem_total_bytes=2**41,
    nic_speeds_mbps={"eth0": 10000},
    mounts=[],
)
AMD = {"cpu_model": "AMD EPYC 9654", "cpus": 96}
Changes = dict[str, dict[int, dict[str, Any]]]


def facts_report(root: Path, changes: Changes, b_repeats: int = 3) -> Path:
    """Runs a on hosts x0 and x1 with ext4 and b on y0 and y1 with xfs, 3 repeats
    of metadata.create at 2r·2n for a and `b_repeats` for b, every node with
    `FACTS` but for the fields `changes[system][node]`, through `prism report
    --out`, with every cell replicated."""
    sides = {"a": ("ext4", 5000, ["x0", "x1"]), "b": ("xfs", 2500, ["y0", "y1"])}
    argv = ["report"]
    for name, (fs, rate, hosts) in sides.items():
        facts = [
            FACTS.model_copy(update={"node": i, **changes.get(name, {}).get(i, {})})
            for i in range(2)
        ]
        (root / name).mkdir()
        for _ in range(b_repeats if name == "b" else 3):
            r = rec("metadata.create", "create", 2, 2, rate, fs)
            ranks = r.ranks.model_copy(update={"nodes": hosts, "node_hosts": hosts})
            r = r.model_copy(update={"ranks": ranks, "node_facts": facts})
            (root / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={root / name}"]
    assert main([*argv, "--out", str(root / "out"), "--json"]) == 0
    return replicate(root / "out")


FACT_CASES = [
    pytest.param({}, [], id="hosts-only"),
    *[
        pytest.param(
            {"b": {node: {field: value}}}, [f"node_facts.{field}"], id=f"{field}-{node}"
        )
        for node in (0, 1)
        for field, value in [
            ("cpu_model", "AMD EPYC 9654"),
            ("cpus", 96),
            ("kernel", "6.9.0-2"),
        ]
    ],
    pytest.param(
        {"a": {1: AMD}, "b": {0: {"cpus": 96}, 1: {**AMD, "cpus": 112}}},
        ["node_facts.cpus"],
        id="cpus-swapped-between-models",
    ),
]


@pytest.mark.parametrize(("changes", "badge"), FACT_CASES)
def test_client_facts_confound_the_comparison(
    tmp_path: Path, changes: Changes, badge: list[str]
) -> None:
    """a and b differ in `fs_type` and host names at 2 nodes each, which is
    target identity, so the row ranks with no confounded comparison finding.
    Changing the CPU model, CPU count, or kernel of either of b's nodes, or
    pairing a's two CPU models with the other CPU counts, blocks ranking, and the view,
    every `comparisons` row, and the confounded comparison finding name the fact."""
    out = facts_report(tmp_path, changes)
    view = {"confounds": badge, "shades": {}}
    if not badge:
        view = {"confounds": [], "shades": {"a": 5, "b": 1}}
    assert shaded(row(out, "metadata.create"), "a|b") == view
    summary = json.loads((out / "summary.json").read_text())
    confounds = sorted(["fs_type", "ranks.nodes", *badge])
    assert {tuple(c["confounds"]) for c in summary["comparisons"]} == {tuple(confounds)}
    found = [f for f in summary["findings"] if f["kind"] == "confounded comparison"]
    assert [f["detail"] for f in found] == [
        f"metadata.create ranks=2 create: differ in {fact}" for fact in badge
    ]


@pytest.mark.parametrize(
    ("b_nodes", "clean", "gate", "found"),
    [
        (2, "1 / 1", ("ok", 1, 1, ""), []),
        (
            1,
            "0 / 1",
            ("warn", 0, 1, "1 confounded"),
            ["metadata.create ranks=2 create: differ in ranks.nodes"],
        ),
    ],
    ids=["same-node-count", "other-node-count"],
)
def test_one_rule_judges_confounds(
    tmp_path: Path,
    b_nodes: int,
    clean: str,
    gate: tuple[str, int, int, str],
    found: list[str],
) -> None:
    """a runs metadata.create on ext4 at 2 nodes, and b on other hosts at
    `b_nodes` nodes of the same CPUs and kernel, with one more mount option. The
    Clean comparisons tile, the `comparisons differ only in target` gate, and the
    confounded comparison finding judge the pair alike. The mount option and
    other hosts at the same node count are part of the target, and another node
    count is not."""
    argv = ["report"]
    for name, nodes in (("a", 2), ("b", b_nodes)):
        r = rec("metadata.create", "create", 2, nodes, 5000, "ext4")
        hosts = [f"{name}{i}" for i in range(nodes)]
        options = {**r.target.mount_options, **({"noatime": ""} if name == "b" else {})}
        r = r.model_copy(
            update={
                "ranks": r.ranks.model_copy(
                    update={"nodes": hosts, "node_hosts": hosts}
                ),
                "target": r.target.model_copy(update={"mount_options": options}),
            }
        )
        (tmp_path / name).mkdir()
        (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    assert main([*argv, "--out", str(tmp_path / "out"), "--json"]) == 0
    tiles = view(tmp_path / "out")["overview"]["kpis"].values()
    assert {k["value"] for t in tiles for k in t if k["id"] == "clean"} == {clean}
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    (row,) = [
        g for g in summary["gates"] if g["gate"] == "comparisons differ only in target"
    ]
    assert (row["state"], row["passed"], row["total"], row["detail"]) == gate
    assert [
        f["detail"] for f in summary["findings"] if f["kind"] == "confounded comparison"
    ] == found


@needs_node
@pytest.mark.parametrize(("changes", "badge"), FACT_CASES)
def test_client_facts_set_the_overview_fills_and_pair_phrase(
    tmp_path: Path, changes: Changes, badge: list[str]
) -> None:
    """The pair phrase and label mark name the client fact and the cells have
    no fill when client facts differ. The hosts-only pair gets filled cells."""
    page = (facts_report(tmp_path, changes) / "explorer" / "graphs.html").read_text()
    board = list(walk(dom(page, "?pick=metadata.create", "overview")))
    phrases = [text(n) for n in board if n["attrs"].get("class") == "l2"]
    fills = [
        n["attrs"]["class"]
        for n in board
        if n["attrs"].get("class", "").startswith("score ")
    ]
    if badge:
        fact = {
            "node_facts.cpu_model": "CPU model",
            "node_facts.cpus": "CPU count",
            "node_facts.kernel": "kernel",
        }[badge[0]]
        assert phrases == [f"a 2× higher than b · {fact} differs too", ""]
        assert label_marks(board) == [("≠", f"confounded: {badge[0]}")]
        assert fills == []
    else:
        assert label_marks(board) == []
        assert (phrases, fills) == (
            ["a 2× higher than b", ""],
            ["score q5", "score q1"],
        )


def rule_row(
    cells: str,
    clean: int,
    capped: bool = False,
    ranks_systems: bool = True,
    unreplicated: tuple[str | None, ...] = (),
) -> dict[str, Any]:
    """A scoreboard row as the graphs page's JSON holds it, one cell per letter
    of `cells`: `s` solid, `h` hollow, `-` missing, `x` solid with a broken
    promise, the first `clean` systems its clean set, every pair of cells
    confounded by `kernel`, and each cell's `unreplicated` in that order, None
    for every cell without it."""
    names = [f"s{i}" for i in range(len(cells))]
    why = unreplicated or (None,) * len(cells)
    return {
        "cells": [
            {
                "system": n,
                "value": None if k == "-" else "1",
                "hollow": k == "h",
                "critical": k == "x",
                "unreplicated": w,
            }
            for n, k, w in zip(names, cells, why)
        ],
        "clean": names[:clean],
        "pairs": {
            a: {b: {"confounds": ["kernel"], "moved": []} for b in names[i + 1 :]}
            for i, a in enumerate(names[:-1])
        },
        "ranks_systems": ranks_systems,
        "capped": capped,
    }


@needs_node
@pytest.mark.parametrize(
    (
        "cells",
        "clean",
        "capped",
        "ranks_systems",
        "unreplicated",
        "members",
        "confounds",
        "reason",
    ),
    [
        ("sh", 0, False, True, (), [], ["kernel"], None),
        ("hsh", 0, False, True, (), [], ["kernel"], None),
        ("s", 0, False, True, (), [], [], None),
        ("ss", 0, False, True, (), [], ["kernel"], None),
        ("ss", 2, False, True, (), ["s0", "s1"], ["kernel"], None),
        ("ss", 2, True, True, (), [], ["kernel"], None),
        ("ssh", 2, False, True, (), [], ["kernel"], None),
        ("ss-", 2, False, True, (), [], ["kernel"], None),
        ("h", 0, False, True, (), [], [], None),
        ("ssx", 3, False, True, (), ["s0", "s1"], ["kernel"], None),
        ("ss", 2, False, True, (None, None), ["s0", "s1"], ["kernel"], None),
        (
            "ss",
            2,
            False,
            True,
            ("1 campaign", "1 campaign"),
            [],
            ["kernel"],
            "1 campaign",
        ),
        ("ss", 2, False, True, (None, "no A/A band"), [], ["kernel"], "no A/A band"),
        (
            "ss",
            2,
            False,
            True,
            ("no A/A band", "1 campaign"),
            [],
            ["kernel"],
            "no A/A band",
        ),
        ("ss", 2, True, True, ("1 campaign", "1 campaign"), [], ["kernel"], None),
        ("ss", 0, False, True, ("1 campaign", "1 campaign"), [], ["kernel"], None),
        ("sh", 2, False, True, ("1 campaign", None), [], ["kernel"], None),
        ("ss", 2, False, False, (), [], ["kernel"], None),
    ],
)
def test_a_lead_needs_two_solid_clean_replicated_cells(
    cells: str,
    clean: int,
    capped: bool,
    ranks_systems: bool,
    unreplicated: tuple[str | None, ...],
    members: list[str],
    confounds: list[str],
    reason: str | None,
) -> None:
    """A missing or hollow side blocks ranking even beside a clean pair.
    Each clean cell must replicate. A critical cell never ranks and leaves the
    other clean cells ranked. A cap or a headline that ranks no system blocks
    ranking."""
    r = rule_row(cells, clean, capped, ranks_systems, unreplicated)
    assert view_of(r, *(f"s{i}" for i in range(len(cells)))) == {
        "members": members,
        "unreplicated": reason,
        "confounds": confounds,
        "moved": [],
    }


def test_only_the_shown_systems_rank() -> None:
    """Hiding the hollow system of a clean pair and a hollow third lets the
    pair rank with its confounds. A solid cell beside a hollow one ranks
    nothing. A set of shown systems without a cell has no view, and a headline
    that ranks no system keeps its confounds."""
    r = rule_row("ssh-", 2)
    assert view_of(r, "s0", "s1") == {
        "members": ["s0", "s1"],
        "unreplicated": None,
        "confounds": ["kernel"],
        "moved": [],
    }
    assert view_of(r, "s1", "s2") == {
        "members": [],
        "unreplicated": None,
        "confounds": ["kernel"],
        "moved": [],
    }
    assert view_of(r, "s3") is None
    assert view_of(rule_row("ss", 2, ranks_systems=False), "s0", "s1") == {
        "members": [],
        "unreplicated": None,
        "confounds": ["kernel"],
        "moved": [],
    }


def test_graphs_page_grows_with_the_square_of_the_systems(
    tmp_path: Path,
) -> None:
    """The graphs page holds each scoreboard row's pairs of systems, not one
    view per set of shown systems, so 12 systems of one benchmark give a page
    of under 1 MB."""
    runs = {
        f"system-{i:02}": repeats(3, "metadata.create", "create", 2, 2, 1000 * i)
        for i in range(1, 13)
    }
    page = catalog_report(tmp_path, **runs) / "explorer" / "graphs.html"
    assert page.stat().st_size < 1_000_000


def test_rule_25_slots_are_fixed(report: Path) -> None:
    assert [(s["name"], s["slot"], s["shape"]) for s in view(report)["systems"]] == [
        ("a", 1, "circle"),
        ("b", 2, "square"),
        ("c", 3, "triangle"),
    ]


def test_rule_28_missing_cells_say_why(report: Path) -> None:
    chart = next(
        p["lead"]["spec"]
        for b in view(report)["benchmarks"]
        if b["name"] == "metadata.delete"
        for p in b["parts"]
    )
    assert chart["coverage"] == {
        "have": ["a", "b"],
        "of": ["a", "b", "c"],
        "reasons": {"c": "skipped: no"},
        "places": {"2r·2n": {"c": "skipped: no"}},
    }
    delete = row(report, "metadata.delete")
    assert cells(delete, "reason") == {
        "a": None,
        "b": None,
        "c": "skipped: no",
    }
    assert cells(delete, "strip")["c"] == ["skipped", "none", "none"]
    assert cells(row(report, "metadata.stat"), "reason")["b"] == "no record"


def test_a_herd_only_target_names_its_missing_headline_phase(tmp_path: Path) -> None:
    """fs ran only the herd phase `spawn` of agent.tools, no `steady`, so its
    agent.tools scoreboard cell and rail dot read `no steady phase`, while
    local, with no agent.tools record, still reads `no record`."""
    out = catalog_report(
        tmp_path,
        fs=[rec("agent.tools", "spawn", 1, 1, 10, "nfs")],
        local=[rec("metadata.create", "create", 1, 1, 10, "ext4")],
    )
    tools = row(out, "agent.tools", "1r·1n")
    assert cells(tools, "reason") == {"fs": "no steady phase", "local": "no record"}
    (rail,) = [r for r in view(out)["overview"]["rail"] if r["name"] == "agent.tools"]
    assert rail["reasons"] == {"1r·1n": {"fs": "no steady phase", "local": "no record"}}


def herd(ops: int, fs: str, *classes: str) -> RunRecord:
    """An agent.tools herd record on a target of type `fs` whose rank runs `ops`
    calls in 1 s in each herd phase `op-<class>` of `classes`, and no `steady`."""
    first, *more = classes
    r = rec("agent.tools", f"op-{first}", 1, 1, ops, fs)
    phases = [
        make_phase([(0, 10**9, 0, ops)], name=f"op-{c}", started_at=r.started_at)
        for c in more
    ]
    return r.model_copy(update={"phases": [*r.phases, *phases]})


def test_herd_only_records_lead_with_the_first_class_in_order(tmp_path: Path) -> None:
    """fs ran the herd classes git and view and local ran view and test, so no
    cell is of the headline phase `steady`. The scoreboard row reads each
    target's call p50 of `op-view`, the first class of the `otherwise` order
    that a cell holds, as a plain cell, not a difference from node-local or a node-local
    control, and `op-test` and `op-git` follow in that order as its variants,
    each target without the class reading `no op-<class> phase`. The rail dots
    both targets, each hollow on its one repeat, and the Dossier's first card
    is `op-view`."""
    out = catalog_report(
        tmp_path,
        fs=[herd(10, "nfs", "git", "view")],
        local=[herd(20, "ext4", "test", "view")],
    )
    tools = row(out, "agent.tools", "1r·1n")
    assert tools["label"] == "agent.tools · op-view latency p50 ↓"
    assert cells(tools, "value") == {"fs": "100 ms", "local": "50.0 ms"}
    assert cells(tools, "reason") == {"fs": None, "local": None}
    assert cells(tools, "control") == {"fs": False, "local": False}
    assert [
        (v["variant_words"], cells(v, "value"), cells(v, "reason"))
        for v in tools["variants"]
    ] == [
        (
            ["op-test"],
            {"fs": None, "local": "50.0 ms"},
            {"fs": "no op-test phase", "local": None},
        ),
        (
            ["op-git"],
            {"fs": "100 ms", "local": None},
            {"fs": None, "local": "no op-git phase"},
        ),
    ]
    (rail,) = [r for r in view(out)["overview"]["rail"] if r["name"] == "agent.tools"]
    assert rail["dots"] == {"1r·1n": ["◐", "◐"]}
    assert rail["reasons"] == {"1r·1n": {}}
    (tools_card,) = [b for b in view(out)["benchmarks"] if b["name"] == "agent.tools"]
    assert tools_card["parts"][0]["id"] == "op-view"


def test_rule_32_controls_are_not_ranked(report: Path) -> None:
    ov = view(report)["overview"]
    assert all(
        r["benchmark"] != "selftest.sleep" for b in ov["boards"].values() for r in b
    )
    assert ov["controls"] == (
        "Harness controls: selftest.sleep on 1 of 3 systems · timing good 54 of 54 "
        "phases · ranks kept pace 54 of 54 phases · all placements"
    )


def test_controls_leave_out_a_gate_with_nothing_to_count(tmp_path: Path) -> None:
    """One selftest.sleep phase ran to its stonewall. The controls line gives
    the timing count, and the evidence page lists the gates with no count."""
    phase = make_phase(
        [(0, 2 * 10**9, 0, 100), (1, 2 * 10**9, 0, 100)],
        name="sleep",
        stonewall_ns=2 * 10**9,
    )
    record = make_record(phase, scenario="selftest.sleep", params={})
    path = tmp_path / "records" / f"{record.run_id}.json"
    path.parent.mkdir()
    path.write_text(record.model_dump_json(by_alias=True))
    out = tmp_path / "out"
    assert main(["report", str(path), "--out", str(out)]) == 0
    assert view(out)["overview"]["controls"] == (
        "Harness controls: selftest.sleep on 1 of 1 systems · timing good 1 of 1 phase"
    )
    assert (
        "Nothing to judge: ranks kept pace, client idle before each job, "
        "backend saw every byte."
    ) in (out / "evidence.html").read_text()


def test_default_placement_has_the_most_headline_cells(report: Path) -> None:
    """2r·2n holds 14 headline cells, 3 of create, lock, and rename, 2 of delete
    and mkdir, and 1 of stat; 8r·2n holds 3, and 8r·8n 1."""
    ov = view(report)["overview"]
    assert [p["label"] for p in ov["placements"]] == ["2r·2n", "8r·2n", "8r·8n"]
    assert ov["default"] == "2r·2n"


def test_default_placement_counts_cells_not_benchmarks(tmp_path: Path) -> None:
    """At 2r·1n three systems have a metadata.create cell, one benchmark with 3
    cells. At 4r·1n a has a metadata.create cell and b a metadata.stat cell, two
    benchmarks with 1 cell each. The Overview opens at 2r·1n, the placement
    with more headline cells, though 4r·1n has more benchmarks with a cell."""
    out = catalog_report(
        tmp_path,
        a=repeats(3, "metadata.create", "create", 2, 1, 1000)
        + repeats(3, "metadata.create", "create", 4, 1, 1000),
        b=repeats(3, "metadata.create", "create", 2, 1, 2000)
        + repeats(3, "metadata.stat", "stat", 4, 1, 2000),
        c=repeats(3, "metadata.create", "create", 2, 1, 3000),
    )
    ov = view(out)["overview"]
    have = {
        place: {
            r["benchmark"]: [c["system"] for c in r["cells"] if c["value"]]
            for r in rows
            if any(c["value"] for c in r["cells"])
        }
        for place, rows in ov["boards"].items()
    }
    assert have == {
        "2r·1n": {"metadata.create": ["a", "b", "c"]},
        "4r·1n": {"metadata.create": ["a"], "metadata.stat": ["b"]},
    }
    assert ov["default"] == "2r·1n"


def test_default_placement_counts_headline_cells() -> None:
    """Corpus shape: 6 headline cells at 2r·1n, 1 at 4r·1n, so 2r·1n; a tie goes
    to the larger placement; no cell falls back to the largest that holds a
    cell, before one that only a failed record gives."""
    found = [Placement(ranks=r, nodes=1, label=f"{r}r·1n") for r in (1, 2, 4)]
    cells = {"1r·1n", "2r·1n", "4r·1n"}
    assert default_placement(found, {"2r·1n": 6, "4r·1n": 1}, cells).label == "2r·1n"
    assert default_placement(found, {"2r·1n": 3, "4r·1n": 3}, cells).label == "4r·1n"
    assert default_placement(found, {}, cells).label == "4r·1n"
    assert default_placement(found, {}, {"1r·1n", "2r·1n"}).label == "2r·1n"


def test_kpis_and_verdict_band(report: Path) -> None:
    """The 10 rate comparisons pair a with b and c on create at two placements,
    lock, and rename, a with b on delete, and b with c on mkdir. The two create
    pairs of a and c differ in `tool.platform`, so 8 are clean."""
    summary = json.loads((report / "summary.json").read_text())
    gate = next(g for g in summary["gates"] if g["gate"] == "POSIX promises held")
    ov = view(report)["overview"]
    kpis = {k["id"]: k for k in ov["kpis"]["8r·2n"]}
    assert kpis["posix"]["value"] == f"{gate['passed']} / {gate['total']}" == "1 / 2"
    assert kpis["clean"]["value"] == "8 / 10"
    coverage = kpis["coverage"]
    assert (coverage["value"], coverage["caption"], coverage["state"]) == (
        "records only",
        "jobs and attempts that left no record are not shown",
        None,
    )
    assert ov["verdicts"]["8r·2n"]["sentence"] == (
        "Promise broken: fcntl_exclusion in coord.lock on b at 2r·2n, 2 of 54,000"
    )


def dom(page: str, search: str, element: str, *events: str) -> Any:
    return fake_dom.dom(page, element, search, *events)


def walk(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict) and "tag" in node:
        yield node
        for kid in node["children"]:
            yield from walk(kid)


def text(node: Any) -> str:
    if "tag" not in node:
        return str(node["text"])
    return str(node["text"]) + "".join(text(k) for k in node["children"])


def label_marks(nodes: Iterable[dict[str, Any]]) -> list[tuple[str, str]]:
    return [
        (text(mark), mark["attrs"]["title"])
        for n in nodes
        if n["attrs"].get("class") == "marks"
        for mark in n["children"]
    ]


@needs_node
def test_the_overview_table_holds_a_label_and_one_column_per_system(
    report: Path,
) -> None:
    """The scoreboard has a label column and one column per shown system, the
    KPI row has four tiles, each rail row holds its name, dots, check glyph, and
    any reason, and the fill key says that only clean, replicated sets rank."""
    page = (report / "explorer" / "graphs.html").read_text()
    query = "?place=8r·2n"
    overview = list(walk(dom(page, query, "overview")))
    table = next(n for n in overview if n["attrs"].get("class") == "scoreboard")
    thead = next(n for n in table["children"] if n["tag"] == "thead")
    assert [
        text(n).strip() for n in thead["children"][0]["children"] if n["tag"] == "th"
    ] == ["Scoreboard · 8r·2nworse  better", "a", "b", "c"]
    rows = [
        n for n in walk(table) if n["tag"] == "tr" and n["attrs"].get("class") == "row"
    ]
    assert rows
    for n in rows:
        assert len(n["children"]) == 4
    kpis = next(n for n in overview if n["attrs"].get("class") == "kpis")
    assert [text(n) for n in walk(kpis) if n["tag"] == "small"] == [
        "POSIX promises held",
        "Clean comparisons",
        "Findings",
        "Coverage",
    ]
    rail = [
        n
        for n in walk(dom(page, query, "rail"))
        if n["tag"] == "button" and n["attrs"].get("class") == "rail-row"
    ]
    assert rail
    for n in rail:
        assert [c["attrs"].get("class") for c in n["children"]] in (
            ["name", "dots", "glyph"],
            ["name", "dots", "glyph", "rail-reason"],
        )
    key = next(
        n
        for n in overview
        if n["tag"] == "span" and n["attrs"].get("class") == "fillkey"
    )
    assert key["attrs"]["title"] == (
        "Rank within a row, clean replicated sets only; overlapping min-max ranges share a shade"
    )


def scoreboard_head(page: str, query: str) -> tuple[list[str], list[str]]:
    """The header cells of the Overview's scoreboard at `query` and the lines under
    it that name the shown systems without a column."""
    board = next(
        n
        for n in walk(dom(page, query, "overview"))
        if n["tag"] == "section" and "board" in n["attrs"].get("class", "").split()
    )
    thead = next(n for n in walk(board) if n["tag"] == "thead")
    headers = [text(n).strip() for n in walk(thead) if n["tag"] == "th"]
    absent = [
        text(n) for n in board["children"] if n["attrs"].get("class") == "note absent"
    ]
    return headers, absent


@pytest.fixture
def placement_page(tmp_path: Path) -> str:
    """Write an Overview with four systems split across two placements."""
    failed = rec("metadata.create", "create", 8, 2, 1000, "btrfs").model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0),
        }
    )
    out = graphs_report(
        tmp_path,
        a=[
            *repeats(3, "metadata.create", "create", 2, 2, 5000),
            *repeats(3, "metadata.create", "create", 8, 2, 5000),
        ],
        b=repeats(3, "metadata.create", "create", 2, 2, 2500),
        c=[failed],
        d=[
            *repeats(3, "metadata.stat", "stat", 8, 2, 3000),
            *repeats(3, "metadata.create", "create", 2, 2, 3000),
        ],
    )
    return (out / "explorer" / "graphs.html").read_text()


@needs_node
def test_a_scoreboard_column_needs_a_record_at_the_placement(
    placement_page: str,
) -> None:
    """A record of any benchmark, even a failure, gives its system a column."""

    def read(query: str) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        board = next(
            n
            for n in walk(dom(placement_page, query, "overview"))
            if n["tag"] == "section" and "board" in n["attrs"].get("class", "").split()
        )
        table = next(n for n in board["children"] if n["tag"] == "table")
        thead = next(n for n in table["children"] if n["tag"] == "thead")
        headers = [
            text(n).strip()
            for n in thead["children"][0]["children"]
            if n["tag"] == "th"
        ]
        absent = [
            text(n)
            for n in board["children"]
            if n["tag"] == "p" and n["attrs"].get("class") == "note absent"
        ]
        create = next(
            n
            for n in walk(table)
            if n["attrs"].get("class") == "row"
            and text(n["children"][0]).startswith("metadata.create")
        )
        return headers, absent, create["children"]

    high, high_absent, create = read("?place=8r·2n")
    low, low_absent, _ = read("?place=2r·2n")
    pair, _, _ = read("?place=8r·2n&hide=d")
    one, one_absent, _ = read("?place=2r·2n&hide=b&hide=c&hide=d")
    assert (high, high_absent, low, low_absent, pair, one, one_absent) == (
        ["Scoreboard · 8r·2nworse  better", "a", "c", "d"],
        ["No record at 8r·2n: b"],
        ["Scoreboard · 2r·2nworse  better", "a", "b", "d"],
        ["No record at 2r·2n: c"],
        ["Scoreboard · 8r·2nworse  better", "a vs c", "c"],
        ["Scoreboard · 2r·2n", "a"],
        [],
    )
    assert text(create[2]["children"][1]) == "failed: io_error"
    assert text(create[3]["children"][1]) == "no record here · 2r·2n: 6k"


@needs_node
def test_a_record_without_a_headline_value_keeps_its_column(tmp_path: Path) -> None:
    """A record without a headline value still gives its system a column."""
    out = graphs_report(
        tmp_path,
        x=[no_latency(r) for r in repeats(3, "coord.lock", "lock", 2, 1, 1000)],
        y=repeats(3, "coord.lock", "lock", 2, 1, 1000),
    )
    page = (out / "explorer" / "graphs.html").read_text()
    assert scoreboard_head(page, "?place=2r·1n") == (
        ["Scoreboard · 2r·1nworse  better", "x vs y", "y"],
        [],
    )


@needs_node
@pytest.mark.parametrize(
    "params",
    [
        pytest.param({}, id="headline"),
        pytest.param(
            {"straggler_rank": 0, "straggler_sleep_ns": 10**6}, id="other-variant"
        ),
    ],
)
def test_a_control_record_keeps_its_column(
    tmp_path: Path, params: dict[str, Any]
) -> None:
    """A selftest.sleep record, which no scoreboard row reads, gives its system a
    column at its placement, also when its params are not those of the headline
    variant, which a's selftest.sleep record holds."""
    out = graphs_report(
        tmp_path,
        a=[
            *repeats(3, "metadata.create", "create", 2, 1, 5000),
            *repeats(1, "selftest.sleep", "sleep", 2, 1, 100),
        ],
        b=[
            *repeats(3, "metadata.create", "create", 2, 1, 2500),
            *repeats(1, "selftest.sleep", "sleep", 8, 1, 100, params=params),
        ],
    )
    page = (out / "explorer" / "graphs.html").read_text()
    assert (
        scoreboard_head(page, "?place=8r·1n"),
        scoreboard_head(page, "?place=2r·1n"),
    ) == (
        (["Scoreboard · 8r·1n", "b"], ["No record at 8r·1n: a"]),
        (["Scoreboard · 2r·1nworse  better", "a vs b", "b"], []),
    )


@needs_node
def test_a_superseded_promise_keeps_its_column(tmp_path: Path) -> None:
    """Under a plan, b's coord.lock job breaks a promise at 2r·2n, c's leaves one
    inconclusive there, and d's fails there with no check, and a retry of each passes
    at 2r·1n. At 2r·2n b and c keep their columns, which read the check, and the
    line under the scoreboard names d. e's one record sits at 2r·1n and its lock
    job left none, so at 2r·2n its missing job keeps its column."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "superseded",
            "intent": "Retry each lock job on another node count.",
            "targets": {
                "a": "/mnt/a",
                "b": "/mnt/b",
                "c": "/mnt/c",
                "d": "/mnt/d",
                "e": "/mnt/e",
            },
            "jobs": [
                {"name": name, "scenario": scenario, "target": target, "ranks": 2}
                for name, scenario, target in (
                    ("create", "metadata.create", "a"),
                    ("lock-b", "coord.lock", "b"),
                    ("lock-c", "coord.lock", "c"),
                    ("lock-d", "coord.lock", "d"),
                    ("create-e", "metadata.create", "e"),
                    ("lock-e", "coord.lock", "e"),
                )
            ],
        }
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(plan.model_dump_json(by_alias=True))
    specs = {name: spec for name, _, spec in expand(plan)}
    create = rec("metadata.create", "create", 2, 2, 1000, "ext4")
    create_e = rec("metadata.create", "create", 2, 1, 1000, "ext4")
    records = [ran_job(create, specs["create"]), ran_job(create_e, specs["create-e"])]
    for name, semantics, kind, message in (
        (
            "lock-b",
            (check("fcntl_exclusion", True, 1000, 1),),
            ErrorKind.VERIFY_MISMATCH,
            "exclusion violated",
        ),
        (
            "lock-c",
            (check("fcntl_exclusion", True, 1000, 0, 1),),
            ErrorKind.VERIFY_MISMATCH,
            "check timed out",
        ),
        ("lock-d", (), ErrorKind.IO_ERROR, "disk full"),
    ):
        attempt = rec("coord.lock", "lock", 2, 2, 1000, "nfs4", semantics=semantics)
        error = ErrorInfo(kind=kind, message=message, rank=0)
        records.append(ran_job(attempt, specs[name], status="failed", error=error))
    for name in ("lock-b", "lock-c", "lock-d"):
        retry = rec("coord.lock", "lock", 2, 1, 1000, "nfs4")
        records.append(ran_job(retry, specs[name]))
    paths = []
    for record in records:
        path = tmp_path / f"{record.run_id}.json"
        path.write_text(record.model_dump_json())
        paths.append(str(path))
    out = tmp_path / "out"
    assert main(["report", *paths, "--plan", str(plan_path), "--out", str(out)]) == 5

    page = (out / "explorer" / "graphs.html").read_text()
    query = "?place=2r·2n"
    assert scoreboard_head(page, query) == (
        ["Scoreboard · 2r·2nworse  better", "a", "b", "c", "e"],
        ["No record at 2r·2n: d"],
    )
    lock = next(
        n
        for n in walk(dom(page, query, "overview"))
        if n["attrs"].get("class") == "row"
        and text(n["children"][0]).startswith("coord.lock")
    )
    assert text(lock["children"][2]) == "no recordpromise broken 1 / 1k ✕"
    assert text(lock["children"][3]) == (
        "no recordpromise inconclusive 1 / 1k ! timed out"
    )


def planned_page(
    tmp_path: Path,
    jobs: list[tuple[str, str, str, int]],
    runs: list[tuple[str, RunRecord, dict[str, Any]]],
) -> tuple[int, str]:
    """Return the exit code of `prism report --plan --out` and the graphs page it
    writes for a plan of `jobs`, each a name, scenario, target, and rank count,
    and the records of `runs`, each bound to the job it names with the fields of
    its dict."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "columns",
            "intent": "Place each job's records.",
            "targets": {t: f"/mnt/{t}" for _, _, t, _ in jobs},
            "jobs": [
                {"name": n, "scenario": s, "target": t, "ranks": k}
                for n, s, t, k in jobs
            ],
        }
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(plan.model_dump_json(by_alias=True))
    specs = {name: spec for name, _, spec in expand(plan)}
    paths = []
    for name, record, update in runs:
        bound = ran_job(record, specs[name], **update)
        path = tmp_path / f"{bound.run_id}.json"
        path.write_text(bound.model_dump_json())
        paths.append(str(path))
    out = tmp_path / "out"
    code = main(["report", *paths, "--plan", str(plan_path), "--out", str(out)])
    return code, (out / "explorer" / "graphs.html").read_text()


@needs_node
def test_a_superseded_held_check_gives_no_column(tmp_path: Path) -> None:
    """Under a plan, b's and c's coord.lock attempts at 2r·2n fail, and so do their
    retries at 2r·1n, so coord.lock has no cell. b's attempt held its check and
    c's broke a promise, so at 2r·2n c keeps its column, which reads the check,
    and the line under the scoreboard names b."""
    io = ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0)
    mismatch = ErrorInfo(
        kind=ErrorKind.VERIFY_MISMATCH, message="exclusion violated", rank=0
    )
    held = (check("fcntl_exclusion", True, 1000, 0),)
    broken = (check("fcntl_exclusion", True, 1000, 1),)
    code, page = planned_page(
        tmp_path,
        [
            ("create", "metadata.create", "a", 2),
            ("lock-b", "coord.lock", "b", 2),
            ("lock-c", "coord.lock", "c", 2),
        ],
        [
            ("create", rec("metadata.create", "create", 2, 2, 1000, "ext4"), {}),
            (
                "lock-b",
                rec("coord.lock", "lock", 2, 2, 1000, "nfs4", semantics=held),
                {"status": "failed", "error": io},
            ),
            (
                "lock-b",
                rec("coord.lock", "lock", 2, 1, 1000, "nfs4"),
                {"status": "failed", "error": io},
            ),
            (
                "lock-c",
                rec("coord.lock", "lock", 2, 2, 1000, "nfs4", semantics=broken),
                {"status": "failed", "error": mismatch},
            ),
            (
                "lock-c",
                rec("coord.lock", "lock", 2, 1, 1000, "nfs4"),
                {"status": "failed", "error": io},
            ),
        ],
    )
    query = "?place=2r·2n"
    lock = next(
        n
        for n in walk(dom(page, query, "overview"))
        if n["attrs"].get("class") == "row"
        and text(n["children"][0]).startswith("coord.lock")
    )
    assert (code, scoreboard_head(page, query), text(lock["children"][2])) == (
        5,
        (["Scoreboard · 2r·2nworse  better", "a vs c", "c"], ["No record at 2r·2n: b"]),
        "no recordpromise broken 1 / 1k ✕×",
    )


@needs_node
def test_a_failed_record_or_missing_job_elsewhere_gives_no_column(
    tmp_path: Path,
) -> None:
    """Under a plan, a has records at 2r·1n and 8r·1n, b's 2-rank metadata.create
    job left no record and its one record sits at 8r·2n, and c's one record failed
    at 8r·2n. b's missing job gives it a column at 2r·1n and none at 8r·1n, and
    c's failed record gives it a column at 8r·2n and none at 8r·1n."""
    io = ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0)
    code, page = planned_page(
        tmp_path,
        [
            ("create-a2", "metadata.create", "a", 2),
            ("create-a8", "metadata.create", "a", 8),
            ("create-b", "metadata.create", "b", 2),
            ("stat-b", "metadata.stat", "b", 8),
            ("lock-c", "coord.lock", "c", 8),
        ],
        [
            ("create-a2", rec("metadata.create", "create", 2, 1, 1000, "ext4"), {}),
            ("create-a8", rec("metadata.create", "create", 8, 1, 1000, "ext4"), {}),
            ("stat-b", rec("metadata.stat", "stat", 8, 2, 1000, "xfs"), {}),
            (
                "lock-c",
                rec("coord.lock", "lock", 8, 2, 1000, "nfs4"),
                {"status": "failed", "error": io},
            ),
        ],
    )
    assert (
        code,
        scoreboard_head(page, "?view=overview&place=2r·1n"),
        scoreboard_head(page, "?view=overview&place=8r·1n"),
        scoreboard_head(page, "?view=overview&place=8r·2n"),
    ) == (
        5,
        (["Scoreboard · 2r·1nworse  better", "a vs b", "b"], ["No record at 2r·1n: c"]),
        (["Scoreboard · 8r·1n", "a"], ["No record at 8r·1n: b, c"]),
        (["Scoreboard · 8r·2nworse  better", "b vs c", "c"], ["No record at 8r·2n: a"]),
    )


@needs_node
def test_the_fill_control_needs_two_columns(placement_page: str) -> None:
    """The Overview offers Fill only when its scoreboard has two or more columns."""

    def fill_control(query: str) -> list[str]:
        return [
            n["attrs"]["aria-label"]
            for n in walk(dom(placement_page, query, "filters"))
            if n["attrs"].get("class") == "seg"
            and n["attrs"].get("aria-label") == "Fill"
        ]

    def fill_key(query: str) -> list[str]:
        thead = next(
            n
            for n in walk(dom(placement_page, query, "overview"))
            if n["tag"] == "thead"
        )
        return [
            text(n)
            for n in walk(thead)
            if n["tag"] == "span" and n["attrs"].get("class") == "fillkey"
        ]

    two = "?place=2r·2n&hide=d"
    one = "?place=8r·2n&hide=c&hide=d"
    assert (
        fill_key(two),
        fill_control(two),
        fill_key(one),
        fill_control(one),
        fill_control("?view=board&place=2r·2n&hide=d"),
    ) == (["worse  better"], ["Fill"], [], [], [])


@needs_node
def test_rule_33_the_url_round_trips(report: Path) -> None:
    """The view keeps its keys in the URL, `view=overview` being the default. The
    scoreboard shows a and b at the default 2r·2n, the two picked rows, no fill,
    and the ratio in a's cell. b's coord.lock cell broke a promise, so its point
    is hollow. Another placement stays in the URL; an unknown one
    falls back to the default."""
    page = (report / "explorer" / "graphs.html").read_text()
    query = (
        "?hide=c&pick=metadata.create,coord.lock&fill=none"
        "&open=metadata.create&theme=light"
    )
    assert dom(page, f"?view=overview&{query[1:]}", ":url") == query
    assert dom(page, "?place=8r·2n", ":url") == "?place=8r·2n"
    board = list(walk(dom(page, query, "overview")))
    labels = [
        text(n) for n in board if n["tag"] == "th" and n["attrs"].get("scope") == "row"
    ]
    assert labels == ["metadata.create · MD ops/s ↑", "coord.lock · latency p99 ↓"]
    cells = [n for n in board if "score" in n["attrs"].get("class", "").split()]
    assert [text(n) for n in cells] == [
        "10ka 2× higher than b",
        "5k",
        "1.00 ms0 / 167k ✓",
        "500 µspromise broken 2 / 54k ✕",
    ]
    strips = [[i["attrs"]["class"] for i in walk(n) if i["tag"] == "i"] for n in cells]
    assert strips == [
        ["solid", "solid", "solid"],
        ["solid", "solid", "none"],
        ["solid", "none", "none"],
        ["hollow", "none", "none"],
    ]
    assert not [n for n in board if re.search(r"\bq\d\b", n["attrs"].get("class", ""))]
    assert dom(page, "?place=9r·9n", ":url") == "?"


@needs_node
def test_rule_23_a_chained_group_draws_one_shade_and_no_lead(tmp_path: Path) -> None:
    """Over 3 repeats, x creates 5,800 to 6,200/s, y 3,800 to 4,200/s, and z 200
    to 8,000/s, median 2,000. z's range overlaps both, so all three take q3, and
    the claim names the whole group rather than a pair whose ranges are apart."""
    argv = ["report"]
    for name, fs, ops in (
        ("x", "ext4", (2900, 3000, 3100)),
        ("y", "xfs", (1900, 2000, 2100)),
        ("z", "btrfs", (100, 1000, 4000)),
    ):
        (tmp_path / name).mkdir()
        for n in ops:
            r = rec("metadata.create", "create", 2, 2, n, fs)
            (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    assert main([*argv, "--out", str(tmp_path / "out"), "--json"]) == 0
    replicate(tmp_path / "out")
    create = row(tmp_path / "out", "metadata.create")
    xyz = shaded(create, "x|y|z")
    assert xyz["shades"] == {"x": 3, "y": 3, "z": 3}
    page = (tmp_path / "out" / "explorer" / "graphs.html").read_text()
    board = list(walk(dom(page, "?pick=metadata.create", "overview")))
    fills = [
        re.findall(r"\bq\d\b", n["attrs"]["class"])
        for n in board
        if "score" in n["attrs"].get("class", "").split()
    ]
    assert fills == [["q3"], ["q3"], ["q3"]]
    tile = walk(dom(page, "?view=board&pick=metadata.create", "families"))
    claims = [text(n) for n in tile if n["attrs"].get("class") == "claim"]
    assert claims == [
        "No lead on MD ops/s at 2r·2n: the min-max ranges of x, y, and z overlap"
    ]


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "phase", "y_ops", "claim", "phrase"),
    [
        (
            "metadata.create",
            "create",
            (500, 1000, 3200),
            "No lead on MD ops/s at 2r·2n: the min-max ranges of x and y overlap",
            "x / y median ratio 3 · ranges overlap",
        ),
        (
            "metadata.create",
            "create",
            (500, 1000, 1200),
            "x leads MD ops/s at 2r·2n: 6k vs 2k",
            "x 3× higher than y",
        ),
        (
            "coord.lock",
            "lock",
            (500, 1000, 3200),
            "No lead on p99 at 2r·2n: the min-max ranges of x and y overlap",
            "x / y median ratio 0.333 · ranges overlap",
        ),
        (
            "coord.lock",
            "lock",
            (500, 1000, 1200),
            "x leads p99 at 2r·2n: 333 µs vs 1 ms",
            "x 3× faster than y",
        ),
    ],
)
def test_no_lead_reads_no_lead_on_every_view(
    tmp_path: Path,
    benchmark: str,
    phase: str,
    y_ops: tuple[int, ...],
    claim: str,
    phrase: str,
) -> None:
    """x's ranks each run 2,900 to 3,100 ops/s, p99 323 to 345 µs. When y's range
    reaches x's, the Board and Dossier claims say no lead, and the Overview cell
    and the Dossier's pair line keep the median ratio without `higher` or
    `faster`; when it does not, all three name x."""
    argv = ["report"]
    for name, fs, ops in (("x", "ext4", (2900, 3000, 3100)), ("y", "xfs", y_ops)):
        (tmp_path / name).mkdir()
        for n in ops:
            r = rec(benchmark, phase, 2, 2, n, fs)
            (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    assert main([*argv, "--out", str(tmp_path / "out"), "--json"]) == 0
    replicate(tmp_path / "out")
    page = (tmp_path / "out" / "explorer" / "graphs.html").read_text()
    pick = f"pick={benchmark}"
    board = walk(dom(page, f"?{pick}", "overview"))
    assert next(text(n) for n in board if n["attrs"].get("class") == "l2") == phrase
    for search in (f"?view=board&{pick}", f"?view=bench&b={benchmark}"):
        found = list(walk(dom(page, search, "families")))
        assert [text(n) for n in found if n["attrs"].get("class") == "claim"] == [claim]
        ratios = [text(n) for n in found if n["attrs"].get("class") == "note ratio"]
        assert ratios in ([], [phrase])
        assert ratios or search.startswith("?view=board")


@needs_node
def test_pair_phrase_prints_each_system_short(tmp_path: Path) -> None:
    """Without `--run` or `--label` a system is named `<fs_type>:<path>`. The pair
    phrase prints a name over 24 characters as the evidence page shortens it, so
    the nfs4 system's reads `nfs4:…/shared` in the Overview cell and the
    Dossier's pair line, which keeps the phrase on one line."""
    (tmp_path / "r").mkdir()
    for path, fs, ops in (
        ("/mnt/scratch-volume/project/shared", "nfs4", 1000),
        ("/tmp", "xfs", 3000),
    ):
        for _ in range(3):
            r = rec("metadata.create", "create", 2, 2, ops, fs)
            target = r.target.model_copy(update={"path": path, "path_template": path})
            r = r.model_copy(update={"target": target})
            (tmp_path / "r" / f"{r.run_id}.json").write_text(r.model_dump_json())
    argv = ["report", str(tmp_path / "r"), "--out", str(tmp_path / "out"), "--json"]
    assert main(argv) == 0
    page = (tmp_path / "out" / "explorer" / "graphs.html").read_text()
    phrase = "xfs:/tmp 3× higher than nfs4:…/shared"
    board = walk(dom(page, "?view=overview&pick=metadata.create", "overview"))
    assert next(text(n) for n in board if n["attrs"].get("class") == "l2") == phrase
    found = walk(dom(page, "?view=bench&b=metadata.create", "families"))
    assert [text(n) for n in found if n["attrs"].get("class") == "note ratio"] == [
        phrase
    ]


@needs_node
def test_rule_22_a_broken_promise_gets_no_pair_phrase(report: Path) -> None:
    """b has coord.lock's lowest p99 and a promised violation. With c hidden the
    Dossier names the broken promise, and its answer tiles add no phrase that b
    is faster than a."""
    page = (report / "explorer" / "graphs.html").read_text()
    found = list(walk(dom(page, "?view=bench&b=coord.lock&hide=c", "families")))
    claims = [text(n) for n in found if n["attrs"].get("class") == "claim"]
    assert claims == ["Promise broken: fcntl_exclusion on b"]
    assert [n for n in found if n["attrs"].get("class") == "note ratio"] == []


@needs_node
def test_rule_25_hiding_keeps_slots_and_two_shown_draw_the_ratio(report: Path) -> None:
    page = (report / "explorer" / "graphs.html").read_text()
    board = list(walk(dom(page, "?hide=b&pick=metadata.create", "overview")))
    marks = [n["attrs"]["class"] for n in board if n["tag"] == "polygon"]
    assert marks == ["mark s3"]
    lines = [text(n) for n in board if n["attrs"].get("class") == "l2"]
    assert "a 4× higher than c · platform differs too" in lines
    three = list(walk(dom(page, "?pick=metadata.create", "overview")))
    assert not [
        n for n in three if "than" in text(n) and n["attrs"].get("class") == "l2"
    ]


@needs_node
def test_rule_24_pair_phrase_names_the_confound(report: Path) -> None:
    """a beside c at 8r·2n has no fill and names the platform in both places."""
    page = (report / "explorer" / "graphs.html").read_text()
    board = list(
        walk(dom(page, "?hide=b&pick=metadata.create&place=8r·2n", "overview"))
    )
    assert [
        [c["attrs"]["class"] for c in n["children"]]
        for n in board
        if n["tag"] == "div" and n["attrs"].get("class") == "row-label"
    ] == [["label", "marks"]]
    assert label_marks(board) == [("≠", "confounded: tool.platform")]
    scores = [n for n in board if "score" in n["attrs"].get("class", "").split()]
    assert [n["attrs"]["class"] for n in scores] == ["score", "score"]
    assert [
        text(n) for c in scores for n in walk(c) if n["attrs"].get("class") == "l2"
    ] == ["a 4× higher than c · platform differs too", ""]


@needs_node
def test_rail_lists_every_benchmark_and_keys_move_it(report: Path) -> None:
    page = (report / "explorer" / "graphs.html").read_text()
    rail = list(walk(dom(page, "?b=metadata.create", "rail")))
    heads = [text(n) for n in rail if n["tag"] == "summary"]
    shipped = [
        "Metadata",
        "Data",
        "fio",
        "Checkpoint",
        "Coord",
        "Agent and swarm",
        "Workflow",
        "Controls",
    ]
    families = [f for f, _ in RAIL_FAMILIES]
    assert [f for f in families if f in shipped] == shipped
    assert families[-1] == "Controls"
    counts = [sum(n.startswith(pre) for n in REGISTRY) for _, pre in RAIL_FAMILIES]
    assert heads == [
        f"{f} {n}" for (f, _), n in zip(RAIL_FAMILIES, counts, strict=True)
    ]
    rows = [n for n in rail if n["attrs"].get("class") == "rail-row"]
    assert sum(counts) == len(rows) == len(REGISTRY)
    names = [
        (n["attrs"]["title"], text(n))
        for r in rows[:2]
        for n in walk(r)
        if n["attrs"].get("class") == "name"
    ]
    assert names == [("metadata.create", "create"), ("metadata.delete", "delete")]
    assert dom(page, "?b=metadata.create", ":url", "key=j") == "?b=metadata.delete"
    assert dom(page, "?b=metadata.create", ":url", "key=Enter") == (
        "?view=bench&b=metadata.create"
    )


@needs_node
def test_the_clean_tile_and_sentence_follow_the_systems_chips(report: Path) -> None:
    """Hiding b keeps the Clean comparisons count and labels it for all
    systems. A broken promise keeps its sentence."""
    page = (report / "explorer" / "graphs.html").read_text()

    def band(search: str) -> tuple[list[str], str]:
        nodes = list(walk(dom(page, search, "overview")))
        tiles = [
            text(n)
            for n in nodes
            if n["attrs"].get("class") == "kpi"
            and text(n).startswith("Clean comparisons")
        ]
        (sentence,) = [n for n in nodes if n["attrs"].get("class") == "sentence"]
        return tiles, text(sentence)

    tiles, sentence = band("?")
    assert tiles == [
        "Clean comparisons8 / 10differ only in target · all placements",
    ]
    hidden, same = band("?hide=b")
    assert hidden == [
        "Clean comparisons8 / 10differ only in target · all placements · all systems",
    ]
    assert (
        same
        == sentence
        == "Promise broken: fcntl_exclusion in coord.lock on b at 2r·2n, 2 of 54,000"
    )
    assert view(report)["overview"]["verdicts"]["2r·2n"]["sentence"] == same


@needs_node
def test_the_band_holds_no_count_and_a_stale_kpi_link_keeps_every_row(
    tmp_path: Path,
) -> None:
    """With no broken promise and no plan, the verdict band has no sentence for
    any set of shown systems, and a link whose `kpi` names no tile of the page
    keeps every scoreboard row."""
    argv = ["report"]
    for name in "abc":
        (tmp_path / name).mkdir()
        for r in system(name):
            if r.scenario != "coord.lock":
                (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    assert main([*argv, "--out", str(tmp_path / "out"), "--json"]) == 0
    replicate(tmp_path / "out")
    page = (tmp_path / "out" / "explorer" / "graphs.html").read_text()
    pages = {
        query: list(walk(dom(page, query, "overview")))
        for query in ("?", "?hide=b", "?hide=c", "?kpi=grade")
    }
    sentences = []
    for query in ("?", "?hide=b", "?hide=c"):
        band = next(
            n for n in pages[query] if n["attrs"].get("class") == "verdict-band"
        )
        (sentence,) = [
            text(n)
            for n in band["children"]
            if n["tag"] == "span" and n["attrs"].get("class") == "sentence"
        ]
        sentences.append(sentence)
    assert sentences == ["", "", ""]
    labels = [
        "metadata.create · MD ops/s ↑",
        "metadata.delete · MD ops/s ↑",
        "metadata.mkdir · MD ops/s ↑",
        "metadata.rename · MD ops/s ↑",
        "metadata.stat · MD ops/s ↑",
    ]
    for query in ("?", "?kpi=grade"):
        table = next(n for n in pages[query] if n["attrs"].get("class") == "scoreboard")
        assert [
            text(n) for n in walk(table) if n["attrs"].get("class") == "label"
        ] == labels


@needs_node
def test_a_client_timed_headline_ranks_no_system(tmp_path: Path) -> None:
    """coord.append's headline ranks no system, since its append times the
    client. a appends in half b's time beside a metadata.create row of the same
    two systems. The create row gets a pair phrase and the append row gets
    no fill, no pair phrase, and no arrow. Left off the Board, it reads as a
    benchmark that both systems ran, not as a control. Its Dossier says what the latency
    counts."""
    out = catalog_report(
        tmp_path,
        **{
            name: repeats(3, "metadata.create", "create", 2, 2, ops)
            + repeats(3, "coord.append", "append", 2, 2, ops)
            for name, ops in (("a", 1000), ("b", 500))
        },
    )
    page = (out / "explorer" / "graphs.html").read_text()
    append = row(replicate(out), "coord.append")
    assert append["label"] == "coord.append · latency p99"
    assert shaded(append, "a|b") == {
        "confounds": [],
        "shades": {},
    }
    board = list(walk(dom(page, "?", "overview")))
    create_head, append_head = [
        n for n in board if n["tag"] == "th" and n["attrs"].get("scope") == "row"
    ]
    assert label_marks(walk(create_head)) == [
        ("↺", "ranking needs replication: 1 campaign")
    ]
    assert label_marks(walk(append_head)) == []
    assert [
        text(n) for n in board if n["attrs"].get("class") == "l2" and "than" in text(n)
    ] == ["a 2× higher than b"]
    left = walk(dom(page, "?view=board&pick=metadata.create", "families"))
    assert [text(n) for n in left if n["attrs"].get("class") == "leftitem"] == [
        "coord.append2 of 2 systems at 2r·2n"
    ]
    dossier = list(walk(dom(page, "?view=bench&b=coord.append", "families")))
    notes = [(n["attrs"].get("class"), text(n)) for n in dossier if n["tag"] == "p"]
    assert [t for c, t in notes if c == "note ratio"] == []
    assert (
        "Append latency and rate count appends the client accepted, not appends "
        "that reached the server." in [t for _, t in notes]
    )


def facts_arm(
    name: str, cpu: str, cpus: int, kernel: str, ns: int, scenario: str, phases: str
) -> list[RunRecord]:
    """Three records of system `name`, each phase of `phases` (space separated)
    taking `ns` per op, on nodes with `cpu`, `cpus`, and `kernel`."""
    out = []
    for i in range(3):
        r = make_record(
            *(make_phase([(0, ns, 0, 100)], name=p) for p in phases.split()),
            scenario=scenario,
            params={"agents_per_rank": 1, "share": "private"}
            if scenario == "agent.session"
            else {},
            run_id=f"{name}{i}",
            path=f"/mnt/{name}",
        )
        facts = [
            f.model_copy(update={"cpu_model": cpu, "cpus": cpus, "kernel": kernel})
            for f in r.node_facts or []
        ]
        r = r.model_copy(update={"node_facts": facts})
        out.append(RunRecord.model_validate(r.model_dump(mode="json")))
    return out


def in_memory(records: list[RunRecord]) -> tuple[graphs_page.GraphsView, str]:
    """The `GraphsView` and graphs page of `records`, each run named by its run
    id's first letter."""
    s = build_summary(records, runs={r.run_id: r.run_id[0] for r in records})
    runs = build_explorer(s, {r.run_id + ".json": r for r in records})
    return graphs_page.graphs_view(runs, s, "t"), graphs_page.render_graphs(
        runs, s, "t"
    )


Boards = tuple[list[RunRecord], Summary, dict[str, list[ScoreRow]]]


def boards_of(systems: dict[str, list[RunRecord]]) -> Boards:
    """Return the records of `systems`, their summary with each system a run of
    its own, and the summary's scoreboard rows by placement."""
    records = [r for rs in systems.values() for r in rs]
    s = build_summary(
        records, runs={r.run_id: n for n, rs in systems.items() for r in rs}
    )
    return records, s, _boards(records, s)


def _boards(records: list[RunRecord], s: Summary) -> dict[str, list[ScoreRow]]:
    """Return the scoreboard rows by placement of the graphs page of `records`
    and their summary `s`."""
    runs = build_explorer(s, {r.run_id + ".json": r for r in records})
    return graphs_page.graphs_view(runs, s, "t").overview.boards


def replicated_board(
    boards: Boards,
    benchmark: str,
    place: str,
    metric: ReplicationMetric,
    state: ReplicationState,
) -> tuple[ScoreRow, ScoreRow]:
    """Return the scoreboard row of `benchmark` at `place` of `boards_of`
    output `boards`, first without `replication` rows, then with a row of
    `metric` in `state` for every cell of `benchmark`."""
    records, s, alone = boards

    def board_row(found: dict[str, list[ScoreRow]]) -> ScoreRow:
        return next(r for r in found[place] if r.benchmark == benchmark)

    rows = [
        ReplicationRow(
            **c.model_dump(
                include={"cell", "cell_label", "scenario", "phase", "role", "pass_"}
            ),
            target_label=c.target_label,
            fs_type="ext4",
            export="/dev/loop0",
            metric=metric,
            medians=[1.0, 1.0],
            log_ratio=0.0,
            band=0.1,
            pooled_median=1.0,
            state=state,
            reason=None,
        )
        for c in s.cells
        if c.scenario == benchmark
    ]
    replicated = s.model_copy(update={"replication": rows})
    return board_row(alone), board_row(_boards(records, replicated))


@pytest.fixture(scope="module")
def three_families() -> Boards:
    """Systems a and b of the catalog's metadata, coord, and checkpoint records,
    a at twice b's rates."""
    return boards_of(
        {
            n: [
                *catalog_fixtures.metadata(k),
                *catalog_fixtures.coord(k),
                *catalog_fixtures.checkpoint(k),
            ]
            for n, k in (("a", 2), ("b", 1))
        }
    )


@pytest.mark.parametrize(
    ("benchmark", "metric", "state", "why"),
    [
        ("metadata.create", "ops_per_s", "replicated", None),
        ("metadata.create", "ops_per_s", "no band", "no A/A band"),
        ("metadata.create", "ops_per_s", "differs", "differs"),
        ("metadata.create", "latency_p50_ns", "replicated", "not compared"),
        ("coord.lock", "latency_p99_ns", "replicated", None),
        ("checkpoint.torch_save", "throughput_bps", "replicated", None),
    ],
)
def test_each_cell_says_why_it_does_not_replicate(
    three_families: Boards,
    benchmark: str,
    metric: ReplicationMetric,
    state: ReplicationState,
    why: str | None,
) -> None:
    """a and b form a clean solid pair at 2r·2n. Without `replication` rows each
    headline cell reads `1 campaign`. With a row of `metric` in `state` for
    every cell of `benchmark`, a cell replicates when the row of its headline
    metric reads `replicated`, or the row of its rate for a headline that
    replication does not compare, such as torch_save's max. A cell without such
    a row is `not compared`. The pair ranks when both cells replicate."""
    alone, r = replicated_board(three_families, benchmark, "2r·2n", metric, state)
    assert [c.unreplicated for c in alone.cells] == ["1 campaign"] * 2
    assert [c.unreplicated for c in r.cells] == [why] * 2
    v = view_of(r, "a", "b")
    assert v is not None
    assert v["members"] == (["a", "b"] if why is None else [])


def test_a_mixed_fio_row_is_not_compared() -> None:
    """Replication compares only a phase's `all` cell, so the read row that a
    mixed fio section's scoreboard row reads is `not compared` even when its
    phase replicates."""
    mixed = RunRecord.model_validate_json(FIO_MIXED.read_text())
    systems = {
        n: [
            mixed.model_copy(update={"run_id": f"fio-{n}{i}", "job_id": None})
            for i in range(3)
        ]
        for n in "ab"
    }
    boards = boards_of(systems)
    _, r = replicated_board(boards, "fio.job", "1r·1n", "throughput_bps", "replicated")
    assert (list(r.variant_words), [c.unreplicated for c in r.cells]) == (
        ["read-and-write-80 read"],
        ["not compared"] * 2,
    )


def page_phrases(page: str, query: str) -> dict[str, list[str]]:
    nodes = list(walk_dom(fake_dom.dom(page, "families", query)))
    return {
        cls: [text_of(n) for n in nodes if n.get("attrs", {}).get("class") == cls]
        for cls in ("note ratio", "chip confounds")
    }


def walk_dom(n: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield n
    for child in n.get("children", []):
        yield from walk_dom(child)


def text_of(n: dict[str, Any]) -> str:
    return str(n.get("text", "")) + "".join(text_of(c) for c in n.get("children", []))


FACT_KEYS = ["node_facts.cpu_model", "node_facts.cpus", "node_facts.kernel"]


@needs_node
def test_pairs_keep_the_confounds_of_each_system_pair(tmp_path: Path) -> None:
    """When names include `A|B` and `B|C`, the scoreboard shows a CPU model
    confound for `A|B` against `C` and a kernel confound for `A` against
    `B|C`. The pair `A` and `C` has no confounds."""
    out = graphs_report(
        tmp_path,
        **{
            name: facts_arm(name, cpu, 64, kernel, 10**9, "metadata.create", "create")
            for name, cpu, kernel in (
                ("A", "x", "p"),
                ("A|B", "y", "p"),
                ("B|C", "x", "q"),
                ("C", "x", "p"),
            )
        },
    )
    (row,) = [
        r
        for r in view(out)["overview"]["boards"]["1r·1n"]
        if r["benchmark"] == "metadata.create"
    ]
    for left, right, keys in (
        ("A", "C", []),
        ("A", "B|C", ["node_facts.kernel"]),
        ("A|B", "C", ["node_facts.cpu_model"]),
    ):
        pair = view_of(row, left, right)
        assert pair is not None
        assert pair["confounds"] == keys


def test_distinct_held_combinations_keep_their_selections(tmp_path: Path) -> None:
    """Two conda selections put `|spec=` in different held params, and each
    shows its own install latency. The `/cache` and `/spec` selection reads
    `10.0 ms`."""
    out = graphs_report(
        tmp_path,
        a=[
            catalog_fixtures.rec(
                "workflow.conda",
                "install",
                1,
                1,
                100,
                duration_ns=ns,
                params={"source_pkgs": source, "spec": spec, "pkgs_dir": "target"},
            )
            for source, spec, ns in (
                ("/cache", "/spec", 10**9),
                ("/cache|spec=/part", "/other", 2 * 10**9),
                ("/cache", "/part|spec=/other", 3 * 10**9),
            )
        ],
    )
    selections = view(out)["overview"]["selections"]["workflow.conda:install"]
    assert {
        (s["held"]["source_pkgs"], s["held"]["spec"]): s["row"]["cells"][0]["value"]
        for s in selections.values()
        if s["held"].keys() >= {"source_pkgs", "spec"}
    } == {
        ("/cache", "/spec"): "10.0 ms",
        ("/cache|spec=/part", "/other"): "20.0 ms",
        ("/cache", "/part|spec=/other"): "30.0 ms",
    }


def test_same_display_words_keep_their_own_scoreboard_variants(tmp_path: Path) -> None:
    """Two `agent.tools` mix paths ending in `read-heavy@1` keep separate
    scoreboard rows and selections, and only `two/read-heavy@1` shows a
    value from the other placement. `bash-only@1` keeps its own row and
    selection without a nearby value."""
    out = graphs_report(
        tmp_path,
        **{
            system: [
                catalog_fixtures.rec(
                    "agent.tools",
                    "op-view",
                    ranks,
                    1,
                    100,
                    duration_ns=ns,
                    params={"mix": mix},
                )
                for ranks, mix, ns in samples
            ]
            for system, samples in {
                "a": [
                    (1, "one/read-heavy@1", 10**9),
                    (1, "two/read-heavy@1", 2 * 10**9),
                    (1, "bash-only@1", 3 * 10**9),
                ],
                "b": [(2, "two/read-heavy@1", 4 * 10**9)],
            }.items()
        },
    )
    ov = view(out)["overview"]
    (row,) = [r for r in ov["boards"]["1r·1n"] if r["benchmark"] == "agent.tools"]
    variants = sorted([row, *row["variants"]], key=lambda v: v["cells"][0]["value"])
    assert [(v["variant_words"], v["cells"][0]["value"]) for v in variants] == [
        (["mix read-heavy@1"], "10.0 ms"),
        (["mix read-heavy@1"], "20.0 ms"),
        (["mix bash-only@1"], "30.0 ms"),
    ]
    assert [v["cells"][1]["near"] for v in variants] == [
        None,
        {"check": None, "hollow": True, "place": "2r·1n", "value": "40.0 ms"},
        None,
    ]
    assert {
        s["held"]["mix"]: s["row"]["cells"][0]["value"]
        for s in ov["selections"]["agent.tools:op-view"].values()
        if s["place"] == "1r·1n"
    } == {
        "one/read-heavy@1": "10.0 ms",
        "two/read-heavy@1": "20.0 ms",
        "bash-only@1": "30.0 ms",
    }


@needs_node
def test_hidden_first_system_keeps_the_pair_confounds() -> None:
    """`comparisons` join a with b and a with c only, yet b beside c, as when the
    reader hides a, names the CPU model, CPU count, and kernel they differ in,
    on the view and in the pair phrase, and ranks neither system."""
    records = [
        *facts_arm("a", "Xeon", 112, "6.8", 10**9, "metadata.create", "create"),
        *facts_arm("b", "EPYC", 64, "6.9", 2 * 10**9, "metadata.create", "create"),
        *facts_arm("c", "ARM", 32, "6.10", 4 * 10**9, "metadata.create", "create"),
    ]
    view, page = in_memory(records)
    (r,) = [
        x for x in view.overview.boards["1r·1n"] if x.benchmark == "metadata.create"
    ]
    v = view_of(r, "b", "c")
    assert v is not None
    assert (v["confounds"], v["members"]) == (FACT_KEYS, [])
    assert page_phrases(page, "?view=bench&b=metadata.create&hide=a")["note ratio"] == [
        "b 2× higher than c · CPU model, CPU count, kernel differ too"
    ]


def module_arms() -> list[RunRecord]:
    """The `facts_arm` records of systems a, b, and c, c twice as fast, on nodes
    on NFS that show the `nfs` module at 1.2.0, no modules, and 1.2.1."""
    records = []
    for name, version, ns in (("a", "1.2.0", 2), ("b", None, 2), ("c", "1.2.1", 1)):
        modules = (
            None
            if version is None
            else {"nfs": ModuleIdentity(version=version, srcversion=None)}
        )
        for r in facts_arm(
            name, "Xeon", 112, "6.8", ns * 10**9, "metadata.create", "create"
        ):
            facts = [
                f.model_copy(update={"modules": modules}) for f in r.node_facts or []
            ]
            target = r.target.model_copy(update={"fs_type": "nfs4"})
            records.append(r.model_copy(update={"node_facts": facts, "target": target}))
    return records


def test_pair_confounds_skip_unknown_modules() -> None:
    """Client modules confound a pair only when both systems' records hold them:
    a against c, joined by `comparisons`, and b against c, which no row joins,
    as when the reader hides a, treat b's missing modules alike."""
    view, _ = in_memory(module_arms())
    (row,) = [
        x for x in view.overview.boards["1r·1n"] if x.benchmark == "metadata.create"
    ]
    assert {
        (a, b): row.pairs[a][b].confounds
        for a, b in (("a", "b"), ("a", "c"), ("b", "c"))
    } == {
        ("a", "b"): [],
        ("a", "c"): ["node_facts.modules.nfs"],
        ("b", "c"): [],
    }


@needs_node
def test_pair_phrase_names_client_modules() -> None:
    """The pair phrase of a against c names the modules in words."""
    _, page = in_memory(module_arms())
    assert page_phrases(page, "?view=bench&b=metadata.create&hide=b")["note ratio"] == [
        "c 2× higher than a · client module nfs differs too"
    ]


@needs_node
def test_a_phase_card_read_by_cost_keeps_its_confounds() -> None:
    """agent.session's steady card ranks no system, since the scoreboard reads
    its differences from node-local. Its views keep the confounds and its pair
    phrase names them, as the startup card's does."""
    records = [
        *facts_arm("a", "Xeon", 112, "6.8", 10**9, "agent.session", "startup steady"),
        *facts_arm(
            "b", "EPYC", 64, "6.9", 2 * 10**9, "agent.session", "startup steady"
        ),
    ]
    view, page = in_memory(records)
    steady = view_of(
        view.overview.selections["agent.session:steady"]['["1r·1n",[]]'].row, "a", "b"
    )
    assert steady is not None
    assert steady["members"] == []
    assert steady["confounds"] == ["effective_cpus unknown", *FACT_KEYS]
    words = "CPU model, CPU count, kernel differ"
    assert page_phrases(page, "?view=bench&b=agent.session")["note ratio"] == [
        f"a 2× faster than b · {words}, effective_cpus unknown too",
        f"a 2× faster than b · {words} too",
    ]


BAD = (check("atomic_replace", True, 1000, 2),)
TREE = ("share tree: 6 / 3k ✕", "share tree:\natomic_replace: 6 of 3,000")


@needs_node
@pytest.mark.parametrize(
    ("more", "line", "claim"),
    [
        ([], TREE, "Promise broken: atomic_replace on a in share tree"),
        (
            [(1, "dir", (check("atomic_replace", True, 1000, 0),))],
            TREE,
            "Promise broken: atomic_replace on a in share tree",
        ),
        (
            [(4, "private", BAD)],
            ("promise broken 12 / 6k ✕", "atomic_replace: 12 of 6,000"),
            "Promise broken: atomic_replace on a",
        ),
    ],
    ids=["tree", "held_dir", "own_level"],
)
def test_a_check_line_names_the_variant_that_broke_it(
    more: list[tuple[int, str, tuple[SemanticsCheck, ...]]],
    line: tuple[str, str],
    claim: str,
) -> None:
    """a's agent.session `share tree` repeats each break atomic_replace twice and
    fail on it, and its `share private` repeats at `agents_per_rank` 1 check
    nothing. The scoreboard's startup cell, which reads `share private`, opens
    its broken promise with `share tree` in place of `promise broken`, and so do
    its tooltip and the claim of the Board tile and of each Dossier part, the
    steady part's too, whose card holds no scoreboard variant. The line counts
    only the `share tree` repeats, also beside `share dir` repeats whose checks
    held. When `share private` repeats at `agents_per_rank` 4 also break it, the
    cell's own variant broke the promise, so the line and the claims name no
    variant and count every repeat."""
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="torn", rank=0)
    kinds = [(1, "private", ()), (1, "tree", BAD), *more]
    records = [
        make_record(
            *(make_phase([(0, 10**9, 0, 100)], name=p) for p in ("startup", "steady")),
            scenario="agent.session",
            params={"agents_per_rank": agents, "share": share},
            run_id=f"a-{share}-{agents}-{i}",
            status="failed" if sem else "ok",
            error=error if sem else None,
            semantics=sem,
        )
        for agents, share, sem in kinds
        for i in range(3)
    ]
    _, page = in_memory(records)
    board = list(walk(dom(page, "", "overview")))
    lines = [
        (text(n), n["attrs"]["title"])
        for n in board
        if n["attrs"].get("class") == "l2 crit"
    ]
    assert lines == [line]
    board_query = "?view=board&pick=agent.session"
    for query, parts in ((board_query, 1), ("?view=bench&b=agent.session", 2)):
        found = walk(dom(page, query, "families"))
        claims = [text(n) for n in found if n["attrs"].get("class") == "claim"]
        assert claims == [claim] * parts


@needs_node
def test_unjoined_agent_pair_keeps_the_unknown_allocation() -> None:
    """No `comparisons` row joins b with c, and their agent.session steady cells
    have no raw docs, so no `effective_cpus`. b beside c, as when the reader
    hides a, still names `effective_cpus unknown` with the facts they differ in,
    on the view and in the steady pair phrase."""
    phases = "startup steady"
    records = [
        *facts_arm("a", "Xeon", 112, "6.8", 10**9, "agent.session", phases),
        *facts_arm("b", "EPYC", 64, "6.9", 2 * 10**9, "agent.session", phases),
        *facts_arm("c", "ARM", 32, "6.10", 4 * 10**9, "agent.session", phases),
    ]
    view, page = in_memory(records)
    v = view_of(
        view.overview.selections["agent.session:steady"]['["1r·1n",[]]'].row, "b", "c"
    )
    assert v is not None
    assert v["confounds"] == ["effective_cpus unknown", *FACT_KEYS]
    words = "CPU model, CPU count, kernel differ"
    assert page_phrases(page, "?view=bench&b=agent.session&hide=a")["note ratio"] == [
        f"b 2× faster than c · {words}, effective_cpus unknown too",
        f"b 2× faster than c · {words} too",
    ]


def paired_arm(name: str, pairs: list[tuple[str, str]]) -> list[RunRecord]:
    """Two metadata.create records of system `name` per CPU model and kernel of
    `pairs`, each on nodes with that pair."""
    out = []
    for i, (cpu, kernel) in enumerate(pairs * 2):
        r = facts_arm(name, cpu, 64, kernel, 10**9, "metadata.create", "create")[0]
        out.append(r.model_copy(update={"run_id": f"{name}{i}"}))
    return out


@pytest.mark.parametrize(
    ("pairs", "found"),
    [
        ([("x", "p"), ("y", "q")], set()),
        ([("x", "q"), ("y", "p")], {"node_facts.cpu_model", "node_facts.kernel"}),
    ],
    ids=["matched", "crossed"],
)
def test_unjoined_pair_compares_client_fields_jointly(
    pairs: list[tuple[str, str]], found: set[str]
) -> None:
    """`comparisons` join a with b and a with c only. b's records pair CPU
    models x and y with kernels p and q. When c's pair them alike, b beside c
    is clear; when c's pair x with q and y with p, each field alone makes up
    the same shares on both sides, yet the dashboard names both fields, as
    `evaluate.confounds` does for an A/B of b against c."""
    records = [
        *paired_arm("a", [("x", "p")]),
        *paired_arm("b", [("x", "p"), ("y", "q")]),
        *paired_arm("c", pairs),
    ]
    view, _ = in_memory(records)
    (r,) = [
        x for x in view.overview.boards["1r·1n"] if x.benchmark == "metadata.create"
    ]
    b, c = ([x for x in records if x.run_id[0] == n] for n in "bc")
    assert confounds(b, c, (), "create").clients == found
    assert set(r.pairs["b"]["c"].confounds) == found


def mounted_arm(
    name: str,
    pairs: list[tuple[str, str]],
    scenario: str = "metadata.create",
    phases: str = "create",
) -> list[RunRecord]:
    """Two `scenario` records of system `name` per CPU model and nconnect of
    `pairs`, each measuring `phases` (space separated) on a node of that CPU
    model that mounted its nfs4 target with that nconnect."""
    out = []
    for i, (cpu, nconnect) in enumerate(pairs * 2):
        r = facts_arm(name, cpu, 64, "6.8", 10**9, scenario, phases)[0]
        options = {"vers": "4.2", "nconnect": nconnect}
        mount = NodeMount(source="srv:/export", options=options)
        facts = [f.model_copy(update={"mounts": [mount]}) for f in r.node_facts or []]
        target = r.target.model_copy(
            update={"fs_type": "nfs4", "mount_options": options}
        )
        update = {"run_id": f"{name}{i}", "node_facts": facts, "target": target}
        out.append(r.model_copy(update=update))
    return out


@pytest.mark.parametrize(
    ("pairs", "found"),
    [
        ([("x", "1"), ("y", "8")], []),
        ([("x", "8"), ("y", "1")], ["node_facts.cpu_model"]),
    ],
    ids=["matched", "crossed"],
)
def test_unjoined_pair_compares_whole_configurations(
    pairs: list[tuple[str, str]], found: list[str]
) -> None:
    """`comparisons` join a with b and a with c only. b's records ran CPU model
    x on nconnect=1 and y on nconnect=8. When c's ran x on nconnect=8 and y on
    nconnect=1, each CPU model and each nconnect makes up the same share of
    both sides, yet b beside c is confounded by the CPU model, as the
    `cell_pairs` row of the two cells holds it. nconnect, a key of the
    targets' mount options, is what a system is."""
    records = [
        *mounted_arm("a", [("x", "1")]),
        *mounted_arm("b", [("x", "1"), ("y", "8")]),
        *mounted_arm("c", pairs),
    ]
    view, _ = in_memory(records)
    (r,) = [
        x for x in view.overview.boards["1r·1n"] if x.benchmark == "metadata.create"
    ]
    s = build_summary(records, runs={x.run_id: x.run_id[0] for x in records})
    cells = {c.target_label: c.cell for c in s.cells}
    (row,) = [
        x
        for x in s.cell_pairs
        if {x.baseline_cell, x.target_cell} == {cells["b"], cells["c"]}
    ]
    assert (r.pairs["b"]["c"].confounds, row.confounds) == (
        found,
        ["nconnect", *found] if found else [],
    )


def test_unjoined_pair_of_other_work_reads_the_params_it_differs_in() -> None:
    """As the crossed case of `test_unjoined_pair_compares_whole_configurations`,
    but c ran `files_per_rank=101` where a and b left it unset, so no
    `comparisons` row joins c with a or b, and no `cell_pairs` row does either.
    b beside c reads only `files_per_rank`, the param it differs in, though
    their records pair the CPU models differently with their mounts."""
    other = [
        r.model_copy(update={"params": {"files_per_rank": 101}})
        for r in mounted_arm("c", [("x", "8"), ("y", "1")])
    ]
    records = [
        *mounted_arm("a", [("x", "1")]),
        *mounted_arm("b", [("x", "1"), ("y", "8")]),
        *other,
    ]
    view, _ = in_memory(records)
    (r,) = [
        x for x in view.overview.boards["1r·1n"] if x.benchmark == "metadata.create"
    ]
    s = build_summary(records, runs={x.run_id: x.run_id[0] for x in records})
    label = {c.cell: c.target_label for c in s.cells}
    rows = [
        sorted((label[x.baseline_cell], label[x.target_cell])) for x in s.cell_pairs
    ]
    assert (r.pairs["b"]["c"].confounds, r.pairs["b"]["c"].moved, rows) == (
        ["files_per_rank"],
        ["files_per_rank"],
        [["a", "b"]],
    )


Alike = tuple[str, str, dict[str, Any]]
"""The scenario of a system's records, the phases each measured, and its
params."""


@pytest.mark.parametrize(
    ("mine", "theirs"),
    [
        pytest.param(
            ("metadata.create", "create", {"file_size": 1_048_576}),
            ("metadata.create", "create", {"file_size": 1_048_577}),
            id="sizes-of-one-label",
        ),
        pytest.param(
            ("metadata.create", "create", {"files_per_rank": None}),
            ("metadata.create", "create", {}),
            id="null-and-unset",
        ),
        pytest.param(
            ("metadata.create", "create", {"files_per_rank": [5]}),
            ("metadata.create", "create", {"files_per_rank": 5}),
            id="one-value-list",
        ),
        pytest.param(
            ("data.read", "read-4096", {"file_size": [4096]}),
            ("data.read", "read-4096 read-65536", {"file_size": [4096, 65536]}),
            id="data-phase-size",
        ),
        pytest.param(
            ("metadata.stat", "stat-5", {"revisit_s": [5]}),
            ("metadata.stat", "stat-5 stat-10", {"revisit_s": [5, 10]}),
            id="revisit-interval",
        ),
    ],
)
def test_unjoined_pair_whose_params_read_alike_compares_whole_configurations(
    mine: Alike, theirs: Alike
) -> None:
    """b's records ran CPU model x on nconnect=1 and y on nconnect=8 as `mine`,
    and c's ran x on nconnect=8 and y on nconnect=1 as `theirs`, a phase
    `stat-<s>` revisiting its files every s seconds. The params differ, so no
    `comparisons` row joins the two, but the page reads each param of the two
    cells alike: 1 MiB for 1048576 and 1048577 bytes, `not set` for a null and a
    missing param, 5 for `[5]` and 5, the phase's own `file_size` for a data
    phase `read-4096`, and the phase's interval for `stat-5`. So the two ran no
    other work as the page reads them, and their `cell_pairs` row confounds them
    by the CPU model."""
    records = []
    for name, pairs, (scenario, phases, params) in (
        ("b", [("x", "1"), ("y", "8")], mine),
        ("c", [("x", "8"), ("y", "1")], theirs),
    ):
        for record in mounted_arm(name, pairs, scenario, phases):
            measured = [
                p.model_copy(update={"revisit": revisit_block(p.name)})
                if p.name.startswith("stat-")
                else p
                for p in record.phases
            ]
            update = {"params": params, "phases": measured}
            records.append(record.model_copy(update=update))
    view, _ = in_memory(records)
    (r,) = [x for x in view.overview.boards["1r·1n"] if x.benchmark == mine[0]]
    assert (r.pairs["b"]["c"].confounds, r.pairs["b"]["c"].moved) == (
        ["node_facts.cpu_model"],
        [],
    )


def revisit_block(phase: str) -> RevisitRecord:
    """The revisit block of `phase`, `stat-<s>`: every due stat of 4 rounds of 100
    files at interval s done on time."""
    return RevisitRecord(
        interval_s=float(phase.removeprefix("stat-")),
        rounds=4,
        due=400,
        done=400,
        late=0,
        response=ScanLatency(p50_ns=3100, p90_ns=5000, p99_ns=9000),
        bridge_ns=None,
    )


def test_cell_pairs_grow_with_the_cells_of_one_work() -> None:
    """data.write ran each of 6 `files_per_rank` values 3 times on each of 3
    targets. `cell_pairs` holds the 18 pairs of cells on two targets at one
    value, never two values, so its rows grow with the values, not with their
    square. Every lookup of a `cell_pairs` row that the graphs page's
    scoreboard makes, one for t1 beside t2 at each value, as `comparisons`
    join t0 with each, finds its row or has a work difference."""
    records: list[RunRecord] = []
    for t, files, _ in itertools.product(range(3), range(100, 106), range(3)):
        i = len(records)
        phase = make_phase(
            [(0, 10**9, 4096 * 100, 100), (1, 10**9, 4096 * 100, 100)], name="write"
        )
        records.append(
            make_record(
                phase,
                params={"files_per_rank": files, "seed": 0},
                path=f"/mnt/t{t}",
                run_id=f"run-{i}",
                started_at=T0 + timedelta(minutes=i),
            )
        )
    s = build_summary(records)
    label = {c.cell: c.target_label for c in s.cells}
    value = {r.cell: r.params["files_per_rank"] for r in s.runs}
    rows = {
        (
            label[x.baseline_cell],
            label[x.target_cell],
            value[x.baseline_cell],
            value[x.target_cell],
        )
        for x in s.cell_pairs
    }
    t0, t1, t2 = (f"ext4:/mnt/t{t}" for t in range(3))
    assert (len(s.cell_pairs), rows) == (
        18,
        {
            (a, b, v, v)
            for a, b in ((t0, t1), (t0, t2), (t1, t2))
            for v in range(100, 106)
        },
    )
    found = {
        (frozenset((x.baseline_cell, x.target_cell)), x.phase) for x in s.cell_pairs
    }
    looked: list[tuple[str, str, str]] = []
    real = overview_module._pair_confounds

    def spy(summary: Summary, pairs: Any, a: CellRow, b: CellRow) -> set[str]:
        looked.append((a.cell, b.cell, a.phase))
        return real(summary, pairs, a, b)

    held = {c.row.cell: c for p in parts_of(s)["data.write"].values() for c in p.cells}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(overview_module, "_pair_confounds", spy)
        runs = build_explorer(s, {r.run_id + ".json": r for r in records})
        graphs_page.graphs_view(runs, s, "t")
    missed = [
        (a, b)
        for a, b, phase in looked
        if (frozenset((a, b)), phase) not in found and not moved(held[a], held[b])
    ]
    seen = {(*sorted((label[a], label[b])), value[a]) for a, b, _ in looked}
    assert (missed, seen) == ([], {(t1, t2, v) for v in range(100, 106)})


def startup(iterations: int, max_ns: dict[int, int]) -> list[RunRecord]:
    """3 agent.session startup repeats at 1r·1n per `agents_per_rank` level of
    `max_ns`, each run for `iterations` steps, with that latency max."""
    out = []
    for per, ns in max_ns.items():
        for r in catalog_fixtures.repeats(
            3,
            "agent.session",
            "startup",
            1,
            1,
            per,
            params={"agents_per_rank": per, "iterations": iterations},
        ):
            phase = r.phases[0]
            latency = phase.latency.model_copy(update={"max_ns": ns})
            phase = phase.model_copy(update={"latency": latency})
            out.append(r.model_copy(update={"phases": [phase]}))
    return out


def opened(out: Path, card: str, place: str) -> dict[str, Any]:
    """The row of the selection that `card` opens on at `place`."""
    ov = view(out)["overview"]
    return dict(ov["selections"][card][ov["opens"][card][place]]["row"])


def test_a_param_that_moves_with_the_system_picks_no_cell(tmp_path: Path) -> None:
    """fs ran 7000 iterations and local 60000 at every
    agents_per_rank level. The startup card opens on the fs startup max of
    1.35 s beside local's 41.6 ms with `iterations` as their confound, not `fs:
    no record`, ranking no system. The scoreboard reads steady, and the
    Dossier's startup lines vary agents_per_rank."""
    out = catalog_fixtures.report(
        tmp_path,
        fs=startup(7000, {1: 1_350_000_000, 2: 2_950_000_000}),
        local=startup(60000, {1: 41_600_000, 2: 90_000_000}),
    )
    got = opened(out, "agent.session:startup", "1r·1n")
    assert cells(got, "value") == {"fs": "1.35 s", "local": "41.6 ms"}
    assert cells(got, "reason") == {"fs": None, "local": None}
    assert view_of(got, "fs", "local") == {
        "confounds": ["iterations"],
        "members": [],
        "unreplicated": None,
        "moved": ["iterations"],
    }
    (part,) = [
        p
        for b in view(out)["benchmarks"]
        if b["name"] == "agent.session"
        for p in b["parts"]
    ]
    lead = part["lead"]["spec"]
    assert lead["x"]["title"] == (
        "Agents on 1 node, log2 (Nr·Mn: N ranks on M nodes · "
        "agents per rank · agents per node)"
    )
    assert lead["x"]["short"] == ["1 agent\n1r·1n", "2 agents\n1r·1n"]
    assert lead["held"] == []
    assert part["footnotes"] == [
        "iterations differs by system: fs 7000, local 60000",
        (
            "rank spread omitted at 1 agent · 1r·1n, 2 agents · 1r·1n: needs 2 "
            "working ranks per repeat; repeats have 1"
        ),
    ]


def test_a_system_with_cells_off_the_pick_keeps_its_own_cell(tmp_path: Path) -> None:
    """When fs ran 7000 and 3500 iterations and local 60000, iterations does not
    move with the system and no value of it is shared, so `_at` picks fs's first
    cell and local keeps its own 60000 cell in the startup card, never `no
    record` or a missing value, and the pair names iterations as the work that
    differs."""
    out = catalog_fixtures.report(
        tmp_path,
        fs=[*startup(3500, {1: 1_000_000_000}), *startup(7000, {1: 1_350_000_000})],
        local=startup(60000, {1: 41_600_000}),
    )
    got = opened(out, "agent.session:startup", "1r·1n")
    assert cells(got, "value") == {"fs": "1.00 s", "local": "41.6 ms"}
    assert cells(got, "reason") == {"fs": None, "local": None}
    assert (view_of(got, "fs", "local") or {})["moved"] == ["iterations"]


def test_a_held_value_that_differs_by_system_at_one_placement_keeps_both(
    tmp_path: Path,
) -> None:
    """fs ran 7000 iterations at 1r·1n and 3500 at 2r·2n and local 60000 at
    both, so iterations moves neither with the system over every placement nor
    with the placement. At each placement the selection that the card opens on
    holds both systems' cells, holds no iterations value, and names iterations
    as the work that differs, each iterations value keeps its own selection,
    and every row chart has a row that draws each system's own cell."""

    def runs(spec: list[tuple[int, int, int]]) -> list[RunRecord]:
        out = []
        for ranks, iterations, ns in spec:
            for r in catalog_fixtures.repeats(
                3,
                "agent.session",
                "startup",
                ranks,
                ranks,
                1,
                params={"agents_per_rank": 1, "iterations": iterations},
            ):
                phase = r.phases[0]
                latency = phase.latency.model_copy(update={"max_ns": ns})
                phase = phase.model_copy(update={"latency": latency})
                out.append(r.model_copy(update={"phases": [phase]}))
        return out

    fs = runs([(1, 7000, 1_350_000_000), (2, 3500, 3_000_000_000)])
    local = runs([(1, 60000, 41_600_000), (2, 60000, 90_000_000)])
    out = catalog_fixtures.report(tmp_path, fs=fs, local=local)
    ov = view(out)["overview"]
    sels = ov["selections"]["agent.session:startup"]
    opens = ov["opens"]["agent.session:startup"]
    assert {
        place: (cells(sels[key]["row"], "value"), sels[key]["held"])
        for place, key in opens.items()
    } == {
        "1r·1n": ({"fs": "1.35 s", "local": "41.6 ms"}, {}),
        "2r·2n": ({"fs": "3.00 s", "local": "90.0 ms"}, {}),
    }
    assert [
        (view_of(sels[k]["row"], "fs", "local") or {})["moved"] for k in opens.values()
    ] == [
        ["iterations"],
        ["iterations"],
    ]
    # Each value of iterations keeps its own selection, of the system that ran it.
    assert cells(sels['["1r·1n",[["iterations","7000"]]]']["row"], "value") == {
        "fs": "1.35 s",
        "local": None,
    }
    assert catalog_fixtures.row_chart_gaps(out) == []


def test_a_param_that_moves_with_the_placement_holds_no_chart(
    tmp_path: Path,
) -> None:
    """The canary moves from 1 agent a rank at 1r·1n to 16 at 2r·2n.
    The chart and tiles show both placements without an agents_per_rank picker.
    The footnote names each placement's value."""
    records = [
        *catalog_fixtures.repeats(
            1, "agent.session", "startup", 1, 1, 1, params={"agents_per_rank": 1}
        ),
        *catalog_fixtures.repeats(
            1, "agent.session", "startup", 2, 2, 16, params={"agents_per_rank": 16}
        ),
    ]
    maxes = iter([1_460_000_000, 7_350_000_000])
    fs = []
    for r in records:
        phase = r.phases[0]
        latency = phase.latency.model_copy(update={"max_ns": next(maxes)})
        fs.append(
            r.model_copy(
                update={"phases": [phase.model_copy(update={"latency": latency})]}
            )
        )
    out = catalog_fixtures.report(tmp_path, fs=fs)
    got = view(out)
    tile = {
        key: (
            sel["place"],
            sel["held"],
            cells(sel["row"], "value"),
            cells(sel["row"], "agg"),
        )
        for key, sel in got["overview"]["selections"]["agent.session:startup"].items()
    }
    assert {k: (p, h, v) for k, (p, h, v, _) in tile.items()} == {
        '["1r·1n",[]]': ("1r·1n", {}, {"fs": "1.46 s"}),
        '["2r·2n",[]]': ("2r·2n", {}, {"fs": "7.35 s"}),
    }
    (part,) = [
        p for b in got["benchmarks"] if b["name"] == "agent.session" for p in b["parts"]
    ]
    assert part["footnotes"] == [
        "agents_per_rank differs by placement: 1r·1n 1, 2r·2n 16"
    ]
    lead = part["lead"]["spec"]
    assert (lead["type"], lead["x"]["kind"], lead["held"]) == ("dots", "scale", [])
    assert lead["stats"] == ["p50", "p90", "p99", "max"]
    assert [
        (p["ranks"], p["nodes"], p["median"])
        for s in lead["series"]
        if s["stat"] == "max"
        for p in s["points"]
    ] == [(1, 1, 1_460_000_000), (2, 2, 7_350_000_000)]
    assert catalog_fixtures.row_chart_gaps(out) == []
    for spec in [
        d["spec"] for d in [part["lead"], *part["support"]] if "rows" in d["spec"]
    ]:
        assert spec["held"] == []
        for place, _, _, _ in tile.values():
            here = [r for r in spec["rows"] if r["place"] == place]
            assert here and all(r["held"] == {} for r in here)


def test_a_neighbor_load_forms_no_benchmark(tmp_path: Path) -> None:
    """A metadata.create victim on rank 0 beside a data.write load on rank 1. The
    load's record holds the victim's params, so data.write gets no card and no
    scoreboard value, and metadata.create keeps its row."""
    victim = [
        make_phase([(0, 10**9, 0, 1000)], name="create", role="victim", pass_=p)
        for p in ("quiet_pre", "contended", "quiet_post")
    ]
    load = make_phase(
        [(0, 10**9, 2**24, 1)], first_rank=1, name="write-16777216", role="neighbor"
    )
    spec = NeighborSpec(ranks=1, scenario="data.write", params={"io_mode": "direct"})
    record = make_record(
        *victim, load, scenario="metadata.create", params={"files_per_rank": 1000}
    ).model_copy(update={"neighbor": spec})
    got = view(catalog_fixtures.report(tmp_path, a=[record]))
    assert [b["name"] for b in got["benchmarks"]] == ["metadata.create"]
    assert {
        place: [r["benchmark"] for r in rows if r["cells"][0]["value"]]
        for place, rows in got["overview"]["boards"].items()
    } == {"1r·1n": ["metadata.create"]}


def swept(scenario: str, phase: str, nodes: int) -> RunRecord:
    """A `scenario` node sweep of one rank on each of `nodes` nodes: one
    sub-phase per node, which no cell holds."""
    return make_record(
        *(
            make_phase(
                [(n, 10**9, 2**20, 10)], first_rank=n, name=phase, sweep_nodes=[n]
            )
            for n in range(nodes)
        ),
        scenario=scenario,
        params={"node_sweep": 1},
    )


@needs_node
def test_a_node_sweep_reads_its_reason_on_the_overview(tmp_path: Path) -> None:
    """A data.write sweep of 2 nodes and a selftest.sleep sweep of 3 give their
    placements. The Overview opens at 3r·3n with its verdict band, and the
    data.write row reads `node sweep: see the run page` at 2r·2n, whose strip
    mark is `sweep`, so no line calls data.write unrun at 3r·3n."""
    out = catalog_fixtures.report(
        tmp_path,
        a=[
            swept("data.write", "write-1048576", 2),
            swept("selftest.sleep", "sleep", 3),
        ],
    )
    ov = view(out)["overview"]
    assert (ov["default"], [p["label"] for p in ov["placements"]]) == (
        "3r·3n",
        ["2r·2n", "3r·3n"],
    )
    write = {
        place: next(r for r in rows if r["benchmark"] == "data.write")["cells"][0]
        for place, rows in ov["boards"].items()
    }
    assert {place: (c["reason"], c["strip"]) for place, c in write.items()} == {
        "2r·2n": ("node sweep: see the run page", ["sweep", "none"]),
        "3r·3n": ("no record", ["sweep", "none"]),
    }
    page = (out / "explorer" / "graphs.html").read_text()
    found = list(walk(dom(page, "", "overview")))
    band = next(n for n in found if n["attrs"].get("class") == "verdict-band")
    unrun = next(n for n in found if n["attrs"].get("class") == "note unrun")
    strips = [n["attrs"]["title"] for n in found if n["attrs"].get("class") == "strip"]
    assert text(band).startswith("first pass")
    assert "data.write" not in text(unrun)
    assert strips == ["2r·2n node sweep, 3r·3n no record"]


@needs_node
def test_a_report_without_a_placement_says_why(tmp_path: Path) -> None:
    """A failed record of a scenario this build does not register gives no
    placement, so the Overview says that no record is of a listed benchmark."""
    record = make_record(
        make_phase([(0, 10**9, 0, 10)], name="op"),
        scenario="custom.op",
        status="failed",
        error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0),
    )
    out = catalog_fixtures.report(tmp_path, a=[record])
    page = (out / "explorer" / "graphs.html").read_text()
    assert text(dom(page, "", "overview")) == (
        "No record of a benchmark listed on the left."
    )


@pytest.mark.parametrize(
    ("benchmark", "phase", "param", "values", "variant_words"),
    [
        (
            "coord.lock",
            "lock",
            "lock_kind",
            ("excl_file", "fcntl"),
            ["lock_kind fcntl"],
        ),
        (
            "checkpoint.torch_load",
            "load",
            "writer",
            ("all_ranks", "rank0"),
            ["writer rank0"],
        ),
        (
            "workflow.conda",
            "install",
            "pkgs_dir",
            ("local", "target"),
            ["pkgs_dir target"],
        ),
        (
            "selftest.sleep",
            "sleep",
            "straggler_rank",
            (1, None),
            ["straggler_rank not set"],
        ),
    ],
)
def test_landing_views_open_on_the_scenario_default(
    tmp_path: Path,
    benchmark: str,
    phase: str,
    param: str,
    values: tuple[Any, ...],
    variant_words: list[str],
) -> None:
    """Where a and b each ran two values of a param, the card of the benchmark
    opens on the scenario's default, never on the value that sorts first: fcntl
    locks, one file that rank 0 writes, the package cache on the target, and the
    control with no straggler. The scoreboard row of a ranked benchmark is that
    selection's row."""
    runs = {
        name: [
            r
            for v in values
            for r in repeats(3, benchmark, phase, 2, 2, 100 * k, params={param: v})
        ]
        for name, k in (("a", 2), ("b", 1))
    }
    ov = view(catalog_report(tmp_path, **runs))["overview"]
    key = f"{benchmark}:{phase}"
    opened = ov["selections"][key][ov["opens"][key][ov["default"]]]
    assert opened["row"]["variant_words"] == variant_words
    rows = [r for r in ov["boards"][ov["default"]] if r["benchmark"] == benchmark]
    assert all(r["card"] == key for r in rows)


def fio_job(job: str, hour: int, gib: int) -> RunRecord:
    """A fio.job record of `job` on one rank that runs section `write-throughput`,
    then `read-iops`, each one op of `gib` GiB in 1 s."""
    start = T0 + timedelta(hours=hour)
    phases = [
        make_phase(
            [(0, 10**9, gib * 2**30, 1)],
            name=name,
            started_at=start + timedelta(seconds=i),
        )
        for i, name in enumerate(("write-throughput", "read-iops"))
    ]
    r = make_record(
        *phases,
        scenario="fio.job",
        params={"job": job},
        run_id=f"fio-{hour}",
        started_at=start,
    )
    return r.model_copy(update={"workload": load_scenario("fio.job").workload})


@pytest.fixture(scope="module")
def fio_jobs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """a and b each run job files `/jobs/a.fio` and `/jobs/b.fio` 3 times, a at
    twice b's rate."""
    hours = iter(range(20_000, 21_000))
    runs = {
        name: [
            fio_job(job, next(hours), gib)
            for job in ("/jobs/a.fio", "/jobs/b.fio")
            for _ in range(3)
        ]
        for name, gib in (("a", 2), ("b", 1))
    }
    return catalog_report(tmp_path_factory.mktemp("fio"), **runs)


def test_fio_rows_follow_run_order_and_name_the_job_once(fio_jobs: Path) -> None:
    """The fio row reads the section each job runs first, `write-throughput`,
    though `read-iops` sorts first, and every row names its job file once."""
    fio = row(fio_jobs, "fio.job", "1r·1n")
    assert fio["label"] == "fio.job · write-throughput throughput ↑"
    assert [fio["variant_words"], *(v["variant_words"] for v in fio["variants"])] == [
        ["write-throughput", "job /jobs/a.fio"],
        ["write-throughput", "job /jobs/b.fio"],
        ["read-iops", "job /jobs/a.fio"],
        ["read-iops", "job /jobs/b.fio"],
    ]


@needs_node
def test_fio_row_says_how_many_rows_it_is_one_of(fio_jobs: Path) -> None:
    """The fio row's label counts the job's rows, and its chip names the job file
    it reads, not the section its label already names."""
    page = (fio_jobs / "explorer" / "graphs.html").read_text()
    (head,) = [
        n
        for n in walk(dom(page, "?pick=fio.job", "overview"))
        if n["tag"] == "th" and "fio.job" in text(n)
    ]
    spans = [
        n for n in walk(head) if n["attrs"].get("class") in ("label", "chip standin")
    ]
    assert [text(n) for n in spans] == [
        "fio.job · write-throughput throughput ↑ · 1 of 4 rows",
        "job a.fio",
    ]
    assert spans[1]["attrs"]["title"] == "the values the headline is read at"


def test_a_row_names_the_phase_its_headline_holds(tmp_path: Path) -> None:
    """swarm.checkout's headline reads its fork phase, so its row says so."""
    runs = {
        name: repeats(3, "swarm.checkout", "fork", 2, 2, 10 * k)
        for name, k in (("a", 2), ("b", 1))
    }
    out = catalog_report(tmp_path, **runs)
    assert row(out, "swarm.checkout")["label"] == "swarm.checkout · fork latency p50 ↓"


def test_a_floor_text_counts_one_op(tmp_path: Path) -> None:
    """Each swarm.checkout repeat forks once on 1 rank, in 1 s, under the 2 ops
    a p50 needs, so the 1r·1n cell reads `p50 n/a · 1 op` with its 1 s max
    beside it, never `1 ops`."""
    out = catalog_fixtures.report(
        tmp_path, a=repeats(3, "swarm.checkout", "fork", 1, 1, 1)
    )
    (cell,) = row(out, "swarm.checkout", "1r·1n")["cells"]
    assert (cell["value"], cell["floor"], cell["reason"]) == (
        None,
        True,
        "p50 n/a · 1 op · max 1.00 s",
    )


@pytest.fixture(scope="module")
def identity_reports(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return {
        kind: catalog_report(tmp_path_factory.mktemp(kind), a=identity_records(kind))
        for kind in ("mixed", "jobs", "checkout")
    }


@pytest.mark.parametrize(
    ("kind", "benchmark", "place", "expected"),
    [
        pytest.param(
            "mixed",
            "metadata.create",
            "2r·2n",
            [
                (["v4"], True, "2k", ["solid", "none", "none"], None),
                (["v5"], False, None, ["none", "solid", "solid"], "no cell at v5"),
            ],
            id="mixed-create-2r",
        ),
        pytest.param(
            "mixed",
            "metadata.create",
            "4r·4n",
            [
                (["v5"], False, "4k", ["none", "solid", "solid"], None),
                (["v4"], False, None, ["solid", "none", "none"], "no cell at v4"),
            ],
            id="mixed-create-4r",
        ),
        pytest.param(
            "mixed",
            "metadata.create",
            "8r·8n",
            [
                (["v5"], False, "8k", ["none", "solid", "solid"], None),
                (["v4"], False, None, ["solid", "none", "none"], "no cell at v4"),
            ],
            id="mixed-create-8r",
        ),
        pytest.param(
            "mixed",
            "fio.job",
            "2r·2n",
            [
                (
                    ["write-iops", "job tiny", "v8"],
                    True,
                    "2k",
                    ["solid", "solid", "none"],
                    None,
                ),
                (
                    ["write-iops", "job /jobs/x-rand-a.fio", "v9"],
                    False,
                    None,
                    ["none", "none", "solid"],
                    "no cell at job /jobs/x-rand-a.fio · v9",
                ),
                (
                    ["write-iops", "job /jobs/x-rand-b.fio", "v9"],
                    False,
                    None,
                    ["none", "none", "solid"],
                    "no cell at job /jobs/x-rand-b.fio · v9",
                ),
            ],
            id="mixed-fio-2r",
        ),
        pytest.param(
            "mixed",
            "fio.job",
            "8r·8n",
            [
                (
                    ["write-iops", "job /jobs/x-rand-a.fio", "v9"],
                    False,
                    "16k",
                    ["none", "none", "solid"],
                    None,
                ),
                (
                    ["write-iops", "job /jobs/x-rand-b.fio", "v9"],
                    False,
                    "8k",
                    ["none", "none", "solid"],
                    None,
                ),
                (
                    ["write-iops", "job tiny", "v8"],
                    False,
                    None,
                    ["solid", "solid", "none"],
                    "no cell at job tiny · v8",
                ),
            ],
            id="mixed-fio-8r",
        ),
        pytest.param(
            "jobs",
            "fio.job",
            "2r·2n",
            [
                (
                    ["write-iops", "job tiny"],
                    True,
                    "2k",
                    ["solid", "solid", "none"],
                    None,
                ),
                (
                    ["write-iops", "job /jobs/x-rand-a.fio"],
                    False,
                    None,
                    ["none", "none", "solid"],
                    "no cell at job /jobs/x-rand-a.fio",
                ),
                (
                    ["write-iops", "job /jobs/x-rand-b.fio"],
                    False,
                    None,
                    ["none", "none", "solid"],
                    "no cell at job /jobs/x-rand-b.fio",
                ),
            ],
            id="jobs-fio-2r",
        ),
        pytest.param(
            "checkout",
            "swarm.checkout",
            "1r·1n",
            [
                (["v13"], False, None, ["none", "solid"], "no cell at v13"),
                (
                    ["v12"],
                    False,
                    None,
                    ["floor", "none"],
                    "p50 n/a · 1 op · max 1.00 s",
                ),
            ],
            id="checkout-1r",
        ),
        pytest.param(
            "checkout",
            "swarm.checkout",
            "2r·2n",
            [
                (["v13"], False, "100 ms", ["none", "solid"], None),
                (["v12"], False, None, ["floor", "none"], "no cell at v12"),
            ],
            id="checkout-2r",
        ),
    ],
)
def test_scoreboard_keeps_workload_variants_apart(
    identity_reports: dict[str, Path],
    kind: str,
    benchmark: str,
    place: str,
    expected: list[tuple[list[str], bool, str | None, list[str], str | None]],
) -> None:
    """Each row's values and strip describe one version when versions differ.

    The older checkout version's floored cell never stands in, since the
    stand-in rule counts values only.
    """
    lead = row(identity_reports[kind], benchmark, place)
    assert [
        (
            variant["variant_words"],
            variant["stand_in"],
            cell["value"],
            cell["strip"],
            cell["reason"],
        )
        for variant in [lead, *lead["variants"]]
        for cell in variant["cells"]
    ] == expected


@pytest.mark.parametrize(
    ("kind", "benchmark", "expected"),
    [
        pytest.param(
            "mixed",
            "metadata.create",
            {
                "dots": {"2r·2n": ["○"], "4r·4n": ["●"], "8r·8n": ["●"]},
                "reasons": {"2r·2n": {"a": "no cell at v5"}, "4r·4n": {}, "8r·8n": {}},
            },
            id="mixed-create",
        ),
        pytest.param(
            "mixed",
            "fio.job",
            {
                "dots": {"2r·2n": ["○"], "4r·4n": ["○"], "8r·8n": ["●"]},
                "reasons": {
                    "2r·2n": {"a": "no cell at job /jobs/x-rand-a.fio · v9"},
                    "4r·4n": {"a": "no cell at job /jobs/x-rand-a.fio · v9"},
                    "8r·8n": {},
                },
            },
            id="mixed-fio",
        ),
        pytest.param(
            "jobs",
            "fio.job",
            {
                "reasons": {
                    "2r·2n": {"a": "no cell at job /jobs/x-rand-a.fio"},
                    "4r·4n": {"a": "no cell at job /jobs/x-rand-a.fio"},
                    "8r·8n": {},
                },
            },
            id="jobs-fio",
        ),
        pytest.param(
            "jobs",
            "swarm.checkout",
            {
                "reasons": {
                    "2r·2n": {"a": "no record"},
                    "4r·4n": {"a": "no record"},
                    "8r·8n": {"a": "no record"},
                },
            },
            id="jobs-absent",
        ),
        pytest.param(
            "checkout",
            "swarm.checkout",
            {
                "dots": {"1r·1n": ["○"], "2r·2n": ["●"]},
                "reasons": {"1r·1n": {"a": "no cell at v13"}, "2r·2n": {}},
            },
            id="checkout",
        ),
    ],
)
def test_rail_gives_the_reason_for_a_missing_headline_cell(
    identity_reports: dict[str, Path],
    kind: str,
    benchmark: str,
    expected: dict[str, dict[str, list[str]] | dict[str, dict[str, str]]],
) -> None:
    """The rail names the headline variant when another variant has a cell there."""
    rail = next(
        r
        for r in view(identity_reports[kind])["overview"]["rail"]
        if r["name"] == benchmark
    )
    assert {key: rail[key] for key in expected} == expected


def test_rail_reads_other_parts_for_missing_headline_reasons(tmp_path: Path) -> None:
    """A system whose only cell at a placement is of another phase and another
    variant reads the scoreboard's `no cell at` reason on the rail. A reason of
    `no record` would hide that cell.

    The 2r·2n fork has the newer version, so it is the headline variant.
    """
    out = catalog_report(
        tmp_path,
        a=[
            r.model_copy(update={"scenario_version": version})
            for ranks, placement, version in (
                (2, "same_node", 13),
                (4, "cross_node", 12),
            )
            for r in repeats(
                3,
                "swarm.checkout",
                "fork",
                ranks,
                ranks,
                10,
                params={"placement": placement},
            )
        ],
        b=[
            r.model_copy(update={"scenario_version": 13})
            for r in repeats(
                3,
                "swarm.checkout",
                "commit",
                2,
                2,
                10,
                params={"placement": "cross_node"},
            )
        ],
    )
    rail = next(
        r for r in view(out)["overview"]["rail"] if r["name"] == "swarm.checkout"
    )
    lead = row(out, "swarm.checkout", "2r·2n")
    reason = "no cell at placement same_node"
    assert (rail["reasons"]["2r·2n"], cells(lead, "reason")["b"]) == (
        {"b": reason},
        reason,
    )


def test_a_failure_of_one_version_marks_only_its_rows(tmp_path: Path) -> None:
    """A v4 failure gives its reason and failed strip mark to v4 rows alone.
    The v5 row reads "no cell at v5" where a system has v4 cells. A system
    without a cell reads the other version's word before the failure reason,
    as it does for another variant.
    """
    failed = {
        "scenario_version": 4,
        "client_idle": True,
        "status": "failed",
        "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0),
    }
    a = [
        r.model_copy(update={"scenario_version": version, "client_idle": True})
        for ranks, version in ((2, 4), (4, 5))
        for r in repeats(3, "metadata.create", "create", ranks, ranks, 1000)
    ]
    a.append(
        catalog_fixtures.rec("metadata.create", "create", 2, 2, 1000).model_copy(
            update=failed
        )
    )
    out = catalog_report(
        tmp_path,
        a=a,
        b=[
            catalog_fixtures.rec("metadata.create", "create", 4, 4, 1000).model_copy(
                update=failed
            )
        ],
    )
    found = {}
    for place in ("2r·2n", "4r·4n"):
        lead = row(out, "metadata.create", place)
        found[place] = [
            (
                v["variant_words"],
                v["stand_in"],
                {
                    c["system"]: (c["value"], c["reason"], c["strip"])
                    for c in v["cells"]
                },
            )
            for v in [lead, *lead["variants"]]
        ]
    rail = next(
        r for r in view(out)["overview"]["rail"] if r["name"] == "metadata.create"
    )
    assert (found, rail["dots"], rail["reasons"]) == (
        {
            "2r·2n": [
                (
                    ["v4"],
                    True,
                    {
                        "a": ("2k", None, ["solid", "none"]),
                        "b": (None, "no record", ["none", "failed"]),
                    },
                ),
                (
                    ["v5"],
                    False,
                    {
                        "a": (None, "no cell at v5", ["none", "solid"]),
                        "b": (None, "no record", ["none", "none"]),
                    },
                ),
            ],
            "4r·4n": [
                (
                    ["v5"],
                    False,
                    {
                        "a": ("4k", None, ["none", "solid"]),
                        "b": (None, "v4: failed: io_error", ["none", "none"]),
                    },
                ),
                (
                    ["v4"],
                    False,
                    {
                        "a": (None, "no cell at v4", ["solid", "none"]),
                        "b": (None, "failed: io_error", ["none", "failed"]),
                    },
                ),
            ],
        },
        {"2r·2n": ["○", "○"], "4r·4n": ["●", "○"]},
        {
            "2r·2n": {"a": "no cell at v5", "b": "no record"},
            "4r·4n": {"b": "v4: failed: io_error"},
        },
    )


def _agent_cost_version_rows(
    outcomes: list[tuple[Literal["failed", "skipped"], int]],
) -> tuple[int, ScoreRow, ScoreRow]:
    """Return the version and cost rows with NFS outcomes at version offsets."""
    from test_agent_cost import NFS, XFS, Runs
    from test_capacity_card import MS, level

    runs = Runs()
    version = load_scenario("agent.session").version
    found = [
        (r.model_copy(update={"scenario_version": v}), d)
        for agents, v in ((1, version), (2, version - 1))
        for r, d in (
            *level(runs, NFS, agents, [500] * 3),
            *level(runs, XFS, agents, [500] * 3, 2.0, 3.0),
        )
    ]
    for status, offset in outcomes:
        r, d = runs.steady(
            NFS,
            2,
            round(21 * MS),
            round(30 * MS),
            500 * 60,
            10**6,
            status=status,
            hosts=(0, 1),
        )
        found.append((r.model_copy(update={"scenario_version": version + offset}), d))
    s = build_summary([r for r, _ in found], raws={r.run_id: d for r, d in found})
    explored = build_explorer(s, {f"{r.run_id}.json": r for r, _ in found})
    v = graphs_page.graphs_view(explored, s, "t")
    (lead,) = [r for r in v.overview.boards["2r·2n"] if r.benchmark == "agent.session"]
    (older,) = lead.variants
    return version, lead, older


def test_a_failure_of_one_version_marks_only_its_cost_rows() -> None:
    """The row read by difference from node-local names the older version's
    failure and gives only that version the failed strip mark.
    """
    from test_agent_cost import NFS, XFS

    version, lead, older = _agent_cost_version_rows([("failed", -1)])
    current = {c.system: c for c in lead.cells}
    previous = {c.system: c for c in older.cells}
    assert (
        list(lead.variant_words),
        current[NFS].reason,
        current[NFS].strip[1],
        current[XFS].reason,
        list(older.variant_words),
        previous[NFS].reason,
        previous[NFS].strip[1],
    ) == (
        [f"v{version}"],
        f"v{version - 1}: failed: io_error",
        "none",
        "no record",
        [f"v{version - 1}"],
        "failed: io_error",
        "failed",
    )


@needs_node
@pytest.mark.parametrize(
    ("versions", "failed_b_versions", "expected_checks", "expected_lines"),
    [
        pytest.param(
            (8, 9),
            (),
            [
                (["v9"], "2 / 4k ✕", "atomic_replace: 2 of 4,000", ["v8"]),
                (["v8"], "2 / 4k ✕", "atomic_replace: 2 of 4,000", []),
            ],
            [("v8: 2 / 4k ✕", "v8:\natomic_replace: 2 of 4,000")],
            id="two_versions",
        ),
        pytest.param(
            (9,),
            (),
            [([], "2 / 1k ✕", "atomic_replace: 2 of 1,000", ["v8"])],
            [("v8: 2 / 1k ✕", "v8:\natomic_replace: 2 of 1,000")],
            id="one_version",
        ),
        pytest.param(
            (8, 9),
            (8,),
            [
                (["v9"], "2 / 4k ✕", "atomic_replace: 2 of 4,000", ["v8"]),
                (["v9"], "2 / 1k ✕", "atomic_replace: 2 of 1,000", ["v8"]),
                (["v8"], "2 / 4k ✕", "atomic_replace: 2 of 4,000", []),
                (["v8"], "2 / 1k ✕", "atomic_replace: 2 of 1,000", []),
            ],
            [
                ("v8: 2 / 4k ✕", "v8:\natomic_replace: 2 of 4,000"),
                ("v8: 2 / 1k ✕", "v8:\natomic_replace: 2 of 1,000"),
            ],
            id="no_cell",
        ),
    ],
)
def test_a_check_line_names_the_version_that_broke_it(
    tmp_path: Path,
    versions: tuple[int, ...],
    failed_b_versions: tuple[int, ...],
    expected_checks: list[tuple[list[str], str, str, list[str]]],
    expected_lines: list[tuple[str, str]],
) -> None:
    """A promise broken by v8 marks the v9 row with v8 in place of
    "promise broken", and the line counts only v8 records. The same holds when
    every headline cell holds v9 and for a system with no cell in the row.
    """
    params = {"check": "size", "publish": "replace", "quiet_ms": 0}
    a = [
        r.model_copy(update={"scenario_version": version, "client_idle": True})
        for version in versions
        for r in repeats(
            3,
            "swarm.board",
            "visibility",
            2,
            2,
            100,
            params=params,
            semantics=(check("atomic_replace", True, 1000, 0),),
        )
    ]

    def failed(version: int) -> RunRecord:
        return catalog_fixtures.rec(
            "swarm.board",
            "visibility",
            2,
            2,
            100,
            params=params,
            semantics=(check("atomic_replace", True, 1000, 2),),
        ).model_copy(
            update={
                "scenario_version": version,
                "client_idle": True,
                "status": "failed",
                "error": ErrorInfo(
                    kind=ErrorKind.VERIFY_MISMATCH, message="torn", rank=0
                ),
            }
        )

    a.append(failed(8))
    b = [failed(v) for v in failed_b_versions]
    out = catalog_report(tmp_path, a=a, b=b) if b else catalog_report(tmp_path, a=a)
    lead = row(out, "swarm.board", "2r·2n")
    page = (out / "explorer" / "graphs.html").read_text()
    lines = [
        (text(n), n["attrs"]["title"])
        for n in walk(dom(page, "", "overview"))
        if n["attrs"].get("class") == "l2 crit"
    ]
    assert (
        [
            (v["variant_words"], c["text"], c["detail"], c["where"])
            for v in [lead, *lead["variants"]]
            for c in cells(v, "check").values()
        ],
        lines,
    ) == (expected_checks, expected_lines)


@pytest.mark.parametrize(
    ("benchmark", "phase", "place", "setups", "expected_words", "expected_reasons"),
    [
        pytest.param(
            "fio.job",
            "write-iops",
            "8r·8n",
            [
                (2, 8, 2000, {"job": "/jobs/a.fio"}),
                (8, 9, 8000, {"job": "/jobs/z.fio"}),
            ],
            [
                ["write-iops", "job /jobs/z.fio", "v9"],
                ["write-iops", "job /jobs/a.fio", "v8"],
            ],
            {"2r·2n": {"a": "no cell at job /jobs/z.fio · v9"}, "8r·8n": {}},
            id="fio",
        ),
        pytest.param(
            "metadata.create",
            "create",
            "2r·2n",
            [
                (2, version, 1000, {"layout": layout, "fsync_dir": False})
                for layout in ("shared", "private")
                for version in (4, 5)
            ],
            [
                ["layout shared", "v5"],
                ["layout shared", "v4"],
                ["layout private", "v5"],
                ["layout private", "v4"],
            ],
            {"2r·2n": {}},
            id="layouts",
        ),
    ],
)
def test_variant_rows_order_held_values_run_order_then_newest_version(
    tmp_path: Path,
    benchmark: str,
    phase: str,
    place: str,
    setups: list[tuple[int, int, int, dict[str, Any]]],
    expected_words: list[list[str]],
    expected_reasons: dict[str, dict[str, str]],
) -> None:
    """Held values lead, then run order, then newest version, then summary
    order. The newest version leads even across parts with the same run order.
    """
    out = catalog_report(
        tmp_path,
        a=[
            r.model_copy(update={"scenario_version": version, "client_idle": True})
            for ranks, version, ops, params in setups
            for r in repeats(
                3,
                benchmark,
                phase,
                ranks,
                ranks,
                ops,
                nbytes=ops * 4096 if benchmark == "fio.job" else 0,
                params=params,
            )
        ],
    )
    lead = row(out, benchmark, place)
    rail = next(r for r in view(out)["overview"]["rail"] if r["name"] == benchmark)
    assert (
        [v["variant_words"] for v in [lead, *lead["variants"]]],
        rail["reasons"],
    ) == (expected_words, expected_reasons)


AGENT_SESSION_VERSION = load_scenario("agent.session").version


@needs_node
@pytest.mark.parametrize(
    ("arms", "expected_lines"),
    [
        pytest.param(
            [("a", 0, (), 3), ("a", -1, (), 1), ("a", -1, BAD, 3)],
            [
                (
                    f"v{AGENT_SESSION_VERSION - 1}: 6 / 3k ✕",
                    f"v{AGENT_SESSION_VERSION - 1}:\natomic_replace: 6 of 3,000",
                ),
            ],
            id="two_versions",
        ),
        pytest.param(
            [("a", 0, (), 3), ("a", -1, BAD, 3)],
            [
                (
                    f"v{AGENT_SESSION_VERSION - 1}: 6 / 3k ✕",
                    f"v{AGENT_SESSION_VERSION - 1}:\natomic_replace: 6 of 3,000",
                ),
            ],
            id="one_version",
        ),
        pytest.param(
            [("a", 0, (), 3), ("a", -1, (), 1), ("a", -1, BAD, 3), ("b", -1, BAD, 3)],
            [
                (
                    f"v{AGENT_SESSION_VERSION - 1}: 6 / 3k ✕",
                    f"v{AGENT_SESSION_VERSION - 1}:\natomic_replace: 6 of 3,000",
                ),
                (
                    f"v{AGENT_SESSION_VERSION - 1}: 6 / 3k ✕",
                    f"v{AGENT_SESSION_VERSION - 1}:\natomic_replace: 6 of 3,000",
                ),
            ],
            id="no_cell",
        ),
    ],
)
def test_a_cost_row_check_line_names_the_version_that_broke_it(
    arms: list[tuple[str, int, tuple[SemanticsCheck, ...], int]],
    expected_lines: list[tuple[str, str]],
) -> None:
    """The lead row read by difference from node-local names and counts the older
    version's violations. The same holds when every headline cell holds the current
    version and for a system with no cell in the row.
    """
    error = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message="torn", rank=0)
    records = [
        make_record(
            *(make_phase([(0, 10**9, 0, 100)], name=p) for p in ("startup", "steady")),
            scenario="agent.session",
            params={"agents_per_rank": 1, "share": "private"},
            run_id=f"{system}-{arm}-{i}",
            status="failed" if sem else "ok",
            error=error if sem else None,
            semantics=sem,
        ).model_copy(update={"scenario_version": AGENT_SESSION_VERSION + offset})
        for arm, (system, offset, sem, count) in enumerate(arms)
        for i in range(count)
    ]
    _, page = in_memory(records)
    lines = [
        (text(n), n["attrs"]["title"])
        for n in walk(dom(page, "", "overview"))
        if n["attrs"].get("class") == "l2 crit"
    ]
    assert lines == expected_lines


def test_a_missing_plan_job_reads_on_every_version_row(tmp_path: Path) -> None:
    """A missing plan job supplies the reason at every version of its rank count."""
    plan_doc = {
        "schema": "prism.plan/v1",
        "name": "m",
        "intent": "create on a",
        "targets": {"a": "/mnt/a"},
        "jobs": [
            {"name": "c", "scenario": "metadata.create", "target": "a", "ranks": 4}
        ],
    }
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan_doc))
    (job,) = expand(QualificationPlan.model_validate(plan_doc))
    target = job.spec.target
    assert isinstance(target, str)
    recs = tmp_path / "records"
    recs.mkdir()
    for ranks, version in ((2, 4), (4, 5)):
        phase = make_phase([(i, 10**9, 0, 1000) for i in range(ranks)], name="create")
        for i in range(3):
            r = make_record(
                phase,
                scenario="metadata.create",
                params=job.spec.params,
                run_id=f"a-{ranks}-{i}",
                path=target,
            ).model_copy(update={"scenario_version": version, "client_idle": True})
            (recs / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    assert (
        main(
            [
                "report",
                "--plan",
                str(plan_path),
                str(recs),
                "--label",
                "ext4:/mnt/a=a",
                "--out",
                str(out),
            ]
        )
        == 5
    )
    found = {}
    for place in ("4r·4n", "2r·2n"):
        lead = row(out, "metadata.create", place)
        found[place] = [
            (v["variant_words"], cells(v, "reason")["a"])
            for v in [lead, *lead["variants"]]
        ]
    assert found == {
        "4r·4n": [(["v5"], None), (["v4"], "missing record")],
        "2r·2n": [(["v4"], None), (["v5"], "no cell at v5")],
    }


def test_each_version_row_reads_only_its_own_failure_or_skip(tmp_path: Path) -> None:
    """Rows show their version's outcome, and the rail shows the lead's."""
    a = [
        r.model_copy(update={"scenario_version": version, "client_idle": True})
        for ranks, version in ((4, 4), (8, 5))
        for r in repeats(3, "metadata.create", "create", ranks, ranks, 1000)
    ]
    a += [
        catalog_fixtures.rec("metadata.create", "create", 2, 2, 1000).model_copy(
            update={
                "scenario_version": 4,
                "client_idle": True,
                "status": "failed",
                "error": ErrorInfo(
                    kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                ),
            }
        ),
        catalog_fixtures.rec(
            "metadata.create", "create", 2, 2, 1000, skipped=True
        ).model_copy(update={"scenario_version": 5, "client_idle": True}),
    ]
    out = catalog_report(tmp_path, a=a)
    lead = row(out, "metadata.create", "2r·2n")
    rail = next(
        r for r in view(out)["overview"]["rail"] if r["name"] == "metadata.create"
    )
    assert (
        [
            (v["variant_words"], cells(v, "reason")["a"], cells(v, "strip")["a"][0])
            for v in [lead, *lead["variants"]]
        ],
        rail["dots"]["2r·2n"],
        rail["reasons"]["2r·2n"],
    ) == (
        [(["v5"], "skipped: no", "skipped"), (["v4"], "failed: io_error", "failed")],
        ["⊘"],
        {"a": "skipped: no"},
    )


def test_each_version_cost_row_reads_only_its_own_failure_or_skip() -> None:
    """Rows read by difference from node-local show the outcome of their own version."""
    from test_agent_cost import NFS

    version, lead, older = _agent_cost_version_rows([("failed", -1), ("skipped", 0)])
    current = {c.system: c for c in lead.cells}
    previous = {c.system: c for c in older.cells}
    assert (
        list(lead.variant_words),
        current[NFS].reason,
        current[NFS].strip[1],
        list(older.variant_words),
        previous[NFS].reason,
        previous[NFS].strip[1],
    ) == (
        [f"v{version}"],
        "skipped: git",
        "skipped",
        [f"v{version - 1}"],
        "failed: io_error",
        "failed",
    )


@pytest.mark.parametrize(
    ("commit_version", "expected"),
    [
        pytest.param(
            12,
            [(["v13"], "failed: io_error"), (["v12"], "no fork phase")],
            id="other_version",
        ),
        pytest.param(
            13,
            [(["v13"], "failed: io_error, no fork phase"), (["v12"], "no cell at v12")],
            id="same_version",
        ),
    ],
)
def test_a_row_reads_no_phase_only_from_its_own_version(
    tmp_path: Path, commit_version: int, expected: list[tuple[list[str], str]]
) -> None:
    """A fork row reads `no fork phase` only from ok records of its own scenario
    version at the placement.
    """
    a = [
        r.model_copy(update={"scenario_version": version, "client_idle": True})
        for phase, ranks, version in (
            ("fork", 4, 13),
            ("fork", 8, 12),
            ("commit", 2, commit_version),
        )
        for r in repeats(3, "swarm.checkout", phase, ranks, ranks, 10)
    ]
    a.append(
        catalog_fixtures.rec("swarm.checkout", "fork", 2, 2, 10).model_copy(
            update={
                "scenario_version": 13,
                "client_idle": True,
                "status": "failed",
                "error": ErrorInfo(
                    kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                ),
            }
        )
    )
    out = catalog_report(tmp_path, a=a)
    lead = row(out, "swarm.checkout", "2r·2n")
    assert [
        (v["variant_words"], cells(v, "reason")["a"]) for v in [lead, *lead["variants"]]
    ] == expected
