# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What one op is, as the pages of `prism report --out` say it, comes from the
records' `workload`, never from this build's scenario: a record's own op survives
the report, a record without one stays unknown, and records that name different
ops, or of which only some name one, get no one op. The same holds for the
population a latency axis names, the asked sleep of a control, and the timeout a
visibility row names. Every record here is synthetic."""

import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support import fake_dom
from support.catalog_fixtures import report
from support.node import needs_node
from support.records import T0, make_phase, make_record

from prism_bench.record import RunRecord, SemanticsCheck, WorkloadInfo

SECOND = 10**9
LEGACY = WorkloadInfo(
    op_unit="one recorded legacy chunk", synchronized=False, param_scale={}
)
WHOLE = WorkloadInfo(op_unit="one whole-file write", synchronized=False, param_scale={})


def write(minute: int, workload: WorkloadInfo | None, version: int | None) -> RunRecord:
    """A 1-rank data.write record of 100 writes of 4 KiB in 1 s, started `minute`
    minutes after T0, with `workload` and `scenario_version` `version`."""
    start = T0 + timedelta(minutes=minute)
    r = make_record(
        make_phase([(0, SECOND, 100 * 4096, 100)], name="write-4096", started_at=start),
        scenario="data.write",
        params={"file_size": 4096},
        started_at=start,
    )
    return r.model_copy(update={"workload": workload, "scenario_version": version})


def view(out: Path) -> dict[str, Any]:
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert found is not None
    data: dict[str, Any] = json.loads(found.group(1))
    return data


def card(out: Path, benchmark: str) -> dict[str, Any]:
    (b,) = [b for b in view(out)["benchmarks"] if b["name"] == benchmark]
    (part,) = b["parts"]
    found: dict[str, Any] = part
    return found


def walk(node: Any) -> Any:
    if isinstance(node, dict) and "tag" in node:
        yield node
        for kid in node["children"]:
            yield from walk(kid)


def text(node: Any) -> str:
    if "tag" not in node:
        return str(node["text"])
    return str(node["text"]) + "".join(text(k) for k in node["children"])


def eyebrow(out: Path, benchmark: str) -> tuple[str, str]:
    """The eyebrow of `benchmark`'s Dossier as the page draws it, and its
    tooltip, which holds the op meaning whole where the eyebrow cuts it."""
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = walk(fake_dom.dom(page, "families", f"?view=bench&b={benchmark}"))
    (head,) = [
        (text(n), str(n["attrs"].get("title")))
        for n in nodes
        if "eyebrow" in n["attrs"].get("class", "").split() and n["tag"] == "span"
    ]
    return head


def run_note(out: Path, benchmark: str) -> str:
    page = (out / "explorer" / "run.html").read_text()
    node = fake_dom.dom(page, "meaning", f"?run=a&b={benchmark}")
    return text(node)


CASES = {
    "recorded": (
        [write(0, LEGACY, 1)],
        "One op is one recorded legacy chunk.",
    ),
    "missing": (
        [write(0, None, None)],
        "Op meaning not recorded: the records come from an older PRISM.",
    ),
    "mixed": (
        [write(0, LEGACY, 1), write(5, WHOLE, 9)],
        "Op meaning differs between the records.",
    ),
    "some": (
        [write(0, None, None), write(5, WHOLE, 9)],
        "Op meaning not recorded in every record: some come from an older PRISM.",
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_card_says_the_op_its_records_agree_on(tmp_path: Path, case: str) -> None:
    """A data.write card's op is the one its records name. This build's
    `one whole-file write` never replaces a recorded legacy op, fills in for a
    record without one, or stands for records that differ or that only partly
    name one, and the run page's note says the same."""
    records, meaning = CASES[case]
    out = report(tmp_path, a=records)
    assert card(out, "data.write")["meaning"] == meaning


@needs_node
@pytest.mark.parametrize("case", list(CASES))
def test_dossier_and_run_page_draw_the_recorded_op(tmp_path: Path, case: str) -> None:
    records, meaning = CASES[case]
    out = report(tmp_path, a=records)
    assert eyebrow(out, "data.write") == (f"Data loading / {meaning}", meaning)
    latency = (
        ""
        if meaning.startswith("One op")
        else " so the page cannot tell whether op latency is a per-rank completion time."
    )
    expected = meaning if not latency else f"{meaning[:-1]},{latency}"
    assert run_note(out, "data.write") == expected


def lock(minute: int, workload: WorkloadInfo | None) -> RunRecord:
    """A coord.lock record at 2 ranks on 2 nodes, 500 locked increments a rank."""
    start = T0 + timedelta(minutes=minute)
    r = make_record(
        make_phase(
            [(0, SECOND, 0, 500), (1, SECOND, 0, 500)], name="lock", started_at=start
        ),
        scenario="coord.lock",
        params={"lock_kind": "fcntl"},
        started_at=start,
        semantics=[SemanticsCheck.model_validate(_HELD)],
    )
    return r.model_copy(update={"workload": workload, "scenario_version": 3})


_HELD = {
    "property": "fcntl_exclusion",
    "promised": True,
    "checked": 1000,
    "violations": 0,
    "example": None,
}


def ladder(out: Path, benchmark: str) -> dict[str, Any]:
    part = card(out, benchmark)
    (spec,) = [
        d["spec"]
        for d in (part["lead"], *part["support"])
        if d["spec"]["type"] == "ladder"
    ]
    found: dict[str, Any] = spec
    return found


def test_ladder_names_the_recorded_op_and_population(tmp_path: Path) -> None:
    """Records whose op is a synchronized legacy lock cycle get it in the ladder
    title and a per-rank completion time as the population, though this build's
    coord.lock op is unsynchronized."""
    old = WorkloadInfo(
        op_unit="one recorded legacy lock cycle", synchronized=True, param_scale={}
    )
    out = report(tmp_path, a=[lock(m, old) for m in range(3)])
    spec = ladder(out, "coord.lock")
    assert spec["title"] == (
        "Lock latency · one recorded legacy lock cycle · median of repeat p50, "
        "p90, p99, max · per-rank completion time · log"
    )
    assert spec["x"]["population"] == "per-rank completion time"


def test_ladder_without_a_recorded_op_claims_no_population(tmp_path: Path) -> None:
    out = report(tmp_path, a=[lock(m, None) for m in range(3)])
    spec = ladder(out, "coord.lock")
    assert spec["title"] == (
        "Lock latency · op meaning not recorded · median of repeat p50, p90, p99, "
        "max · per op or per-rank completion time · log"
    )


def test_drawer_population_follows_the_records(tmp_path: Path) -> None:
    """The compare drawer groups a pin by what one latency sample is: a record
    without `workload` names neither a per-op nor a completion-time sample."""
    (tmp_path / "known").mkdir()
    (tmp_path / "unknown").mkdir()
    known = view(report(tmp_path / "known", a=[write(m, WHOLE, 9) for m in range(3)]))
    unknown = view(
        report(tmp_path / "unknown", a=[write(m, None, None) for m in range(3)])
    )
    assert [d["population"] for d in known["series_data"].values()] == [
        "data.write write-4096 · per op"
    ]
    assert [d["population"] for d in unknown["series_data"].values()] == [
        "data.write write-4096 · per op or per-rank completion time"
    ]


@needs_node
def test_control_without_an_asked_sleep_reads_not_recorded(tmp_path: Path) -> None:
    """A selftest.sleep record without `sleep_ns` never reads this build's
    default sleep as the one it asked for."""
    records = []
    for m, params in enumerate(({"sleep_ns": 2_000_000}, {})):
        start = T0 + timedelta(minutes=m)
        r = make_record(
            make_phase([(0, SECOND, 0, 100)], name="sleep", started_at=start),
            scenario="selftest.sleep",
            params=params,
            started_at=start,
        )
        records.append(r)
    out = report(tmp_path, a=records[:1], b=records[1:])
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = list(walk(fake_dom.dom(page, "families", "?view=bench&b=selftest.sleep")))
    (table,) = [n for n in nodes if "controls" in n["attrs"].get("class", "").split()]
    rows = [[text(td).strip() for td in tr["children"]][:3] for tr in table["children"]]
    assert rows[0] == ["system", "placement", "asked sleep"]
    assert sorted(rows[1:]) == [["a", "1r·1n", "2 ms"], ["b", "1r·1n", "not recorded"]]


def test_visibility_row_without_a_recorded_timeout_names_no_number(
    tmp_path: Path,
) -> None:
    """A coord.visibility record without `timeout_s` whose 2 of 2 checks were
    late: the row counts the late polls against `the timeout` and names no
    timeout of this build, nor which repeats ran past it."""
    r = make_record(
        make_phase([(0, 8 * SECOND, 0, 0), (1, 8 * SECOND, 0, 2)], name="visibility"),
        scenario="coord.visibility",
        run_id="t0",
        params={},
        semantics=[
            SemanticsCheck(
                property="visible_within_timeout",
                promised=False,
                checked=2,
                violations=2,
                example="rank 1 saw nothing new (synthetic)",
            )
        ],
    )
    spec = ladder(report(tmp_path, a=[r]), "coord.visibility")
    assert [row["note"] for row in spec["rows"]] == [
        (
            "p90, p99 n/a · 2 ops · 2 of 2 polls did not see the new state within "
            "the timeout"
        )
    ]


def answers(out: Path, benchmark: str) -> list[str]:
    page = (out / "explorer" / "run.html").read_text()
    nodes = walk(fake_dom.dom(page, "answer-list", f"?run=a&b={benchmark}"))
    return [text(n) for n in nodes if n["tag"] == "li"]


def rate_title(out: Path) -> str:
    part = card(out, "coord.lock")
    (title,) = [
        d["spec"]["title"]
        for d in (part["lead"], *part["support"])
        if d["spec"]["title"].startswith("Lock op rate")
    ]
    return str(title)


LEGACY_LOCK = WorkloadInfo(
    op_unit="one recorded legacy lock cycle", synchronized=False, param_scale={}
)


@needs_node
@pytest.mark.parametrize(
    ("workload", "unit"),
    [
        (None, "ops/s"),
        (LEGACY_LOCK, "ops/s"),
        (
            WorkloadInfo(
                op_unit="one locked increment that met no storage error",
                synchronized=False,
                param_scale={},
            ),
            "updates/s",
        ),
    ],
    ids=["missing", "legacy", "this-build"],
)
def test_op_rate_unit_names_the_op_only_for_this_builds_op(
    tmp_path: Path, workload: WorkloadInfo | None, unit: str
) -> None:
    """coord.lock's `updates/s` describes this build's op, one locked increment.
    Records of a legacy op, or of none, read the generic `ops/s` in the op rate
    chart and the run page's answer, so no unit contradicts the recorded op."""
    out = report(tmp_path, a=[lock(m, workload) for m in range(3)])
    assert rate_title(out) == f"Lock op rate · {unit} · linear from 0"
    assert answers(out, "coord.lock")[0] == (
        f"coord.lock: 1,000 {unit} at 2 ranks on 2 nodes, 3 repeats, op latency p99 "
        "2.00 ms against p50 2.00 ms (1.00x)"
    )


def creates(minute: int, workload: WorkloadInfo | None) -> RunRecord:
    """A metadata.create record at 2 ranks on 1 node, 100 creates a rank."""
    start = T0 + timedelta(minutes=minute)
    r = make_record(
        make_phase(
            [(0, SECOND, 0, 100), (0, SECOND, 0, 100)], name="create", started_at=start
        ),
        scenario="metadata.create",
        started_at=start,
    )
    return r.model_copy(update={"workload": workload})


THIS_CREATE = WorkloadInfo(
    op_unit="one file create", synchronized=False, param_scale={}
)
LEGACY_CREATE = WorkloadInfo(
    op_unit="one recorded legacy create batch", synchronized=False, param_scale={}
)


@needs_node
@pytest.mark.parametrize("legacy_first", [False, True], ids=["ab", "ba"])
def test_rows_and_tiles_of_two_systems_use_every_systems_op(
    tmp_path: Path, legacy_first: bool
) -> None:
    """System a's metadata.create records name this build's op and system b's a
    legacy one. The scoreboard row label, the card's unit, and each system's
    answer tile read the generic `MD ops/s` in either run order, never the
    `creates/s` of a's records alone."""
    a = [creates(m, THIS_CREATE) for m in range(3)]
    b = [creates(m + 10, LEGACY_CREATE) for m in range(3)]
    runs = {"b": b, "a": a} if legacy_first else {"a": a, "b": b}
    out = report(tmp_path, **runs)
    labels = {
        r["label"]
        for rows in view(out)["overview"]["boards"].values()
        for r in rows
        if r["benchmark"] == "metadata.create"
    }
    assert labels == {"metadata.create · MD ops/s ↑"}
    assert card(out, "metadata.create")["unit"] == "MD ops/s"
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = walk(fake_dom.dom(page, "families", "?view=bench&b=metadata.create"))
    tiles = [text(n) for n in nodes if n["tag"] == "b" and "MD ops/s" in text(n)]
    assert tiles == ["200 MD ops/s", "200 MD ops/s"]
