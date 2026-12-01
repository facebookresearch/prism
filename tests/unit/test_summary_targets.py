# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Target identities in the summary: each record's targets stay one entry per
target until the report prints their label, so a target path or a plan target
name that holds a comma keeps its identity, and `--label` names it whole."""

import csv
import json
import re
from datetime import timedelta
from pathlib import Path

import jsonschema  # type: ignore[import-untyped]  # ships no type stubs
import pytest
from support.explorer_runs import built_runs
from support.records import T0, make_phase, make_record, ran_job
from test_stated_contracts import missing_claims

from prism_bench.cli import main
from prism_bench.dashboard.explorer import ExplorerRun
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.plan.expand import expand
from prism_bench.plan.model import QualificationPlan
from prism_bench.record import RunRecord
from prism_bench.summary import Summary, build_summary
from prism_bench.survivorship import survivorship

SECOND = 10**9
PHASE = "write-1073741824"
SCHEMAS = Path(__file__).resolve().parents[2] / "schemas"


def single(path: str, minute: int = 0) -> RunRecord:
    """A 1-rank ext4 `data.write` record on the one target `path`, started
    `minute` minutes after T0."""
    return make_record(
        make_phase([(0, SECOND, SECOND, 1000)], name=PHASE),
        path=path,
        started_at=T0 + timedelta(minutes=minute),
    )


def listed(targets: list[tuple[str, str]], minute: int = 0) -> RunRecord:
    """A 2-rank `data.write` record on the target list of `(fs_type, path)`
    pairs, rank i on node i writing to target i."""
    phase = make_phase(
        [(0, SECOND, SECOND, 1000), (1, SECOND, SECOND, 1000)], name=PHASE
    )
    shares = [r.model_copy(update={"target": i}) for i, r in enumerate(phase.per_rank)]
    record = make_record(
        phase.model_copy(update={"per_rank": shares}),
        started_at=T0 + timedelta(minutes=minute),
    )
    infos = [
        record.target.model_copy(
            update={"path_template": path, "path": path, "fs_type": fs_type}
        )
        for fs_type, path in targets
    ]
    return record.model_copy(
        update={
            "target": infos[0],
            "targets": infos,
            "target_list": [path for _, path in targets],
        }
    )


def test_label_renames_a_target_whose_path_holds_a_comma() -> None:
    """`ext4:/mnt/a,b` is the name of one target, so `--label` names it whole."""
    summary = build_summary([single("/mnt/a,b")], labels={"ext4:/mnt/a,b": "SSD"})
    assert [(r.target_label, r.target_names) for r in summary.runs] == [
        ("SSD", ["SSD"])
    ]
    assert [(c.target_label, c.cell_label) for c in summary.cells] == [
        ("SSD", "data.write ranks=1 SSD")
    ]


def test_label_names_no_part_of_a_target() -> None:
    """`ext4:/mnt/a` is only part of the name of the target at `/mnt/a,b`."""
    with pytest.raises(UsageError) as info:
        build_summary([single("/mnt/a,b")], labels={"ext4:/mnt/a": "X"})
    assert (info.value.kind, info.value.message) == (
        ErrorKind.VALIDATION,
        "--label names no target of the records: ext4:/mnt/a",
    )


def test_target_list_keeps_a_comma_path_as_one_entry() -> None:
    """The label joins the two targets' names as before, `target_names` keeps
    them apart, and `--label` renames the first whole."""
    record = listed([("ext4", "/mnt/a,b"), ("xfs", "/mnt/c")])
    plain = build_summary([record])
    assert [(r.target_label, r.target_names) for r in plain.runs] == [
        ("ext4:/mnt/a,b,xfs:/mnt/c", ["ext4:/mnt/a,b", "xfs:/mnt/c"])
    ]
    named = build_summary([record], labels={"ext4:/mnt/a,b": "SSD"})
    assert [(r.target_label, r.target_names) for r in named.runs] == [
        ("SSD,xfs:/mnt/c", ["SSD", "xfs:/mnt/c"])
    ]
    assert [c.target_label for c in named.cells] == ["SSD,xfs:/mnt/c"]


def test_two_targets_that_print_one_label_exit_2() -> None:
    """The one path `/mnt/a,ext4:/mnt/b` and the list of `/mnt/a` and `/mnt/b`
    both print `ext4:/mnt/a,ext4:/mnt/b`, so the summary refuses them rather than
    pool them under one label, until `--label` names one of them."""
    records = [
        single("/mnt/a,ext4:/mnt/b", 0),
        listed([("ext4", "/mnt/a"), ("ext4", "/mnt/b")], 1),
    ]
    with pytest.raises(UsageError) as info:
        build_summary(records)
    assert (info.value.kind, info.value.message) == (
        ErrorKind.VALIDATION,
        (
            "target list ['ext4:/mnt/a', 'ext4:/mnt/b'] and target "
            "'ext4:/mnt/a,ext4:/mnt/b' share the target label 'ext4:/mnt/a,ext4:/mnt/b'"
        ),
    )
    summary = build_summary(records, labels={"ext4:/mnt/a,ext4:/mnt/b": "ONE"})
    assert sorted(r.target_label for r in summary.runs) == [
        "ONE",
        "ext4:/mnt/a,ext4:/mnt/b",
    ]


def test_runs_pair_only_the_same_target() -> None:
    """Run B's `/mnt/a ` is another path than run A's `/mnt/a`, so only the two
    runs' `/mnt/b` pair."""
    records = [
        single("/mnt/a", 0),
        single("/mnt/b", 1),
        single("/mnt/a ", 2),
        single("/mnt/b", 3),
    ]
    runs = {r.run_id: "A" if i < 2 else "B" for i, r in enumerate(records)}
    summary = build_summary(records, runs=runs)
    assert {(c.baseline, c.target) for c in summary.comparisons} == {
        ("A ext4:/mnt/b", "B ext4:/mnt/b")
    }


PLAN = {
    "schema": "prism.plan/v1",
    "name": "comma-target",
    "intent": "Compare the slow target with the target named fast,cheap.",
    "targets": {"fast,cheap": "/mnt/f", "slow": "/mnt/s"},
    "jobs": [
        {
            "name": "w",
            "scenario": "data.write",
            "target": "slow",
            "ranks": 1,
            "params": {"file_size": [1073741824]},
        }
    ],
    "criteria": [
        {
            "job": "w",
            "phase": PHASE,
            "metric": "throughput_bps",
            "op": ">=",
            "value": 0.5,
            "unit": "ratio",
            "aggregate": "median",
            "baseline_target": "fast,cheap",
        }
    ],
}


def test_label_renames_a_plan_target_whose_name_holds_a_comma() -> None:
    """`fast,cheap` is one plan target, so `--label` renames it whole, in the
    cells, in the baseline of the criterion's comparison, and in survivorship."""
    plan = QualificationPlan.model_validate(PLAN)
    planned = expand(plan)
    records = [
        ran_job(single(p.spec.target, i), p.spec)
        for i, p in enumerate(planned)
        if isinstance(p.spec.target, str)
    ]
    summary = build_summary(records, plan, labels={"fast,cheap": "F"})
    assert sorted(c.target_label for c in summary.cells) == ["F", "slow"]
    assert {(c.baseline, c.target) for c in summary.comparisons} == {("F", "slow")}
    rows = survivorship("c", plan, planned, [], {"fast,cheap": "F"})
    assert sorted(r.target_label for r in rows) == ["F", "slow"]


LONG = [("ext4", "/srv/pool,one/data/a"), ("xfs", "/srv/pool/three/data/c")]


def systems(out: Path) -> list[tuple[str, str]]:
    """The name and short name of each system of the graphs page of the report
    in `out`."""
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page, re.DOTALL)
    assert found
    return [(s["name"], s["short"]) for s in json.loads(found.group(1))["systems"]]


def test_report_out_keeps_each_target_of_a_list_whole(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Through `prism report --out`, summary.json and runs.csv hold the list's two
    target names, the graphs page shortens each name on its own, and `--label`
    renames the comma path whole."""
    records = tmp_path / "records"
    records.mkdir()
    (records / "r.json").write_text(listed(LONG).model_dump_json())
    out = tmp_path / "out"
    assert main(["report", str(records), "--out", str(out), "--json"]) == 0
    capsys.readouterr()
    label = "ext4:/srv/pool,one/data/a,xfs:/srv/pool/three/data/c"
    names = ["ext4:/srv/pool,one/data/a", "xfs:/srv/pool/three/data/c"]
    doc = json.loads((out / "summary.json").read_text())
    assert [(r["target_label"], r["target_names"]) for r in doc["runs"]] == [
        (label, names)
    ]
    with (out / "csv" / "runs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["target_label"], r["target_names"]) for r in rows] == [
        (label, ";".join(names))
    ]
    assert systems(out) == [(label, "ext4:…/a,xfs:…/c")]

    renamed = tmp_path / "renamed"
    argv = ["--label", "ext4:/srv/pool,one/data/a=SSD", "--out", str(renamed)]
    assert main(["report", str(records), *argv, "--json"]) == 0
    capsys.readouterr()
    doc = json.loads((renamed / "summary.json").read_text())
    assert [(r["target_label"], r["target_names"]) for r in doc["runs"]] == [
        ("SSD,xfs:/srv/pool/three/data/c", ["SSD", "xfs:/srv/pool/three/data/c"])
    ]


def test_report_out_shortens_each_target_of_a_run_on_its_own(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run A has two targets, so each label starts with its run name, and the
    graphs page shortens the names of a label one by one, the first after the
    run name."""
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "list.json").write_text(listed(LONG, 0).model_dump_json())
    (a / "one.json").write_text(single("/srv/pool/four/data/d", 1).model_dump_json())
    (b / "list.json").write_text(listed(LONG, 2).model_dump_json())
    out = tmp_path / "out"
    argv = ["--run", f"A={a}", "--run", f"B={b}", "--out", str(out), "--json"]
    assert main(["report", *argv]) == 0
    capsys.readouterr()
    assert systems(out) == [
        (
            "A ext4:/srv/pool,one/data/a,xfs:/srv/pool/three/data/c",
            "A ext4:…/a,xfs:…/c",
        ),
        ("A ext4:/srv/pool/four/data/d", "A ext4:…/d"),
        (
            "B ext4:/srv/pool,one/data/a,xfs:/srv/pool/three/data/c",
            "B ext4:…/a,xfs:…/c",
        ),
    ]


def test_documents_written_before_target_names_still_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A `prism.summary/v5` summary and a `prism.explorer/v2` document written
    before the runs carried `target_names` load in the models, which read the field
    as empty, and the summary validates against the schema file of its id."""
    records = tmp_path / "records"
    records.mkdir()
    (records / "r.json").write_text(single("/mnt/a").model_dump_json())
    out = tmp_path / "out"
    with built_runs() as runs:
        assert main(["report", str(records), "--out", str(out), "--json"]) == 0
    capsys.readouterr()
    summary = json.loads((out / "summary.json").read_text())
    (run,) = runs
    explorer = run.model_dump(mode="json", by_alias=True)
    rows = [*summary["runs"], *(e["summary"] for e in explorer["records"])]
    names = [row.pop("target_names") for row in rows]
    assert names == [["ext4:/mnt/a"], ["ext4:/mnt/a"]]
    validator = jsonschema.Draft202012Validator(
        json.loads((SCHEMAS / "summary.v5.json").read_text())
    )
    validator.validate(summary)
    assert [r.target_names for r in Summary.model_validate(summary).runs] == [[]]
    read = ExplorerRun.model_validate(explorer)
    assert [e.summary.target_names for e in read.records] == [[]]


def test_target_names_and_label_rules_are_documented() -> None:
    missing = missing_claims(
        (
            "docs/summary.md",
            (
                "- `target_names`, text list. The name of each of the record's "
                "targets, in `targets` order, the entries that `target_label` joins "
                "with commas, after `--label` and without the `--run` name, so a name "
                "that holds a comma stays one entry."
            ),
        ),
        (
            "docs/summary.md",
            (
                "Each entry is one target's own name, even when it holds a comma, so "
                "`--label 'ext4:/mnt/a,b=SSD'` names the target at `/mnt/a,b` and "
                "`--label ext4:/mnt/a=SSD` names no target of it."
            ),
        ),
        (
            "docs/summary.md",
            (
                "Two targets whose labels print the same text, as the target at "
                "`/mnt/a,ext4:/mnt/b` and the target list of `/mnt/a` and `/mnt/b` on "
                "ext4 do, exit 2 with kind `validation`, naming both, so give one of "
                "them another name with `--label` or `--run`."
            ),
        ),
    )
    assert missing == []
