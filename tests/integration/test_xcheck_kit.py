# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/xcheck/kit.py run` drives the real `prism run` through 12 rounds: it sets
the case's params, reads each record rank 0 prints, and names the build and
scenario version that ran. The prism side's statistic is the phase's op count, which
the case's params set, against the tool's 1,000,000, so the ratio and the verdict
follow from the records and not from how long a sleep took on the host."""

import sys
from pathlib import Path

import pytest
from xcheck import cases, kit
from xcheck.cases import Ctx, PrismRun, RatioCase

from prism_bench.crosscheck import RatioResult, XcheckDocument
from prism_bench.scenarios import load_scenario
from prism_bench.source import source_digest

pytestmark = pytest.mark.integration


def ops_in_ms(run: PrismRun) -> float:
    """The phase's op count at 50,000 per op: 1,000,000 for the case's 20 ops."""
    return float(run.record.phases[0].ops * 50_000)


def one_ms(ctx: Ctx, control: bool) -> float:
    [out] = ctx.run([ctx.tool, "-c", "echo 1000000"])
    return float(out)


def test_kit_runs_prism(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case = RatioCase(
        id="selftest.sleep/one-ms",
        scenario="selftest.sleep",
        row="sleep",
        statistic="op count at 50,000 per op",
        params={"ops": 20, "sleep_ns": 1000000},
        reference="sh",
        nodes=1,
        control_beds=(),
        prepare=lambda ctx: None,
        floor_ns=None,
        prism_stat=ops_in_ms,
        tool_stat=one_ms,
    )
    monkeypatch.setitem(cases.CASES, case.id, case)
    out = tmp_path / "out"
    argv = ["run", case.id, "--target", str(tmp_path), "--out", str(out)]
    code = kit.main([*argv, "--prism", f"{sys.executable} -m prism_bench", "--json"])
    [path] = out.glob("*.json")
    doc = XcheckDocument.model_validate_json(path.read_text())
    assert (code, doc.verdict) == (0, "pass")
    assert isinstance(doc.result, RatioResult)
    assert doc.result.median_ratio == 1.0
    assert (doc.source_digest, doc.scenario_version) == (
        source_digest(),
        load_scenario("selftest.sleep").version,
    )
    assert len(doc.run_ids) == len(set(doc.run_ids)) == 12
    assert [s.value for s in doc.samples if s.side == "prism"] == [1e6] * 12
    records = sorted((out / "prism").glob("selftest.sleep-*.json"))
    assert [r.stem for r in records] == sorted(doc.run_ids)
