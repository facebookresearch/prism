# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The per-rank side file a run writes beside its record: its known answer from a
4-rank run, which pools and sums to the record's phase, the record's list of side
files with their digests, old records without one, and a duplicate raw path that
writes nothing."""

import errno
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
from support.fakes import as_is
from support.ranks import run_thread_ranks
from support.records import make_phase, make_record

import prism_bench.runner
from prism_bench.clock import FakeClock
from prism_bench.errors import PrismError
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import RanksFile, RanksPhaseRecord, RunRecord, WorkloadInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import ParamsBase, PhaseSpec, Requirement, RunContext
from prism_bench.storage.cache import CachePolicy

TESTS = Path(__file__).resolve().parents[1]
MS = 10**6


class RanksScenario:
    """One measured phase. Rank 0 reads 1,000 bytes in 50 ms. Rank 1 reads 500
    bytes twice, 100 ms each. Rank 2 raises EIO after 10 ms, then reads 2,000 bytes
    in 150 ms. Rank 3 reads 100 bytes three times, 40 ms each. Rank 1 keeps a raw
    output."""

    name: ClassVar[str] = "test.ranks"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one sleep", synchronized=False, param_scale={}
    )
    Params = ParamsBase
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("ops", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        r = ctx.rank.rank
        if r == 2:
            with pytest.raises(OSError), rec.op(0):
                ctx.sleep(10 * MS)
                raise OSError(errno.EIO, "planted")
        ops = {0: [(50, 1000)], 1: [(100, 500)] * 2, 2: [(150, 2000)]}
        for op_ms, nbytes in ops.get(r, [(40, 100)] * 3):
            with rec.op(nbytes):
                ctx.sleep(op_ms * MS)
        if r == 1:
            ctx.keep_raw(phase.name, {"rank": 1})

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        pass


def run_four_ranks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[RunRecord]]:
    """Run `RanksScenario` on four thread ranks with their own fake clocks, and
    return the out dir and each record `_save` wrote, the one before teardown
    first."""
    monkeypatch.setitem(REGISTRY, RanksScenario.name, f"{__name__}:RanksScenario")
    out = tmp_path / "out"
    save = prism_bench.runner._save
    saved: list[RunRecord] = []

    def kept(*args: Any) -> tuple[RunRecord, Path]:
        record, path = save(*args)
        saved.append(record)
        return record, path

    monkeypatch.setattr(prism_bench.runner, "_save", kept)

    def rank_main(rank: int, rdzv: str) -> int:
        clock = FakeClock()
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": "4",
            "PRISM_LOCAL_RANK": str(rank),
            "PRISM_LOCAL_WORLD_SIZE": "4",
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            RanksScenario.name,
            str(tmp_path),
            {},
            out,
            environ=environ,
            clock=clock,
            sleep=clock.advance,
            prepare_cache=as_is,
        )

    assert run_thread_ranks(4, rank_main) == {0: 0, 1: 0, 2: 0, 3: 0}
    return out, saved


def test_run_writes_ranks_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rank 1's 200 ms set the wall, so 2 intervals of 100 ms. Under
    `log2-linear-32`, 40 ms falls in bucket 678, 50 ms in 687, 100 ms in 719, and
    150 ms in 739. Rank 2's read puts 90/150 of its bytes in interval 0, and rank
    3's last read half of its. Each rank's histogram and series sum to the
    record's, and both records name the same side files by their sha256."""
    out, saved = run_four_ranks(tmp_path, monkeypatch)
    [path] = out.glob("*.json")
    record = RunRecord.model_validate_json(path.read_text())
    name = f"{record.run_id}.ranks.json.gz"
    raw = f"{record.run_id}-test/r1-ops.json"
    data = (out / name).read_bytes()
    assert (out / raw).read_bytes() == b'{"rank": 1}'
    assert [f.model_dump() for f in record.side_files or []] == [
        {"path": name, "kind": "ranks", "sha256": hashlib.sha256(data).hexdigest()},
        {
            "path": raw,
            "kind": "raw",
            "sha256": hashlib.sha256(b'{"rank": 1}').hexdigest(),
        },
    ]
    assert [r.teardown for r in saved] == ["pending", "done"]
    assert saved[0].side_files == saved[1].side_files == record.side_files

    assert data[4:8] == bytes(4), "a gzip MTIME of 0 (RFC 1952) keeps the digest"
    doc = json.loads(gzip.decompress(data))
    assert (doc["schema_version"], doc["run_id"]) == ("prism.ranks/v1", record.run_id)
    [phase] = doc["phases"]
    assert phase["name"] == "ops"

    def interval(
        ops: list[int], nbytes: list[int], p50: list[int | None], **errors: list[int]
    ) -> dict[str, Any]:
        return {
            "width_ns": 100 * MS,
            "ops": ops,
            "bytes": nbytes,
            "errors": errors,
            "latency_p50_ns": p50,
            "latency_p99_ns": [None, None],
        }

    def rank(r: int, counts: dict[str, int], series: dict[str, Any]) -> Any:
        histogram = {"scheme": "log2-linear-32", "counts": counts}
        return {"rank": r, "histogram": histogram, "intervals": series}

    assert phase["ranks"] == [
        rank(0, {"687": 1}, interval([1, 0], [1000, 0], [None, None])),
        rank(1, {"719": 2}, interval([1, 1], [500, 500], [None, None])),
        rank(2, {"739": 1}, interval([0, 1], [1200, 800], [None, None], EIO=[1, 0])),
        rank(3, {"678": 3}, interval([2, 1], [250, 50], [40 * MS, None])),
    ]
    [pooled] = json.loads(path.read_text())["phases"]
    assert pooled["latency"]["histogram"]["counts"] == {
        "678": 3,
        "687": 1,
        "719": 2,
        "739": 1,
    }
    assert pooled["intervals"] == interval(
        [4, 3], [2950, 1350], [40 * MS, 100 * MS], EIO=[1, 0]
    )
    RanksFile.model_validate(doc)


def test_duplicate_raw_path_leaves_no_files(tmp_path: Path) -> None:
    phase = make_phase(
        [(0, 1000, 0, 1)], name="sleep", pass_="contended", role="victim"
    )
    record = make_record(phase, scenario="selftest.sleep", run_id="sleep-run")
    ranks = RanksFile(
        schema_version="prism.ranks/v1",
        run_id=record.run_id,
        phases=[RanksPhaseRecord(name="sleep", ranks=[])],
    )
    first = prism_bench.runner._Gathered(
        spec=PhaseSpec("sleep", SpanKind.MEASURED, CachePolicy.AS_IS, 1),
        pass_="quiet_pre",
        nodes=None,
        ranks=[],
        raws=[{"call": 1}],
        scans=[],
        revisits=[],
        children=[],
        counters=[],
        node_counters=[],
        mount_state=[],
        prepared=[],
    )
    second = first._replace(pass_="contended", raws=[{"call": 2}])
    with pytest.raises(PrismError) as raised:
        prism_bench.runner._save(record, ranks, [first, second], tmp_path)
    assert (raised.value.kind.value, raised.value.kind.exit_code) == ("internal", 70)
    assert raised.value.message == (
        "duplicate side file sleep-run-selftest/r0-sleep.json: "
        "rank 0 phase 'sleep' pass 'quiet_pre' and rank 0 phase 'sleep' pass 'contended'"
    )
    assert list(tmp_path.iterdir()) == []


class FailedSetup(RanksScenario):
    """Setup raises, so the run measures no phase."""

    name: ClassVar[str] = "test.failed_setup"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        raise OSError(errno.EIO, "planted")


def test_run_without_phases_lists_no_side_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that measured no phase writes only its record, whose `side_files` is
    empty rather than null."""
    monkeypatch.setitem(REGISTRY, FailedSetup.name, f"{__name__}:FailedSetup")
    out = tmp_path / "out"
    assert run_job(FailedSetup.name, str(tmp_path), {}, out, environ={}) == 4
    [path] = out.iterdir()
    record = json.loads(path.read_text())
    assert (record["status"], record["phases"], record["side_files"]) == (
        "failed",
        [],
        [],
    )


def test_old_records_have_no_side_files() -> None:
    """Records written before PRISM listed side files load with `side_files`
    null."""
    paths = sorted((TESTS / "fixtures" / "gate-records").glob("*/*.json"))
    records = [RunRecord.model_validate_json(p.read_text()) for p in paths]
    assert (len(records), {r.side_files is None for r in records}) == (11, {True})
