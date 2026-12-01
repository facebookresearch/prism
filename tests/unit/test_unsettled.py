# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A record whose findings did not all reach rank 0 says so in
`findings_complete`, and its plan cell stays `inconclusive` with an `unsettled`
`verify` result beside a healthy retry, whatever the error's kind and words: an
EIO whose words a later loss changed, a forked worker that died, also behind
three other failures, and a rank whose doc of the end of the run came too late.
A known defect still fails its cell, and a skip or a usage error keeps its own
outcome only when every rank's findings came. Each run is a toy scenario on
three thread ranks, or process ranks when they fork workers, judged in every
claim of `prism report --plan` that depends on whether its cell is settled, or
`Probe` of `tests/support/custody.py` with a rank lost at each of its hub
collectives, judged with `plan.evaluate`."""

import errno
import json
import os
import re
import signal
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, NamedTuple

import pytest
from support.custody import Collectives, Plant, Probe, Stage, run_probe
from support.fakes import as_is
from support.ranks import HANG_S, drop_rank, run_process_ranks, run_thread_ranks
from support.verdicts import judge_attempts

from prism_bench import runner
from prism_bench.cli import main
from prism_bench.dist import comm as comm_module
from prism_bench.dist.comm import RankLost
from prism_bench.dist.context import ContextConflict
from prism_bench.errors import IoError, RequirementMissing
from prism_bench.measure import Recorder, SpanKind
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import RunRecord, WorkloadInfo
from prism_bench.runner import run_job
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import ParamsBase, PhaseSpec, RunContext
from prism_bench.scenarios.workers import Workers
from prism_bench.storage.cache import CachePolicy

WORLD = 3
"""The ranks of every run."""

EIO = "[Errno 5] planted: 'x'"
"""The words of a planted EIO."""


class Toy:
    """One measured phase `read` of one empty op on every rank, and a setup, a
    verify, and a teardown that do nothing. Each subclass plants its failures,
    and `healthy` turns them off for the retry."""

    name: ClassVar[str] = "test.unsettled_toy"
    version: ClassVar[int] = 1
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one read", synchronized=False, param_scale={}
    )
    Params: ClassVar[type[ParamsBase]] = ParamsBase
    requires: ClassVar[frozenset[Any]] = frozenset()
    healthy: ClassVar[bool] = False

    def phases(self, params: ParamsBase) -> list[PhaseSpec]:
        return [PhaseSpec("read", SpanKind.MEASURED, CachePolicy.AS_IS, 1)]

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        pass

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2 and self.lost and not self.healthy:
            drop_rank(ctx.comm)

    lost: ClassVar[bool] = True
    """Whether rank 2 leaves the run in its teardown, as a killed process does."""


class EioThenLost(Toy):
    """Rank 1 meets an `io_error` in phase `read`, and rank 2 is lost in its
    teardown, after the ranks agreed on the `io_error`."""

    name: ClassVar[str] = "test.eio_then_lost"

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == 1 and not self.healthy:
            raise IoError("planted EIO")


class MismatchThenLost(Toy):
    """Rank 1 judges a read wrong in verify, and rank 2 is lost in its teardown."""

    name: ClassVar[str] = "test.mismatch_then_lost"

    def verify(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1 and not self.healthy:
            ctx.check("verify").read(b"x", lambda got: "rank 1 read bad bytes")


class RefusedThenLost(Toy):
    """Rank 0 refuses the job in setup with a usage error, and rank 2 is lost in
    its teardown."""

    name: ClassVar[str] = "test.refused_then_lost"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 0 and not self.healthy:
            raise ContextConflict("planted conflict")


class SkippedThenLost(Toy):
    """The job requires fio, which `requirement_met` says rank 1 lacks before
    setup, and rank 2 is lost in its teardown."""

    name: ClassVar[str] = "test.skipped_then_lost"
    requires: ClassVar[frozenset[Any]] = frozenset({"fio"})


class SkipInSetupThenLost(Toy):
    """Rank 1 lacks reflink in its setup, and rank 2 is lost in its teardown."""

    name: ClassVar[str] = "test.skip_in_setup_then_lost"

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 1 and not self.healthy:
            raise RequirementMissing("reflink not supported", capability="reflink")


class Refused(RefusedThenLost):
    """Rank 0 refuses the job in setup with a usage error, and no rank is lost."""

    name: ClassVar[str] = "test.refused"
    lost: ClassVar[bool] = False


class Skipped(SkippedThenLost):
    """The job requires fio, which `requirement_met` says rank 1 lacks before
    setup, and no rank is lost."""

    name: ClassVar[str] = "test.skipped"
    lost: ClassVar[bool] = False


class RefusedBesideLost(RefusedThenLost):
    """Rank 0 refuses the job in setup with a usage error, and rank 2 leaves the
    run in its own setup, before the ranks agree on the refusal."""

    name: ClassVar[str] = "test.refused_beside_lost"
    lost: ClassVar[bool] = False

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2 and not self.healthy:
            drop_rank(ctx.comm)
        super().setup(ctx, params)


class SkipBesideLost(SkipInSetupThenLost):
    """Rank 1 lacks reflink in its setup, and rank 2 leaves the run in its own
    setup, before the ranks agree on the skip."""

    name: ClassVar[str] = "test.skip_beside_lost"
    lost: ClassVar[bool] = False

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        if ctx.rank.rank == 2 and not self.healthy:
            drop_rank(ctx.comm)
        super().setup(ctx, params)


class BugBesideEio(Toy):
    """In phase `read`, rank 0 meets EIO and rank 1 opens an op inside an open op,
    a bug in the scenario, and no rank is lost."""

    name: ClassVar[str] = "test.bug_beside_eio"
    lost: ClassVar[bool] = False

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            if ctx.rank.rank == 1 and not self.healthy:
                with rec.op(0):
                    pass
        if ctx.rank.rank == 0 and not self.healthy:
            raise OSError(errno.EIO, "planted", "x")


class JudgedLost(Toy):
    """Rank 0 judges rank 2 lost in phase `read`, on its side alone, as the hub
    does when rank 2 stops reading its frames, while rank 2 runs on. No rank
    leaves the run."""

    name: ClassVar[str] = "test.judged_lost"
    lost: ClassVar[bool] = False

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        with rec.op(0):
            pass
        if ctx.rank.rank == 0 and not self.healthy:
            raise RankLost(2)


class DeadWorker(Toy):
    """Two forked workers per rank time one empty op each in phase `read`. On rank
    1, worker 1 dies, or with `hidden` five workers run, workers 0 to 3 raise
    `IoError`, and worker 4 dies, so its death follows three other failures.
    No rank is lost."""

    name: ClassVar[str] = "test.dead_worker"
    lost: ClassVar[bool] = False
    hidden: ClassVar[bool] = False

    def setup(self, ctx: RunContext, params: ParamsBase) -> None:
        rank = ctx.rank.rank
        self._workers = Workers(5 if self.hidden else 2, lambda k: f"worker {k}")
        self._workers.start(
            ctx, self.phases(params), self._init, partial(self._body, rank), dict
        )

    def _init(self, k: int) -> None:
        self._k = k

    def _body(self, rank: int, phase: PhaseSpec, rec: Recorder) -> None:
        with rec.op(0):
            pass
        if rank != 1 or self.healthy:
            return
        if self._k == (4 if self.hidden else 1):
            os.kill(os.getpid(), signal.SIGKILL)
        if self.hidden:
            raise IoError(f"planted in worker {self._k}")

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: ParamsBase, rec: Recorder
    ) -> None:
        self._workers.run_phase(ctx, phase, rec)

    def teardown(self, ctx: RunContext, params: ParamsBase) -> None:
        self._workers.stop(ctx)


def run(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    cls: type[Toy],
    healthy: bool,
    out_name: str = "out",
    ranks: Callable[
        [int, Callable[[int, str], int]], dict[int, int]
    ] = run_thread_ranks,
) -> tuple[Path, dict[int, int], dict[str, Any]]:
    """Run `cls` on `WORLD` thread ranks against `root`, or on process ranks with
    `ranks` `run_process_ranks`, writing the record under `root / out_name`, with
    its plants off when `healthy`, and return the record's path, each rank's exit
    code that it returned, and the record. `requirement_met` says that every rank
    has every requirement, whatever this host has, except that rank 1 lacks fio
    while the plants are on."""

    def met(name: str, target: str | None) -> bool | None:
        return healthy or name != "fio" or threading.current_thread().name != "rank1"

    monkeypatch.setitem(REGISTRY, cls.name, f"{__name__}:{cls.__name__}")
    monkeypatch.setattr(cls, "healthy", healthy)
    monkeypatch.setattr(runner, "requirement_met", met)
    monkeypatch.setenv("PRISM_RDZV_TIMEOUT_S", "5")
    root.mkdir(exist_ok=True)
    out = root / out_name

    def rank_main(rank: int, rdzv: str) -> int:
        environ = {
            "PRISM_RANK": str(rank),
            "PRISM_WORLD_SIZE": str(WORLD),
            "PRISM_RDZV": rdzv,
        }
        return run_job(
            cls.name, str(root), {}, out, environ=environ, prepare_cache=as_is
        )

    codes = ranks(WORLD, rank_main)
    [path] = out.glob("*.json")
    return path, codes, json.loads(path.read_text())


def judged(
    root: Path, scenario: str, records: list[dict[str, Any]]
) -> list[tuple[str, str, str | None]]:
    """Return each result of a plan of one job of `scenario` on `WORLD` ranks, with
    no criteria, on `records`, the records of its attempts, as `plan.evaluate`
    gives them, each `(metric, verdict, reason)` with the job id as `{job}`."""
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "attempts",
            "intent": "judge every attempt of one job",
            "targets": {"target": str(root)},
            "jobs": [
                {
                    "name": "job",
                    "scenario": scenario,
                    "target": "target",
                    "ranks": WORLD,
                    "params": {},
                }
            ],
        }
    )
    [planned] = expand(plan)
    job_id = planned.spec.job_id
    runs = [RunRecord.model_validate({**r, "job_id": job_id}) for r in records]
    return [
        (
            r.metric,
            r.verdict,
            None if r.reason is None else r.reason.replace(job_id, "{job}"),
        )
        for r in evaluate(plan, runs).results
    ]


class Claims(NamedTuple):
    """What `prism report --plan --out` says of the attempts of one job in each
    claim that depends on whether their cell is settled: its exit code, its
    verdict, the last line of its text report, each criterion as `(metric,
    verdict, reason)`, the three record gates as `(gate, state, passed, total,
    detail)`, each run as `(status, selected, unsettled)` in order, the
    `unsettled` reason of each `all` cell, the detail of each `unsettled
    record` finding, whether the benchmark's answer line names `unsettled
    record` among its hollow reasons, and each answer line that names the
    cell, all with the job id as `{job}` and the first attempt's run id as
    `{run}`. A run of one toy job on one target reaches no capacity peak, cost
    row, or comparison, which `test_summary_scaling`, `test_agent_cost`, and
    `test_kept_defects` pin."""

    code: int
    verdict: str
    text_verdict: str
    criteria: list[tuple[str, str, str | None]]
    gates: list[tuple[str, str, int, int, str]]
    runs: list[tuple[str, bool, bool]]
    cells: list[str | None]
    findings: list[str]
    hollow: bool
    answers: list[str]


def claims(
    root: Path,
    scenario: str,
    paths: list[Path],
    capsys: pytest.CaptureFixture[str],
) -> Claims:
    """Return the `Claims` of `prism report --plan --out` over `paths`, the record
    of each attempt of one job of `scenario` on `WORLD` ranks under `root`, as
    `judge_attempts` writes them, and of its text report."""
    found = judge_attempts(root, scenario, WORLD, {}, paths, capsys)
    attempts = [root / f"attempt-{i}.json" for i in range(len(paths))]
    job = json.loads(attempts[0].read_text())["job_id"]
    run_id = json.loads(paths[0].read_text())["run_id"]
    main(["report", *map(str, attempts), "--plan", str(root / "plan.json")])
    lines = capsys.readouterr().out.splitlines()
    summary = json.loads((root / "report" / "summary.json").read_text())

    def named(words: str) -> str:
        return words.replace(run_id, "{run}").replace(job, "{job}")

    gates = [
        (g["gate"], g["state"], g["passed"], g["total"], g["detail"])
        for g in summary["gates"][:3]
    ]
    head = next(line for line in lines if line.startswith(f"  {scenario}: "))
    return Claims(
        code=found.code,
        verdict=found.verdict,
        text_verdict=named(found.text_verdict),
        criteria=[
            (metric, verdict, None if why is None else named(why))
            for metric, verdict, why in found.criteria
        ],
        gates=gates,
        runs=sorted(
            (r["status"], r["selected"], r["unsettled"]) for r in summary["runs"]
        ),
        cells=[
            None if c["unsettled"] is None else named(c["unsettled"])
            for c in summary["cells"]
            if c["direction"] == "all"
        ],
        findings=[
            named(f["detail"])
            for f in summary["findings"]
            if f["kind"] == "unsettled record"
        ],
        hollow="unsettled record" in head.partition("hollow: ")[2].split(", "),
        answers=[
            named(line.strip())
            for line in lines
            if line.startswith(f"  {scenario} ranks={WORLD} on ")
        ],
    )


def ended(record: dict[str, Any]) -> tuple[str, str, str, bool]:
    """Return the status, error kind and words, and `findings_complete` of
    `record`."""
    error = record["error"]
    return (
        record["status"],
        "" if error is None else error["kind"],
        "" if error is None else error["message"],
        record["findings_complete"],
    )


LOST_2 = "rank 2 also failed, rank_lost: lost rank 2"
"""The note of a loss of rank 2 after the failure that leads the record."""

NO_FIO = (
    "requirement fio is not met on rank 1: install fio and put it on PATH on every node"
)
"""The words of the skip of a job that requires fio, which rank 1 lacks."""


def expect(scenario: str, record: dict[str, Any], verdict: str) -> Claims:
    """Return the `Claims` of a report over `record`, the record of an earlier
    attempt of one job of `scenario`, and a passing retry on the same target,
    when the plan's verdict is `verdict`: `inconclusive` when the record leaves
    the cell unsettled, in the record's error kind and words, or its status and
    teardown without an error, `fail` when it read back wrong data, and `pass`
    when the retry settles the cell."""
    unsettled = verdict == "inconclusive"
    runs = sorted([(record["status"], False, unsettled), ("ok", True, False)])
    if verdict == "pass":
        built_in = "built-in checks passed"
        return Claims(
            0,
            "pass",
            f"verdict: pass, no criteria of its own, {built_in}",
            [],
            [
                ("records finished ok", "ok", 1, 1, ""),
                ("records in cells with final findings", "ok", 1, 1, ""),
                ("records hold no kept defect", "ok", 1, 1, ""),
            ],
            runs,
            [None],
            [],
            False,
            [],
        )
    cell = f"{scenario} ranks={WORLD} on target"
    if verdict == "fail":
        built_in = "built-in checks failed in 1 cell"
        kept = "kept verify mismatch, which no later attempt that passes undoes"
        return Claims(
            5,
            "fail",
            f"verdict: fail, no criteria of its own, {built_in}; first: {scenario} "
            "verify: verify mismatch",
            [("verify", "fail", "verify mismatch")],
            [
                ("records finished ok", "ok", 1, 1, ""),
                ("records in cells with final findings", "ok", 1, 1, ""),
                ("records hold no kept defect", "fail", 0, 1, "1 with a kept defect"),
            ],
            runs,
            [None],
            [],
            False,
            [f"{cell}: {kept}"],
        )
    error = record["error"]
    if error is None:
        ended = f"{record['status']}, teardown {record['teardown']}"
        why = f"unsettled: job {{job}}: {ended}"
    else:
        ended = f"{error['kind']} on rank {error['rank']}, {error['message']}"
        why = f"unsettled: job {{job}}: {error['kind']}: {error['message']}"
    built_in = "built-in checks were inconclusive in 1 cell"
    return Claims(
        5,
        "inconclusive",
        f"verdict: inconclusive, no criteria of its own, {built_in}; first: "
        f"{scenario} verify: {why}",
        [("verify", "inconclusive", why)],
        [
            ("records finished ok", "ok", 1, 1, ""),
            (
                "records in cells with final findings",
                "fail",
                0,
                1,
                "1 in cells left without final findings",
            ),
            ("records hold no kept defect", "ok", 1, 1, ""),
        ],
        runs,
        [why],
        [
            f"{scenario} ranks={WORLD} {{run}}: {ended}; job {{job}} counts a later record"
        ],
        True,
        [f"{cell}: {why}"],
    )


@pytest.mark.parametrize(
    ("cls", "end", "verdict"),
    [
        pytest.param(
            EioThenLost,
            ("failed", "io_error", f"planted EIO; {LOST_2}", False),
            "inconclusive",
            id="eio-then-a-loss",
        ),
        pytest.param(
            MismatchThenLost,
            ("failed", "verify_mismatch", f"rank 1 read bad bytes; {LOST_2}", False),
            "fail",
            id="mismatch-then-a-loss",
        ),
        pytest.param(
            Refused,
            ("failed", "context_conflict", "planted conflict", True),
            "pass",
            id="refused",
        ),
        pytest.param(
            Skipped,
            ("skipped", "missing_dependency", NO_FIO, True),
            "pass",
            id="skip-before-setup",
        ),
        pytest.param(
            RefusedThenLost,
            ("failed", "context_conflict", f"planted conflict; {LOST_2}", False),
            "inconclusive",
            id="refused-then-a-loss",
        ),
        pytest.param(
            SkippedThenLost,
            ("skipped", "missing_dependency", f"{NO_FIO}; {LOST_2}", False),
            "inconclusive",
            id="skip-before-setup-then-a-loss",
        ),
        pytest.param(
            SkipInSetupThenLost,
            (
                "skipped",
                "missing_dependency",
                f"reflink not supported; {LOST_2}",
                False,
            ),
            "inconclusive",
            id="skip-in-setup-then-a-loss",
        ),
        pytest.param(
            RefusedBesideLost,
            ("failed", "context_conflict", f"planted conflict; {LOST_2}", False),
            "inconclusive",
            id="refused-beside-a-loss-in-setup",
        ),
        pytest.param(
            SkipBesideLost,
            (
                "skipped",
                "missing_dependency",
                f"reflink not supported; {LOST_2}",
                False,
            ),
            "inconclusive",
            id="skip-beside-a-loss-in-setup",
        ),
        pytest.param(
            BugBesideEio,
            (
                "failed",
                "scenario_error",
                (
                    f"{EIO}; rank 1 also failed, internal: NestedSpanError: op of phase "
                    "read opened inside an open op of phase read"
                ),
                True,
            ),
            "pass",
            id="bug-beside-eio",
        ),
    ],
)
def test_a_record_settles_only_with_every_finding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cls: type[Toy],
    end: tuple[str, str, str, bool],
    verdict: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The record says whether every rank's findings reached rank 0, and beside a
    healthy retry on the same target `prism report --plan` gives `verdict` in
    every claim that depends on it (`expect`): an EIO whose words a loss changed
    leaves the cell unsettled, a known mismatch beside a loss still fails it, a
    usage error and a skip before setup whose findings all came keep their own
    outcome, which the retry settles, and so does a bug beside an EIO whose
    findings all came. A usage error or a skip, before setup or in it, beside a
    loss in teardown or in setup, leaves the cell unsettled, since rank 2's
    findings never came."""
    path, _, record = run(tmp_path / "t", monkeypatch, cls, False, "faulted")
    healthy, _, retry = run(tmp_path / "t", monkeypatch, cls, True, "healthy")
    assert (ended(record), ended(retry)) == (end, ("ok", "", "", True))
    found = claims(tmp_path, cls.name, [path, healthy], capsys)
    assert found == expect(cls.name, record, verdict)


def test_a_loss_that_rank_0_judged_alone_leaves_the_cell_unsettled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every rank's doc of the end of the run reaches rank 0, but rank 0 met a
    lost rank on its own side, so the record does not say that every finding
    reached it, and beside a healthy retry every claim of `prism report --plan`
    leaves the cell unsettled (`expect`)."""
    seen: list[tuple[list[int], set[int]]] = []
    collected = runner._collected

    def spy(
        layout: Any, run: Any, docs: dict[int, Any], gone: set[int], late: Any
    ) -> Any:
        seen.append((sorted(docs), set(gone)))
        return collected(layout, run, docs, gone, late)

    with monkeypatch.context() as patched:
        patched.setattr(runner, "_collected", spy)
        path, _, record = run(tmp_path / "t", monkeypatch, JudgedLost, False, "faulted")
    healthy, _, retry = run(tmp_path / "t", monkeypatch, JudgedLost, True, "healthy")
    assert seen == [([0, 1, 2], set())]
    assert (ended(record), ended(retry)) == (
        ("failed", "rank_lost", "lost rank 2", False),
        ("ok", "", "", True),
    )
    found = claims(tmp_path, JudgedLost.name, [path, healthy], capsys)
    assert found == expect(JudgedLost.name, record, "inconclusive")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("hidden", "end"),
    [
        pytest.param(
            False,
            (
                "failed",
                "rank_lost",
                r"worker 1 \(pid \d+\) died with signal 9 in phase read",
            ),
            id="alone",
        ),
        pytest.param(
            True,
            (
                "failed",
                "io_error",
                (
                    r"worker 0: planted in worker 0; also failed, io_error: worker 1: "
                    r"planted in worker 1; also failed, io_error: worker 2: planted in "
                    r"worker 2; also failed, io_error: worker 3: planted in worker 3; 1 "
                    r"more failed otherwise"
                ),
            ),
            id="behind-three-failures",
        ),
    ],
)
def test_a_dead_worker_leaves_the_cell_unsettled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    hidden: bool,
    end: tuple[str, str, str],
) -> None:
    """A forked worker of rank 1 dies in phase `read`, alone or after three other
    workers' failures, which leave its death unnamed in the record's words. The
    record says that not every finding reached rank 0, and beside a healthy
    retry every claim of `prism report --plan` leaves the cell unsettled in the
    record's words (`expect`).
    It runs rank processes, so it is an integration test."""
    monkeypatch.setattr(DeadWorker, "hidden", hidden)
    runs = partial(
        run, tmp_path / "t", monkeypatch, DeadWorker, ranks=run_process_ranks
    )
    path, _, record = runs(False, "faulted")
    healthy, _, retry = runs(True, "healthy")
    status, kind, words, complete = ended(record)
    assert ((status, kind), complete, ended(retry)) == (
        end[:2],
        False,
        ("ok", "", "", True),
    )
    assert re.fullmatch(end[2], words), words
    found = claims(tmp_path, DeadWorker.name, [path, healthy], capsys)
    assert found == expect(DeadWorker.name, record, "inconclusive")


def test_a_doc_that_came_too_late_leaves_the_cell_unsettled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rank 1 hands rank 0 its doc of the end of the run only after rank 0 wrote
    the record, since rank 0's wait for it ends at once on a clock that jumps past
    it: the passing record says that not every finding reached rank 0, and beside
    a healthy retry every claim of `prism report --plan` leaves the cell
    unsettled in the record's status and teardown (`expect`)."""
    written = threading.Event()
    real_save, real_doc = runner._save, runner._end_doc
    first: set[str] = set()

    def save(record: RunRecord, *args: Any) -> Any:
        saved = real_save(record, *args)
        if record.teardown != "pending":
            written.set()
        return saved

    def end_doc(run: Any) -> Any:
        if threading.current_thread().name == "rank1":
            assert written.wait(HANG_S), "rank 0 never wrote the record"
        return real_doc(run)

    def now() -> float:
        me = threading.current_thread().name
        if me != "rank0":
            return time.monotonic()
        if me in first:
            return 21.0
        first.add(me)
        return 0.0

    with monkeypatch.context() as patched:
        patched.setattr(runner, "_save", save)
        patched.setattr(runner, "_end_doc", end_doc)
        patched.setattr(comm_module, "_now", now)
        path, codes, record = run(tmp_path / "t", monkeypatch, Toy, True, "late")
    # One target for both, so the two ok records are no split target.
    healthy, _, retry = run(tmp_path / "t", monkeypatch, Toy, True, "healthy")
    assert (codes[0], record["teardown"], ended(record), ended(retry)) == (
        0,
        "done",
        ("ok", "", "", False),
        ("ok", "", "", True),
    )
    found = claims(tmp_path, Toy.name, [path, healthy], capsys)
    assert found == expect(Toy.name, record, "inconclusive")


@pytest.fixture(scope="module")
def healthy_probe(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The record of a probe run with nothing planted, which passes, as the healthy
    retry of each run of the sweep."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        _, _, record = run_probe(tmp_path_factory.mktemp("healthy"), monkeypatch, None)
    assert (record["status"], record["error"], record["findings_complete"]) == (
        "ok",
        None,
        True,
    )
    return record


@pytest.mark.integration
@pytest.mark.parametrize("stage", ["setup", "after_verify"])
def test_a_loss_at_each_collective_keeps_the_cell_unsettled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    healthy_probe: dict[str, Any],
    stage: Stage,
) -> None:
    """Integration, since it runs one job of `Probe` for each collective that rank
    2's hub comm makes from the gather of setup's agreement on.

    Rank 1 raises EIO in `stage`, and rank 2 leaves the run, as a killed process
    does, at each of those collectives. Each record says that not every finding
    reached rank 0 and names the loss, by its kind `rank_lost` when the loss
    came before the ranks agreed on the EIO, and else in the note `rank 2 also
    failed, rank_lost: lost rank 2` after the EIO, and beside a healthy retry
    `plan.evaluate` leaves the plan inconclusive at every one. The collectives
    are those of a run with the same plant and no loss."""
    plant = Plant(1, stage, "raise_same", finds=False)
    clean = Collectives()
    run_probe(tmp_path / "clean", monkeypatch, plant, clean)
    calls = clean.calls[2]
    start = next(i for i, call in enumerate(calls) if call[:2] == ("gather", True))
    ends: set[tuple[str, str, str, bool, str]] = set()
    for k in range(start, len(calls)):
        drop = Collectives(2, drop_at=k)
        _, _, record = run_probe(tmp_path / f"{k}", monkeypatch, plant, drop)
        _, kind, words, complete = ended(record)
        [(_, verdict, _)] = judged(tmp_path, Probe.name, [record, healthy_probe])
        ends.add((kind, words, record["teardown"], complete, verdict))
    assert ends == {
        ("rank_lost", "lost rank 2", "failed", False, "inconclusive"),
        (
            "scenario_error",
            f"{EIO}; rank 2 also failed, rank_lost: lost rank 2",
            "failed",
            False,
            "inconclusive",
        ),
    }
