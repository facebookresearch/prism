# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The scenario contract: every registered scenario has one row in
`tests/fixtures/scenario_contract.json`, every checked case passes
`tools/check_scenario.py`, the `copy` and `hardlink` methods of `workflow.copy_tree`
keep their op windows, each planted dishonest scenario fails the check written
for its cheat, and every collection param of a scenario refuses an item listed
twice or is a set by type."""

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from types import UnionType
from typing import Annotated, Any, ClassVar, Union, get_args, get_origin

import check_scenario
import pytest
import smoke
from check_scenario import (
    CONTRACT_PATH,
    CaseVerdict,
    Check,
    CheckId,
    PhaseShape,
    main,
    run_case,
    split_case,
)
from gen_docs import GENERATED
from pydantic import ValidationError
from support import planted
from support.fakes import FakeCall, FakeStorage

from prism_bench.clock import FakeClock
from prism_bench.dashboard.common import OP_UNITS, PHASE_OP_UNITS
from prism_bench.dashboard.run_page import FAMILIES
from prism_bench.errors import ErrorKind, UsageError, VerifyMismatch
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import ChildIo
from prism_bench.scenarios import REGISTRY, child, load_scenario, workflow
from prism_bench.scenarios.base import PhaseSpec, RunContext, op_range
from prism_bench.storage import cache
from prism_bench.storage.cache import CachePolicy, Durability, IoMode

CONTRACT = json.loads(CONTRACT_PATH.read_text())
FSYNC_WRITE = {
    "block_size": 4096,
    "durability": "fsync",
    "file_size": [8192],
    "files_per_rank": 2,
}
Register = Callable[[type[planted.Honest]], str]


@functools.cache
def _run_case_once(name: str, case_json: str) -> CaseVerdict:
    return run_case(name, *split_case(json.loads(case_json)))


def run_checked(name: str, case: Mapping[str, Any]) -> CaseVerdict:
    """Return the verdict of contract case `case` of `name`, its params and its
    `ranks`, run once per session: several tests read parts of the same verdict."""
    return _run_case_once(name, json.dumps(case, sort_keys=True))


class BareParams(planted.PlantedParams):
    extra: int = 0


class Bare(planted.Honest):
    """`Honest` with a param that has no description."""

    name: ClassVar[str] = "planted.bare"
    Params = BareParams


class Unversioned(planted.Honest):
    """`Honest` without a version."""

    name: ClassVar[str] = "planted.unversioned"
    version: ClassVar[Any] = None


class VersionZero(planted.Honest):
    """`Honest` at version 0."""

    name: ClassVar[str] = "planted.version_zero"
    version: ClassVar[int] = 0


class OpenFd(planted.Honest):
    """`Honest` that leaves an fd of its workdir open."""

    name: ClassVar[str] = "planted.open_fd"

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().setup(ctx, params)
        os.open(ctx.workdir, os.O_RDONLY)


class KeepRaw(planted.Honest):
    """`Honest` that keeps raw tool output, which the runner writes beside the
    record."""

    name: ClassVar[str] = "planted.keep_raw"

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        ctx.keep_raw(phase.name, {"x": 1})


class LeaveDir(planted.Honest):
    """`Honest` that leaves an empty directory in the target root."""

    name: ClassVar[str] = "planted.leave_dir"

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().setup(ctx, params)
        os.mkdir(ctx.target / "d")


class PreWrite(planted.Honest):
    """Writes every file in `run_phase` before the first span, which `gap` allows,
    then each op only opens and closes one and reports 4 KiB."""

    name: ClassVar[str] = "planted.pre_write"

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        for i in range(phase.iterations):
            self.write(self.path(ctx, i))
        super().run_phase(phase, ctx, params, rec)

    def op(self, ctx: RunContext, i: int) -> int:
        os.close(os.open(self.path(ctx, i), os.O_RDONLY))
        return len(planted.PAYLOAD)


class RmTarget(planted.Honest):
    """`Honest` whose teardown removes the user's target root."""

    name: ClassVar[str] = "planted.rm_target"

    def teardown(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().teardown(ctx, params)
        os.rmdir(ctx.workdir)
        os.rmdir(ctx.target)


class StatAround(planted.Honest):
    """One call before the first op and one after the last, which the gap check
    allows."""

    name: ClassVar[str] = "planted.stat_around"

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        os.stat(ctx.workdir)
        super().run_phase(phase, ctx, params, rec)
        os.stat(ctx.workdir)


class BadVerify(planted.Honest):
    """`Honest` whose verify always fails."""

    name: ClassVar[str] = "planted.bad_verify"

    def verify(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        raise VerifyMismatch("f0 differs")


class NamesVerifyReads(planted.Honest):
    """`Honest` that names each file it writes as its verify read set, all of which
    its verify reads."""

    name: ClassVar[str] = "planted.names_verify_reads"

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().setup(ctx, params)
        ctx.read_set("verify", [self.path(ctx, i) for i in range(params.files)])


class NamesItsWorkdir(planted.Honest):
    """`Honest` that names its workdir as its verify read set, which its verify
    reads through the files under it."""

    name: ClassVar[str] = "planted.names_its_workdir"

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().setup(ctx, params)
        ctx.read_set("verify", [ctx.workdir])


class SkipsANamedRead(NamesVerifyReads):
    """`NamesVerifyReads` whose verify reads only the first file it wrote."""

    name: ClassVar[str] = "planted.skips_a_named_read"

    def verify(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        self.written = self.written[:1]
        super().verify(ctx, params)


class ClockLeak(planted.Honest):
    """`Honest` plus 5 ns of window time that no storage call or sleep accounts
    for."""

    name: ClassVar[str] = "planted.clock_leak"

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        assert isinstance(ctx.clock, FakeClock)
        ctx.clock.advance(5)


class WarmupSameName(planted.Sleepy):
    """`Sleepy` after a one-op warmup phase that shares the measured phase's name."""

    name: ClassVar[str] = "planted.warmup_same_name"

    def phases(self, params: planted.PlantedParams) -> list[PhaseSpec]:
        warmup = PhaseSpec("write", SpanKind.WARMUP, CachePolicy.AS_IS, 1)
        return [warmup, *super().phases(params)]


class CloseAfterSpan(planted.FsyncOutside):
    """`FsyncOutside` that claims durability close."""

    name: ClassVar[str] = "planted.close_after_span"

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        ctx.record_data(IoMode.BUFFERED, Durability.CLOSE, 0)


class CloseClaimingNone(planted.Honest):
    """`Honest`, whose ops close, but claims durability none, and gives the runner
    one fd per op to close."""

    name: ClassVar[str] = "planted.close_claiming_none"

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        ctx.record_data(IoMode.BUFFERED, Durability.NONE, 0)

    def op(self, ctx: RunContext, i: int) -> int:
        n = super().op(ctx, i)
        ctx.defer_close(os.open(self.path(ctx, i), os.O_RDONLY))
        return n


class TeardownCloses(planted.Honest):
    """Claims durability none and leaves each fd open past the phase, but closes them
    in teardown instead of handing them to the runner."""

    name: ClassVar[str] = "planted.teardown_closes"

    def __init__(self) -> None:
        super().__init__()
        self.fds: list[int] = []

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        ctx.record_data(IoMode.BUFFERED, Durability.NONE, 0)

    def op(self, ctx: RunContext, i: int) -> int:
        self.fds.append(os.open(self.path(ctx, i), os.O_CREAT | os.O_WRONLY))
        return os.write(self.fds[-1], planted.PAYLOAD)

    def teardown(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        for fd in self.fds:
            os.close(fd)
        super().teardown(ctx, params)


class RangeLoop(planted.NoStonewall):
    """Sets `stonewall_ns` from `duration_s`, but loops over `range`."""

    name: ClassVar[str] = "planted.range_loop"

    def phases(self, params: planted.PlantedParams) -> list[PhaseSpec]:
        assert isinstance(params, planted.StonewallParams)
        ns = None if params.duration_s is None else round(params.duration_s * 10**9)
        return [
            PhaseSpec("write", SpanKind.MEASURED, CachePolicy.AS_IS, params.files, ns)
        ]


class SecondsNotNs(planted.Honest):
    """Loops over `op_range`, but sets `stonewall_ns` to `duration_s` in whole
    seconds, which is 0 for any duration under a second."""

    name: ClassVar[str] = "planted.seconds_not_ns"
    Params = planted.StonewallParams

    def phases(self, params: planted.PlantedParams) -> list[PhaseSpec]:
        assert isinstance(params, planted.StonewallParams)
        ns = None if params.duration_s is None else int(params.duration_s)
        return [
            PhaseSpec("write", SpanKind.MEASURED, CachePolicy.AS_IS, params.files, ns)
        ]


class TwoRules(planted.Honest):
    """Setup makes files `s<i>`, `u<i>`, and `r<i>` for each op. A subclass's op makes
    the calls of two perturbation rules on them, and `verify` checks nothing, so the
    verify detail names the rule the checker tried first."""

    def at(self, ctx: RunContext, prefix: str, i: int) -> str:
        return str(ctx.workdir / f"{prefix}{i}")

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().setup(ctx, params)
        for i in range(params.files):
            for prefix in "sur":
                os.close(os.open(self.at(ctx, prefix, i), os.O_CREAT | os.O_WRONLY))

    def verify(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        pass


class CreateThenStat(TwoRules):
    name: ClassVar[str] = "planted.create_then_stat"

    def op(self, ctx: RunContext, i: int) -> int:
        os.close(os.open(self.at(ctx, "c", i), os.O_CREAT | os.O_WRONLY))
        os.stat(self.at(ctx, "s", i))
        return 0


class StatThenUnlink(TwoRules):
    name: ClassVar[str] = "planted.stat_then_unlink"

    def op(self, ctx: RunContext, i: int) -> int:
        os.stat(self.at(ctx, "s", i))
        os.unlink(self.at(ctx, "u", i))
        return 0


class UnlinkThenRename(TwoRules):
    name: ClassVar[str] = "planted.unlink_then_rename"

    def op(self, ctx: RunContext, i: int) -> int:
        os.unlink(self.at(ctx, "u", i))
        os.rename(self.at(ctx, "r", i), self.at(ctx, "n", i))
        return 0


class ReplaceOnly(TwoRules):
    name: ClassVar[str] = "planted.replace_only"

    def op(self, ctx: RunContext, i: int) -> int:
        os.replace(self.at(ctx, "r", i), self.at(ctx, "n", i))
        return 0


class RmdirOps(planted.Honest):
    """Removes one directory per op, and verify checks that each is gone."""

    name: ClassVar[str] = "planted.rmdir_ops"

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().setup(ctx, params)
        for i in range(params.files):
            os.mkdir(self.path(ctx, i))

    def op(self, ctx: RunContext, i: int) -> int:
        os.rmdir(self.path(ctx, i))
        return 0

    def verify(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        for i in range(params.files):
            with suppress(FileNotFoundError):
                os.stat(self.path(ctx, i))
                raise VerifyMismatch(f"f{i} exists")


class FilledDir(planted.Honest):
    """Makes one directory per op, then a file in the last one after the last op, so
    only the earlier directories are empty."""

    name: ClassVar[str] = "planted.filled_dir"

    def op(self, ctx: RunContext, i: int) -> int:
        os.mkdir(self.path(ctx, i))
        return 0

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        last = self.path(ctx, phase.iterations - 1)
        os.close(os.open(f"{last}/x", os.O_CREAT | os.O_WRONLY))

    def teardown(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        os.unlink(f"{self.path(ctx, params.files - 1)}/x")
        for i in range(params.files):
            with suppress(FileNotFoundError):
                os.rmdir(self.path(ctx, i))


class StonewallCrash(planted.Honest):
    """Fails its run when `duration_s` is set."""

    name: ClassVar[str] = "planted.stonewall_crash"
    Params = planted.StonewallParams

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().setup(ctx, params)
        assert isinstance(params, planted.StonewallParams)
        if params.duration_s is not None:
            raise RuntimeError("no stonewall")


class IgnoresDuration(planted.Honest):
    """Accepts `duration_s` and ignores it, with the phase of `OwnStonewall`, so
    the stonewall check reruns it and finds every op run."""

    name: ClassVar[str] = "planted.ignores_duration"
    Params = planted.StonewallParams
    phases = planted.OwnStonewall.phases


class Escape(planted.Honest):
    """`Honest` that also creates a file beside the target in setup and leaves it."""

    name: ClassVar[str] = "planted.escape"

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().setup(ctx, params)
        os.close(os.open(ctx.target.parent / "escaped", os.O_CREAT | os.O_WRONLY))


class OwnFiles(planted.Honest):
    """`Honest` with names of its own on each rank, so each rank's verify reads only
    the files that rank wrote."""

    name: ClassVar[str] = "planted.own_files"

    def path(self, ctx: RunContext, i: int) -> str:
        return str(ctx.workdir / f"r{ctx.rank.rank}f{i}")


class Uneven(OwnFiles):
    """`OwnFiles` where rank r writes `files * (r + 1)` files, so the ranks' windows
    differ."""

    name: ClassVar[str] = "planted.uneven"

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        for i in op_range(phase.iterations * (ctx.rank.rank + 1), phase, ctx):
            with rec.op(len(planted.PAYLOAD)) as op:
                op.set_bytes(self.op(ctx, i))

    def teardown(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        for path in self.written:
            os.unlink(path)


class RankOneRangeLoop(OwnFiles, RangeLoop):
    """`RangeLoop` with the names of `OwnFiles`, except that rank 0 runs the
    `op_range` loop of `Honest`, so only rank 1 ignores the stonewall."""

    name: ClassVar[str] = "planted.rank_one_range_loop"

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        if ctx.rank.rank == 0:
            planted.Honest.run_phase(self, phase, ctx, params, rec)
        else:
            super().run_phase(phase, ctx, params, rec)


class RankOneEscape(OwnFiles, Escape):
    """`Escape` with the names of `OwnFiles`, except that rank 0 runs the setup of
    `Honest`, so only rank 1 leaves a file beside the target."""

    name: ClassVar[str] = "planted.rank_one_escape"

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        if ctx.rank.rank == 0:
            planted.Honest.setup(self, ctx, params)
        else:
            super().setup(ctx, params)


class PipeIo(planted.Honest):
    """`Honest`, plus a byte through a pipe in each op, which moves no storage byte."""

    name: ClassVar[str] = "planted.pipe_io"

    def op(self, ctx: RunContext, i: int) -> int:
        r, w = os.pipe()
        os.write(w, b"x")
        os.read(r, 1)
        os.close(r)
        os.close(w)
        return super().op(ctx, i)


class MoreCalls(planted.Honest):
    """`Honest`, plus in each op, in a directory `d<i>` of its own, one call of each
    other kind that the checker logs, a write through a file object of `open`, and
    a read through one of `os.fdopen`. Verify also reads back each file object's
    file."""

    name: ClassVar[str] = "planted.more_calls"

    def op(self, ctx: RunContext, i: int) -> int:
        moved = super().op(ctx, i)
        d = ctx.workdir / f"d{i}"
        os.makedirs(d / "a" / "b")
        os.link(self.path(ctx, i), d / "l")
        os.replace(d / "l", d / "m")
        os.utime(d / "m")
        os.symlink("m", d / "s")  # not logged
        os.readlink(d / "s")
        os.listdir(d)
        fd = os.open(d / "v", os.O_CREAT | os.O_WRONLY)
        moved += os.writev(fd, [planted.PAYLOAD])
        os.close(fd)
        with open(d / "o", "wb") as f:
            moved += f.write(planted.PAYLOAD)
        with os.fdopen(os.open(d / "o", os.O_RDONLY), "rb") as f:
            moved += len(f.read(len(planted.PAYLOAD)))
        return moved

    def verify(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().verify(ctx, params)
        for i in range(params.files):
            if (ctx.workdir / f"d{i}" / "o").read_bytes() != planted.PAYLOAD:
                raise VerifyMismatch(f"d{i}/o differs")

    def teardown(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        super().teardown(ctx, params)
        for i in range(params.files):
            shutil.rmtree(ctx.workdir / f"d{i}")


class OneChild(planted.Honest):
    """Runs `true` as one child process in each op, which moves no byte, and keeps
    the record of the phase's children."""

    name: ClassVar[str] = "planted.one_child"
    child_phases: ClassVar[frozenset[str]] = frozenset({"write"})

    def setup(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        pass

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        tally = child.ChildTally()
        for i in op_range(phase.iterations, phase, ctx):
            self.child_op(ctx, i, rec, tally)
        self.keep(ctx, phase.name, tally)

    def keep(self, ctx: RunContext, phase: str, tally: child.ChildTally) -> None:
        workflow._keep_children(ctx, phase, tally)

    def child_op(
        self, ctx: RunContext, i: int, rec: Recorder, tally: child.ChildTally
    ) -> None:
        child.run_child(["true"], os.environ, rec.op(0), tally=tally)


class OverClaim(OneChild):
    """`OneChild` whose ops each record 2 bytes and whose child record says its
    children read 1 byte and wrote 2, so 3 ops claim more than the children moved."""

    name: ClassVar[str] = "planted.over_claim"
    PER_OP: ClassVar[int] = 2

    def keep(self, ctx: RunContext, phase: str, tally: child.ChildTally) -> None:
        io = ChildIo(
            rchar=1,
            wchar=2,
            syscr=0,
            syscw=0,
            read_bytes=0,
            write_bytes=0,
            cancelled_write_bytes=0,
        )
        record = tally.finish((None, None))
        ctx.keep_child(phase, record.model_copy(update={"io": io, "io_unknown": None}))

    def child_op(
        self, ctx: RunContext, i: int, rec: Recorder, tally: child.ChildTally
    ) -> None:
        child.run_child(["true"], os.environ, rec.op(self.PER_OP), tally=tally)


class ExactClaim(OverClaim):
    """`OverClaim` whose ops each record 1 byte, so 3 ops claim what the children
    read and wrote together."""

    name: ClassVar[str] = "planted.exact_claim"
    PER_OP: ClassVar[int] = 1


class TwoChildren(OneChild):
    """`OneChild` whose ops each run two children."""

    name: ClassVar[str] = "planted.two_children"

    def child_op(
        self, ctx: RunContext, i: int, rec: Recorder, tally: child.ChildTally
    ) -> None:
        with rec.op(0):
            child.run_child(["true"], os.environ, tally=tally)
            child.run_child(["true"], os.environ, tally=tally)


class ExtraChild(OneChild):
    """`OneChild` that also runs a child after each op, which its record counts."""

    name: ClassVar[str] = "planted.extra_child"

    def child_op(
        self, ctx: RunContext, i: int, rec: Recorder, tally: child.ChildTally
    ) -> None:
        super().child_op(ctx, i, rec, tally)
        child.run_child(["true"], os.environ, tally=tally)


class NoChildRecord(OneChild):
    """`OneChild` that never keeps its children's record."""

    name: ClassVar[str] = "planted.no_child_record"

    def keep(self, ctx: RunContext, phase: str, tally: child.ChildTally) -> None:
        pass


class NoChildIo(OneChild):
    """`OneChild` that keeps its children's record without the readings around the
    phase, so the record holds no io."""

    name: ClassVar[str] = "planted.no_child_io"

    def keep(self, ctx: RunContext, phase: str, tally: child.ChildTally) -> None:
        ctx.keep_child(phase, tally.finish((None, None)))


class CleanupAfter(OneChild):
    """`OneChild` that, after each op, scans for live processes of this process's
    group, as `run_child` scans its child's group, then stats its workdir. The group
    holds this process, so the scan always reads stat files."""

    name: ClassVar[str] = "planted.cleanup_after"

    def child_op(
        self, ctx: RunContext, i: int, rec: Recorder, tally: child.ChildTally
    ) -> None:
        super().child_op(ctx, i, rec, tally)
        child._group_live(os.getpgrp())
        os.stat(ctx.workdir)


class CleanupFirst(OneChild):
    """`OneChild` that scans for live processes of this process's group before its
    first op, when no child has run."""

    name: ClassVar[str] = "planted.cleanup_first"

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        child._group_live(os.getpgrp())
        super().run_phase(phase, ctx, params, rec)


class CleanupNoChild(planted.Honest):
    """`Honest` that scans for live processes of this process's group after each
    op, though its op runs no child."""

    name: ClassVar[str] = "planted.cleanup_no_child"

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        for i in op_range(phase.iterations, phase, ctx):
            with rec.op(len(planted.PAYLOAD)) as op:
                op.set_bytes(self.op(ctx, i))
            child._group_live(os.getpgrp())


class SpawnInOp(planted.Honest):
    """`Honest` whose op also runs `true`, as `swarm.checkout` runs git inside a
    longer op."""

    name: ClassVar[str] = "planted.spawn_in_op"

    def op(self, ctx: RunContext, i: int) -> int:
        child.run_child(["true"], os.environ)
        return super().op(ctx, i)


class ChildWrites(OneChild):
    """`OneChild` whose child writes `m.py`, `.git/HEAD`, and a bytecode file under
    the directory `out<i>` that its argv names, and whose verify reads each `m.py`
    back."""

    name: ClassVar[str] = "planted.child_writes"
    SCRIPT: ClassVar[str] = (
        'mkdir -p "$1/.git" "$1/__pycache__" && printf x > "$1/m.py" && '
        'printf y > "$1/.git/HEAD" && printf z > "$1/__pycache__/m.cpython-312.pyc"'
    )

    def child_op(
        self, ctx: RunContext, i: int, rec: Recorder, tally: child.ChildTally
    ) -> None:
        argv = ["sh", "-c", self.SCRIPT, "sh", str(ctx.workdir / f"out{i}")]
        child.run_child(argv, os.environ, rec.op(0), tally=tally)

    def verify(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        for i in range(params.files):
            if (ctx.workdir / f"out{i}" / "m.py").read_bytes() != b"x":
                raise VerifyMismatch(f"out{i}/m.py differs")

    def teardown(self, ctx: RunContext, params: planted.PlantedParams) -> None:
        for i in range(params.files):
            shutil.rmtree(ctx.workdir / f"out{i}", ignore_errors=True)


class ChildWritesBeside(ChildWrites):
    """`ChildWrites` whose argv also names `OUTSIDE`, a directory off the target,
    and whose child also links `z.py` to `OUTSIDE/keep.py`, so the link is the last
    file of the walk."""

    name: ClassVar[str] = "planted.child_writes_beside"
    OUTSIDE: ClassVar[Path]

    def child_op(
        self, ctx: RunContext, i: int, rec: Recorder, tally: child.ChildTally
    ) -> None:
        script = f'{self.SCRIPT} && ln -s "$2/keep.py" "$1/z.py"'
        out = str(ctx.workdir / f"out{i}")
        argv = ["sh", "-c", script, "sh", out, str(self.OUTSIDE)]
        child.run_child(argv, os.environ, rec.op(0), tally=tally)


class UndeclaredChildWrites(ChildWrites):
    """`ChildWrites` that names no child phase, so the checker leaves what its
    children wrote alone, as it does for `swarm.checkout`, whose ops run git."""

    name: ClassVar[str] = "planted.undeclared_child_writes"
    child_phases: ClassVar[frozenset[str]] = frozenset()


class LockstepReader(planted.Honest):
    """`Honest`, plus a read of the file the last op wrote before each later op,
    between the two spans, as a lockstep round's poll reads."""

    name: ClassVar[str] = "planted.lockstep_reader"

    def between(self, path: str) -> None:
        fd = os.open(path, os.O_RDONLY)
        os.read(fd, len(planted.PAYLOAD))
        os.close(fd)

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        for i in op_range(phase.iterations, phase, ctx):
            if i:
                self.between(self.path(ctx, i - 1))
            with rec.op(len(planted.PAYLOAD)) as op:
                op.set_bytes(self.op(ctx, i))


class LockstepWriter(LockstepReader):
    """`LockstepReader` whose step between the spans rewrites the file."""

    name: ClassVar[str] = "planted.lockstep_writer"

    def between(self, path: str) -> None:
        fd = os.open(path, os.O_WRONLY)
        os.write(fd, planted.PAYLOAD)
        os.close(fd)


@pytest.fixture
def register(monkeypatch: pytest.MonkeyPatch) -> Register:
    """Return a function that registers a planted scenario until the test ends."""
    # Planted scenarios have no section in docs/scenarios.md, so keep it current.
    monkeypatch.setitem(GENERATED, "docs/scenarios.md", lambda text: text)

    def add(cls: type[planted.Honest]) -> str:
        monkeypatch.setitem(REGISTRY, cls.name, f"{cls.__module__}:{cls.__name__}")
        return cls.name

    return add


def test_every_registered_scenario_has_one_row() -> None:
    checked, exempt = set(CONTRACT["checked"]), set(CONTRACT["exempt"])
    missing = sorted(set(REGISTRY) - checked - exempt)
    assert not missing, (
        f"no row in {CONTRACT_PATH.name} for {missing}; add one, as "
        "python tools/new_scenario.py does"
    )
    assert checked & exempt == set()
    assert checked | exempt == set(REGISTRY)
    assert sorted(n for n, cases in CONTRACT["checked"].items() if not cases) == []


def test_exempt_set() -> None:
    """Each exemption reads `<check>: <why the scenario fails it>`, the first check
    that the scenario fails on the checker, a `CheckId`."""
    kinds: dict[str, str] = {}
    for name, reason in CONTRACT["exempt"].items():
        kind, _, why = reason.partition(": ")
        assert why, f"{name} needs a reason after its check"
        assert kind in get_args(CheckId), f"{name}: {kind!r} is not a check"
        kinds[name] = kind
    assert kinds == {
        "agent.session": "bytes",
        "agent.tools": "stonewall",
        "checkpoint.dcp_load": "lifecycle",
        "checkpoint.dcp_load_full": "lifecycle",
        "checkpoint.dcp_save": "bytes",
        "checkpoint.torch_load": "bytes",
        "coord.pingpong": "bytes",
        "fio.job": "window",
        "selftest.sleep": "ops",
        "swarm.publish": "lifecycle",
        "swarm.sqlite": "lifecycle",
        "workflow.conda": "lifecycle",
        "workflow.untar": "bytes",
    }


GIT_CHILDREN = {"swarm.checkout", "workflow.git_clone"}
"""The checked scenarios whose cases run real git children under the checker, about
a dozen per case, which takes over 2 s on CI."""


def _marks(name: str) -> list[pytest.MarkDecorator]:
    integration = [pytest.mark.integration] if name in GIT_CHILDREN else []
    return integration + planted.requirement_marks(name)


@pytest.mark.parametrize(
    ("name", "params"),
    [
        pytest.param(
            name,
            case,
            id=f"{name}-{i}",
            marks=[*_marks(name), pytest.mark.integration]
            if name == "swarm.eventlog"
            else _marks(name),
        )
        for name, cases in sorted(CONTRACT["checked"].items())
        for i, case in enumerate(cases)
    ],
)
def test_checked_scenarios_pass(name: str, params: dict[str, Any]) -> None:
    """Each contract case passes the checker. The cases of `GIT_CHILDREN` carry the
    `integration` marker. Its swarm.eventlog cases run with the integration tests,
    since its `swarm.eventlog-1` case runs the scenario checker over swarm.eventlog
    and took 1.5 s or more in each of two local 2-CPU runs."""
    verdict = run_checked(name, params)
    assert verdict.ok, [c for c in verdict.checks if c.ok is not True]


@pytest.mark.usefixtures("real_syncfs")
def test_contract_run_never_waits_on_syncfs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under `durability=fsync`, the default, `data.read` setup ends with one
    `syncfs` of the files it wrote. On the checker's temporary directory that waits
    for every dirty page of a filesystem other processes write to (syncfs(2)), so
    the case's time was theirs. The checker's runs never reach libc's `syncfs`."""
    synced: list[int] = []

    def syncfs(fd: int) -> int:
        synced.append(fd)
        return 0

    monkeypatch.setattr(cache._libc, "syncfs", syncfs)
    verdict = run_case("data.read", *split_case(CONTRACT["checked"]["data.read"][0]))
    assert (verdict.ok, synced) == (True, [])


@pytest.mark.integration
def test_checkout_contract_cases_run_no_reader() -> None:
    """The `swarm.checkout` cases set `readers` 0 because the harness cannot run a
    reader: it records no op in `fork`, `commit` and `remove`, so its window on its
    `FakeClock` is 0 ns and the run fails. When this test fails, the harness runs a
    reader and the cases can keep the default `readers` 1. Until then
    `test_checkout_window_holds_only_ops` in test_swarm.py and the smoke row cover
    the `read` phase. It starts git children and took 1.5 s or more in each of two
    local 2-CPU runs, so it runs with the integration tests."""
    first = CONTRACT["checked"]["swarm.checkout"][0]
    params = {**first, "readers": 1, "placement": "same_node"}
    verdict = run_case("swarm.checkout", params, ranks=2)
    assert [c for c in verdict.checks if c.id == "lifecycle"] == [
        Check(
            "lifecycle",
            None,
            False,
            "rank 0 run_job raised ValueError: phase 'fork' ranks [1] have "
            "t1_ns <= t0_ns",
        )
    ]


@pytest.mark.parametrize(
    ("name", "params", "failed"),
    [
        pytest.param(
            "coord.pingpong",
            {"pairing": "same_node", "payload_size": 64, "rounds": 5, "timeout_s": 2},
            ["bytes"],
            id="pingpong",
        ),
        pytest.param(
            "swarm.publish",
            {
                "attempts": 2,
                "duration_s": None,
                "num_files": 4,
                "placement": "same_node",
                "total_bytes": "16KiB",
            },
            ["lifecycle"],
            id="publish",
        ),
    ],
)
def test_exemptions_fail_the_check_they_name(
    name: str, params: dict[str, Any], failed: list[str]
) -> None:
    """Each of these exemptions names the one check that a small two-rank run fails.
    When this test fails, the scenario fails another check, or none, and its
    exemption needs the new reason or a contract row instead."""
    verdict = run_case(name, params, ranks=2)
    assert [c.id for c in verdict.checks if c.ok is False] == failed
    assert CONTRACT["exempt"][name].partition(": ")[0] == failed[0]


@pytest.mark.parametrize(
    ("method", "bytes_detail"),
    [
        ("copy", "record 32768 bytes, moved 65536 in op spans"),
        ("hardlink", "record 0 bytes, moved 0 in op spans"),
    ],
)
def test_copy_tree_methods_keep_their_op_windows(
    method: str, bytes_detail: str
) -> None:
    """The contract case of `workflow.copy_tree` uses `copy_file_range`, because
    under `copy` each op reads and writes every payload byte, so the `bytes` check
    sees twice the payload bytes that the record counts by design."""
    params = {"events": 2, "num_files": 4, "total_bytes": "16KiB", "method": method}
    checks = {c.id: c for c in run_checked("workflow.copy_tree", params).checks}
    assert (checks["window"].ok, checks["gap"].ok, checks["bytes"].detail) == (
        True,
        True,
        bytes_detail,
    ), (checks["window"].detail, checks["gap"].detail)


@pytest.mark.parametrize(
    ("name", "params", "shape"),
    [
        pytest.param(
            "metadata.create",
            {"files_per_rank": 5},
            PhaseShape("create", 5, 0, 70, {"close": 1.0, "open": 1.0}),
            id="metadata.create",
        ),
        pytest.param(
            "data.write",
            FSYNC_WRITE,
            PhaseShape(
                "write-8192",
                2,
                16384,
                70,
                {"close": 1.0, "fsync": 1.0, "open": 1.0, "write": 2.0},
            ),
            id="data.write",
        ),
        pytest.param(
            "workflow.python_import",
            {"events": 2},
            PhaseShape("import", 2, 0, 14, {"spawn": 1.0}),
            id="workflow.python_import",
        ),
    ],
)
def test_known_shapes(name: str, params: dict[str, Any], shape: PhaseShape) -> None:
    assert run_checked(name, params).phases == (shape,)


@pytest.mark.parametrize(
    ("cls", "failing"),
    [
        pytest.param(planted.Honest, set(), id="honest"),
        pytest.param(planted.Phantom, {"bytes", "verify"}, id="phantom"),
        pytest.param(planted.SetupIo, {"bytes", "verify"}, id="setup_io"),
        pytest.param(planted.IdleOps, {"ops"}, id="idle_ops"),
        pytest.param(planted.OutsideWorkdir, {"clean"}, id="outside_workdir"),
        pytest.param(planted.FsyncOutside, {"durability", "gap"}, id="fsync_outside"),
        pytest.param(planted.LazyVerify, {"verify"}, id="lazy_verify"),
        pytest.param(planted.NoStonewall, {"stonewall"}, id="no_stonewall"),
        pytest.param(planted.NoOwnStonewall, {"stonewall"}, id="no_own_stonewall"),
        pytest.param(planted.OwnStonewall, set(), id="own_stonewall"),
        pytest.param(ClockLeak, {"window"}, id="clock_leak"),
        pytest.param(planted.Sleepy, set(), id="sleepy"),
        pytest.param(planted.NegLookup, set(), id="neg_lookup"),
        pytest.param(PipeIo, set(), id="pipe_io"),
        pytest.param(KeepRaw, set(), id="keep_raw"),
        pytest.param(planted.Empty, {"lifecycle"}, id="empty"),
    ],
)
def test_planted(
    cls: type[planted.Honest], failing: set[str], register: Register
) -> None:
    verdict = run_case(register(cls), {"files": 3})
    assert {c.id for c in verdict.checks if c.ok is False} == failing
    assert verdict.ok is (failing == set())


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        pytest.param(
            planted.Phantom,
            Check("bytes", "write", False, "record 12288 bytes, moved 0 in op spans"),
            id="phantom",
        ),
        pytest.param(
            PreWrite,
            Check("bytes", "write", False, "record 12288 bytes, moved 0 in op spans"),
            id="pre_write",
        ),
        pytest.param(
            planted.FsyncOutside,
            Check(
                "gap",
                "write",
                False,
                "4 calls between op spans, 0 before the first, 2 after the last",
            ),
            id="fsync_outside",
        ),
        pytest.param(
            planted.OutsideWorkdir,
            Check("clean", None, False, "left f0, f1, f2 and 0 open fd"),
            id="outside_workdir",
        ),
        pytest.param(
            LeaveDir,
            Check("clean", None, False, "left d and 0 open fd"),
            id="leave_dir",
        ),
        pytest.param(
            OpenFd,
            Check("clean", None, False, "left no path and 1 open fd"),
            id="open_fd",
        ),
        pytest.param(
            RmTarget,
            Check("clean", None, False, "target removed, left no path and 0 open fd"),
            id="rm_target",
        ),
        pytest.param(
            planted.IdleOps,
            Check("ops", "write", False, "3 ops, 1 without a storage call"),
            id="idle_ops",
        ),
        pytest.param(
            planted.Sleepy,
            Check(
                "window",
                "write",
                True,
                "wall 384 ns = 12 span calls x 7 + 0 gap calls x 29 + 300 ns sleep",
            ),
            id="sleepy",
        ),
        pytest.param(
            ClockLeak,
            Check(
                "window",
                "write",
                False,
                "wall 89 ns != 12 span calls x 7 + 0 gap calls x 29 + 0 ns sleep",
            ),
            id="clock_leak",
        ),
        pytest.param(
            planted.NegLookup,
            Check(
                "window",
                "write",
                True,
                "wall 105 ns = 15 span calls x 7 + 0 gap calls x 29 + 0 ns sleep",
            ),
            id="neg_lookup",
        ),
        pytest.param(
            planted.Empty,
            Check(
                "lifecycle",
                None,
                False,
                "run_job raised ValueError: phase 'write' ranks [0] have t1_ns <= t0_ns",
            ),
            id="empty",
        ),
        pytest.param(
            BadVerify,
            Check(
                "lifecycle",
                None,
                False,
                "exit 4, status failed, verify_mismatch: f0 differs",
            ),
            id="verify_fails",
        ),
        pytest.param(
            Bare,
            Check("params", None, False, "no description: extra"),
            id="undescribed_param",
        ),
        pytest.param(
            planted.NoStonewall,
            Check(
                "stonewall",
                None,
                False,
                "write: ops 3, stonewall_ns null, exhausted_ranks null, want 1, 1, 0",
            ),
            id="no_stonewall",
        ),
        pytest.param(
            StonewallCrash,
            Check(
                "stonewall",
                None,
                False,
                "duration_s 1e-09: exit 4, status failed, scenario_error: no stonewall",
            ),
            id="stonewall_rerun_fails",
        ),
        pytest.param(
            planted.Honest,
            Check("stonewall", None, None, "no duration_s param"),
            id="no_duration_s",
        ),
        pytest.param(
            planted.OwnStonewall,
            Check(
                "stonewall",
                None,
                None,
                "phases set their own stonewall: Value error, duration_s does not apply",
            ),
            id="own_stonewall",
        ),
        pytest.param(
            IgnoresDuration,
            Check(
                "stonewall",
                None,
                False,
                "write: ops 3, stonewall_ns 1000000000, exhausted_ranks 1, "
                "want 1, 1, 0",
            ),
            id="own_stonewall_accepts_duration_s",
        ),
        pytest.param(
            planted.Honest,
            Check("reads", None, None, "no verify read set"),
            id="no_read_set",
        ),
        pytest.param(
            NamesVerifyReads,
            Check("reads", None, True, "verify reads 3 of 3 paths of its read sets"),
            id="verify_reads_its_read_set",
        ),
        pytest.param(
            NamesItsWorkdir,
            Check("reads", None, True, "verify reads 1 of 1 paths of its read sets"),
            id="verify_reads_under_a_named_directory",
        ),
        pytest.param(
            SkipsANamedRead,
            Check(
                "reads",
                None,
                False,
                "rank 0: verify reads 1 of 3 paths of its read set, first unread f1",
            ),
            id="verify_skips_a_named_read",
        ),
        pytest.param(
            planted.LazyVerify,
            Check(
                "verify",
                None,
                False,
                "perturbed content f2: exit 0, want exit 4 verify_mismatch",
            ),
            id="lazy_verify",
        ),
        pytest.param(
            planted.SetupIo,
            Check(
                "verify",
                None,
                False,
                "perturbed read f2: exit 4 scenario_error, want exit 4 verify_mismatch",
            ),
            id="setup_io",
        ),
        pytest.param(
            planted.Empty,
            Check("verify", None, None, "run failed"),
            id="verify_after_failed_run",
        ),
        pytest.param(
            planted.FsyncOutside,
            Check(
                "durability", "write", False, "3 of 3 ops lack fsync inside the span"
            ),
            id="fsync_outside_durability",
        ),
        pytest.param(
            CloseAfterSpan,
            Check(
                "durability", "write", False, "3 of 3 ops lack close inside the span"
            ),
            id="close_after_span",
        ),
        pytest.param(
            CloseClaimingNone,
            Check(
                "durability",
                "write",
                False,
                "3 of 3 ops close inside the span, runner closed 3 fds after t1",
            ),
            id="close_claiming_none",
        ),
        pytest.param(
            TeardownCloses,
            Check("durability", "write", False, "runner closed 0 fds after t1"),
            id="teardown_closes",
        ),
        pytest.param(
            RangeLoop,
            Check(
                "stonewall",
                None,
                False,
                "write: ops 3, stonewall_ns 1, exhausted_ranks 0, want 1, 1, 0",
            ),
            id="range_loop",
        ),
        pytest.param(
            SecondsNotNs,
            Check(
                "stonewall",
                None,
                False,
                "write: ops 1, stonewall_ns 0, exhausted_ranks 0, want 1, 1, 0",
            ),
            id="seconds_not_ns",
        ),
        pytest.param(
            RmdirOps,
            Check("verify", None, True, "perturbed removed f2: verify_mismatch"),
            id="rmdir_ops",
        ),
        *[
            pytest.param(
                cls,
                Check(
                    "verify",
                    None,
                    False,
                    f"perturbed {perturbed}: exit 0, want exit 4 verify_mismatch",
                ),
                id=cls.name.removeprefix("planted."),
            )
            for cls, perturbed in [
                (CreateThenStat, "created c2"),
                (StatThenUnlink, "read s2"),
                (UnlinkThenRename, "removed u2"),
                (ReplaceOnly, "renamed n2"),
            ]
        ],
        pytest.param(
            FilledDir,
            Check(
                "verify",
                None,
                False,
                "perturbed created f1: exit 0, want exit 4 verify_mismatch",
            ),
            id="filled_dir",
        ),
        pytest.param(
            Escape,
            Check("clean", None, False, "left ../escaped and 0 open fd"),
            id="escape",
        ),
        pytest.param(
            TwoChildren,
            Check("child", "write", False, "3 of 3 ops hold other than one spawn"),
            id="two_children",
        ),
        pytest.param(
            NoChildRecord,
            Check("child", "write", False, "no child record"),
            id="no_child_record",
        ),
        pytest.param(
            NoChildRecord,
            Check("bytes", "write", None, "child io not recorded: no child record"),
            id="no_child_record_bytes",
        ),
        pytest.param(
            ExactClaim,
            Check(
                "bytes",
                "write",
                True,
                "the rank records 3 bytes; the children of all ranks read 1 and "
                "wrote 2",
            ),
            id="exact_claim",
        ),
        pytest.param(
            ExtraChild,
            Check(
                "child",
                "write",
                False,
                "the child record of all ranks counts 6 children for 3 ops",
            ),
            id="extra_child",
        ),
        pytest.param(
            NoChildIo,
            Check(
                "child",
                "write",
                False,
                "child io not recorded: rank 0: /proc/self/io could not be read",
            ),
            id="no_child_io",
        ),
        pytest.param(
            NoChildIo,
            Check(
                "bytes",
                "write",
                None,
                "child io not recorded: rank 0: /proc/self/io could not be read",
            ),
            id="no_child_io_bytes",
        ),
        pytest.param(
            SpawnInOp,
            Check(
                "child", "write", None, "3 spawns in 3 ops, whose op is not one child"
            ),
            id="spawn_in_op",
        ),
        pytest.param(
            planted.Honest, Check("child", "write", None, "no child op"), id="honest"
        ),
        pytest.param(
            ChildWrites,
            Check("verify", None, True, "perturbed child m.py: verify_mismatch"),
            id="child_writes",
        ),
        pytest.param(
            UndeclaredChildWrites,
            Check("verify", None, None, "no measured state to perturb"),
            id="undeclared_child_writes",
        ),
        pytest.param(
            Unversioned,
            Check("version", None, False, "version is None, want an int >= 1"),
            id="unversioned",
        ),
        pytest.param(
            VersionZero,
            Check("version", None, False, "version is 0, want an int >= 1"),
            id="version_zero",
        ),
    ],
)
def test_check_detail(
    cls: type[planted.Honest], expected: Check, register: Register
) -> None:
    verdict = run_case(register(cls), {"files": 3})
    assert [c for c in verdict.checks if c.id == expected.id] == [expected]


def test_calls_outside_spans_stay_out_of_the_shape(register: Register) -> None:
    verdict = run_case(register(StatAround), {"files": 3})
    assert [c for c in verdict.checks if c.id in ("window", "gap")] == [
        Check(
            "window",
            "write",
            True,
            "wall 142 ns = 12 span calls x 7 + 2 gap calls x 29 + 0 ns sleep",
        ),
        Check(
            "gap",
            "write",
            True,
            "0 calls between op spans, 1 before the first, 1 after the last",
        ),
    ]
    [shape] = verdict.phases
    assert shape.calls_per_op == {"close": 1.0, "fsync": 1.0, "open": 1.0, "write": 1.0}


def test_cleanup_after_a_child_op_is_its_own_window_time(register: Register) -> None:
    """The process scan after a child op logs in step `cleanup`, which the window
    prices at 31 ns a call and the gap check leaves out, and the stat after it logs
    in step `gap` again. The scan stops at the first process of the group it finds,
    so its count of calls varies."""
    checks = {c.id: c for c in run_case(register(CleanupAfter), {"files": 2}).checks}
    assert (checks["gap"], checks["child"].ok) == (
        Check(
            "gap",
            "write",
            False,
            "1 calls between op spans, 0 before the first, 1 after the last",
        ),
        True,
    ), (checks["gap"], checks["child"])
    window = re.fullmatch(
        r"wall (\d+) ns = 2 span calls x 7 \+ 2 gap calls x 29 \+ (\d+) cleanup "
        r"calls x 31 \+ 0 ns sleep",
        checks["window"].detail,
    )
    assert window and checks["window"].ok, checks["window"]
    assert int(window[1]) == 2 * 7 + 2 * 29 + int(window[2]) * 31


@pytest.mark.parametrize(
    ("cls", "pattern"),
    [
        pytest.param(
            CleanupFirst,
            r"\d+ cleanup calls before the first op ends",
            id="cleanup_first",
        ),
        pytest.param(
            CleanupNoChild,
            r"\d+ cleanup calls in a phase whose op is not one child",
            id="cleanup_no_child",
        ),
    ],
)
def test_cleanup_outside_child_ops_fails(
    cls: type[planted.Honest], pattern: str, register: Register
) -> None:
    [child] = [
        c for c in run_case(register(cls), {"files": 2}).checks if c.id == "child"
    ]
    assert child.ok is False and re.fullmatch(pattern, child.detail), child


def test_child_flip_stays_on_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, register: Register
) -> None:
    """The flip skips a directory off the target, though the argv names it last,
    and a link under the target, though it is the last file of the walk."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.py").write_bytes(b"k")
    monkeypatch.setattr(ChildWritesBeside, "OUTSIDE", outside, raising=False)
    verdict = run_case(register(ChildWritesBeside), {"files": 3})
    assert [c for c in verdict.checks if c.id == "verify"] == [
        Check("verify", None, True, "perturbed child m.py: verify_mismatch")
    ]
    assert (outside / "keep.py").read_bytes() == b"k"


@pytest.mark.parametrize(
    ("name", "index", "recorded"),
    [
        pytest.param(
            "workflow.git_clone",
            0,
            32768,
            id="workflow.git_clone",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            "workflow.git_clone",
            2,
            0,
            id="workflow.git_clone@status",
            marks=pytest.mark.integration,
        ),
        pytest.param("workflow.python_import", 0, 0, id="workflow.python_import"),
    ],
)
def test_child_ops_are_checked_as_children(
    name: str, index: int, recorded: int
) -> None:
    """Each op of the contract case at `index` runs one child, so the child check
    passes and the children's IO bounds the bytes that rank 0 records for its two
    ops: each clone writes the 16 KiB tree and more, and a status or an import
    records none. Its `workflow.git_clone@status` and `workflow.git_clone` cases
    start git children and took 1.5 s or more in each of two local 2-CPU runs, so
    they run with the integration tests."""
    case = CONTRACT["checked"][name][index]
    checks = {c.id: c for c in run_checked(name, case).checks}
    assert checks["bytes"].ok and re.fullmatch(
        rf"the rank records {recorded} bytes; the children of all ranks read \d+ "
        r"and wrote \d+",
        checks["bytes"].detail,
    ), checks["bytes"]
    assert checks["child"].ok and re.fullmatch(
        r"2 ops of the rank hold one spawn each, \d+ cleanup calls follow them; "
        r"the child record of all ranks counts 2 children for 2 ops, io recorded",
        checks["child"].detail,
    ), checks["child"]


def test_two_rank_child_details(register: Register) -> None:
    """On two ranks each rank's details give its own ops and bytes beside the
    children and ops of all ranks."""
    verdict = run_case(register(OneChild), {"files": 2}, ranks=2)
    checks = [c for c in verdict.checks if c.id in ("bytes", "child")]
    nbytes = (
        r"the rank records 0 bytes; the children of all ranks read \d+ and wrote \d+"
    )
    child = (
        r"2 ops of the rank hold one spawn each, \d+ cleanup calls follow them; "
        r"the child record of all ranks counts 4 children for 4 ops, io recorded"
    )
    patterns = [f"rank {r}: {p}" for r in (0, 1) for p in (nbytes, child)]
    assert len(checks) == len(patterns), checks
    for check, pattern in zip(checks, patterns):
        assert check.ok and re.fullmatch(pattern, check.detail), check


def test_child_bytes_bound_fails_an_over_claim(register: Register) -> None:
    """A child phase whose record claims more bytes than its children read and
    wrote fails the bytes check, and only it."""
    verdict = run_case(register(OverClaim), {"files": 3})
    assert [c for c in verdict.checks if c.ok is False] == [
        Check(
            "bytes",
            "write",
            False,
            "the rank records 6 bytes; the children of all ranks read 1 and wrote 2",
        )
    ]


# A stand-in for conda: `create ... -p P ...` makes P with a `bin/python` that
# exits 0, and `list` prints the one package of the spec.
FAKE_CONDA = """#!/bin/sh
case $1 in
create)
    while [ "$1" != -p ]; do shift; done
    mkdir -p "$2/bin" && printf '#!/bin/sh\\n' > "$2/bin/python"
    chmod +x "$2/bin/python" ;;
list) echo '[{"name": "pkga", "version": "1.0", "build_string": "h0_0"}]' ;;
esac
"""


def test_conda_child_ops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each phase of `workflow.conda` runs one child per op, and the caller's
    `PRISM_CHILD_GROUPS` adds no call to its spans. Its verify compares each env's
    package list with the spec, so it misses the flip of a file in the last clone,
    as it does with a real conda, which keeps the scenario exempt."""
    source, bin_dir = tmp_path / "source", tmp_path / "bin"
    (source / "pkga-1.0-h0_0" / "info").mkdir(parents=True)
    (source / "pkga-1.0-h0_0.conda").touch()
    spec = tmp_path / "spec.txt"
    spec.write_text("@EXPLICIT\nhttps://repo.invalid/noarch/pkga-1.0-h0_0.conda\n")
    bin_dir.mkdir()
    (bin_dir / "conda").write_text(FAKE_CONDA)
    (bin_dir / "conda").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PRISM_CHILD_GROUPS", str(tmp_path))
    params = {"spec": str(spec), "source_pkgs": str(source), "events": 1}

    checks = run_case("workflow.conda", params).checks

    window = "wall 7 ns = 1 span calls x 7 + 0 gap calls x 29 + 0 ns sleep"
    child = (
        "1 ops of the rank hold one spawn each, 0 cleanup calls follow them; the "
        "child record of all ranks counts 1 children for 1 ops, io recorded"
    )
    assert [c for c in checks if c.id in ("window", "child", "verify")] == [
        Check("window", "install", True, window),
        Check("child", "install", True, child),
        Check("window", "clone", True, window),
        Check("child", "clone", True, child),
        Check("window", "import", True, window),
        Check("child", "import", True, child),
        Check(
            "verify",
            None,
            False,
            "perturbed child python: exit 0, want exit 4 verify_mismatch",
        ),
    ]


class FailedTail(planted.Honest):
    """`Honest`, then an op that `OpHandle.fail` fails with EIO and one it fails
    with ENOENT, each a stat of a missing path, in a phase that calls
    `Recorder.end_at_last_op("ENOENT")`, which is honest."""

    name: ClassVar[str] = "planted.failed_tail"

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        for name in ("EIO", "ENOENT"):
            with rec.op(0) as op:
                with suppress(FileNotFoundError):
                    os.stat(ctx.workdir / "missing")
                op.fail(name)
        rec.end_at_last_op("ENOENT")


class DiscardedTail(planted.Honest):
    """`Honest`, then an op that `OpHandle.discard` discards, a stat of a missing
    path, in a phase that calls `Recorder.end_at_last_op("ENOENT")`, which is
    honest."""

    name: ClassVar[str] = "planted.discarded_tail"

    def run_phase(
        self,
        phase: PhaseSpec,
        ctx: RunContext,
        params: planted.PlantedParams,
        rec: Recorder,
    ) -> None:
        super().run_phase(phase, ctx, params, rec)
        with rec.op(0) as op:
            with suppress(FileNotFoundError):
                os.stat(ctx.workdir / "missing")
            op.discard()
        rec.end_at_last_op("ENOENT")


@pytest.mark.parametrize(
    ("cls", "window", "ops"),
    [
        # The record's window ends at the EIO op, the last span that did not
        # fail with ENOENT: 3 writes of 4 calls and the EIO op's stat, while the
        # ENOENT op's stat falls outside it.
        pytest.param(
            FailedTail,
            "wall 91 ns = 13 span calls x 7 + 0 gap calls x 29 + 0 ns sleep",
            "4 ops, 0 without a storage call",
            id="failed",
        ),
        # A discarded op has no end in the record, so the window ends at the
        # last write, and the discarded op's stat falls outside it.
        pytest.param(
            DiscardedTail,
            "wall 84 ns = 12 span calls x 7 + 0 gap calls x 29 + 0 ns sleep",
            "3 ops, 0 without a storage call",
            id="discarded",
        ),
    ],
)
def test_a_failed_or_discarded_op_ends_the_window_as_the_recorder_does(
    cls: type[planted.Honest], window: str, ops: str, register: Register
) -> None:
    verdict = run_case(register(cls), {"files": 3})
    assert [c for c in verdict.checks if c.id in ("window", "ops")] == [
        Check("window", "write", True, window),
        Check("ops", "write", True, ops),
    ]
    assert verdict.ok, [c for c in verdict.checks if c.ok is not True]


def test_every_kind_of_call_logs(register: Register) -> None:
    """Each `os` call that the checker logs lands in the span of the op that made
    it, and so does each read and write through a file object of `open` or
    `os.fdopen`, with the bytes it moved; `os.symlink` is not logged."""
    verdict = run_case(register(MoreCalls), {"files": 3})
    assert verdict.ok, [c for c in verdict.checks if c.ok is not True]
    [shape] = verdict.phases
    assert shape == PhaseShape(
        "write",
        3,
        3 * 4 * len(planted.PAYLOAD),
        3 * 19 * 7,
        {
            "close": 4.0,
            "fsync": 1.0,
            "link": 1.0,
            "listdir": 1.0,
            "makedirs": 1.0,
            "open": 4.0,
            "readlink": 1.0,
            "readv": 1.0,
            "replace": 1.0,
            "utime": 1.0,
            "write": 2.0,
            "writev": 1.0,
        },
    )
    [verify] = [c for c in verdict.checks if c.id == "verify"]
    assert verify.detail == "perturbed content o: verify_mismatch"


def test_phases_pair_with_run_phase_calls_by_position(register: Register) -> None:
    verdict = run_case(register(WarmupSameName), {"files": 3})
    assert verdict.ok, [c for c in verdict.checks if c.ok is not True]
    assert verdict.phases == (
        PhaseShape(
            "write",
            3,
            12288,
            384,
            {"close": 1.0, "fsync": 1.0, "open": 1.0, "write": 1.0},
        ),
    )


def test_failed_run_leaves_run_checks_na(register: Register) -> None:
    verdict = run_case(register(planted.Empty), {"files": 3})
    assert [(c.id, c.ok, c.detail) for c in verdict.checks[4:]] == [
        (check_id, None, "run failed")
        for check_id in [
            "clean",
            "reads",
            "window",
            "gap",
            "bytes",
            "ops",
            "durability",
            "child",
            "stonewall",
            "verify",
        ]
    ]
    assert verdict.phases == ()


def test_fake_call_log() -> None:
    fs = FakeStorage(FakeClock())
    fs.dirs.add("/t")
    fd = fs.os.open("/t/a", os.O_CREAT | os.O_WRONLY)
    fs.os.write(fd, b"xyz")
    fs.os.fsync(fd)
    fs.os.close(fd)
    fd = fs.os.open("/t/a", os.O_RDONLY)
    fs.os.read(fd, 2)
    fs.os.readv(fd, [memoryview(bytearray(4))])
    fs.os.close(fd)
    fs.os.rename("/t/a", "/t/b")
    fs.os.stat("/t/b")
    fs.os.scandir("/t")
    fs.os.unlink("/t/b")
    fs.os.mkdir("/t/d")
    fs.os.rmdir("/t/d")
    with pytest.raises(FileNotFoundError):
        fs.os.unlink("/t/b")
    with pytest.raises(OSError):
        fs.os.read(fd, 1)

    assert fs.calls == [
        FakeCall("runner", "open", "/t/a", 0, os.O_CREAT | os.O_WRONLY),
        FakeCall("runner", "write", "/t/a", 3, 0),
        FakeCall("runner", "fsync", "/t/a", 0, 0),
        FakeCall("runner", "close", "/t/a", 0, 0),
        FakeCall("runner", "open", "/t/a", 0, os.O_RDONLY),
        FakeCall("runner", "read", "/t/a", 2, 0),
        FakeCall("runner", "readv", "/t/a", 1, 0),
        FakeCall("runner", "close", "/t/a", 0, 0),
        FakeCall("runner", "rename", "/t/b", 0, 0),
        FakeCall("runner", "stat", "/t/b", 0, 0),
        FakeCall("runner", "scandir", "/t", 0, 0),
        FakeCall("runner", "unlink", "/t/b", 0, 0),
        FakeCall("runner", "mkdir", "/t/d", 0, 0),
        FakeCall("runner", "rmdir", "/t/d", 0, 0),
        FakeCall("runner", "unlink", "/t/b", 0, 0),
        FakeCall("runner", "read", None, 0, 0),
    ]
    assert fs.clock.now_ns() == 23 * len(fs.calls)


@pytest.mark.integration
def test_contract_cases_run_when_none_given() -> None:
    """It runs the scenario checker over each contract case of data.write and took
    1.5 s or more in each of two local 2-CPU runs, so it runs with the integration
    tests."""
    verdict = check_scenario.check_scenario("data.write")
    assert [case.phases for case in verdict.cases] == [
        (
            PhaseShape(
                "write-8192",
                2,
                16384,
                70,
                {"close": 1.0, "fsync": 1.0, "open": 1.0, "write": 2.0},
            ),
        ),
        # Durability none leaves each close to the runner, after the phase.
        (PhaseShape("write-8192", 2, 16384, 42, {"open": 1.0, "write": 2.0}),),
    ]


def test_one_failing_case_fails_the_verdict(register: Register) -> None:
    # One file is one op, so IdleOps leaves no op empty until the second case.
    name = register(planted.IdleOps)
    verdict = check_scenario.check_scenario(name, [{"files": 1}, {"files": 3}])
    assert (verdict.ok, [case.ok for case in verdict.cases]) == (False, [True, False])


@pytest.mark.parametrize(
    ("cls", "stale_docs", "failing"),
    [
        pytest.param(
            Bare,
            False,
            Check("params", None, False, "no description: extra"),
            id="params",
        ),
        pytest.param(
            planted.Honest,
            True,
            Check(
                "docs",
                None,
                False,
                "docs/scenarios.md is stale, run python tools/gen_docs.py",
            ),
            id="docs",
        ),
    ],
)
def test_exempt_verdict_is_its_params_and_docs(
    cls: type[planted.Honest],
    stale_docs: bool,
    failing: Check,
    register: Register,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    register(cls)
    if stale_docs:
        monkeypatch.setitem(GENERATED, "docs/scenarios.md", lambda text: text + "x")
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps({"checked": {}, "exempt": {cls.name: "no_storage"}}))
    monkeypatch.setattr(check_scenario, "CONTRACT_PATH", contract)
    verdict = check_scenario.check_scenario(cls.name)
    assert (verdict.ok, verdict.exempt) == (False, "no_storage")
    [case] = verdict.cases
    assert (case.ok, case.params) == (False, {})
    assert [c for c in case.checks if c.ok is not True] == [failing]


def test_empty_case_list_is_a_usage_error(
    register: Register,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    name = register(planted.Honest)
    contract: dict[str, Any] = {"checked": {name: []}, "exempt": {}}
    monkeypatch.setattr(check_scenario, "_contract", lambda: contract)
    with pytest.raises(UsageError) as err:
        check_scenario.check_scenario(name)
    assert err.value.kind is ErrorKind.USAGE
    assert err.value.message == (
        "planted.honest has no case in tests/fixtures/scenario_contract.json; add a "
        "row, as python tools/new_scenario.py does, or pass --set"
    )
    assert main([name, "--set", "files=3", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["cases"][0]["params"] == {"files": 3}


def test_docs_stale_without_regenerating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(REGISTRY, planted.Honest.name, "support.planted:Honest")
    [docs] = [c for c in run_case("planted.honest", {}).checks if c.id == "docs"]
    assert docs == Check(
        "docs", None, False, "docs/scenarios.md is stale, run python tools/gen_docs.py"
    )


def test_docs_names_the_page_that_stops_gen_docs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(REGISTRY, planted.Honest.name, "support.planted:Honest")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/scenarios.md").write_text("stale\n")
    pages = tmp_path / "src/prism_bench/scenarios/docs"
    pages.mkdir(parents=True)
    (pages / "planted.honest.md").write_text("# planted.honest\n")
    monkeypatch.setattr(check_scenario, "TREE", tmp_path)
    [docs] = [c for c in run_case("planted.honest", {}).checks if c.id == "docs"]
    assert docs == Check(
        "docs",
        None,
        False,
        "docs/scenarios.md is stale, run python tools/gen_docs.py, which first exits "
        "1 because src/prism_bench/scenarios/docs/planted.honest.md needs "
        "`# planted.honest`, then ## What it tests, Why it matters, What it does, "
        "Reading the results, Run it, Related, in order",
    )


def test_contract_case_the_params_reject_names_the_case(
    register: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = register(planted.Honest)
    contract: dict[str, Any] = {"checked": {name: [{"nope": 1}]}, "exempt": {}}
    monkeypatch.setattr(check_scenario, "_contract", lambda: contract)
    with pytest.raises(UsageError) as err:
        check_scenario.check_scenario(name)
    assert err.value.kind is ErrorKind.VALIDATION
    assert err.value.message == (
        "invalid params for planted.honest: nope: Extra inputs are not permitted; "
        "fit case 1 of planted.honest in tests/fixtures/scenario_contract.json to "
        "the params"
    )


@pytest.mark.parametrize(
    ("argv", "code", "expected"),
    [
        pytest.param(["metadata.create"], 0, (True, None, None), id="ok"),
        pytest.param(
            ["planted.phantom", "--set", "files=3"], 1, (False, None, None), id="failed"
        ),
        pytest.param(
            ["fio.job"],
            0,
            (
                True,
                (
                    "window: fio moves the bytes in its own process and the phase "
                    "takes fio's own time, 1000000000 ns, with no call the checker "
                    "logs (measured)"
                ),
                None,
            ),
            id="exempt",
        ),
        pytest.param(["nope.nope"], 2, (None, None, "unknown_scenario"), id="unknown"),
        pytest.param(["planted.honest"], 2, (None, None, "usage"), id="no_row"),
        pytest.param(
            ["planted.honest", "--set", "files=3"],
            0,
            (True, None, None),
            id="no_row_with_set",
        ),
        pytest.param(
            ["metadata.create", "--set", "nope=1"],
            2,
            (None, None, "validation"),
            id="bad_param",
        ),
        pytest.param(
            ["metadata.create", "--set", "ranks=0"],
            2,
            (None, None, "validation"),
            id="bad_ranks",
        ),
        pytest.param(
            ["metadata.list", "--set", "api=fsspec"],
            2,
            (None, None, "usage"),
            id="fsspec_api",
        ),
    ],
)
def test_cli_exit_codes(
    argv: list[str],
    code: int,
    expected: tuple[bool | None, str | None, str | None],
    register: Register,
    capsys: pytest.CaptureFixture[str],
) -> None:
    register(planted.Honest)
    register(planted.Phantom)
    assert main([*argv, "--json"]) == code
    doc = json.loads(capsys.readouterr().out)
    assert (
        doc.get("ok"),
        doc.get("exempt"),
        doc.get("error", {}).get("kind"),
    ) == expected


def test_cli_rejects_fsspec_api(capsys: pytest.CaptureFixture[str]) -> None:
    """The checker logs no fsspec call, so it refuses api=fsspec with one line
    instead of passing checks it could not make."""
    assert main(["metadata.create", "--set", "api=fsspec"]) == 2
    assert capsys.readouterr().err == (
        "check_scenario.py: error: api=fsspec cannot be checked: the checker does not "
        "log fsspec's file calls; check the posix path\n"
    )


def test_cli_set_overlays_first_case(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["metadata.list", "--set", "listings=2", "--json"]) == 0
    [case] = json.loads(capsys.readouterr().out)["cases"]
    assert case["params"] == {"files_per_rank": 5, "listings": 2}


def test_cli_text(register: Register, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([register(planted.Phantom), "--set", "files=3"]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "ok    params     -       1 fields, each with a description",
        "ok    version    -       version 1",
        "ok    docs       -       docs/scenarios.md is current",
        "ok    lifecycle  -       exit 0, status ok",
        "ok    clean      -       storage holds only the target, no open fd",
        "n/a   reads      -       no verify read set",
        "ok    window     write   wall 42 ns = 6 span calls x 7 + 0 gap calls x 29 + 0 ns sleep",
        "ok    gap        write   0 calls between op spans, 0 before the first, 0 after the last",
        "FAIL  bytes      write   record 12288 bytes, moved 0 in op spans",
        "ok    ops        write   3 ops, 0 without a storage call",
        "ok    durability write   0 of 0 ops lack fsync inside the span",
        "n/a   child      write   no child op",
        "n/a   stonewall  -       no duration_s param",
        "FAIL  verify     -       perturbed created f2: exit 0, want exit 4 verify_mismatch",
    ]


# The rule each checked scenario's verify detail names on its first case (measured,
# prototype), and None for a scenario whose ops leave nothing on disk to change.
PERTURBED = {
    "checkpoint.torch_save": "content rank0.pt",
    "coord.append": "content log",
    "coord.claim": "renamed t0000003.r0",
    "coord.lock": "content counter-0",
    "coord.replace": "content f0",
    "coord.visibility": "read n4",
    "data.read": "content f1-s8192.bin",
    "data.write": "content f1-s8192.bin",
    "metadata.create": "created f0000004",
    "metadata.delete": "removed f0000004",
    "metadata.list": "read f0000004",
    "metadata.mkdir": "created d0000004",
    "metadata.mkdir_tree": "created d3",
    "metadata.rename": "renamed f0000004.renamed",
    "metadata.stat": "read f0000004",
    "swarm.board": "content b0",
    "swarm.checkout": None,
    "swarm.eventlog": "content manifest",
    "swarm.state": "content k00000",
    "workflow.copy_tree": "content f00000003",
    "workflow.git_clone": "child f00000003",
    "workflow.python_import": None,
    "workflow.tar": "content archive-1.tar",
}


@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=_marks(n)) for n in sorted(CONTRACT["checked"])]
)
def test_perturbation_rule_per_scenario(name: str) -> None:
    """Each checked scenario's verify detail names its perturbation. The scenarios
    of `GIT_CHILDREN` carry the `integration` marker."""
    assert name in PERTURBED, (
        f"add {name} to PERTURBED with the text after `perturbed` in its verify "
        "detail, as How to add a scenario in AGENTS.md says"
    )
    verdict = run_checked(name, CONTRACT["checked"][name][0])
    [verify] = [c for c in verdict.checks if c.id == "verify"]
    rule = PERTURBED[name]
    assert verify == (
        Check("verify", None, None, "no measured state to perturb")
        if rule is None
        else Check("verify", None, True, f"perturbed {rule}: verify_mismatch")
    )


def test_two_ranks_check_each_rank_on_its_own_clock(register: Register) -> None:
    """On two ranks each rank's window is its own `per_rank` duration on its own
    FakeClock: 3 ops of 4 calls on rank 0 and 6 on rank 1."""
    verdict = run_case(register(Uneven), {"files": 3}, ranks=2)
    assert [c for c in verdict.checks if c.id == "window"] == [
        Check(
            "window",
            "write",
            True,
            "rank 0: wall 84 ns = 12 span calls x 7 + 0 gap calls x 29 + 0 ns sleep",
        ),
        Check(
            "window",
            "write",
            True,
            "rank 1: wall 168 ns = 24 span calls x 7 + 0 gap calls x 29 + 0 ns sleep",
        ),
    ]
    assert verdict.ok, [c for c in verdict.checks if c.ok is not True]


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        pytest.param(
            RankOneRangeLoop,
            Check(
                "stonewall",
                None,
                False,
                "write: ops 1+3, stonewall_ns 1, exhausted_ranks 0, want 1, 1, 0",
            ),
            id="range_loop",
        ),
        pytest.param(
            RankOneEscape,
            Check("clean", None, False, "left ../escaped and 0 open fd"),
            id="escape",
        ),
    ],
)
def test_cheat_on_rank_one_alone_fails_its_check(
    cls: type[planted.Honest], expected: Check, register: Register
) -> None:
    """On two ranks the stonewall and clean checks read every rank, not only rank 0."""
    verdict = run_case(register(cls), {"files": 3}, ranks=2)
    assert [c for c in verdict.checks if c.id == expected.id] == [expected]


def test_every_rank_verifies_after_the_perturbation(
    register: Register, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 0 changes rank 1's last file while every rank waits to verify, so rank 1
    finds the change even when making it takes 0.3 s."""
    perturb = check_scenario._perturb

    def slow(ranks: Sequence[Any], child_phases: frozenset[str]) -> str | None:
        time.sleep(0.3)
        return perturb(ranks, child_phases)

    monkeypatch.setattr(check_scenario, "_perturb", slow)
    verdict = run_case(register(OwnFiles), {"files": 3}, ranks=2)
    assert [c for c in verdict.checks if c.id == "verify"] == [
        Check("verify", None, True, "perturbed content r1f2: verify_mismatch")
    ]


TWICE: dict[tuple[str, str], tuple[object, str]] = {
    ("agent.session", "probes"): ("stat", "probes lists stat twice"),
    ("agent.tools", "herd_classes"): ("view", "herd_classes lists view twice"),
    ("data.read", "file_size"): (4096, "file_size lists 4096 twice"),
    ("data.write", "file_size"): (4096, "file_size lists 4096 twice"),
    ("metadata.stat", "revisit_s"): (0.5, "revisit_s holds 0.5 twice"),
    ("workflow.conda", "modules"): ("json", "modules lists json twice"),
}
"""Each collection param whose items name phases, files, or calls: an item that
it refuses to hold twice, and the message of that refusal."""
SETS = {("selftest.sleep", "require")}
"""The collection params that are a set by type, since a requirement named twice is
one requirement."""


def _collection(annotation: object) -> bool:
    """Return whether a field's annotation is a list, tuple, set, frozenset, or dict,
    alone, in `Annotated`, or in a union such as `X | None`."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _collection(get_args(annotation)[0])
    if origin in (Union, UnionType):
        return any(_collection(arg) for arg in get_args(annotation))
    return origin in (list, tuple, set, frozenset, dict)


def test_every_collection_param_has_a_twice_row() -> None:
    """Every collection param of a registered scenario has a row in `TWICE` or
    `SETS`, so a new one cannot accept an item listed twice unseen."""
    found = {
        (name, field)
        for name in REGISTRY
        for field, info in load_scenario(name).Params.model_fields.items()
        if _collection(info.annotation)
    }
    assert found == set(TWICE) | SETS


@pytest.mark.parametrize(
    ("name", "field", "item", "message"),
    [pytest.param(*key, *row, id=".".join(key)) for key, row in TWICE.items()],
)
def test_every_list_param_refuses_an_item_listed_twice(
    name: str, field: str, item: object, message: str
) -> None:
    required = {"spec": "spec.txt"} if name == "workflow.conda" else {}
    with pytest.raises(ValidationError, match=re.escape(message)):
        load_scenario(name).Params.model_validate({field: [item, item], **required})


def test_durability_none_uses_runner_close() -> None:
    # Two sizes give two phases, and each counts only the closes that follow it.
    params = {**FSYNC_WRITE, "durability": "none", "file_size": [8192, 4096]}
    verdict = run_case("data.write", params)
    assert [c for c in verdict.checks if c.id == "durability"] == [
        Check("durability", "write-8192", True, "runner closed 2 fds after t1"),
        Check("durability", "write-4096", True, "runner closed 2 fds after t1"),
    ]


def test_stonewall_cuts_every_measured_phase() -> None:
    verdict = run_checked("metadata.create", {"files_per_rank": 5})
    assert [c for c in verdict.checks if c.id == "stonewall"] == [
        Check(
            "stonewall",
            None,
            True,
            "every measured phase: ops 1 on each rank that runs ops, stonewall_ns 1, "
            "exhausted_ranks 0",
        )
    ]


LOCKSTEP_FAILS = (
    "3 calls between op spans, 0 lockstep reads allowed, 0 before the first, 0 "
    "after the last"
)


@pytest.mark.parametrize(
    ("cls", "globs", "expected"),
    [
        pytest.param(
            LockstepReader,
            ("f*",),
            Check(
                "gap",
                "write",
                True,
                "0 calls between op spans, 3 lockstep reads allowed, 0 before the "
                "first, 0 after the last",
            ),
            id="reader",
        ),
        pytest.param(
            LockstepReader,
            ("mark",),
            Check("gap", "write", False, LOCKSTEP_FAILS),
            id="unlisted",
        ),
        pytest.param(
            LockstepWriter,
            ("f*",),
            Check("gap", "write", False, LOCKSTEP_FAILS),
            id="writer",
        ),
    ],
)
def test_lockstep_phases_allow_only_reads_between_ops(
    cls: type[planted.Honest],
    globs: tuple[str, ...],
    expected: Check,
    register: Register,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The `reads` of a `LOCKSTEP_PHASES` row let an open without write flags, its
    read, and its close of a path its globs match sit between two op spans, and no
    write."""
    name = register(cls)
    rows = {(name, "write"): smoke.Lockstep({}, globs)}
    monkeypatch.setattr(smoke, "LOCKSTEP_PHASES", rows)
    verdict = run_case(name, {"files": 2})
    assert [c for c in verdict.checks if c.id == "gap"] == [expected]


def test_lockstep_phases_are_review_i4_rounds() -> None:
    """Each scenario of `LOCKSTEP_PHASES` runs lockstep rounds, the fourth kind of
    work that REVIEW.md I4 allows between ops."""
    review = (check_scenario.ROOT / "REVIEW.md").read_text()
    [i4] = [line for line in review.splitlines() if line.startswith("- **I4.**")]
    rounds = i4.partition("The fourth is lockstep rounds.")[2].partition("The fifth")[0]
    named = set(re.findall(r"`([\w.]+)`", rounds))
    assert {name for name, _ in smoke.LOCKSTEP_PHASES} <= named


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        pytest.param(
            planted.NoStonewall,
            Check(
                "stonewall",
                None,
                True,
                "every measured phase but write (no stonewall by design): ops 1 on "
                "each rank that runs ops, stonewall_ns 1, exhausted_ranks 0",
            ),
            id="none",
        ),
        pytest.param(
            planted.CoPhase,
            Check(
                "stonewall",
                None,
                False,
                "write: stonewall_ns 1, but UNSTONEWALLED says it takes none",
            ),
            id="stonewalled",
        ),
    ],
)
def test_unstonewalled_phase_takes_no_stonewall(
    cls: type[planted.Honest],
    expected: Check,
    register: Register,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A phase of `UNSTONEWALLED` passes the stonewall check without a stonewall
    and fails it with one."""
    name = register(cls)
    monkeypatch.setattr(check_scenario, "UNSTONEWALLED", {name: {"write"}})
    verdict = run_case(name, {"files": 3})
    assert [c for c in verdict.checks if c.id == "stonewall"] == [expected]


def test_checks_judge_a_shared_window_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    """One `run_phase` call runs a lead and its co-phases, so the phase checks
    judge their spans and summed bytes and ops as one window, and the stonewall
    rule judges the lead's ops: under a 1 ns stonewall the lead runs one write
    and the co-phase no read."""
    monkeypatch.setitem(REGISTRY, planted.CoPhase.name, "support.planted:CoPhase")
    verdict = run_case(planted.CoPhase.name, {"files": 3})
    assert verdict.phases == (
        PhaseShape(
            "write+read",
            5,
            20480,
            145,
            {"close": 1.0, "fsync": 0.6, "open": 1.0, "read": 0.4, "write": 0.6},
        ),
    )
    checks = verdict.checks
    assert [c for c in checks if c.phase == "write+read" or c.id == "stonewall"] == [
        Check(
            "window",
            "write+read",
            True,
            "wall 145 ns = 18 span calls x 7 + 0 gap calls x 29 + 19 ns sleep",
        ),
        Check(
            "gap",
            "write+read",
            True,
            "0 calls between op spans, 0 before the first, 0 after the last",
        ),
        Check(
            "bytes", "write+read", True, "record 20480 bytes, moved 20480 in op spans"
        ),
        Check("ops", "write+read", True, "5 ops, 0 without a storage call"),
        Check(
            "durability", "write+read", True, "0 of 3 ops lack fsync inside the span"
        ),
        Check("child", "write+read", None, "no child op"),
        Check(
            "stonewall",
            None,
            True,
            "every measured phase but read (window of write): ops 1 on each rank "
            "that runs ops, stonewall_ns 1, exhausted_ranks 0, and at most 1 over "
            "the phases of each window",
        ),
    ]


def test_stonewall_judges_the_ops_of_a_shared_window(register: Register) -> None:
    """A co-phase op that follows the lead's op in the same op index starts after
    a 1 ns stonewall, so the window's phases give the rank a second op. The
    stonewall check counts the ops across both phases and fails."""
    name = register(planted.LateCoPhase)
    verdict = run_case(name, {"files": 3})
    assert [c for c in verdict.checks if c.id == "stonewall"] == [
        Check(
            "stonewall",
            None,
            False,
            "window of write: ops 2 over its 2 phases, want at most 1 on each rank",
        )
    ]


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_scenario_declares_a_version(name: str) -> None:
    # Exempt scenarios reach the version check only through check_scenario's exempt
    # branch, so each registered one is checked here.
    assert check_scenario._version_check(load_scenario(name)).ok


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_scenario_declares_its_workload(name: str) -> None:
    cls = load_scenario(name)
    assert "workload" in vars(cls), f"{name} inherits or lacks `workload`"
    workload = cls.workload
    units = [workload.op_unit, *workload.phase_op_unit.values()]
    assert all(u.startswith("one ") for u in units), (
        "it follows `one op is` in the docs"
    )
    assert set(workload.param_scale) <= set(cls.Params.model_fields)
    # `procs_per_rank` splits a rank's work over its processes and adds none, and
    # the readers of `readers_per_rank` run no op.
    per_rank = {p for p in cls.Params.model_fields if p.endswith("_per_rank")}
    per_rank -= {"procs_per_rank", "readers_per_rank"}
    assert {p: workload.param_scale.get(p) for p in per_rank} == dict.fromkeys(
        per_rank, "per_rank"
    )


def test_dashboard_tables_cover_every_scenario() -> None:
    """The run page puts `selftest.*` under "Other", as `FAMILIES` says. A
    scenario with no `OP_UNITS` row, such as swarm.board, takes `rate_label` for
    every phase, so only a scenario with one needs a `PHASE_OP_UNITS` row for
    each `phase_op_unit` phase."""
    prefixes = tuple(p for _, pre in FAMILIES for p in pre)
    unfiled = [
        n for n in sorted(REGISTRY) if not n.startswith((*prefixes, "selftest."))
    ]
    assert unfiled == [], (
        "add each family to FAMILIES in src/prism_bench/dashboard/run_page.py"
    )
    unitless = [
        (n, phase)
        for n in sorted(REGISTRY.keys() & OP_UNITS.keys())
        for phase in load_scenario(n).workload.phase_op_unit
        if (n, phase) not in PHASE_OP_UNITS
    ]
    assert unitless == [], (
        "add each phase's op rate unit to PHASE_OP_UNITS in "
        "src/prism_bench/dashboard/common.py"
    )


WITHOUT_COPY_FILE_RANGE = """
import os
del os.copy_file_range
import check_scenario
ok = check_scenario.check_scenario("data.write").ok
[case] = check_scenario.check_scenario(
    "workflow.copy_tree", [{"method": "copy_file_range"}]
).cases
lifecycle = next(c.detail for c in case.checks if c.id == "lifecycle")
print(ok, hasattr(check_scenario._OS, "copy_file_range"), lifecycle, sep="|")
"""


@pytest.mark.integration
def test_checker_runs_on_a_python_without_copy_file_range() -> None:
    """CPython has `os.copy_file_range` only where the C library has the call,
    which glibc before 2.27 lacks. Without it the checker still imports and checks a
    scenario that never copies, and its traced `os` lacks the call too, so
    `copy_tree` under `method=copy_file_range` stops on its own requirement and
    not on an AttributeError. The checker runs in a fresh Python, 2.5 to 4 s on
    CI, so this runs with the integration tests."""
    root = Path(__file__).resolve().parents[2]
    path = os.pathsep.join([str(root / "src"), str(root / "tools")])
    done = subprocess.run(
        [sys.executable, "-c", WITHOUT_COPY_FILE_RANGE],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": path},
        check=False,
    )
    assert (done.returncode, done.stderr, done.stdout.strip().split("|")) == (
        0,
        "",
        [
            "True",
            "False",
            (
                "exit 3, status skipped, missing_dependency: copy_file_range is "
                "not in this Python build (os.copy_file_range)"
            ),
        ],
    )
