# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism selfcheck`, which runs `data.write` and `data.read` beside fio and dd on one
target in rounds where PRISM and fio run back to back, and reports how far the median
of PRISM's per-round throughput ratio to each tool is from 1, so a user can trust
PRISM's numbers on a filesystem before qualifying it. A check whose ratios to fio
spread across the band is inconclusive rather than out of band. Each sample keeps its
start, duration, and NFS client counters as evidence of when and where the rates
moved."""

from __future__ import annotations

import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any, Literal

from prism_bench.crosscheck import (
    BAND_VERDICTS,
    BandVerdict,
    band_verdict,
    order_interval,
)
from prism_bench.dist.comm import LocalComm
from prism_bench.errors import (
    ErrorKind,
    IoError,
    PrismError,
    RequirementMissing,
    ScenarioError,
    VerdictError,
    require_utf8,
)
from prism_bench.hostfiles import host_listing
from prism_bench.record import ClientCounters, WritebackError
from prism_bench.runner import check_requirements, run_job
from prism_bench.scenarios.fio import (
    creates_on_open,
    fio_bytes,
    fio_choice,
    fio_flag,
    fio_rw,
    io_mode,
    read_job,
)
from prism_bench.storage.cache import IoMode, fadvise_dontneed
from prism_bench.storage.clientstats import counters_delta, read_mountstats
from prism_bench.storage.faults import (
    Fault,
    classify,
    raise_faults,
    refusal_or_fault,
    rmtree_failure,
)
from prism_bench.storage.posix import (
    MOUNTINFO,
    free_bytes,
    mount_entry,
    require_mountinfo,
)

SELFCHECK_TOLERANCE = Fraction(1, 10)
"""The largest relative difference from fio at which a check passes. Provisional: it
comes from loop-mount measurements, and real storage may need more."""

Tool = Literal["prism", "fio", "dd"]
Order = tuple[Tool, Tool, Tool]
Creation = Literal[
    "in the timed write",
    "before the timed write",
    "before the timed write, truncated at open",
    "created empty before the timed write",
    "preallocated before the timed write",
    "before the read",
]

ORDERS: tuple[Order, ...] = (
    ("prism", "fio", "dd"),
    ("fio", "prism", "dd"),
    ("dd", "prism", "fio"),
    ("dd", "fio", "prism"),
)
"""The tool order of round `i` is `ORDERS[i % 4]`. PRISM and fio are always adjacent,
so a slowdown of a few seconds hits both, and each runs before the other in half
the rounds, so neither pays the first position's cost alone."""

ROUNDS = 12
"""How many rounds run. Each round writes one file per tool in its order, reads
them in the same order, and deletes them."""

_TOOLS: tuple[Tool, ...] = ("prism", "fio", "dd")

_MIB = 2**20
_FIO_JOBS = Path(__file__).resolve().parent / "fio_jobs"
_SIZE_VAR = "PRISM_SELFCHECK_FILE_SIZE"
# How the run record writes a time (record._UtcTime).
_RECORD_TIME = "%Y-%m-%dT%H:%M:%S.%f%z"
# One rank, whatever launcher started this process.
_ONE_RANK = {"PRISM_RANK": "0", "PRISM_WORLD_SIZE": "1"}


def file_size(free: int) -> int:
    """Return the size of each selfcheck file on a target with `free` bytes free: an
    eighth of them, at most 1 GiB, rounded down to a whole MiB. The 3 files a round
    holds at once take at most 3/8 of `free`."""
    return min(2**30, free // 8) // _MIB * _MIB


def _rel_diff(ratios: Sequence[Fraction]) -> Fraction:
    return abs(statistics.median(ratios) - 1)


def _ms(ns: float | None) -> float | None:
    return None if ns is None else ns / 10**6


@dataclass(frozen=True)
class Sample:
    """One tool's run in one direction: its throughput `bps` in bytes per second, its
    start in seconds since the selfcheck began, its duration in ns, the NFS client
    counters of its `data` op class, None off NFS, and `writeback`, the
    `writeback_errors` of the record of a run that PRISM made, empty for dd. Only
    `bps` gates."""

    bps: float
    t_start_s: float
    wall_ns: int
    client: ClientCounters | None
    writeback: tuple[WritebackError, ...] = ()

    def client_json(self) -> dict[str, float | int | None] | None:
        """Return `client` per data op in ms, None off NFS. `gap_ms_per_op` is
        `(wall - ops * exe_mean) / ops`, the time per op outside any request when the
        client sends one at a time, since the execute time spans a request from
        queueing to its reply (net/sunrpc/stats.c, rpc_count_iostats_metrics). The
        means and the gap are None at 0 ops."""
        c = self.client
        if c is None:
            return None
        gap = None
        if c.rpc_ops and c.exe_mean_ns is not None:
            gap = _ms((self.wall_ns - c.rpc_ops * c.exe_mean_ns) / c.rpc_ops)
        return {
            "rtt_ms_per_op": _ms(c.rtt_mean_ns),
            "queue_ms_per_op": _ms(c.queue_mean_ns),
            "gap_ms_per_op": gap,
            "ops": c.rpc_ops,
            "retrans": c.rpc_retrans,
        }


@dataclass(frozen=True)
class Shape:
    """The work around the bytes that one tool's sample does, which a rate comparison
    must hold equal: where the file is created, how IO meets the client page cache,
    the durability action, the CPU work that fills write buffers, the files and ranks,
    and the requests that move the bytes. A write `before the timed write` goes over
    the bytes of a file that already holds them, in place, and one `truncated at
    open` first cuts that file to 0 bytes. One `created empty` extends a file of 0
    bytes, and one `preallocated` writes into blocks allocated before it. PRISM's
    `data.write` under `dataset_dir` declares a file that holds its bytes, so its
    shape holds only for a dataset whose manifest counts every file."""

    creation: Creation
    cache: Literal["bypassed with O_DIRECT", "through the page cache"]
    durability: Literal["fsync before close", "none"]
    buffer: Literal["filled before timing", "filled per write", "none"]
    placement: str
    population: str

    def differs(self, other: Shape) -> list[str]:
        """The names of the fields in which `other` differs from this shape."""
        return [
            f.name
            for f in fields(self)
            if getattr(self, f.name) != getattr(other, f.name)
        ]


@dataclass(frozen=True)
class Check:
    """One direction, `write` or `read`, on files of `file_size` bytes: the tool
    order of each round, each tool's sample in each round, in round order, and the
    shape each tool declared before it ran."""

    name: Literal["write", "read"]
    file_size: int
    order: tuple[Order, ...]
    samples: Mapping[Tool, tuple[Sample, ...]]
    shapes: Mapping[Tool, Shape]

    def _median_bps(self, tool: Tool) -> float:
        return statistics.median(s.bps for s in self.samples[tool])

    @property
    def prism_bps(self) -> float:
        """The median rate of PRISM's samples, for display only."""
        return self._median_bps("prism")

    @property
    def fio_bps(self) -> float:
        """The median rate of fio's samples, for display only."""
        return self._median_bps("fio")

    @property
    def dd_bps(self) -> float:
        """The median rate of dd's samples, for display only."""
        return self._median_bps("dd")

    def ratios(self, tool: Literal["fio", "dd"]) -> list[Fraction]:
        """PRISM's rate over `tool`'s in each round, exact, in round order."""
        return [
            Fraction(p.bps) / Fraction(t.bps)
            for p, t in zip(self.samples["prism"], self.samples[tool], strict=True)
        ]

    @property
    def rel_diff_fio(self) -> Fraction:
        """`abs(median(ratios("fio")) - 1)`, exact."""
        return _rel_diff(self.ratios("fio"))

    @property
    def rel_diff_dd(self) -> Fraction:
        """`abs(median(ratios("dd")) - 1)`, exact. Reported, never gating."""
        return _rel_diff(self.ratios("dd"))

    @property
    def passed(self) -> bool:
        """Whether `verdict` is `pass`, so the median of the ratios to fio lies in
        the band of `SELFCHECK_TOLERANCE` around 1, each edge read within a relative
        1e-9 of it. A PRISM rate exactly 1.1 times fio's in bytes and ns passes,
        though the floats of the two rates put the ratio a few ulps over. dd does
        not gate, because its single-stream synchronous pattern is not like-for-like
        with the scenario under test."""
        return self.verdict == "pass"

    @property
    def interval(self) -> tuple[Fraction, Fraction]:
        """The `order_interval` of the 12 ratios to fio, their 3rd and 10th smallest,
        which holds the median of the distribution they come from with probability
        0.961 when rounds are independent."""
        return order_interval(self.ratios("fio"))

    @property
    def verdict(self) -> BandVerdict:
        """The `band_verdict` of the ratios to fio at `SELFCHECK_TOLERANCE`: `pass`
        when the median ratio lies in the band, `out_of_band` when `interval` lies
        wholly outside it, and `inconclusive` when it overlaps the band but the
        median ratio is outside it."""
        return band_verdict(self.ratios("fio"), SELFCHECK_TOLERANCE)

    @property
    def writeback(self) -> list[tuple[Tool, int, WritebackError]]:
        """Each entry of the `writeback_errors` of the records of the check's
        samples, with the tool and round of its sample, in round order and each
        round's tool order."""
        return [
            (tool, i, e)
            for i, order in enumerate(self.order)
            for tool in order
            for e in self.samples[tool][i].writeback
        ]

    def to_json(self) -> dict[str, Any]:
        """Return the check as one row of the report's `checks`. `shapes` holds each
        tool's `Shape`, and `shape_differs` the fields in which fio's and dd's differ
        from PRISM's. `sample_detail` holds one entry per sample in run order, and
        `rtt_range_ms`, present when any sample has an NFS round trip time, its least
        and greatest per op. `writeback_errors` holds `writeback`, each entry with
        its `tool`, `round`, `stage`, `errno`, and `path`."""
        timeline = [
            (i, tool, self.samples[tool][i])
            for i, order in enumerate(self.order)
            for tool in order
        ]
        rtts = [
            s.client.rtt_mean_ns / 10**6
            for _, _, s in timeline
            if s.client is not None and s.client.rtt_mean_ns is not None
        ]
        row: dict[str, Any] = {
            "name": self.name,
            "file_size": self.file_size,
            "prism_bps": self.prism_bps,
            "fio_bps": self.fio_bps,
            "dd_bps": self.dd_bps,
            "rel_diff_fio": float(self.rel_diff_fio),
            "rel_diff_dd": float(self.rel_diff_dd),
            "pass": self.passed,
            "interval": [float(r) for r in self.interval],
            "verdict": self.verdict,
            "order": [list(order) for order in self.order],
            "ratios": {
                tool: [float(r) for r in self.ratios(tool)] for tool in ("fio", "dd")
            },
            "samples": {tool: [s.bps for s in self.samples[tool]] for tool in _TOOLS},
            "shapes": {tool: asdict(self.shapes[tool]) for tool in _TOOLS},
            "shape_differs": {
                tool: self.shapes["prism"].differs(self.shapes[tool])
                for tool in ("fio", "dd")
            },
            "sample_detail": [
                {
                    "tool": tool,
                    "round": i,
                    "t_start_s": s.t_start_s,
                    "seconds": s.wall_ns / 10**9,
                    "bps": s.bps,
                    "client": s.client_json(),
                }
                for i, tool, s in timeline
            ],
            "writeback_errors": [
                {
                    "tool": tool,
                    "round": i,
                    "stage": e.stage,
                    "errno": e.errno,
                    "path": e.path,
                }
                for tool, i, e in self.writeback
            ],
        }
        if rtts:
            row["rtt_range_ms"] = [min(rtts), max(rtts)]
        return row


@dataclass(frozen=True)
class SelfcheckReport:
    """The checks of one selfcheck on `target`, each tool having written one file of
    `file_size` bytes in each of `ROUNDS` rounds."""

    target: str
    file_size: int
    checks: tuple[Check, Check]

    @property
    def verdict(self) -> BandVerdict:
        """The worst verdict of the checks, in the order of `BAND_VERDICTS`."""
        return max((c.verdict for c in self.checks), key=BAND_VERDICTS.index)

    def to_json(self) -> dict[str, Any]:
        """Return the document `prism selfcheck --json` prints on a pass."""
        return {
            "target": self.target,
            "file_size": self.file_size,
            "rounds": ROUNDS,
            "tolerance": float(SELFCHECK_TOLERANCE),
            "provisional": True,
            "checks": [c.to_json() for c in self.checks],
            "verdict": self.verdict,
        }

    def require_pass(self) -> None:
        """Return when the verdict is `pass`. Else raise `VerdictError` (exit 5)
        whose `details` holds every check row as in `to_json`. On `out_of_band` its
        kind is `selfcheck_out_of_band` and its message names each failing check with
        its `rel_diff_fio` and `rel_diff_dd`. On `inconclusive` its kind is
        `selfcheck_inconclusive` and its message names each inconclusive check with
        its median ratio to fio, its `interval`, and the band."""
        verdict = self.verdict
        if verdict == "pass":
            return
        tol = float(SELFCHECK_TOLERANCE)
        if verdict == "out_of_band":
            kind = ErrorKind.SELFCHECK_OUT_OF_BAND
            failing = "; ".join(
                f"{c.name} rel_diff_fio={float(c.rel_diff_fio)} "
                f"rel_diff_dd={float(c.rel_diff_dd)}"
                for c in self.checks
                if not c.passed
            )
            message = f"{failing}, rel_diff_fio above the provisional band of {tol}"
        else:
            kind = ErrorKind.SELFCHECK_INCONCLUSIVE
            reasons = []
            for c in self.checks:
                if c.verdict == "inconclusive":
                    ratio = float(statistics.median(c.ratios("fio")))
                    lo, hi = map(float, c.interval)
                    reasons.append(
                        f"{c.name} PRISM/fio ratio {ratio:.4f}, "
                        f"interval {lo:.4f} to {hi:.4f}"
                    )
            message = (
                f"{'; '.join(reasons)}: the median ratio is outside the provisional "
                f"band of {1 - tol:g} to {1 + tol:g} and the interval crosses it, so "
                "the ratios spread too widely to decide"
            )
        raise VerdictError(kind, message, details=[c.to_json() for c in self.checks])


def _remove_workdir(
    target: Path, workdir: Path, earlier: BaseException | None = None
) -> None:
    """Remove the work directory or report the removal error in the words of
    `faults.refusal_or_fault`, followed by `, remove <workdir> by hand`.

    Keep the earlier failure's kind because it ended the run and names the cause,
    while `probe_direct` uses `storage_failed` to report `io_error` because the
    probe checks the delete itself.
    """
    failure = rmtree_failure(workdir)
    if failure is None:
        return
    err, syscall, at = failure
    failed = refusal_or_fault(err, syscall, at, target, "delete", left=workdir)
    if earlier is None:
        raise failed from err
    if isinstance(earlier, PrismError):
        vars(earlier).setdefault("__notes__", []).append(failed.message)
    else:
        sys.stderr.write(f"prism: warning: {failed.message}\n")


def run_selfcheck(target: Path) -> SelfcheckReport:
    """Measure direct write and cold direct read throughput on the directory `target`
    with PRISM, fio, and dd, and return the report, whatever its verdict.

    Round `i` of `ROUNDS` writes one file of `file_size(free_bytes(target))` bytes
    per tool in 1 MiB blocks, in the order `ORDERS[i % 4]`, then reads each tool's
    file back with that tool in the same order, then deletes the round's files, so
    the target never holds more than 3 of them. PRISM runs on one rank and writes
    from a two-block payload pool (`pool_bytes`), and its read reads the file its
    write kept. All of it happens in a new `target/prism-selfcheck-*` directory.
    Selfcheck tries to remove it on exit. Each sample's `t_start_s` counts from
    just before the first round.

    Raises `UsageError` (kind `validation`, exit 2) for a `target` that is not
    valid UTF-8, which no record can hold.
    Raises `RequirementMissing` (kind `missing_dependency`, exit 3) off Linux,
    without readable `/proc/self/mountinfo`, or without fio or dd on `PATH`.
    Raises `UnmatchedShapes` (exit 70) when PRISM's and fio's shapes differ.
    These checks run before selfcheck creates any files.
    A failed PRISM or fio run raises `PrismError` with that run's kind.
    A nonzero dd exit raises `ScenarioError` (kind `scenario_error`, exit 4).
    A failed work directory create raises `IoError` (kind `io_error`, exit 4).
    A failed `statvfs` raises `IoError` naming the target and errno.
    A failed round or tool directory create raises `IoError` naming the path and errno.
    A failure dropping dd's read cache also raises `IoError`.
    A failed round or work directory removal raises `IoError`. The work directory
    create and the removals say `target <target> denies create: <errno name>` or
    `target <target> denies delete: <errno name>` for an errno of `faults.REFUSALS`,
    and `<syscall> of <path> raised <errno name>` for any other.
    If the work directory stays, the message asks for its removal by hand.
    If a different failure stopped the run, selfcheck keeps it and reports the
    leftover directory in a `PrismError` note or a `prism: warning:` line on stderr.

    An EMFILE or ENFILE at the statvfs, a directory create, or a directory removal
    raises the client limit `ScenarioError` (kind `scenario_error`, exit 4) in place
    of the `IoError` above.
    """
    require_utf8(str(target), ("target",))
    require_mountinfo("selfcheck")
    check_requirements({"fio"}, str(target), LocalComm())
    if shutil.which("dd") is None:
        raise RequirementMissing(
            "requirement dd is not met: install dd and put it on PATH"
        )
    try:
        size = file_size(free_bytes(str(target)))
    except OSError as err:
        raise IoError(classify(err, "statvfs", target).text) from err
    shapes = declared_shapes(size)
    order = tuple(ORDERS[i % len(ORDERS)] for i in range(ROUNDS))
    try:
        workdir = Path(tempfile.mkdtemp(prefix="prism-selfcheck-", dir=target))
    except OSError as err:
        raise refusal_or_fault(
            err,
            "mkdir",
            err.filename or target,
            target,
            "create",
        ) from err

    writes: dict[Tool, list[Sample]] = {tool: [] for tool in _TOOLS}
    reads: dict[Tool, list[Sample]] = {tool: [] for tool in _TOOLS}
    round_delete_error = None
    try:
        began = time.time()
        for i, tools in enumerate(order):
            rounddir = workdir / f"round-{i}"
            for tool in tools:
                tooldir = rounddir / tool
                try:
                    tooldir.mkdir(parents=True)
                except OSError as err:
                    raise IoError(
                        classify(err, "mkdir", err.filename or tooldir).text
                    ) from err
            for tool in tools:
                writes[tool].append(_WRITE[tool](rounddir / tool, size, began))
            for tool in tools:
                reads[tool].append(_READ[tool](rounddir / tool, size, began))
            if (round_delete_error := rmtree_failure(rounddir)) is not None:
                break
    except BaseException as err:
        _remove_workdir(target, workdir, err)
        raise
    _remove_workdir(target, workdir)
    if round_delete_error is not None:
        delete_err, syscall, at = round_delete_error
        raise refusal_or_fault(
            delete_err, syscall, at, target, "delete"
        ) from delete_err
    write = Check(
        "write", size, order, {t: tuple(s) for t, s in writes.items()}, shapes["write"]
    )
    read = Check(
        "read", size, order, {t: tuple(s) for t, s in reads.items()}, shapes["read"]
    )
    return SelfcheckReport(str(target), size, (write, read))


class UnmatchedShapes(Exception):
    """PRISM's and fio's declared shapes differ, so their rates would not compare
    like for like. The jobs and params that selfcheck runs are fixed, so this is a
    bug in them."""


def declared_shapes(size: int) -> dict[str, dict[Tool, Shape]]:
    """Return the shape of each tool's sample in each direction, read from the params,
    fio job files, and dd operands that `run_selfcheck` runs on files of `size` bytes.
    Raises `UnmatchedShapes` when PRISM's and fio's differ in a direction. dd's buffer
    work differs, since it reads each block from /dev/zero, which is one reason dd
    does not gate."""
    shapes: dict[str, dict[Tool, Shape]] = {
        "write": {
            "prism": _prism_shape("write", _prism_write_params(size)),
            "fio": _fio_shape("write", "selfcheck-write.fio", size),
            "dd": _dd_shape("write", _DD_WRITE, size),
        },
        "read": {
            "prism": _prism_shape("read", _prism_read_params(size, Path())),
            "fio": _fio_shape("read", "selfcheck-read.fio", size),
            "dd": _dd_shape("read", _DD_READ, size),
        },
    }
    for direction, tools in shapes.items():
        if differs := tools["prism"].differs(tools["fio"]):
            raise UnmatchedShapes(f"{direction}: fio differs from PRISM in {differs}")
    return shapes


def _placement(files: int, ranks: int) -> str:
    return f"{files} file per rank, {ranks} rank, in its own directory"


def _population(size: int, block: int, order: str) -> str:
    return f"{size} bytes in {block}-byte {order} requests"


def _prism_shape(
    direction: Literal["write", "read"], params: Mapping[str, Any]
) -> Shape:
    # data.write opens each file with O_CREAT inside its timed op (data.py), from a
    # payload pool it fills in setup. A dataset_dir is taken to name a dataset that
    # an earlier data.write laid out in full, whose files the op opens with O_TRUNC
    # unless truncate is false. selfcheck runs no data.write with a dataset_dir.
    write = direction == "write"
    creation: Creation
    if not write:
        creation = "before the read"
    elif params.get("dataset_dir") is None:
        creation = "in the timed write"
    elif params.get("truncate", True):
        creation = "before the timed write, truncated at open"
    else:
        creation = "before the timed write"
    return Shape(
        creation=creation,
        cache=(
            "bypassed with O_DIRECT"
            if params["io_mode"] == IoMode.DIRECT.value
            else "through the page cache"
        ),
        durability="fsync before close"
        if params.get("durability") == "fsync"
        else "none",
        buffer="filled before timing" if write else "none",
        placement=_placement(params["files_per_rank"], 1),
        population=_population(
            params["file_size"][0], params["block_size"], "sequential"
        ),
    )


def _fio_shape(direction: Literal["write", "read"], job: str, size: int) -> Shape:
    _, sections = read_job(str(_FIO_JOBS / job))
    (section,) = sections.values()
    options = section.options
    write = direction == "write"
    creation: Creation
    if not write:
        creation = "before the read"
    elif creates_on_open(section):
        creation = "in the timed write"
    elif fio_flag(options.get("overwrite", "0")):
        # With overwrite=1 fio's layout writes the whole file untimed, and its timed
        # write opens it with O_RDWR|O_CREAT and no O_TRUNC (fio 3.27 filesetup.c,
        # extend_file and generic_open_file).
        creation = "before the timed write"
    elif fio_choice(options.get("fallocate", "native")) in ("none", "0"):
        # Without overwrite, fio's layout unlinks the file, creates it with 0 bytes,
        # and writes no data, and its timed run does so again because the file is
        # short (fio 3.27 filesetup.c, extend_file and setup_files), so the timed
        # write extends an empty file. A fallocate other than none preallocates it.
        creation = "created empty before the timed write"
    else:
        creation = "preallocated before the timed write"
    buffer: Literal["filled before timing", "filled per write", "none"] = "none"
    if write:
        refill = fio_flag(options.get("refill_buffers", "0")) not in (None, 0)
        buffer = "filled per write" if refill else "filled before timing"
    numjobs = int(options.get("numjobs", "1"))
    return Shape(
        creation=creation,
        cache=(
            "bypassed with O_DIRECT"
            if io_mode(options) == IoMode.DIRECT
            else "through the page cache"
        ),
        durability=(
            "fsync before close"
            if fio_flag(options.get("fsync_on_close", "0"))
            else "none"
        ),
        buffer=buffer,
        placement=_placement(int(options.get("nrfiles", "1")) * numjobs, 1),
        population=_population(
            size,
            fio_bytes(options.get("bs", "4k")) or 0,
            "random" if fio_rw(options).startswith("rand") else "sequential",
        ),
    )


def _dd_shape(
    direction: Literal["write", "read"], flags: Sequence[str], size: int
) -> Shape:
    # dd opens of= with O_CREAT inside its timed run and reads each block of
    # if=/dev/zero, which zeroes it, before it writes the block (dd(1)).
    write = direction == "write"
    return Shape(
        creation="in the timed write" if write else "before the read",
        cache=(
            "bypassed with O_DIRECT"
            if {"oflag=direct", "iflag=direct"} & set(flags)
            else "through the page cache"
        ),
        durability="fsync before close" if "conv=fsync" in flags else "none",
        buffer="filled per write" if write else "none",
        placement=_placement(1, 1),
        population=_population(size, _MIB, "sequential"),
    )


def _data_counters(entries: Iterable[ClientCounters]) -> ClientCounters | None:
    return next((c for c in entries if c.op_class == "data"), None)


def _run(
    scenario: str, target: Path, params: Mapping[str, Any], began: float
) -> list[Sample]:
    """Run `scenario` on one rank in `target` and return each phase as a sample, in
    phase order, its start in seconds since the epoch time `began`, each with the
    record's `writeback_errors`. A failed run raises `PrismError` with its kind."""
    stdout = io.StringIO()
    with (
        tempfile.TemporaryDirectory(prefix="prism-selfcheck-") as records,
        redirect_stdout(stdout),
    ):
        code = run_job(
            scenario,
            str(target),
            params,
            Path(records),
            environ=_ONE_RANK,
            as_json=True,
        )
    record = json.loads(stdout.getvalue())
    if code != 0:
        error = record["error"]
        raise PrismError(
            ErrorKind(error["kind"]), f"{scenario}: {error['message']}", error["rank"]
        )
    writeback = tuple(map(WritebackError.model_validate, record["writeback_errors"]))
    return [
        Sample(
            phase["throughput_bps"],
            datetime.strptime(phase["started_at"], _RECORD_TIME).timestamp() - began,
            phase["wall_ns"],
            _data_counters(
                ClientCounters.model_validate(c) for c in phase["client"] or []
            ),
            writeback,
        )
        for phase in record["phases"]
    ]


def _prism_params(size: int) -> dict[str, Any]:
    # Two blocks, the smallest pool data.write takes, so PRISM writes from about as
    # little distinct data as fio, which reuses one buffer. The data.write page
    # gives the cost of the default 64 MiB pool. The read needs the same pool to
    # verify the file the write kept. Fixed work, since each fio and dd job moves
    # the file once.
    return {
        "file_size": [size],
        "files_per_rank": 1,
        "block_size": _MIB,
        "pool_bytes": 2 * _MIB,
        "io_mode": "direct",
        "duration_s": None,
    }


def _prism_write_params(size: int) -> dict[str, Any]:
    return {**_prism_params(size), "durability": "fsync", "keep": True}


def _prism_read_params(size: int, dataset: Path) -> dict[str, Any]:
    return {**_prism_params(size), "cache": "cold", "dataset_dir": str(dataset)}


def _prism_write(workdir: Path, size: int, began: float) -> Sample:
    (write,) = _run("data.write", workdir, _prism_write_params(size), began)
    return write


def _prism_read(workdir: Path, size: int, began: float) -> Sample:
    (dataset,) = workdir.glob("prism-data-*")
    (read,) = _run("data.read", workdir, _prism_read_params(size, dataset), began)
    return read


def _fio(job: str, workdir: Path, size: int, began: float) -> Sample:
    # fio expands ${PRISM_SELFCHECK_FILE_SIZE} in the job from the environment it
    # inherits from this process.
    os.environ[_SIZE_VAR] = str(size)
    try:
        (sample,) = _run("fio.job", workdir, {"job": str(_FIO_JOBS / job)}, began)
    finally:
        del os.environ[_SIZE_VAR]
    return sample


_DD_WRITE = ("oflag=direct", "conv=fsync")
_DD_READ = ("iflag=direct",)


def _dd_write(workdir: Path, size: int, began: float) -> Sample:
    path = workdir / "selfcheck-dd"
    operands = ["if=/dev/zero", f"of={path}", "bs=1M", f"count={size // _MIB}"]
    return _time_dd(path, [*operands, *_DD_WRITE], size, began)


def _dd_read(workdir: Path, size: int, began: float) -> Sample:
    path = workdir / "selfcheck-dd"
    dropped, shut = fadvise_dontneed(str(path))
    raise_faults(
        dropped if isinstance(dropped, Fault) else None,
        shut,
        lambda fault: IoError(f"dd read: {fault.text}"),
    )
    operands = [f"if={path}", "of=/dev/null", "bs=1M", *_DD_READ]
    return _time_dd(path, operands, size, began)


def _time_dd(path: Path, operands: list[str], nbytes: int, began: float) -> Sample:
    """Run `dd` with `operands` on the file `path` and return it as a sample that
    moved `nbytes`, its start in seconds since the epoch time `began`, with the NFS
    client counters of the mount holding `path` read before and after. Raises
    `ScenarioError` (kind `scenario_error`, exit 4) when dd exits nonzero."""
    mountinfo = host_listing(MOUNTINFO)
    mount = mount_entry(mountinfo, os.path.realpath(path.parent)).mount_point
    before = read_mountstats(mount)
    t_start_s = time.time() - began
    start = time.perf_counter_ns()
    done = subprocess.run(
        ["dd", *operands],
        capture_output=True,
        text=True,
        errors="backslashreplace",
        check=False,
    )
    if done.returncode != 0:
        last = "".join(done.stderr.strip().splitlines()[-1:])
        raise ScenarioError(
            ErrorKind.SCENARIO_ERROR,
            f"dd {' '.join(operands)} exited {done.returncode}: {last}",
        )
    wall_ns = time.perf_counter_ns() - start
    client = _data_counters(counters_delta(before, read_mountstats(mount), 0, None))
    return Sample(nbytes * 10**9 / wall_ns, t_start_s, wall_ns, client)


_Step = Callable[[Path, int, float], Sample]
# Each tool's write and read of one round's file, in that tool's own directory.
_WRITE: dict[Tool, _Step] = {
    "prism": _prism_write,
    "fio": partial(_fio, "selfcheck-write.fio"),
    "dd": _dd_write,
}
_READ: dict[Tool, _Step] = {
    "prism": _prism_read,
    "fio": partial(_fio, "selfcheck-read.fio"),
    "dd": _dd_read,
}
