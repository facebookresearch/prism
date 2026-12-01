# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Time real file writes through `Recorder` in local rank processes and print the
reduced phase as one JSON object.

Usage: `python tools/phase_probe.py --target DIR --ops N --size BYTES --ranks R
[--skew-ns S] [--append]`. Each rank writes and fsyncs N files of BYTES named
`r<rank>.<i>` in DIR, overwriting files from earlier runs and leaving them in place.
With `--append` each rank instead appends N records of BYTES to one held fd of
`r<rank>.log`, with no flush, each by one `os.writev` of the parts a `swarm.eventlog`
append writes, a 27-byte header, the payload, and a newline, first in a bare loop and
then each in an empty span. Its `per_rank` row gives the bare loop's time as
`bare_ns`, null without `--append`, for the overhead check of REVIEW.md T7, which
compares the empty span's p50 with the scenario's append p50.
"""

import argparse
import dataclasses
import json
import multiprocessing
import os
import sys
from collections.abc import Sequence
from multiprocessing.connection import Connection, wait
from multiprocessing.synchronize import Barrier

from prism_bench.clock import MonotonicClock
from prism_bench.measure import RankPhase, Recorder, SpanKind
from prism_bench.stats import reduce_phase
from prism_bench.storage.faults import close_named
from prism_bench.storage.posix import closing_on_error
from prism_bench.units import parse_bytes


def _write_file(path: str, payload: bytes) -> int:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    with closing_on_error(fd):
        view = memoryview(payload)
        while view:
            n = os.write(fd, view)
            if n == 0:
                raise OSError(f"zero-length write to {path}")
            view = view[n:]
        os.fsync(fd)
    close_named(fd, path)
    return len(payload)


def _rank_main(
    rank: int, args: argparse.Namespace, barrier: Barrier, out: Connection
) -> None:
    payload = os.urandom(args.size)
    paths = [os.path.join(args.target, f"r{rank}.{i}") for i in range(args.ops)]
    clock = MonotonicClock()
    barrier.wait()
    rec = Recorder(
        clock, rank=rank, name="write", kind=SpanKind.MEASURED, t0_ns=clock.now_ns()
    )
    for path in paths:
        with rec.op(args.size) as op:
            op.set_bytes(_write_file(path, payload))
    phase = rec.finish(clock.now_ns())
    barrier.wait()
    out.send((phase, None))


def _append_main(
    rank: int, args: argparse.Namespace, barrier: Barrier, out: Connection
) -> None:
    # Built before the clock starts, so the spans hold only the writev, while the
    # scenario also cuts its header and payload views inside its span.
    parts: list[memoryview | bytes] = [
        memoryview(bytearray(27)),
        memoryview(os.urandom(args.size - 28)),
        b"\n",
    ]
    path = os.path.join(args.target, f"r{rank}.log")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND, 0o644)
    clock = MonotonicClock()
    barrier.wait()
    t0 = clock.now_ns()
    for _ in range(args.ops):
        os.writev(fd, parts)
    bare_ns = clock.now_ns() - t0
    rec = Recorder(
        clock, rank=rank, name="append", kind=SpanKind.MEASURED, t0_ns=clock.now_ns()
    )
    for _ in range(args.ops):
        with rec.op(args.size):
            os.writev(fd, parts)
    phase = rec.finish(clock.now_ns())
    close_named(fd, path)
    barrier.wait()
    out.send((phase, bare_ns))


def _gather(conns: list[Connection]) -> list[tuple[RankPhase, int | None]]:
    """Receive one phase and bare loop time per rank in whatever order ranks
    finish. Raises `EOFError` when a rank exits without sending."""
    sent = []
    pending = list(conns)
    while pending:
        for conn in wait(pending):
            assert isinstance(conn, Connection)
            sent.append(conn.recv())
            pending.remove(conn)
    return sent


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True)
    parser.add_argument("--ops", type=int, required=True)
    parser.add_argument("--size", type=parse_bytes, required=True)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--skew-ns", type=int, default=0)
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args(argv)
    if args.ops < 1 or args.ranks < 1:
        parser.error("--ops and --ranks must be at least 1")
    if args.append and args.size < 28:
        parser.error("--append needs a --size of at least 28, a header and a newline")

    os.makedirs(args.target, exist_ok=True)
    barrier = multiprocessing.Barrier(args.ranks)
    procs, conns = [], []
    for rank in range(args.ranks):
        recv, send = multiprocessing.Pipe(duplex=False)
        proc = multiprocessing.Process(
            target=_append_main if args.append else _rank_main,
            args=(rank, args, barrier, send),
        )
        proc.start()
        send.close()
        procs.append(proc)
        conns.append(recv)
    try:
        sent = _gather(conns)
    except EOFError:
        for proc in procs:
            proc.terminate()
        print("phase_probe: a rank exited before sending its phase", file=sys.stderr)
        return 1
    finally:
        for proc in procs:
            proc.join()

    result = reduce_phase([p for p, _ in sent], args.skew_ns)
    doc = dataclasses.asdict(result) | {"kind": result.kind.value}
    doc["per_rank"] = [
        {
            "rank": p.rank,
            "duration_ns": p.t1_ns - p.t0_ns,
            "bytes": p.bytes,
            "ops": p.ops,
            "bare_ns": bare_ns,
        }
        for p, bare_ns in sorted(sent, key=lambda s: s[0].rank)
    ]
    print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
