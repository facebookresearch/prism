# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Time barriers on the PRISM hub or on a torch gloo group, run in every rank, and
print one JSON line from rank 0.

Usage: `python tools/bench_barrier.py --backend {hub,gloo} [--warmup 20]
[--iters 200]`, under any launcher `RankContext.resolve` reads. Rank 0 prints
`{"backend", "world_size", "iters", "p50_ns", "p99_ns"}` over its own per-call
durations. A `PrismError` prints one JSON error document and exits with its code,
so a missing torch under `--backend gloo` exits 3.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from fractions import Fraction

from prism_bench.dist.comm import connect
from prism_bench.dist.context import RankContext
from prism_bench.errors import EnvUnsupportedError, ErrorKind, PrismError
from prism_bench.stats import nearest_rank


def _gloo(ctx: RankContext) -> tuple[Callable[[], object], Callable[[], None]]:
    try:
        import torch.distributed as dist
        from torch._C._distributed_c10d import HashStore
    except ImportError:
        raise EnvUnsupportedError(
            ErrorKind.MISSING_DEPENDENCY, "--backend gloo needs torch, not installed"
        ) from None
    if ctx.rdzv is None:
        dist.init_process_group("gloo", store=HashStore(), rank=0, world_size=1)
    else:
        host, port = ctx.rdzv
        url_host = f"[{host}]" if ":" in host else host
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://{url_host}:{port}",
            rank=ctx.rank,
            world_size=ctx.world_size,
        )
    return dist.barrier, dist.destroy_process_group


def _timed(barrier: Callable[[], object], warmup: int, iters: int) -> list[int]:
    for _ in range(warmup):
        barrier()
    durations = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        barrier()
        durations.append(time.perf_counter_ns() - t0)
    return sorted(durations)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=["hub", "gloo"], required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args(argv)
    if args.warmup < 0 or args.iters < 1:
        parser.error("--warmup must be at least 0 and --iters at least 1")
    try:
        ctx = RankContext.resolve(os.environ)
        barrier: Callable[[], object]
        if args.backend == "hub":
            comm = connect(ctx)
            barrier, close = comm.barrier, comm.close
        else:
            barrier, close = _gloo(ctx)
        try:
            durations = _timed(barrier, args.warmup, args.iters)
        finally:
            close()
    except PrismError as err:
        error = {"kind": err.kind.value, "message": err.message, "rank": err.rank}
        print(json.dumps({"error": {**error, "details": err.details}}))
        return err.kind.exit_code
    if ctx.rank == 0:
        doc = {
            "backend": args.backend,
            "world_size": ctx.world_size,
            "iters": args.iters,
            "p50_ns": nearest_rank(durations, Fraction(1, 2)),
            "p99_ns": nearest_rank(durations, Fraction(99, 100)),
        }
        print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
