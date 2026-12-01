# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Time `reduce_phase` on seeded log-uniform latencies split over simulated ranks and
print one JSON object.

Usage: `python tools/bench_reduce.py --samples N --ranks R --repeat K
[--hist-samples M] [--compare-exact] [--emit-samples FILE] [--seed S]`.
`--hist-samples` also times the merge of R histograms holding M samples in all.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from array import array
from collections.abc import Sequence
from fractions import Fraction

from prism_bench.measure import RankPhase, SpanKind
from prism_bench.stats import LogHistogram, PhaseResult, nearest_rank, reduce_phase

PERCENTILES = {
    "p50_ns": Fraction(1, 2),
    "p90_ns": Fraction(9, 10),
    "p99_ns": Fraction(99, 100),
    "p999_ns": Fraction(999, 1000),
}


def _phase(rank: int, latencies: array[int] | LogHistogram, n: int) -> RankPhase:
    return RankPhase(
        rank=rank,
        name="bench",
        kind=SpanKind.MEASURED,
        t0_ns=0,
        t1_ns=10**9,
        bytes=0,
        ops=n,
        latencies_ns=latencies,
    )


def _median_ms(ranks: list[RankPhase], repeat: int) -> tuple[float, PhaseResult]:
    times = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        result = reduce_phase(ranks, skew_bound_ns=0)
        times.append(time.perf_counter_ns() - start)
    return statistics.median(times) / 1e6, result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--hist-samples", type=int)
    parser.add_argument("--compare-exact", action="store_true")
    parser.add_argument("--emit-samples")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if min(args.samples, args.ranks, args.repeat) < 1:
        parser.error("--samples, --ranks, and --repeat must be at least 1")

    rng = random.Random(args.seed)

    def log_uniform() -> int:
        return round(10 ** rng.uniform(3, 9))

    samples = [log_uniform() for _ in range(args.samples)]
    if args.emit_samples:
        with open(args.emit_samples, "w") as f:
            json.dump(samples, f)
    chunks = [array("q", samples[r :: args.ranks]) for r in range(args.ranks)]
    ranks = [_phase(r, chunk, len(chunk)) for r, chunk in enumerate(chunks)]
    exact_ms, result = _median_ms(ranks, args.repeat)
    doc: dict[str, object] = {
        "samples": args.samples,
        "ranks": args.ranks,
        "method": result.latency.method,
        "relative_error": result.latency.relative_error,
        "exact_ms_median": exact_ms,
    }
    if args.compare_exact:
        samples.sort()
        errors = []
        for field, p in PERCENTILES.items():
            exact = nearest_rank(samples, p)
            got = getattr(result.latency, field)
            if exact is not None and got is not None:
                errors.append(abs(got - exact) / exact)
        doc["max_rel_err_vs_exact"] = max(errors, default=0.0)
    if args.hist_samples:
        # One histogram stands in for every rank, so the merge sees M samples
        # without building R histograms.
        hist = LogHistogram()
        for _ in range(args.hist_samples // args.ranks):
            hist.add(log_uniform())
        hist_ranks = [_phase(r, hist, hist.count) for r in range(args.ranks)]
        hist_ms, hist_result = _median_ms(hist_ranks, args.repeat)
        doc["hist_samples"] = hist_result.latency.n
        doc["hist_ms_median"] = hist_ms
    print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
