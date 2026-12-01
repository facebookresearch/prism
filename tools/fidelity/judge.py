# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Judge whether a PRISM scenario does the work of an open agent harness that
replays the same planned turns: call-time ratios by the interleaved-rounds rule of
`prism selfcheck`, the total variation distance between two NFS op mixes, the
per-call storage time against a node-local pair, the `prism.fidelity/v1`
document that holds the rows, and `text_rows`, which words them."""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import pairwise
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer, model_validator

from prism_bench.crosscheck import (
    BAND_VERDICTS,
    BandVerdict,
    Mode,
    band_verdict,
    order_interval,
)
from prism_bench.record import ToolIdentity
from prism_bench.stats import histogram_quantile, nearest_rank
from prism_bench.units import percent_text

RATIO_BAND = Fraction(1, 10)
"""A call-time ratio passes within this of 1, inclusive. Provisional, as
`prism selfcheck`'s band is, until real storage has been measured."""

TVD_BAND = Fraction(15, 100)
"""An op-mix distance passes at or below this. Provisional, as `RATIO_BAND` is."""

AA_TVD_MAX = Fraction(75, 1000)
"""The harness's distance from itself above which an op-mix row is `inconclusive`,
half of `TVD_BAND`, since noise that large could decide the row alone."""

STORAGE_GAP = Fraction(1, 4)
"""A gap between the two executors' per-call storage times above this share of the
harness's opens a recalibration issue."""

STORAGE_FLOOR_NS = 200_000
"""The gap in ns that a storage row's issue also needs, since below it a quarter of
a sub-millisecond storage time is within one NFS round trip."""

STORAGE_MIN_CALLS = 30
"""Pooled calls each side and target needs before a storage gap is computed."""

MIN_ROUND_CALLS = 3
"""Calls of a class each side needs in a round for the round to give a ratio, the
fewest whose median has a middle value."""

MIN_RPCS = 200
"""NFS calls each side of a run needs before its op mix is judged, so that one call
more or less moves a side's mix by a distance below 1/200."""

_HALF = Fraction(1, 2)

OpCounts = Mapping[str, int]
"""NFS op name to calls, without the state ops that `phases[].client` leaves out."""

RowVerdict = Literal["pass", "too_few", "inconclusive", "out_of_band"]
Ratio = Annotated[Fraction, PlainSerializer(float, return_type=float)]
"""An exact ratio, dumped as the nearest float."""


class RoundStat(NamedTuple):
    """One side's `n` calls of one class in one round and their median `p50_ns`,
    None under 2 calls."""

    n: int
    p50_ns: int | None


def round_stat_exact(latencies: Sequence[int]) -> RoundStat:
    """Return the count and nearest-rank median of `latencies`, in ns, the lower
    median of an even count, as every PRISM p50 is. Raises nothing."""
    return RoundStat(len(latencies), nearest_rank(sorted(latencies), _HALF))


def round_stat_counts(counts: Mapping[int, int]) -> RoundStat:
    """Return the count of the latencies that `counts` holds per `log2-linear-32`
    bucket and the midpoint of the bucket that holds their median. A bucket spans
    less than 1/32 of its lowest latency, so the midpoint is within 1/64 of every
    latency in it, and a ratio of two midpoints is within a factor of 65/63 of the
    ratio of the latencies. Raises nothing."""
    bounds = histogram_quantile(counts, _HALF)
    return RoundStat(sum(counts.values()), None if bounds is None else sum(bounds) // 2)


class _Model(BaseModel):
    model_config = ConfigDict(
        frozen=True, extra="forbid", validate_by_name=True, serialize_by_alias=True
    )


class ClassRow(_Model):
    """The call times of every call: each counted round's ratio of PRISM's median
    over the harness's, in round order, their median and `order_interval`, empty or
    None unless every round counts, and the ratio of the pooled medians, None when
    a side has under 2 calls. `reason` says why a `too_few` row was not judged, and
    is None on any other."""

    verdict: RowVerdict
    reason: str | None
    rounds_ok: int
    ratios: list[Ratio]
    median_ratio: Ratio | None
    interval: tuple[Ratio, Ratio] | None
    pooled_ratio: Ratio | None
    prism_n: int
    harness_n: int
    prism_p50_ns: int | None
    harness_p50_ns: int | None

    @model_validator(mode="after")
    def _ratio_or_reason(self) -> ClassRow:
        if (self.median_ratio is None or self.interval is None) and self.reason is None:
            raise ValueError(
                "a class row without median_ratio and interval needs a reason"
            )
        return self


class StorageRow(_Model):
    """Each executor's per-call storage time, its pooled median on the shared target
    less its pooled median on the node-local one, in ns, and the gap between them as
    a share of the harness's. `issue` asks for recalibration. `reason` says why no
    gap was computed, and is None when one was."""

    prism_ns: int | None
    harness_ns: int | None
    gap: Ratio | None
    issue: bool
    reason: str | None

    @model_validator(mode="after")
    def _gap_or_reason(self) -> StorageRow:
        if self.gap is None and self.reason is None:
            raise ValueError("a storage row without a gap needs a reason")
        if self.gap is not None and (self.prism_ns is None or self.harness_ns is None):
            raise ValueError("a storage row with a gap needs prism_ns and harness_ns")
        return self


class TvdRow(_Model):
    """The op mixes of paired whole runs: the distance of each pair, their median, the
    harness's distance from itself, and each side's op counts pooled over the runs.
    `tvd` is None and `tvds` empty on a `too_few` row. `reason` says why a row was
    `too_few` or `inconclusive`, and is None on any other."""

    verdict: RowVerdict
    reason: str | None
    tvd: Ratio | None
    tvds: list[Ratio]
    aa_tvd: Ratio
    prism_ops: dict[str, int]
    harness_ops: dict[str, int]

    @model_validator(mode="after")
    def _tvd_or_reason(self) -> TvdRow:
        if self.tvd is None and self.reason is None:
            raise ValueError("an op-mix row without a tvd needs a reason")
        return self


class ControlRow(_Model):
    """`agent.session` at its defaults, the run `run_id`, against the harness's
    pooled op mix: their distance, and whether the op-mix check told the two
    workloads apart. `reason` says what a `did_not_fail` row means, and is None
    on the other."""

    run_id: str
    verdict: Literal["fails_as_expected", "did_not_fail"]
    reason: str | None
    tvd: Ratio
    session_ops: dict[str, int]


class Harness(_Model):
    """The open agent harness that replayed the turns, by package name and
    version, and the python that ran it."""

    name: str
    version: str
    interpreter: ToolIdentity


class FidelityDocument(_Model):
    """The `prism.fidelity/v1` document: which scenario version and params, of which
    PRISM build `source_digest`, ran against which harness in which `mode`, with the
    tools of `tools_digest` on both sides, at how many agents per node for how many
    steady seconds, on which target and node-local filesystems, the PRISM runs it
    compared, its call times, its storage row, None without a node-local target, its
    op-mix row, None off NFS, the `agent.session` control, None when it did not run, and
    the `document_verdict` of them. `mode` is `compare`, `aa`, where a second harness
    run took PRISM's place, or `control`, where the harness ran each command twice."""

    schema_: Literal["prism.fidelity/v1"] = Field(alias="schema")
    scenario: str
    scenario_version: int
    source_digest: str
    params: dict[str, Any]
    mode: Mode
    harness: Harness
    tools_digest: str
    run_ids: list[str]
    n_agents: int
    duration_s: int
    fs_type: str
    local_fs_type: str | None
    calls: ClassRow
    storage: StorageRow | None
    op_mix: TvdRow | None
    control: ControlRow | None
    verdict: BandVerdict


def class_row(
    prism: Sequence[RoundStat],
    harness: Sequence[RoundStat],
    prism_pooled: RoundStat,
    harness_pooled: RoundStat,
) -> ClassRow:
    """Judge the call times from each side's `RoundStat` of each of the 12
    rounds, in round order, and of the rounds pooled. A round counts when both sides
    hold at least `MIN_ROUND_CALLS` calls. With every round counted the verdict is
    the `band_verdict` of the ratios at `RATIO_BAND`, else `too_few`. Raises
    nothing."""
    ratios: list[Fraction] = []
    for p, h in zip(prism, harness, strict=True):
        if p.n >= MIN_ROUND_CALLS and h.n >= MIN_ROUND_CALLS:
            assert p.p50_ns is not None and h.p50_ns is not None  # 2 calls have one
            ratios.append(Fraction(p.p50_ns, h.p50_ns))
    pooled = None
    if prism_pooled.p50_ns is not None and harness_pooled.p50_ns is not None:
        pooled = Fraction(prism_pooled.p50_ns, harness_pooled.p50_ns)
    rounds_ok = len(ratios)
    if rounds_ok == len(prism):
        verdict: RowVerdict = band_verdict(ratios, RATIO_BAND)
        reason = None
        median: Fraction | None = statistics.median(ratios)
        interval: tuple[Fraction, Fraction] | None = order_interval(ratios)
    else:
        verdict, median, interval, ratios = "too_few", None, None, []
        reason = (
            f"only {rounds_ok} of {len(prism)} rounds had {MIN_ROUND_CALLS} or more "
            "calls on both sides"
        )
    return ClassRow(
        verdict=verdict,
        reason=reason,
        rounds_ok=rounds_ok,
        ratios=ratios,
        median_ratio=median,
        interval=interval,
        pooled_ratio=pooled,
        prism_n=prism_pooled.n,
        harness_n=harness_pooled.n,
        prism_p50_ns=prism_pooled.p50_ns,
        harness_p50_ns=harness_pooled.p50_ns,
    )


def storage_row(
    prism_shared: RoundStat,
    prism_local: RoundStat,
    harness_shared: RoundStat,
    harness_local: RoundStat,
) -> StorageRow:
    """Compare each executor's per-call storage time, from its pooled calls
    on the shared and the node-local target. The node-local pair removes the CPU,
    spawn, and interpreter costs that are not storage. No gap is computed when a
    side holds fewer than `STORAGE_MIN_CALLS` calls or the harness's storage time is
    not above 0. `issue` is true when the gap is above `STORAGE_GAP` and the two
    storage times differ by more than `STORAGE_FLOOR_NS`. Raises nothing."""
    sides = {
        "prism shared": prism_shared,
        "prism local": prism_local,
        "harness shared": harness_shared,
        "harness local": harness_local,
    }
    for name, stat in sides.items():
        if stat.n < STORAGE_MIN_CALLS:
            reason = f"{name} holds {stat.n} calls, fewer than {STORAGE_MIN_CALLS}"
            return StorageRow(
                prism_ns=None,
                harness_ns=None,
                gap=None,
                issue=False,
                reason=reason,
            )
    ps, pl, hs, hl = (stat.p50_ns for stat in sides.values())
    assert ps is not None and pl is not None and hs is not None and hl is not None
    prism_ns, harness_ns = ps - pl, hs - hl
    if harness_ns <= 0:
        return StorageRow(
            prism_ns=prism_ns,
            harness_ns=harness_ns,
            gap=None,
            issue=False,
            reason=f"harness storage time {harness_ns / 1e6:.3f} ms is not above 0",
        )
    delta = abs(prism_ns - harness_ns)
    gap = Fraction(delta, harness_ns)
    return StorageRow(
        prism_ns=prism_ns,
        harness_ns=harness_ns,
        gap=gap,
        issue=gap > STORAGE_GAP and delta > STORAGE_FLOOR_NS,
        reason=None,
    )


def tvd(p: OpCounts, q: OpCounts) -> Fraction:
    """Return the total variation distance between the op mixes `p` and `q`: half
    the sum, over every op either holds, of the difference of the op's shares of
    each side's calls, exact, from 0 to 1. Raises ValueError when a side holds no
    call."""
    total_p, total_q = sum(p.values()), sum(q.values())
    if not total_p or not total_q:
        raise ValueError(f"tvd needs calls on both sides, got {total_p} and {total_q}")
    diffs = (
        abs(Fraction(p.get(op, 0), total_p) - Fraction(q.get(op, 0), total_q))
        for op in p.keys() | q.keys()
    )
    return sum(diffs, Fraction(0)) / 2


def aa_tvd(harness: Sequence[OpCounts]) -> Fraction:
    """Return the median distance between the op mixes of consecutive harness runs,
    the noise floor of the op-mix check. Raises `statistics.StatisticsError` for
    fewer than 2 runs."""
    return statistics.median(tvd(a, b) for a, b in pairwise(harness))


def tvd_row(
    prism: Sequence[OpCounts], harness: Sequence[OpCounts], aa: Fraction
) -> TvdRow:
    """Judge the op mixes of the paired runs `prism` and `harness`, with `aa` the
    harness's distance from itself: `too_few` when a run holds fewer than `MIN_RPCS`
    calls, `inconclusive` when `aa` is above `AA_TVD_MAX`, `pass` when the median
    distance is at most `TVD_BAND`, else `out_of_band`. Raises nothing."""
    reason = None
    for i, (p, h) in enumerate(zip(prism, harness, strict=True)):
        for side, n in (("prism", sum(p.values())), ("harness", sum(h.values()))):
            if n < MIN_RPCS and reason is None:
                reason = f"run {i} has {n} {side} calls, fewer than {MIN_RPCS}"
    verdict: RowVerdict
    tvds: list[Fraction] = []
    median = None
    if reason is not None:
        verdict = "too_few"
    else:
        tvds = [tvd(p, h) for p, h in zip(prism, harness, strict=True)]
        median = statistics.median(tvds)
        if aa > AA_TVD_MAX:
            verdict = "inconclusive"
            reason = f"A/A distance {float(aa):.3f} above {float(AA_TVD_MAX):.3f}"
        else:
            verdict = "pass" if median <= TVD_BAND else "out_of_band"
    return TvdRow(
        verdict=verdict,
        reason=reason,
        tvd=median,
        tvds=tvds,
        aa_tvd=aa,
        prism_ops=_pooled(prism),
        harness_ops=_pooled(harness),
    )


def _pooled(runs: Sequence[OpCounts]) -> dict[str, int]:
    total: Counter[str] = Counter()
    for ops in runs:
        total.update(ops)
    return dict(sorted(total.items()))


def control_row(session: OpCounts, harness: OpCounts, run_id: str) -> ControlRow:
    """Judge `agent.session` at its defaults, the run `run_id`, against the
    harness's pooled op mix: `fails_as_expected` when their distance is above
    `TVD_BAND`, else `did_not_fail`. Raises ValueError as `tvd` does."""
    d = tvd(session, harness)
    failed = d > TVD_BAND
    return ControlRow(
        run_id=run_id,
        verdict="fails_as_expected" if failed else "did_not_fail",
        reason=None
        if failed
        else (
            "the op-mix check did not fail agent.session, so it cannot tell "
            "workloads apart here"
        ),
        tvd=d,
        session_ops=dict(sorted(session.items())),
    )


def document_verdict(
    calls: ClassRow, op_mix: TvdRow | None, control: ControlRow | None
) -> BandVerdict:
    """Return the worst verdict of the call-time and op-mix rows. A `too_few` row
    counts as `inconclusive`, since its whole-workload check is then undecided. A
    control that `did_not_fail` makes the verdict at least `inconclusive`. Raises
    nothing."""
    verdicts: list[BandVerdict] = ["pass"]
    for row in (calls, op_mix):
        if row is not None:
            verdicts.append("inconclusive" if row.verdict == "too_few" else row.verdict)
    if control is not None and control.verdict == "did_not_fail":
        verdicts.append("inconclusive")
    return max(verdicts, key=BAND_VERDICTS.index)


def text_rows(doc: FidelityDocument, harness: str) -> list[tuple[str, str, str]]:
    """Return the rows of `doc` in words, each its kind, verdict, and result: the
    call times, the storage row, the op-mix row, then the control, each left out
    without its row. A storage row's verdict is `not_judged` when it has no gap,
    else `issue` when it asks for recalibration and `no_issue` when it does not.
    `harness` names the other side. A row's result gives its numbers, or its
    reason when it has none. Raises nothing."""
    c = doc.calls
    if c.median_ratio is None or c.interval is None:
        assert c.reason is not None  # ClassRow requires one
        result = c.reason
    else:
        median, lo, hi = map(float, (c.median_ratio, *c.interval))
        result = (
            f"PRISM/{harness} {median:.3f}, interval {lo:.3f} to {hi:.3f}, band "
            f"{float(1 - RATIO_BAND):g} to {float(1 + RATIO_BAND):g} (provisional)"
        )
    rows: list[tuple[str, str, str]] = [("ratio", c.verdict, result)]
    if (s := doc.storage) is not None:
        if s.gap is None:
            assert s.reason is not None  # StorageRow requires one
            rows.append(("storage", "not_judged", s.reason))
        else:
            assert s.prism_ns is not None and s.harness_ns is not None  # as StorageRow
            result = (
                f"PRISM {s.prism_ns / 1e6:+.3f} ms vs {harness} "
                f"{s.harness_ns / 1e6:+.3f} ms per call, gap {percent_text(s.gap)}"
            )
            rows.append(("storage", "issue" if s.issue else "no_issue", result))
    if (t := doc.op_mix) is not None:
        if t.tvd is None:
            assert t.reason is not None  # TvdRow requires one
            result = t.reason
        else:
            result = (
                f"distance {float(t.tvd):.3f}, A/A {float(t.aa_tvd):.3f}, "
                f"band {float(TVD_BAND):g} (provisional)"
            )
        rows.append(("op_mix", t.verdict, result))
    if (control := doc.control) is not None:
        result = f"distance {float(control.tvd):.3f}, must be above {float(TVD_BAND):g}"
        rows.append(("control", control.verdict, result))
    return rows
