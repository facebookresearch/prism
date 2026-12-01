# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`make_phase` and `make_record` build valid `RunRecord`s from per-rank shares,
`interval_phase` a phase with given 100 ms intervals, `ran_job` makes a record the
run of one job file, and `rewrite_raw` edits a raw side file and its record's digest
of it. `with_facts`, `with_tools`, and `with_capabilities` fill in what the nodes
found. Every phase metric comes from `stats.reduce_phase`, so a test record holds
what a real run with those shares would."""

from __future__ import annotations

import functools
import hashlib
import json
from array import array
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import pytest

from prism_bench.measure import RankPhase, SpanKind
from prism_bench.plan.model import JobSpec
from prism_bench.record import (
    CacheInfo,
    Capabilities,
    Capability,
    CapabilityFact,
    ErrorInfo,
    IntervalRecord,
    NeighborEffect,
    NodeFacts,
    NodeMount,
    Pass,
    PerRankRecord,
    PhaseRecord,
    RanksInfo,
    Role,
    RunRecord,
    SemanticsCheck,
    TargetInfo,
    TimingInfo,
    ToolIdentity,
    ToolInfo,
)
from prism_bench.stats import (
    FIO_TOP_BIN_EDGE_NS,
    SCHEME_BITS,
    PhaseResult,
    bucket_of,
    reduce_phase,
    stonewall_loads,
)
from prism_bench.toolchain import tools_digest

T0 = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
GIT_2_43 = ToolIdentity(name="git", version="git version 2.43.0", sha256="a" * 64)
GIT_2_39 = ToolIdentity(name="git", version="git version 2.39.3", sha256="c" * 64)
_SECOND_NS = 10**9
COLD = CacheInfo(policy="cold", drop_method="fadvise", residency_before_pct=0.0)
WARM = CacheInfo(policy="warm", drop_method="none", residency_before_pct=100.0)
AS_IS = CacheInfo(policy="as-is", drop_method="none", residency_before_pct=40.0)

INVALID_SIDE_FILE_PATHS = [
    pytest.param("", id="empty"),
    pytest.param("a\0b.json", id="nul"),
    pytest.param(".", id="dot"),
    pytest.param("..", id="dotdot"),
    pytest.param("../escape.json", id="parent"),
    pytest.param("x/../y.json", id="nested-parent"),
    pytest.param("/etc/hostname", id="absolute"),
    pytest.param("a/b/c.json", id="three-names"),
    pytest.param("a//b.json", id="empty-middle"),
    pytest.param("a/", id="empty-last"),
    pytest.param("a" * 121, id="long"),
    pytest.param("x.json\n", id="newline"),
    pytest.param("w-fio/r0-seq read.json", id="space"),
    pytest.param(".hidden", id="leading-dot"),
    pytest.param("-x.json", id="leading-hyphen"),
    pytest.param("ré.json", id="non-ascii"),
]

Rank = tuple[int, int, int, int]
"""One rank's share of a phase: `(node, duration_ns, bytes, ops)`."""


def utc_time(s: str) -> datetime:
    """Parse a record's `started_at`, which ends in `Z`; `datetime.fromisoformat`
    takes `Z` only from Python 3.11."""
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def make_phase(
    ranks: Sequence[Rank],
    *,
    first_rank: int = 0,
    start_lag_ns: Sequence[int] | None = None,
    stonewall_ns: int | None = None,
    name: str = "write-1073741824",
    kind: SpanKind = SpanKind.MEASURED,
    started_at: datetime = T0,
    skew_bound_ns: int = 0,
    bytes_per_s: Sequence[int] | None = None,
    role: Role | None = None,
    pass_: Pass | None = None,
    sweep_nodes: list[int] | None = None,
    neighbor_effect: NeighborEffect | None = None,
    server_observed_bytes: int | None = None,
    cache: CacheInfo | None = None,
    without_work: Collection[int] = (),
) -> PhaseRecord:
    """Return the phase that `ranks`, rank `first_rank + i` being `ranks[i]`,
    measure together, rank i with `start_lag_ns[i]` when given.

    Each rank starts at 0 and splits its duration evenly over its ops. Its bytes
    fill its seconds in proportion to their overlap with its duration, as
    `Recorder` credits them, unless `bytes_per_s` gives the phase's per-second
    bytes. With `stonewall_ns`, the phase's `straggler_ratio` and
    `exhausted_ranks` follow the runner's stonewall rule (docs/metrics.md), with
    the ranks in `without_work` as ranks that had no work."""
    lags: Sequence[int | None] = start_lag_ns or [None] * len(ranks)
    per_rank = [
        PerRankRecord(
            rank=first_rank + i,
            duration_ns=d,
            bytes=b,
            ops=o,
            node=node,
            start_lag_ns=lags[i],
        )
        for i, (node, d, b, o) in enumerate(ranks)
    ]
    result = _reduced(
        tuple(ranks),
        first_rank,
        name,
        kind,
        skew_bound_ns,
        None if bytes_per_s is None else tuple(bytes_per_s),
    )
    exhausted = None
    if stonewall_ns is not None:
        exhausted = sum(
            d < stonewall_ns
            for i, (_, d, _, _) in enumerate(ranks)
            if first_rank + i not in without_work
        )
        if result.wall_ns >= stonewall_ns and exhausted < len(ranks):
            straggler = max(stonewall_loads([o for *_, o in ranks]))
            result = replace(result, straggler_ratio=straggler)
    phase = PhaseRecord.from_result(
        result,
        per_rank,
        started_at=started_at,
        start_spread_ns=0,
        cache=cache,
        stonewall_ns=stonewall_ns,
        exhausted_ranks=exhausted,
        sweep_nodes=sweep_nodes,
        role=role,
        pass_=pass_,
    )
    return phase.model_copy(
        update={
            "neighbor_effect": neighbor_effect,
            "server_observed_bytes": server_observed_bytes,
        }
    )


@functools.cache
def _reduced(
    ranks: tuple[Rank, ...],
    first_rank: int,
    name: str,
    kind: SpanKind,
    skew_bound_ns: int,
    bytes_per_s: tuple[int, ...] | None,
) -> PhaseResult:
    """Return `reduce_phase` of the ranks `make_phase` describes. A phase of many
    ops takes most of a second to reduce, and many tests build the same ones."""
    shares = []
    for i, (_, duration_ns, nbytes, ops) in enumerate(ranks):
        seconds: Sequence[int] = ()
        if bytes_per_s is None:
            starts = range(0, duration_ns, _SECOND_NS)
            seconds = [
                nbytes * (min(duration_ns, t + _SECOND_NS) - t) // duration_ns
                for t in starts
            ]
        elif i == 0:
            seconds = bytes_per_s
        op_ns = duration_ns // ops if ops else 0
        shares.append(
            RankPhase(
                rank=first_rank + i,
                name=name,
                kind=kind,
                t0_ns=0,
                t1_ns=duration_ns,
                bytes=nbytes,
                ops=ops,
                latencies_ns=array("q", [op_ns] * ops),
                first_op_offset_ns=0 if ops else None,
                first_op_ns=op_ns if ops else None,
                bytes_per_s=seconds,
            )
        )
    return reduce_phase(shares, skew_bound_ns)


def interval_phase(
    ops: Sequence[int], nbytes: Sequence[int], wall_ns: int, name: str
) -> PhaseRecord:
    """Return the 1-rank phase of `wall_ns` whose 100 ms `intervals` hold `ops` and
    `nbytes`, one entry per interval the wall starts, and whose op latencies split
    `wall_ns` evenly over its ops, as `make_phase` does."""
    phase = make_phase([(0, wall_ns, sum(nbytes), sum(ops))], name=name)
    none: list[int | None] = [None] * len(ops)
    series = IntervalRecord(
        width_ns=_SECOND_NS // 10,
        ops=list(ops),
        bytes=list(nbytes),
        errors={},
        latency_p50_ns=none,
        latency_p99_ns=none,
    )
    return PhaseRecord.model_validate({**phase.model_dump(), "intervals": series})


def make_run_id(scenario: str, key: str, index: int = 0) -> str:
    """Return a deterministic fixture run ID for a key and an index from 0 to 255."""
    suffix = hashlib.blake2s(key.encode(), digest_size=3).hexdigest()
    return f"{scenario}-20260928T120000Z-{suffix}{index:02x}"


def make_record(
    *phases: PhaseRecord,
    scenario: str = "data.write",
    params: dict[str, Any] | None = None,
    job_id: str | None = None,
    run_id: str | None = None,
    started_at: datetime = T0,
    path: str = "/mnt/fixture",
    fs_type: str = "ext4",
    status: Literal["ok", "failed", "skipped"] = "ok",
    error: ErrorInfo | None = None,
    semantics: Sequence[SemanticsCheck] = (),
    io_mode: Literal["buffered", "direct"] | None = None,
    durability: Literal["fsync", "close", "none"] | None = None,
    facts: bool = True,
) -> RunRecord:
    """Return the record of one run of `scenario` on `path` that measured `phases`.

    Its ranks are every rank of `phases`, on hosts `h0` up, and it finishes the
    phases' summed wall after `started_at`. `run_id` defaults to the
    `new_run_id` form with the suffix `00000000`, so two records of one scenario
    need distinct start seconds or an explicit `run_id`. With `facts` it holds
    `with_facts`'s complete client facts, so two such records compare as the same
    client, and without them `node_facts` is null. Each node's wall clock is
    the record's clock, `timing.node_clock_ns` 0 to 0."""
    world = {r.rank: r.node for p in phases for r in p.per_rank}
    num_nodes = len(set(world.values()))
    wall_us = sum(p.wall_ns for p in phases) // 1000
    record = RunRecord(
        schema_version="prism.record/v1",
        run_id=run_id or f"{scenario}-{started_at:%Y%m%dT%H%M%SZ}-00000000",
        job_id=job_id,
        scenario=scenario,
        params={} if params is None else params,
        status=status,
        error=error,
        started_at=started_at,
        finished_at=started_at + timedelta(microseconds=wall_us),
        tool=ToolInfo(
            version="0.1.0", python="python", platform="Linux", torch_version=None
        ),
        ranks=RanksInfo(
            world_size=len(world),
            num_nodes=num_nodes,
            ranks_per_node=len(world) // num_nodes,
            launcher="local",
            nodes=[f"h{n}" for n in range(num_nodes)],
            node_hosts=[f"h{n}" for n in range(num_nodes)],
        ),
        target=TargetInfo(
            path_template=path,
            path=path,
            fs_type=fs_type,
            block_size=4096,
            direct_io_supported=True,
            mount_source="/dev/loop0",
            mount_options={"rw": ""},
        ),
        timing=TimingInfo(
            clock="perf_counter_ns",
            barrier_spread_ns=0,
            rtt_p99_ns=0,
            skew_bound_ns=max(p.skew_bound_ns for p in phases),
            node_clock_ns=[(0, 0)] * num_nodes,
        ),
        durability=durability,
        io_mode=io_mode,
        data_pattern=None,
        phases=list(phases),
        semantics=list(semantics),
    )
    return with_facts(record) if facts else record


def fio_top_bin_doc(
    *, scenario: str = "fio.job", version: int | None = 7, top_bin: bool = True
) -> dict[str, Any]:
    """A mixed fio record with a top-bin read and a write below it."""
    path = Path(__file__).parents[1] / "fixtures" / "records" / "fio-mixed.json"
    doc: dict[str, Any] = json.loads(path.read_text())
    doc.update(scenario=scenario, scenario_version=version, job_id=None)
    if top_bin:
        phase = doc["phases"][0]
        for latency in (phase["latency"], phase["directions"]["read"]["latency"]):
            latency.update(
                max_ns=75_000_000_000,
                mean_ns=41_000_000_000.0,
                p50_ns=17_112_760_320,
                p90_ns=17_112_760_320,
                p99_ns=17_112_760_320,
                p999_ns=17_112_760_320,
                relative_error=0.015625,
            )
    return doc


def fio_open_cdf_repeats(
    *, open_p50: bool = False, sparse_tail: bool = False, closed_repeats: int = 0
) -> list[RunRecord]:
    """Three repeats of one fio phase with 20 of 1,000 ops in bucket 959,
    620 for open p50, or 8 after two singleton buckets for a sparse tail.
    The first `closed_repeats` repeats have no ops in bucket 959."""
    edge = FIO_TOP_BIN_EDGE_NS
    counts = {
        bucket_of(1_024_000, SCHEME_BITS): 300 if open_p50 else 900,
        bucket_of(4_096_000, SCHEME_BITS): 80,
        959: 620 if open_p50 else 20,
    }
    if sparse_tail:
        counts = {
            bucket_of(1_024_000, SCHEME_BITS): 990,
            bucket_of(2_048_000, SCHEME_BITS): 1,
            bucket_of(3_072_000, SCHEME_BITS): 1,
            959: 8,
        }
    records = []
    for i in range(3):
        doc = fio_top_bin_doc(version=9)
        doc["run_id"] = f"fio.job-20260928T120000Z-{i:08x}"
        phase = doc["phases"][0]
        phase["directions"] = None
        phase["ops"] = 1000
        phase["per_rank"][0]["ops"] = 1000
        phase["latency"].update(
            n=1000,
            p50_ns=edge if open_p50 else 1_024_000,
            p90_ns=edge if open_p50 else 4_096_000,
            p99_ns=edge,
            p999_ns=edge,
            open_from_ns=edge,
            max_ns=75_000_000_000,
            mean_ns=11_000_000_000.0 if open_p50 else 400_000_000.0,
            histogram={"scheme": "log2-linear-32", "counts": counts},
        )
        if sparse_tail:
            phase["latency"].update(
                p50_ns=1_024_000, p90_ns=1_024_000, p99_ns=1_024_000
            )
        if i < closed_repeats:
            phase["latency"].update(
                p50_ns=1_024_000,
                p90_ns=1_024_000,
                p99_ns=4_096_000,
                p999_ns=4_096_000,
                open_from_ns=None,
                max_ns=4_100_000,
                mean_ns=1_300_000.0,
                histogram={
                    "scheme": "log2-linear-32",
                    "counts": {
                        bucket_of(1_024_000, SCHEME_BITS): 920,
                        bucket_of(4_096_000, SCHEME_BITS): 80,
                    },
                },
            )
        records.append(RunRecord.model_validate(doc))
    return records


def with_facts(r: RunRecord) -> RunRecord:
    """Return `r` with one complete `NodeFacts` per node, the same on every node."""
    facts = [
        NodeFacts(
            node=n,
            kernel="6.8.0-1",
            cpu_model="Xeon",
            cpus=112,
            mem_total_bytes=None,
            nic_speeds_mbps={},
            mounts=[],
        )
        for n in range(r.ranks.num_nodes)
    ]
    return r.model_copy(update={"node_facts": facts})


def with_tools(r: RunRecord, *nodes: Sequence[ToolIdentity]) -> RunRecord:
    """Return `r` whose node n identified the tools `nodes[n]` on `glibc 2.34`
    with their `tools_digest`, or, for no tools, none of them, as a job that
    names no tool records."""
    facts = [
        f.model_copy(
            update={
                "tools": list(tools),
                "libc": "glibc 2.34",
                "tools_digest": tools_digest(tools, "glibc 2.34"),
            }
            if tools
            else {}
        )
        for f, tools in zip(r.node_facts or [], nodes, strict=True)
    ]
    return r.model_copy(update={"node_facts": facts})


def with_capabilities(
    r: RunRecord, *nodes: Mapping[Capability, CapabilityFact] | None
) -> RunRecord:
    """Return `r` whose node n probed the facts `nodes[n]` on the mount of its
    target, or could not resolve that mount for None."""
    facts = [
        f.model_copy(
            update={
                "mounts": [
                    None
                    if caps is None
                    else NodeMount(
                        source=r.target.mount_source,
                        options=r.target.mount_options,
                        capabilities=Capabilities(
                            facts=dict(caps), mtime_granularity_ns=1, probe_ns=1
                        ),
                    )
                ]
            }
        )
        for f, caps in zip(r.node_facts or [], nodes, strict=True)
    ]
    return r.model_copy(update={"node_facts": facts})


def ran_job(r: RunRecord, spec: JobSpec, **update: Any) -> RunRecord:
    """Return `r` as `prism run --job` writes a run of `spec`: with its `job_id`,
    scenario, params, rank count, target list, the path template of its first
    target, and neighbor, then `update`."""
    target_list = None if isinstance(spec.target, str) else list(spec.target)
    first = spec.target if target_list is None else target_list[0]
    target = r.target.model_copy(update={"path_template": first})
    return r.model_copy(
        update={
            "job_id": spec.job_id,
            "target": target,
            "scenario": spec.scenario,
            "params": dict(spec.params),
            "ranks": r.ranks.model_copy(update={"world_size": spec.ranks}),
            "target_list": target_list,
            "neighbor": spec.neighbor,
            **update,
        }
    )


def rewrite_raw(raw: Path, doc: Any) -> None:
    """Write `doc` as JSON to the raw side file `raw`, `<run_id>-<family>/<name>`,
    and its sha256 into the record `<run_id>.json` beside that dir, as a run that
    wrote `doc` would list it."""
    data = json.dumps(doc).encode()
    raw.write_bytes(data)
    record = raw.parent.with_name(raw.parent.name.rsplit("-", 1)[0] + ".json")
    r = json.loads(record.read_text())
    rel = raw.relative_to(record.parent).as_posix()
    for side in r["side_files"]:
        if side["path"] == rel:
            side["sha256"] = hashlib.sha256(data).hexdigest()
    record.write_text(json.dumps(r))
