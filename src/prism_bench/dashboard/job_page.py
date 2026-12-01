# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The job page that `prism report --out` writes as `explorer/job.html`,
with one `explorer/jobs/<run_id>.js` per record that has a job link and copies
of its linked side files under `explorer/jobs/<run_id>/`."""

from __future__ import annotations

import posixpath
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import timedelta
from typing import Any, Literal, NamedTuple, TypedDict, TypeVar, get_args

from pydantic import Field, SerializerFunctionWrapHandler, model_serializer

from prism_bench.dashboard.catalog import ALLOWED, LEFT_OUT_OPS
from prism_bench.dashboard.chart_rules import (
    _STRIP_MAX_MARKS,
    _STRIP_TAIL_MARKS,
    _strip_values,
    time_allowed,
)
from prism_bench.dashboard.common import (
    _View,
    dur,
    fio_log,
    memory_max,
    per_op,
    space_change,
    transport_load,
)
from prism_bench.dashboard.explorer import (
    ExplorerRecord,
    ExplorerRepeat,
    ExplorerRun,
)
from prism_bench.dashboard.glossary import GLOSSARY, slug, term_links
from prism_bench.dashboard.page import STYLE, chart_script, embedded_json, record_words
from prism_bench.dashboard.run_page import (
    _LOAD_EDGES,
    _LOAD_FILLS,
    _STYLE,
    RunView,
    _iec,
)
from prism_bench.evidence import fs_client
from prism_bench.plan.evaluate import SERVER_ADDRESS_KEYS, fixed_work
from prism_bench.record import (
    CacheInfo,
    ClientCounters,
    FailedPhase,
    IntervalRecord,
    LliteCount,
    MountState,
    NfsCalls,
    NodeCounters,
    NodeFacts,
    NodeMount,
    PerRankRecord,
    ScanOp,
    SideFile,
    TargetInfo,
    nfs_state,
    rpcs_counted,
)
from prism_bench.stats import open_floor
from prism_bench.summary import (
    _MAX_TABLE_NODES,
    EXPECTED_ERRNOS,
    IOPS_OP_BYTES,
    _shown_nodes,
    _shown_nodes_text,
    client_span,
    cpu_pressure,
    node_rates,
    size_label,
    unranked_reason,
)
from prism_bench.units import op_rate

_MICROSECOND = timedelta(microseconds=1)
"""The resolution of a record's timestamps, so a slow op's start counts whole
microseconds, never the float of its seconds times 10**9."""


class SlowMark(_View):
    """One of a repeat's slowest ops: its start after the phase's `started_at` and its
    latency, both in ns, its rank, and the errno name it raised, if any."""

    at_ns: int
    latency_ns: int
    rank: int
    errno: str | None


class RankLoad(_View):
    """One rank of a repeat: its rank, node, ops, and duration from `per_rank`,
    its `load_ratio`, and its fill class, `idle` for a rank that did no op while
    another rank of the repeat did, else the ratio's `_LOAD_FILLS` bin."""

    rank: int
    node: int
    ops: int
    duration_ns: int
    load: float
    fill: str


class NodeUse(_View):
    """One node of a repeat, from its `node_counters`: CPU busy percent, bytes per
    second received plus sent on every interface but loopback, over the
    `interval_ns` between the two readings that counted them, else, in a record
    without it, over the phase's `wall_ns`, and memory used after the phase, each
    None when the record has none, and `net_host`, the record's `netns_host`, False when the interfaces
    counted are a network namespace's other than the host's, None when the
    counting rank could not tell or the record predates the field.
    `cpu_wait_pct` is the percent of `interval_ns` in which some runnable task
    of the node waited for a CPU, its `cpu_some_us` over `interval_ns`, None
    without either."""

    node: int
    cpu_pct: float | None
    net_bps: float | None
    mem_bytes: int | None
    net_host: bool | None
    cpu_wait_pct: float | None = None


class NfsUse(_View):
    """One NFS op of a repeat, summed over its nodes' `client` counters: the calls,
    and per call the mean round trip and execute times and the bytes sent plus
    received, then the calls that ended in an error."""

    op: str
    calls: int
    rtt: str
    execute: str
    bytes_per_call: str
    errors: int


class LliteUse(_View):
    """One Lustre llite stats counter of a repeat, summed over the `client` entries
    that hold `llite`: its samples, and per sample its bytes for a counter in bytes
    or its time for a counter in usecs, else `-`."""

    counter: str
    samples: int
    bytes_per_sample: str
    time_per_sample: str


class LockUse(_View):
    """One Lustre lock namespace on one node after a repeat's phase, from its
    `client` entry: the locks held, the LRU size, the unused locks in the LRU, the
    age at which the client cancels an unused lock, and the metadata client's
    `max_rpcs_in_flight` for a namespace of a metadata target, each `-` when
    unread."""

    node: int
    namespace: str
    locks: str
    lru_size: str
    unused: str
    max_age: str
    max_rpcs_in_flight: str


class TransportUse(_View):
    """One NFS transport of one node's mount of `target` over a repeat's phase,
    from its mount state: its protocol and place among the mount's `xprt:` lines,
    as `tcp #0`, its sends, the requests outstanding and the backlog per send, the
    replies that matched no request, and its connects, each `-` where the line
    prints none."""

    node: int
    target: str
    transport: str
    sends: str
    slots_per_send: str
    backlog_per_send: str
    bad_xids: str
    connects: str


class SpaceUse(_View):
    """One node's mount of one target over a repeat's phase, from its statfs
    readings: the rises of its free inodes and available bytes, as `space_change`
    gives them, and both after the phase, `?` without the readings."""

    node: int
    target: str
    inodes_free_change: str
    avail_change: str
    inodes_free: str
    avail: str


class OscUse(_View):
    """One Lustre object storage client of one node's mount of `target` over a
    repeat's phase: its grant and its object storage target's available space,
    each as `<before> -> <after>`, with `?` for a value it could not read."""

    node: int
    target: str
    osc: str
    grant: str
    avail: str


class CausesView(_View):
    """The client causes of a repeat's phase, read before and after it, not inside
    it, from its `mount_state` and `node_counters`.

    - `wire_per_op` is the phase's `wire_per_op` as `per_op` gives it, `-`
      without one. `md_depth` is the largest metadata `rpc_depth_mean` of a node,
      as `3.07 on node 0`, and `retrans` the retransmits summed over the `client`
      entries, each `-` when no entry holds them, as off NFS.
    - `state_ops` sums the `state_calls` of the `mount_state` entries by op, and
      `events` maps each NFS event that rose to its rise summed over the entries,
      None when none rose, as off NFS. `transports` lists each entry's
      transports with the path of the entry's target, in entry order, then by
      `transport_load`, largest first. Each is None when no entry holds it, as
      off NFS.
    - `osc` lists each entry's object storage clients with its target's path, by
      least available bytes after the phase, None when no entry holds them, as
      off Lustre.
    - On a repeat of more than `_MAX_TABLE_NODES` nodes, `transports`, `osc`,
      `space`, `nodes`, and `unread` keep only the nodes that `_shown_nodes`
      picks, in its order, and `transports` and `osc` keep only the first entry
      of each of those nodes' mounts.
    - `space` has one row per entry, none when no rank of the phase read its
      mount. `nodes` words each node's dentry cache and memory cgroup, for the
      nodes that read either.
    - `unread` gives each reason of the entries' and the nodes' `unread` maps, as
      `node 1 memory_cgroup: <reason>`.
    - `caption` names each filesystem of the phase's targets that is neither NFS
      nor Lustre, as `No NFS or Lustre client counters on xfs.`, and is empty
      when there is none."""

    wire_per_op: str
    md_depth: str
    retrans: str
    state_ops: list[NfsUse] | None
    events: dict[str, int] | None
    transports: list[TransportUse] | None
    osc: list[OscUse] | None
    space: list[SpaceUse]
    nodes: list[str]
    unread: list[str]
    caption: str


class ScanUse(_View):
    """The paced scans of a repeat, from its `scans`: the `scan_rate` the job asked
    for and the `scans_per_s` it achieved, the `due`, `done`, and `entries`
    counts, the p50, p90, and p99 of `response` and of `per_entry`, each `-`
    under its sample floor, and `md_ops_per_s`, each node's metadata calls over
    the `_span` of its readings when every `client` entry counts RPCs, else the
    record's, `-` when that is None, as when no node counted NFS calls or a
    node's per-op counters fell.
    `not_started` is `due - done`, the due scans that no rank started,
    which `response` leaves out."""

    scan_rate: str
    scans_per_s: str
    due: int
    done: int
    not_started: int
    entries: int
    response: tuple[str, str, str]
    per_entry: tuple[str, str, str]
    md_ops_per_s: str


class ScanCalls(_View):
    """One directory-listing op of one node over a repeat's paced scans, from the
    `per_call` of the node's `client` entry: its calls per second over the
    `_span` of the readings that counted them, the entries
    per call, and per call the reply bytes and the mean round trip and execute
    times."""

    node: int
    op: ScanOp
    calls_per_s: str
    entries_per_call: str
    bytes_per_call: str
    rtt: str
    execute: str


class Cut(_View):
    """What the job view left out of a repeat past one of its bounds, each field
    None when it does not apply. `nodes` is the note that
    Nodes shows before the phase's facts, and `scans` the note under the calls
    table of Scans when that table has a row, for a repeat of more than
    `_MAX_TABLE_NODES` nodes. `nfs_unread` and `llite_unreadable` count every
    entry of those lists over the whole repeat when the shown lists leave one
    out. `ranks` is the note under the rank colors of a repeat of more than
    `_STRIP_MAX_MARKS` ranks, and `raw_files` the note after the raw links of a
    repeat of more than `_MAX_RAW_FILES` raw files or of a failed phase whose
    links are fewer than its raw files."""

    nodes: str | None = None
    scans: str | None = None
    nfs_unread: int | None = None
    llite_unreadable: int | None = None
    ranks: str | None = None
    raw_files: str | None = None


class Detail(_View):
    """One phase of a job, for the timeline, the per-rank view, and the node and
    scan panels. `intervals` is the phase's 100 ms series as the record holds it,
    None when the record has none or when Over time draws none, as `_over_time`
    decides, and `slow_ops`, `ranks`, `nodes`, and `nfs` are None when the record
    has none. `rates`, `left_out`, and `log` are the rest of `_over_time`.
    `nfs_nodes` counts the nodes whose `client` entries hold per-op NFS counters,
    and `nfs_unread` lists, in order, each node of an NFS mount (`nfs_state`)
    whose entries hold none, as when its per-op counters fell between the
    readings, so `nfs` leaves its calls out.
    `intervals.errors` leaves out the errno names that `EXPECTED_ERRNOS` gives the
    phase's scenario and phase, and `slow_ops` the ops that raised one of them.
    `llite` is None when no `client` entry holds `llite`, and `lustre` says
    whether the repeat has `client` entries of a `lustre` target, whose llite
    stats a node records only where it can read them. `llite_unreadable` holds
    each node's reason, `node <n>: <reason>`, when no node read them, and
    `locks` the `ldlm` namespaces of each node, each None when no entry holds
    one. `scans` is None on a phase
    that ran no paced scans, and `scan_calls` is None when no node holds
    `per_call`, as off NFS. `ranks_file` is the URL of the report's copy of the
    record's ranks side file, `jobs/<run_id>/<path>` relative to `explorer/`,
    `ranks_sha256` the sha256 its record lists for it, and `raw_files` the URLs
    of the copies of its raw side files
    named `r<rank>-<phase>.json` for the phase, in record order, None when the
    record predates `side_files`. `phase_index` is the index of the phase in its
    `phases`. `open_floor_ns` is the floor of the phase's open latency bucket,
    or None. `cache` words the phase's page-cache state before it, as
    `_cache_text` gives it, None when the explorer did not carry it. `errno`
    holds each errno of the phase's `errno_counts`, its count, and whether
    `EXPECTED_ERRNOS` names it for the phase, None when the record has no
    `errno_counts`. `time_limited` is true when the phase ran to its time limit,
    with no `fixed_work`, so its load ratios compare op counts. `causes` is None
    when the repeat has no `mount_state`, as in a record written before PRISM
    recorded it. `expected_errors` words the counts of `errno_counts` whose errno
    `EXPECTED_ERRNOS` names for the phase, each as its count, `expected`, the
    errno, and in parentheses the noun that `LEFT_OUT_OPS` gives the part, plural
    unless the count is 1, as `1,234 expected ENOENT (lost races)`, None when the
    phase has none, and the page's JSON leaves it out when None.

    On a repeat whose `node_counters`, `client`, and `mount_state` name more than
    `_MAX_TABLE_NODES` nodes, `nodes`, `locks`, `scan_calls`, `nfs_unread`,
    `llite_unreadable`, and the per-node lists of `causes` keep only the nodes
    that `_shown_nodes` picks by `node_rates`, in its order, and `locks` keeps
    only the namespace with the most locks of each `client` entry. `nfs`,
    `nfs_nodes`, `llite`, and `scans` still read every node. `ranks` keeps at most
    `_STRIP_MAX_MARKS` entries, those that `_strip_values` keeps by load ratio,
    in rank order, and `raw_files` at most `_MAX_RAW_FILES`, those of the slowest
    and the fastest ranks by load ratio, slowest first, or of the lowest-numbered
    ranks when a file's rank has no load ratio. `cut` then says what
    was left out, and the page's JSON leaves `cut` out when it is None.

    `failed` is true for the record's `failed_phase` and left out when false.
    The failed phase has `wall_ns` None and `phase_index` the length of the
    record's `phases`. Its `raw_files` links the file of the lowest-numbered rank
    with each sha256 the record lists for its raw files, at most `_MAX_RAW_FILES`,
    in rank order, and no file with the sha256 of a file the report could not
    copy. When its links are fewer than its raw files, `cut.raw_files` says how
    many files its links stand for, when it has a link, and how many files the
    report could not copy, when there are any."""

    run_id: str
    wall_ns: int | None
    intervals: IntervalRecord | None
    rates: list[Literal["throughput", "ops"]]
    left_out: str
    log: list[int] | None
    slow_ops: list[SlowMark] | None
    ranks: list[RankLoad] | None
    time_limited: bool
    ranks_file: str | None
    ranks_sha256: str | None
    raw_files: list[str] | None
    phase_index: int
    open_floor_ns: int | None = None
    nodes: list[NodeUse] | None
    nfs: list[NfsUse] | None
    nfs_nodes: int
    nfs_unread: list[int]
    llite: list[LliteUse] | None
    lustre: bool
    llite_unreadable: list[str] | None
    locks: list[LockUse] | None
    scans: ScanUse | None
    scan_calls: list[ScanCalls] | None
    cache: str | None = None
    errno: list[ErrnoCount] | None = None
    expected_errors: str | None = None
    causes: CausesView | None
    cut: Cut | None = None
    failed: bool = False

    @model_serializer(mode="wrap")
    def _without_defaults(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Leave out `cut` when the repeat lost no rows, `expected_errors` when
        None, and `failed` when false."""
        doc: dict[str, Any] = handler(self)
        if self.cut is None:
            doc.pop("cut", None)
        if self.expected_errors is None:
            doc.pop("expected_errors", None)
        if not self.failed:
            doc.pop("failed", None)
        return doc


class ErrnoCount(_View):
    """One errno of a phase's `errno_counts`: its name, its count, and whether
    `EXPECTED_ERRNOS` names it for the phase, such as the ENOENT of a
    `coord.claim` rename that lost its race."""

    errno: str
    count: int
    expected: bool


Fact = Literal["kernel", "cpu", "memory", "nics", "mounts"]
"""The facts of a `NodeFact` that the page compares between a record's nodes."""


class NodeFact(_View):
    """One node of a record, from its `node_facts`, each fact as the page prints it,
    `not readable` where the node could not read the kernel, the memory, or the
    CPU, `model not readable` or `count not readable` for the one CPU part it
    could not read, `-` where it has no network speed, and every fact `not
    recorded` for a node of the record with no entry: the kernel release, the CPU
    model and count, the
    total memory in whole GB, each network interface that reports a speed, and the
    mount of each target as `_mount_text` gives it, joined by `; `. `differs` names
    the known facts whose text differs from the one most of the record's nodes
    with that fact known have, the lowest node's on a tie, the CPU model and count
    each voted on alone. An unknown fact or CPU part, `not recorded`, `not
    readable`, or `-`, never differs and never counts."""

    node: int
    kernel: str
    cpu: str
    memory: str
    nics: str
    mounts: str
    differs: list[Fact]


class JobPhase(_View):
    """One phase of a job, by its index in the record, with the part's label,
    latency label, and synchronization, and the phase's detail."""

    index: int
    label: str
    latency: str
    synchronized: bool
    detail: Detail


class JobView(_View):
    """What the job page shows of one record: its run and scenario, its status
    and outcome, and its phases in order, any failed phase last. `node_facts`
    holds one row per node of the record, in the order `_node_facts` and
    `_cut_node_facts` give, or None without node facts. A record of more than
    `_MAX_TABLE_NODES` nodes keeps `_MAX_TABLE_NODES` rows, those with a marked
    fact first, then the lowest-numbered of the rest, `differs` still voted over
    every node, and `facts_cut` is the note that says so."""

    schema_: Literal["prism.job/v1"] = Field(default="prism.job/v1", alias="schema")
    run_id: str
    scenario: str
    run: str
    status: str
    outcome: str
    phases: list[JobPhase]
    node_facts: list[NodeFact] | None
    facts_cut: str | None


class JobPart(NamedTuple):
    """What a run page part gives one repeat. The phase label names the part and,
    when the part has coordinates, its point's coordinates as the Focused point
    line names them. The other fields give the latency label,
    whether its ops are synchronized, the cell's judged rate metric, and the repeat."""

    label: str
    latency: str
    synchronized: bool
    judged: Literal["throughput_bps", "ops_per_s"]
    repeat: ExplorerRepeat


def job_parts(view: RunView) -> dict[str, list[JobPart]]:
    """Return the parts of each job in `view`, by run id and in phase order.
    A fio read or write part leaves its repeats to the phase's `all` part."""
    jobs: dict[str, list[JobPart]] = {}
    for benchmark in view.benchmarks:
        for part in benchmark.parts:
            if part.whole is not None:
                continue
            for point in part.points:
                label = part.label
                if part.dims:
                    label += " · " + ", ".join(
                        f"{dim.label} {point.at[dim.key]}" for dim in part.dims
                    )
                for rep in point.cell.repeats:
                    jobs.setdefault(rep.summary.run_id, []).append(
                        JobPart(
                            label,
                            part.latency,
                            part.synchronized,
                            point.cell.summary.rate_metric,
                            rep,
                        )
                    )
    for parts in jobs.values():
        parts.sort(key=lambda part: part.repeat.phase_index)
    return jobs


def job_view(
    run: ExplorerRun,
    record: ExplorerRecord,
    parts: Sequence[JobPart],
    uncopied: Collection[SideFile],
    copies: Callable[[SideFile], bool],
) -> JobView:
    """Return the `JobView` of `record` in `run`, with the phases of `parts`
    followed by its failed phase, and the record's node facts. `uncopied` holds
    the record's side files the report left out and that `record.side_files`
    no longer lists. `copies` copies a raw file of the failed phase and returns
    whether the copy matches its listed sha256. The failed phase links no raw
    file with a sha256 whose lowest-numbered rank's file is in `uncopied` or could not
    be copied. Raises what `copies` raises."""
    row = record.summary
    status, outcome = record_words(row)
    facts, cut = (
        _cut_node_facts(_node_facts(record.node_facts, row.num_nodes))
        if record.node_facts
        else (None, None)
    )
    phases = [
        JobPhase(
            index=p.repeat.phase_index,
            label=p.label,
            latency=p.latency,
            synchronized=p.synchronized,
            detail=_detail(p.repeat, record, p.judged),
        )
        for p in parts
    ]
    if (failed := record.failed_phase) is not None:
        phases.append(
            JobPhase(
                index=record.phase_count,
                label=f"{failed.name} (failed)",
                latency="",
                synchronized=False,
                detail=_failed_detail(failed, record, uncopied, copies),
            )
        )
    return JobView(
        run_id=row.run_id,
        scenario=row.scenario,
        run=run.id,
        status=status,
        outcome=outcome,
        phases=phases,
        node_facts=facts,
        facts_cut=cut,
    )


def side_file_url(run_id: str, side: SideFile) -> str:
    """Return `jobs/<run_id>/<path>`, the URL relative to `explorer/` of the copy
    of `side` that `prism report --out` writes for the record whose run id is
    `run_id`. Raises nothing."""
    return f"jobs/{run_id}/{side.path}"


def linked_side_files(record: ExplorerRecord, view: JobView) -> list[SideFile]:
    """Return the record's side files that the view's links name, in first link
    order. Raises nothing."""
    linked: dict[str, list[SideFile]] = {}
    for phase in view.phases:
        detail = phase.detail
        for url in (detail.ranks_file, *(detail.raw_files or ())):
            if url is not None:
                linked.setdefault(url, [])
    run_id = record.summary.run_id
    for side in record.side_files or ():
        url = side_file_url(run_id, side)
        if (matches := linked.get(url)) is not None:
            matches.append(side)
    return [side for matches in linked.values() for side in matches]


def job_script(view: JobView) -> str:
    """Return the script that passes `view` to the job page's `prismJob`."""
    data = embedded_json(view.model_dump(mode="json", by_alias=True))
    return f"// prism.job/v1 {view.run_id}\nprismJob({data});\n"


def render_job(ids: Sequence[str]) -> str:
    """Return the job page as one HTML document that loads its job script from
    `jobs/<run_id>.js` when `?rid=` names one of `ids`. Its script shows the
    phase named by `?ph=`, else the first, and loads a ranks side file on request.
    Raises `IoError` kind `io_error` as `chart_script` does."""
    data = embedded_json({"ids": sorted(ids), "terms": sorted(map(slug, GLOSSARY))})
    script = chart_script("job.js")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>PRISM job</title><style>{STYLE}{_STYLE}"
        "#sub{display:block;font-size:12px;color:var(--ink3)}</style></head><body>"
        '<header class="bar"><div><b id="name">PRISM job</b>'
        '<small id="sub"></small></div>'
        '<nav><a href="graphs.html">Graphs</a><a href="index.html">All runs</a>'
        '<a id="run-link" hidden>Run</a><a href="glossary.html">Glossary</a>'
        '<a href="../evidence.html">Verdict and evidence</a></nav></header><main>'
        '<section id="job"><h2>Job</h2><p id="state"></p>'
        '<div class="pick" id="phases"></div></section>'
        '<section id="detail" hidden>'
        '<h3>Over time</h3><p class="q">Did the rate stall, warm up, or slow down, '
        "and when did errors and slow ops happen?</p>"
        '<div class="chips" id="timeline-zoom"></div><div id="timeline-charts"></div>'
        '<h3>Ranks</h3><p class="q">Did some ranks fall behind the others?</p>'
        '<div id="ranks-view"></div>'
        '<h3>Nodes</h3><p class="q">Was a client node busy, how did the NFS or '
        "Lustre client calls of the phase go, and how do the nodes differ?</p>"
        '<div id="nodes-view"></div>'
        '<div id="scans" hidden><h3>Scans</h3><p class="q">Did the scans keep their '
        "schedule, and what did each directory-listing call cost?</p>"
        '<div id="scans-view"></div><p class="note">Scan k of the job is due k / '
        "scan_rate seconds after the phase starts. The response from due time runs "
        "from then to the scan's end, so it counts the wait behind a slow scan, "
        "which the time from scan start leaves out. Entries per call divides the "
        "entries that a node's ranks listed by the op's calls, so a node that sent "
        "both READDIRPLUS and READDIR calls counts all of its entries for each "
        "op.</p></div>"
        f"{term_links(('Load ratio', 'Stonewall', 'Round trip and RPC completion time', 'Wire ops per op', 'RPCs in flight', 'Not recorded'))}</section>"
        "</main>"
        f'<script type="application/json" id="job-ids">{data}</script>'
        f"<script>{script}</script></body></html>\n"
    )


def _node_facts(facts: list[NodeFacts], num_nodes: int) -> list[NodeFact]:
    """Return the `NodeFact` of each of a record's `facts`, in order, then one row
    of `not recorded` facts for each of its `num_nodes` nodes without an entry.
    `facts` is not empty."""
    rows = [
        NodeFact(
            node=f.node,
            kernel=f.kernel or "not readable",
            cpu="not readable"
            if f.cpu_model is None and f.cpus is None
            else f"{f.cpu_model or 'model not readable'}, "
            + ("count not readable" if f.cpus is None else f"{f.cpus} CPUs"),
            memory="not readable"
            if f.mem_total_bytes is None
            else f"{f.mem_total_bytes / 10**9:,.0f} GB",
            nics=", ".join(
                f"{nic} {_link_speed(mbps)}"
                for nic, mbps in f.nic_speeds_mbps.items()
                if mbps is not None
            )
            or "-",
            mounts="; ".join(_mount_text(m) for m in f.mounts),
            differs=[],
        )
        for f in facts
    ]
    seen = {f.node for f in facts}
    rows += [
        NodeFact(
            node=n,
            **dict.fromkeys(get_args(Fact), "not recorded"),
            differs=[],
        )
        for n in range(num_nodes)
        if n not in seen
    ]
    cpus = {f.node: (f.cpu_model, f.cpus) for f in facts}
    parts = [_known_parts(r, cpus.get(r.node, (None, None))) for r in rows]
    # most_common orders equal counts by first appearance (Python docs,
    # collections.Counter), so the lowest node's value wins a tie.
    common = {
        part: Counter(p[part] for p in parts if part in p).most_common(1)[0][0]
        for part in dict.fromkeys(part for p in parts for part in p)
    }
    return [
        r.model_copy(
            update={
                "differs": [
                    k
                    for k in get_args(Fact)
                    if any(v != common[(f, i)] for (f, i), v in p.items() if f == k)
                ]
            }
        )
        for r, p in zip(rows, parts)
    ]


def _cut_node_facts(rows: list[NodeFact]) -> tuple[list[NodeFact], str | None]:
    """Return the kept node fact rows and a note when some rows are left out."""
    total = len(rows)
    if total <= _MAX_TABLE_NODES:
        return rows, None
    kept = sorted(rows, key=lambda row: (not row.differs, row.node))[:_MAX_TABLE_NODES]
    note = (
        f"Left out: {total - _MAX_TABLE_NODES:,} of the record's {total:,} nodes. "
        "The facts table shows the nodes with a marked fact first, then the "
        f"lowest-numbered of the rest, {_MAX_TABLE_NODES:,} in all. "
        "The record's node_facts holds every node."
    )
    return kept, note


def _known_parts(
    row: NodeFact, cpu: tuple[str | None, int | None]
) -> dict[tuple[Fact, int], Any]:
    """Return the known parts of `row` by fact and index: the text of each fact
    outside `_UNKNOWN`, and for `cpu` its model and count apart, from `cpu`."""
    found: dict[tuple[Fact, int], Any] = {}
    for k in get_args(Fact):
        values = cpu if k == "cpu" else (getattr(row, k),)
        for i, v in enumerate(values):
            if v is not None and v not in _UNKNOWN:
                found[(k, i)] = v
    return found


_UNKNOWN = ("not recorded", "not readable", "-")
"""The texts of a `NodeFact` for a fact that is not known."""


def _link_speed(mbps: int) -> str:
    """Return a link speed of `mbps` Mbit/s in Gbit/s from 1,000, as `25 Gbit/s`."""
    return f"{mbps / 1000:g} Gbit/s" if mbps >= 1000 else f"{mbps} Mbit/s"


def _mount_text(m: NodeMount | None) -> str:
    """Return a node's mount of one target as its source, then its options sorted
    and joined by `, ` so that a table cell can wrap them, a valueless one by name.
    The options are its mountinfo `options` with its `effective_options`, the NFS
    options in force, over them, less `SERVER_ADDRESS_KEYS`, which name
    addresses. A Lustre mount ends in `, Lustre client <lustre_version>` when the
    node read it. Return `not resolved` for None."""
    if m is None:
        return "not resolved"
    options = [
        k if v == "" else f"{k}={v}"
        for k, v in sorted((m.options | (m.effective_options or {})).items())
        if k not in SERVER_ADDRESS_KEYS
    ]
    client = f", Lustre client {m.lustre_version}" if m.lustre_version else ""
    return f"{m.source} {', '.join(options)}{client}"


_NodeRow = TypeVar("_NodeRow", bound=NodeCounters | ClientCounters | MountState)


def _shown_rows(
    rows: list[_NodeRow], node_order: dict[int, int] | None
) -> list[_NodeRow]:
    """Return the rows of `rows` whose node `node_order` holds, by that node's
    place in it, each node's rows in their order, or `rows` itself when
    `node_order` is None."""
    if node_order is None:
        return rows
    return sorted(
        (row for row in rows if row.node in node_order),
        key=lambda row: node_order[row.node],
    )


def _cut_notes(
    shown_nodes: Collection[int],
    rates: Mapping[int, float] | None,
    total_nodes: int,
    phase_index: int | None,
) -> tuple[str, str | None]:
    """Return the Nodes and Scans notes for a cut repeat. With `phase_index`
    None, the Nodes note names `failed_phase` and there is no Scans note."""
    shown_count = len(shown_nodes)
    order = ""
    if rates is not None and any(node in rates for node in shown_nodes):
        order = ", slowest first by the node rate in csv/nodes.csv"
    nodes = (
        f"Left out: {total_nodes - shown_count:,} of {total_nodes:,} nodes. "
        "The node, lock namespace, transport, object storage client, and "
        "mount tables, the dentry and memory lines, and the Unread line "
        f"keep {_shown_nodes_text(shown_nodes, rates)}{order}. For each of its "
        "mounts, a kept node shows only its busiest transport, its object "
        "storage client with the least space after the phase, and its lock "
        "namespace with the most locks. Sums and maxima still cover every node. "
    )
    if phase_index is None:
        return (
            nodes + "The record's failed_phase holds every node's node_counters, "
            "client, and mount_state.",
            None,
        )
    nodes += (
        "csv/nodes.csv holds every node's bytes and rate, and "
        f"phases[{phase_index}] of the record holds every node's node_counters, "
        "client, and mount_state."
    )
    scans = (
        f"The calls table keeps the same {shown_count} of the {total_nodes:,} nodes "
        "as Nodes, in the same order. "
        f"phases[{phase_index}].client of the record holds every node's calls."
    )
    return nodes, scans


_RAW_TAIL_FILES = 32
_MAX_RAW_FILES = 2 * _RAW_TAIL_FILES


def _raw_phase_files(
    sides: Iterable[SideFile], phase: str
) -> list[tuple[int, SideFile]]:
    """Return each raw side file of `sides` named `r<rank>-<phase>.json` with its rank,
    in the order of `sides`."""
    pattern = re.compile(rf"r(\d+)-{re.escape(phase)}\.json")
    return [
        (int(m[1]), side)
        for side in sides
        if side.kind == "raw"
        and (m := pattern.fullmatch(posixpath.basename(side.path)))
    ]


def _cut_raw_files(
    ranked: list[tuple[int, str]], ranks: list[RankLoad] | None
) -> tuple[list[str], str]:
    """Return the kept raw links and their note for more than `_MAX_RAW_FILES`
    `(rank, URL)` pairs."""
    loads = {r.rank: r.load for r in ranks or []}
    if all(rank in loads for rank, _ in ranked):
        ranked = sorted(ranked, key=lambda file: (-loads[file[0]], file[0]))
        kept = ranked[:_RAW_TAIL_FILES] + ranked[-_RAW_TAIL_FILES:]
        which = (
            f"the {_RAW_TAIL_FILES:,} slowest and the {_RAW_TAIL_FILES:,} fastest "
            "ranks by load ratio, slowest first"
        )
    else:
        kept = sorted(ranked, key=lambda file: file[0])[:_MAX_RAW_FILES]
        which = f"the {_MAX_RAW_FILES:,} lowest-numbered ranks"
    total = len(ranked)
    note = (
        f"Left out: {total - len(kept):,} of {total:,} raw files. "
        f"The links above are those of {which}. The record's side_files list every file."
    )
    return [url for _, url in kept], note


def _failed_raw_files(
    record: ExplorerRecord,
    phase: str,
    uncopied: Collection[SideFile],
    copies: Callable[[SideFile], bool],
) -> tuple[list[str] | None, str | None]:
    """Return the failed phase's raw links and the note on the files they cover.
    For each sha256, link the file of the lowest-numbered rank with it when that
    file is absent from `uncopied` and `copies` returns True, up to `_MAX_RAW_FILES`
    links."""
    if record.side_files is None:
        return None, None
    ranked = _raw_phase_files(dict.fromkeys([*record.side_files, *uncopied]), phase)
    first: dict[str, SideFile] = {}
    for _, side in sorted(ranked, key=lambda file: file[0]):
        first.setdefault(side.sha256, side)
    kept: set[str] = set()
    links: list[str] = []
    missing = 0
    for side in first.values():
        if len(links) == _MAX_RAW_FILES:
            break
        if side in uncopied or not copies(side):
            missing += 1
        else:
            kept.add(side.sha256)
            links.append(side_file_url(record.summary.run_id, side))
    total = len(ranked)
    if len(links) == total:
        return links, None

    notes = []
    if links:
        shown = sum(side.sha256 in kept for _, side in ranked)
        covered = f"all {total:,}" if shown == total else f"{shown:,} of the {total:,}"
        lead = (
            "The link above stands for"
            if len(links) == 1
            else f"The {len(links):,} links above stand for"
        )
        note = (
            f"{lead} {covered} raw files of the phase: one link for each sha256 "
            "that the record lists, to the file of the lowest-numbered rank with it"
        )
        if len(links) + missing < len(first):
            note += f", for the {_MAX_RAW_FILES:,} lowest-numbered such ranks"
        notes.append(note + ".")
    if missing == 1:
        notes.append(
            "The report could not copy 1 file that a link would name, "
            "so it links no file with that sha256."
        )
    elif missing:
        notes.append(
            f"The report could not copy {missing:,} files that links would name, "
            "so it links no file with those sha256s."
        )
    notes.append("The record's side_files list every file.")
    return links, " ".join(notes)


def _cut_ranks(ranks: list[RankLoad]) -> tuple[list[RankLoad], str]:
    """Return the kept ranks in rank order and their note for a repeat over
    `_STRIP_MAX_MARKS`."""
    total_ranks = len(ranks)
    ranked = _strip_values(sorted(ranks, key=lambda r: (r.load, r.rank)))
    ranks = sorted(ranked, key=lambda r: r.rank)
    kept, tail = len(ranks), _STRIP_TAIL_MARKS
    note = (
        f"{kept:,} of {total_ranks:,} ranks shown, {total_ranks - kept:,} left out: "
        f"the {tail:,} lowest load ratios, the {tail:,} highest, and "
        f"{kept - 2 * tail:,} evenly spaced between, in rank order. "
        "csv/ranks.csv holds every rank of every repeat."
    )
    return ranks, note


def _detail(
    rep: ExplorerRepeat,
    record: ExplorerRecord,
    judged: Literal["throughput_bps", "ops_per_s"],
) -> Detail:
    """Return the `Detail` of repeat `rep` of `record`, whose cell is judged by
    rate `judged`, its `rate_metric`."""
    s = rep.summary
    run_id = record.summary.run_id
    side = next((f for f in record.side_files or [] if f.kind == "ranks"), None)
    expected = EXPECTED_ERRNOS.get((s.scenario, s.phase), frozenset())
    expected_counts = sorted(
        (name, count)
        for name, count in (s.errno_counts or {}).items()
        if name in expected
    )
    expected_errors = None
    if expected_counts:
        noun, _ = LEFT_OUT_OPS[s.scenario, s.phase]
        expected_errors = ", ".join(
            f"{count:,} expected {name} ({noun}{'' if count == 1 else 's'})"
            for name, count in expected_counts
        )
    intervals, rates, left_out, log = _over_time(rep, judged)
    if intervals is not None:
        errors = {k: n for k, n in intervals.errors.items() if k not in expected}
        intervals = intervals.model_copy(update={"errors": errors})
    slow = None
    if rep.slow_ops is not None:
        slow = [
            SlowMark(
                at_ns=(op.started_at - rep.started_at) // _MICROSECOND * 1000,
                latency_ns=op.latency_ns,
                rank=op.rank,
                errno=op.errno,
            )
            for op in rep.slow_ops
            if op.errno not in expected
        ]
    ranks = None
    if rep.per_rank is not None and rep.load_ratios is not None:
        worked = any(r.ops for r in rep.per_rank)
        ranks = [
            RankLoad(
                rank=r.rank,
                node=r.node,
                ops=r.ops,
                duration_ns=r.duration_ns,
                load=load,
                fill="idle"
                if worked and not r.ops
                else _LOAD_FILLS[bisect_right(_LOAD_EDGES, load)],
            )
            for r, load in zip(rep.per_rank, rep.load_ratios)
        ]
    raw_files = raw_note = None
    if record.side_files is not None:
        ranked = [
            (rank, side_file_url(run_id, f))
            for rank, f in _raw_phase_files(record.side_files, s.phase)
        ]
        if len(ranked) > _MAX_RAW_FILES:
            raw_files, raw_note = _cut_raw_files(ranked, ranks)
        else:
            raw_files = [url for _, url in ranked]
    ranks_note = None
    if ranks is not None and len(ranks) > _STRIP_MAX_MARKS:
        ranks, ranks_note = _cut_ranks(ranks)
    return Detail(
        run_id=s.run_id,
        wall_ns=s.wall_ns,
        intervals=intervals,
        rates=rates,
        left_out=left_out,
        log=log,
        slow_ops=slow,
        ranks=ranks,
        time_limited=not fixed_work(s),
        ranks_file=None if side is None else side_file_url(run_id, side),
        ranks_sha256=None if side is None else side.sha256,
        raw_files=raw_files,
        phase_index=rep.phase_index,
        open_floor_ns=open_floor(rep.latency.open_from_ns),
        scans=_scans(rep),
        cache=None if rep.cache is None else _cache_text(rep.cache),
        errno=None
        if s.errno_counts is None
        else [
            ErrnoCount(errno=k, count=n, expected=k in expected)
            for k, n in sorted(s.errno_counts.items())
        ],
        expected_errors=expected_errors,
        **_node_detail(
            _NodeReadings(rep.node_counters, rep.client, rep.mount_state),
            record.targets,
            fs_type=s.fs_type,
            wall_ns=s.wall_ns,
            wire_per_op=s.wire_per_op,
            phase_index=rep.phase_index,
            per_rank=rep.per_rank,
            moved_bytes=s.bytes > 0,
            ranks_note=ranks_note,
            raw_note=raw_note,
        ),
    )


def _failed_detail(
    phase: FailedPhase,
    record: ExplorerRecord,
    uncopied: Collection[SideFile],
    copies: Callable[[SideFile], bool],
) -> Detail:
    """Return the `Detail` of `phase`, the `failed_phase` of `record`, with no raw link
    to a sha256 whose lowest-numbered rank's file is in `uncopied` or could not be
    copied."""
    raw_files, raw_note = _failed_raw_files(record, phase.name, uncopied, copies)
    return Detail(
        run_id=record.summary.run_id,
        wall_ns=None,
        intervals=None,
        rates=[],
        left_out=(
            "Not recorded for the phase that failed: the record keeps no 100 ms "
            "series or slow ops of it."
        ),
        log=None,
        slow_ops=None,
        ranks=None,
        time_limited=False,
        ranks_file=None,
        ranks_sha256=None,
        raw_files=raw_files,
        phase_index=record.phase_count,
        scans=None,
        failed=True,
        **_node_detail(
            _NodeReadings(
                phase.node_counters or None,
                phase.client or None,
                phase.mount_state or None,
            ),
            record.targets,
            fs_type=record.summary.fs_type,
            wall_ns=None,
            wire_per_op=None,
            phase_index=None,
            per_rank=None,
            moved_bytes=False,
            ranks_note=None,
            raw_note=raw_note,
        ),
    )


class _NodeReadings(NamedTuple):
    """The node counters, client counters, and mount state read around one phase,
    each None when the record holds none."""

    node_counters: list[NodeCounters] | None
    client: list[ClientCounters] | None
    mount_state: list[MountState] | None


class _NodeDetail(TypedDict):
    """The fields of `Detail` that `_node_detail` gives."""

    nodes: list[NodeUse] | None
    nfs: list[NfsUse] | None
    nfs_nodes: int
    nfs_unread: list[int]
    llite: list[LliteUse] | None
    lustre: bool
    llite_unreadable: list[str] | None
    locks: list[LockUse] | None
    scan_calls: list[ScanCalls] | None
    causes: CausesView | None
    cut: Cut | None


def _node_detail(
    readings: _NodeReadings,
    targets: list[TargetInfo],
    *,
    fs_type: str,
    wall_ns: int | None,
    wire_per_op: float | None,
    phase_index: int | None,
    per_rank: list[PerRankRecord] | None,
    moved_bytes: bool,
    ranks_note: str | None,
    raw_note: str | None,
) -> _NodeDetail:
    """Return the node fields of `Detail` and its cut, including the given
    ranks and raw notes. `phase_index` is the index in the record's `phases`,
    None for the failed phase."""
    node_ids = {row.node for rows in readings for row in rows or []}
    total_nodes = len(node_ids)
    node_order = None
    rates_by_node = None
    if total_nodes > _MAX_TABLE_NODES:
        rates_by_node = None if per_rank is None else node_rates(per_rank, moved_bytes)
        node_order = {
            node: i for i, node in enumerate(_shown_nodes(node_ids, rates_by_node))
        }
    node_counters = _shown_rows(readings.node_counters or [], node_order)
    all_client = readings.client or []
    client = _shown_rows(all_client, node_order)
    nodes = None
    if readings.node_counters is not None:
        nodes = [
            NodeUse(
                node=n.node,
                cpu_pct=n.cpu_busy_pct,
                net_bps=None
                if n.net is None or (span := n.interval_ns or wall_ns) is None
                else sum(b.rx_bytes + b.tx_bytes for i, b in n.net.items() if i != "lo")
                / span
                * 10**9,
                mem_bytes=n.mem_used_bytes,
                net_host=n.netns_host,
                cpu_wait_pct=cpu_pressure(n),
            )
            for n in node_counters
        ]
    unread = _nfs_unread(readings)
    nfs_unread = (
        sorted(unread) if node_order is None else [n for n in node_order if n in unread]
    )
    llite_unreadable = [
        f"node {c.node}: {c.llite_unreadable}"
        for c in client
        if c.llite_unreadable is not None
    ]
    scan_calls = _scan_calls(client, node_counters)
    cut = None
    if node_order is not None:
        nodes_note, scans_note = _cut_notes(
            node_order, rates_by_node, total_nodes, phase_index
        )
        unread_total = len(unread)
        llite_total = sum(c.llite_unreadable is not None for c in all_client)
        cut = Cut(
            nodes=nodes_note,
            scans=scans_note if scan_calls else None,
            nfs_unread=unread_total if unread_total > len(nfs_unread) else None,
            llite_unreadable=llite_total
            if llite_total > len(llite_unreadable)
            else None,
            ranks=ranks_note,
            raw_files=raw_note,
        )
    elif ranks_note is not None or raw_note is not None:
        cut = Cut(ranks=ranks_note, raw_files=raw_note)
    return {
        "nodes": nodes,
        "nfs": _nfs(c.calls for c in all_client if c.calls is not None),
        "nfs_nodes": len({c.node for c in all_client if c.calls is not None}),
        "nfs_unread": nfs_unread,
        "llite": _llite(all_client),
        "lustre": readings.client is not None and "lustre" in fs_type.split(","),
        "llite_unreadable": llite_unreadable or None,
        "locks": _locks(client, node_order is not None),
        "scan_calls": scan_calls,
        "causes": _causes(readings, fs_type, wire_per_op, targets, node_order),
        "cut": cut,
    }


_DROP_WORDS = {
    "none": "no drop",
    "fadvise": "dropped by fadvise",
    "hook": "dropped by the drop hook",
}
"""How the job page words each `CacheInfo.drop_method`."""


def _cache_text(c: CacheInfo) -> str:
    """Return the page-cache state `c` before a phase: the policy and how the cache
    was dropped, the residency of the first node that measured a file over its
    sampled files, or why it is unknown, and the lowest and highest residency
    over the nodes, as `as-is, no drop · 100% resident on the first node that
    measured a file, over 1,000 sampled files · min 0.00157% and max 100% over
    nodes`, each residency to 3 significant digits.
    With 0 sampled files, whose 0% measured nothing, the residency reads
    `no file measured` and no min and max."""
    words = [f"{c.policy}, {_DROP_WORDS[c.drop_method]}"]
    if c.residency_before_pct is None:
        words.append(f"residency unknown: {c.residency_unknown or 'not readable'}")
    elif c.sample_files == 0:
        return " · ".join([*words, "no file measured"])
    else:
        sample = (
            "" if c.sample_files is None else f", over {c.sample_files:,} sampled files"
        )
        words.append(
            f"{c.residency_before_pct:.3g}% resident on the first node that "
            f"measured a file{sample}"
        )
    if c.residency_min_pct is None or c.residency_max_pct is None:
        words.append("min and max over nodes not known")
    else:
        words.append(
            f"min {c.residency_min_pct:.3g}% and max {c.residency_max_pct:.3g}% "
            "over nodes"
        )
    return " · ".join(words)


def _span(rep: ExplorerRepeat, c: ClientCounters) -> int | None:
    """Return the time between the two client readings that counted entry `c`
    of `rep`: its `interval_ns`, else, in a record written before PRISM recorded
    it, the `interval_ns` of its node's `node_counters`, which the runner reads
    just after each client reading, so the two windows span about the same
    time, else None. Raises nothing."""
    if c.interval_ns:
        return c.interval_ns
    return next(
        (
            n.interval_ns
            for n in rep.node_counters or []
            if n.node == c.node and n.interval_ns
        ),
        None,
    )


def _scans(rep: ExplorerRepeat) -> ScanUse | None:
    s = rep.scans
    if s is None:
        return None
    md = s.md_ops_per_s
    counted = [
        (c.rpc_ops, client_span(c, rep.node_counters))
        for c in rep.client or []
        if c.op_class == "metadata" and c.rpc_ops is not None
    ]
    if counted and rpcs_counted(rep.client) and all(span for _, span in counted):
        md = sum(ops * 10**9 / span for ops, span in counted if span)
    return ScanUse(
        scan_rate=op_rate(s.scan_rate, "scans/s"),
        scans_per_s=op_rate(s.scans_per_s, "scans/s"),
        due=s.due,
        done=s.done,
        not_started=s.due - s.done,
        entries=s.entries,
        response=(
            dur(s.response.p50_ns),
            dur(s.response.p90_ns),
            dur(s.response.p99_ns),
        ),
        per_entry=(
            dur(s.per_entry.p50_ns),
            dur(s.per_entry.p90_ns),
            dur(s.per_entry.p99_ns),
        ),
        md_ops_per_s="-" if md is None else op_rate(md, "calls/s"),
    )


def _scan_calls(
    client: list[ClientCounters], node_counters: list[NodeCounters]
) -> list[ScanCalls] | None:
    """Return the directory-listing ops of each entry of `client`, in its order,
    each op's calls per second over the `client_span` of the entry's readings,
    which reads `node_counters` when the entry has no `interval_ns`, or None
    when no entry holds `per_call`."""
    found = [(c, p) for c in client if (p := c.per_call) is not None]
    if not found:
        return None
    return [
        ScanCalls(
            node=c.node,
            op=op,
            calls_per_s=op_rate(
                n.calls_per_s
                if (span := client_span(c, node_counters)) is None
                or (k := (c.calls or {}).get(op)) is None
                else k.ops * 10**9 / span,
                "calls/s",
            ),
            entries_per_call=f"{n.entries_per_call:,.1f}",
            bytes_per_call=_iec(n.bytes_recv_per_call),
            rtt=dur(n.rtt_per_call_ns),
            execute=dur(n.execute_per_call_ns),
        )
        for c, per_call in found
        for op, n in per_call.items()
    ]


def _over_time(
    rep: ExplorerRepeat, judged: Literal["throughput_bps", "ops_per_s"]
) -> tuple[
    IntervalRecord | None, list[Literal["throughput", "ops"]], str, list[int] | None
]:
    """Return what Over time draws for repeat `rep`, whose cell is judged by rate
    `judged`: the 100 ms series, the rate charts drawn from it, in order, one
    sentence that names the charts left out and why, "" when none is, and
    `FIO_LOG`, None except on the `all` repeat of a fio phase.

    - A fio phase has no 100 ms series. Its log, and the reason an empty one
      gives, are `fio_log`'s.
    - A benchmark that `time_allowed` rejects, as `checkpoint.*`, draws no
      series, since its ops can span many intervals, and so only its slow ops.
      `workflow.*`, which `time_allowed` also rejects, keeps its series on the
      job page while the drawer leaves it out.
    - Any other benchmark draws throughput when the phase moved bytes and
      `ALLOWED` lets the benchmark chart a bytes rate, then ops per second,
      unless `unranked_reason` refuses the phase's op rate or the cell is a
      `data.*` cell judged by throughput.
    """
    s = rep.summary
    if s.scenario == "fio.job" and s.direction == "all":
        log, why = fio_log(rep.bytes_per_s, rep.throughput_steady_gap, s.wall_ns)
        return None, [], f"{why}." if why else "", log
    if not (time_allowed(s.scenario) or s.scenario.startswith("workflow.")):
        why = (
            "Throughput, ops per second, and interval p50 and p99 are not drawn "
            "for checkpoint benchmarks, whose saves and loads can span many "
            "intervals, so these lines cannot show a stall inside one."
        )
        return None, [], why, None
    series = rep.intervals
    if series is None:
        return None, [], "", None
    rates: list[Literal["throughput", "ops"]] = []
    if s.bytes and "throughput_bps" in ALLOWED.get(s.scenario, {"throughput_bps"}):
        rates.append("throughput")
    unranked = unranked_reason(
        "ops_per_s",
        s.ops,
        s.bytes,
        s.latency_p50_ns,
        s.latency_max_ns,
        series.width_ns,
    )
    if unranked is not None:
        why = unranked
        if unranked == "the median op takes longer than an interval":
            why += ", so each op counts only in the interval it ends in"
        return series, rates, f"Ops per second is not drawn: {why}.", None
    if s.scenario.startswith("data.") and judged == "throughput_bps":
        big = size_label(IOPS_OP_BYTES)
        why = f"files of {big} or more are judged by throughput"
        return series, rates, f"Ops per second is not drawn: {why}.", None
    return series, [*rates, "ops"], "", None


def _nfs(found: Iterable[dict[str, NfsCalls]]) -> list[NfsUse] | None:
    """Return the NFS ops of the per-op counters `found` with calls, summed by op
    name, empty when no counter holds a call, or None when `found` is empty."""
    held = list(found)
    if not held:
        return None
    calls: dict[str, list[NfsCalls]] = {}
    for counters in held:
        for op, n in counters.items():
            calls.setdefault(op, []).append(n)
    rows = []
    for op, ns in sorted(calls.items()):
        ops = sum(n.ops for n in ns)
        if not ops:
            continue
        rows.append(
            NfsUse(
                op=op,
                calls=ops,
                rtt=dur(sum(n.rtt_sum_ns for n in ns) / ops),
                execute=dur(sum(n.execute_sum_ns for n in ns) / ops),
                bytes_per_call=_iec(sum(n.bytes_sent + n.bytes_recv for n in ns) / ops),
                errors=sum(n.errors for n in ns),
            )
        )
    return rows


def _nfs_unread(readings: _NodeReadings) -> set[int]:
    """Return each node of `readings` with a mount state of an NFS mount
    (`nfs_state`) whose `client` entries for that mount hold no per-op calls,
    as when its per-op counters fell between the readings. Raises nothing."""
    read = {(c.node, c.target) for c in readings.client or [] if c.calls is not None}
    return {
        m.node
        for m in readings.mount_state or []
        if nfs_state(m) and (m.node, m.target) not in read
    }


def _llite(client: list[ClientCounters]) -> list[LliteUse] | None:
    """Return the llite counters in `client` summed over its nodes, by name, or
    None when no entry holds `llite`."""
    held = [c.llite for c in client if c.llite is not None]
    if not held:
        return None
    found: dict[str, list[LliteCount]] = {}
    for llite in held:
        for name, n in llite.items():
            found.setdefault(name, []).append(n)
    rows = []
    for name, counts in sorted(found.items()):
        samples = sum(n.samples for n in counts)
        sizes = [n.bytes for n in counts if n.bytes is not None]
        times = [n.time_ns for n in counts if n.time_ns is not None]
        rows.append(
            LliteUse(
                counter=name,
                samples=samples,
                bytes_per_sample=_iec(sum(sizes) / samples) if sizes else "-",
                time_per_sample=dur(sum(times) / samples) if times else "-",
            )
        )
    return rows


def _locks(client: list[ClientCounters], cut: bool) -> list[LockUse] | None:
    """Return the Lustre lock namespaces of each entry of `client`, in its order,
    by name, or None when no entry holds `ldlm`. With `cut`, each entry keeps only
    its namespace with the most locks, an unknown count below every count, ties
    by name."""
    rows: list[LockUse] = []
    for c in client:
        namespaces = (c.ldlm or {}).items()
        shown = (
            sorted(
                namespaces,
                key=lambda item: (
                    item[1].lock_count is None,
                    -(item[1].lock_count or 0),
                    item[0],
                ),
            )[:1]
            if cut
            else sorted(namespaces)
        )
        rows.extend(
            LockUse(
                node=c.node,
                namespace=name,
                locks=_int_cell(ns.lock_count),
                lru_size=_int_cell(ns.lru_size),
                unused=_int_cell(ns.lock_unused_count),
                max_age=dur(ns.lru_max_age_ns),
                max_rpcs_in_flight=_int_cell(
                    (c.mdc_max_rpcs_in_flight or {}).get(name)
                ),
            )
            for name, ns in shown
        )
    return rows or None


def _causes(
    readings: _NodeReadings,
    fs_type: str,
    wire_per_op: float | None,
    targets: list[TargetInfo],
    node_order: dict[int, int] | None,
) -> CausesView | None:
    """Return the `CausesView` of `readings`, or None when they have no
    `mount_state`. Its metadata depth and retransmits read `?` when a node
    of an NFS mount (`nfs_state`) has no counters of an op class, as when its
    per-op counters fell between the readings, so a node that was not read never
    drops out of the largest depth or the sum. With `node_order`, as
    `_shown_rows` takes it, its per-node rows keep only those nodes, and each
    of their mounts keeps only its first transport and object storage client."""
    mount_state = readings.mount_state
    if mount_state is None:
        return None
    client = readings.client or []
    read = {(c.node, c.target, c.op_class) for c in client}
    unread = {
        k
        for m in mount_state
        if nfs_state(m)
        for k in ("metadata", "data")
        if (m.node, m.target, k) not in read
    }
    depths = [
        (c.rpc_depth_mean, c.node)
        for c in client
        if c.op_class == "metadata" and c.rpc_depth_mean is not None
    ]
    depth = max(depths, default=None)
    md_depth = "-" if depth is None else f"{depth[0]:.2f} on node {depth[1]}"
    retrans = [c.rpc_retrans for c in client if c.rpc_retrans is not None]
    retrans_cell = f"{sum(retrans):,}" if retrans else "-"
    if "metadata" in unread:
        md_depth = "?"
    if unread:
        retrans_cell = "?"
    events: Counter[str] = Counter()
    for m in mount_state:
        events.update(m.events or {})
    states = [
        (m, targets[m.target or 0].path) for m in _shown_rows(mount_state, node_order)
    ]
    with_transports = [(m, path) for m, path in states if m.transports is not None]
    with_osc = [(m, path) for m, path in states if m.osc is not None]
    limit = 1 if node_order is not None else None
    readers: list[MountState | NodeCounters] = [
        *mount_state,
        *(readings.node_counters or []),
    ]
    bare = [t for t in fs_type.split(",") if fs_client(t) is None]
    return CausesView(
        wire_per_op="-" if wire_per_op is None else per_op(wire_per_op),
        md_depth=md_depth,
        retrans=retrans_cell,
        state_ops=_nfs(m.state_calls for m in mount_state if m.state_calls is not None),
        events={k: n for k, n in events.items() if n} or None,
        transports=[
            TransportUse(
                node=m.node,
                target=path,
                transport=f"{t.proto} #{i}",
                sends=_int_cell(t.sends),
                slots_per_send="-" if t.slots_mean is None else f"{t.slots_mean:.1f}",
                backlog_per_send=(
                    "-" if t.backlog_mean is None else f"{t.backlog_mean:.2f}"
                ),
                bad_xids=_int_cell(t.bad_xids),
                connects=_int_cell(t.connects),
            )
            for m, path in with_transports
            for i, t in sorted(
                enumerate(m.transports or []),
                key=lambda it: transport_load(it[1]),
                reverse=True,
            )[:limit]
        ]
        if with_transports
        else None,
        osc=[
            OscUse(
                node=m.node,
                target=path,
                osc=name,
                grant=f"{_size(o.grant_bytes_before)} -> {_size(o.grant_bytes_after)}",
                avail=f"{_size(o.avail_bytes_before)} -> {_size(o.avail_bytes_after)}",
            )
            for m, path in with_osc
            for name, o in sorted(
                (m.osc or {}).items(),
                key=lambda kv: (
                    kv[1].avail_bytes_after is None,
                    kv[1].avail_bytes_after or 0,
                ),
            )[:limit]
        ]
        if with_osc
        else None,
        space=[_space(m, path) for m, path in states],
        nodes=[
            line
            for n in _shown_rows(readings.node_counters or [], node_order)
            if (line := _node_line(n))
        ],
        unread=[
            f"node {x.node} {k}: {why}"
            for x in _shown_rows(readers, node_order)
            for k, why in sorted(x.unread.items())
        ],
        caption=f"No NFS or Lustre client counters on {', '.join(bare)}."
        if bare
        else "",
    )


def _space(m: MountState, target: str) -> SpaceUse:
    """Return the `SpaceUse` of mount `m` of `target`."""
    inodes, avail = space_change(m)
    after = m.statfs_after
    return SpaceUse(
        node=m.node,
        target=target,
        inodes_free_change=inodes,
        avail_change=avail,
        inodes_free="?" if after is None else f"{after.inodes_free:,}",
        avail="?" if after is None else _iec(after.avail_bytes),
    )


def _node_line(n: NodeCounters) -> str:
    """Return node `n`'s dentry cache before and after its phase and its memory
    cgroup, as `node 0: dentries 152,034 -> 171,220 (unused 120,001 -> 133,540,
    negative 3,012 -> 3,890); memory.max 64 GiB, current 3 GiB -> 3.5 GiB, peak
    4 GiB; memory.events max +0, oom_kill +0`, each part only when read, or
    empty when neither is."""
    parts = []
    a, b = n.dentries_before, n.dentries_after
    if a is not None and b is not None:
        parts.append(
            f"dentries {a.dentries:,} -> {b.dentries:,} (unused "
            f"{a.dentries_unused:,} -> {b.dentries_unused:,}, negative "
            f"{a.dentries_negative:,} -> {b.dentries_negative:,})"
        )
    if (cg := n.memory_cgroup) is not None:
        before = _iec(cg.memory_current_before_bytes)
        words = [
            f"memory.max {memory_max(cg)}",
            f"current {before} -> {_iec(cg.memory_current_after_bytes)}",
        ]
        if cg.memory_peak_bytes is not None:
            words.append(f"peak {_iec(cg.memory_peak_bytes)}")
        events = ", ".join(f"{k} +{v:,}" for k, v in cg.memory_events.items())
        parts.append(f"{', '.join(words)}; memory.events {events}")
    return f"node {n.node}: {'; '.join(parts)}" if parts else ""


def _int_cell(n: int | None) -> str:
    return "-" if n is None else f"{n:,}"


def _size(n: int | None) -> str:
    return "?" if n is None else _iec(n)
