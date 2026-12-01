# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""CPU policy readings: a site's collector reads the cgroups above a job's cgroup
namespace root at two polls around the job, and `prism report` takes the hidden
allocation from them only when every check passes, and proves that it held for
the whole phase only when the collector states since when the limits held.
Throttled time and CPU use never change it."""

import contextlib
import errno
import hashlib
import io
import json
import os
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from support.fakes import HeldClock
from support.policy import site
from support.ranks import HANG_S
from support.records import T0, make_phase, make_record
from test_summary import NO_QUOTA, agent_doc

from prism_bench import export
from prism_bench.cli import main
from prism_bench.record import SideFile
from prism_bench.remote import policy as policy_module
from prism_bench.remote.policy import (
    Collector,
    PolicyReading,
    job_nodes,
    load_readings,
    reading_path,
)
from prism_bench.sites.profile import MAX_COLLECTOR_S, CpuPolicy

SECOND = 10**9
ABSENT = "absent"
"""A file text that marks the file as not there."""

Doc = dict[str, Any]
Change = Callable[[Doc, Doc], None]
SEC = timedelta(seconds=1)
NO_LIMIT = "max 100000"
FILES = ("cpu.max", "cpu.max.burst", "cpuset.cpus.effective", "cpu.weight")
HIDDEN = (
    "effective_cpus at most 112 CPUs "
    "(configured allocation hidden above the namespace root)"
)
UNVERIFIED = "collector unverified without --site"
INODE = 4026532451
"""The inode number of the namespace root that the ranks record and the
collector reads."""
OWN_INODE = 4026532460
"""The inode number of the rank's own cgroup, which the ranks record and a
collector whose levels reach it reads."""
HINT = (
    "; to decide it, configure a cpu_policy collector whose readings reach "
    "each rank's namespace root or own cgroup and state since when their "
    "limits held, and give its site profile to prism report as --site "
    "(docs/remote.md#cpu-policy)"
)
"""What the text of a sweep stopped at an unproved allocation says after it."""
V1_READ = "cgroup v1 quota read"
LAYOUT_HINT = (
    "; no cpu_policy collector reads a cgroup v1 quota or a host without "
    "cgroups, so to decide it, run where the CPU limits are cgroup v2 limits "
    "and configure a cpu_policy collector (docs/remote.md#cpu-policy)"
)
"""What the text says after it in place of `HINT` when the allocation is
unproved on a layout that no collector reads."""
WRITTEN_HINT = (
    "; a limit file of a cgroup that a rank watches was written while it ran, "
    "so to decide it, run the sweep again where nothing writes those files "
    "(docs/remote.md#cpu-policy)"
)
"""What the text says after it in place of `HINT` when a rank's watch saw a
write to a limit file."""
WATCH_HINT = (
    "; each rank needs an inotify watch of its cgroups that loses no event, so to "
    "decide it, run the sweep again on Linux with cgroup v2, where "
    "fs.inotify.max_user_instances leaves one instance and "
    "fs.inotify.max_user_watches one watch per watched file for each rank on a "
    "node, and fs.inotify.max_queued_events is above the events that a rank's "
    "watch queues in one phase (docs/remote.md#cpu-policy)"
)
"""What the text says after it in place of `HINT` when a rank recorded no
watch."""
MOVED_HINT = (
    "; a process was moved into or out of a rank's own cgroup while it ran, so "
    "to decide it, run the sweep again where nothing moves the ranks or their "
    "agents between cgroups (docs/remote.md#cpu-policy)"
)
"""What the text says after it in place of `HINT` when a rank moved between
cgroups."""


def collect_due(
    policy: CpuPolicy,
    directory: Path,
    attempts: Iterable[tuple[str, int, Sequence[str], bool]],
) -> list[PolicyReading]:
    """Run the collector of `policy` for each reading that the campaign dir
    `directory` lacks with one `Collector`, start then close, and return the
    readings taken."""
    collector = Collector()
    collector.start(policy, directory, attempts)
    return collector.close()


def at(minutes: float) -> datetime:
    """The time `minutes` after T0."""
    return T0 + timedelta(minutes=minutes)


def level(
    path: str,
    quota: str | None = "max 100000",
    burst: str | None = "0",
    cpuset: str | None = "0-111",
    weight: str | None = "100",
    shared: bool | None = False,
) -> Doc:
    """One level of a `prism.cpu_policy/v1` document, each file text `ABSENT`
    for a file that is not there, None for one that could not be read."""

    def file(text: str | None) -> Doc:
        if text == ABSENT:
            return {"exists": False, "text": None}
        return {"exists": True, "text": text}

    return {
        "path": path,
        "shared": shared,
        "cpu.max": file(quota),
        "cpu.max.burst": file(burst),
        "cpuset.cpus.effective": file(cpuset),
        "cpu.weight": file(weight),
    }


def policy_doc(
    node: str,
    pod: str,
    root: str,
    read_from: datetime,
    read_to: datetime,
    since: datetime | None = None,
) -> Doc:
    """What a collector of a container host prints for `node`: the levels from
    the host root to the container scope that is the job's namespace root,
    with the pod slice's `cpu.max` `pod` and the scope's `root`, read from
    `read_from` to `read_to`, and with `since` its statement that no limit
    changed since then."""
    stated = {}
    if since is not None:
        stated = {
            "unchanged_since_ns": int(since.timestamp()) * SECOND
            + since.microsecond * 1000,
            "stability_source": "scheduler fixes job cgroup limits",
        }
    return stated | {
        "schema": "prism.cpu_policy/v1",
        "node": node,
        "read_from": read_from.isoformat(),
        "read_to": read_to.isoformat(),
        "identity": {"container": "ctr1", "restarts": 0},
        "levels": [
            level("/", ABSENT, ABSENT, "0-111", ABSENT, shared=True),
            level("/pods.slice", weight="6000", shared=True),
            level("/pods.slice/pod1.slice", quota=pod, weight="200"),
            level("/pods.slice/pod1.slice/ctr1.scope", quota=root, weight="1"),
        ],
        "root_inode": INODE,
    }


def cpu_max(text: str) -> Doc:
    """The record's `cpu_max` of a `cpu.max` file text, `ABSENT` for none."""
    if text == ABSENT:
        return {"quota_us": None, "period_us": None}
    quota, period = text.split()
    return {
        "quota_us": None if quota == "max" else int(quota),
        "period_us": int(period),
    }


HOUR_BEFORE = T0 - timedelta(hours=1)
"""When the limits of every collector's statement last changed, unless a case
says otherwise."""


@dataclass(frozen=True)
class Side:
    """One run of the CPU check: a sweep of 1 and 2 agents, 3 repeats each, of
    one rank on each host of `hosts`, each in a cgroup namespace whose root's
    `cpu.max` is that host's entry of `roots`, and the readings of its
    collector. `pod` is the pod slice's `cpu.max`, `allowed` the rank's CPU
    affinity, `steps` each agent's steps, `busy` and `throttled` its
    diagnostics, `forged` a `cpu_policy` its raw files hold, `ancestors` and
    `ns_root` its `cpu_max_ancestors` and `cgroup_ns_root` where they differ
    from a namespace root right above its cgroup, and `change` edits the first
    and the last document of each host. `collector` is `ok`, `failed`, `timed
    out`, `invalid`, `first only`, or `none`. The readings are of attempt
    `attempt`, and `retry` adds another attempt, its number and the times of
    its first and last readings, whose pod slice has a 2-CPU quota.
    `between` edits the first document of each host into the first reading
    of another job on that host, read halfway through the bracket. The
    collector names each node by its entry of `hosts`, and the records give
    each node the hostname of `recorded`, `hosts` when None, and the
    scheduler's node name of `names`, none when None. The steady phase starts
    `startup` seconds after its record. With `v1` the rank read its quotas
    from a cgroup v1 hierarchy. Each rank records `inode` as its namespace
    root's `cgroup_root_inode` and `own_inode` as its own `cgroup_inode`,
    none when None, and each node's wall clock lies `clock` from the
    record's, unbounded when None. The last document of the run's own
    readings states that no limit changed since `since`, and the first one
    since an hour before T0, only the first one with `first_since`, neither
    when None, and each phase has the skew bound `skew_ns`. The last reading
    starts `last_after` after the last record's steady phase ends, two
    minutes after `minute` when None. With `reach`, the collector reads on to
    the rank's own cgroup and names its inode: below the namespace root for a
    rank inside one, and, for a rank that read every ancestor, the levels of
    its own `0::/job/task` chain in place of the container's. Without it, the
    levels stop at the container scope, as the example collector's do. `own`
    is the `cpu.max` of the rank's own cgroup. `writes` is the `limit_writes`
    of each raw doc, the writes the rank's watch saw to the limit files of the
    levels it sees, None when it armed no watch, and `ABSENT` for none of the
    watch's keys, as an older build writes. With a count, `shares`, `procs`,
    and `listed` are its `share_writes`, `procs_writes`, and `procs_listed`,
    and with None they are None too, as the rank writes them. `held` is its
    `limits_held`, absent when None."""

    pod: str = "400000 100000"
    allowed: int = 112
    steps: int = 1500
    busy: float = 9.4
    throttled: int = 0
    forged: Doc | None = None
    change: Change | None = None
    collector: str = "ok"
    hosts: tuple[str, ...] = ("h0",)
    roots: tuple[str, ...] = (NO_LIMIT,)
    ancestors: tuple[Doc | None, ...] | None = None
    ns_root: bool = True
    attempt: int = 1
    retry: tuple[int, datetime, datetime] | None = None
    between: Change | None = None
    recorded: tuple[str, ...] | None = None
    names: tuple[str, ...] | None = None
    startup: int = 0
    v1: bool = False
    inode: int | None = INODE
    own_inode: int | None = OWN_INODE
    clock: tuple[int, int] | None = (0, 0)
    since: datetime | None = HOUR_BEFORE
    skew_ns: int = 0
    first_since: bool = False
    last_after: timedelta | None = None
    reach: bool = True
    own: str = NO_LIMIT
    writes: int | str | None = 0
    held: bool | None = None
    procs: int = 0
    listed: bool = True
    shares: int = 0


def write_side(root: Path, name: str, side: Side, minute: int) -> list[str]:
    """Write the records of `side` under `root/name` and return their job ids.
    The records start one second apart from `minute` and each runs 60 s, so
    every one runs from `minute` + 5 s to `minute` + 60 s."""
    out = root / name
    out.mkdir()
    jobs: list[str] = []
    for agents in (1, 2):
        for i in range(3):
            start = T0 + timedelta(minutes=minute, seconds=len(jobs))
            run_id = f"agent.session-{start:%Y%m%dT%H%M%SZ}-00000000"
            jobs.append(job_id := f"{name}-{agents}-{i}")
            (out / f"{run_id}-agent").mkdir()
            kept = []
            for rank, text in enumerate(side.roots):
                doc = agent_doc([side.steps] * agents)
                ancestors = side.ancestors or (cpu_max(text), None)
                doc["cpu"] |= {
                    "busy_pct": side.busy,
                    "allowed_cpus": side.allowed,
                    "cpu_max": cpu_max(side.own),
                    "cpu_max_ancestors": list(ancestors),
                    "cgroup": "0::/job/task",
                    "cgroup_ns_root": side.ns_root,
                    "throttled_local_us": side.throttled,
                }
                if side.inode is not None:
                    doc["cpu"]["cgroup_root_inode"] = side.inode
                if side.own_inode is not None:
                    doc["cpu"]["cgroup_inode"] = side.own_inode
                if side.writes != ABSENT:
                    doc["cpu"] |= {
                        "limit_writes": side.writes,
                        "share_writes": None if side.writes is None else side.shares,
                        "procs_writes": None if side.writes is None else side.procs,
                        "procs_listed": None if side.writes is None else side.listed,
                    }
                if side.held is not None:
                    doc["cpu"]["limits_held"] = side.held
                if side.forged is not None:
                    doc["cpu"]["cpu_policy"] = side.forged
                if side.v1:
                    doc["cpu"] |= {
                        "cgroup": "4:cpu,cpuacct:/job/task",
                        "cgroup_layout": "v1",
                        "quota_cgroup": "v1",
                    }
                raw = json.dumps(doc).encode()
                path = f"{run_id}-agent/r{rank}-steady.json"
                (out / path).write_bytes(raw)
                digest = hashlib.sha256(raw).hexdigest()
                kept.append(SideFile(path=path, kind="raw", sha256=digest))
            phase = make_phase(
                [(k, 60 * SECOND, 0, side.steps * agents) for k in range(len(kept))],
                name="steady",
                started_at=start + timedelta(seconds=side.startup),
                skew_bound_ns=side.skew_ns,
            )
            r = make_record(
                phase,
                scenario="agent.session",
                job_id=job_id,
                params={"agents_per_rank": agents, "iterations": 30000},
                started_at=start,
            )
            hosts = list(side.recorded or side.hosts)
            ranks = r.ranks.model_copy(
                update={
                    "node_hosts": hosts,
                    "nodes": sorted(hosts),
                    "node_names": list(side.names or ()),
                }
            )
            end = r.finished_at + timedelta(seconds=side.startup)
            clocks = None if side.clock is None else [side.clock] * len(hosts)
            timing = r.timing.model_copy(update={"node_clock_ns": clocks})
            r = r.model_copy(
                update={
                    "side_files": kept,
                    "ranks": ranks,
                    "finished_at": end,
                    "timing": timing,
                }
            )
            (out / f"{run_id}.json").write_text(r.model_dump_json())
    return jobs


READ_DOC = 'cat "$0/$1/doc.json"'
"""The script of the fake collector that `collect` runs for a `Side` whose
collector is `ok` or `first only`: it prints the node's document."""


def collector_site(root: Path) -> list[str]:
    """The `--site` argv of a site profile under `root` whose collector is the
    one `collect` runs under `root` for a collector of `ok` or `first only`."""
    return site(root, ["sh", "-c", READ_DOC, str(root / "docs"), "{node}"])


def collect(root: Path, name: str, side: Side, jobs: list[str], minute: int) -> None:
    """Run a fake collector for `jobs` as two polls of `prism remote status`
    run it: one that sees the jobs' nodes, which reads a minute before the
    first job starts at `minute`, then one that sees their exit codes, two
    minutes after it."""
    if side.collector == "none":
        return
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    script = {
        "ok": READ_DOC,
        "first only": READ_DOC,
        "failed": "echo no such pod >&2; exit 3",
        "timed out": "exec sleep 5",
        "invalid": "echo '{}'",
    }[side.collector]
    argv = ["sh", "-c", script, str(docs), "{node}"]
    timeout_s = 0.1 if side.collector == "timed out" else MAX_COLLECTOR_S
    policy = CpuPolicy(collector=argv, timeout_s=timeout_s)
    hosts = list(side.hosts)

    def poll(
        attempt: int,
        exited: bool,
        docs_of: Callable[[str], Doc],
        of: list[str] = jobs,
    ) -> None:
        for host in hosts:
            (docs / host).mkdir(exist_ok=True)
            (docs / host / "doc.json").write_text(json.dumps(docs_of(host)))
        collect_due(policy, root, [(j, attempt, hosts, exited) for j in of])

    roots = dict(zip(side.hosts, side.roots))
    if side.retry is not None:
        number, began, ended = side.retry

        def retried(host: str, t: datetime) -> Doc:
            return policy_doc(host, "200000 100000", roots[host], t, t)

        poll(number, False, lambda h: retried(h, began))
        poll(number, True, lambda h: retried(h, ended))
    pairs = {}
    last_at = at(minute + 2)
    if side.last_after is not None:
        steady_end = T0 + timedelta(minutes=minute, seconds=len(jobs) - 1 + 60)
        last_at = steady_end + timedelta(seconds=side.startup) + side.last_after
    for host in hosts:
        first = policy_doc(
            host,
            side.pod,
            roots[host],
            at(minute - 1),
            at(minute - 1) + SEC,
            None if side.since is None and not side.first_since else HOUR_BEFORE,
        )
        last = policy_doc(
            host,
            side.pod,
            roots[host],
            last_at,
            last_at + SEC,
            None if side.first_since else side.since,
        )
        visible = side.ancestors is not None and None not in side.ancestors
        if side.reach and visible:
            for doc in (first, last):
                _reach(doc, side)
        if side.change is not None:
            side.change(first, last)
        pairs[host] = (first, last)
    middle = {}
    if side.between is not None:
        for host in hosts:
            doc = json.loads(json.dumps(pairs[host][0]))
            doc["read_from"] = doc["read_to"] = at(minute + 0.5).isoformat()
            side.between(doc, doc)
            middle[host] = doc
    if side.reach and not visible:
        for doc in [*middle.values(), *(d for pair in pairs.values() for d in pair)]:
            _reach(doc, side)
    if side.between is not None:
        poll(1, False, lambda h: middle[h], [f"{name}-other"])
    poll(side.attempt, False, lambda h: pairs[h][0])
    if side.collector == "first only":
        return
    poll(side.attempt, True, lambda h: pairs[h][1])


def _quota_text(cpu: Doc | None) -> str:
    """The `cpu.max` file text of the record's `cpu_max` form `cpu`."""
    assert cpu is not None
    if cpu["period_us"] is None:
        return ABSENT
    quota = "max" if cpu["quota_us"] is None else cpu["quota_us"]
    return f"{quota} {cpu['period_us']}"


def _reach(doc: Doc, side: Side) -> None:
    """Extend the levels of `doc` to the rank's own cgroup `task`, with the
    `cpu.max` `side.own` and the inode `OWN_INODE`: one level below the namespace root for a rank right
    below it, on the namespace root's effective cpuset, which a child
    inherits, or, for a rank that read every ancestor of `0::/job/task`, its
    own chain from the host root, `/job` with the quota of its one ancestor."""
    doc["root_inode"] = OWN_INODE
    if side.ancestors is not None and None not in side.ancestors:
        (parent,) = side.ancestors
        doc["levels"][1:] = [
            level("/job", _quota_text(parent)),
            level("/job/task", side.own),
        ]
        return
    root = doc["levels"][-1]
    cpuset = root["cpuset.cpus.effective"]["text"]
    doc["levels"].append(level(root["path"] + "/task", side.own, cpuset=cpuset))


def report(
    tmp_path: Path,
    full: Side,
    half: Side,
    policy: bool = True,
    named: bool | None = None,
) -> Doc:
    """Run `prism report` on both runs of the CPU check, with the readings of
    their collectors in `tmp_path/policy` when `policy`, and `--site` naming
    the site profile of their collector when `named`, which is `policy` when
    None, and return the text it prints and its summary."""
    for name, side, minute in (("full", full, 0), ("half", half, 10)):
        jobs = write_side(tmp_path, name, side, minute)
        collect(tmp_path, name, side, jobs, minute)
    out = tmp_path / "out"
    argv = ["report", "--run", f"full={tmp_path / 'full'}"]
    argv += ["--run", f"half={tmp_path / 'half'}", "--out", str(out)]
    if policy:
        argv += ["--policy", str(tmp_path / "policy")]
    if policy if named is None else named:
        argv += collector_site(tmp_path)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        assert main(argv) == 0
    return {
        "text": text.getvalue(),
        "summary": json.loads((out / "summary.json").read_text()),
    }


def edit(index: int, name: str, text: str | None, which: str = "both") -> Change:
    """Set the file `name` of level `index` to `text` in the first, the last, or
    both documents, `ABSENT` for no file and None for an unread one."""

    def change(first: Doc, last: Doc) -> None:
        docs = {"first": [first], "last": [last], "both": [first, last]}[which]
        for doc in docs:
            if text == ABSENT:
                doc["levels"][index][name] = {"exists": False, "text": None}
            else:
                doc["levels"][index][name] = {"exists": True, "text": text}

    return change


def on(host: str, change: Change) -> Change:
    """Apply `change` to the documents of `host` only."""

    def changed(first: Doc, last: Doc) -> None:
        if first["node"] == host:
            change(first, last)

    return changed


def both(*changes: Change) -> Change:
    def changed(first: Doc, last: Doc) -> None:
        for change in changes:
            change(first, last)

    return changed


def read(which: str, read_from: datetime, read_to: datetime) -> Change:
    """Set when the first or the last document was read."""

    def change(first: Doc, last: Doc) -> None:
        doc = first if which == "first" else last
        doc["read_from"], doc["read_to"] = read_from.isoformat(), read_to.isoformat()

    return change


def restart(first: Doc, last: Doc) -> None:
    last["identity"]["restarts"] = 1


def no_identity(first: Doc, last: Doc) -> None:
    first["identity"] = last["identity"] = {}


def no_root(first: Doc, last: Doc) -> None:
    for doc in (first, last):
        doc["levels"].pop(0)


def host_path(first: Doc, last: Doc) -> None:
    for doc in (first, last):
        doc["levels"][0]["path"] = "/host"


def other_pod(first: Doc, last: Doc) -> None:
    last["levels"][2]["path"] = "/pods.slice/pod2.slice"
    last["levels"][3]["path"] = "/pods.slice/pod2.slice/ctr1.scope"


def scope_gone(first: Doc, last: Doc) -> None:
    """What a collector whose scope dir is gone reads: the files below the
    pods slice are absent."""
    for doc in (first, last):
        for index in (2, 3):
            for name in FILES:
                doc["levels"][index][name] = {"exists": False, "text": None}


def root_only(first: Doc, last: Doc) -> None:
    for doc in (first, last):
        del doc["levels"][1:]


def skipped_level(first: Doc, last: Doc) -> None:
    for doc in (first, last):
        del doc["levels"][2]


def root_twice(first: Doc, last: Doc) -> None:
    """A second host root level with a 1-CPU quota below the first."""
    for doc in (first, last):
        doc["levels"].insert(1, level("/", quota="100000 100000"))


def dotted_path(first: Doc, last: Doc) -> None:
    for doc in (first, last):
        doc["levels"][2]["path"] = "/pods.slice/./pod1.slice"
        doc["levels"][3]["path"] = "/pods.slice/./pod1.slice/ctr1.scope"


def other_node(first: Doc, last: Doc) -> None:
    last["node"] = "h9"


def unreadable(which: str) -> Change:
    return edit(1, "cpu.weight", None, which)


def uncontrolled_root(first: Doc, last: Doc) -> None:
    for name in ("cpu.max", "cpu.max.burst", "cpu.weight"):
        edit(3, name, ABSENT)(first, last)


def contention(first: Doc, last: Doc) -> None:
    edit(1, "cpu.weight", "5000", "last")(first, last)
    first["levels"][2]["shared"] = last["levels"][2]["shared"] = None


def recreated(first: Doc, last: Doc) -> None:
    """Give the last document the inode of a cgroup made anew at the same
    path, as when a job's cgroup is removed and created again."""
    last["root_inode"] = OWN_INODE + 1


def gap(reason: str) -> tuple[None, list[str], str]:
    return None, [f"cpu_policy {reason}", HIDDEN], "effective_cpus unknown"


QUOTA_1 = "100000 100000"
QUOTA_2 = "200000 100000"
QUOTA_8 = "800000 100000"
NO_SCOPE = (NO_QUOTA, None, NO_QUOTA, None)
"""Ancestors whose visible parent was not read."""
CASES: dict[str, tuple[Side, Side, tuple[float | None, list[str], str]]] = {
    "no hidden quota: the affinity": (
        Side(pod=QUOTA_8),
        Side(pod=NO_LIMIT, allowed=4),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "hidden 2-CPU quota two levels up, which may be shared": (
        Side(pod=QUOTA_8),
        Side(pod=NO_LIMIT, change=edit(1, "cpu.max", QUOTA_2)),
        (
            2.0,
            ["cpu quota on level /pods.slice, which may be shared"],
            "effective_cpus differs: 2 vs 8",
        ),
    ),
    "fixed quota, changed contention: same allocation": (
        Side(pod=QUOTA_2),
        Side(pod=QUOTA_2, steps=600, busy=98.0, throttled=4_000_000),
        (2.0, [], ""),
    ),
    "levels stop at the namespace root, no record below: known, not proved held": (
        Side(pod=QUOTA_2),
        Side(pod=QUOTA_2, reach=False),
        (2.0, [], ""),
    ),
    "levels stop at the namespace root, no write below: proved held": (
        Side(pod=QUOTA_2),
        Side(pod=QUOTA_2, reach=False, writes=0),
        (2.0, [], ""),
    ),
    "own quota below levels that stop at the namespace root": (
        Side(pod=QUOTA_2, own=QUOTA_1, reach=False),
        Side(pod=QUOTA_2, own=QUOTA_1, reach=False),
        (1.0, [], ""),
    ),
    "quotas 2 and 8, equal service: distinct allocations": (
        Side(pod=QUOTA_8),
        Side(pod=QUOTA_2),
        (2.0, [], "effective_cpus differs: 2 vs 8"),
    ),
    "weight change and shared quota only warn": (
        Side(pod=QUOTA_8),
        Side(change=contention),
        (
            4.0,
            [
                "cpu quota on level /pods.slice/pod1.slice, which may be shared",
                "cpu.weight changed at /pods.slice",
            ],
            "effective_cpus differs: 4 vs 8",
        ),
    ),
    "namespace root without the cpu controller": (
        Side(pod=QUOTA_8),
        Side(roots=(ABSENT,), change=uncontrolled_root),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "own cgroup is the namespace root": (
        Side(pod=QUOTA_8),
        Side(ancestors=(None,)),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "affinity below every hidden quota: the affinity": (
        Side(pod=QUOTA_8),
        Side(pod=QUOTA_8, allowed=4),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "newest attempt began after the run: the attempt before it": (
        Side(pod=QUOTA_8),
        Side(retry=(2, at(120), at(300))),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "older attempt read outside the bracket: the newest": (
        Side(pod=QUOTA_8),
        Side(attempt=2, retry=(1, at(-120), at(8))),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "older attempt began before the run too, with another quota": (
        Side(pod=QUOTA_8),
        Side(attempt=2, retry=(1, at(-120), at(11))),
        gap("policy changed between readings"),
    ),
    "another job's reading in between saw another quota": (
        Side(pod=QUOTA_8),
        Side(between=edit(2, "cpu.max", QUOTA_2)),
        gap("policy changed between readings"),
    ),
    "another container's reading in between counts for nothing": (
        Side(pod=QUOTA_8),
        Side(between=both(restart, edit(2, "cpu.max", QUOTA_2))),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "another job's reading in between saw another level path": (
        Side(pod=QUOTA_8),
        Side(between=other_pod),
        gap("policy changed between readings"),
    ),
    "another job's reading in between saw another cpuset": (
        Side(pod=QUOTA_8),
        Side(between=edit(3, "cpuset.cpus.effective", "0-63")),
        gap("policy changed between readings"),
    ),
    "another job's reading in between saw a burst": (
        Side(pod=QUOTA_8),
        Side(between=edit(2, "cpu.max.burst", "50000")),
        gap("burst"),
    ),
    "identity changed": (
        Side(pod=QUOTA_8),
        Side(change=restart),
        gap("identity changed"),
    ),
    "a level's path changed": (
        Side(pod=QUOTA_8),
        Side(change=other_pod),
        gap("identity changed"),
    ),
    "quota changed": (
        Side(pod=QUOTA_8),
        Side(change=edit(2, "cpu.max", QUOTA_2, "last")),
        gap("quota changed"),
    ),
    "cpuset shrank": (
        Side(pod=QUOTA_8),
        Side(change=edit(3, "cpuset.cpus.effective", "0-63", "last")),
        gap("cpuset changed"),
    ),
    "burst nonzero": (
        Side(pod=QUOTA_8),
        Side(change=edit(2, "cpu.max.burst", "50000")),
        gap("burst"),
    ),
    "burst in the last reading only": (
        Side(pod=QUOTA_8),
        Side(change=edit(2, "cpu.max.burst", "50000", "last")),
        gap("burst"),
    ),
    "top level not host root": (
        Side(pod=QUOTA_8),
        Side(change=no_root),
        gap("top level not host root"),
    ),
    "top level of the last reading has cpu.max": (
        Side(pod=QUOTA_8),
        Side(change=edit(0, "cpu.max", NO_LIMIT, "last")),
        gap("top level not host root"),
    ),
    "top level path is not /": (
        Side(pod=QUOTA_8),
        Side(change=host_path),
        gap("top level not host root"),
    ),
    "scope dir gone: files below the pods slice absent": (
        Side(pod=QUOTA_8),
        Side(change=scope_gone),
        gap("chain incomplete"),
    ),
    "namespace root's cpu.max gone in the last reading": (
        Side(pod=QUOTA_8),
        Side(change=edit(3, "cpu.max", ABSENT, "last")),
        gap("chain incomplete"),
    ),
    "host root only": (
        Side(pod=QUOTA_8),
        Side(change=root_only, reach=False),
        gap("chain incomplete"),
    ),
    "a level skipped": (
        Side(pod=QUOTA_8),
        Side(change=skipped_level),
        gap("chain incomplete"),
    ),
    "the host root twice": (
        Side(pod=QUOTA_8),
        Side(change=root_twice),
        gap("chain incomplete"),
    ),
    "a path that is not normal": (
        Side(pod=QUOTA_8),
        Side(change=dotted_path),
        gap("output invalid"),
    ),
    "quota 0": (
        Side(pod=QUOTA_8),
        Side(change=edit(2, "cpu.max", "0 100000")),
        gap("output invalid"),
    ),
    "period 0": (
        Side(pod=QUOTA_8),
        Side(change=edit(2, "cpu.max", "max 0")),
        gap("output invalid"),
    ),
    "cpuset range high to low": (
        Side(pod=QUOTA_8),
        Side(change=edit(3, "cpuset.cpus.effective", "111-0")),
        gap("output invalid"),
    ),
    "value unreadable": (
        Side(pod=QUOTA_8),
        Side(change=unreadable("first")),
        gap("value unreadable"),
    ),
    "value unreadable in the last reading only": (
        Side(pod=QUOTA_8),
        Side(change=unreadable("last")),
        gap("value unreadable"),
    ),
    "one reading missing": (
        Side(pod=QUOTA_8),
        Side(collector="first only"),
        gap("reading missing"),
    ),
    "collector failed": (
        Side(pod=QUOTA_8),
        Side(collector="failed"),
        gap("collector failed"),
    ),
    "collector timed out": (
        Side(pod=QUOTA_8),
        Side(collector="timed out"),
        gap("collector timed out"),
    ),
    "output invalid": (
        Side(pod=QUOTA_8),
        Side(collector="invalid"),
        gap("output invalid"),
    ),
    "document of another node": (
        Side(pod=QUOTA_8),
        Side(change=other_node),
        gap("output invalid"),
    ),
    "empty identity": (
        Side(pod=QUOTA_8),
        Side(change=no_identity),
        gap("output invalid"),
    ),
    "walk ends before it began": (
        Side(pod=QUOTA_8),
        Side(change=read("first", at(-1), at(-2))),
        gap("output invalid"),
    ),
    "first reading during startup, before the steady phase": (
        Side(pod=QUOTA_8),
        Side(startup=40, change=read("first", at(10) + 10 * SEC, at(10) + 11 * SEC)),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "first reading after startup, during the steady phase": (
        Side(pod=QUOTA_8),
        Side(startup=40, change=read("first", at(10) + 50 * SEC, at(10) + 51 * SEC)),
        gap("not bracketed"),
    ),
    "first reading after the run": (
        Side(pod=QUOTA_8),
        Side(change=read("first", at(30), at(30) + SEC)),
        gap("not bracketed"),
    ),
    "first reading during the run": (
        Side(pod=QUOTA_8),
        Side(change=read("first", at(10.5), at(10.5) + SEC)),
        gap("not bracketed"),
    ),
    "first reading's walk ends during the run": (
        Side(pod=QUOTA_8),
        Side(change=read("first", at(9), at(10.5))),
        gap("not bracketed"),
    ),
    "last reading before the run": (
        Side(pod=QUOTA_8),
        Side(change=read("last", at(5), at(5) + SEC)),
        gap("not bracketed"),
    ),
    "last reading during the run": (
        Side(pod=QUOTA_8),
        Side(change=read("last", at(10.5), at(10.5) + SEC)),
        gap("not bracketed"),
    ),
    "last reading's walk began during the run": (
        Side(pod=QUOTA_8),
        Side(change=read("last", at(10.5), at(120))),
        gap("not bracketed"),
    ),
    "namespace root quota mismatch": (
        Side(pod=QUOTA_8),
        Side(change=edit(3, "cpu.max", "1600000 100000")),
        gap("namespace root mismatch"),
    ),
    "namespace root period mismatch": (
        Side(pod=QUOTA_8),
        Side(change=edit(3, "cpu.max", "max 50000")),
        gap("namespace root mismatch"),
    ),
    "namespace root cpu.max where the rank saw none": (
        Side(pod=QUOTA_8),
        Side(roots=(ABSENT,), change=edit(3, "cpu.max", NO_LIMIT)),
        gap("namespace root mismatch"),
    ),
    "namespace root cpuset below the affinity": (
        Side(pod=QUOTA_8),
        Side(change=edit(3, "cpuset.cpus.effective", "0-63")),
        gap("namespace root mismatch"),
    ),
    "no readings": (
        Side(pod=QUOTA_8),
        Side(collector="none"),
        (None, [HIDDEN], "effective_cpus unknown"),
    ),
    "a raw file's own verdict counts for nothing": (
        Side(pod=QUOTA_8),
        Side(collector="none", forged={"cpus": 4.0, "reason": None, "warnings": []}),
        (None, [HIDDEN], "effective_cpus unknown"),
    ),
    "a visible ancestor unread: no readings apply": (
        Side(pod=QUOTA_8),
        Side(ancestors=NO_SCOPE),
        (None, [HIDDEN], "effective_cpus unknown"),
    ),
    "no namespace root: no readings apply": (
        Side(pod=QUOTA_8),
        Side(ns_root=False),
        (None, ["effective_cpus ancestor not read"], "effective_cpus unknown"),
    ),
    "quotas read from cgroup v1: no readings of cgroup v2 apply": (
        Side(pod=QUOTA_8),
        Side(v1=True),
        (None, [V1_READ, HIDDEN], "effective_cpus unknown"),
    ),
    "no statement that the limits held: known, not proved": (
        Side(pod=QUOTA_8),
        Side(since=None),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "statement of a change after the run: known, not proved": (
        Side(pod=QUOTA_8),
        Side(since=at(11.5)),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "statement of a change during the run": (
        Side(pod=QUOTA_8),
        Side(since=at(10.5)),
        gap("policy changed between readings"),
    ),
    "every limit visible, last reading saw another quota": (
        Side(pod=QUOTA_8),
        Side(
            ancestors=(cpu_max(NO_LIMIT),), change=edit(2, "cpu.max", QUOTA_2, "last")
        ),
        (None, ["cpu_policy quota changed"], "effective_cpus unknown"),
    ),
    "every limit visible, cgroup made anew at its path": (
        Side(pod=QUOTA_8),
        Side(ancestors=(cpu_max(NO_LIMIT),), own_inode=None, change=recreated),
        (None, ["cpu_policy identity changed"], "effective_cpus unknown"),
    ),
    "every limit visible, cgroup made anew between the readings": (
        Side(pod=QUOTA_8),
        Side(ancestors=(cpu_max(NO_LIMIT),), between=recreated),
        (
            None,
            ["cpu_policy policy changed between readings"],
            "effective_cpus unknown",
        ),
    ),
    "statement before the run that a node clock behind puts inside it": (
        Side(pod=QUOTA_8),
        Side(since=at(10) - SEC, clock=(-10 * SECOND, 0)),
        gap("policy changed between readings"),
    ),
    "statement before the run with the node clock on the record's": (
        Side(pod=QUOTA_8),
        Side(pod=QUOTA_2, since=at(10) - SEC),
        (2.0, [], "effective_cpus differs: 2 vs 8"),
    ),
    "every limit visible, collector failed: what the rank read": (
        Side(pod=QUOTA_8),
        Side(ancestors=(cpu_max(QUOTA_2),), collector="failed"),
        (2.0, ["cpu_policy collector failed"], "effective_cpus differs: 2 vs 8"),
    ),
}
"""Each case: the full run, the half run, and the half run's `effective_cpus`,
its cell caveats, and the confound of the CPU check's rate comparison."""


@pytest.mark.parametrize("case", list(CASES))
def test_hidden_allocation_from_readings(tmp_path: Path, case: str) -> None:
    """The readings give the half run's allocation only when every check holds,
    the lesser of the affinity and every quota, also on a shared level whose
    weight moved. Each failed check leaves the allocation unknown with one
    reason, which the cells, the sweep's levels, the CPU check, and the text
    all show. The sweep, whose levels saw the same CPUs, then states no
    frontier: level 1 is confounded by `allocation unproved` with the reason,
    and each level keeps its verdict. A known allocation whose readings do
    not state that the limits held since before the run, or state a change
    after it, keeps the comparison but gives no frontier, `allocation
    stability unproved`, and a stated change during the run is `policy
    changed between readings`, also where a statement before the run lies
    inside it once the node's clock bound moves it to the record's clock. A
    rank that read every limit whose cgroup the readings show made anew at
    its path, by another inode, between them or in a reading of the same
    container in between, has changed limits. So do levels that stop at the namespace root
    above the rank's own cgroup, whose quota, read by the rank alone, still
    bounds the allocation, and they prove it held only with the rank's
    record of no write below them, else name the missing record. A rank that read every limit keeps what it
    read when its collector failed, but readings that saw another quota leave
    its allocation unknown too. Throttled time and delivered steps change no allocation: a fixed
    quota under more contention keeps its value, and quotas of 2 and 8 CPUs
    that deliver the same steps stay 2 and 8."""
    full, half, (cpus, caveats, confound) = CASES[case]
    below = half.reach or half.writes == 0
    stable = half.since is not None and half.since <= at(10) and below
    o = report(tmp_path, full, half)
    summary = o["summary"]
    cells = [c for c in summary["cells"] if c["target_label"] == "half"]
    # A cell shows the visible value beside the caveat that it is no allocation.
    shown = 112.0 if cpus is None else cpus
    bound = {"median": shown, "min": shown, "max": shown}
    assert [c["effective_cpus"] for c in cells] == [bound, bound]
    assert [c["caveats"] for c in cells] == [caveats, caveats]
    rates = [c for c in summary["comparisons"] if c["metric"] == "ops_per_s"]
    assert [c["confounds"] for c in rates] == [[confound] if confound else []] * 2
    (row,) = [r for r in summary["agent_scaling"] if r["run_name"] == "half"]
    levels = [
        (lv["effective_cpus"], lv.get("cpu_policy"), lv["confound"])
        for lv in row["levels"]
    ]
    reasons = [c.removeprefix("cpu_policy ") for c in caveats if "cpu_policy" in c]
    if cpus is None:
        gap = next(c for c in caveats if c.startswith(("cpu_policy", "effective")))
        unproved = f"allocation unproved: {gap}"
        hint = HINT
        if V1_READ in caveats:
            unproved, hint = "allocation unproved: cgroup v1", LAYOUT_HINT
        assert levels == [(None, reasons or None, unproved)] * 2
        assert row["text"] == f"confounded at 1: {unproved}{hint}"
        assert row["frontier_kind"] == "confounded at 1"
        assert [lv["verdict"] for lv in row["levels"]] == ["pass", "pass"]
    elif reasons:
        unproved = f"allocation unproved: cpu_policy {reasons[0]}"
        assert levels == [([cpus], reasons, unproved)] * 2
        assert row["text"] == f"confounded at 1: {unproved}{HINT}"
    elif not stable:
        unproved = "allocation stability unproved"
        if not below:
            unproved = "allocation unproved: cgroup limit writes not recorded"
        assert levels == [([cpus], None, unproved)] * 2
        assert row["text"] == f"confounded at 1: {unproved}{HINT}"
    else:
        assert levels == [([cpus], None, None)] * 2
        assert f"effective_cpus {cpus:g})" in o["text"]
        assert row["text"].endswith(f" at {cpus:g} CPUs per rank")
    if HIDDEN in caveats:
        assert "effective_cpus at most 112 CPUs" in o["text"]
    after = ", throttled_local_us" if HIDDEN in caveats else ""
    for text in reasons:
        assert f"cpu_policy {text}{after}" in o["text"]


UNPROVED = f"allocation unproved: {HIDDEN}"


@pytest.mark.parametrize(
    ("unread", "levels", "text"),
    [
        (
            2,
            [([2.0], None, None), (None, None, UNPROVED)],
            f"unknown beyond 1 at 2 CPUs per rank; confounded at 2: {UNPROVED}{HINT}",
        ),
        (
            1,
            [
                (None, None, UNPROVED),
                ([2.0], None, f"allocation unproved: level 1 {HIDDEN}"),
            ],
            f"confounded at 1: {UNPROVED}{HINT}",
        ),
    ],
    ids=["level-2-unread", "level-1-unread"],
)
def test_allocation_unproved_at_one_level_stops_the_sweep(
    tmp_path: Path, unread: int, levels: list[Any], text: str
) -> None:
    """Every rank of a 1 and 2 agent sweep saw the same CPUs, and the readings
    give a 2-CPU quota, but the readings of one level's jobs are gone, so
    those records join none and stay unknown. Equal visible facts do not show
    that the level ran with the other level's allocation, so the scan stops at
    the unproved level, whichever level it is, and a level above an unproved
    level 1 names level 1's reason."""
    side = Side(pod=QUOTA_2)
    jobs = write_side(tmp_path, "half", side, 0)
    collect(tmp_path, "half", side, jobs, 0)
    for job in jobs:
        if job.startswith(f"half-{unread}-"):
            shutil.rmtree(tmp_path / "policy" / job)
    out = tmp_path / "out"
    argv = ["report", "--run", f"half={tmp_path / 'half'}", "--out", str(out)]
    with contextlib.redirect_stdout(io.StringIO()):
        policy = ["--policy", str(tmp_path / "policy"), *collector_site(tmp_path)]
        assert main([*argv, *policy]) == 0
    (row,) = json.loads((out / "summary.json").read_text())["agent_scaling"]
    got = [
        (lv["effective_cpus"], lv.get("cpu_policy"), lv["confound"])
        for lv in row["levels"]
    ]
    assert (got, row["text"]) == (levels, text)


LEVEL_KEYS = [
    "busy",
    "cell",
    "confound",
    "degraded",
    "effective_cpus",
    "effective_cpus_bound",
    "efficiency",
    "exhausted",
    "failed_tests",
    "idle_agents",
    "level",
    "marginal",
    "ok_repeats",
    "p99_ratio",
    "pooled_p99_ns",
    "pooled_steps",
    "repeats",
    "slowest_note",
    "slowest_ratio",
    "slowest_resolution",
    "throttled_local_us",
    "unrecorded",
    "unsettled",
    "verdict",
]
"""The keys of an `agent_scaling` level of records without CPU policy readings."""


def test_records_without_readings_render_as_before(tmp_path: Path) -> None:
    """With no readings, `--policy` on an empty dir changes no byte of the
    summary, a level holds the keys it held before readings existed, and the
    cell keeps the caveat of a hidden allocation."""
    (tmp_path / "a").mkdir()
    plain = report(
        tmp_path / "a", Side(collector="none"), Side(collector="none"), False
    )
    (tmp_path / "b" / "policy").mkdir(parents=True)
    given = report(tmp_path / "b", Side(collector="none"), Side(collector="none"))
    assert given["summary"] == plain["summary"]
    levels = [lv for r in plain["summary"]["agent_scaling"] for lv in r["levels"]]
    assert [sorted(lv) for lv in levels] == [LEVEL_KEYS] * 4
    assert [c["caveats"] for c in plain["summary"]["cells"]] == [[HIDDEN]] * 4


def test_report_reads_its_campaign_dirs_readings(tmp_path: Path) -> None:
    """Records below a dir that holds `campaign.json` take the readings in its
    `policy` dir without `--policy`. With `--site` they give the half run's
    4 CPUs. Without it they give no allocation: each cell names the
    unverified collector beside the hidden allocation, and the CPU check's
    rates are confounded by it."""
    found = []
    for name, named in (("site", True), ("no-site", False)):
        root = tmp_path / name
        root.mkdir()
        (root / "campaign.json").write_text("{}")
        o = report(root, Side(pod=QUOTA_8), Side(), policy=False, named=named)
        rates = [c for c in o["summary"]["comparisons"] if c["metric"] == "ops_per_s"]
        cells = [c["caveats"] for c in o["summary"]["cells"]]
        found.append(([c["confounds"] for c in rates], cells))
    assert found == [
        ([["effective_cpus differs: 4 vs 8"]] * 2, [[]] * 4),
        ([["effective_cpus unknown"]] * 2, [[UNVERIFIED, HIDDEN]] * 4),
    ]


@pytest.mark.parametrize("twice", [False, True], ids=["healthy", "key-twice"])
def test_load_readings_skips_a_reading_with_a_key_named_twice(
    tmp_path: Path, twice: bool
) -> None:
    """`load_readings` returns a valid saved reading and skips one that names a key twice."""
    reading = PolicyReading(
        schema="prism.cpu_policy_reading/v1",
        job_id="j1",
        attempt=1,
        node="h0",
        when="first",
        argv_sha256="0" * 64,
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        finished_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
        outcome="failed",
        detail="no such pod",
        doc=None,
    )
    path = reading_path(tmp_path, "j1", 1, "h0", "first")
    path.parent.mkdir(parents=True)
    text = reading.model_dump_json(by_alias=True)
    if twice:
        text = text.replace('"node":', '"node":"h1","node":', 1)
    path.write_text(text)
    if not twice:
        assert load_readings([tmp_path / "policy"]) == [reading]
    else:
        assert load_readings([tmp_path / "policy"]) == []


SLURM_NAMES = ("nid001", "nid002")
FQDNS = ("h0.example.org", "h1.example.org")
TWO = (NO_LIMIT, NO_LIMIT)
LONG_NAME = ".".join(["a" * 63, "b" * 63, "c" * 63, "d" * 61])
HOST_CASES: dict[str, tuple[Side, Side, tuple[float | None, list[str], str]]] = {
    "two hosts, only h1's identity changed": (
        Side(pod=QUOTA_8, hosts=("h0", "h1"), roots=(NO_LIMIT, NO_LIMIT)),
        Side(hosts=("h0", "h1"), roots=(NO_LIMIT, NO_LIMIT), change=on("h1", restart)),
        (
            None,
            ["cpu_policy identity changed", HIDDEN],
            "effective_cpus unknown",
        ),
    ),
    "two hosts swapped, each rank its own host's namespace root": (
        Side(pod=QUOTA_8, hosts=("h1", "h0"), roots=(QUOTA_8, NO_LIMIT)),
        Side(hosts=("h1", "h0"), roots=("1600000 100000", NO_LIMIT)),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "two hosts, hidden quotas of 2 and 8, each rank its own": (
        Side(pod=QUOTA_2, hosts=("h0", "h1"), roots=(NO_LIMIT, NO_LIMIT)),
        Side(
            pod=QUOTA_2,
            hosts=("h0", "h1"),
            roots=(NO_LIMIT, NO_LIMIT),
            change=on("h1", edit(2, "cpu.max", QUOTA_8)),
        ),
        (2.0, [], "effective_cpus differs by rank: 2/8 vs 2/2"),
    ),
    "Slurm node names that are not the hostnames": (
        Side(
            pod=QUOTA_8, hosts=SLURM_NAMES, roots=TWO, recorded=FQDNS, names=SLURM_NAMES
        ),
        Side(hosts=SLURM_NAMES, roots=TWO, recorded=FQDNS, names=SLURM_NAMES),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "hostnames with a domain, readings under the short names": (
        Side(pod=QUOTA_8, hosts=("h0", "h1"), roots=TWO, recorded=FQDNS),
        Side(hosts=("h0", "h1"), roots=TWO, recorded=FQDNS),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
    "a node name of 253 characters": (
        Side(pod=QUOTA_8, hosts=(LONG_NAME,), names=(LONG_NAME,)),
        Side(hosts=(LONG_NAME,), names=(LONG_NAME,)),
        (4.0, [], "effective_cpus differs: 4 vs 8"),
    ),
}
"""Each case: the full run and the half run of one rank on each host, node 0
on the first host named, and the half run's `effective_cpus`, its cell
caveats, and the confound of the CPU check's rate comparison."""


@pytest.mark.parametrize("case", list(HOST_CASES))
def test_each_rank_reads_its_own_hosts_readings(tmp_path: Path, case: str) -> None:
    """Each rank joins the readings of its node's scheduler name in
    `ranks.node_names`, else of its hostname in `ranks.node_hosts`, else of
    that hostname up to its first dot, and checks them against the namespace
    root it recorded. One host's failed check leaves the allocation of the
    repeat unknown."""
    full, half, (cpus, caveats, confound) = HOST_CASES[case]
    summary = report(tmp_path, full, half)["summary"]
    cells = [c for c in summary["cells"] if c["target_label"] == "half"]
    shown = 112.0 if cpus is None else cpus
    bound = {"median": shown, "min": shown, "max": shown}
    assert [c["effective_cpus"] for c in cells] == [bound, bound]
    assert [c["caveats"] for c in cells] == [caveats, caveats]
    rates = [c for c in summary["comparisons"] if c["metric"] == "ops_per_s"]
    assert [c["confounds"] for c in rates] == [[confound]] * 2


def campaign(root: Path, minute: int, side: Side) -> None:
    """Write the records of `side` in the campaign dir `root`, as a run named
    `full`, so its job ids are those of every campaign of the plan, and the
    readings of its collector."""
    root.mkdir()
    (root / "campaign.json").write_text("{}")
    jobs = write_side(root, "full", side, minute)
    shifted = Side(
        pod=side.pod,
        collector=side.collector,
        change=both(
            read("first", at(minute - 1), at(minute - 1) + SEC),
            read("last", at(minute + 60), at(minute + 60) + SEC),
            side.change or (lambda first, last: None),
        ),
    )
    collect(root, "full", shifted, jobs, minute)


def test_readings_join_only_their_own_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Campaigns of one plan share job ids, and each record joins only the
    readings of its own campaign dir: a first reading of one campaign never
    brackets a run of another, a campaign without a collector gains no value,
    and `--policy` serves no record inside a campaign dir. Its reports skip the
    CSV tables, the pages, and the explorer, since it reads only `summary.json`."""
    for writer in ("write_csv", "write_html", "write_explorer"):
        monkeypatch.setattr(export, writer, lambda *args, **kwargs: [])
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    campaign(a, 0, Side(pod=QUOTA_8, collector="first only"))
    late = read("first", at(24 * 60 + 30), at(24 * 60 + 30) + SEC)
    campaign(b, 24 * 60, Side(pod=QUOTA_2, change=late))
    campaign(c, 48 * 60, Side(pod=QUOTA_2))
    campaign(tmp_path / "d", 72 * 60, Side(collector="none"))
    found = []
    for order in ("abcd", "dcba"):
        out = tmp_path / f"out-{order}"
        argv = ["report", "--out", str(out), "--policy", str(c / "policy")]
        for name in order:
            argv += ["--run", f"{name}={tmp_path / name / 'full'}"]
        with contextlib.redirect_stdout(io.StringIO()):
            assert main(argv) == 0
        summary = json.loads((out / "summary.json").read_text())
        found.append(
            sorted(
                (x["target_label"], x["effective_cpus"]["median"], tuple(x["caveats"]))
                for x in summary["cells"]
            )
        )
    hidden = (HIDDEN,)
    assert (
        found
        == [
            [
                ("a", 112.0, ("cpu_policy reading missing", HIDDEN)),
                ("a", 112.0, ("cpu_policy reading missing", HIDDEN)),
                ("b", 112.0, ("cpu_policy not bracketed", HIDDEN)),
                ("b", 112.0, ("cpu_policy not bracketed", HIDDEN)),
                ("c", 112.0, (UNVERIFIED, HIDDEN)),
                ("c", 112.0, (UNVERIFIED, HIDDEN)),
                ("d", 112.0, hidden),
                ("d", 112.0, hidden),
            ]
        ]
        * 2
    )


def test_one_poll_takes_the_first_reading_before_the_last(tmp_path: Path) -> None:
    """When one poll finds both readings of a node due, it runs the collector
    for the first one, then for the last one."""
    docs = tmp_path / "docs"
    docs.mkdir()
    script = (
        'n=$(($(cat "$0/count" 2>/dev/null || echo 0) + 1)); echo "$n" >"$0/count"; '
        'sed "s/RUN/$n/" "$0/$1.json"'
    )
    doc = policy_doc("h0", QUOTA_8, NO_LIMIT, at(0), at(0))
    doc["identity"] = {"run": "RUN"}
    (docs / "h0.json").write_text(json.dumps(doc))
    policy = CpuPolicy(
        collector=["sh", "-c", script, str(docs), "{node}"], timeout_s=MAX_COLLECTOR_S
    )
    collect_due(policy, tmp_path, [("j1", 0, ["h0"], True)])
    runs = {
        when: json.loads(
            (tmp_path / "policy" / "j1" / "h0" / f"0-{when}.json").read_text()
        )
        for when in ("first", "last")
    }
    assert {w: r["doc"]["identity"] for w, r in runs.items()} == {
        "first": {"run": "1"},
        "last": {"run": "2"},
    }


# A collector that logs its node to `<dir>/started`, then holds until `<dir>/go`
# exists, and fails.
HELD = 'echo "$1" >> "$0/started"; until [ -e "$0/go" ]; do sleep 0.05; done; exit 3'


def _collect_held(
    monkeypatch: pytest.MonkeyPatch,
    policy: CpuPolicy,
    directory: Path,
    attempts: list[tuple[str, int, list[str], bool]],
) -> list[PolicyReading]:
    """Run `collect_due` on a clock held from now, so each run starts and has its
    whole `timeout_s`, however slow the host is."""
    monkeypatch.setattr(policy_module, "time", HeldClock())
    return collect_due(policy, directory, attempts)


def _started(directory: Path) -> list[str]:
    path = directory / "started"
    return path.read_text().split() if path.exists() else []


def test_a_wait_starts_no_collector_once_timeout_s_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wait of `close` starts no run once `timeout_s` has passed since the
    oldest run still going began, however late the wait begins, so no run starts
    after a hung one. Of 24 readings, 16 start at once and hold until the clock has
    passed their `timeout_s` and `close` has begun. The 8 queued behind them never
    start and stay due: the next collector takes them, and the one after none."""
    policy = CpuPolicy(
        collector=["sh", "-c", HELD, str(tmp_path), "{node}"],
        timeout_s=MAX_COLLECTOR_S,
    )
    attempts = [("j1", 0, [f"n{i}" for i in range(24)], False)]
    clock = HeldClock()
    monkeypatch.setattr(policy_module, "time", clock)
    collector = Collector()
    collector.start(policy, tmp_path, attempts)
    until = time.monotonic() + HANG_S
    while len(_started(tmp_path)) < 16:
        assert time.monotonic() < until
        time.sleep(0.01)
    clock.advance(MAX_COLLECTOR_S)
    clock.then = (tmp_path / "go").touch
    first = [r.outcome for r in collector.close()]
    held = len(_started(tmp_path))
    unstarted = len(collector.unstarted())
    later = [r.outcome for r in _collect_held(monkeypatch, policy, tmp_path, attempts)]
    again = _collect_held(monkeypatch, policy, tmp_path, attempts)
    assert (first, held, unstarted, later, again) == (
        ["failed"] * 16,
        16,
        8,
        ["failed"] * 8,
        [],
    )


def test_a_collector_made_with_a_wait_stops_its_runs_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A collector made with `within_s` stops a run still going that many seconds
    later, though its `timeout_s` of 5 s has not passed, and writes no reading for
    it, and starts no later reading of that node, so the next collector takes
    them all. Its clock stands still, so each run starts however slow the host is,
    and is stopped by the wait."""
    hung = CpuPolicy(collector=["sh", "-c", "exec sleep 120", "{node}"], timeout_s=5)
    failing = CpuPolicy(
        collector=["sh", "-c", "exit 3", "{node}"], timeout_s=MAX_COLLECTOR_S
    )
    attempts = [("j1", 0, ["n1", "n2"], True)]
    monkeypatch.setattr(policy_module, "time", HeldClock())
    collector = Collector(0.3)
    collector.start(hung, tmp_path, attempts)
    taken = collector.close()
    later = [r.outcome for r in _collect_held(monkeypatch, failing, tmp_path, attempts)]
    assert (taken, sorted(collector.cut()), sorted(collector.unstarted()), later) == (
        [],
        [("j1", 0, "n1", "first"), ("j1", 0, "n2", "first")],
        [("j1", 0, "n1", "last"), ("j1", 0, "n2", "last")],
        ["failed"] * 4,
    )


def test_a_collector_whose_wait_passed_starts_no_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A collector made with a `within_s` already spent, as when the poll before
    it took longer, starts no run and names each reading it did not start, so
    the next collector takes them. Its clock stands still, so the next collector
    starts every run however slow the host is."""
    logged = 'echo "$1" >> "$0/started"; exit 3'
    failing = CpuPolicy(
        collector=["sh", "-c", logged, str(tmp_path), "{node}"],
        timeout_s=MAX_COLLECTOR_S,
    )
    attempts = [("j1", 0, ["n1", "n2"], False)]
    monkeypatch.setattr(policy_module, "time", HeldClock())
    collector = Collector(0)
    collector.start(failing, tmp_path, attempts)
    taken = collector.close()
    first = _started(tmp_path)
    later = [r.outcome for r in _collect_held(monkeypatch, failing, tmp_path, attempts)]
    assert (taken, first, collector.cut(), sorted(collector.unstarted()), later) == (
        [],
        [],
        [],
        [("j1", 0, "n1", "first"), ("j1", 0, "n2", "first")],
        ["failed", "failed"],
    )


@pytest.mark.parametrize(
    ("marker", "nodes"),
    [
        (LONG_NAME, [LONG_NAME]),
        (f"{LONG_NAME}e", []),
        ("nid[001-002]", ["nid001", "nid002"]),
    ],
    ids=["253 characters", "254 characters", "hostlist"],
)
def test_a_nodes_marker_names_nodes_of_up_to_253_characters(
    marker: str, nodes: list[str]
) -> None:
    """A `nodes` marker gives node names of up to 253 characters, the longest
    DNS name, and none when one is longer."""
    assert job_nodes(marker) == nodes


UNBOUND = (
    "confounded at 1: allocation unproved: cpu_policy cgroup not bound; to decide "
    "it, configure a cpu_policy collector whose readings reach each rank's "
    "namespace root or own cgroup and state since when their limits held, and "
    "give its site profile to prism report as --site (docs/remote.md#cpu-policy)"
)
FRONTIER = "at least 2 agents/node (highest level tested; 4 not run) at 4 CPUs per rank"
NO_REFERENCE = "no reference: fewer than 3 ok repeats at level 1"


def _set_raw(
    record_path: Path, edit: Callable[[Doc], bytes], digest: bool
) -> list[str]:
    """Write the raw doc of each side file of the record at `record_path` as
    `edit` gives its bytes, and when `digest` give the record their sha256.
    Return the path of each file whose bytes the record's digest no longer
    matches."""
    record = json.loads(record_path.read_text())
    stale = []
    for side in record["side_files"]:
        path = record_path.parent / side["path"]
        data = edit(json.loads(path.read_bytes()))
        path.write_bytes(data)
        if digest:
            side["sha256"] = hashlib.sha256(data).hexdigest()
        if side["sha256"] != hashlib.sha256(data).hexdigest():
            stale.append(str(path))
    record_path.write_text(json.dumps(record))
    return stale


def _inode(n: int) -> Callable[[Doc], bytes]:
    def edit(doc: Doc) -> bytes:
        doc["cpu"]["cgroup_inode"] = n
        return json.dumps(doc).encode()

    return edit


@pytest.mark.parametrize(
    ("arm", "text", "caveat", "left"),
    [
        ("wrong identity, digest repaired", UNBOUND, None, 0),
        ("right identity, stale digest", NO_REFERENCE, "no raw side file", 6),
        ("right identity, digest repaired", FRONTIER, None, 0),
        ("file missing", NO_REFERENCE, "no raw side file", 0),
        ("not JSON, digest repaired", NO_REFERENCE, "no raw side file", 0),
    ],
)
def test_raw_cpu_docs_bind_to_their_records_digest(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arm: str,
    text: str,
    caveat: str | None,
    left: int,
) -> None:
    """A raw doc counts only when its bytes match the sha256 its record lists.
    The healthy 1- and 2-agent sweep whose ranks' own cgroup the readings bind
    gives the frontier at 4 CPUs per rank. With a wrong own-cgroup inode under
    a repaired digest the frontier is confounded. Putting the right inode back
    without the digest leaves each doc out, so the stale digest cannot restore
    the frontier, and each file is named on stderr. A repaired digest restores
    it. A missing file and one that is not JSON stay unknown, and the report
    names each missing file on stderr. `left` counts the files left out for
    their digest. The phase's own numbers come from the record, so every arm
    keeps them."""
    report(tmp_path, Side(pod=QUOTA_8), Side())
    capsys.readouterr()
    found = []
    for record_path in sorted((tmp_path / "half").glob("*.json")):
        raw = (
            record_path.parent
            / json.loads(record_path.read_text())["side_files"][0]["path"]
        )
        right = json.loads(raw.read_bytes())["cpu"]["cgroup_inode"]
        if arm == "wrong identity, digest repaired":
            found += _set_raw(record_path, _inode(right + 1), True)
        if arm == "right identity, stale digest":
            _set_raw(record_path, _inode(right + 1), True)
            found += _set_raw(record_path, _inode(right), False)
        if arm == "right identity, digest repaired":
            _set_raw(record_path, _inode(right + 1), True)
            found += _set_raw(record_path, _inode(right), True)
        if arm == "file missing":
            raw.unlink()
        if arm == "not JSON, digest repaired":
            found += _set_raw(record_path, lambda _: b"{not json", True)
    out = tmp_path / arm.replace(" ", "-").replace(",", "")
    argv = ["report", "--run", f"full={tmp_path / 'full'}"]
    argv += ["--run", f"half={tmp_path / 'half'}", "--out", str(out)]
    argv += ["--policy", str(tmp_path / "policy"), *collector_site(tmp_path)]
    with contextlib.redirect_stdout(io.StringIO()):
        assert main(argv) == 0
    summary = json.loads((out / "summary.json").read_text())
    (row,) = [r for r in summary["agent_scaling"] if r["run_name"] == "half"]
    half = {r["run_id"] for r in summary["runs"] if r["run_name"] == "half"}
    phases = [p for p in summary["phases"] if p["run_id"] in half]
    run_ids = [f"agent.session-20261001T12100{i}Z-00000000" for i in range(6)]
    records = tmp_path / "half"
    paths = [records / f"{run_id}-agent/r0-steady.json" for run_id in run_ids]
    stale = paths[:left]
    if arm == "file missing":
        strerror = os.strerror(errno.ENOENT)
        expected_err = "".join(
            f"prism report: cannot read {path}: {strerror}; the report leaves it out\n"
            for path in paths
        )
    else:
        expected_err = "".join(
            f"prism report: {path} does not match the sha256 "
            f"{records / (run_id + '.json')} lists; the report leaves it out\n"
            for run_id, path in zip(run_ids, stale)
        )
    assert (row["text"], found, capsys.readouterr().err) == (
        text,
        [str(path) for path in stale],
        expected_err,
    )
    assert [caveat in p["caveats"] for p in phases] == [caveat is not None] * 6
    assert [p["ops_per_s"] > 0 for p in phases] == [True] * 6
