# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""CPU policy readings that a site's collector would leave in a policy dir for a
record's job, so `prism report --policy` proves the record's allocation from
them."""

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

from prism_bench.record import RunRecord
from prism_bench.remote.policy import argv_digest

COLLECTOR = ["/opt/site/bin/read-cpu-policy", "{node}"]
"""The `cpu_policy.collector` whose argv digest `stable_readings` saves."""
SITE = """schema: prism.site/v1
name: policy
scheduler: local
mounts: {a: /mnt/a}
launch: {command: "{bin} launch --ranks {ranks} -- {prism}", ranks_per_node: null}
cache_drop: null
access: {via: local, workdir: ~/prism-work}
limits: {max_nodes: 1, max_job_minutes: 60, max_node_hours: 24}
"""
"""A local site profile without `cpu_policy`."""


UNMOVED = {
    "limit_writes": 0,
    "share_writes": 0,
    "procs_writes": 0,
    "procs_listed": True,
}
"""The keys of a rank's raw `cpu` doc whose watch saw no write and no move, as
the rank writes them on Linux with cgroup v2."""


def site(root: Path, collector: list[str] = COLLECTOR) -> list[str]:
    """Write `root/site.yaml`, a site profile whose `cpu_policy.collector` is
    `collector`, and return the `--site` argv of `prism report` that names it."""
    path = root / "site.yaml"
    path.write_text(f"{SITE}cpu_policy: {{collector: {json.dumps(collector)}}}\n")
    return ["--site", str(path)]


def _level(path: str, cpu_max: dict[str, Any] | None) -> dict[str, Any]:
    """One level of a `prism.cpu_policy/v1` document: its `cpu.max` from the
    record's form `cpu_max`, none for the host root and for a cgroup without
    the cpu controller, on CPUs 0 to 1023, more than any rank of a test is
    allowed."""

    def file(text: str | None) -> dict[str, Any]:
        return {"exists": text is not None, "text": text}

    quota = None
    if cpu_max is not None and cpu_max["period_us"] is not None:
        q = "max" if cpu_max["quota_us"] is None else cpu_max["quota_us"]
        quota = f"{q} {cpu_max['period_us']}"
    root = path == "/"
    return {
        "path": path,
        "shared": root,
        "cpu.max": file(quota),
        "cpu.max.burst": file(None if root else "0"),
        "cpuset.cpus.effective": file("0-1023"),
        "cpu.weight": file(None if root else "100"),
    }


def stable_readings(policy: Path, record: RunRecord, cpu: dict[str, Any]) -> None:
    """Write in the policy dir `policy`, for each node of `record`, which needs a
    job id, a first reading a minute before the
    record starts and a last one a minute after its last phase ends. Each reads
    the levels from the host root down to the cgroup of a rank whose `cpu` doc
    `cpu` read every ancestor, at the path of its `0::` line, with the inode
    of its cgroup where the doc records one as `cgroup_inode`, and states that
    no limit changed since an hour before the record started, by the
    collector `COLLECTOR`."""
    assert record.job_id is not None
    chain = [*reversed(cpu["cpu_max_ancestors"]), cpu["cpu_max"]]
    parts = cpu["cgroup"].removeprefix("0::/").split("/")
    assert len(parts) == len(chain)
    paths = ["/" + "/".join(parts[:k]) for k in range(1, len(chain) + 1)]
    levels = [_level("/", None), *(_level(p, q) for p, q in zip(paths, chain))]
    end = max(
        [record.finished_at]
        + [
            p.started_at + timedelta(microseconds=p.wall_ns // 1000)
            for p in record.phases
        ]
    )
    since = record.started_at - timedelta(hours=1)
    times = {
        "first": record.started_at - timedelta(minutes=1),
        "last": end + timedelta(minutes=1),
    }
    for node in record.ranks.node_hosts:
        folder = policy / record.job_id / node
        folder.mkdir(parents=True, exist_ok=True)
        for when, t in times.items():
            doc = {
                "schema": "prism.cpu_policy/v1",
                "node": node,
                "read_from": t.isoformat(),
                "read_to": (t + timedelta(seconds=1)).isoformat(),
                "identity": {"cgroup": record.job_id},
                "levels": levels,
                "root_inode": cpu.get("cgroup_inode"),
                "unchanged_since_ns": round(since.timestamp()) * 10**9,
                "stability_source": "scheduler fixes job cgroup limits",
            }
            reading = {
                "schema": "prism.cpu_policy_reading/v1",
                "job_id": record.job_id,
                "attempt": 1,
                "node": node,
                "when": when,
                "argv_sha256": argv_digest(COLLECTOR),
                "started_at": t.isoformat(),
                "finished_at": (t + timedelta(seconds=1)).isoformat(),
                "outcome": "ok",
                "detail": None,
                "doc": doc,
            }
            (folder / f"1-{when}.json").write_text(json.dumps(reading))


STABLE: dict[str, Any] = {"cpus": None, "reason": None, "warnings": [], "stable": True}
"""The `cpu_policy` verdict that `prism report` joins to a rank whose readings
pass every check, give no quota above it, and state that its limits held."""


def proved(cpu: dict[str, Any]) -> dict[str, Any]:
    """The rank's `cpu` doc `cpu` as `prism report` passes it to `build_summary`
    after joining readings that prove its allocation held: with the `STABLE`
    verdict."""
    return cpu | {"cpu_policy": STABLE}
