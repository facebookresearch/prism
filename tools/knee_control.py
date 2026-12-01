# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Show that the slowdown rule finds an injected knee: run agent.session sweeps on
one target with the shim's knee mode and without it, and judge both agent_scaling
rows with tools/control_judge.py.

Usage: `python tools/knee_control.py --target DIR`. It builds
tools/negative_controls/shim.c with cc and measures R, one agent's steps per
second in a 1 s run. Then, for each of 3 repeats and each level of 1, 2, 4, and 8
agents, it runs a 3 s job with the knee mode, which makes each call on a file path
wait 1 ms while more than 2 such calls are in flight, and then the same job
without it, so drift on the host hits both sweeps alike. Every job sets
iterations to max(1000, ceil(1.5 x R x 3)), so no agent runs out of steps. Each
sweep has a target dir of its own, so its records form one sweep, and each knee
job a fresh counter file. The records, the job logs, and the counter files stay
in a new dir DIR/prism-knee-XXXXXXXX. It prints a table of each level's verdict
and knee counters and each sweep's text, then exits 0 when the knee shows, 1 when
it does not, 3 when the runs cannot tell, and 77, the skip code of automake's test
harness, when it cannot run here: no cc, or LD_PRELOAD does not load the shim's
knee mode into Python. A --target that is not a directory exits 2. An exit 1
without a `does not work:` line is a failure to run, such as a shim that does not
build or a calibration job that writes no record, and its traceback names it.

The tool runs in a systemd user scope with AllowedCPUs set to its CPU affinity.
It watches the scope's CPU limits and takes CPU policy readings before and
after each job so the report can judge allocation stability. If the scope, its
delegated cpuset, or the watch is unavailable, the tool names the reason and
runs the sweep without readings.
"""

import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from control_judge import KneeCounts, KneeVerdict, judge_knee, read_knee
from pydantic import BaseModel

from prism_bench.cli import parse_param
from prism_bench.errors import UsageError
from prism_bench.plan.model import JobSpec
from prism_bench.remote.policy import Collector, PolicyDoc, PolicyFile, PolicyLevel
from prism_bench.scenarios.cpu import LIMIT_FILES, LimitWatch
from prism_bench.sites.profile import CpuPolicy, parse_site
from prism_bench.storage.clientstats import cgroup_dir, v2_mount

SCRIPT = Path(__file__).resolve()
SHIM = SCRIPT.parent / "negative_controls" / "shim.c"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
ONLINE_CPUS = Path("/sys/devices/system/cpu/online")
SCOPE_ENV = "PRISM_KNEE_SCOPE"
SCOPE_PROBE_TIMEOUT_S = 30
POLICY_FILES = ("cpu.max", "cpu.max.burst", "cpuset.cpus.effective", "cpu.weight")
K = 2
# A step makes about 25 file path calls, so a wait of 1 ms on each slows it many
# times over, while 4 agents still run the 100 steps in 3 s that a p99 needs.
WAIT_US = 1000
LEVELS = (1, 2, 4, 8)
REPEATS = 3
DURATION_S = 3
# Few files, no edits, and no peer reads keep a step's file path calls few and its
# writes to one note, so the counters that the knee mode's processes share cost
# little below the knee, and 4 agents without the shim scale on a local disk.
HELD = (
    "num_files=20",
    "total_bytes=4MiB",
    "search_files=4",
    "edit_files=0",
    "peer_reads=0",
    "think_ms=0",
)
PROBE = "import sys; sys.exit(sys.argv[1] not in open('/proc/self/maps').read())"
# Each verdict of judge_knee, its exit code, and the words before its why.
ENDS: dict[KneeVerdict, tuple[int, str]] = {
    "works": (0, ""),
    "does_not_work": (1, "does not work: "),
    "inconclusive": (3, "inconclusive: "),
}


def _cpuset(cpus: set[int]) -> str:
    ranges: list[tuple[int, int]] = []
    for cpu in sorted(cpus):
        if ranges and cpu == ranges[-1][1] + 1:
            ranges[-1] = ranges[-1][0], cpu
        else:
            ranges.append((cpu, cpu))
    return ",".join(str(lo) if lo == hi else f"{lo}-{hi}" for lo, hi in ranges)


def _scope_argv(cpus: str) -> list[str]:
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--expand-environment=no",
        "-p",
        f"AllowedCPUs={cpus}",
        "--",
    ]


def _probe_scope(cpus: str) -> str | None:
    if shutil.which("systemd-run") is None:
        return "systemd-run is not on PATH"
    try:
        probe = subprocess.run(
            [*_scope_argv(cpus), "true"],
            capture_output=True,
            text=True,
            timeout=SCOPE_PROBE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"systemd-run probe timed out after {SCOPE_PROBE_TIMEOUT_S} s"
    except OSError as err:
        return f"cannot start the systemd-run probe: {err}"
    if probe.returncode != 0:
        detail = " ".join((probe.stderr.strip() or probe.stdout.strip()).splitlines())
        return f"systemd-run probe exited {probe.returncode}" + (
            f": {detail}" if detail else ""
        )
    return None


def _no_proof(reason: str) -> None:
    print(f"knee_control.py: no allocation proof, {reason}", flush=True)


def _enter_scope(argv: Sequence[str]) -> None:
    try:
        cpus = _cpuset(os.sched_getaffinity(0))
    except (AttributeError, OSError) as err:
        _no_proof(f"cannot read CPU affinity: {err}")
        return
    if (reason := _probe_scope(cpus)) is not None:
        _no_proof(reason)
        return
    command = [*_scope_argv(cpus), sys.executable, str(SCRIPT), *argv]
    try:
        os.execvpe(command[0], command, {**os.environ, SCOPE_ENV: cpus})
    except OSError as err:
        _no_proof(f"cannot start systemd-run: {err}")


class _PolicyState(BaseModel):
    cgroup: Path
    unchanged_since_ns: int | None = None
    stability_source: str | None = None


@dataclass
class _AllocationProof:
    watch: LimitWatch
    seen_writes: int
    state: _PolicyState
    state_path: Path
    policy: CpuPolicy
    node: str

    def update(self) -> None:
        writes = self.watch.writes()
        if writes is None:
            self.state.unchanged_since_ns = self.state.stability_source = None
        elif self.state.unchanged_since_ns is not None and writes > self.seen_writes:
            self.state.unchanged_since_ns = time.time_ns()
            self.seen_writes = writes
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(self.state.model_dump_json(), encoding="utf-8")
        tmp.replace(self.state_path)

    def read(self, arm: Path, job_id: str, last: bool) -> None:
        self.update()
        collector = Collector()
        with collector:
            collector.start(self.policy, arm, [(job_id, 1, [self.node], last)])


def _host_root() -> Path:
    mount = v2_mount()
    if mount is None or mount.root != "/" or (mount.point / "cgroup.type").exists():
        raise OSError("the cgroup v2 mount does not show the host root")
    return mount.point


def _write_site(work: Path, state_path: Path) -> CpuPolicy:
    doc = {
        "schema": "prism.site/v1",
        "name": "local",
        "scheduler": "local",
        "mounts": {"scratch": str(work)},
        "launch": {
            "command": "{bin} launch --ranks {ranks} -- {prism}",
            "ranks_per_node": None,
        },
        "access": {"via": "local", "workdir": str(work)},
        "limits": {"max_nodes": 1, "max_job_minutes": 60, "max_node_hours": 24},
        "cpu_policy": {
            "collector": [
                sys.executable,
                str(SCRIPT),
                "collect",
                "{node}",
                str(state_path),
            ],
            "timeout_s": 30,
        },
    }
    policy = parse_site(doc).cpu_policy
    assert policy is not None
    (work / "site.yaml").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return policy


def _arm_proof(
    work: Path, cpus: str
) -> tuple[_AllocationProof, None] | tuple[None, str]:
    cgroup = cgroup_dir()
    if cgroup is None:
        return None, "no cgroup v2 directory for the scope"
    try:
        configured = (cgroup / "cpuset.cpus").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return (
            None,
            "the scope has no cpuset.cpus, so the cpuset controller is not delegated",
        )
    except OSError as err:
        return None, f"cannot read the scope's cpuset.cpus: {err}"
    if configured != cpus:
        return None, f"the scope's cpuset.cpus reads {configured!r}, not {cpus}"
    try:
        _host_root()
    except OSError as err:
        return None, str(err)
    watch = LimitWatch(cgroup)
    writes = watch.writes()
    if writes is None:
        watch.close()
        return None, f"cannot watch the CPU limits of {cgroup} and its ancestors"
    since = time.time_ns()
    source = (
        f"The tool set AllowedCPUs={cpus} on its systemd user scope, and an inotify "
        f"watch of {', '.join(LIMIT_FILES[:-1])}, and {LIMIT_FILES[-1]} from the "
        "scope up to the cgroup root saw no write since this time, but the "
        "kernel gives no inotify event when CPU hotplug or a sibling cgroup's "
        "partition change shrinks cpuset.cpus.effective, and identity.online_cpus "
        "catches a hotplug that lasts until the job's last reading but misses one "
        "undone inside the job."
    )
    state_path = work / "policy-state.json"
    try:
        policy = _write_site(work, state_path)
    except (OSError, UsageError) as err:
        watch.close()
        detail = (
            err.details[0]["msg"]
            if isinstance(err, UsageError) and err.details
            else err
        )
        return None, f"cannot write the CPU policy site profile: {detail}"
    state = _PolicyState(
        cgroup=cgroup, unchanged_since_ns=since, stability_source=source
    )
    return _AllocationProof(
        watch, writes, state, state_path, policy, socket.gethostname()
    ), None


def _read_policy_file(path: Path) -> PolicyFile:
    try:
        with path.open(encoding="utf-8") as f:
            return PolicyFile(exists=True, text=f.readline().rstrip("\n"))
    except FileNotFoundError:
        return PolicyFile(exists=False, text=None)
    except (OSError, UnicodeError):
        return PolicyFile(exists=True, text=None)


def _read_level(cgroup: Path, root: Path) -> PolicyLevel:
    files = {name: _read_policy_file(cgroup / name) for name in POLICY_FILES}
    return PolicyLevel.model_validate(
        {
            "path": (Path("/") / cgroup.relative_to(root)).as_posix(),
            "shared": None,
            **files,
        }
    )


def _utc_us(microseconds: int) -> datetime:
    return datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(
        microseconds=microseconds
    )


def _collect_policy(node: str, state_path: Path) -> PolicyDoc:
    read_from = _utc_us(time.time_ns() // 1000)
    state = _PolicyState.model_validate_json(state_path.read_bytes())
    root = _host_root()
    cgroup = state.cgroup
    parts = cgroup.relative_to(root).parts
    inode = cgroup.stat().st_ino
    identity = {
        "cgroup_inode": inode,
        "boot_id": BOOT_ID.read_text(encoding="utf-8").strip(),
        "online_cpus": ONLINE_CPUS.read_text(encoding="utf-8").strip(),
    }
    levels = [
        _read_level(root.joinpath(*parts[:i]), root) for i in range(len(parts) + 1)
    ]
    read_to = _utc_us((time.time_ns() + 999) // 1000)
    stability = {}
    if state.unchanged_since_ns is not None and state.stability_source is not None:
        stability = {
            "unchanged_since_ns": state.unchanged_since_ns,
            "stability_source": state.stability_source,
        }
    return PolicyDoc.model_validate(
        {
            "schema": "prism.cpu_policy/v1",
            "node": node,
            "read_from": read_from,
            "read_to": read_to,
            "identity": identity,
            "levels": levels,
            "root_inode": inode,
            **stability,
        }
    )


def run_job(
    arm: Path,
    job_id: str,
    sets: Sequence[str],
    env: Mapping[str, str],
    repeat: int,
) -> None:
    """Write and run an agent.session job with `sets` and the held params. Add
    `env` to this process's environment, save the record to `arm/out` and the
    output to `arm/jobs.log`, and name a job that exits nonzero on stderr."""
    target = arm / "target"
    target.mkdir(parents=True, exist_ok=True)
    spec = JobSpec(
        job_id=job_id,
        scenario="agent.session",
        params=dict(map(parse_param, (*HELD, *sets))),
        target=str(target),
        ranks=1,
        repeat_index=repeat,
    )
    job_file = arm / "jobs" / f"{job_id}.json"
    job_file.parent.mkdir(parents=True, exist_ok=True)
    job_file.write_text(spec.model_dump_json(), encoding="utf-8")
    args = ["--job", str(job_file), "--out", str(arm / "out")]
    with open(arm / "jobs.log", "a") as log:
        job = subprocess.run(
            [sys.executable, "-m", "prism_bench", "run", "agent.session", *args],
            env={**os.environ, **env},
            stdout=log,
            stderr=log,
            check=False,
        )
    if job.returncode != 0:
        print(
            f"knee_control.py: the {arm.name} job {' '.join(sets)} exited "
            f"{job.returncode}, see {arm / 'jobs.log'}",
            file=sys.stderr,
        )


def knee_env(shim: Path, root: Path, counters: Path) -> dict[str, str]:
    """The environment that loads `shim` in its knee mode, acting under `root` and
    counting in the file `counters`."""
    return {
        "LD_PRELOAD": str(shim),
        "PRISM_NC_MODE": "knee",
        "PRISM_NC_ROOT": str(root),
        "PRISM_NC_KNEE_K": str(K),
        "PRISM_NC_KNEE_US": str(WAIT_US),
        "PRISM_NC_KNEE_FILE": str(counters),
    }


def agents_row(out: Path, site: Path | None = None) -> dict[str, Any] | None:
    """The `agents` row of `agent_scaling` that `prism report --json` prints for
    the records in `out`, None when it prints none. With `site`, read the CPU
    policy in the arm's `policy` directory."""
    args = (
        []
        if site is None
        else ["--site", str(site), "--policy", str(out.parent / "policy")]
    )
    report = subprocess.run(
        [sys.executable, "-m", "prism_bench", "report", str(out), *args, "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = json.loads(report.stdout)["agent_scaling"]
    return next((r for r in rows if r["sweep"] == "agents"), None)


def conclude(
    knee: Mapping[str, Any] | None,
    plain: Mapping[str, Any] | None,
    counts: Mapping[int, Sequence[KneeCounts]],
) -> int:
    """Print a table of each sweep's levels, with the medians of efficiency and p99
    ratio, and for the knee sweep the calls its jobs' counters saw delayed of
    those counted and the most in flight, then each sweep's text and what
    judge_knee decides, and return the exit code of its verdict."""
    print(
        "| arm | level | verdict | efficiency | p99 ratio | delayed calls "
        "| peak in flight |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")
    texts = []
    for arm, row in (("knee", knee), ("plain", plain)):
        if row is None:
            continue
        for lvl in row["levels"]:
            ratios = [
                "-" if a is None else f"{a['median']:.3g}"
                for a in (lvl["efficiency"], lvl["p99_ratio"])
            ]
            jobs = counts[lvl["level"]]
            seen = ["-", "-"]
            if arm == "knee":
                delayed = sum(c.delayed for c in jobs)
                calls = sum(c.calls for c in jobs)
                seen = [f"{delayed} of {calls}", str(max(c.peak for c in jobs))]
            cells = [arm, str(lvl["level"]), lvl["verdict"], *ratios, *seen]
            print(f"| {' | '.join(cells)} |")
        texts.append(f"{arm}: {row['text']}")
    print("\n".join(["", *texts]))
    verdict, why = judge_knee(K, knee, plain, counts)
    code, words = ENDS[verdict]
    print(f"knee_control.py: {words}{why}")
    return code


def main(argv: Sequence[str]) -> int:
    """Run the knee control sweep or print one CPU policy reading in collect mode."""
    if argv and argv[0] == "collect":
        parser = argparse.ArgumentParser(prog="knee_control.py collect")
        parser.add_argument("node")
        parser.add_argument("state", type=Path)
        args = parser.parse_args(argv[1:])
        try:
            doc = _collect_policy(args.node, args.state)
        except (OSError, ValueError) as err:
            print(f"knee_control.py: cannot collect CPU policy: {err}", file=sys.stderr)
            return 3
        print(doc.model_dump_json(by_alias=True, exclude_unset=True))
        return 0
    parser = argparse.ArgumentParser(prog="knee_control.py", description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.target.is_dir():
        parser.error(f"--target {args.target} is not a directory")
    cc = shutil.which("cc")
    if cc is None:
        return _skip("no cc on PATH")
    cpus = os.environ.get(SCOPE_ENV)
    if cpus is None:
        _enter_scope(argv)
    # The knee mode counts calls on absolute paths only.
    work = Path(tempfile.mkdtemp(prefix="prism-knee-", dir=args.target.resolve()))
    print(
        f"knee_control.py: records, job logs, and counter files go to {work}",
        flush=True,
    )
    shim = work / "shim.so"
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", "-o", shim, SHIM, "-ldl"], check=True
    )
    probe = subprocess.run(
        [sys.executable, "-c", PROBE, str(shim)],
        env={**os.environ, **knee_env(shim, work / "knee/target", work / "probe")},
        check=False,
    )
    if probe.returncode != 0:
        return _skip(
            f"LD_PRELOAD does not load the shim's knee mode into {sys.executable}"
        )
    proof = None
    if cpus is not None:
        proof, reason = _arm_proof(work, cpus)
        if reason is not None:
            _no_proof(reason)
    try:
        if proof is not None:
            print(
                f"knee_control.py: allocation proof: AllowedCPUs={cpus} on "
                f"{proof.state.cgroup}, readings in {work / 'knee/policy'} and "
                f"{work / 'plain/policy'}",
                flush=True,
            )
        return _sweep(work, shim, proof)
    finally:
        if proof is not None:
            proof.watch.close()


def _sweep(work: Path, shim: Path, proof: _AllocationProof | None) -> int:
    def run(
        arm: Path,
        job_id: str,
        sets: Sequence[str],
        env: Mapping[str, str],
        repeat: int = 0,
    ) -> None:
        if proof is not None:
            proof.read(arm, job_id, last=False)
        run_job(arm, job_id, sets, env, repeat)
        if proof is not None:
            proof.read(arm, job_id, last=True)

    # Far more steps than one agent runs in 1 s, so the run ends at its time limit.
    run(work / "calibrate", "calibrate", ["duration_s=1", "iterations=100000"], {})
    [record] = [
        json.loads(p.read_text()) for p in (work / "calibrate/out").glob("*.json")
    ]
    rate = next(p["ops_per_s"] for p in record["phases"] if p["name"] == "steady")
    iterations = max(1000, math.ceil(1.5 * rate * DURATION_S))
    print(
        f"knee_control.py: fs_type {record['target']['fs_type']}, source_digest "
        f"{record['tool']['source_digest']}, K {K}, wait {WAIT_US} us, levels "
        f"{' '.join(map(str, LEVELS))}, {REPEATS} repeats, iterations {iterations}\n",
        flush=True,
    )
    counts: dict[int, list[KneeCounts]] = {n: [] for n in LEVELS}
    for r in range(REPEATS):
        for n in LEVELS:
            sets = [
                f"agents_per_rank={n}",
                f"duration_s={DURATION_S}",
                f"iterations={iterations}",
            ]
            counters = work / "knee" / f"counters-{n}-{r}"
            run(
                work / "knee",
                f"knee-{n}-{r}",
                sets,
                knee_env(shim, work / "knee/target", counters),
                r,
            )
            counts[n].append(read_knee(counters))
            run(work / "plain", f"plain-{n}-{r}", sets, {}, r)
    knee, plain = work / "knee/out", work / "plain/out"
    if proof is None:
        return conclude(agents_row(knee), agents_row(plain), counts)
    site = work / "site.yaml"
    return conclude(agents_row(knee, site), agents_row(plain, site), counts)


def _skip(why: str) -> int:
    print(f"knee_control.py: skipped, {why}", file=sys.stderr)
    return 77


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
