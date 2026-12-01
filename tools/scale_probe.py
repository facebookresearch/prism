# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Measure what PRISM's agent harness costs at many agents per node: run
agent.session at each level on a target and on an optional control target, and
print setup time, memory, release spread, verify time, and the agents' CPU as a
table or one JSON document.

Usage: `python tools/scale_probe.py --target DIR [--control DIR] --out DIR [--levels
N ...] [--repeats N] [--release MODE ...] [--cells CELL ...] [--bare] [--json]`.
Each job is one `prism run agent.session` on one rank with `HELD` and its cell's
params, writing its record to `--out`, so agents per node equals the level. The
target should be node-local tmpfs, where storage costs almost nothing and the
numbers are the harness's own. `--bare` adds the release of as many forked
processes that run no PRISM code, the node's own wake spread. Each of `TARGETS` is
judged at each level from the target's `deadline` rows of its cell, and never sets
the exit code: it exits 0 when every job ended ok, 1 when one did not, and 2 on a
usage error, when a directory lacks room for the largest level, or when the hard
`RLIMIT_NOFILE` is below what `--bare` needs at the largest level.
"""

import argparse
import itertools
import json
import math
import os
import platform
import resource
import shutil
import socket
import statistics
import struct
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import monotonic_ns, sleep
from typing import Any, NamedTuple, NoReturn

PRISM = [sys.executable, "-m", "prism_bench"]
TOTAL_BYTES = 256 << 10
NOTE_SIZE = 256
ITERATIONS = 30_000
"""The `agent.session` default cap, so setup and plan memory are those of the
largest default plan whatever `duration_s` cuts."""
HELD: dict[str, object] = {
    "num_files": 100,
    "total_bytes": TOTAL_BYTES,
    "files_per_dir": 100,
    "start_method": "copy",
    "share": "private",
    "search": "pick",
    "search_files": 4,
    "edit_files": 1,
    "peer_reads": 0,
    "note_size": NOTE_SIZE,
    "cache": "as-is",
    "durability": "close",
    "keep": False,
    "iterations": ITERATIONS,
}
CELLS: dict[str, dict[str, object]] = {
    "stress": {"think_ms": 0, "duration_s": 10},
    # The first pause, 60 s on average, outlasts the 30 s, so agents mostly sleep.
    "idle": {"think_ms": 60_000, "duration_s": 30},
}
LEVELS = [128, 256, 512, 1024]
RELEASES = ["sequential", "deadline"]
COLUMNS = (
    ("setup", "setup_s", "{:.1f} s"),
    ("plan/agent", "plan_mib", "{:.2f} MiB"),
    ("job PSS", "job_pss_gib", "{:.1f} GiB"),
    ("release p99", "release_p99_ms", "{:.2f} ms"),
    ("verify", "verify_s", "{:.1f} s"),
    ("verify/steady", "verify_ratio", "{:.2f}x"),
    ("gather tail", "gather_tail_ms", "{:.0f} ms"),
    ("CPU/100 agents", "cpu_per_100", "{:.3f}"),
)
"""The text table's columns: header, row field, and format of the median."""
NS = struct.Struct("<q")


class Target(NamedTuple):
    """A goal for the harness, met at a level when the median of `field` over the
    target's `deadline` rows of `cell` at that level is at most `limit`, with `form`
    the format of a missed median."""

    name: str
    cell: str
    field: str
    limit: float
    form: str


TARGETS = (
    Target("setup <= 5 min", "stress", "setup_s", 300, "{:.1f} s"),
    Target("release p99 <= 10 ms", "stress", "release_p99_ms", 10, "{:.2f} ms"),
    Target("verify <= 2x steady", "stress", "verify_ratio", 2, "{:.2f}x"),
    Target("idle CPU <= 0.01 per 100 agents", "idle", "cpu_per_100", 0.01, "{:.4f}"),
)


def run_job(target: Path, out: Path, level: int, cell: str, release: str) -> Any:
    """Run one job of `level` agents and return its record, or, for a run that wrote
    none, prism's JSON error, or the exit code and last stderr line of a run that
    printed no JSON, both under `error`."""
    params = {**HELD, **CELLS[cell], "agents_per_rank": level, "release": release}
    argv = [*PRISM, "run", "agent.session", "--target", str(target)]
    argv += ["--out", str(out), "--json"]
    for key, value in params.items():
        argv += ["--set", f"{key}={json.dumps(value)}"]
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError:
        last = done.stderr.strip().rpartition("\n")[2]
        return {"error": {"kind": f"exit {done.returncode}", "message": last}}


def _value(formula: Callable[[], float]) -> float | None:
    try:
        return formula()
    except (KeyError, TypeError):
        return None


def metrics(
    doc: Mapping[str, Any], out: Path, release: str, level: int
) -> dict[str, float | None]:
    """Return the row fields of one job from its record and the raw files the record
    lists under `out`, each null when they lack an input of it or hold null there,
    as a failed job's do."""
    raw = {
        Path(f["path"]).name: json.loads((out / f["path"]).read_text())
        for f in doc.get("side_files", [])
        if f["kind"] == "raw"
    }
    startup, steady, verify = (
        raw.get(f"r0-{phase}.json", {}) for phase in ("startup", "steady", "verify")
    )
    walls = {p["name"]: p["wall_ns"] for p in doc.get("phases", [])}
    wake = "release_go_miss_ns" if release == "deadline" else "release_ns"
    formulas: dict[str, Callable[[], float]] = {
        "setup_s": lambda: doc["setup_ns"] / 1e9,
        "plan_mib": lambda: (
            statistics.median(startup["harness"]["agent_plan_bytes"]) / 2**20
        ),
        "job_pss_gib": lambda: (
            (verify["coordinator"]["pss_kib"] + sum(verify["agent_pss_kib"])) / 2**20
        ),
        "release_p99_ms": lambda: max(startup[wake]["p99"], steady[wake]["p99"]) / 1e6,
        "verify_s": lambda: doc["verify_ns"] / 1e9,
        "verify_ratio": lambda: doc["verify_ns"] / walls["steady"],
        "gather_tail_ms": lambda: steady["coordinator"]["gather_tail_ns"] / 1e6,
        "cpu_per_100": lambda: (
            sum(c["user_us"] + c["system_us"] for c in steady["agent_cpu"])
            * 1000
            / walls["steady"]
            * 100
            / level
        ),
    }
    return {name: _value(formula) for name, formula in formulas.items()}


def verdicts(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Judge each of `TARGETS` at each level that the target has a `deadline` row of
    its cell for: `met`, `missed (<median>)`, or `unknown` when no repeat
    recorded the field."""
    found = []
    for target in TARGETS:
        for row in rows:
            if (row["where"], row["cell"], row["release"]) != (
                "target",
                target.cell,
                "deadline",
            ):
                continue
            values = [v for v in row[target.field] if v is not None]
            if not values:
                verdict = f"unknown (no {target.field} recorded)"
            elif (median := statistics.median(values)) <= target.limit:
                verdict = "met"
            else:
                verdict = f"missed ({target.form.format(median)})"
            found.append(
                {"target": target.name, "level": row["level"], "verdict": verdict}
            )
    return found


def wait_until(due: int, spin: bool) -> int:
    """Wait until the monotonic clock reads `due` and return how many ns later it
    read, as an `agent.session` agent waits under `release=deadline`: sleep until
    200 us before `due`, then spin, or with `spin` false sleep until `due`."""
    now = monotonic_ns()
    lead = 200_000 if spin else 0
    if due - lead > now:
        sleep((due - lead - now) / 1e9)
    while (now := monotonic_ns()) < due:
        pass
    return now - due


def _bare_child(sock: socket.socket, n: int, deadline: bool, spin: bool) -> NoReturn:
    try:
        sock.sendall(b"r")
        (t0,) = NS.unpack(sock.recv(NS.size, socket.MSG_WAITALL))
        if deadline:
            # agent.session's go time, written out so this probe runs none of its code.
            late = wait_until(t0 + 2_000_000 + 20_000 * n, spin)
        else:
            late = monotonic_ns() - t0
        sock.sendall(NS.pack(late))
    finally:
        os._exit(0)


def bare_trial(n: int, deadline: bool) -> list[int]:
    """Fork `n` processes that each block on a socket, as a rank's agents wait for
    their release, write the start time `t0` to each in turn once all are ready, and
    return how many ns after `t0` each woke, or under `deadline` how late each began
    after the shared start time, waiting as `wait_until` says, spinning only when
    `n` is at most the allowed CPUs."""
    spin = n <= len(os.sched_getaffinity(0))
    children = []
    for _ in range(n):
        ours, theirs = socket.socketpair()
        pid = os.fork()
        if pid == 0:
            ours.close()
            _bare_child(theirs, n, deadline, spin)
        theirs.close()
        children.append((pid, ours))
    for _, sock in children:
        sock.recv(1, socket.MSG_WAITALL)
    t0 = monotonic_ns()
    for _, sock in children:
        sock.sendall(NS.pack(t0))
    late = [
        NS.unpack(sock.recv(NS.size, socket.MSG_WAITALL))[0] for _, sock in children
    ]
    for pid, sock in children:
        sock.close()
        os.waitpid(pid, 0)
    return late


def p99(values: Sequence[int]) -> int:
    """Return the nearest-rank 99th percentile of `values`."""
    return sorted(values)[math.ceil(len(values) * 0.99) - 1]


def _median(values: Sequence[float | None], form: str) -> str:
    known = [v for v in values if v is not None]
    return form.format(statistics.median(known)) if known else "-"


def text(doc: Mapping[str, Any]) -> str:
    """Return the table that `scale_probe` prints without `--json`: one block per cell
    and release mode of the medians of each row's repeats, the bare probe, and the
    targets' verdicts."""
    places = ", ".join(
        f"{where} {p['fs_type']} {p['path']}" for where, p in doc["places"].items()
    )
    host = doc["host"]
    lines = [f"scale_probe: {places}"]
    lines.append(
        f"host: {host['cpus']} CPUs ({host['allowed_cpus']} allowed), kernel "
        f"{host['kernel']}, {host['mem_total_bytes'] / 2**30:.1f} GiB; "
        f"source_digest {doc['source_digest']}"
    )
    widths = [max(len(header), 9) + 2 for header, _, _ in COLUMNS]
    head = "".join(f"{h:>{w}}" for (h, _, _), w in zip(COLUMNS, widths, strict=True))
    groups = itertools.groupby(doc["rows"], lambda r: (r["cell"], r["release"]))
    for (cell, release), rows in groups:
        lines.append(f"cell {cell}, release {release}, medians of the repeats")
        lines.append(f"{'where':<8}{'agents':>6}{head}  status")
        for row in rows:
            cells = "".join(
                f"{_median(row[field], form):>{w}}"
                for (_, field, form), w in zip(COLUMNS, widths, strict=True)
            )
            status = ", ".join(f"{n} {s}" for s, n in Counter(row["status"]).items())
            lines.append(f"{row['where']:<8}{row['level']:>6}{cells}  {status}")
    for mode, bare in itertools.groupby(doc["bare"], lambda b: b["mode"]):
        levels = ", ".join(
            f"{b['level']} {_median(b['p99_ms'], '{:.2f} ms')}" for b in bare
        )
        lines.append(f"bare {mode}, no PRISM code (p99, median of trials): {levels}")
    lines.append("targets (measured, not promised):")
    for name, found in itertools.groupby(doc["verdicts"], lambda v: v["target"]):
        judged = ", ".join(f"{v['level']} {v['verdict']}" for v in found)
        lines.append(f"  {name}: {judged}")
    return "\n".join(lines)


def _directory(value: str) -> Path:
    path = Path(value)
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"{value} is not a directory")
    return path


def _at_least(low: int) -> Callable[[str], int]:
    def parse(value: str) -> int:
        if not value.isdigit() or int(value) < low:
            raise argparse.ArgumentTypeError(
                f"takes integers of at least {low}, not {value}"
            )
        return int(value)

    return parse


def main(argv: Sequence[str] | None = None) -> int:
    """Run every job, print the document or its table, and return the exit code."""
    parser = argparse.ArgumentParser(prog="scale_probe", description=__doc__)
    parser.add_argument("--target", type=_directory, required=True)
    parser.add_argument("--control", type=_directory)
    parser.add_argument("--out", type=Path, required=True, help="where records go")
    parser.add_argument("--levels", type=_at_least(2), nargs="+", default=LEVELS)
    parser.add_argument("--repeats", type=_at_least(1), default=3)
    parser.add_argument("--release", nargs="+", choices=RELEASES, default=RELEASES)
    parser.add_argument("--cells", nargs="+", choices=list(CELLS), default=list(CELLS))
    parser.add_argument("--bare", action="store_true", help="add the bare probe")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)
    places = {"target": args.target}
    if args.control is not None:
        places["control"] = args.control
    level = max(args.levels)
    need = level * (TOTAL_BYTES + ITERATIONS * NOTE_SIZE)
    for path in places.values():
        free = shutil.disk_usage(path).free
        if free < need:
            print(
                f"scale_probe: {path} has {free / 2**30:.1f} GiB free, but {level} "
                f"agents need about {need / 2**30:.1f} GiB (workspaces and notes)",
                file=sys.stderr,
            )
            return 2
    if args.bare:
        # The bare trial's parent holds one socket per process beside its stdio,
        # and systemd's default soft limit is 1,024 (systemd.exec(5), LimitNOFILE=).
        fds = level + 16
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard < fds:
            print(
                f"scale_probe: --bare at {level} processes needs {fds} file "
                f"descriptors, but the hard RLIMIT_NOFILE is {hard}: raise it with "
                "ulimit -Hn",
                file=sys.stderr,
            )
            return 2
        if soft < fds:
            resource.setrlimit(resource.RLIMIT_NOFILE, (fds, hard))
    # The bare trials go first, so one that fails costs no job.
    bare = [
        {
            "level": n,
            "mode": mode,
            "p99_ms": [
                p99(bare_trial(n, mode == "deadline")) / 1e6
                for _ in range(args.repeats)
            ],
        }
        for mode in (RELEASES if args.bare else [])
        for n in args.levels
    ]
    rows: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    docs: dict[str, list[Any]] = {where: [] for where in places}
    failed = []
    # Repeats go outermost, so a slow drift of the node spreads over every row.
    jobs = itertools.product(
        range(args.repeats), args.cells, args.release, places, args.levels
    )
    for _, cell, release, where, n in jobs:
        doc = run_job(places[where], args.out, n, cell, release)
        docs[where].append(doc)
        row = rows.setdefault(
            (cell, release, where, n),
            {"where": where, "cell": cell, "release": release, "level": n}
            | {field: [] for _, field, _ in COLUMNS}
            | {"status": []},
        )
        for field, value in metrics(doc, args.out, release, n).items():
            row[field].append(value)
        row["status"].append(doc.get("status", "failed"))
        if (error := doc["error"]) is not None:
            failed.append(
                f"{n} agents, {cell}, {release}: {error['kind']}: {error['message']}"
            )
        print(
            f"scale_probe: {where} {cell} {release} {n} agents: {row['status'][-1]}",
            file=sys.stderr,
        )
    result = {
        "host": {
            "cpus": os.cpu_count(),
            "allowed_cpus": len(os.sched_getaffinity(0)),
            "kernel": platform.release(),
            "mem_total_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        },
        "source_digest": next(
            (d["tool"]["source_digest"] for d in docs["target"] if "tool" in d), None
        ),
        "places": {
            where: {
                "path": str(places[where]),
                "fs_type": next(
                    (d["target"]["fs_type"] for d in found if "target" in d), None
                ),
            }
            for where, found in docs.items()
        },
        "rows": list(rows.values()),
        "bare": bare,
        "verdicts": verdicts(list(rows.values())),
    }
    print(json.dumps(result, indent=2) if args.json else text(result))
    if failed:
        print(
            f"scale_probe: {len(failed)} of {sum(map(len, docs.values()))} jobs "
            f"failed; first: {failed[0]}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
