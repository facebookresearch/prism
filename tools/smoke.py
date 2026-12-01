# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Run each row of tests/fixtures/smoke_params.json once on two ranks as a job of one
plan, through `prism plan expand` and `prism launch`, then `prism report --plan
--out` over the records. A row named after a scenario runs that scenario, and a mode
row, such as `workflow.git_clone@status`, runs the scenario before its `@`.

Usage: `python tools/smoke.py --target DIR --out DIR [--params FILE]`. It writes the
plan, one job per row with the row's params, to DIR/plan.yaml. It exits 1 unless
`prism plan expand` exits 0, every run writes one record with status `ok` whose
phase windows pass `window_faults` and whose cache preparation finds no missing
paths, `prism launch` exits 0 for every run, and the report judges the plan a pass
and exits 0.
"""

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from prism_bench.errors import ErrorKind
from prism_bench.stats import above

ROOT = Path(__file__).resolve().parents[1]
PARAMS = ROOT / "tests" / "fixtures" / "smoke_params.json"
RANKS = 2
PRISM = [sys.executable, "-m", "prism_bench"]
EXPAND = [sys.executable, "-m", "prism_bench", "plan", "expand"]
"""`prism plan expand`, apart from `PRISM`, so a test that stands in for the runs and
the report still gets real job files."""
SLACK_FLOOR_NS = 50_000_000
OP_SLACK_NS = 100_000
"""The time outside its span that rule (b) of `window_faults` allows each op, for the
interpreter's work between ops, which grows with the op count and the host's speed,
not with the window's length. CI's 4-CPU runners took about 54 us an op in
swarm.sqlite on 2026-11-14."""
PACED_CO_PHASES = frozenset({"race-publish"})
"""The co-phases whose ranks pace their ops on purpose, so rule (b) of
`window_faults` leaves out their ops and spans, and with them each rank whose ops
are all theirs. In `race-publish` of `swarm.board` each writer builds the next
generation and sleeps the rest of `flush_interval_ms` between two publishes,
outside the spans, and at the defaults the builds alone, of boards up to 1.6 MiB,
can exceed the slack, while the readers of `race` keep rule (b)."""
TAIL_LINES = 20
"""How many of its last stderr lines a run that `launch_run` kills at its limit
keeps."""


class Lockstep(NamedTuple):
    """A phase that runs its ops in lockstep rounds: the params under which it does,
    and the globs, relative to the workdir, of the paths that its rounds read between
    a rank's ops."""

    params: Mapping[str, object]
    reads: tuple[str, ...] = ()


LOCKSTEP_PHASES: Mapping[tuple[str, str], Lockstep] = {
    ("swarm.board", "visibility"): Lockstep({}),
    ("swarm.publish", "reap"): Lockstep({}),
    ("swarm.eventlog", "compact"): Lockstep({}),
    ("coord.visibility", "visibility"): Lockstep({}, ("pair*/n*",)),
    ("coord.pingpong", "pingpong"): Lockstep({}, ("pair*/ready",)),
    ("workflow.python_import", "import"): Lockstep({"herd": True}),
}
"""The phases that run their ops in lockstep rounds, by scenario and phase.
REVIEW.md rule I4 lets each round's collectives and the other role's work sit
between a rank's ops, so the phase's rates give the round rate and its latency is
the result to read, and rule (b) of `window_faults` leaves the phase out
(docs/timing-protocol.md, Lockstep rounds between ops). The `gap` check of
`tools/check_scenario.py` lets a `stat`, and an open without write flags with its
`read`, `pread`, and `close`, of a path that one of `reads` matches sit between two
op spans."""


class TimedOut(Exception):
    """A run that `launch_run` killed at its time limit `limit_s`, with `tail`, the
    last `TAIL_LINES` lines of its stderr."""

    def __init__(self, limit_s: float, tail: str) -> None:
        super().__init__(f"timed out after {limit_s:g} s")
        self.limit_s = limit_s
        self.tail = tail


def _slack_ns(ns: float) -> float:
    return max(SLACK_FLOOR_NS, ns / 20)


def _ms(ns: float) -> str:
    return f"{ns / 1e6:,.1f}"


def window_faults(record: Mapping[str, Any]) -> list[str]:
    """Return one line for each break of a window rule in a measured phase window of
    `record`, a phase and the co-phases that share its window, that has a working
    rank, one with `ops` above 0 in some phase of the window. Let slack(x) be
    max(50 ms, x / 20) and W the longest working rank's `duration_ns`. (a) Every
    rank with no op in the window ends within W + slack(W), since the last rank
    sets `wall_ns`. (b) The working ranks' summed `duration_ns`, less the op spans
    `latency.mean_ns * latency.n` of every phase of the window, is at most slack
    of that sum or `OP_SLACK_NS` for each op of the window, whichever is larger,
    within a relative 1e-9 by `stats.above`, since the spans come back from the
    record's float mean, except in a phase fio timed, whose spans overlap and leave out
    `ramp_time`, in a revisit phase of `metadata.stat`, whose ranks sleep to each
    stat's due time, and in a lockstep phase of `LOCKSTEP_PHASES`, whose round steps
    sit between ops. Rule (b) leaves out each co-phase of `PACED_CO_PHASES`, its
    spans and ops, so a rank whose ops are all in one is no working rank of rule
    (b). A line names the window by its phases joined by `+`."""
    windows: list[list[Mapping[str, Any]]] = []
    for phase in record["phases"]:
        if phase["window"] is None:
            windows.append([phase])
        else:
            windows[-1].append(phase)
    lines = []
    for window in windows:
        lead, name = window[0], "+".join(p["name"] for p in window)
        ops = _ops(window)
        working = [r["duration_ns"] for r in lead["per_rank"] if ops[r["rank"]] > 0]
        if lead["kind"] != "measured" or not working:
            continue
        longest = max(working)
        for rank in lead["per_rank"]:
            past = rank["duration_ns"] - longest
            if ops[rank["rank"]] == 0 and past > _slack_ns(longest):
                lines.append(
                    f"phase {name}: rank {rank['rank']} completed no op in "
                    f"{_ms(rank['duration_ns'])} ms, {_ms(past)} ms past the longest "
                    "working rank"
                )
        if (
            lead["directions"] is not None
            or lead["revisit"] is not None
            or lockstep(record["scenario"], lead["name"], record["params"])
        ):
            continue
        timed = [p for p in window if p["name"] not in PACED_CO_PHASES]
        timed_ops = _ops(timed)
        total = sum(
            r["duration_ns"] for r in lead["per_rank"] if timed_ops[r["rank"]] > 0
        )
        # A phase without an op has no mean.
        spans = sum(
            p["latency"]["mean_ns"] * p["latency"]["n"]
            for p in timed
            if p["latency"]["n"]
        )
        n = sum(p["latency"]["n"] for p in timed)
        allowed = max(_slack_ns(total), n * OP_SLACK_NS)
        if above(total - spans, allowed):
            lines.append(
                f"phase {name}: working ranks spent {_ms(total - spans)} ms of "
                f"{_ms(total)} ms outside op spans, above {_ms(allowed)} ms"
            )
    return lines


def missing_paths(record: Mapping[str, Any]) -> list[str]:
    """Return one line per phase whose cache preparation found any missing paths."""
    lines = []
    for phase in record["phases"]:
        cache = phase.get("cache") or {}
        count = cache.get("missing") or 0
        if count > 0:
            paths = "path" if count == 1 else "paths"
            line = f"phase {phase['name']}: cache preparation found {count} named "
            line += f"{paths} missing"
            if (first := cache.get("missing_first")) is not None:
                line += f", first {first}"
            lines.append(line)
    return lines


def lockstep(scenario: str, phase: str, params: Mapping[str, Any]) -> Lockstep | None:
    """Return the `LOCKSTEP_PHASES` row of phase `phase` of `scenario` when `params`
    hold each param the row needs, else None."""
    row = LOCKSTEP_PHASES.get((scenario, phase))
    if row is None or any(params.get(k) != v for k, v in row.params.items()):
        return None
    return row


def _ops(phases: Sequence[Mapping[str, Any]]) -> Counter[int]:
    """Return each rank's `ops` summed over `phases`."""
    ops: Counter[int] = Counter()
    for phase in phases:
        ops.update({r["rank"]: r["ops"] for r in phase["per_rank"]})
    return ops


def scenario_of(row: str) -> str:
    """Return the scenario that the smoke row named `row` runs, the part before its
    first `@`, so `workflow.git_clone@status` runs `workflow.git_clone`."""
    return row.partition("@")[0]


def run(
    name: str,
    params: Path,
    target: Path,
    records: Path,
    rank: Sequence[str],
    env: Mapping[str, str] | None = None,
    limit_s: float | None = None,
) -> tuple[dict[str, Any] | None, int, str]:
    """Return `launch_run` of scenario `name` with the params file `params` against
    the directory `target`, as the fault matrix runs each row."""
    options = ["--target", str(target), "--params", str(params)]
    return launch_run(name, options, records, rank, env, limit_s)


def launch_run(
    name: str,
    options: Sequence[str],
    records: Path,
    rank: Sequence[str],
    env: Mapping[str, str] | None = None,
    limit_s: float | None = None,
) -> tuple[dict[str, Any] | None, int, str]:
    """Run scenario `name` on `RANKS` ranks, each rank running `rank` then
    `run <name>` with the options `options`, such as `--job FILE`, and `--out
    records`, from the repository root so relative paths in the params resolve
    there, with `env` added to the environment. Return the record when the run
    wrote exactly one, else None, the exit code of `prism launch`, and a line with
    the exit code and the record's status or count, then the run's output. With
    `limit_s`, `prism launch` starts in a process group of its own, which its ranks
    join, and a run still going after `limit_s` seconds has its whole group killed
    and raises `TimedOut`. Any other exception while it waits, such as
    KeyboardInterrupt, kills the group too."""
    before = set(records.glob("*.json"))
    argv = [*PRISM, "launch", "--ranks", str(RANKS), "--", *rank, "run", name]
    argv += [*options, "--out", str(records)]
    environ = None if env is None else {**os.environ, **env}
    with subprocess.Popen(
        argv,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environ,
        start_new_session=limit_s is not None,
    ) as launch:
        try:
            stdout, stderr = launch.communicate(timeout=limit_s)
        except subprocess.TimeoutExpired:
            _kill_group(launch.pid)
            _, stderr = launch.communicate()
            assert limit_s is not None
            raise TimedOut(limit_s, "\n".join(stderr.splitlines()[-TAIL_LINES:]))
        except BaseException:
            # A group of its own gets no Ctrl-C from the terminal, so it ends here.
            if limit_s is not None:
                _kill_group(launch.pid)
            raise
    written = sorted(set(records.glob("*.json")) - before)
    record = json.loads(written[0].read_text()) if len(written) == 1 else None
    state = (
        f"{len(written)} records" if record is None else f"status {record['status']}"
    )
    output = f"exit {launch.returncode}, {state}\n{stdout}{stderr}"
    return record, launch.returncode, output


def _kill_group(pgid: int) -> None:
    """SIGKILL process group `pgid`. A group whose every member has exited and been
    reaped is already gone, and killpg(2) on it fails with ESRCH."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)


def exit_problem(record: Mapping[str, Any] | None, code: int) -> str:
    """Return an empty string when `prism launch` exited `code`, the code that the
    record's end gives, 0 for no error and the error kind's code otherwise, or when
    there is no record, else what differs. A rank that fails after rank 0 has
    written its record makes the launcher exit with another code."""
    if record is None:
        return ""
    error = record.get("error")
    want = ErrorKind(error["kind"]).exit_code if error else 0
    if code == want:
        return ""
    return f"prism launch exited {code}, where the record's end gives exit {want}"


def plan_doc(rows: Mapping[str, Mapping[str, object]], target: Path) -> dict[str, Any]:
    """Return a prism.plan/v1 plan with one job per row of `rows`, named after the
    row, of its scenario (`scenario_of`), with the row's params, on `RANKS` ranks
    against the directory `target`, and no criteria, so the report judges only
    that every job has an `ok` record and that no promised property or read back
    failed."""
    jobs = [
        {
            "name": name,
            "scenario": scenario_of(name),
            "target": "smoke",
            "params": dict(params),
        }
        for name, params in rows.items()
    ]
    return {
        "schema": "prism.plan/v1",
        "name": "smoke",
        "intent": "Run every registered scenario once, on two ranks on one directory.",
        "targets": {"smoke": str(target)},
        "defaults": {"ranks": RANKS},
        "jobs": jobs,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Write the plan of the params file's rows, expand it, run each job, print one
    line per run and then the report, and return 1 when the expansion, a run, its
    windows, its preparation paths, or the report failed, else 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True, help="where runs work")
    parser.add_argument("--out", type=Path, required=True, help="records and report")
    parser.add_argument("--params", type=Path, default=PARAMS, help="the params file")
    args = parser.parse_args(argv)
    target, out = args.target.resolve(), args.out.resolve()
    for directory in (target, out / "records"):
        directory.mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict[str, object]] = json.loads(args.params.read_text())
    plan = out / "plan.yaml"
    plan.write_text(json.dumps(plan_doc(rows, target), indent=2) + "\n")
    expand = [*EXPAND, str(plan), "--out", str(out / "plan"), "--json"]
    done = subprocess.run(expand, capture_output=True, text=True, check=False, cwd=ROOT)
    if done.returncode:
        print(f"{done.stdout}{done.stderr}", end="", flush=True)
        print(f"smoke: prism plan expand exit {done.returncode}")
        return 1
    failed = []
    for job in json.loads(done.stdout)["jobs"]:
        name = job["job"]
        start = time.monotonic()
        options = ["--job", job["path"]]
        record, code, output = launch_run(
            scenario_of(name), options, out / "records", PRISM
        )
        ok = record is not None and record["status"] == "ok"
        ok = ok and not exit_problem(record, code)
        faults = (
            window_faults(record) + missing_paths(record)
            if record is not None and ok
            else []
        )
        verdict = "ok" if ok and not faults else "FAIL"
        print(f"{name:<26} {verdict:<4} {time.monotonic() - start:6.1f} s", flush=True)
        if not ok:
            print(output, flush=True)
        for fault in faults:
            print(f"  {fault}", flush=True)
        if verdict == "FAIL":
            failed.append(name)
    report = [*PRISM, "report", str(out / "records"), "--plan", str(plan)]
    report += ["--out", str(out / "report")]
    code = subprocess.run(report, check=False, cwd=ROOT).returncode
    print(f"smoke: {len(failed)} of {len(rows)} runs failed, prism report exit {code}")
    return 1 if failed or code else 0


if __name__ == "__main__":
    raise SystemExit(main())
