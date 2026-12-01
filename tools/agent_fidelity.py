# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Run the open agent harness mini-swe-agent and agent.tools one after the other on
the same planned turns of one call each, never at once, in 12 interleaved rounds
per target, and write a prism.fidelity/v1 document that compares their call times,
their NFS op mixes, their storage time per call against a node-local pair, and the
agent.session control.

Usage: `python tools/agent_fidelity.py run ... | pr-text DOC...`, each with `--help`.
`run` exits 0 when the document ends as its mode expects, 2 on a usage error, 3
when the harness, prism, or a tool PRISM requires is missing, 4 when a run fails,
a side's toolchain is unknown, or the harness did other work than its plan, and
5 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

from fidelity.judge import (
    ClassRow,
    ControlRow,
    FidelityDocument,
    Harness,
    RoundStat,
    StorageRow,
    TvdRow,
    aa_tvd,
    class_row,
    control_row,
    document_verdict,
    round_stat_counts,
    round_stat_exact,
    storage_row,
    text_rows,
    tvd_row,
)
from fidelity.replay_msa import HARNESS_VERSION
from pydantic import ValidationError

from prism_bench.cli import parse_param
from prism_bench.command import run_bounded
from prism_bench.crosscheck import Mode, as_expected, mode_note
from prism_bench.record import PhaseRecord, RunRecord, ToolIdentity
from prism_bench.scenarios.agent_tools import (
    AgentToolsParams,
    AgentToolsScenario,
    CommandTable,
    Replay,
    ToolCall,
    build_hub,
    normalize,
)
from prism_bench.scenarios.reposhape import RepoShape, repo_shape
from prism_bench.scenarios.workflow import run_git
from prism_bench.selfcheck import ROUNDS
from prism_bench.source import source_digest
from prism_bench.stats import latency_histogram, pool_histograms
from prism_bench.storage.clientstats import read_nfs_ops, used_ops
from prism_bench.storage.posix import MOUNTINFO, mount_entry
from prism_bench.toolchain import child_env, node_tools
from prism_bench.units import percent_text

HARNESS = "mini-swe-agent"
REPLAY = Path(__file__).resolve().parent / "fidelity" / "replay_msa.py"
ORDERS = (("prism", "harness"), ("harness", "prism"))
"""Round i runs its sides on each target in `ORDERS[i % 2]`, so each goes first in
half the rounds, as the rounds of `prism selfcheck` do."""
LOCAL_FS = ("ext4", "xfs", "btrfs", "tmpfs")
CALL_TIMEOUT_S = 300
"""The longest one harness command may run."""
CHECK_S = 60.0
"""How long the harness's python has to import the harness and print its
version."""
READY_S = 120.0
"""How long the harness agents have to start and wait for the release."""
END_S = 300.0
"""How long after `duration_s` the harness agents have to end."""
RUN_TIMEOUT_S = 7200.0
"""The longest one PRISM run may take."""
ENDS = ("TimeExceeded", "Submitted")
"""How a replay ends: at its deadline, or at the end of a plan that held every
turn."""


class Usage(Exception):
    """A bad command line, which exits 2 and writes no document."""


class Failed(Exception):
    """A missing tool, exit 3, or a run that failed or did other work than its
    plan, exit 4. Either writes no document."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise Usage(message)


class Sample(NamedTuple):
    """One run of one side on one target: its calls' count and median, their
    `log2-linear-32` counts, and the NFS calls of each op, empty off NFS."""

    stat: RoundStat
    counts: dict[int, int]
    ops: dict[str, int]


class _Checked(NamedTuple):
    """The checked flags of `run`, the filesystem type of each target, and
    `build`, the PRISM build that plans the harness's turns."""

    params: AgentToolsParams
    given: dict[str, Any]
    duration_s: int
    targets: dict[str, Path]
    fs_types: dict[str, str]
    out: Path
    python: str
    prism: list[str]
    mode: Mode
    build: str


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand and return its exit code. A usage error prints
    `agent_fidelity: <message>` on stderr, with `--json` also `{"error": {"kind":
    "usage", "message": ...}}` on stdout, and returns 2; a failure prints its
    message and returns its code."""
    args_list = sys.argv[1:] if argv is None else list(argv)
    try:
        args = _parser().parse_args(args_list)
        code: int = args.handler(args)
    except Usage as err:
        if "--json" in args_list:
            print(json.dumps({"error": {"kind": "usage", "message": str(err)}}))
        print(f"agent_fidelity: {err}", file=sys.stderr)
        return 2
    except Failed as err:
        print(f"agent_fidelity: {err}", file=sys.stderr)
        return err.code
    return code


def _parser() -> _Parser:
    parser = _Parser(prog="agent_fidelity", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("run", help="compare agent.tools with the harness")
    cmd.add_argument("--target", required=True, help="the shared filesystem")
    cmd.add_argument("--agents", type=int, required=True, help="agents per node")
    cmd.add_argument(
        "--harness-python", required=True, help="the python setup_harness.sh made"
    )
    cmd.add_argument("--out", required=True, help="where the runs and document go")
    cmd.add_argument("--local", help="a node-local directory for the storage pair")
    cmd.add_argument(
        "--set",
        type=parse_param,
        action="append",
        default=[],
        metavar="K=V",
        help="set an agent.tools param, as `prism run --set` does",
    )
    cmd.add_argument(
        "--duration-s", type=int, default=30, help="steady seconds of each run"
    )
    cmd.add_argument("--prism", default="prism", help="how to run PRISM")
    cmd.add_argument("--aa", action="store_true", help="run the harness on both sides")
    cmd.add_argument(
        "--control", action="store_true", help="have the harness run each command twice"
    )
    cmd.add_argument("--json", action="store_true", help="print the document")
    cmd.set_defaults(handler=_run)
    cmd = commands.add_parser("pr-text", help="print the fidelity block of a PR")
    cmd.add_argument("docs", nargs="+", metavar="DOC", help="a document `run` wrote")
    cmd.set_defaults(handler=_pr_text)
    return parser


def _run(args: argparse.Namespace) -> int:
    """Check the flags and the harness, run every round, judge them, write the
    document and any recalibration issue, and return the exit code. Each harness
    agent's results go to `--out` as
    `harness/<document>/r<round>-<target>-<side>-a<agent>.jsonl`, where
    `<document>` is the document's name less `.json`, so documents of other
    filesystems, agent counts, or modes keep their own."""
    c = _check(args)
    tools = node_tools(c.params.tools())
    tools_digest = tools.tools_digest
    if tools_digest is None:
        raise Failed(
            4, "the harness's toolchain is unknown: " + _tool_errors(tools.tools)
        )
    harness = _harness(c.python)
    shape = repo_shape(c.params.tree_profile, c.params.seed, "text")
    table = CommandTable(c.params, shape)
    plans = [
        plan_turns(table, g, c.duration_s) for g in range(c.params.agents_per_rank)
    ]
    nfs = read_nfs_ops(str(c.targets["shared"])) is not None
    token = secrets.token_hex(4)
    run_dir = Path(tempfile.mkdtemp(prefix="agent-fidelity-"))
    name = doc_name(c.fs_types["shared"], c.params.agents_per_rank, c.mode)
    results = c.out / "harness" / name.removesuffix(".json")
    samples: dict[str, dict[str, list[Sample]]] = {
        x: {"prism": [], "harness": []} for x in c.targets
    }
    run_ids: list[str] = []
    control: ControlRow | None = None
    try:
        hub = str(run_dir / "hub.git")
        build_hub(str(run_dir / "src"), hub, shape)
        for i in range(ROUNDS):
            for x, target in c.targets.items():
                for side in ORDERS[i % 2]:
                    print(
                        f"agent_fidelity: round {i} {x} {side} start", file=sys.stderr
                    )
                    t0 = time.monotonic()
                    if side == "prism" and c.mode != "aa":
                        record = _prism_run(c, target, "agent.tools", c.given, "prism")
                        _check_toolchain(record, tools_digest)
                        run_ids.append(record.run_id)
                        sample = _prism_sample(_phase(record, "steady"))
                    else:
                        work = target / f"fidelity-{token}"
                        stem = results / f"r{i}-{x}-{side}"
                        sample = _harness_run(
                            c, plans, shape, hub, work, run_dir / x, stem
                        )
                    samples[x][side].append(sample)
                    wall = time.monotonic() - t0
                    print(
                        f"agent_fidelity: round {i} {x} {side} end {wall:.3f} s",
                        file=sys.stderr,
                    )
        if c.mode == "compare" and nfs and c.params.agents_per_rank == 1:
            shared = c.targets["shared"]
            record = _prism_run(c, shared, "agent.session", {}, "control")
            pooled = Counter[str]()
            for s in samples["shared"]["harness"]:
                pooled.update(s.ops)
            session = _ops(_phase(record, "steady"))
            control = control_row(session, pooled, record.run_id)
    finally:
        for target in c.targets.values():
            shutil.rmtree(target / f"fidelity-{token}", ignore_errors=True)
        shutil.rmtree(run_dir, ignore_errors=True)
    calls, storage, op_mix, pooled_stats = _rows(samples, nfs)
    doc = FidelityDocument.model_validate(
        {
            "schema": "prism.fidelity/v1",
            "scenario": AgentToolsScenario.name,
            "scenario_version": AgentToolsScenario.version,
            "source_digest": c.build,
            "params": c.params.model_dump(mode="json"),
            "mode": c.mode,
            "harness": harness,
            "tools_digest": tools_digest,
            "run_ids": run_ids,
            "n_agents": c.params.agents_per_rank,
            "duration_s": c.duration_s,
            "fs_type": c.fs_types["shared"],
            "local_fs_type": c.fs_types.get("local"),
            "calls": calls,
            "storage": storage,
            "op_mix": op_mix,
            "control": control,
            "verdict": document_verdict(calls, op_mix, control),
        }
    )
    return _write(c, doc, pooled_stats, args.json)


def _check(args: argparse.Namespace) -> _Checked:
    """Check every flag of `run` and create `--out`. Raises Usage for the first
    check that fails, and Failed (exit 3) when prism, which every mode but `aa`
    runs, is not found."""
    target, out = Path(args.target), Path(args.out)
    if not target.is_dir():
        raise Usage("--target must be an existing directory")
    if out.exists() and not out.is_dir():
        raise Usage("--out must be a directory")
    if not 1 <= args.agents <= 256:
        raise Usage(f"--agents must be 1 to 256, got {args.agents}")
    if not 1 <= args.duration_s <= 3600:
        raise Usage("--duration-s must be a whole number of seconds from 1 to 3600")
    if args.aa and args.control:
        raise Usage("--aa and --control exclude each other")
    python = args.harness_python
    if not (os.path.isfile(python) and os.access(python, os.X_OK)):
        raise Usage(f"--harness-python {python} is not executable")
    given = dict(args.set)
    for key, flag in (("agents_per_rank", "--agents"), ("duration_s", "--duration-s")):
        if key in given:
            raise Usage(f"--set {key} is given by {flag}")
    given |= {"agents_per_rank": args.agents, "duration_s": args.duration_s}
    try:
        params = AgentToolsParams.model_validate(given)
    except ValidationError as err:
        first = err.errors()[0]
        raise Usage(
            f"--set {'.'.join(map(str, first['loc']))}: {first['msg']}"
        ) from err
    if params.iterations == 0:
        raise Usage("--set iterations=0 runs no steady turns to compare")
    if params.harness == "home":
        raise Usage(
            "--set harness=home adds harness home writes to PRISM's turns, which "
            "the replay does not make"
        )
    mountinfo = Path(MOUNTINFO).read_text()
    shared = mount_entry(mountinfo, str(target))
    # The harness's own files and the replays' results would put their calls in
    # the op mix and the call times of the target. A venv's python is a symlink to
    # the base interpreter, so the venv is found by the python's directory.
    harness = os.path.dirname(os.path.abspath(python))
    for what, path, fix in (
        ("harness", harness, "put it on node-local storage"),
        ("run dir", tempfile.gettempdir(), "point TMPDIR at node-local storage"),
    ):
        if mount_entry(mountinfo, os.path.realpath(path)) == shared:
            raise Usage(
                f"{what} {path} is on the target filesystem ({shared.fs_type} "
                f"{shared.mount_point}); {fix}"
            )
    targets, fs_types = {"shared": target}, {"shared": shared.fs_type}
    if args.local is not None:
        local = Path(args.local)
        if not local.is_dir():
            raise Usage("--local must be an existing directory")
        entry = mount_entry(mountinfo, str(local))
        if entry == shared:
            raise Usage(
                f"--local {local} is on the target filesystem ({shared.fs_type} "
                f"{shared.mount_point}), so the storage pair would subtract the "
                "target from itself"
            )
        if entry.fs_type not in LOCAL_FS:
            raise Usage(
                f"--local {local} is on {entry.fs_type}, not a node-local filesystem "
                f"({', '.join(LOCAL_FS)})"
            )
        targets["local"], fs_types["local"] = local, entry.fs_type
    mode: Mode = "aa" if args.aa else "control" if args.control else "compare"
    prism = shlex.split(args.prism)
    if mode != "aa" and (not prism or shutil.which(prism[0]) is None):
        raise Failed(3, "prism not found; pass --prism")
    out.mkdir(parents=True, exist_ok=True)
    return _Checked(
        params,
        given,
        args.duration_s,
        targets,
        fs_types,
        out,
        python,
        prism,
        mode,
        source_digest(),
    )


def _harness(python: str) -> Harness:
    """Return the harness that `python` imports, with that python's identity.
    Raises Failed (exit 3) unless it imports mini-swe-agent at the pinned
    version."""
    code = "import minisweagent; print(minisweagent.__version__)"
    with tempfile.TemporaryDirectory() as config:
        # The harness creates its config dir at import, under HOME unless told.
        env = {"MSWEA_SILENT_STARTUP": "1", "MSWEA_GLOBAL_CONFIG_DIR": config}
        done = run_bounded([python, "-I", "-c", code], CHECK_S, env=env)
    why = f"no exit in {CHECK_S:g} s"
    if done is not None:
        version = done.stdout.decode(errors="replace").strip()
        if done.returncode == 0 and version == HARNESS_VERSION:
            [interpreter] = node_tools({"python": python}).tools
            return Harness(name=HARNESS, version=version, interpreter=interpreter)
        why = f"it has {version}" if done.returncode == 0 else _last_line(done.stderr)
    raise Failed(
        3,
        f"--harness-python {python} cannot import {HARNESS} {HARNESS_VERSION}: "
        f"{why}; tools/fidelity/setup_harness.sh DIR installs it",
    )


def plan_turns(
    table: CommandTable, agent: int, duration_s: int
) -> list[tuple[int, ToolCall]]:
    """Return the think gap and the call of each turn of `agent` that the harness
    replays: every planned turn up to and including the first whose think gaps,
    summed from turn 0, reach `duration_s` seconds. No later turn could start
    before the deadline, so the replay never runs out of turns, and a short plan
    keeps the harness's own cost per turn low, which grows with the plan's
    length."""
    plan = table.turns(agent)
    n = prefix(plan.think, duration_s * 10**9)
    return [(plan.think[t], table.calls[plan.cmd[t]]) for t in range(n)]


def prefix(think: Sequence[int], limit_ns: int) -> int:
    """Return how many of the turns whose think gaps are `think` start before
    their summed gaps reach `limit_ns`, counting the turn that reaches it."""
    total = 0
    for t, gap in enumerate(think):
        total += gap
        if total >= limit_ns:
            return t + 1
    return len(think)


def _prism_run(
    c: _Checked, target: Path, scenario: str, given: dict[str, Any], out: str
) -> RunRecord:
    """Run `scenario` with the params `given` on `target`, its record under
    `--out` in `out`, and return the record rank 0 printed. Raises Failed when no
    record with status `ok` comes back in time, with exit 3 when PRISM exited 3,
    as it does when a tool it requires is missing, and exit 4 otherwise, and
    Failed (exit 4) when another PRISM build than this driver's ran it, since the
    harness replays this build's plans."""
    argv = [*c.prism, "run", scenario, "--target", str(target)]
    for key, value in given.items():
        argv += ["--set", f"{key}={json.dumps(value)}"]
    argv += ["--out", str(c.out / out), "--json"]
    done = run_bounded(argv, RUN_TIMEOUT_S)
    if done is None:
        raise Failed(4, f"prism run {scenario} did not exit in {RUN_TIMEOUT_S:g} s")
    try:
        record: RunRecord | None = RunRecord.model_validate_json(done.stdout)
    except ValidationError:
        record = None
    if record is None or record.status != "ok":
        error = record and record.error
        why = (
            f"{error.kind.value}: {error.message}" if error else _last_line(done.stderr)
        )
        code = 3 if done.returncode == 3 else 4
        raise Failed(code, f"prism run {scenario} exited {done.returncode}: {why}")
    if record.tool.source_digest != c.build:
        raise Failed(
            4,
            f"prism run {scenario} came from build {record.tool.source_digest}, "
            f"this driver plans with build {c.build}; pass --prism that runs "
            "this tree",
        )
    return record


def _check_toolchain(record: RunRecord, tools_digest: str) -> None:
    """Raise Failed (exit 4) unless PRISM's node ran the tools the harness runs."""
    assert record.node_facts is not None  # this build's records hold them
    node = record.node_facts[0]
    got = node.tools_digest
    if got is None:
        raise Failed(4, "PRISM's toolchain is unknown: " + _tool_errors(node.tools))
    if got != tools_digest:
        raise Failed(
            4,
            "PRISM and the harness ran different toolchains: tools_digest "
            f"{got} vs {tools_digest}",
        )


def _tool_errors(tools: Sequence[ToolIdentity]) -> str:
    return "; ".join(f"{t.name}: {t.error}" for t in tools if t.error is not None)


def _phase(record: RunRecord, name: str) -> PhaseRecord:
    return next(p for p in record.phases if p.name == name)


def _ops(phase: PhaseRecord) -> dict[str, int]:
    """Return the NFS calls of each op that `phase` counted, over every entry."""
    ops: dict[str, int] = {}
    for entry in phase.client or []:
        for op, calls in (entry.calls or {}).items():
            ops[op] = ops.get(op, 0) + calls.ops
    return ops


def _prism_sample(steady: PhaseRecord) -> Sample:
    latency = steady.latency
    assert latency.histogram is not None  # this build's records keep one
    return Sample(
        RoundStat(latency.n, latency.p50_ns), latency.histogram.counts, _ops(steady)
    )


def _harness_run(
    c: _Checked,
    plans: list[list[tuple[int, ToolCall]]],
    shape: RepoShape,
    hub: str,
    work: Path,
    run_dir: Path,
    stem: Path,
) -> Sample:
    """Clone a fresh workspace per agent under `work`, untimed, as PRISM's startup
    phase does, then run every agent's replay at once on its plan, check each call
    against the plan, remove `work`, and return the run's sample. The replays'
    results go to `<stem>-a<j>.jsonl`."""
    path = os.environ.get("PATH", os.defpath)
    workspaces, envs = [], []
    for j in range(len(plans)):
        home = work / f"a{j}" / "home"
        home.mkdir(parents=True)
        run_git("clone", "--quiet", "--no-hardlinks", hub, str(work / f"a{j}" / "ws"))
        # `pwd` prints the physical path, which `normalize` replaces.
        workspaces.append(os.path.realpath(work / f"a{j}" / "ws"))
        envs.append(child_env(path=path, home=str(home), seed=c.params.seed))
    run_dir.mkdir(exist_ok=True)
    release = run_dir / "go"
    for j, (plan, ws) in enumerate(zip(plans, workspaces, strict=True)):
        doc = _plan_doc(plan, j, ws, run_dir, c)
        (run_dir / f"a{j}.json").write_text(json.dumps(doc))
        (run_dir / f"ready.{j}").unlink(missing_ok=True)
    if not release.exists():
        os.mkfifo(release)
    lines, ops = _replay(c, run_dir, envs, work.parent)
    stem.parent.mkdir(parents=True, exist_ok=True)
    calls: list[int] = []
    for j, (plan, ws) in enumerate(zip(plans, workspaces, strict=True)):
        calls += check_agent(j, lines[j], plan, shape, ws, c.duration_s, c.mode)
        shutil.move(run_dir / f"a{j}.jsonl", f"{stem}-a{j}.jsonl")
    shutil.rmtree(work)
    calls.sort()
    return Sample(round_stat_exact(calls), latency_histogram(calls).counts, ops)


def _plan_doc(
    plan: list[tuple[int, ToolCall]],
    agent: int,
    ws: str,
    run_dir: Path,
    c: _Checked,
) -> dict[str, Any]:
    """Return the plan file of `agent` that tools/fidelity/replay_msa.py reads.
    Under `--control` each command runs twice, each time in a subshell, so a `cd`
    of the first does not move the second."""
    return {
        "agent": agent,
        "workspace": ws,
        "duration_s": c.duration_s,
        "timeout_s": CALL_TIMEOUT_S,
        "release": str(run_dir / "go"),
        "ready": str(run_dir / f"ready.{agent}"),
        "results": str(run_dir / f"a{agent}.jsonl"),
        "turns": [
            {
                "turn": t,
                "think_ns": think,
                "calls": [
                    {
                        "cls": call.cls,
                        "command": f"({call.command}); ({call.command})"
                        if c.mode == "control"
                        else call.command,
                    }
                ],
            }
            for t, (think, call) in enumerate(plan)
        ],
    }


def _replay(
    c: _Checked, run_dir: Path, envs: list[dict[str, str]], target: Path
) -> tuple[list[list[dict[str, Any]]], dict[str, int]]:
    """Start one replay per agent, release them all at once when every one is
    ready, wait for them to end, and return each one's result lines and the NFS
    calls of each op on `target` from the release to the end, empty off NFS.
    Raises Failed (exit 4) when a replay exits nonzero, is not ready within
    `READY_S`, or does not end within `END_S` after the deadline, or when an NFS
    op count of `target` fell during the replay, as after a remount, so its op
    mix is unknown."""
    procs: list[subprocess.Popen[bytes]] = []
    logs = [run_dir / f"a{j}.log" for j in range(len(envs))]
    # Opened for reading and writing, the FIFO waits for no reader, and every
    # replay that opens it before its ready file exists sees one end of file.
    writer = os.open(run_dir / "go", os.O_RDWR)
    try:
        for j, env in enumerate(envs):
            with logs[j].open("wb") as log:
                argv = [c.python, "-I", str(REPLAY), str(run_dir / f"a{j}.json")]
                procs.append(subprocess.Popen(argv, env=env, stdout=log, stderr=log))
        start = time.monotonic()
        while not all((run_dir / f"ready.{j}").exists() for j in range(len(procs))):
            for j, proc in enumerate(procs):
                if proc.poll() is not None:
                    _exited(j, proc, logs[j])
            if time.monotonic() - start > READY_S:
                k = sum((run_dir / f"ready.{j}").exists() for j in range(len(procs)))
                raise Failed(
                    4,
                    f"only {k} of {len(procs)} harness agents were ready within "
                    f"{READY_S:g} s",
                )
            time.sleep(0.01)
        before = read_nfs_ops(str(target))
        os.close(writer)
        writer = -1
        limit = c.duration_s + END_S
        end = time.monotonic() + limit
        for j, proc in enumerate(procs):
            try:
                proc.wait(timeout=max(0.0, end - time.monotonic()))
            except subprocess.TimeoutExpired:
                raise Failed(
                    4, f"harness agent {j} did not end within {limit:g} s"
                ) from None
            if proc.returncode != 0:
                _exited(j, proc, logs[j])
        after = read_nfs_ops(str(target))
    finally:
        if writer >= 0:
            os.close(writer)
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    lines = [
        [
            json.loads(line)
            for line in (run_dir / f"a{j}.jsonl").read_text().splitlines()
        ]
        for j in range(len(procs))
    ]
    ops = used_ops(before, after) if before is not None and after is not None else {}
    if ops == "unknown":
        raise Failed(4, f"an NFS op count of {target} fell during the replay")
    return lines, ops


def _exited(j: int, proc: subprocess.Popen[bytes], log: Path) -> NoReturn:
    last = _last_line(log.read_bytes())
    raise Failed(4, f"harness agent {j} exited {proc.returncode}: {last}")


def _last_line(output: bytes) -> str:
    """Return the last line a child printed, which names its error, or `no output`."""
    lines = output.decode(errors="replace").strip().splitlines()
    return lines[-1] if lines else "no output"


def check_agent(
    j: int,
    lines: list[dict[str, Any]],
    plan: list[tuple[int, ToolCall]],
    shape: RepoShape,
    ws: str,
    duration_s: int,
    mode: Mode,
) -> list[int]:
    """Check the result `lines` of harness agent `j` against its `plan` in the
    workspace `ws`, and return the wall time of each call it ran, as PRISM times
    a turn of one call. Each call must exit as planned and, unless `mode` is
    `control`, give the output that `Replay` gives for the agent's calls so far,
    from the harness's output, in which stderr is merged into stdout. Raises
    Failed (exit 4) on the first difference and when the harness did not end at
    its deadline or at the end of its plan."""
    *records, last = lines
    if last["end"] not in ENDS:
        raise Failed(4, f"harness agent {j} ended with {last['end']}")
    replay = Replay(shape)
    walls = []
    for r in records:
        t = r["turn"]
        if t < 0:  # the harness's submit command, after the last turn
            continue
        call = plan[t][1]
        assert r["start_ns"] < duration_s * 10**9, (
            f"harness agent {j} turn {t} started at {r['start_ns']} ns, at or "
            f"after the {duration_s} s deadline"
        )
        walls.append(r["wall_ns"])
        where = f"harness agent {j} turn {t} ({call.cls}) '{call.command}'"
        if r["rc"] != call.code:
            raise Failed(4, f"{where} exited {r['rc']}, the plan expects {call.code}")
        if mode == "control":
            continue
        out = r["out"].encode()
        if normalize(call.cls, out, out, ws) != replay.output(call):
            raise Failed(
                4,
                f"{where}: output differs from the replay of the repository and "
                "the agent's edits",
            )
    return walls


def _rows(
    samples: dict[str, dict[str, list[Sample]]], nfs: bool
) -> tuple[ClassRow, StorageRow | None, TvdRow | None, dict[str, RoundStat]]:
    """Return the rows of the rounds and the pooled call medians by `<target>
    <side>`: the call times of every call, their storage row with a local
    target, else None, and on NFS their op-mix row, else None. The pooled medians are
    bucket midpoints on both sides, since PRISM's records keep histograms."""
    pooled = {
        f"{x} {side}": round_stat_counts(pool_histograms(s.counts for s in runs))
        for x, sides in samples.items()
        for side, runs in sides.items()
    }
    shared = samples["shared"]
    calls = class_row(
        [s.stat for s in shared["prism"]],
        [s.stat for s in shared["harness"]],
        pooled["shared prism"],
        pooled["shared harness"],
    )
    storage = None
    if "local" in samples:
        storage = storage_row(
            pooled["shared prism"],
            pooled["local prism"],
            pooled["shared harness"],
            pooled["local harness"],
        )
    op_mix = None
    if nfs:
        prism_ops = [s.ops for s in shared["prism"]]
        harness_ops = [s.ops for s in shared["harness"]]
        op_mix = tvd_row(prism_ops, harness_ops, aa_tvd(harness_ops))
    return calls, storage, op_mix, pooled


def doc_name(fs_type: str, n_agents: int, mode: Mode) -> str:
    """Return the file name of a document, `fidelity-<fs>-n<N>[-aa|-control].json`."""
    suffix = "" if mode == "compare" else f"-{mode}"
    return f"fidelity-{fs_type}-n{n_agents}{suffix}.json"


def _write(
    c: _Checked, doc: FidelityDocument, pooled: dict[str, RoundStat], as_json: bool
) -> int:
    """Write the document and, for a storage row of a `compare` document that asks
    for recalibration, its issue body, print the document or its table, and return
    the exit code: 0 when the document ends as its mode expects, else 5."""
    path = c.out / doc_name(doc.fs_type, doc.n_agents, doc.mode)
    path.write_text(doc.model_dump_json(by_alias=True, indent=1) + "\n")
    issues = []
    row = doc.storage
    # An A/A or control document's storage gap measures the comparison, not
    # agent.tools.
    if row is not None and row.issue and doc.mode == "compare":
        issue = path.with_name(f"recalibration-{doc.fs_type}-n{doc.n_agents}.md")
        issue.write_text(issue_body(doc, row, pooled, path.name))
        issues.append(issue)
    if as_json:
        print(doc.model_dump_json(by_alias=True))
    else:
        agents = "agent" if doc.n_agents == 1 else "agents"
        local = f", local pair {doc.local_fs_type}" if doc.local_fs_type else ""
        print(
            f"agent.tools vs {HARNESS} {doc.harness.version} on {doc.fs_type}, "
            f"{doc.n_agents} {agents}/node, {doc.duration_s} s x {ROUNDS} rounds{local}"
        )
        rows = [
            ("kind", "verdict", "result"),
            *text_rows(doc, doc.harness.name),
        ]
        width = [max(len(r[k]) for r in rows) for k in range(2)]
        for kind, verdict, result in rows:
            print(f"{kind.ljust(width[0])}  {verdict.ljust(width[1])}  {result}")
        print(f"verdict: {doc.verdict}{mode_note(doc.mode, doc.verdict)}")
        for issue in issues:
            print(f"recalibration issue: {issue}")
        print(f"wrote {path}")
    return 0 if as_expected(doc.mode, doc.verdict) else 5


def issue_body(
    doc: FidelityDocument, row: StorageRow, pooled: dict[str, RoundStat], name: str
) -> str:
    """Return the body of the recalibration issue that `row` of `doc`, written as
    `name`, asks for, with the pooled call medians and counts of each side."""
    assert row.gap is not None and row.prism_ns is not None
    assert row.harness_ns is not None  # an issue row has a gap

    def ms(stat: RoundStat) -> str:
        assert stat.p50_ns is not None  # a judged storage row has calls
        return f"{stat.p50_ns / 1e6:.1f} ms"

    shared = f"{ms(pooled['shared prism'])} | {ms(pooled['shared harness'])}"
    local = f"{ms(pooled['local prism'])} | {ms(pooled['local harness'])}"
    calls = f"{pooled['shared prism'].n} | {pooled['shared harness'].n}"
    storage = f"{row.prism_ns / 1e6:+.1f} ms | {row.harness_ns / 1e6:+.1f} ms"
    return f"""\
Title: agent.tools recalibration: storage time per call {percent_text(row.gap)} from \
an open harness on {doc.fs_type} at {doc.n_agents} agents/node

agent.tools' storage time per call differs from {HARNESS} {doc.harness.version} \
replaying the same planned calls.

| | agent.tools | harness |
| --- | --- | --- |
| median call, shared target ({doc.fs_type}) | {shared} |
| median call, node-local pair ({doc.local_fs_type}) | {local} |
| storage time per call | {storage} |
| calls, shared target | {calls} |

Gap {percent_text(row.gap)} (rule: above 25% and above 200 us). Build \
{doc.source_digest}, tools {doc.tools_digest}, params {json.dumps(doc.params)}. \
Document: {name}.
"""


def _pr_text(args: argparse.Namespace) -> int:
    """Print the Markdown block that a PR description pastes as its fidelity
    evidence, one table row per document, and the count of recalibration issues
    of the `compare` documents. Raises Usage for a file that is not a document,
    and for documents of different PRISM builds."""
    docs = []
    for name in args.docs:
        try:
            docs.append(FidelityDocument.model_validate_json(Path(name).read_bytes()))
        except OSError as err:
            raise Usage(f"{name}: cannot read: {err.strerror}") from err
        except ValidationError as err:
            first = err.errors()[0]
            loc = ".".join(map(str, first["loc"]))
            raise Usage(f"{name}: {loc + ': ' if loc else ''}{first['msg']}") from err
    builds = sorted({d.source_digest for d in docs})
    if len(builds) > 1:
        raise Usage(
            f"documents come from builds {' and '.join(builds)}; run each on the "
            "PR head"
        )
    print("### Fidelity (V2)\n")
    print(
        f"agent.tools against {HARNESS} {docs[0].harness.version} (a scripted "
        "replay of the same planned calls, never at once), PRISM build "
        f"{builds[0]}, provisional bands:\n"
    )
    print(
        "| fs | agents/node | mode | call ratio | interval | op mix | control "
        "| verdict |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for d in docs:
        calls = d.calls
        ratio, interval = "-", "-"
        if calls.median_ratio is not None and calls.interval is not None:
            lo, hi = calls.interval
            ratio = f"{float(calls.median_ratio):.3f}"
            interval = f"{float(lo):.3f} to {float(hi):.3f}"
        mix = "not run"
        if d.op_mix is not None:
            tvd = d.op_mix.tvd
            mix = d.op_mix.verdict + ("" if tvd is None else f" {float(tvd):.3f}")
        control = "not run" if d.control is None else d.control.verdict
        verdict = d.verdict + mode_note(d.mode, d.verdict)
        cells = (d.fs_type, str(d.n_agents), d.mode, ratio, interval, mix, control)
        print(f"| {' | '.join(cells)} | {verdict} |")
    issues = sum(
        d.storage is not None and d.storage.issue for d in docs if d.mode == "compare"
    )
    print(
        f"\nRecalibration issues: {issues or 'none'}. "
        f"Documents: {', '.join(args.docs)}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
