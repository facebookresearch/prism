# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/agent_fidelity.py run` end to end against a stand-in PRISM and a stand-in
harness that runs the planned commands in real clones of a test tree: the rounds
and their order, the document of each mode, the storage pair and its issue, the
op mix and the agent.session control on NFS counters, and each failure of a run."""

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import agent_fidelity
import pytest
from agent_fidelity import main
from fidelity.judge import FidelityDocument
from support.fds import held
from support.profiles import small_tree_doc
from support.standins import stand_in_harness, stand_in_prism

from prism_bench.record import ToolIdentity
from prism_bench.scenarios.agent_tools import TOOLS
from prism_bench.source import source_digest
from prism_bench.stats import latency_histogram
from prism_bench.storage.clientstats import NfsOp
from prism_bench.toolchain import NodeTools, node_tools

pytestmark = pytest.mark.integration

MS = 10**6
TURN = 200 * MS
# 200 ms falls in the log2-linear-32 bucket from 197132288 to 201326591 ns:
# 2**27 plus 15 of its 32 steps of 2**22, and the next step less 1 ns.
MIDPOINT = (197_132_288 + 201_326_591) // 2


@pytest.fixture(scope="module")
def tools_digest() -> str:
    digest = node_tools(TOOLS).tools_digest
    assert digest is not None
    return digest


@pytest.fixture
def small(tree_dir: Path) -> None:
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))


@pytest.fixture
def shm() -> Iterator[Path]:
    """Yield a fresh directory on /dev/shm, a tmpfs, for the target, so the
    harness and the run dir under tmp_path are on another filesystem."""
    path = Path(tempfile.mkdtemp(dir="/dev/shm"))
    yield path
    shutil.rmtree(path)


def latency(ns: int) -> dict[str, Any]:
    """The latency fields of a steady phase of 4 turns of `ns` each."""
    counts = latency_histogram([ns] * 4).counts
    return {
        "n": 4,
        "p50_ns": ns,
        "histogram": {"scheme": "log2-linear-32", "counts": counts},
    }


def fidelity(
    tmp_path: Path,
    target: Path,
    prism: str,
    python: str,
    *flags: str,
    agents: int = 1,
) -> tuple[int, Path]:
    """Run `agent_fidelity.py run` on `target` with 4 turns of the test tree and
    no think, and return its exit code and its `--out` dir."""
    out = tmp_path / "out"
    argv = [
        "run",
        *("--target", str(target), "--agents", str(agents)),
        *("--harness-python", python, "--out", str(out), "--prism", prism),
        *("--duration-s", "10", "--set", "tree_profile=small"),
        *("--set", "think_scale=0", "--set", "iterations=4"),
        *flags,
    ]
    return main(argv), out


def read(path: Path) -> FidelityDocument:
    return FidelityDocument.model_validate_json(path.read_text())


def starts(err: str) -> list[list[str]]:
    """The round, target, and side of each stage line that starts a run."""
    return [line.split()[2:5] for line in err.splitlines() if line.endswith("start")]


def test_compare(
    tmp_path: Path,
    shm: Path,
    small: None,
    tools_digest: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Twelve rounds of PRISM and the harness on two agents, sides alternating,
    with the params passed to PRISM; equal turn times pass, and no harness
    workspace is left on the target while PRISM runs or after. The target is named through a symlink, so a call that prints
    its directory checks that the workspace path is the physical one. Seed 14
    gives the agents' first turns an edit, a cd, a search, a test, a view, and a
    run."""
    link = tmp_path / "link"
    link.symlink_to(shm)
    prism = stand_in_prism(
        tmp_path / "prism.py", {str(link): latency(TURN)}, source_digest(), tools_digest
    )
    python = stand_in_harness(tmp_path / "py", {str(shm): TURN})
    code, out = fidelity(tmp_path, link, prism, python, "--set", "seed=14", agents=2)
    assert code == 0
    doc = read(out / "fidelity-tmpfs-n2.json")
    assert (doc.mode, doc.source_digest, doc.tools_digest) == (
        "compare",
        source_digest(),
        tools_digest,
    )
    params = {
        "tree_profile": "small",
        "think_scale": 0,
        "iterations": 4,
        "seed": 14,
        "agents_per_rank": 2,
        "duration_s": 10,
    }
    resolved = {k: doc.params[k] for k in params}
    assert resolved == params | {
        "tree_profile": "small@1",
        "think_scale": 0.0,
        "duration_s": 10.0,
    }
    runs = [json.loads((out / "prism" / f"run-{i}").read_text()) for i in range(12)]
    sets = runs[0]["argv"]
    assert [sets[i + 1] for i, a in enumerate(sets) if a == "--set"] == [
        f"{k}={json.dumps(v)}" for k, v in params.items()
    ]
    assert [run["target"] for run in runs] == [[]] * 12
    assert (doc.harness.name, doc.harness.version) == ("mini-swe-agent", "2.4.6")
    assert (doc.harness.interpreter.path, doc.harness.interpreter.version) == (
        python,
        "Python 3.12.3 (stand-in)",
    )
    assert doc.run_ids == [f"agent.tools-{i}" for i in range(12)]
    calls = doc.calls
    assert (calls.verdict, calls.ratios) == ("pass", [Fraction(1)] * 12)
    assert (calls.prism_n, calls.harness_n) == (48, 96)
    assert (calls.prism_p50_ns, calls.harness_p50_ns) == (MIDPOINT, MIDPOINT)
    assert (doc.storage, doc.op_mix, doc.control, doc.verdict) == (
        None,
        None,
        None,
        "pass",
    )
    results = out / "harness" / "fidelity-tmpfs-n2"
    assert sorted(p.name for p in results.iterdir())[:3] == [
        "r0-shared-harness-a0.jsonl",
        "r0-shared-harness-a1.jsonl",
        "r1-shared-harness-a0.jsonl",
    ]
    assert len(list(results.iterdir())) == 24
    assert list(shm.iterdir()) == []
    io = capsys.readouterr()
    assert [s[2] for s in starts(io.err)] == [
        "prism",
        "harness",
        "harness",
        "prism",
    ] * 6
    assert starts(io.err)[:2] == [["0", "shared", "prism"], ["0", "shared", "harness"]]
    assert io.out.splitlines() == [
        "agent.tools vs mini-swe-agent 2.4.6 on tmpfs, 2 agents/node, 10 s x 12 rounds",
        "kind   verdict  result",
        (
            "ratio  pass     PRISM/mini-swe-agent 1.000, interval 1.000 to 1.000, "
            "band 0.9 to 1.1 (provisional)"
        ),
        "verdict: pass",
        f"wrote {out}/fidelity-tmpfs-n2.json",
    ]


@pytest.mark.parametrize(("harness_local_ms", "issue"), [(150, True), (100, False)])
def test_local_pair(
    tmp_path: Path,
    shm: Path,
    small: None,
    tools_digest: str,
    capsys: pytest.CaptureFixture[str],
    harness_local_ms: int,
    issue: bool,
) -> None:
    """With `--local`, each round runs both sides on the target, then on the
    node-local dir. PRISM's storage time per turn is 100 ms; the harness's 50 ms
    is a gap above the rule, which writes an issue body, and its 100 ms none."""
    local = tmp_path / "local"
    local.mkdir()
    walls = {str(shm): 200 * MS, str(local): harness_local_ms * MS}
    prism = stand_in_prism(
        tmp_path / "prism.py",
        {str(shm): latency(200 * MS), str(local): latency(100 * MS)},
        source_digest(),
        tools_digest,
    )
    python = stand_in_harness(tmp_path / "py", walls)
    code, out = fidelity(tmp_path, shm, prism, python, "--local", str(local))
    assert code == 0
    doc = read(out / "fidelity-tmpfs-n1.json")
    local_fs = doc.local_fs_type
    assert local_fs is not None and local_fs != "tmpfs"
    row = doc.storage
    assert row is not None
    assert (row.issue, doc.op_mix, doc.control) == (issue, None, None)
    issue_file = out / "recalibration-tmpfs-n1.md"
    assert issue_file.exists() == issue
    io = capsys.readouterr()
    assert io.out.splitlines()[0] == (
        "agent.tools vs mini-swe-agent 2.4.6 on tmpfs, 1 agent/node, 10 s x 12 rounds, "
        f"local pair {local_fs}"
    )
    assert (f"recalibration issue: {issue_file}" in io.out) == issue
    assert starts(io.err)[:8] == [
        ["0", "shared", "prism"],
        ["0", "shared", "harness"],
        ["0", "local", "prism"],
        ["0", "local", "harness"],
        ["1", "shared", "harness"],
        ["1", "shared", "prism"],
        ["1", "local", "harness"],
        ["1", "local", "prism"],
    ]
    assert len(starts(io.err)) == 48
    assert list(local.iterdir()) == []


def test_control_raises_no_issue(
    tmp_path: Path,
    shm: Path,
    small: None,
    tools_digest: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A control run's storage gap is the doubled commands', so with `--local` its
    issue row writes no issue body and prints no issue line."""
    local = tmp_path / "local"
    local.mkdir()
    walls = {str(shm): 200 * MS, str(local): 150 * MS}
    prism = stand_in_prism(
        tmp_path / "prism.py",
        {str(shm): latency(200 * MS), str(local): latency(100 * MS)},
        source_digest(),
        tools_digest,
    )
    python = stand_in_harness(tmp_path / "py", walls)
    flags = ("--local", str(local), "--control")
    code, out = fidelity(tmp_path, shm, prism, python, *flags)
    assert code == 5
    row = read(out / "fidelity-tmpfs-n1-control.json").storage
    assert row is not None and row.issue
    assert sorted(p.name for p in out.iterdir()) == [
        "fidelity-tmpfs-n1-control.json",
        "harness",
        "prism",
    ]
    assert "recalibration issue" not in capsys.readouterr().out


def test_aa_runs_no_prism(
    tmp_path: Path,
    shm: Path,
    small: None,
    tools_digest: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Under `--aa` a second harness run takes PRISM's place, so a prism that is
    not found is neither looked up nor run; `--json` prints the document."""
    python = stand_in_harness(tmp_path / "py", {str(shm): TURN})
    code, out = fidelity(tmp_path, shm, "no-such-prism", python, "--aa", "--json")
    assert code == 0
    doc = read(out / "fidelity-tmpfs-n1-aa.json")
    assert (doc.mode, doc.verdict, doc.run_ids) == ("aa", "pass", [])
    assert not (out / "prism").exists()
    assert FidelityDocument.model_validate_json(capsys.readouterr().out) == doc


@pytest.mark.parametrize(
    ("flags", "code", "verdict"),
    [
        ((), 5, "verdict: out_of_band"),
        (("--control",), 0, "verdict: out_of_band (control: expected)"),
    ],
)
def test_turns_out_of_band(
    tmp_path: Path,
    shm: Path,
    small: None,
    tools_digest: str,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
    code: int,
    verdict: str,
) -> None:
    """Harness turns twice PRISM's are out of band, a failure of a compare run
    and the expected end of a control run, whose harness gets each command
    twice, each in a subshell. Each mode keeps the harness results in a dir
    named by its document."""
    prism = stand_in_prism(
        tmp_path / "prism.py", {str(shm): latency(TURN)}, source_digest(), tools_digest
    )
    python = stand_in_harness(tmp_path / "py", {str(shm): 2 * TURN})
    assert fidelity(tmp_path, shm, prism, python, *flags)[0] == code
    name = "fidelity-tmpfs-n1-control" if flags else "fidelity-tmpfs-n1"
    [path] = (tmp_path / "out").glob("fidelity-*.json")
    assert path.name == f"{name}.json"
    assert read(path).calls.ratios == [Fraction(1, 2)] * 12
    assert verdict in capsys.readouterr().out.splitlines()
    results = tmp_path / "out/harness" / name / "r0-shared-harness-a0.jsonl"
    lines = results.read_text()
    first = json.loads(lines.splitlines()[0])["command"]
    once = "python3 -m unittest -q p001.p000.test_m0000"
    assert first == (f"({once}); ({once})" if flags else once)


@pytest.mark.parametrize(("agents", "flags"), [(1, ()), (2, ()), (1, ("--aa",))])
def test_nfs_op_mix(
    tmp_path: Path,
    shm: Path,
    small: None,
    tools_digest: str,
    monkeypatch: pytest.MonkeyPatch,
    agents: int,
    flags: tuple[str, ...],
) -> None:
    """On NFS each side's op counts make the op-mix row, PRISM's summed over its
    client entries, and in a compare run at one agent agent.session runs once on
    the target as the control that must fail. An A/A run has no control."""
    reads = iter(range(1000))

    def counters(path: str) -> dict[str, NfsOp]:
        k = next(reads)
        ops = {"GETATTR": 300 * k, "READDIRPLUS": 100 * k, "SEQUENCE": 7 * k}
        return {op: NfsOp(n, n, 0, 0, 0, 0, 0, 0) for op, n in ops.items()}

    monkeypatch.setattr(agent_fidelity, "read_nfs_ops", counters)
    calls = {"ops": 0, "bytes_sent": 0, "bytes_recv": 0, "rtt_sum_ns": 0}
    calls |= {"execute_sum_ns": 0, "errors": 0}
    getattr_ = {"GETATTR": calls | {"ops": 200}, "READDIRPLUS": calls | {"ops": 100}}
    client: dict[str, list[dict[str, Any]]] = {
        "agent.tools": [
            {"node": 0, "op_class": "metadata", "calls": getattr_},
            {
                "node": 1,
                "op_class": "metadata",
                "calls": {"GETATTR": calls | {"ops": 100}},
            },
            {"node": 2},
        ],
        "agent.session": [
            {
                "node": 0,
                "op_class": "metadata",
                "calls": {"LOOKUP": calls | {"ops": 400}},
            }
        ],
    }
    prism = stand_in_prism(
        tmp_path / "prism.py",
        {str(shm): latency(TURN)},
        source_digest(),
        tools_digest,
        client=client,
    )
    python = stand_in_harness(tmp_path / "py", {str(shm): TURN})
    code, out = fidelity(tmp_path, shm, prism, python, *flags, agents=agents)
    assert code == 0
    [path] = out.glob("fidelity-*.json")
    doc = read(path)
    mix = doc.op_mix
    assert mix is not None
    assert (mix.verdict, mix.tvd, mix.aa_tvd) == ("pass", Fraction(0), Fraction(0))
    assert mix.prism_ops == {"GETATTR": 3600, "READDIRPLUS": 1200}
    assert mix.harness_ops == {"GETATTR": 3600, "READDIRPLUS": 1200}
    if agents == 1 and not flags:
        assert doc.control is not None
        assert (doc.control.run_id, doc.control.verdict, doc.control.tvd) == (
            "agent.session-0",
            "fails_as_expected",
            Fraction(1),
        )
    else:
        assert (doc.control, (out / "control").exists()) == (None, False)


@pytest.mark.parametrize(
    ("prism_kw", "harness_kw", "code", "message"),
    [
        (
            {"status": "failed", "code": 4},
            {},
            4,
            "prism run agent.tools exited 4: verify_mismatch: late",
        ),
        (
            {
                "status": "skipped",
                "code": 3,
                "error": {
                    "kind": "missing_dependency",
                    "message": "requirement rg is missing",
                    "rank": 0,
                },
            },
            {},
            3,
            (
                "prism run agent.tools exited 3: missing_dependency: requirement rg "
                "is missing"
            ),
        ),
        (
            {"show": False, "code": 2},
            {},
            4,
            "prism run agent.tools exited 2: prism: error: stand-in",
        ),
        (
            {"digest": "0a1b2c3d4e5f"},
            {},
            4,
            (
                "prism run agent.tools came from build "
                "0a1b2c3d4e5f, this driver plans with build {build}; pass --prism that "
                "runs this tree"
            ),
        ),
        (
            {"tools_digest": "0" * 16},
            {},
            4,
            (
                "PRISM and the harness ran different "
                "toolchains: tools_digest 0000000000000000 vs {tools}"
            ),
        ),
        pytest.param(
            {
                "tools_digest": None,
                "tools": [{"name": "git", "error": "version: no exit in 10 s"}],
            },
            {},
            4,
            "PRISM's toolchain is unknown: git: version: no exit in 10 s",
            id="unknown-prism-toolchain",
        ),
        ({"sleep_s": 5.0}, {}, 4, "prism run agent.tools did not exit in 0.5 s"),
        ({}, {"exit": 7}, 4, "harness agent 0 exited 7: stand-in failed"),
        ({}, {"late_exit": 9}, 4, "harness agent 0 exited 9: stand-in failed late"),
        (
            {},
            {"ready": False},
            4,
            "only 0 of 1 harness agents were ready within 0.5 s",
        ),
        ({}, {"hang_s": 5.0}, 4, "harness agent 0 did not end within 1.5 s"),
    ],
)
def test_failed_runs(
    tmp_path: Path,
    shm: Path,
    small: None,
    tools_digest: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    prism_kw: dict[str, Any],
    harness_kw: dict[str, Any],
    code: int,
    message: str,
) -> None:
    """A PRISM run that fails, prints no record, comes from another build or
    toolchain, or hangs, and a harness agent that exits before or after the
    release, is never ready, or hangs each end the run with exit 4, and a PRISM
    run skipped for a missing tool with exit 3. Each writes no document, leaves
    the target empty, and leaves no descriptor open and no harness agent
    running."""
    monkeypatch.setattr(agent_fidelity, "RUN_TIMEOUT_S", 0.5)
    monkeypatch.setattr(agent_fidelity, "READY_S", 0.5)
    monkeypatch.setattr(agent_fidelity, "END_S", 0.5)
    settings = {
        "digest": source_digest(),
        "tools_digest": tools_digest,
        "error": {"kind": "verify_mismatch", "message": "late", "rank": None},
    }
    prism = stand_in_prism(
        tmp_path / "prism.py", {str(shm): latency(TURN)}, **(settings | prism_kw)
    )
    python = stand_in_harness(tmp_path / "py", {str(shm): TURN}, **harness_kw)
    out = tmp_path / "out"
    argv = [
        "run",
        *("--target", str(shm), "--agents", "1", "--harness-python", python),
        *("--out", str(out), "--prism", prism, "--duration-s", "1"),
        *("--set", "tree_profile=small", "--set", "think_scale=0"),
        *("--set", "iterations=4"),
    ]
    if harness_kw:
        argv.append("--aa")
    fds = held()
    assert main(argv) == code
    err = capsys.readouterr().err.splitlines()[-1]
    build = source_digest()
    assert err == "agent_fidelity: " + message.format(build=build, tools=tools_digest)
    assert not list(out.glob("fidelity-*.json"))
    assert list(shm.iterdir()) == []
    assert held() - fds == set()
    pid_file = tmp_path / "py.pid"
    assert pid_file.exists() == bool(harness_kw)
    if harness_kw:
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)


def test_unknown_harness_toolchain_refuses_before_runs(
    tmp_path: Path,
    shm: Path,
    small: None,
    tools_digest: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A harness toolchain that could not be identified ends the run with exit 4
    naming the tool's error, before any PRISM run or harness agent starts."""
    git = ToolIdentity(name="git", error="version: no exit in 10 s")
    monkeypatch.setattr(
        agent_fidelity, "node_tools", lambda _: NodeTools([git], None, None, None)
    )
    prism = stand_in_prism(
        tmp_path / "prism.py", {str(shm): latency(TURN)}, source_digest(), tools_digest
    )
    python = stand_in_harness(tmp_path / "py", {str(shm): TURN})

    code, out = fidelity(tmp_path, shm, prism, python)

    assert code == 4
    assert capsys.readouterr().err == (
        "agent_fidelity: the harness's toolchain is unknown: git: version: no exit in 10 s\n"
    )
    assert list(out.iterdir()) == []
    assert not (tmp_path / "py.pid").exists()
