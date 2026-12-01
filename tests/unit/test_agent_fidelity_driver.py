# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""tools/agent_fidelity.py: the turns the harness replays, the checks of a harness
agent's results against its plan, the harness check, the usage errors of `run`,
a replay whose op counts fell, the recalibration issue body, the document's
name, and `pr-text`."""

import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import agent_fidelity
import pytest
from agent_fidelity import Failed, check_agent, doc_name, issue_body, main, prefix
from fidelity.judge import (
    FidelityDocument,
    RoundStat,
    class_row,
    control_row,
    storage_row,
    tvd_row,
)
from support.profiles import small_tree_doc
from support.standins import stand_in_harness

from prism_bench.scenarios.agent_tools import AgentToolsParams, CommandTable, ToolCall
from prism_bench.scenarios.reposhape import RepoShape, repo_shape
from prism_bench.storage.clientstats import NfsOp, parse_nfs_ops

MOUNTSTATS = Path(__file__).parents[1] / "fixtures" / "mountstats"


@pytest.fixture
def small(tree_dir: Path) -> RepoShape:
    """Install the test tree profile `small@1` and return its text tree at seed 0."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    return repo_shape("small@1", 0, "text")


@pytest.fixture
def shm() -> Iterator[Path]:
    """Yield a fresh directory on /dev/shm, a tmpfs, so a target there is on
    another filesystem than the test's tmp_path."""
    path = Path(tempfile.mkdtemp(dir="/dev/shm"))
    yield path
    shutil.rmtree(path)


def test_prefix() -> None:
    """Turns run until their summed think gaps reach the limit, that turn
    included, or all of them."""
    gaps = [10**9, 2 * 10**9, 3 * 10**9, 4 * 10**9]
    assert prefix(gaps, 6 * 10**9) == 3
    assert prefix(gaps, 6 * 10**9 - 1) == 3
    assert prefix(gaps, 6 * 10**9 + 1) == 4
    assert prefix([0] * 10, 6 * 10**9) == 10


def test_plan_turns(small: RepoShape) -> None:
    """Each turn holds its planned call; with no think every planned turn is kept,
    and with think only those up to the deadline."""
    params = AgentToolsParams.model_validate({"tree_profile": "small", "iterations": 3})
    table = CommandTable(params.model_copy(update={"think_scale": 0.0}), small)
    turns = agent_fidelity.plan_turns(table, 0, 30)
    assert [(think, call.command) for think, call in turns] == [
        (0, "python3 -m unittest -q p001.p000.test_m0000"),
        (0, "cat p000/test_m0000.py"),
        (0, "cat p000/test_m0000.py"),
    ]
    table = CommandTable(params.model_copy(update={"think_scale": 10.0}), small)
    turns = agent_fidelity.plan_turns(table, 0, 1)
    gaps = [think for think, _ in turns]
    assert 1 <= len(gaps) < 3
    assert sum(gaps[:-1]) < 10**9 <= sum(gaps)


ROOT = ToolCall("other", "cd . && pwd", 0, ".")
IGNORE = ToolCall("view", "cat .gitignore", 0, ".gitignore")
SUBMIT = {"turn": -1, "call": 0, "cls": "submit", "start_ns": 900, "wall_ns": 1}


def plan(shape: RepoShape) -> list[tuple[int, ToolCall]]:
    """Three turns: the root's path, the `.gitignore`, and a search for a token
    that no file holds, which exits 1."""
    assert shape.text is not None
    absent = next(t.name for t in shape.text.tokens if not t.hits)
    search = ToolCall("search", f"grep -rn {absent} .", 1, absent)
    return [(0, ROOT), (0, IGNORE), (5, search)]


def call(t: int, k: int, start: int, wall: int, rc: int, out: str) -> dict[str, Any]:
    return {
        "turn": t,
        "call": k,
        "start_ns": start,
        "wall_ns": wall,
        "rc": rc,
        "cpu_us": 0,
        "out": out,
    }


def results(*records: dict[str, Any], end: str = "Submitted") -> list[dict[str, Any]]:
    return [*records, {"agent": 3, "end": end, "commands": len(records)}]


def test_check_agent_call_times(small: RepoShape) -> None:
    """Each call's time is its wall time, the submit command's left out. The
    harness's output, stderr merged into stdout, is normalized with the agent's
    own workspace, and a run that ends at its deadline has no submit record."""
    ignore = "__pycache__/\n*.py[cod]\n\n"
    ran = [
        call(0, 0, 100, 50, 0, "/w/a3\n"),
        call(1, 0, 200, 30, 0, ignore),
        call(2, 0, 1000, 40, 1, ""),
    ]
    turns = plan(small)
    lines = results(*ran, SUBMIT)
    assert check_agent(3, lines, turns, small, "/w/a3", 30, "compare") == [50, 30, 40]
    lines = results(*ran[:2], end="TimeExceeded")
    assert check_agent(3, lines, turns, small, "/w/a3", 30, "compare") == [50, 30]


def test_check_agent_failures(small: RepoShape) -> None:
    """A wrong exit code, an output the replay does not give, a turn started at
    the deadline, and another end of the harness each fail the run."""
    turns = plan(small)
    rc = [call(0, 0, 100, 50, 0, "/w/a3\n"), call(1, 0, 200, 30, 2, "")]
    with pytest.raises(Failed) as err:
        check_agent(3, results(*rc), turns, small, "/w/a3", 30, "compare")
    assert (err.value.code, str(err.value)) == (
        4,
        "harness agent 3 turn 1 (view) 'cat .gitignore' exited 2, the plan expects 0",
    )
    other = [call(0, 0, 100, 50, 0, "/w/a2\n")]
    with pytest.raises(Failed) as err:
        check_agent(3, results(*other), turns, small, "/w/a3", 30, "compare")
    assert (err.value.code, str(err.value)) == (
        4,
        (
            "harness agent 3 turn 0 (other) 'cd . && pwd': output differs from the "
            "replay of the repository and the agent's edits"
        ),
    )
    late = [call(0, 0, 100, 50, 0, "/w/a3\n"), call(1, 0, 30 * 10**9, 50, 0, "")]
    with pytest.raises(
        AssertionError,
        match="^harness agent 3 turn 1 started at 30000000000 ns, at or after the "
        "30 s deadline$",
    ):
        check_agent(3, results(*late), turns, small, "/w/a3", 30, "compare")
    with pytest.raises(Failed, match="^harness agent 3 ended with LimitsExceeded$"):
        check_agent(3, results(end="LimitsExceeded"), turns, small, "/w/a3", 30, "aa")


def test_check_agent_control(small: RepoShape) -> None:
    """Under `control` every command ran twice, so only exit codes are checked."""
    twice = [call(0, 0, 100, 50, 0, "/w/a3\n/w/a3\n"), call(1, 0, 200, 30, 0, "x")]
    lines = results(*twice)
    assert check_agent(3, lines, plan(small), small, "/w/a3", 30, "control") == [50, 30]


def run_flags(target: Path, python: str, out: Path, *extra: str) -> list[str]:
    return [
        "run",
        "--target",
        str(target),
        "--agents",
        "1",
        "--harness-python",
        python,
        "--out",
        str(out),
        "--prism",
        sys.executable,
        *extra,
    ]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--agents", "0"], "--agents must be 1 to 256, got 0"),
        (["--agents", "257"], "--agents must be 1 to 256, got 257"),
        (
            ["--duration-s", "0"],
            "--duration-s must be a whole number of seconds from 1 to 3600",
        ),
        (
            ["--duration-s", "3601"],
            "--duration-s must be a whole number of seconds from 1 to 3600",
        ),
        (["--aa", "--control"], "--aa and --control exclude each other"),
        (["--set", "agents_per_rank=2"], "--set agents_per_rank is given by --agents"),
        (["--set", "duration_s=9"], "--set duration_s is given by --duration-s"),
        (
            ["--set", "think_scale=-1"],
            "--set think_scale: Input should be greater than or equal to 0",
        ),
        (
            ["--set", "iterations=0"],
            "--set iterations=0 runs no steady turns to compare",
        ),
        (
            ["--set", "harness=home"],
            (
                "--set harness=home adds harness home writes to PRISM's turns, which "
                "the replay does not make"
            ),
        ),
        (["--local", "/no-such-dir"], "--local must be an existing directory"),
        (
            ["--local", "/proc"],
            (
                "--local /proc is on proc, not a node-local filesystem "
                "(ext4, xfs, btrfs, tmpfs)"
            ),
        ),
    ],
)
def test_usage_errors(
    tmp_path: Path,
    shm: Path,
    extra: list[str],
    message: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    python = stand_in_harness(tmp_path / "py", {})
    argv = run_flags(shm, python, tmp_path / "out", *extra)
    assert main(argv) == 2
    assert capsys.readouterr().err == f"agent_fidelity: {message}\n"


def test_path_errors(
    tmp_path: Path, shm: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing target, an `--out` that is a file, a harness python that cannot
    run or is a directory, and a prism that is not found."""
    python = stand_in_harness(tmp_path / "py", {})
    (tmp_path / "file").touch()
    cases = [
        (run_flags(tmp_path / "none", python, tmp_path / "out"), 2),
        (run_flags(shm, python, tmp_path / "file"), 2),
        (run_flags(shm, str(tmp_path / "file"), tmp_path / "out"), 2),
        (run_flags(shm, str(tmp_path), tmp_path / "out"), 2),
        (run_flags(shm, python, tmp_path / "out", "--prism", "no-such-prism"), 3),
        (run_flags(shm, python, tmp_path / "out", "--prism", ""), 3),
    ]
    assert [main(argv) for argv, _ in cases] == [code for _, code in cases]
    assert capsys.readouterr().err.splitlines() == [
        "agent_fidelity: --target must be an existing directory",
        "agent_fidelity: --out must be a directory",
        f"agent_fidelity: --harness-python {tmp_path}/file is not executable",
        f"agent_fidelity: --harness-python {tmp_path} is not executable",
        "agent_fidelity: prism not found; pass --prism",
        "agent_fidelity: prism not found; pass --prism",
    ]


def test_harness_on_the_target(
    tmp_path: Path, shm: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The harness python's dir, also when the python is a venv's symlink that
    leads off the target, the dir of the replays' results, or `--local` on the
    target's filesystem is refused before anything runs."""
    target = tmp_path / "target"
    target.mkdir()
    python = stand_in_harness(tmp_path / "py", {})
    mount = subprocess.run(
        ["findmnt", "-n", "-r", "-o", "TARGET,FSTYPE", "--target", str(tmp_path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    assert main(run_flags(target, python, tmp_path / "out")) == 2
    assert capsys.readouterr().err == (
        f"agent_fidelity: harness {tmp_path} is on the target filesystem "
        f"({mount[1]} {mount[0]}); put it on node-local storage\n"
    )
    (shm / "target").mkdir()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(tempfile, "tempdir", str(shm))
        assert main(run_flags(shm / "target", python, tmp_path / "out")) == 2
    shm_mount = subprocess.run(
        ["findmnt", "-n", "-r", "-o", "TARGET", "--target", str(shm)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert capsys.readouterr().err == (
        f"agent_fidelity: run dir {shm} is on the target filesystem (tmpfs "
        f"{shm_mount}); point TMPDIR at node-local storage\n"
    )
    venv = shm / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(python)
    assert main(run_flags(shm / "target", str(venv / "python"), tmp_path / "out")) == 2
    assert capsys.readouterr().err == (
        f"agent_fidelity: harness {venv} is on the target filesystem (tmpfs "
        f"{shm_mount}); put it on node-local storage\n"
    )
    argv = run_flags(shm / "target", python, tmp_path / "out", "--local", str(shm))
    assert main(argv) == 2
    assert capsys.readouterr().err == (
        f"agent_fidelity: --local {shm} is on the target filesystem (tmpfs "
        f"{shm_mount}), so the storage pair would subtract the target from itself\n"
    )


def test_replay_with_fallen_op_counts_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the target's NFS op counts fell between the readings around a
    replay, here READ and SEQUENCE from the pNFS read to the pNFS mount
    reading, as after a remount, the replay's op mix is unknown, so the run
    fails with exit 4 and writes no document."""
    readings = iter(["pnfs-read", "pnfs-before"])

    def read_ops(path: str) -> dict[str, NfsOp] | None:
        text = (MOUNTSTATS / f"{next(readings)}.txt").read_text()
        return parse_nfs_ops(text, "/mnt/with space")

    monkeypatch.setattr(agent_fidelity, "read_nfs_ops", read_ops)
    (tmp_path / "go").touch()
    checked = cast(Any, SimpleNamespace(duration_s=1.0))
    with pytest.raises(Failed) as err:
        agent_fidelity._replay(checked, tmp_path, [], tmp_path)
    assert (err.value.code, str(err.value)) == (
        4,
        f"an NFS op count of {tmp_path} fell during the replay",
    )


def test_usage_error_with_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--json"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"]["kind"] == "usage"
    assert out["error"]["message"].startswith("the following arguments are required")


def test_harness_check(
    tmp_path: Path,
    shm: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A python that imports another version of the harness, one that cannot
    import it, one that prints the pinned version but exits nonzero with no
    output, and one that does not answer in time each exit 3."""
    monkeypatch.setattr(agent_fidelity, "CHECK_S", 0.5)
    other = stand_in_harness(tmp_path / "other", {}, version="2.4.5")
    failing = stand_in_harness(tmp_path / "failing", {}, check_exit=1)
    slow = stand_in_harness(tmp_path / "slow", {}, check_s=5.0)
    pythons = [other, sys.executable, failing, slow]
    codes = [main(run_flags(shm, p, tmp_path / "out")) for p in pythons]
    fix = "tools/fidelity/setup_harness.sh DIR installs it"
    assert codes == [3, 3, 3, 3]
    assert capsys.readouterr().err.splitlines() == [
        (
            f"agent_fidelity: --harness-python {other} cannot import mini-swe-agent "
            f"2.4.6: it has 2.4.5; {fix}"
        ),
        (
            f"agent_fidelity: --harness-python {sys.executable} cannot import "
            "mini-swe-agent 2.4.6: ModuleNotFoundError: No module named "
            f"'minisweagent'; {fix}"
        ),
        (
            f"agent_fidelity: --harness-python {failing} cannot import "
            f"mini-swe-agent 2.4.6: no output; {fix}"
        ),
        (
            f"agent_fidelity: --harness-python {slow} cannot import mini-swe-agent "
            f"2.4.6: no exit in 0.5 s; {fix}"
        ),
    ]
    assert list(shm.iterdir()) == []


@pytest.mark.parametrize(
    ("mode", "name"),
    [
        ("compare", "fidelity-nfs4-n16.json"),
        ("aa", "fidelity-nfs4-n16-aa.json"),
        ("control", "fidelity-nfs4-n16-control.json"),
    ],
)
def test_doc_name(mode: Any, name: str) -> None:
    assert doc_name("nfs4", 16, mode) == name


def stats(*p50_ms: float) -> list[RoundStat]:
    return [RoundStat(40, round(ms * 10**6)) for ms in p50_ms]


def document(
    mode: Any, ratio_ms: float, build: str = "3f1c9a20b7d4", nfs: bool = False
) -> FidelityDocument:
    """A document at 16 agents/node on nfs4 with an xfs pair, whose PRISM calls
    take `ratio_ms` ms each round against 10 ms of the harness, and whose storage
    times are 14.2 ms against 10.1 ms."""
    calls = class_row(
        stats(*[ratio_ms] * 12),
        stats(*[10] * 12),
        RoundStat(480, round(ratio_ms * 10**6)),
        RoundStat(480, 10_000_000),
    )
    gap = storage_row(
        RoundStat(480, 212_400_000),
        RoundStat(480, 198_200_000),
        RoundStat(470, 206_900_000),
        RoundStat(470, 196_800_000),
    )
    mix = [{"GETATTR": 300, "READDIRPLUS": 100}] * 12
    op_mix = tvd_row(mix, mix, Fraction(0)) if nfs else None
    control = control_row({"LOOKUP": 400}, mix[0], "agent.session-0") if nfs else None
    return FidelityDocument.model_validate(
        {
            "schema": "prism.fidelity/v1",
            "scenario": "agent.tools",
            "scenario_version": 1,
            "source_digest": build,
            "params": {"agents_per_rank": 16, "duration_s": 30},
            "mode": mode,
            "harness": {
                "name": "mini-swe-agent",
                "version": "2.4.6",
                "interpreter": {"name": "python", "version": "Python 3.12.3"},
            },
            "tools_digest": "01ed0d7e8dd04a61",
            "run_ids": [],
            "n_agents": 16,
            "duration_s": 30,
            "fs_type": "nfs4",
            "local_fs_type": "xfs",
            "calls": calls,
            "storage": gap,
            "op_mix": op_mix,
            "control": control,
            "verdict": calls.verdict,
        }
    )


def test_issue_body() -> None:
    doc = document("compare", 10.3)
    pooled = {
        "shared prism": RoundStat(480, 212_400_000),
        "local prism": RoundStat(480, 198_200_000),
        "shared harness": RoundStat(470, 206_900_000),
        "local harness": RoundStat(470, 196_800_000),
    }
    assert doc.storage is not None
    assert issue_body(doc, doc.storage, pooled, "fidelity-nfs4-n16.json") == (
        "Title: agent.tools recalibration: storage time per call 41% from an open "
        "harness on nfs4 at 16 agents/node\n"
        "\n"
        "agent.tools' storage time per call differs from mini-swe-agent 2.4.6 "
        "replaying the same planned calls.\n"
        "\n"
        "| | agent.tools | harness |\n"
        "| --- | --- | --- |\n"
        "| median call, shared target (nfs4) | 212.4 ms | 206.9 ms |\n"
        "| median call, node-local pair (xfs) | 198.2 ms | 196.8 ms |\n"
        "| storage time per call | +14.2 ms | +10.1 ms |\n"
        "| calls, shared target | 480 | 470 |\n"
        "\n"
        "Gap 41% (rule: above 25% and above 200 us). Build 3f1c9a20b7d4, tools "
        '01ed0d7e8dd04a61, params {"agents_per_rank": 16, "duration_s": 30}. '
        "Document: fidelity-nfs4-n16.json.\n"
    )


def test_issue_body_rounds_a_half_percent_gap_away_from_zero() -> None:
    """PRISM's storage time per call is 14.2 ms and the harness's 40 ms, a gap of
    exactly 64.5%, which the title and the rule line read as `65%`."""
    sides = [
        ("shared prism", 24_200_000),
        ("local prism", 10_000_000),
        ("shared harness", 50_000_000),
        ("local harness", 10_000_000),
    ]
    pooled = {name: RoundStat(480, ns) for name, ns in sides}
    row = storage_row(*pooled.values())
    lines = issue_body(document("compare", 10.3), row, pooled, "f.json").splitlines()
    assert lines[0] == (
        "Title: agent.tools recalibration: storage time per call 65% from an open "
        "harness on nfs4 at 16 agents/node"
    )
    assert lines[-1] == (
        "Gap 65% (rule: above 25% and above 200 us). Build 3f1c9a20b7d4, tools "
        '01ed0d7e8dd04a61, params {"agents_per_rank": 16, "duration_s": 30}. '
        "Document: f.json."
    )


def write(path: Path, doc: FidelityDocument) -> str:
    path.write_text(doc.model_dump_json(by_alias=True))
    return str(path)


def test_pr_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """One row per document, its call ratio and interval, op mix and control or
    `not run`, and its verdict with the mode's note; the storage issues of compare
    documents counted."""
    docs = [
        write(tmp_path / "a.json", document("compare", 10.3, nfs=True)),
        write(tmp_path / "b.json", document("control", 5.0)),
    ]
    assert main(["pr-text", *docs]) == 0
    assert capsys.readouterr().out == (
        "### Fidelity (V2)\n"
        "\n"
        "agent.tools against mini-swe-agent 2.4.6 (a scripted replay of the same "
        "planned calls, never at once), PRISM build 3f1c9a20b7d4, provisional "
        "bands:\n"
        "\n"
        "| fs | agents/node | mode | call ratio | interval | op mix | control | "
        "verdict |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| nfs4 | 16 | compare | 1.030 | 1.030 to 1.030 | pass 0.000 | "
        "fails_as_expected | pass |\n"
        "| nfs4 | 16 | control | 0.500 | 0.500 to 0.500 | not run | not run | "
        "out_of_band (control: expected) |\n"
        "\n"
        f"Recalibration issues: 1. Documents: {docs[0]}, {docs[1]}.\n"
    )


def test_pr_text_too_few(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Call times and an op mix with too few calls give no ratio, interval, or
    distance, and with no storage issue the count reads none."""
    few = class_row(
        [RoundStat(2, 10**7)] * 12,
        stats(*[10] * 12),
        RoundStat(24, 10**7),
        RoundStat(480, 10**7),
    )
    short = tvd_row([{"GETATTR": 100}] * 12, [{"GETATTR": 100}] * 12, Fraction(0))
    update = {"calls": few, "storage": None, "op_mix": short}
    doc = document("compare", 10.0, nfs=True).model_copy(update=update)
    path = write(tmp_path / "c.json", doc)
    assert main(["pr-text", path]) == 0
    assert capsys.readouterr().out.splitlines()[-3:] == [
        "| nfs4 | 16 | compare | - | - | too_few | fails_as_expected | pass |",
        "",
        f"Recalibration issues: none. Documents: {path}.",
    ]


def test_pr_text_refusals(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Documents of two builds, a file that cannot be read, one that is not a
    document, and one that is not JSON are each a usage error."""
    a = write(tmp_path / "a.json", document("compare", 10.3))
    b = write(tmp_path / "b.json", document("compare", 10.3, build="0a1b2c3d4e5f"))
    (tmp_path / "c.json").write_text("{}")
    (tmp_path / "d.json").write_text("x")
    assert main(["pr-text", a, b]) == 2
    assert main(["pr-text", str(tmp_path / "none.json")]) == 2
    assert main(["pr-text", str(tmp_path / "c.json")]) == 2
    assert main(["pr-text", str(tmp_path / "d.json")]) == 2
    assert capsys.readouterr().err.splitlines() == [
        (
            "agent_fidelity: documents come from builds 0a1b2c3d4e5f and 3f1c9a20b7d4; "
            "run each on the PR head"
        ),
        f"agent_fidelity: {tmp_path}/none.json: cannot read: No such file or directory",
        f"agent_fidelity: {tmp_path}/c.json: schema: Field required",
        (
            f"agent_fidelity: {tmp_path}/d.json: Invalid JSON: expected value at "
            "line 1 column 1"
        ),
    ]
