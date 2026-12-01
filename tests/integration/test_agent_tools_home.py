# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`agent.tools` with `harness=home`: runs whose turns write transcripts and state
files, commit to a turn database, and run hooks in each agent's harness home,
their steady raw doc, verify, cleanup, and the checker's verdict, on the run's
target and on another mount."""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
from check_scenario import run_case
from support.profiles import small_tree_doc

from prism_bench.runner import run_job
from prism_bench.scenarios.agent_tools import AgentToolsScenario
from prism_bench.scenarios.child import run_child
from prism_bench.scenarios.home import (
    ACTION_PAD,
    HOOK_SOURCE,
    Harness,
    record_line,
    settings_bytes,
    state_bytes,
    text_pool,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def small(tree_dir: Path) -> None:
    """Install the test tree profile `small@1`."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))


def run(
    tmp_path: Path, params: dict[str, Any], target: Path | None = None
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """Run `agent.tools` of `small@1` with a harness home on `target`, by default
    `tmp_path/t`, turns back to back, and return the exit code, the record, and
    rank 0's steady raw doc."""
    params = {
        "tree_profile": "small",
        "think_scale": 0,
        "duration_s": None,
        "harness": "home",
        **params,
    }
    if target is None:
        target = tmp_path / "t"
        target.mkdir()
    out = tmp_path / "out"
    code = run_job("agent.tools", str(target), params, out, environ={})
    [path] = out.glob("*.json")
    [steady] = out.glob("*-agent/r0-steady.json")
    return code, json.loads(path.read_text()), json.loads(steady.read_text())


def test_forked_homes_on_home_target(
    small: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two forked agents each append two records a call, run a hook before each
    call, commit each turn to its own database, and rewrite the state at turns 1,
    3, and 5 in `${HOMES}/prism-agent/<run_id>`, and teardown removes every home
    file there. The turns' bytes are the session files' and the state reads and
    writes, and the steady doc sums both agents' parts and hooks, which the
    phase's children leave out."""
    (tmp_path / "homes").mkdir()
    monkeypatch.setenv("HOMES", str(tmp_path / "homes"))
    sessions = []
    real = Harness.remove

    def remove(self: Harness) -> None:
        sessions.append(os.path.getsize(self.transcript))
        real(self)

    monkeypatch.setattr(Harness, "remove", remove)
    params = {
        "agents_per_rank": 2,
        "iterations": 6,
        "state_every": 2,
        "home_target": "${HOMES}",
        "hooks_per_call": 1,
    }
    code, record, steady = run(tmp_path, params)

    assert (code, record["status"]) == (0, "ok")
    assert record["phases"][1]["ops"] == 12
    assert record["phases"][1]["child"]["children"] == 12
    assert len(sessions) == 2
    assert record["phases"][1]["bytes"] == sum(sessions) + 2 * 3 * 2 * 4096
    parts = steady["turn_part_ns"]
    assert {part: sums["ops"] for part, sums in parts.items()} == {
        "db": 12,
        "hooks": 12,
        "state": 6,
        "tools": 12,
        "transcript": 24,
    }
    hooks = steady["hooks"]
    assert (hooks["children"], hooks["exit_codes"], hooks["io"]) == (
        12,
        {"0": 12},
        None,
    )
    home = f"{tmp_path}/homes/prism-agent/{record['run_id']}"
    assert steady["mounts"]["home"]["path"] == home
    assert os.listdir(tmp_path / "homes") == []


def test_agent_db_on_home_target(small: None, tmp_path: Path) -> None:
    """One agent in the rank's process commits each turn to its own database and
    runs a hook before each call, the steady doc counts the hooks, and teardown
    removes every home file under `home_target`."""
    (tmp_path / "homes").mkdir()
    params: dict[str, Any] = {"iterations": 2, "state_every": 0}
    params |= {"records_per_call": 0, "hooks_per_call": 1}
    params |= {"home_target": str(tmp_path / "homes")}
    code, record, steady = run(tmp_path, params)

    assert (code, record["status"]) == (0, "ok")
    parts = steady["turn_part_ns"]
    assert {part: sums["ops"] for part, sums in parts.items()} == {
        "db": 2,
        "hooks": 2,
        "tools": 2,
    }
    assert (steady["hooks"]["children"], steady["hooks"]["exit_codes"]) == (
        2,
        {"0": 2},
    )
    assert os.listdir(tmp_path / "homes") == []


def test_harness_io_is_no_child_io(small: None, tmp_path: Path) -> None:
    """With one agent in the rank's process, the rank's IO counters hold the
    harness's own writes and reads in phase steady, so its `child.io` is unknown,
    while the clone of phase startup still counts its IO. No wait follows the kill
    of a harness turn's call, so steady's `child.groups_live` is None, while the
    clone's group, which the wait found empty, counts 0."""
    code, record, _ = run(tmp_path, {"iterations": 2, "state_every": 1})

    assert code == 0
    startup, steady = record["phases"]
    assert startup["child"]["io"] is not None
    assert (steady["child"]["children"], steady["child"]["io"]) == (2, None)
    assert (startup["child"]["groups_live"], steady["child"]["groups_live"]) == (
        0,
        None,
    )
    assert steady["child"]["io_unknown"] == (
        "rank 0: children of turns with the agent's own file IO, which the rank's "
        "/proc/self/io counts with theirs"
    )


def test_lost_record_fails_verify(
    small: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session file that loses its last record before verify fails the run,
    naming the file and the records written."""
    real = AgentToolsScenario.verify

    def drop(self: AgentToolsScenario, ctx: Any, params: Any) -> None:
        path = Path(f"{ctx.workdir}/harness/sessions/agent0.jsonl")
        path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
        real(self, ctx, params)

    monkeypatch.setattr(AgentToolsScenario, "verify", drop)
    code, record, _ = run(tmp_path, {"iterations": 6})

    assert code == 4
    assert record["error"]["kind"] == "verify_mismatch"
    path = f"{tmp_path}/t/prism-{record['run_id']}/harness/sessions/agent0.jsonl"
    assert record["error"]["message"] == f"{path}: holds 11 records, 12 written"


def test_stale_state_read_fails_verify(
    small: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A state file set back to version 0 before turn 1 reads stale, and the run
    fails verify naming that read, though the file ends as written."""
    real = Harness.turn

    def turn(self: Harness, t: int, call: Any, hook: Any) -> Any:
        if t == 1:
            Path(self.state).write_bytes(state_bytes(text_pool(0), 0, 0))
        return real(self, t, call, hook)

    monkeypatch.setattr(Harness, "turn", turn)
    code, record, _ = run(tmp_path, {"iterations": 3, "state_every": 1})

    assert code == 4
    path = f"{tmp_path}/t/prism-{record['run_id']}/harness/agent0/state.json"
    assert record["error"]["message"] == (
        f"{path}: the read at turn 1 returned 4096 bytes that are not version 1"
    )


def test_hook_script_prints_its_inputs(tmp_path: Path) -> None:
    """The hook script, run as a hook is, prints the turn and call of the action
    record on its stdin and the digest of the settings file it is given."""
    pool = text_pool(0)
    (tmp_path / "hook.py").write_bytes(HOOK_SOURCE)
    (tmp_path / "settings.json").write_bytes(settings_bytes(pool, 3))
    action = record_line(pool, 3, 17, 5, 1, b"action", ACTION_PAD)
    argv = ["python3", "-I", f"{tmp_path}/hook.py", f"{tmp_path}/settings.json"]
    run = run_child(argv, {"PATH": os.environ["PATH"]}, None, action)

    assert (run.code, run.stdout) == (0, b"5 1 6562677e4b72b3e7\n")


def test_failed_hook_fails_the_run(
    small: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hook script that exits 1 fails the run with `scenario_error`, naming the
    agent, turn, call, and hook."""
    real = Harness.__init__

    def broken(self: Harness, *args: Any) -> None:
        real(self, *args)
        Path(self.hook_script).write_text("raise SystemExit(1)\n")

    monkeypatch.setattr(Harness, "__init__", broken)
    (tmp_path / "t").mkdir()
    params = {"tree_profile": "small", "think_scale": 0, "duration_s": None}
    params |= {"iterations": 2, "harness": "home", "hooks_per_call": 1}
    code = run_job("agent.tools", str(tmp_path / "t"), params, tmp_path / "out")

    [path] = (tmp_path / "out").glob("*.json")
    record = json.loads(path.read_text())
    assert (code, record["error"]["kind"]) == (4, "scenario_error")
    home = f"{tmp_path}/t/prism-{record['run_id']}/harness/agent0"
    assert record["error"]["message"] == (
        f"agent 0 turn 0 call 0 hook 0: {shutil.which('python3')} -I "
        f"{home}/hook.py {home}/settings.json exited 1"
    )


def test_checker_passes_harness_turns(small: None) -> None:
    """tools/check_scenario.py finds every write and read of the home and every
    hook inside the turn spans, the bytes they moved in the record, no call
    between spans, and verify catching the flip of the state file. Only the
    stonewall fails, which phase startup never takes."""
    params = {"tree_profile": "small", "think_scale": 0, "duration_s": None}
    params |= {"iterations": 4, "harness": "home", "state_every": 2}
    params |= {"hooks_per_call": 1}
    verdict = run_case("agent.tools", params)

    failed = [c.id for c in verdict.checks if c.ok is False]
    assert failed == ["stonewall"]
    [verify] = [c for c in verdict.checks if c.id == "verify"]
    assert verify.detail == "perturbed content state.json: verify_mismatch"


def test_home_mount_recorded(
    beds: dict[str, Path], small: None, tmp_path: Path
) -> None:
    """With the target on xfs and `home_target` on tmpfs, the steady doc names the
    home's mount and the record's target names the workspaces' mount."""
    params = {"iterations": 4, "home_target": str(beds["tmpfs"])}
    code, record, steady = run(tmp_path, params, target=beds["xfs"])

    assert code == 0
    assert steady["mounts"]["home"]["fs_type"] == "tmpfs"
    assert record["target"]["fs_type"] == "xfs"
