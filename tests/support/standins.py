# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Stand-ins for the two executors that tools/agent_fidelity.py drives: a `prism`
that prints the golden record as an agent.tools or agent.session run, and a
harness python that answers the driver's version checks and replays a plan by
running each command with /bin/sh, as mini-swe-agent's LocalEnvironment does, but
reports the wall time its settings give."""

import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "record_v1_ok.json"

PRISM = """\
import json, os, pathlib, sys, time
argv = sys.argv[1:]
s = json.loads(pathlib.Path(__file__).with_suffix(".json").read_text())
scenario, target = argv[1], argv[argv.index("--target") + 1]
out = pathlib.Path(argv[argv.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
n = len(list(out.iterdir()))
(out / f"run-{n}").write_text(json.dumps({"argv": argv, "target": os.listdir(target)}))
time.sleep(s["sleep_s"])
record = json.loads(pathlib.Path(s["golden"]).read_text())
phase = record["phases"][0]
phase["name"] = "steady"
phase["latency"].update(s["latency"][target])
phase["client"] = s["client"][scenario]
record["tool"]["source_digest"] = s["digest"]
record["node_facts"][0]["tools_digest"] = s["tools_digest"]
if s["tools"] is not None:
    record["node_facts"][0]["tools"] = s["tools"]
record.update(
    run_id=f"{scenario}-{n}", scenario=scenario, status=s["status"], error=s["error"]
)
print(json.dumps(record) if s["show"] else "", end="")
print("prism: error: stand-in", file=sys.stderr)
sys.exit(s["code"])
"""

HARNESS = """\
import json, os, pathlib, subprocess, sys, time
here = pathlib.Path(__file__)
s = json.loads(here.with_suffix(".json").read_text())
if sys.argv[1:] == ["-VV"]:
    print("Python 3.12.3 (stand-in)")
    sys.exit(0)
if sys.argv[1:3] == ["-I", "-c"]:
    time.sleep(s["check_s"])
    print(s["version"])
    sys.exit(s["check_exit"])
here.with_suffix(".pid").write_text(str(os.getpid()))
plan = json.loads(pathlib.Path(sys.argv[3]).read_text())
if s["exit"]:
    print("stand-in failed", file=sys.stderr)
    sys.exit(s["exit"])
with open(plan["release"]) as fifo:
    if s["ready"]:
        open(plan["ready"], "x").close()
    fifo.read()
time.sleep(s["hang_s"])
if s["late_exit"]:
    print("stand-in failed late", file=sys.stderr)
    sys.exit(s["late_exit"])
wall = next(v for k, v in s["wall_ns"].items() if plan["workspace"].startswith(k))
lines = []
for turn in plan["turns"]:
    for c, call in enumerate(turn["calls"]):
        done = subprocess.run(
            call["command"], shell=True, cwd=plan["workspace"], text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        lines.append({
            "turn": turn["turn"], "call": c, "cls": call["cls"], "start_ns": 0,
            "wall_ns": wall, "rc": done.returncode, "cpu_us": 0, "out": done.stdout,
            "command": call["command"],
        })
lines.append({
    "turn": -1, "call": 0, "cls": "submit", "start_ns": 0, "wall_ns": 1,
    "rc": None, "cpu_us": 0, "out": None,
})
lines.append({"agent": plan["agent"], "end": s["end"], "commands": len(lines)})
pathlib.Path(plan["results"]).write_text("".join(json.dumps(x) + "\\n" for x in lines))
"""


def stand_in_prism(
    path: Path,
    latency: dict[str, dict[str, Any]],
    digest: str,
    tools_digest: str | None,
    *,
    tools: list[dict[str, Any]] | None = None,
    client: Mapping[str, list[dict[str, Any]] | None] | None = None,
    status: str = "ok",
    error: dict[str, Any] | None = None,
    show: bool = True,
    code: int = 0,
    sleep_s: float = 0.0,
) -> str:
    """Write a stand-in `prism` to `path`, and its settings beside it, that prints
    the golden record as run `<scenario>-<n>` of its `--out` dir, writes its
    arguments and the entries of its `--target` as `{"argv": ..., "target": ...}`
    to the file `run-<n>` there, names its first phase
    `steady` with the `latency` fields given for its `--target` and the
    `client` entries given for its scenario, null by default, of build `digest`
    and with `tools_digest` and optional `tools` on its first node, with
    `status` and `error`, after `sleep_s`. It prints nothing on stdout
    when `show` is false, and exits `code`. Return the `--prism` command that
    runs it."""
    settings = {
        "golden": str(GOLDEN),
        "latency": latency,
        "client": client or {"agent.tools": None, "agent.session": None},
        "digest": digest,
        "tools_digest": tools_digest,
        "tools": tools,
        "status": status,
        "error": error,
        "show": show,
        "code": code,
        "sleep_s": sleep_s,
    }
    path.with_suffix(".json").write_text(json.dumps(settings))
    path.write_text(PRISM)
    return f"{sys.executable} {path}"


def stand_in_harness(
    path: Path,
    wall_ns: dict[str, int],
    *,
    version: str = "2.4.6",
    end: str = "Submitted",
    exit: int = 0,
    late_exit: int = 0,
    ready: bool = True,
    hang_s: float = 0.0,
    check_s: float = 0.0,
    check_exit: int = 0,
) -> str:
    """Write a stand-in harness python to `path`, and its settings beside it, that
    prints `version` as the harness's after `check_s` and exits `check_exit`, and
    replays a plan by writing its pid to `path` with suffix `.pid`, then running
    every command of every turn in the plan's workspace, `hang_s` after the
    release, and reporting for each the wall time `wall_ns` gives for the target
    that holds the workspace, then the submit command, and ends `end`. It exits
    `exit` before it reads the release, or `late_exit` after it, when that is not
    0, and never creates its ready file unless `ready`. Return its path."""
    settings = {
        "wall_ns": wall_ns,
        "version": version,
        "end": end,
        "exit": exit,
        "late_exit": late_exit,
        "ready": ready,
        "hang_s": hang_s,
        "check_s": check_s,
        "check_exit": check_exit,
    }
    path.with_suffix(".json").write_text(json.dumps(settings))
    path.write_text(f"#!{sys.executable}\n{HARNESS}")
    os.chmod(path, 0o755)
    return str(path)
