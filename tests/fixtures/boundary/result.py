# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted: a child's outcome decided from part of its result, in every form the
rule `result` of tools/scenario_boundary.py follows. Each `# boundary:` comment
names the sites of its line. The module never runs."""

import re

from prism_bench.errors import ScenarioError
from prism_bench.scenarios.child import ChildFailed, only_lines, run_child


def partial(text):
    return "busy" in text


def outputs(run, pat, pick):
    "busy" in run.stdout  # boundary: result
    "busy" not in run.stderr  # boundary: result
    "busy" in run.stderr in run.stderr_tail  # boundary: result result
    "busy" == run.stderr_tail
    "busy" in run.stderr.decode().splitlines()[0]  # boundary: result
    run.stderr.startswith(b"busy")  # boundary: result
    run.stdout.endswith(b"busy")  # boundary: result
    run.stderr_tail.find("busy")  # boundary: result
    run.stderr_tail.rfind("busy")  # boundary: result
    run.stderr_tail.index("busy")  # boundary: result
    run.stderr_tail.rindex("busy")  # boundary: result
    run.stderr_tail.count("busy")  # boundary: result
    re.search("busy", run.stderr_tail)  # boundary: result
    re.match("busy", string=run.stderr_tail)  # boundary: result
    pat.search(run.stderr_tail[:10])  # boundary: result
    pat.match(run.stderr_tail)  # boundary: result
    pat.fullmatch(run.stderr_tail)
    partial(run.stderr_tail)
    text = run.stderr_tail if pick else ""
    rendered = f"child wrote {text}"
    "busy" in rendered  # boundary: result
    for line in run.stderr.splitlines():
        "busy" in line  # boundary: result
    for line in (run.stderr_tail, ""):
        "busy" in line  # boundary: result
    [line for line in run.stdout.splitlines() if b"busy" in line]  # boundary: result


def failures(action, pat):
    try:
        action()
    except ChildFailed as failed:
        "busy" in failed.message  # boundary: result
        str(failed).startswith("busy")  # boundary: result
        only_lines(failed, pat)
    except (ValueError, ScenarioError) as failed:
        message = str(failed)
        "busy" not in message  # boundary: result
    except OSError as other:
        "busy" in str(other)


def good(failed):
    return "busy" in str(failed)


def exits(argv, env, call):
    run_child(argv, env, expect=(0, 1))  # boundary: result
    run_child(argv, env, expect=[-15])  # boundary: result
    run_child(argv, env, expect={255})  # boundary: result
    run_child(argv, env, expect=(0,))
    run_child(argv, env, expect=(call.code,))


def journal(conn, mode):
    conn.execute("PRAGMA journal_mode = WAL")  # boundary: result
    conn.execute(f"PRAGMA journal_mode = {mode}")  # boundary: result
    conn.execute("PRAGMA journal_mode = WAL").fetchone()
    reply = conn.execute(f"PRAGMA journal_mode = {mode}")
    reply.fetchone()
    conn.execute("PRAGMA busy_timeout = 30000")
