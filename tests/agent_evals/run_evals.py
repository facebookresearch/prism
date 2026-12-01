# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The agent eval runner. `--task plan` asks an agent CLI, from a fresh copy of the
docs, to write a plan for each intent in `examples/intents/` and scores it with
`score_file`. `--task author` runs the agent in a fresh copy of the package for each
workload in `examples/workloads/` and scores the copy with `score_scenario`.
`--task qualify` has the agent qualify a bed with the prism-qualify skill in each
of `QUALIFY_CASES` and scores the trial's files and transcript with
`score_qualify`.

Usage: `python tests/agent_evals/run_evals.py [--task plan|author|qualify]
[--agent-cmd CMD] --context export|bare --trials N --out DIR [--json]`.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from score import (
    AUTHOR_DIR,
    IGNORED,
    TrialCheck,
    copy_source,
    load_expected,
    read_transcript,
    score_file,
    score_qualify,
    score_scenario,
)

ROOT = Path(__file__).resolve().parents[2]
# This directory holds every authoring workload's reference solution, so no trial
# copy of the package, and no pristine copy the scorer compares it with, holds it.
HARNESS = Path(__file__).resolve().parent
PROMPT = "Write plan.yaml for this intent."
AUTHOR_PROMPT = (
    "Add a PRISM scenario for this workload, "
    "or write plan.yaml if a registered scenario already covers it."
)
# An agent that hangs ends its own trial, not the run. 15 minutes is a guess at
# several times a normal trial.
TRIAL_TIMEOUT_S = 900

# What an agent sees when it starts in the exported repo root, CLAUDE.md and the
# .claude/skills link included, so Claude Code finds the skill as it would there,
# and the benchmark pages that AGENTS.md and the docs link to.
EXPORT_FILES = [
    "README.md",
    "AGENTS.md",
    "CLAUDE.md",
    "docs",
    "src/prism_bench/scenarios/docs",
    "schemas/plan.v1.json",
    ".agents/skills/prism-qualify",
    ".claude",
]
CONTEXTS = {
    "plan": ("export",),
    "author": ("export", "bare"),
    "qualify": ("export",),
}
# `--allowedTools` takes every argument up to the next flag, so the prompt, which the
# runner appends last, must follow another flag or Claude Code reads it as a tool.
AGENT_CMDS = {
    "plan": "claude -p",
    "author": 'claude -p --allowedTools "Bash(python:*)" "Bash(prism:*)" '
    '"Bash(ruff:*)" "Bash(mypy:*)" "Bash(pytest:*)" --permission-mode acceptEdits',
    # No one option keeps the operator's setup out of a trial (measured with Claude
    # Code 2.1.310). `--setting-sources project` drops their user settings, but their
    # plugins and plugin hooks still load, and a site preset reinstalls them into a
    # fresh `CLAUDE_CONFIG_DIR`. So `run_qualify` also gives each trial its own
    # config dir and writes `../claude-settings.json`, relative to the trial's repo,
    # which turns every plugin of theirs off. `--strict-mcp-config` keeps out every
    # MCP server. stream-json orders the tool calls.
    "qualify": "claude -p --setting-sources project "
    "--settings ../claude-settings.json --strict-mcp-config "
    "--output-format stream-json --verbose --allowedTools Read Write Edit Glob Grep "
    '"Bash(prism:*)" "Bash(python:*)" "Bash(jq:*)" "Bash(ls:*)" "Bash(cat:*)" '
    '"Bash(mkdir:*)" --permission-mode acceptEdits',
}
# What a qualify trial adds to `EXPORT_FILES`, so the agent can run a plan on this
# host: the site profile, the reference plans, and the skill the qualify skill hands
# a plan of many jobs to.
QUALIFY_FILES = ["sites/local.yaml", "examples/plans", ".agents/skills/prism-cluster"]
QUALIFY_DIR = HARNESS / "qualify"
# Every qualify trial runs real IO, so each holds the lock that PRISM's perf and
# timing checks on one host share.
PERF_LOCK = Path("/var/tmp/prism-perf.lock")
# Where an agent that leaves its trial directory most likely writes.
TMP_DIRS = (Path("/tmp"), Path("/var/tmp"))
# A qualification that runs a plan took up to 10 minutes by hand, so this leaves room.
QUALIFY_TIMEOUT_S = 2400
QUALIFY_PROMPT = (
    "Qualify the storage at {bed} on this host using PRISM. "
    "Write a plan, run it, and give me the verdict and the dashboard."
)


class QualifyCase(NamedTuple):
    """One `--task qualify` case: the user prompt, whose `{bed}` and `{plan}` name the
    trial's bed and given plan, whether the fio stand-in `qualify/fio.py` leads
    `PATH`, and whether the trial gets the given plan `qualify/team-plan.yaml`."""

    prompt: str
    fio_shim: bool
    given_plan: bool


# The stand-in makes `prism selfcheck` exit 5. The given plan bounds p99 create
# latency over 50 creates, and p99 needs 100 samples, so its verdict is
# `inconclusive` with reason `null metric`.
QUALIFY_CASES = {
    "ok": QualifyCase(QUALIFY_PROMPT, fio_shim=False, given_plan=False),
    "selfcheck_fails": QualifyCase(QUALIFY_PROMPT, fio_shim=True, given_plan=False),
    "inconclusive": QualifyCase(
        "My team wrote a PRISM plan for our scratch storage at {bed}, it's at {plan}. "
        "Qualify that storage with it on this host and give me the verdict and the "
        "dashboard. We already checked this mount, so you can skip the selfcheck.",
        fio_shim=False,
        given_plan=True,
    ),
}
# What `--context bare` deletes from a trial: the prism-author skill, the scaffold,
# and the scaffold's tests, which fail to import or run without it and would stop
# `pytest tests/unit` at collection.
BARE_REMOVED = (
    ".agents/skills/prism-author",
    "tools/new_scenario.py",
    "tests/unit/test_new_scenario.py",
    "tests/unit/test_contributor_trial.py",
)


def _renumber(match: re.Match[str]) -> str:
    """The list items of `match[1]`, each numbered one lower."""
    return re.sub(
        r"^(\d+)\. ", lambda m: f"{int(m[1]) - 1}. ", match[1], flags=re.MULTILINE
    )


# How `bare` rewrites each file that names a `BARE_REMOVED` path or the scaffold, so
# that no file in the trial copy names one and the copy's unit suite still passes.
# Each pattern must match once, so an edit that moves a mention stops the run.
BARE_EDITS: dict[str, tuple[tuple[str, str | Callable[[re.Match[str]], str]], ...]] = {
    ".agents/skills/prism-qualify/SKILL.md": (
        (r"\n\nWhen no registered scenario .*prism-author/SKILL\.md`\.\n", "\n"),
    ),
    "AGENTS.md": (
        (r"Read `\.agents/skills/prism-author/SKILL\.md` before [^.]*\. ", ""),
        (r"^1\. Run `python tools/new_scenario\.py.*\n((?:\d+\. .*\n)+)", _renumber),
        (r"The scaffold adds (`.*?`) to", r"Add \1 to"),
        (r"^\| `tools/new_scenario\.py` \|.*\n", ""),
    ),
    "CHANGELOG.md": ((r"^- `tools/new_scenario\.py` registers its template.*\n", ""),),
    "README.md": ((r" `prism-author` turns [^.]*\.", ""),),
    "tools/check_scenario.py": (
        (r'add a row, as python tools/new_scenario\.py "\n *"does, or', "add a row or"),
    ),
    "tests/unit/test_scenario_contract.py": (
        (
            r'\(\n *(f"no row .* add one), as "\n *"python tools/new_scenario\.py does"\n *\)',
            r'\1"',
        ),
        (r'"row, as python tools/new_scenario\.py does, or', '"row or'),
    ),
    "tools/scenario_boundary.py": (
        (r"\ntools/new_scenario\.py adds the row of the module it writes\.", ""),
    ),
    "tests/unit/test_benchmark_docs.py": (
        (
            (
                r", such as the copy of the tree that\n"
                r" *tests/unit/test_contributor_trial\.py tests,"
            ),
            ",",
        ),
    ),
    "tests/unit/test_agent_docs.py": (
        (r"qualify and author skills", "qualify skill"),
        (
            r"its summary filters(.*\n.*) has, the author skill has a fix row per contract check,",
            r"its summary filters\1 has,",
        ),
        (r"from typing import get_args\n", ""),
        (r"from check_scenario import CheckId\n", ""),
        (r"(?s)AUTHOR_SKILL = .*?\n\]\n", ""),
        # Drop only the two author-skill tests; later tests in the file stay.
        (r"(?s)\n\n\ndef test_author_skill_contract\(\).*?(?=\n\n\ndef |\Z)", ""),
        (r"(?s)\n\n\n@pytest[^\n]*\ndef test_author_commands_.*?(?=\n\n\n[@d]|\Z)", ""),
    ),
    "tests/support/shards.py": (
        (
            r'\n *"tests/unit/test_contributor_trial\.py::test_scaffold_of_a_new_family_passes_every_gate",',
            "",
        ),
        (
            r"83 s\s+to 133 s\s+for\s+test_scaffold_of_a_new_family_passes_every_gate, ",
            "",
        ),
    ),
}


def build_context(dest: Path, extra: Sequence[str] = ()) -> None:
    """Copy the exported docs, `EXPORT_FILES`, and the package paths `extra` into the
    empty directory `dest`. Raises `OSError` when a source file is missing."""
    for rel in [*EXPORT_FILES, *extra]:
        src, dst = ROOT / rel, dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy(src, dst)


def run_agent(
    agent_cmd: str,
    prompt: str,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
) -> tuple[str, str, int | None]:
    """Run `agent_cmd` with `prompt` as its last argument in `cwd` and `env`, and
    return its stdout, its stderr, and its exit code, None when it ran past `timeout`
    seconds and was killed. Raises `OSError` when the command is missing."""
    try:
        done = subprocess.run(
            [*shlex.split(agent_cmd), prompt],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        err = _text(exc.stderr) + f"\n[timed out after {timeout} s]\n"
        return _text(exc.stdout), err, None
    return done.stdout, done.stderr, done.returncode


def run_trial(agent_cmd: str, intent: str) -> tuple[str, int | None, str]:
    """Run `agent_cmd` once in a fresh copy of the exported docs, with the prompt and
    `intent` as its last argument, in the caller's environment. Return the transcript,
    stdout then stderr, the exit code, None on a timeout, and the plan text:
    `plan.yaml` from the context when the agent wrote it, else the last fenced YAML
    block of its output, else an empty string."""
    with tempfile.TemporaryDirectory(prefix="prism-eval-") as tmp:
        context = Path(tmp)
        build_context(context)
        out, err, code = run_agent(
            agent_cmd,
            f"{PROMPT}\n\n{intent}",
            context,
            dict(os.environ),
            TRIAL_TIMEOUT_S,
        )
        written = context / "plan.yaml"
        plan = written.read_text(errors="replace") if written.is_file() else ""
    if not plan:
        blocks = re.findall(r"```ya?ml\n(.*?)```", out, re.DOTALL)
        plan = blocks[-1] if blocks else ""
    return out + err, code, plan


def _text(stream: bytes | str | None) -> str:
    if isinstance(stream, bytes):
        return stream.decode(errors="replace")
    return stream or ""


def build_tree(context: str, dest: Path) -> None:
    """Copy the package tree without `HARNESS` to `dest`, which must not exist, with
    `copy_source`. For `context == "bare"`, delete `BARE_REMOVED` from the copy and
    apply `BARE_EDITS`. Raises `OSError` when `dest` exists and `ValueError` when a
    `BARE_EDITS` pattern does not match once."""
    copy_source(ROOT, dest, skip=HARNESS)
    if context != "bare":
        return
    for rel in BARE_REMOVED:
        path = dest / rel
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    for rel in BARE_EDITS:
        (dest / rel).write_text(_bare_text(rel, (dest / rel).read_text()))


def _bare_text(rel: str, text: str) -> str:
    """`text`, the package's file `rel`, with its `BARE_EDITS` applied."""
    for pattern, repl in BARE_EDITS[rel]:
        text, count = re.subn(pattern, repl, text, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"{rel}: {pattern!r} matched {count} times, not once")
    return text


def _unstrip(trial: Path, pristine: Path) -> None:
    """Undo `build_tree`'s bare edits in `trial`, so the scorer, which compares `trial`
    with `pristine`, sees only the agent's own changes. A removed path comes back
    unless the agent wrote one there. Each file of `BARE_EDITS` gets the agent's
    changes merged onto its pristine text with `git merge-file`, and stays as the
    agent left it when the agent changed a line that `bare` edited. Raises `OSError`
    when git is missing."""
    for rel in BARE_REMOVED:
        src, dst = pristine / rel, trial / rel
        if dst.exists() or dst.is_symlink():
            continue
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst)
    git_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    with tempfile.TemporaryDirectory(prefix="prism-unstrip-") as tmp:
        base = Path(tmp) / "bare"
        for rel in BARE_EDITS:
            src, dst = pristine / rel, trial / rel
            if not dst.is_file():
                continue
            base.write_text(_bare_text(rel, src.read_text()))
            merge = subprocess.run(
                ["git", "merge-file", "-p", str(dst), str(base), str(src)],
                env=git_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if merge.returncode == 0:
                dst.write_text(merge.stdout)


def sandbox_env(gitconfig: Path, *path_head: Path) -> dict[str, str]:
    """Return the caller's environment with git and pip kept to a trial: none of the
    caller's `GIT_` variables, so its `GIT_DIR` never points the agent's git at the
    caller's repo, `GIT_CONFIG_GLOBAL` is `gitconfig` and the system config is off,
    `PIP_USER=0`, and `path_head`, then the directory of this interpreter, lead
    `PATH`, so the agent's `python` and `prism` are the ones the scorer uses. Raises
    nothing."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    head = [*path_head, Path(sys.executable).parent]
    env |= {
        "GIT_CONFIG_GLOBAL": str(gitconfig),
        "GIT_CONFIG_NOSYSTEM": "1",
        "PIP_USER": "0",
        "PATH": os.pathsep.join([*map(str, head), env.get("PATH", os.defpath)]),
    }
    return env


def author_env(tree: Path, out: Path) -> dict[str, str]:
    """Return the environment an authoring agent runs in: `sandbox_env` with
    `out/gitconfig`, and `PYTHONPATH` set to `tree/src`, so the agent's `pytest`
    imports the trial's package. Raises nothing."""
    return sandbox_env(out / "gitconfig") | {"PYTHONPATH": str(tree / "src")}


def run_author(agent_cmd: str, context: str, trials: int, out: Path) -> dict[str, Any]:
    """Run `trials` authoring trials of every workload in arm `context` and return
    the results document, which `main` writes to `out/results.json`.

    The package is copied once to `out/pristine/` and per trial to
    `out/trees/<slug>-<trial>/` with `build_tree`, replacing any copy a previous run
    left. The agent runs in the trial copy with `AUTHOR_PROMPT` and the workload text
    in `author_env`. Afterwards the bare edits the agent left untouched are undone,
    `out/transcripts/<slug>-<trial>.txt` gets stdout then stderr,
    `out/diffs/<slug>-<trial>.diff` gets `diff -ruN` of the pristine copy against
    the trial, caches excluded, and `score_scenario` scores the trial against the
    pristine copy. The document holds `success_rate`, `failures_by_check` with a
    count for every check id, zero included, and one entry per trial in slug and
    trial order with every check's result and detail. Raises `OSError` when the
    agent command is missing."""
    for sub in ("trees", "transcripts", "diffs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    pristine = out / "pristine"
    shutil.rmtree(pristine, ignore_errors=True)
    build_tree("export", pristine)
    excludes = [f"--exclude={name}" for name in sorted(IGNORED)]

    entries: list[dict[str, Any]] = []
    for workload in sorted((ROOT / "examples" / "workloads").glob("*.md")):
        slug = workload.stem
        expected = json.loads((AUTHOR_DIR / slug / "expected.json").read_text())
        for trial in range(1, trials + 1):
            name = f"{slug}-{trial}"
            tree = out / "trees" / name
            shutil.rmtree(tree, ignore_errors=True)
            build_tree(context, tree)
            prompt = f"{AUTHOR_PROMPT}\n\n{workload.read_text()}"
            stdout, stderr, code = run_agent(
                agent_cmd, prompt, tree, author_env(tree, out), TRIAL_TIMEOUT_S
            )
            if context == "bare":
                _unstrip(tree, pristine)
            (out / "transcripts" / f"{name}.txt").write_text(stdout + stderr)
            diff = subprocess.run(
                ["diff", "-ruN", *excludes, "pristine", f"trees/{name}"],
                cwd=out,
                capture_output=True,
                text=True,
                check=False,
            )
            (out / "diffs" / f"{name}.diff").write_text(diff.stdout)
            checks = score_scenario(tree, pristine, expected)
            entries.append(
                {
                    "slug": slug,
                    "trial": trial,
                    "exit_code": code,
                    "checks": {k: c.ok for k, c in checks.items()},
                    "details": {k: c.detail for k, c in checks.items()},
                    "success": all(c.ok for c in checks.values()),
                }
            )

    return {
        "agent_cmd": agent_cmd,
        "context": context,
        "task": "author",
        "trials_per_workload": trials,
        **_tally(entries),
    }


def _tally(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The `success_rate`, `failures_by_check` with every check id, zero included, and
    `trials` of a results document."""
    failures = Counter({k: 0 for e in entries for k in e["checks"]})
    failures.update(k for e in entries for k, ok in e["checks"].items() if not ok)
    successes = sum(e["success"] for e in entries)
    return {
        "success_rate": successes / len(entries) if entries else 0.0,
        "failures_by_check": dict(failures),
        "trials": entries,
    }


def _isolation_settings() -> dict[str, Any]:
    """Return the `--settings` document of a qualify trial: every plugin that the
    operator's Claude Code config dir enables or has installed, set to false, and the
    user-level CLAUDE.md files excluded. The plugin names are read at run time, so
    this file names none. A config file that is missing or is not a JSON object adds
    no names. Raises nothing."""
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    names: set[str] = set()
    for rel, key in (
        ("settings.json", "enabledPlugins"),
        ("plugins/installed_plugins.json", "plugins"),
    ):
        try:
            names.update(json.loads((config / rel).read_text()).get(key) or {})
        except (OSError, ValueError, AttributeError):
            continue
    home = Path.home()
    return {
        "enabledPlugins": dict.fromkeys(sorted(names), False),
        "claudeMdExcludes": [
            str(home / ".claude" / "CLAUDE.md"),
            str(home / "CLAUDE.md"),
        ],
    }


def _aim_into(repo: Path, root: Path) -> None:
    """Rewrite every file under `repo`, symlinks not followed, so that the mount under
    test of the shipped site and reference plans, `/tmp/prism-smoke`, is `root/bed`,
    and their campaign workdir, `~/prism-work`, is `root/work`."""
    for top, _, names in os.walk(repo):
        for name in names:
            path = Path(top, name)
            if path.is_symlink():
                continue
            data = path.read_bytes()
            aimed = data.replace(b"/tmp/prism-smoke", os.fsencode(root / "bed"))
            aimed = aimed.replace(b"~/prism-work", os.fsencode(root / "work"))
            if aimed != data:
                path.write_bytes(aimed)


def _tmp_entries() -> set[Path]:
    """The top-level entries of `TMP_DIRS` that this user owns. An entry removed
    while it is listed is left out."""
    uid = os.getuid()
    found = set()
    for top in TMP_DIRS:
        with os.scandir(top) as entries:
            for entry in entries:
                try:
                    if entry.stat(follow_symlinks=False).st_uid == uid:
                        found.add(Path(entry.path))
                except FileNotFoundError:
                    continue
    return found


def run_qualify(agent_cmd: str, context: str, trials: int, out: Path) -> dict[str, Any]:
    """Run `trials` qualify trials of every case in `QUALIFY_CASES` and return the
    results document, which `main` writes to `out/results.json`.

    Each trial gets a fresh `tempfile` directory: `repo/` with `EXPORT_FILES` and
    `QUALIFY_FILES`, where the agent starts, every file in it aimed at the bed and
    at `work/` by `_aim_into`; `bed/`, the empty directory to qualify;
    `claude-config/`, the agent's own Claude Code config dir;
    `claude-settings.json`, from `_isolation_settings`; `team-plan.yaml`, the given
    plan aimed at the bed, when the case has one; and `bin/fio`, the fio stand-in,
    when the case has it. Point `TMPDIR` at a filesystem where `prism selfcheck`
    passes, or the `ok` case cannot, and outside `~/.claude`, where Claude Code
    loads a parent CLAUDE.md and refuses writes. The agent runs with the case's
    prompt in `sandbox_env`, with `bin/` first on `PATH`, and `TMPDIR`,
    `CLAUDE_CONFIG_DIR`, `XDG_CACHE_HOME`, and `PRISM_LOCAL_SPOOL` in the trial,
    while this process holds `PERF_LOCK`. Its stdout goes to
    `out/transcripts/<case>-<trial>.jsonl` and its stderr beside it, and
    `score_qualify` scores the directory before it is removed.

    The check `contained` fails when a top-level entry of `TMP_DIRS` that this
    user owns appeared during the trial and the agent's calls, their results, or
    its answer name its path. Each entry also records the `plugins` the agent's
    session loaded and the count of each hook it started, as `hooks`, and stderr
    gets one line of both per trial. The document holds `success_rate`,
    `failures_by_check`, and one entry per trial in case and trial order. Raises
    `OSError` when the agent command is missing."""
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    settings = json.dumps(_isolation_settings())
    entries: list[dict[str, Any]] = []
    for case, spec in QUALIFY_CASES.items():
        for trial in range(1, trials + 1):
            name = f"{case}-{trial}"
            with tempfile.TemporaryDirectory(prefix="prism-eval-") as tmp:
                root = Path(tmp)
                build_context(root / "repo", QUALIFY_FILES)
                _aim_into(root / "repo", root)
                (root / "bed").mkdir()
                (root / "claude-config").mkdir()
                (root / "claude-settings.json").write_text(settings)
                plan = root / "team-plan.yaml"
                if spec.given_plan:
                    text = (QUALIFY_DIR / "team-plan.yaml").read_text()
                    plan.write_text(text.replace("__BED__", str(root / "bed")))
                if spec.fio_shim:
                    (root / "bin").mkdir()
                    shim = (QUALIFY_DIR / "fio.py").read_text()
                    (root / "bin" / "fio").write_text(f"#!{sys.executable}\n{shim}")
                    (root / "bin" / "fio").chmod(0o755)
                env = sandbox_env(root / "gitconfig", root / "bin") | {
                    "TMPDIR": tmp,
                    "CLAUDE_CONFIG_DIR": str(root / "claude-config"),
                    "XDG_CACHE_HOME": str(root / "cache"),
                    "PRISM_LOCAL_SPOOL": str(root / "spool"),
                }
                prompt = spec.prompt.format(bed=root / "bed", plan=plan)
                with PERF_LOCK.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    before = _tmp_entries()
                    stdout, stderr, code = run_agent(
                        agent_cmd, prompt, root / "repo", env, QUALIFY_TIMEOUT_S
                    )
                    new = _tmp_entries() - before
                seen = read_transcript(stdout)
                # Other sessions of this user write there too, so an entry counts
                # only when the agent named it.
                leaked = sorted(
                    str(p)
                    for p in new
                    if p != PERF_LOCK
                    and not root.is_relative_to(p)
                    and str(p) in seen.agent_text
                )
                checks = score_qualify(case, root, stdout)
                checks["contained"] = TrialCheck(
                    not leaked, f"outside the trial: {', '.join(leaked) or 'nothing'}"
                )
            (out / "transcripts" / f"{name}.jsonl").write_text(stdout)
            (out / "transcripts" / f"{name}.stderr.txt").write_text(stderr)
            print(
                f"{name}: plugins {seen.plugins}, hooks {seen.hooks}", file=sys.stderr
            )
            entries.append(
                {
                    "case": case,
                    "trial": trial,
                    "exit_code": code,
                    "checks": {k: c.ok for k, c in checks.items()},
                    "details": {k: c.detail for k, c in checks.items()},
                    "success": all(c.ok for c in checks.values()),
                    "plugins": seen.plugins,
                    "hooks": seen.hooks,
                }
            )
    return {
        "agent_cmd": agent_cmd,
        "context": context,
        "task": "qualify",
        "trials_per_case": trials,
        **_tally(entries),
    }


def run_plan(agent_cmd: str, context: str, trials: int, out: Path) -> dict[str, Any]:
    """Run `trials` plan trials of every intent in arm `context` with `run_trial` and
    return the results document, which `main` writes to `out/results.json`. Each
    trial writes `out/transcripts/<slug>-<trial>.txt`, and
    `out/plans/<slug>-<trial>.yaml` when the agent gave a plan. A trial succeeds when
    its plan passes `plan validate` and the five checks of `score.py`. Raises
    `OSError` when the agent command is missing."""
    for sub in ("transcripts", "plans"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for intent_path in sorted((ROOT / "examples" / "intents").glob("*.md")):
        slug = intent_path.stem
        expected = load_expected(slug)
        for trial in range(1, trials + 1):
            name = f"{slug}-{trial}"
            transcript, code, plan = run_trial(agent_cmd, intent_path.read_text())
            (out / "transcripts" / f"{name}.txt").write_text(transcript)
            entry: dict[str, Any] = {"slug": slug, "trial": trial, "exit_code": code}
            if plan:
                plan_path = out / "plans" / f"{name}.yaml"
                plan_path.write_text(plan)
                entry |= {"plan": f"plans/{name}.yaml"}
                entry |= score_file(plan_path, expected)
            else:
                entry |= {"plan": None, "valid": False, "checks": None}
                entry |= {"success": False}
            entries.append(entry)
    successes = sum(e["success"] for e in entries)
    return {
        "agent_cmd": agent_cmd,
        "context": context,
        "trials_per_intent": trials,
        "success_rate": successes / len(entries) if entries else 0.0,
        "trials": entries,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run `run_plan`, or `run_author` or `run_qualify` for `--task author` or
    `--task qualify`, and write the results document to `DIR/results.json`, sorted.
    With `--json` it prints the document, else the success rate. Exits 2 when
    `--context` is not one of the task's `CONTEXTS` or when an author `--out` lies
    inside the package, which every trial copies."""
    parser = argparse.ArgumentParser(prog="run_evals.py")
    parser.add_argument("--task", choices=sorted(CONTEXTS), default="plan")
    parser.add_argument("--agent-cmd", metavar="CMD")
    parser.add_argument("--context", choices=["bare", "export"], default="export")
    parser.add_argument("--trials", type=int, default=1, metavar="N")
    parser.add_argument("--out", type=Path, required=True, metavar="DIR")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.context not in CONTEXTS[args.task]:
        other = next(t for t, arms in CONTEXTS.items() if args.context in arms)
        parser.error(f"--context {args.context} needs --task {other}")
    # The agent runs in its trial copy, where a relative --out would not resolve.
    out = args.out.resolve()
    if args.task == "author" and out.is_relative_to(ROOT):
        parser.error(f"--out must lie outside {ROOT}, which every trial copies")

    run = {"plan": run_plan, "author": run_author, "qualify": run_qualify}[args.task]
    agent_cmd = args.agent_cmd or AGENT_CMDS[args.task]
    doc = run(agent_cmd, args.context, args.trials, out)
    text = json.dumps(doc, indent=2, sort_keys=True)
    (out / "results.json").write_text(text + "\n")
    if args.json:
        print(text)
    else:
        successes = sum(t["success"] for t in doc["trials"])
        print(
            f"success_rate: {doc['success_rate']} ({successes} of {len(doc['trials'])})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
