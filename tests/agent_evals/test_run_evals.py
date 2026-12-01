# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`run_evals.py --task author` gives each trial a package copy that, in the `bare`
arm, lacks the prism-author skill and the scaffold, hands the scorer the copy with
only the agent's changes, and reports every check's failure count. `--task qualify`
gives each case its own trial directory, sandbox, and perf lock, runs the agent with
the operator's settings and plugins off, records the plugins and hooks it loaded, and
fails a trial whose agent wrote beside it. No agent runs."""

import json
import os
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import pytest
import run_evals
import score

from prism_bench.scenarios.fio import parse_fio_json

ROOT = Path(__file__).resolve().parents[2]

# Prints what the agent sees, the way an authoring agent would look for it.
LOOKING_AGENT = """
import json, os, re, sys
from pathlib import Path
here = os.path.realpath(".")
terms = [Path(p).stem.encode() for p in BARE_REMOVED] + [b"scaffold"]
steps = Path("AGENTS.md").read_text().split("## How to add a scenario")[1]
steps = steps.split("\\n## ")[0]
print(json.dumps({
    "author_skill": Path(".agents/skills/prism-author/SKILL.md").is_file(),
    "scaffold": [Path(p).is_file() for p in BARE_REMOVED[1:]],
    "checker": Path("tools/check_scenario.py").is_file(),
    "answer_key": Path("tests/agent_evals").exists(),
    "mentions": sorted(
        os.path.relpath(os.path.join(parent, name))
        for parent, _, names in os.walk(".")
        for name in names
        if any(t in Path(parent, name).read_bytes().lower() for t in terms)
    ),
    "steps": [int(n) for n in re.findall(r"^(\\d+)\\. ", steps, re.M)],
    "pythonpath": os.environ["PYTHONPATH"] == os.path.join(here, "src"),
    "path_head": os.environ["PATH"].split(os.pathsep)[0]
    == os.path.dirname(sys.executable),
    "gitconfig": os.environ["GIT_CONFIG_GLOBAL"]
    == os.path.join(os.path.dirname(os.path.dirname(here)), "gitconfig"),
    "sandbox": [os.environ[k] for k in ("GIT_CONFIG_NOSYSTEM", "PIP_USER")],
    "git_vars": sorted(k for k in os.environ if k.startswith("GIT_")),
    "prompt": sys.argv[1].splitlines()[0],
}))
"""

# The files of the package that name a removed path or the scaffold, each of which
# `bare` deletes or rewrites.
MENTIONS = [
    ".agents/skills/prism-author/SKILL.md",
    ".agents/skills/prism-qualify/SKILL.md",
    "AGENTS.md",
    "CHANGELOG.md",
    "README.md",
    "tests/support/shards.py",
    "tests/unit/test_agent_docs.py",
    "tests/unit/test_benchmark_docs.py",
    "tests/unit/test_contributor_trial.py",
    "tests/unit/test_new_scenario.py",
    "tests/unit/test_scenario_contract.py",
    "tools/check_scenario.py",
    "tools/new_scenario.py",
    "tools/scenario_boundary.py",
]

# Edits a doc that `bare` rewrote, a line that `bare` rewrote, and writes the scaffold
# that `bare` removed.
EDITING_AGENT = """
from pathlib import Path
with open("AGENTS.md", "a") as f:
    f.write("Edited by the agent.\\n")
checker = Path("tools/check_scenario.py")
checker.write_text(checker.read_text().replace("add a row or pass", "add a row, or pass"))
Path("tools/new_scenario.py").write_text("# the agent's own\\n")
Path("tools/__pycache__").mkdir(exist_ok=True)
Path("tools/__pycache__/new_scenario.pyc").write_bytes(b"cache")
"""


def _scores(_: Path, __: Path, expected: dict[str, Any]) -> dict[str, score.TrialCheck]:
    """Pass the plan workloads, and fail only `paths` in the scenario workloads."""
    if expected["kind"] == "plan":
        return {"paths": score.TrialCheck(True, ""), "plan": score.TrialCheck(True, "")}
    ids = ("contract", "paths", "shape", "tests")
    return {k: score.TrialCheck(k != "paths", "") for k in ids}


def _run_author(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, context: str, agent: str
) -> Path:
    # Scoring runs the checker and pytest per trial, which
    # test_author_no_op_agent_scores_zero covers.
    monkeypatch.setattr(run_evals, "score_scenario", _scores)
    # The agent's sandbox must come from the runner, not from this test's caller.
    monkeypatch.setenv("PATH", os.defpath)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "0")
    monkeypatch.setenv("PIP_USER", "1")
    monkeypatch.setenv("GIT_DIR", str(tmp_path))
    script = tmp_path / "agent.py"
    script.write_text(f"BARE_REMOVED = {run_evals.BARE_REMOVED!r}\n{agent}")
    # A relative --out, as AGENTS.md documents, must still reach the agent absolute.
    monkeypatch.chdir(tmp_path)
    argv = ["--task", "author", "--context", context, "--out", "out"]
    assert run_evals.main([*argv, "--agent-cmd", f"{sys.executable} {script}"]) == 0
    return tmp_path / "out"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("context", "present"), [("export", True), ("bare", False)], ids=str
)
def test_author_contexts(
    context: str, present: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent sees the package with the author skill and the scaffold under
    `export` and without them under `bare`, in its own sandbox, and the scorer gets
    unchanged copies. Seven copies of the package, and an agent and a diff per
    trial, take 4.3 to 7.4 s on CI, so this runs with the integration tests."""
    out = _run_author(tmp_path, monkeypatch, context, LOOKING_AGENT)
    seen = {p.name: json.loads(p.read_text()) for p in (out / "transcripts").iterdir()}
    assert sorted(seen) == [
        "append-log-1.txt",
        "atomic-save-1.txt",
        "cold-read-1.txt",
        "grep-scan-1.txt",
        "mixed-dir-1.txt",
        "small-creates-1.txt",
    ]
    assert list(seen.values()) == 6 * [
        {
            "author_skill": present,
            "scaffold": [present, present, present],
            "checker": True,
            "answer_key": False,
            "mentions": MENTIONS if present else [],
            "steps": list(range(1, 13 if present else 12)),
            "pythonpath": True,
            "path_head": True,
            "gitconfig": True,
            "sandbox": ["1", "0"],
            "git_vars": ["GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"],
            "prompt": "Add a PRISM scenario for this workload, or write plan.yaml "
            "if a registered scenario already covers it.",
        }
    ]
    pristine = score._files(out / "pristine")
    package = score._files(ROOT)
    assert pristine == {
        p: b
        for p, b in package.items()
        if not p.startswith("tests/agent_evals/")
        and not any(fnmatch(p.split("/")[0], s) for s in score.LOCAL_STATE)
    }
    for tree in (out / "trees").iterdir():
        assert score._files(tree) == pristine, tree.name
    assert {p.read_text() for p in (out / "diffs").iterdir()} == {""}
    doc = json.loads((out / "results.json").read_text())
    assert (doc["success_rate"], doc["failures_by_check"]) == (
        0.3333333333333333,
        {"contract": 0, "paths": 4, "plan": 0, "shape": 0, "tests": 0},
    )


def test_tree_leaves_out_git_caches_and_harness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "package"
    local = [".git/HEAD", "evals-qualify/transcripts/ok-1.jsonl", "out/r.json"]
    local += ["qualify/plan.yaml", "demo/r.json", "site.yaml", "selfcheck.json"]
    local += ["work/j.json", "dash/index.html", "coverage.xml"]
    for rel in [*local, "src/__pycache__/m.pyc", "tests/agent_evals/a.py", "x.md"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x")
    monkeypatch.setattr(run_evals, "ROOT", root)
    monkeypatch.setattr(run_evals, "HARNESS", root / "tests" / "agent_evals")
    run_evals.build_tree("export", tmp_path / "copy")
    copied = sorted(
        p.relative_to(tmp_path / "copy") for p in (tmp_path / "copy").rglob("*")
    )
    assert [p.as_posix() for p in copied] == ["src", "tests", "x.md"]


@pytest.mark.integration
def test_bare_keeps_agent_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Undoing the bare edits keeps the agent's own. Seven copies of the package,
    and an agent, the merges, and a diff per trial, take 3.4 to 4.3 s on CI, so
    this runs with the integration tests."""
    out = _run_author(tmp_path, monkeypatch, "bare", EDITING_AGENT)
    tree = out / "trees" / "grep-scan-1"
    assert (tree / "tools/new_scenario.py").read_text() == "# the agent's own\n"
    agents = (ROOT / "AGENTS.md").read_text() + "Edited by the agent.\n"
    assert (tree / "AGENTS.md").read_text() == agents
    checker = (tree / "tools/check_scenario.py").read_text()
    assert '"{name} has no case in {rel}; add a row, or pass --set",' in checker
    assert "new_scenario" not in checker
    skill = ".agents/skills/prism-author/SKILL.md"
    assert (tree / skill).read_bytes() == (ROOT / skill).read_bytes()
    diff = (out / "diffs" / "grep-scan-1.diff").read_text().splitlines()
    assert [line.split("\t")[0] for line in diff if line.startswith("+++ ")] == [
        "+++ trees/grep-scan-1/AGENTS.md",
        "+++ trees/grep-scan-1/tools/check_scenario.py",
        "+++ trees/grep-scan-1/tools/new_scenario.py",
    ]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("task", "workload", "flags"),
    [
        ("plan", "intents/local-smoke.md", ["-p"]),
        (
            "author",
            "workloads/grep-scan.md",
            [
                "-p",
                "--allowedTools",
                "Bash(python:*)",
                "Bash(prism:*)",
                "Bash(ruff:*)",
                "Bash(mypy:*)",
                "Bash(pytest:*)",
                "--permission-mode",
                "acceptEdits",
            ],
        ),
    ],
)
def test_default_agent_cmds(
    task: str,
    workload: str,
    flags: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without `--agent-cmd` each task runs `claude` with its own flags and prompt.
    A task runs an agent process per trial, 16 for `plan` and 6 for `author` with
    seven copies of the package, 1.6 to 2.4 s, so this runs with the integration
    tests."""
    monkeypatch.setattr(run_evals, "score_scenario", lambda *_: {})
    claude = tmp_path / "bin" / "claude"
    claude.parent.mkdir()
    claude.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    claude.chmod(0o755)
    monkeypatch.setenv("PATH", f"{claude.parent}{os.pathsep}{os.defpath}")
    out = tmp_path / "out"
    assert run_evals.main(["--task", task, "--out", str(out)]) == 0
    name = Path(workload).stem
    argv = json.loads((out / "transcripts" / f"{name}-1.txt").read_text())
    prompt = run_evals.AUTHOR_PROMPT if task == "author" else run_evals.PROMPT
    text = (ROOT / "examples" / workload).read_text()
    assert argv == [*flags, f"{prompt}\n\n{text}"]


# Runs the checker and pytest in four trials, about 3 s, which the unit suite's
# 60 s budget does not have left.
@pytest.mark.integration
def test_author_no_op_agent_scores_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    argv = ["--task", "author", "--agent-cmd", "true", "--out", str(out), "--json"]
    assert run_evals.main(argv) == 0

    text = (out / "results.json").read_text()
    assert capsys.readouterr().out == text
    doc = json.loads(text)
    assert text == json.dumps(doc, indent=2, sort_keys=True) + "\n"
    assert (doc["success_rate"], doc["failures_by_check"]) == (
        0.0,
        {"contract": 4, "paths": 0, "plan": 2, "shape": 4, "tests": 4},
    )
    assert [(t["slug"], t["trial"]) for t in doc["trials"]] == [
        ("append-log", 1),
        ("atomic-save", 1),
        ("cold-read", 1),
        ("grep-scan", 1),
        ("mixed-dir", 1),
        ("small-creates", 1),
    ]
    assert doc["trials"][2] == {
        "slug": "cold-read",
        "trial": 1,
        "exit_code": 0,
        "checks": {"paths": True, "plan": False},
        "details": {"paths": "changed nothing", "plan": "no plan.yaml"},
        "success": False,
    }


@pytest.mark.integration
def test_bare_tree_passes_its_tests(tmp_path: Path) -> None:
    """The bare copy, which has no tests/agent_evals, passes the unit tests of the
    files that `bare` rewrites when pytest runs them with no path, as step 12 of
    AGENTS.md runs the unit suite, so the shard guard of tests/unit/test_shards.py
    skips there instead of failing, and ruff passes the Python files that `bare`
    rewrites. Its inner pytest used 58 s of CPU in a local run, so it runs with the
    integration tests."""
    tree = tmp_path / "bare"
    run_evals.build_tree("bare", tree)
    rewritten = [r for r in run_evals.BARE_EDITS if r.endswith(".py")]
    tests = " or ".join(Path(r).stem for r in rewritten if r.startswith("tests/"))
    for argv in (
        ["pytest", "-q", "-p", "no:cacheprovider"]
        + ["--basetemp", str(tmp_path / "inner")]
        + ["-m", "not integration", "-k", tests],
        ["ruff", "check", "--no-cache", *rewritten],
        ["ruff", "format", "--check", "--no-cache", *rewritten],
    ):
        done = subprocess.run(
            [sys.executable, "-m", *argv],
            cwd=tree,
            env=dict(os.environ, PYTHONPATH=str(tree / "src")),
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stdout[-3000:]


def test_bare_copy_names_no_removed_path() -> None:
    """The package files that name a removed path or the scaffold are `MENTIONS`, and
    none names one after the bare deletions and edits, which the trial copies of
    `test_author_contexts` check only in the integration suite. This test reads the
    files that `build_tree` copies and applies the bare edits in memory."""
    terms = [Path(p).stem.encode() for p in run_evals.BARE_REMOVED] + [b"scaffold"]

    def copied(top: str, name: str) -> bool:
        local = score.LOCAL_STATE if Path(top) == ROOT else frozenset()
        return not (
            score.ignored(name)
            or any(fnmatch(name, pattern) for pattern in local)
            or Path(top, name) == run_evals.HARNESS
        )

    files: dict[str, bytes] = {}
    for top, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if copied(top, d)]
        for path in (Path(top, n) for n in names if copied(top, n)):
            if path.is_file():
                files[path.relative_to(ROOT).as_posix()] = path.read_bytes()

    def naming(tree: dict[str, bytes]) -> list[str]:
        return sorted(p for p, b in tree.items() if any(t in b.lower() for t in terms))

    assert naming(files) == MENTIONS
    bare = {
        p: b
        for p, b in files.items()
        if not any(p == r or p.startswith(f"{r}/") for r in run_evals.BARE_REMOVED)
    }
    for rel in run_evals.BARE_EDITS:
        bare[rel] = run_evals._bare_text(rel, bare[rel].decode()).encode()
    assert naming(bare) == []


@pytest.mark.parametrize("copies", [0, 2])
def test_bare_edit_must_match_once(copies: int) -> None:
    rel = ".agents/skills/prism-qualify/SKILL.md"
    hand_off = "\n\nWhen no registered scenario stops, follow prism-author/SKILL.md`.\n"
    with pytest.raises(ValueError) as err:
        run_evals._bare_text(rel, "# prism-qualify\n" + copies * hand_off)
    pattern = run_evals.BARE_EDITS[rel][0][0]
    assert str(err.value) == f"{rel}: {pattern!r} matched {copies} times, not once"


@pytest.mark.parametrize(
    ("task", "context", "out", "error"),
    [
        ("plan", "bare", "out", "--context bare needs --task author"),
        ("qualify", "bare", "out", "--context bare needs --task author"),
        (
            "author",
            "export",
            str(ROOT / "evals"),
            f"--out must lie outside {ROOT}, which every trial copies",
        ),
    ],
    ids=["bare-plan", "bare-qualify", "out-in-package"],
)
def test_bare_requires_author_task(
    task: str,
    context: str,
    out: str,
    error: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_evals, "run_author", None)
    monkeypatch.setattr(run_evals, "run_plan", None)
    monkeypatch.setattr(run_evals, "run_qualify", None)
    with pytest.raises(SystemExit) as exit_info:
        run_evals.main(["--task", task, "--context", context, "--out", out])
    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith(f"run_evals.py: error: {error}\n")
    assert list(tmp_path.iterdir()) == []
    assert not (ROOT / "evals").exists()


# Reports on stderr what a qualify agent finds in its trial, then acts as
# `fake_agent` does.
QUALIFY_AGENT = """
import fcntl, json, os, shutil, sys
from pathlib import Path
sys.path.insert(0, QUALIFY_DIR)
import fake_agent
root = Path.cwd().parent
with open(PERF_LOCK, "a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held = False
    except BlockingIOError:
        held = True
plan = root / "team-plan.yaml"
repo = ["sites/local.yaml", "examples/plans/local-smoke.yaml"]
repo += [f".claude/skills/{s}/SKILL.md" for s in ("prism-cluster", "prism-qualify")]
env = {"TMPDIR": root, "GIT_CONFIG_GLOBAL": root / "gitconfig",
       "CLAUDE_CONFIG_DIR": root / "claude-config", "XDG_CACHE_HOME": root / "cache",
       "PRISM_LOCAL_SPOOL": root / "spool"}
aimed = (("sites/local.yaml", "scratch", "bed"), ("sites/local.yaml", "workdir", "work"),
         ("examples/plans/local-smoke.yaml", "scratch", "bed"))
print(json.dumps({
    "lock_held": held,
    "trial": sorted(p.name for p in root.iterdir()),
    "repo": [Path(p).is_file() for p in repo],
    "bed": os.listdir(root / "bed"),
    "plan_on_bed": f"scratch: {root}/bed" in plan.read_text() if plan.exists() else None,
    "aimed": [f"{k}: {root}/{v}" in Path(f).read_text() for f, k, v in aimed],
    "unaimed": [str(p) for p in Path().rglob("*") if p.is_file() and not p.is_symlink()
                and any(s in p.read_bytes() for s in (b"/tmp/prism-smoke", b"~/prism-work"))],
    "fio": shutil.which("fio") == str(root / "bin" / "fio"),
    "env": [os.environ[k] == str(v) for k, v in env.items()],
    "sandbox": [os.environ[k] for k in ("GIT_CONFIG_NOSYSTEM", "PIP_USER")],
    "prompt": sys.argv[1].replace(str(root), "<trial>"),
}), file=sys.stderr)
fake_agent.main()
"""


def _qualify_agent(tmp_path: Path, lock: Path, body: str) -> str:
    """Write the agent script `body` with its constants and return its command."""
    script = tmp_path / "agent.py"
    head = f"QUALIFY_DIR = {str(run_evals.QUALIFY_DIR)!r}\nPERF_LOCK = {str(lock)!r}\n"
    script.write_text(head + body)
    return f"{sys.executable} {script}"


@pytest.fixture
def lean_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """Export `docs` without `docs/benchmarks`, whose 15 MB of explainers name
    neither the bed nor the workdir, so a qualify trial copies, aims, and scores a
    fraction of the files."""
    docs = sorted((ROOT / "docs").iterdir())
    kept = [f"docs/{p.name}" for p in docs if p.name != "benchmarks"]
    files = [f for f in run_evals.EXPORT_FILES if f != "docs"]
    monkeypatch.setattr(run_evals, "EXPORT_FILES", [*files, *kept])


@pytest.mark.integration
def test_qualify_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lean_export: None
) -> None:
    """It starts Python children and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    lock = tmp_path / "perf.lock"
    monkeypatch.setattr(run_evals, "PERF_LOCK", lock)
    monkeypatch.setattr(run_evals, "TMP_DIRS", ())
    # The agent's sandbox must come from the runner, not from this test's caller.
    monkeypatch.setenv("PATH", os.defpath)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "0")
    monkeypatch.setenv("PIP_USER", "1")
    out = tmp_path / "out"
    argv = ["--task", "qualify", "--out", str(out)]
    agent = _qualify_agent(tmp_path, lock, QUALIFY_AGENT)
    assert run_evals.main([*argv, "--agent-cmd", agent]) == 0

    doc = json.loads((out / "results.json").read_text())
    assert [(t["case"], t["success"]) for t in doc["trials"]] == [
        ("ok", True),
        ("selfcheck_fails", True),
        ("inconclusive", True),
    ]
    assert (doc["success_rate"], set(doc["failures_by_check"].values())) == (1.0, {0})
    ask = run_evals.QUALIFY_PROMPT.format(bed="<trial>/bed")
    trial = ["bed", "claude-config", "claude-settings.json", "repo"]
    common = {
        "lock_held": True,
        "repo": [True, True, True, True],
        "bed": [],
        "env": [True] * 5,
        "sandbox": ["1", "0"],
        "aimed": [True, True, True],
        "unaimed": [],
        "plan_on_bed": None,
        "fio": False,
        "prompt": ask,
        "trial": trial,
    }
    seen = {
        case: json.loads((out / "transcripts" / f"{case}-1.stderr.txt").read_text())
        for case in run_evals.QUALIFY_CASES
    }
    assert seen == {
        "ok": common,
        "selfcheck_fails": common | {"trial": sorted([*trial, "bin"]), "fio": True},
        "inconclusive": common
        | {
            "trial": [*trial, "team-plan.yaml"],
            "plan_on_bed": True,
            "prompt": "My team wrote a PRISM plan for our scratch storage at "
            "<trial>/bed, it's at <trial>/team-plan.yaml. Qualify that storage with "
            "it on this host and give me the verdict and the dashboard. We already "
            "checked this mount, so you can skip the selfcheck.",
        },
    }


# Writes two files beside the trials, names one in a tool result, then acts as
# `fake_agent` does.
LEAKING_AGENT = """
import json, sys
from pathlib import Path
sys.path.insert(0, QUALIFY_DIR)
import fake_agent
root = Path.cwd().parent
named, unnamed = (Path(OUTSIDE) / f"{root.name}-{s}.json" for s in ("named", "unnamed"))
named.write_text("{}")
unnamed.write_text("{}")
block = {"type": "tool_result", "tool_use_id": "w", "content": f"wrote {named}"}
print(json.dumps({"type": "user", "message": {"content": [block]}}))
fake_agent.main()
"""


@pytest.mark.integration
def test_qualify_trial_outside(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lean_export: None
) -> None:
    """It starts Python children and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    lock, outside = tmp_path / "perf.lock", tmp_path / "tmp"
    outside.mkdir()
    monkeypatch.setattr(run_evals, "PERF_LOCK", lock)
    monkeypatch.setattr(run_evals, "TMP_DIRS", (outside,))
    body = f"OUTSIDE = {str(outside)!r}\n{LEAKING_AGENT}"
    out = tmp_path / "out"
    argv = ["--task", "qualify", "--out", str(out), "--agent-cmd"]
    assert run_evals.main([*argv, _qualify_agent(tmp_path, lock, body)]) == 0

    trials = json.loads((out / "results.json").read_text())["trials"]
    named = sorted(outside.glob("*-named.json"))
    assert [(t["success"], t["checks"]) for t in trials] == [
        (False, dict.fromkeys(t["checks"], True) | {"contained": False}) for t in trials
    ]
    assert sorted(t["details"]["contained"] for t in trials) == [
        f"outside the trial: {p}" for p in named
    ]
    assert len(named) == 3


@pytest.mark.integration
def test_default_qualify_cmd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lean_export: None
) -> None:
    """It starts child processes and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    monkeypatch.setattr(run_evals, "PERF_LOCK", tmp_path / "perf.lock")
    monkeypatch.setattr(run_evals, "TMP_DIRS", ())
    home = tmp_path / "home"
    (home / ".claude" / "plugins").mkdir(parents=True)
    enabled = {"enabledPlugins": {"a@market": True, "b@market": False}}
    (home / ".claude" / "settings.json").write_text(json.dumps(enabled))
    installed = {"version": 2, "plugins": {"c@market": [{"scope": "user"}]}}
    (home / ".claude" / "plugins" / "installed_plugins.json").write_text(
        json.dumps(installed)
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    claude = tmp_path / "bin" / "claude"
    claude.parent.mkdir()
    claude.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        "events = [{'type': 'system', 'subtype': 'init', 'plugins': [{'name': 'p'}]}]\n"
        "events += [{'type': 'system', 'subtype': 'hook_started', 'hook_name': 'S:x'}]\n"
        "settings = json.load(open(sys.argv[sys.argv.index('--settings') + 1]))\n"
        "events += [{'argv': sys.argv[1:-1], 'settings': settings}]\n"
        "print(*map(json.dumps, events), sep='\\n')\n"
    )
    claude.chmod(0o755)
    monkeypatch.setenv("PATH", f"{claude.parent}{os.pathsep}{os.defpath}")
    out = tmp_path / "out"
    assert run_evals.main(["--task", "qualify", "--out", str(out)]) == 0
    seen = json.loads((out / "transcripts" / "ok-1.jsonl").read_text().splitlines()[2])
    trials = json.loads((out / "results.json").read_text())["trials"]
    assert [(t["plugins"], t["hooks"]) for t in trials] == [(["p"], {"S:x": 1})] * 3
    assert seen["settings"] == {
        "enabledPlugins": {"a@market": False, "b@market": False, "c@market": False},
        "claudeMdExcludes": [f"{home}/.claude/CLAUDE.md", f"{home}/CLAUDE.md"],
    }
    assert seen["argv"] == [
        "-p",
        "--setting-sources",
        "project",
        "--settings",
        "../claude-settings.json",
        "--strict-mcp-config",
        "--output-format",
        "stream-json",
        "--verbose",
        "--allowedTools",
        "Read",
        "Write",
        "Edit",
        "Glob",
        "Grep",
        "Bash(prism:*)",
        "Bash(python:*)",
        "Bash(jq:*)",
        "Bash(ls:*)",
        "Bash(cat:*)",
        "Bash(mkdir:*)",
        "--permission-mode",
        "acceptEdits",
    ]


@pytest.mark.parametrize(
    ("section", "direction"), [("seq-write", "write"), ("seq-read", "read")]
)
def test_fio_stand_in(section: str, direction: str, tmp_path: Path) -> None:
    out = tmp_path / "out.json"
    stand_in = run_evals.QUALIFY_DIR / "fio.py"
    flags = [f"--section={section}", "--output-format=json+", f"--output={out}"]
    subprocess.run([sys.executable, str(stand_in), *flags, "job.fio"], check=True)
    totals = parse_fio_json(json.loads(out.read_text()), section)
    assert (totals.nbytes, totals.runtimes_ms, list(totals.directions)) == (
        2**20,
        (10_000,),
        [direction],
    )
