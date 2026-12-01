# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""CLAUDE.md defers to AGENTS.md, AGENTS.md lists exactly the fourteen invariants and
points at the qualify and author skills, the qualify skill names every error kind and
only commands the CLI registers and only plans that exist, its summary filters read
only fields the summary schema has, the author skill has a fix row per contract check,
and no tracked file names the launcher script `local_` + `ranks`. The cluster
skill, which AGENTS.md also points at, names only registered commands too. The
`work exhausted` fix of docs/qualification.md names no scenario param but
`duration_s`. Each documented loop over the jobs of an expansion
passes each job path whole. The author skill's commands and the ssh rank loop of
docs/launch-your-own.md pass the scratch dir and the job path whole too. "Run a
scenario" names every benchmark that defaults to `cross_node`, and a doc of the
current tree states only the counts that the code holds. The cluster skill names and
links the steps before a dense campaign."""

import contextlib
import io
import json
import os
import re
import statistics
import subprocess
from pathlib import Path
from typing import get_args

import pytest
import yaml
from check_scenario import CheckId
from support.fakes import run_on_fake_clock
from support.ranks import HANG_S

from prism_bench.cli import build_parser, main
from prism_bench.errors import ErrorKind, UsageError
from prism_bench.scenarios import REGISTRY, load_scenario

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
SKILL = PACKAGE_ROOT / ".agents" / "skills" / "prism-qualify" / "SKILL.md"
GUIDES = PACKAGE_ROOT / "docs" / "guides.md"
SUMMARY_SCHEMA = PACKAGE_ROOT / "schemas" / "summary.v5.json"
CLUSTER_SKILL = PACKAGE_ROOT / ".agents" / "skills" / "prism-cluster" / "SKILL.md"
AUTHOR_SKILL = PACKAGE_ROOT / ".agents" / "skills" / "prism-author" / "SKILL.md"
AUTHOR_TRIGGERS = [
    "add a scenario",
    "write a benchmark for",
    "new prism scenario",
    "benchmark this workload",
    "turn this workload into a benchmark",
]


def test_agent_docs_contract() -> None:
    assert (PACKAGE_ROOT / "CLAUDE.md").read_bytes() == b"@AGENTS.md\n"
    agents = (PACKAGE_ROOT / "AGENTS.md").read_text()
    invariants = agents.split("\n## Invariants\n", 1)[1].split("\n## ", 1)[0]
    numbers = [int(n) for n in re.findall(r"^(\d+)\. ", invariants, re.MULTILINE)]
    assert numbers == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]


def _registered(words: list[str]) -> bool:
    """Whether `prism <words> -h` parses: help exits, an unknown command raises."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            build_parser().parse_args([*words, "-h"])
    except SystemExit:
        return True
    except UsageError:
        return False
    return False


@pytest.mark.parametrize(
    ("name", "trigger", "section"),
    [
        ("prism-qualify", "qualify storage", "Qualification workflow"),
        ("prism-cluster", "run prism on a Slurm cluster", "Running on a cluster"),
    ],
)
def test_skill_contract(name: str, trigger: str, section: str) -> None:
    path = f".agents/skills/{name}/SKILL.md"
    _, front, body = (PACKAGE_ROOT / path).read_text().split("---\n", 2)
    meta = yaml.safe_load(front)
    assert meta["name"] == name
    assert trigger in meta["description"]
    if name == "prism-qualify":
        assert [k.value for k in ErrorKind if f"`{k.value}`" not in body] == []

    code = re.findall(r"```[a-z]*\n(.*?)```|`([^`\n]+)`", body, re.DOTALL)
    commands = {
        tuple(m.split())
        for spans in code
        for span in spans
        for m in re.findall(r"(?<![\w/.-])prism((?: [a-z]+){1,2})", span)
    }
    assert commands
    assert [c for c in sorted(commands) if not _registered(list(c))] == []
    assert not _registered(["bogus"])

    agents = (PACKAGE_ROOT / "AGENTS.md").read_text()
    assert path in agents.split(f"\n## {section}\n", 1)[1].split("\n## ")[0]
    link = PACKAGE_ROOT / ".claude" / "skills"
    assert link.is_symlink() and os.readlink(link) == "../.agents/skills"


def test_qualify_skill_exit_rows() -> None:
    text = SKILL.read_text()
    exits = text.split("\n## Exit codes\n", 1)[1].split("\n## ")[0]
    assert "[Exit codes](../../../AGENTS.md#exit-codes)" in exits
    lines = text.splitlines()
    assert (
        "| `internal` | Report the bug with its message, any traceback on stderr, and the command. |"
    ) in lines


def test_skill_summary_fields() -> None:
    section = SKILL.read_text().split("## 7. Read the summary before rerunning\n")[1]
    commands = re.findall(r"^(prism|jq) (.*)$", section.split("\n## ")[0], re.MULTILINE)
    out = re.search(r"--out (\S+)", commands[0][1])
    assert commands[0][0] == "prism" and out
    schema = json.loads(SUMMARY_SCHEMA.read_text())
    tables, unknown = [], []
    for tool, args in commands[1:]:
        jq = re.fullmatch(r"-c '\.(\w+)\[\] \| (.*)' (\S+)", args)
        assert tool == "jq" and jq and jq[3] == f"{out[1]}/summary.json", args
        table, body = jq[1], jq[2]
        tables.append(table)
        ref = schema["properties"].get(table, {}).get("items", {}).get("$ref", "/")
        fields = schema["$defs"].get(ref.rsplit("/", 1)[1], {}).get("properties", {})
        # A field is `.name`, or a bare key of jq's object shorthand `{a, b}`.
        names = {"".join(m) for m in re.findall(r"\.(\w+)|[{,] *(\w+) *(?=[,}])", body)}
        unknown += sorted(f".{table}[].{n}" for n in names - fields.keys())
    assert tables == ["runs", "phases", "nodes", "comparisons"]
    assert unknown == []


def _named_plans(text: str) -> dict[str, bool]:
    """Map each `examples/plans/` path that `text` names to whether it exists."""
    paths = re.findall(r"examples/plans/[\w-]+\.yaml", text)
    return {p: (PACKAGE_ROOT / p).is_file() for p in sorted(set(paths))}


def test_skill_names_existing_plans() -> None:
    text = SKILL.read_text()
    assert _named_plans(text) == {
        f"examples/plans/{name}.yaml": True
        for name in [
            "agents-per-node",
            "board-consistency",
            "consistency-matrix",
            "fsspec-ab",
            "local-smoke",
            "posix-semantics",
            "protocol-ab",
            "research-loop",
        ]
    }
    broken = text + "Start from `examples/plans/nope.yaml`.\n"
    assert _named_plans(broken)["examples/plans/nope.yaml"] is False


def test_cluster_skill_names_dense_campaign_steps() -> None:
    """The cluster skill's Run section names the storage owner, the projected client
    load, and `--only` staging, and links the dense campaign steps of
    docs/scheduling.md."""
    skill = (PACKAGE_ROOT / ".agents/skills/prism-cluster/SKILL.md").read_text()
    run = skill.split("\n## Run\n", 1)[1].split("\n## ", 1)[0]
    for words in [
        "storage owner",
        "projected client",
        "`--only`",
        "docs/scheduling.md#before-a-dense-campaign-on-shared-storage",
    ]:
        assert words in run


def _markdown_section(text: str, heading: str) -> str:
    """Return the text under a heading up to the next heading at its level or higher."""
    level = heading.index(" ")
    body = text.split(f"\n{heading}\n", 1)[1]
    return re.split(rf"^#{{1,{level}}} ", body, maxsplit=1, flags=re.MULTILINE)[0]


def test_cluster_skill_names_budget_conditions() -> None:
    """The Campaigns and Budget sections of docs/remote.md state the budget conditions.
    The cluster skill's Budget section links both and tells the agent to explain the
    conditions to the user.
    """
    skill = CLUSTER_SKILL.read_text()
    budget = skill.split("\n## Budget\n", 1)[1].split("\n## ", 1)[0]
    remote = (PACKAGE_ROOT / "docs" / "remote.md").read_text()
    campaigns = re.split(
        r"^#{2,3} ",
        remote.split("\n## Campaigns\n", 1)[1],
        maxsplit=1,
        flags=re.MULTILINE,
    )[0]
    remote_budget = _markdown_section(remote, "### Budget")
    assert "Drive a campaign dir from one process at a time." in campaigns
    assert "Do not drive two copies of one campaign dir at once" in campaigns
    assert "two copies driven at once can pass the node-hour cap" in campaigns
    assert "The bound holds only when SIGKILL ends each run." in remote_budget
    assert "keeps its node past the bound" in remote_budget
    assert "tell the user the two conditions it rests on" in budget
    assert "](../../../docs/remote.md#campaigns)" in budget
    assert "](../../../docs/remote.md#budget)" in budget


@pytest.mark.parametrize(
    ("skill_heading", "link", "doc_path", "doc_heading", "phrases"),
    [
        pytest.param(
            "Budget",
            "../../../docs/scheduling.md#the-budget-bounds-every-attempt",
            "docs/scheduling.md",
            "## The budget bounds every attempt",
            (
                "or when `--max-node-hours` is above the site's `limits.max_node_hours`",
                "or the limit you approved when it covers the bound and is smaller",
            ),
            id="budget",
        ),
        pytest.param(
            "Run",
            "../../../docs/remote.md#status",
            "docs/remote.md",
            "### Status",
            ("for each initial step, three, or four with a rebuild",),
            id="status",
        ),
        pytest.param(
            "When to stop and ask",
            "../../../docs/remote.md#follow",
            "docs/remote.md",
            "### Follow",
            (
                "another fetch would change nothing",
                "3 fetches in a row that each left the campaign as it was",
            ),
            id="follow",
        ),
        pytest.param(
            "Run a campaign on this host",
            "../../../docs/remote.md#canary",
            "docs/remote.md",
            "### Canary",
            ("per distinct target of a job or its neighbor",),
            id="canary",
        ),
        pytest.param(
            "Run",
            "../../../docs/scheduling.md#run-one-benchmark-at-a-time-on-a-storage-system",
            "docs/scheduling.md",
            "## Run one benchmark at a time on a storage system",
            ("is the one exception",),
            id="neighbor",
        ),
        pytest.param(
            "Permissions",
            "../../../docs/remote.md#agent-sandboxes",
            "docs/remote.md",
            "## Agent sandboxes",
            ("| Claude Code |",),
            id="sandboxes",
        ),
    ],
)
def test_cluster_skill_links_the_section_that_states_each_rule(
    skill_heading: str,
    link: str,
    doc_path: str,
    doc_heading: str,
    phrases: tuple[str, ...],
) -> None:
    skill = CLUSTER_SKILL.read_text()
    skill_section = skill.split(f"\n## {skill_heading}\n", 1)[1].split("\n## ", 1)[0]
    assert f"]({link})" in skill_section
    doc_section = _markdown_section((PACKAGE_ROOT / doc_path).read_text(), doc_heading)
    assert [phrase for phrase in phrases if phrase not in doc_section] == []


def test_cluster_skill_states_no_rule_the_docs_contradict() -> None:
    skill = CLUSTER_SKILL.read_text()
    contradicted = (
        "or is the limit the user already approved when that covers the bound",
        "whatever the wait",
        "three times in a row",
        "one canary job per target",
        "exceeds `--max-node-hours` or the site's limit",
    )
    assert [phrase for phrase in contradicted if phrase in skill] == []


def test_work_exhausted_fix_names_only_duration_s() -> None:
    """Each scenario caps its ranks' ops with a param of its own, such as
    `iterations`, `rounds`, or `files_per_rank`, so the fix in the last cell of the
    `work exhausted` row of docs/qualification.md, which the qualify skill links,
    names no scenario param but `duration_s`."""
    rows = (PACKAGE_ROOT / "docs" / "qualification.md").read_text().splitlines()
    [row] = [r for r in rows if r.startswith("| `work exhausted` |")]
    fix = row.rstrip(" |").rsplit(" | ", 1)[1]
    params = {p for name in REGISTRY for p in load_scenario(name).Params.model_fields}
    assert set(re.findall(r"`(\w+)", fix)) & params == {"duration_s"}


def _cross_node_defaults() -> set[str]:
    """Return the benchmarks whose `pairing` or `placement` defaults to `cross_node`."""
    return {
        name
        for name in REGISTRY
        for knob, field in load_scenario(name).Params.model_fields.items()
        if knob in ("pairing", "placement") and field.default == "cross_node"
    }


def test_run_a_scenario_names_the_cross_node_defaults() -> None:
    """A benchmark whose `pairing` or `placement` defaults to `cross_node` exits 2 on
    one host, so "Run a scenario" names each one and `same_node`, the setting that
    runs it there."""
    defaults = _cross_node_defaults()
    agents = (PACKAGE_ROOT / "AGENTS.md").read_text()
    section = agents.split("\n## Run a scenario\n", 1)[1].split("\n## ", 1)[0]
    assert defaults
    assert [name for name in sorted(defaults) if f"`{name}`" not in section] == []
    assert "same_node" in section


COUNT_WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight"]
COUNT_WORDS += ["nine", "ten", "eleven", "twelve"]


@pytest.mark.parametrize(
    ("path", "pattern", "count"),
    [
        pytest.param(
            "AGENTS.md",
            r"\n(\w+) benchmarks default to `cross_node`",
            "cross_node",
            id="agents-cross-node",
        ),
        pytest.param(
            "docs/quickstart.md",
            r"The (\w+) benchmarks that default to `cross_node`",
            "cross_node",
            id="quickstart-cross-node",
        ),
        pytest.param(
            "docs/dashboards.md",
            rf"\b(?:the|all) (\d+|{'|'.join(COUNT_WORDS)}) (?:registered )?(?:benchmarks|families)\b",
            "none",
            id="dashboards-registry-size",
        ),
    ],
)
def test_docs_state_the_counts_the_code_holds(
    path: str, pattern: str, count: str
) -> None:
    """A count in a doc of the current tree matches the code, and a doc that a new
    scenario would make wrong states no registry size, so adding a scenario leaves
    every doc true."""
    found = [m.lower() for m in re.findall(pattern, (PACKAGE_ROOT / path).read_text())]
    expected = {"cross_node": [COUNT_WORDS[len(_cross_node_defaults())]], "none": []}
    assert found == expected[count]


def test_author_skill_contract() -> None:
    _, front, body = AUTHOR_SKILL.read_text().split("---\n", 2)
    meta = yaml.safe_load(front)
    assert meta["name"] == "prism-author"
    assert [t for t in AUTHOR_TRIGGERS if f'"{t}"' not in meta["description"]] == []
    fixes = body.split("\n## Fix a failing check\n", 1)[1].split("\n## ", 1)[0]
    assert re.findall(r"^\| `(\w+)` \|", fixes, re.MULTILINE) == list(get_args(CheckId))

    tools = re.findall(r"python (tools/\S+\.py)", body)
    assert tools and [t for t in tools if not (PACKAGE_ROOT / t).is_file()] == []
    code = re.findall(r"```[a-z]*\n(.*?)```|`([^`\n]+)`", body, re.DOTALL)
    subcommands = {
        m
        for spans in code
        for span in spans
        for m in re.findall(r"(?<![\w/.-])prism ([a-z]+)", span)
    }
    assert subcommands
    assert [c for c in sorted(subcommands) if not _registered([c])] == []

    path = ".agents/skills/prism-author/SKILL.md"
    agents = (PACKAGE_ROOT / "AGENTS.md").read_text()
    how_to_add = agents.split("\n## How to add a scenario\n", 1)[1].split("\n## ")[0]
    assert path in how_to_add
    assert all(f"`{s}`" in how_to_add for s in ("HEADLINE", "CATALOG", "ROLES"))
    assert path in SKILL.read_text()


def test_no_launcher_script_text() -> None:
    # Split so this file does not match itself.
    needle = b"local_" + b"ranks"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    listed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=PACKAGE_ROOT,
        env=env,
        capture_output=True,
        check=False,
    )
    if listed.returncode == 0:
        paths = [PACKAGE_ROOT / n for n in listed.stdout.decode().split("\0") if n]
    else:
        # The eval harness copies the tree without .git, so walk it instead.
        skip = {
            ".git",
            ".venv",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
        }
        paths = []
        for top, dirs, files in os.walk(PACKAGE_ROOT):
            dirs[:] = [d for d in dirs if d not in skip]
            paths += [Path(top, f) for f in files]
    hits = [
        str(p.relative_to(PACKAGE_ROOT))
        for p in paths
        if p.is_file() and needle in p.read_bytes()
    ]
    assert not hits, "files name the deleted rank script:\n" + "\n".join(hits)


def test_guide_criteria_read_the_phase_rows_shown() -> None:
    """Each criterion row of the report that docs/guides.md shows observes the
    lower median of its job's phase rows above it, at the precision shown: whole
    ops/s for metadata.create and two decimals of GB/s for data.write and
    data.read. The rows are checked against the transcript, not a rerun."""
    text = GUIDES.read_text()
    phase = re.compile(
        r"^\w{12}  +(\S+)  +(\S+)  +(\d+)  +(?:([\d.]+) GB/s|-)  +\S+(?: GiB/s)?"
        r"  +([\d.]+) (?:MD ops/s|IOPS)",
        re.MULTILINE,
    )
    shown: dict[tuple[str, str, str], list[float]] = {}
    for scenario, name, ranks, gbps, ops in phase.findall(text):
        value = float(ops) if scenario == "metadata.create" else float(gbps)
        shown.setdefault((scenario, name, ranks), []).append(value)
    criterion = re.compile(
        r"^(\S+)  +\S+  +(\S+) \S+  +ranks=(\d+)  +median  +(.+?)  +>=", re.MULTILINE
    )
    rows = criterion.findall(text)
    found = []
    for scenario, name, ranks, observed in rows:
        median = statistics.median_low(shown[scenario, name, ranks])
        expected = (
            f"{median:,.0f} ops/s"
            if observed.endswith("ops/s")
            else f"{median:.2f} GB/s"
        )
        found.append((scenario, ranks, observed, expected))
    assert len(found) == 6
    assert [(s, r, o) for s, r, o, _ in found] == [(s, r, e) for s, r, _, e in found]


def test_qualify_skill_reads_the_record_or_keeps_stderr() -> None:
    skill = SKILL.read_text()
    submit = skill.split("\n## 5. Submit\n", 1)[1].split("\n## ", 1)[0]
    assert "still writes its record" not in skill
    for words in (
        "may have written no record",
        "exits 2 before any rank connects and writes nothing to `out/records`",
        "Go on with the next job either way",
        "read its failure in step 6",
        "keep the job's stderr",
    ):
        assert words in submit


@pytest.mark.parametrize(
    ("params", "exit_code", "last_error", "records"),
    [
        pytest.param(
            {"ops": 0},
            2,
            "prism: error: invalid params for selftest.sleep: "
            "ops: Input should be greater than 0",
            [],
            id="validation",
        ),
        pytest.param(
            {"ops": 2, "sleep_ns": 1000, "fail_rank": 0},
            4,
            "prism: error: selftest.sleep fails as fail_rank asks",
            [("failed", "scenario_error")],
            id="runtime",
        ),
    ],
)
def test_a_validation_failure_writes_no_record_and_a_phase_failure_writes_one(
    params: dict[str, int],
    exit_code: int,
    last_error: str,
    records: list[tuple[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_on_fake_clock(monkeypatch)
    job = tmp_path / "job.json"
    out = tmp_path / "out" / "records"
    job.write_text(
        json.dumps(
            {
                "job_id": "0123456789ab",
                "scenario": "selftest.sleep",
                "params": params,
                "target": str(tmp_path),
                "ranks": 1,
                "repeat_index": 0,
            }
        )
    )
    code = main(["run", "selftest.sleep", "--job", str(job), "--out", str(out)])
    found = [json.loads(p.read_text()) for p in out.glob("*.json")]
    assert (code, capsys.readouterr().err.splitlines()[-1]) == (exit_code, last_error)
    assert [(r["status"], r["error"]["kind"]) for r in found] == records


def _job_loops() -> list[str]:
    """Each shell loop over the `.jobs[].path` of an expansion that the qualify skill
    and docs/guides.md show, from its line that names `.jobs[].path` to its `done`,
    without its console prompt."""
    pattern = r"^[ $]*([^\n]*'\.jobs\[\]\.path'.*?done)$"
    loop = re.compile(pattern, re.MULTILINE | re.DOTALL)
    return [m for page in (SKILL, GUIDES) for m in loop.findall(page.read_text())]


@pytest.mark.parametrize("name", ["plain", "space here", "it's $HOME *"])
def test_job_loops_pass_each_path_whole(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The shell must not split or glob an expanded job path, so each documented loop
    starts `prism launch` once per job, in run order, with the exact path, also when
    the `--out` dir holds a space, a quote, `$`, or `*`."""
    jobs = [
        {"name": n, "scenario": "selftest.sleep", "target": "scratch", "ranks": r}
        for n, r in (("a", 1), ("b", 2))
    ]
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "schema": "prism.plan/v1",
                "name": "loop-check",
                "intent": "Check paths",
                "targets": {"scratch": "/nonexistent/prism-loop-check"},
                "jobs": jobs,
            }
        )
    )
    w = tmp_path / name
    assert main(["plan", "expand", str(plan), "--out", f"{w}/out", "--json"]) == 0
    expansion = capsys.readouterr().out
    (w / "expand.json").write_text(expansion)
    paths = [job["path"] for job in json.loads(expansion)["jobs"]]
    assert [str(Path(p).parents[2]) for p in paths] == [f"{w}/out"] * 2
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    recorder = bin_dir / "prism"
    recorder.write_text('#!/bin/sh\nprintf "%s\\0" "$@" >>"$CALLS"; echo >>"$CALLS"\n')
    recorder.chmod(0o755)
    calls = tmp_path / "calls"
    path_var = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
    env = {**os.environ, "PATH": path_var, "CALLS": str(calls), "w": str(w)}
    loops = _job_loops()
    assert len(loops) == 3
    for loop in loops:
        subprocess.run(["sh", "-c", loop], cwd=w, env=env, check=True, timeout=HANG_S)
    got = [c.split("\0") for c in calls.read_text().split("\0\n")[:-1]]
    assert got == [
        ["launch", "--ranks", r, "--", "prism", "run", "selftest.sleep"]
        + ["--job", p, "--out", out]
        for out in ("out/records", f"{w}/out/records", "demo/records")
        for r, p in zip(("1", "2"), paths, strict=True)
    ]


def _recorders(tmp_path: Path, script: str, *names: str) -> dict[str, str]:
    """An environment whose PATH starts with `script` under each of `names`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for n in names:
        (bin_dir / n).write_text(script)
        (bin_dir / n).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}


@pytest.mark.parametrize("name", ["plain", "space here", "it's $HOME *"])
def test_author_commands_pass_the_scratch_dir_whole(name: str, tmp_path: Path) -> None:
    """Each command of the author skill that names the scratch dir `$T` gets it as one
    argument, also when the dir holds a space, a quote, `$`, or `*`."""
    text = AUTHOR_SKILL.read_text()
    spans = re.findall(
        r"^ *(\S[^\n`]*\$T[^\n`]*)$|`([^`\n]*\$T[^`\n]*)`", text, re.MULTILINE
    )
    commands = [s for pair in spans for s in pair if " " in s]
    assert len(commands) == 4
    t = tmp_path / name
    for out in ("out1", "out4"):
        (t / out).mkdir(parents=True)
        (t / out / "r.json").write_text("{}")
    calls = tmp_path / "calls"
    script = '#!/bin/sh\nprintf "%s\\0" "${0##*/}" "$@" >>"$CALLS"; echo >>"$CALLS"\n'
    env = {**_recorders(tmp_path, script, "prism", "python", "jq"), "T": str(t)}
    env["CALLS"] = str(calls)
    for command in commands:
        line = command.replace("<family.leaf>", "selftest.sleep")
        subprocess.run(
            ["sh", "-c", line], cwd=tmp_path, env=env, check=True, timeout=HANG_S
        )
    got = [c.split("\0") for c in calls.read_text().split("\0\n")[:-1]]
    leaf = "selftest.sleep"
    query = "{status, phases: [.phases[] | {name, timing_quality, concurrency_ratio}]}"
    assert got == [
        ["prism", "run", leaf, "--target", str(t), "--out", f"{t}/out1", "--json"],
        ["prism", "launch", "--ranks", "4", "--", "prism", "run", leaf]
        + ["--target", str(t), "--out", f"{t}/out4"],
        ["jq", "-c", query, f"{t}/out1/r.json", f"{t}/out4/r.json"],
        ["prism", "report", f"{t}/out1", f"{t}/out4"],
    ]


@pytest.mark.parametrize("name", ["plain", "space here", "$HOME *"])
def test_ssh_ranks_get_the_job_path_whole(name: str, tmp_path: Path) -> None:
    """The 16-rank ssh loop of docs/launch-your-own.md hands each remote shell the
    `job.json` path as one argument, also when it holds a space, `$`, or `*`."""
    text = (PACKAGE_ROOT / "docs" / "launch-your-own.md").read_text()
    found = re.search(r"starts a 16-rank job.*?```bash\n(.*?)```", text, re.DOTALL)
    assert found is not None
    job = tmp_path / name / "job.json"
    job.parent.mkdir()
    job.write_text(json.dumps({"scenario": "selftest.sleep"}))
    calls = tmp_path / "calls"
    calls.mkdir()
    env = _recorders(tmp_path, '#!/bin/sh\nshift\nexec sh -c "$1"\n', "ssh")
    prism = Path(env["PATH"].split(os.pathsep)[0]) / "prism"
    prism.write_text(
        '#!/bin/sh\nprintf "%s\\0" "$RANK" "$@" >"$(mktemp "$CALLS/c.XXXXXX")"\n'
    )
    prism.chmod(0o755)
    env.update(CALLS=str(calls), J=str(job))
    loop = found.group(1).replace("<shared>", "shared")
    subprocess.run(
        ["sh", "-c", loop], cwd=tmp_path, env=env, check=True, timeout=HANG_S
    )
    got = sorted(
        (f.read_text().split("\0")[:-1] for f in calls.iterdir()),
        key=lambda c: int(c[0]),
    )
    assert got == [
        [str(r), "run", "selftest.sleep", "--job", str(job), "--out", "shared/records"]
        for r in range(16)
    ]
