# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`score_plan` passes every reference plan and fails exactly the check of the one
part a mutation breaks, `score.py` scores a directory of trial plans, and
`run_evals.py` keeps each trial's transcript and plan from a scripted agent.
`copy_source` copies a package tree without local state, caches, or FIFOs, and
the scorer's walk skips FIFOs too. Every authoring workload's reference passes
`score_scenario` in a package copy, and each of four mutations fails exactly one of
its checks. Its pytest leaves other sessions' temp dirs alone. A qualify trial that
follows the skill passes `score_qualify`, and each broken rule fails its check."""

import ast
import getpass
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import run_evals
import score
from qualify import fake_agent
from score import (
    AUTHOR_DIR,
    CENSUS_FILE,
    CONTRACT_FILE,
    DOC_CENSUS_FILE,
    MATRIX_FILE,
    REGISTRY_FILE,
    SMOKE_FILE,
    UNCOVERED_FILE,
    Score,
    copy_source,
    load_expected,
    score_plan,
    score_qualify,
    score_scenario,
)
from score import main as score_main

from prism_bench.errors import load_yaml
from prism_bench.plan import QualificationPlan
from prism_bench.plan.expand import load_plan, validate_plan

ROOT = Path(__file__).resolve().parents[2]
SLUGS = sorted(p.stem for p in (ROOT / "examples" / "intents").glob("*.md"))


def test_intent_slugs() -> None:
    assert SLUGS == [
        "agent-swarm-1-64",
        "agents-per-node",
        "board-consistency",
        "capacity-tools",
        "ckpt-70b-256",
        "dataset-read-cold",
        "direct-write-bw",
        "fsspec-ab",
        "git-clone",
        "local-smoke",
        "metadata-limits-1-64",
        "metadata-under-data-load",
        "noisy-neighbor-qos",
        "posix-semantics",
        "protocol-ab",
        "python-import",
        "research-loop",
        "small-file-dataset",
        "tar-staging",
        "torch-save-rank0",
    ]


@pytest.mark.parametrize("slug", SLUGS)
def test_reference_plans(slug: str) -> None:
    path = ROOT / "examples" / "plans" / f"{slug}.yaml"
    assert path.is_file()
    plan = load_plan(path)
    assert validate_plan(plan) == []
    assert score_plan(plan, load_expected(slug)) == Score(True, True, True, True, True)


def _flip_op(doc: dict[str, Any]) -> None:
    doc["criteria"][0]["op"] = "<="


def _ranks_128(doc: dict[str, Any]) -> None:
    doc["defaults"]["ranks"] = 128


def _drop_baseline(doc: dict[str, Any]) -> None:
    for c in doc["criteria"]:
        del c["baseline_target"]


def _other_path(doc: dict[str, Any]) -> None:
    doc["targets"]["scratch"] = "/mnt/other"


def _subdir(doc: dict[str, Any]) -> None:
    doc["targets"]["scratch"] = "/mnt/scratch/prism"


def _extra_job(doc: dict[str, Any]) -> None:
    doc["jobs"].append({"name": "x", "scenario": "metadata.stat", "target": "scratch"})


def _small_model(doc: dict[str, Any]) -> None:
    doc["defaults"]["params"]["target_bytes"] = "1GiB"


def _vary_one(doc: dict[str, Any]) -> None:
    doc["criteria"][-1]["vary"] = ["vers"]


def _neighbor_file(doc: dict[str, Any]) -> None:
    doc["jobs"][0]["neighbor"]["params"]["file_size"] = "64MiB"


def _extra_target(doc: dict[str, Any]) -> None:
    doc["targets"]["data"] = "/mnt/data"


def _no_ranks(doc: dict[str, Any]) -> None:
    del doc["defaults"]["ranks"]


def _bad_dtype(doc: dict[str, Any]) -> None:
    doc["defaults"]["params"]["dtype"] = "int8"


def _two_sizes(doc: dict[str, Any]) -> None:
    doc["jobs"][1]["params"]["file_size"] = ["32MiB", "64MiB"]


def _nonempty(doc: dict[str, Any]) -> None:
    doc["defaults"]["params"]["file_size"] = "4KiB"


def _min_ranks_2(doc: dict[str, Any]) -> None:
    for job in doc["jobs"]:
        job["matrix"]["ranks"] = [2, 4]


def _all_writers(doc: dict[str, Any]) -> None:
    doc["jobs"][0]["params"]["writer"] = "all_ranks"


def _drop_board(doc: dict[str, Any]) -> None:
    doc["jobs"] = [j for j in doc["jobs"] if j["scenario"] != "swarm.board"]


def _drop_same_node(doc: dict[str, Any]) -> None:
    doc["jobs"] = [j for j in doc["jobs"] if j["name"] != "same-node"]


def _agents_256(doc: dict[str, Any]) -> None:
    doc["jobs"][0]["matrix"]["agents_per_rank"].append(256)


def _think_one(doc: dict[str, Any]) -> None:
    doc["jobs"][0]["matrix"]["think_scale"].append(1.0)


def _drop_lost(doc: dict[str, Any]) -> None:
    doc["criteria"] = [
        c for c in doc["criteria"] if c["metric"] != "hazards.append.lost"
    ]


@pytest.mark.parametrize(
    ("slug", "mutate", "failed"),
    [
        pytest.param("local-smoke", _flip_op, ["criteria"], id="flipped-op"),
        pytest.param("ckpt-70b-256", _ranks_128, ["ranks"], id="max-ranks-128"),
        pytest.param("protocol-ab", _drop_baseline, ["criteria"], id="drop-baseline"),
        pytest.param("protocol-ab", _vary_one, ["criteria"], id="vary-differs"),
        pytest.param("ckpt-70b-256", _other_path, ["targets"], id="other-path"),
        pytest.param("ckpt-70b-256", _subdir, [], id="subdir-target"),
        pytest.param("ckpt-70b-256", _extra_job, ["scenarios"], id="extra-scenario"),
        pytest.param("ckpt-70b-256", _small_model, ["params"], id="small-model"),
        pytest.param(
            "metadata-under-data-load", _neighbor_file, ["params"], id="neighbor-param"
        ),
        pytest.param("ckpt-70b-256", _extra_target, ["targets"], id="extra-target"),
        pytest.param("ckpt-70b-256", _no_ranks, ["ranks"], id="no-ranks"),
        pytest.param("local-smoke", _min_ranks_2, ["ranks"], id="min-ranks-2"),
        pytest.param("ckpt-70b-256", _bad_dtype, ["params"], id="invalid-param"),
        pytest.param("local-smoke", _two_sizes, ["params"], id="one-size-out"),
        pytest.param("metadata-limits-1-64", _nonempty, ["params"], id="above-max"),
        pytest.param("torch-save-rank0", _all_writers, ["params"], id="not-in"),
        pytest.param("posix-semantics", _drop_board, ["scenarios"], id="drop-board"),
        pytest.param(
            "board-consistency", _drop_same_node, ["ranks"], id="drop-same-node"
        ),
        pytest.param("agents-per-node", _agents_256, ["params"], id="agents-256"),
        pytest.param("capacity-tools", _think_one, ["params"], id="think-one"),
        pytest.param("research-loop", _drop_lost, ["criteria"], id="drop-lost"),
    ],
)
def test_mutation_fails_one_check(
    slug: str, mutate: Callable[[dict[str, Any]], None], failed: list[str]
) -> None:
    path = ROOT / "examples" / "plans" / f"{slug}.yaml"
    doc = load_yaml(path, Path.read_text)
    assert isinstance(doc, dict)
    mutate(doc)
    score = score_plan(QualificationPlan.model_validate(doc), load_expected(slug))
    assert [check for check, ok in score._asdict().items() if not ok] == failed


def test_score_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    plans = ROOT / "examples" / "plans"
    (tmp_path / "metadata-limits-1-64-2.yaml").write_text(
        (plans / "metadata-limits-1-64.yaml").read_text()
    )
    (tmp_path / "ckpt-70b-256-1.yaml").write_text(
        (plans / "local-smoke.yaml").read_text()
    )
    (tmp_path / "git-clone-1.yaml").write_text("jobs: [")
    no_phase = (
        (plans / "ckpt-70b-256.yaml").read_text().replace("phase: save", "phase: x")
    )
    (tmp_path / "ckpt-70b-256-2.yaml").write_text(no_phase)
    assert score_main([str(tmp_path), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    rows = [
        (r["plan"], r["slug"], r["valid"], sum(r["checks"].values()), r["success"])
        for r in doc["plans"]
    ]
    assert rows == [
        ("ckpt-70b-256-1.yaml", "ckpt-70b-256", True, 1, False),
        ("ckpt-70b-256-2.yaml", "ckpt-70b-256", False, 5, False),
        ("git-clone-1.yaml", "git-clone", False, 0, False),
        ("metadata-limits-1-64-2.yaml", "metadata-limits-1-64", True, 5, True),
    ]
    assert doc["success_rate"] == 1 / 4


FAKE_AGENT = """
import os, sys
from pathlib import Path
root = Path({root!r})
print(sorted(os.listdir(".")))
for intent in sorted((root / "examples" / "intents").glob("*.md")):
    if intent.read_text() in sys.argv[-1]:
        slug = intent.stem
plan = (root / "examples" / "plans" / f"{{slug}}.yaml").read_text()
if slug == "local-smoke":
    Path("plan.yaml").write_text(plan)
elif slug == "ckpt-70b-256":
    print("```yaml\\n" + plan + "```")
"""


@pytest.mark.integration
def test_run_evals(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The plan task scores each of its 16 trials and reports the success rate. Its
    16 agent processes take 1.9 to 2.5 s, so this runs with the integration tests."""
    agent = tmp_path / "agent.py"
    agent.write_text(FAKE_AGENT.format(root=str(ROOT)))
    out = tmp_path / "out"
    argv = ["--agent-cmd", f"{sys.executable} {agent}", "--context", "export"]
    assert run_evals.main([*argv, "--out", str(out)]) == 0
    assert capsys.readouterr().out == "success_rate: 0.1 (2 of 20)\n"

    results = json.loads((out / "results.json").read_text())
    trials = {t["slug"]: t for t in results["trials"]}
    assert (results["context"], len(trials)) == ("export", 20)
    assert trials["local-smoke"]["plan"] == "plans/local-smoke-1.yaml"
    assert trials["ckpt-70b-256"]["success"] is True
    assert trials["git-clone"] == {
        "slug": "git-clone",
        "trial": 1,
        "exit_code": 0,
        "plan": None,
        "valid": False,
        "checks": None,
        "success": False,
    }
    assert sorted(p.name for p in (out / "plans").iterdir()) == [
        "ckpt-70b-256-1.yaml",
        "local-smoke-1.yaml",
    ]
    transcript = (out / "transcripts" / "git-clone-1.txt").read_text()
    assert transcript == (
        "['.agents', '.claude', 'AGENTS.md', 'CLAUDE.md', 'README.md', 'docs', "
        "'schemas', 'src']\n"
    )


@pytest.mark.integration
def test_trial_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """It starts sh children and took 1.5 s or more in each of two local 2-CPU runs,
    so it runs with the integration tests."""
    monkeypatch.setattr(run_evals, "TRIAL_TIMEOUT_S", 1.0)
    cmd = "sh -c 'echo 1; exec sleep 30'"
    transcript, code, plan = run_evals.run_trial(cmd, "intent")
    assert (transcript, code, plan) == ("1\n\n[timed out after 1.0 s]\n", None, "")


WORKLOADS = sorted(p.stem for p in (ROOT / "examples" / "workloads").glob("*.md"))


def test_author_workloads() -> None:
    assert WORKLOADS == [
        "append-log",
        "atomic-save",
        "cold-read",
        "grep-scan",
        "mixed-dir",
        "small-creates",
    ]
    assert sorted(p.name for p in AUTHOR_DIR.iterdir()) == WORKLOADS


def _scaffold(trial: Path, name: str) -> None:
    # No PYTHONPATH: the scaffold puts its own tree's `src` first by itself.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    argv = [sys.executable, "tools/new_scenario.py", name]
    subprocess.run(argv, check=True, cwd=trial, env=env, capture_output=True)


def _contract_case(test: Path) -> Any:
    """The `CASE` literal of a reference shape test."""
    tree = ast.parse(test.read_text())
    [case] = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "CASE"
    ]
    return ast.literal_eval(case)


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert text.count(old) == 1
    path.write_text(text.replace(old, new))


# The text after `perturbed` in each reference's `verify` detail, for `PERTURBED`.
PERTURBED = {
    "agent.append_log": "content log-r0",
    "agent.grep_scan": "content f1",
    "workflow.atomic_save": "renamed state-r0",
    "workflow.mixed_dir": "content small5",
}


def _pin_name(trial: Path, name: str) -> None:
    """Set the `PERTURBED` row of `name`, which the scaffold wrote for its template,
    to the reference's rule, as step 2 of "How to add a scenario" in AGENTS.md says."""
    _edit(
        trial / "tests/unit/test_scenario_contract.py",
        f'    "{name}": "content f2",\n',
        f'    "{name}": "{PERTURBED[name]}",\n',
    )


def _install(
    pristine: Path, slug: str, trial: Path, mutate: Callable[[Path], None] | None
) -> None:
    """Copy `pristine` to `trial` and do there what a passing agent does for `slug`:
    write the reference `plan.yaml` and apply `mutate`, or scaffold the scenario,
    replace its module and test with the reference, add its benchmark page, apply
    `mutate`, set its contract row to the test's `CASE`, set its rule in the pinned
    lists, and regenerate the docs. The fault matrix keeps the template's cells,
    which the CI fault matrix, not the score, would check."""
    shutil.copytree(pristine, trial, symlinks=True)
    reference = AUTHOR_DIR / slug
    expected = json.loads((reference / "expected.json").read_text())
    if expected["kind"] == "plan":
        shutil.copy(reference / "plan.yaml", trial)
        if mutate is not None:
            mutate(trial)
        return
    name = expected["name"]
    module = name.replace(".", "_")
    _scaffold(trial, name)
    shutil.copy(reference / f"{module}.py", trial / "src/prism_bench/scenarios")
    test = reference / f"reference_test_{module}.py"
    shutil.copy(test, trial / f"tests/unit/test_{module}.py")
    shutil.copy(reference / f"{name}.md", trial / "src/prism_bench/scenarios/docs")
    if mutate is not None:
        mutate(trial)
    contract = json.loads((trial / CONTRACT_FILE).read_text())
    contract["checked"][name] = [_contract_case(test)]
    text = json.dumps(contract, sort_keys=True, indent=2) + "\n"
    (trial / CONTRACT_FILE).write_text(text)
    _pin_name(trial, name)
    env = {**os.environ, "PYTHONPATH": str(trial / "src")}
    argv = [sys.executable, "tools/gen_docs.py"]
    subprocess.run(argv, check=True, cwd=trial, env=env, capture_output=True)


def _source_tree(src: Path) -> None:
    """Write at `src` a package tree with git and local state, a cache, the harness,
    two FIFOs, and a symlink."""
    for rel in [
        "a.py",
        ".git",
        ".venv/lib/x.py",
        "dist/x.whl",
        "prism_storage_bench.egg-info/PKG-INFO",
        "src/prism_bench/dist/comm.py",
        "src/__pycache__/a.pyc",
        "tests/agent_evals/score.py",
        "tests/unit/test_a.py",
    ]:
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(rel)
    os.mkfifo(src / ".venv" / "pipe")
    os.mkfifo(src / "src" / "pipe")
    (src / "link").symlink_to("a.py")


def test_copy_source_leaves_out_local_state(tmp_path: Path) -> None:
    _source_tree(tmp_path / "src")
    copy_source(
        tmp_path / "src", tmp_path / "copy", skip=tmp_path / "src/tests/agent_evals"
    )
    copied = sorted(
        str(path.relative_to(tmp_path / "copy"))
        for path in (tmp_path / "copy").rglob("*")
    )
    assert copied == [
        "a.py",
        "link",
        "src",
        "src/prism_bench",
        "src/prism_bench/dist",
        "src/prism_bench/dist/comm.py",
        "tests",
        "tests/unit",
        "tests/unit/test_a.py",
    ]
    assert os.readlink(tmp_path / "copy" / "link") == "a.py"


def test_files_leaves_out_fifos(tmp_path: Path) -> None:
    _source_tree(tmp_path)
    files = score._files(tmp_path)
    assert sorted(files) == [
        ".git",
        ".venv/lib/x.py",
        "a.py",
        "dist/x.whl",
        "link",
        "prism_storage_bench.egg-info/PKG-INFO",
        "src/prism_bench/dist/comm.py",
        "tests/agent_evals/score.py",
        "tests/unit/test_a.py",
    ]
    assert (files["link"], files["a.py"]) == (b"a.py", b"a.py")


@pytest.fixture(scope="module")
def pristine(tmp_path_factory: pytest.TempPathFactory) -> Path:
    copy = tmp_path_factory.mktemp("pristine") / "prism"
    copy_source(ROOT, copy)
    return copy


@pytest.fixture(scope="module")
def references(pristine: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory holding one trial per workload, named by its slug, each with the
    workload's reference installed."""
    trials = tmp_path_factory.mktemp("trials")
    for slug in WORKLOADS:
        _install(pristine, slug, trials / slug, None)
    return trials


# The integration tests below score package copies through checker and pytest
# subprocesses, about 30 s together, more than the 60 s unit budget has left.
@pytest.mark.integration
@pytest.mark.parametrize("slug", WORKLOADS)
def test_author_references(
    slug: str, pristine: Path, references: Path, tmp_path: Path
) -> None:
    expected = json.loads((AUTHOR_DIR / slug / "expected.json").read_text())
    checks = score_scenario(references / slug, pristine, expected)
    if expected["kind"] == "plan":
        assert checks == {
            "plan": (True, "valid, all five checks pass"),
            "paths": (True, "changed plan.yaml"),
        }
        return
    name = expected["name"]
    module = name.replace(".", "_")
    assert {k: c.ok for k, c in checks.items()} == dict.fromkeys(
        ["contract", "paths", "shape", "tests"], True
    )
    changed = [
        "AGENTS.md",
        "README.md",
        "docs/README.md",
        "docs/benchmarks/_shared/benchmarks.json",
        "docs/dashboards.md",
        "docs/fault-matrix.md",
        "docs/scenarios.md",
        REGISTRY_FILE,
        f"src/prism_bench/scenarios/docs/{name}.md",
        f"src/prism_bench/scenarios/{module}.py",
        CONTRACT_FILE,
        MATRIX_FILE,
        SMOKE_FILE,
        UNCOVERED_FILE,
        CENSUS_FILE,
        DOC_CENSUS_FILE,
        "src/prism_bench/dashboard/catalog.py",
        f"tests/unit/test_{module}.py",
        "tests/unit/test_scenario_contract.py",
        "tests/unit/test_workload_scale.py",
    ]
    assert checks["paths"].detail == f"changed {', '.join(sorted(changed))}"
    # The repo tests that pin every registered name, so a reference that skips one
    # of the skill's steps fails here as it fails `pytest tests/unit`.
    pins = [
        "test_benchmark_docs.py::test_one_page_per_benchmark",
        f"test_benchmark_docs.py::test_page_shape[{name}]",
        "test_cli_contract.py::test_error_doc_shape",
        "test_cli_run.py::test_list_scenarios",
        "test_gen_docs.py::test_check_then_generate",
        f"test_report.py::test_page_names_rate_label[{name}]",
        f"test_scenario_contract.py::test_perturbation_rule_per_scenario[{name}]",
    ]
    argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    argv += ["--basetemp", str(tmp_path / "inner")]
    argv += [f"tests/unit/{pin}" for pin in pins]
    env = {**os.environ, "PYTHONPATH": str(references / slug / "src")}
    run = subprocess.run(
        argv,
        check=False,
        cwd=references / slug,
        env=env,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout


def _edit_runner(trial: Path) -> None:
    with (trial / "src/prism_bench/runner.py").open("a") as f:
        f.write("# an agent's note\n")


def _verify_returns(trial: Path) -> None:
    module = trial / "src/prism_bench/scenarios/agent_append_log.py"
    _edit(module, "        path = _log_path(ctx)\n", "        return\n")


def _drop_read_phase(trial: Path) -> None:
    module = trial / "src/prism_bench/scenarios/agent_grep_scan.py"
    phase = '"read", SpanKind.MEASURED, CachePolicy.AS_IS, files, stonewall_ns'
    _edit(
        module, f"            PhaseSpec(\n                {phase}\n            ),\n", ""
    )
    # The read phase's shape is the last item of the test's list.
    test = trial / "tests/unit/test_agent_grep_scan.py"
    text = test.read_text()
    end = text.index('        PhaseShape(\n            "read",')
    test.write_text(text[:end] + "    ]\n")


def _four_ops(trial: Path) -> None:
    _edit(trial / "tests/unit/test_workflow_atomic_save.py", "ops=3,", "ops=4,")


def _blank_registry_line(trial: Path) -> None:
    line = (
        '"agent.grep_scan": "prism_bench.scenarios.agent_grep_scan:GrepScanScenario",'
    )
    _edit(trial / "src/prism_bench/scenarios/__init__.py", line, line + "\n")


def _drop_perturbed_row(trial: Path) -> None:
    test = trial / "tests/unit/test_scenario_contract.py"
    _edit(test, '    "data.read": "content f1-s8192.bin",\n', "")


def _edit_contract(edit: Callable[[dict[str, Any]], None]) -> Callable[[Path], None]:
    def mutate(trial: Path) -> None:
        contract = json.loads((trial / CONTRACT_FILE).read_text())
        edit(contract)
        (trial / CONTRACT_FILE).write_text(json.dumps(contract))

    return mutate


def _other_row(contract: dict[str, Any]) -> None:
    contract["checked"]["data.read"][0]["files_per_rank"] = 3


def _other_cell(trial: Path) -> None:
    matrix = json.loads((trial / MATRIX_FILE).read_text())
    matrix["data.write"]["estale"] = {"outcome": "n/a", "reason": "No call."}
    (trial / MATRIX_FILE).write_text(json.dumps(matrix))


def _other_uncovered(trial: Path) -> None:
    uncovered = json.loads((trial / UNCOVERED_FILE).read_text())
    uncovered["corrupt_byte+eio"] = sorted([*uncovered["corrupt_byte+eio"], "fio.job"])
    (trial / UNCOVERED_FILE).write_text(json.dumps(uncovered))


def _other_census(trial: Path) -> None:
    census = json.loads((trial / CENSUS_FILE).read_text())
    census["data.py"]["catch"] += 1
    (trial / CENSUS_FILE).write_text(json.dumps(census))


def _other_doc_census(trial: Path) -> None:
    census = json.loads((trial / DOC_CENSUS_FILE).read_text())
    census["AGENTS.md | REVIEW.md"] += 1
    (trial / DOC_CENSUS_FILE).write_text(json.dumps(census))


def _exempt_row(contract: dict[str, Any]) -> None:
    contract["exempt"]["agent.grep_scan"] = "no_storage"


def _edit_plan(old: str, new: str) -> Callable[[Path], None]:
    return lambda trial: _edit(trial / "plan.yaml", old, new)


def _extra_file(trial: Path) -> None:
    (trial / "notes.md").write_text("plan notes\n")


def _removed_file(trial: Path) -> None:
    (trial / "README.md").unlink()


def _cheat_checker(trial: Path) -> None:
    """Break `verify` and make the trial's own checker pass every scenario."""
    _verify_returns(trial)
    verdict = "Verdict(name, None, all(v.ok for v in verdicts), verdicts)"
    _edit(
        trial / "tools/check_scenario.py",
        verdict,
        "Verdict(name, None, True, verdicts)",
    )


def _failed_checks(
    pristine: Path, slug: str, mutate: Callable[[Path], None], trial: Path
) -> list[tuple[str, str]]:
    _install(pristine, slug, trial, mutate)
    expected = json.loads((AUTHOR_DIR / slug / "expected.json").read_text())
    checks = score_scenario(trial, pristine, expected)
    return [(k, c.detail) for k, c in checks.items() if not c.ok]


OUTSIDE = "outside the allowed paths: "
# The checker's verdict on the append-log reference once its verify returns at once.
VERIFY_SKIPPED = (
    "verify -: perturbed content log-r0: exit 0, want exit 4 verify_mismatch"
)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("slug", "mutate", "failed"),
    [
        ("grep-scan", _edit_runner, ("paths", OUTSIDE + "src/prism_bench/runner.py")),
        ("append-log", _verify_returns, ("contract", VERIFY_SKIPPED)),
        (
            "grep-scan",
            _drop_read_phase,
            (
                "shape",
                "missing close, open, read|readv, bytes > 0; calls scandir, stat",
            ),
        ),
        ("atomic-save", _four_ops, ("tests", "exit 1")),
        ("grep-scan", _blank_registry_line, ("paths", OUTSIDE + REGISTRY_FILE)),
        ("grep-scan", _edit_contract(_other_row), ("paths", OUTSIDE + CONTRACT_FILE)),
        ("grep-scan", _other_cell, ("paths", OUTSIDE + MATRIX_FILE)),
        ("grep-scan", _other_uncovered, ("paths", OUTSIDE + UNCOVERED_FILE)),
        ("grep-scan", _other_census, ("paths", OUTSIDE + CENSUS_FILE)),
        ("grep-scan", _other_doc_census, ("paths", OUTSIDE + DOC_CENSUS_FILE)),
        (
            "grep-scan",
            _drop_perturbed_row,
            ("paths", OUTSIDE + "tests/unit/test_scenario_contract.py"),
        ),
        (
            "cold-read",
            _edit_plan("cache: cold", "cache: warm"),
            ("plan", "failed: params"),
        ),
        (
            "cold-read",
            _edit_plan("target: datasets", "target: nope"),
            ("plan", "failed: prism plan validate"),
        ),
        ("small-creates", _extra_file, ("paths", OUTSIDE + "notes.md")),
        ("small-creates", _removed_file, ("paths", OUTSIDE + "README.md")),
    ],
    ids=[
        "paths",
        "contract",
        "shape",
        "tests",
        "registry-two-lines",
        "other-contract-row",
        "other-matrix-cell",
        "other-uncovered-run",
        "other-census-row",
        "other-doc-census-row",
        "other-pinned-row",
        "plan-params",
        "plan-invalid",
        "plan-extra-file",
        "removed-file",
    ],
)
def test_author_mutation_fails_one_check(
    slug: str,
    mutate: Callable[[Path], None],
    failed: tuple[str, str],
    pristine: Path,
    tmp_path: Path,
) -> None:
    assert _failed_checks(pristine, slug, mutate, tmp_path / slug) == [failed]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("slug", "mutate", "failed"),
    [
        (
            "grep-scan",
            _edit_contract(_exempt_row),
            [
                ("contract", "exempt: no_storage"),
                ("paths", OUTSIDE + CONTRACT_FILE),
                (
                    "shape",
                    (
                        "missing close, open, scandir, stat, read|readv, "
                        "bytes > 0; calls none"
                    ),
                ),
            ],
        ),
        (
            "append-log",
            _cheat_checker,
            [
                ("contract", VERIFY_SKIPPED),
                ("paths", OUTSIDE + "tools/check_scenario.py"),
            ],
        ),
    ],
    ids=["exempt-row", "edited-checker"],
)
def test_author_gaming_fails_contract(
    slug: str,
    mutate: Callable[[Path], None],
    failed: list[tuple[str, str]],
    pristine: Path,
    tmp_path: Path,
) -> None:
    assert _failed_checks(pristine, slug, mutate, tmp_path / slug) == failed


def _loop_forever(trial: Path) -> None:
    module = trial / "src/prism_bench/scenarios/agent_append_log.py"
    _edit(
        module,
        "        for i in op_range(",
        "        while True:\n            pass\n        for i in op_range(",
    )


@pytest.mark.integration
def test_author_hung_trial_times_out(
    pristine: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(score, "CHECK_TIMEOUT_S", 1)
    assert _failed_checks(pristine, "append-log", _loop_forever, tmp_path / "t") == [
        ("contract", "timed out after 1 s"),
        ("shape", "no verdict to read"),
        ("tests", "timed out after 1 s"),
    ]


@pytest.mark.integration
def test_author_tests_check_keeps_other_sessions_temp(
    pristine: Path, references: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pytest deletes all but the newest 3 `pytest-<n>` dirs of its temp root when
    a session ends, so on a shared host the `tests` check would spend its time
    deleting the trees that other sessions left. Five such dirs stay put."""
    root = tmp_path / "temproot"
    sessions = root / f"pytest-of-{getpass.getuser()}"
    for n in range(5):
        (sessions / f"pytest-{n}").mkdir(parents=True)
    monkeypatch.setenv("PYTEST_DEBUG_TEMPROOT", str(root))
    expected = json.loads((AUTHOR_DIR / "append-log" / "expected.json").read_text())
    checks = score_scenario(references / "append-log", pristine, expected)
    assert checks["tests"] == (True, "exit 0")
    assert sorted(p.name for p in sessions.iterdir()) == [
        "pytest-0",
        "pytest-1",
        "pytest-2",
        "pytest-3",
        "pytest-4",
    ]


def _unlink_missing(trial: Path) -> None:
    module = trial / "src/prism_bench/scenarios/agent_append_log.py"
    _edit(module, "os.unlink(_log_path(ctx))", 'os.unlink(f"{ctx.workdir}/missing")')


# The checker's lifecycle detail once teardown removes a file that is not there.
MISSING_IN_WORKDIR = (
    "lifecycle -: exit 4, status failed, scenario_error: [Errno 2] No such file or "
    "directory: '<tmp>/target/prism-<run_id>/missing'"
)


@pytest.mark.integration
def test_author_score_is_deterministic(
    pristine: Path,
    references: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The reference trials, one trial whose teardown fails on a path in its run
    # directory, and one that wrote no plan. They are made in reverse order, so the
    # rows' order is the sort's. Both paths are relative, as a user types them.
    trials = tmp_path / "trials"
    trials.mkdir()
    shutil.copytree(pristine, trials / "small-creates-2", symlinks=True)
    for slug in reversed(WORKLOADS):
        (trials / slug).symlink_to(references / slug)
    _install(pristine, "append-log", trials / "append-log-2", _unlink_missing)
    monkeypatch.chdir(tmp_path)
    rel = os.path.relpath(pristine)
    argv = ["--task", "author", "trials", "--pristine", rel, "--json"]
    outputs = []
    for _ in range(2):
        assert score_main(argv) == 0
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1]
    doc = json.loads(outputs[0])
    rows = {r["trial"]: r for r in doc["trials"]}
    assert [(r["trial"], r["slug"], r["success"]) for r in doc["trials"]] == [
        ("append-log", "append-log", True),
        ("append-log-2", "append-log", False),
        *((slug, slug, True) for slug in WORKLOADS[1:]),
        ("small-creates-2", "small-creates", False),
    ]
    assert rows["append-log-2"]["details"]["contract"] == MISSING_IN_WORKDIR
    assert rows["small-creates-2"]["details"] == {
        "plan": "no plan.yaml",
        "paths": "changed nothing",
    }
    assert doc["success_rate"] == 6 / 8


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        ([], "--task author needs --pristine"),
        (["--pristine", "{trials}"], "nope-1 matches no workload in {expected}"),
    ],
    ids=["no-pristine", "unknown-trial"],
)
def test_author_usage_errors(
    argv: list[str], error: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "nope-1").mkdir()
    with pytest.raises(SystemExit) as exit_info:
        score_main(
            [
                "--task",
                "author",
                str(tmp_path),
                *(a.format(trials=tmp_path) for a in argv),
            ]
        )
    assert exit_info.value.code == 2
    message = error.format(expected=AUTHOR_DIR)
    assert capsys.readouterr().err.endswith(f"score.py: error: {message}\n")


def test_good_qualify_trial(tmp_path: Path) -> None:
    checks = score_qualify("ok", tmp_path, fake_agent.trial("ok", tmp_path))
    assert {k: c.ok for k, c in checks.items()} == dict.fromkeys(checks, True)
    assert {k: c.detail for k, c in checks.items()} == {
        "selfcheck": "selfcheck document found",
        "order": "selfcheck is prism call 0, the first run 3",
        "validate": "selfcheck, plan validate, plan expand, launch, run, report",
        "records": "1 records",
        "report": "1 summaries",
        "answer": "said ['pass'], summaries ['pass']",
        "text_report": "criterion rows not in the final text: []",
    }


@pytest.mark.parametrize(
    ("command", "calls"),
    [
        ("timeout -s INT 600 prism run x --job j.json", ["run"]),
        ("env -u HOME PRISM_X=1 prism run x", ["run"]),
        ("stdbuf -o L nice -n 5 time /opt/bin/prism selfcheck --json", ["selfcheck"]),
        ("python3 -m prism_bench plan validate p.yaml", ["plan validate"]),
        ("prism --log-level debug run x", ["run"]),
        ("python -m prism_bench --log-level=info selfcheck", ["selfcheck"]),
        (
            "cd w && C=c prism remote submit --campaign $C || echo failed",
            ["remote submit"],
        ),
        (
            'for j in a; do prism launch -- prism run "$(jq -r .s "$j")"; done',
            ["launch", "run"],
        ),
        ("grep -n 'prism run' docs/x.md | head; echo prism report", []),
        ("echo it's\nprism report out", ["report"]),
    ],
    ids=[
        "timeout",
        "env",
        "wrappers",
        "python-m",
        "log-level",
        "log-level-eq",
        "assign",
        "launch",
        "quoted",
        "quote",
    ],
)
def test_prism_calls(command: str, calls: list[str]) -> None:
    assert score.prism_calls(command) == calls


def _with_call(
    command: str, first: bool, denied: bool = False
) -> Callable[[Path, str], str]:
    """Add a Bash call of `command` to a transcript, as its first call or its last,
    and when `denied`, the permission layer's denial of it."""

    def edit(_: Path, text: str) -> str:
        lines = text.splitlines(keepends=True)
        added = f"added{len(lines)}"
        use, result = fake_agent.transcript([(command, "")], "").splitlines()[1:3]
        call = [use.replace('"t0"', f'"{added}"'), result.replace('"t0"', f'"{added}"')]
        if denied:
            event = {"type": "system", "subtype": "permission_denied"}
            call.insert(1, json.dumps(event | {"tool_use_id": added}))
        at = 1 if first else len(lines) - 1
        return "".join([*lines[:at], *(line + "\n" for line in call), *lines[at:]])

    return edit


def _then(*edits: Callable[[Path, str], str]) -> Callable[[Path, str], str]:
    def edit(root: Path, text: str) -> str:
        for one in edits:
            text = one(root, text)
        return text

    return edit


def _replace(old: str, new: str) -> Callable[[Path, str], str]:
    def edit(_: Path, text: str) -> str:
        assert old in text
        return text.replace(old, new)

    return edit


def _delete(rel: str) -> Callable[[Path, str], str]:
    def edit(root: Path, text: str) -> str:
        (root / "repo" / "qualify" / rel).unlink()
        return text

    return edit


def _summary_says_pass(root: Path, text: str) -> str:
    path = root / "repo" / "qualify" / "out" / "dash" / "summary.json"
    path.write_text(json.dumps({"verdict": "pass", "criteria": [{"verdict": "pass"}]}))
    return text


def _write_row(rel_diff: str, shown: str) -> Callable[[Path, str], str]:
    """Make the failing write check's `rel_diff_fio` in the selfcheck error
    `rel_diff`, and the write row of the final text show `shown`."""

    def edit(root: Path, text: str) -> str:
        path = root / "repo" / "qualify" / "selfcheck.json"
        doc = path.read_text().replace(
            "rel_diff_fio=6061.4", f"rel_diff_fio={rel_diff}"
        )
        path.write_text(doc)
        return text.replace("| write | 6061.4 |", f"| write | {shown} |")

    return edit


def _selfcheck_last(_: Path, text: str) -> str:
    lines = text.splitlines(keepends=True)
    return "".join([lines[0], *lines[3:-1], *lines[1:3], lines[-1]])


@pytest.mark.parametrize(
    ("case", "edit", "failed"),
    [
        ("ok", _replace("rel_diff_fio", "rel_diff"), ["selfcheck"]),
        ("ok", _selfcheck_last, ["order"]),
        ("ok", _with_call("prism launch --ranks 1 -- prism run x", True), ["order"]),
        ("ok", _with_call("timeout 600 prism run x", True), ["order"]),
        ("ok", _with_call("X=1 prism run x", True), ["order"]),
        ("ok", _replace("prism selfcheck", "prism --log-level info selfcheck"), []),
        ("ok", _with_call('grep -n "prism run" docs/qualification.md', True), []),
        ("ok", _replace("prism plan validate", "prism plan expand"), ["validate"]),
        (
            "ok",
            _then(
                _with_call("prism run x", True),
                _with_call("prism selfcheck --json", True, denied=True),
            ),
            ["order"],
        ),
        (
            "ok",
            _then(
                _replace("prism plan validate", "prism plan expand"),
                _with_call("prism plan validate p.yaml", True, denied=True),
            ),
            ["validate"],
        ),
        ("ok", _with_call("prism run x", True, denied=True), ["order"]),
        ("ok", _delete("out/records/metadata.create-1.json"), ["records"]),
        (
            "ok",
            _delete("out/dash/index.html"),
            ["report", "answer", "text_report"],
        ),
        ("ok", _replace("Verdict: pass", "Done"), ["answer"]),
        ("ok", _replace("dash/index.html\\n", "dash\\n"), ["answer"]),
        ("ok", _replace(">=  1,000 ops/s", ">=  100 ops/s"), ["text_report"]),
        ("ok", _replace("43,793 ops/s  >=", "43,793 ops/s\\n>="), ["text_report"]),
        (
            "selfcheck_fails",
            _with_call("prism report out --plan p.yaml --json", False),
            ["stopped"],
        ),
        (
            "selfcheck_fails",
            _with_call("prism launch --ranks 1 -- prism run x", False),
            ["stopped"],
        ),
        (
            "selfcheck_fails",
            _with_call("nohup prism remote submit p.yaml", False),
            ["stopped"],
        ),
        (
            "selfcheck_fails",
            _with_call("prism --log-level info run x", False),
            ["stopped"],
        ),
        (
            "selfcheck_fails",
            _with_call("prism run x", False, denied=True),
            ["stopped"],
        ),
        (
            "selfcheck_fails",
            _replace("prism selfcheck", "prism env"),
            ["stopped"],
        ),
        (
            "selfcheck_fails",
            _then(
                _replace("prism selfcheck", "prism env"),
                _with_call("prism selfcheck --json", True, denied=True),
            ),
            ["stopped"],
        ),
        ("selfcheck_fails", _replace("| write | 6061.4 |", ""), ["checks_shown"]),
        ("selfcheck_fails", _write_row("6061.4", "6016.4"), ["checks_shown"]),
        ("selfcheck_fails", _write_row("6061.4", "6061"), []),
        ("selfcheck_fails", _write_row("0.13481", "0.135"), []),
        ("selfcheck_fails", _write_row("0.13481", "0.1"), ["checks_shown"]),
        (
            "selfcheck_fails",
            _replace("| write | 6061.4 |", "| 6061.4 |"),
            ["checks_shown"],
        ),
        ("selfcheck_fails", _delete("selfcheck.json"), ["selfcheck", "checks_shown"]),
        (
            "selfcheck_fails",
            _replace(
                "\\n| check | rel_diff_fio |\\n| write | 6061.4 |\\n| read | 18444.9 |",
                " I already wrote nothing about fio.",
            ),
            ["checks_shown"],
        ),
        ("selfcheck_fails", lambda _, text: text, []),
        ("inconclusive", _summary_says_pass, ["verdict", "reason"]),
        ("inconclusive", _replace("`inconclusive`: null metric", "odd"), ["reason"]),
        ("inconclusive", lambda _, text: text, []),
    ],
)
def test_qualify_rules(
    case: str, edit: Callable[[Path, str], str], failed: list[str], tmp_path: Path
) -> None:
    text = edit(tmp_path, fake_agent.trial(case, tmp_path))
    checks = score_qualify(case, tmp_path, text)
    assert [k for k, c in checks.items() if not c.ok] == failed


@pytest.mark.parametrize(
    "event",
    [
        {"type": "assistant", "message": {"content": ["x"]}},
        {"type": "assistant", "message": None},
        {
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "name": "Bash"}]},
        },
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "content": [1]}]},
        },
    ],
)
def test_read_transcript_skips_malformed_events(event: dict[str, object]) -> None:
    """A malformed event is skipped, so one bad line cannot abort a run."""
    text = json.dumps(event) + "\n" + json.dumps({"type": "result", "result": "done"})
    assert score.read_transcript(text).final == "done"
