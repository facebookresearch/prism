# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`make check` and every job of `.github/workflows/ci.yml` run their tools in a literal
order when stub tools that log their arguments replace the real ones, `bash` included,
and each stops at the first that fails, so a step that one gains, loses, moves, or makes
inert, such as with `|| true` or `echo`, fails this test. CI runs every job on each push
and pull request, with no step or job that a condition can skip or whose failure CI
ignores. CI's check job runs the unit suite in nine shards without the coverage floor
on every supported Python, each matrix job to its end whatever another does, and its
coverage job checks the floor on the data of all nine shards of each Python, where
`make check` runs the whole suite with the floor. The floor-check job runs in two
shards, the integration job in seven, the fault-matrix job in twelve, and the lock-model
job runs the
integration tests of `tests/unit/test_lock_model.py`, which the integration job leaves out,
in three shards. The `bash -n` loop of `make check` fails on any script that does
not parse, not only the last. Its two shellcheck lines skip only a missing shellcheck
and keep the exit code of one that runs. CI's unit, integration, and lock model suite
steps and its fault-matrix shards each fail when they take longer than the budget their
names give. `make wheel` builds the sdist and the wheel, runs `make scan-dist` on them,
and runs the installed wheel's own `prism`, which must serve the benchmark page of
every scenario. `make scan-dist` fails on a leak pattern hit in the sdist or in the
unpacked wheel, and adds no file to `dist/`. The release workflow's build job runs it
after its version check and before its checksums and upload. Its two upload jobs run
only when `publish` names their index, only from the default branch, and only after the
build and install jobs. No other job of either workflow may ask for an OIDC token. Each
upload job runs four steps and no other, once, and takes the artifact of its own run.
It hands the upload action only the sdist and the wheel of an artifact that matches
`SHA256SUMS`, and no input with which the upload passes while the index holds other
bytes under the same file names.
Each job of release.yml has the listed keys, and each of its steps equals the listed
one apart from the ref of its action, so a step that gains, loses, or changes a
command, an input, or an `env` fails a test.
`make install` stops before the venv on a Python older than 3.10. Every job of ci.yml
and release.yml names a runner label with an OS version."""

import fnmatch
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from support import ci_workflow

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ci_workflow.WORKFLOW
ASSIGNMENT = re.compile(r"^(\w+) *[?:]?= *(.*)$")
REFERENCE = re.compile(r"\$(?:\((\w+)\)|(\w)|\$)")


def _expand(text: str, variables: dict[str, str]) -> str:
    """Expand each `$(NAME)` and one-letter `$N` from the Makefile's assignments, as
    make does, and read `$$` as `$`, so a shell `"$f"` pasted from ci.yml raises
    KeyError."""
    return REFERENCE.sub(
        lambda m: "$" if m[0] == "$$" else _expand(variables[m[1] or m[2]], variables),
        text,
    )


def _check_recipe() -> list[str]:
    """The recipe lines of `check:` in the Makefile, as make hands them to the shell."""
    makefile = (ROOT / "Makefile").read_text().splitlines()
    variables = {m[1]: m[2] for line in makefile if (m := ASSIGNMENT.match(line))}
    recipe = []
    for line in makefile[makefile.index("check:") + 1 :]:
        if not line.startswith("\t"):
            break
        recipe.append(_expand(line[1:].removeprefix("@"), variables))
    return recipe


STUB = """#!/bin/sh
line="${0##*/} $*"
for name in $LOGGED_ENV; do eval "line=\\"$name=\\${$name} \\$line\\""; done
printf '%s\\n' "$line" >> "$LOG"
if [ "$line" = "$FAIL_STEP" ]; then exit 1; fi
"""
QUIET = "#!/bin/sh\n"
"""The stub of a tool that only sets up a CI runner, which logs nothing and passes."""
BASH = shutil.which("bash") or "/bin/bash"
# The `bash` that make's recipe and CI's steps call logs its call, fails as the
# stubs do, and then runs the real bash, so `bash -n` still parses each script.
BASH_STUB = STUB.replace("fi\n", f'fi\nexec {BASH} "$@"\n')


def _files(*patterns: str) -> str:
    """The paths that `patterns` match in the repository root, sorted within each
    pattern, as the shell expands them."""
    return " ".join(
        str(p.relative_to(ROOT)) for g in patterns for p in sorted(ROOT.glob(g))
    )


CHECK_STEPS = [
    "ruff check .",
    "ruff format --check .",
    "mypy --strict src tests tools",
    (
        "pytest -q -n auto -m not integration --durations=10 --cov=prism_bench "
        "--cov-report=term-missing --cov-fail-under=85"
    ),
    "python tools/gen_docs.py --check",
    "node docs/benchmarks/_shared/check.mjs",
    "python tools/check_headers.py",
    *(f"bash -n {script}" for script in _files("tools/*.sh", "tools/*/*.sh").split()),
    f"shellcheck {_files('tools/*.sh', 'tools/*/*.sh')}",
    "shellcheck -s sh "
    + " ".join(
        _files(g)
        for g in (
            "src/prism_bench/remote/scripts/*.sh",
            "tests/support/fakeslurm/*",
            "tests/support/fakeclock/date",
        )
    ),
]
"""What the stub tools log for the check, in order, with the shell's globs
expanded in the repository root."""


def _stubbed(tmp_path: Path, fail_step: str) -> tuple[Path, dict[str, str]]:
    """Return a directory of stub tools that log each call to `$LOG` and fail the
    call equal to `fail_step`, and an environment whose PATH holds only them, the
    quiet stubs of runner setup, and the few real tools CI's steps call around
    them, so no real check and no outer make's flags reach the commands."""
    bin_dir, path = tmp_path / "bin", tmp_path / "path"
    for directory in (bin_dir, path):
        directory.mkdir(exist_ok=True)
    for tool in (
        "ruff",
        "mypy",
        "pytest",
        "python",
        "shellcheck",
        "bash",
        "make",
        "coverage",
        "node",
    ):
        (bin_dir / tool).write_text(BASH_STUB if tool == "bash" else STUB)
        (bin_dir / tool).chmod(0o755)
    (bin_dir / "prism").write_text(STUB)
    (bin_dir / "prism").chmod(0o755)
    for tool in ("pip", "sudo", "conda", "grep"):
        (path / tool).write_text(QUIET)
        (path / tool).chmod(0o755)
    for tool in ("sh", "sed", "mkdir", "dirname", "timeout"):
        found = shutil.which(tool)
        assert found is not None
        if not (path / tool).exists():
            (path / tool).symlink_to(found)
    log = tmp_path / "log"
    log.unlink(missing_ok=True)
    env = {
        "PATH": f"{bin_dir}:{path}",
        "LOG": str(log),
        "FAIL_STEP": fail_step,
        "LOGGED_ENV": "",
    }
    return bin_dir, env


def _log(env: dict[str, str]) -> list[str]:
    log = Path(env["LOG"])
    return log.read_text().splitlines() if log.exists() else []


def _make_check(tmp_path: Path, fail_step: str) -> tuple[int, list[str]]:
    make = shutil.which("make")
    assert make is not None, "make check needs GNU make"
    bin_dir, env = _stubbed(tmp_path, fail_step)
    run = subprocess.run(
        [make, "-C", str(ROOT), "check", f"BIN={bin_dir}"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return run.returncode, _log(env)


def test_make_check_runs_the_check_steps_in_order(tmp_path: Path) -> None:
    assert _make_check(tmp_path, "") == (0, CHECK_STEPS)


@pytest.mark.parametrize("index", range(len(CHECK_STEPS)))
def test_make_check_stops_at_the_first_failing_step(tmp_path: Path, index: int) -> None:
    assert _make_check(tmp_path, CHECK_STEPS[index]) == (2, CHECK_STEPS[: index + 1])


def _braces(text: str) -> str:
    """`text` with each brace doubled, so the `str.format` of `_expected` and
    `_ci_job` gives back the `${{ ... }}` expressions of a step's `env` unchanged."""
    return text.replace("{", "{{").replace("}", "}}")


LEAKS_BASE = (
    "${{ github.event.pull_request.base.sha || (!github.event.created && "
    "!github.event.forced && github.event.before) || (github.ref_name != "
    "github.event.repository.default_branch && format('origin/{0}', "
    "github.event.repository.default_branch)) || '' }}"
)
"""The base of the leaks job's range: a pull request's base, the previous tip of a
push that neither creates nor rewrites its ref, the default branch for a push that
creates or rewrites another ref, and empty for one that creates or rewrites the
default branch, whose range is then every commit that HEAD reaches."""
LEAKS_HEAD = "${{ github.event.pull_request.head.sha || github.sha }}"
LEAKSCAN = "python tools/leakscan.py --denylist tools/leak_patterns.txt"
CI_JOBS = {
    "check": [
        [CHECK_STEPS[0]],
        [CHECK_STEPS[1]],
        [CHECK_STEPS[2]],
        [
            (
                "COVERAGE_FILE=.coverage.shard-{shard} PRISM_TEST_SHARD={shard}/9 "
                "PRISM_NODE=node pytest -q -n auto -m not integration --durations=10 "
                "--cov=prism_bench --cov-report="
            )
        ],
        [CHECK_STEPS[4]],
        [CHECK_STEPS[5]],
        [CHECK_STEPS[6]],
        ["python tools/check_start_here.py"],
        [step for step in CHECK_STEPS if step.startswith("bash -n ")],
        [CHECK_STEPS[-2]],
        [CHECK_STEPS[-1]],
    ],
    "coverage": [
        ["coverage combine"],
        ["coverage report --show-missing --fail-under=85"],
    ],
    "integration": [
        [
            (
                "PRISM_TEST_SHARD={shard}/7 PRISM_TEST_REQUIRE_BEDS=1 "
                "PRISM_CHROME=google-chrome pytest -q -n auto -m integration "
                "--ignore=tests/unit/test_lock_model.py --durations=10 "
                "-o faulthandler_timeout=180"
            )
        ]
    ],
    "floor-check": [
        [
            (
                "PRISM_TEST_SHARD={shard}/2 PRISM_TEST_NO_TORCH=1 PRISM_NODE=node "
                "pytest -q -n auto -m not integration --durations=10 "
                "-o faulthandler_timeout=300"
            )
        ],
        [
            (
                "PRISM_TEST_SHARD={shard}/2 pytest -q -n auto -m not integration "
                "-k torch or checkpoint or synthetic_model --durations=10 "
                "-o faulthandler_timeout=300"
            )
        ],
        [
            (
                "PRISM_TEST_SHARD={shard}/2 pytest -q "
                "tests/integration/test_checkpoint_gloo.py --durations=10 "
                "-o faulthandler_timeout=300"
            )
        ],
        [
            (
                "PRISM_TEST_SHARD={shard}/2 pytest -q -m integration "
                "tests/unit/test_checkpoint.py --durations=10 "
                "-o faulthandler_timeout=300"
            )
        ],
    ],
    "smoke": [["python tools/smoke.py --target {temp}/target --out {temp}/smoke"]],
    "fault-matrix": [
        [
            (
                "SHARD={shard}/12 python tools/fault_matrix.py --shard {shard}/12 "
                "--out {temp}/faults"
            )
        ]
    ],
    "wheel": [["make wheel BIN={bin}"]],
    "leaks": [
        [f"{LEAKSCAN} ."],
        [
            _braces(
                f"HEAD={LEAKS_HEAD} BASE={LEAKS_BASE} "
                f"{LEAKSCAN} --git {LEAKS_BASE}..{LEAKS_HEAD} ."
            )
        ],
    ],
    "lock-model": [
        [
            (
                "PRISM_TEST_SHARD={shard}/3 pytest -q -n auto -m integration "
                "tests/unit/test_lock_model.py --durations=10"
            )
        ]
    ],
    "property-thorough": [
        [
            (
                "HYPOTHESIS_PROFILE=thorough pytest -q -n auto tests/property --durations=10 "
                "-o faulthandler_timeout=120"
            )
        ]
    ],
    "macos": [
        [
            (
                "pytest -q tests/unit/test_plan_model.py tests/unit/test_plan_expand.py "
                "tests/unit/test_plan_evaluate.py tests/unit/test_report.py "
                "tests/unit/test_cli_plan.py tests/unit/test_remote_exec.py "
                "tests/unit/test_remote_bundle.py tests/unit/test_remote_facts.py "
                "tests/unit/test_remote_interview.py tests/unit/test_remote_campaign.py "
                "tests/unit/test_remote_fetch.py"
            )
        ],
        ["python -m prism_bench remote --help"],
        ["prism plan validate examples/plans/local-smoke.yaml --json"],
        [
            (
                "prism report tests/fixtures/records/rate-10gbps.json "
                "--plan examples/plans/local-smoke.yaml --json"
            ),
            (
                "python -c import json, sys; print(json.load(open(sys.argv[1]))"
                '["verdict"]) {temp}/report.json'
            ),
        ],
        [
            "python -m venv {temp}/client",
            "prism --version",
            "prism list --json",
            "prism describe data.write --json",
            "prism schema record",
            "prism env --json",
            "prism plan validate examples/plans/local-smoke.yaml",
            (
                "prism report tests/fixtures/records/rate-10gbps.json "
                "--out {temp}/client-report --json"
            ),
            *(
                "python -c import json, subprocess, sys; p = subprocess.run("
                '["prism", *sys.argv[1:], "--json"], capture_output=True, text=True); '
                'assert (p.returncode, json.loads(p.stdout)["error"]["kind"]) == '
                f'(3, "missing_dependency"), p.stdout {command} --target {{temp}}/target'
                for command in ("run selftest.sleep", "selfcheck", "env")
            ),
            *(
                "python -c import json, subprocess, sys; p = subprocess.run("
                '["prism", *sys.argv[1:], "--json"], capture_output=True, text=True); '
                'assert (p.returncode, json.loads(p.stdout)["error"]["kind"]) == '
                f'(3, "missing_dependency"), p.stdout {command}'
                for command in (
                    "remote probe --exec=",
                    "remote status --site sites/local.yaml --campaign {temp}/campaign",
                )
            ),
        ],
    ],
}
"""What the stub tools log for each job of the workflow, step by step, where
`{temp}` is `RUNNER_TEMP`, `{bin}` the stubs' directory, and `{shard}` the matrix
value of that name. The steps that only set up the runner, through pip, apt-get,
conda, and the shell, log nothing."""
SUPPORTED = ["3.10", "3.11", "3.12", "3.13"]
"""The Python versions that pyproject.toml declares, each of which CI tests."""


def _ci_job(
    tmp_path: Path, job: str, fail_step: str, matrix: dict[str, object] | None = None
) -> tuple[int, list[list[str]]]:
    """Run each `run` step of CI job `job` in order with the shell Actions uses on
    Linux, stopping at the first that fails, in a tree that links every entry of
    the repository but `build`, with the matrix values of `matrix`, or of the job's
    first combination. Return the exit code and what the stubs logged for each step
    that logged anything."""
    spec = ci_workflow.jobs()[job]
    if matrix is None:
        matrix = ci_workflow.combinations(spec)[0]
    tree, temp = tmp_path / "tree", tmp_path / "runner-temp"
    for directory in (tree, temp):
        directory.mkdir()
    for entry in ROOT.iterdir():
        if entry.name != "build":
            (tree / entry.name).symlink_to(entry)
    _, env = _stubbed(
        tmp_path, fail_step.format(temp=temp, bin=tmp_path / "bin", **matrix)
    )
    env |= {
        "RUNNER_TEMP": str(temp),
        "GITHUB_ENV": str(temp / "env"),
        "GITHUB_PATH": str(temp / "path"),
    }
    logged: list[list[str]] = []
    for step in spec["steps"]:
        if "run" not in step:
            continue
        step_env = {
            k: ci_workflow.expand(v, matrix) for k, v in step.get("env", {}).items()
        }
        before = len(_log(env))
        run = subprocess.run(
            [BASH, "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]],
            cwd=tree,
            env={**env, **step_env, "LOGGED_ENV": " ".join(step_env)},
            capture_output=True,
            check=False,
        )
        if added := _log(env)[before:]:
            logged.append(added)
        if run.returncode:
            return run.returncode, logged
    return 0, logged


def _expected(
    tmp_path: Path, job: str, matrix: dict[str, object] | None = None
) -> list[list[str]]:
    if matrix is None:
        matrix = ci_workflow.combinations(ci_workflow.jobs()[job])[0]
    return [
        [
            line.format(temp=tmp_path / "runner-temp", bin=tmp_path / "bin", **matrix)
            for line in step
        ]
        for step in CI_JOBS[job]
    ]


def test_ci_jobs_are_the_listed_ones() -> None:
    assert sorted(yaml.safe_load(WORKFLOW.read_text())["jobs"]) == sorted(CI_JOBS)


JOB_MATRICES = [
    (job, matrix)
    for job in sorted(CI_JOBS)
    for matrix in ci_workflow.combinations(ci_workflow.jobs()[job])
]
"""Each job of the workflow with each combination of its matrix values."""


@pytest.mark.parametrize(("job", "matrix"), JOB_MATRICES)
def test_ci_job_runs_its_steps_in_order(
    tmp_path: Path, job: str, matrix: dict[str, object]
) -> None:
    """Every matrix job, not only the first, runs the listed steps."""
    expected = _expected(tmp_path, job, matrix)
    assert _ci_job(tmp_path, job, "", matrix) == (0, expected)


Action = tuple[str, dict[str, object]]
CHECKOUT: Action = ("actions/checkout", {})
PYTHON: Action = ("actions/setup-python", {"python-version": "{python-version}"})
PYTHON_312: Action = ("actions/setup-python", {"python-version": "3.12"})
CI_ACTIONS: dict[str, list[Action]] = {
    "check": [
        CHECKOUT,
        PYTHON,
        (
            "actions/upload-artifact",
            {
                "name": "coverage-{python-version}-{shard}",
                "path": ".coverage.shard-{shard}",
                "include-hidden-files": True,
                "if-no-files-found": "error",
                "retention-days": 1,
            },
        ),
    ],
    "coverage": [
        CHECKOUT,
        PYTHON,
        (
            "actions/download-artifact",
            {"pattern": "coverage-{python-version}-*", "merge-multiple": True},
        ),
    ],
    "integration": [CHECKOUT, PYTHON_312],
    "floor-check": [CHECKOUT, PYTHON],
    "smoke": [CHECKOUT, PYTHON_312],
    "fault-matrix": [CHECKOUT, PYTHON_312],
    "wheel": [CHECKOUT, PYTHON_312],
    "leaks": [("actions/checkout", {"fetch-depth": 0}), PYTHON_312],
    "lock-model": [CHECKOUT, PYTHON_312],
    "property-thorough": [CHECKOUT, PYTHON_312],
    "macos": [CHECKOUT, PYTHON_312],
}
"""The action, without the version tag that Dependabot bumps, and the whole `with`
of each step of each job that has either, in order, where `{NAME}` is the matrix
value of that name. `_ci_job` runs only the `run` steps, so this table is what holds
the inputs of the others."""


def _filled(value: object, fill: Callable[[str], str]) -> object:
    return fill(value) if isinstance(value, str) else value


@pytest.mark.parametrize(("job", "matrix"), JOB_MATRICES)
def test_ci_job_uses_its_actions_with_the_listed_inputs(
    job: str, matrix: dict[str, object]
) -> None:
    """Each matrix job installs the Python of its own combination, so a pinned
    `python-version` cannot test one version under every name, and checkout takes
    the commit CI was started for, with no `ref`. Only the leaks job gives checkout
    an input, `fetch-depth: 0`, since its range needs the whole history."""
    steps = ci_workflow.jobs()[job]["steps"]
    used = [
        (
            str(s.get("uses", "")).partition("@")[0],
            {
                k: _filled(v, lambda t: ci_workflow.expand(t, matrix))
                for k, v in s.get("with", {}).items()
            },
        )
        for s in steps
        if "uses" in s or "with" in s
    ]
    expected = [
        (
            action,
            {k: _filled(v, lambda t: t.format(**matrix)) for k, v in inputs.items()},
        )
        for action, inputs in CI_ACTIONS[job]
    ]
    assert used == expected


@pytest.mark.parametrize(("base", "commits"), [("", "c1"), ("b0", "b0..c1")])
def test_leaks_range_without_a_base_is_the_whole_history(
    tmp_path: Path, base: str, commits: str
) -> None:
    """The leaks job's range step scans `BASE..HEAD`, and every commit that HEAD
    reaches when BASE is empty, as it is for a push that creates or rewrites the
    default branch."""
    run = ci_workflow.jobs()["leaks"]["steps"][-1]["run"]
    _, env = _stubbed(tmp_path, "")
    done = subprocess.run(
        [BASH, "--noprofile", "--norc", "-eo", "pipefail", "-c", run],
        cwd=tmp_path,
        env={**env, "BASE": base, "HEAD": "c1"},
        capture_output=True,
        check=False,
    )
    assert (done.returncode, _log(env)) == (0, [f"{LEAKSCAN} --git {commits} ."])


def test_ci_matrices_run_every_supported_python_and_shard_to_the_end() -> None:
    """The check job runs its nine shards on each Python of pyproject.toml, the
    coverage job checks each of those Pythons, floor-check runs both of its shards on
    the oldest and newest, integration runs seven shards, fault-matrix twelve, and
    lock-model three. No
    matrix cancels its other jobs when one fails, so every version and shard
    reports."""
    project = (ROOT / "pyproject.toml").read_text()
    declared = re.findall(r'"Programming Language :: Python :: (3\.\d+)"', project)
    strategies = {
        name: job["strategy"]
        for name, job in ci_workflow.jobs().items()
        if "strategy" in job
    }
    assert (declared, strategies) == (
        SUPPORTED,
        {
            "check": {
                "fail-fast": False,
                "matrix": {
                    "python-version": SUPPORTED,
                    "shard": [1, 2, 3, 4, 5, 6, 7, 8, 9],
                },
            },
            "coverage": {"fail-fast": False, "matrix": {"python-version": SUPPORTED}},
            "integration": {
                "fail-fast": False,
                "matrix": {"shard": [1, 2, 3, 4, 5, 6, 7]},
            },
            "floor-check": {
                "fail-fast": False,
                "matrix": {"python-version": ["3.10", "3.13"], "shard": [1, 2]},
            },
            "fault-matrix": {
                "fail-fast": False,
                "matrix": {"shard": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]},
            },
            "lock-model": {"fail-fast": False, "matrix": {"shard": [1, 2, 3]}},
        },
    )


def test_ci_budget_comments_match_the_shard_counts() -> None:
    """The comment above each timed suite gives its current split."""
    source, jobs = WORKFLOW.read_text(), ci_workflow.jobs()
    for name, env, count, phrase in (
        ("check", "PRISM_TEST_SHARD", 9, "nine jobs"),
        ("integration", "PRISM_TEST_SHARD", 7, "seven jobs"),
        ("fault-matrix", "SHARD", 12, "twelve shards"),
    ):
        job = jobs[name]
        [step] = [s for s in job["steps"] if env in s.get("env", {})]
        pattern = rf"((?:^      #[^\n]*\n)+)^      - name: {re.escape(step['name'])}$"
        comment = re.search(pattern, source, re.MULTILINE)
        assert comment is not None
        assert (
            phrase in comment[1],
            step["env"][env].split("/")[-1],
            len(job["strategy"]["matrix"]["shard"]),
        ) == (True, str(count), count)
    assert not re.search(
        r"^\s*#.*(?:ran the suite in|so it ran in|so it runs in)", source, re.MULTILINE
    )


def _uses(job: dict[str, Any], action: str) -> dict[str, Any]:
    """The `with` of the one step of `job` that uses `action`."""
    [step] = [s for s in job["steps"] if s.get("uses", "").startswith(f"{action}@")]
    return dict(step["with"])


def test_coverage_job_combines_the_data_of_every_shard_of_its_python() -> None:
    """Each check job uploads the coverage file its unit suite writes, under a name of
    its own, and each coverage job downloads into one directory, for `coverage
    combine`, the files of the nine shards of its Python and of no other."""
    jobs = ci_workflow.jobs()
    [unit] = [
        s for s in jobs["check"]["steps"] if "PRISM_TEST_SHARD" in s.get("env", {})
    ]
    upload = _uses(jobs["check"], "actions/upload-artifact")
    uploads = {
        ci_workflow.expand(upload["name"], m): (
            ci_workflow.expand(upload["path"], m),
            ci_workflow.expand(unit["env"]["COVERAGE_FILE"], m),
        )
        for m in ci_workflow.combinations(jobs["check"])
    }
    download = _uses(jobs["coverage"], "actions/download-artifact")
    downloads = {
        m["python-version"]: sorted(
            fnmatch.filter(uploads, ci_workflow.expand(download["pattern"], m))
        )
        for m in ci_workflow.combinations(jobs["coverage"])
    }
    assert (uploads, downloads, download["merge-multiple"]) == (
        {
            f"coverage-{v}-{k}": (f".coverage.shard-{k}", f".coverage.shard-{k}")
            for v in SUPPORTED
            for k in (1, 2, 3, 4, 5, 6, 7, 8, 9)
        },
        {v: [f"coverage-{v}-{k}" for k in range(1, 10)] for v in SUPPORTED},
        True,
    )


@pytest.mark.parametrize(
    ("job", "step", "line"),
    [
        (job, step, line)
        for job, steps in sorted(CI_JOBS.items())
        for step, lines in enumerate(steps)
        for line in range(len(lines))
    ],
)
def test_ci_job_stops_at_the_step_that_fails(
    tmp_path: Path, job: str, step: int, line: int
) -> None:
    """A failing command fails its step, exit 1, and no later step runs."""
    expected = _expected(tmp_path, job)
    code, logged = _ci_job(tmp_path, job, CI_JOBS[job][step][line])
    assert (code, logged[:step], len(logged)) == (1, expected[:step], step + 1)
    assert logged[step][: line + 1] == expected[step][: line + 1]


ALLOWED_KEYS = {
    "workflow": {"name", "permissions", "on", "jobs"},
    "job": {"runs-on", "timeout-minutes", "strategy", "steps", "needs"},
    "step": {"name", "uses", "with", "run", "env", "timeout-minutes"},
}
"""The keys the workflow may use. Each key outside these, such as `if`,
`continue-on-error`, `shell`, `defaults`, or `working-directory`, could skip a step or
ignore its failure, or would make `_ci_job` run it otherwise than Actions. `needs`
skips its job only when a job it needs fails, which fails the run already."""


def test_ci_runs_every_job_on_push_and_pull_request() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text())
    # PyYAML reads the bare key `on` as the boolean True (YAML 1.1).
    triggers = workflow.pop(True, None)
    jobs = workflow["jobs"].values()
    unknown = {
        "workflow": set(workflow) - {"on"} - ALLOWED_KEYS["workflow"],
        "job": {k for job in jobs for k in job} - ALLOWED_KEYS["job"],
        "step": {k for job in jobs for s in job["steps"] for k in s}
        - ALLOWED_KEYS["step"],
        "strategy": {k for job in jobs for k in job.get("strategy", {})}
        - {"matrix", "fail-fast"},
    }
    assert (triggers, unknown) == (
        {"push": None, "pull_request": None},
        {"workflow": set(), "job": set(), "step": set(), "strategy": set()},
    )


def test_workflows_name_versioned_runner_labels() -> None:
    """Every job of ci.yml and release.yml names a runner label with an OS version
    and no `-latest` label, so the OS release does not change when GitHub moves a
    `-latest` label, as `ubuntu-latest` moved to ubuntu-26.04. The image behind a
    versioned label still gets new tool versions."""
    images = {
        path.name: sorted({job["runs-on"] for job in ci_workflow.jobs(path).values()})
        for path in (WORKFLOW, WORKFLOW.with_name("release.yml"))
    }
    assert images == {
        "ci.yml": ["macos-15", "ubuntu-24.04"],
        "release.yml": ["ubuntu-24.04"],
    }


@pytest.mark.parametrize(
    "step",
    ["shellcheck tools/*.sh", "shellcheck -s sh src/prism_bench/remote/scripts/*.sh"],
    ids=["tools", "remote-scripts"],
)
@pytest.mark.parametrize(
    ("shellcheck_exit", "expected"),
    [
        pytest.param(None, (0, False), id="missing"),
        pytest.param(0, (0, True), id="passes"),
        pytest.param(1, (1, True), id="fails"),
    ],
)
def test_make_check_skips_shellcheck_only_when_it_is_missing(
    tmp_path: Path, step: str, shellcheck_exit: int | None, expected: tuple[int, bool]
) -> None:
    guard = next(line for line in _check_recipe() if step in line)
    (tmp_path / "bin").mkdir()
    ran = tmp_path / "ran"
    if shellcheck_exit is not None:
        fake = tmp_path / "bin" / "shellcheck"
        fake.write_text(f"#!/bin/sh\n: > '{ran}'\nexit {shellcheck_exit}\n")
        fake.chmod(0o755)
    run = subprocess.run(
        ["/bin/sh", "-c", guard],
        cwd=tmp_path,
        env={"PATH": str(tmp_path / "bin")},
        capture_output=True,
        check=False,
    )
    assert (run.returncode, ran.exists()) == expected


@pytest.mark.parametrize(
    ("first_script", "expected"),
    [
        pytest.param("if true; then\n", 2, id="first-does-not-parse"),
        pytest.param("true\n", 0, id="both-parse"),
    ],
)
def test_make_check_fails_when_any_script_does_not_parse(
    tmp_path: Path, first_script: str, expected: int
) -> None:
    loop = next(line for line in _check_recipe() if "bash -n" in line)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "a.sh").write_text(first_script)
    (tmp_path / "tools" / "b.sh").touch()
    (tmp_path / "tools" / "c").mkdir()
    (tmp_path / "tools" / "c" / "d.sh").touch()
    run = subprocess.run(
        ["/bin/sh", "-c", loop], cwd=tmp_path, capture_output=True, check=False
    )
    assert run.returncode == expected, run.stderr


@pytest.mark.parametrize(
    ("job", "name", "tool", "took", "expected"),
    [
        (job, name, tool, budget + extra, code)
        for job, name, tool, budget in [
            ("check", "unit suite, 240 s budget", "pytest", 240),
            ("integration", "integration suite, 420 s budget", "pytest", 420),
            ("fault-matrix", "fault matrix shard, 420 s budget", "python", 420),
            ("lock-model", "lock model suite, 420 s budget", "pytest", 420),
        ]
        for extra, code in [(-budget, 0), (-2, 0), (1, 1)]
    ],
)
def test_ci_suite_fails_past_its_budget(
    tmp_path: Path, job: str, name: str, tool: str, took: int, expected: int
) -> None:
    """Each timed step fails when its tool itself takes longer than the budget its
    name gives. A shell function in front of the tool's stub advances bash's
    `SECONDS` by `took` while it runs, so a timer that starts after the tool, or does
    not time it, passes the run 1 s over budget. The run 2 s under leaves room for
    the whole seconds the real run adds."""
    [step] = [
        s for s in ci_workflow.jobs()[job]["steps"] if "budget" in s.get("name", "")
    ]
    assert step["name"] == name
    _, env = _stubbed(tmp_path, "")
    slow = f'{tool}() {{ command {tool} "$@"; SECONDS=$((SECONDS + {took})); }}\n'
    done = subprocess.run(
        [BASH, "-e", "-c", slow + step["run"]],
        cwd=ROOT,
        env=env,
        capture_output=True,
        check=False,
    )
    assert (done.returncode, len(_log(env))) == (expected, 1)


WHEEL_STEPS = [
    "rm -rf dist build/build-venv build/wheel-venv",
    "python -m venv build/build-venv",
    "pip install build",
    "python -m build --outdir dist .",
    "make scan-dist",
    "rm -rf build/dist-scan",
    "mkdir -p build/dist-scan",
    "cp dist/prism-example.tar.gz build/dist-scan/",
    "python -m zipfile -e dist/prism-example.whl build/dist-scan/wheel",
    "python tools/leakscan.py --denylist tools/leak_patterns.txt build/dist-scan",
    "python -m venv build/wheel-venv",
    "pip install dist/prism-example.whl",
    "prism --version",
    "prism list",
    "make check-pages",
    "prism list --json",
    (
        'python -c import json, sys; print(*(s["name"] for s in '
        'json.load(sys.stdin)["scenarios"]))'
    ),
    "prism describe data.read --doc",
    "prism describe metadata.stat --doc",
    "prism describe selftest.sleep --doc",
    "prism plan validate examples/plans/local-smoke.yaml",
    "rm -rf build/wheel-smoke",
    "mkdir -p build/wheel-smoke/target",
    (
        "prism run selftest.sleep --target build/wheel-smoke/target --set ops=10 "
        "--set tolerance_ns=1000000000 --out build/wheel-smoke/records"
    ),
    "prism report build/wheel-smoke/records/*.json --out build/wheel-smoke/report",
]
"""What the stub tools log for `make wheel`, in order."""
VENV = """
case "$1 $2" in
  "-m venv")
    command -p mkdir -p "$3/bin" || exit
    for tool in python pip prism; do
      command -p cp "${0%/*}/$tool" "$3/bin/$tool" || exit
    done
    ;;
  "-m build")
    command -p mkdir -p "$4" || exit
    command -p touch "$4/prism-example.tar.gz" "$4/prism-example.whl"
    ;;
  "-c "*) exec "$TEST_PYTHON" "$@" ;;
esac
"""
PRISM_DOCS = """
case "$1 $2" in
  "list --json")
    printf '%s\\n' '{"scenarios":[{"name":"data.read"},{"name":"metadata.stat"},{"name":"selftest.sleep"}]}'
    ;;
  "describe "*)
    if [ -n "${PYTHONPATH:-}" ]; then
      printf '%s\\n' '# Source tree page'
    fi
    if [ "$2:$DOC_FAULT" = "metadata.stat:heading" ]; then
      printf '%s\\n' '# Wrong title'
    fi
    printf '# %s\\n\\nBenchmark page.\\n' "$2"
    if [ "$2:$DOC_FAULT" = "metadata.stat:exit" ]; then exit 70; fi
    ;;
esac
"""


def _make_wheel(
    tmp_path: Path,
    fail_step: str,
    doc_fault: str = "",
    *,
    pythonpath: str | None = None,
) -> tuple[int, list[str]]:
    """Run `make wheel` with stubs, in a copy holding only the Makefile, so its
    build and cleanup never touch this tree."""
    copy = tmp_path / "tree"
    copy.mkdir()
    shutil.copy(ROOT / "Makefile", copy)
    bin_dir, env = _stubbed(tmp_path, fail_step)
    (bin_dir / "python").write_text(STUB + VENV)
    (bin_dir / "prism").write_text(STUB + PRISM_DOCS)
    (bin_dir / "pip").write_text(STUB)
    (bin_dir / "pip").chmod(0o755)
    make = shutil.which("make")
    assert make is not None
    for tool in ("make", "rm", "mkdir", "cp"):
        real = shutil.which(tool)
        assert real is not None
        stub = bin_dir / tool
        stub.write_text(STUB + f'exec "{real}" "$@"\n')
        stub.chmod(0o755)
    env["PATH"] += f":{Path(make).parent}:/usr/bin:/bin"
    env |= {"DOC_FAULT": doc_fault, "TEST_PYTHON": sys.executable}
    if pythonpath is not None:
        env["PYTHONPATH"] = pythonpath
    run = subprocess.run(
        [make, "wheel", f"BIN={bin_dir}", f"MAKE={bin_dir / 'make'}"],
        cwd=copy,
        env=env,
        capture_output=True,
        check=False,
    )
    return run.returncode, _log(env)


def test_make_wheel_runs_the_installed_wheel(tmp_path: Path) -> None:
    assert _make_wheel(tmp_path, "") == (0, WHEEL_STEPS)


def test_make_wheel_ignores_pythonpath_when_checking_pages(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    assert _make_wheel(tmp_path, "", pythonpath=str(source)) == (0, WHEEL_STEPS)


@pytest.mark.parametrize("index", range(len(WHEEL_STEPS)))
def test_make_wheel_stops_at_the_first_failing_step(tmp_path: Path, index: int) -> None:
    assert _make_wheel(tmp_path, WHEEL_STEPS[index]) == (2, WHEEL_STEPS[: index + 1])


@pytest.mark.parametrize("doc_fault", ["heading", "exit"])
def test_make_wheel_rejects_a_bad_page(tmp_path: Path, doc_fault: str) -> None:
    end = WHEEL_STEPS.index("prism describe metadata.stat --doc") + 1
    assert _make_wheel(tmp_path, "", doc_fault) == (2, WHEEL_STEPS[:end])


@pytest.mark.parametrize(
    ("plant", "expected", "hits"),
    [
        pytest.param("", 0, [], id="clean"),
        pytest.param("wheel", 2, [("wheel/prism_bench/page.md", 1)], id="wheel-hit"),
        pytest.param(
            "sdist",
            2,
            [("prism-example.tar.gz!prism-example/README.md", 1)],
            id="sdist-hit",
        ),
    ],
)
def test_scan_dist_reads_both_archives(
    tmp_path: Path, plant: str, expected: int, hits: list[tuple[str, int]]
) -> None:
    shutil.copy(ROOT / "Makefile", tmp_path)
    (tmp_path / "tools").mkdir()
    for tool in ("leakscan.py", "leak_patterns.txt"):
        shutil.copy(ROOT / "tools" / tool, tmp_path / "tools")
    archives = tmp_path / "dist"
    archives.mkdir()
    clean = b"PRISM benchmark page\n"
    leak = b"".join((b"/ho", b"me/zed/notes\n"))
    with zipfile.ZipFile(archives / "prism-example.whl", "w") as wheel:
        wheel.writestr("prism_bench/page.md", leak if plant == "wheel" else clean)
    with tarfile.open(archives / "prism-example.tar.gz", "w:gz") as sdist:
        member = tarfile.TarInfo("prism-example/README.md")
        data = leak if plant == "sdist" else clean
        member.size = len(data)
        sdist.addfile(member, io.BytesIO(data))

    run = subprocess.run(
        ["make", "-s", "scan-dist", f"BIN={Path(sys.executable).parent}"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == expected, run.stderr
    assert run.stdout, run.stderr
    assert [
        (hit["path"], hit["line"]) for hit in json.loads(run.stdout)["hits"]
    ] == hits
    assert sorted(p.name for p in archives.iterdir()) == [
        "prism-example.tar.gz",
        "prism-example.whl",
    ]


RELEASE = WORKFLOW.with_name("release.yml")
RELEASE_ARTIFACT = "prism-storage-bench-${{ inputs.version }}"
RELEASE_VERSION_ENV = {"VERSION": "${{ inputs.version }}"}
FROM_DEFAULT_BRANCH = (
    "github.ref == format('refs/heads/{0}', github.event.repository.default_branch)"
)
UPLOAD_ACTION = "pypa/gh-action-pypi-publish"
WHEEL = "prism_storage_bench-1.2.3-py3-none-any.whl"
SDIST = "prism_storage_bench-1.2.3.tar.gz"


def _release_steps(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Return each step of the job in order, with the ref removed from each action."""
    return [
        {**step, "uses": step["uses"].partition("@")[0]} if "uses" in step else step
        for step in job["steps"]
    ]


def test_release_build_scans_before_checksums_and_upload() -> None:
    """The build job runs the listed steps and no other, each with the listed keys and
    no other, so a step gains no command, no input, and no `env`. Its checkout takes
    no input, so it builds the commit that the run started from. It checks that the
    wheel's version equals the input and runs `make scan-dist` before it writes the
    checksums and uploads the artifact."""
    assert _release_steps(ci_workflow.jobs(RELEASE)["build"]) == [
        {"uses": "actions/checkout"},
        {"uses": "actions/setup-python", "with": {"python-version": "3.12"}},
        {"run": "pip install build"},
        {"run": "python -m build"},
        {
            "name": "wheel version equals the input",
            "env": RELEASE_VERSION_ENV,
            "run": 'test -f "dist/prism_storage_bench-${VERSION}-py3-none-any.whl"',
        },
        {"run": 'make scan-dist BIN="$(dirname "$(command -v python)")"'},
        {"run": "cd dist && sha256sum -- * > SHA256SUMS"},
        {
            "uses": "actions/upload-artifact",
            "with": {
                "name": RELEASE_ARTIFACT,
                "path": "dist/",
                "if-no-files-found": "error",
                "retention-days": 90,
            },
        },
    ]


def test_release_uploads_only_on_request_from_the_default_branch() -> None:
    """The release workflow starts only by hand, and its `publish` input is a choice
    that defaults to `none`. Each upload job runs only when `publish` names its index
    and the run started from the default branch, needs the build and install jobs,
    and names its index as its environment. No other job has a condition, and neither
    the workflow nor a job or step uses a key that could skip a step or ignore its
    failure. Each job has the listed keys and no other. The install job, which each
    upload job needs, runs the listed steps on every supported Python, each to its
    end. Each of its jobs installs the Python of its own matrix value, takes this run's
    artifact, and checks out the commit that the run started from, with no `ref`."""
    workflow = yaml.safe_load(RELEASE.read_text())
    # PyYAML reads the bare key `on` as the boolean True (YAML 1.1).
    triggers = workflow[True]
    publish = triggers["workflow_dispatch"]["inputs"]["publish"]
    jobs = workflow["jobs"]
    settings = {
        name: {key: value for key, value in job.items() if key != "steps"}
        for name, job in jobs.items()
    }
    unknown = {
        "workflow": set(workflow) - {True} - ALLOWED_KEYS["workflow"],
        "step": {k for job in jobs.values() for s in job["steps"] for k in s}
        - ALLOWED_KEYS["step"],
    }
    assert (
        list(triggers),
        {k: publish[k] for k in ("type", "options", "default")},
        settings,
        unknown,
    ) == (
        ["workflow_dispatch"],
        {"type": "choice", "options": ["none", "testpypi", "pypi"], "default": "none"},
        {
            "build": {"runs-on": "ubuntu-24.04"},
            "install": {
                "needs": "build",
                "runs-on": "ubuntu-24.04",
                "strategy": {"fail-fast": False, "matrix": {"python": SUPPORTED}},
            },
            "publish-testpypi": {
                "needs": ["build", "install"],
                "if": f"inputs.publish == 'testpypi' && {FROM_DEFAULT_BRANCH}",
                "runs-on": "ubuntu-24.04",
                "environment": "testpypi",
                "permissions": {"id-token": "write"},
            },
            "publish-pypi": {
                "needs": ["build", "install"],
                "if": f"inputs.publish == 'pypi' && {FROM_DEFAULT_BRANCH}",
                "runs-on": "ubuntu-24.04",
                "environment": "pypi",
                "permissions": {"id-token": "write"},
            },
        },
        {"workflow": set(), "step": set()},
    )
    installs = (
        'python -m venv "$RUNNER_TEMP/venv"\n'
        '"$RUNNER_TEMP/venv/bin/pip" install'
        ' "dist/prism_storage_bench-${VERSION}-py3-none-any.whl"\n'
        'test "$("$RUNNER_TEMP/venv/bin/prism" --version)" = "prism ${VERSION}"\n'
        '"$RUNNER_TEMP/venv/bin/prism" list\n'
        '"$RUNNER_TEMP/venv/bin/prism" plan validate'
        " examples/plans/local-smoke.yaml --json\n"
        '"$RUNNER_TEMP/venv/bin/pip" freeze > "freeze-${{ matrix.python }}.txt"\n'
    )
    assert _release_steps(jobs["install"]) == [
        {"uses": "actions/checkout"},
        {
            "uses": "actions/setup-python",
            "with": {"python-version": "${{ matrix.python }}"},
        },
        {
            "uses": "actions/download-artifact",
            "with": {"name": RELEASE_ARTIFACT, "path": "dist"},
        },
        {
            "name": "uploaded files match SHA256SUMS",
            "run": "cd dist && sha256sum -c SHA256SUMS",
        },
        {
            "name": "uploaded wheel installs in a fresh venv and runs prism",
            "env": RELEASE_VERSION_ENV,
            "run": installs,
        },
        {
            "uses": "actions/upload-artifact",
            "with": {
                "name": RELEASE_ARTIFACT + "-install-${{ matrix.python }}",
                "path": "freeze-${{ matrix.python }}.txt",
                "if-no-files-found": "error",
                "retention-days": 90,
            },
        },
    ]


def test_only_the_release_upload_jobs_may_ask_for_an_oidc_token() -> None:
    """Each workflow gives its jobs `contents: read` and no other permission. Only
    the two upload jobs of release.yml set permissions of their own, and they set
    `id-token: write` alone, with which the upload action asks GitHub for the OIDC
    token of Trusted Publishing."""
    granted = {}
    for path in (WORKFLOW, RELEASE):
        workflow = yaml.safe_load(path.read_text())
        granted[path.name] = (
            workflow["permissions"],
            {
                name: job["permissions"]
                for name, job in workflow["jobs"].items()
                if "permissions" in job
            },
        )
    assert granted == {
        "ci.yml": ({"contents": "read"}, {}),
        "release.yml": (
            {"contents": "read"},
            {
                "publish-testpypi": {"id-token": "write"},
                "publish-pypi": {"id-token": "write"},
            },
        ),
    }


def test_release_upload_steps_take_only_the_listed_inputs() -> None:
    """Each upload job runs four steps and no other, since every step of the job can
    ask for its OIDC token. They are the download of this run's artifact, the checksum
    step, the move of the two files, and the upload action, each with the listed keys
    and no other, so a step gains no command and no `env`. The action gets the
    directory of the two files and, for TestPyPI, that index's upload URL. The PyPI job
    names no URL, so the action uploads to PyPI. Neither job sets `skip-existing`, with
    which the upload would pass while the index holds other bytes under the same file
    names, or `password`, with which the action would not use Trusted Publishing.
    Neither job has a matrix, which would run it more than once, and no other job
    uploads."""
    steps = {
        name: (job.get("strategy"), _release_steps(job))
        for name, job in ci_workflow.jobs(RELEASE).items()
        if any(s.get("uses", "").startswith(f"{UPLOAD_ACTION}@") for s in job["steps"])
    }
    artifact = {
        "uses": "actions/download-artifact",
        "with": {"name": RELEASE_ARTIFACT, "path": "dist"},
    }
    checked = {
        "name": "artifact files match SHA256SUMS",
        "run": "cd dist && sha256sum -c SHA256SUMS",
    }
    moved = {
        "name": "only the sdist and the wheel reach the upload directory",
        "env": RELEASE_VERSION_ENV,
        "run": "mkdir upload\n"
        'mv "dist/prism_storage_bench-${VERSION}.tar.gz"'
        ' "dist/prism_storage_bench-${VERSION}-py3-none-any.whl" upload/\n',
    }
    testpypi = {
        "repository-url": "https://test.pypi.org/legacy/",
        "packages-dir": "upload",
    }
    pypi = {"packages-dir": "upload"}
    assert steps == {
        "publish-testpypi": (
            None,
            [artifact, checked, moved, {"uses": UPLOAD_ACTION, "with": testpypi}],
        ),
        "publish-pypi": (
            None,
            [artifact, checked, moved, {"uses": UPLOAD_ACTION, "with": pypi}],
        ),
    }


def _release_upload(tmp_path: Path, job: str, damaged: bool) -> tuple[int, list[str]]:
    """Run the `run` steps of release job `job` in order, as `_ci_job` runs a step,
    stopping at the first that fails, on the artifact of version 1.2.3. The artifact
    holds the sdist, the wheel, and a third file, with the `SHA256SUMS` that the build
    job's checksum step writes over them, and with `damaged` the wheel changes after
    that step. Return the exit code and the names in the directory that the upload
    action reads, which is its `packages-dir`, or `dist` when it names none."""
    jobs = ci_workflow.jobs(RELEASE)
    steps = jobs[job]["steps"]
    [checksums] = [
        s["run"] for s in jobs["build"]["steps"] if "SHA256SUMS" in s.get("run", "")
    ]
    [upload] = [s for s in steps if s.get("uses", "").startswith(f"{UPLOAD_ACTION}@")]
    built, runner = tmp_path / "build", tmp_path / "runner"
    (built / "dist").mkdir(parents=True)
    for name in (SDIST, WHEEL, "notes.txt"):
        (built / "dist" / name).write_text(name)
    shell = [BASH, "--noprofile", "--norc", "-eo", "pipefail", "-c"]
    subprocess.run([*shell, checksums], cwd=built, check=True)
    if damaged:
        (built / "dist" / WHEEL).write_text("changed")
    download = _uses(jobs[job], "actions/download-artifact")["path"]
    shutil.copytree(built / "dist", runner / download)
    code = 0
    for step in steps:
        if "run" not in step:
            continue
        env = {
            k: v.replace("${{ inputs.version }}", "1.2.3")
            for k, v in step.get("env", {}).items()
        }
        code = subprocess.run(
            [*shell, step["run"]],
            cwd=runner,
            env={"PATH": os.environ["PATH"], **env},
            capture_output=True,
            check=False,
        ).returncode
        if code:
            break
    handed = runner / upload.get("with", {}).get("packages-dir", "dist")
    return code, sorted(p.name for p in handed.iterdir()) if handed.is_dir() else []


@pytest.mark.parametrize("job", ["publish-testpypi", "publish-pypi"])
@pytest.mark.parametrize(
    ("damaged", "expected"),
    [
        pytest.param(False, (0, [WHEEL, SDIST]), id="intact"),
        pytest.param(True, (1, []), id="damaged"),
    ],
)
def test_release_upload_job_hands_over_only_a_checked_sdist_and_wheel(
    tmp_path: Path, job: str, damaged: bool, expected: tuple[int, list[str]]
) -> None:
    """The upload action gets the sdist and the wheel, and neither `SHA256SUMS` nor
    another file of the artifact. A file that differs from its line of `SHA256SUMS`
    fails the job before any file reaches the directory that the action reads."""
    assert _release_upload(tmp_path, job, damaged) == expected


OLD_PYTHON = """import sys
sys.version_info = {version} + ("final", 0)
assert sys.argv[1] == "-c", sys.argv
exec(sys.argv[2])
"""
"""A `python` that reports another version to `make install`'s check and runs nothing
else, so a venv or pip that the check let through would show in the log."""


@pytest.mark.parametrize(
    ("version", "expected"),
    [((3, 9, 18), (2, [])), ((3, 10, 0), (0, ["pip install -e .[dev]"]))],
)
def test_make_install_stops_on_a_python_before_3_10(
    tmp_path: Path, version: tuple[int, int, int], expected: tuple[int, list[str]]
) -> None:
    bin_dir, env = _stubbed(tmp_path, "")
    (bin_dir / "pip").write_text(STUB)
    (bin_dir / "pip").chmod(0o755)
    python = tmp_path / "old-python"
    python.write_text(f"#!{sys.executable}\n" + OLD_PYTHON.format(version=version))
    python.chmod(0o755)
    make = shutil.which("make")
    assert make is not None
    run = subprocess.run(
        [make, "-C", str(ROOT), "install", f"PYTHON={python}", f"BIN={bin_dir}"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (run.returncode, _log(env)) == expected, run.stderr
    assert ("PRISM needs Python 3.10 or later" in run.stderr) == (expected[0] != 0)
