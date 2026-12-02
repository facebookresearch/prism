# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The dependency floors in `pyproject.toml` equal the pins of the floor check in
CONTRIBUTING.md for each Python version, and its pytest lines are the floor-check
job's. The release workflow and README.md name the distribution that `pyproject.toml`
names, and CONTRIBUTING.md and CHANGELOG.md say how to install it into a venv that
holds `prism-bench`, its earlier name."""

import re
import shlex
from itertools import groupby
from pathlib import Path

import tomli
from packaging.requirements import Requirement
from support import ci_workflow

ROOT = Path(__file__).resolve().parents[2]
FLOORED = ("torch", "numpy", "fsspec")
MIGRATION = (
    "pip installs `prism-storage-bench` beside `prism-bench`, PRISM's earlier "
    "distribution name, so a venv that holds `prism-bench` can go on running the "
    "older build. To install PRISM where a venv holds `prism-bench`, either recreate "
    "the venv, as `make clean` and then `make` do, or first run "
    "`python -I -m pip uninstall prism-bench` with the python of that venv. Without "
    "`-I`, pip can pick a `prism-bench` that `PYTHONPATH` shows, refuse to remove it "
    "because it lies outside the venv, and exit 0 with the venv's copy still "
    "installed. Uninstalling `prism-bench` after PRISM is installed beside it removes "
    "the files that both distributions install, `bin/prism` among them. "
    "Installing PRISM again from the clone makes the `prism` command and "
    "`import prism_bench` work again."
)
RENAMED = (
    "- PRISM's distribution is named `prism-storage-bench`, where it was "
    "`prism-bench`, so its wheel is `prism_storage_bench-<version>-py3-none-any.whl`. "
    "The import package `prism_bench` and the `prism` command keep their names."
)


def test_every_floor_equals_its_floor_check_pin() -> None:
    project = tomli.loads((ROOT / "pyproject.toml").read_text())["project"]
    reqs = [
        req
        for extra in project["optional-dependencies"].values()
        for req in map(Requirement, extra)
        if req.name in FLOORED
    ]
    contributing = (ROOT / "CONTRIBUTING.md").read_text()
    pins = {
        python: dict(re.findall(r"'(torch|numpy|fsspec)==([\d.]+)", line))
        for python, line in re.findall(
            r"# Python (3\.\d+)\n(pip install .*)", contributing
        )
    }
    checked: set[str] = set()
    for python in re.findall(r"Python :: (3\.\d+)", "\n".join(project["classifiers"])):
        env = {"python_version": python}
        applying = [r for r in reqs if r.marker is None or r.marker.evaluate(env)]
        floors = {
            name: {str(r.specifier) for r in applying if r.name == name}
            for name in FLOORED
        }
        assert all(len(floor) == 1 for floor in floors.values()), (python, floors)
        for name, pin in pins.get(python, {}).items():
            assert floors[name] == {f">={pin}"}, (python, name)
        checked |= {str(r) for r in applying if r.name in pins.get(python, {})}
    assert checked == {str(r) for r in reqs}


def test_floor_check_lines_are_the_ci_jobs() -> None:
    """The `# Both` lines of the floor check are the floor-check job's pytest steps,
    in order, with `PRISM_TEST_NO_TORCH` where a step sets it, and without the
    shard, `PRISM_NODE`, and the timing flags that only CI's log needs."""
    contributing = (ROOT / "CONTRIBUTING.md").read_text()
    both = contributing.split("# Both\n", 1)[1].split("```", 1)[0]
    ci_only = ["--durations=10", "-o", "faulthandler_timeout=300"]
    steps = [
        s
        for s in ci_workflow.jobs()["floor-check"]["steps"]
        if s.get("run", "").startswith("pytest ")
    ]
    lines = [
        [f"{k}={v}" for k, v in s["env"].items() if k == "PRISM_TEST_NO_TORCH"]
        + [w for w in shlex.split(s["run"]) if w not in ci_only]
        for s in steps
    ]
    assert [shlex.split(line) for line in both.splitlines()] == lines
    assert len(lines) == 4


def _pip_install_wheels(run: str) -> list[str]:
    """Return the arguments that hold `.whl` after `install` in each command of `run` that
    names pip, pip3, pip3.N, `-m pip`, or `-mpip`."""
    wheels: list[str] = []
    separators = {"&&", "||", ";", "|"}
    for line in run.splitlines():
        lexer = shlex.shlex(line, posix=True, punctuation_chars="&;|")
        lexer.whitespace_split = True
        for separator, argv in groupby(lexer, separators.__contains__):
            if separator:
                continue
            args = list(argv)
            for i, arg in enumerate(args):
                if arg == "-mpip" or re.fullmatch(
                    r"pip(?:3(?:\.\d+)?)?", Path(arg).name
                ):
                    break
            else:
                continue
            args = args[i + 1 :]
            if "install" in args:
                operands = args[args.index("install") + 1 :]
                wheels.extend(arg for arg in operands if ".whl" in arg)
    return wheels


def test_release_names_the_distribution() -> None:
    """The release workflow's build job runs `test -f` on the wheel, and its install job runs
    `pip install` on it. No other command that names pip, pip3, pip3.N, `-m pip`, or
    `-mpip` installs an argument that holds `.whl`. The artifacts it uploads and downloads
    carry the distribution name of `pyproject.toml`, so renaming one side alone fails here
    and not in a release."""
    name = tomli.loads((ROOT / "pyproject.toml").read_text())["project"]["name"]
    jobs = ci_workflow.jobs(ci_workflow.WORKFLOW.with_name("release.yml"))
    steps = [step for job in jobs.values() for step in job["steps"]]
    runs = {
        (job, s["name"]): s.get("run", "")
        for job, spec in jobs.items()
        for s in spec["steps"]
        if "name" in s
    }
    check = shlex.split(runs["build", "wheel version equals the input"])
    install = runs["install", "uploaded wheel installs in a fresh venv and runs prism"]
    installs = [
        a for a in map(shlex.split, install.splitlines()) if a[1:2] == ["install"]
    ]
    artifacts = [s["with"]["name"] for s in steps if "artifact" in s.get("uses", "")]
    wheel = "dist/prism_storage_bench-${VERSION}-py3-none-any.whl"
    wheels = [arg for step in steps for arg in _pip_install_wheels(step.get("run", ""))]
    assert (name, check, installs, artifacts, wheels) == (
        "prism-storage-bench",
        ["test", "-f", wheel],
        [["$RUNNER_TEMP/venv/bin/pip", "install", wheel]],
        [
            "prism-storage-bench-${{ inputs.version }}",
            "prism-storage-bench-${{ inputs.version }}",
            "prism-storage-bench-${{ inputs.version }}-install-${{ matrix.python }}",
            "prism-storage-bench-${{ inputs.version }}",
            "prism-storage-bench-${{ inputs.version }}",
        ],
        [wheel],
    )


def test_readme_names_the_distribution() -> None:
    """README.md has one sentence that says the distribution is named, and it names the
    distribution of `pyproject.toml`."""
    name = tomli.loads((ROOT / "pyproject.toml").read_text())["project"]["name"]
    names = re.findall(
        r"\bdistribution is named `([^`\n]+)`", (ROOT / "README.md").read_text()
    )
    assert (name, names) == ("prism-storage-bench", ["prism-storage-bench"])


def test_set_up_and_the_changelog_say_how_to_leave_prism_bench() -> None:
    """The set up section of CONTRIBUTING.md, where a developer reads how to install
    PRISM, and the Unreleased section of CHANGELOG.md give the move from a venv that
    holds `prism-bench` to the distribution that `pyproject.toml` names, word for word,
    and no other paragraph of the one or entry of the other names `prism-bench` or an
    uninstall."""
    name = tomli.loads((ROOT / "pyproject.toml").read_text())["project"]["name"]
    contributing = (ROOT / "CONTRIBUTING.md").read_text()
    set_up = contributing.split("\n## Set up\n", 1)[1].split("\n## ", 1)[0]
    changelog = (ROOT / "CHANGELOG.md").read_text()
    unreleased = changelog.split("\n## Unreleased\n", 1)[1].split("\n## ", 1)[0]
    words = ("prism-bench", "uninstall")
    paragraphs = [
        p for p in re.split(r"\n\s*\n", set_up) if any(w in p.lower() for w in words)
    ]
    entries = [e for e in unreleased.splitlines() if any(w in e.lower() for w in words)]
    assert (name, paragraphs, entries) == (
        "prism-storage-bench",
        [MIGRATION],
        [f"{RENAMED} {MIGRATION}"],
    )
