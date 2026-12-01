# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/new_scenario.py` scaffolds a scenario that passes its contract and
rejects bad names without writing. A rerun after success writes nothing, a rerun
after a failed write finishes the scaffold, and a page that tools/gen_docs.py
refuses is a `validation` error that a rerun after the fix recovers from. Its
template passes the
contract with each durability and writes the seeded stream its record names, and
an op whose write fails closes its fd and leaves no file after teardown. Each
scaffold runs in its own copy of the package tree, so the repo's own files stay
unchanged."""

import errno
import functools
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import doc_dupes
import pytest
from check_scenario import PhaseShape, run_case
from gen_docs import GENERATED
from new_scenario import NEW_FAMILY, NEXT, UNCOVERED, _replace
from pydantic import ValidationError
from scenario_template import WriteFilesParams, WriteFilesScenario
from score import copy_source

from prism_bench.clock import FakeClock
from prism_bench.dist.comm import LocalComm
from prism_bench.dist.context import RankContext
from prism_bench.errors import ScenarioError
from prism_bench.measure import Recorder, SpanKind
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.base import RunContext, VerifyContext
from prism_bench.storage.posix import IoError
from prism_bench.verdict import Held, merge, outcome

PACKAGE = Path(__file__).resolve().parents[2]
WRITTEN = [
    "docs/scenarios.md",
    "src/prism_bench/dashboard/catalog.py",
    "src/prism_bench/dashboard/run_page.py",
    "src/prism_bench/scenarios/__init__.py",
    "src/prism_bench/scenarios/demo_write_files.py",
    "src/prism_bench/scenarios/docs/demo.write_files.md",
    "tests/fixtures/boundary_census.json",
    "tests/fixtures/compound_uncovered.json",
    "tests/fixtures/fault_matrix.json",
    "tests/fixtures/scenario_contract.json",
    "tests/fixtures/smoke_params.json",
    "tests/unit/test_demo_write_files.py",
    "tests/unit/test_scenario_contract.py",
    "tests/unit/test_workload_scale.py",
    "tools/gen_docs.py",
    doc_dupes.CENSUS,
]
MODULE, TEST = WRITTEN[4], WRITTEN[11]
# The generated docs that name a new benchmark, which the scaffold's run of
# tools/gen_docs.py rewrites, so the tree passes `gen_docs.py --check` at once.
REGENERATED = [
    "AGENTS.md",
    "README.md",
    "docs/README.md",
    "docs/benchmarks/_shared/benchmarks.json",
    "docs/dashboards.md",
    "docs/fault-matrix.md",
]
FAMILY_TAIL = [
    (
        "src/prism_bench/dashboard/catalog.py: check the place and title of the "
        "family demo that the scaffold added to RAIL_FAMILIES before Controls, "
        "and its titles in FAMILIES of tools/gen_docs.py and of "
        "src/prism_bench/dashboard/run_page.py"
    ),
    "python tools/gen_docs.py",
    "node docs/benchmarks/_shared/build.mjs --all",
    "pytest -q -n auto -m 'not integration'",
]
REGISTRY_LINE = (
    '    "demo.write_files": '
    '"prism_bench.scenarios.demo_write_files:WriteFilesScenario",\n'
)
CONTRACT_ROW = (
    '    "demo.write_files": [\n      {\n        "files_per_rank": 3\n      }\n    ],\n'
)
DEMO_EXEMPTIONS = [
    "corrupt_byte+eio",
    "corrupt_byte+phase_emfile",
    "corrupt_byte+phase_rank_lost",
]


def _copy(tmp_path: Path) -> Path:
    copy = tmp_path / "prism"
    copy_source(PACKAGE, copy)
    return copy


def _run(
    copy: Path,
    *argv: str,
    src_on_path: bool = True,
    hook: Path | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run `python argv` in `copy`, optionally adding its `src` and a fault hook
    directory to `PYTHONPATH`."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    paths = [str(copy / "src")] if src_on_path else []
    if hook is not None:
        paths.append(str(hook))
    if paths:
        env["PYTHONPATH"] = os.pathsep.join(paths)
    return subprocess.run(
        [sys.executable, *argv],
        check=False,
        cwd=copy,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _scaffold(copy: Path, name: str) -> tuple[int, dict[str, Any]]:
    # No PYTHONPATH: the scaffold puts its own tree's `src` first by itself.
    done = _run(copy, "tools/new_scenario.py", name, "--json", src_on_path=False)
    doc: dict[str, Any] = json.loads(done.stdout)
    return done.returncode, doc


def _interrupt(
    copy: Path, rel: str, *, kill: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run the scaffold with its write of `rel` failed, whether by Path.write_text or
    by os.replace onto it, or with `kill` the new text cut and the process ended
    before the replace."""
    hook = copy.with_name("hook")
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(f"""\
import errno, os
from pathlib import Path

target = Path({str((copy / rel).resolve())!r})
real_write, real_replace = Path.write_text, os.replace

def interrupt(path):
    if {kill!r}:
        real_write(path, "cut")
        os.write(2, b"planted stop before replace\\n")
        os._exit(91)
    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))

def write(path, text, *args, **kwargs):
    if path == target:
        interrupt(path)
    return real_write(path, text, *args, **kwargs)

def replace(src, dst, *args, **kwargs):
    if Path(dst) == target:
        interrupt(Path(src))
    return real_replace(src, dst, *args, **kwargs)

Path.write_text, os.replace = write, replace
""")
    return _run(
        copy,
        "tools/new_scenario.py",
        "demo.write_files",
        "--json",
        src_on_path=False,
        hook=hook,
    )


def _digests(copy: Path) -> dict[str, str]:
    return {
        str(path.relative_to(copy)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(copy.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def _assert_matches_clean(copy: Path, tmp_path: Path) -> None:
    clean = _copy(tmp_path / "clean")
    code, doc = _scaffold(clean, "demo.write_files")
    assert (code, doc["written"]) == (0, sorted(WRITTEN + REGENERATED))
    assert _digests(copy) == _digests(clean)


def _demo_exemptions(copy: Path) -> list[str]:
    rows = json.loads((copy / "tests/fixtures/compound_uncovered.json").read_text())
    return sorted(
        fault
        for fault, names in rows.items()
        for name in names
        if name == "demo.write_files"
    )


@pytest.mark.integration
def test_scaffold_passes_contract(tmp_path: Path) -> None:
    """The scaffold of demo.write_files writes and registers it, and it passes its
    contract and ruff. The scaffold, the checker, and ruff each run in a fresh
    Python over a copy of the package, 2.6 s on CI, so this runs with the
    integration tests."""
    copy = _copy(tmp_path)
    code, doc = _scaffold(copy, "demo.write_files")
    assert (code, doc["scenario"], doc["module"], doc["written"]) == (
        0,
        "demo.write_files",
        MODULE,
        sorted(WRITTEN + REGENERATED),
    )
    assert doc["next"][0] == (
        "src/prism_bench/scenarios/demo_write_files.py: write the workload in the "
        "template's place, fit the row of demo.write_files in "
        "tests/fixtures/scenario_contract.json and the PhaseShape in "
        "tests/unit/test_demo_write_files.py to its params, then run python "
        'tools/check_scenario.py demo.write_files --json until it prints "ok": true'
    )
    assert doc["next"][-4:] == FAMILY_TAIL
    registry = (PACKAGE / WRITTEN[3]).read_text()
    assert (copy / WRITTEN[3]).read_text() == registry.replace(
        '    "fio.job"', REGISTRY_LINE + '    "fio.job"', 1
    )
    contract = (PACKAGE / WRITTEN[9]).read_text()
    assert (copy / WRITTEN[9]).read_text() == contract.replace(
        '    "metadata.create"', CONTRACT_ROW + '    "metadata.create"', 1
    )
    smoke = (PACKAGE / WRITTEN[10]).read_text()
    assert (copy / WRITTEN[10]).read_text() == smoke.replace(
        '  "fio.job"', '  "demo.write_files": {"files_per_rank": 3},\n  "fio.job"', 1
    )
    uncovered = json.loads((PACKAGE / WRITTEN[7]).read_text())
    for fault in UNCOVERED:
        uncovered[fault] = sorted([*uncovered[fault], "demo.write_files"])
    assert json.loads((copy / WRITTEN[7]).read_text()) == uncovered
    census = json.loads((PACKAGE / WRITTEN[6]).read_text())
    census["demo_write_files.py"] = {
        "verdict": 0,
        "comm": 0,
        "catch": 0,
        "promise": 0,
        "close": 0,
        "deleted": 0,
        "floor": 0,
        "fork": 0,
        "prefix": 0,
        "result": 0,
    }
    assert json.loads((copy / WRITTEN[6]).read_text()) == census
    found = doc_dupes.census(copy)
    page_counts = {
        pair: count for pair, count in found.items() if WRITTEN[5] in pair.split(" | ")
    }
    assert page_counts
    limits = json.loads((copy / doc_dupes.CENSUS).read_text())
    previous = json.loads((PACKAGE / doc_dupes.CENSUS).read_text())
    assert limits == {**previous, **page_counts}
    assert doc_dupes.risen(found, limits) == []
    check = _run(copy, "tools/check_scenario.py", "demo.write_files", "--json")
    assert (check.returncode, json.loads(check.stdout)["ok"]) == (0, True)
    new = [MODULE, TEST, WRITTEN[3], WRITTEN[1], WRITTEN[2], WRITTEN[11], WRITTEN[12]]
    new.append(WRITTEN[13])
    for ruff in (["check"], ["format", "--check"]):
        lint = _run(copy, "-m", "ruff", *ruff, "--no-cache", *new)
        assert lint.returncode == 0, lint.stdout


@pytest.mark.integration
@pytest.mark.parametrize("fault", ["ebadf_read_only", "enosys"])
def test_scaffold_handles_flock_limits(tmp_path: Path, fault: str) -> None:
    """Each case runs the scaffold in a fresh Python over a package copy with a
    flock hook. It takes about 4 s on a shared host, so it runs with the
    integration tests."""
    copy = _copy(tmp_path)
    hook = copy.with_name("hook")
    hook.mkdir()
    (hook / "sitecustomize.py").write_text(f"""\
import errno
import fcntl
import os

real_flock = fcntl.flock

def flock(fd, operation):
    if {fault!r} == "enosys":
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS))
    if (
        operation & fcntl.LOCK_EX
        and (fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE) == os.O_RDONLY
    ):
        raise OSError(errno.EBADF, os.strerror(errno.EBADF))
    return real_flock(fd, operation)

fcntl.flock = flock
""")
    done = _run(
        copy,
        "tools/new_scenario.py",
        "demo.write_files",
        "--json",
        src_on_path=False,
        hook=hook,
    )
    assert done.returncode == 0, done.stderr
    assert done.stderr == ""
    assert json.loads(done.stdout)["written"] == sorted(WRITTEN + REGENERATED)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "label"), [("data.probe", "IOPS"), ("selftest.probe", "ops/s")]
)
def test_scaffold_in_a_known_family_adds_no_family(
    tmp_path: Path, name: str, label: str
) -> None:
    """A scenario in a family that exists writes no family registration. Each case
    runs the scaffold in a fresh Python over a copy of the package, 3.5 s on a
    shared host, so this runs with the integration tests."""
    copy = _copy(tmp_path)
    run_page = copy / "src/prism_bench/dashboard/run_page.py"
    before = run_page.read_bytes()
    code, doc = _scaffold(copy, name)
    assert code == 0
    family_files = {"tools/gen_docs.py", "src/prism_bench/dashboard/run_page.py"}
    assert family_files & set(doc["written"]) == set()
    assert run_page.read_bytes() == before
    assert "RAIL_FAMILIES" not in " ".join(doc["next"])
    page = (copy / f"src/prism_bench/scenarios/docs/{name}.md").read_text()
    assert f"shows `ops_per_s` as `{label}`" in page


@functools.cache
def _sources() -> dict[str, str]:
    """The text of each Python file under src/, tools/, and tests/, by its path in
    the package."""
    return {
        str(path.relative_to(PACKAGE)): path.read_text()
        for top in ("src", "tools", "tests")
        for path in (PACKAGE / top).rglob("*.py")
    }


def _defined(symbol: str) -> list[str]:
    """The files under src/, tools/, and tests/ that assign `symbol` at module
    level."""
    pattern = re.compile(rf"^{re.escape(symbol)}\b[^=\n]*=", re.MULTILINE)
    return sorted(
        path
        for path, text in _sources().items()
        if symbol in text and pattern.search(text)
    )


def test_next_matches_the_author_route() -> None:
    """Each registration that How to add a scenario in AGENTS.md names, a module-level
    symbol of the tree, is one that the scaffold writes or that `next` names, and
    each registration that `next` names sits in the file it names and in the route."""
    route = (PACKAGE / "AGENTS.md").read_text().split("\n## How to add a scenario\n")[1]
    route = route.split("\n## ", 1)[0]
    registrations = {
        s for s in re.findall(r"`(_?[A-Z][A-Z_]{2,})`", route) if _defined(s)
    }
    printed = " ".join([*NEXT, NEW_FAMILY])
    scaffolded = {"REGISTRY", "PERTURBED", "CASES", "HEADLINE", "CATALOG"}
    scaffolded |= {"FAMILIES", "RAIL_FAMILIES"}
    assert {
        s for s in registrations if s not in printed and s not in scaffolded
    } == set()
    misplaced: dict[str, list[str]] = {}
    for step in [*NEXT, NEW_FAMILY]:
        path, sep, what = step.partition(": ")
        if not sep or "{" in path:
            continue
        text = (PACKAGE / path).read_text()
        for symbol in re.findall(r"\b_?[A-Z][A-Z_]{3,}\b", what):
            where = [
                w
                for w in (path, "AGENTS.md")
                if symbol not in (text if w == path else route)
            ]
            if where and _defined(symbol):
                misplaced[symbol] = where
    assert misplaced == {}


@pytest.mark.integration
def test_rerun_writes_nothing(tmp_path: Path) -> None:
    """A second scaffold of the same name writes nothing and keeps the agent's
    edits, the removal of each template exemption included. Two scaffolds and a
    run of tools/gen_docs.py over a copy of the package take 8 to 10 s on a shared
    host, so this runs with the integration tests."""
    copy = _copy(tmp_path)
    code, doc = _scaffold(copy, "demo.write_files")
    assert (code, doc["written"]) == (0, sorted(WRITTEN + REGENERATED))
    assert _demo_exemptions(copy) == DEMO_EXEMPTIONS
    for rel in (MODULE, TEST):
        with (copy / rel).open("a") as f:
            f.write("# edited\n")
    path = copy / "tests/fixtures/compound_uncovered.json"
    rows = json.loads(path.read_text())
    for fault in DEMO_EXEMPTIONS:
        rows[fault].remove("demo.write_files")
    path.write_text(json.dumps(rows, indent=2) + "\n")
    gen = _run(copy, "tools/gen_docs.py")
    assert gen.returncode == 0, gen.stderr
    before = _digests(copy)
    code, doc = _scaffold(copy, "demo.write_files")
    assert (code, doc["written"], _demo_exemptions(copy)) == (0, [], [])
    assert doc["next"][-4:] == FAMILY_TAIL
    assert _digests(copy) == before


@pytest.mark.integration
def test_concurrent_scaffolds_keep_both_registrations(tmp_path: Path) -> None:
    """Two scaffold processes share a package copy. Beta waits up to 5 s after
    reading the registry and, if alpha writes during that wait, holds its stale
    write until alpha exits. The pair and four reruns take about 20 s, so this
    runs with the integration tests."""
    copy = _copy(tmp_path)
    registry = copy / "src/prism_bench/scenarios/__init__.py"
    alpha_module = registry.with_name("alpha_write_files.py")
    hook = tmp_path / "hook"
    hook.mkdir()
    beta_read = tmp_path / "beta-read"
    alpha_done = tmp_path / "alpha-done"
    (hook / "sitecustomize.py").write_text(f"""\
import os
import sys
import time
from pathlib import Path

registry = Path({str(registry)!r})
alpha_module = Path({str(alpha_module)!r})
real_read, real_replace = Path.read_text, os.replace

def wait_for(path, seconds):
    deadline = time.monotonic() + seconds
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    return path.exists()

def replace(src, dst):
    if dst == registry:
        wait_for(Path({str(alpha_done)!r}), 120)
    real_replace(src, dst)

def read_text(path, *args, **kwargs):
    text = real_read(path, *args, **kwargs)
    if path == registry:
        Path.read_text = real_read
        Path({str(beta_read)!r}).touch()
        if wait_for(alpha_module, 5):
            os.replace = replace
    return text

if Path(sys.argv[0]).name == "new_scenario.py":
    Path.read_text = read_text
""")
    with subprocess.Popen(
        [sys.executable, "tools/new_scenario.py", "beta.write_files", "--json"],
        cwd=copy,
        env={**os.environ, "PYTHONPATH": str(hook)},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as beta:
        try:
            deadline = time.monotonic() + 120
            while (
                not beta_read.exists()
                and beta.poll() is None
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            assert beta_read.exists(), "beta did not read the registry"
            alpha = _run(
                copy,
                "tools/new_scenario.py",
                "alpha.write_files",
                "--json",
                src_on_path=False,
                timeout=120,
            )
            alpha_done.touch()
            beta_stdout, beta_stderr = beta.communicate(timeout=120)
        finally:
            if beta.poll() is None:
                beta.kill()

    assert alpha.returncode == 0, alpha.stderr or alpha.stdout
    registered = registry.read_text()
    assert '    "alpha.write_files":' in registered, beta_stderr or beta_stdout
    assert '    "beta.write_files":' in registered
    assert beta.returncode == 0, beta_stderr or beta_stdout
    for _ in range(2):
        for name in ("alpha.write_files", "beta.write_files"):
            code, doc = _scaffold(copy, name)
            assert (code, doc["written"]) == (0, [])


@pytest.mark.integration
@pytest.mark.parametrize(
    "rel",
    [
        pytest.param("src/prism_bench/dashboard/run_page.py", id="run_page"),
        pytest.param("tools/gen_docs.py", id="gen_docs"),
        pytest.param("tests/fixtures/fault_matrix.json", id="fault_matrix"),
        pytest.param("tests/fixtures/compound_uncovered.json", id="uncovered"),
        pytest.param("src/prism_bench/dashboard/catalog.py", id="catalog"),
        pytest.param("src/prism_bench/scenarios/__init__.py", id="registry"),
        pytest.param("tests/fixtures/doc_dupes_census.json", id="doc_census"),
    ],
)
def test_rerun_finishes_registrations_after_a_write_fails(
    tmp_path: Path, rel: str
) -> None:
    """When a write of the scaffold fails, a rerun finishes the registrations,
    with one entry of the new family in each family table, the template's
    exemptions, its fault-matrix row, and the doc census rows of its page. Each case runs the scaffold twice, each
    time in a fresh Python over a copy of the package, 8 to 10 s on a shared host.
    The registry case also runs a clean scaffold, 15 s. So this runs with the
    integration tests."""
    copy = _copy(tmp_path)
    path = copy / rel
    before = path.read_bytes()
    interrupted = _interrupt(copy, rel)
    assert interrupted.returncode != 0, interrupted.stderr
    assert interrupted.stderr.endswith(
        f"PermissionError: [Errno 13] Permission denied: '{path.resolve()}'\n"
    ), interrupted.stderr
    assert path.read_bytes() == before
    assert not (path.parent / f".{path.name}.new-scenario.tmp").exists()
    if rel == "src/prism_bench/dashboard/catalog.py":
        index = (copy / "tools/gen_docs.py").read_text()
        assert index.count('    "demo": "Demo",\n') == 1
    code, doc = _scaffold(copy, "demo.write_files")
    family = '    ("Demo", ("demo.",)),\n'
    entries = [
        (copy / "tools/gen_docs.py").read_text().count('    "demo": "Demo",\n'),
        (copy / "src/prism_bench/dashboard/run_page.py").read_text().count(family),
        (copy / "src/prism_bench/dashboard/catalog.py").read_text().count(family),
    ]
    assert (code, entries, _demo_exemptions(copy)) == (0, [1, 1, 1], DEMO_EXEMPTIONS)
    limits = json.loads((copy / doc_dupes.CENSUS).read_text())
    assert doc_dupes.risen(doc_dupes.census(copy), limits) == []
    assert doc["next"][-4:] == FAMILY_TAIL
    matrix = json.loads((copy / "tests/fixtures/fault_matrix.json").read_text())
    assert matrix["demo.write_files"]["eio"] == {
        "outcome": "caught",
        "kind": "scenario_error",
    }
    if rel == "src/prism_bench/scenarios/__init__.py":
        _assert_matches_clean(copy, tmp_path)


@pytest.mark.integration
def test_rerun_replaces_the_temporary_file_left_by_a_kill(tmp_path: Path) -> None:
    """A writer killed between its temp write and the replace leaves the
    destination intact and a partial temp file, which the rerun reclaims. The
    stopped, resumed, and clean scaffolds run in fresh Python processes over two
    copies of the package, 16 to 17 s on a shared host, so this runs with the
    integration tests."""
    copy = _copy(tmp_path)
    rel = "tests/fixtures/scenario_contract.json"
    path = copy / rel
    before = path.read_bytes()
    stopped = _interrupt(copy, rel, kill=True)
    assert (stopped.returncode, stopped.stdout, stopped.stderr) == (
        91,
        "",
        "planted stop before replace\n",
    )
    assert path.read_bytes() == before
    temp = path.parent / f".{path.name}.new-scenario.tmp"
    assert temp.read_bytes() == b"cut"
    code, doc = _scaffold(copy, "demo.write_files")
    assert (code, rel in doc["written"], temp.exists()) == (0, True, False)
    contract = json.loads((copy / "tests/fixtures/scenario_contract.json").read_text())
    assert contract["checked"]["demo.write_files"] == [{"files_per_rank": 3}]
    _assert_matches_clean(copy, tmp_path)


def test_writes_to_two_files_of_one_dir_keep_their_own_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two scaffolds that write two files of one directory at once each leave
    their own bytes. The contract write stops before its replace, the smoke write
    runs to its replace, then the contract replace and the smoke replace run, as
    two concurrent scaffolds can interleave."""
    contract = tmp_path / "scenario_contract.json"
    smoke = tmp_path / "smoke_params.json"
    real = os.replace
    stopped: list[tuple[Path, Path]] = []

    def interleave(src: Path, dst: Path) -> None:
        if dst == contract:
            stopped.append((src, dst))
            _replace(smoke, "smoke\n")
            return
        real(*stopped[0])
        real(src, dst)

    monkeypatch.setattr(os, "replace", interleave)
    _replace(contract, "contract\n")
    assert (contract.read_text(), smoke.read_text()) == ("contract\n", "smoke\n")
    assert sorted(p.name for p in tmp_path.iterdir()) == [contract.name, smoke.name]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("rel", "plant", "detail"),
    [
        ("src/prism_bench/dashboard/catalog.py", ")", "unmatched ')'"),
        ("src/prism_bench/dashboard/common.py", ")", "unmatched ')'"),
        ("tools/gen_docs.py", ")", "unmatched ')'"),
        ("src/prism_bench/dashboard/run_page.py", ")", "unmatched ')'"),
        ("src/prism_bench/dashboard/chart_rules.py", ")", "unmatched ')'"),
        ("src/prism_bench/dashboard/glossary.py", ")", "unmatched ')'"),
        ("src/prism_bench/dashboard/explorer.py", ")", "unmatched ')'"),
        ("src/prism_bench/dashboard/page.py", ")", "unmatched ')'"),
        ("src/prism_bench/disclosure.py", ")", "unmatched ')'"),
        ("src/prism_bench/scenarios/__init__.py", ")", "unmatched ')'"),
        ("tools/scenario_boundary.py", 'raise RuntimeError("planted")', "planted"),
    ],
)
def test_broken_import_is_a_validation_error_before_any_write(
    tmp_path: Path, rel: str, plant: str, detail: str
) -> None:
    """A module that fails to import refuses the scaffold before any write. Each
    case runs the scaffold in a fresh Python over a copy of the package, 5 to 6 s
    on a shared host, so this runs with the integration tests.
    test_scaffold_passes_contract is the clean counterpart."""
    copy = _copy(tmp_path)
    with (copy / rel).open("a") as module:
        module.write(f"\n{plant}\n")
    before = _digests(copy)
    done = _run(copy, "tools/new_scenario.py", "demo.write_files", "--json")
    assert (done.returncode, done.stderr) == (2, "")
    assert json.loads(done.stdout) == {
        "error": {
            "kind": "validation",
            "message": f"cannot import {rel}: {detail}",
            "rank": None,
            "details": [],
        }
    }
    assert _digests(copy) == before


@pytest.mark.integration
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_unreadable_module_is_a_validation_error_naming_it(tmp_path: Path) -> None:
    """A module the scaffold cannot read refuses it before any write, and the
    error names that module. The scaffold runs in a fresh Python over a copy of
    the package, 5 to 6 s on a shared host, so this runs with the integration
    tests."""
    copy = _copy(tmp_path)
    rel = "src/prism_bench/dashboard/run_page.py"
    before = _digests(copy)
    (copy / rel).chmod(0)
    done = _run(copy, "tools/new_scenario.py", "demo.write_files", "--json")
    (copy / rel).chmod(0o644)
    assert (done.returncode, done.stderr) == (2, "")
    assert json.loads(done.stdout) == {
        "error": {
            "kind": "validation",
            "message": f"cannot import {rel}: Permission denied",
            "rank": None,
            "details": [],
        }
    }
    assert _digests(copy) == before


@pytest.mark.integration
def test_refused_page_is_a_validation_error_and_rerun_converges(
    tmp_path: Path,
) -> None:
    """A page that tools/gen_docs.py refuses stops the scaffold with a validation
    error, and the rerun after the fix converges. Two scaffolds and a run of
    tools/gen_docs.py over a copy of the package take 3.9 to 7.2 s on CI, so this
    runs with the integration tests."""
    copy = _copy(tmp_path)
    page = copy / "src/prism_bench/scenarios/docs/data.read.md"
    text = page.read_text()
    page.write_text(text.replace("\n## Related\n", "\n## Relatd\n"))
    code, doc = _scaffold(copy, "data.probe")
    assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
        2,
        "validation",
        (
            "tools/gen_docs.py refused the tree after the registrations: README.md: "
            "data.read.md needs `# data.read`, then ## What it tests, Why it "
            "matters, What it does, Reading the results, Run it, Related, in order; "
            "fix it, then rerun python tools/new_scenario.py data.probe"
        ),
    )
    page.write_text(text)
    code, doc = _scaffold(copy, "data.probe")
    assert (code, doc["written"]) == (0, [*REGENERATED[1:], "docs/scenarios.md"])
    check = _run(copy, "tools/gen_docs.py", "--check")
    assert (check.returncode, check.stdout) == (0, '{"drifted": []}\n')


@pytest.fixture(scope="module")
def unchanged_copy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _copy(tmp_path_factory.mktemp("usage"))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("name", "existing", "message"),
    [
        pytest.param(
            "Demo.x",
            None,
            "'Demo.x' is not <family.leaf>, as in demo.write_files",
            id="bad_name",
        ),
        pytest.param(
            "metadata.create",
            None,
            "metadata.create is registered to "
            "prism_bench.scenarios.metadata:CreateScenario",
            id="registered",
        ),
        pytest.param(
            "demo.write_files",
            "src/prism_bench/scenarios/demo_write_files.py",
            "src/prism_bench/scenarios/demo_write_files.py exists but "
            "demo.write_files is not registered",
            id="module_exists",
        ),
    ],
)
def test_usage_errors(
    unchanged_copy: Path, name: str, existing: str | None, message: str
) -> None:
    """A refused name writes nothing. The cases share one copy of the package,
    which none of them changes, and each removes the file it adds. Each case runs
    the scaffold in a fresh Python over the copy, near 2 s on CI, so they run with
    the integration tests."""
    copy = unchanged_copy
    added = [copy / existing] if existing is not None else []
    for path in added:
        path.touch()
    try:
        before = _digests(copy)
        code, doc = _scaffold(copy, name)
        assert (code, doc["error"]["kind"], doc["error"]["message"]) == (
            2,
            "usage",
            message,
        )
        assert _digests(copy) == before
    finally:
        for path in added:
            path.unlink()


@pytest.mark.integration
def test_long_name_is_formatted(tmp_path: Path) -> None:
    """The files the scaffold writes for a 40-character name pass `ruff format`.
    The scaffold and ruff each run in a fresh Python over a copy of the package,
    2.3 s on CI, so this runs with the integration tests."""
    copy = _copy(tmp_path)
    code, doc = _scaffold(copy, "demo.a_forty_character_scenario_name_here")
    assert code == 0
    files = [doc["module"], "src/prism_bench/scenarios/__init__.py"]
    files.append("tests/unit/test_demo_a_forty_character_scenario_name_here.py")
    lint = _run(copy, "-m", "ruff", "format", "--check", "--no-cache", *files)
    assert lint.returncode == 0, lint.stdout


def _register(monkeypatch: pytest.MonkeyPatch, cls: type[WriteFilesScenario]) -> str:
    # An unregistered class has no section in docs/scenarios.md, so keep it current.
    monkeypatch.setitem(GENERATED, "docs/scenarios.md", lambda text: text)
    monkeypatch.setitem(REGISTRY, cls.name, f"{cls.__module__}:{cls.__name__}")
    return cls.name


@pytest.mark.parametrize(
    ("durability", "wall_ns", "calls_per_op"),
    [
        ("fsync", 84, {"close": 1.0, "fsync": 1.0, "open": 1.0, "write": 1.0}),
        ("close", 63, {"close": 1.0, "open": 1.0, "write": 1.0}),
        ("none", 42, {"open": 1.0, "write": 1.0}),
    ],
)
def test_template_passes_each_durability(
    monkeypatch: pytest.MonkeyPatch,
    durability: str,
    wall_ns: int,
    calls_per_op: dict[str, float],
) -> None:
    name = _register(monkeypatch, WriteFilesScenario)
    verdict = run_case(name, {"files_per_rank": 3, "durability": durability})
    assert verdict.ok, [c for c in verdict.checks if c.ok is not True]
    shape = PhaseShape("write", 3, 12288, wall_ns, calls_per_op)
    assert list(verdict.phases) == [shape]


def test_template_holds_duration_s_to_the_longest_wait() -> None:
    """The template's `duration_s` holds at most `MAX_WAIT_S` seconds."""
    assert WriteFilesParams(duration_s=1_000_000).duration_s == 1_000_000
    for value in (math.nextafter(1_000_000, math.inf), 1e300):
        with pytest.raises(ValidationError):
            WriteFilesParams(duration_s=value)


class Grown(WriteFilesScenario):
    """The template, whose last file grows by one byte just before verify."""

    name: ClassVar[str] = "template.grown"

    def verify(self, ctx: VerifyContext, params: WriteFilesParams) -> None:
        fd = os.open(f"{ctx.workdir}/r0/f2", os.O_WRONLY)
        os.write(fd, bytes(self._payload) + b"x")
        os.close(fd)
        super().verify(ctx, params)


def test_template_verify_catches_a_grown_file(monkeypatch: pytest.MonkeyPatch) -> None:
    verdict = run_case(_register(monkeypatch, Grown), {"files_per_rank": 3})
    [lifecycle] = [c for c in verdict.checks if c.id == "lifecycle"]
    assert lifecycle.ok is False
    assert lifecycle.detail.startswith("exit 4, status failed, verify_mismatch: ")
    assert lifecycle.detail.endswith(
        "/r0/f2 holds 4097 bytes that differ from its 4096-byte payload"
    )


def _set_up(
    tmp_path: Path, params: WriteFilesParams
) -> tuple[WriteFilesScenario, RunContext, Callable[[], None]]:
    """The template after `setup` on rank 1 of 2 in `tmp_path`, its context, and a
    call that runs its one phase."""
    rank = replace(RankContext.resolve({}), rank=1, world_size=2)
    clock = FakeClock()
    ctx = RunContext(rank, LocalComm(), clock, lambda ns: None, tmp_path, "r")
    ctx.workdir.mkdir()
    scenario = WriteFilesScenario()
    scenario.setup(ctx, params)
    [phase] = scenario.phases(params)
    rec = Recorder(clock, rank=1, name="write", kind=SpanKind.MEASURED, t0_ns=0)
    return scenario, ctx, lambda: scenario.run_phase(phase, ctx, params, rec)


def test_template_writes_the_recorded_stream(tmp_path: Path) -> None:
    params = WriteFilesParams(files_per_rank=1, file_size=4)
    _, ctx, run_phase = _set_up(tmp_path, params)
    run_phase()
    assert ctx.data_fields == {
        "io_mode": "buffered",
        "durability": "fsync",
        "data_pattern": "seeded:1",
    }
    # The first bytes of `random.Random(1 << 32).randbytes(...)`, chunk 0 of seed 1.
    assert (ctx.workdir / "r1" / "f0").read_bytes() == bytes.fromhex("d731ed1c")


def test_template_verify_counts_the_files_a_raise_kept_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify meets EIO on the open of f0 of 3 written files and EMFILE on the
    open of f1. The EMFILE propagates, and the storage error of verify counts f0
    as unread and f1 and f2, which the raise kept unread, as skipped."""
    params = WriteFilesParams(files_per_rank=3, file_size=4096)
    scenario, ctx, run_phase = _set_up(tmp_path, params)
    run_phase()
    real, refused = os.open, {"f0": errno.EIO, "f1": errno.EMFILE}

    def refusing(path: str, flags: int, mode: int = 0o777) -> int:
        code = refused.get(os.path.basename(path))
        if code is None:
            return real(path, flags, mode)
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(os, "open", refusing)
    with pytest.raises(ScenarioError) as raised:
        scenario.verify(ctx, params)
    monkeypatch.undo()
    kept: Held = {}
    merge(kept, 1, json.loads(json.dumps(ctx.store.doc())))
    got = outcome({}, kept, [], frozenset())
    rank_dir = ctx.workdir / "r1"
    spent = (
        f"open of {rank_dir}/f1 raised EMFILE: the client ran out of file "
        "descriptors, a client limit and not a storage error; raise RLIMIT_NOFILE "
        "or fs.file-max"
    )
    faults = (
        f"verify faults: open EIO 1, first verify: open of {rank_dir}/f0 raised EIO; "
        "0 of 3 files checked"
    )
    assert (str(raised.value), got and (got.kind.value, got.message)) == (
        spent,
        ("scenario_error", faults),
    )


def test_template_closes_and_removes_a_failed_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = WriteFilesParams(files_per_rank=3, file_size=4096)
    scenario, ctx, run_phase = _set_up(tmp_path, params)
    write, fds = os.write, list[int]()

    def full_disk(fd: int, data: memoryview) -> int:
        fds.append(fd)
        if len(fds) == 1:
            return write(fd, data)
        write(fd, data[:32])
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(os, "write", full_disk)
    with pytest.raises(IoError, match="^write gave ENOSPC after 0 of 4096 bytes$"):
        run_phase()
    monkeypatch.undo()
    with pytest.raises(OSError) as closed:
        os.fstat(fds[1])
    assert (closed.value.errno, sorted(os.listdir(ctx.workdir / "r1"))) == (
        errno.EBADF,
        ["f0", "f1"],
    )
    scenario.teardown(ctx, params)
    assert os.listdir(ctx.workdir) == []
