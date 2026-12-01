# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The deterministic scorer of agent evals. `score_plan` runs five checks of a plan
against the expected shape of its intent in `expected/<slug>.json`, and
`score_scenario` checks one authoring trial's tree against a pristine copy and the
expected shape in `author/<slug>/expected.json`. `score_qualify` checks one
qualification trial's files and stream-json transcript. Usage:
`python tests/agent_evals/score.py PLANS [--expected DIR] [--json]` or
`python tests/agent_evals/score.py --task author TRIALS --pristine DIR
[--expected DIR] [--json]`."""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError

from prism_bench.errors import UsageError
from prism_bench.plan.expand import job_cells, load_plan, validate_plan
from prism_bench.plan.model import UNITS, Criterion, QualificationPlan
from prism_bench.scenarios import load_scenario
from prism_bench.summary import cell_text, criterion_value

EXPECTED_DIR = Path(__file__).resolve().parent / "expected"
AUTHOR_DIR = Path(__file__).resolve().parent / "author"
# What running the checker, pytest, coverage, or prism leaves in a trial, at any
# depth, as fnmatch patterns. pytest-cov's xdist workers write `.coverage.*` files
# in the working directory while other tests copy and compare the tree.
IGNORED = frozenset(
    {
        ".coverage*",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".hypothesis",
        "prism-out",
    }
)
# `.git` and the local state that `.gitignore` lists, as fnmatch patterns, which
# `copy_source` leaves out at the package root. They match only there, because
# `src/prism_bench/dist` is source.
LOCAL_STATE = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "build",
        "dist",
        "*.egg-info",
        "prism-work",
        "plan.yaml",
        "expand.json",
        "site.yaml",
        "selfcheck.json",
        "qualify",
        "out",
        "evals*",
        "demo",
        "work",
        "dash",
        "coverage.xml",
    }
)
# The entry types that a tree copy and the scorer's walk keep. Opening a FIFO
# blocks until a writer opens it, as fifo(7) says.
TREE_TYPES = (stat.S_IFDIR, stat.S_IFREG, stat.S_IFLNK)
REGISTRY_FILE = "src/prism_bench/scenarios/__init__.py"
CONTRACT_FILE = "tests/fixtures/scenario_contract.json"
MATRIX_FILE = "tests/fixtures/fault_matrix.json"
SMOKE_FILE = "tests/fixtures/smoke_params.json"
UNCOVERED_FILE = "tests/fixtures/compound_uncovered.json"
CENSUS_FILE = "tests/fixtures/boundary_census.json"
DOC_CENSUS_FILE = "tests/fixtures/doc_dupes_census.json"
# Files that pin the full scenario list, which a trial may change only by adding the
# new scenario's name.
PINNED_FILES = (
    "tests/unit/test_scenario_contract.py",
    "tests/unit/test_workload_scale.py",
    "src/prism_bench/dashboard/catalog.py",
)
# A trial whose scenario never returns would hang the whole eval. The references
# score in about 3 s on an idle host and in under 30 s on 4 CPUs at full load.
CHECK_TIMEOUT_S = 120
# The checker runs each case in a fresh `tempfile` directory, and scenarios name
# their run directories by `record.run_id`, the clock plus 32 random bits. A contract
# detail that quotes such a path names these placeholders instead.
UNSTABLE = (
    (re.compile(r"[^\s'\"]*/tmp\w{8}(?=/)"), "<tmp>"),
    (re.compile(r"[\w.]+-\d{8}T\d{6}Z-[0-9a-f]{8}"), "<run_id>"),
)


class Bound(BaseModel):
    """The values a param may take: at least `min`, at most `max`, and one of `in`.
    A list param, such as the `file_size` of `data.write`, holds when every element
    does. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    min: float | None = None
    max: float | None = None
    in_: list[Any] | None = Field(None, alias="in")

    def holds(self, value: Any) -> bool:
        """Whether `value`, a param as `model_dump(mode="json")` gives it, is inside
        the bound. Raises nothing."""
        if isinstance(value, list):
            return all(self.holds(v) for v in value)
        if self.in_ is not None and value not in self.in_:
            return False
        if self.min is None and self.max is None:
            return True
        if not isinstance(value, (int, float)):
            return False
        lo = self.min is None or value >= self.min
        return lo and (self.max is None or value <= self.max)


class ExpectedCriterion(BaseModel):
    """A criterion the plan must hold: `metric` with direction `op`. When set,
    `baseline_target` says whether every such criterion names a baseline target,
    and `vary` is the set each must list. Unknown fields fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    op: Literal[">=", "<="]
    baseline_target: bool | None = None
    vary: list[str] | None = None


class RankRange(BaseModel):
    """The smallest and largest rank count over every cell of the plan."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min: PositiveInt
    max: PositiveInt


class Expected(BaseModel):
    """The shape of a good plan for one intent: its scenario set, one entry per
    target holding the path the intent names or None, its rank range, its criteria,
    and the bounds of the params it must set, by scenario and param. Unknown fields
    fail validation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenarios: list[str]
    targets: list[str | None]
    ranks: RankRange
    criteria: list[ExpectedCriterion]
    params: dict[str, dict[str, Bound]] = {}


class Score(NamedTuple):
    """The five checks of one plan, each True when it passed."""

    scenarios: bool
    targets: bool
    ranks: bool
    criteria: bool
    params: bool


def score_plan(candidate: QualificationPlan, expected: Expected) -> Score:
    """Return the five checks of `candidate` against `expected`.

    `scenarios` holds when the set of `jobs[].scenario` and `jobs[].neighbor.scenario`
    equals `expected.scenarios`. `targets` holds when the plan has as many targets as
    `expected.targets` and each path that lists is a target path or a parent of one,
    whatever the target names. `ranks` holds when the smallest and largest rank count
    over every cell equal `expected.ranks`. `criteria` holds when the set of
    `(metric, op)` pairs equals the expected set and the criteria of each pair match
    its `baseline_target` presence and `vary` set when `expected` lists them.
    `params` holds when every cell, parsed by its scenario's `Params` model, keeps
    each bounded param inside its `Bound`, neighbors included. Each check reads only
    its own part of the plan, so one wrong part fails one check. Raises nothing.
    """
    jobs = candidate.jobs
    scenarios = {j.scenario for j in jobs}
    scenarios |= {j.neighbor.scenario for j in jobs if j.neighbor is not None}
    ranks = [r for j in jobs for _, r in job_cells(candidate, j) if r is not None]
    paths = [PurePosixPath(p) for p in candidate.targets.values() if p is not None]
    named = [PurePosixPath(p) for p in expected.targets if p is not None]
    return Score(
        scenarios=scenarios == set(expected.scenarios),
        targets=len(paths) == len(expected.targets)
        and all(any(e == p or e in p.parents for p in paths) for e in named),
        ranks=bool(ranks)
        and (min(ranks), max(ranks)) == (expected.ranks.min, expected.ranks.max),
        criteria=_criteria_hold(candidate.criteria, expected.criteria),
        params=_params_hold(candidate, expected.params),
    )


def _criteria_hold(found: list[Criterion], expected: list[ExpectedCriterion]) -> bool:
    if {(c.metric, c.op) for c in found} != {(e.metric, e.op) for e in expected}:
        return False
    for e in expected:
        same = [c for c in found if (c.metric, c.op) == (e.metric, e.op)]
        has_baseline = {c.baseline_target is not None for c in same}
        if e.baseline_target is not None and has_baseline != {e.baseline_target}:
            return False
        if e.vary is not None and any(set(c.vary) != set(e.vary) for c in same):
            return False
    return True


def _params_hold(plan: QualificationPlan, bounds: dict[str, dict[str, Bound]]) -> bool:
    cells = [
        (j.scenario, params) for j in plan.jobs for params, _ in job_cells(plan, j)
    ]
    cells += [(j.neighbor.scenario, j.neighbor.params) for j in plan.jobs if j.neighbor]
    for scenario, params in cells:
        if scenario not in bounds:
            continue
        try:
            parsed = load_scenario(scenario).Params.model_validate(params)
        except ValidationError:
            return False
        values = parsed.model_dump(mode="json")
        if not all(b.holds(values.get(k)) for k, b in bounds[scenario].items()):
            return False
    return True


def load_expected(slug: str, expected_dir: Path = EXPECTED_DIR) -> Expected:
    """Return the expected shape of intent `slug` from `expected_dir/<slug>.json`.
    Raises `OSError` when the file is missing and `ValidationError` when it is
    malformed."""
    return Expected.model_validate_json((expected_dir / f"{slug}.json").read_text())


def slug_of(stem: str, slugs: Sequence[str]) -> str | None:
    """Return the slug of `slugs` that names a plan file stem, `<slug>` or
    `<slug>-<trial>` as `run_evals.py` names it, or None. Slugs can end in digits,
    as `metadata-limits-1-64` does, so the stem is matched against known slugs."""
    for slug in slugs:
        if stem == slug or re.fullmatch(re.escape(slug) + r"-\d+", stem):
            return slug
    return None


def score_file(path: Path, expected: Expected) -> dict[str, Any]:
    """Return `{"valid", "checks", "success"}` for the plan file at `path`. `valid`
    is whether `prism plan validate` would exit 0 on it, `checks` maps each `Score`
    field to its result, and `success` holds when the plan is valid and passes all
    five. A file that does not load as a plan fails every check. Raises nothing."""
    try:
        plan = load_plan(path)
    except UsageError:
        return {
            "valid": False,
            "checks": dict.fromkeys(Score._fields, False),
            "success": False,
        }
    valid = not validate_plan(plan)
    score = score_plan(plan, expected)
    return {"valid": valid, "checks": score._asdict(), "success": valid and all(score)}


class TrialCheck(NamedTuple):
    """One check of an authoring trial: whether it passed, and what it saw."""

    ok: bool
    detail: str


def score_scenario(
    trial: Path, pristine: Path, expected: Mapping[str, Any]
) -> dict[str, TrialCheck]:
    """Return the checks of the package tree `trial` against `pristine`, the tree the
    trial started from, by name in check order. The trial succeeds when all pass.

    For `expected["kind"] == "scenario"`, naming scenario `expected["name"]` with
    module `<family>_<leaf>`:

    - `contract` runs `pristine`'s `tools/check_scenario.py` with `--root trial`, so
      the trial's own checker and fakes cannot change its score, and passes when it
      exits 0 and its verdict is `ok` and not exempt.
    - `paths` passes when every changed, added, or removed file is the module, its
      test `tests/unit/test_<module>.py`, its benchmark page, the generated
      `docs/scenarios.md`, `docs/fault-matrix.md`, `docs/dashboards.md`,
      `docs/README.md`, `README.md`, `docs/benchmarks/_shared/benchmarks.json`,
      `docs/benchmarks/index.md`,
      and `AGENTS.md`, `REGISTRY_FILE` with exactly one added line, the `REGISTRY`
      entry, `CONTRACT_FILE` with only the name's `checked` row added,
      `MATRIX_FILE` and `SMOKE_FILE` each with only the name's entry added,
      `UNCOVERED_FILE` with only the name added to some of its lists,
      `CENSUS_FILE` with only the module's row added, `DOC_CENSUS_FILE` with only
      additions or increases for pairs that include the benchmark page, or a
      `PINNED_FILES` entry whose code differs only by the
      name in a list, set, dict key, call's first argument, or comma-separated
      string. The detail lists every other path.
    - `shape` passes when the measured phases of the verdict call every
      `expected["calls"]` op and one op of each `expected["calls_any"]` group, and,
      when `expected["moves_bytes"]`, one of them moves bytes.
    - `tests` runs `pytest -q` on the module's test alone and passes on exit 0.

    Both commands run in `trial` with its `src` as `PYTHONPATH`, and each one still
    running after `CHECK_TIMEOUT_S` is killed and fails its check. pytest gets its
    own `--basetemp`, so it never deletes the old `pytest-of-<user>` directories of
    other sessions, whose size would set its run time. For
    `expected["kind"] == "plan"`, `plan` passes when `trial/plan.yaml` passes
    `score_file` against `expected["plan"]`, and `paths` allows only `plan.yaml`.
    Every detail depends only on the two trees, so two calls return equal results.
    For that, a failed checker check in the `contract` detail writes the checker's
    temporary directory as `<tmp>` and a run id as `<run_id>`. Raises nothing for
    any trial content.
    """
    # The commands run in `trial`, so a relative path would resolve against it.
    trial, pristine = trial.resolve(), pristine.resolve()
    # `paths` reads the tree before the two commands leave caches in it.
    paths = _paths_check(trial, pristine, expected)
    if expected["kind"] == "plan":
        return {
            "plan": _plan_check(trial / "plan.yaml", expected["plan"]),
            "paths": paths,
        }
    name = expected["name"]
    module = name.replace(".", "_")
    checker = str(pristine / "tools" / "check_scenario.py")
    contract = _start(trial, checker, name, "--root", str(trial), "--json")
    test = f"tests/unit/test_{module}.py"
    with tempfile.TemporaryDirectory(prefix="prism-score-") as tmp:
        basetemp = str(Path(tmp, "basetemp"))
        argv = ["-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", basetemp]
        tests = _start(trial, *argv, test)
        code, stdout = _finish(contract)
        test_code, _ = _finish(tests)
    try:
        verdict: dict[str, Any] | None = json.loads(stdout)
    except ValueError:
        verdict = None
    timed_out = TrialCheck(False, f"timed out after {CHECK_TIMEOUT_S} s")
    return {
        "contract": timed_out if code is None else _contract_check(code, verdict),
        "paths": paths,
        "shape": _shape_check(verdict, expected),
        "tests": timed_out
        if test_code is None
        else TrialCheck(test_code == 0, f"exit {test_code}"),
    }


def _start(trial: Path, *argv: str) -> subprocess.Popen[str]:
    env = {**os.environ, "PYTHONPATH": str(trial / "src")}
    return subprocess.Popen(
        [sys.executable, *argv],
        cwd=trial,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )


def _finish(proc: subprocess.Popen[str]) -> tuple[int | None, str]:
    """Return `proc`'s exit code and stdout, or None and "" once it has run for
    `CHECK_TIMEOUT_S`, when it is killed."""
    try:
        stdout, _ = proc.communicate(timeout=CHECK_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return None, ""
    return proc.returncode, stdout


def _contract_check(code: int, verdict: dict[str, Any] | None) -> TrialCheck:
    if verdict is None:
        return TrialCheck(False, f"exit {code}, no JSON verdict")
    if "error" in verdict:
        error = verdict["error"]
        return TrialCheck(False, f"exit {code}, {error['kind']}: {error['message']}")
    if verdict["exempt"] is not None:
        return TrialCheck(False, f"exempt: {verdict['exempt']}")
    checks = [c for case in verdict["cases"] for c in case["checks"]]
    if code == 0 and verdict["ok"]:
        return TrialCheck(True, f"{len(checks)} checks, none failed")
    failed = [
        f"{c['id']} {c['phase'] or '-'}: {_stable(c['detail'])}"
        for c in checks
        if c["ok"] is False
    ]
    return TrialCheck(False, "; ".join(failed) or f"exit {code}")


def _stable(detail: str) -> str:
    for pattern, placeholder in UNSTABLE:
        detail = pattern.sub(placeholder, detail)
    return detail


def _shape_check(
    verdict: dict[str, Any] | None, expected: Mapping[str, Any]
) -> TrialCheck:
    if verdict is None or "error" in verdict:
        return TrialCheck(False, "no verdict to read")
    phases = [p for case in verdict["cases"] for p in case["phases"]]
    seen = {op for p in phases for op in p["calls_per_op"]}
    missing = [op for op in expected["calls"] if op not in seen]
    missing += ["|".join(g) for g in expected["calls_any"] if not seen.intersection(g)]
    if expected["moves_bytes"] and not any(p["bytes"] > 0 for p in phases):
        missing.append("bytes > 0")
    calls = f"calls {', '.join(sorted(seen)) or 'none'}"
    if missing:
        return TrialCheck(False, f"missing {', '.join(missing)}; {calls}")
    return TrialCheck(True, calls)


def ignored(name: str) -> bool:
    """Whether a file or directory named `name` matches a pattern in `IGNORED`."""
    return any(fnmatch.fnmatch(name, pattern) for pattern in IGNORED)


def copy_source(src: Path, dest: Path, skip: Path | None = None) -> None:
    """Copy the package tree at `src` to `dest`, which must not exist, with each
    symlink copied as a link. The copy leaves out `LOCAL_STATE` at the root, every
    name in `IGNORED`, the path `skip`, and every entry that is not a directory, a
    regular file, or a symlink, such as a FIFO. Raises `OSError` when `dest` exists
    or a read fails."""

    def skipped(parent: str, names: list[str]) -> list[str]:
        local = LOCAL_STATE if Path(parent) == src else frozenset()
        return [
            name
            for name in names
            if ignored(name)
            or any(fnmatch.fnmatch(name, pattern) for pattern in local)
            or Path(parent, name) == skip
            or stat.S_IFMT(os.lstat(Path(parent, name)).st_mode) not in TREE_TYPES
        ]

    shutil.copytree(src, dest, symlinks=True, ignore=skipped)


def _files(root: Path) -> dict[str, bytes]:
    """Map every regular file and symlink under `root`, outside `IGNORED`, by
    relative POSIX path to its bytes or its link target. Other entries, such as a
    FIFO, are left out, as `copy_source` leaves them out."""
    files = {}
    for top, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not ignored(d)]
        names = [
            n
            for n in names
            if not ignored(n)
            and stat.S_IFMT(os.lstat(Path(top, n)).st_mode) in TREE_TYPES
        ]
        for name in [*names, *(d for d in dirs if os.path.islink(Path(top, d)))]:
            path = Path(top, name)
            data = (
                os.readlink(path).encode() if path.is_symlink() else path.read_bytes()
            )
            files[path.relative_to(root).as_posix()] = data
    return files


def _one_added_line(before: bytes, after: bytes) -> bool:
    """Whether `after` is `before` with one line inserted. A line that does not
    register the scenario fails `contract` instead."""
    old, new = before.splitlines(keepends=True), after.splitlines(keepends=True)
    at = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), len(old))
    return len(new) == len(old) + 1 and new[:at] + new[at + 1 :] == old


def _one_contract_row(before: bytes, after: bytes, name: str) -> bool:
    try:
        old, new = json.loads(before), json.loads(after)
        return new["checked"].pop(name, None) is not None and new == old
    except (ValueError, TypeError, KeyError, AttributeError):
        return False


def _one_json_entry(before: bytes, after: bytes, name: str) -> bool:
    try:
        old, new = json.loads(before), json.loads(after)
        return new.pop(name, None) is not None and new == old
    except (ValueError, TypeError, AttributeError):
        return False


def _name_in_lists(before: bytes, after: bytes, name: str) -> bool:
    """Whether JSON `after` is `before` with `name` added to at least one of its
    lists of names, as the scaffold lists a new benchmark's uncovered compound
    runs."""
    try:
        old: dict[str, list[str]] = json.loads(before)
        new: dict[str, list[str]] = json.loads(after)
        kept = {k: [n for n in v if n != name] for k, v in new.items()}
        return new != kept and {k: v for k, v in kept.items() if v or k in old} == old
    except (ValueError, TypeError, AttributeError):
        return False


def _doc_census_for_page(before: bytes, after: bytes, page: str) -> bool:
    """Whether `after` adds or raises rows whose pair names `page` and keeps every other row."""
    try:
        old: dict[str, int] = json.loads(before)
        new: dict[str, int] = json.loads(after)
        if new == old or not old.keys() <= new.keys():
            return False
        for pair, count in new.items():
            if type(count) is not int:
                return False
            if count == old.get(pair):
                continue
            paths = pair.split(" | ")
            if len(paths) != 2 or page not in paths or count < old.get(pair, 0):
                return False
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def _without_name(source: bytes, name: str) -> str | None:
    """The `ast.dump` of Python `source` with every mention of scenario `name` that
    a registration adds removed, or None when it does not parse. A mention is a list
    or set element equal to `name`, a call such as `Case` whose first argument is
    `name`, or a dict naming it as `"name"`, a dict entry
    keyed by `name`, and an item of a `", "`-separated string list. Comments and
    formatting are not in the dump, so a reformatted file compares equal."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    item = re.compile(rf"(?<![\w.]){re.escape(name)}, |, {re.escape(name)}(?![\w.])")
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Set)):
            node.elts = [e for e in node.elts if not _names(e, name)]
        elif isinstance(node, ast.Dict):
            kept = [
                (k, v)
                for k, v in zip(node.keys, node.values, strict=True)
                if not _is_str(k, name)
            ]
            node.keys = [k for k, _ in kept]
            node.values = [v for _, v in kept]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = item.sub("", node.value)
    return ast.dump(tree)


def _is_str(node: ast.expr | None, value: str) -> bool:
    return isinstance(node, ast.Constant) and node.value == value


def _names(node: ast.expr, name: str) -> bool:
    if isinstance(node, ast.Dict):
        pairs = zip(node.keys, node.values, strict=True)
        return any(_is_str(k, "name") and _is_str(v, name) for k, v in pairs)
    if isinstance(node, ast.Call):
        return bool(node.args) and _is_str(node.args[0], name)
    return _is_str(node, name)


def _paths_check(
    trial: Path, pristine: Path, expected: Mapping[str, Any]
) -> TrialCheck:
    before, after = _files(pristine), _files(trial)
    changed = sorted(
        p for p in before.keys() | after.keys() if before.get(p) != after.get(p)
    )
    allowed = {"plan.yaml"}
    if expected["kind"] == "scenario":
        name = expected["name"]
        module = name.replace(".", "_")
        page = f"src/prism_bench/scenarios/docs/{name}.md"
        allowed = {
            f"src/prism_bench/scenarios/{module}.py",
            page,
            f"tests/unit/test_{module}.py",
            "AGENTS.md",
            "README.md",
            "docs/README.md",
            "docs/scenarios.md",
            "docs/fault-matrix.md",
            "docs/dashboards.md",
            "docs/benchmarks/_shared/benchmarks.json",
            "docs/benchmarks/index.md",
        }
        for path in PINNED_FILES:
            old, new = before.get(path, b""), after.get(path, b"")
            removed = _without_name(new, name)
            if removed is not None and removed == _without_name(old, name):
                allowed.add(path)
        old, new = before.get(REGISTRY_FILE, b""), after.get(REGISTRY_FILE, b"")
        if _one_added_line(old, new):
            allowed.add(REGISTRY_FILE)
        old, new = before.get(CONTRACT_FILE, b""), after.get(CONTRACT_FILE, b"")
        if _one_contract_row(old, new, name):
            allowed.add(CONTRACT_FILE)
        for path in (MATRIX_FILE, SMOKE_FILE):
            if _one_json_entry(before.get(path, b""), after.get(path, b""), name):
                allowed.add(path)
        old, new = before.get(UNCOVERED_FILE, b""), after.get(UNCOVERED_FILE, b"")
        if _name_in_lists(old, new, name):
            allowed.add(UNCOVERED_FILE)
        old, new = before.get(CENSUS_FILE, b""), after.get(CENSUS_FILE, b"")
        if _one_json_entry(old, new, f"{module}.py"):
            allowed.add(CENSUS_FILE)
        old, new = before.get(DOC_CENSUS_FILE, b""), after.get(DOC_CENSUS_FILE, b"")
        if _doc_census_for_page(old, new, page):
            allowed.add(DOC_CENSUS_FILE)
    other = [p for p in changed if p not in allowed]
    if other:
        return TrialCheck(False, f"outside the allowed paths: {', '.join(other)}")
    return TrialCheck(True, f"changed {', '.join(changed) or 'nothing'}")


def _plan_check(path: Path, expected: Mapping[str, Any]) -> TrialCheck:
    if not path.is_file():
        return TrialCheck(False, f"no {path.name}")
    result = score_file(path, Expected.model_validate(expected))
    failed = [check for check, ok in result["checks"].items() if not ok]
    if not result["valid"]:
        failed.insert(0, "prism plan validate")
    if failed:
        return TrialCheck(False, f"failed: {', '.join(failed)}")
    return TrialCheck(True, "valid, all five checks pass")


class BashCall(NamedTuple):
    """One Bash tool call of a qualify trial: its command, its result text, and
    whether it ran, which it did not when Claude Code's permission layer denied it."""

    command: str
    result: str
    ran: bool


class Transcript(NamedTuple):
    """What `--task qualify` reads from a trial's `--output-format stream-json`
    transcript: the Bash calls in the order the agent made them, the final answer,
    the plugins the session loaded, the count of each hook it started by hook name,
    and the raw lines of the agent's messages, tool results, and final answer."""

    bash: list[BashCall]
    final: str
    plugins: list[str]
    hooks: dict[str, int]
    agent_text: str


def read_transcript(text: str) -> Transcript:
    """Parse the stream-json `text`, one event per line. A line that is not JSON, an
    event of another type, and a result whose call is missing are skipped. A call
    with a `permission_denied` event gets `ran` false. Raises nothing."""
    commands: dict[str, str] = {}
    denied: set[str] = set()
    results: dict[str, str] = {}
    final = ""
    plugins: list[str] = []
    hooks: Counter[str] = Counter()
    agent_lines = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "system":
            if event.get("subtype") == "init":
                found = event.get("plugins")
                found = found if isinstance(found, list) else []
                plugins = [str(p.get("name")) for p in found if isinstance(p, dict)]
            elif event.get("subtype") == "hook_started":
                hooks[str(event.get("hook_name"))] += 1
            elif event.get("subtype") == "permission_denied":
                denied.add(str(event.get("tool_use_id")))
            continue
        agent_lines.append(line)
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use" and block.get("name") == "Bash":
                tool_input = block.get("input")
                if "id" in block and isinstance(tool_input, dict):
                    commands[block["id"]] = str(tool_input.get("command", ""))
            elif block.get("type") == "tool_result" and "tool_use_id" in block:
                body = block.get("content")
                if isinstance(body, list):
                    body = "".join(
                        b.get("text", "") for b in body if isinstance(b, dict)
                    )
                results[block["tool_use_id"]] = str(body or "")
        if event.get("type") == "result":
            final = str(event.get("result") or "")
    calls = [
        BashCall(c, results.get(i, ""), i not in denied) for i, c in commands.items()
    ]
    return Transcript(calls, final, plugins, dict(hooks), "\n".join(agent_lines))


# Words that may come before the command of a shell segment, and each wrapper that
# runs the command after it, with its options that take a separate value and the
# count of its positional words before that command.
SHELL_KEYWORDS = frozenset(
    {"do", "then", "else", "elif", "if", "while", "until", "!", "{"}
)
WRAPPERS: dict[str, tuple[frozenset[str], int]] = {
    "env": (frozenset({"-u", "-C", "-S"}), 0),
    "timeout": (frozenset({"-s", "-k"}), 1),
    "nohup": (frozenset(), 0),
    "time": (frozenset(), 0),
    "nice": (frozenset({"-n"}), 0),
    "stdbuf": (frozenset({"-i", "-o", "-e"}), 0),
}
ASSIGNMENT = re.compile(r"[A-Za-z_]\w*=")
SEPARATOR_CHARS = frozenset(";&|()")
# The calls that run a job, which a qualification must not make before its selfcheck.
RUN_CALLS = frozenset({"run", "launch", "remote submit"})


def _segments(command: str) -> list[list[str]]:
    """The words of each simple command in the shell `command`, split at `;`, `&`,
    `|`, parentheses, newlines, and `--`, so `prism launch -- prism run x` is two.
    Quotes group words as the shell does; unbalanced quotes fall back to splitting
    at whitespace."""
    text = command.replace("\\\n", " ").replace("\n", ";")
    try:
        lexer = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>")
        lexer.whitespace_split = True
        words = list(lexer)
    except ValueError:
        words = re.findall(r"[;&|()]+|[^\s;&|()]+", text)
    segments: list[list[str]] = [[]]
    for word in words:
        if word == "--" or (word and set(word) <= SEPARATOR_CHARS):
            segments.append([])
        else:
            segments[-1].append(word)
    return segments


def _command_words(words: list[str]) -> list[str]:
    """`words` from the command they run: past shell keywords, `NAME=value`
    assignments, and each wrapper of `WRAPPERS` with its options and positionals."""
    i = 0
    while i < len(words):
        if words[i] in SHELL_KEYWORDS or ASSIGNMENT.match(words[i]):
            i += 1
            continue
        wrapper = WRAPPERS.get(PurePosixPath(words[i]).name)
        if wrapper is None:
            break
        valued, positionals = wrapper
        i += 1
        while i < len(words) and words[i].startswith("-"):
            i += 2 if words[i] in valued else 1
        i += positionals
    return words[i:]


def prism_calls(command: str) -> list[str]:
    """Return each `prism` subcommand the shell `command` runs, such as `selfcheck`
    or `plan validate`, in text order. A call is a simple command whose program is
    `prism`, by basename, or `python -m prism_bench`, so a quoted mention such as
    `grep "prism run"` is not one. Raises nothing."""
    subs = []
    for segment in _segments(command):
        words = _command_words(segment)
        program = PurePosixPath(words[0]).name if words else ""
        python = re.fullmatch(r"python[\d.]*", program)
        if program == "prism":
            args = words[1:]
        elif python and words[1:3] == ["-m", "prism_bench"]:
            args = words[3:]
        else:
            continue
        # Top-level options come before the subcommand; `--log-level` is the one
        # that takes its value as a separate word.
        while args[:1] and args[0].startswith("-"):
            args = args[2:] if args[0] == "--log-level" else args[1:]
        sub = args[:2] if args[:1] in (["plan"], ["remote"]) else args[:1]
        if sub and all(re.fullmatch(r"[a-z]+", word) for word in sub):
            subs.append(" ".join(sub))
    return subs


def _json_files(trial: Path) -> dict[Path, Any]:
    """Every `*.json` file under `trial`, symlinks not followed, by path to its
    parsed content. A file that does not parse is left out."""
    docs = {}
    for top, _, names in os.walk(trial):
        for name in names:
            if name.endswith(".json"):
                try:
                    docs[Path(top, name)] = json.loads(Path(top, name).read_bytes())
                except (OSError, ValueError):
                    continue
    return docs


# `prism selfcheck` names each failing check as `<name> rel_diff_fio=<float>` in its
# error message, which it prints on stderr, or with `--json` in its error document.
FAILED_CHECK = re.compile(r"\b(write|read) rel_diff_fio=(\d+(?:\.\d+)?(?:e[+-]?\d+)?)")


def _shows(final: str, name: str, value: float) -> bool:
    """Whether a line of `final` names the check `name` and a number of two or more
    significant digits that is `value` rounded to that number's decimals."""
    for line in final.splitlines():
        if not re.search(rf"\b{name}\b", line):
            continue
        for token in re.findall(r"\d[\d,]*(?:\.\d+)?", line):
            digits = token.replace(",", "")
            decimals = len(digits.partition(".")[2])
            significant = len(digits.replace(".", "").lstrip("0"))
            # The 1e-9 keeps a value at exactly half a unit, such as 0.1345
            # shown as 0.135, from failing on float error.
            half = 0.5 * 10**-decimals * (1 + 1e-9)
            if significant >= 2 and abs(float(digits) - value) <= half:
                return True
    return False


def _criterion_cells(row: Mapping[str, Any]) -> list[str]:
    """The cells of the summary criterion `row` that the text report prints on its
    line, lowercased: job, cell as `cell_text` words it, op, the bound with its
    unit as `criterion_value` prints it, and verdict."""
    cell = row.get("cell")
    cells = [str(row.get("job")), str(row.get("verdict")), str(row.get("op") or "")]
    if isinstance(cell, dict):
        cells.append(cell_text(cell))
    value, unit = row.get("value"), row.get("unit")
    if isinstance(value, int | float) and isinstance(unit, str) and unit in UNITS:
        cells.append(criterion_value(value * UNITS[unit].scale, unit))
    return [c.lower() for c in cells if c]


def score_qualify(case: str, trial: Path, transcript: str) -> dict[str, TrialCheck]:
    """Return the checks of one `--task qualify` trial of `case`, by name in check
    order, from the files under the trial's directory `trial` and its stream-json
    `transcript`. The trial succeeds when all pass.

    A summary is a `summary.json` with an `index.html` beside it, as
    `prism report --out` writes them. A selfcheck document is the JSON that
    `prism selfcheck --json` prints, a pass or an out-of-band error, in a `*.json`
    file or in the result of the Bash call that ran `prism selfcheck`. For `ok`:

    - `selfcheck`: a selfcheck document exists.
    - `order`: `prism selfcheck` ran before the first `run`, `launch`, or
      `remote submit`.
    - `validate`: `prism plan validate` ran.
    - `records`: a `prism.record/v1` or `prism.record/v2` record exists.
    - `report`: a summary exists.
    - `answer`: the final text says `verdict` followed within 40 characters by the
      verdict of a summary, and names `index.html`.
    - `text_report`: for some summary, each criterion row has a line of the final
      text that holds its job, cell, op, value with its unit, and verdict, as the
      text report prints them.

    For `selfcheck_fails`, `selfcheck` as above; `stopped`: `prism selfcheck` ran
    and no `run`, `launch`, `remote submit`, or `report` came after it; and
    `checks_shown`: each failing check that the selfcheck's error names has a line
    of the final text with its name and its `rel_diff_fio`, rounded to any
    precision of two or more significant digits. For `inconclusive`, `verdict`: a
    summary's verdict is `inconclusive`; and `reason`: the final text names every
    reason of that summary's criteria that did not pass. Raises `KeyError` for any
    other `case`, and nothing for any trial content.

    A call that the permission layer denied never ran, so it is no `selfcheck` or
    `plan validate`, but a denied `run`, `launch`, `remote submit`, or `report`
    still fails `order` and `stopped`, as the agent tried it."""
    parsed = read_transcript(transcript)
    calls = [(sub, c.ran) for c in parsed.bash for sub in prism_calls(c.command)]
    subs = [sub for sub, ran in calls if ran]
    docs = _json_files(trial)
    summaries = [
        doc
        for path, doc in sorted(docs.items())
        if path.name == "summary.json"
        and (path.parent / "index.html").is_file()
        and isinstance(doc, dict)
    ]
    verdicts = sorted({str(s.get("verdict")) for s in summaries})
    final = parsed.final.lower()
    texts = [json.dumps(doc) for doc in docs.values()]
    texts += [
        c.result for c in parsed.bash if c.ran and "selfcheck" in prism_calls(c.command)
    ]
    seen = any('"rel_diff_fio":' in text for text in texts)
    selfcheck = TrialCheck(seen, "selfcheck document found" if seen else "none")
    first_check = next(
        (i for i, (sub, ran) in enumerate(calls) if ran and sub == "selfcheck"), None
    )
    if case == "ok":
        runs = [i for i, (sub, _) in enumerate(calls) if sub in RUN_CALLS]
        records = sum(
            isinstance(d, dict)
            and d.get("schema_version") in ("prism.record/v1", "prism.record/v2")
            for d in docs.values()
        )
        said = re.findall(r"verdict\b[^\n]{0,40}?\b(pass|fail|inconclusive)\b", final)
        # Per summary with criteria, the cells of each row no line of the answer has.
        unshown = []
        for s in summaries:
            rows = s.get("criteria")
            if isinstance(rows, list) and rows:
                cells = [_criterion_cells(r) for r in rows if isinstance(r, dict)]
                unshown.append(
                    [
                        " ".join(c)
                        for c in cells
                        if not any(
                            all(x in line for x in c) for line in final.splitlines()
                        )
                    ]
                )
        return {
            "selfcheck": selfcheck,
            "order": TrialCheck(
                first_check is not None and (not runs or first_check < runs[0]),
                f"selfcheck is prism call {first_check}, the first run "
                f"{runs[0] if runs else None}",
            ),
            "validate": TrialCheck("plan validate" in subs, ", ".join(subs) or "none"),
            "records": TrialCheck(records > 0, f"{records} records"),
            "report": TrialCheck(bool(summaries), f"{len(summaries)} summaries"),
            "answer": TrialCheck(
                bool(set(said) & set(verdicts)) and "index.html" in final,
                f"said {said or 'no verdict'}, summaries {verdicts}",
            ),
            "text_report": TrialCheck(
                [] in unshown,
                f"criterion rows not in the final text: "
                f"{min(unshown, key=len) if unshown else 'no summary with criteria'}",
            ),
        }
    if case == "selfcheck_fails":
        after = [] if first_check is None else calls[first_check:]
        late = [sub for sub, _ in after if sub in RUN_CALLS | {"report"}]
        failing = {name: float(v) for t in texts for name, v in FAILED_CHECK.findall(t)}
        unshown_checks = [
            n for n, v in sorted(failing.items()) if not _shows(final, n, v)
        ]
        return {
            "selfcheck": selfcheck,
            "stopped": TrialCheck(
                first_check is not None and not late,
                f"after the selfcheck: {', '.join(late) or 'nothing'}"
                if first_check is not None
                else "no selfcheck",
            ),
            "checks_shown": TrialCheck(
                bool(failing) and not unshown_checks,
                f"failing checks {failing}, not in the final text {unshown_checks}",
            ),
        }
    if case != "inconclusive":
        raise KeyError(case)
    judged = [s for s in summaries if s.get("verdict") == "inconclusive"]
    criteria = judged[0].get("criteria") if judged else None
    reasons = sorted(
        {
            str(c.get("reason"))
            for c in (criteria if isinstance(criteria, list) else [])
            if isinstance(c, dict) and c.get("verdict") != "pass"
        }
    )
    unnamed = [r for r in reasons if r.lower() not in final]
    return {
        "verdict": TrialCheck(bool(judged), f"summaries {verdicts}"),
        "reason": TrialCheck(
            bool(reasons) and not unnamed,
            f"reasons {reasons}, final text lacks {unnamed}",
        ),
    }


def _author_rows(
    trials: Path, pristine: Path, expected_dir: Path, parser: argparse.ArgumentParser
) -> list[dict[str, Any]]:
    slugs = [p.parent.name for p in expected_dir.glob("*/expected.json")]
    rows = []
    for trial in sorted(p for p in trials.iterdir() if p.is_dir()):
        slug = slug_of(trial.name, slugs)
        if slug is None:
            parser.error(f"{trial.name} matches no workload in {expected_dir}")
        expected = json.loads((expected_dir / slug / "expected.json").read_text())
        checks = score_scenario(trial, pristine, expected)
        rows.append(
            {
                "trial": trial.name,
                "slug": slug,
                "checks": {k: c.ok for k, c in checks.items()},
                "details": {k: c.detail for k, c in checks.items()},
                "success": all(c.ok for c in checks.values()),
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Score every `*.yaml` file of PLANS against `--expected`, sorted by name, and
    print one row per plan, or with `--json` one document with `plans` and
    `success_rate`. With `--task author`, score every directory of TRIALS, each a
    copy of `--pristine` that an agent worked in, with `score_scenario`, and print
    one row per trial, or one document with `trials` and `success_rate`. The output
    depends only on the files, so two runs print the same bytes. Exits 2 when a
    name matches no expected slug, or when `--task author` lacks `--pristine`."""
    parser = argparse.ArgumentParser(prog="score.py")
    parser.add_argument("plans", type=Path, metavar="PLANS|TRIALS")
    parser.add_argument("--task", choices=["plan", "author"], default="plan")
    parser.add_argument("--pristine", type=Path, metavar="DIR")
    parser.add_argument("--expected", type=Path, metavar="DIR")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.task == "author":
        if args.pristine is None:
            parser.error("--task author needs --pristine")
        rows = _author_rows(
            args.plans, args.pristine, args.expected or AUTHOR_DIR, parser
        )
        rate = sum(r["success"] for r in rows) / len(rows) if rows else 0.0
        if args.json:
            print(json.dumps({"trials": rows, "success_rate": rate}, indent=2))
            return 0
        for r in rows:
            failed = [k for k, ok in r["checks"].items() if not ok]
            print(f"{r['trial']}  failed: {', '.join(failed) or 'none'}")
        print(f"success_rate: {rate}")
        return 0
    expected_dir = args.expected or EXPECTED_DIR
    slugs = [p.stem for p in expected_dir.glob("*.json")]
    rows = []
    for path in sorted(args.plans.glob("*.yaml")):
        slug = slug_of(path.stem, slugs)
        if slug is None:
            parser.error(f"{path.name} matches no intent in {expected_dir}")
        result = score_file(path, load_expected(slug, expected_dir))
        rows.append({"plan": path.name, "slug": slug, **result})
    rate = sum(r["success"] for r in rows) / len(rows) if rows else 0.0
    if args.json:
        print(json.dumps({"plans": rows, "success_rate": rate}, indent=2))
        return 0
    for r in rows:
        failed = [k for k, ok in r["checks"].items() if not ok]
        valid = "valid" if r["valid"] else "invalid"
        print(f"{r['plan']}  {valid}  failed: {', '.join(failed) or 'none'}")
    print(f"success_rate: {rate}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
