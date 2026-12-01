# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every plan in `examples/plans/` and `examples/reference/` validates and expands to
the job count of its row in docs/plans.md, which lists every plan and links each
intent from its reference plan's row. Each plan outside `UNSHAPED_PLANS` starts with
the site, scenarios, and node-hours lines, validates on a site of its shape, states
the node-hour bound that `prism remote submit` checks, and keeps the site-shape and
capacity-sweep rules of docs/plans.md. Every plan has no `plan_warnings`, its
`<x>-local` jobs twin job `<x>`, each job above the dense bound sits under a
`# gated:` comment, which sits over a job, and the herds wait for consent. Each
rule fails a copy of a real plan that breaks it. The capacity bar of docs/plans.md
keeps the job ids of the plan it is added to."""

import json
import re
from collections.abc import Callable
from math import exp
from pathlib import Path
from typing import Any

import pytest
import yaml

from prism_bench.dashboard.chart_rules import THINK_AXIS
from prism_bench.plan import QualificationPlan
from prism_bench.plan.expand import (
    expand,
    job_cells,
    load_plan,
    plan_warnings,
    validate_plan,
)
from prism_bench.plan.model import JobSpec, PlanJob
from prism_bench.remote import campaign
from prism_bench.scenarios import load_scenario
from prism_bench.scenarios.coord import VisibilityParams
from prism_bench.scenarios.swarm_eventlog import EventlogParams
from prism_bench.sites.profile import SiteProfile, load_site
from prism_bench.sites.render import nodes_for

ROOT = Path(__file__).resolve().parents[2]
PLANS = sorted((ROOT / "examples" / "plans").glob("*.yaml"))
ALL_PLANS = PLANS + sorted((ROOT / "examples" / "reference").glob("*.yaml"))

# Plans that state no site shape and so skip the rules. A new plan states one.
UNSHAPED_PLANS = frozenset(
    {
        "agent-swarm-1-64",
        "ckpt-70b-256",
        "dataset-read-cold",
        "dir-scan-scaling",
        "direct-write-bw",
        "fsspec-ab",
        "git-clone",
        "local-smoke",
        "metadata-limits-1-64",
        "metadata-under-data-load",
        "noisy-neighbor-qos",
        "protocol-ab",
        "python-import",
        "small-file-dataset",
        "tar-staging",
        "torch-save-rank0",
    }
)
SHAPED = [p for p in PLANS if p.stem not in UNSHAPED_PLANS]

# The params that every sweep of an agent scenario sets, so that its levels share
# the work of one agent, the step or turn cap, and the duration: for agent.session
# the tree size, the workspace start, and the files a step searches and edits, and
# for agent.tools the tool mix, the think time, the repository, and the calls of a
# turn.
CAPACITY_PINNED = {
    "agent.session": frozenset(
        {
            "num_files",
            "total_bytes",
            "start_method",
            "share",
            "search",
            "search_files",
            "edit_files",
            "note_size",
            "peer_reads",
            "think_ms",
            "keep",
            "iterations",
            "duration_s",
        }
    ),
    "agent.tools": frozenset(
        {
            "mix",
            "think_profile",
            "think_scale",
            "tree_profile",
            "edit_mode",
            "iterations",
            "duration_s",
        }
    ),
}
ROLE_TARGETS = frozenset({"workspace_target", "memory_target", "scratch_target"})
# The role targets of each placement preset of docs/plans.md that sets any. A job
# with none keeps every file of its agents on its target.
PRESETS = {
    "sandboxed": {"workspace_target": "${PRISM_LOCAL}/ws"},
    "rl-rollout": {
        "workspace_target": "${PRISM_LOCAL}/ws",
        "scratch_target": "${PRISM_LOCAL}/scratch",
    },
}
PLACEHOLDERS = frozenset({"/mnt/shared/prism", "/tmp/prism-local"})
# The most agents per node that a job runs without a `# gated:` comment.
DENSE_AGENTS = 128
# A `# gated:` comment, the comment lines that go on with it, and the job under it.
GATED = re.compile(
    r"^  # gated: run only .*\n(?:  # .*\n)*  - name: (\S+)$", re.MULTILINE
)

SITE_LINE = re.compile(r"# site: launch\.ranks_per_node=([1-9][0-9]*)")
SITE_FORM = "'# site: launch.ranks_per_node=<n>[, every CPU to the rank]'"
HOURS_LINE = re.compile(
    r"# node-hours per system: at most (\d+\.\d+) at "
    r"limits\.max_job_minutes=(\d+), limits\.kill_grace_s=(\d+)"
)
HOURS_FORM = (
    "'# node-hours per system: at most <bound> at "
    "limits.max_job_minutes=<m>, limits.kill_grace_s=<s>'"
)
# Ids of design documents that a reader of the plan cannot open.
PLANNING_ID = re.compile(r"\b(spec \d\d|decision \d+|U\d+|L\d{3}|AG\d\d[a-z])\b")
# A YAML comment starts with a # at the start of a line or after a space.
COMMENT = re.compile(r"(?:^|\s)#.*")
CATALOG_ROW = re.compile(
    r"^\| \[([\w-]+)\]\([^)]*\) \| [^|]+ \| (\d+) \|", re.MULTILINE
)


def _catalog_jobs() -> dict[str, int]:
    page = (ROOT / "docs" / "plans.md").read_text(encoding="utf-8")
    table = page.split("\n## Catalog\n", 1)[1].split("\n## ", 1)[0]
    return {stem: int(jobs) for stem, jobs in CATALOG_ROW.findall(table)}


def _shape_site(ranks_per_node: int) -> SiteProfile:
    site = load_site(ROOT / "sites" / "slurm.yaml")
    launch = site.launch.model_copy(update={"ranks_per_node": ranks_per_node})
    return site.model_copy(update={"launch": launch})


def _header_errors(name: str, text: str) -> list[str]:
    """Return the errors of the three header lines and the comments of `text`."""
    lines = text.splitlines()
    errors = []
    if not re.fullmatch(f"{SITE_LINE.pattern}(, every CPU to the rank)?", lines[0]):
        errors.append(f"{name}: first line must be {SITE_FORM}")
    scenarios = sorted({job["scenario"] for job in yaml.safe_load(text)["jobs"]})
    if lines[1] != (want := "# scenarios: " + ", ".join(scenarios)):
        errors.append(f"{name} line 2: expected {want!r}, got {lines[1]!r}")
    if not HOURS_LINE.fullmatch(lines[2]):
        errors.append(f"{name} line 3 must be {HOURS_FORM}")
    for k, line in enumerate(lines, 1):
        comment = COMMENT.search(line)
        if comment and (ref := PLANNING_ID.search(comment[0])):
            errors.append(f"{name} line {k}: comment names a planning id {ref[0]!r}")
    return errors


def _cells(plan: QualificationPlan, job: PlanJob) -> list[tuple[int, dict[str, Any]]]:
    """Return each cell of `job` as its ranks and parsed params."""
    cells = []
    for raw, ranks in job_cells(plan, job):
        assert ranks, "a valid plan gives every cell its ranks"
        model = load_scenario(job.scenario).Params.model_validate(raw)
        cells.append((ranks, model.model_dump(mode="json")))
    return cells


def _without_roles(cell: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    """Return `cell` without its role targets, which a twin on `local` leaves out."""
    ranks, params = cell
    return ranks, {k: v for k, v in params.items() if k not in ROLE_TARGETS}


def _rule_errors(name: str, doc: dict[str, Any], shape: int) -> list[str]:
    """Return the errors of the plan `doc` against the rules of docs/plans.md, on a
    site of `shape` ranks per node."""
    plan = QualificationPlan.model_validate(doc)
    errors = [
        f"{name} targets.{key}: {path!r} is not a placeholder"
        for key, path in plan.targets.items()
        if path not in PLACEHOLDERS
    ]
    agents = [
        (i, job) for i, job in enumerate(plan.jobs) if job.scenario in CAPACITY_PINNED
    ]
    twins = [
        _without_roles(c)
        for _, j in agents
        if j.target == "local"
        for c in _cells(plan, j)
    ]
    for i, job in agents:
        where = f"{name} jobs[{i}] ({job.name})"
        explicit = {*plan.defaults.params, *job.params, *job.matrix}
        cells = _cells(plan, job)
        axes = (job.matrix.get(k, []) for k in ("agents_per_rank", "ranks"))
        if any(len(values) > 1 for values in axes):
            if missing := CAPACITY_PINNED[job.scenario] - explicit:
                errors.append(f"{where}: leaves {sorted(missing)} to scenario defaults")
            errors += [
                f"{where}: matrix sweeps {key}"
                for key in ("duration_s", "iterations")
                if key in job.matrix
            ]
            # A job on `local` runs on one node, so only one-node cells have twins.
            one_node = [c for c in cells if nodes_for(c[0], shape)[0] == 1]
            if any(_without_roles(c) not in twins for c in one_node):
                errors.append(f"{where}: no twin job on target 'local'")
        if job.target == "local":
            wide = max(nodes_for(r, shape)[0] for r, _ in cells)
            if wide > 1:
                errors.append(f"{where}: {wide} nodes on target 'local'")
        roles = [{k: p[k] for k in sorted(ROLE_TARGETS) if p.get(k)} for _, p in cells]
        unmatched = (str(r) for r in roles if r and r not in PRESETS.values())
        errors += [
            f"{where}: role targets {r} match no preset"
            for r in dict.fromkeys(unmatched)
        ]
    return errors


def _shape(text: str) -> int | None:
    """Return the ranks per node of the site line of a plan's `text`, or None for a
    plan that states no shape, whose every cell runs on one node."""
    site_line = SITE_LINE.match(text)
    return int(site_line[1]) if site_line else None


def _twin_errors(name: str, plan: QualificationPlan, shape: int | None) -> list[str]:
    """Return the errors of the twin rule: a job named `<x>-local` runs on target
    `local` and holds every one-node cell of job `<x>`, role targets aside."""
    jobs = {job.name: job for job in plan.jobs}
    errors = []
    for i, job in enumerate(plan.jobs):
        if not job.name.endswith("-local"):
            continue
        where = f"{name} jobs[{i}] ({job.name})"
        if job.target != "local":
            errors.append(f"{where}: target {job.target!r} is not 'local'")
        if (twinned := jobs.get(job.name.removesuffix("-local"))) is None:
            continue
        held = [_without_roles(c) for c in _cells(plan, job)]
        cells = _cells(plan, twinned)
        one_node = [c for c in cells if nodes_for(c[0], shape)[0] == 1]
        if any(_without_roles(c) not in held for c in one_node):
            errors.append(f"{where}: lacks a one-node cell of {twinned.name}")
    return errors


def _gated_errors(name: str, text: str) -> list[str]:
    """Return the errors of the gated rule: each `# gated:` comment sits over a job,
    and each job that runs more than `DENSE_AGENTS` agents per node sits under one
    or is the `-local` twin of a job that does."""
    gated = GATED.findall(text)
    errors = []
    if text.count("# gated:") != len(gated):
        errors.append(f"{name}: a '# gated:' comment sits over no job")
    plan, shape = QualificationPlan.model_validate(yaml.safe_load(text)), _shape(text)
    for i, job in enumerate(plan.jobs):
        if job.name in gated or job.name.removesuffix("-local") in gated:
            continue
        cells = _cells(plan, job)
        most = max(
            p.get("agents_per_rank", 0) * nodes_for(r, shape)[1] for r, p in cells
        )
        if most > DENSE_AGENTS:
            errors.append(
                f"{name} jobs[{i}] ({job.name}): {most} agents per node, above "
                f"{DENSE_AGENTS}, without a '# gated:' comment"
            )
    return errors


@pytest.mark.parametrize("path", ALL_PLANS, ids=lambda p: p.stem)
def test_plan_validates(path: Path) -> None:
    plan = load_plan(path)
    assert validate_plan(plan, require_paths=False) == []
    assert plan_warnings(plan) == []
    assert len(expand(plan, require_paths=False)) == _catalog_jobs().get(path.stem)


def test_catalog_page_lists_every_plan() -> None:
    assert sorted(_catalog_jobs()) == sorted(p.stem for p in ALL_PLANS)
    assert UNSHAPED_PLANS <= {p.stem for p in PLANS}


def test_catalog_page_links_every_intent() -> None:
    page = (ROOT / "docs" / "plans.md").read_text(encoding="utf-8")
    row = r"^\| \[([\w-]+)\]\(.*\| \[\1\]\(\.\./examples/intents/\1\.md\) \|$"
    intents = (ROOT / "examples" / "intents").glob("*.md")
    assert re.findall(row, page, re.MULTILINE) == sorted(p.stem for p in intents)


@pytest.mark.parametrize("path", SHAPED, ids=lambda p: p.stem)
def test_shaped_plan_keeps_the_rules(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert _header_errors(path.name, text) == []
    site_line = SITE_LINE.match(text)
    assert site_line
    shape = int(site_line[1])
    plan, site = load_plan(path), _shape_site(shape)
    assert validate_plan(plan, site, require_paths=False) == []
    hours = HOURS_LINE.fullmatch(text.splitlines()[2])
    assert hours
    jobs = campaign._new_jobs(plan, site)
    bound = campaign.node_hour_bound(jobs, int(hours[2]), int(hours[3]))
    assert float(hours[1]) == campaign.round_up_hours(bound)
    assert _rule_errors(path.name, yaml.safe_load(text), shape) == []


PAIRING = "pairing=cross_node needs at least 2 nodes, the job has 1; "
PLACEMENT = "placement=cross_node needs at least 2 nodes, the job has 1; "


@pytest.mark.parametrize(
    ("stem", "shape", "errors"),
    [
        pytest.param(
            "posix-semantics",
            16,
            [
                {"loc": "jobs[3].ranks", "msg": PAIRING + "set pairing=same_node"},
                {"loc": "jobs[4].ranks", "msg": PAIRING + "set pairing=same_node"},
                {"loc": "jobs[5].ranks", "msg": PAIRING + "set pairing=same_node"},
                {"loc": "jobs[9].ranks", "msg": PLACEMENT + "set placement=same_node"},
                {"loc": "jobs[11].ranks", "msg": PLACEMENT + "set placement=same_node"},
            ],
            id="posix-semantics",
        ),
        pytest.param(
            "board-consistency",
            8,
            [
                {"loc": "jobs[0].ranks", "msg": PLACEMENT + "set placement=same_node"},
                {"loc": "jobs[1].ranks", "msg": PLACEMENT + "set placement=same_node"},
                {"loc": "jobs[2].ranks", "msg": PLACEMENT + "set placement=same_node"},
                {"loc": "jobs[4].ranks", "msg": PAIRING + "set pairing=same_node"},
                {"loc": "jobs[5].ranks", "msg": PAIRING + "set pairing=same_node"},
            ],
            id="board-consistency",
        ),
        pytest.param(
            "rename-race",
            8,
            [
                {
                    "loc": f"jobs[{i}].ranks",
                    "msg": PLACEMENT + "set placement=same_node",
                }
                for i in range(6)
            ],
            id="rename-race",
        ),
        pytest.param(
            "generation-broadcast",
            8,
            [{"loc": "jobs[0].ranks", "msg": PLACEMENT + "set placement=same_node"}],
            id="generation-broadcast",
        ),
    ],
)
def test_shape_site_checks_node_rules(
    stem: str, shape: int, errors: list[dict[str, str]]
) -> None:
    """At twice the ranks per node of its site line, each cross_node job of a plan
    fits on 1 node, which cross_node refuses."""
    plan = load_plan(ROOT / "examples" / "plans" / f"{stem}.yaml")
    assert validate_plan(plan, _shape_site(shape), require_paths=False) == errors


def test_matrix_shares_board_job_ids() -> None:
    """consistency-matrix.yaml runs every cell of board-consistency.yaml under the
    same job id, so records of either plan count for both."""

    def job_ids(stem: str) -> set[str]:
        plan = load_plan(ROOT / "examples" / "plans" / f"{stem}.yaml")
        return {job.spec.job_id for job in expand(plan, require_paths=False)}

    assert job_ids("board-consistency") <= job_ids("consistency-matrix")


def test_trajectory_store_writers_seal_in_window() -> None:
    """No paced writer of trajectory-store.yaml runs out of records before the
    stonewall, and every writer seals at least twice before it, by
    `seal_interval_s` or by filling `segment_bytes` at the mean record length,
    the lognormal's median times e^(sigma^2 / 2)."""
    plan = load_plan(ROOT / "examples" / "plans" / "trajectory-store.yaml")
    short = []
    for job in expand(plan, require_paths=False):
        p = EventlogParams.model_validate(job.spec.params)
        assert p.duration_s
        rate = p.records_per_s * p.record_median * exp(p.record_sigma**2 / 2)
        period = p.seal_interval_s or p.segment_bytes / rate
        exhausted = p.records_per_s * p.duration_s >= p.records_per_writer
        if exhausted or 2 * period > p.duration_s:
            short.append(job.spec.job_id)
    assert short == []


def _poll_end_s(p: VisibilityParams) -> float:
    """Return the most seconds a run of `p` lasts when every poll times out. A poll
    that times out ends with a try up to one `poll_interval_ms` past `timeout_s`,
    and under `event=delete` the partner's listing before each poll can take up to
    another `timeout_s`. Fixed rounds end at `rounds` such polls, and a stonewall
    at most one poll after `duration_s`."""
    poll = p.timeout_s + p.poll_interval_ms / 1000
    if p.event == "delete":
        poll += p.timeout_s
    end = p.rounds * poll
    if p.duration_s is not None:
        end = min(end, p.duration_s + poll)
    return end


def test_a2a_messaging_polls_end_in_time() -> None:
    """Every coord.visibility job of a2a-messaging.yaml ends within the 18 minutes
    its comment states, 2 minutes inside its `limits.max_job_minutes`, by
    `_poll_end_s`, scandir and same-node cells included, and every create job runs
    fixed rounds."""
    plan = load_plan(ROOT / "examples" / "plans" / "a2a-messaging.yaml")
    longest: dict[str, float] = {}
    for job in expand(plan, require_paths=False):
        if job.spec.scenario != "coord.visibility":
            continue
        p = VisibilityParams.model_validate(job.spec.params)
        if p.event == "create":
            assert p.duration_s is None, job.spec.job_id
        longest[job.job] = max(longest.get(job.job, 0), _poll_end_s(p))
    assert longest == {
        "names": 1080,
        "deletes": 480,
        "touches": 390,
        "monitor-1s": 1001,
        "monitor-60s": 960,
        "drain-herd": 1001,
        "inbox": 1080,
        "controls": 50,
        "names-same-node": 1080,
    }


@pytest.mark.parametrize("path", SHAPED, ids=lambda p: p.stem)
def test_cross_node_polls_end_in_time(path: Path) -> None:
    """Every `coord.visibility` cell of a shaped plan whose poll can wait for
    another client's cache, any poll but `scandir` under a pairing other than
    `same_node`, ends 2 minutes inside the plan's `limits.max_job_minutes` by
    `_poll_end_s`. On NFS such a poll can wait out `acdirmax` in nearly every
    round, so 2,000 rounds of a 90 s timeout would run for days."""
    text = path.read_text(encoding="utf-8")
    hours = HOURS_LINE.fullmatch(text.splitlines()[2])
    assert hours
    budget = int(hours[2]) * 60 - 120
    late = {}
    for job in expand(load_plan(path), require_paths=False):
        if job.spec.scenario != "coord.visibility":
            continue
        p = VisibilityParams.model_validate(job.spec.params)
        if p.poll == "scandir" or p.pairing == "same_node":
            continue
        if (end := _poll_end_s(p)) > budget:
            late[job.job] = end
    assert late == {}


THINK = ROOT / "examples" / "plans" / "capacity-think.yaml"


def test_capacity_think_shares_closed_loop_ids() -> None:
    """think-0 and think-0-local run cells of agents-per-node under its job ids, so
    the records of either plan count for both."""

    def job_ids(stem: str, *jobs: str) -> set[str]:
        plan = load_plan(ROOT / "examples" / "plans" / f"{stem}.yaml")
        return {
            p.spec.job_id for p in expand(plan, require_paths=False) if p.job in jobs
        }

    closed = job_ids("capacity-think", "think-0", "think-0-local")
    assert len(closed) == 30
    assert closed <= job_ids("agents-per-node", "node", "node-local")


def test_capacity_think_one_think_row() -> None:
    """The jobs of a target differ only in the params that a think row of the
    graphs page lets its cells differ in, so every pause of a target, the gap-*
    jobs included, lines up in one row."""
    free = {*THINK_AXIS, "iterations", "agents_per_rank"}
    shapes: dict[str, set[str]] = {}
    for p in expand(load_plan(THINK), require_paths=False):
        held = {k: v for k, v in p.spec.params.items() if k not in free}
        shapes.setdefault(str(p.target), set()).add(json.dumps(held, sort_keys=True))
    assert {target: len(held) for target, held in shapes.items()} == {
        "fs": 1,
        "local": 1,
    }


def test_capacity_fleet_holds_agents_per_node_params() -> None:
    """Every job of capacity-fleet.yaml holds the params of agents-per-node.yaml
    but `iterations`, which it raises so that one node-local agent does not reach
    it in 60 s, and `agents_per_rank`, 64 unless the job's matrix sweeps it."""
    plans = ROOT / "examples" / "plans"
    (node, _) = load_plan(plans / "agents-per-node.yaml").jobs
    want = node.params | {"iterations": 60000, "agents_per_rank": 64}
    fleet = load_plan(plans / "capacity-fleet.yaml").jobs
    assert [job.params for job in fleet] == [want] * 4


AGENTS = (ROOT / "examples" / "plans" / "agents-per-node.yaml").read_text()
NODE = "agents-per-node.yaml jobs[0] (node)"
LOCAL = "agents-per-node.yaml jobs[1] (node-local)"
Edit = Callable[[dict[str, Any]], None]


@pytest.mark.parametrize(
    ("edit", "errors"),
    [
        pytest.param(
            lambda t: t.replace("# site: launch.ranks_per_node=1", "# site: 1"),
            ["agents-per-node.yaml: first line must be " + SITE_FORM],
            id="site",
        ),
        pytest.param(
            lambda t: t.replace("agent.session\n", "swarm.board\n", 1),
            [
                (
                    "agents-per-node.yaml line 2: expected '# scenarios: agent.session', "
                    "got '# scenarios: swarm.board'"
                )
            ],
            id="scenarios",
        ),
        pytest.param(
            lambda t: t.replace("at most 8.75 at", "about 2.6 at"),
            ["agents-per-node.yaml line 3 must be " + HOURS_FORM],
            id="node-hours",
        ),
        pytest.param(
            lambda t: t.replace("      # Set to", "      # Per decision 5, set to"),
            ["agents-per-node.yaml line 32: comment names a planning id 'decision 5'"],
            id="planning-id",
        ),
        pytest.param(
            lambda t: t.replace("iterations: 30000", "iterations: 30000  # U12"),
            ["agents-per-node.yaml line 34: comment names a planning id 'U12'"],
            id="trailing-planning-id",
        ),
    ],
)
def test_header_rule_fails(edit: Callable[[str], str], errors: list[str]) -> None:
    assert _header_errors("agents-per-node.yaml", edit(AGENTS)) == errors


def _params(*jobs: int, **params: Any) -> Edit:
    def edit(doc: dict[str, Any]) -> None:
        for i in jobs:
            doc["jobs"][i]["params"] = {**doc["jobs"][i]["params"], **params}

    return edit


def _matrix(*jobs: int, **values: list[Any]) -> Edit:
    def edit(doc: dict[str, Any]) -> None:
        for i in jobs:
            doc["jobs"][i]["matrix"] = {**doc["jobs"][i]["matrix"], **values}

    return edit


def _unpin_peer_reads(doc: dict[str, Any]) -> None:
    for job in doc["jobs"]:
        job["params"] = {k: v for k, v in job["params"].items() if k != "peer_reads"}


def _pin_in_defaults(doc: dict[str, Any]) -> None:
    held = doc["jobs"][0]["params"]
    doc["defaults"]["params"] = {k: v for k, v in held.items() if k != "iterations"}
    for job in doc["jobs"]:
        job["params"] = {"iterations": held["iterations"]}


def _unpinned_nodes_sweep(doc: dict[str, Any]) -> None:
    _matrix(0, ranks=[1, 2], agents_per_rank=[8])(doc)
    _matrix(1, ranks=[1], agents_per_rank=[8])(doc)
    _unpin_peer_reads(doc)


def _drop_twin(doc: dict[str, Any]) -> None:
    del doc["jobs"][1]


def _target(doc: dict[str, Any]) -> None:
    doc["targets"]["fs"] = "/mnt/lustre/x"


SCRATCH_ONLY = "{'scratch_target': '${PRISM_LOCAL}/scratch'}"


@pytest.mark.parametrize(
    ("edit", "shape", "errors"),
    [
        pytest.param(_pin_in_defaults, 1, [], id="pinned-in-defaults"),
        pytest.param(_params(1, total_bytes="16MiB"), 1, [], id="twin-parsed"),
        pytest.param(
            _unpin_peer_reads,
            1,
            [
                f"{NODE}: leaves ['peer_reads'] to scenario defaults",
                f"{LOCAL}: leaves ['peer_reads'] to scenario defaults",
            ],
            id="unpinned",
        ),
        pytest.param(
            _unpinned_nodes_sweep,
            1,
            [f"{NODE}: leaves ['peer_reads'] to scenario defaults"],
            id="unpinned-nodes-sweep",
        ),
        pytest.param(
            _matrix(0, 1, iterations=[30000, 60000]),
            1,
            [f"{NODE}: matrix sweeps iterations", f"{LOCAL}: matrix sweeps iterations"],
            id="iterations-axis",
        ),
        pytest.param(
            _matrix(0, 1, duration_s=[60, 120]),
            1,
            [f"{NODE}: matrix sweeps duration_s", f"{LOCAL}: matrix sweeps duration_s"],
            id="duration-axis",
        ),
        pytest.param(
            _params(1, num_files=2000),
            1,
            [f"{NODE}: no twin job on target 'local'"],
            id="twin-params",
        ),
        pytest.param(
            _matrix(1, ranks=[2]),
            1,
            [
                f"{NODE}: no twin job on target 'local'",
                f"{LOCAL}: 2 nodes on target 'local'",
            ],
            id="twin-ranks",
        ),
        pytest.param(
            _matrix(0, ranks=[1, 2, 4]), 1, [], id="nodes-sweep-one-node-twin"
        ),
        pytest.param(
            _matrix(0, 1, ranks=[1, 2, 4]),
            1,
            [f"{LOCAL}: 4 nodes on target 'local'"],
            id="nodes-sweep-local-across-nodes",
        ),
        pytest.param(
            _matrix(0, 1, ranks=[1, 2, 4], agents_per_rank=[8]),
            4,
            [],
            id="nodes-sweep-local-on-one-node",
        ),
        pytest.param(
            _params(1, iterations=60000),
            1,
            [f"{NODE}: no twin job on target 'local'"],
            id="twin-iterations",
        ),
        pytest.param(
            _drop_twin, 1, [f"{NODE}: no twin job on target 'local'"], id="no-twin"
        ),
        pytest.param(
            _params(0, workspace_target="${PRISM_LOCAL}/ws"),
            1,
            [],
            id="sandboxed-preset",
        ),
        pytest.param(
            _params(0, 1, scratch_target="${PRISM_LOCAL}/scratch"),
            1,
            [
                f"{NODE}: role targets {SCRATCH_ONLY} match no preset",
                f"{LOCAL}: role targets {SCRATCH_ONLY} match no preset",
            ],
            id="role-target",
        ),
        pytest.param(
            _target,
            1,
            ["agents-per-node.yaml targets.fs: '/mnt/lustre/x' is not a placeholder"],
            id="target",
        ),
    ],
)
def test_capacity_rules(edit: Edit, shape: int, errors: list[str]) -> None:
    doc = yaml.safe_load(AGENTS)
    edit(doc)
    assert _rule_errors("agents-per-node.yaml", doc, shape) == errors


TOOLS = (ROOT / "examples" / "plans" / "capacity-tools.yaml").read_text()
TOOLS_NODE = "capacity-tools.yaml jobs[0] (node)"
TOOLS_LOCAL = "capacity-tools.yaml jobs[1] (node-local)"
TOOLS_HOME = "capacity-tools.yaml jobs[2] (tools-home)"
TOOLS_HOME_LOCAL = "capacity-tools.yaml jobs[3] (tools-home-local)"


def _unpin_think_profile(doc: dict[str, Any]) -> None:
    for job in doc["jobs"]:
        job["params"] = {k: v for k, v in job["params"].items() if k != "think_profile"}


@pytest.mark.parametrize(
    ("edit", "errors"),
    [
        pytest.param(
            _unpin_think_profile,
            [
                f"{TOOLS_NODE}: leaves ['think_profile'] to scenario defaults",
                f"{TOOLS_LOCAL}: leaves ['think_profile'] to scenario defaults",
                f"{TOOLS_HOME}: leaves ['think_profile'] to scenario defaults",
                f"{TOOLS_HOME_LOCAL}: leaves ['think_profile'] to scenario defaults",
            ],
            id="unpinned",
        ),
        pytest.param(
            _params(1, tree_profile="repo-small@1"),
            [f"{TOOLS_NODE}: no twin job on target 'local'"],
            id="twin-params",
        ),
    ],
)
def test_tools_capacity_rules(edit: Edit, errors: list[str]) -> None:
    """An agent.tools sweep keeps the rules with its own pinned params."""
    doc = yaml.safe_load(TOOLS)
    edit(doc)
    assert _rule_errors("capacity-tools.yaml", doc, 1) == errors


def test_capacity_bar_keeps_job_ids() -> None:
    """The bar of docs/plans.md, in agents-per-node with its node-local job deleted,
    validates and expands to the job ids of agents-per-node, so `prism report
    --plan` judges the records of either."""
    page = (ROOT / "docs" / "plans.md").read_text(encoding="utf-8")
    section = page.split("\n## Add a bar to a capacity plan\n", 1)[1]
    block = section.split("```yaml\n", 1)[1].split("```", 1)[0]
    path = ROOT / "examples" / "plans" / "agents-per-node.yaml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["jobs"] = [job for job in doc["jobs"] if job["name"] != "node-local"]
    bar = QualificationPlan.model_validate(doc | yaml.safe_load(block))
    assert validate_plan(bar) == []
    ids = sorted(p.spec.job_id for p in expand(bar))
    assert ids == sorted(p.spec.job_id for p in expand(load_plan(path)))


@pytest.mark.parametrize("path", ALL_PLANS, ids=lambda p: p.stem)
def test_plan_keeps_the_twin_and_gated_rules(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert _twin_errors(path.name, load_plan(path), _shape(text)) == []
    assert _gated_errors(path.name, text) == []


LACKS = f"{LOCAL}: lacks a one-node cell of node"


@pytest.mark.parametrize(
    ("edit", "errors"),
    [
        pytest.param(_params(1, num_files=2000), [LACKS], id="params"),
        pytest.param(_matrix(1, agents_per_rank=[1, 2]), [LACKS], id="cells"),
        pytest.param(_matrix(0, ranks=[1, 2]), [], id="two-node-cells-need-none"),
    ],
)
def test_twin_rule_fails(edit: Edit, errors: list[str]) -> None:
    doc = yaml.safe_load(AGENTS)
    edit(doc)
    plan = QualificationPlan.model_validate(doc)
    assert _twin_errors("agents-per-node.yaml", plan, 1) == errors


def test_twin_rule_needs_target_local() -> None:
    doc = yaml.safe_load(AGENTS)
    doc["jobs"][1]["target"] = "fs"
    plan = QualificationPlan.model_validate(doc)
    assert _twin_errors("agents-per-node.yaml", plan, 1) == [
        f"{LOCAL}: target 'fs' is not 'local'"
    ]


FLEET = (ROOT / "examples" / "plans" / "capacity-fleet.yaml").read_text()
GATE = (
    "  # gated: run only in its own pass, after the storage owner agrees to more than\n"
    "  # 128 agents per node\n"
)
UNGATED = [
    f"capacity-fleet.yaml jobs[{i}] ({job}): 1024 agents per node, above 128, "
    "without a '# gated:' comment"
    for i, job in ((2, "dense"), (3, "dense-local"))
]
ORPHAN = "capacity-fleet.yaml: a '# gated:' comment sits over no job"
SPARSE = ("[1, 128, 512, 1024]", "[1, 128]")


@pytest.mark.parametrize(
    ("text", "errors"),
    [
        pytest.param(FLEET.replace(GATE, ""), UNGATED, id="dense-ungated"),
        pytest.param(
            FLEET.replace(GATE, GATE + "\n"), [ORPHAN, *UNGATED], id="over-no-job"
        ),
        pytest.param(FLEET.replace(*SPARSE), [], id="128-per-node"),
        pytest.param(FLEET.replace(*SPARSE).replace(GATE, ""), [], id="128-ungated"),
    ],
)
def test_gated_rule_fails(text: str, errors: list[str]) -> None:
    assert _gated_errors("capacity-fleet.yaml", text) == errors


@pytest.mark.parametrize(
    ("stem", "herd"),
    [
        (
            "fork-cost-scaling",
            lambda s: (s.params["num_files"], s.ranks) == (100_000, 64),
        ),
        ("eval-herd", lambda s: s.ranks == 256),
        ("image-stage-in", lambda s: s.ranks == 16),
    ],
)
def test_herds_are_gated(stem: str, herd: Callable[[JobSpec], bool]) -> None:
    """The herds that wait for the storage owner's consent, the 64-rank jobs on a
    100,000-file base and the jobs at the largest rank count of the eval and
    stage-in herds, each sit under a `# gated:` comment, and no other job does."""
    path = ROOT / "examples" / "plans" / f"{stem}.yaml"
    planned = expand(load_plan(path), require_paths=False)
    gated = set(GATED.findall(path.read_text(encoding="utf-8")))
    assert gated == {p.job for p in planned if herd(p.spec)}
