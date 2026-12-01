# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A judgment is only as strong as the evidence behind it. From one fixture per
evidence shape, `prism report --out` makes one judgment, and every view states
it alike: the text it prints, `summary.json`, its CSV export, the graphs page's
data, and the evidence page. Allocations compare by how often each occurs,
rank by rank, a repeat with degraded timing extends no frontier, the run page
reads a sweep level as the frontier does, and a failed or skipped record, or a
planned job without one, never reads as no record."""

import contextlib
import csv
import hashlib
import io
import json
import re
import shutil
from collections.abc import Callable
from datetime import timedelta
from html import unescape
from pathlib import Path
from typing import Any

import pytest
from support import fake_dom
from support.catalog_fixtures import MIB, rec, view_of
from support.explorer_runs import built_runs
from support.node import needs_node
from support.policy import UNMOVED
from support.records import GIT_2_39, GIT_2_43, T0, make_phase, make_record, with_tools
from test_overview import facts_arm, text_of, walk_dom
from test_summary import agent_doc
from test_summary_scaling import CPU_64, agent_records, policy

from prism_bench.cli import main
from prism_bench.dashboard import graphs_page
from prism_bench.dashboard.compare_page import compare_view
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.dashboard.run_page import run_view
from prism_bench.errors import ErrorKind
from prism_bench.evidence import allocation_confound
from prism_bench.plan import QualificationPlan, expand
from prism_bench.plan.evaluate import confounds
from prism_bench.record import ErrorInfo, SideFile, ToolIdentity
from prism_bench.summary import Summary, build_summary

SECOND = 10**9
VIEWS = ("text", "json", "csv", "page", "evidence")
HINT = (
    "; to decide it, run where every cgroup limit is visible, on bare metal or in "
    "a container that shares the host's cgroup namespace, or configure a "
    "cpu_policy collector and give its site profile to prism report as --site "
    "(docs/remote.md#cpu-policy)"
)
"""What a comparison or finding of an unknown CPU allocation says after it."""
SWEEP_HINT = (
    "; to decide it, configure a cpu_policy collector whose readings reach "
    "each rank's namespace root or own cgroup and state since when their "
    "limits held, and give its site profile to prism report as --site "
    "(docs/remote.md#cpu-policy)"
)
"""What a sweep stopped at an unproved CPU allocation says after it."""

UNEQUAL = "effective_cpus differs: 4 (1 of 3) + 8 (2 of 3) vs 4 (2 of 3) + 8 (1 of 3)"
AT_LEAST_4 = "at least 4 nodes (highest level tested; 8 not run)"
NO_QUOTA = {"quota_us": None, "period_us": 100_000}
MACOS_CPU = {"busy_pct": 4.0, "cpus": 10, "allowed_cpus": 10}
"""A rank's `cpu` doc on a host without cgroup v2, such as macOS: no cgroup
field at all."""
V1_CPU = {"busy_pct": 4.0, "cpus": 160, "allowed_cpus": 160, "cpu_max": None}
"""A rank's `cpu` doc on a cgroup v1 host: its `cpu.max` was not read."""
NAMESPACE_CPU = {
    "busy_pct": 4.0,
    "cpus": 160,
    "allowed_cpus": 160,
    "cpu_max": NO_QUOTA,
    "cpu_max_ancestors": [{"quota_us": 4_000_000, "period_us": 100_000}, None],
    "cgroup": "0::/",
    "cgroup_ns_root": True,
}
"""A rank's `cpu` doc inside a cgroup namespace whose root allows 40 CPUs and
whose ancestors above the root are hidden."""
QUOTA_32_CPU = {
    "busy_pct": 4.0,
    "cpus": 160,
    "allowed_cpus": 160,
    "cpu_max": {"quota_us": 3_200_000, "period_us": 100_000},
    "cpu_max_ancestors": [NO_QUOTA],
    "cgroup": "0::/job/task",
    **UNMOVED,
}
"""A rank's `cpu` doc on a host whose every cgroup it read: a 32-CPU quota on
its cgroup `/job/task`."""


def unproved(gap: str) -> str:
    return f"confounded at 1: allocation unproved: {gap}{SWEEP_HINT}"


def report(argv: list[str], out: Path) -> str:
    """Run `prism report <argv> --out <out>` and return the text it prints."""
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        main([*argv, "--out", str(out)])
    return text.getvalue()


def table(out: Path, name: str) -> list[dict[str, str]]:
    with open(out / "csv" / f"{name}.csv") as f:
        return list(csv.DictReader(f))


def graphs(out: Path) -> dict[str, Any]:
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page, re.DOTALL)
    assert found
    return dict(json.loads(found.group(1)))


def evidence(out: Path) -> str:
    """The evidence page's text, tags dropped and spaces collapsed."""
    page = (out / "evidence.html").read_text()
    page = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.DOTALL)
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", page)))


def quota(cpus: int) -> dict[str, int]:
    return {"quota_us": cpus * 100_000, "period_us": 100_000}


def allocations(
    own: list[Any],
    base: list[Any],
    kernels: list[str] | None = None,
    own_fs: str = "nfs4",
    hidden: bool = False,
) -> Callable[[Path], dict[str, Any]]:
    """Three `agent.session` repeats on each of plan targets a and b, the same
    client, a's repeats on the CPU quotas `own` and b's on `base`, each at 100
    steps/s per CPU, judged by the criterion `ops_per_s` median ratio >= 1.5.
    A quota that is a tuple gives each of the repeat's ranks its own quota.
    With `kernels`, each side's repeat k runs on a client of kernel
    `kernels[k]`, and a's target has filesystem type `own_fs`. With `hidden`,
    every rank's cgroups end at a namespace root whose ancestors it cannot
    read, so each allocation is unknown. The judgment is
    the comparison's confounds other than `fs_type`, which a system is, and the
    criterion's verdict."""

    def build(tmp_path: Path) -> dict[str, Any]:
        plan_doc = {
            "schema": "prism.plan/v1",
            "name": "alloc",
            "intent": "agents a vs b",
            "targets": {"a": "/mnt/a", "b": "/mnt/b"},
            "jobs": [
                {
                    "name": "s",
                    "scenario": "agent.session",
                    "target": "a",
                    "ranks": len(own[0]) if isinstance(own[0], tuple) else 1,
                    "repeat": 3,
                    "params": {"agents_per_rank": 8, "iterations": 30000},
                }
            ],
            "criteria": [
                {
                    "job": "s",
                    "phase": "steady",
                    "metric": "ops_per_s",
                    "aggregate": "median",
                    "op": ">=",
                    "value": 1.5,
                    "unit": "ratio",
                    "baseline_target": "b",
                }
            ],
        }
        (tmp_path / "plan.json").write_text(json.dumps(plan_doc))
        recs = tmp_path / "records"
        recs.mkdir()
        left = {"a": list(own), "b": list(base)}
        for i, p in enumerate(expand(QualificationPlan.model_validate(plan_doc))):
            assert isinstance(p.target, str)
            quotas = left[p.target].pop(0)
            start = T0 + timedelta(minutes=i)
            run_id = f"agent.session-{start:%Y%m%dT%H%M%SZ}-0000000{i}"
            (recs / f"{run_id}-agent").mkdir()
            sides, ranks = [], []
            for rank, cpus in enumerate(
                quotas if isinstance(quotas, tuple) else (quotas,)
            ):
                steps = 100 * cpus * 60
                doc = agent_doc([steps // 8] * 8, quota(cpus))
                if hidden:
                    doc["cpu"]["cpu_max_ancestors"].append(None)
                raw = json.dumps(doc).encode()
                path = f"{run_id}-agent/r{rank}-steady.json"
                (recs / path).write_bytes(raw)
                sha = hashlib.sha256(raw).hexdigest()
                sides.append(SideFile(path=path, kind="raw", sha256=sha))
                ranks.append((0, 60 * SECOND, 0, steps))
            r = make_record(
                make_phase(ranks, name="steady"),
                scenario="agent.session",
                job_id=p.spec.job_id,
                run_id=run_id,
                params={"agents_per_rank": 8, "iterations": 30000},
                started_at=start,
                path=f"/mnt/{p.target}",
                fs_type=own_fs if p.target == "a" else "nfs4",
            ).model_copy(update={"side_files": sides})
            if kernels:
                facts = [
                    f.model_copy(update={"kernel": kernels[p.spec.repeat_index]})
                    for f in r.node_facts or []
                ]
                r = r.model_copy(update={"node_facts": facts})
            (recs / f"{run_id}.json").write_text(r.model_dump_json())
        out = tmp_path / "out"
        files = sorted(map(str, recs.glob("*.json")))
        text = report(["report", "--plan", str(tmp_path / "plan.json"), *files], out)
        return _allocation_views(text, out)

    return build


def _allocation_views(text: str, out: Path) -> dict[str, Any]:
    lines = text.splitlines()
    at = lines.index("side by side: b and a")
    head = re.split(r"\s{2,}", lines[at + 1])
    cell = re.split(r"\s{2,}", lines[at + 2])[head.index("confounds")]
    verdict = re.search(r">=\s+1\.50x\s+(\w+)", text)
    assert verdict
    s = json.loads((out / "summary.json").read_text())
    (row,) = [r for r in s["comparisons"] if r["metric"] == "ops_per_s"]
    (exported,) = [r for r in table(out, "comparisons") if r["metric"] == "ops_per_s"]
    (criterion,) = table(out, "criteria")
    selection = graphs(out)["overview"]["selections"]["agent.session:steady"]
    (view,) = [view_of(x["row"], "a", "b") for x in selection.values()]
    assert view is not None
    page = evidence(out)
    word = re.search(r">= 1\.50x [?✓✗] (\w+)", page)
    named = re.search(r"steady: differ in (.*?) The compared cells", page)
    assert word
    stated = "" if named is None else named.group(1)
    # The finding tells how to decide an A/B whose allocation is unknown.
    assert stated.endswith(HINT) == ("effective_cpus unknown" in stated)
    return {
        "text": ("" if cell == "-" else cell, verdict.group(1)),
        "json": (_kind(row["confounds"]), s["criteria"][0]["verdict"]),
        "csv": (_kind(exported["confounds"].split(";")), criterion["verdict"]),
        "page": (
            ", ".join(view["confounds"]),
            *(v["word"] for v in graphs(out)["overview"]["verdicts"].values()),
        ),
        "evidence": (stated.removesuffix(HINT), word.group(1)),
    }


def _kind(confounds: list[str]) -> str:
    return ", ".join(c for c in confounds if c and c != "fs_type")


def sweep(
    level_2: str, cpu: dict[str, Any] | None = None
) -> Callable[[Path], dict[str, Any]]:
    """A 1, 2, and 4 node `agent.session` sweep at 720, 1440, and 2304 steps/s,
    three repeats a level, every allocation and raw file complete, each rank on
    64 CPUs, or with the raw `cpu` doc `cpu` when given, with readings that
    prove a `cpu` doc that read every ancestor. `level_2` changes each
    level 2 repeat as `_change_level_2` does, or, as `one-of-four-<how>`, adds a
    fourth level 2 repeat changed so (`_fourth_repeat`). The judgment is the frontier, level 2's verdict, how
    many of its repeats do not count for degraded timing, a busy client, or
    work exhausted, and whether level 2 counts toward a peak, solid, which
    `marks` gives for the run page's point, the compare page's point, and the
    graphs page's marks too."""

    def build(tmp_path: Path) -> dict[str, Any]:
        rates = {1: 720, 2: 1440, 4: 2304}
        agent_records(tmp_path, "nodes", rates, cpu=cpu or CPU_64)
        if level_2.startswith("one-of-four-"):
            _fourth_repeat(tmp_path, level_2.removeprefix("one-of-four-"))
        _change_level_2(tmp_path, level_2)
        out = tmp_path / "out"
        with built_runs() as runs:
            text = report(["report", str(tmp_path), *policy(tmp_path)], out)
        (line,) = [
            x
            for x in text.splitlines()
            if "agent.session: slowdown rule: nodes on" in x
        ]
        s = json.loads((out / "summary.json").read_text())
        (row,) = s["agent_scaling"]
        (exported,) = table(out, "agent_scaling")
        levels = [json.loads(x) for x in exported["levels"].split(";")]
        (run,) = [run_view(r) for r in runs]
        (answer,) = [a for b in run.benchmarks for a in b.answers if "nodes on" in a]
        page = evidence(out)
        stated = re.search(r"nodes on .*?\) Evidence ledger", page)
        assert stated
        steady = [
            p
            for b in run.benchmarks
            for part in b.parts
            if part.id == "steady"
            for p in part.points
            if p.at["ranks"] == "2"
        ]
        compared = compare_view(
            runs, Summary.model_validate_json((out / "summary.json").read_text())
        )
        paired = [
            p
            for b in compared.benchmarks
            for part in b.parts
            if part.id == "steady"
            for p in part.points
            if p.at["ranks"] == "2"
        ]
        drawn = [
            pt
            for b in graphs(out)["benchmarks"]
            if b["name"] == "agent.session"
            for part in b["parts"]
            for d in [part["lead"], *part["support"]]
            for series in d["spec"].get("series", [])
            for pt in series["points"]
            if pt["nodes"] == 2
        ]
        return {
            "text": _answer(line),
            "json": _level(row["text"], row["levels"][1]),
            "csv": _level(exported["text"], levels[1]),
            "page": _answer(answer),
            "evidence": _answer(stated.group(0)),
            "marks": {
                "run": [p.solid for p in steady],
                "compare": [p.solid for p in paired],
                "graphs": sorted({not pt["hollow"] for pt in drawn}),
            },
            "busy": {
                "run": ["busy client" in p.caveats for p in steady],
                "compare": ["busy client" in p.caveats for p in paired],
                "graphs": sorted({"busy client" in pt["caveats"] for pt in drawn}),
            },
        }

    return build


def _change_level_2(root: Path, how: str) -> None:
    """Change each level 2 repeat of the sweep under `root` as `_change_repeat`
    does."""
    for path in sorted(root.glob("*.json")):
        if json.loads(path.read_text())["ranks"]["num_nodes"] == 2:
            _change_repeat(root, path, how)


def _change_repeat(
    root: Path, path: Path, how: str, cpu: dict[str, Any] | None = None
) -> None:
    """Change the repeat whose record is `path` under `root`: with `degraded`,
    give it a 30 s skew bound over its 60 s window, with `busy`, mark its client
    not idle, with `exhausted`, let one of its two ranks run every agent's
    `iterations` steps before the stonewall that ends its steady phase, with `rank-cpus`, run its rank 1
    on 256 CPUs, and with `cpu`, give each rank's raw steady doc the `cpu` doc
    `cpu`. Any other `how` leaves it as it is."""
    doc = json.loads(path.read_text())
    if how == "degraded":
        for p in doc["phases"]:
            p |= {"skew_bound_ns": 30 * SECOND, "timing_quality": "degraded"}
    if how == "busy":
        doc["client_idle"] = False
    if how == "exhausted":
        for p in doc["phases"]:
            if p["name"] == "steady":
                p |= {"stonewall_ns": p["wall_ns"], "exhausted_ranks": 1}
    for side in doc["side_files"]:
        raw_path = root / side["path"]
        if not raw_path.name.endswith("-steady.json") or not raw_path.exists():
            continue
        raw = json.loads(raw_path.read_text())
        if how == "rank-cpus" and raw_path.name == "r1-steady.json":
            raw["cpu"] |= {"cpus": 256, "allowed_cpus": 256}
        elif how == "cpu" and cpu is not None:
            raw["cpu"] = cpu
        elif how == "exhausted" and raw_path.name == "r0-steady.json":
            raw["agent_ops"] = [doc["params"]["iterations"]] * len(raw["agent_ops"])
        else:
            continue
        raw_path.write_text(json.dumps(raw))
        side["sha256"] = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(doc))


_DROPS = {
    "degraded": "degraded timing",
    "busy": "busy client",
    "exhausted": "work exhausted",
}


def _answer(line: str) -> tuple[str, str, str, bool]:
    found = re.search(r"nodes on \S+: (.*?); levels (.*)", line)
    assert found
    level = next(x for x in found.group(2).split("; ") if x.startswith("2 "))
    # The parts may hold parentheses of their own, so the verdict's run to the
    # level's last `)`.
    verdict, _, parts = level.partition(" (")
    parts = parts[: parts.rfind(")")]
    words = "|".join(_DROPS.values())
    drops = re.findall(rf"\d+ (?:{words})", parts)
    solid = verdict != "2 hollow" and "confounded:" not in parts
    return found.group(1), verdict, ", ".join(drops), solid


def _level(text: str, level: dict[str, Any]) -> tuple[str, str, str, bool]:
    drops = ", ".join(f"{level[k]} {w}" for k, w in _DROPS.items() if level[k])
    solid = level["verdict"] != "hollow" and level["confound"] in (None, "")
    return text, f"{level['level']} {level['verdict']}", drops, solid


def board(status: str | None) -> Callable[[Path], dict[str, Any]]:
    """Six 2-rank `swarm.board` records on one target that ended with `status`,
    each holding its two phases, or with None, one `metadata.create` record and
    no board record. The judgment is why the target has no board cell, which
    the run page states as well."""

    def build(tmp_path: Path) -> dict[str, Any]:
        recs = tmp_path / "records"
        recs.mkdir()
        kind = (
            ErrorKind.VERIFY_MISMATCH
            if status == "failed"
            else ErrorKind.MISSING_DEPENDENCY
        )
        for i in range(6 if status else 0):
            start = T0 + timedelta(minutes=i)
            phases = [
                make_phase(
                    [(0, SECOND, 0, 10), (1, SECOND, 0, 10)], name=n, started_at=start
                )
                for n in ("visibility", "race")
            ]
            r = make_record(
                *phases,
                scenario="swarm.board",
                params={"boards": 1},
                started_at=start,
                path="/mnt/fs",
                fs_type="lustre",
                status="failed" if status == "failed" else "skipped",
                error=ErrorInfo(kind=kind, message="stopped", rank=1),
            )
            (recs / f"{r.run_id}.json").write_text(r.model_dump_json())
        if status is None:
            r = make_record(
                make_phase([(0, SECOND, 0, 10), (1, SECOND, 0, 10)], name="create"),
                scenario="metadata.create",
                path="/mnt/fs",
                fs_type="lustre",
            )
            (recs / f"{r.run_id}.json").write_text(r.model_dump_json())
        out = tmp_path / "out"
        with built_runs() as explorer_runs:
            text = report(["report", str(recs)], out)
        said = re.search(
            r"swarm\.board: no number, \d+ of \d+ repeats (\w+) \((\w+)\)", text
        )
        runs = json.loads((out / "summary.json").read_text())["runs"]
        view = graphs(out)["overview"]
        reasons = {
            c["reason"]
            for rows in view["boards"].values()
            for r in rows
            if r["benchmark"] == "swarm.board"
            for c in r["cells"]
        }
        rail = {
            why
            for r in view["rail"]
            if r["name"] == "swarm.board"
            for at in r["reasons"].values()
            for why in at.values()
        }
        assert reasons == rail
        page = evidence(out)
        named = re.search(
            r"\d+ records (\w+) on \S+ swarm\.board .*?: (\w+) on rank", page
        )
        answers = [
            a
            for run in explorer_runs
            for b in run_view(run).benchmarks
            if b.name == "swarm.board"
            for a in b.answers
        ]
        ran = re.search(
            r"no number, \d+ of \d+ repeats (\w+) \((\w+)\)", " ".join(answers)
        )
        return {
            "text": f"{said.group(1)}: {said.group(2)}" if said else "no record",
            "json": _run_reason(runs),
            "csv": _run_reason(table(out, "runs")),
            "page": ", ".join(sorted(reasons)),
            "evidence": f"{named.group(1)}: {named.group(2)}" if named else "no record",
            "run": f"{ran.group(1)}: {ran.group(2)}" if ran else "no record",
        }

    return build


def _run_reason(runs: list[dict[str, Any]]) -> str:
    found = {
        f"{r['status']}: {r['error_kind']}"
        for r in runs
        if r["scenario"] == "swarm.board" and r["selected"] in (True, "true")
    }
    return ", ".join(sorted(found)) or "no record"


CASES = [
    ("equal-allocations", allocations([4, 8, 8], [4, 8, 8]), ("", "fail")),
    (
        "unequal-frequencies",
        allocations([4, 8, 8], [4, 4, 8]),
        (UNEQUAL, "inconclusive"),
    ),
    (
        "disjoint-allocations",
        allocations([4, 4, 4], [8, 8, 8]),
        ("effective_cpus differs: 4 vs 8", "inconclusive"),
    ),
    (
        "paired-differently",
        allocations([4, 8, 8], [8, 4, 8], ["6.8", "6.9", "6.9"]),
        ("effective_cpus differs by client", "inconclusive"),
    ),
    (
        "paired-differently-across-filesystems",
        allocations([4, 8, 8], [8, 4, 8], ["6.8", "6.9", "6.9"], "lustre"),
        ("effective_cpus differs by client", "inconclusive"),
    ),
    (
        "rank-allocations-differ",
        allocations([(8, 64)] * 3, [(8, 8)] * 3),
        ("effective_cpus differs by rank: 8/64 vs 8/8", "inconclusive"),
    ),
    (
        "hidden-equal-allocations",
        allocations([4, 8, 8], [4, 8, 8], hidden=True),
        ("effective_cpus unknown", "inconclusive"),
    ),
    (
        "hidden-half-cpus",
        allocations([4, 4, 4], [8, 8, 8], hidden=True),
        ("effective_cpus unknown", "inconclusive"),
    ),
    (
        "healthy-timing",
        sweep("healthy"),
        (f"{AT_LEAST_4} at 64 CPUs per rank", "2 pass", "", True),
    ),
    (
        "known-quota",
        sweep("healthy", QUOTA_32_CPU),
        (f"{AT_LEAST_4} at 32 CPUs per rank", "2 pass", "", True),
    ),
    (
        "no-cgroup-fields",
        sweep("healthy", MACOS_CPU),
        (unproved("effective_cpus not readable"), "2 pass", "", False),
    ),
    (
        "cgroup-v1",
        sweep("healthy", V1_CPU),
        (unproved("effective_cpus not readable"), "2 pass", "", False),
    ),
    (
        "cgroup-namespace",
        sweep("healthy", NAMESPACE_CPU),
        (
            unproved(
                "effective_cpus at most 40 CPUs "
                "(configured allocation hidden above the namespace root)"
            ),
            "2 pass",
            "",
            False,
        ),
    ),
    (
        "degraded-middle-level",
        sweep("degraded"),
        (
            "unknown beyond 1 at 64 CPUs per rank",
            "2 hollow",
            "3 degraded timing",
            False,
        ),
    ),
    (
        "busy-client-middle-level",
        sweep("busy"),
        (f"{AT_LEAST_4} at 64 CPUs per rank", "2 pass", "3 busy client", True),
    ),
    (
        "work-exhausted-middle-level",
        sweep("exhausted"),
        ("unknown beyond 1 at 64 CPUs per rank", "2 hollow", "3 work exhausted", False),
    ),
    (
        "one-of-four-degraded",
        sweep("one-of-four-degraded"),
        (
            f"{AT_LEAST_4} at 64 CPUs per rank",
            "2 pass",
            "1 degraded timing",
            True,
        ),
    ),
    (
        "one-of-four-busy",
        sweep("one-of-four-busy"),
        (
            f"{AT_LEAST_4} at 64 CPUs per rank",
            "2 pass",
            "1 busy client",
            True,
        ),
    ),
    (
        "middle-level-rank-allocations-differ",
        sweep("rank-cpus"),
        (
            (
                "unknown beyond 1 at 64 CPUs per rank; confounded at 2: "
                "effective_cpus differs (64 vs 64 + 256)"
            ),
            "2 pass",
            "",
            False,
        ),
    ),
    ("failed-only", board("failed"), "failed: verify_mismatch"),
    (
        "skipped-only",
        board("skipped"),
        {"page": "skipped: stopped", "*": "skipped: missing_dependency"},
    ),
    ("absent", board(None), "no record"),
]


@pytest.mark.parametrize(
    ("build", "expected"),
    [(b, e) for _, b, e in CASES],
    ids=[n for n, *_ in CASES],
)
def test_one_judgment_in_every_view(
    tmp_path: Path, build: Callable[[Path], dict[str, Any]], expected: Any
) -> None:
    """Equal allocations compare clean, so the criterion follows the ratio of 1
    and fails 1.5. Allocations of other frequencies, or disjoint ones, name the
    confound and leave the criterion inconclusive, and so do equal allocations
    on equal clients that the two sides pair differently, across filesystem
    types too, and ranks on 8 and 64 CPUs beside ranks on 8 and 8, whose least
    rank is alike. Equal or halved CPUs whose allocation a cgroup namespace
    hides stay confounded too. Healthy timing extends the frontier to 4 nodes
    at the allocation it names, 64 or 32 CPUs per rank, when that allocation is
    known. Without cgroup fields, on cgroup v1, or in a namespace, where every
    level saw the same CPUs but the allocation is unproved, no frontier is
    stated: level 1 is confounded with the reason and the hint. Three
    level 2 repeats with degraded timing or with work exhausted stop it before
    level 2 while level 4 keeps its own verdict, as a level 2 rank on 256 CPUs
    beside level 1's 64 stops it at the confound. One of four level 2 repeats
    with degraded timing leaves 3 that count, so level 2 passes. Level 2
    repeats on a busy client count, so three or one of four of them leave the
    frontier at 4 and level 2 solid in every view, with `busy client` named. The run page's point, the compare page's
    point, and the graphs page's marks of level 2 are solid exactly when the
    sweep counts the level, and each names `busy client` exactly when the
    level does. Failed, skipped, and absent board records give
    three distinct reasons, on the run page too, and the graphs page names a
    skip by its message. Each view states the judgment alike."""
    got = build(tmp_path)
    marks = got.pop("marks", None)
    busy = got.pop("busy", None)
    assert set(VIEWS) <= set(got)
    want = expected if isinstance(expected, dict) else {"*": expected}
    assert got == {k: want.get(k, want["*"]) for k in got}
    if marks is not None:
        assert marks == {
            "run": [expected[3]],
            "compare": [expected[3]],
            "graphs": [expected[3]],
        }
        caveat = "busy client" in expected[2]
        assert busy == {"run": [caveat], "compare": [caveat], "graphs": [caveat]}


_GAP = "below 2 ranks, where the point is hollow"
_KEEPS = (
    "keeps scaling to 4 ranks, reaching 2,304 steps/s",
    "Peak 2,304 steps/s at 4 ranks",
    "No supported decrease: no step falls beyond the spread",
    ["yes", "yes", "yes"],
)
_PASS_2 = "2 pass (efficiency 1, p99 ratio 1, slowest ratio 1, effective_cpus 64"
_HOLLOW_2 = "0 of 3 repeats count, 3 degraded timing"
_RANK_256 = "effective_cpus differs (64 vs 64 + 256)"


def _hollow_at_2(why: str) -> tuple[str, str, str, list[str], str]:
    """The expectation of a 720, 1440, 2304 steps/s sweep whose level 2 is
    hollow for `why`."""
    return (
        (
            "goes from 720 steps/s at 1 to 2,304 steps/s at 4 ranks, with no "
            "scaling call because 1 of 3 points is hollow"
        ),
        f"Peak {_GAP}: 720 steps/s at 1 rank",
        f"No supported decrease: fewer than 2 solid points {_GAP}",
        ["yes", f"no: {why}", "no: past the hollow point at 2 ranks"],
        f"2 hollow ({why})",
    )


def _fourth_repeat(root: Path, how: str) -> None:
    """Add a fourth level 2 repeat to the sweep under `root`, a copy of the first
    changed as `_change_repeat` changes it with `how`, of a job of its own whose
    readings copy the first's."""
    src = next(
        p
        for p in sorted(root.glob("*.json"))
        if json.loads(p.read_text())["ranks"]["num_nodes"] == 2
    )
    new = src.stem.replace(src.stem.split("-")[1], "20990101T000000Z")
    job = json.loads(src.read_text())["job_id"]
    text = src.read_text().replace(src.stem, new).replace(job, f"{job}-copy")
    (root / f"{new}.json").write_text(text)
    shutil.copytree(root / f"{src.stem}-agent", root / f"{new}-agent")
    for reading in (root / "policy" / job).rglob("*.json"):
        moved = (
            root / "policy" / f"{job}-copy" / reading.relative_to(root / "policy" / job)
        )
        moved.parent.mkdir(parents=True, exist_ok=True)
        moved.write_text(reading.read_text().replace(job, f"{job}-copy"))
    _change_repeat(root, root / f"{new}.json", how)


@needs_node
@pytest.mark.parametrize(
    ("rates", "level_2", "expected"),
    [
        ({1: 720, 2: 1440, 4: 2304}, "healthy", (*_KEEPS, f"{_PASS_2})")),
        (
            {1: 720, 2: 1440, 4: 2304},
            "degraded",
            (
                (
                    "goes from 720 steps/s at 1 to 2,304 steps/s at 4 ranks, with no "
                    "scaling call because 1 of 3 points is hollow"
                ),
                f"Peak {_GAP}: 720 steps/s at 1 rank",
                f"No supported decrease: fewer than 2 solid points {_GAP}",
                ["yes", f"no: {_HOLLOW_2}", "no: past the hollow point at 2 ranks"],
                f"2 hollow ({_HOLLOW_2})",
            ),
        ),
        (
            {1: 720, 2: 1440, 4: 2304},
            "busy",
            (*_KEEPS, f"{_PASS_2}, 3 busy client)"),
        ),
        (
            {1: 720, 2: 1440, 4: 2304},
            "exhausted",
            _hollow_at_2("0 of 3 repeats count, 3 work exhausted"),
        ),
        (
            {1: 720, 2: 1440, 4: 400},
            "degraded",
            (
                (
                    "goes from 720 steps/s at 1 to 400 steps/s at 4 ranks, with no "
                    "scaling call because 1 of 3 points is hollow"
                ),
                f"Peak {_GAP}: 720 steps/s at 1 rank",
                f"No supported decrease: fewer than 2 solid points {_GAP}",
                ["yes", f"no: {_HOLLOW_2}", "no: past the hollow point at 2 ranks"],
                f"2 hollow ({_HOLLOW_2})",
            ),
        ),
        (
            {1: 720, 2: 1440, 4: 2304},
            "one-of-four-degraded",
            (*_KEEPS, f"{_PASS_2}, 3 of 4 repeats count, 1 degraded timing)"),
        ),
        (
            {1: 720, 2: 1440, 4: 2304},
            "rank-cpus",
            (
                (
                    "goes from 720 steps/s at 1 to 2,304 steps/s at 4 ranks, with no "
                    "scaling call because 1 of 3 points is hollow"
                ),
                f"Peak {_GAP}: 720 steps/s at 1 rank",
                f"No supported decrease: fewer than 2 solid points {_GAP}",
                [
                    "yes",
                    f"no: confounded: {_RANK_256}",
                    "no: past the hollow point at 2 ranks",
                ],
                (
                    "2 pass (efficiency 1, p99 ratio 1, slowest ratio 1, "
                    f"effective_cpus 64 + 256, confounded: {_RANK_256})"
                ),
            ),
        ),
    ],
    ids=[
        "healthy",
        "degraded-middle-level",
        "busy-client-middle-level",
        "work-exhausted-middle-level",
        "degraded-then-falls",
        "one-of-four",
        "confounded-middle-level",
    ],
)
def test_scale_call_reads_no_level_past_a_hollow_one(
    tmp_path: Path,
    rates: dict[int, int],
    level_2: str,
    expected: tuple[str, str, str, list[str], str],
) -> None:
    """The run page's scaling clause, which `prism report` prints too, and its
    scaling table's peak and knee read only the solid points below the first
    hollow one, as the frontier stops at the first level that does not count,
    and the table's last column says which points they read. The frontier
    gives level 2 the verdict the run page and the compare page read. A healthy
    sweep keeps scaling to 4, and so does one whose level 2 repeats ran on a
    busy client, which count. Level 2 repeats with degraded timing or with
    work exhausted leave one solid point below it, so neither
    4's rise nor its fall becomes a call, a knee, or the peak. A
    fourth level 2 repeat with degraded timing leaves 3 that count, so level 2
    is solid on the run page as in the frontier, and a level 2 rank on 256 CPUs
    beside level 1's 64 confounds level 2 on both."""
    agent_records(tmp_path, "nodes", rates)
    if level_2 == "one-of-four-degraded":
        _fourth_repeat(tmp_path, "degraded")
    _change_level_2(tmp_path, level_2)
    out = tmp_path / "out"
    with built_runs() as runs:
        text = report(["report", str(tmp_path), *policy(tmp_path)], out)
    (printed,) = [
        x.split(", op latency")[0].removeprefix("  agent.session: ")
        for x in text.splitlines()
        if x.startswith("  agent.session: ")
        and not x.startswith(("  agent.session: held on", "  agent.session: slowdown"))
    ]
    (level_2,) = re.findall(r"; (2 \w+ \(.*?\));", text)
    (run,) = [run_view(r) for r in runs]
    (answer,) = [
        a.split(", op latency")[0].removeprefix("agent.session: ")
        for b in run.benchmarks
        for a in b.answers
        if not a.startswith(("agent.session: held on", "agent.session: slowdown"))
    ]
    lines = [
        ln
        for b in run.benchmarks
        for p in b.parts
        for w in p.sweeps
        for ln in w.lines
        if w.x == "ranks"
    ]
    table = fake_dom.dom((out / "explorer" / "run.html").read_text(), "scaling")
    rows = [n for n in walk_dom(table) if n.get("tag") == "tr"][1:]
    counts = [
        text_of([c for c in r["children"] if isinstance(c, dict)][-1]) for r in rows
    ]
    compared = compare_view(
        runs, Summary.model_validate_json((out / "summary.json").read_text())
    )
    solid = [
        p.solid
        for b in compared.benchmarks
        for part in b.parts
        if part.id == "steady"
        for p in part.points
    ]
    assert (
        printed,
        answer,
        [(ln.peak, ln.knee) for ln in lines],
        counts,
        level_2,
        solid,
    ) == (
        expected[0],
        expected[0],
        [expected[1:3]],
        expected[3],
        expected[4],
        [not c.startswith("no: ") or c.startswith("no: past") for c in expected[3]],
    )


def test_compare_page_reads_the_sweep_of_each_run(tmp_path: Path) -> None:
    """Two runs of one sweep whose level 2 rank 1 runs on 256 CPUs beside level
    1's 64: the compare page reads level 2 of each run as confounded, as each
    run's own run page does, not only the first run's."""
    for name, run_id in (("one", "00000000"), ("two", "11111111")):
        root = tmp_path / name
        root.mkdir()
        rates = {1: 720, 2: 1440, 4: 2304}
        agent_records(root, "nodes", rates, policy=tmp_path / "policy")
        _change_level_2(root, "rank-cpus")
        for path in sorted(root.glob("*.json")):
            text = path.read_text().replace("-00000000", f"-{run_id}")
            path.unlink()
            (root / path.name.replace("-00000000", f"-{run_id}")).write_text(text)
        for agent in sorted(root.glob("*-agent")):
            agent.rename(agent.with_name(agent.name.replace("-00000000", f"-{run_id}")))
    out = tmp_path / "out"
    with built_runs() as runs:
        report(
            [
                "report",
                "--run",
                f"one={tmp_path / 'one'}",
                "--run",
                f"two={tmp_path / 'two'}",
                *policy(tmp_path),
            ],
            out,
        )
    compared = compare_view(
        sorted(runs, key=lambda run: run.id),
        Summary.model_validate_json((out / "summary.json").read_text()),
    )
    assert [
        (p.run, p.at["ranks"], p.solid)
        for b in compared.benchmarks
        for part in b.parts
        if part.id == "steady"
        for p in part.points
    ] == [
        ("one", "1", True),
        ("one", "2", False),
        ("one", "4", True),
        ("two", "1", True),
        ("two", "2", False),
        ("two", "4", True),
    ]


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (
            [((4.0, "x"),), ((8.0, "x"),)],
            [((4.0, "x"),), ((4.0, "x"),), ((8.0, "x"),), ((8.0, "x"),)],
            None,
        ),
        (
            [((4.0, "x"),), ((8.0, "y"),)],
            [((8.0, "x"),), ((4.0, "y"),)],
            "effective_cpus differs by client",
        ),
        ([((4.0, "x"),), ((8.0, "x"),)], [((4.0, "y"),), ((8.0, "y"),)], None),
        (
            [((8.0, "x"), (64.0, "x"))],
            [((8.0, "x"), (8.0, "x"))],
            "effective_cpus differs by rank: 8/64 vs 8/8",
        ),
        (
            [((8.0, "x"), (64.0, "y"))],
            [((64.0, "x"), (8.0, "y"))],
            "effective_cpus differs by client",
        ),
        ([((8.0, "x"),)], [None], "effective_cpus unknown"),
        ([((8.0, "x"),)], [], "effective_cpus unknown"),
        ([], [], None),
    ],
    ids=[
        "normalized-shares",
        "paired-differently",
        "clients-differ",
        "ranks-differ",
        "ranks-paired-differently",
        "unknown",
        "no-side",
        "none",
    ],
)
def test_allocations_compare_by_share_and_client(
    a: list[Any], b: list[Any], expected: str | None
) -> None:
    """Shares compare after normalizing, so 4 and 8 once each match 4 and 8 twice
    each. The same allocations on the same clients paired the other way differ
    by client, record by record or rank by rank. Clients that differ are the
    client confound's to name. Ranks on 8 and 64 CPUs differ from ranks on 8
    and 8, whose least rank is alike. A side with an unknown allocation, or
    with no record beside one with records, is unknown."""
    assert allocation_confound(a, b) == expected


@pytest.mark.parametrize(
    ("c_cpus", "kernels", "expected"),
    [
        ([4, 8, 8], ["6.9"] * 3, []),
        (
            [4, 4, 8],
            ["6.9"] * 3,
            [
                "effective_cpus differs: 4 (2 of 3) + 8 (1 of 3) vs 4 (1 of 3) + 8 (2 of 3)"
            ],
        ),
        ([8, 4, 8], ["6.8", "6.9", "6.9"], ["effective_cpus differs by client"]),
    ],
    ids=["equal", "other-frequencies", "paired-differently"],
)
def test_unjoined_pair_compares_allocations_by_share(
    c_cpus: list[int], kernels: list[str], expected: list[str]
) -> None:
    """No `comparisons` row joins b with c, so the graphs page judges the pair
    itself, by the same share rule as the summary: b on 4, 8, and 8 CPUs beside
    c on the same shares compares clean, and beside c on 4, 4, and 8 names
    both sides' counts, c first as the target. With repeat k of b and of c on a
    client of kernel `kernels[k]`, c on 8, 4, and 8 CPUs holds b's shares of
    allocations and of clients but pairs them the other way."""
    cpus = {"a": [8, 8, 8], "b": [4, 8, 8], "c": c_cpus}
    records = [
        r.model_copy(update={"params": {**r.params, "iterations": 30000}})
        for x in "abc"
        for r in facts_arm(x, "EPYC", 64, "6.9", SECOND, "agent.session", "steady")
    ]
    records = [
        r
        if r.run_id[0] == "a"
        else r.model_copy(
            update={
                "node_facts": [
                    f.model_copy(update={"kernel": kernels[int(r.run_id[1])]})
                    for f in r.node_facts or []
                ]
            }
        )
        for r in records
    ]
    raws = {
        r.run_id: {
            "steady": [agent_doc([100], quota(cpus[r.run_id[0]][int(r.run_id[1])]))]
        }
        for r in records
    }
    s = build_summary(records, runs={r.run_id: r.run_id[0] for r in records}, raws=raws)
    runs = build_explorer(s, {r.run_id + ".json": r for r in records})
    view = graphs_page.graphs_view(runs, s, "t")
    v = view_of(
        view.overview.selections["agent.session:steady"]['["1r·1n",[]]'].row, "b", "c"
    )
    assert v is not None and v["confounds"] == expected


def _stop(
    cap: bool, minute: int, path: str = "/mnt/fixture", run_id: str | None = None
) -> Any:
    """A 2-rank `data.write` repeat on `path` that ran out of work before its
    10 s stonewall, with `cap`, or that its 1 s stonewall ended."""
    stonewall, wall = (10 * SECOND, SECOND) if cap else (SECOND, SECOND + 1)
    phase = make_phase([(0, wall, SECOND, 1000)] * 2, stonewall_ns=stonewall)
    started = T0 + timedelta(minutes=minute)
    return make_record(phase, started_at=started, path=path, run_id=run_id)


@pytest.mark.parametrize(
    ("own", "base", "expected"),
    [
        ([True, False, False], [True, False, False], set()),
        ([True, False], [True, True, False, False], set()),
        (
            [True, False, False],
            [True, True, False],
            {
                (
                    "stop differs: duration (2 of 3) + work cap (1 of 3) vs "
                    "duration (1 of 3) + work cap (2 of 3)"
                )
            },
        ),
    ],
    ids=["same", "normalized-shares", "other-frequencies"],
)
def test_stops_compare_by_share(
    own: list[bool], base: list[bool], expected: set[str]
) -> None:
    """Two sides whose repeats ended by the work cap and by the stonewall as
    often compare clean, and sides that end both ways at other frequencies name
    each side's stops with their counts."""
    a = [_stop(cap, i) for i, cap in enumerate(own)]
    b = [_stop(cap, 10 + i) for i, cap in enumerate(base)]
    assert confounds(a, b, [], a[0].phases[0].name).stop == expected


@pytest.mark.parametrize(
    ("c_cap", "expected"),
    [(True, []), (False, ["stop differs: duration vs work cap"])],
    ids=["same", "other-stop"],
)
def test_unjoined_pair_compares_stops_by_share(
    c_cap: bool, expected: list[str]
) -> None:
    """No `comparisons` row joins b with c, so the graphs page judges how their
    phases stopped itself, as the summary does a joined pair: b's repeats ran
    out of work before the stonewall, and c's alike compare clean, while c's
    ended by the stonewall name the stop, c first as the target."""
    caps = {"a": True, "b": True, "c": c_cap}
    records = [
        _stop(caps[x], 10 * n + i, f"/mnt/{x}", f"{x}{i}")
        for n, x in enumerate("abc")
        for i in range(3)
    ]
    s = build_summary(records, runs={r.run_id: r.run_id[0] for r in records})
    runs = build_explorer(s, {r.run_id + ".json": r for r in records})
    view = graphs_page.graphs_view(runs, s, "t")
    v = view_of(
        view.overview.selections["data.write:write"]['["2r·1n",[]]'].row, "b", "c"
    )
    assert v is not None and v["confounds"] == expected


@pytest.mark.parametrize(
    ("c_git", "expected"),
    [
        (GIT_2_43, []),
        (GIT_2_39, ["tools_digest differs: 8a6d22231f153cfc vs 5e6d2d8042d22b50"]),
    ],
    ids=["same", "other-git"],
)
def test_unjoined_pair_compares_toolchains(
    c_git: ToolIdentity, expected: list[str]
) -> None:
    """No `comparisons` row joins b with c, so the graphs page judges their
    toolchains itself, as the summary does a joined pair: c's nodes on b's git
    compare clean, while c's on another git name both digests, c first as the
    target."""
    gits = {"a": GIT_2_43, "b": GIT_2_43, "c": c_git}
    records = [
        with_tools(_stop(True, 10 * n + i, f"/mnt/{x}", f"{x}{i}"), [gits[x]])
        for n, x in enumerate("abc")
        for i in range(3)
    ]
    s = build_summary(records, runs={r.run_id: r.run_id[0] for r in records})
    runs = build_explorer(s, {r.run_id + ".json": r for r in records})
    view = graphs_page.graphs_view(runs, s, "t")
    pairs = view.overview.selections["data.write:write"]['["2r·1n",[]]'].row.pairs
    assert pairs["b"]["c"].confounds == expected


def _dossier(out: Path, benchmark: str = "swarm.board") -> list[str]:
    page = (out / "explorer" / "graphs.html").read_text()
    nodes = walk_dom(fake_dom.dom(page, "families", f"?view=bench&b={benchmark}"))
    return [
        text_of(n) for n in nodes if n.get("attrs", {}).get("class") == "coverage-panel"
    ]


@needs_node
@pytest.mark.parametrize(
    ("status", "line", "title"),
    [
        (
            "failed",
            "failed: verify_mismatch at 2r·2n on lustre:/mnt/fs",
            "lustre:/mnt/fs: stopped",
        ),
        ("skipped", "skipped: stopped at 2r·2n on lustre:/mnt/fs", None),
        (None, "no record on lustre:/mnt/fs", None),
    ],
    ids=["failed", "skipped", "absent"],
)
def test_dossier_names_why_a_board_has_no_cell(
    tmp_path: Path, status: str | None, line: str, title: str | None
) -> None:
    """The Benchmark view of a report whose only board records failed or were
    skipped, drawn by the page's own script, names that outcome at its
    placement, never `no record`, and a report without board records says `no
    record`. The tooltip of a failure's line gives its message, and a skip
    shown whole has none."""
    board(status)(tmp_path)
    page = (tmp_path / "out" / "explorer" / "graphs.html").read_text()
    nodes = walk_dom(fake_dom.dom(page, "families", "?view=bench&b=swarm.board"))
    (panel,) = [n for n in nodes if n.get("attrs", {}).get("class") == "coverage-panel"]
    assert (
        text_of(panel),
        [n["attrs"].get("title") for n in walk_dom(panel) if n.get("tag") == "p"],
    ) == (f"No chart: no system has a cell of this benchmark{line}", [title])


_Runs = list[tuple[str, list[int], dict[str, Any]]]
_GOOD: _Runs = [("ok", [0, 1], {}), ("ok", [0, 0, 1, 1], {})]


def _two_places(tmp_path: Path, bad: _Runs, good: _Runs = _GOOD) -> str:
    """Report three `metadata.create` repeats on nfs4:/mnt/a for each status,
    node of each rank, and params of `good`, by default at 2 ranks and at 4
    ranks, both on 2 nodes, and on lustre:/mnt/b three repeats of each of
    `bad`, and return the graphs page."""
    recs = tmp_path / "records"
    recs.mkdir()
    runs = [("/mnt/a", "nfs4", *g) for g in good]
    runs += [("/mnt/b", "lustre", *b) for b in bad]
    i = 0
    for path, fs, status, nodes, params in runs:
        for _ in range(3):
            start = T0 + timedelta(minutes=i)
            i += 1
            phase = make_phase(
                [(n, SECOND, 0, 1000) for n in nodes], name="create", started_at=start
            )
            kind = "verify_mismatch" if status == "failed" else "missing_dependency"
            r = make_record(
                phase,
                scenario="metadata.create",
                params=params,
                started_at=start,
                path=path,
                fs_type=fs,
                status=status,  # type: ignore[arg-type]
                error=None
                if status == "ok"
                else ErrorInfo(kind=ErrorKind(kind), message="m", rank=0),
            )
            (recs / f"{r.run_id}.json").write_text(r.model_dump_json())
    report(["report", str(recs)], tmp_path / "out")
    return (tmp_path / "out" / "explorer" / "graphs.html").read_text()


_FAILED_2_SKIPPED_4: _Runs = [("failed", [0, 1], {}), ("skipped", [0, 0, 1, 1], {})]
_BOTH = "failed: verify_mismatch, skipped: m"
_BY_DURATION: _Runs = [
    ("ok", [0, 1], {"duration_s": 10}),
    ("ok", [0, 1], {"duration_s": 30}),
]
_EVERY = (
    "1 of 2 selected systems has this cell · lustre:/mnt/b: failed: "
    "verify_mismatch at 2r·2n, skipped: m at 4r·2n"
)


@needs_node
@pytest.mark.parametrize(
    ("good", "bad", "place", "lines"),
    [
        (
            _GOOD,
            _FAILED_2_SKIPPED_4,
            "2r·2n",
            [
                (
                    "1 of 2 selected systems has this cell at 2r·2n · lustre:/mnt/b: "
                    "failed: verify_mismatch"
                ),
                "2r·2n: failed: verify_mismatch",
                _EVERY,
            ],
        ),
        (
            _GOOD,
            _FAILED_2_SKIPPED_4,
            "4r·2n",
            [
                (
                    "1 of 2 selected systems has this cell at 4r·2n · lustre:/mnt/b: "
                    "skipped: m"
                ),
                "4r·2n: skipped: m",
                _EVERY,
            ],
        ),
        (
            _GOOD,
            [("failed", [0, 0, 1, 1], {})],
            "2r·2n",
            [
                (
                    "1 of 2 selected systems has this cell at 2r·2n · lustre:/mnt/b: "
                    "no record"
                ),
                "2r·2n: no record",
                (
                    "1 of 2 selected systems has this cell · lustre:/mnt/b: failed: "
                    "verify_mismatch"
                ),
            ],
        ),
        (
            _BY_DURATION,
            [("failed", [0, 1], {"duration_s": 10})],
            "2r·2n",
            [
                (
                    "1 of 2 selected systems has this cell at 2r·2n · lustre:/mnt/b: "
                    "failed: verify_mismatch"
                ),
                (
                    "1 of 2 selected systems has this cell at 2r·2n · lustre:/mnt/b: "
                    "no record"
                ),
                "2r·2n: failed: verify_mismatch",
                "2r·2n: no record",
            ],
        ),
        (
            _GOOD,
            [("failed", [0, 1], {}), ("skipped", [0, 1], {})],
            "2r·2n",
            [
                (
                    "1 of 2 selected systems has this cell at 2r·2n · lustre:/mnt/b: "
                    f"{_BOTH}"
                ),
                f"2r·2n: {_BOTH}",
                f"1 of 2 selected systems has this cell · lustre:/mnt/b: {_BOTH}",
            ],
        ),
    ],
    ids=[
        "failed-here",
        "skipped-here",
        "failed-elsewhere",
        "failed-in-one-variant",
        "both-at-one-placement",
    ],
)
def test_coverage_gives_the_reason_at_its_placement(
    tmp_path: Path, good: _Runs, bad: _Runs, place: str, lines: list[str]
) -> None:
    """lustre:/mnt/b has no `metadata.create` cell. Read at one placement, each
    chart's coverage line and the answer tile give the reason of that
    placement's records, `no record` where it has none, and a chart over every
    placement gives each reason with its placements when they differ, and
    without them when every reason holds at one placement. With a part per
    `duration_s`, the part of 10 s gives the failure of b's 10 s records, and
    the part of 30 s, of which b has no record, gives `no record`."""
    page = _two_places(tmp_path, bad, good)
    nodes = walk_dom(
        fake_dom.dom(page, "families", f"?view=bench&b=metadata.create&place={place}")
    )
    notes = [text_of(n) for n in nodes if n.get("attrs", {}).get("class") == "note"]
    found = [t for t in notes if "lustre:/mnt/b" in t or t.startswith(f"{place}: ")]
    assert sorted(set(found)) == sorted(lines)


@needs_node
def test_failure_tooltips_hold_the_message(tmp_path: Path) -> None:
    """lustre:/mnt/b's records at 2r·2n failed with the message `m`. The coverage
    lines of the charts at 2r·2n and over every placement, its answer tile, and
    its scoreboard cell read `failed: verify_mismatch`, and their tooltips give
    the message."""
    page = _two_places(tmp_path, [("failed", [0, 1], {})])
    nodes = walk_dom(
        fake_dom.dom(page, "families", "?view=bench&b=metadata.create&place=2r·2n")
    )
    tips = {
        (text_of(n), n["attrs"].get("title"))
        for n in nodes
        if "failed: verify_mismatch" in text_of(n)
        and "note" in n.get("attrs", {}).get("class", "").split()
    }
    have = "1 of 2 selected systems has this cell"
    why = "lustre:/mnt/b: failed: verify_mismatch"
    assert tips == {
        (f"{have} at 2r·2n · {why}", "lustre:/mnt/b: m"),
        (f"{have} · {why}", "lustre:/mnt/b: m"),
        ("2r·2n: failed: verify_mismatch", "m"),
    }
    cells = walk_dom(fake_dom.dom(page, "overview", "?place=2r·2n"))
    assert {
        n["attrs"].get("title")
        for n in cells
        if "l2" in n.get("attrs", {}).get("class", "").split()
        and text_of(n) == "failed: verify_mismatch"
    } == {"failed: verify_mismatch\nm"}


def test_variant_card_takes_its_own_reasons(tmp_path: Path) -> None:
    """`metadata.create` splits into a card per `duration_s`. lustre:/mnt/b's
    records at 10 s failed and it has none at 30 s, so every chart of the 10 s
    card names the failure, over every placement and at 2r·2n, and every chart
    of the 30 s card reads `no record`."""
    _two_places(tmp_path, [("failed", [0, 1], {"duration_s": 10})], _BY_DURATION)
    found = {
        (
            d["spec"]["benchmark"] + " " + d["spec"]["part"],
            json.dumps(d["spec"]["coverage"]["reasons"]),
            json.dumps(d["spec"]["coverage"]["places"]),
        )
        for b in graphs(tmp_path / "out")["benchmarks"]
        for p in b["parts"]
        for d in [p["lead"], *p["support"]]
        if "coverage" in d["spec"]
    }
    assert found == {
        (
            "metadata.create create · duration_s 10",
            '{"lustre:/mnt/b": "failed: verify_mismatch"}',
            '{"2r\\u00b72n": {"lustre:/mnt/b": "failed: verify_mismatch"}}',
        ),
        (
            "metadata.create create · duration_s 30",
            '{"lustre:/mnt/b": "no record"}',
            "{}",
        ),
    }


@needs_node
@pytest.mark.parametrize(
    ("status", "title"),
    [
        ("failed", "lustre:/mnt/fs ○ failed: verify_mismatch\nstopped"),
        ("skipped", "lustre:/mnt/fs ○ skipped: stopped"),
    ],
    ids=["failed", "skipped"],
)
def test_rail_dot_names_why_a_board_has_no_cell(
    tmp_path: Path, status: str, title: str
) -> None:
    """The rail dot of a board whose only records failed or were skipped, drawn
    by the page's own script, names that outcome in its title, and a failure's
    message on the next line."""
    board(status)(tmp_path)
    page = (tmp_path / "out" / "explorer" / "graphs.html").read_text()
    (row,) = [
        n
        for n in walk_dom(fake_dom.dom(page, "rail"))
        if n.get("attrs", {}).get("data-name") == "swarm.board"
    ]
    assert [n["attrs"]["title"] for n in walk_dom(row) if n.get("tag") == "i"] == [
        title
    ]


@needs_node
def test_dossier_of_an_unranked_control_names_its_failure(tmp_path: Path) -> None:
    """`selftest.sleep` has no scoreboard row, so its Benchmark view reads the
    rail's reason, and a failed sleep record reads as failed there too."""
    r = make_record(
        make_phase([(0, SECOND, 0, 10)], name="sleep"),
        scenario="selftest.sleep",
        path="/mnt/fs",
        fs_type="lustre",
        status="failed",
        error=ErrorInfo(kind=ErrorKind.SCENARIO_ERROR, message="stopped", rank=0),
    )
    (tmp_path / f"{r.run_id}.json").write_text(r.model_dump_json())
    report(["report", str(tmp_path / f"{r.run_id}.json")], tmp_path / "out")
    assert _dossier(tmp_path / "out", "selftest.sleep") == [
        (
            "No chart: no system has a cell of this benchmark"
            "failed: scenario_error at 1r·1n on lustre:/mnt/fs"
        )
    ]


def _spec(out: Path, chart: str) -> dict[str, Any]:
    (spec,) = [
        d["spec"]
        for b in graphs(out)["benchmarks"]
        for p in b["parts"]
        for d in [p["lead"], *p["support"]]
        if d["spec"]["id"] == chart
    ]
    return dict(spec)


def test_group_row_gives_every_reason_of_its_level(tmp_path: Path) -> None:
    """On the method group chart of `workflow.copy_tree`, lustre:/mnt/b's
    `copy_file_range` records failed three times and were skipped three times,
    so its row names both, the skip by its message, beside a level that was
    only skipped and one that only failed."""
    skips = {
        "copy_file_range": "server-side copy not offloaded",
        "reflink": "reflink not supported on lustre",
    }
    methods = ("copy", "copy_file_range", "reflink", "hardlink")
    plan: list[tuple[str, str, str, str, ErrorKind | None]] = [
        ("/mnt/a", "nfs4", m, "ok", None) for m in methods
    ]
    plan += [
        ("/mnt/b", "lustre", "copy", "ok", None),
        ("/mnt/b", "lustre", "copy_file_range", "failed", ErrorKind.IO_ERROR),
        (
            "/mnt/b",
            "lustre",
            "copy_file_range",
            "skipped",
            ErrorKind.MISSING_DEPENDENCY,
        ),
        ("/mnt/b", "lustre", "reflink", "skipped", ErrorKind.MISSING_DEPENDENCY),
        ("/mnt/b", "lustre", "hardlink", "failed", ErrorKind.VERIFY_MISMATCH),
    ]
    recs = tmp_path / "records"
    recs.mkdir()
    for i, (path, fs, method, status, kind) in enumerate(
        x for x in plan for _ in range(3)
    ):
        start = T0 + timedelta(minutes=i)
        r = make_record(
            make_phase([(0, SECOND, 0, 10)], name="copy", started_at=start),
            scenario="workflow.copy_tree",
            params={"method": method},
            started_at=start,
            path=path,
            fs_type=fs,
            status=status,  # type: ignore[arg-type]
            error=None
            if kind is None
            else ErrorInfo(
                kind=kind,
                message=skips[method] if status == "skipped" else "m",
                rank=0,
            ),
        )
        (recs / f"{r.run_id}.json").write_text(r.model_dump_json())
    report(["report", str(recs)], tmp_path / "out")
    spec = _spec(
        tmp_path / "out", "workflow.copy_tree:copy:group:latency_p50_ns:method"
    )
    assert {r["label"]: r["missing"] for r in spec["rows"]} == {
        "copy": {},
        "copy_file_range": {
            "lustre:/mnt/b": "failed: io_error, skipped: server-side copy not offloaded"
        },
        "reflink": {"lustre:/mnt/b": "skipped: reflink not supported on lustre"},
        "hardlink": {"lustre:/mnt/b": "failed: verify_mismatch"},
    }


@needs_node
def test_planned_job_without_a_record_reads_missing_record(tmp_path: Path) -> None:
    """A plan runs `data.write` and `swarm.board` on target a at 2 ranks, and
    only the write left records. The text report's job table, the Board cell,
    the rail, and the Benchmark view all say `missing record`, never `no
    record`."""
    plan_doc = {
        "schema": "prism.plan/v1",
        "name": "m",
        "intent": "board on a",
        "targets": {"a": "/mnt/a"},
        "jobs": [
            {"name": "w", "scenario": "data.write", "target": "a", "ranks": 2},
            {
                "name": "b",
                "scenario": "swarm.board",
                "target": "a",
                "ranks": 2,
                "params": {"boards": 1},
            },
        ],
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan_doc))
    recs = tmp_path / "records"
    recs.mkdir()
    for i, p in enumerate(expand(QualificationPlan.model_validate(plan_doc))):
        if p.spec.scenario == "data.write":
            start = T0 + timedelta(minutes=i)
            phase = make_phase(
                [(0, SECOND, 2**20, 10), (1, SECOND, 2**20, 10)],
                name="write",
                started_at=start,
            )
            r = make_record(
                phase, job_id=p.spec.job_id, started_at=start, path="/mnt/a"
            )
            (recs / f"{r.run_id}.json").write_text(r.model_dump_json())
    out = tmp_path / "out"
    files = sorted(map(str, recs.glob("*.json")))
    text = report(["report", "--plan", str(tmp_path / "plan.json"), *files], out)
    view = graphs(out)["overview"]
    assert (
        re.findall(r"\n(swarm\.board .*)", text),
        [
            c["reason"]
            for r in view["boards"]["2r·2n"]
            if r["benchmark"] == "swarm.board"
            for c in r["cells"]
        ],
        [r["reasons"] for r in view["rail"] if r["name"] == "swarm.board"],
        _dossier(out),
    ) == (
        [
            (
                "swarm.board  b    records       -     -          -         -   -      "
                "inconclusive (missing record)"
            )
        ],
        ["missing record"],
        [{"2r·2n": {"a": "missing record"}}],
        [
            "No chart: no system has a cell of this benchmarkmissing record at 2r·2n on a"
        ],
    )


@pytest.mark.parametrize(
    ("fio_ok", "data", "reason"),
    [
        (True, "failed", "data.read failed: io_error"),
        (False, "ok", "fio.job failed: io_error"),
        (True, None, "no data.* twin"),
    ],
    ids=["data-failed", "fio-failed", "no-twin"],
)
def test_fio_ratio_names_the_operand_that_failed(
    tmp_path: Path, fio_ok: bool, data: str | None, reason: str
) -> None:
    """The PRISM / fio ratio chart of a fio match job has no mark for b when one
    operand has no cell. It names the operand whose records failed, `data.read`
    or `fio.job`, and `no data.* twin` only when b has no `data.read` record."""

    def fail(r: Any, ok: bool) -> Any:
        error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="m", rank=0)
        return r if ok else r.model_copy(update={"status": "failed", "error": error})

    def fio(n: int, ok: bool = True) -> Any:
        params = {"job": "match-direct"}
        r = rec("fio.job", "read-1m", 1, 1, 100, nbytes=n * MIB, params=params)
        return fail(r.model_copy(update={"io_mode": "direct"}), ok)

    def read(n: int, ok: bool = True) -> Any:
        params = {"file_size": [MIB], "io_mode": "direct"}
        r = rec("data.read", f"read-{MIB}", 1, 1, 100, nbytes=n * MIB, params=params)
        return fail(r, ok)

    runs = {
        "a": [fio(n) for n in (100, 110, 120)] + [read(n) for n in (88, 99, 110)],
        "b": [fio(n, fio_ok) for n in (100, 110, 120)]
        + [read(n, data == "ok") for n in (88, 99, 110) if data],
    }
    argv = ["report"]
    for name, records in runs.items():
        (tmp_path / name).mkdir()
        for r in records:
            (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    report(argv, tmp_path / "out")
    coverage = _spec(tmp_path / "out", "fio.job:match-direct:ratio:data_over_fio")[
        "coverage"
    ]
    assert (coverage["reasons"], coverage["places"]) == (
        {"b": reason},
        {"1r·1n": {"b": reason}},
    )
