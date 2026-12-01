# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""docs/benchmarks/_shared/check.mjs, which CI runs on the committed tree, names each
stale explainer page, labels file, and SVG and rewrites none of them, build.mjs
refuses a backticked snake_case or _private name that no file of src, tools, tests,
or docs holds, and a figure build refuses a source that is neither a claim path nor a
computation. No .md, .json, .mjs, or .svg file under docs/benchmarks holds a code
line pointer in a form that POINTER matches, each explainer links its benchmark page,
and no claim gives one of the other names that OTHER_NAMES lists or a shipped plan's
name alone or in a shorter path to its file. Each plan file that a claim names runs
its benchmark, no claim says, in a form that NO_PLAN matches, that no plan runs it
when a shipped plan does, and a claim that speaks of the shipped plans, in a form
that SHIPPED_PLANS matches, names each one that runs its benchmark. Each explainer
gives What it measures right after its benchmark page link and before its figures."""

import json
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest
from support.node import find_node, needs_node

from prism_bench.plan.expand import load_plan
from prism_bench.plan.model import QualificationPlan

ROOT = Path(__file__).resolve().parents[2]
STALE = [
    "figures/map/metadata.create.labels.json",
    "figures/seq/data.read.svg",
    "metadata.create.md",
]
# The kinds of file under docs/benchmarks that the pointer scan reads.
SCANNED = {".md", ".json", ".mjs", ".svg"}
CODE_SUFFIX = (
    r"\.(?:py|pyi|sh|mjs|js|c|h|md|json|ya?ml|toml|txt|fio|cfg|ini|html|css|svg)"
)
# A path with a directory or a code or doc suffix, then `:line` or `:first-last`,
# with or without a backtick that closes the path before the colon, or a GitHub
# `#L<line>` anchor. A bare name with no suffix, such as Makefile:12, reads like
# cuda:0, so no branch matches it.
POINTER = re.compile(
    rf"(?:[\w.-]+/)+[\w.-]+`?:\d+(?:-\d+)?|\b[\w-]+{CODE_SUFFIX}`?:\d+(?:-\d+)?"
    r"|#L\d+"
)
# Every POINTER match holds a HINT match. Each branch of HINT starts with a literal
# character, so re finds its candidates fast, and the scan runs the slower POINTER
# only on a file in which HINT finds one.
HINT = re.compile(rf"/[\w.-]*`?:\d|{CODE_SUFFIX}`?:\d|#L\d")
# Each key is the one name of a thing that claims name, and its pattern finds the
# other names that claims gave it. A claim that says just the doc or the page, or its
# doc or page, does not say which, since an explainer shows its own text and links its
# benchmark page. The page cache is no page. SCENARIO_PAGE in test_benchmark_docs.py
# finds the names of the page that start with scenario in every file that git tracks
# but docs/benchmarks/README.md, claims included. A recipe, the fixed plan, and an
# example or reference plan are kinds of plan, and a claim names a plan by its file.
# `misnamed` also finds the name of each shipped plan alone or in a shorter path to
# its file. A claim calls sites/slurm.yaml the shipped Slurm site profile, not by its
# path or a template. The template keys of a launch command name no profile. A claim
# calls the interview of `prism remote site` the site interview, the name that
# src/prism_bench/remote/interview.py gives it. It writes the ranks per node that a
# site profile sets as launch.ranks_per_node and its page cache drop as the site's
# `cache_drop` hook, after the fields of docs/site-profiles.md, so a drop hook or a
# site's hook is another name. The path of interview.py names the module, and a
# ranks_per_node after a `.` or a `{`, such as a record's ranks.ranks_per_node or the
# {ranks_per_node} key of a launch command, names something else.
OTHER_NAMES = {
    "the benchmark page": re.compile(
        r"\b(?:[Tt]he|[Ii]ts) (?:docs?|page)\b(?![- ]cache)|\b[Bb]enchmark(?:'s)? docs?\b"
    ),
    "the plan's file": re.compile(
        r"\b(?:example|reference|fixed) plans?\b|\brecipes?\b"
    ),
    "the shipped Slurm site profile": re.compile(
        r"\bsite (?:file|template)\b|\b(?:[Tt]he|Slurm|shipped) template\b(?! keys?\b)"
        r"|\bSlurm site's|\bexample (?:Slurm )?site\b"
        r"|(?<![Ss]hipped )\bSlurm site profile\b|\bshipped site profile\b"
        r"|\bsites/slurm\.yaml\b"
    ),
    "the site interview": re.compile(
        r"\bSlurm site interview\b|(?<!site )(?<!/)\b[Ii]nterview\b(?!\.py\b)"
    ),
    "launch.ranks_per_node": re.compile(r"(?<![\w.{])ranks_per_node\b"),
    "the site's cache_drop hook": re.compile(r"\b(?:drop|site(?:'s)?) hooks?\b"),
}
# A plan that a claim names by its file, and the forms of a claim that no plan runs
# the benchmark and of a claim about the shipped plans that the plan check reads.
PLAN_FILE = re.compile(r"\bexamples/[\w./-]+\.yaml\b")
NO_PLAN = re.compile(r"\b(?:[Nn]o|[Nn]one of the) (?:shipped |example )?plans? runs?\b")
SHIPPED_PLANS = re.compile(r"\b[Ss]hipped plans\b")


@pytest.mark.integration
@needs_node
def test_stale_files_are_named_and_kept(tmp_path: Path) -> None:
    """Integration, because rebuilding all 36 benchmarks takes about 17 s."""
    bench = tmp_path / "docs" / "benchmarks"
    shutil.copytree(ROOT / "docs" / "benchmarks", bench)
    for rel in STALE:
        (bench / rel).write_bytes((bench / rel).read_bytes() + b"\n")
    before = {rel: (bench / rel).read_bytes() for rel in STALE}

    node = find_node()
    assert node is not None
    done = subprocess.run(
        [node, str(bench / "_shared" / "check.mjs"), "--repo", str(ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 1
    named = [line for line in done.stderr.splitlines() if line.startswith("stale:")]
    assert named == [f"stale: docs/benchmarks/{rel}" for rel in STALE]
    assert {rel: (bench / rel).read_bytes() for rel in STALE} == before


@needs_node
def test_unknown_names_fail_the_build(tmp_path: Path) -> None:
    """A _private name and a snake_case name in no file of the repo each fail the
    page's build, which names the text that gives it. The repo holds one file, the
    page as it was, so every name the page gave before the edit is in a file of
    the repo, and the build greps that one file in place of the whole tree."""
    bench = tmp_path / "benchmarks"
    for rel in ("_shared", "figure/selftest.sleep"):
        shutil.copytree(ROOT / "docs" / "benchmarks" / rel, bench / rel)
    path = bench / "figure" / "selftest.sleep" / "explain.json"
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    shutil.copyfile(path, repo / "docs" / "explain.json")
    for argv in (["init", "-q"], ["add", "docs/explain.json"]):
        subprocess.run(["git", "-C", str(repo), *argv], check=True)
    explain = json.loads(path.read_text())
    # Joined here, so this file does not hold the names the build looks for.
    helper, missing = "_no_such_" + "helper", "no_such_" + "function"
    explain["phases"][1]["span"] += f" See `{helper}`."
    explain["measures"]["details"][0] += f" See `{missing}()`."
    path.write_text(json.dumps(explain))

    node = find_node()
    assert node is not None
    done = subprocess.run(
        [node, str(bench / "_shared" / "build.mjs"), "selftest.sleep"]
        + ["--from", str(bench), "--repo", str(repo)],
        capture_output=True,
        text=True,
        check=False,
    )

    nowhere = "is in no file of src, tools, tests, or docs"
    assert (done.returncode, done.stderr.splitlines()) == (
        1,
        [
            "selftest.sleep: names the code lacks:",
            f"  explain.measures.details[0]: `{missing}` {nowhere}",
            f"  explain.phases[1].span: `{helper}` {nowhere}",
        ],
    )


@needs_node
def test_figure_build_refuses_a_line_source(tmp_path: Path) -> None:
    """A figure source that names a file and line fails the figure's build."""
    bench = ROOT / "docs" / "benchmarks"
    copy = tmp_path / "benchmarks"
    specs = [
        f"figures/{style}/spec/selftest.sleep.json" for style in ("map", "story", "seq")
    ]
    for rel in ["figures/lib.mjs", "figures/map/build.mjs", *specs]:
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(bench / rel, copy / rel)
    shutil.copytree(
        bench / "figure" / "selftest.sleep", copy / "figure" / "selftest.sleep"
    )
    spec_path = copy / "figures" / "map" / "spec" / "selftest.sleep.json"
    spec = json.loads(spec_path.read_text())
    spec["title"]["cite"] = ["src/prism_bench/scenarios/selftest.py:12"]
    spec_path.write_text(json.dumps(spec))

    node = find_node()
    assert node is not None
    done = subprocess.run(
        [node, str(copy / "figures" / "map" / "build.mjs"), "selftest.sleep"],
        capture_output=True,
        text=True,
        check=False,
    )

    title = spec["title"]["text"][:40]
    source = '"src/prism_bench/scenarios/selftest.py:12"'
    why = "which is neither facts:<claim path> nor computed:<how>"
    assert (done.returncode, done.stderr.splitlines()) == (
        1,
        [
            "map/selftest.sleep: 1 problem(s)",
            f'  title "{title}": bad source {source}, {why}',
        ],
    )


@pytest.mark.parametrize(
    ("text", "found"),
    [
        pytest.param(
            "`src/prism_bench/runner.py:2024-2030`",
            ["src/prism_bench/runner.py:2024-2030"],
            id="repo-path-range",
        ),
        pytest.param("in checkpoint.py:67 gives", ["checkpoint.py:67"], id="bare-file"),
        pytest.param("sites/slurm.yaml:7-8", ["sites/slurm.yaml:7-8"], id="yaml"),
        pytest.param(
            "tests/support/fakeslurm/sbatch:12",
            ["tests/support/fakeslurm/sbatch:12"],
            id="no-suffix",
        ),
        pytest.param("[run](../../src/x.py#L12)", ["#L12"], id="line-anchor"),
        pytest.param("see `src/x.py`:12", ["src/x.py`:12"], id="backticked-path"),
        pytest.param(
            "`runner.py`:12-14", ["runner.py`:12-14"], id="backticked-file-range"
        ),
        pytest.param(
            "cuda:0, torch.cuda:0, rank-<r:05d>/f0000000, 1.5:1, 12:30, file:line,"
            " a `#L` anchor, facts:phases[2].span, http://host:8080/x, Makefile:12,"
            " `Makefile`:12",
            [],
            id="not-pointers",
        ),
    ],
)
def test_pointer_pattern(text: str, found: list[str]) -> None:
    assert POINTER.findall(text) == found
    assert all(HINT.search(pointer) for pointer in found)


def pointer_scan(bench: Path) -> tuple[list[str], set[str]]:
    """Return `path:line: pointer` for each POINTER match in a .md, .json, .mjs, or
    .svg file under `bench`, and the paths it read, both relative to `bench`."""
    files = sorted(p for p in bench.rglob("*") if p.suffix in SCANNED and p.is_file())
    hits = []
    for path in files:
        text = path.read_text()
        if not HINT.search(text):
            continue
        for m in POINTER.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            hits.append(f"{path.relative_to(bench).as_posix()}:{line}: {m[0]}")
    return hits, {p.relative_to(bench).as_posix() for p in files}


def test_explainers_name_no_line_of_code(tmp_path: Path) -> None:
    """No .md, .json, .mjs, or .svg file under docs/benchmarks holds a code line
    pointer in a form that POINTER matches, and the scan finds one planted in an
    input or in a figure."""
    hits, read = pointer_scan(ROOT / "docs" / "benchmarks")
    planted = tmp_path / "figure" / "data.read" / "explain.json"
    planted.parent.mkdir(parents=True)
    planted.write_text(
        '{\n  "op": "one read (`src/prism_bench/scenarios/data.py`:12)"\n}\n'
    )
    figure = tmp_path / "figures" / "seq" / "data.read.svg"
    figure.parent.mkdir(parents=True)
    figure.write_text("<svg>\n<text>open, as data.py:12 does</text>\n</svg>\n")

    assert hits == []
    assert {
        "data.read.md",
        "figure/data.read/explain.json",
        "figures/map/spec/data.read.json",
        "figures/story/data.read.labels.json",
        "figures/lib.mjs",
        "figures/BUILDER.md",
        "figures/map/data.read.svg",
    } <= read
    assert pointer_scan(tmp_path)[0] == [
        "figure/data.read/explain.json:2: src/prism_bench/scenarios/data.py`:12",
        "figures/seq/data.read.svg:2: data.py:12",
    ]


def claims(bench: Path) -> Iterator[tuple[str, str, str]]:
    """Yield the benchmark, the JSON path, and the text of each string of each
    figure/<name>/explain.json under `bench`."""
    for path in sorted(bench.glob("figure/*/explain.json")):
        stack: list[tuple[str, object]] = [("", json.loads(path.read_text()))]
        while stack:
            key, node = stack.pop()
            if isinstance(node, dict):
                stack.extend((f"{key}.{k}", v) for k, v in node.items())
            elif isinstance(node, list):
                stack.extend((f"{key}[{i}]", v) for i, v in enumerate(node))
            elif isinstance(node, str):
                yield path.parent.name, key, node


def shipped_plans() -> dict[str, QualificationPlan]:
    """Map each plan under examples/, by its path from the repo root, to the plan."""
    return {
        path.relative_to(ROOT).as_posix(): load_plan(path)
        for path in sorted((ROOT / "examples").rglob("*.yaml"))
    }


def misnamed(bench: Path, plans: dict[str, QualificationPlan]) -> list[str]:
    """Return `name path: other name for one name` for each other name of
    OTHER_NAMES and each other name of a plan of `plans` in a claim of an explain.json
    under `bench`, sorted. The one name of a plan is its path from the repo root, so
    its name alone or in a shorter path to its file, such as `plans/git-clone.yaml`,
    is another name, and its name in the path of another file, such as
    docs/posix-semantics.md, is not."""
    path_of = {plan.name: path for path, plan in plans.items()}
    names = "|".join(map(re.escape, path_of))
    paths = re.compile("|".join(map(re.escape, plans)))
    plan_name = re.compile(
        rf"(?<![\w/.-])(?:{names})(?![\w-])|(?<=/)(?:{names})(?=\.yaml\b)"
    )
    said = list(claims(bench))
    found = [
        f"{name} {key}: {m[0]!r} for {one}"
        for name, key, text in said
        for one, other in OTHER_NAMES.items()
        for m in other.finditer(text)
    ]
    found += [
        f"{name} {key}: {m[0]!r} for {path_of[m[0]]}"
        for name, key, text in said
        for m in plan_name.finditer(paths.sub("", text))
    ]
    return sorted(found)


def test_explainers_link_the_benchmark_page() -> None:
    """Each explainer links its benchmark page and calls it that."""
    bench = ROOT / "docs" / "benchmarks"
    names = sorted(p.parent.name for p in bench.glob("figure/*/explain.json"))
    unlinked = [
        name
        for name in names
        if f"The [benchmark page](../../src/prism_bench/scenarios/docs/{name}.md)"
        not in (bench / f"{name}.md").read_text()
    ]

    assert {"coord.claim", "metadata.list", "swarm.eventlog"} <= set(names)
    assert unlinked == []


def test_explainers_say_what_they_measure_before_the_figures() -> None:
    bench = ROOT / "docs" / "benchmarks"
    figures = bench / "figures"
    names = sorted(p.parent.name for p in bench.glob("figure/*/explain.json"))
    actual, expected = {}, {}
    for name in names:
        paragraphs = (bench / f"{name}.md").read_text().split("\n\n")
        measures = paragraphs.index("## What it measures")
        outline = paragraphs[measures - 1 : measures]
        for paragraph in paragraphs:
            if paragraph.startswith("## "):
                outline.append(paragraph.removeprefix("## "))
            elif paragraph.startswith("**One op:**"):
                outline.append("**One op:**")
        actual[name] = outline
        svg = f"{name}.svg"
        expected[name] = [
            (
                f"The [benchmark page](../../src/prism_bench/scenarios/docs/{name}.md)"
                " is the reference for running this benchmark."
            ),
            "What it measures",
            "**One op:**",
            *(["Where things are"] if (figures / "map" / svg).exists() else []),
            *(["Phase by phase"] if (figures / "story" / svg).exists() else []),
            *(["Every call in order"] if (figures / "seq" / svg).exists() else []),
            "Runs on",
            "Phases and what is timed",
            "What the numbers mean",
            "Workloads it characterizes",
            "At 32 nodes (inferred)",
        ]
    assert {"coord.claim", "metadata.list", "swarm.eventlog"} <= set(names)
    assert actual == expected


@pytest.mark.integration
def test_explainer_claims_call_each_thing_one_name(tmp_path: Path) -> None:
    """No claim gives one of the other names that OTHER_NAMES lists for the benchmark
    page, a plan's file, the shipped Slurm site profile, the site interview,
    launch.ranks_per_node, or the site's cache_drop hook, or a shipped plan's name alone
    or in a shorter path to its file. The scan finds such names planted in an input and
    passes over the page cache, a plan's path, a doc whose name is a plan's, the
    shipped Slurm site profile, the site interview, the path of interview.py, the
    ranks_per_node of a record or a launch command, the site's cache_drop hook, the
    drop_method hook, and the template keys of a launch command. Scanning every
    shipped explainer's claims takes over 2 s on CI, so it runs with the integration
    tests."""
    plans = shipped_plans()
    planted = tmp_path / "figure" / "coord.claim" / "explain.json"
    planted.parent.mkdir(parents=True)
    why = [
        "The doc names agent swarms, as the benchmark doc says.",
        "The page cache holds the queue. Its doc says so, and so does its page cache.",
        "The agents-per-node example plan, a fixed plan, runs it.",
        "8, the `launch.ranks_per_node` of the shipped Slurm site file.",
        "8, of the Slurm site profile, the shipped site profile, `sites/slurm.yaml`.",
        "The bytes (posix-ml recipe) of `examples/reference/posix-ml.yaml`.",
        "8, the `launch.ranks_per_node` of the shipped Slurm site profile.",
        "8, the default of the Slurm site interview, not of the Slurm interview.",
        "8, the site interview's default `ranks_per_node: 8` in `remote/interview.py`.",
        "8, the `ranks.ranks_per_node` of a record and the `{ranks_per_node}` of srun.",
        "The template's drop hook and the site's hook.",
        "The Slurm template and the shipped template.",
        "The site's `cache_drop` hook, the `drop_method` hook, and a cache_drop hook.",
        "The template keys of `launch.command`.",
        "`plans/git-clone.yaml`, as docs/posix-semantics.md says.",
    ]
    planted.write_text(json.dumps({"workloads": [{"why": text} for text in why]}))

    assert misnamed(ROOT / "docs" / "benchmarks", plans) == []
    site = "for the shipped Slurm site profile"
    hook = "for the site's cache_drop hook"
    assert misnamed(tmp_path, plans) == [
        "coord.claim .workloads[0].why: 'The doc' for the benchmark page",
        "coord.claim .workloads[0].why: 'benchmark doc' for the benchmark page",
        f"""coord.claim .workloads[10].why: "site's hook" {hook}""",
        f"coord.claim .workloads[10].why: 'The template' {site}",
        f"coord.claim .workloads[10].why: 'drop hook' {hook}",
        f"coord.claim .workloads[11].why: 'Slurm template' {site}",
        f"coord.claim .workloads[11].why: 'shipped template' {site}",
        "coord.claim .workloads[14].why: 'git-clone' for "
        + "examples/plans/git-clone.yaml",
        "coord.claim .workloads[1].why: 'Its doc' for the benchmark page",
        "coord.claim .workloads[2].why: 'agents-per-node' for "
        + "examples/plans/agents-per-node.yaml",
        "coord.claim .workloads[2].why: 'example plan' for the plan's file",
        "coord.claim .workloads[2].why: 'fixed plan' for the plan's file",
        f"coord.claim .workloads[3].why: 'site file' {site}",
        f"coord.claim .workloads[4].why: 'Slurm site profile' {site}",
        f"coord.claim .workloads[4].why: 'shipped site profile' {site}",
        f"coord.claim .workloads[4].why: 'sites/slurm.yaml' {site}",
        "coord.claim .workloads[5].why: 'posix-ml' for "
        + "examples/reference/posix-ml.yaml",
        "coord.claim .workloads[5].why: 'recipe' for the plan's file",
        "coord.claim .workloads[7].why: 'Slurm site interview' for the site interview",
        "coord.claim .workloads[7].why: 'interview' for the site interview",
        "coord.claim .workloads[8].why: 'ranks_per_node' for launch.ranks_per_node",
    ]


def plan_scenarios(plan: QualificationPlan) -> set[str]:
    """Return the scenarios that the jobs of `plan`, their neighbors, and its anchor
    run."""
    runs = {job.scenario for job in plan.jobs}
    runs |= {job.neighbor.scenario for job in plan.jobs if job.neighbor}
    return runs | ({plan.anchor.scenario} if plan.anchor else set())


def plan_errors(bench: Path, plans: dict[str, QualificationPlan]) -> list[str]:
    """Return `name path: fact` for each claim of an explain.json under `bench` that
    names a plan file of no plan of `plans` that runs its benchmark, says, in a form
    that NO_PLAN matches, that no plan runs its benchmark when some of `plans` do, or
    speaks of the shipped plans, in a form that SHIPPED_PLANS matches, without naming
    the file of each plan of `plans` that runs its benchmark, with the fact that
    contradicts it, sorted."""
    runs = {path: plan_scenarios(plan) for path, plan in plans.items()}
    errors = []
    for name, key, text in claims(bench):
        named = PLAN_FILE.findall(text)
        for plan in named:
            if name not in runs.get(plan, set()):
                errors.append(f"{name} {key}: {plan} does not run {name}")
        running = [plan for plan, scenarios in runs.items() if name in scenarios]
        if NO_PLAN.search(text) and running:
            errors.append(f"{name} {key}: {', '.join(running)} run {name}")
        unnamed = [plan for plan in running if plan not in named]
        if SHIPPED_PLANS.search(text) and unnamed:
            missing = ", ".join(unnamed)
            errors.append(f"{name} {key}: names the shipped plans but not {missing}")
    return sorted(errors)


def test_explainer_plan_claims_hold(tmp_path: Path) -> None:
    """Each plan file that an explainer names runs its benchmark, no explainer says,
    in a form that NO_PLAN matches, that no plan runs its benchmark when a shipped
    plan does, and a claim that speaks of the shipped plans, in a form that
    SHIPPED_PLANS matches, names the file of each one that runs its benchmark. The
    scan finds the three kinds of claim planted in an input and passes over a claim
    about the shipped plans that names each file."""
    plans = shipped_plans()
    planted = tmp_path / "figure" / "swarm.sqlite" / "explain.json"
    planted.parent.mkdir(parents=True)
    said = [
        "No shipped plan runs swarm.sqlite.",
        "None of the shipped plans runs it.",
        "`examples/plans/git-clone.yaml` runs it.",
        "Two shipped plans run it, such as `examples/plans/agent-home.yaml`.",
        "Two shipped plans run it: `examples/plans/agent-home.yaml` and "
        + "`examples/plans/known-pathologies.yaml`.",
    ]
    planted.write_text(json.dumps({"assumptions": said}))

    assert plan_scenarios(plans["examples/plans/git-clone.yaml"]) == {
        "workflow.git_clone"
    }
    assert plan_errors(ROOT / "docs" / "benchmarks", plans) == []
    sqlite = "examples/plans/agent-home.yaml, examples/plans/known-pathologies.yaml"
    skips = "names the shipped plans but not"
    assert plan_errors(tmp_path, plans) == [
        f"swarm.sqlite .assumptions[0]: {sqlite} run swarm.sqlite",
        f"swarm.sqlite .assumptions[1]: {sqlite} run swarm.sqlite",
        f"swarm.sqlite .assumptions[1]: {skips} {sqlite}",
        "swarm.sqlite .assumptions[2]: examples/plans/git-clone.yaml does not run "
        + "swarm.sqlite",
        f"swarm.sqlite .assumptions[3]: {skips} examples/plans/known-pathologies.yaml",
    ]
