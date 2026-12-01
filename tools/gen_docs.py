# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Regenerate the generated docs and schemas, or report drift with `--check`.

Usage: `python tools/gen_docs.py [--root DIR] [--check]`. `--check` writes nothing,
prints `{"drifted": [paths]}`, and exits 1 when any listed file is stale. Either
mode exits 1 with a message when a benchmark page is missing or malformed.
"""

import argparse
import ast
import functools
import inspect
import io
import json
import re
import tokenize
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import fault_matrix
import smoke
from xcheck import cases

from prism_bench.cli import (
    benchmark_page,
    build_parser,
    describe,
    json_schema,
    list_scenarios,
)
from prism_bench.dashboard.catalog import CATALOG, RAIL_FAMILIES
from prism_bench.plan.model import CRITERION_METRICS, SEMANTICS_FIELDS, UNITS
from prism_bench.record import RanksFile, WorkloadInfo
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.agent_profiles import (
    MIX_CLASSES,
    ProfileSource,
    mix_profiles,
    record_profiles,
    size_at,
)
from prism_bench.scenarios.reposhape import repo_shape, tree_profiles
from prism_bench.scenarios.think import think_profiles

REPO = Path(__file__).resolve().parents[1]
# The repo map in AGENTS.md lists every file with one of these suffixes under these
# directories.
MAP_DIRS = ("src", "tools")
MAP_SUFFIXES = {".c", ".js", ".py", ".sh"}
ROOT_PAGES = "src/prism_bench/scenarios/docs"
PAGES = f"../{ROOT_PAGES}"
PAGE_HEADINGS = [
    "What it tests",
    "Why it matters",
    "What it does",
    "Reading the results",
    "Run it",
    "Related",
]
# The index family of each scenario name prefix, in index order.
FAMILIES = {
    "metadata": "Metadata",
    "data": "Data",
    "fio": "Data",
    "workflow": "Research workflow",
    "checkpoint": "Checkpoint",
    "coord": "POSIX guarantees",
    "agent": "Agent (experimental)",
    "swarm": "Agent swarm (experimental)",
    "selftest": "Calibration",
}


def _usage(parser: argparse.ArgumentParser) -> str:
    # A fixed width keeps the usage on one line whatever COLUMNS the shell sets.
    parser.formatter_class = functools.partial(argparse.HelpFormatter, width=10_000)
    return parser.format_usage().removeprefix("usage: ").strip()


def _help(parser: argparse.ArgumentParser) -> str:
    # argparse wraps help at COLUMNS - 2, so this matches `COLUMNS=100 prism -h`.
    parser.formatter_class = functools.partial(argparse.HelpFormatter, width=98)
    return parser.format_help()


def _subcommands(
    parser: argparse.ArgumentParser,
) -> list[tuple[argparse.ArgumentParser, str | None]]:
    """Return each subcommand parser of `parser` with its help line, in order."""
    # argparse has no public API for walking a parser, so this reads its actions.
    return [
        (action.choices[choice.dest], choice.help)
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
        for choice in action._choices_actions
    ]


def _commands_table() -> str:
    """Render one Markdown row per top-level flag and per command of the CLI, a
    command with subcommands, such as `plan`, as one row per subcommand."""
    parser = build_parser()
    rows = ["| Command | Purpose |", "| --- | --- |"]
    for action in parser._actions:
        if action.option_strings:
            flags = ", ".join(action.option_strings)
            rows.append(f"| `prism {flags}` | {action.help} |")
    for sub, help_line in _subcommands(parser):
        for leaf, leaf_help in _subcommands(sub) or [(sub, help_line)]:
            rows.append(_row([f"`{_usage(leaf)}`", str(leaf_help)]))
    return "\n".join(rows) + "\n"


def _parsers(parser: argparse.ArgumentParser) -> list[argparse.ArgumentParser]:
    """Return `parser` and every subcommand parser under it, depth first."""
    return [parser, *(p for sub, _ in _subcommands(parser) for p in _parsers(sub))]


def _cli_md() -> str:
    """Render docs/cli.md: the help of the root parser and of every subcommand,
    nested ones such as `plan expand` included."""
    header = (
        "# PRISM CLI\n\nGenerated from the argparse help at 100 columns by "
        "`python tools/gen_docs.py`. Do not edit by hand.\n"
    )
    return header + "".join(
        f"\n## `{p.prog}`\n\n```text\n{_help(p)}```\n" for p in _parsers(build_parser())
    )


def _type(node: dict[str, Any]) -> str:
    """Render the type of one JSON Schema node, such as `integer | null`."""
    if "$ref" in node:
        return str(node["$ref"]).rsplit("/", 1)[-1]
    if "anyOf" in node:
        return " | ".join(_type(branch) for branch in node["anyOf"])
    if "const" in node:
        return json.dumps(node["const"])
    if "enum" in node:
        return " | ".join(json.dumps(value) for value in node["enum"])
    if "prefixItems" in node:
        return f"[{', '.join(_type(item) for item in node['prefixItems'])}]"
    if node["type"] == "array":
        return f"array of {_type(node['items'])}"
    if _is_map(node):
        return f"object of {_type(node['additionalProperties'])}"
    return str(node["type"])


def _is_map(node: dict[str, Any]) -> bool:
    return isinstance(node.get("additionalProperties"), dict)


def _row(cells: Sequence[str]) -> str:
    # GitHub ends a table cell at any unescaped |, even inside backticks.
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def _fields_table(schema: dict[str, Any]) -> str:
    """Render one row per field path of `schema`, with its type and the description
    of the field or of the model it holds."""
    defs: dict[str, dict[str, Any]] = schema["$defs"]

    def deref(node: dict[str, Any]) -> dict[str, Any]:
        return defs[node["$ref"].rsplit("/", 1)[-1]] if "$ref" in node else node

    def describe(node: dict[str, Any]) -> str:
        branches = [node, *node.get("anyOf", []), node.get("items", {})]
        branches += [b["additionalProperties"] for b in branches if _is_map(b)]
        for branch in map(deref, branches):
            if "description" in branch:
                return " ".join(branch["description"].split())
        return ""

    rows = ["| Field | Type | Description |", "| --- | --- | --- |"]

    def walk(node: dict[str, Any], path: str) -> None:
        node = deref(node)
        for branch in node.get("anyOf", []):
            walk(branch, path)
        if "items" in node:
            walk(node["items"], f"{path}[]")
        if _is_map(node):
            walk(node["additionalProperties"], f"{path}.<key>")
        for name, prop in node.get("properties", {}).items():
            field = f"{path}.{name}" if path else name
            rows.append(_row([f"`{field}`", f"`{_type(prop)}`", describe(prop)]))
            walk(prop, field)

    walk(schema, "")
    return "\n".join(rows) + "\n"


def _record_md() -> str:
    """Render docs/record.md: the fields of the RunRecord schema, then those of the
    per-rank side file that `side_files` names."""
    ranks = RanksFile.model_json_schema(mode="serialization")
    return (
        "# RunRecord v2\n\n"
        "Generated from `schemas/record.v2.json` by `python tools/gen_docs.py`. "
        "Do not edit by hand. docs/metrics.md defines each numeric field.\n\n"
        + _fields_table(json.loads(json_schema("record")))
        + "\n## Ranks file\n\n"
        + " ".join(ranks["description"].split())
        + "\n\n"
        + _fields_table(ranks)
    )


def op_sentences(workload: WorkloadInfo) -> list[str]:
    """Return the sentences that state one op of a scenario's declared `workload`,
    and each phase op that it declares."""
    return [f"One op is {workload.op_unit}."] + [
        f"In phase `{phase}` one op is {unit}."
        for phase, unit in workload.phase_op_unit.items()
    ]


OP_CLAIM = re.compile(r"\bper op\b|(?:^|\.\s+)One op is\b")
"""How a class docstring would restate a scenario's op, which `op_unit` states."""


def class_doc(name: str) -> str:
    """Return the class docstring of scenario `name`, which says what its ops do in
    code terms and leaves the op itself to `op_sentences`, printed beside it.

    Raises ValueError when the docstring states the op, with `per op` or a sentence
    that starts `One op is`, because a second statement of the op drifts from
    `op_unit`, as `swarm.board`'s did.
    """
    doc = inspect.getdoc(load_scenario(name)) or ""
    if claim := OP_CLAIM.search(" ".join(doc.split())):
        raise ValueError(
            f"the class docstring of {name} states its op with {claim[0].strip(' .')!r}; "
            "say what an op does, such as `An op is one os.mkdir`, and let op_unit "
            "state the op"
        )
    return doc


def _ops_table() -> str:
    """Render one row per benchmark, in index order, that links its page and states
    its op."""
    rows = [_row(["Benchmark", "Op"]), _row(["---", "---"])]
    for name in _index_order():
        page = f"[`{name}`]({ROOT_PAGES}/{name}.md)"
        rows.append(_row([page, " ".join(op_sentences(load_scenario(name).workload))]))
    return "".join(f"{row}\n" for row in rows)


def _scenarios_md() -> str:
    """Render docs/scenarios.md: per scenario, its class docstring (`class_doc`),
    then the op sentences of its declared workload, and from `prism describe`
    whether ops are synchronized, its requirements, default phases, and params table
    with each work param's scale."""
    lines = [
        "# Scenarios",
        "",
        ("Generated by `python tools/gen_docs.py`. Do not edit by hand."),
        "",
        (
            "The Scale column marks each work param with the defaults. `total` is "
            "an amount for the whole job, which its ranks split, and `per_rank` an "
            "amount that each rank running the op does whole. `no claim` marks a "
            "work param that fits neither in some phase it sizes. Other values of "
            "the params can change the scale, and a record holds the scale for "
            "its run's params."
        ),
    ]
    for entry in list_scenarios():
        name = entry["name"]
        doc = describe(name)
        requires = ", ".join(f"`{r}`" for r in doc["requires"]) or "nothing"
        overview = class_doc(name)
        workload = doc["workload"]
        sync = "Ops are not synchronized across ranks."
        if workload["synchronized"]:
            sync = (
                "Every rank's op ends together with every other rank's, so op "
                "latency is a per-rank completion time and not a tail."
            )
        lines += ["", f"## [`{name}`]({PAGES}/{name}.md)", "", overview, ""]
        lines += [" ".join([*op_sentences(load_scenario(name).workload), sync]), ""]
        lines += [f"Requires {requires}.", "", "Default phases:", ""]
        lines += ["| Phase | Kind | Cache | Iterations | Stonewall ns |"]
        lines += ["| --- | --- | --- | --- | --- |"]
        for ph in doc["phases"]:
            stonewall = "" if ph["stonewall_ns"] is None else str(ph["stonewall_ns"])
            cells = [ph["name"], ph["kind"], ph["cache"], str(ph["iterations"])]
            lines.append(_row([*cells, stonewall]))
        lines += ["", "Params:", "", "| Param | Type | Default | Scale | Description |"]
        lines += ["| --- | --- | --- | --- | --- |"]
        for name, prop in doc["params_schema"]["properties"].items():
            default = "required"
            if name in doc["defaults"]:
                default = f"`{json.dumps(doc['defaults'][name])}`"
            scale = workload["param_scale"].get(name, "")
            if scale is None:
                scale = "no claim"
            # A docstring's line breaks would end the table row.
            desc = " ".join(prop.get("description", "").split())
            cells = [f"`{name}`", f"`{_type(prop)}`", default, scale, desc]
            lines.append(_row(cells))
    return "\n".join(lines) + "\n"


def page_sections(name: str, text: str) -> dict[str, str]:
    """Return the body of each `##` section of `text`, the page of benchmark `name`,
    keyed by heading.

    Raises ValueError unless the page starts with `# <name>`, its `##` headings are
    exactly `PAGE_HEADINGS`, in order, What it does opens with the op sentences of the
    benchmark's declared workload, the same ones the op table of AGENTS.md and
    docs/scenarios.md show, and every link under Related names the page of a
    `REGISTRY` benchmark.
    """
    head, *parts = re.split(r"^## (.*)\n", text, flags=re.MULTILINE)
    if head.strip() != f"# {name}" or parts[::2] != PAGE_HEADINGS:
        expected = ", ".join(PAGE_HEADINGS)
        raise ValueError(f"{name}.md needs `# {name}`, then ## {expected}, in order")
    sections = dict(zip(parts[::2], parts[1::2]))
    op = " ".join(op_sentences(load_scenario(name).workload))
    if not sections["What it does"].startswith(f"\n{op}\n"):
        raise ValueError(f"{name}.md needs `{op}` as the first line of What it does")
    for link in re.findall(r"\]\(([^)]*)\)", sections["Related"]):
        if link not in {f"{benchmark}.md" for benchmark in REGISTRY}:
            raise ValueError(f"{name}.md links to {link}, not a benchmark page")
    return sections


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=\.)\s", " ".join(text.split()), maxsplit=1)[0]


def _index_order() -> list[str]:
    """Return the `REGISTRY` names grouped by family in `FAMILIES` order, then by
    name. Raises ValueError naming a scenario whose family `FAMILIES` lacks."""
    family = list(FAMILIES)
    for name in REGISTRY:
        if name.split(".")[0] not in FAMILIES:
            raise ValueError(f"add the family of {name} to FAMILIES in gen_docs.py")
    return sorted(REGISTRY, key=lambda name: (family.index(name.split(".")[0]), name))


def _benchmarks_json() -> str:
    """Render the `REGISTRY` names in index order, each with its family, which
    docs/benchmarks/_shared/build.mjs reads for the explainer index."""
    rows = [{"name": n, "family": FAMILIES[n.split(".")[0]]} for n in _index_order()]
    return json.dumps(rows, indent=1) + "\n"


def _benchmarks_table(pages: str, *, read_first: bool) -> str:
    """Render one row per benchmark page, grouped by family, that links the page
    under `pages` and quotes the first sentence of its "What it tests" section. With
    `read_first`, a last column quotes the first sentence of the first item of its
    "Reading the results" section."""
    header = ["Benchmark", "Family", "What it tests"]
    header += ["Metrics to read first"] if read_first else []
    rows = [_row(header), _row(["---"] * len(header))]
    for name in _index_order():
        sections = page_sections(name, benchmark_page(name))
        cells = [f"[{name}]({pages}/{name}.md)", FAMILIES[name.split(".")[0]]]
        cells.append(_first_sentence(sections["What it tests"]))
        if read_first:
            reading = sections["Reading the results"].strip().split("\n- ")[0]
            cells.append(_first_sentence(reading.removeprefix("- ")))
        rows.append(_row(cells))
    return "".join(f"{row}\n" for row in rows)


def _role(path: Path) -> str:
    """Return the first sentence of the module docstring of a `.py` file, or else of
    the first comment paragraph after the two license lines."""
    text = path.read_text()
    if path.suffix == ".py":
        # The first token after the license comments, as `ast.get_docstring` reads
        # it, without parsing the whole module, which keeps a run short.
        lines = io.StringIO(text).readline
        skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.ENCODING}
        first = next(t for t in tokenize.generate_tokens(lines) if t.type not in skip)
        doc = ast.literal_eval(first.string) if first.type == tokenize.STRING else ""
        return _first_sentence(inspect.cleandoc(doc))
    comments = []
    for line in text.splitlines()[1 if text.startswith("#!") else 0 :]:
        comment = re.match(r"\s*(?:#|//|/\*|\*/?)(.*)", line)
        if comment is None:
            break
        comments.append(comment[1].strip())
    return _first_sentence("\n".join(comments[2:]).strip().split("\n\n")[0])


def _repo_map() -> str:
    """Render one row per file under `MAP_DIRS` with a suffix in `MAP_SUFFIXES`, by
    path, with its role."""
    rows = [_row(["Path", "Role"]), _row(["---", "---"])]
    files = (p for top in MAP_DIRS for p in (REPO / top).rglob("*"))
    for path in sorted(p for p in files if p.suffix in MAP_SUFFIXES):
        rows.append(_row([f"`{path.relative_to(REPO).as_posix()}`", _role(path)]))
    return "".join(f"{row}\n" for row in rows)


def _criteria_tables() -> str:
    """Render one Markdown row per `CRITERION_METRICS` name and per
    `semantics.<property>.<field>` field with its dimension and units, then one
    row per `UNITS` entry with its scale."""
    rows = ["| Metric | Dimension | Units |", "| --- | --- | --- |"]
    semantics = {f"semantics.<property>.{f}": d for f, d in SEMANTICS_FIELDS.items()}
    for metric, dimension in {**CRITERION_METRICS, **semantics}.items():
        units = [f"`{u}`" for u, unit in UNITS.items() if unit.dimension == dimension]
        rows.append(_row([f"`{metric}`", dimension, ", ".join(units)]))
    rows += ["", "| Unit | Dimension | Scale |", "| --- | --- | --- |"]
    for name, unit in UNITS.items():
        rows.append(_row([f"`{name}`", unit.dimension, f"{unit.scale:,}"]))
    return "\n".join(rows) + "\n"


def _fault_mark(cell: fault_matrix.Cell) -> str:
    if isinstance(cell, fault_matrix.Caught):
        return f"`{cell.kind.value}`"
    return "not caught" if isinstance(cell, fault_matrix.NotCaught) else cell.outcome


def _detection_row(label: str, grades: Counter[str]) -> str:
    attributed = grades["caught"] + grades["counted"]
    detected = attributed + grades["not attributed"]
    counts = [detected, attributed, grades["not attributed"], grades["gap"]]
    counts += [grades["absorbed"], grades["n/a"]]
    return _row([label, *map(str, counts)])


def _compounds_md(matrix: fault_matrix.Matrix) -> list[str]:
    """The compound faults section of docs/fault-matrix.md: what each fault of
    `COMPOUNDS` does, its rule, and the benchmarks it runs on by that rule, split
    into those whose later error fires and those that
    `tests/fixtures/compound_uncovered.json` lists as uncovered."""
    uncovered = fault_matrix.load_uncovered()
    header = ["Compound fault", "What it does", "Fires on", "Uncovered on"]
    rows = [_row(header), _row(["---"] * len(header))]
    for name, compound in fault_matrix.COMPOUNDS.items():
        runs = [
            bench
            for bench, cells in sorted(matrix.items())
            if not isinstance(cells, fault_matrix.Elsewhere)
            and fault_matrix.compound_cell(cells, name) is not None
        ]
        fired = [f"`{b}`" for b in runs if b not in uncovered[name]]
        unfired = [f"`{b}`" for b in runs if b in uncovered[name]]
        why = fault_matrix._unfired(name)
        rows.append(
            _row(
                [
                    f"`{name}`",
                    compound.does,
                    f"{len(fired)} of {len(runs)} runs: {', '.join(fired) or 'none'}",
                    f"{why}: {', '.join(unfired)}" if unfired else "none",
                ]
            )
        )
    return [
        "",
        "## Compound faults",
        "",
        (
            "A compound fault plants a defect that a check reads, then breaks a "
            "later step of the same stage, as its row of the table below says, so "
            "a benchmark that held a "
            "definite witness of wrong data only in a local list, or judged it only "
            "after its last read, loses the witness to the later error. The tool "
            "runs each compound fault on every benchmark whose cell of the "
            "compound's defect ends `verify_mismatch`, caught or not, and the run "
            "must end as that cell does, its error message naming the broken path "
            "when the cell is caught, and, when the later error fired, also naming "
            "its path, or `lost rank <r>` for a rank-loss compound, and, for a "
            "compound that raises an errno, that errno by name or strerror text. "
            "No cell of "
            "`tests/fixtures/fault_matrix.json` "
            "holds that end, so a new benchmark gets the compound faults from its "
            "cells of `corrupt_byte` and `foreign_entry`. Each compound run is the "
            "one job of a plan. When its later error fired, the tool runs the job "
            "once more with no fault into the same records, which must end ok "
            "with the `prism launch` exit its record gives, and `prism report "
            "--plan` over both records must "
            "still judge the plan `fail` on the verify mismatch, so the defect "
            "outlives the choice between a job's records. A run whose later error "
            "never fired is a run of the defect alone, which proves nothing past it, "
            "so it gets no retry. When `tests/fixtures/compound_uncovered.json` "
            "lists such a run, its line says `uncovered, no later call`, or "
            "`uncovered, peer never "
            "died` for a rank-loss compound, and a line before the tool's last "
            "counts these uncovered compound runs apart from those that passed. "
            "`tests/fixtures/compound_uncovered.json` lists each run whose later "
            "error may not fire, and a run that the list leaves out fails when its "
            f"later error fires on none of {fault_matrix.FIRE_TRIES} tries, since a "
            "rank-loss compound's kill waits on another rank, so the table below "
            "counts as firing only runs whose later error must fire, and puts every "
            "listed run under uncovered, even one whose later error fires on some "
            "runs. The "
            "later call of "
            "`corrupt_byte+eio` and `foreign_entry+eio` is any file call on "
            "another path under the target that can fail: an open, a read, a "
            "write, a sync, a rename, a removal, a mkdir, a stat, or a listing, "
            "the next step of a scandir included, so a run ends with no later call "
            "only when the defect was the rank's last call on the target in "
            "verify, or no verify read it. `corrupt_byte+eio` and "
            "`foreign_entry+eio` count only a read in verify, whose every read is a "
            "check's, since a phase may read a file only to copy it, as the startup "
            "of `agent.session` does, or poll for a name, as `coord.visibility` "
            "does, and verify judges what it read. `corrupt_byte+phase_emfile` "
            "counts a read in a phase that the rank names with "
            "`RunContext.read_set`, where a reader such as a board poll or an "
            "evaluator judges what it reads at once, but not in a phase that "
            "`Place.copies` names, such as the startup of `agent.session`, which "
            "copies the source that verify judges. Its later error is EMFILE, as a "
            "client out of descriptors gives, on the rank's next open or listing in "
            "that phase, a new open of the broken file included, as a poll's next "
            "try. `corrupt_byte+peer_eio` counts a "
            "read in verify or in a phase that the rank names with "
            "`RunContext.read_set`, whose reads a check judges, and raises at the "
            "end of the stage on another rank, so a failed phase must still judge "
            "the witnesses that its ranks recorded. That EIO names `.later.<rank>` "
            "under the target, a name no benchmark makes, so only a record that "
            "kept the later error names it. A rank that did not read the "
            "broken file learns that another rank did from a file that rank leaves "
            "beside the run's log, or from inotify(7) when a process whose calls it "
            "does not see, such as a git child, read it. The `_rank_lost` compounds "
            "count a meeting of the defect only in a phase whose reads a check "
            "judges, or only in verify, and in place of the EIO a rank other than "
            "0 that did not meet it sends itself SIGKILL as soon as another rank "
            "has, or at the end of its stage, so the run's record, which rank 0 "
            "writes, must still end `verify_mismatch` and name `lost rank <r>`. "
            "With two ranks, a defect that only rank 1 meets leaves no rank to "
            "kill, and the run is uncovered."
        ),
        "",
        *rows,
    ]


def _fault_matrix_md() -> str:
    """Render docs/fault-matrix.md: what each fault of `FAULTS` does, one row per
    benchmark in index order with its cell for each fault, the detection summary
    of each benchmark's cells (`fault_matrix.grade`), and the reason of each
    `counted`, `absorbed`, `not_caught`, and `n/a` cell that gives one."""
    matrix, faults = fault_matrix.load(), list(fault_matrix.FAULTS)
    lines = [
        "# Planted-fault matrix",
        "",
        (
            "Generated from `tests/fixtures/fault_matrix.json`, "
            "`tests/fixtures/compound_uncovered.json`, and `FAULTS` in "
            "`tools/fault_matrix.py` by `python tools/gen_docs.py`. Do not edit by "
            "hand."
        ),
        "",
        (
            "CI's `fault-matrix` job runs `python tools/fault_matrix.py --shard K/12 "
            "--out DIR` in twelve shards, which `--shard` balances by the seconds "
            "each benchmark's runs took on a runner of two CPUs, "
            "`tests/fixtures/fault_matrix_costs.json`. A benchmark of more than "
            f"{fault_matrix.PART_S:g} s splits into parts, each with the benchmark's "
            "clean runs and every nth other run, so each fault run runs in one "
            "shard, and each shard fails past a 420 s budget. A mode row of the smoke "
            "params, such as `workflow.git_clone@status`, is a benchmark of its own, "
            "which runs the scenario before its `@` with the row's params. The tool "
            "runs one benchmark run at a time per CPU that it may run on, or "
            "`--jobs N`. For each "
            "benchmark with cells, it runs the benchmark's row of "
            "`tests/fixtures/smoke_params.json` on two ranks through `prism launch`, "
            "once with no fault, once for each fault whose cell is not `n/a`, and "
            "once for each fault in calls, `deleted`, `dir_to_file`, or "
            "`foreign_entry` whose cell is `n/a`, and once for each compound "
            "fault that its cells call for, as the section below says. The "
            "run with no fault must end `ok`. A run catches its fault when it fails "
            "and its error message names the file or directory that the fault broke "
            "as a whole name, or a path under it, and never only the directory that "
            "holds it, so neither `/t/d00` nor `/t/d0/f1` names `/t/d0/f0`. A run "
            "that ends `ok` after a stored fault must also show that the benchmark "
            "read the broken path while it still held the fault. For a fault in a "
            "file's bytes that is a read of the file's bytes by any process, which "
            "inotify(7) sees on Linux, and never a stat or an open alone. For "
            "`deleted`, `dir_to_file`, and `foreign_entry` it is also an open for "
            "reading, a stat, or "
            "a listing of the path or of a path under it, or a listing of the "
            "directory that holds it, in a phase, a call the phase deferred, or "
            "verify. A write, rename, or removal of the path ends the fault, and no "
            "read after it counts. A run that ends `ok` after `estale` must show "
            "an `ESTALE` error in a check's `faults`, and each check of the run with "
            "no fault must be in its record and judge at least the reads it judged, "
            "since a reader that met the error tries or reads again. A check that "
            "`PLACES` names as timed, such as the race check of `swarm.board`, "
            "whose reader reads until it finds the writer's last generation, must "
            "judge at least one read, since the interleaving of the ranks sets its "
            "count. A timed check that `PLACES` maps by `beyond` to its base, a "
            "check each of whose reads it also judges, as it maps `write_visible` "
            "to `visible_within_timeout` in `swarm.board`, must judge more reads "
            "than its base when the run with no fault did. "
            "An `estale` run that ends `ok` counts its fault when a `fault_first` "
            "witness in its raw docs also names the broken path, as a caught run's "
            "message must, so the reader saw the error, said where it came from, and "
            "read on. "
            "`PLACES` names the calls an `estale` may break where a benchmark makes "
            "a call that no check judges, such as the stat that primes a poll. A "
            "run that fails shows "
            "that something met the fault, since the run with no fault ends `ok`. A "
            "skipped run says that this host cannot run its cell. Each run has a "
            f"limit of {fault_matrix.RUN_BASE_S:g} s, plus `HOLD_S` and `LATE_S`, "
            f"plus {fault_matrix.WAIT_MARGIN} times the waits its params bound, "
            f"`{'`, `'.join(fault_matrix.WAIT_PARAMS)}`. A run still going at its "
            "limit is killed with every process of its group and fails its cell as "
            "`timed out`, with the last lines of its stderr. Concurrent runs each "
            "let `prism launch` probe a free port, so another process can take one "
            "before its rank 0 listens. A run that writes no record for that reason "
            f"runs again, up to {fault_matrix.PORT_TRIES} tries, and its line says "
            "so. Every run must write one record: a run that ends without one, and "
            "that was not killed at its limit, fails its cell as `the run wrote no "
            "single record`, as does a run whose port was taken on every try. The "
            "tool exits 1 "
            "when a run does not end as its cell says, or when `prism launch` exits "
            "with another code than the record's end gives, 0 for `ok` and its error "
            "kind's code otherwise, though a rank-loss compound run whose later "
            "error fired may also exit 137."
        ),
        "",
        (
            "Each fault is planted once. Rank 0 plants a fault in stored data between "
            "two barriers at the start of the first phase, or of verify, at which it "
            "changes something. That is after the runner's cache preparation for the "
            "phase, so the benchmark and not the runner meets it, and the file "
            "`planted` of the run names the phase. A fault that would leave every "
            "byte as it was, such as zeros written over zeros, changes nothing. "
            "A scenario can name the files each rank reads in a phase or in verify "
            "with `RunContext.read_set`. Then such a fault lands on the first file "
            "the ranks name, rank 0's names first and a named directory's files in "
            "path order. It lands at the start of the first phase or verify whose "
            "named files hold something it can break. A leaf directory that holds "
            "a named file counts as named, and a stage that no rank names breaks "
            "nothing. "
            "`PLACES` in `tools/fault_matrix.py` moves the faults of a benchmark "
            "whose first files or bytes no check reads, such as the commit message "
            "file of a git repository, to files that a check reads. It can name the "
            "phase at whose start they land and the byte that `corrupt_byte` flips, "
            "and puts `estale` and the other faults on reads, `stale_read`, "
            "`enoent_once`, `eio`, `short_read`, and `slow_call`, on a reader's "
            "calls, by rank and phase, where a benchmark's readers rank above 0. "
            "A rename that `rename_lost` skips "
            "breaks its destination, the name a check reads, which still holds the "
            "previous file or nothing, and one that `rename_twice` sends twice breaks "
            "its source, the name in its error. It can also give a fault params "
            "that its run sets over the benchmark's smoke row, so the fault meets a "
            "call or a listing that the row never makes, as `lock_kind=excl_file` "
            "of `coord.lock`, `compact=2` with `segment_bytes=4KiB` of "
            "`swarm.eventlog`, and `reap=true` of `swarm.publish` do for "
            "`failed_removal`, and `memory_scan=true` of `agent.session`, "
            "`poll=scandir` of `coord.visibility`, `list=true` of `data.read`, "
            "`reap=true` of `swarm.publish`, and `style=link` of `swarm.state` do "
            "for `foreign_entry`, and `publish=append` with `change=grow` of "
            "`swarm.board` and "
            "`file_size=64` of `metadata.create`, `metadata.rename`, and "
            "`metadata.stat` do for `short_transfer`. `keep_versions=null` of "
            "`coord.replace` instead keeps every version on disk for `stale_read`, "
            "as its cell says. The tool then runs the "
            "benchmark once more with no fault and those params, and that run must "
            "end `ok` too. Where the first leaf directory is one that no phase or "
            "verify lists, `PLACES` gives `foreign_entry` the directories it lands "
            "in: the source tree that the phase of `workflow.copy_tree` and "
            "`workflow.tar` lists, the extracted tree that verify of "
            "`workflow.untar` lists, where the fault lands at the start of verify, "
            "and the branch directory `refs/heads/exp/` of the `swarm.checkout` "
            "hub, which verify's `git fsck` judges. A fault in calls breaks the first "
            "matching call under the target that the benchmark makes on its rank "
            "after setup, in a phase, in a call the phase deferred, in verify, or in "
            "a call queued to run after verify. The "
            "runner's own calls, such as the residency stats of its cache preparation "
            "before each phase, never meet it, so the fault tests the benchmark and "
            "not the runner. `foreign_entry` and `failed_removal` test how a run "
            "ends when a directory holds a name that the benchmark did not make, "
            "such as the `.nfs` file that an NFS client leaves, and when a removal "
            "fails. Such a run must end within its limit with a record, `ok` when "
            "the benchmark ignores the name, or failed with the error kind its cell "
            "gives. A run that met `foreign_entry` and failed must also name the "
            "planted name in its error message and must not end with kind "
            "`internal`, and no rank of a run that met it may meet an exception "
            "that nothing handled, in any stage, teardown included, as a "
            "traceback in the run's output shows, since a name that a benchmark "
            "did not make is a state it must judge and not crash on. "
            "`short_transfer` tests a read or a write that returns fewer bytes "
            "than it asked for, which read(2) and write(2) allow. Such a run must "
            "end `ok`, when the benchmark moves the rest with more calls, or fail "
            "as a storage failure that names the file, when one call is the "
            "work that a check judges, such as an append, and never with a "
            "violation that the cut call made."
        ),
        "",
        (
            "A cell's end must not depend on which rank moves first, so each fault "
            "holds the calls that would race it, up to `HOLD_S` "
            f"({fault_matrix.HOLD_S:g} s), on every rank. When a stored fault lands "
            "at the start of a phase, the phase's rewrite, rename, or removal of the "
            "broken path waits until some rank has read that path in the benchmark. "
            "A read counts once its call has returned, and a scandir once it has "
            "listed an entry, so a writer cannot replace a broken file before any "
            "reader sees it, even when a rank is preempted between its read and the "
            "count. "
            "During a fault in calls, the other ranks' matching calls in its phase "
            "wait until its call has broken. So another rank cannot take every call "
            "first, such as every rename of a task queue. `stale_read` holds no "
            "call, since the change it needs comes from another rank's write, and "
            "keeps the bytes of the stage start between two barriers, so which rank "
            "moves first cannot change what its open returns. `--late lead` and `--late "
            "others` start every phase `LATE_S` "
            f"({fault_matrix.LATE_S:g} s) late on rank 0 or on the other ranks, and "
            "each run must still end as its cell says."
        ),
        "",
        (
            "A cell gives the error kind of a run that catches its fault, `counted` "
            "for an `estale` run that counts it, `absorbed` for a run that ends "
            "`ok` after a fault that a correct reader absorbs, with no check holding "
            "more violations or timeouts than in the run with no fault and every "
            "check judging as many reads as there, apart from a check whose reads "
            "depend on how the ranks interleave, such as a race reader's, which "
            "may hold more violations and needs only one read, or more reads than "
            "its base when `PLACES` maps it to one by `beyond` and the run with no "
            "fault judged more, `not "
            "caught` with the reason below, or `n/a` when the run at those params "
            "gives the fault nothing to break, such as the empty files of the "
            "metadata rows, or breaks something that no phase or verify reads after "
            "the fault lands, with the reason below. `elsewhere` marks one of the "
            "benchmarks of `ELSEWHERE`, whose faults this tool does not run. The "
            "list below gives the reason and names the unit tests that plant faults "
            "in it. The detection summary counts a cell as detected when its run "
            "catches or counts its fault, or fails without naming the broken path, "
            "and as attributed when it catches or counts it. A `not caught` run "
            "that ends `ok` detects nothing and is a detection gap. An `absorbed` "
            "cell leaves nothing to detect."
        ),
        "",
        "## Faults",
        "",
        _row(["Fault", "What it does"]),
        _row(["---", "---"]),
    ]
    lines += [_row([f"`{n}`", f.does]) for n, f in fault_matrix.FAULTS.items()]
    lines += _compounds_md(matrix)
    lines += ["", "## Cells", "", _row(["Benchmark", *(f"`{f}`" for f in faults)])]
    lines.append(_row(["---"] * (len(faults) + 1)))
    columns = [
        "Detected",
        "Attributed",
        "Not attributed",
        "Detection gaps",
        "Absorbed",
        "n/a",
    ]
    summary = [_row(["Benchmark", *columns]), _row(["---"] * (len(columns) + 1))]
    total: Counter[str] = Counter()
    counted, absorbed, reasons, unread, elsewhere = [], [], [], [], []
    order = _index_order()
    rows = sorted(matrix, key=lambda n: (order.index(smoke.scenario_of(n)), n))
    for name in rows:
        cells = matrix[name]
        page = f"[`{name}`]({PAGES}/{smoke.scenario_of(name)}.md)"
        if isinstance(cells, fault_matrix.Elsewhere):
            lines.append(_row([page, *(["elsewhere"] * len(faults))]))
            tests = ", ".join(f"`{t}`" for t in cells.tests) or "no unit test"
            elsewhere.append(f"- `{name}`: {tests}. {cells.reason}")
            continue
        lines.append(_row([page, *map(_fault_mark, cells.values())]))
        grades = Counter(map(fault_matrix.grade, cells.values()))
        summary.append(_detection_row(page, grades))
        total += grades
        counted += [
            f"- `{name}`, `{fault}`. {cell.reason}"
            for fault, cell in cells.items()
            if isinstance(cell, fault_matrix.Counted)
        ]
        absorbed += [
            f"- `{name}`, `{fault}`. {cell.reason}"
            for fault, cell in cells.items()
            if isinstance(cell, fault_matrix.Absorbed) and cell.reason is not None
        ]
        reasons += [
            f"- `{name}`, `{fault}`. {cell.reason}"
            for fault, cell in cells.items()
            if isinstance(cell, fault_matrix.NotCaught)
        ]
        unread += [
            f"- `{name}`, `{fault}`. {cell.reason}"
            for fault, cell in cells.items()
            if isinstance(cell, fault_matrix.NotApplicable)
        ]
    return (
        "\n".join(
            [
                *lines,
                "",
                "## Detection summary",
                "",
                *summary,
                _detection_row("All benchmarks", total),
                "",
                "## Counted",
                "",
                *counted,
                "",
                "## Absorbed",
                "",
                (
                    "The `absorbed` cells of `short_read` and `slow_call` need no "
                    "reason, since a correct reader always asks again after a short "
                    "read and waits out a slow call. Those of `stale_read` and "
                    "`enoent_once` name the read that the benchmark retries by "
                    "design, where the fault landed, and those of `short_transfer` "
                    "the cut call whose rest the benchmark moves with more calls. "
                    "Those of `foreign_entry` name the listing that passes over the "
                    "planted name by its own name, and each such run must have read "
                    "the entry, so it met the fault."
                ),
                "",
                *absorbed,
                "",
                "## Not caught",
                "",
                *reasons,
                "",
                "## Not applicable",
                "",
                (
                    "The tool runs the `n/a` cells of a fault in calls, of `deleted`, "
                    "of `dir_to_file`, and of `foreign_entry` on every run, and the "
                    "other `n/a` cells, of faults in a file's bytes, only with "
                    "`--na`. It checks that each such run breaks nothing or ends "
                    "`ok`, each for the reason given. A run that ends `ok` after it "
                    "read what the fault changed, a directory entry of `deleted`, "
                    "`dir_to_file`, or `foreign_entry`, is not caught, "
                    "and the tool reports that the benchmark met the fault. A fault in "
                    "calls that broke a call fails its `n/a` cell the same way, "
                    "whatever the record holds, since the path it logged shows that "
                    "the benchmark met it, and an `estale` run that ends `ok` "
                    "without the error in a check's `faults` fails as any other cell "
                    "does. A read of a file whose "
                    "bytes the fault changed may have read only other bytes, so it "
                    "leaves the cell `n/a`."
                ),
                "",
                *unread,
                "",
                "## Elsewhere",
                "",
                *elsewhere,
            ]
        )
        + "\n"
    )


def _catalog_table() -> str:
    """Return the graph catalog's lead and fallback of each benchmark, in rail
    order, from `CATALOG`."""

    def chart(form: str, metric: str, x: str | None) -> str:
        over = f" over `{x}`" if x and x != "scale" else ""
        return f"{form.upper()} `{metric}`{over}"

    rows = [
        _row(["Benchmark", "Lead", "One-point fallback"]),
        _row(["---", "---", "---"]),
    ]
    order = [n for _, pre in RAIL_FAMILIES for n in CATALOG if n.startswith(pre)]
    for name in order:
        e = CATALOG[name]
        rows.append(
            _row(
                [
                    f"`{name}`",
                    chart(e.lead.form, e.lead.metric, e.lead.x),
                    chart(e.fallback.form, e.fallback.metric, e.fallback.x),
                ]
            )
        )
    return "\n".join(rows) + "\n"


def _sources(sources: Sequence[ProfileSource]) -> list[str]:
    """Return the source and license cells of a profile table row."""
    return [
        ", ".join(f"[{s.title}]({s.url}) at `{s.revision[:8]}`" for s in sources),
        ", ".join(s.license for s in sources),
    ]


def _think_profiles_table() -> str:
    """Return one row per installed think profile: its gap count, quantiles, and
    sources."""
    rows = [
        _row(["Profile", "Gaps", "p10", "p50", "p90", "p99", "Source", "License"]),
        _row(["---"] * 8),
    ]
    for key, profile in think_profiles().items():
        cells = [f"`{key}`", f"{profile.n:,}"]
        cells += [f"{profile.seconds(p):.3f} s" for p in (0.1, 0.5, 0.9, 0.99)]
        rows.append(_row(cells + _sources(profile.sources)))
    return "\n".join(rows) + "\n"


def _tree_profiles_table() -> str:
    """Return one row per installed tree profile: the files, directories, depth,
    and bytes of its tree, which every seed gives, and its sources."""
    rows = [
        _row(
            ["Profile", "Files", "Directories", "Depth", "Bytes", "Source", "License"]
        ),
        _row(["---"] * 7),
    ]
    for key, profile in tree_profiles().items():
        shape = repo_shape(key, 0)
        cells = [f"`{key}`", f"{len(shape.files):,}", f"{len(shape.dirs):,}"]
        cells.append(str(max(d.count("/") for d in shape.dirs) + 1))
        cells.append(f"{sum(size for _, size in shape.files):,}")
        rows.append(_row(cells + _sources(profile.sources)))
    return "\n".join(rows) + "\n"


def _mix_profiles_table() -> str:
    """Return one row per installed mix profile: its calls, the share of each
    class, and its sources."""
    header = ["Profile", "Calls", *MIX_CLASSES, "Source", "License"]
    rows = [_row(header), _row(["---"] * len(header))]
    for key, profile in mix_profiles().items():
        total = sum(n for ways in profile.calls.values() for n in ways.values())
        cells = [f"`{key}`", f"{total:,}"]
        for cls in MIX_CLASSES:
            calls = sum(profile.calls.get(cls, {}).values())
            cells.append(f"{100 * calls / total:.1f}%")
        rows.append(_row(cells + _sources(profile.sources)))
    return "\n".join(rows) + "\n"


def _record_profiles_table() -> str:
    """Return one row per installed record profile: its record count, quantiles,
    and sources."""
    rows = [
        _row(["Profile", "Records", "p10", "p50", "p90", "p99", "Source", "License"]),
        _row(["---"] * 8),
    ]
    for key, profile in record_profiles().items():
        cells = [f"`{key}`", f"{profile.n:,}"]
        cells += [
            f"{round(size_at(profile.quantiles, p)):,} B" for p in (0.1, 0.5, 0.9, 0.99)
        ]
        rows.append(_row(cells + _sources(profile.sources)))
    return "\n".join(rows) + "\n"


def _notice() -> str:
    """Return NOTICE.md: each source of the installed profiles, once, with the
    profiles derived from it."""
    lines = [
        "# Third-party sources of PRISM's profiles",
        "",
        (
            "PRISM's think, tree, mix, and record profiles hold quantiles and counts "
            "derived from the public sources below. No code, text, or data of a "
            "source ships with PRISM."
        ),
    ]
    users: dict[ProfileSource, list[str]] = {}
    profiles = {
        **think_profiles(),
        **tree_profiles(),
        **mix_profiles(),
        **record_profiles(),
    }
    for key, profile in profiles.items():
        for source in profile.sources:
            users.setdefault(source, []).append(key)
    for source, keys in users.items():
        lines += [
            "",
            f"## {source.title} at {source.revision[:8]}",
            "",
            f"- Creator: {source.creator}",
            f"- URL: {source.url}",
            f"- Revision: {source.revision}",
            f"- License: {source.license}",
        ]
        # Section 3(a)(1)(C) of CC BY 4.0 asks whoever shares the material to
        # include the license's text, URI, or hyperlink.
        if source.license == "CC-BY-4.0":
            lines.append("- License URL: https://creativecommons.org/licenses/by/4.0/")
        lines.append(f"- Used by: {', '.join(keys)}")
    return "\n".join(lines) + "\n"


def _xcheck_cases_table() -> str:
    """Render one row per cross-check case of `tools/xcheck/cases.py`, in its order."""
    lines = [
        _row(["Case", "Kind", "Reference", "Nodes", "What each side measures"]),
        _row(["---"] * 5),
    ]
    for c in cases.CASES.values():
        lines.append(
            _row([f"`{c.id}`", c.kind, c.reference, str(c.nodes), c.statistic])
        )
    return "\n".join(lines) + "\n"


def _splice(**renders: Callable[[], str]) -> Callable[[str], str]:
    """Return a generator that replaces the body of each `gen:<name>` block in a
    file's text with `renders[name]()`, and raises ValueError when a marker is
    missing."""

    def splice(text: str) -> str:
        for name, render in renders.items():
            start, end = f"<!-- gen:{name} -->\n", f"<!-- /gen:{name} -->"
            head, opened, rest = text.partition(start)
            _, closed, tail = rest.partition(end)
            if not (opened and closed):
                raise ValueError(f"gen:{name} markers not found")
            text = head + opened + render() + closed + tail
        return text

    return splice


# Each generator maps a file's current text to its regenerated text.
GENERATED: dict[str, Callable[[str], str]] = {
    "AGENTS.md": _splice(ops=_ops_table, commands=_commands_table, repo_map=_repo_map),
    "README.md": _splice(
        benchmarks=lambda: _benchmarks_table(ROOT_PAGES, read_first=False)
    ),
    "docs/README.md": _splice(
        benchmarks=lambda: _benchmarks_table(PAGES, read_first=True)
    ),
    "docs/agent-profiles.md": _splice(
        think=_think_profiles_table,
        tree=_tree_profiles_table,
        mix=_mix_profiles_table,
        records=_record_profiles_table,
    ),
    "docs/benchmarks/_shared/benchmarks.json": lambda _: _benchmarks_json(),
    "docs/cli.md": lambda _: _cli_md(),
    "docs/crosscheck.md": _splice(xcheck_cases=_xcheck_cases_table),
    "docs/dashboards.md": _splice(catalog=_catalog_table),
    "docs/fault-matrix.md": lambda _: _fault_matrix_md(),
    "docs/metrics.md": _splice(criteria=_criteria_tables),
    "docs/record.md": lambda _: _record_md(),
    "docs/scenarios.md": lambda _: _scenarios_md(),
    "schemas/answers.v1.json": lambda _: json_schema("answers"),
    "schemas/campaign.v1.json": lambda _: json_schema("campaign"),
    "schemas/cpu_policy.v1.json": lambda _: json_schema("cpu_policy"),
    "schemas/disclosure.v1.json": lambda _: json_schema("disclosure"),
    "schemas/facts.v1.json": lambda _: json_schema("facts"),
    "schemas/noise.v1.json": lambda _: json_schema("noise"),
    "schemas/plan.v1.json": lambda _: json_schema("plan"),
    "schemas/record.v2.json": lambda _: json_schema("record"),
    "schemas/report.v1.json": lambda _: json_schema("report"),
    "schemas/site.v1.json": lambda _: json_schema("site"),
    "schemas/summary.v5.json": lambda _: json_schema("summary"),
    "schemas/xcheck.v1.json": lambda _: json_schema("xcheck"),
    "src/prism_bench/scenarios/profiles/NOTICE.md": lambda _: _notice(),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Regenerate every `GENERATED` file under `--root`, or report drift with `--check`.

    Returns 1 when `--check` finds a stale file and 0 otherwise. Exits 1 with a
    message when a generator raises, as on a missing or malformed benchmark page.
    """
    parser = argparse.ArgumentParser(prog="gen_docs.py")
    parser.add_argument("--root", type=Path, default=REPO)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    drifted = []
    for rel, generate in GENERATED.items():
        path = args.root / rel
        current = path.read_text() if path.exists() else ""
        try:
            fresh = generate(current)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"gen_docs.py: {rel}: {exc}\n")
        if fresh != current:
            drifted.append(rel)
            if not args.check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(fresh)
    if args.check:
        print(json.dumps({"drifted": drifted}))
        return 1 if drifted else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
