# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Scaffold a scenario: copy `tools/scenario_template.py` to a new module, write
its literal shape test, add every registration a scenario needs, and list in `next`
the steps still left to fit them to the new workload. Usage:
`python tools/new_scenario.py <family.leaf> [--json]`."""

import fcntl
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# Import the package under ROOT, whatever is installed, so a copy of the tree
# registers and renders the module it writes.
sys.path.insert(0, str(ROOT / "src"))
from prism_bench.errors import ErrorKind, PrismError, UsageError


@contextmanager
def _scaffold_lock() -> Iterator[None]:
    """Lock this script because a scaffold never replaces its inode.

    Use a read-write fd because NFS refuses an exclusive flock on a read-only fd.
    Run the scaffold unlocked if the lock cannot be taken.
    """
    with ExitStack() as stack:
        try:
            script = stack.enter_context(Path(__file__).open("r+b"))
            fcntl.flock(script.fileno(), fcntl.LOCK_EX)
        except OSError:
            pass
        yield


@contextmanager
def _import_boundary() -> Iterator[None]:
    """Report a failed import as validation, naming the file that raised it."""
    try:
        yield
    except Exception as exc:
        if isinstance(exc, SyntaxError) and exc.filename:
            path = Path(exc.filename)
            detail = exc.msg
        elif isinstance(exc, OSError) and exc.filename:
            path = Path(exc.filename)
            detail = exc.strerror or str(exc)
        else:
            trace = exc.__traceback__
            assert trace is not None
            while trace.tb_next is not None:
                trace = trace.tb_next
            path = Path(trace.tb_frame.f_code.co_filename)
            detail = str(exc)
        if path.is_relative_to(ROOT):
            path = path.relative_to(ROOT)
        raise UsageError(
            ErrorKind.VALIDATION, f"cannot import {path}: {detail}"
        ) from exc


NAME_PATTERN = re.compile(r"^[a-z][a-z0-9]*\.[a-z][a-z0-9_]*$")
# The template puts each parameter of a signature naming its params class on its
# own line, so the renamed copy stays as `ruff format` leaves it at any name length.
TEMPLATE = Path(__file__).with_name("scenario_template.py")
REGISTRY_PATH = "src/prism_bench/scenarios/__init__.py"
CONTRACT_PATH = "tests/fixtures/scenario_contract.json"
SMOKE_PATH = "tests/fixtures/smoke_params.json"
MATRIX_PATH = "tests/fixtures/fault_matrix.json"
UNCOVERED_PATH = "tests/fixtures/compound_uncovered.json"
PERTURBED_PATH = "tests/unit/test_scenario_contract.py"
CASES_PATH = "tests/unit/test_workload_scale.py"
CATALOG_PATH = "src/prism_bench/dashboard/catalog.py"
INDEX_PATH = "tools/gen_docs.py"
RUN_PAGE_PATH = "src/prism_bench/dashboard/run_page.py"
CASE = {"files_per_rank": 3}
# The template's shape on `CASE`, as `run_case` sees it: 3 ops of an open, a
# 4096-byte write, an fsync, and a close, at 7 ns per call.
TEST = '''\
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What one op of `{name}` does, on its contract case."""

from check_scenario import PhaseShape, run_case

NAME = "{name}"


def test_shape() -> None:
    assert list(run_case(NAME, {{"files_per_rank": 3}}).phases) == [
        PhaseShape(
            "write",
            ops=3,
            bytes=12288,
            wall_ns=84,
            calls_per_op={{"close": 1.0, "fsync": 1.0, "open": 1.0, "write": 1.0}},
        )
    ]
'''
# What the template's runs give, so each registration below is true of the module
# the scaffold writes: `tools/check_scenario.py` perturbs `f2` of its contract case,
# and `tools/fault_matrix.py` ends each fault's run so.
PERTURBED = "content f2"
_NO_RENAME = (
    "The benchmark makes no rename or replace under the target after setup, so the "
    "fault breaks no call."
)
CELLS: dict[str, dict[str, str]] = {
    "corrupt_byte": {"outcome": "caught", "kind": "verify_mismatch"},
    "truncate": {"outcome": "caught", "kind": "verify_mismatch"},
    "lost_write": {"outcome": "caught", "kind": "verify_mismatch"},
    "other_file": {"outcome": "caught", "kind": "verify_mismatch"},
    "deleted": {"outcome": "caught", "kind": "scenario_error"},
    "dir_to_file": {"outcome": "caught", "kind": "scenario_error"},
    "foreign_entry": {
        "outcome": "n/a",
        "reason": "The fault lands in r0/, which no phase or verify lists, and no "
        "call opens or stats the name it plants.",
    },
    "rename_lost": {"outcome": "n/a", "reason": _NO_RENAME},
    "rename_twice": {"outcome": "n/a", "reason": _NO_RENAME},
    "failed_removal": {
        "outcome": "n/a",
        "reason": "The benchmark makes no unlink, rmdir, or rename onto an existing "
        "name under the target in a phase or verify, so the fault breaks no call.",
    },
    "estale": {"outcome": "caught", "kind": "scenario_error"},
    "lost_load": {
        "outcome": "n/a",
        "reason": "The benchmark makes no `torch.load` or DCP load, so the fault "
        "breaks no call.",
    },
    "stale_read": {
        "outcome": "n/a",
        "reason": "The benchmark names no files it reads with `RunContext.read_set`, "
        "so the fault keeps no bytes to return.",
    },
    "enoent_once": {"outcome": "caught", "kind": "scenario_error"},
    "eio": {"outcome": "caught", "kind": "scenario_error"},
    "short_read": {"outcome": "absorbed"},
    "slow_call": {"outcome": "absorbed"},
    "short_transfer": {
        "outcome": "absorbed",
        "reason": "The first cut call is a `write` of a file, and `write_full` "
        "writes the rest with another call.",
    },
}
# The compound faults whose later error the template's runs never fire: verify
# reads the broken file last, and no phase names a read with `RunContext.read_set`.
UNCOVERED = (
    "corrupt_byte+eio",
    "corrupt_byte+phase_emfile",
    "corrupt_byte+phase_rank_lost",
)
PAGE = """\
# {name}

## What it tests

`{name}` measures how fast each rank writes small files, one whole file per op.

## Why it matters

A job that writes many small files, such as logs, shards, or results, waits on each \
create, write, and `durability` action.

## What it does

{op}

- Each rank writes `files_per_rank` files (default 100) of `file_size` bytes \
(default 4096) into its own directory, one file per op, and runs the `durability` \
action, `fsync` then close by default.
- Verify reads every file back and fails the run with `verify_mismatch` (exit 4) \
when its bytes differ from the seeded payload. Teardown removes the files.

## Reading the results

- `phases[].ops_per_s` is files written per second over all ranks.
- The phase table of `prism report` shows `ops_per_s` as `{label}`. Its answer \
lines, side-by-side tables, and the dashboard show it as `{unit}`.

## Run it

```bash
prism run {name} --target /tmp/prism-scratch --set files_per_rank=10
prism launch --ranks 64 -- prism run {name} --target /mnt/shared/prism \
--set files_per_rank=1000
```

## Related

- [data.write](data.write.md)
- [metadata.create](metadata.create.md)
"""
HEADLINE = """\
    "{name}": Headline("ops_per_s", {{}}, False, _RATE),
"""
ENTRY = """\
    "{name}": Entry(
        question="How many files per second can each rank write?",
        lead=ChartReq("dots", "ops_per_s"),
        support=(),
        fallback=ChartReq("dots", "ops_per_s"),
        checks=(),
        left_out="Latency percentiles and scaling with ranks.",
        work_params=("files_per_rank", "file_size", "durability"),
    ),
"""
WORKLOAD_CASE = """\
    Case(
        "{name}",
        {{"files_per_rank": 2}},
        (1, 2),
    ),
"""

NEXT = (
    (
        "src/prism_bench/scenarios/{module}.py: write the workload in the template's "
        "place, fit the row of {name} in tests/fixtures/scenario_contract.json and "
        "the PhaseShape in tests/unit/test_{module}.py to its params, then run python "
        'tools/check_scenario.py {name} --json until it prints "ok": true'
    ),
    (
        "tests/unit/test_scenario_contract.py: set the PERTURBED row of {name} to the "
        "text between `perturbed` and the colon in the verify detail"
    ),
    (
        "tests/unit/test_workload_scale.py: fit the CASES row of {name} to its params, "
        "or move the name and why to UNCHECKED"
    ),
    (
        "src/prism_bench/dashboard/run_page.py: add to _SCOPE_WORDS the words of each "
        "work param that counts per pair, per writer, or per directory"
    ),
    (
        "src/prism_bench/dashboard/common.py: when {name} has an OP_UNITS row, add a "
        "PHASE_OP_UNITS row for each phase whose op differs from op_unit"
    ),
    (
        "src/prism_bench/runner.py: add {name} to PER_RANK_SCENARIOS only when its "
        "files stay per rank and it never calls ctx.comm"
    ),
    "src/prism_bench/scenarios/docs/{name}.md: rewrite the page for its workload",
    "tests/fixtures/smoke_params.json: fit the row of {name} to its params",
    (
        "tests/fixtures/fault_matrix.json: run python tools/fault_matrix.py --only "
        "{name} --out DIR, set each cell of {name} to the end its run gives, and "
        "rerun with --late lead and with --late others, which must end the same"
    ),
    (
        "tests/fixtures/compound_uncovered.json: list {name} under each compound "
        "fault whose later error its runs do not always fire, and only those"
    ),
    (
        "src/prism_bench/dashboard/catalog.py: choose the HEADLINE row and the CATALOG "
        "entry of {name}"
    ),
    "src/prism_bench/dashboard/chart_rules.py: add a ROLES row per new param name",
    "python tools/gen_docs.py",
    "node docs/benchmarks/_shared/build.mjs --all",
    "pytest -q -n auto -m 'not integration'",
)
"""The steps a scaffolded scenario still needs, in the order of How to add a
scenario in AGENTS.md: a command, or `<path>: <what to do>`."""

NEW_FAMILY = (
    "src/prism_bench/dashboard/catalog.py: check the place and title of the family "
    "{family} that the scaffold added to RAIL_FAMILIES before Controls, and its "
    "titles in FAMILIES of tools/gen_docs.py and of "
    "src/prism_bench/dashboard/run_page.py"
)
"""The step added before `python tools/gen_docs.py` for a family's only scenario."""


def _insert_sorted(text: str, start: str, end: str, line: str) -> str:
    """Return `text` with `line` inserted between the line `start` and the next line
    `end`, before the first line whose leading quoted key is greater than the one of
    `line`, or before `end`."""
    lines = text.splitlines(keepends=True)
    first = lines.index(start) + 1
    last = lines.index(end, first)
    key = re.match(r'\s*(?:Case\(\s*)?"([^"]+)"', line)
    assert key is not None
    keys = (re.match(r'\s*"([^"]+)"', each) for each in lines[first:last])
    at = next(
        (first + i for i, k in enumerate(keys) if k and k[1] > key[1]),
        last,
    )
    lines.insert(at, line)
    return "".join(lines)


def _insert_before(text: str, start: str, end: str, block: str) -> str:
    """Return `text` with `block` inserted before the first line that starts with
    `end` after the line `start`."""
    lines = text.splitlines(keepends=True)
    first = lines.index(start) + 1
    at = next(i for i in range(first, len(lines)) if lines[i].startswith(end))
    lines.insert(at, block)
    return "".join(lines)


def _register(text: str, name: str, target: str) -> str:
    """Return `text`, the registry module, with the entry for `name` inserted into the
    `REGISTRY` literal before the first greater key."""
    # `ruff format` leaves a dict entry on one line at any length.
    line = f'    "{name}": "{target}",\n'
    return _insert_sorted(text, "REGISTRY: dict[str, str] = {\n", "}\n", line)


def _json_rows(rows: dict[str, Any]) -> str:
    """Return `rows` as tests/fixtures/smoke_params.json holds them, one per line."""
    body = ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in sorted(rows.items()))
    return "{\n" + body + "\n}\n"


def _replace(path: Path, text: str) -> None:
    """Replace `path` whole through its own `.<name>.new-scenario.tmp` beside it,
    so a kill leaves the old file, the next write of `path` reclaims the temp, and
    two scaffolds that write two files of one directory never swap temps."""
    temp = path.with_name(f".{path.name}.new-scenario.tmp")
    temp.unlink(missing_ok=True)
    try:
        with temp.open("x", encoding="utf-8") as output:
            output.write(text)
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def scaffold(name: str) -> dict[str, Any]:
    """Scaffold scenario `name` under `ROOT` and return the document `main` prints.

    Writes the module, its shape test, and each registration the template needs:
    the `REGISTRY` line, the contract, `PERTURBED`, `CASES`, smoke, and fault-matrix
    rows, the template's counts in the census of tools/scenario_boundary.py, the
    benchmark page, the page's copies in tests/fixtures/doc_dupes_census.json,
    the `HEADLINE` row and `CATALOG` entry, and for a new family its entries in
    `FAMILIES` of tools/gen_docs.py and of the run page and in
    `RAIL_FAMILIES`, then runs tools/gen_docs.py over the tree. A file or row the
    scaffold wrote before is kept as it is, so a rerun after success writes nothing
    and an agent's edits survive. Raises `UsageError` with kind `usage`, before
    writing anything, for a malformed name, a name registered to another class, and
    an existing module for a name not registered. Raises `UsageError` with kind
    `validation` before writing if an import fails, or after the registrations
    if tools/gen_docs.py refuses a page. `next` lists the steps still left, in the
    order of How to add a scenario in AGENTS.md.
    """
    if not NAME_PATTERN.match(name):
        raise UsageError(
            ErrorKind.USAGE, f"{name!r} is not <family.leaf>, as in demo.write_files"
        )
    with _import_boundary():
        import doc_dupes
        from gen_docs import FAMILIES, GENERATED, op_sentences
        from scenario_boundary import CENSUS, census_text, counts
        from scenario_template import WriteFilesScenario

        from prism_bench.dashboard.catalog import RAIL_FAMILIES
        from prism_bench.dashboard.common import op_meaning, op_unit
        from prism_bench.dashboard.run_page import FAMILIES as RUN_PAGE_FAMILIES
        from prism_bench.scenarios import REGISTRY
        from prism_bench.summary import rate_label

    family, leaf = name.split(".")
    module = f"{family}_{leaf}"
    camel = "".join(part.capitalize() for part in leaf.split("_"))
    target = f"prism_bench.scenarios.{module}:{camel}Scenario"
    module_path = f"src/prism_bench/scenarios/{module}.py"
    registered = REGISTRY.get(name)
    if registered not in (None, target):
        raise UsageError(ErrorKind.USAGE, f"{name} is registered to {registered}")
    if registered is None and (ROOT / module_path).exists():
        raise UsageError(
            ErrorKind.USAGE, f"{module_path} exists but {name} is not registered"
        )

    written: list[str] = []

    def write(rel: str, text: str) -> None:
        path = ROOT / rel
        if not path.exists() or path.read_text() != text:
            _replace(path, text)
            written.append(rel)

    def read(rel: str) -> str:
        return (ROOT / rel).read_text()

    if registered is None:
        write(REGISTRY_PATH, _register(read(REGISTRY_PATH), name, target))
        # The process imported `REGISTRY` before the edit; the renders below read it.
        REGISTRY[name] = target
    template = TEMPLATE.read_text().replace("template.write_files", name)
    template = template.replace("WriteFiles", camel)
    if not (ROOT / module_path).exists():
        write(module_path, template)
    test_path = f"tests/unit/test_{module}.py"
    if not (ROOT / test_path).exists():
        write(test_path, TEST.format(name=name))
    contract = json.loads(read(CONTRACT_PATH))
    if name not in contract["checked"] and name not in contract["exempt"]:
        contract["checked"][name] = [CASE]
        write(CONTRACT_PATH, json.dumps(contract, sort_keys=True, indent=2) + "\n")
    if f'\n    "{name}":' not in read(PERTURBED_PATH):
        line = f'    "{name}": "{PERTURBED}",\n'
        write(
            PERTURBED_PATH,
            _insert_sorted(read(PERTURBED_PATH), "PERTURBED = {\n", "}\n", line),
        )
    if f'"{name}"' not in read(CASES_PATH):
        block = WORKLOAD_CASE.format(name=name)
        write(CASES_PATH, _insert_before(read(CASES_PATH), "CASES = [\n", "]", block))
    smoke = json.loads(read(SMOKE_PATH))
    if name not in smoke:
        write(SMOKE_PATH, _json_rows({**smoke, name: {"files_per_rank": 3}}))
    matrix = json.loads(read(MATRIX_PATH))
    if name not in matrix:
        uncovered = json.loads(read(UNCOVERED_PATH))
        for fault in UNCOVERED:
            if name not in uncovered.setdefault(fault, []):
                uncovered[fault] = sorted([*uncovered[fault], name])
        write(UNCOVERED_PATH, json.dumps(uncovered, indent=2) + "\n")
        rows = dict(sorted({**matrix, name: CELLS}.items()))
        write(MATRIX_PATH, json.dumps(rows, indent=2) + "\n")
    census = json.loads(read(CENSUS))
    if f"{module}.py" not in census:
        row = counts(template, frozenset({f"{camel}Scenario"}))
        write(CENSUS, census_text({**census, f"{module}.py": row}))
    new_family = family not in FAMILIES
    if new_family:
        title = family.capitalize()
        if not any(name.startswith(prefixes) for _, prefixes in RUN_PAGE_FAMILIES):
            entry = f'    ("{title}", ("{family}.",)),\n'
            run_page = _insert_before(
                read(RUN_PAGE_PATH),
                "FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (\n",
                ")",
                entry,
            )
            write(RUN_PAGE_PATH, run_page)
        index = _insert_before(
            read(INDEX_PATH),
            "FAMILIES = {\n",
            '    "selftest"',
            f'    "{family}": "{title}",\n',
        )
        write(INDEX_PATH, index)
        FAMILIES[family] = title
    catalog = read(CATALOG_PATH)
    if not any(name.startswith(prefix) for _, prefix in RAIL_FAMILIES):
        catalog = _insert_before(
            catalog,
            "RAIL_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (\n",
            '    ("Controls"',
            f'    ("{family.capitalize()}", ("{family}.",)),\n',
        )
    if f'\n    "{name}": Headline(' not in catalog:
        catalog = _insert_before(
            catalog,
            "HEADLINE: dict[str, Headline] = {\n",
            "}",
            HEADLINE.format(name=name),
        )
    if f'\n    "{name}": Entry(' not in catalog:
        catalog = _insert_before(
            catalog, "CATALOG: dict[str, Entry] = {\n", "}", ENTRY.format(name=name)
        )
    write(CATALOG_PATH, catalog)
    page_path = f"src/prism_bench/scenarios/docs/{name}.md"
    if not (ROOT / page_path).exists():
        page = PAGE.format(
            name=name,
            op=" ".join(op_sentences(WriteFilesScenario.workload)),
            label=rate_label(name, "write"),
            unit=op_unit(
                name, "write", op_meaning([("write", WriteFilesScenario.workload)])
            ),
        )
        limits: dict[str, int] = json.loads(read(doc_dupes.CENSUS))
        texts = doc_dupes.read_docs(ROOT)
        texts[page_path] = page
        limits.update(
            (pair, count)
            for pair, count in doc_dupes.copies(texts).items()
            if page_path in pair.split(" | ")
        )
        write(doc_dupes.CENSUS, doc_dupes.census_text(limits))
        write(page_path, page)
    # A child process, because this one imported the catalog and the families
    # before the edits above. It imports the package under ROOT, as this one does.
    before = {rel: read(rel) for rel in GENERATED}
    paths = [str(ROOT / "src"), *filter(None, [os.environ.get("PYTHONPATH")])]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
    argv = [sys.executable, str(ROOT / "tools/gen_docs.py"), "--root", str(ROOT)]
    done = subprocess.run(argv, check=False, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        refusal = done.stderr.strip().removeprefix("gen_docs.py: ")
        raise UsageError(
            ErrorKind.VALIDATION,
            f"tools/gen_docs.py refused the tree after the registrations: {refusal}; "
            f"fix it, then rerun python tools/new_scenario.py {name}",
        )
    written.extend(rel for rel in GENERATED if read(rel) != before[rel])
    steps = [step.format(name=name, module=module) for step in NEXT]
    sole = not any(n != name and n.startswith(f"{family}.") for n in REGISTRY)
    if sole:
        steps.insert(-3, NEW_FAMILY.format(family=family))
    return {
        "scenario": name,
        "module": module_path,
        "written": sorted(written),
        "next": steps,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Scaffold one scenario and return 0, or 2 with kind `usage` on bad input or
    kind `validation` on a failed import or a refused page. `--json` prints the
    result, or the error document, as one JSON document on stdout."""
    args_list = sys.argv[1:] if argv is None else list(argv)
    try:
        with _scaffold_lock():
            with _import_boundary():
                from prism_bench.cli import JsonArgumentParser
            parser = JsonArgumentParser(prog="new_scenario.py", description=__doc__)
            parser.add_argument("name", help="scenario name, <family.leaf>")
            parser.add_argument(
                "--json", action="store_true", help="print one JSON document"
            )
            args = parser.parse_args(args_list)
            doc = scaffold(args.name)
    except PrismError as err:
        if "--json" in args_list:
            error = {"kind": err.kind.value, "message": err.message, "rank": err.rank}
            print(json.dumps({"error": {**error, "details": err.details}}))
        else:
            print(f"new_scenario.py: error: {err.message}", file=sys.stderr)
        return err.kind.exit_code
    if args.json:
        print(json.dumps(doc, separators=(",", ":")))
    else:
        for rel in doc["written"]:
            print(f"wrote {rel}")
        print("next:")
        for i, step in enumerate(doc["next"], 1):
            print(f"{i}. {step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
