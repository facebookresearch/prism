# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Decide whether a filesystem let readers find a name missing while another process
renamed new files over it, from the documents of `rename_race.c` and
`rename_race.sh` and the records of `coord.replace`, and write the verdict as
`verdict.json` and `verdict.md`.

Usage: `python tools/xcheck/rename_verdict.py --system LABEL --out DIR [--tool DOC...]
[--bed-tool DOC...] [--records PATH...] [--json]`. tools/xcheck/README.md lists the
variants and the rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

from pydantic import ValidationError

from prism_bench.crosscheck import sci, share_bounds, share_text, zero_upper
from prism_bench.errors import UsageError
from prism_bench.record import RunRecord
from prism_bench.runner import validate_model
from prism_bench.scenarios.coord import ReplaceParams
from prism_bench.summary import param_text

LOOKUPS = 3_000_000
"""The lookups a variant needs before its zero count of misses decides a rule, which
bounds the share of lookups that miss below 1e-6 at 95% if lookups are
independent."""
REPRODUCE = ("T1", "T2", "T3", "T7", "T8", "T9", "T10", "T11", "T12")
"""The variants whose misses show the filesystem's own rename window: no holder and
a writer that renames without a gap."""
CLEAN = ("T1", "T2", "T3", "T7", "T8", "T9")
"""The variants that must each see no miss and no torn file in `LOOKUPS` lookups
before neither the tool nor PRISM found the name missing."""
MATCH = {
    ("cross_node", "stat"): "T1",
    ("cross_node", "open"): "T2",
    ("cross_node", "read"): "T3",
    ("same_node", "stat"): "T8",
    ("same_node", "read"): "T9",
}
"""The variant that runs the lookup of a PRISM cell, by its `placement` and
`lookup`."""
_MISSES = ("stat ENOENT", "open ENOENT", "stat absent")
_TOOL_FIELDS = {
    "writer": ("mode", "renames", "elapsed_ns"),
    "reader": ("syscall", "lookups", "torn", "older", "errors"),
}
_RAW_FIELDS = {"writer": ("rounds", "loop_ns"), "reader": ("reads", "kinds")}


class Usage(Exception):
    """A bad command line or input file, which exits 2 and writes no verdict."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise Usage(message)


class Variant(NamedTuple):
    """The documents of one tool run, named by their file names up to the first
    `-`: the readers' syscall and pooled lookups, the lookups that found the name
    missing, got ESTALE, saw a torn file, or read an older version, and the
    writer's mode and renames per second."""

    name: str
    syscall: str
    mode: str
    lookups: int
    missing: int
    estale: int
    torn: int
    older: int
    renames_per_s: float


class Cell(NamedTuple):
    """The records of one `coord.replace` cell, named by the params that tell it
    from the other cells: its lookup, holder, and placement, its records, the
    readers' pooled lookups of phase `replace` and their kinds, and the renames of
    one file per second of a writer's loop."""

    name: str
    lookup: str
    holder: str
    placement: str
    repeats: int
    lookups: int
    missing: int
    estale: int
    torn: int
    older: int
    renames_per_s: float


def main(argv: Sequence[str] | None = None) -> int:
    """Write the verdict to `--out` and return 0. A usage error prints
    `rename_verdict: <message>` on stderr, and with `--json` also `{"error":
    {"kind": "usage", "message": ...}}` on stdout, and returns 2."""
    args_list = sys.argv[1:] if argv is None else list(argv)
    try:
        args = _parser().parse_args(args_list)
        bed = _variants(args.bed_tool)
        tool = {v.name: v for v in _variants(args.tool)}
        _check_writers(tool)
        cells = _cells(args.records)
    except Usage as err:
        if "--json" in args_list:
            print(json.dumps({"error": {"kind": "usage", "message": str(err)}}))
        print(f"rename_verdict: {err}", file=sys.stderr)
        return 2
    outcome, rule, reason = decide(bed, tool, cells)
    doc = {
        "schema": "rename_verdict/1",
        "system": args.system,
        "outcome": outcome,
        "rule": rule,
        "reason": reason,
        "tool": [_row(v) for v in tool.values()],
        "bed": [_row(v) for v in bed],
        "prism": [_row(c) for c in cells],
    }
    first = f"{args.system}: {outcome} ({rule}). {reason}."
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    (out / "verdict.md").write_text(_markdown(first, bed, tool.values(), cells))
    print(json.dumps(doc) if args.json else first)
    return 0


def _parser() -> _Parser:
    parser = _Parser(prog="rename_verdict", description=__doc__)
    parser.add_argument("--system", required=True, help="the system's anonymous name")
    parser.add_argument("--out", required=True, help="where the verdict files go")
    parser.add_argument(
        "--tool", nargs="+", action="extend", default=[], help="a tool document"
    )
    parser.add_argument(
        "--bed-tool",
        nargs="+",
        action="extend",
        default=[],
        help="a tool document of a node-local control",
    )
    parser.add_argument(
        "--records",
        nargs="+",
        action="extend",
        default=[],
        help="a coord.replace record, or a directory of them",
    )
    parser.add_argument("--json", action="store_true", help="print the verdict")
    return parser


def decide(
    bed: Sequence[Variant], tool: Mapping[str, Variant], cells: Sequence[Cell]
) -> tuple[str, str, str]:
    """Return the outcome, the rule that decided it, and the reason, by the rules
    of tools/xcheck/README.md in order: R1 controls, R2 reproduced, R3 checker
    suspect, R3n not reproduced, and R4 inconclusive."""
    why = _controls(bed, tool)
    if why is not None:
        return "inconclusive", "R1", why
    found = [v for name, v in tool.items() if name in REPRODUCE and v.missing]
    if found:
        counts = ", ".join(
            f"{v.name} in {v.missing:,} of {v.lookups:,} {v.syscall} lookups "
            f"({share_text(v.missing, v.lookups)})"
            for v in found
        )
        reason = "The independent tool found the name missing while another process"
        return "reproduced", "R2", f"{reason} renamed over it, {counts}"
    failing = [c for c in cells if c.holder == "none" and c.missing]
    if failing:
        return _checker(failing, tool)
    for name in CLEAN:
        why = _too_few(name, tool)
        if why is not None:
            return "inconclusive", "R4", why
        v = tool[name]
        if v.torn:
            why = f"{name} saw a torn file in {v.torn:,} of {v.lookups:,} lookups"
            return "inconclusive", "R4", why
    reason = "Neither the independent tool nor PRISM found the name missing"
    return "not reproduced", "R3n", reason


def _controls(bed: Sequence[Variant], tool: Mapping[str, Variant]) -> str | None:
    """Return why the controls failed, or None when they held: a bed negative
    control, whose writer renames, that missed the name or made fewer than
    `LOOKUPS` lookups, or a positive control, a bed variant whose writer leaves a
    gap or the system's T13, that never missed it."""
    negative = [v for v in bed if v.mode == "rename"]
    positive = [v for v in bed if v.mode == "gap"]
    if not negative or not positive or "T13" not in tool:
        return "The controls need a bed negative, a bed positive, and T13"
    for v in negative:
        if v.missing or v.lookups < LOOKUPS:
            return (
                f"Bed negative control {v.name} made {v.lookups:,} lookups and "
                f"missed the name in {v.missing:,}, where it must make {LOOKUPS:,} "
                "or more and miss in none"
            )
    for v in [*positive, tool["T13"]]:
        if not v.missing:
            return f"Positive control {v.name} never missed the name"
    return None


def _checker(
    failing: Sequence[Cell], tool: Mapping[str, Variant]
) -> tuple[str, str, str]:
    """Return `checker suspect` when `_uncleared` finds no reason against any PRISM
    cell of `failing`, else `inconclusive` with the first reason."""
    found = []
    for c in failing:
        why = _uncleared(c, tool)
        if why is not None:
            return "inconclusive", "R4", why
        v = tool[MATCH[c.placement, c.lookup]]
        found.append(
            f"{c.name} in {c.missing:,} of {c.lookups:,} lookups "
            f"({share_text(c.missing, c.lookups)}) and {v.name} in none of {v.lookups:,} "
            f"({share_text(0, v.lookups)})"
        )
    reason = "PRISM found the name missing where the independent tool did not, "
    return "checker suspect", "R3", reason + ", ".join(found)


def _uncleared(c: Cell, tool: Mapping[str, Variant]) -> str | None:
    """Return why the variant of PRISM cell `c`'s lookup cannot show that PRISM's
    misses are its own, or None when it can: it made `LOOKUPS` or more lookups,
    renamed at least as often, and the upper bound of its share of misses lies
    below the cell's lower bound. Its misses are 0, since no variant of
    `REPRODUCE` missed."""
    name = MATCH.get((c.placement, c.lookup))
    if name is None:
        return f"No variant matches PRISM cell {c.name}"
    why = _too_few(name, tool)
    if why is not None:
        return why
    v = tool[name]
    if v.renames_per_s < c.renames_per_s:
        return (
            f"{name} renamed {v.renames_per_s:,.0f} times a second, below the "
            f"{c.renames_per_s:,.0f} of PRISM cell {c.name}"
        )
    low, high = share_bounds(c.missing, c.lookups)[0], zero_upper(v.lookups)
    if low <= high:
        return (
            f"PRISM cell {c.name}'s lower bound {sci(low)} is not above {name}'s "
            f"upper bound {sci(high)}"
        )
    return None


def _check_writers(tool: Mapping[str, Variant]) -> None:
    """Raise `Usage` for a variant whose writer mode is not the one the variant
    table of tools/xcheck/README.md gives: gap for T13 and rename for the rest."""
    for name, v in tool.items():
        want = "gap" if name == "T13" else "rename"
        if v.mode != want:
            raise Usage(f"{name} needs a {want} writer, not {v.mode}")


def _too_few(name: str, tool: Mapping[str, Variant]) -> str | None:
    lookups = tool[name].lookups if name in tool else 0
    if lookups < LOOKUPS:
        return f"{name} has {lookups:,} lookups, below {LOOKUPS:,}"
    return None


def _variants(paths: Sequence[str]) -> list[Variant]:
    """Return the variants of the tool documents at `paths`, grouped by file name
    up to its first `-`, in the order of each group's first file. Raises `Usage`
    for a file that is not a rename_race document of format 1 or lacks a field of
    its role, and for a group without exactly one writer document, with readers of
    more than one syscall, or with no lookup."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for path in paths:
        doc = _json(Path(path))
        if (
            not isinstance(doc, dict)
            or doc.get("tool") not in ("rename_race", "rename_race.sh")
            or "format" not in doc
        ):
            raise Usage(f"{path} is not a rename_race document")
        if doc["format"] != 1:
            raise Usage(
                f"{path} has rename_race format {doc['format']}; this script reads "
                "format 1"
            )
        _fields(Path(path), doc, _TOOL_FIELDS)
        groups.setdefault(Path(path).name.split("-")[0], []).append(doc)
    return [_variant(name, docs) for name, docs in groups.items()]


def _variant(name: str, docs: Sequence[dict[str, Any]]) -> Variant:
    writers = [d for d in docs if d["role"] == "writer"]
    readers = [d for d in docs if d["role"] == "reader"]
    syscalls = {d["syscall"] for d in readers}
    if len(writers) != 1 or len(syscalls) != 1:
        raise Usage(f"{name} needs one writer document and readers of one syscall")
    (w,) = writers
    lookups = sum(d["lookups"] for d in readers)
    if not lookups:
        raise Usage(f"{name} made no lookup")
    errors: Counter[str] = Counter()
    for d in readers:
        errors.update(d["errors"])
    return Variant(
        name,
        syscalls.pop(),
        w["mode"],
        lookups,
        sum(errors[k] for k in _MISSES),
        sum(n for k, n in errors.items() if k.endswith(" ESTALE")),
        # A stat reader of rename_race.sh reads no file, so its torn and older
        # are null.
        sum(d["torn"] or 0 for d in readers),
        sum(d["older"] or 0 for d in readers),
        w["renames"] / w["elapsed_ns"] * 1e9,
    )


def _cells(paths: Sequence[str]) -> list[Cell]:
    """Return the cells of the `coord.replace` records at `paths`, a directory's
    `*.json` files sorted by name, each named by its lookup, holder, and placement
    and every other param, or `scenario_version`, whose value differs between the
    records. Raises `Usage` for a file that is not a `coord.replace` record of
    `unit=file` whose params this PRISM reads, for a raw doc that cannot be read or
    lacks a field of its role, and for a cell with no lookup."""
    records = []
    for path in map(Path, paths):
        for file in sorted(path.glob("*.json")) if path.is_dir() else [path]:
            try:
                record = RunRecord.model_validate(_json(file))
            except ValidationError:
                raise Usage(f"{file} is not a coord.replace record") from None
            if record.scenario != "coord.replace":
                raise Usage(f"{file} is not a coord.replace record")
            # A record written before a param existed holds it at its default.
            try:
                params = validate_model(
                    ReplaceParams, record.params, "params"
                ).model_dump()
            except UsageError as err:
                raise Usage(f"{file} has {err}") from None
            if params["unit"] != "file":
                raise Usage(
                    f"{file} is a coord.replace record of unit={params['unit']}; "
                    "the verdict reads unit=file records"
                )
            params["scenario_version"] = record.scenario_version
            records.append((file, record, params))
    varying = {
        k
        for *_, p in records
        for k in p
        if len({json.dumps(q[k]) for *_, q in records}) > 1
    }
    names = sorted({"lookup", "holder", "placement"} | varying)
    groups: dict[str, list[tuple[Path, RunRecord, dict[str, Any]]]] = {}
    for file, r, p in records:
        name = " ".join(f"{k}={param_text(p[k])}" for k in names)
        groups.setdefault(name, []).append((file, r, p))
    return [_cell(name, group) for name, group in groups.items()]


def _cell(name: str, group: Sequence[tuple[Path, RunRecord, dict[str, Any]]]) -> Cell:
    raws = [
        file.parent / f"{r.run_id}-coord" / f"r{rank}-replace.json"
        for file, r, _ in group
        for rank in range(r.ranks.world_size)
    ]
    docs = [_fields(raw, _json(raw), _RAW_FIELDS) for raw in raws]
    readers = [d for d in docs if d["role"] == "reader"]
    writers = [d for d in docs if d["role"] == "writer"]
    lookups = sum(d["reads"] for d in readers)
    if not lookups:
        raise Usage(f"PRISM cell {name} made no lookup")
    kinds: Counter[str] = Counter()
    for d in readers:
        kinds.update(d["kinds"])
    p = group[0][2]
    return Cell(
        name,
        p["lookup"],
        p["holder"],
        p["placement"],
        len(group),
        lookups,
        kinds["missing"],
        kinds["estale"],
        kinds["torn"],
        kinds["older"],
        sum(d["rounds"] for d in writers) / sum(d["loop_ns"] for d in writers) * 1e9,
    )


def _fields(
    path: Path, doc: dict[str, Any], fields: Mapping[str, Sequence[str]]
) -> dict[str, Any]:
    """Return `doc`, the document at `path`. Raises `Usage` when it lacks `role`
    or a field that `fields` names for its role."""
    lost = [k for k in ("role", *fields.get(doc.get("role", ""), ())) if k not in doc]
    if lost:
        raise Usage(f"{path} lacks {', '.join(lost)}")
    return doc


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise Usage(f"cannot read {path}: {err}") from None


def _row(row: Variant | Cell) -> dict[str, Any]:
    low, high = share_bounds(row.missing, row.lookups)
    return {**row._asdict(), "low": low, "high": high}


def _markdown(
    first: str, bed: Sequence[Variant], tool: Iterable[Variant], cells: Sequence[Cell]
) -> str:
    counts = (
        "| lookups | missing | ESTALE | torn | older | missing (95%, independent) "
        "| renames/s |"
    )
    lines = [first, ""]
    for title, variants in (("tool variant", tool), ("bed control", bed)):
        lines += [f"| {title} | syscall | writer {counts}", "|---" * 10 + "|"]
        lines += [f"| {v.name} | {v.syscall} | {v.mode} {_counts(v)}" for v in variants]
        lines.append("")
    lines += [f"| PRISM cell | repeats {counts}", "|---" * 9 + "|"]
    lines += [f"| {c.name} | {c.repeats} {_counts(c)}" for c in cells]
    return "\n".join(lines) + "\n"


def _counts(row: Variant | Cell) -> str:
    return (
        f"| {row.lookups:,} | {row.missing:,} | {row.estale:,} | {row.torn:,} | "
        f"{row.older:,} | {share_text(row.missing, row.lookups)} | "
        f"{row.renames_per_s:,.0f} |"
    )


if __name__ == "__main__":
    sys.exit(main())
