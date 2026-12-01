# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Exporters write a `Summary` into a directory, `summary.json`, one CSV file per
table, the `evidence.html` page, the `index.html` entry page, the report's
`disclosure.json`, and the `noise.json` of two or more campaigns, and
`write_explorer` writes the run explorer, with its graphs and job pages and the
copies of the side files the job pages link, beside them, each file swapped in
whole with `os.replace`, so `prism report --out` never leaves a partial file and
a rerun over the same records rewrites the same bytes."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import secrets
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel

from prism_bench.dashboard.common import JOB_ID, job_link, report_input_notes
from prism_bench.dashboard.compare_page import render_compare
from prism_bench.dashboard.explorer import (
    RUN_ID,
    ExplorerRecord,
    ExplorerRun,
    build_explorer,
    render_index,
)
from prism_bench.dashboard.glossary import render_glossary
from prism_bench.dashboard.graphs_page import render_graphs
from prism_bench.dashboard.job_page import (
    JobPart,
    JobView,
    job_parts,
    job_script,
    job_view,
    linked_side_files,
    render_job,
    side_file_url,
)
from prism_bench.dashboard.page import render_evidence
from prism_bench.dashboard.run_page import RunView, render_run
from prism_bench.disclosure import Disclosure
from prism_bench.errors import load_json
from prism_bench.record import RunRecord, SideFile
from prism_bench.replication import NoiseDoc
from prism_bench.storage.posix import IoError
from prism_bench.summary import Aggregate, Summary

_TABLES = (
    "runs",
    "phases",
    "failed_phases",
    "cells",
    "nodes",
    "ranks",
    "seconds",
    "intervals",
    "slow_ops",
    "metrics",
    "semantics",
    "hazards",
    "writeback",
    "record_plane",
    "criteria",
    "comparisons",
    "cell_pairs",
    "gates",
    "findings",
    "agent_scaling",
    "attempts",
    "survivorship",
    "agent_cost",
    "lead_map",
    "campaigns",
    "anchors",
    "xchecks",
    "capacity_surface",
    "replication",
    "tools",
    "clients",
    "capabilities",
    "capability_skips",
)
"""The `Summary` lists `write_csv` writes, one `csv/<table>.csv` each."""


def write_json(
    summary: Summary, out: Path, *, doc: dict[str, Any] | None = None
) -> list[Path]:
    """Write `out/summary.json`, the summary keyed by alias as compact JSON with
    sorted keys and one trailing newline, and return its path. When given, `doc`
    holds the summary dumped in JSON mode with aliases. Raises `OSError`."""
    if doc is None:
        doc = summary.model_dump(mode="json", by_alias=True)
    text = json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n"
    return [_replace(out / "summary.json", text)]


def write_csv(
    summary: Summary, out: Path, *, doc: dict[str, Any] | None = None
) -> list[Path]:
    """Write `out/csv/<table>.csv` for each table of `_TABLES` and return the paths.

    The header holds the row model's field aliases in field order, so `pass_` reads
    `pass`, and an `Aggregate` field takes three columns, `<field>.median`,
    `<field>.min`, and `<field>.max`. A null is an empty cell, a string is itself,
    a bool reads `true` or `false`, a number is its JSON text, so a float keeps
    every digit, a list joins its items with `;`, and an object is its compact
    JSON. A table with no rows writes its header alone. When given, `doc` holds
    the summary dumped in JSON mode with aliases. Raises `OSError`.
    """
    if doc is None:
        doc = summary.model_dump(mode="json", by_alias=True)
    (out / "csv").mkdir(exist_ok=True)
    paths = []
    for table in _TABLES:
        (model,) = get_args(Summary.model_fields[table].annotation)
        columns = _columns(model)
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(f"{key}.{sub}" if sub else key for key, sub in columns)
        for row in doc[table]:
            values = (
                row[key] if sub is None else (row[key] or {}).get(sub)
                for key, sub in columns
            )
            writer.writerow(map(_cell, values))
        paths.append(_replace(out / "csv" / f"{table}.csv", buf.getvalue()))
    return paths


_ENTRY = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    '<meta http-equiv="refresh" content="0; url=explorer/graphs.html">'
    "<title>prism report</title></head><body>"
    '<p><a href="explorer/graphs.html">Open the graphs</a>.</p></body></html>\n'
)
"""The entry page, which opens the run explorer's graphs page."""


def write_html(summary: Summary, out: Path, disclosure: Disclosure) -> list[Path]:
    """Write `out/evidence.html`, the `render_evidence` page with `disclosure`,
    and `out/index.html`, the entry page that opens `explorer/graphs.html`, and
    return their paths. Raises `OSError`, and the `IoError` kind `io_error` and the
    `ValueError` of `read_profiles`."""
    return [
        _replace(out / "evidence.html", render_evidence(summary, disclosure)),
        _replace(out / "index.html", _ENTRY),
    ]


def write_document(doc: Disclosure | NoiseDoc, out: Path, name: str) -> Path:
    """Write `out/<name>`, `doc` keyed by alias, indented, with sorted keys and
    one trailing newline, and return its path. Raises `OSError`."""
    data = doc.model_dump(mode="json", by_alias=True)
    text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    return _replace(out / name, text)


def write_explorer(
    runs: Sequence[ExplorerRun],
    summary: Summary,
    out: Path,
    each: Callable[[ExplorerRun, RunView], None],
) -> list[Path]:
    """Write `out/explorer/index.html`, the `render_index` page of `runs` with
    the input notes of `summary`,
    `out/explorer/glossary.html`, the `render_glossary` page,
    `out/explorer/run.html`, the `render_run` page of `runs` and `each`,
    `out/explorer/job.html`, the `render_job` page of the records with job links,
    `out/explorer/compare.html`, the `render_compare` page of `runs` and `summary`,
    and `out/explorer/graphs.html`, the `render_graphs` page of the same, and
    return their paths. Raises what `each` raises,
    `OSError`, and `IoError` kind `io_error` as `chart_script` does."""
    explorer = out / "explorer"
    explorer.mkdir(exist_ok=True)
    ids = [
        record.summary.run_id
        for run in runs
        for record in run.records
        if job_link(record.summary.run_id, record.summary.scenario) is not None
    ]
    return [
        _replace(
            explorer / "index.html", render_index(runs, report_input_notes(summary))
        ),
        _replace(explorer / "glossary.html", render_glossary()),
        _replace(explorer / "run.html", render_run(runs, each)),
        _replace(explorer / "job.html", render_job(ids)),
        _replace(explorer / "compare.html", render_compare(runs, summary)),
        _replace(explorer / "graphs.html", render_graphs(runs, summary, out.name)),
    ]


def export(
    summary: Summary,
    records: Mapping[Path, RunRecord],
    out: Path,
    disclosure: Disclosure,
    noise: NoiseDoc | None = None,
    *,
    dropped: Mapping[Path, Sequence[SideFile]] | None = None,
) -> tuple[list[Path], list[tuple[Path, SideFile, OSError | None]]]:
    """Create the directory `out`, run `write_json`, `write_csv`, `write_html`,
    and `write_document` of `disclosure.json` into it, and of `noise.json`
    when `noise` is given, removing an earlier report's `noise.json` when it
    is not and `_written` finds it a `prism.noise/v1` document. Remove each
    `out/explorer/<id>.json` whose stem `RUN_ID` matches and that `_written` finds
    a `prism.explorer/` document, then run `write_explorer` with the
    `build_explorer` runs of `summary` and `records`, the records it was built from
    keyed by their files. For each record with a job link, write its
    `out/explorer/jobs/<run_id>.js` and remove earlier job files with their
    own `prism.job/v1` marker that this report did not write.
    Copy each linked side file to `out/explorer/jobs/<run_id>/<path>` in the pass
    that checks its bytes against the record's sha256. Keep and link the copy
    only on a match. Leave out each linked file whose bytes differ or that cannot
    be read, and keep copies from earlier reports. `dropped` holds, by record file, the
    side files that the parse pass left out because their bytes differ. Export reads
    none of them, and a job page counts one that a raw link would name, the
    lowest-numbered rank's file of its sha256, as a file the report could not copy.
    Return the paths written, including the copies, sorted, and the side files
    this export left out as `(record file, side file, read error or None)` in record
    order and then in each record's side-file order. Raises `IoError` (kind
    `io_error`, exit 4) naming the path on an `OSError` outside the side-file reads."""
    explorer = out / "explorer"
    jobs = explorer / "jobs"
    record_files = {r.run_id: file for file, r in records.items()}
    dropped = dropped or {}
    left_out: dict[Path, dict[SideFile, OSError | None]] = {}
    written_copies: set[Path] = set()
    written_jobs: set[Path] = set()

    def copy_links(run: ExplorerRun, view: RunView) -> None:
        parts = job_parts(view)
        for record in run.records:
            row = record.summary
            if job_link(row.run_id, row.scenario) is None:
                continue
            file = record_files[row.run_id]
            phases = parts.get(row.run_id, [])
            job, results = _copy_job(
                run, record, phases, file, jobs, dropped.get(file, ())
            )
            for side, result in results.items():
                if isinstance(result, Path):
                    written_copies.add(result)
                else:
                    left_out.setdefault(file, {})[side] = result
            written_jobs.add(_replace(jobs / f"{row.run_id}.js", job_script(job)))

    try:
        out.mkdir(parents=True, exist_ok=True)
        doc = summary.model_dump(mode="json", by_alias=True)
        paths = write_json(summary, out, doc=doc) + write_csv(summary, out, doc=doc)
        del doc
        paths += write_html(summary, out, disclosure)
        paths.append(write_document(disclosure, out, "disclosure.json"))
        if noise is not None:
            paths.append(write_document(noise, out, "noise.json"))
        elif _written(out / "noise.json", "prism.noise/v1"):
            (out / "noise.json").unlink()
        for old in explorer.glob("*.json"):
            if RUN_ID.fullmatch(old.stem) and _written(old, "prism.explorer/"):
                old.unlink()
        jobs.mkdir(parents=True, exist_ok=True)
        paths += write_explorer(
            build_explorer(
                summary, {file.as_posix(): r for file, r in records.items()}
            ),
            summary,
            out,
            copy_links,
        )
        for old in jobs.glob("*.js"):
            if old not in written_jobs and _written_job(old):
                old.unlink()
        paths.extend(written_jobs)
        paths.extend(written_copies)
    except OSError as err:
        path = out if err.filename is None else err.filename
        raise IoError(f"cannot write {path}: {err.strerror or err}") from None
    return sorted(paths), [
        (file, side, left_out[file][side])
        for file, record in records.items()
        if file in left_out
        for side in record.side_files or ()
        if side in left_out[file]
    ]


def _copy_job(
    run: ExplorerRun,
    record: ExplorerRecord,
    phases: Sequence[JobPart],
    file: Path,
    jobs: Path,
    dropped: Sequence[SideFile],
) -> tuple[JobView, dict[SideFile, Path | OSError | None]]:
    """Return the job view of `record` and the result of each side file copy it
    tried: the copy's path, the read error, or None on a sha256 mismatch. Each
    link of the view names a copy. `dropped` holds the files that the parse pass left
    out. The view counts one that a raw link would name, the lowest-numbered rank's file
    of its sha256, as a file the report could not copy. Raises `OSError` as
    `_copy_side_file` does."""
    run_id = record.summary.run_id
    results: dict[SideFile, Path | OSError | None] = {}
    uncopied = dict.fromkeys(dropped)

    def copies(side: SideFile) -> bool:
        if side not in results:
            copy = jobs.parent / side_file_url(run_id, side)
            results[side] = _copy_side_file(
                file.parent / side.path, side.sha256, copy, jobs
            )
        return isinstance(results[side], Path)

    while True:
        job = job_view(run, record, phases, uncopied=uncopied.keys(), copies=copies)
        failed_links = [
            side for side in linked_side_files(record, job) if not copies(side)
        ]
        if not failed_links:
            return job, results
        uncopied.update(
            (side, None)
            for side, result in results.items()
            if not isinstance(result, Path)
        )
        sides = [side for side in record.side_files or () if side not in uncopied]
        record = record.model_copy(update={"side_files": sides})


def _columns(model: type[BaseModel]) -> list[tuple[str, str | None]]:
    """Return `(alias, None)` per field of `model`, or `(alias, part)` per
    `Aggregate` part of an `Aggregate` field, in field order."""
    columns: list[tuple[str, str | None]] = []
    for name, field in model.model_fields.items():
        key = field.alias or name
        if Aggregate in (field.annotation, *get_args(field.annotation)):
            columns += [(key, part) for part in Aggregate.model_fields]
        else:
            columns.append((key, None))
    return columns


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        # The JSON text of a number, at a quarter of json.dumps's cost on a
        # summary of a million cells.
        return repr(value)
    if isinstance(value, list):
        return ";".join(map(_cell, value))
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _written(path: Path, schema: str) -> bool:
    """Return whether `path` is a regular file, not a symlink, holding a JSON
    object whose `schema` starts with `schema`, as a document that a report
    wrote does, and False for anything else or unreadable, so a report never
    removes a file it did not write."""
    if path.is_symlink() or not path.is_file():
        return False
    try:
        doc = load_json(path.read_bytes())
    except (OSError, ValueError):
        return False
    found = doc.get("schema") if isinstance(doc, dict) else None
    return isinstance(found, str) and found.startswith(schema)


def _written_job(path: Path) -> bool:
    """Return whether `path` is a regular file, not a symlink, whose stem has the
    `JOB_ID` form and whose first line is its own `// prism.job/v1 <stem>` marker,
    and False for anything else or unreadable, so a report never removes a job
    script it did not write."""
    if JOB_ID.fullmatch(path.stem) is None:
        return False
    marker = f"// prism.job/v1 {path.stem}\n".encode("ascii")
    try:
        if path.is_symlink() or not path.is_file():
            return False
        with path.open("rb", buffering=0) as f:
            return f.read(len(marker)) == marker
    except OSError:
        return False


def _replace(path: Path, text: str) -> Path:
    """Write `text` to `path` through `.<name>.<random>.tmp` beside it and
    `os.replace`, as `record.write_record` does, so a reader sees the old file or
    the new one. Unlike a record, nothing is fsynced, because a rerun rebuilds every
    file from the records."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink()
        raise
    return path


def _copy_side_file(
    source: Path, sha256: str, copy: Path, jobs: Path
) -> Path | OSError | None:
    """Stream `source` into a temp in `jobs` and publish it at `copy` on a match.
    Return `copy` on success, None on a sha256 mismatch, or the source's open,
    read, or close `OSError`, the read's when both the read and the close fail.
    Raises `OSError` from other filesystem operations."""
    try:
        src = source.open("rb")
    except OSError as err:
        return err
    try:
        digest = hashlib.sha256()
        tmp = jobs / f".{copy.name}.{secrets.token_hex(4)}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        published = False
        try:
            with os.fdopen(fd, "wb") as dst:
                while True:
                    try:
                        chunk = src.read(1024 * 1024)
                    except OSError as err:
                        return err
                    if not chunk:
                        break
                    digest.update(chunk)
                    dst.write(chunk)
            try:
                src.close()
            except OSError as err:
                return err
            if digest.hexdigest() != sha256:
                return None
            copy.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, copy)
            published = True
        finally:
            if not published:
                tmp.unlink()
    finally:
        with suppress(OSError):
            src.close()
    return copy
