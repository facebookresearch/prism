# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Run PRISM beside an independent tool on one target, in the interleaved rounds of
`prism selfcheck`, and write a prism.xcheck/v1 document with the tool's identity and
the verdict.

Usage: `python tools/xcheck/kit.py list | tools | run CASE | pr-text DOC...`, each
with `--help`. The exit codes of `run` are the table in tools/xcheck/README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shlex
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple, NoReturn, cast

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prism_bench.command import run_bounded
from prism_bench.crosscheck import (
    Count,
    Mode,
    OutcomeResult,
    RatioResult,
    Side,
    Verdict,
    XcheckDocument,
    XcheckSample,
    XcheckTool,
    as_expected,
    display_version,
    mode_note,
    result_text,
)
from prism_bench.record import RunRecord
from prism_bench.storage.posix import MOUNTINFO, MountEntry, mount_entry
from xcheck import cases, tooling
from xcheck.cases import Ctx, OutcomeCase, PrismRun, RatioCase, RunFailed
from xcheck.judge import outcome_row, ratio_row

ROUNDS = 12
"""The rounds of a ratio case, the count `order_interval` needs."""
ORDERS: tuple[tuple[Side, Side], ...] = (
    ("prism", "reference"),
    ("reference", "prism"),
)
"""Round i of a ratio case runs its sides in `ORDERS[i % 2]`, so each side goes first
in half the rounds, and the two always run one after the other, as the rounds of
`prism selfcheck` do."""
OUTCOME_STEPS: tuple[Side, ...] = ("prism", "reference", "reference", "prism")
"""The runs of an outcome case, whose counts each side pools."""
_EXPORT = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_FETCHED = ("fio", "hyperfine")
_TIME = "%Y-%m-%dT%H:%M:%S.%fZ"
_TOOLS_DIR = (
    "searched before PATH, as fetch_tools.sh DIR fills it (default $XCHECK_TOOLS)"
)


class Usage(Exception):
    """A bad command line, which exits 2 and writes no document."""


class Unjudged(Exception):
    """A sample that could not be read, which ends the case as `not_run`, exit 3."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise Usage(message)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand and return its exit code. A usage error prints `xcheck:
    <message>` on stderr, and with `--json` also `{"error": {"kind": "usage",
    "message": ...}}` on stdout, and returns 2."""
    args_list = sys.argv[1:] if argv is None else list(argv)
    try:
        args = _parser().parse_args(args_list)
        code: int = args.handler(args)
    except Usage as err:
        if "--json" in args_list:
            print(json.dumps({"error": {"kind": "usage", "message": str(err)}}))
        print(f"xcheck: {err}", file=sys.stderr)
        return 2
    return code


def _parser() -> _Parser:
    parser = _Parser(prog="xcheck", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("list", help="list the cases")
    cmd.add_argument("--json", action="store_true", help="print one JSON document")
    cmd.set_defaults(handler=_list)
    cmd = commands.add_parser("tools", help="find every tool the kit knows")
    cmd.add_argument("--tools-dir", help=_TOOLS_DIR)
    cmd.add_argument("--json", action="store_true", help="print one JSON document")
    cmd.set_defaults(handler=_tools)
    cmd = commands.add_parser("run", help="run one case and write its document")
    cmd.add_argument("case", help="a case id, as `list` prints it")
    cmd.add_argument("--target", required=True, help="the filesystem under test")
    cmd.add_argument("--out", required=True, help="where the document and runs go")
    cmd.add_argument("--tools-dir", help=_TOOLS_DIR)
    cmd.add_argument("--prism", default="prism", help="how to run PRISM")
    cmd.add_argument("--prism-prefix", default="", help="put before each PRISM run")
    cmd.add_argument(
        "--tool-prefix", default="", help="put before each tool run, or local:<n>"
    )
    cmd.add_argument("--aa", action="store_true", help="run the tool on both sides")
    cmd.add_argument("--control", action="store_true", help="run the tool's control")
    cmd.add_argument("--export", help="an anonymized name of the target's export")
    cmd.add_argument("--json", action="store_true", help="print the document")
    cmd.set_defaults(handler=_run)
    cmd = commands.add_parser("pr-text", help="print the B8 block of a PR")
    cmd.add_argument("docs", nargs="+", metavar="DOC", help="a document `run` wrote")
    cmd.set_defaults(handler=_pr_text)
    return parser


def _list(args: argparse.Namespace) -> int:
    rows = [
        {
            "id": c.id,
            "scenario": c.scenario,
            "kind": c.kind,
            "reference": c.reference,
            "nodes": c.nodes,
            "statistic": c.statistic,
        }
        for c in cases.CASES.values()
    ]
    if args.json:
        print(json.dumps({"cases": rows}))
        return 0
    for r in rows:
        print(f"{r['id']}  {r['kind']}  {r['reference']}  {r['nodes']} node(s)")
    return 0


def _tools(args: argparse.Namespace) -> int:
    tools_dir = _tools_dir(args.tools_dir)
    found = [tooling.identify(name, tools_dir) for name in tooling.LICENSES]
    if args.json:
        print(json.dumps({"tools": [t.model_dump() for t in found]}))
        return 0
    for t in found:
        if t.path is None:
            print(f"{t.name}  missing")
        else:
            version = display_version(t.version)
            print(f"{t.name}  {version}  {t.path}  {t.license}  {t.origin}")
    return 0


def _tools_dir(given: str | None) -> Path | None:
    given = given or os.environ.get("XCHECK_TOOLS")
    if given and not Path(given).is_dir():
        raise Usage("--tools-dir must be a directory")
    return Path(given) if given else None


class _Checked(NamedTuple):
    """The checked flags of `run`, and the mount of its target."""

    case: RatioCase | OutcomeCase
    target: Path
    out: Path
    tools_dir: Path | None
    mode: Mode
    prism: list[str]
    command: str
    copies: int
    prefix: list[str]
    mountinfo: str
    mount: MountEntry


_Outcome = tuple[Verdict, str | None, RatioResult | OutcomeResult | None, int]


def _run(args: argparse.Namespace) -> int:
    """Check the flags, run the case's sides in rounds, judge them, write the
    document, and return the exit code that tools/xcheck/README.md lists."""
    c = _check(args)
    tool = tooling.identify(c.case.reference, c.tools_dir)
    notes = []
    if tool.real is not None and mount_entry(c.mountinfo, tool.real) == c.mount:
        notes.append(
            f"{tool.name} runs from the target filesystem; "
            "its exec reads count in its samples"
        )
    for note in notes:
        print(f"xcheck: {note}", file=sys.stderr)
    started, began = datetime.now(timezone.utc), time.monotonic()
    samples: list[XcheckSample] = []
    runs: list[PrismRun] = []
    verdict, reason, result, code = _execute(c, tool, samples, runs, began)
    # A v1 record has no digest.
    builds = sorted({r.record.tool.source_digest for r in runs}, key=str)
    worlds = sorted(
        {(r.record.ranks.world_size, r.record.ranks.num_nodes) for r in runs}
    )
    if len(builds) > 1 and code == 0:
        verdict, result, code = "not_run", None, 4
        reason = (
            f"PRISM runs of one case came from builds {' and '.join(map(str, builds))}"
        )
    elif len(worlds) > 1 and code == 0:
        verdict, result, code = "not_run", None, 4
        sizes = " and ".join(_world(ranks, nodes) for ranks, nodes in worlds)
        reason = f"PRISM runs of one case ran {sizes}"
    world_size, num_nodes = worlds[0] if worlds else (None, None)
    doc = XcheckDocument(
        schema="prism.xcheck/v1",
        case=c.case.id,
        scenario=c.case.scenario,
        scenario_version=runs[0].record.scenario_version if runs else None,
        mode=c.mode,
        row=c.case.row,
        statistic=c.case.statistic,
        params=c.case.record_params(),
        world_size=world_size,
        num_nodes=num_nodes,
        fs_type=c.mount.fs_type,
        export=args.export,
        source_digest=builds[0] if builds else None,
        bundle_digest=runs[0].record.tool.bundle_digest if runs else None,
        run_ids=[r.record.run_id for r in runs],
        tool=tool,
        started_at=started.strftime(_TIME),
        samples=samples,
        notes=notes,
        verdict=verdict,
        reason=reason,
        result=result,
    )
    suffix = "" if c.mode == "compare" else f"-{c.mode}"
    path = c.out / f"{_file(c.case.id)}-{c.mount.fs_type}{suffix}.json"
    path.write_text(doc.model_dump_json(by_alias=True, indent=1) + "\n")
    if args.json:
        print(doc.model_dump_json(by_alias=True))
    else:
        _print_doc(doc, path)
    if code:
        print(f"xcheck: {reason}", file=sys.stderr)
        return code
    return _exit_code(doc)


def _check(args: argparse.Namespace) -> _Checked:
    """Check every flag of `run`, read the target's mount, and create `--out` and
    write a file there. Raises Usage for the first check that fails."""
    case = cases.CASES.get(args.case)
    if case is None:
        raise Usage(f"unknown case {args.case}; kit.py list names them")
    target, out = Path(args.target), Path(args.out)
    if not target.is_dir():
        raise Usage("--target must be an existing directory")
    if out.exists() and not out.is_dir():
        raise Usage("--out must be a directory")
    tools_dir = _tools_dir(args.tools_dir)
    if args.export is not None and not _EXPORT.fullmatch(args.export):
        raise Usage(f"--export must match ^{_EXPORT.pattern}$")
    if args.aa and args.control:
        raise Usage("--aa and --control exclude each other")
    copies = _copies(args.tool_prefix)
    prism_words = _words("--prism", args.prism)
    if not prism_words:
        raise Usage("--prism must name a command")
    prism = [*_words("--prism-prefix", args.prism_prefix), *prism_words]
    prefix = [] if copies else _words("--tool-prefix", args.tool_prefix)
    n = case.min_ranks
    rule = "exactly" if case.exact_ranks else "at least"
    if not case.tool_per_rank:
        if copies:
            raise Usage(
                f"case {case.id} runs its tool as one process, and local:{copies} "
                f"starts {copies} copies of it"
            )
        if n > 1 and not args.prism_prefix:
            raise Usage(
                f"case {case.id} needs {rule} {n} ranks; give a --prism-prefix "
                f"that starts {n} ranks, such as 'prism launch --ranks {n} --'"
            )
    elif case.nodes == 2 and (not (args.prism_prefix and args.tool_prefix) or copies):
        raise Usage(
            f"case {case.id} needs 2 nodes; give --prism-prefix and --tool-prefix "
            "that start its ranks on 2 nodes, not local:<n>"
        )
    elif (n > 1 and not (args.prism_prefix and args.tool_prefix)) or (
        copies and not case.allows(copies)
    ):
        raise Usage(
            f"case {case.id} needs {rule} {n} ranks; give --prism-prefix and "
            f"--tool-prefix that start {n} of each, such as "
            f"'prism launch --ranks {n} --' and local:{n}"
        )
    mountinfo = Path(MOUNTINFO).read_text()
    mount = mount_entry(mountinfo, str(target))
    beds = case.control_beds
    if args.control and not beds:
        raise Usage(f"case {case.id} has no control")
    if args.control and "any" not in beds and mount.fs_type not in beds:
        raise Usage(
            f"case {case.id}: the control is valid on {', '.join(beds)} only, "
            f"and the target is {mount.fs_type}"
        )
    try:
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=out):
            pass
    except OSError as err:
        raise Usage(f"--out {out}: {err.strerror}") from err
    mode: Mode = "aa" if args.aa else "control" if args.control else "compare"
    return _Checked(
        case,
        target,
        out,
        tools_dir,
        mode,
        prism,
        prism_words[0],
        copies,
        prefix,
        mountinfo,
        mount,
    )


def _execute(
    c: _Checked,
    tool: XcheckTool,
    samples: list[XcheckSample],
    runs: list[PrismRun],
    began: float,
) -> _Outcome:
    """Run the case's rounds in a fresh run dir on the target, judge them, and remove
    the run dir. Returns the verdict, reason, result, and exit code, which is 0 for a
    judged case, whose code `_exit_code` gives, 3 for a case not run, and 4 for a
    failed run."""
    if tool.path is None:
        reason = f"{tool.name} {tool.error}"
        if tool.name in _FETCHED:
            reason += "; tools/xcheck/fetch_tools.sh DIR installs it"
        return "not_run", reason, None, 3
    if c.mode != "aa" and shutil.which(c.command) is None:
        return "not_run", "prism not found; pass --prism", None, 3
    run_dir = c.target / f"xcheck-{_file(c.case.id)}-{secrets.token_hex(4)}"
    try:
        run_dir.mkdir()
    except OSError as err:
        return "not_run", _os_error(err), None, 4
    outcome: _Outcome
    left = None
    try:
        ctx = Ctx(c.target, c.out, run_dir, tool.path, c.prefix, c.copies)
        c.case.prepare(ctx)
        _rounds(c.case, ctx, c.mode, c.prism, samples, runs, began)
        outcome = (*_judge(c.case, samples), 0)
    except RunFailed as err:
        outcome = "not_run", str(err), None, 4
    except OSError as err:
        outcome = "not_run", _os_error(err), None, 4
    except Unjudged as err:
        outcome = "not_run", str(err), None, 3
    finally:
        try:
            shutil.rmtree(run_dir)
        except OSError as err:
            left = _os_error(err)
    if left is None:
        return outcome
    # A run dir left on the target fails the case, and keeps the reason of the
    # failure that came first.
    _, first, _, code = outcome
    return "not_run", left if code == 0 else f"{first}; {left}", None, 4


def _os_error(err: OSError) -> str:
    return f"{err.filename}: {err.strerror}"


def _file(case_id: str) -> str:
    return case_id.replace("/", "_")


def _words(flag: str, value: str) -> list[str]:
    try:
        return shlex.split(value)
    except ValueError as err:
        raise Usage(f"{flag}: {err}") from err


def _copies(tool_prefix: str) -> int:
    """Return n of `local:<n>`, or 0 for any other tool prefix."""
    if not tool_prefix.startswith("local:"):
        return 0
    n = tool_prefix.removeprefix("local:")
    if not n.isdigit() or not 2 <= int(n) <= 256:
        raise Usage(f"local:{n} needs n from 2 to 256")
    return int(n)


def _rounds(
    case: RatioCase | OutcomeCase,
    ctx: Ctx,
    mode: Mode,
    prism: list[str],
    samples: list[XcheckSample],
    runs: list[PrismRun],
    began: float,
) -> None:
    """Run the sides of every round of `case` one after another, in `ORDERS` for a
    ratio case and `OUTCOME_STEPS` for an outcome case, and append each sample and
    each PRISM run as it ends. A sample's start counts from `began`, the
    `time.monotonic()` reading taken with the document's `started_at`."""
    steps: list[tuple[int, Side]]
    if isinstance(case, RatioCase):
        steps = [(i, side) for i in range(ROUNDS) for side in ORDERS[i % 2]]
    else:
        steps = list(enumerate(OUTCOME_STEPS))
    for i, side in steps:
        print(f"xcheck: round {i} {side} start", file=sys.stderr)
        t0 = time.monotonic()
        tool = side == "reference" or mode == "aa"
        if not tool:
            runs.append(_prism(case, ctx, prism))
        try:
            value: float | Count = (
                case.tool_stat(ctx, mode == "control")
                if tool
                else case.prism_stat(runs[-1])
            )
        except (LookupError, ValueError) as err:
            error = None if tool else runs[-1].record.error
            if error is not None:
                raise RunFailed(
                    f"prism run {case.scenario} failed: {error.kind.value}: "
                    f"{error.message}"
                ) from err
            why = f"no key {err}" if isinstance(err, KeyError) else str(err)
            raise Unjudged(f"the {side} sample could not be read: {why}") from err
        wall = time.monotonic() - t0
        print(f"xcheck: round {i} {side} end {wall:.3f} s", file=sys.stderr)
        samples.append(
            XcheckSample(
                round=i, side=side, t_start_s=t0 - began, wall_s=wall, value=value
            )
        )


def _prism(case: RatioCase | OutcomeCase, ctx: Ctx, prism: list[str]) -> PrismRun:
    """Run one job of the case's scenario and params and return the record rank 0
    printed, with the raw side files it names. Raises RunFailed when the run cannot
    start or exit in time, when no valid record comes back, when a ratio case's run
    did not end `ok`, when the run's ranks do not meet the case's `min_ranks` and
    `exact_ranks` or it had fewer nodes than its `nodes`, or when a raw side file
    is not JSON. An outcome case reads `semantics[]`, which a failed run's record
    also holds."""
    argv = [*prism, "run", case.scenario, "--target", str(ctx.target)]
    for key, value in case.params.items():
        argv += ["--set", f"{key}={json.dumps(value)}"]
    argv += ["--out", str(ctx.out / "prism"), "--json"]
    try:
        done = run_bounded(argv, cases.RUN_TIMEOUT_S)
    except OSError as err:
        raise RunFailed(f"{argv[0]} could not start: {err.strerror}") from err
    if done is None:
        raise RunFailed(
            f"prism run {case.scenario} did not exit in {cases.RUN_TIMEOUT_S:g} s"
        )
    try:
        record: RunRecord | None = RunRecord.model_validate_json(done.stdout)
    except ValidationError:
        record = None
    if record is None or (isinstance(case, RatioCase) and record.status != "ok"):
        error = record and record.error
        lines = done.stderr.decode(errors="replace").strip().splitlines() or [""]
        why = f"{error.kind.value}: {error.message}" if error else lines[-1]
        raise RunFailed(f"prism run {case.scenario} exited {done.returncode}: {why}")
    ran = record.ranks
    if not case.allows(ran.world_size) or ran.num_nodes < case.nodes:
        need = _world(case.min_ranks, case.nodes)
        rule = "exactly" if case.exact_ranks else "at least"
        raise RunFailed(
            f"prism run {case.scenario} ran {_world(ran.world_size, ran.num_nodes)}, "
            f"and case {case.id} needs {rule} {need}"
        )
    raws = {}
    for f in record.side_files or []:
        if f.kind == "raw":
            try:
                raws[Path(f.path).stem] = json.loads(
                    (ctx.out / "prism" / f.path).read_text()
                )
            except json.JSONDecodeError as err:
                raise RunFailed(f"raw side file {f.path} is not JSON: {err}") from err
    return PrismRun(record, raws)


def _world(ranks: int, nodes: int) -> str:
    """Return `1 rank on 1 node` or `2 ranks on 2 nodes`."""
    return f"{ranks} rank{'s' * (ranks != 1)} on {nodes} node{'s' * (nodes != 1)}"


def _judge(
    case: RatioCase | OutcomeCase, samples: list[XcheckSample]
) -> tuple[Verdict, str | None, RatioResult | OutcomeResult]:
    """Judge the samples of every round: the ratio rule of `ratio_row` at the
    case's tolerance for a ratio case, and the interval overlap of `outcome_row`
    for an outcome case, over each side's pooled counts. Raises Unjudged when a
    ratio sample is not above 0."""
    if isinstance(case, RatioCase):
        prism = [s.value for s in samples if s.side == "prism"]
        tool = [s.value for s in samples if s.side == "reference"]
        try:
            row = ratio_row(
                case.row,
                cast(list[float], prism),
                cast(list[float], tool),
                case.tolerance,
                case.floor_ns,
            )
        except ValueError as err:
            raise Unjudged(str(err)) from err
        band = (float(1 - case.tolerance), float(1 + case.tolerance))
        lo, hi = row.interval
        ratio = RatioResult(
            median_ratio=float(row.median_ratio),
            interval=(float(lo), float(hi)),
            band=band,
        )
        return row.verdict, row.reason, ratio
    pooled = {"prism": Count(0, 0), "reference": Count(0, 0)}
    for s in samples:
        v = cast(Count, s.value)
        pooled[s.side] = Count(pooled[s.side].k + v.k, pooled[s.side].n + v.n)
    out = outcome_row(case.row, pooled["prism"], pooled["reference"], case.min_trials)
    counts = OutcomeResult(
        prism=out.prism,
        reference=out.tool,
        prism_bounds=out.prism_bounds,
        reference_bounds=out.tool_bounds,
    )
    return out.verdict, out.reason, counts


def _exit_code(doc: XcheckDocument) -> int:
    """0 when the case ended as its mode expects, as `as_expected` judges it, else
    5."""
    return 0 if as_expected(doc.mode, doc.verdict) else 5


def _print_doc(doc: XcheckDocument, path: Path) -> None:
    tool = doc.tool
    build = doc.source_digest or "not run"
    version = display_version(tool.version)
    print(f"{doc.case} on {doc.fs_type} (prism {build}, {tool.name} {version})")
    print("round  side       value")
    for s in doc.samples:
        v = s.value
        value = f"{v.k} of {v.n}" if isinstance(v, Count) else v
        print(f"{s.round:<6} {s.side:<10} {value}")
    print(f"{doc.row}: {result_text(doc)}: {doc.verdict}")
    print(f"wrote {path}")


def _pr_text(args: argparse.Namespace) -> int:
    """Print the Markdown block that a PR description pastes as its B8 evidence, one
    table row per document. Raises Usage for a file that is not a document, and for
    documents of different PRISM builds."""
    docs = []
    for name in args.docs:
        try:
            docs.append(XcheckDocument.model_validate_json(Path(name).read_bytes()))
        except OSError as err:
            raise Usage(f"{name}: cannot read: {err.strerror}") from err
        except ValidationError as err:
            first = err.errors()[0]
            loc = ".".join(map(str, first["loc"]))
            raise Usage(f"{name}: {loc + ': ' if loc else ''}{first['msg']}") from err
    builds = sorted({d.source_digest for d in docs if d.source_digest})
    if len(builds) > 1:
        raise Usage(
            f"documents come from builds {' and '.join(builds)}; "
            "run each case on the PR head"
        )
    fs = sorted(
        {d.fs_type for d in docs if d.mode == "compare" and d.verdict != "not_run"}
    )
    print("### B8\n")
    print(
        "Independent cross-checks (tools/xcheck, provisional bands), "
        f"PRISM build {builds[0] if builds else 'unknown'}:\n"
    )
    print("| case | fs | mode | reference | verdict | result |")
    print("| --- | --- | --- | --- | --- | --- |")
    for d in docs:
        t = d.tool
        version = display_version(t.version)
        reference = f"{t.name} {version} ({t.license}, {t.origin or 'missing'})"
        result = result_text(d) + mode_note(d.mode, d.verdict)
        cells = (d.case, d.fs_type, d.mode, reference, d.verdict, result)
        print(f"| {' | '.join(cells)} |")
    print(
        f"\nFilesystems with a judged compare document: {', '.join(fs) or 'none'}. "
        f"Documents: {', '.join(args.docs)}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
