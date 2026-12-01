# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""An oracle for `prism report --out`, stdlib only, so it shares no code with what
it checks. Each `check_*` recomputes one part of the run summary from the raw
records and compares `summary.json` against the records, and, for a section of
the evidence page, the page against `summary.json`."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from fractions import Fraction
from html import unescape
from itertools import pairwise
from pathlib import Path
from typing import Any

Doc = dict[str, Any]
Key = tuple[Any, ...]
Jobs = dict[str, tuple[str, int, frozenset[str]]]
Declared = dict[str, dict[int, Doc]]

_BADGES = {"pass": "✓ pass", "fail": "✗ fail", "inconclusive": "? inconclusive"}
_SCALES = {"MB/s": 10**6, "GB/s": 10**9, "MiB/s": 2**20, "GiB/s": 2**30}
_SCALES |= {"us": 10**3, "ms": 10**6, "s": 10**9}
_SERVER_ADDRESS_KEYS = {"addr", "clientaddr", "mountaddr", "mountport"}
_LATENCIES = ("p50_ns", "p90_ns", "p99_ns", "p999_ns", "max_ns")
_CELL_METRICS = (
    "throughput_bps",
    "ops_per_s",
    "latency_p50_ns",
    "latency_p90_ns",
    "latency_p99_ns",
    "latency_p999_ns",
)
_FLOORED = ("latency_p50_ns", "latency_p90_ns", "latency_p99_ns")
_SECOND = 10**9
_PX = 0.2


@dataclass(frozen=True)
class Run:
    """One `prism report <records> --out DIR --json [--plan PLAN]` run: the records
    as loaded JSON, DIR's `summary.json` and `index.html`, the printed report JSON,
    PLAN's `plan_jobs`, and PLAN as loaded YAML, empty without one. With `--run`
    instead of records, `runs` maps each record's `run_id` to its run name, in
    `--run` order. `declared` gives each registered scenario's
    `Params.added_at_defaults`."""

    records: list[Doc]
    summary: Doc
    page: str
    report: Doc
    declared: Declared
    jobs: Jobs = field(default_factory=dict)
    plan: Doc = field(default_factory=dict)
    runs: dict[str, str] = field(default_factory=dict)


@dataclass
class Result:
    """What one check compared: `checked` values, and a line per mismatch."""

    checked: int = 0
    mismatches: list[str] = field(default_factory=list)

    def expect(self, what: str, want: object, got: object) -> None:
        """Count one comparison, and record a mismatch when `got` is not `want`."""
        self.checked += 1
        if want != got:
            self.mismatches.append(f"{what}: expected {want!r}, found {got!r}")

    def expect_keyed(
        self, what: str, want: dict[Any, Any], got: dict[Any, Any]
    ) -> None:
        """Expect each key of either dict to hold the same value in both."""
        for k in sorted({*want, *got}, key=repr):
            self.expect(f"{what} {k}", want.get(k), got.get(k))

    def expect_near(self, what: str, want: float, got: float) -> None:
        """Count one comparison, and record a mismatch when `got` is more than
        `_PX` from `want`."""
        self.checked += 1
        if abs(want - got) > _PX:
            self.mismatches.append(f"{what}: expected {want:.1f}, found {got:.1f}")


def plan_jobs(planned: list[tuple[str, Doc]], targets: dict[str, str]) -> Jobs:
    """Return the target label, `repeat_index`, and plan job names of each job in
    `planned`, a plan job name and JobSpec document per planned cell, by `job_id`.
    Jobs that share a baseline target share its job ids, so an id can have several
    names. `targets` maps each plan target name to its path, and no two names may
    share a path."""
    names = {path: name for name, path in targets.items()}
    jobs: Jobs = {}
    for name, spec in planned:
        t = spec["target"]
        label = names[t] if isinstance(t, str) else ",".join(names[x] for x in t)
        seen = jobs.get(spec["job_id"], ("", 0, frozenset()))[2]
        jobs[spec["job_id"]] = (label, spec["repeat_index"], seen | {name})
    return jobs


def _target_label(rec: Doc, jobs: Jobs) -> str:
    """Return the target label of record `rec`: its plan job's, else
    `<fs_type>:<path_template>`."""
    if rec["job_id"] in jobs:
        return jobs[rec["job_id"]][0]
    return f"{rec['target']['fs_type']}:{rec['target']['path_template']}"


def _run_targets(
    records: list[Doc], jobs: Jobs, runs: dict[str, str]
) -> dict[str, tuple[str, str]]:
    """Return the target label of each record and what it is compared as, by
    `run_id`: without `runs` its `_target_label` and "", where every target is
    compared, else `<run> <label>` and the label, or the run name and "" when every
    run has one target."""
    if not runs:
        return {x["run_id"]: (_target_label(x, jobs), "") for x in records}
    per: dict[str, set[str]] = {}
    for x in records:
        per.setdefault(runs[x["run_id"]], set()).add(_target_label(x, jobs))
    whole = all(len(t) == 1 for t in per.values())
    out = {}
    for x in records:
        name, label = runs[x["run_id"]], _target_label(x, jobs)
        out[x["run_id"]] = (name, "") if whole else (f"{name} {label}", label)
    return out


def _lower_median(values: list[float]) -> float:
    return sorted(values)[(len(values) - 1) // 2]


def _aggregate(values: list[float | None]) -> Doc | None:
    found = [v for v in values if v is not None]
    if not found:
        return None
    return {"median": _lower_median(found), "min": min(found), "max": max(found)}


def _stopped(p: Doc) -> bool:
    """Whether record phase `p` has a stonewall that stopped a rank, because some
    rank's `duration_ns` reached `stonewall_ns` and not every rank ran out of work
    before it. Any other phase did fixed work."""
    stonewall = p["stonewall_ns"]
    return (
        stonewall is not None
        and any(r["duration_ns"] >= stonewall for r in p["per_rank"])
        and p["exhausted_ranks"] != len(p["per_rank"])
    )


_RAW_PHASES = {
    "agent.session": {"steady"},
    "swarm.board": {"visibility", "race"},
    "coord.visibility": {"visibility"},
    "coord.replace": {"replace"},
}


def _raw_caveats(r: Doc, p: Doc, scenario: str) -> list[str]:
    """Return the caveats `prism report` adds to a phase whose raw side files it
    reads: `no raw side file` when the record lists no `r<rank>-<phase>.json`."""
    if p["name"] not in _RAW_PHASES.get(scenario, set()):
        return []
    caveats = []
    names = {f["path"].rsplit("/", 1)[-1] for f in r.get("side_files") or []}
    if not any(re.fullmatch(rf"r\d+-{re.escape(p['name'])}\.json", n) for n in names):
        caveats.append("no raw side file")
    return caveats


def _caveats(p: Doc) -> list[str]:
    """Return the caveats of record phase `p`, in `evaluate`'s order."""
    checks = (
        ("degraded timing", p["timing_quality"] == "degraded"),
        ("work exhausted", _stopped(p) and (p["exhausted_ranks"] or 0) > 0),
        (
            "imbalanced",
            p["timing_quality"] == "good"
            and not _stopped(p)
            and (
                Fraction(p["concurrency_ratio"]) < Fraction(9, 10)
                or (
                    p["latency"]["method"] == "fio_histogram"
                    and Fraction(p["straggler_ratio"]) > Fraction(10, 9)
                )
            ),
        ),
        (
            "rate missed",
            (scans := p.get("scans")) is not None
            and Fraction(scans["scans_per_s"])
            < Fraction(19, 20) * Fraction(scans["scan_rate"]),
        ),
        (
            "copy not offloaded",
            (offload := p.get("copy_offload")) is not None and not offload["offloaded"],
        ),
    )
    return [reason for reason, found in checks if found]


def _time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _targets(r: Doc) -> list[list[str]]:
    """Return the `fs_type` and path template of each of the targets of `r`."""
    return [
        [t["fs_type"], t["path_template"]] for t in r.get("targets") or [r["target"]]
    ]


def _target_exports(r: Doc) -> list[str]:
    """Return the export of each of the targets of `r`: its `mount_source` from
    the first `:/` on, past the server part, else all of it."""
    sources = [t["mount_source"] for t in r.get("targets") or [r["target"]]]
    return [s[s.index(":/") + 1 :] if ":/" in s else s for s in sources]


def _selected(records: list[Doc], sources: bool) -> list[Doc]:
    """Return the records that count: per `job_id` and `_targets`, and with
    `sources` per `_target_exports` and node count, the latest `ok` one by
    `finished_at`, else the latest; every record without a `job_id`."""

    def key(r: Doc) -> Key:
        found = json.dumps(_target_exports(r)) if sources else ""
        nodes = r["ranks"]["num_nodes"] if sources else 0
        return (r["job_id"], found, nodes, *map(tuple, _targets(r)))

    latest: dict[Key, Doc] = {}
    for r in sorted(
        records, key=lambda r: (r["status"] == "ok", _time(r["finished_at"]))
    ):
        latest[key(r)] = r
    return [r for r in records if r["job_id"] is None or latest[key(r)] is r]


def _chosen(records: list[Doc], runs: dict[str, str], sources: bool) -> list[Doc]:
    """Return the `_selected` records of each run of `runs`, or of all records
    without runs, per export and node count with `sources`."""
    groups: dict[str, list[Doc]] = {}
    for r in records:
        groups.setdefault(runs.get(r["run_id"], ""), []).append(r)
    return [r for group in groups.values() for r in _selected(group, sources)]


def _text(v: Any) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return ",".join(map(_text, v))
    return json.dumps(v, sort_keys=True)


def _differing(docs: list[Doc]) -> list[str]:
    """Return, sorted, the keys whose values differ between `docs`."""
    keys = {k for d in docs for k in d}
    values = (({json.dumps(d.get(k), sort_keys=True) for d in docs}, k) for k in keys)
    return sorted(k for found, k in values if len(found) > 1)


def _keyed_params(r: Doc, declared: Declared) -> Doc:
    """Return the params that `summary.json` keys record `r` on: under them, the
    params that `declared` lists for its scenario at its `scenario_version`."""
    params: Doc = r["params"]
    version = r.get("scenario_version")
    if version is None:
        return params
    return declared.get(r["scenario"], {}).get(version, {}) | params


def _hashed_params(r: Doc, declared: Declared) -> Doc:
    """Return the params that `summary.json` hashes into the cell of record `r`:
    its params without each one whose JSON equals the default that `declared`
    lists for its scenario at its `scenario_version`."""
    params: Doc = r["params"]
    version = r.get("scenario_version")
    if version is None:
        return params
    return _without(params, declared.get(r["scenario"], {}).get(version, {}))


def _without(params: Doc, listed: Doc) -> Doc:
    """Return `params` without each one whose JSON equals its entry in `listed`."""
    return {
        k: v
        for k, v in params.items()
        if k not in listed
        or json.dumps(v, sort_keys=True) != json.dumps(listed[k], sort_keys=True)
    }


def _neighbor_params(r: Doc, declared: Declared) -> Doc:
    """Return the params of the neighbor of record `r` without each one whose JSON
    equals the default that `declared` lists for its scenario at its
    `neighbor_version`. `summary.json` also drops a param set to its default at
    the scenario's current version. `declared` holds neither that version nor
    those defaults, so this keeps such a param."""
    nb, version = r["neighbor"], r.get("neighbor_version")
    params: Doc = nb["params"]
    if version is None:
        return params
    return _without(params, declared.get(nb["scenario"], {}).get(version, {}))


def _varying(records: list[Doc], declared: Declared) -> dict[str, list[str]]:
    """Return, per scenario, the `_keyed_params` keys whose values differ between
    records."""
    docs: dict[str, list[Doc]] = {}
    for r in records:
        docs.setdefault(r["scenario"], []).append(_keyed_params(r, declared))
    return {s: _differing(ds) for s, ds in docs.items()}


def _cell_hash(
    r: Doc,
    declared: Declared,
    bench: bool = False,
    run: str | None = None,
    sources: bool = True,
) -> str:
    """Return the cell of record `r` on its `_targets`, as `summary.json` keys it,
    or with `bench` the benchmark that two targets share, whose targets are blank.
    With `sources` and without `bench`, it keys on each target's export, as
    `summary.json` does without a plan.
    The params count as `_hashed_params`, the neighbor with its
    `_neighbor_params` and a null `qos_cap_bps`.
    Without `bench` it keys on the node count, a `scenario_version` adds itself
    and the neighbor's, and `run` adds the run name."""
    neighbor = r["neighbor"]
    if neighbor is not None:
        neighbor = neighbor | {
            "params": _neighbor_params(r, declared),
            "qos_cap_bps": None,
        }
    targets = [["", ""] if bench else t for t in _targets(r)]
    params = _hashed_params(r, declared)
    key = [r["scenario"], params, targets, r["ranks"]["world_size"], neighbor]
    if sources and not bench:
        key.append(_target_exports(r))
    if not bench:
        key.append(r["ranks"]["num_nodes"])
    if r.get("scenario_version") is not None:
        key.append(
            {"scenario": r["scenario_version"], "neighbor": r.get("neighbor_version")}
        )
    if run is not None:
        key.append({"run": run})
    text = json.dumps(key, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _phases(
    records: list[Doc],
    jobs: Jobs,
    declared: Declared,
    runs: dict[str, str] | None = None,
) -> list[Doc]:
    """Return one row per measured phase and direction of each selected `ok`
    record, keyed and labeled as `summary.json` documents them, with `runs`
    selected and keyed within its run. A record of a plan job in `jobs` takes the
    job's repeat, any other its rank by start among its cell's selected records.
    A label that records on several node counts share gains `nodes=<num_nodes>`."""
    varying, seen, rows = _varying(records, declared), dict[str, int](), list[Doc]()
    runs = runs or {}
    targets = _run_targets(records, jobs, runs)

    def benchmark(r: Doc) -> list[str]:
        params = _keyed_params(r, declared)
        words = [r["scenario"]]
        words += [
            f"{k}={_text(params[k])}" for k in varying[r["scenario"]] if k in params
        ]
        return [*words, f"ranks={r['ranks']['world_size']}"]

    nodes: dict[tuple[str, ...], set[int]] = {}
    for r in records:
        shared = (*benchmark(r), targets[r["run_id"]][0])
        nodes.setdefault(shared, set()).add(r["ranks"]["num_nodes"])
    for r in sorted(
        _chosen(records, runs, not jobs),
        key=lambda r: (_time(r["started_at"]), r["run_id"]),
    ):
        ranks = r["ranks"]["world_size"]
        job = jobs.get(r["job_id"])
        cell = _cell_hash(r, declared, run=runs.get(r["run_id"]), sources=not jobs)
        repeat = job[1] if job else seen.get(cell, 0)
        seen[cell] = seen.get(cell, 0) + 1
        if r["status"] != "ok":
            continue
        words = benchmark(r)
        shared = (*words, targets[r["run_id"]][0])
        split = len(nodes[shared]) > 1
        label_words = words + ([f"nodes={r['ranks']['num_nodes']}"] if split else [])
        for p in (p for p in r["phases"] if p["kind"] == "measured"):
            roles = (w for w in (p["role"], p["pass"]) if w)
            label = " ".join([*label_words, p["name"], *roles])
            neighbor = p["role"] == "neighbor"
            scenario = r["neighbor"]["scenario"] if neighbor else r["scenario"]
            world = ranks if p["role"] is None else p["world_size"]
            agents = None
            if scenario == "agent.session":
                params = _neighbor_params(r, declared) if neighbor else r["params"]
                agents = world * params.get("agents_per_rank", 1)
            for d, src in [("all", p), *sorted((p["directions"] or {}).items())]:
                rows.append(
                    {
                        "run_id": r["run_id"],
                        "record": r,
                        "cell": cell,
                        "benchmark": " ".join(words),
                        "world_size": world,
                        "agents": agents,
                        "phase": p["name"],
                        "role": p["role"],
                        "pass": p["pass"],
                        "sweep_nodes": p["sweep_nodes"],
                        "direction": d,
                        "repeat": repeat,
                        "scenario": scenario,
                        "target_label": targets[r["run_id"]][0],
                        "label": label if d == "all" else f"{label} {d}",
                        "caveats": _caveats(p) + _raw_caveats(r, p, scenario),
                        "record_phase": p,
                        "bytes": src["bytes"],
                        "ops": src["ops"],
                        "throughput_bps": src["throughput_bps"],
                        "ops_per_s": src["ops_per_s"],
                        **{f"latency_{n}": src["latency"][n] for n in _LATENCIES},
                    }
                )
    return rows


_MD_PROBES = (
    "stat",
    "lookup",
    "readdir",
    "setattr",
    "create",
    "rename",
    "unlink",
    "mkdir",
    "rmdir",
)
_OP_PROBES = ("read", "append", "edit", "grep")


def _rate_kind(scenario: str, phase: str) -> str:
    if scenario.startswith("data.") or scenario == "fio.job":
        return "iops"
    if scenario.startswith("metadata."):
        return "md_ops"
    if scenario != "agent.session":
        return "ops"
    probe = phase.removeprefix("op-") if phase.startswith("op-") else ""
    if probe in _MD_PROBES:
        return "md_ops"
    return "ops" if probe in _OP_PROBES else "steps"


def _cells(rows: list[Doc]) -> dict[Key, Doc]:
    """Return the repeats of each cell, phase, role, pass, and direction of
    `_phases` rows, leaving out sweep sub-phases, with each metric aggregated."""
    groups: dict[Key, list[Doc]] = {}
    for p in rows:
        if p["sweep_nodes"] is None:
            groups.setdefault(_cell_key(p), []).append(p)
    return {
        key: {
            k: ps[0][k]
            for k in ("label", "target_label", "scenario", "world_size", "agents")
        }
        | {
            m: None
            if m in _FLOORED and any(p[m] is None for p in ps)
            else _aggregate([p[m] for p in ps])
            for m in _CELL_METRICS
        }
        | {
            "rate_kind": _rate_kind(ps[0]["scenario"], ps[0]["phase"]),
            "rate_metric": _judging_rate(
                ps[0]["scenario"],
                sum(p["bytes"] for p in ps),
                sum(p["ops"] for p in ps),
            ),
            "repeats": len(ps),
            "caveats": sorted({c for p in ps for c in p["caveats"]}),
        }
        for key, ps in groups.items()
    }


def _cell_key(c: Doc) -> Key:
    return (c["cell"], c["phase"], c["role"], c["pass"], c["direction"])


def _phase_key(p: Doc) -> Key:
    sweep = json.dumps(p["sweep_nodes"])
    return (p["run_id"], p["phase"], p["role"], p["pass"], sweep, p["direction"])


def _page_row(c: Doc) -> str:
    """Return the label C4 to C7 give cell `c` of `summary.json`."""
    words = [c["cell_label"].removesuffix(f" {c['target_label']}"), c["phase"]]
    words += [w for w in (c["role"], c["pass"]) if w]
    return " ".join(words + ([c["direction"]] if c["direction"] != "all" else []))


def _section(r: Result, run: Run, title: str, drawn: bool) -> str:
    """Expect section `title` drawn exactly when `drawn`, and return its body."""
    found = re.findall(
        r'<section id="[^"]+"><h2>(.*?)</h2>(.*?)</section>', run.page, re.DOTALL
    )
    body = {unescape(t): b for t, b in found}.get(title)
    r.expect(f"{title} drawn", drawn, body is not None)
    return body or ""


def _find(pattern: str, html: str) -> str | None:
    found = re.search(pattern, html, re.DOTALL)
    return None if found is None else unescape(found.group(1))


def _tables(html: str) -> list[list[list[str]]]:
    """Return the text of each body row of each table in `html`."""
    out = []
    for body in re.findall(r"<tbody>(.*?)</tbody>", html, re.DOTALL):
        rows = re.findall(r"<tr>(.*?)</tr>", body, re.DOTALL)
        cells = (re.findall(r"<td[^>]*>(.*?)</td>", tr, re.DOTALL) for tr in rows)
        out.append([[unescape(re.sub(r"<[^>]+>", "", td)) for td in t] for t in cells])
    return out


def _table_rows(html: str) -> list[list[str]]:
    """Return the text of each body row of the first table in `html`."""
    return (_tables(html) or [[]])[0]


def _ops(v: float, unit: str) -> str:
    """One decimal, or two significant digits for a rate between 0 and 1."""
    return f"{Decimal(f'{v:#.2g}'):f} {unit}" if 0 < v < 1 else f"{v:.1f} {unit}"


def _names(labels: list[str]) -> dict[str, str]:
    """The name a chart prints for each target label: itself up to 24 characters,
    else `fs_type:…/` and the fewest trailing path parts that keep all distinct,
    each entry of a target list on its own."""

    def short(label: str, k: int) -> str:
        if len(label) <= 24 or "/" not in label:
            return label
        head, _, path = label.partition(":") if ":" in label else ("", "", label)
        tail = "/".join(path.rstrip("/").split("/")[-k:])
        return f"{head}:…/{tail}" if head else f"…/{tail}"

    found = sorted(set(labels))
    for k in range(1, 1 + max((x.count("/") for x in found), default=0)):
        names = {x: ",".join(short(y, k) for y in x.split(",")) for x in found}
        if len(set(names.values())) == len(found):
            return names
    return {x: x for x in found}


_TICK_UNITS = {"B/s": 1.0, "kB/s": 1e3, "MB/s": 1e6, "GB/s": 1e9, "TB/s": 1e12}
_TICK_UNITS |= {"ns": 1.0, "µs": 1e3, "ms": 1e6, "s": 1e9}
_TICK_UNITS |= {
    "B": 1.0,
    "KiB": 2.0**10,
    "MiB": 2.0**20,
    "GiB": 2.0**30,
    "TiB": 2.0**40,
}


def _criterion_number(v: float, unit: str) -> str:
    """A value in criterion unit `unit` as the pages print it: ops/s whole with
    digit groups from 100, a ratio with two decimals and an `x`, and a byte rate
    with two decimals."""
    if unit == "ops/s":
        return f"{v:,.0f} {unit}" if v >= 100 else _ops(v, unit)
    if unit == "ratio":
        return f"{v:.2f}x"
    return f"{v:.2f} {unit}"


def _criterion_row(c: Doc, scenario: str, targets: bool) -> list[str]:
    """The page row of criterion result `c` of a job of `scenario`: the benchmark,
    the job, its target and baseline when `targets`, the phase and metric, the
    cell as the ledger labels it, its params by name and then ranks, the
    aggregate, the observed value, the op, and the bound in the criterion's
    unit, the verdict badge, and the reason."""
    observed = value = "-"
    if c["unit"] is not None:
        if c["observed"] is not None:
            v = c["observed"] / _SCALES.get(c["unit"], 1)
            observed = _criterion_number(v, c["unit"])
        value = _criterion_number(c["value"], c["unit"])
    keys = sorted(c["cell"], key=lambda k: (k == "ranks", k))
    cell = " ".join(f"{k}={_text(c['cell'][k])}" for k in keys) or "-"
    target = _text(c["target"])
    if c["baseline_target"] is not None:
        target += f" / {c['baseline_target']}"
    phase = " ".join(w for w in (c["phase"], c["metric"]) if w)
    head = [scenario, c["job"], *([target] if targets else []), phase, cell]
    head += [c["aggregate"] or "-", observed, c["op"] or "-", value]
    return [*head, _BADGES[c["verdict"]], c["reason"] or "-"]


def check_c02_criteria_rows(run: Run) -> Result:
    """C2: one row per criterion and matrix cell, equal to `.criteria[]` of the
    `--plan --json` report but for the job's `scenario` and `target_label`,
    naming the job's scenario from the plan, and its target when the rows name
    two or more plan targets, a baseline included,
    with `observed` and `value` in the criterion's unit."""
    r, criteria = Result(), run.summary["criteria"]
    r.expect_keyed(
        "summary criterion",
        dict(enumerate(run.report["criteria"])),
        {
            i: {k: v for k, v in c.items() if k not in ("scenario", "target_label")}
            for i, c in enumerate(criteria)
        },
    )
    body = _section(r, run, "Plan criteria", bool(criteria))
    scenarios = {j["name"]: j["scenario"] for j in run.plan.get("jobs", [])}
    names = {t for c in criteria for t in _text(c["target"]).split(",")}
    targets = len(names | {c["baseline_target"] for c in criteria} - {None}) >= 2
    want = {
        i: _criterion_row(c, scenarios[c["job"]], targets)
        for i, c in enumerate(criteria)
    }
    r.expect_keyed("page criterion", want, dict(enumerate(_table_rows(body))))
    return r


_GATES = (
    ("execution", "records finished ok", "fail", "record", "failed or skipped"),
    (
        "execution",
        "records in cells with final findings",
        "fail",
        "record",
        "in cells left without final findings",
    ),
    (
        "execution",
        "records hold no kept defect",
        "fail",
        "record",
        "with a kept defect",
    ),
    (
        "execution",
        "plan jobs have an ok record",
        "fail",
        "plan job",
        "with no ok record",
    ),
    (
        "execution",
        "ops finished without errors",
        "warn",
        "phase",
        "with ops that raised",
    ),
    ("execution", "POSIX checks finished in time", "warn", "check", "timed out"),
    ("measurement", "timing good", "warn", "phase", "degraded"),
    ("measurement", "ranks kept pace", "warn", "phase", "imbalanced"),
    (
        "measurement",
        "ranks kept working to the stonewall",
        "warn",
        "phase",
        "ran out of work",
    ),
    (
        "measurement",
        "client idle before each job",
        "warn",
        "record",
        "saw another process",
    ),
    ("measurement", "backend saw every byte", "fail", "phase", "over-reported"),
    ("qualification", "at least 3 repeats", "warn", "cell", "with fewer repeats"),
    (
        "qualification",
        "POSIX promises held",
        "fail",
        "promised check",
        "violated or timed out",
    ),
    (
        "qualification",
        "comparisons differ only in target",
        "warn",
        "comparison",
        "confounded",
    ),
    (
        "qualification",
        "plan criteria pass",
        "fail",
        "criterion cell",
        "failed or inconclusive",
    ),
)
_FACTS = ("cpu_model", "cpus", "kernel")
_INCOMPLETE = "node_facts incomplete"


def _gate_counts(run: Run) -> list[tuple[int, int]]:
    """Return the passed and total count of each gate of `_GATES`, recomputed from
    the records, the plan's jobs, the report's criteria, and `_comparisons`."""
    picked = _selected(run.records, not run.jobs)
    ok = [x for x in picked if x["status"] == "ok"]

    def cell(x: Doc) -> str:
        return _cell_hash(
            x, run.declared, run=run.runs.get(x["run_id"]), sources=not run.jobs
        )

    kept = {
        cell(x)
        for x in run.records
        if (x.get("error") or {}).get("kind") == "verify_mismatch"
        or any(c["promised"] and c["violations"] for c in x["semantics"])
    }
    left = {cell(x) for x in run.records if x.get("findings_complete") is False} - kept
    rows = _phases(run.records, run.jobs, run.declared)
    phases = [p for p in rows if p["direction"] == "all"]
    stonewall = [p for p in phases if _stopped(p["record_phase"])]
    fixed = [
        p
        for p in phases
        if p["record_phase"]["timing_quality"] == "good"
        and not _stopped(p["record_phase"])
    ]
    idle = [x["client_idle"] for x in ok if x.get("client_idle") is not None]
    judged = [_over_report(p["record"], p["record_phase"]) for p in phases]
    cells = [c for k, c in _cells(rows).items() if k[4] == "all"]
    statused = [(x["status"], _check(c)) for x in run.records for c in x["semantics"]]
    checks = [c for _, c in statused]
    promised = [
        c
        for status, c in statused
        if c["promised"]
        and (c["checked"] or c["violations"] or c["timed_out"])
        and (status == "ok" or c["violations"] or c["timed_out"])
    ]
    options = {k for x in run.records for k in x["target"]["mount_options"]}
    nodes = {
        p["cell"]: p["record"]["ranks"]["num_nodes"]
        for p in _phases(run.records, run.jobs, run.declared, run.runs)
    }
    accepted = [
        all(
            c == "fs_type"
            or (c in options and c not in _SERVER_ADDRESS_KEYS)
            or (c == "ranks.nodes" and nodes[row[14]] == nodes[row[15]])
            for c in row[11]
        )
        for key, row in _comparisons(run).items()
        if key[4] == row[13]
    ]
    criteria = [c for c in run.report.get("criteria") or [] if c["metric"] != "records"]
    passed_ids = {x["job_id"] for x in run.records if x["status"] == "ok"}
    listed = [(i, len(names)) for i, (_, _, names) in run.jobs.items()]
    return [
        (len(ok), len(picked)),
        (sum(cell(x) not in left for x in picked), len(picked)),
        (sum(cell(x) not in kept for x in picked), len(picked)),
        (sum(n for i, n in listed if i in passed_ids), sum(n for _, n in listed)),
        (sum(not p["record_phase"].get("errno_counts") for p in phases), len(phases)),
        (sum(not c["timed_out"] for c in checks), len(checks)),
        (
            sum(p["record_phase"]["timing_quality"] == "good" for p in phases),
            len(phases),
        ),
        (sum("imbalanced" not in p["caveats"] for p in fixed), len(fixed)),
        (sum("work exhausted" not in p["caveats"] for p in stonewall), len(stonewall)),
        (sum(idle), len(idle)),
        (judged.count(False), len([j for j in judged if j is not None])),
        (sum(c["repeats"] >= 3 for c in cells), len(cells)),
        (sum(not (c["violations"] or c["timed_out"]) for c in promised), len(promised)),
        (sum(accepted), len(accepted)),
        (sum(c["verdict"] == "pass" for c in criteria), len(criteria)),
    ]


def check_decision_gates(run: Run) -> Result:
    """The decision section: each gate's state and count recomputed from the
    records, its unit, the classification, and on the page the stamp and each
    gate's badge and count with its unit. Without a verdict and with campaign rows
    the plan criteria gate is recomputed from the report's campaigns, else from its
    criteria."""
    r, s = Result(), run.summary
    criteria = run.report.get("criteria") or []
    campaigns = run.report.get("campaigns") or []
    worst = "fail" if any(c["verdict"] == "fail" for c in criteria) else "warn"
    built = sum(
        c["metric"] in ("semantics", "verify") and c["verdict"] != "pass"
        for c in criteria
    )
    want = {}
    for (tier, gate, miss, unit, words), (passed, total) in zip(
        _GATES, _gate_counts(run)
    ):
        if gate == "plan criteria pass":
            if run.report["verdict"] is None and campaigns:
                passed = sum(c["verdict"] == "pass" for c in campaigns)
                total = len(campaigns)
                unit = "campaign"
                miss = (
                    "fail" if any(c["verdict"] == "fail" for c in campaigns) else "warn"
                )
                words = "failed or inconclusive on its own plan"
            else:
                miss = worst
                if built and built == total - passed:
                    words = f"built-in check{'s' if built > 1 else ''} {words}"
                elif built:
                    words = f"{words}, {built} of them built-in"
        state = "n/a" if not total else "ok" if passed == total else miss
        detail = f"{total - passed} {words}" if passed < total else ""
        want[gate] = (tier, state, passed, total, unit, detail)
    got = {
        g["gate"]: (
            g["tier"],
            g["state"],
            g["passed"],
            g["total"],
            g["unit"],
            g["detail"],
        )
        for g in s["gates"]
    }
    r.expect_keyed("summary gate", want, got)
    cells = [c for c in s["cells"]]
    if s["verdict"] is not None:
        kind = f"qualification {s['verdict']}"
    elif not cells or any(
        v[0] == "execution" and v[1] == "fail" for v in want.values()
    ):
        kind = "incomplete"
    elif all(c["repeats"] >= 3 for c in cells):
        kind = "repeatable"
    else:
        kind = "first pass"
    r.expect("summary classification", kind, s["classification"])
    head = _find(r'<section id="decision">(.*?)</section>', run.page) or ""
    r.expect(
        "page stamp",
        kind,
        _find(r'<div class="stamp \w+"><small>[^<]*</small><b>([^<]*)</b>', head),
    )
    drawn = re.findall(
        r'<span class="badge \w+">\S+ (\w+)</span><span>([^<]*)<small>([^<]*)</small>',
        head,
    )
    found = {unescape(g): (st, unescape(n)) for st, g, n in drawn}
    for line in re.findall(r"Nothing to judge: ([^<]*)\.</p>", head):
        found |= {g: ("n/a", "") for g in unescape(line).split(", ")}
    page = {
        gate: (
            state,
            ""
            if state == "n/a"
            else f"{passed:,} of {total:,} {unit}{'' if total == 1 else 's'}"
            + (f", {detail}" if detail else ""),
        )
        for gate, (_, state, passed, total, unit, detail) in want.items()
    }
    r.expect_keyed("page gate", page, found)
    return r


_FLOORS = {"p1": (0.01, 100), "p10": (0.1, 10), "p50": (0.5, 2)}
_FLOORS |= {"p90": (0.9, 10), "p99": (0.99, 100), "p99.9": (0.999, 1000)}


def _stats_of(values: list[float]) -> dict[str, float]:
    """The min, the nearest-rank percentiles with enough samples, the max, and the
    mean of `values`."""
    ranked, n = sorted(values), len(values)
    found = {"min": ranked[0]}
    found |= {
        k: ranked[math.ceil(round(q * n, 9)) - 1]
        for k, (q, floor) in _FLOORS.items()
        if n >= floor
    }
    return found | {"max": ranked[-1], "mean": statistics.fmean(ranked)}


def _record_metrics(run: Run) -> dict[Key, tuple[float, str, int]]:
    """Recompute `metrics` from the records: per phase and direction its latency,
    then the bytes of each full second when its median op, or its one op, takes at
    most 1 s, then each rank's rate in each rate the scenario reports, over the
    ranks that have it."""
    out: dict[Key, tuple[float, str, int]] = {}
    for row in _phases(run.records, run.jobs, run.declared):
        p, d = row["record_phase"], row["direction"]
        head = (
            row["run_id"],
            row["phase"],
            row["role"],
            row["pass"],
            json.dumps(row["sweep_nodes"]),
            d,
        )
        lat = p["latency"] if d == "all" else p["directions"][d]["latency"]
        names = {"min_ns": "min", "p50_ns": "p50", "p90_ns": "p90", "p99_ns": "p99"}
        names |= {"p999_ns": "p99.9", "max_ns": "max", "mean_ns": "mean"}
        for field_, stat in names.items():
            if lat.get(field_) is not None:
                out[head + ("latency", stat)] = (lat[field_], "ns", lat["n"])
        if d != "all":
            continue
        seconds = p["bytes_per_s"][: p["wall_ns"] // _SECOND]
        op = p["latency"]["p50_ns"]
        op = p["latency"]["max_ns"] if op is None else op
        if p["bytes"] and seconds and op is not None and op <= _SECOND:
            for stat, v in _stats_of(seconds).items():
                out[head + ("rate_per_second", stat)] = (v, "B/s", len(seconds))
        for metric in _rates_of(row["scenario"]):
            field_ = "bytes" if metric == "throughput_bps" else "ops"
            rates = [
                x[field_] * _SECOND / x["duration_ns"]
                for x in p["per_rank"]
                if x[field_] and x["duration_ns"]
            ]
            family, unit = _RANK_FAMILY[metric]
            for stat, v in (_stats_of(rates) if rates else {}).items():
                out[head + (family, stat)] = (v, unit, len(rates))
    return out


_RANK_FAMILY = {
    "throughput_bps": ("rate_per_rank", "B/s"),
    "ops_per_s": ("ops_per_rank", "ops/s"),
}


def check_metrics(run: Run) -> Result:
    """The long-form `metrics` table: every row recomputed from the records, value,
    unit, and sample count."""
    r = Result()
    got = {
        (
            m["run_id"],
            m["phase"],
            m["role"],
            m["pass"],
            json.dumps(m["sweep_nodes"]),
            m["direction"],
            m["family"],
            m["statistic"],
        ): (m["value"], m["unit"], m["n"])
        for m in run.summary["metrics"]
    }
    want = _record_metrics(run)
    for k in sorted({*want, *got}, key=repr):
        w, g = want.get(k), got.get(k)
        r.checked += 1
        same = (
            w is not None
            and g is not None
            and w[1:] == g[1:]
            and math.isclose(w[0], g[0], rel_tol=1e-9)
        )
        if not same:
            r.mismatches.append(f"summary metric {k}: expected {w!r}, found {g!r}")
    return r


def check_workloads(run: Run) -> Result:
    """Every cell's aggregates, rate metric, repeats, and caveats against the
    records."""
    r = Result()
    fields = ("target_label", *_CELL_METRICS, "rate_metric", "repeats", "caveats")
    want = {
        k: [c["label"], *(c[f] for f in fields)]
        for k, c in _cells(_phases(run.records, run.jobs, run.declared)).items()
    }
    mine = {_cell_key(c): c for c in run.summary["cells"]}
    r.expect_keyed(
        "summary cell",
        want,
        {k: [_page_row(c), *(c[f] for f in fields)] for k, c in mine.items()},
    )
    return r


def _ledger(page: str) -> dict[str, tuple[str, str, str, str | None]]:
    """Return each ledger row by run id: its status, target, scale, and the error
    kind it prints, None for a record that did not fail or skip."""
    rows = re.findall(
        r'<tr class="run" data-status="(\w+)"[^>]*><td>.*?</td>'
        r'<td>[^<]*<br><small>(?:<a href="[^"]*">)?([^<]*)(?:</a>)?</small>'
        r"(?:<br><small>[^<]*</small>)?</td><td>([^<]*)</td>"
        r"<td>([^<]*)</td><td>[^<]*</td><td>[^<]*</td><td>[^<]*</td>"
        r'<td>(?:<span class="err">([\w]+): )?',
        page,
    )
    return {
        unescape(run_id): (status, unescape(target), scale, kind or None)
        for status, run_id, target, scale, kind in rows
    }


def check_ledger(run: Run) -> Result:
    """The evidence ledger: one row per record, with its status, `superseded` for
    a record that does not count, its target, its placement, and the
    error kind of a run that did not finish `ok`."""
    r = Result()
    picked = {id(x) for x in _selected(run.records, not run.jobs)}
    names = _names([_target_label(x, run.jobs) for x in run.records])
    want = {}
    for x in run.records:
        status = x["status"] if id(x) in picked else "superseded"
        kind = (x["error"] or {}).get("kind") if x["status"] != "ok" else None
        ranks = x["ranks"]
        nodes, total = ranks["num_nodes"], ranks["world_size"]
        node_text = f"{nodes:,} node{'' if nodes == 1 else 's'}"
        if nodes > 0 and total % nodes == 0:
            per_node = total // nodes
            unit = "rank" if per_node == 1 else "ranks"
            placement = f"{node_text} × {per_node:,} {unit}/node ({total:,} total)"
        else:
            placement = f"{node_text}, {total:,} rank{'' if total == 1 else 's'}"
        want[x["run_id"]] = (
            status,
            names[_target_label(x, run.jobs)],
            placement,
            kind,
        )
    _section(r, run, "Evidence ledger", bool(run.records))
    r.expect_keyed("page ledger row", want, _ledger(run.page))
    return r


def check_c07_per_second(run: Run) -> Result:
    """C7: for each phase, its repeat, the full seconds of its record, and its
    steady and peak rates, recomputed from `bytes_per_s`."""
    r, s = Result(), run.summary
    seconds: dict[Key, list[int]] = {}
    for b in s["seconds"]:
        seconds.setdefault(_phase_key(b | {"direction": "all"}), []).append(b["bytes"])
    phases = {_phase_key(p): p for p in s["phases"]}
    for p in (
        p
        for p in _phases(run.records, run.jobs, run.declared)
        if p["direction"] == "all"
    ):
        rec, at = p["record_phase"], _phase_key(p)
        phase = phases.get(at, {})
        r.expect(f"summary repeat {at}", p["repeat"], phase.get("repeat"))
        full = rec["bytes_per_s"][: rec["wall_ns"] // _SECOND]
        steady = sorted(full[-(-rec["wall_ns"] // (10 * _SECOND)) :])
        r.expect(f"summary seconds {at}", full, seconds.get(at, []))
        want = float(_lower_median(steady)) if steady else None
        r.expect(f"record steady {at}", want, rec["throughput_steady_bps"])
        want = float(max(full)) if full else None
        r.expect(f"record peak {at}", want, rec["throughput_peak_1s_bps"])
        for m in ("throughput_steady_bps", "throughput_peak_1s_bps"):
            r.expect(f"summary {m} {at}", rec[m], phase.get(m))
    return r


def _median(a: Doc | None) -> float | None:
    return None if a is None else a["median"]


def _rate_metric(cells: list[Doc]) -> str:
    """Return the rate the neighbor charts draw for `cells`, the one that judges
    them."""
    return str(cells[0]["rate_metric"])


def _labeled(run: Run) -> dict[Key, Doc]:
    """Return the `summary.json` cells by `_cell_key`, each with its page row as
    `label`, the shape `_cells` gives the cells recomputed from the records."""
    return {_cell_key(c): c | {"label": _page_row(c)} for c in run.summary["cells"]}


def _points(groups: dict[Any, list[Doc]], at: Callable[[Doc], Any]) -> dict[Key, Any]:
    """Return the rate metric, median rate, and median p99 of each cell of
    `groups`, keyed by its group and `at`."""
    out = {}
    for g, cells in groups.items():
        m = _rate_metric(cells)
        for c in cells:
            out[(g, at(c))] = (m, _median(c[m]), _median(c["latency_p99_ns"]))
    return out


_BADGE = re.compile(r'<span class="badge (\w+)" title="([^"]*)">([^<]*)</span>([^<]*)')


def _badges(html: str) -> dict[tuple[str, str, str], str]:
    """Return each titled badge's class by its title, words, and count."""
    return {
        (unescape(t), unescape(w), unescape(n.strip())): c
        for c, t, w, n in _BADGE.findall(html)
    }


def _node_rates(p: Doc) -> dict[int, float]:
    """Return each node's rate in record phase `p`: its ranks' bytes, or ops when
    the phase moved none, over their largest duration."""
    groups: dict[int, list[Doc]] = {}
    for rank in p["per_rank"]:
        groups.setdefault(rank["node"], []).append(rank)
    return {
        node: sum(x["bytes"] if p["bytes"] else x["ops"] for x in g)
        * 10**9
        / max(x["duration_ns"] for x in g)
        for node, g in sorted(groups.items())
    }


def _node_rows(rows: list[Doc]) -> dict[Key, list[Any]]:
    """Return C9's node rows of the `all` rows of `_phases`, keyed as `_part_key`:
    host label, rate, `vs_median`, `below_ratio`, `sweep`, and bytes. The median is
    `statistics.median` over the phase's nodes, the sub-phases of a sweep pooled."""
    by_run: dict[str, list[Doc]] = {}
    for p in (p for p in rows if p["direction"] == "all"):
        by_run.setdefault(p["run_id"], []).append(p)
    out = {}
    for ps in by_run.values():
        hosts = dict(enumerate(ps[0]["record"]["ranks"].get("node_hosts", [])))
        shared = {h for h in hosts.values() if list(hosts.values()).count(h) > 1}
        rates = [_node_rates(p["record_phase"]) for p in ps]
        pools: dict[str, list[float]] = {}
        for p, by_node in zip(ps, rates):
            if p["sweep_nodes"] is not None:
                pools.setdefault(p["phase"], []).extend(by_node.values())
        for p, by_node in zip(ps, rates):
            sweep = p["sweep_nodes"] is not None
            median = statistics.median(pools[p["phase"]] if sweep else by_node.values())
            for node, rate in by_node.items():
                host = hosts.get(node)
                label = f"{host} node{node}" if host in shared else host
                moved = sum(
                    x["bytes"]
                    for x in p["record_phase"]["per_rank"]
                    if x["node"] == node
                )
                out[_part_key(p, node)] = [
                    label or f"node {node}",
                    rate,
                    rate / median if median else None,
                    rate < median * Fraction(4, 5),
                    sweep,
                    moved,
                ]
    return out


def _part_key(p: Doc, n: int) -> Key:
    """Return the key of node or rank `n` of the phase of row `p`."""
    return (*_phase_key(p | {"direction": "all"})[:5], n)


def check_c09_node_heatmap(run: Run) -> Result:
    """C9: each node's rate recomputed from `per_rank`, its `vs_median` and
    `below_ratio`, and the report's `slow_nodes`, the sweep nodes below 4/5 of
    the median."""
    r, s = Result(), run.summary
    fields = ("label", "rate", "vs_median", "below_ratio", "sweep", "bytes")
    r.expect_keyed(
        "summary node",
        _node_rows(_phases(run.records, run.jobs, run.declared)),
        {_part_key(n, n["node"]): [n[f] for f in fields] for n in s["nodes"]},
    )
    runs = {row["run_id"]: row for row in s["runs"]}
    slow = [n for n in s["nodes"] if n["sweep"] and n["below_ratio"]]
    r.expect(
        "summary slow nodes",
        sorted((m["job_id"], m["phase"], m["node"]) for m in run.report["slow_nodes"]),
        sorted((runs[n["run_id"]]["job_id"], n["phase"], n["node"]) for n in slow),
    )
    return r


def _load_ratios(p: Doc) -> list[float]:
    """Return each rank's load in record phase `p`, 1.0 for a rank with no ops: in
    a fio phase the median rate, counted from the fastest, of the ranks with ops and
    bytes over its rate, 1.0 for a rank with no bytes too, else its duration over
    the lower median duration of the ranks with ops, or in a `_stopped` phase the
    lower median ops of the ranks with ops over its ops."""
    if p["latency"]["method"] == "fio_histogram":
        moved = [x for x in p["per_rank"] if x["ops"] and x["bytes"]]
        rates = sorted(
            (Fraction(x["bytes"], x["duration_ns"]) for x in moved), reverse=True
        )
        top = rates[(len(rates) - 1) // 2] if rates else Fraction(1)
        return [
            float(top * x["duration_ns"] / x["bytes"]) if x in moved else 1.0
            for x in p["per_rank"]
        ]
    working = [x for x in p["per_rank"] if x["ops"]]
    if not _stopped(p):
        typical = _lower_median([x["duration_ns"] for x in working] or [1])
        return [x["duration_ns"] / typical if x["ops"] else 1.0 for x in p["per_rank"]]
    typical = _lower_median([x["ops"] for x in working] or [1])
    return [typical / x["ops"] if x["ops"] else 1.0 for x in p["per_rank"]]


def check_c10_rank_load(run: Run) -> Result:
    """C10: each rank's `load_ratio` recomputed from `per_rank`, the largest equal
    to its phase's `straggler_ratio` unless every rank of a stonewall phase ended
    before the stonewall, which loads ranks by duration while a record written
    before the runner did so too keeps the ops ratio."""
    r, s = Result(), run.summary
    rows = [
        p
        for p in _phases(run.records, run.jobs, run.declared)
        if p["direction"] == "all"
    ]
    want = {}
    for p in rows:
        rec, ratios = p["record_phase"], _load_ratios(p["record_phase"])
        hosts = p["record"]["ranks"].get("node_hosts", [])
        if rec["stonewall_ns"] is None or _stopped(rec):
            at = f"record straggler {_phase_key(p)}"
            r.expect(at, rec["straggler_ratio"], max(ratios))
        for x, ratio in zip(rec["per_rank"], ratios):
            host = hosts[x["node"]] if x["node"] < len(hosts) else None
            cols = ("node", "duration_ns", "ops", "start_lag_ns")
            want[_part_key(p, x["rank"])] = [host, ratio, *(x[c] for c in cols)]
    got = {
        _part_key(x, x["rank"]): [x["host"], x["load_ratio"]]
        + [x[c] for c in ("node", "duration_ns", "ops", "start_lag_ns")]
        for x in s["ranks"]
    }
    r.expect_keyed("summary rank", want, got)
    return r


_TIMING_FIELDS = (
    "skew_bound_ns",
    "wall_ns",
    "start_spread_ns",
    "concurrency_ratio",
    "straggler_ratio",
)


def check_c11_timing_quality(run: Run) -> Result:
    """C11: each phase's timing fields against its record."""
    r, s = Result(), run.summary
    rows = [
        p
        for p in _phases(run.records, run.jobs, run.declared)
        if p["direction"] == "all"
    ]
    want = {_phase_key(p): [p["record_phase"][f] for f in _TIMING_FIELDS] for p in rows}
    r.expect_keyed(
        "summary phase",
        want,
        {
            _phase_key(p): [p[f] for f in _TIMING_FIELDS]
            for p in s["phases"]
            if p["direction"] == "all"
        },
    )
    return r


_PASSES = ("quiet_pre", "contended", "quiet_post")
_EFFECT = (
    "slowdown_p99",
    "throughput_retained",
    "neighbor_bps",
    "baseline_drift",
    "covered",
)


def _victims(cells: dict[Key, Doc]) -> dict[Key, list[Doc]]:
    """Return the victim cells of each neighbor cell and phase, in pass order."""
    groups: dict[Key, list[Doc]] = {}
    for k, c in cells.items():
        if k[2] == "victim" and k[3] and k[4] == "all":
            groups.setdefault(k[:2], []).append(c | {"pass": k[3]})
    return {
        k: sorted(cs, key=lambda c: _PASSES.index(c["pass"]))
        for k, cs in groups.items()
    }


def check_c12_neighbor(run: Run) -> Result:
    """C12: each phase's effect fields equal to its record's, and per neighbor
    cell and phase, the victim's median rate and p99 in each pass."""
    r, s = Result(), run.summary
    rows = _phases(run.records, run.jobs, run.declared)
    want = {}
    for p in rows:
        effect = (
            p["record_phase"]["neighbor_effect"] if p["direction"] == "all" else None
        )
        want[_phase_key(p)] = effect and {f: effect[f] for f in _EFFECT}
    got = {
        _phase_key(p): None if p["covered"] is None else {f: p[f] for f in _EFFECT}
        for p in s["phases"]
    }
    r.expect_keyed("summary effect", want, got)

    def at(c: Doc) -> str:
        return str(c["pass"])

    mine = _victims(_labeled(run))
    r.expect_keyed(
        "summary victim",
        _points(_victims(_cells(rows)), at),
        _points(mine, at),
    )
    return r


_PROPERTIES = tuple(
    json.loads((Path(__file__).parents[2] / "schemas" / "record.v2.json").read_text())[
        "$defs"
    ]["SemanticsCheck"]["properties"]["property"]["enum"]
)
_STATES = (
    ("✓ held", "good"),
    ("✓ held, not promised", "gray"),
    ("ⓘ timed out, not promised", "warn"),
    ("ⓘ violated, not promised", "warn"),
    ("! timed out, promised", "crit"),
    ("✕ violated, promised", "crit"),
    ("? not checked", "none"),
)


def _state(checks: list[Doc]) -> int:
    """Return the index into `_STATES` of one property on one target."""
    if not checks:
        return 6
    promised = [c for c in checks if c["promised"]]
    for state, rows, key in (
        (5, promised, "violations"),
        (4, promised, "timed_out"),
        (3, checks, "violations"),
        (2, checks, "timed_out"),
    ):
        if any(c[key] for c in rows):
            return state
    if not sum(c["checked"] for c in checks):
        return 6
    return 0 if promised else 1


def _check(c: Doc) -> Doc:
    """Return record check `c` with `timed_out` and `faults`, which a record
    written before PRISM recorded them lacks, as 0 and `{}`, and
    `faults_recorded`, whether it holds `faults`."""
    return {"timed_out": 0, "faults": {}, **c, "faults_recorded": "faults" in c}


def _faults_cell(faults: Doc | None) -> str:
    """Return the storage errors cell: each `<syscall> <errno> <n>` in key order,
    joined by `, `, `none` for none, or `not recorded` for a check that lacks
    them."""
    if faults is None:
        return "not recorded"
    return ", ".join(f"{k} {faults[k]}" for k in sorted(faults)) or "none"


def _misses_cell(calls: Doc, misses: Doc) -> str:
    """Return the misses by call cell: `<syscall> ENOENT <misses> in <calls>
    calls` for each syscall, most misses first, then by name, joined by `; `,
    with the rate per million calls after a syscall that missed, or `-` for a
    check that does not count its calls."""
    parts = []
    for name in sorted(calls, key=lambda k: (-misses.get(f"{k} ENOENT", 0), k)):
        missed, made = misses.get(f"{name} ENOENT", 0), calls[name]
        part = f"{name} ENOENT {missed:,} in {made:,} call" + ("" if made == 1 else "s")
        if missed:
            rate = missed * 1e6 / made
            part += f" ({rate:,.0f} per 1M)" if rate >= 100 else f" ({rate:.3g} per 1M)"
        parts.append(part)
    return "; ".join(parts) or "-"


def check_c13_semantics_grid(run: Run) -> Result:
    """C13: every record's checks, failed runs included, with its node and host
    counts; each property's state for each kind of check, `held on one host` when
    every record that judged an event for that kind ran on one host, and count of
    violations, timeouts, and checks on each target; and each run with a promised
    violation or timeout failed with `verify_mismatch`, as the evidence ledger
    prints it."""
    r, s = Result(), run.summary
    hosts = {
        rec["run_id"]: len(set(rec["ranks"]["nodes"])) or rec["ranks"]["num_nodes"]
        for rec in run.records
    }
    fields = (
        "property",
        "promised",
        "checked",
        "violations",
        "timed_out",
        "example",
        "faults",
        "faults_recorded",
    )
    want = [
        [
            rec["run_id"],
            _target_label(rec, run.jobs),
            rec["ranks"]["num_nodes"],
            hosts[rec["run_id"]],
            *(_check(c)[f] for f in fields),
        ]
        for rec in sorted(
            run.records, key=lambda rec: (_time(rec["started_at"]), rec["run_id"])
        )
        for c in rec["semantics"]
    ]
    got = [
        [
            c["run_id"],
            c["target_label"],
            c["num_nodes"],
            c["hosts"],
            *(c[f] for f in fields),
        ]
        for c in s["semantics"]
    ]
    r.expect_keyed("summary check", dict(enumerate(want)), dict(enumerate(got)))
    listed = {k: row[3] for k, row in _ledger(run.page).items()}
    for rec in run.records:
        if any(
            c["promised"] and (c["violations"] or c["timed_out"])
            for c in map(_check, rec["semantics"])
        ):
            kind = (rec["error"] or {}).get("kind")
            r.expect(
                f"record promised violation {rec['run_id']}", "verify_mismatch", kind
            )
            r.expect(
                f"page ledger lists {rec['run_id']}",
                "verify_mismatch",
                listed.get(rec["run_id"]),
            )
    targets_with_checks = {c["target_label"] for c in s["semantics"]}
    targets = sorted(targets_with_checks | {rec["target_label"] for rec in s["runs"]})
    cells = {}
    for t in targets if targets_with_checks else []:
        for prop in _PROPERTIES:
            title = f"{prop} on {t}"
            if t not in targets_with_checks:
                cells[f"{title}: no checks run", "? no checks run", ""] = "none"
                continue
            checks = [
                c
                for c in s["semantics"]
                if (c["property"], c["target_label"]) == (prop, t)
            ]
            if not checks:
                cells[f"{title}: not checked", "? not checked", ""] = "none"
                continue
            for promised, kind in ((True, "promised"), (False, "unpromised")):
                group = [c for c in checks if c["promised"] == promised]
                if not group:
                    continue
                state = _state(group)
                violations = sum(c["violations"] for c in group)
                checked = sum(c["checked"] for c in group)
                timed_out = sum(c["timed_out"] for c in group)
                faults: dict[str, int] = {}
                for c in group:
                    for k, n in c["faults"].items():
                        faults[k] = faults.get(k, 0) + n
                counts = (
                    f"{violations} violations in {checked} checks"
                    + (f", {timed_out} timed out" if timed_out else "")
                    + (f", storage errors {_faults_cell(faults)}" if faults else "")
                )
                words, css = _STATES[state]
                if state < 2 and all(
                    hosts[c["run_id"]] == 1 for c in group if c["checked"]
                ):
                    words = words.replace("held", "held on one host")
                count = f"{violations:,} of {checked:,} {kind} checks violated"
                cells[f"{title}: {counts}", words, count] = css
    body = _section(r, run, "POSIX semantics by mount", bool(s["semantics"]))
    r.expect_keyed("page cell", cells, _badges(body.partition("<details>")[0]))
    table = [
        [
            c["property"],
            c["scenario"],
            _not_set(s, c["cell_label"]),
            c["run_id"],
            c["target_label"],
            str(c["num_nodes"]),
            "yes" if c["promised"] else "no",
            f"{c['checked']:,}",
            f"{c['violations']:,}",
            f"{c['timed_out']:,}",
            _faults_cell(c["faults"] if c["faults_recorded"] else None),
            _misses_cell(c.get("calls", {}), c.get("misses", {})),
            c["example"] or "-",
        ]
        for c in s["semantics"]
    ]
    r.expect("page table rows", table, _table_rows(body.partition("<details>")[2]))
    return r


def _not_set(s: dict[str, Any], label: str) -> str:
    """Cell label `label` as the evidence page prints it: each `<param>=null` word
    of a param that some record of summary `s` leaves unset reads `<param>=not
    set`, the run page's word."""
    unset = {k for r in s["runs"] for k, v in r["params"].items() if v is None}
    return " ".join(
        f"{w[:-5]}=not set" if w.endswith("=null") and w[:-5] in unset else w
        for w in label.split(" ")
    )


def check_c14_backend_bytes(run: Run) -> Result:
    """C14: each phase's bytes, `server_observed_bytes`, and `over_report` against
    its record, and one row per phase with backend bytes, 0 included: the ratio,
    `inf` for bytes the backend saw none of, and a check that is `-` unless the
    backend sees every byte the phase counts, and then `✗ over-report` exactly
    when `bytes * 100 > server_observed_bytes * 105`, else `✓`."""
    r, s = Result(), run.summary
    fields = ("bytes", "server_observed_bytes", "over_report")
    want = {
        _phase_key(p): [
            p["record_phase"]["bytes"],
            p["record_phase"]["server_observed_bytes"],
            _over_report(p["record"], p["record_phase"]),
        ]
        for p in _phases(run.records, run.jobs, run.declared)
        if p["direction"] == "all"
    }
    got = {
        _phase_key(p): [p[f] for f in fields]
        for p in s["phases"]
        if p["direction"] == "all"
    }
    r.expect_keyed("summary phase", want, got)
    table = [
        [
            p["scenario"],
            p["phase"],
            p["target_label"],
            f"{p['bytes']:,}",
            f"{p['server_observed_bytes']:,}",
            _backend_ratio(p["bytes"], p["server_observed_bytes"]),
            {True: "✗ over-report", False: "✓", None: "-"}[p["over_report"]],
        ]
        for p in s["phases"]
        if p["server_observed_bytes"] is not None
    ]
    body = _section(r, run, "prism bytes vs backend bytes", bool(table))
    r.expect("page table rows", table, _table_rows(body))
    return r


_REREADS = {"checkpoint.torch_load", "checkpoint.dcp_load", "checkpoint.dcp_load_full"}
_READ_ONLY = {"data.read", *_REREADS}
_WRITE_ONLY = {
    "data.write",
    "checkpoint.torch_save",
    "checkpoint.dcp_save",
    "workflow.tar",
    "workflow.untar",
}


def _over_report(r: Doc, phase: Doc) -> bool | None:
    """Judged only where the backend sees every byte the phase counts: under direct
    IO, or buffered on a write-only scenario under fsync or a read-only one after a
    cold cache in a run without `hot` whose ops read each file once, and never on a
    neighbor's phase."""
    seen = phase["server_observed_bytes"]
    if seen is None or r["io_mode"] is None or phase["role"] == "neighbor":
        return None
    p, scenario = r["params"], r["scenario"]
    cold = (phase.get("cache") or {}).get("policy") == "cold"
    once = scenario not in _REREADS or p.get("iterations", 1) == 1
    writes = scenario in _WRITE_ONLY and r["durability"] == "fsync"
    reads = scenario in _READ_ONLY and cold and once and not p.get("hot")
    if r["io_mode"] == "buffered" and not (reads or writes):
        return None
    return bool(phase["bytes"] * 100 > seen * 105)


def _backend_ratio(nbytes: int, seen: int) -> str:
    if seen == 0:
        return "inf" if nbytes else "-"
    return f"{nbytes / seen:.2f}"


_RATES = (
    "throughput_bps",
    "throughput_bps_lower",
    "throughput_steady_bps",
    "ops_per_s",
)


def _judged(rec: Doc, phase: str) -> Doc:
    """Return the measured phase `phase` of record `rec`, the victim's."""
    return next(
        p
        for p in rec["phases"]
        if p["name"] == phase
        and p["kind"] == "measured"
        and p["sweep_nodes"] is None
        and p["role"] != "neighbor"
        and p["pass"] in (None, "contended")
    )


def _rejection(rec: Doc, phase: str, metric: str, good: bool) -> str | None:
    """Return why `evaluate`, under `timing: good` when `good` else `any`, rejects
    `metric` of the victim's `phase` in record `rec`, in its order of checks, or
    None."""
    p = _judged(rec, phase)
    caveats, effect = _caveats(p), p.get("neighbor_effect")
    cap = effect["qos_cap_ratio"] if effect else None
    conditions = [
        ("degraded timing", "degraded timing" in caveats),
        ("client not idle", rec.get("client_idle") is False),
        (
            "baseline drift",
            effect and Fraction(effect["baseline_drift"]) > Fraction(1, 10),
        ),
        ("neighbor below cap", cap is not None and Fraction(cap) < Fraction(9, 10)),
    ]
    if reason := next((r for r, hit in conditions if good and hit), None):
        return reason
    if "work exhausted" in caveats:
        return "work exhausted"
    lat = metric.removeprefix("latency_")
    value = p["latency"][lat] if metric.startswith("latency_") else p[metric]
    if value is None:
        return "null metric"
    if not good or metric not in _RATES:
        return None
    if rec["params"].get("hot") is True:
        offset, op = p["first_op_offset_max_ns"], p["latency"]["p50_ns"]
        if offset is None or op is None or p["skew_bound_ns"] + offset > op / 2:
            return "start window wider than op"
    if _over_report(rec, p):
        return "backend over-report"
    return None


def _rejected(records: list[Doc], phase: str, metric: str, good: bool) -> list[str]:
    found = {_rejection(rec, phase, metric, good) for rec in records}
    return sorted(r for r in found if r is not None)


def _client(r: Doc) -> Doc:
    """The client fields of record `r`; each node fact lists, over the nodes sorted
    by all their facts, each run of one value with the share of the nodes it
    spans, so nodes moving between hosts, or more nodes of the same kinds, are no
    change and nodes pairing the facts differently are."""
    facts = r.get("node_facts")
    nodes = None
    if facts:
        nodes = sorted(([n[f] for f in _FACTS] for n in facts), key=json.dumps)

    def spans(i: int) -> list[str] | None:
        if nodes is None:
            return None
        values = [n[i] for n in nodes]
        starts = [j for j, v in enumerate(values) if j == 0 or v != values[j - 1]]
        ends = [*starts[1:], len(values)]
        return [
            f"{_text(values[a])} {Fraction(b - a, len(values))}"
            for a, b in zip(starts, ends)
        ]

    return {
        "ranks.nodes": r["ranks"]["nodes"],
        "ranks.world_size": r["ranks"]["world_size"],
        "tool.platform": r["tool"]["platform"],
    } | {f"node_facts.{f}": spans(i) for i, f in enumerate(_FACTS)}


def _mounts(r: Doc, phase: str) -> list[Doc]:
    """One doc per rank of the judged `phase` that ran an op, or per rank when none
    did, of `targets[target]`, or of `target` for a rank without `target`."""
    ranks = _judged(r, phase)["per_rank"]
    targets = [
        r["target"] if x.get("target") is None else r["targets"][x["target"]]
        for x in [x for x in ranks if x["ops"] > 0] or ranks
    ]
    return [
        {
            "fs_type": t["fs_type"],
            **{
                k: v
                for k, v in t["mount_options"].items()
                if k not in _SERVER_ADDRESS_KEYS
            },
        }
        for t in targets
    ]


def _confounds(a: list[Doc], b: list[Doc], vary: list[str], phase: str) -> list[str]:
    """Return, sorted, the keys of the `_mounts` in `phase` and the client keys
    whose values over records `a` differ from those over records `b`, leaving out
    the mount keys `vary` names, every mount key for `*`, and every client key for
    `clients`, a key's values differing when the records of the two sides hold
    them in other shares, each record once with its docs in their shares of it,
    and `vary unchanged: <key>` for each other key `vary` names whose values
    make up the same share of the mounts of both sides, each record weighing
    the same, as `evaluate.confounds` does without its check of how values
    pair."""

    def differ(view: Callable[[Doc], list[Doc]], pooled: bool = False) -> set[str]:
        sides = [[view(x) for x in side] for side in (a, b)]
        keys = {k for side in sides for docs in side for d in docs for k in d}

        def held(side: list[list[Doc]], k: str) -> dict[Any, Fraction]:
            if pooled:
                mixture: dict[Any, Fraction] = {}
                for docs in side:
                    for d in docs:
                        v = _text(d.get(k))
                        part = Fraction(1, len(side) * len(docs))
                        mixture[v] = mixture.get(v, Fraction(0)) + part
                return mixture
            return _share(
                [
                    json.dumps(
                        sorted(_share([_text(d.get(k)) for d in docs]).items()),
                        default=str,
                    )
                    for docs in side
                ]
            )

        return {k for k in keys if held(sides[0], k) != held(sides[1], k)}

    mount = differ(lambda x: _mounts(x, phase))
    found = set() if "*" in vary else mount - set(vary)
    if "clients" not in vary:
        found |= differ(lambda x: [_client(x)])
        if not all(_facts_complete(x) for x in a + b):
            found.add(_INCOMPLETE)
    changed = differ(lambda x: _mounts(x, phase), pooled=True)
    found |= {f"vary unchanged: {k}" for k in set(vary) - changed - {"*", "clients"}}
    stops = [[s for x in side if (s := _stop(x, phase))] for side in (a, b)]
    if _share(stops[0]) != _share(stops[1]):
        words = [
            next(iter(set(side)))
            if len(set(side)) == 1
            else " + ".join(
                f"{s} ({side.count(s)} of {len(side)})" for s in sorted(set(side))
            )
            for side in stops
        ]
        found.add(f"stop differs: {words[0]} vs {words[1]}")
    return sorted(found)


def _share(values: list[Any]) -> dict[Any, Fraction]:
    """How often each value occurs over `values`, as a share of them."""
    return {v: Fraction(values.count(v), len(values)) for v in values}


def _facts_complete(r: Doc) -> bool:
    """Whether `r` has one node fact entry per node with the CPU model, CPU count,
    and kernel all set."""
    facts = r.get("node_facts") or []
    nodes = sorted(n["node"] for n in facts)
    filled = all(n[f] is not None for n in facts for f in _FACTS)
    return nodes == list(range(r["ranks"]["num_nodes"])) and filled


def _stop(r: Doc, phase: str) -> str | None:
    """How the judged `phase` of `r` ended: no stonewall, ranks out of work before
    it, or the stonewall."""
    p = next(
        (
            p
            for p in r["phases"]
            if p["name"] == phase
            and p["kind"] == "measured"
            and p["sweep_nodes"] is None
            and p["role"] != "neighbor"
            and p["pass"] in (None, "contended")
        ),
        None,
    )
    if p is None:
        return None
    wall = p["stonewall_ns"]
    if wall is None:
        return "fixed work"
    out = p["wall_ns"] < wall or p.get("exhausted_ranks") == p["world_size"]
    return "work cap" if out else "duration"


def _interleaved(records: list[Doc], repeat: dict[str, int]) -> bool:
    """Whether every record of repeat pass `k` started before any of pass `k + 1`,
    `repeat` giving each record's pass by `run_id`."""
    passes: dict[int, list[datetime]] = {}
    for rec in records:
        passes.setdefault(repeat[rec["run_id"]], []).append(_time(rec["started_at"]))
    order = [passes[k] for k in sorted(passes)]
    return all(max(p) < min(q) for p, q in pairwise(order))


Pair = tuple[Key, Key, list[str], str | None, str]


def _bench_groups(
    judged: dict[Key, Doc], arms: dict[str, dict[str, Doc]], declared: Declared
) -> list[list[Key]]:
    """Return the cell keys of `judged` per benchmark and phase, split by node
    count where one target label holds cells of several node counts."""
    rec = {k: next(iter(arms[k[0]].values())) for k in judged}
    groups: dict[Key, list[Key]] = {}
    for k in judged:
        groups.setdefault((_cell_hash(rec[k], declared, bench=True), k[1]), []).append(
            k
        )
    out: dict[Key, list[Key]] = {}
    for g, ks in groups.items():
        split = len({judged[k]["target_label"] for k in ks}) < len(ks)
        for k in ks:
            nodes = rec[k]["ranks"]["num_nodes"] if split else None
            out.setdefault((*g, nodes), []).append(k)
    return list(out.values())


def _benchmarks(
    judged: dict[Key, Doc], arms: dict[str, dict[str, Doc]], declared: Declared
) -> list[dict[str, Key]]:
    """Return the cell keys of each of `_bench_groups`, by target label."""
    return [
        {judged[k]["target_label"]: k for k in ks}
        for ks in _bench_groups(judged, arms, declared)
    ]


def _plan_pairs(
    run: Run, judged: dict[Key, Doc], arms: dict[str, dict[str, Doc]]
) -> list[Pair]:
    """Return, per `baseline_target` criterion of the plan, its baseline and its
    job's target among the cells of its job's job ids, in its phase only, with its
    `vary` and metric."""
    cell_of = {
        rec["job_id"]: cell for cell, arm in arms.items() for rec in arm.values()
    }
    own = {j["name"]: j["target"] for j in run.plan["jobs"]}
    pairs: list[Pair] = []
    for crit in run.plan.get("criteria", []):
        if (baseline := crit.get("baseline_target")) is None:
            continue
        target = own[crit["job"]]
        target = target if isinstance(target, str) else ",".join(target)
        ids = [i for i, job in run.jobs.items() if crit["job"] in job[2]]
        mine = {cell_of[i] for i in ids if i in cell_of}
        in_job = {
            k: c for k, c in judged.items() if k[0] in mine and k[1] == crit["phase"]
        }
        pairs += [
            (
                by[baseline],
                by[target],
                crit.get("vary", []),
                crit["metric"].replace(".", "_"),
                crit.get("timing", "good"),
            )
            for by in _benchmarks(in_job, arms, run.declared)
            if baseline in by and target in by
        ]
    return pairs


def _rates_of(scenario: str) -> list[str]:
    """The rates a scenario reports: bytes and ops per second for the data and
    fio scenarios, whose ops are files or IOs, bytes for a checkpoint, whose op
    is a rank's whole share, and ops for any other."""
    if scenario.startswith(("data.", "fio.")):
        return ["throughput_bps", "ops_per_s"]
    return ["throughput_bps" if scenario.startswith("checkpoint.") else "ops_per_s"]


def _judging_rate(scenario: str, nbytes: int, ops: int) -> str:
    """The rate that judges a cell of `scenario` whose repeats moved `nbytes` in
    `ops` ops: its op rate when it reports both and its mean op is under 64 KiB,
    as a 4 KiB IOPS section's, else its first rate."""
    rates = _rates_of(scenario)
    if len(rates) == 2 and ops and nbytes / ops < 64 * 1024:
        return "ops_per_s"
    return rates[0]


def _judged_cells(cells: dict[Key, Doc]) -> dict[Key, Doc]:
    """The `all` cells of no neighbor and no quiet pass, which comparisons judge."""
    return {
        k: c
        for k, c in cells.items()
        if k[4] == "all" and k[2] != "neighbor" and k[3] in (None, "contended")
    }


def _comparisons(run: Run) -> dict[Key, list[Any]]:
    """Return the A/B rows of a run. The `all` cells of no neighbor and no quiet
    pass pair by `_plan_pairs` with a plan, else in each benchmark and phase the
    first target by label is the baseline of every other. With runs, a target
    pairs only with the targets of its label after the run name, and the first
    run's is the baseline. A pair compares its rate, p50, p99, and criterion
    metric. A row takes its criterion's confounds, or the union over the criteria
    that pair it when none owns its metric, and only a plan's rows can be
    interleaved."""
    rows = _phases(run.records, run.jobs, run.declared, run.runs)
    arms: dict[str, dict[str, Doc]] = {}
    repeat: dict[str, int] = {}
    have: dict[Key, int] = {}
    for p in rows:
        arms.setdefault(p["cell"], {})[p["run_id"]] = p["record"]
        repeat[p["run_id"]] = p["repeat"]
        for m in _CELL_METRICS:
            if p["sweep_nodes"] is None and p[m] is not None:
                key = _cell_key(p) + (m,)
                have[key] = have.get(key, 0) + 1
    cells = _cells(rows)
    judged = _judged_cells(cells)
    pairs: list[Pair]
    if run.plan:
        pairs = _plan_pairs(run, judged, arms)
    else:
        place = {name: i for i, name in enumerate(dict.fromkeys(run.runs.values()))}
        pairs = []
        for by in _benchmarks(judged, arms, run.declared):
            name = {
                t: run.runs.get(next(iter(arms[k[0]].values()))["run_id"], "")
                for t, k in by.items()
            }
            same: dict[str, list[str]] = {}
            for t in sorted(by, key=lambda t: (place.get(name[t], 0), t)):
                after = t.removeprefix(name[t]).strip() if name[t] else ""
                same.setdefault(after, []).append(t)
            pairs += [
                (by[first], by[t], [], None, "good")
                for first, *rest in same.values()
                for t in rest
            ]
    labels = _ab_labels([b for b, *_ in pairs], rows, arms, run.declared)
    out: dict[Key, list[Any]] = {}
    claims: dict[Key, list[tuple[bool, list[str], str]]] = {}
    for bk, mk, vary, extra, timing in pairs:
        base, mine = cells[bk], cells[mk]
        recs_b, recs_m = list(arms[bk[0]].values()), list(arms[mk[0]].values())
        confounds = _confounds(recs_m, recs_b, vary, bk[1])
        interleaved = bool(run.plan) and _interleaved(recs_b + recs_m, repeat)
        metrics = [base["rate_metric"], "latency_p50_ns", "latency_p90_ns"]
        metrics.append("latency_p99_ns")
        metrics += [m for m in _CELL_METRICS if m == extra]
        for m in dict.fromkeys(metrics):
            a, b = base[m], mine[m]
            if a is None or b is None:
                continue
            repeats = [have.get((*k, m), 0) for k in (bk, mk)]
            key = (base["target_label"], mine["target_label"], labels[bk[0]], bk[1], m)
            claims.setdefault(key, []).append((m == extra, confounds, timing))
            owned = [t for owns, _, t in claims[key] if owns]
            good = not owned or "good" in owned
            reasons = [_rejected(recs, bk[1], m, good) for recs in (recs_b, recs_m)]
            out[key] = [
                a["median"],
                b["median"],
                b["median"] / a["median"] if a["median"] else None,
                a["min"],
                a["max"],
                b["min"],
                b["max"],
                *repeats,
                *reasons,
                [],
                interleaved,
                base["rate_metric"],
                bk[0],
                mk[0],
            ]
    for key, row in out.items():
        kept = [c for owns, c, _ in claims[key] if owns]
        kept = kept or [c for _, c, _ in claims[key]]
        row[11] = sorted({k for c in kept for k in c})
    return out


def _ab_labels(
    keys: list[Key],
    rows: list[Doc],
    arms: dict[str, dict[str, Doc]],
    declared: Declared,
) -> dict[str, str]:
    """Return the comparison label of each baseline cell of `keys`: its benchmark
    label, then for a neighbor job `beside <scenario>` and the neighbor fields and
    `_neighbor_params` that differ among the baseline cells of that label."""
    bench = {p["cell"]: p["benchmark"] for p in rows}
    found: dict[str, tuple[str, Doc]] = {}
    for k in keys:
        rec = next(iter(arms[k[0]].values()))
        neighbor = rec["neighbor"]
        if neighbor is None:
            found[k[0]] = (bench[k[0]], {})
            continue
        doc = {f: v for f, v in neighbor.items() if f != "params"}
        doc |= _neighbor_params(rec, declared)
        found[k[0]] = (f"{bench[k[0]]} beside {neighbor['scenario']}", doc)
    docs: dict[str, list[Doc]] = {}
    for label, doc in found.values():
        docs.setdefault(label, []).append(doc)
    return {
        cell: " ".join(
            [
                label,
                *(f"{f}={_text(doc[f])}" for f in _differing(docs[label]) if f in doc),
            ]
        )
        for cell, (label, doc) in found.items()
    }


def check_c15_comparisons(run: Run) -> Result:
    """The comparisons: each A/B row recomputed from the records by
    `_comparisons`: medians, ranges, `ratio`, each side's repeats and reasons,
    confounds, and `interleaved`."""
    r, comps = Result(), run.summary["comparisons"]
    fields = (
        "baseline_median",
        "target_median",
        "ratio",
        "baseline_min",
        "baseline_max",
        "target_min",
        "target_max",
        "baseline_repeats",
        "target_repeats",
        "baseline_reasons",
        "target_reasons",
        "confounds",
        "interleaved",
        "rate_metric",
        "baseline_cell",
        "target_cell",
    )
    got = {
        (c["baseline"], c["target"], c["cell_label"], c["phase"], c["metric"]): [
            c[f] for f in fields
        ]
        for c in comps
    }
    ab = _comparisons(run)
    r.expect_keyed("summary comparison", ab, got)
    return r


CHECKS = (
    check_decision_gates,
    check_metrics,
    check_c02_criteria_rows,
    check_workloads,
    check_c07_per_second,
    check_c09_node_heatmap,
    check_c10_rank_load,
    check_c11_timing_quality,
    check_c12_neighbor,
    check_c13_semantics_grid,
    check_c14_backend_bytes,
    check_c15_comparisons,
    check_ledger,
)
RUN_CHECKS = (check_c15_comparisons,)
"""The checks that know `--run`, which `Run.runs` gives them."""
