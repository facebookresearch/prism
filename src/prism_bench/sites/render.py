# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Launch rendering: `render_job` turns one JobSpec and a site profile into the
`launch.sh` that starts its ranks, `render_manifest` lists a plan's jobs with the
command that submits each, and `write_expansion` writes both, with each job's
`job.json`, under one directory, warns of reads the server cache may serve, and
gives the file population of each fio job. The renderers are pure, so the same
inputs give the same bytes."""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shlex
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path, PurePath
from typing import Any, NamedTuple

from prism_bench.errors import ErrorKind, UsageError
from prism_bench.plan.expand import ANCHOR_JOBS, PlannedJob, distinct_jobs
from prism_bench.plan.model import JobSpec, QualificationPlan
from prism_bench.record import LEAD_VAR
from prism_bench.scenarios.data import DataReadParams, _period
from prism_bench.scenarios.fio import (
    FioParams,
    fio_bytes,
    fio_count,
    fio_rw,
    rank_population,
    read_job,
)
from prism_bench.sites.profile import (
    TEMPLATE_KEY,
    Scheduler,
    SiteProfile,
    directive_errors,
    policy_lead_s,
    site_error,
)
from prism_bench.storage.cache import CachePolicy
from prism_bench.units import format_size


def nodes_for(ranks: int, ranks_per_node: int | None) -> tuple[int, int]:
    """Return the node count and the ranks per node of a job of `ranks` ranks on
    nodes of `ranks_per_node`: every rank on one node when `ranks_per_node` is None
    or at least `ranks`, else whole nodes.

    Raises `UsageError` with kind `validation` (exit 2) when `ranks` does not fill
    whole nodes, such as 12 ranks on nodes of 8.
    """
    if ranks_per_node is None or ranks <= ranks_per_node:
        return 1, ranks
    if ranks % ranks_per_node:
        msg = f"{ranks} ranks do not fill nodes of {ranks_per_node}"
        raise UsageError(ErrorKind.VALIDATION, msg)
    return ranks // ranks_per_node, ranks_per_node


class RenderArm(NamedTuple):
    """What one scheduler adds to a launch: `header`, the lines after the shebang
    for a profile, a node count, and ranks per node, `submit`, the command that
    runs a `launch.sh` path and returns once the job ends, so a manifest's submit
    lines run its jobs one after another, `preamble`, the lines after
    `set -euo pipefail` for the absolute job dir, and `nodes`, the shell word
    that expands to the job's node names on one line, which the attempt's
    `nodes` marker holds under a site with `cpu_policy`."""

    header: Callable[[SiteProfile, int, int], list[str]]
    submit: Callable[[str], str]
    preamble: Callable[[str], list[str]]
    nodes: str


def _slurm_header(profile: SiteProfile, nodes: int, per_node: int) -> list[str]:
    launch = profile.launch
    options = [f"--nodes={nodes}", f"--ntasks-per-node={per_node}"]
    if profile.limits is not None:
        options.append(f"--time={profile.limits.max_job_minutes}")
    if launch.cpus_per_rank is not None:
        options.append(f"--cpus-per-task={launch.cpus_per_rank}")
    if launch.partition is not None:
        options.append(f"--partition={launch.partition}")
    if launch.account is not None:
        options.append(f"--account={launch.account}")
    return [f"#SBATCH {o}" for o in [*options, *launch.sbatch]]


def _local_header(profile: SiteProfile, *_: int) -> list[str]:
    """Return the wall limit line the local supervisor reads, or none without
    `limits`, which local.sh preflight then refuses."""
    if profile.limits is None:
        return []
    return [f"#PRISM_LOCAL --time={profile.limits.max_job_minutes}"]


def _preamble(job_dir: str, handle_var: str) -> list[str]:
    """Return the lines that mark one attempt of a job: `started` holds the
    scheduler's handle from `handle_var`, or `unset` for a hand run, and
    `exit_code` the script's exit status, each written by rename so a reader never
    sees half of it."""
    return [
        f"M={shlex.quote(job_dir)}",
        'A="$M/attempts/${PRISM_ATTEMPT:-0}"',
        'mkdir -p "$A"',
        (
            f'echo "${{{handle_var}:-unset}}" > "$A/started.tmp" && '
            'mv "$A/started.tmp" "$A/started"'
        ),
        (
            'trap \'echo $? > "$A/exit_code.tmp" && '
            'mv "$A/exit_code.tmp" "$A/exit_code"\' EXIT'
        ),
        # Slurm sends SIGTERM at the time limit and SIGKILL after KillWait
        # (slurm.conf(5), KillWait), as the local watchdog does, so a TERM trap
        # leaves exit code 143.
        "trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP",
    ]


# One row per scheduler: a new kind adds a row, and
# render_job holds no branch on the scheduler.
RENDER_ARMS: Mapping[Scheduler, RenderArm] = {
    "local": RenderArm(
        header=_local_header,
        submit=lambda p: f"bash {shlex.quote(p)}",
        preamble=lambda d: _preamble(d, "PRISM_HANDLE"),
        nodes='"$(uname -n)"',
    ),
    "slurm": RenderArm(
        header=_slurm_header,
        # --wait returns when the job ends (sbatch(1)); --exclusive keeps other
        # jobs off the nodes, not off the storage.
        submit=lambda p: f"sbatch --wait {shlex.quote(p)}",
        preamble=lambda d: _preamble(d, "SLURM_JOB_ID"),
        # A Slurm hostlist, such as `cpu-[001-004]` (sbatch(1), OUTPUT
        # ENVIRONMENT VARIABLES).
        nodes='"${SLURM_JOB_NODELIST:-}"',
    ),
}


# The inputs whose text a template key copies. `parse_site` checked every other
# part of a `launch.sbatch` entry, and the other keys are numbers.
_KEY_INPUTS = {
    "bin": ("install.bin",),
    "prism": ("install.bin", "the out dir"),
    "job_file": ("the out dir",),
}


def render_job(profile: SiteProfile, job: JobSpec, out_dir: str | PurePath) -> str:
    """Return the `launch.sh` text of `job` on `profile`, for an expansion written
    under the absolute directory `out_dir`.

    The script is the shebang, the scheduler's header, `set -euo pipefail`, the
    scheduler's preamble for the job dir `<out_dir>/jobs/<job_id>`, under a
    site with `cpu_policy` a line that writes the scheduler's `nodes` to the
    attempt's `nodes` marker by rename and goes on when that fails, one
    `export K=V` per `env` entry sorted by key with V quoted so it stays literal,
    an export of `PRISM_STAGE_DIR` that keeps the value `env` or the caller gave
    and is `/tmp` otherwise,
    the `install.setup` lines, under a site whose `policy_lead_s` is above 0 a
    `sleep` of that many seconds and an export of it in ns as `LEAD_VAR`, and
    `launch.command`. `{key}` in the command and in
    each `launch.sbatch` entry becomes its `TEMPLATE_KEYS` value, and `${VAR}`
    stays as shell. `{prism}` is `<install.bin> run <scenario> --job <job_file>
    --out <out_dir>/records`.

    Raises `UsageError` with kind `validation` (exit 2) when the job's ranks do not
    fill whole nodes, as `nodes_for` does. Raises the `site_error` of `parse_site`
    when a filled `launch.sbatch` entry holds a line break or an option that
    `directive_errors` refuses, with one `details` entry at `launch.sbatch[<i>]`
    whose message names the input that the entry's keys copied.
    """
    nodes, per_node = nodes_for(job.ranks, profile.launch.ranks_per_node)
    job_dir = PurePath(out_dir, "jobs", job.job_id)
    job_file = shlex.quote(str(job_dir / "job.json"))
    records = shlex.quote(str(PurePath(out_dir, "records")))
    prism = f"{profile.install.bin} run {job.scenario} --job {job_file} --out {records}"
    values = {
        "job_file": job_file,
        "ranks": str(job.ranks),
        "nodes": str(nodes),
        "ranks_per_node": str(per_node),
        "prism": prism,
        "bin": profile.install.bin,
    }

    def fill(text: str) -> str:
        return TEMPLATE_KEY.sub(lambda m: values[m.group(1)], text)

    # A header sees only the profile, so it gets the sbatch entries already filled.
    launch = profile.launch
    sbatch = [fill(entry) for entry in launch.sbatch]
    timed = profile.limits is not None
    errors = []
    for i, (entry, text) in enumerate(zip(launch.sbatch, sbatch, strict=True)):
        keys = TEMPLATE_KEY.findall(entry)
        inputs = dict.fromkeys(x for k in keys for x in _KEY_INPUTS.get(k, ()))
        if inputs:
            note = f", with text from {' or '.join(inputs)}"
            loc = f"launch.sbatch[{i}]"
            errors += [
                {"loc": loc, "msg": msg + note}
                for msg in directive_errors(text, timed=timed)
            ]
    if errors:
        raise site_error(errors)
    filled = profile.model_copy(
        update={"launch": launch.model_copy(update={"sbatch": sbatch})}
    )
    arm = RENDER_ARMS[profile.scheduler]
    lines = [
        "#!/usr/bin/env bash",
        *arm.header(filled, nodes, per_node),
        "set -euo pipefail",
        *arm.preamble(str(job_dir)),
        *(
            # A failed write leaves the CPU policy unread, never the job failed.
            [
                (
                    f'{{ echo {arm.nodes} > "$A/nodes.tmp" && '
                    'mv "$A/nodes.tmp" "$A/nodes"; } 2>/dev/null || :'
                )
            ]
            if profile.cpu_policy is not None
            else []
        ),
        *(f"export {k}={shlex.quote(v)}" for k, v in sorted(profile.env.items())),
        'export PRISM_STAGE_DIR="${PRISM_STAGE_DIR-/tmp}"',
        *profile.install.setup,
        *(
            # The lead runs before PRISM starts, so no timed span holds it.
            [f"sleep {lead}", f"export {LEAD_VAR}={lead * 10**9}"]
            if (lead := policy_lead_s(profile.cpu_policy))
            else []
        ),
        fill(launch.command),
    ]
    return "\n".join(lines) + "\n"


def render_manifest(
    profile: SiteProfile,
    plan_name: str,
    jobs: Sequence[PlannedJob],
    out_dir: str | PurePath,
) -> str:
    """Return the `manifest.json` text of `jobs`, the `expand` list of the plan
    named `plan_name`, on `profile`, for an expansion written under the absolute
    directory `out_dir`.

    The document holds `plan`, `site`, `scheduler`, and `jobs` in `expand` order,
    each job with `job_id`, `job`, `ranks`, `nodes`, `job_file`, `launch`, and the
    scheduler's `submit` command. Keys are sorted, the indent is 2 spaces, and the
    text ends with a newline.

    Raises `UsageError` with kind `validation` (exit 2) when a job's ranks do not
    fill whole nodes, as `nodes_for` does.
    """
    submit = RENDER_ARMS[profile.scheduler].submit
    rows = []
    for name, _, spec in jobs:
        job_dir = PurePath(out_dir, "jobs", spec.job_id)
        launch = str(job_dir / "launch.sh")
        rows.append(
            {
                "job_id": spec.job_id,
                "job": name,
                "ranks": spec.ranks,
                "nodes": nodes_for(spec.ranks, profile.launch.ranks_per_node)[0],
                "job_file": str(job_dir / "job.json"),
                "launch": launch,
                "submit": submit(launch),
            }
        )
    doc = {
        "plan": plan_name,
        "site": profile.name,
        "scheduler": profile.scheduler,
        "jobs": rows,
    }
    return json.dumps(doc, sort_keys=True, indent=2) + "\n"


def write_expansion(
    profile: SiteProfile,
    plan: QualificationPlan,
    jobs: Sequence[PlannedJob],
    out_dir: str | Path,
) -> tuple[dict[str, Any], list[str]]:
    """Write `jobs`, the `expand` list of `plan` on `profile`, under `out_dir` as
    docs/site-profiles.md lays out, and return the manifest document it wrote and its
    warnings: the server cache warnings, then the file population of each `fio.job`
    job. The same inputs always write the same bytes.

    Raises `UsageError` with kind `validation` (exit 2), writing nothing, when
    `check_node_counts` raises, or when a filled `launch.sbatch` entry fails as
    `render_job` raises. Raises `UsageError` with kind `usage` when a file cannot be
    written.
    """
    check_node_counts(profile, plan, jobs)
    out = Path(out_dir).resolve()
    distinct = distinct_jobs(jobs)
    manifest = render_manifest(profile, plan.name, distinct, out)
    launches = [render_job(profile, spec, out) for _, _, spec in distinct]
    for (_, _, spec), launch in zip(distinct, launches, strict=True):
        job_dir = out / "jobs" / spec.job_id
        job_json = json.dumps(spec.model_dump(mode="json"), sort_keys=True, indent=2)
        _write(job_dir / "job.json", job_json + "\n")
        _write(job_dir / "launch.sh", launch, mode=0o755)
    _write(out / "manifest.json", manifest)
    doc: dict[str, Any] = json.loads(manifest)
    return doc, _cache_warnings(profile, jobs) + _fio_populations(profile, jobs)


def _cache_warnings(profile: SiteProfile, jobs: Sequence[PlannedJob]) -> list[str]:
    warnings: dict[str, None] = {}
    for name, target, spec in jobs:
        mount = profile.mount(target) if isinstance(target, str) else None
        reads = _READ_SETS.get(spec.scenario)
        if mount is None or mount.server_cache_bytes is None or reads is None:
            continue
        for where, n, pool in reads(spec):
            if n is None:
                warnings[
                    f"job {name} {where} size unknown; cannot compare with the server "
                    f"cache of mount {target}"
                ] = None
            elif n < 2 * mount.server_cache_bytes:
                warnings[
                    f"job {name} {where} counts {n} bytes, under twice the server cache "
                    f"of mount {target}; cold reads may come from server cache"
                ] = None
            elif pool is not None and pool < 2 * mount.server_cache_bytes:
                warnings[
                    f"job {name} {where} counts {n} bytes, but its files repeat one "
                    f"{pool}-byte pool, under twice the server cache of mount "
                    f"{target}; a server that deduplicates or caches by content can "
                    "serve cold reads from far fewer bytes"
                ] = None
    return list(warnings)


def _fio_populations(profile: SiteProfile, jobs: Sequence[PlannedJob]) -> list[str]:
    """Return, once per plan job and rank count, the bytes of the files each
    `fio.job` job lays out or creates before and during its run, per node and over
    all its nodes, so a population larger than the target holds shows before
    launch."""
    lines: dict[str, None] = {}
    for name, _, spec in jobs:
        if spec.scenario != "fio.job":
            continue
        per_rank = rank_population(FioParams.model_validate(spec.params).job)
        where = f"job {name} at {spec.ranks} ranks"
        if per_rank is None:
            lines[f"{where} lays out files of unknown size"] = None
            continue
        nodes, _ = nodes_for(spec.ranks, profile.launch.ranks_per_node)
        total = spec.ranks * per_rank
        lines[
            f"{where} lays out {format_size(total // nodes)} of files per node, "
            f"{format_size(total)} in total"
        ] = None
    return list(lines)


def _data_read_sets(spec: JobSpec) -> Iterator[tuple[str, int | None, int | None]]:
    params = DataReadParams.model_validate(spec.params)
    if params.cache is CachePolicy.COLD:
        pool = _period(params)
        for s in params.file_size:
            yield f"phase read-{s}", spec.ranks * params.files_per_rank * s, pool


# fio reads in these `rw` modes, and `read` is fio's default (fio HOWTO, `rw`).
_FIO_READS = frozenset({"read", "randread", "rw", "readwrite", "randrw"})


def _fio_read_sets(spec: JobSpec) -> Iterator[tuple[str, int | None, int | None]]:
    _, sections = read_job(FioParams.model_validate(spec.params).job)
    for section, (_, options) in sections.items():
        if fio_rw(options) not in _FIO_READS:
            continue
        size = fio_bytes(options.get("size", ""), options.get("kb_base", "1024"))
        numjobs = fio_count(options.get("numjobs", "1"))
        if size is None or numjobs is None:
            yield f"section {section}", None, None
        else:
            yield f"section {section}", spec.ranks * numjobs * size, None


# The bytes the server cache warning counts for each read phase or section of a
# job, by scenario, labeled as the warning names it, with the bytes of the pool
# that every file of a data.read phase is cut from, or None for a fio section.
_READ_SETS: Mapping[
    str, Callable[[JobSpec], Iterator[tuple[str, int | None, int | None]]]
] = {
    "data.read": _data_read_sets,
    "fio.job": _fio_read_sets,
}


def check_node_counts(
    profile: SiteProfile, plan: QualificationPlan, jobs: Sequence[PlannedJob]
) -> None:
    """Check that each cell of `jobs`, the `expand` list of `plan` on `profile`, fills
    whole nodes of `profile` and needs at most its `limits.max_nodes`.

    Raises `UsageError` with kind `validation` (exit 2) otherwise, with message
    `plan has <n> error(s) on site <name>` and one `details` entry per failing plan
    job, at `jobs[<i>].ranks`, or for the anchor at `anchor.ranks`, in run order.
    """
    locs = {job.name: f"jobs[{i}].ranks" for i, job in enumerate(plan.jobs)}
    if plan.anchor is not None:
        locs |= dict.fromkeys(ANCHOR_JOBS, "anchor.ranks")
    limits = profile.limits
    errors: dict[str, str] = {}
    for name, _, spec in jobs:
        try:
            nodes, _ = nodes_for(spec.ranks, profile.launch.ranks_per_node)
        except UsageError as err:
            errors.setdefault(locs[name], err.message)
            continue
        if limits is not None and nodes > limits.max_nodes:
            msg = f"needs {nodes} nodes, site limit is {limits.max_nodes}"
            errors.setdefault(locs[name], msg)
    if errors:
        n = len(errors)
        message = f"plan has {n} error{'s' if n > 1 else ''} on site {profile.name}"
        details = [{"loc": loc, "msg": msg} for loc, msg in errors.items()]
        raise UsageError(ErrorKind.VALIDATION, message, details=details)


def _write(path: Path, text: str, mode: int | None = None) -> None:
    """Write `text` to `path` through a temp file beside it and `os.replace`, so a
    rank that reads `job.json` or a scheduler that runs `launch.sh` while a later
    submit stages the campaign again sees the old bytes or the new ones. Raises
    `UsageError` kind `usage` when it cannot write, and leaves no temp file."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        if mode is not None:
            tmp.chmod(mode)
        os.replace(tmp, path)
    except OSError as err:
        # When a dir of `path` is a file, the unlink fails too (ENOTDIR, unlink(2)).
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise UsageError(
            ErrorKind.USAGE, f"cannot write {path}: {err.strerror}"
        ) from None
