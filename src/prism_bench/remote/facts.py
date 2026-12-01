# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`Facts`, the `prism.facts/v1` document that describes a login node, and `probe`,
which runs `scripts/probe.sh` there through the access argv and turns its
tab-separated lines into `Facts` with `parse_probe`."""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from prism_bench.remote.exec import Access, read_script, run_step, ssh_controlpath
from prism_bench.sites.profile import SshAccess

ROUNDTRIP_BYTES = 64 * 1024
# macOS sun_path is 104 bytes (xnu un.h), and ssh binds the master to the
# ControlPath plus a dot and 16 random chars before it links it into place
# (OpenSSH mux.c).
CONTROLPATH_MAX = 104 - 1 - 17
SHARED_FSTYPES = frozenset(
    {"nfs", "nfs4", "lustre", "gpfs", "beegfs", "cephfs", "wekafs"}
)
_HOST_SOURCE = re.compile(r"^[^/:]+:")
# A `module -t avail` name, such as `python/3.11`. Path headers end in ':', and
# shell errors hold spaces.
_MODULE = re.compile(r"\S*[^\s:]")
_MIN_PYTHON = (3, 10)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Libc(_Model):
    """The C library that the first `ldd --version` line names, or a musl loader when
    that line names no glibc."""

    family: Literal["glibc", "musl", "unknown"]
    version: str | None


class PythonEnv(_Model):
    """One Python 3.10+ interpreter: the `path` the probe ran, its `version`, the
    `tag` the bundle wrapper derives from its version, machine, and libc, whether
    it finds `torch`, and whether it came from `PATH` or
    `~/.conda/environments.txt`."""

    path: str
    version: str
    tag: str
    torch: bool
    source: Literal["path", "conda"]


class Partition(_Model):
    """One Slurm partition as `sinfo` lists it. `default` marks the partition sinfo
    stars, `time_limit_min` is None when unlimited, and `arch` lists the CPU
    architectures of its nodes."""

    name: str
    available: bool
    default: bool
    time_limit_min: int | None
    nodes: int
    gres: str
    arch: list[str]


class Association(_Model):
    """One `sacctmgr` association of the user: an account, the partition it is
    limited to or None for every partition, its QOS names, and whether its account
    is the user's `DefaultAccount`."""

    account: str
    partition: str | None
    qos: list[str]
    default_qos: str | None
    default: bool


class SchedulerFacts(_Model):
    """`kind` is `slurm` when `sinfo` answered within 10 s, and every other field is
    empty or None for `none` except `sinfo_stderr`, the first line `sinfo` printed
    when it failed, or `sinfo: not found on PATH`."""

    kind: Literal["slurm", "none"]
    sinfo_stderr: str | None
    version: str | None
    cluster: str | None
    partitions: list[Partition]
    associations: list[Association]
    min_job_age_s: int | None


class Mount(_Model):
    """One mount as the login node sees it. Sizes are 0 for a mount the user cannot
    write. `shared_fs` is a hint from the fstype and source, which the user
    confirms."""

    target: str
    fstype: str
    source: str
    size_bytes: int
    avail_bytes: int
    writable: bool
    shared_fs: bool


class Tools(_Model):
    """Whether `command -v` finds each tool on the login node. `qsub`, `flux`, and
    `bsub` hint at PBS, Flux, or LSF, which prism remote does not support."""

    base64: bool
    tar: bool
    fio: bool
    git: bool
    nvidia_smi: bool
    qsub: bool
    flux: bool
    bsub: bool


class Transport(_Model):
    """Whether random bytes sent base64 in the script came back intact on stdout."""

    roundtrip_ok: bool
    bytes: int


class Facts(_Model):
    """What a probe found on a login node, with the access argv it ran through and
    the `--workdir` it checked, which is None without one. `home` comes from
    `getent passwd`, never `$HOME`. `pythons` keeps 3.10+ interpreters in probe
    order, one per realpath. `env_dirs` holds the variables that are set."""

    schema_: Literal["prism.facts/v1"] = Field(default="prism.facts/v1", alias="schema")
    access_argv: list[str]
    workdir: str | None
    host: str
    user: str
    home: str
    os: str
    arch: str
    libc: Libc
    pythons: list[PythonEnv]
    modules: list[str]
    scheduler: SchedulerFacts
    mounts: list[Mount]
    env_dirs: dict[str, str]
    tools: Tools
    gpus: int | None
    transport: Transport
    warnings: list[str]


def probe(access: Access, workdir: str | None) -> Facts:
    """Run the read-only probe on the login node through `access` and return its
    facts, checking `workdir`'s mount when it is set.

    For `via: ssh`, it also runs `ssh -G` here and warns when the expanded
    ControlPath is longer than `CONTROLPATH_MAX` bytes. Raises what `run_step`
    raises: `EnvUnsupportedError` kind `missing_dependency` (exit 3) at `access` or
    `access.setup` when the login node is not reached, and `ScenarioError` kind
    `io_error` (exit 4) at `remote.probe` when the probe fails there. Raises
    `IoError` kind `io_error` (exit 4) from `read_script` when this host cannot
    read `probe.sh`."""
    payload = os.urandom(ROUNDTRIP_BYTES)
    step = run_step(
        access,
        "probe",
        read_script("probe.sh"),
        [base64.b64encode(payload).decode()],
        access.timeout_s,
    )
    facts = parse_probe(
        step.lines,
        access_argv=access.argv(),
        workdir=workdir,
        sent_sha256=hashlib.sha256(payload).hexdigest(),
    )
    path = ssh_controlpath(access) if isinstance(access, SshAccess) else None
    size = 0 if path is None else len(os.fsencode(path))
    if size <= CONTROLPATH_MAX:
        return facts
    warning = (
        f"ControlPath expands to {size} bytes; keep it at or below {CONTROLPATH_MAX}"
    )
    return facts.model_copy(update={"warnings": [*facts.warnings, warning]})


def parse_probe(
    lines: Sequence[str],
    *,
    access_argv: list[str],
    workdir: str | None,
    sent_sha256: str,
) -> Facts:
    """Return the `Facts` that `probe.sh` output `lines` describe, with
    `access_argv` and `workdir` echoed. Lines with an unknown key or the wrong field
    count are skipped. It never raises on probe output.

    Warnings, in order: a round trip whose echoed bytes or digest differ from
    `sent_sha256`, a failed `sacctmgr` call, which also empties `associations`, a
    login node without `findmnt` or whose `findmnt` failed, whose `mounts` are
    unknown and so empty, a failed `scontrol show node`, whose partitions' `arch`
    are unknown and so empty, and a `workdir` whose longest-prefix mount has
    `shared_fs` false. `gpus` is null unless `nvidia-smi -L` exited 0."""
    rows: dict[str, list[list[str]]] = defaultdict(list)
    for line in lines:
        key, _, rest = line.partition("\t")
        rows[key].append(rest.split("\t"))
    uname = rows["uname"][0] if rows["uname"] else ["", ""]
    scheduler, sacctmgr_rc = _scheduler(rows)
    mounts = _mounts(rows)
    tools = _tools(rows)
    roundtrip_ok, echoed = _roundtrip(rows, sent_sha256)
    return Facts(
        access_argv=access_argv,
        workdir=workdir,
        host=_first(rows, "host"),
        user=_first(rows, "user"),
        home=_first(rows, "home"),
        os=uname[0],
        arch=uname[-1],
        libc=_libc([row[0] for row in rows["ldd"]]),
        pythons=_pythons(rows["python"]),
        modules=[m[0] for m in rows["module"] if _MODULE.fullmatch(m[0])],
        scheduler=scheduler,
        mounts=mounts,
        env_dirs={row[0]: row[1] for row in rows["env"] if len(row) == 2},
        tools=tools,
        gpus=sum(row[0].startswith("GPU ") for row in rows["gpu"])
        if _first(rows, "gpu_rc") == "0"
        else None,
        transport=Transport(roundtrip_ok=roundtrip_ok, bytes=len(echoed)),
        warnings=_warnings(rows, roundtrip_ok, sacctmgr_rc, mounts, workdir),
    )


def _tools(rows: dict[str, list[list[str]]]) -> Tools:
    found = {row[0] for row in rows["tool"]}
    return Tools(
        base64="base64" in found,
        tar="tar" in found,
        fio="fio" in found,
        git="git" in found,
        nvidia_smi="nvidia-smi" in found,
        qsub="qsub" in found,
        flux="flux" in found,
        bsub="bsub" in found,
    )


def _warnings(
    rows: dict[str, list[list[str]]],
    roundtrip_ok: bool,
    sacctmgr_rc: int,
    mounts: list[Mount],
    workdir: str | None,
) -> list[str]:
    """Return the probe warnings in the order `parse_probe` documents."""
    warnings = []
    if not roundtrip_ok:
        warnings.append("stdout round trip failed; check login-shell output")
    if sacctmgr_rc:
        warnings.append(
            f"sacctmgr failed (exit {sacctmgr_rc}); if the site needs --account, "
            "add it in sbatch_extra"
        )
    check = "check that each target and the workdir are on a shared filesystem"
    if rows["mounts_unknown"]:
        warnings.append(
            f"the login node lacks findmnt, so its mounts are unknown; {check}"
        )
    if (rc := _first(rows, "findmnt_rc")) not in ("", "0"):
        warnings.append(
            f"findmnt failed (exit {rc}), so the mounts are unknown; {check}"
        )
    if (rc := _first(rows, "node_rc")) not in ("", "0"):
        warnings.append(
            f"scontrol show node failed (exit {rc}), so the architectures of the "
            "compute nodes are unknown; check that install.python, or rank_python "
            "when set, runs on them"
        )
    if workdir is not None and (warning := workdir_warning(mounts, workdir)):
        warnings.append(warning)
    return warnings


def _first(rows: dict[str, list[list[str]]], key: str) -> str:
    return rows[key][0][0] if rows[key] else ""


def _libc(lines: list[str]) -> Libc:
    """Return glibc when the first line, which `ldd --version` prints, names it, with
    the version that ends that line, as in `ldd (GNU libc) 2.34`. Otherwise return
    musl when any line names it, with the version of the line `Version 1.2.4` that
    musl's ldd or loader prints. The probe prints the lines of each musl loader
    after ldd's, and a glibc host may have one installed."""
    if lines and re.search(r"glibc|gnu libc", lines[0], re.IGNORECASE):
        version = re.search(r"(\d+\.\d+)\s*$", lines[0])
        return Libc(family="glibc", version=version[1] if version else None)
    text = "\n".join(lines)
    if "musl" in text.lower():
        version = re.search(r"^Version (\S+)", text, re.MULTILINE)
        return Libc(family="musl", version=version[1] if version else None)
    return Libc(family="unknown", version=None)


def _pythons(rows: list[list[str]]) -> list[PythonEnv]:
    """Return one entry per realpath, the first one probed, for each Python 3.10+
    candidate row `source, path, version, tag, realpath, torch`."""
    pythons, seen = [], set()
    for row in rows:
        if len(row) != 6 or row[0] not in ("path", "conda"):
            continue
        source, path, version, tag, realpath, torch = row
        try:
            parts = tuple(int(p) for p in version.split("."))
        except ValueError:
            continue
        if parts < _MIN_PYTHON or realpath in seen:
            continue
        seen.add(realpath)
        pythons.append(
            PythonEnv(
                path=path,
                version=version,
                tag=tag,
                torch=torch == "True",
                source="path" if source == "path" else "conda",
            )
        )
    return pythons


def _scheduler(rows: dict[str, list[list[str]]]) -> tuple[SchedulerFacts, int]:
    """Return the scheduler facts and the first nonzero `sacctmgr` exit status, or
    0. Slurm counts only when `sinfo` exited 0."""
    if _first(rows, "sinfo_rc") != "0":
        return SchedulerFacts(
            kind="none",
            sinfo_stderr=_first(rows, "sinfo_stderr") or None,
            version=None,
            cluster=None,
            partitions=[],
            associations=[],
            min_job_age_s=None,
        ), 0
    config = {row[0]: row[1] for row in rows["config"] if len(row) == 2}
    min_age = config.get("MinJobAge", "").split()
    statuses = [_first(rows, "assoc_rc"), _first(rows, "user_rc")]
    sacctmgr_rc = next((int(rc) for rc in statuses if rc.isdigit() and rc != "0"), 0)
    return SchedulerFacts(
        kind="slurm",
        sinfo_stderr=None,
        version=config.get("SLURM_VERSION"),
        cluster=config.get("ClusterName"),
        partitions=_partitions(rows),
        associations=[] if sacctmgr_rc else _associations(rows),
        min_job_age_s=int(min_age[0]) if min_age and min_age[0].isdigit() else None,
    ), sacctmgr_rc


def _associations(rows: dict[str, list[list[str]]]) -> list[Association]:
    """Return the `sacctmgr` association rows, skipping one without four fields."""
    default_account = _first(rows, "default_account").strip()
    fields = [line.split("|") for (line,) in rows["assoc"]]
    return [
        Association(
            account=account,
            partition=partition or None,
            qos=[q for q in qos.split(",") if q],
            default_qos=default_qos or None,
            default=bool(default_account) and account == default_account,
        )
        for account, partition, qos, default_qos in (f for f in fields if len(f) == 4)
    ]


def _partitions(rows: dict[str, list[list[str]]]) -> list[Partition]:
    """Merge the `sinfo` rows of each partition, one per node configuration, into
    one entry: nodes summed, gres strings joined."""
    arch: dict[str, set[str]] = defaultdict(set)
    for row in rows["node_arch"]:
        if len(row) == 2:
            arch[row[0]].add(row[1])
    groups: dict[str, list[list[str]]] = {}
    for row in rows["partition"]:
        if len(row) == 5 and row[3].isdigit():
            groups.setdefault(row[0].rstrip("*"), []).append(row)
    return [
        Partition(
            name=name,
            available=group[0][1] == "up",
            default=group[0][0].endswith("*"),
            time_limit_min=_minutes(group[0][2]),
            nodes=sum(int(row[3]) for row in group),
            gres=",".join(dict.fromkeys(r[4] for r in group if r[4] != "(null)")),
            arch=sorted(arch[name]),
        )
        for name, group in groups.items()
    ]


def _minutes(limit: str) -> int | None:
    """Return a Slurm time limit, `[days-]hours:minutes:seconds`, `minutes:seconds`,
    `days-hours[:minutes]`, or `minutes`, in whole minutes, or None for `infinite`
    and any other text."""
    days, dash, clock = limit.rpartition("-")
    parts = clock.split(":")
    if not (days.isdigit() or not dash) or not all(p.isdigit() for p in parts):
        return None
    if dash:
        hours, minutes = int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    elif len(parts) == 3:
        hours, minutes = int(parts[0]), int(parts[1])
    else:
        hours, minutes = 0, int(parts[0])
    return int(days or 0) * 1440 + hours * 60 + minutes


def _mounts(rows: dict[str, list[list[str]]]) -> list[Mount]:
    """Return the `findmnt -rn -o TARGET,FSTYPE,SOURCE` rows, joined by target with
    the `space` rows of `writable, size avail`."""
    space = {row[0]: row[1:] for row in rows["space"] if len(row) == 3}
    mounts = []
    for (line,) in rows["mount"]:
        fields = line.split(" ")
        if len(fields) != 3:
            continue
        target, fstype, source = fields
        writable, sizes = space.get(target, ["0", ""])
        size, _, avail = sizes.partition(" ")
        mounts.append(
            Mount(
                target=_unescape(target),
                fstype=fstype,
                source=_unescape(source),
                size_bytes=int(size) if size.isdigit() else 0,
                avail_bytes=int(avail) if avail.isdigit() else 0,
                writable=writable == "1",
                shared_fs=is_shared(fstype, source),
            )
        )
    return mounts


def is_shared(fstype: str, source: str) -> bool:
    """Whether a mount of `fstype` from `source` is shared: a `SHARED_FSTYPES`
    type, or a `fuse.*` mount whose source names a host, as in `host:/export`."""
    return fstype in SHARED_FSTYPES or (
        fstype.startswith("fuse.") and bool(_HOST_SOURCE.match(source))
    )


def _unescape(text: str) -> str:
    """Undo the `\\xHH` escapes of `findmnt -r`, which writes a space as `\\x20` and
    each byte of a UTF-8 name on its own, so `café` arrives as `caf\\xc3\\xa9`. A
    name that is not UTF-8 gets U+FFFD so the facts document still serializes."""
    raw = re.sub(
        rb"\\x([0-9a-fA-F]{2})", lambda m: bytes([int(m[1], 16)]), text.encode()
    )
    return raw.decode(errors="replace")


def workdir_warning(mounts: list[Mount], workdir: str) -> str | None:
    """Return the warning for a `workdir` whose mount is not a shared filesystem,
    which compute nodes may not see, or None."""
    mount = mount_of(mounts, workdir)
    if mount is None or mount.shared_fs:
        return None
    return (
        f"workdir {workdir} is on {mount.fstype}, not a shared filesystem; "
        "compute nodes may not see it"
    )


def mount_of(mounts: list[Mount], path: str) -> Mount | None:
    """Return the mount whose target is the longest path prefix of `path`, or None
    when no target is."""
    holding = [
        m
        for m in mounts
        if path == m.target or path.startswith(m.target.rstrip("/") + "/")
    ]
    return max(holding, key=lambda m: len(m.target), default=None)


def _roundtrip(
    rows: dict[str, list[list[str]]], sent_sha256: str
) -> tuple[bool, bytes]:
    """Return whether the echoed payload and the digest the probe computed both
    match `sent_sha256`, and the echoed bytes."""
    try:
        echoed = base64.b64decode("".join(row[0] for row in rows["roundtrip"]))
    except binascii.Error:
        return False, b""
    digest = _first(rows, "roundtrip_sha256")
    ok = digest == sent_sha256 == hashlib.sha256(echoed).hexdigest()
    return ok, echoed
