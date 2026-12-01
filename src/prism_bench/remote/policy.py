# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""CPU policy readings: `PolicyDoc`, the `prism.cpu_policy/v1` document that a
site's `cpu_policy.collector` prints for one node, `Collector`, which `prism
remote status` and `prism remote follow` use to run the collector around each
job in the background and keep what it gave as a `PolicyReading` in the
campaign dir, and `load_readings`, which reads them back for `prism report`
(docs/remote.md#cpu-policy)."""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import threading
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    model_validator,
)

from prism_bench.dist.nodelist import expand
from prism_bench.errors import EnvUnsupportedError, load_json
from prism_bench.evidence import epoch_ns
from prism_bench.remote.exec import run_child
from prism_bench.sites.profile import CpuPolicy

When = Literal["first", "last"]
Outcome = Literal["ok", "failed", "timed out", "invalid"]

NODE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,252}$")
"""A node name PRISM passes to the collector and names a reading's dir by, at
most 253 characters, the longest DNS name (RFC 1035 section 2.3.4 with the
trailing dot left out)."""

# The formats of the four cgroup v2 files a level holds
# (Documentation/admin-guide/cgroup-v2.rst): `cpu.max` is `$MAX $PERIOD` with
# `max` for no quota, each number above 0 as the kernel accepts no other,
# `cpu.max.burst` and `cpu.weight` one number, and `cpuset.cpus.effective` a
# list of CPUs and ranges, empty for none, each range low to high.
_FORMATS = {
    "cpu.max": re.compile(r"^(max|[1-9]\d*) [1-9]\d*$"),
    "cpu.max.burst": re.compile(r"^\d+$"),
    "cpuset.cpus.effective": re.compile(r"^(\d+(-\d+)?(,\d+(-\d+)?)*)?$"),
    "cpu.weight": re.compile(r"^\d+$"),
}
_DETAIL_CHARS = 2000
_WORKERS = 16


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class PolicyFile(_Model):
    """One cgroup file of a level: `exists`, whether the file is there, and
    `text`, its first line, null when the file exists but could not be read or
    does not exist."""

    exists: bool
    text: str | None

    @model_validator(mode="after")
    def _no_text_without_file(self) -> PolicyFile:
        if not self.exists and self.text is not None:
            raise ValueError("a file that does not exist has no text")
        return self

    @property
    def unreadable(self) -> bool:
        """Whether the file exists and its text could not be read."""
        return self.exists and self.text is None


class PolicyLevel(_Model):
    """One cgroup on the path from the host's root cgroup to a job's cgroup
    namespace root: its `path` from the host root, `/` for the root, `shared`,
    whether a populated cgroup other than the one on that path sits below it,
    null when the collector cannot tell, and its four files, each `text` in
    the file's own format."""

    path: str
    shared: bool | None
    cpu_max: PolicyFile = Field(alias="cpu.max")
    cpu_max_burst: PolicyFile = Field(alias="cpu.max.burst")
    cpuset_cpus_effective: PolicyFile = Field(alias="cpuset.cpus.effective")
    cpu_weight: PolicyFile = Field(alias="cpu.weight")

    @model_validator(mode="after")
    def _formats(self) -> PolicyLevel:
        if self.path != "/" and (
            not self.path.startswith("/")
            or self.path.startswith("//")
            or posixpath.normpath(self.path) != self.path
        ):
            raise ValueError(f"path {self.path!r} is not an absolute normal path")
        for name, form in _FORMATS.items():
            text = self.file(name).text
            if text is not None and not form.match(text):
                raise ValueError(
                    f"{name} {text!r} at {self.path} is not {form.pattern}"
                )
        text = self.cpuset_cpus_effective.text
        for item in filter(None, (text or "").split(",")):
            lo, _, hi = item.partition("-")
            if int(hi or lo) < int(lo):
                raise ValueError(f"cpuset.cpus.effective {text!r} has range {item}")
        return self

    def file(self, name: str) -> PolicyFile:
        """Return the file `name`, one of `cpu.max`, `cpu.max.burst`,
        `cpuset.cpus.effective`, and `cpu.weight`."""
        file: PolicyFile = getattr(self, name.replace(".", "_"))
        return file

    @property
    def files(self) -> list[PolicyFile]:
        """Return the level's four files."""
        return [self.file(name) for name in _FORMATS]

    @property
    def quota(self) -> dict[str, int | None] | None:
        """Return `cpu.max` as a record's `cpu_max` holds it: `quota_us` null for
        `max`, both null when the file is absent, as for a cgroup without the cpu
        controller, or None when the file exists unread."""
        if not self.cpu_max.exists:
            return {"quota_us": None, "period_us": None}
        text = self.cpu_max.text
        if text is None:
            return None
        quota, period = text.split()
        return {
            "quota_us": None if quota == "max" else int(quota),
            "period_us": int(period),
        }

    @property
    def burst_us(self) -> int | None:
        """Return `cpu.max.burst`, or None when the file is absent or unread."""
        text = self.cpu_max_burst.text
        return None if text is None else int(text)

    @property
    def cpuset_count(self) -> int | None:
        """Return the number of CPUs in `cpuset.cpus.effective`, or None when the
        file is absent or unread."""
        text = self.cpuset_cpus_effective.text
        if text is None:
            return None
        count = 0
        for item in filter(None, text.split(",")):
            lo, _, hi = item.partition("-")
            count += int(hi or lo) - int(lo) + 1
        return count


class PolicyDoc(_Model):
    """The `prism.cpu_policy/v1` document that a collector prints for `node`:
    `read_from` and `read_to`, a time at or before it read the first file and
    one at or after it read the last, on the node's wall clock, which PRISM
    converts to the record's clock, `identity`, an opaque map that names what
    the levels belong to, such as a container and its start time, which PRISM
    only compares for equality, `levels`, from the host's root cgroup down to
    the job's cgroup namespace root or on below it to the job's own cgroup,
    or to the job's own cgroup where the job sees every cgroup above it, and
    `root_inode`, the inode number of the last level's directory, null when
    the collector could not read it. `unchanged_since_ns`, optional, in ns
    since the Unix epoch on the node's wall clock, states that no limit the
    levels report, a level's `cpu.max`, `cpu.max.burst`, or
    `cpuset.cpus.effective`, has changed since then, and `stability_source`
    names the authority the collector took it from, such as a scheduler that
    fixes a job cgroup's limits for the job's life. PRISM trusts the statement
    and cannot check it. The two come together, and the time is at or before
    `read_to`."""

    schema_: Literal["prism.cpu_policy/v1"] = Field(alias="schema")
    node: str
    read_from: AwareDatetime
    read_to: AwareDatetime
    identity: dict[str, str | int] = Field(min_length=1)
    levels: list[PolicyLevel] = Field(min_length=1)
    root_inode: PositiveInt | None = None
    unchanged_since_ns: NonNegativeInt | None = None
    stability_source: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _ordered(self) -> PolicyDoc:
        if self.read_to < self.read_from:
            raise ValueError("read_to is before read_from")
        if (self.unchanged_since_ns is None) != (self.stability_source is None):
            raise ValueError("unchanged_since_ns and stability_source come together")
        if self.unchanged_since_ns is not None and self.unchanged_since_ns > epoch_ns(
            self.read_to
        ):
            raise ValueError("unchanged_since_ns is after read_to")
        return self


class PolicyReading(_Model):
    """One run of the collector, as `Collector` keeps it in
    `<campaign dir>/policy/<job_id>/<node>/<attempt>-<when>.json`: the job,
    its attempt, the node, `when`, `first` on the first poll that saw the
    attempt's nodes and `last` on the first that saw its exit code,
    `argv_sha256`, the sha256 of the site's collector argv as JSON, the times
    on this host around the run, `outcome`, `detail`, the exit status and
    stderr tail of a failed run or why the output is invalid, and `doc`, the
    output, present only when `outcome` is `ok`."""

    schema_: Literal["prism.cpu_policy_reading/v1"] = Field(alias="schema")
    job_id: str
    attempt: NonNegativeInt
    node: str
    when: When
    argv_sha256: str
    started_at: AwareDatetime
    finished_at: AwareDatetime
    outcome: Outcome
    detail: str | None
    doc: PolicyDoc | None

    @model_validator(mode="after")
    def _doc_when_ok(self) -> PolicyReading:
        if (self.outcome == "ok") != (self.doc is not None):
            raise ValueError("doc is present exactly when outcome is ok")
        if self.doc is not None and (problem := node_problem(self.doc, self.node)):
            raise ValueError(problem)
        return self


def node_problem(doc: PolicyDoc, node: str) -> str | None:
    """Return why `doc` is no reading of `node`, `node is not <node>`, or None
    when it names `node`. A reading's envelope and its document must name one
    node, both when `_collect` takes it and when `load_readings` reads it back,
    since a saved reading is input like any other. Raises nothing."""
    return None if doc.node == node else f"node is not {node}"


def argv_digest(collector: Sequence[str]) -> str:
    """Return the sha256 of the collector argv `collector` as JSON, which each
    reading keeps as `argv_sha256` and `prism report --site` compares with the
    site's `cpu_policy.collector`. Raises nothing."""
    return hashlib.sha256(json.dumps(list(collector)).encode()).hexdigest()


def job_nodes(marker: str | None) -> list[str]:
    """Return the node names of an attempt's `nodes` marker, a Slurm hostlist or
    one host name, or none when the marker is absent, malformed, or names a node
    outside `NODE`, since the cluster's text is untrusted. Raises nothing."""
    try:
        nodes = expand(marker or "")
    except ValueError:
        return []
    return nodes if all(NODE.match(n) for n in nodes) else []


def reading_path(
    directory: Path, job_id: str, attempt: int, node: str, when: When
) -> Path:
    """Return where the campaign dir `directory` keeps one reading, in a dir
    per node, so a node name of `NODE`'s 253 characters stays within a file
    name's 255 bytes."""
    return directory / "policy" / job_id / node / f"{attempt}-{when}.json"


Key = tuple[Path, str, int, str]
"""One node of one attempt: the campaign dir, the job id, the attempt, and the
node."""


class Collector:
    """Runs a site's collector in the background, so that no poll, submit, or
    other step waits on it. `start` queues the readings due and returns at
    once. Each run takes at most `timeout_s`, at most 16 run at a time, and
    each keeps its reading as `reading_path` names it as soon as it ends.
    `close`, which leaving a `with` block calls, starts no run once
    `timeout_s` has passed since the oldest run still going began, or since
    `close` began when none is, so it waits at most twice `timeout_s` and the
    7 s `run_child` takes to stop a run, and the readings it did not start stay
    due for the next collector. With `within_s`, no run starts once `within_s`
    seconds have passed since the collector was made, and a run that would end
    later times out then instead and writes no reading, so `close` returns by 7 s
    past that and the readings cut or not started stay due, `cut` names the
    readings cut, and `unstarted` those not started. A block left by Ctrl-C or a
    stop signal starts no run at all. A collector that fails, times out, or prints an
    invalid document gives a reading with that `outcome` and never raises."""

    def __init__(self, within_s: float | None = None) -> None:
        self._lock = threading.Lock()
        self._pool: ThreadPoolExecutor | None = None
        self._futures: list[Future[None]] = []
        self._wanted: dict[Key, list[When]] = {}
        self._claimed: set[tuple[Key, When]] = set()
        self._active: set[Key] = set()
        self._stop_at: float | None = None
        self._began: dict[Key, float] = {}
        self._timeout_s = 0.0
        self._deadline = None if within_s is None else time.monotonic() + within_s
        self._taken: list[PolicyReading] = []
        self._cut: list[tuple[str, int, str, When]] = []
        self._unstarted: list[tuple[str, int, str, When]] = []

    def __enter__(self) -> None:
        pass

    def __exit__(self, kind: type[BaseException] | None, *rest: object) -> None:
        if kind is not None and not issubclass(kind, Exception):
            # After Ctrl-C or a stop signal no queued run starts, and the
            # running ones end by their own timeout.
            with self._lock:
                self._stop_at = time.monotonic()
        self.close()

    def start(
        self,
        policy: CpuPolicy,
        directory: Path,
        attempts: Iterable[tuple[str, int, Sequence[str], bool]],
    ) -> None:
        """Queue each reading that the campaign dir `directory` lacks and no
        run of this collector holds, and return at once. `attempts` gives
        each job's newest attempt as `(job_id, attempt, nodes, exited)`: a
        `first` reading is due for each of its nodes, and once it exited, a
        `last` reading for each node, run after its `first`. No reading is
        taken again."""
        with self._lock:
            self._timeout_s = policy.timeout_s
            for job_id, attempt, nodes, exited in attempts:
                for node in nodes:
                    key = (directory, job_id, attempt, node)
                    wanted = self._wanted.setdefault(key, [])
                    for when in ("first", "last") if exited else ("first",):
                        path = reading_path(directory, job_id, attempt, node, when)
                        if (key, when) in self._claimed or path.exists():
                            continue
                        self._claimed.add((key, when))
                        wanted.append(when)
                    if wanted and key not in self._active:
                        self._active.add(key)
                        if self._pool is None:
                            self._pool = ThreadPoolExecutor(max_workers=_WORKERS)
                        future = self._pool.submit(self._run, policy, key)
                        self._futures.append(future)

    def _run(self, policy: CpuPolicy, key: Key) -> None:
        """Take the readings queued for `key`, one after the other, until none
        is left or `close` stops new runs."""
        directory, job_id, attempt, node = key
        when = self._next(key)
        while when is not None:
            own = time.monotonic() + policy.timeout_s
            due = own if self._deadline is None else min(own, self._deadline)
            try:
                reading = _collect(policy, job_id, attempt, node, when, due)
                if due < own and reading.outcome == "timed out":
                    # Its own timeout did not pass, so it stays due.
                    with self._lock:
                        self._cut.append((job_id, attempt, node, when))
                        self._drop(key)
                    return
                _write(reading, directory)
            except BaseException:
                with self._lock:
                    self._release(key)
                raise
            with self._lock:
                self._claimed.discard((key, when))
                self._taken.append(reading)
            when = self._next(key)

    def _next(self, key: Key) -> When | None:
        """Return the next reading queued for `key`, or None after releasing
        `key` when none is left or `close` stops new runs."""
        with self._lock:
            wanted = self._wanted[key]
            stops = [at for at in (self._stop_at, self._deadline) if at is not None]
            stopped = time.monotonic() >= min(stops, default=float("inf"))
            if wanted and not stopped:
                self._began[key] = time.monotonic()
                return wanted.pop(0)
            self._drop(key)
            return None

    def _drop(self, key: Key) -> None:
        """Release `key` and keep each reading still queued for it as not started,
        once, and not when it was cut. Called with the lock held."""
        _, job_id, attempt, node = key
        for when in self._wanted[key]:
            reading = (job_id, attempt, node, when)
            if reading not in self._cut and reading not in self._unstarted:
                self._unstarted.append(reading)
        self._release(key)

    def _release(self, key: Key) -> None:
        """Drop what is queued for `key`, so the next `start` queues it again.
        Called with the lock held."""
        self._claimed -= {(key, "first"), (key, "last")}
        self._wanted[key].clear()
        self._active.discard(key)
        self._began.pop(key, None)

    def close(self) -> list[PolicyReading]:
        """Wait for the runs, starting none once `timeout_s` has passed since
        the oldest run still going began, or since the call began when none
        is, or once `within_s` has, and return the readings taken, in the order
        they ended. A run that hangs ends no earlier than that, so no run starts
        after a hung one. Raises `OSError` when a reading could not be written."""
        with self._lock:
            if self._stop_at is None:
                begun = min([time.monotonic(), *self._began.values()])
                self._stop_at = begun + self._timeout_s
            pool = self._pool
        if pool is not None:
            pool.shutdown(wait=True)
        for future in self._futures:
            future.result()
        return list(self._taken)

    def cut(self) -> list[tuple[str, int, str, When]]:
        """Return each reading whose run was still going at `within_s` and so
        was stopped, as `(job_id, attempt, node, when)`, in the order the runs
        stopped."""
        with self._lock:
            return list(self._cut)

    def unstarted(self) -> list[tuple[str, int, str, When]]:
        """Return each reading queued that no run started, because `within_s` or
        the wait of `close` had passed, Ctrl-C or a stop signal stopped new runs,
        or a run before it for the same node was cut, as `(job_id, attempt, node,
        when)`, in the order they were dropped. Such a reading stays due."""
        with self._lock:
            return list(self._unstarted)


def _collect(
    policy: CpuPolicy, job_id: str, attempt: int, node: str, when: When, due: float
) -> PolicyReading:
    """Run the collector for `node` once, timing it out at the `time.monotonic()`
    instant `due`, and return its reading."""
    argv = [entry.replace("{node}", node) for entry in policy.collector]
    started = datetime.now(timezone.utc)
    outcome: Outcome = "failed"
    detail: str | None = None
    doc = None
    try:
        child = run_child(argv, b"", due, 2**20)
    except EnvUnsupportedError as err:
        detail = err.details[-1]["msg"]
    else:
        stderr = child.err.decode(errors="replace").strip()[-_DETAIL_CHARS:]
        if child.killed == "timeout":
            outcome, detail = "timed out", f"after {policy.timeout_s} s: {stderr}"
        elif child.killed is not None or child.rc != 0:
            detail = f"exit {child.rc}: {stderr}"
        else:
            try:
                doc = PolicyDoc.model_validate_json(child.out)
            except ValidationError as err:
                outcome, detail = "invalid", _first_error(err)
            else:
                outcome = "ok"
                if problem := node_problem(doc, node):
                    outcome, doc, detail = "invalid", None, problem
    return PolicyReading(
        schema="prism.cpu_policy_reading/v1",
        job_id=job_id,
        attempt=attempt,
        node=node,
        when=when,
        argv_sha256=argv_digest(policy.collector),
        started_at=started,
        finished_at=datetime.now(timezone.utc),
        outcome=outcome,
        detail=detail,
        doc=doc,
    )


def _first_error(err: ValidationError) -> str:
    first = err.errors()[0]
    loc = ".".join(str(part) for part in first["loc"])
    return f"{loc}: {first['msg']}"[:_DETAIL_CHARS]


def _write(reading: PolicyReading, directory: Path) -> None:
    """Write `reading` through a temp file and a rename, so a reader never sees
    half of it."""
    path = reading_path(
        directory, reading.job_id, reading.attempt, reading.node, reading.when
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(reading.model_dump_json(by_alias=True, indent=2) + "\n")
    tmp.replace(path)


def _saved(text: bytes) -> PolicyReading:
    """Return the reading that a saved file's `text` holds. A reading whose
    outcome is `ok` but whose document is not valid for it, such as one that
    names another node than its envelope (`node_problem`), loads as `_collect`
    keeps such output: `invalid`, with the first error as its detail and no
    document. Raises ValueError for text that holds no reading."""
    data = load_json(text)
    try:
        return PolicyReading.model_validate(data)
    except ValidationError as err:
        if not isinstance(data, dict) or data.get("outcome") != "ok":
            raise
        bad = data | {"outcome": "invalid", "detail": _first_error(err), "doc": None}
        return PolicyReading.model_validate(bad)


def load_readings(directories: Iterable[Path]) -> list[PolicyReading]:
    """Return the readings in each `policy` dir of `directories`, each file
    `<job_id>/<node>/<name>.json`, in path order, as `_saved` reads them, so a
    document that `_collect` would have kept as `invalid` loads as that.
    Skip a file that cannot be read, holds no `PolicyReading`, or that
    `reading_path` would not name for its own job, attempt, node, and `when`,
    which leaves its reading missing. Raises nothing."""
    found = []
    for directory in directories:
        for path in sorted(directory.glob("*/*/*.json")):
            try:
                reading = _saved(path.read_bytes())
            except (OSError, ValueError):
                continue
            home = reading_path(
                Path(), reading.job_id, reading.attempt, reading.node, reading.when
            )
            if home.relative_to("policy") == path.relative_to(directory):
                found.append(reading)
    return found
