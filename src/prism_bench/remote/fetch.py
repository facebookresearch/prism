# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism remote fetch`, which pulls a campaign's records, their side files, and
every attempt's markers and log tail as one base64 tar, and `extract_stream`, the
allowlisted extractor that treats every byte of it as untrusted
(docs/remote.md#fetch)."""

from __future__ import annotations

import base64
import binascii
import errno
import hashlib
import json
import os
import re
import secrets
import tarfile
import tempfile
import threading
from collections.abc import Collection, Mapping
from contextlib import suppress
from pathlib import Path
from typing import IO, Any, NoReturn, TypedDict

from pydantic import BaseModel, ConfigDict

from prism_bench.errors import ErrorKind, ScenarioError, load_model
from prism_bench.pathcheck import entries, failed, is_file, naming
from prism_bench.record import SIDE_PATH, RunRecord, SideFile, TeardownState
from prism_bench.remote.campaign import (
    Campaign,
    CampaignJob,
    campaign_path,
    campaign_specs,
    campaign_step,
    controlling,
    identity,
    invalid_record,
    kept_record,
    load_campaign,
    local_tail,
    site_access,
    write_campaign,
)
from prism_bench.remote.exec import StepCut, StepTimeout, int_line
from prism_bench.sites.profile import load_site

MEMBER_CAP = 16 * 2**20
STREAM_CAP = 256 * 2**20
# The most bytes of side files one fetch sends. The cluster gives side files at most
# this of what the markers and records it sends leave of STREAM_CAP, and the rest
# wait for a later fetch.
SIDE_CAP = 128 * 2**20
# The most side files one `wc -c` sizes on the cluster.
SIDE_BATCH = 1024
# STREAM_CAP as base64 with a line break every 76 chars is 346 MiB.
FETCH_MAX_BYTES = 358 * 2**20
# The most missing side file names that a fetch document and follow's warning can list.
NAMED = 100
_SIDE_FILE_CHUNK_BYTES = 2**20
_RECORD = re.compile(r"^(canary/)?records/[A-Za-z0-9._-]{1,120}\.json$")
_MARKER = re.compile(
    r"^(canary/)?jobs/[0-9a-f]{12}/attempts/(0|[1-9][0-9]*)/"
    r"(started|cancel|exit_code|log\.tail)$"
)
_RECORD_DIRS = ("records", "canary/records")


class _RecordView(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    scenario: str
    teardown: TeardownState | None = None
    side_files: list[SideFile] | None = None


class Extracted(TypedDict):
    """What `extract_stream` did: records written, members skipped, and the file
    names of the records it put in `quarantine/`."""

    fetched: int
    rejected: int
    quarantined: list[str]


def extract_stream(
    stream: IO[bytes],
    directory: Path,
    job_ids: Collection[str],
    replace: Mapping[str, str] | None = None,
    wanted: Mapping[str, str] | None = None,
    *,
    written: set[str] | None = None,
    allow_partial: bool = False,
) -> Extracted:
    """Write the allowed members of the tar `stream` under `directory`, one member
    at a time.

    A member is written only when it is a regular file whose name is a record,
    `(canary/)records/<name>.json`, a marker,
    `(canary/)jobs/<job_id>/attempts/<n>/<name>` for a `<name>` of `started`,
    `cancel`, `exit_code`, or `log.tail`, or a side file,
    `(canary/)records/<path>`. A side file is one that `wanted` maps to its sha256,
    or that a valid record earlier in the stream lists in `side_files` at a path
    `_side_files` allows. Every other member, and a side file whose sha256 differs
    from the one listed, is rejected and nothing is written for it. A record that
    is not a valid `RunRecord`, or names a job not in `job_ids`, goes to
    `quarantine/<name>`. Files are created with `O_EXCL`, and a file that is
    already there is kept, so a rerun after a fetch process that died writes
    only the rest, and a kept record does not count as fetched. The
    exceptions are a valid record whose member name is in `replace`, which takes
    the place of the local copy and counts as fetched when its sha256 differs, and a
    marker or side file, which takes the place of a local copy whose bytes
    differ, so a later fetch refreshes a log tail once the log grew, or a log
    tail an earlier PRISM cut short. It copies a side file from `stream` in
    chunks of 1 MiB under its sha256, and hashes a local copy the same way to
    compare it, so it makes no second whole copy of a side file. Add the member
    name of each record created or replaced to `written` when given.
    Raises `ScenarioError` kind `io_error` at
    `remote.fetch` when a side file's header size passes 256 MiB less 2 KiB, or
    the header size of a member that is neither a record nor a side file passes
    16 MiB. It checks the header before reading the member's data. It also
    raises that error when the stream passes 256 MiB or is not a tar. With
    `allow_partial`, a tar error ends extraction and keeps the whole members
    that preceded it."""
    result = Extracted(fetched=0, rejected=0, quarantined=[])
    listed = dict(wanted or {})
    pending = dict(replace or {})
    try:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for member in tar:
                record = _RECORD.match(member.name)
                marker = _MARKER.match(member.name)
                digest = None
                if record is None and marker is None:
                    digest = listed.get(member.name)
                if digest is not None:
                    limit = STREAM_CAP - 2048
                    if member.size > limit:
                        _fail(f"member {member.name} exceeds {limit} bytes")
                elif record is None and member.size > MEMBER_CAP:
                    _fail(f"member {member.name} exceeds 16 MiB")
                # The offset is already past this member's data.
                if tar.offset > STREAM_CAP:
                    _fail("the stream exceeds 256 MiB")
                if not member.isfile() or (
                    marker is None and record is None and digest is None
                ):
                    result["rejected"] += 1
                    continue
                file = tar.extractfile(member)
                path = directory / member.name
                if digest is not None:
                    assert file is not None
                    with file:
                        if not _write_side_file(directory, path, file, digest):
                            result["rejected"] += 1
                    continue
                data = file.read() if file else b""
                if marker is not None:
                    _refresh(path, data)
                    continue
                name = member.name.rsplit("/", 1)[1]
                run = _valid_record(data, job_ids)
                if run is None:
                    if _create(directory / "quarantine" / name, data):
                        result["quarantined"].append(name)
                    continue
                prefix = member.name.removesuffix(name)
                listed.update(
                    (prefix + f.path, f.sha256) for f in _side_files(name, run)
                )
                if member.name in pending:
                    received = hashlib.sha256(data).hexdigest()
                    if received == pending[member.name]:
                        continue
                    _replace(path, data)
                    pending[member.name] = received
                elif not _create(path, data):
                    continue
                result["fetched"] += 1
                if written is not None:
                    written.add(member.name)
    except tarfile.TarError as err:
        if not allow_partial:
            _fail(
                f"the stream is not a tar: {err}; kept the {result['fetched']} "
                "record(s) and the markers before the damage, and a rerun fetches "
                "the rest"
            )
    return result


def _write_side_file(
    directory: Path, path: Path, source: IO[bytes], digest: str
) -> bool:
    """Copy the side file `source` to `path` through a temp file in its nearest
    existing parent directory, in chunks of 1 MiB under a running sha256. This
    keeps the link on one filesystem when a records dir is a symlink to another.
    Return False, leaving nothing behind, when the sha256 differs from `digest`.
    Otherwise make `path` hold the copy's bytes, keeping a local file that already
    holds them, and return True."""
    parent = path.parent
    while parent != directory and not parent.is_dir():
        parent = parent.parent
    tmp = parent / f".{path.name}.{secrets.token_hex(4)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        received = hashlib.sha256()
        with os.fdopen(fd, "wb") as file:
            while chunk := source.read(_SIDE_FILE_CHUNK_BYTES):
                received.update(chunk)
                file.write(chunk)
                # `chunk :=` rebinds only after read returns (PEP 572), so without
                # this del the previous chunk stays referenced during the next read.
                del chunk
        if received.hexdigest() != digest:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(tmp, path)
        except FileExistsError:
            local = hashlib.sha256()
            with path.open("rb") as existing:
                while chunk := existing.read(_SIDE_FILE_CHUNK_BYTES):
                    local.update(chunk)
            if local.hexdigest() != digest:
                os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def _side_files(name: str, record: RunRecord | _RecordView) -> list[SideFile]:
    """Return the side files that `record`, the record file `name`, lists at a path
    that `runner._save` writes beside it: `<stem>.ranks.json.gz` or
    `<stem>-<family>/r<rank>-<phase>.json`, where `<stem>` is `name` without
    `.json` and `<family>` the record's scenario before its first dot. Raw paths
    count only when `<family>` is letters, digits, and `_`, so the last `-` of a
    raw dir splits it into one stem and family and two records never share a raw
    dir. So a side file never lands on another run's side file or makes a
    directory that the `records/*.json` glob reads as a record."""
    stem = name.removesuffix(".json")
    family = record.scenario.partition(".")[0]
    raw = None
    if re.fullmatch(r"[A-Za-z0-9_]+", family):
        raw = re.compile(re.escape(f"{stem}-{family}/r") + r"\d+-[^/]+\.json")
    return [
        f
        for f in record.side_files or []
        if f.path == f"{stem}.ranks.json.gz"
        or (raw is not None and raw.fullmatch(f.path))
    ]


def _valid_record(data: bytes, job_ids: Collection[str]) -> RunRecord | None:
    try:
        record = load_model(RunRecord, data)
    except ValueError:
        return None
    return record if record.job_id in job_ids else None


def _create(path: Path, data: bytes) -> bool:
    """Write `data` to a temp file beside `path`, then link it to `path`, which
    fails rather than replace a file, so a fetch process that dies never leaves
    half a file under the name a rerun skips. Return whether it created `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(data)
        os.link(tmp, path)
    except FileExistsError:
        return False  # fetched before, by an earlier fetch
    finally:
        tmp.unlink(missing_ok=True)
    return True


def _refresh(path: Path, data: bytes) -> None:
    """Create `path` with `data`, or put `data` in place of a copy that differs."""
    if not _create(path, data) and path.read_bytes() != data:
        _replace(path, data)


def _replace(path: Path, data: bytes) -> None:
    """Put `data` at `path` through a temp file and `os.replace`."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _fail(msg: str) -> NoReturn:
    raise ScenarioError(
        ErrorKind.IO_ERROR,
        "the remote step fetch failed",
        details=[{"loc": "remote.fetch", "msg": msg}],
    )


def fetch(campaign_dir: str) -> dict[str, Any]:
    """Run `prism remote fetch` and return `{"fetched", "skipped", "rejected",
    "quarantined", "missing", "missing_count", "deferred_side_files"}`, where
    `skipped` counts the remote records this campaign dir already holds,
    `missing` lists at most the first `NAMED` paths in sorted order, as
    `(canary/)records/<path>`, `missing_count` counts all side files that a
    record here lists and this campaign dir lacks, and `deferred_side_files`
    counts the records and side files left for a later fetch, with
    `warnings` when `campaign_step` gives any or the cluster could not enter a
    dir or write an attempt's log tail, or left out a record, marker, or side
    file too large to send.

    It runs `fetch.sh` with the record file names under `records/`,
    `canary/records/`, and `quarantine/`, less the records with `teardown`
    `pending`, whose cluster copy rank 0 writes again once teardown ends and
    which the cluster copy replaces. It sends the sha256 of each such record and
    of each attempt marker here, and the cluster skips the ones whose copy there
    has those bytes. It also asks for the side files that the records here list
    and this campaign dir lacks. The cluster offers only side files its walk
    lists as regular files. It sends the records, then the markers,
    in order while they fit in `STREAM_CAP`, counting each one's bytes and 2 KiB
    for its tar headers, then, when no record waits, of those side files and then
    the side files of each record it sends, the ones that fit in what is left, up
    to `SIDE_CAP`, stopping at the first that does not fit. A side file over
    `SIDE_CAP` goes alone if it fits in what is left and no earlier side file
    went. The rest wait for a later fetch. It leaves out a record or side file
    whose bytes and 2 KiB pass `STREAM_CAP`,
    side files beside such a record that fetch did not ask for, and a marker over
    `MEMBER_CAP`. It names each such record and marker and the first 100 such side
    files it reaches on `toolarge` lines. Fetch warns for each line whose size
    puts the member over its cap, and once more with the count of such side files beyond
    those named.
    For such a record fetch writes a note in `quarantine/` and lists it in
    `quarantined`, so the next fetch skips the record. If the accepted record
    lines outnumber the campaign's attempts, including canary attempts, fetch
    raises `io_error` at `remote.fetch` before writing a file.
    It reads at most 358 MiB of output, and passes the tar to `extract_stream`.
    A step that times out or ends early after `skipped` keeps the whole members
    that arrived, raises the step's error, and writes no `campaign.json`.
    Then it sets `log_tail` on each succeeded, failed, or lost job whose newest
    attempt's log tail is here,
    applies `kept_record`, sets `records` to the fetched record names, and sets
    `deferred_side_files` to the count of records and side files, and
    `deferred_markers` to the count of attempt markers, that the cluster offered
    and the caps left for a later fetch, so `next_action` names a fetch before the
    report while any is left. Each job keeps the
    `incomplete` of the last status until the next status compares the log tails
    here with the cluster's. Raises
    what `load_campaign`, `campaign_step`, `extract_stream`, `_records`, and
    `kept_record` raise, so output
    over 358 MiB is `io_error` at `remote.fetch` with msg `output exceeds <n> bytes`, a
    stream that is not base64 is `io_error` there and writes nothing, a missing
    or damaged count or skipped line is `io_error` there, and a campaign
    dir that does not own its remote dir, or that another process drives, is
    `context_conflict` at `--campaign`."""
    directory = campaign_path(campaign_dir)
    with controlling(directory):
        campaign = load_campaign(directory)
        records, pending = _records(directory)
        written: set[str] = set()
        skipped, result, warnings, deferred = _fetch_step(
            campaign, directory, records, pending, written
        )
        for name in sorted(written):
            records[name] = _read_view(directory / name)[0]
        missing = sorted(_missing(records, directory))
        jobs = [_with_log_tail(job, directory) for job in campaign.jobs]
        spec_of = campaign_specs(campaign, load_site(campaign.site))
        jobs = [kept_record(job, directory, spec_of) for job in jobs]
        updated = campaign.model_copy(
            update={"jobs": jobs, "records": sorted(records), **deferred}
        )
        if updated != campaign:
            write_campaign(updated, directory / "campaign.json")
    doc: dict[str, Any] = {
        "fetched": result["fetched"],
        "skipped": skipped,
        "rejected": result["rejected"],
        "quarantined": result["quarantined"],
        "missing": missing[:NAMED],
        "missing_count": len(missing),
        "deferred_side_files": deferred["deferred_side_files"],
    }
    if warnings:
        doc["warnings"] = warnings
    return doc


class _FetchSink:
    """Keep the fetch preamble and decode its tar into `stream` on the reader thread."""

    def __init__(self, stream: IO[bytes]) -> None:
        self.lines: list[bytes] = []
        self.complete = False
        self.error: binascii.Error | OSError | None = None
        self._stream = stream
        self._first = True
        self._closed = False
        self._carry = bytearray()
        self._lock = threading.Lock()

    def line(self, line: bytes) -> bool:
        """Take one line of the step's payload. Return False for each line up to
        and including the `skipped` line, the first `source` line among them,
        which the step keeps, and True for each line after it, which this
        decodes or, once closed or after an error, drops."""
        with self._lock:
            if self._closed or self.error is not None:
                return self.complete
            if self._first:
                self._first = False
                if line.startswith(b"source "):
                    return False
            if not self.complete:
                self.lines.append(line)
                self.complete = line.startswith(b"skipped ")
                return False
            self._carry.extend(line)
            if len(self._carry) >= 2**20:
                end = len(self._carry) // 4 * 4 - 4
                # Keep the last group until the next chunk or the end. Padding
                # earlier than that group must fail with the following data.
                if self._carry.find(b"=", 0, end) != -1:
                    self._decode(self._carry)
                else:
                    self._decode(self._carry[:end])
                del self._carry[:end]
            return True

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def _discard(self, error: binascii.Error | OSError) -> None:
        self.error = error
        # Closing a buffered file can retry a write that already failed.
        with suppress(OSError):
            self._stream.close()

    def _decode(self, data: bytearray) -> None:
        try:
            self._stream.write(base64.b64decode(data, validate=True))
        except (binascii.Error, OSError) as err:
            self._discard(err)

    def finish(self, *, allow_partial: bool) -> bool:
        """After closing the sink, decode the last groups and rewind if there is a tar."""
        if self.error is not None:
            return False
        if allow_partial:
            del self._carry[len(self._carry) // 4 * 4 :]
        self._decode(self._carry)
        if self.error is not None:
            return False
        try:
            has_tar = self._stream.tell() > 0
            self._stream.seek(0)
        except OSError as err:
            self._discard(err)
            return False
        return has_tar


def _fail_spool(
    err: OSError, where: str | None, failed: ScenarioError | None = None
) -> NoReturn:
    place = "" if where is None else f" in {where}"
    msg = (
        f"cannot write the fetched stream to a temporary file{place}: "
        f"{err.strerror or err} ({errno.errorcode.get(err.errno or 0, 'unknown errno')}); "
        "this campaign dir is unchanged"
    )
    if failed is not None:
        failed.details.insert(0, {"loc": "remote.fetch", "msg": msg})
        raise failed
    _fail(msg)


def _fetch_step(
    campaign: Campaign,
    directory: Path,
    records: dict[str, _RecordView],
    pending: dict[str, str],
    written: set[str],
) -> tuple[int, Extracted, list[str], dict[str, int]]:
    """Run `fetch.sh`, extract its tar into `directory`, and return the count of
    remote records it skipped, what the tar held, the step's warnings, one per
    dir the cluster could not list or enter, per log tail it could not write,
    and per named record, marker, or side file too large to send. One more
    warning counts the oversized side files beyond those named. It also returns
    `deferred_side_files` for the records and side files left for a later fetch
    and `deferred_markers` for the markers left, from the lines before
    `skipped`. Add each record member written to `written`.
    After decoding and extracting the tar, write a quarantine note for each
    record too large to send and append each new note's file name to
    `quarantined`. After a timeout or cut with a complete preamble and decodable
    base64, extract the whole members, write the notes, and re-raise the same error
    with the count of records kept. A temporary file that it cannot create or
    write raises kind `io_error` at `remote.fetch`, naming the file's directory,
    in a detail before the step's own error when the step failed too."""
    access, _ = site_access(load_site(campaign.site))
    have = [name.rsplit("/", 1)[1] for name in records if name not in pending]
    have.extend(
        p.name for p in entries(directory / "quarantine", ErrorKind.IO_ERROR, ".json")
    )
    # A path that fetch writes holds only [A-Za-z0-9._/-], so `:` ends it.
    held = [f"{path}:{digest}" for path, digest in sorted(pending.items())] + [
        f"{path}:{hashlib.sha256((directory / path).read_bytes()).hexdigest()}"
        for path in _markers(directory)
    ]
    wanted = {p: d for p, d in _missing(records, directory).items() if d is not None}
    stopped: StepTimeout | StepCut | None = None
    where: str | None = None
    try:
        where = tempfile.gettempdir()
        stream = tempfile.TemporaryFile()  # noqa: SIM115, the with below closes it
    except OSError as err:
        _fail_spool(err, where)
    with stream:
        sink = _FetchSink(stream)
        failed: ScenarioError | None = None
        try:
            warnings = campaign_step(
                access,
                "fetch",
                ("markers.sh", "fetch.sh"),
                campaign.remote_dir,
                identity(campaign),
                [
                    campaign.remote_dir,
                    *map(str, (MEMBER_CAP, STREAM_CAP, SIDE_CAP, SIDE_BATCH)),
                    *sorted(have),
                    "--",
                    *held,
                    "--",
                    *wanted,
                ],
                max_bytes=FETCH_MAX_BYTES,
                on_line=sink.line,
            ).warnings
        except ScenarioError as err:
            failed = err
            warnings = []
        finally:
            sink.close()
        if isinstance(sink.error, OSError):
            _fail_spool(sink.error, where, failed)
        if isinstance(failed, (StepTimeout, StepCut)):
            stopped = failed
        elif failed is not None:
            raise failed
        if stopped is not None and (not sink.complete or sink.error is not None):
            raise stopped
        skipped, deferred, too_large = _fetch_preamble(campaign, sink.lines, warnings)
        has_tar = sink.finish(allow_partial=stopped is not None)
        if isinstance(sink.error, OSError):
            _fail_spool(sink.error, where, stopped)
        if sink.error is not None:
            if stopped is not None:
                raise stopped
            _fail(
                f"the stream is not base64: {sink.error}; this campaign dir is unchanged"
            )
        extracted = Extracted(fetched=0, rejected=0, quarantined=[])
        if has_tar:
            ids = {job.job_id for job in campaign.jobs}
            extracted = extract_stream(
                stream,
                directory,
                ids,
                pending,
                wanted,
                written=written,
                allow_partial=stopped is not None,
            )
    for name, path, size in too_large:
        note = json.dumps({"path": path, "bytes": size, "max_bytes": STREAM_CAP - 2048})
        if _create(directory / "quarantine" / name, (note + "\n").encode()):
            extracted["quarantined"].append(name)
    if stopped is not None:
        stopped.details.insert(
            0,
            {
                "loc": "remote.fetch",
                "msg": f"kept {extracted['fetched']} new record(s), and the markers and "
                "side files that passed fetch's checks, of the members that arrived "
                "whole before the step ended; a rerun fetches the rest",
            },
        )
        raise stopped
    return skipped, extracted, warnings, deferred


def _fetch_preamble(
    campaign: Campaign, lines: list[bytes], warnings: list[str]
) -> tuple[int, dict[str, int], list[tuple[str, str, int]]]:
    head = 0
    record_cap = STREAM_CAP - 2048
    attempt_count = sum(job.attempt for job in campaign.jobs)
    too_large: list[tuple[str, str, int]] = []
    named_side_files = 0
    while head < len(lines) and lines[head].startswith(
        (b"unread ", b"untailed ", b"oldtail ", b"toolarge ")
    ):
        kind, raw = lines[head].split(b" ", 1)
        head += 1
        if kind == b"toolarge":
            count, _, raw = raw.partition(b" ")
            if not count.isdigit() or not raw.isascii():
                continue
            member = raw.decode()
            record = _RECORD.fullmatch(member)
            marker = _MARKER.fullmatch(member)
            root, _, relative = member.removeprefix("canary/").partition("/")
            if (
                record is None
                and marker is None
                and (root != "records" or not re.fullmatch(SIDE_PATH, relative))
            ):
                continue
            try:
                size = int(count)
            except ValueError:
                continue
            if size <= (MEMBER_CAP if marker is not None else record_cap):
                continue
            path = f"{campaign.remote_dir}/{member}"
            if record is not None:
                named = len(too_large) + 1
                if named > attempt_count:
                    _fail(
                        f"the cluster named {named} records too large to fetch, "
                        f"more than the {attempt_count} attempts of this campaign; "
                        "this campaign dir is unchanged"
                    )
                name = member.rsplit("/", 1)[1]
                warnings.append(
                    f"{path} holds {size} bytes, more than the {record_cap} "
                    "bytes that one fetch carries, so no fetch brings it; "
                    f"quarantine/{name} in this campaign dir notes it"
                )
                too_large.append((name, path, size))
            elif marker is not None:
                warnings.append(
                    f"{path} holds {size} bytes, more than the {MEMBER_CAP} bytes a "
                    "marker may hold, so this fetch left it out; the next fetch "
                    "tries it again"
                )
            else:
                named_side_files += 1
                warnings.append(
                    f"{path} holds {size} bytes, more than the {record_cap} bytes "
                    "that one fetch carries, so no fetch brings it; it stays missing"
                )
            continue
        path = f"{campaign.remote_dir}/{raw.decode(errors='replace')}"
        if kind == b"unread":
            warnings.append(f"cannot read {path}; the next fetch reads it again")
        elif kind == b"untailed":
            warnings.append(
                f"cannot read {path}/log into its log.tail, so the attempt reads"
                " as not fetched; the next fetch reads the log again"
            )
        else:
            warnings.append(
                f"cannot read {path}/log into its log.tail, so the attempt keeps"
                " the log.tail an earlier fetch wrote, which may lack the log's"
                " last lines; the next fetch reads the log again"
            )
    unnamed_side_files = (
        int_line(lines, head, "toolarge_side_files", "fetch") - named_side_files
    )
    deferred = {
        "deferred_side_files": int_line(
            lines, head + 1, "deferred_side_files", "fetch"
        ),
        "deferred_markers": int_line(lines, head + 2, "deferred_markers", "fetch"),
    }
    skipped = int_line(lines, head + 3, "skipped", "fetch")
    if unnamed_side_files > 0:
        warnings.append(
            f"{campaign.remote_dir} holds {unnamed_side_files} more side files over "
            f"the {record_cap} bytes that one fetch carries, so no fetch brings "
            "them; they stay missing"
        )
    return skipped, deferred, too_large


def _markers(directory: Path) -> list[str]:
    """Return the path of each attempt marker under `directory` that `_MARKER`
    allows, `(canary/)jobs/<job_id>/attempts/<n>/<name>`, sorted. Raises `IoError`
    naming a dir that cannot be listed, or a marker that cannot be stat'd, for an
    errno other than ENOENT or ENOTDIR."""
    io = ErrorKind.IO_ERROR
    paths = (
        str(marker.relative_to(directory))
        for d in ("jobs", "canary/jobs")
        for job in entries(directory / d, io)
        for attempt in entries(job / "attempts", io)
        for marker in entries(attempt, io)
        if is_file(marker, io)
    )
    return sorted(p for p in paths if _MARKER.match(p))


def _read_view(path: Path) -> tuple[_RecordView, str | None]:
    try:
        with naming(path):
            data = path.read_bytes()
        view = _RecordView.model_validate_json(data)
    except ValueError:
        raise invalid_record(path) from None
    digest = hashlib.sha256(data).hexdigest() if view.teardown == "pending" else None
    return view, digest


def _records(directory: Path) -> tuple[dict[str, _RecordView], dict[str, str]]:
    """Return the view of each fetched record by its name,
    `(canary/)records/<name>.json`, and the sha256 of each pending record. A view
    reads only the scenario, teardown state, and side files of a record. A
    record fetched during teardown has `teardown` `pending`, and one written
    before PRISM recorded `teardown` reads null and is never pending. Raises
    `IoError` naming a records dir that cannot be listed for an errno other than
    ENOENT or ENOTDIR, and `validation` at `record` when it refuses a view."""
    records: dict[str, _RecordView] = {}
    pending: dict[str, str] = {}
    for d in _RECORD_DIRS:
        for path in entries(directory / d, ErrorKind.IO_ERROR, ".json"):
            name = f"{d}/{path.name}"
            records[name], digest = _read_view(path)
            if digest is not None:
                pending[name] = digest
    return records, pending


def _missing(records: dict[str, _RecordView], directory: Path) -> dict[str, str | None]:
    """Return each side file that one of `records` lists and `directory` lacks, as
    `(canary/)records/<path>`, with its sha256, or with None when `_side_files`
    does not allow `<path>`, so no fetch brings it. Scan each directory with
    listed side files once. Raise `IoError` naming a dir that cannot be listed
    for an errno other than ENOENT or ENOTDIR."""
    missing: dict[str, str | None] = {}
    by_dir: dict[Path, dict[str, str]] = {}
    for name, record in records.items():
        file_name = name.rsplit("/", 1)[1]
        prefix = name.removesuffix(file_name)
        allowed = {f.path for f in _side_files(file_name, record)}
        for f in record.side_files or []:
            member = prefix + f.path
            safe = f.path in allowed
            missing[member] = f.sha256 if safe else None
            if safe:
                path = directory / member
                by_dir.setdefault(path.parent, {})[path.name] = member
    for parent, names in by_dir.items():
        try:
            with os.scandir(parent) as found:
                for entry in found:
                    if entry.name not in names:
                        continue
                    try:
                        present = entry.is_file()
                    except OSError:
                        present = is_file(parent / entry.name, ErrorKind.IO_ERROR)
                    if present:
                        del missing[names[entry.name]]
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as err:
            raise failed(ErrorKind.IO_ERROR, "list", parent, err) from None
    return missing


def _with_log_tail(job: CampaignJob, directory: Path) -> CampaignJob:
    """Return `job` with `log_tail` set when it finished or was lost and its
    newest attempt's log tail is under `directory`."""
    tail = local_tail(directory, job)
    if job.state in ("succeeded", "failed", "lost") and tail.is_file():
        return job.model_copy(update={"log_tail": str(tail)})
    return job
