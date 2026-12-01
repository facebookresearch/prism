# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`fio.job`, which runs each section of a packaged or user fio job file as one
phase, `read_job` and `fio_bytes`, which read the sections and size options of such
a file, `rank_population`, the bytes of the files one rank of such a file lays out,
`parse_fio_json`, which turns fio's json+ output into a rank's totals and
mergeable latency histograms, `parse_bw_log`, which places one job clone's
bandwidth log in time or names the `Unplaced` reason it cannot, `start_spans`,
which bounds each clone's start, and `io_window`, which builds a rank's IO window
from them."""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum
from functools import reduce
from pathlib import Path
from time import monotonic_ns
from typing import Any, ClassVar, NamedTuple

from pydantic import PositiveInt

from prism_bench.clock import wall_offset
from prism_bench.command import REAP_S
from prism_bench.errors import ErrorKind, ScenarioError, UsageError
from prism_bench.measure import Recorder, SpanKind, credit_seconds
from prism_bench.record import RANK_DIGITS, SIDE_NAME, WorkloadInfo, raw_file_name
from prism_bench.runner import retry_removal
from prism_bench.scenarios.base import (
    Check,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    VerifyContext,
    check_on_target,
)
from prism_bench.scenarios.child import _kill_environ
from prism_bench.source import read_shipped
from prism_bench.stats import Direction, DirectionShare, FioHistogram
from prism_bench.stops import held_stops
from prism_bench.storage.cache import CachePolicy, IoMode
from prism_bench.storage.faults import rmtree_missing_ok
from prism_bench.storage.posix import probe_direct

_log = logging.getLogger(__name__)
_JOBS_DIR = Path(__file__).resolve().parent.parent / "fio_jobs"
_PACKAGED_JOBS = ("full", "fast", "tiny")
_FIO_RUN = "PRISM_FIO_RUN"
# fio 3.41 backend.c reap_threads gives up on a job after FIO_REAP_TIMEOUT.
FIO_REAP_TIMEOUT_S = 300
# fio's time units, from fio 3.27 parse.c get_mult_time. A bare number is seconds.
_TIME_NS = {
    **dict.fromkeys(("", "s"), 10**9),
    **dict.fromkeys(("ms", "msec"), 10**6),
    **dict.fromkeys(("us", "usec"), 10**3),
    "m": 60 * 10**9,
    "h": 3600 * 10**9,
    "d": 86400 * 10**9,
}
_TIME = re.compile(r"([0-9]+)([a-z]*)")
# fio stamps a line at most 1 ms early (fio 3.27 stat.c LOG_MSEC_SLACK), but a
# clone's last line can sit a few ms before a whole second of the grid its other
# lines fix, since they can all be late, and still closes that second. A window that
# closes this close to the clone's end is its final window, which fio's sampler
# often misses, so a second without a line there is not a second without IO.
_STAMP_SLACK_MS = 100
# Every captured log stamps its lines within 1 ms of one grid (measured, fio 3.27).
# A fit line stamped at most this far past a grid point agrees on that grid. The
# 10 ms leaves room for a loaded sampler (a guess). It also bounds one error. A line stamped within it of 1000 ms late agrees, with every
# on-time line, on a grid up to this much earlier, which then wins by one line and
# puts that line a second late, leaving a second of 0 bytes before it.
_ON_TIME_MS = 10
# fio logs a line once its window has run within this many ms of 1000 (fio 3.27 and
# 3.41 stat.c LOG_MSEC_SLACK).
_LOG_MSEC_SLACK = 1
# fio can stamp a fit line up to this many ms before its whole second, 1 ms from
# LOG_MSEC_SLACK and 1 ms more when an early line starts the next window early
# (measured, fio 3.41). A grid that early lines set can lead the clone's start by it.
_EARLY_STAMP_MS = 2
# ASCII alone, as fio reads digits and unit letters, so no other digit and no
# letter that folds to one, such as the Kelvin sign, matches.
_SIZE = re.compile(r"([0-9]+)(?:([kmgtp])(i?b?))?", re.IGNORECASE | re.ASCII)
# Job-file options that would override what PRISM passes fio or change the
# bandwidth log that PRISM reads, each under the name fio gives it, with the reason.
_REJECTED = {
    **dict.fromkeys(
        ("directory", "filename", "opendir", "read_iolog", "replay_redirect"),
        "PRISM places fio's files",
    ),
    "name": "PRISM names each phase and its files by the job section's name",
    "group_reporting": "a merged entry's job_runtime is not the max over job clones",
    **dict.fromkeys(
        ("unlink", "unlink_each_loop"),
        "PRISM lays out fio's files and prepares their cache before the timed run, "
        "and fio's unlink removes them right after layout",
    ),
    **dict.fromkeys(
        (
            "write_bw_log",
            "log_avg_msec",
            "log_alternate_epoch",
            "log_alternate_epoch_clock_id",
            "per_job_logs",
            "log_store_compressed",
            "log_compression",
            "log_window_value",
            "bwavgtime",
        ),
        "PRISM sets fio's bandwidth log for the per-second buckets and start lag",
    ),
    "job_start_clock_id": "PRISM reads job_start on the wall clock",
}


# The characters that C's isspace names in the C locale, which fio's parser strips
# from the start of a job-file line and sscanf and strtoll skip before a number.
_BLANK = " \t\n\v\f\r"
# The characters that fio strips from the end of a job-file line and of an option's
# name, the ones that isspace or iscntrl names in the C locale (fio 3.41 parse.c
# `strip_blank_end`).
_END = " " + "".join(map(chr, range(32))) + "\x7f"
# fio reads a job file into a buffer of 8192 bytes a line at a time, so it reads a
# longer line as two (fio 3.41 init.c `__parse_jobs_ini`, `OPT_LEN_MAX`, measured).
_LINE_BYTES = 8191
_COMMENT = re.compile("[;#]")
# Blanks, then the digits that fio reads from a time that blanks lead.
_BLANK_TIME = re.compile(f"[{_BLANK}]+([0-9]+)")
_FLAG_HEX = re.compile(r"([+-]?)(?:0[xX])?([0-9a-fA-F]+)")
_FLAG_DEC = re.compile(r"([+-]?)([0-9]+)")
# The flags whose values PRISM reads, by their fio 3.41 `--cmdhelp` types: bool
# options, which fio refuses given alone, and options of an empty or bool value,
# which fio reads as 1 given alone.
_BOOLS = frozenset(
    {
        "buffered",
        "clat_percentiles",
        "create_on_open",
        "direct",
        "disable_clat",
        "fsync_on_close",
        "gtod_reduce",
        "overwrite",
        "stats",
    }
)
_SETS = frozenset({"refill_buffers", "time_based"})
# The options whose values PRISM reads with `fio_choice`.
_CHOICES = frozenset({"fallocate", "kb_base", "rw", "unified_rw_reporting", "verify"})
# The options whose values PRISM reads with `fio_count`.
_COUNTS = frozenset({"nrfiles", "numjobs"})
_READ = _BOOLS | _SETS | _CHOICES | _COUNTS
# fio 3.41 laid out the files of this many clones of the section that --section
# names, and refused numjobs=0 and numjobs=4089 with `maximum number of jobs
# reached` (measured).
_MAX_CLONES = 4088
# fio 3.41 aborted with `alloc_new_file: Assertion` on one clone of this many
# files, named by the default format, by `$filenum`, or all by one name, and on
# 4 clones of 80,000 and 4,088 clones of 74, and held 4 clones of 72,000 and 4,088
# of 70 (measured), so its file table holds fewer files than this (inferred).
_MAX_FILES = 300_000
_COUNT = re.compile(r"\+?(?:0[xX]([0-9a-fA-F]+)|([0-9]+))")
# Each alias that fio 3.41 `--cmdhelp` lists for an option that PRISM reads or
# refuses, with that option's name. fio applies whichever spelling comes last
# (checked with `--debug=parse`).
_ALIASES = {
    "blocksize": "bs",
    "log_max_value": "log_window_value",
    "log_unix_epoch": "log_alternate_epoch",
    "nr_files": "nrfiles",
    "readwrite": "rw",
    "timeout": "runtime",
}


def fio_flag(value: str) -> int | None:
    """Return the number that fio's `check_int` reads from `value`, one of the
    `_flag_parts` of the value of a flag such as `direct`, `stats`, or `time_based`
    (fio 3.41 parse.c). That is the number that leads `value`, after blanks and then
    an optional sign, in hex when `0x` or `0X` appears anywhere in `value` and in
    decimal otherwise, kept as a C int, so `0_0` and `0abc` read as 0, and `1_0`
    and ` 1` as 1. None when no number leads `value`, as for an empty value or one
    of blanks alone."""
    hexed = "0x" in value or "0X" in value
    number = (_FLAG_HEX if hexed else _FLAG_DEC).match(value.lstrip(_BLANK))
    if number is None:
        return None
    sign, digits = number.groups()
    digits = digits.lstrip("0")
    # More than 20 digits is at least 10**20, above 2**64 in either base, so the
    # number saturates below, and Python's int refuses a long decimal string
    # (sys.get_int_max_str_digits).
    n = 2**64 if len(digits) > 20 else int(digits or "0", 16 if hexed else 10)
    # sscanf reads the number as strtoul(3) does, which gives ULONG_MAX for a larger
    # one, and fio keeps its low 32 bits as an int (measured, fio 3.41 on glibc).
    n = 2**64 - 1 if n >= 2**64 else -n if sign == "-" else n
    return (n + 2**31) % 2**32 - 2**31


def _flag_parts(value: str) -> list[str]:
    """Return the parts of a flag's `value` that fio reads a number from with
    `check_int` (fio 3.41 parse.c `handle_option`): `value`, then, while the last
    part holds a `,`, else a `:`, else a `-`, what follows the first of them, each
    to the end of `value`. An empty part reads no number and ends the list."""
    parts = [value]
    while True:
        last = parts[-1]
        cut = next((i for d in ",:-" if (i := last.find(d)) >= 0), -1)
        if cut < 0 or cut == len(last) - 1:
            return parts
        parts.append(last[cut + 1 :])


def fio_choice(value: str) -> str:
    """Return the part of `value` that fio matches against the choices of an option
    it reads as a string, such as `rw`, `kb_base`, or `unified_rw_reporting`:
    `value` up to its first `,` or `:` (measured, fio 3.41)."""
    return value.split(",", 1)[0].split(":", 1)[0]


def fio_rw(options: Mapping[str, str]) -> str:
    """Return the `rw` of one section's options, which `read_job` keeps under that
    name for its alias `readwrite` too, else fio's default `read`, as `fio_choice`
    reads it (fio HOWTO, `rw`)."""
    return fio_choice(options.get("rw", "read"))


def fio_count(value: str) -> int | None:
    """Return `value` as fio reads a count such as `numjobs` or `nrfiles`, a whole
    number in ASCII decimal or `0x` or `0X` hex after optional blanks and a `+`, when it is
    below 2**32, since fio keeps a count in 32 bits. None for any other value, which
    fio refuses or reads otherwise."""
    count = _COUNT.fullmatch(value.lstrip(_BLANK))
    if count is None:
        return None
    hexed, decimal = count.groups()
    digits = (hexed or decimal).lstrip("0")
    # More than 10 digits is at least 2**32 in either base, and Python's int refuses
    # a long decimal string (sys.get_int_max_str_digits).
    if len(digits) > 10:
        return None
    n = int(digits or "0", 16 if hexed else 10)
    return n if n < 2**32 else None


_CLAT = "PRISM reads each clone's completion latency histogram from fio's json+"
# Job-file options whose value leaves out of fio's json+ output what PRISM reads,
# each with the test of a value that does so and the reason, for a value that
# `_value` passed. gtod_reduce runs its callback on each part of its value, which
# turns the histogram off for a part of 1 (fio 3.41 options.c
# `str_gtod_reduce_cb`).
_DROPS: dict[str, tuple[Callable[[str], bool], str]] = {
    "clat_percentiles": (lambda v: fio_flag(v) == 0, _CLAT),
    "disable_clat": (lambda v: fio_flag(v) == 1, _CLAT),
    "gtod_reduce": (lambda v: 1 in map(fio_flag, _flag_parts(v)), _CLAT),
    "stats": (lambda v: fio_flag(v) == 0, "PRISM reads each clone's statistics"),
    "unified_rw_reporting": (
        lambda v: fio_choice(v).lower() in ("mixed", "1"),
        "PRISM reads the reads and the writes of each clone apart",
    ),
}


def _value(where: str, named: str, key: str, eq: str, value: str) -> str:
    """Return the value that the job-file line at `where` gives option `key`, which
    the line names `named`, with `eq` the `=` after the name, empty when the line
    gives the name alone, and `value` what follows the `=`. That is `value`, or `1`
    for a flag of `_SETS` given alone, which fio reads as 1.

    Raises `UsageError` with kind `validation` (exit 2) where PRISM would read a
    flag, a choice, or a count otherwise than fio: for a value with a `$`, since fio
    replaces `${VAR}` and its `$` keywords, such as `$ncpus`, before it reads a
    value (fio 3.41 options.c `fio_option_dup_subs` and `fio_keyword_replace`,
    checked with `--debug=parse`), for a flag or a count with no value, which fio
    refuses but for a flag of `_SETS` given alone, for a flag with a part that
    `fio_flag` does not read as 0 or 1, since fio stores nothing from a part above 1
    of a bool option (fio 3.41, `max value out of range`), and for a count that
    `fio_count` does not read."""
    if key in _SETS and not eq:
        return "1"
    if key not in _READ:
        return value
    if "$" in value:
        raise UsageError(
            ErrorKind.VALIDATION,
            f"{where} sets {named}={value}, which holds a $ that fio may replace "
            "before it reads the value",
        )
    if key in _CHOICES:
        return value
    if not value:
        raise UsageError(
            ErrorKind.VALIDATION,
            f"{where} sets {named} with no value, but fio needs one",
        )
    if key in _COUNTS:
        if fio_count(value) is None:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"{where} sets {named}={value}, which PRISM does not read as a fio "
                "count",
            )
        return value
    for part in _flag_parts(value):
        if (n := fio_flag(part)) not in (0, 1):
            raise UsageError(
                ErrorKind.VALIDATION,
                f"{where} sets {named}={value}, but fio reads "
                f"{'no number' if n is None else n} from its part {part}, and PRISM "
                "reads each part of a flag only as 0 or 1",
            )
    return value


class FioParams(ParamsBase):
    """The params of `fio.job`."""

    job: str = "fast"
    """A packaged job, `full`, `fast`, or `tiny`, or the path of a fio job file."""
    keep: bool = False
    """Keep `<target>/prism-fio-<run_id>` and the files fio laid out in it."""
    node_sweep: PositiveInt | None = None
    """Nodes per measured sub-phase, or None for all. The runner reads it by name."""

    def tools(self) -> Mapping[str, str]:
        return {"fio": "fio"}


class FioSection(NamedTuple):
    """One job section of a fio job file: its `ramp_time` in ns, 0 when unset, and
    its options, each under the name `read_job` keeps it under and with the value it
    reads, the `global` options before it overlaid by its own. `fio_bytes` with its
    `kb_base` reads its `size` and `filesize` as fio does, or reads no size
    (`_rebase`)."""

    ramp_ns: int
    options: dict[str, str]


# The size options whose bytes PRISM reads, with `fio_bytes` and the `kb_base` of
# their section.
_SIZES = frozenset({"filesize", "size"})


def _rebase(options: dict[str, str], base: str, own: set[str]) -> None:
    """Keep each option of `_SIZES` in `options`, the options of one section, that
    its own lines, the ones that set `own`, did not set, as the bytes that
    `_named_bytes` reads from it with `base`, the `kb_base` of the global sections
    where the section starts, when `base` and the section's `kb_base` differ as
    `fio_bytes` reads them. fio reads a size with the `kb_base` of the section
    whose line sets it, the section's own wherever it stands in the section, else
    that of the global sections before it, and a later section keeps the bytes it
    read (measured, fio 3.41). So `fio_bytes` then reads each size option of
    `options` with its `kb_base` as fio does, or reads no size, as from any size of
    2**64 bytes or more, which fio keeps modulo 2**64, or from a rebased size of
    2**63 bytes or more."""
    if (fio_choice(options.get("kb_base", "1024")) == "1000") == (
        fio_choice(base) == "1000"
    ):
        return
    for key in (_SIZES & options.keys()) - own:
        if (n := _named_bytes(options[key], base)) is not None:
            options[key] = str(n)


def read_job(job: str) -> tuple[Path, dict[str, FioSection]]:
    """Return the job file `job` names and its sections other than `global`, in file
    order. A section inherits the options, `ramp_time` included, of the `global`
    sections before it. As in fio, a section is `global` when its name starts with
    `global`. As fio does, it reads each line, which only a newline ends, up to a
    NUL and then up to its first `;` or `#`, without the blanks at the start of what
    is left or the blanks and control characters at its end. Such a line that starts
    with `[` is a section header, and any other is an option. The option's name is
    what comes before its first `=`, less the blanks and control characters at its
    end, kept under the name of the option when `_ALIASES` lists it, and its value
    is what `_value` returns for what follows the `=`, with the blanks after it, or
    the bytes that `_rebase` keeps.

    Raises `IoError` kind `io_error` (exit 4) when a packaged job file cannot be
    read or is not UTF-8. Raises `UsageError` with kind `validation` (exit 2) when a
    `job` outside the packaged jobs cannot be read or is not UTF-8, when a line
    holds more than `_LINE_BYTES` bytes, which fio reads as two lines, when a
    section header names no section or
    one that fio cuts inside a character, when an option comes before any section,
    which fio refuses, when an option's name holds a `$`, which fio may replace
    before it reads the name, when the file has no section to run, when two
    sections share a name, since fio's `--section` runs every section of the name
    and reports their clones under it, when `_value` refuses a value, when
    `_time_ns` reads no time from a `ramp_time`, when the file sets `include`, since
    PRISM must see every option that places fio's files, when it sets an option of
    `_REJECTED`, for the reason that table gives, when a section's options, its own
    over the `global` ones, give an option of `_DROPS` a value that leaves out of
    fio's json+ what PRISM reads, or give `gtod_reduce` such a value at any point,
    give `numjobs` a count outside 1 to `_MAX_CLONES` or give its clones
    `_MAX_FILES` files or more, which fio does not run, when a section other than
    a global one has a name that makes `r<rank>-<section>.json`, its raw doc's
    name beside the record for a rank of `RANK_DIGITS` digits, no side file name
    (`SIDE_NAME`), and when it names a section `verify`,
    since each phase keeps its raw doc under its section's name and the verify
    stage keeps its own under `verify`.
    """
    path = _JOBS_DIR / f"{job}.fio" if job in _PACKAGED_JOBS else Path(job).resolve()
    if job in _PACKAGED_JOBS or path.is_relative_to(_JOBS_DIR):
        text = read_shipped(path)
    else:
        try:
            # Bytes, since a text read would turn a carriage return into a newline.
            text = path.read_bytes().decode()
        except (OSError, UnicodeDecodeError):
            raise UsageError(
                ErrorKind.VALIDATION,
                f"job {job!r} is neither a packaged job ({', '.join(_PACKAGED_JOBS)}) "
                "nor a readable file",
            ) from None
    section: str | None = None
    # The kb_base of the global sections where the current section starts, and the
    # options its own lines set.
    base, own = "1024", set[str]()
    ramp_ns = {"global": 0}
    options: dict[str, dict[str, str]] = {"global": {}}
    for lineno, line in enumerate(text.split("\n"), 1):
        where = f"{path}:{lineno}"
        if len(line.encode()) > _LINE_BYTES:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"{where} holds more than the {_LINE_BYTES} bytes that fio reads as "
                "one line",
            )
        # fio reads each line as a C string, which a NUL ends, cuts it at its first
        # `;` or `#`, and strips the blanks at its start and the blanks and control
        # characters at its end (fio 3.41 parse.c `strip_blank_end`, checked with
        # `fio --showcmd` and `--debug=parse`).
        line = _COMMENT.split(line.partition("\0")[0], maxsplit=1)[0]
        line = line.lstrip(_BLANK).rstrip(_END)
        if not line:
            continue
        if line[0] == "[":
            if section is not None:
                _rebase(options[section], base, own)
            # fio reads a line that starts with `[` as a section header and names
            # the section by the bytes after the `[`, at most 255 of them, less the
            # last, whatever it is (fio 3.41 init.c `__parse_jobs_ini`, checked with
            # `fio --showcmd`). It reads every section whose name starts with
            # `global` as global options, and its --section runs every section of
            # the name it gets, reporting their clones under that one name (fio
            # 3.27 init.c `__parse_jobs_ini` and `skip_this_section`).
            try:
                section = line.encode()[1:256][:-1].decode()
            except UnicodeDecodeError:
                raise UsageError(
                    ErrorKind.VALIDATION,
                    f"{where} names a section that fio cuts inside a character",
                ) from None
            if not section:
                raise UsageError(
                    ErrorKind.VALIDATION,
                    f"{where} names no section, but each section is a phase that "
                    "needs a name",
                )
            if section.startswith("global"):
                section = "global"
            elif section == "verify":
                raise UsageError(
                    ErrorKind.VALIDATION,
                    f"{where} names a section verify, but PRISM keeps the verify "
                    "stage's raw doc under that name",
                )
            elif not re.fullmatch(
                SIDE_NAME, raw_file_name(10**RANK_DIGITS - 1, section)
            ):
                raise UsageError(
                    ErrorKind.VALIDATION,
                    f"{where} names section [{section}], but PRISM writes each "
                    "section's raw doc beside the record as r<rank>-<section>.json, "
                    "so a section's name must be at most 103 ASCII letters, digits, "
                    "dots, underscores, or hyphens",
                )
            elif section in ramp_ns:
                raise UsageError(
                    ErrorKind.VALIDATION,
                    f"{where} repeats section [{section}], but fio's --section runs "
                    "every section of a name and reports them as one job, so they "
                    "cannot be separate phases; give each its own name",
                )
            else:
                ramp_ns[section] = ramp_ns["global"]
                options[section] = dict(options["global"])
            base, own = options["global"].get("kb_base", "1024"), set()
            continue
        if section is None:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"{where} sets an option before any section, which fio refuses",
            )
        # fio matches `include` as a line prefix and skips one character before the
        # file name, so `include=f` includes `f` too (fio 3.27 init.c
        # `__parse_jobs_ini`, checked with `fio --parse-only`).
        if line.startswith("include"):
            raise UsageError(
                ErrorKind.VALIDATION,
                f"{where} includes another file, but PRISM must see every option "
                "that places fio's files",
            )
        # fio strips the blanks and control characters after an option's name but
        # hands the option's reader its value with the blanks after the `=` (fio
        # 3.41 parse.c `get_option`).
        named, eq, value = line.partition("=")
        named = named.rstrip(_END)
        # fio replaces `${VAR}` and its `$` keywords in the whole line, the name
        # included (checked with `--debug=parse`).
        if "$" in named:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"{where} names an option {named}, whose $ fio may replace before it "
                "reads the name",
            )
        key = _ALIASES.get(named, named)
        if key in _REJECTED:
            raise UsageError(
                ErrorKind.VALIDATION, f"{where} sets {named}, but {_REJECTED[key]}"
            )
        value = _value(where, named, key, eq, value)
        own.add(key)
        # fio applies each gtod_reduce value that a section gets, a global
        # section's before it included, and a later 0 does not turn the histogram
        # back on, so the first value that turns it off stays.
        held = options[section].get(key, "0")
        if key != "gtod_reduce" or not _DROPS[key][0](held):
            options[section][key] = value
        if key == "ramp_time":
            ns = _time_ns(value)
            if ns is None:
                raise UsageError(
                    ErrorKind.VALIDATION,
                    f"{where} sets ramp_time={value}, which PRISM does not read as a "
                    "fio time",
                )
            ramp_ns[section] = ns
    if section is not None:
        _rebase(options[section], base, own)
    del ramp_ns["global"]
    if not ramp_ns:
        raise UsageError(ErrorKind.VALIDATION, f"{path} has no job section to run")
    for name in ramp_ns:
        merged = options[name]
        for key, value in merged.items():
            if key in _DROPS and _DROPS[key][0](value):
                raise UsageError(
                    ErrorKind.VALIDATION,
                    f"{path} section {name} sets {key}={value}, but {_DROPS[key][1]}",
                )
        clones = fio_count(merged.get("numjobs", "1"))
        files = fio_count(merged.get("nrfiles", "1"))
        assert clones is not None and files is not None  # `_value` read each count
        if not 1 <= clones <= _MAX_CLONES:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"{path} section {name} sets numjobs={merged['numjobs']}, but fio runs "
                f"1 to {_MAX_CLONES} clones of a section",
            )
        if clones * files >= _MAX_FILES:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"{path} section {name} names {clones * files:,} files, numjobs "
                f"{clones} times nrfiles {files}, but fio cannot hold {_MAX_FILES:,} "
                "files in one run",
            )
    return path, {name: FioSection(ramp_ns[name], options[name]) for name in ramp_ns}


def _strtoll(digits: str) -> int | None:
    """Return the decimal `digits` as a number, or None above LLONG_MAX, which
    strtoll(3) refuses with ERANGE, and fio with it (measured, fio 3.41)."""
    digits = digits.lstrip("0")
    # 19 digits hold LLONG_MAX, and Python's int refuses a long decimal string
    # (sys.get_int_max_str_digits).
    if len(digits) > 19:
        return None
    n = int(digits or "0")
    return None if n >= 2**63 else n


def _time_ns(value: str) -> int | None:
    """Return the fio time `value` in ns, or None when this parser does not read it.
    It reads a whole number in ASCII digits with an optional fio time unit, and a
    value that blanks lead, with no `0x` or `0X` in it, by the digits after the
    blanks, in seconds, since fio reads such a value without its unit, a job file's
    `ramp_time = 500ms` as 500 s (measured, fio 3.41). It reads no value with a `$`,
    which fio may replace first (`_value`), no number that `_strtoll` refuses, and
    no time of 2**64 us or more, which fio keeps modulo 2**64 (measured, fio
    3.41)."""
    if "$" in value:
        return None
    blanked = _BLANK_TIME.match(value)
    if blanked is not None:
        if "0x" in value.lower():
            return None
        digits, unit_ns = blanked[1], 10**9
    else:
        unit = _TIME.fullmatch(value.lower())
        if unit is None or unit[2] not in _TIME_NS:
            return None
        digits, unit_ns = unit[1], _TIME_NS[unit[2]]
    n = _strtoll(digits)
    if n is None or n * (unit_ns // 1000) >= 2**64:
        return None
    return n * unit_ns


def fio_bytes(value: str, kb_base: str = "1024") -> int | None:
    """Return the byte count of a fio size option such as `8M`, or None for a value
    this parser does not read, such as a percentage, a range, `${VAR}`, a digit or a
    unit letter outside ASCII, a count that `_strtoll` refuses, a size of 2**64
    bytes or more, which fio keeps modulo 2**64 (measured, fio 3.41), or a value
    that a blank leads, which fio reads without its unit, as it reads a job file's
    `size = 1m` as 1 byte (measured, fio 3.41). Under fio's default `kb_base=1024`,
    `K`, `Ki`, and `KB` mean 1024 and `KiB` means 1000, and a `kb_base` that
    `fio_choice` reads as `1000` swaps them (fio HOWTO, `kb_base`, and for `Ki`
    measured, fio 3.41). Raises nothing."""
    n = _named_bytes(value, kb_base)
    return None if n is None or n >= 2**64 else n


def _named_bytes(value: str, kb_base: str) -> int | None:
    """Return the bytes that `fio_bytes` reads from `value` with `kb_base`, or would
    read but for its bound of 2**64, else None."""
    size = _SIZE.fullmatch(value)
    if size is None:
        return None
    count, prefix, unit = size.groups()
    iec = (unit or "").lower() == "ib"
    base = 1024 if (fio_choice(kb_base) == "1000") == iec else 1000
    scale: int = base ** " kmgtp".index((prefix or " ").lower())
    n = _strtoll(count)
    return None if n is None else n * scale


def rank_population(job: str) -> int | None:
    """Return the bytes of the files that one rank of `job` lays out or creates,
    counting a file that several sections name once, at the largest size any of
    them gives it, since fio extends a short file and keeps a long one. A file holds
    its section's `filesize`, else its clone's `size` split over the clone's
    `nrfiles` files (fio HOWTO, `size` and `filesize`). Returns None when a
    section's file names or size are not plain values, as `_section_files` and
    `fio_bytes` read them. Raises `IoError` or `UsageError` as `read_job` does."""
    _, sections = read_job(job)
    files: dict[Path, int] = {}
    for name, section in sections.items():
        options = section.options
        paths = _section_files(Path("r"), name, section)
        filesize = options.get("filesize")
        size = fio_bytes(
            filesize or options.get("size", ""), options.get("kb_base", "1024")
        )
        if paths is None or size is None:
            return None
        nrfiles = fio_count(options.get("nrfiles", "1")) or 1
        each = size if filesize else size // nrfiles
        for path in paths:
            files[path] = max(files.get(path, 0), each)
    return sum(files.values())


@dataclass(frozen=True)
class FioRankPhase:
    """One rank's totals for one fio section: `nbytes` and `ops` over both
    directions, `hist` merged over both directions, `directions` with the share of
    each direction that ran IO, and `runtimes_ms`, `clone_bytes`, and `starts_ms`
    with each clone's `job_runtime`, bytes over both directions, and `job_start`,
    in `jobs[]` order. `job_start` is the wall time in ms at which the clone's
    measured IO began, after `ramp_time` (fio 3.36 libfio.c `reset_all_stats`). fio
    3.36 and later report it and earlier versions do not, so it is None there."""

    nbytes: int
    ops: int
    hist: FioHistogram
    directions: dict[Direction, DirectionShare]
    runtimes_ms: tuple[int, ...]
    clone_bytes: tuple[int, ...]
    starts_ms: tuple[int | None, ...]


def _clat(clat: Mapping[str, Any]) -> FioHistogram:
    return FioHistogram(
        bins={int(v): c for v, c in clat["bins"].items()},
        min_ns=clat["min"],
        max_ns=clat["max"],
        total_ns=clat["mean"] * clat["N"],
    )


def parse_fio_json(doc: Mapping[str, Any], section: str) -> FioRankPhase:
    """Return the totals of the `jobs[]` entries of fio json+ document `doc` whose
    `jobname` is `section`, one per job clone.

    It reads `io_bytes`, `job_runtime`, `job_start`, and `clat_ns`, never fio's
    `total_ios`, `bw`, `iops`, or `lat_ns`. `ops` is the sum of `clat_ns.N`, the
    IOs that completed after `ramp_time`, which `io_bytes` counts too. fio
    counts `total_ios` as it submits each IO and zeroes it when `ramp_time` ends,
    so `total_ios` leaves out the IOs in flight then (fio 3.41 ioengines.c
    `td_io_queue` and libfio.c `reset_all_stats`). fio reports `job_runtime` in
    integer ms. A direction with `clat_ns.N == 0` adds no histogram and no
    `directions` key. Raises `ScenarioError` with kind `scenario_error` (exit 4) when
    no entry is named `section`, when the section moved no read or write IO, and when
    its slowest clone ran under 1 ms, which is too short to time.
    """
    entries = [j for j in doc["jobs"] if j["jobname"] == section]
    if not entries:
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, f"fio reported no job {section}")
    directions: dict[Direction, DirectionShare] = {}
    for d in ("read", "write"):
        ran = [j[d] for j in entries if j[d]["clat_ns"]["N"] > 0]
        if ran:
            directions[d] = DirectionShare(
                bytes=sum(j[d]["io_bytes"] for j in entries),
                ops=sum(r["clat_ns"]["N"] for r in ran),
                latencies=reduce(
                    FioHistogram.merge, (_clat(r["clat_ns"]) for r in ran)
                ),
            )
    if not directions:
        raise ScenarioError(
            ErrorKind.SCENARIO_ERROR, f"fio job {section} moved no read or write IO"
        )
    runtimes_ms = tuple(j["job_runtime"] for j in entries)
    if max(runtimes_ms) == 0:
        raise ScenarioError(
            ErrorKind.SCENARIO_ERROR,
            f"fio job {section} ran under 1 ms, too short to time; raise its size",
        )
    clone_bytes = tuple(j["read"]["io_bytes"] + j["write"]["io_bytes"] for j in entries)
    return FioRankPhase(
        nbytes=sum(clone_bytes),
        ops=sum(s.ops for s in directions.values()),
        hist=reduce(FioHistogram.merge, (s.latencies for s in directions.values())),
        directions=directions,
        runtimes_ms=runtimes_ms,
        clone_bytes=clone_bytes,
        starts_ms=tuple(j.get("job_start") for j in entries),
    )


class CloneError(NamedTuple):
    """A job clone of one section that reported an error in fio's json+ output:
    `clone`, its index among the section's `jobs[]` entries, and its `error`,
    `first_error`, and `total_err`, each 0 where fio wrote none (fio 3.41 stat.c
    `show_thread_status_json`)."""

    clone: int
    error: int
    first_error: int
    total_err: int


def clone_errors(doc: Mapping[str, Any], section: str) -> list[CloneError]:
    """Return each job clone of `section` in fio json+ document `doc` whose `error`,
    `first_error`, or `total_err` is nonzero, in `jobs[]` order. fio 3.41 writes
    `error` for every clone and the other two fields only under `continue_on_error`
    (stat.c `show_thread_status_json`). Raises nothing."""
    errors = []
    entries = (
        entry for entry in doc.get("jobs", []) if entry.get("jobname") == section
    )
    for clone, entry in enumerate(entries):
        error = entry.get("error", 0)
        first_error = entry.get("first_error", 0)
        total_err = entry.get("total_err", 0)
        if error or first_error or total_err:
            errors.append(CloneError(clone, error, first_error, total_err))
    return errors


def _judge_clone_errors(
    ctx: RunContext, section: str, doc: Mapping[str, Any], verifies: bool
) -> tuple[ErrorKind, str] | None:
    """Judge the job clones of `section` in fio json+ document `doc`. When
    `verifies`, as `fio_verifies` says of the section, record each clone whose
    `error` or `first_error` is EILSEQ as wrong data of the phase, since fio 3.41
    returns EILSEQ for each verify mismatch (verify.c `verify_io_u`). fio also
    reports an IO call that fails with EILSEQ under that code (io_u.c
    `io_completed`, td_error.c `td_error_type`), so in a section that does not
    verify, EILSEQ is an errno like any other. Return the kind and words of the
    first clone that reports another errno, or no EILSEQ that counts as wrong data,
    with `scenario_error` for EMFILE or ENFILE, a client limit, and `io_error` for
    any other, or None when no clone fails the section."""
    check: Check | None = None
    failure = None
    for clone in clone_errors(doc, section):
        fields = []
        for name, code in (("error", clone.error), ("first_error", clone.first_error)):
            if code:
                fields.append(f"{name} {errno.errorcode.get(code, f'errno {code}')}")
        if clone.total_err:
            fields.append(f"total_err {clone.total_err}")
        words = ", ".join(fields)
        job = f"fio --section={section} job {clone.clone}"
        codes = (clone.error, clone.first_error)
        verify_failed = verifies and errno.EILSEQ in codes
        if verify_failed:
            check = check or ctx.check(section, unit="fio jobs")
            check.read(f"{job} failed its verify: {words}", lambda finding: finding)
        other = next(
            (
                value
                for value in codes
                if value and (not verifies or value != errno.EILSEQ)
            ),
            0,
        )
        if failure is None and (other or not verify_failed):
            kind = (
                ErrorKind.SCENARIO_ERROR
                if other in (errno.EMFILE, errno.ENFILE)
                else ErrorKind.IO_ERROR
            )
            failure = kind, f"{job} failed: {words}"
    return failure


class Unplaced(str, Enum):
    """Why PRISM cannot place a job clone's seconds in time. The value names it in
    `prism_unplaced` of the rank's raw output."""

    NO_LOG = "no_log"
    FEW_STAMPS = "few_stamps"
    NO_GRID = "no_grid"
    SECOND_GRID = "second_grid"
    OUT_OF_ORDER = "out_of_order"
    SKIPPED_SECOND = "skipped_second"
    BEFORE_RAMP = "before_ramp"
    AFTER_EXIT = "after_exit"
    BEFORE_JOB_START = "before_job_start"


class FioLog(NamedTuple):
    """One job clone's bandwidth log: `origin_ms`, the wall time in ms at which its
    first logged second began, and `bytes_per_s`, the bytes of each whole second
    from it."""

    origin_ms: int
    bytes_per_s: list[int]


def parse_bw_log(
    path: Path, runtime_ms: int, start_ms: int | None
) -> FioLog | Unplaced:
    """Return the bandwidth log `path` of one job clone whose `job_runtime` was
    `runtime_ms` from its start `start_ms`, the lower end of its span from
    `start_spans`, or from the log's origin when that is None, as fio writes it with
    `--log_avg_msec=1000 --log_unix_epoch=1`, or the reason it cannot place the
    clone: `no_log` when the file is missing, and with `start_ms`,
    `before_job_start` when a fit line is stamped less than 999 ms after it.
    Without `start_ms`, `few_stamps` when fewer than two fit stamps agree on any
    grid, `no_grid` when no grid has more than half of them or two grids tie,
    `second_grid` when two fit stamps off that grid agree with each other, and
    `skipped_second` when the next line after a fit line that does not agree skips a
    second. Then `out_of_order` when a fit line falls in a second that is not after
    the previous line's of its direction. Raises nothing.

    Each line is `time_ms, value, direction, block_size, offset`, with `value` a 1 s
    window's average in KiB/s. fio writes a line only for a window that moved data,
    after `ramp_time` (fio 3.27 stat.c `__add_samples`), and never more than fio's
    1 ms `LOG_MSEC_SLACK` before the window has run 1000 ms since the whole second of
    the clone's origin that the previous line of its direction fell in (stat.c
    `add_log_sample`). So a line can be stamped late but not early, except the last
    of each direction, which can close a partial window early. Every other line is a
    fit line. A read and a write line from one sample share a stamp (stat.c
    `__add_samples`), so stamps count, not lines. A fit stamp `s` agrees on the grid
    of whole seconds at phase `p` when `(s - p) % 1000 <= 10`, stamped at most 10 ms
    past it. The grid is the phase that the most fit stamps agree on, when they are
    at least two and more than half of the fit stamps, and no other phase has as
    many. A lone stamp looks on time however late it is, and when the stamps do not
    agree, a late line could set the grid, so the log cannot place the clone. Nor
    can it when two fit stamps that do not agree on the grid agree with each other,
    since they then fix a second grid. The origin is the last grid point 1000 ms or
    more before the first line. A fit line stamped `s` adds `value * 1024` bytes to
    second `(s - origin_ms) // 1000 - 1`, so a line stamped up to 999 ms late keeps
    its second. A last line adds to second `(s - origin_ms + 100) // 1000 - 1`, or
    nothing when that second is not after the previous line's of its direction,
    since it then closed a partial window. A fit line there would be stamped early
    on the grid, which fio never does, so the grid is wrong and the log cannot place
    the clone. On a grid later than the true one, a line on time for the true grid
    lands a second earlier than the late lines that agree, so late lines after
    on-time lines leave a second without a line right after the last on-time one. So
    when the next line of either direction after a fit line that does not agree
    skips a second, the log cannot place the clone. A second without a line holds 0
    when its window closed 100 ms or more before the clone ended. The window that
    closes as the clone ends is kept only when it has a line, since fio's sampler
    often misses it (measured, fio 3.27, a 2 s clone that logged one line), and
    `io_window` places the bytes it misses.

    fio stamps a line at the clone's start plus the whole ms since it, and logs it
    no earlier than 999 ms after the whole second of that time that the previous
    line of its direction fell in (fio 3.27 and 3.41 stat.c `__add_log_sample` and
    `add_log_sample`). It times each sample from the previous one, not from the
    start (fio 3.27 stat.c `__add_samples`), so a log's lines drift tens of ms
    against any grid. Every unplaced clone of 4-rank `job=tiny`
    runs had fit stamps more than 10 ms apart on their grid (measured, fio 3.27 and
    3.41). So with `start_ms` the origin is `start_ms` plus the least lateness of a
    fit line, which keeps each line in its own second. A line logged 1 ms early
    leaves the next window counted from the second before, so the next line can come
    2 ms early (measured, fio 3.41), and a line up to 10 ms before a whole second
    from `start_ms` counts as early on it. The least lateness is 249 ms for a clone
    whose lines began after 2.2 s without IO (measured, fio 3.41).
    """
    lines = _log_lines(path)
    if lines is None:
        return Unplaced.NO_LOG
    stamps = [stamp for stamp, _, _ in lines]
    last = _last_lines(lines)
    fit = {stamp for n, stamp in enumerate(stamps) if n not in last}
    phase: int | None = None
    if start_ms is not None:
        if any(q - start_ms < 1000 - _LOG_MSEC_SLACK for q in fit):
            return Unplaced.BEFORE_JOB_START
        lateness = ((q - start_ms + _ON_TIME_MS) % 1000 for q in fit)
        origin_ms = start_ms - _ON_TIME_MS + min(lateness, default=_ON_TIME_MS)
    else:
        agree = {
            p: sum((q - p) % 1000 <= _ON_TIME_MS for q in fit)
            for p in {q % 1000 for q in fit}
        }
        most = max(agree.values(), default=0)
        best = [p for p, count in agree.items() if count == most]
        if most < 2:
            return Unplaced.FEW_STAMPS
        if 2 * most <= len(fit) or len(best) > 1:
            return Unplaced.NO_GRID
        [phase] = best
        off = [q for q in fit if (q - phase) % 1000 > _ON_TIME_MS]
        if any((b - a) % 1000 <= _ON_TIME_MS for a in off for b in off if a != b):
            return Unplaced.SECOND_GRID
        first = min(stamps)
        origin_ms = first - 1000 - (first - phase) % 1000
    buckets: list[int] = []
    credited: dict[int, int] = {}
    fit_second, disagreed = -1, False
    for n, (stamp, value, ddir) in enumerate(lines):
        early_ms = _STAMP_SLACK_MS if n in last else 0
        second = (stamp - origin_ms + early_ms) // 1000 - 1
        if second <= credited.get(ddir, -1):
            if n not in last:
                return Unplaced.OUT_OF_ORDER
            continue
        if disagreed and second > fit_second + 1:
            return Unplaced.SKIPPED_SECOND
        if n not in last and phase is not None:
            fit_second, disagreed = second, (stamp - phase) % 1000 > _ON_TIME_MS
        credited[ddir] = second
        buckets.extend([0] * (second + 1 - len(buckets)))
        buckets[second] += value * 1024
    from_ms, end_ms = origin_ms, origin_ms + runtime_ms
    if start_ms is not None:
        from_ms, end_ms = max(origin_ms, start_ms), start_ms + runtime_ms
    buckets.extend([0] * ((end_ms - from_ms - _STAMP_SLACK_MS) // 1000 - len(buckets)))
    return FioLog(from_ms, buckets)


def log_start_bound(path: Path) -> int | None:
    """Return the wall time in ms before which the job clone whose bandwidth log is
    `path` began, or None when the log is missing or has no fit line. fio stamps a
    fit line at the clone's start, rounded down to whole ms, plus at least 999 ms
    (see `parse_bw_log`), so the clone began before its earliest fit stamp less
    998 ms. Raises nothing."""
    lines = _log_lines(path)
    if lines is None:
        return None
    last = _last_lines(lines)
    fit = [stamp for n, (stamp, _, _) in enumerate(lines) if n not in last]
    return min(fit) - 998 if fit else None


def _log_lines(path: Path) -> list[tuple[int, int, int]] | None:
    """Return each line of bandwidth log `path` as `(time_ms, value, direction)`, or
    None when the file is missing."""
    try:
        rows = [line.split(",") for line in path.read_text().splitlines()]
    except FileNotFoundError:
        return None
    return [(int(stamp), int(value), int(ddir)) for stamp, value, ddir, *_ in rows]


def _last_lines(lines: list[tuple[int, int, int]]) -> set[int]:
    """Return the index of the last line of each direction."""
    return set({ddir: n for n, (_, _, ddir) in enumerate(lines)}.values())


class FioWindow(NamedTuple):
    """One rank's IO for one fio section, as `Recorder.external` takes it: the
    earliest and latest `start_lag_ns` from the rank's t0 to the window's start, its
    `duration_ns`, `active_min_ns`, the least time the rank's IO can have lasted,
    and `bytes_per_s` counted from its start, with `unplaced`, the reason for each
    clone, by its index in `jobs[]`, whose seconds the window cannot place."""

    start_lag_ns: tuple[int, int]
    duration_ns: int
    active_min_ns: int
    bytes_per_s: list[int]
    unplaced: dict[int, Unplaced]


class FioDump(NamedTuple):
    """fio's status report for a SIGUSR1 that PRISM sent at `signaled_ns` on this
    host's wall clock: the report's `timestamp_ms` and each job clone's `job_runtime`,
    in `jobs[]` order."""

    signaled_ns: int
    timestamp_ms: int
    runtimes_ms: tuple[int, ...]


def start_spans(
    starts_ms: Sequence[int | None],
    runtimes_ms: Sequence[int],
    dump: FioDump | None,
    exit_wall_ns: int,
    log_bounds_ms: Sequence[int | None],
) -> list[tuple[int, int] | None]:
    """Return, for each job clone n with `job_start` `starts_ms[n]`, final
    `job_runtime` `runtimes_ms[n]`, and `log_start_bound` `log_bounds_ms[n]`, the
    wall times in ms at or after which and before which its measured IO began, or
    None when neither its `job_start` nor `dump` fixes them. `exit_wall_ns` is
    fio's exit on this host's wall clock. A span ends no later than the clone's log
    bound, and a span that the bound leaves empty is None.

    fio stamps `job_start` in whole ms, rounded down (fio 3.41 time.c
    `set_epoch_time`), so with one the span is `job_start` to 1 ms more. Without
    one, fio's status report reads the clock once for every clone after the signal,
    reports each clone's `job_runtime` as the whole ms from its start to that
    reading, and stamps `timestamp_ms` after it (fio 3.27 stat.c
    `__show_running_run_stats` and `__show_run_stats`). So the clone began after
    `signaled_ns` less its dumped `job_runtime` and 1 ms, and before `timestamp_ms`
    plus 1 ms less it. Before the clone's `ramp_time` ends, its `job_runtime` counts
    from its launch instead (fio 3.27 time.c `ramp_time_over`), and from a zeroed
    epoch for a clone fio has not launched, for example under `startdelay`. So the
    dump fixes a clone only when its final `job_runtime` up to the exit puts its
    start at or before the signal.

    Raises `ScenarioError` with kind `scenario_error` (exit 4) when such a clone's
    final `job_runtime` does not exceed its dumped one, since a report after a clone
    ends rewrites its `job_runtime` (fio 3.27 stat.c `__show_running_run_stats`).
    """
    spans: list[tuple[int, int] | None] = []
    for n, (start, ms, bound) in enumerate(zip(starts_ms, runtimes_ms, log_bounds_ms)):
        span = None
        if start is not None:
            span = (start, start + 1)
        elif dump is not None and exit_wall_ns - ms * 10**6 <= dump.signaled_ns:
            dumped = dump.runtimes_ms[n]
            if ms <= dumped:
                raise ScenarioError(
                    ErrorKind.SCENARIO_ERROR,
                    "fio's status report came after a job clone ended, which "
                    "rewrites its job_runtime",
                )
            span = (
                dump.signaled_ns // 10**6 - dumped - 1,
                dump.timestamp_ms + 1 - dumped,
            )
        if span is not None and bound is not None:
            span = (span[0], min(span[1], bound)) if span[0] < bound else None
        spans.append(span)
    return spans


def io_window(
    logs: Sequence[FioLog | Unplaced],
    runtimes_ms: Sequence[int],
    clone_bytes: Sequence[int],
    spans: Sequence[tuple[int, int] | None],
    ramp_ns: int,
    t0_wall_ns: int,
    exit_wall_ns: int,
) -> FioWindow:
    """Return one rank's IO window over its job clones, from clone n's log `logs[n]`,
    `job_runtime` `runtimes_ms[n]`, bytes `clone_bytes[n]`, and the span
    `spans[n]` from `start_spans`, where `t0_wall_ns` is the rank's t0 and
    `exit_wall_ns` fio's exit, both in ns on this host's wall clock.

    Clone n began within its span, or, without one, from its log's `origin_ms` to
    `origin_ms` plus 1 ms plus `_EARLY_STAMP_MS`, and ran for `runtimes_ms[n]`. The
    1 ms is there because fio stamps a line from the start rounded down to whole ms.
    The `_EARLY_STAMP_MS` is there because the origin sits on the grid of the log's
    fit stamps, which can lead the start by that much when the lines are early (see
    `parse_bw_log`). The window's end takes that margin so that the wall bound does
    not rest on the lines being on time. A clone whose start lies before t0 plus
    the section's `ramp_ns` is `before_ramp`, and one that would end after the exit
    is `after_exit`, and neither counts. Each clone began at or after t0
    plus `ramp_ns` and at or before the exit less its runtime, and within its span
    when it has one. The rank's IO began with its earliest clone, so the lag runs
    from the earliest of these lower ends to the earliest of the upper ends, each
    less t0. A log's origin bounds no start from below, since a line can be stamped
    any time after its window closes (fio 3.27 stat.c `add_log_sample`).

    When every clone has a start, the window runs from the earliest lower end of the
    clones' starts to the latest upper end plus that clone's runtime, or to the exit
    when that comes first, so it holds each clone's IO wherever in its span the clone
    began. When every clone's log also placed it, each clone's logged seconds count
    from its log's origin, which `parse_bw_log` puts no earlier than the lower end
    of its span when it has one, and go to the window's seconds they overlap, split
    in proportion. The bytes a clone's log misses, its `clone_bytes` less the sum
    of its seconds, go evenly to its time after its last logged second up to its
    end, since fio often logs no line for the window that closes as the clone ends.
    A clone whose log cannot place it leaves the rank without buckets, as a clone
    without a start does.

    When a clone has no start, as for a clone under 1 s without a span, which logs
    no line (measured, fio 3.27), the window is the longest of the clones' runtimes
    and the window of the clones that have a start. The lag's upper end is then the
    exit less the longest runtime, since that clone can end as late as the exit and
    the other clones' spans bound nothing about it. So every clone ends by t0 plus
    the lag's upper end plus the window, as the wall bound of docs/timing-protocol.md
    needs.

    The window can exceed the rank's true IO span by up to twice the widest start
    span, so `active_min_ns` gives the least that span can be. The rank's IO ran
    from its first clone's start to its last clone's end, which is at least the
    longest runtime, and at least the earliest end of the clone that ends last less
    the latest start of the clone that starts first, over the clones that have a
    start, with each start between the ends of that clone's lag. It is never above
    `duration_ns`. Raises nothing.
    """
    unplaced: dict[int, Unplaced] = {}
    starts: list[int | None] = []
    ends_ns: list[int] = []
    lags: list[tuple[int, int]] = []
    earliest_ends_ns: list[int] = []
    latest_starts_ns: list[int] = []
    ramp_end_ns = t0_wall_ns + ramp_ns
    for n, (log, ms, span) in enumerate(zip(logs, runtimes_ms, spans)):
        latest_ns = exit_wall_ns - ms * 10**6
        lag = (ramp_end_ns, latest_ns)
        if isinstance(log, Unplaced):
            unplaced[n] = log
        began = span
        if began is None and isinstance(log, FioLog):
            began = (log.origin_ms, log.origin_ms + 1 + _EARLY_STAMP_MS)
        if began is not None and began[1] * 10**6 <= ramp_end_ns:
            unplaced[n], began = Unplaced.BEFORE_RAMP, None
        elif began is not None and began[0] * 10**6 > latest_ns:
            unplaced[n], began = Unplaced.AFTER_EXIT, None
        elif span is not None:
            lag = (max(span[0] * 10**6, ramp_end_ns), min(span[1] * 10**6, latest_ns))
        starts.append(None if began is None else began[0])
        if began is not None:
            ends_ns.append(min((began[1] + ms) * 10**6, exit_wall_ns))
            earliest_ends_ns.append(lag[0] + ms * 10**6)
            latest_starts_ns.append(lag[1])
        lags.append(lag)
    lo_ns = min(lo for lo, _ in lags) - t0_wall_ns
    hi_ns = min(hi for _, hi in lags) - t0_wall_ns
    first_ms = min((start for start in starts if start is not None), default=0)
    window_ns = max(ends_ns) - first_ms * 10**6 if ends_ns else 0
    active_ns = max(
        max(runtimes_ms) * 10**6,
        max(earliest_ends_ns, default=0) - min(latest_starts_ns, default=0),
    )
    if None in starts:
        hi_ns = exit_wall_ns - max(runtimes_ms) * 10**6 - t0_wall_ns
        duration_ns = max(max(runtimes_ms) * 10**6, window_ns)
        return FioWindow(
            (lo_ns, max(lo_ns, hi_ns)),
            duration_ns,
            min(active_ns, duration_ns),
            [],
            unplaced,
        )
    window = (lo_ns, max(lo_ns, hi_ns)), window_ns, min(active_ns, window_ns)
    if unplaced:
        return FioWindow(*window, [], unplaced)
    buckets: list[int] = []
    for log, start, ms, nbytes in zip(logs, starts, runtimes_ms, clone_bytes):
        # The returns above take every clone without a start or a placed log.
        assert isinstance(log, FioLog) and start is not None
        origin_ns = (log.origin_ms - first_ms) * 10**6
        for k, logged in enumerate(log.bytes_per_s):
            at = origin_ns + k * 10**9
            credit_seconds(buckets, at, at + 10**9, logged)
        tail_ns = origin_ns + len(log.bytes_per_s) * 10**9
        clone_end_ns = (start + ms - first_ms) * 10**6
        if tail_ns < clone_end_ns:
            # A line is its window's average rate, and the lines can add up to a
            # little more than the clone moved (measured, fio 3.27).
            missed = max(0, nbytes - sum(log.bytes_per_s))
            credit_seconds(buckets, tail_ns, clone_end_ns, missed)
    return FioWindow(*window, buckets, unplaced)


class FioJob:
    """Run each section of a fio job file as one phase, timed by fio itself.

    Each phase runs one section with `fio --section`, in file order, and takes its
    bytes, ops, latency histogram, and IO window from fio's own output. Setup lays
    out every section's files, untimed, with `fio --create_only=1` in a directory
    per rank, except those of a write-only section with `create_on_open=1`, which
    fio creates inside the timed write. A job that PRISM cannot run raises
    `UsageError` (`validation`, exit 2), a `filename_format` that keeps a file on
    another mount below the target gives `context_conflict` (exit 2), a section
    with `direct=1` or `buffered=0` on a target that fails `probe_direct` raises
    `DirectIOUnsupported` (`direct_io_unsupported`, exit 3), a missing `fio` gives
    `missing_dependency` (exit 3), and a fio run raises `ScenarioError`
    (`scenario_error`, exit 4) if it exits nonzero, leaves live jobs, reports a
    forced exit of a job, or writes an output file PRISM cannot read, with the kind
    below when that file reports a job clone's error. If PRISM can read `runtime`
    and `startdelay` (0 when unset, its upper end for a range), the section also
    raises `ScenarioError` when fio runs past
    `startdelay + ramp_time + runtime` plus `FIO_REAP_TIMEOUT_S + REAP_S` seconds.

    PRISM does not check the data fio reads or writes, and `verify` does nothing for
    `fio.job`. To check content, add fio's own `verify=` options to the job file.
    After fio exits, in a section whose `verify` names a method other than `0` and
    `null`, or that sets `verify_pattern` and no `verify` (`fio_verifies`), each job
    clone whose `error` or `first_error` in fio's json+ output is EILSEQ, fio's verify
    failure, is wrong data of the phase, so the run fails with `verify_mismatch`,
    whether fio exited nonzero or, under `continue_on_error`, 0. fio also reports an
    IO call that fails with EILSEQ under that code, and PRISM cannot tell the two
    apart in such a section. A clone that reports another errno, or EILSEQ in any
    other section, fails the section with `io_error` (exit 4), or `scenario_error`
    for EMFILE or ENFILE, naming the section, the clone, and the errno.

    See the benchmark page.
    """

    name: ClassVar[str] = "fio.job"
    version: ClassVar[int] = 10
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one IO request of the fio job",
        synchronized=False,
        param_scale={},
    )
    Params = FioParams
    requires: ClassVar[frozenset[Requirement]] = frozenset({"fio"})

    def phases(self, params: FioParams) -> list[PhaseSpec]:
        _, sections = read_job(params.job)
        return [
            PhaseSpec(name, SpanKind.MEASURED, CachePolicy.AS_IS, 1, ops_vary=True)
            for name in sections
        ]

    def setup(self, ctx: RunContext, params: FioParams) -> None:
        self._job, self._sections = read_job(params.job)
        # check_requirements found fio on PATH before setup ran.
        self._fio = str(shutil.which("fio"))
        self._dir = _root(ctx) / f"r{ctx.rank.rank}"
        version = self._run("--version")[0].strip()
        _log.info("fio.job runs %s, %s", self._fio, version)
        # fio 3.36 and later report job_start, so run_phase sends them no SIGUSR1.
        release = re.match(r"fio-(\d+)\.(\d+)", version)
        numbers = (0, 0) if release is None else (int(release[1]), int(release[2]))
        self._job_start = numbers >= (3, 36)
        # Real paths, so a '..' after a symlink, in the target or below it, is
        # judged where the kernel resolves it and not where it reads.
        target = Path(os.path.realpath(ctx.target))
        named: dict[str, list[Path]] = {}
        for name, section in self._sections.items():
            files = _section_files(self._dir, name, section)
            if files is None:
                raise self._unnamed(name)
            outside = [f for f in files if target not in f.parents]
            if outside:
                raise UsageError(
                    ErrorKind.VALIDATION,
                    f"{self._job} section {name}: filename_format puts {outside[0]} "
                    f"outside the target {target}",
                )
            for parent in sorted({f.parent for f in files}):
                check_on_target(
                    f"{self._job} section {name}: filename_format directory",
                    str(parent),
                    str(target),
                )
            named[name] = files
        modes = {io_mode(section.options) for section in self._sections.values()}
        # A section whose direct and buffered disagree may still give fio O_DIRECT.
        direct = modes != {IoMode.BUFFERED}
        if len(modes) == 1 and (mode := modes.pop()) is not None:
            ctx.data_fields["io_mode"] = mode.value
        self._dir.mkdir(parents=True, exist_ok=True)
        if direct:
            probe_direct(str(self._dir))
        # A section that creates its files inside its timed write is not laid out,
        # and a later section may read what it creates.
        created: set[Path] = set()
        for name, files in named.items():
            if creates_on_open(self._sections[name]):
                created.update(files)
                ctx.cache_files(name, [])
                continue
            self._run(
                f"--section={name}",
                f"--directory={self._dir}",
                "--create_only=1",
                str(self._job),
            )
            if not all(f.is_file() or f in created for f in files):
                raise self._unnamed(name)
            ctx.cache_files(name, [str(f) for f in files])
        writers: set[Path] = set()
        for name, files in named.items():
            if not creates_on_open(self._sections[name]):
                continue
            for f in files:
                if f.exists() or f in writers:
                    raise UsageError(
                        ErrorKind.VALIDATION,
                        f"{self._job} section {name}: create_on_open=1, but {f} "
                        "exists before its timed write, so fio would not create it; "
                        "give it files that no other section lays out and no earlier "
                        "run left",
                    )
            writers.update(files)

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: FioParams, rec: Recorder
    ) -> None:
        # fio stamps its logs on the wall clock and rec.t0_ns is on ctx.clock, so t0
        # maps to the wall clock here, and the lag counts every step after t0. The
        # latest t0 gives the lag's lower end, and the earliest its upper end.
        least_ns, most_ns = wall_offset(ctx.clock)
        t0_wall = rec.t0_ns + most_ns
        section = self._sections[phase.name]
        options = section.options
        verifies = fio_verifies(options)
        runtime_ns = _time_ns(options.get("runtime", ""))
        delay, sep, end = options.get("startdelay", "0").partition("-")
        delay_ns = _time_ns(delay)
        if sep and delay_ns is not None:
            end_ns = _time_ns(end)
            delay_ns = None if end_ns is None else max(delay_ns, end_ns)
        bound_ns = None
        if runtime_ns is not None and delay_ns is not None:
            bound_ns = (
                delay_ns
                + section.ramp_ns
                + runtime_ns
                + round((FIO_REAP_TIMEOUT_S + REAP_S) * 10**9)
            )
        # fio before 3.36 reports no job_start, so PRISM asks it for a status report.
        # A clone of a time_based section runs its full runtime after its ramp (fio
        # HOWTO, time_based), so none has ended by ramp_time plus half the runtime
        # after fio starts, and start_spans uses the report only for clones past
        # their ramp by then. fio ends on a SIGUSR1 before it sets its handler,
        # after parsing the job (fio 3.27 backend.c run_threads), so a section whose
        # report would come in under 1 s gets none (a guess).
        report_ns = None
        time_based = fio_flag(options.get("time_based", "0")) == 1
        if not self._job_start and time_based and runtime_ns is not None:
            half_ns = section.ramp_ns + runtime_ns // 2
            report_ns = half_ns if half_ns >= 10**9 else None
        with tempfile.TemporaryDirectory(prefix="prism-fio-") as tmp:
            out = Path(tmp) / "out.json"
            try:
                _, exit_wall, signaled_ns = self._run(
                    f"--section={phase.name}",
                    f"--directory={self._dir}",
                    "--output-format=json+",
                    f"--output={out}",
                    f"--write_bw_log={tmp}/bw",
                    "--log_avg_msec=1000",
                    "--log_unix_epoch=1",
                    str(self._job),
                    report_after_ns=report_ns,
                    bound_ns=bound_ns,
                )
            except ScenarioError as err:
                if not out.is_file():
                    raise
                text = _output(out)
                try:
                    docs, _ = _json_docs(text)
                except ValueError:
                    docs = []
                raise _kept(ctx, phase.name, text, err.message, docs, verifies) from err
            text = _output(out) if out.is_file() else ""
            try:
                docs, lines = _json_docs(text)
            except ValueError as err:
                why = (
                    f"fio --section={phase.name} wrote output PRISM cannot read: {err}"
                )
                raise _kept(ctx, phase.name, text, why, [], verifies) from err
            if any(map(_is_forced_exit, lines)):
                why = _jobs_left_message(f"--section={phase.name}", forced_exit=True)
                raise _kept(ctx, phase.name, text, why, docs, verifies)
            doc = docs[-1]
            # Kept before any later step can raise, so fio's output stays beside the
            # record; the fields added below land in the same dict.
            ctx.keep_raw(phase.name, doc)
            doc["prism_text"] = lines
            doc["prism_docs"] = docs[:-1]
            if (
                failure := _judge_clone_errors(ctx, phase.name, doc, verifies)
            ) is not None:
                raise ScenarioError(*failure)
            totals = parse_fio_json(doc, phase.name)
            dump = None
            if signaled_ns is not None and len(docs) > 1:
                dump = FioDump(
                    signaled_ns,
                    docs[0]["timestamp_ms"],
                    tuple(
                        j["job_runtime"]
                        for j in docs[0]["jobs"]
                        if j["jobname"] == phase.name
                    ),
                )
            # fio numbers clone n's log bw_bw.<n>.log from 1, in jobs[] order.
            logs = [
                Path(tmp) / f"bw_bw.{n}.log"
                for n in range(1, len(totals.runtimes_ms) + 1)
            ]
            spans = start_spans(
                totals.starts_ms,
                totals.runtimes_ms,
                dump,
                exit_wall,
                [log_start_bound(log) for log in logs],
            )
            window = io_window(
                [
                    parse_bw_log(log, ms, None if span is None else span[0])
                    for log, ms, span in zip(logs, totals.runtimes_ms, spans)
                ],
                totals.runtimes_ms,
                totals.clone_bytes,
                spans,
                section.ramp_ns,
                t0_wall,
                exit_wall,
            )
            doc["prism_status_report"] = None if dump is None else dump._asdict()
            doc["prism_unplaced"] = [
                {
                    "clone": n,
                    "reason": reason.value,
                    "bw_log": logs[n].read_text() if logs[n].is_file() else None,
                }
                for n, reason in window.unplaced.items()
            ]
        timestamp_ms = doc.get("timestamp_ms")
        exit_lag_ns = None if timestamp_ms is None else exit_wall - timestamp_ms * 10**6
        lag_lo_ns, lag_hi_ns = window.start_lag_ns
        rec.external(
            window.duration_ns,
            totals.nbytes,
            totals.ops,
            totals.hist,
            directions=totals.directions,
            start_lag_ns=(lag_lo_ns, lag_hi_ns + most_ns - least_ns),
            active_min_ns=window.active_min_ns,
            exit_lag_ns=exit_lag_ns,
            bytes_per_s=window.bytes_per_s,
            runtime_ns=runtime_ns,
        )

    def verify(self, ctx: VerifyContext, params: FioParams) -> None:
        pass

    def teardown(self, ctx: RunContext, params: FioParams) -> None:
        if params.keep:
            return
        root = _root(ctx)
        retry_removal(ctx, rmtree_missing_ok, root / f"r{ctx.rank.rank}")
        # Every rank removes its own directory, and whichever rank finds the root
        # empty removes it. The others see it still in use or already gone.
        with suppress(OSError):
            root.rmdir()

    def _unnamed(self, name: str) -> UsageError:
        """Return the error for section `name`, whose files PRISM cannot name."""
        return UsageError(
            ErrorKind.VALIDATION,
            f"{self._job} section {name}: PRISM cannot name the files it reads, so "
            "its cache residency would be unknown; build its filename_format from "
            "$jobname, $jobnum, and $filenum, and let fio lay out its files, or "
            "create them first in a write-only section with create_on_open=1",
        )

    def _run(
        self,
        *args: str,
        report_after_ns: int | None = None,
        bound_ns: int | None = None,
    ) -> tuple[str, int, int | None]:
        """Run fio with `args` and wait for fio itself to exit. Return stdout, the
        wall time in ns at which PRISM saw fio exit, and the wall time in ns at which
        PRISM sent SIGUSR1 for a status report, `report_after_ns` after fio started,
        or None when it sent none. Raise `ScenarioError` (`scenario_error`, exit 4) if
        fio exits nonzero, leaves live jobs, reports a forced exit of a job on stderr,
        or is still running after `bound_ns` from its start, when given.

        fio starts each job process in a session of its own (fio 3.41 backend.c
        `thread_main`), so PRISM adds `PRISM_FIO_RUN` to fio's environment. After
        fio exits, or when the wait raises, PRISM sends SIGKILL to every live process
        of this user in which a scan of /proc finds that value and waits up to
        `REAP_S` for them to exit. A scan misses a process during part of an exec, as
        `_kill_environ` describes. After a raise PRISM first sends SIGKILL to fio
        itself, unless Popen has already recorded fio's exit or PRISM may not signal
        fio. A stop that lands while fio starts then kills fio even when a scan of
        /proc reads fio's environ empty during its exec. After a raise it then waits
        up to `REAP_S` more for fio's reap. A signal that lands while fio starts is
        held, then goes on as `held_stops` describes."""
        run = uuid.uuid4().hex
        entry = f"{_FIO_RUN}={run}".encode()
        with (
            tempfile.TemporaryFile("w+t", errors="backslashreplace") as out,
            tempfile.TemporaryFile("w+t", errors="backslashreplace") as err,
            held_stops() as release,
        ):
            proc = subprocess.Popen(
                [self._fio, *args],
                stdout=out,
                stderr=err,
                start_new_session=True,
                env={**os.environ, _FIO_RUN: run},
            )
            exited = threading.Event()
            exit_times: list[int] = []

            def wait() -> None:
                try:
                    proc.wait()
                    exit_times.append(time.time_ns())
                finally:
                    exited.set()

            def wait_until(deadline_ns: int) -> bool:
                while not exited.is_set():
                    remaining_ns = deadline_ns - monotonic_ns()
                    if remaining_ns <= 0:
                        return False
                    exited.wait(min(remaining_ns / 10**9, threading.TIMEOUT_MAX))
                return True

            waiter: threading.Thread | None = None
            signaled_ns = None
            try:
                started_ns = monotonic_ns()
                # Popen.wait(timeout=...) can delay exit detection by up to 50 ms
                # (CPython Lib/subprocess.py _wait).
                waiter = threading.Thread(target=wait, daemon=True)
                waiter.start()
                release()
                if (
                    report_after_ns is not None
                    and (bound_ns is None or report_after_ns < bound_ns)
                    and not wait_until(started_ns + report_after_ns)
                ):
                    signaled_ns = time.time_ns()
                    proc.send_signal(signal.SIGUSR1)
                if bound_ns is None:
                    exited.wait()
                elif not wait_until(started_ns + bound_ns):
                    bound_s = bound_ns / 10**9
                    raise ScenarioError(
                        ErrorKind.SCENARIO_ERROR,
                        f"fio {args[0]} did not exit within {bound_s:g} s, the section's "
                        f"startdelay, ramp_time, and runtime plus "
                        f"{FIO_REAP_TIMEOUT_S + REAP_S:g} s",
                    )
                waiter.join()
                [exit_ns] = exit_times
                jobs_left = _kill_environ(entry, REAP_S)
            except BaseException:
                with suppress(PermissionError):
                    proc.kill()
                _kill_environ(entry, REAP_S)
                if waiter is None or waiter.ident is None:
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=REAP_S)
                else:
                    waiter.join(timeout=REAP_S)
                raise
            out.seek(0)
            err.seek(0)
            stdout, stderr = out.read(), err.read()
        forced_exit = any(map(_is_forced_exit, stderr.splitlines()))
        if jobs_left or forced_exit:
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                _jobs_left_message(args[0], forced_exit=forced_exit),
            )
        if proc.returncode != 0:
            last = (stderr.strip() or stdout.strip()).splitlines()[-1:]
            raise ScenarioError(
                ErrorKind.SCENARIO_ERROR,
                f"fio {args[0]} exited {proc.returncode}: {''.join(last)}",
            )
        return stdout, exit_ns, signaled_ns


def _is_forced_exit(line: str) -> bool:
    """Return whether `line` is fio's message that it gave up waiting for a stuck
    job (fio 3.41 backend.c `reap_threads`)."""
    return (
        "hasn't exited in" in line
        and "it appears to be stuck. Doing forceful exit of this job." in line
    )


def _jobs_left_message(section_arg: str, *, forced_exit: bool) -> str:
    message = f"fio {section_arg} did not wait for its jobs to exit"
    if forced_exit:
        message += ", and reported a forced exit of a stuck job"
    return message


def _output(out: Path) -> str:
    """Return the text of fio's output file `out`, read as UTF-8 with any other byte
    kept as a surrogate escape, so no byte of it is lost."""
    return out.read_bytes().decode(errors="surrogateescape")


def _json_docs(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Return the JSON documents that fio wrote one after another to its output file,
    whose text is `text`, and the lines of the file outside them that hold more
    than blanks, each without its newline, such as the parse warnings that fio also
    writes there (fio 3.41, `max value out of range`). A document starts with a `{`
    at the start of a line or right after the document before it, and its strings
    may hold control characters, as fio writes the tab of a job option's value
    (fio 3.41). Raises `ValueError` when such a `{` starts no JSON document, or when
    `text` holds no document."""
    decoder = json.JSONDecoder(strict=False)
    docs: list[dict[str, Any]] = []
    lines: list[str] = []
    at = 0
    while at < len(text):
        if text[at] == "{":
            doc, at = decoder.raw_decode(text, at)
            docs.append(doc)
            continue
        end = text.find("\n", at) + 1 or len(text)
        if text[at:end].strip():
            lines.append(text[at:end].removesuffix("\n"))
        at = end
    if not docs:
        raise ValueError("it holds no JSON document")
    return docs, lines


def _kept(
    ctx: RunContext,
    phase: str,
    text: str,
    why: str,
    docs: Sequence[Mapping[str, Any]],
    verifies: bool,
) -> ScenarioError:
    """Keep `text`, fio's whole output file of phase `phase`, as this rank's raw doc
    of the phase under `prism_output`, then judge the last of the parsed `docs`,
    when present, with `verifies`. Return a `ScenarioError` (exit 4) with the kind
    and words of the first clone that fails the section, or kind `scenario_error`,
    with `why` and where the text is."""
    ctx.keep_raw(phase, {"prism_output": text})
    kind = ErrorKind.SCENARIO_ERROR
    if (
        docs
        and (failure := _judge_clone_errors(ctx, phase, docs[-1], verifies)) is not None
    ):
        kind, words = failure
        why = f"{words}; {why}"
    return ScenarioError(
        kind,
        f"{why}; rank 0 keeps fio's output file beside the record, as prism_output "
        f"in this rank's raw output of phase {phase}",
    )


def io_mode(options: Mapping[str, str]) -> IoMode | None:
    """Return how fio opens one section's files, from options that `read_job` read:
    `direct`, with O_DIRECT, when its `direct` option is 1 or its `buffered` option
    is 0, else `buffered`, fio's default. Both options set one flag, `buffered`
    negated, from the number that `fio_flag` reads (fio 3.27 options.c). None when
    the two options disagree."""
    direct = {
        (fio_flag(options[k]) == 1) != (k == "buffered")
        for k in ("direct", "buffered")
        if k in options
    }
    if len(direct) > 1:
        return None
    return IoMode.DIRECT if True in direct else IoMode.BUFFERED


def creates_on_open(section: FioSection) -> bool:
    """Whether fio creates the section's files inside its timed phase: it sets
    `create_on_open` to a value that `fio_flag` reads as 1, and its `fio_rw` is
    `write` or `randwrite` (fio HOWTO, `rw` and `create_on_open`). fio's layout
    creates no file for such a section, and its timed write opens each with
    O_CREAT."""
    options = section.options
    on = fio_flag(options.get("create_on_open", "0")) == 1
    return on and fio_rw(options) in ("write", "randwrite")


def fio_verifies(options: Mapping[str, str]) -> bool:
    """Whether fio checks the data that one section reads, from options that
    `read_job` read: its `verify`, as `fio_choice` reads it, names a method other
    than `0`, fio's default, and `null`, which checks nothing (verify.c
    `verify_io_u`), or it sets no `verify` but a `verify_pattern`, which then turns
    on `pattern_hdr` (options.c `str_verify_pattern_cb`). The last `verify` decides
    wherever a `verify_pattern` stands, in a global section or in the section's own
    lines (measured, fio 3.41). Only in such a section does fio return EILSEQ for
    data that fails its check (backend.c `do_io`)."""
    if "verify" in options:
        return fio_choice(options["verify"]) not in ("0", "null")
    return "verify_pattern" in options


def _section_files(
    directory: Path, name: str, section: FioSection
) -> list[Path] | None:
    """Return the real paths of the files that section `name` uses when fio runs
    in `directory`, by fio's `filename_format`, `$jobname.$jobnum.$filenum` by
    default, over its `numjobs` clones of `nrfiles` files each (fio HOWTO,
    `filename_format`), or None when an option is not a plain value, such as a format
    with another variable or a `${VAR}` that fio expands from its environment."""
    options = section.options
    fmt = options.get("filename_format", "$jobname.$jobnum.$filenum")
    fmt = fmt.replace("$jobname", name)
    numjobs = fio_count(options.get("numjobs", "1"))
    nrfiles = fio_count(options.get("nrfiles", "1"))
    other = fmt.replace("$jobnum", "").replace("$filenum", "")
    if "$" in other or numjobs is None or nrfiles is None:
        return None
    files = [
        fmt.replace("$jobnum", str(j)).replace("$filenum", str(f))
        for j in range(numjobs)
        for f in range(nrfiles)
    ]
    return [Path(os.path.realpath(directory / file)) for file in files]


def _root(ctx: RunContext) -> Path:
    return ctx.target / f"prism-fio-{ctx.run_id}"
