# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.eventlog`: its records, seal lines, and checkers against known answers,
the shape of its ops on contract cases, and its runs, planted faults, and failures
through `run_job` on thread ranks, or process ranks where they fork writers."""

import errno
import itertools
import json
import os
import re
import select
import sys
import threading
import tracemalloc
from array import array
from collections import Counter
from collections.abc import Callable
from contextlib import suppress
from hashlib import blake2b
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from check_scenario import PhaseShape, run_case
from pydantic import ValidationError
from support.fakes import PacedClock, SharedClock, TickingClock, cut_scan
from support.forked import in_fork
from support.mounts import thread_rank
from support.planted import run_ranks
from support.profiles import think_doc
from support.raises import (
    EMFILE_WORDS,
    LATER,
    fail_on_call,
    later_error,
    later_words,
)
from support.ranks import (
    HANG_S,
    HOLD_S,
    Notes,
    lose_in_verify,
    reaped,
    run_process_ranks,
)
from support.verdicts import judge_attempts
from test_workers import plant_end

from prism_bench.clock import FakeClock
from prism_bench.dist.calibrate import Calibration, on_rank0
from prism_bench.errors import ErrorKind, ScenarioError, Terminated
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import RunRecord, SegmentOutcome, TargetInfo
from prism_bench.scenarios import swarm_eventlog as ev
from prism_bench.scenarios.base import Check, RunContext, Store
from prism_bench.scenarios.coord import Pairing
from prism_bench.scenarios.swarm import evaluator_ranks
from prism_bench.scenarios.workers import Workers
from prism_bench.storage import faults, posix
from prism_bench.storage.faults import (
    Fault,
    open_fd,
    pread_at,
    read_into_and_close,
    read_whole_and_close,
)
from prism_bench.verdict import Tally

NAME = "swarm.eventlog"
POOL = ev.payload_pool(0)
SIZES = [662, 239, 902, 1510, 1347, 514, 2755, 321, 198, 5023]
"""The lengths of the first ten records of stream 0 at the defaults, the first
eight `record_sizes` draws and two more chosen to fill a second segment."""
PROFILE_SIZES = [617, 353, 847, 2187, 1738, 514, 4350, 400]
"""The lengths of the first eight records of stream 0 under `swe-agent-steps@1`,
drawn at the same probabilities as `SIZES`."""
RECORDS = [ev.record_bytes(POOL, 0, s, n) for s, n in enumerate(SIZES)]
FIRST = ev.Seal(0, 0, 5, 4660)
"""Records 0 to 4 of stream 0, 4660 bytes."""
FIXED = {
    "duration_s": None,
    "records_per_writer": 50,
    "records_per_s": 0,
    "segment_bytes": "16KiB",
}
"""Fixed work of 50 unpaced records at the default lengths, 63601 bytes, which
seal at records 11, 27, and 36 and at the last."""
PAIR = {**FIXED, "placement": "same_node", "poll_interval_ms": 0, "timeout_s": 5}
THINK_OFFSETS = {0: [0, 1_396_593_098, 2_901_048_314], 1: [0, 775_797_415, 952_702_383]}
"""The ns at which the first three calls of streams 0 and 1 are due under
`public-openhands@1` at `think_scale` 0.1 and seed 0."""


def lengths(w: int, **params: Any) -> list[int]:
    """Return the record lengths of stream `w` under `params`."""
    return list(ev.record_sizes(ev.EventlogParams.model_validate(params), w))


def test_record_sizes_known_answer() -> None:
    assert lengths(0, records_per_writer=8) == SIZES[:8]
    assert lengths(1, records_per_writer=4) == [1032, 6958, 271, 524]
    assert lengths(0, records_per_writer=3, record_sigma=0) == [1024, 1024, 1024]


def test_record_sizes_summary() -> None:
    """The lognormal's mean is 1024 e^0.5, 1688 bytes, and 286 of the first
    100,000 draws clamp to 64."""
    sizes = ev.record_sizes(ev.EventlogParams(records_per_writer=100_000), 0)
    summary = (
        sum(sizes),
        sizes.count(64),
        sizes.count(1 << 20),
        sorted(sizes)[50_000],
    )
    assert summary == (170_668_656, 286, 0, 1027)


def test_record_sizes_from_a_profile() -> None:
    assert lengths(0, records_per_writer=8, record_sizes="swe-agent-steps@1") == (
        PROFILE_SIZES
    )


def test_payload_and_record_known_answer() -> None:
    assert POOL[:32] == b"4qeq7l2lfaqz5d4f89u4vm5d71n0r0oy"
    record = RECORDS[0]
    assert (len(record), record[:48], record[-5:]) == (
        662,
        b"000000 0000000000 00000662 4qeq7l2lfaqz5d4f89u4v",
        b"j4e5\n",
    )
    assert blake2b(record, digest_size=8).hexdigest() == "ddc3b88c7e67a98f"


def test_record_headers_peak_at_what_they_keep() -> None:
    """The headers of 40,000 records take the 27 bytes a record that setup plans
    for them, also while they are built, where a list of every header would peak
    above twice the bytes. A child forked from the test thread builds and traces
    them, so no other thread's allocations count."""
    sizes = array("I", [64] * 40_000)

    def traced() -> tuple[int, bytes, int]:
        tracemalloc.start()
        try:
            headers = ev.record_headers(3, sizes)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return len(headers), bytes(headers[27:54]), peak

    count, second, peak = in_fork(traced)
    # The 1,080,000 header bytes plus a quarter for the interpreter's own
    # allocations, which reached 1,113,173 on a CPython 3.10 CI runner. Joining a
    # list of the headers instead peaked at 7,031,041 on CPython 3.12.
    assert (count, second, peak < 1_350_000) == (
        1_080_000,
        b"000003 0000000001 00000064 ",
        True,
    ), peak


@pytest.mark.parametrize(
    ("seal", "line"),
    [
        pytest.param(
            ev.Seal(0, 0, 2525, 4201836),
            b"S 000000 0000000000 0000000000 00002525 000004201836\n",
            id="first",
        ),
        # A writer that seals every record reaches seal 1,000,000 within the
        # records_per_writer cap.
        pytest.param(
            ev.Seal(1_000_000, 1_000_000, 1, 4096),
            b"S 000000 0001000000 0001000000 00000001 000000004096\n",
            id="seal-1e6",
        ),
    ],
)
def test_seal_line_round_trip(seal: ev.Seal, line: bytes) -> None:
    assert ev.seal_line(0, *seal) == line
    assert len(line) == ev.SEAL_LINE_BYTES
    assert ev.parse_seal_line(line, 0, seal.first + seal.records) == seal


@pytest.mark.parametrize(
    ("line", "w", "records"),
    [
        pytest.param(
            b"S 000000 0000000000 0000000000 00002525 000004201836\n",
            1,
            2525,
            id="other-stream",
        ),
        pytest.param(
            b"S 000000 0000000000 0000000000 00002525 000004201836\n",
            0,
            2524,
            id="past-records",
        ),
        pytest.param(
            b"S 000000 0000000000 0000000000 00000000 000000000000\n",
            0,
            10,
            id="no-record",
        ),
        pytest.param(b"S 000000 0000000000 0000000000 00002525", 0, 2525, id="torn"),
    ],
)
def test_parse_seal_line_refuses(line: bytes, w: int, records: int) -> None:
    assert ev.parse_seal_line(line, w, records) is None


def _stream_dir(ctx: RunContext) -> str:
    return f"{ctx.workdir}/streams/w000000"


def _flipped(data: bytes, at: int) -> bytes:
    return data[:at] + bytes([data[at] ^ 0xFF]) + data[at + 1 :]


def _cut_read(
    syscall: faults.Syscall, code: str, held: bytes, path: str
) -> faults.CutRead:
    """Return the `CutRead` of a `syscall` of `path` that raised the errno named
    `code`, such as `ESTALE`, after it got `held`."""
    cut = faults.CutRead(syscall, code, path)
    cut.held = held
    return cut


WHOLE = b"".join(RECORDS[:5])


@pytest.mark.parametrize(
    ("data", "defect"),
    [
        pytest.param(WHOLE, None, id="whole"),
        pytest.param(
            b"".join(RECORDS[:2] + RECORDS[3:5]),
            ev.Defect("mismatched", "record 2 is missing, record 3 follows record 1"),
            id="lost",
        ),
        pytest.param(
            b"".join(RECORDS[1:5]),
            ev.Defect(
                "mismatched", "record 0 is missing, the segment starts with record 1"
            ),
            id="lost-first",
        ),
        pytest.param(
            WHOLE[:4000],
            ev.Defect("short", "ends at byte 4000 in record 4, the line names 4660"),
            id="short",
        ),
        pytest.param(
            WHOLE[:901] + bytes(902) + WHOLE[1803:],
            ev.Defect("zero_filled", "holds zeros at byte 901 where record 2 belongs"),
            id="zeros",
        ),
        pytest.param(
            b"".join(RECORDS[:2] + RECORDS[1:5]),
            ev.Defect("mismatched", "holds record 1 again where record 2 belongs"),
            id="duplicated",
        ),
        pytest.param(
            _flipped(WHOLE, 700),
            ev.Defect("mismatched", "record 1 differs at byte 700"),
            id="torn",
        ),
        pytest.param(
            WHOLE + b"x" * 7,
            ev.Defect("mismatched", "holds 7 bytes after record 4"),
            id="extra",
        ),
    ],
)
def test_judge_segment(data: bytes, defect: ev.Defect | None) -> None:
    assert ev.judge_segment(data, 0, FIRST, POOL, SIZES) == defect


SEALS = ev.seal_line(0, 0, 0, 5, 4660) + ev.seal_line(0, 1, 5, 5, 8811)
"""The manifest lines of the two seals that `_stream` writes."""
THREE_SEALS = (
    ev.seal_line(0, 0, 0, 3, 1803)
    + ev.seal_line(0, 1, 3, 2, 2857)
    + ev.seal_line(0, 2, 5, 5, 8811)
)
"""Three seal lines that name records 0 to 9 once each, in order, one more line
than the two seals that `_stream` makes."""


def _stream(root: Path) -> Path:
    """Write stream 0 as a writer leaves 10 records in two seals: records 0 to 4,
    4660 bytes, and 5 to 9, 8811 bytes."""
    d = root / "w000000"
    d.mkdir()
    (d / "000000.seg").write_bytes(WHOLE)
    (d / "000001.seg").write_bytes(b"".join(RECORDS[5:]))
    (d / "manifest").write_bytes(SEALS)
    (d / "done").write_bytes(b"2\n")
    return d


def _replace(name: str, data: bytes) -> Callable[[Path], object]:
    return lambda d: (d / name).write_bytes(data)


def _manifest(d: Path) -> bytes | Fault:
    return read_whole_and_close(f"{d}/manifest")[0]


def _checked(
    d: Path, text: bytes | Fault, appended: int = 10, compact: int = 0
) -> tuple[str | None, list[str], dict[str, int]]:
    """Return what `check_stream` gives for stream 0 in `d` with the manifest
    `text`, after `appended` records in two seals and merges of every `compact`,
    the wrong data its check recorded, and the faults it counted by key."""
    store = Store()
    check = Check(store, "verify", None, frozenset(), frozenset(), "files")
    defect = ev.check_stream(
        check, f"{d}/", text, None, 0, appended, 2, compact, POOL, SIZES
    )
    doc = store.doc()
    wrong = [first for *_, kind, _, _, _, _, _, first in doc if kind == "wrong"]
    met = {
        detail: n
        for *_, kind, _, detail, _, _, n, _ in doc
        if kind in ("unread", "fault")
    }
    return defect, wrong, met


def _relined(*spans: tuple[int, int]) -> Callable[[Path], object]:
    """Return a change that rewrites the stream's manifest and segments to one seal
    per span of `(first, records)`, each segment holding exactly the records its
    line names, while `done` keeps the count of the two seals made."""

    def change(d: Path) -> None:
        for path in d.glob("*.seg"):
            path.unlink()
        lines = b""
        for k, (first, n) in enumerate(spans):
            data = b"".join(RECORDS[first : first + n])
            (d / f"{k:06d}.seg").write_bytes(data)
            lines += ev.seal_line(0, k, first, n, len(data))
        (d / "manifest").write_bytes(lines)

    return change


def _manifest_line(n: int, line: bytes) -> Callable[[Path], object]:
    def change(d: Path) -> None:
        text = (d / "manifest").read_bytes()
        at = (n - 1) * ev.SEAL_LINE_BYTES
        (d / "manifest").write_bytes(text[:at] + line + text[at + ev.SEAL_LINE_BYTES :])

    return change


@pytest.mark.parametrize(
    ("change", "appended", "defect"),
    [
        pytest.param(lambda d: None, 10, None, id="ok"),
        pytest.param(
            lambda d: (d / "manifest").unlink(),
            10,
            "{d}/manifest is missing",
            id="no-manifest",
        ),
        pytest.param(
            _manifest_line(2, b"S 000000 0000000001 0000000005 00000005 0000000088"),
            10,
            "{d}/manifest line 2 is not a seal or compaction line: "
            "b'S 000000 0000000001 0000'",
            id="bad-line",
        ),
        pytest.param(
            _manifest_line(2, ev.seal_line(0, 2, 5, 5, 8811)),
            10,
            "{d}/manifest line 2 names seal 2, expected seal 1",
            id="order",
        ),
        pytest.param(
            _replace("done", b"3\n"),
            10,
            "{d}/done holds b'3\\n', expected b'2\\n'",
            id="done",
        ),
        pytest.param(
            lambda d: (d / "done").unlink(),
            10,
            "{d}/done holds nothing, expected b'2\\n'",
            id="no-done",
        ),
        pytest.param(
            lambda d: (d / "000001.seg").unlink(),
            10,
            "{d}/000001.seg, named by {d}/manifest line 2, is missing",
            id="missing",
        ),
        pytest.param(
            lambda d: (d / "000001.seg").rename(d / "000001.open"),
            10,
            "{d}/000001.seg, named by {d}/manifest line 2, is missing, and "
            "{d}/000001.open is left in its place",
            id="never-renamed",
        ),
        pytest.param(
            _replace("000002.open", b""),
            10,
            "{d}/000002.open is left after the final seal",
            id="open-left",
        ),
        pytest.param(
            _replace("000002.seg", b""),
            10,
            "{d}/000002.seg is named by no line of {d}/manifest",
            id="orphan",
        ),
        pytest.param(
            _replace("000001.seg", b"".join(RECORDS[5:9])),
            10,
            "{d}/000001.seg: ends at byte 3788 in record 9, the line names 8811",
            id="segment",
        ),
        pytest.param(
            _manifest_line(2, ev.seal_line(0, 1, 5, 5, 8812)),
            10,
            "{d}/000001.seg holds 8811 bytes, {d}/manifest line 2 names 8812",
            id="size",
        ),
        pytest.param(
            lambda d: None,
            12,
            "{d}/manifest names no seal of records 10 to 11",
            id="unsealed",
        ),
        pytest.param(
            _relined((0, 4), (5, 5)),
            10,
            "{d}/manifest line 2 names records 5 to 9, expected records from 4",
            id="gap",
        ),
        pytest.param(
            _relined((0, 5), (3, 7)),
            10,
            "{d}/manifest line 2 names records 3 to 9, expected records from 5",
            id="overlap",
        ),
        pytest.param(
            _relined((2, 3), (5, 5)),
            10,
            "{d}/manifest line 1 names records 2 to 4, expected records from 0",
            id="late-first",
        ),
        pytest.param(
            lambda d: None,
            8,
            "{d}/manifest line 2 names records 5 to 9, past the 8 records appended",
            id="past-appended",
        ),
        pytest.param(
            _relined((0, 3), (3, 2), (5, 5)),
            10,
            "{d}/manifest line 3 names seal 2, past the 2 seals made",
            id="extra-seal",
        ),
        pytest.param(
            _relined((0, 5)),
            5,
            "{d}/manifest names 1 of the 2 seals made",
            id="lost-line",
        ),
    ],
)
def test_check_stream(
    tmp_path: Path, change: Callable[[Path], object], appended: int, defect: str | None
) -> None:
    d = _stream(tmp_path)
    change(d)
    want = None if defect is None else f"stream w000000: {defect.format(d=d)}"
    assert _checked(d, _manifest(d), appended) == (want, [want] if want else [], {})


@pytest.mark.parametrize(
    ("held", "appended", "defect"),
    [
        pytest.param(SEALS[:53], 10, None, id="one-line"),
        pytest.param(SEALS, 10, None, id="both-lines"),
        pytest.param(ev.seal_line(0, 0, 0, 3, 1803), 10, None, id="short-first"),
        pytest.param(
            SEALS[:53] + ev.seal_line(0, 1, 3, 7, 11668),
            10,
            "line 2 names records 3 to 9, expected records from 5",
            id="overlap",
        ),
        pytest.param(
            ev.seal_line(0, 0, 0, 4, 3313) + SEALS[53:],
            10,
            "line 2 names records 5 to 9, expected records from 4",
            id="gap",
        ),
        pytest.param(
            SEALS[:53] + ev.seal_line(0, 2, 5, 5, 8811),
            10,
            "line 2 names seal 2, expected seal 1",
            id="order",
        ),
        pytest.param(
            SEALS,
            8,
            "line 2 names records 5 to 9, past the 8 records appended",
            id="past",
        ),
        pytest.param(
            THREE_SEALS, 10, "line 3 names seal 2, past the 2 seals made", id="extra"
        ),
    ],
)
def test_check_stream_judges_the_whole_lines_of_a_cut_manifest(
    tmp_path: Path, held: bytes, appended: int, defect: str | None
) -> None:
    """A manifest read that EIO cuts after whole lines and 20 bytes of the next
    judges each whole line by the line checks and never the cut one, and reads no
    segment, since a line it did not get could retire one. Fewer records than
    `appended`, or fewer lines than the seals, is no defect, since the unread lines
    may hold them."""
    d = _stream(tmp_path)
    cut = faults.CutRead("read", "EIO", f"{d}/manifest")
    cut.held = held + THREE_SEALS[:20]

    want = None if defect is None else f"stream w000000: {d}/manifest {defect}"
    assert _checked(d, cut, appended) == (
        want,
        [want] if want else [],
        {"read EIO": 1},
    )


@pytest.mark.parametrize(
    ("held", "compact", "defect"),
    [
        pytest.param(SEALS[:53] + SEALS[53:73], 0, None, id="start-of-a-seal-line"),
        pytest.param(
            SEALS[:53] + b"S 000001",
            0,
            "line 2 is not a seal or compaction line: b'S 000001'",
            id="another-streams-number",
        ),
        pytest.param(
            SEALS[:53] + b"S 0000x",
            0,
            "line 2 is not a seal or compaction line: b'S 0000x'",
            id="letter-in-a-number",
        ),
        pytest.param(
            SEALS + b"C 000000 0000000000", 2, None, id="start-of-a-compaction-line"
        ),
        pytest.param(
            SEALS + b"C",
            0,
            "line 3 is not a seal or compaction line: b'C'",
            id="compaction-start-without-compact",
        ),
    ],
)
def test_check_stream_judges_a_cut_part_that_no_line_of_the_stream_starts_with(
    tmp_path: Path, held: bytes, compact: int, defect: str | None
) -> None:
    """A manifest read that EIO cuts after whole lines and a part of the next,
    shorter than a whole line, judges that part as a line when no seal line of
    stream w000000, or with `compact` no compaction line of it, could start with
    it, by the line's format and its stream number, and leaves it unread when one
    could."""
    d = _stream(tmp_path)
    cut = faults.CutRead("read", "EIO", f"{d}/manifest")
    cut.held = held

    want = None if defect is None else f"stream w000000: {d}/manifest {defect}"
    assert _checked(d, cut, 10, compact) == (
        want,
        [want] if want else [],
        {"read EIO": 1},
    )


@pytest.mark.parametrize(
    ("change", "lead", "defect"),
    [
        pytest.param(
            _replace("000002.open", b""),
            ["000002.open"],
            "{d}/000002.open is left after the final seal",
            id="open-left",
        ),
        pytest.param(
            _replace("000002.seg", b""),
            ["000002.seg"],
            "{d}/000002.seg is named by no line of {d}/manifest",
            id="orphan",
        ),
        pytest.param(lambda d: None, ["manifest"], None, id="cut-only"),
    ],
)
def test_check_stream_keeps_what_a_cut_listing_showed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Path], object],
    lead: list[str],
    defect: str | None,
) -> None:
    """A listing of the stream's directory that returns a left or unnamed segment,
    then fails with EIO, still names that segment, and one that returns only the
    manifest names no live segment missing."""
    d = _stream(tmp_path)
    change(d)
    cut_scan(monkeypatch, lambda p: p == str(d), lead)

    want = None if defect is None else f"stream w000000: {defect.format(d=d)}"
    assert _checked(d, _manifest(d)) == (
        want,
        [want] if want else [],
        {"listdir EIO": 1},
    )


def _compacted_stream(root: Path) -> Path:
    """Write stream 0 as a writer leaves it after it merged the two seals of
    `_stream` into compacted segment 0, records 0 to 9, 13471 bytes."""
    d = _stream(root)
    (d / "c000000.seg").write_bytes(b"".join(RECORDS))
    (d / "000000.seg").unlink()
    (d / "000001.seg").unlink()
    (d / "manifest").write_bytes(SEALS + ev.compaction_line(0, 0, 0, 1))
    return d


@pytest.mark.parametrize(
    ("change", "compact", "defect"),
    [
        pytest.param(lambda d: None, 2, None, id="ok"),
        pytest.param(
            _replace("000001.seg", b"".join(RECORDS[5:])),
            2,
            "{d}/000001.seg, retired by {d}/manifest line 3, is left",
            id="retired-left",
        ),
        pytest.param(
            _replace("manifest", SEALS + ev.compaction_line(0, 1, 0, 1)),
            2,
            "{d}/manifest line 3 names compaction 1 of seals 0 to 1, expected "
            "compaction 0 of seals 0 to 1 of the 2 named before it",
            id="order",
        ),
        pytest.param(
            _replace("manifest", SEALS[:53] + ev.compaction_line(0, 0, 0, 1)),
            2,
            "{d}/manifest line 2 names compaction 0 of seals 0 to 1, expected "
            "compaction 0 of seals 0 to 1 of the 1 named before it",
            id="unnamed-seal",
        ),
        pytest.param(
            _replace("manifest", SEALS + ev.compaction_line(1, 0, 0, 1)),
            2,
            "{d}/manifest line 3 is not a seal or compaction line: "
            "b'C 000001 0000000000 0000'",
            id="foreign-line",
        ),
        pytest.param(
            lambda d: None,
            0,
            "{d}/manifest line 3 is not a seal or compaction line: "
            "b'C 000000 0000000000 0000'",
            id="no-compact",
        ),
        pytest.param(
            lambda d: (d / "c000000.seg").unlink(),
            2,
            "{d}/c000000.seg, named by {d}/manifest line 3, is missing",
            id="missing",
        ),
        pytest.param(
            lambda d: (d / "c000000.seg").rename(d / "c000000.open"),
            2,
            "{d}/c000000.seg, named by {d}/manifest line 3, is missing, and "
            "{d}/c000000.open is left in its place",
            id="never-renamed",
        ),
        pytest.param(
            _replace("c000000.seg", b"".join(RECORDS[:9])),
            2,
            "{d}/c000000.seg: ends at byte 8448 in record 9, the line names 13471",
            id="segment",
        ),
    ],
)
def test_check_stream_with_retires(
    tmp_path: Path, change: Callable[[Path], object], compact: int, defect: str | None
) -> None:
    d = _compacted_stream(tmp_path)
    change(d)
    want = None if defect is None else f"stream w000000: {defect.format(d=d)}"
    assert _checked(d, _manifest(d), compact=compact) == (
        want,
        [want] if want else [],
        {},
    )


def test_check_stream_counts_storage_errors(tmp_path: Path) -> None:
    """A stream directory that became a file fails every read with ENOTDIR, a
    storage error and no defect, and leaves nothing to check: the check counts the
    manifest and `done` unread, the 2 seals the writer left as skipped, and the
    listing's fault."""
    d = tmp_path / "w000000"
    d.write_bytes(b"")
    store = Store()
    check = Check(store, "verify", None, frozenset(), frozenset(), "files")
    defect = ev.check_stream(
        check, f"{d}/", _manifest(d), None, 0, 10, 2, 0, POOL, SIZES
    )
    assert (defect, [(k, d_, n, w) for *_, k, _, d_, _, _, n, w in store.doc()]) == (
        None,
        [
            ("judged", "", 0, ""),
            ("read", "", 0, ""),
            (
                "unjudged",
                "open ENOTDIR",
                2,
                f"verify: open of {d}/manifest raised ENOTDIR",
            ),
            (
                "unread",
                "open ENOTDIR",
                2,
                f"verify: open of {d}/manifest raised ENOTDIR",
            ),
            ("skipped", "", 2, ""),
            ("fault", "listdir ENOTDIR", 1, f"verify: listdir of {d} raised ENOTDIR"),
        ],
    )


def _plant_after_append(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[Path], object]
) -> None:
    """Run `change` on the run's directory of streams once its writers' reports
    are in, before `compact` and verify."""
    real = ev.EventlogScenario._keep_states

    def planted(
        self: ev.EventlogScenario, ctx: RunContext, states: list[dict[str, Any]]
    ) -> None:
        real(self, ctx, states)
        change(Path(ctx.workdir) / "streams")

    monkeypatch.setattr(ev.EventlogScenario, "_keep_states", planted)


def _orphans(d: Path) -> None:
    for w in (0, 1):
        (d / f"w{w:06d}/000099.seg").write_bytes(b"")


def _no_manifests(d: Path) -> None:
    for w in (0, 1):
        (d / f"w{w:06d}/manifest").unlink()


@pytest.mark.parametrize(
    ("change", "defect"),
    [
        pytest.param(
            _orphans,
            "{d}/w{w}/000099.seg is named by no line of {d}/w{w}/manifest",
            id="orphans",
        ),
        pytest.param(_no_manifests, "{d}/w{w}/manifest is missing", id="no-manifest"),
    ],
)
def test_writer_rank_reports_its_first_defect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Path], object],
    defect: str,
) -> None:
    """When both streams of a writer rank have a defect, the error names the
    first, and the rank's check counts both, which the hazards show, and a lost
    manifest is a defect of its stream."""
    _plant_after_append(monkeypatch, change)
    params = {**FIXED, "consumers": 0, "writers_per_rank": 2}
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    d = tmp_path / f"prism-{record['run_id']}/streams"
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        f"stream w000000: {defect.format(d=d, w='000000')}",
    )
    assert _segments(record)["writer_defects"] == 2


def test_a_merge_that_raises_keeps_the_ranks_in_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer whose first merge raises something other than a storage error, as
    a bug does, still meets both barriers of the second round, so the run ends
    with the writer's error on both ranks."""

    def failing(self: ev.EventlogScenario, *args: Any) -> int:
        raise AttributeError("planted")

    monkeypatch.setattr(ev.EventlogScenario, "_merge", failing)
    codes, record = run_ranks(NAME, tmp_path, {**PAIR, "compact": 2}, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {"kind": "scenario_error", "message": "planted", "rank": 0, "capability": None},
    )


def test_a_bound_below_0_leaves_the_writer_defect_as_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clocks that map every consumer read before its seal line, as the per-rank
    fake clocks of `tools/check_scenario.py` can, leave every delay unknown, and
    a flipped byte in seal 1 still fails the run with the writer's
    `verify_mismatch`."""
    to_rank0 = RunContext.to_rank0

    def early(self: RunContext, rank: int, t_ns: int) -> tuple[int, int]:
        lo, hi = to_rank0(self, rank, t_ns)
        shift = 10**15 if rank == 1 else 0
        return lo - shift, hi - shift

    def flip(d: Path) -> None:
        seal = d / "w000000/000001.seg"
        seal.write_bytes(_flipped(seal.read_bytes(), 0))

    monkeypatch.setattr(RunContext, "to_rank0", early)
    _plant_after_append(monkeypatch, flip)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    assert (codes, record["error"]["kind"], record["error"]["rank"]) == (
        [4, 4],
        "verify_mismatch",
        0,
    )
    segments = _segments(record)
    assert (
        segments["seen_in_window"],
        segments["unbounded"],
        segments["delay_p50_ns"],
        segments["delay_max_ns"],
    ) == (4, 4, None, None)


@pytest.mark.integration
def test_failed_setup_reaps_forked_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forked: list[int]
) -> None:
    """When the consumer's setup fails once rank 0's `Workers.start` returned, its
    2 writers forked, as a byte on a pipe from rank 0 tells rank 1, rank 0's
    teardown kills and reaps them, so no writer outlives the run, as each rank
    notes after its teardown. The record's error is the planted EIO of the first
    stream that rank 1 opens, which it raises only once that byte came. It runs
    rank processes, so it is an integration test."""
    gone = Notes(tmp_path / "gone")
    teardown = ev.EventlogScenario.teardown
    start = Workers.start
    started, starting = os.pipe()

    def marked(self: Workers, *args: Any, **kwargs: Any) -> None:
        try:
            start(self, *args, **kwargs)
        finally:
            os.write(starting, b"s")

    def failing(w: int, base: str, *args: Any) -> ev._Stream:
        assert select.select([started], [], [], HANG_S)[0], "rank 0 never forked"
        raise OSError(5, "planted", base)

    def noted(self: ev.EventlogScenario, ctx: Any, params: Any) -> None:
        teardown(self, ctx, params)
        gone.add([reaped(pid) for pid in forked])

    monkeypatch.setattr(Workers, "start", marked)
    monkeypatch.setattr(ev, "_Stream", failing)
    monkeypatch.setattr(ev.EventlogScenario, "teardown", noted)
    params = {**PAIR, "writers_per_rank": 2}
    try:
        codes, record = run_ranks(
            NAME, tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
        )
    finally:
        os.close(started)
        os.close(starting)
    stream = tmp_path / f"prism-{record['run_id']}" / "streams" / "w000000"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] planted: '{stream}/'",
            "rank": 1,
            "capability": None,
        },
    )
    assert sorted(gone.read(), key=len) == [[], [True, True]]


@pytest.mark.parametrize(
    ("params", "message"),
    [
        pytest.param(
            {"flush_every": 4},
            "flush_every needs flush fdatasync or fsync, since flush none never flushes",
            id="flush-every",
        ),
        pytest.param(
            {"record_median": 32},
            "Input should be greater than or equal to 64",
            id="median",
        ),
        pytest.param(
            {"segment_bytes": "2GiB"},
            "Input should be less than or equal to 1073741824",
            id="segment-bytes",
        ),
        pytest.param(
            {"compact": 1},
            "compact must be 0 or at least 2, since merging one segment changes "
            "nothing",
            id="compact-one",
        ),
        pytest.param(
            {"compact": 64, "segment_bytes": "32MiB"},
            "compact times segment_bytes must be at most 1 GiB, since verify reads "
            "each compacted segment whole",
            id="compacted-size",
        ),
        pytest.param(
            {"think_profile": "public-openhands@1"},
            "think_profile paces the calls, so it needs records_per_s=0",
            id="two-paces",
        ),
        pytest.param(
            {"think_scale": 0.1},
            "think_scale needs think_profile",
            id="scale-alone",
        ),
        pytest.param(
            {"records_per_s": 0, "think_profile": "gaps@1"},
            "think_profile gaps@1 is not installed; installed: public-openhands@1",
            id="think-profile",
        ),
        pytest.param(
            {"consume": "tail", "consumers": 0},
            "consume=tail needs consumers 1 or more, since only consumers read",
            id="tail-alone",
        ),
        pytest.param(
            {"record_sizes": "steps"},
            "record_sizes steps is not installed; installed: lognormal, "
            "swe-agent-steps@1",
            id="record-sizes",
        ),
    ],
)
def test_params_rules(params: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError) as err:
        ev.EventlogParams.model_validate(params)
    assert message in err.value.errors()[0]["msg"]


@pytest.mark.parametrize(
    ("params", "world", "nodes", "message"),
    [
        pytest.param(
            {"consumers": 2},
            2,
            None,
            "swarm.eventlog needs at least one writer rank beside its consumers, got "
            "2 ranks and 2 consumers; launch at least 3 ranks or lower consumers",
            id="no-writer",
        ),
        pytest.param(
            {},
            8,
            (1, 8),
            "placement=cross_node needs at least 2 nodes, the job has 1; set "
            "placement=same_node",
            id="one-node",
        ),
        pytest.param(
            {"consumers": 1},
            8,
            (2, 4),
            "writer 4 has no consumer on another node; set consumers to 2 or more, so "
            "consumers sit on 2 nodes",
            id="no-cross-reader",
        ),
        pytest.param({"consumers": 2}, 8, (2, 4), None, id="two-consumers"),
        pytest.param({}, 8, (2, 4), None, id="default"),
        pytest.param(
            {"consumers": 1},
            256,
            (32, 8),
            "writer 248 has no consumer on another node; set consumers to 2 or more, "
            "so consumers sit on 2 nodes",
            id="32x8-one-consumer",
        ),
        pytest.param({}, 256, (32, 8), None, id="32x8-default"),
        pytest.param(
            {},
            2,
            (1, 2),
            "placement=cross_node needs at least 2 nodes, the job has 1; set "
            "placement=same_node",
            id="default-one-node",
        ),
        pytest.param(
            {},
            1,
            None,
            "swarm.eventlog needs at least one writer rank beside its consumers, got "
            "1 ranks and 1 consumers; launch at least 2 ranks or lower consumers",
            id="default-no-writer",
        ),
        pytest.param({}, 32, (32, 1), None, id="one-rank-per-node"),
        pytest.param(
            {"placement": "same_node"}, 256, (32, 8), None, id="32x8-same-node"
        ),
        pytest.param({"consumers": 0}, 8, (1, 8), None, id="writers-only"),
    ],
)
def test_world_errors(
    params: dict[str, Any],
    world: int,
    nodes: tuple[int, int] | None,
    message: str | None,
) -> None:
    assert ev.EventlogParams.model_validate(params).world_error(world, nodes) == message


def test_unscaled() -> None:
    assert ev.EventlogParams(consumers=0).unscaled() == frozenset()
    assert ev.EventlogParams(consumers=1).unscaled() == frozenset(
        {"records_per_writer", "writers_per_rank"}
    )
    assert ev.EventlogParams().unscaled() == frozenset(
        {"records_per_writer", "writers_per_rank"}
    )


@pytest.mark.parametrize(
    ("nodes", "local", "placement", "ranks"),
    [
        (2, 1, "cross_node", [1]),
        (2, 2, "cross_node", [1, 3]),
        (2, 8, "cross_node", [7, 15]),
        (32, 8, "cross_node", [247, 255]),
        (1, 2, "same_node", [1]),
        (2, 4, "same_node", [7]),
    ],
)
def test_default_consumers_fit_the_nodes(
    nodes: int, local: int, placement: Pairing, ranks: list[int]
) -> None:
    """The default `consumers` runs on nodes of any size: under `cross_node` on
    nodes of 2 or more ranks it takes 2, one on each of the last 2 nodes, so every
    writer has a consumer on another node, and else 1."""
    params = ev.EventlogParams(placement=placement)
    world = nodes * local
    assert params.world_error(world, (nodes, local)) is None
    count = params.consumer_count(local)
    assert evaluator_ranks(world, local, count, placement) == ranks


def test_default_consumers_run_on_two_nodes_of_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the default `placement` and `consumers`, 4 ranks on 2 nodes of NFS
    run: consumers 1 and 3 read the streams of writers 2 and 0 across the nodes,
    and the record keeps `consumers` null."""
    params = {**FIXED, "poll_interval_ms": 0, "timeout_s": 5}
    codes, record = run_ranks(NAME, tmp_path, params, 4, monkeypatch, 2, _nfs)
    assert codes == [0] * 4, record["error"]
    assert record["params"]["consumers"] is None
    assert [_raw(tmp_path, record, r)["role"] for r in range(4)] == [
        "writer",
        "consumer",
        "writer",
        "consumer",
    ]
    assert _checks(record) == [
        ("close_to_open", 9, 0),
        ("visible_within_timeout", 9, 0),
    ]


def _nfs(path: str) -> TargetInfo:
    return posix.target_info(path).model_copy(update={"fs_type": "nfs"})


def _reports(defect: bool, timely: list[int] | None = None) -> list[dict[str, Any]]:
    """Writer 0 with 3 seals, and consumer r1, which read seals 0 and 1, seal 1
    short, both within the timeout unless `timely` names those that were."""
    short = "consumer r1 read 000001.seg: ends at byte 9 in record 5, the line names 90"
    return [
        {"writers": [{"w": 0, "seals": 3, "defect": defect, "intact": not defect}]},
        {
            "streams": [[0, [[0, None], [1, short]]]],
            "timely": [[0, [0, 1] if timely is None else timely]],
            "compacted": [],
            "faults": {},
        },
    ]


def test_check_reads() -> None:
    late = "w000000 seal 2 not read by consumer r1 within 120 s"
    short = _reports(False)[1]["streams"][0][1][1][1]
    faults = {"read ESTALE": 1}
    assert ev.check_reads(_reports(False), 120.0, faults) == [
        Tally("close_to_open", 2, 1, short, faults=faults),
        Tally("visible_within_timeout", 3, 1, late, faults=faults),
    ]


def test_check_reads_keeps_a_late_read_out_of_the_timely_seals() -> None:
    """Seal 1's read ended after the timeout: its short bytes still violate
    `close_to_open`, and it counts against `visible_within_timeout` as seal 2,
    which was never read, does."""
    late = "w000000 seal 1 not read by consumer r1 within 120 s"
    reports = _reports(False, timely=[0])
    short = reports[1]["streams"][0][1][1][1]
    assert ev.check_reads(reports, 120.0, {}) == [
        Tally("close_to_open", 2, 1, short),
        Tally("visible_within_timeout", 3, 2, late),
    ]


def test_check_reads_leaves_out_a_writer_defect() -> None:
    """A stream whose writer found a defect on its own client counts in no
    `close_to_open` read, so a loss that the writer's own check finds is never a
    cross-client violation."""
    late = "w000000 seal 2 not read by consumer r1 within 120 s"
    assert ev.check_reads(_reports(True), 120.0, {}) == [
        Tally("close_to_open", 0, 0, None),
        Tally("visible_within_timeout", 3, 1, late),
    ]


def test_check_reads_without_consumers() -> None:
    reports = [{"writers": [{"w": 0, "seals": 3, "defect": False}]}]
    assert ev.check_reads(reports, 120.0, {}) == []


COUNTS = (
    "torn_tails",
    "bad_lines",
    "duplicated_lines",
    "dangling_lines",
    "dangling_unresolved",
    "short_reads",
    "zero_filled_reads",
    "mismatched_reads",
)
"""The counts of a consumer's report, in `SegmentOutcome` order."""
TAIL_COUNTS = ("tail_zero_filled_reads", "tail_mismatched_reads")
"""The counts that a consumer's report adds under `consume=tail`."""


def _stream_report(
    w: int, line_ns: list[int], replays: int = 0, defect: bool = False
) -> Any:
    """Return what a writer rank's verify reports of stream `w`, with one seal per
    entry of `line_ns`."""
    return {
        "w": w,
        "seals": len(line_ns),
        "defect": defect,
        "line_ns": line_ns,
        "rename_replays": replays,
    }


def _writer(w: int, line_ns: list[int], replays: int = 0, defect: bool = False) -> Any:
    """Return the verify report of a writer rank whose one stream is `w`."""
    return {"writers": [_stream_report(w, line_ns, replays, defect)]}


def _consumer(seen: list[Any], counts: list[int] | None = None, estale: int = 0) -> Any:
    """Return a consumer's verify report with `seen` and `counts`, as many as
    given, in the order of `COUNTS` and then `TAIL_COUNTS`, or every `COUNTS` 0
    when None."""
    return {
        "seen": seen,
        "counts": dict(zip(COUNTS + TAIL_COUNTS, counts or [0] * len(COUNTS))),
        "faults": {"estale": estale},
    }


def _same(rank: int, t_ns: int) -> tuple[int, int]:
    return t_ns, t_ns


def test_segment_outcome_delay_bound() -> None:
    """Writer rank 1 starts its line at 5000 on its clock, and consumer rank 2 reads
    it at 9000 on its own. Mapped onto rank 0's clock the line starts at 3900 at the
    earliest and the read ends at 11050 at the latest, so the bound is 7150, in the
    bucket that ends at 7167, and the mapping widened it by 200 + 100 ns. One
    bound gives a max and no median, which needs 2."""
    cal = Calibration(0, 0, 0, (0, 1000, -2000), (0, 200, 100))
    reports = [
        _writer(0, []),
        _writer(1, [5000]),
        _consumer([[0, []], [1, [[0, 9000]]]]),
    ]
    got = ev.segment_outcome(reports, lambda r, t: on_rank0(t, r, cal, None), False)
    assert (
        got.seen_in_window,
        got.delay_p50_ns,
        got.delay_p99_ns,
        got.delay_max_ns,
        got.delay_censored,
        got.clock_err_max_ns,
    ) == (1, None, None, 7167, [], 300)


def test_segment_outcome_leaves_delays_unknown_after_a_bound_below_0() -> None:
    """Under the calibration of `test_segment_outcome_delay_bound`, seal 0 gives the
    same 7150 ns bound. Seal 1's line starts at 6000 on writer rank 1's clock, so at
    4900 at the earliest on rank 0's, and consumer rank 2 reads it at 1000 on its
    own, so by 3050 at the latest: a bound of -1850 ns, which only clocks that broke
    the offsets' assumption give, as per-rank fake clocks do. No bound of the window
    holds then, so every delay is null and none is named censored."""
    cal = Calibration(0, 0, 0, (0, 1000, -2000), (0, 200, 100))
    reports = [
        _writer(0, []),
        _writer(1, [5000, 6000]),
        _consumer([[0, []], [1, [[0, 9000], [1, 1000]]]]),
    ]
    got = ev.segment_outcome(reports, lambda r, t: on_rank0(t, r, cal, None), False)
    assert (
        got.seen_in_window,
        got.unbounded,
        got.delay_p50_ns,
        got.delay_p99_ns,
        got.delay_max_ns,
        got.delay_censored,
        got.clock_err_max_ns,
    ) == (2, 1, None, None, None, [], 300)


def test_segment_outcome_ranks_censored_seals_last() -> None:
    """98 seals read in the window 1 to 98 s after their lines and 2 first read
    after it: the median is the 50 s bound's bucket, and p99 and max fall among
    the censored seals."""
    seen = [[k, (k + 1) * 10**9] for k in range(98)] + [[98, None], [99, None]]
    reports = [_writer(0, [0] * 100), _consumer([[0, seen]])]
    got = ev.segment_outcome(reports, _same, False)
    assert (
        got.seen_in_window,
        got.censored,
        got.delay_p50_ns,
        got.delay_p99_ns,
        got.delay_max_ns,
        got.delay_censored,
    ) == (98, 2, 50_465_865_727, None, None, ["p99", "max"])


def test_segment_outcome_maps_a_stream_by_its_writer_rank() -> None:
    """Stream 1, the second writer of rank 0, starts its line at 5000 on rank 0's
    clock, and consumer rank 1, whose clock reads 10**6 ahead, reads it at
    1009000 on its own, so the bound is 4000 ns, in the bucket that ends at 4031."""
    reports = [
        {"writers": [_stream_report(0, []), _stream_report(1, [5000])]},
        _consumer([[0, []], [1, [[0, 1_009_000]]]]),
    ]
    got = ev.segment_outcome(reports, lambda r, t: (t - r * 10**6,) * 2, False)
    assert (got.seals, got.seen_in_window, got.delay_max_ns) == (1, 1, 4031)


def test_segment_outcome_p99_needs_100_seals() -> None:
    seen = [[k, (k + 1) * 10**9] for k in range(99)]
    reports = [_writer(0, [0] * 99), _consumer([[0, seen]])]
    got = ev.segment_outcome(reports, _same, False)
    assert (got.delay_p99_ns, got.delay_max_ns, got.delay_censored) == (
        None,
        100_931_731_455,
        [],
    )


def test_segment_outcome_counts() -> None:
    """Writer counts sum over writers and consumer counts over consumers. Of
    writer 0's 2 seals its consumer read one line after the window and never
    the other, and writer 1's consumer never read its seal, so with no bound
    in the window the median and max are censored. Tail reads count under
    `consume=tail`, those of a stream with a writer defect included."""
    reports = [
        _writer(0, [10, 20], replays=1),
        _writer(1, [30], replays=2, defect=True),
        _consumer([[0, [[0, None]]]], list(range(1, 11)), estale=9),
        _consumer([[1, []]], [10] * 10, estale=10),
    ]
    assert ev.segment_outcome(reports, _same, True) == SegmentOutcome(
        seals=3,
        rename_replays=3,
        writer_defects=1,
        seen_in_window=0,
        censored=1,
        unseen=2,
        unbounded=0,
        delay_p50_ns=None,
        delay_p99_ns=None,
        delay_max_ns=None,
        delay_censored=["p50", "max"],
        clock_err_max_ns=0,
        torn_tails=11,
        bad_lines=12,
        duplicated_lines=13,
        dangling_lines=14,
        dangling_unresolved=15,
        short_reads=16,
        zero_filled_reads=17,
        mismatched_reads=18,
        estale=19,
        tail_zero_filled_reads=19,
        tail_mismatched_reads=20,
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("params", "shape"),
    [
        pytest.param(
            {**FIXED, "consumers": 0},
            # 50 appends and 4 seals: each fsyncs and closes the held segment,
            # renames it, opens, writes, and closes the manifest, and all but the
            # last create the next segment.
            PhaseShape(
                "append+seal",
                ops=54,
                bytes=63813,
                wall_ns=539,
                calls_per_op={
                    "close": 8 / 54,
                    "fsync": 4 / 54,
                    "open": 7 / 54,
                    "rename": 4 / 54,
                    "write": 4 / 54,
                    "writev": 50 / 54,
                },
            ),
            id="held",
        ),
        pytest.param(
            {
                **FIXED,
                "consumers": 0,
                "writer_fd": "close",
                "flush": "fdatasync",
                "flush_every": 4,
            },
            # Each append opens, writes, and closes; each of 12 syncs opens,
            # fdatasyncs, and closes; each seal also fdatasyncs the manifest.
            PhaseShape(
                "append+sync+seal",
                ops=66,
                bytes=63813,
                wall_ns=1568,
                calls_per_op={
                    "close": 73 / 66,
                    "fdatasync": 16 / 66,
                    "fsync": 4 / 66,
                    "open": 73 / 66,
                    "rename": 4 / 66,
                    "write": 4 / 66,
                    "writev": 50 / 66,
                },
            ),
            id="close-sync",
        ),
        pytest.param(
            {**FIXED, "consumers": 0, "flush": "fdatasync", "flush_every": 4},
            # Each of 12 syncs fdatasyncs the held segment, and each seal also
            # fdatasyncs the manifest.
            PhaseShape(
                "append+sync+seal",
                ops=66,
                bytes=63813,
                wall_ns=651,
                calls_per_op={
                    "close": 8 / 66,
                    "fdatasync": 16 / 66,
                    "fsync": 4 / 66,
                    "open": 7 / 66,
                    "rename": 4 / 66,
                    "write": 4 / 66,
                    "writev": 50 / 66,
                },
            ),
            id="held-sync",
        ),
        pytest.param(
            {**FIXED, "consumers": 0, "flush": "fsync"},
            # Each append and each manifest line is fsynced, and so is each seal.
            PhaseShape(
                "append+seal",
                ops=54,
                bytes=63813,
                wall_ns=917,
                calls_per_op={
                    "close": 8 / 54,
                    "fsync": 58 / 54,
                    "open": 7 / 54,
                    "rename": 4 / 54,
                    "write": 4 / 54,
                    "writev": 50 / 54,
                },
            ),
            id="held-fsync",
        ),
    ],
)
def test_shape(params: dict[str, Any], shape: PhaseShape) -> None:
    """Each case runs the scenario checker over a swarm.eventlog case and took 1.5 s
    or more in each of two local 2-CPU runs, so it runs with the integration tests."""
    assert list(run_case(NAME, params).phases) == [shape]


@pytest.mark.integration
def test_compact_shape() -> None:
    """Each merge of two seals opens the merged segment and both seals, copies
    each seal by one `sendfile`, so the record's bytes are the bytes the traced
    calls move, then fsyncs, renames, announces, and unlinks. A 1 ns stonewall
    leaves one seal and so no merge, which leaves phase `compact` no time on the
    fake clock, so no compact case can pass the stonewall check. It runs the scenario
    checker over a swarm.eventlog case and took 1.5 s or more in each of two local
    2-CPU runs, so it runs with the integration tests."""
    verdict = run_case(NAME, {**FIXED, "consumers": 0, "compact": 2})
    # 63601 bytes of seals and two 42-byte compaction lines.
    assert verdict.phases[1] == PhaseShape(
        "compact",
        ops=2,
        bytes=63685,
        wall_ns=210,
        calls_per_op={
            "close": 4.0,
            "fsync": 1.0,
            "open": 4.0,
            "rename": 1.0,
            "sendfile": 2.0,
            "unlink": 2.0,
            "write": 1.0,
        },
    )
    assert [(c.id, c.ok) for c in verdict.checks if c.phase == "compact"] == [
        ("window", True),
        ("gap", True),
        ("bytes", True),
        ("ops", True),
        ("durability", None),
        ("child", None),
    ]
    assert [c.id for c in verdict.checks if c.ok is False] == ["stonewall"]


def _phases(record: dict[str, Any]) -> dict[str, tuple[int, int]]:
    return {p["name"]: (p["ops"], p["bytes"]) for p in record["phases"]}


def _raw(root: Path, record: dict[str, Any], rank: int) -> dict[str, Any]:
    path = root / "out" / f"{record['run_id']}-swarm" / f"r{rank}-append.json"
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def _segments(record: dict[str, Any]) -> dict[str, Any]:
    """Return the `segments` hazards of phase `append` of `record`."""
    result: dict[str, Any] = record["phases"][0]["hazards"]["segments"]
    return result


def _segment(root: Path, record: dict[str, Any], k: int) -> str:
    return f"{root}/prism-{record['run_id']}/streams/w000000/{k:06d}.seg"


@pytest.mark.parametrize(
    ("fail_append", "fail_stop", "expected_codes", "expected_error"),
    [
        pytest.param(False, False, [0], None, id="healthy"),
        pytest.param(
            True,
            False,
            [4],
            {
                "kind": "scenario_error",
                "message": "[Errno 28] No space left on device",
                "rank": 0,
                "capability": None,
            },
            id="append-enospc",
        ),
        pytest.param(
            True,
            True,
            [4],
            {
                "kind": "scenario_error",
                "message": "[Errno 28] No space left on device; rank 0 also failed, "
                "scenario_error: [Errno 5] Input/output error",
                "rank": 0,
                "capability": None,
            },
            id="append-enospc-and-stop-eio",
        ),
    ],
)
def test_release_closes_held_segment_even_if_stop_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_append: bool,
    fail_stop: bool,
    expected_codes: list[int],
    expected_error: dict[str, object] | None,
) -> None:
    """A failed append leaves the writer's held segment fd to release, which
    closes it before teardown even if stop raises first."""
    release = ev.EventlogScenario.release
    teardown = ev.EventlogScenario.teardown
    held: list[str] | None = None

    def put_with_fault(
        self: ev.EventlogScenario,
        fd: int,
        parts: list[memoryview | bytes],
        n: int,
        params: ev.EventlogParams,
    ) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def stop_with_fault(self: Workers, ctx: RunContext) -> None:
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    def release_with_workers(
        self: ev.EventlogScenario, ctx: RunContext, params: ev.EventlogParams
    ) -> None:
        self._workers = Workers(1, str)
        release(self, ctx, params)

    def observe_teardown(
        self: ev.EventlogScenario, ctx: RunContext, params: ev.EventlogParams
    ) -> None:
        nonlocal held
        held = []
        for fd in os.listdir("/proc/self/fd"):
            with suppress(OSError):
                target = os.readlink(f"/proc/self/fd/{fd}")
                if Path(target).is_relative_to(tmp_path):
                    held.append(target)
        teardown(self, ctx, params)

    if fail_append:
        monkeypatch.setattr(ev.EventlogScenario, "_put", put_with_fault)
    if fail_stop:
        monkeypatch.setattr(Workers, "stop", stop_with_fault)
        monkeypatch.setattr(ev.EventlogScenario, "release", release_with_workers)
    monkeypatch.setattr(ev.EventlogScenario, "teardown", observe_teardown)
    params = {
        "writers_per_rank": 1,
        "writer_fd": "held",
        "consumers": 0,
        "records_per_writer": 1,
        "records_per_s": 0,
        "duration_s": None,
    }
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    assert (codes, record["error"], held) == (expected_codes, expected_error, [])


@pytest.mark.parametrize(
    ("how", "error"),
    [
        pytest.param("ok", None, id="complete"),
        pytest.param("send", "[Errno 105] planted first END send failure", id="send"),
        pytest.param(
            "read", "[Errno 5] planted second END report read failure", id="read"
        ),
    ],
)
def test_eventlog_raw_needs_every_writer_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, error: str | None
) -> None:
    """A failed END send or report read leaves no raw writer file."""
    plant_end(monkeypatch, "append", how)
    params = {**FIXED, "consumers": 0, "writers_per_rank": 2, "records_per_writer": 2}
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    if error is None:
        assert (codes, record["error"]) == ([0], None)
        assert _raw(tmp_path, record, 0) == {
            "role": "writer",
            "writers": [
                {"appended": 2, "seals": 1, "rename_replays": 0},
                {"appended": 2, "seals": 1, "rename_replays": 0},
            ],
        }
    else:
        assert (codes, record["error"]["message"]) == ([4], error)
        assert list((tmp_path / "out").glob("*-swarm/r0-append.json")) == []


def test_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    phases = _phases(record)
    assert (codes, record["status"]) == ([0, 0], "ok")
    assert [(p["name"], p["window"]) for p in record["phases"]] == [
        ("append", None),
        ("seal", "append"),
        ("poll", "append"),
        ("query", "append"),
    ]
    assert (phases["append"], phases["seal"], phases["query"]) == (
        (50, 63601),
        (4, 212),
        (4, 63601),
    )
    assert [
        (s["property"], s["checked"], s["violations"]) for s in record["semantics"]
    ] == [
        ("close_to_open", 4, 0),
        ("visible_within_timeout", 4, 0),
    ]
    assert _raw(tmp_path, record, 0) == {
        "role": "writer",
        "writers": [{"appended": 50, "seals": 4, "rename_replays": 0}],
    }
    # The ranks share one clock, so each bound is the time from the line's write to
    # the look that read it.
    segments = _segments(record)
    p50, top = segments.pop("delay_p50_ns"), segments.pop("delay_max_ns")
    assert 0 < p50 <= top < 10**9
    assert segments == {
        "seals": 4,
        "rename_replays": 0,
        "writer_defects": 0,
        "seen_in_window": 4,
        "censored": 0,
        "unseen": 0,
        "unbounded": 0,
        "delay_p99_ns": None,
        "delay_censored": [],
        "clock_err_max_ns": segments["clock_err_max_ns"],
        **dict.fromkeys(COUNTS, 0),
        "estale": 0,
        **dict.fromkeys(TAIL_COUNTS, None),
    }
    assert [p["hazards"] for p in record["phases"][1:]] == [None] * 3
    assert _raw(tmp_path, record, 1) == {
        "role": "consumer",
        "streams": [0],
        **dict.fromkeys(COUNTS, 0),
        "estale": 0,
        "faults": {},
    }


def test_reopen_poll(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    params = {**PAIR, "poll": "reopen"}
    codes, record = run_ranks(NAME, tmp_path, params, 2, monkeypatch)
    assert (codes, [s["checked"] for s in record["semantics"]]) == ([0, 0], [4, 4])


@pytest.mark.parametrize(
    ("size", "offset", "poll", "tail"),
    [
        pytest.param(106, 53, "stat", b"b" * 53, id="stat-grown"),
        pytest.param(106, 106, "reopen", b"", id="reopen-same"),
        pytest.param(53, 106, "stat", b"", id="stat-shrank"),
        pytest.param(53, 106, "reopen", b"", id="reopen-shrank"),
    ],
)
def test_look_returns_the_manifest_size_it_saw(
    tmp_path: Path, size: int, offset: int, poll: Literal["stat", "reopen"], tail: bytes
) -> None:
    """A look gives the observed size even when it finds no bytes past offset."""
    path = tmp_path / "manifest"
    path.write_bytes((b"a" * 53 + b"b" * 53)[:size])
    got: tuple[object, ...] = ev._look(str(path), offset, poll)
    assert got == (tail, None, size)


def test_a_stat_look_whose_open_fails_keeps_its_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `stat`, a look whose open fails after its stat gives the size the
    stat returned beside the open's fault."""
    path = tmp_path / "manifest"
    path.write_bytes(b"a" * 53 + b"b" * 53)
    real_open = os.open

    def open_stale(file: str | Path, *args: Any, **kwargs: Any) -> int:
        if str(file) == str(path):
            raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), str(path))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_stale)
    assert ev._look(str(path), 53, "stat") == (
        Fault("open", "ESTALE", str(path)),
        None,
        106,
    )


def test_a_reopen_look_whose_fstat_fails_gives_no_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under `reopen`, a look whose fstat fails gives the fstat's fault and no
    size."""
    path = tmp_path / "manifest"
    path.write_bytes(b"a" * 53 + b"b" * 53)
    real_fstat = os.fstat
    target = path.stat()

    def fstat_error(fd: int) -> os.stat_result:
        st = real_fstat(fd)
        if os.path.samestat(st, target):
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return st

    monkeypatch.setattr(os, "fstat", fstat_error)
    assert ev._look(str(path), 53, "reopen") == (
        Fault("fstat", "EIO", str(path)),
        None,
        None,
    )


@pytest.mark.parametrize(
    "case", ["stat-local", "stat-nfs4", "reopen-local", "stat-nocto", "healthy"]
)
def test_a_manifest_look_below_one_already_read_is_wrong_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A manifest size below one already seen is wrong data with close_to_open."""
    sizes: list[int] = []
    planted: list[int] = []

    def reported_size(size: int) -> int:
        if not planted and (largest := max(sizes, default=0)) >= 53:
            planted.append(largest)
            return largest - 1
        sizes.append(size)
        return size

    real_stat_size = faults.stat_size
    real_fstat = os.fstat

    def stat_size(path: str | Path) -> int | Fault:
        size = real_stat_size(path)
        if str(path).endswith("/manifest") and isinstance(size, int):
            return reported_size(size)
        return size

    def fstat(fd: int) -> os.stat_result:
        result = real_fstat(fd)
        if (
            threading.current_thread().name.startswith("rank")
            and thread_rank() == 1
            and os.readlink(f"/proc/self/fd/{fd}").endswith("/manifest")
        ):
            size = reported_size(result.st_size)
            if size != result.st_size:
                fields = list(result[:10])
                fields[6] = size
                return os.stat_result(fields)
        return result

    def nfs4(path: str) -> TargetInfo:
        return posix.target_info(path).model_copy(update={"fs_type": "nfs4"})

    params = PAIR
    if case == "reopen-local":
        params = {**PAIR, "poll": "reopen"}
        monkeypatch.setattr(os, "fstat", fstat)
    elif case != "healthy":
        monkeypatch.setattr(ev, "stat_size", stat_size)
    probes = {"stat-nfs4": nfs4, "stat-nocto": _nocto}
    kw: dict[str, Any] = {"probe": probes[case]} if case in probes else {}
    codes, record = run_ranks(NAME, tmp_path, params, 2, monkeypatch, **kw)
    assert [
        (s["property"], s["promised"], s["checked"], s["violations"])
        for s in record["semantics"]
    ] == (
        [
            ("close_to_open", False, 4, 0),
            ("visible_within_timeout", False, 4, 0),
        ]
        if case == "stat-nocto"
        else [
            ("close_to_open", True, 4, 0),
            ("visible_within_timeout", False, 4, 0),
        ]
    )
    if case != "healthy":
        assert len(planted) == 1
    if case in ("stat-nocto", "healthy"):
        assert (codes, record["status"], record["error"]) == ([0, 0], "ok", None)
        return

    [m] = planted
    manifest = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/manifest"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": (
                f"consumer r1 look at {manifest} gave {m - 1} bytes after one gave {m}"
            ),
            "rank": 1,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("records", "seals"),
    [
        pytest.param(16, 1, id="empty-open-removed"),
        pytest.param(17, 2, id="final-seal"),
    ],
)
def test_stonewalled_writer_seals_after_the_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, records: int, seals: int
) -> None:
    """Under a stonewall a writer that ran out of records seals what its open
    segment holds after the window, or removes it when a seal emptied it, and its
    consumer reads that last seal in the drain. At 1 KiB a record, record 16
    seals a 16 KiB segment. Each rank sleeps for real, so the consumer's drain
    waits for the writer's seal after the window."""
    params = {
        "duration_s": 0.5,
        "records_per_writer": records,
        "record_sigma": 0,
        "segment_bytes": "16KiB",
        "placement": "same_node",
        "poll_interval_ms": 50,
    }
    codes, record = run_ranks(
        NAME, tmp_path, params, 2, monkeypatch, own_clock=PacedClock
    )
    phases = _phases(record)
    [writer] = _raw(tmp_path, record, 0)["writers"]
    assert (codes, phases["seal"][0], writer["seals"]) == ([0, 0], 1, seals)
    assert [(s["checked"], s["violations"]) for s in record["semantics"]] == [
        (seals, 0),
        (seals, 0),
    ]


def _hold_looks(monkeypatch: pytest.MonkeyPatch, lines: int, early: int = 0) -> None:
    """Hold the writers' first seal line until the consumer's first `early` looks
    are done, and each later look until the writers have announced `lines` seal
    lines, so which lines each look finds never depends on how the host schedules
    the rank threads. A hold that has not ended after `HANG_S`, which only a run
    whose other rank failed reaches, fails its rank."""
    announce, look = ev._announce, ev._look
    announced, looked = [0], [0]
    moved = threading.Condition()

    def counted(manifest: str, line: bytes, params: Any) -> None:
        with moved:
            assert moved.wait_for(lambda: looked[0] >= early, HANG_S), (
                f"the consumer made no {early} looks in {HANG_S} s"
            )
        announce(manifest, line, params)
        with moved:
            announced[0] += 1
            moved.notify_all()

    def held(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        with moved:
            if looked[0] >= early:
                assert moved.wait_for(lambda: announced[0] >= lines, HANG_S), (
                    f"the writers announced no {lines} lines in {HANG_S} s"
                )
        got = look(manifest, offset, poll)
        with moved:
            looked[0] += 1
            moved.notify_all()
        return got

    monkeypatch.setattr(ev, "_announce", counted)
    monkeypatch.setattr(ev, "_look", held)


def _settled(
    monkeypatch: pytest.MonkeyPatch, writers: int, wait_s: float = HANG_S
) -> dict[str, Any]:
    """Return the `clock` and `sleep` for `run_ranks` that put every rank of a run
    of fixed work on one `SharedClock` and make its consumers and its `writers`
    take turns, so a host that stalls a rank thread changes no outcome. A
    writer's sleep waits until each consumer of its stream has looked past every
    line it announced, so a consumer's start, which has looked past no line yet,
    wakes a writer that has announced none. A consumer's look at a manifest waits
    until the manifest holds a line this consumer has not looked past, or each
    writer has ended its `_write` or waits in a sleep for a look, and only a look
    that no new line released moves the clock, by 10 ms. So a consumer's
    `timeout_s` runs out only when no writer can announce a line before the
    consumer looks again. A wait whose condition still fails after `wait_s` fails
    its rank."""
    announce, look = ev._announce, ev._look
    write, consume = ev.EventlogScenario._write, ev.EventlogScenario._consume
    clock = SharedClock()
    turn = threading.Condition()
    lines: Counter[str] = Counter()
    looked: dict[tuple[int, str], int] = {}
    parked: Counter[str] = Counter()
    ended = [0]
    writing = threading.local()

    def caught_up(manifest: str) -> bool:
        keys = [k for k in looked if k[1] == manifest]
        return bool(keys) and all(looked[k] >= lines[manifest] for k in keys)

    def stuck() -> bool:
        waiting = sum(n for m, n in parked.items() if not caught_up(m))
        return ended[0] + waiting == writers

    def counted(manifest: str, line: bytes, params: Any) -> None:
        announce(manifest, line, params)
        with turn:
            lines[manifest] += 1
            turn.notify_all()

    def wrote(self: ev.EventlogScenario, *args: Any) -> None:
        writing.manifest = self._manifest
        try:
            write(self, *args)
        finally:
            writing.manifest = None
            with turn:
                ended[0] += 1
                turn.notify_all()

    def consumed(self: ev.EventlogScenario, *args: Any) -> None:
        assert self._streams is not None
        keys = [(threading.get_ident(), s.manifest) for s in self._streams]
        with turn:
            looked.update(dict.fromkeys(keys, 0))
            turn.notify_all()
        try:
            consume(self, *args)
        finally:
            with turn:
                looked.update(dict.fromkeys(keys, sys.maxsize))
                turn.notify_all()

    def held(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        key = (threading.get_ident(), manifest)
        with turn:
            assert turn.wait_for(
                lambda: lines[manifest] > looked[key] or stuck(), wait_s
            ), f"no line came to {manifest} in {wait_s} s"
            fresh, seen = lines[manifest] > looked[key], lines[manifest]
        got = look(manifest, offset, poll)
        with turn:
            looked[key] = seen
            turn.notify_all()
        if not fresh:
            clock.advance(10**7)
        return got

    def sleep(ns: int) -> None:
        manifest = getattr(writing, "manifest", None)
        if manifest is not None:
            with turn:
                parked[manifest] += 1
                turn.notify_all()
                assert turn.wait_for(lambda: caught_up(manifest), wait_s), (
                    f"no consumer looked at {manifest} in {wait_s} s"
                )
                parked[manifest] -= 1
        clock.advance(ns)

    monkeypatch.setattr(ev, "_announce", counted)
    monkeypatch.setattr(ev, "_look", held)
    monkeypatch.setattr(ev.EventlogScenario, "_write", wrote)
    monkeypatch.setattr(ev.EventlogScenario, "_consume", consumed)
    return {"clock": clock, "sleep": sleep}


def _cells(fn: Callable[..., Any]) -> dict[str, Any]:
    """The variables of its enclosing function that the closure `fn` reads."""
    cells = fn.__closure__ or ()
    return dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in cells)))


def test_settled_wakes_a_writer_parked_before_its_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `_settled`, a paced writer that sleeps before it announces a line,
    while no consumer of its stream has started, waits until one has. The
    consumer's start wakes it: the writer ends, and the consumer's look then finds
    every writer ended. The test starts the consumer once the writer waits, which
    it reads from `_settled`'s own count. `_settled`'s waits end only after
    `HOLD_S` here, so a writer that the start does not wake is still waiting when
    the test stops waiting for it at `HANG_S`."""
    timing: dict[str, Any] = {}

    def write(self: Any, *args: Any) -> None:
        timing["sleep"](10**6)

    def consume(self: Any, *args: Any) -> None:
        ev._look("m", 0, "stat")

    monkeypatch.setattr(ev.EventlogScenario, "_write", write)
    monkeypatch.setattr(ev.EventlogScenario, "_consume", consume)
    monkeypatch.setattr(ev, "_look", lambda manifest, offset, poll: (b"", None, 0))
    timing.update(_settled(monkeypatch, 1, wait_s=HOLD_S))
    wrote: Callable[..., object] = ev.EventlogScenario._write
    consumed: Callable[..., object] = ev.EventlogScenario._consume
    shared = _cells(timing["sleep"])
    turn, parked = shared["turn"], shared["parked"]
    errors: list[AssertionError] = []

    def start(step: Callable[[], object]) -> threading.Thread:
        def run() -> None:
            try:
                step()
            except AssertionError as err:
                errors.append(err)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    writer = start(lambda: wrote(SimpleNamespace(_manifest="m")))
    with turn:
        assert turn.wait_for(lambda: parked["m"] == 1, HANG_S)
    stream = SimpleNamespace(manifest="m")
    consumer = start(lambda: consumed(SimpleNamespace(_streams=[stream])))
    writer.join(HANG_S)
    assert not writer.is_alive(), f"the writer still waited after {HANG_S} s"
    consumer.join(HANG_S)
    assert (errors, consumer.is_alive()) == ([], False)


def test_seal_read_after_the_window_is_censored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Looks in the window see only the first seal line, so the consumer first
    reads the final seal's line in the drain. That seal gives no delay bound and
    ranks after the first seal's, so the max is censored. The first look comes
    before the first seal line and the later ones after it, so a stalled writer
    cannot announce it after the window, and a stalled consumer cannot read it at
    a clock reading before the writer's, as each rank's clock counts only its own
    sleeps."""
    _hold_looks(monkeypatch, 1, early=1)
    look, drain = ev._look, ev.EventlogScenario._drain
    draining = [False]

    def hidden(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        got, shut, size = look(manifest, offset, poll)
        if draining[0] or isinstance(got, Fault):
            return got, shut, size
        return got[: max(0, ev.SEAL_LINE_BYTES - offset)], shut, size

    def late(self: ev.EventlogScenario, ctx: Any, params: Any) -> None:
        draining[0] = True
        drain(self, ctx, params)

    monkeypatch.setattr(ev, "_look", hidden)
    monkeypatch.setattr(ev.EventlogScenario, "_drain", late)
    params = {
        "duration_s": 0.2,
        "records_per_writer": 17,
        "record_sigma": 0,
        "segment_bytes": "16KiB",
        "placement": "same_node",
        "poll_interval_ms": 50,
    }
    codes, record = run_ranks(
        NAME, tmp_path, params, 2, monkeypatch, own_clock=PacedClock
    )
    segments = _segments(record)
    assert (codes, record["status"]) == ([0, 0], "ok")
    assert (
        segments["seals"],
        segments["seen_in_window"],
        segments["censored"],
        segments["unseen"],
        segments["delay_p50_ns"] is not None,
        segments["delay_max_ns"],
        segments["delay_censored"],
    ) == (2, 1, 1, 0, True, None, ["max"])


def test_drain_fault_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An EIO on the consumer's read of a writer's `done` file in the drain is
    counted, and the next read gets the seal count, so both checks judge every
    seal and the run fails after them, with a storage error of phase `append`."""
    left = [1]

    def planted(path: str) -> tuple[bytes | Fault, Fault | None]:
        if path.endswith("/done") and left[0]:
            left[0] -= 1
            return Fault("open", "EIO", path), None
        return read_whole_and_close(path)

    monkeypatch.setattr(ev, "read_whole_and_close", planted)
    params = {
        "duration_s": 0.5,
        "records_per_writer": 17,
        "record_sigma": 0,
        "segment_bytes": "16KiB",
        "placement": "same_node",
        "poll_interval_ms": 50,
    }
    codes, record = run_ranks(
        NAME, tmp_path, params, 2, monkeypatch, own_clock=PacedClock
    )
    done = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/done"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": "append faults: open EIO 1, first consumer r1 drain: open of "
            f"{done} raised EIO; 2 of 2 segment reads checked",
            "rank": 1,
            "capability": None,
        },
    )
    assert [s["checked"] for s in record["semantics"]] == [2, 2]


@pytest.mark.parametrize("hold_seals", [False, True], ids=["healthy", "late-seals"])
def test_a_drain_that_raises_keeps_its_faults_in_the_raw_doc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold_seals: bool
) -> None:
    """The healthy case reads both seals in the window. The late-seals case
    holds both announcements until the drain starts and reads both seals
    there. The drain sees ENOENT on `done` until the consumer judges both
    seals. Its next read of `done` meets EIO, and its next look at the manifest
    raises EMFILE. The record reports EMFILE first, then the EIO with 2 of 2
    segment reads checked. The consumer's raw doc keeps the EIO even though the
    drain raises."""
    draining = threading.local()
    window_ended = threading.Event()
    seals_announced = threading.Event()
    announced = 0
    real_drain, real_look = ev.EventlogScenario._drain, ev._look
    announce = ev._announce

    def announce_seal(manifest: str, line: bytes, params: ev.EventlogParams) -> None:
        nonlocal announced
        if hold_seals:
            assert window_ended.wait(HANG_S), "the consumer did not start its drain"
        announce(manifest, line, params)
        announced += 1
        if announced == 2:
            seals_announced.set()

    def planted(path: str) -> tuple[bytes | Fault, Fault | None]:
        consumer: ev.EventlogScenario | None = getattr(draining, "consumer", None)
        if consumer is not None and path.endswith("/done"):
            assert consumer._streams is not None
            if len(consumer._streams[0].judged) < 2:
                return Fault("open", "ENOENT", path), None
            draining.eio = True
            return Fault("open", "EIO", path), None
        return read_whole_and_close(path)

    def look(manifest: str, offset: int, poll: Any) -> Any:
        if getattr(draining, "eio", False):
            later_error("EMFILE", manifest)
        if not hold_seals or window_ended.is_set():
            assert seals_announced.wait(HANG_S), "the writer did not announce 2 seals"
        return real_look(manifest, offset, poll)

    def drain(self: ev.EventlogScenario, ctx: Any, params: Any) -> None:
        draining.consumer = self
        window_ended.set()
        real_drain(self, ctx, params)

    monkeypatch.setattr(ev, "_announce", announce_seal)
    monkeypatch.setattr(os, "fsync", lambda _fd: None)
    monkeypatch.setattr(ev, "read_whole_and_close", planted)
    monkeypatch.setattr(ev, "_look", look)
    monkeypatch.setattr(ev.EventlogScenario, "_drain", drain)
    params = {
        "duration_s": 0.5,
        "records_per_writer": 17,
        "record_sigma": 0,
        "segment_bytes": "16KiB",
        "placement": "same_node",
        "poll_interval_ms": 50,
    }
    codes, record = run_ranks(
        NAME, tmp_path, params, 2, monkeypatch, own_clock=TickingClock
    )
    stream = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    eio = f"consumer r1 drain: open of {stream}/done raised EIO"
    raw = tmp_path / "out" / f"{record['run_id']}-swarm" / "r1-append.json"
    doc = json.loads(raw.read_text())
    assert (codes, record["error"], doc["faults"], doc["fault_first"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": (
                f"open of {stream}/manifest {EMFILE_WORDS}; rank 1 also failed, "
                f"io_error: append faults: open EIO 1, first {eio}; 2 of 2 segment "
                "reads checked"
            ),
            "rank": 1,
            "capability": None,
        },
        {"open EIO": 1},
        {"open EIO": eio},
    )


@pytest.mark.parametrize(
    "garbled", [b"", b"\x00\x00\n", b"1"], ids=["empty", "zeros", "short"]
)
def test_drain_reads_a_garbled_done_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, garbled: bytes
) -> None:
    """A read of a writer's `done` file in the drain that is not one whole count is
    read again, and the next read gets the seal count, so the run ends ok. Looks
    hide seal 1 until the one after the garbled read, so taking the short `1` of
    `2\n` as the count would end the drain before seal 1 is read."""
    left, hide, garbled_read = [1], [True], [False]
    look = ev._look

    def planted(path: str) -> tuple[bytes | Fault, Fault | None]:
        if path.endswith("/done") and left[0]:
            left[0] -= 1
            garbled_read[0] = True
            return garbled, None
        return read_whole_and_close(path)

    def starved(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        got, shut, size = look(manifest, offset, poll)
        if not hide[0] or isinstance(got, Fault):
            return got, shut, size
        hide[0] = not garbled_read[0]
        return got[: max(0, ev.SEAL_LINE_BYTES - offset)], shut, size

    monkeypatch.setattr(ev, "_look", starved)
    monkeypatch.setattr(ev, "read_whole_and_close", planted)
    params = {
        "duration_s": 0.5,
        "records_per_writer": 17,
        "record_sigma": 0,
        "segment_bytes": "16KiB",
        "placement": "same_node",
        "poll_interval_ms": 50,
    }
    codes, record = run_ranks(
        NAME, tmp_path, params, 2, monkeypatch, own_clock=PacedClock
    )
    assert (codes, left) == ([0, 0], [0])
    assert [(s["checked"], s["violations"]) for s in record["semantics"]] == [
        (2, 0),
        (2, 0),
    ]


@pytest.mark.parametrize("call", ["open", "read", "close"])
def test_drain_waits_out_only_a_missing_done_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    """The consumer's first read of a writer's `done` file in the drain that finds
    it meets ENOENT in its open (`open`), its read (`read`), or its close
    (`close`). After a failed open or read, the drain reads `done` once more and
    gets the seal count 2, and after a failed open the run ends ok with no fault.
    After a failed close, the drain keeps the count it read and reads `done` no
    more. The ENOENT of the read or the close, a storage error of the consumer,
    fails the run once the checks are recorded."""
    planted: list[str] = []
    retried: list[bytes | Fault] = []

    def enoent(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = read_whole_and_close(path)
        if not path.endswith("/done") or threading.current_thread().name != "rank1":
            return got, shut
        if planted:
            retried.append(got)
            return got, shut
        if isinstance(got, Fault):
            return got, shut
        planted.append(path)
        if call == "open":
            return Fault("open", "ENOENT", path), None
        if call == "read":
            return _cut_read("read", "ENOENT", b"", path), None
        return got, Fault("close", "ENOENT", path)

    monkeypatch.setattr(ev, "read_whole_and_close", enoent)
    params = {
        "duration_s": 0.05,
        "records_per_writer": 17,
        "record_sigma": 0,
        "segment_bytes": "16KiB",
        "placement": "same_node",
        "poll_interval_ms": 10,
    }
    codes, record = run_ranks(
        NAME, tmp_path, params, 2, monkeypatch, own_clock=PacedClock
    )
    want = None
    if call != "open":
        want = {
            "kind": "io_error",
            "message": f"append faults: {call} ENOENT 1, first consumer r1 drain: "
            f"{call} of {planted[0]} raised ENOENT; 2 of 2 segment reads checked",
            "rank": 1,
            "capability": None,
        }
    raw = _raw(tmp_path, record, 1)
    assert (codes, len(planted), retried, record["error"], raw["faults"]) == (
        [4, 4] if want else [0, 0],
        1,
        [] if call == "close" else [b"2\n"],
        want,
        {f"{call} ENOENT": 1} if want else {},
    )


def test_fixed_work_consumer_waits_from_its_last_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `duration_s` null a consumer stops `timeout_s` after its last new line,
    not after its start. A writer seals one 4 KiB record every 0.2 s, so the
    sixth seal comes 1 s in, past the 0.9 s timeout but within it of the fifth.
    The ranks take turns on one clock, so a stalled rank thread moves no
    reading."""
    params = {
        "duration_s": None,
        "records_per_writer": 6,
        "records_per_s": 5,
        "record_median": 4096,
        "record_sigma": 0,
        "segment_bytes": 4096,
        "placement": "same_node",
        "poll_interval_ms": 20,
        "timeout_s": 0.9,
    }
    codes, record = run_ranks(
        NAME, tmp_path, params, 2, monkeypatch, **_settled(monkeypatch, 1)
    )
    assert (codes, _phases(record)["seal"][0]) == ([0, 0], 6)
    assert [(s["checked"], s["violations"]) for s in record["semantics"]] == [
        (6, 0),
        (6, 0),
    ]


def test_fixed_work_consumer_reads_nothing_after_its_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `duration_s` null a consumer's first segment read ends past
    `timeout_s` after the look that found its line, so no other read starts,
    and that read is judged but not counted as read within the timeout."""
    own, clocks = _clocks(PacedClock)
    reads = [0]

    def late_read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got = read_into_and_close(path, view)
        reads[0] += 1
        if reads[0] == 1:
            FakeClock.advance(clocks[threading.get_ident()], 6 * 10**9)
        return got

    monkeypatch.setattr(ev, "read_into_and_close", late_read)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch, own_clock=own)
    assert (codes, reads, _phases(record)["query"][0]) == ([0, 0], [1], 1)
    assert [(s["checked"], s["violations"]) for s in record["semantics"]] == [
        (1, 0),
        (4, 4),
    ]


def test_default_writer_runs_to_the_stonewall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the default pace a writer appends 50 records in a 0.05 s window and
    still has records left of its 1,000, so no rank runs out before the
    stonewall."""
    params = {"duration_s": 0.05, "records_per_writer": 1000, "placement": "same_node"}
    codes, record = run_ranks(
        NAME, tmp_path, params, 2, monkeypatch, own_clock=TickingClock
    )
    [append] = [p for p in record["phases"] if p["name"] == "append"]
    assert (codes, append["ops"], append["exhausted_ranks"]) == ([0, 0], 50, 0)


def test_waits_end_at_the_stonewall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer due every 2 s and a consumer that polls every 60 s each stop at
    the 1 s stonewall, so neither stretches the window."""
    params = {
        "duration_s": 1,
        "records_per_writer": 8,
        "records_per_s": 0.5,
        "poll_interval_ms": 60_000,
        "placement": "same_node",
        "timeout_s": 1,
    }
    codes, record = run_ranks(
        NAME, tmp_path, params, 2, monkeypatch, own_clock=TickingClock
    )
    [append] = [p for p in record["phases"] if p["name"] == "append"]
    durations = [r["duration_ns"] for r in append["per_rank"]]
    assert codes == [0, 0]
    assert all(10**9 <= d < 10**9 + 10**6 for d in durations), durations
    assert [r["ops"] for r in append["per_rank"]] == [1, 0]


class LateClock(FakeClock):
    """A clock that each reading moves 1 ns, as `TickingClock` does, and whose
    every sleep wakes 0.2 s late."""

    def now_ns(self) -> int:
        ns = super().now_ns()
        super().advance(1)
        return ns

    def advance(self, ns: int) -> None:
        super().advance(ns + 2 * 10**8)


@pytest.mark.parametrize(
    "params",
    [
        # Record 1 is due at 0.5 s, and its wait wakes at 0.7 s, past the
        # stonewall.
        pytest.param({"duration_s": 0.6, "records_per_s": 2}, id="late-wake"),
        # The stonewall passes before record 0, which every writer still appends.
        pytest.param({"duration_s": 1e-9, "records_per_s": 1}, id="first-record"),
    ],
)
def test_a_wait_past_the_stonewall_starts_no_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, Any]
) -> None:
    run = {"records_per_writer": 4, "consumers": 0, **params}
    codes, record = run_ranks(NAME, tmp_path, run, 1, monkeypatch, own_clock=LateClock)
    assert (codes, _phases(record)["append"][0]) == ([0], 1)


def _clocks(clock: Callable[[], FakeClock]) -> tuple[Callable[[], FakeClock], Any]:
    """Return a factory of rank clocks from `clock` and the map from each rank
    thread to the clock it made, so a planted call moves its own rank's clock."""
    made: dict[int, FakeClock] = {}

    def own() -> FakeClock:
        made[threading.get_ident()] = clock()
        return made[threading.get_ident()]

    return own, made


def test_an_append_past_the_stonewall_starts_no_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each 4 KiB record fills a segment. Record 1's append ends past the
    stonewall, so its seal starts no op in the window and the writer seals it
    after the window."""
    own, clocks = _clocks(TickingClock)
    writev, calls = os.writev, [0]

    def late(fd: int, parts: Any) -> int:
        calls[0] += 1
        if calls[0] == 2:
            clocks[threading.get_ident()].advance(3 * 10**8)
        return writev(fd, parts)

    monkeypatch.setattr(os, "writev", late)
    params = {
        "consumers": 0,
        "duration_s": 0.2,
        "records_per_writer": 3,
        "records_per_s": 0,
        "record_median": "4KiB",
        "record_sigma": 0,
        "segment_bytes": "4KiB",
    }
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch, own_clock=own)
    phases = _phases(record)
    [writer] = _raw(tmp_path, record, 0)["writers"]
    assert (codes, phases["append"][0], phases["seal"][0], writer["seals"]) == (
        [0],
        2,
        1,
        2,
    )


def _late_calls(
    monkeypatch: pytest.MonkeyPatch,
    clocks: dict[int, FakeClock],
    name: str,
    steps: list[int],
) -> None:
    """Make call j of `os.<name>` move its rank's clock `steps[j]` ns forward,
    past the last step none, without the extra lateness of a `LateClock`."""
    call, calls = getattr(os, name), [0]

    def late(*args: Any) -> Any:
        got = call(*args)
        if calls[0] < len(steps):
            FakeClock.advance(clocks[threading.get_ident()], steps[calls[0]])
        calls[0] += 1
        return got

    monkeypatch.setattr(os, name, late)


@pytest.mark.parametrize(
    ("duration_s", "late", "phases", "seals", "window_s"),
    [
        # Record 1's append ends at 9 s and fills the segment, and its sync ends
        # at 11 s, past the 10 s stonewall, so its seal waits for `_finish`.
        pytest.param(10, True, (2, 1, 0), 1, 11, id="sync-crosses"),
        pytest.param(10, False, (3, 1, 1), 2, 1, id="healthy"),
        # Without a stonewall the same seal and the last run in the window, each
        # fsync of a segment taking 1 s.
        pytest.param(None, True, (3, 1, 2), 2, 13, id="no-stonewall"),
    ],
)
def test_a_sync_past_the_stonewall_starts_no_seal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    duration_s: float | None,
    late: bool,
    phases: tuple[int, int, int],
    seals: int,
    window_s: int,
) -> None:
    """Each 2 KiB record fills half a segment, and every second record is
    flushed by a `sync` op. A sync that ends past the stonewall leaves the seal
    it was followed by to `_finish`, after the window, so the window ends with
    the sync. `phases` holds the ops of `append`, `sync`, and `seal`, and
    `window_s` the window's whole seconds."""
    own, clocks = _clocks(TickingClock)
    if late:
        _late_calls(monkeypatch, clocks, "writev", [0, 9 * 10**9])
    # The first fsync is the sync op, and each seal's segment fsync takes 1 s.
    # Under `flush=fsync` the manifest's fsync follows each seal's.
    _late_calls(
        monkeypatch, clocks, "fsync", [2 * 10**9 if late else 0, 10**9, 0, 10**9]
    )
    params = {
        "consumers": 0,
        "duration_s": duration_s,
        "records_per_writer": 3,
        "records_per_s": 0,
        "record_median": "2KiB",
        "record_sigma": 0,
        "segment_bytes": "4KiB",
        "flush": "fsync",
        "flush_every": 2,
    }
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch, own_clock=own)
    ops = _phases(record)
    [writer] = _raw(tmp_path, record, 0)["writers"]
    windows = {
        p["name"]: p["per_rank"][0]["duration_ns"] // 10**9 for p in record["phases"]
    }
    assert (codes, record["status"]) == ([0], "ok")
    assert (ops["append"][0], ops["sync"][0], ops["seal"][0]) == phases
    assert (writer["seals"], windows) == (
        seals,
        dict.fromkeys(("append", "sync", "seal"), window_s),
    )


@pytest.mark.parametrize(
    ("duration_s", "clock", "seals", "window_s"),
    [
        # The timer's sleep to 0.5 s wakes at 0.7 s, past the 0.6 s stonewall, so
        # the seal waits for `_finish`.
        pytest.param(0.6, LateClock, (1, 0, 1), 0.7, id="late-wake"),
        # The sleep wakes at 0.5 s and seals, which takes 1 s.
        pytest.param(0.6, TickingClock, (1, 1, 1), 1.5, id="healthy"),
        # Without a stonewall the late wake still seals, and record 1, due at
        # 1 s and appended at 1.7 s after the 1 s seal, is sealed at once.
        pytest.param(None, LateClock, (2, 2, 2), 2.7, id="no-stonewall"),
    ],
)
def test_a_timer_wake_past_the_stonewall_starts_no_seal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    duration_s: float | None,
    clock: Callable[[], FakeClock],
    seals: tuple[int, int, int],
    window_s: float,
) -> None:
    """A writer due every second seals each record on its 0.5 s timer during
    the wait for the next. A sleep that wakes past the stonewall starts no seal.
    `seals` holds the ops of `append` and `seal` and the writer's seals."""
    own, clocks = _clocks(clock)
    _late_calls(monkeypatch, clocks, "fsync", [10**9] * 2)
    params = {
        "consumers": 0,
        "duration_s": duration_s,
        "records_per_writer": 2,
        "records_per_s": 1,
        "seal_interval_s": 0.5,
    }
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch, own_clock=own)
    ops = _phases(record)
    [writer] = _raw(tmp_path, record, 0)["writers"]
    [append] = [p for p in record["phases"] if p["name"] == "append"]
    window = append["per_rank"][0]["duration_ns"]
    assert (codes, record["status"]) == ([0], "ok")
    assert (ops["append"][0], ops["seal"][0], writer["seals"]) == seals
    assert window_s * 10**9 <= window < window_s * 10**9 + 10**6, window


LATE_S = 0.6
"""How long a planted call sleeps: past the 0.5 s stonewall of `STONEWALLED`."""
STONEWALLED = {
    "duration_s": 0.5,
    "records_per_writer": 50,
    "records_per_s": 0,
    "segment_bytes": "16KiB",
    "placement": "same_node",
    "poll_interval_ms": 50,
}
"""Two unpaced writers, which seal 3 and 5 segments in the window and one more
each after it, and one consumer that polls every 50 ms."""
IN_WINDOW = {"w000000": 3, "w000001": 5}


def _hold_seals(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold the consumer's first look until both writers have announced every
    seal of their windows, and each writer's seal after its window until the
    consumer drains, so every pass finds the same lines however the host
    schedules the rank threads. A hold that has not ended after `HANG_S`, which
    only a run whose other rank failed reaches, fails its rank."""
    announce, look = ev._announce, ev._look
    drain, finish = ev.EventlogScenario._drain, ev.EventlogScenario._finish
    lines: Counter[str] = Counter()
    draining = [False]
    moved = threading.Condition()

    def counted(manifest: str, line: bytes, params: Any) -> None:
        announce(manifest, line, params)
        with moved:
            lines[os.path.basename(os.path.dirname(manifest))] += 1
            moved.notify_all()

    def held(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        with moved:
            assert moved.wait_for(lambda: lines >= Counter(IN_WINDOW), HANG_S), (
                f"the writers announced no window of seals in {HANG_S} s"
            )
        return look(manifest, offset, poll)

    def drained(self: ev.EventlogScenario, ctx: Any, params: Any) -> None:
        with moved:
            draining[0] = True
            moved.notify_all()
        drain(self, ctx, params)

    def finished(self: ev.EventlogScenario, ctx: Any, params: Any) -> None:
        with moved:
            assert moved.wait_for(lambda: draining[0], HANG_S), (
                f"the consumer did not drain in {HANG_S} s"
            )
        finish(self, ctx, params)

    monkeypatch.setattr(ev.EventlogScenario, "_finish", finished)
    monkeypatch.setattr(ev, "_announce", counted)
    monkeypatch.setattr(ev, "_look", held)
    monkeypatch.setattr(ev.EventlogScenario, "_drain", drained)


@pytest.mark.parametrize(
    ("late", "tail", "ops", "window"),
    [
        # The first look ends past the stonewall: its seals are censored, and the
        # other stream's look and every read wait for the drain.
        pytest.param("look", False, (1, 0, None), (0, 10, False), id="look"),
        # Both looks end in the window and give bounds, and the first read ends
        # past the stonewall, so no other read starts in the window.
        pytest.param("query", False, (2, 1, None), (8, 2, True), id="query"),
        # The first tail read ends past the stonewall, so the other stream's tail
        # read never starts.
        pytest.param("tail", True, (2, 8, 1), (8, 2, True), id="tail"),
        pytest.param(None, True, (None, 8, None), (8, 2, True), id="healthy"),
    ],
)
def test_consumer_starts_no_op_past_the_stonewall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    late: str | None,
    tail: bool,
    ops: tuple[int | None, int, int | None],
    window: tuple[int, int, bool],
) -> None:
    """A consumer's look, segment read, or tail read that ends past the stonewall
    is the last op it starts in the window, the rest of its reads run in the
    untimed drain, and a seal whose first look ended past the stonewall is
    censored. Without a planted delay, the consumer polls to the stonewall,
    `ops` None for a count that follows the host's speed. `ops` holds the ops of
    `poll`, `query`, and `tail`, and `window` the seals seen in the window, the
    censored ones, and whether the p50 is a bound. The ranks share one
    `SharedClock`, which only readings, the consumer's polls, and the planted
    call move. The consumer's first look waits until both writers have appended
    their every record, and its drain until they have announced all 10 seals, so
    a host that stalls the test moves no reading and every op lands on the same
    side of the stonewall."""
    announce, drain = ev._announce, ev.EventlogScenario._drain
    written = threading.Condition()
    writers, seals = [0], [0]

    def announced(*args: Any) -> None:
        announce(*args)
        with written:
            seals[0] += 1
            written.notify_all()

    def drained(self: ev.EventlogScenario, *args: Any) -> None:
        with written:
            assert written.wait_for(lambda: seals[0] == 10, HANG_S), (
                f"the writers announced no 10 seals in {HANG_S} s"
            )
        drain(self, *args)

    monkeypatch.setattr(ev, "_announce", announced)
    monkeypatch.setattr(ev.EventlogScenario, "_drain", drained)
    _hold_seals(monkeypatch)
    look, write = ev._look, ev.EventlogScenario._write
    moved = [False]
    clock = SharedClock()

    def wrote(self: ev.EventlogScenario, *args: Any) -> None:
        write(self, *args)
        with written:
            writers[0] += 1
            written.notify_all()

    def delay(when: str) -> None:
        if late == when and not moved[0]:
            moved[0] = True
            clock.advance(round(LATE_S * 10**9))

    def late_look(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        with written:
            assert written.wait_for(lambda: writers[0] == 2, HANG_S), (
                f"the writers did not both end in {HANG_S} s"
            )
        got = look(manifest, offset, poll)
        delay("look")
        return got

    def late_read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got = read_into_and_close(path, view)
        delay("tail" if path.endswith(".open") else "query")
        return got

    monkeypatch.setattr(ev.EventlogScenario, "_write", wrote)
    monkeypatch.setattr(ev, "_look", late_look)
    monkeypatch.setattr(ev, "read_into_and_close", late_read)
    params = {**STONEWALLED, "consume": "tail" if tail else "sealed"}
    codes, record = run_ranks(
        NAME, tmp_path, params, 3, monkeypatch, sleep=clock.advance, clock=clock
    )
    phases = _phases(record)
    got = (phases["poll"][0], phases["query"][0], phases.get("tail", (0,))[0])
    segments = _segments(record)
    assert (codes, record["status"]) == ([0, 0, 0], "ok")
    assert tuple(None if n is None else g for g, n in zip(got, ops)) == ops
    assert (
        segments["seals"],
        segments["seen_in_window"],
        segments["censored"],
        segments["unseen"],
        segments["delay_p50_ns"] is not None,
    ) == (10, *window[:2], 0, window[2])
    assert [(s["checked"], s["violations"]) for s in record["semantics"]] == [
        (10, 0),
        (10, 0),
    ]


@pytest.mark.parametrize(
    ("drain", "codes", "kind", "checks"),
    [
        # Every queued seal is read before the timeout passes.
        pytest.param(None, [0, 0, 0], None, [(10, 0), (10, 0)], id="in-time"),
        # The first read of the drain ends past the timeout, so seal 2 of stream
        # 0 and every seal of stream 1 stay unread, and seal 1 was read late.
        pytest.param("late", [0, 0, 0], None, [(2, 0), (10, 9)], id="late"),
        # The late read's zeros still violate close_to_open.
        pytest.param(
            "zeros", [4, 4, 4], "verify_mismatch", [(2, 1), (10, 9)], id="late-zeros"
        ),
        # So does the EIO of its close, after the checks, a storage error of the
        # phase.
        pytest.param(
            "close", [4, 4, 4], "io_error", [(2, 0), (10, 9)], id="late-close"
        ),
        # A read that ends 1 ns before the deadline is in time, and the next read
        # would start at it.
        pytest.param("before", [0, 0, 0], None, [(2, 0), (10, 8)], id="before"),
        # A read that ends at the deadline is late.
        pytest.param("at", [0, 0, 0], None, [(2, 0), (10, 9)], id="at-deadline"),
    ],
)
def test_drain_reads_end_at_its_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    drain: str | None,
    codes: list[int],
    kind: str | None,
    checks: list[tuple[int, int]],
) -> None:
    """Both streams' looks find every seal of the window, and the first read,
    of stream 0's seal 0, ends past the stonewall, so the drain starts with
    stream 0's seals 1 and 2 and stream 1's five queued. A drain read that ends
    at or past the drain's timeout is judged for its bytes but not counted as
    read within it, and no look or read starts after it. `checks` holds
    `close_to_open` and `visible_within_timeout`."""
    _hold_seals(monkeypatch)
    own, clocks = _clocks(PacedClock)
    timeout_ns = 120 * 10**9
    drain_at = ev.EventlogScenario._drain
    deadline: list[int] = []
    reads = [0, 0]

    def timed(self: ev.EventlogScenario, ctx: Any, params: Any) -> None:
        # Each reading moves a `PacedClock` 1 ns, so the drain's own reading of
        # its start is 1 ns past this one.
        deadline.append(ctx.clock.now_ns() + 1 + timeout_ns)
        drain_at(self, ctx, params)

    def moved_to(at: int) -> None:
        """Move this rank's clock so that its next reading gives `at`."""
        clock = clocks[threading.get_ident()]
        FakeClock.advance(clock, at - clock.now_ns() - 1)

    def late_read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = read_into_and_close(path, view)
        stage = len(deadline)
        reads[stage] += 1
        if reads[stage] > 1 or drain is None and stage:
            return got, shut
        if not stage:
            FakeClock.advance(clocks[threading.get_ident()], 10**9)
        elif drain == "before":
            moved_to(deadline[0] - 1)
        elif drain == "at":
            moved_to(deadline[0])
        else:
            moved_to(deadline[0] + 10**9)
        assert isinstance(got, int)
        if drain == "zeros" and stage:
            got = _zeroed(view, got)
        if drain == "close" and stage:
            shut = Fault("close", "EIO", path)
        return got, shut

    monkeypatch.setattr(ev.EventlogScenario, "_drain", timed)
    monkeypatch.setattr(ev, "read_into_and_close", late_read)
    params = {**STONEWALLED, "timeout_s": timeout_ns / 10**9}
    got, record = run_ranks(NAME, tmp_path, params, 3, monkeypatch, own_clock=own)
    assert (got, None if kind is None else record["error"]["kind"]) == (codes, kind)
    assert (_phases(record)["query"][0], _segments(record)["seals"]) == (1, 10)
    assert reads[1] == (9 if drain is None else 1)
    assert [(s["checked"], s["violations"]) for s in record["semantics"]] == checks


@pytest.mark.parametrize(
    "late", [pytest.param("done", marks=pytest.mark.integration), "look"]
)
def test_drain_starts_no_done_read_or_look_at_its_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late: str
) -> None:
    """The drain's first read of stream 0's `done`, or its first look at stream
    0's manifest, ends at the drain's timeout. No look and no read of `done`
    starts after it: not stream 0's look after its `done` read, and not stream
    1's `done` read after stream 0's look. Its `done` case runs swarm.eventlog on
    thread ranks and took 1.5 s or more in each of two local 2-CPU runs, so it runs with
    the integration tests."""
    _hold_seals(monkeypatch)
    own, clocks = _clocks(PacedClock)
    timeout_ns = 120 * 10**9
    drain_at, poll_at = ev.EventlogScenario._drain, ev.EventlogScenario._poll
    deadline: list[int] = []
    late_calls: list[str] = []
    moved: list[str] = []

    def timed(self: ev.EventlogScenario, ctx: Any, params: Any) -> None:
        deadline.append(ctx.clock.now_ns() + 1 + timeout_ns)
        drain_at(self, ctx, params)

    def started(call: str) -> None:
        """Note `call` when the drain starts it at or past its timeout, and move
        this rank's clock to the timeout when it is the call planted late."""
        clock = clocks[threading.get_ident()]
        if clock.now_ns() >= deadline[0]:
            late_calls.append(call)
        elif not moved and call == f"{late} w000000":
            moved.append(call)
            FakeClock.advance(clock, deadline[0] - clock.now_ns() - 1)

    def done_read(path: str) -> Any:
        if deadline and path.endswith("done"):
            started(f"done {os.path.basename(os.path.dirname(path))}")
        return read_whole_and_close(path)

    def poll(self: Any, s: Any, params: Any, where: str, rec: Any) -> Any:
        if deadline and where.endswith("drain"):
            started(f"look {os.path.basename(s.base.rstrip('/'))}")
        return poll_at(self, s, params, where, rec)

    monkeypatch.setattr(ev.EventlogScenario, "_drain", timed)
    monkeypatch.setattr(ev.EventlogScenario, "_poll", poll)
    monkeypatch.setattr(ev, "read_whole_and_close", done_read)
    params = {**STONEWALLED, "timeout_s": timeout_ns / 10**9}
    run_ranks(NAME, tmp_path, params, 3, monkeypatch, own_clock=own)
    assert (moved, late_calls) == ([f"{late} w000000"], [])


def test_profile_names_take_the_newest_version() -> None:
    params = ev.EventlogParams(
        record_sizes="swe-agent-steps",
        records_per_s=0,
        think_profile="public-openhands",
    )
    assert (params.record_sizes, params.think_profile) == (
        "swe-agent-steps@1",
        "public-openhands@1",
    )


def test_think_due_times(think_dir: Path) -> None:
    """Every gap of `one@1` is 1 s, so at `think_scale` 0.5 each call is due 0.5 s
    after the one before it."""
    doc = think_doc("one", 1, [(0.0, 1.0), (1.0, 1.0)])
    (think_dir / "one@1.json").write_text(json.dumps(doc))
    params = ev.EventlogParams(records_per_s=0, think_profile="one", think_scale=0.5)
    offsets = ev.call_offsets(params, 0)
    assert list(itertools.islice(offsets, 4)) == [0, 5 * 10**8, 10**9, 15 * 10**8]


def test_think_draws_per_stream() -> None:
    """Each stream draws its own gaps from `public-openhands@1`."""
    params = ev.EventlogParams(
        records_per_s=0, think_profile="public-openhands@1", think_scale=0.1
    )
    first = {w: list(itertools.islice(ev.call_offsets(params, w), 3)) for w in (0, 1)}
    assert first == THINK_OFFSETS


def test_think_paces_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, think_dir: Path
) -> None:
    """Gaps of 1 s between calls of 2 records make records 0 to 5 due at 0, 0, 1,
    1, 2, and 2 s, so the writer's window is 2 s."""
    doc = think_doc("one", 1, [(0.0, 1.0), (1.0, 1.0)])
    (think_dir / "one@1.json").write_text(json.dumps(doc))
    params = {
        "duration_s": None,
        "records_per_writer": 6,
        "records_per_s": 0,
        "think_profile": "one@1",
        "records_per_call": 2,
        "consumers": 0,
    }
    codes, record = run_ranks(
        NAME, tmp_path, params, 1, monkeypatch, own_clock=TickingClock
    )
    [rank] = record["phases"][0]["per_rank"]
    assert (codes, rank["ops"]) == ([0], 6)
    assert 2 * 10**9 <= rank["duration_ns"] < 2 * 10**9 + 10**6


def test_records_per_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """At 1 record a second in calls of 2, records 0 and 1 are due at once and
    records 2 and 3 two seconds later, so the writer's window is 2 s."""
    params = {
        "duration_s": None,
        "records_per_writer": 4,
        "records_per_s": 1,
        "records_per_call": 2,
        "consumers": 0,
    }
    codes, record = run_ranks(
        NAME, tmp_path, params, 1, monkeypatch, own_clock=TickingClock
    )
    [rank] = record["phases"][0]["per_rank"]
    assert codes == [0]
    assert 2 * 10**9 <= rank["duration_ns"] < 2 * 10**9 + 10**6


@pytest.mark.parametrize(
    ("params", "seals"),
    [
        # Due every second, each record is sealed on its 0.5 s timer during the
        # wait for the next, and the last one at once.
        pytest.param(
            {"records_per_s": 1, "seal_interval_s": 0.5}, 3, id="while-waiting"
        ),
        # Unpaced, a segment is older than 1 ns at its second append.
        pytest.param(
            {"records_per_s": 0, "seal_interval_s": 1e-9}, 2, id="after-append"
        ),
    ],
)
def test_seal_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, Any], seals: int
) -> None:
    run = {"duration_s": None, "records_per_writer": 4 - (seals == 3), "consumers": 0}
    codes, record = run_ranks(
        NAME, tmp_path, {**run, **params}, 1, monkeypatch, own_clock=TickingClock
    )
    assert (codes, _phases(record)["seal"][0]) == ([0], seals)


def _plant_look(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[bytes], bytes]
) -> None:
    """Make the consumer's first look that finds bytes return `change` of them."""
    look = ev._look
    planted = [False]

    def changed(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        got, shut, size = look(manifest, offset, poll)
        if planted[0] or isinstance(got, Fault) or not got:
            return got, shut, size
        planted[0] = True
        return change(got), shut, size

    monkeypatch.setattr(ev, "_look", changed)


def test_consumer_reads_a_torn_line_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A look that ends inside a line leaves the line to the next look, so the
    consumer still judges every seal."""
    _plant_look(monkeypatch, lambda got: got[:20])
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    assert (codes, _raw(tmp_path, record, 1)["torn_tails"]) == ([0, 0], 1)
    assert _segments(record)["torn_tails"] == 1
    assert [s["checked"] for s in record["semantics"]] == [4, 4]


def test_a_torn_look_whose_close_fails_is_a_torn_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The consumer's first look that finds a whole line returns its first 20
    bytes, and the look's close raises ESTALE. No storage error cut the look
    short, so its part of a line counts as a torn tail, and the close's ESTALE
    fails the run as a storage error once the checks are recorded."""
    look = ev._look
    planted = [False]

    def torn(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        got, shut, size = look(manifest, offset, poll)
        if planted[0] or isinstance(got, Fault) or len(got) < ev.SEAL_LINE_BYTES:
            return got, shut, size
        planted[0] = True
        return got[:20], Fault("close", "ESTALE", manifest), size

    monkeypatch.setattr(ev, "_look", torn)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    manifest = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/manifest"
    raw = _raw(tmp_path, record, 1)
    assert (codes, record["error"], raw["torn_tails"], raw["faults"]) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": "append faults: close ESTALE 1, first consumer r1 append: "
            f"close of {manifest} raised ESTALE; 4 of 4 segment reads checked",
            "rank": 1,
            "capability": None,
        },
        1,
        {"close ESTALE": 1},
    )
    assert _segments(record)["torn_tails"] == 1


@pytest.mark.parametrize(
    "junk",
    [
        pytest.param(b"x" * (ev.SEAL_LINE_BYTES - 1) + b"\n", id="no-seal-line"),
        pytest.param(ev.seal_line(7, 0, 0, 5, 4660), id="other-stream"),
    ],
)
def test_bad_line_is_no_torn_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, junk: bytes
) -> None:
    """A whole line that is no seal line, or the seal line of a stream the
    manifest does not hold, stops the look, which counts in `bad_lines` and not
    as a torn tail, and the next look reads the line again."""
    _plant_look(monkeypatch, lambda got: junk + got[ev.SEAL_LINE_BYTES :])
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    raw = _raw(tmp_path, record, 1)
    assert (codes, raw["bad_lines"], raw["torn_tails"]) == ([0, 0], 1, 0)
    assert _segments(record)["bad_lines"] == 1
    assert [s["checked"] for s in record["semantics"]] == [4, 4]


def test_duplicated_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A manifest that names seal 0 twice gets one read of its segment, and fails
    the writer's own check, so no consumer read of the stream is judged."""
    seal_line = ev.seal_line

    def twice(w: int, k: int, first: int, count: int, nbytes: int) -> bytes:
        line = seal_line(w, k, first, count, nbytes)
        return line * 2 if k == 0 else line

    monkeypatch.setattr(ev, "seal_line", twice)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    manifest = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/manifest"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": f"stream w000000: {manifest} line 2 names seal 0, expected seal 1",
            "rank": 0,
            "capability": None,
        },
    )
    assert _raw(tmp_path, record, 1)["duplicated_lines"] == 1
    segments = _segments(record)
    assert (segments["duplicated_lines"], segments["writer_defects"]) == (1, 1)
    assert [s["checked"] for s in record["semantics"]] == [0, 4]
    assert _phases(record)["query"] == (4, 63601)


@pytest.mark.parametrize("mode", ["stat", "reopen"])
@pytest.mark.parametrize(
    ("cut", "retries", "estales", "counts", "checked"),
    [
        pytest.param(("here",), (), 1, (0, 0), [4, 4], id="healthy"),
        pytest.param(
            ("junk",), (), 1, (1, 0), [4, 4], id="bad", marks=pytest.mark.integration
        ),
        pytest.param(("junk",), (("junk", "rest"),), 1, (1, 0), [4, 4], id="bad-twice"),
        pytest.param(
            ("junk",), (("junk", "rest"),) * 2, 1, (2, 0), [4, 4], id="bad-thrice"
        ),
        pytest.param(
            ("junk",), ((), ("junk", "rest")), 1, (1, 0), [4, 4], id="bad-after-empty"
        ),
        pytest.param(
            ("here", "junk"),
            (("here",), ("junk", "rest")),
            1,
            (1, 0),
            [4, 4],
            id="bad-after-shorter",
        ),
        pytest.param(("junk", "seal0"), (), 1, (1, 1), [4, 4], id="bad-then-duplicate"),
        pytest.param(
            ("short-junk", "seal0"),
            (),
            1,
            (1, 1),
            [4, 4],
            id="short-bad-then-duplicate",
        ),
        pytest.param(
            ("long-junk", "seal0"), (), 1, (1, 1), [4, 4], id="long-bad-then-duplicate"
        ),
        pytest.param(("fused",), (), 1, (1, 0), [4, 4], id="bad-ending-in-a-copy"),
        pytest.param(("junk", "short-junk"), (), 1, (1, 0), [4, 4], id="two-bad-lines"),
        pytest.param(
            ("junk", "seal0"),
            (("junk", "seal0", "estale"),),
            2,
            (1, 1),
            [4, 4],
            id="bad-then-duplicate-cut-twice",
        ),
        pytest.param(
            ("short-junk", "seal0"),
            (("short-junk", "seal0"), ("short-junk", "seal0", "estale")),
            2,
            (2, 1),
            [4, 4],
            id="duplicate-past-where-a-look-stopped",
        ),
        pytest.param(
            ("junk",),
            (("seal0", "rest"),),
            1,
            (1, 1),
            [3, 4],
            id="duplicate-in-its-place",
        ),
        pytest.param(("seal0",), (), 1, (0, 1), [4, 4], id="duplicate"),
        pytest.param(
            ("seal0",),
            (("short-junk",), ("seal0", "estale")),
            2,
            (1, 1),
            [4, 4],
            id="duplicate-cut-twice-around-short-junk",
        ),
        pytest.param(
            (),
            (("here",), ("seal0", "estale"), ("seal1", "estale")),
            3,
            (0, 2),
            [4, 4],
            id="copies-of-two-seals-cut-at-one-place",
        ),
        pytest.param(("here", "here"), (), 1, (0, 1), [4, 4], id="duplicate-within"),
        pytest.param(
            ("seal0",), (("seal0", "rest"),), 1, (0, 1), [3, 4], id="duplicate-twice"
        ),
        pytest.param(
            ("here", "seal0"),
            (("here",), ("seal0", "rest")),
            1,
            (0, 1),
            [3, 4],
            id="duplicate-after-shorter",
        ),
    ],
)
def test_a_cut_look_judges_its_whole_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cut: tuple[str, ...],
    retries: tuple[tuple[str, ...], ...],
    estales: int,
    counts: tuple[int, int],
    checked: list[int],
    mode: str,
) -> None:
    """The consumer's first look that finds a line gets only seal 0's, so its next
    look reads from byte 53, where it raises ESTALE after the whole lines that
    `cut` names and the first 20 bytes of seal 0's line: `here` is the line the
    manifest holds at the look's place, `seal0` and `seal1` second copies of
    seal 0's and seal 1's, `junk`, `short-junk`, and `long-junk` lines of 53, 2,
    and 54 bytes that are no seal line, and `fused` a line of 106 bytes that is
    no seal line and ends with a copy of seal 0's. The cut look counts the first
    line that is no seal line and every copy of a seal that it or a look before
    it found, in `bad_lines` or `duplicated_lines`, also past a line that is no
    seal line, takes no line, and its unread rest is no torn tail. Each of
    `retries` is a later look, which returns the lines it names, where `rest` is
    what the manifest holds past the line at the look's place, and which raises
    ESTALE as the cut look does when its last name is `estale`. `estales` is how
    many looks raise ESTALE, each one fault of the consumer. No look counts a
    line that a cut look counted again until a look that no error cut short has
    read it. A look that returns nothing or seal 1's line alone reads no line
    after it, and one that stops at a line that is no seal line reads none after
    that line. So the first look with no error that reads a counted line again
    does not count it, and the next look that finds the line does. A look with
    no error that stops at the `short-junk` line where a cut look counted a copy
    of seal 0's reads no copy there, so a later cut look that finds the copy
    there does not count it again. A look that finds the copy of seal 0's in
    place of another seal's line counts it once, also where the cut look found
    the `junk` line, and the seal it hides is never read. A copy of seal 1's line
    where a cut look counted a copy of seal 0's is another line, so a later cut
    look that finds it there counts it too. The writer and the consumer take
    turns on one clock, and each row runs under both `poll` modes. Its `bad` cases
    run with the integration tests, since its `bad-reopen` case runs swarm.eventlog
    on thread ranks and took 1.5 s or more in each of two local 2-CPU runs."""
    timing = _settled(monkeypatch, 1)
    look = ev._look
    first: list[bytes] = []
    offsets: list[int] = []
    width = ev.SEAL_LINE_BYTES
    looks = ((*cut, "estale"), *retries)

    def planted(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        got, shut, size = look(manifest, offset, poll)
        if isinstance(got, Fault) or len(got) < width:
            return got, shut, size
        offsets.append(offset)
        if not first:
            first.append(got[:width])
            return first[0], shut, size
        if len(offsets) - 2 >= len(looks):
            return got, shut, size
        part = {
            "here": got[:width],
            "seal0": first[0],
            # Seal 1 of `FIXED`, records 12 to 27, 16411 bytes.
            "seal1": ev.seal_line(0, 1, 12, 16, 16411),
            "junk": b"x" * 52 + b"\n",
            "short-junk": b"x\n",
            "long-junk": b"x" * 53 + b"\n",
            "fused": b"x" * 53 + first[0],
            "rest": got[width:],
            "estale": first[0][:20],
        }
        names = looks[len(offsets) - 2]
        body = b"".join(part[x] for x in names)
        if names[-1:] == ("estale",):
            return _cut_read("pread", "ESTALE", body, manifest), shut, size
        return body, shut, size

    monkeypatch.setattr(ev, "_look", planted)
    params = {**PAIR, "poll": mode}
    codes, record = run_ranks(NAME, tmp_path, params, 2, monkeypatch, **timing)
    raw = _raw(tmp_path, record, 1)
    assert (
        codes,
        raw["faults"],
        (raw["bad_lines"], raw["duplicated_lines"]),
        raw["torn_tails"],
        [s["checked"] for s in record["semantics"]],
        offsets[:3],
    ) == ([0, 0], {"pread ESTALE": estales}, counts, 0, checked, [0, 53, 53])


def _plant_read(
    monkeypatch: pytest.MonkeyPatch, times: int, fault: Callable[[str], int | Fault]
) -> None:
    """Make the consumer's first `times` reads of segment 0 return `fault` of its
    path."""
    left = [times]

    def planted(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith("000000.seg") and left[0]:
            left[0] -= 1
            return fault(path), None
        return read_into_and_close(path, view)

    monkeypatch.setattr(ev, "read_into_and_close", planted)


def test_dangling_line_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A segment whose open raises ENOENT counts once as a dangling line and is
    read at a later pass, as when a writer announces it before the rename. No
    failed read is an op of `query`."""
    _plant_read(monkeypatch, 2, lambda path: Fault("open", "ENOENT", path))
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    raw = _raw(tmp_path, record, 1)
    assert (codes, raw["dangling_lines"], raw["faults"]) == ([0, 0], 1, {})
    segments = _segments(record)
    assert (segments["dangling_lines"], segments["dangling_unresolved"]) == (1, 0)
    assert _phases(record)["query"] == (4, 63601)


def test_segment_never_opened_is_not_visible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A seal whose line the consumer read but whose segment open always raises
    ENOENT counts against `visible_within_timeout`, and so does every later seal,
    which waits behind it. The ranks take turns on one clock, so the 0.2 s after
    the last new line runs out only after the writer announced all four seals,
    and only bounds the reads of seal 0."""
    timing = _settled(monkeypatch, 1)
    _plant_read(monkeypatch, 10**9, lambda path: Fault("open", "ENOENT", path))
    params = {**PAIR, "timeout_s": 0.2}
    codes, record = run_ranks(NAME, tmp_path, params, 2, monkeypatch, **timing)
    assert (codes, _raw(tmp_path, record, 1)["dangling_lines"]) == ([0, 0], 1)
    segments = _segments(record)
    assert (
        segments["seen_in_window"],
        segments["unseen"],
        segments["dangling_lines"],
        segments["dangling_unresolved"],
    ) == (4, 0, 1, 1)
    assert [
        (s["property"], s["checked"], s["violations"], s["example"])
        for s in record["semantics"]
    ] == [
        ("close_to_open", 0, 0, None),
        (
            "visible_within_timeout",
            4,
            4,
            "w000000 seal 0 not read by consumer r1 within 0.2 s",
        ),
    ]


def test_reader_fault_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A consumer's EIO is read again and counted, and fails the run after the
    checks, which judged every seal, as a storage error of phase `append`, one of
    its 5 segment reads. The failed read is no op of `query`."""
    _plant_read(monkeypatch, 1, lambda path: Fault("read", "EIO", path))
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    path = _segment(tmp_path, record, 0)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": f"append faults: read EIO 1, first consumer r1 append: read of "
            f"{path} raised EIO; 4 of 5 segment reads checked",
            "rank": 1,
            "capability": None,
        },
    )
    assert [s["checked"] for s in record["semantics"]] == [4, 4]
    assert _phases(record)["query"] == (4, 63601)


def test_estale_is_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _plant_read(monkeypatch, 1, lambda path: Fault("open", "ESTALE", path))
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    assert (codes, _raw(tmp_path, record, 1)["estale"]) == ([0, 0], 1)
    assert record["semantics"][0]["faults"] == {"open ESTALE": 1}
    assert _segments(record)["estale"] == 1


def test_failed_look_is_no_poll_op(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A manifest look that met a storage error is no op of `poll`, and the next
    look reads the manifest again, so the consumer still judges every seal."""
    look = ev._look
    looks = [0]

    def planted(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        looks[0] += 1
        if looks[0] <= 3:
            return Fault("stat", "ESTALE", manifest), None, None
        return look(manifest, offset, poll)

    monkeypatch.setattr(ev, "_look", planted)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    assert (codes, _raw(tmp_path, record, 1)["estale"]) == ([0, 0], 3)
    assert _phases(record)["poll"][0] == looks[0] - 3
    assert [s["checked"] for s in record["semantics"]] == [4, 4]


def _zeroed(view: memoryview, got: int) -> int:
    view[:got] = bytes(got)
    return got


def _flipped_at_700(view: memoryview, got: int) -> int:
    view[700] ^= 0xFF
    return got


@pytest.mark.parametrize(
    ("change", "defect", "count"),
    [
        pytest.param(
            _zeroed,
            "holds zeros at byte 0 where record 0 belongs",
            "zero_filled_reads",
            id="zeros",
        ),
        # Segment 0 holds records 0 to 11, 17195 bytes.
        pytest.param(
            lambda view, got: got - 1,
            "ends at byte 17194 in record 11, the line names 17195",
            "short_reads",
            id="short",
        ),
        pytest.param(
            _flipped_at_700,
            "record 1 differs at byte 700",
            "mismatched_reads",
            id="mismatched",
        ),
    ],
)
def test_bad_read_violates_close_to_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[memoryview, int], int],
    defect: str,
    count: str,
) -> None:
    """A consumer's read of a sealed segment that holds other bytes than its
    records breaks `close_to_open`, which a local mount promises, and counts by
    how it differs in the record that the failed run keeps."""
    planted = [False]

    def changed(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = read_into_and_close(path, view)
        if not planted[0] and isinstance(got, int):
            planted[0] = True
            return change(view, got), shut
        return got, shut

    monkeypatch.setattr(ev, "read_into_and_close", changed)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    path = _segment(tmp_path, record, 0)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": f"close_to_open violated 1 of 4, first consumer r1 read {path}: "
            f"{defect}",
            "rank": 0,
            "capability": None,
        },
    )
    misreads = ("short_reads", "zero_filled_reads", "mismatched_reads")
    assert {k: _segments(record)[k] for k in misreads} == {
        k: int(k == count) for k in misreads
    }


@pytest.mark.parametrize(
    ("code", "prefix", "retry", "later"),
    [
        pytest.param("ESTALE", False, False, False, id="healthy"),
        pytest.param("ESTALE", True, False, False, id="damaged-then-healthy"),
        pytest.param("ESTALE", True, True, False, id="damaged-then-damaged"),
        pytest.param("EIO", True, False, False, id="damaged-eio-then-healthy"),
        pytest.param("ENOENT", False, False, False, id="healthy-enoent"),
        pytest.param("ENOENT", True, False, False, id="damaged-enoent-then-healthy"),
        pytest.param("ESTALE", False, False, True, id="healthy-then-eio"),
        pytest.param("ESTALE", True, False, True, id="damaged-then-eio"),
    ],
)
def test_a_cut_segment_read_keeps_what_its_bytes_showed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    prefix: bool,
    retry: bool,
    later: bool,
) -> None:
    """The consumer's first read of segment 0 gets its first 150 bytes, byte 100
    flipped when `prefix`, and then raises `code`, and its next read gets the
    segment whole, byte 100 flipped when `retry`. With `later`, the first read of
    segment 1 raises EIO. The flipped byte before the error breaks
    `close_to_open` in the words of the cut read, which the next read never
    takes back, and counts as the segment's one mismatched read, also when the
    next read differs again. The cut read is one segment read of the consumer's
    check, which counts its ESTALE as no event and leaves it unread after an EIO
    or an ENOENT of the read, which is no dangling line, since the open found
    the segment, so a run that leaves one read unread checks 4 of 5. Healthy
    bytes before the ESTALE show nothing, and the unread rest is never short.
    The writer and the consumer take turns on one clock."""
    timing = _settled(monkeypatch, 1)
    reads: list[str] = []

    def planted(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = read_into_and_close(path, view)
        if later and path.endswith("/000001.seg") and path not in reads:
            reads.append(path)
            return Fault("read", "EIO", path), shut
        if not path.endswith("/000000.seg") or not isinstance(got, int):
            return got, shut
        reads.append(path)
        if prefix if len(reads) == 1 else retry:
            view[100] ^= 0xFF
        if len(reads) == 1:
            return _cut_read("read", code, bytes(view[:150]), path), shut
        return got, shut

    monkeypatch.setattr(ev, "read_into_and_close", planted)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch, **timing)
    path = _segment(tmp_path, record, 0)
    faults = {f"read {code}": 1}
    unread = None if code == "ESTALE" else (path, code)
    if later:
        faults["read EIO"] = 1
        unread = (_segment(tmp_path, record, 1), "EIO")
    words = []
    if prefix:
        words.append(
            f"close_to_open violated 1 of 4, first consumer r1 read {path}: record 0 "
            f"differs at byte 100 before read of {path} raised {code}"
        )
    if unread is not None:
        storage = (
            f"append faults: read {unread[1]} 1, first consumer r1 append: read of "
            f"{unread[0]} raised {unread[1]}; 4 of 5 segment reads checked"
        )
        words.append(f"rank 1 also failed, io_error: {storage}" if words else storage)
    want = None
    if words:
        want = {
            "kind": "verify_mismatch" if prefix else "io_error",
            "message": "; ".join(words),
            "rank": 0 if prefix else 1,
            "capability": None,
        }
    [query] = [p for p in record["phases"] if p["name"] == "query"]
    misreads = ("short_reads", "zero_filled_reads", "mismatched_reads")
    segments = _segments(record)
    assert (
        codes,
        record["error"],
        {k: segments[k] for k in misreads},
        segments["dangling_lines"],
        _raw(tmp_path, record, 1)["faults"],
        query["errno_counts"],
    ) == (
        [4, 4] if want else [0, 0],
        want,
        {"short_reads": 0, "zero_filled_reads": 0, "mismatched_reads": int(prefix)},
        0,
        faults,
        {k.split()[1]: 1 for k in faults},
    )


TAIL = {**PAIR, "consume": "tail", "records_per_s": 1000}
"""The pair with tail reads and a writer paced at 1000 records a second, so the
consumer's passes read each open segment while it grows."""


def _tails_in_turns(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Return the `clock` and `sleep` for `run_ranks` that put both ranks of a
    paced `consume=tail` pair on one `SharedClock`. Each pacing sleep of the
    writer waits until the consumer has ended a tail read that it started after
    the sleep began, or has ended its `_consume`, and then moves the clock. So a
    host that stalls the consumer thread holds the writer back instead of
    letting it seal every segment before the consumer tails one. The writer's
    first sleep follows its first record, so the tail read that ends that sleep
    reads the record from the open segment."""
    tail, consume, write = (
        ev.EventlogScenario._tail,
        ev.EventlogScenario._consume,
        ev.EventlogScenario._write,
    )
    clock = SharedClock()
    turn = threading.Condition()
    started, ended, consumed = [0], [0], [False]
    writing = threading.local()

    def tailed(self: ev.EventlogScenario, *args: Any) -> None:
        with turn:
            started[0] += 1
        try:
            tail(self, *args)
        finally:
            with turn:
                ended[0] += 1
                turn.notify_all()

    def consuming(self: ev.EventlogScenario, *args: Any) -> None:
        try:
            consume(self, *args)
        finally:
            with turn:
                consumed[0] = True
                turn.notify_all()

    def wrote(self: ev.EventlogScenario, *args: Any) -> None:
        writing.on = True
        try:
            write(self, *args)
        finally:
            writing.on = False

    def sleep(ns: int) -> None:
        if getattr(writing, "on", False):
            with turn:
                # The consumer's tail reads run one at a time, so more than
                # `begun` of them have ended only once a read that started after
                # this sleep began has ended.
                begun = started[0]
                assert turn.wait_for(lambda: ended[0] > begun or consumed[0], HANG_S), (
                    f"no tail read ended in {HANG_S} s"
                )
        clock.advance(ns)

    monkeypatch.setattr(ev.EventlogScenario, "_tail", tailed)
    monkeypatch.setattr(ev.EventlogScenario, "_consume", consuming)
    monkeypatch.setattr(ev.EventlogScenario, "_write", wrote)
    return {"clock": clock, "sleep": sleep}


def test_tail_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under `consume=tail` each consumer pass also reads the open segment whole,
    an op of phase `tail` in the window of `append`. A read that ends inside a
    record or at its end holds a prefix of the records, so nothing counts. The
    writer and the consumer take turns on one clock, so the consumer tails a
    segment the writer still appends to."""
    codes, record = run_ranks(
        NAME, tmp_path, TAIL, 2, monkeypatch, **_tails_in_turns(monkeypatch)
    )
    ops, nbytes = _phases(record)["tail"]
    assert (codes, record["status"], ops > 0, nbytes > 0) == ([0, 0], "ok", True, True)
    assert [(p["name"], p["window"]) for p in record["phases"]] == [
        ("append", None),
        ("seal", "append"),
        ("poll", "append"),
        ("query", "append"),
        ("tail", "append"),
    ]
    assert {k: _segments(record)[k] for k in TAIL_COUNTS} == dict.fromkeys(
        TAIL_COUNTS, 0
    )
    assert [(s["checked"], s["violations"]) for s in record["semantics"]] == [
        (4, 0),
        (4, 0),
    ]


def _plant_tail(
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[str, memoryview], tuple[int | Fault, Fault | None] | None],
) -> None:
    """Make each read of an open segment return `change` of its path and the
    consumer's buffer, or the read's own result when that is None."""

    def planted(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got = change(path, view) if path.endswith(".open") else None
        return read_into_and_close(path, view) if got is None else got

    monkeypatch.setattr(ev, "read_into_and_close", planted)


def test_tail_enoent_is_no_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tail open that raises ENOENT, as when the writer sealed the segment after
    the pass's look, counts in the raw `tail_missed`, once a pass, and is neither
    an op of `tail` nor a fault."""
    _plant_tail(monkeypatch, lambda path, view: (Fault("open", "ENOENT", path), None))
    codes, record = run_ranks(NAME, tmp_path, TAIL, 2, monkeypatch)
    raw, phases = _raw(tmp_path, record, 1), _phases(record)
    assert (codes, phases["tail"], raw["faults"]) == ([0, 0], (0, 0), {})
    assert raw["tail_missed"] == phases["poll"][0]


def test_a_read_that_got_no_bytes_rebuilds_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every tail open raises ENOENT, and so do the first two opens of segment 0,
    a dangling line. No such read got a byte, so none rebuilds a record to judge
    its bytes against, and only the 4 whole segment reads of the consumer and
    the 4 of the writer's verify are judged. The writer and the consumer take
    turns on one clock."""
    opens = itertools.count(1)

    def missing(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith(".open") or (
            path.endswith("/000000.seg") and next(opens) <= 2
        ):
            return Fault("open", "ENOENT", path), None
        return read_into_and_close(path, view)

    judged: list[int] = []
    judge = ev.judge_segment

    def counted(data: bytes | memoryview, *args: Any) -> ev.Defect | None:
        judged.append(len(data))
        return judge(data, *args)

    monkeypatch.setattr(ev, "read_into_and_close", missing)
    monkeypatch.setattr(ev, "judge_segment", counted)
    timing = _settled(monkeypatch, 1)
    codes, record = run_ranks(NAME, tmp_path, TAIL, 2, monkeypatch, **timing)
    segments = _segments(record)
    assert (codes, segments["dangling_lines"], len(judged), judged.count(0)) == (
        [0, 0],
        1,
        8,
        0,
    )


def test_tail_fault_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tail read's EIO fails its op of `tail`, which counts it in
    `errno_counts`, and fails the run after the checks, as a storage error of
    phase `append` beside the 4 segment reads its check judged."""
    failed: list[str] = []

    def eio(path: str, view: memoryview) -> tuple[Fault, None] | None:
        if failed:
            return None
        failed.append(path)
        return Fault("read", "EIO", path), None

    _plant_tail(monkeypatch, eio)
    codes, record = run_ranks(NAME, tmp_path, TAIL, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": f"append faults: read EIO 1, first consumer r1 tail: read of "
            f"{failed[0]} raised EIO; 4 of 4 segment reads checked",
            "rank": 1,
            "capability": None,
        },
    )
    assert [s["checked"] for s in record["semantics"]] == [4, 4]
    [tail] = [p for p in record["phases"] if p["name"] == "tail"]
    assert tail["errno_counts"] == {"EIO": 1}


def _flipped_first(view: memoryview, got: int) -> int:
    view[0] ^= 0xFF
    return got


@pytest.mark.parametrize(
    ("change", "count"),
    [
        pytest.param(_zeroed, "tail_zero_filled_reads", id="zeros"),
        pytest.param(_flipped_first, "tail_mismatched_reads", id="mismatched"),
    ],
)
def test_bad_tail_read_is_counted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[memoryview, int], int],
    count: str,
) -> None:
    """A tail read that holds zeros or other bytes counts by how it differs and
    never fails the run, since no mount promises what a read of a file still
    being written returns. The writer and the consumer take turns on one clock,
    so a tail read finds a record to change."""
    planted = [False]

    def changed(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = read_into_and_close(path, view)
        if planted[0] or not isinstance(got, int) or not got:
            return got, shut
        planted[0] = True
        return change(view, got), shut

    _plant_tail(monkeypatch, changed)
    codes, record = run_ranks(
        NAME, tmp_path, TAIL, 2, monkeypatch, **_tails_in_turns(monkeypatch)
    )
    assert (codes, record["status"]) == ([0, 0], "ok")
    assert {k: _segments(record)[k] for k in TAIL_COUNTS} == {
        k: int(k == count) for k in TAIL_COUNTS
    }


def test_a_matching_partial_tail_read_counts_as_an_op_without_a_defect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first tail read that finds 150 bytes or more returns only its first
    150, which match the records and end inside record 0, 662 bytes long. No
    storage error cut the read short, so it counts in neither tail count and in
    no errno, and it is an op of phase `tail` with its 150 bytes, as each other
    read that met no storage error is. The run ends ok. The writer and the
    consumer take turns on one clock, so a tail read finds a record."""
    found: list[int] = []
    returned: list[int] = []

    def cut(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = read_into_and_close(path, view)
        if not found and isinstance(got, int) and got >= 150:
            found.append(got)
            got = 150
        if isinstance(got, int) and shut is None:
            returned.append(got)
        return got, shut

    _plant_tail(monkeypatch, cut)
    timing = _tails_in_turns(monkeypatch)
    params = {**TAIL, "records_per_writer": 2}
    codes, record = run_ranks(NAME, tmp_path, params, 2, monkeypatch, **timing)
    [tail] = [p for p in record["phases"] if p["name"] == "tail"]
    assert (
        codes,
        len(found),
        {k: _segments(record)[k] for k in TAIL_COUNTS},
        tail["errno_counts"],
        _phases(record)["tail"],
    ) == (
        [0, 0],
        1,
        dict.fromkeys(TAIL_COUNTS, 0),
        {},
        (len(returned), sum(returned)),
    )


def test_a_matching_partial_tail_read_with_a_failed_close_counts_as_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cut the first tail read of at least 150 bytes to 150 and fail its close.
    The matching bytes add no tail defect. The close counts as ENOENT and
    fails the run. Only reads with successful closes count as ops and bytes."""
    closed: list[str] = []
    returned: list[int] = []

    def cut(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = read_into_and_close(path, view)
        if not closed and isinstance(got, int) and got >= 150:
            closed.append(path)
            got, shut = 150, Fault("close", "ENOENT", path)
        if isinstance(got, int) and shut is None:
            returned.append(got)
        return got, shut

    _plant_tail(monkeypatch, cut)
    timing = _tails_in_turns(monkeypatch)
    params = {**TAIL, "records_per_writer": 2}
    codes, record = run_ranks(NAME, tmp_path, params, 2, monkeypatch, **timing)
    [tail] = [p for p in record["phases"] if p["name"] == "tail"]
    assert (
        codes,
        len(closed),
        {k: _segments(record)[k] for k in TAIL_COUNTS},
        tail["errno_counts"],
        _phases(record)["tail"],
    ) == (
        [4, 4],
        1,
        {"tail_zero_filled_reads": 0, "tail_mismatched_reads": 0},
        {"ENOENT": 1},
        (len(returned), sum(returned)),
    )
    assert record["error"] == {
        "kind": "io_error",
        "message": "append faults: close ENOENT 1, first consumer r1 tail: "
        f"close of {closed[0]} raised ENOENT; 1 of 1 segment reads checked",
        "rank": 1,
        "capability": None,
    }


@pytest.mark.parametrize(
    ("code", "change", "count"),
    [
        pytest.param("ESTALE", lambda held: held, None, id="healthy"),
        pytest.param(
            "ESTALE",
            lambda held: bytes(len(held)),
            "tail_zero_filled_reads",
            id="zeros",
        ),
        pytest.param(
            "ESTALE",
            lambda held: _flipped(held, 0),
            "tail_mismatched_reads",
            id="mismatched",
        ),
        pytest.param("ENOENT", lambda held: held, None, id="enoent-healthy"),
        pytest.param(
            "ENOENT",
            lambda held: _flipped(held, 0),
            "tail_mismatched_reads",
            id="enoent-mismatched",
        ),
    ],
)
def test_a_cut_tail_read_counts_what_its_bytes_showed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    change: Callable[[bytes], bytes],
    count: str | None,
) -> None:
    """The writer appends 12 records, which it seals as one segment, and the
    first tail read that finds 150 bytes or more raises `code` after its first
    150, zeroed or with byte 0 flipped by `change`. The zeros or the flipped
    byte count as one tail read of that kind, which never fails the run, while
    healthy bytes count nothing. The ESTALE is counted, no event. The ENOENT of a
    read whose open found the segment is no missed open, so it counts in no
    `tail_missed`, fails its op of `tail`, and fails the run as a storage error.
    The writer and the consumer take turns on one clock, so a tail read finds a
    record. The seal's manifest line waits until a tail open has missed the
    renamed segment, and that read returns once the line is written, so the
    consumer misses 2 opens: that one, and in its last pass the open of the next
    segment, which the final seal never creates."""
    cut_at: list[str] = []
    missed, announced = threading.Event(), threading.Event()
    announce = ev._announce

    def announce_after_a_miss(manifest: str, line: bytes, params: Any) -> None:
        assert missed.wait(HANG_S), f"no tail open missed the segment in {HANG_S} s"
        announce(manifest, line, params)
        announced.set()

    def cut(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = read_into_and_close(path, view)
        if isinstance(got, Fault) and got.key == "open ENOENT":
            missed.set()
            assert announced.wait(HANG_S), f"no seal line was written in {HANG_S} s"
        if cut_at or not isinstance(got, int) or got < 150:
            return got, shut
        cut_at.append(path)
        return _cut_read("read", code, change(bytes(view[:150])), path), shut

    monkeypatch.setattr(ev, "_announce", announce_after_a_miss)
    _plant_tail(monkeypatch, cut)
    params = {**TAIL, "records_per_writer": 12}
    timing = _tails_in_turns(monkeypatch)
    codes, record = run_ranks(NAME, tmp_path, params, 2, monkeypatch, **timing)
    want = None
    if code == "ENOENT":
        want = {
            "kind": "io_error",
            "message": "append faults: read ENOENT 1, first consumer r1 tail: read of "
            f"{cut_at[0]} raised ENOENT; 1 of 1 segment reads checked",
            "rank": 1,
            "capability": None,
        }
    raw = _raw(tmp_path, record, 1)
    [tail] = [p for p in record["phases"] if p["name"] == "tail"]
    assert (
        codes,
        record["error"],
        {k: _segments(record)[k] for k in TAIL_COUNTS},
        raw["faults"],
        tail["errno_counts"],
        raw["tail_missed"],
    ) == (
        [4, 4] if want else [0, 0],
        want,
        {k: int(k == count) for k in TAIL_COUNTS},
        {f"read {code}": 1},
        {code: 1},
        2,
    )


COMPACT = {**PAIR, "compact": 2}
"""The pair with merges of two seals: merge 0 joins seals 0 and 1, and merge 1
seals 2 and 3."""


def _checks(record: dict[str, Any]) -> list[tuple[str, int, int]]:
    return [(s["property"], s["checked"], s["violations"]) for s in record["semantics"]]


def test_compact_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase `compact` runs in its own window after the window of `append`. The
    consumer's held reads of the 4 merged seals count in `no_estale`, and its
    `verify` reads of the 2 compacted segments in `close_to_open`."""
    seen = []
    verify = ev.EventlogScenario.verify

    def listed(self: ev.EventlogScenario, ctx: Any, params: Any) -> Any:
        if ctx.rank.rank == 0:
            seen.extend(sorted(os.listdir(os.path.dirname(self._base))))
        return verify(self, ctx, params)

    monkeypatch.setattr(ev.EventlogScenario, "verify", listed)
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    assert (codes, record["status"]) == ([0, 0], "ok")
    assert [(p["name"], p["window"]) for p in record["phases"]][-1] == ("compact", None)
    assert _phases(record)["compact"] == (2, 63685)
    assert _checks(record) == [
        ("close_to_open", 6, 0),
        ("visible_within_timeout", 4, 0),
        ("no_estale", 4, 0),
    ]
    assert seen == ["c000000.seg", "c000001.seg", "done", "manifest"]


def test_compact_without_consumers_checks_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writers alone merge as with consumers, and record no check, since no held
    read can show ESTALE."""
    params = {**FIXED, "consumers": 0, "compact": 2}
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    assert (codes, _phases(record)["compact"], record["semantics"]) == (
        [0],
        (2, 63685),
        [],
    )


def test_forked_writers_append_and_the_rank_compacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forked: list[int]
) -> None:
    """With 2 writers per rank, the forked writers run the rank's append, sync, and
    seal ops and the rank runs each compact op itself, as the docs of `writers_per_rank`
    say."""
    notes = Notes(tmp_path / "pids")
    real_write, real_merge = ev.EventlogScenario._write, ev.EventlogScenario._merge

    def write(*args: Any, **kwargs: Any) -> None:
        notes.add(("write", os.getpid()))
        return real_write(*args, **kwargs)

    def merge(*args: Any, **kwargs: Any) -> int:
        notes.add(("merge", os.getpid()))
        return real_merge(*args, **kwargs)

    monkeypatch.setattr(ev.EventlogScenario, "_write", write)
    monkeypatch.setattr(ev.EventlogScenario, "_merge", merge)
    params = {
        **FIXED,
        "consumers": 0,
        "compact": 2,
        "writers_per_rank": 2,
        "flush": "fdatasync",
        "flush_every": 4,
    }
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    assert codes == [0], record["error"]
    pids = notes.read()
    write_pids = {pid for kind, pid in pids if kind == "write"}
    merge_pids = [pid for kind, pid in pids if kind == "merge"]
    assert len(forked) == 2 and write_pids == set(forked)
    ops = {phase["name"]: phase["ops"] for phase in record["phases"]}
    assert all(ops[phase] > 0 for phase in ("append", "sync", "seal", "compact"))
    assert merge_pids == [os.getpid()] * ops["compact"]

    root = Path(__file__).resolve().parents[2]
    page = root / "src/prism_bench/scenarios/docs/swarm.eventlog.md"
    protocol = root / "docs/timing-protocol.md"
    field = ev.EventlogParams.model_fields["writers_per_rank"]
    texts = {
        "writers_per_rank": " ".join((field.description or "").split()),
        page.name: next(
            line
            for line in page.read_text().splitlines()
            if "`writers_per_rank` (default 1)" in line
        ),
        protocol.name: next(
            line
            for line in protocol.read_text().splitlines()
            if line.startswith("With `agents_per_rank` above 1")
        ),
    }
    for source, words in texts.items():
        assert "runs each `compact` op itself" in words, source
        if source != protocol.name:
            assert "`append`, `sync`, and `seal` ops" in words, source
            assert "runs no op itself" not in words, source


@pytest.mark.parametrize("missing", [False, True], ids=["short", "missing"])
def test_a_seal_the_merge_finds_damaged_is_wrong_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: bool
) -> None:
    """Before phase `compact`, writer 0's first seal is cut 100 bytes short or
    removed, and with no consumer no held read sees it. The writer wrote, synced,
    closed, and renamed that seal itself, so its merge fails the run with
    `verify_mismatch` naming it, as verify does for the same seal."""
    real = ev.EventlogScenario._compact

    def damage(self: ev.EventlogScenario, ctx: RunContext, *rest: Any) -> Any:
        path = f"{ev._stream_base(ctx, 0)}{ev._segment(0)}"
        if any(s["w"] == 0 for s in self._states):
            if missing:
                os.unlink(path)
            else:
                os.truncate(path, os.path.getsize(path) - 100)
        return real(self, ctx, *rest)

    monkeypatch.setattr(ev.EventlogScenario, "_compact", damage)
    params = {**FIXED, "consumers": 0, "compact": 2}
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/000000.seg"
    words = (
        ", seal 0, is missing"
        if missing
        else " holds 17095 bytes, its seal line names 17195"
    )
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        f"{path}{words}",
    )


def test_compact_rounds_follow_the_most_merges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writer 0 seals 4 segments and writer 1 seals 6, so at 3 seals a merge
    writer 0 merges once and leaves seal 3 live, writer 1 merges twice, and every
    rank meets both barriers of 2 rounds. The consumer holds all 9 merged seals and
    reads the 3 compacted segments beside its 10 seal reads."""
    params = {**PAIR, "consumers": 1, "compact": 3}
    codes, record = run_ranks(NAME, tmp_path, params, 3, monkeypatch)
    [compact] = [p for p in record["phases"] if p["name"] == "compact"]
    assert (codes, [r["ops"] for r in compact["per_rank"]]) == ([0, 0, 0], [1, 2, 0])
    assert _checks(record) == [
        ("close_to_open", 13, 0),
        ("visible_within_timeout", 10, 0),
        ("no_estale", 9, 0),
    ]


def test_compact_skips_seals_the_consumer_never_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A consumer whose looks show only the first seal line holds only seal 0,
    and reads no compacted segment, since it knows no other seal's records. The
    ranks take turns on one clock, so the 0.2 s after the last new line runs out
    only after the writer announced every seal."""
    look = ev._look

    def first_line(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        got, shut, size = look(manifest, offset, poll)
        if isinstance(got, Fault):
            return got, shut, size
        return got[: max(0, ev.SEAL_LINE_BYTES - offset)], shut, size

    monkeypatch.setattr(ev, "_look", first_line)
    timing = _settled(monkeypatch, 1)
    params = {**COMPACT, "timeout_s": 0.2}
    codes, record = run_ranks(NAME, tmp_path, params, 2, monkeypatch, **timing)
    assert (codes, _checks(record)) == (
        [0, 0],
        [
            ("close_to_open", 1, 0),
            ("visible_within_timeout", 4, 3),
            ("no_estale", 1, 0),
        ],
    )


def _plant_held(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[bytes, str], bytes | Fault]
) -> None:
    """Make the consumer's first held read of a seal return `change` of its bytes
    and path."""
    left = [1]

    def planted(
        fd: int, size: int, offset: int, path: str, enough: int | None = None
    ) -> bytes | Fault:
        got = pread_at(fd, size, offset, path, enough)
        if not path.endswith(".seg") or not left[0] or isinstance(got, Fault):
            return got
        left[0] -= 1
        return change(got, path)

    monkeypatch.setattr(ev, "pread_at", planted)


@pytest.mark.integration
def test_a_held_read_that_raises_keeps_the_ranks_in_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A consumer whose first held read raises something other than a storage
    error, as a bug does, still meets both barriers of the second round, so the
    run ends with the consumer's error on both ranks. It runs swarm.eventlog on
    thread ranks and took 1.5 s or more in each of two local 2-CPU runs, so it runs
    with the integration tests."""

    def failing(got: bytes, path: str) -> bytes:
        raise AttributeError("planted")

    _plant_held(monkeypatch, failing)
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {"kind": "scenario_error", "message": "planted", "rank": 1, "capability": None},
    )


def test_held_estale_violates_no_estale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held read of a merged seal that raises ESTALE breaks `no_estale`, which a
    local mount promises, and the record names the consumer that read it."""
    _plant_held(monkeypatch, lambda got, path: Fault("pread", "ESTALE", path))
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    path = _segment(tmp_path, record, 0)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": f"no_estale violated 1 of 4, first consumer r1 read ESTALE "
            f"from held {path}",
            "rank": 1,
            "capability": None,
        },
    )


def test_held_read_of_other_bytes_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held read whose bytes differ from the seal's fails the run on every
    filesystem, since a held file keeps its bytes, and leaves `no_estale` with
    the other reads."""
    _plant_held(monkeypatch, lambda got, path: _flipped(got, 700))
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    path = _segment(tmp_path, record, 0)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": f"consumer r1 held {path}, which gave other bytes: record 1 "
            "differs at byte 700",
            "rank": 1,
            "capability": None,
        },
    )
    assert _checks(record)[2] == ("no_estale", 3, 0)


@pytest.mark.parametrize(
    ("mount", "code", "damaged", "later", "totals"),
    [
        pytest.param("local", "ESTALE", False, False, (4, 1), id="local-healthy"),
        pytest.param("local", "ESTALE", True, False, (4, 1), id="local-damaged"),
        pytest.param("nfs", "ESTALE", False, False, (4, 1), id="nfs-healthy"),
        pytest.param("nfs", "ESTALE", True, False, (4, 1), id="nfs-damaged"),
        pytest.param("local", "EIO", True, False, (3, 0), id="local-damaged-eio"),
        pytest.param("nfs", "ESTALE", False, True, (3, 1), id="nfs-healthy-then-eio"),
        pytest.param("nfs", "ESTALE", True, True, (3, 1), id="nfs-damaged-then-eio"),
    ],
)
def test_a_cut_held_read_keeps_what_its_bytes_showed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mount: str,
    code: str,
    damaged: bool,
    later: bool,
    totals: tuple[int, int],
) -> None:
    """The consumer's first held read of a merged seal raises `code` after the
    seal's first 150 bytes, byte 100 flipped when `damaged`, and with `later` its
    held read of seal 1 raises EIO. The flipped byte is wrong data of the held
    seal on every mount, since a held file keeps its bytes, and the read's fault
    is judged as without it: an ESTALE breaks `no_estale`, which a local mount
    promises and an NFS mount does not, and an EIO leaves the read unread, a
    storage error of `compact` that follows the wrong data. The cut read is one
    held read either way, so a run with one read unread checks 3 of the 4, and
    `totals` holds the reads that `no_estale` checked and its violations.
    Healthy bytes add nothing. The writer and the consumer take turns on one
    clock."""
    timing = _settled(monkeypatch, 1)
    reads: list[str] = []

    def planted(
        fd: int, size: int, offset: int, path: str, enough: int | None = None
    ) -> bytes | Fault:
        got = pread_at(fd, size, offset, path, enough)
        if not path.endswith(".seg") or isinstance(got, Fault):
            return got
        reads.append(path)
        if len(reads) == 1:
            held = _flipped(got[:150], 100) if damaged else got[:150]
            return _cut_read("pread", code, held, path)
        if later and len(reads) == 2:
            return Fault("pread", "EIO", path)
        return got

    monkeypatch.setattr(ev, "pread_at", planted)
    probe = _nfs if mount == "nfs" else posix.target_info
    codes, record = run_ranks(
        NAME, tmp_path, COMPACT, 2, monkeypatch, probe=probe, **timing
    )
    path = _segment(tmp_path, record, 0)
    unread = path if code == "EIO" else _segment(tmp_path, record, 1)
    words = []
    if damaged:
        words.append(
            f"consumer r1 held {path}, which gave other bytes: record 0 differs at "
            f"byte 100 before pread of {path} raised {code}"
        )
    if code == "EIO" or later:
        words.append(
            f"compact faults: pread EIO 1, first consumer r1 compact: pread of "
            f"{unread} raised EIO; 3 of 4 held reads checked"
        )
    elif mount == "local":
        estale = (
            f"no_estale violated 1 of 4, first consumer r1 read ESTALE from held {path}"
        )
        words.append(
            f"rank 1 also failed, verify_mismatch: {estale}" if words else estale
        )
    want = None
    if words:
        want = {
            "kind": "verify_mismatch" if damaged or not later else "io_error",
            "message": "; ".join(words),
            "rank": 1,
            "capability": None,
        }
    [stale] = [s for s in record["semantics"] if s["property"] == "no_estale"]
    eio_faults = {"pread EIO": 1} if code == "EIO" or later else {}
    assert (
        codes,
        record["error"],
        (stale["promised"], stale["checked"], stale["violations"], stale["faults"]),
    ) == (
        [4, 4] if want else [0, 0],
        want,
        (mount == "local", *totals, eio_faults),
    )


def _held_open(path: str, flags: int = os.O_RDONLY) -> int | Fault:
    if path.endswith("000000.seg"):
        return Fault("open", "EIO", path)
    return open_fd(path, flags)


def _held_pread(
    fd: int, size: int, offset: int, path: str, enough: int | None = None
) -> bytes | Fault:
    if path.endswith("000000.seg"):
        return Fault("pread", "EIO", path)
    return pread_at(fd, size, offset, path, enough)


@pytest.mark.parametrize(
    ("name", "planted", "syscall"),
    [
        pytest.param("open_fd", _held_open, "open", id="open"),
        pytest.param(
            "pread_at", _held_pread, "pread", id="read", marks=pytest.mark.integration
        ),
    ],
)
def test_held_fault_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    planted: Callable[..., Any],
    syscall: str,
) -> None:
    """A held open or read of seal 0 that raises EIO leaves it out of `no_estale`,
    which counts the EIO in its faults, and fails the run after the checks, as a
    storage error of phase `compact`. Its `read` case runs swarm.eventlog on thread
    ranks and took 1.5 s or more in each of two local 2-CPU runs, so it runs with the
    integration tests."""
    monkeypatch.setattr(ev, name, planted)
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    path = _segment(tmp_path, record, 0)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "io_error",
            "message": f"compact faults: {syscall} EIO 1, first consumer r1 compact: "
            f"{syscall} of {path} raised EIO; 3 of 4 held reads checked",
            "rank": 1,
            "capability": None,
        },
    )
    stale = record["semantics"][2]
    assert (_checks(record)[2], stale["faults"]) == (
        ("no_estale", 3, 0),
        {f"{syscall} EIO": 1},
    )


def test_held_open_estale_is_no_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An open of seal 0 to hold it that raises ESTALE finds a handle that its
    writer renamed, which no check of phase `compact` counts as a read, so the
    run passes and `no_estale` judges the other 3 held reads."""

    def planted(path: str, flags: int = os.O_RDONLY) -> int | Fault:
        if path.endswith("000000.seg"):
            return Fault("open", "ESTALE", path)
        return open_fd(path, flags)

    monkeypatch.setattr(ev, "open_fd", planted)
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    stale = record["semantics"][2]
    assert (codes, record["error"], _checks(record)[2], stale["faults"]) == (
        [0, 0],
        None,
        ("no_estale", 3, 0),
        {"open ESTALE": 1},
    )


def test_never_read_seal_is_not_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Seal 2's segment never opens for the consumer, so its line dangles and
    seals 2 and 3 stay unread, which only `visible_within_timeout` judges.
    `compact` holds only seals 0 and 1, which the consumer read, so it never
    meets that ENOENT, and the run ends ok as it does without `compact`. The
    ranks take turns on one clock, so the 0.3 s after the last new line runs out
    only after the writer announced all four seals, and only bounds the reads of
    seal 2."""

    def planted_read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if path.endswith("/000002.seg"):
            return Fault("open", "ENOENT", path), None
        return read_into_and_close(path, view)

    def planted_open(path: str, flags: int = os.O_RDONLY) -> int | Fault:
        if path.endswith("/000002.seg"):
            return Fault("open", "ENOENT", path)
        return open_fd(path, flags)

    monkeypatch.setattr(ev, "read_into_and_close", planted_read)
    monkeypatch.setattr(ev, "open_fd", planted_open)
    timing = _settled(monkeypatch, 1)
    codes, record = run_ranks(
        NAME, tmp_path, {**COMPACT, "timeout_s": 0.3}, 2, monkeypatch, **timing
    )
    assert (codes, record["error"]) == ([0, 0], None)
    assert _checks(record) == [
        ("close_to_open", 4, 0),
        ("visible_within_timeout", 4, 2),
        ("no_estale", 2, 0),
    ]


@pytest.mark.parametrize("damaged", [False, True], ids=["healthy", "damaged"])
def test_a_seal_read_only_cut_short_is_not_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: bool
) -> None:
    """Seal 2's first segment open raises ENOENT, a dangling line, and each later
    read of it raises ESTALE after its first 150 bytes, byte 100 of the first
    flipped when `damaged`, so no read of seals 2 and 3 ends. `compact` holds
    only seals 0 and 1, whose reads ended, and seal 2 stays a dangling line never
    read, as without the flipped byte. The flipped byte still breaks
    `close_to_open` as seal 2's judgment, which the healthy bytes of its later
    reads never take back. The ranks take turns on one clock, so the 0.3 s after
    the last new line runs out only after the writer announced all four seals."""
    reads = itertools.count(1)

    def planted(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if not path.endswith("/000002.seg"):
            return read_into_and_close(path, view)
        n = next(reads)
        if n == 1:
            return Fault("open", "ENOENT", path), None
        got, shut = read_into_and_close(path, view)
        assert isinstance(got, int)
        if damaged and n == 2:
            view[100] ^= 0xFF
        return _cut_read("read", "ESTALE", bytes(view[:150]), path), shut

    monkeypatch.setattr(ev, "read_into_and_close", planted)
    timing = _settled(monkeypatch, 1)
    codes, record = run_ranks(
        NAME, tmp_path, {**COMPACT, "timeout_s": 0.3}, 2, monkeypatch, **timing
    )
    path = _segment(tmp_path, record, 2)
    want = None
    if damaged:
        want = {
            "kind": "verify_mismatch",
            "message": f"close_to_open violated 1 of 5, first consumer r1 read {path}: "
            f"record 28 differs at byte 100 before read of {path} raised ESTALE",
            "rank": 0,
            "capability": None,
        }
    segments = _segments(record)
    assert (
        codes,
        record["error"],
        _checks(record),
        (segments["dangling_lines"], segments["dangling_unresolved"]),
        segments["mismatched_reads"],
    ) == (
        [4, 4] if damaged else [0, 0],
        want,
        [
            ("close_to_open", 5 if damaged else 4, int(damaged)),
            ("visible_within_timeout", 4, 2),
            ("no_estale", 2, 0),
        ],
        (1, 1),
        int(damaged),
    )


def test_compacted_read_fault_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reads of compacted segment 0 that raise EIO fail the writer's own check
    and the consumer's `verify` read alike, and the run names both, each with
    the reads its check judged."""

    def planted(path: str) -> tuple[bytes | Fault, Fault | None]:
        if path.endswith("c000000.seg"):
            return Fault("open", "EIO", path), None
        return read_whole_and_close(path)

    monkeypatch.setattr(ev, "read_whole_and_close", planted)
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/c000000.seg"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": f"verify faults: open EIO 1, first verify: open of {path} "
            f"raised EIO; 3 of 4 files checked; rank 1 also failed, scenario_error: "
            f"verify faults: open EIO 1, first consumer r1 verify: open of {path} "
            "raised EIO; 1 of 2 segment reads checked",
            "rank": 0,
            "capability": None,
        },
    )
    assert _checks(record)[0] == ("close_to_open", 5, 0)


def test_writer_mismatch_in_verify_survives_a_rank_lost_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer, rank 0, finds other bytes in its segment 0 in verify, and the
    consumer, rank 1, is lost as its verify starts, so rank 0 meets the loss at
    verify's gather. The record keeps the writer's `verify_mismatch`, with the
    loss after it."""

    def flip(self: ev.EventlogScenario, ctx: RunContext) -> None:
        seg = Path(_stream_dir(ctx)) / "000000.seg"
        seg.write_bytes(_flipped(seg.read_bytes(), 100))

    lose_in_verify(monkeypatch, ev.EventlogScenario, flip)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    seg = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/000000.seg"
    message = (
        f"stream w000000: {seg}: record 0 differs at byte 100; rank 1 also failed, "
        "rank_lost: lost rank 1"
    )
    assert (codes, record["error"]["kind"], record["error"]["message"]) == (
        [4],
        "verify_mismatch",
        message,
    )


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize("before", ["held", "segment", "none"])
def test_a_compacted_read_raise_keeps_the_consumer_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: str, kind: str
) -> None:
    """A held read that gave other bytes, or other bytes in compacted segment 0,
    and then the consumer's verify read of a compacted segment that raises, out of
    descriptors, EIO, or a bug, fail the run with `verify_mismatch` naming the
    earlier read, followed by the raise, on both ranks. The raise alone keeps its
    `scenario_error`."""
    raising = "c000001.seg" if before == "segment" else "c000000.seg"

    def planted(path: str) -> tuple[bytes | Fault, Fault | None]:
        if threading.current_thread().name == "rank1":
            if path.endswith(raising):
                later_error(kind, path)
            if before == "segment" and path.endswith("c000000.seg"):
                data, shut = read_whole_and_close(path)
                assert isinstance(data, bytes)
                return _flipped(data, 100), shut
        return read_whole_and_close(path)

    if before == "held":
        _plant_held(monkeypatch, lambda got, path: _flipped(got, 700))
    monkeypatch.setattr(ev, "read_whole_and_close", planted)
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    d = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    later = later_words(kind, f"{d}/{raising}")
    words = later.removeprefix("also failed, scenario_error: ")
    error = record["error"]
    witness, rank = words, 1
    if before == "held":
        witness = (
            f"consumer r1 held {d}/000000.seg, which gave other bytes: record 1 "
            f"differs at byte 700; rank 1 {later}"
        )
    elif before == "segment":
        # A local mount promises `close_to_open`, so the consumer's read of other
        # bytes is wrong data that its check records as it reads them.
        witness = (
            f"consumer r1 read {d}/c000000.seg: record 0 differs at byte 100; "
            f"rank 1 {later}"
        )
    assert (
        codes,
        error["kind"],
        error["rank"],
        error["message"].startswith(witness),
    ) == (
        [4, 4],
        "scenario_error" if before == "none" else "verify_mismatch",
        rank,
        True,
    )


@pytest.mark.parametrize("lost", [False, True], ids=["no-loss", "loss"])
def test_a_compacted_misread_survives_a_loss_at_the_verify_gather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: bool
) -> None:
    """Writers on ranks 0 and 1 merge two seals at a time, and the consumer, rank 2,
    reads other bytes in compacted segment 0 of stream 0 in its `verify`. The
    record is `verify_mismatch` naming the read: rank 0's check of every read
    leads with it, and when rank 1 leaves the run as its `verify` returns, so
    ranks 0 and 2 meet the loss at the verify step's agreement and no check runs,
    the read that rank 2 recorded as it judged it leads."""

    def planted(path: str) -> tuple[bytes | Fault, Fault | None]:
        data, shut = read_whole_and_close(path)
        if threading.current_thread().name == "rank2" and path.endswith(
            "/w000000/c000000.seg"
        ):
            assert isinstance(data, bytes)
            return _flipped(data, 100), shut
        return data, shut

    monkeypatch.setattr(ev, "read_whole_and_close", planted)
    if lost:
        lose_in_verify(monkeypatch, ev.EventlogScenario)
    params = {**FIXED, "placement": "same_node", "poll_interval_ms": 0}
    codes, record = run_ranks(
        NAME, tmp_path, {**params, "timeout_s": 5, "compact": 2}, 3, monkeypatch
    )
    d = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    error = record["error"]
    read = f"consumer r2 read {d}/c000000.seg: record 0 differs at byte 100"
    assert (codes, error["kind"], error["rank"], error["message"]) == (
        (
            [4, 4],
            "verify_mismatch",
            2,
            f"{read}; rank 1 also failed, rank_lost: lost rank 1",
        )
        if lost
        else (
            [4, 4, 4],
            "verify_mismatch",
            0,
            f"close_to_open violated 1 of 15, first {read}",
        )
    )


@pytest.mark.integration
def test_retried_unlink_counts_as_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unlink of a merged seal that raises ENOENT after it took effect, as a
    retried NFS REMOVE does, counts as done. It runs swarm.eventlog on thread ranks
    and took 1.5 s or more in each of two local 2-CPU runs, so it runs with the
    integration tests."""
    unlink = os.unlink
    left = [1]

    def replayed(path: str, **kw: Any) -> None:
        unlink(path, **kw)
        if path.endswith("000000.seg") and left[0]:
            left[0] -= 1
            raise FileNotFoundError(path)

    monkeypatch.setattr(os, "unlink", replayed)
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    assert (codes, left, _phases(record)["compact"]) == ([0, 0], [0], (2, 63685))


@pytest.mark.integration
def test_short_seal_fails_the_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `sendfile` that moves nothing before a seal's end, which says the seal
    ends there, fails the merge with the seal as wrong data, and the consumer
    still meets every barrier, so both ranks end with the writer's error. It runs
    swarm.eventlog on thread ranks and took 1.5 s or more in each of two local 2-CPU
    runs, so it runs with the integration tests."""
    monkeypatch.setattr(os, "sendfile", lambda *args: 0)
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    path = _segment(tmp_path, record, 0)
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": f"{path} holds 0 bytes, its seal line names 17195",
            "rank": 0,
            "capability": None,
        },
    )


def _before_verify(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[Path], object]
) -> None:
    """Apply `change` to the writer's stream directory on rank 0 before its
    `verify`."""
    verify = ev.EventlogScenario.verify

    def planted(self: ev.EventlogScenario, ctx: Any, params: Any) -> Any:
        if ctx.rank.rank == 0:
            change(Path(self._base))
        return verify(self, ctx, params)

    monkeypatch.setattr(ev.EventlogScenario, "verify", planted)


def _records(path: Path) -> list[bytes]:
    return [line + b"\n" for line in path.read_bytes().split(b"\n")[:-1]]


def test_writer_defect_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record 3 lost from segment 0 after the window fails the run on the
    writer's own check, every rank with the writer's error."""
    segment = "000000.seg"
    _before_verify(
        monkeypatch,
        lambda d: (d / segment).write_bytes(
            b"".join(r for i, r in enumerate(_records(d / segment)) if i != 3)
        ),
    )
    codes, record = run_ranks(NAME, tmp_path, {**FIXED, "consumers": 0}, 1, monkeypatch)
    path = _segment(tmp_path, record, 0)
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "verify_mismatch",
            "message": f"stream w000000: {path}: record 3 is missing, record 4 follows "
            "record 2",
            "rank": 0,
            "capability": None,
        },
    )


def test_writer_storage_error_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stream directory that became a file fails the writer's reads, every
    rank with the writer's `scenario_error`, whose total counts the 4 seals it
    left as skipped, and the consumer judging nothing it did not read."""

    def to_file(d: Path) -> None:
        os.rename(d, f"{d}.aside")
        d.write_bytes(b"")

    _before_verify(monkeypatch, to_file)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    stream = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": "verify faults: listdir ENOTDIR 1, open ENOTDIR 2, first verify: "
            f"open of {stream}/manifest raised ENOTDIR; 0 of 6 files checked",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("extra", "files"),
    [
        ({}, "1 of 6"),
        ({"compact": 2}, "1 of 4"),
        ({"compact": 3}, "1 of 4"),
        pytest.param(
            {"records_per_writer": 400, "segment_bytes": "4KiB"},
            "1 of 111",
            marks=pytest.mark.integration,
        ),
    ],
    ids=["seals", "merged", "merged-and-sealed", "many-seals"],
)
def test_writer_counts_each_live_segment_after_a_failed_manifest_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: dict[str, Any], files: str
) -> None:
    """The writer's verify read of its manifest meets EIO. Its check reads `done`
    and counts as skipped each segment it left live: the 4 seals of `FIXED`, with
    `compact=2` the 2 merged segments that replaced them, with `compact=3` the
    merged segment that replaced the first 3 and the 4th seal, or the 109 seals
    of 400 records in segments of 4 KiB. Its `many-seals` case runs swarm.eventlog on
    thread ranks and took 1.5 s or more in each of two local 2-CPU runs, so it runs
    with the integration tests."""
    verify = ev.EventlogScenario.verify

    def planted(self: ev.EventlogScenario, ctx: Any, params: Any) -> Any:
        def read(path: str) -> Any:
            if path.endswith("/manifest"):
                return Fault("read", "EIO", path), None
            return read_whole_and_close(path)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(ev, "read_whole_and_close", read)
            return verify(self, ctx, params)

    monkeypatch.setattr(ev.EventlogScenario, "verify", planted)
    params = {**FIXED, "consumers": 0, **extra}
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    stream = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": "verify faults: read EIO 1, first verify: read of "
            f"{stream}/manifest raised EIO; {files} files checked",
            "rank": 0,
            "capability": None,
        },
    )


def _plant_verify_read(
    monkeypatch: pytest.MonkeyPatch, name: str, fault: Callable[[str, bytes], Fault]
) -> None:
    """Make the writer's verify read of `name` of stream w000000 return `fault` of
    the file's path and of the bytes a whole read of it gets."""

    def planted(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = read_whole_and_close(path)
        if not path.endswith(f"/w000000/{name}"):
            return got, shut
        assert isinstance(got, bytes)
        return fault(path, got), shut

    monkeypatch.setattr(ev, "read_whole_and_close", planted)


@pytest.mark.parametrize(
    ("name", "fault", "kind", "message"),
    [
        pytest.param(
            "manifest",
            lambda path, data: Fault("open", "ENOENT", path),
            "verify_mismatch",
            "stream w000000: {d}/manifest is missing",
            id="manifest-open",
        ),
        pytest.param(
            "manifest",
            lambda path, data: _cut_read("read", "ENOENT", data[:53], path),
            "scenario_error",
            "verify faults: read ENOENT 1, first verify: read of {d}/manifest raised "
            "ENOENT; 1 of 6 files checked",
            id="manifest-read",
        ),
        pytest.param(
            "manifest",
            lambda path, data: _cut_read("read", "ENOENT", b"X" + data[1:53], path),
            "verify_mismatch",
            "stream w000000: {d}/manifest line 1 is not a seal or compaction line: "
            "b'X 000000 0000000000 0000'; verify faults: read ENOENT 1, first "
            "verify: read of {d}/manifest raised ENOENT; 1 of 1 files checked",
            id="manifest-read-damaged",
        ),
        pytest.param(
            "done",
            lambda path, data: Fault("open", "ENOENT", path),
            "verify_mismatch",
            "stream w000000: {d}/done holds nothing, expected b'4\\n'",
            id="done-open",
        ),
        pytest.param(
            "done",
            lambda path, data: _cut_read("read", "ENOENT", data[:1], path),
            "scenario_error",
            "verify faults: read ENOENT 1, first verify: read of {d}/done raised "
            "ENOENT; 5 of 6 files checked",
            id="done-read",
        ),
        pytest.param(
            "done",
            lambda path, data: _cut_read("read", "ENOENT", b"X", path),
            "verify_mismatch",
            "stream w000000: {d}/done holds b'X' before read of {d}/done raised "
            "ENOENT, expected b'4\\n'; verify faults: read ENOENT 1, first verify: "
            "read of {d}/done raised ENOENT; 2 of 2 files checked",
            id="done-read-damaged",
        ),
    ],
)
def test_an_enoent_of_a_read_after_the_open_is_no_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    fault: Callable[[str, bytes], Fault],
    kind: str,
    message: str,
) -> None:
    """The writer's verify open of the manifest or `done` of stream w000000 raises
    ENOENT, or a read after the open raises ENOENT once it got the manifest's
    first line or the `4` of `done`, or those bytes with X in place of their
    first byte. The open's ENOENT shows the file missing, a defect. The read's
    ENOENT is a storage error of verify, and the bytes before it are judged: the
    file's own bytes show no defect, so the storage error fails the run, and the
    X is wrong data, which the storage error follows."""
    _plant_verify_read(monkeypatch, name, fault)
    codes, record = run_ranks(NAME, tmp_path, {**FIXED, "consumers": 0}, 1, monkeypatch)
    d = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": kind,
            "message": message.format(d=d),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("junk", "kind", "message"),
    [
        pytest.param(
            b"x\n",
            "verify_mismatch",
            "stream w000000: {m} line 2 is not a seal or compaction line: b'x\\n'; "
            "verify faults: read ESTALE 1, first verify: read of {m} raised ESTALE; "
            "1 of 1 files checked",
            id="short-line",
        ),
        pytest.param(
            b"x\nS 0",
            "verify_mismatch",
            "stream w000000: {m} line 2 is not a seal or compaction line: b'x\\n'; "
            "verify faults: read ESTALE 1, first verify: read of {m} raised ESTALE; "
            "1 of 1 files checked",
            id="short-line-then-part",
        ),
        pytest.param(
            b"x\n" + ev.seal_line(0, 1, 12, 16, 16411),
            "verify_mismatch",
            "stream w000000: {m} line 2 is not a seal or compaction line: b'x\\n'; "
            "verify faults: read ESTALE 1, first verify: read of {m} raised ESTALE; "
            "1 of 1 files checked",
            id="short-line-then-whole-line",
        ),
        pytest.param(
            b"x",
            "verify_mismatch",
            "stream w000000: {m} line 2 is not a seal or compaction line: b'x'; "
            "verify faults: read ESTALE 1, first verify: read of {m} raised ESTALE; "
            "1 of 1 files checked",
            id="part-of-a-line",
        ),
        pytest.param(
            b"x" * 52 + b"\n",
            "verify_mismatch",
            "stream w000000: {m} line 2 is not a seal or compaction line: "
            "b'xxxxxxxxxxxxxxxxxxxxxxxx'; verify faults: read ESTALE 1, first verify: "
            "read of {m} raised ESTALE; 1 of 1 files checked",
            id="line-of-53-bytes",
        ),
        pytest.param(
            b"x" * 53,
            "verify_mismatch",
            "stream w000000: {m} line 2 is not a seal or compaction line: "
            "b'xxxxxxxxxxxxxxxxxxxxxxxx'; verify faults: read ESTALE 1, first verify: "
            "read of {m} raised ESTALE; 1 of 1 files checked",
            id="part-of-53-bytes",
        ),
        pytest.param(
            b"",
            "scenario_error",
            "verify faults: read ESTALE 1, first verify: read of {m} raised ESTALE; "
            "1 of 6 files checked",
            id="no-part",
        ),
        pytest.param(
            b"S",
            "scenario_error",
            "verify faults: read ESTALE 1, first verify: read of {m} raised ESTALE; "
            "1 of 6 files checked",
            id="start-of-a-seal-line",
        ),
    ],
)
def test_a_cut_manifest_judges_a_whole_line_shorter_than_a_seal_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    junk: bytes,
    kind: str,
    message: str,
) -> None:
    """The writer's verify read of the manifest of stream w000000 gets its first
    line, then `junk`, and raises ESTALE. `junk` is a whole line of 2 bytes,
    alone or before part of a line or a whole seal line, part of a line, a whole
    line of 53 bytes, part of a line of 53 bytes, nothing, or the first byte of a
    seal line. A malformed whole line, whose words quote nothing past its
    newline, a part as long as a seal line, or a shorter part that no seal line
    could start with, is wrong data, which the ESTALE follows as a storage error
    of verify. After nothing, or a part that a seal line could start with, the
    ESTALE alone fails the run."""
    _plant_verify_read(
        monkeypatch,
        "manifest",
        lambda path, data: _cut_read("read", "ESTALE", data[:53] + junk, path),
    )
    codes, record = run_ranks(NAME, tmp_path, {**FIXED, "consumers": 0}, 1, monkeypatch)
    m = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/manifest"
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": kind,
            "message": message.format(m=m),
            "rank": 0,
            "capability": None,
        },
    )


def _renumbered(monkeypatch: pytest.MonkeyPatch, k: int) -> None:
    """Announce seal 1 of stream 0 as seal `k` in a whole line of the same width
    that keeps its records and bytes."""
    line = ev.seal_line

    def planted(w: int, j: int, first: int, count: int, nbytes: int) -> bytes:
        return line(w, k if (w, j) == (0, 1) else j, first, count, nbytes)

    monkeypatch.setattr(ev, "seal_line", planted)


RENUMBERED = {**PAIR, "timeout_s": 0.2}
"""`PAIR` with a consumer that gives up 0.2 s after its last new line, since a
renumbered seal never resolves."""


@pytest.mark.parametrize(
    ("k", "witness", "seen"),
    [
        pytest.param(
            9_999_999_999,
            "line 2 is not a seal or compaction line: b'S 000000 9999999999 0000'",
            (1, 3, 0),
            id="past-every-record",
        ),
        pytest.param(
            9, "line 2 names seal 9, expected seal 1", (3, 1, 1), id="unsealed"
        ),
        pytest.param(1, None, (4, 0, 0), id="healthy"),
    ],
)
def test_a_renumbered_seal_keeps_the_writer_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    k: int,
    witness: str | None,
    seen: tuple[int, int, int],
) -> None:
    """A manifest line that names seal 1 by a number its writer never sealed, which
    the consumer reads in its timed window, fails the run with the writer's
    `verify_mismatch`, which names the line, on every rank. A number past every
    record is no seal line to the consumer, and one inside them bounds no delay
    and stays dangling, so `seen` holds the seals seen in the window, those
    never seen, and the dangling lines. The ranks take turns on one clock, so the
    consumer's 0.2 s runs out only after the writer announced all four seals."""
    _renumbered(monkeypatch, k)
    timing = _settled(monkeypatch, 1)
    codes, record = run_ranks(NAME, tmp_path, RENUMBERED, 2, monkeypatch, **timing)
    segments = _segments(record)
    assert (
        segments["seals"],
        segments["seen_in_window"],
        segments["unseen"],
        segments["dangling_lines"],
    ) == (4, *seen)
    if witness is None:
        assert (codes, record["status"], segments["bad_lines"]) == ([0, 0], "ok", 0)
        return
    manifest = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/manifest"
    assert (codes, record["error"]) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": f"stream w000000: {manifest} {witness}",
            "rank": 0,
            "capability": None,
        },
    )


def _close_and_damage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the close of the verify read of seal 0 of stream 0 with EIO, and flip
    byte 100 of what the verify read of seal 0 of stream 1 returns."""

    def planted(path: str) -> tuple[bytes | Fault, Fault | None]:
        data, shut = read_whole_and_close(path)
        if path.endswith("/w000000/000000.seg"):
            return data, Fault("close", "EIO", path)
        if path.endswith("/w000001/000000.seg") and isinstance(data, bytes):
            return _flipped(data, 100), shut
        return data, shut

    monkeypatch.setattr(ev, "read_whole_and_close", planted)


MIXED = {
    "ranks": ({**FIXED, "consumers": 0}, 2),
    "streams": ({**FIXED, "consumers": 0, "writers_per_rank": 2}, 1),
}
"""Two writers, on two ranks or forked by one."""


def _aggregation_fails(monkeypatch: pytest.MonkeyPatch, where: str) -> None:
    """Make rank 0's `segment_outcome` or its `record_hazards` raise."""

    def broken(*args: Any) -> Any:
        raise RuntimeError(f"planted {where}")

    if where == "outcome":
        monkeypatch.setattr(ev, "segment_outcome", broken)
    else:
        monkeypatch.setattr(RunContext, "record_hazards", broken)


ONE_RANK = {**FIXED, "consumers": 0, "writers_per_rank": 2}
"""Two writers forked by the one rank, so no other rank keeps the agreed error."""


@pytest.mark.parametrize("where", ["outcome", "hazards"])
@pytest.mark.parametrize("damaged", [True, False])
def test_an_aggregation_failure_follows_the_agreed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str, damaged: bool
) -> None:
    """On one rank, other bytes in a seal fail the run with the writer's
    `verify_mismatch` even when the delay aggregation raises, whose words follow
    it, and the aggregation alone fails the run with `scenario_error` and its own
    words."""
    _aggregation_fails(monkeypatch, where)
    if damaged:

        def flip(d: Path) -> None:
            seal = d / "w000001/000000.seg"
            seal.write_bytes(_flipped(seal.read_bytes(), 100))

        _plant_after_append(monkeypatch, flip)
    codes, record = run_ranks(NAME, tmp_path, ONE_RANK, 1, monkeypatch)
    planted = f"planted {where}"
    if not damaged:
        assert (codes, record["error"]) == (
            [4],
            {
                "kind": "scenario_error",
                "message": planted,
                "rank": 0,
                "capability": None,
            },
        )
        return
    seal = f"{tmp_path}/prism-{record['run_id']}/streams/w000001/000000.seg"
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "verify_mismatch",
            "message": f"stream w000001: {seal}: record 0 differs at byte 100; rank 0 "
            f"also failed, scenario_error: {planted}",
            "rank": 0,
            "capability": None,
        },
    )


def test_one_rank_with_two_writers_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes, record = run_ranks(NAME, tmp_path, ONE_RANK, 1, monkeypatch)
    assert (codes, record["status"], _segments(record)["seals"]) == ([0], "ok", 10)


@pytest.mark.parametrize(
    ("layout", "planted"), list(itertools.product(MIXED, [True, False]))
)
def test_a_mismatch_outranks_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, planted: bool
) -> None:
    """A storage error in the verify of stream 0 and other bytes in that of stream
    1 fail the run with stream 1's `verify_mismatch`, which keeps the storage
    error after it, whether two ranks or one rank's two streams met them, as a
    note of rank 0 across ranks and joined to the words of its own rank's wrong
    data."""
    if planted:
        _close_and_damage(monkeypatch)
    params, world = MIXED[layout]
    codes, record = run_ranks(NAME, tmp_path, params, world, monkeypatch)
    if not planted:
        assert (codes, record["status"]) == ([0] * world, "ok")
        return
    d = f"{tmp_path}/prism-{record['run_id']}/streams"
    # Stream 0's check judged its manifest, `done`, and 4 segments, and in one
    # rank stream 1's its manifest, `done`, and the segment with other bytes.
    note = "rank 0 also failed, scenario_error: " if layout == "ranks" else ""
    files = "6 of 6" if layout == "ranks" else "9 of 9"
    assert (codes, record["error"]) == (
        [4] * world,
        {
            "kind": "verify_mismatch",
            "message": f"stream w000001: {d}/w000001/000000.seg: record 0 differs at "
            f"byte 100; {note}verify faults: close EIO 1, first verify: close of "
            f"{d}/w000000/000000.seg raised EIO; {files} files checked",
            "rank": world - 1,
            "capability": None,
        },
    )


MIXED_STREAMS = ("w000000", "w000001")


def _damage_and_raise(
    monkeypatch: pytest.MonkeyPatch, damaged: str | None, raising: str, kind: str
) -> None:
    """Flip byte 100 of what the verify read of seal 0 of stream `damaged`
    returns, and make the verify read of seal 0 of stream `raising` raise
    `kind`, one of `LATER`."""

    def planted(path: str) -> tuple[bytes | Fault, Fault | None]:
        if path.endswith(f"/{raising}/000000.seg"):
            later_error(kind, path)
        data, shut = read_whole_and_close(path)
        if damaged and path.endswith(f"/{damaged}/000000.seg"):
            assert isinstance(data, bytes)
            return _flipped(data, 100), shut
        return data, shut

    monkeypatch.setattr(ev, "read_whole_and_close", planted)


@pytest.mark.parametrize("kind", LATER)
@pytest.mark.parametrize(
    ("layout", "damaged", "raising"),
    [
        pytest.param(layout, d, r, id=f"{layout}-{d or 'none'}-then-{r}")
        for layout in MIXED
        for d, r in [MIXED_STREAMS, MIXED_STREAMS[::-1], (None, "w000000")]
    ],
)
def test_a_raise_after_other_bytes_keeps_the_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layout: str,
    damaged: str | None,
    raising: str,
    kind: str,
) -> None:
    """Other bytes in one stream's seal and a read of the other stream's seal that
    raises, out of descriptors, EIO, or a bug, fail the run with the mismatch,
    which keeps the raise after it, in either order and whether two ranks or one
    rank's two streams met them. A raise alone keeps its `scenario_error`."""
    _damage_and_raise(monkeypatch, damaged, raising, kind)
    params, world = MIXED[layout]
    codes, record = run_ranks(NAME, tmp_path, params, world, monkeypatch)
    d = f"{tmp_path}/prism-{record['run_id']}/streams"
    later = later_words(kind, f"{d}/{raising}/000000.seg")
    # Across ranks, stream w00000<r> is rank r's.
    rank_of = {w: int(w[-1]) if layout == "ranks" else 0 for w in MIXED_STREAMS}
    error = record["error"]
    if damaged is None:
        # A raise alone keeps its kind and words.
        message = f"also failed, scenario_error: {error['message']}"
        assert (codes, error["kind"], error["rank"], message.startswith(later)) == (
            [4] * world,
            "scenario_error",
            rank_of[raising],
            True,
        )
        return
    who = f"rank {rank_of[raising]} "
    witness = (
        f"stream {damaged}: {d}/{damaged}/000000.seg: record 0 differs at byte 100"
    )
    assert (
        codes,
        error["kind"],
        error["rank"],
        error["message"].startswith(f"{witness}; {who}{later}"),
    ) == ([4] * world, "verify_mismatch", rank_of[damaged], True)


@pytest.mark.parametrize(
    ("eio", "compact", "files"),
    [(False, 0, ""), (True, 0, "1 of 14"), (True, 2, "1 of 9")],
    ids=["raise", "eio-then-raise", "eio-then-raise-compact"],
)
def test_a_raised_manifest_read_skips_the_streams_live_segments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, eio: bool, compact: int, files: str
) -> None:
    """Rank 0 writes streams w000000 and w000001, and verify's read of the
    manifest of w000001 runs out of descriptors, after its read of the manifest
    of w000000 met EIO or read it whole. The run fails with the raise, kind
    `scenario_error`, and records no wrong data. After the EIO the storage error
    follows, and it counts the manifest of w000001, its `done`, and each segment
    that its writer left live as skipped: 6 seals, or 3 merged segments under
    `compact` 2, so its words give 1 of 14 or 1 of 9 files."""
    verify = ev.EventlogScenario.verify

    def planted(self: ev.EventlogScenario, ctx: Any, params: Any) -> Any:
        def read(path: str) -> Any:
            if path.endswith("/w000001/manifest"):
                later_error("EMFILE", path)
            if eio and path.endswith("/w000000/manifest"):
                return Fault("read", "EIO", path), None
            return read_whole_and_close(path)

        with pytest.MonkeyPatch.context() as reads:
            reads.setattr(ev, "read_whole_and_close", read)
            return verify(self, ctx, params)

    monkeypatch.setattr(ev.EventlogScenario, "verify", planted)
    params = {**FIXED, "consumers": 0, "writers_per_rank": 2, "compact": compact}
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    d = f"{tmp_path}/prism-{record['run_id']}/streams"
    words = (
        "; rank 0 also failed, scenario_error: verify faults: read EIO 1, first "
        f"verify: read of {d}/w000000/manifest raised EIO; {files} files checked"
    )
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": f"open of {d}/w000001/manifest {EMFILE_WORDS}"
            + (words if eio else ""),
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("later", "files"),
    [(None, "6 of 6"), ("done", "1 of 6"), ("000000.seg", "2 of 6")],
    ids=["alone", "then-done-raises", "then-segment-raises"],
)
def test_a_failed_manifest_close_survives_a_later_raise_in_its_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, later: str | None, files: str
) -> None:
    """Rank 0's one writer reads the manifest of w000000 whole in verify, and the
    close after it raises EIO. Alone, the close fails the run as a storage error
    of verify with the 6 files of the stream checked. When the open of `done`, or
    of the first live segment, then runs out of descriptors, the run fails with
    the raise, followed by the close's EIO, with the manifest, and `done` before
    the segment, checked of the 6."""
    verify = ev.EventlogScenario.verify

    def planted(self: ev.EventlogScenario, ctx: Any, params: Any) -> Any:
        def read(path: str) -> Any:
            if path.endswith("/w000000/manifest"):
                text, _ = read_whole_and_close(path)
                return text, Fault("close", "EIO", path)
            if later is not None and path.endswith(f"/w000000/{later}"):
                later_error("EMFILE", path)
            return read_whole_and_close(path)

        with pytest.MonkeyPatch.context() as reads:
            reads.setattr(ev, "read_whole_and_close", read)
            return verify(self, ctx, params)

    monkeypatch.setattr(ev.EventlogScenario, "verify", planted)
    params = {**FIXED, "consumers": 0, "writers_per_rank": 1}
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    d = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    words = (
        f"verify faults: close EIO 1, first verify: close of {d}/manifest raised "
        f"EIO; {files} files checked"
    )
    raised = f"open of {d}/{later} {EMFILE_WORDS}; rank 0 also failed, scenario_error: "
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": words if later is None else raised + words,
            "rank": 0,
            "capability": None,
        },
    )


def _unseal_record_49(d: Path) -> None:
    """Rewrite the last seal line of stream w000000, of records 37 to 49, to name
    records 37 to 48, and cut its segment to them, so every seal is named and no
    live segment holds record 49, which the stream's writer appended."""
    stream = d / "w000000"
    text = (stream / "manifest").read_bytes()
    at = 3 * ev.SEAL_LINE_BYTES
    assert text[at:] == ev.seal_line(0, 3, 37, 13, 12942)
    (stream / "manifest").write_bytes(text[:at] + ev.seal_line(0, 3, 37, 12, 11844))
    os.truncate(stream / "000003.seg", 11844)


@pytest.mark.parametrize("unsealed", [False, True], ids=["sealed", "unsealed"])
@pytest.mark.parametrize(
    ("raising", "files"),
    [("done", "1 of 6"), ("listing", "2 of 6"), ("000000.seg", "2 of 6")],
    ids=["done", "listing", "000000.seg"],
)
def test_unsealed_records_survive_a_later_raise_in_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raising: str,
    files: str,
    unsealed: bool,
) -> None:
    """Writer 0's manifest names every seal, and when `unsealed` its last line
    names records 37 to 48 of the 50 appended, its segment cut to match, so the
    manifest names no seal of record 49. The manifest's close
    raises EIO, and verify then goes on to the open of `done`, the listing of the
    stream's directory, or the open of the first segment, which runs out of
    descriptors. The run fails with the missing record, followed by the close's
    EIO and the raise, and without it with the raise, followed by the EIO. The
    manifest is one of the stream's 6 files checked either way, and `done` is
    checked before the listing."""
    if unsealed:
        _plant_after_append(monkeypatch, _unseal_record_49)

    def read(path: str) -> tuple[bytes | Fault, Fault | None]:
        got, shut = read_whole_and_close(path)
        if path.endswith("/w000000/manifest"):
            return got, Fault("close", "EIO", path)
        return got, shut

    monkeypatch.setattr(ev, "read_whole_and_close", read)
    if raising == "listing":
        fail_on_call(monkeypatch, ev, "listed_names", 1, "EMFILE")
    else:
        fail_on_call(
            monkeypatch,
            ev,
            "read_whole_and_close",
            1,
            "EMFILE",
            lambda path: path.endswith(f"/w000000/{raising}"),
        )
    codes, record = run_ranks(NAME, tmp_path, {**FIXED, "consumers": 0}, 1, monkeypatch)
    d = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    raised = f"open of {d if raising == 'listing' else f'{d}/{raising}'} {EMFILE_WORDS}"
    eio = (
        f"verify faults: close EIO 1, first verify: close of {d}/manifest raised "
        f"EIO; {files} files checked"
    )
    want = {
        "kind": "scenario_error",
        "message": f"{raised}; rank 0 also failed, scenario_error: {eio}",
        "rank": 0,
        "capability": None,
    }
    if unsealed:
        want = {
            "kind": "verify_mismatch",
            "message": f"stream w000000: {d}/manifest names no seal of records 49 "
            f"to 49; {eio}; rank 0 also failed, scenario_error: {raised}",
            "rank": 0,
            "capability": None,
        }
    assert (codes, record["error"]) == ([4], want)


def test_records_that_no_seal_line_names_are_named_as_such(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writer 0's last seal line names records 37 to 48 of the 50 appended, and
    its segment keeps all 12942 bytes of records 37 to 49. Verify then goes on
    to the open of `done`, which runs out of descriptors. The run fails with the
    manifest's defect, that it names no seal of record 49, followed by the raise."""

    def unname_record_49(d: Path) -> None:
        stream = d / "w000000"
        text = (stream / "manifest").read_bytes()
        at = 3 * ev.SEAL_LINE_BYTES
        assert text[at:] == ev.seal_line(0, 3, 37, 13, 12942)
        (stream / "manifest").write_bytes(text[:at] + ev.seal_line(0, 3, 37, 12, 11844))
        assert (stream / "000003.seg").stat().st_size == 12942

    _plant_after_append(monkeypatch, unname_record_49)
    fail_on_call(
        monkeypatch,
        ev,
        "read_whole_and_close",
        1,
        "EMFILE",
        lambda path: path.endswith("/w000000/done"),
    )
    codes, record = run_ranks(NAME, tmp_path, {**FIXED, "consumers": 0}, 1, monkeypatch)
    d = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "verify_mismatch",
            "message": f"stream w000000: {d}/manifest names no seal of records 49 "
            f"to 49; rank 0 also failed, scenario_error: open of {d}/done "
            f"{EMFILE_WORDS}",
            "rank": 0,
            "capability": None,
        },
    )


def test_a_consumer_keeps_its_raw_doc_through_a_later_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The consumer's first look at the manifest meets EIO, and its next runs out
    of descriptors. The run fails with the raise, followed by the EIO as a
    storage error of the phase, and the consumer's raw doc of `append` counts the
    EIO, with no line taken and no segment read."""
    looks = itertools.count(1)
    real = ev._look

    def look(manifest: str, offset: int, poll: Any) -> Any:
        n = next(looks)
        if n == 1:
            return Fault("read", "EIO", manifest), None, None
        if n == 2:
            later_error("EMFILE", manifest)
        return real(manifest, offset, poll)

    monkeypatch.setattr(ev, "_look", look)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    manifest = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/manifest"
    eio = f"consumer r1 append: read of {manifest} raised EIO"
    raw = tmp_path / "out" / f"{record['run_id']}-swarm" / "r1-append.json"
    assert (codes, record["error"], json.loads(raw.read_text())) == (
        [4, 4],
        {
            "kind": "scenario_error",
            "message": (
                f"open of {manifest} {EMFILE_WORDS}; rank 1 also failed, io_error: "
                f"append faults: read EIO 1, first {eio}; 0 of 0 segment reads checked"
            ),
            "rank": 1,
            "capability": None,
        },
        {
            "role": "consumer",
            "streams": [0],
            "torn_tails": 0,
            "bad_lines": 0,
            "duplicated_lines": 0,
            "dangling_lines": 0,
            "dangling_unresolved": 0,
            "short_reads": 0,
            "zero_filled_reads": 0,
            "mismatched_reads": 0,
            "estale": 0,
            "faults": {"read EIO": 1},
            "fault_first": {"read EIO": eio},
        },
    )


@pytest.mark.integration
def test_a_sigterm_in_a_streams_verify_checks_no_later_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1 writes streams w000002 and w000003, and a SIGTERM ends its verify
    of w000002. The rank leaves the run with 143, as `prism` exits on SIGTERM,
    without checking w000003, whose check would have run out of descriptors, so
    rank 0 records rank 1 as lost. It runs rank processes, so it is an integration
    test."""
    real = ev.check_stream
    checked = Notes(tmp_path / "checked")

    def planted(check: Check, base: str, *rest: Any) -> str | None:
        if threading.current_thread().name != "rank1":
            return real(check, base, *rest)
        stream = os.path.basename(os.path.dirname(base))
        checked.add(stream)
        if stream == "w000002":
            raise Terminated
        later_error("EMFILE", ev._manifest(base))

    monkeypatch.setattr(ev, "check_stream", planted)
    params = {**FIXED, "consumers": 0, "writers_per_rank": 2}
    codes, record = run_ranks(
        NAME, tmp_path, params, 2, monkeypatch, ranks=run_process_ranks
    )
    lost = {
        "kind": "rank_lost",
        "message": "lost rank 1",
        "rank": 1,
        "capability": None,
    }
    assert (codes, record["error"], checked.read()) == ([4, 143], lost, ["w000002"])


@pytest.mark.parametrize(
    "trigger", ["unsealed", *MIXED, *(f"raised-{layout}" for layout in MIXED)]
)
def test_a_clean_retry_keeps_the_plan_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trigger: str
) -> None:
    """A planned job whose first attempt read back a renumbered seal or other
    bytes, the latter also before a read that ran out of descriptors, and whose
    retry passed, still fails the plan with a `verify` result, and the failed
    record keeps the witness. The retry's ranks share one `SharedClock`, so a
    writer that the host stalls cannot run the consumer's 0.2 s out before it
    reads a segment, and a retry with a consumer always checks its promised
    property."""
    layout = trigger.removeprefix("raised-")
    params, world = (RENUMBERED, 2) if trigger == "unsealed" else MIXED[layout]
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    with monkeypatch.context() as m:
        if trigger == "unsealed":
            _renumbered(m, 9)
        elif trigger in MIXED:
            _close_and_damage(m)
        else:
            _damage_and_raise(m, *MIXED_STREAMS, "EMFILE")
        _, failed = run_ranks(NAME, tmp_path / "a", params, world, m)
    clock = SharedClock()
    _, retry = run_ranks(
        NAME,
        tmp_path / "b",
        params,
        world,
        monkeypatch,
        sleep=clock.advance,
        clock=clock,
    )
    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "retry",
            "intent": "keep a corruption that a clean retry follows",
            "targets": {"t": str(tmp_path / "a")},
            "jobs": [
                {
                    "name": "log",
                    "scenario": NAME,
                    "target": "t",
                    "ranks": world,
                    "repeat": 1,
                    "params": params,
                }
            ],
        }
    )
    [(_, _, spec)] = expand(plan)
    records = [
        RunRecord.model_validate({**r, "job_id": spec.job_id}) for r in (failed, retry)
    ]
    verdict = evaluate(plan, records)
    witness = "names seal 9" if trigger == "unsealed" else "differs at byte 100"
    assert (failed["error"]["kind"], witness in failed["error"]["message"]) == (
        "verify_mismatch",
        True,
    )
    assert (retry["status"], verdict.verdict) == ("ok", "fail")
    assert [(r.metric, r.verdict, r.reason) for r in verdict.results] == [
        ("verify", "fail", "verify mismatch")
    ]


def test_rename_replay_counts_as_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A seal rename that took effect and then raised ENOENT, as a retried NFS
    RENAME does, counts as done."""
    rename = os.rename

    def twice(src: Any, dst: Any) -> None:
        rename(src, dst)
        if str(src).endswith("000001.open"):
            raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(os, "rename", twice)
    codes, record = run_ranks(NAME, tmp_path, {**FIXED, "consumers": 0}, 1, monkeypatch)
    [writer] = _raw(tmp_path, record, 0)["writers"]
    assert (codes, writer["rename_replays"]) == ([0], 1)
    assert _segments(record)["rename_replays"] == 1


@pytest.mark.parametrize("writers", [1, 2])
@pytest.mark.parametrize("fail_at", ["never", "seal", "done"])
def test_writer_raw_keeps_replay_after_later_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writers: int, fail_at: str
) -> None:
    """Keep a counted rename replay if a later seal or the done rename fails."""
    rename = os.rename
    seal_failed = False

    def replay(src: str | Path, dst: str | Path) -> None:
        nonlocal seal_failed
        source, target = os.fspath(src), os.fspath(dst)
        if (
            fail_at == "seal"
            and not seal_failed
            and source.endswith("/w000000/000002.open")
        ):
            seal_failed = True
            raise OSError(errno.EIO, "later seal", src)
        if fail_at == "done" and target.endswith("/w000000/done"):
            raise OSError(errno.EIO, "later done", dst)
        rename(src, dst)
        if source.endswith("/w000000/000001.open"):
            raise FileNotFoundError(errno.ENOENT, "rename replay", src)

    monkeypatch.setattr(os, "rename", replay)
    params = {
        **FIXED,
        "consumers": 0,
        "writers_per_rank": writers,
        "records_per_writer": 16,
        "record_sigma": 0,
        "segment_bytes": "4KiB",
    }
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    stream = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    if fail_at == "never":
        assert (codes, record["error"]) == ([0], None)
    else:
        error = record["error"]
        if fail_at == "seal":
            prefix = "writer 0 of rank 0: " if writers == 2 else ""
            message = f"{prefix}[Errno 5] later seal: '{stream}/000002.open'"
        else:
            message = f"writer 0 of rank 0: [Errno 5] later done: '{stream}/done'"
        assert (codes, error["kind"], error["message"]) == (
            [4],
            "scenario_error",
            message,
        )
    good = {"appended": 16, "seals": 4, "rename_replays": 0}
    first = (
        {"appended": 12, "seals": 2 if writers == 1 else 3, "rename_replays": 1}
        if fail_at == "seal"
        else {"appended": 16, "seals": 4, "rename_replays": 1}
    )
    assert _raw(tmp_path, record, 0) == {
        "role": "writer",
        "writers": [first, good] if writers == 2 else [first],
    }


def test_lost_rename_fails_the_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A seal rename that raised ENOENT and left no sealed segment fails the run
    with the error that names both paths."""
    rename = os.rename

    def lost(src: Any, dst: Any) -> None:
        if str(src).endswith("000001.open"):
            raise FileNotFoundError(2, "No such file or directory", src, None, dst)
        rename(src, dst)

    monkeypatch.setattr(os, "rename", lost)
    codes, record = run_ranks(NAME, tmp_path, {**FIXED, "consumers": 0}, 1, monkeypatch)
    stream = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": "[Errno 2] No such file or directory: "
            f"'{stream}/000001.open' -> '{stream}/000001.seg'",
            "rank": 0,
            "capability": None,
        },
    )


@pytest.mark.parametrize("writers", [1, 2])
def test_failed_done_names_the_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writers: int
) -> None:
    """A storage error of the `done` write after the window fails the run with the
    error's own kind and message under the name of the first writer that met it,
    also from a forked writer, and each other writer's follows in its notes."""
    rename = os.rename

    def failing(src: Any, dst: Any) -> None:
        if str(dst).endswith("/done"):
            raise OSError(5, "planted", dst)
        rename(src, dst)

    monkeypatch.setattr(os, "rename", failing)
    params = {**FIXED, "consumers": 0, "writers_per_rank": writers}
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    streams = f"{tmp_path}/prism-{record['run_id']}/streams"
    message = f"writer 0 of rank 0: [Errno 5] planted: '{streams}/w000000/done'"
    if writers == 2:
        message += (
            "; also failed, scenario_error: writer 1 of rank 0: [Errno 5] planted: "
            f"'{streams}/w000001/done'"
        )
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "scenario_error",
            "message": message,
            "rank": 0,
            "capability": None,
        },
    )


def test_short_append_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writev = os.writev
    monkeypatch.setattr(os, "writev", lambda fd, parts: writev(fd, parts[:1]))
    codes, record = run_ranks(NAME, tmp_path, {**FIXED, "consumers": 0}, 1, monkeypatch)
    path = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/000000.open"
    assert (codes, record["error"]) == (
        [4],
        {
            "kind": "io_error",
            "message": f"append of 662 bytes to {path} wrote 27",
            "rank": 0,
            "capability": None,
        },
    )


def test_consumer_failure_reaches_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(
        manifest: str, offset: int, poll: Any
    ) -> tuple[bytes | Fault, Fault | None, int | None]:
        raise ScenarioError(ErrorKind.IO_ERROR, "look failed")

    monkeypatch.setattr(ev, "_look", broken)
    codes, record = run_ranks(NAME, tmp_path, PAIR, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [4, 4],
        {"kind": "io_error", "message": "look failed", "rank": 1, "capability": None},
    )


def test_consumer_plan_above_the_memory_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A consumer plans 4 bytes a record of each of its streams, so 40,000 records
    of one stream pass a quarter of a 400 kB share."""
    monkeypatch.setattr(
        ev, "memory_share", lambda rank: 400_000 if rank.rank == 1 else 10**12
    )
    params = {**PAIR, "records_per_writer": 40_000}
    codes, record = run_ranks(NAME, tmp_path, params, 2, monkeypatch)
    assert (codes, record["error"]) == (
        [2, 2],
        {
            "kind": "validation",
            "message": "records_per_writer=40000 plans 0.2 MB of records on rank 1, "
            "above the 0.1 MB that a quarter of its memory share allows; lower "
            "records_per_writer",
            "rank": 1,
            "capability": None,
        },
    )


@pytest.mark.parametrize(
    ("records", "writers", "advice"),
    [
        pytest.param(40_000, 1, "records_per_writer", id="one-writer"),
        pytest.param(10_000, 4, "records_per_writer or writers_per_rank", id="forked"),
    ],
)
def test_plan_above_the_memory_share(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    records: int,
    writers: int,
    advice: str,
) -> None:
    """A writer rank plans 31 bytes a record of each of its writers, so 40,000
    records of one writer, or 10,000 of each of 4, pass a quarter of a 4 MB
    share, before any writer is forked, and the advice names `writers_per_rank`
    only when it can be lowered."""
    monkeypatch.setattr(ev, "memory_share", lambda rank: 4_000_000)
    params = {
        "consumers": 0,
        "records_per_writer": records,
        "writers_per_rank": writers,
    }
    codes, record = run_ranks(NAME, tmp_path, params, 1, monkeypatch)
    assert (codes, record["error"]) == (
        [2],
        {
            "kind": "validation",
            "message": f"records_per_writer={records} plans 1.2 MB of records on "
            "rank 0, above the 1.0 MB that a quarter of its memory share allows; "
            f"lower {advice}",
            "rank": 0,
            "capability": None,
        },
    )


_SEAL0_CLOSE = "close of <s>/000000.seg raised EIO"
_NO_FDS = (
    "raised EMFILE: the client ran out of file descriptors, a client limit and not "
    "a storage error; raise RLIMIT_NOFILE or fs.file-max"
)
HELD_SEAL_CASES = {
    "healthy": ({}, None),
    "read-close": (
        {"close": errno.EIO},
        (
            f"compact faults: close EIO 1, first consumer r1 compact: {_SEAL0_CLOSE}; "
            "4 of 4 held reads checked"
        ),
    ),
    "fault-read-close": (
        {"pread": errno.EIO, "close": errno.EIO},
        (
            f"compact faults: close EIO 1, pread EIO 1, first consumer r1 compact: "
            f"{_SEAL0_CLOSE}; 3 of 4 held reads checked"
        ),
    ),
    "raised-read-close": (
        {"pread": errno.EMFILE, "close": errno.EIO},
        f"pread of <s>/000000.seg {_NO_FDS}; {_SEAL0_CLOSE}",
    ),
    "partial-open": (
        {"open": errno.EMFILE, "close": errno.EIO},
        f"open of <s>/000001.seg {_NO_FDS}; {_SEAL0_CLOSE}",
    ),
}
"""The planted errnos of the consumer's held seals in phase `compact`: `pread` and
`close` hit seal 0, and `open` seal 1, which the consumer opens after seal 0, and
the run's error, with stream 0's directory as `<s>`, None for a passing run."""


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(c, marks=pytest.mark.integration) if c == "read-close" else c
        for c in HELD_SEAL_CASES
    ],
)
def test_held_seals_close_on_every_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The consumer holds seals 0 and 1 across merge 0. Whether a held read
    returns a fault, raises, or works, and whether an `open` of a later seal
    raises, every held fd is closed, and a failed close of seal 0 is in the run's
    error: counted beside a read that ended, a storage error of phase `compact`,
    or after the error that a raised read or `open` gave, which the failed close
    makes an `io_error`, as `faults.storage_error` says of a client out of
    descriptors. Its `read-close` case runs swarm.eventlog on thread ranks and took
    1.5 s or more in each of two local 2-CPU runs, so it runs with the integration
    tests."""
    planted, error = HELD_SEAL_CASES[case]
    armed = threading.local()
    opened: dict[int, str] = {}
    closed: list[str] = []
    real_open, real_pread, real_close = os.open, os.pread, os.close

    def fail(call: str, path: str, seal: str) -> None:
        code = planted.get(call)
        if getattr(armed, "on", False) and code and path.endswith(seal):
            raise OSError(code, os.strerror(code), path)

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        fail("open", str(path), "/000001.seg")
        fd = real_open(path, flags, *rest, **kw)
        if getattr(armed, "on", False):
            opened[fd] = str(path)
        return fd

    def pread(fd: int, n: int, offset: int) -> bytes:
        fail("pread", opened.get(fd, ""), "/000000.seg")
        return real_pread(fd, n, offset)

    def close(fd: int) -> None:
        path = opened.pop(fd, "")
        real_close(fd)
        if path:
            closed.append(os.path.basename(path))
            fail("close", path, "/000000.seg")

    real_compact = ev.EventlogScenario._compact

    def compact(self: Any, *args: Any) -> None:
        # Only the consumer holds seals.
        armed.on = self._streams is not None
        try:
            real_compact(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "pread", pread)
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(ev.EventlogScenario, "_compact", compact)
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    message = record["error"] and record["error"]["message"]
    held = ["000000.seg"] if case == "partial-open" else ["000000.seg", "000001.seg"]
    assert (opened, sorted(set(closed) & {"000000.seg", "000001.seg"})) == ({}, held)
    if error is None:
        assert (codes, message) == ([0, 0], None)
        return
    streams = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    assert (codes, record["error"]["kind"], message.replace(streams, "<s>")) == (
        [4, 4],
        "io_error",
        error,
    )


def test_held_close_survives_another_ranks_failed_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer's merge 0 raises EIO while the consumer holds seals 0 and 1, so
    the merge step's agreement fails on both ranks, and the consumer's close of
    seal 0 then raises EIO. The record keeps that close beside the writer's error."""
    armed = threading.local()
    opened: dict[int, str] = {}
    real_open, real_close = os.open, os.close
    real_compact = ev.EventlogScenario._compact

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        fd = real_open(path, flags, *rest, **kw)
        if getattr(armed, "on", False):
            opened[fd] = str(path)
        return fd

    def close(fd: int) -> None:
        path = opened.pop(fd, "")
        real_close(fd)
        if path.endswith("/000000.seg"):
            raise OSError(errno.EIO, os.strerror(errno.EIO), path)

    def compact(self: Any, *args: Any) -> None:
        # Only the consumer holds seals.
        armed.on = self._streams is not None
        try:
            real_compact(self, *args)
        finally:
            armed.on = False

    def merge(self: Any, ctx: Any, params: Any, state: Any, g: int) -> int:
        raise OSError(errno.EIO, os.strerror(errno.EIO), f"merge {g}")

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(ev.EventlogScenario, "_compact", compact)
    monkeypatch.setattr(ev.EventlogScenario, "_merge", merge)
    codes, record = run_ranks(NAME, tmp_path, COMPACT, 2, monkeypatch)
    streams = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    message = record["error"]["message"].replace(streams, "<s>")
    assert (codes, record["error"]["kind"], opened) == ([4, 4], "scenario_error", {})
    assert message == (
        "[Errno 5] Input/output error: 'merge 0'; rank 1 also failed, io_error: "
        f"compact faults: close EIO 1, first consumer r1 compact: {_SEAL0_CLOSE}; "
        "0 of 0 held reads checked"
    )


@pytest.mark.parametrize(
    ("held", "defect"),
    [
        pytest.param(b"", None, id="nothing"),
        pytest.param(RECORDS[0][:300], None, id="early_end"),
        pytest.param(WHOLE, None, id="every_record"),
        pytest.param(
            _flipped(RECORDS[0][:300], 100),
            ev.Defect("mismatched", "record 0 differs at byte 100"),
            id="other_bytes",
        ),
        pytest.param(
            RECORDS[0] + bytes(50),
            ev.Defect(
                "zero_filled", f"holds zeros at byte {SIZES[0]} where record 1 belongs"
            ),
            id="zeros",
        ),
    ],
)
def test_cut_segment_read_judges_only_what_it_got(
    held: bytes, defect: ev.Defect | None
) -> None:
    """The bytes a segment read got before it failed show other bytes or zeros
    where a record belongs, and a read that only ends early shows nothing, since
    the rest is unread."""
    cut = faults.CutRead("read", "EIO", "/w/s")
    cut.held = held
    assert ev._cut_defect(cut, 0, FIRST, POOL, SIZES) == defect


@pytest.mark.parametrize("flip", [True, False])
def test_segment_read_cut_after_other_bytes_keeps_the_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flip: bool
) -> None:
    """Verify's read of seal 0 of stream w000000 gets its first 150 bytes, byte
    100 flipped when `flip`, and then fails with EIO. The flipped byte fails the
    run with `verify_mismatch` naming it and the EIO, and the healthy bytes leave
    the EIO's `scenario_error` alone, with no short segment invented."""

    def planted(path: str) -> tuple[bytes | Fault, Fault | None]:
        data, shut = read_whole_and_close(path)
        if not path.endswith("/w000000/000000.seg"):
            return data, shut
        assert isinstance(data, bytes)
        cut = faults.CutRead("read", "EIO", path)
        cut.held = _flipped(data[:150], 100) if flip else data[:150]
        return cut, shut

    monkeypatch.setattr(ev, "read_whole_and_close", planted)
    params, world = MIXED["streams"]
    codes, record = run_ranks(NAME, tmp_path, params, world, monkeypatch)
    seg = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/000000.seg"
    eio = f"read of {seg} raised EIO"
    error = record["error"]
    if not flip:
        assert (codes, error["kind"], eio in error["message"]) == (
            [4],
            "scenario_error",
            True,
        ), error
        return
    assert (codes, error["kind"]) == ([4], "verify_mismatch"), error
    assert error["message"].startswith(
        f"stream w000000: {seg}: record 0 differs at byte 100 before {eio}"
    ), error


def test_a_raised_open_closes_every_seal_held_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With merges of three seals the consumer holds seals 0 and 1 when the `open`
    of seal 2 raises EMFILE, so `close_after` gets two fds, and closes both."""
    armed = threading.local()
    opened: dict[int, str] = {}
    real_open, real_close = os.open, os.close

    def open_(path: Any, flags: int, *rest: Any, **kw: Any) -> int:
        if getattr(armed, "on", False) and str(path).endswith("/000002.seg"):
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), str(path))
        fd = real_open(path, flags, *rest, **kw)
        if getattr(armed, "on", False):
            opened[fd] = os.path.basename(path)
        return fd

    def close(fd: int) -> None:
        opened.pop(fd, None)
        real_close(fd)

    real_hold = ev.EventlogScenario._hold

    def hold(self: Any, *args: Any) -> None:
        armed.on = True
        try:
            real_hold(self, *args)
        finally:
            armed.on = False

    monkeypatch.setattr(os, "open", open_)
    monkeypatch.setattr(os, "close", close)
    monkeypatch.setattr(ev.EventlogScenario, "_hold", hold)
    codes, record = run_ranks(NAME, tmp_path, {**PAIR, "compact": 3}, 2, monkeypatch)
    assert (codes, record["error"]["kind"], opened) == ([4, 4], "scenario_error", {})
    assert f"open of {tmp_path}" in record["error"]["message"]


TRIO = {**FIXED, "placement": "same_node", "poll_interval_ms": 0, "timeout_s": 0.5}
"""Two writer ranks and one consumer on one node. A consumer that hears no new
line for 0.5 s ends its phase, so a stream whose writer failed holds it no
longer."""


def _fail_writer1_append(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make writer 1's append of record 40 raise EIO."""
    put = ev.EventlogScenario._put

    def failing(self: ev.EventlogScenario, fd: int, *rest: Any) -> None:
        if self._w == 1 and self._appended == 40:
            raise OSError(errno.EIO, os.strerror(errno.EIO), self._open_path())
        put(self, fd, *rest)

    monkeypatch.setattr(ev.EventlogScenario, "_put", failing)


def _consumer_reads_writer0_seg0(monkeypatch: pytest.MonkeyPatch, gives: str) -> None:
    """Make the consumer's read of segment 0 of stream 0 give zeros once, when
    `gives` is `zeros`, or raise EIO every time, when it is `eio`."""
    real = read_into_and_close
    seen: list[str] = []

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        if not path.endswith("/w000000/000000.seg"):
            return real(path, view)
        if gives == "eio":
            return Fault("read", "EIO", path), None
        got, shut = real(path, view)
        if not seen and isinstance(got, int):
            seen.append(path)
            view[:got] = bytes(got)
        return got, shut

    monkeypatch.setattr(ev, "read_into_and_close", read)


@pytest.mark.parametrize(
    ("read", "append", "codes", "error", "checks", "verdict"),
    [
        pytest.param(
            None,
            False,
            [0, 0, 0],
            None,
            [(True, 10, 0)],
            "pass",
            id="healthy",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            None,
            True,
            [4, 4, 4],
            "scenario_error: [Errno 5] Input/output error: '{s1}/000004.open'",
            [],
            "pass",
            id="error-only",
            marks=pytest.mark.integration,
        ),
        pytest.param(
            "eio",
            True,
            [4, 4, 4],
            # The consumer reads the segment again until its window ends, so the
            # count of its reads varies, each left unjudged beside the 4 judged.
            (
                "scenario_error: [Errno 5] Input/output error: '{s1}/000004.open'; "
                "rank 2 also failed, io_error: append faults: read EIO {n}, first "
                "consumer r2 append: read of {s0}/000000.seg raised EIO; 4 of {t} "
                "segment reads checked"
            ),
            [],
            "pass",
            id="unread-segment",
        ),
        pytest.param(
            "zeros",
            True,
            [4, 4, 4],
            (
                "verify_mismatch: consumer r2 read {s0}/000000.seg: holds zeros at "
                "byte 0 where record 0 belongs; rank 1 also failed, scenario_error: "
                "[Errno 5] Input/output error: '{s1}/000004.open'"
            ),
            [],
            "fail",
            id="wrong-read-then-error",
        ),
    ],
)
def test_a_wrong_read_survives_a_later_phase_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    read: str | None,
    append: bool,
    codes: list[int],
    error: str | None,
    checks: list[tuple[int, int, int]],
    verdict: str,
) -> None:
    """The consumer reads zeros from writer 0's first segment, and later writer 1's
    append raises EIO, which fails the phase, so no verify runs. Every rank ends,
    the record keeps the read as wrong data with the EIO after it, since no
    writer check ran to tell a broken `close_to_open` from the writer's own loss,
    and a later healthy attempt leaves the plan failed. The EIO alone, or with a
    consumer whose reads of that segment raised and so saw no bytes, stays an
    ordinary failure with no check, and the consumer's raised reads join its
    message as a note. `checks` holds each check's promised, checked, and
    violations, the healthy run's from verify. Both runs take turns on one clock,
    so the consumer's 0.5 s runs out only after both writers ended. Its `error-only`
    and `healthy` cases run swarm.eventlog on thread ranks and took 1.5 s or more in
    each of two local 2-CPU runs, so they run with the integration tests."""
    with monkeypatch.context() as faulted:
        if read is not None:
            _consumer_reads_writer0_seg0(faulted, read)
        if append:
            _fail_writer1_append(faulted)
        timing = _settled(faulted, 2)
        got, record = run_ranks(NAME, tmp_path, TRIO, 3, faulted, **timing)
    paths = [tmp_path / "faulted.json", tmp_path / "healthy.json"]
    next((tmp_path / "out").glob("*.json")).rename(paths[0])
    timing = _settled(monkeypatch, 2)
    healthy_codes, _ = run_ranks(NAME, tmp_path, TRIO, 3, monkeypatch, **timing)
    next((tmp_path / "out").glob("*.json")).rename(paths[1])

    streams = f"{tmp_path}/prism-{record['run_id']}/streams"
    failed = record["error"]
    message = failed and f"{failed['kind']}: {failed['message']}"
    n = int(found[1]) if (found := re.search(r"read EIO (\d+)", message or "")) else 0
    assert (
        got,
        message,
        [
            (s["promised"], s["checked"], s["violations"])
            for s in record["semantics"]
            if s["property"] == "close_to_open"
        ],
    ) == (
        codes,
        error
        and error.format(
            s0=f"{streams}/w000000", s1=f"{streams}/w000001", n=n, t=n + 4
        ),
        checks,
    )
    assert healthy_codes == [0, 0, 0]
    judged = judge_attempts(tmp_path, NAME, 3, TRIO, paths, capsys)
    assert (
        judged.code,
        judged.verdict,
        judged.text_verdict.split(",")[0],
        [f for f in judged.findings if f in ("promise broken", "verify mismatch")],
    ) == (
        5 if verdict == "fail" else 0,
        verdict,
        f"verdict: {verdict}",
        ["verify mismatch"] if verdict == "fail" else [],
    )


@pytest.mark.parametrize("damaged", [False, True], ids=["healthy", "damaged"])
def test_a_cut_read_survives_a_later_phase_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: bool
) -> None:
    """The consumer's first read of writer 0's first segment raises ESTALE after
    its first 150 bytes, byte 100 flipped when `damaged`, and later writer 1's
    append raises EIO, which fails the phase, so no verify runs. The record keeps
    the flipped byte as the consumer's wrong data, with the EIO after it, as for
    a whole read of other bytes, and healthy bytes leave the EIO alone. The run
    takes turns on one clock, so the consumer's 0.5 s runs out only after both
    writers ended."""
    real = read_into_and_close
    seen: list[str] = []

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = real(path, view)
        if seen or not path.endswith("/w000000/000000.seg") or isinstance(got, Fault):
            return got, shut
        seen.append(path)
        if damaged:
            view[100] ^= 0xFF
        return _cut_read("read", "ESTALE", bytes(view[:150]), path), shut

    monkeypatch.setattr(ev, "read_into_and_close", read)
    _fail_writer1_append(monkeypatch)
    timing = _settled(monkeypatch, 2)
    codes, record = run_ranks(NAME, tmp_path, TRIO, 3, monkeypatch, **timing)
    streams = f"{tmp_path}/prism-{record['run_id']}/streams"
    eio = f"[Errno 5] Input/output error: '{streams}/w000001/000004.open'"
    want = {"kind": "scenario_error", "message": eio, "rank": 1, "capability": None}
    if damaged:
        seg = f"{streams}/w000000/000000.seg"
        want = {
            "kind": "verify_mismatch",
            "message": f"consumer r2 read {seg}: record 0 differs at byte 100 before "
            f"read of {seg} raised ESTALE; rank 1 also failed, scenario_error: {eio}",
            "rank": 2,
            "capability": None,
        }
    assert (codes, record["error"]) == ([4, 4, 4], want)


def _nocto(path: str) -> TargetInfo:
    """Describe the mount of `path` as NFS mounted `nocto`, which promises no
    `close_to_open`."""
    return posix.target_info(path).model_copy(
        update={"fs_type": "nfs", "mount_options": {"nocto": ""}}
    )


def test_a_misread_is_no_wrong_data_on_a_mount_without_close_to_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a mount that promises no `close_to_open`, the consumer's read of zeros
    in writer 0's first segment is no wrong data, since only a promise makes
    another client's bytes the writer's. The run passes, and the read counts as
    the one unpromised `close_to_open` violation of the 10 segment reads.
    The raw doc counts one zero-filled read and keeps the same words as the judge."""
    _consumer_reads_writer0_seg0(monkeypatch, "zeros")
    timing = _settled(monkeypatch, 2)
    codes, record = run_ranks(
        NAME, tmp_path, TRIO, 3, monkeypatch, probe=_nocto, **timing
    )
    seg = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/000000.seg"
    words = f"consumer r2 read {seg}: holds zeros at byte 0 where record 0 belongs"
    raw = _raw(tmp_path, record, 2)
    assert (
        codes,
        record["error"],
        [
            (s["promised"], s["checked"], s["violations"], s["example"])
            for s in record["semantics"]
            if s["property"] == "close_to_open"
        ],
        (raw["short_reads"], raw["zero_filled_reads"], raw["mismatched_reads"]),
        raw["misread_first"],
    ) == (
        [0, 0, 0],
        None,
        [(False, 10, 1, words)],
        (0, 1, 0),
        words,
    )


@pytest.mark.parametrize(
    ("zeros", "counts"),
    [
        pytest.param((), (0, 0, 0), id="clean"),
        pytest.param((0,), (0, 1, 0), id="zeros"),
        pytest.param((0, 1), (0, 2, 0), id="zeros-twice"),
    ],
)
def test_a_failed_append_keeps_raw_misreads_without_a_close_to_open_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    zeros: tuple[int, ...],
    counts: tuple[int, int, int],
) -> None:
    """Writer 1's append raises EIO on a mount that promises no `close_to_open`.
    In the zeros case, the consumer reads zeros in writer 0's first segment.
    The record keeps the EIO. No verify runs to check the writer's stream and
    tell a broken `close_to_open` from the writer's own loss, so there is no
    `close_to_open` row. The raw doc counts the misread and keeps its words in
    the zeros case.
    With two misreads, the raw doc counts both and keeps the first one's words,
    from segment 0.
    It has zero misreads and no words when the reads are intact."""
    segments = tuple(f"/w000000/{k:06d}.seg" for k in zeros)
    seen: set[str] = set()

    def read(path: str, view: memoryview) -> tuple[int | Fault, Fault | None]:
        got, shut = read_into_and_close(path, view)
        if isinstance(got, int) and path not in seen and path.endswith(segments):
            seen.add(path)
            view[:got] = bytes(got)
        return got, shut

    if zeros:
        monkeypatch.setattr(ev, "read_into_and_close", read)
    _fail_writer1_append(monkeypatch)
    timing = _settled(monkeypatch, 2)
    codes, record = run_ranks(
        NAME, tmp_path, TRIO, 3, monkeypatch, probe=_nocto, **timing
    )
    streams = f"{tmp_path}/prism-{record['run_id']}/streams"
    raw = _raw(tmp_path, record, 2)
    assert (
        codes,
        record["error"],
        [s for s in record["semantics"] if s["property"] == "close_to_open"],
        (raw["short_reads"], raw["zero_filled_reads"], raw["mismatched_reads"]),
    ) == (
        [4, 4, 4],
        {
            "kind": "scenario_error",
            "message": f"[Errno 5] Input/output error: '{streams}/w000001/000004.open'",
            "rank": 1,
            "capability": None,
        },
        [],
        counts,
    )
    if zeros:
        seg = f"{streams}/w000000/000000.seg"
        assert raw["misread_first"] == (
            f"consumer r2 read {seg}: holds zeros at byte 0 where record 0 belongs"
        )
    else:
        assert "misread_first" not in raw


def test_a_failed_merge_keeps_the_raw_misread_without_a_close_to_open_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writer 0 drops record 2 on a mount that promises no `close_to_open`.
    The consumer reads the segment without that record. The writer finds the
    short segment while merging and the record keeps its `verify_mismatch`.
    The phase fails before verify. The `close_to_open` check needs verify's
    check of the writer's stream to tell a broken `close_to_open` from the
    writer's own loss, so the record has no such row. The raw doc counts one
    mismatch and keeps the words that name the missing record."""
    _drop_writer0_record2(monkeypatch)
    timing = _settled(monkeypatch, 1)
    codes, record = run_ranks(
        NAME, tmp_path, COMPACT, 2, monkeypatch, probe=_nocto, **timing
    )
    seg = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/000000.seg"
    raw = _raw(tmp_path, record, 1)
    assert (
        codes,
        record["error"],
        [s for s in record["semantics"] if s["property"] == "close_to_open"],
        (raw["short_reads"], raw["zero_filled_reads"], raw["mismatched_reads"]),
        raw.get("misread_first"),
    ) == (
        [4, 4],
        {
            "kind": "verify_mismatch",
            "message": f"{seg} holds 16293 bytes, its seal line names 17195",
            "rank": 0,
            "capability": None,
        },
        [],
        (0, 0, 1),
        f"consumer r1 read {seg}: record 2 is missing, record 3 follows record 1",
    )


def _drop_writer0_record2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make writer 0's append of record 2 return as if stored and store nothing,
    as the negative control `drop` does."""
    put = ev.EventlogScenario._put

    def dropping(self: ev.EventlogScenario, fd: int, *rest: Any) -> None:
        if self._w == 0 and self._appended == 2:
            return
        put(self, fd, *rest)

    monkeypatch.setattr(ev.EventlogScenario, "_put", dropping)


@pytest.mark.parametrize("peer_error", [False, True], ids=["verify", "failed-phase"])
def test_a_writers_own_loss_is_no_promised_cross_client_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, peer_error: bool
) -> None:
    """Writer 0's append of record 2 is acknowledged and never stored, and the
    consumer reads the seal without it. In verify the writer's own check finds
    the loss and leaves its stream out of `close_to_open`. When writer 1's later
    append raises EIO, no verify runs, and the consumer's read fails the run as
    wrong data, still with no `close_to_open` violation. The run takes turns on
    one clock, so the consumer's 0.5 s runs out only after both writers ended."""
    with monkeypatch.context() as faulted:
        _drop_writer0_record2(faulted)
        if peer_error:
            _fail_writer1_append(faulted)
        timing = _settled(faulted, 2)
        codes, record = run_ranks(NAME, tmp_path, TRIO, 3, faulted, **timing)
    violated = [
        (s["promised"], s["violations"])
        for s in record["semantics"]
        if s["property"] == "close_to_open" and s["violations"]
    ]
    seg = f"{tmp_path}/prism-{record['run_id']}/streams/w000000/000000.seg"
    assert (codes, record["error"]["kind"], violated) == (
        [4] * 3,
        "verify_mismatch",
        [],
    )
    if peer_error:
        assert record["error"]["message"].startswith(
            f"consumer r2 read {seg}: record 2 is missing, record 3 follows record 1"
        ), record["error"]


@pytest.mark.parametrize(
    ("name", "fault", "words"),
    [
        pytest.param(
            "manifest",
            lambda path, data: _cut_read("read", "ENOENT", data[:53], path),
            "read ENOENT 1, first verify: read of {d}/manifest raised ENOENT; 1 of 6",
            id="manifest-read-enoent",
        ),
        pytest.param(
            "manifest",
            lambda path, data: _cut_read("read", "EIO", data[:53], path),
            "read EIO 1, first verify: read of {d}/manifest raised EIO; 1 of 6",
            id="manifest-read-eio",
        ),
        pytest.param(
            "manifest",
            lambda path, data: Fault("open", "EIO", path),
            "open EIO 1, first verify: open of {d}/manifest raised EIO; 1 of 6",
            id="manifest-open-eio",
        ),
    ],
)
def test_a_failed_manifest_read_keeps_its_stream_out_of_close_to_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    fault: Callable[[str, bytes], Fault],
    words: str,
) -> None:
    """Writer 0's append of record 2 is acknowledged and never stored, and the
    consumer reads seal 0 without it. In verify the writer's read of its
    manifest raises ENOENT or EIO after the first line, or its open of the
    manifest raises EIO, so the writer judges none of its segments and finds no
    defect. Its stream stays out of `close_to_open`, which judges the 6 seals of
    writer 1, and the consumer's read fails the run as wrong data, which the
    writer's storage error follows."""
    with monkeypatch.context() as faulted:
        _drop_writer0_record2(faulted)
        _plant_verify_read(faulted, name, fault)
        timing = _settled(faulted, 2)
        codes, record = run_ranks(NAME, tmp_path, TRIO, 3, faulted, **timing)
    d = f"{tmp_path}/prism-{record['run_id']}/streams/w000000"
    close_to_open = [
        (s["promised"], s["checked"], s["violations"])
        for s in record["semantics"]
        if s["property"] == "close_to_open"
    ]
    assert (codes, record["error"], close_to_open) == (
        [4] * 3,
        {
            "kind": "verify_mismatch",
            "message": f"consumer r2 read {d}/000000.seg: record 2 is missing, "
            "record 3 follows record 1; rank 0 also failed, scenario_error: verify "
            f"faults: {words.format(d=d)} files checked",
            "rank": 2,
            "capability": None,
        },
        [(True, 6, 0)],
    )
