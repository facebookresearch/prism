# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.eventlog` on 2 subprocess ranks started by `prism launch`, one writer and
one consumer on one node, under a 2 s stonewall: on a local filesystem every
check holds, the consumer reads every seal, and its window ends at the
stonewall, with `compact` every merge's held and compacted reads hold, with
`consume=tail` every read of an open segment holds a prefix of its records, and with
`writers_per_rank` above 1 the writer rank forks its writers, whose ops, seals,
and streams count as the rank's."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.integration

LAUNCH = [sys.executable, "-m", "prism_bench", "launch", "--ranks", "2", "--"]
SETS = [
    "placement=same_node",
    "duration_s=2",
    "segment_bytes=64KiB",
    "poll_interval_ms=10",
    "timeout_s=10",
]


def _run(tmp_path: Path, sets: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the pair with `sets` beside `SETS`, and return its record and the
    writer's raw doc."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    proc = subprocess.run(
        [*LAUNCH, sys.executable, "-m", "prism_bench", "run", "swarm.eventlog"]
        + ["--target", str(target), "--out", str(out)]
        + [arg for s in SETS + sets for arg in ("--set", s)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    record: dict[str, Any] = json.loads(path.read_text())
    raw = json.loads((out / f"{record['run_id']}-swarm" / "r0-append.json").read_text())
    return record, raw


def _checks(record: dict[str, Any]) -> dict[str, tuple[int, int]]:
    return {s["property"]: (s["checked"], s["violations"]) for s in record["semantics"]}


@pytest.mark.parametrize(
    "sets",
    [
        pytest.param([], id="held"),
        pytest.param(["writer_fd=close", "flush=fsync"], id="close-fsync"),
        pytest.param(["poll=reopen"], id="reopen"),
    ],
)
def test_two_ranks_same_node(tmp_path: Path, sets: list[str]) -> None:
    record, raw = _run(tmp_path, sets)
    phases = {p["name"]: p for p in record["phases"]}
    assert [(name, p["window"]) for name, p in phases.items()] == [
        ("append", None),
        ("seal", "append"),
        ("poll", "append"),
        ("query", "append"),
    ]
    [writer] = raw["writers"]
    assert _checks(record) == {
        "close_to_open": (writer["seals"], 0),
        "visible_within_timeout": (writer["seals"], 0),
    }
    consumer = next(r for r in phases["append"]["per_rank"] if r["rank"] == 1)
    assert 2 * 10**9 <= consumer["duration_ns"] <= 2 * 10**9 + 5 * 10**8


def test_tail_consumer(tmp_path: Path) -> None:
    """With `consume=tail` the consumer reads the open segment whole on every pass,
    in phase `tail` of the window of `append`, and on a local filesystem no read
    holds zeros or other bytes."""
    record, raw = _run(tmp_path, ["consume=tail", "writer_fd=close"])
    phases = {p["name"]: p for p in record["phases"]}
    segments = phases["append"]["hazards"]["segments"]
    assert (phases["tail"]["window"], phases["tail"]["ops"] > 0) == ("append", True)
    assert (segments["tail_zero_filled_reads"], segments["tail_mismatched_reads"]) == (
        0,
        0,
    )
    [writer] = raw["writers"]
    assert _checks(record) == {
        "close_to_open": (writer["seals"], 0),
        "visible_within_timeout": (writer["seals"], 0),
    }


def test_compact_on_two_ranks(tmp_path: Path) -> None:
    """With `compact=2` the writer merges every two seals in phase `compact`, and
    the consumer's held reads of the merged seals and its reads of the compacted
    segments all hold."""
    record, raw = _run(tmp_path, ["compact=2"])
    [writer] = raw["writers"]
    merges = writer["seals"] // 2
    [compact] = [p for p in record["phases"] if p["name"] == "compact"]
    assert (compact["ops"], compact["window"]) == (merges, None)
    assert _checks(record) == {
        "close_to_open": (writer["seals"] + merges, 0),
        "visible_within_timeout": (writer["seals"], 0),
        "no_estale": (2 * merges, 0),
    }


def test_forked_writers_fixed_work(tmp_path: Path) -> None:
    """Without consumers each of the 2 ranks forks 4 writers, which append 50
    records of 1024 bytes each, flush after every second, and seal at 16 KiB,
    after records 16, 32, and 48 and at the last, so the rank's phases sum every
    writer's ops."""
    record, raw = _run(
        tmp_path,
        [
            "consumers=0",
            "duration_s=null",
            "records_per_writer=50",
            "records_per_s=0",
            "record_sigma=0",
            "segment_bytes=16KiB",
            "flush=fdatasync",
            "flush_every=2",
            "writers_per_rank=4",
        ],
    )
    assert {p["name"]: (p["ops"], p["bytes"]) for p in record["phases"]} == {
        "append": (400, 409600),
        "sync": (200, 0),
        "seal": (32, 1696),
    }
    writer = {"appended": 50, "seals": 4, "rename_replays": 0}
    assert raw == {"role": "writer", "writers": [writer] * 4}
    assert record["semantics"] == []


def test_forked_writers_compact(tmp_path: Path) -> None:
    """With 2 writers per rank and `compact=2` the writer rank merges every two
    seals of each stream, and the consumer's held and compacted reads hold."""
    record, raw = _run(tmp_path, ["writers_per_rank=2", "compact=2"])
    merges = sum(w["seals"] // 2 for w in raw["writers"])
    seals = sum(w["seals"] for w in raw["writers"])
    [compact] = [p for p in record["phases"] if p["name"] == "compact"]
    assert compact["ops"] == merges > 0
    assert _checks(record) == {
        "close_to_open": (seals + merges, 0),
        "visible_within_timeout": (seals, 0),
        "no_estale": (2 * merges, 0),
    }
