# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `coord.*` scenarios at their defaults across 4 subprocess ranks started by
`prism launch`: on a local filesystem every check holds. `coord.lock` and
`coord.visibility`, which run 300 s by default, run fixed work at small caps.
`swarm.state` runs its `lock_replace` updates under `lock_kind=fcntl` on one key,
where only process ranks show that the lock excludes, since thread ranks share
one process's fcntl locks. For the same reason, two process ranks that hold one
fcntl lock 50 ms each show the other's hold as their wait. With `procs_per_rank`
each rank's processes do its ops inside the rank's window, with `pollers_per_rank`
each `coord.visibility` partner's processes poll every round, and they are gone
when the launcher returns. Under `pairing` `fan_out` rank 0's changes are polled
by the 3 other ranks, and under `fan_in` rank 0 polls for the changes of the 3
others. Planted interleavings of two `coord.lock` process ranks, from
`support.lock_plant`, check the exclusion verdict when a clear of the owner slot
fails, and when a find reads a short mark write between its calls."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from smoke import window_faults

pytestmark = pytest.mark.integration

LAUNCH = [sys.executable, "-m", "prism_bench", "launch"]
LOCK = ["duration_s=null", "ops_per_rank=200"]


@pytest.mark.parametrize(
    ("scenario", "sets", "expected"),
    [
        # Each of the 4 ranks judges its 200 rounds, and each of the 2 pairs its
        # 2 final reads in verify.
        pytest.param(
            "coord.pingpong",
            ["pairing=same_node"],
            {"close_to_open": 804},
            id="pingpong",
        ),
        pytest.param(
            "coord.visibility",
            ["pairing=same_node", "duration_s=null", "rounds=20"],
            {"visible_within_timeout": 40},
            id="visibility",
        ),
        pytest.param(
            "coord.visibility",
            ["pairing=fan_out", "duration_s=null", "rounds=10"],
            {"visible_within_timeout": 30},
            id="visibility-fan_out",
        ),
        pytest.param(
            "coord.visibility",
            ["pairing=fan_in", "poll=scandir", "duration_s=null", "rounds=10"],
            {"visible_within_timeout": 10},
            id="visibility-fan_in",
        ),
        pytest.param("coord.claim", [], {"rename_exclusive": 400}, id="claim"),
        pytest.param("coord.lock", LOCK, {"fcntl_exclusion": 800}, id="lock-fcntl"),
        pytest.param(
            "coord.lock",
            [*LOCK, "lock_kind=flock"],
            {"flock_exclusion": 800},
            id="lock-flock",
        ),
        pytest.param(
            "coord.lock",
            [*LOCK, "lock_kind=excl_file"],
            {"excl_create": 800},
            id="lock-excl_file",
        ),
        pytest.param(
            "coord.replace",
            [],
            {"atomic_replace": None, "no_estale": None, "close_to_open": 3},
            id="replace",
        ),
        pytest.param(
            "coord.replace",
            ["lookup=stat", "duration_s=1", "timeout_s=5", "replaces=1000000"],
            {"atomic_replace": None, "no_estale": None, "close_to_open": 3},
            id="replace-stat",
        ),
        pytest.param(
            "coord.replace",
            ["holder=writer_node"],
            {"atomic_replace": None, "no_estale": None, "close_to_open": 3},
            id="replace-writer-holder",
        ),
        pytest.param(
            "coord.replace",
            ["writers_at=last"],
            {"atomic_replace": None, "no_estale": None, "close_to_open": 3},
            id="replace-writers-last",
        ),
        pytest.param("coord.append", [], {"append_atomic": 4000}, id="append"),
        pytest.param(
            "coord.append",
            ["procs_per_rank=2"],
            {"append_atomic": 4000},
            id="append-procs",
        ),
        pytest.param(
            "coord.lock",
            [*LOCK, "procs_per_rank=2"],
            {"fcntl_exclusion": 800},
            id="lock-fcntl-procs",
        ),
        pytest.param(
            "coord.lock",
            [*LOCK, "lock_kind=flock", "procs_per_rank=2"],
            {"flock_exclusion": 800},
            id="lock-flock-procs",
        ),
        pytest.param(
            "swarm.state",
            [*LOCK, "keys=1", "lock_kind=fcntl", "placement=same_node"],
            {"no_estale": None, "atomic_replace": None, "close_to_open": 800},
            id="state-fcntl",
        ),
    ],
)
def test_coord_holds(
    tmp_path: Path, scenario: str, sets: list[str], expected: dict[str, int | None]
) -> None:
    # `expected` maps each property to its `checked`, or to None for a count that
    # depends on timing, such as the reads of coord.replace.
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "4", "--", sys.executable, "-m", "prism_bench", "run"]
        + [scenario, "--target", str(target), "--out", str(out)]
        + [arg for s in sets for arg in ("--set", s)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert record["status"] == "ok"
    got = [(s["property"], s["checked"], s["violations"]) for s in record["semantics"]]
    assert [(p, c if expected.get(p) else None, v) for p, c, v in got] == [
        (p, c, 0) for p, c in expected.items()
    ]
    assert list(target.iterdir()) == []


def test_lock_hold_shapes_waits(tmp_path: Path) -> None:
    """Whether the two ranks take turns or one takes the lock 10 times first, the
    waits are a third to a half of the time in ops, and some op waits through
    most of the other rank's hold. The floor is a quarter, since a rank that
    starts its phase late while the other takes the lock 10 times first waits
    less than the whole 500 ms."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    sets = ["duration_s=null", "ops_per_rank=10", "hold_ms=50"]
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "2", "--", sys.executable, "-m", "prism_bench", "run"]
        + ["coord.lock", "--target", str(target), "--out", str(out)]
        + [arg for s in sets for arg in ("--set", s)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    got = json.loads(path.read_text())["phases"][0]["hazards"]["lock_wait"]
    assert (got["contenders"], got["acquisitions"]) == (2, 20)
    assert got["hold_p50_ns"] >= 50 * 10**6
    assert got["wait_max_ns"] >= 40 * 10**6
    assert 0.25 <= got["wait_share"] <= 0.55


@pytest.mark.parametrize(
    ("scenario", "sets", "block", "expected"),
    [
        pytest.param(
            "coord.append",
            ["records_per_rank=40"],
            "append",
            {"writers": 4, "appended": 80},
            id="append",
        ),
        pytest.param(
            "coord.lock",
            ["duration_s=null", "ops_per_rank=40", "hold_ms=1"],
            "lock_wait",
            {"contenders": 4, "acquisitions": 80},
            id="lock",
        ),
    ],
)
def test_procs_work_in_the_rank_window(
    tmp_path: Path, scenario: str, sets: list[str], block: str, expected: dict[str, int]
) -> None:
    """Each of 2 ranks forks 2 processes, which make the rank's 40 ops in its
    window, and none is left when the launcher returns."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "2", "--", sys.executable, "-m", "prism_bench", "run"]
        + [scenario, "--target", str(target), "--out", str(out)]
        + [arg for s in [*sets, "procs_per_rank=2"] for arg in ("--set", s)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    [phase] = record["phases"]
    got = {k: phase["hazards"][block][k] for k in expected}
    assert (got, phase["ops"], [r["ops"] for r in phase["per_rank"]]) == (
        expected,
        80,
        [40, 40],
    )
    assert window_faults(record) == []
    left = [
        p
        for p in Path("/proc").iterdir()
        if p.name.isdigit() and str(target) in _cmdline(p)
    ]
    assert left == []


def test_visibility_pollers_poll_under_launch(tmp_path: Path) -> None:
    """The partner forks 4 pollers, which each poll all 10 rounds, and none is left
    when the launcher returns."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir()
    sets = ["pairing=same_node", "duration_s=null", "rounds=10", "pollers_per_rank=4"]
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "2", "--", sys.executable, "-m", "prism_bench", "run"]
        + ["coord.visibility", "--target", str(target), "--out", str(out)]
        + [arg for s in sets for arg in ("--set", s)],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    [phase] = record["phases"]
    [check] = record["semantics"]
    raw = json.loads(
        (out / f"{record['run_id']}-coord" / "r1-visibility.json").read_text()
    )
    assert (phase["ops"], [r["ops"] for r in phase["per_rank"]]) == (40, [0, 40])
    assert (check["checked"], check["violations"]) == (40, 0)
    assert (raw["pollers"], raw["polls"]) == (4, 40)
    assert phase["hazards"]["stale_read"]["pollers"] == 4
    left = [
        p
        for p in Path("/proc").iterdir()
        if p.name.isdigit() and str(target) in _cmdline(p)
    ]
    assert left == []


def _cmdline(proc: Path) -> str:
    try:
        return (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return ""


TESTS = Path(__file__).resolve().parents[1]
_HELD = (
    "fcntl_exclusion violated {} of {}, first rank {} took {{counter}} while rank {} "
    "held it"
)
_FAULT = (
    "lock faults: {}, first rank {} counter-0 op {}: pwrite of {{counter}} {}; {} ops "
    "checked"
)
_ALSO = "; rank {} also failed, io_error: "


@pytest.mark.parametrize(
    ("mode", "ops", "kind", "message", "check"),
    [
        pytest.param(
            "collide",
            3,
            "io_error",
            _FAULT.format("pwrite EIO 1", 0, 1, "raised EIO", "3 of 3")
            + _ALSO.format(1)
            + _FAULT.format("pwrite EIO 1", 1, 1, "raised EIO", "3 of 3"),
            (4, 0, {"pread RESIDUE": 2, "pwrite EIO": 2}),
            id="collide",
        ),
        pytest.param(
            "swap",
            3,
            "io_error",
            _FAULT.format("pwrite EIO 1", 0, 0, "raised EIO", "2 of 3")
            + _ALSO.format(1)
            + _FAULT.format("pwrite EIO 2", 1, 1, "raised EIO", "3 of 3"),
            (3, 0, {"pread RESIDUE": 3, "pwrite EIO": 3}),
            id="swap",
        ),
        pytest.param(
            "overlap",
            1,
            "verify_mismatch",
            _HELD.format(1, 2, 1, 0),
            (2, 1, {}),
            id="overlap",
        ),
        pytest.param(
            "hide",
            1,
            "verify_mismatch",
            _HELD.format(1, 2, 1, 0)
            + _ALSO.format(0)
            + _FAULT.format("pwrite SHORT_WRITE 1", 0, 0, "moved no bytes", "1 of 1"),
            (2, 1, {"pwrite SHORT_WRITE": 1}),
            id="hide",
        ),
        pytest.param(
            "seen_fail",
            1,
            "verify_mismatch",
            _HELD.format(1, 1, 1, 0)
            + _ALSO.format(1)
            + _FAULT.format("pwrite EIO 1", 1, 0, "raised EIO", "0 of 1"),
            (1, 1, {"pwrite EIO": 1}),
            id="seen-fail",
        ),
        pytest.param(
            "mixhide",
            2,
            "verify_mismatch",
            _HELD.format(2, 3, 0, 1)
            + _ALSO.format(0)
            + _FAULT.format("pwrite EIO 1", 0, 1, "raised EIO", "1 of 2"),
            (3, 2, {"pwrite EIO": 1}),
            id="mixhide",
        ),
        pytest.param(
            "mixhide_k",
            2,
            "verify_mismatch",
            _HELD.format(1, 2, 1, 0)
            + _ALSO.format(0)
            + _FAULT.format("pwrite EIO 1", 0, 1, "raised EIO", "1 of 2")
            + _ALSO.format(1)
            + _FAULT.format("pwrite EIO 1", 1, 0, "raised EIO", "2 of 2"),
            (2, 1, {"pread RESIDUE": 2, "pwrite EIO": 2}),
            id="mixhide-k",
        ),
        pytest.param(
            "paired",
            3,
            "io_error",
            _FAULT.format("pwrite EIO 2", 0, 1, "raised EIO", "3 of 3"),
            (4, 0, {"pread RESIDUE": 2, "pwrite EIO": 2}),
            id="paired-serialized",
        ),
        pytest.param(
            "paired_whole",
            3,
            "verify_mismatch",
            _HELD.format(1, 4, 0, 1)
            + _ALSO.format(0)
            + _FAULT.format("pwrite EIO 2", 0, 1, "raised EIO", "3 of 3"),
            (4, 1, {"pread RESIDUE": 2, "pwrite EIO": 2}),
            id="paired-whole-mark",
        ),
        pytest.param(
            "paired_cut",
            3,
            "verify_mismatch",
            _HELD.format(1, 4, 0, 1)
            + _ALSO.format(0)
            + _FAULT.format("pwrite EIO 2", 0, 1, "raised EIO", "3 of 3"),
            (4, 1, {"pread RESIDUE": 2, "pwrite EIO": 2}),
            id="paired-cut-mark",
        ),
        pytest.param(
            "hide_late",
            1,
            "io_error",
            _FAULT.format("pwrite SHORT_WRITE 1", 0, 0, "moved no bytes", "1 of 1"),
            (1, 0, {"pread RESIDUE": 1, "pwrite SHORT_WRITE": 1}),
            id="hide-late",
        ),
    ],
)
def test_lock_failed_clear_interleavings(
    tmp_path: Path,
    mode: str,
    ops: int,
    kind: str,
    message: str,
    check: tuple[int, int, dict[str, int]],
) -> None:
    """Two process ranks under `prism launch` run each mode of `support.lock_plant`
    on real files: `collide` and `swap` with real fcntl locks, and the others
    with fcntl calls that return without locking. `collide` gives the two equal
    values that failed clears leave no violation, only two unjudged finds, and
    `swap`, a mark cut over another mark that reads as a third, none either.
    Under `overlap`, `hide`, `seen_fail`, `mixhide`, and `mixhide_k` each overlap
    a rank saw stays a violation, whether a later clear works, moves no bytes,
    or the op that saw it fails. Under `hide_late` rank 0's mark is still in the slot when rank 0 reads
    it back, so the find of it is unjudged, as the thread-rank cases of
    tests/unit/test_coord.py say why. The `paired` modes are one control three
    ways: serialized under real fcntl locks, then with rank 0's op 2 reading the
    slot while rank 1's op 0 is in its mark, whole or cut after 4 bytes and then
    completed. Both overlaps count one violation of 4, with the two finds of
    what rank 0 kept unjudged, though the cut mark's first 4 bytes over what rank
    0's op 1 kept read as rank 1's mark of op 1."""
    target, out, gates = tmp_path / "target", tmp_path / "out", tmp_path / "gates"
    target.mkdir()
    gates.mkdir()
    rank = [sys.executable, "-m", "support.lock_plant", "run", "coord.lock"]
    rank += ["--target", str(target), "--out", str(out)]
    rank += ["--set", "duration_s=null", "--set", f"ops_per_rank={ops}"]
    path = os.pathsep.join([str(TESTS), os.environ.get("PYTHONPATH", "")])
    env = {**os.environ, "PYTHONPATH": path, "PRISM_LOCK_PLANT": f"{mode}:{gates}"}
    proc = subprocess.run(
        [*LAUNCH, "--ranks", "2", "--", *rank],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    [found] = out.glob("*.json")
    record = json.loads(found.read_text())
    counter = f"{target}/prism-{record['run_id']}/counter-0"
    [got] = record["semantics"]
    assert (proc.returncode, record["error"]) == (
        4,
        {
            "kind": kind,
            "message": message.format(counter=counter),
            "rank": 0,
            "capability": None,
        },
    ), proc.stderr
    assert (got["checked"], got["violations"], got["faults"]) == check
