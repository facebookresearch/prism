# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/control_judge.py` decides from a row's run with the shim and its run
without it whether a negative control works, under the row's expect `fail`,
`count:<minimum>:<ratio>` with an optional `+hazard` suffix, or `mismatch:<word>`,
names why when it does not, and prints the table that
tools/negative_controls.sh shows. It also reads the counters of the shim's knee
mode and judges from them and two agent_scaling sweeps whether the injected knee
shows."""

import json
import struct
from pathlib import Path
from typing import Any, Literal

import pytest
from control_judge import (
    Count,
    Hazard,
    KneeCounts,
    Mismatch,
    Run,
    judge_count,
    judge_knee,
    judge_row,
    main,
    parse_expect,
    parse_row,
    read_knee,
)
from support.records import make_phase, make_record

from prism_bench.errors import ErrorKind
from prism_bench.record import ErrorInfo, Property, SemanticsCheck
from prism_bench.summary import AgentScalingRow, FrontierKind, ScalingLevel


def record(
    violations: dict[Property, int], kind: ErrorKind | None = None
) -> dict[str, Any]:
    """A coord.lock record whose check of each property counts its violations of
    800, failed with `kind` when given."""
    checks = [
        SemanticsCheck(
            property=p, promised=True, checked=800, violations=v, example=None
        )
        for p, v in violations.items()
    ]
    error = None if kind is None else ErrorInfo(kind=kind, message="broken", rank=0)
    r = make_record(
        make_phase([(0, 10**9, 0, 1)]),
        scenario="coord.lock",
        status="ok" if kind is None else "failed",
        error=error,
        semantics=checks,
    )
    doc: dict[str, Any] = r.model_dump(mode="json", by_alias=True)
    return doc


BROKEN = Run(4, [record({"fcntl_exclusion": 540}, ErrorKind.VERIFY_MISMATCH)])
HELD = Run(0, [record({"fcntl_exclusion": 0})])


def test_control_works() -> None:
    assert judge_row("fcntl_exclusion", BROKEN, HELD) is None


@pytest.mark.parametrize(
    ("shim", "plain", "why"),
    [
        (
            Run(4, BROKEN.records * 2),
            HELD,
            "with the shim: 2 records, expected 1",
        ),
        (BROKEN, Run(0, []), "without the shim: 0 records, expected 1"),
        (
            Run(0, [record({"fcntl_exclusion": 0})]),
            HELD,
            "with the shim: exit 0, expected 4 with verify_mismatch",
        ),
        (
            Run(4, [record({"fcntl_exclusion": 0}, ErrorKind.SCENARIO_ERROR)]),
            HELD,
            "with the shim: exit 4 with scenario_error, expected 4 with verify_mismatch",
        ),
        (
            Run(
                4,
                [
                    record(
                        {
                            "fcntl_exclusion": 540,
                            "close_to_open": 0,
                            "atomic_replace": 2,
                        },
                        ErrorKind.VERIFY_MISMATCH,
                    )
                ],
            ),
            HELD,
            (
                "with the shim: violated atomic_replace and fcntl_exclusion, "
                "expected fcntl_exclusion only"
            ),
        ),
        (
            Run(4, [record({"fcntl_exclusion": 0}, ErrorKind.VERIFY_MISMATCH)]),
            HELD,
            "with the shim: violated none, expected fcntl_exclusion only",
        ),
        (
            BROKEN,
            Run(4, [record({"fcntl_exclusion": 3}, ErrorKind.VERIFY_MISMATCH)]),
            "without the shim: exit 4 with verify_mismatch, expected 0",
        ),
        (
            BROKEN,
            Run(0, [record({"fcntl_exclusion": 0, "inplace_atomic": 5})]),
            "without the shim: violated inplace_atomic, expected none",
        ),
    ],
)
def test_control_does_not_work(shim: Run, plain: Run, why: str) -> None:
    assert judge_row("fcntl_exclusion", shim, plain) == why


def test_parse_expect() -> None:
    assert parse_expect("fail") is None
    assert parse_expect("count:100:10") == Count(100, 10)
    assert parse_expect("count:1:0") == Count(1, 0)
    assert parse_expect("mismatch:missing") == Mismatch("missing")
    assert parse_expect("count:0:0+hazard:segments.dangling_lines:1:0") == Count(
        0, 0, Hazard("segments", "dangling_lines", 1, 0)
    )


@pytest.mark.parametrize(
    "token",
    [
        "count:100",
        "count:-1:0",
        "Fail",
        "mismatch:Missing",
        "hazard:segments.dangling_lines:1:0",
    ],
)
def test_parse_expect_rejects(token: str) -> None:
    with pytest.raises(ValueError) as err:
        parse_expect(token)
    assert str(err.value) == (
        f"expect must be fail, count:<minimum>:<ratio> or mismatch:<word>, got {token!r}"
    )


@pytest.mark.parametrize(
    "token",
    [
        "count:0:0+hazard:dangling_lines:1:0",
        "count:0:0+hazard:segments.dangling_lines=1",
        "fail+hazard:append.lost:3000:0",
        "mismatch:missing+hazard:a.b:1:0",
    ],
)
def test_parse_expect_rejects_a_suffix(token: str) -> None:
    with pytest.raises(ValueError) as err:
        parse_expect(token)
    assert str(err.value) == (
        "expect suffix must be +hazard:<block>.<field>:<minimum>:<ratio> after a "
        f"count, got {token!r}"
    )


def test_parse_row() -> None:
    assert parse_row("close_to_open", "fail") == ("close_to_open", None)
    assert parse_row("-", "mismatch:missing") == (None, Mismatch("missing"))
    assert parse_row("-", "count:0:0+hazard:segments.dangling_lines:1:0") == (
        None,
        Count(0, 0, Hazard("segments", "dangling_lines", 1, 0)),
    )


@pytest.mark.parametrize(
    ("prop", "token", "message"),
    [
        (
            "close_to_open",
            "mismatch:missing",
            (
                "mismatch:<word> judges no property, so the property must be -, got "
                "'close_to_open'"
            ),
        ),
        (
            "inplace_atomic",
            "count:0:10",
            "a property needs a count minimum above 0, got 'count:0:10'",
        ),
        *[
            (
                "-",
                token,
                (
                    "property - needs mismatch:<word> or count:0:0 with a +hazard "
                    f"suffix of minimum above 0, got {token!r}"
                ),
            )
            for token in [
                "fail",
                "count:0:0",
                "count:1:0+hazard:segments.dangling_lines:1:0",
                "count:0:1+hazard:segments.dangling_lines:1:0",
                "count:0:0+hazard:segments.dangling_lines:0:0",
                "count:0:0+hazard:segments.dangling_lines:0:3",
            ]
        ],
    ],
)
def test_parse_row_rejects(prop: str, token: str, message: str) -> None:
    with pytest.raises(ValueError) as err:
        parse_row(prop, token)
    assert str(err.value) == message


def counted(shim: int, plain: int, other: int = 0) -> tuple[Run, Run]:
    """The runs of a count row on inplace_atomic, with `shim` and `plain`
    violations of it and `other` of close_to_open with the shim."""
    return (
        Run(0, [record({"close_to_open": other, "inplace_atomic": shim})]),
        Run(0, [record({"close_to_open": 0, "inplace_atomic": plain})]),
    )


TORN, PLAIN = counted(150, 15)


def test_count_control_works() -> None:
    assert judge_count("inplace_atomic", Count(100, 10), TORN, PLAIN) is None


@pytest.mark.parametrize(
    ("shim", "plain", "why"),
    [
        (Run(0, TORN.records * 2), PLAIN, "with the shim: 2 records, expected 1"),
        (
            Run(4, [record({"inplace_atomic": 150}, ErrorKind.VERIFY_MISMATCH)]),
            PLAIN,
            "with the shim: exit 4 with verify_mismatch, expected 0",
        ),
        (
            *counted(150, 15, other=2),
            "with the shim: violated close_to_open, expected inplace_atomic only",
        ),
        (TORN, Run(0, []), "without the shim: 0 records, expected 1"),
        (
            TORN,
            Run(4, [record({"inplace_atomic": 15}, ErrorKind.SCENARIO_ERROR)]),
            "without the shim: exit 4 with scenario_error, expected 0",
        ),
        (
            TORN,
            Run(0, [record({"close_to_open": 1, "inplace_atomic": 15})]),
            "without the shim: violated close_to_open, expected inplace_atomic only",
        ),
        (
            *counted(99, 0),
            "with the shim: inplace_atomic 99, expected at least 100",
        ),
        (
            *counted(149, 15),
            (
                "with the shim: inplace_atomic 149, expected at least 10 x 15 = 150 "
                "without the shim"
            ),
        ),
    ],
)
def test_count_control_does_not_work(shim: Run, plain: Run, why: str) -> None:
    assert judge_count("inplace_atomic", Count(100, 10), shim, plain) == why


def eventlog(
    dangling: int, error: str | None = None, violations: int = 0
) -> dict[str, Any]:
    """A swarm.eventlog record whose phase `append` counts `dangling` dangling
    lines and whose phase `seal` records no hazards, with `violations` of
    close_to_open of 17, failed with kind verify_mismatch and the message `error`
    when given."""
    check = SemanticsCheck(
        property="close_to_open",
        promised=True,
        checked=17,
        violations=violations,
        example=None,
    )
    info = None
    if error is not None:
        info = ErrorInfo(kind=ErrorKind.VERIFY_MISMATCH, message=error, rank=0)
    r = make_record(
        make_phase([(0, 10**9, 0, 1)], name="append"),
        make_phase([(0, 10**9, 0, 1)], name="seal"),
        scenario="swarm.eventlog",
        status="ok" if error is None else "failed",
        error=info,
        semantics=[check],
    )
    doc: dict[str, Any] = r.model_dump(mode="json", by_alias=True)
    blocks = dict.fromkeys(["append", "lock_wait", "stale_read", "leftovers"])
    doc["phases"][0]["hazards"] = {**blocks, "segments": {"dangling_lines": dangling}}
    return doc


LOST = (
    "stream w000000: /t/prism-x/streams/w000000/000000.seg: record 2 is missing, "
    "record 3 follows record 1"
)
DROPPED = Run(4, [eventlog(0, LOST)])
SEALED = Run(0, [eventlog(0)])


def test_mismatch_control_works() -> None:
    assert judge_row(None, DROPPED, SEALED, "missing") is None


@pytest.mark.parametrize(
    ("shim", "why"),
    [
        (
            Run(4, [eventlog(0, LOST, violations=3)]),
            "with the shim: violated close_to_open, expected no property",
        ),
        (
            Run(4, [eventlog(0, "stream w000000: 000000.seg: record 2 is torn")]),
            'with the shim: verify_mismatch without "missing" in its message',
        ),
    ],
)
def test_mismatch_control_does_not_work(shim: Run, why: str) -> None:
    assert judge_row(None, shim, SEALED, "missing") == why


DANGLING = Count(0, 0, Hazard("segments", "dangling_lines", 1, 0))


def test_hazard_control_works() -> None:
    shim = Run(0, [eventlog(17)])
    assert judge_count(None, DANGLING, shim, SEALED) is None


@pytest.mark.parametrize(
    ("shim", "plain", "why"),
    [
        (
            Run(0, [eventlog(17)]),
            Run(0, [eventlog(2)]),
            "without the shim: hazards.segments.dangling_lines 2, expected 0",
        ),
        (
            SEALED,
            SEALED,
            "with the shim: hazards.segments.dangling_lines 0, expected at least 1",
        ),
        (
            Run(0, [eventlog(17, violations=1)]),
            SEALED,
            "with the shim: violated close_to_open, expected no property",
        ),
    ],
)
def test_hazard_control_does_not_work(shim: Run, plain: Run, why: str) -> None:
    assert judge_count(None, DANGLING, shim, plain) == why


def case(path: Path, run: Run) -> str:
    """Write `run` as tools/negative_controls.sh leaves a case dir."""
    (path / "out").mkdir(parents=True)
    (path / "code").write_text(f"{run.code}\n")
    for i, r in enumerate(run.records):
        (path / "out" / f"r{i}.json").write_text(json.dumps(r))
    return str(path)


def test_main_prints_the_table_and_names_each_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "lock",
        "fcntl_exclusion",
        "fail",
        "coord.lock --set duration_s=null",
        case(tmp_path / "a", BROKEN),
        case(tmp_path / "b", HELD),
        "lock",
        "flock_exclusion",
        "fail",
        "coord.lock --set lock_kind=flock",
        case(tmp_path / "c", Run(4, [])),
        case(tmp_path / "d", HELD),
        "drop",
        "-",
        "mismatch:missing",
        "swarm.eventlog --set consumers=1",
        case(tmp_path / "e", Run(4, [eventlog(0, "record 2 is torn")])),
        case(tmp_path / "f", SEALED),
    ]
    assert main(argv) == 1
    out, err = capsys.readouterr()
    assert out == (
        "fs_type ext4, source_digest None\n"
        "\n"
        "| mode | scenario | property | with the shim | without the shim |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| lock | coord.lock duration_s=null | fcntl_exclusion "
        "| exit 4, fcntl_exclusion 540 of 800 | exit 0, fcntl_exclusion 0 of 800 |\n"
        "| lock | coord.lock lock_kind=flock | flock_exclusion "
        "| exit 4, 0 records | exit 0, fcntl_exclusion 0 of 800 |\n"
        "| drop | swarm.eventlog consumers=1 | - "
        "| exit 4, close_to_open 0 of 17 | exit 0, close_to_open 0 of 17 |\n"
    )
    assert err == (
        "negative_controls.sh: the control lock coord.lock lock_kind=flock "
        "does not work: with the shim: 0 records, expected 1\n"
        "negative_controls.sh: the control drop swarm.eventlog consumers=1 "
        'does not work: with the shim: verify_mismatch without "missing" in its '
        "message\n"
    )


def test_main_exits_0_when_every_control_works(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "lock",
        "fcntl_exclusion",
        "fail",
        "coord.lock",
        case(tmp_path / "a", BROKEN),
        case(tmp_path / "b", HELD),
        "torn",
        "inplace_atomic",
        "count:100:10",
        "swarm.board --set publish=rewrite",
        case(tmp_path / "c", TORN),
        case(tmp_path / "d", PLAIN),
        "drop",
        "-",
        "mismatch:missing",
        "swarm.eventlog",
        case(tmp_path / "e", DROPPED),
        case(tmp_path / "f", SEALED),
        "manifest_first",
        "-",
        "count:0:0+hazard:segments.dangling_lines:1:0",
        "swarm.eventlog --set poll_interval_ms=10",
        case(tmp_path / "g", Run(0, [eventlog(17)])),
        case(tmp_path / "h", SEALED),
    ]
    assert main(argv) == 0
    assert capsys.readouterr().err == ""


def test_read_knee(tmp_path: Path) -> None:
    path = tmp_path / "knee"
    path.write_bytes(b"PRNCKNE1" + struct.pack("<qQQq", 0, 4120, 3311, 4))
    assert read_knee(path) == KneeCounts(inflight=0, calls=4120, delayed=3311, peak=4)
    path.write_bytes(b"XXXXXXXX" + bytes(32))
    with pytest.raises(ValueError) as err:
        read_knee(path)
    assert str(err.value) == "not a knee counter file: magic b'XXXXXXXX'"


Verdict = Literal["pass", "fail", "mixed", "hollow"]


def sweep(
    kind: FrontierKind,
    text: str,
    verdicts: list[Verdict],
    first_slow: int | None = None,
    last_good: int | None = None,
    nonmonotonic: bool = False,
) -> dict[str, Any]:
    """An agents row of agent_scaling, as `prism report --json` prints it, that
    states `kind` as `text` and whose levels 1, 2, 4, and 8 have `verdicts`,
    each with 3 counted repeats."""
    levels = [
        ScalingLevel(
            level=n,
            verdict=v,
            repeats=3,
            ok_repeats=3,
            efficiency=None,
            p99_ratio=None,
            slowest_ratio=None,
        )
        for n, v in zip([1, 2, 4, 8], verdicts, strict=True)
    ]
    row = AgentScalingRow(
        levels=levels,
        last_good=last_good,
        first_slow=first_slow,
        mixed=[],
        nonmonotonic=nonmonotonic,
        reference_spread=1.1,
        frontier_kind=kind,
        text=text,
        scope=None,
        stop_confound=None,
        scenario="agent.session",
        target_label="ext4",
        run_name=None,
        sweep="agents",
    )
    doc: dict[str, Any] = row.model_dump(mode="json")
    return doc


KNEE_SWEEP = sweep(
    "between", "between 2 and 4 agents/node", ["pass", "pass", "fail", "fail"], 4, 2
)
PLAIN_SWEEP = sweep(
    "at least",
    "at least 8 agents/node (highest level tested; 16 not run)",
    ["pass", "pass", "pass", "pass"],
    last_good=8,
)
COUNTS = {
    1: [KneeCounts(0, 9000, 0, 1)] * 3,
    2: [KneeCounts(0, 18000, 0, 2)] * 3,
    4: [KneeCounts(0, 3000, 2950, 4)] * 3,
    8: [KneeCounts(0, 6000, 5990, 8)] * 3,
}


def test_judge_knee_works() -> None:
    assert judge_knee(2, KNEE_SWEEP, PLAIN_SWEEP, COUNTS) == (
        "works",
        "the knee shows: first_slow 4 with the shim, last_good 8 without it",
    )


@pytest.mark.parametrize("arm", ["knee", "plain"])
def test_judge_knee_needs_both_sweeps(arm: str) -> None:
    knee, plain = (None, PLAIN_SWEEP) if arm == "knee" else (KNEE_SWEEP, None)
    assert judge_knee(2, knee, plain, COUNTS) == (
        "inconclusive",
        f"the {arm} arm gave no agents sweep",
    )


@pytest.mark.parametrize(
    ("arm", "kind", "text"),
    [
        ("knee", "no reference", "no reference: fewer than 3 ok repeats at level 1"),
        ("plain", "noisy reference", "noisy reference"),
        ("plain", "confounded at 1", "confounded at 1: allocation unproved: no cgroup"),
    ],
)
def test_judge_knee_needs_a_frontier(arm: str, kind: FrontierKind, text: str) -> None:
    row = sweep(kind, text, ["pass", "pass", "pass", "pass"])
    knee, plain = (row, PLAIN_SWEEP) if arm == "knee" else (KNEE_SWEEP, row)
    assert judge_knee(2, knee, plain, COUNTS) == (
        "inconclusive",
        f"the {arm} arm reads {text}",
    )


def test_judge_knee_delay_at_or_below_k() -> None:
    counts = {**COUNTS, 2: [KneeCounts(0, 18000, 4, 2)] * 3}
    assert judge_knee(2, KNEE_SWEEP, PLAIN_SWEEP, counts) == (
        "does_not_work",
        "the shim delayed 12 calls at 2 agents/node, at or below K 2",
    )


def test_judge_knee_no_delay_above_k() -> None:
    counts = {
        **COUNTS,
        4: [KneeCounts(0, 3000, 2950, 4)] * 2 + [KneeCounts(0, 9, 0, 2)],
    }
    assert judge_knee(2, KNEE_SWEEP, PLAIN_SWEEP, counts) == (
        "does_not_work",
        "a job at 4 agents/node, above K 2, delayed no call",
    )


UNPROVED = "allocation stability unproved"


def test_judge_knee_plain_stops_below_expected() -> None:
    """A level 8 that passes without the shim does not count when the rule's scan
    stops at a mixed level 4 before it."""
    text = "last good 2; mixed at 4"
    plain = sweep("last good", text, ["pass", "pass", "mixed", "pass"], None, 2)
    assert judge_knee(2, KNEE_SWEEP, plain, COUNTS) == (
        "inconclusive",
        (
            f"without the shim the rule reads {text}, so the bed's own limit "
            "hides the knee; use a host with more free CPUs"
        ),
    )


@pytest.mark.parametrize(("level", "last_good"), [(2, 1), (4, 2)])
def test_judge_knee_plain_confounded_level(level: int, last_good: int) -> None:
    """A confounded level up to 4 stops the rule's scan without the shim even when
    every level passes, so the judgment names the confound, not the bed's limit."""
    plain = sweep(
        "unknown beyond",
        f"unknown beyond {last_good}; confounded at {level}: {UNPROVED}",
        ["pass"] * 4,
        None,
        last_good,
    )
    next(lvl for lvl in plain["levels"] if lvl["level"] == level)["confound"] = UNPROVED
    assert judge_knee(2, KNEE_SWEEP, plain, COUNTS) == (
        "inconclusive",
        f"the plain arm's level {level} is confounded: {UNPROVED}",
    )


def test_judge_knee_plain_hollow_level() -> None:
    """A hollow level up to 4 stops the rule's scan without the shim, so the
    judgment names the hollow level, not the bed's limit."""
    plain = sweep(
        "unknown beyond",
        "unknown beyond 1",
        ["pass", "hollow", "pass", "pass"],
        None,
        1,
    )
    plain["levels"][1]["ok_repeats"] = 2
    assert judge_knee(2, KNEE_SWEEP, plain, COUNTS) == (
        "inconclusive",
        "the plain arm's level 2 is hollow: 2 of 3 repeats count",
    )


def test_judge_knee_hollow_level() -> None:
    knee = sweep(
        "unknown beyond",
        "unknown beyond 2",
        ["pass", "pass", "hollow", "fail"],
        None,
        2,
    )
    knee["levels"][2]["ok_repeats"] = 2
    assert judge_knee(2, knee, PLAIN_SWEEP, COUNTS) == (
        "inconclusive",
        "the knee arm's level 4 is hollow: 2 of 3 repeats count",
    )


def test_judge_knee_hollow_level_beside_a_bed_limit() -> None:
    """A hollow level up to 4 with the shim is named even when the bed's own limit
    stops the rule's scan without the shim."""
    knee = sweep(
        "unknown beyond",
        "unknown beyond 1",
        ["pass", "hollow", "fail", "fail"],
        None,
        1,
    )
    knee["levels"][1]["ok_repeats"] = 2
    plain = sweep(
        "last good",
        "last good 2; mixed at 4",
        ["pass", "pass", "mixed", "pass"],
        None,
        2,
    )
    assert judge_knee(2, knee, plain, COUNTS) == (
        "inconclusive",
        "the knee arm's level 2 is hollow: 2 of 3 repeats count",
    )


def test_judge_knee_confounded_level() -> None:
    knee = sweep(
        "unknown beyond",
        f"unknown beyond 1; confounded at 2: {UNPROVED}",
        ["pass"] * 4,
        None,
        1,
    )
    knee["levels"][1]["confound"] = UNPROVED
    assert judge_knee(2, knee, PLAIN_SWEEP, COUNTS) == (
        "inconclusive",
        f"the knee arm's level 2 is confounded: {UNPROVED}",
    )


def test_judge_knee_noise_below_k() -> None:
    knee = sweep(
        "last good",
        "last good 1; mixed at 2; slow at 4",
        ["pass", "mixed", "fail", "fail"],
        4,
        1,
    )
    assert judge_knee(2, knee, PLAIN_SWEEP, COUNTS) == (
        "inconclusive",
        "the knee arm's level 2 is mixed with no delayed call, so noise moved it",
    )


def test_judge_knee_found_too_late() -> None:
    knee = sweep(
        "between", "between 4 and 8 agents/node", ["pass", "pass", "pass", "fail"], 8, 4
    )
    assert judge_knee(2, knee, PLAIN_SWEEP, COUNTS) == (
        "does_not_work",
        "the knee arm reads between 4 and 8 agents/node, expected first_slow 4",
    )


def test_judge_knee_nonmonotonic() -> None:
    text = "nonmonotonic: fails at 4, passes at 8; no boundary stated"
    knee = sweep(
        "nonmonotonic", text, ["pass", "pass", "fail", "pass"], 4, 2, nonmonotonic=True
    )
    assert judge_knee(2, knee, PLAIN_SWEEP, COUNTS) == (
        "does_not_work",
        f"the knee arm reads {text}, expected first_slow 4",
    )
