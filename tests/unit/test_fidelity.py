# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Known answers for the fidelity judge: the op-mix distance, call-time rows over 12
rounds, storage rows at their thresholds, op-mix and control rows, the document
verdict, the `prism.fidelity/v1` document's JSON, and its rows in words."""

import json
from fractions import Fraction
from pathlib import Path

import pytest
from fidelity.judge import (
    ClassRow,
    ControlRow,
    FidelityDocument,
    Harness,
    RoundStat,
    StorageRow,
    TvdRow,
    aa_tvd,
    class_row,
    control_row,
    document_verdict,
    round_stat_counts,
    round_stat_exact,
    storage_row,
    text_rows,
    tvd,
    tvd_row,
)
from pydantic import ValidationError

from prism_bench.record import ToolIdentity
from prism_bench.stats import bucket_bounds

GOLDEN = Path(__file__).parents[1] / "golden" / "record_v1_ok.json"


@pytest.mark.parametrize(
    ("p", "q", "want"),
    [
        (
            {"GETATTR": 50, "LOOKUP": 30, "READ": 20},
            {"GETATTR": 40, "LOOKUP": 30, "READDIRPLUS": 30},
            Fraction(3, 10),
        ),
        ({"A": 3, "B": 1}, {"A": 1, "B": 1}, Fraction(1, 4)),
        ({"A": 7, "B": 3}, {"A": 7, "B": 3}, Fraction(0)),
        ({"A": 1}, {"B": 5}, Fraction(1)),
    ],
    ids=["known", "unequal-totals", "identical", "disjoint"],
)
def test_tvd(p: dict[str, int], q: dict[str, int], want: Fraction) -> None:
    assert tvd(p, q) == want


def test_tvd_empty_side_raises() -> None:
    with pytest.raises(
        ValueError, match="^tvd needs calls on both sides, got 0 and 1$"
    ):
        tvd({}, {"A": 1})


def ms(*values: float) -> list[RoundStat]:
    """One round per value: 3 calls whose median is that many ms."""
    return [RoundStat(3, round(v * 1_000_000)) for v in values]


PRISM = ms(41.2, 40.8, 42.0, 39.9, 41.5, 43.0, 40.1, 41.9, 42.4, 40.5, 41.0, 42.8)
HARNESS = ms(40.0, 40.5, 40.9, 40.2, 40.0, 41.1, 39.8, 40.6, 41.3, 40.4, 40.2, 41.0)
POOLED = (RoundStat(36, 41_200_000), RoundStat(36, 40_400_000))


def test_class_row_pass() -> None:
    row = class_row(PRISM, HARNESS, *POOLED)
    assert row == ClassRow.model_validate(
        {
            "verdict": "pass",
            "reason": None,
            "rounds_ok": 12,
            "ratios": [
                Fraction(103, 100),
                Fraction(136, 135),
                Fraction(420, 409),
                Fraction(133, 134),
                Fraction(83, 80),
                Fraction(430, 411),
                Fraction(401, 398),
                Fraction(419, 406),
                Fraction(424, 413),
                Fraction(405, 404),
                Fraction(205, 201),
                Fraction(428, 410),
            ],
            "median_ratio": Fraction(173438, 168917),
            "interval": (Fraction(136, 135), Fraction(83, 80)),
            "pooled_ratio": Fraction(103, 101),
            "prism_n": 36,
            "harness_n": 36,
            "prism_p50_ns": 41_200_000,
            "harness_p50_ns": 40_400_000,
        }
    )


@pytest.mark.parametrize(
    ("prism", "harness", "median", "interval", "verdict"),
    [
        (
            ms(53.56, 53.04, 54.6, 51.87, 53.95, 55.9, 52.13, 54.47, 55.12, 52.65)
            + ms(53.3, 55.64),
            HARNESS,
            Fraction(1127347, 844585),
            (Fraction(884, 675), Fraction(1079, 800)),
            "out_of_band",
        ),
        (
            ms(95, 100, 102, 108, 110, 112, 114, 116, 120, 125, 130, 140),
            ms(*[100] * 12),
            Fraction(113, 100),
            (Fraction(51, 50), Fraction(5, 4)),
            "inconclusive",
        ),
    ],
    ids=["out-of-band", "inconclusive"],
)
def test_class_row_outside_the_band(
    prism: list[RoundStat],
    harness: list[RoundStat],
    median: Fraction,
    interval: tuple[Fraction, Fraction],
    verdict: str,
) -> None:
    row = class_row(prism, harness, *POOLED)
    assert (row.median_ratio, row.interval, row.verdict, row.reason) == (
        median,
        interval,
        verdict,
        None,
    )


SHORT = [*PRISM[:7], RoundStat(2, 40_100_000), *PRISM[8:]]
SHORT_POOLED = (RoundStat(35, 41_200_000), RoundStat(36, 40_400_000))


def test_class_row_too_few() -> None:
    row = class_row(SHORT, HARNESS, *SHORT_POOLED)
    assert (row.verdict, row.reason, row.rounds_ok) == (
        "too_few",
        "only 11 of 12 rounds had 3 or more calls on both sides",
        11,
    )
    assert (row.ratios, row.median_ratio, row.interval) == ([], None, None)
    assert (row.pooled_ratio, row.prism_n) == (Fraction(103, 101), 35)


def test_class_row_needs_3_calls_on_each_side() -> None:
    harness = list(HARNESS)
    harness[0] = RoundStat(2, 40_000_000)
    row = class_row(PRISM, harness, *POOLED)
    assert (row.verdict, row.rounds_ok) == ("too_few", 11)


def test_class_row_pooled_ratio_needs_two_calls() -> None:
    row = class_row(PRISM, HARNESS, POOLED[0], RoundStat(1, None))
    assert (row.pooled_ratio, row.harness_n, row.harness_p50_ns) == (None, 1, None)


def test_round_stat_exact_takes_the_lower_median() -> None:
    assert round_stat_exact([5, 1, 3, 2]) == RoundStat(4, 2)
    assert round_stat_exact([7]) == RoundStat(1, None)


def test_round_stat_counts_midpoint() -> None:
    # From 2**25 ns to 2**26 ns the scheme's buckets are 2**20 ns wide: bucket 679
    # holds 39 * 2**20 = 40,894,464 to 41,943,039 ns, so 41.2 ms, and bucket 678
    # 39,845,888 to 40,894,463 ns, so 40.0 ms.
    assert round_stat_counts({679: 3}) == RoundStat(3, 41_418_751)
    assert round_stat_counts({678: 3}) == RoundStat(3, 40_370_175)
    assert round_stat_counts({5: 1, 63: 1, 679: 1}) == RoundStat(3, 63)
    assert round_stat_counts({679: 1}) == RoundStat(1, None)


def test_round_stat_counts_midpoint_is_within_1_64_of_its_bucket() -> None:
    for bucket in range(64, 1200):
        lo, hi = bucket_bounds(bucket)
        mid = round_stat_counts({bucket: 2}).p50_ns
        assert mid is not None
        assert abs(Fraction(mid, lo) - 1) <= Fraction(1, 64)
        assert abs(Fraction(mid, hi) - 1) <= Fraction(1, 64)


def ms_calls(n: int, value: float) -> RoundStat:
    return RoundStat(n, round(value * 1_000_000))


@pytest.mark.parametrize(
    (
        "prism_shared",
        "harness_shared",
        "harness_local_n",
        "prism_ns",
        "harness_ns",
        "gap",
        "issue",
    ),
    [
        (30.0, 26.0, 40, 20_000_000, 16_000_000, Fraction(1, 4), False),
        (30.0, 25.9, 40, 20_000_000, 15_900_000, Fraction(41, 159), True),
        (21.9, 26.0, 40, 11_900_000, 16_000_000, Fraction(41, 160), True),
        (30.0, 25.9, 30, 20_000_000, 15_900_000, Fraction(41, 159), True),
    ],
    ids=["at-threshold", "above-threshold", "prism-faster", "thirty-calls"],
)
def test_storage_row_gap(
    prism_shared: float,
    harness_shared: float,
    harness_local_n: int,
    prism_ns: int,
    harness_ns: int,
    gap: Fraction,
    issue: bool,
) -> None:
    row = storage_row(
        ms_calls(40, prism_shared),
        ms_calls(40, 10.0),
        ms_calls(40, harness_shared),
        ms_calls(harness_local_n, 10.0),
    )
    assert row == StorageRow(
        prism_ns=prism_ns,
        harness_ns=harness_ns,
        gap=gap,
        issue=issue,
        reason=None,
    )


def test_storage_row_floor() -> None:
    row = storage_row(
        ms_calls(40, 1.0),
        ms_calls(40, 0.5),
        ms_calls(40, 0.85),
        ms_calls(40, 0.5),
    )
    assert (row.prism_ns, row.harness_ns, row.gap, row.issue) == (
        500_000,
        350_000,
        Fraction(3, 7),
        False,
    )


def test_storage_row_few_calls() -> None:
    row = storage_row(
        ms_calls(40, 30.0),
        ms_calls(40, 10.0),
        ms_calls(40, 25.9),
        ms_calls(29, 10.0),
    )
    assert (row.gap, row.issue, row.reason) == (
        None,
        False,
        "harness local holds 29 calls, fewer than 30",
    )


def test_storage_row_nonpositive() -> None:
    row = storage_row(
        ms_calls(40, 30.0),
        ms_calls(40, 10.0),
        ms_calls(40, 10.0),
        ms_calls(40, 10.0),
    )
    assert (row.harness_ns, row.gap, row.issue, row.reason) == (
        0,
        None,
        False,
        "harness storage time 0.000 ms is not above 0",
    )


AT_BAND = ([{"A": 200}] * 12, [{"A": 170, "B": 30}] * 12)


@pytest.mark.parametrize(
    ("prism", "harness", "aa", "verdict", "reason", "median"),
    [
        (*AT_BAND, Fraction(1, 20), "pass", None, Fraction(3, 20)),
        (*AT_BAND, Fraction(3, 40), "pass", None, Fraction(3, 20)),
        (
            [{"A": 20000}] * 12,
            [{"A": 16999, "B": 3001}] * 12,
            Fraction(1, 20),
            "out_of_band",
            None,
            Fraction(3001, 20000),
        ),
        (
            *AT_BAND,
            Fraction(2, 25),
            "inconclusive",
            "A/A distance 0.080 above 0.075",
            Fraction(3, 20),
        ),
        (
            [{"A": 199}] + AT_BAND[0][1:],
            AT_BAND[1],
            Fraction(1, 20),
            "too_few",
            "run 0 has 199 prism calls, fewer than 200",
            None,
        ),
        (
            AT_BAND[0],
            AT_BAND[1][:11] + [{"A": 199}],
            Fraction(1, 20),
            "too_few",
            "run 11 has 199 harness calls, fewer than 200",
            None,
        ),
        (
            AT_BAND[0][:11] + [{"A": 10}],
            AT_BAND[1][:3] + [{"A": 150}] + AT_BAND[1][4:],
            Fraction(1, 20),
            "too_few",
            "run 3 has 150 harness calls, fewer than 200",
            None,
        ),
    ],
    ids=[
        "pass",
        "aa-at-limit",
        "out-of-band",
        "inconclusive",
        "too-few-prism",
        "too-few-harness",
        "first-short-run",
    ],
)
def test_tvd_row_verdicts(
    prism: list[dict[str, int]],
    harness: list[dict[str, int]],
    aa: Fraction,
    verdict: str,
    reason: str | None,
    median: Fraction | None,
) -> None:
    row = tvd_row(prism, harness, aa)
    assert (row.verdict, row.reason, row.tvd, row.aa_tvd) == (
        verdict,
        reason,
        median,
        aa,
    )
    assert len(row.tvds) == (12 if median is not None else 0)


def test_tvd_row_pools_ops_over_runs() -> None:
    row = tvd_row([{"B": 300}, {"A": 200}], [{"A": 250}, {"A": 250}], Fraction(0))
    assert (row.prism_ops, row.harness_ops) == ({"A": 200, "B": 300}, {"A": 500})
    assert row.tvds == [Fraction(1), Fraction(0)]
    assert row.tvd == Fraction(1, 2)


def test_aa_tvd_median_of_consecutive() -> None:
    runs = [{"A": 1, "B": 1}, {"A": 3, "B": 1}] * 6
    assert aa_tvd(runs) == Fraction(1, 4)
    assert aa_tvd([{"A": 1}, {"B": 1}, {"B": 1}, {"B": 1}]) == Fraction(0)


HARNESS_OPS = {"GETATTR": 30, "READDIRPLUS": 40, "READ": 30}


def test_control_row() -> None:
    session = {"GETATTR": 70, "OPEN": 20, "WRITE": 10}
    assert control_row(session, HARNESS_OPS, "r1") == ControlRow(
        run_id="r1",
        verdict="fails_as_expected",
        reason=None,
        tvd=Fraction(7, 10),
        session_ops={"GETATTR": 70, "OPEN": 20, "WRITE": 10},
    )
    same = control_row(HARNESS_OPS, HARNESS_OPS, "r2")
    assert (same.tvd, same.verdict, same.reason) == (
        Fraction(0),
        "did_not_fail",
        (
            "the op-mix check did not fail agent.session, so it cannot tell "
            "workloads apart here"
        ),
    )
    at_band = control_row({"A": 85, "B": 15}, {"A": 100}, "r3")
    assert (at_band.tvd, at_band.verdict) == (Fraction(3, 20), "did_not_fail")


ALL_PASS = class_row(PRISM, HARNESS, *POOLED)
TOO_FEW = class_row(SHORT, HARNESS, *SHORT_POOLED)
MIX_PASS = tvd_row(*AT_BAND, Fraction(1, 20))
FAILS = control_row({"A": 1}, {"B": 1}, "r1")
DID_NOT_FAIL = control_row({"A": 1}, {"A": 1}, "r2")


@pytest.mark.parametrize(
    ("calls", "op_mix", "control", "verdict"),
    [
        (ALL_PASS, MIX_PASS, FAILS, "pass"),
        (ALL_PASS, MIX_PASS, DID_NOT_FAIL, "inconclusive"),
        (ALL_PASS, MIX_PASS, None, "pass"),
        (ALL_PASS, None, None, "pass"),
        (TOO_FEW, MIX_PASS, None, "inconclusive"),
        (
            ALL_PASS,
            MIX_PASS.model_copy(update={"verdict": "out_of_band"}),
            DID_NOT_FAIL,
            "out_of_band",
        ),
        (
            ALL_PASS,
            MIX_PASS.model_copy(update={"verdict": "too_few"}),
            None,
            "inconclusive",
        ),
    ],
    ids=[
        "control-fails",
        "control-did-not-fail",
        "no-control",
        "no-op-mix",
        "calls-too-few",
        "worst-wins",
        "op-mix-too-few",
    ],
)
def test_document_verdict(
    calls: ClassRow,
    op_mix: TvdRow | None,
    control: ControlRow | None,
    verdict: str,
) -> None:
    assert document_verdict(calls, op_mix, control) == verdict


def test_document_requires_schema() -> None:
    with pytest.raises(ValidationError) as caught:
        FidelityDocument.model_validate_json(GOLDEN.read_text())
    first = caught.value.errors()[0]
    assert (first["loc"], first["msg"]) == (("schema",), "Field required")


def test_schema_const() -> None:
    schema = FidelityDocument.model_json_schema()
    assert schema["properties"]["schema"]["const"] == "prism.fidelity/v1"


def test_document_json() -> None:
    doc = FidelityDocument(
        schema="prism.fidelity/v1",
        scenario="agent.tools",
        scenario_version=1,
        source_digest="3f1c9a20b7d4",
        params={"agents_per_rank": 16, "duration_s": 30},
        mode="compare",
        harness=Harness(
            name="mini-swe-agent",
            version="2.4.6",
            interpreter=ToolIdentity(name="python", version="Python 3.12.3"),
        ),
        tools_digest="01ed0d7e8dd04a61",
        run_ids=["r0"],
        n_agents=16,
        duration_s=30,
        fs_type="nfs4",
        local_fs_type=None,
        calls=TOO_FEW,
        storage=None,
        op_mix=MIX_PASS,
        control=FAILS,
        verdict="pass",
    )
    text = doc.model_dump_json()
    assert json.loads(text) == {
        "schema": "prism.fidelity/v1",
        "scenario": "agent.tools",
        "scenario_version": 1,
        "source_digest": "3f1c9a20b7d4",
        "params": {"agents_per_rank": 16, "duration_s": 30},
        "mode": "compare",
        "harness": {
            "name": "mini-swe-agent",
            "version": "2.4.6",
            "interpreter": {
                "name": "python",
                "path": None,
                "real": None,
                "version": "Python 3.12.3",
                "sha256": None,
                "fs_type": None,
                "error": None,
            },
        },
        "tools_digest": "01ed0d7e8dd04a61",
        "run_ids": ["r0"],
        "n_agents": 16,
        "duration_s": 30,
        "fs_type": "nfs4",
        "local_fs_type": None,
        "calls": {
            "verdict": "too_few",
            "reason": "only 11 of 12 rounds had 3 or more calls on both sides",
            "rounds_ok": 11,
            "ratios": [],
            "median_ratio": None,
            "interval": None,
            "pooled_ratio": 103 / 101,
            "prism_n": 35,
            "harness_n": 36,
            "prism_p50_ns": 41_200_000,
            "harness_p50_ns": 40_400_000,
        },
        "storage": None,
        "op_mix": {
            "verdict": "pass",
            "reason": None,
            "tvd": 0.15,
            "tvds": [0.15] * 12,
            "aa_tvd": 0.05,
            "prism_ops": {"A": 2400},
            "harness_ops": {"A": 2040, "B": 360},
        },
        "control": {
            "run_id": "r1",
            "verdict": "fails_as_expected",
            "reason": None,
            "tvd": 1.0,
            "session_ops": {"A": 1},
        },
        "verdict": "pass",
    }
    assert FidelityDocument.model_validate_json(text).model_dump_json() == text


def words_doc(
    calls: ClassRow,
    storage: StorageRow | None = None,
    op_mix: TvdRow | None = None,
    control: ControlRow | None = None,
) -> FidelityDocument:
    """A compare document of agent.tools against mini-swe-agent 2.4.6 at 16
    agents/node on nfs4 with the given rows."""
    return FidelityDocument(
        schema="prism.fidelity/v1",
        scenario="agent.tools",
        scenario_version=1,
        source_digest="3f1c9a20b7d4",
        params={},
        mode="compare",
        harness=Harness(
            name="mini-swe-agent",
            version="2.4.6",
            interpreter=ToolIdentity(name="python", version="Python 3.12.3"),
        ),
        tools_digest="01ed0d7e8dd04a61",
        run_ids=[],
        n_agents=16,
        duration_s=30,
        fs_type="nfs4",
        local_fs_type=None if storage is None else "xfs",
        calls=calls,
        storage=storage,
        op_mix=op_mix,
        control=control,
        verdict=document_verdict(calls, op_mix, control),
    )


def ratio(prism_p50: list[int]) -> ClassRow:
    """The call-time row whose 12 rounds hold 100 calls a side, PRISM's medians
    `prism_p50` in ns against the harness's 1000, pooled 1025 against 1000."""
    rounds = [RoundStat(100, p) for p in prism_p50]
    harness = [RoundStat(100, 1000)] * 12
    return class_row(rounds, harness, RoundStat(1200, 1025), RoundStat(1200, 1000))


JUDGED = ratio([1030, 1007, 1027, 993, 1037, 1046, 1008, 1032, 1027, 1003, 1020, 1044])
FEW = class_row(
    [RoundStat(5, 2000)] * 9 + [RoundStat(2, 2100)] * 3,
    [RoundStat(5, 2000)] * 12,
    RoundStat(51, 2000),
    RoundStat(60, 2000),
)


def storage(harness_shared_ns: int) -> StorageRow:
    """The storage row of 30 calls per side and target, PRISM's 24.2 ms on the
    target and 10 ms on the pair, the harness's `harness_shared_ns` and 10 ms."""
    return storage_row(
        RoundStat(30, 24_200_000),
        RoundStat(30, 10_000_000),
        RoundStat(30, harness_shared_ns),
        RoundStat(30, 10_000_000),
    )


MIX_HARNESS = [{"GETATTR": 140, "LOOKUP": 60}, {"GETATTR": 142, "LOOKUP": 58}] * 6
JUDGED_RESULT = (
    "PRISM/mini-swe-agent 1.027, interval 1.007 to 1.037, band 0.9 to 1.1 (provisional)"
)


def test_text_rows() -> None:
    """Each row in words, in the order call times, storage, op mix, control:
    numbers for a judged row, the reason for one without them, and a storage
    row's `issue` or `no_issue` by the recalibration rule."""
    mix = tvd_row(
        [{"GETATTR": 150, "LOOKUP": 50}] * 12, MIX_HARNESS, aa_tvd(MIX_HARNESS)
    )
    busy = words_doc(JUDGED, storage(20_100_000), mix)
    assert text_rows(busy, "mini-swe-agent") == [
        ("ratio", "pass", JUDGED_RESULT),
        (
            "storage",
            "issue",
            "PRISM +14.200 ms vs mini-swe-agent +10.100 ms per call, gap 41%",
        ),
        ("op_mix", "pass", "distance 0.045, A/A 0.010, band 0.15 (provisional)"),
    ]
    close = words_doc(JUDGED, storage(24_000_000))
    assert text_rows(close, "mini-swe-agent")[1] == (
        "storage",
        "no_issue",
        "PRISM +14.200 ms vs mini-swe-agent +14.000 ms per call, gap 1%",
    )
    short = tvd_row([{"GETATTR": 100}] * 12, [{"GETATTR": 300}] * 12, Fraction(0))
    same = control_row(
        {"GETATTR": 561, "LOOKUP": 439}, {"GETATTR": 683, "LOOKUP": 317}, "r1"
    )
    solo = words_doc(FEW, None, short, same)
    assert text_rows(solo, "mini-swe-agent") == [
        ("ratio", "too_few", "only 9 of 12 rounds had 3 or more calls on both sides"),
        ("op_mix", "too_few", "run 0 has 100 prism calls, fewer than 200"),
        ("control", "did_not_fail", "distance 0.122, must be above 0.15"),
    ]


def test_text_rows_round_a_half_percent_gap_away_from_zero() -> None:
    """PRISM's storage time is 14.2 ms and the harness's 40 ms, a gap of exactly
    64.5%, which reads `65%`."""
    assert text_rows(words_doc(JUDGED, storage(50_000_000)), "mini-swe-agent")[1] == (
        "storage",
        "issue",
        "PRISM +14.200 ms vs mini-swe-agent +40.000 ms per call, gap 65%",
    )


def test_text_rows_call_times_without_interval() -> None:
    """A call-time row with a median but no interval gives its reason, not its
    ratios."""
    data = JUDGED.model_dump(mode="json") | {"interval": None, "reason": "no interval"}
    calls = ClassRow.model_validate(data)
    assert text_rows(words_doc(calls), "mini-swe-agent") == [
        ("ratio", "pass", "no interval")
    ]


def test_text_rows_storage_without_gap() -> None:
    """A storage row with no gap reads `not_judged` and gives its reason."""
    flat = storage_row(
        RoundStat(30, 1_000_000),
        RoundStat(30, 900_000),
        RoundStat(30, 900_000),
        RoundStat(30, 900_000),
    )
    assert text_rows(words_doc(JUDGED, flat), "mini-swe-agent") == [
        ("ratio", "pass", JUDGED_RESULT),
        ("storage", "not_judged", "harness storage time 0.000 ms is not above 0"),
    ]
