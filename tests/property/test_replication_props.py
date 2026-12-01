# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Replication over as many draws as the active hypothesis profile makes, 20 to 40
in the unit suite (`unit_examples`): the
order of the campaigns changes no row's ratio, band, or state, scaling every
rate by one factor changes no ratio, and each band of a noise document is at
least the log ratio of every row it was taken over."""

import math
from datetime import timedelta

from hypothesis import given
from hypothesis import strategies as st
from support.examples import unit_examples
from support.records import T0, make_phase, make_record

from prism_bench.replication import (
    CampaignSummary,
    NoiseDoc,
    noise_doc,
    replication_rows,
)
from prism_bench.summary import build_summary

NOISE = NoiseDoc.model_validate(
    {
        "plan": "aa",
        "source_digest": None,
        "campaigns": [],
        "days_apart": 3,
        "valid": True,
        "why": None,
        "bands": [
            {
                "target_label": "fs",
                "fs_type": "ext4",
                "export": "/dev/loop0",
                "metric": "ops_per_s",
                "band": 0.2,
                "factor": 1.2214,
                "cells": 6,
                "worst": "stat sleep",
            }
        ],
        "excluded": [],
    }
)
# Each cell, by its `ops` param, holds the ops of each repeat in each campaign;
# no repeat leaves the cell out of that campaign.
REPEATS = st.lists(st.integers(min_value=1, max_value=400), max_size=4)
CELLS = st.dictionaries(
    st.integers(min_value=1, max_value=3), st.tuples(REPEATS, REPEATS), min_size=1
)


def campaign(name: str, cells: dict[int, list[int]], day: int) -> CampaignSummary:
    """The campaign `name`, `day` days after T0, with one `selftest.sleep` record
    of `n` ops in 1 s per repeat `n` of each cell."""
    pairs = [(cell, n) for cell, ns in cells.items() for n in ns]
    records = [
        make_record(
            make_phase([(0, 10**9, 0, n)], name="sleep"),
            scenario="selftest.sleep",
            params={"ops": cell},
            run_id=f"selftest.sleep-{k:04d}-00000000",
            started_at=T0 + timedelta(days=day, minutes=k),
        )
        for k, (cell, n) in enumerate(pairs)
    ]
    return CampaignSummary(name, None, records, build_summary(records), {}, {}, ())


def two(cells: dict[int, tuple[list[int], list[int]]]) -> list[CampaignSummary]:
    return [
        campaign("q1", {c: a for c, (a, _) in cells.items()}, 0),
        campaign("q2", {c: b for c, (_, b) in cells.items()}, 1),
    ]


@unit_examples(40)
@given(CELLS)
def test_order_of_campaigns_changes_no_judgment(
    cells: dict[int, tuple[list[int], list[int]]],
) -> None:
    q1, q2 = two(cells)

    def judged(order: list[CampaignSummary]) -> dict[tuple[str, str], object]:
        rows = replication_rows(order, ("aa.json", NOISE))
        return {(r.cell, r.metric): (r.log_ratio, r.band, r.state) for r in rows}

    assert judged([q1, q2]) == judged([q2, q1])


@unit_examples(20)
@given(CELLS, st.integers(min_value=2, max_value=5))
def test_scaled_rates_keep_their_ratio(
    cells: dict[int, tuple[list[int], list[int]]], c: int
) -> None:
    scaled = {
        k: ([n * c for n in a], [n * c for n in b]) for k, (a, b) in cells.items()
    }

    def ratios(campaigns: list[CampaignSummary]) -> dict[str, float | None]:
        rows = replication_rows(campaigns, None)
        return {r.cell: r.log_ratio for r in rows if r.metric == "ops_per_s"}

    before, after = ratios(two(cells)), ratios(two(scaled))
    assert before.keys() == after.keys()
    for cell, x in before.items():
        y = after[cell]
        assert x == y or math.isclose(x or 0, y or 0, abs_tol=1e-12)


@unit_examples(40)
@given(CELLS)
def test_band_bounds_every_judged_row(
    cells: dict[int, tuple[list[int], list[int]]],
) -> None:
    campaigns = two(cells)
    rows = replication_rows(campaigns, None)
    doc = noise_doc("aa", campaigns, rows)
    for band in doc.bands:
        ratios = [
            r.log_ratio
            for r in rows
            if (r.target_label, r.metric, r.state)
            == (band.target_label, band.metric, "no band")
        ]
        assert band.band in ratios
        assert all(band.band >= x for x in ratios if x is not None)
