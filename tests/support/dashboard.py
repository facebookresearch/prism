# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Render the evidence page for a list of records and cut one section out of it."""

import re

from prism_bench.dashboard.page import render_evidence
from prism_bench.plan.evaluate import PlanVerdict
from prism_bench.record import RunRecord
from prism_bench.summary import build_summary


def page(records: list[RunRecord], verdict: PlanVerdict | None = None) -> str:
    return render_evidence(build_summary(records, verdict=verdict))


def section(html: str, title: str) -> str:
    match = re.search(
        rf'<section id="[^"]+"><h2>{re.escape(title)}</h2>.*?</section>', html
    )
    assert match, f"no section {title}"
    return match[0]
