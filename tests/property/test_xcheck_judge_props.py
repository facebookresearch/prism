# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The cross-check kit's outcome judge over as many draws as the active hypothesis
profile makes, 25 in the unit suite (`unit_examples`): its verdict does not depend on which side is PRISM."""

from hypothesis import given
from hypothesis import strategies as st
from support.examples import unit_examples
from xcheck.judge import outcome_row

from prism_bench.crosscheck import Count


@st.composite
def counts(draw: st.DrawFn) -> Count:
    n = draw(st.integers(min_value=1, max_value=10_000))
    return Count(draw(st.integers(min_value=0, max_value=n)), n)


@unit_examples(25)
@given(counts(), counts())
def test_outcome_verdict_is_symmetric(a: Count, b: Count) -> None:
    assert outcome_row("x", a, b, 1).verdict == outcome_row("x", b, a, 1).verdict
