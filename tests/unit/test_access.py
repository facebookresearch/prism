# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The shared access tables: the Zipf cumulative weights and the op class rates."""

from typing import get_args

from prism_bench.scenarios.access import OP_CLASS_RATE, OpClass, zipf_cum


def test_zipf_cum() -> None:
    # Harmonic partial sums: 1, 1 + 1/2, 1 + 1/2 + 1/3, and 1 + 1/2 + 1/3 + 1/4.
    assert zipf_cum(4, 1.0) == (1.0, 1.5, 1.8333333333333333, 2.083333333333333)


def test_op_class_rate() -> None:
    # One rate per class, in the order the probe phases run, and `ops` only for the
    # classes that move a whole file or record.
    assert list(OP_CLASS_RATE) == list(get_args(OpClass))
    ops = [cls for cls, kind in OP_CLASS_RATE.items() if kind == "ops"]
    assert ops == ["read", "append", "edit", "grep"]
