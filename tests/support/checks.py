# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`judged`, which runs a verify helper's judgments on a `Check` of a fresh
`Store` and returns the error that `verdict.outcome` reports for them and for
what the helper raised, as the runner would for a rank whose step held only
these."""

from collections.abc import Callable

from prism_bench.record import ErrorInfo
from prism_bench.runner import error_info
from prism_bench.scenarios.base import Check, Store
from prism_bench.verdict import Held, merge, outcome


def judged(run: Callable[[Check], object], unit: str = "files") -> ErrorInfo | None:
    """Call `run` with a check of wrong data in stage `verify` that counts `unit`,
    and return the error of rank 0 holding what it recorded, with what `run`
    raised, other than a failed assertion, as rank 0's failure, or None."""
    store = Store()
    failures: dict[int, ErrorInfo] = {}
    try:
        run(Check(store, "verify", None, frozenset(), frozenset(), unit))
    except AssertionError:
        raise
    except Exception as err:  # noqa: BLE001, the runner keeps what a step raises
        failures[0] = error_info(err, 0)
    held: Held = {}
    merge(held, 0, store.doc())
    return outcome(failures, held, [], frozenset())
