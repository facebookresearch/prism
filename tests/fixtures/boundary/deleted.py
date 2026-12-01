# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted: a use of each helper that the rule `deleted` of
tools/scenario_boundary.py names, in every form the rule follows. Keeping `ctx` on
`self` also breaks the rule `comm`. Each `# boundary:` comment names the sites of
its line. The module never runs."""

from functools import partial
from typing import Any, cast

import prism_bench.errors as errors
import prism_bench.scenarios.agent_tools as agent_tools
import prism_bench.scenarios.checkpoint as checkpoint
import prism_bench.scenarios.coord as coord
import prism_bench.scenarios.swarm_eventlog as eventlog
import prism_bench.storage.faults as faults
from prism_bench.errors import keep_mismatch as keep
from prism_bench.scenarios.coord import record_checks

ENDERS = [record_checks]


class Planted:
    def setup(self, ctx: Any, params: Any) -> None:
        self._ctx = ctx  # boundary: comm
        self._end = faults.end_verify

    def verify(self, ctx: Any, params: Any) -> None:
        def witness() -> str | None:
            return None

        with keep(witness):  # boundary: deleted
            errors.run_checks([])  # boundary: deleted
        getattr(errors, "raise_strongest")([])  # boundary: deleted
        cast(Any, errors).strongest([])  # boundary: deleted
        self._end(ctx, None)  # boundary: deleted
        faults.failed_reads(ctx, None)  # boundary: deleted
        faults.join_faulted(None, None)  # boundary: deleted
        faults.met_faults([])  # boundary: deleted
        ctx.witness("words")  # boundary: deleted
        self._ctx.witness_mismatch(None)  # boundary: deleted
        ctx.witness_error(None)  # boundary: deleted
        coord.witness_violation(None, None)  # boundary: deleted
        record_checks(ctx, [])  # boundary: deleted
        coord.judge_tally(None, frozenset())  # boundary: deleted
        coord.any_failed(ctx, False)  # boundary: deleted
        coord.first_example([])  # boundary: deleted
        ctx.after_verify(partial(record_checks, ctx, []))  # boundary: deleted
        tally = coord.judge_tally
        tally(None, frozenset())  # boundary: deleted
        tally = print
        ender = cast(Any, faults.end_verify)
        ender(ctx, None)  # boundary: deleted
        coord._violated([], set())  # boundary: deleted
        ctx.witness_doc()  # boundary: deleted
        checkpoint._any_failed(ctx, None)  # boundary: deleted
        checkpoint._first_failure(ctx, None)  # boundary: deleted
        eventlog._agreed([])  # boundary: deleted
        agent_tools._raise_strongest()  # boundary: deleted


def defaults(ctx: Any, end: Any = record_checks) -> None:
    end(ctx, [])  # boundary: deleted


def loops(ctx: Any) -> None:
    for end in (record_checks,):
        end(ctx, [])  # boundary: deleted
    ENDERS[0](ctx, [])  # boundary: deleted
    print([record_checks])  # boundary: deleted


class Other:
    def setup(self, ctx: Any, params: Any) -> None:
        self._end = params.end

    def verify(self, ctx: Any, params: Any) -> None:
        tally = params.tally
        ender = params.ender
        tally(ender)


def end_verify(ctx: Any) -> None:
    """A function of the module named like a deleted helper, which stands for
    it."""


def calls_its_own(ctx: Any) -> None:
    end_verify(ctx)  # boundary: deleted


def installs() -> None:
    """Defines a function that `global` gives to the module's `end_verify`, which
    hides neither binding of the name."""
    global end_verify

    def end_verify(ctx: Any) -> None:
        print(ctx)
