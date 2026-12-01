# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted: a promise that a benchmark module decides, in every form the rule
`promise` of tools/scenario_boundary.py follows. Each `# boundary:` comment names
the sites of its line. The module never runs."""

from functools import partial
from typing import Any, cast

import prism_bench.scenarios.coord as coord
from prism_bench.scenarios.coord import common_promises, shared_target
from prism_bench.scenarios.coord import shared_target as share

pick = common_promises
PICKS = {"x": common_promises}


class Planted:
    def setup(self, ctx: Any, params: Any) -> None:
        self._decide = common_promises
        self._target = shared_target(ctx, "planted")  # boundary: promise
        share(ctx, "imported under another name")  # boundary: promise
        coord.common_promises([])  # boundary: promise
        getattr(coord, "shared_target")(ctx, "by getattr")  # boundary: promise
        cast(Any, coord).common_promises([])  # boundary: promise
        pick([])  # boundary: promise
        self._decide([])  # boundary: promise
        ctx.after_verify(partial(shared_target, ctx, "passed on"))  # boundary: promise
        chosen = cast(Any, common_promises)
        chosen([])  # boundary: promise


class Other:
    def setup(self, ctx: Any, params: Any) -> None:
        self._decide = params.decide


def defaults(pick: Any = common_promises) -> None:
    pick([])  # boundary: promise


def loops(ctx: Any) -> None:
    for decide in (shared_target,):
        decide(ctx, "a loop target")  # boundary: promise
    PICKS["x"]([])  # boundary: promise
    print([common_promises])  # boundary: promise
    print({"x": common_promises})  # boundary: promise
    print({common_promises})  # boundary: promise
    print({common_promises: "a key, which is not passed"})


def rebinds(ctx: Any) -> None:
    decide = shared_target
    decide(ctx, "bound again below and in another function")  # boundary: promise
    decide = print


def rebinds_again() -> None:
    decide = print
    pick = print
    decide(pick)
