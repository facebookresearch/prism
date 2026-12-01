# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted: a use of each helper that the rule `prefix` of tools/scenario_boundary.py
names, in every form the rule follows. Each `# boundary:` comment names the sites
of its line. The module never runs."""

from functools import partial
from typing import Any, cast

import prism_bench.storage.faults as faults
from prism_bench.scenarios.base import prefix_proves_nothing
from prism_bench.storage.faults import read_before as take
from prism_bench.storage.faults import read_before as unused

READERS = {"cut": take}


class Planted:
    def setup(self, ctx: Any, params: Any) -> None:
        self._take = take

    def verify(self, ctx: Any, params: Any) -> None:
        faults.read_before(None)  # boundary: prefix
        take(None)  # boundary: prefix
        self._take(None)  # boundary: prefix
        getattr(faults, "read_before")(None)  # boundary: prefix
        cast(Any, prefix_proves_nothing)(b"")  # boundary: prefix
        ctx.check("verify").read(
            b"x", print, prefix=prefix_proves_nothing  # boundary: prefix
        )
        print(partial(take, None))  # boundary: prefix


def defaults(read: Any = take) -> None:
    read(None)  # boundary: prefix


def containers() -> None:
    for read in (take,):
        read(None)  # boundary: prefix
    READERS["cut"](None)  # boundary: prefix
    print([prefix_proves_nothing])  # boundary: prefix
    print({"prefix": prefix_proves_nothing})  # boundary: prefix
    print({prefix_proves_nothing})  # boundary: prefix
    print(*(prefix_proves_nothing,))  # boundary: prefix
    print({prefix_proves_nothing: "key"})


def rebinds() -> None:
    take = print
    take(None)
