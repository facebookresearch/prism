# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The access tables that the agent and swarm scenarios and the report share."""

from __future__ import annotations

import functools
import itertools
from collections.abc import Mapping
from typing import Literal

OpClass = Literal[
    "stat",
    "lookup",
    "readdir",
    "setattr",
    "create",
    "rename",
    "unlink",
    "mkdir",
    "rmdir",
    "read",
    "append",
    "edit",
    "grep",
]
"""An op class that `agent.session` times alone in a probe phase `op-<class>`, in the
order the probe phases run."""

OP_CLASS_RATE: Mapping[OpClass, Literal["md_ops", "ops"]] = {
    "stat": "md_ops",
    "lookup": "md_ops",
    "readdir": "md_ops",
    "setattr": "md_ops",
    "create": "md_ops",
    "rename": "md_ops",
    "unlink": "md_ops",
    "mkdir": "md_ops",
    "rmdir": "md_ops",
    "read": "ops",
    "append": "ops",
    "edit": "ops",
    "grep": "ops",
}
"""The `rate_kind` of each `op-<class>` phase. A `read`, `append`, `edit`, or `grep`
op opens, moves a whole file or record, and closes, so its rate is `ops`, since `iops`
would claim one IO."""


MAX_ZIPF_S = 16
"""The largest Zipf exponent a param takes. `(k + 1) ** s` stays a finite float for
every `k` below 10**19 at it, and the first pick already holds all but 2**-16 of
the weight."""


@functools.cache
def zipf_cum(n: int, s: float) -> tuple[float, ...]:
    """Return the cumulative weights of picks 0 to n - 1, pick k weighted
    `1 / (k + 1) ** s`, in the form `random.Random.choices` takes as `cum_weights`.

    The result is cached per `(n, s)`, so a run builds it once, and processes forked
    after the first call inherit it.
    """
    return tuple(itertools.accumulate(1 / (k + 1) ** s for k in range(n)))
