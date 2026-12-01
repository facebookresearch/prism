# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Read the JSON output of hyperfine, schema versions 1 and 2, and of fio's json+
format into the numbers a case compares."""

from typing import Any, NamedTuple


def hyperfine_times(doc: dict[str, Any]) -> list[list[float]]:
    """Return the wall seconds of each timed run of each command of a hyperfine
    `--export-json` file, in command order: `measurements[].time_wall_clock.value`
    in schema version 2, and `times` in version 1, whose files have no
    `schema_version`. Raises ValueError for any other version."""
    version = doc.get("schema_version", 1)
    if version == 2:
        return [
            [m["time_wall_clock"]["value"] for m in r["measurements"]]
            for r in doc["results"]
        ]
    if version == 1:
        return [list(r["times"]) for r in doc["results"]]
    raise ValueError(f"hyperfine JSON schema_version {version} is neither 1 nor 2")


class FioClat(NamedTuple):
    """The completion latency of a fio job: `n`, its count of samples, which the
    `filestat` engine takes once per stat, and its mean and median in ns."""

    n: int
    mean_ns: float
    p50_ns: float


def fio_clat(doc: dict[str, Any]) -> FioClat:
    """Return the completion latency of the one job of a `group_reporting` fio run
    in the first of its read, write, and trim directions that did IO. Raises
    ValueError when none did."""
    [job] = doc["jobs"]
    for direction in ("read", "write", "trim"):
        if job[direction]["total_ios"] > 0:
            clat = job[direction]["clat_ns"]
            return FioClat(clat["N"], clat["mean"], clat["percentile"]["50.000000"])
    raise ValueError("fio output has no direction with total_ios above 0")
