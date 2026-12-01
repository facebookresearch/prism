# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The `api` param, which says whether a scenario's ops reach files through `os`
calls or through fsspec, and `local_fsspec`, which loads fsspec's local filesystem
for the scenarios that offer it."""

from __future__ import annotations

from typing import Any, Literal

from prism_bench.runner import missing_requirement, requirement_met

Api = Literal["posix", "fsspec"]
"""How a scenario's ops reach files: `posix` calls `os` directly, and `fsspec` calls
the `fsspec.filesystem("file")` methods a Python workload would use."""


def local_fsspec() -> Any:
    """Return `fsspec.filesystem("file")`, or raise `RequirementMissing` (kind
    `missing_dependency`, exit 3) naming `fsspec` when this rank lacks fsspec.

    It checks this rank only. The scenarios that call it in `setup` are in
    `PER_RANK_SCENARIOS`, where only some ranks may reach `setup`, and the runner
    hands every rank the error of the lowest failed rank. The error names no rank,
    because the runner records the job rank, while a neighbor's context holds its
    group rank. A metadata scenario calls it after it makes the rank's directory,
    which its teardown removes even when setup failed.
    """
    if not requirement_met("fsspec", None):
        raise missing_requirement("fsspec")
    import fsspec

    return fsspec.filesystem("file")
