# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Capture the `ExplorerRun` objects built while exporting a report."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager

import pytest

from prism_bench import export
from prism_bench.dashboard.explorer import ExplorerRun, build_explorer
from prism_bench.record import RunRecord
from prism_bench.summary import Summary


@contextmanager
def built_runs() -> Iterator[list[ExplorerRun]]:
    """Yield a list that holds the latest runs built by the report exporter."""
    runs: list[ExplorerRun] = []

    def keep(summary: Summary, records: Mapping[str, RunRecord]) -> list[ExplorerRun]:
        built = build_explorer(summary, records)
        runs[:] = built
        return built

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(export, "build_explorer", keep)
        yield runs
