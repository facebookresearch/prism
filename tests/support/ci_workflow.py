# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The jobs of `.github/workflows/ci.yml` as Actions runs them: a job with a matrix
runs once for each combination of its values, with each `${{ matrix.NAME }}` of a
step replaced by the value of that combination."""

import itertools
import re
from pathlib import Path
from typing import Any

import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
MATRIX_VALUE = re.compile(r"\$\{\{ *matrix\.([\w-]+) *\}\}")


def jobs(path: Path = WORKFLOW) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text())["jobs"])


def combinations(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Every combination of the matrix values of `job`, in the order Actions lists
    them, or one empty combination for a job without a matrix."""
    matrix = job.get("strategy", {}).get("matrix", {})
    return [dict(zip(matrix, values)) for values in itertools.product(*matrix.values())]


def expand(text: object, combination: dict[str, Any]) -> str:
    """`text` with each `${{ matrix.NAME }}` replaced by its value in `combination`,
    or KeyError for a name the matrix lacks."""
    return MATRIX_VALUE.sub(lambda m: str(combination[m[1]]), str(text))
