# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Jobs as files: `QualificationPlan` is the plan an agent or a user writes, `expand`
turns it into JobSpecs, `JobSpec` is the job `prism run --job` reads, and `evaluate`
judges the records against the plan's criteria."""

from prism_bench.plan.evaluate import evaluate
from prism_bench.plan.expand import expand
from prism_bench.plan.model import JobSpec, QualificationPlan

__all__ = ["JobSpec", "QualificationPlan", "evaluate", "expand"]
