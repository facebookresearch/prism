# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The scheduler table of docs/remote.md#scheduler-adapters: `QUEUE_PARSERS` maps a site
`scheduler` value to the pure parser that turns its `prism_queue` output into
`QueueEntry` rows, which `campaign.reconcile` reads."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Literal, NamedTuple

from prism_bench.sites.profile import Scheduler

Phase = Literal["pending", "active", "terminal", "unknown"]

_TAG = "prism:"


class QueueEntry(NamedTuple):
    """One run that `prism_queue` listed: its `handle`, its `phase`, and the job id
    and campaign nonce from its `prism:<job_id>:<nonce>` tag, `job_id` None for a
    run without the tag and `nonce` None for a tag without one, as an earlier
    PRISM submitted."""

    handle: str
    phase: Phase
    job_id: str | None
    nonce: str | None = None


# Rows 4 to 6 of docs/remote.md#states, from the squeue JOB STATE CODES list.
SLURM_PHASE: Mapping[str, Phase] = {
    "PENDING": "pending",
    **dict.fromkeys(
        (
            "RUNNING",
            "CONFIGURING",
            "COMPLETING",
            "SUSPENDED",
            "REQUEUED",
            "RESIZING",
            "SIGNALING",
            "STOPPED",
        ),
        "active",
    ),
    **dict.fromkeys(
        (
            "COMPLETED",
            "FAILED",
            "CANCELLED",
            "TIMEOUT",
            "NODE_FAIL",
            "OUT_OF_MEMORY",
            "PREEMPTED",
            "BOOT_FAIL",
            "DEADLINE",
        ),
        "terminal",
    ),
}


# A local run leaves the queue as it ends, so local.sh lists only these two.
LOCAL_PHASE: Mapping[str, Phase] = {"PENDING": "pending", "RUNNING": "active"}


def parse_queue(phases: Mapping[str, Phase], text: str) -> list[QueueEntry]:
    """Parse `prism_queue` lines, `<handle> <state> <tag>`, into one `QueueEntry` per
    line, skipping empty lines. A state outside `phases`, or a line with one field,
    gives phase `unknown`, so a new scheduler state never reads as finished. Total
    over its input, so it raises nothing."""
    entries = []
    for line in text.splitlines():
        fields = line.split(maxsplit=2)
        if not fields:
            continue
        handle, state, comment = (*fields, "", "")[:3]
        job_id = nonce = None
        if comment.startswith(_TAG):
            job_id, _, nonce = comment.removeprefix(_TAG).partition(":")
        entries.append(
            QueueEntry(handle, phases.get(state, "unknown"), job_id, nonce or None)
        )
    return entries


QUEUE_PARSERS: Mapping[Scheduler, Callable[[str], list[QueueEntry]]] = {
    "local": partial(parse_queue, LOCAL_PHASE),
    "slurm": partial(parse_queue, SLURM_PHASE),
}
