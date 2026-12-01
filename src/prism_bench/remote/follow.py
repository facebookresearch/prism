# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`follow`, the loop behind `prism remote follow`. It polls `status`, runs the step
that `next` names when the step needs no decision, and stops at every other step
with the exact command to run (docs/remote.md#follow)."""

from __future__ import annotations

import contextlib
import json
import shlex
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, Literal, TypedDict, TypeVar

from prism_bench.clock import Clock
from prism_bench.output import out
from prism_bench.remote.campaign import (
    WAIT_S,
    Campaign,
    CampaignJob,
    NextAction,
    campaign_path,
    controlling,
    hours_text,
    job_dir,
    load_campaign,
    node_hour_bound,
    retry_submit,
    round_up_hours,
    site_limit,
    status,
    submit,
    used_node_hours,
)
from prism_bench.remote.exec import StepCut, StepTimeout, Unreachable
from prism_bench.remote.fetch import fetch
from prism_bench.remote.policy import Collector
from prism_bench.sites.profile import load_site

# The waits before each new try of a status or fetch step that could not reach
# the cluster or was cut short, 15.5 minutes in all before follow raises the error.
# Both steps are safe to rerun: status only reads markers and reconciles, and a
# fetch rerun writes only the files it lacks.
RECONNECT_DELAYS_S = (30, 60, 120, 240, 480)
# The fetches in a row that each left the campaign as it was and changed the
# local log tail of a job fetched incomplete, after which follow stops, as for a
# log that keeps growing after its job ended. A fetch that changed the campaign,
# such as one that brought records, starts the count again.
REFRESHES = 3

_T = TypeVar("_T")
Step = Literal["status", "fetch", "submit", "report"]


class Stop(TypedDict):
    """Why `follow` stopped for the user, and the exact command to run next, or
    null when the user must choose one, as for a cancelled job."""

    why: str
    argv: list[str] | None


def follow(
    campaign_dir: str,
    site_path: str | None,
    wait_s: int | None,
    *,
    resume: list[str],
    as_json: bool,
    clock: Clock,
) -> list[str] | None:
    """Drive the campaign in `campaign_dir` until `next` names the report or a
    decision, and print one line per poll, per step it runs, and per reconnect, as
    JSON with `as_json`.

    Each poll is `status(campaign_dir, site_path, wait_s)`, with `wait_s` 540 when
    None. One `policy.Collector` runs the due CPU policy readings in the
    background from poll to poll, so no step waits on them. Follow closes it
    before it returns or raises, which waits at most twice its `timeout_s` plus
    7 s.
    `decide` picks the step, and reads the `limits.max_node_hours` of the
    campaign's site copy only when it builds the retry submit of a stop.
    A status step polls again, and a fetch or submit
    step runs the argv of `next` in this process. Return the report argv of `next`,
    or None after printing a `Stop` and `resume`, the follow argv that resumes.
    It holds the campaign dir's `controlling` lock from its first poll on, so a
    second follow or any other command on the dir exits 2. Raises what `status`,
    `fetch`, `submit`, `controlling`, and `load_site` raise. A status or fetch step
    that raises `StepTimeout`, `StepCut`, or `Unreachable` with `transient` set runs
    again after each wait of `RECONNECT_DELAYS_S`, and the error of the last try is
    raised with a detail at `access` that counts the tries. A poll that names fetch
    again, and reads the same campaign and the same local log tails of the
    attempts of the jobs fetched `incomplete` as the poll before the last fetch,
    prints a `Stop`, because another fetch would change nothing. So does a poll
    that names fetch after `REFRESHES` fetches in a row that each changed the
    local log tail of an attempt of a job fetched `incomplete` and left the
    campaign as it was."""
    start = clock.now_ns()
    wait = WAIT_S if wait_s is None else wait_s
    failures: dict[tuple[str, int], CampaignJob] = {}
    fetched_from: tuple[Campaign, list[bytes | None]] | None = None
    refreshes = 0
    directory = campaign_path(campaign_dir)
    locked = False
    collector = Collector()
    with contextlib.ExitStack() as held:
        while True:
            # Before each poll, as the first one may create the dir from the
            # cluster's copy. The collector closes first, under the lock.
            if not locked:
                locked = held.enter_context(controlling(directory))
                held.enter_context(collector)
            doc = _reconnecting(
                lambda: status(campaign_dir, site_path, wait, collector=collector),
                as_json=as_json,
            )
            campaign = load_campaign(directory)
            for job in campaign.jobs:
                if job.state == "failed" and job.log_tail is not None:
                    failures.setdefault((job.job_id, job.attempt), job)
                else:
                    failures.pop((job.job_id, job.attempt), None)
            newest = list(failures.values())[-1] if failures else None
            elapsed_s = (clock.now_ns() - start) // 1_000_000_000
            _print_poll(doc, campaign, newest, elapsed_s, as_json=as_json)
            action: NextAction = doc["next"]
            step = decide(action, campaign, lambda path: site_limit(load_site(path)))
            evidence = (campaign, _tails(directory, campaign))
            # Counts the fetches in a row that left the campaign as it was. One
            # that also left the log tails of the attempts of the jobs fetched
            # incomplete as they were stops follow at once below, so each counted
            # fetch changed one.
            same = fetched_from is not None and campaign == fetched_from[0]
            refreshes = refreshes + 1 if step == "fetch" and same else 0
            if step == "fetch" and evidence == fetched_from:
                why = f"a fetch changed nothing and status still reads: {action['why']}"
                step = Stop(why=why, argv=action["argv"])
            elif refreshes >= REFRESHES:
                why = (
                    f"{REFRESHES} fetches in a row brought a new log tail and status"
                    f" still reads: {action['why']}"
                )
                step = Stop(why=why, argv=action["argv"])
            fetched_from = evidence if step == "fetch" else None
            if isinstance(step, dict):
                _print_stop(step, resume, as_json=as_json)
                return None
            argv = action["argv"]
            assert argv is not None  # decide stops at every action without an argv
            if step == "report":
                return argv
            if step == "fetch":
                ran = _reconnecting(
                    partial(fetch, _option(argv, "--campaign")), as_json=as_json
                )
                _print_ran(argv, ran, as_json=as_json)
            elif step == "submit":
                ran = submit(
                    _option(argv, "--site"),
                    _option(argv, "--plan"),
                    _option(argv, "--campaign"),
                    float(_option(argv, "--max-node-hours")),
                )
                _print_ran(argv, ran, as_json=as_json)


def decide(
    action: NextAction, campaign: Campaign, load_limit: Callable[[str], float | None]
) -> Step | Stop:
    """Return the step `follow` takes for `action`, the `next` of a status of
    `campaign`: status, fetch, or report as `next` names them, and a submit only
    when its `--max-node-hours` is at most the campaign's `max_node_hours`, which
    `suggested_cap` keeps it at when that limit covers the bound. Return a
    `Stop` for an `ask_user` action, with its argv, or without one the argv of
    `retry_submit`, which asks `load_limit` for the limit of the campaign's
    site copy, and for a submit above the campaign's `max_node_hours`, a
    campaign with no `max_node_hours`, or a deploy, with the argv of `next`.
    Raises only what `load_limit` raises."""
    argv = action["argv"]
    if action["ask_user"] or argv is None:
        return Stop(why=action["why"], argv=argv or retry_submit(campaign, load_limit))
    if argv[1] == "report":
        return "report"
    if argv[2] == "status":
        return "status"
    if argv[2] == "fetch":
        return "fetch"
    if argv[2] != "submit":
        return Stop(why=action["why"], argv=argv)
    cap = float(_option(argv, "--max-node-hours"))
    held = campaign.max_node_hours
    if held is not None and cap <= held:
        return "submit"
    approved = (
        "no submit recorded a limit"
        if held is None
        else f"the newest submit approved {held:g}"
    )
    why = (
        f"The next submit needs a limit of {hours_text(cap)} node-hours, and "
        f"{approved}. "
        "Confirm the limit, then run the command."
    )
    return Stop(why=why, argv=argv)


def _tails(directory: Path, campaign: Campaign) -> list[bytes | None]:
    """The local log tail of each attempt of each job of `campaign` fetched
    `incomplete`, or None for one fetch has not written, so a fetch that brought
    a new one, also of an older attempt, counts as progress although the
    campaign reads the same."""
    tails: list[bytes | None] = []
    for job in campaign.jobs:
        if job.incomplete is not None:
            attempts = directory / job_dir(job) / "attempts"
            for n in range(1, job.attempt + 1):
                path = attempts / str(n) / "log.tail"
                tails.append(path.read_bytes() if path.is_file() else None)
    return tails


def _option(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def _reconnecting(run: Callable[[], _T], *, as_json: bool) -> _T:
    """Return `run()`, which runs one status or fetch step, trying again after each
    wait of `RECONNECT_DELAYS_S` while it cannot reach the cluster or ends cut
    short."""
    tries = 0
    while True:
        tries += 1
        try:
            return run()
        except (Unreachable, StepTimeout, StepCut) as err:
            if isinstance(err, Unreachable) and not err.transient:
                raise
            if tries > len(RECONNECT_DELAYS_S):
                note = f"gave up after {tries} tries over {sum(RECONNECT_DELAYS_S)} s"
                err.details.append({"loc": "access", "msg": note})
                raise
            delay = RECONNECT_DELAYS_S[tries - 1]
            msg = err.details[-1]["msg"].splitlines()[-1]
            _print(
                {"event": "reconnect", "try": tries, "delay_s": delay, "msg": msg},
                f"cannot reach the cluster, try {tries} of "
                f"{len(RECONNECT_DELAYS_S) + 1}: {msg}\ntrying again in {delay} s",
                as_json=as_json,
            )
            time.sleep(delay)


def _print_poll(
    doc: dict[str, Any],
    campaign: Campaign,
    newest: CampaignJob | None,
    elapsed_s: int,
    *,
    as_json: bool,
) -> None:
    used = round_up_hours(used_node_hours(campaign))
    bound = node_hour_bound(
        campaign.jobs, campaign.max_job_minutes, campaign.kill_grace_s
    )
    limit = campaign.max_node_hours
    failure = None
    if newest is not None:
        failure = newest.model_dump(include={"job_id", "job", "attempt", "log_tail"})
    hours, rest = divmod(elapsed_s, 3600)
    text = (
        f"[{hours}:{rest // 60:02}:{rest % 60:02}] {doc['summary']} Node-hours: at "
        f"most {used:g} used, bound {bound:g}, limit "
        f"{'none' if limit is None else format(limit, 'g')}."
    )
    if newest is not None:
        text += f" Newest failure: {newest.job} attempt {newest.attempt}, log tail "
        text += f"{newest.log_tail}."
    for warning in doc.get("warnings", []):
        text += f"\nwarning: {warning}"
    node_hours = {"used_at_most": used, "bound": bound, "limit": limit}
    line = {
        "event": "poll",
        "elapsed_s": elapsed_s,
        "node_hours": node_hours,
        "newest_failure": failure,
        **doc,
    }
    _print(line, text, as_json=as_json)


def _print_ran(argv: list[str], doc: dict[str, Any], *, as_json: bool) -> None:
    text = "ran " + shlex.join(argv)
    for warning in doc.get("warnings", []):
        text += f"\nwarning: {warning}"
    if missing := doc.get("missing"):
        count = doc["missing_count"]
        deferred = doc["deferred_side_files"]
        text += f"\nwarning: {count} side files missing: {', '.join(missing)}"
        unlisted = count - len(missing)
        if unlisted > 0:
            text += f", and {unlisted} more"
        if deferred > 0:
            text += (
                f"; the cluster deferred {deferred} records and side files to a later "
                "fetch"
            )
        else:
            text += (
                "; no fetch can bring them, as for one too large for any fetch or gone "
                "from the cluster, and they do not hold back the report"
            )
    _print({"event": "ran", "argv": argv, "doc": doc}, text, as_json=as_json)


def _print_stop(stop: Stop, resume: list[str], *, as_json: bool) -> None:
    text = f"stopped for a decision: {stop['why']}"
    if stop["argv"] is not None:
        text += f"\nnext: {shlex.join(stop['argv'])}"
    text += f"\nthen resume: {shlex.join(resume)}"
    _print({"event": "stop", **stop, "resume": resume}, text, as_json=as_json)


def _print(line: dict[str, Any], text: str, *, as_json: bool) -> None:
    out(json.dumps(line) if as_json else text, flush=True)
