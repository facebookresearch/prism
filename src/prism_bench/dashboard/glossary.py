# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The run explorer's glossary, which defines in plain words every term that the run
index, the run page, the job page, and the compare page use. `prism report --out`
writes it as `explorer/glossary.html`, and the other pages link their terms to it."""

from __future__ import annotations

import re
from collections.abc import Iterable
from html import escape

from prism_bench.dashboard.page import STYLE
from prism_bench.scenarios.agent import AGENT_STEP_MODEL

GLOSSARY = {
    "Run": "The records of one system and configuration, read together.",
    "Record": "The JSON file that one benchmark job writes when it ends.",
    "Export": (
        "The directory a storage server shares, such as /home in 10.0.0.1:/home. "
        "Hosts that mount one export measure one system."
    ),
    "Benchmark": "One PRISM scenario, such as checkpoint.dcp_load.",
    "Phase": "One timed part of a benchmark, such as the writes or the reads.",
    "Rank": "One worker process of a job. A job runs its ranks on one or more nodes.",
    "Node": "One host that runs ranks of a job.",
    "Repeat": "One more job of the same benchmark with the same settings.",
    "Attempt": (
        "One submission of one plan job by a campaign. A job can take several "
        "attempts. An attempt can give a point only if it left a record."
    ),
    "Campaign": "One run of a plan on a site, with every attempt of its jobs.",
    "Median": (
        "The middle value over the repeats, or the lower of the two middle values "
        "when the count is even."
    ),
    "Throughput": "File bytes moved per second over the whole phase.",
    "Steady throughput": (
        "File bytes moved per second, the median over the full seconds after the "
        "first tenth of the phase, so a burst at the start does not lift it. A "
        "phase shorter than 2 s, or whose ranks' seconds do not line up within "
        "10 ms, has none."
    ),
    "Op rate": "Ops finished per second over the whole phase.",
    "Steady op rate": (
        "Ops finished per second, the median over the full seconds after the first "
        "tenth of the phase, so a burst at the start does not lift it. A phase "
        "shorter than 2 s, whose median op takes over 1 s, or whose skew bound is "
        "over 10 ms, has none."
    ),
    "p50, p90, p99, p99.9": (
        "Nearest-rank percentiles of op latency over the ops of every rank: at "
        "least 99% of ops took p99 or less. p50 needs 2 ops, p90 10, p99 100, and "
        "p99.9 1000."
    ),
    "Rate percentiles": (
        "Percentiles of throughput or op rate over the full intervals of a phase, "
        "100 ms each, or wider in a phase longer than 102.4 s. A rate's bad tail is "
        "its low side, the slow intervals, so read p10 and p1. p50 needs 2 "
        "intervals, p10 and p90 10, and p1 and p99 100."
    ),
    "Per-rank completion time": (
        "The time one rank took for its part of an op that every rank ends "
        "together, so the job waits for the slowest rank. Its percentiles run over "
        "ranks × events, one time per rank per event. The ranks' times in one event "
        "are about equal, so the percentiles sort the events, not a tail of many "
        "ops. The p50 is the median event, the faster of 2, and the max is the "
        "slowest event. With fewer than 10 events, p90 and p99 are the slowest "
        "event too."
    ),
    "Answer": (
        "One sentence per benchmark that says how its headline metric changes with the "
        "ranks or nodes. The headline metric is the rate, or the op latency p50 for "
        "the phases whose pages lead with it, when every point has a p50. Only solid "
        "points make its scaling call. Without two solid points, it quotes hollow "
        "points too, marked hollow, and makes no call. A line where some repeats ran "
        "to the time limit and others ran out of work makes no call either, and so "
        "does a line where the same number of ranks did ops at every point. So does a "
        "line where a step changes both the node count and the ranks per node along "
        "the ranks, or both the ranks and the ranks per node along the nodes. A line "
        "where some ranks did no op says how many did at each point. Each part's "
        "clause then gives the p99 against the p50 at the solid point where that ratio "
        "is largest, from points whose p50 and p99 each come from 3 or more repeats, "
        "else the max against the p50 by the same rule. A part whose ranks end each "
        "op together gives the max against the p50 by the same rule, never the p99, "
        "since its percentiles sort its events. The failed or skipped records "
        "of one error and message get one line that counts them and names their "
        "placements and message, and a benchmark whose records all failed or skipped "
        "says in it that it has no number."
    ),
    "Peak": (
        "The highest median rate among a line's solid points below its first hollow "
        "point or the first level where every record failed or was skipped."
    ),
    "Knee": (
        "A line's first supported decrease, the first step from one of its solid "
        "points to the next where the rate falls by more than the min to max of "
        "both points. It finds where the rate first falls beyond the spread, not "
        "where it flattens. A rate that still rises while each added rank or node "
        "adds little has no knee, and the scaling table's gain per added rank or "
        "node shows how little."
    ),
    "Efficiency": (
        "A point's rate over the first point's rate, divided by its ranks or nodes "
        "over the first point's. 100% means the rate grew as fast as the scale. "
        "Along ranks, it counts only the ranks that did ops, so a phase where one "
        "rank does the work reads 100% when that rank keeps its rate."
    ),
    "Strong and weak scaling": (
        "Strong scaling holds the job's total work fixed and splits it over more "
        "ranks. Weak scaling holds each rank's work fixed, so the total grows with "
        "the ranks. A line whose repeats ran to a time limit holds the time fixed "
        "instead. Its op counts are caps that no rank had to reach, so it makes "
        "neither claim."
    ),
    "Spread": (
        "The min to the max of a number over the repeats of one point. A difference "
        "inside the spread may be run-to-run noise."
    ),
    "Solid point": (
        "A point with 3 or more repeats, none of the caveats that make a mark "
        "hollow, and no kept defect, or a level of an agent.session or agent.tools "
        "sweep that the summary judges, neither hollow nor confounded, whose records "
        "hold no kept defect. Another point of an agent.session or "
        "agent.tools record is solid only when its record's level is, or, when no "
        "sweep judges the record, when no point of its phase and target ran at "
        "another rank or node count. Only the solid points below a line's first "
        "hollow point give a scaling call, a peak, or a knee."
    ),
    "Hollow mark": (
        "On every page, a point with fewer than 3 repeats, degraded timing, work "
        "exhausted, raw side files incomplete, an agent at iteration cap, agent think "
        "not recorded, a kept defect, such as a verify mismatch of a replaced "
        "attempt, an unsettled record, or a level of an agent.session or agent.tools "
        "sweep that "
        "the summary judges hollow or confounded, or another point of that level's "
        "records, such as a startup point, with the level's reason. A point of an "
        "agent.session or agent.tools record that no sweep judges is hollow with no "
        "sweep judgment when another point of its phase and target ran at another "
        "rank or node count. On the graphs page, a metadata.stat point is also "
        "hollow when only some of its ranks stat files another node created. A busy "
        "client is a caveat on any point, sweep level or not, and never makes it "
        "hollow, because only an NFS client reports one. It is drawn, and an answer "
        "may quote it, marked hollow, but it never gives a scaling call, a peak, or a "
        "knee, and no call steps across it. On the run page and the compare page, a "
        "solid point's mark is also hollow when fewer than 3 of its repeats hold the "
        "mark's metric. Other caveats, such as imbalanced or rate missed, leave the "
        "mark solid. On the graphs page, a hollow mark leaves the scoreboard's clean "
        "set."
    ),
    "Caveat": "A reason to trust a point less, such as degraded timing.",
    "Degraded timing": (
        "The phase's skew bound is over 1% of its time, the run failed before its "
        "end clock calibration, or a neighbor did not cover the victim's whole "
        "phase, so its rates are less certain. The skew bound adds how far the "
        "ranks' clocks may disagree and, for fio phases and agent.session phases "
        "with agent processes, how far apart the ranks' first fio IO or last "
        "agent wakeup may fall."
    ),
    "Busy client": (
        "Another process used one of the job's NFS mounts during the 1 s check "
        "before the job. Its effect on the benchmark was not measured."
    ),
    "Idle client": (
        "No other process used the job's NFS mounts during a 1 s check before the "
        "job. Only NFS mounts are checked, and older records lack the check, so "
        "other records read unknown."
    ),
    "Work exhausted": (
        "Some ranks of a phase with a time limit ran out of work while others still "
        "worked, so part of the phase ran below full load. A phase whose every rank "
        "ended before the time limit did all its work and is read as one without a "
        "time limit."
    ),
    "Imbalanced": (
        "A rank fell behind the others: the ranks finished more than about a tenth "
        "of the phase apart, or a fio rank moved bytes at under 0.9 of the typical "
        "rank's rate while every rank ran for the whole runtime. The timing still "
        "holds, so imbalance alone does not make a point hollow."
    ),
    "Rate missed": (
        "A paced directory scan ran below the rate it asked for. The cause was "
        "not measured, and a missed rate alone does not make a point hollow."
    ),
    "Copy not offloaded": (
        "A copy_file_range copy phase on NFS whose client counters show that some "
        "node copied bytes through the client, with no COPY call that succeeded or "
        "WRITE bytes above a tenth of its payload. The rate is that of the copy "
        "that ran, and this caveat alone does not make a point hollow."
    ),
    "Host drift": (
        "The hosts of one run mounted the export with different options, or reached "
        "it through different server addresses. The run's points pool those hosts."
    ),
    "Node sweep": (
        "A job that runs each phase on a few of its nodes at a time, so each point "
        "gives the rate of the swept nodes alone. Ranks and nodes still count the "
        "whole job."
    ),
    "Cell": (
        "The run summary's id of one setup of a benchmark. It tells apart points "
        "whose other settings match, such as two neighbor jobs that differ only in "
        "where the neighbor runs."
    ),
    "Victim and neighbor": (
        "The two loads of a neighbor job. The neighbor runs on some of the job's "
        "ranks while the victim, the job's own benchmark, runs on the rest. "
        "Coordinates named neighbor or victim give the other load's settings."
    ),
    "CDF": (
        "A cumulative distribution: for each latency, the share of ops that took at "
        "most that long."
    ),
    "Stonewall": (
        "The time limit of a time-based phase, duration_s seconds after the phase "
        "starts. Each rank stops starting ops there."
    ),
    "Load ratio": (
        "A rank's time for the phase over the median time of the ranks that "
        "finished an op, so above 1 is slower. Under a stonewall it is the median "
        "ops of those ranks over the rank's, unless every rank ended before the "
        "stonewall. In a fio phase it is the median rate of those ranks over the "
        "rank's, bytes over time. A rank that finished no op has 1, and when "
        "another rank finished one, the Ranks view shows it gray as no ops, with "
        "its duration."
    ),
    "Round trip and RPC completion time": (
        "Round trip runs from sending an NFS call to its reply, so it holds the "
        "network and the server. RPC completion time runs from creating the call "
        "to its completion, so it adds the client's queue wait and reply handling "
        "to the round trip. The gap between them is time on the client. Both come "
        "from totals that the kernel reports in whole milliseconds, so an op with "
        "few calls reads coarse."
    ),
    "Wire ops per op": (
        "The data and metadata RPCs that a phase's nodes completed over the phase's "
        "ops, from the NFS client's counters, which count every process that used "
        "the mount between the readings before and after the phase. Off NFS no "
        "counter gives it."
    ),
    "RPCs in flight": (
        "The mean count of an NFS client's RPCs of one class between creation and "
        "completion, from their summed completion times over the time between the "
        "readings before and after the phase. It is an estimate: the kernel sums "
        "the times in whole milliseconds, and an RPC that crosses a reading counts "
        "all its time at its completion."
    ),
    "Paced scan": (
        "A metadata.list phase whose directory scans follow a fixed schedule. Scan "
        "k of the job is due k / scan_rate seconds after the phase starts. Response "
        "from due time runs from a scan's due time to its end, so it counts the "
        "wait behind a slower scan. Time from scan start, the phase's op latency, "
        "leaves that wait out. Time per entry is a scan's time from its start to "
        "its end over the entries it listed. A due scan that no rank started "
        "before the phase's time limit is left out of the response. So when Not "
        "started is above 0, the response covers only the scans that started, and "
        "it can be lower or higher than it would be over every due scan."
    ),
    AGENT_STEP_MODEL.capitalize(): (
        "The steady step of agent.session: each agent starts its next step when the "
        "last ends, a seeded mix of file lookups, whole-file reads, rewrites by "
        "rename, and note appends. At the defaults it has no pause between steps "
        "and runs no tool, unlike a real agent, which waits on its model and runs "
        "tools."
    ),
    "Not recorded": (
        "The records hold none of this data. On the run index, an older PRISM wrote "
        "them. In a job's detail, the note beside it gives the reason: an older "
        "PRISM, a neighbor's phase, a phase an external tool timed, a target that "
        "is not NFS, or the phase that failed."
    ),
    "Partly recorded": (
        "Some of the records come from an older PRISM that did not keep this data."
    ),
    "Agents per node": (
        "The agent processes that ran on one node of an agent.session job: agents "
        "per rank times ranks per node. A tick of an agent chart names it before "
        "/node."
    ),
    "Difference from node-local at the same density": (
        "A shared target's agent step time minus a node-local target's at the same "
        "agents per node, as a p50 and a p99, from cells of one run with the same "
        "params. It names no cause, since the two sides can also differ in hosts, "
        "rank and node counts, load, and CPU allocation."
    ),
    "Node-local control": (
        "The same agent job run on node-local disk or memory, at the same ranks "
        "per node and agents per rank. It shows what the client node alone "
        "costs. It can slow down too, so an answer names the level from which it "
        "fails the slowdown rule."
    ),
    "Held line": (
        "What an agent sweep's numbers held fixed: the step, think time, files, "
        "tree size, share, peer reads, ranks per node, and effective CPUs, and in "
        "full also the mount options, client, and build. A number holds only for "
        "what its held line names."
    ),
    "Slowdown rule": (
        "The test of each level of an agent sweep against its 1-agent level: in "
        "each of 3 counted repeats, steps per second at least 80% of linear, step "
        "p99 at most twice the 1-agent p99, and the slowest agent at least half "
        "the median agent's steps. A level whose cell kept a definite defect, such "
        "as a broken promised property, fails it too, and when it failed only on a "
        "defect the pages call it the first failing level, not the first slow "
        "level."
    ),
    "Promise": (
        "A POSIX property that the mounts of every rank of a run promise to keep, "
        "such as close-to-open on NFS. A violation or a timed-out check of a "
        "promised property fails the run. A property that is not promised is still "
        "checked, and its violations are counted without failing the run."
    ),
    "Violation": "One checked event in which a POSIX property did not hold.",
    "Witness": (
        "A description of what a POSIX check saw in a cell's records, such as "
        "which reader read which data. It is the first violation of a promised "
        "property, or when there is none, the first timeout of one. Without "
        "either, it is the first violation, then the first timeout, of a property "
        "that is not promised. So it explains the mark the check matrix gives the "
        "cell. The numbers table prints it after the check's property."
    ),
    "Hazard": (
        "An outcome that a mount does not promise to prevent, such as a lost "
        "append, a long lock wait, or a stale first read, counted from the "
        "records. It never fails a run, and a plan criterion can bound it. The "
        "numbers table gives the counts of a cell's worst repeat, marked ⓘ when "
        "some repeat counts a lost, torn, duplicated, or foreign append, a lock "
        "wait over 1 s, a starved contender, a stale first try, or a segment "
        "hazard: a torn, bad, duplicated, or dangling manifest line, a short, "
        "zero-filled, or mismatched read, an ESTALE, or a replayed rename."
    ),
    "Lost append": (
        "A record that a writer appended in full and that no intact chunk of the "
        "shared log holds after the phase, because another write landed over it, "
        "wholly or in part."
    ),
    "Lock wait": (
        "The time from the start of a locked update to the return of the call that "
        "took the lock. The rest of the update, until the lock is released, is the "
        "hold."
    ),
    "Starved contender": (
        "A process that takes a lock and whose longest single wait for it was at "
        "least half its time in the phase, from the phase start to the end of its "
        "last op."
    ),
    "Fairness": (
        "Jain's index of how evenly the contenders took a lock, over each one's "
        "acquisitions per second: 1 when every contender took it at the same rate, "
        "near 1/n when one of n took it almost every time."
    ),
    "First-try stale": (
        "A poll whose first read still showed the old state. A poll counts once "
        "however many of its reads missed."
    ),
    "Poller spread": (
        "The most reads any reader made in a phase over the median reader's. "
        "Readers that their client holds back make fewer reads, so a large spread "
        "shows that some were held back."
    ),
    "Seal": (
        "A swarm.eventlog writer's fsync, close, and rename of its open segment, "
        "a file of whole records, then one line naming it in the writer's "
        "manifest and the create of the next segment. After it the segment never "
        "changes."
    ),
    "Seal-to-consume delay": (
        "An upper bound on the time from the start of a seal's manifest line to "
        "the end of the consumer's look that first read it, both clocks mapped "
        "onto rank 0's."
    ),
    "Censored seal": (
        "A seal whose manifest line a consumer first read after its window, or "
        "never. It gives no delay, so a delay quantile that would rank it reads "
        "censored."
    ),
    "Tail read": (
        "Under consume=tail, a consumer's whole read of a segment its writer is "
        "still appending to, as a status view that rereads a live transcript does."
    ),
    "Held writer": (
        "A board writer that opens the board once and appends every generation "
        "through that descriptor without closing it, writer_fd=held."
    ),
    "Copy over the live file": (
        "A board publish, publish=copyfile, that truncates the shared board and "
        "copies the next generation into it from a temporary file, with no rename, "
        "as a library file copy does."
    ),
    "Key directories": (
        "The number of directories a benchmark spreads its keys, boards, or "
        "attempts over, key_dirs. 1 keeps them in one directory."
    ),
    "Silly rename": (
        "What an NFS client does when a process deletes a file that the client "
        "still holds open: it renames the file to a .nfs name and removes it after "
        "the last close, so its directory cannot be removed until then. The "
        "leftovers of swarm.publish count these as .nfs names."
    ),
    "write_visible": (
        "The POSIX property that a read started after a write to a file returned "
        "reads the bytes that write wrote. Only local filesystems promise it."
    ),
}
"""Every term the run index, the run page, and the compare page use that a newcomer
may not know, with its meaning, in the glossary page's order."""


def slug(term: str) -> str:
    """Return the id of `term` on the glossary page: its words in lowercase joined by
    hyphens, so `p50, p90, p99, p99.9` reads `p50-p90-p99-p99-9`. run.js builds the
    same id."""
    return re.sub(r"[^a-z0-9]+", "-", term.lower()).strip("-")


def term_links(terms: Iterable[str]) -> str:
    """Return a note that links each of `terms`, keys of `GLOSSARY`, to its entry on
    the glossary page, for a section of a page beside it in `explorer/`. Raises
    `KeyError` for a term the glossary lacks."""
    links = ", ".join(
        f'<a href="glossary.html#{slug(t)}" title="{escape(GLOSSARY[t])}">{t}</a>'
        for t in terms
    )
    return f'<p class="note terms">Terms: {links}.</p>'


def render_glossary() -> str:
    """Return the glossary page as one HTML document that loads nothing: one entry
    per `GLOSSARY` term, its `<dt>` carrying the term's `slug` as its id, and links
    back to the run index. Raises nothing."""
    entries = "".join(
        f'<dt id="{slug(term)}">{term}</dt><dd>{text}</dd>'
        for term, text in GLOSSARY.items()
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>PRISM glossary</title><style>{STYLE}"
        "dl.terms dt{font-weight:600;margin-top:12px}"
        "dl.terms dd{margin:0;color:var(--ink2)}dl.terms dt:target{color:var(--s1)}"
        "</style></head><body>"
        '<header class="bar"><b>PRISM glossary</b>'
        '<nav><a href="graphs.html">Graphs</a><a href="index.html">All runs</a></nav>'
        "</header><main>"
        '<section id="glossary"><h2>Glossary</h2><p class="q">What does each word '
        "on the run index, the run page, and the compare page mean?</p>"
        f'<dl class="terms">{entries}</dl></section></main></body></html>\n'
    )
