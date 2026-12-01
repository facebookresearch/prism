# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Judge the runs of tools/negative_controls.sh: decide from each row's run with
the shim and its run without it whether the row's control works, and print the
table of both runs.

Usage: `python tools/control_judge.py MODE PROP EXPECT REST SHIMCASE PLAINCASE ...`,
six words per row. PROP is a property or `-` for none, EXPECT is `fail`,
`count:<minimum>:<ratio>`, or `mismatch:<word>`, where a `count` may end in
`+hazard:<block>.<field>:<minimum>:<ratio>`, REST is the row's scenario and
`--set K=V` words as one string, and each case dir holds its run's exit code in
`code` and its record in `out/`. It exits 0 when every control works and 1
when any does not, after naming each such row and why on stderr.

`read_knee` reads the counters of the shim's knee mode, and `judge_knee` decides
from them and two agent_scaling sweeps, as tools/knee_control.py runs them,
whether the injected knee shows.
"""

import json
import re
import struct
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple


class Run(NamedTuple):
    """One run of a row: its exit code and the records it wrote, where a run that
    ends as it should writes exactly one."""

    code: int
    records: list[dict[str, Any]]


class Hazard(NamedTuple):
    """The suffix `+hazard:<block>.<field>:<minimum>:<ratio>` of a count: the run
    with the shim holds at least `minimum` of `hazards.<block>.<field>`, summed
    over the record's phases, and at least `ratio` times the run without it, which
    with `ratio` 0 must hold none."""

    block: str
    field: str
    minimum: int
    ratio: int


class Count(NamedTuple):
    """The expect `count:<minimum>:<ratio>` of a property that the mount does not
    promise, so that breaking it ends no run. With `ratio` 0 the run without the
    shim must count none. Under the property `-` only `count:0:0` with a hazard
    of minimum above 0 is a control, and it counts no property."""

    minimum: int
    ratio: int
    hazard: Hazard | None = None


class Mismatch(NamedTuple):
    """The expect `mismatch:<word>` of a check that fails a run with no property:
    the run with the shim fails with a message that holds `word`."""

    word: str


def parse_expect(token: str) -> Count | Mismatch | None:
    """Return the Count or Mismatch of a token, or None for `fail`, and raise
    ValueError for any other token."""
    base, plus, suffix = token.partition("+")
    expect: Count | Mismatch | None
    if base == "fail":
        expect = None
    elif match := re.fullmatch(r"count:([0-9]+):([0-9]+)", base):
        expect = Count(int(match[1]), int(match[2]))
    elif match := re.fullmatch(r"mismatch:([a-z][a-z0-9_]*)", base):
        expect = Mismatch(match[1])
    else:
        raise ValueError(
            "expect must be fail, count:<minimum>:<ratio> or mismatch:<word>, "
            f"got {token!r}"
        )
    if not plus:
        return expect
    word = "[a-z][a-z0-9_]*"
    match = re.fullmatch(rf"hazard:({word})\.({word}):([0-9]+):([0-9]+)", suffix)
    if not isinstance(expect, Count) or match is None:
        raise ValueError(
            "expect suffix must be +hazard:<block>.<field>:<minimum>:<ratio> "
            f"after a count, got {token!r}"
        )
    hazard = Hazard(match[1], match[2], int(match[3]), int(match[4]))
    return expect._replace(hazard=hazard)


def parse_row(prop: str, token: str) -> tuple[str | None, Count | Mismatch | None]:
    """Return a row's property, None for `-`, and its expect, and raise ValueError
    for a pair that is no control: a property with `mismatch:<word>` or with a
    count of minimum 0, and `-` with anything but `mismatch:<word>` or `count:0:0`
    with a hazard of minimum above 0."""
    expect = parse_expect(token)
    if prop != "-":
        if isinstance(expect, Mismatch):
            raise ValueError(
                "mismatch:<word> judges no property, so the property must be -, "
                f"got {prop!r}"
            )
        if isinstance(expect, Count) and expect.minimum == 0:
            raise ValueError(f"a property needs a count minimum above 0, got {token!r}")
        return prop, expect
    if isinstance(expect, Mismatch) or (
        isinstance(expect, Count)
        and expect.minimum == expect.ratio == 0
        and expect.hazard is not None
        and expect.hazard.minimum > 0
    ):
        return None, expect
    raise ValueError(
        "property - needs mismatch:<word> or count:0:0 with a +hazard suffix of "
        f"minimum above 0, got {token!r}"
    )


def judge_row(
    prop: str | None, shim: Run, plain: Run, word: str | None = None
) -> str | None:
    """Return why the control of `prop` does not work, or None when it works: the
    run with the shim exits 4 with kind verify_mismatch and violations of `prop`
    alone, or, with `prop` None, no violation and a message that holds `word`, and
    the run without it exits 0 with no violation."""
    for arm, run in (("with the shim", shim), ("without the shim", plain)):
        if len(run.records) != 1:
            return f"{arm}: {len(run.records)} records, expected 1"
    [a], [b] = shim.records, plain.records
    if (shim.code, _kind(a)) != (4, "verify_mismatch"):
        return f"with the shim: {_exit(shim.code, a)}, expected 4 with verify_mismatch"
    if _violated(a) != ([] if prop is None else [prop]):
        return f"with the shim: violated {_names(_violated(a))}, expected {_only(prop)}"
    if word is not None and word not in a["error"]["message"]:
        return f'with the shim: verify_mismatch without "{word}" in its message'
    if plain.code != 0:
        return f"without the shim: {_exit(plain.code, b)}, expected 0"
    if _violated(b):
        return f"without the shim: violated {_names(_violated(b))}, expected none"
    return None


def judge_count(prop: str | None, count: Count, shim: Run, plain: Run) -> str | None:
    """Return why the control of `prop` does not work, or None when it works: both
    runs exit 0, neither violates a property other than `prop`, or any property
    when `prop` is None, and the run with the shim counts `prop` and the count's
    hazard against the run without it as `Count` and `Hazard` say."""
    for arm, run in (("with the shim", shim), ("without the shim", plain)):
        if len(run.records) != 1:
            return f"{arm}: {len(run.records)} records, expected 1"
        [record] = run.records
        if run.code != 0:
            return f"{arm}: {_exit(run.code, record)}, expected 0"
        others = [p for p in _violated(record) if p != prop]
        if others:
            return f"{arm}: violated {_names(others)}, expected {_only(prop)}"
    [a], [b] = shim.records, plain.records
    if prop is not None:
        got, clean = _count(a, prop), _count(b, prop)
        why = _compare(prop, got, clean, count.minimum, count.ratio)
        if why is not None:
            return why
    h = count.hazard
    if h is None:
        return None
    got, clean = _hazard(a, h), _hazard(b, h)
    return _compare(f"hazards.{h.block}.{h.field}", got, clean, h.minimum, h.ratio)


def _compare(name: str, got: int, clean: int, minimum: int, ratio: int) -> str | None:
    """Return why `got` of `name` with the shim and `clean` without it fall short
    of `minimum` and `ratio`, as `Count` says, or None when they do not."""
    if got < minimum:
        return f"with the shim: {name} {got}, expected at least {minimum}"
    if ratio == 0 and clean > 0:
        return f"without the shim: {name} {clean}, expected 0"
    if got < ratio * clean:
        return (
            f"with the shim: {name} {got}, expected at least {ratio} x {clean}"
            f" = {ratio * clean} without the shim"
        )
    return None


class KneeCounts(NamedTuple):
    """The counters of the shim's knee mode: the path calls under the root in
    flight now, those counted, those that waited, and the most in flight that a
    call saw, itself included."""

    inflight: int
    calls: int
    delayed: int
    peak: int


def read_knee(path: Path) -> KneeCounts:
    """Read the knee mode's counter file, the magic `PRNCKNE1` and then the four
    counters as 64-bit integers, 40 bytes in all, and raise ValueError for a file
    without the magic."""
    magic, *counts = struct.unpack_from("<8sqQQq", path.read_bytes())
    if magic != b"PRNCKNE1":
        raise ValueError(f"not a knee counter file: magic {magic!r}")
    return KneeCounts(*counts)


NO_FRONTIER = ("no reference", "noisy reference", "confounded at 1:")
"""The starts of an agent_scaling text that states no frontier at all."""

KneeVerdict = Literal["works", "does_not_work", "inconclusive"]


def judge_knee(
    k: int,
    knee: Mapping[str, Any] | None,
    plain: Mapping[str, Any] | None,
    counts: Mapping[int, Sequence[KneeCounts]],
) -> tuple[KneeVerdict, str]:
    """Return `works`, `does_not_work`, or `inconclusive`, and why, for the knee
    mode at `k`. `knee` and `plain` are the `agents` rows of `agent_scaling`, as
    `prism report --json` prints them, of the sweep with the knee mode and the
    sweep without it, None when a sweep gave none, and `counts` holds each knee
    job's counters by level. The knee shows when the sweep with the shim states
    the first level above `k` as `first_slow` and the highest level up to `k` as
    `last_good`, the shim delayed calls above `k` only, and the sweep without
    the shim states that first level or a higher one as `last_good`."""
    levels = sorted(counts)
    expected = min(n for n in levels if n > k)
    good = max(n for n in levels if n <= k)
    if knee is None or plain is None:
        arm = "knee" if knee is None else "plain"
        return "inconclusive", f"the {arm} arm gave no agents sweep"
    for arm, row in (("knee", knee), ("plain", plain)):
        if row["text"].startswith(NO_FRONTIER):
            return "inconclusive", f"the {arm} arm reads {row['text']}"
    for n in levels:
        delayed = sum(c.delayed for c in counts[n])
        if n <= k and delayed:
            where = f"at {n} agents/node, at or below K {k}"
            return "does_not_work", f"the shim delayed {delayed} calls {where}"
        if n > k and not all(c.delayed for c in counts[n]):
            why = f"a job at {n} agents/node, above K {k}, delayed no call"
            return "does_not_work", why
    # The scan stops before a hollow or confounded level, so none at or below
    # the expected level can be read either way.
    for arm, row in (("plain", plain), ("knee", knee)):
        level_at = {lvl["level"]: lvl for lvl in row["levels"]}
        for n in [n for n in levels if n <= expected]:
            lvl = level_at[n]
            if lvl["verdict"] == "hollow":
                return "inconclusive", (
                    f"the {arm} arm's level {n} is hollow: {lvl['ok_repeats']} of "
                    f"{lvl['repeats']} repeats count"
                )
            if lvl["confound"] is not None:
                why = f"the {arm} arm's level {n} is confounded: {lvl['confound']}"
                return "inconclusive", why
    if plain["last_good"] < expected:
        return "inconclusive", (
            f"without the shim the rule reads {plain['text']}, so the bed's own "
            "limit hides the knee; use a host with more free CPUs"
        )
    knee_at = {lvl["level"]: lvl for lvl in knee["levels"]}
    stated = (knee["first_slow"], knee["last_good"], knee["nonmonotonic"])
    if stated == (expected, good, False):
        return "works", (
            f"the knee shows: first_slow {expected} with the shim, last_good "
            f"{plain['last_good']} without it"
        )
    for n in [n for n in levels if n <= k]:
        if (verdict := knee_at[n]["verdict"]) != "pass":
            return "inconclusive", (
                f"the knee arm's level {n} is {verdict} with no delayed call, so "
                "noise moved it"
            )
    why = f"the knee arm reads {knee['text']}, expected first_slow {expected}"
    return "does_not_work", why


def _count(record: dict[str, Any], prop: str) -> int:
    return sum(s["violations"] for s in record["semantics"] if s["property"] == prop)


def _hazard(record: dict[str, Any], hazard: Hazard) -> int:
    phases = [p["hazards"] for p in record["phases"] if p["hazards"] is not None]
    return sum(h[hazard.block][hazard.field] for h in phases)


def _kind(record: dict[str, Any]) -> str | None:
    error = record["error"]
    return None if error is None else str(error["kind"])


def _exit(code: int, record: dict[str, Any]) -> str:
    kind = _kind(record)
    return f"exit {code}" if kind is None else f"exit {code} with {kind}"


def _violated(record: dict[str, Any]) -> list[str]:
    return sorted(s["property"] for s in record["semantics"] if s["violations"] > 0)


def _names(props: list[str]) -> str:
    return " and ".join(props) or "none"


def _only(prop: str | None) -> str:
    return "no property" if prop is None else f"{prop} only"


def _read_run(case: Path) -> Run:
    code = int((case / "code").read_text())
    paths = sorted((case / "out").glob("*.json"))
    return Run(code, [json.loads(p.read_text()) for p in paths])


def _cell(run: Run) -> str:
    """The run's exit code and, from its one record, each check as `<property>
    <violations> of <checked>` in record order."""
    if len(run.records) != 1:
        return f"exit {run.code}, {len(run.records)} records"
    checks = [
        f"{s['property']} {s['violations']} of {s['checked']}"
        for s in run.records[0]["semantics"]
    ]
    return ", ".join([f"exit {run.code}", *checks])


def main(argv: Sequence[str]) -> int:
    rows, failures, records = [], [], []
    for i in range(0, len(argv), 6):
        mode, column, token, rest, shim_case, plain_case = argv[i : i + 6]
        prop, expect = parse_row(column, token)
        shim, plain = _read_run(Path(shim_case)), _read_run(Path(plain_case))
        label = rest.replace("--set ", "")
        rows.append(f"| {mode} | {label} | {column} | {_cell(shim)} | {_cell(plain)} |")
        if isinstance(expect, Count):
            why = judge_count(prop, expect, shim, plain)
        else:
            word = None if expect is None else expect.word
            why = judge_row(prop, shim, plain, word)
        if why is not None:
            failures.append(f"{mode} {label} does not work: {why}")
        records += shim.records + plain.records
    if records:
        target, tool = records[0]["target"], records[0]["tool"]
        print(f"fs_type {target['fs_type']}, source_digest {tool['source_digest']}\n")
    print("| mode | scenario | property | with the shim | without the shim |")
    print("| --- | --- | --- | --- | --- |")
    print("\n".join(rows))
    for failure in failures:
        print(f"negative_controls.sh: the control {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
