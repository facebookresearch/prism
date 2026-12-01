# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""What every kind of profile shares: `Profile`, a profile's name, version, and
public sources, `check_quantiles` and `size_at`, the rule of its quantile tables
and a value between two knots, `read_profiles`, which reads one kind's directory,
and `resolve`, which names the profile a param takes. The think profiles live in
`think.py` and the tree profiles in `reposhape.py`. Here live the mix profiles,
the count of each class of tool call, with `mix_block` and `mix_sequence`, which
plan an agent's calls from one, and the record profiles, the lengths of the steps
of public agent trajectories."""

from __future__ import annotations

import functools
import itertools
import math
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Final, Literal, TypeVar, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
    model_validator,
)

from prism_bench.errors import IoError
from prism_bench.source import read_shipped

PROFILE_DIR = Path(__file__).parent / "profiles"
"""The profiles installed with PRISM, one directory per kind."""

MIX_PROFILE_DIR = PROFILE_DIR / "mix"
"""The mix profiles installed with PRISM, one `<name>@<version>.json` file each."""

RECORD_PROFILE_DIR = PROFILE_DIR / "records"
"""The record profiles installed with PRISM, one `<name>@<version>.json` file
each."""

MixClass = Literal[
    "view", "search", "find", "list", "run", "test", "git", "edit", "other"
]
MIX_CLASSES: Final[tuple[MixClass, ...]] = get_args(MixClass)
"""The classes of tool call, in the order of every per-class list."""

Via = Literal["shell"]
"""How an agent makes a call: as a shell command."""

BLOCK = 100
"""The turns of one block of `mix_sequence`, which holds each class's share of
them to the nearest turn."""


class ProfileSource(BaseModel):
    """One public source a profile was derived from, as `NOTICE.md` credits it:
    a dataset or repository at a 40-hex commit, or a PyPI package at a version
    whose file has the sha256 `sha256`. Only the reviewed hosts and licenses pass: a
    source on another host or under another license adds them here in the change
    that ships it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str = Field(min_length=1)
    creator: str = Field(min_length=1)
    url: str = Field(pattern=r"^https://(huggingface\.co|github\.com|pypi\.org)/")
    revision: str = Field(min_length=1)
    sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    license: Literal["MIT", "BSD-3-Clause", "Apache-2.0 OR BSD-2-Clause", "CC-BY-4.0"]

    @model_validator(mode="after")
    def _pinned(self) -> ProfileSource:
        package = self.sha256 is not None and self.url.startswith("https://pypi.org/")
        if not package and not re.fullmatch("[0-9a-f]{40}", self.revision):
            raise ValueError(
                "a revision that is not a 40-hex commit needs a package on "
                "https://pypi.org/ with the sha256 of its file"
            )
        return self


class Profile(BaseModel):
    """The fields every profile file holds. `name` holds no `@`, which parts it
    from the version."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    name: str = Field(pattern="^[^@]+$")
    version: PositiveInt
    sources: tuple[ProfileSource, ...] = Field(min_length=1)


P = TypeVar("P", bound=Profile)


def check_quantiles(knots: Sequence[tuple[float, float]], unit: str) -> None:
    """Raise `ValueError` unless `knots` holds at least 2 `[p, <unit>]` pairs from
    p 0.0 to p 1.0, with p increasing and the values never decreasing."""
    ps = [p for p, _ in knots]
    if len(ps) < 2:
        raise ValueError("needs at least 2 quantiles")
    if ps[0] != 0.0:
        raise ValueError("the first quantile must be at p 0.0")
    if ps[-1] != 1.0:
        raise ValueError("the last quantile must be at p 1.0")
    if any(a >= b for a, b in itertools.pairwise(ps)):
        raise ValueError("p must increase")
    if any(a > b for (_, a), (_, b) in itertools.pairwise(knots)):
        raise ValueError(f"{unit} must not decrease")


def size_at(knots: Sequence[tuple[float, int]], u: float) -> float:
    """Return the value at probability `u` in [0, 1] of the `[p, bytes]` quantiles
    `knots`, whose log is linear in p between two knots."""
    (p0, s0), (p1, s1) = next(
        pair for pair in itertools.pairwise(knots) if u <= pair[1][0]
    )
    return math.exp(math.log(s0) + (u - p0) / (p1 - p0) * math.log(s1 / s0))


def read_profiles(directory: Path, model: type[P]) -> dict[str, P]:
    """Return the profiles of the `*.json` files of `directory` as `model`, by
    `<name>@<version>`, in name and version order. Raises `IoError` kind
    `io_error` if the listing or a read fails, or a file is not UTF-8. Raises
    `ValueError` `<kind> profile <file>: <reason>`, `<kind>` the directory's name,
    for the first file that is not a valid profile or whose name is not the
    `<name>@<version>` of its fields."""
    try:
        paths = [path for path in sorted(directory.iterdir()) if path.suffix == ".json"]
    except OSError as err:
        raise IoError(f"cannot read {directory}: {err.strerror or err}") from err
    profiles = []
    for path in paths:
        prefix = f"{directory.name} profile {path.name}"
        try:
            profile = model.model_validate_json(read_shipped(path))
        except ValidationError as err:
            first = err.errors()[0]
            reason = first["msg"].removeprefix("Value error, ")
            if first["loc"]:
                reason = ".".join(map(str, first["loc"])) + f": {reason}"
            raise ValueError(f"{prefix}: {reason}") from None
        if path.stem != f"{profile.name}@{profile.version}":
            raise ValueError(
                f"{prefix}: the file name must be {profile.name}@{profile.version}.json"
            )
        profiles.append(profile)
    profiles.sort(key=lambda p: (p.name, p.version))
    return {f"{p.name}@{p.version}": p for p in profiles}


def resolve(
    profiles: Mapping[str, Profile],
    param: str,
    value: str,
    builtin: tuple[str, ...] = (),
) -> str:
    """Return the profile that `value` of `param` names, as `<name>@<version>`: a
    name without a version takes the newest of `profiles`, and a value of
    `builtin` stays as it is. Raises `ValueError` `<param> <value> is not
    installed; installed: <builtin and profiles>` for any other value."""
    versions = [p.version for p in profiles.values() if p.name == value]
    if versions:
        value = f"{value}@{max(versions)}"
    if value not in builtin and value not in profiles:
        installed = ", ".join([*builtin, *profiles]) or "none"
        raise ValueError(f"{param} {value} is not installed; installed: {installed}")
    return value


class MixProfile(Profile):
    """A mix profile, the `prism.mix_profile/v1` document: `calls` counts the tool
    calls of its sources by class and by how the agent made them."""

    schema_: Literal["prism.mix_profile/v1"] = Field(alias="schema")
    calls: dict[MixClass, Annotated[dict[Via, PositiveInt], Field(min_length=1)]] = (
        Field(min_length=1)
    )


@functools.cache
def mix_profiles() -> dict[str, MixProfile]:
    """Return the installed mix profiles by `<name>@<version>`, in name and version
    order, read once per process from `MIX_PROFILE_DIR` by `read_profiles`, which
    names the first broken file."""
    return read_profiles(MIX_PROFILE_DIR, MixProfile)


def mix_block(profile: MixProfile) -> list[tuple[MixClass, Via]]:
    """Return the calls of one block of `BLOCK` turns, by class in `MIX_CLASSES`
    order. Each class and `Via` gets the whole part of its
    share of the block, and those with the largest remainders one more until the
    block is full, the earlier one first on a tie."""
    entries = [
        (cls, via)
        for cls in MIX_CLASSES
        for via in get_args(Via)
        if via in profile.calls.get(cls, {})
    ]
    calls = {(cls, via): profile.calls[cls][via] for cls, via in entries}
    total = sum(calls.values())
    counts = {e: calls[e] * BLOCK // total for e in entries}
    # sorted is stable, so entries with equal remainders keep their order.
    by_remainder = sorted(entries, key=lambda e: -(calls[e] * BLOCK % total))
    for e in by_remainder[: BLOCK - sum(counts.values())]:
        counts[e] += 1
    return [e for e in entries for _ in range(counts[e])]


def mix_sequence(profile: MixProfile, key: str, n: int) -> list[tuple[MixClass, Via]]:
    """Return the first `n` calls of the blocks for `key`: block b is `mix_block`
    shuffled by `random.Random(f"{key}:mix:{b}")`, so each whole block holds the
    profile's counts and a call's class never depends on `n`."""
    block = mix_block(profile)
    out: list[tuple[MixClass, Via]] = []
    for b in range(-(-n // BLOCK)):
        shuffled = block.copy()
        random.Random(f"{key}:mix:{b}").shuffle(shuffled)
        out.extend(shuffled)
    return out[:n]


class RecordProfile(Profile):
    """A record profile, the `prism.record_profile/v1` document: `quantiles` lists
    `[p, bytes]` knots of the distribution of record lengths, whole bytes above 0,
    by the rule of `check_quantiles`, and `n` counts the records they were taken
    from."""

    schema_: Literal["prism.record_profile/v1"] = Field(alias="schema")
    n: PositiveInt
    quantiles: tuple[tuple[float, PositiveInt], ...]

    @model_validator(mode="after")
    def _knots(self) -> RecordProfile:
        check_quantiles(self.quantiles, "bytes")
        return self


@functools.cache
def record_profiles() -> dict[str, RecordProfile]:
    """Return the installed record profiles by `<name>@<version>`, in name and
    version order, read once per process from `RECORD_PROFILE_DIR` by
    `read_profiles`, which names the first broken file."""
    return read_profiles(RECORD_PROFILE_DIR, RecordProfile)
