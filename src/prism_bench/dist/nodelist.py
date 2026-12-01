# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Expand a SLURM hostlist, such as `gpu[001-004],cpu5`, into its host names."""

import itertools
import re

_NAME = re.compile(r"(?:[^\[\],]+|\[[^\[\]]+\])+")
_HOSTLIST = re.compile(rf"{_NAME.pattern}(?:,{_NAME.pattern})*")
_GROUP = re.compile(r"\[([^\[\]]+)\]")
_ITEM = re.compile(r"([0-9]+)(?:-([0-9]+))?")


def expand(hostlist: str) -> list[str]:
    """Return the hosts of a SLURM hostlist in order.

    Commas outside brackets separate names. A bracket group holds comma-separated
    numbers and `lo-hi` ranges, and a range pads each number with zeros to the width
    of its `lo` token. A name with several groups expands to every combination,
    with the first group varying slowest. Raises `ValueError` on a malformed list,
    such as an unclosed bracket, an empty item, or a descending range.
    """
    if _HOSTLIST.fullmatch(hostlist) is None:
        raise ValueError(f"malformed hostlist {hostlist!r}")
    return [host for name in _NAME.findall(hostlist) for host in _expand_name(name)]


def _expand_name(name: str) -> list[str]:
    pieces = _GROUP.split(name)  # literal, group, literal, ..., literal
    choices = [_expand_group(p) if i % 2 else [p] for i, p in enumerate(pieces)]
    return ["".join(combo) for combo in itertools.product(*choices)]


def _expand_group(group: str) -> list[str]:
    hosts: list[str] = []
    for item in group.split(","):
        match = _ITEM.fullmatch(item)
        if match is None:
            raise ValueError(f"malformed item {item!r} in [{group}]")
        lo, hi = match.groups()
        if hi is None:
            hosts.append(lo)
        elif int(lo) > int(hi):
            raise ValueError(f"descending range {item!r} in [{group}]")
        else:
            hosts.extend(f"{n:0{len(lo)}d}" for n in range(int(lo), int(hi) + 1))
    return hosts
