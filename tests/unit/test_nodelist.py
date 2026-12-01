# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""SLURM hostlist expansion: ranges, zero padding, several groups, and malformed
lists."""

import pytest

from prism_bench.dist.nodelist import expand


@pytest.mark.parametrize(
    ("hostlist", "expected"),
    [
        ("gpu[001-003,007],cpu5", ["gpu001", "gpu002", "gpu003", "gpu007", "cpu5"]),
        ("n[9-11]", ["n9", "n10", "n11"]),
        ("n[09-11]", ["n09", "n10", "n11"]),
        ("a[1-2]b[01-02]", ["a1b01", "a1b02", "a2b01", "a2b02"]),
        ("h1,h2", ["h1", "h2"]),
    ],
)
def test_expand_table(hostlist: str, expected: list[str]) -> None:
    assert expand(hostlist) == expected


@pytest.mark.parametrize(
    "hostlist", ["", "gpu[001-003", "gpu001]", "h1,,h2", "n[]", "n[1,,2]", "n[3-1]"]
)
def test_expand_rejects(hostlist: str) -> None:
    with pytest.raises(ValueError):
        expand(hostlist)
