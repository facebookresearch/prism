# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`ChildTally.finish` over random readings of /proc/self/io, as many as the active
hypothesis profile draws: when the second reading is the first plus the children's
IO plus the rank's own, `finish` returns exactly the children's IO, and when the
rank's own exceeds a counter's rise, it returns none."""

from hypothesis import assume, given
from hypothesis import strategies as st

from prism_bench.record import ChildIo
from prism_bench.scenarios.child import ChildTally

NAMES = list(ChildIo.model_fields)
COUNTS = st.integers(min_value=0, max_value=2**40)


def proc_io(counters: dict[str, int]) -> bytes:
    return "".join(f"{name}: {counters[name]}\n" for name in NAMES).encode()


@given(
    before=st.fixed_dictionaries(dict.fromkeys(NAMES, COUNTS)),
    child=st.fixed_dictionaries(
        dict.fromkeys(NAMES, st.integers(min_value=-(2**20), max_value=2**40))
    ),
    tally=st.builds(
        ChildTally,
        pipe_bytes=COUNTS,
        own_rchar=COUNTS,
        own_reads=COUNTS,
        own_writes=COUNTS,
    ),
)
def test_finish_returns_the_childrens_io(
    before: dict[str, int], child: dict[str, int], tally: ChildTally
) -> None:
    first = proc_io(before)
    own = {
        "rchar": len(first) + tally.own_rchar + tally.pipe_bytes,
        "wchar": tally.pipe_bytes,
        "syscr": 1 + tally.own_reads,
        "syscw": tally.own_writes,
    }
    after = {n: before[n] + child[n] + own.get(n, 0) for n in NAMES}
    assume(min(after.values()) >= 0)  # no kernel counter is below 0

    io = tally.finish((first, proc_io(after))).io

    assert io == (ChildIo(**child) if min(child.values()) >= 0 else None)
