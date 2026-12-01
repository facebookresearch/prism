# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The compact plans of `agent.session` over as many draws as the active hypothesis
profile makes: every step and think gap equals what `_plan` and `_think_gaps` draw,
and the arrays take 2 bytes per pick up to 65,536 files and 4 above, 1 byte per
edit, the note, and 8 bytes per gap when the gaps can be above 0."""

from hypothesis import assume, given
from hypothesis import strategies as st

from prism_bench.scenarios.agent import (
    AgentSessionParams,
    _compact_plan,
    _plan,
    _think_gaps,
)


@given(
    num_files=st.integers(min_value=2, max_value=200)
    | st.sampled_from([65_536, 65_537, 70_000]),
    search_files=st.integers(min_value=0, max_value=8),
    edit_files=st.integers(min_value=0, max_value=4),
    note_size=st.integers(min_value=64, max_value=1024),
    zipf_s=st.sampled_from([0.0, 0.5, 1.2]),
    share=st.sampled_from(["private", "file"]),
    seed=st.integers(min_value=-(2**31), max_value=2**31),
    g=st.integers(min_value=0, max_value=2047),
    iterations=st.integers(min_value=1, max_value=8),
    think_ms=st.sampled_from([0.0, 0.5, 60_000.0]),
)
def test_compact_equals_plan(
    num_files: int,
    search_files: int,
    edit_files: int,
    note_size: int,
    zipf_s: float,
    share: str,
    seed: int,
    g: int,
    iterations: int,
    think_ms: float,
) -> None:
    assume(search_files + edit_files <= num_files)
    assume(zipf_s == 0 or share == "private")
    params = AgentSessionParams.model_validate(
        {
            "num_files": num_files,
            "total_bytes": num_files,
            "search_files": search_files,
            "edit_files": edit_files,
            "note_size": note_size,
            "zipf_s": zipf_s,
            "share": share,
            "seed": seed,
            "iterations": iterations,
            "think_ms": think_ms,
        }
    )
    plan = _compact_plan(params, g)
    want = [_plan(params, g, s) for s in range(iterations)]
    assert plan.picks.tolist() == [
        k for w in want for k in w.search + [e for e, _ in w.edits]
    ]
    assert plan.payload_ids.tolist() == [j for w in want for _, j in w.edits]
    assert plan.notes.tobytes() == b"".join(w.note for w in want)
    gaps = [0] * iterations if plan.gaps is None else plan.gaps.tolist()
    assert gaps == _think_gaps(params, g)
    pick = 2 if num_files <= 65_536 else 4
    gap = 8 if think_ms else 0
    per_step = pick * (search_files + edit_files) + edit_files + note_size + gap
    held = plan.picks.nbytes + plan.payload_ids.nbytes + plan.notes.nbytes
    held += 0 if plan.gaps is None else len(plan.gaps) * plan.gaps.itemsize
    assert held == iterations * per_step
