# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`judge_attempts` returns every finding kind of the summary of `prism report
--plan`, and `untimed` leaves out of a list of finding kinds only `slow op`,
`degraded timing`, and `imbalanced`."""

import json
from pathlib import Path
from typing import get_args

import pytest
from support.verdicts import judge_attempts, untimed

from prism_bench import summary
from prism_bench.runner import run_job
from prism_bench.summary import FindingKind


@pytest.mark.integration
def test_judged_findings_keep_every_kind_and_untimed_drops_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With `summary.TAIL_RATIO` 1, so a phase's slowest op counts as `slow op`,
    and a spurious `work exhausted` added to each phase's findings, the findings
    of one `selftest.sleep` attempt that `judge_attempts` returns hold both, and
    `untimed` drops `slow op` and keeps `work exhausted`, so the two plan tests
    that compare `untimed` findings fail on it. Over every finding kind that the
    summary can give, `untimed` drops exactly `slow op`, `degraded timing`, and
    `imbalanced`. Its run and two reports took over 2 s under coverage on a
    loaded host, so it is an integration test."""
    params = {"ops": 5, "sleep_ns": 0}
    out = tmp_path / "out"
    assert run_job("selftest.sleep", str(tmp_path), params, out, environ={}) == 0
    capsys.readouterr()
    [path] = out.glob("*.json")
    assert json.loads(path.read_text())["status"] == "ok"
    hits = summary._phase_hits

    def exhausted(s: summary.Summary) -> list[summary._Hit]:
        planted = summary._Hit("work exhausted", None, "planted", 1, "planted")
        return [*hits(s), planted]

    monkeypatch.setattr(summary, "TAIL_RATIO", 1)
    monkeypatch.setattr(summary, "_phase_hits", exhausted)
    judged = judge_attempts(tmp_path, "selftest.sleep", 1, params, [path], capsys)
    kinds = list(get_args(FindingKind))

    assert (judged.findings, untimed(judged.findings)) == (
        ["few repeats", "slow op", "work exhausted"],
        ["few repeats", "work exhausted"],
    )
    assert untimed(kinds) == [
        k for k in kinds if k not in {"slow op", "degraded timing", "imbalanced"}
    ]
