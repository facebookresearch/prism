# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The smoke job of `.github/workflows/ci.yml`: `tests/fixtures/smoke_params.json`
holds short, valid params for every registered scenario, and `tools/smoke.py` runs
them as the jobs of one plan and fails unless the plan expands, every run writes one
record with status `ok` whose phase windows pass its rules, `prism launch` exits
with the code that record's end gives, and the report judges the plan a pass."""

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import smoke

from prism_bench.cli import parse_param
from prism_bench.runner import validate_model
from prism_bench.scenarios import REGISTRY, load_scenario

ROWS = json.loads(smoke.PARAMS.read_text())


def test_one_row_per_registered_scenario() -> None:
    """Each registered scenario has a row of its own name, and each mode row names a
    registered scenario before its `@`."""
    assert sorted(n for n in ROWS if "@" not in n) == sorted(REGISTRY), (
        "give each registered scenario one row in tests/fixtures/smoke_params.json"
    )
    assert {smoke.scenario_of(n) for n in ROWS} <= REGISTRY.keys()


def test_a_mode_row_runs_the_scenario_before_its_at(tmp_path: Path) -> None:
    rows = {"workflow.git_clone@status": {"mode": "status"}, "data.read": {}}
    jobs = smoke.plan_doc(rows, tmp_path)["jobs"]
    assert [(j["name"], j["scenario"]) for j in jobs] == [
        ("workflow.git_clone@status", "workflow.git_clone"),
        ("data.read", "data.read"),
    ]


SHORT_DURATIONS = (None, 1, 2)
"""The `duration_s` values a smoke row may give, null for fixed work."""


@pytest.mark.parametrize("name", sorted(ROWS))
def test_row_is_short(name: str) -> None:
    """A time-based phase stops within 2 s or runs fixed work, and an `events`
    scenario runs one event."""
    cls = load_scenario(smoke.scenario_of(name))
    params = validate_model(cls.Params, ROWS[name], f"smoke params for {name}")
    assert getattr(params, "duration_s", None) in SHORT_DURATIONS
    assert getattr(params, "events", 1) == 1


def test_agents_md_states_the_short_row_rule() -> None:
    """AGENTS.md states the rule of `test_row_is_short` as the test asserts it."""
    agents = (Path(__file__).resolve().parents[2] / "AGENTS.md").read_text()
    rule = "has a `duration_s` other than 1, 2, or null, or an `events` other than 1"
    assert (SHORT_DURATIONS, rule in agents) == ((None, 1, 2), True)


END = "0 of 1 runs failed, prism report exit 0"
"""The last line of a smoke run that passes."""


@pytest.mark.parametrize(
    ("phases", "lines"),
    [
        (
            [
                {"name": "read", "cache": {"missing": 0}},
                {"name": "write", "cache": {"missing": None}},
                {"name": "next", "cache": {}},
                {"name": "other", "cache": None},
                {"name": "last"},
            ],
            [],
        ),
        (
            [
                {
                    "name": "read",
                    "cache": {
                        "missing": 2,
                        "missing_first": "listdir of /target/gone raised ENOENT",
                    },
                },
                {"name": "next", "cache": {"missing": 1}},
            ],
            [
                (
                    "phase read: cache preparation found 2 named paths missing, "
                    "first listdir of /target/gone raised ENOENT"
                ),
                "phase next: cache preparation found 1 named path missing",
            ],
        ),
    ],
)
def test_missing_paths(phases: list[dict[str, Any]], lines: list[str]) -> None:
    """Only a positive count of missing paths produces a line."""
    assert smoke.missing_paths({"phases": phases}) == lines


@pytest.mark.integration
@pytest.mark.parametrize(
    ("params", "bad_record", "lines", "last"),
    [
        pytest.param({"ops": 2}, False, [], END, id="ok"),
        pytest.param(
            {"ops": 2, "fail_rank": 1},
            False,
            ["exit 4, status failed"],
            "1 of 1 runs failed, prism report exit 5",
            id="failed-record",
        ),
        pytest.param(
            {"ops": 2, "require": ["fio"]},
            False,
            ["exit 3, status skipped"],
            "1 of 1 runs failed, prism report exit 5",
            id="skipped-record",
        ),
        pytest.param({"ops": -1}, False, [], "prism plan expand exit 2", id="no-plan"),
        pytest.param(
            {"ops": 2},
            True,
            [],
            "0 of 1 runs failed, prism report exit 2",
            id="report-fails",
        ),
    ],
)
def test_smoke_verdict(
    params: dict[str, Any],
    bad_record: bool,
    lines: list[str],
    last: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run fails unless it writes one record with status `ok`, so a missing tool,
    fio here with nothing on `PATH`, fails it, and the report judges the plan
    inconclusive and exits 5, since its one job has no `ok` record. Params that the
    plan cannot expand fail before any run. The ranks start through
    `sys.executable`, which needs no `PATH`."""
    monkeypatch.setenv("PATH", str(tmp_path))
    rows = tmp_path / "rows.json"
    # A loaded host wakes a sleep late by more than the default 100 us tolerance,
    # and the smoke verdict, not the sleep's accuracy, is under test.
    rows.write_text(json.dumps({"selftest.sleep": {"tolerance_ns": 10**9, **params}}))
    if bad_record:
        (tmp_path / "out" / "records").mkdir(parents=True)
        (tmp_path / "out" / "records" / "bad.json").write_text("{}")
    argv = ["--target", str(tmp_path / "t"), "--out", str(tmp_path / "out")]
    assert smoke.main([*argv, "--params", str(rows)]) == (last != END)
    out = capsys.readouterr().out.splitlines()
    assert ([line for line in lines if line not in out], out[-1]) == (
        [],
        f"smoke: {last}",
    )


def test_two_records_fail_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run that writes two records fails, both ok, since one record says how one
    run ended. A stand-in for `prism` writes them and exits 0."""
    stub = tmp_path / "prism.py"
    stub.write_text(
        "import pathlib, sys\n"
        "if 'run' in sys.argv:\n"
        "    out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "    for name in ('a', 'b'):\n"
        "        (out / f'{name}.json').write_text('{\"status\": \"ok\"}')\n"
    )
    monkeypatch.setattr(smoke, "PRISM", [sys.executable, str(stub)])
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps({"selftest.sleep": {}}))
    argv = ["--target", str(tmp_path / "t"), "--out", str(tmp_path / "out")]
    assert smoke.main([*argv, "--params", str(rows)]) == 1
    assert capsys.readouterr().out.splitlines()[1] == "exit 0, 2 records"


def test_a_launch_that_fails_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A run fails when `prism launch` exits nonzero, though it wrote one record with
    status `ok`, as when a rank fails after rank 0 has written the record. A
    stand-in for `prism` writes the record and exits 1."""
    stub = tmp_path / "prism.py"
    stub.write_text(
        "import pathlib, sys\n"
        "if 'run' in sys.argv:\n"
        "    out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
        '    (out / \'a.json\').write_text(\'{"status": "ok", "error": null}\')\n'
        "    sys.exit(1)\n"
    )
    monkeypatch.setattr(smoke, "PRISM", [sys.executable, str(stub)])
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps({"selftest.sleep": {}}))
    argv = ["--target", str(tmp_path / "t"), "--out", str(tmp_path / "out")]
    assert smoke.main([*argv, "--params", str(rows)]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert (lines[0].split()[:2], lines[1]) == (
        ["selftest.sleep", "FAIL"],
        "exit 1, status ok",
    )


@pytest.mark.parametrize(
    ("record", "code", "problem"),
    [
        ({"status": "ok", "error": None}, 0, ""),
        (
            {"status": "ok", "error": None},
            1,
            "prism launch exited 1, where the record's end gives exit 0",
        ),
        ({"status": "failed", "error": {"kind": "io_error"}}, 4, ""),
        (
            {"status": "failed", "error": {"kind": "io_error"}},
            0,
            "prism launch exited 0, where the record's end gives exit 4",
        ),
        ({"status": "skipped", "error": {"kind": "missing_dependency"}}, 3, ""),
        (None, 2, ""),
    ],
)
def test_exit_problem(record: dict[str, Any] | None, code: int, problem: str) -> None:
    assert smoke.exit_problem(record, code) == problem


def _record(
    per_rank: list[tuple[int, int]],
    spans_ns: float,
    kind: str = "measured",
    directions: dict[str, Any] | None = None,
    revisit: dict[str, Any] | None = None,
    phase: tuple[str, str] = ("checkpoint.torch_save", "save"),
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return an `ok` record of the scenario and phase that `phase` names, with
    `params`, whose rank r has the `(ops, duration_ns)` of `per_rank[r]` and whose
    op spans sum to `spans_ns`."""
    n = sum(ops for ops, _ in per_rank)
    return {
        "status": "ok",
        "scenario": phase[0],
        "params": params or {},
        "phases": [
            {
                "name": phase[1],
                "kind": kind,
                "window": None,
                "latency": {"n": n, "mean_ns": spans_ns / n if n else None},
                "directions": directions,
                "revisit": revisit,
                "per_rank": [
                    {"rank": r, "ops": ops, "duration_ns": d}
                    for r, (ops, d) in enumerate(per_rank)
                ],
            }
        ],
    }


def _windowed(idle_ns: int) -> dict[str, Any]:
    """Return an `ok` record with one window: phase `append`, where rank 0 runs 200
    ops of 0.5 ms in 300 ms and rank 1 none in `idle_ns`, and its co-phases
    `seal`, 5 ops of 38 ms on rank 0, `poll`, 3,000 ops of 0.1 ms on rank 1, and
    `retry`, with no op and so no mean."""

    def phase(name: str, ops: tuple[int, int], mean_ns: float | None) -> dict[str, Any]:
        return {
            "name": name,
            "kind": "measured",
            "window": None if name == "append" else "append",
            "latency": {"n": sum(ops), "mean_ns": mean_ns},
            "directions": None,
            "revisit": None,
            "per_rank": [
                {"rank": r, "ops": n, "duration_ns": d}
                for r, (n, d) in enumerate(zip(ops, (300_000_000, idle_ns)))
            ],
        }

    return {
        "status": "ok",
        "scenario": "swarm.eventlog",
        "params": {},
        "phases": [
            phase("append", (200, 0), 500_000),
            phase("seal", (5, 0), 38_000_000),
            phase("poll", (0, 3000), 100_000),
            phase("retry", (0, 0), None),
        ],
    }


def _paced(co: str, read_ns: float = 290_000) -> dict[str, Any]:
    """Return an `ok` record with one window: phase `race`, where rank 1 runs 1,000
    ops of `read_ns` each in 300 ms and ranks 0 and 2 none, in 400 ms and 600 ms,
    and its co-phase `co`, where rank 0 runs 20 ops of 1 ms, so rank 0 spends 380 ms
    outside its spans."""

    def phase(name: str, ops: tuple[int, ...], mean_ns: float) -> dict[str, Any]:
        durations = (400_000_000, 300_000_000, 600_000_000)
        return {
            "name": name,
            "kind": "measured",
            "window": None if name == "race" else "race",
            "latency": {"n": sum(ops), "mean_ns": mean_ns},
            "directions": None,
            "revisit": None,
            "per_rank": [
                {"rank": r, "ops": n, "duration_ns": d}
                for r, (n, d) in enumerate(zip(ops, durations))
            ],
        }

    return {
        "status": "ok",
        "scenario": "swarm.board",
        "params": {},
        "phases": [phase("race", (0, 1000, 0), read_ns), phase(co, (20, 0, 0), 1e6)],
    }


IDLE = (
    "phase save: rank 1 completed no op in {} ms, {} ms past the longest working rank"
)
PACED_IDLE = (
    "phase race+{}: rank 2 completed no op in 600.0 ms, 200.0 ms past the longest "
    "working rank"
)
OUTSIDE = "phase save: working ranks spent {} ms of {} ms outside op spans, above {} ms"


@pytest.mark.parametrize(
    ("record", "lines"),
    [
        pytest.param(
            _record([(1, 3_630_764), (0, 53_630_764)], 3_500_000),
            [],
            id="idle-at-floor",
        ),
        pytest.param(
            _record([(1, 3_630_764), (0, 53_630_765)], 3_500_000),
            [IDLE.format("53.6", "50.0")],
            id="idle-past-floor",
        ),
        pytest.param(
            _record([(1, 2_000_000_000), (0, 2_100_000_000)], 2_000_000_000),
            [],
            id="idle-at-share",
        ),
        pytest.param(
            _record([(1, 2_000_000_000), (0, 2_100_000_001)], 2_000_000_000),
            [IDLE.format("2,100.0", "100.0")],
            id="idle-past-share",
        ),
        pytest.param(
            _record([(20, 234_400_000), (0, 234_400_000)], 234_000_000),
            [],
            id="partner-ends-with-worker",
        ),
        pytest.param(
            _record([(1, 868_750_000), (1, 868_750_000)], 1_736_370_000),
            [],
            id="outside-under-share",
        ),
        pytest.param(
            _record([(1, 868_750_000), (1, 868_750_000)], 1_617_500_000),
            [OUTSIDE.format("120.0", "1,737.5", "86.9")],
            id="outside-over-share",
        ),
        pytest.param(
            _record([(2000, 1_000_000_000)], 800_000_000),
            [],
            id="outside-under-op-share",
        ),
        pytest.param(
            _record([(11, 150_000_009)], 100_000_009),
            [],
            id="outside-at-the-slack",
        ),
        pytest.param(
            _record([(2000, 1_000_000_000)], 799_999_999),
            [OUTSIDE.format("200.0", "1,000.0", "200.0")],
            id="outside-over-op-share",
        ),
        pytest.param(
            _record([(1, 1_000_000_000), (0, 1_545_248_710)], 0),
            [
                IDLE.format("1,545.2", "545.2"),
                OUTSIDE.format("1,000.0", "1,000.0", "50.0"),
            ],
            id="both-rules",
        ),
        pytest.param(
            _record([(1, 1_000_000_000), (1, 2_000_000_000), (0, 2_100_000_000)], 3e9),
            [],
            id="longest-working-rank-sets-W",
        ),
        pytest.param(
            _record(
                [(9, 1_000_000_000), (9, 1_000_000_000)],
                1_503_160_000,
                directions={"write": {}},
            ),
            [],
            id="fio-leaves-out-ramp-time",
        ),
        pytest.param(
            _record(
                [(20, 400_000_000), (20, 400_000_000)],
                200_000,
                revisit={"interval_s": 0.05},
            ),
            [],
            id="revisit-sleeps-to-due-times",
        ),
        pytest.param(
            _record([(1, 3_630_764), (0, 1_545_248_710)], 0, kind="warmup"),
            [],
            id="warmup",
        ),
        pytest.param(
            _record([(0, 1_000_000), (0, 1_545_248_710)], 0), [], id="every-rank-idle"
        ),
        pytest.param(_windowed(305_000_000), [], id="co-phases-fill-the-window"),
        pytest.param(
            _windowed(900_000_000),
            [
                (
                    "phase append+seal+poll+retry: working ranks spent 610.0 ms of "
                    "1,200.0 ms outside op spans, above 320.5 ms"
                )
            ],
            id="window-outside-co-phase-spans",
        ),
        pytest.param(
            _record(
                [(0, 259_000_000), (5, 260_100_000)],
                3_000_000,
                phase=("swarm.board", "visibility"),
            ),
            [],
            id="lockstep-round-steps-fill-the-window",
        ),
        pytest.param(
            _record(
                [(0, 259_000_000), (5, 260_100_000)],
                3_000_000,
                phase=("swarm.board", "race"),
            ),
            [
                (
                    "phase race: working ranks spent 257.1 ms of 260.1 ms outside "
                    "op spans, above 50.0 ms"
                )
            ],
            id="unpaced-phase-of-a-lockstep-scenario",
        ),
        pytest.param(
            _record(
                [(4, 500_000_000), (4, 500_000_000)],
                400_000_000,
                phase=("workflow.python_import", "import"),
                params={"herd": True},
            ),
            [],
            id="lockstep-herd-imports",
        ),
        pytest.param(
            _record(
                [(4, 500_000_000), (4, 500_000_000)],
                400_000_000,
                phase=("workflow.python_import", "import"),
                params={"herd": False},
            ),
            [
                (
                    "phase import: working ranks spent 600.0 ms of 1,000.0 ms "
                    "outside op spans, above 50.0 ms"
                )
            ],
            id="imports-without-herd",
        ),
        pytest.param(
            _paced("race-publish"),
            [PACED_IDLE.format("race-publish")],
            id="paced-co-phase-leaves-out-its-writer",
        ),
        pytest.param(
            _paced("race-publish", read_ns=100_000),
            [
                PACED_IDLE.format("race-publish"),
                (
                    "phase race+race-publish: working ranks spent 200.0 ms of "
                    "300.0 ms outside op spans, above 100.0 ms"
                ),
            ],
            id="paced-co-phase-keeps-its-readers",
        ),
        pytest.param(
            _paced("publish"),
            [
                PACED_IDLE.format("publish"),
                (
                    "phase race+publish: working ranks spent 390.0 ms of 700.0 ms "
                    "outside op spans, above 102.0 ms"
                ),
            ],
            id="unpaced-co-phase-keeps-both-rules",
        ),
    ],
)
def test_window_faults(record: dict[str, Any], lines: list[str]) -> None:
    """An idle rank ends within the slack of the longest working rank, and the
    working ranks spend at most the slack outside op spans, the slack being
    max(50 ms, x / 20) of the time x it bounds, and for rule (b) at least 0.1 ms
    for each op. Rule (b) skips a phase fio timed, a revisit phase, and a phase
    that runs in lockstep rounds under its params, as `swarm.board` visibility
    does and its race does not, and leaves out the paced co-phase `race-publish`
    and its writer, whose ops are all there, while it still reads the readers of
    `race` and rule (a) reads every rank. Neither rule reads a warmup phase or a
    phase with no working rank. A lead and its co-phases are one window, where a
    rank works when it has ops in any of them and every phase's spans count. A
    rank whose 11 ops span 100,000,009 ns of its 150,000,009 ns is outside them
    exactly the 50 ms slack, though the float mean times 11 gives
    100000008.99999999 ns of spans, and rule (b) reads it as at the slack."""
    assert smoke.window_faults(record) == lines


def test_lockstep_phases_are_the_rounds_of_the_timing_protocol() -> None:
    """`LOCKSTEP_PHASES` holds each phase, with the params it needs, that the first
    sentence of Lockstep rounds between ops in docs/timing-protocol.md names, so
    rule (b) leaves out each phase whose round steps that section lets sit between
    ops, and no other. `X` phase `Y` names phase Y of X under any params, and `X`
    alone, or `X` with `K=V` read as `--set K=V` reads it, the one phase that X
    declares under those params."""
    text = (smoke.ROOT / "docs" / "timing-protocol.md").read_text()
    section = text.split("## Lockstep rounds between ops\n\n", 1)[1]
    listed = section.split(" run their ops in rounds", 1)[0]
    named: dict[tuple[str, str], dict[str, Any]] = {}
    for name, phase, setting in re.findall(
        r"`([a-z]+\.[a-z_]+)`(?: phase `([a-z_-]+)`)?(?: with `([^`]+)`)?", listed
    ):
        params = dict([parse_param(setting)]) if setting else {}
        if not phase:
            cls = load_scenario(name)
            [spec] = cls().phases(validate_model(cls.Params, params, name))
            phase = spec.name
        named[(name, phase)] = params
    assert named == {k: row.params for k, row in smoke.LOCKSTEP_PHASES.items()}


@pytest.mark.parametrize(
    ("idle_ns", "code", "faults"),
    [
        pytest.param(
            1_545_248_710,
            1,
            [IDLE.format("1,545.2", "1,541.6")],
            id="import-in-window",
        ),
        pytest.param(49_886, 0, [], id="import-in-setup"),
    ],
)
def test_idle_rank_window_fails_the_run(
    idle_ns: int,
    code: int,
    faults: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The `checkpoint.torch_save` run in which the non-writer imported torch inside
    its window fails, though its one record is `ok`: the idle rank's 1.5 s window
    sets `wall_ns`. A stand-in for `prism` writes the record and exits 0."""
    record = _record([(1, 3_630_764), (0, idle_ns)], 3_500_000)
    stub = tmp_path / "prism.py"
    stub.write_text(
        "import pathlib, sys\n"
        "if 'run' in sys.argv:\n"
        "    out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
        f"    (out / 'a.json').write_text({json.dumps(record)!r})\n"
    )
    monkeypatch.setattr(smoke, "PRISM", [sys.executable, str(stub)])
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps({"checkpoint.torch_save": {}}))
    argv = ["--target", str(tmp_path / "t"), "--out", str(tmp_path / "out")]
    assert smoke.main([*argv, "--params", str(rows)]) == code
    out = capsys.readouterr().out.splitlines()
    verdict = "FAIL" if code else "ok  "
    assert out[0].startswith(f"checkpoint.torch_save      {verdict} ")
    assert out[1:-1] == [f"  {line}" for line in faults]
    assert out[-1] == f"smoke: {code} of 1 runs failed, prism report exit 0"
