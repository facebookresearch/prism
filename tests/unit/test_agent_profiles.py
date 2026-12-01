# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Mix and record profiles: the shipped profiles, their frozen bytes, and their
blocks and quantiles, the profile rules, `mix_block` and `mix_sequence` against
known answers, a draw between two quantiles, and how a param names a profile."""

import errno
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_args

import pytest
from support.profiles import SOURCE

from prism_bench.cli import main
from prism_bench.scenarios import think
from prism_bench.scenarios.agent_profiles import (
    MIX_CLASSES,
    MIX_PROFILE_DIR,
    RECORD_PROFILE_DIR,
    MixClass,
    MixProfile,
    RecordProfile,
    mix_block,
    mix_profiles,
    mix_sequence,
    read_profiles,
    record_profiles,
    resolve,
    size_at,
)

PROFILE_SHA256 = {
    "bash-only@1.json": (
        "7744fbec9a067542df96999a7eb034c0d1797d7cbf253e1ee4e3d6ddb7031a08"
    ),
    "swe-agent-steps@1.json": (
        "8e20b95813b55bbf6e8c7357ab27bbb1145cd65942659f0474874aa1bec5eba8"
    ),
}
"""The sha256 of every released mix and record profile, which never changes."""

STEPS = 2_115_623
"""The steps of the 80,036 trajectories of SWE-agent-trajectories."""
STEP_KNOTS = [82, 379, 1016, 4907, 7396, 387814]
"""The bytes of `swe-agent-steps@1` at p 0, 0.1, 0.5, 0.9, 0.99, and 1."""

SHARES = {
    "view": 3409,
    "test": 2000,
    "search": 1266,
    "run": 917,
    "edit": 826,
    "find": 440,
    "list": 376,
    "git": 132,
    "other": 634,
}
"""Shell calls per class in hundredths of a percent, whose block takes 3 turns
from the largest remainders."""


def mix_doc(calls: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Return a `prism.mix_profile/v1` document `t@1` of `calls`."""
    return {
        "schema": "prism.mix_profile/v1",
        "name": "t",
        "version": 1,
        "sources": [SOURCE],
        "calls": calls,
    }


def shell(calls: dict[str, int]) -> MixProfile:
    """Return a profile of `calls` shell calls of each class."""
    return MixProfile.model_validate(
        mix_doc({cls: {"shell": n} for cls, n in calls.items()})
    )


def test_mix_classes_order() -> None:
    assert get_args(MixClass) == MIX_CLASSES
    assert MIX_CLASSES == (
        "view",
        "search",
        "find",
        "list",
        "run",
        "test",
        "git",
        "edit",
        "other",
    )


def test_released_profiles_frozen() -> None:
    files = sorted(
        [*MIX_PROFILE_DIR.glob("*.json"), *RECORD_PROFILE_DIR.glob("*.json")]
    )
    digests = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert digests == PROFILE_SHA256


@pytest.fixture
def think_profile_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Path, Path]]:
    directory = shutil.copytree(think.THINK_PROFILE_DIR, tmp_path / "think")
    monkeypatch.setattr(think, "THINK_PROFILE_DIR", directory)
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        "schema: prism.plan/v1\n"
        "name: think-profile\n"
        "intent: Check the installed think profile.\n"
        "targets: {scratch: /tmp}\n"
        "jobs:\n"
        "  - name: agents\n"
        "    scenario: agent.session\n"
        "    target: scratch\n"
        "    ranks: 1\n"
        "    params: {think_dist: profile, think_profile: public-openhands@1}\n",
        encoding="utf-8",
    )
    think.think_profiles.cache_clear()
    try:
        yield plan, directory / "public-openhands@1.json"
    finally:
        think.think_profiles.cache_clear()


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        pytest.param("missing", "No such file or directory", id="missing"),
        pytest.param(errno.EACCES, "Permission denied", id="eacces"),
        pytest.param(errno.EIO, "Input/output error", id="eio"),
        pytest.param(
            "utf8",
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
            id="utf8",
        ),
    ],
)
def test_plan_think_profile_read_fault(
    think_profile_plan: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str | int,
    reason: str,
) -> None:
    plan, profile = think_profile_plan
    if fault == "missing":
        profile.unlink()
        profile.symlink_to(profile.parent / "missing")
    elif fault == "utf8":
        profile.write_bytes(b"\xff\n")
    elif isinstance(fault, int):
        opening = Path.open

        def open_profile(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if path == profile and "r" in mode:
                raise OSError(fault, os.strerror(fault), str(path))
            return opening(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_profile)

    assert main(["plan", "validate", str(plan), "--json"]) == 4
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "io_error",
            "message": f"cannot read {profile}: {reason}",
            "rank": None,
            "details": [],
        }
    }


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        pytest.param(
            "unreadable",
            "Permission denied",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root can list mode 000"
            ),
        ),
        ("missing", "No such file or directory"),
    ],
)
def test_plan_think_profile_directory_fault(
    think_profile_plan: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str,
    reason: str,
) -> None:
    plan, profile = think_profile_plan
    if fault == "unreadable":
        directory = profile.parent
        os.chmod(directory, 0)
    else:
        directory = tmp_path / "missing"
        monkeypatch.setattr(think, "THINK_PROFILE_DIR", directory)

    try:
        assert main(["plan", "validate", str(plan), "--json"]) == 4
        assert json.loads(capsys.readouterr().out) == {
            "error": {
                "kind": "io_error",
                "message": f"cannot read {directory}: {reason}",
                "rank": None,
                "details": [],
            }
        }
    finally:
        if fault == "unreadable":
            os.chmod(directory, 0o755)


def test_plan_healthy_think_profile(
    think_profile_plan: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    plan, _ = think_profile_plan
    assert main(["plan", "validate", str(plan), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True


def test_shipped_mix_profiles() -> None:
    mix_profiles.cache_clear()
    assert list(mix_profiles()) == ["bash-only@1"]
    blocks = {k: list(Counter(mix_block(p)).items()) for k, p in mix_profiles().items()}
    assert blocks == {
        "bash-only@1": [
            (("view", "shell"), 35),
            (("search", "shell"), 13),
            (("find", "shell"), 5),
            (("list", "shell"), 4),
            (("run", "shell"), 8),
            (("test", "shell"), 21),
            (("git", "shell"), 1),
            (("edit", "shell"), 8),
            (("other", "shell"), 5),
        ],
    }


def test_mix_block_largest_remainder() -> None:
    """The floors sum to 97, and list, search, and find hold the largest
    remainders, 0.76, 0.66, and 0.40."""
    assert list(Counter(mix_block(shell(SHARES))).items()) == [
        (("view", "shell"), 34),
        (("search", "shell"), 13),
        (("find", "shell"), 5),
        (("list", "shell"), 4),
        (("run", "shell"), 9),
        (("test", "shell"), 20),
        (("git", "shell"), 1),
        (("edit", "shell"), 8),
        (("other", "shell"), 6),
    ]


def test_mix_block_tie_by_entry_order() -> None:
    counts = Counter(mix_block(shell({"find": 1, "view": 1, "search": 1})))
    assert [(cls, via, n) for (cls, via), n in counts.items()] == [
        ("view", "shell", 34),
        ("search", "shell", 33),
        ("find", "shell", 33),
    ]


def test_mix_sequence_known_answer() -> None:
    mix = shell(SHARES)
    first = [cls for cls, _ in mix_sequence(mix, "0:0", 12)]
    assert first == [
        "test",
        "view",
        "view",
        "view",
        "view",
        "view",
        "run",
        "edit",
        "edit",
        "run",
        "test",
        "run",
    ]
    assert [cls for cls, _ in mix_sequence(mix, "0:1", 4)] == [
        "test",
        "run",
        "other",
        "view",
    ]
    calls = mix_sequence(mix, "0:0", 250)
    assert [cls for cls, _ in calls[:12]] == first
    assert [cls for cls, _ in calls[100:104]] == ["run", "search", "test", "search"]
    block = Counter(mix_block(mix))
    assert Counter(calls[:100]) == Counter(calls[100:200]) == block
    assert calls[:100] != calls[100:200]
    assert len(calls) == 250


@pytest.mark.parametrize(
    ("doc", "reason"),
    [
        (
            {"calls": {}},
            "calls: Dictionary should have at least 1 item after validation, not 0",
        ),
        (
            {"calls": {"view": {}}},
            "calls.view: Dictionary should have at least 1 item after validation, not 0",
        ),
        (
            {"calls": {"view": {"shell": 0}}},
            "calls.view.shell: Input should be greater than 0",
        ),
        (
            {"calls": {"read": {"shell": 1}}},
            (
                "calls.read.[key]: Input should be 'view', 'search', 'find', 'list', "
                "'run', 'test', 'git', 'edit' or 'other'"
            ),
        ),
        (
            {"calls": {"view": {"ide": 1}}},
            "calls.view.ide.[key]: Input should be 'shell'",
        ),
        (
            {"schema": "prism.mix_profile/v2"},
            "schema: Input should be 'prism.mix_profile/v1'",
        ),
    ],
    ids=["no_class", "no_via", "zero", "class", "via", "schema"],
)
def test_mix_profile_rules(doc: dict[str, Any], reason: str, tmp_path: Path) -> None:
    directory = tmp_path / "mix"
    directory.mkdir()
    (directory / "t@1.json").write_text(
        json.dumps(mix_doc({"view": {"shell": 1}}) | doc)
    )
    with pytest.raises(
        ValueError, match=f"^mix profile t@1.json: {re.escape(reason)}$"
    ):
        read_profiles(directory, MixProfile)


def record_doc(quantiles: list[tuple[float, int]]) -> dict[str, Any]:
    """Return a `prism.record_profile/v1` document `t@1` of `quantiles`."""
    return {
        "schema": "prism.record_profile/v1",
        "name": "t",
        "version": 1,
        "n": 100,
        "sources": [SOURCE],
        "quantiles": quantiles,
    }


def test_shipped_record_profiles() -> None:
    record_profiles.cache_clear()
    assert list(record_profiles()) == ["swe-agent-steps@1"]
    table = record_profiles()["swe-agent-steps@1"]
    knots = dict(table.quantiles)
    assert (table.n, len(knots), table.sources[0].license) == (
        STEPS,
        103,
        "CC-BY-4.0",
    )
    assert [knots[p] for p in (0.0, 0.1, 0.5, 0.9, 0.99, 1.0)] == STEP_KNOTS


def test_record_profile_draws() -> None:
    """Halfway between 100 and 10,000 bytes, the log of the length is halfway."""
    table = RecordProfile.model_validate(record_doc([(0.0, 100), (1.0, 10_000)]))
    assert round(size_at(table.quantiles, 0.5)) == 1000


@pytest.mark.parametrize(
    ("quantiles", "reason"),
    [
        ([(0.0, 200), (1.0, 100)], "bytes must not decrease"),
        ([(0.0, 0), (1.0, 100)], "quantiles.0.1: Input should be greater than 0"),
    ],
    ids=["decreasing", "zero"],
)
def test_record_profile_rules(
    quantiles: list[tuple[float, int]], reason: str, tmp_path: Path
) -> None:
    directory = tmp_path / "records"
    directory.mkdir()
    (directory / "t@1.json").write_text(json.dumps(record_doc(quantiles)))
    with pytest.raises(
        ValueError, match=f"^records profile t@1.json: {re.escape(reason)}$"
    ):
        read_profiles(directory, RecordProfile)


def test_resolve() -> None:
    """A bare name takes the newest version, a builtin value stays, and any other
    value names the builtin values and the installed profiles."""
    profiles = {
        f"t@{v}": RecordProfile.model_validate(
            record_doc([(0.0, 1), (1.0, 2)]) | {"version": v}
        )
        for v in (2, 10)
    }
    assert [resolve(profiles, "p", v, ("flat",)) for v in ("t", "t@2", "flat")] == [
        "t@10",
        "t@2",
        "flat",
    ]
    with pytest.raises(ValueError) as err:
        resolve(profiles, "p", "u", ("flat",))
    assert str(err.value) == "p u is not installed; installed: flat, t@2, t@10"
    with pytest.raises(ValueError) as err:
        resolve({}, "p", "u")
    assert str(err.value) == "p u is not installed; installed: none"
