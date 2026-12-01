# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""When `sudo -n true` exits nonzero, the `beds` fixture of `tests/conftest.py` skips
its test, or fails it when `PRISM_TEST_REQUIRE_BEDS` is nonempty, as CI's integration
job sets it. When it exits 0 the fixture brings the beds up either way, and an error
launching `sudo` raises as it is."""

import errno
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

NEEDS = "needs passwordless sudo for loop mounts"
EMFILE = "[Errno 24] Too many open files: 'sudo'"


@pytest.mark.parametrize(
    ("sudo", "required", "expected"),
    [
        pytest.param(1, None, (pytest.skip.Exception, NEEDS), id="refusing-optional"),
        pytest.param(
            1,
            "1",
            (pytest.fail.Exception, f"{NEEDS}, and PRISM_TEST_REQUIRE_BEDS is set"),
            id="refusing-required",
        ),
        pytest.param(0, None, {"ext4": Path("/beds/ext4")}, id="working-optional"),
        pytest.param(0, "1", {"ext4": Path("/beds/ext4")}, id="working-required"),
        pytest.param(None, None, (OSError, EMFILE), id="emfile-optional"),
        pytest.param(None, "1", (OSError, EMFILE), id="emfile-required"),
    ],
)
def test_beds_fixture(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    sudo: int | None,
    required: str | None,
    expected: object,
) -> None:
    """`subprocess.run` is a fake. `sudo` is the exit code it gives `sudo -n true`,
    or None for a launch of `sudo` that fails with EMFILE. It runs no command: for
    `testbeds.sh up` it prints a map of one ext4 bed, and for `testbeds.sh down`
    nothing, both with exit code 0. Like `subprocess.run`, it raises
    `CalledProcessError` for a nonzero exit under `check=True`. `required` is the
    value of `PRISM_TEST_REQUIRE_BEDS`, None for unset."""

    def run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        done: subprocess.CompletedProcess[str]
        if argv == ["sudo", "-n", "true"]:
            if sudo is None:
                raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), "sudo")
            done = subprocess.CompletedProcess(argv, sudo)
        else:
            assert argv[:2] == ["sudo", "-n"] and Path(argv[2]).name == "testbeds.sh"
            printed = {"up": '{"ext4": "/beds/ext4"}', "down": ""}[argv[3]]
            done = subprocess.CompletedProcess(argv, 0, printed, "")
        if kwargs.get("check"):
            done.check_returncode()
        return done

    monkeypatch.setattr(subprocess, "run", run)
    if required is None:
        monkeypatch.delenv("PRISM_TEST_REQUIRE_BEDS", raising=False)
    else:
        monkeypatch.setenv("PRISM_TEST_REQUIRE_BEDS", required)

    try:
        got: object = request.getfixturevalue("beds")
    except (OSError, pytest.skip.Exception, pytest.fail.Exception) as err:
        got = (type(err), str(err))

    assert got == expected
