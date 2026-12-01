# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Check how the CLI reports an OSError or an unexpected exception."""

import errno
import json
from pathlib import Path

import pytest
from test_stated_contracts import missing_claims

from prism_bench import cli


def test_os_error_exit_4(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(args: object) -> None:
        raise OSError(errno.EIO, "x", "/p")

    monkeypatch.setattr(cli, "_list", fail)
    assert cli.main(["list"]) == 4
    out, err = capsys.readouterr()
    assert out == ""
    assert err.splitlines() == ["prism: error: /p: x (EIO)"]
    assert "Traceback" not in err

    assert cli.main(["list", "--json"]) == 4
    out, err = capsys.readouterr()
    assert err == ""
    assert json.loads(out) == {
        "error": {
            "kind": "io_error",
            "message": "/p: x (EIO)",
            "rank": None,
            "details": [{"errno": "EIO", "path": "/p"}],
        }
    }

    assert cli.main(["--log-level", "debug", "list"]) == 4
    assert "Traceback (most recent call last):" in capsys.readouterr().err

    missing = missing_claims(
        (
            "AGENTS.md",
            (
                "For an `OSError` that reaches `main`, PRISM exits 4 with kind `io_error`, "
                "gives the path, when it has one, the strerror, and the errno name in the message "
                "and the errno name and path in `details`, and prints the traceback only under "
                "`--log-level debug`."
            ),
        ),
        (
            "AGENTS.md",
            (
                "| 4 | Scenario failed at runtime, such as an IO error, a verify mismatch, or "
                "a lost rank, or an `OSError` that reaches `main` | `io_error`, "
                "`verify_mismatch`, `rank_lost`, `scenario_error` |"
            ),
        ),
        (
            "docs/design.md",
            (
                "For an `OSError` that reaches `main` outside a run, PRISM gives the path, when it "
                "has one, the strerror, and the errno name in the message, as in `/p: Input/output error (EIO)`, "
                "gives the errno name and path in `details`, and prints the traceback only "
                "under `--log-level debug`."
            ),
        ),
    )
    assert missing == []


@pytest.mark.parametrize(
    ("exc", "message", "details"),
    [
        pytest.param(
            OSError(errno.EXDEV, "y", "/a", None, "/b"),
            "/a -> /b: y (EXDEV)",
            {"errno": "EXDEV", "path": "/a", "path2": "/b"},
            id="two-paths",
        ),
        pytest.param(
            OSError(errno.EXDEV, "y", b"/a", None, b"/b"),
            "/a -> /b: y (EXDEV)",
            {"errno": "EXDEV", "path": "/a", "path2": "/b"},
            id="bytes-paths",
        ),
        pytest.param(
            OSError(errno.EIO, "x"),
            "x (EIO)",
            {"errno": "EIO", "path": None},
            id="no-path",
        ),
        pytest.param(
            OSError(-1, "x", Path("p")),
            "p: x (-1)",
            {"errno": None, "path": "p"},
            id="unknown-errno",
        ),
        pytest.param(
            OSError("offline"), "offline", {"errno": None, "path": None}, id="no-errno"
        ),
    ],
)
def test_os_error_json_details(
    exc: OSError,
    message: str,
    details: dict[str, str | None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(args: object) -> None:
        raise exc

    monkeypatch.setattr(cli, "_list", fail)
    assert cli.main(["list", "--json"]) == 4
    out, err = capsys.readouterr()
    assert err == ""
    assert json.loads(out) == {
        "error": {
            "kind": "io_error",
            "message": message,
            "rank": None,
            "details": [details],
        }
    }


def test_bare_timeout_error_names_its_type(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(args: object) -> None:
        raise TimeoutError()

    monkeypatch.setattr(cli, "_list", fail)
    assert cli.main(["list"]) == 4
    assert capsys.readouterr() == ("", "prism: error: TimeoutError\n")

    assert cli.main(["list", "--json"]) == 4
    out, err = capsys.readouterr()
    assert err == ""
    assert json.loads(out) == {
        "error": {
            "kind": "io_error",
            "message": "TimeoutError",
            "rank": None,
            "details": [{"errno": None, "path": None}],
        }
    }


def test_type_error_exit_70(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(args: object) -> None:
        raise TypeError("bad")

    monkeypatch.setattr(cli, "_list", fail)
    assert cli.main(["list"]) == 70
    out, err = capsys.readouterr()
    assert out == ""
    assert "Traceback (most recent call last):" in err
    assert err.splitlines()[-1] == "prism: error: TypeError: bad"

    assert cli.main(["list", "--json"]) == 70
    out, err = capsys.readouterr()
    assert "Traceback (most recent call last):" in err
    assert json.loads(out) == {
        "error": {
            "kind": "internal",
            "message": "TypeError: bad",
            "rank": None,
            "details": [],
        }
    }

    missing = missing_claims(
        (
            "AGENTS.md",
            (
                "| 70 | Internal error, which is always a bug, such as an exception that is "
                "neither a `PrismError` nor an `OSError`. [The error model](docs/design.md#error-model) "
                "says when its traceback goes to stderr | `internal` |"
            ),
        ),
        (
            "docs/design.md",
            (
                "| 70 | `internal` | An exception that reaches `main` and is neither a "
                "`PrismError` nor an `OSError`, `NestedSpanError` in a run, ranks that call "
                "collectives in different orders (`CollectiveMismatch` in `dist/comm.py`), "
                "which ends every rank and leaves rank 0's failed record naming the frame "
                "it expected and the one it got, or two raw outputs of a run that share one "
                "side file path, which leaves rank 0's failed record naming both and listing "
                "no raw side file (`test_duplicate_raw_path_keeps_record` in `tests/unit/test_runner.py`)."
            ),
        ),
        (
            "docs/design.md",
            "Such an exception, or `NestedSpanError` in a run, prints its traceback on stderr.",
        ),
    )
    assert missing == []
