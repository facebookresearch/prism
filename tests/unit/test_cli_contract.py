# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The CLI contract: exit codes, the JSON error document, one JSON document per
`--json` stdout, and the `env` tool block."""

import ast
import importlib.metadata
import json
import sys
import typing
from pathlib import Path
from types import SimpleNamespace

import pytest
from gen_docs import GENERATED

from prism_bench import cli
from prism_bench.errors import Terminated
from prism_bench.record import ToolInfo
from prism_bench.scenarios import REGISTRY

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def test_stdout_writes_go_through_output() -> None:
    """Require CLI stdout writes to go through the helper that handles EPIPE."""
    src = PACKAGE_ROOT / "src" / "prism_bench"
    violations = []
    for path in sorted(src.rglob("*.py")):
        if path.relative_to(src).as_posix() in {
            "output.py",
            "__main__.py",
            # The wrapper captures its one line before the bundle is on sys.path.
            "remote/stage.py",
        }:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            match node:
                case ast.Call(func=ast.Name(id="print"), keywords=keywords):
                    file = next((k.value for k in keywords if k.arg == "file"), None)
                    match file:
                        case (
                            None
                            | ast.Attribute(value=ast.Name(id="sys"), attr="stdout")
                        ):
                            violations.append(
                                f"{path.relative_to(PACKAGE_ROOT)}:{node.lineno}"
                            )
                case ast.Call(
                    func=ast.Attribute(
                        value=ast.Attribute(value=ast.Name(id="sys"), attr="stdout"),
                        attr="write",
                    ),
                ):
                    violations.append(f"{path.relative_to(PACKAGE_ROOT)}:{node.lineno}")
    assert violations == []


def run(argv: list[str]) -> int | str | None:
    try:
        return cli.main(argv)
    except SystemExit as exc:
        return exc.code


@pytest.mark.parametrize(
    ("argv", "code"),
    [
        pytest.param(["--version"], 0, id="version"),
        pytest.param(["list", "--json"], 0, id="list_json"),
        pytest.param(["describe", "nope", "--json"], 2, id="unknown_scenario"),
        pytest.param(["list", "--bogus", "--json"], 2, id="unknown_flag"),
        pytest.param(["schema", "run"], 2, id="unknown_schema"),
        pytest.param([], 2, id="no_command"),
        pytest.param(["list", "--js"], 2, id="abbreviated_flag"),
        pytest.param(["frobnicate"], 2, id="unknown_command"),
    ],
)
def test_exit_paths(
    argv: list[str], code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(argv) == code
    out, err = capsys.readouterr()
    if code == 0:
        assert err == ""
    if argv == ["--version"]:
        assert out == "prism 0.1.0.dev0\n"
    elif code and "--json" not in argv:
        assert (out, err[:14]) == ("", "prism: error: ")


@pytest.mark.parametrize(
    ("argv", "kind", "message"),
    [
        pytest.param(
            ["list", "--bogus", "--json"],
            "usage",
            "unrecognized arguments: --bogus",
            id="usage",
        ),
        pytest.param(
            ["describe", "nope", "--json"],
            "unknown_scenario",
            f"unknown scenario 'nope', known: {', '.join(sorted(REGISTRY))}",
            id="unknown_scenario",
        ),
    ],
)
def test_error_doc_shape(
    argv: list[str], kind: str, message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(argv)
    assert json.loads(capsys.readouterr().out) == {
        "error": {"kind": kind, "message": message, "rank": None, "details": []}
    }


def test_internal_error_exit_70(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def boom(args: object) -> None:
        raise ZeroDivisionError("division by zero")

    monkeypatch.setattr(cli, "_list", boom)
    assert cli.main(["list", "--json"]) == 70
    out, err = capsys.readouterr()
    assert "Traceback" in err
    assert json.loads(out) == {
        "error": {
            "kind": "internal",
            "message": "ZeroDivisionError: division by zero",
            "rank": None,
            "details": [],
        }
    }


@pytest.mark.parametrize("argv", [["list"], ["list", "--json"]], ids=["text", "json"])
@pytest.mark.parametrize(
    ("exc", "code", "line"),
    [
        (KeyboardInterrupt, 130, "prism: interrupted\n"),
        (Terminated, 143, "prism: terminated\n"),
    ],
    ids=["interrupt", "terminate"],
)
def test_interrupt_and_terminate_exit_codes(
    argv: list[str],
    exc: type[BaseException],
    code: int,
    line: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def stopped(args: object) -> None:
        raise exc

    # Ranks share one stderr, so the line must be a single write to stay whole.
    writes: list[str] = []
    monkeypatch.setattr(cli, "_list", stopped)
    monkeypatch.setattr(sys, "stderr", SimpleNamespace(write=writes.append))
    assert cli.main(argv) == code
    assert writes == [line]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("argv", "command"),
    [
        pytest.param(["list", "--json"], "list", id="list"),
        pytest.param(["schema", "record"], "schema", id="schema"),
        pytest.param(["env", "--json"], "env", id="env"),
        pytest.param(["list", "--bogus", "--json"], None, id="bogus"),
    ],
)
@pytest.mark.usefixtures("empty_path")
def test_stdout_is_one_json_document(
    argv: list[str], command: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["--log-level", "debug", *argv])
    out, err = capsys.readouterr()
    assert json.JSONDecoder().raw_decode(out)[1] == len(out) - 1
    assert out.endswith("\n")
    if command:
        assert f"dispatch {command}" in err


@pytest.mark.parametrize("document", typing.get_args(cli.Document))
def test_schema_matches_file(document: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Each schema `prism schema` prints is the stored file, which gen_docs.py
    regenerates, and the file name carries the version of the document's id, the
    last of the ids a record accepts."""
    assert cli.main(["schema", document]) == 0
    out = capsys.readouterr().out
    props = json.loads(out)["properties"]
    schema = props.get("schema", props.get("schema_version"))
    schema_id = schema["const"] if "const" in schema else schema["enum"][-1]
    rel = f"schemas/{document}.{schema_id.rsplit('/', 1)[1]}.json"
    assert out == (PACKAGE_ROOT / rel).read_text()
    assert rel in GENERATED


def test_report_schema_names_every_key(capsys: pytest.CaptureFixture[str]) -> None:
    """`prism schema report` gives the report's id and requires every key but it."""
    assert cli.main(["schema", "report"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert (schema["properties"]["schema"]["const"], schema["required"]) == (
        "prism.report/v1",
        ["records", "criteria", "verdict", "missing_jobs", "slow_nodes", "written"],
    )


def _missing(name: str) -> str:
    raise importlib.metadata.PackageNotFoundError(name)


@pytest.mark.parametrize(
    ("lookup", "torch_version"),
    [
        pytest.param(lambda name: "2.7.1", "2.7.1", id="installed"),
        pytest.param(_missing, None, id="missing"),
    ],
)
@pytest.mark.usefixtures("empty_path")
def test_env_tool_block(
    lookup: object,
    torch_version: str | None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lookup)
    assert cli.main(["env", "--json"]) == 0
    tool = json.loads(capsys.readouterr().out)["tool"]
    # The block must validate as the record's `tool`, so `env` and records agree.
    ToolInfo.model_validate(tool)
    assert (tool["version"], tool["python"], tool["torch_version"]) == (
        "0.1.0.dev0",
        sys.executable,
        torch_version,
    )


@pytest.mark.usefixtures("empty_path")
def test_env_lookup_failure_is_internal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(name: str) -> str:
        raise ValueError("bad metadata")

    monkeypatch.setattr(importlib.metadata, "version", broken)
    assert cli.main(["env", "--json"]) == 70
    assert json.loads(capsys.readouterr().out)["error"]["kind"] == "internal"
