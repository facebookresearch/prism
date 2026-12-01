# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A path that the CLI asks about, and cannot stat or list for a reason other than
its absence, exits with the kind of the command's other read failures and names
the path, the errno, and the strerror, where it once reached exit 70 or read as
empty. A user path or param that is not valid UTF-8 exits 2 with kind validation
before any rank connects."""

import errno
import json
import os
import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from support.fakes import run_on_fake_clock
from test_cli_report_campaign import campaign_dir
from test_remote_fetch import JOB, _fetch, _seed

from prism_bench import pathcheck
from prism_bench.cli import main
from prism_bench.errors import ErrorKind, IoError, UsageError

ROOT = Path(__file__).resolve().parents[2]
RECORD = (
    ROOT / "tests/fixtures/gate-records/local/data.write-20261023T041321Z-f0cdc539.json"
)
WORDS = {errno.EIO: "Input/output error", errno.ESTALE: "Stale file handle"}


def failing(
    monkeypatch: pytest.MonkeyPatch, name: str, target: Path, code: int
) -> None:
    """Make `os.<name>` of the path `target` raise `OSError` with errno `code`, as
    a failing disk or a stale NFS handle does, and pass every other call through."""
    real: Callable[..., Any] = getattr(os, name)
    want = real_path(target)

    def fake(path: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(path, (str, os.PathLike)) and real_path(path) == want:
            raise OSError(code, WORDS[code], os.fspath(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, name, fake)


def error_of(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    error: dict[str, Any] = json.loads(capsys.readouterr().out)["error"]
    return error


def real_path(path: str | os.PathLike[str]) -> str:
    """Return `path` with its symlinks resolved through lstat alone, which
    `failing` leaves unpatched, unlike `Path.resolve`, which also calls stat."""
    return os.path.realpath(path)


def named(message: str, verb: str, code: int) -> str:
    """Return the path that `message`, `cannot <verb> <path>: <words> (<name>)`,
    names, failing unless it has that shape for errno `code`."""
    pattern = rf"cannot {verb} (.+): {WORDS[code]} \({errno.errorcode[code]}\)"
    found = re.fullmatch(pattern, message)
    assert found is not None, message
    return real_path(found[1])


def test_pathcheck_says_no_only_for_an_absent_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "f").write_text("x")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "b.json").write_text("{}")
    (tmp_path / "d" / ".a.json").write_text("{}")
    (tmp_path / "d" / "c.txt").write_text("")
    usage = ErrorKind.USAGE
    assert [pathcheck.exists(tmp_path / n, usage) for n in ("f", "d", "x", "f/x")] == [
        True,
        True,
        False,
        False,
    ]
    assert [pathcheck.is_dir(tmp_path / n, usage) for n in ("f", "d", "x")] == [
        False,
        True,
        False,
    ]
    assert [pathcheck.is_file(tmp_path / n, usage) for n in ("f", "d", "x")] == [
        True,
        False,
        False,
    ]
    assert pathcheck.entries(tmp_path / "d", usage, ".json") == [
        tmp_path / "d" / ".a.json",
        tmp_path / "d" / "b.json",
    ]
    assert pathcheck.entries(tmp_path / "x", usage) == []
    assert pathcheck.entries(tmp_path / "f", usage) == []

    failing(monkeypatch, "stat", tmp_path / "f", errno.ESTALE)
    with pytest.raises(UsageError) as usage_err:
        pathcheck.exists(tmp_path / "f", usage)
    assert (usage_err.value.kind, usage_err.value.message) == (
        ErrorKind.USAGE,
        f"cannot stat {tmp_path / 'f'}: Stale file handle (ESTALE)",
    )
    failing(monkeypatch, "scandir", tmp_path / "d", errno.EIO)
    with pytest.raises(IoError) as io_err:
        pathcheck.entries(tmp_path / "d", ErrorKind.IO_ERROR)
    assert io_err.value.message == (
        f"cannot list {tmp_path / 'd'}: Input/output error (EIO)"
    )


def test_site_init_out_that_cannot_be_stat_is_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "s.yaml"
    failing(monkeypatch, "stat", out, errno.EIO)
    argv = ["site", "init", "--via", "local", "--out", str(out), "--yes"]
    assert main(argv) == 2
    assert capsys.readouterr().err == (
        f"prism: error: cannot stat {out}: Input/output error (EIO)\n"
    )
    assert not os.path.lexists(out)


def test_report_dir_that_cannot_be_stat_is_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    records = tmp_path / "recs"
    records.mkdir()
    shutil.copy(RECORD, records)
    failing(monkeypatch, "stat", records, errno.EIO)
    assert main(["report", str(records), "--json"]) == 2
    error = error_of(capsys)
    assert error["kind"] == "usage"
    assert named(error["message"], "stat", errno.EIO) == real_path(records)


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a dir of mode 000")
def test_report_dir_that_cannot_be_listed_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    records = tmp_path / "recs"
    records.mkdir()
    shutil.copy(RECORD, records)
    records.chmod(0)
    try:
        assert main(["report", str(records), "--json"]) == 2
    finally:
        records.chmod(0o755)
    error = error_of(capsys)
    assert (error["kind"], error["message"]) == (
        "usage",
        f"cannot list {records}: Permission denied (EACCES)",
    )


def test_report_campaign_json_probe_that_cannot_be_stat_is_an_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The `campaign.json` that report looks for beside a record, a file the user
    did not name, fails as the same read under `--campaign` does."""
    record = Path(shutil.copy(RECORD, tmp_path))
    probe = tmp_path / "campaign.json"
    failing(monkeypatch, "stat", probe, errno.ESTALE)
    assert main(["report", str(record), "--json"]) == 4
    error = error_of(capsys)
    assert error["kind"] == "io_error"
    assert named(error["message"], "stat", errno.ESTALE) == real_path(probe)


def test_report_campaign_records_that_cannot_be_stat_are_an_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = campaign_dir(tmp_path)
    failing(monkeypatch, "stat", directory / "records", errno.EIO)
    assert main(["report", "--campaign", str(directory), "--json"]) == 4
    error = error_of(capsys)
    assert error["kind"] == "io_error"
    assert named(error["message"], "stat", errno.EIO) == real_path(
        directory / "records"
    )


def test_report_campaign_records_that_cannot_be_listed_are_an_io_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = campaign_dir(tmp_path)
    failing(monkeypatch, "scandir", directory / "records", errno.ESTALE)
    assert main(["report", "--campaign", str(directory), "--json"]) == 4
    error = error_of(capsys)
    assert error["kind"] == "io_error"
    assert named(error["message"], "list", errno.ESTALE) == real_path(
        directory / "records"
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 000")
def test_report_campaign_record_that_cannot_be_read_is_an_io_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = campaign_dir(tmp_path)
    record = min((directory / "records").glob("*.json"))
    record.chmod(0)
    try:
        assert main(["report", "--campaign", str(directory), "--json"]) == 4
    finally:
        record.chmod(0o644)
    error = error_of(capsys)
    assert (error["kind"], error["message"]) == (
        "io_error",
        f"cannot read {record}: Permission denied (EACCES)",
    )


def test_report_campaign_names_a_log_tail_whose_read_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = campaign_dir(tmp_path)
    tails = sorted(directory.glob("**/log.tail"))
    real = Path.read_text

    def read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "log.tail":
            raise OSError(errno.EIO, "Input/output error")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert main(["report", "--campaign", str(directory), "--json"]) == 4
    error = error_of(capsys)
    assert error["kind"] == "io_error"
    found = re.fullmatch(r"cannot read (.+): Input/output error", error["message"])
    assert found is not None, error["message"]
    assert real_path(found[1]) in [real_path(t) for t in tails]


@pytest.fixture
def fetched(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Iterator[Path]:
    """A local campaign dir that one fetch has filled with records and markers."""
    local, _ = _seed(tmp_path)
    _fetch(local, capsys)
    yield local


def test_fetch_records_dir_that_cannot_be_listed_is_an_io_error(
    fetched: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    failing(monkeypatch, "scandir", fetched / "records", errno.ESTALE)
    assert main(["remote", "fetch", "--campaign", str(fetched), "--json"]) == 4
    error = error_of(capsys)
    assert error["kind"] == "io_error"
    assert named(error["message"], "list", errno.ESTALE) == real_path(
        fetched / "records"
    )


def test_fetch_marker_that_cannot_be_stat_is_an_io_error(
    fetched: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    marker = fetched / "jobs" / JOB / "attempts" / "1" / "exit_code"
    assert marker.is_file()
    failing(monkeypatch, "stat", marker, errno.ESTALE)
    assert main(["remote", "fetch", "--campaign", str(fetched), "--json"]) == 4
    error = error_of(capsys)
    assert error["kind"] == "io_error"
    assert named(error["message"], "stat", errno.ESTALE) == real_path(marker)


@pytest.mark.parametrize(
    "argv",
    [
        ["env", "--target", "{t}", "--json"],
        ["selfcheck", "--target", "{t}", "--json"],
        ["run", "selftest.sleep", "--target", "{t}", "--set", "ops=1", "--json"],
    ],
    ids=["env", "selfcheck", "run"],
)
def test_target_whose_stat_fails_names_the_errno(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    failing(monkeypatch, "stat", target, errno.EIO)
    argv = [a.format(t=target) for a in argv]
    assert (
        main([*argv, "--out", str(tmp_path / "out")] if argv[0] == "run" else argv) == 2
    )
    error = error_of(capsys)
    prefix = "" if argv[0] == "run" else "argument --target: "
    assert (error["kind"], error["message"]) == (
        "usage",
        f"{prefix}cannot stat {target}: Input/output error (EIO)",
    )
    assert list(target.iterdir()) == []


def test_target_that_is_not_utf8_is_refused_before_any_rank_connects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A target that is not valid UTF-8, as given or once a rank's environment
    fills its `${VAR}`, exits 2 with kind validation, and no workdir is made."""
    run_on_fake_clock(monkeypatch)
    target = os.fsdecode(os.fsencode(tmp_path) + b"/t\xff")
    os.mkdir(target)
    out = tmp_path / "out"
    base = ["run", "selftest.sleep", "--set", "ops=1", "--out", str(out), "--json"]
    assert main([*base, "--target", target]) == 2
    error = error_of(capsys)
    shown = ascii(target)
    assert (error["kind"], error["message"], error["details"]) == (
        "validation",
        f"invalid target: {shown} is not valid UTF-8",
        [{"loc": "target", "msg": f"{shown} is not valid UTF-8"}],
    )
    monkeypatch.setenv("TARGET_DIR", "t\udcff")
    assert main([*base, "--target", f"{tmp_path}/${{TARGET_DIR}}"]) == 2
    assert error_of(capsys)["details"] == [
        {"loc": "target", "msg": f"{shown} is not valid UTF-8"}
    ]
    assert os.listdir(target) == []
    assert not os.path.lexists(out)


def test_selfcheck_target_that_is_not_utf8_is_refused_before_any_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = os.fsdecode(os.fsencode(tmp_path) + b"/t\xff")
    os.mkdir(target)
    assert main(["selfcheck", "--target", target, "--json"]) == 2
    error = error_of(capsys)
    shown = ascii(target)
    assert (error["kind"], error["message"]) == (
        "validation",
        f"invalid target: {shown} is not valid UTF-8",
    )
    assert os.listdir(target) == []


@pytest.mark.parametrize("command", ["validate", "expand"])
def test_plan_escape_that_is_not_utf8_is_a_plan_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    """A plan string whose YAML escape is a lone surrogate, which no job file or
    record can hold, is a plan error, where `plan expand` once exited 70."""
    plan = tmp_path / "plan.yaml"
    smoke = (ROOT / "examples/plans/local-smoke.yaml").read_text()
    plan.write_text(smoke.replace("/tmp/prism-smoke", '"/tmp/prism-smoke\\udcff"'))
    out = tmp_path / "out"
    extra = ["--out", str(out)] if command == "expand" else []
    assert main(["plan", command, str(plan), *extra, "--json"]) == 2
    error = error_of(capsys)
    msg = f"{'/tmp/prism-smoke' + chr(0xDCFF)!a} is not valid UTF-8"
    assert (error["kind"], error["message"], error["details"]) == (
        "validation",
        "plan has 1 error",
        [{"loc": "targets.scratch", "msg": msg}],
    )
    assert not os.path.lexists(out)


def test_param_that_is_not_utf8_is_refused_before_any_rank_connects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_on_fake_clock(monkeypatch)
    argv = ["run", "data.read", "--target", str(tmp_path), "--json"]
    argv += ["--set", "dataset_dir=d\udcff", "--out", str(tmp_path / "out")]
    assert main(argv) == 2
    error = error_of(capsys)
    msg = f"{'d' + chr(0xDCFF)!a} is not valid UTF-8"
    assert (error["kind"], error["message"], error["details"]) == (
        "validation",
        f"invalid params.dataset_dir: {msg}",
        [{"loc": "params.dataset_dir", "msg": msg}],
    )
    assert sorted(os.listdir(tmp_path)) == []
