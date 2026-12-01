# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The CLI's exit codes and output when stdout works or fails."""

import io
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import pytest
from test_cli_report_campaign import PLAN, record, recorded
from test_selfcheck import SPREAD, TIGHT, paired
from test_stated_contracts import missing_claims

import prism_bench
from prism_bench import cli, output, selfcheck
from prism_bench.errors import Terminated
from prism_bench.plan import QualificationPlan, expand

ROOT = Path(__file__).resolve().parents[2]
DEV_FULL = Path("/dev/full")
NEEDS_FULL = pytest.mark.skipif(not DEV_FULL.exists(), reason="needs /dev/full")
SINKS = [
    pytest.param(False, "prism: stdout closed", id="closed"),
    pytest.param(
        True,
        "prism: cannot write stdout: No space left on device (ENOSPC)",
        marks=NEEDS_FULL,
        id="full",
    ),
]
pytestmark = pytest.mark.usefixtures("empty_path")


@pytest.fixture(params=[False, True], ids=["buffered", "unbuffered"])
def unbuffered(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


@pytest.fixture
def shm() -> Iterator[Path]:
    """Use tmpfs so the runner's syncfs waits for no disk writeback."""
    if not os.access("/dev/shm", os.W_OK):
        pytest.skip("needs a writable /dev/shm")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
        yield Path(directory)


def _run(
    *args: str, unbuffered: bool, stdout: int = subprocess.PIPE
) -> subprocess.CompletedProcess[str]:
    assert prism_bench.__file__ is not None
    src = Path(prism_bench.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(src)}
    if unbuffered:
        env["PYTHONUNBUFFERED"] = "1"
    else:
        env.pop("PYTHONUNBUFFERED", None)
    return subprocess.run(
        [sys.executable, "-m", "prism_bench", *args],
        check=False,
        cwd=ROOT,
        env=env,
        stdout=stdout,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )


def _run_closed(*args: str, unbuffered: bool) -> subprocess.CompletedProcess[str]:
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        return _run(*args, stdout=write_end, unbuffered=unbuffered)
    finally:
        os.close(write_end)


def _run_broken(
    *args: str, full: bool, unbuffered: bool
) -> subprocess.CompletedProcess[str]:
    if not full:
        return _run_closed(*args, unbuffered=unbuffered)
    with DEV_FULL.open("wb") as stream:
        return _run(*args, stdout=stream.fileno(), unbuffered=unbuffered)


@contextmanager
def _broken_stdout(
    monkeypatch: pytest.MonkeyPatch, *, unbuffered: bool, full: bool = False
) -> Iterator[None]:
    buffering = 1 if unbuffered else -1
    if full:
        stream = DEV_FULL.open("w", buffering=buffering)
    else:
        read_end, write_end = os.pipe()
        os.close(read_end)
        stream = os.fdopen(write_end, "w", buffering=buffering)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stdout", stream)
            yield
    finally:
        with suppress(BrokenPipeError):
            stream.close()


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["list"], id="list"),
        pytest.param(["list", "--json"], id="list-json"),
        pytest.param(["describe", "selftest.sleep"], id="describe"),
        pytest.param(["describe", "data.read", "--doc"], id="describe-doc"),
        pytest.param(["schema", "record"], id="schema"),
        pytest.param(["report", "tests/golden/record_v1_ok.json"], id="report"),
        pytest.param(
            ["report", "tests/golden/record_v1_ok.json", "--json"], id="report-json"
        ),
        pytest.param(
            ["plan", "validate", "examples/plans/local-smoke.yaml"], id="plan"
        ),
        pytest.param(["env", "--json"], id="env"),
        pytest.param(["--version"], id="version"),
        pytest.param(["--help"], id="help"),
    ],
)
def test_closed_stdout_exits_141(args: list[str], unbuffered: bool) -> None:
    proc = _run_closed(*args, unbuffered=unbuffered)
    assert (proc.returncode, proc.stderr) == (141, "prism: stdout closed\n")


@pytest.mark.parametrize(("full", "note"), SINKS)
@pytest.mark.parametrize(
    ("verdict", "repeats", "ops"),
    [
        ("fail", 1, 2),
        ("inconclusive", 2, 10),
    ],
)
def test_stdout_failure_keeps_report_verdict(
    tmp_path: Path,
    unbuffered: bool,
    monkeypatch: pytest.MonkeyPatch,
    verdict: str,
    repeats: int,
    ops: int,
    full: bool,
    note: str,
) -> None:
    monkeypatch.setenv("LC_ALL", "C")
    plan = {**PLAN, "jobs": [{**PLAN["jobs"][0], "repeat": repeats}]}
    spec = expand(QualificationPlan.model_validate(plan))[0].spec
    plan_path = tmp_path / "plan.yaml"
    plan_path.write_text(json.dumps(plan))
    record_path = tmp_path / "record.json"
    record_path.write_text(
        record(spec.job_id, 0, ops=ops, params=recorded(spec)).model_dump_json()
    )
    args = ("report", "--plan", str(plan_path), str(record_path))
    opened = _run(*args, "--json", unbuffered=unbuffered)
    assert opened.returncode == 5, opened.stderr
    assert json.loads(opened.stdout)["verdict"] == verdict

    broken = _run_broken(*args, full=full, unbuffered=unbuffered)
    assert (broken.returncode, broken.stderr) == (5, f"{note}\n")


def _selfcheck_on_broken_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ratios: list[float],
    *,
    as_json: bool,
    full: bool,
    unbuffered: bool,
) -> int:
    report = selfcheck.SelfcheckReport(
        str(tmp_path), 2**30, (paired("write", ratios), paired("read", [1.0] * 12))
    )
    monkeypatch.setattr(selfcheck, "run_selfcheck", lambda target: report)
    args = ["selfcheck", "--target", str(tmp_path)]
    if as_json:
        args.append("--json")
    with _broken_stdout(monkeypatch, unbuffered=unbuffered, full=full):
        return cli.main(args)


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
@pytest.mark.parametrize(("full", "note"), SINKS)
@pytest.mark.parametrize(
    ("ratios", "kind", "message"),
    [
        pytest.param(
            TIGHT,
            "selfcheck_out_of_band",
            "write rel_diff_fio=0.12 rel_diff_dd=0.12, "
            "rel_diff_fio above the provisional band of 0.1",
            id="out-of-band",
        ),
        pytest.param(
            SPREAD,
            "selfcheck_inconclusive",
            "write PRISM/fio ratio 1.1100, interval 0.9500 to 1.2500: "
            "the median ratio is outside the provisional band of 0.9 to 1.1 and the "
            "interval crosses it, so the ratios spread too widely to decide",
            id="inconclusive",
        ),
    ],
)
def test_stdout_failure_keeps_selfcheck_verdict(
    tmp_path: Path,
    unbuffered: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    ratios: list[float],
    kind: str,
    message: str,
    full: bool,
    note: str,
    as_json: bool,
) -> None:
    """The notice names the stdout failure before the selfcheck's own error."""
    code = _selfcheck_on_broken_stdout(
        tmp_path,
        monkeypatch,
        ratios,
        as_json=as_json,
        full=full,
        unbuffered=unbuffered,
    )
    lines = capsys.readouterr().err.splitlines()
    if as_json:
        error = json.loads(lines.pop())["error"]
        assert (error["kind"], error["message"]) == (kind, message)
    else:
        assert lines.pop() == f"prism: error: {message}"
    assert (code, lines) == (5, [note])


@pytest.mark.parametrize(
    ("full", "as_json", "code", "stderr"),
    [
        pytest.param(False, False, 141, "prism: stdout closed\n", id="closed-text"),
        pytest.param(False, True, 141, "prism: stdout closed\n", id="closed-json"),
        pytest.param(
            True,
            False,
            4,
            "prism: error: cannot write stdout: No space left on device (ENOSPC)\n",
            marks=NEEDS_FULL,
            id="full-text",
        ),
        pytest.param(
            True,
            True,
            4,
            '{"error": {"kind": "io_error", "message": "cannot write stdout: '
            'No space left on device (ENOSPC)", "rank": null, '
            '"details": [{"errno": "ENOSPC", "path": null}]}}\n',
            marks=NEEDS_FULL,
            id="full-json",
        ),
    ],
)
def test_stdout_failure_after_a_passing_selfcheck_is_reported_once(
    tmp_path: Path,
    unbuffered: bool,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    full: bool,
    as_json: bool,
    code: int,
    stderr: str,
) -> None:
    """With no other error, one stderr line or document reports the stdout failure."""
    actual = _selfcheck_on_broken_stdout(
        tmp_path,
        monkeypatch,
        [1.0] * 12,
        as_json=as_json,
        full=full,
        unbuffered=unbuffered,
    )
    assert (actual, capsys.readouterr().err) == (code, stderr)


@pytest.mark.parametrize(
    ("signal", "code", "message"),
    [
        (KeyboardInterrupt, 130, "prism: interrupted"),
        (Terminated, 143, "prism: terminated"),
    ],
)
@pytest.mark.parametrize(("full", "note"), SINKS)
def test_stdout_failure_keeps_signal_code(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    signal: type[BaseException],
    code: int,
    message: str,
    full: bool,
    note: str,
) -> None:
    def stop(args: object) -> None:
        output.out("one line")
        raise signal

    monkeypatch.setattr(cli, "_list", stop)
    with _broken_stdout(monkeypatch, unbuffered=False, full=full):
        actual = cli.main(["list"])
    assert (actual, capsys.readouterr().err) == (code, f"{message}\n{note}\n")


def test_closed_stdout_exit_141_is_documented() -> None:
    rule = (
        "When a write to closed stdout fails with EPIPE, PRISM prints "
        "`prism: stdout closed` on stderr and exits 141, the shell status for SIGPIPE. "
        "The command prints no JSON document on stdout. "
        "A command that has already decided a nonzero exit code keeps it. "
        "This includes errors, failed or skipped `prism run` jobs, a `prism report --plan` "
        "verdict of `fail` or `inconclusive`, a failed selfcheck, and the 130 or 143 of a signal."
    )
    missing = missing_claims(
        (
            "AGENTS.md",
            (
                "A command whose stdout is closed exits 141, unless it had already "
                "decided a nonzero code, which it keeps."
            ),
        ),
        ("docs/design.md", "Four exits have no kind."),
        ("docs/design.md", rule),
    )
    assert missing == []


@NEEDS_FULL
@pytest.mark.parametrize(
    "args",
    [
        pytest.param(["list"], id="list"),
        pytest.param(["list", "--json"], id="list-json"),
        pytest.param(["describe", "data.read", "--doc"], id="describe-doc"),
    ],
)
def test_full_stdout_exits_4(
    args: list[str], unbuffered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LC_ALL", "C")
    with DEV_FULL.open("wb") as full:
        proc = _run(*args, stdout=full.fileno(), unbuffered=unbuffered)
    assert proc.returncode == 4, proc.stderr
    assert "Traceback" not in proc.stderr
    assert "Exception ignored" not in proc.stderr
    assert "prism: stdout closed" not in proc.stderr
    if "--json" in args:
        assert json.loads(proc.stderr) == {
            "error": {
                "kind": "io_error",
                "message": "cannot write stdout: No space left on device (ENOSPC)",
                "rank": None,
                "details": [{"errno": "ENOSPC", "path": None}],
            }
        }
    else:
        assert proc.stderr == (
            "prism: error: cannot write stdout: No space left on device (ENOSPC)\n"
        )


class _Refusing(io.TextIOBase):
    """A stdout whose writes fail with an OSError that has no errno and no text."""

    def write(self, s: str, /) -> int:
        raise OSError()


@pytest.mark.parametrize(
    ("args", "code", "stderr"),
    [
        pytest.param(["list"], 4, "prism: error: cannot write stdout\n", id="list"),
        pytest.param(
            ["list", "--json"],
            4,
            '{"error": {"kind": "io_error", "message": "cannot write stdout", '
            '"rank": null, "details": [{"errno": null, "path": null}]}}\n',
            id="list-json",
        ),
        pytest.param(
            ["selfcheck", "--target", "{target}"],
            5,
            "prism: cannot write stdout\n"
            "prism: error: write rel_diff_fio=0.12 rel_diff_dd=0.12, "
            "rel_diff_fio above the provisional band of 0.1\n",
            id="selfcheck",
        ),
    ],
)
def test_stdout_failure_without_a_reason_names_no_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    code: int,
    stderr: str,
) -> None:
    report = selfcheck.SelfcheckReport(
        str(tmp_path), 2**30, (paired("write", TIGHT), paired("read", [1.0] * 12))
    )
    monkeypatch.setattr(selfcheck, "run_selfcheck", lambda target: report)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", _Refusing())
        actual = cli.main([arg.format(target=tmp_path) for arg in args])
    assert (actual, capsys.readouterr().err) == (code, stderr)


def test_full_stdout_exit_4_is_documented() -> None:
    missing = missing_claims(
        (
            "AGENTS.md",
            (
                "A write to stdout that fails with another errno, such as ENOSPC, "
                "exits 4 with kind `io_error`, with its error on stderr, unless the "
                "command has already decided a nonzero code, which it keeps."
            ),
        ),
    )
    assert missing == []


def _sleep_args(target: Path, out: Path) -> list[str]:
    return [
        "run",
        "selftest.sleep",
        "--target",
        str(target),
        "--out",
        str(out),
        "--set",
        "ops=2",
        "--set",
        "sleep_ns=1000",
    ]


@pytest.mark.integration
@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
@pytest.mark.parametrize(
    ("fail", "code", "status"),
    [(False, 141, "ok"), (True, 4, "failed")],
    ids=["passing", "failed"],
)
def test_closed_stdout_keeps_run_record(
    shm: Path, as_json: bool, fail: bool, code: int, status: str, unbuffered: bool
) -> None:
    """Integration, because it runs `prism run` in a real subprocess."""
    target = shm / "target"
    target.mkdir()
    out = shm / "out"
    args = _sleep_args(target, out)
    if as_json:
        args.append("--json")
    if fail:
        args.extend(["--set", "fail_rank=0"])
    proc = _run_closed(*args, unbuffered=unbuffered)
    assert proc.returncode == code, proc.stderr
    if not fail:
        assert "Traceback" not in proc.stderr
    assert "Exception ignored" not in proc.stderr
    lines = proc.stderr.splitlines()
    assert lines.count("prism: stdout closed") == 1
    assert lines[-1] == "prism: stdout closed"
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (record["status"], record["teardown"]) == (status, "done")
    assert list(target.glob("prism-*")) == []
    notice = f"prism: rank 0 wrote the record {path}"
    if as_json:
        assert notice not in lines
    else:
        assert lines.index(notice) < lines.index("prism: rank 0 teardown start")
    missing = missing_claims(
        (
            "AGENTS.md",
            (
                "`prism run` writes to stdout only after teardown and workdir removal, "
                "so a closed stdout changes neither its record nor its teardown."
            ),
        ),
        (
            "docs/design.md",
            "Rank 0 writes to stdout only after teardown and workdir removal.",
        ),
        (
            "docs/design.md",
            (
                "Without `--json`, when rank 0 writes the record before teardown, "
                "it prints `prism: rank 0 wrote the record <path>` on stderr."
            ),
        ),
        (
            "docs/design.md",
            "With stdout closed, a run that passed exits 141 and a run that failed or skipped keeps its own code.",
        ),
    )
    assert missing == []


@pytest.mark.integration
@pytest.mark.parametrize(
    ("param", "full", "code", "status", "kind", "message"),
    [
        pytest.param(
            "require=fio",
            False,
            3,
            "skipped",
            "missing_dependency",
            "requirement fio is not met: install fio and put it on PATH on every node",
            id="skipped-closed",
        ),
        pytest.param(
            "require=fio",
            True,
            3,
            "skipped",
            "missing_dependency",
            "requirement fio is not met: install fio and put it on PATH on every node",
            id="skipped-full",
        ),
        pytest.param(
            "fail_rank=0",
            True,
            4,
            "failed",
            "scenario_error",
            "selftest.sleep fails as fail_rank asks",
            id="failed-full",
        ),
    ],
)
def test_stdout_failure_keeps_run_error(
    shm: Path,
    unbuffered: bool,
    monkeypatch: pytest.MonkeyPatch,
    param: str,
    full: bool,
    code: int,
    status: str,
    kind: str,
    message: str,
) -> None:
    """Integration, because it runs `prism run` in a real subprocess."""
    if full and not DEV_FULL.exists():
        pytest.skip("needs /dev/full")
    monkeypatch.setenv("LC_ALL", "C")
    target = shm / "target"
    target.mkdir()
    out = shm / "out"
    args = [*_sleep_args(target, out), "--set", param, "--json"]
    if status == "skipped":
        opened = _run(
            *_sleep_args(target, shm / "open"),
            "--set",
            param,
            "--json",
            unbuffered=unbuffered,
        )
        assert opened.returncode == 3, opened.stderr
        assert json.loads(opened.stdout)["error"]["kind"] == "missing_dependency"
    if full:
        with DEV_FULL.open("wb") as stream:
            proc = _run(*args, stdout=stream.fileno(), unbuffered=unbuffered)
        note = "prism: cannot write stdout: No space left on device (ENOSPC)"
    else:
        proc = _run_closed(*args, unbuffered=unbuffered)
        note = "prism: stdout closed"
    assert proc.returncode == code, proc.stderr
    assert proc.stderr.splitlines()[-2:] == [f"prism: error: {message}", note]
    assert proc.stderr.splitlines().count(note) == 1
    enospc = [line for line in proc.stderr.splitlines() if "No space left" in line]
    assert enospc == ([note] if full else [])
    assert "Exception ignored" not in proc.stderr
    [path] = out.glob("*.json")
    doc = json.loads(path.read_text())
    assert (doc["status"], doc["teardown"], doc["error"]["kind"]) == (
        status,
        "done",
        kind,
    )
    assert list(target.glob("prism-*")) == []


def test_closed_stdout_reports_json_error_on_stderr(unbuffered: bool) -> None:
    proc = _run_closed("describe", "nosuch", "--json", unbuffered=unbuffered)
    assert proc.returncode == 2, proc.stderr
    closed, document = proc.stderr.splitlines()
    assert closed == "prism: stdout closed"
    assert json.loads(document)["error"]["kind"] == "unknown_scenario"
    missing = missing_claims(
        (
            "docs/design.md",
            (
                "With `--json` anywhere in argv, a failure that reaches `main` prints one "
                '`{"error": {"kind", "message", "rank", "details"}}` document on stdout, '
                "or on stderr when stdout is closed."
            ),
        ),
        (
            "docs/design.md",
            "With `--json`, an error document goes to stderr when stdout is closed.",
        ),
    )
    assert missing == []


def test_open_stdout_prints_json(unbuffered: bool) -> None:
    proc = _run("list", "--json", unbuffered=unbuffered)
    assert (proc.returncode, proc.stderr) == (0, "")
    assert "selftest.sleep" in [e["name"] for e in json.loads(proc.stdout)["scenarios"]]
