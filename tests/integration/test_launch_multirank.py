# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism launch` on real ranks: the env contract, the exit rule, kill on failure,
signal forwarding, ranks ending with a killed launcher, one JSON document on
stdout, and inherited Slurm variables."""

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from support.ranks import HANG_S
from support.signals import default_stops

from prism_bench import cli
from prism_bench.dist import launch as launch_module

pytestmark = pytest.mark.integration

LAUNCH = [sys.executable, "-m", "prism_bench", "launch"]
ECHO_ENV = (
    "echo $PRISM_RANK $RANK $WORLD_SIZE $LOCAL_RANK $LOCAL_WORLD_SIZE $MASTER_ADDR"
)


def launch(
    *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*LAUNCH, *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=HANG_S,
        env=env,
        preexec_fn=default_stops,
    )


def pids(stderr: str) -> list[int]:
    return [
        int(pid) for pid in re.findall(r"^rank=\d+ pid=(\d+)$", stderr, re.MULTILINE)
    ]


def exits(stderr: str) -> list[tuple[str, str]]:
    found = re.findall(r"^rank=(\d+) exit=(\d+) t=\d+\.\d{9}$", stderr, re.MULTILINE)
    return sorted(found)


def assert_dead(pid_list: list[int]) -> None:
    for pid in pid_list:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        pytest.param(
            [],
            [
                "0 0 4 0 4 127.0.0.1",
                "1 1 4 1 4 127.0.0.1",
                "2 2 4 2 4 127.0.0.1",
                "3 3 4 3 4 127.0.0.1",
            ],
            id="plain",
        ),
        pytest.param(
            ["--nodes", "2"],
            [
                "0 0 4 0 2 127.0.0.1",
                "1 1 4 1 2 127.0.0.1",
                "2 2 4 0 2 127.0.0.1",
                "3 3 4 1 2 127.0.0.1",
            ],
            id="nodes",
        ),
    ],
)
def test_env_contract(flags: list[str], expected: list[str]) -> None:
    proc = launch("--ranks", "4", *flags, "--", "sh", "-c", ECHO_ENV)
    assert (proc.returncode, sorted(proc.stdout.splitlines())) == (0, expected)
    started = re.findall(r"^rank=(\d+) pid=\d+$", proc.stderr, re.MULTILINE)
    assert started == ["0", "1", "2", "3"]
    assert exits(proc.stderr) == [(str(rank), "0") for rank in range(4)]


@pytest.mark.parametrize(
    ("script", "code"),
    [
        pytest.param("exit $RANK", 3, id="largest"),
        pytest.param("test $RANK = 0 && exit 4; exit 70", 4, id="rank0-wins"),
    ],
)
def test_exit_rule(script: str, code: int) -> None:
    assert launch("--ranks", "4", "--", "sh", "-c", script).returncode == code


def test_kills_group_on_failure() -> None:
    script = 'test "$RANK" = 2 && exit 3; exec sleep 600'
    proc = launch("--ranks", "4", "--grace-s", "1", "--", "sh", "-c", script)
    assert proc.returncode == 3
    assert exits(proc.stderr) == [("0", "143"), ("1", "143"), ("2", "3"), ("3", "143")]
    assert_dead(pids(proc.stderr))


def test_waits_grace_before_stopping() -> None:
    script = "test $RANK = 1 && exit 3; sleep 1; exit 0"
    proc = launch("--ranks", "3", "--grace-s", "5", "--", "sh", "-c", script)
    assert proc.returncode == 3
    assert exits(proc.stderr) == [("0", "0"), ("1", "3"), ("2", "0")]


def test_escalates_to_sigkill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(launch_module, "KILL_AFTER_S", 1.0)
    # Rank 1 fails only once rank 0 ignores SIGTERM, so the launcher's SIGTERM
    # cannot reach rank 0 before its trap, however slowly the host starts it.
    trapped = tmp_path / "trapped"
    script = (
        f"test $RANK = 1 && {{ until test -e {trapped}; do sleep 0.01; done; exit 3; }}; "
        f'trap "" TERM; touch {trapped}; exec sleep 600'
    )

    def give_up(signum: int, frame: object) -> None:
        raise TimeoutError("rank 0 was never killed")

    # Without SIGKILL the launcher would wait on rank 0 forever; the alarm turns
    # that into a failed run.
    previous = signal.signal(signal.SIGALRM, give_up)
    signal.alarm(10)
    start = time.monotonic()
    try:
        code = cli.main(
            ["launch", "--ranks", "2", "--grace-s", "0", "--"] + ["sh", "-c", script]
        )
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    elapsed = time.monotonic() - start
    assert (code, elapsed >= 1.0) == (3, True)
    assert exits(capsys.readouterr().err) == [("0", "137"), ("1", "3")]


@pytest.mark.parametrize(
    ("sig", "code"),
    [
        pytest.param(signal.SIGINT, 130, id="INT"),
        pytest.param(signal.SIGTERM, 143, id="TERM"),
        pytest.param(signal.SIGHUP, 129, id="HUP"),
    ],
)
def test_forwards_signals(sig: signal.Signals, code: int) -> None:
    # Each rank's `sleep` outlives its shell, so the launcher gets its own session
    # for the cleanup below.
    proc = subprocess.Popen(
        [*LAUNCH, "--ranks", "4", "--"]
        + ["sh", "-c", 'trap "exit 7" TERM; echo armed >&2; sleep 600 & wait'],
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    )
    assert proc.stderr is not None
    try:
        # The first line, 4 pid lines, and each rank's `armed` once its trap is set.
        lines = [proc.stderr.readline() for _ in range(9)]
        assert (len(pids("".join(lines))), lines.count("armed\n")) == (4, 4)
        proc.send_signal(sig)
        assert proc.wait(timeout=HANG_S) == code
        assert_dead(pids("".join(lines)))
    finally:
        # The orphaned `sleep`s hold the stderr pipe open until they die.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    stderr = "".join(lines) + proc.stderr.read()
    assert exits(stderr) == [(str(rank), "7") for rank in range(4)]


def live(pid: int) -> bool:
    """Whether `pid` runs: listed in /proc and not a zombie, whose state is the
    field after the last ") " of /proc/<pid>/stat (proc(5)). One reaped between the
    open of its stat and the read, which then raises ESRCH, does not run."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(") ", 1)[1].split()[0] != "Z"


@pytest.mark.skipif(sys.platform != "linux", reason="PR_SET_PDEATHSIG is Linux only")
@pytest.mark.parametrize(
    ("ignore", "notes"),
    [
        pytest.param("", ["0 TERM", "1 TERM"], id="term"),
        pytest.param('trap "" TERM;', [], id="term-ignored"),
    ],
)
def test_ranks_end_with_a_killed_launcher(
    ignore: str, notes: list[str], tmp_path: Path
) -> None:
    """SIGKILL to the launcher alone ends every rank within seconds: by SIGTERM,
    which each rank's handler notes, or by SIGKILL when the launcher started with
    SIGTERM ignored, which the ranks inherit and keep."""
    rank = (
        "import os, signal, sys, time\n"
        "def note(signum, frame):\n"
        "    path = os.path.join(sys.argv[1], os.environ['RANK'])\n"
        "    open(path, 'w').write(os.environ['RANK'] + ' TERM')\n"
        "    sys.exit(0)\n"
        "if signal.getsignal(signal.SIGTERM) is not signal.SIG_IGN:\n"
        "    signal.signal(signal.SIGTERM, note)\n"
        "sys.stderr.write('armed\\n')\n"
        "time.sleep(600)\n"
    )
    proc = subprocess.Popen(
        ["sh", "-c", f'{ignore} exec "$@"', "sh", *LAUNCH, "--ranks", "2", "--"]
        + [sys.executable, "-c", rank, str(tmp_path)],
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    )
    assert proc.stderr is not None
    ranks: list[int] = []
    try:
        lines = [proc.stderr.readline() for _ in range(5)]
        ranks = pids("".join(lines))
        assert (len(ranks), lines.count("armed\n")) == (2, 2)
        proc.kill()
        assert proc.wait(timeout=HANG_S) == -signal.SIGKILL
        due = time.monotonic() + HANG_S
        while any(map(live, ranks)) and time.monotonic() < due:
            time.sleep(0.05)
        assert [pid for pid in ranks if live(pid)] == []
    finally:
        for pid in ranks:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        proc.wait()
    assert sorted(path.read_text() for path in tmp_path.iterdir()) == notes


@pytest.mark.parametrize("sig", [signal.SIGHUP, signal.SIGINT], ids=["HUP", "INT"])
def test_keeps_ignored_signals(sig: signal.Signals) -> None:
    # `nohup` ignores SIGHUP, and a non-interactive shell starts background jobs
    # with SIGINT ignored. The ranks must inherit the ignore and finish.
    ignore = f'trap "" {sig.name.removeprefix("SIG")}; exec "$@"'
    proc = subprocess.Popen(
        ["sh", "-c", ignore, "sh", *LAUNCH, "--ranks", "2", "--"]
        + ["sh", "-c", "sleep 2; echo survived $RANK"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=default_stops,  # noqa: PLW1509, the hook takes no lock
    )
    assert proc.stderr is not None
    lines = [proc.stderr.readline() for _ in range(3)]
    assert len(pids("".join(lines))) == 2
    os.killpg(proc.pid, sig)
    stdout, _ = proc.communicate(timeout=HANG_S)
    assert (proc.returncode, sorted(stdout.splitlines())) == (
        0,
        ["survived 0", "survived 1"],
    )


@pytest.mark.parametrize(
    ("ranks", "devices", "cpus", "cap", "line"),
    [
        pytest.param("2", "0", 3, 64, "2 ranks, as given (1 GPUs, 3 CPUs)", id="count"),
        pytest.param(
            "auto",
            "0,1",
            3,
            64,
            "2 ranks, one per visible GPU (2 GPUs, 3 CPUs)",
            id="gpu",
        ),
        pytest.param(
            "auto", "", 2, 64, "2 ranks, one per CPU (0 GPUs, 2 CPUs)", id="cpu"
        ),
        pytest.param(
            "auto",
            "",
            3,
            2,
            "2 ranks, one per CPU capped at 2 (0 GPUs, 3 CPUs)",
            id="cpu-capped",
        ),
    ],
)
def test_first_line_and_handlers(
    ranks: str,
    devices: str,
    cpus: int,
    cap: int,
    line: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", devices)
    monkeypatch.setattr(launch_module, "usable_cpus", lambda: cpus)
    monkeypatch.setattr(launch_module, "CPU_RANK_CAP", cap)
    forwarded = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    handlers = [signal.getsignal(sig) for sig in forwarded]
    assert cli.main(["launch", "--ranks", ranks, "--", "true"]) == 0
    assert capsys.readouterr().err.splitlines()[0] == f"prism launch: {line}"
    assert [signal.getsignal(sig) for sig in forwarded] == handlers


def test_one_json_document(tmp_path: Path) -> None:
    # A 1 s tolerance keeps a loaded host's late sleeps from failing verify.
    proc = launch(
        "--ranks", "4", "--", sys.executable, "-m", "prism_bench", "run",
        "selftest.sleep", "--target", str(tmp_path), "--set", "ops=10",
        "--set", f"tolerance_ns={10**9}",
        "--out", str(tmp_path / "out"), "--json",
    )  # fmt: skip
    record = json.loads(proc.stdout)
    assert (proc.returncode, record["status"], record["ranks"]["world_size"]) == (
        0,
        "ok",
        4,
    )
    assert record["ranks"]["launcher"] == "env"


def test_a_lost_rank_ends_the_job_within_the_grace(tmp_path: Path) -> None:
    """Three ranks of `selftest.sleep` run under `prism launch --grace-s 15` with
    `PRISM_RDZV_TIMEOUT_S` 5. Once ranks 1 and 2 ended setup, rank 1 stops on
    SIGSTOP with its link open and rank 2 dies on SIGKILL. Rank 0 meets the loss,
    writes the record, waits until at most 3.75 s, three quarters of
    `PRISM_RDZV_TIMEOUT_S`, after the loss at the end of the run for rank 1, which
    never sends its doc, and exits 4 by itself within the grace, with the record
    naming the loss. The test then kills rank 1, the only rank it stopped."""
    out = tmp_path / "out"
    proc = subprocess.Popen(
        [
            *LAUNCH, "--ranks", "3", "--grace-s", "15", "--",
            sys.executable, "-m", "prism_bench", "run", "selftest.sleep",
            "--target", str(tmp_path), "--set", "ops=200",
            "--set", "sleep_ns=10000000", "--set", f"tolerance_ns={10**9}",
            "--out", str(out),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PRISM_RDZV_TIMEOUT_S": "5"},
    )  # fmt: skip
    assert proc.stderr is not None
    watchdog = threading.Timer(120, proc.kill)
    watchdog.start()
    lines: list[str] = []
    ranks: dict[int, int] = {}
    set_up: set[int] = set()
    try:
        for line in proc.stderr:
            lines.append(line)
            if started := re.match(r"rank=(\d+) pid=(\d+)$", line.strip()):
                ranks[int(started[1])] = int(started[2])
            if ended := re.match(r"prism: rank ([12]) setup end", line):
                set_up.add(int(ended[1]))
                if set_up == {1, 2}:
                    os.kill(ranks[1], signal.SIGSTOP)
                    os.kill(ranks[2], signal.SIGKILL)
            if line.startswith("rank=0 exit="):
                os.kill(ranks[1], signal.SIGKILL)
        proc.wait(60)
    finally:
        watchdog.cancel()
        for pid in ranks.values():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
    stderr = "".join(lines)
    times = dict(
        re.findall(r"^rank=(\d+) exit=\d+ t=(\d+\.\d+)$", stderr, re.MULTILINE)
    )
    [path] = out.glob("*.json")
    record = json.loads(path.read_text())
    assert (proc.returncode, exits(stderr), record["error"], record["teardown"]) == (
        4,
        [("0", "4"), ("1", "137"), ("2", "137")],
        {"kind": "rank_lost", "message": "lost rank 2", "rank": 2, "capability": None},
        "failed",
    ), stderr
    assert float(times["0"]) - float(times["2"]) < 15, stderr


def test_inherited_slurm_vars(tmp_path: Path) -> None:
    slurm = {
        "SLURM_PROCID": "0",
        "SLURM_NTASKS": "1",
        "SLURM_LOCALID": "0",
        "SLURM_NODEID": "0",
        "SLURM_JOB_NODELIST": "n1",
        "SLURM_JOB_ID": "1",
        "SLURM_STEP_ID": "0",
        "SLURM_STEP_NODELIST": "n1",
        "SLURM_STEP_TASKS_PER_NODE": "1",
    }
    # Each rank writes its own file, because under PYTHONUNBUFFERED `print` writes
    # the newline apart from the line, so two ranks' lines can interleave on stdout.
    write = '"$0" -m prism_bench env --json > "$1/$PRISM_RANK.json"'
    proc = launch(
        "--ranks", "2", "--", "sh", "-c", write, sys.executable, str(tmp_path),
        env={**os.environ, **slurm},
    )  # fmt: skip
    assert proc.returncode == 0
    contexts = [
        json.loads(path.read_text())["context"] for path in tmp_path.glob("*.json")
    ]
    assert sorted((c["rank"], c["launcher"]) for c in contexts) == [
        (0, "env"),
        (1, "env"),
    ]
