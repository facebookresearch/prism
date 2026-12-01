# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`support.browser.Browser` against a fake Chromium that answers DevTools
commands on its pipe, or stays silent for its first few launches: a silent launch
is killed and made again, the last silent one's error names Chromium's stderr,
and once a launch has answered, the browser waits out answers that come later
than the startup window. Each startup window starts only once the fake has
started, and a window that should end with an answer lasts `HANG_S`, so how fast
the host starts or runs a process never decides a result."""

import select
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from support.browser import LAUNCHES, STARTUP_S, Browser
from support.ranks import HANG_S

# Launch n sleeps START_S, as a process on a loaded host starts late, writes
# "launch <n>" to stderr, then adds the n-th line to `launches`. The first SILENT
# launches read nothing and sleep; later ones answer every command.
FAKE = """\
import json, os, sys, time
time.sleep(START_S)
log = os.path.join(os.path.dirname(sys.argv[0]), "launches")
n = 1 + (sum(1 for _ in open(log)) if os.path.exists(log) else 0)
print(f"launch {n}", file=sys.stderr, flush=True)
with open(log, "a") as f:
    f.write("x\\n")
if n <= SILENT:
    time.sleep(600)
buf = b""
while True:
    chunk = os.read(3, 1 << 16)
    if not chunk:
        break
    buf += chunk
    while b"\\0" in buf:
        line, buf = buf.split(b"\\0", 1)
        msg = json.loads(line)
        result = {"targetId": "t1", "sessionId": "s1", "result": {}}
        os.write(4, json.dumps({"id": msg["id"], "result": result}).encode() + b"\\0")
"""


def fake_chrome(tmp_path: Path, silent: int, start_s: float = 0.0) -> Path:
    chrome = tmp_path / "chrome"
    head = f"#!{sys.executable} -IS\nSILENT = {silent}\nSTART_S = {start_s}\n"
    chrome.write_text(head + FAKE)
    chrome.chmod(0o755)
    return chrome


def launches(tmp_path: Path) -> int:
    log = tmp_path / "launches"
    return len(log.read_text().splitlines()) if log.exists() else 0


def started(tmp_path: Path) -> Callable[[], None]:
    """A `launched` hook for `Browser` that returns once the fake Chromium of
    the latest launch has written its stderr line, so the startup window
    holds none of the fake's own start-up. It fails after `HANG_S`."""
    seen = 0

    def wait() -> None:
        nonlocal seen
        seen += 1
        deadline = time.monotonic() + HANG_S
        while launches(tmp_path) < seen:
            assert time.monotonic() < deadline, f"launch {seen} never started"
            time.sleep(0.01)

    return wait


def test_an_answering_chromium_is_launched_once(tmp_path: Path) -> None:
    browser = Browser(str(fake_chrome(tmp_path, 0)), 800, 600, startup_s=HANG_S)
    try:
        assert browser.eval("1") is None
    finally:
        browser.close()
    assert launches(tmp_path) == 1


def test_a_silent_launch_is_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The browser's wait for an answer finds nothing at once while the latest
    launch is a silent one, as a window that ran out would, and waits `HANG_S`
    for the answering launch, so the host's speed never decides which launch
    answers."""
    chrome = fake_chrome(tmp_path, LAUNCHES - 1)
    real = select.select

    def silent(
        read: list[int], write: list[int], error: list[int], timeout: float
    ) -> tuple[list[int], list[int], list[int]]:
        if launches(tmp_path) < LAUNCHES:
            return [], [], []
        return real(read, write, error, timeout)

    monkeypatch.setattr("support.browser.select", SimpleNamespace(select=silent))
    browser = Browser(str(chrome), 800, 600, HANG_S, started(tmp_path))
    browser.close()
    assert launches(tmp_path) == LAUNCHES


@pytest.mark.parametrize("start_s", [0.0, 0.25], ids=["prompt", "late"])
def test_every_launch_silent_names_the_last_stderr(
    tmp_path: Path, start_s: float
) -> None:
    """Also when each fake starts later than the 0.1 s window lasts."""
    chrome = fake_chrome(tmp_path, LAUNCHES, start_s)
    with pytest.raises(RuntimeError) as got:
        Browser(str(chrome), 800, 600, 0.1, started(tmp_path))
    assert str(got.value) == (
        f"chromium sent nothing for 0.1 s (launch {LAUNCHES} of {LAUNCHES}); "
        f"chromium stderr: launch {LAUNCHES}"
    )
    assert launches(tmp_path) == LAUNCHES


class Late:
    """A host clock, `select`, and process wait on which Chromium's next answer,
    or its exit after the kill, comes `late_s` after the wait for it starts. A
    shorter wait finds nothing and moves the clock by its whole length."""

    def __init__(self, late_s: float) -> None:
        self.late_s = late_s
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def _answered(self, timeout: float) -> bool:
        self.now += min(timeout, self.late_s)
        return timeout >= self.late_s

    def select(
        self, read: list[int], write: list[int], error: list[int], timeout: float
    ) -> tuple[list[int], list[int], list[int]]:
        if not self._answered(timeout):
            return [], [], []
        return select.select(read, write, error, HANG_S)

    def wait(self, proc: subprocess.Popen[bytes]) -> Callable[[float], int]:
        real = proc.wait

        def wait(timeout: float) -> int:
            if not self._answered(timeout):
                raise subprocess.TimeoutExpired(proc.args, timeout)
            return real(HANG_S)

        return wait


def test_waits_after_startup_outlast_the_startup_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the launch answered, an `eval` whose answer comes twice the startup
    window late, and Chromium's exit as late after the kill, are each waited
    out."""
    browser = Browser(str(fake_chrome(tmp_path, 0)), 800, 600, startup_s=HANG_S)
    late = Late(2 * STARTUP_S)
    with monkeypatch.context() as patch:
        patch.setattr("support.browser.time", late)
        patch.setattr("support.browser.select", late)
        patch.setattr(browser._proc, "wait", late.wait(browser._proc))
        try:
            got = browser.eval("1")
        finally:
            browser.close()
    assert (got, late.now) == (None, 4 * STARTUP_S)
