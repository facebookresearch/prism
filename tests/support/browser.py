# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A headless Chromium driven over the DevTools protocol on a pipe, for tests that
need real layout, hit testing, and pointer events. The binary is `PRISM_CHROME`
when set, else the first of `CHROMES` on PATH; `find_chrome` returns None when
there is none, and the caller skips."""

from __future__ import annotations

import contextlib
import json
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from support.ranks import HANG_S

CHROMES = ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable")
SHIFT = 8  # The Shift bit of Input.dispatchMouseEvent's `modifiers`.


def find_chrome() -> str | None:
    """Return the Chromium to run, None when there is none. A `PRISM_CHROME` that
    names no executable raises FileNotFoundError, so a CI job that sets it never
    skips."""
    named = os.environ.get("PRISM_CHROME")
    if named:
        found = shutil.which(named)
        if found is None:
            raise FileNotFoundError(f"PRISM_CHROME={named} is not an executable")
        return found
    return next((p for p in map(shutil.which, CHROMES) if p), None)


# Chromium reads DevTools commands on fd 3 and answers on fd 4: this child maps the
# two pipe ends given as its first arguments there, then execs the rest.
_MAP_FDS = (
    "import os, sys; a, b = os.dup(int(sys.argv[1])), os.dup(int(sys.argv[2])); "
    "os.dup2(a, 3); os.dup2(b, 4); os.set_inheritable(3, True); "
    "os.set_inheritable(4, True); os.execv(sys.argv[3], sys.argv[3:])"
)
# Chromium on a loaded runner can start and never answer its first command; a new
# process does, so a launch that stays silent for `STARTUP_S` is killed and made
# again. `HANG_S` bounds every other wait for Chromium.
STARTUP_S = 30.0
LAUNCHES = 3


class Silent(RuntimeError):
    """Chromium sent no message within the deadline."""


class Browser:
    """One headless Chromium with one page of `width` by `height` CSS pixels.
    `open` loads a URL and waits for its load event; `eval` returns a JavaScript
    expression's JSON value; `click` and `move` send real mouse events at page
    coordinates; `errors` lists the uncaught exceptions of the page since it
    opened. A JavaScript exception in `eval`, or no answer within `HANG_S`,
    raises RuntimeError. A launch whose first command gets no answer within
    `startup_s` is killed and made again, up to `LAUNCHES` times; the last one's
    error ends with the tail of Chromium's stderr. `launched` runs after each
    launch, before its `startup_s` starts, so a test's fake Chromium can keep
    its own process start-up out of that window."""

    def __init__(
        self,
        chrome: str,
        width: int,
        height: int,
        startup_s: float = STARTUP_S,
        launched: Callable[[], None] = lambda: None,
    ) -> None:
        for launch in range(1, LAUNCHES + 1):
            self._launch(chrome)
            try:
                launched()
                target = self._call(
                    "Target.createTarget", {"url": "about:blank"}, timeout=startup_s
                )
                break
            except BaseException as e:
                stderr = self._stderr_tail()
                self.close()
                if not isinstance(e, Silent) or launch == LAUNCHES:
                    if isinstance(e, RuntimeError):
                        raise RuntimeError(
                            f"{e} (launch {launch} of {LAUNCHES}); "
                            f"chromium stderr: {stderr or '(empty)'}"
                        ) from e
                    raise
        try:
            self._session = self._call(
                "Target.attachToTarget",
                {"targetId": target["targetId"], "flatten": True},
            )["sessionId"]
            self.call("Page.enable")
            self.call("Runtime.enable")
            self.call(
                "Emulation.setDeviceMetricsOverride",
                {
                    "width": width,
                    "height": height,
                    "deviceScaleFactor": 1,
                    "mobile": False,
                },
            )
        except BaseException:
            self.close()
            raise

    def _launch(self, chrome: str) -> None:
        self._profile = tempfile.TemporaryDirectory(prefix="prism-chrome-")
        self._stderr = Path(self._profile.name) / "stderr.log"
        cmd_r, self._cmd = os.pipe()
        self._out, out_w = os.pipe()
        with self._stderr.open("wb") as stderr:
            self._proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    _MAP_FDS,
                    str(cmd_r),
                    str(out_w),
                    chrome,
                    "--headless=new",
                    "--remote-debugging-pipe",
                    "--no-sandbox",
                    "--disable-gpu",
                    "--no-first-run",
                    "--no-default-browser-check",
                    # Without it Chromium may wait on a desktop keyring that a runner lacks.
                    "--password-store=basic",
                    f"--user-data-dir={self._profile.name}",
                    "about:blank",
                ],
                pass_fds=(cmd_r, out_w),
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                start_new_session=True,
            )
        os.close(cmd_r)
        os.close(out_w)
        self._next = 0
        self._buf = b""
        self._events: list[dict[str, Any]] = []

    def _stderr_tail(self) -> str:
        lines = self._stderr.read_text(errors="replace").splitlines()
        return " | ".join(lines[-5:])

    def _read(self, timeout: float = HANG_S) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while b"\0" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self._out], [], [], left)[0]:
                raise Silent(f"chromium sent nothing for {timeout:g} s")
            chunk = os.read(self._out, 1 << 16)
            if not chunk:
                raise RuntimeError("chromium closed its DevTools pipe")
            self._buf += chunk
        line, self._buf = self._buf.split(b"\0", 1)
        return dict(json.loads(line))

    def _call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        session: str = "",
        timeout: float = HANG_S,
    ) -> dict[str, Any]:
        self._next += 1
        msg: dict[str, Any] = {"id": self._next, "method": method}
        msg["params"] = params or {}
        if session:
            msg["sessionId"] = session
        os.write(self._cmd, json.dumps(msg).encode() + b"\0")
        while True:
            got = self._read(timeout)
            if got.get("id") == self._next:
                if "error" in got:
                    raise RuntimeError(f"{method}: {got['error']['message']}")
                return dict(got["result"])
            self._events.append(got)

    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        return self._call(method, params, self._session)

    def open(self, url: str) -> None:
        self._events.clear()
        self.call("Page.navigate", {"url": url})
        while not any(e.get("method") == "Page.loadEventFired" for e in self._events):
            self._events.append(self._read())

    @property
    def errors(self) -> list[str]:
        return [
            e["params"]["exceptionDetails"]["exception"]["description"]
            for e in self._events
            if e.get("method") == "Runtime.exceptionThrown"
        ]

    def eval(self, expression: str) -> Any:
        got = self.call(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        if "exceptionDetails" in got:
            raise RuntimeError(got["exceptionDetails"]["exception"]["description"])
        return got["result"].get("value")

    def move(self, x: float, y: float) -> None:
        self.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})

    def click(self, x: float, y: float, modifiers: int = 0) -> None:
        """Move to (x, y), then press and release the left button there."""
        self.move(x, y)
        for kind in ("mousePressed", "mouseReleased"):
            self.call(
                "Input.dispatchMouseEvent",
                {
                    "type": kind,
                    "x": x,
                    "y": y,
                    "button": "left",
                    "clickCount": 1,
                    "modifiers": modifiers,
                },
            )

    def close(self) -> None:
        """Kill Chromium's process group and remove its profile."""
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._proc.pid, signal.SIGKILL)
        self._proc.wait(HANG_S)
        os.close(self._out)
        os.close(self._cmd)
        self._profile.cleanup()


def file_url(path: Path, search: str = "") -> str:
    return path.resolve().as_uri() + search
