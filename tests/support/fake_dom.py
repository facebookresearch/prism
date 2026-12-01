# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`dom` runs a page's script under `fake_dom.js` and returns what it answers, and
`charts` returns the value of an expression over chart.js the same way. One
node process serves every call of a test process. It starts on `start`, which
waits for no answer, or on the first call, is killed when the test process exits,
and starts again on the call after it exits. A script that raises, or a node that
dies during a call, raises RuntimeError with the script's stack or node's exit
code. A line from node that is not JSON raises the JSON error and kills node. node
writes its stderr to the test process's, so pytest shows it with the failing
test."""

from __future__ import annotations

import atexit
import contextlib
import json
import subprocess
from pathlib import Path
from typing import Any

from prism_bench.dashboard.job_page import JobView, job_script, render_job
from support.node import find_node

FAKE_DOM = Path(__file__).with_name("fake_dom.js")


class _Node:
    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None

    def _start(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            node = find_node()
            if node is None:
                raise RuntimeError(
                    "fake_dom.js needs node: set PRISM_NODE or put it on PATH"
                )
            self._proc = subprocess.Popen(
                [node, str(FAKE_DOM)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
        return self._proc

    def ask(self, request: list[str]) -> Any:
        proc = self._start()
        assert proc.stdin is not None and proc.stdout is not None
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"node running fake_dom.js exited with {proc.wait()}")
        try:
            answer = json.loads(line)
        except ValueError:
            proc.kill()
            proc.wait()
            raise
        if "error" in answer:
            raise RuntimeError(f"fake_dom.js: {answer['error']}")
        return answer["value"]

    def close(self) -> None:
        """Kill node and reap it, since no test needs node to end on its own."""
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()


_node = _Node()
atexit.register(_node.close)


def start() -> None:
    """Start the node process when there is a node to run, and wait for no answer,
    so node can load fake_dom.js before the first call of `dom` or `charts`."""
    if find_node() is not None:
        _node._start()


def dom(page: str, element: str, search: str = "", *events: str) -> Any:
    """Return the element whose id is `element`, or with `:url` the URL last saved,
    after the script of `page` runs at `search` and each of `events` fires, as
    `fake_dom.js` documents them."""
    return _node.ask([page, element, search, *events])


def with_job_script(page: str, run_id: str, script: str) -> str:
    """Return the page with a job script for the fake DOM to load."""
    return page.replace(
        "</body>",
        f'<script type="text/x-prism-job" data-src="jobs/{run_id}.js">'
        f"{script}</script></body>",
    )


def job_page(view: JobView) -> str:
    """Return a job page carrying its script for the fake DOM."""
    return with_job_script(render_job([view.run_id]), view.run_id, job_script(view))


def job_data(script: str) -> dict[str, Any]:
    """Return the document passed to prismJob in a job script."""
    _, call = script.splitlines()
    assert call.startswith("prismJob(") and call.endswith(");")
    doc: dict[str, Any] = json.loads(call[9:-2])
    return doc


CHART_JS = Path(__file__).resolve().parents[2] / "src/prism_bench/dashboard/chart.js"


def charts(expr: str) -> Any:
    """Return the JSON value of the JavaScript expression `expr` once chart.js has
    defined `charts`, from the node process that serves `dom`, so no call starts
    a node of its own."""
    page = (
        '<script type="application/json" id="value">null</script><script>'
        f"{CHART_JS.read_text()}\n"
        f'document.getElementById("value").textContent = JSON.stringify({expr});'
        "</script>"
    )
    return json.loads(dom(page, "value")["text"])
