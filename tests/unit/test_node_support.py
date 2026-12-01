# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A node that cannot serve `support.fake_dom` fails only the tests that call node.
A `PRISM_NODE` that names no executable fails each test module that imports
`support.node` when pytest collects it. A node that exits, prints a line that is
not JSON, or lacks its interpreter fails each test that calls node, and a node that
never answers holds back no test that does not call node. `close` kills node, so a
node that outlives the end of its input holds back no exit."""

import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from support import fake_dom

ROOT = Path(__file__).resolve().parents[2]
PAGE = '<script type="application/json" id="ping">0</script><script></script>'
NODE_TEST = (
    "from support import fake_dom\n\n\n"
    "def test_page() -> None:\n"
    f'    assert fake_dom.dom({PAGE!r}, "ping")["text"] == "0"\n'
)
SILENT = "#!/bin/sh\nexec cat >/dev/null\n"
"""A node that reads each request and never answers."""
SLEEPER = "#!/bin/sh\nexec sleep 600\n"
"""A node that never reads its input, so the end of the input does not end it."""


def serve(script: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Serve `fake_dom` from a new `_Node`, whose node is an executable that runs
    `script`."""
    node = tmp_path / "node"
    node.write_text(script)
    node.chmod(0o755)
    monkeypatch.setenv("PRISM_NODE", str(node))
    monkeypatch.setattr(fake_dom, "_node", fake_dom._Node())


def test_start_waits_for_no_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`start` returns once node runs, so a node that never answers holds back no
    setup."""
    serve(SILENT, tmp_path, monkeypatch)
    started = threading.Thread(target=fake_dom.start, daemon=True)
    try:
        started.start()
        started.join(10)
        assert not started.is_alive()
        assert fake_dom._node._proc is not None
        assert fake_dom._node._proc.poll() is None
    finally:
        fake_dom._node.close()


def test_close_kills_node_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`close` kills node and reaps it, so a node that outlives the end of its input
    holds back no exit of the test process."""
    serve(SLEEPER, tmp_path, monkeypatch)
    fake_dom.start()
    proc = fake_dom._node._proc
    assert proc is not None
    closing = threading.Thread(target=fake_dom._node.close, daemon=True)
    try:
        closing.start()
        closing.join(2)
        assert (closing.is_alive(), proc.returncode) == (False, -signal.SIGKILL)
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("script", "on_path", "select", "summary", "error"),
    [
        pytest.param(
            None,
            False,
            "",
            "1 passed, 1 error",
            "FileNotFoundError: PRISM_NODE={node} is not an executable",
            id="missing",
        ),
        pytest.param(
            "#!/bin/sh\nexit 0\n",
            False,
            "",
            "1 failed, 1 passed",
            "RuntimeError: node running fake_dom.js exited with 0",
            id="exits",
        ),
        pytest.param(
            "#!/bin/sh\necho 'SyntaxError: Unexpected token' >&2\nexit 1\n",
            True,
            "",
            "1 failed, 1 passed",
            "RuntimeError: node running fake_dom.js exited with 1",
            id="on-path",
        ),
        pytest.param(
            "#!/bin/sh\necho v0.0.0\nexec cat\n",
            False,
            "",
            "1 failed, 1 passed",
            "json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)",
            id="banner",
        ),
        pytest.param(
            "#!/no/such/interpreter\n",
            False,
            "",
            "1 failed, 1 passed",
            "FileNotFoundError: [Errno 2] No such file or directory: '{node}'",
            id="no-interpreter",
        ),
        pytest.param(SILENT, False, "test_free.py", "1 passed", None, id="silent"),
    ],
)
def test_a_bad_node_fails_only_the_tests_that_need_node(
    tmp_path: Path,
    script: str | None,
    on_path: bool,
    select: str,
    summary: str,
    error: str | None,
) -> None:
    """A session of a test that needs no node and one that asks fake_dom for a
    page, with tests/conftest.py as a plugin, or of the first test alone, ends with
    `summary` and raises `error`. Integration, because each case starts a pytest
    process, which took 1.1 to 1.2 s with coverage, -n 8 on 8 pinned CPUs."""
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_free.py").write_text("def test_free() -> None:\n    pass\n")
    (tests / "test_node.py").write_text(NODE_TEST)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    node = bin_dir / "node"
    if script is not None:
        node.write_text(script)
        node.chmod(0o755)
    path = os.pathsep.join([str(ROOT / "tests"), os.environ.get("PYTHONPATH", "")])
    env = {**os.environ, "PYTHONPATH": path}
    if on_path:
        env.pop("PRISM_NODE", None)
        env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    else:
        env["PRISM_NODE"] = str(node)
    argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    argv += ["-p", "conftest", "--basetemp", str(tmp_path / "base")]
    argv += ["--continue-on-collection-errors", str(tests / select)]
    run = subprocess.run(
        argv,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    last = re.sub(r" in [0-9.]+s$", "", run.stdout.rstrip().rpartition("\n")[2])
    code = 0 if error is None else 1
    assert (run.returncode, last) == (code, summary), run.stdout + run.stderr
    raised = [s[1:].strip() for s in run.stdout.splitlines() if s.startswith("E ")]
    assert error is None or error.format(node=node) in raised, run.stdout
