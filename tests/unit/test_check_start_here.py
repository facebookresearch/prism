# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The checker of docs/start-here.md reads console, file, and other blocks as its
docstring says, matches shown output up to numbers, hex ids, duration and byte-rate
units, the timing qualifiers a loaded host adds, and
`...` elisions, and parses cluster commands with the CLI parser. It runs
the page in a temp dir, without the caller's venv, `PYTHONPATH`, `PYTHONHOME`,
`PRISM_*`, and `GIT_*` variables and with no global or system git config, stops at
the first failed command, and reports it, each differing output, and a script that
ends early. The tests make the repository they clone under `git_env`, so a caller's
`GIT_DIR` repository stays as it was."""

import os
import re
import subprocess
import sys
from pathlib import Path

import check_start_here
import pytest
from check_start_here import CLONE_URL, Command, matches, parses, read_page, run

PAGE = """# Page

```console
$ echo one 1
one 1
$ true
```

```text notes.txt
line a
```

```bash
prism remote follow --campaign c
  prism not at column 0
ssh login1
```
"""


def test_read_page() -> None:
    page = read_page(PAGE)
    assert page.commands == [
        Command(line=4, text="echo one 1", shown=["one 1"]),
        Command(line=6, text="true", shown=[]),
    ]
    assert page.parse_only == [(14, "prism remote follow --campaign c")]
    assert (
        page.script[2] == "cat > notes.txt <<'@@start-here@@'\nline a\n@@start-here@@"
    )


@pytest.mark.parametrize(
    ("shown", "actual", "ok"),
    [
        pytest.param(
            ["runs/one/metadata.create-20261031T005736Z-0d327b73.json"],
            ["runs/one/metadata.create-20261101T120000Z-ffa01b22.json"],
            True,
            id="run-id",
        ),
        pytest.param(
            ["runs/one/metadata.create-20261101T002852Z-556f1ea9.json"],
            ["runs/one/metadata.create-20261119T213031Z-bcaaebab.json"],
            True,
            id="run-id-hex-without-digits",
        ),
        pytest.param(["a bad face"], ["a bed face"], False, id="hex-word-differs"),
        pytest.param(["verdict: pass"], ["verdict: fail"], False, id="word"),
        pytest.param(["p99  130.50 us"], ["p99 1.20 ms"], True, id="unit-and-spaces"),
        pytest.param(
            ["data.write: 1.11 GB/s at 2 ranks"],
            ["data.write: 762.81 MB/s at 2 ranks"],
            True,
            id="rate-unit",
        ),
        pytest.param(["999.00 kB/s"], ["1.00 MB/s"], True, id="rate-unit-kilo"),
        pytest.param(
            ["912 creates/s"], ["1,204,551 creates/s"], True, id="digit-groups"
        ),
        pytest.param(["33,722 creates/s"], ["99.5 creates/s"], True, id="decimal"),
        pytest.param(["912 creates/s"], ["912 deletes/s"], False, id="op-unit"),
        pytest.param(["a"], ["a", "b"], False, id="unshown-line"),
        pytest.param(["a", "b"], ["a"], False, id="missing-line"),
        pytest.param(["a", "...", "d"], ["a", "b", "c", "d"], True, id="elide"),
        pytest.param(["a", "...", "d"], ["a", "b", "c"], False, id="elide-no-end"),
        pytest.param(["row 7 ..."], ["row 9 good; slow ok"], True, id="prefix"),
        pytest.param(["row 7 ..."], ["rows 9 good"], False, id="prefix-differs"),
        pytest.param(["a"], ["a", "", " "], True, id="trailing-blank"),
    ],
)
def test_matches(shown: list[str], actual: list[str], ok: bool) -> None:
    assert matches(shown, actual) is ok


# docs/start-here.md's answers and side-by-side row of the second run, as shown
# and as a CI runner printed them, whose timing degraded.
ANSWERS = [
    (
        "  data.write: 1.19 GB/s at 2 ranks on 1 node, 3 repeats, op latency max"
        " 4.24 ms against p50 3.08 ms (1.38x)"
    ),
    (
        "  metadata.create: 22,378 creates/s at 2 ranks on 1 node, 3 repeats, op latency"
        " p99 301 µs against p50 73.2 µs (4.12x)"
    ),
    (
        "data.write ranks=2 write-4194304  1.35 GB/s  1.21 GB/s to 1.36 GB/s  3"
        "  1.19 GB/s  1.10 GB/s to 1.25 GB/s  3  0.88x  -"
    ),
]
LOADED = [
    "  data.write: 2.13 GB/s at 2 ranks on 1 node, 3 repeats, hollow: degraded timing",
    (
        "  metadata.create: 20,410 creates/s at 2 ranks on 1 node, 3 repeats, hollow:"
        " busy client, degraded timing"
    ),
    (
        "data.write ranks=2 write-4194304  1.35 GB/s  1.21 GB/s to 1.36 GB/s  3"
        "  2.13 GB/s  1.95 GB/s to 2.20 GB/s  3  1.58x  second: degraded timing"
    ),
]


@pytest.mark.parametrize(
    ("actual", "ok"),
    [
        pytest.param(LOADED, True, id="loaded"),
        pytest.param(
            [
                *LOADED[:2],
                LOADED[2].replace("second:", "first: work exhausted; second:"),
            ],
            True,
            id="both-sides",
        ),
        pytest.param(
            [LOADED[0].replace("GB/s", "creates/s"), *LOADED[1:]], False, id="unit"
        ),
        pytest.param(LOADED[1:], False, id="missing-row"),
        pytest.param(
            [LOADED[0].replace("degraded timing", "under 3 repeats"), *LOADED[1:]],
            False,
            id="hollow-not-from-load",
        ),
        pytest.param(
            [*LOADED[:2], LOADED[2].replace("degraded timing", "run failed")],
            False,
            id="reason-not-from-load",
        ),
        pytest.param(
            [ANSWERS[0], ANSWERS[1].split(", op latency")[0], ANSWERS[2]],
            False,
            id="no-latency-when-solid",
        ),
        pytest.param(
            [ANSWERS[0].split(", op latency")[0], *ANSWERS[1:]],
            False,
            id="no-max-latency-when-solid",
        ),
        pytest.param(
            [*LOADED[:2], LOADED[2].replace("1.58x", "1.58x 3")], False, id="column"
        ),
    ],
)
def test_matches_allows_timing_of_a_loaded_host(actual: list[str], ok: bool) -> None:
    assert matches(ANSWERS, actual) is ok


@pytest.mark.parametrize(
    ("actual", "ok"),
    [
        (
            "  data.write: 1.97 GB/s at 1 rank on 1 node, 1 repeat, hollow: busy client",
            True,
        ),
        (
            (
                "  data.write: 1.97 GB/s at 1 rank on 1 node, 1 repeat, hollow: under 3"
                " repeats, hollow: busy client"
            ),
            False,
        ),
    ],
)
def test_matches_replaces_under_repeats_on_a_loaded_host(actual: str, ok: bool) -> None:
    shown = (
        "  data.write: 1.94 GB/s at 1 rank on 1 node, 1 repeat, hollow: under 3 repeats"
    )
    assert matches([shown], [actual]) is ok


@pytest.mark.parametrize(
    ("line", "ok"),
    [
        ("prism remote follow --campaign c --report-out r", True),
        ("prism remote folow --campaign c", False),
        ("prism remote submit --site s --plan p --campaign c", False),
    ],
)
def test_parses(line: str, ok: bool) -> None:
    assert parses(line) is ok


def test_run_reports_first_failure(tmp_path: Path) -> None:
    page = read_page(
        "```text f.txt\nhello 1\n```\n\n```console\n$ cat f.txt\nhello 2\n"
        "$ echo two\none\n$ echo oops >&2; false\nnever shown\n$ touch ran\n```\n"
    )
    failures, _ = run(page, tmp_path)
    assert failures == [
        "line 8: output differs: echo two\n--- shown\none\n--- printed\ntwo",
        "line 10: exit 1: echo oops >&2; false\noops",
    ]
    assert not (tmp_path / "ran").exists()


def test_run_reports_a_shell_that_ends(tmp_path: Path) -> None:
    page = read_page("```console\n$ echo a\n$ exit 0\n$ echo b\n```\n")
    assert run(page, tmp_path)[0] == ["line 3: the script ended in: exit 0"]


def test_run_drops_the_callers_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "PYTHONHOME",
        "PRISM_RDZV_TIMEOUT_S",
        "GIT_DIR",
        "GIT_CONFIG_GLOBAL",
    ):
        monkeypatch.setenv(name, "/caller")
    page = read_page(
        "```console\n"
        "$ echo ${VIRTUAL_ENV-none} ${PYTHONPATH-none} ${PYTHONHOME-none}"
        " ${PRISM_RDZV_TIMEOUT_S-none} ${GIT_DIR-none}\n"
        "none none none none none\n"
        '$ test "$GIT_CONFIG_GLOBAL $GIT_CONFIG_NOSYSTEM" = "/dev/null 1"\n'
        "$ echo ${PRISM_LOCAL_SPOOL#$PWD}\n/spool\n```\n"
    )
    assert run(page, tmp_path)[0] == []


def test_run_gives_commands_empty_stdin(tmp_path: Path) -> None:
    read, write = os.pipe()
    os.write(write, b"typed\n")
    os.close(write)
    saved = os.dup(0)
    os.dup2(read, 0)
    try:
        failures, _ = run(
            read_page("```console\n$ cat; echo end\nend\n```\n"), tmp_path
        )
    finally:
        os.dup2(saved, 0)
        os.close(saved)
        os.close(read)
    assert failures == []


@pytest.fixture
def repo(tmp_path: Path, git_env: None) -> Path:
    """A repository whose one commit adds the empty file `f`."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "f").touch()
    for argv in (["init", "-q"], ["add", "f"], ["commit", "-q", "-m", "f"]):
        subprocess.run(["git", "-C", str(repo), *argv], check=True)
    return repo


def test_repo_leaves_the_callers_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """A caller that exports `GIT_DIR`, as `git rebase --exec` does in a linked work
    tree, keeps its repository as it was while `repo` makes its own."""
    caller = tmp_path / "caller"
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "init", "-q", str(caller)], env=env, check=True)

    def files() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in caller.rglob("*") if p.is_file()}

    before = files()
    monkeypatch.setenv("GIT_DIR", str(caller / ".git"))
    request.getfixturevalue("repo")
    assert files() == before


@pytest.mark.parametrize(("shown", "code"), [("f", 0), ("g", 1)])
def test_main_clones_and_moves_the_start_dir(
    shown: str,
    code: int,
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    start = tmp_path / "start"
    page = tmp_path / "page.md"
    page.write_text(
        f"```console\n$ git clone -q {CLONE_URL}\n$ ls prism\n{shown}\n"
        f"$ mkdir {start}\n```\n"
    )
    monkeypatch.setattr(check_start_here, "PAGE", page)
    monkeypatch.setattr(check_start_here, "START", str(start))
    monkeypatch.setattr(sys, "argv", ["check_start_here.py", "--repo", str(repo)])
    assert check_start_here.main() == code
    assert not start.exists()
    summary = capsys.readouterr().out.splitlines()[-1]
    assert re.sub(r"[\d.]+ s$", "N s", summary) == (
        f"start-here: 3 commands, 1 outputs compared, 0 cluster commands parsed, "
        f"{code} failures, N s"
    )
