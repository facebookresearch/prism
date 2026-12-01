# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/derive_agent_profile.py` without network: the gap rule, the nearest-rank
quantiles to 6 significant digits, a whole derivation from served pages, the pin
checks around the reads, and the refusals; the tool call classes and whole mix
derivations from served pages; the step record rule and a whole record
derivation from served pages; the file kind rule, the tree counts, and a whole
tree derivation from a served tarball; and an env's walk, the license check of
its wheels, and a whole env derivation from stand-in installs."""

import hashlib
import io
import json
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
from email.message import Message
from fractions import Fraction
from http.client import IncompleteRead
from importlib import metadata
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import derive_agent_profile
import pytest
from derive_agent_profile import (
    API,
    SOURCES,
    bash_calls,
    check_licenses,
    classify_shell,
    env_tables,
    fetch_json,
    kind_of,
    main,
    nearest_rank,
    step_records,
    think_gaps,
    think_profile,
    tree_histograms,
)

from prism_bench.scenarios.reposhape import FileKind

PIN = {
    "sha": SOURCES["public-openhands"][2][0].revision,
    "cardData": {"license": "mit"},
}
HEAD_URL = API + "OpenHands/openhands-feedback"
MOVED = (
    f"source OpenHands/openhands-feedback moved from {PIN['sha']} to {'1' * 40}; "
    "pin the new revision in SOURCES and bump the version"
)
ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=OpenHands%2Fopenhands-feedback"
    "&config=default&split=train&offset={}&length=2"
)


def event(source: str | None, second: float, **kind: str) -> dict[str, Any]:
    """Return a trajectory event of `source` at `second` past noon, with its
    `action` or `observation`."""
    return {"source": source, "timestamp": f"2024-10-06T12:00:{second:09.6f}"} | kind


def test_think_gaps_rule() -> None:
    trajectory = [
        event("environment", 10.0, observation="run"),
        {"source": "agent", "action": "run", "timestamp": None},
        event("agent", 12.5, action="run"),
        event("agent", 13.0, action="run"),
        event("agent", 14.0, observation="run"),
        event("agent", 19.0, action="message"),
        event("agent", 20.0, action="run"),
        event(None, 21.0, observation="read"),
        event("agent", 21.5, action="read"),
        event("environment", 22.0, observation="run"),
        event("user", 23.0, action="message"),
        event("agent", 30.0, action="run"),
        event("user", 31.0, observation="run"),
        event("agent", 32.0, action="run"),
        event("environment", 40.0, observation="run"),
        event("agent", 41.25, action="edit"),
    ]
    assert think_gaps(trajectory) == [2.5, 0.5, 1.25]


def test_nearest_rank() -> None:
    values = [float(v) for v in range(1, 11)]
    ps = [Fraction(0), Fraction(1, 10), Fraction(11, 20), Fraction(1)]
    assert [nearest_rank(values, p) for p in ps] == [1.0, 1.0, 6.0, 10.0]


def test_think_profile_rounds() -> None:
    _, version, (source,) = SOURCES["public-openhands"]
    profile = think_profile("public-openhands", version, source, [1.23456789])
    assert {s for _, s in profile.quantiles} == {1.23457}


def serve(
    monkeypatch: pytest.MonkeyPatch,
    heads: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> list[str]:
    """Serve `heads` in turn to the pin checks, the last one from then on, and
    `rows` in pages of 2, and return the URLs fetched."""
    fetched = []

    def fetch(url: str) -> Any:
        fetched.append(url)
        if url.startswith(API):
            return heads.pop(0) if len(heads) > 1 else heads[0]
        query = parse_qs(urlsplit(url).query)
        offset = int(query["offset"][0])
        page = rows[offset : offset + int(query["length"][0])]
        return {"num_rows_total": len(rows), "rows": [{"row": r} for r in page]}

    monkeypatch.setattr(derive_agent_profile, "fetch_json", fetch)
    monkeypatch.setattr(derive_agent_profile, "PAGE", 2)
    return fetched


def test_derive_writes_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three rows over two pages give the gaps 1, 2, and 4 s, so the quantile is
    1 s up to p 1/3, 2 s up to p 2/3, and 4 s above."""
    trajectories = [
        [event("environment", 0.0, observation="run"), event("agent", g, action="run")]
        for g in (4.0, 1.0, 2.0)
    ]
    fetched = serve(monkeypatch, [PIN], [{"trajectory": t} for t in trajectories])
    assert main(["public-openhands", "--out-dir", str(tmp_path)]) == 0
    path = tmp_path / "think" / "public-openhands@1.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert json.loads(capsys.readouterr().out) == {"path": str(path), "sha256": digest}
    assert fetched == [HEAD_URL, ROWS_URL.format(0), ROWS_URL.format(2), HEAD_URL]
    doc = json.loads(path.read_text())
    quantiles = doc.pop("quantiles")
    assert doc == {
        "schema": "prism.think_profile/v1",
        "name": "public-openhands",
        "version": 1,
        "n": 3,
        "sources": [
            {
                "title": "OpenHands Feedback Dataset",
                "creator": "All Hands AI",
                "url": "https://huggingface.co/datasets/OpenHands/openhands-feedback",
                "revision": "facf45600d625510b98222ec584a8c9ac59272a2",
                "license": "MIT",
            }
        ],
    }
    assert len(quantiles) == 103
    assert quantiles[:1] + quantiles[33:35] + quantiles[66:68] + quantiles[-3:] == [
        [0.0, 1.0],
        [0.33, 1.0],
        [0.34, 2.0],
        [0.66, 2.0],
        [0.67, 4.0],
        [0.995, 4.0],
        [0.999, 4.0],
        [1.0, 4.0],
    ]
    assert path.read_text().startswith('{\n  "n": 3,\n  "name": "public-openhands",\n')


@pytest.mark.parametrize(
    ("heads", "message"),
    [
        (
            [PIN | {"sha": "1" * 40}],
            MOVED,
        ),
        (
            [PIN, PIN | {"sha": "1" * 40}],
            MOVED,
        ),
        (
            [PIN | {"cardData": {"license": "apache-2.0"}}],
            "source OpenHands/openhands-feedback now declares apache-2.0, SOURCES says MIT",
        ),
    ],
    ids=["moved", "moved_while_read", "relicensed"],
)
def test_derive_refuses_unpinned_source(
    heads: list[dict[str, Any]],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    serve(monkeypatch, heads, [{"trajectory": []}])
    with pytest.raises(SystemExit) as stop:
        main(["public-openhands", "--out-dir", str(tmp_path)])
    assert (stop.value.code, capsys.readouterr().err) == (
        2,
        f"derive_agent_profile.py: {message}\n",
    )
    assert list(tmp_path.iterdir()) == []


def test_refuses_existing_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A released file stops the tool before any fetch, and stays as it was."""
    fetched = serve(monkeypatch, [PIN], [])
    released = tmp_path / "think" / "public-openhands@1.json"
    released.parent.mkdir()
    released.write_text("{}\n")
    with pytest.raises(SystemExit) as stop:
        main(["public-openhands", "--out-dir", str(tmp_path)])
    assert (stop.value.code, capsys.readouterr().err) == (
        2,
        (
            "derive_agent_profile.py: profile public-openhands@1 exists; released "
            "profiles never change; set version 2 in SOURCES\n"
        ),
    )
    assert (fetched, released.read_text()) == ([], "{}\n")


def test_fetch_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def down(url: str, timeout: float) -> Any:
        raise URLError("down")

    monkeypatch.setattr(derive_agent_profile, "urlopen", down)
    with pytest.raises(SystemExit) as stop:
        main(["public-openhands", "--out-dir", str(tmp_path)])
    assert (stop.value.code, capsys.readouterr().err) == (
        4,
        f"derive_agent_profile.py: fetch {HEAD_URL} failed: <urlopen error down>\n",
    )


class CutShort(io.BytesIO):
    """An answer whose connection closes after 3 of its 8 bytes."""

    def read(self, size: int | None = -1) -> bytes:
        raise IncompleteRead(b"abc", 5)


@pytest.mark.parametrize(
    ("codes", "error", "sleeps"),
    [
        ([502, 200], None, 1),
        ([503] * 9 + [200], None, 9),
        ([503] * 10, "HTTP Error 503: down", 9),
        ([404, 200], "HTTP Error 404: down", 0),
        ([0, 200], None, 1),
        ([0] * 10, "IncompleteRead(3 bytes read, 5 more expected)", 9),
    ],
    ids=[
        "retried",
        "last_try",
        "tries_exhausted",
        "client_error",
        "cut_short",
        "cut_short_exhausted",
    ],
)
def test_fetch_retries_server_errors(
    codes: list[int],
    error: str | None,
    sleeps: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 5xx answer, or code 0 here, an answer that ends early, is tried again
    after 5 s, up to 10 tries in all, and any other error is not."""
    answers = iter(codes)
    slept: list[float] = []

    def answer(url: str, timeout: float) -> io.BytesIO:
        code = next(answers)
        if code == 0:
            return CutShort()
        if code != 200:
            raise HTTPError(url, code, "down", Message(), None)
        return io.BytesIO(b'{"ok": 1}')

    monkeypatch.setattr(derive_agent_profile, "urlopen", answer)
    monkeypatch.setattr(derive_agent_profile, "sleep", slept.append)
    if error is None:
        assert fetch_json(HEAD_URL) == {"ok": 1}
    else:
        with pytest.raises(OSError) as raised:
            fetch_json(HEAD_URL)
        assert str(raised.value) == f"fetch {HEAD_URL} failed: {error}"
    assert slept == [5] * sleeps


@pytest.mark.parametrize(
    ("command", "cls"),
    [
        ("sed -n 1,20p a.py", "view"),
        ("cat a.py | head", "view"),
        ("/usr/bin/tail -n 5 log", "view"),
        ("cd x && grep -rn foo .", "search"),
        ("cd x; grep -rn foo .", "other"),
        ("find . -name '*.py'", "find"),
        ("pwd && ls", "list"),
        ("sed -i s/a/b/ f", "edit"),
        ("sed -i.bak s/a/b/ f", "edit"),
        ("sed s/a/b/ f-i", "other"),
        ("sed s/a/b/ f", "other"),
        ("python3 -c \"open('test_a.py', 'w').write('x')\"", "edit"),
        ("python -m pytest --cov=a tests/test_writer.py", "test"),
        ("python3 - <<'EOF'\nprint(s.replace('a', 'b'))\nEOF", "edit"),
        ("python write.py", "run"),
        ("old=$(cat <<'OLD'\nx\nOLD\n) && python edit_via_str_replace a.py", "edit"),
        ("echo x > a.py", "edit"),
        ("echo done && git diff > p", "other"),
        ("python -m pytest -q", "test"),
        ("python reproduce_test.py", "test"),
        ("tox -e py", "test"),
        ('python3 -c "import a"', "run"),
        ("git status", "git"),
        ("ls -la || true", "list"),
        ("The fix is", "other"),
        ("cd x && ", "other"),
    ],
)
def test_classify_shell(command: str, cls: str) -> None:
    assert classify_shell(command) == cls


def test_bash_calls() -> None:
    """Every fenced block of an assistant message is a call, with or without a
    shell language, except a blank one or one in another language. A fence opens
    and closes only at the start of a line."""
    messages = [
        {"role": "system", "content": "```bash\nls\n```"},
        {"role": "user", "content": "```bash\nls\n```"},
        {"role": "assistant", "content": "THOUGHT: look\n\n```bash\ncat a.py\n```"},
        {"role": "assistant", "content": "```sh\ngit diff\n```\n```\nThe fix\n```"},
        {"role": "assistant", "content": "```bash\n \n```"},
        {"role": "assistant", "content": "no command"},
        {"role": "assistant", "content": "```python\nx=1\n```\nRun:\n```bash\nls\n```"},
        {"role": "assistant", "content": "```bash\necho '```' > a.md\n```"},
        {"role": "assistant", "content": "Run ```bash\nls\n``` now"},
    ]
    assert bash_calls(messages) == ["view", "git", "other", "list", "edit"]


def test_derive_writes_bash_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of the 3 pages of 3 rows, the seed picks pages 2 and 1, and the rows of
    page 0 do not count."""
    head = {"sha": SOURCES["bash-only"][2][0].revision, "cardData": {"license": "mit"}}
    rows = [
        {"messages": [{"role": "assistant", "content": f"```bash\n{command}\n```"}]}
        for command in (
            "git log",
            "git diff",
            "git status",
            "ls",
            "cat a",
            "cat b",
            "sed -i s/a/b/ f",
            "cat c",
            "pwd",
        )
    ]
    fetched = serve(monkeypatch, [head], rows)
    monkeypatch.setattr(derive_agent_profile, "TRAJECTORIES", 9)
    monkeypatch.setattr(derive_agent_profile, "SAMPLE_PAGES", 2)
    monkeypatch.setattr(derive_agent_profile, "SAMPLE_ROWS", 3)
    assert main(["bash-only", "--out-dir", str(tmp_path)]) == 0
    dataset = "Kwai-Klear%2FSWE-smith-mini_swe_agent_plus-trajectories-66k"
    pages = [
        f"https://datasets-server.huggingface.co/rows?dataset={dataset}"
        f"&config=default&split=train&offset={offset}&length=3"
        for offset in (6, 3)
    ]
    pin = API + "Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k"
    assert fetched == [pin, *pages, pin]
    doc = json.loads((tmp_path / "mix" / "bash-only@1.json").read_text())
    assert doc["calls"] == {
        "edit": {"shell": 1},
        "list": {"shell": 2},
        "view": {"shell": 3},
    }


def message(role: str, text: str | None) -> dict[str, Any]:
    """Return a trajectory message of `role` as SWE-agent-trajectories holds it."""
    return {"role": role, "text": text}


def test_step_records() -> None:
    """A step is an `ai` message with the `user` message after it: 32 bytes of
    JSON around the texts, and a newline. A step at the end, or before another
    `ai` message, has an empty observation, and `é` takes 6 bytes as `\\u00e9`."""
    trajectory = [
        message("system", None),
        message("user", "issue"),
        message("ai", "ls"),
        message("user", "a b"),
        message("ai", "think"),
        message("ai", "cat é"),
        message("user", ""),
        message("ai", "submit"),
    ]
    assert step_records(trajectory) == [38, 38, 43, 39]


def test_derive_writes_record_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every step of every row counts, between two pin checks."""
    _, version, (source,) = SOURCES["swe-agent-steps"]
    head = {"sha": source.revision, "cardData": {"license": "cc-by-4.0"}}
    rows = [
        {"trajectory": [message("ai", "a" * n), message("user", "")]}
        for n in (167, 67, 467)
    ]
    fetched = serve(monkeypatch, [head], rows)
    assert main(["swe-agent-steps", "--out-dir", str(tmp_path)]) == 0
    pin = API + "nebius/SWE-agent-trajectories"
    assert (fetched[0], fetched[-1], len(fetched)) == (pin, pin, 4)
    doc = json.loads(
        (tmp_path / "records" / f"swe-agent-steps@{version}.json").read_text()
    )
    quantiles = doc.pop("quantiles")
    assert doc == {
        "schema": "prism.record_profile/v1",
        "name": "swe-agent-steps",
        "version": 1,
        "n": 3,
        "sources": [
            {
                "title": "SWE-agent-trajectories",
                "creator": "Nebius",
                "url": "https://huggingface.co/datasets/nebius/SWE-agent-trajectories",
                "revision": "68195a1450865274106246d0d0296a1d6807b88e",
                "license": "CC-BY-4.0",
            }
        ],
    }
    assert quantiles[:1] + quantiles[33:35] + quantiles[66:68] + quantiles[-1:] == [
        [0.0, 100],
        [0.33, 100],
        [0.34, 200],
        [0.66, 200],
        [0.67, 500],
        [1.0, 500],
    ]


@pytest.mark.parametrize(
    ("name", "head", "size", "kind"),
    [
        ("test_x.py", b"", 0, "test"),
        ("x_test.py", b"\0", 1, "test"),
        ("x.py", b"\0", 1, "py"),
        ("README", b"hi\n", 3, "text"),
        ("img.png", b"\x89PNG\x00", 5, "data"),
        ("a.po", b"x" * 8191 + b"\xd0", 9000, "text"),
        ("a.po", b"x" * 8191 + b"\xd0", 8192, "data"),
        ("a.po", b"\xff" + b"x" * 8191, 9000, "data"),
    ],
    ids=["test_", "_test", "py", "text", "nul", "cut", "truncated", "invalid"],
)
def test_kind_rule(name: str, head: bytes, size: int, kind: str) -> None:
    """A head cut inside a multibyte character is text only when the file goes
    on past it."""
    assert kind_of(name, head, size) == kind


def test_tree_histograms() -> None:
    """Only directories that hold a file, or a directory that does, count, so `a`
    holds 0 files and is the one parent at depth 1."""
    files: dict[str, tuple[FileKind, int]] = {
        "README": ("text", 30),
        "a/b/x.py": ("py", 0),
        "a/b/y.py": ("py", 7),
        "c/z.dat": ("data", 9),
    }
    hist = tree_histograms(files)
    assert (hist["dirs_by_depth"], hist["parents_by_depth"]) == ([1, 2, 1], [1, 1, 0])
    assert hist["files_per_dir"] == [[(1, 1)], [(0, 1), (1, 1)], [(2, 1)]]
    kinds = hist["kinds"]
    assert {k: (v["count"], v["zero"]) for k, v in kinds.items()} == {
        "py": (2, 1),
        "test": (0, 0),
        "text": (1, 0),
        "data": (1, 0),
    }
    assert kinds["test"]["sizes"] == []
    assert kinds["py"]["sizes"] == [(i / 100, 7) for i in range(101)]


TARBALL = (
    "https://codeload.github.com/pytest-dev/pytest/tar.gz/"
    "08017d9ada4c72a7b6a78f7873c238070e24c982"
)


def tarball() -> bytes:
    """Return a gzip tar like a repository's, with a top directory, an empty
    directory, and a symlink."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name in ["top", "top/doc", "top/src"]:
            directory = tarfile.TarInfo(name)
            directory.type = tarfile.DIRTYPE
            tar.addfile(directory)
        for name, data in [
            ("top/README.md", b"# A repository for tests.\n\n\n\n"),
            ("top/src/m.py", b"x = 1\n"),
            ("top/src/test_m.py", b"assert True\n"),
            ("top/src/blob.bin", b"\0\1"),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("top/link.py")
        link.type, link.linkname = tarfile.SYMTYPE, "src/m.py"
        tar.addfile(link)
    return out.getvalue()


def test_derive_writes_tree_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tarball's empty directory and its symlink are left out."""
    fetched = []

    def serve(url: str, timeout: float) -> io.BytesIO:
        fetched.append(url)
        return io.BytesIO(tarball())

    monkeypatch.setattr(derive_agent_profile, "urlopen", serve)
    assert main(["repo-small", "--out-dir", str(tmp_path)]) == 0
    assert fetched == [TARBALL]
    doc = json.loads((tmp_path / "tree" / "repo-small@1.json").read_text())
    kinds = doc.pop("kinds")
    assert doc == {
        "schema": "prism.tree_profile/v1",
        "name": "repo-small",
        "version": 1,
        "sources": [
            {
                "title": "pytest",
                "creator": "Holger Krekel and others",
                "url": "https://github.com/pytest-dev/pytest",
                "revision": "08017d9ada4c72a7b6a78f7873c238070e24c982",
                "license": "MIT",
            }
        ],
        "dirs_by_depth": [1, 1],
        "parents_by_depth": [1, 0],
        "files_per_dir": [[[1, 1]], [[3, 1]]],
    }
    assert {k: (v["count"], v["sizes"][50][1]) for k, v in kinds.items()} == {
        "py": (1, 6),
        "test": (1, 12),
        "text": (1, 29),
        "data": (1, 2),
    }


def test_tree_fetch_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def down(url: str, timeout: float) -> Any:
        raise URLError("down")

    monkeypatch.setattr(derive_agent_profile, "urlopen", down)
    with pytest.raises(SystemExit) as stop:
        main(["repo-small", "--out-dir", str(tmp_path)])
    assert (stop.value.code, capsys.readouterr().err) == (
        4,
        f"derive_agent_profile.py: fetch {TARBALL} failed: <urlopen error down>\n",
    )


def make_prefix(prefix: Path) -> Path:
    """Make a venv-like environment at `prefix` with a script, `pyvenv.cfg`, a
    package of two modules, one empty, an empty `include`, a symlinked
    interpreter, and the symlink `lib64`, and return its site-packages."""
    site = prefix / "lib" / "python3.12" / "site-packages"
    (site / "pk").mkdir(parents=True)
    (prefix / "include").mkdir()
    (prefix / "bin").mkdir(exist_ok=True)
    (prefix / "bin" / "tool").write_text("tool\n")
    (prefix / "pyvenv.cfg").write_text("home = /usr/bin\n")
    (site / "pk" / "__init__.py").write_text("")
    (site / "pk" / "m.py").write_text("x = 1\n")
    (prefix / "bin" / "python").symlink_to("../pyvenv.cfg")
    (prefix / "lib64").symlink_to("lib")
    return site


def test_env_tables(tmp_path: Path) -> None:
    """The site-packages count as a tree of their own. `lib` and `lib/python3.12`
    hold nothing else and `include` nothing, so they do not count, and neither do
    the symlinks."""
    site = make_prefix(tmp_path / "env")
    tables = env_tables(tmp_path / "env", site, "pip 24.3.1, CPython 3.12.7")
    packages = tables.pop("site_packages")
    for doc, dirs, parents, files_per_dir, counts in [
        (tables, [1, 1], [1, 0], [[(1, 1)], [(1, 1)]], {"text": (2, 0)}),
        (packages, [1, 1], [1, 0], [[(0, 1)], [(2, 1)]], {"py": (2, 1)}),
    ]:
        assert (doc["dirs_by_depth"], doc["parents_by_depth"]) == (dirs, parents)
        assert doc["files_per_dir"] == files_per_dir
        got = {
            k: (v["count"], v["zero"]) for k, v in doc["kinds"].items() if v["count"]
        }
        assert got == counts
    assert packages["installer"] == "pip 24.3.1, CPython 3.12.7"


LICENSE_CLASSIFIERS = {
    "MIT": ["MIT License"],
    "BSD-3-Clause": ["BSD License"],
    "Apache-2.0 OR BSD-2-Clause": ["Apache Software License", "BSD License"],
}
"""The license classifiers of the wheels of `env-venv`, by license."""


def write_dist(site: Path, name: str, version: str, licenses: list[str]) -> None:
    """Write the metadata of the installed package `name` to `site`, with a
    classifier of each of `licenses`."""
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    lines += [f"Classifier: License :: OSI Approved :: {c}" for c in licenses]
    (info / "METADATA").write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(
    ("name", "licenses", "message"),
    [
        ("mpmath", ["BSD License"], None),
        ("packaging", ["Apache Software License", "BSD License"], None),
        (
            "mpmath",
            ["GNU General Public License v3 (GPLv3)"],
            (
                "source mpmath declares GNU General Public License v3 (GPLv3), "
                "SOURCES says BSD-3-Clause"
            ),
        ),
        (
            "packaging",
            ["Apache Software License"],
            (
                "source packaging declares Apache Software License, SOURCES says "
                "Apache-2.0 OR BSD-2-Clause"
            ),
        ),
        (
            "mpmath",
            [],
            "source mpmath declares no license, SOURCES says BSD-3-Clause",
        ),
    ],
)
def test_check_licenses(
    name: str, licenses: list[str], message: str | None, tmp_path: Path
) -> None:
    """A wheel's license classifiers must name the families of its license in
    `SOURCES`, each `OR` term's first part."""
    write_dist(tmp_path, name, "1.0", licenses)
    if message is None:
        check_licenses(SOURCES["env-venv"][2], tmp_path)
    else:
        with pytest.raises(ValueError) as err:
            check_licenses(SOURCES["env-venv"][2], tmp_path)
        assert str(err.value) == message


def fake_installs(
    monkeypatch: pytest.MonkeyPatch, licenses: dict[str, list[str]]
) -> list[Any]:
    """Stand in for the venv and pip commands with an install of each source whose
    license classifiers `licenses` gives by its license, and return each command,
    the pip command followed by the lines of its requirements file."""
    commands: list[Any] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        if command[2] == "pip":
            commands.append(Path(command[-1]).read_text().splitlines())
            site = make_prefix(Path(command[5]).parents[1])
            for source in SOURCES["env-venv"][2]:
                write_dist(
                    site, source.title, source.revision, licenses[source.license]
                )
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    return commands


def test_derive_writes_env_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tool makes a venv at a path of one length and installs the pinned
    wheels by their hashes into it, with no user configuration and no other
    package, then counts it."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(platform, "python_version", lambda: "3.12.16+local")
    commands = fake_installs(monkeypatch, LICENSE_CLASSIFIERS)
    assert main(["env-venv", "--out-dir", str(tmp_path)]) == 0
    prefix = commands[0][-1]
    assert re.fullmatch("/tmp/prism-env-[^/]{8}/env", prefix)
    assert commands == [
        [sys.executable, "-m", "venv", "--without-pip", prefix],
        [
            *(sys.executable, "-m", "pip", "--isolated", "--python"),
            *(f"{prefix}/bin/python", "install", "--no-deps", "--only-binary"),
            *(":all:", "--require-hashes", "--quiet", "--disable-pip-version-check"),
            *("-r", prefix.replace("/env", "/requirements.txt")),
        ],
        [
            f"{s.title}=={s.revision} --hash=sha256:{s.sha256}"
            for s in SOURCES["env-venv"][2]
        ],
    ]
    assert commands[2][0] == (
        "pip==24.3.1 --hash=sha256:"
        "3790624780082365f47549d032f3770eeb2b1e8bd1f7b2e02dace1afa361b4ed"
    )
    assert not Path(prefix).exists()
    doc = json.loads((tmp_path / "tree" / "env-venv@1.json").read_text())
    assert [s.get("sha256") for s in doc["sources"]] == [
        s.sha256 for s in SOURCES["env-venv"][2]
    ]
    site = doc["site_packages"]
    assert site["installer"] == f"pip {metadata.version('pip')}, CPython 3.12.16+local"
    assert (doc["dirs_by_depth"], site["dirs_by_depth"]) == ([1, 1], [1, 7])
    counts = {k: v["count"] for k, v in site["kinds"].items()}
    assert counts == {"py": 2, "test": 0, "text": 6, "data": 0}


def test_derive_refuses_other_wheel_license(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_installs(monkeypatch, LICENSE_CLASSIFIERS | {"BSD-3-Clause": ["MIT License"]})
    with pytest.raises(SystemExit) as stop:
        main(["env-venv", "--out-dir", str(tmp_path)])
    assert (stop.value.code, capsys.readouterr().err) == (
        2,
        (
            "derive_agent_profile.py: source mpmath declares MIT License, SOURCES "
            "says BSD-3-Clause\n"
        ),
    )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("stderr", "last"),
    [
        ("Collecting pip\nERROR: no matching wheel\n", "ERROR: no matching wheel"),
        ("", ""),
    ],
)
def test_install_failure(
    stderr: str,
    last: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A failed command exits 4 naming it, its code, and its last line of stderr,
    and leaves no install behind."""

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, "", stderr)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SystemExit) as stop:
        main(["env-venv", "--out-dir", str(tmp_path)])
    err = capsys.readouterr().err
    prefix = re.search("(/tmp/prism-env-[^/]{8})/env", err)
    assert prefix is not None
    assert (stop.value.code, err) == (
        4,
        (
            f"derive_agent_profile.py: {sys.executable} -m venv --without-pip "
            f"{prefix[0]} exited 1: {last}\n"
        ),
    )
    assert not Path(prefix[1]).exists()
