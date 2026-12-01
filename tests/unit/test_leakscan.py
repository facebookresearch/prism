# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The leakscan JSON document and exit codes, of the tree scan, of the scan of a git
archive, and of the scan of a git range, how each reads the files inside compressed
files, and what the public patterns of `tools/leak_patterns.txt` flag. A `|` splits
each planted path and citation in this file, and the tests remove it, so no scan of
this repository flags the file itself."""

import errno
import gzip
import io
import json
import lzma
import os
import secrets
import shutil
import stat
import subprocess
import sys
import tarfile
import tracemalloc
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import IO, Any, Literal

import leakscan
import pytest
from leakscan import compressed_kind, is_binary, main
from support.forked import in_fork

ROOT = Path(__file__).resolve().parents[2]
PATTERNS = ROOT / "tools" / "leak_patterns.txt"
HIT = {"path": "a/notes.txt", "line": 3, "pattern": "zq-synthetic-[0-9]+"}


@pytest.mark.parametrize(
    ("line3", "dangling_link", "code", "hits"),
    [
        pytest.param("deploy to ZQ-Synthetic-7", False, 1, [HIT], id="hit"),
        pytest.param("plain", False, 0, [], id="clean"),
        pytest.param("\fdeploy to ZQ-Synthetic-7", False, 1, [HIT], id="form-feed"),
        pytest.param("plain", True, 0, [], id="dangling-symlink"),
    ],
)
def test_scan(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    line3: str,
    dangling_link: bool,
    code: int,
    hits: list[dict[str, object]],
) -> None:
    # A comment or blank denylist line read as a pattern would hit b.txt, a scanned
    # binary would hit blob.bin, and a scanned .git file, which a linked work tree
    # holds, would hit .git.
    denylist = tmp_path / "deny.txt"
    denylist.write_text("# owner notes\n\nzq-synthetic-[0-9]+\n")
    root = tmp_path / "tree"
    (root / "a").mkdir(parents=True)
    (root / "a" / "notes.txt").write_text(f"one\ntwo\n{line3}\n")
    (root / "b.txt").write_text("# owner notes\nplain\n")
    (root / "blob.bin").write_bytes(b"\x00ZQ-SYNTHETIC-7")
    (root / ".git").write_text("gitdir: ZQ-Synthetic-7\n")
    if dangling_link:
        (root / "a" / "gone.txt").symlink_to(root / "absent.txt")

    got = main(["--denylist", str(denylist), str(root)])

    assert got == code
    assert json.loads(capsys.readouterr().out) == {
        "hits": hits,
        "files_scanned": 2,
        "files_skipped_binary": 1,
        "members_scanned": 0,
        "text_files_scanned": 2,
    }


@pytest.mark.parametrize(
    ("denylist", "root", "git", "message"),
    [
        pytest.param("absent.txt", ".", [], "denylist not found", id="denylist"),
        pytest.param("deny.txt", "absent", [], "root not found", id="root"),
        pytest.param("deny.txt", "empty", [], "no text file to scan", id="empty"),
        pytest.param(
            "deny.txt", ".", ["--git", "HEAD"], "not a git repository", id="git"
        ),
    ],
)
@pytest.mark.usefixtures("git_env")
def test_missing_path_exits_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    denylist: str,
    root: str,
    git: list[str],
    message: str,
) -> None:
    (tmp_path / "deny.txt").write_text("zq-synthetic-[0-9]+\n")
    (tmp_path / "empty").mkdir()
    got = main(["--denylist", str(tmp_path / denylist), *git, str(tmp_path / root)])
    assert got == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("line", "hits"),
    [
        pytest.param("log at /home/|jsmith/run.log", 1, id="home"),
        pytest.param("cd /Users/|jsmith/prism", 1, id="users"),
        pytest.param("url file:///home/|jsmith/x", 1, id="file-url-home"),
        pytest.param("open file:///Users/|jsmith/x", 1, id="file-url-users"),
        pytest.param("then /private/home/|jsmith", 1, id="private-home"),
        pytest.param("lustre:/checkpoint/|labshared/alice/x", 1, id="checkpoint"),
        pytest.param("file:///checkpoint/|labshared/x", 1, id="file-url-checkpoint"),
        pytest.param("per standing order |99", 1, id="standing-order"),
        pytest.param("per standing-order #|99", 1, id="standing-order-sign"),
        pytest.param("(user decision |99)", 1, id="user-decision"),
        pytest.param("per user_decision #|99", 1, id="user-decision-sign"),
        pytest.param("see decisions|.tsv", 1, id="decisions-file"),
        pytest.param("receipts|/zz-0/notes.txt", 1, id="receipts-dir"),
        pytest.param("cd /home/|me.smith/prism", 1, id="me-dot"),
        pytest.param("cd /home/|alice-wong/prism", 1, id="alice-dash"),
        pytest.param("cd /Users/|bob.jones/prism", 1, id="bob-dot"),
        pytest.param("cd /home/|example.user/x", 1, id="example-dot"),
        pytest.param("cd /home/|jdoe-lab/x", 1, id="jdoe-dash"),
        pytest.param("mkdir -p /home/$USER/prism", 0, id="user-variable"),
        pytest.param(
            "/home/|alice/x, /home/|jdoe@corp.example/w", 0, id="placeholders"
        ),
        pytest.param("{tmp_path}/home/w and /mnt/home/data", 0, id="not-a-home"),
        pytest.param("(torch/distributed/checkpoint/api.py)", 0, id="torch-source"),
        pytest.param("a standing exclusion that the user decides", 0, id="prose"),
        pytest.param("# 7 misses on a real Lus|tre mount", 1, id="real-fs"),
        pytest.param("(measured on Lus|tre)", 1, id="measured-on-fs"),
        pytest.param("one board run on a Lus|tre mount", 1, id="run-on-fs-mount"),
        pytest.param("two runs from a GP|FS cluster", 1, id="runs-from-fs"),
        pytest.param("a record on a Lustre filesystem", 0, id="record-on-fs"),
        pytest.param("a lustre mount without the flock option", 0, id="fs-prose"),
        pytest.param("the real lustre_version of a client", 0, id="fs-field"),
        pytest.param("To check flock, run on a Lus|tre mount.", 0, id="run-imperative"),
        pytest.param(
            "The suite runs on a GP|FS cluster or a local disk.", 0, id="suite-runs-on"
        ),
        pytest.param(
            "This behaviour was observed on Lus|tre 2.15.6 clients without root.",
            0,
            id="observed-on-fs",
        ),
        pytest.param(
            "The real Lus|tre client has no stats file without root.",
            0,
            id="real-fs-client",
        ),
        pytest.param(
            "PRISM runs from a Lus|tre mount when the venv sits there.",
            0,
            id="prism-runs-from",
        ),
    ],
)
def test_public_patterns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], line: str, hits: int
) -> None:
    (tmp_path / "notes.txt").write_text(line.replace("|", "") + "\n")
    got = main(["--denylist", str(PATTERNS), str(tmp_path)])
    assert (got, len(json.loads(capsys.readouterr().out)["hits"])) == (hits, hits)


def _git_output(*argv: str) -> subprocess.CompletedProcess[bytes]:
    """Run git in ROOT without the caller's `GIT_` variables, which could name
    another repository."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", "-C", str(ROOT), *argv], env=env, capture_output=True, check=False
    )


@pytest.mark.integration
def test_tracked_files_pass_the_public_patterns(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every file that git tracks in this repository passes the public patterns, as
    the tree step of CI's leaks job requires. The scan reads a copy of them, which
    leaves out what a checkout holds untracked, and reads every text file it copied,
    wherever pytest puts the copy. An export or an sdist has no git work tree, so the
    test skips there, and fails when CI is set. Copying and scanning the whole tree
    takes 6 to 12 s on CI, so it runs with the integration tests."""
    top = _git_output("rev-parse", "--show-toplevel") if shutil.which("git") else None
    if not (top and top.returncode == 0 and Path(top.stdout.decode().strip()) == ROOT):
        if os.environ.get("CI"):
            pytest.fail(f"CI checks out a git work tree, and {ROOT} is not one")
        pytest.skip(f"{ROOT} is not a git work tree, so git cannot list its files")
    listed = _git_output("ls-files", "-z").stdout
    text = 0
    for name in filter(None, listed.decode().split("\0")):
        source = ROOT / name
        if source.is_file() and not source.is_symlink():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, tmp_path / name)
            text += compressed_kind(name) is not None or not is_binary(
                source.read_bytes()
            )
    got = main(["--denylist", str(PATTERNS), str(tmp_path)])
    report = json.loads(capsys.readouterr().out)
    assert (got, report["hits"], report["files_scanned"]) == (0, [], text)


@pytest.mark.integration
@pytest.mark.usefixtures("git_env")
def test_archive_scan_reads_every_file_of_head(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The archive scan of this repository scans each regular file that `git
    ls-tree -r HEAD` lists and that is compressed or text, with a denylist of a
    random token that no file holds. An export or an sdist has no git work tree, so
    the test skips there. It reads every blob of HEAD through git twice, over 1 s,
    so it runs with the integration tests."""
    tree = _git_output("ls-tree", "-r", "-z", "HEAD") if shutil.which("git") else None
    if not (tree and tree.returncode == 0):
        pytest.skip(f"{ROOT} is not a git work tree, so git cannot archive it")
    # Each entry is `<mode> <type> <blob>\t<path>` (git-ls-tree(1), "Output format").
    regular = [
        (path.decode(), meta.split()[2].decode())
        for meta, path in (
            entry.split(b"\t", 1) for entry in filter(None, tree.stdout.split(b"\0"))
        )
        if meta.split()[0] in (b"100644", b"100755")
    ]
    blobs = leakscan._objects(ROOT, [blob for _, blob in regular])
    text = sum(
        compressed_kind(path) is not None or not is_binary(blobs[blob])
        for path, blob in regular
    )
    (tmp_path / "deny.txt").write_text(f"{secrets.token_hex(8)}\n")
    got = main(
        ["--denylist", str(tmp_path / "deny.txt"), "--archive", "HEAD", str(ROOT)]
    )
    report = json.loads(capsys.readouterr().out)
    assert (got, report["hits"], report["files_scanned"]) == (0, [], text)


@pytest.mark.usefixtures("git_env")
def test_tree_scan_reads_what_git_lists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """In a git work tree the tree scan reads the files that git lists, tracked or
    untracked, and leaves out an ignored venv, whose scripts hold absolute paths."""
    repo = tmp_path / "repo"
    (repo / ".venv" / "bin").mkdir(parents=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    (repo / ".gitignore").write_text(".venv/\n")
    (repo / ".venv" / "bin" / "activate").write_text(
        "VIRTUAL_ENV=/home/|jsmith/v\n".replace("|", "")
    )
    (repo / "README").write_text("plain\n")
    (repo / "notes.txt").write_text(
        "one\nlog at /home/|jsmith/run.log\n".replace("|", "")
    )
    got = main(["--denylist", str(PATTERNS), str(repo)])
    report = json.loads(capsys.readouterr().out)
    found = [(hit["path"], hit["line"]) for hit in report["hits"]]
    assert (got, found, report["files_scanned"]) == (1, [("notes.txt", 2)], 3)


@pytest.mark.parametrize(
    ("below", "path"),
    [
        pytest.param("out", "records/r.json", id="ignored-dir"),
        pytest.param("logs", "run.log", id="ignored-file"),
    ],
)
@pytest.mark.usefixtures("git_env")
def test_tree_scan_below_the_top_reads_every_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], below: str, path: str
) -> None:
    """Below the top of a work tree the tree scan reads every file, so it reads a
    record in an ignored out/ and an ignored log in logs/, where git lists none."""
    repo = tmp_path / "repo"
    (repo / below / path).parent.mkdir(parents=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    (repo / ".gitignore").write_text("out/\n*.log\n")
    (repo / below / path).write_text("log at /home/|jsmith/run.log\n".replace("|", ""))
    got = main(["--denylist", str(PATTERNS), str(repo / below)])
    report = json.loads(capsys.readouterr().out)
    found = [(hit["path"], hit["line"]) for hit in report["hits"]]
    assert (got, found, report["files_scanned"]) == (1, [(path, 1)], 1)


@pytest.fixture
def history(tmp_path: Path, git_env: None) -> tuple[Path, list[str]]:
    """A repository and its five commits, oldest first: a root commit that adds a
    file with a lab path on line 2, a commit whose message cites a process record on
    line 3, a side branch's commit that drops the lab path, a commit on the first
    branch, and the merge of the side branch, which adds a file that neither parent
    holds with a citation on line 1."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    def commit(message: str, name: str, text: str) -> str:
        (repo / name).write_text(text.replace("|", ""))
        git("add", name)
        git("commit", "-q", "-m", message.replace("|", ""))
        return git("rev-parse", "HEAD")

    git("init", "-q")
    shas = [
        commit("Add notes", "notes.txt", "one\nlustre:/checkpoint/|labshared/alice/x\n")
    ]
    shas.append(commit("Add the readme\n\nper standing order |99", "README", "plain\n"))
    git("checkout", "-q", "-b", "side")
    shas.append(commit("Drop the lab path", "notes.txt", "one\n"))
    git("checkout", "-q", "-")
    shas.append(commit("Add the guide", "guide.txt", "plain\n"))
    git("merge", "-q", "--no-ff", "--no-commit", "side")
    shas.append(commit("Merge the side branch", "merge.txt", "(user decision |99)\n"))
    return repo, shas


def test_git_range_scans_messages_and_the_blobs_commits_add(
    history: tuple[Path, list[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    """The root commit's blob, the second commit's message, and the blob that only
    the merge holds are hits, each named by its commit and its path or `message`.
    The blob that the side branch's commit changes counts, and the merge's blob from
    that branch does not. The readme and the guide hold one blob, which counts once,
    so the five commits give four blobs."""
    repo, shas = history
    got = main(["--denylist", str(PATTERNS), "--git", "HEAD", str(repo)])
    report = json.loads(capsys.readouterr().out)
    found = [(hit["commit"], hit["path"], hit["line"]) for hit in report.pop("hits")]
    assert (got, found, report) == (
        1,
        [
            (shas[0], "notes.txt", 2),
            (shas[1], "message", 3),
            (shas[4], "merge.txt", 1),
        ],
        {
            "commits_scanned": 5,
            "blobs_scanned": 4,
            "blobs_binary": 0,
            "members_scanned": 0,
        },
    )


def test_each_denylist_adds_its_patterns(
    history: tuple[Path, list[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    """A second `--denylist` adds its patterns to the first's, so the side branch's
    message joins the three hits of the public patterns, named by its pattern."""
    repo, shas = history
    deny = repo.parent / "deny.txt"
    deny.write_text("lab path\n")
    argv = ["--denylist", str(PATTERNS), "--denylist", str(deny), "--git", "HEAD"]
    got = main([*argv, str(repo)])
    hits = json.loads(capsys.readouterr().out)["hits"]
    assert (got, len(hits), hits[2]) == (
        1,
        4,
        {"commit": shas[2], "path": "message", "line": 1, "pattern": "lab path"},
    )


def test_clean_git_range_exits_0(
    history: tuple[Path, list[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    """The commit that drops the lab path adds no hit, since a removed line is not in
    any blob the commit adds."""
    repo, shas = history
    got = main(
        ["--denylist", str(PATTERNS), "--git", f"{shas[1]}..{shas[2]}", str(repo)]
    )
    assert (got, json.loads(capsys.readouterr().out)["hits"]) == (0, [])


@pytest.mark.usefixtures("git_env")
def test_git_scan_reads_the_people_lines_and_binary_blobs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The author line of a commit's header and a path held as text in a binary blob
    are hits. The header of a root commit holds its tree on line 1, its author on
    line 2, and its committer on line 3."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    (repo / "shot.png").write_bytes(
        b"\x89PNG\0\0\0tEXt Author /home/|jsmith/x".replace(b"|", b"")
    )
    subprocess.run(["git", "-C", str(repo), "add", "shot.png"], check=True)
    author = "--author=J Smith <jsmith@build-7.lab.example>"
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "Add", author], check=True
    )
    deny = tmp_path / "deny.txt"
    deny.write_text("lab\\.example\n")
    argv = ["--denylist", str(PATTERNS), "--denylist", str(deny), "--git", "HEAD"]
    got = main([*argv, str(repo)])
    report = json.loads(capsys.readouterr().out)
    found = [(hit["path"], hit["line"]) for hit in report.pop("hits")]
    assert (got, found, report) == (
        1,
        [("header", 2), ("shot.png", 1)],
        {
            "commits_scanned": 1,
            "blobs_scanned": 1,
            "blobs_binary": 1,
            "members_scanned": 0,
        },
    )


def _tar(mode: Literal["w", "w:gz", "w:xz", "w:bz2"], files: dict[str, bytes]) -> bytes:
    """Return a tar, compressed as `mode` says, that holds `files`."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode=mode) as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _bad_header() -> bytes:
    """Return a tar of `a.txt` and an empty `b.txt` whose header checksum no longer
    matches, since its name now reads `c.txt`."""
    data = _tar("w", {"a.txt": b"plain\n", "b.txt": b""})
    return data[:1024] + b"c" + data[1025:]


SECRET = b"ZQ-Synthetic-7\n"
PATTERN = "zq-synthetic-[0-9]+"


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("a.tar", "tar"),
        ("a.tar.gz", "tar"),
        ("a.tgz", "tar"),
        ("a.tar.xz", "tar"),
        ("r/a.ranks.json.gz", "gz"),
        ("a.json.xz", "xz"),
        ("a.json", None),
        ("a.gzip", None),
    ],
)
def test_compressed_kind(name: str, kind: str | None) -> None:
    assert compressed_kind(name) == kind


@pytest.mark.parametrize(
    ("name", "data", "hits", "binary", "inner", "text", "plain", "code"),
    [
        pytest.param(
            "r.ranks.json.gz",
            gzip.compress(b"one\ntwo\ndeploy to " + SECRET, mtime=0),
            [("r.ranks.json.gz!r.ranks.json", 3)],
            0,
            1,
            2,
            True,
            1,
            id="gz",
        ),
        pytest.param(
            "r.json.xz",
            lzma.compress(SECRET),
            [("r.json.xz!r.json", 1)],
            0,
            1,
            2,
            True,
            1,
            id="xz",
        ),
        pytest.param(
            "a.tar.xz",
            _tar(
                "w:xz",
                {
                    "x/y.json": b"{}\n" + SECRET,
                    "x/blob.bin": b"\0" + SECRET,
                    "x/a.json": SECRET,
                },
            ),
            [("a.tar.xz!x/a.json", 1), ("a.tar.xz!x/y.json", 2)],
            1,
            3,
            3,
            True,
            1,
            id="tar-xz",
        ),
        pytest.param(
            "s.tar.gz",
            _tar("w:gz", {"r/a.ranks.json.gz": gzip.compress(SECRET, mtime=0)}),
            [("s.tar.gz!r/a.ranks.json.gz!a.ranks.json", 1)],
            0,
            2,
            2,
            True,
            1,
            id="nested",
        ),
        pytest.param(
            "x.tar",
            _tar("w", {"a.json.gz": gzip.compress(SECRET, mtime=0)}),
            [("x.tar!a.json.gz!a.json", 1)],
            0,
            2,
            2,
            True,
            1,
            id="nested-top-level",
        ),
        pytest.param("t.tar", _tar("w", {}), [], 0, 0, 0, False, 2, id="empty-tar"),
        pytest.param(
            "t.tar",
            _tar("w", {"blob.bin": b"\0" + SECRET}),
            [],
            1,
            1,
            0,
            False,
            2,
            id="binary-tar",
        ),
        pytest.param(
            "blob.bin.gz",
            gzip.compress(b"\0" + SECRET, mtime=0),
            [],
            1,
            1,
            0,
            False,
            2,
            id="binary-gz",
        ),
        pytest.param(
            "t.tar",
            _tar("w", {"notes.txt": b"notes\n" + SECRET}),
            [("t.tar!notes.txt", 2)],
            0,
            1,
            1,
            False,
            1,
            id="text-tar",
        ),
        pytest.param(
            "x.tar",
            _tar("w", {"a.json.gz": gzip.compress(SECRET, mtime=0)}),
            [("x.tar!a.json.gz!a.json", 1)],
            0,
            2,
            1,
            False,
            1,
            id="nested-only",
        ),
        pytest.param(
            "empty.txt.gz",
            gzip.compress(b"", mtime=0),
            [],
            0,
            1,
            1,
            False,
            0,
            id="empty-gz",
        ),
    ],
)
def test_tree_scan_reads_compressed_members(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    data: bytes,
    hits: list[tuple[str, int]],
    binary: int,
    inner: int,
    text: int,
    plain: bool,
    code: int,
) -> None:
    """A compressed file counts as scanned and never as binary, each file inside it
    counts in `members_scanned`, a binary one also counts as binary, and each text
    file, inside it or not, counts in `text_files_scanned`. A tree whose only file is
    a compressed file with no text file inside exits 2 with no document."""
    denylist = tmp_path / "deny.txt"
    denylist.write_text(f"{PATTERN}\n")
    root = tmp_path / "tree"
    root.mkdir()
    if plain:
        (root / "a.txt").write_text("plain\n")
    (root / name).write_bytes(data)
    got = main(["--denylist", str(denylist), str(root)])
    out, err = capsys.readouterr()
    assert got == code
    if code == 2:
        assert (out, err) == ("", f"no text file to scan under {root}\n")
        report = leakscan.scan(root, leakscan.load_denylist(denylist))
    else:
        assert err == ""
        report = json.loads(out)
    assert report == {
        "hits": [{"path": p, "line": n, "pattern": PATTERN} for p, n in hits],
        "files_scanned": 2 if plain else 1,
        "files_skipped_binary": binary,
        "members_scanned": inner,
        "text_files_scanned": text,
    }


@pytest.mark.parametrize(
    ("name", "data", "limit", "message"),
    [
        pytest.param(
            "t.tar",
            _tar("w", {"u.tar": _tar("w", {"v.json.gz": gzip.compress(b"plain\n")})}),
            leakscan.MEMBER_LIMIT,
            "member t.tar!u.tar!v.json.gz nests more than 2 archives",
            id="third-level",
        ),
        # The broken trailer fails only a read to the end, so the case also shows
        # that the scan reads no more than one byte over the limit.
        pytest.param(
            "big.gz",
            gzip.compress(b"abcdefghijk" * 100)[:-8] + bytes(8),
            10,
            "member big.gz!big is larger than 10 bytes",
            id="over-limit",
        ),
        pytest.param(
            "bad.json.gz",
            b"not gzip",
            leakscan.MEMBER_LIMIT,
            "cannot read member bad.json.gz: Not a gzipped file (b'no')",
            id="not-gzip",
        ),
        pytest.param(
            "cut.json.gz",
            gzip.compress(b"plain\n" * 100)[:20],
            leakscan.MEMBER_LIMIT,
            "cannot read member cut.json.gz: Compressed file ended before the "
            "end-of-stream marker was reached",
            id="truncated-gzip",
        ),
        pytest.param(
            "bad.json.gz",
            gzip.compress(b"")[:10] + b"\xff" * 20,
            leakscan.MEMBER_LIMIT,
            "cannot read member bad.json.gz: Error -3 while decompressing data: "
            "invalid block type",
            id="bad-deflate",
        ),
        pytest.param(
            "bad.json.xz",
            b"not xz",
            leakscan.MEMBER_LIMIT,
            "cannot read member bad.json.xz: Input format not supported by decoder",
            id="not-xz",
        ),
        # tarfile's message lists each method it tried and differs by Python version.
        pytest.param(
            "bad.tar",
            b"not tar",
            leakscan.MEMBER_LIMIT,
            "cannot read member bad.tar: ",
            id="not-tar",
        ),
        # The second tar starts more than one read after the first one's end.
        pytest.param(
            "cat.tar",
            _tar("w", {"a.txt": b"plain\n"})
            + bytes(leakscan.CHUNK_BYTES)
            + _tar("w", {"b.txt": SECRET}),
            leakscan.MEMBER_LIMIT,
            "cannot read member cat.tar: data after the end of the archive",
            id="concatenated-tar",
        ),
        pytest.param(
            "bad.tar",
            _bad_header(),
            leakscan.MEMBER_LIMIT,
            "cannot read member bad.tar: data after the end of the archive",
            id="bad-header",
        ),
        pytest.param(
            "a.tar.gz",
            _tar("w:gz", {"a.json": b"plain\n"}) + SECRET,
            leakscan.MEMBER_LIMIT,
            "cannot read member a.tar.gz: Not a gzipped file (b'ZQ')",
            id="after-tar-gz",
        ),
        # The stream inflates to more than one read.
        pytest.param(
            "a.json.xz",
            lzma.compress(b"plain\n" * leakscan.CHUNK_BYTES) + b"\n" + SECRET,
            leakscan.MEMBER_LIMIT,
            "cannot read member a.json.xz: data after the xz stream",
            id="after-xz",
        ),
        pytest.param(
            "a.tar.xz",
            _tar("w:xz", {"a.json": b"plain\n"}) + SECRET,
            leakscan.MEMBER_LIMIT,
            "cannot read member a.tar.xz: data after the xz stream",
            id="after-tar-xz",
        ),
        # tarfile's default mode would read each of the next three as the
        # compressed tar it is and drop the bytes after its stream.
        pytest.param(
            "a.tar",
            _tar("w:xz", {"a.json": b"plain\n"}) + SECRET,
            leakscan.MEMBER_LIMIT,
            "cannot read member a.tar: ",
            id="xz-as-tar",
        ),
        pytest.param(
            "a.tar.gz",
            _tar("w:bz2", {"a.json": b"plain\n"}) + SECRET,
            leakscan.MEMBER_LIMIT,
            "cannot read member a.tar.gz: not a gzip file",
            id="bz2-as-tar-gz",
        ),
        pytest.param(
            "a.tgz",
            _tar("w:bz2", {"a.json": b"plain\n"}) + SECRET,
            leakscan.MEMBER_LIMIT,
            "cannot read member a.tgz: not a gzip file",
            id="bz2-as-tgz",
        ),
        pytest.param(
            "cut.json.xz",
            lzma.compress(b"plain\n")[:-5],
            leakscan.MEMBER_LIMIT,
            "cannot read member cut.json.xz: Compressed file ended before the "
            "end-of-stream marker was reached",
            id="truncated-xz",
        ),
    ],
)
def test_unreadable_member_exits_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    data: bytes,
    limit: int,
    message: str,
) -> None:
    """A compressed file that does not decompress, holds data after its end, holds a
    file over the limit, or nests a third compressed file fails the scan with no
    document, so no member passes unread."""
    monkeypatch.setattr(leakscan, "MEMBER_LIMIT", limit)
    (tmp_path / "deny.txt").write_text(f"{PATTERN}\n")
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / name).write_bytes(data)
    got = main(["--denylist", str(tmp_path / "deny.txt"), str(tmp_path / "tree")])
    out, err = capsys.readouterr()
    assert (got, out, err.startswith(message)) == (2, "", True)


def test_member_at_the_limit_is_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(leakscan, "MEMBER_LIMIT", 10)
    (tmp_path / "deny.txt").write_text(f"{PATTERN}\n")
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "ok.gz").write_bytes(gzip.compress(b"abcdefghij"))
    got = main(["--denylist", str(tmp_path / "deny.txt"), str(tmp_path / "tree")])
    assert (got, json.loads(capsys.readouterr().out)["members_scanned"]) == (0, 1)


def test_member_over_the_limit_is_not_read_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scan holds no more of a tar member than one byte past the limit, so a
    small `.tar.gz` that inflates to 8 MiB fails peaking under 1 MiB. A child
    forked from the test thread runs the scan with its own stdout and stderr and
    traces it, so no other thread's allocations count."""
    monkeypatch.setattr(leakscan, "MEMBER_LIMIT", 10)
    (tmp_path / "deny.txt").write_text(f"{PATTERN}\n")
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "z.tar.gz").write_bytes(_tar("w:gz", {"z": bytes(2**23)}))

    def traced() -> tuple[int, str, str, int]:
        out, err = io.StringIO(), io.StringIO()
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(sys, "stderr", err)
        tracemalloc.start()
        try:
            got = main(
                ["--denylist", str(tmp_path / "deny.txt"), str(tmp_path / "tree")]
            )
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        return got, out.getvalue(), err.getvalue(), peak

    got, out, err, peak = in_fork(traced)
    assert (got, out, err, peak < 2**20) == (
        2,
        "",
        "member z.tar.gz!z is larger than 10 bytes\n",
        True,
    ), peak


def _commit(repo: Path, files: dict[str, bytes]) -> str:
    """Write `files` in `repo`, commit them, and return the commit."""
    for name, data in files.items():
        (repo / name).write_bytes(data)
        subprocess.run(["git", "-C", str(repo), "add", name], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "Add"], check=True)
    done = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, check=True
    )
    return done.stdout.decode().strip()


@pytest.fixture
def repo(tmp_path: Path, git_env: None) -> Path:
    """An empty git repository beside a denylist of the synthetic pattern."""
    (tmp_path / "deny.txt").write_text(f"{PATTERN}\n")
    subprocess.run(["git", "init", "-q", str(tmp_path / "repo")], check=True)
    return tmp_path / "repo"


class _UnreadableFile(io.BytesIO):
    def __init__(self, error: OSError) -> None:
        super().__init__()
        self.error = error

    def read(self, size: int | None = -1, /) -> bytes:
        raise self.error


def _patch_open(
    monkeypatch: pytest.MonkeyPatch, target: Path, error: OSError, *, on_read: bool
) -> None:
    original_open = Path.open

    def open_file(
        path: Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> IO[Any]:
        if path == target:
            if on_read:
                return _UnreadableFile(error)
            raise error
        return original_open(path, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(Path, "open", open_file)


@pytest.mark.parametrize(
    ("fault", "number", "message"),
    [
        pytest.param(None, 0, "", id="healthy"),
        pytest.param("read", errno.EIO, "Input/output error (EIO)", id="read-EIO"),
        pytest.param(
            "open", errno.ENOENT, "No such file or directory (ENOENT)", id="open-ENOENT"
        ),
        pytest.param(
            "open", errno.EMFILE, "Too many open files (EMFILE)", id="open-EMFILE"
        ),
        pytest.param(
            "open", errno.ESTALE, "Stale file handle (ESTALE)", id="open-ESTALE"
        ),
        pytest.param("lstat", errno.EIO, "Input/output error (EIO)", id="lstat-EIO"),
        pytest.param("lstat", errno.ENOENT, "", id="listed-file-missing"),
    ],
)
def test_tree_scan_reports_file_errors(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: Literal["read", "open", "lstat"] | None,
    number: int,
    message: str,
) -> None:
    _commit(repo, {"a.txt": SECRET, "b.txt": b"plain\n"})
    missing = fault == "lstat" and number == errno.ENOENT
    target = repo / ("b.txt" if missing else "a.txt")
    if fault == "read":
        _patch_open(
            monkeypatch, target, OSError(number, os.strerror(number)), on_read=True
        )
    elif fault == "open":
        error = OSError(number, os.strerror(number), str(target))
        _patch_open(monkeypatch, target, error, on_read=False)
    elif fault == "lstat":
        original_lstat = Path.lstat

        def lstat(path: Path) -> os.stat_result:
            if path == target:
                raise OSError(number, os.strerror(number), str(path))
            return original_lstat(path)

        monkeypatch.setattr(Path, "lstat", lstat)

    got = main(["--denylist", str(repo.parent / "deny.txt"), str(repo)])
    out, err = capsys.readouterr()

    if message:
        assert (got, out, err) == (2, "", f"cannot read {target}: {message}\n")
    else:
        report = {
            "hits": [{"path": "a.txt", "line": 1, "pattern": PATTERN}],
            "files_scanned": 1 if missing else 2,
            "files_skipped_binary": 0,
            "members_scanned": 0,
            "text_files_scanned": 1 if missing else 2,
        }
        assert (got, out, err) == (1, json.dumps(report) + "\n", "")


@pytest.mark.parametrize(
    ("fault", "number", "message"),
    [
        pytest.param(None, 0, "", id="healthy"),
        pytest.param(
            "chmod",
            0,
            "Permission denied (EACCES)",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root ignores directory modes"
            ),
            id="unreadable",
        ),
        pytest.param(
            "search-only",
            0,
            "Permission denied (EACCES)",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root ignores directory modes"
            ),
            id="search-only",
        ),
        pytest.param(
            "open", errno.EACCES, "Permission denied (EACCES)", id="open-EACCES"
        ),
        pytest.param("read", errno.EIO, "Input/output error (EIO)", id="read-EIO"),
    ],
)
@pytest.mark.usefixtures("git_env")
def test_walk_reports_directory_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: Literal["chmod", "search-only", "open", "read"] | None,
    number: int,
    message: str,
) -> None:
    denylist = tmp_path / "deny.txt"
    denylist.write_text(f"{PATTERN}\n")
    root = tmp_path / "tree"
    sub = root / "sub"
    sub.mkdir(parents=True)
    (root / "ok.txt").write_bytes(b"plain\n")
    (sub / "hit.txt").write_bytes(SECRET)

    original_scandir = os.scandir

    def scandir(
        path: str | Path = ".",
    ) -> AbstractContextManager[Iterator[os.DirEntry[str]]]:
        if path != sub and path != str(sub):
            return original_scandir(path)
        error = OSError(number, os.strerror(number), str(sub))
        if fault == "open":
            raise error
        entries = original_scandir(path)

        class UnreadableDirectory:
            def __enter__(self) -> Iterator[os.DirEntry[str]]:
                return self

            def __exit__(self, *exc: object) -> None:
                entries.close()

            def __iter__(self) -> Iterator[os.DirEntry[str]]:
                return self

            def __next__(self) -> os.DirEntry[str]:
                raise error

        return UnreadableDirectory()

    mode = None
    if fault in ("chmod", "search-only"):
        mode = stat.S_IMODE(sub.stat().st_mode)
        sub.chmod(0o100 if fault == "search-only" else 0)
    elif fault is not None:
        monkeypatch.setattr(os, "scandir", scandir)
    try:
        got = main(["--denylist", str(denylist), str(root)])
    finally:
        if mode is not None:
            sub.chmod(mode)
    out, err = capsys.readouterr()

    if message:
        assert (got, out, err) == (2, "", f"cannot read {sub}: {message}\n")
    else:
        report = {
            "hits": [{"path": "sub/hit.txt", "line": 1, "pattern": PATTERN}],
            "files_scanned": 2,
            "files_skipped_binary": 0,
            "members_scanned": 0,
            "text_files_scanned": 2,
        }
        assert (got, out, err) == (1, json.dumps(report) + "\n", "")


@pytest.mark.parametrize(
    ("fault", "warning", "error"),
    [
        pytest.param(None, None, "", id="healthy"),
        pytest.param(
            "chmod",
            None,
            "cannot read {repo}/u: Permission denied (EACCES)\n",
            id="unreadable",
        ),
        pytest.param(
            "search-only",
            None,
            "cannot read {repo}/u: Permission denied (EACCES)\n",
            id="search-only",
        ),
        pytest.param(
            "translated",
            None,
            "cannot read {repo}/u: Permission denied (EACCES)\n",
            id="translated",
        ),
        pytest.param(
            None,
            b"warning: could not open directory 'u/': Input/output error\n",
            "cannot read {repo}/u: Input/output error (EIO)\n",
            id="open-EIO",
        ),
        pytest.param(
            None,
            b"warning: unable to access 'u/.gitignore': Permission denied\n",
            "cannot list {repo}: warning: unable to access 'u/.gitignore': Permission denied\n",
            id="other-warning",
        ),
    ],
)
def test_tree_scan_reports_ls_files_warnings(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: Literal["chmod", "search-only", "translated"] | None,
    warning: bytes | None,
    error: str,
) -> None:
    if fault is not None and os.geteuid() == 0:
        pytest.skip("root ignores directory modes")
    _commit(repo, {"ok.txt": b"plain\n"})
    sub = repo / "u"
    sub.mkdir()
    (sub / "hit.txt").write_bytes(SECRET)

    if warning is not None:
        # git leaves out the files of u, as it does when it cannot open u.
        (repo / ".git/info/exclude").write_text("u/\n")
        original_run = subprocess.run

        def run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            result = original_run(args, **kwargs)
            if args[:4] == ["git", "-C", str(repo), "ls-files"]:
                result.stderr = warning
            return result

        monkeypatch.setattr(subprocess, "run", run)

    mode = None
    if fault is not None:
        mode = stat.S_IMODE(sub.stat().st_mode)
        sub.chmod(0o100 if fault == "search-only" else 0)
    try:
        if fault == "translated":
            monkeypatch.setenv("LC_ALL", "C.UTF-8")
            monkeypatch.setenv("LANGUAGE", "de")
            probe = subprocess.run(
                ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard"],
                capture_output=True,
                check=True,
            )
            if (
                probe.stderr
                == b"warning: could not open directory 'u/': Permission denied\n"
            ):
                pytest.skip("git prints untranslated messages")
        got = main(["--denylist", str(repo.parent / "deny.txt"), str(repo)])
    finally:
        if mode is not None:
            sub.chmod(mode)
    out, err = capsys.readouterr()

    if error:
        assert (got, out, err) == (2, "", error.format(repo=repo))
    else:
        report = {
            "hits": [{"path": "u/hit.txt", "line": 1, "pattern": PATTERN}],
            "files_scanned": 2,
            "files_skipped_binary": 0,
            "members_scanned": 0,
            "text_files_scanned": 2,
        }
        assert (got, out, err) == (1, json.dumps(report) + "\n", "")


def test_tree_scan_ignores_git_trace_variables(
    repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _commit(repo, {"ok.txt": b"plain\n"})
    for name in ("GIT_TRACE", "GIT_TRACE2", "GIT_TRACE_SETUP"):
        monkeypatch.setenv(name, "1")
    got = main(["--denylist", str(repo.parent / "deny.txt"), str(repo)])
    out, err = capsys.readouterr()
    report = {
        "hits": [],
        "files_scanned": 1,
        "files_skipped_binary": 0,
        "members_scanned": 0,
        "text_files_scanned": 1,
    }
    assert (got, out, err) == (0, json.dumps(report) + "\n", "")


@pytest.mark.parametrize(
    ("gitlink", "unreadable"),
    [
        pytest.param(False, False, id="nested-repo"),
        pytest.param(True, False, id="gitlink"),
        pytest.param(
            True,
            True,
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root ignores directory modes"
            ),
            id="gitlink-unreadable",
        ),
    ],
)
def test_tree_scan_walks_listed_directories(
    repo: Path, capsys: pytest.CaptureFixture[str], gitlink: bool, unreadable: bool
) -> None:
    _commit(repo, {"ok.txt": b"plain\n"})
    sub = repo / ("sub" if gitlink else "vendor")
    subprocess.run(["git", "init", "-q", str(sub)], check=True)
    if gitlink:
        _commit(sub, {"hit.txt": SECRET})
        subprocess.run(["git", "-C", str(repo), "add", "sub"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-qm", "Add sub"], check=True)
    else:
        (sub / "hit.txt").write_bytes(SECRET)

    mode = stat.S_IMODE(sub.stat().st_mode)
    if unreadable:
        sub.chmod(0)
    try:
        got = main(["--denylist", str(repo.parent / "deny.txt"), str(repo)])
    finally:
        if unreadable:
            sub.chmod(mode)
    out, err = capsys.readouterr()

    if unreadable:
        assert (got, out, err) == (
            2,
            "",
            f"cannot read {sub}: Permission denied (EACCES)\n",
        )
    else:
        report = {
            "hits": [{"path": f"{sub.name}/hit.txt", "line": 1, "pattern": PATTERN}],
            "files_scanned": 2,
            "files_skipped_binary": 0,
            "members_scanned": 0,
            "text_files_scanned": 2,
        }
        assert (got, out, err) == (1, json.dumps(report) + "\n", "")


@pytest.mark.parametrize("check", ["denylist", "root"])
def test_scan_checks_report_path_errors(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    check: Literal["denylist", "root"],
) -> None:
    denylist = repo.parent / "deny.txt"
    target = denylist if check == "denylist" else repo
    original_check = Path.is_file if check == "denylist" else Path.is_dir

    def check_path(path: Path) -> bool:
        if path == target:
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return original_check(path)

    monkeypatch.setattr(
        Path, "is_file" if check == "denylist" else "is_dir", check_path
    )
    got = main(["--denylist", str(denylist), str(repo)])
    out, err = capsys.readouterr()
    assert (got, out, err) == (
        2,
        "",
        f"cannot read {target}: Input/output error (EIO)\n",
    )


@pytest.mark.parametrize(
    "mode", [None, "--archive", "--git"], ids=["tree", "archive", "git"]
)
@pytest.mark.parametrize(
    ("fault", "message"),
    [
        pytest.param(None, "", id="healthy"),
        pytest.param(
            "EIO",
            "Input/output error (EIO)",
            id="read-EIO",
        ),
        pytest.param(
            "no-errno",
            r"read failed\nretry later (no errno)",
            id="read-without-errno",
        ),
    ],
)
def test_scan_reports_denylist_read_errors(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["--archive", "--git"] | None,
    fault: Literal["EIO", "no-errno"] | None,
    message: str,
) -> None:
    commit = _commit(repo, {"a.txt": SECRET})
    denylist = repo.parent / "deny.txt"
    if fault is not None:
        error = (
            OSError(errno.EIO, os.strerror(errno.EIO))
            if fault == "EIO"
            else OSError("read failed\nretry later")
        )
        _patch_open(monkeypatch, denylist, error, on_read=True)

    ref = [mode, "HEAD"] if mode is not None else []
    got = main(["--denylist", str(denylist), *ref, str(repo)])
    out, err = capsys.readouterr()

    if message:
        assert (got, out, err) == (2, "", f"cannot read {denylist}: {message}\n")
    elif mode != "--git":
        report = {
            "hits": [{"path": "a.txt", "line": 1, "pattern": PATTERN}],
            "files_scanned": 1,
            "files_skipped_binary": 0,
            "members_scanned": 0,
            "text_files_scanned": 1,
        }
        assert (got, out, err) == (1, json.dumps(report) + "\n", "")
    else:
        report = {
            "hits": [
                {"commit": commit, "path": "a.txt", "line": 1, "pattern": PATTERN}
            ],
            "commits_scanned": 1,
            "blobs_scanned": 1,
            "blobs_binary": 0,
            "members_scanned": 0,
        }
        assert (got, out, err) == (1, json.dumps(report) + "\n", "")


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(None, id="healthy"),
        pytest.param(
            "unreadable",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root ignores file modes"
            ),
        ),
        pytest.param(
            "two-unreadable",
            marks=pytest.mark.skipif(
                os.geteuid() == 0, reason="root ignores file modes"
            ),
        ),
        "deleted",
    ],
)
def test_git_scan_reports_object_errors(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    fault: Literal["unreadable", "two-unreadable", "deleted"] | None,
) -> None:
    files = {"a.txt": SECRET}
    if fault == "two-unreadable":
        files["b.txt"] = b"plain\n"
    commit = _commit(repo, files)
    blobs = [
        subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", f"HEAD:{name}"], text=True
        ).strip()
        for name in files
    ]
    objects = [repo / ".git" / "objects" / blob[:2] / blob[2:] for blob in blobs]
    modes = []
    reason = ""
    try:
        if fault in ("unreadable", "two-unreadable"):
            for obj in objects:
                modes.append((obj, stat.S_IMODE(obj.stat().st_mode)))
                obj.chmod(0)
            reason = r"\n".join(
                f"error: unable to open loose object {blob}: Permission denied"
                for blob in blobs
            )
        elif fault == "deleted":
            objects[0].unlink()
            reason = "missing"
        got = main(
            ["--denylist", str(repo.parent / "deny.txt"), "--git", "HEAD", str(repo)]
        )
    finally:
        for obj, mode in modes:
            obj.chmod(mode)
    out, err = capsys.readouterr()

    if reason:
        assert (got, out, err) == (2, "", f"cannot read object {blobs[0]}: {reason}\n")
    else:
        report = {
            "hits": [
                {"commit": commit, "path": "a.txt", "line": 1, "pattern": PATTERN}
            ],
            "commits_scanned": 1,
            "blobs_scanned": 1,
            "blobs_binary": 0,
            "members_scanned": 0,
        }
        assert (got, out, err) == (1, json.dumps(report) + "\n", "")


def test_git_scan_reports_a_missing_object_without_git_trace(
    repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _commit(repo, {"a.txt": SECRET})
    blob = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD:a.txt"], text=True
    ).strip()
    (repo / ".git" / "objects" / blob[:2] / blob[2:]).unlink()
    for name in ("GIT_TRACE", "GIT_TRACE2", "GIT_TRACE_SETUP"):
        monkeypatch.setenv(name, "1")
    argv = ["--denylist", str(repo.parent / "deny.txt"), "--git", "HEAD", str(repo)]
    got = main(argv)
    out, err = capsys.readouterr()
    assert (got, out, err) == (2, "", f"cannot read object {blob}: missing\n")


@pytest.mark.parametrize(
    "mode", [None, "--git", "--archive"], ids=["tree", "git", "archive"]
)
def test_scan_ignores_the_callers_git_dir(
    repo: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    mode: Literal["--git", "--archive"] | None,
) -> None:
    commit = _commit(repo, {"notes.md": b"plain\n", "hit.txt": SECRET})
    other = tmp_path / "other"
    subprocess.run(["git", "init", "-q", str(other)], check=True)
    _commit(other, {"readme.md": b"plain\n"})
    (other / ".git" / "info" / "exclude").write_text("*.txt\n")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))

    ref = [mode, "HEAD"] if mode is not None else []
    got = main(["--denylist", str(repo.parent / "deny.txt"), *ref, str(repo)])
    out, err = capsys.readouterr()

    if mode == "--git":
        report: dict[str, object] = {
            "hits": [
                {"commit": commit, "path": "hit.txt", "line": 1, "pattern": PATTERN}
            ],
            "commits_scanned": 1,
            "blobs_scanned": 2,
            "blobs_binary": 0,
            "members_scanned": 0,
        }
    else:
        report = {
            "hits": [{"path": "hit.txt", "line": 1, "pattern": PATTERN}],
            "files_scanned": 2,
            "files_skipped_binary": 0,
            "members_scanned": 0,
            "text_files_scanned": 2,
        }
    assert (got, out, err) == (1, json.dumps(report) + "\n", "")


@pytest.mark.parametrize(
    "fault", [None, "replace-ref", "replace-ref-base", "shallow-file", "graft-file"]
)
def test_git_scan_reads_the_commits_and_objects_as_stored(
    repo: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str | None,
) -> None:
    first = _commit(repo, {"a.txt": SECRET})
    last = _commit(repo, {"a.txt": b"plain\n"})

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    secret, plain = git("rev-parse", f"{first}:a.txt"), git("rev-parse", "HEAD:a.txt")
    if fault == "replace-ref":
        git("replace", secret, plain)
    elif fault == "replace-ref-base":
        git("update-ref", f"refs/x/{secret}", plain)
        monkeypatch.setenv("GIT_REPLACE_REF_BASE", "refs/x/")
    elif fault == "shallow-file":
        (tmp_path / "shallow").write_text(f"{last}\n")
        monkeypatch.setenv("GIT_SHALLOW_FILE", str(tmp_path / "shallow"))
    elif fault == "graft-file":
        (repo / ".git" / "info" / "grafts").write_text(f"{last}\n")

    got = main(
        ["--denylist", str(repo.parent / "deny.txt"), "--git", "HEAD", str(repo)]
    )
    out, err = capsys.readouterr()
    report = {
        "hits": [{"commit": first, "path": "a.txt", "line": 1, "pattern": PATTERN}],
        "commits_scanned": 2,
        "blobs_scanned": 2,
        "blobs_binary": 0,
        "members_scanned": 0,
    }
    assert (got, out, err) == (1, json.dumps(report) + "\n", "")


@pytest.mark.parametrize(
    ("depth", "rev_range", "code"),
    [
        pytest.param(1, "HEAD", 2, id="depth-1-head"),
        pytest.param(2, "HEAD~1..HEAD", 0, id="depth-2-tip"),
        pytest.param(2, "HEAD", 2, id="depth-2-head"),
        pytest.param(None, "HEAD", 1, id="full"),
    ],
)
def test_git_scan_rejects_shallow_commits_in_the_range(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    depth: int | None,
    rev_range: str,
    code: int,
) -> None:
    """A range that lists a shallow commit fails. Other ranges scan normally."""
    commits = [
        _commit(repo, {"a.txt": text})
        for text in (SECRET, b"plain\n", b"more plain text\n")
    ]
    clone = repo.parent / "clone"
    limit = [] if depth is None else ["--depth", str(depth)]
    subprocess.run(
        ["git", "clone", "-q", *limit, repo.as_uri(), str(clone)], check=True
    )
    got = main(
        ["--denylist", str(repo.parent / "deny.txt"), "--git", rev_range, str(clone)]
    )
    out, err = capsys.readouterr()

    if code == 2:
        assert depth is not None
        message = (
            f"cannot scan {rev_range}: the repository lacks the parents of "
            f"commit {commits[-depth]}, which .git/shallow lists.\n"
        )
        assert (got, out, err) == (2, "", message)
    else:
        report = json.loads(out)
        hit = {"commit": commits[0], "path": "a.txt", "line": 1, "pattern": PATTERN}
        assert (got, err, report["hits"], report["commits_scanned"]) == (
            code,
            "",
            [hit] if depth is None else [],
            3 if depth is None else 1,
        )


def _scan_with_git(
    repo: Path, mode: str | None, git_mode: Literal["extra", "fail", "empty", "killed"]
) -> tuple[subprocess.CompletedProcess[str], Path]:
    real_git = shutil.which("git")
    assert real_git is not None
    git = repo.parent / "git"
    log = repo.parent / "git.log"
    git.write_text(
        r"""#!/bin/sh
for arg in "$@"; do
    [ "$arg" = --local-env-vars ] || continue
    case "$GIT_STAND_IN_MODE" in
        extra)
            "$REAL_GIT" "$@" || exit $?
            printf '%s\n' GIT_ZQ_LISTED
            exit 0
            ;;
        fail)
            printf '%s\n' 'fatal: cannot list the variables' >&2
            exit 128
            ;;
        empty) exit 0 ;;
        killed) kill -s KILL "$$" ;;
    esac
done
printf '%s\n' "${GIT_ZQ_LISTED-}" >> "$GIT_STAND_IN_LOG"
exec "$REAL_GIT" "$@"
"""
    )
    git.chmod(0o755)
    env = {
        **os.environ,
        "PATH": str(git.parent) + os.pathsep + os.environ.get("PATH", os.defpath),
        "REAL_GIT": real_git,
        "GIT_STAND_IN_MODE": git_mode,
        "GIT_STAND_IN_LOG": str(log),
        "GIT_ZQ_LISTED": "set",
    }
    ref = [mode, "HEAD"] if mode is not None else []
    done = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "leakscan.py"),
            "--denylist",
            str(repo.parent / "deny.txt"),
            *ref,
            str(repo),
        ],
        cwd=repo.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return done, log


@pytest.mark.parametrize(
    "mode", [None, "--git", "--archive"], ids=["tree", "git", "archive"]
)
def test_scan_drops_an_extra_git_variable(repo: Path, mode: str | None) -> None:
    """Each scan finds the hit and drops an extra variable that git lists."""
    commit = _commit(repo, {"a.txt": SECRET})
    done, log = _scan_with_git(repo, mode, "extra")
    hit = {"path": "a.txt", "line": 1, "pattern": PATTERN}
    if mode == "--git":
        hit["commit"] = commit
    assert (done.returncode, json.loads(done.stdout)["hits"], done.stderr) == (
        1,
        [hit],
        "",
    )
    values = log.read_text().splitlines()
    assert values and set(values) == {""}


@pytest.mark.parametrize(
    "mode", [None, "--git", "--archive"], ids=["tree", "git", "archive"]
)
@pytest.mark.parametrize(
    ("git_mode", "message"),
    [
        pytest.param("fail", "fatal: cannot list the variables", id="fail"),
        pytest.param("empty", "answer lacked GIT_DIR", id="empty"),
        pytest.param("killed", "exit status -9", id="killed"),
    ],
)
def test_scan_rejects_an_invalid_git_variable_list(
    repo: Path,
    mode: str | None,
    git_mode: Literal["fail", "empty", "killed"],
    message: str,
) -> None:
    """Each scan exits 2 with one error line if git fails or omits GIT_DIR."""
    _commit(repo, {"a.txt": SECRET})
    done, _ = _scan_with_git(repo, mode, git_mode)
    assert (done.returncode, done.stdout, done.stderr) == (
        2,
        "",
        f"git rev-parse --local-env-vars: {message}\n",
    )


def test_archive_scan_reads_what_git_archive_ships(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The archive scan reads the files that `git archive HEAD` writes, a gzip
    member included, and neither an untracked file nor one that `export-ignore`
    leaves out."""
    _commit(
        repo,
        {
            "a.txt": SECRET,
            ".gitattributes": b"c.txt export-ignore\n",
            "c.txt": SECRET,
            "x.json.gz": gzip.compress(SECRET, mtime=0),
        },
    )
    (repo / "b.txt").write_bytes(SECRET)
    got = main(
        ["--denylist", str(repo.parent / "deny.txt"), "--archive", "HEAD", str(repo)]
    )
    assert (got, json.loads(capsys.readouterr().out)) == (
        1,
        {
            "hits": [
                {"path": "a.txt", "line": 1, "pattern": PATTERN},
                {"path": "x.json.gz!x.json", "line": 1, "pattern": PATTERN},
            ],
            "files_scanned": 3,
            "files_skipped_binary": 0,
            "members_scanned": 1,
            "text_files_scanned": 3,
        },
    )


@pytest.mark.parametrize(
    ("files", "ref", "message"),
    [
        pytest.param(
            {"a.txt": b"plain\n"}, "nosuchref", "not a valid object name", id="bad-ref"
        ),
        pytest.param(
            {"blob.bin": b"\0"}, "HEAD", "no text file to scan in HEAD", id="no-text"
        ),
        pytest.param(
            {"t.tar": _tar("w", {})},
            "HEAD",
            "no text file to scan in HEAD",
            id="empty-tar",
        ),
    ],
)
def test_archive_scan_exits_2(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    files: dict[str, bytes],
    ref: str,
    message: str,
) -> None:
    _commit(repo, files)
    got = main(
        ["--denylist", str(repo.parent / "deny.txt"), "--archive", ref, str(repo)]
    )
    out, err = capsys.readouterr()
    assert (got, out, message in err) == (2, "", True)


def test_git_scan_reads_compressed_blob_members(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The files inside a compressed blob are hits, a binary one read as latin-1, by
    path inside the blob and then line. A later commit that renames the blob reads
    it again and names its hits by the new path."""
    blob = _tar("w:gz", {"x/y.json": b"{}\n" + SECRET, "x/blob.bin": b"\0" + SECRET})
    first = _commit(repo, {"r.tar.gz": blob})
    subprocess.run(["git", "-C", str(repo), "mv", "r.tar.gz", "s.tar.gz"], check=True)
    renamed = _commit(repo, {})
    argv = ["--denylist", str(repo.parent / "deny.txt"), "--git", "HEAD", str(repo)]
    got = main(argv)
    report = json.loads(capsys.readouterr().out)
    found = [(hit["commit"], hit["path"], hit["line"]) for hit in report.pop("hits")]
    assert (got, found, report) == (
        1,
        [
            (first, "r.tar.gz!x/blob.bin", 1),
            (first, "r.tar.gz!x/y.json", 2),
            (renamed, "s.tar.gz!x/blob.bin", 1),
            (renamed, "s.tar.gz!x/y.json", 2),
        ],
        {
            "commits_scanned": 2,
            "blobs_scanned": 1,
            "blobs_binary": 2,
            "members_scanned": 4,
        },
    )


def test_git_scan_reads_a_blob_as_each_path_says(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A blob is read by the path each commit adds it under: gzip bytes added as
    `r.bin` are one binary blob with no hit, and the renames to `r.json.gz` and
    then `s.json.gz` each read its member, named by the path's own stem."""
    _commit(repo, {"r.bin": gzip.compress(SECRET, mtime=0)})
    subprocess.run(["git", "-C", str(repo), "mv", "r.bin", "r.json.gz"], check=True)
    second = _commit(repo, {})
    subprocess.run(["git", "-C", str(repo), "mv", "r.json.gz", "s.json.gz"], check=True)
    third = _commit(repo, {})
    argv = ["--denylist", str(repo.parent / "deny.txt"), "--git", "HEAD", str(repo)]
    got = main(argv)
    report = json.loads(capsys.readouterr().out)
    found = [(hit["commit"], hit["path"], hit["line"]) for hit in report.pop("hits")]
    assert (got, found, report) == (
        1,
        [(second, "r.json.gz!r.json", 1), (third, "s.json.gz!s.json", 1)],
        {
            "commits_scanned": 3,
            "blobs_scanned": 1,
            "blobs_binary": 1,
            "members_scanned": 2,
        },
    )


def test_git_scan_reads_a_symlink_blob_as_it_is(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A symlink named like a gzip file is read as the path it holds, not opened as
    gzip, so only the gzip file it points to gives a hit."""
    (repo / "latest.json.gz").symlink_to("v1.json.gz")
    subprocess.run(["git", "-C", str(repo), "add", "latest.json.gz"], check=True)
    commit = _commit(repo, {"v1.json.gz": gzip.compress(SECRET, mtime=0)})
    argv = ["--denylist", str(repo.parent / "deny.txt"), "--git", "HEAD", str(repo)]
    got = main(argv)
    report = json.loads(capsys.readouterr().out)
    found = [(hit["commit"], hit["path"], hit["line"]) for hit in report.pop("hits")]
    assert (got, found, report) == (
        1,
        [(commit, "v1.json.gz!v1.json", 1)],
        {
            "commits_scanned": 1,
            "blobs_scanned": 2,
            "blobs_binary": 0,
            "members_scanned": 1,
        },
    )


def test_git_scan_reads_a_binary_blob_as_latin_1(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A name stored in latin-1 in a binary blob matches its pattern, which reading
    the blob as UTF-8 would miss."""
    commit = _commit(repo, {"old.bin": b"\0owner M\xfcller\n"})
    (repo.parent / "deny.txt").write_text("m\u00fcller\n")
    argv = ["--denylist", str(repo.parent / "deny.txt"), "--git", "HEAD", str(repo)]
    got = main(argv)
    hits = json.loads(capsys.readouterr().out)["hits"]
    assert (got, hits) == (
        1,
        [{"commit": commit, "path": "old.bin", "line": 1, "pattern": "m\u00fcller"}],
    )


def test_git_scan_reads_a_renamed_blob_once(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A binary blob renamed by a later commit is read and counted once, and each
    commit's hit names the path that commit adds it under."""
    first = _commit(repo, {"a.png": b"\0" + SECRET})
    subprocess.run(["git", "-C", str(repo), "mv", "a.png", "b.png"], check=True)
    renamed = _commit(repo, {})
    argv = ["--denylist", str(repo.parent / "deny.txt"), "--git", "HEAD", str(repo)]
    got = main(argv)
    report = json.loads(capsys.readouterr().out)
    found = [(hit["commit"], hit["path"], hit["line"]) for hit in report.pop("hits")]
    assert (got, found, report) == (
        1,
        [(first, "a.png", 1), (renamed, "b.png", 1)],
        {
            "commits_scanned": 2,
            "blobs_scanned": 1,
            "blobs_binary": 1,
            "members_scanned": 0,
        },
    )


def test_git_scan_names_the_commit_of_an_unreadable_blob(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    commit = _commit(repo, {"bad.json.gz": b"not gzip"})
    argv = ["--denylist", str(repo.parent / "deny.txt"), "--git", "HEAD", str(repo)]
    got = main(argv)
    out, err = capsys.readouterr()
    where = f"commit {commit[:12]}: cannot read member bad.json.gz: "
    assert (got, out, err) == (2, "", where + "Not a gzipped file (b'no')\n")


def test_archive_and_git_are_exclusive(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["--denylist", "d.txt", "--archive", "HEAD", "--git", "HEAD", "."])
    assert stop.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
