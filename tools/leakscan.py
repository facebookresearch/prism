# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Scan a tree, the files of a git archive, or the commits of a git range, for
denylisted patterns and print the hits as one JSON document.

Usage: `python tools/leakscan.py --denylist FILE [--git REV_RANGE | --archive REF]
ROOT`, where `--denylist` may repeat. Without `--git` or `--archive`, the scan reads
the files under ROOT. When ROOT is the top of a git work tree, it starts with what
`git ls-files` lists, so an ignored venv or record at the top is left out. It walks
each directory that git lists, such as an untracked nested repository or a
submodule. With
`--archive`, ROOT is a git repository, and the scan reads the files that `git
archive REF` writes, in memory. With `--git`, ROOT is a git repository, and the
scan reads the author and committer lines and the message of each commit that `git
rev-list REV_RANGE` lists and each blob that such a commit adds or changes. In
every mode the scan also reads the files inside a `.gz`, `.xz`, or tar file, two
levels deep. Exit 0 means no hit and 1 means at least one hit. Exit 2 means a
denylist path is not a file, ROOT is not a directory, a tree or archive scan
read no text file, the scan cannot open, stat, or read a file, or a tree scan of
a ROOT that is not the top of a git work tree cannot open or list a directory.
At the top of a git work tree, the scan exits 2 if `git ls-files` exits 0 and
writes to stderr, as it does when it cannot open a directory.
A `--git` scan exits 2 if its range lists a commit in the shallow file.
Exit 2 also means git exits nonzero in `--git` or `--archive` mode, git reports
an object missing during a `--git` scan, or a compressed file cannot be read in
full. In every mode the scan exits 2 if `git rev-parse --local-env-vars` exits
nonzero or omits GIT_DIR. A tree scan skips a file whose lstat fails with ENOENT,
such as a file that git lists and the work tree lacks.
"""

import argparse
import errno
import gzip
import io
import json
import lzma
import os
import re
import stat
import subprocess
import sys
import tarfile
import zlib
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from pathlib import Path, PurePosixPath
from typing import IO, Literal, TypeVar, cast

_T = TypeVar("_T")

SKIP_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".hypothesis",
    }
)
BINARY_PROBE_BYTES = 8192
BLOB_MODES = frozenset({"100644", "100755", "120000"})
"""The git modes of a file, an executable, and a symlink, whose target is a blob. A
deleted file has mode 000000 and a submodule 160000, and neither has a blob here."""
MEMBER_LIMIT = 256 * 2**20
"""The largest file inside a compressed file that the scan reads, in bytes. A larger
one fails the scan, which never holds more of it than one byte past the limit."""
TAR_MODES: dict[str, Literal["r:", "r:gz", "r:xz"]] = {
    ".tar": "r:",
    ".tar.gz": "r:gz",
    ".tgz": "r:gz",
    ".tar.xz": "r:xz",
}
"""The mode in which the scan opens a tar, by its suffix. tarfile's default mode
picks the compression from the content, and a bzip2 or xz stream drops the bytes
after it without an error when they do not decompress, so the scan refuses content
that its suffix does not name."""
CHUNK_BYTES = 2**16
"""The most bytes the scan holds at a time where it reads a compressed file only to
find where it ends."""
KEPT_CONFIG_VARIABLES = frozenset({"GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT"})
"""The listed variables git keeps to pass the caller's `git -c` config to another
repository."""
EXTRA_REPO_VARIABLES = frozenset({"GIT_CEILING_DIRECTORIES", "GIT_NAMESPACE"})
"""The variables outside git's list that change which repository or refs it finds."""


class MemberError(ValueError):
    """A compressed file that the scan cannot read in full, which fails the scan,
    since a member left unread could hold a hit."""


class MissingObjectError(Exception):
    """Git reported an object as missing."""


class ListingError(Exception):
    """Git wrote an unexpected diagnostic while listing files."""


class GitEnvironmentError(Exception):
    """Git exited nonzero or omitted GIT_DIR when asked for its local variables."""


class ShallowHistoryError(Exception):
    """The range lists a commit whose parents the repository lacks."""


def _read_file(path: Path, read: Callable[[], _T]) -> _T:
    try:
        return read()
    except OSError as e:
        if e.filename is None:
            e.filename = os.fspath(path)
        raise


def load_denylist(path: Path) -> list[re.Pattern[str]]:
    """Compile one case-insensitive regex per line, skipping blank and `#` lines."""
    patterns = []
    for line in _read_file(path, path.read_text).splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            patterns.append(re.compile(line, re.IGNORECASE))
    return patterns


def is_binary(data: bytes) -> bool:
    """Whether the first 8192 bytes of `data` hold a NUL byte."""
    return b"\0" in data[:BINARY_PROBE_BYTES]


def line_hits(
    data: bytes, patterns: Sequence[re.Pattern[str]], encoding: str = "utf-8"
) -> list[tuple[int, str]]:
    """Return `(line, pattern)` for each pattern that matches each line of `data`,
    decoded from `encoding`, with 1-based lines, in line order and then in the order
    of `patterns`."""
    text = data.decode(encoding, errors="replace")
    # str.splitlines also breaks on \f, \x1c-\x1e, \x85 and U+2028, which
    # would shift line numbers away from what editors and grep -n report.
    return [
        (number, p.pattern)
        for number, line in enumerate(text.split("\n"), start=1)
        for p in patterns
        if p.search(line)
    ]


def compressed_kind(name: str) -> Literal["gz", "xz", "tar"] | None:
    """Return how the scan opens the file `name`, by its suffix alone: `tar` for a
    `.tar`, `.tar.gz`, `.tgz`, or `.tar.xz`, `gz` for any other `.gz`, `xz` for any
    other `.xz`, and None for a file it reads as it is."""
    if name.endswith(tuple(TAR_MODES)):
        return "tar"
    if name.endswith(".gz"):
        return "gz"
    if name.endswith(".xz"):
        return "xz"
    return None


def _untar(
    data: bytes, mode: Literal["r:", "r:gz", "r:xz"] = "r:", size: int = -1
) -> list[tuple[str, bytes]]:
    """Return `(name, bytes)` for each regular member of the tar `data`, opened in
    `mode`, each read up to `size` bytes, or whole when `size` is -1. Raises ReadError
    when a byte after the archive's end is not NUL."""
    with tarfile.open(fileobj=io.BytesIO(data), mode=mode) as tar:
        # extractfile returns None only for a member that is not a regular file.
        found = [
            (m.name, cast(IO[bytes], tar.extractfile(m)).read(size))
            for m in tar
            if m.isfile()
        ]
        # tarfile ends the archive without an error at a zero block, a bad header,
        # or a cut one, so a second tar or a member after a bad header goes unread.
        stream = cast(IO[bytes], tar.fileobj)
        stream.seek(tar.offset)
        while block := stream.read(CHUNK_BYTES):
            if block.strip(b"\0"):
                raise tarfile.ReadError("data after the end of the archive")
    return found


def _xz_tail(data: bytes) -> bytes:
    """Return the bytes after the first stream of the xz `data`. lzma.open, which
    tarfile also uses, skips bytes after a stream without an error when they do not
    decompress, so the scan refuses any."""
    xz = lzma.LZMADecompressor()
    xz.decompress(data, CHUNK_BYTES)
    while not xz.eof and not xz.needs_input:
        xz.decompress(b"", CHUNK_BYTES)
    return xz.unused_data


def members(name: str, data: bytes, depth: int = 1) -> list[tuple[str, bytes]]:
    """Return `(path, bytes)` for each file inside the compressed file `name`, which
    holds `data`, with `path` as `<name>!<inner>`: every regular member of a tar, or
    the one file of a `.gz` or `.xz`, named by the last part of `name` without its
    suffix. A compressed file inside is followed by the files inside it.

    Raises MemberError when `data` does not decompress as the suffix of `name` says,
    when it holds data after its end, which for an xz is the end of its first stream,
    when a file inside is larger than MEMBER_LIMIT, or when a third compressed file
    nests inside two."""
    if depth > 2:
        raise MemberError(f"member {name} nests more than 2 archives")
    kind = compressed_kind(name)
    try:
        if name.endswith(".xz") and _xz_tail(data):
            raise MemberError(f"cannot read member {name}: data after the xz stream")
        if kind == "tar":
            mode = next(m for s, m in TAR_MODES.items() if name.endswith(s))
            inner = _untar(data, mode, MEMBER_LIMIT + 1)
        else:
            opener = gzip.open if kind == "gz" else lzma.open
            with opener(io.BytesIO(data)) as stream:
                last = name.rpartition("!")[2]
                inner = [(PurePosixPath(last).stem, stream.read(MEMBER_LIMIT + 1))]
    except (OSError, EOFError, zlib.error, lzma.LZMAError, tarfile.TarError) as e:
        raise MemberError(f"cannot read member {name}: {e}") from e
    found = []
    for inner_name, content in inner:
        path = f"{name}!{inner_name}"
        if len(content) > MEMBER_LIMIT:
            raise MemberError(f"member {path} is larger than {MEMBER_LIMIT} bytes")
        found.append((path, content))
        if compressed_kind(path) is not None:
            found += members(path, content, depth + 1)
    return found


def _contents(name: str, data: bytes) -> tuple[list[tuple[str, bytes]], int]:
    """Return the files to read for the file `name` that holds `data`, and how many
    files it holds inside: itself and 0 for a file that is not compressed, and for a
    compressed one, each file inside it but the compressed ones, and their count."""
    if compressed_kind(name) is None:
        return [(name, data)], 0
    inner = members(name, data)
    return [m for m in inner if compressed_kind(m[0]) is None], len(inner)


def _git_caller_env(drop: frozenset[str] = frozenset()) -> dict[str, str]:
    """Return the environment with LC_ALL=C and without `drop` or GIT_TRACE names."""
    return {
        **{
            k: v
            for k, v in os.environ.items()
            if k not in drop and not k.startswith("GIT_TRACE")
        },
        "LC_ALL": "C",
    }


@cache
def _git_local_env_vars() -> frozenset[str]:
    """Return the names that `git rev-parse --local-env-vars` lists. The process
    asks git once and caches its answer.

    Raises GitEnvironmentError if git exits nonzero or omits GIT_DIR.
    An OSError starting git passes through.
    """
    command = ["git", "rev-parse", "--local-env-vars"]
    result = subprocess.run(
        command, capture_output=True, check=False, env=_git_caller_env()
    )
    if result.returncode:
        reason = (
            result.stderr.decode(errors="replace").strip()
            or f"exit status {result.returncode}"
        )
    else:
        names = frozenset(os.fsdecode(result.stdout).split())
        if "GIT_DIR" in names:
            return names
        reason = "answer lacked GIT_DIR"
    raise GitEnvironmentError(f"{' '.join(command)}: {reason}")


def _git_env() -> dict[str, str]:
    """Return the caller's environment for the scan's git commands. It drops
    the names that git lists except KEPT_CONFIG_VARIABLES. It also drops
    EXTRA_REPO_VARIABLES. These names could point git away from ROOT.
    It drops GIT_TRACE variables so git does not write traces to the stderr the
    scan reads. It sets GIT_NO_REPLACE_OBJECTS to disable replace refs and
    GIT_GRAFT_FILE to a path that cannot exist so grafts cannot cut commit
    parents. It sets LC_ALL=C so git's diagnostics stay untranslated.
    """
    drop = (_git_local_env_vars() - KEPT_CONFIG_VARIABLES) | EXTRA_REPO_VARIABLES
    return {
        **_git_caller_env(drop),
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_GRAFT_FILE": os.path.join(os.devnull, "grafts"),
    }


def _listed(root: Path) -> list[Path] | None:
    """Return the files under `root` that `git ls-files` lists, tracked or untracked
    but not ignored, when `root` is the top of a git work tree. Return None when it
    is not, git cannot start, or `--show-toplevel` or `ls-files` exits nonzero.
    Below the top, git would list no file of a directory that an ignore rule
    covers, such as out/, and no file that a rule such as `*.log` covers.
    When `git ls-files` exits 0 and writes to stderr, raises OSError if every line
    warns of a directory it cannot open, and ListingError otherwise. Raises
    GitEnvironmentError if the variable query exits nonzero or omits GIT_DIR."""
    try:
        top = os.fsdecode(_git(root, "rev-parse", "--show-toplevel")).rstrip("\n")
        if Path(top).resolve() != root.resolve():
            return None
        result = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
            ],
            capture_output=True,
            check=True,
            env=_git_env(),
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    if result.stderr:
        stderr = os.fsdecode(result.stderr)
        first, *rest = (
            re.fullmatch(r"warning: could not open directory '([^/].*/)': (.+)", line)
            for line in stderr.splitlines()
        )
        if first is not None and all(rest):
            path, reason = first.groups()
            number = next(
                (n for n in errno.errorcode if os.strerror(n) == reason), None
            )
            raise OSError(number, reason, str(root / path))
        raise ListingError(f"cannot list {root}: {stderr.strip()}")
    names = dict.fromkeys(filter(None, result.stdout.split(b"\0")))
    return [root / os.fsdecode(name) for name in names]


def _walk(root: Path) -> list[Path]:
    """Return every file under `root` but those in SKIP_DIRS and `.egg-info`
    directories and a `.git` file, which names the repository of a linked work tree.
    Raises OSError if the walk cannot open or list a directory.
    """

    def raise_error(error: OSError) -> None:
        raise error

    paths = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=raise_error):
        dirnames[:] = [
            d for d in dirnames if d not in SKIP_DIRS and not d.endswith(".egg-info")
        ]
        paths += [Path(dirpath, name) for name in filenames if name != ".git"]
    return paths


def _scan_files(
    files: Iterable[tuple[str, bytes]], patterns: Sequence[re.Pattern[str]]
) -> dict[str, object]:
    """Return `{"hits", "files_scanned", "files_skipped_binary", "members_scanned",
    "text_files_scanned"}` for the `(path, bytes)` of `files`.

    Each hit is `{"path", "line", "pattern"}` with a 1-based `line`, sorted by path
    and then line, where the path of a file inside a compressed file is
    `<path>!<inner>`. A file whose first 8192 bytes hold a NUL byte counts as binary
    and is not scanned. A compressed file counts as scanned, each file inside it
    counts in `members_scanned`, and a binary one also counts as binary.
    `text_files_scanned` counts each non-binary file checked for hits, including
    files inside compressed files. Raises MemberError when a compressed file
    cannot be read in full.
    """
    found: list[tuple[str, int, str]] = []
    scanned = skipped = inner = text_scanned = 0
    for name, data in files:
        contents, count = _contents(name, data)
        inner += count
        if compressed_kind(name) is not None or not is_binary(data):
            scanned += 1
        for path, content in contents:
            if is_binary(content):
                skipped += 1
            else:
                found += [(path, n, p) for n, p in line_hits(content, patterns)]
                text_scanned += 1
    found.sort(key=lambda hit: hit[:2])
    return {
        "hits": [{"path": f, "line": n, "pattern": p} for f, n, p in found],
        "files_scanned": scanned,
        "files_skipped_binary": skipped,
        "members_scanned": inner,
        "text_files_scanned": text_scanned,
    }


def scan(root: Path, patterns: Sequence[re.Pattern[str]]) -> dict[str, object]:
    """Return the document of `_scan_files` for the tree at `root`, with each path
    relative to `root`.

    When `root` is the top of a git work tree, the scan reads the files that `git
    ls-files` lists there, skipping untracked files that an ignore rule covers.
    It walks each directory that git lists, such as an untracked nested repository
    or a submodule.
    The scan walks the tree if git cannot start, `--show-toplevel` or `ls-files`
    exits nonzero, or `root` is anywhere else. It skips symlinks, other non-regular
    files, and listed files that the work tree lacks. Raises OSError if the walk
    cannot open or list a directory, or if a successful `git ls-files` writes only
    warnings for directories it cannot open. Other stderr from a successful
    listing raises ListingError. Raises GitEnvironmentError if the variable
    query exits nonzero or omits GIT_DIR.
    """

    def regular_files(paths: Iterable[Path]) -> Iterable[Path]:
        for path in paths:
            try:
                mode = path.lstat().st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISREG(mode):
                yield path
            elif stat.S_ISDIR(mode):
                yield from regular_files(_walk(path))

    listed = _listed(root)
    files = [
        (path.relative_to(root).as_posix(), _read_file(path, path.read_bytes))
        for path in regular_files(_walk(root) if listed is None else listed)
    ]
    return _scan_files(files, patterns)


def scan_archive(
    root: Path, ref: str, patterns: Sequence[re.Pattern[str]]
) -> dict[str, object]:
    """Return the document of `_scan_files` for the regular files that `git archive
    REF` writes in the repository at `root`, read in memory, so the scan reads what
    an export of REF ships and nothing else in the work tree. Raises
    CalledProcessError when `git archive` exits nonzero, and GitEnvironmentError
    if the variable query exits nonzero or omits GIT_DIR.
    """
    data = _git(root, "archive", "--format=tar", "--end-of-options", ref)
    return _scan_files(_untar(data), patterns)


def _git(root: Path, *args: str) -> bytes:
    """Return the stdout of `git -C root args` run in `_git_env()`. Raises
    CalledProcessError if the command exits nonzero, and GitEnvironmentError if
    the variable query exits nonzero or omits GIT_DIR."""
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, check=True, env=_git_env()
    ).stdout


def _changed_blobs(root: Path, commit: str) -> list[tuple[str, str, str]]:
    """Return `(path, mode, blob)` for each file that `commit` adds or changes,
    sorted by path. A merge counts a file only when it differs from every parent, as
    `git diff-tree -c` lists it, since a file equal to a parent's came from that
    parent."""
    out = _git(root, "diff-tree", "-r", "-z", "-c", "--root", "--no-commit-id", commit)
    fields = out.split(b"\0")
    blobs = []
    # Each entry is a header and a path. A header starts with one colon per parent,
    # then holds a mode for each parent and then the commit's, an object id for each
    # parent and then the commit's, and the status (git-diff-tree(1), "Raw output
    # format").
    for header, path in zip(fields[0::2], fields[1::2]):
        parents = len(header) - len(header.lstrip(b":"))
        words = header.lstrip(b":").decode().split()
        mode, blob = words[parents], words[2 * parents + 1]
        if mode in BLOB_MODES:
            blobs.append((path.decode(errors="replace"), mode, blob))
    return sorted(blobs)


def _objects(root: Path, ids: Sequence[str]) -> dict[str, bytes]:
    """Return the content of each object in `ids`, read by one `git cat-file --batch`
    run in `_git_env()`."""
    result = subprocess.run(
        ["git", "-C", str(root), "cat-file", "--batch"],
        input="".join(f"{i}\n" for i in ids).encode(),
        capture_output=True,
        check=True,
        env=_git_env(),
    )
    out = result.stdout
    objects = {}
    at = 0
    # Each object is a `<id> <type> <size>` line, its content, and a newline
    # (git-cat-file(1), "Batch output").
    for _ in ids:
        end = out.index(b"\n", at)
        fields = out[at:end].decode().split()
        if len(fields) == 2 and fields[1] == "missing":
            reason = result.stderr.decode(errors="replace").strip() or "missing"
            raise MissingObjectError(f"cannot read object {fields[0]}: {reason}")
        name, _type, size = fields
        objects[name] = out[end + 1 : end + 1 + int(size)]
        at = end + 2 + int(size)
    return objects


def scan_git(
    root: Path, rev_range: str, patterns: Sequence[re.Pattern[str]]
) -> dict[str, object]:
    """Return `{"hits", "commits_scanned", "blobs_scanned", "blobs_binary",
    "members_scanned"}` for the commits that `git rev-list REV_RANGE` lists in the
    repository at `root`.

    Each hit is `{"commit", "path", "line", "pattern"}`, where `path` is `header`
    for the commit's `author` or `committer` line, numbered as in the commit object,
    `message` for a line of the commit's message, and otherwise the path of a blob
    that the commit adds or changes. No other header line, such as the tree, a
    parent, or a signature, is read. Hits come parents before children, each commit's
    header, then its message, then its blobs, and blobs by path and then line. A
    blob is read once however many commits add it, and a file's blob added under a
    compressed path once for each such path, since the path says how to open it and
    names the files inside it. A symlink's blob, its target's path, is read as it is
    whatever its name. A binary blob, by the rule of `scan`, is read as latin-1, so
    a path stored as text in an image still matches. A compressed blob is read as
    `scan` reads a compressed file, with a binary file inside it read as latin-1.
    `blobs_scanned` counts each blob once, `blobs_binary` each binary blob and each
    binary file in each read of a compressed one, and `members_scanned` each file in
    each read of a compressed blob. Raises GitEnvironmentError if the variable
    query exits nonzero or omits GIT_DIR. Raises CalledProcessError if a later
    git command exits nonzero and MissingObjectError if git reports an object
    missing.
    Raises ShallowHistoryError if a listed commit is in the shallow file.
    Raises MemberError when a compressed blob cannot be read in full, naming the
    first commit that adds the blob under that path.
    """
    listed = _git(
        root, "rev-list", "--reverse", "--topo-order", "--end-of-options", rev_range
    )
    commits = listed.decode().split()
    shallow_path = root / os.fsdecode(
        _git(root, "rev-parse", "--git-path", "shallow")
    ).removesuffix("\n")
    try:
        shallow = set(_read_file(shallow_path, shallow_path.read_text).split())
    except FileNotFoundError:
        shallow = set()
    for commit in commits:
        if commit in shallow:
            raise ShallowHistoryError(
                f"cannot scan {rev_range}: the repository lacks the parents of "
                f"commit {commit}, which .git/shallow lists."
            )
    changed = {commit: _changed_blobs(root, commit) for commit in commits}
    # A read of a blob that is not compressed has an empty path, so its paths share
    # one read, and each hit takes the path of the commit that adds the blob. The
    # blob of a symlink, mode 120000, is its target's path whatever its name.
    reads = {
        commit: [
            (p if m != "120000" and compressed_kind(p) else "", b)
            for p, m, b in changed[commit]
        ]
        for commit in commits
    }
    first: dict[tuple[str, str], str] = {}
    for commit in commits:
        for read in reads[commit]:
            first.setdefault(read, commit)
    blobs = dict.fromkeys(blob for _, blob in first)
    objects = _objects(root, [*commits, *blobs])
    blob_hits: dict[tuple[str, str], list[tuple[str, int, str]]] = {}
    binary = inner = 0
    for (path, blob), commit in first.items():
        try:
            contents, count = _contents(path, objects[blob])
        except MemberError as e:
            raise MemberError(f"commit {commit[:12]}: {e}") from e
        inner += count
        found = []
        for name, content in contents:
            encoding = "utf-8"
            if is_binary(content):
                binary += 1
                encoding = "latin-1"
            found += [(name, n, p) for n, p in line_hits(content, patterns, encoding)]
        blob_hits[path, blob] = sorted(found, key=lambda hit: hit[:2])
    hits: list[dict[str, object]] = []
    for commit in commits:
        header, _, message = objects[commit].partition(b"\n\n")
        people = b"\n".join(
            line if line.startswith((b"author ", b"committer ")) else b""
            for line in header.split(b"\n")
        )
        for path, text in (("header", people), ("message", message)):
            hits += [
                {"commit": commit, "path": path, "line": n, "pattern": p}
                for n, p in line_hits(text, patterns)
            ]
        for (path, _, _), read in zip(changed[commit], reads[commit]):
            hits += [
                {"commit": commit, "path": name or path, "line": n, "pattern": p}
                for name, n, p in blob_hits[read]
            ]
    return {
        "hits": hits,
        "commits_scanned": len(commits),
        "blobs_scanned": len(blobs),
        "blobs_binary": binary,
        "members_scanned": inner,
    }


def _one_line(message: str) -> str:
    return message.replace("\n", r"\n").replace("\r", r"\r")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the scan from the command line and return the exit code."""
    parser = argparse.ArgumentParser(prog="leakscan.py")
    parser.add_argument("--denylist", type=Path, action="append", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--git", metavar="REV_RANGE")
    mode.add_argument("--archive", metavar="REF")
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        for denylist in args.denylist:
            if not denylist.is_file():
                print(f"denylist not found: {denylist}", file=sys.stderr)
                return 2
        if not args.root.is_dir():
            print(f"root not found: {args.root}", file=sys.stderr)
            return 2
        patterns = [p for denylist in args.denylist for p in load_denylist(denylist)]
        if args.git is not None:
            report = scan_git(args.root, args.git, patterns)
        elif args.archive is not None:
            report = scan_archive(args.root, args.archive, patterns)
        else:
            report = scan(args.root, patterns)
    except subprocess.CalledProcessError as e:
        print(e.stderr.decode(errors="replace").strip(), file=sys.stderr)
        return 2
    except (
        MissingObjectError,
        ListingError,
        GitEnvironmentError,
        ShallowHistoryError,
    ) as e:
        print(_one_line(str(e)), file=sys.stderr)
        return 2
    except MemberError as e:
        print(e, file=sys.stderr)
        return 2
    except OSError as e:
        where = f" {e.filename}" if e.filename is not None else ""
        detail = e.strerror or (str(e.args[0]) if e.args else "unknown error")
        symbol = (
            "no errno"
            if e.errno is None
            else errno.errorcode.get(e.errno, f"errno {e.errno}")
        )
        message = f"cannot read{where}: {detail} ({symbol})"
        print(_one_line(message), file=sys.stderr)
        return 2
    if args.git is None and report["text_files_scanned"] == 0:
        where = (
            f"in {args.archive}" if args.archive is not None else f"under {args.root}"
        )
        print(f"no text file to scan {where}", file=sys.stderr)
        return 2
    print(json.dumps(report))
    return 1 if report["hits"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
