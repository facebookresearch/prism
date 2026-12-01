# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The installed `prism_bench` tree: the files `prism remote deploy` packs and
hashes, and the digest of them that every run record names as
`tool.source_digest`."""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Iterable, Iterator
from importlib import resources
from typing import TYPE_CHECKING

from prism_bench.errors import IoError

if TYPE_CHECKING:
    from importlib.abc import Traversable
    from pathlib import Path


def read_shipped(path: Traversable | Path) -> str:
    """Return the UTF-8 text of `path`, a file PRISM ships. Raises `IoError` kind
    `io_error`, naming the path, for any `OSError` of the read or bytes that are
    not valid UTF-8."""
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as err:
        reason = err.strerror if isinstance(err, OSError) else None
        raise IoError(f"cannot read {path}: {reason or err}") from err


def package_files(node: Traversable, prefix: str) -> Iterator[tuple[str, bytes]]:
    """Yield `prefix` plus the relative name, and the bytes, of every package file
    under `node`. It skips bytecode and `__pycache__`, which each Python writes for
    itself through temp files a concurrent walk could see, and what no install
    ships but a laptop's tree can hold: hidden names, such as a `.DS_Store` or an
    editor's `.#name` lock, editor backups (`name~`, `#name#`), anything that is
    not a regular file or dir, such as a dangling link, and a file removed during
    the walk. So the digest of one source does not change with junk beside it.
    Raises `IoError` kind `io_error`, naming the path, for any other `OSError` of
    the walk."""
    try:
        for child in node.iterdir():
            name = child.name
            if skipped(name):
                continue
            if child.is_dir():
                yield from package_files(child, f"{prefix}{name}/")
            elif child.is_file() and not name.endswith(".pyc"):
                try:
                    yield f"{prefix}{name}", child.read_bytes()
                except FileNotFoundError:
                    continue
    except OSError as err:
        filename = err.filename or node
        raise IoError(f"cannot read {filename}: {err.strerror or err}") from err


def skipped(name: str) -> bool:
    """Return whether `package_files` skips a file or dir named `name`, as a
    `__pycache__`, a hidden name, or an editor's lock or backup. Beyond these,
    `package_files` skips each file whose name ends in `.pyc`."""
    return name == "__pycache__" or name.startswith((".", "#")) or name.endswith("~")


def files_hash(files: Iterable[tuple[str, bytes]]) -> hashlib._Hash:
    """Return the sha256 over each `(name, bytes)` of `files` as
    `<name> NUL <size> NUL <bytes>`, in name order."""
    h = hashlib.sha256()
    for name, data in sorted(files):
        h.update(f"{name}\0{len(data)}\0".encode() + data)
    return h


def source_hash(source: Traversable) -> hashlib._Hash:
    """Return `files_hash` of `package_files(source)`. Raises `IoError` kind
    `io_error` as `package_files` does."""
    return files_hash(package_files(source, ""))


@functools.cache
def source_digest() -> str:
    """Return the first 12 hex digits of `source_hash` of the installed
    `prism_bench`, read once per process. A laptop install and a deployed bundle
    of one source give one digest. Raises `IoError` kind `io_error` as
    `package_files` does."""
    return source_hash(resources.files("prism_bench")).hexdigest()[:12]
