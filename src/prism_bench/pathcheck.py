# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Questions the CLI asks about a path before it reads one: whether it exists, is a
directory, or is a regular file, and which entries a directory holds.

Each answers no only for a path that is absent, with ENOENT or ENOTDIR. Any other
`OSError` raises a `PrismError` of the kind the caller passes, `usage` for a path the
user named and `io_error` for storage PRISM wrote, naming the path, the errno name,
and the strerror, where `Path.exists`, `Path.is_dir`, and `Path.is_file` raise it
unconverted and `Path.glob` drops it. `naming` gives a read's `OSError` the path that
a failed read(2) or close(2) leaves out.
"""

import errno
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from prism_bench.errors import ErrorKind, IoError, PrismError, UsageError

_ABSENT = (errno.ENOENT, errno.ENOTDIR)


def failed(kind: ErrorKind, verb: str, path: str | Path, err: OSError) -> PrismError:
    """Return the error of `kind` for `err`, which `verb` of `path` raised, worded
    `cannot <verb> <path>: <strerror> (<errno name>)`."""
    words = f"cannot {verb} {path}: {err.strerror or err}"
    if name := errno.errorcode.get(err.errno or 0):
        words += f" ({name})"
    return IoError(words) if kind is ErrorKind.IO_ERROR else UsageError(kind, words)


def _mode(path: str | Path, kind: ErrorKind) -> int | None:
    try:
        return os.stat(path).st_mode
    except OSError as err:
        if err.errno in _ABSENT:
            return None
        raise failed(kind, "stat", path, err) from None


def exists(path: str | Path, kind: ErrorKind) -> bool:
    """Return whether `path` exists, following symlinks."""
    return _mode(path, kind) is not None


def is_dir(path: str | Path, kind: ErrorKind) -> bool:
    """Return whether `path` is a directory, following symlinks."""
    mode = _mode(path, kind)
    return mode is not None and stat.S_ISDIR(mode)


def is_file(path: str | Path, kind: ErrorKind) -> bool:
    """Return whether `path` is a regular file, following symlinks."""
    mode = _mode(path, kind)
    return mode is not None and stat.S_ISREG(mode)


def entries(directory: Path, kind: ErrorKind, suffix: str = "") -> list[Path]:
    """Return the entries of `directory` whose names end in `suffix`, sorted, as
    `directory.glob("*" + suffix)` matches them, dotfiles and directories included,
    or none when `directory` is absent."""
    try:
        with os.scandir(directory) as found:
            names = [e.name for e in found if e.name.endswith(suffix)]
    except OSError as err:
        if err.errno in _ABSENT:
            return []
        raise failed(kind, "list", directory, err) from None
    return sorted(directory / name for name in names)


@contextmanager
def naming(path: str | Path) -> Iterator[None]:
    """Raise an `OSError` of the block that names no file as one that names `path`,
    of the same errno and so of the same subclass, such as `FileNotFoundError`."""
    try:
        yield
    except OSError as err:
        if err.filename is not None:
            raise
        raise OSError(err.errno, err.strerror, os.fspath(path)) from err
