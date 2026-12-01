# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Readers for host and kernel files."""

import errno
import os


def host_value(path: str | os.PathLike[str]) -> str:
    """Return the text of the file at `path`. Raises `OSError` unmapped when the file
    cannot be read, and `OSError` with errno `EILSEQ` and `path` as its `filename`
    when it is not UTF-8."""
    with open(path, "rb") as f:
        data = f.read()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as err:
        raise OSError(errno.EILSEQ, os.strerror(errno.EILSEQ), os.fspath(path)) from err


def host_listing(path: str | os.PathLike[str]) -> str:
    """Return the text of the file at `path`, with each byte that is not UTF-8 as
    a `\\xNN` escape. Raises `OSError` unmapped when the file cannot be read."""
    with open(path, "rb") as f:
        return f.read().decode(errors="backslashreplace")
