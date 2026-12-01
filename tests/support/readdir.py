# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Model a directory listing that resumes at a position after entries change."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator

_SCANDIR = os.scandir


class PositionalReaddir:
    """Read `chunk` entries at a time, resuming by position as in NFSv3 READDIR.

    Call `between` before each read after the first, then sort the current entries.
    """

    def __init__(self, path: str, chunk: int, between: Callable[[], None]) -> None:
        assert chunk > 0
        self._path = path
        self._chunk = chunk
        self._between = between
        self._entries = self._read()

    def _read(self) -> Generator[os.DirEntry[str], None, None]:
        cookie = 0
        while True:
            with _SCANDIR(self._path) as entries:
                names = sorted(entries, key=lambda entry: entry.name)
            page = names[cookie : cookie + self._chunk]
            yield from page
            cookie += len(page)
            if cookie >= len(names):
                return
            self._between()

    def __enter__(self) -> PositionalReaddir:  # noqa: PYI034, no subclasses
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._entries.close()

    def __iter__(self) -> PositionalReaddir:
        return self

    def __next__(self) -> os.DirEntry[str]:
        return next(self._entries)
