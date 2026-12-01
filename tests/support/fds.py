# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`held`, the descriptors this process holds, for tests that check that a call
leaves no descriptor open."""

import contextlib
import os


def held() -> set[tuple[int, str]]:
    """Return each descriptor this process holds as `(fd, target)`, where `target`
    is what its /proc/self/fd link names. A test asserts that a call leaves
    `held() - before` empty: a descriptor that something else closes during the
    call, as a collection of a file that another test leaked can, does not count,
    and a number that is closed and reused during the call counts only when its
    new target differs from the old one, so a reuse with the same target, such as
    /dev/null or an epoll selector, is not seen. The listing's own descriptor is
    closed by the time its link is read, so it drops out."""
    pairs = set()
    for name in os.listdir("/proc/self/fd"):
        with contextlib.suppress(FileNotFoundError):
            pairs.add((int(name), os.readlink(f"/proc/self/fd/{name}")))
    return pairs
