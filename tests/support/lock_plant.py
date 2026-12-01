# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted interleavings of two `coord.lock` ranks on `counter-0`, for thread ranks
through `run_job` and for process ranks under `prism launch`.

`Plant(mode, gates)` wraps the lock call, `os.pwrite`, and `os.pread` of each
rank, which it tells apart by the thread name `rank<r>` that `run_thread_ranks`
gives, else by `PRISM_RANK`. The ranks step through the plan by creating and
waiting for empty files in the directory `gates`, so the same plan orders threads
and processes. Only calls on `counter-0` are planted. The modes:

- `collide`: real locks, and each rank takes its lock in the turns `0 1 0 1 0 1`,
  so every increment is serialized. Each rank's second clear of the owner slot
  moves 1 byte, and the rank's next two pwrites, the rest of that clear and the
  clear after the failed step, raise EIO. Both cut clears leave
  0x8000000100000000, the two marks of op 1 with their first byte zeroed.
- `swap`: real locks in the turns `1 1 0 1 0 0`. Rank 1's ops 1 and 2 each meet
  EIO on their clear and the clear after it, and keep their marks, read back.
  Rank 0's op 0 finds rank 1's mark of op 1, and its mark moves 4 bytes, then
  meets EIO, as does the clear after it. Its first 4 bytes over rank 1's mark
  read as rank 0's mark of op 1, which rank 1's op 2 then finds, so rank 1's op
  2 found the mark of rank 0's op 1 before rank 0's op 1 ran.
- `overlap`: lock calls return without locking. Rank 0 stops in its first clear
  until rank 1 has taken rank 0's mark as the slot, finished its increment, and
  cleared the slot, and then clears as usual.
- `hide`: as `overlap`, but rank 0's clear and the clear after it move 0 bytes.
- `seen_fail`: as `overlap`, but rank 1's own mark then raises EIO, so the op
  that found rank 0's mark fails.
- `hide_late`: lock calls return without locking. Rank 1 reads the slot while
  rank 0 is in its first clear and stops before its own mark until rank 0 has
  released. Rank 0's clear and the clear after it move 0 bytes, so rank 0's mark
  stays in the slot when rank 0 releases.
- `mixhide`: lock calls return without locking, two increments each. Rank 1
  reads the slot after rank 0's op 0 marked it and writes its own mark after
  rank 0's op 0 released. Rank 0's op 1 reads rank 1's mark, and then its mark,
  the clear after it, and its read back of the slot raise EIO, so nothing tells
  what rank 0's op 1 left: a part of its mark over rank 1's can equal rank 0's
  mark of op 0, which rank 1 found.
- `mixhide_k`: as `mixhide`, but rank 1's op 0 meets EIO on its clear and the
  clear after it, and keeps its own mark, read back, which rank 1's op 1 finds.
- `paired`, `paired_whole`, and `paired_cut`, three increments each: rank 0's
  ops 1 and 2 each cut their clear to 1 byte, and the next two pwrites, the rest
  of the clear and the clear after it, raise EIO, so each keeps its mark with
  the first byte zeroed. Rank 1's op 0 finds what rank 0's op 1 kept, and rank
  1's op 1 finds what rank 0's op 2 kept after rank 0 released. Under `paired`
  real locks run in the turns `0 0 1 0 1 1`. Under the other two lock calls
  return without locking, and rank 0's op 2 reads the slot while rank 1's op 0
  is in its mark: after the whole mark under `paired_whole`, and after its first
  4 bytes, before the rest, under `paired_cut`. Those 4 bytes over what rank 0's
  op 1 kept read as rank 1's mark of op 1. Rank 0's op 2 then waits for rank 1's
  op 0 to release before it writes its own mark.

`python -m support.lock_plant <prism args>` installs the plan named by
`PRISM_LOCK_PLANT`, `<mode>:<gates>`, before it imports `prism_bench`, then runs
the `prism` CLI with the args."""

from __future__ import annotations

import errno
import fcntl
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from support.ranks import HANG_S

TURNS = {
    "collide": (0, 1, 0, 1, 0, 1),
    "swap": (1, 1, 0, 1, 0, 0),
    "paired": (0, 0, 1, 0, 1, 1),
}
"""The rank that takes each lock of `collide`, `swap`, and `paired`, in order."""

_CLEAR = bytes(8)
_EIO = OSError(errno.EIO, "planted EIO")


def _rank() -> int:
    name = threading.current_thread().name
    if name.startswith("rank") and name[4:].isdigit():
        return int(name[4:])
    return int(os.environ["PRISM_RANK"])


def _on_counter(fd: int) -> bool:
    return os.readlink(f"/proc/self/fd/{fd}").endswith("/counter-0")


class Plant:
    """The plan `mode` of two ranks, stepped through files in `gates`."""

    def __init__(self, mode: str, gates: Path) -> None:
        self.mode = mode
        self.gates = gates
        self.clears = [0, 0]
        self.eio = [0, 0]
        self.zero = [0, 0]
        self.locks = [0, 0]
        self.marks = [0, 0]
        self.counts = [0, 0]
        self.unread = [False, False]
        self.taken = [0, 0]
        self.slot_reads = 0

    def open_gate(self, name: str) -> None:
        (self.gates / name).touch()

    def wait_gate(self, name: str) -> None:
        end = time.monotonic() + HANG_S
        while not (self.gates / name).exists():
            if time.monotonic() > end:
                raise TimeoutError(f"gate {name} never opened")
            time.sleep(0.001)

    def _turn(self) -> int:
        path = self.gates / "turn"
        return int(path.read_text()) if path.exists() else 0

    def lock(self, real: Callable[[int, int], object]) -> Callable[[int, int], None]:
        """Return `real`, a lock call, wrapped in the plan."""

        def planted(fd: int, op: int) -> None:
            # Setup's probe of the mount's lock support locks a file of its own.
            if not _on_counter(fd):
                real(fd, op)
                return
            r = _rank()
            if turns := TURNS.get(self.mode, ()):
                if op != fcntl.LOCK_UN:
                    self.taken[r] += 1
                    end = time.monotonic() + HANG_S
                    while (k := self._turn()) < len(turns) and turns[k] != r:
                        if time.monotonic() > end:
                            raise TimeoutError(f"rank {r} never got turn {k}")
                        time.sleep(0.001)
                    real(fd, op)
                    return
                real(fd, op)
                if (k := self._turn()) < len(turns) and turns[k] == r:
                    tmp = self.gates / f"turn.{r}"
                    tmp.write_text(str(k + 1))
                    tmp.replace(self.gates / "turn")
                return
            if op == fcntl.LOCK_UN:
                self.locks[r] += 1
                self.open_gate(f"r{r}_unlocked{self.locks[r]}")
            elif self.mode.startswith("paired"):
                if (r, self.locks[r]) in ((1, 0), (1, 1)):
                    self.wait_gate(f"r0_unlocked{self.locks[1] + 2}")
            elif self.mode.startswith("mixhide"):
                if (r, self.locks[r]) == (1, 0):
                    self.wait_gate("r0_marked")
                elif (r, self.locks[r]) == (0, 1):
                    self.wait_gate("r1_marked")
            elif r == 1 and self.locks[1] == 0:
                self.wait_gate("r0_in_clear")

        return planted

    def pwrite(
        self, real: Callable[[int, bytes, int], int]
    ) -> Callable[[int, bytes, int], int]:
        """Return `real`, `os.pwrite`, wrapped in the plan."""

        def planted(fd: int, data: bytes, offset: int) -> int:
            if not _on_counter(fd):
                return real(fd, data, offset)
            r = _rank()
            if self.eio[r]:
                self.eio[r] -= 1
                mixhide = self.mode.startswith("mixhide")
                self.unread[r] = mixhide and r == 0 and not self.eio[r]
                raise _EIO
            if self.zero[r]:
                self.zero[r] -= 1
                return 0
            clear = (bytes(data), offset) == (_CLEAR, 8)
            mark = offset == 8 and not clear
            self.clears[r] += clear
            self.marks[r] += mark
            self.counts[r] += offset == 0
            if self.mode.startswith("mixhide"):
                if (r, clear, self.clears[1], self.mode) == (1, True, 1, "mixhide_k"):
                    self.eio[1] = 1
                    raise _EIO
                if (r, offset, self.counts[0]) == (0, 0, 1):
                    self.open_gate("r0_marked")
                    self.wait_gate("r1_read")
                elif (r, mark, self.marks[1]) == (1, True, 1):
                    self.open_gate("r1_read")
                    self.wait_gate("r0_unlocked1")
                elif (r, offset, self.counts[1]) == (1, 0, 1):
                    self.open_gate("r1_marked")
                    self.wait_gate("r0_unlocked2")
                elif (r, mark, self.marks[0]) == (0, True, 2):
                    self.eio[0] = 1
                    raise _EIO
                return real(fd, data, offset)
            if self.mode.startswith("paired"):
                if (r, clear) == (0, True) and self.clears[0] in (2, 3):
                    self.eio[0] = 2
                    return real(fd, bytes(data)[:1], offset)
                if (r, mark, self.marks[0]) == (0, True, 3) and self.mode != "paired":
                    self.wait_gate("r1_unlocked1")
                if (r, mark, self.marks[1]) == (1, True, 1) and self.mode != "paired":
                    cut = self.mode == "paired_cut"
                    moved = real(fd, bytes(data)[:4] if cut else data, offset)
                    self.open_gate("r1_marked")
                    self.wait_gate("r0_read")
                    return moved
                return real(fd, data, offset)
            if self.mode == "seen_fail" and (r, mark) == (1, True):
                raise _EIO
            if self.mode == "swap":
                n = self.taken[r] - 1
                if (r, clear) == (1, True) and n in (1, 2):
                    self.eio[1] = 1
                    raise _EIO
                if (r, n, mark, len(data)) == (0, 0, True, 8):
                    self.eio[0] = 2
                    return real(fd, bytes(data)[:4], offset)
                return real(fd, data, offset)
            if self.mode == "collide" and clear and self.clears[r] == 2:
                self.eio[r] = 2
                return real(fd, bytes(data)[:1], offset)
            if self.mode != "collide" and r == 0 and clear and self.clears[0] == 1:
                self.open_gate("r0_in_clear")
                late = self.mode == "hide_late"
                self.wait_gate("r1_read" if late else "r1_unlocked1")
                if self.mode in ("overlap", "seen_fail"):
                    return real(fd, data, offset)
                self.zero[0] = 1
                return 0
            if self.mode == "hide_late" and r == 1 and mark:
                self.open_gate("r1_read")
                self.wait_gate("r0_unlocked1")
            return real(fd, data, offset)

        return planted

    def pread(
        self, real: Callable[[int, int, int], bytes]
    ) -> Callable[[int, int, int], bytes]:
        """Return `real`, `os.pread`, wrapped in the plan."""

        def planted(fd: int, size: int, offset: int) -> bytes:
            if not _on_counter(fd):
                return real(fd, size, offset)
            r = _rank()
            if self.unread[r] and offset == 8:
                self.unread[r] = False
                raise _EIO
            if self.mode in ("paired_whole", "paired_cut") and (r, offset) == (0, 8):
                self.slot_reads += 1
                # Rank 0 reads the slot at the start of ops 0 and 1, reads it back
                # in op 1, and reads it at the start of op 2.
                if self.slot_reads == 4:
                    self.wait_gate("r1_marked")
                    got = real(fd, size, offset)
                    self.open_gate("r0_read")
                    return got
            return real(fd, size, offset)

        return planted


def main() -> int:
    """Install the plan of `PRISM_LOCK_PLANT` and run the `prism` CLI."""
    mode, gates = os.environ["PRISM_LOCK_PLANT"].split(":", 1)
    plant = Plant(mode, Path(gates))
    # Both patches land before prism_bench imports, which binds fcntl.lockf.
    fcntl.lockf = plant.lock(fcntl.lockf)  # type: ignore[assignment]
    os.pwrite = plant.pwrite(os.pwrite)  # type: ignore[assignment]
    os.pread = plant.pread(os.pread)
    from prism_bench.cli import main as prism

    return prism(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
