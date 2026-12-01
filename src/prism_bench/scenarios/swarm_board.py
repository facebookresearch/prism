# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`swarm.board`, message boards that writers publish and readers on other ranks
poll, judged with the `coord` promise table, with `placement` deciding which
readers judge which writer."""

from __future__ import annotations

import os
import random
import struct
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from hashlib import blake2b
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, NamedTuple

from pydantic import (
    Field,
    PositiveInt,
    model_validator,
)

from prism_bench.clock import Clock
from prism_bench.dist.context import ContextConflict, RankContext
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import (
    PhaseHazards,
    Property,
    RunRecord,
    SemanticsCheck,
    WorkloadInfo,
    violation_counts,
)
from prism_bench.scenarios.base import (
    ByteCount,
    Check,
    Floor,
    Json,
    JudgeContext,
    Mount,
    ParamsBase,
    PhaseSpec,
    PropertyCheck,
    Requirement,
    RunContext,
    VerifyContext,
    memory_share,
    op_range,
)
from prism_bench.scenarios.coord import (
    Pairing,
    PollTally,
    check_shared_mounts,
    check_world,
    held_rename_unpromised,
    judging_readers,
    more_ranks_error,
    mount_class,
    renamed_while_open,
    roles_error,
    same_size_unpromised,
    stale_read,
)
from prism_bench.scenarios.swarm import stonewall_ns
from prism_bench.storage.buffers import seeded_bytes
from prism_bench.storage.cache import CachePolicy, Durability, Flush, IoMode
from prism_bench.storage.faults import (
    Fault,
    FaultTally,
    Syscall,
    classify,
    close_fault,
    close_named,
    missing,
    open_fd,
    read_before,
    read_from,
    read_whole_and_close,
    stat_size,
)
from prism_bench.storage.posix import (
    IoError,
    apply_durability,
    closing_on_error,
    errno_name,
    write_full,
)
from prism_bench.units import MAX_WAIT_MS, Millis, PositiveSeconds
from prism_bench.verdict import Tally

Publish = Literal["rewrite", "replace", "append", "copyfile"]

Change = Literal["grow", "same_size", "shrink"]

Defect = Literal["torn", "short", "missing"]

WitnessKind = Literal["missing", "torn", "older"]

_KIND: Mapping[Defect, WitnessKind] = {
    "missing": "missing",
    "torn": "torn",
    "short": "torn",
}

_RACE_PROPERTY: Mapping[Publish, Property] = {
    "rewrite": "inplace_atomic",
    "replace": "atomic_replace",
    "append": "append_atomic",
    "copyfile": "inplace_atomic",
}


_HEADER = struct.Struct("<III")


def board_record(writer: int, gen: int, index: int, post_size: int, seed: int) -> bytes:
    """Return record `index` of board `writer` stamped with generation `gen`,
    `post_size` bytes: `(writer, gen, index)` as 12 little-endian bytes, filler from
    `random.Random(f"{seed}:{writer}:{gen}:{index}")`, the 16-byte blake2b of
    everything before it, and a newline."""
    rng = random.Random(f"{seed}:{writer}:{gen}:{index}")
    body = _HEADER.pack(writer, gen, index) + seeded_bytes(
        rng, post_size - _HEADER.size - 17
    )
    return body + blake2b(body, digest_size=16).digest() + b"\n"


def board_posts(change: Change, gen: int, posts_per_flush: int, flushes: int) -> int:
    """Return the posts that generation `gen` of a board holds: `gen *
    posts_per_flush` under `grow`, `posts_per_flush` under `same_size`, and
    `(2 * flushes + 1 - gen) * posts_per_flush` under `shrink`, which stays at
    least `posts_per_flush` up to generation `2 * flushes`, the last a run
    publishes."""
    if change == "grow":
        return gen * posts_per_flush
    if change == "same_size":
        return posts_per_flush
    return (2 * flushes + 1 - gen) * posts_per_flush


class ReadObs(NamedTuple):
    """What one whole read of a board showed: the generation it holds and no
    defect, or no generation and the defect, `missing` when no board was there.
    `call` names the call that found no board, as `stat of <path> raised ENOENT`,
    or is None."""

    gen: int | None
    defect: Defect | None
    call: str | None = None


def classify_board(
    data: bytes,
    publish: Publish,
    posts_per_flush: int,
    post_size: int,
    writer: int,
    seed: int,
    change: Change,
    flushes: int,
) -> ReadObs:
    """Return the generation of board `writer` that the bytes `data` hold.

    Under `replace` a read is whole when its length is a multiple of `post_size`,
    every record is the `board_record` of its position for one generation g, and it
    holds exactly the `board_posts` of g under `change`, so under `grow` the empty
    file is generation 0. A record unlike its `board_record` or a partial length is
    `torn`, and whole records of mixed generations or of the wrong count are
    `short`. `rewrite` and `copyfile` use the same rules, except that the empty file
    is `short`, because a board is judged only after generation 1 and an empty read
    is then the truncated board. Under `append` record j is stamped
    `j // posts_per_flush + 1`, the generation that appended it. A whole prefix of
    those records, with any partial record at the end skipped, is generation
    `whole records // posts_per_flush`, and a bad whole record is `torn`.
    """
    whole, partial = divmod(len(data), post_size)
    if publish != "append" and partial:
        return ReadObs(None, "torn")
    gens: set[int] = set()
    for j in range(whole):
        record = data[j * post_size : (j + 1) * post_size]
        if publish == "append":
            gen = j // posts_per_flush + 1
        else:
            gen = _HEADER.unpack_from(record)[1]
        if record != board_record(writer, gen, j, post_size, seed):
            return ReadObs(None, "torn")
        gens.add(gen)
    if publish == "append":
        return ReadObs(whole // posts_per_flush, None)
    if publish != "replace" and not data:
        return ReadObs(None, "short")
    gen = gens.pop() if gens else 0
    if gens or whole != board_posts(change, gen, posts_per_flush, flushes):
        return ReadObs(None, "short")
    return ReadObs(gen, None)


class Polled(NamedTuple):
    """One visibility poll of one board: `end`, the read that ended it, None when
    it timed out without one; `bad`, the first earlier read of the poll that was
    not exactly the new generation, an older generation or a defect, None when none
    was; and `late`, whether its last try started at or past its deadline, even
    when that try read `end`, or None when no try decided it: no try before the
    deadline showed the board short, because the reader reached the board only
    after it or the last try before it met a storage error, and the next, at or
    past it, read `end` or met one too."""

    end: ReadObs | None
    bad: ReadObs | None
    late: bool | None


class _Witness(NamedTuple):
    """One violation as a raw doc keeps it: `kind`, `missing` when the board was
    absent, `torn` for a digest, frame, or count mismatch, and `older` for a whole
    generation older than the reader saw before or, in `visibility`, other than
    the one published, and `text`, the check's example string for it."""

    kind: WitnessKind
    text: str


def _kind(obs: ReadObs) -> WitnessKind:
    return "older" if obs.defect is None else _KIND[obs.defect]


def _poll_findings(
    reader: str, rounds: Sequence[Mapping[str, Polled]], prop: Property
) -> Iterator[tuple[Property | Literal["timed_out"], _Witness]]:
    """Yield each finding of one reader's `visibility` rounds in round and board
    order, keyed by the check it counts in: `prop` for a poll whose `bad` or end
    read is not exactly generation k + 1, `timed_out` for a poll that read
    nothing, and `visible_within_timeout` for a late poll, which saw only older
    generations until its deadline."""
    for k, boards in enumerate(rounds):
        yield from _round_findings(reader, k, boards, prop)


def _round_findings(
    reader: str, k: int, boards: Mapping[str, Polled], prop: Property
) -> Iterator[tuple[Property | Literal["timed_out"], _Witness]]:
    """Yield each finding of one reader's `visibility` round k, as
    `_poll_findings` does. A reader judges each round in its phase, so the words
    of a poll are made only for a finding."""
    for board, (end, bad, late) in boards.items():
        shown = end if bad is None else bad
        if not late and shown is not None and shown.gen == k + 1:
            continue
        where = f"reader {reader} board {board} round {k}"
        if late:
            yield "visible_within_timeout", _Witness("older", f"{where}: timed out")
        if shown is None:
            yield (
                "timed_out",
                _Witness("older", f"{where}: timed out before a read"),
            )
        elif shown.gen != k + 1:
            text = f"{where}: {_seen(shown)}, published {k + 1}"
            yield prop, _Witness(_kind(shown), text)


def poll_witnesses(
    reader: str,
    rounds: Sequence[Mapping[str, Polled]],
    prop: Property = "close_to_open",
) -> dict[str, dict[str, str]]:
    """Return the first violation of `prop` and of `visible_within_timeout` among
    `rounds`, the `visibility` rounds of `reader` as it judged them, each as
    `{"kind", "text"}` under its check, the text being that check's example for
    it. Raises nothing."""
    first: dict[str, dict[str, str]] = {}
    for check, witness in _poll_findings(reader, rounds, prop):
        if check != "timed_out":
            first.setdefault(check, witness._asdict())
    return first


def _waited(boards: Mapping[str, Sequence[ReadObs]], board: str) -> str:
    """Return how a reader's reads of `board` ended when its `timeout_s` passed:
    with none, or with how many and the highest whole generation among them."""
    log = boards.get(board, ())
    if not log:
        return "timed out before a read"
    top = max((obs.gen for obs in log if obs.gen is not None), default=None)
    seen = "no whole generation" if top is None else f"highest generation {top}"
    return f"timed out after {len(log)} read{'' if len(log) == 1 else 's'}, {seen}"


def _race_findings(
    reader: str, boards: Mapping[str, Sequence[ReadObs]], check_wrong: bool
) -> list[_Witness]:
    """Return the violations of one reader's `race` reads, as the race check
    counts them, in board and read order. With `check_wrong`, torn and short
    reads are wrong data, which the race check does not count."""
    found = []
    for board, log in boards.items():
        floor = Floor()
        for n, obs in enumerate(log, 1):
            why, _ = _race_step(obs, floor, check_wrong)
            if why is not None:
                text = f"reader {reader} board {board} read {n}: {why}"
                found.append(_Witness(_kind(obs), text))
    return found


def _race_step(
    obs: ReadObs, floor: Floor, check_wrong: bool
) -> tuple[str | None, str | None]:
    """Judge `obs`, a `race` read of a board after reads whose highest generation
    is in `floor`, which a newer generation of `obs` raises. Return the words of
    a race check violation and the words of wrong data, with None for a check
    that holds. With `check_wrong`, a torn or short read goes to the wrong-data
    check."""
    if obs.gen is None:
        why = obs.call or _shown(obs)
        if check_wrong and obs.defect in ("torn", "short"):
            return None, why
        return why, None
    if (low := floor.see(obs.gen)) is not None:
        return f"{_shown(obs)} after {low}", None
    return None, None


def race_witnesses(
    prop: Property,
    reader: str,
    boards: Mapping[str, Sequence[ReadObs]],
    check_wrong: bool = False,
) -> dict[str, dict[str, str]]:
    """Return the first violation among `boards`, the `race` reads of `reader` by
    board path in read order, as `{"kind", "text"}` under `prop`, or `{}` when
    no read violates it. With `check_wrong`, torn and short reads are wrong data.
    Raises nothing."""
    found = _race_findings(reader, boards, check_wrong)
    return {prop: found[0]._asdict()} if found else {}


def _shown(obs: ReadObs) -> str:
    return f"generation {obs.gen}" if obs.gen is not None else f"a {obs.defect} file"


def _seen(obs: ReadObs) -> str:
    return obs.call or f"read {_shown(obs)}"


class BoardParams(ParamsBase):
    """The params of `swarm.board`."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        4: {"quiet_ms": 0},
        7: {"writer_fd": "close", "flush": "none", "change": "grow", "key_dirs": 1},
        10: {"change": "grow"},
    }

    boards: PositiveInt = 1
    """Boards, rank i writing `b<i>`, and every other rank reads. One forum per
    experiment, and how many share a mount is unknown, so 1, 10, and 60 are guesses."""
    key_dirs: PositiveInt = 1
    """Directories the boards are spread over, board i in `boards/d<i mod
    key_dirs>/`. 1 keeps every board directly in `boards/`. A filesystem can
    serialize creates and renames per directory, and an NFS client revalidates its
    cached names one directory at a time (nfs(5))."""
    publish: Publish = "replace"
    """`rewrite` truncates the board and writes it in place, as a forum that rewrites
    one shared file does. `replace` writes a temp file and renames it over the board,
    and `append` appends each generation with `O_APPEND`, the two safe ways to
    publish it. `copyfile` writes the next generation to a temporary file beside the
    board, then copies it over the live board as a library file copy does: it opens
    the board with `O_TRUNC`, copies the bytes with `sendfile`, and closes it, with
    no rename, then removes the temporary file."""
    change: Change = "grow"
    """How each generation changes the board. `grow` adds `posts_per_flush` posts,
    so generation g holds g times that many. `same_size` rewrites the same
    `posts_per_flush` posts with new contents every generation, so the size never
    changes, as an edit of a post in place does. `shrink` starts at
    `posts_per_flush` times `2 * flushes + 1` posts and drops `posts_per_flush`
    each generation, as a forum that evicts old posts does. `same_size` and
    `shrink` need a publish that rewrites the whole board."""
    post_size: Annotated[ByteCount, Field(ge=64)] = 10240
    """Bytes in each post record, such as `10KiB`, at least 64. Log records run from
    100 B to 64 KiB, and the default is a round size in that range."""
    posts_per_flush: PositiveInt = 4
    """Posts each generation adds (guess)."""
    flushes: PositiveInt = 20
    """Generations each phase publishes, a cap in `visibility` when `duration_s` is
    set."""
    flush_interval_ms: Millis = 0.0
    """Milliseconds a writer sleeps between generations in `race`. 3000 and 60000
    are the NFS defaults of `acregmin` and `acregmax` (nfs(5)), the bounds of how
    long a client keeps a file's cached size; 1000 is a stress guess."""
    poll_interval_ms: Millis = 0.0
    """Milliseconds a reader sleeps after each try of one board, outside the span,
    in phase `race` only, so with k boards left to judge a reader sleeps k times
    between two tries of one board. 3000 and 60000 are the NFS defaults of
    `acregmin` and `acregmax` (nfs(5)), and 1000 is a guess."""
    check: Literal["size", "digest", "held"] = "size"
    """`size` stats the board and reads it only once its size changed, as a reader
    that reloads on a size change does. `digest` reads it whole on every try.
    `held` opens the board once per phase and on every try checks the size of that
    open file and reads what was added since its last read, as a reader that tails
    a log does. `held` needs `publish=append`."""
    quiet_ms: Annotated[int, Field(ge=0, le=MAX_WAIT_MS)] = 0
    """Milliseconds each reader polls the unchanged board by `check` before each
    round of `visibility`, with no sleep and outside every op, as a reader that
    has watched an idle board for a while does. Over NFS, attribute cache timeouts
    grow while a file stays unchanged (nfs(5)). The time counts against
    `duration_s`."""
    durability: Literal["close", "fsync"] = "close"
    """What ends a publish: `close`, or `fsync` then close. Under `writer_fd=held`,
    which never closes, it stays `close` and `flush` sets the sync."""
    writer_fd: Literal["close", "held"] = "close"
    """`close` opens the board, writes one generation, and closes it for every
    publish. `held` opens the board once with `O_APPEND` in setup and appends
    every generation through that one descriptor until every reader is done, as a
    process that keeps its log open does, so no close ever tells a reader that the
    data is there. `held` needs `publish=append`."""
    flush: Literal["none", "fdatasync", "fsync"] = "none"
    """What follows each generation's write under `writer_fd=held`: nothing, as a
    logger that flushes its own buffer and never syncs does, `fdatasync`, or
    `fsync`."""
    timeout_s: PositiveSeconds = 90.0
    """Seconds a reader polls before it gives up, at least the writer's flushes plus
    two poll intervals, and 90 is above the 60 s NFS default of `acdirmax`."""
    placement: Pairing = "cross_node"
    """`cross_node` judges a board only by readers on another node than its writer,
    since a same-node read proves nothing on NFS. `same_node` uses every reader."""
    seed: int = 0
    """Seed of the records' filler."""
    duration_s: PositiveSeconds | None = 300.0
    """Seconds after which a rank wants no more rounds of `visibility`, which end
    once no rank wants one, the stonewall, and null runs every round. Phase `race`
    has no stonewall."""

    @model_validator(mode="after")
    def _readers_outlive_writer(self) -> BoardParams:
        writer_ns = self.flushes * round(self.flush_interval_ms * 10**6) + 2 * round(
            self.poll_interval_ms * 10**6
        )
        if round(self.timeout_s * 10**9) < writer_ns:
            raise ValueError(
                "timeout_s must cover flushes * flush_interval_ms plus two poll "
                "intervals, so readers outlive the writer"
            )
        return self

    @model_validator(mode="after")
    def _held_needs_append(self) -> BoardParams:
        if self.check == "held" and self.publish != "append":
            raise ValueError(
                "check=held needs publish=append, because a held fd keeps the old "
                "file after a replace"
            )
        return self

    @model_validator(mode="after")
    def _held_writer_needs_append(self) -> BoardParams:
        if self.writer_fd == "held" and self.publish != "append":
            raise ValueError(
                "writer_fd=held needs publish=append, because a writer that holds "
                "its fd open appends to one file and never replaces or truncates it"
            )
        return self

    @model_validator(mode="after")
    def _held_writer_never_closes(self) -> BoardParams:
        if self.writer_fd == "held" and self.durability != "close":
            raise ValueError(
                "writer_fd=held never closes the board, so durability does not "
                "apply; leave durability at close and set flush to none, "
                "fdatasync, or fsync"
            )
        return self

    @model_validator(mode="after")
    def _flush_needs_held_writer(self) -> BoardParams:
        if self.flush != "none" and self.writer_fd == "close":
            raise ValueError(
                "flush applies only to writer_fd=held; a writer that closes each "
                "generation ends it with durability close or fsync"
            )
        return self

    @model_validator(mode="after")
    def _change_needs_whole_publish(self) -> BoardParams:
        if self.change != "grow" and self.publish == "append":
            raise ValueError(
                f"change={self.change} needs publish rewrite, replace, or copyfile, "
                "since append only adds posts"
            )
        return self

    @model_validator(mode="after")
    def _same_size_needs_digest(self) -> BoardParams:
        if self.change == "same_size" and self.check == "size":
            raise ValueError(
                "change=same_size keeps every generation's size, so check=size "
                "never sees a new one; set check=digest"
            )
        return self

    @model_validator(mode="after")
    def _dirs_hold_boards(self) -> BoardParams:
        if self.key_dirs > self.boards:
            raise ValueError(
                f"key_dirs must be at most boards ({self.boards}), so every "
                "directory holds a board"
            )
        return self

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        return more_ranks_error(
            "swarm.board", "boards", self.boards, world_size
        ) or roles_error(
            range(self.boards),
            range(self.boards, world_size),
            nodes,
            self.placement,
            ("writer", "reader"),
        )


def _properties(params: BoardParams) -> tuple[Property, Property]:
    """Return the properties that judge phase `visibility` and phase `race`. A held
    writer never closes, so `close_to_open` cannot apply, and its one writer per
    board is not the concurrent appenders of `append_atomic`."""
    if params.writer_fd == "held":
        return "write_visible", "write_visible"
    return "close_to_open", _RACE_PROPERTY[params.publish]


def _board_path(workdir: Path, writer: int, key_dirs: int) -> Path:
    """Return the path of board `writer` under `workdir`: `boards/b<writer>`, in the
    directory `boards/d<writer mod key_dirs>` when `key_dirs` is above 1."""
    boards = workdir / "boards"
    if key_dirs > 1:
        boards /= f"d{writer % key_dirs}"
    return boards / f"b{writer}"


def _board(params: BoardParams, writer: int, gen: int, start: int = 0) -> bytes:
    """Return records `start` onward of board `writer` at generation `gen`, its
    `board_posts` under `change`, each stamped by the generation that appended it
    under `append` and `gen` otherwise."""
    ppf = params.posts_per_flush
    posts = board_posts(params.change, gen, ppf, params.flushes)
    return b"".join(
        board_record(
            writer,
            j // ppf + 1 if params.publish == "append" else gen,
            j,
            params.post_size,
            params.seed,
        )
        for j in range(start, posts)
    )


def _retained_bytes(params: BoardParams, writer: bool, judged: int) -> int:
    """Return the most board bytes a rank holds at once, counting each read as the
    largest board a run publishes, generation 0 under `change=shrink` and
    generation `2 * flushes` otherwise.

    A writer holds the generation it publishes and the next, whole boards under
    `rewrite`, `replace`, and `copyfile` and only their new records under `append`.
    Under `writer_fd=held` it builds every generation of `append` before that phase,
    while it still holds the last one of `race`. A reader holds three boards for
    each of its `judged` boards: the final board, and until it judges them, a poll's
    end read and first earlier read in `visibility`, or in `race` its previous read
    of the board and the read in hand.
    """
    ppf = params.posts_per_flush
    step = ppf * params.post_size
    largest = params.post_size * max(
        board_posts(params.change, g, ppf, params.flushes)
        for g in (0, 2 * params.flushes)
    )
    if not writer:
        return 3 * judged * largest
    held = params.writer_fd == "held"
    last = step if params.publish == "append" else largest
    final = params.post_size * board_posts(
        params.change, (3 if held else 2) * params.flushes, ppf, params.flushes
    )
    phase = (params.flushes + 1) * step if held else 2 * last
    return max(phase, last + 3 * final)


def _publish(path: Path, params: BoardParams, data: bytes) -> None:
    """Publish `data` to board `path` by `publish` and apply `durability`: the whole
    board under `rewrite`, `replace`, and `copyfile`, and the new records under
    `append`. A write that fails raises `IoError` (kind `io_error`, exit 4) under
    `rewrite`, `replace`, and `copyfile`, and its `OSError` unmapped under
    `append`. Under `append` one `os.write` of `data` is the publish that
    `append_atomic` judges, so one that moves fewer bytes raises `IoError` naming
    the board and both lengths, since a second write of the rest would publish
    one generation in two appends."""
    durability = Durability(params.durability)
    if params.publish == "copyfile":
        _copy_over(path, data, durability)
    elif params.publish == "rewrite":
        fd = os.open(path, os.O_WRONLY | os.O_TRUNC)
        with closing_on_error(fd):
            write_full(fd, memoryview(data))
        apply_durability(fd, durability, str(path))
    elif params.publish == "replace":
        fd = os.open(f"{path}.tmp", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        with closing_on_error(fd):
            write_full(fd, memoryview(data))
        apply_durability(fd, durability, f"{path}.tmp")
        os.rename(f"{path}.tmp", path)
    else:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        with closing_on_error(fd):
            wrote = os.write(fd, data)
            if wrote < len(data):
                raise IoError(f"append of {len(data)} bytes to {path} wrote {wrote}")
        apply_durability(fd, durability, str(path))


def _copy_over(path: Path, data: bytes, durability: Durability) -> None:
    """Write `data` to `<path>.tmp` and copy it over the board `path` as CPython's
    `shutil.copyfile` does on Linux: stat both files, open the temporary file
    read-only and the board with `O_TRUNC`, copy with `sendfile` until it returns
    0, and close both, with no rename. `durability` ends the board's write, and the
    temporary file, flushed but not synced as a library's temporary file is, is
    then removed. There is no fallback to `read` and `write`. An `OSError` raises
    `IoError` (kind `io_error`, exit 4) naming the call, as `write_full` and
    `apply_durability` name theirs, and a failed close raises `IoError` as `close
    of <path> raised <errno>` by `close_named`."""
    tmp = f"{path}.tmp"
    call = "open"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with closing_on_error(fd):
            write_full(fd, memoryview(data))
        close_named(fd, tmp)
        call = "stat"
        os.stat(tmp)
        os.stat(path)
        call = "open"
        src = os.open(tmp, os.O_RDONLY)
        with closing_on_error(src):
            dst = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            with closing_on_error(dst):
                call = "sendfile"
                offset, block = 0, max(len(data), 2**23)
                while sent := os.sendfile(dst, src, offset, block):
                    offset += sent
            apply_durability(dst, durability, str(path))
        close_named(src, tmp)
        call = "unlink"
        os.unlink(tmp)
    except OSError as err:
        raise IoError(
            f"copy of {tmp} over {path}: {call} gave {errno_name(err)}"
        ) from err


class _Poll(NamedTuple):
    """What one reader's poll of one board in a `visibility` round returned.

    `end` is the read that ended the poll, its bytes under `size` and `digest`
    and its `ReadObs` under `held`, None when the poll timed out without one.
    `late` says whether the try that ended the poll started at or past the
    deadline, and is None when no try decided it, as `_await_size` says. `moved`
    is the bytes every try read, and `first_earlier` is the first read that did
    not end the poll, its bytes, or the `ReadObs` of what a failed read already
    showed, None when no read did. `stale` counts the tries that did not
    end the poll, and `fresh` holds the clock before and after the try that ended
    it, None without one. `tries` counts every try the poll started, the one that
    met a fault included. `fault` is the first storage error a try met, the ENOENT
    that ends a poll by path, or another error after which the poll went on.
    `parked` says that the last try met such an error before the deadline, so the
    reader tries the board again after its other boards. `shut` is the first
    close that failed after a try's read, a storage error that fails the round's
    op but no evidence about the board, so the read it closed is judged."""

    end: bytes | ReadObs | None
    late: bool | None
    moved: int
    first_earlier: bytes | ReadObs | None
    stale: int
    fresh: tuple[int, int] | None
    tries: int
    fault: Fault | None = None
    parked: bool = False
    shut: Fault | None = None


class _Round(NamedTuple):
    """One reader's polls in one `visibility` round: `a` and `b`, its clock before
    the round's first collective and after the collective that follows the
    publish, the polls' `deadline`, and each board's `_Poll`."""

    a: int
    b: int
    deadline: int
    polls: dict[int, _Poll]


def _await_size(
    path: Path,
    size: int,
    check: Literal["size", "digest"],
    deadline_ns: int,
    clock: Clock,
    faults: FaultTally,
    where: str,
    start: _Poll | None = None,
    calls: dict[str, int] | None = None,
    end_gen: int | None = None,
    keep: Callable[[bytes | ReadObs], None] | None = None,
    seen: Callable[[bytes], ReadObs | None] | None = None,
) -> _Poll:
    """Poll `path` with no sleep until it holds `size` bytes, by `os.stat` and then
    one whole read under `size` or by whole reads under `digest`, counting each
    call in `calls` by `_count`. The poll's `first_earlier` read goes to `keep`
    as the poll keeps it, before its next try, so a later try that raises cannot
    drop it.

    The try that ends the poll is the `os.stat` that finds `size` under `size`
    and the read of `size` bytes under `digest`, whose first record must also be
    stamped `end_gen` when that is not None, since under `change=same_size` every
    generation has the same size. A try that started in time is not
    late however long it takes. An ENOENT from the `stat` or `open` ends
    the poll with it as `fault`, keeping `first_earlier`.
    A close that fails after a read counts in `faults` at `where`, the first is
    the poll's `shut`, and the read goes on to be judged.
    Any other storage error counts in `faults` at `where`, the first is the poll's
    `fault`, and the poll returns `parked`, so a reader whose other boards are
    healthy polls them before it tries this one again. A parked poll passed back
    as `start` goes on from its counts, so a later try still finds `size`. When
    the try that started at or past the deadline met one, the poll ends with no
    read and not parked, and its `late` is None, since no read showed the board
    short at the deadline. So is the `late` of a poll whose first try, or whose
    first try after the parked `start`, started at or past the deadline and read
    `size`, since no try before the deadline showed the board short: the reader
    was still polling its other boards, or the try before met an error. Such a
    try that reads less is late. The bytes a failed read got before it
    (`read_before`) are the poll's `first_earlier` when it has none and `seen`
    finds them wrong, as the `ReadObs` that `seen` gives."""
    moved, stale, tries, first = _resumed(start)
    earlier = None if start is None else start.first_earlier
    closed = None if start is None else start.shut
    # The next try is the poll's first, or its first after the parked `start`.
    resumed = True
    while True:
        s = clock.now_ns()
        late = s >= deadline_ns
        undecided = resumed and late
        resumed = False
        tries += 1
        got: bytes | int | Fault | None = None
        shut: Fault | None = None
        if check == "digest":
            got, shut = read_whole_and_close(path)
            r = clock.now_ns()
            _count(calls, got, "open", "read")
        else:
            got = stat_size(path)
            r = clock.now_ns()
            _count(calls, got, "stat")
            if got == size:
                got, shut = read_whole_and_close(path)
                _count(calls, got, "open", "read")
        if shut is not None:
            faults.add(where, shut)
            closed = closed or shut
        if missing(got):
            return _Poll(
                None, False, moved, earlier, stale, None, tries, got, shut=closed
            )
        if isinstance(got, Fault):
            faults.add(where, got)
            first = first or got
            if earlier is None and seen is not None:
                earlier = seen(read_before(got))
                if earlier is not None and keep is not None:
                    keep(earlier)
            return _Poll(
                None,
                None if late else False,
                moved,
                earlier,
                stale,
                None,
                tries,
                first,
                not late,
                shut=closed,
            )
        data = got if isinstance(got, bytes) else None
        if data is not None:
            moved += len(data)
        if data is not None and (
            check == "size"
            or len(data) == size
            and (end_gen is None or _HEADER.unpack_from(data)[1] == end_gen)
        ):
            on_time = None if undecided else late
            return _Poll(
                data, on_time, moved, earlier, stale, (s, r), tries, first, shut=closed
            )
        if earlier is None and data is not None:
            earlier = data
            if keep is not None:
                keep(data)
        stale += 1
        if late:
            return _Poll(
                None, True, moved, earlier, stale, None, tries, first, shut=closed
            )


def _resumed(start: _Poll | None) -> tuple[int, int, int, Fault | None]:
    """Return the bytes moved, stale tries, tries, and first fault of the parked
    poll `start`, all zero and None without one."""
    if start is None:
        return 0, 0, 0, None
    return start.moved, start.stale, start.tries, start.fault


def _count(calls: dict[str, int] | None, got: object, *syscalls: Syscall) -> None:
    """Count in `calls` one call of each of `syscalls`, the calls of one helper in
    the order it makes them, up to the one that raised `got` when `got` is its
    `Fault`, so a call counts in the unit that a `Fault` names it: one `read` is
    every `os.read` of one whole read until end of file. None counts nothing."""
    if calls is None:
        return
    for syscall in syscalls:
        calls[syscall] = calls.get(syscall, 0) + 1
        if isinstance(got, Fault) and got.syscall == syscall:
            return


def _frame(data: bytes, offset: int, expected: bytes, step: int) -> tuple[int, bool]:
    """Return the offset of a held-fd reader after `data`, read at `offset`, and
    whether a generation was torn. The offset moves over each whole generation of
    `step` bytes that equals `expected` at its place and stops at the first that
    does not, which is torn. A partial generation at the end is torn when its
    bytes differ from those of `expected` at its place, and otherwise waits for
    the next try."""
    whole = len(data) // step * step
    for j in range(0, whole, step):
        if data[j : j + step] != expected[offset + j : offset + j + step]:
            return offset + j, True
    tail = data[whole:]
    at = offset + whole
    return at, tail != expected[at : at + len(tail)]


def _await_held(
    path: Path,
    fd: int,
    offset: int,
    size: int,
    expected: bytes,
    step: int,
    deadline_ns: int,
    clock: Clock,
    met: Callable[[Fault], None],
    start: _Poll | None = None,
    kept: Callable[[], None] | None = None,
    calls: dict[str, int] | None = None,
) -> tuple[_Poll, int]:
    """Poll the board held open as `fd`, read up to `offset`, with no sleep until
    the reader's offset reaches `size`, and return the poll and the new offset.

    Each try is one `os.fstat` and one `os.pread` of the bytes past `offset`, and
    `_frame` moves the offset over the whole generations of `step` bytes that
    equal `expected`. The try that reaches `size` ends the poll with that
    generation, and a try that finds a torn generation ends it with a `torn`
    read. A storage error from the `fstat` or `pread` goes to `met`, the first is
    the poll's `fault`, and the poll is parked, and `late` is None when no try
    decided it, as `_await_size` says, unless the bytes that a failed `pread` got
    before it (`read_before`) already hold a torn generation, which ends the poll
    with a `torn` read. Each try whose read works calls `kept`, and `calls`
    counts each `fstat` and `pread` by `_count`."""
    moved, stale, tries, first = _resumed(start)
    # The next try is the poll's first, or its first after the parked `start`.
    resumed = True
    while True:
        s = clock.now_ns()
        late = s >= deadline_ns
        undecided = resumed and late
        resumed = False
        tries += 1
        data = read_from(fd, offset, path)
        if isinstance(data, Fault):
            _count(calls, data, "fstat", "pread")
            met(data)
            first = first or data
            at, torn = _frame(read_before(data), offset, expected, step)
            if torn:
                r = clock.now_ns()
                on_time = None if undecided else late
                torn_read = ReadObs(None, "torn")
                poll = _Poll(
                    torn_read, on_time, moved, None, stale, (s, r), tries, first
                )
                return poll, at
            unknown = None if late else False
            poll = _Poll(
                None, unknown, moved, None, stale, None, tries, first, not late
            )
            return poll, offset
        if kept is not None:
            kept()
        r = clock.now_ns()
        _count(calls, data, "fstat", "pread")
        moved += len(data)
        offset, torn = _frame(data, offset, expected, step)
        on_time = None if undecided else late
        if torn:
            torn_read = ReadObs(None, "torn")
            poll = _Poll(torn_read, on_time, moved, None, stale, (s, r), tries, first)
            return poll, offset
        if offset >= size:
            gen = ReadObs(offset // step, None)
            return _Poll(gen, on_time, moved, None, stale, (s, r), tries, first), offset
        stale += 1
        if late:
            return _Poll(None, True, moved, None, stale, None, tries, first), offset


def with_calls(tally: Tally, check: str, docs: Sequence[Any]) -> Tally:
    """Return `tally`, the check of phase `race`, with its `calls` and `misses`,
    the sums of the `calls` and `misses` of `docs`, the readers' raw docs of
    `race` with None for a rank without one. Return `tally` unchanged under
    `check=held`, whose ENOENT counts in `faults`, and when any doc lacks
    `calls`, as a raw doc written before PRISM counted them does, so the sums
    never leave out one reader's calls. `close_to_open` and
    `visible_within_timeout` count polls, so they take no calls. Raises
    nothing."""
    counted = [d for d in docs if d is not None]
    if check == "held" or not counted or any("calls" not in d for d in counted):
        return tally
    calls: dict[str, int] = {}
    misses: dict[str, int] = {}
    for doc in counted:
        for total, key in ((calls, "calls"), (misses, "misses")):
            for name, n in doc.get(key, {}).items():
                total[name] = total.get(name, 0) + n
    return tally._replace(calls=calls, misses=misses)


def _call_counts(
    calls: Mapping[str, int], gone: FaultTally | None
) -> dict[str, dict[str, int]]:
    """Return the raw doc fields of a reader's calls in one phase: `calls`, the
    calls its tries made on boards by syscall, as `_count` counts them, and
    `misses`, the tries of `gone` that found no board, by `<syscall> ENOENT`, both
    in key order. `gone` None, under `check=held`, has no misses, since there an
    ENOENT counts in `faults`."""
    missed = {} if gone is None else gone.counts
    return {
        "calls": dict(sorted(calls.items())),
        "misses": dict(sorted(missed.items())),
    }


def fill_calls(r: RunRecord, docs: Sequence[Any]) -> RunRecord:
    """Return `r`, a `swarm.board` record, with `calls` and `misses` on its check
    of phase `race` from `docs`, that phase's raw docs by rank, as `with_calls`
    sums them, when the check has none, as in a record written before PRISM
    recorded them. A check with calls then takes the place of its old count,
    `<property> violated <violations> of <checked>` or `<property> <violations>
    of <checked>`, in the record's error message, so the message words it as
    `violation_counts` does. Return `r` itself when nothing changes. Raises
    nothing."""
    check = r.params.get("check", BoardParams.model_fields["check"].default)
    race = set(_RACE_PROPERTY.values())
    semantics = [
        c
        if c.property not in race or c.calls
        else c.model_copy(update=with_calls(_tally(c), check, docs)._asdict())
        for c in r.semantics
    ]
    error = r.error
    for c in semantics:
        if c.calls and error is not None:
            counts, old = violation_counts(c), f"{c.violations} of {c.checked}"
            message = error.message.replace(
                f"{c.property} violated {old}", f"{c.property} violated{counts}"
            ).replace(f"{c.property} {old}", f"{c.property}{counts}")
            error = error.model_copy(update={"message": message})
    if semantics == r.semantics and error == r.error:
        return r
    return r.model_copy(update={"semantics": semantics, "error": error})


def _tally(c: SemanticsCheck) -> Tally:
    return Tally(**c.model_dump(exclude={"promised"}))


_DEAD_FD = frozenset({"ESTALE", "EBADF"})
"""The errnos of an `fstat` or `pread` of a held board fd after which `_drop` opens
the board again at once. An NFS client keeps a stale handle stale (nfs(5)), and
EBADF says the fd is gone. After any other errno a held reader keeps its fd for
one more try, so a one-off error leaves the next try reading through the handle it
held, which is what `check=held` tests, and drops it when that next call on the
same fd fails too, as when a client fails a dead handle with EIO."""

_EXPECTED_FAULTS = {
    "size": frozenset({"ESTALE", "ENOENT"}),
    "digest": frozenset({"ESTALE", "ENOENT"}),
    "held": frozenset({"ESTALE"}),
}
"""The errnos a reader of a board can meet under each `check` without a fault of
the storage: ESTALE for a handle of a replaced file (nfs(5)), and under `size`
and `digest` ENOENT from a stat or open for a name that is briefly absent, which
a read by path judges as a `missing` board. `held` needs `publish=append`, so no
writer removes or replaces a board, and an `open` that meets ENOENT, which no
check judges, is a fault of the storage. They are counted, and any other fails
the run after the checks are recorded."""

BOARD_METHODS = {"size": "stat", "digest": "reopen", "held": "held fd"}
"""The `method` of each phase's `hazards.stale_read` under each `check`."""

_EXPECTED_KEYS = {
    check: frozenset(
        f"{call} {errno}"
        for call in ("stat", "open", "read", "fstat", "pread")
        for errno in errnos
        if errno != "ENOENT" or call in ("stat", "open")
    )
    for check, errnos in _EXPECTED_FAULTS.items()
}
"""The fault keys of `_EXPECTED_FAULTS`, by `check`, which a reader's check counts
as no event. A close is never one."""


@dataclass
class _Judged(FaultTally):
    """A reader's `FaultTally` of one phase that also counts each fault in
    `checks`, the phase's checks, the check of its property first: one whose key
    `expected` names as one read that met no event in each, and any other as a
    storage error of the phase in the first."""

    checks: tuple[PropertyCheck, ...] = ()
    expected: frozenset[str] = frozenset()

    def add(self, where: str, fault: Fault) -> None:
        super().add(where, fault)
        first, *rest = self.checks
        if fault.key not in self.expected:
            first.met(fault, where)
            return
        first.read(fault, _itself, where, also=[(c, fault, _itself) for c in rest])


def _itself(words: str | None) -> str | None:
    """Judge an event by `words`, what is wrong with it, or None when it holds."""
    return words


class BoardScenario:
    """Publish a message board to readers on other ranks.

    Ranks below `boards` each write one board, `boards/b<r>` or `boards/d<r mod
    key_dirs>/b<r>`, and the other ranks read. A writer publishes each generation by
    `publish`, a write of `b<r>.tmp` renamed over the board, one `O_APPEND` `os.write`,
    an `O_TRUNC` rewrite, or a `sendfile` copy of `b<r>.tmp`. In phase `visibility` an
    op is one reader's polls of its boards until each holds the generation just
    published, between two gathers and broadcasts. In phase `race` an op is one `stat`
    of a board, with a whole read when the size changed or under `check=digest`. In
    co-phase `race-publish`, which shares the window of `race`, an op is one `_put` of
    a writer, so each writer records `flushes` ops there and each reader none. Under
    `writer_fd=held` phase `append` times each writer's appends through the fd it holds.
    The readers' checks record `close_to_open`, `visible_within_timeout`, and the
    property of `publish`, or `write_visible` under `writer_fd=held`, promised as every
    rank's mount says, and each writer reads its own final board. Where
    `renamed_while_open` takes `atomic_replace` from mounts that promise it, a torn or
    short race read under `publish=replace` is wrong data instead, since the writer
    closes each generation before the rename. A promised violation, such wrong data, or
    a wrong final board fails the run with `verify_mismatch` (exit 4), a promised
    check that only timed out with `scenario_error` (exit 4), a reader storage error
    other than ESTALE, or ENOENT from a stat or open without `check=held`, with
    `io_error` (exit 4), and a short append or a failed copy, write, sync, or close
    of a publish raises `IoError` (exit 4). Setup raises `ContextConflict` (exit 2)
    for too few ranks, bad placement, a multi-node `local` mount, or boards too
    large for the host's memory.

    See the benchmark page.
    """

    name: ClassVar[str] = "swarm.board"
    version: ClassVar[int] = 13
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit=(
            "one reader's stat of one board, with a whole read under `check=digest` "
            "or when its size changed"
        ),
        phase_op_unit={
            "visibility": (
                "one reader's polls of every board it judges, until each holds the "
                "generation just published or the reader times out"
            ),
            "race-publish": (
                "one writer's publish of one generation by `publish` with its "
                "`durability`, or under `writer_fd=held` its append to the board it "
                "holds open with its `flush`"
            ),
            "append": (
                "one writer's append of one generation to the board it holds open, "
                "with its flush"
            ),
        },
        synchronized=False,
        param_scale={
            "post_size": "per_rank",
            "posts_per_flush": "per_rank",
            "flushes": "per_rank",
        },
    )
    Params = BoardParams
    requires: ClassVar[frozenset[Requirement]] = frozenset()

    def __init__(self) -> None:
        self._own: Path | None = None
        self._fd: int | None = None
        self._appended_to: os.stat_result | None = None
        self._next = b""
        self._tail: list[bytes] = []
        self._boards: dict[int, Path] = {}
        self._finals: dict[int, bytes] = {}
        self._final = 0
        self._rounds: list[dict[str, Polled]] = []
        self._faults: dict[str, dict[str, Any]] = {}
        self._calls: dict[str, dict[str, int]] = {"visibility": {}, "race": {}}
        self._quiet_calls: dict[str, int] = {}
        self._strikes: set[int] = set()
        # The check of the running phase's property and, in `visibility`, that of
        # `visible_within_timeout`, made as the phase starts.
        self._check: PropertyCheck | None = None
        self._within: PropertyCheck | None = None
        self._wrong: Check | None = None
        # The race check and the words of each board whose final generation a
        # race reader had not seen when `timeout_s` passed, which `_count_left`
        # counts.
        self._left: list[tuple[PropertyCheck, str]] = []
        # The clock reading that starts the running round of `visibility`.
        self._round_a = 0

    def phases(self, params: BoardParams) -> list[PhaseSpec]:
        phases = [
            PhaseSpec(
                "visibility",
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                params.flushes,
                stonewall_ns(params.duration_s),
                ops_vary=True,
            ),
            PhaseSpec(
                "race",
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                params.flushes,
                ops_vary=True,
            ),
            PhaseSpec(
                "race-publish",
                SpanKind.MEASURED,
                CachePolicy.AS_IS,
                0,
                window="race",
                ops_vary=True,
            ),
        ]
        if params.writer_fd == "held":
            # Only writers append, while readers idle.
            phases.append(
                PhaseSpec(
                    "append",
                    SpanKind.MEASURED,
                    CachePolicy.AS_IS,
                    params.flushes,
                    ops_vary=True,
                )
            )
        return phases

    @staticmethod
    def unpromised(
        params: BoardParams,
        rank: RankContext,
        mounts: Sequence[Mount],
        promises: frozenset[Property],
    ) -> frozenset[Property]:
        """Return `atomic_replace` when a reader can hold a board open while its
        writer renames over it, as `renamed_while_open` says, and what
        `same_size_unpromised` gives for a `same_size` rewrite in place, while a
        rename makes a new file, so `replace` keeps the promise."""
        classes = {mount_class(fs) for fs, _ in mounts}
        writers = range(params.boards)
        judges = judging_readers(
            rank, writers, range(params.boards, rank.world_size), params.placement
        )
        taken: set[Property] = set()
        if renamed_while_open(classes, writers, judges, rank):
            taken.add("atomic_replace")
        if params.change == "same_size" and params.publish in ("rewrite", "copyfile"):
            taken |= same_size_unpromised(classes)
        return frozenset(taken)

    def setup(self, ctx: RunContext, params: BoardParams) -> None:
        check_world(ctx.rank, params)
        check_shared_mounts(ctx.rank, ctx.mounts, self.name)
        held = params.writer_fd == "held"
        durability = Flush(params.flush) if held else Durability(params.durability)
        ctx.record_data(IoMode.BUFFERED, durability, params.seed)
        rank = ctx.rank.rank
        judges = judging_readers(
            ctx.rank,
            range(params.boards),
            range(params.boards, ctx.rank.world_size),
            params.placement,
        )
        self._boards = {
            w: _board_path(ctx.workdir, w, params.key_dirs)
            for w, judged_by in enumerate(judges)
            if rank in judged_by
        }
        need = _retained_bytes(params, rank < params.boards, len(self._boards))
        per_node = ctx.rank.local_world_size
        share = memory_share(ctx.rank)
        if need > share:
            raise ContextConflict(
                f"swarm.board rank {rank} would keep {need} bytes of boards, more "
                f"than {share}, the host's physical memory over {per_node} ranks per "
                f"node. Lower flushes ({params.flushes}), posts_per_flush "
                f"({params.posts_per_flush}), or post_size ({params.post_size})"
            )
        if rank < params.boards:
            self._own = _board_path(ctx.workdir, rank, params.key_dirs)
            os.makedirs(self._own.parent, exist_ok=True)
            create = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            if held:
                self._fd = os.open(self._own, create | os.O_APPEND, 0o644)
                self._appended_to = os.fstat(self._fd)
            else:
                # Generation 0 follows `change` too, so a `same_size` board keeps
                # its size from the first publish on. Under `grow` it is empty.
                fd = os.open(self._own, create, 0o644)
                with closing_on_error(fd):
                    write_full(fd, memoryview(_board(params, rank, 0)))
                close_named(fd, self._own)
            ctx.read_set("verify", [self._own])
            self._build(params, rank, 1)
        else:
            for stage in ("visibility", "race"):
                ctx.read_set(stage, list(self._boards.values()))
        self._final = 2 * params.flushes
        self._build_finals(params)

    def _build_finals(self, params: BoardParams) -> None:
        """Keep generation `_final` of every board this rank reads."""
        self._finals = {w: _board(params, w, self._final) for w in self._boards}

    def _build(self, params: BoardParams, writer: int, gen: int) -> None:
        """Keep generation `gen` of board `writer` as the next one to publish, only
        its new records under `append`."""
        start = (gen - 1) * params.posts_per_flush if params.publish == "append" else 0
        self._next = _board(params, writer, gen, start)

    def _build_tail(self, params: BoardParams, writer: int) -> None:
        """Keep the new records of each generation that phase `append` adds to board
        `writer`, after generation `_final`, so that phase times only appends."""
        ppf = params.posts_per_flush
        first = self._final + 1
        self._tail = [
            _board(params, writer, g, (g - 1) * ppf)
            for g in range(first, first + params.flushes)
        ]

    def _put(self, params: BoardParams, data: bytes, rank: int, gen: int) -> None:
        """Publish `data`, generation `gen` of this writer's board: by `_publish`
        under `writer_fd=close`, and under `held` by one append through the held fd
        followed by `flush`. A failed append or flush raises `IoError` (kind
        `io_error`, exit 4) naming the writer, the generation, and the board."""
        assert self._own is not None
        if self._fd is None:
            _publish(self._own, params, data)
            return
        # `race-publish` and `append` time this call, so each message is built only on
        # failure.
        try:
            write_full(self._fd, memoryview(data))
        except IoError as err:
            where = f"writer r{rank} append of generation {gen} to board {self._own}"
            raise IoError(f"{where}: {err.message}") from err
        if params.flush == "none":
            return
        sync = os.fsync if params.flush == "fsync" else os.fdatasync
        try:
            sync(self._fd)
        except OSError as err:
            where = f"writer r{rank} append of generation {gen} to board {self._own}"
            raise IoError(f"{where}: {params.flush} gave {errno_name(err)}") from err

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: BoardParams, rec: Recorder
    ) -> None:
        self._count_left()
        if phase.name == "visibility":
            self._visibility(phase, ctx, params, rec)
        elif phase.name == "race":
            self._race(phase, ctx, params, rec)
        else:
            self._append(phase, ctx, params, rec)

    def _classify(self, params: BoardParams, data: bytes, writer: int) -> ReadObs:
        return classify_board(
            data,
            params.publish,
            params.posts_per_flush,
            params.post_size,
            writer,
            params.seed,
            params.change,
            params.flushes,
        )

    def _torn(self, params: BoardParams, writer: int, data: bytes) -> bool:
        """Return whether a whole record of `data`, the bytes a failed read of
        board `writer` under `append` got before it failed, is not the
        `board_record` of its place, stamped with the generation that appended
        it, as `classify_board` judges a record."""
        for j in range(len(data) // params.post_size):
            record = data[j * params.post_size : (j + 1) * params.post_size]
            gen = j // params.posts_per_flush + 1
            if record != board_record(writer, gen, j, params.post_size, params.seed):
                return True
        return False

    def _cut_wrong(
        self, params: BoardParams, writer: int, gen: int, data: bytes
    ) -> bool:
        """Return whether `data`, the bytes a failed read of board `writer` got
        before it failed in a poll for generation `gen`, already show a read that
        is not `gen`: under `append` a torn whole record (`_torn`), since every
        earlier generation starts the board and a whole read skips a cut last
        record, and otherwise a record, whole or cut, unlike the start of the
        `board_record` of its place at `gen`."""
        if params.publish == "append":
            return self._torn(params, writer, data)
        size = params.post_size
        for j in range(0, len(data), size):
            want = board_record(writer, gen, j // size, size, params.seed)
            if data[j : j + size] != want[: len(data) - j]:
                return True
        return False

    def _cut_seen(
        self, params: BoardParams, writer: int, gen: int, data: bytes
    ) -> ReadObs | None:
        """Return what `data`, the bytes a failed read of board `writer` got before
        it failed in a poll for generation `gen`, already show, or None when they
        could start `gen` (`_cut_wrong`). Under `append` that is a torn file.
        Otherwise it is a torn file for a record unlike its place (`_stamps`), a
        short file for records of more than one generation, and for records of
        one generation other than `gen` that generation. Records all of `gen`, or
        none, leave the wrong bytes past the last whole header, a torn file."""
        if not self._cut_wrong(params, writer, gen, data):
            return None
        if params.publish == "append":
            return ReadObs(None, "torn")
        gens = self._stamps(params, writer, data)
        if gens is None:
            return ReadObs(None, "torn")
        if len(gens) > 1:
            return ReadObs(None, "short")
        if gens and (shown := gens.pop()) != gen:
            return ReadObs(shown, None)
        return ReadObs(None, "torn")

    def _stamps(self, params: BoardParams, writer: int, data: bytes) -> set[int] | None:
        """Return the generations stamped in the records whose header `data`, the
        bytes a failed read of board `writer` got before it failed, holds whole,
        or None when one of them, a cut last record by its start, is not the
        `board_record` of its place at the generation its header stamps. The
        bytes past the last whole header show no generation."""
        size = params.post_size
        gens: set[int] = set()
        for j in range(0, len(data), size):
            record = data[j : j + size]
            if len(record) < _HEADER.size:
                break
            stamped = _HEADER.unpack_from(record)[1]
            want = board_record(writer, stamped, j // size, size, params.seed)
            if record != want[: len(record)]:
                return None
            gens.add(stamped)
        return gens

    def _cut_shown(
        self, params: BoardParams, writer: int, data: bytes, floor: Floor
    ) -> ReadObs | None:
        """Return what `data`, the bytes a failed `race` read of board `writer` got
        before it failed, already show after reads whose highest generation is in
        `floor`. Under `append` that is a torn file for a torn whole record
        (`_torn`), since a whole read skips a cut last record. Otherwise it is a
        torn file for a record unlike its place (`_stamps`), a short file for
        records of more than one generation, and for records all of one
        generation below `floor` that generation. Return None otherwise, since the
        rest of the board is unread."""
        if params.publish == "append":
            return ReadObs(None, "torn") if self._torn(params, writer, data) else None
        gens = self._stamps(params, writer, data)
        if gens is None:
            return ReadObs(None, "torn")
        if len(gens) > 1:
            return ReadObs(None, "short")
        if gens and floor.below(gen := gens.pop()):
            return ReadObs(gen, None)
        return None

    def _polled(
        self, params: BoardParams, writer: int, gen: int, poll: _Poll
    ) -> Polled:
        """Judge one poll of board `writer` for generation `gen`. Every read started
        after the writer's publish of `gen` returned, so an earlier read that is
        not exactly `gen`, a whole older generation or a torn or short read, is
        bad. A failed read's `first_earlier` comes judged (`_cut_seen`)."""
        bad = poll.first_earlier
        if isinstance(bad, bytes):
            bad = self._classify(params, bad, writer)
        if bad is not None and bad.gen == gen:
            bad = None
        end = poll.end
        if isinstance(end, bytes):
            end = self._classify(params, end, writer)
        return Polled(end, bad, poll.late)

    def _held_fds(
        self, ctx: RunContext, params: BoardParams, faults: FaultTally
    ) -> dict[int, int]:
        """Return the map that holds the fd of each board this rank reads under
        `check=held`, from the start of a phase until a call deferred past the
        window closes each, counting a close that fails in `faults`. The call is
        deferred first, so it runs before the call that keeps the phase's raw
        doc. Without `check=held` the map stays empty."""
        fds: dict[int, int] = {}
        self._strikes = set()
        if params.check == "held":
            ctx.defer_call(partial(self._close_held, ctx, fds, faults))
        return fds

    def _hold_all(
        self,
        ctx: RunContext,
        params: BoardParams,
        fds: dict[int, int],
        faults: FaultTally,
        calls: dict[str, int],
    ) -> None:
        """Under `check=held`, open and hold in `fds` each board this rank reads,
        counting in `faults` each `open` that fails and in `calls` each `open`."""
        if params.check == "held":
            for w in self._boards:
                _count(calls, self._hold(ctx, w, fds, faults), "open")

    def _close_held(
        self, ctx: RunContext, fds: dict[int, int], faults: FaultTally
    ) -> None:
        """Close each fd of `fds` and count a close that fails in `faults`."""
        for w, fd in fds.items():
            if (shut := close_fault(fd, self._boards[w])) is not None:
                faults.add(f"reader r{ctx.rank.rank} board b{w} close", shut)
        fds.clear()

    def _hold(
        self, ctx: RunContext, w: int, fds: dict[int, int], faults: FaultTally
    ) -> int | Fault:
        """Return the fd held for board `w`, opening it and holding it in `fds`
        when it has none. An `open` that meets a storage error counts in `faults`
        and returns its `Fault`, and the board's next try opens it again."""
        if w in fds:
            return fds[w]
        fd = open_fd(self._boards[w])
        if isinstance(fd, Fault):
            faults.add(f"reader r{ctx.rank.rank} board b{w} open", fd)
            return fd
        fds[w] = fd
        return fd

    def _drop(self, w: int, fds: dict[int, int], fault: Fault) -> Fault | None:
        """Close the held fd of board `w` and take it out of `fds` when `fault`, of
        its `fstat` or `pread`, has an errno of `_DEAD_FD` or follows a fault of the
        call before it on the same fd, so the board's next try opens it again by
        path and reads on from the same offset, and return the `Fault` of the
        close, or None. Any other first fault keeps the fd and puts `w` in
        `_strikes`, which a read that works on the fd clears (`_kept`), and not an
        `fstat` alone, which a client can answer from its cache. The fd closes at
        once, and not after the window, so a board whose every handle goes stale
        still holds one fd."""
        if w not in fds:
            return None
        if fault.errno not in _DEAD_FD and w not in self._strikes:
            self._strikes.add(w)
            return None
        self._strikes.discard(w)
        return close_fault(fds.pop(w), self._boards[w])

    def _kept(self, w: int) -> None:
        """Clear the strike of board `w` after a read of its held fd worked."""
        self._strikes.discard(w)

    def _quiet(
        self,
        ctx: RunContext,
        params: BoardParams,
        fds: dict[int, int],
        faults: FaultTally,
        k: int,
    ) -> None:
        """Poll each board by `check` for `quiet_ms` before round k, judging
        nothing, and under `check=held` only the boards held open. A storage error
        counts in `faults` and the quiet polls go on, and one that makes a held fd
        dead drops it (`_drop`), so the round opens that board again. Each call
        counts in `_quiet_calls`, apart from the tries of the window."""
        calls = self._quiet_calls
        until = ctx.clock.now_ns() + params.quiet_ms * 10**6
        while ctx.clock.now_ns() < until:
            for w, path in self._boards.items():
                where = f"reader r{ctx.rank.rank} board b{w} quiet before round {k}"
                got: object
                shut: Fault | None = None
                if params.check == "held":
                    if w not in fds:
                        continue
                    try:
                        got = os.fstat(fds[w])
                    except OSError as err:
                        got = classify(err, "fstat", path)
                    _count(calls, got, "fstat")
                elif params.check == "digest":
                    got, shut = read_whole_and_close(path)
                    _count(calls, got, "open", "read")
                else:
                    got = stat_size(path)
                    _count(calls, got, "stat")
                if isinstance(got, Fault):
                    faults.add(where, got)
                    shut = self._drop(w, fds, got) or shut
                if shut is not None:
                    faults.add(where, shut)

    def _visibility(
        self, phase: PhaseSpec, ctx: RunContext, params: BoardParams, rec: Recorder
    ) -> None:
        """Run the rounds of phase `visibility`, each three steps that every rank
        takes, so a rank whose part of a round fails ends the phase with every
        other rank at the step's agreement: the start, a reader's quiet polls
        and whether any rank wants the round, the publish of the writers, and
        the polls of the readers, each judged as its round ends."""
        prop = _properties(params)[0]
        expected = _EXPECTED_KEYS[params.check]
        self._check = ctx.check("visibility", prop, expected=expected, unit="polls")
        self._within = ctx.check(
            "visibility", "visible_within_timeout", expected=expected, unit="polls"
        )
        faults = _Judged(checks=(self._check, self._within), expected=expected)
        fds = self._held_fds(ctx, params, faults)
        tally = PollTally(faults=faults)
        gone = FaultTally()
        ctx.defer_call(partial(self._keep_polls, ctx, params, tally, gone))
        offsets = dict.fromkeys(self._boards, 0)
        rounds = op_range(phase.iterations, phase, ctx)
        gens = 0
        for k in range(phase.iterations):
            # A round runs while any rank's own stonewall is open, so every rank's
            # window covers its stonewall (docs/metrics.md, `exhausted_ranks`). The
            # agreement also starts the round on every rank, as a barrier does.
            start = partial(self._start_round, ctx, params, fds, faults, k, rounds)
            if not ctx.step(start, any):
                break
            gens = k + 1
            # A reader cannot tell a failed publish from a slow one.
            ctx.step(partial(self._publish_round, params, ctx.rank.rank, k + 1))
            b = ctx.clock.now_ns()
            polls = partial(
                self._poll_round,
                ctx,
                params,
                rec,
                (phase.iterations, k),
                (self._round_a, b),
                fds,
                faults,
                offsets,
                tally,
                gone,
            )
            ctx.step(polls)
        self._final = gens + params.flushes
        if self._own is not None:
            ctx.defer_call(partial(self._build, params, ctx.rank.rank, gens + 1))
        elif gens < params.flushes:
            ctx.defer_call(partial(self._build_finals, params))

    def _start_round(
        self,
        ctx: RunContext,
        params: BoardParams,
        fds: dict[int, int],
        faults: FaultTally,
        k: int,
        rounds: Iterator[int],
    ) -> bool:
        """Start round k on this rank and return whether this rank wants it, as
        `rounds`, this rank's `op_range` of the phase, gives its next index: before
        round 0 a reader opens and holds each board under `check=held`, before
        each round it polls its boards for `quiet_ms`, then `rounds` checks the
        rank's stonewall, so a stonewall that passes during the quiet polls ends
        the rank's rounds, and the round then starts on this rank's clock."""
        if k == 0:
            self._hold_all(ctx, params, fds, faults, self._calls["visibility"])
        if params.quiet_ms and self._boards:
            self._quiet(ctx, params, fds, faults, k)
        wants = next(rounds, None) is not None
        self._round_a = ctx.clock.now_ns()
        return wants

    def _publish_round(self, params: BoardParams, rank: int, gen: int) -> None:
        """Publish generation `gen` of this writer's board, which it built before.
        A reader publishes nothing."""
        if self._own is not None:
            self._put(params, self._next, rank, gen)

    def _poll_round(
        self,
        ctx: RunContext,
        params: BoardParams,
        rec: Recorder,
        at: tuple[int, int],
        window: tuple[int, int],
        fds: dict[int, int],
        faults: FaultTally,
        offsets: dict[int, int],
        tally: PollTally,
        gone: FaultTally,
    ) -> None:
        """Run this rank's part of round k of the phase's `iterations`, `at` being
        `(iterations, k)`, after the publish that `window`, the round's clock
        readings `(a, b)`, ends: a writer builds its next generation, and a reader
        polls each of its boards in one op until each holds generation k + 1 or
        `timeout_s` passes from `b`, and judges the polls."""
        iterations, k = at
        a, b = window
        # The writer builds the next generation while the readers poll, and
        # none after the last round: it records no ops, so a build then would
        # end its window after the readers' last span.
        if self._own is not None and k + 2 <= iterations:
            self._build(params, ctx.rank.rank, k + 2)
        if not self._boards:
            return
        posts = board_posts(
            params.change, k + 1, params.posts_per_flush, params.flushes
        )
        size = posts * params.post_size
        deadline_ns = b + round(params.timeout_s * 10**9)
        got: dict[int, _Poll] = {}
        earlier: dict[int, bytes | ReadObs] = {}
        try:
            with rec.op(0) as op:
                # A poll that meets a storage error is parked and tried again
                # after the reader's other boards, so a board that keeps failing
                # never holds up the polls of the others until the deadline.
                pending = list(self._boards)
                while pending:
                    for w in pending:
                        got[w] = self._poll_board(
                            ctx,
                            params,
                            w,
                            size,
                            deadline_ns,
                            fds,
                            faults,
                            offsets,
                            k,
                            got.get(w),
                            partial(earlier.__setitem__, w),
                        )
                        # Failed as each poll returns, so the round keeps the
                        # errno of its first error in time, not board order.
                        if (fault := got[w].fault or got[w].shut) is not None:
                            op.fail(fault.errno)
                    pending = [w for w in pending if got[w].parked]
                op.set_bytes(sum(poll.moved for poll in got.values()))
        except Exception:
            # A try that raises, such as one out of descriptors, ends the
            # phase. The reads the round already holds are judged first, so the
            # raise never drops a bad read: each ended poll whole, and the first
            # earlier read of a poll that had not ended.
            cut = {w: p for w, p in got.items() if not p.parked}
            for w, data in earlier.items():
                if w not in cut:
                    cut[w] = _Poll(None, None, 0, data, 0, None, 0)
            self._judge_polls(ctx, params, k, cut, gone)
            raise
        self._judge_round(ctx, params, k, _Round(a, b, deadline_ns, got), tally, gone)

    def _poll_board(
        self,
        ctx: RunContext,
        params: BoardParams,
        w: int,
        size: int,
        deadline_ns: int,
        fds: dict[int, int],
        faults: FaultTally,
        offsets: dict[int, int],
        k: int,
        start: _Poll | None,
        keep: Callable[[bytes | ReadObs], None],
    ) -> _Poll:
        """Poll board `w` in round k until it holds `size` bytes, and under
        `change=same_size` generation k + 1, going on from the parked poll
        `start`, if any, passing its first earlier read to `keep` as
        `_await_size` does. Under `check=held` an `open` of a board
        with no held fd that meets a storage error is one try that parks the
        poll, or, when it started at or past the deadline, ends it unjudged, and an
        error of the held fd that makes it dead drops it (`_drop`), so the next try
        opens the board again."""
        path = self._boards[w]
        where = f"reader r{ctx.rank.rank} board b{w} round {k}"
        calls = self._calls["visibility"]
        if params.check != "held":
            return _await_size(
                path,
                size,
                params.check,
                deadline_ns,
                ctx.clock,
                faults,
                where,
                start,
                calls,
                k + 1 if params.change == "same_size" else None,
                keep,
                partial(self._cut_seen, params, w, k + 1),
            )
        opens = w not in fds
        s = ctx.clock.now_ns()
        fd = self._hold(ctx, w, fds, faults)
        if opens:
            _count(calls, fd, "open")
        if isinstance(fd, Fault):
            moved, stale, tries, first = _resumed(start)
            late = s >= deadline_ns
            unknown = None if late else False
            return _Poll(
                None,
                unknown,
                moved,
                None,
                stale,
                None,
                tries + 1,
                first or fd,
                not late,
            )
        step = params.posts_per_flush * params.post_size

        def met(fault: Fault) -> None:
            faults.add(where, fault)
            if (shut := self._drop(w, fds, fault)) is not None:
                faults.add(where, shut)

        poll, offsets[w] = _await_held(
            path,
            fd,
            offsets[w],
            size,
            self._finals[w],
            step,
            deadline_ns,
            ctx.clock,
            met,
            start,
            partial(self._kept, w),
            calls,
        )
        return poll

    def _judge_round(
        self,
        ctx: RunContext,
        params: BoardParams,
        k: int,
        rnd: _Round,
        tally: PollTally,
        gone: FaultTally,
    ) -> None:
        """Judge round k's polls by `_judge_polls` into `_rounds` and count them in
        `tally`, so the reader keeps none of their reads. The `PollTally` counts
        every poll that ended on a read or timed out, but not one whose `late` is
        None, every try of every poll, and the round's publish window."""
        tally.window(rnd.a, rnd.b)
        for w, poll in rnd.polls.items():
            tally.tries += poll.tries
            where = f"reader r{ctx.rank.rank} board b{w} round {k}"
            if poll.late is not None and (poll.fresh is not None or poll.late):
                tally.add(rnd.a, rnd.b, poll.stale, poll.fresh, rnd.deadline, where)
        self._rounds.append(self._judge_polls(ctx, params, k, rnd.polls, gone))

    def _judge_polls(
        self,
        ctx: RunContext,
        params: BoardParams,
        k: int,
        polls: Mapping[int, _Poll],
        gone: FaultTally,
    ) -> dict[str, Polled]:
        """Judge `polls`, round k's polls by board, for generation k + 1, witness
        their findings, and return each judged poll by board path. A poll with no
        read, not late, and no earlier read is one whose open or last try met a
        storage error, and it judges nothing. A poll whose `late` is None judges
        only the property of its reads. Without `check=held` a poll that ended on
        an ENOENT from a stat or open found no board after the writer's publish
        returned, and no writer publishes while readers poll, so it is a `missing`
        read, and its call counts in `gone`."""
        judged: dict[str, Polled] = {}
        for w, poll in polls.items():
            met = poll.fault
            if met is not None and missing(met) and params.check != "held":
                gone.add(f"reader r{ctx.rank.rank} board b{w} round {k}", met)
                poll = poll._replace(end=ReadObs(None, "missing", met.text))
            if poll.end is not None or poll.late or poll.first_earlier is not None:
                judged[str(self._boards[w])] = self._polled(params, w, k + 1, poll)
        self._record_polls(f"r{ctx.rank.rank}", k, judged, _properties(params)[0])
        return judged

    def _record_polls(
        self, reader: str, k: int, judged: Mapping[str, Polled], prop: Property
    ) -> None:
        """Record each poll of `judged`, round k's judged polls of `reader` by
        board path, as one read: a judged event of the check of `prop`, a
        violation when its `bad` or end read is not exactly generation k + 1 and
        a timeout when it read nothing, and, unless its `late` is None, of the
        check of `visible_within_timeout`, a violation when it is late, each in
        the words of `_round_findings`."""
        assert self._check is not None and self._within is not None
        for board, polled in judged.items():
            found = {
                check: witness.text
                for check, witness in _round_findings(reader, k, {board: polled}, prop)
            }
            within = found.get("visible_within_timeout")
            also = [] if polled.late is None else [(self._within, within, _itself)]
            self._check.read(found.get(prop), _itself, also=also)
            if "timed_out" in found:
                self._check.late(found["timed_out"])

    def _keep_polls(
        self, ctx: RunContext, params: BoardParams, tally: PollTally, gone: FaultTally
    ) -> None:
        """On a reader keep the raw doc of `visibility`: `tally`, whose
        `FaultTally` counted each storage error of an open, a quiet poll, or a try
        in the window, the first witness of each check, the phase's `calls` and
        `misses` (`_call_counts`), `quiet_calls`, the calls of the quiet polls, and
        `missing_first`, the first call of `gone`."""
        if self._own is not None:
            return
        witness = poll_witnesses(
            f"r{ctx.rank.rank}", self._rounds, _properties(params)[0]
        )
        doc = tally.doc(witness) | _call_counts(self._calls["visibility"], gone)
        doc["quiet_calls"] = dict(sorted(self._quiet_calls.items()))
        if gone.first is not None:
            doc["missing_first"] = gone.first
        self._faults["visibility"] = doc
        ctx.keep_raw("visibility", doc)

    def _race(
        self, phase: PhaseSpec, ctx: RunContext, params: BoardParams, rec: Recorder
    ) -> None:
        expected = _EXPECTED_KEYS[params.check]
        prop = _properties(params)[1]
        self._check = ctx.check("race", prop, expected=expected, unit="reads")
        if self._own is not None:
            # A reader can see the final generation before the writer's `_put`
            # returns, so each `_put` is an op of `race-publish` in the shared
            # window. The writer builds each next generation after the publish
            # before it and sleeps the rest of the interval, both outside the span,
            # so the cadence holds whenever the interval exceeds the build. Like the
            # visibility writer, it builds nothing after its last publish.
            publish = ctx.co_recorders["race-publish"]
            first = self._final - params.flushes + 1
            interval_ns = round(params.flush_interval_ms * 10**6)
            built_ns = 0
            for i in op_range(phase.iterations, phase, ctx):
                if i:
                    ctx.sleep(max(0, interval_ns - built_ns))
                with publish.op(len(self._next)):
                    self._put(params, self._next, ctx.rank.rank, first + i)
                s = ctx.clock.now_ns()
                if i + 1 < phase.iterations:
                    self._build(params, ctx.rank.rank, first + i + 1)
                built_ns = ctx.clock.now_ns() - s
            if params.writer_fd == "held":
                ctx.defer_call(partial(self._build_tail, params, ctx.rank.rank))
            return
        if params.check == "held":
            self._race_held(ctx, params, rec)
            return
        if prop == "atomic_replace" and held_rename_unpromised(ctx):
            self._wrong = ctx.check("race", unit="reads")
        deadline_ns = ctx.clock.now_ns() + round(params.timeout_s * 10**9)
        poll_ns = round(params.poll_interval_ms * 10**6)
        sizes = dict.fromkeys(self._boards, -1)
        reads: dict[str, list[ReadObs]] = {str(p): [] for p in self._boards.values()}
        last: dict[int, tuple[bytes, ReadObs]] = {}
        tops: dict[str, Floor] = {}
        tally = PollTally(faults=_Judged(checks=(self._check,), expected=expected))
        gone = FaultTally()
        # Queued first, so a phase that raises keeps the raw doc, with no board
        # left, since none timed out.
        left: list[str] = []
        ctx.defer_call(partial(self._keep_reads, ctx, params, reads, tally, gone, left))
        calls = self._calls["race"]
        queue = deque(self._boards)
        while queue and ctx.clock.now_ns() < deadline_ns:
            w = queue.popleft()
            path = self._boards[w]
            with rec.op(0) as op:
                size = stat_size(path)
                got: bytes | int | Fault = size
                shut: Fault | None = None
                if isinstance(size, int) and (
                    params.check == "digest" or size != sizes[w]
                ):
                    got, shut = read_whole_and_close(path)
                    if isinstance(got, bytes):
                        op.set_bytes(len(got))
                if isinstance(got, Fault):
                    op.fail(got.errno)
                elif shut is not None:
                    op.fail(shut.errno)
            _count(calls, size, "stat")
            if isinstance(size, int) and not isinstance(got, int):
                _count(calls, got, "open", "read")
            tally.tries += 1
            log = reads[str(path)]
            data = got if isinstance(got, bytes) else None
            where = f"reader r{ctx.rank.rank} board b{w} read {len(log) + 1}"
            if shut is not None:
                tally.faults.add(where, shut)
            if isinstance(got, Fault):
                if missing(got):
                    # sshfs can lack the name for a moment while the writer
                    # renames over it (measured, one host), the missing board
                    # that atomic_replace forbids. The size stays unrecorded, so
                    # the next try reads.
                    gone.add(where, got)
                    self._log_race(
                        ctx,
                        params,
                        str(path),
                        log,
                        tops,
                        ReadObs(None, "missing", got.text),
                    )
                else:
                    tally.faults.add(where, got)
                    floor = tops.setdefault(str(path), Floor())
                    shown = self._cut_shown(params, w, read_before(got), floor)
                    if shown is not None:
                        self._log_race(ctx, params, str(path), log, tops, shown)
            elif data is not None and isinstance(size, int):
                sizes[w] = size
                # The read is judged here, between tries, so the reader keeps one
                # read per board, and a read equal to the one before is not judged
                # again.
                if w in last and last[w][0] == data:
                    obs = last[w][1]
                else:
                    obs = self._classify(params, data, w)
                last[w] = (data, obs)
                self._log_race(ctx, params, str(path), log, tops, obs)
                if data == self._finals[w]:
                    continue
            queue.append(w)
            if poll_ns:
                ctx.sleep(poll_ns)
        left += [str(self._boards[w]) for w in sorted(queue)]

    def _race_held(self, ctx: RunContext, params: BoardParams, rec: Recorder) -> None:
        """Read each board through one fd held for the phase until the reader's
        offset reaches its final board, a generation is torn, or `timeout_s`
        passes. Each read that moves the offset logs the generation reached, and a
        torn one logs `torn` and ends that board, as does a `pread` that failed
        after bytes that already hold a torn generation (`read_before`). A storage
        error of an open or a read ends only that try, and one that makes the held
        fd dead drops it (`_drop`). The board goes back in the queue after the same
        sleep, and its next try opens it again or reads on, so its later
        generations are read."""
        deadline_ns = ctx.clock.now_ns() + round(params.timeout_s * 10**9)
        poll_ns = round(params.poll_interval_ms * 10**6)
        step = params.posts_per_flush * params.post_size
        calls = self._calls["race"]
        assert self._check is not None
        faults = _Judged(checks=(self._check,), expected=_EXPECTED_KEYS[params.check])
        reads: dict[str, list[ReadObs]] = {str(p): [] for p in self._boards.values()}
        tally = PollTally(faults=faults)
        # Queued first, so a phase that raises keeps the raw doc, with no board
        # left, since none timed out.
        left: list[str] = []
        ctx.defer_call(partial(self._keep_reads, ctx, params, reads, tally, None, left))
        fds = self._held_fds(ctx, params, faults)
        self._hold_all(ctx, params, fds, faults, calls)
        offsets = dict.fromkeys(self._boards, 0)
        tops: dict[str, Floor] = {}
        queue = deque(self._boards)
        while queue and ctx.clock.now_ns() < deadline_ns:
            w = queue.popleft()
            path = self._boards[w]
            opens = w not in fds
            with rec.op(0) as op:
                fd = self._hold(ctx, w, fds, faults)
                data = fd if isinstance(fd, Fault) else read_from(fd, offsets[w], path)
                if isinstance(data, bytes):
                    op.set_bytes(len(data))
                else:
                    op.fail(data.errno)
            if opens:
                _count(calls, fd, "open")
            if not isinstance(fd, Fault):
                _count(calls, data, "fstat", "pread")
            tally.tries += 1
            log = reads[str(path)]
            final = self._finals[w]
            if isinstance(data, Fault) and data.syscall != "open":
                where = f"reader r{ctx.rank.rank} board b{w} read {len(log) + 1}"
                tally.faults.add(where, data)
                if (shut := self._drop(w, fds, data)) is not None:
                    tally.faults.add(where, shut)
                if _frame(read_before(data), offsets[w], final, step)[1]:
                    torn_read = ReadObs(None, "torn")
                    self._log_race(ctx, params, str(path), log, tops, torn_read)
                    continue
            elif not isinstance(data, Fault):
                self._kept(w)
                offset, torn = _frame(data, offsets[w], final, step)
                if torn:
                    self._log_race(
                        ctx, params, str(path), log, tops, ReadObs(None, "torn")
                    )
                    continue
                if offset > offsets[w]:
                    offsets[w] = offset
                    obs = ReadObs(offset // step, None)
                    self._log_race(ctx, params, str(path), log, tops, obs)
            if offsets[w] < len(final):
                queue.append(w)
                if poll_ns:
                    ctx.sleep(poll_ns)
        left += [str(self._boards[w]) for w in sorted(queue)]

    def _log_race(
        self,
        ctx: RunContext,
        params: BoardParams,
        board: str,
        log: list[ReadObs],
        tops: dict[str, Floor],
        obs: ReadObs,
    ) -> None:
        """Log `obs`, a `race` read of `board`, in `log`, its reads so far, and
        judge it once by the race check and by the wrong-data check if present.
        `tops` keeps the highest generation read of each board."""
        log.append(obs)
        violation, wrong = _race_step(
            obs, tops.setdefault(board, Floor()), self._wrong is not None
        )
        text = None
        why = violation or wrong
        if why is not None:
            text = f"reader r{ctx.rank.rank} board {board} read {len(log)}: {why}"
        assert self._check is not None
        also = (
            []
            if self._wrong is None
            else [(self._wrong, text if wrong else None, _itself)]
        )
        self._check.read(text if violation else None, _itself, also=also)

    def _keep_reads(
        self,
        ctx: RunContext,
        params: BoardParams,
        reads: dict[str, list[ReadObs]],
        tally: PollTally,
        gone: FaultTally | None,
        left: list[str],
    ) -> None:
        """Keep a reader's raw doc of `race`, which holds no polls, its `tries`, its
        faults, its race check's witness, its `calls` and `misses` (`_call_counts`),
        `timed_out`, `left`, the paths of the boards whose final generation it had
        not seen when `timeout_s` passed, which `_count_left` counts in the race
        check, and under `size` and `digest` `missing_first`, the call that first
        found no board. It runs also after a failed phase, so it judges nothing:
        whether a board's final generation should have come needs the writer's
        publish."""
        rank = ctx.rank.rank
        check = self._check
        assert check is not None
        self._left = [
            (check, f"reader r{rank} board {board}: {_waited(reads, board)}")
            for board in left
        ]
        witness = race_witnesses(
            _properties(params)[1], f"r{rank}", reads, self._wrong is not None
        )
        doc = tally.doc(witness) | _call_counts(self._calls["race"], gone)
        doc["timed_out"] = left
        if gone is not None and gone.first is not None:
            doc["missing_first"] = gone.first
        self._faults["race"] = doc
        ctx.keep_raw("race", doc)

    def _append(
        self, phase: PhaseSpec, ctx: RunContext, params: BoardParams, rec: Recorder
    ) -> None:
        """Time each writer's appends of the generations of `_tail` back to back
        through its held fd, one op per append with its flush. Readers idle."""
        if self._own is None:
            return
        first = self._final + 1
        for i in op_range(phase.iterations, phase, ctx):
            data = self._tail[i]
            with rec.op(len(data)):
                self._put(params, data, ctx.rank.rank, first + i)
        self._final += phase.iterations
        ctx.defer_call(self._tail.clear)

    def _count_left(self) -> None:
        """Count each board that a race reader's reads left, as `_keep_reads` keeps
        them, as one judged read of the race check that timed out, and forget
        them. `run_phase` calls it before each phase, and `verify` after
        `_final_board`, so phase `append` under `writer_fd=held`, or else
        `verify`, counts them: the runner starts either only once every rank's
        race passed (`runner._run_phases`), so the writer published the final
        generation."""
        for check, words in self._left:
            check.read(None, _itself)
            check.late(words)
        self._left.clear()

    def verify(self, ctx: VerifyContext, params: BoardParams) -> Json:
        """Each writer judges its own final board, as `_final_board` says. Every
        rank's phases have ended, so the close of a held fd tells no reader that
        its data is there. Each reader counts the boards its race reads left,
        unless phase `append` did (`_count_left`), and returns its raw docs of
        both phases, for the judge."""
        self._final_board(ctx.check("verify"), params, ctx.rank.rank)
        self._count_left()
        return None if self._own is not None else self._faults

    @staticmethod
    def judge(ctx: JudgeContext, params: BoardParams, docs: Sequence[Json]) -> None:
        """Record each phase's `hazards.stale_read` from the readers' raw docs."""
        readers = docs[params.boards :]
        for phase in ("visibility", "race"):
            raws = [d[phase] for d in readers if phase in d]
            hazards = PhaseHazards(
                stale_read=stale_read(raws, BOARD_METHODS[params.check])
            )
            ctx.record_hazards(phase, hazards)

    def _final_board(self, check: Check, params: BoardParams, rank: int) -> None:
        """Close the held fd of this writer's board, when it has one, and read the
        board, record in `check` what is wrong with it, bytes other than its final
        generation or, for bytes that are, a path that names another file than the
        one appended to. The bytes are compared before the `stat`, so a failed
        `stat` follows a wrong board. A read whose close fails is still judged. A
        read that fails after bytes the final generation does not start with is a
        wrong board too. A reader records and returns nothing."""
        if self._own is None:
            return
        where = f"writer r{rank} final read of board {self._own.name}"
        if self._fd is not None:
            # On NFS a late write error shows at the close (nfs(5)).
            fd, self._fd = self._fd, None
            if (shut := close_fault(fd, self._own)) is not None:
                check.read(shut, _itself, where)
                return
        final = _board(params, rank, self._final)
        wrong = f"board {self._own} is not generation {self._final}"
        data, shut = read_whole_and_close(self._own)
        if isinstance(data, Fault):
            # The bytes a failed read got before it are wrong only when the final
            # generation does not start with them.
            got, before = read_before(data), f"{wrong} before {data.text}"
            if got and not final.startswith(got):
                check.read(got, lambda _: before)
                check.met(data, where)
            else:
                check.read(data, _itself, where)
            check.met(shut, where)
            return
        appended = self._appended_to
        st: os.stat_result | Fault | None = None
        if appended is not None:
            try:
                st = os.stat(self._own)
            except OSError as err:
                st = classify(err, "stat", self._own)
        found: str | None = None
        if data != final:
            found = wrong
        elif (
            isinstance(st, os.stat_result)
            and appended is not None
            and not os.path.samestat(st, appended)
        ):
            found = (
                f"board {self._own} names inode {st.st_ino}, but writer r{rank} "
                f"appended through inode {appended.st_ino}"
            )
        check.read(data, lambda _: found)
        check.met(shut, where)
        if isinstance(st, Fault):
            check.met(st, where)

    def release(self, ctx: RunContext, params: BoardParams) -> None:
        """Close the held fd of this writer's board, if it is open. A failed close
        raises `IoError` (kind `io_error`, exit 4) as
        `close of <board> raised <errno>`."""
        if self._fd is not None:
            assert self._own is not None
            fd, self._fd = self._fd, None
            close_named(fd, self._own)

    def teardown(self, ctx: RunContext, params: BoardParams) -> None:
        if self._own is not None:
            for path in (self._own, self._own.with_suffix(".tmp")):
                with suppress(FileNotFoundError):
                    os.unlink(path)
