# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Drive the storage layer from the shell for live lanes and perf probes.

Usage: `python tools/storage_probe.py write --target DIR --size SIZE --block SIZE
--io-mode {buffered,direct} --durability {fsync,close,none} --pattern {zero,seeded}
[--unaligned]` writes `DIR/storage_probe.bin`, times open to close, and prints one
`{"path", "bytes", "wall_ns", "throughput_bps"}` document. `python
tools/storage_probe.py cache --policy {cold,warm,as-is} [--drop-hook JSON_ARGV]
FILE...` runs `prepare` on the files and prints one `{"policy", "drop_method",
"residency_before_pct"}` document. A `PrismError`, bad flags included, prints one
`{"error": {...}}` document and exits with its kind's code.
"""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from typing import Any

from prism_bench.cli import JsonArgumentParser
from prism_bench.clock import MonotonicClock
from prism_bench.errors import PrismError
from prism_bench.storage.buffers import AlignedBuffer
from prism_bench.storage.cache import (
    CachePolicy,
    Durability,
    IoMode,
    prepare,
    run_drop_hook,
)
from prism_bench.storage.faults import close_named
from prism_bench.storage.posix import apply_durability, open_for, write_full
from prism_bench.units import parse_bytes


def _argv(text: str) -> list[str]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = None
    if isinstance(value, list) and value and all(isinstance(a, str) for a in value):
        return value
    raise argparse.ArgumentTypeError(
        f"expected a nonempty JSON array of strings: {text}"
    )


def _size(text: str) -> int:
    try:
        size = parse_bytes(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from err
    if size == 0:
        raise argparse.ArgumentTypeError("expected a size of at least 1 byte")
    return size


def _write(args: argparse.Namespace) -> dict[str, Any]:
    size, block = args.size, args.block
    buf = AlignedBuffer(block)
    if args.pattern == "seeded":
        buf.fill_seeded(0, 0)
    view = buf.view
    if args.unaligned:
        # A heap `bytes` payload starts 16-byte aligned and sometimes 512-aligned,
        # so the view starts one byte in, at an odd address.
        view = memoryview(b"\0" + bytes(buf.view))[1:]
    durability = Durability(args.durability)
    path = os.path.abspath(os.path.join(args.target, "storage_probe.bin"))
    clock = MonotonicClock()
    moved = 0
    t0 = clock.now_ns()
    fd = open_for(path, "w", IoMode(args.io_mode))
    for offset in range(0, size, block):
        moved += write_full(fd, view[: min(block, size - offset)])
    apply_durability(fd, durability, path)
    wall_ns = clock.now_ns() - t0
    if durability is Durability.NONE:
        close_named(fd, path)
    return {
        "path": path,
        "bytes": moved,
        "wall_ns": wall_ns,
        "throughput_bps": moved * 1e9 / wall_ns,
    }


def _cache(args: argparse.Namespace) -> dict[str, Any]:
    policy = CachePolicy(args.policy)
    hooked = policy is CachePolicy.COLD and args.drop_hook is not None
    if hooked:
        run_drop_hook(args.drop_hook)
    info = prepare(policy, args.files).cache
    if hooked:
        info = info.model_copy(update={"drop_method": "hook"})
    return info.model_dump()


def main(argv: Sequence[str] | None = None) -> int:
    parser = JsonArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(
        dest="command", required=True, parser_class=JsonArgumentParser
    )
    write = commands.add_parser("write", help="write and time DIR/storage_probe.bin")
    write.add_argument("--target", required=True, metavar="DIR")
    write.add_argument("--size", type=_size, required=True)
    write.add_argument("--block", type=_size, required=True)
    write.add_argument("--io-mode", choices=[m.value for m in IoMode], required=True)
    write.add_argument(
        "--durability", choices=[d.value for d in Durability], required=True
    )
    write.add_argument(
        "--pattern",
        choices=["zero", "seeded"],
        required=True,
        help="zero blocks, or one block of the seed 0 stream written repeatedly",
    )
    write.add_argument(
        "--unaligned",
        action="store_true",
        help="write from a buffer at an odd address in place of an aligned one",
    )
    write.set_defaults(run=_write)
    cache = commands.add_parser("cache", help="prepare the page cache for FILEs")
    cache.add_argument(
        "--policy", choices=[p.value for p in CachePolicy], required=True
    )
    cache.add_argument(
        "--drop-hook",
        type=_argv,
        metavar="JSON_ARGV",
        help="the cold drop hook as a JSON argv, such as '[\"sync\"]'",
    )
    cache.add_argument("files", nargs="+", metavar="FILE")
    cache.set_defaults(run=_cache)
    try:
        args = parser.parse_args(argv)
        doc = args.run(args)
    except PrismError as err:
        error = {"kind": err.kind.value, "message": err.message, "rank": err.rank}
        print(json.dumps({"error": {**error, "details": err.details}}))
        return err.kind.exit_code
    print(json.dumps(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
