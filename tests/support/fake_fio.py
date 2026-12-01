# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A stand-in for `fio` that stamps its bandwidth log and json+ `timestamp_ms` on a
timeline the test sets instead of the host clock, so its start lags are exact. IO
starts 100 ms per rank plus `FAKE_FIO_RAMP_MS` after `FAKE_FIO_T0_MS`, the wall time
the test reports as t0, and `timestamp_ms` lands 500 ms before `FAKE_FIO_EXIT_MS`,
the wall time the test reports at exit. Like fio 3.27, each clone logs one line per
whole second of IO, stamped as the second closes, and none for IO under 1 s. It
writes no line when `FAKE_FIO_LOG=0`. With `FAKE_FIO_CLONES=2` it adds a second
clone that starts 400 ms after the first and does 1,000 ms of IO. With
`FAKE_FIO_JOB_START=1` it reports each clone's `job_start` and its version as
fio 3.36 does, and otherwise as fio 3.27, or as `FAKE_FIO_VERSION` when set. With
`FAKE_FIO_IDLE_FIRST=1` the first clone moves no data in its first second, and its
log has no line for that second or for its last. With `FAKE_FIO_REPORT_MS` set, it
waits up to 5 s for SIGUSR1, exiting 1 without one, and then writes a status report as fio 3.27 does, which reads the
clock at that wall time, reports each clone's `job_runtime` as the ms from its start
to it, and has `timestamp_ms` 2 ms later. With
`FAKE_FIO_REPLAY` set to a directory, it copies that directory's `out.json` and
`bw_bw.<n>.log` files, a capture of real fio, instead. `--create_only` lays out a
file of 1 MiB for each of the job file's `numjobs` clones times its `nrfiles`
files, named by its `filename_format`, `$jobname.$jobnum.$filenum` by default,
and, as fio 3.27 does, lays out nothing when the job sets `create_on_open=1` for
that section or under `[global]`. As fio 3.27 does (filesetup.c, extend_file), it
writes no data for a section whose `rw` is `write` or `randwrite` without
`overwrite=1`: such a file has 0 bytes under `fallocate=none` or `keep`, and 1 MiB
of preallocated zeros under any other `fallocate`, fio's default `native`
included. It reads `readwrite` as `rw` and `nr_files` as `nrfiles`, the spelling
that comes last winning, as fio 3.41 does."""

import json
import os
import re
import shutil
import signal
import sys
from pathlib import Path

# The aliases of the options it reads, with the names fio gives them.
ALIASES = {"readwrite": "rw", "nr_files": "nrfiles"}


def fio_int(value: str) -> int:
    """Return `value` as fio reads a whole number, decimal or `0x` hex."""
    return int(value, 16) if value.lower().startswith("0x") else int(value)


def main(argv: list[str]) -> None:
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
    opts = dict(a[2:].partition("=")[::2] for a in argv if a.startswith("--"))
    if "version" in opts:
        default = (
            "fio-3.36" if os.environ.get("FAKE_FIO_JOB_START") == "1" else "fio-3.27"
        )
        print(os.environ.get("FAKE_FIO_VERSION", default))
        return
    if "create_only" in opts:
        section = opts["section"]
        blocks = re.split(
            r"^\[(.+)\]$", Path(argv[-1]).read_text(), flags=re.MULTILINE
        )[1:]
        options: dict[str, str] = {}
        for head, body in zip(blocks[::2], blocks[1::2], strict=True):
            if head in ("global", section):
                for key, value in re.findall(r"^(\w+)=(.*)$", body, re.MULTILINE):
                    options[ALIASES.get(key, key)] = value
        if options.get("create_on_open") == "1":
            return
        rw = options.get("rw", "read").partition(":")[0]
        data = b"x" * 2**20
        if rw in ("write", "randwrite") and options.get("overwrite") != "1":
            empty = options.get("fallocate") in ("none", "0", "keep")
            data = b"" if empty else bytes(2**20)
        fmt = options.get("filename_format", "$jobname.$jobnum.$filenum")
        nrfiles = options.get("nrfiles", "1")
        for j in range(fio_int(options.get("numjobs", "1"))):
            for f in range(fio_int(nrfiles)):
                name = fmt.replace("$jobname", section).replace("$jobnum", str(j))
                name = name.replace("$filenum", str(f))
                Path(opts["directory"], name).write_bytes(data)
        return
    replay = os.environ.get("FAKE_FIO_REPLAY")
    if replay is not None:
        shutil.copy(Path(replay, "out.json"), opts["output"])
        for log in Path(replay).glob("bw_bw.*.log"):
            shutil.copy(log, f"{opts['write_bw_log']}_{log.name.removeprefix('bw_')}")
        return
    rank = int(re.findall(r"/r(\d+)$", opts["directory"])[0])
    io_ms = int(os.environ.get("FAKE_FIO_IO_MS", "1000"))
    io_start_ms = (
        int(os.environ["FAKE_FIO_T0_MS"])
        + 100 * rank
        + int(os.environ.get("FAKE_FIO_RAMP_MS", "0"))
    )
    # (start offset, IO time) in ms for each clone.
    clones = [(0, io_ms), (400, 1000)][: int(os.environ.get("FAKE_FIO_CLONES", "1"))]
    idle_first = os.environ.get("FAKE_FIO_IDLE_FIRST") == "1"
    if os.environ.get("FAKE_FIO_LOG") != "0":
        for n, (start, ms) in enumerate(clones, 1):
            stamps = [io_start_ms + start + 1000 * k for k in range(1, 1 + ms // 1000)]
            if idle_first and n == 1:
                stamps = stamps[1:-1]
            Path(f"{opts['write_bw_log']}_bw.{n}.log").write_text(
                "".join(f"{s}, 1024, 1, 4096, 0\n" for s in stamps)
            )
    idle = {"io_bytes": 0, "total_ios": 0, "clat_ns": {"N": 0, "bins": {}}}
    clat = {"N": 1, "min": 1000, "max": 1000, "mean": 1000.0, "bins": {"1000": 1}}
    jobs = [
        {
            "jobname": opts["section"],
            "job_runtime": ms,
            **(
                {"job_start": io_start_ms + start}
                if os.environ.get("FAKE_FIO_JOB_START") == "1"
                else {}
            ),
            "read": idle,
            "write": {
                "io_bytes": 1024 * 1024 * (ms - 1000 * (idle_first and n == 0)) // 1000,
                "total_ios": 1,
                "clat_ns": clat,
            },
        }
        for n, (start, ms) in enumerate(clones)
    ]
    doc = {"timestamp_ms": int(os.environ["FAKE_FIO_EXIT_MS"]) - 500, "jobs": jobs}
    with open(opts["output"], "w") as out:
        report_ms = os.environ.get("FAKE_FIO_REPORT_MS")
        if report_ms is not None:
            # A run that sends no SIGUSR1 fails the test instead of hanging it.
            if signal.sigtimedwait({signal.SIGUSR1}, 5) is None:
                sys.exit("fake fio: no SIGUSR1 within 5 s")
            runtimes = [int(report_ms) - io_start_ms - start for start, _ in clones]
            report = {
                "timestamp_ms": int(report_ms) + 2,
                "jobs": [{**j, "job_runtime": ms} for j, ms in zip(jobs, runtimes)],
            }
            json.dump(report, out, indent=1)
        json.dump(doc, out)


if __name__ == "__main__":
    main(sys.argv[1:])
