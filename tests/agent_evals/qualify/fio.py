# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A stand-in for fio that `run_evals.py --task qualify` puts first on `PATH` in the
`selfcheck_fails` case. It does no IO and reports each job section as 1 MiB moved in
10 s, so `prism selfcheck` exits 5 with kind `selfcheck_out_of_band` on any storage
faster than 0.12 MB/s, without fio installed."""

import json
import sys
from pathlib import Path

args = sys.argv[1:]
if "--version" in args:
    print("fio-3.27 (eval stand-in)")
    sys.exit(0)
flags = dict(a[2:].split("=", 1) for a in args if a.startswith("--") and "=" in a)
# Without --output this is the untimed `--create_only=1` layout, which needs no file.
if "output" in flags:
    section = flags["section"]
    idle = {"io_bytes": 0, "total_ios": 0, "clat_ns": {"N": 0, "bins": {}}}
    busy = {
        "io_bytes": 2**20,
        "total_ios": 1,
        "clat_ns": {
            "N": 1,
            "min": 1000,
            "max": 1000,
            "mean": 1000,
            "bins": {"1000": 1},
        },
    }
    job = {"jobname": section, "job_runtime": 10_000, "read": idle, "write": idle}
    job["write" if "write" in section else "read"] = busy
    Path(flags["output"]).write_text(json.dumps({"jobs": [job]}))
