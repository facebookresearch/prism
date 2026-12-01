# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""On each bed of `tools/testbeds.sh`, `prism env --target` reports the capabilities
of its filesystem: every one but those listed here supported, and modification
times stored to the nanosecond."""

import json
from pathlib import Path

import pytest

from prism_bench.cli import main

pytestmark = pytest.mark.integration

ONLY_ON_NFS = (None, None, "judged only on NFS")
NO_REFLINK = (False, "ENOTSUP", None)
TMPFS_DIRECT = (False, None, "tmpfs serves O_DIRECT from the page cache")
NOT_SUPPORTED = {
    "ext4": {"copy_offload": ONLY_ON_NFS, "reflink": NO_REFLINK},
    "xfs": {"copy_offload": ONLY_ON_NFS},
    "tmpfs": {
        "copy_offload": ONLY_ON_NFS,
        "reflink": NO_REFLINK,
        "direct_io": TMPFS_DIRECT,
    },
    "btrfs": {"copy_offload": ONLY_ON_NFS},
}


def test_bed_capabilities(
    beds: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    found = {}
    for fs, path in beds.items():
        assert main(["env", "--target", str(path), "--json"]) == 0
        caps = json.loads(capsys.readouterr().out)["target"]["capabilities"]
        not_supported = {
            cap: (f["supported"], f["errno"], f["note"])
            for cap, f in caps["facts"].items()
            if f["supported"] is not True
        }
        found[fs] = (not_supported, caps["mtime_granularity_ns"], caps["left"])

    assert found == {fs: (NOT_SUPPORTED[fs], 1, None) for fs in beds}
