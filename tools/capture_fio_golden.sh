#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Rerun the fio json+ captures behind tests/golden/fio on the mount MOUNT and write
# write_2jobs.json, write_2jobs_grouped.json, and randrw_4k.json to OUT.
#
# Usage: tools/capture_fio_golden.sh MOUNT OUT
#
# The goldens pin fio 3.27, so it exits 1 when the fio on PATH is another version.
# It removes the files fio wrote under MOUNT before it exits.
set -euo pipefail

if (($# != 2)); then
    echo "usage: capture_fio_golden.sh MOUNT OUT" >&2
    exit 2
fi
mount=$1 out=$2
version=$(fio --version)
if [[ $version != fio-3.27 ]]; then
    echo "capture_fio_golden.sh: need fio-3.27, found $version" >&2
    exit 1
fi
work=$(mktemp -d "$mount/prism-golden-XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$out"
out=$(cd "$out" && pwd)

# fio runs inside the work dir with no --directory, so the captures name no host path.
capture() {
    local name=$1
    cat >"$work/$name.fio"
    (cd "$work" && fio --output-format=json+ --output="$out/$name.json" "$name.fio")
}

capture write_2jobs <<'EOF'
[w]
rw=write
bs=1M
size=64M
numjobs=2
direct=1
ioengine=psync
EOF

capture write_2jobs_grouped <<'EOF'
[w]
rw=write
bs=1M
size=64M
numjobs=2
direct=1
ioengine=psync
group_reporting=1
EOF

capture randrw_4k <<'EOF'
[rw]
rw=randrw
bs=4k
size=16M
numjobs=1
direct=1
ioengine=psync
EOF
