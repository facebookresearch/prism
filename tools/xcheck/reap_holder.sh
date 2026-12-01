#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Remove copies of an attempt tree while this shell holds each copy's MANIFEST
# open, or after it closed it as a control, and print how many removals failed as
# JSON.
#
# Usage: tools/xcheck/reap_holder.sh SRC DIR COPIES [--mode hold|release]
#
# For each i below COPIES, copies the tree SRC to DIR/a<i> with `cp -R`, opens
# DIR/a<i>/MANIFEST on fd 3, removes DIR/a<i> with `rm -rf`, and closes fd 3.
# `--mode release` closes fd 3 before the removal. An NFS client renames a file
# that it removes while it holds it open to `.nfs<id>` instead (nfs(5)), so the
# removal of its directory fails with ENOTEMPTY and `rm` exits 1. `failed` counts
# the removals whose `rm` exited nonzero. Exits 2 on a usage error and 1 when a
# copy or an open fails.
set -euo pipefail

usage() {
    echo "usage: reap_holder.sh SRC DIR COPIES [--mode hold|release]" >&2
    exit 2
}

if (($# != 3 && $# != 5)); then
    usage
fi
src=$1 dir=$2 copies=$3 mode=hold
if (($# == 5)); then
    [[ $4 == --mode && ($5 == hold || $5 == release) ]] || usage
    mode=$5
fi
if ! [[ $copies =~ ^[1-9][0-9]{0,5}$ ]]; then
    echo "reap_holder.sh: COPIES must be 1 to 999999" >&2
    exit 2
fi

failed=0
for ((i = 0; i < copies; i++)); do
    attempt=$dir/a$i
    cp -R "$src" "$attempt"
    exec 3<"$attempt/MANIFEST"
    if [[ $mode == release ]]; then exec 3<&-; fi
    rm -rf "$attempt" || failed=$((failed + 1))
    exec 3<&-
done
printf '{"tool": "reap_holder.sh", "format": 1, "mode": "%s", "removes": %d, "failed": %d}\n' \
    "$mode" "$copies" "$failed"
