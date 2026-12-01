#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Increment a shared counter under flock(1), marking an owner slot while it holds
# the lock, so a lost update shows in the final count and an overlapping holder in
# the slot, the violations that PRISM's coord.lock check counts.
#
# Usage: tools/xcheck/flock_count.sh inc DIR OPS [--mode lock|early]
#
# DIR/counter holds one decimal line and DIR/owner, the owner slot, is empty when
# no one holds the lock. Each of OPS increments takes the lock, reads the slot and
# counts an overlap when it holds a value, writes its PID there, reads and rewrites
# the counter, empties the slot, and releases. Under `--mode lock`, the default,
# the lock is flock(2) LOCK_EX on DIR/counter.lock, taken by flock(1) on the
# shell's fd 9, so the lock is the shell's and outlives the flock process. `--mode
# early`, the control, empties the slot and releases before it rewrites the
# counter, so concurrent writers lose updates that no holder sees overlap. Prints
# one JSON object with `overlaps`, the increments that found the slot holding a
# value, and `elapsed_ns`, the time of the increments. Exits 2 on a usage error and
# 1 when a file cannot be opened or written, such as a missing DIR/owner.
set -euo pipefail

usage() {
    echo "usage: flock_count.sh inc DIR OPS [--mode lock|early]" >&2
    exit 2
}

if (($# != 3 && $# != 5)) || [[ $1 != inc ]]; then
    usage
fi
dir=$2 ops=$3 mode=lock
if (($# == 5)); then
    [[ $4 == --mode && ($5 == lock || $5 == early) ]] || usage
    mode=$5
fi
if ! [[ $ops =~ ^[1-9][0-9]{0,8}$ ]]; then
    echo "flock_count.sh: OPS must be 1 to 999999999" >&2
    exit 2
fi

exec 9>>"$dir/counter.lock"
overlaps=0
t0=${EPOCHREALTIME/[.,]/}
for ((j = 0; j < ops; j++)); do
    flock 9
    { read -r owner || true; } <"$dir/owner"
    if [[ -n $owner ]]; then overlaps=$((overlaps + 1)); fi
    printf '%d\n' $$ >"$dir/owner"
    # A write outside the lock lets another writer read the file between its
    # truncate and write, find it empty, and count from 0, which is a lost update.
    { read -r n || true; } <"$dir/counter"
    if [[ $mode == early ]]; then
        : >"$dir/owner"
        flock -u 9
        printf '%d\n' $((n + 1)) >"$dir/counter"
    else
        printf '%d\n' $((n + 1)) >"$dir/counter"
        : >"$dir/owner"
        flock -u 9
    fi
done
t1=${EPOCHREALTIME/[.,]/}
printf '{"tool": "flock_count.sh", "format": 1, "ops": %d, "mode": "%s", "overlaps": %d, "elapsed_ns": %d}\n' \
    "$ops" "$mode" "$overlaps" $(((t1 - t0) * 1000))
