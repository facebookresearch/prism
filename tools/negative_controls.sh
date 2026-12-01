#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Run the negative controls of PRISM's POSIX checkers on real system calls. It builds
# tools/negative_controls/shim.c with cc into a temp dir, runs each row of ROWS at 4
# ranks under `prism launch` in a temp dir under DIR, once with the shim breaking the
# row's property and once without it, and prints a Markdown table.
#
# Usage: tools/negative_controls.sh [--only MODE[,MODE...]] DIR
#
# --only runs only the rows of the named modes.
#
# DIR must sit on a filesystem of the `local` mount class (ext4, xfs, btrfs, tmpfs, or
# zfs), which promises every property the shim breaks except inplace_atomic and
# visible_within_timeout. PYTHON names an interpreter with prism_bench installed,
# python3 by default. Each table cell gives a run's exit code and its record's checks as
# `<property> <violations> of <checked>`. tools/control_judge.py judges each row by its
# expect column. Under `fail`, a control works when its run with the shim exits 4 with
# kind verify_mismatch and violations of the row's property only, and its run without
# the shim exits 0 with no violation. Under `count:<minimum>:<ratio>`, for a property
# the mount does not promise, both runs exit 0 and violate no other property, and the
# run with the shim counts at least <minimum> violations of the row's property and at
# least <ratio> times the run without it, which with <ratio> 0 must count none. A count
# may end in +hazard:<block>.<field>:<minimum>:<ratio>, which asks the same of that
# hazard count summed over the record's phases. Under `mismatch:<word>`, with property
# `-`, a control works when its run with the shim exits 4 with kind verify_mismatch, a
# message that holds <word>, and no violation, and its run without the shim exits 0
# with none. The integration test tests/integration/test_negative_controls.py also
# asserts this for every row.
#
# A row with poll=stat needs the shim and PYTHON built against glibc 2.33 or later,
# since an older PYTHON calls __xstat64 for a stat, which the shim does not wrap.
# Elsewhere the tool skips the row and names it on stderr.
#
# It prints the table, then exits 0 when every control works and 1 when any does not,
# after naming each such row and why on stderr. It exits 2 on a usage error, and 77,
# the skip code of automake's test harness, when it cannot run here: not Linux, no cc,
# or LD_PRELOAD does not reach PYTHON.
set -euo pipefail

# coord.lock runs for 300 s by default, so its rows set fixed work of 200 ops per rank,
# enough to contend. The hide rows run 4 rounds of coord.visibility, each polling for
# 0.5 s, well within the 2 s for which the shim hides each new file. The swarm.eventlog
# rows append 200 records per writer in segments of 64 KiB, so each writer seals a few.
# tests/integration/test_negative_controls.py reads these rows and runs each one.
ROWS=(
    "lock fcntl_exclusion fail coord.lock --set duration_s=null --set ops_per_rank=200"
    "lock flock_exclusion fail coord.lock --set lock_kind=flock --set duration_s=null --set ops_per_rank=200"
    "append append_atomic fail coord.append"
    "rename rename_exclusive fail coord.claim"
    "rename atomic_replace fail coord.replace"
    "rename atomic_replace fail coord.replace --set lookup=stat --set duration_s=2 --set timeout_s=10"
    "rename atomic_replace fail coord.replace --set holder=writer_node"
    "rename atomic_replace fail agent.session --set share=tree --set duration_s=null --set iterations=50 --set num_files=20 --set total_bytes=64KiB --set search_files=4 --set edit_files=2 --set peer_reads=0"
    "link link_exclusive fail swarm.state --set style=link --set placement=same_node"
    "stale close_to_open fail coord.pingpong --set pairing=same_node"
    "estale no_estale fail coord.replace"
    "excl excl_create fail coord.lock --set lock_kind=excl_file --set duration_s=null --set ops_per_rank=200"
    "torn inplace_atomic count:100:2 swarm.board --set publish=rewrite --set check=digest --set placement=same_node --set post_size=1KiB"
    "hide visible_within_timeout count:8:2 coord.visibility --set pairing=same_node --set duration_s=null --set rounds=4 --set timeout_s=0.5"
    "hide visible_within_timeout count:8:2 coord.visibility --set pairing=same_node --set duration_s=null --set rounds=4 --set timeout_s=0.5 --set poll=scandir"
    "hide visible_within_timeout count:8:2 coord.visibility --set pairing=same_node --set duration_s=null --set rounds=4 --set timeout_s=0.5 --set poll=stat"
    "hole write_visible fail swarm.board --set publish=append --set writer_fd=held --set check=digest --set placement=same_node --set post_size=1KiB --set flushes=40"
    "drop - mismatch:missing swarm.eventlog --set placement=same_node --set duration_s=null --set records_per_writer=200 --set segment_bytes=64KiB --set consumers=1"
    "manifest_first - count:0:0+hazard:segments.dangling_lines:1:0 swarm.eventlog --set placement=same_node --set duration_s=null --set records_per_writer=200 --set segment_bytes=64KiB --set consumers=1 --set poll_interval_ms=10"
)

modes=()
for row in "${ROWS[@]}"; do
    [[ " ${modes[*]} " == *" ${row%% *} "* ]] || modes+=("${row%% *}")
done
only=("${modes[@]}")
if [[ ${1-} == --only && -n ${2-} ]]; then
    IFS=, read -ra only <<<"$2"
    shift 2
    for mode in "${only[@]}"; do
        if [[ " ${modes[*]} " != *" $mode "* ]]; then
            echo "negative_controls.sh: unknown mode $mode; modes are ${modes[*]}" >&2
            exit 2
        fi
    done
fi

if (($# != 1)) || [[ ! -d $1 ]]; then
    echo "usage: negative_controls.sh [--only MODE[,MODE...]] DIR" >&2
    exit 2
fi
dir=$(cd "$1" && pwd -P)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python=${PYTHON:-python3}

skip() {
    echo "negative_controls.sh: skipped, $1" >&2
    exit 77
}
[[ $(uname -s) == Linux ]] || skip "LD_PRELOAD needs Linux"
command -v cc >/dev/null || skip "no cc on PATH"

work=$(mktemp -d "$dir/prism-nc-XXXXXX")
build=$(mktemp -d)
trap 'rm -rf "$work" "$build"' EXIT
shim=$build/shim.so
cc -O2 -shared -fPIC -o "$shim" "$here/negative_controls/shim.c" -ldl
LD_PRELOAD=$shim "$python" -c \
    'import sys; sys.exit(sys.argv[1] not in open("/proc/self/maps").read())' "$shim" ||
    skip "LD_PRELOAD does not load the shim into $python"
# The shim hides a file from stat only when it and PYTHON were both built against glibc
# 2.33 or later, so a row with poll=stat runs only where a file just made is missing to
# PYTHON's os.stat under the shim's hide mode.
: >"$work/probe"
stat_hides=1
PRISM_NC_MODE=hide PRISM_NC_ROOT=$work LD_PRELOAD=$shim "$python" -c \
    'import os, sys; os.stat(sys.argv[1])' "$work/probe" 2>/dev/null && stat_hides=0

# Run the scenario args after $1 at 4 ranks in a new case dir, with the shim in mode $1
# unless it is -, write the exit code to the case dir's `code`, and print the case dir.
run() {
    local mode=$1 code=0 case
    shift
    case=$(mktemp -d "$work/case-XXXXXX")
    mkdir "$case/target"
    local -a env=()
    if [[ $mode != - ]]; then
        env=(LD_PRELOAD="$shim" PRISM_NC_MODE="$mode" PRISM_NC_ROOT="$case/target")
    fi
    env "${env[@]}" "$python" -m prism_bench launch --ranks 4 -- \
        "$python" -m prism_bench run "$@" --target "$case/target" --out "$case/out" \
        >"$case/log" 2>&1 || code=$?
    echo "$code" >"$case/code"
    echo "$case"
}

cases=()
for row in "${ROWS[@]}"; do
    read -r mode prop expect rest <<<"$row"
    [[ " ${only[*]} " == *" $mode "* ]] || continue
    if [[ " $rest " == *" poll=stat "* ]] && ((!stat_hides)); then
        echo "negative_controls.sh: skipped the $mode row with poll=stat, since the shim cannot hide files from stat in $python" >&2
        continue
    fi
    read -ra args <<<"$rest"
    cases+=("$mode" "$prop" "$expect" "$rest" "$(run "$mode" "${args[@]}")" "$(run - "${args[@]}")")
done
"$python" "$here/control_judge.py" "${cases[@]}"
