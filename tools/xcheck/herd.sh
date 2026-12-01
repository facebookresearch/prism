#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Start N copies of a command through GNU parallel or xargs -P, release them at one
# instant through a FIFO, and print the herd's makespan as JSON.
#
# Usage: tools/xcheck/herd.sh parallel|xargs N RUNDIR -- CMD [ARG...]
#
# RUNDIR is an empty directory on a node-local filesystem, so the herd's own files
# never touch the filesystem under test. When HERD_CWD_ROOT is set, it holds a
# directory per copy, named 0 to N-1, and copy i changes into HERD_CWD_ROOT/<i>.
# HERD_START_S, 60 by default, is how long the script waits for the copies to start.
# Each copy marks itself ready and blocks reading the FIFO RUNDIR/go, whose only
# writer this script holds. Once all N are ready, the script closes it, so every
# read ends at once and each copy runs CMD. CMD's stdout and stderr go through a
# pipe to cat, which discards them, as a harness reads a tool's output, since a tool
# such as grep stops early when its output is /dev/null. The JSON object holds
# `release_s`, the wall time of the release, `makespan_ns`, from the release to the
# last copy's end, `start_spread_ns`, from the first copy's start to the last's, and
# `jobs`, each copy's start, end, and exit status. Exits 2 on a usage error or a
# missing HERD_CWD_ROOT/<i>, 1 when fewer than N copies are ready within HERD_START_S
# seconds, then without running CMD, or when the launcher fails, and 1 after printing the JSON
# object when any copy exits nonzero.
set -euo pipefail

die() {
    echo "herd.sh: $2" >&2
    exit "$1"
}

if (($# < 5)) || [[ $4 != -- ]]; then
    echo "usage: herd.sh parallel|xargs N RUNDIR -- CMD [ARG...]" >&2
    exit 2
fi
launcher=$1 n=$2 rundir=$3
shift 4
[[ $launcher == parallel || $launcher == xargs ]] || die 2 "LAUNCHER must be parallel or xargs"
[[ $n =~ ^[1-9][0-9]{0,4}$ ]] || die 2 "N must be 1 to 99999"
start_s=${HERD_START_S-60}
[[ $start_s =~ ^[1-9][0-9]{0,3}$ ]] || die 2 "HERD_START_S must be 1 to 9999"
# Absolute, so a copy that changed into its own directory still finds it.
rundir=$(cd "$rundir" && pwd)
if [[ -n ${HERD_CWD_ROOT-} ]]; then
    for ((i = 0; i < n; i++)); do
        [[ -d $HERD_CWD_ROOT/$i ]] || die 2 "HERD_CWD_ROOT/$i is not a directory"
    done
fi

# Each copy opens no file to wait: it reads fd 4, the FIFO's read end it inherits,
# so a copy that starts after the release reads EOF at once instead of blocking.
# shellcheck disable=SC2016 # the job's variables expand in each copy's shell
job='d=$1 i=$2
shift 2
if [[ -n ${HERD_CWD_ROOT-} ]]; then
    cd "$HERD_CWD_ROOT/$i"
fi
: >"$d/ready.$i"
read -r _ <&4 || true
[[ -e $d/stop ]] && exit
s=${EPOCHREALTIME/,/.}
"$@" 2>&1 | cat >/dev/null
rc=${PIPESTATUS[0]}
e=${EPOCHREALTIME/,/.}
printf "%s %s %s %s\n" "$i" "$s" "$e" "$rc" >>"$d/times"'

mkfifo "$rundir/go"
# Opened read-write, the FIFO opens without waiting for a reader.
exec 3<>"$rundir/go"
exec 4<"$rundir/go"
if [[ $launcher == parallel ]]; then
    { seq 0 $((n - 1)) | parallel --will-cite -q -j "$n" bash -c "$job" _ "$rundir" {} "$@"; } 3>&- &
else
    { seq 0 $((n - 1)) | xargs -P "$n" -I{} bash -c "$job" _ "$rundir" {} "$@"; } 3>&- &
fi
pid=$!

shopt -s nullglob
deadline=$((${EPOCHREALTIME/[.,]/} + start_s * 1000000))
while ready=("$rundir"/ready.*) && ((${#ready[@]} < n)); do
    if ((${EPOCHREALTIME/[.,]/} > deadline)); then
        : >"$rundir/stop"
        exec 3>&- 4<&-
        wait "$pid" || true
        die 1 "only ${#ready[@]} of $n jobs started within $start_s s"
    fi
    sleep 0.001
done
release=${EPOCHREALTIME/,/.}
exec 3>&- 4<&-
wait "$pid" || die 1 "$launcher exited $?"

end=0 first=0 last=0 failed=0 jobs=
while read -r i s e rc; do
    s_us=${s/./} e_us=${e/./}
    ((e_us > end)) && end=$e_us
    ((first == 0 || s_us < first)) && first=$s_us
    ((s_us > last)) && last=$s_us
    ((rc == 0)) || failed=$((failed + 1))
    jobs+="${jobs:+, }{\"i\": $i, \"start_s\": $s, \"end_s\": $e, \"rc\": $rc}"
done < <(sort -n "$rundir/times")
printf '{"tool": "herd.sh", "format": 1, "launcher": "%s", "n": %d, "release_s": %s, "makespan_ns": %d, "start_spread_ns": %d, "failed": %d, "jobs": [%s]}\n' \
    "$launcher" "$n" "$release" $(((end - ${release/./}) * 1000)) $(((last - first) * 1000)) "$failed" "$jobs"
((failed == 0)) || die 1 "$failed of $n jobs exited nonzero"
