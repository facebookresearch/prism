#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Change a file in a directory on a fixed schedule, or poll for each change by stat or
# by the directory's mtime, and print how many polls missed it as JSON.
#
# Usage: tools/xcheck/visibility_poll.sh DIR ROUNDS EVENT PATTERN START GAP_S TIMEOUT_S
#
# The process whose rank, the first set of XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK,
# and SLURM_PROCID, is 0 makes the changes and every other one polls, so one launch
# starts both, on one host or on two. Round k, from 0, changes DIR at START + k *
# GAP_S, START in seconds since the epoch. EVENT `create` creates DIR/n<k>,
# `nested_create` creates DIR/sub/n<k>, `delete` removes DIR/d<k>, and `touch` sets
# the mtime of DIR/m to 1000000001 + k s. Before the first round the changer makes
# DIR/sub, every d<k>, or m with the mtime 1000000000 s, as EVENT needs.
#
# A poller primes its client 0.5 s before each change with one look, as below, and
# starts trying 0.5 s after it, so the hosts' clocks must agree within 0.5 s. It tries
# back to back, each try with bash builtins only, until one sees the change or
# TIMEOUT_S has passed since its first try. Under PATTERN `stat` a try stats the
# round's file by path, and under `touch` compares the mtime of DIR/m with a reference
# file in TMPDIR that holds the mtime of the round before. PATTERN `dirmtime` needs
# EVENT `nested_create`: a try compares the mtime of DIR with the one it held at the
# priming, and stats the file only when DIR is newer, as a monitor that rescans a
# directory when its mtime changes does. `first_try_stale` counts the rounds whose
# first try missed the change, and `missed` those that no try saw. Each process's
# `late` counts the rounds it began after its due time, the changer's changes that
# ended after the poller's first try and the poller's primings after the change.
# GAP_S must exceed TIMEOUT_S by more than 1 s, so a round ends before the next one
# primes. Exits 2 on a usage error, and the changer exits 1 when it cannot change DIR.
set -euo pipefail

usage() {
    echo "usage: visibility_poll.sh DIR ROUNDS EVENT PATTERN START GAP_S TIMEOUT_S" >&2
    exit 2
}

die() {
    echo "visibility_poll.sh: $1" >&2
    exit 2
}

# usec NAME VALUE: set REPLY to VALUE, a decimal number of seconds with at most 6
# decimals and no leading zero, in microseconds.
usec() {
    if ! [[ $2 =~ ^(0|[1-9][0-9]{0,9})(\.([0-9]{1,6}))?$ ]]; then
        die "$1 must be a number of seconds"
    fi
    local frac=${BASH_REMATCH[3]}000000
    REPLY=$((BASH_REMATCH[1] * 1000000 + 10#${frac:0:6}))
}

(($# == 7)) || usage
dir=$1 rounds=$2 event=$3 pattern=$4
[[ $rounds =~ ^[1-9][0-9]{0,5}$ ]] || die "ROUNDS must be 1 to 999999"
[[ $event =~ ^(create|nested_create|delete|touch)$ ]] || usage
[[ $pattern =~ ^(stat|dirmtime)$ ]] || usage
if [[ $pattern == dirmtime && $event != nested_create ]]; then
    die "PATTERN dirmtime needs EVENT nested_create"
fi
usec START "$5"
start=$REPLY
usec GAP_S "$6"
gap=$REPLY
usec TIMEOUT_S "$7"
timeout=$REPLY
((timeout > 0)) || die "TIMEOUT_S must be above 0"
((gap > timeout + 1000000)) || die "GAP_S must exceed TIMEOUT_S by more than 1 s"
rank=${XCHECK_ID:-${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-}}}}
[[ -n $rank ]] || die "needs XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK, or SLURM_PROCID"

lead=500000
# A read of a pipe that nothing writes waits out its timeout without a fork.
exec {idle}<> <(:)

# wait_until US: return once the clock reads US microseconds since the epoch.
wait_until() {
    local left=$(($1 - ${EPOCHREALTIME/[.,]/}))
    if ((left > 0)); then
        printf -v left '%d.%06d' $((left / 1000000)) $((left % 1000000))
        read -rt "$left" -u "$idle" _ || :
    fi
}

late=0
if [[ $rank == 0 ]]; then
    set -C
    case $event in
        nested_create) mkdir "$dir/sub" ;;
        delete) for ((k = 0; k < rounds; k++)); do : >"$dir/d$k"; done ;;
        touch) : >"$dir/m" && touch -d @1000000000 "$dir/m" ;;
    esac
    for ((k = 0; k < rounds; k++)); do
        wait_until $((start + k * gap))
        case $event in
            create) : >"$dir/n$k" ;;
            nested_create) : >"$dir/sub/n$k" ;;
            delete) rm "$dir/d$k" ;;
            touch) touch -d "@$((1000000001 + k))" "$dir/m" ;;
        esac
        ((${EPOCHREALTIME/[.,]/} <= start + k * gap + lead)) || late=$((late + 1))
    done
    printf '{"tool": "visibility_poll.sh", "format": 1, "role": "changer", "rounds": %d, "late": %d}\n' \
        "$rounds" "$late"
    exit
fi

ref=$(mktemp)
trap 'rm -f "$ref"' EXIT

# look K: whether one try sees the change of round K.
look() {
    case $pattern:$event in
        stat:create) [[ -e $dir/n$1 ]] ;;
        stat:nested_create) [[ -e $dir/sub/n$1 ]] ;;
        stat:delete) [[ ! -e $dir/d$1 ]] ;;
        stat:touch) [[ $dir/m -nt $ref ]] ;;
        dirmtime:nested_create) [[ $dir -nt $ref && -e $dir/sub/n$1 ]] ;;
    esac
}

stale=0 missed=0
for ((k = 0; k < rounds; k++)); do
    due=$((start + k * gap))
    wait_until $((due - lead))
    ((${EPOCHREALTIME/[.,]/} < due)) || late=$((late + 1))
    case $pattern:$event in
        stat:touch) touch -d "@$((1000000000 + k))" "$ref" ;;
        dirmtime:*) touch -r "$dir" "$ref" ;;
    esac
    look "$k" || :
    wait_until $((due + lead))
    first=${EPOCHREALTIME/[.,]/}
    look "$k" && continue
    stale=$((stale + 1))
    until look "$k"; do
        if ((${EPOCHREALTIME/[.,]/} >= first + timeout)); then
            missed=$((missed + 1))
            break
        fi
    done
done
printf '{"tool": "visibility_poll.sh", "format": 1, "role": "poller", "event": "%s", "pattern": "%s", "rounds": %d, "first_try_stale": %d, "missed": %d, "late": %d}\n' \
    "$event" "$pattern" "$rounds" "$stale" "$missed" "$late"
