#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Append generations of records to a held log, or follow the log with tail -F, and
# print when each generation was published or seen as JSON.
#
# Usage: tools/xcheck/tail_follow.sh writer FILE GENERATIONS POSTS POST_SIZE INTERVAL_S
#            [none|fdatasync|fsync]
#        tools/xcheck/tail_follow.sh reader FILE GENERATIONS POSTS POST_SIZE TIMEOUT_S
#            [SLEEP_S]
#        tools/xcheck/tail_follow.sh env FILE GENERATIONS POSTS POST_SIZE INTERVAL_S
#            TIMEOUT_S
#
# The writer holds FILE open with O_APPEND. Each generation g, from 0, is POSTS
# records `G<g, 6 digits>:P<post, 3 digits>:`, padded with `x` to POST_SIZE - 1 bytes,
# and a newline, each one printf. It then flushes the file, `none` by default,
# `fdatasync` by `sync --data FILE`, or `fsync` by `sync FILE`, logs g with the wall
# time in `published`, and sleeps INTERVAL_S. The reader runs `tail -F -n +1`, which
# polls every SLEEP_S seconds, 0.1 by default, where inotify cannot see the
# changes, until every generation has arrived or TIMEOUT_S has passed. `seen`
# lists each generation whose every post arrived, with the arrival time of its
# last post, `missed` counts the generations that are not
# in `seen`, and `torn` counts the lines that are not one whole record. A post that
# arrives again, or whose number is POSTS or more, counts nowhere. The reader waits
# for a missing FILE to appear until TIMEOUT_S. Role `env` lets one launch start
# both: the process whose rank, the first set of XCHECK_ID, PMI_RANK,
# OMPI_COMM_WORLD_RANK, and SLURM_PROCID, is 0 runs the writer with INTERVAL_S and
# no flush, and every other one the reader with TIMEOUT_S. Exits 2 on a usage
# error, and the writer exits 1 when FILE cannot be opened or written.
set -euo pipefail

usage() {
    echo "usage: tail_follow.sh writer FILE GENERATIONS POSTS POST_SIZE INTERVAL_S [none|fdatasync|fsync]" >&2
    echo "       tail_follow.sh reader FILE GENERATIONS POSTS POST_SIZE TIMEOUT_S [SLEEP_S]" >&2
    echo "       tail_follow.sh env FILE GENERATIONS POSTS POST_SIZE INTERVAL_S TIMEOUT_S" >&2
    exit 2
}

die() {
    echo "tail_follow.sh: $1" >&2
    exit 2
}

# range NAME VALUE MIN MAX: refuse VALUE unless it is a whole number in [MIN, MAX],
# with no leading zero, which bash arithmetic would read as octal.
range() {
    if ! [[ $2 =~ ^(0|[1-9][0-9]{0,8})$ ]] || (($2 < $3 || $2 > $4)); then
        die "$1 must be $3 to $4"
    fi
}

seconds() {
    [[ $2 =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "$1 must be a number of seconds"
}

if [[ ${1-} == env ]]; then
    (($# == 7)) || usage
    rank=${XCHECK_ID:-${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-}}}}
    [[ -n $rank ]] || die "ROLE env needs XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK, or SLURM_PROCID"
    if [[ $rank == 0 ]]; then
        set -- writer "$2" "$3" "$4" "$5" "$6"
    else
        set -- reader "$2" "$3" "$4" "$5" "$7"
    fi
fi
if (($# < 6 || $# > 7)) || [[ $1 != writer && $1 != reader ]]; then
    usage
fi
role=$1 file=$2 generations=$3 posts=$4 size=$5
range GENERATIONS "$generations" 1 999999
range POSTS "$posts" 1 999
range POST_SIZE "$size" 14 4096

if [[ $role == writer ]]; then
    interval=$6 flush=${7:-none}
    seconds INTERVAL_S "$interval"
    [[ $flush == none || $flush == fdatasync || $flush == fsync ]] || usage
    printf -v pad '%*s' $((size - 14)) ''
    pad=${pad// /x}
    exec 3>>"$file"
    published=
    for ((g = 0; g < generations; g++)); do
        for ((p = 0; p < posts; p++)); do
            printf 'G%06d:P%03d:%s\n' "$g" "$p" "$pad" >&3
        done
        case $flush in
            fdatasync) sync --data "$file" ;;
            fsync) sync "$file" ;;
        esac
        published+="${published:+, }[$g, ${EPOCHREALTIME/,/.}]"
        sleep "$interval"
    done
    printf '{"tool": "tail_follow.sh", "format": 1, "role": "writer", "published": [%s]}\n' "$published"
    exit
fi

timeout_s=$6 sleep_s=${7:-0.1}
seconds TIMEOUT_S "$timeout_s"
# timeout(1) reads a duration of 0 as no limit.
[[ $timeout_s =~ [1-9] ]] || die "TIMEOUT_S must be above 0"
seconds SLEEP_S "$sleep_s"
# tail -F prints the file from its start again after a truncation or a replacement,
# so a post counts only on its first arrival.
declare -A got
arrived=() last=() torn=0 complete=0
while IFS= read -r line; do
    t=${EPOCHREALTIME/,/.}
    if ((${#line} != size - 1)) || ! [[ $line =~ ^G([0-9]{6}):P([0-9]{3}):x*$ ]]; then
        torn=$((torn + 1))
        continue
    fi
    g=$((10#${BASH_REMATCH[1]})) p=$((10#${BASH_REMATCH[2]}))
    if ((p < posts)) && [[ -z ${got[$g:$p]-} ]]; then
        got[$g:$p]=1
        arrived[g]=$((${arrived[g]:-0} + 1))
        last[g]=$t
        if ((g < generations && arrived[g] == posts)); then
            complete=$((complete + 1))
            ((complete < generations)) || break
        fi
    fi
done < <(timeout "$timeout_s" tail -F -s "$sleep_s" -n +1 "$file")
# tail -F exits once its output pipe closes (coreutils 8.28 and later), so this
# wait reaps it before the document is printed.
wait "$!" || :
seen='' missed=0
for ((g = 0; g < generations; g++)); do
    if ((${arrived[g]:-0} == posts)); then
        seen+="${seen:+, }[$g, ${last[g]}]"
    else
        missed=$((missed + 1))
    fi
done
printf '{"tool": "tail_follow.sh", "format": 1, "role": "reader", "seen": [%s], "missed": %d, "torn": %d, "generations": %d}\n' \
    "$seen" "$missed" "$torn" "$generations"
