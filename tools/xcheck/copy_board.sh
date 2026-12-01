#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Copy each generation of a board over the live board with cp, or reread the board
# whole until it holds the last generation, and print what the reads held as JSON.
#
# Usage: tools/xcheck/copy_board.sh BOARD GENERATIONS POSTS POST_SIZE CHANGE
#            INTERVAL_S TIMEOUT_S [READS]
#
# The process whose rank, the first set of XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK,
# and SLURM_PROCID, is 0 writes and every other one reads, so one launch starts
# both. Generation g holds POSTS records under CHANGE `same_size` and
# (GENERATIONS + 1 - g) * POSTS under `shrink`. Record p of generation g is
# `G<g, 6 digits>:P<p, 6 digits>:`, padded with `x` to POST_SIZE - 1 bytes, and a
# newline. The writer writes generation 0 to BOARD.tmp and renames it to BOARD.
# Then for each g from 1 to GENERATIONS it sleeps INTERVAL_S, writes g to
# BOARD.tmp, and copies it over BOARD with `cp --no-preserve=all`, which opens
# BOARD with O_TRUNC and writes it in place. A reader waits for BOARD to appear and
# reads it whole back to back with dd. It stops when a read holds generation
# GENERATIONS, when it has made READS reads, or when TIMEOUT_S has passed since
# the reader started. READS defaults to no limit and accepts whole numbers from 1
# to 999999999 without a leading zero. `reads` counts its reads, `torn`
# those that held no whole generation, `older` those that held a generation below
# one an earlier read held, and `timed_out` is 1 when no read held the last
# generation. Exits 2 on a usage error, and the writer exits nonzero when it
# cannot write BOARD.
set -euo pipefail

usage() {
    echo "usage: copy_board.sh BOARD GENERATIONS POSTS POST_SIZE CHANGE INTERVAL_S TIMEOUT_S [READS]" >&2
    exit 2
}

die() {
    echo "copy_board.sh: $1" >&2
    exit 2
}

# range NAME VALUE MIN MAX: refuse VALUE unless it is a whole number in [MIN, MAX],
# with no leading zero, which bash arithmetic would read as octal.
range() {
    if ! [[ $2 =~ ^(0|[1-9][0-9]{0,8})$ ]] || (($2 < $3 || $2 > $4)); then
        die "$1 must be $3 to $4"
    fi
}

(($# == 7 || $# == 8)) || usage
board=$1 generations=$2 posts=$3 size=$4 change=$5 interval=$6 timeout_s=$7 limit=${8-0}
range GENERATIONS "$generations" 1 9999
range POSTS "$posts" 1 99
range POST_SIZE "$size" 17 1048576
[[ $change == same_size || $change == shrink ]] || die "CHANGE must be same_size or shrink"
[[ $interval =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "INTERVAL_S must be a number of seconds"
range TIMEOUT_S "$timeout_s" 1 86400
if (($# == 8)); then range READS "$limit" 1 999999999; fi
rank=${XCHECK_ID:-${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-}}}}
[[ -n $rank ]] || die "needs XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK, or SLURM_PROCID"
printf -v pad '%*s' $((size - 17)) ''
pad=${pad// /x}

# count G: set n to the records of generation G.
count() {
    if [[ $change == same_size ]]; then
        n=$posts
    else
        n=$(((generations + 1 - $1) * posts))
    fi
}

# text G: set want to the bytes of generation G.
text() {
    count "$1"
    want=''
    for ((p = 0; p < n; p++)); do
        printf -v line 'G%06d:P%06d:%s\n' "$1" "$p" "$pad"
        want+=$line
    done
}

if [[ $rank == 0 ]]; then
    write() {
        count "$1"
        for ((p = 0; p < n; p++)); do
            printf 'G%06d:P%06d:%s\n' "$1" "$p" "$pad"
        done >"$board.tmp"
    }
    write 0
    mv "$board.tmp" "$board"
    for ((g = 1; g <= generations; g++)); do
        sleep "$interval"
        write "$g"
        cp --no-preserve=all "$board.tmp" "$board"
    done
    rm "$board.tmp"
    printf '{"tool": "copy_board.sh", "format": 1, "role": "writer", "generations": %d}\n' "$generations"
    exit
fi

deadline=$((${EPOCHREALTIME/[.,]/} + timeout_s * 1000000))
until [[ -e $board ]] || ((${EPOCHREALTIME/[.,]/} >= deadline)); do
    sleep 0.01
done
reads=0 torn=0 older=0 high=-1 timed_out=1
while (( (limit == 0 || reads < limit) && ${EPOCHREALTIME/[.,]/} < deadline )); do
    # One dd reads the board 1 MiB at a time until end of file, as PRISM's reader
    # does, so the board has as long to change under a read on both sides. $(...)
    # drops trailing newlines, so the dot keeps the board's last one.
    data=$(dd if="$board" bs=1M status=none && echo .)
    data=${data%.}
    reads=$((reads + 1))
    gen=-1
    if [[ $data =~ ^G([0-9]{6}): ]]; then
        g=$((10#${BASH_REMATCH[1]}))
        text "$g"
        if [[ $data == "$want" ]]; then gen=$g; fi
    fi
    if ((gen < 0)); then
        torn=$((torn + 1))
    elif ((gen < high)); then
        older=$((older + 1))
    else
        high=$gen
    fi
    if ((gen == generations)); then
        timed_out=0
        break
    fi
done
printf '{"tool": "copy_board.sh", "format": 1, "role": "reader", "reads": %d, "torn": %d, "older": %d, "timed_out": %d}\n' \
    "$reads" "$torn" "$older" "$timed_out"
