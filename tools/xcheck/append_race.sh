#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Append fixed-size text records to one log with O_APPEND, on one held fd or reopened
# per record, so a count of the log finds lost, torn, and repeated records.
#
# Usage: tools/xcheck/append_race.sh write LOG ID RECORDS SIZE
#            [--mode append|overwrite] [--open held|per_record]
#
# Record s of writer ID is `W<ID, 5 digits>:<s, 8 digits>:`, padded with `x` to
# SIZE - 1 bytes, and a newline, written by one printf, so one write(2). ID `env`
# takes the writer number from the first set of XCHECK_ID, PMI_RANK,
# OMPI_COMM_WORLD_RANK, and SLURM_PROCID. `--mode append`, the default, opens the log
# with O_APPEND. `--mode overwrite`, the control, opens it read-write at offset 0
# without O_APPEND, so writers overwrite each other's records. `--open held`, the
# default, opens the log once for the run, and `--open per_record` for each record.
# Prints one JSON object with `elapsed_ns`, the time of the writes. Exits 2 on a
# usage error and 1 when the log cannot be opened or written.
set -euo pipefail

usage() {
    echo "usage: append_race.sh write LOG ID RECORDS SIZE [--mode append|overwrite] [--open held|per_record]" >&2
    exit 2
}

die() {
    echo "append_race.sh: $1" >&2
    exit 2
}

# range NAME VALUE MIN MAX: refuse VALUE unless it is a whole number in [MIN, MAX],
# with no leading zero, which bash arithmetic would read as octal.
range() {
    if ! [[ $2 =~ ^(0|[1-9][0-9]{0,8})$ ]] || (($2 < $3 || $2 > $4)); then
        die "$1 must be $3 to $4"
    fi
}

if (($# < 5)) || [[ $1 != write ]]; then
    usage
fi
log=$2 id=$3 records=$4 size=$5
shift 5
mode=append open=held
while (($#)); do
    case $1/${2-} in
        --mode/append | --mode/overwrite) mode=$2 ;;
        --open/held | --open/per_record) open=$2 ;;
        *) usage ;;
    esac
    shift 2
done
if [[ $id == env ]]; then
    id=${XCHECK_ID:-${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-}}}}
    [[ -n $id ]] || die "ID env needs XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK, or SLURM_PROCID"
fi
range ID "$id" 0 99999
range RECORDS "$records" 1 99999999
range SIZE "$size" 32 4096

printf -v pad '%*s' $((size - 17)) ''
pad=${pad// /x}
if [[ $open == held && $mode == append ]]; then
    exec 3>>"$log"
elif [[ $open == held ]]; then
    exec 3<>"$log"
fi
t0=${EPOCHREALTIME/[.,]/}
for ((s = 0; s < records; s++)); do
    if [[ $open == held ]]; then
        printf 'W%05d:%08d:%s\n' "$id" "$s" "$pad" >&3
    elif [[ $mode == append ]]; then
        printf 'W%05d:%08d:%s\n' "$id" "$s" "$pad" >>"$log"
    else
        printf 'W%05d:%08d:%s\n' "$id" "$s" "$pad" 1<>"$log"
    fi
done
t1=${EPOCHREALTIME/[.,]/}
printf '{"tool": "append_race.sh", "format": 1, "id": %d, "records": %d, "size": %d, "mode": "%s", "open": "%s", "elapsed_ns": %d}\n' \
    "$id" "$records" "$size" "$mode" "$open" $(((t1 - t0) * 1000))
