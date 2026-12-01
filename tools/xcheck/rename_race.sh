#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# The bash variant of rename_race.c, with modes that print the facts of a
# directory's mount and count its .nfs names.
#
# Usage:
#   tools/xcheck/rename_race.sh writer DIR [SECONDS] [INTERVAL_S] [rename|gap] [RENAMES]
#   tools/xcheck/rename_race.sh reader DIR [LOOKUPS] [stat|read]
#   tools/xcheck/rename_race.sh facts DIR
#   tools/xcheck/rename_race.sh silly DIR [SECONDS] [PERIOD_S] [SAMPLES]
#
# The writer writes a header line `v<pid>-<n>` and padding to DIR/.f0.tmp.<pid> and
# moves it over DIR/f0 with coreutils `mv -T` until it has made RENAMES moves or
# SECONDS (60) have passed since its loop began. RENAMES defaults to no limit and
# accepts whole numbers from 1 to 999999999 without a leading zero. A failed move
# counts toward RENAMES, and the first move to a missing DIR/f0 does not. The
# writer sleeps INTERVAL_S (0) after each loop move. Under gap it removes DIR/f0
# and waits 1 ms before each loop move.
# n is 0 for the version it first moves there when DIR/f0 is missing, and
# counts from 1 in its loop. A reader makes LOOKUPS (3000000) lookups of DIR/f0 with
# bash builtins only, by `[[ -e ]]` (stat), whose misses count as `stat absent`
# since bash hides the errno, or by a `read` of the header line (read). A failed
# call counts by bash's error text as `<call> ENOENT`, `<call> ESTALE`, or `<call>
# other`, where the call is the writer's `rename`, or `unlink` for its rm under gap,
# and for a reader `read` when the open worked and read(2) failed, and `open`
# otherwise. A read of anything but a whole header line is torn, and one whose n is
# below the highest read so far is older. A stat reader sees neither, so its `torn`
# and `older` are null. As with rename_race.c, give each run an empty DIR and start
# readers once DIR/f0 exists. Each prints one JSON line with the `tool`, `format`,
# `role`, `errors`, and `elapsed_ns` of rename_race.c's documents, the writer also
# `mode` and `renames`, and a reader `syscall`, `lookups`, `ok`, `torn`, and
# `older`, but none of `label`, `dir_fs`, `size`, `hold`, `interval_us`, or
# `first`. elapsed_ns is the loop's time on the wall clock to the microsecond, read
# from $EPOCHREALTIME of bash 5, so the reader loop forks nothing to read a clock.
#
# facts prints the kernel release, the type and mount options of DIR's mount from
# /proc/self/mountinfo, the Lustre version, the version and srcversion of the nfs,
# nfsv4, and lustre modules, the lock count and LRU size of each Lustre lock
# namespace of DIR's filesystem, and the LOOKUP, GETATTR, RENAME, OPEN, and CLOSE
# counts of DIR's NFS mount from /proc/self/mountstats. A value the host lacks is
# null, and so are the lock counts off Lustre and the op counts off NFS. It prints
# no host name or mount source. silly counts the .nfs* names in DIR, which an NFS
# client makes when it renames over a file it holds open (the Linux NFS FAQ, "silly
# rename"), every PERIOD_S (0.1) until it takes SAMPLES samples or reaches SECONDS
# (60). Bash counts whole wall-clock seconds, so the run can end up to 1 s
# before SECONDS have passed. SAMPLES defaults to no limit and accepts whole
# numbers from 1 to 999999999 without a leading zero. silly prints how many samples
# held any and the most one held. Exits 2 on a usage error.
set -euo pipefail
shopt -s nullglob
# bash and mv print the error texts that errors_json matches only in this locale.
export LC_ALL=C
# Tests point RENAME_RACE_ROOT at a tree that stands in for / in facts.
root=${RENAME_RACE_ROOT:-}

usage() {
    echo "usage: rename_race.sh writer|reader|facts|silly DIR [ARGS]" >&2
    exit 2
}

int() {
    [[ $1 =~ ^[0-9]+$ ]] || usage
}

decimal() {
    [[ $1 =~ ^[0-9]+(\.[0-9]+)?$ ]] || usage
}

# Print the error lines of the log file $2 as JSON counts keyed "<call> <ERRNAME>",
# where the call is read for a line of the read builtin's failed read(2), unlink for
# a line of rm, and $1 for any other line.
errors_json() {
    local -A counts=()
    local line call err key out=""
    while IFS= read -r line; do
        call=$1
        if [[ $line == *"read error:"* ]]; then call="read"; fi
        if [[ $line == "rm: "* ]]; then call="unlink"; fi
        case $line in
        *"No such file or directory") err=ENOENT ;;
        *"Stale file handle") err=ESTALE ;;
        *) err=other ;;
        esac
        counts["$call $err"]=$((${counts["$call $err"]:-0} + 1))
    done <"$2"
    for key in "${!counts[@]}"; do out+=", \"$key\": ${counts[$key]}"; done
    echo "{${out#, }}"
}

writer() {
    local dir=$1 seconds=${2:-60} interval=${3:-0} mode=${4:-rename} limit=${5-0}
    local n=0 renames=0 pad start
    int "$seconds"
    decimal "$interval"
    [[ $mode == rename || $mode == gap ]] || usage
    [[ $# -lt 5 || $limit =~ ^[1-9][0-9]{0,8}$ ]] || usage
    local f=$dir/f0 tmp=$dir/.f0.tmp.$$
    log=$(mktemp)
    trap 'rm -f "$log"' EXIT
    pad=$(printf '%4000s' '')
    if [[ ! -e $f ]]; then
        printf 'v%s-0\n%s' $$ "$pad" >"$tmp"
        mv -fT "$tmp" "$f"
    fi
    start=${EPOCHREALTIME/./}
    while (( (limit == 0 || n < limit) && ${EPOCHREALTIME/./} - start < seconds * 1000000 )); do
        n=$((n + 1))
        printf 'v%s-%s\n%s' $$ $n "$pad" >"$tmp"
        if [[ $mode == gap ]]; then
            rm -f "$f" 2>>"$log" || :
            sleep 0.001
        fi
        if mv -fT "$tmp" "$f" 2>>"$log"; then renames=$((renames + 1)); fi
        if [[ $interval != 0 ]]; then sleep "$interval"; fi
    done
    local elapsed=$(((${EPOCHREALTIME/./} - start) * 1000))
    printf '{"tool": "rename_race.sh", "format": 1, "role": "writer", "mode": "%s", "renames": %d, "errors": %s, "elapsed_ns": %d}\n' \
        "$mode" $renames "$(errors_json rename "$log")" "$elapsed"
}

reader() {
    local dir=$1 lookups=${2:-3000000} syscall=${3:-stat} i ok=0 failed=0 torn=0 older=0 top=-1 line start
    int "$lookups"
    local f=$dir/f0
    if [[ $syscall == stat ]]; then
        start=${EPOCHREALTIME/./}
        for ((i = 0; i < lookups; i++)); do
            if [[ -e $f ]]; then ok=$((ok + 1)); fi
        done
        local elapsed=$(((${EPOCHREALTIME/./} - start) * 1000)) errors="{}"
        if ((ok < lookups)); then errors="{\"stat absent\": $((lookups - ok))}"; fi
        printf '{"tool": "rename_race.sh", "format": 1, "role": "reader", "syscall": "stat", "lookups": %d, "ok": %d, "torn": null, "older": null, "errors": %s, "elapsed_ns": %d}\n' \
            "$lookups" $ok "$errors" "$elapsed"
        return
    fi
    [[ $syscall == read ]] || usage
    log=$(mktemp)
    trap 'rm -f "$log"' EXIT
    exec 3>"$log"
    start=${EPOCHREALTIME/./}
    for ((i = 0; i < lookups; i++)); do
        if { IFS= read -r line <"$f"; } 2>&3; then
            if [[ ! $line =~ ^v[0-9]+-([0-9]+)$ ]]; then
                torn=$((torn + 1))
            elif ((BASH_REMATCH[1] < top)); then
                older=$((older + 1))
            else
                top=${BASH_REMATCH[1]}
                ok=$((ok + 1))
            fi
        else
            failed=$((failed + 1))
        fi
    done
    local elapsed=$(((${EPOCHREALTIME/./} - start) * 1000))
    exec 3>&-
    # A failed open or read(2) writes one line to the log, and a read that meets the
    # end of the file before a newline writes none.
    local opens
    mapfile -t opens <"$log"
    torn=$((torn + failed - ${#opens[@]}))
    printf '{"tool": "rename_race.sh", "format": 1, "role": "reader", "syscall": "read", "lookups": %d, "ok": %d, "torn": %d, "older": %d, "errors": %s, "elapsed_ns": %d}\n' \
        "$lookups" $ok $torn $older "$(errors_json open "$log")" "$elapsed"
}

json_text() {
    local s=${1//\\/\\\\}
    printf '"%s"' "${s//\"/\\\"}"
}

# Print the first line of the file $1 as JSON text, or null when it cannot be read.
text() {
    local v
    if read -r v 2>/dev/null <"$1"; then json_text "$v"; else echo null; fi
}

count() {
    local v
    if read -r v 2>/dev/null <"$1"; then echo "$v"; else echo null; fi
}

facts() {
    local dir mp="" escaped="" fstype="" source="" opts="" f i m
    dir=$(cd "$1" && pwd -P)
    # A mountinfo line is: id, parent, device, root, mount point, mount options,
    # optional fields up to "-", type, source, superblock options (proc(5)). Of two
    # mounts on one point the later hides the earlier. mountinfo and mountstats
    # write a space, tab, newline, or backslash in a mount point as \ooo in octal.
    while read -r -a f; do
        printf -v m '%b' "${f[4]}"
        if [[ $dir == "$m" || $dir == "$m"/* || $m == / ]] && ((${#m} >= ${#mp})); then
            for ((i = 6; i < ${#f[@]}; i++)); do [[ ${f[i]} == - ]] && break; done
            mp=$m escaped=${f[4]} fstype=${f[i + 1]} source=${f[i + 2]} opts=${f[5]},${f[i + 3]}
        fi
    done <"$root/proc/self/mountinfo"

    local modules="" sep=""
    for m in nfs nfsv4 lustre; do
        modules+="$sep\"$m\": {\"version\": $(text "$root/sys/module/$m/version"), \"srcversion\": $(text "$root/sys/module/$m/srcversion")}"
        sep=", "
    done

    local ldlm=null ns fsname
    if [[ $fstype == lustre ]]; then
        # A Lustre source is <nids>:/<fsname>[/<subdir>], and its lock namespaces
        # are named <fsname>-<target>-<type>-<id> (lustre/ldlm/ldlm_resource.c).
        fsname=${source##*:/}
        fsname=${fsname%%/*}
        ldlm="{" sep=""
        for ns in "$root/sys/fs/lustre/ldlm/namespaces/$fsname"-*; do
            ldlm+="$sep\"${ns##*/}\": {\"lock_count\": $(count "$ns/lock_count"), \"lru_size\": $(count "$ns/lru_size")}"
            sep=", "
        done
        ldlm+="}"
    fi

    local nfs=null mine=0 ops=0 w
    if [[ $fstype == nfs || $fstype == nfs4 ]]; then
        # A mountstats block starts "device <source> mounted on <mount point> with
        # fstype <type>", and its per-op lines "<OP>: <count> ..." follow "per-op
        # statistics" (fs/proc_namespace.c, net/sunrpc/stats.c). Of two blocks on
        # one point the later is the mount that hides the earlier.
        nfs="{" sep=""
        while read -r -a w; do
            if [[ ${w[0]:-} == device ]]; then
                mine=0 ops=0
                if [[ ${w[4]} == "$escaped" ]]; then mine=1 nfs="{" sep=""; fi
            elif ((mine)) && [[ ${w[*]} == "per-op statistics" ]]; then
                ops=1
            elif ((ops)) && [[ ${w[0]:-} =~ ^(LOOKUP|GETATTR|RENAME|OPEN|CLOSE):$ ]]; then
                nfs+="$sep\"${w[0]%:}\": ${w[1]}"
                sep=", "
            fi
        done <"$root/proc/self/mountstats"
        nfs+="}"
    fi

    printf '{"tool": "rename_race.sh", "format": 1, "role": "facts", "kernel": %s, "fs_type": %s, "mount_options": %s, "lustre_version": %s, "modules": {%s}, "ldlm": %s, "nfs_ops": %s}\n' \
        "$(text "$root/proc/sys/kernel/osrelease")" "$(json_text "$fstype")" "$(json_text "$opts")" \
        "$(text "$root/sys/fs/lustre/version")" "$modules" "$ldlm" "$nfs"
}

silly() {
    local dir=$1 seconds=${2:-60} period=${3:-0.1} limit=${4-0} samples=0 with=0 most=0 names
    int "$seconds"
    decimal "$period"
    [[ $# -lt 4 || $limit =~ ^[1-9][0-9]{0,8}$ ]] || usage
    SECONDS=0
    while :; do
        names=("$dir"/.nfs*)
        samples=$((samples + 1))
        if ((${#names[@]} > 0)); then with=$((with + 1)); fi
        if ((${#names[@]} > most)); then most=${#names[@]}; fi
        ((SECONDS < seconds && (limit == 0 || samples < limit))) || break
        sleep "$period"
    done
    printf '{"tool": "rename_race.sh", "format": 1, "role": "silly", "samples": %d, "samples_with_silly": %d, "max_silly": %d}\n' \
        "$samples" "$with" "$most"
}

if (($# < 2)) || [[ ! -d $2 ]]; then usage; fi
case $1 in
writer | reader | facts | silly) "$@" ;;
*) usage ;;
esac
