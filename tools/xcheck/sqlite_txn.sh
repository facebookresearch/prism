#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Run a stream of sqlite3 CLI transactions with the statements that swarm.sqlite
# commits and print the time per transaction as JSON.
#
# Usage: tools/xcheck/sqlite_txn.sh txns DB COUNT ROW_SIZE wal|delete full|normal
#            [--writer ID|env] [--readers N]
#
# DB, when it does not exist, gets the tables of swarm.sqlite. One sqlite3 process
# then sets busy_timeout 30000 and the journal mode and synchronous level given, and
# commits COUNT transactions, each `BEGIN IMMEDIATE`, the counter increment, the
# insert of row (ID, i, ROW_SIZE random bytes), and `COMMIT`. `baseline_ns` is the
# time of a sqlite3 process that only sets the pragmas, run after an untimed one that
# sets the journal mode, and `per_txn_ns` is `(wall_ns - baseline_ns) / COUNT`.
# `--writer` sets ID, 0 by default, and `--writer env` takes it from the first set
# of XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK, and SLURM_PROCID. `--readers N`
# runs N sqlite3 processes on DB beside the baseline and the transactions, each
# running back to back a read transaction of the counter and the newest row. A
# reader's failed transaction, such as `database is locked`, is ignored.
# The SQL is written to files under ${TMPDIR:-/tmp} before any timing. Exits 2 on a
# usage error and 1 when sqlite3 fails, naming DB and sqlite3's last error line.
set -euo pipefail

usage() {
    echo "usage: sqlite_txn.sh txns DB COUNT ROW_SIZE wal|delete full|normal [--writer ID|env] [--readers N]" >&2
    exit 2
}

die() {
    echo "sqlite_txn.sh: $2" >&2
    exit "$1"
}

if (($# < 6)) || [[ $1 != txns ]]; then
    usage
fi
db=$2 count=$3 row_size=$4 journal=$5 sync=$6
shift 6
[[ $count =~ ^[1-9][0-9]{0,8}$ ]] || die 2 "COUNT must be 1 to 999999999"
[[ $row_size =~ ^[1-9][0-9]{0,8}$ ]] || die 2 "ROW_SIZE must be 1 to 999999999"
[[ $journal == wal || $journal == delete ]] || die 2 "JOURNAL must be wal or delete"
[[ $sync == full || $sync == normal ]] || die 2 "SYNC must be full or normal"
writer=0 readers=0
while (($#)); do
    case $1 in
        --writer) (($# >= 2)) || usage; writer=$2; shift ;;
        --readers) (($# >= 2)) || usage; readers=$2; shift ;;
        *) usage ;;
    esac
    shift
done
if [[ $writer == env ]]; then
    writer=${XCHECK_ID:-${PMI_RANK:-${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-}}}}
    [[ -n $writer ]] || die 2 "ID env needs XCHECK_ID, PMI_RANK, OMPI_COMM_WORLD_RANK, or SLURM_PROCID"
fi
[[ $writer =~ ^(0|[1-9][0-9]{0,8})$ ]] || die 2 "ID must be 0 to 999999999"
[[ $readers =~ ^(0|[1-9][0-9]?)$ ]] || die 2 "N must be 0 to 99"

# sqlite: run sqlite3 on DB with the SQL on stdin, its output discarded.
sqlite() {
    local err
    if ! err=$(sqlite3 -bail "$db" 2>&1 >/dev/null); then
        die 1 "sqlite3 on $db failed: ${err##*$'\n'}"
    fi
}

if [[ ! -e $db ]]; then
    sqlite <<'EOF'
CREATE TABLE counter(id INTEGER PRIMARY KEY, n INTEGER);
INSERT INTO counter VALUES (0, 0);
CREATE TABLE rows(rank INTEGER, i INTEGER, body BLOB);
EOF
fi
pragmas=$(mktemp)
sql=$(mktemp)
# The readers run until the script exits.
trap 'rm -f "$pragmas" "$sql"; kill $(jobs -p) 2>/dev/null || :' EXIT
printf 'PRAGMA busy_timeout = 30000;\nPRAGMA journal_mode = %s;\nPRAGMA synchronous = %s;\n' \
    "$journal" "$sync" >"$pragmas"
{
    cat "$pragmas"
    for ((i = 0; i < count; i++)); do
        printf 'BEGIN IMMEDIATE;\nUPDATE counter SET n = n + 1 WHERE id = 0;\n'
        printf 'INSERT INTO rows VALUES (%d, %d, randomblob(%d));\nCOMMIT;\n' "$writer" "$i" "$row_size"
    done
} >"$sql"

# run FILE: feed FILE to sqlite3 on DB and set `took` to its wall time in µs.
run() {
    local t0
    t0=${EPOCHREALTIME/[.,]/}
    sqlite <"$1"
    took=$((${EPOCHREALTIME/[.,]/} - t0))
}

# The first sqlite3 process may convert DB's journal, a write the transactions do
# not repeat, so it stays out of the baseline.
run "$pragmas"
read_sql='BEGIN; SELECT CAST(n AS INTEGER) FROM counter WHERE id = 0; SELECT rank, i, body FROM rows ORDER BY rowid DESC LIMIT 1; COMMIT;'
for ((r = 0; r < readers; r++)); do
    sqlite3 "$db" < <(yes "$read_sql") >/dev/null 2>&1 &
done
run "$pragmas"
baseline=$took
run "$sql"
printf '{"tool": "sqlite_txn.sh", "format": 1, "writer": %d, "txns": %d, "wall_ns": %d, "baseline_ns": %d, "per_txn_ns": %d}\n' \
    "$writer" "$count" $((took * 1000)) $((baseline * 1000)) $(((took - baseline) * 1000 / count))
