# swarm.sqlite: SQLite commit latency and lost updates

Experimental: the params, metrics, and record fields of `swarm.sqlite` may change in a later release. Every rank commits small SQLite transactions (add 1 to a counter, insert one row) to its own database, to one database per node, or to one database shared by every rank, timing each commit, then checks that every row and every increment landed exactly once.

The [benchmark page](../../src/prism_bench/scenarios/docs/swarm.sqlite.md) is the reference for running this benchmark.

## What it measures

How long one durable SQLite commit takes on the storage under test, lock waits and retries included, and whether SQLite's own file locking keeps a database shared by many clients consistent. Under `share=private` it is a latency benchmark of small synced writes to many independent databases; under `share=file` it is a correctness check of `fcntl` record locks across clients plus a contended-commit latency benchmark; under `share=host` every session of a node commits to one write-ahead-log database while optional reader processes read it.

**One op:** One committed transaction (`op_unit`), timed from a clock read before `BEGIN IMMEDIATE` (and before a reconnect, when the last op dropped the connection) to one after `COMMIT` returns, including every `database is locked` retry.

- One transaction is `BEGIN IMMEDIATE`; `UPDATE counter SET n = n + 1 WHERE id = 0`; `INSERT INTO rows VALUES (writer, i, body)`, where the writer is the rank at the defaults; `COMMIT`, on an autocommit connection with `busy_timeout`, `journal_mode`, and `synchronous` set by PRAGMA. On `database is locked` it rolls back and starts over inside the same op.
- The schema is a one-row `counter` table, a `rows(rank, i, body)` table with no key, so a doubled row stays visible to verify, and an `identity` table whose one row holds the database's own path, written in setup.
- Row bodies are `row_size` seeded random bytes per (seed, rank, i), all built in setup so the phase times only commits. Each rank holds `txns_per_rank * row_size` bytes of bodies, 200 x 256 B = 51,200 B at the defaults.
- SQLite does its own IO through its C library, so PRISM sees no system call of a commit: every op reports 0 bytes and GB/s says nothing for this benchmark. Python's `sqlite3` module runs SQLite inside the process that commits. At the defaults that is the rank process itself, with no thread or child process. With `sessions_per_rank` above 1 or `readers_per_rank` above 0 the rank forks that many processes during setup, each opening its own connection, and runs no transaction itself.
- Which system calls a commit makes is SQLite's choice, not PRISM code. Traced with strace at the defaults (`journal=wal`, `synchronous=full`, SQLite 3.36, one process): `BEGIN IMMEDIATE` takes `fcntl` locks on the database's `-shm` file (a read slot, then the WAL write lock); from op 2 on, `UPDATE` and `INSERT` make no system call, because SQLite keeps the pages in its own cache in the rank's memory (op 1 also reads them, below); `COMMIT` appends the changed pages to the `-wal` file as frames of a 24-byte header and a 4096-byte page, 2 frames for most commits, calls `fdatasync` on the `-wal` file, and releases the `fcntl` locks (inferred from the trace and SQLite's documented WAL behavior).
- Under `journal=wal` the first op of each rank does more. The `PRAGMA journal_mode = wal` of the connection setup opens converts the database through a short-lived `-journal` file, but SQLite opens the `-wal` and `-shm` files only at the first transaction, so the first timed op also creates both (`O_RDWR|O_CREAT`), maps the `-shm` file into memory, reads the database's pages from `r<rank>.sqlite` with `read` calls of 4096 B because SQLite reloads its cache when the WAL opens (setup wrote that file from the same node, so these reads may come from the node's page cache), writes the WAL header, and calls `fdatasync` on the `-wal` file and on the `db/` directory (inferred from the same trace).
- Under `journal=delete` (traced the same way) each commit takes `fcntl` locks on the database file itself, creates `<db>-journal`, writes the old pages there, calls `fdatasync` on the journal and on `db/`, writes the new pages into the database, calls `fdatasync` on it, and unlinks the journal (inferred).
- At the defaults the 200 commits of a rank append well under SQLite's default auto-checkpoint of 1000 WAL pages, so no commit of the phase copies pages back into the database file. Verify's read-only connection closes first and checkpoints nothing. The connection's close in teardown, the last on that database under `share=private`, checkpoints the `-wal` file into the database, writing its pages into the database file and syncing it, and then removes the `-wal` and `-shm` files (inferred from the trace and SQLite's documented WAL behavior).
- Ranks do not wait for each other between ops (`synchronized=False`): no collective runs inside the phase. Each rank's phase window opens at its own clock read `t0`, after a barrier and an agreement of all ranks, and closes at its own `t1` after its loop.
- The cache policy of `txn` is `as-is`: nothing is evicted before the phase. The runner only measures how much of the workdir's files the node's page cache holds before `t0`.
- `share=private` (the default) gives rank r its own database `db/r<r:05d>.sqlite` under the run's workdir `<target>/prism-<run_id>/`, or with `sessions_per_rank` above 1 one per session, `db/r<r:05d>-s<k:03d>.sqlite`; `share=file` gives every rank `db/shared.sqlite`; `share=host` gives each node `db/n<node:03d>.sqlite`.
- Verify reads each database through a new read-only connection (a `mode=ro` URI), so it reads what the file holds now, not what the `txn` connection cached, and a missing file fails to open instead of being made anew. It first checks that the identity row names the database's own path. Traced at the defaults (SQLite 3.36, one process, the `txn` connection still open), that connection opened the database read-only and its `-wal` file, read the database's 100-byte header and its pages from the `-wal` and the database file with `read` calls of 4096 B, and took `fcntl` read locks on the `-shm` file. On a shared mount those reads may come from the node's page cache (inferred).
- Two modes leave the default path. `sessions_per_rank` (default 1) above 1 forks that many writer sessions per rank, session k of rank r being writer r x `sessions_per_rank` + k. `readers_per_rank` (default 0) above 0 needs `share=host` and forks that many readers, which run read transactions of the counter and the newest row, pausing `read_interval_ms` after each, until the rank's sessions are done. Reads are not ops.
- Under `share=host` or with `sessions_per_rank` above 1, each commit also reads the clock when `BEGIN IMMEDIATE` returns, splitting its span into a wait for the write lock and a hold, and rank 0 records `hazards.lock_wait` and `hazards.sqlite` of `txn` from every rank's verify doc. Under `share=host` the lowest rank of each node also stats the node database's `-wal` file in verify. An EMFILE or ENFILE of that `stat` makes verify raise `scenario_error` (exit 4) at the stat, before its other checks, whatever the sessions did. Any other failed `stat` fails the run with `scenario_error` (exit 4) after the other checks, unless a session of that node closed its connection after a failed commit or a given-up wait, which can remove the log. The default mode records no hazards, so its commit spans read no extra clock.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: SQLite commit latency and lost updates](figures/map/swarm.sqlite.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: SQLite commit latency and lost updates](figures/story/swarm.sqlite.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: SQLite commit latency and lost updates](figures/seq/swarm.sqlite.svg)

## Runs on

**CPU.** CPU only. Each rank is one PRISM process that calls Python's standard `sqlite3` module against files on the target; there is no GPU code path, no torch, and no external tool. At the defaults no child process runs; with `sessions_per_rank` above 1 or `readers_per_rank` above 0 the rank forks that many Python processes.

- `requires` is an empty set: no torch, GPU, fio, git, conda, root, or direct IO.
- Needs the Python `sqlite3` module (standard library).
- `share=file` needs `journal=delete` and `share=host` needs `journal=wal`; `sessions_per_rank` above 1 needs `share=private` or `share=host`; `readers_per_rank` needs `share=host`, and `read_interval_ms` above 0 needs readers. Params validation rejects each other combination.
- `share=file` with the default `placement=cross_node` needs 2 or more nodes, else setup raises `context_conflict` (exit 2). Any multi-node job on a `local` mount also raises `context_conflict`, under every `share`, so a job on 2 or more nodes needs a mount every node shares, such as NFS or Lustre.
- On an `nfs` mount, `timeout_s` (default 90) must exceed the mount's attribute cache time, the larger of `acregmax` and `acdirmax` (60 s when the mount options leave them out), else setup raises `context_conflict` (exit 2).
- Each session holds `txns_per_rank * row_size` bytes of bodies in memory, the rank itself at the defaults.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup (untimed)` | untimed | `check_world` checks the node count (only under `share=file`); every rank probes the target, and `check_wait_timeout` checks `timeout_s` against NFS attribute caching; the database owner (every rank under `private`, rank 0 under `file`, the lowest rank of each node under `host`, which first switches the database to WAL) creates `db/`, runs the schema on a plain connection, writes the identity row, then closes it; all ranks meet at a barrier even if a step failed; then at the defaults each rank opens its long-lived connection with the three PRAGMAs (`journal_mode = wal` converts the database at the default) and builds its row bodies. With sessions or readers the rank instead forks them, and each opens its own connection. |  |
| 2 | `txn` | timed | Per op: clock read, then (if the last op dropped the connection) a reconnect with the three PRAGMAs, then `BEGIN IMMEDIATE`, UPDATE, INSERT, `COMMIT`, starting over on `database is locked`, then the closing clock read. Up to `txns_per_rank` ops (200), cut between ops at the `duration_s` stonewall (300 s). An `OperationalError` is caught inside the span and marks the op failed: it counts in `errno_counts` under `OperationalError`, not in `ops` or the latency. A wait on `database is locked` that the stall watch judges stuck discards the op, and the rank makes no more. With sessions, the rank's own `run_phase` releases its forked sessions and readers and merges the sessions' op spans into its phase. | Adding the op's retries, counting `_ops`, recording a failed transaction as unsure, closing a broken connection, and under `share=host` or with sessions tallying the op's lock wait and hold happen after the span closes. Cache policy is `as-is` (no eviction). The rank's phase window runs from its clock read `t0` before `run_phase`, after a barrier and an agreement of all ranks, to its clock read `t1` after it; the raw `retries` doc is kept by a call deferred to after `t1`. |
| 3 | `verify (untimed)` | untimed | Before verify every rank shares its node and, for each session, its writer id, its transactions, and the ones whose commit is unsure (`exchange`). `private`: each rank checks its own database, or each of its sessions' databases, through a new read-only connection: the identity row must name the database's path, `PRAGMA integrity_check` must say `ok`, the counter must equal the transactions that landed, and there must be exactly one row with the seeded body per transaction (`SqliteCensus`, `_check_db`). `file`: rank 0 reads the shared database into a `SqliteCensus` against every rank's share. `host`: the lowest rank of each node checks the node's database against the shares of its node. A database whose share from some rank is missing stays unread. Verify runs no collective of its own. Verify records each judgment as it is made. A database read error, a failed commit, a stalled session, or under `host` an EMFILE or ENFILE of the write-ahead log stat makes verify raise `scenario_error` instead of returning a report. On success each rank returns its sessions' and readers' reports for `judge`. A malformed image, a file that is not a database, a failed integrity check, or a wrong identity row is a `verify_mismatch` (exit 4) on every mount. |  |
| 4 | `teardown (untimed)` | untimed | Each rank stops its forked sessions and readers, if any, and closes its connection; all ranks meet at a barrier, and rank 0 removes `db/` (all databases, private ones included). |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency.p50_ns / p99_ns` | Nearest-rank percentile over every rank's op latencies pooled, exact for at most 1,000,000 pooled samples (log histogram above). p99 needs at least 100 samples and `p999_ns` at least 1,000. | ns | Lower is better. One sample is one transaction span: reconnect if any, `BEGIN IMMEDIATE` to `COMMIT`, lock waits and retries included. p50 is the typical commit cost; p99 is the nearest-rank 99th percentile, so at least 99% of commits took at most that long; under `share=file` it holds lock wait and SQLite's busy backoff, not storage service time alone. Failed commits and given-up waits are not samples. |
| `phases[].ops_per_s` | sum of ops over ranks * 1e9 / wall_ns, with wall_ns = max over ranks of (t1_ns - t0_ns). | ops/s (committed transactions per second, all ranks) | Higher is better. Ranks are unsynchronized, so in a fixed-work run this is total commits divided by the slowest rank's window; a straggler lowers it. Under `share=file` it is bounded by how fast one lock can be passed around, so it should not grow with node count (inferred). |
| `phases[].bytes / throughput_bps` | Always 0, since each op is `rec.op(0)`. | bytes, bytes/s | Not meaningful. The `prism report` text report prints `-` for GB/s and GiB/s of the txn phase, but the per-run line that `prism run` prints still shows `0.00 GB/s  0.00 GiB/s`. |
| `phases[].stonewall_ns / exhausted_ranks` | stonewall_ns = round(duration_s * 1e9); exhausted_ranks = ranks with work whose ops ended before the stonewall. | ns, ranks | With the defaults (200 transactions, 300 s) every rank usually ends early, so exhausted_ranks equals the rank count and the phase counts as fixed work, not time-bound. The stonewall cuts a rank short only when its commits average over 300 s / 200 = 1.5 s. |
| `phases[].straggler_ratio` | When every rank ended before the stonewall, or with `duration_s=null`: the slowest rank's duration over the lower median duration of the ranks with ops. When a rank ran to the stonewall: the lower median op count over the smallest. | unitless | At the defaults every rank usually commits all 200 before 300 s, so this compares the ranks' durations: under `share=file` a rank that waited longer for the lock raises it above 1. It is 1.0 when every rank took the same time. |
| `phases[].errno_counts` | One count under `OperationalError` per op whose connect or commit SQLite failed with an IO, open, or lock error. | count | Should be empty. Each such op is left out of `ops` and the latency, its transaction is unsure, and after the check the run fails with `scenario_error` (exit 4). |
| `raw <run_id>-swarm/r<rank>-txn.json: retries` | The times a transaction of the rank, or of its sessions, rolled back and started over because SQLite said `database is locked`, over every op of the phase. | count | 0 under `share=private`, where no other connection holds the rank's database. Under `share=file` it shows lock contention that the latency alone does not separate. |
| `semantics[].fcntl_exclusion (share=file only)` | checked = all ranks' transactions minus unsure ones; violations = missing counter + \|counter - (sure + unsure that landed)\| + rows that are doubled, have a wrong body, or no transaction wrote + missing sure rows. | count | Must be 0 violations when promised. Any promised violation fails the run (`verify_mismatch`, exit 4). Unpromised (NFS `nolock`/`local_lock`, Lustre without `flock`) is reported but never fails. Under `share=private` and `share=host`, `semantics[]` is empty and each database's own check fails the run on any mismatch. |
| `phases[].hazards.lock_wait / hazards.sqlite (share=host or sessions_per_rank > 1)` | lock_wait: per commit that did not fail and whose wait was not given up, wait = return of `BEGIN IMMEDIATE` - span start, retries included, and hold = span end - that return, pooled over the sessions. sqlite: the sessions' `busy_retries`, the readers' `reads`, `reader_busy_retries`, `read_p50_ns`, `read_p99_ns`, `read_max_ns`, and under `share=host` `wal_bytes_max`, the largest node write-ahead log. | ns and counts | Shows whether slow commits waited for the write lock or held it long, and how readers fared. None of these fails a run. Null at the defaults and under `share=file`, which record no hazards. |
| `repeats` | Summary cells take the lower median, min, and max of each repeat's value. | as the metric | Read the median across repeats; min-max spread shows run-to-run noise. |

## Workloads it characterizes

- **Coding agents and agent servers with SQLite state in shared home directories.** The benchmark page names this as the motivating workload: state, logs, and history databases whose commits sync and lock on every write.
- **Many independent single-owner small-transaction stores (per-user or per-job metadata databases, experiment trackers, caches).** `share=private` is many owners each committing small synced transactions on one mount, a pattern common to tools that keep a local SQLite file (inferred).
- **One database opened from several hosts.** `share=file` reproduces two or more hosts writing one database file, which is only safe if the mount's fcntl locks exclude across clients.
- **Agent servers and harnesses with one write-ahead-log database per user.** `share=host` with `readers_per_rank` stands for a server and its helper processes on one host that commit to one WAL database and read it while agents write.
- **Not training data loading or checkpointing.** Ops move no bulk data (0 bytes recorded); bandwidth-bound workloads are out of scope (inferred).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks. The 8 ranks per node is an assumption of this example, not a value from a shipped plan. `examples/plans/agent-home.yaml` runs swarm.sqlite on sites of 64 ranks per node, and `examples/plans/known-pathologies.yaml` on sites of 4.
- Defaults: txns_per_rank=200, row_size=256, journal=wal, synchronous=full, duration_s=300, busy_timeout_ms=30000, timeout_s=90, share=private, sessions_per_rank=1, readers_per_rank=0, read_interval_ms=0.
- For the shared case: share=file, journal=delete, placement=cross_node (valid at 32 nodes).

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 * 8 | **256** |
| Databases (private) | one `db/rNNNNN.sqlite` per rank; WAL mode adds a `-wal` and a `-shm` file each while the connection is open (SQLite behavior) | **256 databases, about 768 files** |
| Databases (file) | one `db/shared.sqlite` plus its rollback journal during each commit | **1 database** |
| Databases (host) | one `db/nNNN.sqlite` per node, which the node's 8 ranks commit to | **32 databases** |
| Transactions (ops), fixed work | 256 * 200 | **51,200** |
| Row payload written | 51,200 * 256 B | **13,107,200 B (12.5 MiB), excluding SQLite page, journal, and WAL overhead; recorded bytes = 0** |
| Body memory per rank | 200 * 256 B | **51,200 B** |
| Stonewall binds (private) | a rank needs mean commit latency > 300 s / 200 | **> 1.5 s per commit, so defaults nearly always run as fixed work** |
| Stonewall binds (file) | if the lock passes fairly and all 256 ranks finish together, 51,200 serialized commits must exceed 300 s; 300 s / 51,200 | **mean lock-hold per commit > about 5.86 ms. The stonewall is per rank, so with unfair lock passing a starved rank can be cut earlier and `exhausted_ranks` counts below 256** |
| Verify reads (file, rank 0, untimed) | integrity_check + 51,200 rows of 256 B | **one full scan of the shared database** |

Under `private`, work and file count scale with node count while each database has one writer, so contention is in the storage's metadata and sync path, not in SQLite locks: aggregate X ops/s means about X/32 per node and X/256 per rank, and p99 shows the slowest commits. Under `file`, all 256 ranks queue on one fcntl lock and one file, so aggregate ops/s should stay flat or fall as nodes are added and p50 and p99 should grow roughly with rank count; the meaningful result there is fcntl_exclusion = 0 violations across 51,200 checked transactions. These are arithmetic from defaults, not measurements.
