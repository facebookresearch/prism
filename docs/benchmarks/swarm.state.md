# swarm.state: A shared key-value store updated by every rank

Experimental: the params, metrics, and record fields of `swarm.state` may change in a later release. Every rank makes up to 200 read-modify-write updates of Zipf-picked keys in a shared store of small files, either under a sidecar lock with temp-file-and-rename or by publishing write-once versions with hard links, then rank 0 checks for lost updates, double winners, and damaged values.

The [benchmark page](../../src/prism_bench/scenarios/docs/swarm.state.md) is the reference for running this benchmark.

## What it measures

How fast many clients can update a shared store of small state files at once, and whether the store keeps every update: no lost update under a lock plus rename, no version with two winners under hard-link publishing, and no torn or stale-looking value. Latency per update attempt is the headline; the POSIX checks decide pass or fail where the run promises them.

**One op:** One attempted key update that met no storage error. A damaged read ends the attempt unwritten and it still counts as an op. An attempt whose lock call or read met a storage error, ESTALE included, or whose `close` after the read failed, is no op: it counts in `errno_counts` under its first errno. A read whose `close` failed is still judged. Under link one op includes every lost-race retry until it wins or a read ends it.

- A value is `value_size` bytes: a 20-byte little-endian header (version u64, counter u64, writer u32), seeded filler, and the header again. Damage is judged by length, filler bytes, and header equality, with no hash.
- Keys are drawn per op from a Zipf law, key k weighted `1/(k+1)**zipf_s`, seeded by `seed:rank:n`, so a run replays exactly. All draws happen in setup, outside the window.
- The read buffer is one byte longer than a value, so a value with trailing bytes reads as too long.
- Each rank is one PRISM process that makes every call itself: a CPU process with no thread, fork, child process, or GPU code. Every rank updates the same store, so the scenario places no roles.
- Under lock_replace one update is: flock(LOCK_EX) on the key's held sidecar fd, open and readv of the key into a buffer of value_size + 1 bytes (one readv returns the value, the next returns 0 at end of file), the damage check, open(O_WRONLY|O_CREAT|O_TRUNC) and one write of `k<i:05d>.<rank>.tmp`, close, rename of the tmp over the key, and flock(LOCK_UN).
- Ops of different ranks on one key queue at its sidecar lock, and the wait is inside the waiting rank's op span. The lock call waits in the kernel with no time limit, and `duration_s` does not end it, because `op_range` tests the stonewall only before each op. Ranks do not wait for each other between ops.
- `key_dirs` (default 1) spreads the keys over that many directories: key k, its sidecar, and its temporary files sit in `state/d<k mod key_dirs>/`, and with 1 directly in `state/`. The op and the checks do not depend on it, and `key_dirs` above `keys` fails params validation.
- Under lock_replace each op that met no storage error splits at the return of its lock call into a wait, from the start of its span, and a hold, to the end of its span, the unlock included. The rank tallies both between ops, and rank 0 pools them into `phases[].hazards.lock_wait`.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: A shared key-value store updated by every rank](figures/map/swarm.state.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: A shared key-value store updated by every rank](figures/story/swarm.state.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: A shared key-value store updated by every rank](figures/seq/swarm.state.svg)

## Runs on

**CPU.** Pure CPU and POSIX syscalls from Python (`os`, `fcntl`). There is no GPU code path, no torch, and no external tool.

- `requires` is empty: no torch, GPU, fio, git, conda, root, or direct_io.
- Buffered IO only; setup records `IoMode.BUFFERED` and the durability (`close` or `fsync`).
- `placement=cross_node` (default) needs at least 2 nodes, else `context_conflict` exit 2. A multi-node job on a `local` mount (ext4, xfs, btrfs, tmpfs, zfs) also fails with `context_conflict`.
- `lock_replace` needs working `flock` (`fcntl.flock`) or POSIX record locks (`fcntl.lockf`) on the mount. A lock call that fails with ENOSYS, EOPNOTSUPP, ENOTSUP, or ENOLCK before any lock call of that rank has worked fails the run with `io_error`. After one call has worked, the same errno is counted as a fault of that call (ends the attempt unwritten, drops the fd).
- `link` needs hard links (`os.link`) and directory listing (`os.scandir`).

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Untimed. Every rank probes the target (`target_info`), and a job across nodes on a `local` mount stops there (exit 2). Every rank computes its `ops_per_rank` key draws and the seeded filler, and makes `state/`, or `state/d0/` to `state/d<key_dirs - 1>/` when `key_dirs` is above 1. Rank 0 writes version 0 (counter 0) of every key: file `state/k<i:05d>` under lock_replace, or directory `state/k<i:05d>/` with `v000000000` under link. Under lock_replace each rank opens and keeps an fd on every key's sidecar `k<i:05d>.lock`, created by the first rank to open it. |  |
| 2 | `prepare (runner)` | untimed | Untimed. Cache policy is `as-is`: nothing is evicted. The lowest rank of each node lists and stats the workdir files and measures their page cache residency for the record. Then a barrier and an error agreement collective right before each rank reads t0. |  |
| 3 | `update` | timed | Per rank, window = `perf_counter_ns` at t0 to after `run_phase` returns. Each op span wraps one whole `_replace` or `_link` call. lock_replace: `flock`/`lockf(LOCK_EX)` on the sidecar fd (wait included), `open`+`readv` of the key, damage check, `open(O_WRONLY\|O_CREAT\|O_TRUNC)`+`write` of `k<i:05d>.<rank>.tmp`, optional `fsync`, `close`, `rename` over the key, `LOCK_UN`. link: `scandir` of the key dir, `open`+`readv` of the newest `v<N>`, damage check, write `.tmp.<rank>.<n>` (+optional fsync), `link` to `v<N+1>`; on EEXIST repeat from the listing inside the same op; on success `unlink` the tmp. An attempt whose lock call or read met a storage error ends unwritten and counts as an error, not an op. A `close` that fails after a read also makes the attempt an error, not an op, but the attempt goes on with the bytes it read. | Key draws (setup). After the loop the rank's raw doc (`reads`, faults) is written as deferred work after t1. Per-key op counts, and under lock_replace each op's wait and hold, are tallied outside the span but inside the window. |
| 4 | `verify` | untimed | Untimed. The phase judged `no_estale` and its reads (`atomic_replace` under lock_replace, where a missing key also counts, `close_to_open` under link) as each rank made them. Each rank's `exchange` returns its per-key ops, estales, unread and damaged updates, wins, and lock waits, which the runner gives every rank's `verify`. Rank 0's `verify` then reads every key (lock_replace) or every version file of every key (link) itself, judges each read for damage, and judges `close_to_open` (counter = updates written) or `link_exclusive` (each version won once, by its stamped writer); last, under lock_replace, rank 0's static `judge` records `hazards.lock_wait`. |  |
| 5 | `teardown` | untimed | Untimed. Close the sidecar fds, barrier, rank 0 removes `state/`. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency.p50_ns / p99_ns` | Nearest-rank percentile of every op span pooled across all ranks (exact up to 1,000,000 samples, log histogram above). | ns | Lower is better. p99 is the scenario's headline metric. Compare update p50, p90, p99, and max across placements on the graphs page. With one placement the lead shows those values as a ladder. The side panel shows the semantics checks. The other charts show rank spread, stragglers, and latency by `key_dirs`. One sample is one whole update attempt that met no storage error: lock wait, read, write, rename, and under link every lost-race retry. A p99 of X is the nearest-rank 99th percentile: at least 99% of attempts took X or less end to end. On a hot key X is mostly queueing behind other ranks, not one syscall's latency (inferred). |
| `phases[].ops_per_s` | sum(ops over ranks) * 1e9 / wall_ns, wall_ns = max over ranks of (t1 - t0). | ops/s (update attempts per second, whole store) | Higher is better. Counts attempts that met no storage error, including ones a damaged read ended unwritten; an attempt whose read got ESTALE or another storage error, or whose `close` after the read failed, counts in `errno_counts` instead. When every rank finishes its `ops_per_rank` before `duration_s`, this is a fixed-work rate set by the slowest rank. Whether that holds at a given scale is not known in advance, because the only measurement the benchmark page gives is of two default runs on tmpfs at 2 ranks on one node. Read `exhausted_ranks` to see which case a run was. |
| `phases[].throughput_bps` | sum(bytes over ranks) * 1e9 / wall_ns; one op's bytes = bytes read + bytes written, about 2*value_size per try, and under link every losing try's read and tmp write too. | B/s | Not a meaningful headline: it grows with retries. The dashboard leaves bytes/s out, but `prism run` still prints GB/s and GiB/s for `update`. |
| `phases[].exhausted_ranks / straggler_ratio` | exhausted = ranks whose ops ended before the stonewall. straggler_ratio: when every rank ran out of work before the stonewall, the duration ratio of a fixed-work phase; when a rank worked to the stonewall, max over ranks of (lower median of the working ranks' op counts / the rank's own count). | count / ratio | When exhausted_ranks equals the rank count, the phase was fixed work and straggler_ratio compares rank durations. Only a run that reaches the 300 s stonewall compares op counts. |
| `semantics[close_to_open] (lock_replace)` | checked = sum over the keys rank 0 read of (ops - unwritten); violations = sum over those keys of \|updates written - final counter\|. | count | 0 violations is required where promised. A positive count is lost updates (counter below writes) or a counter above them. Promised only when the mount promises close_to_open, the lock kind's exclusion, and excl_create, so local yes, NFS and Lustre no. |
| `semantics[atomic_replace] (lock_replace)` | checked = phase reads that returned bytes + phase reads whose open got ENOENT; violations = damaged reads + reads of a missing key. | count | 0 required where promised: local, NFS, and Lustre all promise atomic_replace, so a damaged or missing read during the phase fails the run there. |
| `semantics[link_exclusive] (link)` | checked = versions above 0 that are on disk or that a rank recorded as won, each counted once; violations = versions, each counted once, that were won more than once, were won once but are not on disk, or are on disk with recorded wins that are not one win by the stamped writer. | count | 0 required where promised (local only). A violation is a double winner or a winner told it lost, as a resent NFS LINK can do. |
| `semantics[close_to_open] (link) and semantics[no_estale]` | link close_to_open: checked = reads that returned bytes, violations = damaged reads. no_estale: checked = all read attempts, violations = ESTALE reads. | count | no_estale is promised on local only; on NFS an ESTALE ends the attempt as an error, not an op, is counted, and does not fail the run. |
| `phases[].hazards.lock_wait (lock_replace)` | Over the ops that met no storage error, pooled over the ranks: wait = return of the lock call - span start, hold = span end - return of the lock call, so wait + hold = the op's latency. `lock` is `flock locks of 64 keys` at the defaults, or `<kind> lock of key 0` with keys=1, and `witness` names the key of the longest wait. | ns and counts | Tells whether a slow update waited behind another rank's lock or held the lock long. No mount promises how long a wait lasts, so it never fails a run. Null under link, which takes no lock. |
| `repeats` | Each cell metric over repeats is reported as lower median, min, and max. | same as metric | Compare medians; a wide min-max on p99 usually means lock queueing varied between repeats. |

**Caveats**

- On NFS and Lustre neither the lost-update check of `style=lock_replace` (`close_to_open`) nor the double-winner check of `style=link` (`link_exclusive`) is promised, so a lost update or a double winner shows in `semantics[].violations` but leaves `status` ok.
- Under `style=link` an update retries with no cap while its version name exists, and each try lists the whole key directory, which keeps every version, so the latency of one op grows with the versions the run has already made.

## Workloads it characterizes

- **Agent swarms keeping shared state in files.** The benchmark page names this: a queue of pending work, a results table, a record per program, all read-modify-write by many agents on a few popular records.
- **Lock-file guarded job queues (keys=1).** The params docstring calls keys=1 the queue shape: every rank serializes on one sidecar lock.
- **Write-once versioned stores (style=link).** Content or version stores that publish by `link(tmp, final)` and treat EEXIST as a lost race.
- **Stores sharded by directory (key_dirs).** The `key_dirs` docstring names this shape: keys spread over directories, since a filesystem can serialize creates and renames in one directory.
- **Experiment trackers, leaderboards, shared metadata files (inferred).** Same small-file read-modify-write under contention; the code does not name these.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, the `launch.ranks_per_node` of the shipped Slurm site profile and the `--ranks 8` of the run examples of the benchmark page, so 256 ranks. Ranks per node is a site choice (inferred). `examples/plans/posix-semantics.yaml` runs swarm.state on sites of 8 ranks per node, and `examples/plans/consistency-matrix.yaml` on sites of 4.
- Defaults: lock_replace, flock, keys=64, key_dirs=1, zipf_s=1.1, value_size=6144, ops_per_rank=200, durability=close, duration_s=300, cross_node.
- The table assumes every rank finishes its 200 ops before the 300 s stonewall, so ops are the full budget. That is not known at this scale, because the only measurement the benchmark page gives is of two default runs on tmpfs at 2 ranks on one node. If the stonewall stops ranks first, ops and bytes are lower than shown, and `exhausted_ranks` tells which.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 nodes * 8 | **256** |
| Update attempts (ops) | 256 * 200 | **51,200** |
| Share of ops on key 0 | 1 / sum_{k=1..64} k^-1.1 = 1/3.992 | **about 25% (about 12,800 ops); keys 0-7 take about 63%** |
| Bytes moved, no retries | 51,200 * 2 * 6144 | **629,145,600 B (about 600 MiB)** |
| Open sidecar fds (lock_replace) | 256 ranks * 64 keys | **16,384 (512 per node) on 64 shared lock files** |
| Version files read by verify (link) | 51,200 versions above 0 + 64 version-0 files = 51,264; 51,264 * 6144 B | **up to 51,264 files, 314,966,016 B (about 315 MB), read one after another by rank 0** |
| Latency samples pooled | 51,200 < 1,000,000 | **exact percentiles; p99 is the 50,688th-smallest (ceil(0.99 * 51,200))** |

Ops, bytes, and fds scale linearly with node count; keys do not, so contention per key grows with nodes. Under lock_replace the hot key's lock serializes about a quarter of all updates, so aggregate ops/s tends toward a ceiling set by one lock hold time on key 0 rather than by node count, and p99 is mostly queueing (inferred). An aggregate of X ops/s means about X/32 attempts per node per second, but it is not additive capacity. Under link the hot key's directory grows to about 12,800 versions and every attempt lists it, so late-run latency also reflects listing cost (inferred). A `.tmp.<rank>.<op>` file is also left in a key directory when an attempt ends on a damaged or failed read after a lost race; verify skips those names. These are arithmetic only, not measurements.
