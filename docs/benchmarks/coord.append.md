# coord.append: Many writers append records to one shared O_APPEND log

Every rank appends fixed-size, self-checking records to one shared file opened with O_APPEND. Each append is timed. Afterwards rank 0 reads the whole file and counts every record that is torn, lost, repeated or foreign.

The [benchmark page](../../src/prism_bench/scenarios/docs/coord.append.md) is the reference for running this benchmark.

## What it measures

Whether concurrent appends from many clients to one shared file each land whole, exactly once, with no record lost, overwritten or interleaved. This is the `append_atomic` property, and its check is the result to read. As a side number, the benchmark times each buffered append write.

**One op:** one record append: one `os.write` of one `record_size`-byte record to the shared `log` fd opened with `O_WRONLY|O_APPEND` (`one record append` is the declared op_unit). After a storage error the next op first opens `log` again with the same flags, inside its span.

- Each record is a 32-byte stamp (writer index and sequence number as two little-endian u64, the writer index being the rank at the default `procs_per_rank=1`, then a 16-byte blake2b digest of the counters and the body), followed by a body that repeats the writer index and sequence to fill `record_size`.
- `check_append` judges the whole log, which rank 0 reads in one pass: one `open`, then `os.read` calls of 1 MiB until end of file, joined into one bytes object and cut into `record_size` chunks.
- The record sets `io_mode` buffered and `durability` none: no fsync, no O_DIRECT, and the close of the log fd comes after the timed window.
- Every rank opens the same file, `<target>/prism-<run_id>/log`: the workdir is named by the run id, which all ranks share, so one file holds every rank's records.
- Ranks append free-running: the workload declares `synchronized=False`, and the loop has no barrier between ops.
- With `procs_per_rank` (default 1, at most 64) above 1, each rank forks that many processes during setup and runs no op itself. Process k is writer w = rank x `procs_per_rank` + k: it appends every `procs_per_rank`-th record of the rank from record k, stamped with its own writer index and sequence, through its own `O_APPEND` fd of `log`, and messages name it `rank <r> proc <k>`. Processes of one rank share one client.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Many writers append records to one shared O_APPEND log](figures/map/coord.append.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Many writers append records to one shared O_APPEND log](figures/story/coord.append.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Many writers append records to one shared O_APPEND log](figures/seq/coord.append.svg)

## Runs on

**CPU.** CPU only. Each rank is one PRISM process that makes plain POSIX open, write, close and read calls from Python. The code has no GPU path and starts no thread. At the default `procs_per_rank=1` it starts no child process, and above 1 each rank forks that many writer processes. The scenario declares no requirements.

- `requires` is the empty set: no torch, GPU, fio, git, conda, root or direct I/O.
- Linux, as for every `prism run`. `require_mountinfo("run")` exits 3 with kind `missing_dependency` before any rank connects unless the host is Linux and can read `/proc/self/mountinfo`.
- A multi-node job needs a target that every node shares. If any rank's mount is local (ext4, xfs, btrfs, tmpfs, zfs) and the job spans more than one node, setup raises `context_conflict` (exit 2).
- Memory: each rank holds all its records (records_per_rank x record_size), and rank 0 holds the whole log in verify, about twice that while `read_whole_and_close` joins its chunks.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Every rank reads its own mount (`target_info`), and a job across nodes on a `local` mount stops there (context_conflict, exit 2). Each rank then builds its `records_per_rank` sealed records in memory and opens `<workdir>/log` with `O_WRONLY\|O_APPEND\|O_CREAT`, mode 0644, and keeps the fd. With `procs_per_rank` above 1 the rank instead forks that many processes, and each builds its share of the records and opens `log` itself. | All of it is outside any timed span. |
| 2 | `prepare and start agreement` | untimed | Cache policy is `as-is`, so nothing is dropped from or loaded into the page cache. A barrier, then the client, statfs, and node snapshots and the /proc/stat, counter, and /proc/self/io reads, then a failure agreement, come before the phase starts. | All of it is outside any timed span. |
| 3 | `append` (op: one record append) | timed | Per op, between two `perf_counter_ns` reads: get the held fd (an `open` of `log` with `O_WRONLY\|O_APPEND`, only when an earlier op dropped the fd after a storage error), then one `os.write` of the record. A short write raises `IoError` inside the span, naming the log's path and both lengths, so the op is not recorded and the run fails (`io_error`, exit 4). No second write sends the rest of the record. A write or reopen that meets a storage error fails the op: it counts in `errno_counts` under its errno and in neither `ops` nor the latency. | The record bytes were built in setup. The window runs from `t0` (read before `run_phase`) to `t1` (read when it returns). Between ops but inside the window are the `op_range` stonewall clock read (only with `duration_s`), the fault bookkeeping, and, after a faulted write, `held.drop()`, which closes the dead fd. These lengthen the window, so they lower ops_per_s, but they add no op latency. The deferred close of the log fd runs after `t1`, then the post-phase barrier. There is no per-op barrier: ranks append free-running (`synchronized=False`). With `duration_s` set, `op_range` stops a rank once `duration_s` has passed since its own start. With `procs_per_rank` above 1 each process times its own ops, and the rank's window also holds the processes' wakeup and the merge of their op timings. |
| 4 | `deferred close` | untimed | After `t1` the runner calls `_close_last`, which closes the log fd that the phase left open. On NFS a close is where the error of a buffered write shows, so a failed close counts one `close <ERRNO>` fault and marks every record written through that fd as unsure, and the check does not judge them. With `procs_per_rank` above 1 each process closes its own fd the same way when the runner ends the phase. |  |
| 5 | `verify` | untimed | Each rank's `exchange` returns the state of each of its writers, each rank or with `procs_per_rank` above 1 each of its processes: (appended count, unsure seqs, unwritten seqs, fault doc), and the runner gives every rank's share to every rank's `verify`. Rank 0's `verify` reads the whole `log` once, runs `check_append`, records its judgments in an `append_atomic` check, and sorts the violations by kind and node with `append_outcomes`. Rank 0's static `judge` then keeps the rest of the check's tally and records the sort as the phase's `hazards.append`. When the read of `log` fails, rank 0 still judges the records read before the failure, and records the check only when they hold a violation. A promised check with violations fails the run with `verify_mismatch`, and a storage error of the read of `log` otherwise fails it with `scenario_error` (`verdict.outcome`). |  |
| 6 | `teardown` | untimed | With `procs_per_rank` above 1 stop the processes first. Close any fd still held, meet at a barrier, then rank 0 unlinks `log`. After a passing run the runner then removes the workdir. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `semantics[].append_atomic.violations` | count of: chunks shorter than record_size + chunks that fail the digest + intact chunks that hold a record no writer appended (or an unwritten one) + chunks that repeat an earlier record + appended records (not unsure, not unwritten) that no chunk holds | count | Any value above 0 means append atomicity broke. Chunks are judged at fixed offsets, so a record torn across two chunks counts both chunks and itself, and violations can exceed checked. The order of a writer's own records is not judged, but `hazards.append.out_of_order` counts it. Rank 0 judges once per run, and across repeats each record stands alone. |
| `semantics[].append_atomic.checked` | sum over writers of records appended - \|unsure\| - \|unwritten\| | records | How many records were judged. Unsure records (a failed write, or a failed close of the fd they went through) and unwritten records (a failed reopen) are left out. |
| `semantics[].append_atomic.promised` | append_atomic in common_promises(every rank's (fs_type, mount_options)): true only when every rank's mount is in the local class (ext4, xfs, btrfs, tmpfs, zfs), and false for nfs, nfs4, lustre and every other type | bool | true: a violation fails the run (exit 4, verify_mismatch). false: violations are reported but the run still passes, so the number is a measurement, not a verdict. A held check from a run on one host reads `held on one host` in `prism report` and on the evidence page, since ranks on one host share one client. |
| `phases[].ops_per_s` | sum of ops over ranks x 1e9 / wall_ns, where wall_ns = max over ranks of (t1 - t0) | appends/s (aggregate) | The job-wide rate of buffered append writes that the client accepted, not of records reaching the server, because the close and any flush are outside the window. Failed ops do not count. No dashboard leads coord.append with it: the `append` phase has no headline metric. Across repeats a plan reports the lower median, the min and the max. |
| `phases[].latency.p50_ns / p99_ns` | percentiles of the pooled per-op spans (op_t1 - op_t0) of every rank's recorded ops, exact up to 1,000,000 samples, a log histogram above that | ns | Neither lower nor higher is better. A buffered append returns once the client holds the record, so the graphs page shows this p99 with no fill or ratio. A p99 of X is the nearest-rank 99th percentile: at least 99% of single append calls, as the client sees them with buffering, returned within X. A reopen after a fault adds its open time to the op that makes it. |
| `phases[].throughput_bps` | sum of the bytes the writes returned x 1e9 / wall_ns | bytes/s | Equals ops_per_s x record_size, since every recorded op wrote its whole record. The CLI line prints it as GB/s, but it is a buffered-write rate, not a storage bandwidth figure. |
| `phases[].errno_counts` | count of failed ops by errno name: a write or a reopen of `log` that met a storage error | ops | Any entry means the storage failed calls during the phase. |
| `phases[].exhausted_ranks / stonewall_ns` | stonewall_ns = round(duration_s x 1e9), or null when duration_s is null. exhausted_ranks is null when stonewall_ns is null. Otherwise it is the count of ranks that had work (ops > 0 or indexed) whose ops ended (`ops_end_ns`, else `t1`) less than stonewall_ns after their `t0`. | ranks | Null at the default. A value between 0 and world_size means part of the window ran below full load (`work exhausted`). Compare such runs only at equal records_per_rank. |
| `phases[].hazards.append` | the check's violations sorted by kind: lost, torn, duplicated, foreign, which sum to the violations, plus out_of_order, a writer's record found after a later one of its own, with appended, lost_share = lost / appended, and a witness of each kind | records | Never fails a run. It says what kind of breakage the violations were and on which node the writers sat, so a run on NFS can show lost appends across clients but none within one. |

## Workloads it characterizes

- **Shared job or results logs.** Many jobs or processes append lines to one log or results file and trust each write to land whole at the end.
- **Agent swarms with a shared journal.** `swarm.board` (publish: append) and `agent.session` (the append probe) rely on the same append_atomic property for shared boards and session logs.
- **Training metrics or JSONL writers across nodes (inferred).** Distributed training or evaluation ranks that append metric records to one file on shared storage, where a torn record breaks later parsing. Inferred: the code names no training workload.
- **Job-array result collection (inferred).** Array tasks that each append one result line to a common file, where a lost or merged line means a missing result. Inferred.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- Defaults: record_size 512 B, records_per_rank 1000, duration_s null (fixed work), procs_per_rank 1.
- 8 ranks per node, the site interview's default when a partition does not list exactly one GPU count, so 256 ranks (inferred). Three shipped plans run coord.append: `examples/plans/known-pathologies.yaml` in jobs of 8, 4, and 4 ranks with 10,000 records per rank, `examples/plans/posix-semantics.yaml` in jobs of 16 and 8 ranks with 10,000, and `examples/plans/research-loop.yaml` in a job of 2 ranks with 20,000. None of them fixes a 32-node shape, so this example keeps the defaults.
- The target is one shared mount that every node sees, such as NFS or Lustre, so `promised` is false and violations are reported, not fatal.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 nodes x 8 | **256** |
| Files | one shared `log` | **1** |
| Appends (ops) in total | 256 x 1000 | **256,000** |
| Appends per node | 8 x 1000 | **8,000** |
| Bytes appended = final log size | 256,000 x 512 B | **131,072,000 B (125 MiB)** |
| Memory per rank for records | 1000 x 512 B of payload, and as CPython bytes objects in a list, about 545 B each plus an 8 B list slot | **512,000 B of payload, about 553,000 B in memory (inferred)** |
| Rank 0 verify read | whole log into memory once, and the 1 MiB chunks and their joined copy exist together during the join | **125 MiB of log, a peak of about 250 MiB, plus a set of up to 256,000 (writer, seq) tuples in `check_append` (inferred)** |
| Records checked when no write, reopen or close fails | sum of appended | **256,000** |

Everything scales with node count except the file count: 256 clients contend on one inode and its end-of-file offset. With 0 violations at promised=false, the mount kept appends whole at this load. Any violation means clients must not share one append-mode log. An aggregate ops_per_s of X means about X/32 appends/s per node and X/256 per rank, measured as buffered client writes, not as server commits. These are arithmetic from defaults, not measurements.
