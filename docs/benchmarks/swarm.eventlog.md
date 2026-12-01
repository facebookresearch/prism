# swarm.eventlog: Append, seal, and consume single-writer record logs across nodes

Experimental: the params, metrics, and record fields of `swarm.eventlog` may change in a later release. Each writer appends records to its own open segment, seals it into an immutable segment announced by one manifest line, and a consumer on another node polls the manifest and reads each sealed segment; the benchmark times every append, seal, look, and read, and checks every read against the records the line names.

The [benchmark page](../../src/prism_bench/scenarios/docs/swarm.eventlog.md) is the reference for running this benchmark.

## What it measures

The record path of a trajectory store: how fast single writers append records and seal them into segments, how long one seal takes, and how soon and how safely a consumer on another node finds each seal through the writer's manifest and reads it. The appends, seals, manifest looks, and segment reads share one window, the window of phase `append`, and each kind of op has its own phase and latency. It is a small-write and visibility benchmark: at the defaults each writer appends 1,000 records a second of about 1.7 KB.

**One op:** one record append, with its flush when `flush_every` is 1; in phase `seal`, one seal of a writer's segment: fsync, close, rename to its sealed name, one manifest line, and the create of the next segment; in phase `poll`, one consumer's look at one manifest; in phase `query`, one consumer's whole read of one newly sealed segment

- A record is one text line: a 27-byte header `<stream> <seq> <length> `, seeded payload bytes cut from one 4 MiB pool, and a newline. Its length follows a lognormal with median `record_median` (1 KiB) and `record_sigma` (1.0), or a record profile, clamped to 64 B to 1 MiB, so every record can be rebuilt from `seed`, the stream, and its number.
- An append is one `os.writev` of the record's header, payload, and newline through the fd held from the segment's creation to its seal (`writer_fd=held`, the default), or an `os.open` with `O_APPEND`, the writev, and an `os.close` under `writer_fd=close`. A writev that moves fewer bytes than the record raises `IoError` (`io_error`, exit 4). With `flush` other than `none` and `flush_every=1` the flush runs inside the append op.
- A seal runs after the append that brings the open segment to `segment_bytes` (4 MiB), or `seal_interval_s` after its first record: `os.fsync` and `os.close` of `<k>.open`, `os.rename` to `<k>.seg`, then an `os.open` of the manifest with `O_APPEND`, one write of a 53-byte seal line, the `flush` action, `os.close`, and the `O_EXCL` create of `<k+1>.open`. A rename that raises ENOENT after it took effect, as a retried NFS RENAME does, counts as done.
- A consumer pass looks at each of its manifests: under `poll=stat` (default) an `os.stat`, and an open and `pread` of the new bytes only when the size grew; under `poll=reopen` an open and a read from its offset every time. It takes only whole seal lines, then reads each newly announced segment whole by `os.open`, `os.readv` calls into a buffer of `segment_bytes` plus 1 MiB, and `os.close`, and sleeps until `poll_interval_ms` (100 ms) after the pass began.
- Each segment read is compared with the records its line names by `judge_segment`, outside every span: a read that reaches the end of the file before the bytes its line names is `short`, one with zeros where a record belongs is `zero_filled`, and one with other bytes is `mismatched`. A read that a storage error cut short is compared by the bytes it got before the error.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Append, seal, and consume single-writer record logs across nodes](figures/map/swarm.eventlog.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Append, seal, and consume single-writer record logs across nodes](figures/story/swarm.eventlog.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Append, seal, and consume single-writer record logs across nodes](figures/seq/swarm.eventlog.svg)

## Runs on

**CPU.** CPU only. Plain buffered POSIX calls from Python (`os.writev`, `os.open`, `os.fsync`, `os.rename`, `os.write`, `os.stat`, `os.pread`, `os.readv`, and with `compact` `os.sendfile` and `os.unlink`) and PRISM's TCP hub collectives. There is no GPU code path and no torch import.

- `requires` is the empty set: no torch, GPU, fio, git, conda, root or O_DIRECT.
- Buffered IO only, apart from the untimed 4 KiB O_DIRECT probe that `target_info` runs on every rank in setup. The record's `io_mode` is buffered.
- At least `consumers + 1` ranks. Under the default `placement=cross_node` a consumer reads only streams of writers on other nodes, so every writer needs a consumer on another node, else exit 2 `context_conflict`. The default `consumers=null` takes 2 on nodes of 2 or more ranks, which gives that; `consumers=1` there exits 2 `context_conflict`.
- A multi-node job needs a target every node mounts; a `local` mount class (ext4, xfs, btrfs, tmpfs, zfs) on more than one node exits 2.
- Memory: setup refuses (exit 2, `validation`) when the planned bytes exceed a quarter of the rank's share of the host's memory: 31 bytes per record for each stream a writer rank writes (a 4-byte length and a 27-byte header), and 4 bytes per record for each stream a consumer reads.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Every rank probes the target (`target_info`), and a job across nodes on a `local` mount stops there (exit 2). Consumers are placed as `swarm.publish` places its evaluators, and each consumer is dealt the streams it reads and plans their record lengths. Each writer rank plans its records, creates `streams/w<w>/` with an empty `manifest` (`O_EXCL`), and its writer builds every record header and creates the first open segment `000000.open`, holding its fd under `writer_fd=held`. With `writers_per_rank` above 1 the rank forks that many writer processes instead. |  |
| 2 | `append` | timed | One op per record: the `writev` of one record to the open segment (an open and close around it under `writer_fd=close`), with its flush when `flush_every` is 1. The op's bytes are the record's length. | The paced wait before each call of `records_per_call` records (one record every 1 ms at the defaults), the seals, which are ops of phase `seal`, and the sync ops of phase `sync`. Consumers record no `append` ops: their looks and reads are ops of `poll` and `query` in the same window. The writer stops at `records_per_writer` records or the `duration_s` stonewall, and no wait runs past the stonewall. After the window, untimed, the writer seals what its open segment holds and writes its seal count to `done` by a rename. |
| 3 | `seal` (op: one seal of a writer's segment: fsync, close, rename to its sealed name, one manifest line, and the create of the next segment) | timed | One op per seal in the window: `fsync` and `close` of the open segment, `rename` to `<k>.seg`, the manifest open, write of the 53-byte line, `flush` action, and close, and the `O_EXCL` create of the next open segment. Its bytes are the 53 bytes of the line. | A co-phase of `append` with 0 iterations: it shares that phase's window, so its `wall_ns` is the window's and its rate is seals per second of the window. The final seal after a stonewall is outside every window. |
| 4 | `poll` (op: one consumer's look at one manifest) | timed | One op per consumer look at one manifest: the `stat`, plus an open, `pread` of the new bytes, and close when the size grew (`poll=stat`), or an open and read from the offset every time (`poll=reopen`). Its bytes are the bytes read. A look that met a storage error fails its op and counts in `errno_counts`. A look whose `close` failed fails its op the same way, and the lines it read are still taken. | Parsing the whole seal lines and the sleep to the next pass. A co-phase of `append`, so it shares its window. |
| 5 | `query` (op: one consumer's whole read of one newly sealed segment) | timed | One op per read of a newly announced segment: an `os.open`, `os.readv` calls until end of file, and close. Its bytes are the segment's length. A read that met a storage error, an ENOENT of the segment included, fails its op, and its line stays at the head of the stream to read again at the next pass. A read whose `close` failed fails its op the same way, and what it read is still judged. | The comparison of the read with the records the line names (`judge_segment`), which runs between ops so the consumer never keeps a segment. A co-phase of `append`, so `wall_ns` and the rates include the comparison and `latency` leaves it out. After a stonewalled window the consumer keeps polling and reading, untimed, until it has read every seal its writers' `done` files count or `timeout_s` (120 s) has passed. |
| 6 | `verify` | untimed | Each writer rank reads its own streams back on its own node with `check_stream`: every manifest line is a whole seal line in order that starts at the record where the seal line before it ended, the manifest holds one seal line per seal, `done` holds the seal count, every sealed segment exists and no open or unnamed segment is left, each segment holds exactly its records, and the seal lines name every appended record once. A defect fails the run with exit 4 `verify_mismatch` on any filesystem. Rank 0 then records the `segments` hazards of phase `append` and judges what consumers read: `close_to_open` for segment reads that were short, zero-filled, or mismatched, leaving out streams whose writer found a defect, and `visible_within_timeout` for seals whose segment a consumer did not read by its deadline. A promised violation fails the run with exit 4 `verify_mismatch`. |  |
| 7 | `teardown` | untimed | Every rank meets at a barrier, then rank 0 removes `streams/`. A writer closes a held fd that a failed run left open. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[append].latency.p50_ns / p99_ns` | per op: the clock around one record's `writev`, and its flush when `flush_every` is 1; pooled over every writer's ops | ns | Lower is better. The cost of one append; the seal is not in it. The answer line, side-by-side row, and graphs page lead with p50 of this phase, the graphs page with one panel per `flush`. |
| `phases[seal].latency.p50_ns / p99_ns` | per seal: fsync, close, rename, the manifest line with its flush, and the create of the next open segment | ns | Lower is better. The time to make one segment immutable and announce it. A p99 needs at least 100 seals in the window. |
| `phases[poll].latency, phases[query].latency` | per look at one manifest; per whole read of one segment; only looks and reads that completed | ns | The time of one manifest look and of one segment read on the consumer's node. Failed looks and reads, those whose `close` failed included, count in each phase's `errno_counts`, not in its latency. |
| `phases[].ops_per_s (records/s, seals/s, polls/s, reads/s)` | `ops * 1e9 / wall_ns`, where every phase of the window has the `wall_ns` of phase `append` | ops/s | With paced writers `ops_per_s` of `append` is `records_per_s` times the writers unless the storage falls behind, so read the latencies first. The phase table of `prism report` shows it as ops/s, and its answer lines, side-by-side tables, and the dashboard as records/s, flushes/s, seals/s, polls/s, or reads/s by phase. |
| `phases[append].hazards.segments: delay_p50_ns / delay_p99_ns / delay_max_ns` | per seal first read in the window: the consumer's clock after the look that first read its line, mapped onto rank 0's clock at the latest, minus the writer's clock just before the manifest open, mapped at the earliest; seals first read after the window (`censored`) or never (`unseen`) rank last | ns | Lower is better. An upper bound on the seal-to-consume delay. A quantile whose rank falls among censored or unseen seals is null and named in `delay_censored`. A bound below 0 shows that the ranks' clocks broke the offset assumption: `unbounded` counts such seals, and with any every quantile is null. These counts never fail a run. |
| `phases[append].hazards.segments: torn_tails, bad_lines, duplicated_lines, dangling_lines, short_reads, zero_filled_reads, mismatched_reads, estale, rename_replays` | sums over the consumers' and writers' reports | count | What went wrong on the way: manifest looks that no storage error cut short and that ended inside a line, lines that are no seal line, repeated lines, seals whose segment open raised ENOENT, segment reads that were short, zero-filled, or mismatched, ESTALE, and seal renames replayed after they took effect. They never fail a run by themselves. |
| `semantics[]: close_to_open, visible_within_timeout` | `close_to_open`: violations are segment reads with a defect, of `checked` reads of streams whose writer read its manifest whole and found no defect. `visible_within_timeout`: violations are seals whose segment read by a consumer did not end by the consumer's deadline, `timeout_s` after the window, or under `duration_s=null` after its last new line, of `checked` the seals of every consumer's streams | count | Local filesystems, Lustre, and NFS promise `close_to_open`, so a violation there fails the run (exit 4, `verify_mismatch`). No filesystem promises `visible_within_timeout`, so a seal not read by that deadline is reported and never fails the run. `no_estale` joins with `compact`. |

## Workloads it characterizes

- **Agent and RL trajectory stores.** Agent harnesses, coding-agent transcripts, and RL rollouts append one record per step to a log, seal it into segments, and announce each in a manifest that trainers, evaluators, and monitors on other nodes read.
- **Log writers that hold the file open or reopen it per event.** `writer_fd=held` models a long-running process that keeps its log open, and `writer_fd=close` a harness that appends one event per call; `flush` and `flush_every` set the durability policy.
- **Live transcript views.** `consume=tail` rereads each open segment whole on every pass, as a status view of a transcript still being written does.
- **Segment compaction under readers.** `compact` merges sealed segments while consumers hold the merged ones open, which on NFS can give ESTALE (nfs(5)).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes at 8 ranks per node, the `launch.ranks_per_node` of the shipped Slurm site profile, so world size 256 (inferred).
- All defaults, so `consumers=null` takes 2 consumers, ranks 247 and 255, one on each of the last 2 nodes. Defaults: `records_per_writer=400000`, `records_per_s=1000`, `record_median=1024`, `record_sigma=1.0`, `segment_bytes=4 MiB`, `writer_fd=held`, `flush=none`, `poll=stat`, `poll_interval_ms=100`, `duration_s=300`, `timeout_s=120`, `writers_per_rank=1`.
- Stream sizes are worked out from stream 0's planned record lengths; other streams draw from other seeds and differ a little (inferred).
- The storage keeps up with the pace, so every writer appends at `records_per_s` until the stonewall (inferred).

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Consumers / writers | evaluator_ranks(256, 8, 2, cross_node); 256 - 2 | **ranks 247 and 255 consume (last rank of nodes 30 and 31); 254 writers** |
| Streams per consumer | assign_attempts deals the 254 streams to the 2 consumers | **127 streams each, so 127 manifests per pass** |
| Records per writer in the window | records_per_s * duration_s = 1000 * 300 | **300,000 (below records_per_writer 400,000, so no writer runs out)** |
| Bytes per writer in the window | sum of stream 0's first 300,000 planned lengths | **508,751,705 B (mean record 1,696 B, median 1,026 B)** |
| Seals per writer in the window | seal after the append that reaches 4,194,304 B | **121 in the window, plus 1 untimed seal of the last 973,243 B after it** |
| Aggregate appends | 254 writers * 1000 | **254,000 records/s, 8,000 per writer node and 7,000 on nodes 30 and 31** |
| Segment reads per consumer | 127 streams * 121 seals | **about 15,400 reads in the window, about 64.5 GB at 507,778,462 B per stream** |
| Manifest looks per consumer | 127 manifests per pass, one pass every 100 ms for 300 s | **up to about 381,000 looks, fewer when a pass takes longer than 100 ms** |
| Consumer plan memory | 4 B * 400,000 records * 127 streams | **203.2 MB, refused when above a quarter of the rank's memory share** |
| Files on the target per writer | one directory, one manifest, one open segment, the sealed segments, and `done` after the window | **122 sealed segments and 122 manifest lines of 53 B at the end** |

This is a 254-writer small-append load with two cross-node readers, not a bandwidth test: aggregate append bandwidth is about 254 * 1.7 MB/s, set by the pace, so read `phases[append].latency` and `phases[seal].latency` first. Each consumer must read about 215 MB/s of segments and look at 127 manifests every 100 ms, so its `poll` and `query` latencies and the `segments` delay bound show whether one client can keep up; a delay that grows across the run means the consumer fell behind (inferred).
