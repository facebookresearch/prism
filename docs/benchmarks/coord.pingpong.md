# coord.pingpong: two ranks hand a file back and forth

Pairs of ranks pass a stamped data file through shared storage: the initiator overwrites it and raises a flag file, the partner reads it and writes an ack. Each hand-off is timed, and every read is checked for close-to-open consistency (whole and current data).

The [benchmark page](../../src/prism_bench/scenarios/docs/coord.pingpong.md) is the reference for running this benchmark.

## What it measures

How long one cross-client hand-off through a file takes on shared storage, and whether the reader always gets the whole, current file after the writer closes it. One hand-off is: write and close the data, publish a flag, the peer sees the flag, the peer reads the data, the peer acks, and the writer sees the ack. The number to read is hand-off latency. The pass/fail result, where every rank's mount promises it, is the `close_to_open` check.

**One op:** one initiator round, from the data write to the partner's ack

- Ranks pair up. The lower rank of a pair is the initiator, and only the initiator records ops. The partner records none. `cross_node` (the default) pairs rank r with `r + world_size // 2`. `same_node` pairs 2i with 2i+1.
- Each pair has its own directory `pair<i>/` holding 4 files: `data` (`payload_size` bytes) and `flag`, `ack`, `ready` (8 bytes each, a little-endian round counter). Only the initiator creates them and removes them.
- Round k's data is the 8-byte stamp k, then the seeded stream of k (`payload_size - 16` bytes), then k again. A stale read shows an older stamp. A torn read shows mismatched stamps or a body that fails the blake2b check.
- The data is overwritten in place (open O_WRONLY, no O_TRUNC), so the file size never changes. Only the file's change attribute or mtime tells another client that the data changed (inferred from nfs(5)). On NFS each open checks the file's attributes with the server unless the mount has `nocto`, so a copy of an older round left in the reader node's page cache would show up as a stale read (inferred from nfs(5), as docs/posix-semantics.md quotes it).

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: two ranks hand a file back and forth](figures/map/coord.pingpong.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: two ranks hand a file back and forth](figures/story/coord.pingpong.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: two ranks hand a file back and forth](figures/seq/coord.pingpong.svg)

## Runs on

**CPU.** Plain POSIX file I/O from Python on the CPU. `requires` is empty and the scenario has no GPU code path. A GPU count only sets how many ranks are launched.

- `requires` is an empty frozenset: no torch, GPU, fio, root, or direct I/O.
- Buffered I/O. Durability is `close` by default, or `fsync` then close. Setup records it with `record_data(IoMode.BUFFERED, Durability(durability), None)`, which has no data seed.
- The world size must be even. The default `pairing=cross_node` needs 2 or more nodes. `same_node` needs an even number of ranks per node. Otherwise the run fails with `context_conflict` (exit 2). On one node the defaults stop with `pairing=cross_node needs at least 2 nodes, the job has 1; set pairing=same_node`.
- A multi-node job needs a target that every node shares. A `local` mount class (ext4, xfs, btrfs, tmpfs, zfs) on more than one node exits 2.
- Memory: setup keeps `rounds` x `payload_size` bytes per rank (the initiator holds every round's data, and the partner holds one buffer of `payload_size + 1` per round). With the defaults that is 12.5 MiB. The code does not check this against host memory.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | 1. Check the rank layout. 2. Describe the target: each rank reads /proc/self/mountinfo, calls statvfs, then creates a 4 KiB probe file `.prism-direct-probe-<host>-<pid>-<8 hex>` in `<target>/` with O_DIRECT, writes it, reads it back with O_DIRECT, and unlinks it. 3. Stop a job across nodes on a `local` mount (exit 2). 4. Record the I/O mode and durability. 5. Find this rank's pair. The initiator then runs `mkdir pair<i>`, creates `data` as `payload_size` zero bytes and `flag`, `ack`, `ready` as 8 zero bytes each (open O_CREAT\|O_EXCL, write, close), and builds the stamped data of rounds 1 to `rounds` in memory. The partner allocates `rounds` read buffers of `payload_size + 1` bytes. |  |
| 2 | `pingpong (measured)` | timed | Initiator op k, between the two clock reads of `rec.op(payload_size)`: open `data` O_WRONLY, write all `payload_size` bytes (one write call, because WRITE_CHUNK is 1 GiB), apply durability (close, or fsync then close), `_store_round(flag, k)` (open O_WRONLY, `pwrite_full` of the 8 bytes at offset 0, close), then poll `ack` until it holds k. `pwrite_full` calls pwrite again from where a short one stopped until all 8 bytes moved. Each poll try is open O_RDONLY, `pread_at` of up to 9 bytes at 0, close, with no sleep between tries. `pread_at` makes one pread on a file of 8 bytes, and after a pread that returns fewer than 8 it reads on from where it stopped until it holds 8 or a pread returns 0. The span therefore also covers, on the partner: noticing the flag, reading `data` (open, readv into a `payload_size + 1` buffer until full or EOF, close), and writing the ack. A round whose ack wait met a storage error is marked failed with `op.fail` under the errno of its first: it counts in the phase's `errno_counts` and adds no op, bytes, or latency. Any other round whose ack wait ends without k (on a timeout or the peer's stop mark) is `discard`ed. It adds no op, bytes, or latency either. | In the window but outside every span: the initiator's wait for `ready` = k-1 before op k (the same open/pread/close polling), the stop-mark writes after a timeout, and loop bookkeeping. The partner records no ops. Its whole loop runs in its own window: poll `flag`, read `data`, write `ack`, write `ready`. After its loop and after `t1`, the initiator writes the stop mark into `flag` and keeps the fault raw doc (deferred calls). No hashing or data generation runs in the window. The cache policy is as-is, with no drop. |
| 3 | `verify` | untimed | 1. Every rank shares its pair label, whether its exchange finished with no timeout or failed wait, and the last round its partner read, 0 on the initiator, and learns every rank's share. 2. When both ranks of its pair finished, each rank rereads its pair's file once by path and judges `close_to_open`: the initiator reads `ack` with one open, `pread_at`, and close, and it must hold the round the partner read last, and the partner, when it read any round, reads `data` into the buffer of that round, and it must hold that round whole, both stamps and the body by blake2b digest. A storage error of the reread, or of its close, counts as a fault of the check. 3. A promised violation fails the run with `verify_mismatch`. A storage fault fails it with `io_error` when the phase met it and with `scenario_error` when verify did. A promised check with timeouts and no violation fails it with `scenario_error`, with a message that says `inconclusive`, since a late wait proves no wrong data. |  |
| 4 | `teardown` | untimed | The initiator removes `pair<i>/` with `shutil.rmtree`. The partner removes nothing. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `latency.p50_ns / p99_ns` | Nearest-rank percentiles of the initiators' op spans, pooled over all pairs (partners add none). Exact up to HISTOGRAM_THRESHOLD = 1,000,000 samples. Above that, a log-histogram bucket top is used. A percentile is null when too few hand-offs were pooled: p50 needs 2, p90 10, p99 100, and p999 1,000. So a run with rounds x pairs below 100, such as the benchmark page's laptop example (1 pair, rounds=50), records latency.p99_ns = null, although the catalog headline for coord.pingpong is latency_p99_ns. | ns | Lower is better. This is the time of one full hand-off, from write to ack, and it is the result to read. A p99 far above p50 means that some hand-offs stalled. The record does not say which step was slow: the write, the flag, the partner's read, or the ack. |
| `ops` | The number of initiator rounds whose ack wait returned the round: `rounds` x pairs when every round completes. | hand-offs | Fewer than `rounds` x pairs means that a round was not counted or a pair ended early. A round whose ack wait met a storage error counts in `errno_counts`, not in `ops`. A pair ends early through a timeout, a stop mark from the peer, a wait whose try at or past `timeout_s` met a storage error, or the `duration_s` stonewall. A rank whose I/O raised also ends its pair, but that run fails. |
| `ops_per_s` | ops x 1e9 / wall_ns, where wall_ns is the largest t1 - t0 over all ranks, partners included | hand-offs/s | The aggregate hand-off rate. It includes each round's untimed `ready` wait, so it is below pairs / mean latency. Do not derive latency from 1/rate. |
| `bytes / throughput_bps` | bytes = ops x payload_size (the initiator's write, credited when the op is recorded); throughput = bytes x 1e9 / wall_ns | B and B/s | This is not a bandwidth figure. Each byte is written once and read once per hand-off, and the waits dominate the time. The catalog leaves payload GB/s out on purpose. |
| `semantics[close_to_open]` | For checked, each rank of a pair counts its own judgments. The initiator counts rounds whose ack it saw. The partner counts rounds whose data it read without an open or read fault, even if the close failed. A torn or stale wait read or a timeout can also count for that rank, with at most one judgment per rank per round. Add each final reread that returned, up to two per pair that finished its exchange. violations counts short or long data reads, wrong stamps, wrong body digests, torn wait reads, and stale wait reads, which hold a round below one the rank already read of that file, at most once per rank per round. Each final reread with wrong data or a wrong ack adds a violation. timed_out = rounds whose first wait passed `timeout_s` with no violation. faults = storage errors by syscall and errno. | count | 0 violations of N is the expected result. The check is promised only when every rank's mount promises it: each is local or Lustre. NFS does not promise close-to-open for these files, which each round rewrites in place at the same size. One rank on NFS or on an `other` mount (such as fuse or gpfs) makes the check unpromised for the whole run. A promised violation fails the run (exit 4, `verify_mismatch`). A promised check with timeouts and no violation also fails, with exit 4 and `scenario_error`, as `inconclusive`. An unpromised check is only reported. |
| `stonewall_ns / exhausted_ranks` | Null by default (`duration_s` null). With `duration_s` set, `exhausted_ranks` counts the initiators (ranks that took an index from `op_range` or recorded an op) whose window ended before the stonewall. That is the initiators that ran all `rounds` in time, and also any initiator whose pair ended early before the stonewall through a timeout, a peer stop mark, or a fault. Partners never take an index from `op_range` and record no ops, so they never count. | ns / count | When every pair ran all its rounds, the phase is fixed work. A mix of exhausted pairs and running pairs means that part of the window ran below full load. An exhausted initiator did not always run all its rounds: on an unpromised mount a pair that timed out early also counts. |

## Workloads it characterizes

- **Job-to-job or agent-to-agent hand-off through files.** This is the motivation that the benchmark page gives. One job or agent writes a result, and the next reads it. A stale or half-written read silently corrupts the result.
- **Flag-file signaling and polling (inferred).** Both sides poll small counter files with open/pread/close and no sleep. This is the shape of 'done' markers, rendezvous files, and status files that a peer watches.
- **Pipeline stages that pass a fixed-size artifact back and forth (inferred).** Each round rewrites the same file in place at the same size, as a stage that overwrites a shared buffer file or a small result file for its consumer would. The code does not name a specific application.
- **Request/response over a shared filesystem (inferred).** A round is a full round trip: write a request, the peer notices it, reads it, and replies. Its latency is the floor of any file-based RPC between two clients.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, the default of the site interview when a partition does not list exactly one GPU count, so 256 ranks (inferred).
- All defaults: rounds=200, duration_s=null, payload_size=64 KiB, durability=close, timeout_s=30, pairing=cross_node.
- Ranks sit on nodes in blocks of 8, so rank r is on node r // 8.
- Every poll finds its round on the first try (the fewest syscalls). Real runs take more tries.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Pairs | 256 / 2 | **128 pairs, dirs pair0 to pair127** |
| Node pairing | rank r <-> r + 128; node r//8 <-> node r//8 + 16 | **initiators on nodes 0-15, partners on nodes 16-31** |
| Files on target | 128 x (data + flag + ack + ready) | **512 files: 128 x 65,536 B + 384 x 8 B = 8,391,680 B** |
| Ops (hand-offs) | 128 pairs x 200 rounds | **25,600** |
| Bytes recorded | 25,600 x 65,536 B | **1,677,721,600 B (1,600 MiB), written once and read once** |
| close_to_open checked | 128 pairs x (200 rounds x 2 ranks + 2 final rereads), with no faults or timeouts | **51,456** |
| Memory held per rank | 200 x 65,536 B (initiator); 200 x 65,537 B (partner) | **12.5 MiB, so about 100 MiB per node** |
| Syscalls in one op, at least | data open+write+close (3) + flag open+pwrite+close (3) + 1 ack try open+pread+close (3) | **9 on the initiator, plus the partner's flag try (3), data open + 2 readv + close (4), and ack write (3)** |
| Syscalls per round outside the span, at least | partner ready write (3) + initiator ready try (3) | **6** |
| Verify rereads | 128 initiators x ack (open + pread + close) + 128 partners x data (open + 2 readv + close) | **896 syscalls, after the window** |
| Latency samples pooled | 25,600 < HISTOGRAM_THRESHOLD 1,000,000 | **exact percentiles** |
| Shortest wait that can end a pair | timeout_s | **30 s. A wait gives up only when a try that started 30 s or more after the wait began still misses the round, so a give-up wait lasts at least 30 s plus one try. A try that started before 30 s and finds the round late counts as a success. After a give-up the pair runs no more rounds.** |

At 32 nodes, the test is 128 independent two-client conversations, each touching only its own 4 small files. Concurrency scales the number of clients that revalidate and poll small files on the metadata path. Data volume stays small: 1,677,721,600 B in total, that is 1,600 MiB, about 1.56 GiB or 1.68 GB. With the default cross_node pairing, the 16 nodes that write and the 16 nodes that read are disjoint sets, so every hand-off crosses clients (inferred). All 256 ranks spin in open, pread, close polls whenever they wait, so the metadata path also carries the benchmark's own polling (inferred). An ops_per_s of X hand-offs/s means about X/128 per pair, and it includes the ready waits. Latency p50 and p99 give the per-hand-off cost. These are arithmetic from the defaults, not measurements.
