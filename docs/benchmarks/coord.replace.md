# coord.replace: Readers poll a file while a writer replaces it by rename

Writer ranks publish new versions of shared files by writing a temp file and renaming it over the name, while every other rank re-reads the files whole. Each read is timed.

The [benchmark page](../../src/prism_bench/scenarios/docs/coord.replace.md) is the reference for running this benchmark.

## What it measures

How long one whole-file read takes on shared storage while another rank keeps replacing that file by rename, and whether readers ever see anything other than one whole old version or one whole new version. Read latency is the number to read.

**One op:** one reader's read of a whole file or tree version, or under lookup stat or open one lookup of a file by path

- The `writers` lowest ranks (default 1), or under `writers_at=last` the highest, write and record no ops. Every other rank reads. The writer with index w among the writers owns file `f<i>` when `i % writers == w`.
- Each file is a 32-byte stamp (writer, version, and a 16-byte blake2b digest of the counters and the body) followed by a seeded pseudo-random body. A read that splices two versions fails the digest.
- A reader asks for `file_size + 1` bytes. A short read is `short file`, a full buffer is `long file`, a wrong writer or a version above `replaces` is `bad header`, a failed digest is `digest mismatch`, and a body whose first 16 bytes are not the ones its seed, writer, file, and version draw is `wrong file`.
- `unit=tree` swaps whole directories. Version n is `t<i>.v<n:06d>/` of `tree_files` files, and the pointer file `t<i>.CURRENT` is replaced by `os.replace`. A tree op reads the pointer and every file of the version it names.
- Reads are buffered and the phase's cache policy is as-is, so nothing evicts a page cache. A reader on the writer's node can get the bytes from that node's page cache, where the writer's buffered write landed, and readers on one node share that node's page cache. With every rank on one node the reads measure that cache, not the storage.
- Each writer round is `open(f<i>.tmp, O_WRONLY|O_CREAT|O_TRUNC, 0644)`, one `write` of the whole file, `close`, then `rename(f<i>.tmp, f<i>)`. A reader op is `open(f<i>, O_RDONLY)`, `readv` into a buffer of `file_size + 1` bytes until it is full or a `readv` returns 0, and `close`.
- `lookup` (default `read`) and `holder` (default `none`) change the reader op. Under `lookup=stat` an op is one `os.stat` of the path, and under `lookup=open` one `os.open`, `os.fstat`, and `os.close`, each judged by its errno and the size it found, with no version read, so only verify's reread shows a version. `holder=writer_node` has each writer open the file before each rename and close it after. `holder=reader_node` has each reader keep the fd of its last lookup of each file until its next lookup of that file succeeds, closing the old fd inside that op.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Readers poll a file while a writer replaces it by rename](figures/map/coord.replace.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Readers poll a file while a writer replaces it by rename](figures/story/coord.replace.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Readers poll a file while a writer replaces it by rename](figures/seq/coord.replace.svg)

## Runs on

**CPU.** Plain POSIX file I/O from Python on the CPU. `requires` is empty and the code has no GPU path. `prism launch --ranks gpu` only sets the rank count.

- `requires` is an empty set: no torch, GPU, fio, git, conda, root, or direct I/O.
- I/O is buffered and durability is close (no fsync). The record says so through `record_data(IoMode.BUFFERED, Durability.CLOSE, seed)`.
- At least `writers + 1` ranks. `placement=cross_node` needs 2 or more nodes and a reader off each writer's node, and so does `holder=reader_node`. Otherwise setup fails with `context_conflict` (exit 2). A `stat` or `open` lookup needs `unit=file` and `duration_s`, and a holder needs `unit=file`, or params validation exits 2.
- A multi-node job needs a shared target. A local mount class (ext4, xfs, btrfs, tmpfs, zfs) on more than one node exits 2.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Checks the rank layout. Each writer then writes version 0 of each file it owns (temp file plus rename) or tree (version directory plus pointer). Readers compute which files they judge. |  |
| 2 | `replace (measured)` | timed | Reader op, file unit: `read_into_and_close`, which is one `open(O_RDONLY)`, `readv` calls until `file_size + 1` bytes or end of file, and `close`, between the two clock reads of `rec.op`. Under `lookup=stat` the span holds one `os.stat`, and under `lookup=open` one `open`, `fstat`, and `close`. Under `holder=reader_node` the read or lookup keeps its fd open, and the span also holds the `close` of the fd that the reader kept from its last lookup of that file. Tree unit: a 64-byte buffer allocation and the pointer read, a name parse, and open/readv/close of each of the `tree_files` files of the named version. When a tree read's open or read fails, the fault bookkeeping (`self._fault`, which runs `FaultTally.add` and builds the witness string) also runs inside the span, and that of a failed close runs after it. The file unit does this bookkeeping after the span. An op whose open, read, or close fails calls `op.fail` with the errno of the first failure, so it counts in the phase's `errno_counts`, with its span as its time, and adds nothing to ops, bytes, or latency. A failed close leaves the read judged. A tree read's `retry` calls `op.discard` and counts in none of them, unless one of its closes failed. | Inside the phase window but outside the op span: the version check (`_held_version`: a byte compare against the last whole version kept, with blake2b only when the bytes differ), the `read_interval_ms` sleep, and loop bookkeeping. Writers run their rounds in the same window with no op span: write `f<i>.tmp` (open with O_CREAT and O_TRUNC, write, close), `rename` it over `f<i>`, then sleep `replace_interval_ms`. Under `holder=writer_node` the writer opens `f<i>` before the rename and closes it after. A storage fault such as `EIO` from the open or close counts in `hold_faults` and does not stop the rename. An `EMFILE` during the hold's open fails the run with `scenario_error` before the rename. There is no cache drop (cache policy as-is). |
| 3 | `verify` | untimed | Gathers every rank's rounds, loop time, and stop state. Each reader rereads, untimed, every file or tree it judges. The run fails on a promised violation, on wrong data, on a storage error that no check judges, or, with `duration_s` null, on a reader that stopped while a writer still ran. |  |
| 4 | `teardown` | untimed | Each writer removes its own `f<i>`, `t<i>` and `s<w>` entries, w its index among the writers. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `latency.p50_ns / p99_ns` | Nearest-rank percentiles of every reader's op spans pooled across ranks (writers contribute none). They are exact up to HISTOGRAM_THRESHOLD = 1,000,000 pooled samples. Above that, a mergeable log histogram is used, and each percentile is the top of the bucket that holds the nearest rank: at least the exact value and at most 1/128 above it. A 255-reader run with no read_interval_ms can pass 1,000,000 ops, so read `latency.method` along with the value (inferred). | ns | Lower is better. It is the time of one open, whole read and close of a file that another client keeps renaming over, or under `lookup` stat or open of one lookup. This is the storage measure, and the run page and report lead with p50. A p99 of X is the nearest-rank 99th percentile: at least 99% of reads took X or less. A read whose open, read, or close failed (ENOENT, ESTALE, EIO) is not in it: it counts in the phase's errno_counts. |
| `ops_per_s` | sum of reader ops / wall_ns, where wall_ns = max over ranks of (t1 - t0), writers included. A read that met a storage error or a tree retry is not an op. | reads/s | The aggregate polling rate of all readers. It includes the in-window checks and the read_interval_ms sleeps, so it is below readers / mean reader span. It is not a replace rate: the op count is set by how long the writers run, not by `replaces`. |
| `bytes / throughput_bps` | sum of the bytes each read returned / wall_ns (tree: pointer bytes + file bytes; 0 under `lookup` stat or open) | B and B/s | Mostly re-reads of the same small file, so not a bandwidth figure. It is roughly ops_per_s x file_size. |
| `semantics[atomic_replace]` | checked = judged reads + rereads; violations = torn or mixed reads (wrong data instead where an nfs run across nodes drops the promise) + ENOENT from a path lookup other than a tree retry + tree retries whose file a later read by the same reader, other than a mixed read, opens, or after which, on a mount that promises close_to_open, a read of the same tree by the same reader names a version at most keep_versions above theirs, or whose version no round removed + a version below the highest that the reader's earlier reads of that file showed, under unit=tree also one that a read's pointer names below the highest that their pointers named, whatever its files hold, each read counted once. A `stat` or `open` lookup that found `file_size` bytes counts none | count | Any violation on a mount that promises it fails the run (exit 4). 0 of N is the expected result. Where an nfs run across nodes drops the promise, because a reader shares a writer's node or under holder=writer_node, a torn or mixed read is wrong data instead (verify_mismatch, exit 4). |
| `semantics[no_estale]` | checked as above; violations = reads that failed with ESTALE | count | Promised only on local mounts. On NFS or Lustre a count is reported, not failed. Many of them mean readers must retry on ESTALE. |
| `semantics[close_to_open]` | checked = (reader, judged file) pairs, minus any pair that no read showed at its last version and whose post-phase reread got a fault other than ENOENT from a path lookup (such as ESTALE or EIO) before it read anything judged: under unit=tree a pointer that names a version below the last, or a torn file or a file of another version. violations = counted pairs whose highest version seen across ops and the reread is not the final version, or whose reread holds a version below it or, under unit=tree, whose pointer names one, whatever its files hold and whatever fault cut it, since the reread opened the file after the last rename. | count | A violation means a client kept serving an old version after the writer closed and renamed. NFS with `nocto` does not promise it. |
| `raw doc r<rank>-replace.json` | a reader's: `reads`, every read op it made, the storage errors those reads met by syscall and errno, and under `unit=file` `kinds`, its reads that violated a check or were wrong data, by kind, and `witnesses`, the first read of each kind with the versions read and the inodes looked up around it. A writer's: `rounds`, `loop_ns`, `owned`, and `hold_faults`, storage faults returned by the open or close under `holder=writer_node` | count / ns | Evidence behind the checks. A writer's `loop_ns` against the readers' stop shows whether the readers covered the writer's rounds. |
| `stonewall_ns / exhausted_ranks` | null by default; with duration_s set, the ranks whose phase ended before duration_s | ns / count | With duration_s set and exhausted_ranks above 0 while others ran on, part of the window ran below full load. |

## Workloads it characterizes

- **Shared config, model registry, or endpoint files updated by rename (inferred).** The param docs name a service that rewrites an endpoint file on a timer and a reader that opens the file once per request. The benchmark page names configs, registries, leaderboards and agent status files.
- **Agent swarms polling a status or beacon file (inferred).** Many reader ranks re-read one small file while one writer swaps it. That is the shape of agents polling shared state.
- **Checkpoint or dataset 'latest' pointers (inferred).** `unit=tree` with a `CURRENT` pointer renamed over it is the publish pattern of a versioned directory plus a latest pointer. The code does not name checkpoints.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, the site interview's default when a partition does not list exactly one GPU count, so 256 ranks (inferred).
- All defaults: writers=1, files=1, file_size=64 KiB, replaces=200, duration_s=null, timeout_s=30, placement=same_node, unit=file, lookup=read, holder=none, writers_at=first.
- Ranks sit on nodes in blocks, so rank 0 (the writer) and ranks 1-7 share node 0.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Writers / readers | writers = 1; readers = 256 - 1 | **1 / 255** |
| Readers on the writer's node | 8 - 1 | **7** |
| Shared files on target | files = 1, plus a transient f0.tmp | **1 file of 65,536 B** |
| Bytes written | (1 setup + 200 rounds) x 65,536 B | **13,172,736 B (about 12.6 MiB); 13,107,200 B inside the phase** |
| Writer syscalls per round | open(O_CREAT\|O_TRUNC) + write + close + rename | **about 4 per round, 800 per phase** |
| Reader ops | sum over 255 readers of polls until each sees version 200; set by the writer's run time and read latency, not by any param | **not fixed by the defaults** |
| Bytes asked / returned per reader op | file_size + 1 asked; file_size returned by a whole read | **65,537 B / 65,536 B (a read whose open, read, or close fails is no op)** |
| Pooled latency samples before the log histogram | 1,000,000 / 255 readers | **about 3,922 reads per reader** |
| close_to_open checks | 255 readers x 1 file (same_node: every reader judges every file) | **255** |
| Verify rereads | 255 readers x 1 judged file, each read once more after the phase | **255 rereads of 65,536 B** |
| Under placement=cross_node | readers off node 0 = 255 - 7 | **248 judging readers; 7 idle** |
| Tree variant per version | tree_files x file_size = 16 x 64 KiB; kept to teardown when keep_versions is null | **1 MiB per version, about 201 MiB per tree** |

What scales with nodes is the number of readers that hammer one name in one directory. 255 clients look up, revalidate, and open the same name `f0` while one client renames a new file over it. Each rename puts a new inode under that name, so readers keep finding a new inode, not the same one (inferred). The contention is on metadata lookup and cache revalidation, not data bandwidth (inferred). An aggregate ops_per_s of X reads/s means about X/32 per node and X/255 per reader. Read latency p50/p99 is the per-client cost of one fresh read. On NFS with the default placement=same_node, the 7 readers on the writer's node remove the atomic_replace promise, so a missing file or an older version is reported but does not fail the run. A torn read there is wrong data and fails the run (verify_mismatch, exit 4). Use placement=cross_node to judge atomic_replace. These are arithmetic from defaults, not measurements.
