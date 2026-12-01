# swarm.publish: Publish a tree with a receipt, read it from another node

Experimental: the params, metrics, and record fields of `swarm.publish` may change in a later release. Publishers copy a seeded directory tree onto shared storage, rename it into place and write a MANIFEST receipt last; evaluators on other nodes wait for the receipt, read the attempt, and check that every file is whole.

The [benchmark page](../../src/prism_bench/scenarios/docs/swarm.publish.md) is the reference for running this benchmark.

## What it measures

How long one whole tree publish takes on shared storage (copy 1000 files, rename the directory, write and rename a receipt), how long another client takes to read a published attempt, and whether a client that sees the receipt finds every file it names whole and unchanged (close-to-open). Optional phases time history walks and deletes under readers that hold files open. Params can put every publisher's attempts in one shared directory, add past attempts, or publish one file behind a `CURRENT` pointer.

**One op:** One op is one attempt's publish, read by an evaluator, or removal. In phase `browse` one op is one evaluator's walk of every publisher's attempts, with `missing_lookups` stats of absent names.

- Ranks split into publishers and `evaluators`; under `cross_node` an evaluator judges only publishers on another node.
- The receipt is one `<path> <size> <blake2b hex>` line per file; at the defaults it is 151,105 bytes (computed from `tree_sizes(1000, 64 MiB, lognormal, 0)` with 128-hex digests).
- Under `payload=blob`, `close_to_open` also judges each refresh's `CURRENT`.
- The default `evaluators=null` takes 2 evaluators under `cross_node` on nodes of 2 or more ranks, else 1. Evaluator k is the highest free rank of node `num_nodes - 1 - k mod num_nodes`, so at 8 ranks on 2 nodes of 4 ranks 3 and 7 evaluate and ranks 0, 1, 2, 4, 5, 6 publish.
- Each publisher's source tree sits in the node's temporary directory, `<tempfile.gettempdir()>/prism-<run_id>/src-r<rank>`, not on the target. Each publish op reads it on the node and writes the copy to `attempts/p<rank>/a<n>.staging` on the target at the default `layout`. An attempt missing after its rename fails the run with `scenario_error` (exit 4).
- At the defaults the tree is one directory `d0000` holding `f00000000` to `f00000999` (files_per_dir=1000), whose lognormal sizes at seed 0 run from 1,993 to 637,843 bytes, so every file fits the 1 MiB copy buffer and the buffer never fills: per file, in this order: readv of the whole file, readv returning 0, one write of the file, and readv returning 0 again, which ends the loop.
- Under `cross_node` each evaluator judges every attempt of each publisher on another node in `publish`, and `assign_attempts` deals each publisher's attempts round robin among those judges for `evaluate`. At 2 nodes of 4, rank 7 judges and reads the 12 attempts of ranks 0, 1, 2, and rank 3 those of ranks 4, 5, 6.
- `layout=wide` puts every publisher's attempts in `attempts/` itself as `p<rank>-a<n>`, and `key_dirs` above 1 spreads each publisher's attempts over `d<j>` directories, attempt n of the k-th publisher in `d<(n + k) mod key_dirs>`. `history_attempts` gives each publisher that many past attempts `h<m>`, made in setup and holding only the receipt, which walks stat and no check counts. The defaults, `nested`, 1, and 0, keep one directory `attempts/p<rank>/` per publisher.
- `payload=blob` needs `num_files=1` and publishes one file per attempt. In the same publish op, after the receipt, the publisher writes the attempt's path to `CURRENT.tmp` and renames it over its `CURRENT`, and the op's bytes count the pointer too. Each `evaluate` op is then a refresh: it reads that publisher's `CURRENT`, then the receipt and the file of the attempt it names. A refresh that finds no `CURRENT`, or bytes in it that name no attempt, reads no attempt and adds no op.
- Without `reap`, verify has each evaluator read again by path, with digests, every attempt whose receipt one of its reads saw, so a change after the last phase is a `close_to_open` violation. With `reap` the attempts are gone and verify reads none.
- Each rank is one PRISM process that makes its own system calls. A rank plays one role of an agent research swarm, publisher or evaluator; there is no agent model, thread, fork, or child process inside it.
- The op sentence above is the `op_unit` and `phase_op_unit` of the scenario's `workload`, as `prism describe` prints them, and the summary follows the benchmark page's "What it tests".

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Publish a tree with a receipt, read it from another node](figures/map/swarm.publish.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Publish a tree with a receipt, read it from another node](figures/story/swarm.publish.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Publish a tree with a receipt, read it from another node](figures/seq/swarm.publish.svg)

## Runs on

**CPU.** CPU and POSIX file calls only. `requires` is empty and there is no torch or GPU code path; hashing (blake2b) runs on the CPU, outside the timed spans.

- No torch, GPU, fio, git, conda, root or O_DIRECT: `requires` is an empty frozenset and all IO is buffered (`IoMode.BUFFERED`).
- At least `evaluators + 1` ranks, else exit 2 `context_conflict`.
- Default `placement=cross_node` needs 2 or more nodes and an evaluator on another node for every publisher. The default `evaluators=null` takes 2 on nodes of 2 or more ranks, which gives that; `evaluators=1` there exits 2 `context_conflict`.
- A multi-node job needs a shared mount; a `local` mount class on a multi-node job exits 2.
- `cache=cold` (default) for `evaluate` needs a client page cache that fadvise or the site's `cache_drop` hook can empty to at most 1 percent, else exit 3 `cache_not_cold`, as on tmpfs.
- Each node's temp dir holds one source tree per local publisher (`total_bytes` each).
- Each evaluator builds the tree's bytes and allocates one attempt buffer in setup. Together they hold two copies of `total_bytes` in memory.
- `payload=blob` with `num_files` other than 1, `key_dirs` above `attempts` plus `history_attempts`, or `reap_holder=same_node` without `reap=true` exits 2 `validation`.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Publishers build the seeded tree in `<tmp>/prism-<run_id>/src-r<rank>`, compute the receipt, make their `key_dirs` attempt directories (`attempts/p<rank>` at the defaults), and write `history_attempts` past attempts. Evaluators compute the attempts they judge (all of each cross-node publisher's) and the ones they read in `evaluate` (round robin). They build the seeded tree's bytes in memory and allocate a buffer for one attempt. Rank 0 broadcasts its receipt. | All of it; no clock is read for ops. |
| 2 | `prepare (before each phase)` | untimed | Untimed, a node-level step before each measured phase. For `publish` the node lists its publishers' homes and its evaluators' judged homes under `as-is`. For `evaluate` it prepares the attempts assigned to its evaluators, or the `CURRENT` files and last attempts they refresh under `payload=blob`. For `browse` it prepares `attempts/` if it has an evaluator. For `reap` it prepares its publishers' own attempts and its evaluators' judged attempts. Under `cold` the preparing ranks run `syncfs`, then `posix_fadvise(DONTNEED)` on their shares, with backoff while more than 1 percent stays resident (no retry starts 30 s or more after the first fadvise pass ended). The lowest rank measures the node's residency with mincore. Above 1 percent fails with `cache_not_cold`. The drop reaches the client page cache only. Barriers on both sides. |  |
| 3 | `publish` | timed | Publisher op, one per attempt n: `copy_tree` with `method=copy` makes `attempts/p<rank>/a<n>.staging` and `d0000/` in it, and per file opens the source `O_RDONLY\|O_CLOEXEC` and the copy `O_WRONLY\|O_CREAT\|O_TRUNC\|O_CLOEXEC`, moves the bytes with readv into one 1 MiB buffer and write, closes the source, and closes the copy (fsync first under `durability=fsync`). Then `rename(a<n>.staging, a<n>)`, open `a<n>/MANIFEST.tmp` with `O_WRONLY\|O_CREAT\|O_EXCL`, write the receipt, close, `rename` to `MANIFEST`, and under `payload=blob` the `CURRENT` pointer written to `CURRENT.tmp` and renamed into place. Op bytes = tree bytes + receipt bytes (+ pointer bytes under `blob`). Evaluators record no ops but stay in the window, looking (open, read, close) at MANIFESTs until each judged receipt is seen or its deadline passes, sleeping `poll_interval_ms` between passes. Under the default stonewall (`duration_s=300`) each pass first reads `published/p<rank>` of every judged publisher whose count it has not yet read (ENOENT while absent is a wait). Its deadline for a publisher starts as phase start + 300 s + `timeout_s` and drops to count-read time + `timeout_s` once the count is read. Before the count is known a pass stops at a publisher's first missing receipt. An evaluator leaves the window once it has seen every receipt it awaits. | After the window: under a stonewall, publishers write `published/p<rank>` by a rename and every rank gathers the counts; then evaluators reread every file of each attempt whose receipt they saw intact and compare each size and blake2b digest. |
| 4 | `evaluate` | timed | Each evaluator op reads one assigned attempt. It opens, reads, and closes `MANIFEST` and compares it with the receipt. It opens every named file, reads it to the end with readv into one attempt buffer, and closes it. The span excludes comparisons of file bytes. Op bytes = MANIFEST + file bytes. A read that meets a storage error, finds the MANIFEST missing (ENOENT), or whose `close` fails, fails the op: it counts in `errno_counts`, not in ops or latency. A named file that is missing does not fail the op. It is a fault that `close_to_open` counts. Publishers have no ops. Under `payload=blob` the op is a refresh: read the publisher's `CURRENT`, then the receipt and the file of the attempt it names, and the op's bytes count all three; a `CURRENT` read or close that fails also fails the op. | Under `cache=cold`, each publisher names its files, including its count file, with `ctx.write_back` for `evaluate`. The runner syncs these files at the start of preparation, before any drop or advice. A file's writeback error fails the run, naming that file and keeping `publish` in the record. Each node drops the files its evaluators will read. A node without evaluators has no files to advise. After each op, the evaluator compares each size with the receipt and each byte with the tree's bytes. The compare runs between ops, so `wall_ns` and rates include it and latency leaves it out. |
| 5 | `browse` (op: one evaluator's walk of every publisher's attempts, with `missing_lookups` stats of absent names) | timed | Only when `browses > 0`. Evaluator op: list `attempts/`, stat every entry, and list each `p<rank>/` and `d<j>/` directory in it, stating its entries too, then stat `missing_lookups` absent names `missing-<k>`, each placed as attempt k of publisher `publishers[k mod P]` is, such as `attempts/p0/missing-0` at the default layout, where `publishers` is the sorted list of publisher ranks. Past attempts are statted but not counted as listed. 0 bytes. | Comparing the listing with the published set (`missed`, `listed_twice`) and writing the raw doc. |
| 6 | `reap` | timed | Only when `reap=true`. One round per attempt of the most prolific publisher, no stonewall. Evaluators open the MANIFEST of attempt n of each judged publisher whose receipt they saw, barrier, publishers time `shutil.rmtree` of attempt n (an ENOTEMPTY or EBUSY fails that op and is counted, not raised) while evaluators list the directory holding each such attempt, barrier, evaluators read their held fds and close them. Under `reap_holder=same_node` each publisher also opens its attempt's MANIFEST before the first barrier, and after the second reads it, lists the attempt's directory when the delete failed, and closes it. | The opens, listings and held reads of evaluators, and of holding publishers, are untimed but sit inside the window between barriers, so `wall_ns` and rates include them. |
| 7 | `verify` | untimed | Without `reap`, each evaluator first rereads every attempt it saw, with digests. After reap, each publisher deletes what is left, trying again up to 5 times 1 s apart, and fails on any entry left but its past attempts and `CURRENT`. |  |
| 8 | `teardown` | untimed | Remove source trees, `attempts/`, and `published/`. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency.p50_ns / p99_ns (publish)` | Pooled exact percentiles of per-op spans `op_t1 - op_t0` read from `time.perf_counter_ns` around one attempt's publish. | ns | Lower is better. p50 is the typical time to publish one whole tree with its receipt; tree bytes / p50 is roughly one publisher's write rate. p99 is the headline the graphs page reads, but it is null unless the phase pools at least 100 ops (p50 needs 2, p90 10). Publish ops = publishers x attempts, so at the default attempts=4 any job with fewer than 25 publishers reports no p99: the 8-rank job of the figures has 6 publishers and 24 publish ops. Just above 100 ops, p99 is one of the top few samples, close to the max. The answer line, the run page's default chart, and the side-by-side row lead with p50 instead. |
| `phases[].latency (evaluate)` | Per-op span of one attempt read (MANIFEST + every file into one buffer, no file-byte comparison or hash). | ns | Lower is better: time for another client to read a whole published attempt. Under `cache=as-is` it times a reread from memory. Under `payload=blob` an op also reads the publisher's `CURRENT` first. |
| `phases[].wall_ns` | max over ranks of (t1 - t0) of the phase window. | ns | In `publish` this includes evaluators waiting for the last receipt, so it is longer than the publishers' own time. |
| `phases[].throughput_bps` | sum of op bytes over ranks * 1e9 / wall_ns. | B/s | Publish: aggregate write rate, understated because wall includes evaluator wait. Evaluate: aggregate read rate of the evaluator ranks only. Browse and reap move 0 bytes. |
| `phases[].ops_per_s` | sum of ops * 1e9 / wall_ns. | ops/s | Attempts published, read, walked or removed per second across the job; in `reap` it is a round rate including barriers. |
| `phases[].stonewall_ns / exhausted_ranks` | stonewall = round(duration_s * 1e9); exhausted = ranks with ops whose ops ended before the stonewall. | ns / count | If every rank ended before `duration_s`, the phase is fixed work; ranks with no work in a phase never count. |
| `semantics[] close_to_open` | checked = seen observations of `publish`, `evaluate`, and verify's reread whose files were read + evaluate reads that found no receipt the same evaluator saw in publish + under `payload=blob` each refresh's `CURRENT` read; violations = those with a short, missing, changed file or a vanished receipt, and refreshes whose `CURRENT` was missing or named no attempt or not the publisher's last. | count | Any violation on a mount that promises it (local, Lustre, NFS without nocto) fails the run with exit 4. |
| `semantics[] visible_within_timeout` | checked = publish-phase observations; violations = receipts not seen by the evaluator's deadline. | count | Never promised, so late receipts are reported and never fail the run. |
| `semantics[] no_estale` | Held reads, an evaluator's or a holding publisher's, one violation per ESTALE. | count | Promised only on local filesystems; on NFS and Lustre it is a measurement. |
| `raw docs r<rank>-<phase>.json` | Evaluators: `estale`, `faults` per phase; browse `walks`, `missed`, `listed_twice`; reap `listed_twice`. Publishers: reap `enotempty`, and under `reap_holder=same_node` also `held_reads`, `silly_renamed`, `leftovers`, `estale`, and `faults`. | count | `missed` or `listed_twice` above 0 means a listing was wrong, and a publisher's `enotempty` above 0 means a reaper left attempts behind. `estale` counts ESTALE errors, which are expected on NFS and do not fail the run. `faults` counts storage errors and failed closes by syscall and errno. Any errno but ESTALE, and in `publish` and `evaluate` the ENOENT of an open, fails the run with exit 4 after the checks, and a failed close always does. |
| `phases[].hazards.leftovers (reap)` | `enotempty` = sum of the publishers' removals that met ENOTEMPTY or EBUSY; `silly_renamed` = `.nfs` names holding publishers found left; `witness` = the first such removal, with its first leftover; `fallbacks` and `retries` are 0. | count | Only with `reap=true`. Never fails a run. `enotempty` equal to the attempts reaped with `silly_renamed` above 0 means a reaper on the readers' node leaves every attempt behind until they close. |

## Workloads it characterizes

- **Agent research swarms publishing attempts.** Each attempt (code, results) is published as a tree with a receipt written last, and evaluators on other hosts wait for the receipt and score the attempt.
- **Evaluation herds.** Many evaluators polling and reading freshly published attempts; `evaluators` and `poll_interval_ms` set the herd size and polling rate.
- **History browsing and garbage collection under readers.** `browse` walks the attempt history with negative lookups; `reap` deletes trees other hosts hold open.
- **Trainers handing new weights to many readers.** `payload=blob` publishes one file per attempt behind a `CURRENT` pointer renamed into place, and each evaluate op refreshes the pointer and reads the file it names.
- **Evaluation runs with one directory per task instance.** `layout=wide` keeps every publisher's attempts in one shared directory, so publishers create and rename in directories they share.
- **Artifact or checkpoint directories committed by a marker file (inferred).** Same write-tree-then-commit-marker pattern as output dirs closed by a success or index file; inferred, the code does not name it.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks, the `launch.ranks_per_node` of the shipped Slurm site profile.
- Defaults otherwise: 1000 files, 64 MiB tree, one directory, 4 attempts, `durability=close`, `cache=cold`, `duration_s=300`, `timeout_s=90`, `poll_interval_ms=0`, `cross_node`, `layout=nested`, `key_dirs=1`, `history_attempts=0`, `payload=tree`.
- The default `evaluators=null` takes 2 here, ranks 247 and 255, the highest rank of the last two nodes. The example also uses 96, the 0.6 x publishers ratio a param docstring names; no shipped plan or profile sets it.
- Bytes per publish op = 67,108,864 tree + 151,105 receipt = 67,259,969 B. The receipt size comes from `tree_sizes(1000, 64 MiB, lognormal, 0)` with 128-hex blake2b digests.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Publishers (default, 2 evaluators) | 256 - 2 | **254** |
| Publish ops | 254 x 4 | **1016** |
| Files created in publish | 1016 x (1000 data + 1 MANIFEST); plus 2 mkdir and 2 rename per op | **1,017,016 files, 2032 mkdir, 2032 rename** |
| Bytes written in publish | 1016 x 67,259,969 B | **about 68.3 GB (63.6 GiB), all kept on the target until teardown or reap** |
| Attempts each evaluator judges in publish | (254 - 7 same-node publishers) x 4 | **988; visible_within_timeout checks 1976** |
| Untimed reread after publish | 2 x 988 x 67,259,969 B | **about 132.9 GB** |
| Evaluate reads | 1016 attempts round robin over 2 evaluators | **508 per evaluator, about 68.3 GB** |
| Untimed reread in verify | 2 x 988 x 67,259,969 B | **about 132.9 GB, every attempt each evaluator saw, read once more by path with digests** |
| close_to_open checked (all seen) | 1976 + 1016 + 1976 | **4968: the looks seen in publish, the evaluate reads, and verify's rereads** |
| Publishers / ops with evaluators=96 | 160 publishers (5/node) x 4 | **640 ops, about 43.0 GB written** |
| Untimed reread with evaluators=96 | 96 evaluators x (155 cross-node publishers x 4) x 67,259,969 B | **59,520 attempt rereads, about 4.0 TB across the job (4.003e12 B)** |
| Evaluate reads with evaluators=96 | 640 over 96 evaluators | **5 to 7 per evaluator (checked with assign_attempts)** |
| Per-publisher rate below which the 300 s stonewall cuts publishing | 3 x 67,259,969 B / 300 s | **about 0.67 MB/s per publisher. Below it the first 3 attempts take 300 s, so the 4th never starts.** |
| Per-publisher rate below which publish is no longer fixed work | 4 x 67,259,969 B / 300 s | **about 0.90 MB/s per publisher. Below it a publisher's window passes 300 s.** |
| Aggregate publish rate needed for no late receipts with `duration_s=null` | 68,336,128,504 B / 90 s | **about 0.76 GB/s** |
| Publish ops needed for a p99 | 100 / 4 attempts | **25 publishers or more; 1016 and 640 ops here, so p99 exists** |

What scales with node count: publishers, publish ops and bytes grow linearly; each evaluator's judged set (and its untimed reread) grows with the publishers on other nodes. What contends: all publishers create 1000 files per op in their own `p<rank>` directories on one filesystem, while evaluators busy-poll MANIFEST opens with no sleep at the default `poll_interval_ms=0`. A publish p50 of T means one publisher put a 64 MiB, 1000-file tree plus receipt in place in T while the rest did the same; 64 MiB / T is one publisher's rate. Publish `throughput_bps` X GB/s is about X/32 per node, but understated, since wall includes the evaluator wait. Evaluate throughput reflects only the evaluator ranks (2 clients at evaluators=2), not 32 nodes reading. Below about 0.90 MB/s per publisher, a publisher's 4 attempts outlast 300 s and publish no longer counts as fixed work. The stonewall stops a publisher's 4th attempt only below about 0.67 MB/s. None of these are measurements.
