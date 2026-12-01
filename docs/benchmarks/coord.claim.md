# coord.claim: Ranks race to claim tasks by rename

Every rank tries to rename every task file of one shared queue into a claimed directory, a rename that finds the task gone is a lost race, and rank 0 then checks that each task has exactly one owner who knows it won.

The [benchmark page](../../src/prism_bench/scenarios/docs/coord.claim.md) is the reference for running this benchmark.

## What it measures

Whether rename(2) is exclusive across clients on a shared directory: when many ranks rename the same source name, exactly one succeeds and the rest fail with ENOENT. It also times each winning rename and counts claims per second over all ranks while the queue held tasks.

**One op:** one winning task rename

- One op is one os.rename(<workdir>/todo/s<j>/t<i:07d>, <workdir>/claimed/s<j>/t<i:07d>.r<rank>) that returns without error, timed alone between two clock reads. A rename that raises FileNotFoundError (ENOENT) is a lost race: it is not an op, adds nothing to ops or latency, and counts in errno_counts.
- Every op moves 0 bytes (`rec.op(0)`), so bytes and GB/s are always 0.
- Each rank's pass is every task of the queue (world_size x tasks_per_rank), sorted by (shard, name) and shuffled with `random.Random(rank)`, built in setup. Each rank tries each task once, in that order, and lists nothing during the phase.
- When a rank's pass tries every task, `end_at_last_op("ENOENT")` ends its window where its last winning rename ended. The renames it tries after that, which all lose once the queue is empty, still run, but they are cut from the window, errno_counts, and slow_ops. A rank that won nothing keeps only its first try in its window.
- Params: tasks_per_rank (default 100, the queue holds world_size x tasks_per_rank tasks), shards (default 1, task i goes to s<i % shards>), duration_s (default null, so no stonewall and the queue sets the work). With duration_s set, each rank checks the time before each rename after the first and stops once duration_s has passed since its loop began. The loop reads the clock before the first try.
- The judged property is `rename_exclusive`. A task with two claimed files (double win on storage), a task in both directories (a claim that left the task open to another worker), a task in neither directory (lost task), or a task whose recorded winners differ from the rank in its claimed name (double win reported to two ranks, or a lost reply) counts one violation. A task left only in todo/ that no rank won is not checked, since a `duration_s` stonewall can leave such tasks. `checked` counts every other task, so every task when the queue drained. The check's example names the first violated task by its path in `todo/s<shard>`, and the claimed files of the ranks that claimed or won it.
- Ranks do not wait for each other per op (`synchronized=False`). Setup is one agreed step across ranks, then the runner prepares the cache, meets at a barrier and an agreement, and each rank reads its own clock as t0.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Ranks race to claim tasks by rename](figures/map/coord.claim.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Ranks race to claim tasks by rename](figures/story/coord.claim.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Ranks race to claim tasks by rename](figures/seq/coord.claim.svg)

## Runs on

**CPU.** CPU only. Each rank is one PRISM process that calls os.rename itself. There is no GPU, torch, thread, or child process code path.

- `requires` is the empty set: no torch, gpu, fio, git, conda, root, direct_io or fsspec. The setup probe below tries O_DIRECT, but a mount that rejects it still runs.
- The scenario touches storage only through Python stdlib calls. In setup, every rank first runs target_info on `<target>`: it calls os.statvfs on it, then creates a probe file `<target>/.prism-direct-probe-<host>-<pid>-<8 hex>`, writes one 4 KiB O_DIRECT block to it, reads it back with O_DIRECT, and unlinks it. Then rank 0 alone calls os.makedirs and os.open(O_WRONLY|O_CREAT|O_EXCL, 0o644) + close (write_full writes nothing for empty content). The phase calls os.rename, verify calls os.scandir of each shard, and teardown calls shutil.rmtree. The runner also touches the queue in the untimed prepare step: each node's lowest rank walks the workdir, stats every file, and measures page-cache residency over them. The task files hold 0 bytes, so that measurement maps no page and reads 0.0.
- A multi-node job needs a target every node shares: if the job spans more than one node and any rank's mount is a local class (ext4, xfs, btrfs, tmpfs, zfs), setup raises ContextConflict (exit 2).
- One rank runs, but with no contention. The race needs 2 or more ranks, and a cross-client race needs ranks on 2 or more nodes.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Every rank first runs target_info on `<target>`: it reads /proc/self/mountinfo and calls os.statvfs, then creates a probe file `<target>/.prism-direct-probe-<host>-<pid>-<8 hex>`, writes one 4 KiB block to it with O_DIRECT, reads it back with O_DIRECT, and unlinks it. A local mount on a multi-node job then stops the run. Every rank builds its shuffled pass of (task, src, dst) paths, in memory. Rank 0 alone creates todo/s<j> and claimed/s<j> for each shard and then creates world_size x tasks_per_rank empty files, task i in shard i % shards, one at a time with open(O_CREAT\|O_EXCL) and close. | All of it. Nothing here is timed. Queue creation is serial on rank 0, so its cost grows with the queue size. |
| 2 | `prepare` | untimed | Cache policy is as-is, so nothing is dropped or read. The lowest rank on each node walks the whole shared workdir (todo/s<j> and claimed/s<j>), and stats every file it finds for its size. Then it measures their page-cache residency over every file up to 4,096 files and over a byte-weighted sample above that: each sampled file is stat-ed once for its owner and once for its size. The task files hold 0 bytes, so no page is mapped, no mincore runs, and residency reads 0.0. At 4,096 files or fewer, as in an 8-rank run of 800 tasks, the lead stats each file 3 times. Above 4,096 files, a queue of 0 bytes gives an empty sample, and the lead stats each file once. Then all ranks meet at a barrier, read the client and node counters, and agree that no rank failed. That agreement is the last collective before each rank's t0. | All of it. It is untimed, but it leaves each node's client with every task name just looked up before the timed renames. |
| 3 | `claim` (op: one winning task rename) | timed | Phase window: from `t0 = clock.now_ns()` on each rank to its last winning rename's end when its pass tried every task (`end_at_last_op`), or to the clock read after the loop when duration_s stopped it. Op span: exactly one os.rename(src, dst) between two clock reads. Only a rename that returns is recorded in ops and latency. | Inside the window but outside any recorded op: the lost renames before the rank's last win (their time to ENOENT goes to errno_counts and slow_ops only), the loop and its deadline clock read when duration_s is set, and appending the won task to the rank's list. After the window: the rank's renames after its last win, which still run but count nowhere. |
| 4 | `verify` | untimed | Each rank's `exchange` returns its list of won tasks, which the runner gives every rank's `verify`, and rank 0's `verify` lists every shard of todo/ and claimed/ with os.scandir. A name in claimed/ is a claim only when it is exactly `task_name(i)` and `.r<rank>` for a task and a rank of the run, so `t00000000.r0` and `t0000000.r00` are no claims. Rank 0 runs check_claim on the claims and records one `rename_exclusive` check, in a `finally`, so a listing that raises still has its claims judged. A promised violation fails the run with verify_mismatch (exit 4). A listing that faults or raises still keeps the names it returned: check_claim judges each task with a listed claim and each task two ranks won, leaves every other task unchecked, and the run fails with scenario_error (exit 4) unless a promised violation fails it with verify_mismatch, the listing's error after it. A name that is no claim, such as an NFS client's `.nfs` file, fails the run with scenario_error after the check is recorded. | All of it. |
| 5 | `teardown` | untimed | All ranks meet at a barrier, then rank 0 removes todo/ and claimed/. | All of it. |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].ops` | sum over ranks of winning renames, world_size x tasks_per_rank when the queue drains | claims | With the default (no duration_s) this is fixed by the queue size, so it says nothing about speed. Below the queue size means the stonewall cut the pass. |
| `phases[].ops_per_s` | ops x 1e9 / wall_ns, wall_ns = max over ranks of (t1_ns - t0_ns), each on its own clock, and each t1 is the rank's last win when its pass tried every task | claims/s (dashboard label) | Claims per second while the queue held tasks. Higher is better, but it can fall as ranks are added: every rank tries every task, so the losers' renames load the storage inside the window too. Do not read it as storage rename capacity. |
| `phases[].latency.p50_ns / p99_ns` | nearest-rank percentiles of the pooled winning-rename spans from every rank. Exact up to and including HISTOGRAM_THRESHOLD = 1,000,000 pooled samples. Above that, the top of the log-histogram bucket holding the nearest rank (at most 1/128 above the exact value) | ns | Lower is better, and p99 is the dashboard headline. A p99 of X is the nearest-rank 99th percentile: at least 99% of successful claims returned within X. Lost renames are not in it, so it describes only the winning side of each race. The pooled count is the queue size when it drains, so the exact method applies at or below 1,000,000 tasks; above that X is a log-histogram bucket's top, so the exact p99 is at most X. Check `latency.method`. |
| `phases[].errno_counts.ENOENT` | count of renames that raised FileNotFoundError and ended no later than the rank's last win, summed over ranks | lost races | The contention the claims met: each one is a rename that lost while the queue still held tasks. It leaves out the losses after a rank's own last win, so it is a lower bound. Expected by design and left out of the op-error gate and the op errors and slow op issues. |
| `contended rename rate (derived, not a record field)` | (ops + errno_counts.ENOENT) x 1e9 / wall_ns | renames/s | A lower bound on the contended rename rate inside the window: a rank's losses after its own last win are in no record field, though other ranks can still be claiming then. |
| `phases[].per_rank[].ops` | winning renames of one rank | claims | Each rank's share of the queue, about tasks_per_rank each when fair. A very uneven split means some clients win far more often. |
| `phases[].per_rank[].duration_ns` | t1_ns - t0_ns of one rank, ending at its own last win when the queue drained | ns | Which rank wins the last tasks is chance, so these windows can differ by more than a tenth of wall_ns and `prism report` can mark the phase imbalanced though every rank kept renaming to the end of its pass. |
| `phases[].straggler_ratio` | default (fixed work): max over ranks of duration / lower-median duration of ranks with ops, 0 ops counting 1.0. With duration_s and a rank that worked to it: max of lower-median ops / rank ops (0 ops counts 1.0) | ratio | 1.0 is even. With duration_s a rank that lost every race reads as idle (1.0), so read it beside per_rank[].ops. |
| `semantics[rename_exclusive]` | checked = tasks that left todo/, were won, or have a claimed file, violations = tasks failing check_claim, promised = property in the mounts' shared promises | tasks | Any violation is a bad result. A promised violation (local mounts only) fails the run with exit 4. An unpromised one (nfs, lustre, other) is recorded and the run still exits 0. NFS does not promise it because a resent rename the server already ran can tell the winner it lost (RFC 1813). |

## Workloads it characterizes

- **Filesystem work queues for batch pipelines.** Workers claim a task by renaming its file into a claimed directory. The benchmark page names batch pipelines.
- **Agent swarms sharing a task board.** Many agents pick tasks off one shared directory. The benchmark page names agent swarms.
- **Sweep and preprocessing shard assignment (inferred).** Hyperparameter-sweep workers or data-preprocessing jobs that hand out trials or shards through rename-claimed marker files follow the same pattern. Inferred. The code does not name these.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, the `launch.ranks_per_node` of the shipped Slurm site profile, so 256 ranks.
- Defaults: tasks_per_rank=100, shards=1, duration_s=null (drain the queue).
- A shared, non-local mount on every node.
- The drain point and the counted losses assume all ranks advance through their passes at the same speed. They were computed by replaying the code's sort and Random(rank) shuffles, not measured.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 x 8 | **256** |
| Tasks in the queue (empty files) | 256 x 100 | **25,600, all in todo/s0** |
| Files rank 0 creates serially in setup | one open(O_CREAT\|O_EXCL)+close per task | **25,600 (untimed)** |
| Untimed prepare stats | 32 node leads x 25,600 task files | **819,200 (untimed). With 25,600 files, more than 4,096, and 0 bytes in all, the residency sample is empty, so no file is stat-ed again and residency reads 0.0** |
| Bytes moved | rec.op(0) | **0** |
| Rename tries per rank | every task once | **25,600** |
| Rename tries total | 256 x 25,600 | **6,553,600** |
| Claims (ops) when drained | queue size | **25,600, about 100 per rank** |
| Lost races in all | 256 x 255 x 100 | **6,528,000** |
| Pass position where the queue is empty (lockstep) | max over tasks of min position over ranks | **try 1,104 of 25,600 (about 4.3 percent)** |
| Lost races in errno_counts (lockstep) | losses before each rank's own last win | **about 108,000. The other 6.4 million come after each rank's window and count nowhere** |
| Contended directories | shards=1 | **1 source dir + 1 destination dir shared by all 256 ranks** |
| Scaling | tries = R^2 x tasks_per_rank | **doubling to 64 nodes (512 ranks) gives 4x the renames for 2x the claims** |

ops_per_s is 25,600 claims over the longest rank window, which ends at that rank's last win, so it is not a per-node capacity and dividing it by 32 means little. Under the lockstep assumption each window holds about the first 4 percent of the rank's pass. The remaining renames run after it and are in no record field. Latency p50 and p99 cover only the 25,600 winning renames, all into one claimed directory. The verdict is the rename_exclusive check: 0 violations of 25,600 expected checked tasks. No performance number here is measured.
