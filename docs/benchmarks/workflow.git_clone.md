# workflow.git_clone: Every rank checks out a whole repo

Rank 0 commits a seeded source tree into one packed bare repo, untimed. Then every rank runs `events` timed git child processes: by default each one a real `git clone --no-hardlinks` of the whole tree, or one `git reset --hard` in a worktree added in setup, or under `mode=status` one `git status --porcelain` in a clone made in setup. Verify hashes every checked-out file against the tree manifest.

The [benchmark page](../../src/prism_bench/scenarios/docs/workflow.git_clone.md) is the reference for running this benchmark.

## What it measures

Wall time of one complete git checkout onto the storage under test, git's own process start included, while many ranks check out at once from one shared repo. In clone mode one op copies every file of the shared repo's objects directory, the one pack among them, into the clone's `.git/objects`, the pack into `objects/pack` (about the tree's size, since the seeded bytes do not compress), and then creates the `num_files` tree files, whose contents git reads from that fresh copy, not from the shared pack. In worktree mode the checkout reads the shared pack directly. The headline is `latency.p50_ns`, and lower is better.

**One op:** one checkout of the whole tree: one `git clone --quiet --no-hardlinks <repo> rank<r>/clone<i>` (mode=clone) or one `git -C rank<r>/wt-r<r>-<i> reset --hard --quiet` (mode=worktree), run as a child process. Under `mode=status` one op is instead one git status of a populated worktree: one `git -C rank<r>/st<i> status --porcelain`.

- PRISM never makes the file calls under the target itself. The op is a child `git` process, the binary that setup resolved on `PATH`, run by its full path with `-c core.hooksPath=/dev/null -c checkout.workers=<checkout_workers>`, started by `subprocess.Popen(..., start_new_session=True)` after two `os.pipe()` calls and two reader threads of the rank that drain git's stdout and stderr. The span ends after `os.waitid(P_PID, pid, WEXITED|WNOWAIT)` returns and the readers finish, bounded by `_DRAIN_S` = 1 s.
- The op's bytes are the tree's payload, the sum of the manifest's file sizes, the same for every op, and 0 with `repo_url` or under `mode=status`. Git's own object bytes (the pack copied into each clone, the index) are not counted.
- In clone mode `git clone --no-hardlinks` copies every file of the shared repo's objects directory into the clone's `.git/objects`, and the checkout reads that copy: the fault matrix records that git names the clone's own copy of the pack, under `rank0/clone0`, when the shared one is corrupted.
- Without `repo_url`, git runs in an environment PRISM builds: of the caller's variables only `LD_LIBRARY_PATH`, `LD_PRELOAD`, those starting with `PRISM_NC_`, and `PRISM_CHILD_GROUPS` when the local scheduler sets it, then the rank's `PATH`, `HOME` set to `rank<r>/home`, which no step makes, `LC_ALL=C`, `TZ=UTC`, `PYTHONHASHSEED`, and `PYTHONNOUSERSITE=1`. With `repo_url`, git keeps the caller's environment less every `GIT_` variable but the SSH and SSL ones, so it finds the caller's keys. Both add variables that turn off global and system config and prompts, and turn off automatic maintenance and gc through `GIT_CONFIG_COUNT` and `GIT_CONFIG_KEY_<n>`, which only git 2.31 and later honors. An older git ignores them.
- Params that change what is measured: `mode` (clone, worktree, or status), `index` (fresh or stale, only with mode=status), `num_files` (1000), `total_bytes` (64 MiB), `files_per_dir` (1000), `size_distribution` (lognormal), `events` (5 ops per rank), `checkout_workers` (1, which git uses only for 100 or more files, and which mode=status rejects), `cache` (as-is by default, cold, warm), and `repo_url` (clone a remote repo instead, with bytes 0 and no verify).
- Under `mode=status` each rank clones the repo into `rank<r>/st0` in setup, one worktree per event under `cold`, with index version 2. Setup sets every tracked file's times 10 s back and runs `git update-index --refresh`, so every index entry matches its file. `index=stale` then moves every file's times 1 s forward, so no entry matches and each status must read and hash every file. Setup reads each index back and fails with `scenario_error` (exit 4) when its entries are not in the state `index` asks for. The op runs with `GIT_OPTIONAL_LOCKS=0`, so git never rewrites the index, and its raw doc `r<rank>-status.json` holds `entries` and `matched`.
- Params that do not change the timed op: `seed` (payload bytes), `keep`, `source_dir` (reuse a tree, which must match its manifest exactly), and `durability`, which git ignores. The record's durability is null.
- At the defaults the tree is one directory, `d0000/`, of 1,000 files `f00000000` to `f00000999` (files_per_dir=1000). Their lognormal sizes, seed 0, run from 1,993 bytes to 637,843 bytes (file 557), with a lower median of 41,829 bytes. 695 of the 1,000 are smaller than the 67,108-byte mean (worked out by running `tree_sizes(1000, 67108864, "lognormal", 0)`).

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Every rank checks out a whole repo](figures/map/workflow.git_clone.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Every rank checks out a whole repo](figures/story/workflow.git_clone.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Every rank checks out a whole repo](figures/seq/workflow.git_clone.svg)

## Runs on

**CPU.** CPU only. There is no GPU or torch code path. Each rank is one PRISM process that starts one git child process per op, and git does ordinary file I/O on the target.

- `git` on PATH: the scenario declares `requires = {"git"}`. `mode=status` needs git 2.15 or later, which honors `GIT_OPTIONAL_LOCKS=0`. Verify fails a run whose status rewrote an index.
- No torch, GPU, fio, conda, root, or O_DIRECT. Setup writes the tree with buffered writes.
- Under `cache=cold`, a node page-cache drop: per-file `posix_fadvise(DONTNEED)` with residency retries, after the site's `cache_drop` hook, run once per node, when the site has one. The record says `drop_method: hook` when the hook ran, else `fadvise`.
- With more than one node, a target that every node mounts, since every rank clones the one `repo.git` that rank 0 wrote.
- With `repo_url`, network reach to the remote repo. `repo_url` with `mode=worktree` or with a `cache` other than as-is is rejected with exit 2.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Untimed. Rank 0 builds the seeded tree `<target>/prism-workflow/<run_id>/src` (buffered writes, fsync per file only under cold) and its manifest `src.manifest.json`, checks the manifest, commits the tree into the bare `repo.git` with `git init`, `add` and `commit`, and repacks it into one pack with `git repack -a -d`, each a git child process of rank 0. Under cold, outside mode=status, it also commits `events/repo<i>.git` for each event after the first. Under mode=worktree rank 0 then runs `git worktree add --no-checkout --detach` once per rank per event, one at a time. All ranks then meet at a barrier, make `rank<r>/`, reload the manifest and walk the tree against it. Under mode=status each rank then clones its worktrees and sets their index state, as above. Last, each rank lists every repo, or under mode=status its worktrees, to name their regular files for cache preparation. Setup fails at a directory that either walk cannot list, with `io_error` (exit 4) for a repo directory. | All of it is outside any span. `setup_ns` records its duration. |
| 2 | `prepare` | untimed | Untimed. The runner brings the named repo files to the phase's cache policy: as-is only stats them, cold runs the site's `cache_drop` hook once per node when there is one, then always fadvises every file with `DONTNEED` and retries while residency stays above 1 percent (no retry starts 30 s or more after the first fadvise pass ended), warm reads them. The ranks on a node split the union of their lists, the node's lowest rank measures residency, then all ranks meet at a barrier and a final agreement. | Outside the phase window, before `t0`. |
| 3 | `clone (or worktree, or status)` (op: one git checkout of the whole tree) | timed | A phase named after `mode`, kind MEASURED, `events` iterations, no stonewall. Window: each rank reads `t0`, runs its ops back to back, and reads `t1` when `run_phase` returns. Op span (`rec.op(payload)`, or `rec.op(0)` under mode=status): from pipe creation through Popen, git's full run, its exit (waitid without reaping) and the drain of its output, up to 1 s for a process that still holds the pipes. Under the local scheduler the span also covers a `/proc/<pid>/stat` read and the `touch` of the group record. Under mode=status the op is one `git -C rank<r>/st<i> status --porcelain` with `GIT_OPTIONAL_LOCKS=0`. | Inside the window but outside every op span: the SIGKILL of git's process group, the reap with `wait4`, which returns git's CPU time, and the `/proc` scan until the group is empty, the reap and the scan together bounded by `_REAP_S` = 2 s. These lower `ops_per_s`, not latency. The phase's `child` record, summed from those reaps and the rank's `/proc/self/io` readings around the phase, is kept after `t1`. |
| 4 | `verify` | untimed | Untimed. Each rank reads every file of each of its `events` checkouts with `os.open` and 1 MiB `os.read` calls, compares its blake2b with the manifest, and walks the checkout for unlisted files, skipping the top-level `.git`. In clone mode it then reads each clone's `.git/HEAD` and its copy of each file that setup read under the repo's `objects/`, the pack among them, and compares each size and blake2b with setup's digest of the repo's file of the same name. The checkout just wrote these files on the same node, so the reads may come from the node's page cache. Under mode=status the phase judged each status's output as the op ended, and verify checks that each index is byte for byte the one setup left, then checks each worktree the same way and each other file that setup digested under its `.git` against that digest. A status that printed a path, or a difference, fails the run with `verify_mismatch`. Skipped under `repo_url`. | Outside any span. `verify_ns` records it. |
| 5 | `teardown` | untimed | Untimed. Unless `keep=true`, each rank removes `rank<r>/`, and rank 0 removes `repo.git`, `events/`, and the tree and manifest it built, then each rank tries to remove the run directory once it is empty. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `latency.p50_ns` | nearest-rank median of every op span (t1 - t0 of `rec.op`) pooled over all ranks | ns | The typical time of one full checkout under the run's concurrency, git's process start included, or under mode=status of one status. Lower is better. It is the dashboard headline for this scenario, read at mode=clone. |
| `latency.p90_ns / p99_ns` | nearest-rank p90 and p99 of the same pooled spans, null below 10 or 100 samples | ns | Tail checkout time. A p99 of X is the nearest-rank 99th percentile: at least 99% of checkouts took X or less. At events=5, p90 needs at least 2 ranks and p99 at least 20 ranks. |
| `ops_per_s` | sum of ops over ranks * 1e9 / wall_ns, where wall_ns = max over ranks of (t1 - t0) | checkouts/s (statuses/s under mode=status) | Job-wide checkouts per second. Higher is better. It is the rate metric for workflow scenarios, and it includes the kill and reap time between ops. |
| `throughput_bps` | sum of op bytes (payload per op) * 1e9 / wall_ns | bytes/s | Tree payload checked out per second. It is not storage bandwidth. In clone mode git also reads the shared pack and writes a copy of it into each clone, so the storage writes about twice this rate. In worktree mode git writes no pack copy, and this rate is close to the bytes written (tree plus a small index). The CLI one-line summary prints op count, byte count, and GB/s and GiB/s from this rate, and no ops/s. |
| `data_pattern` | `seeded:<seed>; distinct<=<total_bytes>` without `repo_url`, `seeded:<seed>` under mode=status, null with `repo_url` | text | Every checkout writes the tree's bytes again, so at most `total_bytes` of the phase's bytes are distinct. On storage that deduplicates or compresses, `throughput_bps` can count up to ranks times `events` more bytes than the storage stored. A status writes no bytes, so mode=status records no bound. |
| `cache.residency_before_pct, residency_min_pct, residency_max_pct` | percent of the bytes of the named repo files (and workdir files) whose pages are resident in a node's page cache, measured in prepare over a seeded sample when there are more than 4,096 files: the first node's, then the lowest and highest over every node | percent | Under the default as-is, the repo may be warm on rank 0's node, where setup wrote it, and the other nodes' caches hold what they already held, so min and max can be far apart. A wide range means the pooled latency mixes cached and storage reads. |
| `child.user_us, child.system_us, child.io.rchar, child.io.wchar` | sums over the phase's git children, from each child's `wait4` resource use and from the rise of each rank's `/proc/self/io` around the phase less the rank's own reads and writes, summed over ranks; `children` equals `ops` | us / bytes | The op's latency less the children's CPU time is time git spent off the CPU, waiting for the storage or the scheduler. `rchar` and `wchar` are the bytes git's read and write calls moved, the pack read and the files written, the `.git` directory included. `io` is null off Linux, and `io_unknown` says why. |
| `straggler_ratio, timing_quality` | straggler_ratio is the largest rank window over the lower median window, and timing_quality is degraded when 100 * skew_bound_ns > wall_ns | ratio / label | Shows whether ranks ran evenly and started together. A large straggler_ratio means one rank's checkouts were much slower. |
| `plan aggregate over repeats` | a criterion reduces a metric over a cell's repeats with min, max, or the lower median | as the metric | `examples/plans/git-clone.yaml` judges `latency.p50_ns <= 30 s`, median of 3 repeats. |

**Caveats**

- At the default `cache=as-is`, the pack is page-cache warm only on rank 0's node, so one p50 pools that node's reads from memory with the other nodes' reads from storage. `cache.residency_min_pct` and `residency_max_pct` show the spread.
- Under `cache=cold`, every rank of a node reads the same pack for event i with no barrier between ops, so about one pack read per node per event is cold, not one per op.

## Workloads it characterizes

- **Developer and researcher task start.** The benchmark page says researchers and coding agents clone repos at the start of almost every task. One op is that clone.
- **Agent swarms with one worktree per agent.** mode=worktree puts every rank's checkout on one shared object store, as swarms that add one worktree per agent do.
- **git status after every edit.** The benchmark page says developers and agents run `git status` after every edit, and that git rereads every file when the files' times no longer match the index. mode=status times one such status with a matching or a stale index.
- **CI and batch jobs that check out code on each node at job start (inferred).** Many nodes fetch one repo at once with no barrier between ops. The code models this as concurrent full clones from one shared repo.
- **Small-file create bursts in general (inferred).** Each op creates `num_files` files (default 1000, mean file size 64 MiB / 1000 = 67,108 bytes, about 65.5 KiB, lognormal, so most files are smaller and a few much larger) plus git metadata. The result mixes create latency, small writes, and one large shared read.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, the `launch.ranks_per_node` of the shipped Slurm site profile, so 256 ranks (assumption).
- All defaults: mode clone, index fresh, num_files 1000, total_bytes 64 MiB, files_per_dir 1000, lognormal, events 5, checkout_workers 1, cache as-is, repo_url null.
- The seeded bytes do not compress, so the pack is about the tree's size, 64 MiB.
- num_files, total_bytes, and events are per-rank work (weak scaling): every rank checks out the whole tree.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| ranks | 32 nodes x 8 | **256** |
| timed checkouts | 256 ranks x 5 events | **1,280 ops (enough for p99, which needs 100)** |
| tree files created in checkouts | 1,280 x 1,000 | **1,280,000 files in 1,280 `d0000` directories, plus each checkout's `.git` files** |
| counted bytes | 1,280 x 64 MiB | **80 GiB (about 85.9 GB)** |
| bytes written by git, clone mode | per op, checkout 64 MiB + copied pack about 64 MiB, x 1,280 | **about 160 GiB, about 2x the counted bytes** |
| shared pack reads, clone mode | 1,280 whole-file reads of one 64 MiB pack, with one page cache per node | **at least 31 x 64 MiB = 1,984 MiB from storage under as-is (rank 0's node starts warm), more if nodes evict** |
| untimed setup (as-is) | rank 0 alone: build tree, commit, repack | **64 MiB tree + about 64 MiB of loose objects, repacked into one pack of about 64 MiB** |
| untimed setup (mode=worktree) | 256 x 5 `worktree add` runs on rank 0, one at a time | **1,280 adds. The benchmark page says setup time grows with the square of that count** |
| untimed setup (cache=cold) | 1 + 4 repos, each committed and repacked | **5 repos, about 5 x 64 MiB = 320 MiB of packs. Op i of every rank reads repo i** |
| untimed verify | every rank rereads its 5 checkouts, each clone's copied `.git/objects` included | **1,280,000 tree file reads and 1,280 copies of `.git/HEAD` and the objects files, about 160 GiB in all, half of it the copied packs** |

Ops, created files, and written bytes grow linearly with node count (weak scaling). What the ranks share: all 256 read one pack file, and all create files under one run directory, with no barrier between ops. A p50 of T seconds means one rank needs about T to get a working tree while the other ranks run their own checkouts. `ops_per_s` = X means about X/32 checkouts per second per node and X/256 per rank. `throughput_bps` = Y counts tree bytes only. In clone mode the storage writes about 2Y, and the pack reads come on top. With bytes per op fixed, a p50 that rises sharply from 1 to 32 nodes points at contention: file creates in the shared run directory, reads of the one pack, or aggregate writes (about 128 MiB per op in clone mode). These rows are arithmetic from defaults, not measurements.
