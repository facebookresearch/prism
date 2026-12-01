# swarm.checkout: git worktrees on one shared hub

Experimental: the params, metrics, and record fields of `swarm.checkout` may change in a later release. Experimenter ranks fork, commit, and remove git worktrees of one shared bare repository under one flock, while reader ranks on other nodes read the commits assigned to them back as a training job would.

The [benchmark page](../../src/prism_bench/scenarios/docs/swarm.checkout.md) is the reference for running this benchmark.

## What it measures

The time for an agent to fork a git worktree from one shared hub repository, commit new files to it, and remove it, with each worktree add and git remove serialized behind one exclusive flock on `hub.lock`. It also checks that a reader on another node sees the branch tip and file bytes that were committed (close_to_open), and that the flock really excludes concurrent git adds (flock_exclusion).

**One op:** one experiment's worktree add attempt, commit, check, or worktree remove; in phase `fork`, one experiment's worktree add attempt that took the hub lock, whether git added the worktree or failed on a competing add

- fork op: flock(LOCK_EX) on the held fd of `hub.lock`, then a `git --git-dir=<workdir>/repo.git worktree add --quiet -b exp/r<r>-<n> <workdir>/exp/r<r>-<n> <parent>` child process, then flock(LOCK_UN). The parent is `main` for the first experiment and the rank's last experiment whose add worked after that. The wait for the lock is inside the op, and the record splits each op into that wait and the hold after it (`hazards.lock_wait`). The flock call waits in the kernel with no bound, and `duration_s` does not end it, because the stonewall is checked only between ops. An add that git fails on another git's lock file or half-made worktree still completes its op, so it counts in `ops` and in the latency, and the rank goes on without that experiment. An add whose lock call meets a storage error fails its op and counts in `errno_counts` instead.
- commit op: `git reset --quiet --soft <parent branch>` (from the 2nd experiment on), makedirs `agents/`, then for each of `files_per_commit` files open(O_WRONLY|O_CREAT|O_EXCL, 0644) of `agents/.l<j>.tmp`, write the whole payload, apply `durability` (close by default), rename to `agents/l<j>`, then `git add agents` and `git commit --quiet --message=<branch>` child processes. No lock. Bytes counted = files_per_commit * file_size.
- read op (reader ranks only): a `git rev-parse <branch>` child process against the hub, then a whole read of every committed file `exp/r<e>-<n>/agents/l<j>` from the worktree: open(O_RDONLY), read in 1 MiB calls until one returns 0, close. Bytes counted = bytes read.
- remove op: flock(LOCK_EX), a `git worktree remove --force <tree>` child process, flock(LOCK_UN). When git exits by itself and its one line is the worktree's `failed to delete '<tree>': Directory not empty`, the op goes on after the unlock: it samples leftovers and holders (in the rank's first 10 such removes, scanning /proc), then runs `shutil.rmtree` with up to 5 retries 1 s apart, and after each one only an lstat that gives ENOENT counts the directory as removed. That fallback is inside the op but outside the lock.
- fork and remove report 0 bytes. The whole-tree checkout that git writes into each worktree (num_files files, total_bytes bytes) is not counted.
- Every git command is a child process that the rank starts in a new session and waits for, so inside an op its start, its run, and its exit count in that op. Setup, the commit id sharing after t1, and verify run git too, untimed. Git gets no global or system config and runs in the C locale.
- The last `readers` ranks (default 1) read and the others are experimenters, one simulated agent each, in the rank's own process. Experiment n of rank r is branch `exp/r<r>-<n>` with its worktree at `<workdir>/exp/r<r>-<n>`, where `<workdir>` is `<target>/prism-<run_id>`.
- Under `placement=cross_node` (default) a reader checks only experimenters on another node. Each checked experiment goes to one of those readers, round robin. At 2 nodes of 4 ranks with 1 reader, rank 7 checks the 16 experiments of ranks 0 to 3, and no reader checks ranks 4 to 6.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: git worktrees on one shared hub](figures/map/swarm.checkout.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: git worktrees on one shared hub](figures/story/swarm.checkout.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: git worktrees on one shared hub](figures/seq/swarm.checkout.svg)

## Runs on

**CPU.** CPU and storage only. Every op is POSIX file calls plus git child processes. There is no GPU or torch code path.

- `git` on PATH, the only declared requirement.
- No torch, GPU, fio, conda, root, or direct_io. All file IO is buffered (`IoMode.BUFFERED`).
- A world size above `readers` (at least one experimenter), else exit 2 `context_conflict`.
- With readers and the default `placement=cross_node`, the job needs at least 2 nodes, else exit 2 `context_conflict`. Separately, any multi-node job, with or without readers, exits 2 when any rank's target has a node-local filesystem type (`LOCAL_FS` in `src/prism_bench/scenarios/coord.py`). The code checks only the filesystem type. It does not check that all nodes mount the same target.
- A mount that supports flock(2). ENOSYS, EOPNOTSUPP, ENOTSUP, or ENOLCK before any lock call of the rank worked fails the run with `io_error`.
- Git runs with global and system config off, LC_ALL=C, auto maintenance and gc off, and none of the caller's GIT_ variables except the remote ones: GIT_SSH, GIT_SSH_COMMAND, GIT_SSH_VARIANT, GIT_SSL_CAINFO, and GIT_SSL_CAPATH.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | check_world; readers work out their assigned (experimenter, n) pairs. Rank 0 builds the seeded tree `src` (num_files files, total_bytes, lognormal sizes) and commits it to the new bare `repo.git` as `main`. Barrier. Each experimenter opens and keeps an fd on `hub.lock` (O_RDWR\|O_CREAT) and makes all its seeded commit payloads in memory. |  |
| 2 | `fork` | timed | Per op, one add attempt: lock wait + flock(LOCK_EX) + `git worktree add` (checks out the whole tree) + flock(LOCK_UN). An add that git fails on a competing git is still an op. | Before t0, each node with an experimenter lists repo.git and stats its files and hub.lock. Every phase uses cache=as-is and measures residency without evicting pages. |
| 3 | `commit` | timed | Per op: `git reset --soft` from the 2nd experiment on, makedirs, create+write+durability+rename of each agent file, `git add`, `git commit`. No lock. | Before t0, each node with forked worktrees lists the worktrees its experimenters forked, their admin entries, and repo.git/objects, which holds only the seed objects. It also lists repo.git/logs and repo.git/refs/tags. It stats the files in those directories, the worktrees' branch refs, and repo.git/config. When present, the node lists repo.git/hooks and stats its files. It also stats repo.git/info/exclude if present. After t1 the runner closes any fds deferred under durability=none. Then _share_commits runs `git rev-parse HEAD` per committed experiment and, with readers, gathers and broadcasts the commit ids. |
| 4 | `read` | timed | Reader ranks only, when readers > 0. Per op: `git rev-parse <branch>` on the hub + whole read of each committed file in the worktree. | Before t0, each reader's node stats the assigned experiments' committed files and loose branch refs, plus repo.git/config and repo.git/HEAD. It lists repo.git/refs/tags and the empty repo.git/objects/info directory. The info lookup passes through repo.git/objects without scanning the objects. If a git older than 2.31 packed refs during commit, the node also stats repo.git/packed-refs. The phase then still runs, cache.missing counts each loose ref whose stat raised ENOENT, and missing_first names the first. Inside the window but outside the op span, the reader lstats the branch's loose ref after a rev-parse that named an unknown revision, and reads a file again after any storage error except the ENOENT of its open. After the window, each rank keeps a raw read doc. Experimenters record zero reads there. |
| 5 | `remove` | timed | Per op: lock wait + flock(LOCK_EX) + `git worktree remove --force` + flock(LOCK_UN), and when git's one line is the worktree's `Directory not empty`, after the unlock, the leftover and holder sampling and the rmtree retries (up to 5 waits of 1 s). | Before t0, each node with forked worktrees lists its own worktrees and all of repo.git/worktrees and repo.git/refs. It lists repo.git/objects/info too. It stats their files plus hub.lock, repo.git/config, repo.git/HEAD, and any repo.git/packed-refs left by commit. Each git worktree remove lists all worktrees and resolves the branch of each, so a node's preparation grows with the experiments of the whole job. The keep_raw of remove_retries, remove_fallbacks, leftovers, and holders runs inside the phase window after the ops loop, also when an op raises, and only stores the raw doc in memory. Rank 0 writes r<rank>-remove.json, also when an op of remove raises on that rank, in a run that loses no rank. |
| 6 | `verify` | untimed | Each experimenter reads every committed file back from the hub with one `git cat-file --batch`. Rank 0 runs `git fsck --connectivity-only` and `git for-each-ref refs/heads/exp/` and compares each branch tip with the recorded commit. The checks are recorded, and a hub error is raised only after they are recorded. |  |
| 7 | `teardown` | untimed | Each experimenter closes its fd of `hub.lock`. After a passing run the runner removes the workdir, with every worktree that remove did not reach. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency.p50_ns / p99_ns` | Nearest-rank percentile over all ranks' pooled op spans (clock read on op entry to clock read on exit). p50 needs 2 samples and p99 needs 100, else null. | ns | Lower is better. A fork sample is one add attempt, an add that failed on another git included. For fork and remove this includes the time queued on the one hub lock, so it grows with the number of experimenters. A remove's fallback deletion runs after the unlock, so it adds to that remove only. The dashboard headline is fork p50. In a small job, such as 7 experimenters of 4 experiments (28 forks), p99 is null. |
| `phases[].ops_per_s` | sum(ops over ranks) * 1e9 / wall_ns, where wall_ns = max over ranks of (t1 - t0) of the phase window. | ops/s | Higher is better. In fork the ops are add attempts, and the worktrees added are the `checked` of `flock_exclusion` less its `violations`, or every attempt when `semantics[]` holds no `flock_exclusion`. In fork and remove the adds and git removes run one at a time behind the lock, so this is about 1 / (mean time the lock is held), a rate for the whole job that more nodes do not raise (inferred from the lock). In commit it is the combined rate of all experimenters. In read it is the rate of the reader ranks only. |
| `phases[].throughput_bps` | sum(bytes over ranks) * 1e9 / wall_ns | B/s | Not a useful bandwidth number here. It is 0 for fork and remove, and for commit and read it counts only the small agent files (default 8 KiB per op), not git's writes. |
| `phases[].stonewall_ns, exhausted_ranks` | stonewall_ns = round(duration_s * 1e9). exhausted_ranks counts the ranks with work whose ops ended before the stonewall. | ns, ranks | When every rank ends before duration_s, the phase is fixed work. When some ran out early while others ran on, the phase ran below full load for part of the time. Readers in fork, commit, and remove and experimenters in read have no work there, so they never count. |
| `semantics[] close_to_open` | checked = reads judged; a read with a file that a storage error left unread, one other than ENOENT from its open in the op and again when read once more, is left out unless it shows a violation. A read whose tip an unknown revision left untold, its loose ref found or its lstat failed, is left out unless a file shows a violation. violations = reads where the hub tip != the recorded commit, a committed file is missing (its open raised ENOENT), a file read whole is not its seeded bytes, or the bytes a read got before an error are not a start of them. The example names the file, as `read 0 of <tip>: <path> is short or wrong`. | count | Must be 0 where it is promised (local, Lustre, NFS without nocto), or the run fails with exit 4. Present only when readers > 0. |
| `semantics[] flock_exclusion` | checked = adds that ran under the lock. violations = adds that failed with another git's `.lock': File exists` or another worktree's admin dir in git's message. | count | Must be 0 where it is promised (local, Lustre with `flock`, NFS without nolock or local_lock=flock\|all). 0 shows only that no collision happened while the lock was held. It does not prove that the lock excludes. Present only when two or more experimenters made adds or an add failed on another git's lock file or worktree, since one experimenter's adds never overlap. |
| `r<rank>-remove.json remove_retries, remove_fallbacks` | Per-rank counts: rmtree fallbacks after git's lone `Directory not empty` line for the worktree, and the 1 s retries before the directory went away. | count | Should be 0 on local filesystems. A nonzero count on NFS points to silly renames or lazy deletes. Sum over ranks for the job total. |
| `phases[].hazards.lock_wait (fork, remove)` | Each add or remove whose lock calls met no storage error is split at the return of its `flock(LOCK_EX)`: the wait from the op's start to that return, and the hold from it to the op's end, pooled over the experimenters. A remove's fallback deletion counts in its hold, though it runs after the unlock. | ns | Shows how much of a fork or remove latency is queueing on `hub.lock` and how much is the git work under it. No mount promises a wait, so it never fails a run. |
| `phases[].hazards.leftovers (remove)` | `fallbacks` and `retries` = the sums of every experimenter's `remove_fallbacks` and `remove_retries`; `silly_renamed` = the `.nfs` names among their leftover samples; `witness` = the first sample, by rank; `enotempty` is 0. | count | Never fails a run. A nonzero `fallbacks` with `silly_renamed` above 0 points to NFS silly renames of files a process still held in the worktree. |
| `phases[].cache.residency_before_pct` | Percent of the prepared file bytes resident in the page cache before the phase. The record uses the first node, in rank order, whose sample_files is above 0 or None, if there is one. When every such node gives a percentage, residency_min_pct and residency_max_pct give the lowest and highest among them. | % | cache=as-is in every phase: measured only, nothing is evicted, so a commit or read may hit pages that an earlier phase left on the node. |

## Workloads it characterizes

- **Agent research systems with one git hub per project.** The benchmark page describes agents that fork each experiment as a worktree of a shared bare repo, commit before launch, and have a training job on another node read the commit.
- **Training-job launch from committed code.** The read phase is the job on another node that resolves the branch tip and reads the committed files. A stale tip or a short file means the job trains on the wrong code.
- **Multi-agent coding swarms and developer worktree use on shared home or project mounts (inferred).** The workload is many concurrent `git worktree add/commit/remove` calls on one repo, a pattern of coding agents and of CI that shares one clone. The code does not name these.
- **Lock-serialized metadata-heavy small-file churn (inferred).** Each fork creates a whole tree of num_files files and each remove deletes it, behind one global flock, so the numbers show metadata create/unlink cost plus the cost of handing a lock between clients.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, the `launch.ranks_per_node` of the shipped Slurm site profile, so 256 ranks. All other params are at their defaults: readers=1, experiments_per_rank=4, files_per_commit=2, file_size=4096, num_files=1000, total_bytes=64 MiB, placement=cross_node, duration_s=300.
- The readers are the last ranks, so rank 255 on node 31 reads. Under cross_node it judges only experimenters on other nodes.
- Every experiment finishes before the 300 s stonewall and no add collides. op_range keeps one deadline per rank, set when that rank enters the phase, and checks it only before op indices 1 to experiments_per_rank-1. An op that already started, lock wait included, always finishes. If the 1020 serialized adds take under 300 s in total (one lock-held add averaging under 300/1020, about 0.29 s), no rank is cut. That is a sufficient condition, not a necessary one: a rank starts its 4th add once its 3rd ends, so with a round-robin lock handoff the cut starts only when about 3 x 255 adds exceed 300 s, near 0.39 s per add (inferred; flock gives no fairness promise).
- The preparation counts assume loose git objects and refs, six admin files per forked worktree, and one more admin file (COMMIT_EDITMSG) after commit. They include the 14 sample hooks from git 2.53's default template in repo.git/hooks. The fork phase writes no branch reflogs on git 2.53, so before commit repo.git/logs holds only the seed's two reflogs.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks / experimenters / readers | 32 x 8; 256 - 1; 1 | **256 / 255 / 1** |
| Experiments (fork, commit, remove ops each) | 255 x 4 | **1020** |
| Serialized critical sections on hub.lock | 1020 adds + 1020 removes | **2040** |
| Files checked out into worktrees (uncounted) | 1020 x 1000 | **1,020,000 files** |
| Cut point of the fork stonewall (sufficient bound / round-robin estimate) | 300 s / 1020 adds; 300 s / (3 x 255) adds | **about 0.29 s / about 0.39 s per lock-held add** |
| Worktree bytes git writes (uncounted, also peak space) | 1020 x 64 MiB | **65,280 MiB, about 63.75 GiB** |
| commit bytes counted | 1020 x 2 x 4096 B | **8,355,840 B, about 7.97 MiB** |
| Experimenters no reader judges (node 31) | ranks 248-254: 7 ranks x 4 | **7 ranks, 28 experiments not read** |
| read ops, all on one reader (close_to_open checked) | 248 x 4 | **992** |
| read bytes counted | 992 x 2 x 4096 B | **8,126,464 B, about 7.75 MiB** |
| Timed git child processes | fork 1020 + commit 255 x (2 + 3 x 3) + read 992 + remove 1020 | **5837** |
| Untimed file stats before commit, read, and remove | commit = 1020 x (1000 tree files + .git + 6 admin files + 1 branch ref) + 32 x (1000 blobs + 2 trees + 1 commit + 2 config and exclude files + 14 sample hooks + 2 reflogs). read = 992 x (2 agent files + 1 branch ref) + 2 hub files. remove = 1020 x (1000 tree files + .git + 2 agent files) + 32 x (1020 x (7 admin files + 1 branch ref) + main ref + 3 shared files). | **1,060,832 before commit, 2,978 before read, 1,284,308 before remove** |

None of this is a measurement. What grows with node count: experimenters, fork and remove queue depth on the one lock, and the reader's serial read work. What contends: one flock and the hub's `repo.git/worktrees` and refs (fork, remove), and the shared object store (commit, which has no lock). A fork or remove ops_per_s of X is a rate for the whole job set by the lock handoff and by one git worktree add. Do not divide it by 32. Expect fork p50 to grow about with the experimenter count times the lock-held time. For commit, combined ops/s of X means about X/32 per node. For read, ops/s is one reader's serial rate. If the reader's ops average over about 0.30 s (300/992), read stops at the stonewall and close_to_open checks only a prefix. An op that started before the stonewall still waits for the lock, so the fork or remove wall can run well past duration_s.
