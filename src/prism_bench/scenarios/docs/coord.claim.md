# coord.claim

## What it tests

`coord.claim` checks that when several clients try to take the same task by renaming its file, exactly one wins and knows that it won.

## Why it matters

A shared work queue on a filesystem often works by rename. A worker claims a task by moving its file into a claimed directory. This is only safe if one rename wins and the others fail cleanly. If two workers both win, a task runs twice. If a winner is told it lost, the task is never run. Batch pipelines and agent swarms can use this pattern.

## What it does

One op is one winning task rename.

- Setup on rank 0 creates a queue of empty task files, `tasks_per_rank` per rank (default 100), spread over `shards` directories (default 1) under `todo/`, untimed. Task i goes to shard i modulo `shards`. Setup also creates the empty shard directories under `claimed/`.
- Setup on every rank also makes a list of every task in the queue, sorted by shard and name, and shuffles it with the rank's own seed, untimed. That list is the rank's one pass, so the phase holds renames and no listing.
- One op is one successful rename of a task file into the claimed directory, under a name that carries the rank. A rename that fails with "not found" means another rank won the task, and it is not an op.
- Each rank tries each task of its pass once and then stops. It lists the queue at no point, because setup creates every task and both directories, so a rename fails with "not found" only when another rank moved the task. The run has one measured phase, `claim`.
- When a rank tries every task of its pass, its measured window ends at its last win. Once the queue is empty, every rename it still tries fails with "not found", so those tries measure a lookup of a missing name, not a claim. They still run, after the window, and they still count toward the checks. With many ranks most of a rank's pass comes after the queue empties, because every rank tries every task. A rank that won no task keeps only its first try in its window. A rank that `duration_s` stopped before the end of its pass keeps its window to `duration_s`, because the queue can still hold tasks then.
- The queue sets the work, because `duration_s` is null by default. With `duration_s` set, a rank also stops once that many seconds have passed since its phase began, and the tasks left stay in `todo/`. A rank checks the time before each rename.
- Rank 0 creates the whole queue in setup, one file at a time, while every rank claims tasks at once in the phase. So a large queue costs setup time, and a queue that lasts 300 s can take longer to create than the phase takes to claim it. That is why the default is fixed work.
- All ranks share the one queue.
- After the phase, rank 0 checks every task. A task claimed twice, a task in both directories or in neither, or a task whose winners are not exactly the rank in its claimed name, counts one violation. A task left in `todo/` with a claimed file would stay open to another worker after its claim was reported. A task left only in `todo/` that no rank won is no violation, because `duration_s` can stop the ranks before the queue drains. When the listing of a shard fails with a storage error, or raises, rank 0 still judges each task with a claimed file that a listing returned, and each task that two ranks won, which their own won lists show, and leaves unchecked each other task with no claimed file listed, since its claim may be one the listing did not return. A violation among the judged tasks fails the run with exit 4 and kind `verify_mismatch`, with the storage error after it, and otherwise the run fails with exit 4 and kind `scenario_error`, as `verify faults: listdir EIO 1, first listdir of /mnt/shared/prism/prism-r/claimed/s0 raised EIO; 1 of 2 directories, <n> of <n> tasks checked` (`test_claim_listing_failure_judges_the_claims_it_returned` in `tests/unit/test_coord.py`). The words count the listings and the tasks, each task left unchecked as skipped (`test_claim_cut_listing_alone_judges_only_listed_claims`). A listing that raises counts as skipped there, and so does each listing after it (`test_claim_verify_counts_each_listing_after_a_raise_as_skipped`).
- A name in `claimed/` that no rank's rename can make, one that is not `t<task>.r<rank>` for a task of the queue and a rank of the run, with the task's number padded with zeros to 7 digits and the rank's number without a leading zero, such as an NFS client's `.nfs` file, is not a claim. Rank 0 judges the other names, records the check, and then fails the run with exit 4 and kind `scenario_error`, as `verify: unexpected entries in claimed/: 1, first .nfs000123`.
- A double win is two ranks both told they won one task, so the task would run twice. A lost reply is a claimed task whose rank was told it lost. An NFSv3 client that resends a rename the server already ran can get one. This follows from the NFSv3 protocol (RFC 1813) and was not measured.
- Teardown removes the queue once every rank is done.

## Reading the results

- `semantics[]` holds one entry with `property` `rename_exclusive`. `checked` is the number of tasks that left `todo/`, were won, or have a claimed file, every task when the queue drained, and `violations` the broken ones. `example` describes the first, with the path of the task in `todo/` and of the claimed files of the ranks that claimed or won it.
- `promised` is `true` on local filesystems, and `false` on NFS and Lustre. NFS does not promise it because a resent rename can tell the winner that it lost, as described above. A promised violation fails the run with exit 4 and status `failed`.
- `phases[].ops_per_s` is claims per second over all ranks while the queue held tasks, and the phase's `ops` is the number of tasks claimed, every task when the queue drained. `wall_ns` is the longest rank window, which ends at that rank's last win when the queue drained, so it runs to the queue's last claim and leaves out the renames after it. `phases[].latency.p50_ns` and `p99_ns` are the time of one winning rename. Inside the window, ranks race for the same tasks and the losers' renames load the storage too, so claims per second can fall as ranks are added, and the run page's knee and efficiency for `coord.claim` include that cost. `ops` plus the ENOENT count of `errno_counts`, over `wall_ns`, is a lower bound on the contended rename rate: a rank's losses after its own last win are in no record field, though other ranks can still be claiming then.
- `phases[].errno_counts` holds one ENOENT per race a rank lost before its own last win, so each one is a rename that lost while the queue still held tasks. It is the count of losing renames, the contention the claims met. It leaves out the losses after a rank's last win, so it is a lower bound on the races lost before the queue emptied. `phases[].slow_ops` can list lost races from the window too. The `ops finished without errors` gate, the `op errors` and `slow op` issues of `prism report`, the timeline of the job page, and the graphs page's stragglers chart and compare drawer leave them out, because a lost rename is not an op.
- `phases[].per_rank[].duration_ns` ends at each rank's own last win when the queue drained. Near the end of the queue, which rank wins the last tasks is chance, so the windows can differ by more than a tenth of `wall_ns`, and `prism report` can then mark the phase `imbalanced` though every rank kept renaming until its pass ended. Read `per_rank[].ops` and the spread of `duration_ns` before you blame a slow client.
- `phases[].per_rank[].ops` is the tasks each rank won, its share of the queue. A very uneven share means some clients win far more often.
- With `duration_s` set, `phases[].straggler_ratio` compares the tasks the ranks won. A rank that won no race ends with 0 ops, because a lost rename is not an op. It counts as idle, with load 1.0, though it lost every race rather than running out of work, so read `per_rank[].ops` beside `straggler_ratio`.
- By default `phases[].stonewall_ns` and `exhausted_ranks` are null. With `duration_s` set, `exhausted_ranks` counts the ranks that tried every task of their pass and whose last win came before `duration_s`. That includes a rank that lost every race. A rank that `duration_s` stopped before the end of its pass never counts, whatever its last tries returned, because its window runs to `duration_s`. When `exhausted_ranks` is above 0 and another rank ran on past `duration_s`, the phase ran below full load for part of `duration_s`, and `prism report` marks it `work exhausted`. When every rank ended before `duration_s`, the phase counts as fixed work, as it does by default, whatever `exhausted_ranks` is. Its rate then holds only for that queue size.
- A bad result is any violation. A slow p99 also matters, because it sets how fast workers can pick up tasks.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `claims/s`.

The graphs page leads with rename exclusivity checks by placement. The [rate section](../../../../docs/dashboards.md#coordination-and-fio) compares the whole job's claims per second across placements. The card shows p50, p90, and p99 winning-rename latency and compares rank rates by tasks won over each rank's run time. The stragglers chart names the slowest nodes and winning ranks and lists up to five ranks that won no tasks. Its rank table prints whole counts under `claims` when the record names the current op.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root). One rank checks the path but has no contention:

```bash
mkdir -p /tmp/prism-scratch
prism run coord.claim --target /tmp/prism-scratch --set tasks_per_rank=100
```

On one node with 8 ranks racing for 8000 tasks, from the repository root:

```bash
prism launch --ranks 8 -- prism run coord.claim --target /mnt/shared/prism --set tasks_per_rank=1000
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts. A job across nodes on a local filesystem, such as ext4, xfs, btrfs, tmpfs, or zfs, exits 2 with `context_conflict`, because no two nodes share it. The cross-node run is the real test.

## Related

- [coord.lock](coord.lock.md)
- [coord.replace](coord.replace.md)
- [coord.append](coord.append.md)
- [metadata.rename](metadata.rename.md)
- [coord.pingpong](coord.pingpong.md)
