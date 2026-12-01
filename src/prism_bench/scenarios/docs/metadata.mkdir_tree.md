# metadata.mkdir_tree

## What it tests

`metadata.mkdir_tree` measures how fast clients build nested directory trees, one directory at a time, level by level.

## Why it matters

Unpacking a dataset, checking out a repo, or creating a conda env builds a tree of directories. Each new directory goes into a parent that was itself just created, so each level waits for the one above it. This benchmark shows whether that pattern costs more than flat creates on the target.

## What it does

One op is one directory create.

- One op creates one directory. Each rank builds a tree breadth first, with `fanout` subdirectories per directory (default 4) to `tree_depth` levels (default 3).
- At the defaults each rank creates 84 directories: 4, then 16, then 64.
- The run has one measured phase, `mkdir_tree`.
- `layout=per_rank` (the default) gives each rank its own top directory. `layout=shared` puts the top level of every rank's tree in one directory.
- `fsync_dir=true` syncs each directory that gained an entry once after the last op, the deepest first, inside the phase: the rank's top directory and every directory above the last level, 21 per rank at the defaults. A new directory's entry is durable only once its parent is synced, so the rate then covers the commit of the whole tree. Under a stonewall, the sync covers the parents of the directories the rank made. The sync counts in `wall_ns` and `ops_per_s` but not in latency, and under a stonewall it can end after `duration_s` (`docs/timing-protocol.md`, Syncing the directory after the last op). By default each rank builds its whole tree with no stonewall. Set `duration_s` to stop each rank once that many seconds have passed or after its full tree, whichever comes first.
- Verify checks that each rank's tree holds exactly the directories it created, and that each is a directory. A mismatch fails the run with exit 4. A verify lookup, listing, `stat`, or read that meets a storage error leaves that entry unchecked, and verify still checks the others. A listing that fails partway keeps the entries it returned before the error, and verify still walks each directory among them, so an unexpected entry or an entry of the wrong type that a listing returned still fails the run with `verify_mismatch`, also when the listing or a type lookup of one of its entries then raises, as on EMFILE when the client runs out of file descriptors, and that error follows the mismatch, and a path that no listing returned is unchecked, never missing. The run then fails with exit 4: with `verify_mismatch` naming the first mismatch when there is one, and else with `scenario_error`, as `verify faults: listdir EIO 1, first verify: listdir of /mnt/x/prism-r/rank-00000 raised EIO; 0 of 20 entries checked`, which names each error by syscall and errno, the first with its path, and the entries checked. Each entry that a raise kept verify from checking counts as skipped in that count. Under `layout=shared`, verify looks up each path the rank's ops reached and the first path they did not reach, and lists no directory. It misses an entry under any other name, including a later path the rank did not reach. `docs/fault-matrix.md` lists the planted faults that make this benchmark fail and the ones it misses.
- No page-cache policy applies.

## Reading the results

- `phases[].ops_per_s` is directories per second over all ranks. PRISM's own work between ops, about 2 µs per op, counts in this rate but not in latency, so on a fast target it bounds the rate (`docs/metrics.md`, `ops_per_s`).
- `phases[].latency.p50_ns` and `p99_ns` give the typical and the slow create. At the defaults each rank makes 84 ops, and p99 needs 100 ops over all ranks, so it is null at 1 rank. Raise `tree_depth` or `fanout` for a p99 at 1 rank.
- With `duration_s` set, `phases[].exhausted_ranks` counts the ranks that finished their tree before it. Above 0 and below the phase's `world_size`, the phase ran below full load from the first such rank's end, and a plan criterion on the phase is `inconclusive`, with the reason `work exhausted`. At `world_size`, every rank finished its tree, so the phase counts as fixed work, as with `duration_s=null`. Raise `tree_depth` or `fanout` well above what the storage finishes in `duration_s` for a time-bound run.
- `phases[].straggler_ratio`, `start_spread_ns`, and `timing_quality` show whether the ranks ran evenly and started together. Under `duration_s`, while a rank ran until the stonewall, `straggler_ratio` is the lower median op count over the fewest, so read `per_rank[].ops` to find a slow rank. When every rank ended before the stonewall, it compares durations, as without `duration_s`. Short default runs can show `degraded` timing on many ranks.
- A bad result is a rate well below `metadata.mkdir` on the same target, which points to a cost for creating inside new directories.
- The phase table of `prism report` shows `ops_per_s` as `MD ops/s`, metadata operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `dirs/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run metadata.mkdir_tree --target /tmp/prism-scratch --set tree_depth=3 --set fanout=4
```

On one node with 8 ranks, each building 5460 directories, from the repository root:

```bash
prism launch --ranks 8 -- prism run metadata.mkdir_tree --target /mnt/shared/prism --set tree_depth=6 --set fanout=4
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [metadata.mkdir](metadata.mkdir.md)
- [metadata.list](metadata.list.md)
- [workflow.untar](workflow.untar.md)
- [workflow.git_clone](workflow.git_clone.md)
