# metadata.mkdir

## What it tests

`metadata.mkdir` measures how fast clients create directories side by side in one parent directory.

## Why it matters

Jobs make a directory per run, per rank, per experiment, or per agent workspace. Directory creation often costs more than file creation, because the server sets up a new directory as well as adding a name. When many ranks start at once, they all create their directories in the same moment.

## What it does

One op is one directory create.

- One op creates one directory. Each rank creates `files_per_rank` directories (default 100,000) in its own parent directory with no stonewall, so the phase is fixed work and the slowest rank sets `wall_ns`. At 32 nodes of 8 ranks the default makes 25,600,000 directories, 100,000 in each rank's parent. With `duration_s` set, each rank creates directories until `duration_s` seconds have passed or until it has made `files_per_rank` directories, whichever comes first.
- The run has one measured phase, `mkdir`.
- `layout=per_rank` (the default) gives each rank its own parent. `layout=shared` puts every rank's directories in one parent, so all ranks contend for it.
- `fsync_dir=true` syncs the parent once after the last op, inside the phase. The sync counts in `wall_ns` and `ops_per_s` but not in latency, and under a stonewall it can end after `duration_s` (`docs/timing-protocol.md`, Syncing the directory after the last op).
- Verify checks that each rank holds exactly the directories it created, and that each is a directory. A mismatch fails the run with exit 4. A verify lookup, listing, `stat`, or read that meets a storage error leaves that entry unchecked, and verify still checks the others. A listing that fails partway keeps the entries it returned before the error, so an unexpected entry or an entry of the wrong type among them still fails the run with `verify_mismatch`, and a name it did not return is unchecked, never missing. The run then fails with exit 4: with `verify_mismatch` naming the first mismatch when there is one, and else with `scenario_error`, as `verify faults: listdir EIO 1, first verify: listdir of /mnt/x/prism-r/rank-00000 raised EIO; 0 of 100 entries checked`, which names each error by syscall and errno, the first with its path, and the entries checked. Each entry that a raise kept verify from checking counts as skipped in that count. Under `layout=shared`, verify looks up each name the rank's ops reached and the first name they did not reach, and lists no directory. It misses an entry under any other name, including a later name the rank did not reach. `docs/fault-matrix.md` lists the planted faults that make this benchmark fail and the ones it misses.
- No page-cache policy applies.
- The directories are flat. For a nested tree, use `metadata.mkdir_tree`.

## Reading the results

- `phases[].ops_per_s` is directories per second over all ranks. PRISM's own work between ops, about 2 µs per op, counts in this rate but not in latency, so on a fast target it bounds the rate (`docs/metrics.md`, `ops_per_s`).
- `phases[].latency.p50_ns` and `p99_ns` give the typical and the slow create.
- `phases[].exhausted_ranks` is null at the defaults, which set no stonewall. With `duration_s` set, it counts the ranks that made all `files_per_rank` directories before `duration_s`. Above 0 and below the phase's `world_size`, the phase ran below full load from the first such rank's end, and a plan criterion on the phase is `inconclusive`, with the reason `work exhausted`. At `world_size`, every rank made all its directories, so the phase counts as fixed work, as with `duration_s=null`. So with `duration_s` set, choose a `files_per_rank` that no rank makes in `duration_s`. One rank on a tmpfs `--target` made 210,529 directories per second (measured, `prism run metadata.mkdir --set duration_s=2`, source_digest 0186c2933c20), so 300 s there needs more than 63,000,000 directories a rank.
- Fixed work has no time limit. At 100 directories per second per rank the default phase lasts 1,000 s. For a time limit, set `duration_s` with a `files_per_rank` as above.
- `phases[].straggler_ratio`, `start_spread_ns`, and `timing_quality` show whether the ranks ran evenly and started together. Under `duration_s`, while a rank ran until the stonewall, `straggler_ratio` is the lower median op count over the fewest, so read `per_rank[].ops` to find a slow rank. When every rank ended before the stonewall, it compares durations, as without `duration_s`.
- A bad result is a rate far below `metadata.create` on the same target, or a rate that falls as ranks share one parent.
- The phase table of `prism report` shows `ops_per_s` as `MD ops/s`, metadata operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `dirs/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run metadata.mkdir --target /tmp/prism-scratch
```

On one node with 8 ranks in one shared parent, from the repository root:

```bash
prism launch --ranks 8 -- prism run metadata.mkdir --target /mnt/shared/prism --set layout=shared
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [metadata.mkdir_tree](metadata.mkdir_tree.md)
- [metadata.create](metadata.create.md)
- [agent.session](agent.session.md)
