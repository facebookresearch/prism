# metadata.delete

## What it tests

`metadata.delete` measures how fast clients delete files.

## Why it matters

Jobs clean up after themselves: scratch files, old checkpoints, extracted archives, and agent workspaces. A cleanup of millions of files is millions of deletes on the server, and it can slow other jobs that share it. Deletes also free space, so a slow delete path can leave a filesystem full longer than expected.

## What it does

One op is one file delete.

- Setup creates `files_per_rank` files (default 1000) of `file_size` bytes (default 0) per rank, untimed.
- One op deletes one file. The run has one measured phase, `delete`.
- `layout=per_rank` (the default) gives each rank its own directory. `layout=shared` puts every rank's files in one directory.
- `file_size` above 0 makes each delete also free data blocks.
- Each rank deletes all `files_per_rank` files that setup made, with no stonewall by default. Set `duration_s` to stop each rank once that many seconds have passed. Setup made a fixed set of files, so a rank that deletes all of them first stops there.
- `fsync_dir=true` syncs the directory once after the last op, inside the phase. The sync counts in `wall_ns` and `ops_per_s` but not in latency, and under a stonewall it can end after `duration_s` (`docs/timing-protocol.md`, Syncing the directory after the last op).
- `api=fsspec` deletes with `fs.rm` of fsspec's local filesystem, which stats the path to check that it is not a directory, then unlinks it. It needs the fsspec extra, `pip install '.[fsspec]'`, and a run without it exits 3 with `missing_dependency`.
- Verify checks that the files each rank reached are gone and the rest remain, each a regular file of `file_size` bytes. When `file_size` is above 0, it also reads every remaining file back and compares its bytes with the seeded payload, so a delete that truncates or changes another file fails. A mismatch fails the run with exit 4. A verify lookup, listing, `stat`, or read that meets a storage error leaves that file unchecked, unless the bytes a read returned before the error already differ from the seeded payload, which is a mismatch beside the error, and verify still checks the others. A listing that fails partway keeps the entries it returned before the error, so an unexpected entry or an entry of the wrong type among them still fails the run with `verify_mismatch`, and a name it did not return is unchecked, never missing. The run then fails with exit 4: with `verify_mismatch` naming the first mismatch when there is one, and else with `scenario_error`, as `verify faults: read EIO 1, first verify: read of /mnt/x/prism-r/rank-00000/f0000003 raised EIO; 99 of 100 files checked`, which names each error by syscall and errno, the first with its path, and the files checked. Each file that a raise kept verify from checking counts as skipped in that count. Under `layout=shared`, verify looks up each name setup made and lists no directory, so it misses an entry under any other name. `docs/fault-matrix.md` lists the planted faults that make this benchmark fail and the ones it misses.
- No page-cache policy applies. Before the phase, each node's measuring rank walks the layout directories of its ranks and stats the files they hold, outside the window, and the record keeps that time in `prepare_ns` ([Cache preparation](../../../../docs/timing-protocol.md#cache-preparation)). With `layout=shared`, it stats every rank's files in the one shared directory.

## Reading the results

- `phases[].ops_per_s` is deletes per second over all ranks. PRISM's own work between ops, about 2 µs per op, counts in this rate but not in latency, so on a fast target it bounds the rate (`docs/metrics.md`, `ops_per_s`).
- `phases[].latency.p50_ns` and `p99_ns` give the typical and the slow delete.
- With `duration_s` set, `phases[].exhausted_ranks` counts the ranks that ran out of files before it. Above 0 and below the phase's `world_size`, the phase ran below full load from the first such rank's end, and a plan criterion on the phase is `inconclusive`, with the reason `work exhausted`. At `world_size`, every rank deleted all its files, so the phase counts as fixed work, as with `duration_s=null`. Raise `files_per_rank` well above what the storage finishes in `duration_s` for a time-bound run.
- `phases[].straggler_ratio`, `start_spread_ns`, and `timing_quality` show whether the ranks ran evenly and started together. Under `duration_s`, while a rank ran until the stonewall, `straggler_ratio` is the lower median op count over the fewest, so read `per_rank[].ops` to find a slow rank. When every rank ended before the stonewall, it compares durations, as without `duration_s`.
- A bad result is a delete rate far below the create rate, or a delete time that grows with `file_size`. A filesystem may free blocks in the background, so a fast delete can hide work that comes later.
- Compare `api=fsspec` with `api=posix` on the same target to see what the extra stat costs on that target.
- The phase table of `prism report` shows `ops_per_s` as `MD ops/s`, metadata operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `deletes/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run metadata.delete --target /tmp/prism-scratch --set files_per_rank=1000
```

On one node with 8 ranks deleting 1 MiB files, from the repository root:

```bash
prism launch --ranks 8 -- prism run metadata.delete --target /mnt/shared/prism --set files_per_rank=10000 --set file_size=1MiB
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [metadata.create](metadata.create.md)
- [metadata.rename](metadata.rename.md)
- [data.write](data.write.md)
