# metadata.rename

## What it tests

`metadata.rename` measures how fast clients rename files within a directory.

## Why it matters

Many tools write a temporary file and rename it into place, so readers never see a half-written result. Checkpoint savers, package managers, git, and agents that publish results all do this. Each rename changes the directory on the server, so a busy directory can slow every writer that publishes into it.

## What it does

One op is one file rename.

- Setup creates `files_per_rank` files (default 1000) of `file_size` bytes (default 0) per rank, untimed.
- One op renames one file from its name to the same name with a `.renamed` suffix, in the same directory.
- The run has one measured phase, `rename`.
- `layout=per_rank` (the default) gives each rank its own directory. `layout=shared` puts every rank's files in one directory. Names never collide between ranks.
- Each rank renames all `files_per_rank` files that setup made, with no stonewall by default. Set `duration_s` to stop each rank once that many seconds have passed. Setup made a fixed set of files, so a rank that renames all of them first stops there.
- `fsync_dir=true` syncs the directory once after the last op, inside the phase. The sync counts in `wall_ns` and `ops_per_s` but not in latency, and under a stonewall it can end after `duration_s` (`docs/timing-protocol.md`, Syncing the directory after the last op).
- `api=fsspec` renames with `fs.mv` of fsspec's local filesystem, which calls `shutil.move`. That adds one stat of the new name before the rename. It needs the fsspec extra, `pip install '.[fsspec]'`, and a run without it exits 3 with `missing_dependency`.
- When `os.rename` raises an `OSError`, `shutil.move` copies the file to the new name and unlinks the old one. When the copy and the unlink succeed, the op raises nothing. So under `api=fsspec`, setup stats each file for its device and inode. After verify reads the size of a renamed file, it stats the file again for its device and inode. When the device or inode differs from what setup recorded, verify fails the run with exit 4 and `io_error`, as `rename of <src> to <dst> fell back to copy and unlink: <src> was device <d0> inode <i0> and <dst> is device <d1> inode <i1>`, unless a mismatch leads. A failed stat in setup fails the run with exit 4 and `io_error`, as `stat of <path> raised EIO`. A failed second stat in verify counts as one of the verify faults that the next item describes, and the file still counts as checked. The check assumes that the target keeps a file's device and inode across a rename, as a POSIX rename does.
- Verify checks that the files each rank reached carry the suffix and the rest do not. It also checks that every file is a regular file of `file_size` bytes, and when `file_size` is above 0 it reads every file back and compares its bytes with the seeded payload, so a rename that loses or changes data fails. A mismatch fails the run with exit 4. A verify lookup, listing, `stat`, or read that meets a storage error leaves that file unchecked, unless the bytes a read returned before the error already differ from the seeded payload, which is a mismatch beside the error, and verify still checks the others. A listing that fails partway keeps the entries it returned before the error, so an unexpected entry or an entry of the wrong type among them still fails the run with `verify_mismatch`, and a name it did not return is unchecked, never missing. The run then fails with exit 4: with `verify_mismatch` naming the first mismatch when there is one, and else with `scenario_error`, as `verify faults: read EIO 1, first verify: read of /mnt/x/prism-r/rank-00000/f0000003.renamed raised EIO; 99 of 100 files checked`, which names each error by syscall and errno, the first with its path, and the files checked. Each file that a raise kept verify from checking counts as skipped in that count. Under `layout=shared`, verify looks up each name the rank can create and lists no directory, so it misses an entry under any other name. `docs/fault-matrix.md` lists the planted faults that make this benchmark fail and the ones it misses.
- No page-cache policy applies. Before the phase, each node's measuring rank lists its ranks' layout directories and stats the files in them, outside the window, and the record keeps that time in `prepare_ns` ([Cache preparation](../../../../docs/timing-protocol.md#cache-preparation)). The `shared` layout puts every rank's files in the directory it walks.
- Ranks never rename the same file. To test what happens when several clients race for one rename, use `coord.claim`.

## Reading the results

- `phases[].ops_per_s` is renames per second over all ranks. PRISM's own work between ops, about 2 µs per op, counts in this rate but not in latency, so on a fast target it bounds the rate (`docs/metrics.md`, `ops_per_s`).
- `phases[].latency.p50_ns` and `p99_ns` give the typical and the slow rename.
- With `duration_s` set, `phases[].exhausted_ranks` counts the ranks that ran out of files before it. Above 0 and below the phase's `world_size`, the phase ran below full load from the first such rank's end, and a plan criterion on the phase is `inconclusive`, with the reason `work exhausted`. At `world_size`, every rank renamed all its files, so the phase counts as fixed work, as with `duration_s=null`. Raise `files_per_rank` well above what the storage finishes in `duration_s` for a time-bound run.
- `phases[].straggler_ratio`, `start_spread_ns`, and `timing_quality` show whether the ranks ran evenly and started together. Under `duration_s`, while a rank ran until the stonewall, `straggler_ratio` is the lower median op count over the fewest, so read `per_rank[].ops` to find a slow rank. When every rank ended before the stonewall, it compares durations, as without `duration_s`.
- A bad result is a rename rate far below the create rate on the same target, or a rate that falls when ranks share one directory.
- Compare `api=fsspec` with `api=posix` on the same target to see what the extra stat costs on that target.
- The phase table of `prism report` shows `ops_per_s` as `MD ops/s`, metadata operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `renames/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run metadata.rename --target /tmp/prism-scratch --set files_per_rank=1000
```

On one node with 8 ranks in one shared directory, from the repository root:

```bash
prism launch --ranks 8 -- prism run metadata.rename --target /mnt/shared/prism --set layout=shared --set files_per_rank=100000
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [metadata.create](metadata.create.md)
- [metadata.delete](metadata.delete.md)
- [coord.claim](coord.claim.md)
- [coord.replace](coord.replace.md)
