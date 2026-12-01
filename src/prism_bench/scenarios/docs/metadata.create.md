# metadata.create

## What it tests

`metadata.create` measures how fast clients create new files. A sweep over client counts shows where file creation stops scaling.

## Why it matters

Training jobs, data pipelines, and agents create many small files: logs, shard indexes, checkpoint pieces, and lock files. On shared storage, each create is a round trip to the server that owns the directory. When many ranks create files at once, that server can become the bottleneck before the disks are busy. This benchmark isolates that cost from data movement.

## What it does

One op is one file create.

- One op opens a new file with exclusive create, writes `file_size` bytes when that is above 0, then runs the `durability` action. The default is `close`. `fsync` syncs the file first, and `none` leaves the close until after the phase. Under `none` every file stays open until then, so setup raises the open-file limit to `files_per_rank` plus the files and connections the rank already holds open, such as the connection that rank 0 of the job keeps to every other rank, plus a margin of 64. The run exits 2 with `validation` before any op when the hard limit (`ulimit -Hn`) is lower or the system refuses the raise.
- The run has one measured phase, `create`. Setup, verify, and teardown are not timed.
- Each rank creates `files_per_rank` files (default 100,000) with no stonewall, so the phase is fixed work and the slowest rank sets `wall_ns`. At 32 nodes of 8 ranks the default makes 25,600,000 files, 100,000 in each rank's directory. With `duration_s` set, each rank creates files until `duration_s` seconds have passed or until it has made `files_per_rank` files, whichever comes first. `--set duration_s=300 --set files_per_rank=1000000` is the stonewall and the files per process of IO500's mdtest-easy. `file_size` defaults to 0, so the default files are empty.
- `layout=per_rank` (the default) gives each rank its own directory. `layout=shared` puts the files of every rank in one directory, so all ranks contend for it.
- `fsync_dir=true` syncs the directory once after the last op, inside the phase. The sync counts in `wall_ns` and `ops_per_s` but not in latency, and under a stonewall it can end after `duration_s` (`docs/timing-protocol.md`, Syncing the directory after the last op).
- PRISM calls the operating system directly in its own process. No child process runs, so the latency is the filesystem's.
- `api=fsspec` runs the op through fsspec's local filesystem, as Python code built on fsspec does: `fs.open(path, "xb")`, a `write` and a `flush` of the file object, then the `durability` action. `fsync` calls `os.fsync` on the descriptor that the file object's `fileno()` returns, so it syncs the same file. The flush moves the bytes to the kernel inside the op, also under `none`. It needs the fsspec extra, `pip install '.[fsspec]'`, and a run without it exits 3 with `missing_dependency`. The default, `api=posix`, uses the calls above.
- Verify checks that each rank holds exactly the files it created, each a regular file of `file_size` bytes. When `file_size` is above 0, it also reads every file back and compares its bytes with the seeded payload. A mismatch fails the run with exit 4. A verify lookup, listing, `stat`, or read that meets a storage error leaves that file unchecked, unless the bytes a read returned before the error already differ from the seeded payload, which is a mismatch beside the error, and verify still checks the others. A listing that fails partway keeps the entries it returned before the error, so an unexpected entry or an entry of the wrong type among them still fails the run with `verify_mismatch`, and a name it did not return is unchecked, never missing. The run then fails with exit 4: with `verify_mismatch` naming the first mismatch when there is one, and else with `scenario_error`, as `verify faults: read EIO 1, first verify: read of /mnt/x/prism-r/rank-00000/f0000003 raised EIO; 99 of 100 files checked`, which names each error by syscall and errno, the first with its path, and the files checked. Each file that a raise kept verify from checking counts as skipped in that count. Under `layout=shared`, verify looks up each name the rank's ops reached and the first name they did not reach, and lists no directory. It misses an entry under any other name, including a later name the rank did not reach. `docs/fault-matrix.md` lists the planted faults that make this benchmark fail and the ones it misses.
- No page-cache policy applies. The client's metadata caches stay as they are.

## Reading the results

- `phases[].ops_per_s` is creates per second over all ranks. PRISM's own work between ops, about 2 µs per op, counts in this rate but not in latency, so on a fast target it bounds the rate (`docs/metrics.md`, `ops_per_s`).
- `phases[].latency.p50_ns` and `p99_ns` give the typical and the slow create. p99 needs at least 100 ops.
- `phases[].exhausted_ranks` is null at the defaults, which set no stonewall. With `duration_s` set, it counts the ranks that made all `files_per_rank` files before `duration_s`. Above 0 and below the phase's `world_size`, the phase ran below full load from the first such rank's end, and a plan criterion on the phase is `inconclusive`, with the reason `work exhausted`. At `world_size`, every rank made all its files, so the phase counts as fixed work, as with `duration_s=null`. So with `duration_s` set, choose a `files_per_rank` that no rank makes in `duration_s`. One rank on a tmpfs `--target` made 68,516 creates per second (measured, `prism run metadata.create --set duration_s=2`, source_digest 0186c2933c20), so 300 s there needs more than 20,000,000 files a rank.
- Fixed work has no time limit. At 100 creates per second per rank the default phase lasts 1,000 s. For a time limit, set `duration_s` with a `files_per_rank` as above.
- `phases[].straggler_ratio` compares the slowest rank's duration with the median rank's. Under `duration_s`, while a rank ran until the stonewall, it compares op counts instead.
- `phases[].start_spread_ns` and `timing_quality` say whether the ranks started together. `degraded` means the phase was too short for the clock error, so run more files.
- A bad result is an op rate that stays flat or falls as you add ranks, or a p99 many times the p50. With `layout=shared`, compare against `per_rank` to see the cost of one hot directory.
- `durability=fsync` or `fsync_dir=true` adds the commit cost. Compare with the default to see how much of the create time is the commit.
- With `file_size` above 0, every file of a rank holds the same seeded `file_size` bytes, so at most `file_size` bytes per rank of the phase's `bytes` are distinct, and storage that deduplicates or compresses data can store far fewer bytes. `data_pattern` stays null, since no seed param sets the bytes. Read `ops_per_s`, not `throughput_bps`.
- Compare `api=fsspec` with `api=posix` on the same target to see what the access library adds to each create. With fsspec 2026.9.0, strace shows the fsspec open adds a stat of the new file, a terminal check, and three seeks to the four calls of the posix op.
- The phase table of `prism report` shows `ops_per_s` as `MD ops/s`, metadata operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `creates/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run metadata.create --target /tmp/prism-scratch
```

On one node with 8 ranks, all in one shared directory, from the repository root:

```bash
prism launch --ranks 8 -- prism run metadata.create --target /mnt/shared/prism --set layout=shared
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts. Repeat at 1, 2, 4, and more ranks to see the scaling curve.

## Related

- [metadata.stat](metadata.stat.md)
- [metadata.list](metadata.list.md)
- [metadata.rename](metadata.rename.md)
- [metadata.delete](metadata.delete.md)
- [metadata.mkdir](metadata.mkdir.md)
- [data.write](data.write.md)
