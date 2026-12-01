# metadata.list

## What it tests

`metadata.list` measures how fast a client lists a directory, with or without a lookup of every entry. By default each rank lists, again and again, a directory that its own client filled and that PRISM listed once before the timed phase, so the default run measures warm-cache listings: the client can serve each listing's entries from its cache, so a high rate can come from the client and not the server. Paced scans with the fresh param change each directory before its one scan, so on NFS every scan reaches the server. The scenario can also walk a tree of directories, or scan a dataset of directories at a fixed rate and show what each scan cost the server.

## Why it matters

Dataset loaders, `ls -l`, `find`, cleanup scripts, and agents that search a repo all list directories. A listing of a large directory can take many server round trips. Adding a stat of every entry, as `ls -l` does, multiplies the load. A sweep of directory sizes shows how listing slows as directories grow. A server or a QoS limiter may charge one request the same whatever it returns, so a scan of a 2,000-entry directory can cost the server far more than its share. Paced scans hold the request rate fixed while the directory size changes, so the server's cost per request shows in the client's NFS counters and in the scan times.

## What it does

One op is one directory scan, a full listing of one directory, which the client directory cache can serve.

- Setup creates `files_per_rank` files (default 1000) of `file_size` bytes (default 0) in each rank's directory, untimed.
- One op is one full listing of one directory, read to the end. It counts one listing, not one entry.
- Each rank lists its directory until `duration_s` (default 300) seconds have passed or until it has listed it `listings` times (default 10,000,000), whichever comes first. The run has one measured phase, `list`. `--set duration_s=null` runs every listing with no stonewall.
- `stat_entries=true` also looks up every listed entry inside the op, without following symlinks, as `ls -l` does. The default is `false`.
- `tree_depth` above 0 (default 0) builds a tree of `fanout` subdirectories (default 4) per level, with the files in the leaves. The subdirectories are named `d<j>`. One listing then walks every directory breadth first, one op each, so the phase runs `listings` times the directory count ops. Setup builds the list of directories to walk, so the phase holds only the listings. A tree needs `layout=per_rank`.
- `layout=shared` puts every rank's files in one directory, so each listing sees the files of all ranks.
- `api=fsspec` lists with fsspec's local filesystem, as Python code built on fsspec does: one `fs.ls(path, detail=False)` per op, then with `stat_entries=true` one `fs.info` of each listed path. `fs.ls` also stats the directory before it reads it. It needs the fsspec extra, `pip install '.[fsspec]'`, and a run without it exits 3 with `missing_dependency`.
- Each listing's count is compared, between ops, with the count setup made, so a failed phase still reports a wrong count, and verify checks that every listing saw the expected count: `files_per_rank`, or the rank count times `files_per_rank` under `shared`, or `fanout` in an inner tree directory. It also checks that the rank's directory holds exactly what setup made. A mismatch fails the run with exit 4. A verify lookup, listing, `stat`, or read that meets a storage error leaves that entry unchecked, and verify still checks the others. A listing that fails partway keeps the entries it returned before the error, so an unexpected entry or an entry of the wrong type among them still fails the run with `verify_mismatch`, also when the listing or a type lookup of one of its entries then raises, as on EMFILE when the client runs out of file descriptors, and that error follows the mismatch, and a name it did not return is unchecked, never missing. The run then fails with exit 4: with `verify_mismatch` naming the first mismatch when there is one, and else with `scenario_error`, as `verify faults: listdir EIO 1, first verify: listdir of /mnt/x/prism-r/rank-00000 raised EIO; 0 of 100 entries checked`, which names each error by syscall and errno, the first with its path, and the entries checked. Each entry that a raise kept verify from checking counts as skipped in that count. Under `layout=shared`, verify looks up each name setup made and lists no directory, so it misses an entry under any other name. `docs/fault-matrix.md` lists the planted faults that make this benchmark fail and the ones it misses.
- Teardown deletes the files and the tree.
- No page-cache policy applies, and nothing drops the client's directory cache. Before an unpaced phase, each node's measuring rank lists the directories in its ranks' layouts and stats the regular files there, outside the window, and the record keeps that time in `prepare_ns` ([Cache preparation](../../../../docs/timing-protocol.md#cache-preparation)). Under `shared`, it walks the shared directory, which holds every rank's files. So even the first timed listing of each directory follows an untimed listing of it on the same client, and the entries of every listing of the phase can come from the client's cache. The record says so in `workload.op_unit`. Whether a client reads the entries from the server again, as when it finds that the directory changed, depends on the client and its mount options, not on PRISM.

With `scan_rate` set, the scenario runs paced scans instead:

- Setup builds the scan dataset, untimed: `dirs` directories (`d0000000` onward) of `entries_per_dir` empty files each, or files of `file_size` bytes. Under `layout=per_rank` each rank has its own `dirs` directories. Under `layout=shared` the job has one set of `dirs`, and every rank scans from it. Rank r builds the shared directories j for which j modulo the rank count is r.
- `scan_rate` is scans per second for the whole job, not per rank. Scan k of the job is due `k / scan_rate` seconds after the phase starts, for every k whose due time comes before `duration_s`. The ranks take turns: rank r runs scans r, r plus the rank count, and so on. A rank sleeps until each scan is due, open loop, so a slow server does not lower the rate the job asks for. A rank stops starting scans at `duration_s` and then waits out the rest of it.
- One op is one scan, a full listing of one directory, with a stat of every entry when `stat_entries=true`. Under `per_rank` a rank scans its own directories in turn, and under `shared` scan k lists directory k modulo `dirs`.
- Without `fresh`, the entries of a directory listed before may come from the client's cache. With `fresh=true`, setup creates and removes a directory inside every directory the rank will scan, which makes an NFS client drop its cached listing, and no scan may list a directory twice. So every scan reaches the server. A run whose scans would revisit a directory exits 2 with `validation`, so raise `dirs` to at least the job's scan count under `shared`, or each rank's under `per_rank`.
- `dataset_dir`, a path under the target, keeps the dataset after the run. It must be on the `--target` mount, because the record names the target's filesystem as the one listed. A `dataset_dir` that resolves to another mount, through a symlink or a mount below the target, fails setup with exit 2 and `context_conflict`, naming both mounts, before setup makes anything there. Each layout directory gets a manifest, `prism-list-dataset.json`, that records `entries_per_dir`, `file_size`, and how many directories are complete. Once every rank's verify has passed, every rank writes the manifest of its own directories under `per_rank`, and rank 0 writes the one manifest under `shared`. A later run builds only the directories the manifest does not count, and a run with another `entries_per_dir` or `file_size` exits 2 with `context_conflict`. Without `dataset_dir` the dataset lives in `<target>/prism-list-<run_id>`, outside the run's work directory, and teardown deletes it. Before each phase, PRISM checks the page cache of every file in the work directory, and the listings that check makes would put a directory that `fresh` changed back in the client's cache before its scan.
- Verify checks that every scan saw `entries_per_dir` entries and that each scanned directory still holds exactly its files.
- `scan_rate` needs `entries_per_dir`, `dirs`, and a `duration_s` other than null, and does not take `files_per_rank`, `listings`, `tree_depth`, or `api=fsspec`. A job file with `scan_rate` and a target list or a neighbor exits 2 with `validation`, because the ranks of each target would run the whole `scan_rate` on their own.

## Reading the results

- `phases[].ops_per_s` is listings per second over all ranks. Multiply by the entries per listing to get entries per second. Under `layout=shared` each listing holds the rank count times `files_per_rank` entries, so listings per second fall as ranks are added even when entries per second hold. There, entries per second are `ops_per_s` times the rank count times `files_per_rank`.
- Without `scan_rate` and `fresh`, the run measures listings whose entries the client can serve from its cache, plus the Python work of each listing. Its `ops_per_s` is not the rate at which the server lists directories. For the server's cost of a listing, run paced scans with `fresh=true` on NFS.
- `phases[].latency.p50_ns` and `p99_ns` give the time of one listing. p99 needs at least 100 ops.
- `phases[].exhausted_ranks` counts the ranks that ran all `listings` before `duration_s`. Above 0 and below the phase's `world_size`, the phase ran below full load from the first such rank's end, and a plan criterion on the phase is `inconclusive`, with the reason `work exhausted`. At `world_size`, every rank ran all its `listings`, so the phase counts as fixed work, as with `duration_s=null`. One rank listed its 1000-entry directory 4,261 times per second (measured, `prism run metadata.list --set duration_s=2` on a tmpfs `--target`, source_digest 0186c2933c20), so the default `listings` lasts past 300 s on tmpfs. A larger directory, a tree, or `stat_entries=true` makes each listing slower.
- `phases[].straggler_ratio`, `start_spread_ns`, and `timing_quality` show whether the ranks ran evenly and started together. Under `duration_s`, while a rank ran until the stonewall, `straggler_ratio` is the lower median op count over the fewest, so read `per_rank[].ops` to find a slow rank. When every rank ended before the stonewall, it compares durations, as without `duration_s`.
- A bad result is a listing time that grows faster than the entry count across a sweep, or a large jump when `stat_entries=true` is on.
- Compare `api=fsspec` with `api=posix`, both with `stat_entries=true`, to see what the access library adds to a listing a Python data loader makes. `examples/plans/fsspec-ab.yaml` runs both on a 5,000-file directory. On the ext4, xfs, tmpfs, and btrfs beds of `tools/testbeds.sh`, that listing took more than four times as long under fsspec 2026.9.0 as under posix (measured, one rank, source_digest 29e40e1da363), so on local storage most of its time is fsspec's Python work per entry.
- A posix listing also builds one Python `os.DirEntry` per entry inside the op, about 0.1 µs per entry. On a local directory that work is most of the latency, about 60 percent of a 1,000-entry tmpfs listing (measured on one dev host), so a tmpfs listing against a disk listing understates the filesystem difference.
- A listing that sees the wrong count fails verify. That points to a namespace that does not show another client's files.
- The phase table of `prism report` shows `ops_per_s` as `MD ops/s`, metadata operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `listings/s`. Without `scan_rate` and `fresh`, that `listings/s` can come from the client and not the server, since the client can serve each listing's entries from its cache.

For paced scans, read `phases[].scans` first:

- `scans_per_s` is the scans per second the job achieved, `done` scans over the phase's `wall_ns`. Compare it with `scan_rate`, the rate the job asked for. Below 19/20 of `scan_rate` the phase gets the caveat `rate missed`, which `prism report`, the summary, and the dashboard show. The phase then ran below the asked rate, so a comparison across directory sizes at that rate compares different loads.
- `response` gives the p50, p90, and p99 of each scan's time from its due time to its end. A slow server shows up there. When `done` is below `due`, `response` leaves out the due scans that never started, so it can be lower or higher than it would be over every due scan. `phases[].latency` and the p99 that `prism report` prints time each scan from its start, so they miss the time a scan waited behind a slow one.
- `per_entry` gives the same percentiles of each scan's time from its start to its end divided by the entries it listed.
- `due`, `done`, and `entries` count the scans the schedule held, the scans the ranks started, and the entries those scans listed. `due` minus `done` counts the scans that never started, which the job page shows as Not started.
- `md_ops_per_s` is the NFS metadata calls per second that the client nodes sent during the phase. It is null off NFS.
- On NFS, `phases[].client[].per_call` holds, for each node, the `READDIRPLUS` and `READDIR` calls per second, the entries the node's ranks listed per call, and the reply bytes, round trip, and execute time of one call. A client may switch between the two ops within one listing, and then each op's entries per call divides all the entries by its own calls.
- With `fresh=true` the `READDIRPLUS` calls grow with the scans, and without it a directory listed before sends none. On a loop NFSv3 mount of a user-space server on one host, at 4 scans per second, a 20-entry scan sent 2 `READDIRPLUS` calls of 10 entries, 1,650 reply bytes, and about 0.4 ms round trip each. A 2,000-entry scan sent 70 `READDIRPLUS` and 64 `READDIR` calls, 28.6 entries and 2,278 reply bytes per `READDIRPLUS` call, at about 7.4 ms round trip. Those scans took about 1 s each, so the phase reached about 1 scan per second, got `rate missed`, and showed a `response` p50 of 1.8 s over 3 scans (measured, source_digest 63dbdef6eabe).
- The job page that `prism report --out` writes shows each phase's `scans` and `per_call` under Scans. For a paced phase the run page's Metric picker offers the medians over repeats of the `response` percentiles and of the `per_entry` p50, as `docs/dashboards.md` describes.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run metadata.list --target /tmp/prism-scratch --set duration_s=10 --set stat_entries=true
```

On one node with 8 ranks listing one shared directory, from the repository root:

```bash
prism launch --ranks 8 -- prism run metadata.list --target /mnt/shared/prism --set layout=shared --set files_per_rank=10000
```

Paced scans of 2,000-entry directories at 50 scans per second for 60 seconds, every scan reaching the server, from 8 ranks on one node:

```bash
prism launch --ranks 8 -- prism run metadata.list --target /mnt/shared/prism --set scan_rate=50 --set duration_s=60 --set entries_per_dir=2000 --set dirs=3000 --set layout=shared --set fresh=true --set dataset_dir=list-2000
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [metadata.stat](metadata.stat.md)
- [metadata.create](metadata.create.md)
- [metadata.mkdir_tree](metadata.mkdir_tree.md)
- [agent.session](agent.session.md)
