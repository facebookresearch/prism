# metadata.stat

## What it tests

`metadata.stat` measures how fast clients look up the attributes of existing files. By default each rank stats files that its own client created, so the default run measures warm-cache lookups, served by the client attribute cache, and not the server. The stat_peer param moves the lookups to another node's files, so the first stat of each file asks the server. In its hot mode, it measures how one file holds up when every client opens it at once. It can also measure lookups of names that do not exist.

## Why it matters

Data loaders, build tools, and agents check file attributes far more often than they read data. Python imports, `ls -l`, and dataset scans all start with a lookup. At job start, every rank often opens the same config or index file at the same moment. That herd on one file can stall a whole job. Many lookups find nothing: a probe for an optional config file, or an import that searches each directory of a path in turn.

## What it does

One op is one file stat, which the client attribute cache can serve. In phase `open` one op is one open and close of the shared file.

- Setup creates `files_per_rank` files (default 10,000) of `file_size` bytes (default 0) per rank, untimed. A cached stat takes a few microseconds, so fewer files make a phase of a few milliseconds, in which the ranks' start skew bound can exceed 1 percent of the phase and mark its timing `degraded`.
- One op is one stat of the next file. The run has one measured phase, `stat`.
- By default each rank stats the files it created itself. Its client has just made them, so every stat, even the first, comes from the client cache. The record says so in `workload.op_unit`. On the tmpfs bed of `tools/testbeds.sh`, a default 1-rank run had a p50 of 1,192 ns and an `ops_per_s` of 300,047 (measured, median of 3 runs, source_digest 052e25ceb3af). The same `os.stat` loop with each stat inside an empty `Recorder` span had a p50 of 1,192 ns and ran 303,052 stats per second, against 808,972 without the spans (measured the same way). So PRISM's own cost per op bounds the rate of a default run, and `phases[].latency.p50_ns` is the number to read for the client cache.
- `stat_peer=k` makes rank r stat the files of rank `(r + k) % world_size`. Set k to the ranks per node, and each file is checked from a node that did not create it. Then the first stat of each file asks the server, as a dataset scan on a fresh node does. On one node, every rank shares one client cache, so `stat_peer` changes nothing there.
- With `stat_peer` or `revisit_s`, the files live in `<target>/prism-stat-<run_id>`, outside the run's work directory. The ranks name no tree for these files, so the runner's preparation before each phase, which would look the files up before the timed stats, lists none of them.
- `layout=per_rank` (the default) gives each rank its own directory. `layout=shared` puts every rank's files in one directory.
- `hot=true` needs `layout=shared`. Setup then creates no per-rank files. Rank 0 creates one empty file, `shared/hot`, and each op of every rank opens and closes that file, `files_per_rank` times. A close that fails fails the run with exit 4 and `io_error`, naming the file. Every rank starts the `open` phase at one instant: after the last agreement, rank 0 picks an instant 1 ms plus twice the start calibration's barrier spread ahead on its own clock, and each rank waits for it on its own clock, through the offset that the start calibration measured, before it reads `t0` (`docs/timing-protocol.md`). A rank that the broadcast reaches after the instant starts at once, and `start_spread_ns` and `skew_bound_ns` show how late.
- The hot op is an open and not a stat, so the phase is named `open` instead of `stat`. On NFS, close-to-open makes every open check with the server, while a repeated stat can come from the client cache (inferred from nfs(5)).
- Before the phase, each rank in hot mode opens the shared directory once, so a cold first lookup does not look like the herd.
- `names=missing` stats names that do not exist, `m0000000` onward, in the rank's directory, or with `stat_peer` in its peer's. Setup creates the directories and no file. Each stat is one op, and its ENOENT is the expected result. The record's `workload.phase_op_unit` names the op `one stat of a name that does not exist`. A stat that fails with any error other than ENOENT, such as ESTALE, fails the run with exit 4. `names=missing` needs `hot=false` and `file_size=0`, and works with `stat_peer` and either layout.
- `revisit_s=1,4` sets the time between two stats of the same file, here 1 s and then 4 s. For each interval s, each rank stats its files three times in a warmup phase `warm-<s>` and then four times in a measured phase `stat-<s>`, one round of stats of every file after another. File i is due `i * s / files_per_rank` seconds into each round, so within a phase each file is stat'd every s seconds. Each phase lasts four intervals: the warmup waits one interval before its first round, so its first stat of a file comes at least s after setup or the last phase looked at it. A rank sleeps until each stat is due and times each stat alone, starts no stat but its first at or after the end of the phase, and then sleeps until that end. The measured phase's first round follows the warmup's last by s plus the time PRISM spends between the two phases, which the record keeps as `phases[].revisit.bridge_ns`. `revisit_s` cannot run in a neighbor job, sets its own phase lengths, so leave `duration_s` unset, needs `hot=false` and `names=existing`, takes intervals of at most 3600 s, and allows at most 100,000 stats per second of each rank, `files_per_rank` over the shortest interval.
- Each rank runs `files_per_rank` ops, one stat per file or, with `hot=true`, one open and close of the hot file, with no stonewall by default. Set `duration_s` to stop each rank once that many seconds have passed. Setup made a fixed set of files, so a rank that reaches the end of it stops there.
- Verify checks that each rank holds exactly the files setup made, each a regular file of `file_size` bytes. When `file_size` is above 0, it also reads every file back and compares its bytes with the seeded payload. With `hot=true` it checks that the hot file exists. With `names=missing` it checks that no stat found its name, and that after the phase the directory the rank stats in is empty, or under `layout=shared` holds none of the names the rank stats. A mismatch fails the run with exit 4. A verify lookup, listing, `stat`, or read that meets a storage error leaves that file unchecked, unless the bytes a read returned before the error already differ from the seeded payload, which is a mismatch beside the error, and verify still checks the others. A listing that fails partway keeps the entries it returned before the error, so an unexpected entry or an entry of the wrong type among them still fails the run with `verify_mismatch`, and a name it did not return is unchecked, never missing. The run then fails with exit 4: with `verify_mismatch` naming the first mismatch when there is one, and else with `scenario_error`, as `verify faults: read EIO 1, first verify: read of /mnt/x/prism-r/rank-00000/f0000003 raised EIO; 99 of 100 files checked`, which names each error by syscall and errno, the first with its path, and the files checked. Each file that a raise kept verify from checking counts as skipped in that count. Under `layout=shared`, verify looks up each name setup made, or with `names=missing` each name the rank stats, and lists no directory, so it misses an entry under any other name. `docs/fault-matrix.md` lists the planted faults that make this benchmark fail and the ones it misses.
- Teardown deletes each rank's files. Rank 0 deletes the hot file last, and with `stat_peer` or `revisit_s` the last rank to finish deletes `prism-stat-<run_id>`.
- No page-cache policy applies, and nothing drops the client's metadata cache. On NFS, stats after the first of each file hit the client attribute cache, as the mount options allow (nfs(5)). Before the phase, when the files are under the work directory, each node's measuring rank lists the directories of its ranks' layouts and stats their regular files, outside the window, and the record keeps that time in `prepare_ns` ([Cache preparation](../../../../docs/timing-protocol.md#cache-preparation)). With `layout=shared`, each node stats all the files in the common directory.

## Reading the results

- `phases[].ops_per_s` is lookups per second over all ranks, or opens per second in the `open` phase of `hot=true`.
- `phases[].latency.p50_ns` and `p99_ns` give the typical and the slow lookup.
- Without `stat_peer`, the default, the run measures the client cache, and PRISM's own cost per op bounds its `ops_per_s`. Read `phases[].latency.p50_ns` for the client cache, and compare runs with and without `stat_peer` to see what the server adds.
- On NFS, the mount options in force explain cached results. `node_facts[].mounts[].effective_options` holds them, with `acregmin`, `acregmax`, `acdirmin`, `acdirmax`, and `lookupcache` even at their defaults, which `target.mount_options` leaves out ([docs/metrics.md](../../../../docs/metrics.md#effective_options)). The graphs page's mount table shows these and `nocto`. A very high rate with long cache times measures the cache, not the server.
- On NFS, the summary's `md_calls_per_op` is the phase's NFS metadata calls over its ops ([docs/summary.md](../../../../docs/summary.md#phases)). At 0, no op reached the server. The graphs page shows it in the numbers table and the chart readouts.
- With `names=missing`, compare `phases[].latency.p50_ns` with a `names=existing` run on the same target. The difference is what a lookup that finds nothing costs beside one that finds a file. Each rank stats each name once, so no stat repeats a miss that a client could have cached.
- With `revisit_s`, read `phases[].latency.p50_ns` of each `stat-<s>` phase against s. On a client that caches file attributes for a time, such as NFS with its `acregmin` and `acregmax` mount options (nfs(5)), the p50 jumps once s passes that time. `phases[].revisit.late` above 0 means a rank fell behind its schedule, so some files waited longer than s, and `done` below `due` means a rank ran out of time for some stats. The phase's `ops_per_s` is the schedule's rate, `files_per_rank / s` per rank, not a result, so the answer line, the default chart of the run page, and the side-by-side row of `prism report` lead with the p50 of each `stat-<s>` phase. The answers add one line per interval with its wire ops per lookup, `unknown` off NFS, its late stats, and its bridge, and the text report's `revisit schedules` table gives each phase's `revisit` block. [examples/plans/capacity-revisit.yaml](../../../../examples/plans/capacity-revisit.yaml) runs intervals of 1, 4, 16, and 64 s at 16 ranks on one node, on shared storage and on node-local disk.
- In hot mode, `phases[].onset_latency` holds each rank's first op, and `herd_ratio` divides its median by the phase median. A ratio that grows with the rank count shows the herd slowing the first opens. A plan criterion on `herd_ratio` or `onset_latency`, or on a rate in hot mode, is `inconclusive` with the reason `start window wider than op` when `skew_bound_ns` plus `first_op_offset_max_ns` is over half the op it compares with (`docs/qualification.md`). The aligned start keeps the ranks' start spread near the clock error of the calibration, so the criterion can decide when an open takes longer than about twice that window, as on storage where each open asks the server. A local open of a few microseconds stays shorter than the window, so the criterion stays inconclusive there.
- With `duration_s` set, `phases[].exhausted_ranks` counts the ranks that ran out of ops before it. Above 0 and below the phase's `world_size`, the phase ran below full load from the first such rank's end, and a plan criterion on the phase is `inconclusive`, with the reason `work exhausted`. At `world_size`, every rank ran all its ops, so the phase counts as fixed work, as with `duration_s=null`. Raise `files_per_rank` well above what the storage finishes in `duration_s` for a time-bound run.
- `phases[].start_spread_ns` and `timing_quality` say whether the ranks started together.
- A bad result is a hot-mode p99 that grows sharply with rank count, or a lookup rate far below `metadata.create` on the same target.
- The phase table of `prism report` shows `ops_per_s` as `MD ops/s`, metadata operations per second, in both the `stat` and the `open` phase. Its answer lines, side-by-side tables, and the dashboard show it as `lookups/s`, or as `opens/s` in the `open` phase. Without `stat_peer`, that `lookups/s` is a rate of the client cache, not of the server.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run metadata.stat --target /tmp/prism-scratch
```

On one node with 8 ranks, all opening one hot file, from the repository root:

```bash
prism launch --ranks 8 -- prism run metadata.stat --target /mnt/shared/prism --set layout=shared --set hot=true --set files_per_rank=10000
```

On one node with 4 ranks, each file stat'd every 1 s and then every 4 s, which takes about 40 s:

```bash
prism launch --ranks 4 -- prism run metadata.stat --target /mnt/shared/prism --set revisit_s=1,4 --set files_per_rank=1000
```

`/mnt/shared/prism` stands for a directory on the storage under test. The herd only shows across clients, so run hot mode across nodes through the site's Slurm launch script, with a target that every node mounts. Run the same way with `--set stat_peer=<ranks per node>` to measure lookups of files another node created.

## Related

- [metadata.list](metadata.list.md)
- [metadata.create](metadata.create.md)
- [data.read](data.read.md)
- [workflow.python_import](workflow.python_import.md)
- [coord.visibility](coord.visibility.md)
