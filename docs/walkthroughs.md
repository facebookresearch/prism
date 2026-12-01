# Run each benchmark family

Each section below runs the benchmarks of one family on a test bed from `tools/testbeds.sh` and shows what they print. Each benchmark's own page, linked from the [benchmark index](README.md#benchmarks), says how to read the results, and [scenarios.md](scenarios.md) lists every param.

## Create files

`metadata.create` measures how fast a filesystem creates files. Each op opens one new file with `O_WRONLY | O_CREAT | O_EXCL` and closes it inside PRISM, with no forked tool, so the latency is the filesystem's. Each rank creates `files_per_rank` files (default 100,000) with no stonewall. With `duration_s` set, each rank creates files until `duration_s` seconds have passed or until it has made `files_per_rank` files, whichever comes first. This run creates 10,000 empty files on an ext4 test bed from `tools/testbeds.sh`:

```console
$ prism run metadata.create --target /tmp/beds/ext4 --set files_per_rank=10000 --out out --json | jq -c '{status, ops: .phases[-1].ops, bytes: .phases[-1].bytes, ops_per_s: .phases[-1].ops_per_s}'
{"status":"ok","ops":10000,"bytes":0,"ops_per_s":44315.69729889975}
```

`--set file_size=4KiB` writes that many bytes into each file inside the op. `--set durability=fsync` fsyncs each file before its close, and `durability=none` leaves the close out of the op. `--set fsync_dir=true` fsyncs the directory once after the last op. With several ranks, the default `layout=per_rank` gives each rank its own directory, and `layout=shared` puts every rank's files in one. After the phase, PRISM checks that each rank's files all exist with `file_size` bytes of the seeded payload, then removes them.

## Stat, list, rename, delete, and mkdir

The other metadata scenarios time one call per op the same way. Setup creates `files_per_rank` files, untimed, and the op is one `os.stat` for `metadata.stat`, one `os.rename` to `<name>.renamed` for `metadata.rename`, and one `os.unlink` for `metadata.delete`. `metadata.mkdir` creates one directory per op, and `metadata.mkdir_tree` creates a tree breadth first, `fanout` directories per level to `tree_depth` levels. `metadata.list` lists a directory with one `os.scandir` per op, read to the end, `listings` times or until `duration_s` (default 300) seconds have passed. `--set stat_entries=true` also stats every listed entry inside the op, as `ls -l` does. This run lists 1,000 files 20 times on the ext4 bed and stats every entry:

```console
$ prism run metadata.list --target /tmp/beds/ext4 --set files_per_rank=1000 --set listings=20 --set stat_entries=true --set duration_s=null --out out --json | jq -c '{status, ops: .phases[-1].ops, ops_per_s: .phases[-1].ops_per_s, p50_ns: .phases[-1].latency.p50_ns}'
{"status":"ok","ops":20,"ops_per_s":722.1482060430372,"p50_ns":1301706}
```

`--set tree_depth=2 --set fanout=3` lists a tree of 13 directories instead, one op per directory. `metadata.stat --set layout=shared --set hot=true` has every rank open and close one shared file per op, so all ranks hit one inode at once. Each scenario checks afterwards that every rank's entries are what its ops left, then removes them. [scenarios.md](scenarios.md) gives each op's exact definition.

## Write and read data

`data.write` measures how fast a filesystem takes whole files. Each op writes one file in `block_size` writes, 1 MiB by default, then fsyncs and closes it. Without `--json`, `prism run` prints the record's path and one row per phase with GB/s and GiB/s side by side. This run writes four 64 MiB files on the ext4 test bed:

```console
$ prism run data.write --target /tmp/beds/ext4 --set file_size=64MiB --set files_per_rank=4 --out out
out/data.write-20261019T185258Z-395dfa32.json
write-67108864  4 ops  268435456 bytes  1.09 GB/s  1.01 GiB/s
```

`--set file_size=4KiB,1MiB` runs one phase per size. `--set io_mode=direct` opens each file with `O_DIRECT`, which needs `block_size` and every `file_size` to be multiples of 4096 bytes. `--set durability=close` or `none` drops the fsync, and `none` also leaves the close out of the op. The bytes come from a pool seeded by `seed`, 64 MiB by default, so the same seed writes the same files, and a file no larger than the pool does not compress, while a larger one repeats the pool and does ([data.write](../src/prism_bench/scenarios/docs/data.write.md#what-it-does)). After the phase, PRISM reads every file back and checks its blake2b digest, then removes the dataset unless `--set keep=true`.

`data.read` reads whole files, one per op, in `block_size` reads. By default it drops the files' pages from the page cache first, and it exits 3 when they stay cached, as on tmpfs. `--set cache=warm` reads them once beforehand instead, and `--set cache=as-is` leaves the cache alone. `--set dataset_dir=PATH` reads a dataset that `data.write --set keep=true` left. Setup writes each of the rank's own files that the dataset's manifest does not count and that is missing, exits 2 when one of them exists rather than replace it, and the run never deletes the dataset. The dataset must sit on the `--target` mount, or the run exits 2. This run reads four 64 MiB files from cold pages on the ext4 test bed:

```console
$ prism run data.read --target /tmp/beds/ext4 --set dataset_dir=/tmp/beds/ext4/prism-data-data.write-20261019T192740Z-81045c95 --set file_size=64MiB --set files_per_rank=4 --out out
out/data.read-20261019T192741Z-b4eb8b26.json
read-67108864  4 ops  268435456 bytes  5.41 GB/s  5.04 GiB/s
```

By default the ranks split one seeded shuffle of every file, so each rank also reads files that other ranks wrote. `--set assign=all` has every rank read every file. `--set assign=peer --set read_peer=1` has rank r read the files rank r+1 wrote, and `--set order=shuffled` with them reads those files in a seeded random order. Verify checks a seeded sample of 1,024 of the files each rank read against their seeded payload, and `--set verify=full` checks every file read.

## Run a fio job

`fio.job` runs each section of a fio job file as one phase and lets fio time it. It needs `fio` on `PATH`, and exits 3 with kind `missing_dependency` without it. `--set job=fast`, the default, `full`, or `tiny` picks a job that ships with PRISM, and `--set job=PATH` runs your own. `fast` and `full` use 8 GiB files, 256 GiB per rank. `tiny` is a smoke test whose 8 MiB files can fit in storage caches. PRISM places fio's files and sets its bandwidth log, so a job file that sets `directory`, `filename`, `opendir`, `read_iolog`, `replay_redirect`, `name`, `include`, `group_reporting`, `unlink`, `unlink_each_loop`, `job_start_clock_id`, `write_bw_log`, `log_avg_msec`, `log_unix_epoch`, `log_alternate_epoch`, `log_alternate_epoch_clock_id`, `per_job_logs`, `log_store_compressed`, `log_compression`, `log_window_value` with its alias `log_max_value`, or `bwavgtime` exits 2, as does one in which two sections share a name. A phase's bytes, ops, and duration come from fio's json+ output, and its latency percentiles from fio's histogram bins, within 1/64 of the exact value. This run takes the `tiny` smoke test, 32 jobs for 20 s per section, on the ext4 test bed:

```console
$ prism run fio.job --target /tmp/beds/ext4 --set job=tiny --out out --json | jq -c '[.phases[] | {name, throughput_bps, p99_ns: .latency.p99_ns}]'
[{"name":"read-throughput","throughput_bps":3439517740.9885173,"p99_ns":484442112},{"name":"write-throughput","throughput_bps":2431962588.939908,"p99_ns":591396864},{"name":"read-iops","throughput_bps":759562854.4,"p99_ns":58458112},{"name":"write-iops","throughput_bps":565507250.8749125,"p99_ns":145752064},{"name":"read-and-write-80","throughput_bps":2235542541.564609,"p99_ns":53215232}]
```

A section that both reads and writes also reports each direction alone in `directions`:

```console
$ jq -c '.phases[4].directions | map_values({ops_per_s, p99_ns: .latency.p99_ns})' out/fio.job-20261019T203143Z-85be4d78.json
{"read":{"ops_per_s":27251.08722819295,"p99_ns":53215232},"write":{"ops_per_s":6809.397650587353,"p99_ns":53739520}}
```

Rank 0 keeps each rank's raw fio output in `out/<run_id>-fio/r<rank>-<phase>.json`, beside the record.

## Archive and extract a source tree

`workflow.tar` measures how fast a filesystem takes a tar archive of a source tree. Setup builds a seeded tree of `num_files` files, `total_bytes` in all, untimed. Each op writes one USTAR archive of the tree, and its bytes are the archive bytes written. Members carry uid and gid 0, no user or group name, mtime 0, and mode 0755 for a directory or 0644 for a file, so the same params give the same archive bytes on any host. This run archives 1024 files of 64 KiB five times:

```console
$ prism run workflow.tar --target /tmp/beds/ext4 --set num_files=1024 --set total_bytes=64MiB --set size_distribution=fixed --out out --json | jq -c '{status, phase: (.phases[-1] | {name, kind, ops, bytes, wall_ns, throughput_bps, p50_ns: .latency.p50_ns})}'
{"status":"ok","phase":{"name":"tar","kind":"measured","ops":5,"bytes":338176000,"wall_ns":236709501,"throughput_bps":1428654103.7488816,"p50_ns":47244577}}
```

Each archive is 67635200 bytes: a 512-byte header and the 64 KiB payload per file, a header for each of the 2 directories, and 1024 bytes of end blocks, which fill 6605 tar records of 10240 bytes. `--set compression=gz` writes `.tar.gz` archives. `--set source_dir=DIR` reads a tree kept from an earlier run, and builds the tree in DIR when DIR is absent. `workflow.untar` extracts one archive per op into a fresh directory, and verify checks every extraction against the tree's manifest.

## Clone a repo and import a module

`workflow.git_clone` commits the same seeded tree into a bare repo on the target, untimed, and each op clones it into a fresh directory, timed from the start of `git` to its exit. Its bytes are the tree's payload bytes, not counting `.git` objects. git runs without global or system config, so it never reads or writes `~/.gitconfig`. This run clones 1024 files of 64 KiB five times:

```console
$ prism run workflow.git_clone --target /tmp/beds/ext4 --set num_files=1024 --set total_bytes=64MiB --set size_distribution=fixed --out out --json | jq -c '{status, phase: (.phases[-1] | {name, kind, ops, bytes, wall_ns, throughput_bps, p50_ns: .latency.p50_ns})}'
{"status":"ok","phase":{"name":"clone","kind":"measured","ops":5,"bytes":335544320,"wall_ns":1231429604,"throughput_bps":272483558.06135064,"p50_ns":246153803}}
```

`--set mode=worktree` adds a `git worktree` per op instead, so every checkout shares one object store, and `--set repo_url=URL` clones another repo. `workflow.python_import` starts one interpreter per op that runs `import <module>`, `json` by default, with its bytecode cache on the target, so one op is interpreter start plus the import:

```console
$ prism run workflow.python_import --target /tmp/beds/ext4 --out out --json | jq -c '{status, phase: (.phases[-1] | {name, kind, ops, bytes, ops_per_s, p50_ns: .latency.p50_ns})}'
{"status":"ok","phase":{"name":"import","kind":"measured","ops":5,"bytes":0,"ops_per_s":22.1179910419836,"p50_ns":26367016}}
```

## Save and load a checkpoint

The checkpoint scenarios need torch. From the repository root:

```bash
pip install -e '.[torch]'
```

`checkpoint.torch_save` builds a seeded state dict of a few dozen 1-D tensors, none above 5 percent of the total and 1 GiB of `bfloat16` in all by default, on each rank's GPU, untimed. A phase runs `events` saves per rank, 5 by default, and each op saves the state dict with `torch.save` into its own checkpoint `ckpt-<i>` and fsyncs the file. `checkpoint.torch_load` loads it back with `map_location` set to the rank's own GPU and waits for the copy with `torch.cuda.synchronize()` inside the op. `bytes` counts the files on disk and `logical_bytes` the tensors, so on one rank the difference is the file format's overhead. This saves five checkpoints on a btrfs test bed and keeps them, then loads the first one from a cold page cache. A load of a kept checkpoint needs `events=1` under the default `cold` cache, because only its first load would read cold, so any other `events` exits 2:

```console
$ prism run checkpoint.torch_save --target /tmp/beds/btrfs --set keep=true --out out --json | jq -c '{status, phase: (.phases[-1] | {name, kind, ops, bytes, logical_bytes, wall_ns, throughput_bps, p50_ns: .latency.p50_ns, max_ns: .latency.max_ns})}'
{"status":"ok","phase":{"name":"save","kind":"measured","ops":5,"bytes":5368788440,"logical_bytes":5368709120,"wall_ns":7054055879,"throughput_bps":761092417.1983016,"p50_ns":1435969429,"max_ns":1580320502}}
$ prism run checkpoint.torch_load --target /tmp/beds/btrfs --set checkpoint_dir=/tmp/beds/btrfs/prism-checkpoint/<run_id>/ckpt-0 --set events=1 --out out --json | jq -c '{status, phase: (.phases[-1] | {name, kind, cache, ops, bytes, logical_bytes, wall_ns, throughput_bps})}'
{"status":"ok","phase":{"name":"load","kind":"measured","cache":{"policy":"cold","drop_method":"fadvise","residency_before_pct":0.0,"residency_unknown":null,"cold_after_ns":77721434,"sample_files":1,"first_pass_ns":65755249},"ops":1,"bytes":1073757688,"logical_bytes":1073741824,"wall_ns":782311199,"throughput_bps":1372545464.480817}}
```

Without `checkpoint_dir`, `checkpoint.torch_load` saves one checkpoint per event in setup, untimed, and the runner drops all of them from the page cache before the phase, so each of the 5 loads reads files that no earlier load read:

```console
$ prism run checkpoint.torch_load --target /tmp/beds/btrfs --out out --json | jq -c '{status, phase: (.phases[-1] | {name, cache, ops, bytes, wall_ns, p50_ns: .latency.p50_ns, max_ns: .latency.max_ns})}'
{"status":"ok","phase":{"name":"load","cache":{"policy":"cold","drop_method":"fadvise","residency_before_pct":0.0,"residency_unknown":null,"cold_after_ns":442154297,"sample_files":5,"first_pass_ns":384500847},"ops":5,"bytes":5368784600,"wall_ns":3387046246,"p50_ns":694344298,"max_ns":741151646}}
```

`--set device=cpu` keeps the tensors on the CPU, and a run with `device=cuda` on a host where torch sees no GPU exits 3. `--set writer=all_ranks` has every rank save its own `rank<r>.pt`, where by default only rank 0 saves. `--set events=N` saves or loads N times per rank. Verify reads the result back and compares every tensor's digest with the seeded state dict, untimed.
