# workflow.tar

## What it tests

`workflow.tar` measures how long it takes to pack a tree of many files into one archive on the storage.

## Why it matters

Researchers pack code, configs, and small-file datasets into archives to stage them, ship them, or save a snapshot of a run. Packing reads every file of the tree and writes one large file. For a tree of small files, the cost of opening each file can matter more than the bandwidth.

## What it does

One op is one archive of the whole tree.

- Setup has rank 0 build one source tree, untimed, while the other ranks wait. The tree has `num_files` files (default 1000) with `total_bytes` in all (default 64 MiB), `files_per_dir` files per directory (default 1000), and sizes drawn from `size_distribution` (default `lognormal`). The data is seeded by `seed`.
- The tree goes in `<target>/prism-workflow/<run_id>/src`. File k is `d<k // files_per_dir:04d>/f<k:08d>`. A manifest beside the tree, `<root>.manifest.json`, holds each file's path, size, and blake2b digest.
- The other ranks wait at the end of setup for a slow tree build. A dead host is still found through its link to the others, as `docs/timing-protocol.md` in the repository explains.
- Every rank reads the same shared tree. Rank r writes its own archives in `<target>/prism-workflow/<run_id>/rank<r>`, named `archive-<i>.tar`, or `archive-<i>.tar.gz` under `compression=gz`.
- One op writes one USTAR archive of every directory and file under the tree root, without the root itself, in sorted order. It then runs the `durability` action: `close` (the default), `fsync` then close, or `none`, which leaves the close to the runner after the phase. Under `none` every archive stays open until the phase ends, so setup raises the soft open-file limit, `RLIMIT_NOFILE`, to fit `events` of them beside the descriptors the rank holds and a margin of 64, and fails with exit 2 and `validation` before any op when the hard limit is lower or the raise is refused. Each rank runs `events` ops (default 5) in one measured phase, `tar`, one op per event.
- A plain archive gets its headers from Python's `tarfile`, and its file data is copied with `sendfile`. A gzip archive goes through `tarfile` and `gzip`. A failed close of a tree file the op read fails the run with exit 4 and `io_error`. A tree file that ends before the size its `lstat` gave gets zeros up to that size in the archive, as GNU tar pads a file that shrank. Its member then keeps the size in its header, and verify compares its bytes with the manifest as for any member.
- The op's bytes are the archive bytes written.
- `compression=gz` writes a gzip archive instead of a plain one (the default `none`). It compresses at level 9, Python's default, where GNU `tar -z` uses level 6. The seeded data does not compress, so under `gz` the op spends most of its time on CPU.
- The archive is byte-identical for the same params, because PRISM fixes owners, times, and modes. Every member has uid and gid 0, empty user and group names, and mtime 0, with mode 0755 for a directory and 0644 for a file. A gzip archive also has an empty name and mtime 0 in its gzip header.
- `cache` sets the page-cache state of the tree's files before the phase: `as-is` (the default), `cold`, or `warm`. Under `as-is` the tree stays as setup left it, warm on rank 0's node. On more than one node the other nodes read it as their own caches stand, often from storage, so the pooled latency can mix the two, and the phase's `cache.residency_min_pct` and `cache.residency_max_pct` show the lowest and highest residency over the nodes. Before the phase the runner stats each file of the tree on every node that runs it (`docs/timing-protocol.md`, Cache preparation), so on the other nodes the op looks the names up warm while it reads the file data as their caches stand. Use `cold` to read it alike on every node. Under `cold` setup fsyncs each tree file it builds before the close, so the drop can evict every page. Under `cold` rank 0 also copies the tree once for each event after the first, untimed, to `events/src<i>` in the run directory, fsyncing each file before the close, and op i of every rank reads copy i, op 0 the tree itself. The runner prepares the tree and every copy before the phase, with one drop, the site's `cache_drop` hook when it has one, and one residency check, so every event reads a tree that no earlier event of the rank read, and nothing runs between two ops. The ranks still share each event's tree, so a rank whose op starts later can find pages that another rank's op read. The copies take `events - 1` times `total_bytes` of space and setup time.
- `source_dir` reads an existing tree, or builds one there when it is absent and keeps it. A reused `source_dir` must hold exactly the files its manifest lists; an extra or missing file fails the run with exit 2 and `validation`, naming the first such path, and a manifest that lists one path twice fails the same way, naming the path. A tree whose manifest does not match the params fails with exit 2 and `validation`, and PRISM writes nothing into it. So does a tree that holds a file other than a directory or a regular file. Under `cold` with more than one event, `source_dir` fails the run with exit 2 and `validation` before setup, because op 0 would read `source_dir` and the later ops copies on the target, which mixes two filesystems in one phase. Set `events=1` to read a cold `source_dir`.
- Teardown removes the archives, and the tree when setup built it under the run directory, unless `keep=true`. It never removes `source_dir`.
- After the phase, outside every op, verify reads back every archive of the rank, `archive-<i>.tar` or `archive-<i>.tar.gz`. The regular files of each must be exactly the manifest's files, each with the manifest's blake2b digest, and verify reads the archive to its last byte, so a gzip archive must also pass gzip's CRC and length check at its end. The block padding after each member's data up to a 512-byte boundary must be zero. Both end blocks and the padding up to the first 10,240-byte record boundary at or after their end must also be zero. The archive must end at that record boundary. Under `gz` these checks count bytes of the decompressed tar stream. A missing, extra, or changed file, or an archive that does not read back as tar or gzip, fails the run with exit 4 and `verify_mismatch`, and the message names the file. A missing archive, a nonzero byte in member padding or after the members, or a wrong tar stream length fails with the same kind. The message names the archive and gives the offset of a nonzero byte or the wrong stream end. A storage error other than ENOENT from an archive's `open`, or any storage error from a `read`, leaves that archive unchecked, and verify still checks the others. A `close` of an archive that fails after its read counts the same way, and that archive still counts as checked. The run then fails with exit 4: with `verify_mismatch` when another archive differs, and else with `scenario_error`, as `verify faults: read EIO 1, first verify: read of /mnt/x/prism-r/rank0/archive-0.tar raised EIO; 0 of 1 archives checked`. A read that raises counts as skipped in that count, and so does each archive after it.

## Reading the results

- `phases[].latency.p50_ns` is the time to pack the whole tree once. This is the main number. The answer line, the default chart of the run page, and the side-by-side row of `prism report` lead with this p50.
- p90 needs at least 10 ops in the phase and p99 at least 100, counting the ops of all ranks, as the `p90_ns` and `p99_ns` entries of `docs/metrics.md` say. So at the default `events=5`, `p90_ns` is null at 1 rank and `p99_ns` is null below 20 ranks.
- `phases[].throughput_bps` is archive bytes written per second over all ranks.
- `phases[].ops_per_s` is archives per second.
- Every op of every rank writes the same archive bytes, so `data_pattern` is `seeded:<seed>; distinct<=<n>`, where `n` is the bytes of one archive, which rank 0 reads in verify from its first archive once that archive reads back as the tree. A first archive that differs, or whose stat fails, records `seeded:<seed>` alone. At most `n` of the phase's `bytes` are distinct, so on storage that deduplicates or compresses data, `throughput_bps` can count up to the ranks times `events` more bytes than the storage stored. A run that fails before verify records `seeded:<seed>` alone. `scenario_version` 3 records the bound, and its ops and bytes are those of version 2.
- The `tar` phase's `cache.residency_before_pct` shows how much of the files the phase reads, the tree and under `cold` its copies, sat in the page cache of the first node before the phase, and `cache.residency_min_pct` and `cache.residency_max_pct` give the lowest and highest over every node. Use `cache=cold` to measure reads from the storage.
- `phases[].straggler_ratio`, `start_spread_ns`, and `timing_quality` show whether the ranks ran evenly and started together.
- A bad result is a pack time that grows faster than the file count, or one that rises sharply as more ranks read the same tree.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `ops/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run workflow.tar --target /tmp/prism-scratch --set num_files=200 --set total_bytes=8MiB --set events=3
```

On one node with 8 ranks packing a 10,000-file tree from a cold cache, from the repository root:

```bash
prism launch --ranks 8 -- prism run workflow.tar --target /mnt/shared/prism --set num_files=10000 --set total_bytes=1GiB --set cache=cold
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [workflow.untar](workflow.untar.md)
- [workflow.copy_tree](workflow.copy_tree.md)
- [workflow.git_clone](workflow.git_clone.md)
- [data.write](data.write.md)
