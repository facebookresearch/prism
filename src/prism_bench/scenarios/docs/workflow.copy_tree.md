# workflow.copy_tree

## What it tests

`workflow.copy_tree` measures how long it takes to copy a tree of many files. It also tests whether the storage can copy on the server, or share blocks by reflink, instead of moving every byte through the client.

## Why it matters

Agents and researchers copy workspaces, repos, and datasets to get a private copy they can change. A plain copy reads and writes every byte through the client. Server-side copy and reflink can make that copy much cheaper, but only when the storage really supports them. This benchmark measures the copy and proves which method ran.

## What it does

One op is one copy of the whole tree.

- Setup has rank 0 build one seeded source tree, as `workflow.tar` does: `num_files` files (default 1000), `total_bytes` in all (default 64 MiB).
- One op copies the whole tree into a fresh directory of the rank, `rank<r>/copy<i>`, file by file. It makes each directory and copies its files in sorted order, the manifest's order. Each rank runs `events` ops (default 5) in one measured phase, `copy`, one op per event. A copy call that the storage fails fails the run with exit 4 and `io_error`, naming the file.
- `method` picks how each file is copied:
  - `copy` (the default) moves every byte through a 1 MiB buffer in the client.
  - `copy_file_range` asks the kernel to copy, calling `os.copy_file_range` until it has copied the size that `fstat` gave for the file. The kernel, or an NFS 4.2 server on its side, can then copy without a buffer in the client. A call that returns 0 before that size ends the file's copy, and verify compares what it copied with the manifest.
  - `reflink` makes the copy share the source's blocks, with one `FICLONE` clone call per file.
  - `hardlink` links each file to the source with one `link` call and writes no data, so the op reports 0 bytes. This is how agent systems that keep version trees or replay past work fork a tree.
- `copy` is the baseline. Recent `cp` (coreutils 9 and later) tries a reflink or `copy_file_range` first, so `cp -r` does not take this path where those work.
- For `reflink`, setup on each rank first clones one 4096-byte file in its directory. A filesystem that refuses, such as ext4 or tmpfs, makes the run exit 3 as skipped, with `missing_dependency` and the message `reflink not supported on <fs_type>`.
- Setup also checks the route from the tree into the target, which a `source_dir` on another filesystem can break. For `hardlink` each rank links one tree file into its directory and removes the link. For `reflink` with the tree on another filesystem each rank clones one tree file instead of the probe file. For `copy_file_range` with the tree on another filesystem rank 0 copies one byte of a tree file into the run directory, and a tree or target on NFS counts as not offloaded, since the NFS check below cannot follow a copy between two filesystems. A route that refuses the method, such as a link or clone between two filesystems that gives EXDEV, makes the run exit 3 as skipped, with `missing_dependency` and the message `<method> from <tree> to <dir> gave <errno>`, before any op. `copy` works on any route.
- For `copy_file_range` every rank checks in setup that its Python has `os.copy_file_range`, which CPython builds only where the C library has the call. A Python without it fails the run with exit 3 and kind `missing_dependency`, naming `os.copy_file_range`.
- For `copy_file_range` on NFS, rank 0 alone, while the other ranks wait, writes an 8 MiB probe file, syncs it, drops it from the page cache, and copies it the same way. It reads the client's NFS counters in `/proc/self/mountstats` before and after. Unless a server-side `COPY` succeeded and the client moved at most 10 percent of the probe as `READ` or `READ_PLUS` and `WRITE` bytes, every rank exits 3 with `missing_dependency` and `server-side copy not offloaded`. A counter that fell between the two readings, as after a remount, proves nothing, so it exits the same way.
- Only one rank probes, because the counters cover the whole mount on a node, so another rank's I/O would look like a copy through the client. A higher `COPY` count alone proves nothing, because a server without server-side copy answers the first one with an error, and the client then copies through itself.
- The probe copies one large file, so it does not show how the measured copies of many small files ran. Under `copy_file_range` on NFS rank 0 also judges the `copy` phase from each node's NFS client counters around it, and records the result as `phases[].copy_offload`. A node that copied bytes with no `COPY` call that ended without an error, or whose `WRITE` calls sent more than 10 percent of its ranks' payload, is a fallback node. When some node is one, `offloaded` is false and the phase gets the caveat `copy not offloaded`. A node whose counters fell between the readings, as after a remount, shows nothing of its copies, so then too `offloaded` is false, with the same caveat. The caveat alone does not fail the run. `WRITE` bytes alone count, because a copy from a cached source reads nothing. The counters cover every process on the node that used the mount, so another process's writes can make a node look like a fallback node.
- On other filesystems `copy_file_range` runs without that check. On btrfs, and on xfs with reflink on, it shares blocks just as `reflink` does, so it measures the same operation there. It copies bytes only where the filesystem cannot share blocks, such as ext4 and tmpfs. This was measured on btrfs on 2026-10-18 and on xfs on 2026-10-20, where `filefrag -v` showed shared extents after the copy.
- `durability=none` leaves every copied file open until the phase ends, so setup raises the soft open-file limit, `RLIMIT_NOFILE`, to fit `num_files` times `events` of them beside the descriptors the rank holds and a margin of 64, and fails with exit 2 and `validation` before any op when the hard limit is lower or the raise is refused. `hardlink` opens no file, so it needs none.
- `cache` sets the page-cache state of the tree before the phase. Under `as-is`, the default, the tree stays as setup left it, warm on rank 0's node. On more than one node the other nodes read it as their own caches stand, often from storage, so the pooled latency can mix the two, and the phase's `cache.residency_min_pct` and `cache.residency_max_pct` show the lowest and highest residency over the nodes. Before the phase the runner stats each file of the tree on every node that runs it (`docs/timing-protocol.md`, Cache preparation), so on the other nodes the op looks the names up warm while it reads the file data as their caches stand. Use `cold` to read it alike on every node. Under `cold` setup fsyncs each tree file it builds before the close, so the drop can evict every page. Under `cold` rank 0 also copies the tree once for each event after the first, untimed, to `events/src<i>` in the run directory, fsyncing each file before the close, and op i of every rank copies from copy i, op 0 from the tree itself, so under `hardlink` or `reflink` `rank<r>/copy<i>` shares the data of tree copy i. The runner prepares the tree and every copy before the phase, with one drop, the site's `cache_drop` hook when it has one, and one residency check, so every event reads a tree that no earlier event of the rank read, and nothing runs between two ops. The ranks still share each event's tree, so a rank whose op starts later can find pages that another rank's op read. The copies take `events - 1` times `total_bytes` of space and setup time. Each copied file gets the `durability` action (default `close`), except under `hardlink`.
- Verify compares every file of every copy with the tree's manifest, and fails on a copied file that the manifest does not list. For `reflink` it also checks that every copied block is shared with the source, and names the first file with a block that is not. It skips blocks stored inline in the file's metadata, which btrfs copies on clone (inferred), and skips the whole check on a filesystem without the extent map call (FIEMAP), as on NFS, where the call itself gives EOPNOTSUPP or ENOTTY. Any other FIEMAP fault, or a failed close of the file it maps, counts as a storage error of verify, as below. For `hardlink` it checks that every copied file is its source file with a link count of at least 2, and names the first that is not. A mismatch fails the run with exit 4 and `verify_mismatch`. A verify read, or a listing of the walk, that meets a storage error leaves that file or directory unchecked, and verify still checks the rest. A listing that fails partway keeps the entries it returned before the error, so a file among them that the manifest does not list still fails the run with `verify_mismatch`, also when the listing or a type lookup of one of its entries then raises, as on EMFILE when the client runs out of file descriptors, and that error follows the mismatch. An entry whose type a `stat` cannot read counts as that storage error and is never judged as a file. The run then fails with exit 4: with `verify_mismatch` naming the first mismatch when there is one, and else with `scenario_error`, as `verify faults: read EIO 1, first verify: read of /mnt/x/prism-r/rank0/copy0/d0000/f00000003 raised EIO; 19 of 20 files checked`, which names each error by syscall and errno, the first with its path, and the files checked. A read that raises counts as skipped in that count, and so does each manifest file of a copy that verify would read after it.
- A reused `source_dir` must hold exactly the files its manifest lists; an extra or missing file fails the run with exit 2 and `validation`, naming the first such path, and a manifest that lists one path twice fails the same way, naming the path. Under `cold` with more than one event, `source_dir` fails the run with exit 2 and `validation` before setup, because op 0 would read `source_dir` and the later ops copies on the target, which mixes two filesystems in one phase. Set `events=1` to read a cold `source_dir`.
- Teardown removes the copies, and the tree when setup built it under the run directory, unless `keep=true`. It never removes `source_dir`.

## Reading the results

- `phases[].latency.p50_ns` is the time to copy the whole tree once. This is the main number. The answer line, the default chart of the run page, and the side-by-side row of `prism report` lead with this p50.
- p90 needs at least 10 ops in the phase and p99 at least 100, counting the ops of all ranks, as the `p90_ns` and `p99_ns` entries of `docs/metrics.md` say. So at the default `events=5`, `p90_ns` is null at 1 rank and `p99_ns` is null below 20 ranks.
- `phases[].throughput_bps` is payload bytes copied per second over all ranks. With `reflink`, this is logical bytes, not bytes moved.
- `phases[].ops_per_s` is tree copies per second.
- Every copy holds the tree's file bytes again, so `data_pattern` is `seeded:<seed>; distinct<=<total_bytes>`. At most `total_bytes` of the phase's `bytes` are distinct, so under `copy` and `copy_file_range`, storage that deduplicates or compresses data can store far fewer bytes than `bytes`, up to the ranks times `events` fewer. `scenario_version` 4 records the bound, and its ops and bytes are those of version 3.
- `status` `skipped` with `missing_dependency` means the target lacks the method you asked for. That is a finding, not a fault.
- `phases[].copy_offload` says, for a `copy_file_range` phase on NFS, whether the server did the copies. `client_share` is the `WRITE` bytes over the payload bytes: near 0 when the server copied, and about 1 when the client copied. `fallback_nodes` names the nodes that copied through the client. A phase with the caveat `copy not offloaded` timed client copies, at least on those nodes, or has a node whose copies its counters cannot show, so compare it with `method=copy`, not with an offloaded run.
- A bad result is a `copy_file_range` or `reflink` copy that is no faster than `copy`, or a copy time that grows sharply with more ranks.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `ops/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run workflow.copy_tree --target /tmp/prism-scratch --set num_files=200 --set total_bytes=8MiB --set events=3
```

On one node with 8 ranks, server-side copy on an NFS 4.2 mount, from the repository root:

```bash
prism launch --ranks 8 -- prism run workflow.copy_tree --target /mnt/shared/prism --set num_files=10000 --set total_bytes=1GiB --set method=copy_file_range
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

To test copy-on-write on one host, use btrfs, or an xfs image: `mkfs.xfs` 6.4.0 turns reflink on by default (measured 2026-10-18, `xfs_db -r -c version` lists `REFLINK`). ext4 and tmpfs exit 3. `reflink` over NFS needs a 4.2 mount whose server supports clone, which a ZFS volume exported over NFS may provide (not tested).

## Related

- [agent.session](agent.session.md)
- [workflow.tar](workflow.tar.md)
- [workflow.untar](workflow.untar.md)
- [workflow.git_clone](workflow.git_clone.md)
