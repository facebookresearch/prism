# workflow.untar

## What it tests

`workflow.untar` measures how long it takes to unpack an archive of many small files onto the storage, and checks that the unpacked files are intact.

## Why it matters

Jobs often start by unpacking code, an environment, or a small-file dataset onto shared storage. Unpacking creates thousands of files and directories in a burst. Each file needs at least a create on the server, so this step can take far longer than the archive size suggests.

## What it does

One op is one extraction of the whole archive.

- Setup has rank 0 build one seeded source tree, as `workflow.tar` does: `num_files` files (default 1000), `total_bytes` in all (default 64 MiB), `files_per_dir` per directory (default 1000).
- Each rank then writes its own plain archive of the tree to `rank<r>/archive.tar` in the run directory, untimed, with an fsync before the close, so a cold drop can evict every page. Each rank then judges each of its archives against the tree manifest, untimed, as `workflow.tar` verify does. A missing or damaged archive fails the run with exit 4 and `verify_mismatch`, naming the archive. A storage error of that read leaves the archive unchecked, and setup goes on. Unless another failure leads, the run then fails with exit 4 and `scenario_error`, as `setup faults: read EIO 1, first setup: read of /mnt/x/prism-r/rank0/archive.tar raised EIO; 0 of 1 archives checked`. A client limit, such as EMFILE, stops setup before the phase with exit 4 and `scenario_error`.
- One op extracts the rank's archive into a fresh directory, `rank<r>/extract<i>`, with the `data` extraction filter of Python's `tarfile`, ending each file with the `durability` action (default `close`). CPython added that filter in 3.10.12 and 3.11.4 (PEP 706), so on an older Python the run stops in setup with exit 3 and `missing_dependency`, before any phase. Extraction sets each file's mode and modification time after its data. A chmod or utime that the storage fails ends the run with exit 4 and `io_error`, naming the errno and the file, where `tarfile` by default only logs it, so the op would count its bytes with that step cut short. A close of the archive that the storage fails ends the run the same way, as `close of <path> raised EIO`, and so does a failed write of an extracted file. Each rank runs `events` ops (default 5) in one measured phase, `untar`, one op per event.
- If an op ends with an error other than an `OSError` or an `IoError`, such as tarfile's `archive ends inside <member>` or `invalid header`, the rank judges the archive the same way after the op. A missing or damaged archive fails the run with exit 4 and `verify_mismatch`. The message names the archive, then gives the op's error unless the archive's words already hold it. An archive that passes leaves the op's error as it is. A storage error of the op, such as EIO from a read of the archive, keeps its own kind and words. A storage error of the judging read follows the op's error as `untar faults: ...`, and a client limit on it joins the op error's notes.
- The `data` filter resolves each member's path inside the op, about 45 µs per member on tmpfs. 1,000 files of 16 KiB took 114.4 ms with the filter and 69.3 ms without it (measured 2026-11-03). That is about 40% of the op on tmpfs and about 19% on btrfs (measured).
- `cache` sets the page-cache state of the archive before the phase: `as-is` (the default), `cold`, or `warm`. Under `as-is` each archive stays as setup left it, warm on the node that wrote it, so the op mostly times the creates and writes. Under `cold` each rank also writes one more archive for each event after the first, `rank<r>/archive<i>.tar`, untimed, with an fsync before the close, and op i extracts archive i, op 0 `archive.tar`. Setup judges the extra archives the same way. The runner prepares every archive before the phase, with one drop, the site's `cache_drop` hook when it has one, and one residency check, so every event reads an archive that no earlier event read, and nothing runs between two ops.
- `durability=none` leaves every extracted file open until the phase ends, so setup raises the soft open-file limit, `RLIMIT_NOFILE`, to fit `num_files` times `events` of them beside the descriptors the rank holds and a margin of 64, and fails with exit 2 and `validation` before any op when the hard limit is lower or the raise is refused.
- `source_dir` reads an existing tree, or builds one there and keeps it. A reused `source_dir` must hold exactly the files its manifest lists; an extra or missing file fails the run with exit 2 and `validation`, naming the first such path, and a manifest that lists one path twice fails the same way, naming the path. A tree whose manifest does not match the params fails the same way.
- Verify first judges each archive the same way. A missing or damaged archive fails the run with `verify_mismatch`. The message names the archive before any extracted file. Verify compares the blake2b digest of every file of every extraction with the tree's manifest, untimed. A mismatch, or an extracted file that the manifest does not list, fails the run with exit 4 and `verify_mismatch`, and names the file. A verify read, or a listing of the walk, that meets a storage error leaves that file or directory unchecked, and verify still checks the rest. A listing that fails partway keeps the entries it returned before the error, so a file among them that the manifest does not list still fails the run with `verify_mismatch`, also when the listing or a type lookup of one of its entries then raises, as on EMFILE when the client runs out of file descriptors, and that error follows the mismatch. An entry whose type a `stat` cannot read counts as that storage error and is never judged as a file. The run then fails with exit 4: with `verify_mismatch` naming the first mismatch when there is one, and else with `scenario_error`, as `verify faults: read EIO 1, first verify: read of /mnt/x/prism-r/rank0/extract0/d0000/f00000003 raised EIO; 1 of 1 archives, 19 of 20 files checked`, which names each error by syscall and errno, the first with its path, and the files checked. A read that raises counts as skipped in that count, and so does each manifest file of an extraction that verify would read after it (`test_tree_verify_counts_each_planned_file_after_a_raise_as_skipped` in `tests/unit/test_workflow.py`).
- Teardown removes the archive, the extractions, and the tree when setup built it under the run directory, unless `keep=true`. It never removes `source_dir`.

## Reading the results

- `phases[].latency.p50_ns` is the time to unpack the whole tree once. This is the main number. The answer line, the default chart of the run page, and the side-by-side row of `prism report` lead with this p50.
- p90 needs at least 10 ops in the phase and p99 at least 100, counting the ops of all ranks, as the `p90_ns` and `p99_ns` entries of `docs/metrics.md` say. So at the default `events=5`, `p90_ns` is null at 1 rank and `p99_ns` is null below 20 ranks.
- `phases[].throughput_bps` is payload bytes written per second over all ranks.
- Every extraction writes the tree's file bytes again, so `data_pattern` is `seeded:<seed>; distinct<=<total_bytes>`. At most `total_bytes` of the phase's `bytes` are distinct, so on storage that deduplicates or compresses data, `throughput_bps` can count up to the ranks times `events` more bytes than the storage stored. `scenario_version` 3 records the bound, and its ops and bytes are those of version 2.
- `scenario_version` 4 opens the archive once per op and reads it as plain tar. Earlier versions let `tarfile` probe the gz, bz2, and xz formats first, each with its own open, read, and close of the archive inside the op, so a version 4 op makes three fewer opens and closes, and the summary keeps the two versions in separate cells.
- `phases[].ops_per_s` is extractions per second. Divide `num_files` by the p50 time to get files created per second.
- `phases[].straggler_ratio`, `start_spread_ns`, and `timing_quality` show whether the ranks ran evenly and started together.
- A bad result is an unpack time that grows sharply with more ranks. The record does not say which step of the unpack set that growth. `metadata.create` at the same rank counts on the same target shows whether file creates alone slow the same way.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `ops/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run workflow.untar --target /tmp/prism-scratch --set num_files=200 --set total_bytes=8MiB --set events=3
```

On one node with 8 ranks, a 10,000-file tree with fsync on every file, from the repository root:

```bash
prism launch --ranks 8 -- prism run workflow.untar --target /mnt/shared/prism --set num_files=10000 --set total_bytes=1GiB --set durability=fsync
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [workflow.tar](workflow.tar.md)
- [workflow.copy_tree](workflow.copy_tree.md)
- [metadata.create](metadata.create.md)
- [metadata.mkdir_tree](metadata.mkdir_tree.md)
- [agent.session](agent.session.md)
