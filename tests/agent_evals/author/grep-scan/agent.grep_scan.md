# agent.grep_scan

## What it tests

`agent.grep_scan` measures how fast one client can search a source tree the way grep does: list every directory, look up every file, then read every file whole.

## Why it matters

Coding agents and developers search code trees all the time. A search touches every file of the tree, so on shared storage the cost of listing directories and looking up files can matter more than the bandwidth. Timing the listing and the reading apart shows which one is slow.

## What it does

One op is one directory scan or one whole-file read.

- Setup writes each rank's own tree, untimed. The tree has `dirs` directories (default 20) of `files_per_dir` files (default 50) of `file_size` bytes each (default 16 KiB).
- Each rank searches only its own tree.
- Phase `scan` has one op per directory. One op lists the directory and looks up each file in it.
- Phase `read` has one op per file. One op opens the file, reads it whole, and closes it.
- `duration_s` stops each phase after that many seconds instead of at the end of the tree.
- After the phases, the run checks that every file still holds the bytes setup wrote. A file that differs fails the run with exit 4.

## Reading the results

- The `scan` phase's `latency.p50_ns` and `p99_ns` are the time to list one directory and look up its files.
- The `read` phase's `latency.p50_ns` and `p99_ns` are the time to read one file. Its `throughput_bps` is file bytes read per second over all ranks.
- `phases[].ops_per_s` is directories per second in `scan` and files per second in `read`.
- A bad result is a `scan` op that takes much longer than a `read` op, which means directory listing and file lookups are the bottleneck.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `ops/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root):

```bash
mkdir -p /tmp/prism-scratch
prism run agent.grep_scan --target /tmp/prism-scratch --set dirs=5 --set files_per_dir=20
```

On one node with 16 ranks, each searching a tree of 200 directories, from the repository root:

```bash
prism launch --ranks 16 -- prism run agent.grep_scan --target /mnt/shared/prism --set dirs=200 --set files_per_dir=100
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts.

## Related

- [agent.session](agent.session.md)
- [metadata.list](metadata.list.md)
- [metadata.stat](metadata.stat.md)
- [data.read](data.read.md)
