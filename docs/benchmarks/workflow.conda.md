# workflow.conda: Conda env install, clone and import

Every rank runs real conda and python child processes, offline, to create envs from an explicit spec, clone its first env, and start the Python of rank 0's env with a few imports, timing each child from start to exit.

The [benchmark page](../../src/prism_bench/scenarios/docs/workflow.conda.md) is the reference for running this benchmark.

## What it measures

How long the developer chores around a Python environment take when the env lives on the storage under test: creating a conda env from a package cache, cloning an env, and starting Python from a shared env with imports. Each op is a whole child process, so the time mixes metadata work (many small file links, creates, stats and opens), reads of small files, and the CPU cost of conda and Python themselves. It moves no counted bytes.

**One op:** one child process that installs, clones, or imports from an env, timed from the creation of its two output pipes until it has exited and its output has closed.

- `install` runs `conda create --offline --quiet --yes -p rank<r>/env<i> --file rank<r>/explicit.txt` for i in 0..events-1.
- `clone` runs `conda create --offline --quiet --yes --clone rank<r>/env0 -p rank<r>/clone<i>`, so every clone of a rank copies that rank's env0.
- `import` runs `<run>/rank0/env0/bin/python -c "import json, sqlite3, ssl, decimal"` with the cwd set to the rank's own directory `rank<r>` and the same environment conda gets (below), so none of the caller's `PYTHON` variables and no user site-packages. Every rank on every node starts the same env, rank 0's `env0`.
- Every child gets the caller's environment without any variable whose name starts with `CONDA` or `PYTHON` and without `XDG_CONFIG_HOME`, plus `HOME` and `CONDARC` inside the run directory (`<run>/conda-home`, one directory shared by all ranks, with an empty `condarc`), `CONDA_PKGS_DIRS` set to the run's package cache, and `PYTHONNOUSERSITE=1`. So a caller setting such as `CONDA_ALWAYS_COPY=true` cannot turn hard links into copies.
- Because the explicit spec bypasses the solver and setup pre-extracts every package, an install times conda's link step, not download, solve or unpack: hard links from a same-filesystem cache (copies across filesystems), plus a full rewritten copy of every file that embeds the install prefix (such as shebang scripts and some shared libraries and text files), plus the conda-meta records (inferred from conda's link behavior).
- Each phase names the files it reads with `ctx.cache_files`, only on the rank that wrote them, so the runner's `as-is` preparation stats and measures them on that node only: for `install` the unpacked packages and `urls.txt` of the run's cache (named in setup by the seeding rank), for `clone` each rank's `env0` (named by each rank after `install`'s t1), for `import` rank 0's `env0` (named by rank 0 after `clone`'s t1). Another node names none, so the runner's stat does not warm their names there.
- Every rank starts each phase after a barrier and an agreement, and then runs its own `events` children back to back with no wait between ranks (`synchronized=False`). There is no `duration_s` param, so each phase is fixed work: `events` ops per rank.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Conda env install, clone and import](figures/map/workflow.conda.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Conda env install, clone and import](figures/story/workflow.conda.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Conda env install, clone and import](figures/seq/workflow.conda.svg)

## Runs on

**CPU.** CPU only. There is no GPU or torch code path. Each rank is one PRISM process that starts one conda or python child process per op and waits for it. Two threads of the rank read the child's output pipes. The CPU cost of conda's own Python start and of the env interpreter's start is inside every op span.

- `conda` on PATH on every node (the only declared requirement). The runner checks it with `shutil.which` and fails with exit 3 `missing_dependency` when absent.
- An explicit spec file (`spec`, required), as `conda list --explicit --md5` prints it, readable on every rank. An unreadable or empty spec exits 2 `validation`.
- A source package cache holding every spec package both extracted and as an archive: `source_pkgs`, or else the first `pkgs_dirs` entry of `conda info --json` (one child run in the caller's own environment) that holds them all. Otherwise exit 3 `missing_dependency`. No network is used (`--offline`).
- No root, no GPU, no fio, no git, no direct I/O.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Untimed. Every rank parses the spec and writes a copy of it as `rank<r>/explicit.txt`. Rank 0 creates `<run>/conda-home` and an empty `condarc`. The seeding rank (rank 0 under `pkgs_dir=target`, local rank 0 of each node under `local`) copies each package's extracted directory and archive from the source cache into the run's cache `pkgs/` and writes `urls.txt`. With `source_pkgs` null it first runs `conda info --json` to find the source. The seeding rank names the unpacked packages and `urls.txt` as `install`'s read set. | Everything. The copies are setup cost, recorded only as `setup_ns`. |
| 2 | `prepare (each phase)` | untimed | Untimed. Every phase uses cache policy `as-is`, so nothing is dropped or warmed. On each node the ranks split the files that the node's ranks named for the phase, and each stats its share. The node's lowest rank also stats the regular files under the runner's workdir `<target>/prism-<run_id>`, where this scenario writes nothing, and estimates the page-cache residency of all of them (mincore) for the record. A node that named no file measures no file and stays out of min and max. | All of it. Then come a barrier and an agreement before t0. |
| 3 | `install` (op: one `conda create --file` child) | timed | Window t0..t1 per rank (`time.perf_counter_ns`). Each of `events` ops: two pipe(2) calls and two reader threads, `subprocess.Popen` (fork and exec, the child leads a new session) of `conda create --offline --quiet --yes -p rank<r>/env<i> --file rank<r>/explicit.txt`, the whole conda run (its own Python start, reading the spec and the package cache, creating the env tree by hard links from a same-filesystem cache or copies across filesystems, writing conda-meta, adding the env to `conda-home/.conda/environments.txt`), waitid until exit, and up to 1 s (`_DRAIN_S`) more for the output pipes to close. Under the local scheduler, one file create in the supervisor's group directory also falls inside the span. | After each op span: SIGKILL of the child's process group, its reap, and a poll of /proc until the group is empty (up to 2 s, `_REAP_S`). These lie inside the phase window, so they lower `ops_per_s` but not latency. After t1, each rank names its `env0` as `clone`'s read set, untimed. |
| 4 | `clone` (op: one `conda create --clone` child) | timed | Same child timing as install. Each op runs `conda create --offline --quiet --yes --clone rank<r>/env0 -p rank<r>/clone<i>`: conda reads env0's package records and builds a new env from the run's package cache (inferred from conda's clone path). | Group kill and reap between ops, as in install. After t1, rank 0 names its `env0` as `import`'s read set, untimed. |
| 5 | `import` (op: one python start with imports) | timed | Same child timing. Each op execs `<run>/rank0/env0/bin/python -c "import <modules>"` with cwd `rank<r>`: dynamic loading of the interpreter and its libraries from env0, site setup, and the imports (stat, open and read of .py, .pyc and extension modules in env0). Every rank of every node reads the one env0. On rank 0's node it is likely still in the page cache from install, and no other node has read it before the phase. On another node the first op reads it from the server, and later ops may find it in that node's page cache. | Group kill and reap between ops. |
| 6 | `verify` | untimed | Untimed, every rank. The rank reads the conda-meta records of its `env0` itself. Then, for each of its `events` envs and `events` clones, it reads that prefix's conda-meta records (env0's only once), runs `conda list --json -p` (one child each), and compares (name, version, build) sets with the spec. A record that is not a conda package record, or one that a failed `conda list` names in a CorruptedEnvironmentError, is wrong data. Each env must equal the spec. A clone must equal the spec, or the spec minus the set conda before 25.7.0 leaves out of clones (conda, conda-env and their dependents, read from env0's conda-meta), when the clone holds none of that set. | All of it. The runner's agreement after verify keeps any rank from tearing down early. |
| 7 | `teardown` | untimed | Untimed. Unless `keep=true`, each rank removes `rank<r>/`, rank 0 removes the shared `pkgs` and `conda-home`, local rank 0 removes the node-local cache under `local`, and the last rank removes the empty run directories. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `phases[].latency.p50_ns` | nearest-rank median of every op span of every rank in the phase, pooled, and null when the phase has fewer than 2 ops | ns | Lower is better. The typical time of one env install, one clone, or one python start with imports, including conda's or Python's own CPU and startup cost. The dashboard headline is install `max_ns` at `pkgs_dir=target`, the slowest install (lower is better). At 1 rank with events=1, the benchmark page's laptop example, p50 is null in every phase, and `max_ns` is that one op. |
| `phases[].latency.p90_ns / p99_ns` | nearest-rank p90 and p99 of the pooled op spans, null below 10 and 100 pooled ops | ns | Lower is better. A p99 of X is the nearest-rank 99th percentile: at least 99% of children took X or less. At events=5, p90 needs 2 or more ranks and p99 needs 20 or more ranks. |
| `phases[].ops_per_s` | sum of ops over all ranks * 1e9 / wall_ns, wall_ns = max over ranks of (t1 - t0) | child processes per second (ops/s) | Higher is better. Aggregate child processes per second for the whole job. The window also holds the group kill and reap after each child, so this is a little below ranks / mean latency. |
| `phases[].bytes / throughput_bps` | every op records 0 bytes (`rec.op(0)`) | bytes | Always 0. The dashboard leaves out GB/s for this benchmark. Read latency and ops/s only. |
| `phases[].child.user_us, system_us, io` | sums over the phase's install, clone, or import children, from each child's `wait4` resource use and from the rise of each rank's `/proc/self/io` around the phase less the rank's own reads and writes, summed over ranks; `children` equals `ops` | us / bytes | The CPU time and IO of each phase's children. An install can use more CPU time than it lasts, when conda extracts packages with several threads. `io` is null off Linux, and `io_unknown` says why. |
| `phases[].straggler_ratio` | max over ranks of rank duration / lower median of working rank durations | ratio | 1.0 means every rank took as long as the median rank. A value of 2 means the slowest rank took twice the median, such as a rank whose node shares the target cache badly or the rank 0 node with a warm env in import. |
| `phases[].timing_quality` | "degraded" when 100 * skew_bound_ns > wall_ns, else "good" | label | With multi-second conda ops, start skew is rarely a problem. Degraded means the ranks' starts were not close enough to trust the window. |
| `phases[].cache.residency_before_pct, residency_min_pct, residency_max_pct` | percent of the bytes of the files a node named for the phase, plus its workdir files, resident in that node's page cache just before t0 (mincore over a sample). Of the nodes that measured a file, the first in rank order supplies `residency_before_pct`, and min and max span those nodes | percent | Under the default `as-is`, a state report, not a limit. Only the node that wrote a phase's files names them, so `residency_before_pct` is node 0's (rank 0 seeded the cache and wrote the env `import` reads). In `install` and `import`, node 1 measures no file and stays out of min and max, so both are node 0's. In `clone` each node measures its own ranks' `env0`. |

## Workloads it characterizes

- **Shared conda environments for research teams.** Teams keep conda envs on shared storage. An env holds many small files, and creating one is a metadata storm of links and creates (the motivation that the benchmark page gives).
- **Job-start import storm.** When a multi-node job starts, every rank starts Python from the same env at once. The import phase reproduces that by having every rank start rank 0's env0 at the same moment.
- **Per-experiment env clones and CI env builds.** Cloning an env per experiment or building envs in CI from a pinned spec. Clone and install time the link step of each (inferred).
- **Agent swarms or batch tools that create throwaway envs.** Many concurrent `conda create` runs against one package cache on shared storage, which is what install does at many ranks with `pkgs_dir=target` (inferred).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, the site interview's default when the partition's GPU count is not known, so 256 ranks.
- Default params: events=5, pkgs_dir=target, modules json,sqlite3,ssl,decimal, keep=false.
- The spec lists P packages whose extracted trees hold F files and B bytes in total, of which B_prefix bytes are in files that embed the install prefix. These depend on the user's spec, so totals are given in P, F, B and B_prefix.
- `events` scales per rank, so total ops grow with ranks.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| ranks | 32 nodes x 8 | **256** |
| ops per phase | 256 ranks x 5 events | **1,280** |
| ops in the run | 3 phases x 1,280 | **3,840 child processes** |
| env trees created | 1,280 installs + 1,280 clones | **2,560 envs, about 2,560 x F file entries on the target** |
| data bytes written by envs, pkgs_dir=target | same filesystem: most files hard-linked, prefix-bearing files rewritten as full copies, so 2,560 x B_prefix | **about 2,560 x B_prefix, plus conda-meta records (B_prefix is a spec-dependent part of B)** |
| data bytes written by envs, pkgs_dir=local | 2,560 x B (copies across filesystems) | **2,560 x B** |
| package cache copies in setup | target: 1 seeding rank; local: 1 per node | **target: 1 cache on the target; local: 32 caches, one per node's temp dir** |
| python starts reading rank0/env0 | 256 ranks x 5; off rank 0's node: 31 nodes x 8 ranks x 5 | **1,280 starts against one env, 1,240 of them from the 31 nodes that did not write it (their page cache of it may be cold)** |
| p90 / p99 available | 1,280 >= 10 and >= 100 | **both present** |
| entries appended to the shared environments.txt | one per install and clone (conda behavior) | **2,560 appends to one file in the shared conda-home** |

What scales with nodes: total children, env trees and links on the target, and the readers of rank0/env0. What contends: under pkgs_dir=target every rank links from the same cache files (shared inodes) and all ranks write into one run directory, and in import all 256 ranks read one env. An install p50 of X s means one rank's env create took X s with 255 others doing the same. ops_per_s of Y means about Y/32 children per node per second. Comparing pkgs_dir=target with local compares hard links against full copies, not the same work. These are arithmetic from defaults, not measurements.
