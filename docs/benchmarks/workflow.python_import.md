# workflow.python_import: Python interpreter start and import

Each rank starts a fresh Python interpreter that imports one module, or with `env_profile=venv` every module of an environment PRISM generates on the target, `events` times, and PRISM times each start from the creation of its output pipes until the child has exited and its output has closed.

The [benchmark page](../../src/prism_bench/scenarios/docs/workflow.python_import.md) is the reference for running this benchmark.

## What it measures

How long one new Python process takes to start, import one module and exit, when its compiled bytecode (`.pyc`) lives on the storage under test and, if you point `python` or `search_path` there, its interpreter or module too. Many ranks starting at once turn this into a storm of small lookups, opens and reads on a shared directory.

**One op:** one interpreter start that imports one module. With `env_profile=venv` the record names the op of phase `import` one interpreter start that imports every module of a generated environment.

- One op runs `<python> -c "import <module>"` as a child process whose working directory is the rank's own directory on the target, `<target>/prism-workflow/<run_id>/rank<r>`, which stays empty. `python` defaults to the interpreter running PRISM (`sys.executable`), and `module` to `json`.
- Under `pycache=prefix` (the default) the child's `PYTHONPYCACHEPREFIX` is `<target>/prism-workflow/<run_id>/pycache`, one directory that every rank on every node shares. Without `env_profile`, setup does not make it: the first child that writes bytecode makes it.
- Under `pycache=tree` the child gets `PYTHONDONTWRITEBYTECODE=1` and no prefix, so it writes no bytecode and reads the `__pycache__` beside each module, as ranks importing one staged, read-only env do.
- The child runs in an environment PRISM builds, not the caller's: of the caller's variables only `LD_LIBRARY_PATH`, `LD_PRELOAD`, those starting with `PRISM_NC_`, and `PRISM_CHILD_GROUPS` when the local scheduler sets it, then the rank's `PATH`, `HOME` set to `home` in the rank directory, which no step makes, `LC_ALL=C`, `TZ=UTC`, `PYTHONHASHSEED` from `seed`, `PYTHONNOUSERSITE=1`, and PRISM's git settings. So the caller's `PYTHONPATH`, `PYTHONHOME`, and user site-packages never supply a module. `search_path`, when set, becomes the child's whole `PYTHONPATH`, after any `extra_path_entries`.
- The op moves 0 counted bytes (`rec.op(0)`), so every bytes and GB/s field is 0.
- What the child does on the target comes from CPython's import system, not from PRISM. Before exec it changes into the rank directory. For each module it loads from a `.py` file it opens the matching `.pyc` under the prefix, at the source's absolute path below `pycache/`. On a miss it reads the source from the interpreter's install, compiles it, stats the parent directories and makes the missing ones, writes the bytecode to its own temporary name (`<name>.pyc.<n>`, with a number that differs per process) opened with `O_CREAT|O_EXCL`, and renames it to the `.pyc` name. On a hit it reads the `.pyc`. The interpreter does this first for its start-up modules, such as `encodings`, before `-c` runs and before it looks in the rank directory, so in the first op they make `pycache/` and the install's path below it. Then `import <module>` runs: `-c` put the working directory first on `sys.path`, so the child stats it and lists it and finds no module there. It then loads the module and the modules it imports one at a time in the same way, and stats the working directory again before each top-level import.
- With the default `python` and `module`, the interpreter and its standard library come from wherever the interpreter running PRISM is installed, which is usually not the target. The target then sees only the rank directory lookups and the bytecode under the prefix.
- Without `env_profile` the runner never changes the page cache for this benchmark: the phase's policy is fixed at `as-is`. After the first op on a node, the bytecode it wrote or read is mostly in that node's page cache, so later reads may be served from there. With `env_profile` the phase takes `cache`.
- Each rank runs `events` ops (default 5), one after another, with no barrier between ops (`synchronized=False`) unless `herd=true`.
- `extra_path_entries=n` (default 0, at most 1000) puts n directories that do not exist, `<run_dir>/path/p000` and on, ahead of every other `PYTHONPATH` entry. Setup makes the empty `path` directory, so each interpreter start looks each entry up and misses on its name. Setup fails with `validation` (exit 2) when the entries make `PYTHONPATH` 32 pages or longer, which Linux refuses to start a process with.
- `env_profile=venv` has rank 0 build the seeded text tree of the env profile `env-venv@1` at `<run_dir>/envs/env0`, one more `envs/env<i>` per event after the first under `cache=cold`, and compile each site-packages into the bytecode prefix with `python -m compileall`, untimed, after which rank 0 hashes every file compileall wrote. Each op then runs a `-c` program that imports every module of its event's site-packages, reports one line per compiled module its interpreter loads with that module's size and CRC-32, and ends with the module count and `EDIT_SLOT` sum. `module`, `search_path`, and `pycache` other than their defaults fail validation. The phase takes `cache` and names the site-packages and the prefix with `ctx.cache_files`, and the record's `data_pattern` is `seeded:<seed>`.
- `herd=true` makes every rank, before each op after the first, gather on rank 0 whether any op failed and wait for its answer, so op i starts on every rank together and every rank stops after a failed op. The wait lies between ops. Each rank keeps each op's time, from just before its child starts to just after the cleanup that follows, as `op_ns` of its raw doc `r<rank>-import.json`.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Python interpreter start and import](figures/map/workflow.python_import.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Python interpreter start and import](figures/story/workflow.python_import.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Python interpreter start and import](figures/seq/workflow.python_import.svg)

## Runs on

**CPU.** CPU only. The scenario requires nothing and has no GPU code path. Each op starts one Python child process. A GPU package such as torch can be named in `module`, but only its import is timed, never device work.

- `requires` is an empty set: no torch, GPU, fio, git, conda, root or direct I/O.
- A Python interpreter at `python` (default: the one running PRISM) that can import `module`. `module` must be a dotted name of identifiers, which the child gets as `-c` text. Each `search_path` entry, a relative one taken from the rank directory, must be on the target's mount after symlinks resolve. Without `search_path` or `env_profile`, a `python` you set must sit in a directory on the target's mount, judged before its own symlink resolves. Otherwise setup fails with exit 2 and `context_conflict`, naming both mounts.
- Linux for `prism run`, because it reads `/proc/self/mountinfo` to find the target's mount. The group check after each op reads `/proc/<pid>/stat` where `/proc` exists, and where it does not it counts a group that killpg(2) still reaches as live. The local scheduler sets `PRISM_CHILD_GROUPS`, and then each op also records its child's process group.
- One shared mount that every node sees, when ranks run on more than one node: all ranks share the one bytecode directory under the run directory, and with `env_profile` the environments rank 0 builds.
- `examples/plans/python-import.yaml` imports `torch` from a venv on the target's mount. That is a CPU-side import of a large package, not GPU use.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | With `search_path` set, each rank first checks that every entry is on the target's mount. Without it and without `env_profile`, a `python` you set must be in a directory on the target's mount. At the defaults neither is set, so nothing is checked. Each rank then makes its own empty directory `<target>/prism-workflow/<run_id>/rank<r>` with `os.makedirs`, which also makes the run directory when it is missing, and with `extra_path_entries` the empty `path` directory, and checks the length of the child's `PYTHONPATH`. Without `env_profile` no tree is built and no bytecode directory is made: `pycache/` first appears in the timed phase, when the first child that misses writes a `.pyc`. With `env_profile`, rank 0 builds and compiles the environments while the other ranks wait at a barrier, and every rank names their files for cache preparation. For a generated environment, each rank starts its interpreter once to ask how it names the compiled file for `m.py`. |  |
| 2 | `prepare (cache)` | untimed | Without `env_profile` the phase's cache policy is fixed at `as-is`, so nothing is dropped, and the scenario names no file with `ctx.cache_files`, so the runner's residency pass covers none of its files: `cache.sample_files` is 0 and `residency_before_pct` 0.0, which measured nothing. Naming the env's files would make every node stat them just before `t0` and hide the cost of a cold start. With `env_profile` the runner brings the named environment and bytecode files to `cache`. Then a barrier and an agreement on every rank, and each rank reads its clock: `t0`. |  |
| 3 | `import` | timed | Per op, all inside the span: create two pipes, start two reader threads of the rank, `Popen` the child (fork, then in the child chdir to the rank directory, setsid, exec the interpreter, and `Popen` returns once exec succeeded), release the held stop signals, wait for the child's exit with `waitid(WNOWAIT)`, then wait up to `_DRAIN_S` = 1 s for the readers to see the pipes close. Under the local scheduler a `/proc/<pid>/stat` read and a group-record file create also fall in the span, after `Popen` returns, so they overlap the child's run. The child's own work inside the span is interpreter start (with the bytecode of its start-up modules under the prefix), `site` processing, the import (bytecode lookups under the prefix and, on a miss, a compile and a temp-file write and rename, and under `env_profile` a CRC-32 and a printed line for every compiled environment module it loads) and exit. | After the span closes: SIGKILL of the child's process group, the reap of the child with `wait4`, which returns its CPU time, and polling `/proc` until the group is empty, both together at most `_REAP_S` = 2 s after the kill. With `herd=true`, the gather and broadcast before each op after the first. These fall inside the phase window (lowering `ops_per_s`) but not in latency. The window runs from `t0` before `run_phase` to the clock read after it. |
| 4 | `verify` | untimed | Without `env_profile`, as at the defaults, `verify` returns at once, so nothing runs. With it, rank 0 checks each environment against its manifest by blake2b. As each op ended, the rank judged its printed module count and `EDIT_SLOT` sum against the environment. A rank judged the compiled-module lines only if its interpreter used rank 0's file names and its target path matched rank 0's after resolving `.`, `..`, and repeated slashes by name. The rank checked missing files and the size and CRC-32 of reads that returned bytes against setup's record. A read that failed with another errno went unjudged. A difference fails the run with `verify_mismatch` (exit 4). |  |
| 5 | `teardown` | untimed | Unless `keep=true`, each rank removes its rank directory. Rank 0 also removes the shared `pycache`, `envs`, and `path` directories that exist. Then each rank tries to remove the run directory and `prism-workflow`, and the last one finds them empty. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `latency.p50_ns` | Nearest-rank median of every op's span, pooled over all ranks (`ceil(0.5*n)`-th sorted value), null with fewer than 2 ops. | ns | The headline, read on the dashboard at `env_profile=none` and `herd=false`: the median time of one start plus import over the ops of all ranks. Lower is better. It mixes ops that compiled bytecode with ops that read it, in a share the record does not show. A p50 that rises sharply as ranks grow is the import storm. It includes PRISM's pipe, thread and fork/exec work and the interpreter's own CPU start, which the record does not separate from the storage's share. With `env_profile` one op is one start plus the import of the whole environment. |
| `latency.max_ns` | Largest op span pooled over all ranks. | ns | The slowest op. Under `pycache=prefix` it may be an op that compiled bytecode or a slow start that only read it. The record does not mark which ops compiled, so the gap to p50 is not a compile cost. |
| `latency.p90_ns / latency.p99_ns` | Nearest-rank p90 / p99 of the pooled spans, null below 10 / 100 ops in the phase. | ns | Like p50, they mix starts that compiled bytecode with starts that read it. All ranks share one bytecode prefix, so a rank's first op may find bytecode another rank wrote, and the slowest fifth of ops need not be first ops. A p99 of X ns is the nearest-rank 99th percentile: at least 99% of starts took X ns or less. |
| `onset_latency / herd_ratio` | `onset_latency`: the exact summary of each rank's first op span. `herd_ratio`: `onset_latency.p50_ns / latency.p50_ns`, null for one rank. | ns / ratio | Each rank's first op is the one most likely to compile and write bytecode, so `herd_ratio` shows how much slower first ops were than the median, not how many of them compiled. A ratio that grows with the rank count of the same job suggests that ranks starting at once slowed each other. |
| `ops_per_s` | `ops * 10**9 / wall_ns`, where `ops` sums all ranks and `wall_ns` is the longest rank window. | interpreter starts per second, all ranks | Higher is better. Includes every op, those that compiled bytecode among them, and the between-op kill and reap time, so it is lower than `world_size / p50`. Divide by node count for a per-node rate. |
| `child.user_us, child.system_us, child.io.rchar` | sums over the phase's interpreter children, from each child's `wait4` resource use and from the rise of each rank's `/proc/self/io` around the phase less the rank's own reads and writes, summed over ranks; `children` equals `ops` | us / bytes | The interpreters' CPU time, and in `child.io` the bytes and read calls of their starts. Every start also reads the interpreter's own modules, so compare `child.io.rchar` with a run that imports an empty module to see what the module itself reads. |
| `op_ns (raw doc, herd=true)` | per rank, each op's time from just before its child starts to just after the cleanup that follows, on the rank's own clock | ns | The largest `op_ns[i]` over the ranks is the slowest rank's time for op i, the time the herd took. Compare it with p50 to see how much the ranks slowed each other. It leaves out how far apart the ranks started op i. |
| `straggler_ratio / start_spread_ns / timing_quality` | `straggler_ratio`: the slowest working rank's duration over the lower median duration. `start_spread_ns`: the spread of rank start times mapped to rank 0's clock through the clock calibrations. `timing_quality`: `degraded` when 100 * `skew_bound_ns` > `wall_ns`, and also when the run has no end calibration and more than one rank. | ratio / ns / label | Whether ranks ran evenly and started together. First ops of different ranks contend on the shared bytecode only when they overlap, so a large start spread means less of that contention. |

**Caveats**

- At the defaults, `module=json` and `python=null`, the interpreter and the standard library load from where PRISM's own interpreter is installed, which is usually not the target. The target then sees only the bytecode under the prefix and the lookups in the empty rank directory.

## Workloads it characterizes

- **Job start of many training ranks and data-loader workers.** Every rank and worker starts Python and imports a large package tree from a shared env. At scale that is a burst of concurrent small lookups and reads (inferred).
- **Agent tool calls that start short Python processes.** `pycache=tree` models agents importing a staged, read-only shared env.
- **Shared venv or conda env on the storage.** Pointing `python` and `search_path` at an env on the target makes the op read the interpreter, stdlib and packages from it. `env_profile=venv` generates such an environment on the target and imports every module of it.
- **Developer and CI loops that rerun Python scripts.** Repeated short interpreter starts against a warm bytecode cache (inferred).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node, as in the 8-rank one-node examples of the benchmark page, so 256 ranks.
- Defaults: `events=5`, `module=json`, `python=null`, `pycache=prefix`, `env_profile=none`, `extra_path_entries=0`, `herd=false`, one shared target.
- `events` scales per rank, and `synchronized=False`. Before `t0` the ranks meet at a barrier and an agreement step. The op loop has no barrier between ops.
- M is the number of modules the import loads from `.py` files, json's own 4 among them. It depends on the Python version and the module and is not fixed by the code.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| ranks | 32 nodes x 8 | **256** |
| ops (interpreter starts) | 256 ranks x 5 events | **1280** |
| counted bytes | rec.op(0) | **0** |
| first ops, the most likely to compile | 1 per rank | **256 (20% of ops)** |
| later ops | 4 per rank | **1024** |
| private dirs | one empty rank<r> per rank, all in one run directory | **256** |
| shared bytecode files | one .pyc per module in one prefix tree that copies each source's absolute path | **M files. When ranks start together, up to 256 x M temp-file writes and renames race on the same names, and every later op looks them up and reads them (inferred)** |
| p50 / p90 / p99 index | ceil(0.5/0.9/0.99 x 1280) | **640th / 1152nd / 1268th sorted op** |
| which ops those land on | the record does not mark which ops compiled | **each mixes first and later ops, compiles and bytecode reads, in a share the record does not show** |

What scales with node count: concurrent starts (256 at `t0`), concurrent lookups, temp-file writes and renames into the one shared `pycache` tree on the ops that find no `.pyc`, mostly first ops, and lookup and read traffic for the shared `.pyc` files on every later op. What contends: the shared prefix directory and its parents. A p50 that holds flat from 1 to 256 ranks means the median start does not slow with scale, and ops_per_s of R means about R/32 starts per second per node. With the default `python` (`sys.executable`) the interpreter and stdlib come from wherever the interpreter that runs PRISM is installed. With the default `module=json` the target sees the bytecode-prefix traffic and the lookups in the empty rank directory, which is the working directory and which `-c` puts first on `sys.path`. These are counts from defaults, not measurements.
