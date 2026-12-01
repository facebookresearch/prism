# workflow.conda

## What it tests

`workflow.conda` measures how long it takes to create, clone, and import from conda environments on the storage, with no network.

## Why it matters

Many research teams keep their Python environments in conda on shared storage. An environment can hold tens of thousands of small files. Creating one, cloning it per experiment, and importing from it on many ranks at once each touch many of those files.

## What it does

One op is one child process that installs, clones, or imports from an env.

- `spec` (required) is an explicit spec file, as `conda list --explicit --md5` prints it. A `spec` that cannot be read, or that lists no package, fails the run with exit 2 and `validation`.
- Setup copies every package of the spec, unpacked and as an archive, into a package cache for the run, untimed, and writes the cache's `urls.txt` from the spec. The source is `source_pkgs`, or the first conda package cache that holds them all, which setup finds with `conda info --json`. A missing package makes the run exit 3 with `missing_dependency`, naming the package file. PRISM never writes to `source_pkgs`.
- Setup copies the unpacked packages because conda 4.14.0 fails an offline install from a cache of archives alone, and from `file://` URLs (measured 2026-10-18). So `install` times the link step, not unpacking.
- `pkgs_dir=target` (the default) puts that cache on the target, `<target>/prism-workflow/<run_id>/pkgs`, and rank 0 fills it. `local` puts it in each node's temp directory, `<tempdir>/prism-<run_id>/pkgs`, and the first rank of each node fills it. With the cache on the same filesystem, conda hard-links the files. Across filesystems, it copies them.
- The run has three measured phases, each with `events` ops per rank (default 5), one op per event. Each op is one child process, timed until it has exited and its output has closed:
  - `install` creates a new env offline from the spec, `conda create --offline --quiet --yes -p rank<r>/env<i> --file rank<r>/explicit.txt`. Setup writes that copy of the spec into each rank's directory, untimed, because conda 26.3.0 to 26.10.0 choose the format of `--file` by its name before its content. They refuse an explicit spec named `spec.txt` or `requirements.txt` and read one named `explicit.txt`.
  - `clone` clones the rank's first env into a new env, `conda create --offline --quiet --yes --clone rank<r>/env0 -p rank<r>/clone<i>`.
  - `import` starts the Python of rank 0's first env and imports `modules` (default `json,sqlite3,ssl,decimal`), each module once, `rank0/env0/bin/python -c "import <modules>"`. Every rank imports that one env. The child starts in its rank directory, `rank<r>`, without any of your `PYTHON` variables, such as `PYTHONPATH`, `PYTHONHOME`, `PYTHONPYCACHEPREFIX`, or `PYTHONOPTIMIZE`, and with your user site-packages turned off. So a module in the directory you run prism from, on your own `PYTHONPATH`, or under `~/.local`, is never imported, and the child uses the env's own `__pycache__` on the target.
- The runner never changes the page cache between phases, so rank 0's env, which `install` just wrote, is warm on rank 0's node when `import` starts.
- Each phase's `cache.residency_before_pct` and `cache.sample_files` cover the files that phase reads, all outside the runner's workdir, on the node that wrote them. For `install` they are the unpacked packages and `urls.txt` of the run's package cache, not the archives beside them, on rank 0's node under `pkgs_dir=target` and on each node under `local`. Under `local` that cache sits in the node's temp directory, so the `install` residency is of node-local files, not of the target. For `clone` they are each rank's `env0`, on that rank's node, and for `import` rank 0's `env0`, on rank 0's node. The files are new in each run, and no other node reads them before the phase, so another node holds none of their pages. It names none of them, measures no file, and stays out of `cache.residency_min_pct` and `cache.residency_max_pct`. PRISM names no file on another node because the runner's `as-is` preparation stats each named file just before the phase, which would load the names and attributes that the op looks up and hide their cost in a multi-node run. On the node that wrote them, those names are already cached, and the stat can only refresh their attributes. Each phase names its files once the phase before it has ended, so the list is never timed.
- Every rank starts each phase at the same moment, so a sweep of rank counts shows the import storm of many ranks loading one env at job start.
- conda runs with a private home and an empty `CONDARC` inside the run directory, its package cache set to the run's, and Python's user site turned off. It gets neither your `XDG_CONFIG_HOME` nor any of your variables whose names start with `CONDA` or `PYTHON`, so a setting such as `CONDA_ALWAYS_COPY=true`, which makes `install` and `clone` copy files they would hard-link, or an active env's `.condarc` never changes what an op does. The only config conda can still read is the system-wide kind, under `/etc/conda`, `/var/lib/conda`, and conda's own install directory. conda adds each new env to `environments.txt` in its home, so the user's `~/.conda` never changes. Only the `conda info --json` that finds the default `source_pkgs` sees the user's home and variables, and it only reads. The node-facts step runs `conda --version` before setup with its home at `/dev/null`.
- A child exit other than 0, or a process it started that still holds its output a second after it exits, fails the run with exit 4 and `scenario_error`, unless the next bullet finds wrong data in the child's input. The message holds the return code and the last 20 lines of the child's error output, at most their last 4,096 characters.
- Setup records the size and blake2b digest of the rank's `explicit.txt` and, under `pkgs_dir=target`, of each regular file of the package cache's extracted packages and of its `urls.txt`. Rank 0 reads each of those cache files back from the target. If one of those reads meets a storage error, PRISM names the file in its `io_error` message and exits 4 before any phase starts. A child that fails in any phase has its rank read each recorded file again, and a file that is missing or altered becomes the run's error, `verify_mismatch` with exit 4, which names it, followed by the child's error. When a clone child fails, its rank then checks the child's error output and reads each `.json` record in the rank's `env0/conda-meta`. A record that the error output reports as corrupted, with `CorruptedEnvironmentError`, or that holds no conda package record, becomes the run's error the same way. A read that runs out of file descriptors stops the reread, and its words follow the child's error.
- When each child ends, after any timing stops, PRISM sends SIGKILL to the child's process group, whether or not the child succeeded. If a process of the group is still live 2 s later, that alone does not fail the run, and a phase that completes counts the child in `phases[].child.groups_live`. The kill and the wait for its processes to exit fall between ops, so they lower `ops_per_s` but not the latency.
- Under the `local` scheduler, PRISM records the process group of each child it starts and gives it `PRISM_CHILD_GROUPS`, so the queue waits for each process of that group that the supervisor proves is the run's, even after the rank is killed ([Campaigns on this host](../../../../docs/remote.md#campaigns-on-this-host)). PRISM writes the record just after the child starts. If both the rank and `prism launch` are SIGKILLed before then, the child goes unrecorded, and the queue does not wait for it.
- Verify reads each `.json` record in the `conda-meta` of every env and every clone of the rank, then lists their packages with `conda list --json` and compares their names, versions, and builds, untimed. Each env must hold exactly the spec.
- A clone can lack some packages of the spec by design. Before version 25.7.0, a conda clone never holds `conda` or `conda-env`. It also lacks every package whose dependencies or constraints name a package the clone lacks, and so on down the chain. `clone_env` in conda's `conda/misc.py` discards these on purpose (read in conda 4.14.0, 23.11.0, and 24.7.1), and conda prints them as packages that "cannot be cloned out of the root environment". For the Miniconda base env of conda 24.9.2, a dry-run clone lists `conda`, `anaconda-anon-usage`, which constrains `conda`, and `conda-libmamba-solver`, which depends on it. conda 25.7.0 and later clone every package (read in conda 25.7.0 `misc.py` and its changelog).
- Verify reads that set from the `conda-meta` records of the first env, `env0`, which every clone copies. A clone that holds none of it must hold exactly the spec less that set. Any other clone must hold exactly the spec. So a clone made by conda before or after 25.7.0 passes, and any other difference fails. A spec made from an env without conda, such as `-n myenv` below, leaves the set empty.
- A mismatch fails the run with exit 4 and `verify_mismatch`, and names the first package that differs. A `conda-meta` record that is listed but missing when PRISM opens it, that holds no conda package record, or that a failed `conda list` reports as corrupted with `CorruptedEnvironmentError`, fails the same way and is named. Any other storage error on the read of a record is no mismatch.
- Teardown removes the envs, the clones, and the run's package cache unless `keep=true`.

## Reading the results

- `phases[].latency.max_ns` per phase is the slowest rank's install, clone, or start with imports, and `p50_ns` the typical one. With `events=1` each rank runs one op, so on 2 ranks `p50_ns` is the faster rank's op and `max_ns` the slower's.
- p90 needs at least 10 ops in the phase and p99 at least 100, counting the ops of all ranks, as the `p90_ns` and `p99_ns` entries of `docs/metrics.md` say. So at the default `events=5`, `p90_ns` is null at 1 rank and `p99_ns` is null below 20 ranks.
- `phases[].ops_per_s` is child processes per second over all ranks. The ops move no counted bytes.
- `phases[].straggler_ratio`, `start_spread_ns`, and `timing_quality` show whether the ranks ran evenly and started together.
- `phases[].child` holds the CPU time and IO of each phase's install, clone, or import children. An install can use more CPU time than it lasts, when conda extracts packages with several threads.
- A bad result is an `import` max that grows sharply with ranks.
- `pkgs_dir=target` and `pkgs_dir=local` time different work, so an `install` slower under one of them says nothing about the storage. Under `target` the cache shares the env's filesystem, and `install` hard-links each file, so it times creates and links on the target. Under `local` the cache is on another filesystem, and `install` copies each file's bytes to the target. To judge the storage, compare `install` at one `pkgs_dir` across storage systems or rank counts.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `ops/s`.

## Run it

On a laptop, one rank. This needs conda on `PATH` and an existing env whose packages sit in a conda package cache. Replace `myenv` with a small env of yours:

```bash
mkdir -p /tmp/prism-scratch
conda list --explicit --md5 -n myenv > /tmp/prism-scratch/explicit.txt
prism run workflow.conda --target /tmp/prism-scratch --set spec=/tmp/prism-scratch/explicit.txt --set events=1
```

On one node with 8 ranks and the package cache on local disk, from the repository root:

```bash
prism launch --ranks 8 -- prism run workflow.conda --target /mnt/shared/prism --set spec=/mnt/shared/explicit.txt --set pkgs_dir=local
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with the spec readable on every node.

## Related

- [workflow.python_import](workflow.python_import.md)
- [workflow.untar](workflow.untar.md)
- [metadata.create](metadata.create.md)
