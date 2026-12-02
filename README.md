<h1 align="center"><img src="docs/assets/prism-preview-dark.png" alt="PRISM" width="540"></h1>

PRISM is a vendor-neutral benchmark for shared POSIX filesystems used in AI research. It runs realistic file-access patterns on one or many nodes, verifies the POSIX guarantees those workloads rely on, and records every measurement and check to help compare filesystems, tune mounts, and determine whether a mount fits a workload.

## Why PRISM

AI research clusters tend to keep a lot of state on shared filesystems: datasets, checkpoints, conda environments, git checkouts, Python packages, and the workspaces of coding agents. Each of these uses the storage in its own way. A data loader reads large files from every rank at once. A checkpoint writes one burst from every rank while training waits for it. A Python import or a conda install makes thousands of small metadata calls. A fleet of agents creates, edits, and renames small files while agents on other nodes poll for them. Much of this work also depends on guarantees between clients: a file renamed into place is seen whole or not at all, a lock keeps other clients out, and a file that one node closes is current when another node opens it.

Bandwidth and metadata benchmarks such as fio, IOR, and mdtest measure the storage below these workloads. A filesystem can do well on them and still make Python imports slow, stall a checkpoint, or show a torn file to a reader on another node. PRISM measures the workloads themselves, so its results answer the question that a researcher or a storage team asks: how will this filesystem run our work?

For an Infra team that spins up and tears down AI research clusters across on-premises and various cloud providers with a variety of storage solutions, it is incredibly challenging to generate an answer whether a particular cluster meets a research labs' expectations across the diverse flows.

## What PRISM does

- **Runs real research work.** The benchmarks call `torch.save` and PyTorch distributed checkpoints, git, conda, tar, Python imports, coding-agent steps, and SQLite, beside metadata and data benchmarks, on one rank or across many ranks and nodes. Data and metadata jobs can also run beside a second load, to measure how much it changes their numbers.
- **Granular Measurement.** An operation's latency covers only that operation. A phase's rates divide by its timed window, which leaves out setup, cache preparation, verification, and teardown but can hold five kinds of work between operations, such as judging reads, freeing checkpoint loads, and lockstep rounds. That work lowers rates but not latency ([docs/timing-protocol.md](docs/timing-protocol.md#judging-reads-between-ops)). For each benchmark that `tests/fixtures/scenario_contract.json` does not exempt, a contract checker compares the record with the file calls that the timed operations made, and CI fails the benchmark when they differ. That file gives the reason for each exemption.
- **Checks what it measures.** With its default params, every benchmark but `fio.job` and `workflow.python_import` checks that its work happened, such as reading back the data it wrote. [docs/fault-matrix.md](docs/fault-matrix.md#cells) lists which planted faults, such as `corrupt_byte` and `lost_write`, each benchmark catches. The benchmarks of the POSIX guarantees, agent, and agent swarm families also check properties such as `close_to_open`, `atomic_replace`, and `fcntl_exclusion` across clients, and fail the job when the filesystem breaks a promised property ([docs/posix-semantics.md](docs/posix-semantics.md)).
- **Records Runs.** Each job writes one JSON record with its numbers, latency histograms, the mount and its options, the client state, and every check. `prism report --out` turns the records into CSV tables and a static dashboard ([docs/dashboards.md](docs/dashboards.md)).
- **Answers your questions, with your bounds.** Compare two mount configurations, two systems, or a sweep of file size, block size, ranks, or nodes ([docs/studying-performance.md](docs/studying-performance.md)). A qualification plan turns the records into one verdict on a mount: `pass`, `fail`, or `inconclusive`. PRISM ships no storage thresholds and no defaults tuned to one vendor or site, so every pass or fail bound is a criterion in a plan that you write.

[docs/known-issues.md](docs/known-issues.md) lists what PRISM does not yet qualify or measure. Read it before you trust a number or a verdict.

## Benchmarks

Each row links a benchmark's page and quotes the first sentence of what it tests. The page also says why that matters, what the benchmark does to the storage, how to read its results, and how to run it. The [benchmark index](docs/README.md#benchmarks) adds the metrics to read first. `python tools/gen_docs.py` writes this table from the pages.

<!-- gen:benchmarks -->
| Benchmark | Family | What it tests |
| --- | --- | --- |
| [metadata.create](src/prism_bench/scenarios/docs/metadata.create.md) | Metadata | `metadata.create` measures how fast clients create new files. |
| [metadata.delete](src/prism_bench/scenarios/docs/metadata.delete.md) | Metadata | `metadata.delete` measures how fast clients delete files. |
| [metadata.list](src/prism_bench/scenarios/docs/metadata.list.md) | Metadata | `metadata.list` measures how fast a client lists a directory, with or without a lookup of every entry. |
| [metadata.mkdir](src/prism_bench/scenarios/docs/metadata.mkdir.md) | Metadata | `metadata.mkdir` measures how fast clients create directories side by side in one parent directory. |
| [metadata.mkdir_tree](src/prism_bench/scenarios/docs/metadata.mkdir_tree.md) | Metadata | `metadata.mkdir_tree` measures how fast clients build nested directory trees, one directory at a time, level by level. |
| [metadata.rename](src/prism_bench/scenarios/docs/metadata.rename.md) | Metadata | `metadata.rename` measures how fast clients rename files within a directory. |
| [metadata.stat](src/prism_bench/scenarios/docs/metadata.stat.md) | Metadata | `metadata.stat` measures how fast clients look up the attributes of existing files. |
| [data.read](src/prism_bench/scenarios/docs/data.read.md) | Data | `data.read` measures read throughput and latency when many clients read whole files, or ranges of them, at once. |
| [data.write](src/prism_bench/scenarios/docs/data.write.md) | Data | `data.write` measures write throughput and latency when many clients write whole files at once. |
| [fio.job](src/prism_bench/scenarios/docs/fio.job.md) | Data | `fio.job` measures the raw data-path limits of the storage with standard fio jobs: large sequential reads and writes, small random reads and writes, and a mix. |
| [workflow.conda](src/prism_bench/scenarios/docs/workflow.conda.md) | Research workflow | `workflow.conda` measures how long it takes to create, clone, and import from conda environments on the storage, with no network. |
| [workflow.copy_tree](src/prism_bench/scenarios/docs/workflow.copy_tree.md) | Research workflow | `workflow.copy_tree` measures how long it takes to copy a tree of many files. |
| [workflow.git_clone](src/prism_bench/scenarios/docs/workflow.git_clone.md) | Research workflow | `workflow.git_clone` measures how long it takes to check out a git repo onto the storage. |
| [workflow.python_import](src/prism_bench/scenarios/docs/workflow.python_import.md) | Research workflow | `workflow.python_import` measures how long a new Python process takes to start and import one module, or every module of an environment that PRISM generates on the storage, with its compiled bytecode kept on the storage. |
| [workflow.tar](src/prism_bench/scenarios/docs/workflow.tar.md) | Research workflow | `workflow.tar` measures how long it takes to pack a tree of many files into one archive on the storage. |
| [workflow.untar](src/prism_bench/scenarios/docs/workflow.untar.md) | Research workflow | `workflow.untar` measures how long it takes to unpack an archive of many small files onto the storage, and checks that the unpacked files are intact. |
| [checkpoint.dcp_load](src/prism_bench/scenarios/docs/checkpoint.dcp_load.md) | Checkpoint | `checkpoint.dcp_load` measures how long it takes to load a checkpoint that is split across all ranks, with each rank reading only its own part. |
| [checkpoint.dcp_load_full](src/prism_bench/scenarios/docs/checkpoint.dcp_load_full.md) | Checkpoint | `checkpoint.dcp_load_full` measures how long it takes every rank to read a whole sharded checkpoint, not only its own part. |
| [checkpoint.dcp_save](src/prism_bench/scenarios/docs/checkpoint.dcp_save.md) | Checkpoint | `checkpoint.dcp_save` measures how long it takes to save a checkpoint that is split across its writers, every rank by default, with every writer writing its part at once. |
| [checkpoint.torch_load](src/prism_bench/scenarios/docs/checkpoint.torch_load.md) | Checkpoint | `checkpoint.torch_load` measures how long it takes every rank to load a model checkpoint onto its own device, the way data-parallel training resumes. |
| [checkpoint.torch_save](src/prism_bench/scenarios/docs/checkpoint.torch_save.md) | Checkpoint | `checkpoint.torch_save` measures how long it takes to save a model checkpoint as one file per writer, the way data-parallel training saves. |
| [coord.append](src/prism_bench/scenarios/docs/coord.append.md) | POSIX guarantees | `coord.append` checks that when many clients append records to one shared log file, every record lands whole, once, with none lost or mixed. |
| [coord.claim](src/prism_bench/scenarios/docs/coord.claim.md) | POSIX guarantees | `coord.claim` checks that when several clients try to take the same task by renaming its file, exactly one wins and knows that it won. |
| [coord.lock](src/prism_bench/scenarios/docs/coord.lock.md) | POSIX guarantees | `coord.lock` checks that a file lock keeps other clients out, so a shared counter that each client updates under the lock never loses an update. |
| [coord.pingpong](src/prism_bench/scenarios/docs/coord.pingpong.md) | POSIX guarantees | `coord.pingpong` checks that when one client writes and closes a file, another client that opens it next reads the new data, whole and current. |
| [coord.replace](src/prism_bench/scenarios/docs/coord.replace.md) | POSIX guarantees | `coord.replace` checks that a reader sees a whole old or whole new file while a writer replaces it, never a torn, missing, or older one. |
| [coord.visibility](src/prism_bench/scenarios/docs/coord.visibility.md) | POSIX guarantees | `coord.visibility` times how long another client polls before it sees a change to a file, its create, its removal, or a new mtime, and brackets the delay from the change to that client's first read of it. |
| [agent.session](src/prism_bench/scenarios/docs/agent.session.md) | Agent (experimental) | `agent.session` measures how the storage handles many coding agents at once, each running a closed-loop synthetic step. |
| [agent.tools](src/prism_bench/scenarios/docs/agent.tools.md) | Agent (experimental) | `agent.tools` measures how long the tool calls of coding agents take on the storage, when each agent runs its calls as real programs, such as sed, grep, ls, git, and python3, on its own clone of a seeded repository. |
| [swarm.board](src/prism_bench/scenarios/docs/swarm.board.md) | Agent swarm (experimental) | `swarm.board` times how long readers on other clients poll before they see a new post on a shared message board, brackets the delay from the publish to each reader's first try that saw it, and checks that every read shows a whole board, never a torn, partial, missing, or older one. |
| [swarm.checkout](src/prism_bench/scenarios/docs/swarm.checkout.md) | Agent swarm (experimental) | `swarm.checkout` measures how long agents take to fork, commit, and remove git worktrees of one shared repository, and checks that a job on another client reads exactly what each agent committed. |
| [swarm.eventlog](src/prism_bench/scenarios/docs/swarm.eventlog.md) | Agent swarm (experimental) | `swarm.eventlog` measures how fast single writers append records to a log and seal them into immutable segments, and how soon and how safely a consumer on another node finds each sealed segment through the writer's manifest and reads it. |
| [swarm.publish](src/prism_bench/scenarios/docs/swarm.publish.md) | Agent swarm (experimental) | `swarm.publish` measures how long it takes to publish a whole directory tree to shared storage with a receipt written last, and checks that clients reading after the receipt find every file whole and unchanged. |
| [swarm.sqlite](src/prism_bench/scenarios/docs/swarm.sqlite.md) | Agent swarm (experimental) | `swarm.sqlite` measures how long a SQLite transaction takes to commit when many clients use databases on the same storage, and checks that clients sharing one database lose no update. |
| [swarm.state](src/prism_bench/scenarios/docs/swarm.state.md) | Agent swarm (experimental) | `swarm.state` measures how fast many clients can update a shared store of small state files at once, and checks that no update is lost and no version has two winners. |
| [selftest.sleep](src/prism_bench/scenarios/docs/selftest.sleep.md) | Calibration | `selftest.sleep` checks that the runner and its timing work, with no storage involved. |
<!-- /gen:benchmarks -->

## Install

[docs/start-here.md](docs/start-here.md) takes you from a fresh clone to the dashboard of a campaign on your cluster, in seven steps whose commands CI checks. PRISM needs Python 3.10 or later.

PRISM's distribution is named `prism-storage-bench`, and the `prism-bench` project on PyPI is unrelated to it. To install a release from PyPI, run:

```bash
pip install prism-storage-bench
```

To develop PRISM, install it from a clone of this repository. From the repository root, run:

```bash
make
. .venv/bin/activate
```

`make` creates a venv in `.venv` with `python3`, or with the interpreter that `PYTHON` names, and runs `pip install -e '.[dev]'` in it. When `python3` is older than 3.10, `make` stops with a message: run `make PYTHON=python3.10`, or name a later Python. To install PRISM into an environment that you already have, run `pip install .` instead.

Some benchmarks need more. The checkpoint benchmarks need the torch extra, `make install EXTRAS=dev,torch` or `pip install '.[torch]'`, and `api=fsspec` on the metadata and read benchmarks needs the fsspec extra, `pip install '.[fsspec]'`. For a release from PyPI, write the extra after the distribution's name, as in `pip install 'prism-storage-bench[torch]'`. The DCP benchmarks also need numpy, which the torch extra installs. `fio.job` needs fio, `workflow.conda` needs conda, and `workflow.git_clone`, `swarm.checkout`, and `agent.tools` need git, as `agent.session` does under `start_method=git_worktree`. PRISM does not install these three tools. `prism list --json` gives the `requires` of every scenario. [CONTRIBUTING.md](CONTRIBUTING.md) says how to run CI's checks with `make check`.

## Quickstart

Run `selftest.sleep` on one rank against `/tmp`, then report the record it writes:

```console
$ prism run selftest.sleep --target /tmp --out out
out/selftest.sleep-20261102T215921Z-eda90355.json
sleep  1000 ops  0 bytes  0.00 GB/s  0.00 GiB/s
$ prism report out
answers for run btrfs:/tmp
  selftest.sleep: client on btrfs:/tmp at ranks 1 · phase sleep: wire ops per op not recorded on btrfs; client drift none

target /tmp btrfs /dev/vda3 compress-force=zstd:3,discard,relatime,rw,space_cache=v2,ssd,subvol=/,subvolid=5

job_id  scenario        phase  ranks  GB/s  GiB/s  ops/s        p99      timing  status
-       selftest.sleep  sleep  1      -     -      992.1 ops/s  1.01 ms  good    ok

client causes per phase: read before and after each phase, not inside it
job_id  phase  node  target  wire/op  md depth  data depth  slots/send  backlog/send  retrans  state ops  revalidations  silly renames  inodes free  avail  memory.max
-       sleep  0     /tmp    -        -         -           -           -             -        -          -              -              +0           +0 B   max

disclosure
...
```

The output cuts the disclosure block to `...` and leaves out the progress lines that PRISM prints on stderr. `selftest.sleep` moves no data. Each of its 1000 ops sleeps 1 ms, so about 1000 ops/s and a p99 near 1 ms show that the runner and its timing work on this host. The job works in a fresh directory under `--target`, removes it at the end, and writes its record to `out/<run_id>.json`. `prism report` reads each record in `out` and prints the run's answers, then the target line, a table of the phases, the client causes table, and the disclosure block. `selftest.sleep` is a control with no answer line of its own, so the answers hold only its client line. The client line and the client causes table give the client counters around each phase. On a local filesystem such as btrfs, the client line says that no wire ops were recorded, and the table's NFS cells read `-`.

[docs/quickstart.md](docs/quickstart.md) goes on from here, with JSON output, the commands that describe PRISM, and jobs on several ranks. [docs/walkthroughs.md](docs/walkthroughs.md) runs one benchmark of each family on a test bed.

## Run on one host or on a Slurm cluster

`prism run` runs a job on the host where you type it, and `prism launch` starts several ranks there ([Run on one host](docs/quickstart.md#run-on-one-host)). `prism remote` drives a Slurm cluster from your laptop: it deploys PRISM, runs a plan as a campaign, refuses a submit whose node-hour bound is above the limit you approve, and fetches the records for `prism report` ([docs/slurm.md](docs/slurm.md), [Run on a cluster](docs/guides.md#run-on-a-cluster)). [One host or a Slurm cluster](docs/README.md#one-host-or-a-slurm-cluster) compares the two.

## Use a coding agent

A coding agent such as Claude Code, Codex, or OpenCode can run PRISM for you. Start it at the root of this repository, where [AGENTS.md](AGENTS.md) is its guide and the skills in [.agents/skills](.agents/skills) hold the common tasks. `prism-qualify` turns a storage question, such as "can /mnt/data hold our checkpoints?", into a plan, runs it, and reads the verdict. `prism-cluster` asks about your cluster, writes the site file, deploys PRISM, and runs the plan as a campaign that you can resume. `prism-author` turns a workload description into a new benchmark that passes the contract checker.

## Results

This repository publishes no results that compare filesystems. The paper cited under [Citing PRISM](#citing-prism) describes the method.

## How PRISM differs from other storage benchmarks

Each cell outside the PRISM column restates the tool's own documentation, linked below the table.

| | fio | IOR | mdtest | MLPerf Storage | DLIO | PRISM |
| --- | --- | --- | --- | --- | --- | --- |
| What it runs | The I/O that a job file describes, run by threads or processes | Parallel I/O through an API such as POSIX, MPI-IO, or HDF5 | Metadata operations, to measure peak metadata rates under different directory structures | Benchmarks for training, checkpointing, a KV cache, and a vector database, with training I/O emulated by DLIO | An emulation of the I/O of deep learning training, including data generation and checkpoints | The calls of AI research work, such as `torch.save`, PyTorch distributed checkpoints, git, conda, tar, Python imports, and coding-agent steps, plus metadata and data benchmarks |
| How it runs on many clients | Client and server mode, with `--client` | MPI | MPI | `mpirun` across client hosts | MPI | `prism launch` on hosts that you start, or Slurm jobs through `prism remote` |
| What a published result discloses | Not stated in its documentation | Not stated in its documentation | Not stated in its documentation | Closed and open divisions: closed allows almost no changes, and open allows changes that must be disclosed | Not stated in its documentation | A disclosure with every report: the builds, mount options, client facts, and overlapping runs ([run rules](docs/run-rules.md)) |

Sources: the [fio documentation](https://fio.readthedocs.io/en/latest/fio_doc.html), the [IOR and mdtest documentation](https://ior.readthedocs.io/en/latest/) and [repository](https://github.com/hpc/ior), the [MLPerf Storage repository](https://github.com/mlcommons/storage), and the [DLIO documentation](https://dlio-benchmark.readthedocs.io/en/latest/). The [benchmark pages](docs/README.md#benchmarks) describe the PRISM column.

## Documentation

| Page | What it holds |
| --- | --- |
| [docs/terms.md](docs/terms.md) | The terms PRISM uses, such as job, record, run, and campaign, and how they nest |
| [docs/start-here.md](docs/start-here.md) | One checked path from a fresh clone to the dashboard of a campaign on your cluster |
| [docs/README.md](docs/README.md) | What PRISM covers and leaves out, a reading order, and an index of every page and benchmark |
| [docs/known-issues.md](docs/known-issues.md) | What PRISM does not yet qualify or measure, and the shipped plans that measure caches or short bursts |
| [docs/quickstart.md](docs/quickstart.md) | A first job on one host, on one rank and then on several |
| [docs/guides.md](docs/guides.md) | How to check a mount, cross-check it against fio and dd, and qualify it |
| [docs/studying-performance.md](docs/studying-performance.md) | How to compare two mount configurations, compare two systems, and sweep a workload parameter, and what to read on the dashboard |
| [docs/design.md](docs/design.md) | What PRISM is for, how its parts fit together, and what happens during one job |
| [docs/metrics-guide.md](docs/metrics-guide.md) | Which numbers judge a filesystem, which explain a result, and which show that a job was clean |
| [docs/run-rules.md](docs/run-rules.md) | When a result can be published or put beside another site's |
| [AGENTS.md](AGENTS.md) | The guide for coding agents, with the test bar |
| [REVIEW.md](REVIEW.md) | The standard for every review of PRISM |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Where to report an issue, the development setup, the checks to run before a pull request, and the release steps |

Ask questions and report bugs in [GitHub issues](https://github.com/facebookresearch/prism/issues), and report a security issue as [SECURITY.md](SECURITY.md) says, never in an issue. This project follows the [code of conduct](CODE_OF_CONDUCT.md).

## Citing PRISM

The paper "PRISM: Evaluating POSIX Storage Systems for AI Research Workflows" ([arXiv 2607.21746](https://arxiv.org/abs/2607.21746)) describes PRISM. If you use PRISM in your work, cite it:

```bibtex
@misc{kumar2026prismevaluatingposixstorage,
      title={PRISM: Evaluating POSIX Storage Systems for AI Research Workflows},
      author={Adithya Kumar and Abhinandan Prativadi and Aditya Basu and Jacob Kahn and Parth Malani and Leo Huang and Kalyan Saladi},
      year={2026},
      eprint={2607.21746},
      archivePrefix={arXiv},
      primaryClass={cs.DC},
      url={https://arxiv.org/abs/2607.21746},
}
```

## License

PRISM is MIT licensed, as found in the [LICENSE](LICENSE) file.
