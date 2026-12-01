# Start here

This page takes you from a fresh clone of PRISM to the dashboard of a campaign on your cluster, in seven steps. You run each step on your own machine first, with a site whose `scheduler: local` runs every job on that machine. Then you run the same step against your Slurm cluster. `python tools/check_start_here.py` checks every command block on this page, and CI runs it, as [How this page is checked](#how-this-page-is-checked) says.

## What you need

On your machine you need git and Python 3.10 or later. The cluster commands run on macOS, Linux, or WSL2, as [Run on one host or on a Slurm cluster](../README.md#run-on-one-host-or-on-a-slurm-cluster) says, and [Where each command runs](compatibility.md#where-each-command-runs) lists every command. Steps 4 to 7 on your machine need Linux, because the local scheduler reads `/proc` and uses `setsid` and `flock`, as [Campaigns on this host](remote.md#campaigns-on-this-host) says. The check of this page runs on Linux.

Ask your site admin for these before you run the cluster commands:

- A user on a login node that you reach with ssh without a password prompt, through a key or an ssh master connection that you open yourself.
- A Slurm account and a QOS that may submit jobs to the partition you use, and the number of node-hours you may spend.
- A shared directory, mounted at the same path on the login node and on the compute nodes. PRISM writes its bundle, job scripts, logs, and records there, as `access.workdir`.
- A directory that you may write on the filesystem you want to test, mounted on the compute nodes.
- Python 3.10 or later on the compute nodes. `prism remote deploy` installs PRISM under the shared directory and runs it with that Python.

The output on this page leaves out the progress lines that PRISM prints on stderr, such as `prism: rank 0 setup start`.

## 1. Install from a fresh clone

First check `python3 --version`. When it prints a version older than 3.10, put `python3.10`, or a later Python, in place of `python3`. In a Python 3.9 venv with pip 21.3.1, `pip install .` stops within 3 s with `requires a different Python` (measured). `pip install -e '.[dev]'`, which `make` runs, backtracks through old releases of the dependencies instead, and was still running after 4 minutes (measured).

```console
$ git clone https://github.com/facebookresearch/prism
$ cd prism
$ python3 -m venv .venv
$ . .venv/bin/activate
$ pip install .
$ prism --version
prism ...
```

`make`, as [Install](../README.md#install) says, installs the same into `.venv` in editable mode with the dev extras. This walkthrough needs no extras. The checkpoint benchmarks need `pip install '.[torch]'`, which installs torch and the numpy that DCP needs, and `api=fsspec` on the metadata and read benchmarks needs `pip install '.[fsspec]'`. [Install](../README.md#install) lists the tools that some benchmarks need beyond Python.

## 2. Run one benchmark and open its dashboard

Make the directories for this walkthrough with `mkdir -m 755`, which lets only you write them, whatever your umask. Step 5 needs that, because `prism remote submit` refuses a workdir that group or others can write, and checks the dirs above it too, as step 1 of [Deploy](remote.md#deploy) says. Then run `metadata.create`, which creates empty files on one rank for 2 seconds:

```console
$ mkdir -m 755 /tmp/prism-start /tmp/prism-start/data /tmp/prism-start/work
$ cd /tmp/prism-start
$ prism run metadata.create --target /tmp/prism-start/data --set duration_s=2 --out runs/one
runs/one/metadata.create-20261101T002852Z-556f1ea9.json
create  52458 ops  0 bytes  0.00 GB/s  0.00 GiB/s
$ prism report runs/one --out reports/one
answers for run ...
  metadata.create: 26,228 creates/s at 1 rank on 1 node, 1 repeat, hollow: under 3 repeats
  metadata.create: client on ...

target /tmp/prism-start/data ...

job_id  scenario         phase   ranks  GB/s  GiB/s  ops/s             p99      timing  status
-       metadata.create  create  1      -     -      26228.1 MD ops/s  79.2 µs  good    ok

client causes per phase: read before and after each phase, not inside it
job_id  phase   node  target                 wire/op  md depth  data depth  slots/send  backlog/send  retrans  state ops  revalidations  silly renames  inodes free  avail  memory.max
-       create  0     /tmp/prism-start/data  -        -         -           -           -             -        -          -              -              ...

disclosure
...
$ ls reports/one
csv
disclosure.json
evidence.html
explorer
index.html
summary.json
```

`prism run` writes one JSON record per job into `runs/one`. `prism report` prints one answer line per benchmark first, the line the run explorer's run page shows, and calls a point with fewer than 3 repeats hollow, so it makes no claim from it. The client line under it gives the NFS client's wire ops per op, and on a local filesystem says that none were recorded. The client causes table gives each phase's client counters and the change of the target's free inodes and space. `prism report --out` reads the records and writes `summary.json`, the CSV tables, the run explorer under `reports/one/explorer/`, and the evidence page, `evidence.html`. `prism report` ends with a disclosure block, what the records held fixed, such as their builds and mount options, and `--out` also writes it as `disclosure.json`, as [summary.md](summary.md#disclosure) describes. `reports/one/index.html` opens the run explorer's graphs page. Open it in a browser, open the run index from "All runs" in the top bar, then open the run's page from its name. [dashboards.md](dashboards.md) explains each page, and the [benchmark page](../src/prism_bench/scenarios/docs/metadata.create.md) of `metadata.create` says what its numbers mean.

## 3. Write a two-job plan

A plan names the jobs to run and the criteria that judge them. Save this as `plan.yaml`:

```yaml plan.yaml
schema: prism.plan/v1
name: start-here
intent: Create empty files and write 4 MiB files on one mount, 3 repeats of each.
targets: {scratch: null}
defaults:
  repeat: 3
jobs:
  - name: create
    scenario: metadata.create
    target: scratch
    ranks: 2
    params: {files_per_rank: 10000, file_size: 0}
  - name: write
    scenario: data.write
    target: scratch
    ranks: 2
    params: {files_per_rank: 4, file_size: 4MiB, duration_s: null}
criteria:
  - {job: create, phase: create, metric: ops_per_s, op: ">=", value: 100, unit: ops/s, aggregate: median, timing: any}
```

```console
$ prism plan validate plan.yaml
start-here: valid, 6 jobs, 1 criteria
```

The target `scratch` has no path, so the site profile of step 4 gives it one. With 3 repeats, the plan expands to 6 jobs. Each rank of the create job makes its 10,000 files with no stonewall, as `metadata.create` does by default. The write job sets `duration_s: null`, so each rank writes its 4 files with no stonewall. Under the default 300 s stonewall both ranks would run out of files first, so the phase would count as fixed work anyway, and `null` says so in the plan. The one criterion only checks that file creation works, at 100 ops/s or more. Write criteria for your own decision as [qualification.md](qualification.md) explains.

## 4. Write a site profile

A site profile says how PRISM reaches the machines that run the jobs, where each plan target lives, and the limits a campaign must stay under. `prism site init` probes the machine read-only and asks what the probe cannot decide. On your machine, give it the answers in a file. Save this as `answers.yaml`:

```yaml answers.yaml
schema: prism.answers/v1
answers:
  workdir: /tmp/prism-start/work
  targets: [/tmp/prism-start/data]
  target_names: [scratch]
  limits: {max_nodes: 1, max_job_minutes: 10, max_node_hours: 2}
```

```console
$ prism site init --out site.yaml --answers answers.yaml
site.yaml: valid prism.site/v1, scheduler local, mounts scratch
next:
  prism plan expand PLAN --site site.yaml --out DIR
  prism remote submit --site site.yaml --plan PLAN --campaign DIR --max-node-hours 2
```

`sinfo` does not run on your machine, so the profile has `scheduler: local`. For your cluster, run it from your machine against the login node, and answer each question on the terminal:

```bash
prism site init --via ssh --host login.example.org --out cluster.yaml
```

It asks for the workdir, the partition, the account and QOS, the ranks per node, the target mounts, the limits, and a plan target name for each mount, and shows what the probe found for each. Give the shared directory as the workdir and name your test directory `scratch`. [Generate a profile](site-profiles.md#generate-a-profile) lists every question and its default.

## 5. Submit the plan and follow it to the report

`prism remote submit` starts a campaign in the directory `--campaign` names. It refuses a campaign whose node-hour bound is above `--max-node-hours`. The bound counts each of the 6 jobs and the canary at `limits.max_job_minutes` plus the 30 s kill grace, so here it is 7 * 630 / 3600, 1.23 node-hours. Submit runs the canary job first:

```console
$ prism remote submit --site site.yaml --plan plan.yaml --campaign campaigns/first --max-node-hours 2
{
  "campaign": "first",
  "submitted": [
    {
      "job_id": "4c534b90a98b",
      "role": "canary",
      "attempt": 1,
      "handle": ...
    }
  ],
  "next": {
    "argv": [
      "prism",
      "remote",
      "status",
      "--campaign",
      "/tmp/prism-start/campaigns/first",
      "--wait-s",
      "540",
      "--json"
    ],
    "ask_user": false,
    "why": "canary in flight"
  }
}
```

`prism remote follow` polls the campaign and runs each step that `next` names and that needs no decision from you: it fetches the canary's record, submits the plan's jobs within the limit you approved, fetches their records, and runs the report:

```console
$ prism remote follow --campaign campaigns/first --report-out reports/first
...
ran prism remote submit --site /tmp/prism-start/campaigns/first/site.yaml --plan /tmp/prism-start/campaigns/first/plan.yaml --campaign /tmp/prism-start/campaigns/first --max-node-hours 1.3 --json
...
[0:00:26] 7 of 7 jobs done. Node-hours: at most 1.23 used, bound 1.23, limit 1.3.
answers for run scratch
  data.write: 1.35 GB/s at 2 ranks on 1 node, 3 repeats, op latency max 4.10 ms against p50 3.70 ms (1.11x)
  data.write: client on ...
  metadata.create: 29,844 creates/s at 2 ranks on 1 node, 3 repeats, op latency p99 132 µs against p50 57.8 µs (2.28x)
  metadata.create: client on ...

campaigns
name   records  attempts  lost  not started  time limit  sbatch  anchors  outside  verdict
first  6        7         0     0            10 min      -       none     0        pass

survivorship of first
cell            benchmark        ranks  planned  attempts  ok  failed  skipped  lost  cancelled  not started  in flight  incomplete  state
create scratch  metadata.create  2      3        3         3   0       0        0     0          0            0          0           complete
write scratch   data.write       2      3        3         3   0       0        0     0          0            0          0           complete

target /tmp/prism-start/data ...

job_id        scenario         phase          ranks  GB/s       GiB/s       ops/s             p99     timing            status
036d71f8d735  data.write       write-4194304  2      1.36 GB/s  1.27 GiB/s  323.9 IOPS        -       ...
b593d8f2ab95  data.write       write-4194304  2      1.35 GB/s  1.26 GiB/s  321.6 IOPS        -       ...
b11ebe0ef2c5  data.write       write-4194304  2      1.21 GB/s  1.13 GiB/s  288.8 IOPS        -       ...
e40144680cf4  metadata.create  create         2      -          -           29844.1 MD ops/s  132 µs  ...
97c5f6cac851  metadata.create  create         2      -          -           31531.8 MD ops/s  121 µs  ...
293b676b7ffb  metadata.create  create         2      -          -           25878.6 MD ops/s  267 µs  ...

client causes per phase: read before and after each phase, not inside it
job_id        phase          node  target                 wire/op  md depth  data depth  slots/send  backlog/send  retrans  state ops  revalidations  silly renames  inodes free  avail  memory.max
036d71f8d735  write-4194304  0     /tmp/prism-start/data  -        -         -           -           -             -        -          -              -              ...
b593d8f2ab95  write-4194304  0     /tmp/prism-start/data  -        -         -           -           -             -        -          -              -              ...
b11ebe0ef2c5  write-4194304  0     /tmp/prism-start/data  -        -         -           -           -             -        -          -              -              ...
e40144680cf4  create         0     /tmp/prism-start/data  -        -         -           -           -             -        -          -              -              ...
97c5f6cac851  create         0     /tmp/prism-start/data  -        -         -           -           -             -        -          -              -              ...
293b676b7ffb  create         0     /tmp/prism-start/data  -        -         -           -           -             -        -          -              -              ...

benchmark        job     phase metric      cell  aggregate  observed      op  value      verdict
metadata.create  create  create ops_per_s  -     median     29,844 ops/s  >=  100 ops/s  pass

disclosure
...

verdict: pass, 0 failed, 0 inconclusive, 1 passed of 1 criterion cell
```

Follow stops, prints the exact command to run next, and exits 0 when you must decide, such as after a failed canary. Ctrl-C leaves the campaign intact, and the same follow command resumes it. [Follow](remote.md#follow) lists every stop.

On your cluster, make each job span two nodes first. When `cluster.yaml` has `launch.ranks_per_node: 8`, set `ranks: 16` on both jobs in `plan.yaml`. `prism remote deploy` installs PRISM under the workdir, and `prism site init` prints it among the next commands when the profile sets `install.platforms`. With 2 nodes per job and `limits.max_job_minutes` 60, the default under Slurm, the bound is 7 * 2 * 3630 / 3600, 14.12 node-hours:

```bash
prism remote deploy --site cluster.yaml
prism remote submit --site cluster.yaml --plan plan.yaml --campaign campaigns/cluster --max-node-hours 15
prism remote follow --campaign campaigns/cluster --report-out reports/cluster
```

Submit prints the bound when the limit you give is too low, such as `--max-node-hours: bound is 14.12 node-hours, limit given is 1`.

## 6. Open the dashboard

```console
$ ls reports/first
csv
disclosure.json
evidence.html
explorer
index.html
summary.json
```

Open `reports/first/index.html`, or `reports/cluster/index.html` for your cluster, as [Reading order](dashboards.md#reading-order) explains. It opens the graphs page. "All runs" in its top bar opens the run index, and the run's name opens its run page, with one answer line per benchmark and the charts and tables behind each. The run index's "Verdict and evidence" link opens `evidence.html`. Its decision section says what the records can support, and its acceptance gates say whether the jobs completed and whether the timing holds.

## 7. Compare two runs

Run the same plan as a second campaign, then report both record sets as runs. The first run is the baseline:

```console
$ prism remote submit --site site.yaml --plan plan.yaml --campaign campaigns/second --max-node-hours 2
$ prism remote follow --campaign campaigns/second --report-out reports/second
$ prism report --run first=campaigns/first/records --run second=campaigns/second/records --out reports/compare
answers for run first
  data.write: 1.35 GB/s at 2 ranks on 1 node, 3 repeats, op latency max 4.10 ms against p50 3.70 ms (1.11x)
  data.write: client on ...
  metadata.create: 29,844 creates/s at 2 ranks on 1 node, 3 repeats, op latency p99 132 µs against p50 57.8 µs (2.28x)
  metadata.create: client on ...

answers for run second
  data.write: 1.19 GB/s at 2 ranks on 1 node, 3 repeats, op latency max 4.24 ms against p50 3.08 ms (1.38x)
  data.write: client on ...
  metadata.create: 22,378 creates/s at 2 ranks on 1 node, 3 repeats, op latency p99 301 µs against p50 73.2 µs (4.12x)
  metadata.create: client on ...

side by side: first and second
workload                          first median      first min to max  first repeats  second median  second min to max  second repeats  ratio  confounds  reasons
data.write ranks=2 write-4194304  1.35 GB/s ...
metadata.create ranks=2 create    29,844 creates/s ...

target /tmp/prism-start/data ...

job_id        target_label  run_id                                     scenario         phase          ranks  GB/s       GiB/s       ops/s             p99        timing            status
...
```

The report opens with the answer lines of each run, then the two runs side by side: each run's median, min to max, and repeats of each workload, the ratio of the second run's median to the first's, anything other than the run that differs between the two sides under `confounds`, and any reason to reject a run's repeats, such as `degraded timing`, as [Answers in the text report](dashboards.md#answers-in-the-text-report) describes. The heading names once a confound that every row has, such as the client's CPUs, and the column is then headed `other confounds`.

Open `reports/compare/index.html`. On a machine without a browser, such as a login node, list the run pages that its run index links to:

```console
$ grep -o 'run.html?run=[a-z0-9-]*' reports/compare/explorer/index.html
run.html?run=first
run.html?run=second
```

In a browser, open "All runs", tick both runs on the run index, and press Compare. The [compare page](dashboards.md#the-compare-page) overlays `second` on `first`, and its Numbers table gives each run's median, min to max, and repeats. Both campaigns ran the same plan on the same directory, so any difference is run-to-run spread. The two campaigns ran one after the other, so the issues register of the [evidence page](dashboards.md#the-evidence-page) lists `runs not interleaved`. The A, B, A, B recipe compares the second A run with the first to show how far one configuration moved between campaigns ([Compare configurations across campaigns](qualification.md#compare-configurations-across-campaigns)).

On your cluster, change one thing between the two campaigns, such as a mount option. Run details on the compare page then shows the mount options of each run's target side by side. [Studying performance](studying-performance.md#compare-two-mount-configurations-on-one-system) gives the recipe.

## How this page is checked

`python tools/check_start_here.py` runs the page under bash in a temp dir. Step 1 there clones the committed HEAD of the repository that the check runs from, not the URL on the page. Then:

- It runs each `$ ` line of the `console` blocks in order, and stops at the first command that exits nonzero.
- It writes each file block, such as `plan.yaml`, where the page says to save it.
- It replaces `/tmp/prism-start` with a directory under the temp dir.
- It runs the commands with empty stdin and without the caller's `VIRTUAL_ENV`, `PYTHONPATH`, `PYTHONHOME`, and `PRISM_*` variables, so the clone's venv runs the clone's code. It gives them a `PRISM_LOCAL_SPOOL` of their own, so the local scheduler's queue stays apart from yours.
- It runs the commands without the caller's `GIT_*` variables, so a `GIT_DIR`, `GIT_WORK_TREE`, or `GIT_INDEX_FILE` that git exports to a hook (githooks(5)) never points git at your repository. It turns off git's global and system config, so your git settings do not change the clone.
- It compares each command's stdout with the output shown under it, when the page shows any. Numbers, hex ids, duration units, and the units of a rate in bytes per second may differ. So `1,204,551 creates/s` matches `912 creates/s`, and `762.81 MB/s` matches `1.11 GB/s`. A run on a busy host may have degraded timing, so an answer line may end in `, hollow: degraded timing`, or another caveat of load, in place of its latency clause, and a reasons cell that shows `-` may give a reason of load, such as `second: degraded timing`. A line `...` stands for any lines, and a line that ends in ` ...` matches each line that starts with the text before it.
- It parses each line that starts with `prism` in the other blocks, the cluster commands, with the CLI parser.

CI runs it on Python 3.10 to 3.13. On a Linux VM with 184 CPUs and an empty pip cache, its commands took 30 s with Python 3.12 and 32 s with Python 3.10, and each `prism remote follow` took 9 to 11 s of that.
