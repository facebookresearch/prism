# How a Slurm job runs

This page follows one PRISM job from your laptop to Slurm compute nodes and back. It shows what PRISM installs, the batch script it writes, how ranks start and find each other, what each rank sees, and where every file lands. [scheduling.md](scheduling.md) covers how a plan becomes jobs, the order they run in, and what happens when one fails. [remote.md](remote.md) is the reference for every command, field, and exit code that this page mentions.

PRISM calls your laptop the controller. Every step it runs on the cluster is a POSIX sh script sent on the stdin of `<access argv> sh -s`, through `run_step` in `src/prism_bench/remote/exec.py`. Nothing on the cluster calls back to the laptop. Each step answers on its stdout, and jobs on compute nodes report only through files in the shared workdir.

```mermaid
flowchart LR
    subgraph laptop["Controller (your laptop)"]
        site["site.yaml"]
        plan["plan.yaml"]
        cdir["campaign dir"]
    end
    subgraph login["Login node"]
        W["access.workdir (W)"]
        sbatch["sbatch / squeue / scancel"]
    end
    subgraph nodes["Compute nodes"]
        batch["launch.sh on the batch host"]
        ranks["ranks under srun"]
    end
    laptop -- "deploy, submit, status, fetch, cancel (sh -s over access)" --> login
    sbatch -- "one allocation per job" --> batch
    batch -- "srun" --> ranks
    ranks -- "records and markers" --> W
    batch -- "markers and log" --> W
    W -- "fetch: one base64 tar" --> cdir
```

The workdir `W` must be visible at the same path on the login node and on every compute node. Markers, logs, and records come back only through it (rule 4 of [Scheduler adapters](remote.md#scheduler-adapters)).

## Deploy installs one bundle per digest

`prism remote deploy --site S` builds a bundle on the laptop and unpacks it under `W`. The bundle holds this PRISM's source, six runtime dependencies as unzipped wheels, and the `bin/prism` wrapper. The six are pydantic, pydantic-core, PyYAML, typing-extensions, annotated-types, and typing-inspection, at the versions the laptop has. PRISM installs nothing else on the cluster, so torch, numpy, fio, and fsspec stay site-provided.

| Piece | What it is | Where it comes from |
| --- | --- | --- |
| Wheels | One wheel per dependency and `install.platforms` tag, a `cp<XY>` or `abi3` wheel over a pure one, with the newest manylinux or musllinux tag the login node's libc can load | The PyPI JSON API, checked against PyPI's sha256, or `--wheelhouse DIR` on a laptop without internet |
| Bundle | A tar with sorted names, mtime 0, owner 0, and modes 0644 or 0755 | `remote/bundle.py`, so one source tree and one set of wheels give the same bytes on macOS and Linux |
| Digest | The first 12 hex digits of the bundle's sha256 | Any change to the source, the wheels, or `install.python` gives a new digest |
| `W/prism/<digest>` | A symlink to the unpacked copy `W/prism/<digest>-<rand>` | `deploy.sh` publishes it with one atomic rename after `READY` is written |
| `W/prism/current` | A symlink to `<digest>` | Written only with `--promote`. Campaigns never read it |
| Deploy record | The digest this laptop last deployed to this site | `$XDG_CACHE_HOME/prism/deployed/` on the laptop, by default `~/.cache/prism/deployed/` |

`remote submit` reads the deploy record and pins that digest in the campaign until the campaign's first job goes out. Every job of the campaign then runs `W/prism/<digest>/bin/prism`, not `current`, so a later deploy never changes a running campaign. [Deploy](remote.md#deploy) lists the eight install steps and why a killed deploy is safe to rerun.

The wrapper `bin/prism` picks its Python from `PRISM_PYTHON`, else `install.python`, else `python3`. It builds the dependency tag from that interpreter's version, machine, and libc, so one bundle serves a login node and compute nodes with different Pythons, as long as `install.platforms` lists every tag. [The wrapper](remote.md#the-wrapper) lists its three error messages.

## The interview turns probe facts into a site

`prism remote probe` runs a read-only script on the login node and prints a `prism.facts/v1` document: the Pythons, the partitions and their GPU gres, your associations, the mounts, and the tools. `prism remote site` caches those facts in `facts.json`, asks only the questions the facts leave open, and writes `site.yaml` once `sbatch --test-only` accepts the draft. [Site interview](remote.md#site-interview) covers the loop.

These site fields decide what a job looks like on the cluster. [site-profiles.md](site-profiles.md) defines every field.

| Field | Interview question id | What it becomes |
| --- | --- | --- |
| `access.workdir` | `workdir` | `W`, the root of the bundle, every campaign, and every record |
| `access.setup` | `login_setup` | sh lines that run before every remote step on the login node. `sbatch --export=ALL` passes the variables they export on to every job |
| `launch.partition`, `launch.account` | `partition`, `account` | `#SBATCH --partition` and `#SBATCH --account` |
| `launch.sbatch` | `qos`, `sbatch_extra` | One `#SBATCH` line per entry. A drafted site starts with `--exclusive`, then `--qos=<qos>` when set. An entry that holds a line break, sets `--nodes`, `--ntasks`, `--ntasks-per-node`, `--array`, or `--het-group`, or holds `hetjob` or `packjob` in any case fails validation at `launch.sbatch[<i>]`, and so does `--time` or `--time-min` beside `limits`. The check reads quotes and backslashes as sbatch does. `plan expand` runs the check again after it fills the template keys, so a line break or one of those options that the text of `install.bin` or the `--out` dir adds fails at the same loc ([Limits](remote.md#limits)) |
| `launch.ranks_per_node` | `ranks_per_node` | `#SBATCH --ntasks-per-node`, and with the job's ranks `#SBATCH --nodes` by the [node math](site-profiles.md#node-math). The interview's default is the GPU count in the chosen partition's gres when it lists exactly one, else 8 |
| `launch.cpus_per_rank` | none | `#SBATCH --cpus-per-task` |
| `launch.command` | `launch_command` | The last line of `launch.sh`. The default is `srun --ntasks={ranks} --ntasks-per-node={ranks_per_node} {prism}` |
| `env` | `rdzv_port`, `rank_python` | One `export` line each. The interview writes `PRISM_PORT`, and `PRISM_PYTHON` when ranks need another Python |
| `install.setup` | `install_setup` | bash lines in `launch.sh` before `srun` |
| `install.python`, `install.platforms` | `python`, `platforms` | The wrapper's default Python and the dependency dirs the bundle carries |
| `cache_drop` | `cache_drop` | The argv one rank per node runs before each `cold` phase. `null` when the answer is false |
| `limits.max_job_minutes` | `limits` | `#SBATCH --time`, and `--time` on each campaign job's `sbatch` command line, the job's time limit |
| `limits.kill_grace_s` | none | The seconds Slurm lets a job go on past its time limit before SIGKILL, `KillWait` plus 60 times `OverTimeLimit` (slurm.conf(5)), 30 by default. The node-hour bound counts it per run ([Budget](remote.md#budget)) |
| `limits.max_nodes`, `limits.max_node_hours` | `limits` | The most nodes of one job, and the largest `--max-node-hours` that submit accepts, which caps the node-hour bound of a campaign ([scheduling.md](scheduling.md#the-budget-bounds-every-attempt)) |
| `mounts` | `targets` | The path of each plan target in every `job.json` |

## PRISM writes one batch script per job

`remote submit` does not render scripts on the laptop. It uploads the plan and a copy of the site whose `install.bin` names the pinned bundle, then the first submit step runs `<bundle>/bin/prism plan expand plan.yaml --site site.yaml --out W/campaigns/<name>` on the login node. So the login node's PRISM writes every `job.json` and `launch.sh`, and submit refuses to go on when it expands the plan into other job ids than the laptop did.

Below is the `launch.sh` of one 16-rank `data.write` job on a site with `ranks_per_node: 8`, `access.workdir: /shared/prism-work`, and bundle `89ee845a92b9`. `render_job` in `src/prism_bench/sites/render.py` printed it, which is the function `plan expand` calls:

```bash
#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --time=60
#SBATCH --partition=<partition>
#SBATCH --account=<account>
#SBATCH --exclusive
#SBATCH --qos=<qos>
set -euo pipefail
M=/shared/prism-work/campaigns/q1/jobs/fecba58b9800
A="$M/attempts/${PRISM_ATTEMPT:-0}"
mkdir -p "$A"
echo "${SLURM_JOB_ID:-unset}" > "$A/started.tmp" && mv "$A/started.tmp" "$A/started"
trap 'echo $? > "$A/exit_code.tmp" && mv "$A/exit_code.tmp" "$A/exit_code"' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
export PRISM_PORT=29555
export PRISM_STAGE_DIR="${PRISM_STAGE_DIR-/tmp}"
export LD_LIBRARY_PATH=/opt/site/lib:$LD_LIBRARY_PATH
srun --ntasks=16 --ntasks-per-node=8 /shared/prism-work/prism/89ee845a92b9/bin/prism run data.write --job /shared/prism-work/campaigns/q1/jobs/fecba58b9800/job.json --out /shared/prism-work/campaigns/q1/records
```

The script has four parts.

1. The header. `--nodes` and `--ntasks-per-node` come from the node math, `--time` from `limits.max_job_minutes`, then `--cpus-per-task`, `--partition`, and `--account` when set, then each `launch.sbatch` entry in order.
2. The preamble. It writes `attempts/<n>/started` with the Slurm job id before any rank runs, and an EXIT trap writes `attempts/<n>/exit_code`, each by rename, so a reader never sees half of either. The TERM trap turns Slurm's SIGTERM at the time limit or at `scancel` into exit 143.
3. The site's environment. One `export` per `env` entry, sorted by key and quoted so the value stays literal, then the `install.setup` lines.
4. The launch command, with `{prism}` replaced by `<install.bin> run <scenario> --job <job.json> --out <campaign>/records`.

Each submit step then runs `sbatch` once per job that submit sends it, from the job dir, through `prism_submit` in `remote/scripts/slurm.sh`. Submit sends a step jobs for half of `access.timeout_s` and leaves the rest to the next step ([scheduling.md](scheduling.md#submit-sends-jobs-in-steps-that-fit-the-timeout)). The fake `sbatch` of the integration tests recorded these arguments for one canary job:

```text
--parsable --no-requeue --export=ALL --job-name=prism-q1 --dependency=singleton --comment=prism:e4ffe6018c13:72089c897ac1c74d --nodes=1 --time=30 --output=<W>/campaigns/q1/canary/jobs/e4ffe6018c13/attempts/1/log launch.sh
```

| Option | Why |
| --- | --- |
| `--parsable` | The one stdout line is the handle, `id` or `id;cluster` |
| `--no-requeue` | Slurm never reruns the job, so one attempt dir holds one run |
| `--export=ALL` | The batch script gets the submit shell's environment, where `prism_submit` exports `PRISM_ATTEMPT=<n>`, so the preamble writes its markers in `attempts/<n>`. `prism_submit` sends no variable list in `--export` (`test_prism_submit_hands_the_attempt_to_the_job_without_an_export_list`), because a list makes slurmd load the user's login environment with `su -` before the batch step starts (inferred). `prism_submit` also unsets `SBATCH_GET_USER_ENV`, which sbatch reads as `--get-user-env`, a request for the same login environment (sbatch(1), recalled). It unsets `SLURM_GET_USER_ENV` too, the request itself, which `--export=ALL` would copy from the submit shell into the job (recalled, `test_prism_submit_drops_the_get_user_env_variables`). A site that adds `--get-user-env` to `launch.sbatch` asks for the login environment itself |
| `--job-name=prism-<campaign>` and `--dependency=singleton` | Slurm starts at most one job of that name and user at a time, so the jobs of one campaign never overlap |
| `--comment=prism:<job_id>:<nonce>` | `squeue` shows the tag, so `status` can find a job whose handle was never written, and status and `cancel` read only the runs of this campaign, not those of another campaign of the same name |
| `--nodes=<nodes>` and `--time=<max_job_minutes>` | The nodes and time limit the budget counts. A command-line option wins over an `#SBATCH` line and an `SBATCH_*` variable from `access.setup` (sbatch(1)), and `prism_submit` unsets `SBATCH_ARRAY_INX`, so one attempt is one run |
| `--output=<attempt dir>/log` | The batch script's stdout and stderr, and every rank's through `srun`, go to one log |

## srun starts the ranks

Slurm runs `launch.sh` on the first node of the allocation, the batch host (sbatch(1)). The script's last line runs `srun`, which starts `--ntasks` copies of the wrapper across the allocation's nodes, `--ntasks-per-node` on each. Each copy runs `prism run <scenario> --job <job.json>`, and every rank of the job runs the same command. `srun` waits for every task, and the EXIT trap records the script's status, which `set -e` makes `srun`'s status when it is nonzero.

Each rank reads its place in the job from the launcher's environment through `RankContext.resolve` in `src/prism_bench/dist/context.py`. Under `srun`, `SLURM_PROCID` with a `SLURM_STEP_ID` below 4294967280 selects launcher `slurm`, and the rank reads the step's node list and task counts. The batch script itself has `SLURM_PROCID` 0 but no `SLURM_STEP_ID` (sbatch(1)), and the batch, extern, and interactive steps take ids from 4294967280 up (`SLURM_MAX_NORMAL_STEP_ID` in Slurm's `slurm.h`), so a `prism run` there without `srun` runs as one rank, not as rank 0 of `--ntasks`. A job file also fixes the world size, so a rank whose world size differs from the job's `ranks` exits 2 with kind `context_conflict` before it connects.

On one host, the `local` scheduler runs the same `launch.sh` shape without `#SBATCH` lines, and its last line is `prism launch --ranks <n> -- prism run ...`. `prism launch` starts every rank on this host and sets the `PRISM_*` variables in the table below. [Campaigns on this host](remote.md#campaigns-on-this-host) covers that scheduler.

## Ranks meet at rank 0 over TCP

Every rank holds one TCP connection to a hub on rank 0, and every barrier, gather, and broadcast goes through it (`TcpHubComm` in `src/prism_bench/dist/comm.py`). The first match of these rules gives rank 0's address:

1. `PRISM_RDZV`, as `host:port` or `[addr]:port`, under any launcher.
2. Under torchrun, `MASTER_ADDR` and `PRISM_PORT`.
3. `MASTER_ADDR` and `MASTER_PORT` when both are set.
4. Under Slurm, the first host of `SLURM_STEP_NODELIST` and `PRISM_PORT`, default 29555.

Rank 0 listens on that port, and every other rank keeps dialing it until it joins. The join must finish within `PRISM_RDZV_TIMEOUT_S` seconds, 300 by default, or every rank exits 4 with kind `rank_lost`. After the join no collective has a deadline, except the wait at the end of every run, which `PRISM_RDZV_TIMEOUT_S` bounds too, capped at 20 s. A dead host is found through its link instead, within 60 s by TCP keepalive on an idle link. [Start every rank together](launch-your-own.md#start-every-rank-together) gives the exact rules.

Two things about the port matter on a cluster. It must be free and open between compute nodes, which is why the interview asks for it. Two PRISM jobs on one node would collide on it: the second job's rank 0 cannot listen there, and a rank whose job token, `SLURM_JOB_ID.SLURM_STEP_ID`, differs from rank 0's is refused, so the second job fails rather than join the first ([One hub per job](launch-your-own.md#one-hub-per-job)). `--exclusive` keeps other jobs off the node, and `--dependency=singleton` keeps the jobs of one campaign apart. A plan job that spans nodes also gets a canary at `2 * ranks_per_node` ranks, so a blocked port fails one short canary instead of every plan job ([Canary jobs](scheduling.md#canary-jobs-run-first)).

## Ranks are numbered by node, then local rank

A rank's index is `node_rank * local_world_size + local_rank`, from `SLURM_NODEID` and `SLURM_LOCALID`, whatever order Slurm deals `SLURM_PROCID`. So ranks 0 to 7 sit on the first node of a 2 x 8 job, and rank 0 is always on the first host of the step's node list, where rendezvous looks for it. A job's target groups, neighbor roles, and the `cross_node` pairing of the coord scenarios all count ranks this way.

For `srun -N2 -n4`:

| Node | `SLURM_LOCALID` | `SLURM_PROCID` under `-m block` | `SLURM_PROCID` under `-m cyclic` | PRISM rank |
| --- | --- | --- | --- | --- |
| first | 0 | 0 | 0 | 0 |
| first | 1 | 1 | 2 | 1 |
| second | 0 | 2 | 1 | 2 |
| second | 1 | 3 | 3 | 3 |

Inside a step, the node count comes from `SLURM_STEP_NODELIST` and each node's task count from `SLURM_STEP_TASKS_PER_NODE`. Every node must run the same number of tasks, or the rank exits 2 with kind `context_conflict`. The rendered `launch.sh` always asks for whole nodes, because `plan expand` refuses a job whose ranks do not fill nodes of `ranks_per_node`.

## PRISM does not bind GPUs

PRISM never sets `CUDA_VISIBLE_DEVICES` or a CPU mask. A site that wants each rank bound to its own GPU asks Slurm for it, with an `srun` option in `launch.command` or an `#SBATCH` option in `launch.sbatch`. Slurm then sets the rank's visible devices (Slurm's behavior, not PRISM's). `launch.cpus_per_rank` gives each task its own CPUs through `--cpus-per-task`.

PRISM works with either layout. A checkpoint scenario with `device: cuda` uses `cuda:<LOCAL_RANK % device_count>`, so a rank that sees all of the node's GPUs takes the one at its local rank, and a rank bound to one GPU sees it as `cuda:0`. Before a DCP scenario creates its process group's store, every rank sends its GPU's UUID to rank 0, and two ranks on one GPU fail every rank with exit 3 and kind `missing_dependency`. When any plan job runs `device: cuda`, each canary also requires `gpu`, which checks that `nvidia-smi -L` lists a GPU on every rank's host within 30 s.

## The environment a rank sees

`sbatch --export=ALL` passes the environment of the login node's submit shell, after `access.setup`, to the batch script, and `srun` passes the batch script's environment to every rank. These are the variables PRISM sets or reads.

| Variable | Set by | Value |
| --- | --- | --- |
| `SLURM_PROCID` | Slurm, per task | Selects launcher `slurm` with `SLURM_STEP_ID`, and is range-checked. The rank index comes from the next two |
| `SLURM_STEP_ID` | `srun`, per step | Marks an `srun` step, below 4294967280, and ends the job token `SLURM_JOB_ID.SLURM_STEP_ID` |
| `SLURM_NODEID`, `SLURM_LOCALID` | Slurm, per task | The node index and the local index within the step |
| `SLURM_NTASKS` | Slurm | The world size |
| `SLURM_STEP_NODELIST`, `SLURM_STEP_TASKS_PER_NODE` | `srun`, per step | The step's hosts and the tasks on each |
| `SLURM_JOB_NODELIST` | Slurm | The allocation's hosts, which `launch.sh` writes to the attempt marker `nodes` when the site has `cpu_policy` |
| `SLURM_JOB_ID` | Slurm | Written to `attempts/<n>/started` |
| `PRISM_ATTEMPT` | `prism_submit`, which exports it for `sbatch --export=ALL` | The attempt number, which picks `attempts/<n>` |
| `PRISM_PORT` | the site `env`, from the `rdzv_port` answer | Rank 0's port, default 29555 |
| `PRISM_PYTHON` | the site `env`, from the `rank_python` answer | The Python the wrapper runs on compute nodes |
| `PRISM_RDZV` | the site `env`, when set by hand | Rank 0's `host:port`, which wins over every other rule |
| `PRISM_RDZV_TIMEOUT_S` | the site `env`, when set by hand | Seconds every rank has to join, and a rank's worker processes have to set up, default 300. Capped at 20, it also bounds the waits at the end of a run |
| `PRISM_CPU_POLICY_LEAD_NS` | `launch.sh`, under a site with `cpu_policy` | The lead in ns that the job slept before its command, which each record holds as `cpu_policy_lead_ns` |
| other `env` entries, `install.setup` exports | `launch.sh` | `env` values are literal and sorted by key. `install.setup` lines run as written |
| `PYTHONPATH`, `PYTHONNOUSERSITE=1`, `PYTHONDONTWRITEBYTECODE=1` | the wrapper | The bundle's source and dependency dirs, no user site, no `__pycache__` in the bundle |
| `PRISM_BUNDLE_DIGEST` | the wrapper | The deploy digest that names the bundle's directory, which each record holds as `tool.bundle_digest` |
| `CUDA_VISIBLE_DEVICES` | Slurm, when the site asks for GPU binding | The GPUs the rank may use |

Under the `local` scheduler, `prism launch` sets `PRISM_RANK`, `PRISM_WORLD_SIZE`, `PRISM_LOCAL_RANK`, `PRISM_LOCAL_WORLD_SIZE`, and `PRISM_RDZV=127.0.0.1:<free port>`, plus the torch contract `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `LOCAL_WORLD_SIZE`, `MASTER_ADDR`, and `MASTER_PORT`. The local supervisor sets `PRISM_ATTEMPT` and `PRISM_HANDLE`, which the preamble writes to `started`. It also sets `PRISM_CHILD_GROUPS`, the directory where a workflow scenario records the process group of each child it starts, so that the queue waits for the processes of that group that the supervisor proves are the run's ([Campaigns on this host](remote.md#campaigns-on-this-host)). [The rank environment](launch-your-own.md#the-rank-environment) lists every launcher PRISM reads.

## What is written where on the cluster

Everything a campaign writes lives under `W/campaigns/<name>`. This tree comes from a local dry run of one canary and six plan jobs, cut to one job:

```text
W/campaigns/<name>/
  campaign.json  plan.yaml  site.yaml  canary.yaml   uploaded by every submit
  manifest.json                                      plan expand, on the login node
  jobs/<job_id>/
    job.json  launch.sh                              plan expand
    attempts/<n>/
      handle.tmp, then handle                        submit.sh: sbatch's stdout, renamed on success
      submit.err                                     submit.sh: sbatch's stderr
      started                                        the preamble, before any rank
      log                                            sbatch --output: the batch script and every rank
      exit_code                                      the EXIT trap, by rename
      cancel                                         cancel.sh, before scancel
      log.tail                                       fetch.sh: the last log line naming a record, then the last lines that fit in 16 MiB, at most 200
  records/<run_id>.json                              rank 0 of each plan job
  canary/{manifest.json, jobs/..., records/...}      the same layout for canary jobs
```

`mkdir attempts/<n>` is the claim. The claim, the `sbatch`, and the rename to `handle` run in one shell on the login node, so a laptop crash cannot split them, and a claimed attempt is never submitted again. Rank 0 writes the record. Rank 0 also writes the side files the record lists beside it: `<run_id>.ranks.json.gz` with each rank's detail, and each rank's raw output, such as fio's JSON output, under `records/<run_id>-<family>/`. Fetch copies them back. On each target a run works in `<target>/prism-<run_id>`, which the rank that created it removes at the end of the run.

## Fetch copies results back through an allowlist

`prism remote fetch` runs `fetch.sh`, which sends one base64 tar of the records the campaign dir lacks, the `started`, `cancel`, and `exit_code` markers of every attempt, the `log.tail` of each attempt that has an `exit_code`, a `started` marker, or a log, and the side files that the records list. The laptop treats every byte as untrusted. `extract_stream` in `src/prism_bench/remote/fetch.py` writes a member only when it is a regular file and its name matches the record or marker pattern, or it is a side file that a valid record lists with the sha256 of its bytes. It replaces a local record with `teardown` `pending`, and a local side file or attempt marker whose bytes differ, and nothing else. It caps a side file at 256 MiB less 2 KiB, a record and the whole stream at 256 MiB, and any other member at 16 MiB. Records that do not fit in what the markers leave of the stream, and side files that do not fit in what the markers and records leave, wait for the next fetch, and `missing_count` includes such side files. [Fetch](remote.md#fetch) gives the caps.

A record that is not a valid `prism.record/v1` or `prism.record/v2` document, or that names a job this campaign does not have, goes to `<campaign dir>/quarantine/` and is listed in `quarantined`. It never reaches `records/`, so `prism report` never reads it. A job counts as fetched once its `log.tail` is on the laptop, which is what moves `next` past the fetch. [Fetch](remote.md#fetch) gives the exact patterns.

## One multi-node job in time

The diagram follows one two-node job from submit to fetch. Rank k stands for every rank other than rank 0. [timing-protocol.md](timing-protocol.md) owns the clock math: the calibration, the seven steps of each phase, and the skew bound.

```mermaid
sequenceDiagram
    autonumber
    participant L as Laptop
    participant G as Login node
    participant S as Slurm
    participant B as Batch host (node 0)
    participant R0 as Rank 0 (node 0)
    participant Rk as Rank k (node 1)
    L->>G: submit.sh over access stages files, runs plan expand, claims attempts/n
    G->>S: sbatch --parsable --no-requeue --dependency=singleton ...
    S-->>G: job id, renamed to attempts/n/handle
    Note over S: queued until the campaign's previous job ends and nodes are free
    S->>B: start launch.sh on the allocation
    B->>B: write attempts/n/started, export env, run install.setup
    B->>R0: srun starts tasks on node 0
    B->>Rk: srun starts tasks on node 1
    R0->>R0: listen on PRISM_PORT
    Rk->>R0: connect, retrying until joined (PRISM_RDZV_TIMEOUT_S)
    R0->>Rk: start calibration, a barrier, a clock gather, 32 pings per other clock domain
    R0->>Rk: idle window on each node's mount, then broadcast run id
    Note over R0,Rk: target probe, workdir, requirements, setup (untimed)
    loop each phase
        Note over R0,Rk: cache preparation, barrier, agree on failures
        Note over R0,Rk: t0, timed ops, t1 on each rank's own clock
        Rk->>R0: barrier, then gather the phase
    end
    R0->>Rk: end calibration, verify, teardown (untimed)
    Note over R0: write records/run_id.json under W
    Note over B: srun returns, the EXIT trap writes attempts/n/exit_code
    L->>G: status.sh reads squeue, then the markers
    G-->>L: exit_code 0, state succeeded
    L->>G: fetch.sh
    G-->>L: base64 tar of the record, exit_code, log.tail
```

Queue wait and the spread of task start times never enter a timed window. Every rank joins the hub, calibrates, and meets a barrier and an agreement before its `t0`, so a late node delays the job and does not stagger the phases.
