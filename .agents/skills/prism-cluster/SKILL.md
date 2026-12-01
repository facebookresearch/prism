---
name: prism-cluster
description: Reach a Slurm cluster from this machine, interview the user into a PRISM site file, deploy PRISM there, and run a plan on it as a resumable campaign, or run the campaign on this host when there is no cluster. Use when the user says "run prism on a Slurm cluster", "qualify storage on <cluster>", "deploy prism", "set up prism on my cluster", "check my prism jobs", "resume my prism campaign", "run this plan here", "run the plan on this machine", or "no cluster", or names a login node they want to benchmark from.
---

# Run PRISM on a Slurm cluster

PRISM reaches the cluster's login node through the site's access route, asks the user every question it needs, writes `sites/<site>.yaml`, and installs itself under a workdir there. PRISM decides what to ask and checks every answer. Your job is to relay its questions, pass the answers back, and stop when it says to. `docs/remote.md` is the reference for every field, message, and exit code.

Run every command from the directory that holds this repo's `README.md`, with `--json`. `prism remote probe`, `prism remote site`, and `prism remote deploy` each run remote steps of up to `access.timeout_s` seconds, 60 by default, and `prism remote site` may probe and deploy probes first. Set your shell tool's timeout above twice `access.timeout_s` for them. `prism remote submit` can run longer, as Run says. Claude Code's shell tool allows 120 s by default and 600 s at most. Codex exec allows 10 s by default.

## Start here

If a campaign exists, run `prism remote status --campaign prism-work/<site>/campaigns/<campaign> --json` and follow `next`:

```bash
prism remote status --campaign prism-work/<site>/campaigns/<campaign> --json
```

When the campaign dir is not on this machine, first ask the user whether a follow or another campaign command still drives it on another machine, and wait until none does. Two copies of one campaign dir driven at once can pass the node-hour cap, as "Campaigns" in `docs/remote.md` says. Then list the site's campaigns and rebuild the one the user names from the cluster:

```bash
prism remote campaigns --site sites/<site>.yaml --json
prism remote status --site sites/<site>.yaml --campaign prism-work/<site>/campaigns/<campaign> --json
```

A campaign command that exits 2 with `context_conflict` at `--campaign` says in its msg whether another campaign holds the name, a submit of the campaign started on another bundle, or another process, such as a follow, drives the campaign dir. Do not run it again. Show the user the msg and ask whether to wait for that process, submit again, or start a new campaign under another name.

With no campaign, begin at Reach the cluster, or at Run a campaign on this host when the user has no cluster.

## Reach the cluster

1. Look for an existing site file in `sites/` and for an org skill that covers this cluster before you start an interview. Reuse what you find.
2. Before the first `prism remote` call, have the user run any provider login, such as `gcloud auth login`, `aws sso login`, `az login`, or their org's tool, in their own terminal. Then have them run `ssh` with the site's arguments and `<host> true` once, or the `exec` argv plus `true` for a `command` route. PRISM runs ssh with `BatchMode=yes` and no tty, so this accepts the host key and fetches any short-lived key. When a step exits 3 with `ssh cannot verify the host key` or `the server refused the key`, send the user back to this step.
3. Recommend a fixed login node, such as `login1.cluster.example`, over a round-robin alias. Each step may otherwise land on a node with another host key and other modules.
4. When the cluster needs 2FA, the user answers `ssh_2fa` with `true`, which writes `ControlPath=~/.ssh/cm-%C`. PRISM then prints the command that opens the ssh master, and the user runs it in their own terminal. The expanded path must stay at or below 86 bytes, which a long home directory can exceed, and `prism remote probe` warns when it does. This recipe in the user's ssh config does the same:

   ```text
   Host login1
     ControlMaster auto
     ControlPath ~/.ssh/cm-%C
     ControlPersist 8h
   ```

5. `-o` options reach only the final hop. When the user names a jump host, tell them to add a `Host bastion` block with `BatchMode yes`, `ControlMaster auto`, `ControlPath ~/.ssh/cm-%C`, and `ControlPersist 8h` to `~/.ssh/config`, or to the file they answer as `ssh_config`.
6. Never ask for a password, key, or token. PRISM rejects them. Offer `StrictHostKeyChecking=accept-new` through `ssh_options` only when the user chooses trust on first use. Never pick it for them.
7. Some routes need a Host alias rather than PRISM answers. `docs/remote.md` lists them: AWS SSM through a `ProxyCommand` alias, Slurm on Kubernetes through its login LoadBalancer or a `kubectl port-forward` the user starts, and short-lived keys through an alias with the site's `IdentityFile` or `CertificateFile`. It also lists the shapes PRISM cannot reach, such as web-only portals, tty-only hosts, and schedulers other than Slurm. Tell the user when their cluster is one of those.

## Probe and interview

Run one loop. Each round is one command:

```bash
prism remote site --answers prism-work/<site>/answers.json --out sites/<site>.yaml --set <id>=<value> --json
```

- Exit 0 with `complete` true means `sites/<site>.yaml` is written. Go to Deploy.
- Exit 0 with `complete` false lists `questions`. Ask all of them in one message, each with its `why` and `default`, then rerun with one `--set <id>=<value>` per answer. `--set <id>=` keeps the default. `text` and `choice` answers are raw text, and every other kind is JSON, such as `--set 'targets=["/scratch"]'`.
- Show the user every line of `warnings`.
- Exit 2 at `answers.<id>` re-asks that id with the msg. At `answers.sbatch_extra` the msg is the scheduler's own rejection, such as a missing `--constraint` or `--account`.
- Exit 3 at `access.setup` re-asks `login_setup`.
- Exit 3 at `access` shows every msg to the user. Then re-ask `access_via`, the `ssh_*` answers, or `access_command`, or wait while the user opens the ssh master the msg names.
- Pass `--reprobe` when the user changed something on the cluster that the cached facts cannot see.

This prints the facts again for a site that already exists:

```bash
prism remote probe --site sites/<site>.yaml --workdir <workdir> --json
```

When the `python` question says no Python 3.10+ was found and the login node has glibc 2.17 or newer, offer a python-build-standalone `install_only` build for each node architecture the site needs, never a `+static` musl build. The user downloads it on this machine, because the cluster may have no internet, and streams it through the access route. For `via: ssh`:

```text
ssh <ssh args> <host> 'mkdir -p <workdir>/python/<name> && tar -xzf - -C <workdir>/python/<name>' < python.tar.gz
```

For `via: command`, run the `exec` argv with `sh -c '<the same command>'`. Then answer `python` with `<workdir>/python/<name>/python/bin/python3`.

## Environments

Write the user's runtime as interview answers: `python` for the interpreter, the same `export` line in `install_setup` and `login_setup` when it needs a library path, and `launch_command`, `rank_python`, the image Python's tag in `platforms`, and `cache_drop=false` for a container. [Runtimes](../../../docs/remote.md#runtimes) and [Containers](../../../docs/remote.md#containers) give the site fields these answers write.

Check for container runtimes only when the user mentions containers. Through the access route, run `srun --help 2>&1 | grep -q container-image` for pyxis, and `command -v apptainer` and `command -v singularity` for apptainer. Tell the user that container runs are untested in this release and that the first canary job settles them.

## Deploy

```bash
prism remote deploy --site sites/<site>.yaml --json
```

- It prints `digest`, `bin`, `version`, `platforms`, `reused`, and `promoted`. `reused` true means a working copy with this digest was already there, and nothing was uploaded.
- When PyPI is unreachable it exits 3 at `--wheelhouse`. Ask the user to set `HTTPS_PROXY`, or to download the wheels and pass `--wheelhouse DIR`, as `docs/remote.md` shows.
- `prism: needs Python` in the msg re-asks `python`. `prism: no deps` re-asks `platforms`.
- Exit 4 at `remote.deploy` with `workdir is not empty and has no .prism-root` means the workdir holds other files. Re-ask `workdir`.
- Exit 4 at `remote.deploy` or `remote.submit` with `is owned by uid` or `is writable by group or others` in the msg means another user could change what the jobs run. Show the user the msg and re-ask `workdir`. Never chmod the directory.
- Exit 4 at `remote.deploy` or `remote.submit` with `cannot read <dir>` means the login node cannot enter that dir on the way to the workdir, or cannot list the workdir. Show the user the msg and re-ask `workdir`.
- `--promote` also points `<workdir>/prism/current` at this bundle. Pass it only when the user asks for a stable path.

## Selfcheck the cluster mount

Before you plan on a mount with no PRISM record, run `prism selfcheck` on one compute node with the PRISM you deployed, never on the login node or this machine. PRISM has no remote selfcheck, so you submit it as a one-node Slurm job through the access route. No campaign's node-hour bound counts it, so ask the user to approve one node for `limits.max_job_minutes` plus `limits.kill_grace_s` first. Fill in the placeholders from the site file and the deploy:

- `<bin>` is the deploy's `bin`. Run deploy again to print it. It answers with `reused` true and uploads nothing.
- `<scratch>` is a mount path in `mounts` with no PRISM record. Run one job per such mount. `<workdir>` is `access.workdir`.
- `<sbatch args>` is `-p` with `launch.partition`, `-A` with `launch.account`, `--cpus-per-task` with `launch.cpus_per_rank`, and each `launch.sbatch` entry, leaving out the null ones.
- `<job lines>` is each `install.setup` line, an `export NAME=value` for each `env` entry, and `launch.command` with `{prism}` replaced by `<bin> selfcheck --target <scratch> --json` and `{bin}` by `<bin>`, joined by `; `. Set `{nodes}`, `{ranks}`, and `{ranks_per_node}` to 1 here and in `<sbatch args>`.

For `via: ssh`, submit the job, wait for it, then copy the JSON back from the shared workdir:

```text
ssh <ssh args> <host> 'sbatch --wait -N 1 -t <max_job_minutes> <sbatch args> -o <workdir>/selfcheck.json -e <workdir>/selfcheck.err --wrap "<job lines>"'
ssh <ssh args> <host> 'cat <workdir>/selfcheck.json; cat <workdir>/selfcheck.err >&2; rm -f <workdir>/selfcheck.json <workdir>/selfcheck.err' > selfcheck.json
```

Put any `access.setup` lines in front of `sbatch`, each followed by `; `. For `via: command`, run the `exec` argv with `sh -c '<the same command>'`.

`sbatch --wait` exits with the selfcheck's own exit code, so handle that code and `selfcheck.json` as step 2 of the `prism-qualify` skill says. When `selfcheck.json` is empty, the job ended before the selfcheck did, for example at the time limit or on a node failure: show the user `selfcheck.err` and the `sbatch` exit, and stop. The selfcheck runs 12 rounds of PRISM, fio, and dd, in which each tool writes and reads a file of at most 1 GiB, so it moves up to 72 GiB, about 6.5 minutes at 0.2 GB/s (inferred, arithmetic on a hypothetical rate), so `max_job_minutes` must be above that, with room for a slower mount. The queue wait can outlast your shell tool's timeout, so run the first command in the background when your tool allows it, or else set the timeout above `max_job_minutes` plus `kill_grace_s` plus the queue wait. The selfcheck removes its own files from `<scratch>`.

## Plan

Hand the plan to the `prism-qualify` skill, `.agents/skills/prism-qualify/SKILL.md`, which turns the user's question into a `prism.plan/v1` file. Check it before the first submit:

```bash
prism plan validate <plan> --json
```

## Budget

Before the first submit on Slurm, set `limits.kill_grace_s` as [Limits](../../../docs/remote.md#limits) says. Show the user the bound and the limit that a submit `next` names in its `why`, as [The budget bounds every attempt](../../../docs/scheduling.md#the-budget-bounds-every-attempt) defines them, and pass only the number of node-hours the user approved. Never invent one.

When you show the bound, tell the user the two conditions it rests on: no two copies of a campaign dir are driven at once, as [Campaigns](../../../docs/remote.md#campaigns) says, and SIGKILL ends each run, as [Budget](../../../docs/remote.md#budget) says.

## Run

Run one benchmark at a time on a storage system, on this host or on a cluster. Count the targets that reach one storage backend as one system. PRISM takes no lock on a storage system. Submit no campaign while another campaign, or another benchmark such as fio, IOR, or mdtest, runs on the same system. When the user asks for two plans on it at once, submit the second once every job of the first has ended, and say why. A neighbor job is the one exception, because its load generator runs inside the job, as [scheduling.md](../../../docs/scheduling.md#run-one-benchmark-at-a-time-on-a-storage-system) says.

Before a dense campaign, one with 64 or more agents or ranks per node or 4 or more nodes on shared storage, follow [Before a dense campaign on shared storage](../../../docs/scheduling.md#before-a-dense-campaign-on-shared-storage). Ask the storage owner, state the projected client load of a calibration run below that density beside the bound, and stage the plan with `--only`. Drive each stage but the last with `prism remote status --wait-s` and `prism remote fetch`, because follow stops while a later stage is planned. Never pick the stages or the window for the user.

Submit once:

```bash
prism remote submit --site sites/<site>.yaml --plan <plan> --campaign prism-work/<site>/campaigns/<campaign> --max-node-hours <bound> --json
```

A plan submit can outlast your shell tool's timeout, as [Submit sends jobs in steps that fit the timeout](../../../docs/scheduling.md#submit-sends-jobs-in-steps-that-fit-the-timeout) shows. Claude Code's default 120 s shell timeout covers at most about 45 jobs at 2.5 s per `sbatch` (computed: 120 s / 2.5 s, less the first step's PRISM checks). Run a plan submit in the background when your tool allows it, or set your shell tool's timeout to cover the whole submit. When your tool kills a submit, or it exits 4 at `remote.submit` with a detail that says how many jobs `campaign.json` records, run the same submit command again, which adopts the jobs that went out. The rerun's bound can be above the limit the user approved, as [Budget](../../../docs/remote.md#budget) says. Then the rerun exits 2 with `validation` at `--max-node-hours` and submits nothing, so confirm the higher limit with the user. When `next` asks about an attempt whose outcome is unknown, ask the user, and never call that plan a pass.

Then run the `next.argv` that each command prints, and after a fetch, which prints no `next`, run status. The loop polls, fetches, submits the plan jobs once the canary is fetched, and ends on the report:

```bash
prism remote status --campaign prism-work/<site>/campaigns/<campaign> --wait-s <wait_s> --json
```

```bash
prism remote fetch --campaign prism-work/<site>/campaigns/<campaign> --json
```

```bash
prism report --campaign prism-work/<site>/campaigns/<campaign> --json
```

Run the report only when `next` names it. Before then it reads each job not yet fetched as a missing record, so its verdict is not final. Its `survivorship` rows count every attempt of each plan cell, and a cell whose attempt ended without a record, or whose attempt is `incomplete` because its outcome is unknown, stays `inconclusive` after a retry passed: give the user the `lost_detail` of each such cell, or the `survivorship` criterion's reason, which names the incomplete attempt.

- The first submit runs only the canary jobs. Plan jobs go out with the submit that `next` names once the canary is fetched.
- On the first status call, pass a `--wait-s` that leaves room under your shell tool's timeout for the poll's own steps, which [Status](../../../docs/remote.md#status) bounds, and `--wait-s 40` when you do not know the limit. On a site with `cpu_policy`, also pass a `--wait-s` above its `cpu_policy.timeout_s`, because status stops a collector run still going at the wait, as that section says. When your shell timeout leaves no room for that, run `prism remote follow` instead. Status echoes the value into `next.argv`, so later polls keep it.
- Relay `summary` to the user on each poll, word for word.
- To stop the campaign, run the cancel below. It cancels only jobs this campaign submitted:

```bash
prism remote cancel --campaign prism-work/<site>/campaigns/<campaign> --json
```

Then tell the user that each run the cancel stopped leaves files on the target, as [What a stopped run leaves](../../../docs/launch-your-own.md#what-a-stopped-run-leaves) lists, for them to remove by hand.

## Replicate before you publish

Before a system's numbers leave the team, measure its A/A band once: run `examples/plans/aa-noise.yaml` as two campaigns on two different days, report both, and keep the `noise.json` that `--out` writes:

```bash
prism report --campaign <dir1> --campaign <dir2> --out <out> --json
```

Run the plan whose numbers you publish as two campaigns as well, report them with `--noise <out>/noise.json`, and quote each answer's `evidence:` line beside its numbers.

## When to stop and ask

Stop and ask the user at every `ask_user`, at every exit 3, and before any command PRISM did not print.

- When a canary job fails, read its log tail, whose path `why` names. `prism: needs Python` re-asks `python`, and `prism: no deps` re-asks `platforms`. `Exec format error` or `cannot execute binary file` re-asks `rank_python`.
- `cannot reach rank 0 at <host>:<port>` means TCP between compute nodes on that port is closed, or the host name does not resolve on the other nodes. Ask the user to open `rdzv_port` between compute nodes in the security group or firewall. When the name does not resolve, add the line `export PRISM_RDZV=$(hostname -I | cut -d' ' -f1):<rdzv_port>` to `install_setup`. It runs on the batch host, which is rank 0's node.
- When `next` names a fetch again, stop and ask with its `why` in the two cases in which `prism remote follow` stops on a fetch, which [Follow](../../../docs/remote.md#follow) lists. A `why` that says a job was fetched incomplete names the job and the reason, such as a log tail the log has outgrown. Run the fetch and status it names before a submit with `--retry`. Such a submit still retries the job and warns that it may have measured.
- A `why` with `--retry` names the states a resubmit would retry. Ask before you add that flag to the submit, because a retry spends node-hours again.
- Never write a `launch.command` that wraps `kubectl` or `ray`. Ranks started that way bypass the scheduler contract in `docs/remote.md`.

## Run a campaign on this host

Use this route when the user says "run this plan here", "run the plan on this machine", or "no cluster". The jobs run on this host one at a time, with the canary, the budget, and resume of a cluster campaign, as "Campaigns on this host" in `docs/remote.md` describes. Never run `prism remote deploy` or `prism remote site` for a local site.

1. Copy the shipped local site:

   ```bash
   mkdir -p prism-work/local
   cp sites/local.yaml prism-work/local/site.yaml
   ```

2. Ask the user which directory each target of the plan should test. In `prism-work/local/site.yaml`, set `mounts` to one entry per target name with that directory, and set `access.workdir` to a directory off those mounts, which holds the job files, logs, and records. Keep the shipped `~/prism-work` unless the user names another directory that only they can write. Jobs run files from the workdir, so submit exits 4 at `remote.submit` for a workdir that another user owns or can write. Show the user that message. For a directory that group or others can write, it asks them to remove the directory or choose another workdir, because a chmod keeps whatever another user put there.

3. Check the plan and submit once. Every local job counts as one node for `limits.max_job_minutes`, and so does each canary job, as [Canary](../../../docs/remote.md#canary) and the worked bound of [Campaigns on this host](../../../docs/remote.md#campaigns-on-this-host) show. Pass only the bound the user approved:

   ```bash
   prism plan validate <plan> --json
   prism remote submit --site prism-work/local/site.yaml --plan <plan> --campaign prism-work/local/campaigns/<campaign> --max-node-hours <bound> --json
   ```

4. Follow `next` as in Run, with `local` as the site. The loop ends on the report:

   ```bash
   prism remote status --campaign prism-work/local/campaigns/<campaign> --wait-s <wait_s> --json
   ```

   ```bash
   prism remote fetch --campaign prism-work/local/campaigns/<campaign> --json
   ```

   ```bash
   prism report --campaign prism-work/local/campaigns/<campaign> --json
   ```

- Give each campaign its own name. Jobs of every campaign of this user on this host share one queue, which knows a campaign by its name.
- Tell the user that the host is shared with other users and daemons, so a result holds for a shared host unless they know it was idle.
- To stop the campaign, run the cancel below, never `kill -9`, which leaves the job `lost`:

  ```bash
  prism remote cancel --campaign prism-work/local/campaigns/<campaign> --json
  ```

  Then tell the user that each run the cancel stopped leaves files on the target, as [What a stopped run leaves](../../../docs/launch-your-own.md#what-a-stopped-run-leaves) lists, for them to remove by hand.

- When the campaign dir is gone, list the campaigns and rebuild the one the user names:

  ```bash
  prism remote campaigns --site prism-work/local/site.yaml --json
  prism remote status --site prism-work/local/site.yaml --campaign prism-work/local/campaigns/<campaign> --json
  ```

## Permissions

Ask the user to approve each `prism remote` call on its own, and `prism report` as a whole command, never `prism` as a whole. [Agent sandboxes](../../../docs/remote.md#agent-sandboxes) says why each call runs outside your sandbox, which site files and fields name the commands a call runs, and what lets each agent run it. Tell the user to read the whole of each site file a call loads, and the file that its `access.config` names, before approving the call. Never change `workdir` or a field that names a command, in a site file or in a campaign's `site.yaml`, without the user's explicit OK. Keep the workdir out of every directory you can write, such as the repository or, under Codex, `/tmp`, because the jobs run the `launch.sh` files staged there. Show the user the row for their agent in the table of that section.
