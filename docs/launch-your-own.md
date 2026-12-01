# Launch your own ranks

This page is for client hosts without Slurm, such as a vendor lab: you start every rank of a job yourself, with `mpirun` or `ssh`. On one host, `prism launch --ranks N -- <command>` starts the ranks for you. On a Slurm cluster, a site profile writes the launch scripts, as [site-profiles.md](site-profiles.md) explains.

## The rank environment

Every rank reads its place in the job from the launcher's environment: torchrun, SLURM, OpenMPI, MPICH, PMIx, or the plain contract that any launcher can set. Under Slurm only a task of an `srun` step is a rank, one with `SLURM_STEP_ID` below 4294967280 (srun(1)). An sbatch script that runs PRISM without `srun` has `SLURM_PROCID` 0 and no `SLURM_STEP_ID` (sbatch(1)), so it reads the next launcher below, or runs as one rank, whatever `--ntasks` says:

| Variable | Meaning |
| --- | --- |
| `RANK` | This rank, from 0 |
| `WORLD_SIZE` | The number of ranks in the job |
| `LOCAL_RANK` | This rank's place on its host, from 0 |
| `LOCAL_WORLD_SIZE` | The number of ranks on this host |
| `MASTER_ADDR` | The host of rank 0 |
| `MASTER_PORT` | The port rank 0 listens on |

Peers connect to a TCP hub on rank 0. These variables override or complete what the launcher sets:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PRISM_RANK` | unset | This rank. It wins over every launcher and needs `PRISM_WORLD_SIZE` |
| `PRISM_WORLD_SIZE` | unset | The number of ranks, with `PRISM_RANK` or under PMIx |
| `PRISM_LOCAL_RANK`, `PRISM_LOCAL_WORLD_SIZE` | `PRISM_RANK`, `PRISM_WORLD_SIZE` | This rank's place on its node, with `PRISM_RANK` or under PMIx |
| `PRISM_RDZV` | unset | Where rank 0 listens, as `host:port` or `[addr]:port` for an IPv6 address |
| `PRISM_PORT` | `29555` | Rank 0's port when its host comes from `MASTER_ADDR` under torchrun or from the SLURM node list |
| `PRISM_RDZV_TIMEOUT_S` | `300` | Seconds every rank has to join the hub: a peer keeps dialing rank 0, and rank 0 waits for every peer. It also bounds how long a rank waits for the worker processes it forks to set up, and, capped at 20 s, the wait at the end of every run. Each `checkpoint.dcp_*` rank passes it to torch as the timeout of its connect to the checkpoint store, and waits at most that long for the start of each torch group it makes and for the probe of the save's collectives before a setup save, as its benchmark page says |
| `PRISM_JOB_TOKEN` | the launcher's | Names this run of the job. Every rank of one job must have the same token |

PRISM takes a rank's node from the launcher where the launcher names one: `SLURM_NODEID` under Slurm and `GROUP_RANK` under torchrun. Under any other launcher, it takes rank r to be local rank r % L of node r // L, where L is the local world size, so an MPI or hand-written launch must place ranks on hosts in blocks of L, as mpirun's default mapping does (`test_resolve_precedence` and `test_slurm_cyclic_step_pairs_cross_node_ranks_on_two_nodes` in `tests/unit/test_context.py`). A round-robin placement such as `mpirun --map-by node` is not supported. Under OpenMPI, MPICH, and PMIx, PRISM refuses it: once every rank has joined the hub, and before any rank touches its target, rank 0 checks each rank's host, node index, and local rank against those blocks, each node on a host of its own. When two node indices share a host, one node index spans two hosts, or a rank's local rank differs from its block, every rank exits 2 with kind `context_conflict`, with no workdir and no record, naming the ranks that break the placement and the placement PRISM supports, and under PMIx saying to set `PRISM_LOCAL_WORLD_SIZE` and `PRISM_LOCAL_RANK` (`test_an_mpi_placement_off_the_node_blocks_exits_2_before_setup` in `tests/unit/test_runner_hosts.py`, `test_placement_error` in `tests/unit/test_context.py`). PRISM tells hosts apart by the boot id of their kernel, `/proc/sys/kernel/random/boot_id`, which every container of one machine shares, so two containers of one machine are one host whatever their hostnames. Where the kernel gives no boot id, or the file reads empty or is not UTF-8, PRISM uses the hostname (`test_host_of_reads_the_boot_id` in `tests/unit/test_context.py`, `test_machines_whose_boot_id_reads_empty_are_told_apart_by_hostname` in `tests/unit/test_runner_hosts.py`, and `test_a_boot_id_that_is_not_utf8_uses_the_hostname` in `tests/unit/test_hostfiles.py`). Slurm and torchrun ranks go unchecked, since PRISM numbers them by the node the launcher names. The ranks of a launch through `PRISM_RANK` or the plain contract go unchecked too, since `prism launch` starts its ranks through them and its `--nodes` simulates nodes on one host, so a hand-written launch through them, such as the `ssh` loop below, must place its ranks in blocks itself (`test_a_launch_outside_mpi_runs_no_host_check` in `tests/unit/test_runner_hosts.py`). An incomplete or inconsistent launcher environment exits 2 with kind `context_conflict`. A rank 0 that cannot bind its port for a reason other than ENOBUFS or ENOMEM exits 2 with kind `context_conflict` and names the port. A peer that cannot reach rank 0 names its address, as in `cannot reach rank 0 at node1:29555: Connection refused`.

## One hub per job

Each rank's hello to rank 0 carries a digest of its job token, and rank 0 refuses a rank whose token differs from its own: it sends that rank an abort frame that marks the refusal and closes its connection, and the refused rank exits 4 with kind `rank_lost`, naming rank 0 and the mismatch: `rank 0 refused this rank for a job token mismatch: rank 0 runs another job on this port; set PRISM_RDZV or PRISM_PORT to a port no other job uses`. So when two jobs use one port, as two jobs under Slurm or torchrun on the default port 29555 do when they share rank 0's host, a rank of one never joins the other and adds its numbers to the other's record. Without `PRISM_JOB_TOKEN`, the token comes from the launcher:

| Launcher | Token |
| --- | --- |
| Slurm | `SLURM_JOB_ID.SLURM_STEP_ID` |
| torchrun | `TORCHELASTIC_RUN_ID@MASTER_ADDR:MASTER_PORT`, since the run id is `none` unless `--rdzv-id` or `--standalone` sets it |
| OpenMPI, PMIx | `PMIX_NAMESPACE`, when set |
| `prism launch` | A new random token for each launch, in `PRISM_JOB_TOKEN` |
| MPICH, the plain contract | None |

With `--job FILE`, every rank adds the job file's `job_id` to its token. Under MPICH or the plain contract without a job file, two jobs that run at once on one port can still join each other, so give each its own port, or set `PRISM_JOB_TOKEN` to one value per job on all of its ranks. The refused job still fails: its rank 0 cannot listen on the port that the other job holds, or waits for the refused ranks until `PRISM_RDZV_TIMEOUT_S` ends its join.

## Start every rank together

Start every rank of a job within `PRISM_RDZV_TIMEOUT_S` (300 s). The ranks meet at rank 0's hub before the first phase, so a late rank delays the job and does not stagger the measured phases. A rank later than the timeout fails the job: every other rank exits 4 with kind `rank_lost`. After the join a slow rank is never lost, because ranks wait for each other as long as every connection is alive, except in the starts of the torch groups of the `checkpoint.dcp_*` scenarios and in the probe of the save's collectives before a setup save. There each rank waits at most `PRISM_RDZV_TIMEOUT_S`, and then every rank fails with an error that names the call and each rank still in it. A rank that is killed, or whose host stops answering TCP keepalive probes (within 60 s), makes every other rank exit 4 with kind `rank_lost` and a message naming it, such as `lost rank 3`, unless wrong data or another failure leads the error by the rule of [Findings](timing-protocol.md#findings). Rank 0 writes the record first. Each rank that meets the loss before every rank agreed how the run ended leaves the workdir it created, rank 0 included, because another survivor may still be writing there until it learns of the loss, as [What a stopped run leaves](#what-a-stopped-run-leaves) says. After any other failure, rank 0 writes the failed record before teardown with `teardown` `pending`, as it writes a passing run's record, so a kill during a teardown that hangs on the failing storage still leaves it. It does so even after the scenario used up rank 0's descriptors, as [The runner](timing-protocol.md#the-runner) says. The record describes each target from the mount entry and statvfs read before the run started and never looks a target up again, so a target whose lookup keeps failing still gets its record. At the end of every run, after teardown, each other rank hands rank 0 its stage times and the findings it holds and waits until rank 0 has written the record again, so a launcher that ends the job on the first nonzero exit, as `srun --kill-on-bad-exit` does, cannot lose the record. Rank 0 then answers each of them with the record's error, and each rank exits with its code, also after a rank that only rank 0 found lost at the end (`test_a_rank_lost_after_the_last_meeting_fails_every_rank` in `tests/unit/test_runner.py`). Each other rank waits for rank 0 at most `PRISM_RDZV_TIMEOUT_S`, capped at 20 s, and rank 0 waits for the other ranks at most half that, or three quarters after a loss, each wait counted from the first loss that its rank met, or else from the start of its wait, both below the 30 s that `prism launch` gives the other ranks once one fails (`--grace-s`), as [Findings](timing-protocol.md#findings) says. A rank whose wait for rank 0 ends that way prints `prism: error: no confirmation within <s> s, PRISM_RDZV_TIMEOUT_S capped at 20 s, that rank 0 wrote the record <path>` and exits with its own code. After a failure that every rank agreed on, each rank that created a workdir removes it last, after that wait, so a removal that hangs holds no other rank.

## What a stopped run leaves

The ranks agree how the run ended once the last pass verified and rank 0 wrote the record, or once they agreed on a failure. A rank that leaves the run before then, because it met a lost rank, got SIGTERM, or met an exception that PRISM does not catch, such as the `KeyboardInterrupt` that Ctrl-C raises, runs only its scenario's release step, not its `teardown`. It also leaves the workdir it created, and so does rank 0 unless SIGTERM stopped it. Rank 0 may still be reading that rank's files in verify, and a file that PRISM removed would read as missing, a violation blamed on the storage (`test_a_rank_that_leaves_releases_and_removes_nothing` and `test_a_group_lead_that_leaves_in_verify_keeps_its_workdir` in `tests/unit/test_runner.py`). After a lost rank, another survivor may still be writing in rank 0's workdir, so rank 0 keeps it (`test_a_group_lead_keeps_its_workdir_after_a_loss`). A victim that leaves in its teardown between the passes of a neighbor job stops that teardown there and also leaves the workdir it created, unless it is rank 0 and SIGTERM stopped it (`test_sigterm_in_a_victims_teardown_between_passes_keeps_the_workdir`). A rank that met a lost rank before the agreement never reaches it, so SIGTERM in the release step that it then runs changes nothing of what it removes, unless it is rank 0 (`test_sigterm_in_the_release_step_after_a_loss_keeps_the_workdir`, `test_sigterm_in_rank0s_release_step_after_a_loss_removes_its_workdir`). Rank 0 removes the workdir it created after the record, unless it met a lost rank before every rank agreed how the run ended. SIGTERM makes it remove that workdir at once and write no record, also after such a loss when SIGTERM lands before its teardown stage ends. A rank that Ctrl-C stops removes nothing, rank 0 included. So a run that a lost rank or SIGTERM stops before every rank agreed how it ended leaves these on the target until you remove them, and a run that Ctrl-C stops, or that a lost rank stops with no SIGTERM to rank 0 before its teardown stage ends, also leaves rank 0's workdir:

- The workdir `prism-<run_id>` on each target or node where a rank other than rank 0 created it, as on each target of a target list that rank 0 does not use, on a target that only a neighbor uses, and on each node of a node-local target but rank 0's.
- Each directory or file of the run that its scenario keeps outside the workdir:
  - `agent.session`: `<target>/prism-agent/<run_id>`, the same directory under each `workspace_target`, `memory_target`, and `scratch_target` that is set, and, with `probes` under `share=private` and `probe_root=workspace`, each rank's marker `.<run_id>.rank<r>` beside its workspace root.
  - `agent.tools`: `<home_target>/prism-agent/<run_id>`, when `home_target` is set.
  - `checkpoint.*`: `<target>/prism-checkpoint/<run_id>`.
  - `data.write` and `data.read`: `<target>/prism-data-<run_id>` without `dataset_dir`, and with `dataset_dir` the ranks' markers `.<run_id>.rank<r>` in it and the manifest `.<run_id>.prism-dataset.json` that `data.write` set aside there.
  - `fio.job`: `<target>/prism-fio-<run_id>`.
  - `metadata.list` with `scan_rate` and no `dataset_dir`: `<target>/prism-list-<run_id>`.
  - `metadata.stat` with `stat_peer` above 0 or `revisit_s` set: `<target>/prism-stat-<run_id>`.
  - `workflow.*`: `<target>/prism-workflow/<run_id>`, and for `workflow.conda` with `pkgs_dir=local` each node's `<TMPDIR>/prism-<run_id>`.
  - `swarm.publish`: each publisher's `<TMPDIR>/prism-<run_id>/src-r<rank>` and its manifest `src-r<rank>.manifest.json`.

A rank that SIGTERM stops after every rank agreed how the run ended, in the wait for the failed record or in its teardown stage, stops there and removes the workdir it created, so only what its teardown had not reached stays (`test_sigterm_after_every_rank_agreed_how_the_run_ended_removes_the_workdir`).

SIGKILL, such as a scheduler's after its kill grace, and the loss of a node end a rank at once, so that rank removes nothing more, rank 0 included. A run that SIGKILL ends on every rank leaves every workdir and each directory of the list above that its ranks had not removed yet.

A run that no stop ends can still leave its workdir, or the `fio.job` directory of the list above, when a removal of its teardown keeps meeting ENOTEMPTY or EBUSY through the 10 s of tries that [The runner](timing-protocol.md#the-runner) describes. Its record's `teardown` is then `failed` (`test_workdir_removal_retries_while_an_entry_is_held` in `tests/unit/test_runner.py` and `test_rank_dir_removal_retries_while_an_entry_is_held` in `tests/unit/test_fio_parse.py`). The run directories of `agent.session` and the checkpoint scenarios can also stay when those tries end with ENOTEMPTY or EBUSY, or when removal meets another error such as EACCES. The record then holds `teardown` `failed`. Under `agent.session`'s `cleanup_errors=count`, the directory stays and stderr names it as `prism: rank <r> teardown left <path>: <error>`. The record then holds `teardown` `done` if teardown had no other failure (`test_remove_roots_retries_enotempty` in `tests/unit/test_runner.py`, `test_teardown_fails_on_an_entry_it_cannot_remove` in `tests/unit/test_agent.py`, and `test_checkpoint_teardown_fails_on_an_entry_it_cannot_remove` in `tests/unit/test_checkpoint.py`).

## Preflight

First run `prism env --calibrate --json` on every rank, launched exactly the way the job will be, to check that every host reaches rank 0. The `mpirun` line uses the OpenMPI recipe below, and the other two start the ranks on one host:

```bash
mpirun -H h1:8,h2:8 -np 16 -x PRISM_RDZV=h1:29555 prism env --calibrate --json
prism launch --ranks 8 -- prism env --calibrate --json
python -m torch.distributed.run --standalone --nproc-per-node 8 -m prism_bench env --calibrate --json
```

With `--calibrate`, every rank joins the hub and only rank 0 prints, with `timing` holding `barrier_spread_ns`, `rtt_p99_ns`, and `skew_bound_ns`, as [timing-protocol.md](timing-protocol.md) defines them. Without it, `prism env --json` prints one document per rank with the blocks `tool`, `context` (the resolved rank context), `host`, `timing`, `target`, `requirements`, `client`, and `toolchain`, where `timing` and `target` are null unless asked for. `client` names the kernel release and the NFS and Lustre client modules that `/sys/module` shows, as `node_facts[].modules` does in a record. `toolchain` identifies `sh`, `git`, `python3`, `conda`, `fio`, `grep`, `sed`, and `find` on this rank's `PATH` as `node_facts[].tools` does in a record, so before any job runs, differing `tools_digest` values show nodes that differ in a tool's sha256 or version line or in the C library.

Then, on one host, describe the mount and cross-check PRISM against fio and dd on it:

```bash
prism env --target <mount> --json
prism selfcheck --target <mount> --json
```

## Expand and launch

Expand the plan without `--site`, into a directory every host sees, here `<shared>`, because every rank reads its `job.json`:

```bash
prism plan expand plan.yaml --out <shared>/out --json > expand.json
```

Then run each job of `expand.json`, in its order, on the `ranks` its `job.json` holds, with one of two recipes. `--out <shared>/records` must also be a directory every host sees, because only rank 0 writes the record.

With OpenMPI, here 16 ranks on two hosts of 8, PRISM reads the OpenMPI rank variables, and `PRISM_RDZV` says where rank 0 listens. mpirun's default mapping fills the 8 slots of h1 before those of h2, so ranks 0 to 7 are node 0 on h1 and ranks 8 to 15 are node 1 on h2, the blocks that PRISM assumes. Under `--map-by node`, whose round-robin placement PRISM does not support, every rank exits 2 with kind `context_conflict` before setup, as [The rank environment](#the-rank-environment) says:

```bash
mpirun -H h1:8,h2:8 -np 16 -x PRISM_RDZV=h1:29555 prism run <scenario> --job <job.json> --out <shared>/records
```

Without MPI, start each rank over `ssh` with the plain contract, once per rank, then wait for all of them:

```bash
ssh <host> "RANK=<r> WORLD_SIZE=<n> LOCAL_RANK=<l> LOCAL_WORLD_SIZE=<p> MASTER_ADDR=<h1> MASTER_PORT=29555 prism run <scenario> --job <job.json> --out <shared>/records" &
wait
```

This loop starts a 16-rank job on the same two hosts of 8, with `J` set to its `job.json`. The remote shell reads `'$J'` in single quotes, so a space, `$`, or `*` in the path works, and a `'` does not:

```bash
S=$(jq -r .scenario "$J")
for r in $(seq 0 15); do
  h=h$((r / 8 + 1))
  ssh "$h" "RANK=$r WORLD_SIZE=16 LOCAL_RANK=$((r % 8)) LOCAL_WORLD_SIZE=8 MASTER_ADDR=h1 MASTER_PORT=29555 prism run $S --job '$J' --out <shared>/records" &
done
wait
```

Then judge the records with `prism report <shared>/records --plan plan.yaml`.

## Bound a job from outside

PRISM bounds some waits and not others. The `duration_s` stonewall is checked before each op, so it stops a rank from starting ops, and the rank finishes the op it is in ([How long a phase runs](metrics.md#how-long-a-phase-runs)). A scenario's `timeout_s`, such as that of `coord.lock` under `lock_kind=excl_file`, ends a wait that PRISM makes itself, one try at a time. A `fio.job` section that sets `runtime` ends once fio runs 305 s past its `startdelay`, `ramp_time`, and `runtime` ([fio.job](../src/prism_bench/scenarios/docs/fio.job.md#what-it-does)). A wait inside one system call has no bound, such as the kernel lock wait of `coord.lock` under `fcntl` and `flock` ([coord.lock](../src/prism_bench/scenarios/docs/coord.lock.md#what-it-does)), or any call on a `hard` NFS mount whose server stops answering (nfs(5)). So give every job a time limit from outside. A `prism remote` campaign gives each job a wall limit from `limits.max_job_minutes` ([Limits](remote.md#limits)). For ranks that you start yourself, wrap the launcher in GNU `timeout`:

```bash
timeout --kill-after=60 3600 prism launch --ranks 8 -- prism run coord.lock --target /mnt/shared/prism --set lock_kind=flock
```

`timeout` puts itself and the command in a process group of their own and at the limit sends SIGTERM to the whole group, then SIGKILL `--kill-after` seconds later (timeout(1)). `prism launch` keeps its ranks in its process group, so both signals reach every rank. On SIGTERM a rank stops as [What a stopped run leaves](#what-a-stopped-run-leaves) says and exits 143. The rank writes no record, so only a record written before teardown remains. `prism launch` itself sends its ranks SIGTERM, then SIGKILL 10 s later to any rank still live. On Linux each rank also gets SIGTERM when its `prism launch` dies (prctl(2), `PR_SET_PDEATHSIG`), so SIGKILL to the launcher alone ends the ranks too, and a `prism run` rank stops as above. When the launcher started with SIGTERM ignored, its ranks inherit the ignore, so they get SIGKILL instead. No SIGKILL follows that SIGTERM, because no launcher is left to send it. So a rank that handles SIGTERM without exiting keeps running, such as one blocked in native code that does not return on a signal. The signal reaches only the ranks, so a process that a rank started ends only if the rank's release step stops it. Off Linux, as on macOS, the ranks of a dead launcher keep running. So the death signal does not replace the outside limit. Keep the scheduler's limit or `timeout` on the whole process group, or send the stop to the group yourself, as `kill -KILL -- -<pgid>` does. Under `mpirun` or `ssh`, put `timeout` in front of each rank's `prism run`, or use a time limit that `mpirun` itself enforces.

### What SIGKILL cannot end

A process stays live after SIGKILL while it is in a wait that is neither interruptible nor killable (inferred from `signal_pending_state` in include/linux/sched/signal.h). On a `hard` NFS mount whose server stopped answering, fsync(2) waits for writeback in such a wait, and so can the close of a file that the process wrote (inferred from `nfs_file_fsync`, `nfs_file_flush`, and `folio_wait_writeback` in Linux 6.16, not measured). A SIGKILLed process makes that close as it exits (inferred from `exit_files` in Linux 6.16), so a process whose writes to such a mount still await writeback can stay live after SIGKILL until the server answers. `prism launch` names a rank still live 10 s after its SIGKILL as `prism launch: rank=<i> pid=<pid> still live 10 s after SIGKILL` and exits without it.

## Keep the hosts to yourself

`timing_quality` checks how closely the ranks started each phase, but it cannot see another tenant. Keep the hosts and the filesystem free of other jobs during the run, or the numbers measure the other jobs too.
