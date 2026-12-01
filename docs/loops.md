# RL fleets and research loops

This page maps the storage use of an RL training fleet and of a research loop of agents to PRISM benchmarks, so you can ask whether a filesystem serves each stage of the loop. Each stage runs as one standalone job. Run one job at a time on a storage system, as [scheduling.md](scheduling.md#run-one-benchmark-at-a-time-on-a-storage-system) asks, so no job measures two stages at once. PRISM never adds the time of one stage to another.

## Stages and the benchmarks that measure them

In an RL fleet, a training step writes new weights and tells the inference servers that a version is complete, and the servers load it. Rollout workers restore each environment's workspace from a shared base, run episodes, and dump trajectories. Eval workers load the model and read an eval set. Old step directories and finished environments are removed. In a research loop, agents fork workspaces from a base tree, log their work, post to shared boards, publish attempts that others read, and remove old ones.

| Loop | Stage | Benchmark | Plan |
| --- | --- | --- | --- |
| RL fleet | Image stage-in, sparse reads of one shared image | [`data.read`](../src/prism_bench/scenarios/docs/data.read.md) with `read_fraction` | [image-stage-in](../examples/plans/image-stage-in.yaml), [rl-fleet](../examples/plans/rl-fleet.yaml) |
| RL fleet | Reset wave, every environment restores its workspace | [`agent.session`](../src/prism_bench/scenarios/docs/agent.session.md) phase `startup` | [rl-fleet](../examples/plans/rl-fleet.yaml) |
| RL fleet | Rollout, steps with pauses between them | [`agent.session`](../src/prism_bench/scenarios/docs/agent.session.md) phase `steady` | [rl-fleet](../examples/plans/rl-fleet.yaml) |
| RL fleet | Trajectory dump, one whole file per step | [`data.write`](../src/prism_bench/scenarios/docs/data.write.md) | [rl-fleet](../examples/plans/rl-fleet.yaml) |
| RL fleet | Trajectory segments, sealed and read on another node | [`swarm.eventlog`](../src/prism_bench/scenarios/docs/swarm.eventlog.md) | [rl-fleet](../examples/plans/rl-fleet.yaml), [trajectory-store](../examples/plans/trajectory-store.yaml) |
| RL fleet | Version marker, readers poll for a new file | [`coord.visibility`](../src/prism_bench/scenarios/docs/coord.visibility.md) | [rl-fleet](../examples/plans/rl-fleet.yaml) |
| RL fleet | Weight load | [`checkpoint.torch_load`](../src/prism_bench/scenarios/docs/checkpoint.torch_load.md) | [rl-fleet](../examples/plans/rl-fleet.yaml) |
| RL fleet | Version pointer, readers follow a replaced file or tree | [`coord.replace`](../src/prism_bench/scenarios/docs/coord.replace.md) | [rl-fleet](../examples/plans/rl-fleet.yaml), [generation-broadcast](../examples/plans/generation-broadcast.yaml) |
| RL fleet | Eval set read by every worker | [`data.read`](../src/prism_bench/scenarios/docs/data.read.md) with `assign=all` | [eval-herd](../examples/plans/eval-herd.yaml) |
| RL fleet | Model load by every worker | [`checkpoint.dcp_load_full`](../src/prism_bench/scenarios/docs/checkpoint.dcp_load_full.md) | [eval-herd](../examples/plans/eval-herd.yaml) |
| Research loop | Agent steps in workspaces on shared storage | [`agent.session`](../src/prism_bench/scenarios/docs/agent.session.md) phase `steady` | [research-loop](../examples/plans/research-loop.yaml) |
| Research loop | Imports of a new environment, every job at once | [`workflow.python_import`](../src/prism_bench/scenarios/docs/workflow.python_import.md) with `env_profile` and `herd` | [research-loop](../examples/plans/research-loop.yaml) |
| Research loop | Fork from a base tree | [`workflow.copy_tree`](../src/prism_bench/scenarios/docs/workflow.copy_tree.md), [`workflow.git_clone`](../src/prism_bench/scenarios/docs/workflow.git_clone.md) | [fork-cost-scaling](../examples/plans/fork-cost-scaling.yaml), [research-loop](../examples/plans/research-loop.yaml) |
| Research loop | Shared log of records | [`coord.append`](../src/prism_bench/scenarios/docs/coord.append.md), [`swarm.eventlog`](../src/prism_bench/scenarios/docs/swarm.eventlog.md) | [research-loop](../examples/plans/research-loop.yaml) |
| Research loop | Boards that other agents poll | [`swarm.board`](../src/prism_bench/scenarios/docs/swarm.board.md) | [board-consistency](../examples/plans/board-consistency.yaml), [research-loop](../examples/plans/research-loop.yaml) |
| Research loop | Publish, evaluate, and remove attempts | [`swarm.publish`](../src/prism_bench/scenarios/docs/swarm.publish.md) | [research-loop](../examples/plans/research-loop.yaml), [mass-cleanup](../examples/plans/mass-cleanup.yaml) |
| Research loop | Worktree fork and removal | [`swarm.checkout`](../src/prism_bench/scenarios/docs/swarm.checkout.md) | [mass-cleanup](../examples/plans/mass-cleanup.yaml) |
| Both | Mass cleanup of big directories | [`metadata.delete`](../src/prism_bench/scenarios/docs/metadata.delete.md) | [mass-cleanup](../examples/plans/mass-cleanup.yaml) |

Each benchmark page says what one op is and which metric to read first. A stage with no plan runs as a job of your own plan ([qualification.md](qualification.md)).

## The stages of an RL fleet

[rl-fleet.yaml](../examples/plans/rl-fleet.yaml) runs seven stages of an RL fleet, each as its own job, on a site of one rank per node with every CPU, so the ranks of a job are nodes and `agents_per_rank` is the agents on a node.

- `reset` restores the workspace of 16, 64, or 128 environments on one node at once, by copying a 1,000-file base tree from the filesystem under test to node-local disk, for 3 episodes. Each environment keeps its edits on node-local disk too, so only the base tree and the notes are on the filesystem. `reset-local` runs the same cells with every file on node-local disk. Read `phases[].wall_ns` of `startup-0`, `startup-1`, and `startup-2`, the time until every workspace of the wave is ready, and `latency.p90_ns` and `latency.max_ns`. One op is one environment's start, so only the 128-environment cells reach the 100 ops of a p99.
- `rollout` runs 64 agents on one node for 300 s, each pausing between steps for a gap drawn from `public-openhands@1` at a tenth of its length ([agent-profiles.md](agent-profiles.md)). Read `latency.p99_ns` of `steady`.
- `trajectory-dump` writes 200 files per node into one directory, each whole and closed without fsync, at 256 KiB and 4 MiB, from 1 and 4 nodes. Read `latency.p99_ns` of `write-262144` and `write-4194304`.
- `trajectory-segments` has each of 2 nodes append 100 records a second to an open segment, sealed every 60 s, while a consumer on each of 2 other nodes rereads the manifests every 60 s and reads each sealed segment, for 900 s. It is the `trajectory-store` cell of [trajectory-store.yaml](../examples/plans/trajectory-store.yaml) that polls by reopen, on 4 nodes. Read `semantics[]` first, then `latency.p99_ns` of `append` and the seal-to-consume delays of `phases[].hazards.segments` ([`swarm.eventlog`](../src/prism_bench/scenarios/docs/swarm.eventlog.md)).
- A trainer hands new weights to the inference servers in three steps, and the plan times each alone. `weight-load` has every node load the same checkpoint file, of 256 MiB or 16 GiB. `marker` has a rank on another node poll for a new file, as a server waits for a file that marks a version complete, by opening its name and by listing its directory. `marker-herd-stat` and `marker-herd-scandir` have 8 processes on each of 3 other nodes poll for each marker once a second, by `stat` until a 300 s stonewall and by listing for a fixed 300 rounds, as many servers wait for one marker. `weight-pointer` has readers on 3 other nodes follow a renamed pointer to each new version of a tree, as a server follows a file that names the latest version. Read its `semantics[]` first: a torn, missing, or older version fails the run where the mount promises `atomic_replace`.
- `stage-in` has 4 nodes read 13 percent of one shared image at once, the cell of [image-stage-in.yaml](../examples/plans/image-stage-in.yaml) at that fraction and rank count, so one run serves both plans ([Image stage-in](#image-stage-in)).

On an NFS mount, an open of a new name can fail until the directory's cached attributes time out, 30 to 60 s by default, while a listing can show the name at another time ([`coord.visibility`](../src/prism_bench/scenarios/docs/coord.visibility.md)). A `marker` repeat of 300 s then holds few ops, so read `latency.p50_ns` and `latency.max_ns` by `poll`. A `weight-load` repeat holds 3 loads per node, so read `latency.p50_ns` and `latency.max_ns` there too.

## Eval herds

[eval-herd.yaml](../examples/plans/eval-herd.yaml) has 8, 64, or 256 eval workers, one per rank and 8 per node, read one eval set and load one model at once from cold caches.

- `evalset-8`, `evalset-64`, and `evalset-256` have every worker read the whole eval set, 512 files of 4 MiB, once. Under `assign=all` a rank reads `files_per_rank` files of every rank, so each job sets `files_per_rank` to 512 divided by its ranks. Read `latency.p99_ns` and `wall_ns` of `read-4194304`. The 8 ranks of a node read through one page cache, so a file that another rank of the node has read can come from memory ([`data.read`](../src/prism_bench/scenarios/docs/data.read.md)).
- `model-load` and `model-load-256` have every worker load a whole 2 GiB model on the CPU, 3 times, each time from a cold checkpoint of its own. A repeat holds 3 loads per rank, 24 at 8 ranks, too few for a p99, so read `latency.max_ns` there, and `latency.p99_ns` at 64 and 256 ranks.
- `evalset-256` and `model-load-256` span 32 nodes, and a comment above each says it waits for the storage owner's agreement to that load.

## Image stage-in

[image-stage-in.yaml](../examples/plans/image-stage-in.yaml) has 1, 4, or 16 nodes, one rank each with every CPU, start at one instant and read part of one shared 4 GiB image from a cold cache, in random 1 MiB ranges, as a sandbox start reads an image that it fetches as it goes. `read_fraction` 0.064 is the share of the pulled data that a container read during its start in one study ([`data.read`](../src/prism_bench/scenarios/docs/data.read.md)), 0.13 is a second point chosen at about twice that, to show whether the time falls with the fraction, and 1.0 reads the whole image as a control.

- Each rank reads the image in one op, so a repeat holds 1, 4, or 16 ops. Read `phases[].latency.max_ns` and `phases[].wall_ns` of `read-4294967296`. A 1-node cell has no p50.
- A time that does not fall with `read_fraction` means the client read more of the image than its ranges, such as by readahead, or that the open and close cost more than the ranges.
- `dataset_dir` keeps the image between jobs and repeats, so setup writes it once. Remove `prism-stage-in-4g` from the target after the campaign. Verify reads the whole image on every rank after the timed read, untimed.
- The 4-node cells make the plan a dense campaign by the rule of [Before a dense campaign on shared storage](scheduling.md#before-a-dense-campaign-on-shared-storage), so ask the storage owner before you run any stage of it. `stage-in-herd` spans 16 nodes, and a comment above it says it waits for the owner's agreement to that load.

## Generations behind a pointer

[generation-broadcast.yaml](../examples/plans/generation-broadcast.yaml) has one writer publish each new version as a directory of 16 files and repoint a pointer file to it by rename, every 10 s for 10 versions, while readers on other nodes follow the pointer every second and read each version whole. A version is 64 MiB or 1 GiB, and the writer keeps 2 old versions and removes each older one. Its site runs 4 ranks per node, so at 8 ranks the 4 readers of the second node judge the writer, and at 32 ranks 28 readers on 7 nodes. Each reader holds one version in memory, 4 GiB per node at the larger size. `pointer-local` runs the same versions on node-local disk.

Read `semantics[]` first: a torn, missing, or older version fails the run where the mount promises `atomic_replace` ([`coord.replace`](../src/prism_bench/scenarios/docs/coord.replace.md)). Then read `latency.p99_ns` of `replace`, one reader's read of a whole version.

## The planes of a research loop

[research-loop.yaml](../examples/plans/research-loop.yaml) states one requirement for each storage plane of a research loop as a plan criterion with a `plane` ([Plan fields](qualification.md#plan-fields)), each on a job of one cell, on a site of one rank per node with every CPU. The bars are an example loop's. Replace them with your loop's.

| Plane | Job | Requirement |
| --- | --- | --- |
| `workspace` | `workspace`, 64 agents on one node for 60 s | `steady` `latency.p99_ns` at most 1.5 times the same cell's on `local`, median over repeats |
| `environment` | `environment`, 50 imports of a new environment per rank on 2 nodes, each started on both nodes at once | `import` `latency.p99_ns` at most 2 s |
| `record` | `record`, 4 writer processes on each of 2 nodes, 20,000 records of 512 bytes per node | `append` `latency.p99_ns` at most 10 ms, and `hazards.append.lost` 0 |
| `record` | `transcript`, 4 transcripts on one node, each closed after every append and reread from another node every second, for 120 s | `append` `latency.p99_ns` at most 10 ms |
| `coordination` | `coordination`, a board updated 200 times and a reader on another node | `visibility` `latency.p99_ns` at most 1 s |
| `lifecycle` | `fork`, 5 copies per rank of a 10,000-file base on 2 nodes | `copy` `latency.max_ns` at most 60 s |
| `artifact` | `publication`, 8 attempts read by an evaluator on another node | `evaluate` `latency.max_ns` at most 10 s |

`prism report --plan` judges every criterion and gives one verdict, which passes only when every requirement holds: a failed criterion fails the loop, and a missing record or an undecidable criterion makes it inconclusive ([The verdict](qualification.md#the-verdict)). The criteria rows of `prism report --json`, `summary.json`, and `csv/criteria.csv` give each criterion's plane, and the [loop answer](dashboards.md#answers-in-the-text-report) of the text report and the evidence page lists the results by plane.

- No time is summed across planes. Each job runs alone on the storage system, so a loop that runs its planes at once may do worse than each plane did alone, and the plan does not measure that.
- The fork and publication jobs run 10 and 8 ops in a repeat, too few for a p99, so their criteria bound the largest op.
- The lost-append count is judged whatever a run's timing quality (`timing: any`), since start skew cannot change it. A mount that promises `append_atomic` fails a run that loses an append, and the verdict with it.
- The workspace criterion is inconclusive with reason `confounded clients: effective_cpus unknown` where the site hides the ranks' CPU allocation ([qualification.md](qualification.md#compare-two-filesystems)).

## Forks of a base tree

[fork-cost-scaling.yaml](../examples/plans/fork-cost-scaling.yaml) forks one base tree of 16 KiB files at 1,000, 10,000, and 100,000 files, from 1, 8, and 64 ranks at once. It forks by copy, hard link, `copy_file_range`, reflink, and git clone, and runs copy and hard link on node-local disk as a control. Its site runs 8 ranks per node, so 1 and 8 ranks share one client and 64 ranks run on 8 clients. Compare the fork time of one method and rank count across tree sizes to see how it grows with the tree, and across rank counts to see how it grows with the forks that run at once.

- The `copy_file_range` and reflink cells are their own jobs, `offload-*`. Where the target cannot reflink, or on an NFS mount whose server does not do the copy, a cell exits 3 with kind `missing_dependency` and its record is `skipped`, as the [`workflow.copy_tree`](../src/prism_bench/scenarios/docs/workflow.copy_tree.md) page says. A skipped record makes the verdict inconclusive with reason `run skipped` ([The verdict](qualification.md#the-verdict)), as `tests/integration/test_recipe_beds.py::test_fork_cost_scaling_on_ext4` shows for the reflink cells on ext4. Submit these jobs only where the target supports them.
- The 64-rank cells span 8 nodes, which makes the plan a dense campaign by the rule of [Before a dense campaign on shared storage](scheduling.md#before-a-dense-campaign-on-shared-storage), so ask the storage owner before you run any stage of it. The 64-rank forks of a 100,000-file base, `fork-100k-herd` and `git-100k-herd`, make 12.8 million files or hard links per job, and a comment above each says it also waits for the owner's agreement to that case.
- A hard-link fork shares data with its base, so an edit in place changes the base and every other fork. The plan measures its cost only.

## Mass cleanup of big directories

[mass-cleanup.yaml](../examples/plans/mass-cleanup.yaml) removes 200,000 empty files with `metadata.delete` from 8 and from 64 ranks at once, on a site of 8 ranks per node, so 8 ranks share one client and 64 ranks run on 8 clients. `layout=shared` keeps every file in one directory, and `layout=per_rank` gives each rank its own. Compare `phases[].ops_per_s` and `phases[].latency.p99_ns` of `delete` between the two layouts at one rank count. A gap between them is the cost of keeping all 200,000 entries in one directory that every rank updates, against 25,000 or 3,125 entries in each rank's own directory. Both the directory's size and the number of ranks that update it differ between the layouts, so the gap does not tell them apart. Verify fails the run when a deleted name is still there, so a record with status `ok` left none behind. Each `delete` phase runs 200,000 ops, so every cell holds a p99.

- `reap` publishes 8 attempts per publisher with `swarm.publish` on 2 nodes and removes each while an evaluator on the other node holds one of its files open. `worktree-remove` adds and removes 8 git worktrees per rank of one hub with `swarm.checkout`, 128 in all. Read `phases[].hazards.leftovers` of phases `reap` and `remove`: [`enotempty`](metrics.md#enotempty) counts the removals that met ENOTEMPTY or EBUSY, and [`fallbacks`](metrics.md#fallbacks) the worktrees that `git worktree remove` left and a second removal took away. A count above 0 is an outcome that the mount does not promise to prevent, so it never fails a run, but a plan criterion can bound it ([qualification.md](qualification.md#unpromised-hazards)).
- The 64-rank deletes span 8 nodes, which makes the plan a dense campaign by the rule of [Before a dense campaign on shared storage](scheduling.md#before-a-dense-campaign-on-shared-storage), so ask the storage owner before you run any stage of it, and submit the 64-rank jobs in a stage after the others.

## Percentiles need enough ops

A phase's p99 needs at least 100 ops over all its ranks in a repeat, its p90 10, and its p50 2, as [LatencySummary](metrics.md#latencysummary) defines them. Below that the record leaves the percentile null, and a criterion on it is inconclusive with reason `null metric` ([How a criterion is judged](qualification.md#how-a-criterion-is-judged)). Many loop stages run few ops per job, such as one fork of a large tree per rank or one model load per rank. A `fork-cost-scaling` phase runs its ranks times `events` forks, so only the 64-rank cells reach 100: 640 forks at 1,000 files, 320 at 10,000, and 128 in the 100,000-file herds. Every other cell holds a `phases[].latency.p50_ns` and the largest fork, `phases[].latency.max_ns`, but no p99, so read those there. A bound on the largest op holds at any op count and is stricter than the same bound on the p99. `prism plan validate` [warns](qualification.md#warnings) of a `latency.p99_ns` criterion on a cell below 100 ops.

## Tested scale is not capacity

Each answer holds at the scale its job ran, such as "64 forks at once of a 10,000-file base took at most X s". It says nothing about 1,000 forks at once. Only an agent capacity sweep, which `prism report` judges by its scaling rule, states a frontier, such as "between 16 and 32 agents/node" ([agent_scaling](summary.md#agent_scaling)).

## What these jobs leave out

- Two stages at once, such as a weight load during a reset wave.
- Loaders that map weight files into memory and read them in as they are touched.
- Readers that wait for file change notifications instead of polling.
- Crashed writers and the files they leave behind.
- Overlay filesystems over a shared lower layer, since PRISM never mounts a filesystem.

## Related

[plans.md](plans.md) lists every plan and the rules of plans that state a site shape. [scheduling.md](scheduling.md) says how to run one benchmark at a time on a storage system and how to stage a dense campaign. [posix-semantics.md](posix-semantics.md) lists the properties that the coordination benchmarks check.
