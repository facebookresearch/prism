# Plans and recipes

A plan asks one question about a filesystem and holds everything else fixed. `examples/plans/` holds two kinds. A reference plan answers an intent in `examples/intents/`, and `tests/agent_evals/` checks that an agent can write it from the intent. A recipe is a plan that no intent names: copy it, set its targets, and run it as it is. `examples/reference/posix-ml.yaml` is the fixed plan that sets every param, so that two sites can run it unchanged and compare two filesystems row by row. [run-rules.md](run-rules.md) says how a result of one is compared with another site's. [qualification.md](qualification.md) defines the plan fields.

## Catalog

`tests/unit/test_plan_catalog.py` checks that this table lists every plan in `examples/plans/` and `examples/reference/`, that each plan validates, that it expands to the jobs its row gives, the count that `prism plan validate` prints, and that the row of each intent's reference plan links the intent.

| Plan | Question | Jobs | Intent |
| --- | --- | --- | --- |
| [a2a-messaging](../examples/plans/a2a-messaging.yaml) | How long does each idiom of agent-to-agent messaging through files take to show a change on another client, by read pattern, poll cadence, and herd, beside a one-node control? | 83 | |
| [aa-noise](../examples/plans/aa-noise.yaml) | How far do two identical campaigns disagree on one system, so that later campaigns can be judged against that A/A band? | 23 | |
| [agent-home](../examples/plans/agent-home.yaml) | How long do the files that agent harnesses keep in their home take on the home mount at 1, 16, and 64 sessions per node: transcript appends with a live reader, commits to a shared and to a private write-ahead-log database, hook interpreter starts, and stats of missing names, each beside node-local disk? | 90 | |
| [agent-session-realism](../examples/plans/agent-session-realism.yaml) | How do think time between steps, directory walks, in-place edits, and the rank that builds a shared tree change an agent's steps, each beside a control without it, and what does a cleanup that counts its errors leave behind? | 36 | |
| [agent-tools-herds](../examples/plans/agent-tools-herds.yaml) | How long does one tool call of each class take when every agent on a node makes the same call at once, at 1 to 128 agents per node, beside the start of a bare child process, on shared storage and on node-local disk? | 24 | |
| [agent-swarm-1-64](../examples/plans/agent-swarm-1-64.yaml) | How long do 1 to 64 coding agents take to start their workspaces? | 18 | [agent-swarm-1-64](../examples/intents/agent-swarm-1-64.md) |
| [agents-per-node](../examples/plans/agents-per-node.yaml) | How many agents per node until closed-loop synthetic steps slow down, on shared storage and on node-local disk? | 48 | [agents-per-node](../examples/intents/agents-per-node.md) |
| [board-consistency](../examples/plans/board-consistency.yaml) | How soon do readers on another node see new posts on a message board, by reopen, stat poll, and kept-open descriptor, and new file names, by open and listing? | 30 | [board-consistency](../examples/intents/board-consistency.md) |
| [capacity-fleet](../examples/plans/capacity-fleet.yaml) | How do steps change from 1 to 16 nodes at 64 agents per node on shared storage, and from 1 to 1,024 agents on one node on shared storage and on node-local disk? | 48 | |
| [capacity-regime-map](../examples/plans/capacity-regime-map.yaml) | Does a step slow with the files on a node or with the agents on it, by files per agent and by hard-linked workspaces, on shared storage and on node-local disk? | 144 | |
| [capacity-revisit](../examples/plans/capacity-revisit.yaml) | How does the time of a stat change with the time since the last stat of the same file, at 1, 4, 16, and 64 s, on shared storage and on node-local disk? | 12 | |
| [capacity-tools](../examples/plans/capacity-tools.yaml) | How many agents per node until turns of real tool calls slow down, with no think time and at 0.1 times a public think time profile, and how much of a turn a harness home of transcripts, state, a database, and hooks takes, on shared storage and on node-local disk? | 114 | [capacity-tools](../examples/intents/capacity-tools.md) |
| [capacity-think](../examples/plans/capacity-think.yaml) | How many agents per node until steps slow down with think time between them, at 0, 0.1, and 1 times a public think time profile on shared storage and on node-local disk, and at fixed pauses of 1 to 30 s on shared storage? | 120 | |
| [checker-confirmation](../examples/plans/checker-confirmation.yaml) | Do the visibility, close-to-open, and in-place checkers judge a real client of a shared mount across two nodes? | 12 | |
| [ckpt-70b-256](../examples/plans/ckpt-70b-256.yaml) | Can a mount take 256-rank checkpoints of a 70B model? | 6 | [ckpt-70b-256](../examples/intents/ckpt-70b-256.md) |
| [consistency-matrix](../examples/plans/consistency-matrix.yaml) | How soon do readers on another node see new posts on a message board, also from a writer that never closes it or that copies each edit over it, and new file names, by read pattern, each beside a one-node control, and how do keyed state updates change when the keys share fewer directories? | 123 | |
| [dataset-read-cold](../examples/plans/dataset-read-cold.yaml) | Can a mount serve cold reads of 1 GiB dataset files at 64 ranks? | 3 | [dataset-read-cold](../examples/intents/dataset-read-cold.md) |
| [dir-scan-scaling](../examples/plans/dir-scan-scaling.yaml) | How does one directory scan grow with the entries in the directory, and an agent's workspace scan with its files? | 45 | |
| [direct-write-bw](../examples/plans/direct-write-bw.yaml) | Does a mount sustain a claimed O_DIRECT write rate at 64 ranks? | 3 | [direct-write-bw](../examples/intents/direct-write-bw.md) |
| [eval-herd](../examples/plans/eval-herd.yaml) | How long does each of 8, 64, or 256 eval workers take to read a whole eval set and to load a whole model, all starting from cold caches? | 18 | |
| [fork-cost-scaling](../examples/plans/fork-cost-scaling.yaml) | How long does one fork of a base tree take as the tree grows from 1,000 to 100,000 files and 1 to 64 ranks fork it at once, by copy, hard link, copy_file_range, reflink, and git clone? | 159 | |
| [fsspec-ab](../examples/plans/fsspec-ab.yaml) | How do native POSIX calls compare with fsspec for listing and stating a 5,000-file directory? | 6 | [fsspec-ab](../examples/intents/fsspec-ab.md) |
| [generation-broadcast](../examples/plans/generation-broadcast.yaml) | Do readers on other nodes always read a whole, current version when a writer publishes each version as a directory behind a renamed pointer, and how long does one refresh take? | 18 | |
| [git-clone](../examples/plans/git-clone.yaml) | How fast is a clone of a 10,000-file repository at 1, 8, and 64 ranks? | 9 | [git-clone](../examples/intents/git-clone.md) |
| [image-stage-in](../examples/plans/image-stage-in.yaml) | How long does each node take to read the part of one shared 4 GiB image that a sandbox start reads, in random 1 MiB ranges, when 1, 4, or 16 nodes start at once, against reading the whole image? | 27 | |
| [known-pathologies](../examples/plans/known-pathologies.yaml) | Does a mount lose appends from two clients, give ESTALE on a file another client renamed a new file over, make SQLite WAL commits wait on the server, or make a git status of a stale index reread every file from the server, each beside a control where the mechanism is absent? [pathologies.md](pathologies.md) says how to read its verdict. | 38 | |
| [local-smoke](../examples/plans/local-smoke.yaml) | Does one local mount create, write, and read back files at 1 and 4 ranks? | 18 | [local-smoke](../examples/intents/local-smoke.md) |
| [mass-cleanup](../examples/plans/mass-cleanup.yaml) | How fast do 8 and 64 ranks empty a directory of 200,000 entries, against the same entries in one directory per rank, and do removals of published attempts under readers, and of git worktrees from one hub, leave anything behind? | 18 | |
| [metadata-limits-1-64](../examples/plans/metadata-limits-1-64.yaml) | Where are a mount's small-file metadata limits from 1 to 64 ranks? | 72 | [metadata-limits-1-64](../examples/intents/metadata-limits-1-64.md) |
| [metadata-under-data-load](../examples/plans/metadata-under-data-load.yaml) | How slow does metadata get while data IO runs on the same mount? | 3 | [metadata-under-data-load](../examples/intents/metadata-under-data-load.md) |
| [noisy-neighbor-qos](../examples/plans/noisy-neighbor-qos.yaml) | Does a data job that saturates one target leave metadata on another target responsive? | 9 | [noisy-neighbor-qos](../examples/intents/noisy-neighbor-qos.md) |
| [posix-semantics](../examples/plans/posix-semantics.yaml) | Does a mount keep POSIX locking, rename, append, name visibility, and close-to-open across clients? | 69 | [posix-semantics](../examples/intents/posix-semantics.md) |
| [protocol-ab](../examples/plans/protocol-ab.yaml) | How does NFS v4.2 compare with v3 on one filer for metadata, data, and checkpoint IO? | 60 | [protocol-ab](../examples/intents/protocol-ab.md) |
| [python-import](../examples/plans/python-import.yaml) | How long does importing torch from a shared venv take at 1, 8, and 64 ranks? | 9 | [python-import](../examples/intents/python-import.md) |
| [rename-race](../examples/plans/rename-race.yaml) | Do readers find a file missing, torn, or older while another client renames a new version over it, by stat, open, and read lookup, with the file held open on the writer's or the readers' client, and with the roles of the two nodes swapped? | 51 | |
| [research-loop](../examples/plans/research-loop.yaml) | Does each storage plane of a research loop meet its own requirement when measured alone: agent steps, imports of a new environment, shared-log and transcript appends, board posts, forks of a base tree, and reads of published attempts? | 24 | [research-loop](../examples/intents/research-loop.md) |
| [rl-fleet](../examples/plans/rl-fleet.yaml) | How long does each stage of an RL fleet take alone: environment resets from a shared base, rollout steps, trajectory dumps and sealed trajectory segments, a weight marker polled by one node or by many, weight loads, readers following a weight pointer, and an image stage-in? | 60 | |
| [small-file-dataset](../examples/plans/small-file-dataset.yaml) | Can a mount serve a dataset of 64 KiB files read cold by 64 ranks? | 3 | [small-file-dataset](../examples/intents/small-file-dataset.md) |
| [tar-staging](../examples/plans/tar-staging.yaml) | How fast are packing and extracting a 10,000-file, 1 GiB source tree? | 12 | [tar-staging](../examples/intents/tar-staging.md) |
| [torch-save-rank0](../examples/plans/torch-save-rank0.yaml) | How fast does rank 0 save a 10 GiB `torch.save` checkpoint on 8 ranks? | 3 | [torch-save-rank0](../examples/intents/torch-save-rank0.md) |
| [trajectory-store](../examples/plans/trajectory-store.yaml) | How fast do single writers append records and seal them into segments, and how soon do consumers on another node read each sealed segment, by writer style, flush policy, poll interval, and segment size, with compaction, a live transcript reader, and node-local pairs? | 70 | |
| [posix-ml](../examples/reference/posix-ml.yaml) | How do POSIX filesystems compare on the metadata, data, workflow, and coordination patterns of AI research workloads? | 114 | |

## Site shape

A plan names rank counts, never node counts. A site profile's `launch.ranks_per_node` turns a job's ranks into nodes, and one campaign uses one site profile, so the jobs of one plan must all fit one value of it. A plan that states its site shape starts with three comment lines:

```yaml
# site: launch.ranks_per_node=1, every CPU to the rank
# scenarios: agent.session
# node-hours per system: at most 8.75 at limits.max_job_minutes=10, limits.kill_grace_s=30
```

The first line gives the `launch.ranks_per_node` of the site the plan needs, followed by `, every CPU to the rank` when each rank must own every CPU of its node. Every job of the plan validates with `prism plan validate --site` on such a site. The second line lists the scenarios of the plan's jobs, sorted. The third gives the node-hour bound that `prism remote submit` checks for one campaign of the plan on one storage system, its canaries included. The bound holds for the node time only when SIGKILL ends each run ([remote.md](remote.md#budget)). The bound is computed at the `limits.max_job_minutes` and `limits.kill_grace_s` the line names, and rounded up to 0.01. Those limits are the plan author's choice of a time in which each job can end, not a measured time. With them, pass that bound or more as `--max-node-hours`. Other limits change the bound, and submit prints the bound it refuses. `a2a-messaging`, `aa-noise`, `agent-home`, `agent-session-realism`, `agent-tools-herds`, `agents-per-node`, `board-consistency`, `capacity-fleet`, `capacity-regime-map`, `capacity-revisit`, `capacity-think`, `capacity-tools`, `checker-confirmation`, `consistency-matrix`, `eval-herd`, `fork-cost-scaling`, `generation-broadcast`, `image-stage-in`, `known-pathologies`, `mass-cleanup`, `posix-semantics`, `rename-race`, `research-loop`, `rl-fleet`, and `trajectory-store` state their shape, and `tests/unit/test_plan_catalog.py` requires it of every other plan added to `examples/plans/` and checks each bound. The targets of such a plan are the placeholders `/mnt/shared/prism`, for the filesystem under test, and `/tmp/prism-local`, for node-local disk. Set them to your paths, or map them in a site profile's `mounts`.

## Agent capacity sweeps

An `agent.session` or `agent.tools` job whose matrix gives `agents_per_rank`, or `ranks`, two or more values is a capacity sweep. In a plan that states its site shape, `tests/unit/test_plan_catalog.py` holds each sweep to these rules, so that its levels run the same work for the same time, and the same cells run on node-local disk, where `prism report` without `--plan` shows each level of the two targets side by side:

- It sets each param of its scenario in `CAPACITY_PINNED` of that test, in the plan's `defaults`, the job's `params`, or its `matrix`. For `agent.session` these are `num_files`, `total_bytes`, `start_method`, `share`, `search`, `search_files`, `edit_files`, `note_size`, `peer_reads`, `think_ms`, `keep`, `iterations`, and `duration_s`. For `agent.tools` they are `mix`, `think_profile`, `think_scale`, `tree_profile`, `edit_mode`, `iterations`, and `duration_s`.
- Its matrix gives no values for `duration_s` or `iterations`, so every level runs for the same time under the same step cap.
- A sweep on a target other than `local` has a twin job on `local` that runs each of its cells on one node at the same ranks with the same params, role targets aside, so the same density is measured on node-local disk. A cell on two or more nodes needs no twin, because a job on `local` runs on one node. `agent.session` and `agent.tools` build their source tree or repository on one rank's node, which the other nodes do not see on node-local disk, so a job on `local` across nodes fails setup with exit 2 and kind `context_conflict`.

In every plan, a job named `<x>-local` runs on target `local` and runs each one-node cell of job `<x>`, role targets aside, and `tests/unit/test_plan_catalog.py` checks it. Every `agent.session` and `agent.tools` job of such a plan on `local` runs each cell on one node. Every `agent.session` and `agent.tools` job of such a plan, sweep or not, runs at most 128 agents per node in each cell, which is `agents_per_rank` times the ranks on each node of the site shape, unless it sits under a `# gated:` comment or is the `-local` twin of a job that does, as the `dense` and `dense-local` jobs of `capacity-fleet`, which run up to 1,024. Each `agent.session` job leaves the role targets `workspace_target`, `memory_target`, and `scratch_target` unset, so all of an agent's files are on the job's target, or sets them as one of these placement presets does:

| Preset | Role targets | The pattern |
| --- | --- | --- |
| `sandboxed` | `workspace_target: ${PRISM_LOCAL}/ws` | a container's workspace on node-local disk, its notes on the job's target |
| `rl-rollout` | `workspace_target: ${PRISM_LOCAL}/ws`, `scratch_target: ${PRISM_LOCAL}/scratch` | an RL environment that restores its workspace from a base tree on the job's target and keeps its edits on node-local disk |

`PRISM_LOCAL` names a directory on node-local disk of every node, which holds the directories `ws` and `scratch`. Set it in the site profile's `env` ([site-profiles.md](site-profiles.md)), or export it on one host. A rank without the variable fails setup with kind `validation`, and one without either directory with kind `usage`. The variable, not a path, sits in the job's params, so the job ids are the same on every site.

## Add a bar to a capacity plan

`examples/plans/agents-per-node.yaml` has no criteria. To require a bound on the difference from node-local at each density, copy it, delete its `node-local` job, and add a criterion with `baseline_target: local` and `compare: difference`, with a bar of your own:

```yaml
criteria:
  - {job: node, phase: steady, metric: latency.p50_ns, op: "<=", value: 25, unit: ms,
     aggregate: median, baseline_target: local, compare: difference,
     vary: ["*", clients], plane: workspace}
```

The criterion runs each cell of `node` on `local` as its baseline, so the `node-local` job would run the same cells again, and `prism plan validate` rejects a job whose cell equals another job's baseline cell. The copy expands to the same job ids as the plan it came from, so `prism report --plan` judges the records of either. A cell passes when its median steady p50 on `fs` is at most 25 ms above the one on `local`. `"*"` in `vary` accepts the mount differences of the two filesystems, and `clients` accepts that the scheduler runs the two sides on different nodes. An `agent.session` side whose CPU allocation is unknown still makes its cell `inconclusive` ([qualification.md](qualification.md#compare-two-filesystems)).

## Run a plan safely

Run one plan at a time on a storage system, as [scheduling.md](scheduling.md#run-one-benchmark-at-a-time-on-a-storage-system) explains. The cells of a capacity sweep with the most agents per node put the most load on the storage system. On shared storage, submit them in a stage of their own, as [Before a dense campaign on shared storage](scheduling.md#before-a-dense-campaign-on-shared-storage) explains. A job that waits for the storage owner's consent, such as `fork-100k-herd` in `fork-cost-scaling`, has a comment above it that starts `# gated: run only` and says what it waits for. The comment sits directly over the job's `- name:` line, and `tests/unit/test_plan_catalog.py` holds every plan to that. Leave its job ids out of every stage until the owner agrees. `prism report` states a frontier only at a proved CPU allocation, whatever the agents' CPU wait ([agent_scaling](summary.md#agent_scaling)). To state one, give the site a `cpu_policy` collector whose readings state since when the limits held, and pass `--site` to `prism report` ([CPU policy](remote.md#cpu-policy)).
