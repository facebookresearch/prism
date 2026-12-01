# agent.tools: Coding agents running real tool processes in their own clones

Experimental: the params, metrics, and record fields of `agent.tools` may change in a later release. Every agent clones one seeded repository at the same moment (startup), then repeats think gaps and turns of real tool processes (sed, cat, grep, find, ls, python3, git) run through /bin/sh in its own clone (steady), with optional single-class herds, a spawn control and a timed `rm -rf`; verify replays every call's output and checks every file of each clone.

The [benchmark page](../../src/prism_bench/scenarios/docs/agent.tools.md) is the reference for running this benchmark.

## What it measures

How long the tool calls of coding agents take on a filesystem when each call is a real program that starts, loads its tool, and reads files of the agent's checkout. The steady turn p50 and p99 are the main numbers, and `prism report` and the graphs page read the benchmark by the turn's difference from a node-local control. The startup clone herd and the optional single-class herds show the cost of one clone or one tool class with every agent calling at once.

**One op:** Phase-dependent: one agent's workspace start (startup), one tool turn of one agent (steady), one call of one class (op-<class>), one start and reap of a child that runs true (spawn), or one agent's workspace removal (cleanup).

- Defaults: 1 agent per rank, iterations=20000, duration_s=300, mix=bash-only@1, think_profile=public-openhands@1, think_scale=0.1, tree_profile=repo-medium@1, edit_mode=inplace, no herds, no spawn control, cleanup=false, seed=0, harness=none.
- repo-medium@1 is a seeded tree of 2,097 files and 34,775,179 bytes in 257 directories under its root: importable Python modules, unittest modules, text files and a `.gitignore`. Rank 0 builds it and commits it into one bare repository, repacked into one pack, under the run directory on the target.
- Each agent's call classes come from the mix in seeded order: every block of 100 calls of bash-only@1 holds, by the profile's shares (computed), 35 view, 21 test, 13 search, 8 run, 8 edit, 5 find, 5 other, 4 list and 1 git. A view is `sed -n a,a+39p`, `head -n 40` or `cat` of a Python or text file; a search is `grep -rn --include=*.py` for a token, one in five for a token planted nowhere, which must exit 1; a find is `find . -name <module>.py`; a list is `ls -la` of a directory with no Python file; a run imports a module with `python3 -c`; a test is `python3 -m unittest -q`; an edit rewrites one line of a module with a `python3 -I` child through O_TRUNC (edit_mode=inplace) or `sed -i`; git is `git status --porcelain` or `git diff --numstat`; other is `cd <dir> && pwd`.
- Setup plans every call and think gap of each agent before the first phase: call classes and arguments from `<seed>:<agent>` and `<seed>:<agent>:args`, and each gap from the think profile at a stratified draw, times think_scale, so every 100 turns take one gap from each percentile of the profile. No planning falls inside a timed window.
- Each call runs as `/bin/sh -c '<command>'` in the agent's workspace with a hermetic environment: its own HOME, `agent<g>/home`, which no step makes, LC_ALL=C, TZ=UTC, a fixed PYTHONHASHSEED, and no global or system git config.
- Cross-field rules reject inconsistent params at validation (exit 2): the harness params need harness=home, harness=home needs a part, herd_gap_ms and herd_ops need herds, and herd_warmup needs herd_classes. A tree with nothing to call for a class the mix draws or herd_classes names also fails with `validation`.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Coding agents running real tool processes in their own clones](figures/map/agent.tools.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Coding agents running real tool processes in their own clones](figures/story/agent.tools.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Coding agents running real tool processes in their own clones](figures/seq/agent.tools.svg)

## Runs on

**CPU.** CPU only. Each agent is a Python process that starts tool processes (sh, git, python3, grep, sed, find, cat, head, ls) and waits for them. There is no GPU or torch code path.

- `requires` is {git}, and setup checks every tool of TOOLS (/bin/sh, git, python3, grep, sed, find, cat, head, ls, true, rm) on every rank before any rank writes a file; a rank that lacks one fails every rank with `missing_dependency` (exit 3).
- agents_per_rank above 1 forks one process per agent at the end of setup; with 1 the agent runs in the rank's own process.
- --target must be one directory that every rank sees, since every agent clones the one repository rank 0 built; a rank that does not see it fails setup with `context_conflict` (exit 2).

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup` | untimed | Untimed. Every rank checks its tools and expands home_target, and one gather fails every rank before any rank writes a file when a rank lacks a tool or cannot expand home_target; rank 0 builds the repository of tree_profile, commits it to the bare repo `hub.git`, and reads each file of `hub.git` back for its size and blake2b, which every rank keeps, and a storage error there fails setup on every rank with `io_error`; every rank checks that it sees the repo, makes each agent's directory `agent<g>`, but not its HOME `agent<g>/home`, and plans each agent's calls and think gaps. With harness=home it also makes the harness homes. With more than 1 agent per rank it forks the agents. |  |
| 2 | `prepare (runner, before each phase)` | untimed | Untimed. Every phase uses cache=as-is. For startup the measuring rank on each node walks hub.git and the empty agent directories of that node. For steady, op-<class>, and cleanup it walks the node's populated agent directories, so the workspace walk grows with agents per node times repository files. With harness=home it also walks the agent harness directories for steady, on home_target when set. The measuring rank stats the files it finds in the walk. For steady, the ranks on each node split the named session files and each rank stats its share. The measuring rank samples up to 4,096 files for residency. Calls that wait on the storage can use up to 32 threads. Spawn has no paths to prepare and reports 0 sampled files and 0.0 residency. Then a barrier, counter reads, and an agreement collective. Startup and the herd phases set aligned_start, so every rank waits for one shared release instant before it reads t0; steady and cleanup start as the agreement reaches each rank. |  |
| 3 | `startup` | timed | Every agent first waits, outside every span, until the shared start time 2 ms + 20 us x agents_per_rank after t0. One op span per agent: `git clone --quiet --no-hardlinks` of hub.git into `agent<g>/ws`, a child timed from the creation of its output pipes until it has exited and its pipes have closed. The op's bytes are the tree's payload bytes, 34,775,179 at the default tree. | Building the repository is in setup. The raw doc (go misses, burst ends, op latencies) is built after t1. After a clone that fails, its agent rereads after t1 each file of hub.git that setup read and judges it against setup's digest. |
| 4 | `steady` | timed | Per agent: before each turn read the clock, compute due = now + the planned think gap, and stop if due falls at or after the stonewall; sleep the gap outside any span. One op span per turn: at the default harness=none the turn is one child `/bin/sh -c '<command>'` in the workspace, timed from the creation of its output pipes until it has exited and its pipes have closed. Its bytes are 0. With harness=home the span holds the call, killed and reaped inside it, and the harness parts. After the span the agent hashes the call's normalized output into 16 bytes. | Think gaps, output hashing, and the child's kill and reap at harness=none sit inside the window but outside the span. The raw doc is built after t1. |
| 5 | `op-<class> herds and spawn (only with herd_classes or spawn_control)` | timed | One phase per class of herd_classes, in the order view, search, find, list, run, test, git, edit, then `spawn` with spawn_control. Every agent runs herd_ops calls without think gaps, the same calls in every workspace; call i is due at the shared start time plus i x herd_gap_ms, and at gap 0 only call 0 waits. One op span per call: one `/bin/sh -c` child of that class, or in spawn a child that runs `true` without a shell. With herd_warmup the rank runs the phase's calls herd_warmup times in each workspace, one at a time and untimed, after every node has read the closing counters of the phase before it, in the stage `deferred`. | The waits for due times sit outside every span but inside the window, so the phase's rates count them. |
| 6 | `cleanup (only if cleanup=true)` | timed | One op span per agent: one child `rm -rf` of its workspace. An exit of 1 is counted, not raised, only when rm printed at least one line and each says, in the words of GNU coreutils, uutils coreutils, or BusyBox, that a path is busy or a directory is not empty, however rm quotes the path; an exit 1 with no line, any other line or exit, a signal, or held output is `scenario_error` (exit 4). After t1 the rank counts the entries left in its agents' workspaces. | The workspaces were verified after t1 of the phase before the cleanup. |
| 7 | `verify` | untimed | Untimed. Each agent's steady calls, then each herd phase's calls, are replayed from the seed and the agent's edits and each output digest is compared; then each tracked file of the workspace is read and hashed against the replay, its `.git/HEAD` and its copy of each file that setup read under hub.git's `objects/` are judged against setup's digests of hub.git, and `git status --porcelain` must list exactly the planned edits. Under harness=home every session record, the state file and the turn database are checked; each hook's output and state read were judged after the span of its turn. A difference is `verify_mismatch` (exit 4). Without one, a storage error of a workspace file's read, or of the close after it, is `scenario_error` (exit 4). With more than 1 agent per rank each agent verifies in its own process; one that dies before it answers is `rank_lost`, unless another agent found a difference, which stays `verify_mismatch` with the death in its message. |  |
| 8 | `teardown` | untimed | Untimed. SIGKILL any live agent process, close the harness homes, close the limit watch, remove the harness homes, remove each agent's HOME if a child made it, and remove each agent's directory with its workspace; the runner removes the run directory with the repository. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `steady phases[].latency.p50_ns / p99_ns (dashboard headline as a difference from node-local)` | Nearest-rank percentile of every steady turn span pooled over all agents; exact up to 1,000,000 samples, log histogram above. | ns | Lower is better. One sample is one whole turn of mixed tool classes, never one class, so read it with the mix, think scale and tree named. Think gaps and output hashing are left out. Answers and side-by-side rows read the turn p50. The graphs page's scoreboard ranks the benchmark by `cost_p50_ns`: the shared cell's steady p50 median minus that of a node-local cell with the same params and agents per node, from `prism report`'s agent_cost table. A run with herd phases and no steady phase is read by the call p50 of its first herd class. |
| `startup phases[].latency.max_ns` | Max of the per-agent clone spans pooled across ranks. | ns | Lower is better. How long the clone herd took for the slowest agent. |
| `op-<class> and spawn phases[].latency` | Nearest-rank percentiles of every call span of the phase pooled over all agents. | ns | The time of one call of that one class with every agent of every rank calling together, so it reads as that tool's time on the storage. spawn gives the cost of starting and reaping one child with no tool work, which every call also pays. |
| `phases[].ops_per_s (turns/s, starts/s, calls/s, spawns/s, removals/s)` | sum(ops over ranks) * 1e9 / wall_ns, wall_ns = max over ranks of (t1 - t0). | ops/s | Counts the think gaps and the waits for due times in the denominator, so read the latency instead. `prism report` labels it by phase. |
| `phases[].child` | Per phase: the count of children, their exit codes, user and system CPU from wait4, and with one agent per rank the IO they did. | mixed | child.io counts every file a child reads, the interpreter and its standard library included. It is null with forked agents, whose children the rank's counters miss, and in steady under harness=home, where the counters hold the agent's own file IO. |
| `raw r<rank>-steady.json` | Per rank, after t1: agent_ops, class_calls, mix_planned, class_cpu, class_latency, class_span_ns, agent_think_ns, think_ns, cpu with each agent's children's run_delay_ns; under harness=home also turn_part_ns, hooks and mounts.home. | mixed | class_latency splits the turn latencies by tool class, which phases[].latency pools. class_calls is the mix as it ran, which a stonewall cuts at any point of the plan. |
| `raw r<rank>-startup.json, r<rank>-op-<class>.json, r<rank>-spawn.json` | go_miss_ns summary of how late each wait for a due time ended, burst_ns per due call the latest span end over the rank's agents minus the due time, and op_ns each agent's call latencies. | ns | A large go miss means the agents did not start the herd together. |

**Caveats**

- A turn's time holds starting the tool processes, which costs client CPU whatever the storage does. Compare a shared target with a node-local one at the same agents per node to see how much longer a turn takes on the shared target.
- Each agent reads its own clone, which its startup wrote from the same node, so many steady reads can come from the node's page cache (inferred). child.io also counts the reads of the tools and of the interpreter's standard library, wherever they live, so it is not the target's IO alone.

## Workloads it characterizes

- **Coding agents acting through shell tools in repository checkouts.** The benchmark page names this: viewing a file is sed or cat, searching is grep -rn, testing is python3 -m unittest, and each call starts a process and reads files of the checkout.
- **Sizing agents per node, shared storage against node-local disk.** `prism report` judges steady turns by the agent_scaling slowdown rule and pairs each shared cell with a node-local cell in agent_cost, whose answer line states the turn's difference from node-local.
- **Clone herds at the start of a swarm.** Startup has every agent of every rank clone the same repository at one shared start time.
- **Harness state beside the tools (harness=home).** Session transcripts appended per call, a state file rewritten by rename, hook processes, and a SQLite commit per turn, each timed inside the turn as a part.

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 8 ranks per node and agents_per_rank=1 (the default), so 256 agents. The rank count is a site choice (inferred).
- All other params at defaults: repo-medium@1, bash-only@1, think_scale=0.1 on public-openhands@1, duration_s=300, iterations=20000, no herds, no cleanup.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Agents | 32 nodes * 8 ranks * 1 | **256** |
| Startup ops and latency samples | one clone per agent | **256; max = the slowest clone** |
| Startup reported bytes | 256 * 34,775,179 | **8,902,445,824 B (about 8.3 GiB)** |
| Workspace files created by the clones | 256 * 2,097 | **536,832 tree files, plus each clone's .git** |
| Mean planned think gap | public-openhands@1 quantiles * 0.1, stratified over 100-turn blocks | **about 0.85 s mean, 0.54 s median (computed from the shipped profile)** |
| Steady turns per agent, at most | 300 s / 0.85 s | **about 353, far below the 20,000 cap, since every turn also takes its own time** |
| Steady turns in the job, at most | 256 * 353 | **about 90,400** |
| Processes started per 100 turns | 100 /bin/sh children; 37 of them start python3 (21 test + 8 run + 8 edit) | **100 shells, 37 Python interpreters** |

Startup is one 256-clone herd of one 33 MiB repository. In steady, think gaps dominate each agent's time at the defaults, so a turn's latency, not turns/s, says what the storage costs. Every turn starts at least one process, and about a third start a Python interpreter that imports from the clone, so client CPU and process start cost sit in every sample. These numbers are arithmetic from the defaults, not measurements.
