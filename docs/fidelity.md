# Fidelity of agent.tools

## What fidelity means here

`agent.tools` runs real tool programs, such as sed, grep, git, and python3, on a seeded repository, and its numbers claim to be what those programs cost a coding agent on the filesystem under test. Two checks test that claim against programs that share no timing code with PRISM. V1 times the command lines of each tool class with hyperfine, and herds of them with `xargs -P`. V2 runs the same planned turns, think gaps included, through mini-swe-agent, an open-source agent harness, with a scripted model in place of a language model, so the harness runs exactly the commands that `agent.tools` plans. V2 has [not yet run](#v2-the-whole-workload-against-an-open-agent-harness) against the real harness or on NFS. In both, PRISM and the other program run one after the other on the same target, never at once.

Both checks take their command lines from PRISM's own plan, and V2 checks the harness's output against PRISM's own replay of the repository. So neither can see a plan that calls the wrong files, or a mistake that PRISM and the other program share, such as both reading files from the page cache.

## V1: each tool class against hyperfine

V1 is the 16 `agent.tools` cases of the cross-check kit, `tools/xcheck/kit.py`, which [crosscheck.md](crosscheck.md) lists and explains.

- `agent.tools/<class>-warm`, for `view`, `search`, `find`, `list`, `run`, `test`, `git`, and `edit`, compares the median time of one call of one agent, less the median start of `true`, with hyperfine's median time of the same command lines through `/bin/sh -c` in a fresh clone of the same repository, less its median run of `true`.
- `agent.tools/<class>-herd16` and `-herd64`, for `view`, `search`, `test`, and `git`, compare the median, over 3 planned command lines, of the time from the release of 16 or 64 agents to the end of the last agent's call with the same time of `tools/xcheck/herd.sh`, which releases as many copies of each command line at once through `xargs -P`, each in its own clone.

Each case runs 12 rounds and judges the 12 ratios by the kit's rule ([The method](crosscheck.md#the-method)). Its `--control` runs each command line twice on the tool's side and must end `out_of_band`, and `--aa` runs the tool on both sides and must end `pass` or `below_floor`.

## V2: the whole workload against an open agent harness

V2 has not yet run against the real harness or on NFS. The driver has run only with a stand-in harness on node-local test beds, so no `prism.fidelity/v1` document from mini-swe-agent exists, and the op-mix row and the negative control, which need an NFS target, have never run. `tests/integration/test_replay_msa.py` runs `replay_msa.py` under mini-swe-agent only when `PRISM_TEST_HARNESS_PYTHON` names the harness venv's python, which CI does not set. Those tests passed once, by hand, under a harness unpacked from the pinned wheels without pip, so the pip step of `tools/fidelity/setup_harness.sh` has not run either. The rest of this section describes what the driver does, not results it has given.

`tools/agent_fidelity.py run` compares `agent.tools` with mini-swe-agent at one count of agents per node, `--agents`, for `--duration-s` steady seconds (default 30) per run. It runs 12 rounds. Each round runs both sides on the target, then on the `--local` directory when one is given, PRISM first in even rounds and the harness first in odd ones, as the rounds of `prism selfcheck` alternate.

- PRISM's side is `prism run agent.tools` with `agents_per_rank` and `duration_s` from those flags and every `--set K=V` param, otherwise at its defaults. The run must come from the same PRISM tree as the driver and run the same tools as the harness, or the driver exits 4. It also exits 4 when either side's `tools_digest` is unknown because a tool it found could not be identified, naming each tool's error, for the harness's side before any run starts.
- The harness's side first clones one fresh workspace per agent from a repository built as `agent.tools` builds its own, untimed. It plans each agent's turns as `agent.tools` does for the same params: each turn's think gap and call, up to and including the first turn whose summed think gaps reach `--duration-s`. It starts one `tools/fidelity/replay_msa.py` per agent and releases them all at once. Each replay feeds the harness's scripted model a `/sleep` of each think gap and then the turn's command, which the harness runs with `/bin/sh` in the agent's workspace. No turn starts at or after `--duration-s`.
- Each harness call must exit with the code its plan gives and print the output that PRISM's replay of the repository and the agent's edits gives. The first call that does not ends the run with exit 4, since the harness then did other work. Under `--control` the driver checks only the exit code.
- A turn holds one call, so both sides time calls: PRISM's `phases[].latency` of phase `steady`, and the harness's wall time of each command. The driver refuses `harness=home`, whose writes the replay does not make, and `iterations=0`.

The document holds these rows.

- **Call time**. Each round gives one ratio, PRISM's median call time over the harness's. The row passes when the median of the 12 ratios is within 0.9 to 1.1, inclusive, each edge within a relative 1e-9 (`crosscheck.band_verdict`), is `out_of_band` when the interval from the 3rd to the 10th smallest ratio lies wholly below 0.9 or wholly above 1.1, and is `inconclusive` otherwise. It is `too_few` when some round had fewer than 3 calls on a side.
- **Storage time per call**, with `--local`. Each side's median call time on the target, pooled over the rounds, less its median on the local directory, is the storage time of one call. The row's gap is the difference of the two storage times over the harness's. It reads `issue` when the gap is above 0.25 and the two storage times differ by more than 200 µs. It computes no gap when a side has fewer than 30 calls on either directory, or when the harness's storage time is not above 0.
- **Op mix**, on an NFS target. Each round compares the NFS calls of each op that PRISM's steady phase counted with those that the target's mount counted from the harness's release to its end. Their distance is the total variation distance: half the sum, over every op, of the difference of the op's shares of each side's calls, from 0 for the same mix to 1 for mixes with no op in common. The row passes when the median distance over the 12 rounds is at most 0.15. It is `inconclusive` when the harness's median distance from its own previous round, its A/A distance, is above 0.075, and `too_few` when a run sent fewer than 200 NFS calls. The mount counts every client call, so keep other work off the mount during a run.

The document's verdict is the worst of the call-time and op-mix rows. A call-time or op-mix row that reads `too_few` counts as `inconclusive`. The storage row never changes the verdict.

## The negative control

A compare run on an NFS target at `--agents 1` also runs `agent.session` at its defaults on the target, after the rounds, and compares the op mix of its steady phase with the harness's mix pooled over the rounds. `agent.session` does other work. Its step is a seeded loop of file lookups, whole-file reads, file rewrites by rename, and note appends, and at its defaults it starts no tool process. So the op-mix check must fail it, and the control reads `fails_as_expected` when the distance is above 0.15. When it reads `did_not_fail`, the op-mix check cannot tell workloads apart on that mount, and the document is at least `inconclusive`.

`--control` and `--aa` check the call-time rule itself. `--control` has the harness run each command twice, in two subshells, and must end `out_of_band`. `--aa` runs the harness in PRISM's place and must pass.

## Run it

V1 needs hyperfine, which `tools/xcheck/fetch_tools.sh DIR --only hyperfine` installs into a user directory. V2 needs mini-swe-agent, which `tools/fidelity/setup_harness.sh DIR` installs into a separate venv at DIR from the pinned, hashed wheels of `tools/fidelity/harness-requirements.txt`, from the package index or, on a node without network, from `--wheelhouse WH`. Put the venv and `TMPDIR` on node-local storage. `--not-on PATH` refuses a DIR on the mount of PATH, and the driver refuses a harness python or a `TMPDIR` on the target's mount. Run the driver with the python whose `prism` runs the same tree, such as after `pip install -e .`, or pass the command that does as `--prism`.

These commands run V1's warm cases and V2 with its controls on the test beds. Each V2 document with `--local` takes 48 runs, 12 rounds of 2 sides on 2 directories. Both bed directories are node-local, so here the storage row only shows that the tool works. Its numbers matter on a shared target.

```bash
sudo tools/testbeds.sh up /var/tmp/beds-$USER
tools/xcheck/fetch_tools.sh ~/xt --only hyperfine
tools/fidelity/setup_harness.sh /var/tmp/msa --not-on /var/tmp/beds-$USER/xfs
for c in view search find list run test git edit; do
  python tools/xcheck/kit.py run agent.tools/$c-warm --target /var/tmp/beds-$USER/xfs --out xcheck/xfs --tools-dir ~/xt
done
python tools/agent_fidelity.py run --target /var/tmp/beds-$USER/xfs --local /var/tmp/beds-$USER/ext4 \
  --agents 16 --harness-python /var/tmp/msa/bin/python --out fid
python tools/agent_fidelity.py run --target /var/tmp/beds-$USER/xfs --agents 16 \
  --harness-python /var/tmp/msa/bin/python --out fid --control
python tools/agent_fidelity.py run --target /var/tmp/beds-$USER/xfs --agents 16 \
  --harness-python /var/tmp/msa/bin/python --out fid --aa
python tools/agent_fidelity.py pr-text fid/*.json
sudo tools/testbeds.sh down /var/tmp/beds-$USER
```

On a cluster, run the driver on one node of an allocation, with the harness venv and the local directory on that node's own storage. On an NFS mount the document also holds the op mix, and at `--agents 1` the negative control:

```bash
mkdir -p /tmp/$USER/local /mnt/shared/$USER
tools/fidelity/setup_harness.sh /tmp/$USER/msa --not-on /mnt/shared
for n in 1 16; do
  python tools/agent_fidelity.py run --target /mnt/shared/$USER --local /tmp/$USER/local \
    --agents $n --harness-python /tmp/$USER/msa/bin/python --out fid
done
```

`run` exits 0 when the document ends as its mode expects, `pass` for a compare or `--aa` run and `out_of_band` for `--control`, and 5 otherwise. It exits 2 on a usage error, 3 when the harness, `prism`, or a tool that PRISM requires is missing, and 4 when a run fails or the harness did other work than its plan. It writes no document when it exits 2, 3, or 4.

## Reading the document

`run` writes `<out>/fidelity-<fs>-n<agents>.json`, with `-aa` or `-control` before `.json` for those modes, a `prism.fidelity/v1` document, the `FidelityDocument` model of `tools/fidelity/judge.py`. It names the scenario, its version and params, the PRISM build, the `mode`, the harness's name, version, and python, the `tools_digest` of the tools both sides ran, the run ids of PRISM's records, `n_agents`, `duration_s`, `fs_type`, `local_fs_type`, and the `verdict`. Then come its rows: `calls`, the call-time row, with each round's ratio in `ratios`, their `median_ratio` and `interval`, the 3rd and 10th smallest, and each side's pooled call count and median; `storage`, each side's storage time in ns and the `gap`, null without `--local`; `op_mix`, with each round's distance in `tvds`, their median `tvd`, the `aa_tvd`, and each side's pooled op counts, null off NFS; and `control`, null without the negative control. A `too_few` row, an `inconclusive` op-mix row, a storage row with no `gap`, and a control that reads `did_not_fail` give their `reason`. PRISM's records go to `<out>/prism`, the control's to `<out>/control`, and each harness agent's calls to `<out>/harness/<document>/r<round>-<target>-<side>-a<agent>.jsonl`, where `<target>` is `shared` or `local`.

When the storage row of a compare document reads `issue`, `run` also writes `recalibration-<fs>-n<agents>.md` beside the document: the body of an issue that gives both sides' median call times on each directory, their storage times, and their call counts on the target. A person reads it and decides whether to file it.

`python tools/agent_fidelity.py pr-text DOC...` prints the documents as the Markdown block that a pull request pastes.

## Bands and why they are provisional

The call-time band of 0.9 to 1.1 is the band of `prism selfcheck`. The op-mix band is 0.15, and the A/A limit of 0.075 is half of it, since harness noise that large could decide a row alone. The recalibration rule needs both a gap above a quarter and more than 200 µs, since below that a quarter of a storage time under a millisecond is within one NFS round trip. A round needs 3 calls a side, the fewest whose median has a middle value, and a run 200 NFS calls, so that one call more or less moves a mix by a distance below 1/200. A storage time needs 30 calls per side and target. `tools/fidelity/judge.py` holds each of these as a constant. Every band is provisional until real storage has been measured.

## Sources and licenses

mini-swe-agent 2.4.6 is MIT-licensed, from github.com/SWE-agent/mini-swe-agent. `tools/fidelity/setup_harness.sh` installs it into a separate venv. PRISM's package neither ships nor imports it. It runs only under the harness venv's python. hyperfine (MIT OR Apache-2.0) and GNU findutils `xargs` (GPL-3.0-or-later) are the tools of V1, and [tools/xcheck/README.md](../tools/xcheck/README.md) says where each comes from.
