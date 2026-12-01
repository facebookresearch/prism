# Drawing the three figures of one benchmark

Each explainer shows three animated figures of one run at the default params, after its summary:

| Section | Style | Spec | Output |
| --- | --- | --- | --- |
| Where things are | system map: nodes and callers left, the shared mount middle, the storage tree right; each step lights up its calls and files | `figures/map/spec/<name>.json` | `figures/map/<name>.svg` |
| Phase by phase | storyboard: one numbered panel per phase with its callers, calls, files, and a per-rank timeline in the timed panel, then a numbers panel | `figures/story/spec/<name>.json` | `figures/story/<name>.svg` |
| Every call in order | sequence diagram: time runs down, one column per caller, one arrow per system call with the file it names | `figures/seq/spec/<name>.json` | `figures/seq/<name>.svg` |

The renderers draw everything from the spec. You write JSON, never SVG. The reference examples are `agent.session` and `data.read`: copy their three specs and change them, field by field, to your benchmark.

## What you own and what you must not touch

You own only these files of your benchmark `<name>`:

- `figures/map/spec/<name>.json`, `figures/story/spec/<name>.json`, `figures/seq/spec/<name>.json`
- the outputs the builds write: `figures/{map,story,seq}/<name>.svg` and `<name>.labels.json`
- `figure/<name>/explain.json`
- `<name>.md`, which `_shared/build.mjs` writes

Do not edit anything else: not the renderers (`figures/*/build.mjs`, `figures/lib.mjs`, `figures/frames.mjs`, `figures/render.mjs`), not `_shared/`, not `index.md`, not another benchmark's files, not the code under `src/`. When a renderer cannot draw what the code does, write the smallest honest spec you can, and report the gap in your notes. Do not work around it with a false label. Do not commit the still frames: git ignores `figures/*/frames/`.

## The code you draw from

Draw from the code of the checked-out commit. Neither a page nor a figure names a line of code. `tests/unit/test_explainer_check.py` fails on each code line pointer that `POINTER` there matches in a `.md`, `.json`, `.mjs`, or `.svg` file under `docs/benchmarks/`. Such a pointer is a path with a directory or a code or doc suffix, such as `.py` or `.md`, then `:<line>` or `:<first>-<last>`, or a `#L<line>` anchor. A backtick may close the path before the colon. The test passes a bare name with no suffix, such as `Makefile:12`, because it cannot tell such a name from `cuda:0`. When the scenario code changes, read the claims and figure texts that describe it and fix each one that the change made false. `<name>.labels.json` records `inputs_sha256`, the sha256 of what the figure is drawn from: `figures/lib.mjs`, the style's `build.mjs`, the spec, and `explain.json`. A change to any of them changes it, so `node docs/benchmarks/_shared/check.mjs` fails until the figure is rebuilt. It leaves out the code, so a code change does not fail the check. The page build does fail on a snake_case or `_private` name in backticks in explain.json that no file of `src/`, `tools/`, `tests/`, or `docs/` outside `docs/benchmarks/` holds, such as a helper that was renamed. Write a name of another program qualified, such as `SavePlanner.create_global_plan`.

1. Read the scenario class and its docstring, the benchmark page `src/prism_bench/scenarios/docs/<name>.md`, and the code it calls. `docs/scenarios.md` lists the default phases and every param with its default. Take every count, size, flag, path, and phase name from there or from the code.
2. Read `figure/<name>/explain.json` and check each claim against the code. A claim of explain.json that is false at this code is a bug of the page too: fix the claim, not only the figure.
3. Write each value worked out from the defaults, such as a seeded shuffle or a byte total, with a `computed:` source that gives the exact computation, and run it to check it.
4. Name things in a figure text as a claim does, with the names that step 1 of [Write an explainer](../README.md#write-an-explainer) gives, such as the site's cache_drop hook. `tests/unit/test_explainer_check.py` looks for the other names of `OTHER_NAMES` only in the claims, so read each figure text against that list.

## Sources

A text may name its sources, and `<name>.labels.json` lists each text with the sources it names. The build fails on a `facts:` path that `figure/<name>/explain.json` lacks, a `computed:` source with no computation, and any other source, such as a file and line. A source is one of:

| Form | Use it for |
| --- | --- |
| `facts:phases[3].span` | a claim of `figure/<name>/explain.json`, by JSON path |
| `computed:random.Random(0).shuffle(list(range(16))) gives [...]` | a value worked out from the defaults, with the computation |

The build checks that a `facts:` path exists, not that the claim says what your text says, so read every claim you name.

In the seq spec a text's sources sit in a sibling field (`src`, `titleSrc`, `noteSrc`, `captionSrc`, ...). A row's `caption`, `note`, and `also` take the row's `src`, and a phase's timer takes the phase's `src`, when they have no field of their own. An empty list gives them none. In the map spec sources sit in `cite`. In the story spec a text is a string, or `{"t": "...", "c": [...]}` when it names sources.

## Who calls: the `who` block

The `who` block says which job the figure draws and who makes each call. Write it once and copy it unchanged into all three specs. The build fails when the three differ.

```json
"who": {
  "nodes": 2,
  "ranks_per_node": 4,
  "agents_per_rank": 1,
  "follows": "The figure follows agent 0 on node 0 and agent 4 on node 1. Agents 1 to 3 and 5 to 7 make the same calls on their own files at the same time.",
  "notes": [
    {"text": "Each rank runs 1 agent (agents_per_rank=1, the default) in the rank's own process. With more, the rank forks one process per agent and only coordinates."}
  ],
  "callers": [
    {"id": "a0", "kind": "agent", "agent": 0, "rank": 0, "follow": true},
    {"id": "a4", "kind": "agent", "agent": 4, "rank": 4, "follow": true}
  ]
}
```

| Field | Meaning |
| --- | --- |
| `nodes`, `ranks_per_node` | The job the figure draws. Use 2 nodes of 4 ranks unless the code needs another shape (an even rank count, more ranks than `writers`, one rank per node), or the arithmetic gets too big to read, as for `data.read` at 2 x 2. |
| `job_src` | Optional sources of that shape, such as the claim of explain.json that requires it. |
| `follows`, `follows_src` | One or two sentences: which ranks the figure follows, and what the others do, with optional sources. |
| `notes` | Facts about the callers that the reader needs: the device rule, agents per rank, threads or forks, child processes per op. Each may name its sources in `src`. |
| `agents_per_rank` | Needed when an `agent` caller appears: the value the figure draws. |
| `callers[].id` | The id the specs use to place the caller. |
| `callers[].kind` | `cpu`, `gpu`, `agent`, or `child`, from the code (below). |
| `callers[].rank` | The rank. The build puts it on node `rank // ranks_per_node`, because ranks fill nodes in blocks. A `node` field, when given, must agree. |
| `callers[].parent` | For a child process or a thread: the id of the caller that starts it, listed before it. It takes the parent's rank and node. |
| `callers[].runs_as` | `rank process` (the default), `forked process`, `thread`, or `child process`. |
| `callers[].name` | For a child process or a thread only: `git`, `tar`, `conda`, `python`, ... |
| `callers[].agent` | For an agent: its index g. The build checks that g belongs to the rank at `agents_per_rank`. |
| `callers[].device` | For a GPU process: the device, such as `cuda:0`. |
| `callers[].follow` | `true` for the callers the figure follows. Every style must draw them. The others are optional. |
| `callers[].src` | Optional sources of the kind, such as the claim of explain.json that says the rank makes its own calls. |

The renderers print, on every figure, a strip that says "Who calls: N ranks = nodes x ranks per node, the job this figure draws", what one rank is (one PRISM process), the `follows` sentence, the notes, and one legend entry per kind. They label every caller from these fields, in the same words in all three styles, for example `rank 0 · CPU process · node 0`, `agent 4 (rank 4) · AI coding agent · node 1`, `rank 2 · GPU process (cuda:0) · node 0`, `git (child of rank 0) · child process · node 0`. Each caller also gets its kind glyph, a badge with the text `CPU`, `GPU`, `AI`, or `CHILD`, so the kind never rests on colour alone. A thread's glyph has a dashed edge.

Choose the kind from the code, never by guess:

- `cpu`: a rank that makes the system calls itself. Most benchmarks.
- `gpu`: only when the drawn defaults put the rank's tensors on a CUDA device. Say which device rule applies in a note, such as `cuda:<LOCAL_RANK % device_count>`. When the default is CPU, the caller is `cpu` and a note says "CPU tensors at default". Check `device` and `requires` of the scenario.
- `agent`: a simulated AI coding agent of `agent.session` and the `swarm.*` scenarios. Say in a note how many per rank and whether each runs in the rank's process, a forked process, or a thread.
- `child`: a process a rank starts and waits for, such as `git`, `tar`, `conda`, or `python`. Its parent is the rank. Say in a note what one op times of the child.

## The three specs

Start from the reference spec of the same style and keep its structure. The fields below are the ones you change. Each `cite`, `c`, `src`, and `*Src` field holds sources and may be left out.

### map (`figures/map/spec/<name>.json`)

- `title` `{text, cite}`, `alt` (the image's text alternative: what the figure shows, in sentences), `who`.
- `nodes`: one card per node, `[{"node": 0, "note": {text, src}, "callers": [{"caller": "a0", "stopwatch": true, "note": {text, src}}]}]`. Exactly one caller has `stopwatch: true`: the one whose op span the stopwatch times. The others are drawn faint.
- `nodesNote` `{text, cite}`: one short line under the cards.
- `windowText` `{text, cite}`: what the badge says while the phase window is open.
- `mount` `{lines, cite}` and `storage` `{title, root, cite, rows}`. Each row is `{id, depth, kind: dir|temp, text, note, cite}`. At most about 20 rows fit, and a row that is too wide fails the build.
- `phases`: the phase bar, `[{id, label, note, timed, off, short, cite}]`, one entry per phase of explain.json, with off-by-default phases marked `off`.
- `steps`: what lights up, in order, `[{phase, dur, timed, window, part, list, caption, timer, cite, light, packets}]`. A packet is `{from: caller id, to: [row ids], dir: "out" (a call or write) | "in" (data to the caller), at: [start, end] as fractions of the step, label: [up to 3 short lines], reps, faint, cite}`. The step durations must add up to 20 to 40 s.
- `metrics`: `[{text, cite}]`, what each reported number means.

### story (`figures/story/spec/<name>.json`)

- `period` (seconds) and `beats` `[{id, t0, t1, caption}]`, which must tile the period in order with no gap. A caption is at most 2 lines.
- `title`, `subtitle`, `mount`, `staticCaption` (the caption without motion), `md` (the image's text description), `footer`, `who`. A text is a string or `{t, c}`.
- `rows`: the storage tree that panels share with `"store": "@rows"`, `{root, rows: [{id, text, indent, col, dim}]}`. `col: 1` puts a row in the second column.
- `panels`: one per phase, `{num, phase, timed, beats, title, tag, spanLabel, callers, store, strip, note}`. `phase` is the index of the phase in explain.json, and the build fails when `timed` differs from that phase's `timed`.
- `callers`: `[{"caller": "r0", "color": 0, "herd": false, "lines": ["..."], "lanes": [...]}]`. The renderer draws the glyph, name, kind, and node. `lines` adds short extra lines. A caller box is as tall as its lanes, and the build says when its text does not fit: shorten the lines or give it more lanes.
- A lane is `{op, sub, dir: "write" (a call or write, points at the mount) | "read" (data back to the caller), badge, acts: [{beat, from, to, rows}]}`.
- `strip` in the timed panel: one row per followed rank, `{color, lead, segs: [{kind: edge|span|text, t, c, w, mono, beats}]}`. Give spans different widths: equal widths read as lockstep.
- The last panel is `{"kind": "meaning", rows: [{lead, text}]}`: what each number means.

### seq (`figures/seq/spec/<name>.json`)

- `title`, `titleSrc`, `who`, `desc` (the image's text description), `example` and `exampleSrc` (one line: paths and defaults).
- `legend`: `[[kind, text]]` with kinds `meta`, `write`, `read` (from the server), `cread` (from the node's page cache), and `legendSrc`.
- `lanes`: `[{"id": "r0", "x": 190, "caller": "r0", "w": 126}]`, or a page-cache lane `{"id": "pc", "x": 322, "cache": true, "node": 0, "label": "page cache of node 0", "src": [...]}`. `x` is the column, `w` the width of its label.
- `nodes`: `[{"node": 0, "x0": 126, "x1": 390, "note": {text, src}}]`, boxes around the lanes of each node.
- `server`: `{x, x0, title, sub, src, tree: [{id, path, note, noteX, src}]}`.
- `phases`: `[{name, band, timed, intro, src, timer, timerSrc, rows}]`. A row is one call group: `{from, to, via, kind, label, note, caption, src, tree, timed, also}`, or `{type: "local", from, label, caption, src}` for work that makes no call. `also` draws a second caller's concurrent call in the same row.
- `finalCaption`, `numbersTitle`, `numbers: [{name, text, src}]`, and `footer`.

## Render, then look

Run from the repository root. Set `CHROME_PATH` to a Chrome or Chromium binary when none is on `PATH`.

```bash
node docs/benchmarks/figures/render.mjs <name>                 # build all three, check sources and text
node docs/benchmarks/figures/render.mjs <name> --frames        # and capture the still frames
node docs/benchmarks/figures/map/build.mjs <name>              # one style alone
node docs/benchmarks/figures/frames.mjs story <name> 12.5,20   # stills at chosen loop times
node docs/benchmarks/_shared/build.mjs <name>                  # rebuild <name>.md
```

A build prints the size, loop, and label count of each figure, or the list of problems and exit 1. Besides a source that does not resolve, it fails on text below 12 px at GitHub's 880 px width, an em dash, a word about how the docs were made, a script, an event handler, an external link or url(), a missing reduced-motion rule, a who block that differs between the three specs, and a followed caller that a figure does not draw.

`--frames` writes `figures/<style>/frames/<name>-tNNN.png`, one still per step or beat (NNN is tenths of a second), and `<name>-reduced.png`, the frame a reader who asks for reduced motion sees. Open every frame and read it as a stranger would. Check that:

- each frame says who calls, what call, on which file, and whether the stopwatch runs;
- no text overlaps another text, runs out of its box, or is cut off;
- the reduced-motion frame shows the whole figure with the summary caption;
- the three figures agree with each other and with explain.json on every count, name, and phase.

Fix the spec and render again until all three pass. Then rebuild the page with `_shared/build.mjs` and open `<name>.md` as GitHub would show it.

## Mistakes to avoid

These label errors were found when blind readers read the first versions of these figures. Each one is easy to make again.

- Calling the mount "local disk". A multi-node run needs one tree that every node sees: say "shared mount, seen by every node (NFS or Lustre)" when the code needs that, and say what the code needs when it does not.
- Drawing a read that the node's page cache can serve as a read from the server. After a write or a copy on the same node, or under `cache=as-is`, say "may come from the page cache" and use the page-cache notation (`cread` in seq).
- Saying cache preparation empties every cache. `posix_fadvise(DONTNEED)` evicts the client page cache only. A server cache can still hold what setup wrote.
- Equal-width spans in a timeline, which read as ranks moving in lockstep. Give each rank its own widths and its own end, unless the code synchronizes ops (`synchronized` in the workload).
- Two phase indicators that can disagree, or numbering that differs between the caption and the step list. Use one numbering.
- Unlabeled callers, or a caller labeled as a thread, a fork, or a GPU process when the code at the drawn defaults does something else. At `agents_per_rank=1` an agent runs in the rank's own process: no fork, no thread.
- Node numbers that start at 1 when the code and the record count from 0. Nodes are `node 0`, `node 1`, ...
- A setup or verify step drawn inside the timed span, or a think gap drawn inside an op span. Check `run_phase` and the timing protocol.
- A shared directory drawn as private, or the reverse. Say "one directory shared by all agents" when it is.
- A metric described from an older version of the code. Read the reduction in `stats.py` and the record field's docstring in `record.py`.
- Counts that hold only for the drawn job stated as if they held always. Say "in this example".
- A caption that says "loop" or "run" for the animation's length. It is the animation's cycle, not a run length.

## Public text

The repository is public. Figures and pages hold no internal names, no cluster, site, or host names, no job ids, no measured numbers from any system, and no comparison of vendors or products. Example values are the code's defaults or plainly synthetic. Write plain sentences: no em dash, sentence case, and no words about how the docs were made or the tools that wrote them. `lintFigure` in `lib.mjs` lists the words the build refuses.
