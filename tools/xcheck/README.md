# tools/xcheck

Independent cross-checks for PRISM's benchmark modes, the evidence that rule B8 of [REVIEW.md](../../REVIEW.md) asks for. `kit.py` runs PRISM and a tool that shares no code with it on one target, one after the other in interleaved rounds as `prism selfcheck` runs its tools, and writes one `prism.xcheck/v1` document per run with the tool's path, version, sha256, license, and the verdict. [docs/crosscheck.md](../../docs/crosscheck.md) explains how the verdict is judged and how a pull request attaches the evidence.

| File | What it is |
| --- | --- |
| `kit.py` | The driver: `list`, `tools`, `run`, and `pr-text` |
| `cases.py` | The case types and `CASES`, the table that `list` and `run` read |
| `judge.py` | Judges a case's rounds: the band and floor of a ratio case, and the interval overlap of an outcome case's counts |
| `parse.py` | Readers of hyperfine and fio output |
| `tooling.py` | Finds each tool and records its identity and license |
| `fetch_tools.sh` | Installs pinned hyperfine and fio into a user directory |
| `herd.sh` | Starts N copies of a command at one instant, each in its own directory under `HERD_CWD_ROOT` when set, and prints the herd's makespan |
| `append_race.sh` | Appends fixed-size records to one log with `O_APPEND`, or overwrites them as a control |
| `flock_count.sh` | Increments a shared counter under `flock(1)` and marks an owner slot while it holds the lock, or writes the counter after the release as a control |
| `sqlite_txn.sh` | Commits the transactions of `swarm.sqlite` through the sqlite3 CLI, optionally beside sqlite3 readers, and prints the mean time of one |
| `tail_follow.sh` | Appends generations of records to a held log, or follows it with `tail -F` |
| `visibility_poll.sh` | Changes a file in a directory on a fixed schedule, or polls for each change by stat or by the directory's mtime |
| `copy_board.sh` | Copies each generation of a board over the live board with cp, or rereads the board whole with dd and counts the reads that held no whole generation |
| `reap_holder.sh` | Removes copies of an attempt tree with `rm -rf` while the shell holds each copy's MANIFEST open, or after it closed it as a control |
| `rename_race.c` | A writer that renames new versions of a file over one name, and readers that look the name up by stat, open, or read and count every errno |
| `rename_race.sh` | The bash variant of `rename_race.c`, with `facts` and `silly` modes |
| `rename_verdict.py` | Decides from rename race documents and `coord.replace` records whether a filesystem let readers find a renamed-over name missing |

Each script prints one JSON object, and its header says what it does, its arguments, and its exit codes.

## Run a case

```bash
tools/xcheck/fetch_tools.sh ~/xt       # once per host, no root
python tools/xcheck/kit.py list
python tools/xcheck/kit.py run CASE --target /mnt/ext4 --out b8/ext4 --tools-dir ~/xt
python tools/xcheck/kit.py run CASE --target /mnt/xfs --out b8/xfs --tools-dir ~/xt
python tools/xcheck/kit.py pr-text b8/*/*.json
```

`--tools-dir` defaults to `$XCHECK_TOOLS`. Every exit of `run` but 2 writes the document.

| Code | Meaning |
| --- | --- |
| 0 | The verdict is what the mode expects: `pass`, or `below_floor` when the tool's median time is below the case's floor, for a compare or `--aa` run, and `out_of_band` for `--control` |
| 2 | Usage error, such as an `--out` it cannot write, a case that needs more ranks than the prefixes can start, or a `local:<n>` for a case whose tool runs as one process, found before any run |
| 3 | Nothing could be judged, such as when the tool or PRISM is missing |
| 4 | A run failed, a PRISM run had fewer ranks or nodes than the case needs, or more ranks than a case that runs on exactly its ranks, the PRISM runs came from two builds or ran on different ranks or nodes, or a file of the case could not be made, read, or removed, such as on a read-only target |
| 5 | Any other verdict, such as PRISM and the tool disagreeing, or rounds that cannot tell |

`--aa` runs the tool on both sides and must agree, and `--control` runs a variant of the tool that does different work and must disagree, which exits 0, so a case shows that it can pass and fail. `--tool-prefix local:<n>` starts n copies of a tool on this host, for a case whose tool starts one copy per rank, such as `coord.lock/flock` for its contenders or `swarm.board/forum-same-size` for its readers. Such a case that needs more than one rank takes both prefixes, such as `--prism-prefix 'prism launch --ranks 2 --'` and `--tool-prefix local:2`, and `run` refuses it with exit 2 before any run without them or with a `local:<n>` below its ranks. A two-node case, whose tool also starts one copy per rank, takes a `--prism-prefix` and a `--tool-prefix` that start its ranks on two nodes, such as `srun -N 2`, and refuses `local:<n>`. Every other case runs its tool as one process, so `run` refuses any `local:<n>` for it with exit 2 before any run, and it takes a `--prism-prefix` alone when it needs more than one rank, such as `--prism-prefix 'prism launch --ranks 3 --'` for `swarm.publish/history`. A case whose PRISM work matches its tool's only at its ranks, such as each one-rank case and `swarm.publish/history`, runs PRISM on exactly those ranks, and `run` fails a PRISM run on another count with exit 4. `pr-text` prints the Markdown block a pull request pastes as its B8 evidence, and `prism report RECORDS --xcheck FILE` shows the documents beside the records, in the text report, the `xchecks` table, and the evidence page.

PRISM and the tool never run at once, but the kit does not stop other jobs from using the storage system, so run it when no benchmark runs there.

The kit runs on Linux, as `prism run` does. The scripts need bash 5, GNU coreutils, and util-linux `flock`.

## The rename race

`rename_race.c` checks, without PRISM, whether readers find a name missing, a torn file, or an older version while another process renames new files over the name, which the `atomic_replace` check of `coord.replace` also judges. Build it with cc, then start one writer and any number of readers on one directory, on one host or on two. Give each run a new `--name` or an empty directory, and start the readers once the writer has made the name. A reader that starts earlier counts misses, and one that reads a file an earlier writer left counts older reads, since every writer counts its versions from 1.

```bash
cc -O2 -Wall -Wextra -o rename_race tools/xcheck/rename_race.c
./rename_race --role writer --dir /mnt/shared/race --name run1 --seconds 120 &   # host A
until [ -e /mnt/shared/race/run1 ]; do sleep 1; done                              # host B
./rename_race --role reader --dir /mnt/shared/race --name run1 --syscall stat    # host B
bash tools/xcheck/rename_race.sh facts /mnt/shared/race                           # each host
```

Each process prints one JSON document, and a reader's `errors` counts its failed calls by call and errno, such as `"stat ENOENT"`. `--writer-mode gap` removes the name for 1 ms before each rename, so its readers must miss the name, which shows that the tool sees a miss. The comment at the top of each file lists its flags and fields.

### Decide the verdict

`rename_verdict.py` decides whether a filesystem let readers find a name missing while another process renamed a new file over it, from the tool's documents and from `coord.replace` records with their raw side files, and writes `verdict.json` and `verdict.md` to `--out`.

```bash
python tools/xcheck/rename_verdict.py --system NFS_C --tool tool/*.json \
    --bed-tool bed/*.json --records prism-out --out verdict
```

Save each document as `<variant>-<label>-<pid>.json`. The documents whose names share the text before the first `-` are one variant, with one writer and readers of one syscall, whose lookups the script pools. On the filesystem under test, run each variant of this table with one writer and four readers, each reader with `--lookups 750000 --seconds 600`, and pass the documents with `--tool`.

| Variant | Writer | Readers | Lookup |
| --- | --- | --- | --- |
| T1, T2, T3 | C, on A | C, on B | stat, open, read |
| T4, T5 | C with `--hold`, on A | C, on B | stat, read |
| T6 | C, on A | C with `--hold`, on B | read |
| T7 | C, on B | C, on A | stat |
| T8, T9 | C, on A | C, on A | stat, read |
| T10 | C with `--interval-us 1000`, on A | C, on B | stat |
| T11, T12 | bash, on A | bash, on B | stat, read |
| T13 | C with `--writer-mode gap`, on A | C, on B | stat |

On a node-local filesystem, run a renaming writer and a gap writer, each with readers, and pass those documents with `--bed-tool`. `--records` takes `coord.replace` records of `unit=file`, or directories of them, and records with the same params and `scenario_version` are the repeats of one cell, a param that a record lacks counting at its default. The rules run in this order, and the first that holds decides:

| Rule | When | Outcome |
| --- | --- | --- |
| R1 | A bed variant with a renaming writer missed the name or made fewer than 3,000,000 lookups, a bed variant with a gap writer or T13 never missed it, or no bed variant of either writer or no T13 was given | `inconclusive` |
| R2 | One of T1 to T3 or T7 to T12, which hold no file open and leave no gap, missed the name | `reproduced` |
| R3 | At least one PRISM cell with `holder=none` missed, and each such cell has its variant, T1, T2, or T3 for a `cross_node` `stat`, `open`, or `read`, T8 or T9 for a `same_node` `stat` or `read`, with 3,000,000 lookups or more, a rename rate at least the cell's, and an upper bound of its share of misses below the cell's lower bound | `checker suspect` |
| R3n | No PRISM cell with `holder=none` missed, and T1, T2, T3, T7, T8, and T9 each made 3,000,000 lookups or more with no torn file | `not reproduced` |
| R4 | Any other case, with the first condition of R3 or R3n that failed | `inconclusive` |

A miss is a by-path lookup that got ENOENT, or `stat absent` from the bash reader. ESTALE never decides a rule, and each row of the verdict reports it beside the misses. Each row gives the share of lookups that missed with its exact 95% bounds: for a count above 0 the two-sided Clopper-Pearson interval, and for 0 the one-sided upper bound `1 - 0.05^(1/n)`, which is below 1e-6 at 3,000,000 lookups. Both treat each lookup as an independent trial, so they hold only if lookups are independent, and lookups by one reader, or by readers on one node, can be correlated through the client cache. A cell's rename rate is the renames of one file per second of its writers' loops, pooled over its repeats, since each lookup races the renames of one name. R3 matches a cell with `writers_at=last` to the variant of its placement and lookup, as it does a cell without the swap, so T7 enters only R2 and R3n. The script exits 0 when it writes the verdict, and 2 with a usage error, such as a file that is not a document or record its flag reads, a document or raw side file that lacks a field the script reads, a record whose params this PRISM's `coord.replace` rejects, a variant or cell that made no lookup, or a `--tool` variant other than T13 whose writer does not rename, or a T13 whose writer leaves no gap.

## Tools and licenses

The kit starts each tool as a separate program, and PRISM ships none of them. `python tools/xcheck/kit.py tools` shows where each one was found.

| Tool | License | How you get it |
| --- | --- | --- |
| hyperfine | MIT OR Apache-2.0 | `fetch_tools.sh`, a static binary |
| fio | GPL-2.0 | `fetch_tools.sh`, built from source with `make` and gcc or clang, or `$CC` |
| mdtest (IOR) | GPL-2.0 | the site's, where MPI exists |
| GNU parallel | GPL-3.0-or-later | the host's |
| sqlite3 | public domain | the host's |
| GNU bash, coreutils `cat`, `cp`, `dd`, `rm`, and `tail`, findutils `find` and `xargs` | GPL-3.0-or-later | the host's |
| util-linux `flock` | MIT | the host's |

`herd.sh` runs GNU parallel with `--will-cite`. If you publish results that used it, cite it as its author asks: O. Tange, GNU Parallel, Zenodo. `parallel --citation` prints the entry for the installed version.

`fetch_tools.sh DIR --offline SRCDIR` installs from release files copied into SRCDIR, for a host with no network. A release file whose sha256 differs from the pin in the script is deleted and stops the install.

A document records each tool's path, which can hold a user name, so scrub paths before you share one outside your site.
