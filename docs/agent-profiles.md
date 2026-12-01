# Agent profiles

A profile is a versioned table that PRISM ships as package data. A think profile gives the pauses between an agent's tool calls: `agent.session` with `think_dist=profile` and `think_profile=<name>` draws each think gap from one, and the record names the version it took ([agent.session](../src/prism_bench/scenarios/docs/agent.session.md#what-it-does)). A tree profile gives the shape of a repository or of a Python environment, which `prism_bench.scenarios.reposhape` builds as a tree of seeded files. `agent.session` with `tree_profile=<name>` builds its source tree from one ([agent.session](../src/prism_bench/scenarios/docs/agent.session.md#what-it-does)). A mix profile gives the count of each class of an agent's tool calls, from which `prism_bench.scenarios.agent_profiles.mix_sequence` plans the class of each call. A record profile gives the lengths of the records of an agent's trajectory log: `swarm.eventlog` with `record_sizes=<name>` draws each record's length from one ([swarm.eventlog](../src/prism_bench/scenarios/docs/swarm.eventlog.md#what-it-does)).

Each profile is derived from public sources at pinned revisions, and only quantiles and counts ship: no message, command, timestamp, file name, or file content of the source. `src/prism_bench/scenarios/profiles/NOTICE.md`, which ships in the wheel, credits every source.

## Think profiles

<!-- gen:think -->
| Profile | Gaps | p10 | p50 | p90 | p99 | Source | License |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `public-openhands@1` | 5,744 | 1.799 s | 5.430 s | 18.774 s | 44.586 s | [OpenHands Feedback Dataset](https://huggingface.co/datasets/OpenHands/openhands-feedback) at `facf4560` | MIT |
<!-- /gen:think -->

`public-openhands@1` holds 103 quantiles of the 5,744 gaps in the OpenHands Feedback Dataset from an observation to the agent's next tool call: every hundredth, and 0.995 and 0.999, which keep the interpolation from drawing one line across the top 1%. Only the first action after an observation counts. An action that is not a tool call, `message`, `finish`, `change_agent_state`, or `system`, or a user's action ends the wait without a gap, and an event without a timestamp is skipped. Each quantile is the nearest rank, to 6 significant digits.

## Tree profiles

<!-- gen:tree -->
| Profile | Files | Directories | Depth | Bytes | Source | License |
| --- | --- | --- | --- | --- | --- | --- |
| `env-venv@1` | 1,274 | 149 | 9 | 18,923,309 | [pip](https://pypi.org/project/pip/24.3.1/) at `24.3.1`, [mpmath](https://pypi.org/project/mpmath/1.3.0/) at `1.3.0`, [pytest](https://pypi.org/project/pytest/8.3.4/) at `8.3.4`, [iniconfig](https://pypi.org/project/iniconfig/2.0.0/) at `2.0.0`, [packaging](https://pypi.org/project/packaging/24.2/) at `24.2`, [pluggy](https://pypi.org/project/pluggy/1.5.0/) at `1.5.0` | MIT, BSD-3-Clause, MIT, MIT, Apache-2.0 OR BSD-2-Clause, MIT |
| `repo-large@1` | 6,068 | 2,963 | 9 | 39,696,312 | [Django](https://github.com/django/django) at `d26b2424` | BSD-3-Clause |
| `repo-medium@1` | 2,097 | 258 | 7 | 34,775,179 | [SymPy](https://github.com/sympy/sympy) at `a1e6fd39` | BSD-3-Clause |
| `repo-small@1` | 641 | 82 | 6 | 7,046,189 | [pytest](https://github.com/pytest-dev/pytest) at `08017d9a` | MIT |
<!-- /gen:tree -->

Each tree profile holds the shape of a repository's tree at a pinned commit: for each depth, how many directories there are, how many of them hold a directory, and how many hold each number of files; and for each kind of file, Python module, Python test module, other text, and binary data, how many there are, how many are empty, and 101 quantiles of the sizes of the others. A `.py` file is a test module when its name starts with `test_` or ends with `_test.py`, and a Python module otherwise. Any other file is binary data when its first 8,192 bytes hold a NUL byte or are not UTF-8, unless the only fault is a multibyte sequence cut at the end of the 8,192 bytes of a longer file, and other text otherwise. A directory that holds no file and no directory, which git does not keep, is left out, and so are symlinks.

`reposhape.repo_shape(profile, seed)` lays out a tree with exactly those counts at each depth and of each kind. The seed picks which directories hold the subdirectories at each depth, giving more to a directory that already holds more, which directories hold how many files, with the empty ones among those that hold a subdirectory, and which file gets which kind and size. The sizes of each kind are its quantiles at a fixed grid of probabilities, (i + 0.5) / m for its m files that are not empty, with the log of the bytes linear in the probability between two quantiles, so every seed gives the same sizes and the same total in the table above. Names are synthetic: directories `p000`, `p001`, and so on under each parent, files `m0000.py`, `test_m0000.py`, `t0000.txt`, and `x0000.dat`, numbered in each directory. The root's first file is a `.gitignore` of at least 23 bytes, and the first Python module of every other directory is its `__init__.py`. The tree does not match its source in name lengths or in how a file's size depends on its depth.

`reposhape.build_repo(root, shape)` writes the tree and its manifest beside it, which names the profile, the content, and `REPOSHAPE_VERSION`, the version of these rules. The files of `repo_shape(profile, seed)` are cut from the seeded stream of binary bytes that `workflow.build_tree` writes, so a `.py` file holds no Python. `reposhape.load_repo_manifest(root, shape)` refuses a tree that another profile, seed, content, or version built, or that holds other files than its manifest lists, with kind `validation`.

`repo_shape(profile, seed, "text")` gives the same files with text that tools can work on, and its `text` lists what they find in it. Each file but a data file holds its text, then a comment line `# <token>` for each search token it holds, then comment lines of `#` and `-` that fill it to its size. Text files that are not Python hold lines of words, and data files a NUL byte and seeded bytes. The root's `.gitignore` holds `__pycache__/` and `*.py[cod]`, so git ignores the bytecode that a test run writes.

Each Python module other than an `__init__.py` imports up to 2 earlier modules, holds a line `EDIT_SLOT = "<8 hex digits>"`, and then as many pairs of a value `VALUE_<j>` and a function `f_<j>` as fit. `text.modules` lists each with the line of its `EDIT_SLOT`, and `reposhape.edit_line(value)` gives the replacement line, the same length, so an edit moves no other byte. A module whose lines up to `EDIT_SLOT` do not fit holds only comments, and no module imports it. Each test module tests one module with unittest, one passing test per value or function that fits, and none reads `EDIT_SLOT`, so an edit changes no outcome. `text.suites` lists each test module that holds a test, with its count. A directory without an `__init__.py` imports as a namespace package.

Search token t is `zq` and 8 hex digits, in `TOKEN_COUNTS[t]` files, 0, 0, 1, 1, 2, 3, 5, 8, 13, 21, 34, and 55, or as many as have room for one more token line, one per 256 bytes. `text.tokens` gives each token's `name` and the file and line of each of its `hits`. No other text holds `zq`, and a comment never reaches bytecode, so `grep -rn` finds a token exactly where `text.tokens` says, also after a test run. `reposhape.text_stream(seed, offset, size)` maps each byte of the seeded stream to one of 64 characters without `q` and `z`, for text that needs no structure.

An env profile, such as `env-venv@1`, holds the shape of a Python environment: `python tools/derive_agent_profile.py env-venv` creates a venv without pip with the interpreter that runs the tool, installs into it with that interpreter's pip the wheels that `SOURCES` pins by version and sha256, and counts the venv by the rules above. The profile's own tables hold the environment without its site-packages, `lib/python3.<minor>/site-packages`, and its `site_packages` holds the site-packages as a tree of its own, with `installer`, the pip and CPython that installed it. Symlinks, such as the venv's interpreter and `lib64`, are skipped, and directories left without a file, such as `lib` and the empty `include`, are not counted. Pip compiles each module it installs, so the site-packages hold a `.pyc` file for each `.py` file, which the kind rule counts as binary data.

`repo_shape` lays out an env profile's tree in two parts, each by the rules above with its own draws but without a `.gitignore`: the environment without its site-packages at the root, with directories `r000`, `r001`, and so on, and files `rm0000.py`, `test_rm0000.py`, `rt0000.txt`, and `rx0000.dat`, and the site-packages at `lib/python3/site-packages`, `reposhape.SITE_PACKAGES`, with `e` in place of `r`, so no module of an env has the name of a repository's. `lib` and `lib/python3` hold the site-packages, so the tree has 2 directories more than the profile counts. A real environment's site-packages sit at the same depth, under `lib/python3.<minor>`. In a text tree, each part holds its own 12 tokens, and the modules of the site-packages import each other by their names below it, so they import with `<root>/lib/python3/site-packages` on `PYTHONPATH`. `repo_shape(profile, seed, "text", env)` with a repository profile `profile` and an env profile `env` also gives about half the modules of the tree an import of one module of the site-packages of `repo_shape(env, seed, "text")`, so they import when both trees are on the path. `env` with binary content or another env profile as `profile` exits 2 with kind `validation`. The manifest names `env`, and `load_repo_manifest` refuses a tree built with another env.

A generated env holds binary data in place of the bytecode, so an interpreter compiles its modules when it imports them, and it holds no interpreter. The bytecode, scripts, and `pyvenv.cfg` of an install hold its path, which sets their sizes, so the tool installs at a path of one length, `/tmp/prism-env-<8 characters>/env`. `pyvenv.cfg` also holds the version and paths of the interpreter that made the venv, and the scripts and bytecode depend on its CPython and pip, so a rebuild needs that interpreter, as the next section says.

Python writes bytecode beside a module it imports unless `PYTHONPYCACHEPREFIX` or `PYTHONDONTWRITEBYTECODE` is set, and `load_repo_manifest` and verify refuse a tree that holds a file its manifest does not list, so a run that imports from a tree it checks again sets one of them.

## Mix profiles

<!-- gen:mix -->
| Profile | Calls | view | search | find | list | run | test | git | edit | other | Source | License |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bash-only@1` | 70,097 | 35.3% | 12.6% | 4.8% | 3.4% | 8.4% | 21.0% | 1.3% | 8.0% | 5.2% | [SWE-smith-mini_swe_agent_plus-trajectories-66k](https://huggingface.co/datasets/Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k) at `750b2c11` | MIT |
<!-- /gen:mix -->

A mix profile counts an agent's tool calls by class, `view`, `search`, `find`, `list`, `run`, `test`, `git`, `edit`, and `other`, the order of `MIX_CLASSES`, and by how the agent made each, its `Via`, which is `shell`, a shell command, for every call.

`bash-only@1` counts the calls of 2,000 trajectories of the mini-swe-agent-plus harness, a variant of mini-swe-agent with a Python edit helper, on SWE-smith tasks: the rows of 100 pages of 20 consecutive rows of the dataset, picked by `random.Random("bash-only")`, so they are 100 runs of consecutive rows, not 2,000 independent draws. Each fenced block of an assistant message in `bash`, `sh`, or no language, with each fence at the start of a line, is one shell call, so prose that a model put in a bare fence counts as `other`.

A shell call's class is that of its first command, the text before its first `&&`, `;`, or `||`, after a leading `cd <dir> &&`, by the first of these rules it meets:

1. `cat`, `head`, `tail`, `nl`, `less`, or `sed -n` is `view`.
2. `grep`, `rg`, `egrep`, `ag`, or `ack` is `search`.
3. `find` is `find`.
4. `ls`, `tree`, or `pwd` is `list`.
5. `sed` with a word that starts with `-i` is `edit`.
6. `python` or `python3` with `<<` or the word `-c`, and with `write`, `replace(`, or `open(`, is `edit`.
7. A command that starts with `old=$(cat`, which is how the bash-only harness starts an edit, is `edit`.
8. `echo` or `printf` with `>` is `edit`.
9. `python` or `python3` with `test` in the command, `pytest`, or `tox` is `test`.
10. Any other `python` or `python3` is `run`.
11. `git` is `git`.
12. Anything else is `other`.

`mix_block(profile)` gives the calls of one block of 100 turns: each class and `Via` gets the whole part of its share of 100, and those with the largest remainders one more until the block holds 100, the earlier in `MIX_CLASSES` order first on a tie. `mix_sequence(profile, key, n)` gives the first `n` calls of the blocks, each block shuffled by its own seed from `key`, so each whole block of 100 turns holds those counts and a call's class never depends on `n`.

## Record profiles

<!-- gen:records -->
| Profile | Records | p10 | p50 | p90 | p99 | Source | License |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `swe-agent-steps@1` | 2,115,623 | 379 B | 1,016 B | 4,907 B | 7,396 B | [SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) at `68195a14` | CC-BY-4.0 |
<!-- /gen:records -->

`swe-agent-steps@1` holds 103 quantiles of the lengths of every step of every trajectory in SWE-agent-trajectories, runs of the SWE-agent harness on GitHub issues: every hundredth, and 0.995 and 0.999. A step is one `ai` message, the model's reasoning and command, with the `user` message after it, the command's output, if there is one. Its length is that of the JSON line `{"response":"<ai text>","observation":"<user text>"}` with no spaces and json's default escapes, which write each character outside ASCII as `\u` escapes, plus 1 for the newline. A step with no `user` message after it has an empty observation. Each quantile is the nearest rank, in whole bytes. A length between two quantiles has its log linear in p, and `swarm.eventlog` rounds it and clamps it to 64 B to 1 MiB.

## The format

A think profile is one `think/<name>@<version>.json` file in `prism_bench/scenarios/profiles/` of the installed package, a `prism.think_profile/v1` document:

```json
{
  "schema": "prism.think_profile/v1",
  "name": "example-gaps",
  "version": 1,
  "n": 200,
  "sources": [
    {
      "title": "Example Dataset",
      "creator": "Example Lab",
      "url": "https://huggingface.co/datasets/example/gaps",
      "revision": "0123456789abcdef0123456789abcdef01234567",
      "license": "MIT"
    }
  ],
  "quantiles": [[0.0, 0.05], [0.5, 5.4], [0.9, 18.8], [1.0, 120.0]]
}
```

`quantiles` lists `[p, seconds]` knots of the distribution of gaps, each two finite numbers: p starts at 0.0, ends at 1.0, and increases, and the seconds are above 0 and never decrease. A gap at a p between two knots has the log of its seconds linear in p. `n` counts the gaps the knots were taken from.

A tree profile is one `tree/<name>@<version>.json` file, a `prism.tree_profile/v1` document with the same `name`, `version`, and `sources`:

```json
{
  "schema": "prism.tree_profile/v1",
  "name": "example-repo",
  "version": 1,
  "sources": [
    {
      "title": "Example",
      "creator": "Example Lab",
      "url": "https://github.com/example/repo",
      "revision": "0123456789abcdef0123456789abcdef01234567",
      "license": "MIT"
    }
  ],
  "dirs_by_depth": [1, 2, 1],
  "parents_by_depth": [1, 1, 0],
  "files_per_dir": [[[2, 1]], [[0, 1], [3, 1]], [[2, 1]]],
  "kinds": {
    "py": {"count": 3, "zero": 1, "sizes": [[0.0, 300], [1.0, 900]]},
    "test": {"count": 1, "zero": 0, "sizes": [[0.0, 700], [1.0, 700]]},
    "text": {"count": 3, "zero": 0, "sizes": [[0.0, 40], [1.0, 400]]},
    "data": {"count": 0, "zero": 0, "sizes": []}
  }
}
```

`dirs_by_depth[d]` counts the directories at depth d, the root alone at depth 0, `parents_by_depth[d]` those of them that hold a directory, at least 1 and at most the directories at depth d or d + 1, and 0 at the last depth, and `files_per_dir[d]` lists `[k, n]` pairs, n directories that hold k files each, k increasing, n summing to `dirs_by_depth[d]`, with no more directories without files than parents. `kinds` gives `py`, `test`, `text`, and `data`, whose counts sum to the files of `files_per_dir`, each with `[p, bytes]` quantiles of the sizes of its files that are not empty, by the rule of think quantiles with whole bytes above 0, or none when every file is empty. The root holds a file, and the largest text file is at least 23 bytes, so the `.gitignore` can take its size.

An env profile adds `site_packages`, an object with the same four tables and `installer`, and its own tables need no root file or text file for a `.gitignore`.

A mix profile is one `mix/<name>@<version>.json` file, a `prism.mix_profile/v1` document with the same `name`, `version`, and `sources`:

```json
{
  "schema": "prism.mix_profile/v1",
  "name": "example-mix",
  "version": 1,
  "sources": [
    {
      "title": "Example Trajectories",
      "creator": "Example Lab",
      "url": "https://huggingface.co/datasets/example/trajectories",
      "revision": "0123456789abcdef0123456789abcdef01234567",
      "license": "MIT"
    }
  ],
  "calls": {"view": {"shell": 40}, "test": {"shell": 30}, "edit": {"shell": 20}}
}
```

`calls` maps at least one class to the calls of each `Via`, `shell`, each count at least 1.

A record profile is one `records/<name>@<version>.json` file, a `prism.record_profile/v1` document with the same `name`, `version`, and `sources`:

```json
{
  "schema": "prism.record_profile/v1",
  "name": "example-steps",
  "version": 1,
  "n": 5000,
  "sources": [
    {
      "title": "Example Trajectories",
      "creator": "Example Lab",
      "url": "https://huggingface.co/datasets/example/trajectories",
      "revision": "0123456789abcdef0123456789abcdef01234567",
      "license": "MIT"
    }
  ],
  "quantiles": [[0.0, 120], [0.5, 2400], [0.9, 9000], [1.0, 400000]]
}
```

`quantiles` lists `[p, bytes]` knots of the distribution of record lengths by the rule of think quantiles, with whole bytes above 0, and `n` counts the records they were taken from.

Each source gives its title, creator, URL, revision, and license: a dataset or repository at its 40-hex commit, or a package at its version with `sha256`, the sha256 of its file. The URL must be on `https://huggingface.co/`, `https://github.com/`, or `https://pypi.org/` and the license `MIT`, `BSD-3-Clause`, `Apache-2.0 OR BSD-2-Clause`, or `CC-BY-4.0`, the hosts and licenses reviewed; a source on another host or under another license adds them to `ProfileSource` in `prism_bench/scenarios/agent_profiles.py` in the change that ships it. The `name` holds no `@`, and the file name must be the `name` and `version` of the document. `think_profiles()`, `tree_profiles()`, `mix_profiles()`, and `record_profiles()` check each file of their kind when a process first reads them, and raise `ValueError` naming the first broken file and the field. A run that reads profiles while it checks its params, as `agent.session` and `swarm.eventlog` do, exits 2 with kind `validation`.

## How profiles are made and versioned

`python tools/derive_agent_profile.py NAME --out-dir DIR` rebuilds the profile `NAME` from its sources and writes `NAME@<version>.json` in `DIR/think`, `DIR/tree`, `DIR/mix`, or `DIR/records`, env profiles among the tree profiles, which is the shipped file byte for byte while the source stands at its revision. It needs network access. For a think, mix, or record profile it checks that the dataset still stands at the revision and license that `SOURCES` in the tool pins, before and after it reads the rows. The rows API answers some requests with a 5xx status or cuts an answer short, and serves them on a later try, so a request of a think, mix, or record profile that gets a 5xx status or an answer that ends early is tried again every 5 s, up to 10 tries in all. A repository's tree profile is counted from its tarball at the pinned commit, whose files, its license among them, never change. An env profile is counted from an install, and the tool checks that each wheel's license classifiers name the families of the license in `SOURCES`. It exits 2 when a dataset moved or changed its license, a wheel's classifiers name other licenses, or the file exists, and 4 when a fetch or an install fails.

A rebuild of an env profile gives the shipped file only with the interpreter that made it, called by its own path and not through a venv. `env-venv@1` was made by `/usr/local/bin/python3.12` of the official `python:3.12.16-slim` container image, CPython 3.12.16 with pip 25.0.1, the `installer` it names. From the root of this repository:

```bash
mkdir -p out
docker run --rm -v "$PWD:/src:ro" -v "$PWD/out:/out" -w /src python:3.12.16-slim sh -c 'pip install -q --root-user-action=ignore --disable-pip-version-check . && /usr/local/bin/python3.12 tools/derive_agent_profile.py env-venv --out-dir /out'
```

A released profile never changes: `test_released_profiles_frozen` in `tests/unit/test_think.py`, `tests/unit/test_reposhape.py`, and `tests/unit/test_agent_profiles.py` pins the sha256 of every file. A new derivation, from a moved revision or by a changed rule, is a new version in `SOURCES`, and the old versions stay installed. A `think_profile`, `tree_profile`, or `record_sizes` without `@<version>` takes the newest version, so pin `<name>@<version>` in a plan. Job ids hash the version a bare name takes, so once a newer version is installed, `prism report --plan` no longer finds the records of the jobs expanded before.
