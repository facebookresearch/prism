# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Derive a think, tree, mix, or record profile from the public sources that
`SOURCES` pins and write it as `<name>@<version>.json` in `<out-dir>/think`,
`<out-dir>/tree`, `<out-dir>/mix`, or `<out-dir>/records`, never over a file that
exists.

Usage: `python tools/derive_agent_profile.py NAME [--out-dir DIR]`, with network
access, through the proxy that `https_proxy` names if any. For a think, mix, or
record profile it checks that the dataset still stands at the pinned revision under the
pinned license before and after it reads the rows, and tries a fetch of the
dataset again while the server answers it with a 5xx status or the answer ends
early, up to `TRIES` tries.
A repository's tree profile reads its tarball at the pinned commit, whose files
never change. An env profile installs the pinned wheels into a new venv of the
interpreter that runs this tool, with its pip, and counts the venv, so it gives
the shipped file only when run by the interpreter that docs/agent-profiles.md
names, called by its own path. It prints `{"path", "sha256"}` of the file it
wrote. It exits 2 when the source moved or changed its license, a wheel's license
classifiers name another license, or the file exists, and 4 when a fetch or an
install fails.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import posixpath
import random
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from fractions import Fraction
from http.client import IncompleteRead
from importlib import metadata
from pathlib import Path
from time import sleep
from typing import Any, Literal, get_args
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

from prism_bench.scenarios.agent_profiles import (
    MixClass,
    MixProfile,
    ProfileSource,
    RecordProfile,
    Via,
)
from prism_bench.scenarios.reposhape import FileKind, TreeProfile
from prism_bench.scenarios.think import ThinkProfile

REPO = Path(__file__).resolve().parents[1]
PROFILES = REPO / "src/prism_bench/scenarios/profiles"
DATASETS = "https://huggingface.co/datasets/"
API = "https://huggingface.co/api/datasets/"
ROWS = "https://datasets-server.huggingface.co/rows"
GITHUB = "https://github.com/"
CODELOAD = "https://codeload.github.com/"
PYPI = "https://pypi.org/project/"
PAGE = 100
"""The most rows the rows API returns at once."""
TRIES = 10
"""The tries of a fetch that the server answers with a 5xx status or whose answer
ends early. The rows API answers some pages with 502 now and then, or cuts one
short, and serves them on a later try."""
RETRY_S = 5
"""The seconds between two tries of a fetch."""

OPENHANDS = ProfileSource(
    title="OpenHands Feedback Dataset",
    creator="All Hands AI",
    url=f"{DATASETS}OpenHands/openhands-feedback",
    revision="facf45600d625510b98222ec584a8c9ac59272a2",
    license="MIT",
)

SOURCES: dict[
    str,
    tuple[
        Literal["think", "tree", "env", "mix", "records"],
        int,
        tuple[ProfileSource, ...],
    ],
] = {
    "public-openhands": ("think", 1, (OPENHANDS,)),
    "repo-small": (
        "tree",
        1,
        (
            ProfileSource(
                title="pytest",
                creator="Holger Krekel and others",
                url=f"{GITHUB}pytest-dev/pytest",
                revision="08017d9ada4c72a7b6a78f7873c238070e24c982",
                license="MIT",
            ),
        ),
    ),
    "repo-medium": (
        "tree",
        1,
        (
            ProfileSource(
                title="SymPy",
                creator="SymPy Development Team",
                url=f"{GITHUB}sympy/sympy",
                revision="a1e6fd3993dae123441783a9f995527bb064932b",
                license="BSD-3-Clause",
            ),
        ),
    ),
    "repo-large": (
        "tree",
        1,
        (
            ProfileSource(
                title="Django",
                creator="Django Software Foundation and individual contributors",
                url=f"{GITHUB}django/django",
                revision="d26b2424437dabeeca94d7900b37d2df4410da0c",
                license="BSD-3-Clause",
            ),
        ),
    ),
    "env-venv": (
        "env",
        1,
        (
            ProfileSource(
                title="pip",
                creator="The pip developers",
                url=f"{PYPI}pip/24.3.1/",
                revision="24.3.1",
                sha256="3790624780082365f47549d032f3770eeb2b1e8bd1f7b2e02dace1afa361b4ed",
                license="MIT",
            ),
            ProfileSource(
                title="mpmath",
                creator="Fredrik Johansson",
                url=f"{PYPI}mpmath/1.3.0/",
                revision="1.3.0",
                sha256="a0b2b9fe80bbcd81a6647ff13108738cfb482d481d826cc0e02f5b35e5c88d2c",
                license="BSD-3-Clause",
            ),
            ProfileSource(
                title="pytest",
                creator="Holger Krekel and others",
                url=f"{PYPI}pytest/8.3.4/",
                revision="8.3.4",
                sha256="50e16d954148559c9a74109af1eaf0c945ba2d8f30f0a3d3335edde19788b6f6",
                license="MIT",
            ),
            ProfileSource(
                title="iniconfig",
                creator="Ronny Pfannschmidt and Holger Krekel",
                url=f"{PYPI}iniconfig/2.0.0/",
                revision="2.0.0",
                sha256="b6a85871a79d2e3b22d2d1b94ac2824226a63c6b741c88f7ae975f18b6778374",
                license="MIT",
            ),
            ProfileSource(
                title="packaging",
                creator="Donald Stufft",
                url=f"{PYPI}packaging/24.2/",
                revision="24.2",
                sha256="09abb1bccd265c01f4a3aa3f7a7db064b36514d2cba19a2f694fe6150451a759",
                license="Apache-2.0 OR BSD-2-Clause",
            ),
            ProfileSource(
                title="pluggy",
                creator="Holger Krekel",
                url=f"{PYPI}pluggy/1.5.0/",
                revision="1.5.0",
                sha256="44e1ad92c8ca002de6377e165f3e0f1be63266ab4d554740532335b9d75ea669",
                license="MIT",
            ),
        ),
    ),
    "bash-only": (
        "mix",
        1,
        (
            ProfileSource(
                title="SWE-smith-mini_swe_agent_plus-trajectories-66k",
                creator="Kwai-Klear",
                url=f"{DATASETS}Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k",
                revision="750b2c11239fd5e32f97e6cfb9bf80fb9a9a2983",
                license="MIT",
            ),
        ),
    ),
    "swe-agent-steps": (
        "records",
        1,
        (
            ProfileSource(
                title="SWE-agent-trajectories",
                creator="Nebius",
                url=f"{DATASETS}nebius/SWE-agent-trajectories",
                revision="68195a1450865274106246d0d0296a1d6807b88e",
                license="CC-BY-4.0",
            ),
        ),
    ),
}
"""The kind, the version to write, and the sources of each profile. A new
derivation of a released profile, from a moved revision or by a changed rule, is a
new version. A repository's license is the one its `LICENSE` holds at the pinned
commit, read when it was pinned. An env's sources are the PyPI projects of their
titles, each at version `revision` from the wheel with its `sha256`: pip, a test
runner and its dependencies, and the one dependency of SymPy, whose tree
`repo-medium` has. Each license is the one the wheel's license files state, whose
family `check_licenses` finds in the wheel's classifiers too."""

LICENSE_CLASSIFIERS = {
    "MIT License": "MIT",
    "BSD License": "BSD",
    "Apache Software License": "Apache",
}
"""The license family each license classifier of a wheel names, which is the first
part of the SPDX ids of the family, such as `BSD` of `BSD-3-Clause`."""

KNOTS = sorted(
    [Fraction(k, 100) for k in range(101)] + [Fraction(995, 1000), Fraction(999, 1000)]
)
"""The probabilities of a profile's quantiles: every hundredth, and 0.995 and 0.999,
which keep the log interpolation from drawing one line across the top 1%."""

HEAD_BYTES = 8192
"""The bytes of each file that `kind_of` reads."""

# The actions that are not tool calls: the agent's messages, its finish, and its
# state changes.
UNTIMED_ACTIONS = frozenset({"message", "finish", "change_agent_state", "system"})

TRAJECTORIES = 65994
"""The rows of the bash-only source at its pinned revision."""

SAMPLE_PAGES = 100
"""The pages of `SAMPLE_ROWS` rows that the bash-only profile reads, picked by the
seed `bash-only`."""

SAMPLE_ROWS = 20
"""The consecutive rows of each page that the bash-only profile reads."""

FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.MULTILINE | re.DOTALL)
"""A fenced block of an assistant message and its language, each fence at the start
of a line."""

SHELL_FENCES = ("", "bash", "sh")
"""The languages of the fenced blocks that count as shell calls."""


def fetch_json(url: str) -> Any:
    """Return the JSON document at `url`, trying again after `RETRY_S` s while the
    server answers with a 5xx status or the answer ends early, up to `TRIES`
    tries. Raises `OSError` naming the URL."""
    tries = 1
    while True:
        try:
            with urlopen(url, timeout=600) as response:
                return json.load(response)
        except (OSError, IncompleteRead) as err:
            server = isinstance(err, HTTPError) and err.code >= 500
            transient = server or isinstance(err, IncompleteRead)
            if not transient or tries == TRIES:
                raise OSError(f"fetch {url} failed: {err}") from err
        tries += 1
        sleep(RETRY_S)


def check_pin(source: ProfileSource) -> None:
    """Raise `ValueError` unless the dataset of `source` stands at its revision
    under its license."""
    dataset = source.url.removeprefix(DATASETS)
    head = fetch_json(API + dataset)
    if head["sha"] != source.revision:
        raise ValueError(
            f"source {dataset} moved from {source.revision} to {head['sha']}; pin "
            "the new revision in SOURCES and bump the version"
        )
    declared = head["cardData"]["license"]
    if declared.lower() != source.license.lower():
        raise ValueError(
            f"source {dataset} now declares {declared}, SOURCES says {source.license}"
        )


def page(source: ProfileSource, offset: int, length: int) -> Any:
    """Return the page of `length` rows of the train split of the dataset of
    `source` from row `offset`, with `num_rows_total`."""
    query = urlencode(
        {
            "dataset": source.url.removeprefix(DATASETS),
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": length,
        }
    )
    return fetch_json(f"{ROWS}?{query}")


def rows(source: ProfileSource) -> Iterator[dict[str, Any]]:
    """Yield every row of the train split of the dataset of `source`."""
    offset, total = 0, 1
    while offset < total:
        got = page(source, offset, PAGE)
        total = got["num_rows_total"]
        offset += PAGE
        yield from (r["row"] for r in got["rows"])


def think_gaps(trajectory: Sequence[dict[str, Any]]) -> list[float]:
    """Return the gaps in s from each observation to the agent's next tool call in
    one trajectory. Events without a timestamp are skipped. Any agent or user
    action ends the wait, so only the first action after an observation counts,
    and an action that is not a tool call gives no gap."""
    gaps = []
    seen: datetime | None = None
    for event in trajectory:
        if not event.get("timestamp"):
            continue
        at = datetime.fromisoformat(event["timestamp"])
        if event.get("source") == "agent" and event.get("action"):
            if seen is not None and event["action"] not in UNTIMED_ACTIONS:
                gaps.append((at - seen).total_seconds())
            seen = None
        elif event.get("observation") and event.get("source") in (
            "agent",
            "environment",
            None,
        ):
            seen = at
        elif event.get("source") == "user" and event.get("action"):
            seen = None
    return gaps


def nearest_rank(ordered: Sequence[float], p: Fraction) -> float:
    """Return the nearest-rank quantile at `p` of the sorted `ordered`."""
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)]


def think_profile(
    name: str, version: int, source: ProfileSource, gaps: list[float]
) -> ThinkProfile:
    """Return the profile of `gaps`: a quantile at each of `KNOTS`, to 6
    significant digits."""
    ordered = sorted(gaps)
    quantiles = [(float(p), float(f"{nearest_rank(ordered, p):.6g}")) for p in KNOTS]
    return ThinkProfile.model_validate(
        {
            "schema": "prism.think_profile/v1",
            "name": name,
            "version": version,
            "n": len(ordered),
            "sources": [source.model_dump()],
            "quantiles": quantiles,
        }
    )


def step_records(trajectory: Sequence[dict[str, Any]]) -> list[int]:
    """Return the length in bytes of each step of one SWE-agent trajectory as one
    JSON line: each `ai` message and the `user` message after it, if any, as
    `{"response": <ai text>, "observation": <user text or "">}` with no spaces and
    json's ASCII escapes, plus 1 for the newline."""
    lengths = []
    for m, after in zip(trajectory, [*trajectory[1:], None]):
        if m["role"] == "ai":
            observation = after["text"] if after and after["role"] == "user" else ""
            step = {"response": m["text"], "observation": observation}
            lengths.append(len(json.dumps(step, separators=(",", ":"))) + 1)
    return lengths


def record_profile(
    name: str, version: int, source: ProfileSource, lengths: list[int]
) -> RecordProfile:
    """Return the profile of `lengths`: a quantile at each of `KNOTS`."""
    ordered = sorted(lengths)
    return RecordProfile.model_validate(
        {
            "schema": "prism.record_profile/v1",
            "name": name,
            "version": version,
            "n": len(ordered),
            "sources": [source.model_dump()],
            "quantiles": [(float(p), int(nearest_rank(ordered, p))) for p in KNOTS],
        }
    )


def classify_shell(command: str) -> MixClass:
    """Return the class of the first command of `command`, the text before its
    first `&&`, `;`, or `||`, after a leading `cd <dir> &&`."""
    if cd := re.match(r"\s*cd\s[^;&|]*&&", command):
        command = command[cd.end() :]
    segment = re.split(r"&&|;|\|\|", command, maxsplit=1)[0].strip()
    words = segment.split()
    head = posixpath.basename(words[0]) if words else ""
    python = head in ("python", "python3")
    if head in ("cat", "head", "tail", "nl", "less") or re.match(r"sed\s+-n", segment):
        return "view"
    if head in ("grep", "rg", "egrep", "ag", "ack"):
        return "search"
    if head == "find":
        return "find"
    if head in ("ls", "tree", "pwd"):
        return "list"
    if head == "sed" and any(w.startswith("-i") for w in words):
        return "edit"
    script = "<<" in segment or "-c" in words
    if python and script and any(w in segment for w in ("write", "replace(", "open(")):
        return "edit"
    # The bash-only harness edits a file by reading its old text into a variable.
    if segment.startswith("old=$(cat"):
        return "edit"
    if head in ("echo", "printf") and ">" in segment:
        return "edit"
    if (python and "test" in segment) or head in ("pytest", "tox"):
        return "test"
    if python:
        return "run"
    if head == "git":
        return "git"
    return "other"


def bash_calls(messages: Sequence[dict[str, Any]]) -> list[MixClass]:
    """Return the class of each tool call of one bash-only trajectory: each fenced
    block of an assistant message in a shell language or none that holds more
    than white space."""
    return [
        classify_shell(block)
        for m in messages
        if m["role"] == "assistant"
        for language, block in FENCE.findall(m["content"])
        if language in SHELL_FENCES and block.strip()
    ]


def mix_calls(name: str, source: ProfileSource) -> Counter[tuple[MixClass, Via]]:
    """Return the tool calls of the mix profile `name` by class and `Via`: every
    call of the rows of `SAMPLE_PAGES` pages, picked by the seed `name`."""
    pages = random.Random(name).sample(range(TRAJECTORIES // SAMPLE_ROWS), SAMPLE_PAGES)
    messages = (
        r["row"]["messages"]
        for p in pages
        for r in page(source, p * SAMPLE_ROWS, SAMPLE_ROWS)["rows"]
    )
    return Counter((cls, "shell") for m in messages for cls in bash_calls(m))


def mix_profile(
    name: str,
    version: int,
    source: ProfileSource,
    calls: Counter[tuple[MixClass, Via]],
) -> MixProfile:
    """Return the mix profile of `calls`."""
    nested: dict[str, dict[str, int]] = {}
    for (cls, via), n in calls.items():
        nested.setdefault(cls, {})[via] = n
    return MixProfile.model_validate(
        {
            "schema": "prism.mix_profile/v1",
            "name": name,
            "version": version,
            "sources": [source.model_dump()],
            "calls": nested,
        }
    )


def kind_of(name: str, head: bytes, size: int) -> FileKind:
    """Return the kind of the file `name` of `size` bytes whose first bytes are
    `head`: `test` for a Python test module, `py` for any other `.py` file, `data`
    for a file whose head holds a NUL byte or is not UTF-8, and `text` for the
    rest."""
    if name.endswith(".py"):
        return "test" if name.startswith("test_") or name.endswith("_test.py") else "py"
    if b"\0" in head:
        return "data"
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as err:
        # A head cut from a longer file may end inside one multibyte sequence;
        # "unexpected end of data" is the only reason that can mean.
        cut = size > len(head) and err.reason == "unexpected end of data"
        return "text" if cut else "data"
    return "text"


def repo_files(source: ProfileSource) -> dict[str, tuple[FileKind, int]]:
    """Return the kind and size of every regular file of the repository of
    `source` at its revision, by path below the tarball's top directory. Symlinks
    are skipped. Raises `OSError` naming the URL when the fetch fails."""
    url = f"{source.url.replace(GITHUB, CODELOAD)}/tar.gz/{source.revision}"
    files: dict[str, tuple[FileKind, int]] = {}
    try:
        with (
            urlopen(url, timeout=600) as response,
            tarfile.open(fileobj=response, mode="r|gz") as tar,
        ):
            for member in tar:
                reader = tar.extractfile(member) if member.isfile() else None
                if reader is not None:
                    path = member.name.partition("/")[2]
                    head = reader.read(HEAD_BYTES)
                    kind = kind_of(posixpath.basename(path), head, member.size)
                    files[path] = (kind, member.size)
    except OSError as err:
        raise OSError(f"fetch {url} failed: {err}") from err
    return files


def tree_histograms(files: Mapping[str, tuple[FileKind, int]]) -> dict[str, Any]:
    """Return the depth tables and kinds of a tree profile of the tree that holds
    `files`, each path, relative to the root, mapped to its kind and size. The
    tree's directories are those that hold a file or a directory, as in git, and a
    directory's depth is its number of path parts. Each kind's sizes are 101
    nearest-rank quantiles of its files that are not empty."""
    holders = Counter(posixpath.dirname(path) for path in files)
    dirs = {""}
    for directory in holders:
        while directory not in dirs:
            dirs.add(directory)
            directory = posixpath.dirname(directory)
    depth = {d: d.count("/") + 1 if d else 0 for d in dirs}
    parents = {posixpath.dirname(d) for d in dirs if d}
    last = max(depth.values())
    kinds = {}
    for kind in get_args(FileKind):
        sizes = sorted(size for k, size in files.values() if k == kind)
        nonzero = [size for size in sizes if size > 0]
        knots = [Fraction(i, 100) for i in range(101)] if nonzero else []
        kinds[kind] = {
            "count": len(sizes),
            "zero": len(sizes) - len(nonzero),
            "sizes": [(float(p), nearest_rank(nonzero, p)) for p in knots],
        }
    return {
        "dirs_by_depth": [sum(depth[d] == n for d in dirs) for n in range(last + 1)],
        "parents_by_depth": [
            sum(depth[d] == n for d in parents) for n in range(last + 1)
        ],
        "files_per_dir": [
            sorted(Counter(holders[d] for d in dirs if depth[d] == n).items())
            for n in range(last + 1)
        ],
        "kinds": kinds,
    }


def run(command: list[str]) -> None:
    """Run `command`. Raises `OSError` naming it, its exit code, and its last line
    of stderr when it fails."""
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode:
        last = (done.stderr.strip().splitlines() or [""])[-1]
        raise OSError(f"{shlex.join(command)} exited {done.returncode}: {last}")


def install_env(sources: Sequence[ProfileSource], prefix: Path) -> str:
    """Install the wheels of `sources` into a new venv at `prefix` of this
    interpreter, with its pip, and return the installer, `pip <version>, CPython
    <version>`. Raises `OSError` when a command fails."""
    run([sys.executable, "-m", "venv", "--without-pip", str(prefix)])
    requirements = prefix.parent / "requirements.txt"
    requirements.write_text(
        "".join(f"{s.title}=={s.revision} --hash=sha256:{s.sha256}\n" for s in sources)
    )
    # --isolated keeps the user's pip configuration, a user install among it, out.
    run(
        [
            *(sys.executable, "-m", "pip", "--isolated"),
            *("--python", str(prefix / "bin" / "python"), "install", "--no-deps"),
            *("--only-binary", ":all:", "--require-hashes", "--quiet"),
            *("--disable-pip-version-check", "-r", str(requirements)),
        ]
    )
    return f"pip {metadata.version('pip')}, CPython {platform.python_version()}"


def check_licenses(sources: Sequence[ProfileSource], site: Path) -> None:
    """Raise `ValueError` unless the license classifiers of each package of
    `sources` installed in `site` name the families of its license."""
    by_title = {s.title: s for s in sources}
    for dist in metadata.distributions(path=[str(site)]):
        source = by_title[dist.metadata["Name"]]
        declared = sorted(
            c.rpartition(" :: ")[2]
            for c in dist.metadata.get_all("Classifier", [])
            if c.startswith("License :: ")
        )
        families = {term.split("-")[0] for term in source.license.split(" OR ")}
        if {LICENSE_CLASSIFIERS.get(c) for c in declared} != families:
            raise ValueError(
                f"source {source.title} declares {', '.join(declared) or 'no license'}"
                f", SOURCES says {source.license}"
            )


def local_files(top: Path) -> dict[str, tuple[FileKind, int]]:
    """Return the kind and size of every regular file under `top`, by path relative
    to it. Symlinks are skipped and never followed, so no file counts twice."""
    files: dict[str, tuple[FileKind, int]] = {}
    for directory, _, names in os.walk(top):
        for name in names:
            path = Path(directory, name)
            if not path.is_symlink():
                with path.open("rb") as f:
                    head = f.read(HEAD_BYTES)
                size = path.stat().st_size
                files[path.relative_to(top).as_posix()] = (
                    kind_of(name, head, size),
                    size,
                )
    return files


def env_tables(prefix: Path, site: Path, installer: str) -> dict[str, Any]:
    """Return the tables of an env profile of the environment at `prefix`: those
    of its files outside its site-packages directory `site`, and as
    `site_packages` those of the files in it, with `installer`. A directory left
    with no file, such as `lib` of a venv, is not counted."""
    inside = f"{site.relative_to(prefix).as_posix()}/"
    files = local_files(prefix)
    rest = {p: v for p, v in files.items() if not p.startswith(inside)}
    packages = {
        p.removeprefix(inside): v for p, v in files.items() if p.startswith(inside)
    }
    site_packages = tree_histograms(packages) | {"installer": installer}
    return tree_histograms(rest) | {"site_packages": site_packages}


def derive(name: str, out_dir: Path) -> Path:
    """Derive the profile `name` of `SOURCES` from its sources, write it as sorted,
    indented JSON under `out_dir`, and return its path. Raises `ValueError` before
    any fetch when the file exists, since a released profile never changes."""
    kind, version, sources = SOURCES[name]
    path = out_dir / ("tree" if kind == "env" else kind) / f"{name}@{version}.json"
    if path.exists():
        raise ValueError(
            f"profile {name}@{version} exists; released profiles never change; set "
            f"version {version + 1} in SOURCES"
        )
    profile: ThinkProfile | TreeProfile | MixProfile | RecordProfile
    if kind == "think":
        (source,) = sources
        # The rows API serves only the newest revision, so the pin of a dataset holds
        # for its rows only when it holds both before and after they are read.
        check_pin(source)
        gaps = [g for row in rows(source) for g in think_gaps(row["trajectory"])]
        check_pin(source)
        profile = think_profile(name, version, source, gaps)
    elif kind == "mix":
        (source,) = sources
        check_pin(source)
        calls = mix_calls(name, source)
        check_pin(source)
        profile = mix_profile(name, version, source, calls)
    elif kind == "records":
        (source,) = sources
        check_pin(source)
        lengths = [n for row in rows(source) for n in step_records(row["trajectory"])]
        check_pin(source)
        profile = record_profile(name, version, source, lengths)
    else:
        if kind == "tree":
            (source,) = sources
            tables = tree_histograms(repo_files(source))
        else:
            # The bytecode and scripts of an install hold its path, so a path of
            # one length on every host gives the files the same sizes.
            with tempfile.TemporaryDirectory(prefix="prism-env-", dir="/tmp") as tmp:
                prefix = Path(tmp, "env")
                installer = install_env(sources, prefix)
                site = next(prefix.glob("lib/python3.*/site-packages"))
                check_licenses(sources, site)
                tables = env_tables(prefix, site, installer)
        header = {"schema": "prism.tree_profile/v1", "name": name, "version": version}
        sources_doc = [s.model_dump() for s in sources]
        profile = TreeProfile.model_validate(header | {"sources": sources_doc} | tables)
    doc = profile.model_dump(mode="json", by_alias=True, exclude_none=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="derive_agent_profile.py")
    parser.add_argument("name", choices=sorted(SOURCES))
    parser.add_argument("--out-dir", type=Path, default=PROFILES)
    args = parser.parse_args(argv)
    try:
        path = derive(args.name, args.out_dir)
    except ValueError as err:
        parser.exit(2, f"derive_agent_profile.py: {err}\n")
    except OSError as err:
        parser.exit(4, f"derive_agent_profile.py: {err}\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(json.dumps({"path": str(path), "sha256": digest}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
