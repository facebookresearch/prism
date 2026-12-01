# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""RepoShape, trees with the shape of a public repository or Python environment:
the tree profiles, each a tree's directories and file counts by depth and its file
sizes by kind, `repo_shape`, the seeded layout of a profile's tree and, for text
content, valid Python and what tools find in it, `build_repo`, which writes it,
`load_repo_manifest`, which checks a built one before a run reuses it, and
`import_probe`, a program that imports an env tree's modules and reports what it
loaded and the compiled modules it read."""

from __future__ import annotations

import functools
import hashlib
import itertools
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)

from prism_bench.errors import ErrorKind, UsageError
from prism_bench.scenarios.agent_profiles import (
    PROFILE_DIR,
    Profile,
    check_quantiles,
    read_profiles,
    size_at,
)
from prism_bench.scenarios.workflow import (
    Content,
    TreeManifest,
    check_listing,
    read_manifest,
    write_tree,
)
from prism_bench.storage.buffers import AlignedBuffer, seeded_bytes

REPOSHAPE_VERSION: Final = 2
"""The rules by which a tree profile and a seed give a tree. A change to the tree
that any profile and seed give raises it."""

TREE_PROFILE_DIR = PROFILE_DIR / "tree"
"""The tree profiles installed with PRISM, one `<name>@<version>.json` file each."""

SITE_PACKAGES: Final = "lib/python3/site-packages"
"""Where an env tree holds its site-packages, the directory Python imports its
packages from."""

FileKind = Literal["py", "test", "text", "data"]
NAMES: Final[dict[FileKind, str]] = {
    "py": "{}m{:04d}.py",
    "test": "test_{}m{:04d}.py",
    "text": "{}t{:04d}.txt",
    "data": "{}x{:04d}.dat",
}
"""The file name of each kind, with the letter of its part of an env tree, numbered
from 0 in each directory."""

GITIGNORE: Final = "__pycache__/\n*.py[cod]\n"
"""The two lines of the root's `.gitignore` of a text tree, before its padding,
which hide Python's bytecode from git. The `.gitignore` of every tree is at least
this long."""

TOKEN_COUNTS: Final = (0, 0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55)
"""How many files of a text tree hold each of its search tokens, at most."""

WORDS: Final = ("alfa", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel")
"""The words of the lines of a text tree's text files."""

TEXT_ALPHABET: Final = (
    b"abcdefghijklmnoprstuvwxyABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_. \n"
)
"""The 64 characters of `text_stream`, which leave out `q` and `z`, so no search
token occurs in it."""

Role = Literal["gitignore", "init"] | FileKind
"""What a file of a text tree holds: its kind, or the `.gitignore` or an
`__init__.py`."""


class KindSizes(BaseModel):
    """The files of one kind: how many, how many of them are empty, and `[p,
    bytes]` quantiles of the sizes of the others, none when all are empty."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    count: NonNegativeInt
    zero: NonNegativeInt
    sizes: tuple[tuple[float, PositiveInt], ...]

    @model_validator(mode="after")
    def _sizes(self) -> KindSizes:
        if self.zero > self.count:
            raise ValueError("zero must not exceed count")
        if self.zero == self.count:
            if self.sizes:
                raise ValueError("sizes must be empty when every file is empty")
        else:
            check_quantiles(self.sizes, "bytes")
        return self

    def grid(self) -> list[int]:
        """Return the size of each file: 0 for each empty one, and for the other m
        the quantile at p (i + 0.5) / m for i from 0, with the log of the bytes
        linear in p between two knots, rounded. So every seed gives the same
        sizes."""
        m = self.count - self.zero
        return [0] * self.zero + [
            round(size_at(self.sizes, (i + 0.5) / m)) for i in range(m)
        ]


class TreeSection(BaseModel):
    """The tables of one directory tree. At each depth d, the root at depth 0,
    `dirs_by_depth[d]` counts the directories, `parents_by_depth[d]` those of them
    that hold a directory, and `files_per_dir[d]` lists `[k, n]` pairs, n
    directories that hold k files each, k increasing. `kinds` gives the files of
    each kind: `py` Python modules, `test` Python test modules, `text` other text,
    and `data` binary files."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    dirs_by_depth: tuple[PositiveInt, ...] = Field(min_length=1)
    parents_by_depth: tuple[NonNegativeInt, ...]
    files_per_dir: tuple[tuple[tuple[NonNegativeInt, PositiveInt], ...], ...]
    kinds: dict[FileKind, KindSizes]

    @model_validator(mode="after")
    def _tables(self) -> TreeSection:
        dirs, parents = self.dirs_by_depth, self.parents_by_depth
        if (
            dirs[0] != 1
            or len(parents) != len(dirs)
            or len(self.files_per_dir) != len(dirs)
            or parents[-1] != 0
        ):
            raise ValueError(
                "depth tables must have one entry per depth, one root, and no "
                "parents at the last depth"
            )
        for d, counts in enumerate(self.files_per_dir):
            if d + 1 < len(dirs) and not 1 <= parents[d] <= min(dirs[d], dirs[d + 1]):
                raise ValueError(
                    f"depth {d} has {parents[d]} parents for {dirs[d + 1]} "
                    "subdirectories"
                )
            if sum(n for _, n in counts) != dirs[d]:
                raise ValueError(
                    f"depth {d} lists {sum(n for _, n in counts)} directories, "
                    f"dirs_by_depth says {dirs[d]}"
                )
            if any(a >= b for (a, _), (b, _) in itertools.pairwise(counts)):
                raise ValueError(f"depth {d} file counts must increase")
            # Git keeps no empty directory, so one without files holds a directory.
            empty = sum(n for k, n in counts if k == 0)
            if empty > parents[d]:
                raise ValueError(
                    f"depth {d} has {empty} directories with no files but "
                    f"{parents[d]} parents"
                )
        if set(self.kinds) != set(get_args(FileKind)):
            raise ValueError("kinds must list py, test, text, and data")
        files = sum(k * n for counts in self.files_per_dir for k, n in counts)
        if sum(s.count for s in self.kinds.values()) != files:
            raise ValueError(
                f"kinds count {sum(s.count for s in self.kinds.values())} files, "
                f"files_per_dir {files}"
            )
        return self


class SitePackages(TreeSection):
    """The site-packages directory of an env profile, as a tree of its own, and
    `installer`, the pip and CPython that installed its packages."""

    installer: str = Field(min_length=1)


class TreeProfile(Profile, TreeSection):
    """A tree profile, the `prism.tree_profile/v1` document of a repository's
    tree, or of a Python environment's when `site_packages` is set. An env
    profile's own tables are those of the environment without its
    site-packages."""

    schema_: Literal["prism.tree_profile/v1"] = Field(alias="schema")
    site_packages: SitePackages | None = None

    @model_validator(mode="after")
    def _gitignore(self) -> TreeProfile:
        largest_text = max(self.kinds["text"].grid(), default=0)
        if self.site_packages is None and (
            self.files_per_dir[0][0][0] == 0 or largest_text < len(GITIGNORE)
        ):
            raise ValueError(
                f".gitignore needs a root file and a text file of at least "
                f"{len(GITIGNORE)} bytes"
            )
        return self


@functools.cache
def tree_profiles() -> dict[str, TreeProfile]:
    """Return the installed tree profiles by `<name>@<version>`, in name and
    version order, read once per process from `TREE_PROFILE_DIR` by
    `read_profiles`, which names the first broken file."""
    return read_profiles(TREE_PROFILE_DIR, TreeProfile)


@dataclass(frozen=True)
class Module:
    """A module of a text tree that other modules may import: its import name, its
    path, and the 1-based line of its `EDIT_SLOT`, which `edit_line` rewrites."""

    dotted: str
    path: str
    slot_line: int


@dataclass(frozen=True)
class Suite:
    """A test module of a text tree with at least one test: its import name and
    how many tests it runs, each of which passes."""

    dotted: str
    tests: int


@dataclass(frozen=True)
class Token:
    """A search token of a text tree and each `(path, line)` that holds it, by its
    1-based line, in manifest order, none for a token planted nowhere."""

    name: str
    hits: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class RepoText:
    """The text content of a tree: the bytes of each file in manifest order, and
    what tools find in them: the modules other modules may import, the test
    modules, and the search tokens."""

    files: tuple[bytes, ...]
    modules: tuple[Module, ...]
    suites: tuple[Suite, ...]
    tokens: tuple[Token, ...]


@dataclass(frozen=True)
class RepoShape:
    """The tree of the tree profile `profile`, `<name>@<version>`, for `seed`:
    every directory, the root `""` first, in creation order, every file as
    `(path, size)` in manifest order, each path relative to the root, and its
    text, None for binary content. `env` names the env profile whose modules the
    text's modules import, if any."""

    profile: str
    seed: int
    dirs: tuple[str, ...]
    files: tuple[tuple[str, int], ...]
    text: RepoText | None
    env: str | None

    @property
    def content(self) -> Content:
        return "binary" if self.text is None else "text"


def repo_shape(
    profile: str, seed: int, content: Content = "binary", env: str | None = None
) -> RepoShape:
    """Return the tree of the installed tree profile `profile`,
    `<name>@<version>`, for `seed`, with text when `content` is `text`, or raise
    `UsageError` (kind `validation`, exit 2) when the profile or `env` is not
    installed, `env` is not an env profile, or `env` is given for binary content
    or an env profile.

    The tree holds exactly the profile's directories and file counts at each depth
    and its files of each kind. The seed decides which directory holds which
    subdirectories, how many files, and which file gets which kind and size.
    Directories are `p000`, `p001`, and so on, under each parent, the root's first
    file is `.gitignore`, and the first Python module of every other directory is
    its `__init__.py`. Paths and sizes do not depend on `content` or `env`.

    An env profile's tree has two parts, each laid out the same way with its own
    draws but no `.gitignore`: the environment without its site-packages at the
    root, with directories `r000` and so on and files named `rm0000.py`,
    `test_rm0000.py`, `rt0000.txt`, and `rx0000.dat`, and its site-packages at
    `SITE_PACKAGES`, with `e` in place of `r`.

    Text content fills every file but the data files with valid Python, passing
    unittest modules, lines of words, or `.gitignore` lines, plants the search
    tokens in comment lines, and lists the importable modules, the test modules,
    and each token's lines in the shape's `text`. Each part of an env tree is
    filled on its own, and the modules of its site-packages import as named
    below `SITE_PACKAGES`. With `env`, about half the modules also import a
    module of the site-packages of `repo_shape(env, seed, "text")`."""
    tree = _tree(profile)
    imports: list[str] = []
    if env is not None:
        if content != "text" or tree.site_packages is not None:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"env takes a text tree of a repo profile; {profile} with "
                f"{content} content is not one",
            )
        if _tree(env).site_packages is None:
            raise UsageError(
                ErrorKind.VALIDATION,
                f"env {env} is a repo profile; env takes an env profile",
            )
        env_text = repo_shape(env, seed, "text").text
        assert env_text is not None
        imports = [
            m.dotted for m in env_text.modules if m.path.startswith(f"{SITE_PACKAGES}/")
        ]
    key = f"{seed}:{profile}"
    parts: list[tuple[TreeSection, str, str, str]] = [
        (tree, key, "", "p" if tree.site_packages is None else "r")
    ]
    if tree.site_packages is not None:
        parts.append((tree.site_packages, f"{key}:e", SITE_PACKAGES, "e"))
    dirs: list[str] = []
    files: list[tuple[str, int]] = []
    texts = []
    for section, part_key, mount, letter in parts:
        if mount:
            dirs += ["lib", "lib/python3"]  # the parents of SITE_PACKAGES
        part_dirs, part_files, roles = _part(section, part_key, mount, letter)
        dirs += part_dirs
        files += part_files
        if content == "text":
            texts.append(_text(part_key, part_files, roles, imports))
    text = None
    if texts:
        text = RepoText(
            tuple(f for t in texts for f in t.files),
            tuple(m for t in texts for m in t.modules),
            tuple(s for t in texts for s in t.suites),
            tuple(k for t in texts for k in t.tokens),
        )
    return RepoShape(profile, seed, tuple(dirs), tuple(files), text, env)


def _tree(profile: str) -> TreeProfile:
    """Return the installed tree profile `profile`, or raise `UsageError` (kind
    `validation`, exit 2) naming the installed ones."""
    tree = tree_profiles().get(profile)
    if tree is None:
        raise UsageError(
            ErrorKind.VALIDATION,
            f"tree profile {profile} is not installed; installed: "
            f"{', '.join(tree_profiles()) or 'none'}",
        )
    return tree


def _part(
    section: TreeSection, key: str, mount: str, letter: str
) -> tuple[list[str], list[tuple[str, int]], list[Role]]:
    """Return the directories, the files as `(path, size)`, and the files' roles
    of the tree of `section` drawn by `key` and placed at `mount`, with
    directories named by `letter`. A repository's tree, `p`, begins with its
    `.gitignore`, and an env's file names begin with `letter`."""
    repo = letter == "p"
    part_dirs, depths, subdirs = _directories(section, key, letter)
    slots = _slots(section, key, depths, subdirs)
    kinds, sizes = _kinds_and_sizes(section, key, repo)
    dirs = [f"{mount}/{d}".strip("/") for d in part_dirs]
    files = []
    roles: list[Role] = []
    packages = {0}
    numbers: Counter[tuple[int, FileKind]] = Counter()
    for i, (d, kind, size) in enumerate(zip(slots, kinds, sizes, strict=True)):
        if repo and i == 0:
            name = ".gitignore"
            roles.append("gitignore")
        elif kind == "py" and d not in packages:
            packages.add(d)
            name = "__init__.py"
            roles.append("init")
        else:
            name = NAMES[kind].format("" if repo else letter, numbers[d, kind])
            numbers[d, kind] += 1
            roles.append(kind)
        files.append((f"{dirs[d]}/{name}".lstrip("/"), size))
    return dirs, files, roles


def _directories(
    tree: TreeSection, key: str, letter: str
) -> tuple[list[str], list[int], list[int]]:
    """Return the path, depth, and subdirectory count of each directory of
    `tree`'s tree, in creation order: depth by depth, and under each parent in
    creation order, named `<letter>000`, `<letter>001`, and so on."""
    dirs, depths, subdirs = [""], [0], [0]
    level = [0]
    for d in range(1, len(tree.dirs_by_depth)):
        rng = random.Random(f"{key}:dirs:{d}")
        chosen = sorted(rng.sample(level, tree.parents_by_depth[d - 1]))
        children = dict.fromkeys(chosen, 1)
        # A directory with more subdirectories draws more of the rest, which gives
        # the heavy-tailed fan-out of real trees.
        for _ in range(tree.dirs_by_depth[d] - len(chosen)):
            weights = [children[p] for p in chosen]
            children[rng.choices(chosen, weights=weights)[0]] += 1
        level = []
        for p in chosen:
            subdirs[p] = children[p]
            for j in range(children[p]):
                level.append(len(dirs))
                dirs.append(f"{dirs[p]}/{letter}{j:03d}".lstrip("/"))
                depths.append(d)
                subdirs.append(0)
    return dirs, depths, subdirs


def _slots(
    tree: TreeSection, key: str, depths: list[int], subdirs: list[int]
) -> list[int]:
    """Return the directory of each file of `tree`'s tree, by creation index. At
    each depth the counts of no files go to directories that hold a subdirectory,
    since a leaf without files would not be kept, and the others to the rest in
    creation order."""
    file_counts = [0] * len(depths)
    for d, counts in enumerate(tree.files_per_dir):
        rng = random.Random(f"{key}:files:{d}")
        at_depth = [i for i, depth in enumerate(depths) if depth == d]
        nonzero = [k for k, n in counts for _ in range(n) if k > 0]
        parents = [i for i in at_depth if subdirs[i] > 0]
        rng.shuffle(parents)
        empty = tree.dirs_by_depth[d] - len(nonzero)
        rest = sorted(parents[empty:] + [i for i in at_depth if subdirs[i] == 0])
        rng.shuffle(nonzero)
        for i, k in zip(rest, nonzero, strict=True):
            file_counts[i] = k
    return [i for i, k in enumerate(file_counts) for _ in range(k)]


def _kinds_and_sizes(
    tree: TreeSection, key: str, gitignore: bool
) -> tuple[list[FileKind], list[int]]:
    """Return the kind and size of each file of `tree`'s tree, in manifest order.
    With `gitignore`, the first file, the root's `.gitignore`, is a text file of at
    least `len(GITIGNORE)` bytes, swapped with the first text file, then with the
    next text file large enough."""
    kinds: list[FileKind] = [
        kind for kind in get_args(FileKind) for _ in range(tree.kinds[kind].count)
    ]
    random.Random(f"{key}:kinds").shuffle(kinds)
    if gitignore:
        first_text = kinds.index("text")
        kinds[0], kinds[first_text] = kinds[first_text], kinds[0]
    sizes = [0] * len(kinds)
    for kind in get_args(FileKind):
        grid = tree.kinds[kind].grid()
        random.Random(f"{key}:sizes:{kind}").shuffle(grid)
        of_kind = [i for i, k in enumerate(kinds) if k == kind]
        for i, size in zip(of_kind, grid, strict=True):
            sizes[i] = size
    if gitignore and sizes[0] < len(GITIGNORE):
        j = next(
            j
            for j, k in enumerate(kinds)
            if j > 0 and k == "text" and sizes[j] >= len(GITIGNORE)
        )
        sizes[0], sizes[j] = sizes[j], sizes[0]
    return kinds, sizes


def _text(
    key: str, files: list[tuple[str, int]], roles: list[Role], imports: list[str]
) -> RepoText:
    """Return the text of the files of a tree, each `(path, size)` in manifest
    order with its role, and what tools find in it. About half of its modules also
    import one of `imports`, the modules of an env.

    A file holds its core, then one line `# <token>` per search token it holds,
    then comment lines that fill it to its size, so it stays valid Python. Search
    token t is `zq` and 8 hex digits, in `TOKEN_COUNTS[t]` files, or as many as
    have room left, so tokens 0 and 1 are in none. Data files hold a NUL byte,
    which makes tools treat them as binary, then seeded bytes, and no token. Of
    the others, only comment lines hold `zq`, so no token reaches bytecode."""
    tokens = [
        "zq" + hashlib.blake2b(f"{key}:token:{t}".encode(), digest_size=4).hexdigest()
        for t in range(len(TOKEN_COUNTS))
    ]
    held: list[list[str]] = [[] for _ in files]
    # A token line per 256 bytes at most leaves most of a file to its core.
    room_for = [
        0 if role == "data" else size // 256 for (_, size), role in zip(files, roles)
    ]
    rng = random.Random(f"{key}:tokens")
    for token, count in zip(tokens, TOKEN_COUNTS):
        free = [i for i, n in enumerate(room_for) if n > len(held[i])]
        for i in rng.sample(free, min(count, len(free))):
            held[i].append(token)
    rooms = [size - len(_token_lines(h)) for (_, size), h in zip(files, held)]
    cores, modules, asserts = _modules(key, files, roles, rooms, imports)
    suites = []
    targets = list(asserts)
    for i, ((path, _), role) in enumerate(zip(files, roles)):
        if role == "test" and targets:
            rng = random.Random(f"{key}:test:{path}")
            cores[i], tests = _suite(rng.choice(targets), asserts, rooms[i])
            if tests:
                suites.append(Suite(_dotted(path), tests))
        elif role == "text":
            cores[i] = _words(random.Random(f"{key}:text:{path}"), rooms[i])
        elif role == "gitignore":
            cores[i] = GITIGNORE
    texts = []
    hits: dict[str, list[tuple[str, int]]] = {token: [] for token in tokens}
    for i, ((path, size), role) in enumerate(zip(files, roles)):
        if role == "data":
            rng = random.Random(f"{key}:data:{path}")
            texts.append(b"\0" + seeded_bytes(rng, size - 1) if size else b"")
            continue
        last = cores[i].count("\n")
        for k, token in enumerate(held[i], start=1):
            hits[token].append((path, last + k))
        body = cores[i] + _token_lines(held[i])
        texts.append((body + _padding(size - len(body))).encode())
    return RepoText(
        tuple(texts),
        tuple(modules),
        tuple(suites),
        tuple(Token(t, tuple(hits[t])) for t in tokens),
    )


def _token_lines(tokens: list[str]) -> str:
    return "".join(f"# {token}\n" for token in tokens)


def _dotted(path: str) -> str:
    # A directory without an __init__.py imports as a namespace package (PEP 420).
    module = path.removeprefix(f"{SITE_PACKAGES}/").removesuffix(".py")
    return module.replace("/", ".")


def _modules(
    key: str,
    files: list[tuple[str, int]],
    roles: list[Role],
    rooms: list[int],
    imports: list[str],
) -> tuple[list[str], list[Module], dict[str, list[tuple[str, str, int]]]]:
    """Return the core of each file, the modules other modules may import, and the
    tests of each such module, `(name, expression, value)`.

    In manifest order, each Python module that is not an `__init__.py` imports up
    to 2 earlier such modules, so the imports never form a cycle, and with even
    odds one of `imports`, then holds an `EDIT_SLOT` line, then as many pairs of a
    `VALUE_<j>` and a function `f_<j>` as fit in its room. One whose lines up to
    `EDIT_SLOT` do not fit holds no core, and no module imports it."""
    cores = [""] * len(files)
    modules = []
    asserts: dict[str, list[tuple[str, str, int]]] = {}
    for i, ((path, _), role) in enumerate(zip(files, roles)):
        if role != "py":
            continue
        rng = random.Random(f"{key}:mod:{path}")
        dotted = _dotted(path)
        earlier = list(asserts)
        deps = rng.sample(earlier, min(rng.randrange(3), len(earlier)))
        lines = [f'"""Seeded module {dotted}."""\n']
        lines += [f"import {dep}\n" for dep in deps]
        if imports and rng.randrange(2):
            lines.append(f"import {rng.choice(imports)}\n")
        lines.append(edit_line(rng.getrandbits(32)).decode())
        core = "".join(lines)
        if len(core) > rooms[i]:
            continue
        tests = []
        for j in itertools.count():
            value = rng.randrange(1_000_000)
            a, b = rng.randrange(2, 100), rng.randrange(100)
            pair = f"VALUE_{j} = {value}\ndef f_{j}(x):\n    return x * {a} + {b}\n"
            if len(core) + len(pair) > rooms[i]:
                break
            core += pair
            tests += [
                (f"value_{j}", f"VALUE_{j}", value),
                (f"f_{j}", f"f_{j}(3)", 3 * a + b),
            ]
        cores[i] = core
        modules.append(Module(dotted, path, len(lines)))
        asserts[dotted] = tests
    return cores, modules, asserts


def _suite(
    target: str, asserts: dict[str, list[tuple[str, str, int]]], room: int
) -> tuple[str, int]:
    """Return the core of a test module of `target`, a unittest case with as many
    of its tests as fit in `room`, and their count, or `("", 0)` when none fits.
    No test reads `EDIT_SLOT`, so no edit changes a test's outcome."""
    head = (
        f'"""Seeded tests of {target}."""\nimport unittest\nimport {target} as t\n'
        "\n\nclass T(unittest.TestCase):\n"
    )
    core, tests = head, 0
    for name, expression, value in asserts[target]:
        test = f"    def test_{name}(self):\n        self.assertEqual(t.{expression}, {value})\n"
        if len(core) + len(test) > room:
            break
        core += test
        tests += 1
    return (core, tests) if tests else ("", 0)


def _words(rng: random.Random, room: int) -> str:
    """Return lines of 3 to 8 `WORDS`, as many as fit in `room`."""
    core = ""
    while True:
        line = " ".join(rng.choices(WORDS, k=rng.randrange(3, 9))) + "\n"
        if len(core) + len(line) > room:
            return core
        core += line


def _padding(size: int) -> str:
    """Return `size` bytes of comment lines, each `#` and `-` up to 72 bytes, and a
    lone newline when one byte is left."""
    lines = []
    while size > 0:
        width = min(size, 72)
        lines.append("#" + "-" * (width - 2) + "\n" if width > 1 else "\n")
        size -= width
    return "".join(lines)


def edit_line(value: int) -> bytes:
    """Return the `EDIT_SLOT` line of a module of a text tree holding the 32-bit
    `value` in 8 hex digits, as long as the line it replaces, so an edit moves no
    other byte of the file."""
    return f'EDIT_SLOT = "{value:08x}"\n'.encode()


def import_probe(shape: RepoShape) -> tuple[str, bytes]:
    """Return a program that imports every module of the site-packages of the env
    tree `shape`, of text content, then prints how many modules it holds under
    their top-level names and the sum of their `EDIT_SLOT` values, a package's 0,
    and the last line it prints when it loads the text of `shape`. Under a bytecode
    cache prefix (`sys.pycache_prefix`), its interpreter first prints a line for each
    compiled module of the site-packages that it reads, `<path> <size> <crc>` with the
    compiled file's path below its site-packages mirror and the CRC-32 in 8 lowercase
    hex digits, or `<path> error <errno name>` for a read that raised, and writes a
    compiled module of the site-packages only after its read raised ENOENT."""
    assert shape.text is not None
    texts = dict(zip((path for path, _ in shape.files), shape.text.files))
    modules = [m for m in shape.text.modules if m.path.startswith(f"{SITE_PACKAGES}/")]
    loaded = set()
    for m in modules:
        parts = m.dotted.split(".")
        loaded |= {".".join(parts[:k]) for k in range(1, len(parts) + 1)}
    total = sum(
        int(texts[m.path].splitlines()[m.slot_line - 1].split(b'"')[1], 16)
        for m in modules
    )
    tops = sorted({m.dotted.partition(".")[0] for m in modules})
    program = (
        "import sys\n"
        "if sys.pycache_prefix:\n"
        "    import errno as _errno\n"
        "    import os as _os\n"
        "    import zlib as _zlib\n"
        "    _site = _os.path.abspath(\n"
        "        _os.environ['PYTHONPATH'].split(_os.pathsep)[-1]\n"
        "    ) + '/'\n"
        # Reuse PathFinder's startup loader to avoid stdlib .pyc I/O under the prefix.
        "    _loader = sys.modules['_frozen_importlib_external'].SourceFileLoader\n"
        "    _get_data = _loader.get_data\n"
        "    _set_data = _loader.set_data\n"
        "    _missing = set()\n"
        "    def _read_data(self, path):\n"
        "        if not self.path.startswith(_site) or path == self.path:\n"
        "            return _get_data(self, path)\n"
        "        rel = self.path[len(_site):self.path.rfind('/') + 1]\n"
        "        rel += path[path.rfind('/') + 1:]\n"
        "        try:\n"
        "            data = _get_data(self, path)\n"
        "        except OSError as err:\n"
        "            if err.errno == _errno.ENOENT:\n"
        "                _missing.add(path)\n"
        "            name = _errno.errorcode.get(err.errno, str(err.errno))\n"
        "            print(f'{rel} error {name}')\n"
        "            raise\n"
        "        crc = _zlib.crc32(data)\n"
        "        print(f'{rel} {len(data)} {crc:08x}')\n"
        "        return data\n"
        "    def _write_data(self, path, data, *, _mode=0o666):\n"
        "        if not self.path.startswith(_site) or path in _missing:\n"
        "            _set_data(self, path, data, _mode=_mode)\n"
        "    _loader.get_data = _read_data\n"
        "    _loader.set_data = _write_data\n"
        f"import {', '.join(m.dotted for m in modules)}\n"
        f"tops = {tops!r}\n"
        "n = t = 0\n"
        "for name, module in list(sys.modules.items()):\n"
        "    if name.partition('.')[0] in tops:\n"
        "        n += 1\n"
        "        t += int(getattr(module, 'EDIT_SLOT', '0'), 16)\n"
        "print(n, t)\n"
    )
    return program, f"{len(loaded)} {total}\n".encode()


def text_stream(seed: int, offset: int, size: int) -> bytes:
    """Return the `size` bytes, at least 1, at `offset` of the seeded text stream:
    each byte v of the stream of `AlignedBuffer.fill_seeded(seed)` at `offset` as
    `TEXT_ALPHABET[v % 64]`, so any split of a file gives the same bytes."""
    buf = AlignedBuffer(size)
    buf.fill_seeded(seed, offset)
    return buf.view.tobytes().translate(TEXT_ALPHABET * 4)


def build_repo(root: str, shape: RepoShape, fsync: bool = False) -> None:
    """Create the directory `root` with every directory and file of `shape` by
    `workflow.write_tree`, and write its manifest to `<root>.manifest.json`, with
    `profile`, `content`, `env`, `shape_version`, and `files_per_dir` 0. A binary
    tree's files are cut from the seeded stream, and a text tree's hold its text.
    Raises as `write_tree` does."""
    stream = shape.seed if shape.text is None else shape.text.files
    files = write_tree(root, shape.dirs[1:], shape.files, stream, fsync)
    manifest = TreeManifest(
        seed=shape.seed,
        files_per_dir=0,
        profile=shape.profile,
        content=shape.content,
        env=shape.env,
        shape_version=REPOSHAPE_VERSION,
        files=files,
    )
    Path(f"{root}.manifest.json").write_text(manifest.model_dump_json())


def load_repo_manifest(root: str, shape: RepoShape) -> TreeManifest:
    """Return the manifest of the tree at `root`, or raise `UsageError` (kind
    `validation`, exit 2) when it is unreadable, was built by another
    `REPOSHAPE_VERSION`, is another tree's than `shape`, by its profile, seed,
    content, env, or files, or fails `workflow.check_listing`."""
    manifest = read_manifest(root)
    if manifest.shape_version not in (None, REPOSHAPE_VERSION):
        raise UsageError(
            ErrorKind.VALIDATION,
            f"tree {root} was built by RepoShape v{manifest.shape_version}; this "
            f"build makes v{REPOSHAPE_VERSION}; remove it or use another source_dir",
        )
    got = (
        manifest.seed,
        manifest.profile,
        manifest.content,
        manifest.env,
        [(f.path, f.size) for f in manifest.files],
    )
    want = (shape.seed, shape.profile, shape.content, shape.env, list(shape.files))
    if got != want:
        env = f", env={shape.env}" if shape.env or manifest.env else ""
        raise UsageError(
            ErrorKind.VALIDATION,
            f"{root}.manifest.json describes another tree than "
            f"tree_profile={shape.profile}, content={shape.content}, "
            f"seed={shape.seed}{env} give",
        )
    check_listing(root, manifest)
    return manifest
