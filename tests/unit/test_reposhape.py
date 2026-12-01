# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""RepoShape: the shipped tree profiles and their frozen bytes, the layout and text
of a test profile and of a test env profile against a known answer, the layouts of
the shipped profiles counted again by the derivation tool and their text checked,
the profile rules, modules that import an env's, the text stream, and the built
tree and its manifest checks."""

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import pytest
from derive_agent_profile import tree_histograms
from support.profiles import check_text, files_by_kind, small_tree_doc, tiny_env_doc

from prism_bench.errors import UsageError
from prism_bench.scenarios.reposhape import (
    SITE_PACKAGES,
    TREE_PROFILE_DIR,
    FileKind,
    Module,
    RepoShape,
    Suite,
    TreeSection,
    build_repo,
    edit_line,
    load_repo_manifest,
    repo_shape,
    text_stream,
    tree_profiles,
)
from prism_bench.scenarios.workflow import Content, build_tree
from prism_bench.storage.buffers import AlignedBuffer

PROFILE_SHA256 = {
    "env-venv@1.json": (
        "e4fc4602484b551cdd594d25f80ab6a12c7a7fe501a104391ae21d702b484834"
    ),
    "repo-large@1.json": (
        "88664794fd6970886c97a958d8ec7e6f097519c9e3cf99a26ff9cd7d037c7448"
    ),
    "repo-medium@1.json": (
        "2172b40fc8d91df6eb47f4e999ab65c35dd429bcc4daae7be85b241b37cd8d0b"
    ),
    "repo-small@1.json": (
        "7967b405cd94f167742357a339fde0cd67847e513b588cd0acbf18ee9053485b"
    ),
}
"""The sha256 of every released tree profile, which never changes."""


def test_released_profiles_frozen() -> None:
    files = sorted(TREE_PROFILE_DIR.glob("*.json"))
    digests = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert digests == PROFILE_SHA256


@pytest.mark.parametrize(
    ("profile", "files", "dirs", "depth", "total", "source"),
    [
        ("repo-small@1", 641, 82, 6, 7046189, "pytest"),
        ("repo-medium@1", 2097, 258, 7, 34775179, "SymPy"),
        ("repo-large@1", 6068, 2963, 9, 39696312, "Django"),
        ("env-venv@1", 1274, 149, 9, 18923309, "pip"),
    ],
)
def test_shipped_tree(
    profile: str, files: int, dirs: int, depth: int, total: int, source: str
) -> None:
    """Every seed gives a shipped profile's tree the same counts and bytes."""
    for seed in (0, 1):
        shape = repo_shape(profile, seed)
        got = (
            len(shape.files),
            len(shape.dirs),
            max(p.count("/") for p in shape.dirs) + 1,
            sum(s for _, s in shape.files),
        )
        assert got == (files, dirs, depth, total)
    assert tree_profiles()[profile].sources[0].title == source


@pytest.mark.parametrize(
    "profile", ["repo-small@1", "repo-medium@1", "repo-large@1", "env-venv@1"]
)
def test_shipped_layout_counts_as_profile(profile: str) -> None:
    """The derivation tool counts a shipped profile's tree as the profile: the
    same depth tables, and of each kind the sizes of the profile's grid. An env
    tree's files below `SITE_PACKAGES` count as its `site_packages`, and the
    others as its own tables."""
    tree = tree_profiles()[profile]
    files = files_by_kind(repo_shape(profile, 3))
    inside = f"{SITE_PACKAGES}/"
    rest = {p: v for p, v in files.items() if not p.startswith(inside)}
    parts: list[tuple[TreeSection, dict[str, tuple[FileKind, int]]]] = [(tree, rest)]
    if tree.site_packages is not None:
        site = {p[len(inside) :]: v for p, v in files.items() if p.startswith(inside)}
        parts.append((tree.site_packages, site))
    for tables, part in parts:
        again = tree_histograms(part)
        assert (
            again["dirs_by_depth"],
            again["parents_by_depth"],
            again["files_per_dir"],
        ) == (
            list(tables.dirs_by_depth),
            list(tables.parents_by_depth),
            [list(d) for d in tables.files_per_dir],
        )
        for kind, sizes in tables.kinds.items():
            got = sorted(size for k, size in part.values() if k == kind)
            assert got == sorted(sizes.grid())


@pytest.mark.parametrize(
    ("profile", "digest"),
    [
        (
            "repo-small@1",
            "90927cae4f5d4938822a2e912f46f1c552a2c87970d216beaf93ddc0ef131407",
        ),
        (
            "repo-medium@1",
            "b098c26d26ab633bb6e19aedab396c5704b4b74ea52d5425f5ab87933b5406b6",
        ),
        (
            "repo-large@1",
            "30464c633479e9b844ca5a6a9474b1564143f0d7655670738d78db05a90e73d9",
        ),
        (
            "env-venv@1",
            "25ddf491690ebee452de74982301b5de1dd43caf69c8f6ae8e4109065cfa19b5",
        ),
    ],
)
def test_shipped_layout_digest(profile: str, digest: str) -> None:
    """A shipped profile gives the same tree at seed 0 in every build of this
    `REPOSHAPE_VERSION`: the sha256 of each directory, then each file's path and
    size, one per line."""
    shape = repo_shape(profile, 0)
    lines = [*shape.dirs, *(f"{path} {size}" for path, size in shape.files)]
    assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == digest


def test_small_layout_known_answer(tree_dir: Path) -> None:
    """At depth 2, `p002` takes 3 of the 4 directories, and `p000`, which holds a
    directory, holds no file. The first file drew a Python module, which the first
    text file swaps with, and 11 bytes, which the next text file of at least 23
    bytes swaps with. `p000/p000` holds no Python module, so no `__init__.py`."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    shape = repo_shape("small@1", 29)
    assert shape.dirs == (
        "",
        "p000",
        "p001",
        "p002",
        "p000/p000",
        "p002/p000",
        "p002/p001",
        "p002/p002",
    )
    assert shape.files == (
        (".gitignore", 101),
        ("m0000.py", 395),
        ("p001/__init__.py", 132),
        ("p001/m0000.py", 0),
        ("p001/m0001.py", 684),
        ("p002/t0000.txt", 11),
        ("p002/__init__.py", 228),
        ("p000/p000/t0000.txt", 209),
        ("p000/p000/t0001.txt", 49),
        ("p002/p000/t0000.txt", 24),
        ("p002/p001/test_m0000.py", 544),
        ("p002/p001/test_m0001.py", 644),
        ("p002/p002/x0000.dat", 64),
    )
    assert repo_shape("small@1", 29) == shape
    assert repo_shape("small@1", 30).files != shape.files


ENV_FILES = (
    ("r000/__init__.py", 211),
    ("r000/rx0000.dat", 10),
    ("r000/rm0000.py", 236),
    ("lib/python3/site-packages/et0000.txt", 50),
    ("lib/python3/site-packages/e000/__init__.py", 201),
    ("lib/python3/site-packages/e000/em0000.py", 165),
    ("lib/python3/site-packages/e000/test_em0000.py", 400),
    ("lib/python3/site-packages/e001/__init__.py", 298),
    ("lib/python3/site-packages/e001/em0000.py", 245),
    ("lib/python3/site-packages/e001/em0001.py", 363),
)


def test_env_layout_known_answer(tree_dir: Path) -> None:
    """At seed 8 the env tree of `tinyenv@1` holds its root part, whose root holds
    no file, with `r` names and no `.gitignore`, and its site-packages at
    `SITE_PACKAGES` under `lib` and `lib/python3`, with `e` names. Each part has an
    `__init__.py` in each directory below its root, and the site-packages' modules
    import as named below it and test each other there."""
    (tree_dir / "tinyenv@1.json").write_text(json.dumps(tiny_env_doc()))
    shape = repo_shape("tinyenv@1", 8, "text")
    assert shape.dirs == (
        "",
        "r000",
        "lib",
        "lib/python3",
        "lib/python3/site-packages",
        "lib/python3/site-packages/e000",
        "lib/python3/site-packages/e001",
    )
    assert shape.files == ENV_FILES
    assert shape.text is not None
    assert shape.text.modules == (
        Module("r000.rm0000", "r000/rm0000.py", 2),
        Module("e000.em0000", "lib/python3/site-packages/e000/em0000.py", 2),
        Module("e001.em0000", "lib/python3/site-packages/e001/em0000.py", 3),
        Module("e001.em0001", "lib/python3/site-packages/e001/em0001.py", 3),
    )
    assert shape.text.suites == (Suite("e000.test_em0000", 4),)
    check_text(shape)


def test_env_imports(tree_dir: Path) -> None:
    """With `env`, a module may also import a module of the env's site-packages,
    never one outside them, which leaves the tree's paths and sizes as they
    were."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    (tree_dir / "tinyenv@1.json").write_text(json.dumps(tiny_env_doc()))
    alone = repo_shape("small@1", 8, "text")
    shape = repo_shape("small@1", 8, "text", env="tinyenv@1")
    assert (shape.env, shape.files) == ("tinyenv@1", alone.files)
    assert shape.text is not None and alone.text is not None
    imports = re.compile(rb"^import .*$", re.MULTILINE)
    changed = {
        path: imports.findall(text)
        for (path, _), text, before in zip(
            shape.files, shape.text.files, alone.text.files
        )
        if imports.findall(text) != imports.findall(before)
    }
    assert changed == {
        "p000/m0000.py": [b"import e001.em0001"],
        "p002/m0000.py": [b"import p000.m0000", b"import e000.em0000"],
    }
    with pytest.raises(UsageError) as err:
        repo_shape("small@1", 8, "text", env="small@1")
    assert str(err.value) == "env small@1 is a repo profile; env takes an env profile"


@pytest.mark.parametrize(
    ("profile", "content", "message"),
    [
        (
            "small@1",
            "binary",
            (
                "env takes a text tree of a repo profile; small@1 with binary "
                "content is not one"
            ),
        ),
        (
            "tinyenv@1",
            "text",
            (
                "env takes a text tree of a repo profile; tinyenv@1 with text "
                "content is not one"
            ),
        ),
    ],
)
def test_env_refused(
    profile: str, content: Content, message: str, tree_dir: Path
) -> None:
    """`env` takes a text tree of a repository profile and an env profile."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    (tree_dir / "tinyenv@1.json").write_text(json.dumps(tiny_env_doc()))
    with pytest.raises(UsageError) as err:
        repo_shape(profile, 8, content, env="tinyenv@1")
    assert str(err.value) == message


def test_unknown_profile(tree_dir: Path) -> None:
    with pytest.raises(
        UsageError, match="^tree profile small@1 is not installed; installed: none$"
    ):
        repo_shape("small@1", 0)
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    tree_profiles.cache_clear()
    with pytest.raises(
        UsageError, match="^tree profile small is not installed; installed: small@1$"
    ):
        repo_shape("small", 0)


def broken(change: dict[str, Any]) -> dict[str, Any]:
    """Return `small@1` with the top-level fields of `change`, or with the kinds
    of its `kinds` entry merged in."""
    doc = small_tree_doc()
    kinds = change.get("kinds", {})
    doc["kinds"] = {k: v | kinds.get(k, {}) for k, v in doc["kinds"].items()}
    return doc | {k: v for k, v in change.items() if k != "kinds"}


TEXT = {"count": 5, "zero": 0}
TABLES = (
    "depth tables must have one entry per depth, one root, and no parents at the "
    "last depth"
)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            {"dirs_by_depth": [2, 3, 4]},
            TABLES,
        ),
        (
            {"parents_by_depth": [1, 2]},
            TABLES,
        ),
        (
            {"files_per_dir": [[[2, 1]], [[0, 1], [2, 1], [3, 1]]]},
            TABLES,
        ),
        (
            {"parents_by_depth": [1, 2, 1]},
            TABLES,
        ),
        ({"parents_by_depth": [1, 0, 0]}, "depth 1 has 0 parents for 4 subdirectories"),
        (
            {
                "dirs_by_depth": [1, 3, 2],
                "parents_by_depth": [1, 3, 0],
                "files_per_dir": [[[2, 1]], [[0, 1], [2, 1], [3, 1]], [[2, 1], [4, 1]]],
            },
            "depth 1 has 3 parents for 2 subdirectories",
        ),
        (
            {"files_per_dir": [[[2, 1]], [[2, 1], [3, 1]], [[1, 2], [2, 2]]]},
            "depth 1 lists 2 directories, dirs_by_depth says 3",
        ),
        (
            {"files_per_dir": [[[2, 1]], [[0, 1], [2, 1], [2, 1]], [[1, 2], [2, 2]]]},
            "depth 1 file counts must increase",
        ),
        (
            {"files_per_dir": [[[2, 1]], [[0, 3]], [[1, 2], [2, 2]]]},
            "depth 1 has 3 directories with no files but 2 parents",
        ),
        (
            {"files_per_dir": [[[3, 1]], [[0, 1], [2, 1], [3, 1]], [[1, 2], [2, 2]]]},
            "kinds count 13 files, files_per_dir 14",
        ),
        (
            {"files_per_dir": [[[0, 1]], [[0, 1], [3, 1], [4, 1]], [[1, 2], [2, 2]]]},
            ".gitignore needs a root file and a text file of at least 23 bytes",
        ),
        (
            {"kinds": {"text": TEXT | {"sizes": [[0.0, 8], [1.0, 22]]}}},
            ".gitignore needs a root file and a text file of at least 23 bytes",
        ),
        (
            {
                "kinds": {
                    "py": {"count": 10, "zero": 1},
                    "text": {"count": 0, "zero": 0, "sizes": []},
                }
            },
            ".gitignore needs a root file and a text file of at least 23 bytes",
        ),
        (
            {"kinds": {"text": {"count": 5, "zero": 6}}},
            "kinds.text: zero must not exceed count",
        ),
        (
            {"kinds": {"text": {"count": 5, "zero": 5}}},
            "kinds.text: sizes must be empty when every file is empty",
        ),
        (
            {"kinds": {"text": TEXT | {"sizes": [[0.0, 300], [1.0, 8]]}}},
            "kinds.text: bytes must not decrease",
        ),
        (
            {"kinds": {"text": TEXT | {"sizes": [[0.0, 0], [1.0, 8]]}}},
            "kinds.text.sizes.0.1: Input should be greater than 0",
        ),
        (
            {"kinds": {"text": TEXT | {"sizes": [[0.0, 300]]}}},
            "kinds.text: needs at least 2 quantiles",
        ),
        (
            {
                "kinds": {
                    "text": TEXT | {"sizes": [[0.0, 8], [math.nan, 30], [1.0, 300]]}
                }
            },
            "kinds.text.sizes.1.0: Input should be a finite number",
        ),
        (
            {"dirs_by_depth": [], "parents_by_depth": [], "files_per_dir": []},
            "dirs_by_depth: Tuple should have at least 1 item after validation, not 0",
        ),
        (
            {"schema": "prism.think_profile/v1"},
            "schema: Input should be 'prism.tree_profile/v1'",
        ),
    ],
)
def test_tree_profile_rules(
    change: dict[str, Any], reason: str, tree_dir: Path
) -> None:
    (tree_dir / "small@1.json").write_text(json.dumps(broken(change)))
    with pytest.raises(
        ValueError, match=f"^tree profile small@1.json: {re.escape(reason)}$"
    ):
        tree_profiles()


@pytest.mark.parametrize(
    ("sizes", "seed"),
    [
        ([[0.0, 8], [0.6, 23], [1.0, 23]], 29),
        ([[0.0, 23], [0.4, 23], [1.0, 400]], 0),
    ],
)
def test_gitignore_fits_its_lines_exactly(
    sizes: list[list[float]], seed: int, tree_dir: Path
) -> None:
    """A `.gitignore` holds its two lines with no padding in 23 bytes, swapped in
    from a text file when it draws 19 and no text file is larger, and kept when it
    draws them and a larger text file exists."""
    text = {"count": 5, "zero": 0, "sizes": sizes}
    (tree_dir / "small@1.json").write_text(
        json.dumps(broken({"kinds": {"text": text}}))
    )
    shape = repo_shape("small@1", seed, "text")
    assert shape.files[0] == (".gitignore", 23)
    assert shape.text is not None
    assert shape.text.files[0] == b"__pycache__/\n*.py[cod]\n"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            {"site_packages": None},
            ".gitignore needs a root file and a text file of at least 23 bytes",
        ),
        (
            {"site_packages": tiny_env_doc()["site_packages"] | {"installer": ""}},
            "site_packages.installer: String should have at least 1 character",
        ),
        (
            {
                "site_packages": tiny_env_doc()["site_packages"]
                | {"files_per_dir": [[[1, 1]], [[3, 1]]]}
            },
            "site_packages: depth 1 lists 1 directories, dirs_by_depth says 2",
        ),
    ],
)
def test_env_profile_rules(change: dict[str, Any], reason: str, tree_dir: Path) -> None:
    """An env profile's site-packages hold their own tables, checked as a tree's.
    Without them, `tinyenv@1`, whose root holds no file, is no valid repository
    profile."""
    (tree_dir / "tinyenv@1.json").write_text(json.dumps(tiny_env_doc() | change))
    with pytest.raises(
        ValueError, match=f"^tree profile tinyenv@1.json: {re.escape(reason)}$"
    ):
        tree_profiles()


def test_tree_profile_needs_every_kind(tree_dir: Path) -> None:
    doc = small_tree_doc()
    del doc["kinds"]["data"]
    doc["kinds"]["text"]["count"] = 6
    (tree_dir / "small@1.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="kinds must list py, test, text, and data$"):
        tree_profiles()


@pytest.fixture
def built(tree_dir: Path, tmp_path: Path) -> tuple[str, RepoShape]:
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    shape = repo_shape("small@1", 29)
    root = str(tmp_path / "repo")
    build_repo(root, shape)
    return root, shape


def test_build_repo(built: tuple[str, RepoShape]) -> None:
    """The files hold the seeded stream in manifest order, every directory exists,
    one without files too, and the manifest names the profile and the version."""
    root, shape = built
    total = sum(size for _, size in shape.files)
    stream = AlignedBuffer(4096)
    stream.fill_seeded(29, 0)
    data = b"".join(Path(root, path).read_bytes() for path, _ in shape.files)
    assert data == bytes(stream.view[:total])
    dirs = sorted(os.path.relpath(d, root) for d, _, _ in os.walk(root))
    assert dirs == sorted(["."] + list(shape.dirs[1:]))
    manifest = json.loads(Path(f"{root}.manifest.json").read_text())
    assert {k: manifest[k] for k in manifest if k != "files"} == {
        "seed": 29,
        "files_per_dir": 0,
        "profile": "small@1",
        "content": "binary",
        "env": None,
        "shape_version": 2,
    }
    assert [(f["path"], f["size"]) for f in manifest["files"]] == list(shape.files)
    assert load_repo_manifest(root, shape).model_dump() == manifest


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('"seed":29', '"seed":30'),
        ('"profile":"small@1"', '"profile":"other@1"'),
        ('"content":"binary"', '"content":"text"'),
    ],
)
def test_load_repo_manifest_refuses_other_tree(
    old: str, new: str, built: tuple[str, RepoShape]
) -> None:
    """Another seed or content gives the same files other bytes, so a manifest that
    names another seed, profile, or content is another tree's, though it lists the
    same files."""
    root, shape = built
    manifest = Path(f"{root}.manifest.json")
    manifest.write_text(manifest.read_text().replace(old, new))
    with pytest.raises(UsageError) as err:
        load_repo_manifest(root, shape)
    assert str(err.value) == (
        f"{root}.manifest.json describes another tree than tree_profile=small@1, "
        "content=binary, seed=29 give"
    )


def test_load_repo_manifest_refuses(built: tuple[str, RepoShape]) -> None:
    root, shape = built
    with pytest.raises(UsageError) as err:
        load_repo_manifest(root, repo_shape("small@1", 30))
    assert str(err.value) == (
        f"{root}.manifest.json describes another tree than tree_profile=small@1, "
        "content=binary, seed=30 give"
    )
    Path(root, "x").write_bytes(b"")
    with pytest.raises(UsageError) as err:
        load_repo_manifest(root, shape)
    assert (
        str(err.value) == f"{root}/x is not in the tree manifest {root}.manifest.json"
    )
    manifest = Path(f"{root}.manifest.json")
    manifest.write_text(
        manifest.read_text().replace('"shape_version":2', '"shape_version":1')
    )
    with pytest.raises(UsageError) as err:
        load_repo_manifest(root, shape)
    assert str(err.value) == (
        f"tree {root} was built by RepoShape v1; this build makes v2; remove it or "
        "use another source_dir"
    )
    manifest.unlink()
    with pytest.raises(UsageError, match=f"^tree {root} has no manifest "):
        load_repo_manifest(root, shape)


@pytest.mark.parametrize(
    ("env", "other", "tail"),
    [("tinyenv@1", None, ", env=None"), (None, "tinyenv@1", ", env=tinyenv@1")],
)
def test_load_repo_manifest_refuses_other_env(
    env: str | None, other: str | None, tail: str, tree_dir: Path, tmp_path: Path
) -> None:
    """Importing an env's modules changes a module's bytes but no path or size, so
    a tree built with another env, or none, is another tree's."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    (tree_dir / "tinyenv@1.json").write_text(json.dumps(tiny_env_doc()))
    root = str(tmp_path / "repo")
    shape = repo_shape("small@1", 8, "text", env=env)
    build_repo(root, shape)
    assert load_repo_manifest(root, shape).env == env
    with pytest.raises(UsageError) as err:
        load_repo_manifest(root, repo_shape("small@1", 8, "text", env=other))
    assert str(err.value) == (
        f"{root}.manifest.json describes another tree than tree_profile=small@1, "
        f"content=text, seed=8{tail} give"
    )


def test_flat_tree_is_another_tree(
    built: tuple[str, RepoShape], tmp_path: Path
) -> None:
    """A tree of `build_tree`, whose manifest has no `shape_version`, is refused
    as another tree, even with the same sizes and seed."""
    _, shape = built
    flat = str(tmp_path / "flat")
    build_tree(flat, [size for _, size in shape.files], 13, 29)
    with pytest.raises(UsageError, match="describes another tree than tree_profile"):
        load_repo_manifest(flat, shape)


SMALL_MODULE = b'''"""Seeded module m0000."""
EDIT_SLOT = "8b81d46e"
VALUE_0 = 226731
def f_0(x):
    return x * 92 + 48
VALUE_1 = 679527
def f_1(x):
    return x * 10 + 74
VALUE_2 = 490853
def f_2(x):
    return x * 79 + 43
VALUE_3 = 485372
def f_3(x):
    return x * 44 + 26
VALUE_4 = 201615
def f_4(x):
    return x * 80 + 49
VALUE_5 = 95553
def f_5(x):
    return x * 83 + 82
# zq63c931f2
#-------------------
'''

SMALL_TESTS = b'''"""Seeded tests of m0000."""
import unittest
import m0000 as t


class T(unittest.TestCase):
    def test_value_0(self):
        self.assertEqual(t.VALUE_0, 226731)
    def test_f_0(self):
        self.assertEqual(t.f_0(3), 324)
    def test_value_1(self):
        self.assertEqual(t.VALUE_1, 679527)
    def test_f_1(self):
        self.assertEqual(t.f_1(3), 104)
    def test_value_2(self):
        self.assertEqual(t.VALUE_2, 490853)
    def test_f_2(self):
        self.assertEqual(t.f_2(3), 280)
# zq1109b2ab
# zqc5976478
#---------------
'''


def test_small_text_known_answer(tree_dir: Path) -> None:
    """At seed 29 the text tree of `small@1` has the binary tree's files. Its
    modules are `m0000` and `p001.m0001`, which imports it, and `p001/m0000.py`
    is empty. Both test modules test `m0000`, as many tests as fit. Tokens 0 and 1
    are in no file, and tokens 7 to 11 find no file with room left."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    shape = repo_shape("small@1", 29, "text")
    assert shape.text is not None
    assert shape.files == repo_shape("small@1", 29).files
    assert shape.text.modules == (
        Module("m0000", "m0000.py", 2),
        Module("p001.m0001", "p001/m0001.py", 3),
    )
    assert shape.text.suites == (
        Suite("p002.p001.test_m0000", 6),
        Suite("p002.p001.test_m0001", 7),
    )
    assert [(t.name, t.hits) for t in shape.text.tokens] == [
        ("zq8817bd96", ()),
        ("zqb84e13b3", ()),
        ("zq65423ae3", (("p002/p001/test_m0001.py", 21),)),
        ("zq1109b2ab", (("p002/p001/test_m0000.py", 19),)),
        (
            "zqc5976478",
            (("p002/p001/test_m0000.py", 20), ("p002/p001/test_m0001.py", 22)),
        ),
        ("zq63c931f2", (("m0000.py", 21), ("p001/m0001.py", 37))),
        ("zq094b94c8", (("p001/m0001.py", 38),)),
        ("zq360627e0", ()),
        ("zqa57c35da", ()),
        ("zqf84f0a27", ()),
        ("zq0a426253", ()),
        ("zq91eed851", ()),
    ]
    texts = dict(zip((path for path, _ in shape.files), shape.text.files))
    assert texts["m0000.py"] == SMALL_MODULE
    assert texts["p002/p001/test_m0000.py"] == SMALL_TESTS
    assert texts["p001/m0001.py"].startswith(
        b'"""Seeded module p001.m0001."""\nimport m0000\nEDIT_SLOT = "b2f699d6"\n'
    )
    assert texts[".gitignore"].startswith(b"__pycache__/\n*.py[cod]\n#---")
    assert texts["p000/p000/t0001.txt"] == (
        b"bravo golf delta bravo charlie charlie\n#--------\n"
    )
    assert texts["p001/m0000.py"] == b""
    data = b"".join(p.encode() + b"\0" + t for p, t in texts.items())
    assert hashlib.sha256(data).hexdigest() == (
        "a1f896a96ba237cbb0b3f05549d79b258076b808b410350085a7c2173d7adb3e"
    )
    check_text(shape)


@pytest.mark.parametrize(
    ("profile", "modules", "suites", "tests"),
    [
        ("repo-small@1", 104, 95, 10450),
        pytest.param("repo-medium@1", 683, 627, 84408, marks=pytest.mark.integration),
        pytest.param("repo-large@1", 612, 510, 22996, marks=pytest.mark.integration),
        pytest.param("env-venv@1", 421, 30, 3212, marks=pytest.mark.integration),
    ],
)
def test_shipped_text(profile: str, modules: int, suites: int, tests: int) -> None:
    """A shipped profile's text tree at seed 0 has the binary tree's files, each
    holding exactly its size. The two larger trees take seconds of CPU to write,
    and the env-venv tree over 2 s on CI, so their cases run in the integration
    suite."""
    shape = repo_shape(profile, 0, "text")
    assert shape.text is not None
    assert shape.files == repo_shape(profile, 0).files
    assert [len(t) for t in shape.text.files] == [size for _, size in shape.files]
    got = (
        len(shape.text.modules),
        len(shape.text.suites),
        sum(s.tests for s in shape.text.suites),
    )
    assert got == (modules, suites, tests)


@pytest.mark.integration
def test_repo_small_text_is_valid() -> None:
    """The text tree of `repo-small@1` at seed 0 is valid Python with tokens only
    where the index says. Compiling its hundreds of modules takes seconds of CPU on
    CI, so it runs in the integration suite, and `test_small_text_known_answer`
    checks a test profile's tree the same way in the unit suite. Compiling the
    larger profiles' trees takes longer still."""
    check_text(repo_shape("repo-small@1", 0, "text"))


def test_edit_line_width() -> None:
    assert edit_line(0xDEADBEEF) == b'EDIT_SLOT = "deadbeef"\n'
    assert len(edit_line(0)) == len(edit_line(0xFFFFFFFF)) == 23


def test_text_stream_known_answer() -> None:
    assert text_stream(0, 0, 48) == b"nhUA XHKUmjccgPLwvST2XFk8Gic82Q5KOKcNbN_6dRP1PsT"
    assert text_stream(7, 1048570, 12) == b"ClZHDbGEniGr"
    assert text_stream(7, 0, 1048582)[1048570:] == b"ClZHDbGEniGr"


def test_text_stream_never_holds_a_token() -> None:
    """The stream uses 64 characters, and neither `q` nor `z`, so no search token
    can occur in it."""
    s = text_stream(3, 0, 2**20)
    assert (b"q" in s, b"z" in s, len(set(s))) == (False, False, 64)


def test_build_text_repo(tree_dir: Path, tmp_path: Path) -> None:
    """A text tree holds its text, its manifest says so, and a binary tree's shape
    is another tree's."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    shape = repo_shape("small@1", 29, "text")
    assert shape.text is not None
    root = str(tmp_path / "repo")
    build_repo(root, shape)
    assert [Path(root, path).read_bytes() for path, _ in shape.files] == list(
        shape.text.files
    )
    manifest = load_repo_manifest(root, shape)
    assert (manifest.content, manifest.profile) == ("text", "small@1")
    with pytest.raises(UsageError) as err:
        load_repo_manifest(root, repo_shape("small@1", 29))
    assert str(err.value) == (
        f"{root}.manifest.json describes another tree than "
        "tree_profile=small@1, content=binary, seed=29 give"
    )
