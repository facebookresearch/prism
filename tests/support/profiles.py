# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Think, tree, and env profile documents that tests install or validate in place
of the packaged ones, and the checks of a text tree's files."""

import posixpath
import re
from typing import Any

from derive_agent_profile import kind_of

from prism_bench.scenarios.reposhape import FileKind, RepoShape

SOURCE = {
    "title": "Test Gaps Dataset",
    "creator": "PRISM tests",
    "url": "https://huggingface.co/datasets/prism/test-gaps",
    "revision": "0" * 40,
    "license": "MIT",
}
"""A source that passes every rule of `ProfileSource`."""


def think_doc(
    name: str, version: int, quantiles: list[tuple[float, float]]
) -> dict[str, Any]:
    """Return a valid `prism.think_profile/v1` document of `quantiles`, taken from
    100 pauses of `SOURCE`."""
    return {
        "schema": "prism.think_profile/v1",
        "name": name,
        "version": version,
        "n": 100,
        "sources": [SOURCE],
        "quantiles": quantiles,
    }


def small_tree_doc() -> dict[str, Any]:
    """Return a valid `prism.tree_profile/v1` document of 13 files in 8
    directories, `small@1`. Its depth 2 has 4 directories under 2 of the 3 at
    depth 1, one directory at depth 1 holds no file, and some text files are
    smaller than a `.gitignore`."""
    return {
        "schema": "prism.tree_profile/v1",
        "name": "small",
        "version": 1,
        "sources": [SOURCE | {"url": "https://github.com/prism/small"}],
        "dirs_by_depth": [1, 3, 4],
        "parents_by_depth": [1, 2, 0],
        "files_per_dir": [[[2, 1]], [[0, 1], [2, 1], [3, 1]], [[1, 2], [2, 2]]],
        "kinds": {
            "py": {"count": 5, "zero": 1, "sizes": [[0.0, 100], [1.0, 900]]},
            "test": {"count": 2, "zero": 0, "sizes": [[0.0, 500], [1.0, 700]]},
            "text": {"count": 5, "zero": 0, "sizes": [[0.0, 8], [1.0, 300]]},
            "data": {"count": 1, "zero": 0, "sizes": [[0.0, 64], [1.0, 64]]},
        },
    }


def tiny_env_doc() -> dict[str, Any]:
    """Return a valid env profile, `tinyenv@1`, of 10 files. Its root holds no
    file and no text file is outside its site-packages, which no repository
    profile allows, and `r000` holds a module. Its site-packages hold 7 files in 3
    directories."""
    return {
        "schema": "prism.tree_profile/v1",
        "name": "tinyenv",
        "version": 1,
        "sources": [
            SOURCE
            | {
                "url": "https://pypi.org/project/tiny/1.0/",
                "revision": "1.0",
                "sha256": "0" * 64,
            }
        ],
        "dirs_by_depth": [1, 1],
        "parents_by_depth": [1, 0],
        "files_per_dir": [[[0, 1]], [[3, 1]]],
        "kinds": {
            "py": {"count": 2, "zero": 0, "sizes": [[0.0, 200], [1.0, 250]]},
            "test": {"count": 0, "zero": 0, "sizes": []},
            "text": {"count": 0, "zero": 0, "sizes": []},
            "data": {"count": 1, "zero": 0, "sizes": [[0.0, 10], [1.0, 10]]},
        },
        "site_packages": {
            "installer": "pip 24.3.1, CPython 3.12.7",
            "dirs_by_depth": [1, 2],
            "parents_by_depth": [1, 0],
            "files_per_dir": [[[1, 1]], [[3, 2]]],
            "kinds": {
                "py": {"count": 5, "zero": 0, "sizes": [[0.0, 150], [1.0, 400]]},
                "test": {"count": 1, "zero": 0, "sizes": [[0.0, 400], [1.0, 400]]},
                "text": {"count": 1, "zero": 0, "sizes": [[0.0, 50], [1.0, 50]]},
                "data": {"count": 0, "zero": 0, "sizes": []},
            },
        },
    }


def files_by_kind(shape: RepoShape) -> dict[str, tuple[FileKind, int]]:
    """Return each file of `shape` with its kind, which the derivation tool's rule
    reads from its name and, for a `.dat` file, a NUL first byte, and its size."""
    return {
        path: (
            kind_of(posixpath.basename(path), b"\0" * path.endswith(".dat"), size),
            size,
        )
        for path, size in shape.files
    }


def check_text(shape: RepoShape) -> None:
    """Assert that each file of the text tree `shape` is exactly its size, each
    `.dat` file starts with a NUL byte, each `.py` file compiles, `zq` occurs only
    on the token lines the index names, and each module imports only modules
    before it."""
    assert shape.text is not None
    found = []
    for (path, size), data in zip(shape.files, shape.text.files, strict=True):
        assert len(data) == size
        if path.endswith(".dat"):
            assert data[:1] == (b"\0" if size else b"")
            continue
        if path.endswith(".py"):
            compile(data, path, "exec")
        lines = data.decode("ascii").splitlines()
        found += [(path, n, line) for n, line in enumerate(lines, 1) if "zq" in line]
    hits = [(p, n, f"# {t.name}") for t in shape.text.tokens for p, n in t.hits]
    assert sorted(found) == sorted(hits)
    texts = dict(zip((path for path, _ in shape.files), shape.text.files))
    earlier: set[str] = set()
    for module in shape.text.modules:
        imports = re.findall(rb"^import (\S+)$", texts[module.path], re.MULTILINE)
        assert {name.decode() for name in imports} <= earlier
        earlier.add(module.dotted)
