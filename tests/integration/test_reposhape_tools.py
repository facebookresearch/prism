# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""RepoShape text trees under real tools: python imports every module and passes
every test the index counts, and fails a planted wrong value; a tree's modules
import an env tree's with its site-packages on the path; git ignores the
bytecode a test run writes and sees each edit of an `EDIT_SLOT` as one changed
line; grep finds each token exactly where the index says; and bytecode written
into a built tree fails its listing checks, while a bytecode prefix keeps it
clean."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from support.checks import judged
from support.profiles import small_tree_doc, tiny_env_doc

from prism_bench.errors import ErrorKind, UsageError
from prism_bench.scenarios.reposhape import (
    SITE_PACKAGES,
    RepoShape,
    RepoText,
    build_repo,
    edit_line,
    load_repo_manifest,
    repo_shape,
)
from prism_bench.scenarios.workflow import read_manifest, run_git, verify_tree

pytestmark = pytest.mark.integration


def python(root: str, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Run the interpreter that runs pytest with `args` in `root`, with `root` on
    its path, none of this process's bytecode settings, and `env`."""
    base = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")
    }
    return subprocess.run(
        [sys.executable, *args],
        cwd=root,
        env={**base, "PYTHONPATH": root, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def text_of(shape: RepoShape) -> RepoText:
    assert shape.text is not None
    return shape.text


@pytest.fixture
def small(tree_dir: Path, tmp_path: Path) -> tuple[str, RepoShape]:
    """Build the text tree of `small@1` at seed 29, whose two test modules test
    `m0000` and whose second module imports it."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    shape = repo_shape("small@1", 29, "text")
    root = str(tmp_path / "repo")
    build_repo(root, shape)
    return root, shape


def commit(root: str) -> None:
    run_git("init", "--quiet", root)
    run_git("-C", root, "add", "--all")
    author = ["-c", "user.name=prism", "-c", "user.email=prism@localhost"]
    run_git("-C", root, *author, "commit", "--quiet", "--message=tree")


def test_repo_small_imports_and_tests_pass(tmp_path: Path) -> None:
    """Every module of repo-small@1 imports, its tests pass, and git sees none of
    the bytecode they write."""
    shape = repo_shape("repo-small@1", 0, "text")
    text = text_of(shape)
    root = str(tmp_path / "repo")
    build_repo(root, shape)
    commit(root)
    imports = "\n".join(f"import {m.dotted}" for m in text.modules)
    assert python(root, "-c", imports).returncode == 0
    run = python(root, "-m", "unittest", *(s.dotted for s in text.suites))
    assert run.returncode == 0
    assert re.search(r"\nRan 10450 tests in \d+\.\d+s\n\nOK\n$", run.stderr)
    assert Path(root, "__pycache__").is_dir()
    assert run_git("-C", root, "status", "--porcelain") == b""


def test_env_imports(tree_dir: Path, tmp_path: Path) -> None:
    """A tree built with `env` needs the env tree of the same seed: with its
    site-packages on the path, every module of the tree and of the site-packages
    imports, and the env's tests pass."""
    (tree_dir / "small@1.json").write_text(json.dumps(small_tree_doc()))
    (tree_dir / "tinyenv@1.json").write_text(json.dumps(tiny_env_doc()))
    env = repo_shape("tinyenv@1", 8, "text")
    shape = repo_shape("small@1", 8, "text", env="tinyenv@1")
    root, site = str(tmp_path / "repo"), str(tmp_path / "env" / SITE_PACKAGES)
    build_repo(str(tmp_path / "env"), env)
    build_repo(root, shape)
    packages = [m for m in text_of(env).modules if m.path.startswith(SITE_PACKAGES)]
    modules = [*text_of(shape).modules, *packages]
    imports = "\n".join(f"import {m.dotted}" for m in modules)
    alone = python(root, "-c", imports)
    assert alone.stderr.endswith("ModuleNotFoundError: No module named 'e001'\n")
    assert python(root, "-c", imports, PYTHONPATH=f"{root}:{site}").returncode == 0
    run = python(site, "-m", "unittest", *(s.dotted for s in text_of(env).suites))
    assert re.search(r"\nRan 4 tests in \d+\.\d+s\n\nOK\n$", run.stderr)


def test_planted_wrong_value_fails(small: tuple[str, RepoShape]) -> None:
    root, _ = small
    path = Path(root, "p002/p001/test_m0000.py")
    path.write_text(path.read_text().replace("226731", "226732"))
    run = python(root, "-m", "unittest", "p002.p001.test_m0000")
    assert run.returncode == 1
    assert run.stderr.endswith("\nFAILED (failures=1)\n")


def test_git_ignores_bytecode_and_sees_edits_as_one_line(
    small: tuple[str, RepoShape],
) -> None:
    root, shape = small
    text = text_of(shape)
    suites = [s.dotted for s in text.suites]
    commit(root)
    assert python(root, "-m", "unittest", *suites).returncode == 0
    assert Path(root, "__pycache__").is_dir()
    assert run_git("-C", root, "status", "--porcelain") == b""
    for module in text.modules:
        path = Path(root, module.path)
        lines = path.read_bytes().splitlines(keepends=True)
        lines[module.slot_line - 1] = edit_line(0x01234567)
        path.write_bytes(b"".join(lines))
    assert run_git("-C", root, "status", "--porcelain") == (
        b" M m0000.py\n M p001/m0001.py\n"
    )
    assert run_git("-C", root, "diff", "--numstat") == (
        b"1\t1\tm0000.py\n1\t1\tp001/m0001.py\n"
    )
    assert python(root, "-m", "unittest", *suites).returncode == 0


def grep(root: str, token: str) -> tuple[int, list[str]]:
    run = subprocess.run(
        ["grep", "-rn", token, "."],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "LC_ALL": "C"},
    )
    return run.returncode, sorted(
        line.removeprefix("./") for line in run.stdout.splitlines()
    )


def test_grep_finds_each_token_at_its_hits(small: tuple[str, RepoShape]) -> None:
    """After a test run has written bytecode, grep finds each token on exactly the
    lines the index names, and a token in no file nowhere."""
    root, shape = small
    text = text_of(shape)
    run = python(root, "-m", "unittest", *(s.dotted for s in text.suites))
    assert run.returncode == 0
    for token in text.tokens:
        want = sorted(f"{path}:{n}:# {token.name}" for path, n in token.hits)
        assert grep(root, token.name) == (0 if want else 1, want)


def test_grep_misses_a_deleted_token_line(small: tuple[str, RepoShape]) -> None:
    root, shape = small
    token = text_of(shape).tokens[5]
    assert token.hits == (("m0000.py", 21), ("p001/m0001.py", 37))
    path = Path(root, "m0000.py")
    path.write_text(path.read_text().replace(f"# {token.name}\n", ""))
    assert grep(root, token.name) == (0, [f"p001/m0001.py:37:# {token.name}"])


def test_bytecode_breaks_listing(small: tuple[str, RepoShape]) -> None:
    """An import that writes bytecode into a built tree leaves files its manifest
    does not list, which the listing check and verify both catch."""
    root, shape = small
    assert python(root, "-c", "import p001.m0001").returncode == 0
    tag = sys.implementation.cache_tag
    with pytest.raises(UsageError) as err:
        load_repo_manifest(root, shape)
    assert str(err.value) == (
        f"{root}/__pycache__/m0000.{tag}.pyc is not in the tree manifest "
        f"{root}.manifest.json"
    )
    got = judged(lambda check: verify_tree(check, root, read_manifest(root)))
    assert got is not None and got.kind is ErrorKind.VERIFY_MISMATCH, got
    extra = rf"{re.escape(root)}/\S+\.pyc is not in the tree manifest"
    assert re.fullmatch(extra, got.message), got.message


def test_prefix_keeps_tree_clean(small: tuple[str, RepoShape], tmp_path: Path) -> None:
    root, shape = small
    prefix = tmp_path / "pyc"
    run = python(root, "-c", "import p001.m0001", PYTHONPYCACHEPREFIX=str(prefix))
    assert run.returncode == 0
    manifest = load_repo_manifest(root, shape)
    assert judged(lambda check: verify_tree(check, root, manifest)) is None
    tag = sys.implementation.cache_tag
    mirror = prefix / root.lstrip("/")
    assert sorted(str(p.relative_to(mirror)) for p in mirror.rglob("*.pyc")) == [
        f"m0000.{tag}.pyc",
        f"p001/__init__.{tag}.pyc",
        f"p001/m0001.{tag}.pyc",
    ]
