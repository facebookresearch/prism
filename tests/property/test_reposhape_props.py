# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""RepoShape over as many random trees as the active hypothesis profile makes, 30
in the unit suite (`unit_examples`): the
derivation tool counts the tree that a tree's profile lays out as that profile,
the same depth tables and of each kind the sizes of the profile's grid, and its
text tree has the same files, valid Python, and tokens only where its index
says."""

from typing import Any, get_args

import pytest
from derive_agent_profile import tree_histograms
from hypothesis import given
from hypothesis import strategies as st
from support.examples import unit_examples
from support.profiles import SOURCE, check_text, files_by_kind

from prism_bench.scenarios import reposhape
from prism_bench.scenarios.reposhape import FileKind, TreeProfile, repo_shape


@st.composite
def trees(draw: st.DrawFn) -> dict[str, tuple[FileKind, int]]:
    """Return the files of a tree of at most 12 directories, at most 4 deep, with
    a 5,000-byte text file at the root and at most 40 others of any kind and size
    up to 5,000 bytes, in any directory."""
    dirs = [""]
    for _ in range(draw(st.integers(0, 11))):
        parent = draw(st.sampled_from([d for d in dirs if d.count("/") < 3]))
        dirs.append(f"{parent}/d{len(dirs)}".lstrip("/"))
    files: dict[str, tuple[FileKind, int]] = {"README": ("text", 5000)}
    for i in range(draw(st.integers(0, 40))):
        directory = draw(st.sampled_from(dirs))
        kind = draw(st.sampled_from(get_args(FileKind)))
        files[f"{directory}/f{i}".lstrip("/")] = (kind, draw(st.integers(0, 5000)))
    return files


def profile_of(files: dict[str, tuple[FileKind, int]]) -> TreeProfile:
    """Return the tree profile `t@1` that the derivation tool counts `files` as."""
    doc = {"schema": "prism.tree_profile/v1", "name": "t", "version": 1}
    source = SOURCE | {"url": "https://github.com/prism/t"}
    return TreeProfile.model_validate(
        doc | {"sources": [source]} | tree_histograms(files)
    )


@unit_examples(30)
@given(trees(), st.integers(0, 3))
def test_layout_counts_as_profile(
    files: dict[str, tuple[FileKind, int]], seed: int
) -> None:
    counts: dict[str, Any] = tree_histograms(files)
    profile = profile_of(files)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reposhape, "tree_profiles", lambda: {"t@1": profile})
        laid_out = files_by_kind(repo_shape("t@1", seed))
    again = tree_histograms(laid_out)
    tables = ("dirs_by_depth", "parents_by_depth", "files_per_dir")
    assert [again[t] for t in tables] == [counts[t] for t in tables]
    for kind, sizes in profile.kinds.items():
        got = sorted(size for k, size in laid_out.values() if k == kind)
        assert got == sorted(sizes.grid())


@unit_examples(30)
@given(trees(), st.integers(0, 3))
def test_text_is_valid(files: dict[str, tuple[FileKind, int]], seed: int) -> None:
    profile = profile_of(files)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reposhape, "tree_profiles", lambda: {"t@1": profile})
        shape = repo_shape("t@1", seed, "text")
        assert shape.files == repo_shape("t@1", seed).files
    check_text(shape)
