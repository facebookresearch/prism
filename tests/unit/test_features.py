# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Check how tests handle features missing from the running Python."""

import os

import pytest
from support import features


def test_require_skips_off_ci_and_fails_on_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the attribute gone, `require` skips the test off CI and fails it on CI,
    naming the attribute, and with the attribute present it returns."""
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    monkeypatch.delenv("CI", raising=False)
    with pytest.raises(pytest.skip.Exception) as skipped:
        features.require(os, "pidfd_open")
    assert str(skipped.value) == "this Python build has no os.pidfd_open"

    monkeypatch.setenv("CI", "true")
    with pytest.raises(pytest.fail.Exception) as failed:
        features.require(os, "pidfd_open")
    assert str(failed.value) == "this Python build has no os.pidfd_open"
    features.require(os, "getpid")


def test_needs_skips_only_off_ci(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the attribute gone, the mark skips off CI and skips nothing on CI, and
    it skips nothing when the attribute is present."""
    monkeypatch.delattr(os, "copy_file_range", raising=False)
    monkeypatch.delenv("CI", raising=False)
    off_ci = features.needs(os, "copy_file_range").mark
    monkeypatch.setenv("CI", "true")
    on_ci = features.needs(os, "copy_file_range").mark
    present = features.needs(os, "getpid").mark
    assert [(mark.args, mark.kwargs) for mark in (off_ci, on_ci, present)] == [
        ((True,), {"reason": "this Python build has no os.copy_file_range"}),
        ((False,), {"reason": "this Python build has no os.copy_file_range"}),
        ((False,), {"reason": "this Python build has no os.getpid"}),
    ]
