# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The conftest ends the fakeslurm jobs a test left without changing the order in which
the test's fixtures tear down."""

import os
from collections.abc import Iterator

import pytest


@pytest.fixture
def patches_undone() -> Iterator[None]:
    """Fail its teardown while the test's `monkeypatch` still holds its patches, as when
    an autouse fixture that takes `monkeypatch` set `monkeypatch` up first."""
    yield
    assert os.environ.get("PRISM_TEARDOWN_ORDER") is None


def test_a_fixture_requested_before_monkeypatch_tears_down_after_its_undo(
    patches_undone: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fixture that the test requests before `monkeypatch` tears down after
    `monkeypatch` has undone the test's patches, so no autouse fixture of the
    conftest takes `monkeypatch`."""
    monkeypatch.setenv("PRISM_TEARDOWN_ORDER", "patched")
