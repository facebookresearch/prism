# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Skip a test that needs a part of the running Python that its build left out, or
fail it on CI.

CI's actions/setup-python build has every feature these tests use. Conda's Python
3.13 has no `os.pidfd_open`, and the python-build-standalone 3.13 that uv installs
has no `fcntl.F_OFD_SETLK` and links `_sqlite3` into the interpreter, so that module
has no `__file__`. Off CI such a test skips and names the missing attribute. On CI,
where `CI` is `true` as GitHub Actions sets it, it fails, so a runner image without
the feature cannot hide the tests that need it."""

import os
from types import ModuleType

import pytest


def _missing(module: ModuleType, name: str) -> str:
    return f"this Python build has no {module.__name__}.{name}"


def _on_ci() -> bool:
    return os.environ.get("CI") == "true"


def require(module: ModuleType, name: str) -> None:
    """Skip the calling test when `module` has no attribute `name`, or fail it on CI,
    with a message that names the attribute."""
    if hasattr(module, name):
        return
    if _on_ci():
        pytest.fail(_missing(module, name))
    pytest.skip(_missing(module, name))


def needs(module: ModuleType, name: str) -> pytest.MarkDecorator:
    """Mark a test, or a param of one, to skip when `module` has no attribute `name`.
    On CI the mark skips nothing, so the test runs and fails without the attribute."""
    return pytest.mark.skipif(
        not hasattr(module, name) and not _on_ci(), reason=_missing(module, name)
    )
