# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`load_scenario` keeps the class it loaded for a name until its cache is cleared, so
the autouse `_fresh_scenario_classes` fixture of `tests/conftest.py` clears that cache
around each test. Two test modules that register different classes under one name
then each load their own, whichever ran first in the process."""

from typing import ClassVar

import pytest

from prism_bench.scenarios import REGISTRY, load_scenario


class _First:
    name: ClassVar[str] = "test.cache_probe"


class _Second:
    name: ClassVar[str] = "test.cache_probe"


def test_each_test_starts_with_no_scenario_class_cached(
    request: pytest.FixtureRequest,
) -> None:
    """The fixture runs for every test, and `load_scenario` holds no class when the
    test starts."""
    assert ("_fresh_scenario_classes" in request.fixturenames) is True
    assert load_scenario.cache_info().currsize == 0


def test_a_cleared_cache_loads_the_class_the_registry_names_now(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once a name has loaded a class, `load_scenario` keeps returning it after
    `REGISTRY` names another class for that name. The clear that the fixture makes
    loads the class the registry names now."""
    monkeypatch.setitem(REGISTRY, _First.name, f"{__name__}:_First")
    first = load_scenario(_First.name)
    monkeypatch.setitem(REGISTRY, _Second.name, f"{__name__}:_Second")
    kept = load_scenario(_Second.name)
    load_scenario.cache_clear()
    now = load_scenario(_Second.name)
    names = (first.__qualname__, kept.__qualname__, now.__qualname__)
    assert names == ("_First", "_First", "_Second")
