# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every float that a site profile, a plan, a job file, or a scenario's params
hold is finite, so no infinite duration, interval, rate, cap, or bound reaches a
conversion to nanoseconds, a comparison, or a record, and every time param holds
at most `MAX_WAIT_S`, so no finite one overflows a wait."""

import math
import types
import typing
from collections.abc import Iterator

import pytest
from pydantic import BaseModel, ValidationError

from prism_bench.plan.model import JobSpec, QualificationPlan
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.sites.profile import SiteProfile
from prism_bench.units import MAX_WAIT_S

TIME_UNITS = {"_s": 1, "_ms": 10**3, "_ns": 10**9}
"""The suffix of a time param's name, with its units per second."""
NOT_TIMES = {"zipf_s", "records_per_s"}
"""Params whose names end in a time suffix but that hold no time."""


def _flat(annotation: object) -> Iterator[object]:
    """Yield the types that `annotation` admits, through `Annotated`, unions,
    lists, and dict values."""
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        yield from _flat(typing.get_args(annotation)[0])
    elif origin in (typing.Union, types.UnionType, list):
        for arg in typing.get_args(annotation):
            yield from _flat(arg)
    elif origin is dict:
        yield from _flat(typing.get_args(annotation)[1])
    else:
        yield annotation


def _float_fields(model: type[BaseModel]) -> Iterator[tuple[type[BaseModel], str]]:
    """Yield each model reachable from `model`, itself included, with the alias of
    each of its fields that admits a float."""
    seen: set[type[BaseModel]] = set()
    todo = [model]
    while todo:
        cls = todo.pop()
        if cls in seen:
            continue
        seen.add(cls)
        for name, field in cls.model_fields.items():
            admitted = list(_flat(field.annotation))
            if float in admitted:
                yield cls, field.alias or name
            todo += [
                a for a in admitted if isinstance(a, type) and issubclass(a, BaseModel)
            ]


def _accepted(model: type[BaseModel], key: str, value: float) -> bool:
    try:
        model.model_validate({key: value})
    except ValidationError as err:
        return not any(e["loc"][:1] == (key,) for e in err.errors())
    return True


def _accepted_values(model: type[BaseModel]) -> list[str]:
    return [
        f"{cls.__name__}.{key}={value}"
        for cls, key in _float_fields(model)
        for value in (math.inf, -math.inf, math.nan)
        if _accepted(cls, key, value)
    ]


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_params_reject_infinite_and_nan_numbers(name: str) -> None:
    """A param of 'inf' or 'nan' fails validation, which `prism run` and `prism plan
    validate` report with kind `validation` before any rank connects."""
    assert _accepted_values(load_scenario(name).Params) == []


@pytest.mark.parametrize("model", [SiteProfile, QualificationPlan, JobSpec])
def test_documents_reject_infinite_and_nan_numbers(model: type[BaseModel]) -> None:
    """A site profile, a plan, or a job file with an infinite or NaN number
    anywhere fails validation with kind `validation`."""
    assert _accepted_values(model) == []


def _time_fields(model: type[BaseModel]) -> Iterator[tuple[type[BaseModel], str, int]]:
    for cls, key in _float_fields(model):
        for suffix, per_s in TIME_UNITS.items():
            if key.endswith(suffix) and key not in NOT_TIMES:
                yield cls, key, per_s
    for name, field in model.model_fields.items():
        if int in _flat(field.annotation) and float not in _flat(field.annotation):
            for suffix, per_s in TIME_UNITS.items():
                if name.endswith(suffix):
                    yield model, name, per_s


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_time_params_hold_at_most_the_longest_wait(name: str) -> None:
    """A time param one unit above `MAX_WAIT_S`, such as `duration_s=1000001`,
    fails validation, and so does `1e300`, whose nanoseconds overflow a float."""
    model = load_scenario(name).Params
    accepted = [
        f"{cls.__name__}.{key}={value}"
        for cls, key, per_s in _time_fields(model)
        for value in (MAX_WAIT_S * per_s + 1, 1e300)
        if _accepted(cls, key, value)
    ]
    assert accepted == []
