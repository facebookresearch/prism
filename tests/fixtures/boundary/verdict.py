# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted: a verdict that a benchmark module builds, in every form the rule
`verdict` of tools/scenario_boundary.py follows. Each `# boundary:` comment names
the sites of its line. The module never runs."""

from functools import partial
from typing import Any, cast

import prism_bench.errors as errors
from prism_bench.errors import ErrorKind, PrismError, ScenarioError, VerifyMismatch
from prism_bench.errors import VerifyMismatch as Mismatch

Wrong = VerifyMismatch
MISMATCH = ErrorKind.VERIFY_MISMATCH
KINDS = [VerifyMismatch]
MISMATCHES = [ErrorKind("verify_mismatch")]


class Torn(VerifyMismatch):
    """A subclass, so building it builds a `VerifyMismatch`."""


class Planted:
    def setup(self, ctx: Any, params: Any) -> None:
        self._wrong = VerifyMismatch

    def verify(self, ctx: Any, params: Any) -> None:
        found: list[Exception] = []
        found.append(VerifyMismatch("built by name"))  # boundary: verdict
        found.append(Mismatch("imported under another name"))  # boundary: verdict
        found.append(errors.VerifyMismatch("through its module"))  # boundary: verdict
        found.append(Wrong("assigned to another name"))  # boundary: verdict
        found.append(getattr(errors, "VerifyMismatch")("by getattr"))  # boundary: verdict
        found.append(cast(Any, errors).VerifyMismatch("through cast"))  # boundary: verdict
        found.append(self._wrong("kept on self"))  # boundary: verdict
        found.append(Torn("a subclass"))  # boundary: verdict
        found.append(ScenarioError(ErrorKind.VERIFY_MISMATCH, "by kind"))  # boundary: verdict
        found.append(PrismError(kind=ErrorKind.VERIFY_MISMATCH, message="x"))  # boundary: verdict
        print(found, "a class passed with a word", VerifyMismatch)  # boundary: verdict
        found.append(ScenarioError(MISMATCH, "kind under another name"))  # boundary: verdict
        found.append(ScenarioError(ErrorKind("verify_mismatch"), "x"))  # boundary: verdict
        found.append(ScenarioError(ErrorKind["VERIFY_MISMATCH"], "x"))  # boundary: verdict
        found.append(ScenarioError(getattr(ErrorKind, "VERIFY_MISMATCH"), "x"))  # boundary: verdict
        made = cast(Any, VerifyMismatch)
        found.append(made("assigned through cast"))  # boundary: verdict
        found.append(cast(Any, VerifyMismatch)("cast at the call"))  # boundary: verdict
        if params.cast:
            raise cast(Any, VerifyMismatch)  # boundary: verdict
        if params.getattr:
            raise getattr(errors, "VerifyMismatch")  # boundary: verdict
        if found:
            raise VerifyMismatch  # boundary: verdict


def rebinds() -> None:
    make = VerifyMismatch
    if make:
        raise make("bound again below and in the next function")  # boundary: verdict
    make = ValueError


def rebinds_again() -> None:
    make = ValueError
    print(make)


def kind_by_value() -> None:
    kind = ErrorKind("verify_mismatch")
    raise ScenarioError(kind, "a kind bound to its value")  # boundary: verdict


def defaults(make: Any = VerifyMismatch) -> None:
    raise make("a default")  # boundary: verdict


def loops(words: list[str]) -> list[Exception]:
    for kind in (ErrorKind.VERIFY_MISMATCH,):
        print(ScenarioError(kind, "a loop target"))  # boundary: verdict
    return [make(w) for make in (VerifyMismatch,) for w in words]  # boundary: verdict


def held(words: list[str]) -> None:
    print(ScenarioError(MISMATCHES[0], "a kind in a list"))  # boundary: verdict
    make = partial(VerifyMismatch, "passed to a call")  # boundary: verdict
    print(list(map(VerifyMismatch, words)))  # boundary: verdict
    raise KINDS[0]("a class in a list")  # boundary: verdict


class Kept:
    built = VerifyMismatch

    def setup(self, ctx: Any, params: Any) -> None:
        self._make = VerifyMismatch
        setattr(self, "_built", VerifyMismatch)
        self._by_name = {"wrong": VerifyMismatch}

    def verify(self, ctx: Any, params: Any) -> None:
        if self._built:
            raise self._built("set by setattr")  # boundary: verdict
        if self._by_name:
            raise self._by_name["wrong"]("a class in a dict")  # boundary: verdict
        if self.built:
            raise self.built("a class attribute")  # boundary: verdict
        raise self._make("kept on self, bound again by another class")  # boundary: verdict


class Other:
    def setup(self, ctx: Any, params: Any) -> None:
        self._make = params.make


def local_subclass() -> None:
    class Local(VerifyMismatch):
        """A subclass that a function defines."""

    raise Local("defined in a function")  # boundary: verdict
