# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted: what a benchmark module may do beside each rule of
tools/scenario_boundary.py, so the lint reports no site here. The module never
runs."""

import json
import os
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, cast

import prism_bench.dist as dist
import prism_bench.dist.comm
from prism_bench.dist.comm import RankLost, read_frame
from prism_bench.errors import ErrorKind, ScenarioError, VerifyMismatch
from prism_bench.scenarios.base import JudgeContext, RunContext, VerifyContext
from prism_bench.scenarios.coord import common_promises, record_checks
from prism_bench.storage.faults import close_fault, close_named, read_and_close
from prism_bench.storage.posix import closing_on_error

shut = os.close
NAMES = ["a"]
WORDS = {ErrorKind.VERIFY_MISMATCH: "a mismatch", ErrorKind.IO_ERROR: "an io error"}
CAUSES = {VerifyMismatch: "a mismatch", OSError: "an io error"}
LABELS = {os.close: "close"}


def _agree(ctx: RunContext) -> Any:
    """Called from setup only, so its comm is outside the closure of verify."""
    return ctx.comm.gather(1)


def _rank_dir(ctx: RunContext) -> str:
    return f"{ctx.workdir}/r{ctx.rank.rank}"


class Planted:
    def setup(self, ctx: RunContext, params: Any) -> None:
        self._agreed = _agree(ctx)
        self._dir = _rank_dir(ctx)
        self._rank = ctx.rank.rank
        self._clock = ctx.clock
        self._witnessed: list[str] = []
        name = params.name
        name = name.rsplit(".", 1)[-1]
        run: RunContext = ctx
        setattr(params, name, getattr(run, name))
        ctx.comm.barrier()

    def run_phase(self, phase: Any, ctx: RunContext, params: Any, rec: Any) -> None:
        with suppress(FileNotFoundError, ProcessLookupError):
            os.unlink(self._dir)
        fd = os.open(self._dir, os.O_RDONLY)
        with closing_on_error(fd):
            os.fstat(fd)
        close_named(fd, self._dir)
        ctx.defer_close(os.open(self._dir, os.O_RDONLY))
        ctx.comm.barrier()

    def verify(self, ctx: RunContext, params: Any) -> None:
        print(ctx, "comm")
        cast(VerifyContext, ctx).rank
        cast("JudgeContext", ctx).promises
        got, shut = read_and_close(self._dir, os.fstat)
        fault = close_fault(os.open(self._dir, os.O_RDONLY), self._dir)
        size = cast(int, getattr(got, "st_size", 0))
        try:
            self._check(ctx, size)
        except VerifyMismatch as err:
            if err.kind is ErrorKind.VERIFY_MISMATCH and isinstance(err, VerifyMismatch):
                raise
            raise
        except OSError:
            self._witnessed.append(f"{shut} {fault}")
        except Exception as err:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, str(err)) from err
        except BaseException:
            for word in self._witnessed:
                if not word:
                    continue
            if self._witnessed:
                raise
            raise

    def _check(self, ctx: RunContext, size: int) -> None:
        try:
            read_frame(dist.comm.LocalComm)
            read_frame(prism_bench.dist.comm.LocalComm)
        except RankLost:
            raise
        ctx.record_data(None, None, size)
        _report(str(self._agreed))
        ctx.after_verify(self._witnessed.clear)
        witness = f"{size} bytes"
        self._witnessed.append(witness)
        _report(witness)


def witness() -> str:
    """A function named like a helper the design deletes, which no code here
    calls."""
    return "a name"


def _report(witness: str, any_failed: bool = False) -> None:
    print(witness, any_failed, first_example)


first_example = "a module value named like a helper the design deletes"


def _binds_aliases() -> None:
    """Binds names that the next function takes as parameters, so there they are
    its own and stand for no helper."""
    shut = os.close
    kind = ErrorKind.VERIFY_MISMATCH
    pick = common_promises
    end = record_checks
    Broad = Exception


def _takes_parameters(
    shut: Any, kind: Any, pick: Any, end: Any, Broad: Any, fd: int
) -> None:
    shut(fd)
    pick([])
    end(None, [])
    try:
        raise ScenarioError(kind, "a parameter of the same name")
    except Broad:
        raise


class Sets:
    def setup(self, ctx: RunContext, params: Any) -> None:
        self._shut = params.shut

    def teardown(self, ctx: RunContext, params: Any) -> None:
        self._shut(3)


class Elsewhere:
    """Keeps a close on `self`, which a name other than the first parameter of a
    method, or the first parameter of a staticmethod, does not reach."""

    def setup(self, ctx: RunContext, params: Any) -> None:
        self._shut = os.close

    def teardown(self, ctx: RunContext, params: Any) -> None:
        params._shut(3)

    @staticmethod
    def judge(ctx: Any, params: Any, docs: Any) -> None:
        ctx._shut(3)


def _comprehends() -> list[None]:
    """Reads a comprehension's own `shut`, which hides the alias of the module."""
    return [shut(word) for shut in (print,) for word in ("its own name",)]


def _lambdas(fd: int) -> list[Any]:
    """Takes a parameter named like a close method in a lambda inside a
    comprehension whose target has the same name, so the lambda reads its own."""
    return [lambda close: close(fd) for close in (os.close,)]


def _starred(fd: int) -> None:
    """Unpacks a list longer than its target, so the name after the star stands
    for no item of it, and calls `cast` of a memoryview with one argument, which
    is no `typing.cast`."""
    *heads, last = [print, os.close, print]
    last(fd)
    print(heads, memoryview(b"12345678").cast("q"))


def _reraises(work: Any) -> None:
    try:
        work()
    except Exception as err:
        if err.args:
            raise ScenarioError(ErrorKind.SCENARIO_ERROR, str(err)) from err
        else:
            raise
    try:
        work()
    except Exception:

        def note() -> None:
            return None

        work(note)
        raise
    try:
        work()
    except Exception:
        while work():
            break
        raise


def _tests(err: Exception, cls: type) -> bool:
    """Takes `VerifyMismatch` in the calls that build no instance of it."""
    return issubclass(cls, VerifyMismatch) or cast(VerifyMismatch, err) is err


def _closures(ctx: Any, fd: int) -> None:
    """Defines functions named like a deleted helper and a close method, which are
    its own, so neither stands for the helper or the method."""

    def witness(got: object) -> str | None:
        return None

    def close(n: int) -> None:
        close_named(n, "a local function")

    ctx.check("verify").read(1, witness)
    witness(None)
    close(fd)
    ctx.after_verify(partial(close, fd))


def _assigned_closures(ctx: Any, fd: int, path: str) -> None:
    """Binds a lambda and a `partial` to names like a deleted helper and a close
    method, which stand for neither, called or passed."""
    witness = lambda got: None
    close = partial(close_named, fd, path)
    witness(1)
    close()
    ctx.check("verify").read(1, witness)
    ctx.after_verify(close)


def _takes_closures(got: object, witness: Any, close: Any, stack: Any) -> object:
    """Takes parameters named like a deleted helper and a close method, which
    stand for neither, called or passed."""
    stack.callback(close, 3)
    close(3)
    stack.callback(witness, got)
    return witness(got)


def _aliased_closures(ctx: Any, fd: int) -> None:
    """Aliases a lambda named like a deleted helper and a function it defines
    named like a close method, so neither alias stands for one, called or
    passed."""
    witness = lambda got: None
    again = witness
    again(1)
    ctx.after_verify(again)

    def close(n: int) -> None:
        print(n)

    end = close
    end(fd)


def _aliases_parameter(fd: int, close: Any) -> None:
    """Aliases a parameter named like a close method, which stands for none."""
    end = close
    end(fd)


def _patches(handle: Any) -> None:
    """Binds the `close` of an object to a function that a function defines, so
    the object's `close` stands for no helper there, read directly or through an
    alias."""

    def finish() -> None:
        print("finished")

    handle.close = finish
    handle.close()
    end = handle.close
    end()


class Keeps:
    """Keeps on `self` aliases of a `partial` of a close helper and of a `partial`
    named like a deleted helper, and a lambda and a `partial` under the names of
    deleted helpers, so none stands for a helper in another method, read
    directly, through an alias, a `getattr`, or a `cast`, or kept again under
    another name."""

    def setup(self, ctx: RunContext, params: Any) -> None:
        close = partial(close_named, 3, "p")
        self._close = close
        self.close = close
        self._again = self.close
        witness = partial(print, 1)
        self._witness = witness
        self.witness = lambda got: None
        self.end_verify = partial(print, 2)
        self.VerifyMismatch = partial(print, 3)

    def teardown(self, ctx: RunContext, params: Any) -> None:
        self._close()
        self.close()
        ctx.check("verify").read(1, self._witness)
        ctx.after_verify(self.witness)
        self.end_verify()
        self.VerifyMismatch("a partial")
        for end in (self.close,):
            end()
        ended = self.close
        ended()
        self._again()
        found = getattr(self, "close")
        found()
        kept = cast(Any, self.close)
        kept()
        again = self.witness
        ctx.after_verify(again)
        made = self.VerifyMismatch
        made("an alias of a partial")


class Pump:
    """Keeps parameters named like a close method, a deleted helper, and an
    `open` method on `self`, which stand for none, read directly, through an
    alias, or as what a `with` enters."""

    def __init__(self, close: Any, witness: Any, opener: Any) -> None:
        self._close = close
        self._witness = witness
        self.close = close
        self.open = opener

    def drain(self, check: Any, stack: Any, fd: int, path: str) -> None:
        self._close()
        check.read(1, self._witness)
        end = self.close
        stack.callback(end, fd)
        with self.open(path) as got:
            print(got)
        stack.enter_context(self.open(path))


@dataclass
class Fields:
    """Holds a close method and a deleted helper as fields without a value, which
    stand for neither, as parameters without a default do."""

    close: Any
    witness: Any

    def end(self, ctx: Any, fd: int) -> None:
        self.close(fd)
        ctx.after_verify(self.witness)


def _mixed_bindings(stack: Any, fd: int, path: str, flag: bool) -> None:
    """Binds a name like a close method to a lambda and to the items of a list of
    words, and again to a `partial` and to a function it defines, so it stands
    for none, called or passed."""
    if flag:
        close = lambda n: None
    else:
        for close in ["a", "b"]:
            print(close)
    stack.callback(close, fd)
    if flag:
        close = partial(close_named, fd, path)
    else:

        def close() -> None:
            print("a local function")

    close()


def _tables(kind: Any, err: Exception, end: Any, rows: Any, ctx: Any) -> None:
    """Reads tables keyed by error kinds, error classes, and a close through a
    subscript, which gives a value, and the members of the items of an object
    whose own members are a close and a deleted helper."""
    print(WORDS[kind], CAUSES[type(err)], LABELS[end])
    rows[0].note = "a member of an item"
    rows.end = os.close
    rows.check = record_checks
    for row in rows:
        row.end(3)
        row.check(ctx, [])
    raise ScenarioError(ErrorKind.IO_ERROR, WORDS[kind])


def _takes_class(VerifyMismatch: Any) -> None:
    """Takes a parameter named like the verdict class, which stands for no class,
    called, passed, or raised."""
    print(VerifyMismatch("a parameter"), [VerifyMismatch])
    raise VerifyMismatch


def _subscripts(stack: Any) -> None:
    """Binds a name like a close method to an item of a container that holds no
    helper and to a lambda, so it stands for none."""
    close = NAMES[0]
    close = lambda n: None
    stack.callback(close, 3)
    close(3)


def _cycles(fd: int) -> None:
    """Binds two names to each other and one to `print`, so neither stands for a
    close, whichever is read first."""
    close = end
    end = close
    end = print
    end(fd)
    close(fd)


def _cycles_again(fd: int) -> None:
    close = end
    end = close
    end = print
    close(fd)


def _walks(text: str) -> Any:
    """Rebinds one name through subscripts, as a walk of a JSON document does,
    where each binding reads the name it binds."""
    doc = json.loads(text)
    doc = doc["phases"]
    doc = doc[0]
    doc = doc["client"]
    doc = doc["nfs"]
    doc = doc["ops"]
    doc = doc[1]
    doc = doc["read"]
    doc = doc["rtt"]
    doc = doc[2]
    doc = doc["bins"]
    doc = doc[3]
    doc = doc["count"]
    return doc


def _climbs(node: Any) -> Any:
    """Rebinds one name through an attribute of itself, as a walk up a tree does."""
    node = node.parent
    node = node.parent
    node = node.parent
    node = node.parent
    node = node.parent
    node = node.parent
    node = node.parent
    node = node.parent
    node = node.parent
    node = node.parent
    node = node.parent
    node = node.parent
    return node


class Climbs:
    """Rebinds an attribute of `self` through itself, as a walk up a tree kept on
    an instance does."""

    def walk(self) -> Any:
        self.node = self.node.parent
        self.node = self.node.parent
        self.node = self.node.parent
        self.node = self.node.parent
        self.node = self.node.parent
        self.node = self.node.parent
        self.node = self.node.parent
        self.node = self.node.parent
        self.node = self.node.parent
        self.node = self.node.parent
        self.node = self.node.parent
        self.node = self.node.parent
        return self.node


def _handles(work: Any) -> None:
    """Names an exception like the module's alias of `os.close`, so the handler's
    own `shut` stands for no close."""
    try:
        work()
    except OSError as shut:
        print(shut)
        raise


def _unpacks(pair: Any) -> None:
    """Unpacks a pair into a name like the module's alias of `os.close`, which is
    its own and stands for no close."""
    shut, name = pair
    shut(name)


def _matches(value: Any) -> None:
    """Captures names like a close method, the module's alias of `os.close`, and
    a deleted helper in `match` patterns, which are its own and stand for none."""
    match value:
        case [close]:
            print(close)
        case [_, *shut]:
            print(shut)
        case {"a": 1, **record_checks}:
            print(record_checks)


class Quiets:
    """Binds `shut` in its body, where it hides the module's alias of `os.close`,
    and keeps it as a member."""

    shut = print
    later = shut

    def run(self) -> None:
        self.later(3)


def _kinds(word: str, words: Any) -> None:
    """Builds kinds other than the mismatch, and passes its value as words."""
    print(ErrorKind("io_error"), ErrorKind(word), words.get("verify_mismatch"))


class Literals:
    def keep(self, mode: Literal["read only", "read write"]) -> None:
        """Annotates a parameter with strings that do not parse as Python, and
        keeps it, which is no context."""
        self._mode = mode

    def note_later(self) -> None:
        """Keeps a function that stores a member named `comm`, which reads no
        comm."""

        def note() -> None:
            self.comm = 3

        self._note = note

    class Defaults:
        """A class in a class body, whose body reads an attribute of a name it
        binds."""

        mode = "read only"
        words = mode.split()


def _cycles_everywhere(work: Any, first: Any, second: Any) -> None:
    """Binds two names to each other alone, so neither opens a file, suppresses
    or catches every error, or is the mismatch kind."""
    first = second
    second = first
    with first:
        work(first)
    try:
        work()
    except first:
        pass
