# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted: a broad handler that does not end in `raise` on every path, in every
form the rule `catch` of tools/scenario_boundary.py follows. Each `# boundary:`
comment names the sites of its line. The module never runs."""

import builtins
import contextlib
from builtins import BaseException as Anything
from contextlib import ExitStack, suppress
from contextlib import suppress as quiet
from typing import Any, cast

Broad = Exception
FAILURES = (OSError, BaseException)


def absorbs(work: Any, items: list[Any], log: Any) -> Any:
    try:
        work()
    except:  # boundary: catch
        pass
    try:
        work()
    except Exception:  # boundary: catch
        return None
    try:
        work()
    except BaseException as err:  # boundary: catch
        log(err)
    try:
        work()
    except (OSError, Exception):  # boundary: catch
        log("a tuple that holds Exception")
    try:
        work()
    except Broad:  # boundary: catch
        log("Exception under another name")
    try:
        work()
    except FAILURES:  # boundary: catch
        log("a tuple under another name")
    try:
        work()
    except builtins.Exception:  # boundary: catch
        log("through its module")
    try:
        work()
    except Exception:  # boundary: catch
        if log:
            return None
        raise
    for item in items:
        try:
            work(item)
        except Exception:  # boundary: catch
            continue
    try:
        work()
    except Exception as err:  # boundary: catch
        if err.args:
            raise
    try:
        work()
    except Exception:  # boundary: catch
        if log:
            log("only the else raises")
        else:
            raise
    for item in items:
        try:
            work(item)
        except Exception:  # boundary: catch
            if item:
                continue
            raise
    for item in items:
        try:
            work(item)
        except Exception:  # boundary: catch
            if item:
                break
            raise
    try:
        work()
    except Exception:  # boundary: catch
        with log:
            raise
    return None


def rebinds(work: Any) -> None:
    Wide = BaseException
    try:
        work()
    except Wide:  # boundary: catch
        pass
    Wide = ValueError
    Broad = ValueError
    FAILURES = (OSError, ValueError)
    print(Broad, FAILURES)


def follows(work: Any, stack: ExitStack) -> None:
    try:
        work()
    except Anything:  # boundary: catch
        pass
    try:
        work()
    except getattr(builtins, "Exception"):  # boundary: catch
        pass
    try:
        work()
    except cast(Any, Exception):  # boundary: catch
        pass
    with suppress(Exception):  # boundary: catch
        work()
    with contextlib.suppress(BaseException):  # boundary: catch
        work()
    with quiet(OSError, Exception):  # boundary: catch
        work()
    with suppress(*FAILURES):  # boundary: catch
        work()
    quieted = suppress(Exception)
    with quieted:  # boundary: catch
        work()
    stack.enter_context(suppress(Exception))  # boundary: catch
    either = OSError if stack else Exception
    try:
        work()
    except either:  # boundary: catch
        pass
    try:
        work()
    except tuple([OSError, Exception]):  # boundary: catch
        pass


def defaults(work: Any, wide: Any = Exception) -> None:
    try:
        work()
    except wide:  # boundary: catch
        pass


def loops(work: Any) -> None:
    for wide in (Exception,):
        try:
            work()
        except wide:  # boundary: catch
            pass
    quiets = [suppress(Exception)]
    with quiets[0]:  # boundary: catch
        work()
    for quiet in [suppress(Exception)]:
        with quiet:  # boundary: catch
            work()


class Planted:
    def setup(self, ctx: Any, params: Any) -> None:
        self._wide = Exception

    def verify(self, ctx: Any, params: Any) -> None:
        try:
            ctx.check()
        except self._wide:  # boundary: catch
            pass
