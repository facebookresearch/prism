# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted: a close outside the named helpers of src/prism_bench/storage, in every
form the rule `close` of tools/scenario_boundary.py follows. Each `# boundary:`
comment names the sites of its line. The module never runs."""

import io
import os
import os as system
from contextlib import ExitStack, closing
from functools import partial
from os import close as shut
from os import closerange
from pathlib import Path
from typing import Any, cast

close = os.close
CLOSERS = [os.close]
STARRED = [*[os.close]]
STARRED_KEYS = [*{os.close: "fd"}]
CAST = cast(Any, [os.close])
EITHER = [os.close] if CLOSERS else []
OR = [] or [os.close]
OPS = {"a": (os.close, "x")}
LABELED = {os.close: "close"}
OTHERWISE = [] if CLOSERS else [os.close]
CAST_TABLE = cast(Any, {"end": os.close})
CAST_KEYED = cast(Any, {os.close: "end"})
EITHER_TABLE = {"end": os.close} if CLOSERS else {}
EITHER_KEYED = {os.close: "end"} if CLOSERS else {}
OTHER_TABLE = {} if CLOSERS else {"end": os.close}
OTHER_KEYED = {} if CLOSERS else {os.close: "end"}
OR_TABLE = {} or {"end": os.close}
OR_KEYED = {} or {os.close: "end"}
NESTED_TABLE = {"a": {"end": os.close}}
NESTED_KEYED = {"a": {os.close: "end"}}


def closes(fd: int, path: str, f: Any, stack: ExitStack) -> None:
    os.close(fd)  # boundary: close
    system.close(fd)  # boundary: close
    names = [shut for shut in ("a comprehension's own name",)]
    quiet = lambda shut: print(shut)
    print({shut for shut in ()}, {shut: 1 for shut in ()}, list(shut for shut in ()))
    print([shut for shut in (bool,) if shut(fd)])
    shut(fd)  # boundary: close
    firsts = [shut for shut in shut(fd)]  # boundary: close
    print(quiet, firsts)
    close(fd)  # boundary: close
    getattr(os, "close")(fd)  # boundary: close
    cast(Any, os).close(fd)  # boundary: close
    closerange(3, 9)  # boundary: close
    cast(Any, os.closerange)(3, 9)  # boundary: close
    stack.callback(os.close, fd)  # boundary: close
    print(fd, os.close)  # boundary: close
    f.close()  # boundary: close
    getattr(f, "close")()  # boundary: close
    end = f.close
    end()  # boundary: close
    stack.callback(f.close)  # boundary: close
    with open(path) as a:  # boundary: close
        a.read()
    with io.open(path) as b, os.fdopen(fd) as c:  # boundary: close close
        b.read(), c.read()
    with Path(path).open() as d:  # boundary: close
        d.read()
    with closing(f):  # boundary: close
        f.read()
    stack.enter_context(open(path))  # boundary: close
    ended = cast(Any, os.close)
    ended(fd)  # boundary: close
    print(names)
    handle = open(path)
    with handle:  # boundary: close
        handle.read()
    stack.callback(fn=os.close, fd=fd)  # boundary: close
    stack.callback(*(os.close, fd))  # boundary: close
    CLOSERS[0](fd)  # boundary: close
    first = CLOSERS[0]
    first(fd)  # boundary: close
    stack.callback(first, fd)  # boundary: close
    stack.callback(CLOSERS[0], fd)  # boundary: close
    handles = [open(path)]
    with handles[0]:  # boundary: close
        handles[0].read()
    for keyed in {open(path): path}:
        with keyed:  # boundary: close
            keyed.read()
    with open(path) if path else stack:  # boundary: close
        print(path)


def defaults(fd: int, end: Any = os.close) -> None:
    end(fd)  # boundary: close


def defaults_around(fd: int, shut: Any = shut) -> None:
    """The default reads the module's `shut`, the scope around the function."""
    shut(fd)  # boundary: close


def keyword_defaults(fd: int, *, end: Any = os.close) -> None:
    end(fd)  # boundary: close


def keyword_defaults_around(fd: int, *, shut: Any = shut) -> None:
    """The keyword-only default reads the module's `shut`, not the parameter."""
    shut(fd)  # boundary: close


@partial(shut, 3)  # boundary: close
def decorated(shut: Any = None) -> partial(shut, 4):  # boundary: close
    """The decorator and the return annotation read the module's `shut`, not the
    parameter."""


@partial(shut, 5)  # boundary: close
class Wrapped(partial(shut, 6), metaclass=partial(shut, 7)):  # boundary: close close
    """The decorator, the base, and the keyword read the module's `shut`, not the
    name the class body binds."""

    shut = print

    def again(self) -> None:
        shut(3)  # boundary: close


def loops(fd: int) -> list[None]:
    for end in (os.close,):
        end(fd)  # boundary: close
    for ender in CLOSERS:
        ender(fd)  # boundary: close
    for name, finish in (("fd", os.close),):
        finish(fd)  # boundary: close
    for key in {os.close: "fd"}:
        key(fd)  # boundary: close
    for passed in (os.close,):
        ExitStack().callback(passed, fd)  # boundary: close
    for each in {os.close}:
        each(fd)  # boundary: close
    for label, shuts in [("fd", os.close)]:
        shuts(fd)  # boundary: close
    for tag, ends in {("fd", os.close)}:
        ends(fd)  # boundary: close
    return [end(fd) for end in (os.close,)]  # boundary: close


def cycles(fd: int) -> None:
    """Binds two names to each other, so resolving `first` reaches `second` while
    `first` is still being resolved."""
    first = os.close
    second = first
    first = second
    first(fd)  # boundary: close
    second(fd)  # boundary: close


def nested_cycles(fd: int) -> None:
    """Binds `inner` in a cycle with `middle` inside a cycle with `head`, so
    `later`, read through `middle` after the inner cycle ends, still reaches the
    close that `head` holds."""
    head = inner
    head = later
    head = os.close
    inner = middle
    inner = head
    middle = inner
    later = middle
    head(fd)  # boundary: close
    later(fd)  # boundary: close


def shared_cycles(fd: int) -> None:
    """Binds names in cycles that share names, so a result that an inner cycle
    cut serves the outer one only while it runs, and `c` still reaches the close
    through `e`, `b`, and `a`."""
    a = os.close
    c = e
    b = a
    a = d
    d = a
    a = b
    e = b
    a = e
    d = c
    a(fd)  # boundary: close
    c(fd)  # boundary: close


def ring(fd: int) -> None:
    """Binds each name to subscripts of the next two around a ring, so every name
    reaches every other along many paths."""
    ring0 = [os.close]
    ring0 = [ring1[0], ring2[0]]
    ring1 = [ring2[0], ring3[0]]
    ring2 = [ring3[0], ring4[0]]
    ring3 = [ring4[0], ring5[0]]
    ring4 = [ring5[0], ring6[0]]
    ring5 = [ring6[0], ring7[0]]
    ring6 = [ring7[0], ring8[0]]
    ring7 = [ring8[0], ring9[0]]
    ring8 = [ring9[0], ring10[0]]
    ring9 = [ring10[0], ring11[0]]
    ring10 = [ring11[0], ring12[0]]
    ring11 = [ring12[0], ring13[0]]
    ring12 = [ring13[0], ring14[0]]
    ring13 = [ring14[0], ring15[0]]
    ring14 = [ring15[0], ring16[0]]
    ring15 = [ring16[0], ring17[0]]
    ring16 = [ring17[0], ring18[0]]
    ring17 = [ring18[0], ring19[0]]
    ring18 = [ring19[0], ring0[0]]
    ring19 = [ring0[0], ring1[0]]
    ring0[0](fd)  # boundary: close


def items(fd: int) -> None:
    STARRED[0](fd)  # boundary: close
    CAST[0](fd)  # boundary: close
    EITHER[0](fd)  # boundary: close
    OR[0](fd)  # boundary: close
    OPS["a"][0](fd)  # boundary: close
    STARRED_KEYS[0](fd)  # boundary: close
    for end in OPS["a"]:
        end(fd)  # boundary: close
    OTHERWISE[0](fd)  # boundary: close
    for shut_key in LABELED:
        shut_key(fd)  # boundary: close
    print(LABELED[shut_key])


def tables(fd: int) -> None:
    """A subscript reads a dict's values and a loop its keys, through a cast, either
    branch of a conditional, an `or`, and a subscript of a dict of dicts."""
    CAST_TABLE["end"](fd)  # boundary: close
    EITHER_TABLE["end"](fd)  # boundary: close
    OTHER_TABLE["end"](fd)  # boundary: close
    OR_TABLE["end"](fd)  # boundary: close
    NESTED_TABLE["a"]["end"](fd)  # boundary: close
    for cast_key in CAST_KEYED:
        cast_key(fd)  # boundary: close
    for either_key in EITHER_KEYED:
        either_key(fd)  # boundary: close
    for other_key in OTHER_KEYED:
        other_key(fd)  # boundary: close
    for or_key in OR_KEYED:
        or_key(fd)  # boundary: close
    for nested_key in NESTED_KEYED["a"]:
        nested_key(fd)  # boundary: close


def levels(fd: int) -> None:
    """Each level holds two subscripts of the level below, so a resolver that
    follows every path from scratch takes four times as long for each level."""
    level0 = [os.close, os.close]
    level1 = [level0[0], level0[1]]
    level2 = [level1[0], level1[1]]
    level3 = [level2[0], level2[1]]
    level4 = [level3[0], level3[1]]
    level5 = [level4[0], level4[1]]
    level6 = [level5[0], level5[1]]
    level7 = [level6[0], level6[1]]
    level8 = [level7[0], level7[1]]
    level9 = [level8[0], level8[1]]
    level10 = [level9[0], level9[1]]
    level11 = [level10[0], level10[1]]
    level12 = [level11[0], level11[1]]
    level13 = [level12[0], level12[1]]
    level14 = [level13[0], level13[1]]
    level15 = [level14[0], level14[1]]
    level16 = [level15[0], level15[1]]
    level17 = [level16[0], level16[1]]
    level18 = [level17[0], level17[1]]
    level19 = [level18[0], level18[1]]
    level20 = [level19[0], level19[1]]
    level20[0](fd)  # boundary: close


def boxed_levels(fd: int) -> None:
    """Each level holds two subscripts of the level below, and the items at the
    bottom are lists, so a resolver that keeps each copy of an item holds twice
    as many copies for each level."""
    box0 = [[os.close], [os.close]]
    box1 = [box0[0], box0[1]]
    box2 = [box1[0], box1[1]]
    box3 = [box2[0], box2[1]]
    box4 = [box3[0], box3[1]]
    box5 = [box4[0], box4[1]]
    box6 = [box5[0], box5[1]]
    box7 = [box6[0], box6[1]]
    box8 = [box7[0], box7[1]]
    box9 = [box8[0], box8[1]]
    box10 = [box9[0], box9[1]]
    box11 = [box10[0], box10[1]]
    box12 = [box11[0], box11[1]]
    box13 = [box12[0], box12[1]]
    box14 = [box13[0], box13[1]]
    box15 = [box14[0], box14[1]]
    box16 = [box15[0], box15[1]]
    box17 = [box16[0], box16[1]]
    box18 = [box17[0], box17[1]]
    box19 = [box18[0], box18[1]]
    box20 = [box19[0], box19[1]]
    box20[0][0](fd)  # boundary: close


class Planted:
    def setup(self, ctx: Any, params: Any) -> None:
        self._close = os.close

    def teardown(self, ctx: Any, params: Any) -> None:
        self._close(3)  # boundary: close
        getattr(self, "_close")(3)  # boundary: close
        cast(Any, self)._close(3)  # boundary: close


def rebinds(fd: int) -> None:
    end = os.close
    end(fd)  # boundary: close
    end = print


def rebinds_again() -> None:
    end = print
    end("bound again in another function")


def shadows() -> None:
    close = print
    close("a local of its own, which leaves the alias of the module in place")


class Kept:
    ender: Any = os.close

    def setup(self, ctx: Any, params: Any) -> None:
        self._end = os.close
        self._ops = {"end": os.close}
        setattr(self._box, "end", os.close)  # boundary: close

    def teardown(self, ctx: Any, params: Any) -> None:
        self._end(3)  # boundary: close
        self._ops["end"](3)  # boundary: close
        self._box.end(3)  # boundary: close
        self.ender(3)  # boundary: close


class Other:
    def setup(self, ctx: Any, params: Any) -> None:
        self._end = params.end


class Base:
    def setup(self, ctx: Any, params: Any) -> None:
        self._shut = os.close


class Derived(Base):
    def teardown(self, ctx: Any, params: Any) -> None:
        self._shut(3)  # boundary: close


def binds_global() -> None:
    global ENDER
    ENDER = os.close


def reads_global(fd: int) -> None:
    ENDER(fd)  # boundary: close


def reads_global_inside(fd: int) -> None:
    """A name that a function declares `global` is the module's, though the
    function around it binds the name too."""
    shut = print

    def inner() -> None:
        global shut
        shut(fd)  # boundary: close

    inner()
    shut(fd)


def binds_nonlocal_past_a_class(fd: int) -> None:
    """A `nonlocal` name of a method belongs to the function around its class,
    not to the class body, which binds the name too."""
    finish = print

    class Box:
        finish = print

        def inner(self) -> None:
            nonlocal finish
            finish = os.close

    Box().inner()
    finish(fd)  # boundary: close


class Positional:
    """Takes `self` as a positional-only parameter, which is still the first."""

    def setup(self, /, ctx: Any, params: Any) -> None:
        self._end = os.close

    def teardown(self, /, ctx: Any, params: Any) -> None:
        self._end(3)  # boundary: close


def unpacks(fd: int) -> None:
    end_a, end_c = [os.close, os.close]
    end_a(fd)  # boundary: close
    [end_b, label] = (os.close, "a list target")
    end_b(fd)  # boundary: close


def binds_nonlocal(fd: int) -> None:
    finish = print

    def inner() -> None:
        nonlocal finish
        finish = os.close

    inner()
    finish(fd)  # boundary: close


def binds_nonlocal_through(fd: int) -> None:
    """A `nonlocal` name of a function inside a function that also declares it
    `nonlocal` belongs to the function around both."""
    finish = print

    def middle() -> None:
        nonlocal finish

        def inner() -> None:
            nonlocal finish
            finish = os.close

        inner()

    middle()
    finish(fd)  # boundary: close


def annotated(fd: int) -> None:
    end: Any = os.close
    end(fd)  # boundary: close
    if ender := os.close:
        ender(fd)  # boundary: close


def imports_a_submodule() -> None:
    import os.path

    os.closerange(3, 9)  # boundary: close


def sets_after_a_call(handle: Any, fd: int) -> None:
    """Calls a member with three arguments before `setattr` binds it, so the call
    reaches the close only when every attribute is bound before a rule reads
    one."""
    handle.end(fd, 3, 9)  # boundary: close
    setattr(handle, "end", os.closerange)  # boundary: close
