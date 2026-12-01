# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted: the comm reached from `verify`, `exchange`, or `judge` of a scenario
class, and a context or comm kept past the call that received it, in every form
the rule `comm` of tools/scenario_boundary.py follows. The test names `Planted`,
`Keeps`, `Members`, and `Registered` as the classes the registry would name. Each
`# boundary:` comment names the sites of its line. The module never runs."""

from collections import ChainMap, OrderedDict, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any, cast

import prism_bench.scenarios.base as base
from prism_bench.dist.comm import Comm, LocalComm, TcpHubComm
from prism_bench.dist.comm import Comm as Hub
from prism_bench.scenarios.base import JudgeContext, RunContext, VerifyContext
from prism_bench.scenarios.base import RunContext as RC

HUB: Comm | None = None  # boundary: comm
SPARE: Hub | None = None  # boundary: comm
TCP: TcpHubComm | None = None  # boundary: comm
LOCAL: LocalComm | None = None  # boundary: comm
LAST: Any = None
SHARED: Any = None
Ctx = RunContext


class Holder:
    ctx: RunContext  # boundary: comm


def _gather_all(ctx: RunContext) -> Any:
    return ctx.comm.gather(1)  # boundary: comm


def _judge(ctx: Any, params: Any, docs: Any) -> None:
    getattr(ctx, "comm").barrier()  # boundary: comm


def remember(ctx: RunContext) -> None:
    global LAST
    LAST = ctx  # boundary: comm


def _prepare(ctx: Any) -> None:
    ctx.comm.barrier()


def _finish(ctx: Any) -> None:
    ctx.comm.barrier()


def _exchange(ctx: Any, params: Any) -> Any:
    return ctx.comm.gather(1)  # boundary: comm


def _late(ctx: Any) -> None:
    ctx.comm.barrier()


LATE: Any = _late


class Planted:
    judge = staticmethod(_judge)
    prepare = staticmethod(_prepare)

    def setup(self, ctx: RunContext, params: Any) -> None:
        ctx.comm.barrier()
        ctx.step(lambda: 1)
        self._ctx = ctx  # boundary: comm
        self._comm = ctx.comm  # boundary: comm
        self._spare: RunContext | None = None  # boundary: comm
        self._later = lambda: ctx.rank  # boundary: comm

        def again() -> None:
            ctx.comm.barrier()

        self._again = again  # boundary: comm
        self._bound = partial(print, ctx)  # boundary: comm
        self._pair = (ctx, params)  # boundary: comm
        setattr(self, "_held", ctx)  # boundary: comm
        self._rank = ctx.rank.rank

    def verify(self, ctx: Any, params: Any) -> None:
        ctx.comm.barrier()  # boundary: comm
        run = cast(RunContext, ctx)  # boundary: comm
        run.comm.barrier()  # boundary: comm
        cast("RunContext", ctx).rank  # boundary: comm
        self._ctx.comm.barrier()  # boundary: comm
        self._comm.barrier()  # boundary: comm
        ctx.step(lambda: 1)  # boundary: comm
        getattr(ctx, "step")(lambda: 1)  # boundary: comm
        _gather_all(ctx)
        self._helper(ctx)
        getattr(self, "_other")(ctx)
        self._context().comm.barrier()  # boundary: comm

        def nested() -> None:
            ctx.comm.barrier()  # boundary: comm

        nested()

    def exchange(self, ctx: Any, params: Any) -> Any:
        return getattr(ctx, "comm").gather(1)  # boundary: comm

    def _helper(self, ctx: Any) -> None:
        comm = ctx.comm  # boundary: comm
        comm.barrier()
        agree = ctx.step  # boundary: comm
        agree(lambda: 1)

    def _other(self, ctx: Any) -> None:
        ctx.comm.barrier()  # boundary: comm


class Keeps:
    def setup(self, ctx: RunContext, params: Any) -> None:
        self._hub = ctx.comm  # boundary: comm

    def teardown(self, ctx: RunContext, params: Any) -> None:
        self._hub = None

    def verify(self, ctx: Any, params: Any) -> None:
        self._hub.barrier()  # boundary: comm
        self._hub = None


class Rebinds:
    def setup(self, ctx: RunContext, params: Any) -> None:
        self._hub = params.hub


def _sync(ctx: Any) -> None:
    ctx.comm.barrier()  # boundary: comm


def _step(ctx: Any) -> None:
    ctx.comm.barrier()  # boundary: comm


def _kept_step(ctx: Any) -> None:
    ctx.comm.barrier()  # boundary: comm


STEPS = {
    "step": _step,
    "now": lambda ctx: ctx.comm.barrier(),  # boundary: comm
}


class Box:
    def __init__(self, held: Any) -> None:
        self.held = held


class Opens:
    def __init__(self, ctx: Any) -> None:
        ctx.comm.barrier()  # boundary: comm

    def later(self, ctx: Any) -> None:
        ctx.comm.barrier()


class Unnamed:
    """No member of a closure names it, so its methods join none."""

    def __init__(self, ctx: Any) -> None:
        ctx.comm.barrier()


class Members:
    sync = staticmethod(_sync)
    exchange: Any = staticmethod(_exchange)
    EVENT_READ, EVENT_WRITE = 1, 4

    def _sync_impl(self, ctx: Any) -> None:
        ctx.comm.barrier()  # boundary: comm

    sync_too = _sync_impl

    def setup(self, ctx: RunContext, params: Any) -> None:
        global SHARED
        self._gather: Callable[[Any], list[Any] | None] = ctx.comm.gather  # boundary: comm
        self._sync = partial(ctx.comm.barrier)  # boundary: comm
        self._calls = [ctx.comm.gather]  # boundary: comm
        self._box = SimpleNamespace(gather=ctx.comm.gather)  # boundary: comm
        SHARED = ctx.comm  # boundary: comm
        self._step = _kept_step
        self._finish = _finish
        self._cast_later = lambda: cast(RunContext, None)  # boundary: comm
        self._cast_hub = cast(Any, ctx.comm)  # boundary: comm
        self._typed_hub = cast(Hub, params.hub)  # boundary: comm

    def verify(self, ctx: Any, params: Any) -> None:
        global SHARED, LATE
        self._gather(1)  # boundary: comm
        self._sync()  # boundary: comm
        self._calls[0](1)  # boundary: comm
        self._box.gather(1)  # boundary: comm
        SHARED.barrier()  # boundary: comm
        self._cast_hub.barrier()  # boundary: comm
        self._typed_hub.barrier()  # boundary: comm
        self.sync(ctx)
        self.sync_too(ctx)
        STEPS["step"](ctx)
        self._step(ctx)
        Opens(ctx)
        cast(Ctx, ctx).rank  # boundary: comm
        cast("RC", ctx).rank  # boundary: comm
        Posts()
        Calls()()
        with Enters():
            pass
        self._finish = None
        SHARED = None
        LATE = None
        PEER.comm.barrier()  # boundary: comm

    def remember_later(self) -> None:
        self._shared_later = lambda: SHARED.barrier()  # boundary: comm


@dataclass
class Posts:
    def __post_init__(self) -> None:
        SHARED.barrier()  # boundary: comm


class Calls:
    def __call__(self) -> None:
        SHARED.barrier()  # boundary: comm


class Enters:
    def __enter__(self) -> None:
        SHARED.barrier()  # boundary: comm

    def __exit__(self, *exc: object) -> None:
        SHARED.barrier()  # boundary: comm


class Hooks:
    """The base of a scenario class, so its `verify` roots the closure. It
    declares `judge` without a value, which roots nothing."""

    judge: Any

    def verify(self, ctx: Any, params: Any) -> None:
        ctx.comm.barrier()  # boundary: comm


class Registered(Hooks):
    pass


class Helper:
    """No scenario class, so its methods named like the hooks root nothing."""

    def verify(self, ctx: Any) -> None:
        ctx.comm.barrier()

    def exchange(self, ctx: Any) -> None:
        ctx.comm.barrier()

    def judge(self, ctx: Any) -> None:
        ctx.comm.barrier()


class Shadows:
    def setup(self, c: RC, params: Any) -> None:
        """The annotation of `c` reads the module's `RC`, not the local of the
        same name."""
        RC = params
        self._c = c  # boundary: comm


class Wraps:
    def setup(self, c: RC, params: Any) -> None:
        self._c = c  # boundary: comm
        self._typed = cast(RC, params)  # boundary: comm
        self._any = cast(Any, c)  # boundary: comm
        self._boxed = Box(c)  # boundary: comm
        self._held = dict(ctx=c)  # boundary: comm
        self._ctxs: list[Any] = []
        self._ctxs.append(c)  # boundary: comm
        self._by_name: dict[str, Any] = {}
        self._by_name.update(held=c)  # boundary: comm
        found = []
        found.append(c)
        self._found = found  # boundary: comm
        for each in (c,):
            self._each = each  # boundary: comm
        for gather in (c.comm.gather,):
            self._looped = gather  # boundary: comm
        self.__setattr__("_set", c)  # boundary: comm
        object.__setattr__(self, "_set_too", c)  # boundary: comm

        def keep() -> None:
            self._nested = c  # boundary: comm

        def keep_default(held: Any = c) -> None:
            self._defaulted = held  # boundary: comm

        keep()
        keep_default()
        self._chain = ChainMap({"ctx": c})  # boundary: comm
        self._ordered = OrderedDict(ctx=c)  # boundary: comm
        self._default = defaultdict(list, ctx=c)  # boundary: comm
        self._deque = deque([c])  # boundary: comm
        self._frozen = frozenset([c])  # boundary: comm
        self._listed = list([c])  # boundary: comm
        self._set_of = set([c])  # boundary: comm
        self._bag: set[Any] = set()
        self._bag.add(c)  # boundary: comm
        self._line: deque[Any] = deque()
        self._line.appendleft(c)  # boundary: comm
        self._line.extendleft([c])  # boundary: comm
        self._ctxs.extend([c])  # boundary: comm
        self._ctxs.insert(0, c)  # boundary: comm
        self._by_name.setdefault("ctx", c)  # boundary: comm
        self._by_name["ctx"] = c  # boundary: comm
        self._first, self._second = c, params  # boundary: comm
        first, *self._rest = [params, c]  # boundary: comm
        [self._listed_first, self._listed_second] = [c, params]  # boundary: comm
        self._set_literal = {c}  # boundary: comm
        self._either = c or params  # boundary: comm
        self._either_hub = c.comm if params.flag else None  # boundary: comm
        box: dict[str, Any] = {}
        box.update(run=c)
        self._box_kw = box  # boundary: comm
        self._walrus = (held := c)  # boundary: comm
        self._walrus_alias = held  # boundary: comm
        self._declared: RunContext = c  # boundary: comm
        alias = c
        self._alias = alias  # boundary: comm
        typed: Any = c
        self._typed_alias = typed  # boundary: comm
        one, two = c, params
        self._params_alias = two
        pair = (c, params)
        three, four = pair
        self._three = three  # boundary: comm
        seen: list[Any] = []
        seen.count(c)
        self._seen = seen
        self._held_list: list[Any] = []
        self._held_list += [c]  # boundary: comm
        setattr(c, "label", params)
        head, *rest_parts = [params, c]
        self._rest_alias = rest_parts  # boundary: comm

    def keep_comm(self, comm: Any) -> None:
        self._kept_comm = comm  # boundary: comm

    def keep_verify(self, v: VerifyContext) -> None:
        self._v = v  # boundary: comm

    def keep_judge(self, j: JudgeContext) -> None:
        self._j = j  # boundary: comm

    def keep_quoted(self, c: "base.RunContext") -> None:
        self._quoted = c  # boundary: comm

    def keep_dotted(self, c: base.RunContext) -> None:
        self._dotted = c  # boundary: comm

    def keep_keyword(self, *, ctx: Any) -> None:
        self._keyword = ctx  # boundary: comm

    def keep_positional(self, ctx: Any, /) -> None:
        self._positional = ctx  # boundary: comm

    def keep_many(self, *ctx: Any) -> None:
        self._many = ctx  # boundary: comm

    def keep_named(self, **comm: Any) -> None:
        self._named = comm  # boundary: comm


def local_class(ctx: RunContext) -> Any:
    class Holder:
        def keep(self) -> None:
            self._ctx = ctx  # boundary: comm

    return Holder
