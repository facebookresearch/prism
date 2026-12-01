# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The scenario boundary lint of tools/scenario_boundary.py: each planted module
of tests/fixtures/boundary/ reports exactly the sites its `# boundary:` comments
mark, the clean one reports none, the census roots the comm rule in the classes
that the registry names, no count of a benchmark module rises above
tests/fixtures/boundary_census.json, and `--write` only lowers that census."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import scenario_boundary
from scenario_boundary import CENSUS, RULES, Site, risen, scan

ROOT = Path(__file__).resolve().parents[2]
PLANTED = ROOT / "tests" / "fixtures" / "boundary"
MARK = re.compile(r"#\s*boundary:\s*([a-z ]+?)\s*$")
MODULES = scenario_boundary.benchmark_modules(ROOT)
# How many sites each planted module holds, by rule. Every module but clean.py
# breaks a rule, so a lint that stops seeing a form fails here.
SITES = {
    "catch.py": {"catch": 31},
    "clean.py": {},
    "close.py": {"close": 102},
    "comm.py": {"comm": 117},
    "deleted.py": {"comm": 1, "deleted": 30},
    "floor.py": {"floor": 10},
    "fork.py": {"fork": 5},
    "prefix.py": {"prefix": 14},
    "promise.py": {"promise": 16},
    "result.py": {"result": 28},
    "verdict.py": {"verdict": 34},
}
# The classes of each planted module that the registry would name, as the census
# reads them from the registry for a benchmark module. Only the comm rule reads
# them.
SCENARIOS = dict.fromkeys(SITES, frozenset({"Planted"})) | {
    "comm.py": frozenset({"Planted", "Keeps", "Members", "Registered"}),
}


def _marked(source: str) -> list[Site]:
    """Return one site per rule that each `# boundary:` comment of `source` names,
    at the comment's line."""
    sites = []
    for line, text in enumerate(source.splitlines(), 1):
        if (mark := MARK.search(text)) is not None:
            sites += [Site(rule, line) for rule in mark.group(1).split()]
    return sorted(sites, key=lambda s: (s.line, RULES.index(s.rule)))


@pytest.mark.parametrize("name", sorted(SITES))
def test_planted_module_reports_its_marked_sites(name: str) -> None:
    """Each form of each rule is a site at its line, and an allowed form beside it
    is none."""
    source = (PLANTED / name).read_text()
    found = scan(source, SCENARIOS[name])
    counted = {rule: n for rule in RULES if (n := sum(s.rule == rule for s in found))}
    assert (counted, found) == (SITES[name], _marked(source))


def test_every_planted_module_is_checked() -> None:
    assert sorted(p.name for p in PLANTED.glob("*.py")) == sorted(SITES)


def test_census_reads_the_benchmark_modules() -> None:
    """The census reads every module of the scenarios package but base.py and the
    registry, so an empty or moved glob cannot pass the census test unread."""
    names = [path.name for path in MODULES]
    assert ("coord.py" in names, "workers.py" in names) == (True, True)
    assert ("base.py" in names, "__init__.py" in names) == (False, False)


@pytest.mark.parametrize(
    "path",
    [
        pytest.param(p, marks=pytest.mark.integration) if p.name == "coord.py" else p
        for p in MODULES
    ],
    ids=lambda path: path.name,
)
def test_no_count_rises_above_the_census(path: Path) -> None:
    """A benchmark module holds no more sites of a rule than the census allows.
    After a change lowers a count, `python tools/scenario_boundary.py --write`
    lowers the census to match. Only a change that widens a rule raises a count,
    by hand, in the same commit. Its `coord.py` case counts the largest benchmark
    module and takes over 2 s on CI, so it runs with the integration tests."""
    limits = json.loads((ROOT / CENSUS).read_text())
    classes = scenario_boundary.registered(ROOT).get(path.name, frozenset())
    found = scenario_boundary.counts(path.read_text(), classes)
    assert risen({path.name: found}, limits) == []


def test_container_items_count_through_subscripts_alone() -> None:
    """A helper in a container counts when a subscript reads it, and not when a
    method reads it, a subscript assignment puts it there, or a tuple target
    unpacks it from a name, the forms the module docstring leaves unhandled."""
    source = (
        "import os\n"
        "OPS = {'end': os.close}\n"
        "LATER = {}\n"
        "LATER['end'] = os.close\n"
        "PAIRS = [('fd', os.close)]\n"
        "def f(fd):\n"
        "    OPS['end'](fd)\n"
        "    OPS.get('end')(fd)\n"
        "    for end in OPS.values():\n"
        "        end(fd)\n"
        "    for name, finish in OPS.items():\n"
        "        finish(fd)\n"
        "    LATER['end'](fd)\n"
        "    for name, ender in PAIRS:\n"
        "        ender(fd)\n"
    )
    assert scan(source, frozenset()) == [Site("close", 7)]


def test_rebinds_and_nested_lists_scan_in_linear_time() -> None:
    """A name rebound two hundred times through an attribute of itself or
    through a subscript of itself, and an attribute of `self` rebound two hundred
    times through itself, scan clean, and a close behind twenty levels of lists
    of two subscripts of the level below, whose bottom items are lists, and the
    close method of a name bound in turn to two members of the name before it,
    twenty levels deep, are one site each, all in under a second, since every
    read of one name or one attribute of a name shares one result, each item of
    a container is kept once, and a dotted name keeps no more than its last two
    names."""
    source = "\n".join(
        [
            "import os",
            "def climb(node):",
            *["    node = node.parent"] * 200,
            "    print(node)",
            "def walk(doc):",
            *[f"    doc = doc[{i}]" for i in range(200)],
            "    print(doc)",
            "def boxes(fd):",
            "    box0 = [[os.close], [os.close]]",
            *[f"    box{i} = [box{i - 1}[0], box{i - 1}[1]]" for i in range(1, 21)],
            "    box20[0][0](fd)",
            "def members(a0):",
            *[f"    a{i} = a{i - 1}.{m}" for i in range(1, 21) for m in "xy"],
            "    a20.close()",
            "class Climbs:",
            "    def walk(self):",
            *["        self.node = self.node.parent"] * 200,
            "        print(self.node)",
        ]
    )
    start = time.perf_counter()
    found = scan(source, frozenset())
    elapsed = time.perf_counter() - start
    assert (found, elapsed < 1.0) == ([Site("close", 428), Site("close", 470)], True)


def test_members_belong_to_the_name_they_are_bound_through() -> None:
    """A member bound through one name of an object counts when read through that
    name, and not through another name assigned the same object or a loop target
    over it, the forms the module docstring leaves unhandled."""
    source = (
        "import os\n"
        "def f(b, fd):\n"
        "    a = b\n"
        "    a.end = os.close\n"
        "    a.end(fd)\n"
        "    b.end(fd)\n"
        "    for row in a:\n"
        "        row.end(fd)\n"
    )
    assert scan(source, frozenset()) == [Site("close", 5)]


def test_forms_left_unhandled_count_no_site() -> None:
    """A keyword-only default, a dict, a `for` loop, and a parameter named `ctx`
    or annotated with a context type each count, and a positional-only default,
    a mapping that `**` unpacks into a dict, a comprehension's target, and a
    parameter of another name with no such annotation do not, the forms the
    module docstring leaves unhandled."""
    source = (
        "import os\n"
        "BASE = {'end': os.close}\n"
        "OPS = {**BASE}\n"
        "def kw(fd, *, end=os.close):\n"
        "    end(fd)\n"
        "def positional(fd, end=os.close, /):\n"
        "    end(fd)\n"
        "def unpacked(fd):\n"
        "    BASE['end'](fd)\n"
        "    OPS['end'](fd)\n"
        "class Kept:\n"
        "    def setup(self, ctx):\n"
        "        self._ctxs = []\n"
        "        for each in (ctx,):\n"
        "            self._ctxs.append(each)\n"
        "        [self._ctxs.append(kept) for kept in (ctx,)]\n"
        "    def by_name(self, ctx):\n"
        "        self._a = ctx\n"
        "    def by_type(self, run: RunContext):\n"
        "        self._b = run\n"
        "    def untyped(self, run):\n"
        "        self._c = run\n"
    )
    assert scan(source, frozenset()) == [
        Site("close", 5),
        Site("close", 9),
        Site("comm", 15),
        Site("comm", 18),
        Site("comm", 20),
    ]


def test_absorbers_returned_values_and_async_code_count_no_site() -> None:
    """A context manager other than `suppress` that absorbs errors, a value that a
    function of the module returns, a context held by a weak reference, a dict
    key, a comprehension's element, a repeated list, `dict.fromkeys`, or
    `__setitem__`, a comm member handed to `Workers`, the comm read through
    `__getattribute__`, through an imported module, or through `self` after a keep
    through the class name, an assignment to the `kind` of an error, and an
    `async for` target and an `async with` item count no site, while what an
    `async def` binds is a name of the module, all beside the forms that count,
    the forms the module docstring leaves unhandled."""
    source = (
        "import os\n"
        "import weakref\n"
        "from contextlib import suppress\n"
        "from functools import partial\n"
        "import prism_bench.runner as runner\n"
        "from prism_bench.errors import ErrorKind, VerifyMismatch\n"
        "from prism_bench.scenarios.workers import Workers\n"
        "class Quiet:\n"
        "    def __exit__(self, *exc):\n"
        "        return True\n"
        "def _wrap(ctx):\n"
        "    return ctx\n"
        "def _open(path):\n"
        "    return open(path)\n"
        "def _mismatch():\n"
        "    return VerifyMismatch\n"
        "def _broad():\n"
        "    return Exception\n"
        "def absorbs(work, stack, path, err):\n"
        "    with Quiet(Exception), partial(suppress, Exception)(), _open(path):\n"
        "        stack.push(lambda *exc: True)\n"
        "    with suppress(Exception), open(path):\n"
        "        work()\n"
        "    try:\n"
        "        work()\n"
        "    except _broad():\n"
        "        err.kind = ErrorKind.VERIFY_MISMATCH\n"
        "    raise _mismatch()('returned by a function')\n"
        "async def waits(fd, path, close):\n"
        "    shut = os.close\n"
        "    async for end in (os.close,):\n"
        "        end(fd)\n"
        "    async with open(path), suppress(Exception):\n"
        "        pass\n"
        "def reads(fd):\n"
        "    shut(fd)\n"
        "class P:\n"
        "    def setup(self, ctx, params):\n"
        "        self._weak = weakref.ref(ctx)\n"
        "        self._keyed = {ctx: 1}\n"
        "        self._comprehended = [c for c in (ctx,)]\n"
        "        self._repeated = [ctx] * 2\n"
        "        self._keys = dict.fromkeys([ctx])\n"
        "        self._table.__setitem__('ctx', ctx)\n"
        "        self._wrapped = _wrap(ctx)\n"
        "        self._workers = Workers(ctx.comm.check_alive)\n"
        "        self._listed = [ctx]\n"
        "        P.hub = ctx.comm\n"
        "    def verify(self, ctx, params):\n"
        "        ctx.__getattribute__('comm').barrier()\n"
        "        object.__getattribute__(ctx, 'comm').barrier()\n"
        "        runner.ACTIVE.comm.barrier()\n"
        "        self.hub.barrier()\n"
        "        ctx.comm.barrier()\n"
    )
    assert scan(source, frozenset({"P"})) == [
        Site("catch", 22),
        Site("close", 22),
        Site("close", 36),
        Site("comm", 47),
        Site("comm", 48),
        Site("comm", 54),
    ]


def test_risen_names_each_count_above_its_limit() -> None:
    zero = dict.fromkeys(RULES, 0)
    found = {
        "a.py": {**zero, "verdict": 2, "comm": 1},
        "new.py": {**zero, "close": 1},
    }
    limits = {"a.py": {**zero, "verdict": 1, "comm": 1}}
    assert risen(found, limits) == ["a.py verdict 2 > 1", "new.py close 1 > 0"]


def _tree(root: Path, module: str, census: dict[str, dict[str, int]]) -> None:
    scenarios = root / "src" / "prism_bench" / "scenarios"
    scenarios.mkdir(parents=True)
    (scenarios / "__init__.py").write_text(
        "NAMES: list[str] = []\n"
        'REGISTRY: dict[str, str] = {"one.one": "prism_bench.scenarios.one:One"}\n'
    )
    (scenarios / "base.py").write_text("raise VerifyMismatch('outside the census')\n")
    (scenarios / "one.py").write_text(module)
    (scenarios / "two.py").write_text("print('no row, and no site')\n")
    (root / CENSUS).parent.mkdir(parents=True)
    (root / CENSUS).write_text(json.dumps(census))


def test_census_roots_the_comm_rule_in_registered_classes(tmp_path: Path) -> None:
    """Only the hooks of the class that the registry names, and of its base in
    the module, root the comm rule, so a helper's method of the same name, which
    a phase calls, is no site."""
    module = (
        "class Base:\n"
        "    def verify(self, ctx, params):\n"
        "        ctx.comm.barrier()\n\n\n"
        "class One(Base):\n"
        "    def exchange(self, ctx, params):\n"
        "        return ctx.comm.gather(1)\n\n\n"
        "class Helper:\n"
        "    def verify(self, ctx):\n"
        "        ctx.comm.barrier()\n\n"
        "    def exchange(self, ctx):\n"
        "        ctx.comm.barrier()\n"
    )
    _tree(tmp_path, module, {})
    zero = dict.fromkeys(RULES, 0)
    assert scenario_boundary.census(tmp_path) == {
        "one.py": {**zero, "comm": 2},
        "two.py": zero,
    }


def test_hooks_inherited_from_another_module_root_nothing(tmp_path: Path) -> None:
    """A registered class that inherits `verify` from a class of another benchmark
    module roots the comm rule in neither module, the form the module docstring
    leaves unhandled, while a base in its own module roots it."""
    base = (
        "class Base:\n    def verify(self, ctx, params):\n        ctx.comm.barrier()\n"
    )
    _tree(tmp_path, base + "\n\nclass One(Base):\n    pass\n", {})
    scenarios = tmp_path / scenario_boundary.SCENARIOS
    (scenarios / "two.py").write_text(base)
    (scenarios / "three.py").write_text(
        "from prism_bench.scenarios.two import Base\n\n\nclass Three(Base):\n    pass\n"
    )
    (tmp_path / scenario_boundary.REGISTRY).write_text(
        "REGISTRY: dict[str, str] = {\n"
        '    "one.one": "prism_bench.scenarios.one:One",\n'
        '    "three.three": "prism_bench.scenarios.three:Three",\n'
        "}\n"
    )
    zero = dict.fromkeys(RULES, 0)
    assert scenario_boundary.census(tmp_path) == {
        "one.py": {**zero, "comm": 1},
        "three.py": zero,
        "two.py": zero,
    }


def test_sites_names_each_site_with_the_registered_classes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--sites` prints each site of each benchmark module, with the comm rule
    rooted in the class that the registry names."""
    module = (
        "class One:\n"
        "    def verify(self, ctx, params):\n"
        "        ctx.comm.barrier()\n"
        "        raise VerifyMismatch('x')\n"
    )
    zero = dict.fromkeys(RULES, 0)
    _tree(tmp_path, module, {"one.py": {**zero, "verdict": 1, "comm": 1}})
    code = scenario_boundary.main(["--root", str(tmp_path), "--sites"])
    assert (code, capsys.readouterr().out) == (
        0,
        (
            "src/prism_bench/scenarios/one.py:3: comm\n"
            "src/prism_bench/scenarios/one.py:4: verdict\n"
        ),
    )


def test_registered_needs_the_registry_literal(tmp_path: Path) -> None:
    """A registry that binds `REGISTRY` with no annotation fails the census instead
    of leaving every comm rule without a root."""
    _tree(tmp_path, "print('a module')\n", {})
    (tmp_path / scenario_boundary.REGISTRY).write_text(
        'REGISTRY = {"one.one": "prism_bench.scenarios.one:One"}\n'
    )
    with pytest.raises(ValueError, match="binds no annotated REGISTRY"):
        scenario_boundary.census(tmp_path)


def test_write_lowers_the_census_and_drops_gone_modules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zero = dict.fromkeys(RULES, 0)
    census = {"gone.py": {**zero, "close": 4}, "one.py": {**zero, "verdict": 3}}
    _tree(tmp_path, "raise VerifyMismatch('x')\n", census)
    code = scenario_boundary.main(["--root", str(tmp_path), "--write"])
    assert (code, (tmp_path / CENSUS).read_text(), capsys.readouterr().err) == (
        0,
        (
            '{\n  "one.py": {"verdict": 1, "comm": 0, "catch": 0, "promise": 0, '
            '"close": 0, "deleted": 0, "floor": 0, "fork": 0, "prefix": 0, "result": 0}\n}\n'
        ),
        "",
    )


def test_counts_print_as_a_table_and_fail_when_one_rose(tmp_path: Path) -> None:
    """With no flag, `python tools/scenario_boundary.py` prints each module's
    counts and the totals, and exits 1 naming each count above the census."""
    zero = dict.fromkeys(RULES, 0)
    _tree(tmp_path, "raise VerifyMismatch('x')\n", {"one.py": zero})
    run = [sys.executable, scenario_boundary.__file__, "--root", str(tmp_path)]
    out = subprocess.run(run, capture_output=True, text=True, check=False)
    assert (out.returncode, out.stdout, out.stderr) == (
        1,
        (
            "module  verdict     comm    catch  promise    close  deleted    floor     fork   prefix   result\n"
            "one.py        1        0        0        0        0        0        0        0        0        0\n"
            "two.py        0        0        0        0        0        0        0        0        0        0\n"
            "total         1        0        0        0        0        0        0        0        0        0\n"
        ),
        "scenario_boundary: risen above the census: one.py verdict 1 > 0\n",
    )


def test_write_never_raises_a_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    zero = dict.fromkeys(RULES, 0)
    module = "import os\n\n\ndef f(fd):\n    os.close(fd)\n    os.close(fd)\n"
    _tree(tmp_path, module, {"one.py": {**zero, "close": 1}})
    code = scenario_boundary.main(["--root", str(tmp_path), "--write"])
    assert (
        code,
        json.loads((tmp_path / CENSUS).read_text()),
        capsys.readouterr().err,
    ) == (
        1,
        {"one.py": {**zero, "close": 1}},
        "scenario_boundary: risen above the census: one.py close 2 > 1\n",
    )
