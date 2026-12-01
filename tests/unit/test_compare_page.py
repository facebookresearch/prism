# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The compare page that `prism report --out` writes as `explorer/compare.html`: the
points and target facts of its embedded view, its side-by-side rows against the text
report's, its lines and x values, a page that loads nothing and names no verdict,
and, under node, the benchmark and part that its script opens, the pins it keeps
from the URL and a chip click, the color and marker shape of each line, the
side-by-side blocks of the chosen runs, and the CDF of each line."""

import itertools
import json
import re
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
from support import fake_dom
from support.node import needs_node
from support.records import (
    T0,
    fio_open_cdf_repeats,
    fio_top_bin_doc,
    interval_phase,
    make_phase,
    make_record,
)
from test_run_page import fio_cdf_readout

from prism_bench.cli import main
from prism_bench.dashboard.compare_page import (
    CompareTarget,
    CompareView,
    compare_view,
    render_compare,
)
from prism_bench.dashboard.explorer import ExplorerRun, build_explorer
from prism_bench.dashboard.run_page import run_view
from prism_bench.errors import ErrorKind
from prism_bench.plan.model import NeighborSpec
from prism_bench.record import ErrorInfo, RunRecord
from prism_bench.summary import Aggregate, Summary, build_summary


def write(
    run_id: str,
    hour: int,
    op_ns: int,
    fs_type: str = "ext4",
    platform: str = "Linux-6.1-x86_64",
    options: dict[str, str] | None = None,
    source: str = "/dev/loop0",
    torch: str | None = None,
    nodes: Sequence[int] = (0, 0),
    size: int = 4096,
    source_digest: str | None = None,
    client_idle: bool | None = None,
    params: dict[str, Any] | None = None,
    *,
    ops: int = 4,
) -> RunRecord:
    """Return a `data.write` record of `size`-byte files on `/mnt/<fs_type>`, with
    `params` beside `file_size`, started `hour` hours after `T0`, one rank per entry
    of `nodes` on that node, each writing 1 MB in `ops` ops over `op_ns`."""
    start = T0 + timedelta(hours=hour)
    record = make_record(
        make_phase(
            [(n, op_ns, 10**6, ops) for n in nodes],
            name=f"write-{size}",
            started_at=start,
        ),
        params={"file_size": [size], **(params or {})},
        run_id=run_id,
        started_at=start,
        path=f"/mnt/{fs_type}",
        fs_type=fs_type,
    )
    tool = record.tool.model_copy(
        update={
            "platform": platform,
            "torch_version": torch,
            "source_digest": source_digest,
        }
    )
    target = record.target.model_copy(
        update={"mount_options": options or {}, "mount_source": source}
    )
    return record.model_copy(
        update={"tool": tool, "target": target, "client_idle": client_idle}
    )


def compared(**runs: list[RunRecord]) -> tuple[list[ExplorerRun], Summary]:
    records = [r for rs in runs.values() for r in rs]
    names = {r.run_id: name for name, rs in runs.items() for r in rs}
    summary = build_summary(records, runs=names)
    return build_explorer(summary, {f"{r.run_id}.json": r for r in records}), summary


def explore(**runs: list[RunRecord]) -> list[ExplorerRun]:
    return compared(**runs)[0]


def view(**runs: list[RunRecord]) -> CompareView:
    return compare_view(*compared(**runs))


def drawn(
    runs: dict[str, list[RunRecord]], search: str, element: str, *clicks: str
) -> Any:
    """Return the element whose id is `element` on the compare page of `runs` at
    `search`, after a click on each chip of `clicks`, as `fake_dom.js` prints it."""
    return dom(render_compare(*compared(**runs)), search, element, *clicks)


def dom(page: str, search: str, element: str, *clicks: str) -> Any:
    """Return the element whose id is `element` on `page` at `search`, after a click
    on each chip of `clicks`, as `fake_dom.js` prints it."""
    return fake_dom.dom(page, element, search, *clicks)


def test_view_holds_each_runs_points_and_target_facts() -> None:
    """Run a writes 2 MB in 1.0, 0.8, and 1.25 s from one PRISM build. Run b writes
    it in 2 s twice on NFS through two server addresses, once with a busy client,
    and its build recorded no source digest. Each point keeps its run, its line, and
    the run page's numbers and caveats, and each part keeps the run page's metrics.
    Each target keeps every value of its facts, without the server and client
    address options."""
    nfs = {"addr": "10.0.0.1", "clientaddr": "10.0.0.5", "hard": "", "nconnect": "8"}
    cv = view(
        a=[
            write(f"a{h}", h, ns, torch="2.7.1", source_digest="f6f3eb812ee1")
            for h, ns in ((0, 10**9), (1, 8 * 10**8), (2, 125 * 10**7))
        ],
        b=[
            write(f"b{h}", h, 2 * 10**9, "nfs4", kernel, nfs, source, client_idle=idle)
            for h, kernel, source, idle in (
                (5, "Linux-6.8-x86_64", "10.0.0.1:/home", False),
                (6, "Linux-6.9-x86_64", "10.0.0.2:/home", True),
            )
        ],
    )
    assert [(r.id, r.name, r.targets) for r in cv.runs] == [
        (
            "a",
            "a",
            [
                CompareTarget(
                    label="a",
                    details=[
                        ("filesystem", "ext4"),
                        ("export", "/dev/loop0"),
                        ("mount options", "none"),
                        ("kernel", "Linux-6.1-x86_64"),
                        ("PRISM build", "f6f3eb812ee1"),
                        ("torch version", "2.7.1"),
                        ("time window", "2026-10-01 12:00 to 14:00 UTC"),
                    ],
                )
            ],
        ),
        (
            "b",
            "b",
            [
                CompareTarget(
                    label="b",
                    details=[
                        ("filesystem", "nfs4"),
                        ("export", "10.0.0.1:/home, 10.0.0.2:/home"),
                        ("mount options", "hard, nconnect=8"),
                        ("kernel", "Linux-6.8-x86_64, Linux-6.9-x86_64"),
                        ("PRISM build", "0.1.0"),
                        ("torch version", "not installed"),
                        ("time window", "2026-10-01 17:00 to 18:00 UTC"),
                    ],
                )
            ],
        ),
    ]
    (bench,) = cv.benchmarks
    (part,) = bench.parts
    assert (bench.name, part.id, part.meaning, part.default, part.dims) == (
        "data.write",
        "write",
        (
            "Op meaning not recorded: the records come from an older PRISM, so the page "
            "cannot tell whether op latency is a per-rank completion time."
        ),
        "throughput",
        [],
    )
    assert [m.id for m in part.metrics] == [
        "throughput",
        "steady_throughput",
        "ops",
        "p50",
        "p90",
        "p99",
        "p99.9",
        "max",
    ]
    a, b = part.points
    assert (a.run, a.series, a.repeats, a.caveats, a.solid) == ("a", "a", 3, "", True)
    assert a.values["throughput"] == ("2.00 MB/s", "1.60 MB/s to 2.50 MB/s")
    assert a.numbers["throughput"] == Aggregate(median=2e6, min=1.6e6, max=2.5e6)
    assert (b.run, b.series, b.repeats, b.solid) == ("b", "b", 2, False)
    assert (b.caveats, b.values["throughput"]) == ("busy client", ("1.00 MB/s", ""))


def test_points_carry_the_repeats_that_hold_each_metric() -> None:
    """Run a's repeats of 6, 220, and 9 ops reach the 100 ops of a p99 only in the
    one of 220, so its point holds p99 from 1 of 3 repeats, which the page's
    hollow rule reads, and says so beside its p99. Two of run b's repeats hold a
    p99, so its note gives their min to max, then the count."""

    def run(name: str, fs_type: str, shape: list[tuple[int, int]]) -> list[RunRecord]:
        found = []
        for hour, (ops, op_ns) in enumerate(shape):
            start = T0 + timedelta(hours=hour)
            phase = make_phase(
                [(0, ops * op_ns, ops * 4096, ops)], name="write-4096", started_at=start
            )
            found.append(
                make_record(
                    phase,
                    params={"file_size": [4096]},
                    run_id=f"{name}{hour}",
                    started_at=start,
                    path=f"/mnt/{fs_type}",
                    fs_type=fs_type,
                )
            )
        return found

    ms = 10**6
    cv = view(
        a=run("a", "ext4", [(6, 5_410_000), (220, 5_410_000), (9, 5_410_000)]),
        b=run("b", "xfs", [(220, 4 * ms), (6, 5 * ms), (220, 6 * ms)]),
    )
    (part,) = cv.benchmarks[0].parts
    assert [(p.run, p.metric_repeats["p99"], p.values["p99"]) for p in part.points] == [
        ("a", 1, ("5.41 ms", "from 1 of 3 repeats")),
        ("b", 2, ("4.00 ms", "4.00 ms to 6.00 ms, from 2 of 3 repeats")),
    ]


def test_rate_percentiles_carry_their_rate() -> None:
    """Run b's 100 ms intervals move twice run a's bytes, 2 to 200 MB against 1 to
    100 MB, so its throughput p50 over intervals, 1 GB/s, is twice a's 500 MB/s.
    The part offers the run page's rate percentiles with the rate each counts, so
    the page draws their axis in bytes per second."""

    def read(run: str, scale: int, fs_type: str) -> RunRecord:
        nbytes = [(k + 1) * scale * 10**6 for k in range(100)]
        return make_record(
            interval_phase([2] * 100, nbytes, 10 * 10**9, "read-1048576"),
            scenario="data.read",
            params={"file_size": [1048576]},
            run_id=f"{run}0",
            path=f"/mnt/{fs_type}",
            fs_type=fs_type,
        )

    cv = view(a=[read("a", 1, "ext4")], b=[read("b", 2, "xfs")])
    (bench,) = cv.benchmarks
    (part,) = bench.parts
    assert [(m.id, m.rate) for m in part.metrics if m.id.startswith("throughput")] == [
        ("throughput", "throughput"),
        ("throughput-p1", "throughput"),
        ("throughput-p10", "throughput"),
        ("throughput-p50", "throughput"),
        ("throughput-p90", "throughput"),
        ("throughput-p99", "throughput"),
    ]
    assert [(p.run, p.values["throughput-p50"]) for p in part.points] == [
        ("a", ("500.00 MB/s", "")),
        ("b", ("1.00 GB/s", "")),
    ]


def test_each_target_of_a_run_is_a_line_with_its_own_facts() -> None:
    """Run a writes to an NFS export and a local xfs disk in one job, and run b
    writes to two NFS exports mounted at one path and to a local xfs disk. Each
    target is a line and a column of facts of its own, with the exports of its own
    records only."""
    home, data = "10.0.0.1:/home", "10.0.0.1:/data"
    job = write("a0", 0, 10**9, "nfs4", source=home)
    disk = write("a0", 0, 10**9, "xfs").target
    cv = view(
        a=[job.model_copy(update={"targets": [job.target, disk]})],
        b=[
            write("b0", 1, 10**9, "nfs4", source=home),
            write("b1", 2, 10**9, "nfs4", source=data),
            write("b2", 3, 10**9, "xfs"),
        ],
    )
    assert [[(t.label, t.details[:2]) for t in r.targets] for r in cv.runs] == [
        [
            (
                "a nfs4:/mnt/nfs4,xfs:/mnt/xfs",
                [
                    ("filesystem", "nfs4,xfs"),
                    (
                        "export",
                        "nfs4:/mnt/nfs4 10.0.0.1:/home; xfs:/mnt/xfs /dev/loop0",
                    ),
                ],
            )
        ],
        [
            ("b nfs4:/mnt/nfs4 (/data)", [("filesystem", "nfs4"), ("export", data)]),
            ("b nfs4:/mnt/nfs4 (/home)", [("filesystem", "nfs4"), ("export", home)]),
            ("b xfs:/mnt/xfs", [("filesystem", "xfs"), ("export", "/dev/loop0")]),
        ],
    ]
    (part,) = cv.benchmarks[0].parts
    assert part.dims == []
    assert [(p.run, p.series) for p in part.points] == [
        ("a", "a nfs4:/mnt/nfs4,xfs:/mnt/xfs"),
        ("b", "b nfs4:/mnt/nfs4 (/data)"),
        ("b", "b nfs4:/mnt/nfs4 (/home)"),
        ("b", "b xfs:/mnt/xfs"),
    ]


def test_a_job_on_several_mounts_gives_each_mounts_facts_in_target_order() -> None:
    """Runs a and b each write to a local xfs disk and an NFS export in one job, in
    that order, with the export mounted with `nconnect=1` in a and `nconnect=8` in
    b. The export and the mount options give each mount's values after its
    `<fs_type>:<path template>`, in the job's target order, without the address
    options."""
    runs = {}
    for hour, (run, nconnect) in enumerate((("a", "1"), ("b", "8"))):
        disk = write(f"{run}0", hour, 10**9, "xfs", options={"noatime": ""})
        nfs = {"addr": "10.0.0.1", "hard": "", "nconnect": nconnect}
        share = write(
            f"{run}0", hour, 10**9, "nfs4", options=nfs, source="10.0.0.1:/home"
        )
        runs[run] = [disk.model_copy(update={"targets": [disk.target, share.target]})]
    cv = view(**runs)
    assert [r.targets for r in cv.runs] == [
        [
            CompareTarget(
                label=run,
                details=[
                    ("filesystem", "xfs,nfs4"),
                    (
                        "export",
                        "xfs:/mnt/xfs /dev/loop0; nfs4:/mnt/nfs4 10.0.0.1:/home",
                    ),
                    (
                        "mount options",
                        f"xfs:/mnt/xfs noatime; nfs4:/mnt/nfs4 hard, nconnect={nconnect}",
                    ),
                    ("kernel", "Linux-6.1-x86_64"),
                    ("PRISM build", "0.1.0"),
                    ("torch version", "not installed"),
                    ("time window", f"2026-10-01 {at} to {at} UTC"),
                ],
            )
        ]
        for run, nconnect, at in (("a", "1", "12:00"), ("b", "8", "13:00"))
    ]


def swept(run_id: str, hour: int) -> RunRecord:
    """Return a `data.write` record of a node sweep of 1 on 2 nodes, one rank per
    node."""
    start = T0 + timedelta(hours=hour)
    return make_record(
        *(
            make_phase(
                [(n, 10**9, 10**6, 4)],
                first_rank=n,
                name="write-4096",
                started_at=start,
                sweep_nodes=[n],
            )
            for n in (0, 1)
        ),
        params={"file_size": [4096], "node_sweep": 1},
        run_id=run_id,
        started_at=start,
    )


def test_node_sweep_sub_phases_are_points_of_each_run() -> None:
    cv = view(a=[swept("a0", 0)], b=[swept("b0", 1)])
    (part,) = cv.benchmarks[0].parts
    assert [(p.run, p.at) for p in part.points] == [
        ("a", {"sweep_nodes": "0"}),
        ("a", {"sweep_nodes": "1"}),
        ("b", {"sweep_nodes": "0"}),
        ("b", {"sweep_nodes": "1"}),
    ]


def test_points_keep_their_scale_coordinates() -> None:
    """Each run writes on 1 rank on 1 node and on 2 ranks on 2 nodes. Each point
    keeps its ranks and nodes, from which the page's script picks the x axis and
    the scale coordinates that move with it."""
    cv = view(
        a=[write("a1", 0, 10**9, nodes=[0]), write("a2", 1, 10**9, nodes=[0, 1])],
        b=[
            write("b1", 2, 10**9, "xfs", nodes=[0]),
            write("b2", 3, 10**9, "xfs", nodes=[0, 1]),
        ],
    )
    (part,) = cv.benchmarks[0].parts
    assert [(d.key, d.values) for d in part.dims] == [
        ("ranks", ["1", "2"]),
        ("nodes", ["1", "2"]),
    ]
    assert [(p.series, p.at) for p in part.points] == [
        ("a", {"ranks": "1", "nodes": "1"}),
        ("a", {"ranks": "2", "nodes": "2"}),
        ("b", {"ranks": "1", "nodes": "1"}),
        ("b", {"ranks": "2", "nodes": "2"}),
    ]


def label(k: dict[str, Any]) -> str:
    """Return the text of the Overlay's x label `k`, its tspans' lines joined by
    newlines."""
    return "\n".join(t["text"] for t in k["children"])


def x_axis(runs: dict[str, list[RunRecord]], search: str) -> tuple[str, list[Any]]:
    """Return the height of the Overlay chart of `runs` at `search` and each of its
    x labels: the label's lines joined by newlines, then each line's `dy`."""
    svg = drawn(runs, search, "chart")["children"][0]
    labels = [
        (label(k), [t["attrs"]["dy"] for t in k["children"]])
        for k in svg["children"]
        if k["tag"] == "text" and k["children"]
    ]
    return svg["attrs"]["height"], labels


@needs_node
def test_x_labels_are_the_run_page_ticks() -> None:
    """Along ranks, each x label names the ranks over the nodes and ranks per
    node, one line a tspan under the first, and the chart deepens by a line's
    14 px for the second line: 12 px over a 260 px plot, 28 px for one line, and
    14 more. With nine rank counts on the log2 axis, the closest step, 8 to 9
    ranks, is narrower than a label, so the labels stand on end, each line
    beside the one before, the two centred on the label's x. That step is also
    under the 34 px that two upright lines and their gap need, so every second
    label is drawn.
    With 24 rank counts the closest step, 23 to 24 ranks, is narrower still, and
    every fifth label is drawn."""
    two = {
        run: [write(f"{run}{n}", n, 10**9, nodes=range(n)) for n in (1, 2)]
        for run in "ab"
    }
    assert x_axis(two, "?runs=a,b&x=ranks") == (
        "314",
        [
            ("1 rank\n1 node × 1", ["0", "14"]),
            ("2 ranks\n2 nodes × 1", ["0", "14"]),
        ],
    )
    nine = {
        run: [write(f"{run}{n}", n, 10**9, nodes=[0] * n) for n in range(1, 10)]
        for run in "ab"
    }
    _, upright = x_axis(nine, "?runs=a,b&x=ranks")
    assert upright[0] == ("1 rank\n1 node × 1", ["-7", "14"])
    assert [label.split("\n")[0] for label, _ in upright] == [
        f"{n} rank{'s' if n > 1 else ''}" for n in range(1, 10, 2)
    ]
    many = {
        "a": [write(f"a{n}", n, 10**9, nodes=[0] * n) for n in range(1, 25)],
        "b": [write("b1", 1, 10**9, nodes=[0])],
    }
    _, sparse = x_axis(many, "?runs=a,b&x=ranks")
    assert [label.split("\n")[0] for label, _ in sparse] == [
        f"{n} rank{'s' if n > 1 else ''}" for n in range(1, 25, 5)
    ]


@needs_node
def test_wire_ops_per_op_ticks_read_plain_counts() -> None:
    """The Overlay's y axis of wire ops per op reads plain counts, not times."""
    runs = {
        run: [
            r.model_copy(
                update={"phases": [r.phases[0].model_copy(update={"wire_per_op": w})]}
            )
            for r, w in zip(
                (write(f"{run}{n}", n, 10**9, nodes=range(n)) for n in (1, 2)),
                (40.0, 50.0),
            )
        ]
        for run in "ab"
    }
    svg = drawn(runs, "?runs=a,b&x=ranks&m=wire_per_op", "chart")["children"][0]
    assert [
        k["text"]
        for k in svg["children"]
        if k["tag"] == "text" and k["attrs"]["text-anchor"] == "end"
    ] == ["0", "10", "20", "30", "40", "50"]


@needs_node
def test_x_labels_name_only_the_chosen_runs_placements() -> None:
    """Runs a and b ran 8 ranks on 1 node with 4 KiB files, and run c on 2 nodes
    with 4 KiB files and on 4 nodes with 8 KiB files. With a and b chosen, the
    8 ranks label names only the 1 node placement. With c chosen too, at the
    4 KiB the page opens on, it adds 2 nodes but not 4, and with the file size
    pinned at 8 KiB it names only 4 nodes."""
    runs = {
        "a": [write("a1", 1, 10**9, nodes=[0]), write("a8", 2, 10**9, nodes=[0] * 8)],
        "b": [write("b8", 3, 10**9, nodes=[0] * 8)],
        "c": [
            write("c2", 4, 10**9, nodes=[0, 1] * 4),
            write("c4", 5, 10**9, nodes=[0, 1, 2, 3] * 2, size=8192),
        ],
    }
    labels = {
        search: [label for label, _ in x_axis(runs, f"?runs={search}&x=ranks")[1]]
        for search in ("a,b", "a,b,c", "a,b,c&pin.file_size=8%20KiB")
    }
    assert labels == {
        "a,b": ["1 rank\n1 node × 1", "8 ranks\n1 node × 8"],
        "a,b,c": ["1 rank\n1 node × 1", "8 ranks\n1 node × 8\n2 nodes × 4"],
        "a,b,c&pin.file_size=8%20KiB": ["8 ranks\n4 nodes × 2"],
    }


@needs_node
@pytest.mark.parametrize(
    ("placements", "x", "points"),
    [
        pytest.param(
            [(1, 1), (2, 2), (4, 4), (8, 8), (4, 1)], "nodes", 4, id="shared-node"
        ),
        pytest.param(
            [(1, 1), (2, 2), (4, 4), (8, 8), (4, 1)], "", 4, id="shared-node-default"
        ),
        pytest.param([(1, 1), (2, 2)], "ranks", 2, id="clean"),
    ],
)
def test_overlay_draws_a_node_sweep_at_one_rank_per_node_as_one_line(
    placements: list[tuple[int, int]], x: str, points: int
) -> None:
    """In `shared-node`, each run writes on 1 rank per node at 1, 2, 4, and 8 nodes
    and on 4 ranks of 1 node, so two points of each run sit at 1 node. Along nodes
    the ranks then move with the x axis and ranks per node holds at 1, so each run
    draws one line through 4 points. With no x in the URL, the Overlay opens along
    the nodes, as the run page's answer reads these points. In `clean`, no two
    points share a node count, so along ranks both nodes and ranks per node move,
    and 1 rank on 1 node and 2 on 2 make one line."""
    runs = {
        run: [
            write(
                f"{run}{i}", first + i, 10**9, fs, nodes=[k * n // r for k in range(r)]
            )
            for i, (r, n) in enumerate(placements)
        ]
        for run, first, fs in (("a", 0, "ext4"), ("b", 10, "xfs"))
    }
    svg = drawn(runs, f"?runs=a,b&x={x}", "chart")["children"][0]
    assert {
        g["attrs"]["data-series"]: [
            len(k["attrs"]["points"].split())
            for k in g["children"]
            if k["tag"] == "polyline"
        ]
        for g in svg["children"]
        if g["tag"] == "g"
    } == {"a": [points], "b": [points]}


@needs_node
def test_overlay_leaves_a_no_call_line_unjoined() -> None:
    """Run a writes on 2 ranks of 2 nodes and on 4 ranks of 1 node, a step that
    changes both the node count and the ranks per node, so its run page makes no
    scaling call on that line. Run b writes on 2 ranks of 2 nodes and on 4 ranks
    of 2 nodes, a step that holds the node count. Along ranks the Overlay joins
    b's marks, draws a's marks and whiskers unjoined, and names a in the legend
    with the reason. It joined a's marks too."""
    shapes = {"a": ("ext4", [(2, 2), (4, 1)]), "b": ("xfs", [(2, 2), (4, 2)])}
    runs = {
        run: [
            write(
                f"{run}{i}", 10 * k + i, 10**9, fs, nodes=[j * n // r for j in range(r)]
            )
            for i, (r, n) in enumerate(placements)
        ]
        for k, (run, (fs, placements)) in enumerate(shapes.items())
    }
    svg, legend = drawn(runs, "?runs=a,b&x=ranks", "chart")["children"]
    assert {
        "drawn": {
            g["attrs"]["data-series"]: [k["tag"] for k in g["children"]]
            for g in svg["children"]
            if g["tag"] == "g"
        },
        "note": legend["children"][-1]["text"],
    } == {
        "drawn": {
            "a": ["line", "circle", "line", "circle"],
            "b": ["polyline", "line", "rect", "line", "rect"],
        },
        "note": (
            "a: marks unjoined, because a step changes both the node count and the "
            "ranks per node."
        ),
    }


def test_sizes_that_iec_units_round_alike_stay_apart() -> None:
    """1048577 and 1048575 bytes print in bytes with thousands separators, because
    IEC units would round them to `1 MiB` and `1024 KiB`, and 1.5 MiB and 1 TiB,
    which they give exactly, stay `1.5 MiB` and `1 TiB`. Each size is an x value of
    its own, also when one run holds several."""
    mib = 2**20
    cv = view(
        a=[write(f"a{h}", h, 10**9, size=mib) for h in (0, 1, 2)],
        b=[write(f"b{h}", h, 10**9, "xfs", size=mib + 1) for h in (3, 4, 5)],
        c=[
            write(f"c{h}-{s}", h, 10**9, "btrfs", size=s)
            for h in (6, 7, 8)
            for s in (mib - 1, mib, mib + 1, 3 * mib // 2, 2**40)
        ],
    )
    (part,) = cv.benchmarks[0].parts
    assert [(d.key, d.values) for d in part.dims] == [
        ("file_size", ["1,048,575 B", "1 MiB", "1,048,577 B", "1.5 MiB", "1 TiB"])
    ]
    assert sorted((p.run, p.at["file_size"]) for p in part.points) == [
        ("a", "1 MiB"),
        ("b", "1,048,577 B"),
        ("c", "1 MiB"),
        ("c", "1 TiB"),
        ("c", "1,048,575 B"),
        ("c", "1,048,577 B"),
        ("c", "1.5 MiB"),
    ]


def beside(
    run_id: str,
    hour: int,
    placement: Literal["separate_nodes", "same_nodes"],
    files: int = 10,
    *,
    neighbor_params: dict[str, Any] | None = None,
) -> RunRecord:
    """Return a 2-rank metadata.create victim of `files` files per rank beside a
    2-rank data.write neighbor placed by `placement`, with `neighbor_params`."""
    start = T0 + timedelta(hours=hour)
    record = make_record(
        make_phase(
            [(0, 10**9, 0, 4)] * 2,
            name="create",
            role="victim",
            pass_="contended",
            started_at=start,
        ),
        make_phase(
            [(1, 10**9, 4096, 4)] * 2,
            first_rank=2,
            name="write-4096",
            role="neighbor",
            started_at=start,
        ),
        scenario="metadata.create",
        params={"files_per_rank": files},
        run_id=run_id,
        started_at=start,
    )
    spec = NeighborSpec(
        ranks=2,
        scenario="data.write",
        placement=placement,
        params=neighbor_params or {},
    )
    return record.model_copy(update={"neighbor": spec})


def test_points_alike_in_one_target_are_lines_of_their_own() -> None:
    """Run a's two neighbor jobs at 10 files per rank differ only in placement,
    which the run's `ExplorerRun` does not carry, so they name their cell ids and
    neither joins the other's line. Run a's job at 20 files per rank and both jobs
    of run b share their coordinates with no other point of their target, so they
    keep their target's line."""
    cv = view(
        a=[
            beside("a1", 0, "separate_nodes"),
            beside("a2", 1, "same_nodes"),
            beside("a3", 2, "separate_nodes", files=20),
        ],
        b=[
            beside("b1", 3, "separate_nodes"),
            beside("b2", 4, "separate_nodes", files=20),
        ],
    )
    for bench in cv.benchmarks:
        (part,) = bench.parts
        assert sorted((p.series, *p.at.values()) for p in part.points) == [
            ("a", "20"),
            ("a, cell 67c462c0d8f2", "10"),
            ("a, cell 8836ff335a13", "10"),
            ("b", "10"),
            ("b", "20"),
        ]


@needs_node
def test_compare_keeps_a_target_apart_from_a_cell_line_with_its_name() -> None:
    """Run `a` has two neighbor placements that get per-cell lines. Its third
    target path, `/mnt/fixture, cell 67c462c0d8f2`, reads like one of those lines.
    Run `b` has the ordinary target `/regular`. The chart, the Numbers table,
    and the CDF table each keep four lines."""

    def on(record: RunRecord, path: str) -> RunRecord:
        target = record.target.model_copy(update={"path": path, "path_template": path})
        return record.model_copy(update={"target": target})

    runs = {
        "a": [
            beside("a1", 0, "separate_nodes"),
            beside("a2", 1, "same_nodes"),
            on(beside("a3", 2, "separate_nodes"), "/mnt/fixture, cell 67c462c0d8f2"),
        ],
        "b": [on(beside("b1", 3, "separate_nodes"), "/regular")],
    }
    page = render_compare(*compared(**runs))
    search = "?runs=a,b"
    svg = dom(page, search, "chart")["children"][0]
    labels = [
        "a ext4:/mnt/fixture, cell 67c462c0d8f2",
        "a ext4:/mnt/fixture, cell 67c462c0d8f2",
        "a ext4:/mnt/fixture, cell 8836ff335a13",
        "b ext4:/regular",
    ]
    assert sorted(
        (group["attrs"]["data-series"], len(titles(group)))
        for group in svg["children"]
        if group["tag"] == "g"
    ) == [(label, 1) for label in labels]
    head = dom(page, search, "rows")["children"][0]["children"][0]
    assert sorted(th["text"] for th in head["children"][1:]) == labels
    (cdf,) = dom(page, search, "cdf-table")["children"]
    assert sorted(tr["children"][1]["text"] for tr in cdf["children"][1:]) == labels


def test_page_embeds_the_view_and_names_no_verdict() -> None:
    """Run c is twice as slow as run a<b, and the page still loads nothing, escapes
    the run name, links its terms to the glossary, and names no verdict."""
    runs, summary = compared(
        **{
            "a<b": [write(f"a{h}", h, 10**9) for h in (0, 1, 2)],
            "c": [write(f"c{h}", h, 2 * 10**9, "xfs") for h in (5, 6, 7)],
        }
    )
    page = render_compare(runs, summary)
    data = re.search(r'id="compare-view">(.*?)</script>', page)
    assert data is not None
    assert [r["name"] for r in json.loads(data.group(1))["runs"]] == ["a<b", "c"]
    # The page compares two or more runs, so its heading counts none.
    assert "median compare between the runs?" in page
    assert "a<b" not in page
    assert "<script src" not in page
    assert re.findall(r'href="([^"]*)"', page) == [
        "graphs.html",
        "index.html",
        "glossary.html",
        "../evidence.html",
        *(
            f"glossary.html#{t}"
            for t in (
                "run",
                "benchmark",
                "phase",
                "repeat",
                "median",
                "spread",
                "hollow-mark",
                "caveat",
                "attempt",
                "campaign",
                "busy-client",
            )
        ),
    ]
    verdicts = r"\b(?:clear|faster|slower|better|worse|wins?)\b|under 5%"
    assert re.findall(verdicts, page, re.IGNORECASE) == []


def record_of(
    run_id: str,
    hour: int,
    scenario: str,
    *phases: str,
    params: dict[str, Any] | None = None,
) -> RunRecord:
    """Return a one-rank record of `scenario` with `params`, started `hour` hours
    after `T0`, that makes 4 ops in 1 s in each phase of `phases`."""
    start = T0 + timedelta(hours=hour)
    return make_record(
        *(make_phase([(0, 10**9, 0, 4)], name=p, started_at=start) for p in phases),
        scenario=scenario,
        params=params,
        run_id=run_id,
        started_at=start,
    )


DELETES = {
    "a": [
        record_of("a0", 0, "metadata.create", "create"),
        record_of("a1", 1, "metadata.delete", "delete"),
    ],
    "b": [record_of("b0", 2, "metadata.delete", "delete")],
}
"""Run a has `metadata.create` and `metadata.delete` points, and run b only
`metadata.delete`."""


@needs_node
@pytest.mark.parametrize(
    ("runs", "search", "title", "lines"),
    [
        pytest.param(
            DELETES,
            "?runs=a,b",
            "Op rate, MD ops/s",
            ["a", "b"],
            id="first-shared-benchmark",
        ),
        pytest.param(
            DELETES,
            "?runs=a,b&b=metadata.create",
            "Op rate, MD ops/s",
            ["a"],
            id="benchmark-in-url",
        ),
        pytest.param(
            {
                "a": [
                    record_of(
                        "a0",
                        0,
                        "data.read",
                        "list",
                        "read-4096",
                        params={"file_size": [4096]},
                    )
                ],
                "b": [
                    record_of(
                        "b0", 1, "data.read", "read-4096", params={"file_size": [4096]}
                    )
                ],
            },
            "?runs=a,b",
            "Op rate, IOPS",
            ["a", "b"],
            id="first-shared-part",
        ),
        pytest.param(
            {
                "a": [record_of("a0", 0, "metadata.create", "create")],
                "b": [record_of("b0", 1, "metadata.delete", "delete")],
            },
            "?runs=a,b",
            "Op rate, MD ops/s",
            ["a"],
            id="nothing-shared",
        ),
    ],
)
def test_page_opens_on_a_part_that_two_runs_share(
    runs: dict[str, list[RunRecord]], search: str, title: str, lines: list[str]
) -> None:
    """With no benchmark in the URL, the page opens on the first benchmark of the
    selector that has a part where two runs have points, and on the first such
    part. So it opens `metadata.delete`, not `metadata.create`, which only run a
    has, and the `read` part of `data.read`, not run a's `list`, and draws a line
    for each run. A benchmark in the URL stays as given, so `metadata.create`
    draws run a alone. When no part has two runs, the page opens on the first
    benchmark."""
    svg = drawn(runs, search, "chart")["children"][0]
    series = [k["attrs"]["data-series"] for k in svg["children"] if k["tag"] == "g"]
    assert (svg["attrs"]["aria-label"], series) == (title, lines)


def titles(node: dict[str, Any]) -> list[str]:
    """Return the text of every `title` under `node`, as `fake_dom.js` prints it. The
    chart gives each mark one."""
    own = [node["text"]] if node.get("tag") == "title" else []
    return own + [t for k in node.get("children", []) for t in titles(k)]


@needs_node
def test_compare_fio_line_labels_top_bin() -> None:
    bounded = RunRecord.model_validate(fio_top_bin_doc())
    doc = fio_top_bin_doc(top_bin=False)
    doc["run_id"] += "-closed"
    runs = {"a": [bounded], "b": [RunRecord.model_validate(doc)]}
    query = "?runs=a,b&b=fio.job&p=read-and-write-80&m=p99"
    svg = drawn(runs, query, "chart")["children"][0]
    assert titles(svg)[0] == "a, all: at least 17.0 s, 1 repeat"


def sized(run: str, op_ns: int, fs_type: str, *sizes: int) -> list[RunRecord]:
    """Return the `data.write` records of `run` on `/mnt/<fs_type>`, one per file
    size of `sizes` on 1 rank and on 2 ranks of one node. Each rank's 4 ops take
    `op_ns` per 4 KiB of the file size."""
    cells = itertools.product(sizes, ((0,), (0, 0)))
    return [
        write(f"{run}{i}", i, op_ns * size // 4096, fs_type, nodes=nodes, size=size)
        for i, (size, nodes) in enumerate(cells)
    ]


def overlay_ticks(svg: dict[str, Any]) -> dict[str, float]:
    """Return each x tick label of the Overlay chart `svg` by its text, at its share
    of the plot width from the plot's left edge."""
    kids = svg["children"]
    grid = next(k for k in kids if k["attrs"].get("class") == "grid")
    left, right = float(grid["attrs"]["x1"]), float(grid["attrs"]["x2"])
    return {
        label(k): (float(k["attrs"]["x"]) - left) / (right - left)
        for k in kids
        if k["tag"] == "text" and k["attrs"].get("text-anchor") == "middle"
    }


COPIES = {
    run: [
        record_of(
            f"{run}{i}", hour + i, "workflow.copy_tree", "copy", params={"method": m}
        )
        for i, m in enumerate(("hardlink", "reflink", "copy_file_range", "copy"))
    ]
    for run, hour in (("a", 0), ("b", 10))
}
"""Runs a and b each copy a tree by all four methods."""

SIZES = (64 << 10, 1 << 20, 64 << 20)


@needs_node
@pytest.mark.parametrize(
    ("runs", "search", "expected"),
    [
        pytest.param(
            COPIES,
            "?runs=a,b",
            {
                "title": "Op latency p50 by method",
                "ticks": {
                    "copy": 0.125,
                    "copy_file_range": 0.375,
                    "reflink": 0.625,
                    "hardlink": 0.875,
                },
                "lines": 0,
            },
            id="categorical",
        ),
        pytest.param(
            {
                "a": sized("a", 10**8, "ext4", *SIZES),
                "b": sized("b", 2 * 10**8, "xfs", *SIZES),
            },
            "?runs=a,b&x=file_size",
            {
                "title": "Throughput, bytes/s by file_size, log2 scale",
                "ticks": {"64 KiB": 2 / 14, "1 MiB": 6 / 14, "64 MiB": 12 / 14},
                "lines": 2,
            },
            id="numeric",
        ),
        pytest.param(
            {
                run: [
                    record_of(
                        f"{run}{i}",
                        hour + i,
                        "metadata.list",
                        "list",
                        params={"dirs": d, "entries_per_dir": e},
                    )
                    for i, (d, e) in enumerate(itertools.product((1, 4), (100, 1000)))
                ]
                for run, hour in (("a", 0), ("b", 10))
            },
            "?runs=a,b",
            {
                "title": "Op rate, MD ops/s by entries_per_dir, log2 scale",
                "ticks": {"100": 0.25, "1000": 0.75},
                "lines": 2,
            },
            id="numeric-default",
        ),
    ],
)
def test_overlay_places_numbers_by_value_and_draws_categories_as_marks(
    runs: dict[str, list[RunRecord]], search: str, expected: dict[str, Any]
) -> None:
    """The copy methods are categorical, so each takes a slot of its own in the copy
    card's order, with marks and no line. Sizes sit at their values on a log2 axis
    padded by half the smallest step, 64 KiB, 1 MiB, and 64 MiB at 2, 6, and 12 of
    14 doublings, with a line per run. With no rank step, the x axis starts at the
    first numeric coordinate, entries_per_dir, not at dirs, which sorts first. The
    Overlay spaced every x evenly, joined each run's marks with a line, and started
    at dirs."""
    svg = drawn(runs, search, "chart")["children"][0]
    assert {
        "title": svg["attrs"]["aria-label"],
        "ticks": pytest.approx(overlay_ticks(svg)),
        "lines": len(
            [
                k
                for g in svg["children"]
                for k in g.get("children", [])
                if k["tag"] == "polyline"
            ]
        ),
    } == expected


@needs_node
def test_overlay_y_axis_reads_0_at_zero() -> None:
    """Runs a and b write 64 KiB, 1 MiB, and 64 MiB files, b at half a's rate: the
    Overlay's throughput axis runs linear from 0, and its first tick reads `0`."""
    runs = {
        "a": sized("a", 10**8, "ext4", *SIZES),
        "b": sized("b", 2 * 10**8, "xfs", *SIZES),
    }
    svg = drawn(runs, "?runs=a,b&x=file_size", "chart")["children"][0]
    assert [
        k["text"]
        for k in svg["children"]
        if k["tag"] == "text" and k["attrs"].get("text-anchor") == "end"
    ] == ["0", "200 kB/s", "400 kB/s", "600 kB/s", "800 kB/s"]


@needs_node
def test_overlay_stands_labels_on_end_when_the_closest_step_is_narrow() -> None:
    """ops of 1000, 500000, 2000000, 4000000, and 8000000 end 1 doubling apart on
    a log2 axis of about 14 doublings, so a 7-digit label's 49 px plus 6 is wider
    than the closest step, and every x label stands on end, though the plot gives
    the five values over 120 px each on average."""
    runs = {
        run: [
            record_of(
                f"{run}{i}", hour + i, "selftest.sleep", "sleep", params={"ops": n}
            )
            for i, n in enumerate((1000, 500_000, 2_000_000, 4_000_000, 8_000_000))
        ]
        for run, hour in (("a", 0), ("b", 10))
    }
    svg = drawn(runs, "?runs=a,b", "chart")["children"][0]
    assert [
        (label(k), "transform" in k["attrs"])
        for k in svg["children"]
        if k["tag"] == "text"
        and ("transform" in k["attrs"] or k["attrs"].get("text-anchor") == "middle")
    ] == [
        ("1000", True),
        ("500000", True),
        ("2000000", True),
        ("4000000", True),
        ("8000000", True),
    ]


def test_parts_carry_the_coordinates_every_point_shares() -> None:
    """Runs a and b write 4 KiB files on 1 and 2 ranks of one node, so every point
    has the same file size, node count, and unset scenario version. Only run a
    creates files, so every point of the create part also has one target. The
    target names the line, so it is not a shared coordinate."""
    written = view(
        a=sized("a", 10**9, "ext4", 4096), b=sized("b", 2 * 10**9, "xfs", 4096)
    )
    created = view(**DELETES)
    assert [
        [(d.key, d.label, d.values) for d in cv.benchmarks[0].parts[0].shared]
        for cv in (written, created)
    ] == [
        [
            ("file_size", "file_size", ["4 KiB"]),
            ("nodes", "nodes", ["1"]),
            ("scenario_version", "scenario version", ["not set"]),
        ],
        [
            ("ranks", "ranks", ["1"]),
            ("nodes", "nodes", ["1"]),
            ("ranks_per_node", "ranks per node", ["1"]),
            ("scenario_version", "scenario version", ["not set"]),
        ],
    ]


@needs_node
@pytest.mark.parametrize(
    ("runs", "pin", "chart"),
    [
        pytest.param(
            {
                "a": sized("a", 10**9, "ext4", 4096, 65536),
                "b": sized("b", 2 * 10**9, "xfs", 4096, 65536),
            },
            "64 KiB",
            [
                "a, 1: 0.25 IOPS, 1 repeat",
                "a, 2: 0.50 IOPS, 1 repeat",
                "b, 1: 0.12 IOPS, 1 repeat",
                "b, 2: 0.25 IOPS, 1 repeat",
            ],
            id="value-of-the-points",
        ),
        pytest.param(
            {
                "a": sized("a", 10**9, "ext4", 4096, 65536),
                "b": sized("b", 2 * 10**9, "xfs", 4096, 65536),
            },
            "999 KiB",
            [
                (
                    "No point of the chosen runs has these pinned values. Their "
                    "points have: file_size 4 KiB; file_size 64 KiB."
                )
            ],
            id="value-of-no-point",
        ),
        pytest.param(
            {
                "a": sized("a", 10**9, "ext4", 4096),
                "b": sized("b", 2 * 10**9, "xfs", 4096),
                "c": sized("c", 10**9, "btrfs", 65536),
            },
            "64 KiB",
            [
                (
                    "No point of the chosen runs has these pinned values. Their "
                    "points have: file_size 4 KiB."
                )
            ],
            id="coordinate-of-one-value",
        ),
        pytest.param(
            {
                "a": sized("a", 10**9, "ext4", 4096),
                "b": sized("b", 2 * 10**9, "xfs", 4096),
            },
            "64 KiB",
            [
                (
                    "No point of the chosen runs has these pinned values. Their "
                    "points have: file_size 4 KiB."
                )
            ],
            id="other-value-of-a-shared-coordinate",
        ),
        pytest.param(
            {
                "a": sized("a", 10**9, "ext4", 4096),
                "b": sized("b", 2 * 10**9, "xfs", 4096),
            },
            "4 KiB",
            [
                "a, 1: 4.0 IOPS, 1 repeat",
                "a, 2: 8.0 IOPS, 1 repeat",
                "b, 1: 2.0 IOPS, 1 repeat",
                "b, 2: 4.0 IOPS, 1 repeat",
            ],
            id="value-of-a-shared-coordinate",
        ),
    ],
)
def test_a_pin_in_the_url_stays_as_given(
    runs: dict[str, list[RunRecord]], pin: str, chart: list[str]
) -> None:
    """Runs a and b write files of 4 KiB and 64 KiB on 1 and 2 ranks, and a 64 KiB
    op takes 16 times as long. A pin in the URL stays as given and is named under
    the chips. So `64 KiB` draws the 64 KiB points, and `999 KiB`, which no point
    has, draws none and lists the values the points have, rather than the 4 KiB
    points of the default pin. When a and b write only 4 KiB files and run c 64 KiB
    files, `64 KiB` is a value of no point of a and b, so the chart lists their one
    value rather than their 4 KiB points. Without run c, every point of the report
    has the file size 4 KiB, and a pin of the file size still stays. So `64 KiB`
    lists that value, and `4 KiB` draws the points."""
    search = f"?runs=a,b&b=data.write&p=write&m=ops&x=ranks&pin.file_size={pin}"
    shown = drawn(runs, search, "chart")["children"][0]
    meaning = drawn(runs, search, "meaning")["text"]
    assert (
        titles(shown) if shown["tag"] == "svg" else [shown["text"]],
        f"Pinned: file_size {pin}." in meaning,
    ) == (chart, True)


GAP = {
    run: [
        write(
            f"{run}{i}",
            i,
            op_ns * size // 4096 * (2 if durability == "fsync" else 1),
            fs_type,
            nodes=nodes,
            size=size,
            params={"files_per_rank": files, "durability": durability},
        )
        for i, ((size, files), durability, nodes) in enumerate(
            itertools.product(
                ((4096, 8), (4096, 128), (65536, 8)),
                ("close", "fsync"),
                ((0,), (0, 0)),
            )
        )
    ]
    for run, op_ns, fs_type in (("a", 10**9, "ext4"), ("b", 2 * 10**9, "xfs"))
}
"""Runs a and b each write 4 KiB files with `files_per_rank` 8 and 128 and 64 KiB
files with 8, each with `durability` close and fsync, on 1 rank and on 2 ranks of
one node. A 64 KiB op takes 16 times as long as a 4 KiB op, an fsync op twice as
long as a close op, and an op of b twice as long as one of a."""


@needs_node
def test_a_chip_click_never_overlays_unpinned_points() -> None:
    """The URL pins 64 KiB and 128 files per rank, which no point has, so only
    those two pins are set and the chart lists the combinations. Clicking
    `files_per_rank` 8 then also pins `durability`, to close, the first of the two
    combinations with 64 KiB and 8 files per rank, which tie on runs and points.
    So each line draws one mark per rank count, rather than a close and an fsync
    mark at each."""
    search = (
        "?runs=a,b&b=data.write&p=write&m=ops&x=ranks"
        "&pin.file_size=64 KiB&pin.files_per_rank=128"
    )
    before = drawn(GAP, search, "chart")["children"][0]["text"]
    after = drawn(GAP, search, "chart", "files_per_rank=8")["children"][0]
    assert (before, titles(after)) == (
        (
            "No point of the chosen runs has these pinned values. Their points have: "
            "file_size 4 KiB, durability close, files_per_rank 128; "
            "file_size 4 KiB, durability close, files_per_rank 8; "
            "file_size 64 KiB, durability close, files_per_rank 8; "
            "file_size 4 KiB, durability fsync, files_per_rank 128; "
            "file_size 4 KiB, durability fsync, files_per_rank 8; "
            "file_size 64 KiB, durability fsync, files_per_rank 8."
        ),
        [
            "a, 1: 0.25 IOPS, 1 repeat",
            "a, 2: 0.50 IOPS, 1 repeat",
            "b, 1: 0.12 IOPS, 1 repeat",
            "b, 2: 0.25 IOPS, 1 repeat",
        ],
    )


@needs_node
def test_a_redraw_keeps_the_urls_anchor() -> None:
    """The compare page of GAP opened at #numbers saves a URL that ends in #numbers
    on load, and again after a chip click and a Metric, X axis, and CDF at pick.
    A Metric pick after the anchor moves to #details saves #details.
    Opened at #details it keeps that anchor across an X axis pick.
    Opened without an anchor, it saves none."""
    search = "?runs=a,b&b=data.write&p=write&m=ops&x=ranks#numbers"
    assert drawn(GAP, search, ":url") == (
        "?runs=a%2Cb&b=data.write&p=write&m=ops&x=ranks&pin.file_size=4+KiB"
        "&pin.durability=close&pin.files_per_rank=128&cdf=1#numbers"
    )
    assert drawn(GAP, search, ":url", "files_per_rank=8") == (
        "?runs=a%2Cb&b=data.write&p=write&m=ops&x=ranks&pin.file_size=4+KiB"
        "&pin.durability=close&pin.files_per_rank=8&cdf=1#numbers"
    )
    assert drawn(GAP, search, ":url", "change=Metric:p50") == (
        "?runs=a%2Cb&b=data.write&p=write&m=p50&x=ranks&pin.file_size=4+KiB"
        "&pin.durability=close&pin.files_per_rank=128&cdf=1#numbers"
    )
    assert drawn(GAP, search, ":url", "hash=#details", "change=Metric:p50") == (
        "?runs=a%2Cb&b=data.write&p=write&m=p50&x=ranks&pin.file_size=4+KiB"
        "&pin.durability=close&pin.files_per_rank=128&cdf=1#details"
    )
    assert drawn(GAP, search, ":url", "change=X axis:file_size") == (
        "?runs=a%2Cb&b=data.write&p=write&m=ops&x=file_size&pin.ranks=1"
        "&pin.ranks_per_node=1&pin.durability=close&pin.files_per_rank=8"
        "&cdf=4+KiB#numbers"
    )
    assert drawn(
        GAP,
        "?runs=a,b&b=data.write&p=write&m=ops&x=ranks#details",
        ":url",
        "change=X axis:file_size",
    ) == (
        "?runs=a%2Cb&b=data.write&p=write&m=ops&x=file_size&pin.ranks=1"
        "&pin.ranks_per_node=1&pin.durability=close&pin.files_per_rank=8"
        "&cdf=4+KiB#details"
    )
    assert drawn(GAP, search, ":url", "change=CDF at:2") == (
        "?runs=a%2Cb&b=data.write&p=write&m=ops&x=ranks&pin.file_size=4+KiB"
        "&pin.durability=close&pin.files_per_rank=128&cdf=2#numbers"
    )
    assert drawn(GAP, search.removesuffix("#numbers"), ":url") == (
        "?runs=a%2Cb&b=data.write&p=write&m=ops&x=ranks&pin.file_size=4+KiB"
        "&pin.durability=close&pin.files_per_rank=128&cdf=1"
    )


SWATCHES = {
    ("circle", ""): "circle",
    ("rect", ""): "square",
    ("polygon", "7,1 13,12 1,12"): "triangle",
    ("polygon", "7,1 13,7 7,13 1,7"): "diamond",
    ("polygon", "7,13 13,2 1,2"): "triangle-down",
    ("polygon", "5,1 9,1 9,5 13,5 13,9 9,9 9,13 5,13 5,9 1,9 1,5 5,5"): "plus",
    ("polygon", "7,4 10,1 13,4 10,7 13,10 10,13 7,10 4,13 1,10 4,7 1,4 4,1"): "cross",
    ("polygon", "13,7 2,13 2,1"): "triangle-right",
}
"""The shape of a legend swatch, a mark drawn at (7, 7), by its tag and corners."""


def legend(runs: dict[str, list[RunRecord]]) -> list[Any]:
    """Return the legend of the compare page of `runs`, all chosen: each key as its
    text, the shape of its swatch, and the swatch's class, and each note as its
    text."""
    items: list[Any] = []
    chart = drawn(runs, "?runs=" + ",".join(runs), "chart")
    for span in chart["children"][1]["children"]:
        if not span["children"]:
            items.append(span["text"])
            continue
        swatch, text = span["children"]
        mark = swatch["children"][0]
        shape = SWATCHES[mark["tag"], mark["attrs"].get("points", "")]
        items.append((text["text"], shape, mark["attrs"]["class"]))
    return items


def deletes(count: int) -> dict[str, list[RunRecord]]:
    """Return `count` runs, `r0` up, each of one `metadata.delete` record, so each
    run is one line."""
    return {
        f"r{i}": [record_of(f"r{i}0", i, "metadata.delete", "delete")]
        for i in range(count)
    }


HIDDEN = {
    f"r{i}": [
        write(f"r{i}{n}", 2 * i + n, 10**9, nodes=[0] * n, size=size) for n in (1, 2)
    ]
    for i, size in enumerate([4096] * 4 + [8192] * 3 + [4096])
}
"""Runs r0 to r7 write on 1 and 2 ranks, r4 to r6 8 KiB files and the others 4 KiB
files, so the page pins 4 KiB and draws no line of r4 to r6."""


@needs_node
@pytest.mark.parametrize(
    ("runs", "keys"),
    [
        pytest.param(
            deletes(8),
            [
                (" r0", "circle", "mark s1"),
                (" r1", "square", "mark s2"),
                (" r2", "triangle", "mark s3"),
                (" r3", "diamond", "mark sk"),
                (" r4", "circle", "mark sk"),
                (" r5", "square", "mark sk"),
                (" r6", "triangle", "mark sk"),
                (" r7", "triangle-down", "mark sk"),
            ],
            id="eight-runs",
        ),
        pytest.param(
            HIDDEN,
            [
                (" r0", "circle", "mark s1"),
                (" r1", "square", "mark s2"),
                (" r2", "triangle", "mark s3"),
                (" r3", "diamond", "mark sk"),
                (" r7", "triangle-down", "mark sk"),
                "No point with this metric at these settings: r4, r5, r6.",
            ],
            id="pins-hide-lines",
        ),
        pytest.param(
            deletes(12),
            [
                (" r0", "circle", "mark s1"),
                (" r1", "square", "mark s2"),
                (" r2", "triangle", "mark s3"),
                (" r3", "diamond", "mark sk"),
                (" r4", "circle", "mark sk"),
                (" r5", "square", "mark sk"),
                (" r6", "triangle", "mark sk"),
                (" r7", "triangle-down", "mark sk"),
                (" r8", "plus", "mark sk"),
                (" r9", "cross", "mark sk"),
                (" r10", "triangle-right", "mark sk"),
                (
                    "Not drawn, because the line's color has no marker shape left: "
                    "r11. The Numbers table gives every line."
                ),
            ],
            id="a-color-out-of-shapes",
        ),
    ],
)
def test_no_two_drawn_lines_share_a_color_and_shape(
    runs: dict[str, list[RunRecord]], keys: list[Any]
) -> None:
    """Color is the run, in three colors and then gray, and lines take circle,
    square, triangle, and diamond in turn, so the eighth of eight one-line runs
    would draw the fourth's gray diamond. It takes the next shape that no gray line
    has, a downward triangle, also when pins hide the lines of r4 to r6. Of twelve
    runs, r8 to r10 each skip the shapes that earlier gray lines have, and r11 finds
    all eight taken, so the legend names it as not drawn."""
    assert legend(runs) == keys


NOTE = "No point with this metric at these settings: "
MSG = "fio failed"
SKIP_MSG = "reflink not supported on this filesystem at all"


def fio(
    run_id: str,
    hour: int,
    job: str,
    nodes: int,
    sections: tuple[str, ...] = ("write-iops",),
    *,
    version: int = 8,
    failed: bool = False,
) -> RunRecord:
    """Return a fio record of `job` with one rank per node and one phase per section."""
    start = T0 + timedelta(hours=hour)
    record = make_record(
        *(
            make_phase(
                [(n, 10**9, 0, 4) for n in range(nodes)], name=section, started_at=start
            )
            for section in sections
        ),
        scenario="fio.job",
        params={"job": job},
        run_id=run_id,
        started_at=start,
    ).model_copy(update={"scenario_version": version})
    if failed:
        error = ErrorInfo(kind=ErrorKind.SCENARIO_ERROR, message=MSG, rank=0)
        return record.model_copy(
            update={"status": "failed", "error": error, "phases": []}
        )
    return record


def failed_write(
    run_id: str,
    hour: int,
    *,
    nodes: Sequence[int] = (0, 0),
    params: dict[str, Any] | None = None,
    skipped: bool = False,
) -> RunRecord:
    """Return a write record that failed with disk full or skipped for reflink."""
    record = write(run_id, hour, 10**9, nodes=nodes)
    status, kind, message = (
        ("skipped", ErrorKind.MISSING_DEPENDENCY, SKIP_MSG)
        if skipped
        else ("failed", ErrorKind.IO_ERROR, "disk full")
    )
    return record.model_copy(
        update={
            "status": status,
            "error": ErrorInfo(kind=kind, message=message, rank=0),
            "params": record.params if params is None else params,
        }
    )


def listing(
    run_id: str,
    hour: int,
    sizes: list[int],
    *,
    sweep: bool = False,
    failed: bool = False,
    version: int | None = None,
    params: dict[str, Any] | None = None,
) -> RunRecord:
    """Return a `data.read` record of scenario version `version` that lists a
    dataset of `sizes`-byte files, with `params` beside `file_size` and `list`,
    on 2 ranks of one node, or with `sweep` as a node sweep of 1 on 2 nodes, that
    failed with disk full when `failed`."""
    start = T0 + timedelta(hours=hour)
    doc = {"file_size": sizes, "list": True, **(params or {})}
    if sweep:
        phases = [
            make_phase(
                [(n, 10**9, 10**6, 4)],
                first_rank=n,
                name="list",
                started_at=start,
                sweep_nodes=[n],
            )
            for n in (0, 1)
        ]
        doc["node_sweep"] = 1
    else:
        phases = [make_phase([(0, 10**9, 10**6, 4)] * 2, name="list", started_at=start)]
    record = make_record(
        *phases, scenario="data.read", params=doc, run_id=run_id, started_at=start
    ).model_copy(update={"scenario_version": version})
    if failed:
        error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0)
        return record.model_copy(
            update={"status": "failed", "error": error, "phases": []}
        )
    return record


JOBS = {
    "a": [fio("x0", 0, "j1.fio", 1, ("read-iops", "write-iops"))],
    "b": [fio("y0", 1, "j2.fio", 2), fio("y1", 2, "j3.fio", 2)],
    "c": [fio("z0", 3, "j2.fio", 4), fio("z1", 4, "j3.fio", 4, failed=True)],
}
TWICE = {
    **JOBS,
    "c": [*JOBS["c"], fio("z3", 6, "j3.fio", 4, failed=True)],
}
OLD = {
    **JOBS,
    "c": [JOBS["c"][0], fio("z1", 4, "j3.fio", 4, version=7, failed=True)],
}
SAME_JOB = {
    "a": JOBS["a"],
    "c": [fio("z2", 5, "j1.fio", 4, ("read-iops", "write-iops"), failed=True)],
}
WRITE_SIZES = {
    "a": [write("a0", 0, 10**9)],
    "b": [
        write("b0", 1, 10**9, nodes=[0], size=8192),
        failed_write("b1", 2, params={"file_size": [4096, 8192]}),
    ],
    "c": [record_of("c0", 3, "metadata.delete", "delete")],
}
PLACES = {
    "a": [write("a0", 0, 10**9)],
    "b": [
        failed_write("b0", 1, nodes=[0]),
        failed_write("b1", 2, nodes=[0, 0], skipped=True),
    ],
}
ON_X = {
    "a": [write("a0", 0, 10**9), write("a1", 1, 10**9, size=8192)],
    "b": [failed_write("b0", 2, params={"file_size": [8192]})],
}
SUPERSEDED = {
    "a": [write("a0", 0, 10**9)],
    "b": [
        failed_write("b0", 1).model_copy(update={"job_id": "j1"}),
        failed_write("b1", 2).model_copy(
            update={
                "job_id": "j1",
                "error": ErrorInfo(
                    kind=ErrorKind.SCENARIO_ERROR, message="boom", rank=0
                ),
            }
        ),
    ],
}
NO_METRIC = {
    "a": [write("a0", 0, 10**9, ops=220)],
    "b": [write("b0", 1, 10**9), failed_write("b1", 2, nodes=[0])],
}
NEIGHBORS = {
    "a": [beside("a1", 0, "separate_nodes", neighbor_params={"block_size": 4096})],
    "b": [
        beside(
            "b1", 1, "separate_nodes", files=20, neighbor_params={"block_size": 8192}
        )
    ],
}
SWEPT = {
    "a": [listing("a0", 0, [4096], sweep=True)],
    "b": [
        listing("b0", 1, [4096, 8192], sweep=True),
        listing("b1", 2, [4096, 8192], sweep=True, failed=True),
    ],
}
ORDER = {
    "a": [write("a0", 0, 10**9)],
    "b": [failed_write("b0", 1, nodes=[0], skipped=True), failed_write("b1", 2)],
}
LISTED = {
    "a": [listing("a0", 0, [4096, 8192])],
    "b": [listing("b0", 1, [4096, 8192], failed=True)],
}
SHORT_SKIP = {
    "a": [write("a0", 0, 10**9)],
    "b": [
        failed_write("b0", 1, skipped=True).model_copy(
            update={
                "error": ErrorInfo(
                    kind=ErrorKind.MISSING_DEPENDENCY,
                    message="reflink unavailable",
                    rank=0,
                ),
            }
        )
    ],
}

FAILED_SWEEP = {
    "a": [
        listing("a0", 0, [4096], sweep=True),
        listing("a1", 1, [8192], sweep=True),
    ],
    "b": [listing("b0", 2, [4096], sweep=True, failed=True)],
}
MIXED = {
    "a": [listing("a0", 0, [4096]), listing("a1", 1, [4096], sweep=True)],
    "b": [listing("b0", 2, [4096], failed=True)],
}
NEIGHBOR_ONLY = {
    "a": [write("a0", 0, 10**9)],
    "b": [beside("b1", 1, "separate_nodes", neighbor_params={"block_size": 4096})],
}
OLD_READ = {
    "a": [
        listing("a0", 0, [4096], sweep=True, version=8),
        listing(
            "a1",
            1,
            [4096],
            version=8,
            params={"read_fraction": 1.0, "access": "sequential", "range_bytes": None},
        ),
    ],
    "b": [listing("b0", 2, [4096], sweep=True, failed=True, version=8)],
}
FAILED_NEIGHBOR = {
    "a": [beside("a1", 0, "separate_nodes", neighbor_params={"block_size": 4096})],
    "b": [
        beside(
            "b1", 1, "separate_nodes", neighbor_params={"block_size": 4096}
        ).model_copy(
            update={
                "status": "failed",
                "error": ErrorInfo(
                    kind=ErrorKind.IO_ERROR, message="disk full", rank=0
                ),
                "phases": [],
            }
        )
    ],
}
ONE_PLACE = {
    "a": [write("a0", 0, 10**9)],
    "b": [failed_write("b0", 1, skipped=True), failed_write("b1", 2)],
}
TWO_MESSAGES = {
    "a": [write("a0", 0, 10**9)],
    "b": [
        failed_write("b0", 1),
        failed_write("b1", 2).model_copy(
            update={
                "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk gone", rank=0)
            }
        ),
    ],
}
SCALE_POINTS = [
    write("a0", 0, 10**9, nodes=[0]),
    write("a1", 1, 10**9),
    write("a2", 2, 10**9, nodes=[0, 1]),
]
HELD_NODES = {
    "a": SCALE_POINTS,
    "b": [failed_write("b0", 3, nodes=[0, 1])],
}
HELD_RANKS = {
    "a": SCALE_POINTS,
    "b": [failed_write("b0", 3, nodes=[0])],
}


@needs_node
def test_legend_names_why_a_run_has_no_point() -> None:
    """b's one `data.write` record failed and c has none, so the legend names
    b's failure, with its message after b's name in the tooltip, and c's missing
    record. d failed once too, at the pinned 4 KiB, so the legend names d's
    failure and the tooltip its message, though d's 8 KiB point on 1 rank, which
    the pin hides, is a point of the part."""

    def failed(run_id: str, hour: int) -> RunRecord:
        error = ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0)
        return write(run_id, hour, 10**9).model_copy(
            update={"status": "failed", "error": error}
        )

    runs = {
        "a": [write("a0", 0, 10**9)],
        "b": [failed("b0", 1)],
        "c": [record_of("c0", 2, "metadata.delete", "delete")],
        "d": [write("d0", 3, 10**9, nodes=[0], size=8192), failed("d1", 4)],
    }
    chart = drawn(runs, "?runs=a,b,c,d&b=data.write&pin.file_size=4 KiB", "chart")
    note = chart["children"][1]["children"][-1]
    assert (note["text"], note["attrs"].get("title")) == (
        (
            "No point with this metric at these settings: b (failed: io_error), "
            "c (no record), d (failed: io_error)."
        ),
        "b: disk full\nd: disk full",
    )


@needs_node
@pytest.mark.parametrize(
    ("runs", "search", "expected"),
    [
        pytest.param(
            JOBS,
            "?runs=a,b,c&b=fio.job&p=read-iops",
            (NOTE + "b, c.", None),
            id="failure-of-another-job",
        ),
        pytest.param(
            JOBS,
            "?runs=b,c&b=fio.job&p=write-iops&x=nodes&pin.job=j3.fio",
            (NOTE + "c (failed: scenario_error).", "c: " + MSG),
            id="failure-beside-a-point-of-another-job",
        ),
        pytest.param(
            TWICE,
            "?runs=b,c&b=fio.job&p=write-iops&x=nodes&pin.job=j3.fio",
            (NOTE + "c (failed: scenario_error).", "c: " + MSG),
            id="two-failures-alike",
        ),
        pytest.param(
            WRITE_SIZES,
            "?runs=a,b,c&b=data.write&pin.file_size=4 KiB",
            (NOTE + "b (failed: io_error), c (no record).", "b: disk full"),
            id="failure-of-a-list-param",
        ),
        pytest.param(
            JOBS,
            "?runs=b,c&b=fio.job&p=write-iops&x=job",
            (NOTE + "c.", None),
            id="failure-at-another-placement",
        ),
        pytest.param(
            OLD,
            "?runs=b,c&b=fio.job&p=write-iops&x=nodes&pin.job=j3.fio",
            (NOTE + "c.", None),
            id="failure-of-another-version",
        ),
        pytest.param(
            SAME_JOB,
            "?runs=a,c&b=fio.job&p=read-iops",
            (NOTE + "c (failed: scenario_error).", "c: " + MSG),
            id="failure-of-this-job-at-its-own-placement",
        ),
        pytest.param(
            PLACES,
            "?runs=a,b&b=data.write",
            (
                NOTE + "b (failed: io_error at 1r·1n, "
                "skipped: reflink not supported on this filesystem… at 2r·1n).",
                "b: disk full\nb: " + SKIP_MSG,
            ),
            id="reasons-at-two-placements",
        ),
        pytest.param(
            ON_X,
            "?runs=a,b&b=data.write&x=file_size",
            (NOTE + "b (failed: io_error).", "b: disk full"),
            id="failure-at-another-x-value",
        ),
        pytest.param(
            SUPERSEDED,
            "?runs=a,b&b=data.write",
            (NOTE + "b (failed: scenario_error).", "b: boom"),
            id="failure-of-a-superseded-attempt",
        ),
        pytest.param(
            NO_METRIC,
            "?runs=a,b&b=data.write&m=p99",
            (NOTE + "b.", None),
            id="point-at-the-pins-without-the-metric",
        ),
        pytest.param(
            NEIGHBORS,
            "?runs=a,b&b=data.write&x=block_size",
            (NOTE + "b.", None),
            id="neighbor-point-at-other-pins",
        ),
        pytest.param(
            SWEPT,
            "?runs=a,b&b=data.read&p=list&x=sweep_nodes&pin.file_size=4 KiB",
            (NOTE + "b.", None),
            id="failed-repeat-of-a-swept-cell",
        ),
        pytest.param(
            ORDER,
            "?runs=a,b&b=data.write",
            (
                NOTE
                + "b (skipped: reflink not supported on this filesystem… at 1r·1n, "
                "failed: io_error at 2r·1n).",
                "b: " + SKIP_MSG + "\nb: disk full",
            ),
            id="reasons-in-placement-order",
        ),
        pytest.param(
            LISTED,
            "?runs=a,b&b=data.read&p=list",
            (NOTE + "b (failed: io_error).", "b: disk full"),
            id="failure-of-a-whole-list",
        ),
        pytest.param(
            SHORT_SKIP,
            "?runs=a,b&b=data.write",
            (NOTE + "b (skipped: reflink unavailable).", None),
            id="skip-with-its-whole-message",
        ),
        pytest.param(
            FAILED_SWEEP,
            "?runs=a,b&b=data.read&p=list",
            (NOTE + "b (failed: io_error).", "b: disk full"),
            id="failed-node-sweep-at-the-default-pins",
        ),
        pytest.param(
            FAILED_SWEEP,
            "?runs=a,b&b=data.read&p=list&x=file_size&pin.sweep_nodes=1",
            (NOTE + "b (failed: io_error).", "b: disk full"),
            id="failed-node-sweep-at-another-node-group",
        ),
        pytest.param(
            FAILED_SWEEP,
            "?runs=a,b&b=data.read&p=list&x=sweep_nodes&pin.file_size=8 KiB",
            (NOTE + "b.", None),
            id="failed-node-sweep-at-another-size",
        ),
        pytest.param(
            MIXED,
            "?runs=a,b&b=data.read&p=list",
            (NOTE + "b (failed: io_error).", "b: disk full"),
            id="plain-failure-at-plain-pins",
        ),
        pytest.param(
            MIXED,
            "?runs=a,b&b=data.read&p=list&pin.node_sweep=1&pin.sweep_nodes=0",
            (NOTE + "b.", None),
            id="plain-failure-at-node-sweep-pins",
        ),
        pytest.param(
            NEIGHBOR_ONLY,
            "?runs=a,b&b=data.write&p=write",
            (NOTE + "b (no record).", None),
            id="neighbor-job-alone-on-a-plain-part",
        ),
        pytest.param(
            OLD_READ,
            "?runs=a,b&b=data.read&p=list&x=sweep_nodes&pin.node_sweep=1",
            (NOTE + "b (failed: io_error).", "b: disk full"),
            id="old-node-sweep-failure-at-its-pins",
        ),
        pytest.param(
            OLD_READ,
            "?runs=a,b&b=data.read&p=list&x=sweep_nodes&pin.node_sweep=not set",
            (NOTE + "b.", None),
            id="old-node-sweep-failure-at-plain-pins",
        ),
        pytest.param(
            FAILED_NEIGHBOR,
            "?runs=a,b&b=metadata.create",
            (NOTE + "b.", None),
            id="failed-neighbor-job-on-the-victim-phase",
        ),
        pytest.param(
            FAILED_NEIGHBOR,
            "?runs=a,b&b=data.write",
            (NOTE + "b (no record).", None),
            id="failed-neighbor-job-on-the-neighbor-phase",
        ),
        pytest.param(
            ONE_PLACE,
            "?runs=a,b&b=data.write",
            (
                NOTE
                + "b (failed: io_error, skipped: reflink not supported on this filesystem…).",
                "b: disk full\nb: " + SKIP_MSG,
            ),
            id="reasons-at-one-placement-in-reason-order",
        ),
        pytest.param(
            TWO_MESSAGES,
            "?runs=a,b&b=data.write",
            (NOTE + "b (failed: io_error).", "b: disk full\nb: disk gone"),
            id="two-messages-of-one-reason",
        ),
        pytest.param(
            HELD_NODES,
            "?runs=a,b&b=data.write&x=ranks&pin.nodes=1",
            (NOTE + "b.", None),
            id="failure-at-another-held-node-count",
        ),
        pytest.param(
            HELD_RANKS,
            "?runs=a,b&b=data.write&x=ranks_per_node&pin.ranks=2&pin.nodes=1",
            (NOTE + "b.", None),
            id="failure-at-another-held-rank-count",
        ),
        pytest.param(
            HELD_RANKS,
            "?runs=a,b&b=data.write&x=nodes&pin.ranks_per_node=2",
            (NOTE + "b.", None),
            id="failure-at-another-held-ranks-per-node",
        ),
        pytest.param(
            HELD_RANKS,
            "?runs=a,b&b=data.write&x=ranks&pin.nodes=1",
            (NOTE + "b (failed: io_error).", "b: disk full"),
            id="failure-at-the-held-node-count",
        ),
    ],
)
def test_legend_names_the_failures_at_these_settings(
    runs: dict[str, list[RunRecord]], search: str, expected: tuple[str, str | None]
) -> None:
    """A run without a point at the pinned values names only the failures and
    skips of its own selected records that hold every pinned value and every
    other value the drawn points share, with the x axis, the swept nodes, and
    each unpinned rank, node, and ranks per node count left free, so a failure
    at another x value is named, and so is a failed node sweep at each node
    group, since its job writes one record for all its groups. The points of a
    node sweep hold the defaults that `Params.added_at_defaults` gives their
    scenario version, as a failed record of that version does, so a failed node
    sweep of that version is named at their pins. A failure of another fio job
    or scenario version, or at another value of any one pinned rank, node, or
    ranks per node count, is not named, nor is a superseded attempt, a failed
    repeat of a cell that another repeat measured, or a plain record's failure
    at the pins of a node sweep. A failure at the pinned job is named though the
    run has a point of another job in the part, and a run with a point at the
    pinned values names none, even when that point lacks the metric. A run whose
    neighbor job ran the benchmark reads its name alone where it has a point of
    the part, and `no record` on a part where it has none. On a phase of a
    neighbor job's role the note names no failure. A list param holds its whole
    value and each of its items. Reasons come in placement order, then reason
    order, and reasons at different placements each name their placements. The
    tooltip gives each distinct message, two of one reason included, and a skip
    whose reason gives its whole message adds no line."""
    chart = drawn(runs, search, "chart")
    last = chart["children"][1]["children"][-1]
    assert (last["text"], last["attrs"].get("title")) == expected


def test_record_facts_are_optional() -> None:
    """A `prism.explorer/v2` record entry written before the explorer carried
    `platform`, `hosts`, `torch_version`, and `targets` still validates, so the
    schema only grows."""
    record = write("a0", 0, 10**9, torch="2.7.1", options={"noatime": ""})
    ranks = record.ranks.model_copy(update={"nodes": ["h1"], "node_hosts": ["h1"]})
    (run,) = explore(a=[record.model_copy(update={"ranks": ranks})])
    doc = run.model_dump(mode="json", by_alias=True)
    entry = doc["records"][0]
    assert (
        entry["platform"],
        entry["hosts"],
        entry["torch_version"],
        entry["targets"],
    ) == (
        "Linux-6.1-x86_64",
        ["h1"],
        "2.7.1",
        [
            {
                "path_template": "/mnt/ext4",
                "path": "/mnt/ext4",
                "fs_type": "ext4",
                "block_size": 4096,
                "direct_io_supported": True,
                "mount_source": "/dev/loop0",
                "mount_options": {"noatime": ""},
            }
        ],
    )
    del (
        entry["platform"],
        entry["hosts"],
        entry["torch_version"],
        entry["targets"],
    )
    old = ExplorerRun.model_validate(doc).records[0]
    assert (old.platform, old.hosts, old.torch_version, old.targets) == (
        "",
        [],
        None,
        [],
    )


def sided(hour: int, ranks: int, op_s: int) -> RunRecord:
    """Return a `data.write` record of 4 KiB files on `ranks` ranks, each writing
    1 MB in 4 ops over `op_s` seconds, as `test_run_page.write` builds it."""
    start = T0 + timedelta(hours=hour)
    return make_record(
        make_phase(
            [(0, op_s * 10**9, 10**6, 4)] * ranks, name="write-4096", started_at=start
        ),
        params={"file_size": [4096], "block_size": 4096},
        run_id=f"w{hour}",
        started_at=start,
    )


def replaced(hour: int, op_us: int) -> RunRecord:
    """Return a `coord.replace` record started `hour` hours after T0 of 2 ranks on
    one node, each doing 1000 replace ops of `op_us` microseconds."""
    return make_record(
        make_phase([(0, 1000 * op_us * 1000, 0, 1000)] * 2, name="replace"),
        scenario="coord.replace",
        run_id=f"r{hour}",
        started_at=T0 + timedelta(hours=hour),
    )


def side_runs() -> dict[str, list[RunRecord]]:
    """Return the runs of `test_text_report_gives_the_run_page_answers_and_each_side`
    in tests/unit/test_run_page.py: run b takes twice as long per op as run a, run
    a has a fourth 1-rank repeat at half its rate with degraded timing, and run b a
    fourth and a fifth at half its rate on a client that was not idle. Each run
    also holds 3 `coord.replace` repeats, of 1 ms ops in run a and 2 ms in run b."""
    runs = {}
    for name, op_s, first in (("a", 1, 0), ("b", 2, 6)):
        made = [sided(first + i, 1 + i // 3, op_s) for i in range(6)]
        if name == "a":
            slow = sided(12, 1, 2)
            phase = slow.phases[0].model_copy(update={"timing_quality": "degraded"})
            made.append(slow.model_copy(update={"phases": [phase]}))
        else:
            made += [
                sided(hour, 1, 4).model_copy(update={"client_idle": False})
                for hour in (18, 19)
            ]
        made += [replaced(30 + first + i, 1000 * op_s) for i in range(3)]
        runs[name] = made
    return runs


SIDE_COLUMNS = [
    "workload",
    *(f"{t} {c}" for t in "ab" for c in ("median", "min to max", "repeats")),
    "ratio",
    "confounds",
    "reasons",
]
"""The column names of the side-by-side table of runs a and b."""

SIDE_ROWS: list[dict[str, Any]] = [
    {
        "workload": "coord.replace ranks=2 replace latency p50",
        "benchmark": "coord.replace",
        "cells": [
            "1.00 ms",
            "1.00 to 1.00 ms",
            "3",
            "2.00 ms",
            "2.00 to 2.00 ms",
            "3",
            "2.00x",
            "-",
            "-",
        ],
        "fill": "d2",
        "link": "b=coord.replace&p=replace&m=p50",
    },
    {
        "workload": "data.write ranks=1 write-4096",
        "benchmark": "data.write",
        "cells": [
            "1.00 MB/s",
            "500.00 kB/s to 1.00 MB/s",
            "4",
            "500.00 kB/s",
            "250.00 to 500.00 kB/s",
            "5",
            "0.50x",
            "-",
            "a: degraded timing; b: client not idle",
        ],
        "fill": "mid",
        "link": "b=data.write&p=write&m=throughput&pin.ranks=1&pin.ranks_per_node=1",
    },
    {
        "workload": "data.write ranks=2 write-4096",
        "benchmark": "data.write",
        "cells": [
            "2.00 MB/s",
            "2.00 to 2.00 MB/s",
            "3",
            "1.00 MB/s",
            "1.00 to 1.00 MB/s",
            "3",
            "0.50x",
            "-",
            "-",
        ],
        "fill": "u2",
        "link": "b=data.write&p=write&m=throughput&pin.ranks=2&pin.ranks_per_node=2",
    },
]
"""The side-by-side rows of `side_runs`. The coord.replace row compares the p50,
so its ratio of 2 is at the darker red band. The 1-rank ranges meet at 500 kB/s,
so its ratio is gray, and the 2-rank ratio of 0.5 is at the darker blue band."""


def reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], runs: dict[str, list[RunRecord]]
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return the lines of `prism report --run <name>=<dir>... --out` over `runs`,
    each line's runs of spaces collapsed to one, and the `side_by_side` pairs of
    the compare page it writes."""
    argv = ["report"]
    for name, records in runs.items():
        (tmp_path / name).mkdir()
        for r in records:
            (tmp_path / name / f"{r.run_id}.json").write_text(r.model_dump_json())
        argv += ["--run", f"{name}={tmp_path / name}"]
    out = tmp_path / "out"
    assert main([*argv, "--out", str(out)]) == 0
    text = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    html = (out / "explorer" / "compare.html").read_text()
    data = re.search(r'id="compare-view">(.*?)</script>', html)
    assert data is not None
    return text, json.loads(data.group(1))["side_by_side"]


def test_side_by_side_rows_match_the_text_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The page's side-by-side table of runs a and b and the text report's give the
    same literal caption, columns, and cells, the p50 row's ` latency p50` label
    included, so a change to either formatter fails here."""
    text, pairs = reported(tmp_path, capsys, side_runs())
    start = text.index("side by side: a and b")
    assert text[start + 1 : start + 5] == [
        " ".join(SIDE_COLUMNS),
        *(" ".join([row["workload"], *row["cells"]]) for row in SIDE_ROWS),
    ]
    assert pairs == [
        {
            "baseline": "a",
            "target": "b",
            "caption": "a and b",
            "columns": SIDE_COLUMNS,
            "baseline_run": "a",
            "target_run": "b",
            "rows": SIDE_ROWS,
        }
    ]


def test_side_by_side_names_the_confounds_of_every_row_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run b ran on another platform, and its 2-rank repeats on another CPU model
    too. The text report and the page name tool.platform once, in the pair's
    caption, and give only node_facts.cpu_model in the 2-rank row, under the
    column `other confounds`."""

    def moved(r: RunRecord, cpu: str) -> RunRecord:
        tool = r.tool.model_copy(update={"platform": "Linux-6.8-x86_64"})
        facts = [f.model_copy(update={"cpu_model": cpu}) for f in r.node_facts or []]
        return r.model_copy(update={"tool": tool, "node_facts": facts})

    runs = {
        "a": [sided(i, 1 + i // 3, 1) for i in range(6)],
        "b": [
            moved(sided(6 + i, 1 + i // 3, 2), ("Xeon", "Epyc")[i // 3])
            for i in range(6)
        ],
    }
    text, pairs = reported(tmp_path, capsys, runs)
    caption = "a and b, confounds on every row: tool.platform"
    start = text.index(f"side by side: {caption}")
    assert text[start + 1 : start + 4] == [
        (
            "workload a median a min to max a repeats b median b min to max "
            "b repeats ratio other confounds reasons"
        ),
        (
            "data.write ranks=1 write-4096 1.00 MB/s 1.00 to 1.00 MB/s 3 "
            "500.00 kB/s 500.00 to 500.00 kB/s 3 0.50x - -"
        ),
        (
            "data.write ranks=2 write-4096 2.00 MB/s 2.00 to 2.00 MB/s 3 "
            "1.00 MB/s 1.00 to 1.00 MB/s 3 0.50x node_facts.cpu_model -"
        ),
    ]
    (pair,) = pairs
    assert (
        pair["caption"],
        pair["columns"][8],
        [r["cells"][7] for r in pair["rows"]],
    ) == (
        caption,
        "other confounds",
        ["-", "node_facts.cpu_model"],
    )


def side_rows(table: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return the caption, then each row's workload link and ratio class, of every
    block of the `side-rows` table as `fake_dom.js` prints it."""
    found = []
    for block in table["children"]:
        caption, _, *rows = block["children"]
        found.append((caption["children"][0]["text"], "", ""))
        for row in rows:
            link = row["children"][0]["children"][0]
            found.append(
                (
                    link["text"],
                    link["attrs"]["href"],
                    row["children"][7]["attrs"]["class"],
                )
            )
    return found


@needs_node
@pytest.mark.parametrize("order", ["a,b", "b,a", "b,c"])
def test_side_by_side_comes_first_and_shows_chosen_pairs(order: str) -> None:
    """The page opens with Side by side above Overlay. Runs a and b, in either
    order, give the pair a and b, every benchmark's rows under side=all, and a
    workload's link opens its Overlay. Of b and c, which the summary compares only
    with a, the note names run a and the two workloads that b and c hold."""
    runs = side_runs()
    runs["c"] = [sided(20 + i, 1 + i // 3, 1) for i in range(6)]
    page = render_compare(*compared(**runs))
    assert page.index('id="side"') < page.index('id="overlay"')
    if order == "b,c":
        assert dom(page, f"?runs={order}", "side-note")["text"] == (
            "The summary compares 2 workloads that b and c hold only with a, the "
            "first run that has them: data.write ranks=1 write-4096; data.write "
            "ranks=2 write-4096."
        )
        return
    rows = side_rows(dom(page, f"?runs={order}&side=all", "side-rows"))
    assert rows == [
        ("a and b", "", ""),
        *(
            (row["workload"], f"?runs={order}&{row['link']}", f"fill-{row['fill']}")
            for row in SIDE_ROWS
        ),
    ]
    svg = dom(page, rows[2][1], "chart")["children"][0]
    series = [k["attrs"]["data-series"] for k in svg["children"] if k["tag"] == "g"]
    assert (svg["attrs"]["aria-label"], series) == (
        "Throughput, bytes/s by ranks, log2 scale",
        order.split(","),
    )


@needs_node
def test_side_by_side_holds_the_overlays_benchmark_unless_side_is_all() -> None:
    """Runs a and b share one coord.replace and two data.write workloads, and run c
    the two data.write workloads. On coord.replace, Side by side holds the one row
    of a and b, and the note links every benchmark's rows. Under side=all it holds
    the three rows, the saved URL keeps side=all, and the note links the
    coord.replace rows alone. With c chosen too, the note names a and c, which
    have no coord.replace row. On coord.append, which the summary compares but
    whose append phase has no row, the note names a and b. docs/dashboards.md
    quotes the note that names a and c as its example."""

    def appended(hour: int) -> RunRecord:
        return make_record(
            make_phase([(0, 10**9, 0, 1000)] * 2, name="append"),
            scenario="coord.append",
            run_id=f"p{hour}",
            started_at=T0 + timedelta(hours=hour),
        )

    runs = side_runs()
    runs["a"] += [appended(40 + i) for i in range(3)]
    runs["b"] += [appended(50 + i) for i in range(3)]
    runs["c"] = [sided(20 + i, 1 + i // 3, 1) for i in range(6)]
    explored, summary = compared(**runs)
    assert any(r.cell_label.startswith("coord.append ") for r in summary.comparisons)
    page = render_compare(explored, summary)
    scoped = "?runs=a,b&b=coord.replace"
    assert side_rows(dom(page, scoped, "side-rows"))[1:] == [
        (
            "coord.replace ranks=2 replace latency p50",
            f"?runs=a,b&{SIDE_ROWS[0]['link']}",
            "fill-d2",
        )
    ]
    note = dom(page, scoped, "side-note")
    assert (
        note["text"],
        [(k["text"], k["attrs"]["href"]) for k in note["children"]],
    ) == (
        "",
        [
            (
                "Show the rows of every benchmark, not only coord.replace.",
                "?runs=a%2Cb&b=coord.replace&p=replace&m=p50&cdf=all&side=all",
            )
        ],
    )
    wide = f"{scoped}&side=all"
    assert [r[0] for r in side_rows(dom(page, wide, "side-rows"))[1:]] == [
        row["workload"] for row in SIDE_ROWS
    ]
    assert dom(page, wide, ":url").endswith("&side=all")
    assert [
        (k["text"], k["attrs"]["href"])
        for k in dom(page, wide, "side-note")["children"]
    ] == [
        (
            "Show only the rows of coord.replace, the Overlay's benchmark.",
            "?runs=a%2Cb&b=coord.replace&p=replace&m=p50&cdf=all",
        )
    ]
    three = "?runs=a,b,c&b=coord.replace"
    assert [r[0] for r in side_rows(dom(page, three, "side-rows"))] == [
        "a and b",
        "coord.replace ranks=2 replace latency p50",
    ]
    missing_row = "a and c have no coord.replace row."
    for search, said, link in (
        (
            three,
            missing_row,
            "Show the rows of every benchmark, not only coord.replace.",
        ),
        (
            "?runs=a,b&b=coord.append",
            "a and b have no coord.append row.",
            "Show the rows of every benchmark, not only coord.append.",
        ),
    ):
        note = dom(page, search, "side-note")
        assert (note["text"], note["children"][-1]["text"]) == (said, link)
    doc = (Path(__file__).parents[2] / "docs" / "dashboards.md").read_text()
    assert f"`{missing_row}`" in doc


@needs_node
def test_side_note_says_no_workload_pairs_when_rank_counts_differ() -> None:
    """Run p1 holds 3 repeats at 2 ranks and run p4 3 repeats at 8 ranks, so the
    summary pairs none of their cells, though p1 is the first run and is chosen.
    The note says no workload pairs and names no run order as the cause."""
    runs = {
        "p1": [sided(i, 2, 1) for i in range(3)],
        "p4": [sided(10 + i, 8, 1) for i in range(3)],
    }
    explored, summary = compared(**runs)
    assert summary.comparisons == []
    page = render_compare(explored, summary)
    assert dom(page, "?runs=p1,p4", "side-note")["text"] == (
        "The summary pairs no workload between p1 and p4, so there are no "
        "side-by-side rows."
    )
    assert dom(page, "?runs=p1,p4", "side-rows")["attrs"]["hidden"] == ""


@needs_node
def test_side_note_names_shared_workloads_compared_with_an_earlier_run() -> None:
    """Run b holds 1 file per rank, and runs sweep and cap hold 1 and 2 files per
    rank, 3 repeats each. The summary compares the 1-file workload of sweep and of
    cap with b, the first run that has it, and only the 2-file workload of sweep
    with cap. With sweep and cap chosen, the block holds the 2-file row and the
    note names the 1-file workload and run b."""

    def held(first: int, files: tuple[int, ...]) -> list[RunRecord]:
        return [
            write(f"w{first + 3 * j + i}", first + 3 * j + i, 10**9, params=p)
            for j, p in enumerate({"files_per_rank": f} for f in files)
            for i in range(3)
        ]

    runs = {"b": held(0, (1,)), "sweep": held(10, (1, 2)), "cap": held(20, (1, 2))}
    explored, summary = compared(**runs)
    assert [
        (w.workload, w.runs) for w in compare_view(explored, summary).side_workloads
    ] == [
        ("data.write files_per_rank=1 ranks=2 write-4096", ["b", "sweep", "cap"]),
        ("data.write files_per_rank=2 ranks=2 write-4096", ["sweep", "cap"]),
    ]
    page = render_compare(explored, summary)
    assert [r[0] for r in side_rows(dom(page, "?runs=sweep,cap", "side-rows"))] == [
        "sweep and cap",
        "data.write files_per_rank=2 ranks=2 write-4096",
    ]
    assert dom(page, "?runs=sweep,cap", "side-note")["text"] == (
        "The summary compares 1 workload that sweep and cap hold only with b, the "
        "first run that has it: data.write files_per_rank=1 ranks=2 write-4096."
    )
    assert dom(page, "?runs=b,sweep", "side-note")["text"] == ""


def cdf_runs(bare: bool = False) -> dict[str, list[RunRecord]]:
    """Return runs a and b of `data.write` at 1 and 2 ranks, whose ops take 250 ms
    and 500 ms. With `bare`, run b's records hold no latency histogram."""
    runs = {}
    for name, op_ns, hour in (("a", 10**9, 0), ("b", 2 * 10**9, 2)):
        made = [write(f"{name}{n}", hour + n, op_ns, nodes=(0,) * n) for n in (1, 2)]
        if bare and name == "b":
            made = [
                r.model_copy(
                    update={
                        "phases": [
                            p.model_copy(
                                update={
                                    "latency": p.latency.model_copy(
                                        update={"histogram": None}
                                    )
                                }
                            )
                            for p in r.phases
                        ]
                    }
                )
                for r in made
            ]
        runs[name] = made
    return runs


def test_compare_points_carry_the_run_page_cdf() -> None:
    """A 250 ms op falls in the log2-linear-32 bucket of 2**27 + 27 * 2**22 to
    2**27 + 28 * 2**22 - 1 ns, and a 500 ms op in the bucket twice as wide and
    high, so the 2-rank points pool 8 ops each into one bucket."""
    runs = cdf_runs()
    (part,) = view(**runs).benchmarks[0].parts
    cdfs = {(pt.run, pt.at["ranks"]): pt.cdf for pt in part.points}
    assert cdfs == {
        ("a", "1"): [(251658239, 4)],
        ("a", "2"): [(251658239, 8)],
        ("b", "1"): [(503316479, 4)],
        ("b", "2"): [(503316479, 8)],
    }
    (run_part,) = run_view(explore(**runs)[0]).benchmarks[0].parts
    assert {pt.at["ranks"]: pt.cdf for pt in run_part.points} == {
        "1": [(251658239, 4)],
        "2": [(251658239, 8)],
    }


@needs_node
def test_cdf_overlays_each_line_at_the_chosen_x() -> None:
    """At `cdf=2`, the 2-rank points of a and b each draw a step line in their run's
    color and a mark at their p50 in their legend shape, a circle and a square, and
    the table gives their 8 ops and p50, with p90 and above under the sample floor
    of 10 ops. Without b's histograms, a note counts
    the line that has none."""
    page = render_compare(*compared(**cdf_runs()))
    svg = dom(page, "?runs=a,b&cdf=2", "cdf-chart")["children"][0]
    steps = [k["attrs"]["class"] for k in svg["children"] if k["tag"] == "polyline"]
    marks = [
        (k["tag"], k["attrs"]["class"], k["children"][0]["text"])
        for k in svg["children"]
        if k["tag"] in ("circle", "rect")
    ]
    assert (steps, marks) == (
        ["line l1", "line l2"],
        [
            ("circle", "mark s1", "a: p50 at most 252 ms"),
            ("rect", "mark s2", "b: p50 at most 503 ms"),
        ],
    )
    (table,) = dom(page, "?runs=a,b&cdf=2", "cdf-table")["children"]
    rows = [[td["text"] for td in tr["children"][1:]] for tr in table["children"]]
    assert rows == [
        ["Line", "Ops", "p50 at most", "p90 at most", "p99 at most", "p99.9 at most"],
        ["a", "8", "252 ms", "-", "-", "-"],
        ["b", "8", "503 ms", "-", "-", "-"],
    ]
    runs = cdf_runs(bare=True)
    one_line = {**runs, "a": runs["a"][:1]}
    assert drawn(one_line, "?runs=a,b&cdf=2", "cdf-note")["text"] == (
        "Not recorded for 1 of 1 line: its records come from an older PRISM that "
        "kept no latency histogram."
    )
    assert drawn(runs, "?runs=a,b&cdf=2", "cdf-note")["text"] == (
        "Not recorded for 1 of 2 lines: its records come from an older PRISM that "
        "kept no latency histogram."
    )
    runs["c"] = [
        r.model_copy(update={"run_id": f"c{i}"}) for i, r in enumerate(runs["b"])
    ]
    assert drawn(runs, "?runs=a,b,c&cdf=2", "cdf-note")["text"] == (
        "Not recorded for 2 of 3 lines: their records come from an older PRISM that "
        "kept no latency histogram."
    )


@needs_node
@pytest.mark.parametrize(
    ("part", "expected"),
    [
        (
            "quantiles",
            [
                ["", "Line", "Ops", "p50", "p90", "p99", "p99.9"],
                [
                    "",
                    "a",
                    "3,000",
                    "1.03 ms",
                    "1.03 ms",
                    "at least 16.9 s",
                    "at least 16.9 s",
                ],
            ],
        ),
        (
            "numbers",
            [
                ["line", "latency", "ops", "cumulative share"],
                ["a", "above 16.9 s", "3,000", "100%"],
            ],
        ),
        (
            "mark",
            [
                ("hollow l1", "a: 2% above 16.9 s"),
                ("mark s1", "a: p50 at most 1.03 ms"),
            ],
        ),
        (
            "line",
            [
                (1_032_191, 0),
                (1_032_191, 0.9),
                (4_128_767, 0.9),
                (4_128_767, 0.98),
                (16_911_433_728, 0.98),
            ],
        ),
        ("open-p50", [("hollow l1", "a: 62% above 16.9 s, p50 at least 16.9 s")]),
    ],
    ids=["quantiles", "numbers", "mark", "line", "open-p50"],
)
def test_compare_cdf_shows_fio_open_bucket(part: str, expected: list[Any]) -> None:
    page = render_compare(
        *compared(
            a=fio_open_cdf_repeats(open_p50=part == "open-p50"), b=[write("b", 0, 1)]
        )
    )
    search = "?runs=a,b&b=fio.job&p=read-and-write-80"
    assert fio_cdf_readout(page, search, part) == expected


@needs_node
@pytest.mark.parametrize(
    ("part", "expected"),
    [
        (
            "quantiles",
            [
                ["", "Line", "Ops", "p50", "p90", "p99", "p99.9"],
                [
                    "",
                    "a",
                    "3,000",
                    "1.03 ms",
                    "1.03 ms",
                    "at least 16.9 s",
                    "at least 16.9 s",
                ],
                ["", "b", "3,000", "1.03 ms", "1.03 ms", "4.13 ms", "4.13 ms"],
            ],
        ),
        ("numbers", ["line", "latency", "ops", "cumulative share"]),
        (
            "note",
            [
                (
                    "Each line pools the latency histograms of every repeat and rank of "
                    "its point at the chosen x value. A percentile reads as at most the "
                    "largest latency of its histogram bucket, which is within 1/32 of "
                    "the true value. In the histogram bucket with fio's open top bin, "
                    "it reads at least 16.9 s."
                ),
            ],
        ),
    ],
    ids=["quantiles", "numbers", "note"],
)
def test_compare_cdf_open_and_closed_lines(part: str, expected: list[Any]) -> None:
    closed = [
        r.model_copy(update={"run_id": r.run_id.replace("T120000Z", "T130000Z")})
        for r in fio_open_cdf_repeats(closed_repeats=3)
    ]
    page = render_compare(*compared(a=fio_open_cdf_repeats(), b=closed))
    search = "?runs=a,b&b=fio.job&p=read-and-write-80"
    result = fio_cdf_readout(page, search, part)
    assert (result[0] if part == "numbers" else result) == expected
