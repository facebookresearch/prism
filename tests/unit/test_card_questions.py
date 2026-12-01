# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Check the questions, work chips, captions, and footnotes of rendered Dossiers."""

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from support import fake_dom
from support.catalog_fixtures import (
    MIB,
    check,
    coord,
    data,
    fio,
    graphs_report,
    metadata,
    repeats,
)
from support.node import needs_node
from test_failed_only_checks import classes, text, walk

from prism_bench.record import RunRecord
from prism_bench.scenarios import load_scenario

CASES: dict[str, tuple[str, dict[str, Any], tuple[str, ...], tuple[str, ...]]] = {
    "metadata.create": (
        "create",
        {
            "layout": "per_rank",
            "fsync_dir": False,
            "durability": "close",
            "files_per_rank": 100000,
            "duration_s": 30,
        },
        ("share one directory", "directory fsync cost", "a per-rank layout curve"),
        ("layout per_rank", "dir fsync false", "durability close"),
    ),
    "metadata.delete": (
        "delete",
        {"layout": "per_rank", "fsync_dir": False, "files_per_rank": 1000},
        ("shared-directory contention", "slower than create"),
        ("layout per_rank", "dir fsync false"),
    ),
    "metadata.mkdir": (
        "mkdir",
        {
            "layout": "per_rank",
            "fsync_dir": False,
            "files_per_rank": 100000,
            "duration_s": 30,
        },
        ("one hot parent", "slower than file creates"),
        ("layout per_rank",),
    ),
    "metadata.rename": (
        "rename",
        {"layout": "per_rank", "fsync_dir": False, "files_per_rank": 1000},
        ("shared-directory rename",),
        ("layout per_rank",),
    ),
    "metadata.list": (
        "list",
        {
            "layout": "per_rank",
            "scan_rate": None,
            "files_per_rank": 1000,
            "listings": 100,
        },
        ("paced schedule", "by client or by node"),
        ("layout per_rank",),
    ),
    "metadata.stat": ("stat", {}, (), ("stat peer 0",)),
    "data.read": (
        "read-67108864",
        {
            "io_mode": "direct",
            "file_size": [67108864],
            "cache": "cold",
            "layout": "per_rank",
            "access": "sequential",
        },
        ("by file size", "buffered and direct"),
        ("I/O mode direct", "client cache cold", "layout per_rank"),
    ),
    "data.write": (
        "write-67108864",
        {"io_mode": "direct", "durability": "close", "layout": "per_rank"},
        ("committed",),
        ("durability close",),
    ),
    "checkpoint.torch_save": (
        "save",
        {"writer": "all_ranks", "durability": "fsync", "device": "cuda"},
        ("how much worse when every rank writes",),
        ("writer all_ranks", "durability fsync"),
    ),
    "checkpoint.dcp_load": (
        "load",
        {"cache": "warm", "device": "cuda"},
        ("client-cold",),
        ("client cache warm",),
    ),
    "checkpoint.torch_load": (
        "load",
        {"writer": "all_ranks", "cache": "warm", "device": "cuda"},
        ("one checkpoint file", "client-cold"),
        ("writer all_ranks", "client cache warm"),
    ),
    "coord.pingpong": (
        "pingpong",
        {"pairing": "same_node"},
        ("cross-client",),
        ("pairing same_node",),
    ),
    "coord.visibility": (
        "visibility",
        {
            "pairing": "same_node",
            "event": "touch",
            "poll": "open",
            "poll_interval_ms": 100,
            "pollers_per_rank": 1,
        },
        ("on one client", "by read pattern, cadence, and herd", "saw the name"),
        ("pairing same_node", "event touch", "poll open", "pollers per rank 1"),
    ),
    "coord.replace": (
        "replace",
        {"unit": "tree", "mutate": "siblings", "placement": "same_node"},
        ("while a writer swaps files",),
        ("unit tree", "mutate siblings"),
    ),
    "coord.lock": ("lock", {}, ("the records do not hold",), ()),
    "swarm.board": (
        "visibility",
        {"placement": "same_node", "check": "size", "publish": "replace"},
        ("another client", "by read pattern"),
        ("placement same_node", "check size"),
    ),
    "swarm.eventlog": (
        "append",
        {"consumers": 0, "placement": "same_node"},
        ("a consumer on another node",),
        ("placement same_node",),
    ),
    "swarm.sqlite": (
        "txn",
        {"share": "private", "journal": "delete", "placement": "cross_node"},
        (
            "one shared by the processes of one host",
            "one shared across hosts",
            "(not swept)",
        ),
        ("share private", "journal delete"),
    ),
    "swarm.state": ("update", {}, (), ("style lock_replace",)),
    "agent.tools": (
        "steady",
        {"agents_per_rank": 4, "mix": "bash-only@1"},
        ("agents per node grow",),
        ("mix bash-only@1",),
    ),
    "fio.job": (
        "read-throughput",
        {"job": "tiny"},
        ("agree with fio", "per-section ceilings"),
        ("job tiny",),
    ),
    "workflow.copy_tree": (
        "copy",
        {"method": "copy"},
        ("server-side methods",),
        ("method copy",),
    ),
    "workflow.git_clone": (
        "status",
        {"mode": "status"},
        ("a full checkout", "share one repo"),
        ("mode status",),
    ),
    "workflow.conda": (
        "install",
        {"pkgs_dir": "local", "spec": "conda-spec.txt"},
        ("package cache on this storage",),
        ("pkgs dir local",),
    ),
    "workflow.python_import": (
        "import",
        {"env_profile": "venv", "cache": "cold", "herd": True},
        ("json imports from the local install", "weak target signal"),
        ("env profile venv",),
    ),
}


def records_of(benchmark: str, part: str, params: dict[str, Any]) -> list[RunRecord]:
    """Make three repeats at each of two placements for the indicated part."""
    params_type = load_scenario(benchmark).Params
    full = params_type.model_validate(params).model_dump(mode="json")
    if benchmark == "metadata.create":
        return [
            r.model_copy(update={"params": full})
            for r in metadata(1)
            if not r.params["fsync_dir"]
        ]
    if benchmark == "data.read":
        return [
            r.model_copy(update={"params": full})
            for r in data(1)
            if r.phases[0].name == part and r.params["io_mode"] == "direct"
        ]
    if benchmark == "coord.lock":
        return [
            r.model_copy(
                update={
                    "params": {**full, "lock_kind": kind},
                    "semantics": [check(f"{kind}_exclusion", True, 1000)],
                }
            )
            for r in coord(1)
            if r.scenario == benchmark
            for kind in ("fcntl", "flock")
        ]
    placements = (
        ((2, 2), (4, 4))
        if benchmark in {"agent.tools", "metadata.list"}
        else ((2, 2), (8, 2))
    )
    if params.get("pairing") == "same_node" or params.get("placement") == "same_node":
        placements = ((4, 2), (8, 2))
    nbytes = {
        "data.write": 4 * 67108864,
        "fio.job": 100 * 524288,
    }.get(benchmark, 2**30 if benchmark.startswith("checkpoint.") else 0)
    return [
        r
        for ranks, nodes in placements
        for r in repeats(
            3, benchmark, part, ranks, nodes, 100, params=full, nbytes=nbytes
        )
    ]


def dossier(
    root: Path, benchmark: str, part: str, params: dict[str, Any]
) -> dict[str, Any]:
    """Render the Dossier of one benchmark and part."""
    out = graphs_report(root, a=records_of(benchmark, part, params))
    page = (out / "explorer" / "graphs.html").read_text()
    return render_dossier(page, benchmark)


def render_dossier(page: str, benchmark: str) -> dict[str, Any]:
    """Return the Dossier from a rendered graphs page."""
    dom = fake_dom.dom(page, "families", f"?view=bench&b={benchmark}")
    (card,) = [n for n in walk(dom) if classes(n) == ["dossier"]]
    return card


def header(card: dict[str, Any]) -> dict[str, Any]:
    """Return the card's header."""
    (head,) = [n for n in walk(card) if classes(n) == ["dhead"]]
    return head


def work_chips(head: dict[str, Any]) -> list[str]:
    """Return the text of the chips in the header's chip row."""
    (row,) = [n for n in walk(head) if classes(n) == ["chiprow"]]
    return [text(n) for n in walk(row) if classes(n) == ["chip"]]


@needs_node
@pytest.mark.parametrize("benchmark", CASES)
def test_card_text_holds_for_the_records_it_reads(
    tmp_path: Path, benchmark: str
) -> None:
    part, params, stale, chips = CASES[benchmark]
    card = dossier(tmp_path, benchmark, part, params)
    head = header(card)
    (question,) = [text(n) for n in walk(head) if classes(n) == ["question"]]
    (how,) = [n for n in walk(head) if classes(n) == ["how"]]
    (left_out,) = [
        text(n)
        for n in walk(how)
        if text(n).startswith("Left out: ") and n["tag"] == "p"
    ]
    prose = [
        question,
        left_out,
        *(text(n) for n in walk(card) if classes(n) == ["caption"]),
    ]
    rendered_chips = work_chips(head)
    stale_found = [phrase for phrase in stale if any(phrase in line for line in prose)]
    chips_missing = [chip for chip in chips if chip not in rendered_chips]
    assert (stale_found, chips_missing) == ([], [])


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "part", "size"),
    [
        ("checkpoint.dcp_save", "save", "state dict tensor bytes per rank 4 MiB"),
        ("checkpoint.dcp_load", "load", "shard tensor bytes per rank 4 MiB"),
        ("checkpoint.dcp_load_full", "load", "whole state dict tensor bytes 4 MiB"),
        ("checkpoint.torch_save", "save", "tensor bytes per writer file 4 MiB"),
        ("checkpoint.torch_load", "load", "tensor bytes per checkpoint file 4 MiB"),
    ],
)
def test_checkpoint_size_chip_names_the_tensor_population(
    tmp_path: Path, benchmark: str, part: str, size: str
) -> None:
    card = dossier(tmp_path, benchmark, part, {"target_bytes": 4 * 2**20})
    chips = work_chips(header(card))
    assert [c for c in chips if "4 MiB" in c] == [size]


@needs_node
def test_checkpoint_held_size_names_state_dict_bytes_per_rank(tmp_path: Path) -> None:
    benchmark = "checkpoint.dcp_save"
    out = graphs_report(
        tmp_path,
        a=[
            record
            for nodes in (2, 4)
            for size in (2**30, 2**31)
            for record in repeats(
                3,
                benchmark,
                "save",
                nodes,
                nodes,
                2,
                nbytes=size,
                params={"device": "cpu", "target_bytes": size},
            )
        ],
    )
    page = (out / "explorer" / "graphs.html").read_text()
    search = f"?view=overview&place=2r·2n&pin:{benchmark}:save:target_bytes=1+GiB"
    assert [
        text(n)
        for n in walk(fake_dom.dom(page, "overview", search))
        if n["attrs"].get("title") == "the held values picked in the Dossier"
    ] == ["state dict tensor bytes per rank 1 GiB"]


@needs_node
def test_footnotes_sit_under_the_question(tmp_path: Path) -> None:
    part, params, _, _ = CASES["metadata.create"]
    card = dossier(tmp_path, "metadata.create", part, params)
    note = "dir fsync pair omitted: one dir fsync level in the records"
    assert [text(n) for n in walk(card) if n["tag"] == "p" and text(n) == note] == [
        note
    ]
    head = header(card)
    children = head["children"]
    (chips_at,) = [i for i, n in enumerate(children) if classes(n) == ["chiprow"]]
    assert note in [
        text(n)
        for n in children[chips_at + 1 :]
        if n["tag"] == "p" and classes(n) == ["note"]
    ]


@needs_node
def test_quiet_pair_footnote_names_the_time_unit(tmp_path: Path) -> None:
    card = dossier(tmp_path, "swarm.board", "visibility", {"quiet_ms": 30_000})
    notes = [text(n) for n in walk(header(card)) if classes(n) == ["note"]]
    assert "quiet (ms) pair omitted: one quiet (ms) level in the records" in notes


@needs_node
def test_footnotes_follow_chips_and_precede_tool_versions(tmp_path: Path) -> None:
    benchmark = "agent.tools"
    part, params, _, _ = CASES[benchmark]
    out = graphs_report(tmp_path, a=records_of(benchmark, part, params))
    page = (out / "explorer" / "graphs.html").read_text()
    found = re.search(r'id="graphs-view">(.*?)</script>', page)
    assert found is not None
    (bench,) = json.loads(found.group(1))["benchmarks"]
    (drawn,) = [p for p in bench["parts"] if p["id"] == part]
    footnotes, tools = drawn["footnotes"], drawn["tools"]
    assert footnotes and tools

    children = header(render_dossier(page, benchmark))["children"]
    (chip_at,) = [i for i, n in enumerate(children) if classes(n) == ["chiprow"]]
    notes = {text(n): i for i, n in enumerate(children) if classes(n) == ["note"]}
    first_tool_at = min(notes[line] for line in tools)
    for note in footnotes:
        assert chip_at < notes[note] < first_tool_at, note


@needs_node
@pytest.mark.parametrize(
    ("benchmark", "expected"),
    [
        pytest.param(
            "data.read",
            [
                (
                    "throughput size chart and latency size chart omitted: "
                    "one file size (1 MiB) in the records"
                ),
                "rank spread scale chart omitted: one placement in the records",
                "I/O mode pair omitted: one I/O mode level in the records",
                "throughput size chart omitted: one read fraction (1.0) in the records",
            ],
            id="data.read",
        ),
        pytest.param(
            "fio.job",
            [
                "IOPS section rows omitted: no section is judged by IOPS",
                "ladder omitted: no cells",
                (
                    "latency scale chart, rank spread scale chart, and rate_metric "
                    "scale chart omitted: no section with data at multiple placements"
                ),
            ],
            id="fio.job",
        ),
    ],
)
def test_footnotes_of_one_reason_fold_into_one(
    tmp_path: Path, benchmark: str, expected: list[str]
) -> None:
    """Footnotes that give one reason for leaving out several charts fold into
    one note that names each chart. The note joins two names with "and" and uses
    commas and ", and" for three. A different reason gets its own note, even
    when it names a chart in a folded note.
    """
    if benchmark == "data.read":
        records = repeats(
            3,
            "data.read",
            "read",
            4,
            2,
            8,
            nbytes=8 * MIB,
            params={
                "file_size": MIB,
                "io_mode": "direct",
                "read_fraction": 1.0,
                "access": "sequential",
            },
        )
    else:
        records = fio(1)
    out = graphs_report(tmp_path, a=records)
    page = (out / "explorer" / "graphs.html").read_text()
    children = header(render_dossier(page, benchmark))["children"]
    notes = [text(n) for n in children if classes(n) == ["note"]]
    assert [note for note in notes if " omitted" in note] == expected


@needs_node
def test_null_consumers_get_no_chip(tmp_path: Path) -> None:
    head = header(dossier(tmp_path, "swarm.eventlog", "append", {"consumers": None}))
    assert [chip for chip in work_chips(head) if chip.startswith("consumers")] == []


@needs_node
def test_a_missing_enabling_param_enables_no_chip(tmp_path: Path) -> None:
    benchmark = "metadata.list"
    records = []
    for record in records_of(benchmark, "list", {}):
        params = dict(record.params)
        del params["tree_depth"]
        records.append(record.model_copy(update={"params": params}))
    out = graphs_report(tmp_path, a=records)
    page = (out / "explorer" / "graphs.html").read_text()
    head = header(render_dossier(page, benchmark))
    assert [chip for chip in work_chips(head) if chip.startswith("fanout")] == []


@needs_node
@pytest.mark.parametrize(
    "benchmark,part,param_sets,prefixes,expected",
    [
        pytest.param(
            "swarm.sqlite",
            "txn",
            [{"share": "private"}],
            ("placement",),
            [],
            id="sqlite-private",
        ),
        pytest.param(
            "swarm.sqlite",
            "txn",
            [{"share": "file", "journal": "delete"}],
            ("placement",),
            ["placement cross_node"],
            id="sqlite-file",
        ),
        pytest.param(
            "swarm.sqlite",
            "txn",
            [{"share": "file", "journal": "delete", "placement": "same_node"}],
            ("placement",),
            ["placement same_node"],
            id="sqlite-file-same-node",
        ),
        pytest.param(
            "swarm.sqlite",
            "txn",
            [{"share": "private", "placement": "same_node"}],
            ("placement",),
            [],
            id="sqlite-private-same-node",
        ),
        pytest.param(
            "swarm.sqlite",
            "txn",
            [
                {"share": "private", "journal": "delete"},
                {"share": "file", "journal": "delete"},
            ],
            ("placement",),
            ["placement cross_node"],
            id="sqlite-mixed-share",
        ),
        pytest.param(
            "swarm.sqlite",
            "txn",
            [{"share": "private"}, {"share": "host", "journal": "wal"}],
            ("placement",),
            [],
            id="sqlite-varied-share-without-file",
        ),
        pytest.param(
            "swarm.board",
            "visibility",
            [{"writer_fd": "close"}],
            ("flush", "poll interval", "durability"),
            ["durability close", "poll interval 0 ms"],
            id="board-close",
        ),
        pytest.param(
            "swarm.board",
            "visibility",
            [{"writer_fd": "held", "publish": "append"}],
            ("flush",),
            ["flush none"],
            id="board-held",
        ),
        pytest.param(
            "workflow.python_import",
            "import",
            [{}],
            ("client cache",),
            [],
            id="python-import-defaults",
        ),
        pytest.param(
            "workflow.python_import",
            "import",
            [{"env_profile": "venv"}],
            ("client cache",),
            ["client cache as-is"],
            id="python-import-venv",
        ),
        pytest.param(
            "metadata.list", "list", [{}], ("fanout",), [], id="list-defaults"
        ),
        pytest.param(
            "metadata.list",
            "list",
            [{"tree_depth": 2}],
            ("fanout",),
            ["fanout 4"],
            id="list-tree",
        ),
        pytest.param(
            "data.read",
            CASES["data.read"][0],
            [CASES["data.read"][1]],
            ("read peer",),
            [],
            id="read-without-peer",
        ),
        pytest.param(
            "data.read",
            CASES["data.read"][0],
            [{**CASES["data.read"][1], "assign": "peer"}],
            ("read peer",),
            ["read peer 0"],
            id="read-with-peer",
        ),
    ],
)
def test_conditional_work_chips_follow_record_values(
    tmp_path: Path,
    benchmark: str,
    part: str,
    param_sets: list[dict[str, Any]],
    prefixes: tuple[str, ...],
    expected: list[str],
) -> None:
    records = [
        record
        for params in param_sets
        for record in records_of(benchmark, part, params)
    ]
    out = graphs_report(tmp_path, a=records)
    page = (out / "explorer" / "graphs.html").read_text()
    head = header(render_dossier(page, benchmark))
    assert [chip for chip in work_chips(head) if chip.startswith(prefixes)] == expected


@needs_node
@pytest.mark.parametrize(
    "benchmark",
    ["checkpoint.dcp_load", "checkpoint.dcp_load_full", "checkpoint.torch_load"],
)
def test_cold_load_cards_say_the_client_cache_is_cold(
    tmp_path: Path, benchmark: str
) -> None:
    head = header(dossier(tmp_path, benchmark, "load", {"cache": "cold"}))
    assert "client cache cold" in work_chips(head)


@needs_node
def test_held_cache_select_says_client_cache(tmp_path: Path) -> None:
    benchmark = "checkpoint.dcp_load"
    records = [
        record
        for cache in ("cold", "warm")
        for record in records_of(benchmark, "load", {"cache": cache})
    ]
    out = graphs_report(tmp_path, a=records)
    page = (out / "explorer" / "graphs.html").read_text()
    head = header(render_dossier(page, benchmark))
    selects = [
        (n["text"], [text(option) for option in select["children"]])
        for n in walk(head)
        if n["tag"] == "label"
        for select in n["children"]
        if select.get("tag") == "select"
    ]
    assert [label for label, options in selects if options == ["cold", "warm"]] == [
        "client cache"
    ]


def chart_and_card_text(node: dict[str, Any]) -> Iterator[str]:
    """Yield prose and chart labels outside chips and per-cell readouts."""
    if "tag" in node and {"chiprow", "nums", "answers"}.intersection(classes(node)):
        return
    yield str(node["text"])
    for child in node.get("children", []):
        yield from chart_and_card_text(child)


_SQLITE_HOST_PARAMS = {
    "journal": "wal",
    "synchronous": "full",
    "busy_timeout_ms": 30000,
    "txns_per_rank": 30000,
    "row_size": 256,
    "duration_s": 60,
}


@needs_node
@pytest.mark.parametrize(
    "ranks,nodes,params,levels",
    [
        pytest.param(
            8,
            2,
            [
                {"share": "private", "journal": "delete", "placement": "cross_node"},
                {"share": "file", "journal": "delete", "placement": "cross_node"},
            ],
            ["private", "file"],
            id="delete-cross-node",
        ),
        pytest.param(
            4,
            1,
            [
                {"share": "private", "journal": "wal", "placement": "same_node"},
                {"share": "file", "journal": "delete", "placement": "same_node"},
            ],
            ["private", "file"],
            id="mixed-journal-same-node",
        ),
        pytest.param(
            16,
            1,
            [
                {**_SQLITE_HOST_PARAMS, "share": "private"},
                {
                    **_SQLITE_HOST_PARAMS,
                    "share": "host",
                    "readers_per_rank": 1,
                    "read_interval_ms": 1000,
                },
            ],
            ["private", "host"],
            id="wal-private-and-host",
        ),
    ],
)
def test_sqlite_levels_name_the_share_level_alone(
    tmp_path: Path,
    ranks: int,
    nodes: int,
    params: list[dict[str, Any]],
    levels: list[str],
) -> None:
    benchmark = "swarm.sqlite"
    model = load_scenario(benchmark).Params
    records = [
        record
        for values in params
        for record in repeats(
            3,
            benchmark,
            "txn",
            ranks,
            nodes,
            100,
            params=model.model_validate(values).model_dump(mode="json"),
            nbytes=0,
        )
    ]
    out = graphs_report(tmp_path, a=records)
    page = (out / "explorer" / "graphs.html").read_text()
    card = render_dossier(page, benchmark)
    head = header(card)
    words = str.maketrans("_-", "  ")
    card_text = " ".join(chart_and_card_text(card)).translate(words)
    chips = work_chips(head)
    unexpected = [
        f"{param} {value}"
        for param, values in {
            "journal": ("wal", "delete"),
            "placement": ("cross_node", "same_node"),
        }.items()
        for value in values
        if f"{param} {value}" not in chips
        and re.search(rf"\b{value.translate(words)}\b", card_text, re.IGNORECASE)
    ]
    (share_chart,) = [
        n
        for n in walk(card)
        if n["tag"] == "figure"
        and any(h["tag"] == "h4" and text(h) == "Txn p99" for h in walk(n))
    ]
    chart = next(n for n in walk(share_chart) if n["tag"] == "svg")
    labels = [
        text(child)
        for n in walk(chart)
        if n["tag"] == "text"
        for child in n["children"]
        if child.get("tag") == "title"
    ]
    assert (unexpected, labels) == ([], levels)
