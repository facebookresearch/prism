# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The graphs page reads the data.read list phase by its entry rate."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlsplit

import pytest
from support import fake_dom
from support.catalog_fixtures import MIB, SECOND, graphs_report, repeats
from support.node import needs_node
from support.records import make_phase, make_record
from test_catalog import fio_match
from test_overview import text, walk

from prism_bench.dashboard import common
from prism_bench.dashboard.catalog import HEADLINE
from prism_bench.dashboard.chart_rules import (
    headline_metric,
    part_charts,
    parts_of,
    systems_of,
)
from prism_bench.dashboard.common import drawn_repeat, drawn_repeat_metric, repeat_order
from prism_bench.record import RunRecord
from prism_bench.scenarios import load_scenario
from prism_bench.summary import Aggregate, Summary

READ = "data.read"
LIST_RATES = {"4r·2n": 200, "8r·4n": 400}
LIST_SKEW_NS_FOR_HOLLOW_MARKS = 20_000_000
Report = tuple[str, dict[str, Any], Summary]


def _reads(
    file_size: int, *, listing: bool, io_mode: Literal["buffered", "direct"] = "direct"
) -> list[RunRecord]:
    scenario = load_scenario(READ)
    params = scenario.Params.model_validate(
        {
            "file_size": [file_size],
            "files_per_rank": 4,
            "block_size": min(MIB, file_size),
            "io_mode": io_mode,
            "cache": "cold",
            "list": listing,
            "read_fraction": 1.0,
            "access": "sequential",
        }
    ).model_dump(mode="json")
    records = []
    hour = 9 if io_mode == "direct" else 10
    for copies in (1, 2) if listing else (1,):
        for repeat, ops in enumerate(
            [(100, 100, 80, 20), (25, 25, 25, 25), (60, 60, 60, 20)], start=1
        ):
            start = datetime(2026, 11, 23, hour, copies, repeat, tzinfo=timezone.utc)
            phases = []
            if listing:
                phases.append(
                    make_phase(
                        [(r // 2, SECOND, 0, n) for r, n in enumerate(ops * copies)],
                        name="list",
                        started_at=start,
                        skew_bound_ns=LIST_SKEW_NS_FOR_HOLLOW_MARKS,
                    )
                )
            phases.append(
                make_phase(
                    [
                        (r // 2, 2 * copies * SECOND, 4 * file_size, 4)
                        for r in range(4 * copies)
                    ],
                    name=f"read-{file_size}",
                    started_at=start,
                )
            )
            record = make_record(
                *phases,
                scenario=READ,
                params=params,
                started_at=start,
                io_mode=io_mode,
                durability="fsync",
            )
            records.append(record.model_copy(update={"workload": scenario.workload}))
    return records


def _report(root: Path, records: list[RunRecord]) -> Report:
    out = graphs_report(root, a=records)
    page = (out / "explorer" / "graphs.html").read_text()
    view = json.loads(page.split('id="graphs-view">', 1)[1].split("</script>", 1)[0])
    return page, view, Summary.model_validate_json((out / "summary.json").read_text())


@pytest.fixture(scope="module")
def checkpoints() -> list[RunRecord]:
    """Three checkpoint repeats at each data.read placement."""
    return [
        record
        for ranks, nodes in ((4, 2), (8, 4))
        for record in repeats(
            3,
            "checkpoint.dcp_load_full",
            "load",
            ranks,
            nodes,
            5,
            nbytes=2**30,
            params={"target_bytes": 2**30},
        )
    ]


@pytest.fixture(scope="module")
def with_list(
    tmp_path_factory: pytest.TempPathFactory, checkpoints: list[RunRecord]
) -> Report:
    """List and read cells beside checkpoint.dcp_load_full cells at the same
    placements, the list cells hollow so the rail's dots tell the two parts apart."""
    return _report(
        tmp_path_factory.mktemp("zero-byte-parts"),
        [*_reads(64 * MIB, listing=True), *checkpoints],
    )


@pytest.fixture(scope="module")
def list_only(
    tmp_path_factory: pytest.TempPathFactory, checkpoints: list[RunRecord]
) -> Report:
    """Checkpoint cells beside data.read records that only measured list."""
    records = [
        r.model_copy(update={"phases": r.phases[:1]})
        for r in _reads(64 * MIB, listing=True)
    ]
    return _report(tmp_path_factory.mktemp("list-only"), [*records, *checkpoints])


@pytest.fixture(scope="module")
def small_read(tmp_path_factory: pytest.TempPathFactory) -> Report:
    """Three repeats reading 4 KiB files, with no list phase."""
    return _report(tmp_path_factory.mktemp("small-read"), _reads(4096, listing=False))


@pytest.fixture(scope="module")
def both_io_modes(tmp_path_factory: pytest.TempPathFactory) -> Report:
    """List and read cells in both I/O modes at both placements."""
    return _report(
        tmp_path_factory.mktemp("both-io-modes"),
        [
            *_reads(64 * MIB, listing=True),
            *_reads(64 * MIB, listing=True, io_mode="buffered"),
        ],
    )


@pytest.fixture(scope="module")
def zero_rate_fio(tmp_path_factory: pytest.TempPathFactory) -> Report:
    """A fio section with only zero-byte repeats beside matching direct reads."""
    return _report(
        tmp_path_factory.mktemp("zero-rate-fio"), fio_match([0, 0, 0], [88, 99, 110])
    )


def _parts(view: dict[str, Any], benchmark: str = READ) -> list[dict[str, Any]]:
    (found,) = [b for b in view["benchmarks"] if b["name"] == benchmark]
    return list(found["parts"])


def test_a_part_that_moved_no_bytes_reads_its_op_rate(with_list: Report) -> None:
    _, view, summary = with_list
    (part,) = [p for p in _parts(view) if p["id"] == "list"]
    y = part["lead"]["spec"]["y"]
    assert (y["metric"], y["unit"]) == ("ops_per_s", "entries/s")
    assert part["unit"] == "entries/s"
    assert {n["place"]: n["median"] for n in part["numbers"]} == LIST_RATES
    charts = part_charts(
        READ,
        "list",
        parts_of(summary)[READ]["list"],
        systems_of(common.targets(summary)),
        summary,
    )
    assert charts and all(c.y.unit != "B/s" for c in charts)


def test_a_remapped_row_chart_takes_the_id_of_the_chart_it_draws(
    both_io_modes: Report,
) -> None:
    _, view, _ = both_io_modes
    (part,) = [p for p in _parts(view) if p["id"] == "list"]
    specs = [d["spec"] for d in [part["lead"], *part["support"]]]
    (pair,) = [s for s in specs if s["type"] == "pair"]
    assert (pair["id"], pair["x"]["unit"]) == (
        "data.read:list:pair:ops_per_s:io_mode",
        "entries/s",
    )
    assert all("throughput_bps" not in s["id"] for s in specs)
    assert all((s.get("y") or s.get("x") or {}).get("unit") != "B/s" for s in specs)


def test_a_fio_section_that_moved_no_bytes_keeps_its_iops_fallback(
    zero_rate_fio: Report,
) -> None:
    _, view, _ = zero_rate_fio
    (part,) = _parts(view, "fio.job")
    assert part["lead"]["spec"]["id"] == "fio.job:match-direct:group:ops_per_s:section"
    assert part["fallback_used"] is True
    assert (
        "GB/s section rows omitted: no section is judged by GB/s" in part["footnotes"]
    )
    assert (
        sum(
            d["spec"]["id"].endswith("group:ops_per_s:section")
            for d in [part["lead"], *part["support"]]
        )
        == 1
    )


def test_each_list_cell_draws_the_repeat_of_its_median_op_rate(
    with_list: Report,
) -> None:
    _, view, summary = with_list
    repeat_ids = {
        f"{4 * copies}r·{2 * copies}n": f"data.read-20261123T09{copies:02d}03Z-00000000"
        for copies in (1, 2)
    }
    (part,) = [p for p in _parts(view) if p["id"] == "list"]
    specs = [d["spec"] for d in [part["lead"], *part["support"]]]
    (stragglers,) = [c for c in specs if c["type"] == "stragglers"]
    assert {
        row["place"]: (row["repeat"], row["repeats"], row["median"], row["run_id"])
        for row in stragglers["rows"]
    } == {place: (3, 3, "median rate", rid) for place, rid in repeat_ids.items()}
    assert any(
        point["ranks"] == 4 and "rank 3 on h1 at 0.333×" in (point["note"] or "")
        for c in specs
        if (c.get("y") or {}).get("metric") == "rank_spread"
        for series in c["series"]
        for point in series["points"]
    )
    cells = [c for c in summary.cells if c.scenario == READ and c.phase == "list"]
    assert len(cells) == 2
    for cell in cells:
        place = f"{cell.world_size}r·{cell.num_nodes}n"
        phases = sorted(
            (p for p in summary.phases if p.cell == cell.cell and p.phase == "list"),
            key=repeat_order,
        )
        assert drawn_repeat_metric(cell) == "ops_per_s"
        assert drawn_repeat(cell, phases) == 2
        pin = f"{cell.cell}:list"
        assert parse_qs(urlsplit(view["pins"][pin]["facts"]).query)["rid"] == [
            repeat_ids[place]
        ]
        cdf = view["series_data"][pin]["cdf"]
        assert (cdf["title"], cdf["points"][-1][1]) == (
            "Latency CDF · median repeat",
            LIST_RATES[place],
        )


def test_the_scoreboard_rail_and_board_read_the_first_part_that_moved_bytes(
    with_list: Report,
) -> None:
    _, view, summary = with_list
    overview = view["overview"]
    cells = [
        c for c in summary.cells if c.scenario == READ and c.phase == "read-67108864"
    ]
    assert len(cells) == 2
    for cell in cells:
        place = f"{cell.world_size}r·{cell.num_nodes}n"
        (row,) = [r for r in overview["boards"][place] if r["benchmark"] == READ]
        (score,) = row["cells"]
        assert (score["pin"], score["agg"]["median"], score["value"]) == (
            f"{cell.cell}:read-67108864",
            536_870_912,
            "537 MB/s",
        )
    (rail,) = [r for r in overview["rail"] if r["name"] == READ]
    assert rail["dots"] == {"4r·2n": ["●"], "8r·4n": ["●"]}
    assert [p["id"] for p in _parts(view)] == ["read", "list"]


@needs_node
def test_the_rendered_scoreboard_row_and_board_tile_read_the_read_part(
    with_list: Report,
) -> None:
    page, _, _ = with_list
    for place in ("4r·2n", "8r·4n"):
        query = f"?place={place}&pick=data.read"
        (tr,) = [
            n
            for n in walk(fake_dom.dom(page, "overview", query))
            if n["attrs"].get("class") == "row"
        ]
        rendered = text(tr)
        assert "537 MB/s" in rendered
        assert "0 B/s" not in rendered and not re.search(r"\blist\b", rendered)
    (tile,) = [
        n
        for n in walk(fake_dom.dom(page, "families", "?view=board&pick=data.read"))
        if n["attrs"].get("class") == "tile"
    ]
    rendered = text(tile)
    assert "one whole-file read" in rendered
    assert "0 B/s" not in rendered and not re.search(r"\blist\b", rendered)


def test_a_small_read_keeps_its_bytes_rate(small_read: Report) -> None:
    _, view, summary = small_read
    (part,) = _parts(view)
    (cell,) = parts_of(summary)[READ]["read"].cells
    assert common.moves_no_bytes([cell.row]) is False
    read_once = cell.row.model_copy(
        update={"throughput_bps": Aggregate(median=0, min=0, max=32_768)}
    )
    assert common.moves_no_bytes([read_once]) is False
    assert drawn_repeat_metric(cell.row) == "throughput_bps"
    assert headline_metric(HEADLINE[READ], cell) == "throughput_bps"
    axis = part["lead"]["spec"]["x"]
    assert (axis["metric"], axis["unit"], part["unit"]) == (
        "throughput_bps",
        "B/s",
        "B/s",
    )
    (row,) = [r for r in view["overview"]["boards"]["4r·2n"] if r["benchmark"] == READ]
    (score,) = row["cells"]
    assert (row["label"], score["value"]) == ("data.read · throughput ↑", "32.8 kB/s")


def test_the_checkpoint_reference_skips_a_part_that_moved_no_bytes(
    with_list: Report,
) -> None:
    _, view, _ = with_list
    (part,) = _parts(view, "checkpoint.dcp_load_full")
    spec = part["lead"]["spec"]
    ref = "Reference data.read 64 MiB direct, cold, per node at"
    assert spec["y"]["metric"] == "throughput_per_node"
    assert {p["ranks"]: p["note"] for s in spec["series"] for p in s["points"]} == {
        4: f"{ref} 268.44 MB/s",
        8: f"{ref} 134.22 MB/s",
    }


def test_the_checkpoint_reference_is_left_out_when_no_cell_moved_bytes(
    list_only: Report,
) -> None:
    _, view, _ = list_only
    (part,) = _parts(view, "checkpoint.dcp_load_full")
    spec = part["lead"]["spec"]
    assert spec["y"]["metric"] == "throughput_per_node"
    assert {p["ranks"]: p["note"] for s in spec["series"] for p in s["points"]} == {
        4: None,
        8: None,
    }
