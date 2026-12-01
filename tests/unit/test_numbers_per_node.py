# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The Dossier Numbers table divides whole-job rates by the nodes in each cell."""

from pathlib import Path

import pytest
from support.catalog_fixtures import graphs_report, rec, repeats
from support.node import needs_node
from test_graphs_page import drawn, text, walk
from test_run_page import beside


@pytest.fixture(scope="module")
def numbers_report(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The run has standalone and victim creates, both DCP loads, and data reads."""
    records = [
        rec("metadata.create", "create", ranks, nodes, ops + delta)
        for ranks, nodes, ops in ((32, 8, 500), (256, 64, 375))
        for delta in (-50, 50, 0)
    ]
    records.append(beside("victim", workload=records[0].workload))
    for bench in ("checkpoint.dcp_load", "checkpoint.dcp_load_full"):
        records.extend(
            repeats(
                3,
                bench,
                "load",
                2,
                2,
                1,
                nbytes=2**30,
                params={"device": "cpu", "target_bytes": 2**30},
            )
        )
    records.extend(
        repeats(
            3,
            "data.read",
            "read",
            4,
            2,
            8,
            nbytes=8 * 2**26,
            params={
                "file_size": 2**26,
                "io_mode": "direct",
                "read_fraction": 1.0,
                "access": "sequential",
            },
        )
    )
    return graphs_report(tmp_path_factory.mktemp("numbers-per-node"), a=records)


def _numbers(
    out: Path, benchmark: str, extra_search: str = ""
) -> dict[str, list[list[str]]]:
    nodes, _ = drawn(out, f"?view=bench&b={benchmark}{extra_search}", read_url=False)
    tables = {}
    for card in (n for n in nodes if n["attrs"].get("class") == "dossier"):
        (title,) = [text(n) for n in walk(card) if n["tag"] == "h1"]
        table = next(n for n in walk(card) if n["attrs"].get("class") == "nums")
        tables[title] = [
            [text(c) for c in row["children"]]
            for row in walk(table)
            if row["tag"] == "tr" and len(row["children"]) > 1
        ]
    return tables


@needs_node
def test_numbers_divides_whole_job_medians_by_each_cells_nodes(
    numbers_report: Path,
) -> None:
    """The middle repeats make 32 × 500 = 16,000 and 256 × 375 = 96,000 creates
    in 1 s. Dividing by 8 and 64 nodes gives 2,000 and 1,500 creates/s per node.
    The table lists every cell the lead draws even when 32r·8n is picked.
    A sharded load takes 1 s. A full load reads 1 GiB in 1 s per node, about
    1.07 GB/s. Those leads need no per-node column.
    """
    for bench, value in (
        ("checkpoint.dcp_load", "1 s"),
        ("checkpoint.dcp_load_full", "1.07 GB/s"),
    ):
        head, *rows = _numbers(numbers_report, bench)[bench]
        assert "per node" not in head, bench
        assert [row[head.index("min–max") - 1] for row in rows] == [value], bench

    tables = _numbers(numbers_report, "metadata.create", "&place=32r·8n")
    head, *rows = tables["metadata.create"]
    scale = head.index("scale")
    value_at = head.index("min–max") - 1
    assert [(row[scale], row[value_at]) for row in rows] == [
        ("32r·8n", "16,000 creates/s"),
        ("256r·64n", "96,000 creates/s"),
    ]
    per_node = value_at + 2
    assert head[per_node] == "per node"
    assert [row[per_node] for row in rows] == ["2,000 creates/s", "1,500 creates/s"]


@needs_node
def test_numbers_divides_read_throughput_by_nodes(numbers_report: Path) -> None:
    """Four ranks each read 8 × 64 MiB, or 2 GiB in all, in 1 s.
    The whole job reads 2,147,483,648 B/s, which displays as 2.15 GB/s.
    Over 2 nodes, 1 GiB/s is 1,073,741,824 B/s, which displays as 1.07 GB/s.
    """
    head, *rows = _numbers(numbers_report, "data.read")["data.read"]
    scale = head.index("scale")
    min_max = head.index("min–max")
    assert head[min_max + 1] == "per node"
    assert [(row[scale], row[min_max - 1], row[min_max + 1]) for row in rows] == [
        ("4r·2n", "2.15 GB/s", "1.07 GB/s"),
    ]


@needs_node
def test_numbers_leaves_victim_per_node_rate_blank(numbers_report: Path) -> None:
    """Two victim ranks create four files each in 1 s, giving 8 creates/s.
    They use one of the two job nodes, so its per-node cell reads `—`, the table's
    mark for no value.
    """
    tables = _numbers(numbers_report, "metadata.create")
    head, *rows = tables["metadata.create · create victim contended"]
    value_at = head.index("min–max") - 1
    assert [row[value_at] for row in rows] == ["8 creates/s"]
    per_node = value_at + 2
    assert head[per_node] == "per node"
    assert [row[per_node] for row in rows] == ["—"]
