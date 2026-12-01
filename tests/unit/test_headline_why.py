# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The report pages explain where the scoreboard and the answers read apart."""

import json
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from support import fake_dom
from support.catalog_fixtures import rec, repeats, report
from support.node import needs_node
from test_graphs_page import dom, drawn, text, walk

DCP_LOAD_WHY = (
    "Answers and side-by-side rows read the load throughput; the scoreboard ranks "
    "the max, the slowest load of any rank and event."
)
DCP_SAVE_WHY = (
    "Answers and side-by-side rows read the save throughput; the scoreboard ranks "
    "the p50, the median save. With two or more saves per rank, the p50 leaves out "
    "the first save when it is the slowest."
)
PUBLISH_WHY = (
    "Answers and side-by-side rows read the p50, the typical publish; the "
    "scoreboard ranks the p99, which at least 99% of publishes are at or below, "
    "since an evaluator waits for each publisher's receipt."
)


@pytest.fixture(scope="module")
def why_report(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The run has sharded loads and a save, conda installs and clones, file
    creates, and swarm publishes and reaps.
    """
    loads = [
        record
        for ranks in (2, 4)
        for record in repeats(
            3,
            "checkpoint.dcp_load",
            "load",
            ranks,
            ranks,
            1,
            nbytes=2**30,
            params={"device": "cpu", "target_bytes": 2**30},
        )
    ]
    save = rec(
        "checkpoint.dcp_save",
        "save",
        2,
        2,
        2,
        nbytes=2**29,
        params={"device": "cpu", "events": 2, "target_bytes": 2**28},
    )
    conda = []
    for record in repeats(
        3,
        "workflow.conda",
        "install",
        2,
        2,
        1,
        params={"pkgs_dir": "target", "spec": "/env-explicit.txt"},
    ):
        (install,) = record.phases
        clone = install.model_copy(
            update={"name": "clone", "started_at": record.finished_at}
        )
        conda.append(
            record.model_copy(
                update={
                    "phases": [install, clone],
                    "finished_at": record.finished_at + timedelta(seconds=1),
                }
            )
        )
    creates = repeats(
        3,
        "metadata.create",
        "create",
        2,
        2,
        500,
        params={"layout": "shared", "fsync_dir": False},
    )
    publishes = []
    for record in repeats(
        3, "swarm.publish", "publish", 4, 2, 50, params={"reap": True}
    ):
        (publish,) = record.phases
        reap = publish.model_copy(
            update={"name": "reap", "started_at": record.finished_at}
        )
        publishes.append(
            record.model_copy(
                update={
                    "phases": [publish, reap],
                    "finished_at": record.finished_at + timedelta(seconds=1),
                }
            )
        )
    return report(
        tmp_path_factory.mktemp("headline-why"),
        a=[*loads, save, *conda, *creates, *publishes],
    )


def _captions(nodes: Iterable[dict[str, Any]]) -> list[str]:
    return [text(n) for n in nodes if n["attrs"].get("class") == "caption"]


@needs_node
def test_overview_labels_explain_different_answer_metrics(why_report: Path) -> None:
    """The load label explains the max and throughput, and the save label its p50.
    The create label has no title."""
    page = (why_report / "explorer" / "graphs.html").read_text()
    labels = {
        text(n): n["attrs"]
        for n in walk(dom(page, "?place=2r·2n", "overview"))
        if n["tag"] == "span" and text(n).startswith(("checkpoint.", "metadata."))
    }
    assert "title" not in labels["metadata.create · creates/s ↑"]
    assert labels["checkpoint.dcp_save · latency p50 ↓"].get("title") == DCP_SAVE_WHY
    assert labels["checkpoint.dcp_load · latency max ↓"].get("title") == DCP_LOAD_WHY


@needs_node
def test_dossier_captions_explain_the_scoreboard_phase(why_report: Path) -> None:
    """The load and install cards explain the scoreboard. Clone and create omit it."""
    captions = {}
    for bench in ("checkpoint.dcp_load", "workflow.conda", "metadata.create"):
        nodes, _ = drawn(why_report, f"?view=bench&b={bench}", read_url=False)
        for card in (n for n in nodes if n["attrs"].get("class") == "dossier"):
            (title,) = [text(n) for n in walk(card) if n["tag"] == "h1"]
            captions[title] = _captions(walk(card))
    assert not any("scoreboard" in c for c in captions["workflow.conda · clone"])
    assert not any("scoreboard" in c for c in captions["metadata.create"])
    assert DCP_LOAD_WHY in captions["checkpoint.dcp_load"]
    assert any(
        "the scoreboard ranks the max" in c
        for c in captions["workflow.conda · install"]
    )


@needs_node
def test_board_tiles_explain_different_answer_metrics(why_report: Path) -> None:
    """The load tile carries the same explanation as its card. Create omits it."""
    search = "?view=board&place=2r·2n&pick=checkpoint.dcp_load,metadata.create"
    nodes, _ = drawn(why_report, search, read_url=False)
    captions = {}
    for tile in (n for n in nodes if n["attrs"].get("class") == "tile"):
        (title,) = [text(n) for n in walk(tile) if n["tag"] == "h3"]
        captions[title] = _captions(walk(tile))
    assert not any("scoreboard" in c for c in captions["metadata.create"])
    assert DCP_LOAD_WHY in captions["checkpoint.dcp_load"]


@needs_node
def test_run_note_places_load_why_between_op_and_held(why_report: Path) -> None:
    """The load explanation follows the op meaning and precedes any held values."""
    page = (why_report / "explorer" / "run.html").read_text()
    create = text(fake_dom.dom(page, "meaning", "?b=metadata.create&p=create"))
    query = "?b=checkpoint.dcp_load&p=load"
    load = text(fake_dom.dom(page, "meaning", query))
    held = text(fake_dom.dom(page, "meaning", f"{query}&x=ranks&f.nodes=2"))
    op = (
        "One op is one rank's load of its shards of one checkpoint. Every rank "
        "ends each op together, so op latency is a per-rank completion time."
    )
    assert create == "One op is one file create."
    assert (load, held) == (
        f"{op} {DCP_LOAD_WHY}",
        f"{op} {DCP_LOAD_WHY} Held: nodes 2.",
    )


@needs_node
def test_run_note_explains_install_and_omits_why_for_clone(why_report: Path) -> None:
    """Conda ranks installs by max latency. Only the install note explains that."""
    page = (why_report / "explorer" / "run.html").read_text()
    query = "?b=workflow.conda"
    clone = text(fake_dom.dom(page, "meaning", f"{query}&p=clone"))
    install = text(fake_dom.dom(page, "meaning", f"{query}&p=install"))
    assert clone and "scoreboard" not in clone
    assert "the scoreboard ranks the max" in install


@needs_node
def test_reap_views_omit_the_publish_why(why_report: Path) -> None:
    """The publish card and note give the publish why. The reap views omit it."""
    nodes, _ = drawn(why_report, "?view=bench&b=swarm.publish", read_url=False)
    captions = {}
    for card in (n for n in nodes if n["attrs"].get("class") == "dossier"):
        (title,) = [text(n) for n in walk(card) if n["tag"] == "h1"]
        captions[title] = _captions(walk(card))

    page = (why_report / "explorer" / "run.html").read_text()
    query = "?b=swarm.publish"
    publish = text(fake_dom.dom(page, "meaning", f"{query}&p=publish"))
    reap = text(fake_dom.dom(page, "meaning", f"{query}&p=reap"))
    op = "One op is one attempt's publish, read by an evaluator, or removal."
    assert PUBLISH_WHY in captions["swarm.publish"]
    assert publish == f"{op} {PUBLISH_WHY}"
    reap_captions = captions["swarm.publish · reap"]
    assert (any("scoreboard" in c for c in reap_captions), reap) == (False, op)


@needs_node
def test_run_view_has_why_only_for_explained_parts(why_report: Path) -> None:
    """The embedded load part has a why. Create and clone omit the field."""
    page = (why_report / "explorer" / "run.html").read_text()
    (run,) = json.loads(text(fake_dom.dom(page, "run-views")))["runs"]
    parts = {
        (benchmark["name"], part["id"]): part
        for benchmark in run["benchmarks"]
        for part in benchmark["parts"]
    }
    assert "why" not in parts["metadata.create", "create"]
    assert "why" not in parts["workflow.conda", "clone"]
    assert parts["checkpoint.dcp_load", "load"].get("why") == DCP_LOAD_WHY
