# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Tests of `tools/scale_check.py`, the per-rank work of each scenario's defaults at
the reference world of 32 nodes of 8 ranks."""

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import scale_check
from scale_check import (
    EXEMPT,
    NODES,
    OP_BYTES,
    OP_SAMPLES,
    RANKS_PER_NODE,
    ROOT,
    SCENARIO_FLOORS,
    UNIT_SHARE,
    Floor,
    Row,
    check,
    exemption,
    load_exemptions,
    run,
)

from prism_bench.cli import describe
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.scenarios.base import workload_for


def test_defaults_clear_the_floors_at_the_reference_world() -> None:
    """Every scenario's defaults clear their floors at 256 ranks, or the flag has a
    row in the exemption table, and every row there matches a flag."""
    exemptions = load_exemptions(EXEMPT)
    rows = run(sorted(REGISTRY), NODES, RANKS_PER_NODE, exemptions)
    flags = [
        (r.scenario, r.phase, r.quantity, r.value) for r in rows if r.verdict == "flag"
    ]
    assert flags == []
    used = {exemption(r, exemptions) for r in rows if r.verdict == "exempt"}
    assert used == set(exemptions), "an exemption that matches no flag is stale"
    exempt = {(r.scenario, r.phase, r.quantity) for r in rows if r.verdict == "exempt"}
    assert exempt == {
        ("agent.session", "startup", "ops_per_rank"),
        ("agent.tools", "startup", "ops_per_rank"),
    }
    assert all(len(reason.split()) >= 8 for reason in exemptions.values())
    assert {r.scenario for r in rows} == set(REGISTRY)


@pytest.mark.parametrize(
    ("nodes", "ranks_per_node", "params", "expected"),
    [
        # One consumer takes rank 255, the last of node 31, so the writers 248 to
        # 254 of that node have no consumer on another node.
        pytest.param(
            32,
            8,
            {"consumers": 1},
            Row(
                "swarm.eventlog",
                None,
                "world",
                256,
                None,
                None,
                "flag",
                "writer 248 has no consumer on another node; set consumers to 2 or "
                "more, so consumers sit on 2 nodes",
            ),
            id="one-consumer-32x8",
        ),
        # The default takes ranks 247 and 255, one on each of the last 2 nodes.
        pytest.param(
            32,
            8,
            {},
            Row("swarm.eventlog", None, "world", 256, None, None, "ok"),
            id="default-32x8",
        ),
        # With 1 rank per node the consumer shares its node with no writer.
        pytest.param(
            32,
            1,
            {"consumers": 1},
            Row("swarm.eventlog", None, "world", 32, None, None, "ok"),
            id="one-consumer-32x1",
        ),
        pytest.param(
            1,
            8,
            {},
            Row(
                "swarm.eventlog",
                None,
                "world",
                8,
                None,
                None,
                "flag",
                "placement=cross_node needs at least 2 nodes, the job has 1; set "
                "placement=same_node",
            ),
            id="default-1x8",
        ),
    ],
)
def test_world_row_flags_defaults_the_world_refuses(
    nodes: int, ranks_per_node: int, params: dict[str, Any], expected: Row
) -> None:
    """The first row of a scenario says whether its `world_error` takes the
    defaults on the world: swarm.eventlog with 1 consumer refuses 32 nodes of 8
    ranks and runs there on nodes of 1 rank, and its default runs on 32 nodes of
    8 ranks."""
    doc = describe("swarm.eventlog")
    doc = {**doc, "defaults": {**doc["defaults"], **params}}
    assert check("swarm.eventlog", doc, nodes, ranks_per_node)[0] == expected


ONE_NODE = (
    "placement=cross_node needs at least 2 nodes, the job has 1; set "
    "placement=same_node"
)
"""What `world_error` of swarm.eventlog's defaults says on 1 node of any ranks."""
ONE_CONSUMER = (
    "writer 248 has no consumer on another node; set consumers to 2 or more, so "
    "consumers sit on 2 nodes"
)
"""What `world_error` of swarm.eventlog with 1 consumer says on 32 nodes of 8."""
PLANTED = "A planted exemption of one refusal of swarm.eventlog, for this test."


@pytest.mark.parametrize(
    ("refusal", "nodes", "ranks_per_node", "verdict", "exemption"),
    [
        pytest.param(ONE_NODE, 1, 8, "exempt", PLANTED, id="its-refusal-1x8"),
        pytest.param(ONE_NODE, 1, 4, "exempt", PLANTED, id="same-words-1x4"),
        pytest.param(ONE_CONSUMER, 1, 8, "flag", None, id="another-refusal-1x8"),
    ],
)
def test_a_world_exemption_covers_only_its_refusal(
    tmp_path: Path,
    refusal: str,
    nodes: int,
    ranks_per_node: int,
    verdict: str,
    exemption: str | None,
) -> None:
    """An exemption of a `world` row names the refusal its reason explains, here a
    planted one of a refusal of swarm.eventlog. Where the defaults' row flags that
    refusal it is exempt and keeps `world_error`'s message as its reason beside the
    exemption's, and a flag of any other refusal stays a flag."""
    table = tmp_path / "exempt.json"
    planted = {
        "scenario": "swarm.eventlog",
        "phase": None,
        "quantity": "world",
        "refusal": refusal,
        "reason": PLANTED,
    }
    table.write_text(json.dumps([planted]))
    rows = run(["swarm.eventlog"], nodes, ranks_per_node, load_exemptions(table))
    world = nodes * ranks_per_node
    reason = ONE_NODE
    expected = Row("swarm.eventlog", None, "world", world, None, None, verdict, reason)
    assert rows[0] == dataclasses.replace(expected, exemption=exemption)


def test_a_world_exemption_stays_a_known_issue() -> None:
    """Defaults that the reference world refuses are a defect, so each exemption
    of a `world` flag cites docs/known-issues.md, which names the scenario and the
    exemption on one line, and the issue stays open there until the defaults run."""
    issues = (ROOT / "docs" / "known-issues.md").read_text().splitlines()
    world = [r for r in json.loads(EXEMPT.read_text()) if r["quantity"] == "world"]
    cited = {
        r["scenario"]: "docs/known-issues.md" in r["reason"]
        and any(f"`{r['scenario']}`" in x and "scale_exempt.json" in x for x in issues)
        for r in world
    }
    assert [scenario for scenario, ok in cited.items() if not ok] == []


@pytest.mark.parametrize("name", ["checkpoint.dcp_save", "checkpoint.dcp_load"])
def test_flags_the_per_job_dcp_shard(name: str) -> None:
    """The default `target_bytes` of 1 GiB per rank passes the check. With
    `target_bytes` marked `total`, 256 ranks get 4 MiB shards. The check flags them because the
    benchmark pages measure that size as bound by DCP planning."""
    doc = describe(name)
    scale = doc["workload"]["param_scale"]
    assert scale["target_bytes"] == "per_rank"
    old = {**doc, "workload": {**doc["workload"], "param_scale": {**scale}}}
    old["workload"]["param_scale"]["target_bytes"] = "total"
    rows = {r.quantity: r for r in check(name, old, NODES, RANKS_PER_NODE)}
    shard = rows["target_bytes"]
    floor = SCENARIO_FLOORS[name, "target_bytes"]
    assert (shard.value, shard.floor, shard.verdict) == (4 * 2**20, floor.value, "flag")
    assert shard.floor_source == floor.source
    assert rows["target_bytes_per_node"].value == 32 * 2**20
    one_rank = {r.quantity: r for r in check(name, old, 1, 1)}
    assert one_rank["target_bytes"].verdict == "ok"
    now = {r.quantity: r for r in check(name, doc, NODES, RANKS_PER_NODE)}
    assert (now["target_bytes"].value, now["target_bytes"].verdict) == (2**30, "ok")


@pytest.mark.parametrize(
    ("name", "measured"),
    [("checkpoint.dcp_save", 64 * 2**20), ("checkpoint.dcp_load", 4 * 2**20)],
)
def test_flags_a_dcp_shard_at_the_size_its_page_measures_as_planning(
    name: str, measured: int
) -> None:
    """A shard of the size that the page measures as mostly planning is flagged, so
    a default of that size per rank fails the check. One byte more clears it."""
    doc = describe(name)

    def verdict(shard: int) -> str:
        defaults = {**doc["defaults"], "target_bytes": shard}
        rows = check(name, {**doc, "defaults": defaults}, NODES, RANKS_PER_NODE)
        return next(r.verdict for r in rows if r.quantity == "target_bytes")

    assert SCENARIO_FLOORS[name, "target_bytes"].value == measured
    assert (verdict(measured), verdict(measured + 1)) == ("flag", "ok")


def test_an_exemption_covers_only_its_phase(tmp_path: Path) -> None:
    """agent.session's exemption names phase startup, so one op per rank in phase
    steady is still a flag. A null phase covers every phase."""
    doc = describe("agent.session")
    phases = [{**p, "iterations": 1} for p in doc["phases"]]
    rows = check("agent.session", {**doc, "phases": phases}, NODES, RANKS_PER_NODE)
    ops = {r.phase: r for r in rows if r.quantity == "ops_per_rank"}
    assert {p: r.verdict for p, r in ops.items()} == {
        "startup": "flag",
        "steady": "flag",
    }
    exemptions = load_exemptions(EXEMPT)
    assert exemption(ops["startup"], exemptions) == (
        "agent.session",
        "startup",
        "ops_per_rank",
        None,
    )
    assert exemption(ops["steady"], exemptions) is None
    every: dict[scale_check.Key, str] = {
        ("agent.session", None, "ops_per_rank", None): "every phase"
    }
    assert exemption(ops["steady"], every) == (
        "agent.session",
        None,
        "ops_per_rank",
        None,
    )


def test_an_unclaimed_scale_is_flagged_when_the_whole_default_fails() -> None:
    """With no claimed scale a rank does at most the whole default, so a default
    under the floor is a flag whether the ranks split it or each does it. A default
    over the floor stays no_claim, since a rank's share may be under it."""
    doc = describe("checkpoint.torch_save")
    assert doc["workload"]["param_scale"]["target_bytes"] is None

    def row(shard: int) -> Row:
        defaults = {**doc["defaults"], "target_bytes": shard}
        rows = check("checkpoint.torch_save", {**doc, "defaults": defaults}, 32, 8)
        return next(r for r in rows if r.quantity == "target_bytes")

    small = row(int(OP_BYTES.value) - 1)
    assert (small.value, small.floor, small.verdict) == (65535, 65536, "flag")
    big = row(2**30)
    assert (big.value, big.floor, big.verdict) == (2**30, 65536, "no_claim")


@pytest.mark.parametrize(
    "floor", [OP_SAMPLES, UNIT_SHARE, OP_BYTES, *SCENARIO_FLOORS.values()]
)
def test_floor_sources_cite_their_line(floor: Floor) -> None:
    """Each floor's `path:line` holds the text the floor rests on."""
    path, _, line = floor.source.rpartition(":")
    text = (ROOT / path).read_text().splitlines()[int(line) - 1]
    assert floor.needle in text


def test_cli_exits_1_on_an_unexempted_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without its exemption, agent.session's one startup op per rank fails the
    check, and with the default table the same run exits 0."""
    empty = tmp_path / "none.json"
    empty.write_text("[]")
    argv = ["--only", "agent.session", "--exempt", str(empty)]
    assert scale_check.main(argv) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["world"] == {"nodes": 32, "ranks_per_node": 8, "ranks": 256}
    assert (doc["ok"], doc["flags"]) == (False, 1)
    [flag] = [r for r in doc["rows"] if r["verdict"] == "flag"]
    assert (flag["phase"], flag["quantity"], flag["value"]) == (
        "startup",
        "ops_per_rank",
        1,
    )
    assert flag["floor_source"] == OP_SAMPLES.source
    assert scale_check.main(["--only", "agent.session"]) == 0
    capsys.readouterr()


def _describe(name: str, **params: Any) -> dict[str, Any]:
    """Return the `prism describe` document of `name` with `params` over its
    defaults, its phases and workload built as `describe` builds them."""
    scenario = load_scenario(name)()
    chosen = scenario.Params.model_validate(params)
    phases = scenario.phases(chosen)
    return {
        **describe(name),
        "defaults": chosen.model_dump(mode="json"),
        "phases": [
            {**dataclasses.asdict(p), "kind": p.kind.value, "cache": p.cache.value}
            for p in phases
        ],
        "workload": workload_for(scenario, chosen, phases).model_dump(),
    }


def _ops(rows: list[Row], phase: str) -> list[tuple[str, float | None, str]]:
    return [
        (r.quantity, r.value, r.verdict)
        for r in rows
        if r.phase == phase and r.quantity.startswith("ops_per_")
    ]


def test_cli_makes_no_op_claim_for_a_rank0_save(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Under the default `writer=rank0` only rank 0 saves, so the CLI claims no op
    count for phase `save` where it claimed 5 per rank and 40 per node."""
    assert scale_check.main(["--only", "checkpoint.torch_save"]) == 0
    rows = json.loads(capsys.readouterr().out)["rows"]
    save = [
        (r["quantity"], r["value"], r["verdict"]) for r in rows if r["phase"] == "save"
    ]
    assert save == [
        ("ops_per_rank", None, "no_claim"),
        ("ops_per_node", None, "no_claim"),
    ]


@pytest.mark.parametrize(
    ("writer", "expected"),
    [
        (
            "rank0",
            [("ops_per_rank", None, "no_claim"), ("ops_per_node", None, "no_claim")],
        ),
        ("all_ranks", [("ops_per_rank", 5, "ok"), ("ops_per_node", 40, "info")]),
    ],
)
def test_torch_save_ops_follow_the_writer(
    writer: str, expected: list[tuple[str, float | None, str]]
) -> None:
    """Every rank saves 5 checkpoints under `all_ranks`, 40 on a node of 8 ranks.
    Under `rank0`, node 0 saves 5 and every other node 0, which no one per-rank
    or per-node number states, so the check makes no claim."""
    doc = _describe("checkpoint.torch_save", writer=writer)
    assert _ops(check("checkpoint.torch_save", doc, 32, 8), "save") == expected


def test_role_phases_make_no_op_claim_at_the_reference_world() -> None:
    """Every phase of the defaults whose ranks do not all run `iterations` ops,
    by role (writers, readers, initiators, winners, evaluators) or by what a rank
    finds (fio's requests), has null ops rows. Every other phase keeps a number."""
    rows = run(sorted(REGISTRY), NODES, RANKS_PER_NODE, load_exemptions(EXEMPT))
    ops = [r for r in rows if r.phase is not None]
    unclaimed = {(r.scenario, r.phase) for r in ops if r.value is None}
    assert unclaimed == {
        ("checkpoint.torch_save", "save"),
        ("coord.claim", "claim"),
        ("coord.pingpong", "pingpong"),
        ("coord.replace", "replace"),
        ("coord.visibility", "visibility"),
        ("fio.job", "read-throughput"),
        ("fio.job", "write-throughput"),
        ("swarm.board", "race"),
        ("swarm.board", "visibility"),
        ("swarm.checkout", "commit"),
        ("swarm.checkout", "fork"),
        ("swarm.checkout", "read"),
        ("swarm.checkout", "remove"),
        ("swarm.eventlog", "append"),
        ("swarm.publish", "evaluate"),
        ("swarm.publish", "publish"),
    }
    assert all(r.verdict == "no_claim" for r in ops if r.value is None)


@pytest.mark.parametrize(
    ("name", "phase", "expected"),
    [
        (
            "coord.replace",
            "replace",
            [("ops_per_rank", None, "no_claim"), ("ops_per_node", None, "no_claim")],
        ),
        (
            "swarm.board",
            "race",
            [("ops_per_rank", None, "no_claim"), ("ops_per_node", None, "no_claim")],
        ),
        (
            "coord.append",
            "append",
            [("ops_per_rank", 1000, "ok"), ("ops_per_node", 8000, "info")],
        ),
        (
            "checkpoint.torch_load",
            "load",
            [("ops_per_rank", 5, "ok"), ("ops_per_node", 40, "info")],
        ),
        (
            "data.write",
            "write-67108864",
            [("ops_per_rank", 4, "no_claim"), ("ops_per_node", 32, "no_claim")],
        ),
    ],
)
def test_ops_claims_by_phase_shape(
    name: str, phase: str, expected: list[tuple[str, float | None, str]]
) -> None:
    """A reader phase that reads until the writer's last version claims no op
    count from the writer's 200 replaces or 20 flushes. A fixed phase on every
    rank keeps its count, and a stonewalled one keeps its cap as `no_claim`."""
    assert _ops(check(name, describe(name), 32, 8), phase) == expected


@pytest.mark.parametrize(("cap", "verdict"), [(1, "flag"), (2, "no_claim")])
def test_a_stonewall_cap_below_two_ops_is_still_a_flag(cap: int, verdict: str) -> None:
    """A stonewalled phase whose cap gives no rank 2 ops has no per-rank median
    whatever the stonewall does, so the floor still flags it. A cap of 2 clears."""
    doc = describe("data.write")
    phases = [{**p, "iterations": cap} for p in doc["phases"]]
    rows = check("data.write", {**doc, "phases": phases}, 32, 8)
    assert _ops(rows, "write-67108864")[0] == ("ops_per_rank", cap, verdict)


def test_a_dataset_walk_claims_no_ops() -> None:
    """The `list` phase of `data.read` stats every entry it finds, so its
    `iterations`, the largest int, is no rank's op count, with or without a
    stonewall."""
    for duration_s in (None, 60):
        doc = _describe("data.read", list=True, duration_s=duration_s)
        assert _ops(check("data.read", doc, 32, 8), "list") == [
            ("ops_per_rank", None, "no_claim"),
            ("ops_per_node", None, "no_claim"),
        ]


@pytest.mark.parametrize(
    ("params", "ops"),
    [
        # Cold buffered reads read each file once, so a rank's 4 files of each size
        # are a cap the stonewall may cut short.
        ({}, [("ops_per_rank", 4, "no_claim"), ("ops_per_node", 32, "no_claim")]),
        # A rank reads its files again up to 1,000,000 ops.
        (
            {"cache": "as-is"},
            [
                ("ops_per_rank", 1_000_000, "no_claim"),
                ("ops_per_node", 8_000_000, "no_claim"),
            ],
        ),
        # Without a stonewall a rank reads its 4 files once.
        (
            {"cache": "as-is", "duration_s": None},
            [("ops_per_rank", 4, "ok"), ("ops_per_node", 32, "info")],
        ),
        # Every rank reads all 256 ranks' files, a count that grows with the world.
        (
            {"assign": "all", "duration_s": None},
            [("ops_per_rank", None, "no_claim"), ("ops_per_node", None, "no_claim")],
        ),
    ],
    ids=["default-cold", "as-is-rereads", "as-is-one-pass", "assign-all"],
)
def test_data_read_claims_the_reads_a_rank_makes(
    params: dict[str, Any], ops: list[tuple[str, float | None, str]]
) -> None:
    doc = _describe("data.read", **params)
    assert _ops(check("data.read", doc, 32, 8), "read-67108864") == ops


@pytest.mark.parametrize(
    ("name", "param", "expected"),
    [
        (
            "swarm.board",
            "flushes",
            [("flushes", 20, "info"), ("flushes_per_node", None, "no_claim")],
        ),
        (
            "coord.pingpong",
            "rounds",
            [("rounds", 200, "info"), ("rounds_per_node", None, "no_claim")],
        ),
        ("coord.replace", "files", [("files", 1, "no_claim")]),
        (
            "coord.append",
            "records_per_rank",
            [
                ("records_per_rank", 1000, "info"),
                ("records_per_rank_per_node", 8000, "info"),
            ],
        ),
    ],
)
def test_role_scenarios_claim_no_node_sum_or_world_split(
    name: str, param: str, expected: list[tuple[str, float | None, str]]
) -> None:
    """Only `swarm.board`'s one writer flushes and only `coord.pingpong`'s
    initiators run rounds, so neither sums a param over a node's 8 ranks. The 1
    file of `coord.replace` splits over its 1 writer, not over 256 ranks. A
    scenario whose ranks all run the work keeps both rows."""
    rows = check(name, describe(name), 32, 8)
    got = [
        (r.quantity, r.value, r.verdict)
        for r in rows
        if r.phase is None and r.quantity in (param, f"{param}_per_node")
    ]
    assert got == expected
