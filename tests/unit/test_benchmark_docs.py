# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every registered benchmark ships one page with the seven headings in order, whose
"Run it" runs that benchmark, whose row in the benchmark index names a record metric to
read first, and which a row of the README links. `prism describe --doc` prints the page,
exits 2 for an unknown name, or exits 4 and names the page if it is missing or the read
fails. The dashboards page names `fio.job` as the benchmark
without rate percentiles. Each DCP page names the per-op planning cost, the dcp_save
page gives `logical_bytes` as the state dict size times `events`, and the checkpoint
pages that quote a setup speed quote the same one. Every workflow page states when p90
and p99 exist, and a page that names a main number names p50. The pages that say the
answer and the side-by-side row lead with the p50 are those of the `HEADLINES` latency
entries. The `workflow.python_import` page and explainer tie no number to bytecode
compiles. The docs state the causes and limits that their numbers and exit codes follow,
and the memory envelope names what grows with the work. REVIEW.md I4 and the pages name
the lockstep rounds and the `fsync_dir` sync as work between ops, and the data pages
name an out-of-work tail as a cause of a low steady rate. The known issues and the docs
index name as lacking two-client evidence every property but `no_estale`,
since no gate record holds a check made on more than one node, and the POSIX
coverage says that no record in the tree checks a property between two clients.
The repo map's row of the local gate records gives their rank count, node count,
and filesystems. Every place that names `agent.session`'s steady step
calls it a closed-loop synthetic step, and no file that git tracks, but
docs/benchmarks/README.md, calls the benchmark page another name in a form that
SCENARIO_PAGE matches. The CHANGELOG names the version moves of its
storage-error items, and the pages of `coord.lock`, `coord.replace`, and
`swarm.checkout` count the ops a storage error ended."""

import errno
import json
import os
import re
import shutil
import subprocess
from importlib import resources
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml
from gen_docs import class_doc, page_sections

from prism_bench import cli
from prism_bench.dashboard.catalog import CATALOG
from prism_bench.dashboard.common import HEADLINES
from prism_bench.dashboard.glossary import GLOSSARY
from prism_bench.record import Property, RunRecord
from prism_bench.scenarios import REGISTRY, load_scenario
from prism_bench.summary import build_summary

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "docs" / "README.md"
FIO = ROOT / "tests" / "fixtures" / "records" / "fio-mixed.json"
PAGES = "src/prism_bench/scenarios/docs"


def test_one_page_per_benchmark() -> None:
    docs = resources.files("prism_bench.scenarios") / "docs"
    assert {page.name.removesuffix(".md") for page in docs.iterdir()} == set(REGISTRY)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_page_shape(name: str) -> None:
    sections = page_sections(name, cli.benchmark_page(name))
    assert f"prism run {name} " in sections["Run it"]
    assert set(re.findall(r"`([^`]+)`", sections["What it tests"])) <= {name}


def test_index_names_metric_to_read_first() -> None:
    # The last cell is the first sentence of the page's first "Reading the results"
    # item, which AGENTS.md step 10 says must name the metric to read first.
    rows = re.findall(
        r"^\| \[([\w.]+)\]\(\.\./src/prism_bench/scenarios/docs/.*\| (.*) \|$",
        INDEX.read_text(),
        re.MULTILINE,
    )
    assert sorted(name for name, _ in rows) == sorted(REGISTRY)
    metric = re.compile(r"`(phases\[\]\.\w|semantics\[\])")
    assert [name for name, cell in rows if not metric.search(cell)] == [], (
        "the first sentence of the first Reading the results item must name a "
        "record field in backticks as `phases[].<field>` or `semantics[]`, as "
        "How to add a scenario in AGENTS.md says"
    )


def test_readme_lists_every_benchmark() -> None:
    linked = re.findall(
        r"^\| \[([\w.]+)\]\(src/prism_bench/scenarios/docs/\1\.md\) \|",
        (ROOT / "README.md").read_text(),
        re.MULTILINE,
    )
    assert sorted(linked) == sorted(REGISTRY)


def test_readme_names_the_benchmark_without_rate_percentiles() -> None:
    # Rate percentiles rank a phase's 100 ms intervals, and fio times a fio.job
    # phase itself, so the phase has a latency p50 but no rate p50 to quote.
    row = build_summary([RunRecord.model_validate_json(FIO.read_text())]).phases[0]
    assert (row.direction, row.latency_p50_ns) == ("all", 768_000)
    assert (row.rate_per_interval_p50, row.ops_per_interval_p50) == (None, None)
    intro = (ROOT / "README.md").read_text().split("\n## ", 1)[0]
    assert "every rate" not in intro
    text = (ROOT / "docs/dashboards.md").read_text()
    assert any(
        "`fio.job` phase" in s and "no rate percentiles" in s for s in text.split(". ")
    )


# The floors of nearest-rank p90 and p99, the `p90_ns` and `p99_ns` entries of
# docs/metrics.md, at the default 5 events per rank.
FLOORS = (
    r"p90 needs at least 10 ops in the phase and p99 at least 100, counting the ops"
    r" of all ranks.* `p90_ns` is null at 1 rank and `p99_ns` is null below 20 ranks"
)
MAIN_P50 = r"(?m)^(?!.*p99_ns).*`phases\[\]\.latency\.p50_ns`.*This is the main number"


@pytest.mark.parametrize(
    ("name", "claims"),
    [
        ("workflow.conda", [FLOORS]),
        ("workflow.copy_tree", [FLOORS]),
        ("workflow.git_clone", [FLOORS]),
        (
            "workflow.python_import",
            [
                FLOORS,
                MAIN_P50,
                r"The record does not mark which ops compiled, so p50, p90, p99",
            ],
        ),
        ("workflow.tar", [FLOORS, MAIN_P50]),
        ("workflow.untar", [FLOORS, MAIN_P50, r"about 45 µs per member on tmpfs"]),
    ],
)
def test_workflow_page_claims(name: str, claims: list[str]) -> None:
    page = cli.benchmark_page(name)
    assert [claim for claim in claims if not re.search(claim, page)] == []


def test_python_import_ties_no_number_to_compiles() -> None:
    # Ranks share one bytecode prefix, so a rank's first op may find another rank's
    # bytecode, and the record marks no op as a compile.
    explainer = ROOT / "docs/benchmarks/figure/workflow.python_import/explain.json"
    text = cli.benchmark_page("workflow.python_import") + explainer.read_text()
    tied = r"compile ops?\b|compiling op|\(compile\)|shows the compile|steady start"
    assert re.findall(tied, text) == []


def test_pages_that_lead_with_p50_have_a_headline() -> None:
    lead = re.compile(r"side-by-side row of `prism report` lead with (this|the) p50")
    pages = {name for name in REGISTRY if lead.search(cli.benchmark_page(name))}
    led = {name for (name, _), m in HEADLINES.items() if m == "latency_p50_ns"}
    assert pages == led


@pytest.mark.parametrize(
    "name", ["checkpoint.dcp_save", "checkpoint.dcp_load", "checkpoint.dcp_load_full"]
)
def test_dcp_pages_name_the_planning_cost(name: str) -> None:
    reading = page_sections(name, cli.benchmark_page(name))["Reading the results"]
    assert "`create_local_plan`" in reading


def test_dcp_save_logical_bytes_is_the_state_dict_times_events() -> None:
    name = "checkpoint.dcp_save"
    reading = page_sections(name, cli.benchmark_page(name))["Reading the results"]
    assert "the state dict size times `events`" in reading
    assert "times the ops" not in reading


def test_checkpoint_pages_give_one_setup_speed() -> None:
    names = ["checkpoint.torch_save", "checkpoint.torch_load", "checkpoint.dcp_save"]
    speeds = {
        name: re.findall(
            r"1 GiB (?:of tensors )?per ([\d.]+) s", cli.benchmark_page(name)
        )
        for name in names
    }
    assert speeds == {name: ["4.4"] for name in names}


@pytest.mark.parametrize(
    ("name", "sentences"),
    [
        pytest.param(
            "checkpoint.torch_load",
            [
                (
                    "Verify first reads the file of each load again, untimed, on the "
                    "rank that saved it, and compares its digest as after a failed "
                    "load."
                ),
                "A file whose bytes changed fails the run even when its load returned.",
                (
                    "The phase judges the decoded state of each load but the last "
                    "right after its op."
                ),
            ],
            id="torch_load",
        ),
        pytest.param(
            "checkpoint.dcp_load",
            [
                (
                    "Verify first reads again, untimed, each file that the rank saved "
                    "for each load, and compares its digest as after a failed load."
                ),
                "A changed file fails the run even when every load returned.",
                "Each rank judges its decoded shards right after each op except the last.",
            ],
            id="dcp_load",
        ),
        pytest.param(
            "checkpoint.dcp_load_full",
            [
                (
                    "Each saving rank first reads again in verify, untimed, the files "
                    "it saved for every load, as in `checkpoint.dcp_load`."
                ),
                (
                    "After each op but the last, every rank immediately judges the "
                    "whole state dict it loaded."
                ),
            ],
            id="dcp_load_full",
        ),
    ],
)
def test_load_pages_say_verify_reads_every_saved_file_again(
    name: str, sentences: list[str]
) -> None:
    """Each checkpoint load's page says that verify reads every saved file of every
    load again before its state-dict judgments, as
    tests/unit/test_checkpoint.py::test_load_verify_judges_the_saved_file_of_every_load
    shows, and that each load except the last is judged right after its op."""
    does = page_sections(name, cli.benchmark_page(name))["What it does"]
    for sentence in sentences:
        assert sentence in does


@pytest.mark.parametrize(
    ("name", "condition"),
    [
        pytest.param(
            "checkpoint.torch_load",
            "which rank 0 reads in verify after its loads and the files it saved pass",
            id="torch_load",
        ),
        pytest.param(
            "checkpoint.dcp_load",
            "which rank 0 reads in verify after the loads it checks and the files it saved pass",
            id="dcp_load",
        ),
        pytest.param(
            "checkpoint.dcp_load_full",
            "which rank 0 reads in verify after the loads it checks and the files it saved pass",
            id="dcp_load_full",
        ),
    ],
)
def test_load_pages_bound_distinct_bytes_after_the_saved_files_pass(
    name: str, condition: str
) -> None:
    """Each checkpoint load's page records the distinct-data bound only after rank 0's
    loads and the files it saved pass, as the cases of
    tests/unit/test_checkpoint.py::test_load_verify_judges_the_saved_file_of_every_load
    and test_a_load_verify_read_that_fails_is_a_storage_error show."""
    reading = page_sections(name, cli.benchmark_page(name))["Reading the results"]
    assert condition in reading


def test_docs_name_the_properties_without_two_client_evidence() -> None:
    """Each claim of missing two-client evidence names every property but
    `no_estale`, since no record under tests/fixtures or tests/golden holds a
    check made on more than one node, and the `nfs` class does not promise
    `no_estale`."""
    docs = [
        json.loads(path.read_text())
        for top in ("tests/fixtures", "tests/golden")
        for path in sorted((ROOT / top).rglob("*.json"))
    ]
    records = [
        d for d in docs if isinstance(d, dict) and {"semantics", "ranks"} <= d.keys()
    ]
    checked = [r for r in records if r["semantics"]]
    assert sorted(r["scenario"] for r in checked if r["ranks"]["num_nodes"] > 1) == []
    assert sorted(r["scenario"] for r in checked if r["ranks"]["num_nodes"] == 1) == [
        "coord.append",
        "coord.lock",
        "coord.lock",
        "swarm.publish",
        "swarm.publish",
    ]
    unchecked = sorted(set(get_args(Property)) - {"no_estale"})
    claims = [
        re.search(r"onsistency between two clients for ([^.]*?)(?:\.|, as)", text)
        for text in ((ROOT / "docs/known-issues.md").read_text(), INDEX.read_text())
    ]
    named = [sorted(re.findall(r"`(\w+)`", c.group(1))) if c else [] for c in claims]
    assert named == [unchecked, unchecked]


def test_repo_map_states_the_local_gate_records() -> None:
    """The repo map's row of the local gate records gives the 4 ranks on one
    node and the btrfs and sshfs mounts that they ran on."""
    records = [
        json.loads(path.read_text())
        for path in (ROOT / "tests/fixtures/gate-records/local").glob("*.json")
    ]
    ranks = {(r["ranks"]["world_size"], r["ranks"]["num_nodes"]) for r in records}
    assert ranks == {(4, 1)}
    assert sorted({r["target"]["fs_type"] for r in records}) == ["btrfs", "fuse.sshfs"]
    assert (
        "Records of one gate run of 4 ranks on the development host's "
        "btrfs and sshfs mounts" in (ROOT / "AGENTS.md").read_text()
    )


@pytest.mark.parametrize(
    "scope",
    [
        "cover only the `local` class",
        "comes from a check between two clients of a shared mount",
        "no property has a cluster result",
    ],
)
def test_coverage_states_the_scope_of_its_checks(scope: str) -> None:
    """The POSIX coverage states which checks the repository's records hold."""
    assert scope in _part("posix-semantics.md", "## Coverage")


@pytest.mark.parametrize(
    ("path", "literal"),
    [
        ("docs/dashboards.md", "or wider in a phase longer than 102.4 s"),
        (f"{PAGES}/fio.job.md", "a rank's start is known only to over 10 ms"),
        (f"{PAGES}/fio.job.md", "does not remove the rates"),
        (f"{PAGES}/fio.job.md", "exit 3 and `direct_io_unsupported`"),
        (f"{PAGES}/fio.job.md", "plus 305 s"),
        (f"{PAGES}/fio.job.md", "`slat_ns`"),
        ("docs/metrics.md", "`iodepth - 1` per job clone"),
        ("docs/metrics.md", "measured nothing"),
        ("docs/metrics.md", "1,000 empty files"),
        (
            "docs/benchmarks/checkpoint.dcp_save.md",
            (
                "Every writer, every rank by default, creates its shard file in the "
                "same directory per event, which stresses directory metadata at high "
                "rank counts (inferred)."
            ),
        ),
        (f"{PAGES}/data.write.md", "`ulimit -Hn`"),
        (f"{PAGES}/data.write.md", "µs per 4 KiB file"),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Each rank then waits at most `PRISM_RDZV_TIMEOUT_S` for the group "
                "to start."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Setup then takes the probe of the save's collectives that "
                "[checkpoint.dcp_load](checkpoint.dcp_load.md) describes, within "
                "`PRISM_RDZV_TIMEOUT_S`, over the writers' group when the writers "
                "are fewer than the ranks, and otherwise over the group of all ranks, "
                "so no timed save holds the group's first collectives."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Under `writers=all`, each rank then also waits at most "
                "`PRISM_RDZV_TIMEOUT_S` for the device mesh over the group of all "
                "ranks to start."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "To count its bytes, each writer then stats its own files, which the "
                "checkpoint metadata that `dcp.save` returns names, and rank 0 also "
                "stats `.metadata`, so no op lists the checkpoint directory."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "With 2 or more events, the p50 leaves out the first save when it is "
                "the slowest."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "`checkpoint.dcp_save` measures how long it takes to save a checkpoint "
                "that is split across its writers, every rank by default, with every "
                "writer writing its part at once."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "`target_bytes` (default 1 GiB) is each rank's share of the state "
                "dict's tensor bytes, and under `writers=all` the size of each rank's "
                "shard."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "The seeded state dict holds `target_bytes` times the rank count of "
                "tensors of `dtype` (default `bfloat16`), each sharded along its first "
                "dimension over the writers."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Every writer builds only its own shard of each tensor, so under "
                "`writers=all` each rank holds about `target_bytes` at any rank count."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "To save a model of M bytes on N ranks, set `target_bytes` to M / N "
                "under any `writers`."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "When the writers are fewer than the ranks, they save through a "
                "torch.distributed group of their own, which setup starts and runs "
                "once, untimed."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Each writer loads its own shards and the `.metadata` alone, with no "
                "torch collective, so a mismatch that a writer finds fails the run "
                "with exit 4 even when another rank is lost during verify."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            "A rank that writes nothing holds no shard and loads nothing.",
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "`phases[].throughput_bps` uses the bytes on disk of every writer's "
                "files."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "`logical_bytes` sums each writer's shard bytes times its saves, which "
                "is the state dict size times `events`, where the state dict holds "
                "`target_bytes` times the rank count."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "`phases[].ops_per_s` is ops per second, where each rank's op is its "
                "part in one save: its own save on a writer, and its wait for the "
                "writers on a rank that writes nothing."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Every writer's op includes DCP's CPU planning, `create_local_plan`, "
                "which on torch 2.15 is mostly `torch.arange` in the shard offsets of "
                "each DTensor."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Under `writers=all`, `target_bytes` sets each rank's shard, so adding "
                "ranks does not shrink the shard toward the sizes where planning "
                "dominates."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Under `writers=all`, a bad result is a save time that grows as you "
                "add ranks at the same `target_bytes`, the same shard per rank."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "To compare writer layouts, keep `target_bytes` and the ranks fixed, "
                "so every layout saves the same tensor bytes, "
                "`phases[].logical_bytes`, and vary `writers` and `writer_placement`."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "The phase's `bytes` are each layout's files on disk, which hold DCP's "
                "serialization overhead for that layout's split of each tensor, so "
                "they can differ between layouts, and `phases[].throughput_bps` is "
                "each layout's rate over its own bytes on disk."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Every rank's op ends with the writers', so `phases[].latency.p50_ns` "
                "is the checkpoint's end-to-end save time under each layout."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Under `writers` other than `all`, the record makes no scale claim "
                "for `target_bytes`, since a writer's bytes depend on the writer count."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "To compare writer layouts for the same 16 GiB checkpoint, rerun the "
                "same line with `--set writers=1` and `--set writers=4`, and, across "
                "nodes, with `--set writers=per_node` and a count of writers with "
                "`--set writer_placement=packed` and then `spread`."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Each writer holds its shard on its device during setup, its GPU "
                "here, 2 GiB under `writers=all`, and the state dict over the writer "
                "count under other `writers`, so 16 GiB on rank 0's GPU under "
                "`writers=1`."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Verify then holds a zeroed copy of the shard beside it on the same "
                "device while it loads each checkpoint."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_save.md",
            (
                "Each writer builds and hashes its shard at about 1 GiB per 4.4 s on "
                "one core (measured with torch 2.15.0: 2.9 s to build, 1.4 s to hash), "
                "so under `writers=all` the ranks finish setup at about the same time."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_load.md",
            (
                "A checkpoint that `checkpoint.dcp_save` kept under `writers` other "
                "than `all` holds the shards of its writers alone."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_load.md",
            (
                "When that save's `target_bytes` times its rank count divides evenly "
                "by its writer count, load it on as many ranks as that save had "
                "writers, with `target_bytes` set to the quotient, the size of each "
                "writer's shard."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_load.md",
            (
                "Otherwise, load it whole with `checkpoint.dcp_load_full`, which "
                "loads it in either case, at that save's `target_bytes` times its "
                "rank count."
            ),
        ),
        (
            f"{PAGES}/checkpoint.dcp_load.md",
            (
                "As in `checkpoint.dcp_save` under `writers=all`, every rank builds "
                "only its shard on its device during setup, its GPU here, never the "
                "whole state dict."
            ),
        ),
        (
            "docs/metrics.md",
            (
                "Under `writers` other than `all`, rank r's files are "
                "`__<i>_*.distcp`, where i is its position among the writers, its "
                "shard holds about the state dict's bytes over the writer count, and a "
                "rank that writes nothing reports 0 bytes and 0 logical bytes for ops "
                "that last the writers' save, so the phase's logical bytes stay the "
                "state dict's bytes under every layout, while its bytes are each "
                "layout's files on disk, which hold DCP's serialization overhead for "
                "that layout's split of each tensor and so can differ between layouts."
            ),
        ),
        (
            "docs/metrics.md",
            (
                "A `checkpoint.dcp_save` op's bytes are the summed sizes of the files "
                "rank r wrote, the `__<r>_*.distcp` files that the checkpoint metadata "
                "returned by `dcp.save` names and on rank 0 `.metadata`, from "
                "`os.stat` inside the op span after `dcp.save` returns, so the phase's "
                "bytes are the checkpoint's on-disk bytes."
            ),
        ),
        (
            "docs/dashboards.md",
            (
                "A counts line gives nodes, ranks, slow nodes, the ranks and the nodes "
                "that did no op, in the part's words, when there are any, start "
                "spread, and the count of ranks that ran out of work when a stonewall "
                "was set."
            ),
        ),
        (
            "docs/dashboards.md",
            (
                "When the picked repeat has an idle rank, one that is not a working "
                "rank, a part that `IDLE_RANKS` in "
                "`src/prism_bench/dashboard/catalog.py` gives no reason adds a "
                "`Ranks that <words>` table after the rank table, where `<words>` is "
                "`won no tasks` for `coord.claim`, `completed no locked increment` "
                "for `coord.lock`, and `did no op` elsewhere."
            ),
        ),
        (
            "docs/dashboards.md",
            (
                "It gives the rank, node, and time of up to five idle ranks, by rank "
                "number, then `<N> more; csv/ranks.csv lists every rank` when more "
                "ranks are idle."
            ),
        ),
        (
            "docs/dashboards.md",
            (
                "On a B/s card of `checkpoint.dcp_save`, a rank whose ops moved no "
                "bytes is not a working rank either, so a rank that writes nothing "
                "under a writer layout counts with the ranks that wrote no bytes, and "
                "a node of such ranks with the nodes that wrote no bytes, not as a "
                "slow node "
                "(`test_dcp_save_stragglers_count_ranks_and_nodes_that_wrote_no_bytes` "
                "in `tests/unit/test_scale_stats.py`)."
            ),
        ),
        (
            "CHANGELOG.md",
            (
                "The stragglers card counts a rank that writes nothing and a node of "
                "such ranks as ranks and nodes that wrote no bytes, and leaves such "
                "a node out of its slowest nodes table and its slow-node count."
            ),
        ),
        (
            "CHANGELOG.md",
            (
                "Its counts line names the nodes with no working rank in the words "
                "of their part's idle ranks, so `coord.claim` counts nodes that won "
                "no tasks and `coord.lock` nodes that completed no locked increment, "
                "where both counted nodes that did no op."
            ),
        ),
        (
            f"{PAGES}/metadata.rename.md",
            (
                "When `os.rename` raises an `OSError`, `shutil.move` copies the file "
                "to the new name and unlinks the old one."
            ),
        ),
        (
            f"{PAGES}/metadata.rename.md",
            "When the copy and the unlink succeed, the op raises nothing.",
        ),
        (
            f"{PAGES}/metadata.rename.md",
            "So under `api=fsspec`, setup stats each file for its device and inode.",
        ),
        (
            f"{PAGES}/metadata.rename.md",
            (
                "After verify reads the size of a renamed file, it stats the file "
                "again for its device and inode."
            ),
        ),
        (
            f"{PAGES}/metadata.rename.md",
            (
                "When the device or inode differs from what setup recorded, verify "
                "fails the run with exit 4 and `io_error`, as `rename of <src> to "
                "<dst> fell back to copy and unlink: <src> was device <d0> inode <i0> "
                "and <dst> is device <d1> inode <i1>`, unless a mismatch leads."
            ),
        ),
        (
            f"{PAGES}/metadata.rename.md",
            (
                "A failed stat in setup fails the run with exit 4 and `io_error`, as "
                "`stat of <path> raised EIO`."
            ),
        ),
        (
            f"{PAGES}/metadata.rename.md",
            (
                "A failed second stat in verify counts as one of the verify faults "
                "that the next item describes, and the file still counts as checked."
            ),
        ),
        (
            f"{PAGES}/metadata.rename.md",
            (
                "The check assumes that the target keeps a file's device and inode "
                "across a rename, as a POSIX rename does."
            ),
        ),
        (
            "docs/benchmarks/figure/metadata.rename/explain.json",
            (
                "Under `api=fsspec` each rank then stats each of its files and keeps "
                "the file's `st_dev` and `st_ino`, and a stat that fails ends the run "
                "with `io_error` (exit 4)."
            ),
        ),
        (
            "docs/benchmarks/figure/metadata.rename/explain.json",
            (
                "Under `api=fsspec`, verify then stats again each renamed file whose "
                "size it read and compares its `st_dev` and `st_ino` with setup's."
            ),
        ),
        (
            "docs/benchmarks/figure/metadata.rename/explain.json",
            "A difference means `shutil.move` copied the file after rename(2) failed.",
        ),
        (
            "docs/benchmarks/figure/metadata.rename/explain.json",
            (
                "Verify then fails the run with `io_error` (exit 4), naming both "
                "paths and both pairs, unless a mismatch leads."
            ),
        ),
        (
            "docs/benchmarks/figure/metadata.rename/explain.json",
            (
                "A failed second stat counts as a storage error "
                "but leaves the file checked."
            ),
        ),
    ],
)
def test_docs_state_the_limits_of_their_numbers(path: str, literal: str) -> None:
    """Each doc states a cause or limit that its numbers or exit codes follow: the
    interval widening, the fio start rule, the direct-IO refusal, the fio section limit,
    fio's submission count, the empty residency sample, the open-file guard, the
    verify cost, the fsspec rename fallback, and checkpoint writer layouts."""
    assert literal in (ROOT / path).read_text()


COST = "(`docs/metrics.md`, `ops_per_s`)"


def _part(doc: str, start: str) -> str:
    """Return section `start` of benchmark page `doc`, or for a file of docs/ the
    text from `start` to the next heading, or to the line end for a table row."""
    if not doc.endswith(".md"):
        return page_sections(doc, cli.benchmark_page(doc))[start]
    text = (ROOT / "docs" / doc).read_text()
    at = text.index(start)
    return text[at : text.find("\n" if start.startswith("|") else "\n#", at + 1)]


@pytest.mark.parametrize(
    ("doc", "start", "text", "present"),
    [
        *(
            pytest.param(name, "Reading the results", COST, True, id=f"cost-{name}")
            for name in (
                "metadata.create",
                "metadata.delete",
                "metadata.rename",
                "metadata.mkdir",
                "metadata.mkdir_tree",
                "data.write",
                "data.read",
            )
        ),
        pytest.param(
            "metrics.md",
            "### `ops_per_s`",
            "PRISM's own work for each op outside the op's span",
            True,
            id="cost-metrics",
        ),
        pytest.param(
            "design.md",
            "| Honest timing |",
            "PRISM's loop work for each op",
            True,
            id="cost-design",
        ),
        *(
            pytest.param(name, "What it does", walk, True, id=f"walk-{name}")
            for name, walk in (
                (
                    "metadata.list",
                    (
                        "lists the directories in its ranks' layouts and stats the "
                        "regular files there"
                    ),
                ),
                (
                    "metadata.stat",
                    (
                        "lists the directories of its ranks' layouts and stats their "
                        "regular files"
                    ),
                ),
                (
                    "metadata.delete",
                    (
                        "walks the layout directories of its ranks and stats the "
                        "files they hold"
                    ),
                ),
                (
                    "metadata.rename",
                    "lists its ranks' layout directories and stats the files in them",
                ),
            )
        ),
        pytest.param(
            "metadata.list",
            "What it does",
            "Client directory caches stay as they are",
            False,
            id="list-no-cache-claim",
        ),
        pytest.param(
            "metadata.list",
            "Reading the results",
            "one Python `os.DirEntry` per entry inside the op",
            True,
            id="list-entry-cost",
        ),
    ],
)
def test_docs_state_harness_costs(
    doc: str, start: str, text: str, present: bool
) -> None:
    """The pages and docs state PRISM's per-op cost in the window, the pre-phase
    walk of the node's layout directories, and the Python cost of a posix listing."""
    assert (text in _part(doc, start)) is present


def test_memory_envelope_names_what_grows_with_the_work() -> None:
    """The envelope names each per-op cost that the latency fold leaves to grow
    with the work."""
    memory = _part("metrics.md", "## The measured envelope")
    for cost in ("`Recorder`", "`_scan_record`", "each failed op", "`keep_raw`"):
        assert cost in memory


LOCKSTEP = "timing-protocol.md#lockstep-rounds-between-ops"
DIR_SYNC = "timing-protocol.md#syncing-the-directory-after-the-last-op"
ROUNDS = "`wall_ns`, `ops_per_s`, and `throughput_bps`{} include each round's"
SYNC_COUNTS = "The sync counts in `wall_ns` and `ops_per_s` but not in latency"


def _line(path: str, start: str) -> str:
    """Return the one line of file `path` under the repository root that starts with
    `start`."""
    [line] = [x for x in (ROOT / path).read_text().splitlines() if x.startswith(start)]
    return line


def test_publish_page_names_where_pointer_read_faults_count() -> None:
    """The swarm.publish page names the raw doc of `evaluate` and the `faults` of
    `close_to_open` as where a pointer read's storage error counts, as
    `test_publish_evaluate_current_read_fault_goes_to_close_to_open` finds."""
    line = _line(f"{PAGES}/swarm.publish.md", "  - A pointer read that meets")
    assert (
        "in the evaluator's raw doc of `evaluate` and in the `faults` of "
        "`close_to_open`, as any storage error of an `evaluate` read does."
    ) in line


@pytest.mark.parametrize(
    ("path", "start", "literal"),
    [
        ("REVIEW.md", "- **I4.**", "Five kinds of work may sit between two ops"),
        ("REVIEW.md", "- **I4.**", "The fourth is lockstep rounds."),
        ("REVIEW.md", "- **I4.**", "The fifth is the `fsync_dir` sync."),
        ("REVIEW.md", "- **I4.**", f"(docs/{LOCKSTEP})"),
        ("REVIEW.md", "- **I4.**", f"(docs/{DIR_SYNC})"),
        ("docs/timing-protocol.md", "A scenario that checks", "first of five kinds"),
        ("docs/timing-protocol.md", "A scenario that checks", "(#lockstep-rounds"),
        ("docs/timing-protocol.md", "A scenario that checks", "(#syncing-the-dir"),
        (f"{PAGES}/swarm.board.md", "- Phase `visibility`", ROUNDS.format("")),
        (f"{PAGES}/swarm.publish.md", "- `reap=true`", ROUNDS.format(" of `reap`")),
        (
            f"{PAGES}/swarm.eventlog.md",
            "- With `compact` at 2 or more",
            ROUNDS.format(" of `compact`"),
        ),
        *(
            (f"{PAGES}/{name}.md", "- `fsync_dir=true`", literal)
            for name in (
                "metadata.create",
                "metadata.delete",
                "metadata.rename",
                "metadata.mkdir",
                "metadata.mkdir_tree",
            )
            for literal in (SYNC_COUNTS, "it can end after `duration_s`")
        ),
    ],
)
def test_in_window_kinds_are_named(path: str, start: str, literal: str) -> None:
    """REVIEW.md I4 allows five kinds of work between ops and links the sections of
    the lockstep rounds and the `fsync_dir` sync, which docs/timing-protocol.md
    counts.
    The pages say that the rounds count in `wall_ns` and that the sync counts in
    `wall_ns` and can end after `duration_s`."""
    assert literal in _line(path, start)


@pytest.mark.parametrize("literal", ["`tools/xcheck/kit.py`", "(docs/crosscheck.md)"])
def test_b8_names_the_cross_check_kit(literal: str) -> None:
    """REVIEW.md B8 names the cross-check kit and links the page that explains it."""
    assert literal in _line("REVIEW.md", "- **B8.**")


@pytest.mark.parametrize("name", ["data.write", "data.read"])
def test_bad_result_names_the_out_of_work_tail(name: str) -> None:
    """The bad-result bullet of each data page names the ranks' durations as the
    check for an out-of-work tail before a low steady rate is blamed on a cache."""
    (bullet,) = [
        line
        for line in _part(name, "Reading the results").splitlines()
        if line.startswith("- A bad result is")
    ]
    assert "`per_rank[].duration_ns`" in bullet


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param("## Run it", "## Run", id="renamed"),
        pytest.param("## Why it matters", "## What it tests", id="repeated"),
        pytest.param("# selftest.sleep", "# selftest", id="title"),
        pytest.param("(fio.job.md)", "(fio.jb.md)", id="link"),
        pytest.param("One op is one sleep.", "One op is one nap.", id="op-unit"),
        pytest.param("One op is one sleep.\n", "", id="op-missing"),
    ],
)
def test_malformed_page(old: str, new: str) -> None:
    page = cli.benchmark_page("selftest.sleep").replace(old, new, 1)
    with pytest.raises(ValueError, match=r"^selftest\.sleep\.md (needs|links to)"):
        page_sections("selftest.sleep", page)


@pytest.mark.parametrize(
    ("added", "claim"),
    [
        pytest.param(" Phase race times one read per op.", "per op", id="per-op"),
        pytest.param(" One op is one nap.", "One op is", id="one-op-is"),
    ],
)
def test_class_doc_leaves_the_op_to_op_unit(
    monkeypatch: pytest.MonkeyPatch, added: str, claim: str
) -> None:
    """docs/scenarios.md prints the op from `op_unit` beside the class docstring, so
    `tools/gen_docs.py` refuses a docstring that states the op a second time, and
    takes one that says what an op does."""
    cls = load_scenario("selftest.sleep")
    first = class_doc("selftest.sleep").split("\n", 1)[0]
    monkeypatch.setattr(cls, "__doc__", f"{first}{added}")
    with pytest.raises(
        ValueError, match=rf"of selftest\.sleep states its op with '{claim}'"
    ):
        class_doc("selftest.sleep")
    monkeypatch.setattr(cls, "__doc__", f"{first} An op is one sleep call.")
    assert class_doc("selftest.sleep") == f"{first} An op is one sleep call."


def test_describe_doc(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["describe", "coord.claim", "--doc"]) == 0
    assert capsys.readouterr().out.startswith("# coord.claim\n\n## What it tests\n")
    assert cli.main(["describe", "coord.claim", "--doc", "--json"]) == 2
    assert cli.main(["describe", "nope", "--doc"]) == 2
    assert capsys.readouterr().err.startswith(
        "prism: error: unknown scenario 'nope', known: "
    )


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        pytest.param("missing", "No such file or directory", id="missing"),
        pytest.param(errno.EACCES, "Permission denied", id="eacces"),
        pytest.param(errno.EIO, "Input/output error", id="eio"),
        pytest.param(
            "utf8",
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
            id="utf8",
        ),
    ],
)
def test_describe_doc_page_read_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fault: str | int,
    reason: str,
) -> None:
    shutil.copytree(ROOT / PAGES, tmp_path / "docs")
    page = tmp_path / "docs" / "selftest.sleep.md"
    monkeypatch.setattr(resources, "files", lambda _: tmp_path)
    if fault == "missing":
        page.unlink()
    elif fault == "utf8":
        page.write_bytes(b"\xff\n")
    elif isinstance(fault, int):
        opening = Path.open

        def open_page(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if path == page and "r" in mode:
                raise OSError(fault, os.strerror(fault), str(path))
            return opening(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_page)

    code = cli.main(["describe", "selftest.sleep", "--doc"])
    out, err = capsys.readouterr()
    assert code == 4
    assert out == ""
    assert err == f"prism: error: cannot read {page}: {reason}\n"


def test_describe_doc_healthy_page(capsys: pytest.CaptureFixture[str]) -> None:
    page = ROOT / PAGES / "selftest.sleep.md"
    code = cli.main(["describe", "selftest.sleep", "--doc"])
    out, err = capsys.readouterr()
    assert code == 0
    assert out == page.read_text(encoding="utf-8")
    assert err == ""


def test_agent_step_is_named(capsys: pytest.CaptureFixture[str]) -> None:
    """The list summary, the page, the graphs page question, the glossary, and the
    agents-per-node plan call the step a closed-loop synthetic step, so a count of
    agents per node never reads as a count of real agents."""
    assert cli.main(["list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)["scenarios"]
    summary = next(s["summary"] for s in listed if s["name"] == "agent.session")
    assert summary == (
        "Start a workspace per agent, then run closed-loop synthetic steps in each."
    )
    assert "closed-loop synthetic step" in _part("agent.session", "What it tests")
    assert "do not predict how many real agents a node serves" in _part(
        "agent.session", "Why it matters"
    )
    assert CATALOG["agent.session"].question == (
        "How does a workspace-start herd affect agents, and what stalls the "
        "closed-loop synthetic step as agents grow?"
    )
    assert "Closed-loop synthetic step" in GLOSSARY
    plan = yaml.safe_load((ROOT / "examples/plans/agents-per-node.yaml").read_text())
    assert plan["intent"] == (
        "agents per node until closed-loop synthetic steps slow down, shared storage "
        "and node-local control"
    )


# The other names that the docs gave the benchmark page. Every match holds a match of
# PAGE_HINT, which starts with a literal character, so re finds its candidates fast,
# and the scan runs the slower SCENARIO_PAGE only on a file in which PAGE_HINT finds
# one.
SCENARIO_PAGE = re.compile(rb"\b[Ss]cenario(?:'s)? (?:pages?|docs?)\b")
PAGE_HINT = re.compile(rb"cenario(?:'s)? (?:pages?|docs?)\b")
# The one file that may hold such a form: it names one as a name a claim must not use.
LISTS_THE_FORMS = "docs/benchmarks/README.md"


def git(*argv: str) -> subprocess.CompletedProcess[str]:
    """Run git in ROOT without the caller's GIT_ variables, which can name another
    repository or index."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", *argv], cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )


def tracked_files() -> list[str]:
    """Return the path from ROOT of each file that git tracks. Skips the calling test
    when ROOT is not the top of a git work tree, such as the copy of the tree that
    tests/unit/test_contributor_trial.py tests, so git cannot list its files."""
    top = git("rev-parse", "--show-toplevel") if shutil.which("git") else None
    if not (top and top.returncode == 0 and Path(top.stdout.strip()) == ROOT):
        pytest.skip(f"{ROOT} is not the top of a git work tree")
    return [name for name in git("ls-files", "-z").stdout.split("\0") if name]


def page_names(root: Path, names: list[str]) -> list[str]:
    """Return `name: form` for each match of SCENARIO_PAGE in each regular file that
    `names` lists, each a path from `root`, in order."""
    found = []
    for name in names:
        path = root / name
        data = path.read_bytes() if path.is_file() else b""
        if PAGE_HINT.search(data):
            found += [f"{name}: {m[0].decode()}" for m in SCENARIO_PAGE.finditer(data)]
    return found


def test_docs_call_it_the_benchmark_page(tmp_path: Path) -> None:
    """No file that git tracks, but docs/benchmarks/README.md, calls the benchmark page
    another name in a form that SCENARIO_PAGE matches. The scan finds the form that the
    README names as one a claim must not use and the forms planted in a file, and passes
    over the benchmark page, the path of the benchmark pages, and a scenario
    docstring."""
    names = tracked_files()
    # Joined here, so this file holds none of the forms.
    s = "cenario"
    planted = tmp_path / ".github" / "pull_request_template.md"
    planted.parent.mkdir()
    planted.write_text(f"As the s{s} pages of coord.claim and the S{s}'s doc say.\n")

    assert SCENARIO_PAGE.findall(
        f"the s{s} page, the benchmark page, s{s}s/docs/data.read.md, the s{s}"
        f" docstring, a s{s}'s pages, the S{s} doc".encode()
    ) == [f"s{s} page".encode(), f"s{s}'s pages".encode(), f"S{s} doc".encode()]
    assert {
        ".github/pull_request_template.md",
        "docs/benchmarks/_shared/build.mjs",
        "docs/benchmarks/figure/coord.claim/explain.json",
        "docs/benchmarks/figures/BUILDER.md",
        "docs/benchmarks/figures/map/spec/data.read.json",
        "docs/benchmarks/index.md",
        "schemas/record.v2.json",
        "sites/slurm.yaml",
        "src/prism_bench/dashboard/graphs.js",
        "tests/agent_evals/author/append-log/agent.append_log.md",
    } <= set(names)
    assert page_names(ROOT, [LISTS_THE_FORMS]) == [f"{LISTS_THE_FORMS}: s{s} page"]
    assert page_names(tmp_path, [".github/pull_request_template.md"]) == [
        f".github/pull_request_template.md: s{s} pages",
        f".github/pull_request_template.md: S{s}'s doc",
    ]
    assert page_names(ROOT, [n for n in names if n != LISTS_THE_FORMS]) == []


MOVED = re.compile(r"((?:`[\w.]+`(?:, and |, | and )?)+) moves? to version (\d+)")


def test_changelog_names_the_storage_error_version_moves() -> None:
    """The 0.1.0 section of the CHANGELOG names each version move of the
    storage-error items, so a user knows which baselines to rerun."""
    changelog = (ROOT / "CHANGELOG.md").read_text()
    released = changelog.split("\n## 0.1.0 - ", 1)[1].split("\n## ", 1)[0]
    moves = {
        (name, int(version))
        for names, version in MOVED.findall(released)
        for name in re.findall(r"`([\w.]+)`", names)
    }
    expected = {
        ("coord.visibility", 5),
        ("swarm.board", 5),
        ("coord.lock", 6),
        ("swarm.board", 6),
        ("coord.visibility", 6),
        ("swarm.checkout", 6),
        ("coord.pingpong", 8),
        ("agent.session", 8),
        ("swarm.publish", 5),
    }
    assert sorted(expected - moves) == []
    assert all(load_scenario(name).version >= v for name, v in expected)


@pytest.mark.parametrize(
    ("name", "section", "text"),
    [
        (
            "coord.lock",
            "What it does",
            (
                "counts in `phases[].errno_counts` under its errno, and in neither "
                "`ops` nor the latency"
            ),
        ),
        (
            "coord.replace",
            "Reading the results",
            (
                "A read or lookup that met a storage error counts in "
                "`phases[].errno_counts` under its errno, and in neither `ops` nor "
                "the latency"
            ),
        ),
        (
            "swarm.checkout",
            "Reading the results",
            (
                "A read with a file that a storage error other than the `ENOENT` of "
                "its open ended both in the op and when read once more is left out "
                "unless its tip or its other files show such a defect"
            ),
        ),
    ],
)
def test_pages_leave_out_the_ops_a_storage_error_ended(
    name: str, section: str, text: str
) -> None:
    """A rate leaves out the ops that a storage error ended, which count in
    `errno_counts`, and `close_to_open` of `swarm.checkout` leaves out a read that
    met one in the op and on its reread, unless the read shows a defect
    otherwise."""
    assert text in _part(name, section)


@pytest.mark.parametrize(
    ("name", "start", "text", "present"),
    [
        ("coord.visibility", "Why it matters", "`acdirmin` to `acdirmax`", True),
        ("coord.visibility", "Why it matters", "can last up to a minute", False),
        ("coord.visibility", "What it does", "above `acdirmax`, 60 s by default", True),
        ("agent.session", "What it does", "and on NFS a read can then fail", False),
        (
            "agent.session",
            "Reading the results",
            "need not give the most server requests",
            True,
        ),
        (
            "agent.session",
            "Reading the results",
            "the most storage load per agent",
            False,
        ),
        (
            "swarm.state",
            "Reading the results",
            "a `latency.max_ns` many times its p99",
            True,
        ),
    ],
)
def test_pages_scope_cache_and_tail_claims(
    name: str, start: str, text: str, present: bool
) -> None:
    """The pages name the NFS cache timer behind each wait they describe, count
    ESTALE on any shared filesystem, and point at the latency max of an update."""
    assert (text in _part(name, start)) is present


@pytest.mark.parametrize(
    ("doc", "start", "text", "present"),
    [
        *(
            (
                "docs/posix-semantics.md",
                "`agent.session` with `share: tree` or `share: file` checks",
                text,
                present,
            )
            for text, present in (
                (
                    (
                        "So does an ENOENT from a path lookup, and so does a shared "
                        "file that ends missing, or under `durability: none` ends "
                        "holding no whole version."
                    ),
                    False,
                ),
                (
                    (
                        "So does an ENOENT from a path lookup, and so does a shared "
                        "file that ends missing, or under `durability: none` ends "
                        "holding no whole version where some mount does not promise "
                        "`close_to_open`."
                    ),
                    True,
                ),
                (
                    (
                        "Under `durability` `close` or `fsync` a shared file that "
                        "ends holding no whole version is wrong data instead, and "
                        "on `nfs` so is a steady read that holds no whole version, "
                        "as the `agent.session` item of [What each mount class "
                        "promises](#what-each-mount-class-promises) says."
                    ),
                    True,
                ),
                (
                    (
                        "Where every mount promises `close_to_open`, such a file under "
                        "`durability: none` is wrong data too, since each edit's "
                        "deferred close runs before its phase ends."
                    ),
                    True,
                ),
                (
                    (
                        "Each in-place edit writes the file's manifest size whole after "
                        "its truncate, so where every mount promises `close_to_open` a "
                        "final file of another length is wrong data instead."
                    ),
                    True,
                ),
                ("and so does a shared file that ends holding no whole version", False),
            )
        ),
        *(
            (
                "docs/posix-semantics.md",
                "- `agent.session` under `share: tree` and `share: file` does not take",
                text,
                present,
            )
            for text, present in (
                ("and for good when the second rename fails (inferred)", True),
                ("The gap explains only a missing name.", True),
                (
                    (
                        "Under `durability` `close` or `fsync` each edit closes its "
                        "temporary file before its rename, so a reader that finds the "
                        "name finds a whole version."
                    ),
                    True,
                ),
                (
                    (
                        "So there a shared file that holds no whole version in verify is "
                        "wrong data on every mount, and so is a steady read that holds no "
                        "whole version on `nfs` (`_check_shared` and `_record_steps` in "
                        "`src/prism_bench/scenarios/agent.py`)."
                    ),
                    True,
                ),
                ("Wrong data fails the run with `verify_mismatch`.", True),
                ("A missing name stays a violation of `atomic_replace`.", True),
                (
                    (
                        "Under `durability: none` the temporary file can still be "
                        "unflushed at its rename, so there such a file and such a read "
                        "stay violations too."
                    ),
                    False,
                ),
                (
                    (
                        "Under `durability: none` the temporary file can still be "
                        "unflushed at its rename, so there such a read stays a violation "
                        "too."
                    ),
                    True,
                ),
                (
                    (
                        "The edit's deferred close flushes the file before verify, so "
                        "such a file in verify is wrong data where every mount promises "
                        "`close_to_open`, and stays a violation on any other."
                    ),
                    True,
                ),
            )
        ),
        *(
            ("agent.session", "Reading the results", text, present)
            for text, present in (
                (
                    (
                        "`violations` counts shared files that are missing, reads and "
                        "lookups that found a file missing, and reads that held no "
                        "whole version."
                    ),
                    True,
                ),
                (
                    (
                        "Under `durability` `close` or `fsync`, a shared file that "
                        "holds no whole version in verify is wrong data instead, "
                        "since each edit closed its temporary file before the "
                        "rename, and fails the run with exit 4 and kind "
                        "`verify_mismatch` on every filesystem."
                    ),
                    True,
                ),
                (
                    (
                        "On NFS a steady read that held no whole version is wrong "
                        "data the same way."
                    ),
                    True,
                ),
                (
                    "Under `durability=none` such files and reads count as violations.",
                    False,
                ),
                ("Under `durability=none` such reads count as violations.", True),
                (
                    (
                        "A shared file that holds no whole version in verify is wrong "
                        "data under `durability=none` too where every mount promises "
                        "`close_to_open`, as local filesystems, Lustre, and NFS without "
                        "`nocto` do, since each edit's deferred close has run by then."
                    ),
                    True,
                ),
                (
                    (
                        "On mount class `other` and on NFS with `nocto`, rank 0 may read "
                        "a cached file, so such a file counts as a violation there."
                    ),
                    True,
                ),
                (
                    (
                        "`inplace_atomic` counts the same files, lookups, and "
                        "reads, with each file or read that holds no whole "
                        "version a violation under every `durability`."
                    ),
                    True,
                ),
                (
                    (
                        "Each edit truncates its file and writes a payload of the "
                        "file's manifest size from offset 0, so once every edit's "
                        "close has run, each shared file holds its manifest size."
                    ),
                    True,
                ),
                (
                    (
                        "Where every mount promises `close_to_open`, a shared file whose "
                        "length differs from its manifest size in verify is wrong data "
                        "instead, and fails the run with exit 4 and kind "
                        "`verify_mismatch`, as `<path> holds 500 bytes, not its manifest "
                        "size of 1000`."
                    ),
                    True,
                ),
                (
                    (
                        "A shared file of its manifest size that holds no whole version "
                        "stays a violation, since the writes of two edits can interleave."
                    ),
                    True,
                ),
                ("`violations` counts files that hold no whole version", False),
                ("`inplace_atomic` is counted as `atomic_replace` is.", False),
            )
        ),
        *(
            ("docs/benchmarks/agent.session.md", start, text, present)
            for start, text, present in (
                (
                    "| 7 | `verify` |",
                    (
                        "Under edit_mode=rename with durability close or fsync, a shared "
                        "file that holds no whole version is `verify_mismatch` on every "
                        "mount."
                    ),
                    False,
                ),
                (
                    "| 7 | `verify` |",
                    (
                        "Under edit_mode=rename a shared file that holds no whole version "
                        "is `verify_mismatch`, under durability close or fsync on every "
                        "mount and under durability none where every mount promises "
                        "close_to_open."
                    ),
                    True,
                ),
                (
                    "| 7 | `verify` |",
                    (
                        "Under edit_mode=inplace a shared file whose length differs from "
                        "its manifest size is `verify_mismatch` where every mount "
                        "promises close_to_open."
                    ),
                    True,
                ),
                (
                    "| `semantics[atomic_replace]",
                    (
                        "+ shared files with no whole version under durability=none or "
                        "edit_mode=inplace."
                    ),
                    False,
                ),
                (
                    "| `semantics[atomic_replace]",
                    (
                        "+ shared files with no whole version under durability=none or "
                        "edit_mode=inplace, less those that are wrong data where every "
                        "mount promises close_to_open (any such file under "
                        "edit_mode=rename, and one whose length differs from its "
                        "manifest size under edit_mode=inplace)."
                    ),
                    True,
                ),
                (
                    "| `semantics[atomic_replace]",
                    (
                        "Where every mount promises close_to_open, so is a shared file "
                        "with no whole version under durability none, and under "
                        "edit_mode=inplace so is a shared file whose length differs from "
                        "its manifest size."
                    ),
                    True,
                ),
            )
        ),
        *(
            (
                "docs/timing-protocol.md",
                "- `agent.session`: a torn read or an ENOENT of the shared tree",
                text,
                present,
            )
            for text, present in (
                (
                    (
                        "On `nfs` under `edit_mode=rename` with `durability` "
                        "`close` or `fsync`, a torn read of the shared tree is "
                        "wrong data instead."
                    ),
                    True,
                ),
                ("as verify judges them", False),
            )
        ),
    ],
)
def test_docs_split_the_shared_file_judgments_of_agent_session(
    doc: str, start: str, text: str, present: bool
) -> None:
    """The docs distinguish a missing shared file from a file or read that holds no
    whole version. They also say where the state that every edit's close left makes
    a shared file wrong data."""
    source = _line(doc, start) if doc.endswith(".md") else _part(doc, start)
    assert (text in source) is present


@pytest.mark.parametrize(
    ("path", "start", "text"),
    [
        (
            "docs/posix-semantics.md",
            (
                "- `coord.replace` checks `atomic_replace`, `no_estale`, and "
                "`close_to_open`."
            ),
            (
                "Where `nfs` across nodes drops the promise of `atomic_replace`, a "
                "torn file or a file longer than one version is wrong data instead, as "
                "the `coord.replace` item of [What each mount class "
                "promises](#what-each-mount-class-promises) says."
            ),
        ),
        (
            "docs/posix-semantics.md",
            (
                "- `coord.replace` and `swarm.board` with `publish: replace` drop the "
                "promise"
            ),
            (
                "Where they drop it, the gap still explains only a missing name, since "
                "each writer closes its temporary file before the rename."
            ),
        ),
        (
            "docs/posix-semantics.md",
            (
                "- `coord.replace` and `swarm.board` with `publish: replace` drop the "
                "promise"
            ),
            (
                "There a `coord.replace` read or a `swarm.board` `race` read that "
                "holds no whole version is wrong data, which fails the run with "
                "`verify_mismatch` (`_judge` in "
                "`src/prism_bench/scenarios/coord.py` and `_log_race` in "
                "`src/prism_bench/scenarios/swarm_board.py`)."
            ),
        ),
        (
            "docs/posix-semantics.md",
            (
                "- `coord.replace` and `swarm.board` with `publish: replace` drop the "
                "promise"
            ),
            (
                "A missing name and an older version stay violations of "
                "`atomic_replace` there."
            ),
        ),
        (
            "docs/posix-semantics.md",
            (
                "- `coord.replace` and `swarm.board` with `publish: replace` drop the "
                "promise"
            ),
            (
                "On an `other` mount, which promises no `atomic_replace`, such a read "
                "stays a violation of `atomic_replace`."
            ),
        ),
        (
            "docs/timing-protocol.md",
            "- `coord.replace`: a reader's read that raised ESTALE",
            (
                "Where an `nfs` run across nodes drops the `atomic_replace` promise, "
                "because a reader shares a writer's node or under "
                "`holder=writer_node`, a read that held no version or mixed versions "
                "is wrong data instead."
            ),
        ),
        (
            "docs/timing-protocol.md",
            "- `swarm.board`: a reader's poll in `visibility`",
            (
                "Under `publish=replace`, where `placement=same_node` drops the "
                "`atomic_replace` promise of an `nfs` run across nodes, a `race` read "
                "of no whole generation is wrong data instead."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- On NFS across 2 or more nodes, `placement=same_node` drops",
            (
                "Each writer still closes its new file before the rename, so where the "
                "promise is dropped this way, a read that holds no whole version is "
                "wrong data."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- On NFS across 2 or more nodes, `placement=same_node` drops",
            (
                "That covers a torn read, a tree read of mixed versions, and a lookup "
                "that finds a size other than `file_size`."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- On NFS across 2 or more nodes, `placement=same_node` drops",
            "Wrong data fails the run with exit 4 and kind `verify_mismatch`.",
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- On NFS across 2 or more nodes, `placement=same_node` drops",
            (
                "A missing file and an older version stay `atomic_replace` violations "
                "there, which do not fail the run."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            (
                "- Under `unit=file`, neither `atomic_replace` nor `no_estale` "
                "checks a read or reread"
            ),
            (
                "Where NFS across nodes drops the `atomic_replace` promise, such a "
                "read is wrong data instead."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- Under `unit=file` the reader's raw doc also holds `kinds`",
            (
                "The reread is left out, so `missing`, `torn`, and `older` summed over "
                "the readers are the `atomic_replace` violations of the ops, unless "
                "a read returned bytes before a storage error, and except where NFS "
                "across nodes drops the `atomic_replace` promise."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- Under `unit=file` the reader's raw doc also holds `kinds`",
            "There `torn` counts reads that are wrong data instead.",
        ),
        (
            "docs/metrics.md",
            "- `coord.replace`, each reader's `<run_id>-coord/r<rank>-replace.json`",
            (
                "Under `unit=file` it also holds `kinds`, its ops that violated a "
                "check or were wrong data, each judged as if no read had returned "
                "bytes before a storage error, counted as `missing`, `estale`, "
                "`torn`, and `older`, the reread left out, and `witnesses`, the "
                'first op of each kind met as `{"text", "version_before", '
                '"version_after", "ino_before", "ino_after"}`: '
                "the check's example for it, so judged,"
            ),
        ),
        (
            f"{PAGES}/swarm.board.md",
            "- NFS promises `close_to_open` and `atomic_replace`",
            (
                "Under `publish=replace` the writer still closes each new board before "
                "the rename, so there a race read that is torn or short is wrong data "
                "instead."
            ),
        ),
        (
            f"{PAGES}/swarm.board.md",
            "- NFS promises `close_to_open` and `atomic_replace`",
            "It fails the run with exit 4 and kind `verify_mismatch`.",
        ),
        (
            f"{PAGES}/swarm.board.md",
            "- NFS promises `close_to_open` and `atomic_replace`",
            (
                "A missing board and an older generation stay `atomic_replace` "
                "violations, which do not fail the run."
            ),
        ),
        (
            "CHANGELOG.md",
            "- `coord.replace`, and `swarm.board` under `publish=replace`,",
            (
                "`coord.replace`, and `swarm.board` under `publish=replace`, fail the "
                "run with `verify_mismatch` on a read that their `atomic_replace` check "
                "judges and that holds no whole version, where NFS across nodes drops "
                "that promise."
            ),
        ),
        (
            "CHANGELOG.md",
            "- `coord.replace`, and `swarm.board` under `publish=replace`,",
            (
                "`placement=same_node` drops it for both, and `holder=writer_node` for "
                "`coord.replace`."
            ),
        ),
        (
            "CHANGELOG.md",
            "- `coord.replace`, and `swarm.board` under `publish=replace`,",
            (
                "A client that holds the file open then renames it aside first, so "
                "another client can find the name missing for a moment."
            ),
        ),
        (
            "CHANGELOG.md",
            "- `coord.replace`, and `swarm.board` under `publish=replace`,",
            (
                "That gap explains only a missing name, since each writer closes its "
                "new file before the rename."
            ),
        ),
        (
            "CHANGELOG.md",
            "- `coord.replace`, and `swarm.board` under `publish=replace`,",
            (
                "A torn, short, or mixed read there counted only as an unpromised "
                "`atomic_replace` violation, so the run ended ok and `prism report "
                "--plan` passed the plan."
            ),
        ),
        (
            "CHANGELOG.md",
            "- `coord.replace`, and `swarm.board` under `publish=replace`,",
            "Such a read is wrong data now.",
        ),
        (
            "CHANGELOG.md",
            "- `coord.replace`, and `swarm.board` under `publish=replace`,",
            "A missing name and an older version stay unpromised violations.",
        ),
        (
            "CHANGELOG.md",
            "- `coord.replace`, and `swarm.board` under `publish=replace`,",
            (
                "On an `other` mount, such as GPFS, such reads stay violations of "
                "`atomic_replace`"
            ),
        ),
        (
            "docs/benchmarks/figure/coord.replace/explain.json",
            None,
            (
                "The run fails on a promised violation, on wrong data, on a storage "
                "error that no check judges"
            ),
        ),
        (
            "docs/benchmarks/figure/coord.replace/explain.json",
            None,
            (
                "violations = torn or mixed reads (wrong data instead where an nfs run "
                "across nodes drops the promise) + "
            ),
        ),
        (
            "docs/benchmarks/figure/coord.replace/explain.json",
            None,
            (
                "Where an nfs run across nodes drops the promise, because a reader "
                "shares a writer's node or under holder=writer_node, a torn or mixed "
                "read is wrong data instead (verify_mismatch, exit 4)."
            ),
        ),
        (
            "docs/benchmarks/figure/coord.replace/explain.json",
            None,
            (
                "On NFS with the default placement=same_node, the 7 readers on the "
                "writer's node remove the atomic_replace promise, so a missing file "
                "or an older version is reported but does not fail the run."
            ),
        ),
        (
            "docs/benchmarks/figure/coord.replace/explain.json",
            None,
            (
                "A torn read there is wrong data and fails the run "
                "(verify_mismatch, exit 4)."
            ),
        ),
        (
            "docs/benchmarks/figure/coord.replace/explain.json",
            None,
            "Use placement=cross_node to judge atomic_replace.",
        ),
        (
            "docs/benchmarks/figure/coord.replace/explain.json",
            None,
            "`kinds`, its reads that violated a check or were wrong data, by kind,",
        ),
        (
            "docs/benchmarks/figures/map/spec/coord.replace.json",
            None,
            "On NFS a torn read is wrong data instead, which fails the run.",
        ),
        (
            "docs/benchmarks/figures/seq/spec/coord.replace.json",
            None,
            "On NFS a torn read is wrong data instead, which fails the run.",
        ),
        (
            "docs/benchmarks/figures/story/spec/coord.replace.json",
            None,
            "On NFS a torn read is wrong data instead, which fails the run.",
        ),
        (
            "docs/benchmarks/figure/swarm.board/explain.json",
            None,
            (
                "race reads with a defect (under `replace` a torn or short read is "
                "wrong data instead where `placement=same_node` drops the nfs promise) "
                "or a generation below"
            ),
        ),
        (
            "docs/benchmarks/figure/swarm.board/explain.json",
            None,
            (
                "Under `replace` on NFS across nodes, `placement=same_node` drops the "
                "`atomic_replace` promise."
            ),
        ),
        (
            "docs/benchmarks/figure/swarm.board/explain.json",
            None,
            "A torn or short race read is then wrong data (`verify_mismatch`, exit 4).",
        ),
        (
            "docs/benchmarks/figure/swarm.board/explain.json",
            None,
            (
                "Otherwise a promised violation, or a reader's wrong data, fails with "
                "exit 4 `verify_mismatch`."
            ),
        ),
    ],
)
def test_docs_split_nfs_replace_read_judgments(
    path: str, start: str | None, text: str
) -> None:
    """Each doc that says how `coord.replace` and `swarm.board` judge a read says
    that a read of no whole version is wrong data where an NFS run across nodes
    drops the atomic_replace promise."""
    source = (ROOT / path).read_text() if start is None else _line(path, start)
    assert text in source


@pytest.mark.parametrize(
    ("path", "start", "text"),
    [
        (
            f"{PAGES}/coord.pingpong.md",
            "- Verify then reads the files again by path:",
            (
                "When the bytes such a read returned before its error are not the "
                "start of the round the file must hold, the read also counts one "
                "violation."
            ),
        ),
        (
            f"{PAGES}/coord.pingpong.md",
            "- A storage error from a rank's `open`, `read`, or `pread`",
            (
                "Once every rank's window has closed, the partner judges the bytes "
                "that such a read returned before its error. Bytes that are not the "
                "start of the round's data file count one violation beside the error, "
                "as `pair 0-1 round 3: flag 3, data read 8 bytes that are not round "
                "3's before read of /mnt/shared/prism/prism-r/pair0/data raised EIO`."
            ),
        ),
        (
            f"{PAGES}/coord.pingpong.md",
            "- A storage error from a rank's `open`, `read`, or `pread`",
            (
                "When the bytes that try returned before its error hold a round above "
                "the awaited one, and are not the start of the stop mark, the round "
                "counts one violation."
            ),
        ),
        (
            f"{PAGES}/coord.pingpong.md",
            "- A storage error from a rank's `open`, `read`, or `pread`",
            (
                "A round that counts a violation still counts the storage error that "
                "ended its wait or its read of the data file, so on a mount that does "
                "not promise close-to-open the run fails with `io_error`."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- After the phase, once every writer has made its last rename,",
            (
                "and a reread that shows an older version than an op read whole, "
                "or under `unit=tree` than an op's pointer named, is an "
                "`atomic_replace` violation."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- After the phase, once every writer has made its last rename,",
            (
                "Under `unit=file` so is a reread whose `read` fails after the first "
                "16 or more bytes of an older version than the last."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- After the phase, once every writer has made its last rename,",
            (
                "When no op saw the last version, a reread whose `open` or `read` "
                "fails with an error other than an `ENOENT` from its open leaves the "
                "file out of `close_to_open`, unless the bytes that read returned "
                "before the error are the first 16 or more bytes of an older "
                "version than the last."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- Under `unit=file` the reader's raw doc also holds `kinds`",
            (
                "read a torn file, or read a version older than one it read "
                "whole before, as"
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- Under `unit=file` the reader's raw doc also holds `kinds`",
            (
                "`text` is the check's example for that op, unless an earlier read "
                "of that file returned bytes before a storage error."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- Under `unit=file`, neither `atomic_replace` nor `no_estale` checks",
            (
                "Under `unit=file`, neither `atomic_replace` nor `no_estale` checks a "
                "read or reread whose `open` or `read` fails with any other storage "
                "error, such as `EIO`, except that `atomic_replace` counts one "
                "violation when the bytes the `read` returned before the error are the "
                "first 16 or more bytes of a version older than one the reader read "
                "whole before, as `reader 1 /mnt/shared/prism/prism-r/f0: version 1 "
                "after 3 before read of /mnt/shared/prism/prism-r/f0 raised EIO`."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- Under `unit=file`, neither `atomic_replace` nor `no_estale` checks",
            (
                "A later op that reads whole a version older than one whose first "
                "16 or more bytes such a `read` returned counts as an `atomic_replace` "
                "violation too, as `reader 1 /mnt/shared/prism/prism-r/f0: version 2 "
                "after 3`."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- Under `unit=file`, neither `atomic_replace` nor `no_estale` checks",
            (
                "A read that fails with `ESTALE` after the first 16 or more bytes "
                "of a version older than one the reader read whole before counts as "
                "an `atomic_replace` violation too, beside its `no_estale` violation."
            ),
        ),
        (
            f"{PAGES}/coord.replace.md",
            "- Under `unit=file`, neither `atomic_replace` nor `no_estale` checks",
            (
                "An op under `holder=reader_node` keeps none of the bytes that its "
                "`read` returned before the error, so they count nowhere."
            ),
        ),
        (
            "docs/summary.md",
            (
                "- `replace_missing`, `replace_estale`, `replace_torn`, "
                "`replace_older`, lookups."
            ),
            "or read a version older than one the same reader read whole before.",
        ),
        *(
            (
                f"{PAGES}/metadata.{op}.md",
                "- Verify checks",
                (
                    "A verify lookup, listing, `stat`, or read that meets a storage "
                    "error leaves that file unchecked, unless the bytes a read "
                    "returned before the error already differ from the seeded payload, "
                    "which is a mismatch beside the error, and verify still checks the "
                    "others."
                ),
            )
            for op in ("create", "stat", "rename", "delete")
        ),
        (
            f"{PAGES}/agent.session.md",
            "- With `append` or `edit` probed,",
            (
                "A storage error of such a read in verify leaves the file unchecked "
                "and fails the run with exit 4 and kind `scenario_error`, unless the "
                "bytes the read returned before the error are not the start of what "
                "the file must hold, which fails it with `verify_mismatch`."
            ),
        ),
        (
            f"{PAGES}/swarm.publish.md",
            "  - A pointer read that meets a storage error other than the ENOENT",
            (
                "judges only the bytes it returned before the error, which count a "
                "`close_to_open` violation when they are not the start of the name of "
                "its publisher's last attempt, as `evaluator r2 refresh p0: CURRENT "
                "holds 3 bytes that do not start a3's name before read of "
                "/mnt/shared/prism/prism-r/attempts/p0/CURRENT raised EIO`, and counts "
                "by syscall and errno"
            ),
        ),
        (
            "docs/timing-protocol.md",
            "A finding is a judgment that a read is wrong data",
            (
                "A read by `read_whole_and_close`, `read_into_and_close`, or "
                "`pread_at` of `src/prism_bench/storage/faults.py` that fails after "
                "it returned bytes comes back as a `CutRead` that holds them, and "
                "`read` judges them by its `prefix` judge when the call passes one, "
                "unless the check's evidence names the fault's key, so bytes that "
                "already show wrong data or a violation record that defect, in the "
                "words `<defect> "
                "before <syscall> of <path> raised <errno>`, beside the fault, which "
                "counts as it would without them "
                "(`test_read_judges_cut_bytes` in `tests/unit/test_check_reads.py`). A "
                "`read` of such bytes raises kind `internal` (exit 70) before any "
                "judge runs when no `prefix` judges them, no `read_before` took them, "
                "and the check neither expects the fault nor takes it as evidence "
                "(`test_read_refuses_untaken_cut_bytes`). Each judgment of a `read` "
                "counts as its judge returns, so a judge in `also` that raises keeps "
                "the judgments before it (`test_read_keeps_primary_judgment`)."
            ),
        ),
        (
            "CHANGELOG.md",
            "- `coord.pingpong`, `coord.replace` under `unit=file`,",
            (
                "`coord.pingpong`, `coord.replace` under `unit=file`, the payload "
                "check of `metadata.create`, `metadata.stat`, `metadata.rename`, and "
                "`metadata.delete`, the `agent.session` probe files, and the "
                "`swarm.publish` pointer reads judge the bytes that a read returned "
                "before its storage error. A `coord.pingpong` data or final read "
                "whose bytes are not the start of the round it must hold, a "
                "`coord.pingpong` flag, ack, or ready wait whose last try returned "
                "bytes of a round above the awaited one before its error, other than "
                "the start of the stop mark, a `coord.replace` "
                "read or reread that returned the first 16 or more bytes of an older "
                "version, other than an op under `holder=reader_node`, and a file "
                "whose bytes are not the start of what it must hold now count their "
                "violation or wrong data beside the error, and a later "
                "`coord.replace` op that reads whole a version older than one "
                "whose first 16 or more bytes such a read returned counts a "
                "violation too. Such wrong data, or such "
                "a violation where its property is promised, fails the run with "
                "`verify_mismatch`, which a later passing attempt of the job never "
                "undoes. Before, the run failed with `io_error` or `scenario_error`, "
                "unless `ESTALE` cut the read in `coord.replace` or `swarm.publish`. "
                "Such a `swarm.publish` run ended ok. Such a `coord.replace` "
                "run ended ok where `no_estale` is not promised and failed with "
                "`verify_mismatch` where it is. "
                "A `coord.pingpong` round whose wait read a torn "
                "mark also counts the storage error that ended its wait or its data "
                "read, so on a mount that does not promise close-to-open the run fails "
                "with `io_error`, where it ended ok. `Check.read` gains a `prefix` "
                "judge and keeps each judgment of a read whose later judge in `also` "
                "raises. It raises `internal` (exit 70) when no judge took the bytes "
                "of a cut read and the check neither expects the read's fault nor "
                "takes it as evidence "
                "([docs/timing-protocol.md](docs/timing-protocol.md#findings))."
            ),
        ),
    ],
)
def test_docs_name_cut_read_judgments(path: str, start: str, text: str) -> None:
    """The docs say when bytes from a failed read show a defect and how both count."""
    assert text in _line(path, start)


def test_preflight_says_llite_stats_need_root() -> None:
    """AGENTS.md's preflight says where a run without root records why it has no
    llite stats."""
    line = _line("AGENTS.md", "On a Lustre target,")
    assert "which only root can read on a Lustre 2.15 client" in line
    assert "`phases[].client[].llite_unreadable`" in line
