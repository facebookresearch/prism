# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Test how `doc_dupes` counts copies across hand-written docs, checks the
counts against the census, and lowers the census."""

import json
import os
import subprocess
from pathlib import Path

import doc_dupes
import gen_docs
import pytest
from doc_dupes import CENSUS, census, copies, doc_paths, lowered, risen, sentences

ROOT = Path(__file__).resolve().parents[2]


def test_no_pair_rises_above_the_census() -> None:
    """Deleting a copied sentence or replacing it with a link to the one doc that
    states the rule lowers its pair's count. Then `python tools/doc_dupes.py
    --write` lowers that pair in the census to the count in the tree. The
    count cannot rise above the census unless the same commit raises that pair
    in the census by hand."""
    limits = json.loads((ROOT / CENSUS).read_text())
    assert risen(census(ROOT), limits) == []


def test_copies_count_exact_and_near_matches_in_prose() -> None:
    exact = "The sender waits until every reader has confirmed receipt before closing its log."
    near = (
        "The writer opens a fresh segment after each successful upload to the archive."
    )
    short = "The reader stays idle while it waits."
    fenced = (
        "The temporary files stay on the scratch mount until every child process exits."
    )
    generated = (
        "The report lists the full path of every record that failed verification."
    )
    texts = {
        "b.md": (
            f"> {exact}\n"
            f"- {near.replace('opens', 'builds')}\n"
            f"- {short}\n"
            f"```text\n{fenced}\n```\n"
            f"<!-- gen:rows -->\n{generated}\n<!-- /gen:rows -->\n"
        ),
        "a.md": (
            "The sender waits until every reader\n"
            "has confirmed receipt before closing its log.\n"
            f"1. {near}\n2. {short}\n3. {fenced}\n4. {generated}\n"
            "5. An evaluator walks all attempts in the order that the report lists "
            "while a job is running on a shared mount.\n"
            "6. Readers sometimes wait beside the queue for a while before checking again.\n"
        ),
        "healthy.md": (
            "An evaluator walks all attempts in the order that the directory returns "
            "them after a refresh on its client. "
            "Readers sometimes wait beside the queue for a while after a restart."
        ),
    }
    assert copies(texts) == {"a.md | b.md": 2}


def test_explain_reads_long_string_values_and_splits_sentences() -> None:
    text = json.dumps(
        {
            "Do not count the keys of the objects that hold the explainer prose.": {
                "sentences": [
                    (
                        'The client waits until all remote workers finish writing their last records.") '
                        "The coordinator then sends a message to each worker to close its connection."
                    ),
                    "A tiny cat sat by the red fox at the old inn.",
                    17,
                ]
            }
        }
    )
    assert list(sentences("docs/benchmarks/figure/demo/explain.json", text)) == [
        'The client waits until all remote workers finish writing their last records.")',
        "The coordinator then sends a message to each worker to close its connection.",
    ]


def test_adding_a_copy_raises_only_its_pair() -> None:
    line = "The server reads all pending requests from its queue before closing the connection."
    texts = {"a.md": line, "b.md": line}
    limits = copies(texts)
    assert limits == {"a.md | b.md": 1}
    assert risen(copies(texts), limits) == []
    assert risen(copies({**texts, "a.md": f"{line}\n\n{line}"}), limits) == [
        "a.md | b.md 2 > 1"
    ]


def test_a_common_run_still_counts_toward_a_copy() -> None:
    texts = {
        "a.md": "Each writer keeps a copy of the old record until readers finish their current job.",
        "b.md": "Each writer keeps a copy of the old record until cleanup starts on another host.",
        "c.md": "\n\n".join(
            f"Each writer keeps a copy of release {n} while busy servers restart."
            for n in range(41)
        ),
    }
    assert copies(texts) == {"a.md | b.md": 1}


def test_census_reads_the_hand_written_docs() -> None:
    paths = set(doc_paths(ROOT))
    included = {
        "AGENTS.md",
        ".agents/skills/prism-qualify/SKILL.md",
        "src/prism_bench/scenarios/docs/data.read.md",
        "docs/benchmarks/README.md",
        "docs/benchmarks/figure/data.read/explain.json",
        "docs/benchmarks/figures/BUILDER.md",
    }
    excluded = {
        "CHANGELOG.md",
        "docs/scenarios.md",
        "docs/benchmarks/data.read.md",
        "docs/benchmarks/index.md",
    }
    assert included - paths == set()
    assert paths & excluded == set()
    assert [path for path in paths if path.startswith("tests/")] == []


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="requires a Git work tree")
def test_doc_paths_match_git_inventory(git_env: None) -> None:
    listed = subprocess.check_output(
        [
            "git",
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
            "--",
            "*.md",
            "docs/benchmarks/figure/*/explain.json",
        ],
        cwd=ROOT,
    )
    paths = {
        path
        for path in os.fsdecode(listed).split("\0")
        if path and os.path.lexists(ROOT / path)
    }
    skipped = {"CHANGELOG.md", "docs/benchmarks/index.md"} | doc_dupes.GENERATED
    assert doc_paths(ROOT) == sorted(
        path
        for path in paths - skipped
        if not path.startswith("tests/")
        and not (
            path.rpartition("/")[0] == "docs/benchmarks"
            and f"docs/benchmarks/figure/{Path(path).stem}/explain.json" in paths
        )
    )


def test_census_skips_every_fully_generated_markdown_page() -> None:
    fully_generated = {
        path
        for path in gen_docs.GENERATED
        if path.endswith(".md")
        and not any(
            line.startswith("<!-- gen:")
            for line in (ROOT / path).read_text().splitlines()
        )
    }
    assert fully_generated - doc_dupes.GENERATED == set()


def test_risen_names_each_count_above_its_limit() -> None:
    found = {"b.md | c.md": 1, "a.md | d.md": 1, "a.md | c.md": 5, "a.md | b.md": 2}
    limits = {"a.md | b.md": 1, "a.md | c.md": 5, "b.md | c.md": 2, "c.md | d.md": 1}
    assert risen(found, limits) == ["a.md | b.md 2 > 1", "a.md | d.md 1 > 0"]
    assert lowered(found, limits) == {
        "a.md | b.md": 1,
        "a.md | c.md": 5,
        "b.md | c.md": 1,
    }


def test_write_only_lowers_the_census_and_both_modes_fail_on_growth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / CENSUS
    path.parent.mkdir(parents=True)
    path.write_text(
        '{\n  "a.md | b.md": 2,\n  "a.md | c.md": 4,\n  "b.md | c.md": 1\n}\n'
    )
    rows = {tmp_path: {"a.md | b.md": 1, "a.md | d.md": 3, "a.md | c.md": 5}}
    monkeypatch.setattr(doc_dupes, "census", rows.__getitem__)
    args = ["--root", str(tmp_path)]
    errors = (
        "doc_dupes: risen above the census: a.md | c.md 5 > 4\n"
        "doc_dupes: risen above the census: a.md | d.md 3 > 0\n"
    )
    assert doc_dupes.main(args) == 1
    assert capsys.readouterr() == (
        "a.md | c.md 5\na.md | d.md 3\na.md | b.md 1\ntotal 9\n",
        errors,
    )
    assert doc_dupes.main([*args, "--write"]) == 1
    assert path.read_text() == '{\n  "a.md | b.md": 1,\n  "a.md | c.md": 4\n}\n'
    assert capsys.readouterr() == ("", errors)
