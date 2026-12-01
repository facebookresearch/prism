# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`gen_docs.py --check` catches a hand-edited generated block and writes nothing, the
generated tables keep one row per line, and the benchmark rows of the index and the
README, the op rows of AGENTS.md, and its repo map rows, which quote the first sentence
of a module docstring or of the comment after a script's license lines, hold their
literal text. A scenario whose family `FAMILIES` lacks stops it with a message that
names the scenario. The fault matrix page's detection summary counts each
benchmark's cells by grade."""

import re
import shutil
from pathlib import Path

import fault_matrix
import gen_docs
import pytest
from fault_matrix import (
    Absorbed,
    Caught,
    Counted,
    Elsewhere,
    NotApplicable,
    NotCaught,
)
from gen_docs import GENERATED, _fault_matrix_md, main

from prism_bench.errors import ErrorKind
from prism_bench.scenarios import REGISTRY
from prism_bench.scenarios.agent_profiles import Profile

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A copy of every generated file, as `main` finds them in the repo."""
    for rel in GENERATED:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(PACKAGE_ROOT / rel, tmp_path / rel)
    return tmp_path


@pytest.mark.integration
@pytest.mark.parametrize("block", ["ops", "commands", "repo_map"])
def test_check_then_generate(
    root: Path, block: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A stray row in one generated block of AGENTS.md is drift that `--check`
    reports and leaves, and that a run without it rewrites. The three runs render
    every generated file, 2.3 to 2.9 s on CI, so this runs with the integration
    tests."""
    agents = root / "AGENTS.md"
    marker = f"<!-- gen:{block} -->\n"
    stale = agents.read_bytes().replace(
        marker.encode(), f"{marker}| stray row |\n".encode()
    )
    agents.write_bytes(stale)

    assert main(["--root", str(root), "--check"]) == 1
    assert capsys.readouterr().out == '{"drifted": ["AGENTS.md"]}\n'
    assert agents.read_bytes() == stale

    assert main(["--root", str(root)]) == 0
    assert main(["--root", str(root), "--check"]) == 0
    assert capsys.readouterr().out == '{"drifted": []}\n'


def test_new_family_is_named(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(REGISTRY, "unlisted.case", REGISTRY["selftest.sleep"])
    with pytest.raises(SystemExit) as stop:
        main(["--root", str(root), "--check"])
    assert stop.value.code == 1
    assert capsys.readouterr().err == (
        "gen_docs.py: AGENTS.md: add the family of unlisted.case to FAMILIES in "
        "gen_docs.py\n"
    )


def test_generated_rows(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The rows of the generated Markdown files hold their literal text. The JSON
    schemas, which take most of a run to render, are left out."""
    pages = {rel: gen for rel, gen in GENERATED.items() if rel.endswith(".md")}
    monkeypatch.setattr(gen_docs, "GENERATED", pages)
    assert main(["--root", str(root)]) == 0
    index = (root / "docs/README.md").read_text().splitlines()
    assert (
        "| [selftest.sleep](../src/prism_bench/scenarios/docs/selftest.sleep.md) "
        "| Calibration "
        "| `selftest.sleep` checks that the runner and its timing work, with no "
        "storage involved. "
        "| `phases[].latency.p50_ns` should be close to `sleep_ns`. |"
    ) in index
    readme = (root / "README.md").read_text().splitlines()
    assert (
        "| [selftest.sleep](src/prism_bench/scenarios/docs/selftest.sleep.md) "
        "| Calibration "
        "| `selftest.sleep` checks that the runner and its timing work, with no "
        "storage involved. |"
    ) in readme
    agents = (root / "AGENTS.md").read_text().splitlines()
    rows = [
        (
            "| [`selftest.sleep`](src/prism_bench/scenarios/docs/selftest.sleep.md) "
            "| One op is one sleep. |"
        ),
        (
            "| [`data.read`](src/prism_bench/scenarios/docs/data.read.md) "
            "| One op is one whole-file read. In phase `list` one op is one stat of "
            "an entry of the dataset root's walk. |"
        ),
        (
            "| `src/prism_bench/units.py` | Byte sizes in SI and IEC units: parse "
            "them from text, format a size in IEC units, and format rates in both, "
            "and the bounded types of a declared rate cap and a time. |"
        ),
        "| `src/prism_bench/dashboard/run.js` | The run page's script. |",
        (
            "| `src/prism_bench/remote/scripts/probe.sh` | Read-only probe of a login "
            "node, run by `sh -s`. |"
        ),
        (
            "| `tools/testbeds.sh` | Bring the local test beds up or down under DIR: "
            "loop-backed ext4 and xfs, a 1 GiB tmpfs, and a btrfs directory when "
            "DIR sits on btrfs. |"
        ),
        (
            "| `tools/negative_controls/shim.c` | An LD_PRELOAD shim that, under the "
            "directory PRISM_NC_ROOT, breaks one POSIX property the way a "
            "misbehaving filesystem would, or slows calls once too many are in "
            "flight, so that a PRISM run shows a checker or the slowdown rule "
            "catching it on real system calls. |"
        ),
    ]
    assert [row for row in rows if row not in agents] == []
    profiles = (root / "docs/agent-profiles.md").read_text().splitlines()
    assert (
        "| `public-openhands@1` | 5,744 | 1.799 s | 5.430 s | 18.774 s | 44.586 s "
        "| [OpenHands Feedback Dataset]"
        "(https://huggingface.co/datasets/OpenHands/openhands-feedback) "
        "at `facf4560` | MIT |"
    ) in profiles
    assert (
        "| `repo-medium@1` | 2,097 | 258 | 7 | 34,775,179 "
        "| [SymPy](https://github.com/sympy/sympy) at `a1e6fd39` | BSD-3-Clause |"
    ) in profiles
    assert (
        "| `bash-only@1` | 70,097 | 35.3% | 12.6% | 4.8% | 3.4% | 8.4% | 21.0% "
        "| 1.3% | 8.0% | 5.2% | [SWE-smith-mini_swe_agent_plus-trajectories-66k]"
        "(https://huggingface.co/datasets/Kwai-Klear/"
        "SWE-smith-mini_swe_agent_plus-trajectories-66k) at `750b2c11` | MIT |"
    ) in profiles
    assert (
        "| `swe-agent-steps@1` | 2,115,623 | 379 B | 1,016 B | 4,907 B | 7,396 B "
        "| [SWE-agent-trajectories]"
        "(https://huggingface.co/datasets/nebius/SWE-agent-trajectories) "
        "at `68195a14` | CC-BY-4.0 |"
    ) in profiles
    notice = (root / "src/prism_bench/scenarios/profiles/NOTICE.md").read_text()
    assert (
        "## OpenHands Feedback Dataset at facf4560\n\n"
        "- Creator: All Hands AI\n"
        "- URL: https://huggingface.co/datasets/OpenHands/openhands-feedback\n"
        "- Revision: facf45600d625510b98222ec584a8c9ac59272a2\n"
        "- License: MIT\n"
        "- Used by: public-openhands@1\n"
    ) in notice
    assert "## pytest at 8.3.4\n" in notice
    assert (
        "## SWE-smith-mini_swe_agent_plus-trajectories-66k at 750b2c11\n\n"
        "- Creator: Kwai-Klear\n"
        "- URL: https://huggingface.co/datasets/Kwai-Klear/"
        "SWE-smith-mini_swe_agent_plus-trajectories-66k\n"
        "- Revision: 750b2c11239fd5e32f97e6cfb9bf80fb9a9a2983\n"
        "- License: MIT\n"
        "- Used by: bash-only@1\n"
    ) in notice
    # The block of the one CC-BY-4.0 source, the last, links its license once, and
    # without that line reads as below.
    link = "- License URL: https://creativecommons.org/licenses/by/4.0/\n"
    assert notice.rsplit("\n## ", 1)[1].count(link) == 1
    # Past the license's name, each CC-BY-4.0 block holds that link line alone, and
    # every other block holds no license line.
    licenses = [
        [line for line in block.splitlines() if line.startswith("- License")]
        for block in notice.split("\n## ")[1:]
    ]
    assert [lines[1:] for lines in licenses] == [
        [link.strip()] if lines[0] == "- License: CC-BY-4.0" else []
        for lines in licenses
    ]
    notice = notice.replace(link, "")
    assert notice.endswith(
        "## SWE-agent-trajectories at 68195a14\n\n"
        "- Creator: Nebius\n"
        "- URL: https://huggingface.co/datasets/nebius/SWE-agent-trajectories\n"
        "- Revision: 68195a1450865274106246d0d0296a1d6807b88e\n"
        "- License: CC-BY-4.0\n"
        "- Used by: swe-agent-steps@1\n"
    )
    # A table ends at its first blank line, so any other line inside one is a row
    # that a line break split.
    text = "\n".join((root / r).read_text() for r in GENERATED if r.endswith(".md"))
    tables = re.findall(r"^\|.*\n(?:.+\n)*", text, re.MULTILINE)
    split = [
        line
        for table in tables
        for line in table.splitlines()
        if not line.startswith(("|", "<!-- "))
    ]
    assert split == []


@pytest.mark.parametrize("other", ["MIT", "BSD-3-Clause", "Apache-2.0 OR BSD-2-Clause"])
def test_notice_links_the_license_of_each_cc_by_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other: str
) -> None:
    """NOTICE.md links the CC BY 4.0 license once in the block of each CC-BY-4.0
    source, pinned by a commit or by a package hash, and holds no other URL but each
    source's own."""
    cc = "CC-BY-4.0"
    commit = {"revision": "1" * 40}
    package = {"revision": "1.0", "sha256": "1" * 64}
    profile = Profile.model_validate(
        {
            "name": "example",
            "version": 1,
            "sources": [
                {"title": title, "creator": "Example", "url": url, "license": spdx}
                | pin
                for title, url, pin, spdx in [
                    ("Alpha", "https://github.com/example/alpha", commit, cc),
                    ("Beta", "https://github.com/example/beta", commit, other),
                    ("Gamma", "https://pypi.org/project/gamma/1.0/", package, cc),
                    ("Delta", "https://pypi.org/project/delta/1.0/", package, other),
                ]
            ],
        }
    )
    monkeypatch.setattr(gen_docs, "think_profiles", lambda: {"example@1": profile})
    for loader in ("tree_profiles", "mix_profiles", "record_profiles"):
        monkeypatch.setattr(gen_docs, loader, dict)
    rel = "src/prism_bench/scenarios/profiles/NOTICE.md"
    monkeypatch.setattr(gen_docs, "GENERATED", {rel: GENERATED[rel]})
    assert main(["--root", str(tmp_path)]) == 0
    # The text before the first block, then each block.
    parts = (tmp_path / rel).read_text().split("\n## ")
    urls = [[line for line in part.splitlines() if "://" in line] for part in parts]
    link = "- License URL: https://creativecommons.org/licenses/by/4.0/"
    assert urls == [
        [],
        ["- URL: https://github.com/example/alpha", link],
        ["- URL: https://github.com/example/beta"],
        ["- URL: https://pypi.org/project/gamma/1.0/", link],
        ["- URL: https://pypi.org/project/delta/1.0/"],
    ]


def test_xcheck_cases_rows(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The case table of docs/crosscheck.md has one row per case of
    tools/xcheck/cases.py, in its order, with the case's kind. Only that page is
    generated."""
    page = root / "docs/crosscheck.md"
    empty = re.sub(r"(?s)(gen:xcheck_cases -->\n).*?(<!--)", r"\1\2", page.read_text())
    page.write_text(empty)
    rel = "docs/crosscheck.md"
    monkeypatch.setattr(gen_docs, "GENERATED", {rel: GENERATED[rel]})
    assert main(["--root", str(root)]) == 0
    table = page.read_text().partition("<!-- gen:xcheck_cases -->\n")[2]
    rows = table.partition("<!-- /gen:xcheck_cases -->")[0].splitlines()
    assert rows[0] == "| Case | Kind | Reference | Nodes | What each side measures |"
    assert [r.split(" | ")[:4] for r in rows[2:]] == [
        ["| `agent.session/steady-lstat`", "ratio", "fio", "1"],
        ["| `agent.session/probe-stat-herd`", "ratio", "fio", "1"],
        ["| `agent.session/probe-grep`", "ratio", "hyperfine", "1"],
        *(
            [f"| `agent.tools/{cls}-warm`", "ratio", "hyperfine", "1"]
            for cls in ("view", "search", "find", "list", "run", "test", "git", "edit")
        ),
        *(
            [f"| `agent.tools/{cls}-herd{n}`", "ratio", "xargs", "1"]
            for n in (16, 64)
            for cls in ("view", "search", "test", "git")
        ),
        ["| `swarm.sqlite/private-wal`", "ratio", "sqlite3", "1"],
        ["| `swarm.sqlite/host-readers`", "ratio", "sqlite3", "1"],
        ["| `swarm.sqlite/sessions`", "ratio", "sqlite3", "1"],
        ["| `swarm.sqlite/shared-cross-node`", "outcome", "sqlite3", "2"],
        ["| `coord.append/cross-node`", "outcome", "bash", "2"],
        ["| `coord.lock/flock`", "outcome", "flock", "1"],
        ["| `swarm.board/held-writer-none`", "ratio", "fio", "1"],
        ["| `swarm.board/held-writer-fdatasync`", "ratio", "fio", "1"],
        ["| `swarm.board/held-writer-fsync`", "ratio", "fio", "1"],
        ["| `swarm.board/held-writer-tail`", "outcome", "tail", "2"],
        ["| `swarm.board/forum-same-size`", "outcome", "cp", "1"],
        ["| `swarm.board/forum-shrink`", "outcome", "cp", "1"],
        ["| `swarm.eventlog/append`", "ratio", "fio", "1"],
        ["| `swarm.eventlog/append-buffered`", "ratio", "fio", "1"],
        ["| `swarm.eventlog/append-sync-every`", "ratio", "fio", "1"],
        ["| `swarm.eventlog/seal`", "ratio", "hyperfine", "1"],
        ["| `coord.visibility/events-create-stat`", "outcome", "bash", "2"],
        ["| `coord.visibility/events-touch-stat`", "outcome", "bash", "2"],
        ["| `coord.visibility/events-delete-stat`", "outcome", "bash", "2"],
        ["| `coord.visibility/events-nested-dirmtime`", "outcome", "bash", "1"],
        ["| `swarm.publish/history`", "ratio", "hyperfine", "1"],
        ["| `swarm.publish/key_dirs`", "ratio", "hyperfine", "1"],
        ["| `swarm.publish/reap-holder`", "outcome", "rm", "1"],
        ["| `swarm.publish/blob-refresh`", "ratio", "hyperfine", "1"],
        ["| `agent.tools/harness-transcript`", "ratio", "hyperfine", "1"],
        ["| `agent.tools/harness-hooks`", "ratio", "hyperfine", "1"],
        ["| `agent.tools/harness-db`", "ratio", "hyperfine", "1"],
        ["| `agent.tools/harness-state`", "ratio", "hyperfine", "1"],
    ]
    assert rows[-1] == (
        "| `agent.tools/harness-state` | ratio | hyperfine | 1 | mean time per turn "
        "of the state part of one agent's 200 steady turns with harness=home, one "
        "call per turn and no think gaps: the 4 KiB state file read whole, its next "
        "version written to a temporary file, and the rename over the state file; "
        "sh runs cat, cat into a temporary file, and mv on 4 KiB files, less the "
        "start of cat, cat, and mv |"
    )


def test_fault_matrix_detection_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Detected counts the caught, counted, and not attributed cells, attributed
    the caught and counted ones, absorbed cells count on their own, and the last
    row sums every benchmark's."""
    caught = Caught(outcome="caught", kind=ErrorKind.SCENARIO_ERROR)
    na: dict[str, fault_matrix.Cell] = {
        f: NotApplicable(outcome="n/a", reason="r") for f in fault_matrix.FAULTS
    }
    replace = na | {
        "corrupt_byte": caught,
        "truncate": NotCaught(
            outcome="not_caught",
            status="failed",
            kind=ErrorKind.VERIFY_MISMATCH,
            reason="r",
        ),
        "rename_lost": NotCaught(outcome="not_caught", status="ok", reason="r"),
        "estale": Counted(outcome="counted", reason="r"),
        "short_read": Absorbed(outcome="absorbed"),
    }
    matrix: fault_matrix.Matrix = {n: Elsewhere(tests=[], reason="r") for n in REGISTRY}
    matrix |= {"coord.replace": replace, "data.write": na | {"deleted": caught}}
    monkeypatch.setattr(fault_matrix, "load", lambda: matrix)
    page = _fault_matrix_md().splitlines()
    docs = "../src/prism_bench/scenarios/docs"
    rows = [
        f"| [`data.write`]({docs}/data.write.md) | 1 | 1 | 0 | 0 | 0 | 17 |",
        f"| [`coord.replace`]({docs}/coord.replace.md) | 3 | 2 | 1 | 1 | 1 | 13 |",
        "| All benchmarks | 4 | 3 | 1 | 1 | 1 | 30 |",
    ]
    summary = page[page.index("## Detection summary") :]
    assert [row for row in rows if row not in summary] == []
