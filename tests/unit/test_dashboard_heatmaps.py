# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The evidence page's semantics table: the golden C13 section, and the badge of
each property on each target, its state's class, words, and title."""

import re
from pathlib import Path

import pytest
from support.dashboard import page, section
from support.golden import read_golden
from support.records import make_phase, make_record

from prism_bench.dashboard.page import STYLE
from prism_bench.record import RunRecord, SemanticsCheck
from prism_bench.summary import build_summary

TESTS = Path(__file__).resolve().parents[1]
RECORDS = TESTS / "fixtures" / "records"
TITLE = "POSIX semantics by mount"
CELL = re.compile(
    r'<td><span class="badge (\w+)" title="([^"]*)">([^<]*)</span> ?(.*?)</td>',
    re.DOTALL,
)
"""A cell of the semantics table: its first badge's class, title, and text,
followed by the rest of the cell."""


def load(name: str) -> RunRecord:
    return RunRecord.model_validate_json((RECORDS / name).read_text())


def test_golden() -> None:
    html = section(page([load("semantics-nfs.json")]), TITLE)
    expected = [
        "<th>property</th><th>nfs4:/mnt/nfs/prism</th>",
        "3 violations in 8000 checks",
        "ⓘ violated, not promised",
        "3 of 8,000 unpromised checks violated",
        "Only a promised violation or timeout fails a job.",
    ]
    assert html + "\n" == read_golden("dashboard/c13-semantics.html", expected)


def test_semantics_states() -> None:
    """The one target's `append_atomic` cell reads violated, not promised, and the
    eleven properties no record checked read not checked. The page draws no SVG and
    the stylesheet has no glyph ink rule."""
    html = page([load("semantics-nfs.json")])
    grid = section(html, TITLE)
    assert "<table><thead><tr><th>property</th><th>nfs4:/mnt/nfs/prism</th>" in grid
    cells = CELL.findall(grid)
    title = "append_atomic on nfs4:/mnt/nfs/prism: 3 violations in 8000 checks"
    assert cells[7] == (
        "warn",
        title,
        "ⓘ violated, not promised",
        "3 of 8,000 unpromised checks violated",
    )
    assert [c[2:] for i, c in enumerate(cells) if i != 7] == [
        ("? not checked", "")
    ] * 11
    assert cells[0][:2] == (
        "none",
        "close_to_open on nfs4:/mnt/nfs/prism: not checked",
    )
    assert ("<svg" in html, ".on-" in STYLE) == (False, False)


def test_target_label_escaped() -> None:
    """A target label with `<`, `>`, `&`, and both quotes reaches the column head
    and each badge's title escaped, so it cannot end the title attribute."""
    record = load("semantics-nfs.json")
    path = "/mnt/<b>'x'\"y\"&z"
    target = record.target.model_copy(update={"path": path, "path_template": path})
    html = section(page([record.model_copy(update={"target": target})]), TITLE)
    label = "nfs4:/mnt/&lt;b&gt;&#x27;x&#x27;&quot;y&quot;&amp;z"
    assert f"<th>{label}</th>" in html
    assert CELL.findall(html)[0][1] == f"close_to_open on {label}: not checked"


@pytest.mark.parametrize(
    ("promised", "violations", "timed_out", "state", "title_counts", "expected_count"),
    [
        (
            True,
            0,
            0,
            ("good", "✓ held on one host"),
            "0 violations in 8000 checks",
            "0 of 8,000 promised checks violated",
        ),
        (
            False,
            0,
            0,
            ("gray", "✓ held on one host, not promised"),
            "0 violations in 8000 checks",
            "0 of 8,000 unpromised checks violated",
        ),
        (
            False,
            3,
            0,
            ("warn", "ⓘ violated, not promised"),
            "3 violations in 8000 checks",
            "3 of 8,000 unpromised checks violated",
        ),
        (
            True,
            3,
            0,
            ("crit", "✕ violated, promised"),
            "3 violations in 8000 checks",
            "3 of 8,000 promised checks violated",
        ),
        (
            True,
            0,
            2,
            ("crit", "! timed out, promised"),
            "0 violations in 8000 checks, 2 timed out",
            "0 of 8,000 promised checks violated",
        ),
        (
            False,
            0,
            2,
            ("warn", "ⓘ timed out, not promised"),
            "0 violations in 8000 checks, 2 timed out",
            "0 of 8,000 unpromised checks violated",
        ),
        (
            True,
            3,
            2,
            ("crit", "✕ violated, promised"),
            "3 violations in 8000 checks, 2 timed out",
            "3 of 8,000 promised checks violated",
        ),
    ],
)
def test_semantics_state_of_check(
    promised: bool,
    violations: int,
    timed_out: int,
    state: tuple[str, str],
    title_counts: str,
    expected_count: str,
) -> None:
    """A check whose waits only timed out reads timed out, never violated, and
    its title and table row carry the timeout count. The record ran on one host,
    so a check that held reads held on one host."""
    record = load("semantics-nfs.json")
    check = record.semantics[0].model_copy(
        update={"promised": promised, "violations": violations, "timed_out": timed_out}
    )
    html = section(page([record.model_copy(update={"semantics": [check]})]), TITLE)
    cls, title, words, count = CELL.findall(html)[7]
    assert (cls, words) == state
    assert title == f"append_atomic on nfs4:/mnt/nfs/prism: {title_counts}"
    assert count == expected_count
    assert f"<td>{violations:,}</td><td>{timed_out:,}</td>" in html


def test_semantics_over_records() -> None:
    """A target's cell sums each kind of check over records, and only a violation
    in a record that promised the property makes its badge critical."""
    record = load("semantics-nfs.json")
    held = record.semantics[0].model_copy(update={"promised": True, "violations": 0})
    other = record.model_copy(update={"run_id": "a-first", "semantics": [held]})
    html = section(page([record, other]), TITLE)
    assert CELL.findall(html)[7] == (
        "good",
        "append_atomic on nfs4:/mnt/nfs/prism: 0 violations in 8000 checks",
        "✓ held on one host",
        (
            "0 of 8,000 promised checks violated<br>"
            '<span class="badge warn" title="append_atomic on nfs4:/mnt/nfs/prism: '
            '3 violations in 8000 checks">ⓘ violated, not promised</span> '
            "3 of 8,000 unpromised checks violated"
        ),
    )


@pytest.mark.parametrize(
    ("checked", "violations", "timed_out", "state", "expected_count", "gate"),
    [
        (
            (0,),
            0,
            0,
            ("none", "? not checked"),
            "0 of 0 promised checks violated",
            ("n/a", 0, 0),
        ),
        (
            (0,),
            0,
            1,
            ("crit", "! timed out, promised"),
            "0 of 0 promised checks violated",
            ("fail", 0, 1),
        ),
        (
            (0,),
            1,
            0,
            ("crit", "✕ violated, promised"),
            "1 of 0 promised checks violated",
            ("fail", 0, 1),
        ),
        (
            (0, 5),
            0,
            0,
            ("good", "✓ held on one host"),
            "0 of 5 promised checks violated",
            ("ok", 1, 1),
        ),
    ],
    ids=["nothing-observed", "timed-out", "violated", "one-repeat-observed"],
)
def test_zero_observation_check(
    checked: tuple[int, ...],
    violations: int,
    timed_out: int,
    state: tuple[str, str],
    expected_count: str,
    gate: tuple[str, int, int],
) -> None:
    """A promised check that observed nothing tested nothing: it reads not checked
    and the promises gate does not count it as held. A promised violation or
    timeout still wins over it, and one record that observed something makes the
    target's cell held, as the gate counts it."""
    base = load("semantics-nfs.json")
    check = base.semantics[0].model_copy(
        update={"promised": True, "violations": violations, "timed_out": timed_out}
    )
    records = [
        base.model_copy(
            update={
                "run_id": f"r{k}",
                "semantics": [check.model_copy(update={"checked": n})],
            }
        )
        for k, n in enumerate(checked)
    ]
    html = section(page(records), TITLE)
    cls, _, words, count = CELL.findall(html)[7]
    assert (cls, words) == state
    assert count == expected_count
    (row,) = [
        g for g in build_summary(records).gates if g.gate == "POSIX promises held"
    ]
    assert (row.state, row.passed, row.total) == gate


def test_pass_seen_only_on_one_node() -> None:
    """Ranks on one host share one client, so a cross-client property that held
    only in records on one host reads `held on one host`, promised or not, while
    one record across 2 hosts makes the cell plain held. An unpromised property
    violated on one node reads `violated, not promised`. The per-record table
    names each record's nodes."""

    def run(nodes: int, k: int, check: SemanticsCheck) -> RunRecord:
        ranks = [(n, 10**9, 0, 1000) for n in range(nodes)]
        return make_record(
            make_phase(ranks, name="append"),
            scenario="coord.append",
            run_id=f"r{k}",
            path="/mnt/nfs/prism",
            fs_type="nfs4",
            semantics=[check],
        )

    held = load("semantics-nfs.json").semantics[0].model_copy(update={"violations": 0})
    promised = held.model_copy(update={"promised": True})
    broken = held.model_copy(update={"violations": 3})

    def cell(*records: RunRecord) -> tuple[str, str, str]:
        cls, _, words, count = CELL.findall(section(page(list(records)), TITLE))[7]
        return cls, words, count

    assert cell(run(1, 0, held)) == (
        "gray",
        "✓ held on one host, not promised",
        "0 of 8,000 unpromised checks violated",
    )
    assert cell(run(1, 0, promised)) == (
        "good",
        "✓ held on one host",
        "0 of 8,000 promised checks violated",
    )
    assert cell(run(1, 0, held), run(2, 1, held)) == (
        "gray",
        "✓ held, not promised",
        "0 of 16,000 unpromised checks violated",
    )
    assert cell(run(2, 0, promised)) == (
        "good",
        "✓ held",
        "0 of 8,000 promised checks violated",
    )
    assert cell(run(1, 0, broken)) == (
        "warn",
        "ⓘ violated, not promised",
        "3 of 8,000 unpromised checks violated",
    )
    html = section(page([run(1, 0, held), run(2, 1, held)]), TITLE)
    assert "<th>nodes</th>" in html
    assert re.findall(r"<td>r\d</td><td>([^<]*)</td><td>(\d)</td>", html) == [
        ("nfs4:/mnt/nfs/prism", "1"),
        ("nfs4:/mnt/nfs/prism", "2"),
    ]


HELD_APPEND_CHECK = SemanticsCheck(
    property="append_atomic", promised=True, checked=40, violations=0, example=None
)


def _matrix_cells(html: str, prop: str) -> list[str]:
    matrix = html.partition("<details>")[0]
    row = re.search(rf"<tr><td>{re.escape(prop)}</td>(.*?)</tr>", matrix)
    assert row is not None, f"missing matrix row for {prop}"
    return re.findall(r"<td>(.*?)</td>", row[1])


@pytest.mark.parametrize(
    ("scenario", "phase_name", "checks", "expected"),
    [
        pytest.param(
            "coord.append",
            "append",
            [
                SemanticsCheck(
                    property="append_atomic",
                    promised=False,
                    checked=40,
                    violations=3,
                    example=None,
                ),
                SemanticsCheck(
                    property="append_atomic",
                    promised=False,
                    checked=40,
                    violations=2,
                    example=None,
                ),
                *([HELD_APPEND_CHECK] * 3),
            ],
            '<span class="badge good" title="append_atomic on nfs4:/mnt/nfs: '
            '0 violations in 120 checks">✓ held</span> '
            "0 of 120 promised checks violated<br>"
            '<span class="badge warn" title="append_atomic on nfs4:/mnt/nfs: '
            '5 violations in 80 checks">ⓘ violated, not promised</span> '
            "5 of 80 unpromised checks violated",
            id="split",
        ),
        pytest.param(
            "coord.append",
            "append",
            [HELD_APPEND_CHECK] * 3,
            '<span class="badge good" title="append_atomic on nfs4:/mnt/nfs: '
            '0 violations in 120 checks">✓ held</span> '
            "0 of 120 promised checks violated",
            id="promised-only",
        ),
        pytest.param(
            "coord.append",
            "append",
            [
                SemanticsCheck(
                    property="append_atomic",
                    promised=True,
                    checked=0,
                    violations=0,
                    example=None,
                ),
                SemanticsCheck(
                    property="append_atomic",
                    promised=False,
                    checked=40,
                    violations=0,
                    example=None,
                ),
            ],
            '<span class="badge none" title="append_atomic on nfs4:/mnt/nfs: '
            '0 violations in 0 checks">? not checked</span> '
            "0 of 0 promised checks violated<br>"
            '<span class="badge gray" title="append_atomic on nfs4:/mnt/nfs: '
            '0 violations in 40 checks">✓ held, not promised</span> '
            "0 of 40 unpromised checks violated",
            id="idle-promise",
        ),
        pytest.param(
            "swarm.board",
            "race",
            [
                SemanticsCheck(
                    property="atomic_replace",
                    promised=True,
                    checked=500,
                    violations=0,
                    example=None,
                    calls={"stat": 5000, "open": 500, "read": 500},
                ),
                SemanticsCheck(
                    property="atomic_replace",
                    promised=False,
                    checked=1000,
                    violations=100,
                    example=None,
                    calls={"stat": 20000, "open": 1000, "read": 1000},
                    misses={"stat ENOENT": 100},
                ),
            ],
            '<span class="badge good" title="atomic_replace on nfs4:/mnt/nfs: '
            "open ENOENT 0 in 500 calls; read ENOENT 0 in 500 calls; "
            'stat ENOENT 0 in 5,000 calls">✓ held</span> '
            "promised checks: open ENOENT 0 in 500 calls; read ENOENT 0 in 500 calls; "
            "stat ENOENT 0 in 5,000 calls<br>"
            '<span class="badge warn" title="atomic_replace on nfs4:/mnt/nfs: '
            "stat ENOENT 100 in 20,000 calls (5,000 per 1M); "
            'open ENOENT 0 in 1,000 calls; read ENOENT 0 in 1,000 calls">'
            "ⓘ violated, not promised</span> unpromised checks: "
            "stat ENOENT 100 in 20,000 calls (5,000 per 1M); "
            "open ENOENT 0 in 1,000 calls; read ENOENT 0 in 1,000 calls",
            id="calls",
        ),
    ],
)
def test_semantics_cell_by_promise(
    scenario: str, phase_name: str, checks: list[SemanticsCheck], expected: str
) -> None:
    """The cell shows its promised checks and then its unpromised checks, each kind
    with its own badge and count."""
    ranks = [(node, 10**9, 0, 1000) for node in range(2)]
    phase = make_phase(ranks, name=phase_name)
    records = [
        make_record(
            phase,
            scenario=scenario,
            run_id=f"r{i}",
            path="/mnt/nfs",
            fs_type="nfs4",
            semantics=[check],
        )
        for i, check in enumerate(checks)
    ]
    html = section(page(records), TITLE)
    assert _matrix_cells(html, checks[0].property) == [expected]


def test_semantics_target_without_checks() -> None:
    """A target with no POSIX checks reads 'no checks run' for every property."""
    ranks = [(node, 10**9, 0, 1000) for node in range(2)]
    records = [
        make_record(
            make_phase([(0, 10**9, 10**9, 1000)]),
            run_id="r0",
            path="/mnt/local",
            fs_type="xfs",
        ),
        make_record(
            make_phase(ranks, name="append"),
            scenario="coord.append",
            run_id="r1",
            path="/mnt/nfs",
            fs_type="nfs4",
            semantics=[HELD_APPEND_CHECK],
        ),
    ]
    html = section(page(records), TITLE)
    matrix = html.partition("<details>")[0]
    assert re.findall(r"<th>(.*?)</th>", matrix) == [
        "property",
        "nfs4:/mnt/nfs",
        "xfs:/mnt/local",
    ]
    assert _matrix_cells(html, "append_atomic") == [
        (
            '<span class="badge good" title="append_atomic on nfs4:/mnt/nfs: '
            '0 violations in 40 checks">✓ held</span> '
            "0 of 40 promised checks violated"
        ),
        (
            '<span class="badge none" title="append_atomic on xfs:/mnt/local: '
            'no checks run">? no checks run</span>'
        ),
    ]
    properties = re.findall(r"<tr><td>([^<]+)</td>", matrix)
    assert len(properties) == len(set(properties)) == 12
    for prop in properties:
        _, local = _matrix_cells(html, prop)
        assert local == (
            f'<span class="badge none" title="{prop} on xfs:/mnt/local: '
            'no checks run">? no checks run</span>'
        )
    assert _matrix_cells(html, "close_to_open")[0] == (
        '<span class="badge none" title="close_to_open on nfs4:/mnt/nfs: '
        'not checked">? not checked</span>'
    )
