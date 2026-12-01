# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The job page's files, links, and rendered phases."""

import functools
import gzip
import hashlib
import http.server
import json
import re
import threading
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import test_browser_gate
from support.browser import Browser, file_url
from support.fake_dom import dom, job_data, with_job_script
from support.node import needs_node
from support.records import T0, fio_open_cdf_repeats, make_phase, make_record
from test_cli_report_campaign import campaign_dir
from test_run_page import (
    HALVES,
    SWEEP_FIXTURE,
    drawn,
    explore,
    job_html,
    job_of,
    ten_intervals,
    victim_on_nfs,
)

import prism_bench.export as report_export
from prism_bench.cli import main
from prism_bench.dashboard.job_page import JobView, job_view, render_job
from prism_bench.dashboard.run_page import render_run
from prism_bench.disclosure import build_disclosure
from prism_bench.errors import ErrorKind
from prism_bench.export import export
from prism_bench.record import (
    ClientCounters,
    ErrorInfo,
    FailedPhase,
    HistogramRecord,
    IntervalRecord,
    MountState,
    NfsCalls,
    NodeCounters,
    PhaseRecord,
    RankDetailRecord,
    RanksFile,
    RanksPhaseRecord,
    RunRecord,
    SideFile,
    Statfs,
)
from prism_bench.summary import build_summary

FIRST = "metadata.create-20261001T120000Z-00000000"
SECOND = "metadata.create-20261001T130000Z-00000000"
NO_PAGE = "no job page: run id not in the new_run_id form"
browser = test_browser_gate.browser


def create(rid: str = FIRST) -> RunRecord:
    return make_record(
        make_phase([(0, 100_000_000, 0, 10)], name="create"),
        scenario="metadata.create",
        run_id=rid,
    )


def embedded(page: Path, id_: str) -> dict[str, Any]:
    match = re.search(rf'id="{id_}">(.*?)</script>', page.read_text())
    assert match is not None
    doc: dict[str, Any] = json.loads(match[1])
    return doc


def exported_job(out: Path, rid: str = FIRST) -> dict[str, Any]:
    return job_data((out / "explorer" / "jobs" / f"{rid}.js").read_text())


def report(tmp_path: Path, *records: RunRecord) -> Path:
    directory = tmp_path / "records"
    directory.mkdir(exist_ok=True)
    paths = [directory / f"record-{i}.json" for i in range(len(records))]
    for path, record in zip(paths, records):
        path.write_text(record.model_dump_json())
    out = tmp_path / "out"
    assert main(["report", *map(str, paths), "--out", str(out)]) == 0
    return out


@pytest.mark.integration
def test_job_rank_p99_shows_fio_open_bucket(browser: Browser, tmp_path: Path) -> None:
    """Read the rank's histogram through the job page's ranks side file loader."""
    record = fio_open_cdf_repeats()[0]
    phase = record.phases[0]
    side = RanksFile(
        schema_version="prism.ranks/v1",
        run_id=record.run_id,
        phases=[
            RanksPhaseRecord(
                name=phase.name,
                ranks=[
                    RankDetailRecord(
                        rank=0,
                        histogram=HistogramRecord.model_validate(
                            phase.latency.histogram
                        ),
                        intervals=None,
                    )
                ],
            )
        ],
    )
    compressed = gzip.compress(side.model_dump_json().encode())
    ranks = tmp_path / "records" / "fio.ranks.json.gz"
    ranks.parent.mkdir()
    ranks.write_bytes(compressed)
    record = record.model_copy(
        update={
            "side_files": [
                SideFile(
                    path=ranks.name,
                    kind="ranks",
                    sha256=hashlib.sha256(compressed).hexdigest(),
                )
            ]
        }
    )
    report(tmp_path, record)
    handler = functools.partial(test_browser_gate.Quiet, directory=str(tmp_path))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
        try:
            browser.open(
                f"http://127.0.0.1:{port}/out/explorer/job.html?rid={record.run_id}"
            )
            browser.eval(test_browser_gate.LOAD_RANKS)
            p99 = browser.eval(
                "document.querySelector('#ranks-view .rankbox tr:last-child')"
                ".lastElementChild.textContent"
            )
            note = browser.eval(
                "document.querySelector('#ranks-view > p.note:last-child').textContent"
            )
        finally:
            server.shutdown()
    assert p99 == "at least 16.9 s"
    assert note == (
        "Blue ranks finished faster than the median rank, and red ranks slower: "
        "under 0.9, 0.9 to 0.97, 0.97 to 1.03, 1.03 to 1.1, 1.1 to 1.5, and 1.5 or more. "
        "After the ranks side file loads, each rank's p50, p90, and p99 read its own "
        "latency histogram, so they cover only its ops, and read - under 2, 10, or 100 ops. "
        "A percentile reads as at most the largest latency of its histogram bucket, "
        "which is within 1/32 of the true value. In the histogram bucket with fio's "
        "open top bin, it reads at least 16.9 s."
    )


def test_report_moves_job_details_out_of_the_run_view(tmp_path: Path) -> None:
    """One job holds the chart data, rank rows, client counters, and node facts."""
    intervals = IntervalRecord(
        width_ns=100_000_000,
        ops=[33],
        bytes=[0],
        errors={},
        latency_p50_ns=[100_000_000],
        latency_p99_ns=[None],
    )
    calls = NfsCalls(
        ops=4,
        bytes_sent=0,
        bytes_recv=4096,
        errors=0,
        rtt_sum_ns=16_000,
        execute_sum_ns=20_000,
    )
    phase = make_phase([(n, 100_000_000, 0, 1) for n in range(33)], name="create")
    phase = phase.model_copy(
        update={
            "intervals": intervals,
            "client": [
                ClientCounters(node=0, op_class="metadata", calls={"CREATE": calls})
            ],
        }
    )
    record = make_record(phase, scenario="metadata.create", fs_type="nfs4")
    out = tmp_path / "out"
    paths, mismatches = export(
        build_summary([record]),
        {tmp_path / "record.json": record},
        out,
        build_disclosure([record]),
    )
    assert mismatches == []
    assert paths == sorted(paths)
    assert out / "explorer" / "job.html" in paths
    script = out / "explorer" / "jobs" / f"{FIRST}.js"
    assert script in paths
    assert script.read_text().splitlines()[0] == (
        "// prism.job/v1 metadata.create-20261001T120000Z-00000000"
    )

    run = embedded(out / "explorer" / "run.html", "run-views")
    assert re.findall(r'"(details|node_facts|facts_cut)"\s*:', json.dumps(run)) == []
    job = exported_job(out)
    assert (job["schema"], job["scenario"], job["status"], job["outcome"]) == (
        "prism.job/v1",
        "metadata.create",
        "ok",
        "",
    )
    [p] = job["phases"]
    assert (p["index"], p["label"], p["latency"], p["synchronized"]) == (
        0,
        "create",
        "Op latency",
        False,
    )
    detail = p["detail"]
    assert detail["intervals"]["ops"] == [33]
    assert detail["ranks"][0] == {
        "rank": 0,
        "node": 0,
        "ops": 1,
        "duration_ns": 100_000_000,
        "load": 1.0,
        "fill": "mid",
    }
    assert detail["nfs"] == [
        {
            "op": "CREATE",
            "calls": 4,
            "rtt": "4.00 µs",
            "execute": "5.00 µs",
            "bytes_per_call": "1 KiB",
            "errors": 0,
        }
    ]
    assert [r["node"] for r in job["node_facts"]] == list(range(32))
    assert job["facts_cut"] == (
        "Left out: 1 of the record's 33 nodes. The facts table shows the nodes "
        "with a marked fact first, then the lowest-numbered of the rest, 32 in all. "
        "The record's node_facts holds every node."
    )


def test_report_leaves_unusable_run_ids_without_job_links(tmp_path: Path) -> None:
    bad = [
        "../x",
        "metadata.create-20261001T120000Z-0000000A",
        "metadata.delete-20261001T120000Z-00000000",
        "metadata.create-٢٠٢٦١٠٠١T120000Z-00000000",
        "metadata.create-20261001T120000Z-00000000\n",
    ]
    out = report(tmp_path, *(create(rid) for rid in [*bad, FIRST]))
    explorer = out / "explorer"
    assert sorted(p.name for p in (explorer / "jobs").iterdir()) == [
        "metadata.create-20261001T120000Z-00000000.js"
    ]
    assert embedded(explorer / "job.html", "job-ids")["ids"] == [
        "metadata.create-20261001T120000Z-00000000"
    ]
    ledger = (out / "evidence.html").read_text()
    assert ledger.count(f"<br><small>{NO_PAGE}</small>") == 5
    assert re.findall(r'href="(explorer/job.html\?[^"]+)"', ledger) == [
        "explorer/job.html?rid=metadata.create-20261001T120000Z-00000000"
    ]
    run = embedded(explorer / "run.html", "run-views")["runs"][0]
    [point] = run["benchmarks"][0]["parts"][0]["points"]
    assert {j["run_id"]: j["href"] for j in point["jobs"]} == {
        "../x": None,
        "metadata.create-20261001T120000Z-0000000A": None,
        "metadata.delete-20261001T120000Z-00000000": None,
        "metadata.create-٢٠٢٦١٠٠١T120000Z-00000000": None,
        "metadata.create-20261001T120000Z-00000000\n": None,
        FIRST: "job.html?rid=metadata.create-20261001T120000Z-00000000&ph=0",
    }


@needs_node
@pytest.mark.parametrize(
    ("search", "message"),
    [
        ("", "Open a job from a run page, the graphs page, or the evidence ledger."),
        ("?rid=../x", "No job ../x in this report"),
        (
            "?rid=metadata.create-20261001T130000Z-00000000",
            "No job metadata.create-20261001T130000Z-00000000 in this report",
        ),
    ],
)
def test_job_page_loads_only_ids_in_the_report(search: str, message: str) -> None:
    html = render_job([FIRST])
    assert dom(html, "state", search)["text"] == message
    assert dom(html, ":body", search)["children"] == []
    assert dom(html, "detail", search)["attrs"] == {"hidden": ""}


@needs_node
@pytest.mark.parametrize(
    ("script", "message"),
    [
        (
            None,
            "jobs/"
            + FIRST
            + ".js did not load; the report directory may be incomplete",
        ),
        (
            'prismJob({"schema":"prism.job/v1","run_id":"' + SECOND + '"});',
            "jobs/" + FIRST + ".js holds another job",
        ),
        (
            'prismJob({"schema":"prism.explorer/v2","run_id":"' + FIRST + '"});',
            "jobs/" + FIRST + ".js holds another job",
        ),
    ],
)
def test_job_page_explains_missing_or_wrong_script(
    script: str | None, message: str
) -> None:
    html = render_job([FIRST])
    if script is not None:
        html = with_job_script(html, FIRST, script)
    search = f"?rid={FIRST}"
    [appended] = dom(html, ":body", search)["children"]
    assert appended == {
        "tag": "script",
        "attrs": {"src": f"jobs/{FIRST}.js"},
        "text": "",
        "children": [],
    }
    assert dom(html, "state", search)["text"] == message
    assert dom(html, "detail", search)["attrs"] == {"hidden": ""}


def test_report_removes_only_its_own_stale_job_scripts(tmp_path: Path) -> None:
    out = report(tmp_path, create(), create(SECOND))
    jobs = out / "explorer" / "jobs"
    stale = jobs / f"{FIRST}.js"
    kept = jobs / f"{SECOND}.js"
    assert stale.is_file()
    good = kept.read_bytes()
    kept.write_bytes(b"replace this")
    others = {
        "metadata.create-20261001T120000Z-00000001.js": b"prismJob({});\n",
        "metadata.create-20261001T120000Z-00000002.js": (
            b"// prism.job/v1 metadata.create-20261001T120000Z-00000000\n"
        ),
        "metadata.create-20261001T120000Z-00000003.js": (
            b"// prism.job/v1 metadata.create-20261001T120000Z-00000003"
        ),
        "other.js": b"// prism.job/v1 metadata.create-20261001T120000Z-00000000\n",
        "metadata.create-20261001T120000Z-00000004.txt": (
            b"// prism.job/v1 metadata.create-20261001T120000Z-00000004\n"
        ),
    }
    for name, content in others.items():
        (jobs / name).write_bytes(content)
    symlink = jobs / "metadata.create-20261001T120000Z-00000005.js"
    referent = tmp_path / "script.js"
    referent.write_bytes(b"// prism.job/v1 metadata.create-20261001T120000Z-00000005\n")
    symlink.symlink_to(referent)
    directory = jobs / "metadata.create-20261001T120000Z-00000006.js"
    directory.mkdir()
    report(tmp_path, create(SECOND))
    assert not stale.exists()
    assert kept.read_bytes() == good
    assert {name: (jobs / name).read_bytes() for name in others} == others
    assert symlink.is_symlink() and symlink.readlink() == referent
    assert directory.is_dir()


def test_report_rewrites_the_same_jobs_byte_for_byte(tmp_path: Path) -> None:
    records = [create(), create(SECOND)]
    out = report(tmp_path, *records)
    explorer = out / "explorer"
    paths = [explorer / "job.html", *(explorer / "jobs").glob("*.js")]
    assert sorted(p.name for p in paths) == [
        "job.html",
        "metadata.create-20261001T120000Z-00000000.js",
        "metadata.create-20261001T130000Z-00000000.js",
    ]
    first = [p.read_bytes() for p in paths]
    report(tmp_path, *records)
    assert [p.read_bytes() for p in paths] == first


@needs_node
def test_run_page_lists_the_job_of_each_repeat_in_both_places() -> None:
    records = [
        create(),
        create(SECOND).model_copy(
            update={
                "started_at": T0 + timedelta(hours=1),
                "finished_at": T0 + timedelta(hours=1, milliseconds=100),
            }
        ),
        create("old"),
    ]
    html = render_run([explore(*records)])
    search = "?rid=metadata.create-20261001T120000Z-00000000&ph=0"
    items = dom(html, "job-list", search)["children"]
    assert [
        [
            (c.get("tag"), c["text"], c.get("attrs", {}).get("href"))
            for c in li["children"]
        ]
        for li in items
    ] == [
        [
            (
                "a",
                "repeat 1, metadata.create-20261001T120000Z-00000000",
                "job.html?rid=metadata.create-20261001T120000Z-00000000&ph=0",
            )
        ],
        [
            (
                None,
                "repeat 2, old (no job page: run id not in the new_run_id form)",
                None,
            )
        ],
        [
            (
                "a",
                "repeat 3, metadata.create-20261001T130000Z-00000000",
                "job.html?rid=metadata.create-20261001T130000Z-00000000&ph=0",
            )
        ],
    ]
    head, body = dom(html, "points", search)["children"]
    heads = [th["text"] for th in head["children"][0]["children"]]
    jobs = heads.index("Jobs")
    assert heads[jobs - 1] == "Repeats"
    links = body["children"][0]["children"][jobs]["children"]
    assert [n["text"] for n in links] == ["r1", " ", "r2", " ", "r3"]
    assert [n.get("attrs") for n in links] == [
        {
            "href": "job.html?rid=metadata.create-20261001T120000Z-00000000&ph=0",
            "title": FIRST,
        },
        None,
        None,
        None,
        {
            "href": "job.html?rid=metadata.create-20261001T130000Z-00000000&ph=0",
            "title": SECOND,
        },
    ]


def test_phase_labels_name_each_coordinate_by_its_label() -> None:
    record = RunRecord.model_validate_json(SWEEP_FIXTURE.read_text())
    job = job_of(explore(record))
    assert [phase.label for phase in job.phases] == [
        "write · swept nodes 0",
        "write · swept nodes 1",
        "write · swept nodes 2",
        "write · swept nodes 3",
    ]


@needs_node
def test_neighbor_job_phase_links_back_to_its_point(tmp_path: Path) -> None:
    rid = "data.write-20261001T120000Z-00000000"
    record = victim_on_nfs(0).model_copy(update={"run_id": rid})
    out = report(tmp_path, record)
    explorer = out / "explorer"
    job = exported_job(out, rid)
    assert [(p["index"], p["label"]) for p in job["phases"]] == [
        (0, "write victim quiet_pre"),
        (1, "write victim contended"),
        (2, "read-4096 neighbor"),
    ]
    html = with_job_script(
        (explorer / "job.html").read_text(),
        rid,
        (explorer / "jobs" / f"{rid}.js").read_text(),
    )
    search = f"?rid={rid}&ph=0&ly=log#nodes-view"
    link = dom(html, "run-link", search, "change=Phase:2")["attrs"]["href"]
    assert link == (
        "run.html?run=nfs4-mnt-nfs&b=data.write&"
        "rid=data.write-20261001T120000Z-00000000&ph=2"
    )
    assert dom(html, ":url", search, "change=Phase:2") == (
        "?rid=data.write-20261001T120000Z-00000000&ph=2&ly=log#nodes-view"
    )
    run = (explorer / "run.html").read_text()
    url = dom(run, ":url", link.removeprefix("run.html"))
    assert url.startswith("?run=nfs4-mnt-nfs&b=data.read&p=read-4096+neighbor")
    [item] = dom(run, "job-list", link.removeprefix("run.html"))["children"]
    assert item["children"][0]["attrs"]["href"] == (
        "job.html?rid=data.write-20261001T120000Z-00000000&ph=2"
    )


@needs_node
def test_job_files_include_records_without_phases_in_cells(tmp_path: Path) -> None:
    first = create().model_copy(update={"job_id": "same"})
    second = create(SECOND).model_copy(
        update={
            "job_id": "same",
            "started_at": T0 + timedelta(hours=1),
            "finished_at": T0 + timedelta(hours=1, milliseconds=100),
        }
    )
    failed = create("metadata.create-20261001T140000Z-00000000").model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0),
        }
    )
    skipped = create("metadata.create-20261001T150000Z-00000000").model_copy(
        update={
            "status": "skipped",
            "error": ErrorInfo(
                kind=ErrorKind.MISSING_DEPENDENCY, message="needs fio", rank=0
            ),
        }
    )
    out = report(tmp_path, first, second, failed, skipped)
    jobs = [exported_job(out, r.run_id) for r in (first, second, failed, skipped)]
    assert [(j["status"], j["outcome"], len(j["phases"])) for j in jobs] == [
        ("superseded", "superseded, not counted", 0),
        ("ok", "", 1),
        ("failed", "io_error: disk full", 0),
        ("skipped", "missing_dependency: needs fio", 0),
    ]
    html = job_html(explore(failed))
    search = "?rid=metadata.create-20261001T140000Z-00000000&ph=1"
    assert dom(html, "state", search)["text"] == (
        "failed · io_error: disk full. No phase of this job is in the run page's cells."
    )
    assert dom(html, "detail", search)["attrs"] == {"hidden": ""}


def over_time(html: str) -> list[str]:
    """Run the script of page `html` under node and return what Over time
    drew, in order: each chart's y label, each note's text, and each Numbers
    table as its toggle's text and its column heads."""

    def item(el: dict[str, Any]) -> str:
        if el["tag"] == "p":
            return str(el["text"])
        if el["tag"] == "details":
            (toggle, table) = el["children"]
            heads = ", ".join(th["text"] for th in table["children"][0]["children"])
            return f"{toggle['text']}: {heads}"
        return str(el["attrs"]["aria-label"].split(" by ")[0])

    return [item(el) for el in drawn(html, "timeline-charts")["children"]]


SLOW = "Numbers per slow op: slow op start, rank, latency, errno"
KEY = (
    "Each point is one interval, drawn at the interval's end. Intervals are 100 ms "
    "wide, and the last one ends with the phase at 1 s, so it is 100 ms wide. "
)
DOTS = (
    "Gray dots are the phase's slowest ops by start time, red when the op raised "
    "an error."
)
CHECKPOINT = (
    "Throughput, ops per second, and interval p50 and p99 are not drawn for "
    "checkpoint benchmarks, whose saves and loads can span many intervals, so "
    "these lines cannot show a stall inside one."
)


@needs_node
@pytest.mark.parametrize(
    ("record", "items"),
    [
        (
            ten_intervals("checkpoint.torch_save", "save", HALVES, 10**8),
            [CHECKPOINT, "Op latency", SLOW, DOTS],
        ),
        (
            ten_intervals("checkpoint.torch_save", "save", [10] * 10, 2**20),
            [CHECKPOINT, "Op latency", SLOW, DOTS],
        ),
        (
            ten_intervals("workflow.tar", "tar", HALVES, 10**7),
            [
                "Throughput",
                (
                    "Ops per second is not drawn: the median op takes longer than "
                    "an interval, so each op counts only in the interval it ends in."
                ),
                "Op latency",
                "Errors",
                "Numbers per interval: interval end, throughput, p50, p99, errors",
                SLOW,
                (
                    f"{KEY}Unless the phase has no full interval, throughput leaves out "
                    "a partial last interval, as the summary's interval rates do. Blue "
                    f"is p50 and orange p99. {DOTS} No op raised an error."
                ),
            ],
        ),
        (
            ten_intervals("coord.lock", "lock", [50] * 10, 4096),
            [
                "Ops per second",
                "Op latency",
                "Errors",
                "Numbers per interval: interval end, ops per second, p50, p99, errors",
                SLOW,
                (
                    f"{KEY}Unless the phase has no full interval, ops per second leaves "
                    "out a partial last interval, as the summary's interval rates do. "
                    f"Blue is p50 and orange p99. {DOTS} No op raised an error."
                ),
            ],
        ),
        (
            ten_intervals("data.read", "read-1048576", [50] * 10, 2**20),
            [
                "Throughput",
                (
                    "Ops per second is not drawn: files of 64 KiB or more are "
                    "judged by throughput."
                ),
                "Op latency",
                "Errors",
                "Numbers per interval: interval end, throughput, p50, p99, errors",
                SLOW,
                (
                    f"{KEY}Unless the phase has no full interval, throughput leaves out "
                    "a partial last interval, as the summary's interval rates do. Blue "
                    f"is p50 and orange p99. {DOTS} No op raised an error."
                ),
            ],
        ),
    ],
    ids=[
        "checkpoint",
        "checkpoint-short-ops",
        "long-ops",
        "no-bytes-rate",
        "data-by-throughput",
    ],
)
def test_timeline_leaves_out_what_its_series_cannot_show(
    record: RunRecord, items: list[str]
) -> None:
    """Over time draws no rate or interval percentile of a checkpoint, only its
    slow ops, and states the rule: per benchmark, as in the drawer, so 100 saves
    of 10 ms each get the same sentence as two of 500 ms. Elsewhere a sentence
    takes the place of ops per second when the median op outlasts an interval,
    as the summary refuses that rate, or when a data cell is judged by
    throughput. A benchmark whose catalog charts no bytes rate, as
    coord.lock, draws no throughput, though its ops write bytes. The Numbers
    table of the intervals has a column per drawn rate."""
    assert over_time(job_html(explore(record))) == items


def claim_with_errors(
    errno_counts: dict[str, int], errors: dict[str, list[int]]
) -> RunRecord:
    record = ten_intervals("coord.claim", "claim", [50] * 10, 0)
    [phase] = record.phases
    intervals = phase.intervals
    assert intervals is not None
    phase = PhaseRecord.model_validate(
        {
            **phase.model_dump(),
            "intervals": {**intervals.model_dump(), "errors": errors},
            "errno_counts": errno_counts,
        }
    )
    return record.model_copy(update={"phases": [phase]})


def errors_by_errno(html: str) -> list[list[str]] | str:
    """Run the script of page html under node and return its Nodes view's errors
    by errno: the errno table's rows, heads included, or the note that no op
    raised an error."""
    nodes = drawn(html, "nodes-view")["children"]
    for child in nodes:
        if child["tag"] != "table":
            continue
        head = child["children"][0]["children"][0]
        if head["tag"] == "th" and head["text"] == "Errno":
            return [
                [cell["text"] for cell in row["children"]] for row in child["children"]
            ]
    empty_note = "No op of the phase raised an error."
    for child in nodes:
        if child["tag"] == "p" and child["text"] == empty_note:
            return str(child["text"])
    raise AssertionError("Nodes shows neither an errno table nor the no-error note")


@needs_node
@pytest.mark.parametrize(
    ("errno_counts", "errors", "last_sentence", "errno_rows_or_note"),
    [
        pytest.param(
            {"ENOENT": 1234},
            {"ENOENT": [124] * 9 + [118]},
            "No unexpected op error; 1,234 expected ENOENT (lost races).",
            [
                ["Errno", "Ops that raised it", "Expected for this phase"],
                ["ENOENT", "1,234", "yes"],
            ],
            id="expected",
        ),
        pytest.param(
            {"ENOENT": 1},
            {"ENOENT": [1] + [0] * 9},
            "No unexpected op error; 1 expected ENOENT (lost race).",
            [
                ["Errno", "Ops that raised it", "Expected for this phase"],
                ["ENOENT", "1", "yes"],
            ],
            id="one-expected",
        ),
        pytest.param(
            {"ENOENT": 1234, "EIO": 2},
            {"ENOENT": [124] * 9 + [118], "EIO": [0] * 9 + [2]},
            "Errors: EIO.",
            [
                ["Errno", "Ops that raised it", "Expected for this phase"],
                ["EIO", "2", "no"],
                ["ENOENT", "1,234", "yes"],
            ],
            id="unexpected",
        ),
        pytest.param(
            {},
            {},
            "No op raised an error.",
            "No op of the phase raised an error.",
            id="none",
        ),
    ],
)
def test_claim_errors_in_over_time_and_nodes(
    errno_counts: dict[str, int],
    errors: dict[str, list[int]],
    last_sentence: str,
    errno_rows_or_note: list[list[str]] | str,
) -> None:
    """Over time's note says No unexpected op error, with the count and noun of
    each errno that the phase raises by design, when the phase raised no other
    errno, as coord.claim's lost renames raise ENOENT. A phase with no error, or
    with an unexpected errno, keeps its last sentence. Nodes gives each errno's
    count and whether the phase raises it by design."""
    record = claim_with_errors(errno_counts, errors)
    html = job_html(explore(record))
    assert errors_by_errno(html) == errno_rows_or_note
    assert over_time(html) == [
        "Ops per second",
        "Op latency",
        "Errors",
        "Numbers per interval: interval end, ops per second, p50, p99, errors",
        SLOW,
        (
            f"{KEY}Unless the phase has no full interval, ops per second leaves "
            "out a partial last interval, as the summary's interval rates do. "
            f"Blue is p50 and orange p99. {DOTS} {last_sentence}"
        ),
    ]


FAILED_CREATE = "metadata.create-20261001T140000Z-00000000"
FAILED_STEADY = "agent.session-20261001T140000Z-00000000"
EMPTY_OUTPUT = b'{"prism_output": ""}'
FAILED_OUTPUTS = {
    5: b'{"prism_output": "rank 5"}',
    41: b'{"prism_output": "rank 41"}',
    77: b'{"prism_output": "rank 77"}',
}
FOUR_RAW_LINKS = (
    "The 4 links above stand for all 80 raw files of the phase: one link for each "
    "sha256 that the record lists, to the file of the lowest-numbered rank with it. "
    "The record's side_files list every file."
)


def write_create_raw_files(
    tmp_path: Path,
    rid: str,
    ranks: int,
    outputs: dict[int, bytes],
    *,
    phase: str = "create",
) -> list[SideFile]:
    directory = tmp_path / "records" / f"{rid}-raw"
    directory.mkdir(parents=True)
    sides = []
    for rank in range(ranks):
        path = directory / f"r{rank}-{phase}.json"
        contents = outputs.get(rank, EMPTY_OUTPUT)
        path.write_bytes(contents)
        sides.append(
            SideFile(
                path=f"{directory.name}/{path.name}",
                kind="raw",
                sha256=hashlib.sha256(contents).hexdigest(),
            )
        )
    return sides


def failed_create(
    tmp_path: Path,
    outputs: dict[int, bytes] | None,
    *,
    ranks: int = 80,
    keep_completed: bool = False,
) -> RunRecord:
    """Build a failed create job, with raw files when outputs is given."""
    phase = make_phase(
        [(i // 2, 100_000_000, 0, 10) for i in range(ranks)], name="create"
    )
    record = make_record(
        phase,
        scenario="metadata.create",
        run_id=FAILED_CREATE,
        path="/mnt/nfs",
        fs_type="nfs",
        status="failed",
        error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0),
    )
    nodes = list(reversed(range(ranks // 2)))
    calls = NfsCalls(
        ops=10,
        bytes_sent=2000,
        bytes_recv=1000,
        rtt_sum_ns=20_000_000_000,
        execute_sum_ns=30_000_000_000,
        errors=0,
    )
    before = Statfs(
        inodes_total=1000, inodes_free=900, avail_bytes=10**9, total_bytes=2 * 10**9
    )
    failed_phase = FailedPhase(
        name="create",
        client=[
            ClientCounters(
                node=n,
                op_class="metadata",
                rpc_ops=10,
                rpc_retrans=n % 3,
                rpc_depth_mean=1.5,
                calls={"CREATE": calls},
                interval_ns=10**9,
            )
            for n in nodes
        ],
        node_counters=[
            NodeCounters(
                node=n,
                cpu_busy_pct=12.5,
                net=None,
                mem_used_bytes=2 * 10**9,
                interval_ns=10**9,
            )
            for n in nodes
        ],
        mount_state=[
            MountState(
                node=n,
                state_calls={},
                statfs_before=before,
                statfs_after=before.model_copy(update={"inodes_free": 890}),
            )
            for n in nodes
        ],
    )
    return record.model_copy(
        update={
            "phases": [phase] if keep_completed else [],
            "failed_phase": failed_phase,
            "side_files": []
            if outputs is None
            else write_create_raw_files(tmp_path, FAILED_CREATE, ranks, outputs)[::-1],
        }
    )


def write_failed_steady(
    tmp_path: Path, outputs: dict[int, bytes], changed: int | None
) -> Path:
    ranks = len(outputs)
    record = make_record(
        make_phase([(0, 100_000_000, 0, 10)] * ranks, name="steady"),
        scenario="agent.session",
        run_id=FAILED_STEADY,
        status="failed",
        error=ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0),
    ).model_copy(
        update={
            "phases": [],
            "failed_phase": FailedPhase(
                name="steady", client=[], node_counters=[], mount_state=[]
            ),
            "side_files": write_create_raw_files(
                tmp_path, FAILED_STEADY, ranks, outputs, phase="steady"
            ),
        }
    )
    path = tmp_path / "records" / f"{FAILED_STEADY}.json"
    path.write_text(record.model_dump_json())
    if changed is not None:
        raw = path.parent / f"{FAILED_STEADY}-raw" / f"r{changed}-steady.json"
        raw.write_bytes(b'{"agent_ops": [999]}')
    return path


def failed_create_without_failed_phase() -> RunRecord:
    return create(SECOND).model_copy(
        update={
            "status": "failed",
            "error": ErrorInfo(kind=ErrorKind.IO_ERROR, message="disk full", rank=0),
        }
    )


def raw_urls(rid: str, ranks: Iterable[int], *, phase: str = "create") -> list[str]:
    return [f"jobs/{rid}/{rid}-raw/r{rank}-{phase}.json" for rank in ranks]


def copied_raw_outputs(out: Path, rid: str) -> dict[str, bytes]:
    directory = out / "explorer" / "jobs" / rid
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file()
    }


def exported_job_html(out: Path, rid: str) -> str:
    explorer = out / "explorer"
    return with_job_script(
        (explorer / "job.html").read_text(),
        rid,
        (explorer / "jobs" / f"{rid}.js").read_text(),
    )


def phase_options(html: str, search: str) -> list[str]:
    return [
        option["text"]
        for label in drawn(html, "phases", search)["children"]
        for select in label["children"]
        if select["tag"] == "select" and select["attrs"].get("aria-label") == "Phase"
        for option in select["children"]
    ]


def test_report_exports_failed_phase_readings_and_raw_links(tmp_path: Path) -> None:
    """Export the failed phase's readings and one copy of each distinct raw output."""
    out = report(tmp_path, failed_create(tmp_path, FAILED_OUTPUTS))
    job = exported_job(out, FAILED_CREATE)
    assert [(p["index"], p["label"]) for p in job["phases"]] == [(0, "create (failed)")]
    detail = job["phases"][0]["detail"]
    assert detail["failed"] is True
    assert detail["wall_ns"] is None
    assert detail["nfs"] == [
        {
            "op": "CREATE",
            "calls": 400,
            "rtt": "2.00 s",
            "execute": "3.00 s",
            "bytes_per_call": "300 B",
            "errors": 0,
        }
    ]
    assert [n["node"] for n in detail["nodes"]] == list(range(32))
    assert detail["nodes"][0]["cpu_pct"] == 12.5
    space = detail["causes"]["space"]
    assert [m["node"] for m in space] == list(range(32))
    assert (
        space[0]["target"],
        space[0]["inodes_free_change"],
        space[0]["inodes_free"],
    ) == (
        "/mnt/nfs",
        "-10",
        "890",
    )
    assert detail["cut"]["nodes"] == (
        "Left out: 8 of 40 nodes. The node, lock namespace, transport, object storage "
        "client, and mount tables, the dentry and memory lines, and the Unread line "
        "keep the 32 lowest-numbered. For each of its mounts, a kept node shows only "
        "its busiest transport, its object storage client with the least space after "
        "the phase, and its lock namespace with the most locks. Sums and maxima still "
        "cover every node. The record's failed_phase holds every node's node_counters, "
        "client, and mount_state."
    )
    assert detail["raw_files"] == raw_urls(FAILED_CREATE, (0, 5, 41, 77))
    assert detail["cut"]["raw_files"] == FOUR_RAW_LINKS
    assert copied_raw_outputs(out, FAILED_CREATE) == {
        f"{FAILED_CREATE}-raw/r{rank}-create.json": FAILED_OUTPUTS.get(
            rank, EMPTY_OUTPUT
        )
        for rank in (0, 5, 41, 77)
    }


@needs_node
def test_failed_phase_draws_notes_counters_and_raw_links(tmp_path: Path) -> None:
    """Draw the failed phase's counters, raw links, and notes for unavailable data."""
    out = report(tmp_path, failed_create(tmp_path, FAILED_OUTPUTS))
    html = exported_job_html(out, FAILED_CREATE)
    search = f"?rid={FAILED_CREATE}"
    assert drawn(html, "state", search)["text"] == "failed · io_error: disk full"
    assert drawn(html, "detail", search)["attrs"] == {}
    assert phase_options(html, search) == ["create (failed)"]
    assert dom(html, ":url", search) == f"?rid={FAILED_CREATE}&ph=0"
    assert [c["text"] for c in drawn(html, "timeline-charts", search)["children"]] == [
        (
            "Not recorded for the phase that failed: the record keeps no 100 ms series "
            "or slow ops of it."
        )
    ]
    assert [c["text"] for c in drawn(html, "ranks-view", search)["children"]] == [
        "Per-rank shares not recorded."
    ]
    nodes = drawn(html, "nodes-view", search)["children"]
    texts = [c["text"] for c in nodes]
    assert "Page cache before the phase not recorded." in texts
    assert "Errors by errno not recorded for the phase that failed." in texts
    assert (
        "Errors by errno not recorded: the record comes from an older PRISM."
        not in texts
    )
    nfs = [
        [[cell["text"] for cell in row["children"]] for row in c["children"]]
        for c in nodes
        if c["tag"] == "table" and c["children"][0]["children"][0]["text"] == "NFS op"
    ]
    assert [rows[1:] for rows in nfs] == [
        [["CREATE", "400", "2.00 s", "3.00 s", "300 B", "0"]]
    ]
    links, note = nodes[-2:]
    assert [a["attrs"]["href"] for a in links["children"] if a.get("tag") == "a"] == (
        raw_urls(FAILED_CREATE, (0, 5, 41, 77))
    )
    assert note["text"] == FOUR_RAW_LINKS
    assert drawn(html, "scans", search)["attrs"] == {"hidden": ""}


@needs_node
def test_failed_phase_without_readings_uses_its_record_index(tmp_path: Path) -> None:
    """Keep the failed phase's index and name why its readings are unavailable."""
    record = failed_create(tmp_path, None, keep_completed=True).model_copy(
        update={
            "failed_phase": FailedPhase(
                name="create", client=[], node_counters=[], mount_state=[]
            ),
            "error": ErrorInfo(kind=ErrorKind.RANK_LOST, message="rank 1 lost", rank=1),
        }
    )
    out = report(tmp_path, record)
    job = exported_job(out, FAILED_CREATE)
    assert [(p["index"], p["label"]) for p in job["phases"]] == [(1, "create (failed)")]
    html = exported_job_html(out, FAILED_CREATE)
    search = f"?rid={FAILED_CREATE}"
    assert phase_options(html, search) == ["create (failed)"]
    assert dom(html, ":url", search) == f"?rid={FAILED_CREATE}&ph=1"
    texts = [c["text"] for c in drawn(html, "nodes-view", search)["children"]]
    assert "Errors by errno not recorded for the phase that failed." in texts
    assert "Node counters not recorded for the phase that failed." in texts
    assert "NFS per-call counters not recorded for the phase that failed." in texts
    assert "This page links no raw side file of this phase." in texts
    assert {
        "Errors by errno not recorded: the record comes from an older PRISM.",
        (
            "Node counters not recorded: this record comes from an older PRISM, "
            "or the phase is a neighbor's."
        ),
        (
            "NFS per-call counters not recorded: the target is not NFS, "
            "or the record comes from an older PRISM."
        ),
    }.isdisjoint(texts)


@needs_node
def test_failed_phase_on_xfs_keeps_client_causes_caption(tmp_path: Path) -> None:
    """Explain the absence of NFS counters when the failed phase had xfs readings."""
    record = failed_create(tmp_path, None, ranks=4)
    failed_phase = record.failed_phase
    assert failed_phase is not None
    record = record.model_copy(
        update={
            "target": record.target.model_copy(
                update={
                    "fs_type": "xfs",
                    "path": "/mnt/xfs",
                    "path_template": "/mnt/xfs",
                }
            ),
            "failed_phase": failed_phase.model_copy(
                update={
                    "client": [
                        ClientCounters(node=n, op_class="metadata") for n in range(2)
                    ],
                    "mount_state": [
                        m.model_copy(update={"state_calls": None})
                        for m in failed_phase.mount_state
                    ],
                }
            ),
        }
    )
    out = report(tmp_path, record)
    html = exported_job_html(out, FAILED_CREATE)
    texts = [c["text"] for c in drawn(html, "nodes-view")["children"]]
    assert "No NFS or Lustre client counters on xfs." in texts
    assert "NFS per-call counters not recorded for the phase that failed." not in texts


def test_report_caps_failed_phase_raw_links_by_rank(tmp_path: Path) -> None:
    """Copy the 64 lowest ranks when all 80 raw files have distinct sha256s."""
    outputs = {rank: f'{{"rank": {rank}}}'.encode() for rank in range(80)}
    out = report(tmp_path, failed_create(tmp_path, outputs))
    job = exported_job(out, FAILED_CREATE)
    assert [p["detail"]["raw_files"] for p in job["phases"]] == [
        raw_urls(FAILED_CREATE, range(64))
    ]
    assert job["phases"][0]["detail"]["cut"]["raw_files"] == (
        "The 64 links above stand for 64 of the 80 raw files of the phase: one link "
        "for each sha256 that the record lists, to the file of the lowest-numbered "
        "rank with it, for the 64 lowest-numbered such ranks. "
        "The record's side_files list every file."
    )
    assert copied_raw_outputs(out, FAILED_CREATE) == {
        f"{FAILED_CREATE}-raw/r{rank}-create.json": outputs[rank] for rank in range(64)
    }


@pytest.mark.parametrize(
    ("removed", "changed", "kept", "note"),
    [
        pytest.param(
            5,
            None,
            (0, 41, 77),
            "The 3 links above stand for 79 of the 80 raw files of the phase: one link "
            "for each sha256 that the record lists, to the file of the lowest-numbered "
            "rank with it. The report could not copy 1 file that a link would name, so "
            "it links no file with that sha256. The record's side_files list every file.",
            id="missing",
        ),
        pytest.param(
            0,
            41,
            (5, 77),
            "The 2 links above stand for 2 of the 80 raw files of the phase: one link "
            "for each sha256 that the record lists, to the file of the lowest-numbered "
            "rank with it. The report could not copy 2 files that links would name, so "
            "it links no file with those sha256s. The record's side_files list every file.",
            id="missing-and-changed",
        ),
    ],
)
def test_report_omits_failed_phase_sha256_when_copy_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    removed: int,
    changed: int | None,
    kept: tuple[int, ...],
    note: str,
) -> None:
    """Drop each missing or changed representative and name it on stderr."""
    record = failed_create(tmp_path, FAILED_OUTPUTS)
    directory = tmp_path / "records"
    (directory / "record-0.json").write_text(record.model_dump_json())
    raw = directory / f"{FAILED_CREATE}-raw"
    missing = raw / f"r{removed}-create.json"
    missing.unlink()
    changed_file = None if changed is None else raw / f"r{changed}-create.json"
    if changed_file is not None:
        changed_file.write_bytes(b'{"prism_output": "changed"}')
    out = report(tmp_path, record)
    stderr = capsys.readouterr().err
    job = exported_job(out, FAILED_CREATE)
    assert [p["detail"]["raw_files"] for p in job["phases"]] == [
        raw_urls(FAILED_CREATE, kept)
    ]
    assert job["phases"][0]["detail"]["cut"]["raw_files"] == note
    assert copied_raw_outputs(out, FAILED_CREATE) == {
        f"{FAILED_CREATE}-raw/r{rank}-create.json": FAILED_OUTPUTS.get(
            rank, EMPTY_OUTPUT
        )
        for rank in kept
    }
    assert f"cannot read {missing}:" in stderr
    if changed_file is not None:
        assert f"{changed_file} does not match the sha256" in stderr


STEADY_OUTPUTS = {
    0: b'{"agent_ops": [10]}',
    1: b'{"agent_ops": [10]}',
    2: b'{"agent_ops": [20]}',
    3: b'{"agent_ops": [30]}',
}
THREE_STEADY_LINKS = (
    "The 3 links above stand for all 4 raw files of the phase: one link "
    "for each sha256 that the record lists, to the file of the lowest-numbered "
    "rank with it. The record's side_files list every file."
)
TWO_STEADY_LINKS = (
    "The 2 links above stand for 2 of the 4 raw files of the phase: one link "
    "for each sha256 that the record lists, to the file of the lowest-numbered "
    "rank with it. The report could not copy 1 file that a link would name, so "
    "it links no file with that sha256. The record's side_files list every file."
)


@pytest.mark.parametrize(
    ("outputs", "changed", "kept", "note", "opened"),
    [
        pytest.param(
            STEADY_OUTPUTS,
            None,
            (0, 2, 3),
            THREE_STEADY_LINKS,
            (0, 0, 1, 2, 2, 3, 3),
            id="unchanged",
        ),
        pytest.param(
            STEADY_OUTPUTS,
            0,
            (2, 3),
            TWO_STEADY_LINKS,
            (0, 1, 2, 2, 3, 3),
            id="lowest-rank-changed",
        ),
        pytest.param(
            STEADY_OUTPUTS,
            1,
            (0, 2, 3),
            THREE_STEADY_LINKS,
            (0, 0, 1, 2, 2, 3, 3),
            id="other-rank-changed",
        ),
        pytest.param(
            {rank: f'{{"agent_ops": [{rank}]}}'.encode() for rank in range(70)},
            68,
            range(64),
            "The 64 links above stand for 64 of the 70 raw files of the phase: one link "
            "for each sha256 that the record lists, to the file of the lowest-numbered "
            "rank with it, for the 64 lowest-numbered such ranks. "
            "The record's side_files list every file.",
            (*range(70), *range(64)),
            id="past-the-cap",
        ),
    ],
)
def test_report_counts_changed_failed_phase_raw_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    outputs: dict[int, bytes],
    changed: int | None,
    kept: Iterable[int],
    note: str,
    opened: Iterable[int],
) -> None:
    """Count a raw file that the parse pass left out like one the report could not copy
    when a link would name it, and open it only in that pass."""
    record = write_failed_steady(tmp_path, outputs, changed)
    out = tmp_path / "out"
    with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opens:
        assert main(["report", str(record), "--out", str(out)]) == 0
    stderr = (
        ""
        if changed is None
        else f"prism report: {record.parent}/{FAILED_STEADY}-raw/r{changed}-steady.json"
        f" does not match the sha256 {record} lists; the report leaves it out\n"
    )
    assert capsys.readouterr().err == stderr
    [phase] = exported_job(out, FAILED_STEADY)["phases"]
    detail = phase["detail"]
    assert detail["raw_files"] == raw_urls(FAILED_STEADY, kept, phase="steady")
    assert copied_raw_outputs(out, FAILED_STEADY) == {
        f"{FAILED_STEADY}-raw/r{rank}-steady.json": outputs[rank] for rank in kept
    }
    assert detail.get("cut", {}).get("raw_files") == note
    raw = record.parent / f"{FAILED_STEADY}-raw"
    assert sorted(
        path.name
        for call in opens.call_args_list
        if (path := call.args[0]).parent == raw
    ) == sorted(f"r{rank}-steady.json" for rank in opened)


def test_campaign_report_omits_changed_failed_phase_representative(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Count a campaign's raw file that the parse pass left out, as for a record."""
    campaign = campaign_dir(tmp_path)
    record = write_failed_steady(campaign, STEADY_OUTPUTS, 0)
    out = tmp_path / "out"
    assert main(["report", "--campaign", str(campaign), "--out", str(out)]) == 5
    assert capsys.readouterr().err == (
        f"prism report: {record.parent}/{FAILED_STEADY}-raw/r0-steady.json"
        f" does not match the sha256 {record} lists; the report leaves it out\n"
    )
    [phase] = exported_job(out, FAILED_STEADY)["phases"]
    detail = phase["detail"]
    assert detail["raw_files"] == raw_urls(FAILED_STEADY, (2, 3), phase="steady")
    assert detail["cut"]["raw_files"] == TWO_STEADY_LINKS
    assert copied_raw_outputs(out, FAILED_STEADY) == {
        f"{FAILED_STEADY}-raw/r{rank}-steady.json": STEADY_OUTPUTS[rank]
        for rank in (2, 3)
    }


@pytest.mark.parametrize(
    ("ranks", "removed", "kept", "note"),
    [
        pytest.param(
            200,
            range(63, 200),
            range(63),
            "The 63 links above stand for 63 of the 200 raw files of the phase: one "
            "link for each sha256 that the record lists, to the file of the "
            "lowest-numbered rank with it. The report could not copy 137 files that "
            "links would name, so it links no file with those sha256s. "
            "The record's side_files list every file.",
            id="missing-tail",
        ),
        pytest.param(
            100,
            (5, *range(64, 70)),
            (*range(5), *range(6, 64), 70),
            "The 64 links above stand for 64 of the 100 raw files of the phase: one "
            "link for each sha256 that the record lists, to the file of the "
            "lowest-numbered rank with it, for the 64 lowest-numbered such ranks. "
            "The report could not copy 7 files that links would name, so it links "
            "no file with those sha256s. The record's side_files list every file.",
            id="refilled-cap",
        ),
    ],
)
def test_report_builds_job_view_once_when_failed_phase_files_are_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    ranks: int,
    removed: Iterable[int],
    kept: Iterable[int],
    note: str,
) -> None:
    """Build one job view and open each raw file once however many are missing."""
    outputs = {rank: f'{{"rank": {rank}}}'.encode() for rank in range(ranks)}
    record = failed_create(tmp_path, outputs, ranks=ranks)
    raw = tmp_path / "records" / f"{FAILED_CREATE}-raw"
    for rank in removed:
        (raw / f"r{rank}-create.json").unlink()

    calls = 0

    def count_job_view(*args: Any, **kwargs: Any) -> JobView:
        nonlocal calls
        calls += 1
        return job_view(*args, **kwargs)

    monkeypatch.setattr(report_export, "job_view", count_job_view)
    with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
        out = report(tmp_path, record)
    assert sorted(capsys.readouterr().err.splitlines()) == sorted(
        f"prism report: cannot read {raw}/r{rank}-create.json: "
        "No such file or directory; the report leaves it out"
        for rank in removed
    )
    [phase] = exported_job(out, FAILED_CREATE)["phases"]
    detail = phase["detail"]
    assert detail["raw_files"] == raw_urls(FAILED_CREATE, kept)
    assert detail["cut"]["raw_files"] == note
    assert copied_raw_outputs(out, FAILED_CREATE) == {
        f"{FAILED_CREATE}-raw/r{rank}-create.json": outputs[rank] for rank in kept
    }
    assert sorted(
        path.name
        for call in opened.call_args_list
        if (path := call.args[0]).parent == raw
    ) == sorted(f"r{rank}-create.json" for rank in (*kept, *removed))
    assert calls == 1


@needs_node
def test_job_without_phases_draws_node_facts_under_status() -> None:
    """Show the record's node facts below the status when its job has no phase."""
    record = failed_create_without_failed_phase()
    html = job_html(explore(record))
    search = f"?rid={record.run_id}&ph=1"
    assert drawn(html, "state", search)["text"] == (
        "failed · io_error: disk full. No phase of this job is in the run page's cells."
    )
    assert drawn(html, "detail", search)["attrs"] == {"hidden": ""}
    facts = drawn(html, "phases", search)["children"]
    assert [c["tag"] for c in facts[:2]] == ["table", "p"]
    table, note = facts[:2]
    assert [
        [cell["text"] for cell in row["children"]] for row in table["children"]
    ] == [
        [
            "Node",
            "Kernel",
            "CPU",
            "Memory, total",
            "Network interfaces with a speed",
            "Mount of each target",
        ],
        ["0", "6.8.0-1", "Xeon, 112 CPUs", "not readable", "-", ""],
    ]
    assert note["text"].startswith(
        "PRISM reads these facts once per run, before the first phase."
    )


def test_completed_phase_keeps_one_link_per_raw_file(tmp_path: Path) -> None:
    """Keep both raw links when completed ranks wrote identical bytes."""
    record = make_record(
        make_phase([(0, 100_000_000, 0, 10)] * 3, name="create"),
        scenario="metadata.create",
        run_id=FIRST,
    ).model_copy(
        update={
            "side_files": write_create_raw_files(
                tmp_path, FIRST, 3, {2: b'{"prism_output": "rank 2"}'}
            )
        }
    )
    job = exported_job(report(tmp_path, record))
    [phase] = job["phases"]
    detail = phase["detail"]
    assert detail["raw_files"] == raw_urls(FIRST, (0, 1, 2))
    assert "cut" not in detail
    assert "failed" not in detail


@pytest.mark.integration
def test_failed_job_pages_open_from_files(browser: Browser, tmp_path: Path) -> None:
    """Open exported jobs in Chrome with a failed phase or with node facts alone."""
    record = failed_create(tmp_path, FAILED_OUTPUTS)
    no_phase = failed_create_without_failed_phase()
    page = report(tmp_path, record, no_phase) / "explorer" / "job.html"

    browser.open(file_url(page, f"?rid={record.run_id}"))
    phase = browser.eval(
        """document.querySelector('#phases select[aria-label="Phase"] option')?.textContent"""
    )
    assert browser.errors == []

    browser.open(file_url(page, f"?rid={no_phase.run_id}"))
    head = browser.eval("document.querySelector('#phases table th')?.textContent")
    assert browser.errors == []
    assert (phase, head) == ("create (failed)", "Node")


def test_report_links_one_raw_file_when_all_failed_outputs_match(
    tmp_path: Path,
) -> None:
    """Link and copy rank 0's raw file when all 80 ranks wrote the same bytes."""
    out = report(tmp_path, failed_create(tmp_path, {}))
    detail = exported_job(out, FAILED_CREATE)["phases"][0]["detail"]
    assert detail["raw_files"] == raw_urls(FAILED_CREATE, (0,))
    assert detail["cut"]["raw_files"] == (
        "The link above stands for all 80 raw files of the phase: one link for each "
        "sha256 that the record lists, to the file of the lowest-numbered rank with "
        "it. The record's side_files list every file."
    )
    assert copied_raw_outputs(out, FAILED_CREATE) == {
        f"{FAILED_CREATE}-raw/r0-create.json": EMPTY_OUTPUT
    }


@needs_node
def test_failed_phase_draws_note_when_no_raw_file_can_be_copied(tmp_path: Path) -> None:
    """Show the copy failure note when every raw representative is missing."""
    record = failed_create(tmp_path, FAILED_OUTPUTS)
    raw = tmp_path / "records" / f"{FAILED_CREATE}-raw"
    for rank in (0, 5, 41, 77):
        (raw / f"r{rank}-create.json").unlink()

    out = report(tmp_path, record)
    detail = exported_job(out, FAILED_CREATE)["phases"][0]["detail"]
    note = (
        "The report could not copy 4 files that links would name, so it links no file "
        "with those sha256s. The record's side_files list every file."
    )
    assert detail["raw_files"] == []
    assert detail["cut"]["raw_files"] == note
    assert copied_raw_outputs(out, FAILED_CREATE) == {}

    html = exported_job_html(out, FAILED_CREATE)
    nodes = drawn(html, "nodes-view", f"?rid={FAILED_CREATE}")["children"]
    assert [(c["tag"], c["text"]) for c in nodes[-2:]] == [
        ("p", "This page links no raw side file of this phase."),
        ("p", note),
    ]
