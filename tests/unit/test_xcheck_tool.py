# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""tools/xcheck: the hyperfine and fio readers, tool identity, the refusals of
fetch_tools.sh, and the commands, exit codes, and documents of kit.py, driven
through cases registered for the test, a stand-in PRISM, and sh as the tool."""

import dataclasses
import errno
import hashlib
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from xcheck import cases, kit, tooling
from xcheck.cases import Case, Ctx, OutcomeCase, PrismRun, RatioCase
from xcheck.parse import FioClat, fio_clat, hyperfine_times

from prism_bench.crosscheck import (
    Count,
    OutcomeResult,
    RatioResult,
    XcheckDocument,
    XcheckTool,
)
from prism_bench.scenarios import load_scenario
from prism_bench.storage.posix import MOUNTINFO, mount_entry

ROOT = Path(__file__).resolve().parents[2]
SH = str(shutil.which("sh"))


def test_hyperfine_times_of_a_real_capture() -> None:
    doc = json.loads((ROOT / "tests/fixtures/xcheck/hyperfine-v2.json").read_text())
    assert hyperfine_times(doc) == [
        [0.00159558, 0.0015192550000000002, 0.001286103],
        [0.0030802530000000002, 0.002952239, 0.002704867],
    ]


def test_hyperfine_times_of_schema_1() -> None:
    doc = {
        "results": [
            {"command": "cmd0", "mean": 0.0137, "times": [0.010, 0.020, 0.011]},
            {"command": "cmd1", "mean": 0.0016, "times": [0.0015, 0.0016]},
        ]
    }
    assert hyperfine_times(doc) == [[0.010, 0.020, 0.011], [0.0015, 0.0016]]


def test_hyperfine_unknown_schema() -> None:
    with pytest.raises(
        ValueError, match="^hyperfine JSON schema_version 3 is neither 1 nor 2$"
    ):
        hyperfine_times({"schema_version": 3, "results": []})


def test_fio_clat_of_a_real_capture() -> None:
    doc = json.loads((ROOT / "tests/golden/fio/write_2jobs_grouped.json").read_text())
    assert fio_clat(doc) == FioClat(128, 646639.796875, 634880)


def direction(ios: int) -> dict[str, Any]:
    clat = {"N": ios, "mean": 2512.5 * ios, "percentile": {"50.000000": 2400 * ios}}
    return {"total_ios": ios, "clat_ns": clat}


def test_fio_clat_takes_the_direction_that_did_io() -> None:
    job = {"write": direction(0), "trim": direction(0), "read": direction(1)}
    assert fio_clat({"jobs": [job]}) == FioClat(1, 2512.5, 2400)
    with pytest.raises(
        ValueError, match="^fio output has no direction with total_ios above 0$"
    ):
        fio_clat({"jobs": [{**job, "read": direction(0)}]})


def script(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return path


def fs_type(path: Path) -> str:
    return mount_entry(Path(MOUNTINFO).read_text(), str(path)).fs_type


def test_identify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tools = tmp_path / "xt"
    pinned = script(tools / "bin/fio", "echo; echo fio-3.43")
    script(tmp_path / "path/fio", "echo fio-3.27")
    script(tools / "bin/mdtest", "echo bad flag >&2; exit 129")
    script(tools / "bin/sqlite3", "echo 3.40.1 2022-12-28 >&2")
    script(tools / "bin/parallel", f"exec {shutil.which('sleep')} 5")
    monkeypatch.setenv("PATH", str(tmp_path / "path"))
    digest = hashlib.sha256(pinned.read_bytes()).hexdigest()
    (tools / "tools.json").write_text(json.dumps([{"name": "fio", "sha256": digest}]))
    fio = XcheckTool(
        name="fio",
        license="GPL-2.0",
        path=str(pinned),
        real=str(pinned),
        version="fio-3.43",
        sha256=digest,
        fs_type=fs_type(tmp_path),
        origin="pinned",
    )
    assert tooling.identify("fio", tools) == fio
    host = fio.model_copy(update={"origin": "host"})
    for listed in ("[{", '[{"name": "fio"}]', '{"fio": "x"}'):
        (tools / "tools.json").write_text(listed)
        assert tooling.identify("fio", tools) == host
    (tools / "tools.json").unlink()
    assert tooling.identify("fio", tools) == host
    mdtest = tooling.identify("mdtest", tools)
    assert (mdtest.version, mdtest.error) == (None, "version: exit 129: bad flag")
    sqlite3 = tooling.identify("sqlite3", tools)
    assert (sqlite3.version, sqlite3.error) == ("3.40.1 2022-12-28", None)
    with monkeypatch.context() as timeout:
        timeout.setattr(tooling, "_VERSION_TIMEOUT_S", 0.2)
        parallel = tooling.identify("parallel", tools)
    assert (parallel.version, parallel.error) == (None, "version: no exit in 0.2 s")
    (tools / "bin/flock").write_bytes(b"\x7fELF not a program")
    (tools / "bin/flock").chmod(0o755)
    flock = tooling.identify("flock", tools)
    assert (flock.version, flock.error) == (None, "version: Exec format error")
    assert tooling.identify("nosuchtool", None) == XcheckTool(
        name="nosuchtool",
        license="unknown",
        error="not found in --tools-dir or on PATH",
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_identify_unreadable_tool(tmp_path: Path) -> None:
    fio = script(tmp_path / "bin/fio", "echo fio-3.43")
    fio.chmod(0o111)
    found = tooling.identify("fio", tmp_path)
    assert (found.path, found.sha256, found.error) == (
        str(fio),
        None,
        "sha256: Permission denied",
    )


FAKE_PRISM = """\
import json, pathlib, sys
argv = sys.argv[1:]
s = json.loads(pathlib.Path(__file__).with_suffix(".json").read_text())
out = pathlib.Path(argv[argv.index("--out") + 1])
n = len(list(out.glob("run-*"))) if out.is_dir() else 0
raw = pathlib.Path(f"run-{n}-test/r0-sleep.json")
(out / raw).parent.mkdir(parents=True)
(out / raw).write_text(s["raw"])
record = json.loads(pathlib.Path(s["golden"]).read_text())
record["tool"]["source_digest"] = s["digests"][n % len(s["digests"])]
world_size, num_nodes = s["worlds"][n % len(s["worlds"])]
record["ranks"].update(world_size=world_size, num_nodes=num_nodes)
record.update(
    run_id=f"run-{n}",
    status=s["status"],
    error=s["error"],
    side_files=[{"path": str(raw), "kind": "raw", "sha256": "0" * 64}],
    semantics=s["semantics"],
)
print(json.dumps(record) if s["show"] else "", end="")
print("prism: rank 0 setup start", file=sys.stderr)
sys.exit(s["code"])
"""


def fake_prism(
    path: Path,
    status: str = "ok",
    error: dict[str, Any] | None = None,
    digests: tuple[str, ...] = ("3f1c9a20b7d4",),
    worlds: tuple[tuple[int, int], ...] = ((8, 4),),
    code: int = 0,
    show: bool = True,
    semantics: bool = True,
    raw: str = '{"ns": 1000000}',
) -> str:
    """Write a stand-in for `prism` to `path`, and its settings beside it as JSON,
    that prints the golden record with
    `status`, `error`, the build `digests[n]` and the ranks and nodes `worlds[n]`
    on its run n, one raw side file it
    writes with the text `raw`, and one fcntl check with 3 violations in 2000
    checks, or none when `semantics` is false, and exits `code`, or prints nothing
    on stdout when `show` is false; return the `--prism` command that runs it."""
    checks = [
        {
            "property": "fcntl_exclusion",
            "promised": False,
            "checked": 2000,
            "violations": 3,
            "example": None,
        }
    ]
    settings = {
        "golden": str(ROOT / "tests/golden/record_v1_ok.json"),
        "semantics": checks if semantics else [],
        "status": status,
        "error": error,
        "digests": digests,
        "worlds": worlds,
        "code": code,
        "show": show,
        "raw": raw,
    }
    path.with_suffix(".json").write_text(json.dumps(settings))
    path.write_text(FAKE_PRISM)
    return f"{sys.executable} {path}"


LATE = {"kind": "verify_mismatch", "message": "late", "rank": None}


def tool_time(ctx: Ctx, control: bool) -> float:
    [out] = ctx.run([ctx.tool, "-c", "echo 500000" if control else "echo 1000000"])
    return float(out)


def tool_count(ctx: Ctx, control: bool) -> Count:
    outs = ctx.run([ctx.tool, "-c", 'echo "$XCHECK_ID" 1000'])
    counts = [Count(*map(int, out.split())) for out in outs]
    return Count(sum(c.k for c in counts), sum(c.n for c in counts))


def prepared(ctx: Ctx) -> None:
    (ctx.run_dir / "prepared").touch()
    (ctx.out / "job.txt").write_text(str(ctx.run_dir.parent))


COMMON: dict[str, Any] = {
    "scenario": "selftest.sleep",
    "statistic": "mean time of one sleep",
    "params": {"ops": 5, "duration_s": None},
    "reference": "sh",
    "prepare": prepared,
}
TIMING = RatioCase(
    id="selftest.sleep/timing",
    row="time",
    nodes=1,
    control_beds=("any",),
    floor_ns=None,
    prism_stat=lambda run: float(run.raws["r0-sleep"]["ns"]),
    tool_stat=tool_time,
    **COMMON,
)
COUNTS = OutcomeCase(
    id="selftest.sleep/counts",
    row="faults",
    nodes=1,
    control_beds=(),
    min_trials=4000,
    prism_stat=lambda run: Count(
        run.record.semantics[0].violations, run.record.semantics[0].checked
    ),
    tool_stat=tool_count,
    tool_per_rank=True,
    **COMMON,
)
CONTENDED = dataclasses.replace(COUNTS, id="selftest.sleep/contended", min_ranks=4)
CROSS = dataclasses.replace(COUNTS, id="selftest.sleep/cross", nodes=2)


@pytest.fixture
def registered(monkeypatch: pytest.MonkeyPatch) -> None:
    for case in (TIMING, COUNTS):
        monkeypatch.setitem(cases.CASES, case.id, case)


@pytest.fixture
def contended(monkeypatch: pytest.MonkeyPatch) -> None:
    for case in (CONTENDED, CROSS):
        monkeypatch.setitem(cases.CASES, case.id, case)


def run_kit(
    tmp_path: Path, case: Case, *flags: str, prism: str | None = None
) -> tuple[int, XcheckDocument | None]:
    """Run `kit.py run` for `case` on `tmp_path/target` into `tmp_path/out` with the
    stand-in PRISM, unless `prism` names another, and return its exit code and the
    document it wrote for its mode, `<case file>-<fs type>[-aa|-control].json`,
    None when it wrote none."""
    target, out = tmp_path / "target", tmp_path / "out"
    target.mkdir(exist_ok=True)
    prism = prism or fake_prism(tmp_path / "prism.py")
    argv = ["run", case.id, "--target", str(target), "--out", str(out)]
    code = kit.main([*argv, "--prism", prism, *flags])
    mode = "".join(f"-{f[2:]}" for f in flags if f in ("--aa", "--control"))
    path = out / f"{case.id.replace('/', '_')}-{fs_type(target)}{mode}.json"
    doc = (
        XcheckDocument.model_validate_json(path.read_text()) if path.exists() else None
    )
    return code, doc


def test_ratio_case(
    tmp_path: Path, registered: None, capsys: pytest.CaptureFixture[str]
) -> None:
    code, doc = run_kit(tmp_path, TIMING, "--export", "NFS_SYS")
    fs = fs_type(tmp_path)
    assert code == 0 and doc is not None
    assert (doc.verdict, doc.reason, doc.mode, doc.export) == (
        "pass",
        None,
        "compare",
        "NFS_SYS",
    )
    assert doc.result == RatioResult(
        median_ratio=1.0, interval=(1.0, 1.0), band=(0.9, 1.1)
    )
    assert [(s.round, s.side) for s in doc.samples[:4]] == [
        (0, "prism"),
        (0, "reference"),
        (1, "reference"),
        (1, "prism"),
    ]
    assert [s.side for s in doc.samples[::2]] == ["prism", "reference"] * 6
    assert [s.value for s in doc.samples] == [1e6] * 24
    assert doc.run_ids == [f"run-{i}" for i in range(12)]
    assert (doc.source_digest, doc.scenario_version, doc.fs_type) == (
        "3f1c9a20b7d4",
        1,
        fs,
    )
    assert (doc.tool.name, doc.tool.path, doc.tool.origin) == ("sh", SH, "host")
    assert list((tmp_path / "target").iterdir()) == []
    assert (tmp_path / "out/job.txt").read_text() == str(tmp_path / "target")
    out = capsys.readouterr().out.splitlines()
    assert out[1:4] == [
        "round  side       value",
        "0      prism      1000000.0",
        "0      reference  1000000.0",
    ]
    assert out[-2:] == [
        (
            "time: PRISM/sh 1.000, interval 1.000 to 1.000, band 0.9 to 1.1 "
            "(provisional): pass"
        ),
        f"wrote {tmp_path}/out/selftest.sleep_timing-{fs}.json",
    ]


def test_ratio_case_sets_its_params(tmp_path: Path, registered: None) -> None:
    prism = tmp_path / "prism.sh"
    script(prism, f'echo "$*" >> {tmp_path}/argv; exit 2')
    code, _ = run_kit(tmp_path, TIMING, prism=str(prism))
    assert code == 4
    target, out = tmp_path / "target", tmp_path / "out"
    assert (tmp_path / "argv").read_text() == (
        f"run selftest.sleep --target {target} --set ops=5 --set duration_s=null "
        f"--out {out}/prism --json\n"
    )


def test_document_holds_params_as_records_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The document holds every param of the runs as the scenario parses it, as
    the records do, so a byte size reads 4096 and not `4KiB`, and a param the
    case leaves out reads its default."""
    params = {"record_median": "4KiB", "segment_bytes": "4MiB", "consumers": 0}
    case = dataclasses.replace(
        TIMING, id="swarm.eventlog/sizes", scenario="swarm.eventlog", params=params
    )
    monkeypatch.setitem(cases.CASES, case.id, case)
    _, doc = run_kit(tmp_path, case)
    assert doc is not None
    assert {k: doc.params[k] for k in (*params, "writers_per_rank", "seed")} == {
        "record_median": 4096,
        "segment_bytes": 4194304,
        "consumers": 0,
        "writers_per_rank": 1,
        "seed": 0,
    }
    parsed = load_scenario("swarm.eventlog").Params.model_validate(params)
    assert doc.params == parsed.model_dump(mode="json")


@pytest.mark.parametrize(
    ("tolerance", "verdict", "band"),
    [
        (Fraction(1, 10), "out_of_band", (0.9, 1.1)),
        (Fraction(1, 5), "pass", (0.8, 1.2)),
    ],
)
def test_ratio_case_band_is_its_tolerance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tolerance: Fraction,
    verdict: str,
    band: tuple[float, float],
) -> None:
    case = dataclasses.replace(TIMING, tolerance=tolerance)
    monkeypatch.setitem(cases.CASES, case.id, case)
    prism = fake_prism(tmp_path / "prism.py", raw='{"ns": 1150000}')
    _, doc = run_kit(tmp_path, case, prism=prism)
    assert doc is not None
    assert (doc.verdict, doc.result) == (
        verdict,
        RatioResult(median_ratio=1.15, interval=(1.15, 1.15), band=band),
    )


def test_json_prints_the_document(
    tmp_path: Path, registered: None, capsys: pytest.CaptureFixture[str]
) -> None:
    code, doc = run_kit(tmp_path, TIMING, "--json")
    assert code == 0 and doc is not None
    assert XcheckDocument.model_validate_json(capsys.readouterr().out) == doc


def test_outcome_case(
    tmp_path: Path, registered: None, capsys: pytest.CaptureFixture[str]
) -> None:
    code, doc = run_kit(
        tmp_path,
        COUNTS,
        "--prism-prefix",
        "env",
        "--tool-prefix",
        "local:2",
        prism=fake_prism(tmp_path / "prism.py", status="failed", error=LATE),
    )
    assert code == 0 and doc is not None
    assert [(s.round, s.side) for s in doc.samples] == [
        (0, "prism"),
        (1, "reference"),
        (2, "reference"),
        (3, "prism"),
    ]
    assert [s.value for s in doc.samples] == [
        Count(3, 2000),
        Count(1, 2000),
        Count(1, 2000),
        Count(3, 2000),
    ]
    assert doc.verdict == "pass"
    assert isinstance(doc.result, OutcomeResult)
    assert (doc.result.prism, doc.result.reference) == (Count(6, 4000), Count(2, 4000))
    assert doc.run_ids == ["run-0", "run-1"]
    assert (doc.world_size, doc.num_nodes) == (8, 4)
    assert capsys.readouterr().out.splitlines()[1:3] == [
        "round  side       value",
        "0      prism      3 of 2000",
    ]


def test_outcome_case_without_checks_is_a_failed_run(
    tmp_path: Path, registered: None
) -> None:
    error = {"kind": "io_error", "message": "setup: no space", "rank": 1}
    prism = fake_prism(
        tmp_path / "prism.py", status="failed", error=error, code=4, semantics=False
    )
    flags = ("--prism-prefix", "env", "--tool-prefix", "local:2")
    code, doc = run_kit(tmp_path, COUNTS, *flags, prism=prism)
    assert (code, doc and (doc.verdict, doc.reason)) == (
        4,
        ("not_run", "prism run selftest.sleep failed: io_error: setup: no space"),
    )


@pytest.mark.parametrize(
    ("case", "worlds", "reason"),
    [
        (
            CONTENDED,
            ((2, 1),),
            (
                "prism run selftest.sleep ran 2 ranks on 1 node, and case "
                "selftest.sleep/contended needs at least 4 ranks on 1 node"
            ),
        ),
        (
            CROSS,
            ((1, 1),),
            (
                "prism run selftest.sleep ran 1 rank on 1 node, and case "
                "selftest.sleep/cross needs at least 1 rank on 2 nodes"
            ),
        ),
        (
            CONTENDED,
            ((8, 4), (4, 1)),
            "PRISM runs of one case ran 4 ranks on 1 node and 8 ranks on 4 nodes",
        ),
    ],
    ids=["too-few-ranks", "too-few-nodes", "two-worlds"],
)
def test_runs_must_have_the_cases_ranks(
    tmp_path: Path,
    registered: None,
    contended: None,
    case: OutcomeCase,
    worlds: tuple[tuple[int, int], ...],
    reason: str,
) -> None:
    """A PRISM run with fewer ranks or nodes than the case needs, or runs of one
    case on different ranks or nodes, fail the case, so its document never
    names a world it did not run on."""
    prism = fake_prism(tmp_path / "prism.py", worlds=worlds)
    # A 2-node case refuses local:<n>, and its first PRISM run fails it.
    tool = "env" if case.nodes == 2 else "local:4"
    flags = ("--prism-prefix", "env", "--tool-prefix", tool)
    code, doc = run_kit(tmp_path, case, *flags, prism=prism)
    assert doc is not None
    assert (code, doc.verdict, doc.reason) == (4, "not_run", reason)


@pytest.mark.parametrize(
    ("world", "code", "reason"),
    [
        (
            (4, 1),
            4,
            (
                "prism run swarm.publish ran 4 ranks on 1 node, and case "
                "swarm.publish/history needs exactly 3 ranks on 1 node"
            ),
        ),
        (
            (2, 1),
            4,
            (
                "prism run swarm.publish ran 2 ranks on 1 node, and case "
                "swarm.publish/history needs exactly 3 ranks on 1 node"
            ),
        ),
        ((3, 1), 3, "the prism sample could not be read: no key 'browse'"),
    ],
    ids=["more-ranks", "fewer-ranks", "its-ranks"],
)
def test_a_run_on_other_ranks_than_the_tool_store_fails_the_case(
    tmp_path: Path, world: tuple[int, int], code: int, reason: str
) -> None:
    """The tool of swarm.publish/history walks a store of the attempts that 2
    publishers keep beside 1 evaluator, so a PRISM run on 4 ranks, whose browse
    walks the attempts of 3 publishers, fails the case before its statistic is
    read, as one on 2 ranks does. A run on 3 ranks, with no --tool-prefix since its
    tool runs as one process, reaches the statistic, which the stand-in's record
    lacks."""
    tools = tmp_path / "tools"
    script(tools / "bin/hyperfine", "echo hyperfine 1.18.0")
    prism = fake_prism(tmp_path / "prism.py", worlds=(world,))
    flags = ("--prism-prefix", "env", "--tools-dir", str(tools))
    case = cases.CASES["swarm.publish/history"]
    got, doc = run_kit(tmp_path, case, *flags, prism=prism)
    assert doc is not None
    assert (got, doc.verdict, doc.reason) == (code, "not_run", reason)


def control_ignored(ctx: Ctx, control: bool) -> float:
    return tool_time(ctx, False)


def always_control(ctx: Ctx, control: bool) -> float:
    return tool_time(ctx, True)


@pytest.mark.parametrize(
    ("tool_stat", "flag", "code", "verdict"),
    [
        (tool_time, "--control", 0, "out_of_band"),
        (control_ignored, "--control", 5, "pass"),
        (always_control, None, 5, "out_of_band"),
        (always_control, "--aa", 0, "pass"),
    ],
    ids=["control-fails", "control-passes", "disagree", "aa"],
)
def test_exit_code_follows_the_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tool_stat: Any,
    flag: str | None,
    code: int,
    verdict: str,
) -> None:
    case = dataclasses.replace(TIMING, tool_stat=tool_stat)
    monkeypatch.setitem(cases.CASES, case.id, case)
    got, doc = run_kit(tmp_path, case, *[flag] if flag else [])
    assert (got, doc and doc.verdict) == (code, verdict)


def tool_hangs(ctx: Ctx, control: bool) -> float:
    ctx.run(["sleep", "5"])
    return 1.0


def test_failed_cleanup_keeps_the_first_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def busy(path: Path) -> None:
        raise OSError(errno.EBUSY, os.strerror(errno.EBUSY), str(path))

    monkeypatch.setattr(shutil, "rmtree", busy)
    monkeypatch.setattr(secrets, "token_hex", lambda n: "0a1b2c3d")
    monkeypatch.setattr(cases, "RUN_TIMEOUT_S", 0.2)
    case = dataclasses.replace(TIMING, tool_stat=tool_hangs)
    monkeypatch.setitem(cases.CASES, case.id, case)
    code, doc = run_kit(tmp_path, case, "--aa")
    run_dir = tmp_path / "target/xcheck-selftest.sleep_timing-0a1b2c3d"
    assert (code, doc and doc.reason) == (
        4,
        f"sleep 5 did not exit in 0.2 s; {run_dir}: Device or resource busy",
    )


def test_hung_run_ends_the_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cases, "RUN_TIMEOUT_S", 0.2)
    case = dataclasses.replace(TIMING, tool_stat=tool_hangs)
    monkeypatch.setitem(cases.CASES, case.id, case)
    code, doc = run_kit(tmp_path, case, "--aa")
    assert (code, doc and doc.reason) == (4, "sleep 5 did not exit in 0.2 s")
    prism = script(tmp_path / "prism.sh", "exec sleep 5")
    code, doc = run_kit(tmp_path, case, prism=str(prism))
    assert (code, doc and doc.reason) == (
        4,
        "prism run selftest.sleep did not exit in 0.2 s",
    )


def test_aa_runs_no_prism(tmp_path: Path, registered: None) -> None:
    code, doc = run_kit(tmp_path, TIMING, "--aa", prism="/nonexistent/prism")
    assert code == 0 and doc is not None
    assert (doc.mode, doc.run_ids, doc.source_digest) == ("aa", [], None)
    assert [s.value for s in doc.samples] == [1e6] * 24


def test_sample_starts_count_from_started_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = dataclasses.replace(TIMING, prepare=lambda ctx: time.sleep(0.2))
    monkeypatch.setitem(cases.CASES, case.id, case)
    _, doc = run_kit(tmp_path, case, "--aa")
    assert doc is not None and doc.samples[0].t_start_s >= 0.2


def keyerror(run: PrismRun) -> float:
    return float(run.raws["r0-nope"])


def bad_hyperfine(run: PrismRun) -> float:
    return hyperfine_times(run.raws["r0-sleep"])[0][0]


def tool_fails(ctx: Ctx, control: bool) -> float:
    ctx.run([ctx.tool, "-c", "echo boom >&2; exit 7"])
    return 1.0


def tool_fails_in_round_2(ctx: Ctx, control: bool) -> float:
    if len(list((ctx.out / "prism").glob("run-*"))) < 3:
        return tool_time(ctx, control)
    return tool_fails(ctx, control)


def prepare_fails(ctx: Ctx) -> None:
    (ctx.run_dir / "no/job.txt").write_text("")


@pytest.mark.parametrize(
    ("change", "prism", "code", "reason"),
    [
        (
            {"reference": "nosuchtool"},
            {},
            3,
            "nosuchtool not found in --tools-dir or on PATH",
        ),
        ({}, {"path": "/nonexistent/prism"}, 3, "prism not found; pass --prism"),
        (
            {"prism_stat": keyerror},
            {},
            3,
            "the prism sample could not be read: no key 'r0-nope'",
        ),
        (
            {"prism_stat": bad_hyperfine},
            {"raw": '{"schema_version": 3}'},
            3,
            (
                "the prism sample could not be read: "
                "hyperfine JSON schema_version 3 is neither 1 nor 2"
            ),
        ),
        (
            {"prism_stat": lambda run: 0.0},
            {},
            3,
            "time: round 0 prism sample is 0, not above 0",
        ),
        (
            {"tool_stat": tool_fails},
            {},
            4,
            f"{SH} -c 'echo boom >&2; exit 7' exited 7: boom",
        ),
        (
            {},
            {"status": "failed", "error": LATE, "code": 4},
            4,
            "prism run selftest.sleep exited 4: verify_mismatch: late",
        ),
        (
            {},
            {"show": False, "code": 2},
            4,
            "prism run selftest.sleep exited 2: prism: rank 0 setup start",
        ),
        (
            {},
            {"flags": ("--prism-prefix", "nosuchcmd")},
            4,
            "nosuchcmd could not start: No such file or directory",
        ),
        (
            {},
            {"flags": ("--tool-prefix", "nosuchcmd")},
            4,
            "nosuchcmd could not start: No such file or directory",
        ),
        (
            {},
            {"digests": ("3f1c9a20b7d4", "77aa01be9c3d")},
            4,
            "PRISM runs of one case came from builds 3f1c9a20b7d4 and 77aa01be9c3d",
        ),
        (
            {"tool_stat": tool_fails_in_round_2},
            {"digests": ("3f1c9a20b7d4", "77aa01be9c3d")},
            4,
            f"{SH} -c 'echo boom >&2; exit 7' exited 7: boom",
        ),
        (
            {},
            {"raw": "not json"},
            4,
            (
                "raw side file run-0-test/r0-sleep.json is not JSON: "
                "Expecting value: line 1 column 1 (char 0)"
            ),
        ),
        (
            {"prepare": prepare_fails},
            {},
            4,
            (
                "{target}/xcheck-selftest.sleep_timing-0a1b2c3d/no/job.txt: "
                "No such file or directory"
            ),
        ),
        (
            {},
            {"read_only": True},
            4,
            "{target}/xcheck-selftest.sleep_timing-0a1b2c3d: Permission denied",
        ),
    ],
    ids=[
        "no-tool",
        "no-prism",
        "unread",
        "unparsed",
        "zero",
        "tool-fails",
        "prism-fails",
        "no-record",
        "prism-cannot-start",
        "tool-cannot-start",
        "builds",
        "fails-after-builds",
        "raw-not-json",
        "prepare-fails",
        "read-only-target",
    ],
)
def test_unjudged_case_writes_its_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any],
    prism: dict[str, Any],
    code: int,
    reason: str,
) -> None:
    case = dataclasses.replace(TIMING, **change)
    monkeypatch.setitem(cases.CASES, case.id, case)
    monkeypatch.setattr(secrets, "token_hex", lambda n: "0a1b2c3d")
    target = tmp_path / "target"
    target.mkdir()
    if prism.pop("read_only", False):
        if os.geteuid() == 0:
            pytest.skip("root writes into every directory")
        target.chmod(0o555)
    path = prism.pop("path", None)
    flags = prism.pop("flags", ())
    got, doc = run_kit(
        tmp_path, case, *flags, prism=path or fake_prism(tmp_path / "prism.py", **prism)
    )
    reason = reason.replace("{target}", str(target))
    assert (got, doc and (doc.verdict, doc.reason, doc.result)) == (
        code,
        ("not_run", reason, None),
    )
    assert capsys.readouterr().err.splitlines()[-1] == f"xcheck: {reason}"
    assert list((tmp_path / "target").iterdir()) == []


def test_missing_fetched_tool_names_fetch_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = dataclasses.replace(TIMING, reference="fio")
    monkeypatch.setitem(cases.CASES, case.id, case)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    _, doc = run_kit(tmp_path, case)
    assert doc is not None and doc.reason == (
        "fio not found in --tools-dir or on PATH; "
        "tools/xcheck/fetch_tools.sh DIR installs it"
    )


def test_tool_on_the_target_is_noted(
    tmp_path: Path, registered: None, capsys: pytest.CaptureFixture[str]
) -> None:
    tools = tmp_path / "target/xt"
    script(tools / "bin/sh", f'exec {SH} "$@"')
    _, doc = run_kit(tmp_path, TIMING, "--tools-dir", str(tools))
    note = "sh runs from the target filesystem; its exec reads count in its samples"
    assert doc is not None and doc.tool.path == str(tools / "bin/sh")
    assert doc.notes == [note]
    assert f"xcheck: {note}" in capsys.readouterr().err.splitlines()


def test_tool_off_the_target_is_not_noted(
    tmp_path: Path, registered: None, capsys: pytest.CaptureFixture[str]
) -> None:
    shm = Path("/dev/shm")
    mountinfo = Path(MOUNTINFO).read_text()
    if not shm.is_dir() or mount_entry(mountinfo, str(shm)) == mount_entry(
        mountinfo, os.path.realpath(SH)
    ):
        pytest.skip("no /dev/shm on another mount than sh")
    target = Path(tempfile.mkdtemp(dir=shm))
    try:
        (tmp_path / "target").symlink_to(target)
        code, doc = run_kit(tmp_path, TIMING)
    finally:
        shutil.rmtree(target)
    assert (code, doc and doc.notes) == (0, [])
    assert "target filesystem" not in capsys.readouterr().err


RUN = ["run", TIMING.id, "--target", "T", "--out", "O"]
TWO_NODES = ["run", CROSS.id, "--target", "T", "--out", "O", "--prism-prefix", "srun"]
CONTEND = ["run", CONTENDED.id, "--target", "T", "--out", "O"]
FOUR_RANKS = (
    f"case {CONTENDED.id} needs at least 4 ranks; give --prism-prefix and "
    "--tool-prefix that start 4 of each, such as 'prism launch --ranks 4 --' and "
    "local:4"
)
LOCAL = (
    f"case {CROSS.id} needs 2 nodes; give --prism-prefix and --tool-prefix that "
    "start its ranks on 2 nodes, not local:<n>"
)
EXPORT = "--export must match ^[A-Za-z0-9_.-]{1,64}$"


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["run", "nosuch", *RUN[2:]], "unknown case nosuch; kit.py list names them"),
        ([*RUN[:3], "T/none", *RUN[4:]], "--target must be an existing directory"),
        ([*RUN[:5], "T/file"], "--out must be a directory"),
        ([*RUN, "--tools-dir", "T/file"], "--tools-dir must be a directory"),
        ([*RUN, "--export", "server:/vol"], EXPORT),
        ([*RUN, "--export", "a/b"], EXPORT),
        ([*RUN, "--aa", "--control"], "--aa and --control exclude each other"),
        ([*RUN, "--prism", ""], "--prism must name a command"),
        ([*RUN, "--prism-prefix", "'srun"], "--prism-prefix: No closing quotation"),
        ([*RUN, "--tool-prefix", "local:1"], "local:1 needs n from 2 to 256"),
        ([*RUN, "--tool-prefix", "local:257"], "local:257 needs n from 2 to 256"),
        ([*RUN, "--tool-prefix", "local:x"], "local:x needs n from 2 to 256"),
        (TWO_NODES, LOCAL),
        ([*TWO_NODES, "--tool-prefix", "local:2"], LOCAL),
        (
            [*TWO_NODES, "--tool-prefix", "srun", "--control"],
            f"case {CROSS.id} has no control",
        ),
        (CONTEND, FOUR_RANKS),
        ([*CONTEND, "--prism-prefix", "env"], FOUR_RANKS),
        ([*CONTEND, "--prism-prefix", "env", "--tool-prefix", "local:2"], FOUR_RANKS),
        (["list", "--bogus"], "unrecognized arguments: --bogus"),
    ],
)
def test_usage_errors(
    tmp_path: Path,
    registered: None,
    contended: None,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    message: str,
) -> None:
    (tmp_path / "T").mkdir()
    (tmp_path / "T/file").touch()
    argv = [str(tmp_path / a) if a.startswith(("T", "O")) else a for a in argv]
    assert kit.main(argv) == 2
    assert capsys.readouterr().err == f"xcheck: {message}\n"
    assert not (tmp_path / "O").exists()


GIVE = {
    "both": (
        "give --prism-prefix and --tool-prefix that start {n} of each, such as "
        "'prism launch --ranks {n} --' and local:{n}"
    ),
    "prism": "give a --prism-prefix that starts {n} ranks, such as "
    "'prism launch --ranks {n} --'",
}


@pytest.mark.parametrize(
    ("case_id", "rule", "ranks", "prefixes"),
    [
        ("coord.lock/flock", "at least", 2, "both"),
        ("swarm.board/held-writer-none", "at least", 2, "prism"),
        ("swarm.board/held-writer-fdatasync", "at least", 2, "prism"),
        ("swarm.board/held-writer-fsync", "at least", 2, "prism"),
        ("swarm.board/forum-same-size", "at least", 2, "both"),
        ("swarm.board/forum-shrink", "at least", 2, "both"),
        ("coord.visibility/events-nested-dirmtime", "at least", 2, "both"),
        ("swarm.publish/history", "exactly", 3, "prism"),
        ("swarm.publish/key_dirs", "exactly", 3, "prism"),
        ("swarm.publish/reap-holder", "at least", 2, "prism"),
        ("swarm.publish/blob-refresh", "at least", 2, "prism"),
    ],
)
def test_cases_refuse_too_few_ranks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    case_id: str,
    rule: str,
    ranks: int,
    prefixes: str,
) -> None:
    """Cases that need several ranks on one node refuse to run without the prefixes
    that start them. A case whose tool starts one copy per rank needs both, and one
    whose tool runs as one process needs only --prism-prefix."""
    target = tmp_path / "target"
    target.mkdir()
    out = tmp_path / "out"
    argv = ["run", case_id, "--target", str(target), "--out", str(out)]
    assert kit.main(argv) == 2
    assert capsys.readouterr().err == (
        f"xcheck: case {case_id} needs {rule} {ranks} ranks; "
        f"{GIVE[prefixes].format(n=ranks)}\n"
    )
    assert not out.exists()


@pytest.mark.parametrize(
    ("case_id", "copies"),
    [
        ("swarm.publish/history", 3),
        ("swarm.publish/key_dirs", 4),
        ("swarm.board/held-writer-fsync", 2),
        ("swarm.publish/reap-holder", 2),
        ("swarm.publish/blob-refresh", 2),
        ("agent.session/steady-lstat", 2),
        ("swarm.eventlog/seal", 4),
    ],
)
def test_one_process_tools_refuse_local_copies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case_id: str, copies: int
) -> None:
    """A case whose tool runs as one process refuses every local:<n>, its PRISM
    ranks included, before it makes any directory, since n copies of the tool
    would each do the whole tool's work at once."""
    target = tmp_path / "target"
    target.mkdir()
    out = tmp_path / "out"
    prism = fake_prism(tmp_path / "prism.py")
    argv = ["run", case_id, "--target", str(target), "--out", str(out)]
    flags = ["--prism", prism, "--prism-prefix", "env", "--tool-prefix"]
    assert kit.main([*argv, *flags, f"local:{copies}"]) == 2
    assert capsys.readouterr().err == (
        f"xcheck: case {case_id} runs its tool as one process, and local:{copies} "
        f"starts {copies} copies of it\n"
    )
    assert not out.exists()


HYPERFINE = """\
if [ "$1" = --version ]; then echo hyperfine 1.18.0; exit 0; fi
echo "copy=${XCHECK_ID:-none}" >> "${0%/*}/starts.log"
while [ "$#" -gt 1 ]; do
    if [ "$1" = --export-json ]; then out=$2; fi
    shift
done
printf '{"results": [{"times": [0.003, 0.003]}, {"times": [0.001, 0.001]}]}' > "$out"
"""
FIO = """\
if [ "$1" = --version ]; then echo fio-3.43; exit 0; fi
echo "copy=${XCHECK_ID:-none}" >> "${0%/*}/starts.log"
echo '{"jobs": [{"write": {"total_ios": 200, "clat_ns": {"mean": 100000}},
  "sync": {"total_ios": 200, "lat_ns": {"mean": 50000}}}]}'
"""


@pytest.mark.parametrize(
    ("case_id", "tool", "body"),
    [
        ("swarm.publish/history", "hyperfine", HYPERFINE),
        ("swarm.publish/blob-refresh", "hyperfine", HYPERFINE),
        ("swarm.board/held-writer-fsync", "fio", FIO),
    ],
)
def test_one_process_tools_run_once_per_sample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case_id: str,
    tool: str,
    body: str,
) -> None:
    """With a --prism-prefix alone, a case whose tool runs as one process starts
    one copy of the tool for each of the 24 samples of an --aa run, so each
    sample reads one hyperfine export or one fio document."""
    # blob-refresh lays out a 256 MiB attempt, which the stand-in never reads.
    case = dataclasses.replace(cases.CASES[case_id], prepare=lambda ctx: None)
    monkeypatch.setitem(cases.CASES, case_id, case)
    tools = tmp_path / "tools"
    script(tools / "bin" / tool, body)
    flags = ("--aa", "--prism-prefix", "env", "--tools-dir", str(tools))
    code, doc = run_kit(tmp_path, case, *flags)
    assert (code, doc and doc.verdict) == (0, "pass")
    starts = (tools / "bin/starts.log").read_text().splitlines()
    assert starts == ["copy=none"] * 24


def test_reap_holder_runs_one_script_per_sample(tmp_path: Path) -> None:
    """With a --prism-prefix alone, swarm.publish/reap-holder runs one
    reap_holder.sh for each of the 4 samples of an --aa run, so each sample
    counts the 8 removals of one script."""
    case = cases.CASES["swarm.publish/reap-holder"]
    code, doc = run_kit(tmp_path, case, "--aa", "--prism-prefix", "env")
    assert (code, doc and doc.verdict) == (0, "pass")
    assert doc is not None
    assert [s.value.n for s in doc.samples if isinstance(s.value, Count)] == [8] * 4


@pytest.mark.parametrize(
    ("out", "message"),
    [("T/file/out", "Not a directory"), ("O", "Permission denied")],
    ids=["cannot-create", "read-only"],
)
def test_out_must_be_writable(
    tmp_path: Path,
    registered: None,
    capsys: pytest.CaptureFixture[str],
    out: str,
    message: str,
) -> None:
    target = tmp_path / "T"
    target.mkdir()
    (target / "file").touch()
    if out == "O":
        if os.geteuid() == 0:
            pytest.skip("root writes into every directory")
        (tmp_path / "O").mkdir(mode=0o555)
    prism = fake_prism(tmp_path / "prism.py")
    argv = [*RUN[:3], str(target), "--out", str(tmp_path / out), "--prism", prism]
    assert kit.main([*argv, "--json"]) == 2
    printed = capsys.readouterr()
    error = f"--out {tmp_path / out}: {message}"
    assert json.loads(printed.out) == {"error": {"kind": "usage", "message": error}}
    assert printed.err == f"xcheck: {error}\n"
    assert [p.name for p in target.iterdir()] == ["file"]


def test_cleanup_failure_after_judging_fails_the_run(
    tmp_path: Path,
    registered: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def busy(path: Path) -> None:
        raise OSError(errno.EBUSY, os.strerror(errno.EBUSY), str(path))

    monkeypatch.setattr(shutil, "rmtree", busy)
    monkeypatch.setattr(secrets, "token_hex", lambda n: "0a1b2c3d")
    code, doc = run_kit(tmp_path, TIMING)
    run_dir = tmp_path / "target/xcheck-selftest.sleep_timing-0a1b2c3d"
    reason = f"{run_dir}: Device or resource busy"
    assert (code, doc and (doc.verdict, doc.reason, doc.result, len(doc.samples))) == (
        4,
        ("not_run", reason, None, 24),
    )
    assert capsys.readouterr().err.splitlines()[-1] == f"xcheck: {reason}"


def test_control_only_on_its_beds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    case = dataclasses.replace(TIMING, control_beds=("lustre", "nfs"))
    monkeypatch.setitem(cases.CASES, case.id, case)
    code, doc = run_kit(tmp_path, case, "--control")
    assert (code, doc) == (2, None)
    assert capsys.readouterr().err == (
        f"xcheck: case {case.id}: the control is valid on lustre, nfs only, "
        f"and the target is {fs_type(tmp_path)}\n"
    )


def test_usage_error_with_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert kit.main(["run", "nosuch", "--target", "T", "--out", "O", "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "usage",
            "message": "unknown case nosuch; kit.py list names them",
        }
    }


def test_list(registered: None, capsys: pytest.CaptureFixture[str]) -> None:
    assert kit.main(["list"]) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "selftest.sleep/timing  ratio  sh  1 node(s)",
        "selftest.sleep/counts  outcome  sh  1 node(s)",
    ]
    assert kit.main(["list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)["cases"]
    assert listed[-1] == {
        "id": "selftest.sleep/counts",
        "scenario": "selftest.sleep",
        "kind": "outcome",
        "reference": "sh",
        "nodes": 1,
        "statistic": "mean time of one sleep",
    }


def test_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fio = script(tmp_path / "bin/fio", "echo fio-3.43")
    digest = hashlib.sha256(fio.read_bytes()).hexdigest()
    (tmp_path / "tools.json").write_text(
        json.dumps([{"name": "fio", "sha256": digest}])
    )
    monkeypatch.setattr(tooling, "LICENSES", {"fio": "GPL-2.0", "nosuch": "MIT"})
    assert kit.main(["tools", "--tools-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"fio  fio-3.43  {fio}  GPL-2.0  pinned",
        "nosuch  missing",
    ]
    monkeypatch.setenv("XCHECK_TOOLS", str(tmp_path))
    assert kit.main(["tools", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["tools"][0]["origin"] == "pinned"


def test_pr_text(
    tmp_path: Path, registered: None, capsys: pytest.CaptureFixture[str]
) -> None:
    tools = tmp_path / "xt"
    version = (
        'if [ "$1" = --version ]; then echo "GNU bash, version 5.1.8(1)"; exit 0; fi'
    )
    script(tools / "bin/sh", f'{version}\nexec {SH} "$@"')
    run_kit(tmp_path, TIMING, "--tools-dir", str(tools))
    run_kit(tmp_path, TIMING, "--tools-dir", str(tools), "--control")
    run_kit(tmp_path, TIMING, "--tools-dir", str(tools), "--aa")
    capsys.readouterr()
    fs = fs_type(tmp_path)
    a, b, aa = (
        f"{tmp_path}/out/selftest.sleep_timing-{fs}{s}.json"
        for s in ("", "-control", "-aa")
    )
    c = f"{tmp_path}/out/selftest.sleep_timing-nfs.json"
    failed = f"{tmp_path}/failed-control.json"
    unjudged = {
        "fs_type": "nfs",
        "verdict": "not_run",
        "reason": "sh not found in --tools-dir or on PATH",
        "result": None,
        "tool": XcheckTool(name="sh", license="unknown", error="not found"),
    }
    doc = XcheckDocument.model_validate_json(Path(a).read_text())
    Path(c).write_text(doc.model_copy(update=unjudged).model_dump_json(by_alias=True))
    passed_control = doc.model_copy(update={"mode": "control"})
    Path(failed).write_text(passed_control.model_dump_json(by_alias=True))
    assert kit.main(["pr-text", a, b, c, aa, failed]) == 0
    assert capsys.readouterr().out == (
        "### B8\n\n"
        "Independent cross-checks (tools/xcheck, provisional bands), "
        "PRISM build 3f1c9a20b7d4:\n\n"
        "| case | fs | mode | reference | verdict | result |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        f"| selftest.sleep/timing | {fs} | compare | sh 5.1.8 (unknown, host) | pass | "
        "PRISM/sh 1.000, interval 1.000 to 1.000, band 0.9 to 1.1 (provisional) |\n"
        f"| selftest.sleep/timing | {fs} | control | sh 5.1.8 (unknown, host) | "
        "out_of_band | PRISM/sh 2.000, interval 2.000 to 2.000, band 0.9 to 1.1 "
        "(provisional) (control: expected) |\n"
        "| selftest.sleep/timing | nfs | compare | sh unknown (unknown, missing) | "
        "not_run | sh not found in --tools-dir or on PATH |\n"
        f"| selftest.sleep/timing | {fs} | aa | sh 5.1.8 (unknown, host) | pass | "
        "sh/sh 1.000, interval 1.000 to 1.000, band 0.9 to 1.1 (provisional) "
        "(A/A: expected) |\n"
        f"| selftest.sleep/timing | {fs} | control | sh 5.1.8 (unknown, host) | "
        "pass | PRISM/sh 1.000, interval 1.000 to 1.000, band 0.9 to 1.1 "
        "(provisional) (control: FAILED) |\n"
        f"\nFilesystems with a judged compare document: {fs}. "
        f"Documents: {a}, {b}, {c}, {aa}, {failed}.\n"
    )


def test_pr_text_without_a_judged_compare(
    tmp_path: Path, registered: None, capsys: pytest.CaptureFixture[str]
) -> None:
    run_kit(tmp_path, TIMING, "--aa")
    aa = f"{tmp_path}/out/selftest.sleep_timing-{fs_type(tmp_path)}-aa.json"
    capsys.readouterr()
    assert kit.main(["pr-text", aa]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[2] == (
        "Independent cross-checks (tools/xcheck, provisional bands), "
        "PRISM build unknown:"
    )
    assert out[-1] == (
        f"Filesystems with a judged compare document: none. Documents: {aa}."
    )


def test_pr_text_refuses(
    tmp_path: Path, registered: None, capsys: pytest.CaptureFixture[str]
) -> None:
    run_kit(tmp_path, TIMING)
    fs = fs_type(tmp_path)
    good = tmp_path / f"out/selftest.sleep_timing-{fs}.json"
    other = tmp_path / "other.json"
    doc = XcheckDocument.model_validate_json(good.read_text())
    other.write_text(
        doc.model_copy(update={"source_digest": "77aa01be9c3d"}).model_dump_json(
            by_alias=True
        )
    )
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"schema_version": 2, "run_id": "x"}))
    garbled = tmp_path / "garbled.json"
    garbled.write_text("{")
    capsys.readouterr()
    for argv, message in [
        (
            [good, other],
            (
                "documents come from builds 3f1c9a20b7d4 and 77aa01be9c3d; "
                "run each case on the PR head"
            ),
        ),
        ([record], f"{record}: schema: Field required"),
        (
            [garbled],
            f"{garbled}: Invalid JSON: EOF while parsing an object at line 1 column 1",
        ),
        (
            [tmp_path / "none.json"],
            f"{tmp_path}/none.json: cannot read: No such file or directory",
        ),
    ]:
        assert kit.main(["pr-text", *map(str, argv)]) == 2
        assert capsys.readouterr().err == f"xcheck: {message}\n"


def test_kit_runs_as_script() -> None:
    done = subprocess.run(
        [sys.executable, "tools/xcheck/kit.py", "list", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    listed = json.loads(done.stdout)["cases"]
    assert [c["id"] for c in listed] == list(cases.CASES)


FETCH = ROOT / "tools/xcheck/fetch_tools.sh"


HYPERFINE_PINS = {
    "x86_64": "38e59087bd65520930a13cf513d8a493b7043741e8ad62349a8a9929eb61bc5c",
    "aarch64": "f0591c2cb8f66f2d2624d23979cf96dc99a67cb935f9925c82b9a4e3ffe5b2e1",
}


@pytest.mark.skipif(
    platform.machine() not in HYPERFINE_PINS, reason="no pinned hyperfine build"
)
def test_fetch_tools_refuses_a_missing_or_bad_file(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    arch = platform.machine()
    name = f"hyperfine-v2.0.0-{arch}-unknown-linux-musl.tar.gz"
    argv = [str(tmp_path / "xt"), "--offline", str(src), "--only", "hyperfine"]
    done = subprocess.run(
        ["bash", str(FETCH), *argv], capture_output=True, text=True, check=False
    )
    assert (done.returncode, done.stderr) == (
        3,
        f"fetch_tools.sh: {src} has no {name}\n",
    )
    (src / name).write_bytes(b"not the release")
    done = subprocess.run(
        ["bash", str(FETCH), *argv], capture_output=True, text=True, check=False
    )
    digest = hashlib.sha256(b"not the release").hexdigest()
    pin = HYPERFINE_PINS[arch]
    assert (done.returncode, done.stderr) == (
        1,
        f"fetch_tools.sh: sha256 of {name} is {digest}, expected {pin}\n",
    )
    assert list((tmp_path / "xt/dl").iterdir()) == []


@pytest.mark.parametrize(
    ("argv", "path", "code", "stderr"),
    [
        (
            ["--only", "dd"],
            None,
            2,
            "usage: fetch_tools.sh DIR [--offline SRCDIR] [--only hyperfine|fio]",
        ),
        (
            ["--only", "fio"],
            "",
            3,
            "fetch_tools.sh: fio needs tar, which is not on PATH",
        ),
    ],
    ids=["usage", "missing-command"],
)
def test_fetch_tools_refusals(
    tmp_path: Path, argv: list[str], path: str | None, code: int, stderr: str
) -> None:
    env = None if path is None else {"PATH": path}
    done = subprocess.run(
        ["/bin/bash", str(FETCH), str(tmp_path / "xt"), *argv],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert (done.returncode, done.stderr) == (code, f"{stderr}\n")
    assert not (tmp_path / "xt").exists()


@pytest.mark.parametrize(
    ("compiler", "cc", "stderr"),
    [
        (None, None, "fio needs gcc or clang on PATH, or CC set"),
        ("gcc", None, "fio needs make, which is not on PATH"),
        ("clang", None, "fio needs make, which is not on PATH"),
        (None, "/opt/cc", "fio needs make, which is not on PATH"),
    ],
    ids=["none", "gcc", "clang", "CC"],
)
def test_fetch_tools_needs_a_compiler(
    tmp_path: Path, compiler: str | None, cc: str | None, stderr: str
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("tar", "sha256sum"):
        (bin_dir / name).symlink_to(str(shutil.which(name)))
    if compiler is not None:
        script(bin_dir / compiler, "exit 0")
    env = {"PATH": str(bin_dir)} | ({"CC": cc} if cc else {})
    argv = [str(tmp_path / "xt"), "--offline", str(tmp_path), "--only", "fio"]
    done = subprocess.run(
        ["/bin/bash", str(FETCH), *argv],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert (done.returncode, done.stderr) == (3, f"fetch_tools.sh: {stderr}\n")
