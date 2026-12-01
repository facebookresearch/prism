# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every console command with shown output in README.md and docs/*.md has one `CENSUS`
row, which names the check of that output or the reason it varies. The shown output of
each command whose row names this module matches what the CLI prints or writes."""

import ast
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

from prism_bench.cli import main

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "examples/plans/local-smoke.yaml"
SLURM = ROOT / "sites/slurm.yaml"
RATE = ROOT / "tests/fixtures/records/rate-10gbps.json"

GUIDES = "docs/guides.md"
QUICKSTART = "docs/quickstart.md"
SITE_PROFILES = "docs/site-profiles.md"
START_HERE = "docs/start-here.md"
HERE = "tests/unit/test_doc_examples.py"
QUICKSTART_CHECKS = "tests/unit/test_docs_quickstart.py"
START_HERE_CHECKER = "tools/check_start_here.py"

VERSION = "prism --version"
VALIDATE = "prism plan validate plan.yaml"
EXPAND_COUNT = "prism plan expand plan.yaml --out demo --json > expand.json; jq '.jobs | length' expand.json"
REPORT_LISTING = "prism report demo/records --plan plan.yaml --out demo/dash > /dev/null; ls demo/dash"
SITE_MANIFEST = "jq -c '{site, manifest, jobs: (.jobs | length)}' expand.json"
GUIDE_OUT = "/tmp/prism-site/out"
LAUNCH_JOB = "jobs/88ee3ff5c73a/launch.sh"
LAUNCH_SCRIPT = f"cat {GUIDE_OUT}/{LAUNCH_JOB}"
PROFILE_OUT = "/tmp/prism-out"
FIRST_JOB = (
    "prism plan expand examples/plans/local-smoke.yaml --site sites/slurm.yaml "
    f"--out {PROFILE_OUT} --json | jq -c '.jobs[0]'"
)

CENSUS = {
    "README.md": (
        (
            "prism run selftest.sleep --target /tmp --out out",
            "varies: run id and rates",
        ),
        ("prism report out", "varies: measured rates and mount facts"),
    ),
    GUIDES: (
        (
            "prism env --target /tmp/beds/ext4 --json | jq -c '.target | del(.capabilities)'",
            "varies: host mount facts and free space",
        ),
        (
            "prism env --target /tmp/beds/ext4 --json | jq -c .target.capabilities.facts.reflink",
            "varies: host mount capabilities",
        ),
        (
            "prism env --target /tmp/beds/xfs --json | jq -c .target.capabilities.facts.reflink",
            "varies: host mount capabilities",
        ),
        (
            "prism selfcheck --target /tmp/prism-demo --json > selfcheck.json; echo $?",
            "varies: verdict depends on measured rates",
        ),
        (
            "jq 'del(.checks[] | .samples, .ratios, .order, .sample_detail, .shapes)' selfcheck.json",
            "varies: measured rates, ratios, and verdict",
        ),
        (
            "jq -c '.checks[0].shapes.prism' selfcheck.json",
            "varies: file size depends on free space",
        ),
        (
            "jq -c '.checks[0] | .order[:4], (.ratios.fio[:4] | map(. * 1000 | round / 1000))' selfcheck.json",
            "varies: measured ratios",
        ),
        (
            "jq -c '.checks[0].sample_detail[:3][]' selfcheck.json",
            "varies: measured rates and timings",
        ),
        (
            "prism env --target \"$M\" --json | jq -c '.target | {fs_type, free_bytes, direct_io_supported}'",
            "varies: host mount facts and free space",
        ),
        (
            (
                'prism selfcheck --target "$M" --json > selfcheck.json; echo "exit=$?"; '
                "jq -c '.verdict // .error.message' selfcheck.json"
            ),
            "varies: verdict depends on measured rates",
        ),
        (VALIDATE, f"{HERE}::test_guide_plan_validation_matches_cli"),
        (EXPAND_COUNT, f"{HERE}::test_guide_expansion_job_count_matches_cli"),
        (
            "prism report demo/records --plan plan.yaml",
            "varies: measured rates and verdict",
        ),
        (REPORT_LISTING, f"{HERE}::test_guide_report_lists_the_files_written"),
        (SITE_MANIFEST, f"{HERE}::test_guide_slurm_manifest_matches_cli"),
        (LAUNCH_SCRIPT, f"{HERE}::test_guide_slurm_launch_script_matches_cli"),
        (
            "prism remote deploy --site sites/c1.yaml --json",
            "varies: bundle digest, platform, and path",
        ),
    ),
    QUICKSTART: (
        (
            (
                "prism run selftest.sleep --target /tmp/prism-quickstart --set bytes_per_op=4KiB --out out --json | "
                "jq -c '{run_id, status, phase: (.phases[-1] | {kind, ops, bytes, wall_ns, throughput_bps, "
                "ops_per_s, p50_ns: .latency.p50_ns, p99_ns: .latency.p99_ns, timing_quality})}'"
            ),
            "varies: run id and timings",
        ),
        (VERSION, f"{HERE}::test_quickstart_version_matches_cli"),
        (
            "prism list --json | jq -c '.scenarios[:2] | map(.name)'",
            f"{QUICKSTART_CHECKS}::test_shown_scenario_names_match_list",
        ),
        (
            "prism list --json | jq -c '.scenarios[0] | keys'",
            f"{QUICKSTART_CHECKS}::test_shown_entry_keys_match_list",
        ),
        (
            "prism describe selftest.sleep --json | jq -c '.phases'",
            f"{QUICKSTART_CHECKS}::test_shown_phases_match_describe",
        ),
        (
            "prism schema record | jq -c '.properties | keys'",
            f"{QUICKSTART_CHECKS}::test_shown_record_keys_are_the_schema_keys",
        ),
        (
            "prism list --bogus --json; echo rc=$?",
            f"{QUICKSTART_CHECKS}::test_shown_usage_error_matches_list",
        ),
        (
            (
                "prism launch --ranks 4 -- prism env --calibrate --json 2>/dev/null | "
                "jq -c '{context: (.context | del(.job_token)), timing}'"
            ),
            "varies: port and timings",
        ),
    ),
    "docs/remote.md": (
        (
            "prism remote deploy --site sites/c1.yaml --json",
            "varies: bundle digest, platform, and path",
        ),
    ),
    SITE_PROFILES: ((FIRST_JOB, f"{HERE}::test_site_profile_first_job_matches_cli"),),
    START_HERE: (
        (VERSION, START_HERE_CHECKER),
        (
            "prism run metadata.create --target /tmp/prism-start/data --set duration_s=2 --out runs/one",
            START_HERE_CHECKER,
        ),
        ("prism report runs/one --out reports/one", START_HERE_CHECKER),
        ("ls reports/one", START_HERE_CHECKER),
        (VALIDATE, START_HERE_CHECKER),
        ("prism site init --out site.yaml --answers answers.yaml", START_HERE_CHECKER),
        (
            "prism remote submit --site site.yaml --plan plan.yaml --campaign campaigns/first --max-node-hours 2",
            START_HERE_CHECKER,
        ),
        (
            "prism remote follow --campaign campaigns/first --report-out reports/first",
            START_HERE_CHECKER,
        ),
        ("ls reports/first", START_HERE_CHECKER),
        (
            "prism report --run first=campaigns/first/records --run second=campaigns/second/records --out reports/compare",
            START_HERE_CHECKER,
        ),
        (
            "grep -o 'run.html?run=[a-z0-9-]*' reports/compare/explorer/index.html",
            START_HERE_CHECKER,
        ),
    ),
    "docs/walkthroughs.md": (
        (
            (
                "prism run metadata.create --target /tmp/beds/ext4 --set files_per_rank=10000 --out out --json | "
                "jq -c '{status, ops: .phases[-1].ops, bytes: .phases[-1].bytes, ops_per_s: .phases[-1].ops_per_s}'"
            ),
            "varies: measured op rate",
        ),
        (
            (
                "prism run metadata.list --target /tmp/beds/ext4 --set files_per_rank=1000 --set listings=20 "
                "--set stat_entries=true --set duration_s=null --out out --json | "
                "jq -c '{status, ops: .phases[-1].ops, ops_per_s: .phases[-1].ops_per_s, p50_ns: .phases[-1].latency.p50_ns}'"
            ),
            "varies: measured rate and latency",
        ),
        (
            "prism run data.write --target /tmp/beds/ext4 --set file_size=64MiB --set files_per_rank=4 --out out",
            "varies: run id and rates",
        ),
        (
            (
                "prism run data.read --target /tmp/beds/ext4 --set dataset_dir=/tmp/beds/ext4/prism-data-data.write-20261019T192740Z-81045c95 "
                "--set file_size=64MiB --set files_per_rank=4 --out out"
            ),
            "varies: run id and rates",
        ),
        (
            (
                "prism run fio.job --target /tmp/beds/ext4 --set job=tiny --out out --json | "
                "jq -c '[.phases[] | {name, throughput_bps, p99_ns: .latency.p99_ns}]'"
            ),
            "varies: measured rates and latencies",
        ),
        (
            (
                "jq -c '.phases[4].directions | map_values({ops_per_s, p99_ns: .latency.p99_ns})' "
                "out/fio.job-20261019T203143Z-85be4d78.json"
            ),
            "varies: measured rates and latencies",
        ),
        (
            (
                "prism run workflow.tar --target /tmp/beds/ext4 --set num_files=1024 --set total_bytes=64MiB "
                "--set size_distribution=fixed --out out --json | "
                "jq -c '{status, phase: (.phases[-1] | {name, kind, ops, bytes, wall_ns, throughput_bps, p50_ns: .latency.p50_ns})}'"
            ),
            "varies: measured rate and latency",
        ),
        (
            (
                "prism run workflow.git_clone --target /tmp/beds/ext4 --set num_files=1024 --set total_bytes=64MiB "
                "--set size_distribution=fixed --out out --json | "
                "jq -c '{status, phase: (.phases[-1] | {name, kind, ops, bytes, wall_ns, throughput_bps, p50_ns: .latency.p50_ns})}'"
            ),
            "varies: measured rate and latency",
        ),
        (
            (
                "prism run workflow.python_import --target /tmp/beds/ext4 --out out --json | "
                "jq -c '{status, phase: (.phases[-1] | {name, kind, ops, bytes, ops_per_s, p50_ns: .latency.p50_ns})}'"
            ),
            "varies: measured rate and latency",
        ),
        (
            (
                "prism run checkpoint.torch_save --target /tmp/beds/btrfs --set keep=true --out out --json | "
                "jq -c '{status, phase: (.phases[-1] | {name, kind, ops, bytes, logical_bytes, wall_ns, throughput_bps, "
                "p50_ns: .latency.p50_ns, max_ns: .latency.max_ns})}'"
            ),
            "varies: measured rate and latencies",
        ),
        (
            (
                "prism run checkpoint.torch_load --target /tmp/beds/btrfs --set checkpoint_dir=/tmp/beds/btrfs/prism-checkpoint/<run_id>/ckpt-0 "
                "--set events=1 --out out --json | "
                "jq -c '{status, phase: (.phases[-1] | {name, kind, cache, ops, bytes, logical_bytes, wall_ns, throughput_bps})}'"
            ),
            "varies: measured rate and timing",
        ),
        (
            (
                "prism run checkpoint.torch_load --target /tmp/beds/btrfs --out out --json | "
                "jq -c '{status, phase: (.phases[-1] | {name, cache, ops, bytes, wall_ns, p50_ns: .latency.p50_ns, max_ns: .latency.max_ns})}'"
            ),
            "varies: measured rate and timing",
        ),
    ),
}

FENCE = re.compile(r"([ \t]*)(`{3,}|~{3,})(.*)")


def _console_examples(text: str) -> Iterator[tuple[str, list[str]]]:
    fence = indent = ""
    console = False
    command: str | None = None
    shown: list[str] = []
    for line in text.splitlines():
        marker = FENCE.fullmatch(line)
        if not fence:
            if marker:
                indent, fence, info = marker.groups()
                console = fence.startswith("`") and info.strip() == "console"
            continue
        if marker and marker[2].startswith(fence) and not marker[3].strip():
            fence = ""
            if command is not None:
                yield command, shown
                command, shown = None, []
        elif console:
            line = line.removeprefix(indent)
            if command is not None and command.endswith("\\"):
                command += "\n" + line
            elif line.startswith("$ "):
                if command is not None:
                    yield command, shown
                command, shown = line[2:], []
            elif command is not None:
                shown.append(line)
    if command is not None:
        yield command, shown


def _shown(page: str, command: str) -> list[str]:
    (shown,) = (
        output
        for text, output in _console_examples((ROOT / page).read_text(encoding="utf-8"))
        if text == command
    )
    return shown


def test_every_console_example_is_classified() -> None:
    pages = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    present = Counter(
        (page.relative_to(ROOT).as_posix(), command)
        for page in pages
        for command, shown in _console_examples(page.read_text(encoding="utf-8"))
        if shown
    )
    classified = Counter(
        (page, command) for page, rows in CENSUS.items() for command, _ in rows
    )
    assert present == classified, (
        f"Unclassified console commands: {list((present - classified).elements())}\n"
        f"Census rows without shown output: {list((classified - present).elements())}"
    )

    functions: dict[str, set[str]] = {}
    for page, rows in CENSUS.items():
        for command, checker in rows:
            row = (page, command, checker)
            if (
                checker.startswith("varies: ")
                and checker.removeprefix("varies: ").strip()
            ):
                continue
            if checker == START_HERE_CHECKER:
                assert page == START_HERE, row
                continue
            module, sep, function = checker.partition("::")
            path = ROOT / module
            assert sep and path.is_file(), row
            if module not in functions:
                functions[module] = {
                    node.name
                    for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name.startswith("test_")
                }
            assert function in functions[module], row


@pytest.fixture
def smoke_plan(tmp_path: Path) -> Path:
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        SMOKE.read_text(encoding="utf-8").replace("/tmp/prism-smoke", str(tmp_path)),
        encoding="utf-8",
    )
    return plan


def _prism(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    code = main(argv)
    captured = capsys.readouterr()
    assert code == 0, (argv, code, captured)
    return captured.out


def _expand_slurm(capsys: pytest.CaptureFixture[str], out: Path) -> str:
    return _prism(
        capsys,
        "plan",
        "expand",
        str(SMOKE),
        "--site",
        str(SLURM),
        "--out",
        str(out),
        "--json",
    )


def test_quickstart_version_matches_cli(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.splitlines() == _shown(QUICKSTART, VERSION)


def test_guide_plan_validation_matches_cli(
    smoke_plan: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = _prism(capsys, "plan", "validate", str(smoke_plan))
    assert text.splitlines() == _shown(GUIDES, VALIDATE)


def test_guide_expansion_job_count_matches_cli(
    smoke_plan: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = _prism(
        capsys,
        "plan",
        "expand",
        str(smoke_plan),
        "--out",
        str(tmp_path / "demo"),
        "--json",
    )
    assert [str(len(json.loads(text)["jobs"]))] == _shown(GUIDES, EXPAND_COUNT)


def test_guide_report_lists_the_files_written(smoke_plan: Path, tmp_path: Path) -> None:
    out = tmp_path / "dash"
    main(["report", str(RATE), "--plan", str(smoke_plan), "--out", str(out)])
    assert sorted(os.listdir(out)) == _shown(GUIDES, REPORT_LISTING)


def test_guide_slurm_manifest_matches_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    doc = json.loads(_expand_slurm(capsys, out))
    projected = {
        "site": doc["site"],
        "manifest": doc["manifest"],
        "jobs": len(doc["jobs"]),
    }
    line = json.dumps(projected, separators=(",", ":")).replace(str(out), GUIDE_OUT)
    assert [line] == _shown(GUIDES, SITE_MANIFEST)


def test_guide_slurm_launch_script_matches_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    _expand_slurm(capsys, out)
    text = (out / LAUNCH_JOB).read_text(encoding="utf-8").replace(str(out), GUIDE_OUT)
    assert text.splitlines() == _shown(GUIDES, LAUNCH_SCRIPT)


def test_site_profile_first_job_matches_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    first_job = json.loads(_expand_slurm(capsys, out))["jobs"][0]
    line = json.dumps(first_job, separators=(",", ":")).replace(str(out), PROFILE_OUT)
    assert [line] == _shown(SITE_PROFILES, FIRST_JOB)
