# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism plan validate` and `prism plan expand`: the summary, the job files, the
JSON listing, the error documents, the dataset sizes of the directory-scan
example plan, the plan that `--profile quick` checks and expands, and the YAML
reader under them, which refuses a key named twice in one mapping, reads an explicit
key over a merged one, and refuses a value that its int, float, bool, or timestamp
tag cannot build."""

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from yaml import MappingNode

from prism_bench import errors
from prism_bench.cli import main
from prism_bench.errors import ErrorKind, UsageError, load_yaml, yaml_loader
from prism_bench.plan import JobSpec, expand
from prism_bench.plan.expand import load_plan
from prism_bench.scenarios import load_scenario

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
SMOKE = PACKAGE_ROOT / "examples" / "plans" / "local-smoke.yaml"
SCAN_SCALING = PACKAGE_ROOT / "examples" / "plans" / "dir-scan-scaling.yaml"
LOCAL_SITE = PACKAGE_ROOT / "sites" / "local.yaml"


@pytest.mark.parametrize(
    ("plan", "code", "doc"),
    [
        pytest.param(
            SMOKE,
            0,
            {"valid": True, "plan": "local-smoke", "jobs": 18, "criteria": 3},
            id="local-smoke",
        ),
        pytest.param(
            SCAN_SCALING,
            0,
            {"valid": True, "plan": "dir-scan-scaling", "jobs": 45, "criteria": 0},
            id="dir-scan-scaling",
        ),
        pytest.param(
            PACKAGE_ROOT / "examples" / "plans" / "capacity-fleet.yaml",
            0,
            {"valid": True, "plan": "capacity-fleet", "jobs": 48, "criteria": 0},
            id="capacity-fleet",
        ),
        pytest.param(
            PACKAGE_ROOT / "examples" / "plans" / "a2a-messaging.yaml",
            0,
            {"valid": True, "plan": "a2a-messaging", "jobs": 83, "criteria": 0},
            id="a2a-messaging",
        ),
        pytest.param(
            PACKAGE_ROOT / "examples" / "plans" / "agent-home.yaml",
            0,
            {"valid": True, "plan": "agent-home", "jobs": 90, "criteria": 0},
            id="agent-home",
        ),
        pytest.param(
            PACKAGE_ROOT / "examples" / "plans" / "trajectory-store.yaml",
            0,
            {"valid": True, "plan": "trajectory-store", "jobs": 70, "criteria": 0},
            id="trajectory-store",
        ),
        pytest.param(
            PACKAGE_ROOT / "examples" / "plans" / "capacity-tools.yaml",
            0,
            {"valid": True, "plan": "capacity-tools", "jobs": 114, "criteria": 0},
            id="capacity-tools",
        ),
        pytest.param(
            PACKAGE_ROOT / "examples" / "plans" / "agent-tools-herds.yaml",
            0,
            {"valid": True, "plan": "agent-tools-herds", "jobs": 24, "criteria": 0},
            id="agent-tools-herds",
        ),
        pytest.param(
            PACKAGE_ROOT / "tests" / "fixtures" / "plans" / "unknown-scenario.yaml",
            2,
            {
                "error": {
                    "kind": "validation",
                    "message": "plan has 1 error",
                    "rank": None,
                    "details": [
                        {
                            "loc": "jobs[0].scenario",
                            "msg": "unknown scenario 'metadata.creat'",
                        }
                    ],
                }
            },
            id="unknown-scenario",
        ),
    ],
)
def test_validate_doc(
    plan: Path, code: int, doc: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["plan", "validate", str(plan), "--json"]) == code
    assert json.loads(capsys.readouterr().out) == doc


def test_validate_refuses_a_plan_that_is_not_utf8(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "plan.yaml"
    plan = b"# caf\xc3\xa9\n" + SMOKE.read_bytes()
    argv = ["plan", "validate", str(path), "--json"]
    path.write_bytes(plan)
    assert (main(argv), json.loads(capsys.readouterr().out)) == (
        0,
        {"valid": True, "plan": "local-smoke", "jobs": 18, "criteria": 3},
    )
    path.write_bytes(plan.replace(b"\xc3\xa9", b"\xe9", 1))
    assert (main(argv), json.loads(capsys.readouterr().out)) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": (
                    f"{path} is not YAML: 'utf-8' codec can't decode byte 0xe9 "
                    "in position 5: invalid continuation byte"
                ),
                "rank": None,
                "details": [],
            }
        },
    )


def test_scan_scaling_dirs_cover_fresh_scans() -> None:
    """Each `fresh` list job of the directory-scan recipe has a directory for every
    scan of the job under `shared` and of its busiest rank under `per_rank`, so no
    cell exits 2 at setup. The numbers are the ones docs/studying-performance.md
    works out: 120 or 600 scans at 2 or 10 scans/s for 60 s, over 16 ranks."""
    cls = load_scenario("metadata.list")
    cells = set()
    for job in expand(load_plan(SCAN_SCALING), require_paths=False):
        spec = job.spec
        if spec.scenario != "metadata.list":
            continue
        params = cls.Params.model_validate(spec.params)
        scans = cls().phases(params)[0].iterations
        if params.layout == "per_rank":
            scans = len(range(0, scans, spec.ranks))
        cells.add((params.layout, params.fresh, scans, params.dirs))
    assert cells == {
        ("shared", True, 120, 600),
        ("shared", True, 600, 600),
        ("per_rank", True, 8, 38),
        ("per_rank", True, 38, 38),
    }


@pytest.mark.parametrize(
    ("text", "loc", "msg", "line"),
    [
        pytest.param(
            SMOKE.read_text().replace("aggregate: median", "aggregate: mean", 1),
            "criteria[0].aggregate",
            "Input should be 'min', 'median' or 'max'",
            "criteria[0].aggregate: Input should be 'min', 'median' or 'max'",
            id="field",
        ),
        pytest.param(
            SMOKE.read_text().replace("unit: ops/s", "unit: ops/s\n    plane: storage"),
            "criteria[0].plane",
            "Input should be 'workspace', 'environment', 'record', 'coordination', "
            "'artifact' or 'lifecycle'",
            "criteria[0].plane: Input should be 'workspace', 'environment', "
            "'record', 'coordination', 'artifact' or 'lifecycle'",
            id="plane",
        ),
        pytest.param(
            SMOKE.read_text().replace("value: 1000", "value: .nan", 1),
            "criteria[0].value",
            "Input should be a finite number",
            "criteria[0].value: Input should be a finite number",
            id="nan-bound",
        ),
        pytest.param(
            SMOKE.read_text().replace(
                "unit: ops/s", "unit: ops/s\n    compare: difference"
            ),
            "criteria[0].compare",
            "compare difference needs baseline_target",
            "criteria[0].compare: compare difference needs baseline_target",
            id="difference-without-baseline",
        ),
        pytest.param(
            "",
            "",
            "Input should be a valid dictionary or instance of QualificationPlan",
            "Input should be a valid dictionary or instance of QualificationPlan",
            id="empty-file",
        ),
    ],
)
def test_validate_schema_error(
    text: str,
    loc: str,
    msg: str,
    line: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "plan.yaml"
    path.write_text(text)
    assert main(["plan", "validate", str(path), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": "plan has 1 error",
            "rank": None,
            "details": [{"loc": loc, "msg": msg}],
        }
    }
    assert main(["plan", "validate", str(path)]) == 2
    assert capsys.readouterr().err == f"{line}\nprism: error: plan has 1 error\n"


@pytest.mark.parametrize(
    ("neighbor", "detail"),
    [
        pytest.param(
            "{ranks: 1, scenario: data.write, params: {bogus: 1}}",
            {
                "loc": "jobs[0].neighbor.params.bogus",
                "msg": "unknown parameter 'bogus' for data.write",
            },
            id="params",
        ),
        pytest.param(
            "{ranks: 2, scenario: data.write}",
            {"loc": "jobs[0].neighbor", "msg": "neighbor.ranks must be below ranks"},
            id="job-rule",
        ),
    ],
)
def test_validate_neighbor_on_null_target(
    neighbor: str,
    detail: dict[str, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A target with no path and no site still gets the neighbor's checks, the
    runner's job rules among them."""
    path = tmp_path / "plan.yaml"
    path.write_text(
        "schema: prism.plan/v1\nname: t\nintent: t\ntargets: {scratch: null}\n"
        "jobs:\n  - {name: v, scenario: metadata.create, target: scratch, ranks: 2,\n"
        f"     params: {{duration_s: 1}}, neighbor: {neighbor}}}\n"
    )
    assert main(["plan", "validate", str(path), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": "plan has 1 error",
            "rank": None,
            "details": [detail],
        }
    }


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        pytest.param(
            "defaults:\n",
            "  scratch: /mnt/prism-other\ndefaults:\n",
            "found key 'scratch' twice\n"
            '  in "<unicode string>", line 8, column 3:\n'
            "      scratch: /mnt/prism-other\n"
            "      ^",
            id="target",
        ),
        pytest.param(
            "      files_per_rank: 10000\n",
            "      files_per_rank: 10000\n      files_per_rank: 10\n",
            "found key 'files_per_rank' twice\n"
            '  in "<unicode string>", line 16, column 7:\n'
            "          files_per_rank: 10\n"
            "          ^",
            id="param",
        ),
    ],
)
def test_validate_refuses_a_key_named_twice(
    old: str, new: str, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """YAML allows each key once in a mapping, and a YAML reader keeps the last of
    two, so a plan that names a target or a param twice would run the second
    value. `plan validate` refuses it, naming the key and the line of its second
    entry."""
    text = SMOKE.read_text()
    assert old in text
    path = tmp_path / "plan.yaml"
    path.write_text(text.replace(old, new, 1))
    assert main(["plan", "validate", str(path), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": f"{path} is not YAML: {message}",
            "rank": None,
            "details": [],
        }
    }


@pytest.mark.parametrize("deep", ["plan", "site"])
def test_validate_refuses_yaml_nested_too_deep(
    deep: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A plan or a site profile nested deeper than the YAML reader can go fails
    validation and names the file, where both files as written validate."""
    files = {"plan": tmp_path / "plan.yaml", "site": tmp_path / "site.yaml"}
    files["plan"].write_bytes(SMOKE.read_bytes())
    files["site"].write_bytes(LOCAL_SITE.read_bytes())
    argv = ["plan", "validate", str(files["plan"]), "--site", str(files["site"])]
    assert main([*argv, "--json"]) == 0
    capsys.readouterr()
    files[deep].write_bytes(b"{a: " * 10_000 + b"1" + b"}" * 10_000)
    assert (main([*argv, "--json"]), json.loads(capsys.readouterr().out)) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": f"{files[deep]} is not YAML: nested too deep",
                "rank": None,
                "details": [],
            }
        },
    )


@pytest.mark.parametrize(
    ("text", "problem", "line", "column"),
    [
        pytest.param(
            "a: !!int abc\n",
            "int value: invalid literal for int() with base 10: 'abc'",
            1,
            4,
            id="int_tag_bad",
        ),
        pytest.param(
            "a: !!float abc\n",
            "float value: could not convert string to float: 'abc'",
            1,
            4,
            id="float_tag_bad",
        ),
        pytest.param(
            "a: !!bool maybe\n", "bool value: 'maybe'", 1, 4, id="bool_tag_bad"
        ),
        pytest.param(
            "a: !!timestamp abc\n",
            "timestamp value: 'NoneType' object has no attribute 'groupdict'",
            1,
            4,
            id="timestamp_tag_bad",
        ),
        pytest.param(
            "a: 2026-13-45\n",
            "timestamp value: month must be in 1..12",
            1,
            4,
            id="timestamp_range",
        ),
        pytest.param(
            "a: !!timestamp 2026-02-30\n",
            "timestamp value: day is out of range for month",
            1,
            4,
            id="timestamp_tag_range",
        ),
        pytest.param(
            "a: " + "1" * 5000 + "\n",
            "int value: Exceeds the limit (4300",
            1,
            4,
            id="big_int_plain",
        ),
        pytest.param(
            "!!int abc: x\n",
            "int value: invalid literal for int() with base 10: 'abc'",
            1,
            1,
            id="int_key_bad_tag",
        ),
        pytest.param(
            "a: !!int ''\n",
            "int value: string index out of range",
            1,
            4,
            id="int_tag_empty",
        ),
        pytest.param(
            "a: 1" + ":00" * 200 + ".5\n",
            "float value: int too large to convert to float",
            1,
            4,
            id="float_sexagesimal_overflow",
        ),
        pytest.param(
            "b: &b {k: !!int abc}\na: {<<: *b}\n",
            "int value: invalid literal for int() with base 10: 'abc'",
            1,
            11,
            id="merged_value_bad",
        ),
        pytest.param(
            "a: {<<: {!!int abc: 1}}\n",
            "int value: invalid literal for int() with base 10: 'abc'",
            1,
            10,
            id="merged_key_bad",
        ),
        pytest.param(
            "a: [1, !!int abc]\n",
            "int value: invalid literal for int() with base 10: 'abc'",
            1,
            8,
            id="list_item_bad",
        ),
        pytest.param(
            "a: !!omap [{k: !!int abc}]\n",
            "int value: invalid literal for int() with base 10: 'abc'",
            1,
            16,
            id="omap_value_bad",
        ),
        pytest.param(
            "a:\n  b:\n    c: !!float x\n",
            "float value: could not convert string to float: 'x'",
            3,
            8,
            id="nested_value_bad",
        ),
        pytest.param(
            "a: !!int {!!value [x]: abc}\n",
            "int value: invalid literal for int() with base 10: 'abc'",
            1,
            4,
            id="value_key_int_bad",
        ),
        pytest.param(
            "a: !!timestamp {!!value [x]: 2026-01-01}\n",
            "timestamp value: expected string or bytes-like object",
            1,
            4,
            id="value_key_timestamp",
        ),
    ],
)
def test_validate_refuses_a_value_its_tag_cannot_build(
    text: str,
    problem: str,
    line: int,
    column: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "plan.yaml"
    path.write_text(text)
    assert main(["plan", "validate", str(path), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "validation"
    first, second, *_ = error["message"].splitlines()
    assert first.startswith(
        f"{path} is not YAML: cannot build a tag:yaml.org,2002:{problem}"
    )
    assert second == f'  in "<unicode string>", line {line}, column {column}:'


@pytest.mark.parametrize(
    ("bad", "stream"), [("plan", "<unicode string>"), ("site", "<byte string>")]
)
def test_validate_refuses_a_value_its_tag_cannot_build_in_either_file(
    bad: str, stream: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    files = {"plan": tmp_path / "plan.yaml", "site": tmp_path / "site.yaml"}
    files["plan"].write_bytes(SMOKE.read_bytes())
    files["site"].write_bytes(LOCAL_SITE.read_bytes())
    argv = ["plan", "validate", str(files["plan"]), "--site", str(files["site"])]
    assert main([*argv, "--json"]) == 0
    capsys.readouterr()
    files[bad].write_text("a: !!int abc\n")
    assert (main([*argv, "--json"]), json.loads(capsys.readouterr().out)) == (
        2,
        {
            "error": {
                "kind": "validation",
                "message": (
                    f"{files[bad]} is not YAML: cannot build a "
                    "tag:yaml.org,2002:int value: "
                    "invalid literal for int() with base 10: 'abc'\n"
                    f'  in "{stream}", line 1, column 4:\n'
                    "    a: !!int abc\n"
                    "       ^"
                ),
                "rank": None,
                "details": [],
            }
        },
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param("a: !!binary '%%%'\n", "plan has 6 errors", id="binary_bad"),
        pytest.param(
            "a: !!set [1, 2]\n",
            "{path} is not YAML: expected a mapping node, but found sequence\n"
            '  in "<unicode string>", line 1, column 4:\n'
            "    a: !!set [1, 2]\n"
            "       ^",
            id="set_bad",
        ),
        pytest.param(
            "a: !!omap {x: 1}\n",
            "{path} is not YAML: while constructing an ordered map\n"
            "expected a sequence, but found mapping\n"
            '  in "<unicode string>", line 1, column 4:\n'
            "    a: !!omap {{x: 1}}\n"
            "       ^",
            id="omap_bad",
        ),
        pytest.param(
            "a: !!pairs 3\n",
            "{path} is not YAML: while constructing pairs\n"
            "expected a sequence, but found scalar\n"
            '  in "<unicode string>", line 1, column 4:\n'
            "    a: !!pairs 3\n"
            "       ^",
            id="pairs_bad",
        ),
        pytest.param(
            "a: !!str {x: 1}\n",
            "{path} is not YAML: expected a scalar node, but found mapping\n"
            '  in "<unicode string>", line 1, column 4:\n'
            "    a: !!str {{x: 1}}\n"
            "       ^",
            id="str_tag_map",
        ),
        pytest.param(
            "1" * 5001 + ": x\n",
            "{path} is not YAML: mapping values are not allowed here\n"
            '  in "<unicode string>", line 1, column 5002:\n'
            "     ... 11111111111111111111111111111111: x\n"
            "                                         ^",
            id="big_int_key",
        ),
        pytest.param(
            "a: !!binary 'abc'\n",
            "{path} is not YAML: failed to decode base64 data: Incorrect padding\n"
            '  in "<unicode string>", line 1, column 4:\n'
            "    a: !!binary 'abc'\n"
            "       ^",
            id="binary_padding",
        ),
        pytest.param(
            "a: !foo bar\n",
            "{path} is not YAML: could not determine a constructor for the tag '!foo'\n"
            '  in "<unicode string>", line 1, column 4:\n'
            "    a: !foo bar\n"
            "       ^",
            id="unknown_tag",
        ),
    ],
)
def test_validate_keeps_the_construction_errors_pyyaml_raises(
    text: str, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "plan.yaml"
    path.write_text(text)
    assert main(["plan", "validate", str(path), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert (error["kind"], error["message"]) == (
        "validation",
        message.format(path=path),
    )


def test_load_yaml_reads_valid_scalars(tmp_path: Path) -> None:
    path = tmp_path / "doc.yaml"
    path.write_text(
        "hex: !!int 0x1F\n"
        "fraction: !!float 1:30.5\n"
        "enabled: !!bool Yes\n"
        "date: 2026-02-28\n"
        "time: !!timestamp 2026-02-28 01:02:03.5 +01:30\n"
    )
    assert load_yaml(path, Path.read_text) == {
        "hex": 31,
        "fraction": 90.5,
        "enabled": True,
        "date": date(2026, 2, 28),
        "time": datetime(
            2026,
            2,
            28,
            1,
            2,
            3,
            500_000,
            tzinfo=timezone(timedelta(hours=1, minutes=30)),
        ),
    }


@pytest.mark.parametrize(
    ("method", "message"),
    [("flatten_mapping", "merge bug"), ("compose_mapping_node", "duplicate-key bug")],
)
def test_validate_reports_a_loader_bug_as_internal(
    method: str,
    message: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    argv = ["plan", "validate", str(SMOKE), "--json"]
    assert main(argv) == 0
    capsys.readouterr()

    loader = yaml_loader()
    step = getattr(loader, method)

    def broken(self: Any, *args: Any) -> None:
        step(self, *args)
        raise ValueError(message)

    monkeypatch.setattr(loader, method, broken)
    monkeypatch.setattr(errors, "yaml_loader", lambda: loader)
    assert main(argv) == 70
    error = json.loads(capsys.readouterr().out)["error"]
    assert (error["kind"], error["message"]) == ("internal", f"ValueError: {message}")


@pytest.mark.parametrize("key", ["k", "key"])
def test_load_yaml_reads_an_explicit_key_over_a_merged_one(
    tmp_path: Path, key: str
) -> None:
    """A merge key brings in the keys of an anchored mapping, and an explicit key
    beside it overrides one of them, so neither is a key named twice. Here the
    mapping `b` merges `x`, which merges `base` and overrides the key, and `b`
    is built before `x`, since `x` sits deeper."""
    path = tmp_path / "doc.yaml"
    lines = [
        f"base: &base {{{key}: 1}}",
        "a:",
        f"  x: &x {{<<: *base, {key}: 2}}",
        "b: {<<: *x, j: 3}",
    ]
    path.write_text("\n".join(lines))
    assert load_yaml(path, Path.read_text) == {
        "base": {key: 1},
        "a": {"x": {key: 2}},
        "b": {key: 2, "j": 3},
    }


@pytest.mark.parametrize("key", ["n", "name"])
def test_load_yaml_prefers_earlier_mappings_in_a_merge_list(
    tmp_path: Path, key: str
) -> None:
    path = tmp_path / "doc.yaml"
    path.write_text(f"a: &a {{{key}: 1}}\nb: &b {{{key}: 2}}\nc: {{<<: [*a, *b]}}\n")
    assert load_yaml(path, Path.read_text) == {
        "a": {key: 1},
        "b": {key: 2},
        "c": {key: 1},
    }


def test_load_yaml_merges_distinct_keys_with_the_same_text(tmp_path: Path) -> None:
    path = tmp_path / "doc.yaml"
    path.write_text("x: &x {1: a, '1': b}\ny: {<<: *x}\n")
    assert load_yaml(path, Path.read_text) == {
        "x": {1: "a", "1": "b"},
        "y": {1: "a", "1": "b"},
    }


def test_yaml_loader_keeps_each_repeated_merge_key_once() -> None:
    lines = ["l0: &l0 {0: 0}"]
    for i in range(1, 12):
        lines.append(f"l{i}: &l{i} {{<<: [*l{i - 1}, *l{i - 1}], {i}: {i}}}")
    loader = yaml_loader()("\n".join(lines))
    try:
        node = loader.get_single_node()
        assert isinstance(node, MappingNode)
        doc = loader.construct_document(node)
    finally:
        loader.dispose()

    counts = []
    for _, level in node.value:
        assert isinstance(level, MappingNode)
        counts.append(len(level.value))
    assert counts == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    assert doc == {f"l{i}": {j: j for j in range(i + 1)} for i in range(12)}


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        pytest.param(
            "a: {<<: 1}\n",
            "while constructing a mapping\n"
            '  in "<unicode string>", line 1, column 4:\n'
            "    a: {<<: 1}\n"
            "       ^\n"
            "expected a mapping or list of mappings for merging, but found scalar\n"
            '  in "<unicode string>", line 1, column 9:\n'
            "    a: {<<: 1}\n"
            "            ^",
            id="scalar",
        ),
        pytest.param(
            "a: &a {k: 1}\nb: {<<: [*a, 1]}\n",
            "while constructing a mapping\n"
            '  in "<unicode string>", line 2, column 4:\n'
            "    b: {<<: [*a, 1]}\n"
            "       ^\n"
            "expected a mapping for merging, but found scalar\n"
            '  in "<unicode string>", line 2, column 14:\n'
            "    b: {<<: [*a, 1]}\n"
            "                 ^",
            id="scalar-in-list",
        ),
    ],
)
def test_validate_refuses_invalid_merge_values(
    doc: str, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "plan.yaml"
    path.write_text(doc)
    assert main(["plan", "validate", str(path), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": f"{path} is not YAML: {message}",
            "rank": None,
            "details": [],
        }
    }


@pytest.mark.parametrize(
    "doc",
    [
        pytest.param("x: {<<: {k: !foo bad}, k: 1}\n", id="mapping-tag"),
        pytest.param("x: {<<: {k: !!binary ab=c}, k: 1}\n", id="mapping-binary"),
        pytest.param("x: {<<: [{k: 1}, {k: !foo bad}]}\n", id="list-tag"),
    ],
)
def test_load_yaml_skips_overridden_merged_values(tmp_path: Path, doc: str) -> None:
    path = tmp_path / "doc.yaml"
    path.write_text(doc)
    assert load_yaml(path, Path.read_text) == {"x": {"k": 1}}


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        pytest.param(
            "x: {<<: {k: !foo bad}, j: 1}\n",
            "could not determine a constructor for the tag '!foo'\n"
            '  in "<unicode string>", line 1, column 13:\n'
            "    x: {<<: {k: !foo bad}, j: 1}\n"
            "                ^",
            id="mapping-tag",
        ),
        pytest.param(
            "x: {<<: {k: !!binary ab=c}, j: 1}\n",
            "failed to decode base64 data: Incorrect padding\n"
            '  in "<unicode string>", line 1, column 13:\n'
            "    x: {<<: {k: !!binary ab=c}, j: 1}\n"
            "                ^",
            id="mapping-binary",
        ),
        pytest.param(
            "x: {<<: [{k: !foo bad}, {k: 1}]}\n",
            "could not determine a constructor for the tag '!foo'\n"
            '  in "<unicode string>", line 1, column 14:\n'
            "    x: {<<: [{k: !foo bad}, {k: 1}]}\n"
            "                 ^",
            id="list-tag",
        ),
    ],
)
def test_validate_refuses_invalid_merged_values_that_win(
    doc: str, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "plan.yaml"
    path.write_text(doc)
    assert main(["plan", "validate", str(path), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": f"{path} is not YAML: {message}",
            "rank": None,
            "details": [],
        }
    }


def test_validate_refuses_an_overridden_merged_value_used_under_its_anchor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "plan.yaml"
    path.write_text("base: &b {k: !foo bad}\nx: {<<: *b, k: 1}\n")
    assert main(["plan", "validate", str(path), "--json"]) == 2
    assert json.loads(capsys.readouterr().out) == {
        "error": {
            "kind": "validation",
            "message": (
                f"{path} is not YAML: "
                "could not determine a constructor for the tag '!foo'\n"
                '  in "<unicode string>", line 1, column 14:\n'
                "    base: &b {k: !foo bad}\n"
                "                 ^"
            ),
            "rank": None,
            "details": [],
        }
    }


def test_load_yaml_reads_a_mapping_that_merges_itself(tmp_path: Path) -> None:
    path = tmp_path / "doc.yaml"
    path.write_text("x: &x {<<: *x, k: 1}\n")
    assert load_yaml(path, Path.read_text) == {"x": {"k": 1}}


def test_load_yaml_refuses_keys_that_read_as_one(tmp_path: Path) -> None:
    """`true` and `1` read as keys that a Python dict holds as one, so the second
    is a key named twice too."""
    path = tmp_path / "doc.yaml"
    path.write_text("m: {true: a, 1: b}\n")
    with pytest.raises(UsageError) as raised:
        load_yaml(path, Path.read_text)
    assert (raised.value.kind, raised.value.message.splitlines()[0]) == (
        ErrorKind.VALIDATION,
        f"{path} is not YAML: found key 1 twice",
    )


def test_validate_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", "validate", str(SMOKE)]) == 0
    assert capsys.readouterr() == ("local-smoke: valid, 18 jobs, 3 criteria\n", "")

    path = tmp_path / "plan.yaml"
    path.write_text(
        SMOKE.read_text()
        .replace(
            "fsync\n      duration_s: null\n    matrix:\n",
            "fsync\n      duration_s: null\n    matrix:\n      file_size: [32MiB, 1MiB]\n",
        )
        .replace("unit: GB/s", "unit: Gb/s", 1)
        .replace("unit: ops/s", "unit: GB/s")
        .replace("phase: read-33554432", "phase: read")
    )
    assert main(["plan", "validate", str(path)]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err == (
        "criteria[0].unit: unit 'GB/s' is rate, metric ops_per_s is op_rate\n"
        "criteria[1].phase: scenario data.write has no phase 'write-33554432'\n"
        "criteria[1].unit: unknown unit 'Gb/s'\n"
        "criteria[2].phase: scenario data.read has no phase 'read'\n"
        "prism: error: plan has 4 errors\n"
    )


def test_expand_writes_job_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["plan", "expand", str(SMOKE), "--out", str(tmp_path), "--json"]) == 0
    files = sorted(tmp_path.glob("jobs/*/job.json"))
    assert len(files) == 18
    assert (
        sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["job.json"] * 18
    )
    for path in files:
        spec = JobSpec.model_validate_json(path.read_text())
        assert (spec.job_id, spec.target) == (path.parent.name, "/tmp/prism-smoke")
    doc = json.loads(capsys.readouterr().out)
    assert doc["plan"] == "local-smoke"
    assert sorted(Path(j["path"]) for j in doc["jobs"]) == files
    rotation = ["create", "create", "write", "write", "read", "read"]
    assert [j["job"] for j in doc["jobs"]] == rotation * 3
    assert all(Path(j["path"]).parent.name == j["job_id"] for j in doc["jobs"])


@pytest.mark.parametrize(
    ("old", "new", "message", "details"),
    [
        pytest.param(
            "  scratch: /tmp/prism-smoke",
            "  other: /tmp/prism-smoke",
            "plan has 3 errors",
            [
                {"loc": f"jobs[{i}].target", "msg": "no target named 'scratch'"}
                for i in range(3)
            ],
            id="unknown-target",
        ),
        pytest.param(
            "    matrix:\n      ranks: [1, 4]\n",
            "",
            "plan has 1 error",
            [
                {
                    "loc": "jobs[0].ranks",
                    "msg": "no ranks in the job, its matrix, or defaults",
                }
            ],
            id="no-ranks",
        ),
        pytest.param(
            "ranks: [1, 4]",
            "ranks: [0, 4]",
            "plan has 1 error",
            [
                {
                    "loc": "jobs[0].matrix",
                    "msg": "Value error, matrix ranks must be positive integers",
                }
            ],
            id="matrix-ranks",
        ),
        pytest.param(
            "schema: prism.plan/v1", "schema: [", "is not YAML: ", [], id="not-yaml"
        ),
    ],
)
def test_expand_error_doc(
    old: str,
    new: str,
    message: str,
    details: list[dict[str, str]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = SMOKE.read_text()
    assert old in text
    path = tmp_path / "plan.yaml"
    path.write_text(text.replace(old, new, 1))
    argv = ["plan", "expand", str(path), "--out", str(tmp_path / "out"), "--json"]
    assert main(argv) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["kind"] == "validation"
    assert message in error["message"]
    assert error["details"] == details
    assert not (tmp_path / "out").exists()


def test_expand_text_lists_jobs_in_run_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["plan", "expand", str(SMOKE), "--out", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 18
    assert lines[0] == f"89ca4e80342c  create  {tmp_path}/jobs/89ca4e80342c/job.json"


@pytest.mark.parametrize(
    ("plan", "out", "message"),
    [
        pytest.param(
            "missing.yaml",
            "out",
            "cannot read {tmp}/missing.yaml: No such file or directory",
            id="missing-plan",
        ),
        pytest.param(
            str(SMOKE),
            "file",
            "cannot write {tmp}/file/jobs/89ca4e80342c/job.json: Not a directory",
            id="out-is-a-file",
        ),
    ],
)
def test_expand_io_error_doc(
    plan: str,
    out: str,
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "file").touch()
    argv = ["plan", "expand", str(tmp_path / plan), "--out", str(tmp_path / out)]
    assert main([*argv, "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert (error["kind"], error["message"]) == ("usage", message.format(tmp=tmp_path))


@pytest.mark.parametrize("site", [[], ["--site", str(LOCAL_SITE)]], ids=["", "site"])
def test_expand_quick_profile(
    site: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Under `--profile quick`, a job whose scenario's `duration_s` defaults to a
    number gets 30 and a job id that the default expansion does not have, and a job
    whose scenario's `duration_s` defaults to None keeps its params and job id."""
    path = tmp_path / "plan.yaml"
    jobs = [
        {"name": "lock", "scenario": "coord.lock", "target": "scratch", "ranks": 1},
        {"name": "stat", "scenario": "metadata.stat", "target": "scratch", "ranks": 1},
    ]
    doc = {"schema": "prism.plan/v1", "name": "q", "intent": "t", "jobs": jobs}
    path.write_text(json.dumps({**doc, "targets": {"scratch": "/tmp/prism-smoke"}}))
    argv = ["plan", "expand", str(path), *site, "--json"]
    assert main([*argv, "--out", str(tmp_path / "default")]) == 0
    default = {j["job_id"] for j in json.loads(capsys.readouterr().out)["jobs"]}
    quick = tmp_path / "quick"
    assert main([*argv, "--out", str(quick), "--profile", "quick"]) == 0
    expanded: dict[str, tuple[float | None, bool]] = {}
    for j in json.loads(capsys.readouterr().out)["jobs"]:
        spec = JobSpec.model_validate_json(Path(j["path"]).read_text())
        expanded[j["job"]] = (spec.params.get("duration_s"), spec.job_id in default)
    assert expanded == {"lock": (30, False), "stat": (None, True)}


def test_validate_quick_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`plan validate --profile quick` checks the plan the profile gives, so a job
    left at its `duration_s` default and a job that sets 30 are two cells without
    the profile and one cell with it."""
    path = tmp_path / "plan.yaml"
    lock = {"scenario": "coord.lock", "target": "scratch", "ranks": 1}
    jobs = [{"name": "a", **lock}, {"name": "b", **lock, "params": {"duration_s": 30}}]
    doc = {"schema": "prism.plan/v1", "name": "q", "intent": "t", "jobs": jobs}
    path.write_text(json.dumps({**doc, "targets": {"scratch": "/mnt/scratch"}}))
    assert main(["plan", "validate", str(path)]) == 0
    assert capsys.readouterr().out == "q: valid, 2 jobs, 0 criteria\n"
    assert main(["plan", "validate", str(path), "--profile", "quick", "--json"]) == 2
    details = json.loads(capsys.readouterr().out)["error"]["details"]
    cell = "the same cell (target 'scratch', ranks 1, params {\"duration_s\": 30.0})"
    msg = f"jobs 'a' and 'b' expand to {cell}; repeat runs a cell more than once"
    assert details == [{"loc": "jobs[0],jobs[1]", "msg": msg}]


def _one_job(scenario: str, ranks: int) -> str:
    return (
        "schema: prism.plan/v1\nname: one-host\nintent: t\ntargets: {scratch: null}\n"
        f"jobs:\n  - {{name: j, scenario: {scenario}, target: scratch, ranks: {ranks}}}\n"
    )


def _invalid(message: str, msg: str) -> dict[str, object]:
    details = [{"loc": "jobs[0].ranks", "msg": msg}]
    error = {"kind": "validation", "message": message, "rank": None}
    return {"error": {**error, "details": details}}


@pytest.mark.parametrize(
    ("text", "per_node", "doc"),
    [
        pytest.param(
            _one_job("coord.pingpong", 2),
            None,
            {"valid": True, "plan": "one-host", "jobs": 1, "criteria": 0},
            id="no-site",
        ),
        pytest.param(
            SMOKE.read_text(),
            "null",
            {"valid": True, "plan": "local-smoke", "jobs": 18, "criteria": 3},
            id="local-smoke",
        ),
        pytest.param(
            _one_job("coord.pingpong", 2),
            "null",
            _invalid(
                "plan has 1 error",
                "pairing=cross_node needs at least 2 nodes, the job has 1; "
                "set pairing=same_node",
            ),
            id="cross-node-on-one-node",
        ),
        pytest.param(
            _one_job("metadata.create", 4),
            "2",
            _invalid(
                "plan has 1 error on site local", "needs 2 nodes, site limit is 1"
            ),
            id="over-node-limit",
        ),
    ],
)
def test_validate_site(
    text: str,
    per_node: str | None,
    doc: dict[str, object],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With `--site`, here sites/local.yaml with `ranks_per_node` set to `per_node`,
    `plan validate` checks the node rules of each job's params and the site's node
    limits, which need the node count that only a site gives."""
    path = tmp_path / "plan.yaml"
    path.write_text(text)
    argv = ["plan", "validate", str(path), "--json"]
    if per_node is not None:
        site = tmp_path / "site.yaml"
        local = LOCAL_SITE.read_text()
        site.write_text(
            local.replace("ranks_per_node: null", f"ranks_per_node: {per_node}")
        )
        argv += ["--site", str(site)]
    assert main(argv) == (2 if "error" in doc else 0)
    assert json.loads(capsys.readouterr().out) == doc
