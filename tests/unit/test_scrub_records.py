# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/scrub_records.py` renames private strings, keeps every number, and records
the digest of each side file it writes, and the scrubbed gate records under
`tests/fixtures/gate-records/local/` load and draw the evidence page sections and the
run index that the report checks rely on."""

import gzip
import hashlib
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from scrub_records import (
    CHECKED,
    FIELD_POLICY,
    check_fields,
    check_left,
    scrub,
)
from scrub_records import main as scrub_main
from support.records import make_phase, make_record

from prism_bench.cli import main
from prism_bench.errors import ErrorKind
from prism_bench.plan.expand import job_id_of
from prism_bench.record import ErrorInfo, RunRecord
from prism_bench.remote.policy import load_readings

GATE_RECORDS = Path(__file__).resolve().parents[1] / "fixtures" / "gate-records"


def private_record(run_id: str, hosts: list[str], path: str) -> dict[str, Any]:
    """A two-node failed record on an NFS export, named as a private cluster would."""
    phase = make_phase([(0, 10**9, 4096, 1), (1, 2 * 10**9, 8192, 2)])
    error = ErrorInfo(
        kind=ErrorKind.SCENARIO_ERROR, message=f"'{path}/r1.log' vanished", rank=1
    )
    r = make_record(
        phase,
        run_id=run_id,
        params={"tag": f"{path}/{hosts[0]}.log"},
        path=path,
        fs_type="nfs",
        status="failed",
        error=error,
    )
    doc: dict[str, Any] = r.model_dump(mode="json", by_alias=True)
    doc["ranks"] |= {"nodes": sorted(hosts), "node_hosts": hosts}
    doc["target"] |= {
        "mount_source": f"filer9.corp.example:{path}-export",
        "mount_options": {
            "addr": "10.1.2.30",
            "mountaddr": "10.1.2.30",
            "clientaddr": "10.1.2.4",
            "x-addrs": "10.1.2.4-10.1.2.5",
            "nconnect": "16",
            "user_id": "4242",
            "group_id": "77",
        },
    }
    doc["tool"] |= {
        "python": f"{path}/venv/bin/python",
        "platform": "Linux-6.9-corp7-aarch64",
    }
    return doc


def test_scrub_renames_private_strings() -> None:
    a = private_record("a", ["n17", "n3"], "/scratch/alice/c1")
    b = private_record("b", ["n17", "n21"], "/scratch/alice/c2")
    b["target"]["path_template"] = "${SCRATCH}/c2"
    second = b["target"] | {
        "path_template": "${BOB}/c3",
        "path": "/scratch/bob/c3",
        "mount_source": "filer9.corp.example:/bob",
        "mount_options": {"user_id": "4243", "group_id": "78"},
    }
    b["targets"] = [b["target"], second]
    out = scrub([a, b])
    assert [r["ranks"] for r in out] == [
        a["ranks"]
        | {"nodes": ["host-00", "host-02"], "node_hosts": ["host-00", "host-02"]},
        b["ranks"]
        | {"nodes": ["host-00", "host-01"], "node_hosts": ["host-00", "host-01"]},
    ]
    assert out[0]["params"] == {"tag": "/mnt/c1/host-00.log"}
    assert [
        [t[k] for k in ("path_template", "path", "mount_source", "mount_options")]
        for t in out[1]["targets"]
    ] == [
        ["/mnt/c2", "/mnt/c2", "server-2:/export", out[1]["target"]["mount_options"]],
        [
            "/mnt/c3",
            "/mnt/c3",
            "server-0:/export",
            {"user_id": "1000", "group_id": "1000"},
        ],
    ]
    assert out[0]["target"]["mount_options"] == {
        "addr": "192.0.2.1",
        "mountaddr": "192.0.2.1",
        "clientaddr": "192.0.2.2",
        "x-addrs": "192.0.2.2-192.0.2.3",
        "nconnect": "16",
        "user_id": "1000",
        "group_id": "1000",
    }
    assert out[0]["error"]["message"] == "'/mnt/c1/r1.log' vanished"
    assert out[0]["tool"] | {"version": None} == {
        "version": None,
        "python": "/opt/venv/bin/python",
        "platform": "Linux-aarch64",
        "torch_version": None,
        "source_digest": None,
        "bundle_digest": None,
    }
    assert out[1]["phases"] == b["phases"]
    RunRecord.model_validate(out[0])
    RunRecord.model_validate(out[1])


def test_scrub_renames_scheduler_node_names() -> None:
    """A node's scheduler name in `ranks.node_names` is private too, so it gets
    a host placeholder of its own when it differs from the hostname."""
    a = private_record("a", ["n17", "n3"], "/scratch/alice/c1")
    a["ranks"]["node_names"] = ["nid017", "nid003"]
    (out,) = scrub([a])
    assert {k: out["ranks"][k] for k in ("nodes", "node_hosts", "node_names")} == {
        "nodes": ["host-00", "host-01"],
        "node_hosts": ["host-00", "host-01"],
        "node_names": ["host-03", "host-02"],
    }


def node_facts(**facts: Any) -> list[dict[str, Any]]:
    """One node's facts, `facts` and none of the others read."""
    unread = {"kernel": None, "cpu_model": None, "cpus": None, "mem_total_bytes": None}
    return [{"node": 0, **unread, "nic_speeds_mbps": {}, "mounts": [], **facts}]


def tool_facts(tools: list[dict[str, Any]], tool_path: str) -> list[dict[str, Any]]:
    """One node's facts holding `tools` found on `tool_path`."""
    return node_facts(
        tools=tools,
        tool_path=tool_path,
        libc="glibc 2.34",
        tools_digest="01ed0d7e8dd04a61",
    )


GIT = {
    "name": "git",
    "path": "/scratch/alice/bin/git",
    "real": "/scratch/alice/opt/git-2.43/bin/git",
    "version": "git version 2.43.0.1.vendor1",
    "sha256": "a" * 64,
    "fs_type": "nfs4",
    "error": None,
}


@pytest.mark.parametrize(
    ("real", "scrubbed_real"),
    [
        ("/scratch/alice/python3.12", "/opt/tools/real/python3.12"),
        ("/scratch/alice/c1/venv/bin/python", "/opt/venv/bin/python"),
    ],
)
def test_scrub_tool_identity(real: str, scrubbed_real: str) -> None:
    """Tool paths and version lines are renamed, and hashes and digests kept, so a
    scrubbed record still tells two toolchains apart. The python tool's path and
    real path keep the interpreter's placeholder when they are the interpreter, a
    version number keeps at most three parts, so it is never an IPv4 address, and
    a version line with no dotted number becomes the tool's name."""
    a = private_record("a", ["n17"], "/scratch/alice/c1")
    python = GIT | {
        "name": "python",
        "path": a["tool"]["python"],
        "real": real,
        "version": "Python 3.12.16+build (main, Oct 25 2026) [Clang 21.1.0 (ssh://cc.example/llvm)]",
    }
    fio = GIT | {
        "name": "fio",
        "path": "/scratch/alice/bin/fio",
        "real": "/scratch/alice/opt/fio/fio",
        "version": "fio-3",
    }
    a["node_facts"] = tool_facts([GIT, python, fio], "/scratch/alice/bin:/usr/bin")
    (out,) = scrub([a])
    facts = out["node_facts"][0]
    assert facts["tools"] == [
        GIT
        | {
            "path": "/opt/tools/git",
            "real": "/opt/tools/real/git",
            "version": "git 2.43.0",
        },
        python
        | {
            "path": "/opt/venv/bin/python",
            "real": scrubbed_real,
            "version": "python 3.12.16",
        },
        fio
        | {"path": "/opt/tools/fio", "real": "/opt/tools/real/fio", "version": "fio"},
    ]
    assert out["tool"]["python"] == "/opt/venv/bin/python"
    assert (facts["tool_path"], facts["tools_digest"]) == (
        "/opt/tools",
        "01ed0d7e8dd04a61",
    )
    RunRecord.model_validate(out)


@pytest.mark.parametrize(
    ("tool_path", "interpreter", "tool"),
    [
        ("/usr/bin:/bin", None, GIT | {"path": "/usr/bin/git", "real": "/usr/bin/git"}),
        ("/bin:/usr/bin", None, GIT | {"path": "/bin/git", "real": "/bin/git"}),
        (
            "/usr/bin:/bin",
            "/usr/bin/python3",
            GIT
            | {
                "name": "python",
                "path": "/usr/bin/python3",
                "real": "/usr/bin/python3.12",
                "version": "Python 3.12.3 (main, Sep 11 2026) [GCC 13.2.0]",
            },
        ),
    ],
)
def test_scrub_system_tools(
    tool_path: str, interpreter: str | None, tool: dict[str, Any]
) -> None:
    """A tool in a system directory scrubs, though its path is part of other ones."""
    a = private_record("a", ["n17"], "/scratch/alice/c1")
    if interpreter:
        a["tool"]["python"] = interpreter
    a["node_facts"] = tool_facts([tool], tool_path)

    (out,) = scrub([a])

    facts = out["node_facts"][0]
    assert facts["tool_path"] == "/opt/tools"
    assert tool_path not in json.dumps(out)


def test_scrub_refuses_to_merge_targets() -> None:
    records = [
        private_record("a", ["n1"], "/a/scratch"),
        private_record("b", ["n1"], "/b/scratch"),
    ]
    with pytest.raises(ValueError, match="/mnt/scratch"):
        scrub(records)


@pytest.mark.parametrize(
    ("tag", "left"),
    [
        pytest.param("/scratch/alice/c1_old", "/scratch/alice/c1", id="path"),
        pytest.param("n170", "n17", id="host-then-digit"),
        pytest.param("xn17", "n17", id="letter-then-host"),
    ],
)
def test_scrub_fails_closed(tag: str, left: str) -> None:
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["params"] = {"tag": tag}
    with pytest.raises(ValueError, match=f"the scrub left {left} in the records"):
        scrub([record])


def test_scrub_renames_names_outside_ascii() -> None:
    """A path outside ASCII is renamed where it appears, and a leftover of it
    fails the scrub."""
    record = private_record("a", ["n17"], "/scratch/josé/c1")
    (out,) = scrub([record])
    assert (out["params"], out["error"]["message"]) == (
        {"tag": "/mnt/c1/host-00.log"},
        "'/mnt/c1/r1.log' vanished",
    )
    record["params"] = {"tag": "/scratch/josé/c1_old"}
    with pytest.raises(ValueError, match="^the scrub left /scratch/josé/c1 in the"):
        scrub([record])


@pytest.mark.parametrize(
    ("text", "code", "written", "err"),
    [
        pytest.param(
            "café lost nœud1 at /scratch/josé/c1/f",
            0,
            '{"text": "caf\\u00e9 lost host-00 at /mnt/c1/f"}',
            "",
            id="renamed",
        ),
        pytest.param(
            "lost /scratch/josé/c1_old",
            2,
            None,
            "scrub_records.py: the scrub left /scratch/josé/c1 in a-x/r0-p.json\n",
            id="left",
        ),
    ],
)
def test_scrub_renames_side_file_names_outside_ascii(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    text: str,
    code: int,
    written: str | None,
    err: str,
) -> None:
    """A host and a path outside ASCII are renamed in a raw side file, whose JSON
    the runner writes escaped, and a leftover of either fails the scrub."""
    record = private_record("a", ["nœud1"], "/scratch/josé/c1")
    record["side_files"] = [
        {"path": "a-x/r0-p.json", "kind": "raw", "sha256": "0" * 64}
    ]
    (tmp_path / "a-x").mkdir()
    (tmp_path / "a-x" / "r0-p.json").write_text(json.dumps({"text": text}))
    assert scrub_main(scrub_args(tmp_path, with_digests(record, tmp_path))) == code
    side = tmp_path / "out" / "a-x" / "r0-p.json"
    assert (side.read_text() if side.exists() else None) == written
    assert capsys.readouterr().err == err


def test_scrub_accepts_names_that_are_already_neutral() -> None:
    record = private_record("a", ["n17"], "/mnt/c1")
    assert scrub([record])[0]["target"]["path"] == "/mnt/c1"


def test_scrub_renames_addresses_in_any_string() -> None:
    """An address in an error message is renamed like one in a mount option, an
    IPv4-mapped address keeps its `::ffff:` prefix, an address that ends a
    sentence is renamed, and an IPv6 address in any case gets one from
    2001:db8::/32, numbered in sorted order."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["error"]["message"] = (
        "connect to 10.9.8.7 and ::ffff:10.9.8.6 failed at 10.9.8.5. Then fd00::7."
    )
    record["target"]["mount_options"] = {
        "addr": "FD00:1:2::30",
        "clientaddr": "10.1.2.30",
    }
    (out,) = scrub([record])
    assert out["error"]["message"] == (
        "connect to 192.0.2.4 and ::ffff:192.0.2.3 failed at 192.0.2.2. Then 2001:db8::2."
    )
    assert out["target"]["mount_options"] == {
        "addr": "2001:db8::1",
        "clientaddr": "192.0.2.1",
    }


def test_scrub_keeps_shared_addresses() -> None:
    """Loopbacks, unspecified addresses, the documentation ranges, dotted or
    colon tokens that are no address, nine colon groups, a dotted number of five parts or with a
    part of four digits, a dotted name that four numbers or an IPv6 address
    start, an address that a word character touches, and a module's version
    number stay as they are."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    tag = (
        "127.0.0.1 ::1 0.0.0.0 :: 192.0.2.7 2001:db8::9 999.1.2.3 12:30:45 xd::1"
        " fe80::1x 1.3.6.1.4 2.43.0.1.vendor1 1234.1.2.3 10.0.0.1234 fd00::5.8.1"
        " ip10.0.0.1 1:2:3:4:5:6:7:8:9"
    )
    record["params"] = {"tag": tag}
    modules = {"lustre": {"version": "2.15.4.1", "srcversion": "0A1B2C"}}
    record["node_facts"] = node_facts(modules=modules)
    (out,) = scrub([record])
    assert (out["params"], out["node_facts"]) == (
        {"tag": tag},
        node_facts(modules=modules),
    )


def test_scrub_keeps_a_version_wherever_it_appears() -> None:
    """A module's version number stays in a message that quotes it too."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["error"]["message"] = "lustre client 2.15.4.1 lacks flock"
    modules = {"lustre": {"version": "2.15.4.1", "srcversion": "0A1B2C"}}
    record["node_facts"] = node_facts(modules=modules)
    (out,) = scrub([record])
    assert (out["error"]["message"], out["node_facts"]) == (
        "lustre client 2.15.4.1 lacks flock",
        node_facts(modules=modules),
    )


@pytest.mark.parametrize(
    ("address", "placeholder"), [("10.0.0.1", "192.0.2.1"), ("fd00::5", "2001:db8::1")]
)
def test_scrub_renames_an_address_inside_a_longer_dotted_number(
    address: str, placeholder: str
) -> None:
    """An address that a string holds alone is renamed where it starts a longer
    dotted number too, as in an rpcbind address, so it never ships."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["target"]["mount_options"] = {}
    record["params"] = {"addr": address, "uaddr": f"{address}.8.1"}
    (out,) = scrub([record])
    assert out["params"] == {"addr": placeholder, "uaddr": f"{placeholder}.8.1"}


@pytest.mark.parametrize(
    ("count", "held", "error"),
    [
        (254, [], None),
        (255, [], "255 addresses outside 192.0.2.0/24, over the 254 free in it"),
        (253, ["192.0.2.9"], None),
        (
            254,
            ["192.0.2.9"],
            "254 addresses outside 192.0.2.0/24, over the 253 free in it",
        ),
    ],
)
def test_scrub_numbers_at_most_the_free_ipv4_placeholders(
    count: int, held: list[str], error: str | None
) -> None:
    """192.0.2.0/24 has placeholders for 254 addresses, less those the records
    already hold, and one more fails."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["target"]["mount_options"] = {}
    peers = [f"10.0.{i // 200}.{i % 200 + 1}" for i in range(count)]
    record["params"] = {"tag": " ".join([*held, *peers])}
    if error:
        with pytest.raises(ValueError, match=f"^the records hold {re.escape(error)}$"):
            scrub([record])
    else:
        renamed = scrub([record])[0]["params"]["tag"].split()
        assert set(renamed) == {f"192.0.2.{n}" for n in range(1, 255)}


def test_scrub_numbers_around_held_placeholders() -> None:
    """A placeholder address that a record already holds keeps its value, and
    the other addresses take the free ones after it, so no two merge."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["target"]["mount_options"] = {}
    record["params"] = {"tag": "peers 192.0.2.1 10.0.0.9 2001:db8::1 fd00::9"}
    (out,) = scrub([record])
    assert out["params"] == {"tag": "peers 192.0.2.1 192.0.2.2 2001:db8::1 2001:db8::2"}


@pytest.mark.parametrize("address", ["10.0.0.5", "fd00::5"])
def test_scrub_names_a_host_named_by_its_address(address: str) -> None:
    """A node named by its IPv4 or IPv6 address gets a host placeholder wherever
    the address appears, so `ranks.nodes` stays sorted."""
    record = private_record("a", [address], "/scratch/alice/c1")
    record["target"]["mount_options"] = {}
    record["error"]["message"] = f"lost {address}"
    (out,) = scrub([record])
    assert (out["ranks"]["nodes"], out["error"]["message"]) == (
        ["host-00"],
        "lost host-00",
    )


@pytest.mark.parametrize(
    ("place", "message"),
    [
        pytest.param(
            lambda r: r["error"].update(message="read from filer9.corp.example failed"),
            "host name filer9.corp.example in error.message",
            id="host",
        ),
        pytest.param(
            lambda r: r["error"].update(message="read from Filer9.Corp.Example failed"),
            "host name Filer9.Corp.Example in error.message",
            id="host-in-capitals",
        ),
        pytest.param(
            lambda r: r["error"].update(message="read from filer9.corp.example."),
            "host name filer9.corp.example in error.message",
            id="host-ending-a-sentence",
        ),
        pytest.param(
            lambda r: r["error"].update(
                message="ssh alice@login1.corp.example: timeout"
            ),
            "host name login1.corp.example in error.message",
            id="host-after-at",
        ),
        pytest.param(
            lambda r: r.update(params={"repo": "https://git.corp.example/x"}),
            "host name git.corp.example in params",
            id="url-host",
        ),
        pytest.param(
            lambda r: r.update(params={"repo": "https://code.corp.example/x"}),
            "host name code.corp.example in params",
            id="url-host-of-a-module-name",
        ),
        pytest.param(
            lambda r: r.update(params={"login": "alice@site.cluster.example"}),
            "host name site.cluster.example in params",
            id="host-of-a-module-name-after-at",
        ),
        pytest.param(
            lambda r: r.update(params={"tag": "/scratch/bob/x"}),
            "path /scratch/bob/x in params",
            id="path",
        ),
        pytest.param(
            lambda r: r.update(params={"tag": "/opt/site/x"}),
            "path /opt/site/x in params",
            id="opt-path",
        ),
        pytest.param(
            lambda r: r.update(params={"/scratch/bob/x": 1}),
            "path /scratch/bob/x in params",
            id="untyped-key",
        ),
        pytest.param(
            lambda r: r.update(params={"dirs": ["/scratch/bob/x"]}),
            "path /scratch/bob/x in params",
            id="untyped-list",
        ),
        pytest.param(
            lambda r: r["phases"][0].update(slow_ops=[{"path": "/scratch/bob/f"}]),
            "path /scratch/bob/f in phases[].slow_ops[].path",
            id="list-field",
        ),
        pytest.param(
            lambda r: r.update(
                semantics=[
                    {
                        "property": "visible_within_timeout",
                        "promised": False,
                        "checked": 1,
                        "violations": 0,
                        "timed_out": 1,
                        "example": "b0 seen on login1.corp.example after 5.0 s",
                    }
                ]
            ),
            "host name login1.corp.example in semantics[].example",
            id="semantics-example",
        ),
        pytest.param(
            lambda r: r["error"].update(message="lock at ffff9b3c7e2d5000 held"),
            "kernel address ffff9b3c7e2d5000 in error.message",
            id="kernel-address",
        ),
        pytest.param(
            lambda r: r["phases"][0].update(
                node_counters=[{"net": {"ffff9b3c7e2d5000": {}}}]
            ),
            "kernel address ffff9b3c7e2d5000 in phases[].node_counters[].net.*",
            id="map-key",
        ),
    ],
)
def test_scrub_refuses_strings_it_cannot_rename(
    place: Callable[[dict[str, Any]], None], message: str
) -> None:
    """A host name, a path, or a kernel address that no rename replaced, in a
    field whose policy is `check`, fails the scrub with the field and run id."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    place(record)
    with pytest.raises(ValueError, match=re.escape(f"the scrub left {message} of a")):
        scrub([record])


def test_scrub_passes_public_and_prism_strings() -> None:
    """Public hosts in any case, Python module names, file names of two labels, version
    strings, longer dotted names, a dotted name whose last label holds a digit,
    shared system paths, `${VAR}`, home, and relative paths, digests, and a `keep`
    field pass."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["params"] = {
        "repo": "https://github.com/sympy/sympy",
        "index": "https://download.pytorch.org/whl/cpu",
        "mirror": "https://Files.PythonHosted.org/packages",
        "conda": "https://conda.anaconda.org/conda-forge https://repo.anaconda.com/pkgs",
        "module": "email.mime.text",
        "torch": "torch.distributed.checkpoint",
        "fsspec": "fsspec.implementations.local",
        "yaml": "yaml.scanner.ScannerError",
        "pydantic": "pydantic.errors.PydanticUserError",
        "numpy": "numpy.linalg.LinAlgError",
        "spec": "/mnt/c1/spec.txt",
        "stats": "/proc/self/mountstats /sys/fs/cgroup",
        "system": "/dev/null /usr/bin/git /bin/sh /etc/hosts",
        "archive": "/mnt/c1/a.tar.gz",
        "root": "/mnt",
        "workspace_target": "${PRISM_LOCAL}/ws",
        "workdir": "~/prism-work",
        "relative": "../c1/spec.txt",
        "lustre": "llite.fs.stats.read_bytes",
        "longer": "filer.corp.example.v2 my_filer.corp.example my_x-filer.corp.example",
        "rotated": "a.tar.gz-2",
    }
    # Each digest holds a kernel address at one end.
    digests = ["ffff0123456789ab" + "cd" * 24, "00" * 24 + "ffff0123456789ab"]
    record["error"]["message"] = (
        "json.decoder.JSONDecodeError in prism_bench.storage.cache.prepare: swarm.board"
        " read r1.log in '/mnt/c1' at"
        f" version 0.1.0.dev0, digests {' '.join(digests)}"
    )
    record["side_files"] = [
        {"path": "swarm.board-x.ranks.json.gz", "kind": "ranks", "sha256": "0" * 64}
    ]
    (out,) = scrub([record])
    assert (out["params"], out["error"]["message"]) == (
        record["params"],
        record["error"]["message"],
    )


def string_paths(
    node: dict[str, Any], defs: dict[str, Any], path: str = ""
) -> set[str]:
    """Return the `FIELD_POLICY` key of every field of the JSON Schema `node` that
    can hold a string not chosen from a fixed set: a string, an untyped value,
    and the keys of a map whose keys are not an enum."""
    if "$ref" in node:
        node = defs[node["$ref"].rpartition("/")[2]]
    if "enum" in node or "const" in node:
        return set()
    untyped = not node.keys() - {"title", "description", "default"}
    if (
        untyped
        or node.get("type") == "string"
        or node.get("additionalProperties") is True
    ):
        return {path}
    found: set[str] = set()
    for branch in node.get("anyOf", []):
        found |= string_paths(branch, defs, path)
    for name, field in node.get("properties", {}).items():
        found |= string_paths(field, defs, f"{path}.{name}".lstrip("."))
    if isinstance(node.get("additionalProperties"), dict):
        found |= string_paths(node["additionalProperties"], defs, f"{path}.*")
        if "propertyNames" not in node:
            found.add(f"{path}.*")
    if "items" in node:
        found |= string_paths(node["items"], defs, f"{path}[]")
    return found


def test_every_string_field_has_a_policy() -> None:
    """`FIELD_POLICY` names each string field of the record schema once, so a new
    field cannot ship before someone decides whether the scrub checks it."""
    schema = RunRecord.model_json_schema(mode="serialization")
    assert sorted(string_paths(schema, schema["$defs"])) == sorted(FIELD_POLICY)


def doc_at(path: str, value: str) -> Any:
    """Return a document that holds `value` at `path`, a `FIELD_POLICY` key."""
    head, _, rest = path.partition(".")
    inner = doc_at(rest, value) if rest else value
    if head.endswith("[]"):
        inner = [inner]
    name = head.removesuffix("[]")
    return {"k" if name == "*" else name: inner}


@pytest.mark.parametrize("path", sorted(FIELD_POLICY))
def test_check_fields_reads_each_field_its_policy_checks(path: str) -> None:
    """A path in a field whose policy is `check` fails with the field and run id,
    and one in a `keep` field passes. `neighbor.target` and `neighbor.target[]`
    both read a string or a list, so either names the field."""
    record = {"run_id": "a"} | doc_at(path, "/scratch/bob/x")
    if FIELD_POLICY[path] == "check":
        field = re.escape(path.removesuffix("[]"))
        message = rf"^the scrub left path /scratch/bob/x in {field}(\[\])? of a$"
        with pytest.raises(ValueError, match=message):
            check_fields(record, CHECKED, "a")
    else:
        check_fields(record, CHECKED, "a")


def test_scrub_copies_raw_side_files_renamed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The tool writes each raw side file a record lists beside it with the
    sha256 the record lists, with the record's private strings renamed, records
    the sha256 of the bytes it wrote, lists a raw file missing beside the record
    and a raw and a ranks file whose bytes differ from the sha256 the record
    lists as omitted, with their entries unchanged, and reports what it wrote and
    dropped."""
    raw = b'{"text": "stat of /scratch/alice/c1/boards/b0 on n17 raised ENOENT"}'
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["side_files"] = [
        {
            "path": "a-swarm/r1-race.json",
            "kind": "raw",
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        {"path": "a-swarm/r2-race.json", "kind": "raw", "sha256": "1" * 64},
        {"path": "a-swarm/r3-race.json", "kind": "raw", "sha256": "3" * 64},
        {"path": "a.ranks.json.gz", "kind": "ranks", "sha256": "2" * 64},
    ]
    src = tmp_path / "in"
    (src / "a-swarm").mkdir(parents=True)
    (src / "a.json").write_text(json.dumps(record))
    (src / "a-swarm" / "r1-race.json").write_bytes(raw)
    (src / "a-swarm" / "r3-race.json").write_bytes(raw)
    (src / "a.ranks.json.gz").write_bytes(b"")
    out = tmp_path / "out"
    assert scrub_main([str(out), str(src / "a.json")]) == 0
    assert sorted(str(p.relative_to(out)) for p in out.rglob("*.*")) == [
        "a-swarm/r1-race.json",
        "a.json",
        "omitted-side-files.txt",
    ]
    scrubbed = b'{"text": "stat of /mnt/c1/boards/b0 on host-00 raised ENOENT"}'
    assert (out / "a-swarm" / "r1-race.json").read_bytes() == scrubbed
    assert json.loads((out / "a.json").read_text())["side_files"] == [
        {
            "path": "a-swarm/r1-race.json",
            "kind": "raw",
            "sha256": hashlib.sha256(scrubbed).hexdigest(),
        },
        {"path": "a-swarm/r2-race.json", "kind": "raw", "sha256": "1" * 64},
        {"path": "a-swarm/r3-race.json", "kind": "raw", "sha256": "3" * 64},
        {"path": "a.ranks.json.gz", "kind": "ranks", "sha256": "2" * 64},
    ]
    lines = (out / "omitted-side-files.txt").read_text().splitlines()
    assert [n for n in lines if not n.startswith("#")] == [
        "a-swarm/r2-race.json",
        "a-swarm/r3-race.json",
        "a.ranks.json.gz",
    ]
    assert json.loads(capsys.readouterr().out) == {
        "records": 1,
        "side_files": 1,
        "readings": 0,
        "dropped_options": {"nfs": ["group_id", "user_id", "x-addrs"]},
        "job_ids": {},
    }


def test_scrub_writes_no_omitted_list_when_nothing_is_omitted(tmp_path: Path) -> None:
    """Records that name no side file the tool leaves out get no list of omitted
    files, since OUT must be absent or empty, so no earlier list can stay."""
    src = tmp_path / "in"
    src.mkdir()
    (src / "a.json").write_text(json.dumps(private_record("a", ["n17"], "/s/c1")))
    out = tmp_path / "out"
    assert scrub_main([str(out), str(src / "a.json")]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["a.json"]


def test_scrub_drops_options_of_side_file_mounts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A raw side file that holds a mount, as the root mounts of `agent.session`
    do, loses the options the record's target loses, with owner ids set to
    `1000`, and the report names the options dropped there."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["side_files"] = [
        {"path": "a-agent/r0-startup.json", "kind": "raw", "sha256": "0" * 64}
    ]
    workspace = {
        "path": "/scratch/alice/c1",
        "fs_type": "nfs",
        "mount_options": record["target"]["mount_options"],
    }
    memory = {
        "path": "/mnt/m",
        "fs_type": "fuse.sshfs",
        "mount_options": {"user_id": "4242", "group_id": "77", "zzsiteopt": ""},
    }
    src = tmp_path / "in"
    (src / "a-agent").mkdir(parents=True)
    (src / "a-agent" / "r0-startup.json").write_text(
        json.dumps({"mounts": [{"workspace": workspace, "memory": memory}, None]})
    )
    (src / "a.json").write_text(with_digests(record, src))
    assert scrub_main([str(tmp_path / "out"), str(src / "a.json")]) == 0
    side = json.loads((tmp_path / "out" / "a-agent" / "r0-startup.json").read_text())
    assert side == {
        "mounts": [
            {
                "workspace": {
                    "path": "/mnt/c1",
                    "fs_type": "nfs",
                    "mount_options": {
                        "addr": "192.0.2.1",
                        "mountaddr": "192.0.2.1",
                        "clientaddr": "192.0.2.2",
                        "nconnect": "16",
                    },
                },
                "memory": {
                    "path": "/mnt/m",
                    "fs_type": "fuse.sshfs",
                    "mount_options": {"user_id": "1000", "group_id": "1000"},
                },
            },
            None,
        ]
    }
    assert json.loads(capsys.readouterr().out)["dropped_options"] == {
        "fuse.sshfs": ["zzsiteopt"],
        "nfs": ["group_id", "user_id", "x-addrs"],
    }


def test_scrub_refuses_a_side_file_that_is_no_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A raw side file that is no JSON exits 2 naming it and writes nothing."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["side_files"] = [
        {"path": "a-swarm/r1-race.json", "kind": "raw", "sha256": "0" * 64}
    ]
    (tmp_path / "a-swarm").mkdir()
    (tmp_path / "a-swarm" / "r1-race.json").write_text("{")
    assert scrub_main(scrub_args(tmp_path, with_digests(record, tmp_path))) == 2
    side = tmp_path / "a-swarm" / "r1-race.json"
    assert capsys.readouterr().err.startswith(f"scrub_records.py: {side} is not JSON: ")
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 0")
def test_scrub_refuses_a_side_file_it_cannot_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A raw side file that cannot be read exits 2 naming it and writes nothing."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["side_files"] = [
        {"path": "a-swarm/r1-race.json", "kind": "raw", "sha256": "0" * 64}
    ]
    side = tmp_path / "a-swarm" / "r1-race.json"
    side.parent.mkdir()
    side.write_text("{}")
    side.chmod(0)
    assert scrub_main(scrub_args(tmp_path, json.dumps(record))) == 2
    assert capsys.readouterr().err == (
        f"scrub_records.py: cannot read {side}: Permission denied\n"
    )
    assert not (tmp_path / "out").exists()


def with_digests(record: dict[str, Any], root: Path) -> str:
    """Return `record` as JSON with the sha256 of each listed side file that sits
    under `root`, as the runner lists it, since the scrub reads no side file whose
    bytes differ from that digest."""
    for side in record.get("side_files") or []:
        file = root / side["path"]
        if file.is_file():
            side["sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    return json.dumps(record)


def scrub_args(tmp_path: Path, record: str, *plans: str) -> list[str]:
    """Write `record` as `a.json` and each of `plans` as a plan file under
    `tmp_path`, and return the tool's arguments that scrub them into `out`."""
    (tmp_path / "a.json").write_text(record)
    args = []
    for i, plan in enumerate(plans):
        (tmp_path / f"p{i}.yaml").write_text(plan)
        args += ["--plan", str(tmp_path / f"p{i}.yaml")]
    return [*args, str(tmp_path / "out"), str(tmp_path / "a.json")]


# Every option the scrub keeps beyond the generic ones for FUSE, from
# fuse_show_options, and for xfs and tmpfs, from what the beds of
# tools/testbeds.sh show.
FUSE_OPTIONS = {
    "user_id": "1000",
    "group_id": "1000",
    "default_permissions": "",
    "allow_other": "",
    "max_read": "131072",
    "blksize": "4096",
}
XFS_OPTIONS = {
    "attr2": "",
    "inode64": "",
    "logbufs": "8",
    "logbsize": "32k",
    "noquota": "",
}
TMPFS_OPTIONS = {"size": "1048576k", "huge": "never", "inode64": ""}

# The options of the NFSv4 loopback mount in tests/fixtures/mountstats/before.txt
# but its client address, and lookupcache, nconnect, and rdirplus of nfs(5).
NFS_MOUNT_OPTIONS = {
    "rw": "",
    "vers": "4.0",
    "rsize": "1048576",
    "wsize": "1048576",
    "namlen": "255",
    "acregmin": "3",
    "acregmax": "60",
    "acdirmin": "30",
    "acdirmax": "60",
    "hard": "",
    "proto": "tcp",
    "timeo": "600",
    "retrans": "2",
    "sec": "sys",
    "local_lock": "none",
    "lookupcache": "all",
    "nconnect": "2",
    "rdirplus": "",
}


# The options of an NFSv3 mount over TCP as nfs(5) names them, with the MOUNT
# protocol options that only NFSv2 and NFSv3 mounts show.
NFS3_MOUNT_OPTIONS = {
    "rw": "",
    "vers": "3",
    "rsize": "1048576",
    "wsize": "1048576",
    "namlen": "255",
    "hard": "",
    "noacl": "",
    "proto": "tcp",
    "timeo": "600",
    "retrans": "2",
    "sec": "sys",
    "mountvers": "3",
    "mountport": "892",
    "mountproto": "tcp",
    "local_lock": "none",
}


@pytest.mark.parametrize(
    ("fs_type", "options", "kept"),
    [
        pytest.param(
            "nfs4",
            {"vers": "4.1", "zzsiteopt": "", "write": "eager", "rw": ""},
            {"vers": "4.1", "write": "eager", "rw": ""},
            id="nfs",
        ),
        pytest.param(
            "nfs4",
            {**NFS_MOUNT_OPTIONS, "zzsiteopt": ""},
            NFS_MOUNT_OPTIONS,
            id="nfs-mount",
        ),
        pytest.param(
            "nfs",
            {**NFS3_MOUNT_OPTIONS, "zzsiteopt": ""},
            NFS3_MOUNT_OPTIONS,
            id="nfs3-mount",
        ),
        pytest.param(
            "nfs",
            {"addr": "10.0.0.1", "zzsiteopt": "10.0.0.0"},
            {"addr": "192.0.2.1"},
            id="dropped-address",
        ),
        pytest.param(
            "fuse.sshfs",
            {"user_id": "4242", "zzsiteopt": "", "rw": ""},
            {"user_id": "1000", "rw": ""},
            id="fuse-subtype",
        ),
        pytest.param(
            "fuse",
            {**FUSE_OPTIONS, "zzsiteopt": ""},
            FUSE_OPTIONS,
            id="fuse",
        ),
        pytest.param("xfs", {**XFS_OPTIONS, "zzsiteopt": ""}, XFS_OPTIONS, id="xfs"),
        pytest.param(
            "tmpfs", {**TMPFS_OPTIONS, "zzsiteopt": ""}, TMPFS_OPTIONS, id="tmpfs"
        ),
        pytest.param(
            "cifs", {"zzsiteopt": "alice", "rw": ""}, {"rw": ""}, id="unknown-type"
        ),
        pytest.param(
            "lustre",
            {"localflock": "", "zzsiteopt": ""},
            {"localflock": ""},
            id="lustre",
        ),
    ],
)
def test_scrub_drops_options_outside_its_lists(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fs_type: str,
    options: dict[str, str],
    kept: dict[str, str],
) -> None:
    """An option outside `GENERIC_OPTIONS` and the `UPSTREAM_OPTIONS` list of the
    target's type leaves the target and each node's mount of it before any
    address is numbered, so a dropped value takes no placeholder, and the report
    names it. A type with no list keeps only the generic options."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["target"] |= {"fs_type": fs_type, "mount_options": options}
    mount = {"source": "x", "options": options, "effective_options": options}
    record["node_facts"] = node_facts(mounts=[mount])
    assert scrub_main(scrub_args(tmp_path, json.dumps(record))) == 0
    out = json.loads((tmp_path / "out" / "a.json").read_text())
    (mount,) = out["node_facts"][0]["mounts"]
    assert out["target"]["mount_options"] == kept
    assert mount["options"].keys() == mount["effective_options"].keys() == kept.keys()
    report = json.loads(capsys.readouterr().out)
    assert report["dropped_options"] == {fs_type: ["zzsiteopt"]}


def test_scrub_drops_options_of_each_targets_node_mount(tmp_path: Path) -> None:
    """Each node's mount of a second target loses the options outside that
    target's type list."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    second = record["target"] | {
        "path_template": "/scratch/alice/c2",
        "path": "/scratch/alice/c2",
        "fs_type": "xfs",
        "mount_source": "/dev/sdb",
        "mount_options": {"attr2": "", "zzsiteopt": ""},
    }
    record["targets"] = [record["target"], second]
    mounts = [
        {"source": "x", "options": {"vers": "4.1"}, "effective_options": None},
        {"source": "/dev/sdb", "options": {"attr2": "", "zzsiteopt": ""}},
    ]
    record["node_facts"] = node_facts(mounts=mounts)
    assert scrub_main(scrub_args(tmp_path, json.dumps(record))) == 0
    out = json.loads((tmp_path / "out" / "a.json").read_text())
    assert [m["options"] for m in out["node_facts"][0]["mounts"]] == [
        {"vers": "4.1"},
        {"attr2": ""},
    ]


def test_scrub_keeps_a_node_without_the_mount(tmp_path: Path) -> None:
    """A node with no facts of the target's mount keeps its null entry."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["node_facts"] = node_facts(mounts=[None])
    assert scrub_main(scrub_args(tmp_path, json.dumps(record))) == 0
    out = json.loads((tmp_path / "out" / "a.json").read_text())
    assert out["node_facts"][0]["mounts"] == [None]


def test_scrub_keeps_a_mount_without_effective_options(tmp_path: Path) -> None:
    """A node's mount whose `opts:` line was not read keeps its null
    `effective_options`."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    mount = {"source": "x", "options": {"rw": ""}, "effective_options": None}
    record["node_facts"] = node_facts(mounts=[mount])
    assert scrub_main(scrub_args(tmp_path, json.dumps(record))) == 0
    out = json.loads((tmp_path / "out" / "a.json").read_text())
    assert out["node_facts"][0]["mounts"] == [mount]


def test_scrub_neutralizes_owner_ids_of_node_mounts() -> None:
    """The uid and gid that FUSE shows in each node's mount of a target become
    `1000`, as in the target's own options."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    owner = {"user_id": "4242", "group_id": "77", "rw": ""}
    record["target"] |= {"fs_type": "fuse.sshfs", "mount_options": dict(owner)}
    mount = {"source": "x", "options": owner, "effective_options": owner}
    record["node_facts"] = node_facts(mounts=[mount])
    (out,) = scrub([record])
    neutral = {"user_id": "1000", "group_id": "1000", "rw": ""}
    assert out["node_facts"][0]["mounts"] == [
        {"source": "x", "options": neutral, "effective_options": neutral}
    ]


PLAN = """schema: prism.plan/v1
name: conda
intent: conda
targets: {nfs: /scratch/alice/c1}
jobs:
  - name: conda
    scenario: workflow.conda
    target: nfs
    ranks: 1
    params: {spec: /scratch/alice/c1/spec.txt}
"""


def conda_record() -> tuple[dict[str, Any], str]:
    """A record of the job of `PLAN`, and its job id."""
    old = job_id_of(
        "workflow.conda", {"spec": "/scratch/alice/c1/spec.txt"}, "nfs", 1, 0
    )
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record |= {"job_id": old, "params": {"spec": "/scratch/alice/c1/spec.txt"}}
    return record, old


def neighbor_record() -> str:
    """A record of the job id of `PLAN` whose params the scrub keeps and whose
    neighbor's params it renames."""
    record, _ = conda_record()
    neighbor = {
        "ranks": 1,
        "scenario": "data.write",
        "params": {"dir": "/scratch/alice/c1/n"},
    }
    return json.dumps(record | {"params": {"ops": 1}, "neighbor": neighbor})


def test_scrub_recomputes_job_ids_from_plans(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A record whose params the scrub renamed gets the job id that the plan,
    renamed the same way and written beside it, expands to, and an address that
    only the plan holds takes a placeholder after the record's."""
    record, old = conda_record()
    plan = PLAN.replace("intent: conda", "intent: conda on 10.20.30.40 or fd00::77")
    assert scrub_main(scrub_args(tmp_path, json.dumps(record), plan)) == 0
    out = json.loads((tmp_path / "out" / "a.json").read_text())
    report = json.loads(capsys.readouterr().out)
    new = job_id_of("workflow.conda", {"spec": "/mnt/c1/spec.txt"}, "nfs", 1, 0)
    assert (out["params"], out["job_id"]) == ({"spec": "/mnt/c1/spec.txt"}, new)
    assert report == {
        "records": 1,
        "side_files": 0,
        "readings": 0,
        "dropped_options": {"nfs": ["group_id", "user_id", "x-addrs"]},
        "job_ids": {old: new},
    }
    assert out["target"]["mount_options"]["clientaddr"] == "192.0.2.2"
    assert (tmp_path / "out" / "plan-p0.yaml").read_text() == PLAN.replace(
        "/scratch/alice/c1", "/mnt/c1"
    ).replace("intent: conda", "intent: conda on 192.0.2.3 or 2001:db8::1")


@pytest.mark.parametrize(
    ("plans", "record", "message"),
    [
        pytest.param(
            [],
            None,
            "params or neighbor of a changed and job {old} is in no --plan; pass the"
            " plan that ran it, which the scrub expands without a run profile\n",
            id="no-plan",
        ),
        pytest.param(
            [],
            neighbor_record(),
            "params or neighbor of a changed and job {old} is in no --plan",
            id="no-plan-neighbor",
        ),
        pytest.param(["jobs: 3\n"], None, "plan has 5 errors", id="bad-plan"),
        pytest.param(
            [PLAN + "# moved from /scratch/alice/c1_old\n"],
            None,
            "the scrub left /scratch/alice/c1 in plan-p0.yaml",
            id="plan-left",
        ),
        pytest.param(
            [PLAN.replace("{nfs: ", "{other: /scratch/bob/c9, nfs: ")],
            None,
            "the scrub left path /scratch/bob/c9 in plan-p0.yaml",
            id="plan-path",
        ),
        pytest.param(
            [PLAN.replace("intent: conda", "intent: conda on filer9.corp.example")],
            None,
            "the scrub left host name filer9.corp.example in plan-p0.yaml",
            id="plan-host",
        ),
        pytest.param([], "{}", "{tmp}/a.json is not a run record: ", id="no-record"),
        pytest.param([], "[", "{tmp}/a.json is not a run record: ", id="no-json"),
        pytest.param(
            [],
            json.dumps(private_record("a", ["status"], "/scratch/alice/c1")),
            "the scrubbed a is not a run record: ",
            id="scrubbed-no-record",
        ),
    ],
)
def test_scrub_refuses_with_exit_2_and_writes_nothing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    plans: list[str],
    record: str | None,
    message: str,
) -> None:
    """A record whose job id would go stale, a plan that does not load or still
    holds a private string after the renames, a file that is no run record, or
    a record that the renames make none, as host `status` does to the key of
    that name, exits 2 with the reason and writes nothing."""
    conda, old = conda_record()
    args = scrub_args(tmp_path, record or json.dumps(conda), *plans)
    assert scrub_main(args) == 2
    expected = message.format(old=old, tmp=tmp_path)
    assert capsys.readouterr().err.startswith(f"scrub_records.py: {expected}")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "options",
    [
        "vers=4.1,zzsiteopt=corpvendor",
        "zzsiteopt=corpvendor,vers=4.1",
        "zzsiteopt,vers=4.1",
        "vers=4.1,zzsiteopt,rw",
        "vers=4.1,zzsiteopt",
        "vers=4.1,zzsiteopt seen late",
    ],
)
def test_scrub_refuses_a_dropped_option_left_in_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], options: str
) -> None:
    """A dropped option that a message still names as `name=` or as an item of a
    list of options, as the list that ends a `coord.visibility` semantics
    example does, exits 2 naming it and writes nothing."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["target"]["mount_options"]["zzsiteopt"] = "corpvendor"
    example = f"b0 seen after 5.0 s, mount options {options}"
    record["semantics"] = [
        {
            "property": "visible_within_timeout",
            "promised": False,
            "checked": 1,
            "violations": 0,
            "timed_out": 1,
            "example": example,
        }
    ]
    assert scrub_main(scrub_args(tmp_path, json.dumps(record))) == 2
    assert capsys.readouterr().err == (
        "scrub_records.py: the scrub left mount option zzsiteopt in a.json\n"
    )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "message",
    [
        "short read of data, 4 KiB left",
        "short read of data",
        "metadata=4096 short",
        "short read of shard_0,dataset_1",
    ],
)
def test_scrub_passes_a_dropped_option_named_as_a_word(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], message: str
) -> None:
    """A message that holds a dropped option's name as a word, not as `name=` or
    as an item of a list of options, passes unchanged."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    options = {"rw": "", "relatime": "", "data": "ordered"}
    record["target"] |= {"fs_type": "ext4", "mount_options": options}
    record["error"]["message"] = message
    assert scrub_main(scrub_args(tmp_path, json.dumps(record))) == 0
    out = json.loads((tmp_path / "out" / "a.json").read_text())
    assert out["error"]["message"] == message
    assert json.loads(capsys.readouterr().out)["dropped_options"] == {"ext4": ["data"]}


@pytest.mark.parametrize("missing", ["--plan", "record"])
def test_scrub_refuses_a_missing_file_with_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], missing: str
) -> None:
    """A plan or a record that cannot be read exits 2 naming it and writes
    nothing."""
    gone = tmp_path / "gone"
    args = scrub_args(tmp_path, json.dumps(conda_record()[0]), PLAN)
    args += ["--plan", str(gone)] if missing == "--plan" else [str(gone)]
    assert scrub_main(args) == 2
    assert capsys.readouterr().err == (
        f"scrub_records.py: cannot read {gone}: No such file or directory\n"
    )
    assert not (tmp_path / "out").exists()


def lustre_record() -> dict[str, Any]:
    """A one-node record on a Lustre filesystem named `corpfs1`, with its lock
    namespaces and metadata clients in its client counters, and its node's
    kernel and CPU model."""
    doc = private_record("a", ["n17"], "/lustre/alice/c1")
    doc["target"] |= {
        "fs_type": "lustre",
        "mount_source": "10.9.8.7@tcp:/corpfs1",
        "mount_options": {"flock": ""},
    }
    devices = [
        "corpfs1-MDT0000-mdc-ffff888812345000",
        "corpfs1-OST000a-osc-ffff888812345678",
    ]
    doc["phases"][0]["client"] = [
        {
            "node": 0,
            "ldlm": {d: {"lock_count": 5, "lru_size": 100} for d in devices},
            "mdc_max_rpcs_in_flight": {devices[0]: 8},
        }
    ]
    doc["node_facts"] = node_facts(
        kernel="6.1.0-7.corpcloud.x86_64",
        cpu_model="Corp(R) CPU 9999X",
        sources={"kernel": "/proc/sys/kernel/osrelease"},
    )
    return doc


def test_scrub_renames_lustre_names_jobs_and_node_facts(tmp_path: Path) -> None:
    """A Lustre filesystem's name becomes `lustre0` and each client instance
    `clientN` in its device keys, a filesystem that only a side file names
    `lustre1`, each Slurm job id of a side file's cgroup path `job_0N`, and the
    node's kernel and CPU model placeholders, while the counts stay."""
    raw = (
        b'{"cgroup": "0::/system.slice/slurmstepd.scope/job_987654/step_0/user",'
        b' "peer": "corpfs2-MDT0000-mdc-ffff888812345678"}'
    )
    record = lustre_record()
    record["side_files"] = [
        {
            "path": "a-agent/r0-steady.json",
            "kind": "raw",
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    ]
    src = tmp_path / "in"
    (src / "a-agent").mkdir(parents=True)
    (src / "a.json").write_text(json.dumps(record))
    (src / "a-agent" / "r0-steady.json").write_bytes(raw)
    assert scrub_main([str(tmp_path / "out"), str(src / "a.json")]) == 0
    out = json.loads((tmp_path / "out" / "a.json").read_text())
    (client,) = out["phases"][0]["client"]
    assert client["ldlm"] == {
        "lustre0-MDT0000-mdc-client0": {"lock_count": 5, "lru_size": 100},
        "lustre0-OST000a-osc-client1": {"lock_count": 5, "lru_size": 100},
    }
    assert client["mdc_max_rpcs_in_flight"] == {"lustre0-MDT0000-mdc-client0": 8}
    assert out["target"]["mount_source"] == "server-0:/export"
    assert out["node_facts"] == node_facts(
        kernel="kernel-1",
        cpu_model="cpu-model-1",
        sources={"kernel": "/proc/sys/kernel/osrelease"},
    )
    assert (tmp_path / "out" / "a-agent" / "r0-steady.json").read_text() == (
        '{"cgroup": "0::/system.slice/slurmstepd.scope/job_01/step_0/user",'
        ' "peer": "lustre1-MDT0000-mdc-client1"}'
    )


@pytest.mark.parametrize(
    ("text", "left"),
    [
        pytest.param('{"cgroup": "/job_987654/step_0"}', "job_987654", id="job"),
        pytest.param(
            '{"ldlm": {"corpfs1-OST0001-osc-client0": {}}}', "corpfs1", id="fs"
        ),
        pytest.param(
            '{"ldlm": {"lustre0-OST0001-osc-ffff9b3c7e2d5000": {}}}',
            "ffff9b3c7e2d5000, lustre0",
            id="client",
        ),
        pytest.param('{"kernel": "6.1.0-7.corpcloud"}', "a kernel fact", id="kernel"),
        pytest.param('{"cpu_model": "Corp(R) CPU"}', "a cpu_model fact", id="cpu"),
    ],
)
def test_check_left_fails_on_private_names_it_was_not_given(
    text: str, left: str
) -> None:
    """A Slurm job id, a Lustre device's filesystem name or client instance, or a
    node's kernel or CPU model that no placeholder replaced fails the scrub,
    though the scrub never collected it."""
    with pytest.raises(ValueError, match=f"the scrub left {left} in the records"):
        check_left({}, text)


def test_check_left_accepts_placeholders_and_fact_sources() -> None:
    check_left(
        {"job_987654": "job_01", "corpfs1": "lustre0"},
        '{"cgroup": "/job_01/step_0", "ldlm": {"lustre0-OST0001-osc-client0": {}}, '
        '"kernel": "kernel-1", "sources": {"kernel": "/proc/sys/kernel/osrelease"}}',
    )


def test_scrub_numbers_around_each_kind_of_placeholder() -> None:
    """A host, mount source, Lustre filesystem name, job, kernel, and CPU model
    already in placeholder form keeps it, and each new original takes the next
    number that none holds. A Slurm job id is never of the form `job_0N`."""
    record = private_record("a", ["host-00", "n17"], "/scratch/alice/c1")
    lustre = {"fs_type": "lustre", "mount_options": {}}
    record["targets"] = [
        record["target"] | lustre | {"mount_source": "server-0:/export"},
        record["target"]
        | lustre
        | {
            "path_template": "/scratch/alice/c2",
            "path": "/scratch/alice/c2",
            "mount_source": "10.9.8.7@tcp:/corpfs1",
        },
    ]
    record["target"] = record["targets"][0]
    record["phases"][0]["client"] = [
        {"node": 0, "ldlm": {"lustre0-MDT0000-mdc-client0": {}}},
        {"node": 1, "ldlm": {"corpfs1-MDT0000-mdc-client0": {}}},
    ]
    record["params"] = {"tag": "job_01 job_4242"}
    record["node_facts"] = [
        node_facts(node=0, kernel="kernel-1", cpu_model="cpu-model-1")[0],
        node_facts(node=1, kernel="6.1.0", cpu_model="Corp(R) CPU")[0],
    ]
    (out,) = scrub([record])
    assert out["ranks"]["nodes"] == ["host-00", "host-01"]
    assert [t["mount_source"] for t in out["targets"]] == [
        "server-0:/export",
        "server-1:/export",
    ]
    assert [list(c["ldlm"]) for c in out["phases"][0]["client"]] == [
        ["lustre0-MDT0000-mdc-client0"],
        ["lustre1-MDT0000-mdc-client0"],
    ]
    assert out["params"] == {"tag": "job_01 job_02"}
    assert [(f["kernel"], f["cpu_model"]) for f in out["node_facts"]] == [
        ("kernel-1", "cpu-model-1"),
        ("kernel-2", "cpu-model-2"),
    ]


def test_scrub_keeps_every_gate_record_option(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every mount option of the local gate records, btrfs and FUSE ones
    included, is generic or on its type's list, so a scrub drops none."""
    records = sorted(str(p) for p in (GATE_RECORDS / "local").glob("*.json"))
    assert scrub_main([str(tmp_path), *records]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "records": 11,
        "side_files": 0,
        "readings": 0,
        "dropped_options": {},
        "job_ids": {},
    }


def test_gate_records_draw(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    records = sorted(str(p) for p in (GATE_RECORDS / "local").glob("*.json"))
    assert main(["report", *records, "--out", str(tmp_path), "--json"]) == 0
    capsys.readouterr()
    page = (tmp_path / "evidence.html").read_text()
    assert re.findall(r'<section id="([^"]+)"><h2>', page) == [
        "posix",
        "hazards",
        "issues",
        "evidence",
        "provenance",
        "disclosure",
    ]
    index = (tmp_path / "explorer" / "index.html").read_text()
    assert index.count('href="run.html?run=') == 1


def test_scrub_renames_lustre_names_of_the_failed_phase() -> None:
    """A Lustre filesystem name that only a failed phase's client readings hold is
    renamed like one in a phase's readings."""
    record = private_record("a", ["host-00"], "/scratch/alice/c1")
    record["target"] |= {"fs_type": "lustre", "mount_source": "server-0:/export"}
    record["failed_phase"] = {
        "name": "steady",
        "client": [{"node": 0, "ldlm": {"corpfs9-OST0001-osc-client0": {}}}],
        "node_counters": [],
        "mount_state": [],
    }
    (out,) = scrub([record])
    assert list(out["failed_phase"]["client"][0]["ldlm"]) == [
        "lustre0-OST0001-osc-client0"
    ]


RANKS = {
    "schema_version": "prism.ranks/v1",
    "run_id": "a",
    "phases": [{"name": "n17", "ranks": []}],
}
"""A ranks file of record `a` whose one phase is named like the host `n17`."""
RANKS_GZ = gzip.compress(json.dumps(RANKS).encode())


def campaign(root: Path, record: dict[str, Any], sides: dict[str, bytes]) -> Path:
    """Write the campaign dir `root/c`, whose records dir holds `record` as
    `a.json`, listing each side file of `sides`, its bytes by path, with its
    kind and sha256, and those files, and return it."""
    records = root / "c" / "records"
    records.mkdir(parents=True)
    record["side_files"] = []
    for rel, data in sides.items():
        kind = "ranks" if rel.endswith(".gz") else "raw"
        sha = hashlib.sha256(data).hexdigest()
        record["side_files"].append({"path": rel, "kind": kind, "sha256": sha})
        (records / rel).parent.mkdir(parents=True, exist_ok=True)
        (records / rel).write_bytes(data)
    (records / "a.json").write_text(json.dumps(record))
    return root / "c"


SIDES = {
    "a.ranks.json.gz": RANKS_GZ,
    "a-swarm/r1-visibility.json": b'{"witness": "/scratch/alice/c1/boards/b0"}',
}


def files_under(root: Path) -> dict[str, bytes]:
    """Return the bytes of each file under `root`, by its path there."""
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


def test_dir_mode_side_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--dir` writes a campaign's records dir under `OUT/records`: the ranks file
    renamed and gzipped again with no time in its header, the raw doc renamed,
    and in the record the sha256 of each side file as written, so a second
    scrub of OUT writes the same bytes."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    src = campaign(tmp_path, record, SIDES)
    assert scrub_main(["--dir", str(tmp_path / "out"), str(src)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "records": 1,
        "side_files": 2,
        "readings": 0,
        "dropped_options": {"nfs": ["group_id", "user_id", "x-addrs"]},
        "job_ids": {},
    }
    out = tmp_path / "out" / "records"
    ranks = (out / "a.ranks.json.gz").read_bytes()
    assert ranks[4:8] == bytes(4)
    assert json.loads(gzip.decompress(ranks)) == RANKS | {
        "phases": [{"name": "host-00", "ranks": []}]
    }
    assert (out / "a-swarm" / "r1-visibility.json").read_bytes() == (
        b'{"witness": "/mnt/c1/boards/b0"}'
    )
    written = json.loads((out / "a.json").read_text())
    assert {s["path"]: s["sha256"] for s in written["side_files"]} == {
        rel: hashlib.sha256((out / rel).read_bytes()).hexdigest() for rel in SIDES
    }
    assert scrub_main(["--dir", str(tmp_path / "again"), str(tmp_path / "out")]) == 0
    assert files_under(tmp_path / "again") == files_under(tmp_path / "out")


NEUTRAL = json.dumps(RANKS | {"phases": [{"name": "steady", "ranks": []}]})
"""The JSON of a ranks file that the scrub leaves as it was."""


@pytest.mark.parametrize(
    ("plain", "mtime", "name", "kept"),
    [
        pytest.param(NEUTRAL, 0, b"", True, id="unchanged"),
        pytest.param(NEUTRAL, 1, b"", False, id="time"),
        pytest.param(NEUTRAL, 0, b"alice-c1.json", False, id="name"),
        pytest.param(json.dumps(RANKS), 0, b"", False, id="renamed"),
    ],
)
def test_dir_mode_keeps_an_unchanged_ranks_file(
    tmp_path: Path, plain: str, mtime: int, name: bytes, kept: bool
) -> None:
    """A ranks file whose JSON the scrub leaves as it was keeps its bytes, which
    another zlib would compress differently, and one with a time or a file name
    in its header, or with JSON that the scrub renames, is gzipped again with
    neither."""
    packed = bytearray(gzip.compress(plain.encode(), mtime=mtime))
    packed[9] = 7  # an OS byte that no Python writes
    if name:
        packed[3] = 0x08  # FNAME, as `gzip FILE` writes
        packed[10:10] = name + b"\0"
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    src = campaign(tmp_path, record, {"a.ranks.json.gz": bytes(packed)})
    assert scrub_main(["--dir", str(tmp_path / "out"), str(src)]) == 0
    out = (tmp_path / "out" / "records" / "a.ranks.json.gz").read_bytes()
    assert (out == packed) is kept
    assert out[3:8] == bytes(5)


@pytest.mark.parametrize(
    ("sides", "message"),
    [
        pytest.param(
            {"a.ranks.json.gz": None},
            "a lists side file a.ranks.json.gz, which is missing",
            id="missing",
        ),
        pytest.param(
            {"a-swarm/r1-visibility.json": b"{}"},
            "a-swarm/r1-visibility.json does not match its sha256 in a",
            id="sha256",
        ),
    ],
)
def test_dir_mode_missing_side_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sides: dict[str, bytes | None],
    message: str,
) -> None:
    """`--dir` refuses a side file that a record lists and that is missing or
    holds other bytes than its sha256 names, with exit 2, and writes nothing."""
    src = campaign(tmp_path, private_record("a", ["n17"], "/scratch/alice/c1"), SIDES)
    for rel, data in sides.items():
        if data is None:
            (src / "records" / rel).unlink()
        else:
            (src / "records" / rel).write_bytes(data)
    assert scrub_main(["--dir", str(tmp_path / "out"), str(src)]) == 2
    assert capsys.readouterr().err == f"scrub_records.py: {message}\n"
    assert sorted(os.listdir(tmp_path)) == ["c"]


def test_dir_mode_takes_one_campaign_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--dir` with two dirs is a usage error, and a dir whose records dir is
    missing or holds no record exits 2 naming it."""
    with pytest.raises(SystemExit) as exit_info:
        scrub_main(["--dir", str(tmp_path / "out"), str(tmp_path), str(tmp_path)])
    assert exit_info.value.code == 2
    assert capsys.readouterr().err.endswith("error: --dir takes one campaign dir\n")
    message = f"scrub_records.py: {tmp_path / 'records'} holds no record\n"
    assert scrub_main(["--dir", str(tmp_path / "out"), str(tmp_path)]) == 2
    assert capsys.readouterr().err == message
    (tmp_path / "records").mkdir()
    assert scrub_main(["--dir", str(tmp_path / "out"), str(tmp_path)]) == 2
    assert capsys.readouterr().err == message
    assert sorted(os.listdir(tmp_path)) == ["records"]


def test_scrub_refuses_an_out_dir_that_holds_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = scrub_args(tmp_path, json.dumps(private_record("a", ["n17"], "/x/c1")))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old.json").write_text("{}")
    assert scrub_main(args) == 2
    assert capsys.readouterr().err == (
        f"scrub_records.py: OUT {tmp_path / 'out'} is not empty\n"
    )
    assert os.listdir(tmp_path / "out") == ["old.json"]


@pytest.mark.parametrize(
    ("data", "host", "message"),
    [
        pytest.param(b"x", "n17", "{side} is not a ranks file: ", id="no-gzip"),
        pytest.param(
            RANKS_GZ[:-12], "n17", "{side} is not a ranks file: ", id="truncated"
        ),
        pytest.param(
            RANKS_GZ[:10] + bytes([RANKS_GZ[10] ^ 0xFF]) + RANKS_GZ[11:],
            "n17",
            "{side} is not a ranks file: ",
            id="corrupt",
        ),
        pytest.param(
            gzip.compress(b"{}"), "n17", "{side} is not a ranks file: ", id="no-ranks"
        ),
        pytest.param(
            RANKS_GZ,
            "ranks",
            "the scrubbed a.ranks.json.gz is not a ranks file: ",
            id="scrubbed-no-ranks",
        ),
    ],
)
def test_scrub_refuses_a_ranks_file_that_is_none(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    data: bytes,
    host: str,
    message: str,
) -> None:
    """A ranks side file that is no gzip of a ranks file, or that the renames
    make none, as host `ranks` does to the key of that name, exits 2 naming it
    and writes nothing."""
    record = private_record("a", [host], "/scratch/alice/c1")
    record["side_files"] = [
        {"path": "a.ranks.json.gz", "kind": "ranks", "sha256": "0" * 64}
    ]
    (tmp_path / "a.ranks.json.gz").write_bytes(data)
    assert scrub_main(scrub_args(tmp_path, with_digests(record, tmp_path))) == 2
    side = tmp_path / "a.ranks.json.gz"
    assert capsys.readouterr().err.startswith(
        f"scrub_records.py: {message.format(side=side)}"
    )
    assert not (tmp_path / "out").exists()


def level(path: str) -> dict[str, Any]:
    """A cgroup level at `path` of a CPU policy document, with no quota."""
    absent = {"exists": False, "text": None}
    return {
        "path": path,
        "shared": None,
        "cpu.max": absent,
        "cpu.max.burst": absent,
        "cpuset.cpus.effective": {"exists": True, "text": "0-3"},
        "cpu.weight": {"exists": True, "text": "100"},
    }


def reading(job_id: str, node: str, **doc: Any) -> dict[str, Any]:
    """The first CPU policy reading of `node` in attempt 1 of job `job_id`, whose
    collector's document holds `doc` over an identity and a root level."""
    times = {"read_from": "2026-11-12T10:00:00Z", "read_to": "2026-11-12T10:00:01Z"}
    return {
        "schema": "prism.cpu_policy_reading/v1",
        "job_id": job_id,
        "attempt": 1,
        "node": node,
        "when": "first",
        "argv_sha256": "ab" * 32,
        "started_at": "2026-11-12T10:00:00Z",
        "finished_at": "2026-11-12T10:00:02Z",
        "outcome": "ok",
        "detail": None,
        "doc": {
            "schema": "prism.cpu_policy/v1",
            "node": node,
            **times,
            "identity": {"container": "abc123def456"},
            "levels": [level("/")],
        }
        | doc,
    }


def write_reading(src: Path, doc: dict[str, Any]) -> None:
    """Write the reading `doc` where the policy dir of the campaign dir `src`
    keeps it."""
    path = src / "policy" / doc["job_id"] / doc["node"] / "1-first.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(doc))


def test_policy_readings_renamed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--dir` writes each reading of the campaign's policy dir where its renamed
    job, node, attempt, and `when` put it, with the node renamed as in the
    records, each identity value that names a container and no host renamed to
    one `ctr-N` everywhere, the cgroup path that holds it included, its integers
    kept, and an address that only its detail holds renamed, so `prism report`
    still finds it."""
    record, old = conda_record()
    record["ranks"] |= {"nodes": ["node0017"], "node_hosts": ["node0017"]}
    src = campaign(tmp_path, record, {})
    scope = "/system.slice/docker-{}.scope"
    identity = {"container": "abc123def456", "host": "node0017", "start": 77}
    levels = [level("/"), level(scope.format("abc123def456"))]
    detail = {"detail": "stderr: ssh 10.9.8.7 slow"}
    doc = reading(old, "node0017", identity=identity, levels=levels) | detail
    write_reading(src, doc)
    (tmp_path / "p0.yaml").write_text(PLAN)
    plan = ["--plan", str(tmp_path / "p0.yaml")]
    assert scrub_main([*plan, "--dir", str(tmp_path / "out"), str(src)]) == 0
    new = job_id_of("workflow.conda", {"spec": "/mnt/c1/spec.txt"}, "nfs", 1, 0)
    report = json.loads(capsys.readouterr().out)
    assert (report["readings"], report["job_ids"]) == (1, {old: new})
    path = tmp_path / "out" / "policy" / new / "host-00" / "1-first.json"
    assert json.loads(path.read_text()) == reading(
        new,
        "host-00",
        identity={"container": "ctr-0", "host": "host-00", "start": 77},
        levels=[level("/"), level(scope.format("ctr-0"))],
    ) | {"detail": "stderr: ssh 192.0.2.3 slow"}
    assert [r.job_id for r in load_readings([tmp_path / "out" / "policy"])] == [new]


JOB = "0123456789ab"


def test_policy_readings_keep_identity_values_that_name_no_container(
    tmp_path: Path,
) -> None:
    """An identity value with no digit, shorter than 8 characters, or with no
    letter stays, in the reading and in every record that holds it, while a
    container id of 8 characters in upper case beside it is renamed."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["params"] |= {"runtime": "containerd", "arch": "aarch64"}
    src = campaign(tmp_path, record, {})
    identity = {
        "container": "C0FFEE17",
        "runtime": "containerd",
        "arch": "aarch64",
        "start": "1000000000",
    }
    write_reading(src, reading(JOB, "n17", identity=identity))
    assert scrub_main(["--dir", str(tmp_path / "out"), str(src)]) == 0
    written = json.loads((tmp_path / "out" / "records" / "a.json").read_text())
    assert written["params"] == {
        "tag": "/mnt/c1/host-00.log",
        "runtime": "containerd",
        "arch": "aarch64",
    }
    path = tmp_path / "out" / "policy" / JOB / "host-00" / "1-first.json"
    assert json.loads(path.read_text())["doc"]["identity"] == identity | {
        "container": "ctr-0"
    }


@pytest.mark.parametrize(
    ("node", "sides", "where"),
    [
        pytest.param(
            None, {"a-swarm/r1-visibility.json": b'{"n": 1}'}, "{side}", id="side"
        ),
        pytest.param(None, {}, "{record}", id="record"),
        pytest.param("1", {}, "{reading}", id="reading"),
    ],
)
def test_scrub_names_a_file_whose_json_the_renames_broke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    node: str | None,
    sides: dict[str, bytes],
    where: str,
) -> None:
    """A host named like a number also renames that number where it stands
    alone, which breaks the JSON of a side file, a record, or a reading, and
    the tool exits 2 naming the first file it broke and writes nothing."""
    src = campaign(tmp_path, private_record("a", ["1"], "/scratch/alice/c1"), sides)
    if node:
        write_reading(src, reading(JOB, node))
    assert scrub_main(["--dir", str(tmp_path / "out"), str(src)]) == 2
    file = where.format(
        side="records/a-swarm/r1-visibility.json",
        record="a",
        reading=src / "policy" / JOB / "1" / "1-first.json",
    )
    assert capsys.readouterr().err.startswith(
        f"scrub_records.py: the renames broke the JSON of {file}: Expecting"
    )
    assert sorted(os.listdir(tmp_path)) == ["c"]


@pytest.mark.parametrize(
    ("doc", "message"),
    [
        pytest.param(
            reading(JOB, "n17")
            | {"outcome": "failed", "detail": "exit 1: /scratch/bob/x", "doc": None},
            "the scrub left path /scratch/bob/x in detail of {home}",
            id="detail",
        ),
        pytest.param(
            reading(JOB, "n17", identity={"/scratch/bob/x": "abc123def456"}),
            "the scrub left path /scratch/bob/x in doc.identity of {home}",
            id="identity",
        ),
        pytest.param(
            reading(
                JOB, "n17", stability_source="/scratch/bob/x", unchanged_since_ns=0
            ),
            "the scrub left path /scratch/bob/x in doc.stability_source of {home}",
            id="stability-source",
        ),
        pytest.param(
            reading(JOB, "n17")
            | {"outcome": "failed", "detail": "exit 1: ssh n170 refused", "doc": None},
            "the scrub left n17 in {home}",
            id="left",
        ),
        pytest.param(
            reading(JOB, "n17") | {"attempt": -1},
            "{path} is not a CPU policy reading: ",
            id="no-reading",
        ),
        pytest.param(
            reading(JOB, "first"),
            f"the scrubbed policy/{JOB}/host-00/1-host-00.json is not a CPU policy"
            " reading: ",
            id="scrubbed-no-reading",
        ),
    ],
)
def test_scrub_refuses_a_reading_it_cannot_scrub(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    doc: dict[str, Any],
    message: str,
) -> None:
    """A path in a reading's detail, identity, or stability source fails the
    scrub, though a level's cgroup path passes, and so does a file that is no
    reading or a reading that the renames make none, as node `first` does to
    `when`."""
    src = campaign(tmp_path, private_record("a", ["n17"], "/scratch/alice/c1"), {})
    write_reading(src, doc)
    assert scrub_main(["--dir", str(tmp_path / "out"), str(src)]) == 2
    home = f"policy/{JOB}/host-00/1-first.json"
    path = src / "policy" / JOB / doc["node"] / "1-first.json"
    assert capsys.readouterr().err.startswith(
        f"scrub_records.py: {message.format(home=home, path=path)}"
    )
    assert sorted(os.listdir(tmp_path)) == ["c"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a file of mode 0")
def test_scrub_refuses_a_reading_it_cannot_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = campaign(tmp_path, private_record("a", ["n17"], "/scratch/alice/c1"), {})
    write_reading(src, reading(JOB, "n17"))
    path = src / "policy" / JOB / "n17" / "1-first.json"
    path.chmod(0)
    assert scrub_main(["--dir", str(tmp_path / "out"), str(src)]) == 2
    assert capsys.readouterr().err == (
        f"scrub_records.py: cannot read {path}: Permission denied\n"
    )


@pytest.mark.parametrize(
    ("rule", "rel"),
    [
        pytest.param(
            '"ranks_per_node": 1\t"ranks_per_node": 2', "records/a.json", id="record"
        ),
        pytest.param(
            '"attempt": 1\t"attempt": 2',
            f"policy/{JOB}/host-00/2-first.json",
            id="reading",
        ),
    ],
)
def test_scrub_refuses_a_record_or_reading_that_changes_more_than_strings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rule: str, rel: str
) -> None:
    src = campaign(tmp_path, private_record("a", ["n17"], "/scratch/alice/c1"), {})
    write_reading(src, reading(JOB, "n17"))
    (tmp_path / "rules.tsv").write_text(rule + "\n")
    args = ["--rules", str(tmp_path / "rules.tsv"), "--dir", str(tmp_path / "out")]
    assert scrub_main([*args, str(src)]) == 2
    assert capsys.readouterr().err == (
        f"scrub_records.py: the scrub changed more than strings in {rel}\n"
    )


def test_rules_file_applies_last(tmp_path: Path) -> None:
    """Each `regex<TAB>replacement` line of `--rules` applies after the renames,
    so it can match a placeholder, and empty and `#` lines are skipped."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["params"] = {"tag": "/scratch/alice/c1/proj7"}
    rules = tmp_path / "rules.tsv"
    rules.write_text("# site words\n\n/mnt/c1/proj7\t/mnt/c1/project\n")
    args = ["--rules", str(rules), *scrub_args(tmp_path, json.dumps(record))]
    assert scrub_main(args) == 0
    out = json.loads((tmp_path / "out" / "a.json").read_text())
    assert out["params"] == {"tag": "/mnt/c1/project"}


@pytest.mark.parametrize(
    ("line", "message"),
    [
        pytest.param("proj7 project", "{rules} line 1 has no tab", id="no-tab"),
        pytest.param("(\tx", "{rules} line 1: missing ), ", id="regex"),
        pytest.param("a\t\\9", "{rules} line 1: invalid group reference 9", id="group"),
    ],
)
def test_scrub_refuses_a_bad_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], line: str, message: str
) -> None:
    rules = tmp_path / "rules.tsv"
    rules.write_text(line + "\n")
    record = json.dumps(private_record("a", ["n17"], "/scratch/alice/c1"))
    assert scrub_main(["--rules", str(rules), *scrub_args(tmp_path, record)]) == 2
    expected = message.format(rules=rules)
    assert capsys.readouterr().err.startswith(f"scrub_records.py: {expected}")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("flag", ["--rules", "--denylist"])
def test_scrub_refuses_a_missing_rules_or_denylist_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    gone = tmp_path / "gone"
    record = json.dumps(private_record("a", ["n17"], "/scratch/alice/c1"))
    assert scrub_main([flag, str(gone), *scrub_args(tmp_path, record)]) == 2
    assert capsys.readouterr().err == (
        f"scrub_records.py: cannot read {gone}: No such file or directory\n"
    )


@pytest.mark.parametrize(
    "rule",
    [
        pytest.param("7777\t7778", id="number"),
        pytest.param('"b": 1\t"a": 1', id="keys"),
        pytest.param(r"\[1, 2\]\t[1]", id="list"),
        pytest.param('"zz9"\t9', id="string"),
        pytest.param('"t": true\t"t": 1', id="type"),
    ],
)
def test_scrub_refuses_a_rule_that_changes_more_than_strings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rule: str
) -> None:
    """A rule that changes a number, merges two keys, drops a list item, turns
    a string into a number, or a boolean into an integer exits 2 naming the
    file and writes nothing."""
    record = private_record("a", ["n17"], "/scratch/alice/c1")
    record["side_files"] = [
        {"path": "a-swarm/r1-race.json", "kind": "raw", "sha256": "0" * 64}
    ]
    side = {"n": 7777, "m": {"a": 1, "b": 1}, "l": [1, 2], "s": "zz9", "t": True}
    (tmp_path / "a-swarm").mkdir()
    (tmp_path / "a-swarm" / "r1-race.json").write_text(json.dumps(side))
    (tmp_path / "rules.tsv").write_text(rule.replace("\\t", "\t") + "\n")
    args = ["--rules", str(tmp_path / "rules.tsv")]
    assert (
        scrub_main([*args, *scrub_args(tmp_path, with_digests(record, tmp_path))]) == 2
    )
    assert capsys.readouterr().err == (
        "scrub_records.py: the scrub changed more than strings in"
        " a-swarm/r1-race.json\n"
    )
    assert not (tmp_path / "out").exists()


def test_denylist_hits_exit_1_and_write_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--denylist` scans the scrubbed files, inside a gzipped ranks file too,
    and on a hit prints the leak scan's document, exits 1, and leaves neither
    OUT nor its temp dir. A denylist that matches nothing writes OUT."""
    src = campaign(tmp_path, private_record("a", ["n17"], "/scratch/alice/c1"), SIDES)
    deny = tmp_path / "deny.txt"
    deny.write_text("host-00\n")
    args = ["--denylist", str(deny), "--dir", str(tmp_path / "out"), str(src)]
    assert scrub_main(args) == 1
    found = json.loads(capsys.readouterr().out)
    assert {hit["path"] for hit in found["hits"]} == {
        "records/a.json",
        "records/a.ranks.json.gz!a.ranks.json",
    }
    assert sorted(os.listdir(tmp_path)) == ["c", "deny.txt"]
    deny.write_text("host-99\n")
    assert scrub_main(args) == 0
    assert (tmp_path / "out" / "records" / "a.json").is_file()
