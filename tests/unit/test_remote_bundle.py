# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The remote bundle without a cluster: which wheel each platform gets, where wheels
come from and how fetching fails, a digest that ignores mtimes and umask, the
`bin/prism` wrapper on the host Python, and the site checks `remote deploy` makes
before it probes."""

import fcntl
import hashlib
import io
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from support.bundles import unreadable_bundle_imports, wrapper_env

from prism_bench.cli import main
from prism_bench.errors import PrismError
from prism_bench.remote import bundle
from prism_bench.remote.bundle import build_bundle, choose_wheels, fetch_wheels
from prism_bench.remote.exec import read_script
from prism_bench.remote.facts import probe
from prism_bench.sites.profile import LocalAccess

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PYPI_DIR = PACKAGE_ROOT / "tests" / "data" / "pypi"


def saved(name: str) -> dict[str, Any]:
    doc: dict[str, Any] = json.loads((PYPI_DIR / f"{name}.json").read_text())
    return doc


def release(version: str, *files: tuple[str, str]) -> dict[str, Any]:
    """Return a PyPI release document listing `files` as (filename, sha256)."""
    urls = [
        {"filename": n, "url": f"https://x/{n}", "digests": {"sha256": s}}
        for n, s in files
    ]
    return {"info": {"version": version}, "urls": urls}


def wheel(members: dict[str, int]) -> bytes:
    """Return a zip whose members, named by the keys, have the given unix modes."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, mode in members.items():
            info = zipfile.ZipInfo(name)
            info.external_attr = mode << 16
            archive.writestr(info, f"{name}\n")
    return out.getvalue()


# Stand-in Pythons by name: version, EXT_SUFFIX, platform.machine(), and
# platform.libc_ver(). python3.10 has the EXT_SUFFIX layout of a vendor build.
STANDINS = {
    "python3.10": (
        (3, 10, 9),
        ".cpython-310-vendor-1-x86_64.so",
        "x86_64",
        ("glibc", "2.34"),
    ),
    "python3.11": (
        (3, 11, 9),
        ".cpython-311-x86_64-linux-musl.so",
        "x86_64",
        ("", ""),
    ),
    "python3.12": (
        (3, 12, 3),
        ".cpython-312-x86_64-linux-gnu.so",
        "x86_64",
        ("glibc", "2.28"),
    ),
    "python3.13": (
        (3, 13, 1),
        ".cpython-313-aarch64-linux-gnu.so",
        "arm64",
        ("glibc", "2.39"),
    ),
}


def standin(bin_dir: Path, name: str) -> Path:
    """Write `bin_dir/name`, a sh script that runs this Python with the `STANDINS`
    facts of `name`, and the script's own path as `sys.executable`, patched in
    before the `-c` code it gets."""
    version, ext_suffix, machine, libc = STANDINS[name]
    path = bin_dir / name
    prelude = bin_dir / f"{name}.py"
    prelude.write_text(
        "import platform, sys, sysconfig\n"
        f"sys.version_info = {(*version, 'final', 0)!r}\n"
        f"sys.executable = {str(path)!r}\n"
        f"platform.machine = lambda: {machine!r}\n"
        f"platform.libc_ver = lambda: {libc!r}\n"
        "get = sysconfig.get_config_var\n"
        f"sysconfig.get_config_var = lambda n: {ext_suffix!r} if n == 'EXT_SUFFIX' "
        "else get(n)\n"
    )
    python, facts = shlex.quote(sys.executable), shlex.quote(str(prelude))
    path.write_text(
        f'#!/bin/sh\ncode=$2\nshift 2\nexec {python} -c "$(cat {facts})\n$code" "$@"\n'
    )
    path.chmod(0o755)
    return path


REAL = {"pydantic-core": saved("pydantic-core-2.46.5"), "PyYAML": saved("pyyaml-6.0.3")}
SYNTHETIC = {
    "x": release(
        "1.0",
        ("x-1.0-py3-none-any.whl", "a"),
        ("x-1.0-cp38-abi3-manylinux_2_17_x86_64.whl", "b"),
        ("x-1.0-cp38-abi3-manylinux_2_24_x86_64.whl", "c"),
        ("x-1.0-cp312-abi3-manylinux_2_28_x86_64.whl", "d"),
    ),
    "y": release("2.0", ("y-2.0.tar.gz", "e"), ("y-2.0-py3-none-any.whl", "f")),
    "z": release("3.0", ("z-3.0-cp311-cp311-manylinux2014_x86_64.whl", "g")),
}

# Two pure wheels, and two binary wheels whose tags name the same glibc.
TIES = {
    "w": release(
        "4.0", ("w-4.0-py2.py3-none-any.whl", "h"), ("w-4.0-py3-none-any.whl", "i")
    ),
    "v": release(
        "5.0",
        ("v-5.0-cp311-cp311-manylinux_2_17_x86_64.whl", "j"),
        ("v-5.0-cp311-cp311-manylinux2014_x86_64.whl", "k"),
    ),
}


@pytest.mark.parametrize(
    ("docs", "tag", "libc", "expected"),
    [
        pytest.param(
            REAL,
            "cp311-x86_64-glibc",
            "2.28",
            [
                "pydantic_core-2.46.5-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
                "pyyaml-6.0.3-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
            ],
            id="cp311-x86_64-glibc-2.28",
        ),
        pytest.param(
            REAL,
            "cp312-aarch64-musl",
            "1.2",
            [
                "pydantic_core-2.46.5-cp312-cp312-musllinux_1_1_aarch64.whl",
                "pyyaml-6.0.3-cp312-cp312-musllinux_1_2_aarch64.whl",
            ],
            id="cp312-aarch64-musl-1.2",
        ),
        pytest.param(
            SYNTHETIC,
            "cp311-x86_64-glibc",
            "2.28",
            [
                "x-1.0-cp38-abi3-manylinux_2_24_x86_64.whl",
                "y-2.0-py3-none-any.whl",
                "z-3.0-cp311-cp311-manylinux2014_x86_64.whl",
            ],
            id="abi3-and-pure",
        ),
        pytest.param(
            SYNTHETIC,
            "cp311-x86_64-glibc",
            "2.17",
            [
                "x-1.0-cp38-abi3-manylinux_2_17_x86_64.whl",
                "y-2.0-py3-none-any.whl",
                "z-3.0-cp311-cp311-manylinux2014_x86_64.whl",
            ],
            id="glibc-2.17-legacy-tag",
        ),
        pytest.param(
            TIES,
            "cp311-x86_64-glibc",
            "2.28",
            [
                "w-4.0-py2.py3-none-any.whl",
                "v-5.0-cp311-cp311-manylinux_2_17_x86_64.whl",
            ],
            id="ties-keep-first",
        ),
    ],
)
def test_wheel_choice(
    docs: dict[str, Any], tag: str, libc: str, expected: list[str]
) -> None:
    chosen = choose_wheels(docs, tag, libc)
    assert [w.filename for w in chosen] == expected
    pure = [w.filename.endswith("-none-any.whl") for w in chosen]
    assert [w.dest for w in chosen] == ["any" if p else tag for p in pure]
    sha = {
        f["filename"]: f["digests"]["sha256"] for d in docs.values() for f in d["urls"]
    }
    assert [w.sha256 for w in chosen] == [sha[n] for n in expected]


def test_wheel_choice_glibc_too_old() -> None:
    with pytest.raises(PrismError) as info:
        choose_wheels(REAL, "cp311-x86_64-glibc", "2.12")
    assert (info.value.kind.value, info.value.kind.exit_code) == (
        "missing_dependency",
        3,
    )
    msg = "no pydantic-core 2.46.5 wheel for cp311-x86_64-glibc-2.12"
    assert info.value.details == [{"loc": "install.platforms", "msg": msg}]


X311 = "x-1.0-cp311-cp311-manylinux_2_17_x86_64.whl"
X312 = "x-1.0-cp312-cp312-manylinux_2_17_x86_64.whl"
YANY = "y-2.0-py3-none-any.whl"
PLATFORMS = ["cp311-x86_64-glibc", "cp312-x86_64-glibc"]


def wheel_dir(tmp_path: Path) -> Path:
    """Write x for cp311 and cp312, pure y, and an x of another version."""
    wheels = tmp_path / "wh"
    wheels.mkdir()
    for name in [X311, X312, YANY, "x-0.9-cp311-cp311-manylinux_2_17_x86_64.whl"]:
        (wheels / name).write_bytes(wheel({f"{name}.txt": 0o644}))
    return wheels


def fake_pypi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: str = "") -> None:
    """Serve the wheel dir as a PyPI JSON API at a `file:` URL, listing a wrong
    sha256 for the file `bad`."""
    wheels = wheel_dir(tmp_path)
    for dist, version, names in [("x", "1.0", [X311, X312]), ("y", "2.0", [YANY])]:
        urls = []
        for name in names:
            digest = hashlib.sha256((wheels / name).read_bytes()).hexdigest()
            sha = "0" * 64 if name == bad else digest
            uri = (wheels / name).as_uri()
            urls.append({"filename": name, "url": uri, "digests": {"sha256": sha}})
        doc = tmp_path / "pypi" / dist / version / "json"
        doc.parent.mkdir(parents=True)
        doc.write_text(json.dumps({"info": {"version": version}, "urls": urls}))
    monkeypatch.setattr(bundle, "PYPI", (tmp_path / "pypi").as_uri())


@pytest.mark.parametrize("source", ["pypi", "wheelhouse"])
def test_fetch_wheels(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if source == "pypi":
        fake_pypi(tmp_path, monkeypatch)
        wheelhouse = None
    else:
        wheelhouse = wheel_dir(tmp_path)
    fetched = fetch_wheels({"x": "1.0", "y": "2.0"}, PLATFORMS, "2.28", wheelhouse)
    assert [(w.filename, w.dest) for w in fetched] == [
        (X311, "cp311-x86_64-glibc"),
        (YANY, "any"),
        (X312, "cp312-x86_64-glibc"),
    ]
    with zipfile.ZipFile(io.BytesIO(fetched[next(iter(fetched))])) as archive:
        assert archive.namelist() == [f"{X311}.txt"]


def test_fetch_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pypi(tmp_path, monkeypatch, bad=YANY)
    with pytest.raises(PrismError) as info:
        fetch_wheels({"x": "1.0", "y": "2.0"}, PLATFORMS, "2.28", None)
    assert (info.value.kind.value, info.value.kind.exit_code) == ("context_conflict", 2)
    real = hashlib.sha256((tmp_path / "wh" / YANY).read_bytes()).hexdigest()
    msg = f"{YANY} has sha256 {real}, and PyPI lists {'0' * 64}"
    assert info.value.details == [{"loc": "--wheelhouse", "msg": msg}]

    monkeypatch.undo()
    for name in ["NO_PROXY", "no_proxy"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    with pytest.raises(PrismError) as info:
        fetch_wheels({"x": "1.0"}, PLATFORMS, "2.28", None)
    assert (info.value.kind.value, info.value.kind.exit_code) == (
        "missing_dependency",
        3,
    )
    [detail] = info.value.details
    assert detail["loc"] == "--wheelhouse"
    tail = "; set HTTPS_PROXY or pass --wheelhouse DIR"
    assert re.fullmatch(rf"cannot reach PyPI \(.+\){tail}", detail["msg"])


def test_digest_stable(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "__pycache__").mkdir()
    for name in ["__init__.py", "sub/data.json", "__pycache__/x.pyc", "y.pyc"]:
        (src / name).write_text(name)
    wheels = {
        bundle.Wheel("w", "w.whl", "", "", "cp311-x86_64-glibc"): wheel(
            {"w/run": 0o755, "w/__init__.py": 0o600, "w/": 0o755}
        )
    }
    first, digest = build_bundle(src, wheels, "/opt/py 3/bin/python")
    later = 86400 + os.stat(src / "__init__.py").st_mtime
    for path in src.rglob("*"):
        os.utime(path, (later, later))
    old_umask = os.umask(0o077)
    try:
        second, digest2 = build_bundle(src, wheels, "/opt/py 3/bin/python")
    finally:
        os.umask(old_umask)

    assert re.fullmatch("[0-9a-f]{12}", digest)
    assert (digest2, second) == (digest, first)
    assert hashlib.sha256(first).hexdigest()[:12] == digest
    with tarfile.open(fileobj=io.BytesIO(first)) as tar:
        members = tar.getmembers()
        wrapper = tar.extractfile("bin/prism")
        assert wrapper is not None
        assert b"PY=${PRISM_PYTHON:-'/opt/py 3/bin/python'}\n" in wrapper.read()
    assert [(m.name, m.mode, m.type) for m in members] == [
        ("SHA256SUMS", 0o644, tarfile.REGTYPE),
        ("bin/prism", 0o755, tarfile.REGTYPE),
        ("deps/cp311-x86_64-glibc/w/__init__.py", 0o644, tarfile.REGTYPE),
        ("deps/cp311-x86_64-glibc/w/run", 0o755, tarfile.REGTYPE),
        ("src/prism_bench/__init__.py", 0o644, tarfile.REGTYPE),
        ("src/prism_bench/sub/data.json", 0o644, tarfile.REGTYPE),
    ]
    assert {(m.mtime, m.uid, m.gid, m.uname, m.gname) for m in members} == {
        (0, 0, 0, "", "")
    }


@pytest.mark.skipif(
    shutil.which("sha256sum") is None,
    reason="sha256sum runs only on the cluster, in deploy.sh and submit.sh",
)
@pytest.mark.parametrize(
    ("fault", "code"),
    [(None, 0), ("missing", 1), ("changed", 1)],
)
def test_bundle_sums(tmp_path: Path, fault: str | None, code: int) -> None:
    """`sha256sum -c SHA256SUMS`, the check deploy runs before it reuses a bundle
    and submit before it runs one, passes on the unpacked bundle and fails once a
    scratch purge deletes a module that is never imported, or a file changes."""
    src = tmp_path / "src"
    (src / "scenarios").mkdir(parents=True)
    for name in ["__init__.py", "scenarios/metadata.py"]:
        (src / name).write_text(name)
    wheels = {
        bundle.Wheel("w", "w.whl", "", "", "cp311-x86_64-glibc"): wheel(
            {"w/__init__.py": 0o644}
        )
    }
    tar, _ = build_bundle(src, wheels, "python3")
    root = tmp_path / "bundle"
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        archive.extractall(root, filter="data")
    if fault == "missing":
        (root / "src" / "prism_bench" / "scenarios" / "metadata.py").unlink()
    elif fault == "changed":
        (root / "deps" / "cp311-x86_64-glibc" / "w" / "__init__.py").write_text("")
    check = subprocess.run(
        ["sha256sum", "-c", "SHA256SUMS"], cwd=root, capture_output=True, check=False
    )
    assert check.returncode == code
    listed = (root / "SHA256SUMS").read_text().splitlines()
    assert [line.split("  ", 1)[1] for line in listed] == [
        "bin/prism",
        "deps/cp311-x86_64-glibc/w/__init__.py",
        "src/prism_bench/__init__.py",
        "src/prism_bench/scenarios/metadata.py",
    ]


@pytest.mark.parametrize(
    ("env", "name", "tag_dir", "code", "stdout", "stderr"),
    [
        pytest.param(
            {"PRISM_BUNDLE_DIGEST": "stale"},
            "bundle",
            True,
            0,
            "bundled ['--x'] 1 None\n",
            "",
            id="cwd-shadow",
        ),
        pytest.param(
            {},
            "0123456789ab",
            True,
            0,
            "bundled ['--x'] 1 0123456789ab\n",
            "",
            id="deployed-digest",
        ),
        # The layout a deploy makes: <digest>-<rand>, reached through links.
        pytest.param(
            {},
            "0123456789ab-k3f9z2",
            True,
            0,
            "bundled ['--x'] 1 0123456789ab\n",
            "",
            id="deployed-copy",
        ),
        pytest.param(
            {"PRISM_PYTHON": "/nonexistent/python"},
            "bundle",
            True,
            3,
            "",
            "prism: needs Python 3.10+, cannot run /nonexistent/python\n",
            id="missing-python",
        ),
        pytest.param(
            {},
            "bundle",
            False,
            3,
            "",
            "prism: no deps for cp310-x86_64-glibc; add it to install.platforms\n",
            id="no-deps",
        ),
    ],
)
def test_wrapper(
    env: dict[str, str],
    name: str,
    tag_dir: bool,
    code: int,
    stdout: str,
    stderr: str,
    tmp_path: Path,
) -> None:
    """The wrapper runs the bundled source and deps, and exports the bundle's
    directory name as `PRISM_BUNDLE_DIGEST` when it is a deploy's 12 hex digits,
    also through the `current` link that `--promote` makes."""
    # A namespace src/prism_bench would lose the import to the installed package.
    src = tmp_path / "stub"
    src.mkdir()
    (src / "__init__.py").write_text("")
    (src / "__main__.py").write_text(
        "import os, sys, yaml\nprint(yaml.WHERE, sys.argv[1:], sys.flags.no_user_site, "
        "os.environ.get('PRISM_BUNDLE_DIGEST'))\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tar, _ = build_bundle(src, {}, str(standin(bin_dir, "python3.10")))
    root = tmp_path / name
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        archive.extractall(root, filter="data")
    (root / "deps" / "any").mkdir(parents=True)
    (root / "deps" / "any" / "yaml.py").write_text("WHERE = 'bundled'\n")
    if tag_dir:
        (root / "deps" / "cp310-x86_64-glibc").mkdir()
    (tmp_path / "current").symlink_to(name)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    (cwd / "yaml.py").write_text("raise SystemExit('SHADOWED')\n")
    done = subprocess.run(
        [str(tmp_path / "current" / "bin" / "prism"), "--x"],
        cwd=cwd,
        env={**wrapper_env(), **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stdout, done.stderr) == (code, stdout, stderr)
    assert not list(root.rglob("__pycache__"))


def _platform_tag() -> str:
    """Return the dependency tag the wrapper selects for this interpreter."""
    arch = {"arm64": "aarch64"}.get(platform.machine(), platform.machine())
    libc = "glibc" if platform.libc_ver()[0] == "glibc" else "musl"
    return f"cp{sys.version_info.major}{sys.version_info.minor}-{arch}-{libc}"


@pytest.fixture
def stub_bundle(tmp_path: Path) -> tuple[Path, str]:
    """Build and unpack a small bundle with wheels for this interpreter and any."""
    src = tmp_path / "stub"
    (src / "remote").mkdir(parents=True)
    (src / "__init__.py").touch()
    (src / "__main__.py").write_text(
        "import prism_bench\nprint(prism_bench.__file__)\n"
        "import os\n"
        "if probe := os.environ.get('STUB_READY_PROBE'):\n"
        "    import fcntl\n"
        "    from pathlib import Path\n"
        "    with (Path(prism_bench.__file__).parents[2] / 'READY').open('rb') as fd:\n"
        "        try:\n"
        "            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "        except BlockingIOError:\n"
        "            state = 'held'\n"
        "        else:\n"
        "            state = 'free'\n"
        "    Path(probe).write_text(state)\n"
    )
    stage = PACKAGE_ROOT / "src" / "prism_bench" / "remote" / "stage.py"
    if stage.is_file():
        shutil.copyfile(stage, src / "remote" / "stage.py")
    tag = _platform_tag()
    tar, digest = build_bundle(
        src,
        {
            bundle.Wheel("pure", "pure.whl", "", "", "any"): wheel({"pure.py": 0o644}),
            bundle.Wheel("native", "native.whl", "", "", tag): wheel(
                {"native.py": 0o644}
            ),
        },
        sys.executable,
    )
    copy = tmp_path / f"{digest}-x"
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        archive.extractall(copy, filter="data")
    (copy / "bundle.tar").write_bytes(tar)
    return copy, digest


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read a file at mode 000")
def test_wrapper_imports_from_staged_bundle(
    tmp_path: Path, stub_bundle: tuple[Path, str]
) -> None:
    """The wrapper imports PRISM from the stage directory with unreadable workdir imports."""
    copy, digest = stub_bundle
    link = tmp_path / digest
    link.symlink_to(copy.name)
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    with unreadable_bundle_imports(copy):
        done = subprocess.run(
            [link / "bin" / "prism"],
            env={**wrapper_env(), "PRISM_STAGE_DIR": str(stage_dir)},
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    assert done.returncode == 0, done.stderr
    root = stage_dir / f"prism-{os.getuid()}"
    staged = (root / digest).resolve(strict=True)
    assert staged.parent == root and staged.name.startswith(f"{digest}-")
    assert done.stdout == f"{staged}/src/prism_bench/__init__.py\n"


def test_wrapper_holds_shared_lock_on_ready(
    tmp_path: Path, stub_bundle: tuple[Path, str]
) -> None:
    """The wrapper holds the staged copy's READY lock until the rank exits."""
    copy, digest = stub_bundle
    link = tmp_path / digest
    link.symlink_to(copy.name)
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    probe = tmp_path / "probe"
    done = subprocess.run(
        [link / "bin" / "prism"],
        env={
            **wrapper_env(),
            "PRISM_STAGE_DIR": str(stage_dir),
            "STUB_READY_PROBE": str(probe),
        },
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert probe.read_text() == "held"
    ready = stage_dir / f"prism-{os.getuid()}" / digest / "READY"
    with ready.open("rb") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_wrapper_warns_when_stage_step_dies(
    tmp_path: Path, stub_bundle: tuple[Path, str]
) -> None:
    """A stage step killed by SIGKILL warns and the wrapper uses the workdir copy.

    A shell such as dash prints its own notice of the kill first, so the warning
    must be the last line of stderr and its only prism line.
    """
    copy, digest = stub_bundle
    (copy / "src/prism_bench/remote/stage.py").write_text(
        "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n"
    )
    link = tmp_path / digest
    link.symlink_to(copy.name)
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    done = subprocess.run(
        [link / "bin" / "prism"],
        env={**wrapper_env(), "PRISM_STAGE_DIR": str(stage_dir)},
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    warning = (
        f"prism: warning: cannot stage the bundle in {stage_dir}/prism-{os.getuid()}: "
        f"the stage step exited with status 137; running it from {copy}\n"
    )
    lines = done.stderr.splitlines(keepends=True)
    assert (done.returncode, done.stdout, lines[-1:]) == (
        0,
        f"{copy}/src/prism_bench/__init__.py\n",
        [warning],
    )
    assert [line for line in lines if line.startswith("prism:")] == [warning]


@pytest.mark.skipif(sys.platform != "linux", reason="probe.sh needs getent and findmnt")
def test_wrapper_tag_matches_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wrapper and `remote probe` give each Python the tag of its version,
    machine, and libc, whatever layout its EXT_SUFFIX has. The probe caps each
    Python with `timeout 5`, so a `timeout` first on `PATH` runs the stand-ins
    without the cap, and a stand-in that a loaded host starts slowly is still
    probed. Every other command keeps the real `timeout`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in STANDINS:
        standin(bin_dir, name)
    capped = bin_dir / "timeout"
    capped.write_text(
        f'#!/bin/sh\ncase $2 in {bin_dir}/*) shift; exec "$@" ;; esac\n'
        f'exec {shutil.which("timeout")} "$@"\n'
    )
    capped.chmod(0o755)
    src = tmp_path / "src"
    src.mkdir()
    tar, _ = build_bundle(src, {}, "python3")
    root = tmp_path / "bundle"
    with tarfile.open(fileobj=io.BytesIO(tar)) as archive:
        archive.extractall(root, filter="data")
    wrapper = {}
    for name in STANDINS:
        done = subprocess.run(
            [str(root / "bin" / "prism")],
            env={**wrapper_env(), "PRISM_PYTHON": str(bin_dir / name)},
            capture_output=True,
            text=True,
            check=False,
        )
        wrapper[name] = (done.returncode, done.stderr)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    facts = probe(LocalAccess(via="local"), None)
    probed = {
        Path(p.path).name: p.tag
        for p in facts.pythons
        if p.path.startswith(f"{bin_dir}/")
    }
    tags = {
        "python3.10": "cp310-x86_64-glibc",
        "python3.11": "cp311-x86_64-musl",
        "python3.12": "cp312-x86_64-glibc",
        "python3.13": "cp313-aarch64-glibc",
    }
    assert probed == tags
    assert wrapper == {
        name: (3, f"prism: no deps for {tag}; add it to install.platforms\n")
        for name, tag in tags.items()
    }


@pytest.mark.parametrize(
    ("access", "platforms", "details"),
    [
        pytest.param(
            None,
            ["cp311-x86_64-glibc"],
            [{"loc": "access", "msg": "remote deploy needs an access block"}],
            id="no-access",
        ),
        pytest.param(
            {"via": "local"},
            ["cp311-x86_64-glibc"],
            [{"loc": "access.workdir", "msg": "workdir is not set"}],
            id="no-workdir",
        ),
        pytest.param(
            {"via": "local", "workdir": "/w"},
            [],
            [
                {
                    "loc": "install.platforms",
                    "msg": "remote deploy needs at least one platform tag",
                }
            ],
            id="no-platforms",
        ),
    ],
)
def test_deploy_refusals(
    access: dict[str, str] | None,
    platforms: list[str],
    details: list[dict[str, str]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    site = yaml.safe_load((PACKAGE_ROOT / "sites" / "local.yaml").read_text())
    site["install"] = {"platforms": platforms}
    site["access"] = access
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(site))
    assert main(["remote", "deploy", "--site", str(path), "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert (error["kind"], error["details"]) == ("validation", details)


def test_deploy_refuses_bundle_digest_mismatch(
    tmp_path: Path,
    stub_bundle: tuple[Path, str],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deploy refuses a working tar with a different digest and removes its copy."""
    copy, _ = stub_bundle
    archive = (copy / "bundle.tar").read_bytes()
    checksum = hashlib.sha256(archive).hexdigest()
    digest = "0123456789ab"
    monkeypatch.delenv("PRISM_PYTHON", raising=False)
    monkeypatch.delenv("PRISM_STAGE_DIR", raising=False)
    facts = SimpleNamespace(libc=SimpleNamespace(version="2.28"))
    monkeypatch.setattr(bundle, "probe", lambda *_: facts)
    monkeypatch.setattr(bundle, "fetch_wheels", lambda *_: {})
    monkeypatch.setattr(bundle, "build_bundle", lambda *_: (archive, digest))

    workdir = tmp_path / "w"
    site = yaml.safe_load((PACKAGE_ROOT / "sites" / "local.yaml").read_text())
    site["access"] = {"via": "local", "workdir": str(workdir)}
    site["install"] = {"python": sys.executable, "platforms": [_platform_tag()]}
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(site))
    code = main(["remote", "deploy", "--site", str(path), "--json"])
    error = json.loads(capsys.readouterr().out).get("error", {})
    assert (code, error.get("kind"), error.get("details")) == (
        4,
        "io_error",
        [
            {
                "loc": "remote.deploy",
                "msg": f"bundle.tar sha256 {checksum} does not start with {digest}",
            }
        ],
    )
    assert list((workdir / "prism").iterdir()) == []


def _strict_text_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Model a text tool that refuses invalid UTF-8 outside the C locale."""
    real = shutil.which(tool)
    assert real is not None
    bin_dir = tmp_path / "strict-bin"
    bin_dir.mkdir()
    stub = bin_dir / tool
    stub.write_text(
        f"""#!{sys.executable}
import os, subprocess, sys
from pathlib import Path

real = {os.path.abspath(real)!r}
argv = [real, *sys.argv[1:]]
locale = next((os.environ[k] for k in ('LC_ALL', 'LC_CTYPE', 'LANG')
               if os.environ.get(k)), 'C')
if locale in ('C', 'POSIX'):
    os.execv(real, argv)
for arg in sys.argv[1:]:
    path = Path(arg)
    if path.is_file():
        try:
            path.read_bytes().decode('utf-8')
        except UnicodeDecodeError:
            print('{tool}: Illegal byte sequence', file=sys.stderr)
            sys.exit(2 if {tool!r} == 'grep' else 1)
        os.execv(real, argv)
data = sys.stdin.buffer.read()
try:
    data.decode('utf-8')
except UnicodeDecodeError as exc:
    subprocess.run(argv, input=data[:exc.start], check=False)
    sys.exit('{tool}: Illegal byte sequence')
sys.exit(subprocess.run(argv, input=data, check=False).returncode)
"""
    )
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir), prepend=os.pathsep)
    monkeypatch.setenv("LC_ALL", "en_US.UTF-8")


@pytest.mark.parametrize(
    ("octal", "display"),
    [(r"\145", "cafe"), (r"\351", "caf\ufffd")],
    ids=["ascii", "non-utf8"],
)
def test_deploy_reports_last_wrapper_error_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    octal: str,
    display: str,
) -> None:
    """Deploy reports the wrapper's last stderr line and removes the unpacked copy."""
    python = tmp_path / "site-python"
    python.write_text(
        "#!/bin/sh\n"
        f"printf 'warning\\nprism: error: cannot start caf{octal}\\n' >&2\nexit 1\n"
    )
    python.chmod(0o755)
    monkeypatch.delenv("PRISM_PYTHON", raising=False)
    facts = SimpleNamespace(libc=SimpleNamespace(version="2.28"))
    monkeypatch.setattr(bundle, "probe", lambda *_: facts)
    monkeypatch.setattr(bundle, "fetch_wheels", lambda *_: {})
    _strict_text_tool(tmp_path, monkeypatch, "sed")

    workdir = tmp_path / "w"
    site = yaml.safe_load((PACKAGE_ROOT / "sites" / "local.yaml").read_text())
    site["access"] = {"via": "local", "workdir": str(workdir)}
    site["install"] = {"python": str(python), "platforms": ["cp311-x86_64-glibc"]}
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(site))
    code = main(["remote", "deploy", "--site", str(path), "--json"])

    assert (code, json.loads(capsys.readouterr().out)) == (
        4,
        {
            "error": {
                "kind": "io_error",
                "message": "the remote step deploy failed",
                "rank": None,
                "details": [
                    {
                        "loc": "remote.deploy",
                        "msg": f"prism: error: cannot start {display}",
                    }
                ],
            },
        },
    )
    assert list((workdir / "prism").iterdir()) == []


@pytest.mark.parametrize("mode", [0o300, 0o600])
def test_deploy_unreadable_workdir(tmp_path: Path, mode: int) -> None:
    """A workdir without `.prism-root` that the login node cannot list or enter
    fails the workdir check of `workdir.sh` with `cannot read <workdir>` and gets
    no `.prism-root`, so a dir whose files deploy cannot see never reads as an
    empty one it may claim."""
    if os.geteuid() == 0:
        pytest.skip("root reads and enters every path")
    workdir = tmp_path / "w"
    workdir.mkdir()
    (workdir / "notes.txt").touch()
    workdir.chmod(mode)
    script = read_script("workdir.sh") + read_script("deploy.sh")
    args = [str(workdir), "0123456789ab", "{}", "0", sys.executable]
    run = subprocess.run(
        ["sh", "-c", script, "sh", *args], capture_output=True, text=True, check=False
    )
    workdir.chmod(0o755)
    assert (run.returncode, run.stdout, sorted(p.name for p in workdir.iterdir())) == (
        4,
        f"@@prism@@ begin\n@@prism@@ error cannot read {workdir}\n@@prism@@ end 4\n",
        ["notes.txt"],
    )


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("missing", 0),
        ("closed/file", 1),
        ("dangling", 1),
        ("closed", 1),
        ("regular/child", 1),
        ("closed/No such file or directory", 1),
    ],
)
def test_prism_absent(tmp_path: Path, name: str, code: int) -> None:
    """Only a missing path counts as absent, so a failed lookup cannot hide a file.

    The cases cover a dangling link, a child of a regular file, and names under
    a closed directory. A name that contains the missing-file message must not
    turn the permission error on that directory into a match.
    """
    if os.geteuid() == 0 and name.startswith("closed/"):
        pytest.skip("root can search a dir of mode 000")
    closed = tmp_path / "closed"
    closed.mkdir()
    (closed / "file").touch()
    (closed / "No such file or directory").touch()
    (tmp_path / "dangling").symlink_to("missing")
    (tmp_path / "regular").touch()
    closed.chmod(0)
    try:
        run = subprocess.run(
            [
                "sh",
                "-c",
                read_script("workdir.sh") + '\nprism_absent "$1"',
                "sh",
                str(tmp_path / name),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        closed.chmod(0o700)
    assert (run.returncode, run.stdout, run.stderr) == (code, "", "")


@pytest.mark.parametrize(
    "case", ["line", "no-newline", "empty", "absent", "unread", "dir"]
)
def test_prism_line(tmp_path: Path, case: str) -> None:
    """A marker read returns the first line, including one with no final newline.

    An empty marker gives an empty value and only a missing marker returns 1.
    A mode 000 file or a directory fails the step so a caller cannot mistake
    an unreadable marker for one that was never written.
    """
    path = tmp_path / "marker"
    if case == "dir":
        path.mkdir()
    elif case != "absent":
        path.write_text({"line": "first\nsecond\n", "empty": ""}.get(case, "first"))
    if case == "unread":
        if os.geteuid() == 0:
            pytest.skip("root reads a file of mode 000")
        path.chmod(0)
    script = read_script("workdir.sh") + read_script("owner.sh")
    try:
        run = subprocess.run(
            [
                "sh",
                "-c",
                script + '\nset -eu\nprism_line "$1" && printf "<%s>\\n" "$v"',
                "sh",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        if case == "unread":
            path.chmod(0o600)
    code, out = {
        "line": (0, "<first>\n"),
        "no-newline": (0, "<first>\n"),
        "empty": (0, "<>\n"),
        "absent": (1, ""),
    }.get(case, (4, f"@@prism@@ error cannot read {path}\n@@prism@@ end 4\n"))
    assert (run.returncode, run.stdout, run.stderr) == (code, out, "")


def test_prism_line_reads_a_marker_published_during_the_check(tmp_path: Path) -> None:
    """Read a marker that arrives between the first read and the absence check.

    The wrapper renames a complete marker into place before the real
    prism_absent looks for it.
    """
    workdir = read_script("workdir.sh").replace(
        "prism_absent() {", "real_absent() {", 1
    )
    script = (
        workdir
        + read_script("owner.sh")
        + r"""
set -eu
prism_absent() {
  printf 'first\nsecond\n' >"$1.tmp" && mv "$1.tmp" "$1" || exit 1
  real_absent "$1"
}
prism_line "$1" && printf '<%s>\n' "$v"
"""
    )
    run = subprocess.run(
        ["sh", "-c", script, "sh", str(tmp_path / "marker")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (run.returncode, run.stdout, run.stderr) == (0, "<first>\n", "")
