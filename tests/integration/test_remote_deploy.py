# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism remote deploy` through `access: {via: local}` from the real wheels in
`PRISM_TEST_WHEELHOUSE`: install, reuse and promote, repair after a scratch purge
of a dependency dir or of a module that no command imports, stale copy cleanup, a
bundle that runs a scenario with an empty environment, a bundle whose
pydantic-core cannot import, and the refusal of an unmarked workdir. Local and
Slurm jobs start from a staged copy even when workdir imports are unreadable.
Staging, disabling staging, and falling back preserve the record digests.
Deploy installs a copy again when it lacks `bundle.tar`."""

import hashlib
import json
import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
import test_remote_loop
import yaml
from support.bundles import unreadable_bundle_imports, wrapper_env

import prism_bench
from prism_bench.cli import main
from prism_bench.record import RunRecord
from prism_bench.sites.profile import Scheduler

pytestmark = pytest.mark.integration

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
WHEELHOUSE = os.environ.get("PRISM_TEST_WHEELHOUSE")
fake_slurm = test_remote_loop.fake


def deploy(
    tmp_path: Path,
    workdir: Path,
    capsys: pytest.CaptureFixture[str],
    *flags: str,
    wheelhouse: str | None = WHEELHOUSE,
) -> tuple[int, dict[str, Any]]:
    """Deploy this PRISM for the test's Python into `workdir` with `flags`, and
    return the exit code and the JSON document printed."""
    py = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    libc = "glibc" if platform.libc_ver()[0] == "glibc" else "musl"
    site = yaml.safe_load((PACKAGE_ROOT / "sites" / "local.yaml").read_text())
    site["access"] = {"via": "local", "workdir": str(workdir)}
    site["install"] = {
        "python": sys.executable,
        "platforms": [f"{py}-{platform.machine()}-{libc}"],
    }
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(site))
    argv = ["remote", "deploy", "--site", str(path), "--json", *flags]
    code = main([*argv, "--wheelhouse", str(wheelhouse)])
    doc: dict[str, Any] = json.loads(capsys.readouterr().out)
    return code, doc


@pytest.mark.skipif(WHEELHOUSE is None, reason="PRISM_TEST_WHEELHOUSE is not set")
def test_deploy_local(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, first = deploy(tmp_path, tmp_path / "w0", capsys)
    assert (code, first["reused"]) == (0, False)
    digest = first["digest"]
    workdir = tmp_path / "w"
    stale = workdir / "prism" / f"{digest}-old"
    stale.mkdir(parents=True)
    (workdir / ".prism-root").touch()
    two_hours_ago = time.time() - 7200
    os.utime(stale, (two_hours_ago, two_hours_ago))

    runs = [
        deploy(tmp_path, workdir, capsys),
        deploy(tmp_path, workdir, capsys, "--promote"),
    ]
    assert [(c, d["digest"], d["reused"], d["promoted"]) for c, d in runs] == [
        (0, digest, False, False),
        (0, digest, True, True),
    ]
    assert not stale.exists()
    bin_ = Path(runs[0][1]["bin"])
    assert bin_ == workdir / "prism" / digest / "bin" / "prism"
    current = workdir / "prism" / "current" / "bin" / "prism"
    assert (runs[1][1]["current"], current.resolve()) == (str(current), bin_.resolve())

    shutil.rmtree(bin_.parent.parent / "deps" / first["platforms"][0])
    code, repaired = deploy(tmp_path, workdir, capsys)
    assert (code, repaired["digest"], repaired["reused"]) == (0, digest, False)
    module = bin_.parent.parent / "src" / "prism_bench" / "scenarios" / "metadata.py"
    module.unlink()
    code, repaired = deploy(tmp_path, workdir, capsys)
    assert (code, repaired["reused"], module.is_file()) == (0, False, True)
    version = subprocess.run(
        [bin_, "--version"], capture_output=True, text=True, check=True
    )
    assert version.stdout == f"prism {prism_bench.__version__}\n"
    (tmp_path / "t").mkdir()
    run = subprocess.run(
        ["env", "-i", "PATH=/usr/bin:/bin", str(bin_), "run", "selftest.sleep"]
        + ["--target", f"{tmp_path}/t", "--out", f"{tmp_path}/rec", "--json"]
        + ["--set", f"tolerance_ns={10**9}"],
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stdout

    broken = tmp_path / "broken"
    shutil.copytree(str(WHEELHOUSE), broken)
    for core in broken.glob("pydantic_core-*.whl"):
        with zipfile.ZipFile(core, "w") as archive:
            archive.writestr(
                "pydantic_core/__init__.py", "raise ImportError('purged')\n"
            )
    installed = bin_.resolve()
    code, failed = deploy(tmp_path, workdir, capsys, wheelhouse=str(broken))
    assert (code, failed["error"]["kind"]) == (4, "io_error")
    msg = "prism: error: ImportError: purged"
    assert failed["error"]["details"] == [{"loc": "remote.deploy", "msg": msg}]
    names = [p.name for p in (workdir / "prism").iterdir()]
    assert [n for n in names if not n.startswith(digest)] == ["current"]
    assert bin_.resolve() == installed

    dirty = tmp_path / "dirty"
    dirty.mkdir()
    (dirty / "notes.txt").touch()
    code, refused = deploy(tmp_path, dirty, capsys)
    assert (code, refused["error"]["kind"]) == (4, "io_error")
    msg = "workdir is not empty and has no .prism-root"
    assert refused["error"]["details"] == [{"loc": "remote.deploy", "msg": msg}]
    assert sorted(p.name for p in dirty.iterdir()) == ["notes.txt"]


def _sleep_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], scheduler: Scheduler
) -> tuple[Path, str, str]:
    """Expand a two-rank sleep job whose site uses the deployed bundle."""
    code, deployed = deploy(tmp_path, tmp_path / "w", capsys)
    assert code == 0, deployed
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    site_file = tmp_path / "site.yaml"
    site = yaml.safe_load(site_file.read_text())
    site.update(scheduler=scheduler, mounts={"scratch": str(scratch)})
    site["install"]["bin"] = deployed["bin"]
    site_file.write_text(yaml.safe_dump(site))
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        "schema: prism.plan/v1\nname: stage\nintent: Start two ranks from a bundle.\n"
        "targets: {scratch: null}\njobs:\n"
        "  - name: sleep\n    scenario: selftest.sleep\n    target: scratch\n"
        "    ranks: 2\n    params: {ops: 1, tolerance_ns: 1000000000}\ncriteria: []\n"
    )
    code = main(
        [
            "plan",
            "expand",
            str(plan),
            "--site",
            str(site_file),
            "--out",
            str(tmp_path / "out"),
            "--json",
        ]
    )
    expanded = json.loads(capsys.readouterr().out)
    assert code == 0, expanded
    [job] = expanded["jobs"]
    return Path(deployed["bin"]).resolve().parents[1], deployed["digest"], job["submit"]


def _submit_sleep_job(submit: str, stage_dir: str) -> tuple[int, str]:
    """Return the job's exit code and logs, waiting for the marker under fake Slurm."""
    argv = shlex.split(submit)
    job_dir = Path(argv[-1]).parent
    log = job_dir / "slurm.log"
    if argv[0] == "sbatch":
        argv.insert(-1, f"--output={log}")
    done = subprocess.run(
        argv,
        env={**wrapper_env(), "PRISM_STAGE_DIR": stage_dir, "PRISM_ATTEMPT": "0"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if argv[0] == "bash" or done.returncode != 0:
        return done.returncode, done.stderr
    marker = job_dir / "attempts" / "0" / "exit_code"
    deadline = time.monotonic() + 60
    while not marker.is_file() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert marker.is_file(), f"{done.stdout.strip()} did not write {marker}"
    return int(marker.read_text()), log.read_text()


@pytest.mark.skipif(WHEELHOUSE is None, reason="PRISM_TEST_WHEELHOUSE is not set")
@pytest.mark.skipif(os.geteuid() == 0, reason="root can read a file at mode 000")
@pytest.mark.parametrize("scheduler", ["local", "slurm"])
def test_launch_from_staged_bundle(
    scheduler: Scheduler,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    request: pytest.FixtureRequest,
) -> None:
    """Local and Slurm jobs start from one staged copy with unreadable workdir imports."""
    if scheduler == "slurm":
        request.getfixturevalue("fake_slurm")
    bundle, digest, submit = _sleep_job(tmp_path, capsys, scheduler)
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    with unreadable_bundle_imports(bundle):
        code, stderr = _submit_sleep_job(submit, str(stage_dir))
    assert code == 0, stderr

    records = list((tmp_path / "out" / "records").glob("*.json"))
    assert len(records) == 1, records
    record = RunRecord.model_validate_json(records[0].read_bytes())
    assert (record.status, record.tool.bundle_digest, record.ranks.world_size) == (
        "ok",
        digest,
        2,
    )
    root = stage_dir / f"prism-{os.getuid()}"
    link = root / digest
    copy = link.resolve(strict=True)
    assert link.is_symlink() and copy.parent == root
    assert copy.is_dir() and copy.name.startswith(f"{digest}-")
    assert {p.name for p in root.iterdir()} == {".lock", digest, copy.name}
    assert (copy / "READY").read_text() == f"{digest}\n"


@pytest.mark.skipif(WHEELHOUSE is None, reason="PRISM_TEST_WHEELHOUSE is not set")
def test_launch_fallback_preserves_digests(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Staging, disabling staging, and falling back give records with the same digests."""
    bundle, digest, submit = _sleep_job(tmp_path, capsys, "local")
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    with unreadable_bundle_imports(bundle):
        staged_code, staged_stderr = _submit_sleep_job(submit, str(stage_dir))
    code, stderr = _submit_sleep_job(submit, "")
    assert code == 0, stderr

    root = stage_dir / f"prism-{os.getuid()}"
    root.mkdir(exist_ok=True)
    root.chmod(0o777)
    code, stderr = _submit_sleep_job(submit, str(stage_dir))
    assert code == 0, stderr
    assert (
        f"prism: warning: cannot stage the bundle in {root}: "
        f"{root} is writable by group or others; running it from {bundle}"
    ) in stderr.splitlines()
    assert staged_code == 0, staged_stderr

    paths = list((tmp_path / "out" / "records").glob("*.json"))
    records = [RunRecord.model_validate_json(p.read_bytes()) for p in paths]
    assert [(r.status, r.tool.bundle_digest) for r in records] == [("ok", digest)] * 3
    sources = {r.tool.source_digest for r in records}
    assert len(sources) == 1, sources
    assert None not in sources


@pytest.mark.skipif(WHEELHOUSE is None, reason="PRISM_TEST_WHEELHOUSE is not set")
def test_launch_restages_tampered_copy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Jobs restage damaged copies and preserve both record digests on every run."""
    _, digest, submit = _sleep_job(tmp_path, capsys, "local")
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    link = stage_dir / f"prism-{os.getuid()}" / digest

    def launch() -> Path:
        """Run the job and return the copy that the digest link names."""
        code, stderr = _submit_sleep_job(submit, str(stage_dir))
        assert code == 0, stderr
        return link.resolve(strict=True)

    first = launch()
    (first / "SHA256SUMS").write_bytes(b"")
    with (first / "src/prism_bench/__init__.py").open("a") as file:
        file.write("TAMPERED = 1\n")
    second = launch()
    for path in second.rglob("*"):
        if stat.S_ISREG(path.lstat().st_mode):
            path.write_bytes(b"")
    third = launch()

    records = [
        RunRecord.model_validate_json(path.read_bytes())
        for path in (tmp_path / "out" / "records").glob("*.json")
    ]
    assert [(r.status, r.tool.bundle_digest) for r in records] == [("ok", digest)] * 3
    sources = {r.tool.source_digest for r in records}
    assert len(sources) == 1, sources
    assert None not in sources
    assert first != second and second != third


@pytest.mark.skipif(WHEELHOUSE is None, reason="PRISM_TEST_WHEELHOUSE is not set")
def test_deploy_restores_missing_bundle_tar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Deploy installs a copy that lost `bundle.tar` again under the same digest."""
    workdir = tmp_path / "w"
    code, installed = deploy(tmp_path, workdir, capsys)
    assert code == 0, installed
    digest = installed["digest"]
    archive = workdir / "prism" / digest / "bundle.tar"
    assert archive.is_file(), archive
    assert stat.S_IMODE(archive.stat().st_mode) == 0o644
    assert hashlib.sha256(archive.read_bytes()).hexdigest()[:12] == digest

    archive.unlink()
    code, repaired = deploy(tmp_path, workdir, capsys)
    assert (code, repaired["digest"], repaired["reused"], archive.is_file()) == (
        0,
        digest,
        False,
        True,
    )
