# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Stage a bundle, refuse damaged inputs, and keep copies while ranks hold them."""

import errno
import fcntl
import hashlib
import io
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import time
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import IO, Any

import pytest
import test_remote_bundle

from prism_bench.remote.bundle import build_bundle

stub_bundle = test_remote_bundle.stub_bundle


@pytest.fixture
def stage_module() -> ModuleType:
    """Import the stage module for each test so a missing module fails each case."""
    return import_module("prism_bench.remote.stage")


@pytest.fixture
def stage_root(tmp_path: Path) -> Path:
    """Return the root path inside an existing staging directory."""
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    return stage_dir / f"prism-{os.getuid()}"


def _stage(stage_module: ModuleType, bundle: tuple[Path, str], root: Path) -> Path:
    """Call `stage` with the bundle's digest and return the path it chooses."""
    workdir, digest = bundle
    return Path(stage_module.stage(str(workdir), digest, str(root.parent)))


def _warning(root: Path, reason: str, bundle: Path) -> str:
    """Return the expected stderr line when staging falls back to the workdir."""
    return (
        f"prism: warning: cannot stage the bundle in {root}: "
        f"{reason}; running it from {bundle}\n"
    )


def test_stage_publishes_and_reuses_copy(
    stage_module: ModuleType, stub_bundle: tuple[Path, str], stage_root: Path
) -> None:
    """Staging publishes a verified copy with fresh mtimes and touches `READY` on reuse."""
    bundle, digest = stub_bundle
    copy = _stage(stage_module, stub_bundle, stage_root)
    assert copy.parent == stage_root and copy.name.startswith(f"{digest}-")
    assert stat.S_IMODE(stage_root.stat().st_mode) == 0o700
    assert (stage_root / digest).readlink() == Path(copy.name)
    ready = copy / "READY"
    assert ready.read_text() == f"{digest}\n"

    now = time.time()
    with tarfile.open(bundle / "bundle.tar") as tar:
        assert {
            p.relative_to(copy).as_posix() for p in copy.rglob("*") if p.is_file()
        } == {"READY", *tar.getnames()}
        for name in tar.getnames():
            attrs = (copy / name).stat()
            assert stat.S_IMODE(attrs.st_mode) == (
                0o755 if name == "bin/prism" else 0o644
            )
            assert now - 60 <= attrs.st_mtime <= now
    manifest = (copy / "SHA256SUMS").read_text()
    assert manifest == (bundle / "SHA256SUMS").read_text()
    for line in manifest.splitlines():
        checksum, name = line.split("  ", 1)
        assert hashlib.sha256((copy / name).read_bytes()).hexdigest() == checksum

    os.utime(ready, (now - 60, now - 60))
    previous_mtime = ready.stat().st_mtime_ns
    assert _stage(stage_module, stub_bundle, stage_root) == copy
    assert ready.stat().st_mtime_ns > previous_mtime


def test_stage_replaces_damaged_copy(
    stage_module: ModuleType, stub_bundle: tuple[Path, str], stage_root: Path
) -> None:
    """A missing file makes staging replace the published copy and remove it."""
    _, digest = stub_bundle
    old = _stage(stage_module, stub_bundle, stage_root)
    name = "src/prism_bench/__init__.py"
    (old / name).unlink()

    copy = _stage(stage_module, stub_bundle, stage_root)
    assert copy != old and not old.exists()
    assert (stage_root / digest).readlink() == Path(copy.name)
    assert (copy / name).read_bytes() == b""


@pytest.mark.parametrize("fault", ["empty-sums", "zeroed"])
def test_stage_restages_copy_with_other_manifest(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    stage_root: Path,
    capsys: pytest.CaptureFixture[str],
    fault: str,
) -> None:
    """A copy with a truncated manifest is replaced without falling back."""
    bundle, digest = stub_bundle
    old = _stage(stage_module, stub_bundle, stage_root)
    if fault == "empty-sums":
        (old / "SHA256SUMS").write_bytes(b"")
        with (old / "src/prism_bench/__init__.py").open("a") as file:
            file.write("TAMPERED = 1\n")
    else:
        for path in old.rglob("*"):
            if stat.S_ISREG(path.lstat().st_mode):
                path.write_bytes(b"")

    copy = _stage(stage_module, stub_bundle, stage_root)
    assert copy != old and not old.exists()
    assert (stage_root / digest).readlink() == Path(copy.name)
    assert (copy / "SHA256SUMS").read_bytes() == (bundle / "SHA256SUMS").read_bytes()
    assert capsys.readouterr().err == ""


def test_stage_refuses_an_empty_workdir_manifest(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    stage_root: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An empty workdir manifest makes staging fall back with a warning."""
    bundle, _ = stub_bundle
    manifest = bundle / "SHA256SUMS"
    manifest.write_bytes(b"")

    assert _stage(stage_module, stub_bundle, stage_root) == bundle
    assert capsys.readouterr().err == _warning(
        stage_root, f"{manifest} is empty", bundle
    )
    assert sorted(p.name for p in stage_root.iterdir()) == [".lock"]


def test_stage_removes_incomplete_copy(
    stage_module: ModuleType, stub_bundle: tuple[Path, str], stage_root: Path
) -> None:
    """Staging removes an incomplete copy and publishes a fresh one."""
    _, digest = stub_bundle
    incomplete = stage_root / f"{digest}-zzz"
    incomplete.mkdir(parents=True)

    copy = _stage(stage_module, stub_bundle, stage_root)
    assert copy != incomplete and not incomplete.exists()
    assert (stage_root / digest).readlink() == Path(copy.name)
    assert (copy / "READY").read_text() == f"{digest}\n"


def test_stage_rejects_tar_with_another_digest(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    stage_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A tar with another bundle's digest produces a warning and leaves no copy."""
    bundle, digest = stub_bundle
    other = tmp_path / "other"
    other.mkdir()
    (other / "__init__.py").write_text("different = True\n")
    tar, _ = build_bundle(other, {}, sys.executable)
    (bundle / "bundle.tar").write_bytes(tar)

    assert _stage(stage_module, stub_bundle, stage_root) == bundle
    checksum = hashlib.sha256(tar).hexdigest()
    reason = f"bundle.tar sha256 {checksum} does not start with {digest}"
    assert capsys.readouterr().err == _warning(stage_root, reason, bundle)
    assert sorted(p.name for p in stage_root.iterdir()) == [".lock"]


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        pytest.param(
            "writable", "{root} is writable by group or others", id="writable"
        ),
        pytest.param("symlink", "{root} is a link", id="symlink"),
        pytest.param(
            "missing-stage-dir", "ENOENT on {root.parent}", id="missing-stage-dir"
        ),
        pytest.param("missing-tar", "ENOENT on {bundle}/bundle.tar", id="missing-tar"),
    ],
)
def test_stage_refuses_bad_paths(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    stage_root: Path,
    capsys: pytest.CaptureFixture[str],
    fault: str,
    reason: str,
) -> None:
    """Staging falls back and names the exact refusal for each unsafe or missing path."""
    bundle, _ = stub_bundle
    if fault == "writable":
        stage_root.mkdir()
        stage_root.chmod(0o777)
    elif fault == "symlink":
        stage_root.symlink_to(bundle, target_is_directory=True)
    elif fault == "missing-stage-dir":
        stage_root.parent.rmdir()
    else:
        (bundle / "bundle.tar").unlink()

    assert _stage(stage_module, stub_bundle, stage_root) == bundle
    assert capsys.readouterr().err == _warning(
        stage_root, reason.format(root=stage_root, bundle=bundle), bundle
    )


@pytest.mark.parametrize(
    "fault", ["world-writable", "sticky", "writable-parent", "other-owner"]
)
def test_stage_refuses_unsafe_stage_dir(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    stage_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    """Stage directories and their parents must have a trusted owner and mode."""
    bundle, digest = stub_bundle
    stage_dir = stage_root.parent
    if fault == "sticky":
        stage_dir.chmod(0o1777)
        copy = _stage(stage_module, stub_bundle, stage_root)
        assert copy.parent == stage_root and copy.name.startswith(f"{digest}-")
        assert capsys.readouterr().err == ""
        return
    if fault == "other-owner":
        uid = os.getuid()
        if uid == 0:
            pytest.skip("requires a stage directory owned by a user other than root")
        other_uid = 4_000_000_000 + os.getpid() % 1_000_000
        monkeypatch.setattr(os, "getuid", lambda: other_uid)
        stage_root = stage_dir / f"prism-{other_uid}"
        reason = f"{stage_dir} is owned by uid {uid}, not by this user (uid {other_uid}) or root"
    else:
        writable = stage_dir.parent if fault == "writable-parent" else stage_dir
        writable.chmod(0o777)
        reason = f"{writable} is writable by group or others without the sticky bit"

    assert _stage(stage_module, stub_bundle, stage_root) == bundle
    assert capsys.readouterr().err == _warning(stage_root, reason, bundle)
    assert list(stage_dir.iterdir()) == []


def test_stage_resolves_a_linked_stage_dir(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Staging refuses a linked directory whose resolved parent is unsafe."""
    bundle, digest = stub_bundle
    open_dir = tmp_path / "open"
    open_dir.mkdir()
    open_dir.chmod(0o777)
    stage_dir = open_dir / "me"
    stage_dir.mkdir()
    link = tmp_path / "link"
    link.symlink_to(stage_dir, target_is_directory=True)

    assert stage_module.stage(str(bundle), digest, str(link)) == str(bundle)
    root = stage_dir / f"prism-{os.getuid()}"
    reason = f"{open_dir} is writable by group or others without the sticky bit"
    assert capsys.readouterr().err == _warning(root, reason, bundle)
    assert list(stage_dir.iterdir()) == []
    assert sorted(p.name for p in open_dir.iterdir()) == ["me"]


def test_stage_refuses_root_of_another_uid(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A safe staging directory never permits use of a root owned by another uid."""
    stage_dir = Path(os.path.realpath("/tmp"))
    for path in (stage_dir, *stage_dir.parents):
        info = path.stat()
        if info.st_uid != 0 or (
            info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX
        ):
            pytest.skip("requires root-owned /tmp ancestry with sticky writable dirs")
    uid = os.getuid()
    other_uid = 4_000_000_000 + os.getpid() % 1_000_000
    root = stage_dir / f"prism-{other_uid}"
    assert not root.exists()
    bundle, digest = stub_bundle
    monkeypatch.setattr(os, "getuid", lambda: other_uid)
    try:
        result = stage_module.stage(str(bundle), digest, "/tmp")
    finally:
        if root.exists():
            shutil.rmtree(root)

    assert result == str(bundle)
    reason = f"{root} is owned by uid {uid}, not by this user (uid {other_uid})"
    assert capsys.readouterr().err == _warning(root, reason, bundle)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        pytest.param("checksum", "bin/prism does not match SHA256SUMS", id="checksum"),
        pytest.param(
            "symlink", "bundle.tar member link is not a plain file or dir", id="symlink"
        ),
    ],
)
def test_stage_refuses_bad_tar_members(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    stage_root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fault: str,
    reason: str,
) -> None:
    """A tar with a bad checksum or a symlink produces a warning and leaves no copy."""
    original, _ = stub_bundle
    output = io.BytesIO()
    with (
        tarfile.open(original / "bundle.tar") as source,
        tarfile.open(fileobj=output, mode="w") as tar,
    ):
        for member in source:
            data = source.extractfile(member)
            assert data is not None
            with data:
                if fault == "checksum" and member.name == "SHA256SUMS":
                    tar.addfile(member, io.BytesIO(b"0" * 64 + data.read()[64:]))
                else:
                    tar.addfile(member, data)
        if fault == "symlink":
            link = tarfile.TarInfo("link")
            link.type = tarfile.SYMTYPE
            link.linkname = "bin/prism"
            tar.addfile(link)
    digest = hashlib.sha256(output.getvalue()).hexdigest()[:12]
    bundle = tmp_path / f"{digest}-x"
    bundle.mkdir()
    (bundle / "bundle.tar").write_bytes(output.getvalue())
    with tarfile.open(bundle / "bundle.tar") as tar:
        sums = tar.extractfile("SHA256SUMS")
        assert sums is not None
        with sums:
            (bundle / "SHA256SUMS").write_bytes(sums.read())

    assert _stage(stage_module, (bundle, digest), stage_root) == bundle
    assert capsys.readouterr().err == _warning(stage_root, reason, bundle)
    assert sorted(p.name for p in stage_root.iterdir()) == [".lock"]


def test_stage_times_out_on_root_lock(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    stage_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A held root lock makes staging fall back after 0.3 seconds and name the lock."""
    bundle, _ = stub_bundle
    stage_root.mkdir()
    lock = stage_root / ".lock"
    monkeypatch.setattr(stage_module, "LOCK_WAIT_S", 0.3)
    with lock.open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert _stage(stage_module, stub_bundle, stage_root) == bundle
    assert capsys.readouterr().err == _warning(
        stage_root, f"the lock {lock} was held for 0.3 s", bundle
    )


def test_stage_cleans_up_after_failed_write(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    stage_root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staging reports the write's errno and path and removes the partial copy."""
    bundle, _ = stub_bundle
    failed: list[Path] = []

    def full(path: str | os.PathLike[str], mode: str = "r", **kwargs: Any) -> IO[Any]:
        """Fail the write of `bin/prism` with ENOSPC."""
        dest = Path(path)
        if "w" in mode and dest.parts[-2:] == ("bin", "prism"):
            failed.append(dest)
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(dest))
        return open(path, mode, **kwargs)

    monkeypatch.setattr(stage_module, "open", full, raising=False)
    assert _stage(stage_module, stub_bundle, stage_root) == bundle
    assert len(failed) == 1, failed
    assert capsys.readouterr().err == _warning(
        stage_root, f"ENOSPC on {failed[0]}", bundle
    )
    assert sorted(p.name for p in stage_root.iterdir()) == [".lock"]


def test_stage_two_processes_publish_one_copy(
    stage_module: ModuleType, stub_bundle: tuple[Path, str], stage_root: Path
) -> None:
    """Two concurrent invocations of `python -I stage.py` use one published copy."""
    bundle, digest = stub_bundle
    script = bundle / "src" / "prism_bench" / "remote" / "stage.py"
    argv = [
        sys.executable,
        "-I",
        str(script),
        str(bundle),
        digest,
        str(stage_root.parent),
    ]
    with (
        subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as first,
        subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as second,
    ):
        try:
            out1, err1 = first.communicate(timeout=5)
            out2, err2 = second.communicate(timeout=5)
        finally:
            for proc in (first, second):
                if proc.poll() is None:
                    proc.kill()
    assert (first.returncode, err1, second.returncode, err2) == (0, "", 0, "")
    copy = (stage_root / digest).resolve(strict=True)
    assert copy.is_dir() and copy.name.startswith(f"{digest}-")
    assert (out1, out2) == (f"{copy}\n", f"{copy}\n")
    assert {p.name for p in stage_root.iterdir()} == {".lock", digest, copy.name}


@pytest.mark.parametrize(
    ("age_s", "held", "kept"),
    [
        pytest.param(7200, False, False, id="old"),
        pytest.param(7200, True, True, id="held"),
        pytest.param(600, False, True, id="recent"),
    ],
)
def test_stage_evicts_only_old_unused_copies(
    stage_module: ModuleType,
    stub_bundle: tuple[Path, str],
    stage_root: Path,
    age_s: int,
    held: bool,
    kept: bool,
) -> None:
    """Staging removes an old unlocked copy and its link and keeps recent or held copies."""
    other = stage_root / "0123456789ab-old"
    other.mkdir(parents=True)
    link = stage_root / "0123456789ab"
    link.symlink_to(other.name)
    ready = other / "READY"
    ready.write_text("0123456789ab\n")
    last_use = time.time() - age_s
    os.utime(ready, (last_use, last_use))

    with ready.open("rb") as marker:
        if held:
            fcntl.flock(marker, fcntl.LOCK_SH)
        copy = _stage(stage_module, stub_bundle, stage_root)
    assert (copy / "READY").read_text() == f"{stub_bundle[1]}\n"
    assert (other.is_dir(), link.is_symlink()) == (kept, kept)
