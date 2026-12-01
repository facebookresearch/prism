# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Stage a verified PRISM bundle on each node for its ranks to use."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import io
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

KEEP_S = 3600
LOCK_WAIT_S = 120
_DIGEST = re.compile(r"[0-9a-f]{12}")
_COPY = re.compile(r"[0-9a-f]{12}-.+")
_TEMP_LINK = re.compile(r"[0-9a-f]{12}\.[0-9]+\.tmp")


class _Refused(Exception):
    """A reason to fall back to the workdir bundle."""


def _io_reason(error: OSError, path: Path) -> str:
    code = errno.errorcode.get(error.errno or 0, "OSError")
    return f"{code} on {error.filename or path}"


@contextmanager
def _at(path: Path) -> Iterator[None]:
    """Keep the path of an operation whose OSError can omit the filename."""
    try:
        yield
    except OSError as error:
        raise _Refused(_io_reason(error, path)) from error


def _check_stage_dir(directory: Path, uid: int) -> None:
    for path in (directory, *directory.parents):
        with _at(path):
            info = path.stat()
        if info.st_uid not in (uid, 0):
            raise _Refused(
                f"{path} is owned by uid {info.st_uid}, not by this user (uid {uid}) or root"
            )
        if info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX:
            raise _Refused(
                f"{path} is writable by group or others without the sticky bit"
            )


def _check_root(root: Path, uid: int) -> None:
    with suppress(FileExistsError):
        root.mkdir(mode=0o700)
    info = root.lstat()
    if stat.S_ISLNK(info.st_mode):
        raise _Refused(f"{root} is a link")
    if not stat.S_ISDIR(info.st_mode):
        raise _Refused(f"{root} is not a directory")
    if info.st_uid != uid:
        raise _Refused(
            f"{root} is owned by uid {info.st_uid}, not by this user (uid {uid})"
        )
    if info.st_mode & 0o022:
        raise _Refused(f"{root} is writable by group or others")


def _lock(fd: int, path: Path) -> None:
    deadline = time.monotonic() + LOCK_WAIT_S
    with _at(path):
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _Refused(
                        f"the lock {path} was held for {LOCK_WAIT_S:g} s"
                    ) from None
                time.sleep(min(0.1, remaining))


def _inside(path: Path) -> bool:
    return not path.is_absolute() and ".." not in path.parts


def _check_sums(copy: Path, workdir_sums: bytes) -> None:
    manifest = copy / "SHA256SUMS"
    with _at(manifest), open(manifest, "rb") as file:
        data = file.read()
    if data != workdir_sums:
        raise _Refused("SHA256SUMS does not match the workdir copy's")
    with io.TextIOWrapper(
        io.BytesIO(data), encoding="utf-8", errors="surrogateescape"
    ) as sums:
        for line in sums:
            expected, sep, name = line.removesuffix("\n").partition("  ")
            if not sep or not name or not _inside(Path(name)):
                raise _Refused(f"{name or 'SHA256SUMS'} does not match SHA256SUMS")
            path = copy / name
            actual = hashlib.sha256()
            with _at(path):
                try:
                    with open(path, "rb") as file:
                        for chunk in iter(lambda: file.read(1 << 20), b""):
                            actual.update(chunk)
                except (FileNotFoundError, NotADirectoryError):
                    raise _Refused(f"{name} does not match SHA256SUMS") from None
            if actual.hexdigest() != expected:
                raise _Refused(f"{name} does not match SHA256SUMS")


def _make_dirs(path: Path, made: set[Path]) -> None:
    pending = []
    while path not in made:
        pending.append(path)
        path = path.parent
    for path in reversed(pending):
        path.mkdir(mode=0o755)
        path.chmod(0o755)
        made.add(path)


def _unpack(data: bytes, copy: Path) -> None:
    made = {copy}
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
            for member in tar:
                name = Path(member.name)
                if not _inside(name) or not (member.isfile() or member.isdir()):
                    raise _Refused(
                        f"bundle.tar member {member.name} is not a plain file or dir"
                    )
                dest = copy / name
                if member.isdir():
                    _make_dirs(dest, made)
                    continue
                _make_dirs(dest.parent, made)
                source = tar.extractfile(member)
                assert source is not None
                with source, _at(dest), open(dest, "wb") as file:
                    shutil.copyfileobj(source, file)
                dest.chmod(0o755 if member.mode & stat.S_IXUSR else 0o644)
    except (tarfile.TarError, EOFError) as error:
        raise _Refused(f"cannot unpack bundle.tar: {error}") from error


def _remove_unused(copy: Path, cutoff: float | None = None) -> None:
    """Remove the copy unless a process holds a lock on its READY or, given
    `cutoff`, READY's mtime is at or after it. Remove it when READY is absent."""
    ready = copy / "READY"
    try:
        with open(ready, "rb") as marker:
            if cutoff is not None and os.fstat(marker.fileno()).st_mtime >= cutoff:
                return
            try:
                fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            shutil.rmtree(copy)
    except FileNotFoundError as error:
        if error.filename != os.fspath(ready):
            raise
        shutil.rmtree(copy)


def _reuse(link: Path, workdir_sums: bytes) -> Path | None:
    try:
        copy = link.parent / link.readlink()
    except FileNotFoundError:
        return None
    if (
        copy.parent != link.parent
        or not copy.name.startswith(f"{link.name}-")
        or not _COPY.fullmatch(copy.name)
    ):
        link.unlink()
        return None
    try:
        mode = copy.lstat().st_mode
    except FileNotFoundError:
        mode = 0
    if not stat.S_ISDIR(mode):
        link.unlink()
        return None
    ready = copy / "READY"
    try:
        ready.stat()
        _check_sums(copy, workdir_sums)
    except (OSError, _Refused):
        link.unlink()
        with _at(ready):
            _remove_unused(copy)
        return None
    os.utime(ready, None)
    return copy


def _publish(bundle: Path, link: Path, workdir_sums: bytes) -> Path:
    archive = bundle / "bundle.tar"
    with _at(archive), open(archive, "rb") as file:
        data = file.read()
    digest = link.name
    checksum = hashlib.sha256(data).hexdigest()
    if not checksum.startswith(digest):
        raise _Refused(f"bundle.tar sha256 {checksum} does not start with {digest}")
    root = link.parent
    with _at(root):
        copy = root / Path(tempfile.mkdtemp(prefix=f"{digest}-", dir=root)).name
    pending = root / f"{digest}.{os.getpid()}.tmp"
    try:
        copy.chmod(0o755)
        _unpack(data, copy)
        _check_sums(copy, workdir_sums)
        ready = copy / "READY"
        with _at(ready), open(ready, "w", encoding="utf-8") as file:
            file.write(f"{digest}\n")
        pending.unlink(missing_ok=True)
        pending.symlink_to(copy.name)
        os.replace(pending, link)
    except (OSError, _Refused):
        with suppress(OSError):
            pending.unlink(missing_ok=True)
        shutil.rmtree(copy, ignore_errors=True)
        raise
    return copy


def _evict(root: Path, keep: Path) -> None:
    try:
        entries = list(root.iterdir())
    except OSError:
        return
    cutoff = time.time() - KEEP_S
    for entry in entries:
        with suppress(OSError):
            if (
                entry != keep
                and _COPY.fullmatch(entry.name)
                and stat.S_ISDIR(entry.lstat().st_mode)
            ):
                _remove_unused(entry, cutoff)
    for entry in entries:
        with suppress(OSError):
            if entry.is_symlink():
                if _TEMP_LINK.fullmatch(entry.name):
                    entry.unlink()
                elif _DIGEST.fullmatch(entry.name):
                    try:
                        entry.stat()
                    except FileNotFoundError:
                        entry.unlink()


def stage(bundle: str, digest: str, stage_dir: str) -> str:
    """Return the verified node-local copy, or warn and return `bundle` on failure."""
    uid = os.getuid()
    directory = Path(os.path.realpath(stage_dir))
    root = directory / f"prism-{uid}"
    try:
        _check_stage_dir(directory, uid)
        _check_root(root, uid)
        lock = root / ".lock"
        with open(lock, "a") as file:
            _lock(file.fileno(), lock)
            if not _DIGEST.fullmatch(digest):
                raise _Refused(f"digest {digest} is not 12 hex digits")
            bundle_path = Path(bundle)
            manifest = bundle_path / "SHA256SUMS"
            with _at(manifest), open(manifest, "rb") as sums:
                workdir_sums = sums.read()
            if not workdir_sums:
                raise _Refused(f"{manifest} is empty")
            link = root / digest
            copy = _reuse(link, workdir_sums) or _publish(
                bundle_path, link, workdir_sums
            )
            _evict(root, copy)
            return str(copy)
    except (OSError, _Refused) as error:
        reason = _io_reason(error, root) if isinstance(error, OSError) else str(error)
        warning = f"prism: warning: cannot stage the bundle in {root}: {reason}; running it from {bundle}"
        print(warning.replace("\n", r"\n").replace("\r", r"\r"), file=sys.stderr)
        return bundle


def main(argv: list[str]) -> int:
    """Print the path chosen for the bundle, digest, and staging directory in `argv`."""
    print(stage(*argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
