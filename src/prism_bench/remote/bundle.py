# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The bundle `prism remote deploy` installs under a site's workdir: this PRISM's
source, its runtime dependencies as unzipped wheels per platform tag, and the
`bin/prism` wrapper, packed as a deterministic tar named by its digest. Nothing is
installed on the cluster, and torch and fio stay site-provided."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shlex
import tarfile
import urllib.request
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata, resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import prism_bench
from prism_bench.errors import EnvUnsupportedError, ErrorKind, IoError, UsageError
from prism_bench.remote.exec import Access, read_script, run_step
from prism_bench.remote.facts import probe
from prism_bench.sites.profile import SiteProfile
from prism_bench.source import package_files, source_hash

if TYPE_CHECKING:
    from importlib.abc import Traversable

# The runtime dependency closure of prism-storage-bench, in the order wheels are chosen.
RUNTIME_DISTS = (
    "pydantic",
    "pydantic-core",
    "PyYAML",
    "typing-extensions",
    "annotated-types",
    "typing-inspection",
)
PYPI = "https://pypi.org/pypi"
_TIMEOUT_S = 60

# The launcher of docs/remote.md#the-wrapper. @PYTHON@ becomes install.python,
# shell-quoted, at build time.
WRAPPER = r"""#!/bin/sh
# PRISM bundle launcher. Runs the bundled source with the bundled deps on
# whichever Python PRISM_PYTHON or install.python names.
D=$(cd "$(dirname "$0")/.." && pwd -P)
# A deploy unpacks the bundle into <workdir>/prism/<digest>-<rand> and links
# <digest> to it. pwd -P resolves the links, so the digest is the directory
# name up to its first dash.
B=${D##*/}
B=${B%%-*}
case $B in
  [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f])
    export PRISM_BUNDLE_DIGEST="$B" ;;
  *) unset PRISM_BUNDLE_DIGEST ;;
esac
PY=${PRISM_PYTHON:-@PYTHON@}
command -v "$PY" >/dev/null 2>&1 || { echo "prism: needs Python 3.10+, cannot run $PY" >&2; exit 3; }
# The tag comes from interpreter facts, not EXT_SUFFIX, whose layout vendor
# builds change, as in .cpython-310-vendor-1-x86_64.so. probe.sh derives the same
# tag. macOS names arm64 the CPU that Linux and wheel tags name aarch64.
T=$("$PY" -c 'import platform, sys
if sys.version_info < (3, 10):
    sys.exit("prism: needs Python 3.10+, %s is %s" % (sys.executable, sys.version.split()[0]))
arch = {"arm64": "aarch64"}.get(platform.machine(), platform.machine())
libc = "glibc" if platform.libc_ver()[0] == "glibc" else "musl"
print("cp%d%d-%s-%s" % (sys.version_info[0], sys.version_info[1], arch, libc))') || exit 3
R=$D
if [ -n "${PRISM_STAGE_DIR:-}" ] && [ -n "${PRISM_BUNDLE_DIGEST:-}" ]; then
  R=$("$PY" -I "$D/src/prism_bench/remote/stage.py" "$D" "$B" "$PRISM_STAGE_DIR") || {
    rc=$?
    echo "prism: warning: cannot stage the bundle in $PRISM_STAGE_DIR/prism-$(id -u): the stage step exited with status $rc; running it from $D" >&2
    R=$D
  }
fi
[ -d "$R/deps/$T" ] || { echo "prism: no deps for $T; add it to install.platforms" >&2; exit 3; }
if [ "$R" != "$D" ]; then
  export PRISM_STAGED_READY="$R/READY"
else
  unset PRISM_STAGED_READY
fi
# Pop sys.path[0] so a yaml.py in the cwd cannot shadow the bundled one.
# -P would do this on 3.11+, but 3.10 lacks it. The user site is off so
# ~/.local cannot shadow the declared Python's torch.
PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
PYTHONPATH="$R/src:$R/deps/$T:$R/deps/any${PYTHONPATH:+:$PYTHONPATH}" \
  exec "$PY" -c 'import sys
sys.path.pop(0)
import os, runpy
ready = os.environ.pop("PRISM_STAGED_READY", "")
if ready:
    import fcntl
    try:
        fcntl.flock(os.open(ready, os.O_RDONLY), fcntl.LOCK_SH)
    except OSError:
        pass
runpy.run_module("prism_bench", run_name="__main__", alter_sys=True)' "$@"
"""

# PEP 600 names the legacy manylinux tags by the glibc they require.
_LEGACY_MANYLINUX = {
    "manylinux1": (2, 5),
    "manylinux2010": (2, 12),
    "manylinux2014": (2, 17),
}
_PEP600 = re.compile(r"^(manylinux|musllinux)_(\d+)_(\d+)_(.+)$")
_LEGACY = re.compile(r"^(manylinux1|manylinux2010|manylinux2014)_(.+)$")


@dataclass(frozen=True)
class Wheel:
    """One wheel of `dist` chosen for the bundle, fetched from `url` and checked
    against `sha256`. `dest` is the platform tag whose `deps/<tag>` dir it unzips
    into, or `any` for a pure wheel."""

    dist: str
    filename: str
    url: str
    sha256: str
    dest: str


def choose_wheels(
    pins: Mapping[str, Mapping[str, Any]], tag: str, libc: str
) -> list[Wheel]:
    """Return one wheel per distribution in `pins`, which maps each name to its
    PyPI JSON release document, for the platform `tag`, `cp<XY>-<arch>-<libc>`, on
    a node whose glibc or musl is version `libc`, such as `2.28`.

    A `cp<XY>` or `abi3` wheel wins over a pure one, and among those it is the one
    with the newest manylinux or musllinux tag not newer than `libc`. Raises
    `EnvUnsupportedError` kind `missing_dependency` at `install.platforms` for the
    first distribution, in `pins` order, with no such wheel."""
    py, arch, family = tag.split("-")
    target = _version(libc)
    chosen = []
    for dist, doc in pins.items():
        found = _wheel_file(doc["urls"], py, arch, family, target)
        if found is None:
            version = doc["info"]["version"]
            msg = f"no {dist} {version} wheel for {tag}-{libc}"
            raise EnvUnsupportedError(
                ErrorKind.MISSING_DEPENDENCY,
                msg,
                details=[{"loc": "install.platforms", "msg": msg}],
            )
        file, binary = found
        dest = tag if binary else "any"
        sha256 = file["digests"]["sha256"]
        chosen.append(Wheel(dist, file["filename"], file["url"], sha256, dest))
    return chosen


def _wheel_fields(name: str) -> tuple[str, str, str, str, str] | None:
    """Return the PEP 427 fields of the wheel file name `name` other than the
    optional build tag, or None when `name` does not end in `.whl` or has fewer
    than five dash-separated fields before it."""
    if not name.endswith(".whl"):
        return None
    fields = name.removesuffix(".whl").split("-")
    if len(fields) < 5:
        return None
    dist, version, *_, python, abi, platform = fields
    return dist, version, python, abi, platform


def _wheel_file(
    files: Sequence[Mapping[str, Any]],
    py: str,
    arch: str,
    family: str,
    target: tuple[int, int],
) -> tuple[Mapping[str, Any], bool] | None:
    """Return the wheel among a release's `files` that `choose_wheels` picks, and
    whether it is a binary rather than a pure wheel, or None when none fits."""
    best: tuple[tuple[int, int], Mapping[str, Any]] | None = None
    pure = None
    for file in files:
        fields = _wheel_fields(file["filename"])
        if fields is None:
            continue
        _, _, pys, abis, plats = fields
        if plats == "any":
            pure = pure or file
            continue
        if not _abi_matches(py, pys.split("."), abis.split(".")):
            continue
        levels = [
            level
            for plat in plats.split(".")
            if (level := _libc_level(plat, family, arch)) and level <= target
        ]
        if levels and (best is None or max(levels) > best[0]):
            best = (max(levels), file)
    if best is not None:
        return best[1], True
    return None if pure is None else (pure, False)


def _version(text: str) -> tuple[int, int]:
    major, minor = text.split(".")[:2]
    return int(major), int(minor)


def _abi_matches(py: str, pys: list[str], abis: list[str]) -> bool:
    """Whether a wheel tagged `pys`-`abis` loads on CPython `py`, as in `cp311`:
    its own ABI, or the stable ABI from a CPython no newer than `py`."""
    if py in abis:
        return True
    minor = int(py[3:])
    return "abi3" in abis and any(
        p.startswith("cp3") and int(p[3:]) <= minor for p in pys
    )


def _libc_level(plat: str, family: str, arch: str) -> tuple[int, int] | None:
    """Return the glibc or musl version a platform tag such as
    `manylinux_2_17_x86_64` requires, or None when it is for another libc or arch."""
    if match := _PEP600.match(plat):
        prefix = "manylinux" if family == "glibc" else "musllinux"
        if match[1] == prefix and match[4] == arch:
            return int(match[2]), int(match[3])
    elif (match := _LEGACY.match(plat)) and family == "glibc" and match[2] == arch:
        return _LEGACY_MANYLINUX[match[1]]
    return None


def fetch_wheels(
    pins: Mapping[str, str],
    platforms: Sequence[str],
    libc: str,
    wheelhouse: Path | None,
) -> dict[Wheel, bytes]:
    """Return the bytes of every wheel `choose_wheels` picks for the pinned
    `pins` versions on each tag in `platforms`, a pure wheel once.

    With `wheelhouse` None, release documents and wheels come from the PyPI JSON
    API through `urllib.request`, which honors `HTTPS_PROXY`. Otherwise they come
    from the `*.whl` files in `wheelhouse`, trusted as given. Raises
    `EnvUnsupportedError` kind `missing_dependency` at `--wheelhouse` when PyPI
    cannot be reached or sends a release document that is not JSON or does not
    hold the fields that deploy reads, a wheel file name's five fields among
    them, as `choose_wheels` does at `install.platforms`, and `UsageError` kind
    `context_conflict` when a download's sha256 differs from the one PyPI lists."""
    docs = {
        dist: _wheelhouse_doc(wheelhouse, dist, version)
        if wheelhouse is not None
        else _release(dist, version)
        for dist, version in pins.items()
    }
    wheels = dict.fromkeys(
        w for tag in platforms for w in choose_wheels(docs, tag, libc)
    )
    fetched = {}
    for wheel in wheels:
        data = _get(wheel.url)
        if (got := hashlib.sha256(data).hexdigest()) != wheel.sha256:
            msg = f"{wheel.filename} has sha256 {got}, and PyPI lists {wheel.sha256}"
            raise UsageError(
                ErrorKind.CONTEXT_CONFLICT,
                "a downloaded wheel differs from its PyPI digest",
                details=[{"loc": "--wheelhouse", "msg": msg}],
            )
        fetched[wheel] = data
    return fetched


def _release(dist: str, version: str) -> dict[str, Any]:
    try:
        doc = json.loads(_get(f"{PYPI}/{dist}/{version}/json"))
    except ValueError as err:
        msg = f"cannot parse the PyPI release for {dist} {version} as JSON: {err}"
    else:
        if (
            isinstance(doc, dict)
            and isinstance(info := doc.get("info"), dict)
            and isinstance(info.get("version"), str)
            and isinstance(urls := doc.get("urls"), list)
            and all(
                isinstance(file, dict)
                and isinstance(name := file.get("filename"), str)
                and (not name.endswith(".whl") or _wheel_fields(name) is not None)
                and isinstance(file.get("url"), str)
                and isinstance(digests := file.get("digests"), dict)
                and isinstance(digests.get("sha256"), str)
                for file in urls
            )
        ):
            return doc
        msg = (
            f"the PyPI release for {dist} {version} "
            "does not hold the fields that deploy reads"
        )
    msg += "; set HTTPS_PROXY or pass --wheelhouse DIR"
    raise EnvUnsupportedError(
        ErrorKind.MISSING_DEPENDENCY,
        msg,
        details=[{"loc": "--wheelhouse", "msg": msg}],
    )


def _get(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as response:
            data: bytes = response.read()
            return data
    except OSError as err:  # URLError and TimeoutError are both OSErrors
        reason = getattr(err, "reason", err)
        msg = f"cannot reach PyPI ({reason}); set HTTPS_PROXY or pass --wheelhouse DIR"
        raise EnvUnsupportedError(
            ErrorKind.MISSING_DEPENDENCY,
            msg,
            details=[{"loc": "--wheelhouse", "msg": msg}],
        ) from None


def _wheelhouse_doc(wheelhouse: Path, dist: str, version: str) -> dict[str, Any]:
    """Return a PyPI-shaped release document of the `dist` `version` wheels in
    `wheelhouse`, with `file:` URLs and the files' own sha256. It skips a `*.whl`
    file whose name has fewer than five dash-separated fields, as it skips a
    wheel of another distribution or version."""
    urls = []
    for path in sorted(wheelhouse.glob("*.whl")):
        fields = _wheel_fields(path.name)
        if fields is None:
            continue
        name, file_version, *_ = fields
        if _normalize(name) == _normalize(dist) and file_version == version:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            urls.append(
                {
                    "filename": path.name,
                    "url": path.resolve().as_uri(),
                    "digests": {"sha256": digest},
                }
            )
    return {"info": {"version": version}, "urls": urls}


def _normalize(name: str) -> str:
    """Return a distribution name as PEP 503 compares it."""
    return re.sub(r"[-_.]+", "-", name).lower()


def build_bundle(
    source: Traversable, wheels: Mapping[Wheel, bytes], python: str
) -> tuple[bytes, str]:
    """Return the bundle tar and its digest, the first 12 hex digits of its sha256.

    The tar holds the package tree at `source` under `src/prism_bench/`, without
    bytecode, each wheel unzipped into `deps/<dest>/`, `bin/prism`, the wrapper
    that runs `python` unless `PRISM_PYTHON` is set, and `SHA256SUMS`, the sha256
    of every other member in the format `sha256sum -c` checks. Members are sorted
    regular files in PAX format with mtime 0, uid and gid 0, and mode 0755 or 0644,
    so one tree and one set of wheels give one digest on any host."""
    files: dict[str, tuple[bytes, int]] = {
        f"src/prism_bench/{name}": (data, 0o644)
        for name, data in package_files(source, "")
    }
    for wheel, data in wheels.items():
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for info in archive.infolist():
                if not info.is_dir():
                    executable = (info.external_attr >> 16) & 0o111
                    path = f"deps/{wheel.dest}/{info.filename}"
                    files[path] = (archive.read(info), 0o755 if executable else 0o644)
    wrapper = WRAPPER.replace("@PYTHON@", shlex.quote(python))
    files["bin/prism"] = (wrapper.encode(), 0o755)
    sums = "".join(
        f"{hashlib.sha256(files[n][0]).hexdigest()}  {n}\n" for n in sorted(files)
    )
    files["SHA256SUMS"] = (sums.encode(), 0o644)
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in sorted(files):
            data, mode = files[name]
            # A fresh TarInfo has mtime 0, uid and gid 0, and no owner names.
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(data), mode
            tar.addfile(member, io.BytesIO(data))
    tar_bytes = out.getvalue()
    return tar_bytes, hashlib.sha256(tar_bytes).hexdigest()[:12]


def deploy(site: SiteProfile, wheelhouse: Path | None, promote: bool) -> dict[str, Any]:
    """Install the bundle of this PRISM for every `install.platforms` tag under
    `<access.workdir>/prism/<digest>` through the site's access argv, unless a
    working copy with that digest is there, and return the deploy document:
    `digest`, `bin`, `version`, `platforms`, `reused`, `promoted`, and with
    `promote`, `current`, the `prism/current` link it points at the bundle.

    Wheels are chosen for the login node's libc version, which the probe reads
    first. A successful deploy records the digest for `deployed_digest`. Raises
    `UsageError` kind `validation` at `access`, `access.workdir`, or
    `install.platforms` when the site lacks one, what `fetch_wheels` raises, and
    what `run_step` raises: kind `missing_dependency` at `install.python` or
    `install.platforms` when the wrapper cannot run the bundle on the login node,
    and kind `io_error` at `remote.deploy` for a failed step, such as a workdir
    that another user owns or can write, or a non-empty workdir without
    `.prism-root`."""
    access, workdir = _deploy_access(site)
    platforms = site.install.platforms
    record, libc = _deploy_record(site, access)
    pins, python = _install_inputs(site)
    wheels = fetch_wheels(pins, platforms, libc, wheelhouse)
    tar, digest = build_bundle(resources.files("prism_bench"), wheels, python)
    ready = {
        "digest": digest,
        "manifest": "SHA256SUMS",
        "tar": "bundle.tar",
        "version": prism_bench.__version__,
        "platforms": platforms,
        "python": python,
        "wheels": {w.filename: w.sha256 for w in wheels},
    }
    args = [workdir, digest, json.dumps(ready), str(int(promote)), python]
    lines = run_step(access, "deploy", deploy_script(tar), args, access.timeout_s).lines
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(f"{digest}\n", encoding="utf-8")
    root = f"{workdir}/prism"
    doc: dict[str, Any] = {
        "digest": digest,
        "bin": f"{root}/{digest}/bin/prism",
        "version": prism_bench.__version__,
        "platforms": platforms,
        "reused": "reused" in lines,
        "promoted": promote,
    }
    if promote:
        doc["current"] = f"{root}/current/bin/prism"
    return doc


def deploy_script(tar: bytes) -> str:
    """Return the deploy step of the bundle `tar`: the workdir check of
    `workdir.sh`, then `deploy.sh` with the bundle in its here-document."""
    return read_script("workdir.sh") + read_script("deploy.sh").replace(
        "@BUNDLE@\n", base64.encodebytes(tar).decode()
    )


def _deploy_access(site: SiteProfile) -> tuple[Access, str]:
    """Return the site's access and its workdir, with a `~/` workdir expanded, or
    raise the `deploy` validation error listing every missing field, or what
    `workdir_path` raises."""
    access = site.access
    workdir = None if access is None else access.workdir_path()
    errors = []
    if access is None:
        errors.append({"loc": "access", "msg": "remote deploy needs an access block"})
    elif workdir is None:
        errors.append({"loc": "access.workdir", "msg": "workdir is not set"})
    if not site.install.platforms:
        msg = "remote deploy needs at least one platform tag"
        errors.append({"loc": "install.platforms", "msg": msg})
    if errors or access is None or workdir is None:
        raise UsageError(
            ErrorKind.VALIDATION, f"site {site.name} cannot be deployed", details=errors
        )
    return access, workdir


def deployed_digest(site: SiteProfile, access: Access) -> str | None:
    """Return the digest of the bundle the last `deploy` of this PRISM to `site`
    from this laptop installed, or None if the deploy record is missing or not
    UTF-8. It fetches no wheels, so it works offline after a `--wheelhouse` deploy,
    whose wheels may differ from PyPI's. Raises as `probe` and `source_hash` do,
    and `EnvUnsupportedError` kind `missing_dependency` at `install.platforms`
    when the probe finds no libc, and `IoError` kind `io_error` naming the record
    for any other `OSError` of its read."""
    record, _ = _deploy_record(site, access)
    try:
        return record.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, UnicodeDecodeError):
        return None
    except OSError as err:
        raise IoError(f"cannot read {record}: {err.strerror or err}") from err


def _deploy_record(site: SiteProfile, access: Access) -> tuple[Path, str]:
    """Return the path of the laptop's deploy record for `site` and the login
    node's libc version, which the probe reads.

    The record lives under `$XDG_CACHE_HOME/prism/deployed/`, default
    `~/.cache/prism/deployed/`. Its name hashes the site's access argv and workdir,
    which say where the bundle went, and every bundle input but the wheel bytes:
    this PRISM's tree, the pinned runtime versions, the platform tags, the libc
    version, and `install.python`. So a changed tree, version, or site misses the
    record, and so does another site with the same install inputs."""
    libc = probe(access, None).libc.version
    if libc is None:
        msg = "the probe found no glibc or musl version on the login node"
        raise EnvUnsupportedError(
            ErrorKind.MISSING_DEPENDENCY,
            msg,
            details=[{"loc": "install.platforms", "msg": msg}],
        )
    inputs = source_hash(resources.files("prism_bench"))
    pins, python = _install_inputs(site)
    where = [access.argv(), access.workdir_path()]
    inputs.update(
        json.dumps([where, pins, site.install.platforms, libc, python]).encode()
    )
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "prism" / "deployed" / inputs.hexdigest(), libc


def _install_inputs(site: SiteProfile) -> tuple[dict[str, str], str]:
    """Return the pinned `RUNTIME_DISTS` versions and the wrapper's Python."""
    pins = {dist: metadata.version(dist) for dist in RUNTIME_DISTS}
    return pins, site.install.python or "python3"
