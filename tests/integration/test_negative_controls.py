# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Negative controls for the POSIX checkers on real system calls. The shim of
`tools/negative_controls/shim.c`, loaded with LD_PRELOAD into 4 ranks under `prism
launch`, breaks one property or a scenario's own check. A run must fail on exactly
that property when the mount promises it, count violations of it alone when the
mount does not, and fail on the check with no property violated, while the same run
without the shim breaks no promise. Skips off Linux, without cc, or
when LD_PRELOAD does not load the shim into Python."""

import errno
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from control_judge import (
    Count,
    KneeCounts,
    Mismatch,
    Run,
    judge_count,
    judge_row,
    parse_row,
    read_knee,
)
from support.ranks import HANG_S

from prism_bench.scenarios.coord import mount_class
from prism_bench.storage.posix import target_info

pytestmark = pytest.mark.integration

TOOLS = Path(__file__).resolve().parents[2] / "tools"
SHIM = TOOLS / "negative_controls" / "shim.c"
# coord.lock runs 300 s by default, and these runs need only enough ops to contend.
LOCK = ["duration_s=null", "ops_per_rank=200"]
_, GLIBC = platform.libc_ver()
OLD_GLIBC = GLIBC != "" and tuple(map(int, GLIBC.split(".")[:2])) < (2, 33)
NEEDS_STAT = pytest.mark.skipif(
    OLD_GLIBC, reason="the shim wraps stat calls only with glibc 2.33 or later"
)


@pytest.fixture(scope="module")
def shim(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cc = shutil.which("cc")
    if sys.platform != "linux" or cc is None:
        pytest.skip("needs Linux and cc for an LD_PRELOAD shim")
    so = tmp_path_factory.mktemp("shim") / "shim.so"
    subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", so, SHIM, "-ldl"], check=True)
    probe = subprocess.run(
        [sys.executable, "-c", "print(open('/proc/self/maps').read())"],
        env={**os.environ, "LD_PRELOAD": str(so)},
        check=True,
        capture_output=True,
        text=True,
    )
    if str(so) not in probe.stdout:
        pytest.skip(f"LD_PRELOAD does not load the shim into {sys.executable}")
    return so


@pytest.fixture
def local_dir(tmp_path: Path) -> Path:
    """`tmp_path` without symlinks, which the shim's root must match, on a `local`
    mount, whose class promises every property the shim breaks but `inplace_atomic`
    and `visible_within_timeout`."""
    if mount_class(target_info(str(tmp_path)).fs_type) != "local":
        pytest.skip("needs a local filesystem, whose promises the rows expect")
    return tmp_path.resolve()


def _launch(
    work: Path, scenario: str, sets: list[str], env: dict[str, str]
) -> tuple[int, dict[str, Any]]:
    """Run `scenario` at 4 ranks on `work/target` with `env` added, and return the
    exit code and the record."""
    (work / "target").mkdir(parents=True)
    proc = subprocess.run(
        [sys.executable, "-m", "prism_bench", "launch", "--ranks", "4", "--"]
        + [sys.executable, "-m", "prism_bench", "run", scenario]
        + ["--target", str(work / "target"), "--out", str(work / "out")]
        + [arg for s in sets for arg in ("--set", s)],
        env={**os.environ, **env},
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    [path] = (work / "out").glob("*.json")
    return proc.returncode, json.loads(path.read_text())


def _shim_env(shim: Path, mode: str, root: Path) -> dict[str, str]:
    return {"LD_PRELOAD": str(shim), "PRISM_NC_MODE": mode, "PRISM_NC_ROOT": str(root)}


def _stat_hidden(shim: Path, root: Path) -> bool:
    """Whether the shim's hide mode hides a file just made in the new dir `root` from
    this Python's os.stat, which needs the shim and Python built against glibc 2.33 or
    later. tools/negative_controls.sh makes the same check before its rows."""
    root.mkdir()
    (root / "f").touch()
    probe = subprocess.run(
        [sys.executable, "-c", "import os, sys; os.stat(sys.argv[1])", root / "f"],
        env={**os.environ, **_shim_env(shim, "hide", root)},
        check=False,
        capture_output=True,
    )
    return probe.returncode != 0


def _violations(record: dict[str, Any]) -> dict[str, int]:
    return {s["property"]: s["violations"] for s in record["semantics"]}


def _broken(record: dict[str, Any]) -> list[str]:
    return sorted(p for p, v in _violations(record).items() if v > 0)


def _rows() -> list[tuple[str, str | None, Count | Mismatch | None, str, list[str]]]:
    """The rows of `ROWS` in tools/negative_controls.sh, each as its shim mode, the
    property the shim breaks or None, its expect, the scenario, and the scenario's
    params."""
    script = (TOOLS / "negative_controls.sh").read_text()
    [block] = re.findall(r"^ROWS=\(\n(.*?)^\)", script, re.MULTILINE | re.DOTALL)
    rows = []
    for row in re.findall(r'"(.*)"', block):
        head, *sets = row.split(" --set ")
        mode, prop, expect, scenario = head.split()
        rows.append((mode, *parse_row(prop, expect), scenario, sets))
    return rows


ROWS = _rows()


@pytest.mark.parametrize(
    ("mode", "prop", "scenario", "sets"),
    [
        pytest.param(mode, prop, scenario, sets, id="-".join([prop, scenario, *sets]))
        for mode, prop, expect, scenario, sets in ROWS
        if prop is not None and expect is None
    ],
)
def test_shim_fails_only_its_property(
    shim: Path, local_dir: Path, mode: str, prop: str, scenario: str, sets: list[str]
) -> None:
    """Each `fail` row of tools/negative_controls.sh works: its run with the shim
    fails on `prop` alone, and its run without the shim checks `prop` and finds no
    violation."""
    env = _shim_env(shim, mode, local_dir / "shim" / "target")
    code, record = _launch(local_dir / "shim", scenario, sets, env)
    assert (code, record["status"], _broken(record)) == (4, "failed", [prop])
    assert record["error"]["kind"] == "verify_mismatch"

    code, record = _launch(local_dir / "plain", scenario, sets, {})
    assert (code, record["status"], _broken(record)) == (0, "ok", [])
    assert prop in _violations(record)


@pytest.mark.parametrize(
    ("mode", "prop", "count", "scenario", "sets"),
    [
        pytest.param(
            mode,
            prop,
            count,
            scenario,
            sets,
            id="-".join([prop or mode, scenario, *sets]),
        )
        for mode, prop, count, scenario, sets in ROWS
        if isinstance(count, Count)
    ],
)
def test_shim_counts_an_unpromised_property(
    shim: Path,
    local_dir: Path,
    mode: str,
    prop: str | None,
    count: Count,
    scenario: str,
    sets: list[str],
) -> None:
    """Each `count` row of tools/negative_controls.sh works: both runs end ok and
    violate no other property, and the run with the shim counts `prop` and the
    row's hazard against the run without the shim as the row's expect says."""
    if "poll=stat" in sets and not _stat_hidden(shim, local_dir / "probe"):
        pytest.skip(f"the shim cannot hide files from stat in {sys.executable}")
    env = _shim_env(shim, mode, local_dir / "shim" / "target")
    code, record = _launch(local_dir / "shim", scenario, sets, env)
    plain_code, plain = _launch(local_dir / "plain", scenario, sets, {})
    assert (
        judge_count(prop, count, Run(code, [record]), Run(plain_code, [plain])) is None
    )


@pytest.mark.parametrize(
    ("mode", "word", "scenario", "sets"),
    [
        pytest.param(
            mode, expect.word, scenario, sets, id="-".join([mode, scenario, *sets])
        )
        for mode, _, expect, scenario, sets in ROWS
        if isinstance(expect, Mismatch)
    ],
)
def test_shim_fails_its_check(
    shim: Path, local_dir: Path, mode: str, word: str, scenario: str, sets: list[str]
) -> None:
    """Each `mismatch` row of tools/negative_controls.sh works: its run with the shim
    fails with kind verify_mismatch, a message that holds `word`, and no violated
    property, and its run without the shim ends ok with none."""
    env = _shim_env(shim, mode, local_dir / "shim" / "target")
    code, record = _launch(local_dir / "shim", scenario, sets, env)
    plain_code, plain = _launch(local_dir / "plain", scenario, sets, {})
    shim_run, plain_run = Run(code, [record]), Run(plain_code, [plain])
    assert judge_row(None, shim_run, plain_run, word) is None


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["--only", "drop,bogus", "{tmp}"],
            (
                "negative_controls.sh: unknown mode bogus; modes are lock append rename "
                "link stale estale excl torn hide hole drop manifest_first"
            ),
        ),
        (["--only"], "usage: negative_controls.sh [--only MODE[,MODE...]] DIR"),
        (
            ["--only", "", "{tmp}"],
            "usage: negative_controls.sh [--only MODE[,MODE...]] DIR",
        ),
    ],
)
def test_tool_rejects_a_bad_only(tmp_path: Path, args: list[str], message: str) -> None:
    """tools/negative_controls.sh exits 2 before it builds the shim when `--only`
    names a mode that no row runs, names none, or comes without its list."""
    proc = subprocess.run(
        ["bash", str(TOOLS / "negative_controls.sh")]
        + [a.format(tmp=tmp_path) for a in args],
        check=False,
        capture_output=True,
        text=True,
    )
    assert (proc.returncode, proc.stdout, proc.stderr) == (2, "", f"{message}\n")


def test_tool_runs_only_the_named_modes(shim: Path, local_dir: Path) -> None:
    """`--only drop,manifest_first` runs those two rows and no other, and both
    work."""
    proc = subprocess.run(
        ["bash", str(TOOLS / "negative_controls.sh")]
        + ["--only", "drop,manifest_first", str(local_dir)],
        env={**os.environ, "PYTHON": sys.executable},
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    rows = [line.split(" | ")[0] for line in proc.stdout.splitlines()[4:]]
    assert (proc.returncode, rows, proc.stderr) == (
        0,
        ["| drop", "| manifest_first"],
        "",
    )


@pytest.mark.parametrize("hidden", [True, False])
def test_tool_skips_the_stat_row_where_stat_is_not_hidden(
    shim: Path, local_dir: Path, hidden: bool
) -> None:
    """`--only hide` runs the row with poll=stat where the shim hides a new file from
    PYTHON's stat, and where it does not, as in a Python built against a glibc older
    than 2.33, skips that row with a line on stderr and still exits 0. A PYTHON that
    drops LD_PRELOAD for the tool's stat check stands in for such a Python."""
    python = sys.executable
    if not hidden:
        python = str(local_dir / "python")
        Path(python).write_text(
            "#!/bin/sh\n"
            "case $2 in *os.stat*) unset LD_PRELOAD ;; esac\n"
            f'exec {sys.executable} "$@"\n'
        )
        Path(python).chmod(0o755)
    elif not _stat_hidden(shim, local_dir / "probe"):
        pytest.skip(f"the shim cannot hide files from stat in {sys.executable}")
    proc = subprocess.run(
        ["bash", str(TOOLS / "negative_controls.sh"), "--only", "hide", str(local_dir)],
        env={**os.environ, "PYTHON": python},
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    rows = [line.split(" | ")[0] for line in proc.stdout.splitlines()[4:]]
    skipped = (
        "negative_controls.sh: skipped the hide row with poll=stat, since the shim "
        f"cannot hide files from stat in {python}\n"
    )
    assert (proc.returncode, rows, proc.stderr) == (
        (0, ["| hide"] * 3, "") if hidden else (0, ["| hide"] * 2, skipped)
    )


def test_append_shim_loses_three_records_in_four(shim: Path, local_dir: Path) -> None:
    """Without `O_APPEND`, the 4 ranks write their 1,000 records each over the same
    1,000 slots of one node's log, so each slot keeps one record whole and the
    other 3,000 are lost, while the run without the shim loses none."""
    env = _shim_env(shim, "append", local_dir / "shim" / "target")
    _, record = _launch(local_dir / "shim", "coord.append", [], env)
    _, plain = _launch(local_dir / "plain", "coord.append", [], {})
    counts = ("lost", "torn", "duplicated", "foreign", "out_of_order", "lost_share")
    got = [
        [r["phases"][0]["hazards"]["append"][k] for k in counts]
        for r in (record, plain)
    ]
    assert got == [[3000, 0, 0, 0, 0, 0.75], [0, 0, 0, 0, 0, 0.0]]
    [node] = record["phases"][0]["hazards"]["append"]["by_node"]
    assert (node["writers"], node["lost"]) == (4, 3000)


@pytest.mark.parametrize(
    ("mode", "scenario", "sets", "props"),
    [
        pytest.param("lock", "coord.lock", LOCK, ["fcntl_exclusion"], id="lock-fcntl"),
        pytest.param(
            "lock",
            "coord.lock",
            [*LOCK, "lock_kind=flock"],
            ["flock_exclusion"],
            id="lock-flock",
        ),
        pytest.param(
            "rename", "coord.claim", [], ["rename_exclusive"], id="rename-claim"
        ),
        pytest.param(
            "link",
            "swarm.state",
            ["style=link", "placement=same_node"],
            ["link_exclusive", "no_estale", "close_to_open"],
            id="link-state",
        ),
    ],
)
def test_shim_acts_only_under_its_root(
    shim: Path,
    local_dir: Path,
    mode: str,
    scenario: str,
    sets: list[str],
    props: list[str],
) -> None:
    """A root of `t` leaves `t2` alone, though its path starts with the root's, at
    each call site that matches the root: fcntl and flock match descriptors, rename
    and link match paths. `props` lists every property the record checks."""
    env = _shim_env(shim, mode, local_dir / "t")
    code, record = _launch(local_dir / "t2", scenario, sets, env)
    assert (code, _violations(record)) == (0, dict.fromkeys(props, 0))


# Reads `f` in the dir argv[1] after writing v1, and twice after writing v2 in place
# through a read-write open, and prints what each read returned.
STALE_STEPS = """
import json, os, sys
path = sys.argv[1] + "/f"

def write(flags, data):
    fd = os.open(path, flags, 0o644)
    os.pwrite(fd, data, 0)
    os.close(fd)

def read():
    fd = os.open(path, os.O_RDONLY)
    data = os.read(fd, 8).decode()
    os.close(fd)
    return data

write(os.O_WRONLY | os.O_CREAT | os.O_TRUNC, b"v1")
seen = [read()]
write(os.O_RDWR, b"v2")
print(json.dumps([*seen, read(), read()]))
"""

# Replaces `f` in the dir argv[1] by rename, opens it read-only, replaces it again,
# then opens it for writing and twice read-only. Then does the same read-only opens
# of a directory `d`, and prints how each open ended.
ESTALE_STEPS = """
import errno, json, os, sys
path = sys.argv[1] + "/f"
sub = sys.argv[1] + "/d"

def replace():
    os.close(os.open(path + ".new", os.O_WRONLY | os.O_CREAT, 0o644))
    os.rename(path + ".new", path)

def replace_dir():
    os.mkdir(sub + ".new")
    os.rename(sub + ".new", sub)

def try_open(name, flags):
    try:
        os.close(os.open(name, flags))
    except OSError as err:
        return errno.errorcode[err.errno]
    return "ok"

replace()
seen = [try_open(path, os.O_RDONLY)]
replace()
seen += [try_open(path, flags) for flags in (os.O_WRONLY, os.O_RDONLY, os.O_RDONLY)]
replace_dir()
seen.append(try_open(sub, os.O_RDONLY))
replace_dir()
seen.append(try_open(sub, os.O_RDONLY))
print(json.dumps(seen))
"""

# Creates `f` in the dir argv[1] with O_EXCL twice, then unlinks it three times, the
# last time through unlinkat, and prints how each call ended.
EXCL_STEPS = """
import errno, json, os, sys
path = sys.argv[1] + "/f"
here = os.open(sys.argv[1], os.O_RDONLY)

def attempt(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except OSError as err:
        return errno.errorcode[err.errno]
    return "ok"

seen = [attempt(os.open, path, os.O_WRONLY | os.O_CREAT | os.O_EXCL) for _ in "ab"]
seen += [attempt(os.unlink, path) for _ in "ab"]
seen.append(attempt(os.unlink, path, dir_fd=here))
print(json.dumps(seen))
"""

# Writes 1,000 bytes to `f` in the dir argv[1] twice after an O_TRUNC open and once
# after an open without it, and prints what each write returned.
TORN_STEPS = """
import json, os, sys
path = sys.argv[1] + "/f"
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
seen = [os.write(fd, b"x" * 1000), os.write(fd, b"x" * 1000)]
os.close(fd)
fd = os.open(path, os.O_WRONLY)
seen.append(os.write(fd, b"x" * 1000))
print(json.dumps(seen))
"""

# Appends 100 bytes to `f` in the dir argv[1] 20 times through an O_APPEND
# descriptor while a thread rereads the file, then writes 100 bytes through a
# descriptor without O_APPEND. Prints the bytes the writes returned, whether the
# thread read a zero byte, the file, and whether the first descriptor still has
# O_APPEND.
HOLE_STEPS = """
import fcntl, json, os, sys, threading
path = sys.argv[1] + "/f"
fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
ready, done, zeros = threading.Event(), threading.Event(), [False]

def watch():
    rd = os.open(path, os.O_RDONLY)
    while not done.is_set():
        zeros[0] |= b"\\0" in os.pread(rd, 4096, 0)
        ready.set()
    os.close(rd)

reader = threading.Thread(target=watch)
reader.start()
ready.wait()
wrote = sum(os.write(fd, b"x" * 100) for _ in range(20))
done.set()
reader.join()
plain = os.open(path, os.O_WRONLY)
wrote += os.write(plain, b"y" * 100)
os.close(plain)
data = open(path, "rb").read().decode()
appends = fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_APPEND != 0
print(json.dumps([wrote, zeros[0], data, appends]))
"""

# Writes to `a.open` in the dir argv[1] by writev, write, writev of two buffers, and
# write, with a write to `b` after the first, and prints what each write returned and
# what `a.open` then holds.
DROP_STEPS = """
import json, os, sys
here = sys.argv[1]
fd = os.open(here + "/a.open", os.O_RDWR | os.O_CREAT, 0o644)
other = os.open(here + "/b", os.O_WRONLY | os.O_CREAT, 0o644)
seen = [os.writev(fd, [b"1"]), os.write(other, b"x"), os.write(fd, b"2")]
seen += [os.writev(fd, [b"3", b"3"]), os.write(fd, b"4")]
seen.append(os.pread(fd, 8, 0).decode())
print(json.dumps(seen))
"""

# Renames `a.open` to `a.log` and `b.open` to `b.seg` in the dir argv[1], writes to
# `a.log`, appends a line to `manifest`, renames `c.open` to `c.seg` through renameat,
# and appends two more lines. Prints the dir's names after each step, and for each
# line whether its write took at least 0.2 s.
MANIFEST_FIRST_STEPS = """
import json, os, sys, time
here = sys.argv[1]

def names():
    return sorted(os.listdir(here))

def note():
    fd = os.open(here + "/manifest", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    start = time.monotonic()
    os.write(fd, b"line\\n")
    os.close(fd)
    return time.monotonic() - start >= 0.2

for name in ("a", "b", "c"):
    os.close(os.open(f"{here}/{name}.open", os.O_WRONLY | os.O_CREAT, 0o644))
os.rename(here + "/a.open", here + "/a.log")
os.rename(here + "/b.open", here + "/b.seg")
fd = os.open(here + "/a.log", os.O_WRONLY)
os.write(fd, b"x")
os.close(fd)
seen = [names(), note(), names()]
os.rename(here + "/c.open", here + "/c.seg", src_dir_fd=os.open(here, os.O_RDONLY))
seen += [names(), note(), names(), note()]
print(json.dumps(seen))
"""


@pytest.mark.parametrize(
    ("mode", "steps", "under", "outside"),
    [
        pytest.param(
            "stale", STALE_STEPS, ["v1", "v1", "v2"], ["v1", "v2", "v2"], id="stale"
        ),
        pytest.param(
            "estale",
            ESTALE_STEPS,
            ["ok", "ok", "ESTALE", "ok", "ok", "ok"],
            ["ok", "ok", "ok", "ok", "ok", "ok"],
            id="estale",
        ),
        pytest.param(
            "excl",
            EXCL_STEPS,
            ["ok", "ok", "ok", "ok", "ok"],
            ["ok", "EEXIST", "ok", "ENOENT", "ENOENT"],
            id="excl",
        ),
        pytest.param(
            "torn", TORN_STEPS, [500, 1000, 1000], [1000, 1000, 1000], id="torn"
        ),
        pytest.param(
            "hole",
            HOLE_STEPS,
            [2100, True, "y" * 100 + "x" * 1900, True],
            [2100, False, "y" * 100 + "x" * 1900, True],
            id="hole",
        ),
        pytest.param(
            "drop",
            DROP_STEPS,
            [1, 1, 1, 2, 1, "124"],
            [1, 1, 1, 2, 1, "12334"],
            id="drop",
        ),
        pytest.param(
            "manifest_first",
            MANIFEST_FIRST_STEPS,
            [
                ["a.log", "b.open", "c.open"],
                True,
                ["a.log", "b.seg", "c.open", "manifest"],
                ["a.log", "b.seg", "c.open", "manifest"],
                True,
                ["a.log", "b.seg", "c.seg", "manifest"],
                False,
            ],
            [
                ["a.log", "b.seg", "c.open"],
                False,
                ["a.log", "b.seg", "c.open", "manifest"],
                ["a.log", "b.seg", "c.seg", "manifest"],
                False,
                ["a.log", "b.seg", "c.seg", "manifest"],
                False,
            ],
            id="manifest_first",
        ),
    ],
)
def test_mode_mechanics(
    shim: Path,
    tmp_path: Path,
    mode: str,
    steps: str,
    under: list[Any],
    outside: list[Any],
) -> None:
    """Each of the shim's root `t` and `t2`, whose path starts with the root's, gets
    one process that runs `steps`: the mode acts on each call in `t` as the shim's
    header says, and leaves `t2` alone."""
    root = tmp_path.resolve()
    env = {**os.environ, **_shim_env(shim, mode, root / "t")}
    seen = []
    for name in ("t", "t2"):
        (root / name).mkdir()
        proc = subprocess.run(
            [sys.executable, "-c", steps, str(root / name)],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        seen.append(json.loads(proc.stdout))
    assert seen == [under, outside]


# Creates the dir `d` and the file `f` in the dir argv[1] when argv[2] is `create`,
# then prints how an open of `f` and each C library stat function that argv[3:] names
# of it ended, as "ok" or the error's text, and the names that listing the dir
# returned. Python calls stat or stat64, by how it was built, so ctypes calls each
# where the shim wraps them.
STAT_CALLS = [] if OLD_GLIBC else ["stat", "stat64"]
HIDE_LOOK = """
import ctypes, json, os, sys
here = sys.argv[1]
if sys.argv[2] == "create":
    os.mkdir(here + "/d")
    os.close(os.open(here + "/f", os.O_WRONLY | os.O_CREAT, 0o644))
libc = ctypes.CDLL(None, use_errno=True)
ended = []
try:
    os.close(os.open(here + "/f", os.O_RDONLY))
    ended.append("ok")
except OSError as err:
    ended.append(err.strerror)
for name in sys.argv[3:]:
    failed = getattr(libc, name)((here + "/f").encode(), ctypes.create_string_buffer(256))
    ended.append(os.strerror(ctypes.get_errno()) if failed else "ok")
print(json.dumps([*ended, sorted(os.listdir(here))]))
"""


def test_hide_mechanics(shim: Path, tmp_path: Path) -> None:
    """Under the shim's root `t`, a new file opens, stats, and lists in the process
    that created it, is missing to open, to listing, and with glibc 2.33 or later to
    `stat` and `stat64` in another process until it is 2 s old, and shows after that,
    while a new dir shows at once. In `t2`, whose path starts with the root's, every
    look finds both."""
    root = tmp_path.resolve()
    env = {**os.environ, **_shim_env(shim, "hide", root / "t")}

    def look(name: str, step: str) -> Any:
        proc = subprocess.run(
            [sys.executable, "-c", HIDE_LOOK, str(root / name), step, *STAT_CALLS],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout)

    for name in ("t", "t2"):
        (root / name).mkdir()
    seen = [look(name, "create") for name in ("t", "t2")]
    seen += [look(name, "look") for name in ("t", "t2")]
    time.sleep(2.1)
    seen += [look(name, "look") for name in ("t", "t2")]
    both = ["ok"] * (1 + len(STAT_CALLS)) + [["d", "f"]]
    gone = [os.strerror(errno.ENOENT)] * (1 + len(STAT_CALLS)) + [["d"]]
    assert seen == [both, both, gone, both, both, both]


@pytest.mark.parametrize(
    ("env", "message"),
    [
        (
            {"PRISM_NC_MODE": "unlink"},
            (
                "PRISM_NC_MODE must be one of lock, append, rename, link, stale, "
                "estale, excl, torn, hide, hole, knee, drop, manifest_first"
            ),
        ),
        ({"PRISM_NC_MODE": "lock"}, "PRISM_NC_ROOT must be an absolute path"),
        (
            {"PRISM_NC_MODE": "lock", "PRISM_NC_ROOT": "target"},
            "PRISM_NC_ROOT must be an absolute path",
        ),
        *[
            pytest.param(
                {"PRISM_NC_MODE": "knee", "PRISM_NC_ROOT": "/t", **knee},
                message,
                marks=NEEDS_STAT,
            )
            for knee, message in [
                ({}, "PRISM_NC_KNEE_K must be an integer from 0 to 1000000"),
                (
                    {"PRISM_NC_KNEE_K": ""},
                    "PRISM_NC_KNEE_K must be an integer from 0 to 1000000",
                ),
                (
                    {"PRISM_NC_KNEE_K": "2x"},
                    "PRISM_NC_KNEE_K must be an integer from 0 to 1000000",
                ),
                (
                    {"PRISM_NC_KNEE_K": "1000001"},
                    "PRISM_NC_KNEE_K must be an integer from 0 to 1000000",
                ),
                (
                    {"PRISM_NC_KNEE_K": "2", "PRISM_NC_KNEE_US": "0"},
                    "PRISM_NC_KNEE_US must be an integer from 1 to 100000",
                ),
                (
                    {"PRISM_NC_KNEE_K": "2", "PRISM_NC_KNEE_US": "1000"},
                    "PRISM_NC_KNEE_FILE must be an absolute path",
                ),
                (
                    {
                        "PRISM_NC_KNEE_K": "2",
                        "PRISM_NC_KNEE_US": "1000",
                        "PRISM_NC_KNEE_FILE": "counts",
                    },
                    "PRISM_NC_KNEE_FILE must be an absolute path",
                ),
                (
                    {
                        "PRISM_NC_KNEE_K": "2",
                        "PRISM_NC_KNEE_US": "1000",
                        "PRISM_NC_KNEE_FILE": "{tmp}/missing/counts",
                    },
                    "cannot map PRISM_NC_KNEE_FILE: No such file or directory",
                ),
                (
                    {
                        "PRISM_NC_KNEE_K": "2",
                        "PRISM_NC_KNEE_US": "1000",
                        "PRISM_NC_KNEE_FILE": "/dev/null",
                    },
                    "cannot map PRISM_NC_KNEE_FILE: Invalid argument",
                ),
                (
                    {
                        "PRISM_NC_KNEE_K": "2",
                        "PRISM_NC_KNEE_US": "1000",
                        "PRISM_NC_KNEE_FILE": "{tmp}/foreign",
                    },
                    "PRISM_NC_KNEE_FILE holds something else",
                ),
            ]
        ],
    ],
)
def test_shim_rejects_a_bad_environment(
    shim: Path, tmp_path: Path, env: dict[str, str], message: str
) -> None:
    """`{tmp}` in a value stands for a temp dir that holds `foreign`, 4096 bytes of
    `Z`, which the shim leaves whole."""
    (tmp_path / "foreign").write_bytes(b"Z" * 4096)
    clean = {k: v for k, v in os.environ.items() if not k.startswith("PRISM_NC_")}
    proc = subprocess.run(
        [sys.executable, "-c", "pass"],
        env={
            **clean,
            "LD_PRELOAD": str(shim),
            **{k: v.format(tmp=tmp_path) for k, v in env.items()},
        },
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert (proc.returncode, proc.stderr) == (2, f"negative_controls shim: {message}\n")
    assert (tmp_path / "foreign").read_bytes() == b"Z" * 4096


def _knee_env(shim: Path, root: Path, k: int, counts: Path) -> dict[str, str]:
    """The environment of a process under the shim's knee mode, which waits 10 ms
    before each path call under `root` while more than `k` are in flight."""
    return {
        **os.environ,
        **_shim_env(shim, "knee", root),
        "PRISM_NC_KNEE_K": str(k),
        "PRISM_NC_KNEE_US": "10000",
        "PRISM_NC_KNEE_FILE": str(counts),
    }


# Times 20 opens of `f` in the dir argv[1] under a timer signal every 1 ms, then
# makes 20 of `f` in argv[2], and prints the time and how an open of a missing file
# in argv[1] ended. The steps open rather than stat, because a Python built against
# glibc older than 2.33 calls stat functions that the shim does not wrap.
KNEE_STEPS = """
import json, os, signal, sys, time
signal.signal(signal.SIGALRM, lambda *_: None)
signal.setitimer(signal.ITIMER_REAL, 0.001, 0.001)
start = time.monotonic()
for _ in range(20):
    os.close(os.open(sys.argv[1] + "/f", os.O_RDONLY))
took = time.monotonic() - start
signal.setitimer(signal.ITIMER_REAL, 0)
for _ in range(20):
    os.close(os.open(sys.argv[2] + "/f", os.O_RDONLY))
try:
    os.open(sys.argv[1] + "/missing", os.O_RDONLY)
except FileNotFoundError:
    print(json.dumps([took, "ENOENT"]))
"""


@NEEDS_STAT
def test_knee_slows_each_call_past_k(shim: Path, tmp_path: Path) -> None:
    """With K 0, each path call under the root `t` waits 10 ms, itself in flight,
    however often a signal arrives, and fails with its own errno, while calls in
    `t2`, whose path starts with the root's, are neither counted nor slowed."""
    root = tmp_path.resolve()
    for name in ("t", "t2"):
        (root / name).mkdir()
        (root / name / "f").touch()
    proc = subprocess.run(
        [sys.executable, "-c", KNEE_STEPS, str(root / "t"), str(root / "t2")],
        env=_knee_env(shim, root / "t", 0, root / "counts"),
        check=True,
        capture_output=True,
        text=True,
    )
    took, failed = json.loads(proc.stdout)
    assert (took >= 20 * 0.01, failed) == (True, "ENOENT")
    assert read_knee(root / "counts") == KneeCounts(
        inflight=0, calls=21, delayed=21, peak=1
    )


# Calls each C library function that the knee mode counts, through ctypes so that
# each runs by its own name, on files in the dir argv[1], which holds `f`. Each
# rename and link runs once from the dir argv[2], which holds `x`, into argv[1]
# and once from argv[1] out to argv[2], since a call counts when either of its
# paths lies under the root.
KNEE_CALLS = """
import ctypes, os, sys
libc = ctypes.CDLL(None)
libc.opendir.restype = ctypes.c_void_p
at_fdcwd = -100  # fcntl.h on Linux
here, out = os.fsencode(sys.argv[1]), os.fsencode(sys.argv[2])
f, g, h = here + b"/f", here + b"/g", here + b"/h"
x, y, z = out + b"/x", out + b"/y", out + b"/z"
st = ctypes.create_string_buffer(4096)
fds = [libc.open(f, os.O_RDONLY), libc.open64(f, os.O_RDONLY)]
fds += [libc.openat(at_fdcwd, f, os.O_RDONLY), libc.openat64(at_fdcwd, f, os.O_RDONLY)]
for fd in fds:
    os.close(fd)
rcs = [libc.stat(f, st), libc.stat64(f, st), libc.lstat(f, st), libc.lstat64(f, st)]
rcs += [libc.fstatat(at_fdcwd, f, st, 0), libc.fstatat64(at_fdcwd, f, st, 0)]
rcs.append(libc.closedir(ctypes.c_void_p(libc.opendir(here))))
rcs += [libc.rename(x, g), libc.rename(g, x)]
rcs += [libc.renameat(at_fdcwd, x, at_fdcwd, g), libc.renameat(at_fdcwd, g, at_fdcwd, x)]
rcs += [libc.link(x, g), libc.link(f, y)]
rcs += [libc.linkat(at_fdcwd, x, at_fdcwd, h, 0), libc.linkat(at_fdcwd, f, at_fdcwd, z, 0)]
rcs += [libc.unlink(g), libc.unlinkat(at_fdcwd, h, 0)]
assert rcs == [0] * 17, rcs
"""


@NEEDS_STAT
def test_knee_counts_each_path_call(shim: Path, tmp_path: Path) -> None:
    """Each call of the 17 C library functions that the knee mode wraps counts once
    on a path under the root, a rename or link with either path there, and none
    waits under K 2."""
    root, out = tmp_path.resolve() / "t", tmp_path.resolve() / "o"
    root.mkdir()
    out.mkdir()
    (root / "f").touch()
    (out / "x").touch()
    subprocess.run(
        [sys.executable, "-c", KNEE_CALLS, str(root), str(out)],
        env=_knee_env(shim, root, 2, tmp_path / "counts"),
        check=True,
    )
    assert read_knee(tmp_path / "counts") == KneeCounts(
        inflight=0, calls=21, delayed=0, peak=1
    )


# Opens the path argv[1] read-only.
READ_OPEN = "import os, sys; os.open(sys.argv[1], os.O_RDONLY)"

# Times one open and close of the path argv[1] and prints the time.
TIMED_OPEN = """
import os, sys, time
start = time.monotonic()
os.close(os.open(sys.argv[1], os.O_RDONLY))
print(time.monotonic() - start)
"""


@NEEDS_STAT
def test_knee_counts_calls_in_flight(shim: Path, tmp_path: Path) -> None:
    """Two processes blocked in the open of a FIFO under the root are two calls in
    flight, so a third call waits under K 2 and not under K 3, and counts as in
    flight while it waits."""
    root = tmp_path.resolve() / "t"
    root.mkdir()
    (root / "f").touch()
    fifo, counts = root / "q", tmp_path.resolve() / "counts"
    os.mkfifo(fifo)
    # With the magic in place, read_knee can read the file before a shim maps it.
    counts.write_bytes(b"PRNCKNE1" + bytes(32))
    readers = [
        subprocess.Popen(
            [sys.executable, "-c", READ_OPEN, str(fifo)],
            env=_knee_env(shim, root, 3, counts),
        )
        for _ in range(2)
    ]
    timed = [sys.executable, "-c", TIMED_OPEN, str(root / "f")]
    # A wait of 100 ms leaves time to read the counters while the call waits.
    env = {**_knee_env(shim, root, 2, counts), "PRISM_NC_KNEE_US": "100000"}
    try:
        deadline = time.monotonic() + HANG_S
        while read_knee(counts).inflight < 2:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        env3 = _knee_env(shim, root, 3, counts)
        subprocess.run(timed, env=env3, check=True, capture_output=True)
        waiter = subprocess.Popen(timed, env=env, stdout=subprocess.PIPE, text=True)
        seen: set[int] = set()
        while waiter.poll() is None:
            seen.add(read_knee(counts).inflight)
            time.sleep(0.001)
        took = float(waiter.communicate()[0])
        os.close(os.open(fifo, os.O_WRONLY))
        assert [r.wait(timeout=HANG_S) for r in readers] == [0, 0]
    finally:
        for r in readers:
            r.kill()
    assert (waiter.returncode, took >= 0.1, seen) == (0, True, {2, 3})
    assert read_knee(counts) == KneeCounts(inflight=0, calls=4, delayed=1, peak=3)
