# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Run the worktree's `tools/testbeds.sh` as uid 0 in an unprivileged user
namespace (`unshare -r`) to check directory claims and their release.
The `PATH` stubs log bed commands and simulate mount, loop device, format, and
chown operations, calling real binaries only for `stat`, `realpath`, `head`,
`cut`, `find`, `mkdir`, `mv`, `touch`, `rm`, and `rmdir`.
`stat -f -c %T .` prints `TB_FSTYPE`, which defaults to `ext4`.
The `rm` and `rmdir` stubs log their calls and run the real binaries only on
paths under the test's directory. The module skips without unprivileged `unshare`.
With `fail_write`, every write that grows a file fails with `EFBIG`, including
the stubs' log appends, so the run writes no log line."""

import os
import resource
import shlex
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

import pytest

TESTBEDS = Path(__file__).resolve().parents[2] / "tools" / "testbeds.sh"
RunResult = tuple[int, str, str, list[str]]


def _unshare_works() -> bool:
    try:
        result = subprocess.run(
            ["unshare", "-r", "true"], check=False, capture_output=True, timeout=60
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


pytestmark = pytest.mark.skipif(
    not _unshare_works(), reason="needs unprivileged unshare"
)


@pytest.fixture
def stub_dir(tmp_path: Path) -> Path:
    """Simulate bed commands and log their arguments without changing any mounts."""
    stubs = tmp_path / "bin"
    stubs.mkdir()
    real_commands = (
        "stat",
        "realpath",
        "head",
        "cut",
        "find",
        "mkdir",
        "touch",
        "rm",
        "rmdir",
    )
    bindings = []
    for name in (*real_commands, "mv"):
        program = shutil.which(name)
        assert program is not None, f"missing command: {name}"
        bindings.append(f"[{name}]={shlex.quote(os.path.abspath(program))}")

    stub = stubs / "stub"
    stub.write_text(
        "#!/bin/bash\n"
        "set -eu\n"
        f"declare -A real=({' '.join(bindings)})\n"
        r"""name=${0##*/}
if [[ $name == touch && -n ${TB_MOVE_TO:-} && ! -e $TB_MOVE_TO ]]; then
    "${real[mv]}" -- "$TB_MOVE_FROM" "$TB_MOVE_TO"
    "${real[mkdir]}" -- "$TB_MOVE_FROM"
fi
outside_root=0
if [[ ${TB_FAIL:-} == "$name" || ! $name =~ ^(stat|realpath|head|cut|find)$ ]]; then
    line=$name
    for arg; do
        if [[ $arg != -* ]]; then
            arg=$("${real[realpath]}" -m -- "$arg")
            if [[ ( $name == rm || $name == rmdir ) && $arg != "$TB_ROOT/"* ]]; then
                outside_root=1
            fi
        fi
        line+=" $arg"
    done
    printf '%s\n' "$line" >> "$TB_LOG"
fi
[[ ${TB_FAIL:-} != "$name" && $outside_root == 0 ]] || exit 1
case $name in
    stat)
        if [[ -v TB_OWNER && $# == 3 && $1 == -c && $2 == '%u %a' && $3 == . ]]; then
            mode=$("${real[stat]}" -c %a .)
            printf '%s %s\n' "$TB_OWNER" "$mode"
        elif [[ $# == 4 && $1 == -f && $2 == -c && $3 == %T && $4 == . ]]; then
            printf '%s\n' "${TB_FSTYPE-ext4}"
        else
            exec "${real[stat]}" "$@" 2>/dev/null
        fi
        ;;
    realpath|head|cut|find) exec "${real[$name]}" "$@" 2>/dev/null ;;
    mkdir|touch|rm|rmdir) exec "${real[$name]}" "$@" >/dev/null 2>&1 ;;
    mountpoint) exit 1 ;;
    losetup)
        if [[ ${1:-} == --find && ${2:-} == --show ]]; then
            printf '/dev/loop0\n'
        fi
        ;;
    blkid) exit 2 ;;
esac
"""
    )
    stub.chmod(0o755)
    for name in (
        *real_commands,
        "chattr",
        "truncate",
        "losetup",
        "blkid",
        "mkfs.ext4",
        "mkfs.xfs",
        "mountpoint",
        "mount",
        "chown",
        "umount",
        "fuser",
    ):
        (stubs / name).symlink_to(stub.name)
    return stubs


def _run(
    stubs: Path,
    action: str,
    arg: str | Path,
    *,
    user: str = "alice",
    fail_at: str | None = None,
    move_to: Path | None = None,
    owner: int | None = None,
    fail_write: bool = False,
    fs_type: str | None = None,
) -> RunResult:
    def limit_file_size() -> None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)

    with (
        tempfile.TemporaryDirectory(dir=stubs.parent) as cwd,
        tempfile.NamedTemporaryFile(mode="r", dir=stubs.parent) as log,
    ):
        env = [
            f"PATH={stubs}",
            f"SUDO_USER={user}",
            f"TB_LOG={log.name}",
            f"TB_ROOT={os.path.realpath(stubs.parent)}",
        ]
        if fail_at is not None:
            env.append(f"TB_FAIL={fail_at}")
        if move_to is not None:
            env.extend((f"TB_MOVE_FROM={arg}", f"TB_MOVE_TO={move_to}"))
        if owner is not None:
            env.append(f"TB_OWNER={owner}")
        if fs_type is not None:
            env.append(f"TB_FSTYPE={fs_type}")
        result = subprocess.run(
            ["unshare", "-r", "env", "-i", *env, "/bin/bash", TESTBEDS, action, arg],
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
            preexec_fn=limit_file_size if fail_write else None,
        )
        return result.returncode, result.stdout, result.stderr, log.read().splitlines()


def test_only_the_claimant_can_use_the_beds(tmp_path: Path, stub_dir: Path) -> None:
    """The claimant's `up` claims DIR and can repeat, another user's `up` and
    `down` exit 2 and run nothing, and the claimant's `down` removes the ledger
    last."""
    beds = tmp_path / "beds"
    path = os.path.realpath(beds)
    ledger = beds / ".testbeds"
    up_stdout = (
        f'{{"ext4": "{path}/ext4", "xfs": "{path}/xfs", "tmpfs": "{path}/tmpfs"}}\n'
    )
    refusal: RunResult = (
        2,
        "",
        f"testbeds.sh: the beds under {path} belong to alice\n",
        [],
    )

    first = _run(stub_dir, "up", beds)
    first_claim = ledger.read_text() if ledger.is_file() else None
    second = _run(stub_dir, "up", beds)
    second_claim = ledger.read_text() if ledger.is_file() else None
    bob_up = _run(stub_dir, "up", beds, user="bob")
    bob_down = _run(stub_dir, "down", beds, user="bob")
    down = _run(stub_dir, "down", beds)

    assert (
        first[:3],
        first_claim,
        second[:3],
        second_claim,
        bob_up,
        bob_down,
        down[0],
        down[3][-1:],
    ) == (
        (0, up_stdout, ""),
        "alice\n",
        (0, up_stdout, ""),
        "alice\n",
        refusal,
        refusal,
        0,
        [f"rm -f {path}/.testbeds"],
    )


def test_rerun_leaves_the_claim_as_it_is(tmp_path: Path, stub_dir: Path) -> None:
    """A second `up` by the claimant preserves the ledger byte for byte."""
    beds = tmp_path / "beds"
    path = os.path.realpath(beds)
    ledger = beds / ".testbeds"
    up_stdout = (
        f'{{"ext4": "{path}/ext4", "xfs": "{path}/xfs", "tmpfs": "{path}/tmpfs"}}\n'
    )

    assert _run(stub_dir, "up", beds)[0] == 0
    assert ledger.read_bytes() == b"alice\n"
    ledger.write_bytes(b"alice\nnote\n")

    assert _run(stub_dir, "up", beds)[:3] == (0, up_stdout, "")
    assert ledger.read_bytes() == b"alice\nnote\n"


@pytest.mark.parametrize("fail_write", [True, False], ids=["write-fails", "left-empty"])
def test_stopped_first_claim_claims_nothing(
    tmp_path: Path, stub_dir: Path, fail_write: bool
) -> None:
    """An empty ledger after a failed or interrupted first claim leaves DIR unclaimed."""
    beds = tmp_path / "beds"
    beds.mkdir()
    os.chmod(beds, 0o755)
    path = os.path.realpath(beds)
    ledger = beds / ".testbeds"
    up_stdout = (
        f'{{"ext4": "{path}/ext4", "xfs": "{path}/xfs", "tmpfs": "{path}/tmpfs"}}\n'
    )

    if fail_write:
        status, stdout, stderr, _ = _run(stub_dir, "up", beds, fail_write=True)
        assert (status, stdout) == (1, "")
        assert stderr.endswith("printf: write error: File too large\n")
    else:
        ledger.write_bytes(b"")
    assert os.listdir(beds) == [".testbeds"]
    assert ledger.read_bytes() == b""

    assert _run(stub_dir, "down", beds) == (0, "", "", [])
    assert os.listdir(beds) == [".testbeds"]
    assert ledger.read_bytes() == b""

    assert _run(stub_dir, "up", beds)[:3] == (0, up_stdout, "")
    assert ledger.read_text() == "alice\n"


@pytest.mark.parametrize(
    ("dotfile", "link_contents"),
    [(False, None), (True, None), (False, b""), (False, b"alice\n")],
    ids=["image-and-dir", "dotfile", "ledger-link-empty", "ledger-link-claim"],
)
def test_refuses_populated_directory_without_ledger(
    tmp_path: Path, stub_dir: Path, dotfile: bool, link_contents: bytes | None
) -> None:
    """Both commands leave existing files in an unclaimed directory alone."""
    beds = tmp_path / "beds"
    beds.mkdir()
    os.chmod(beds, 0o755)
    outside = tmp_path / "outside"
    if link_contents is not None:
        outside.write_bytes(link_contents)
        (beds / ".testbeds").symlink_to(outside)
        staged: dict[str, bytes] = {}
        entries = [".testbeds"]
    elif dotfile:
        staged = {".keep": b"keep\n"}
        entries = [".keep"]
    else:
        staged = {"ext4.img": b"\x5a" * 1048576, "btrfs/keep.txt": b"keep\n"}
        entries = ["btrfs", "ext4.img"]
    for name, contents in staged.items():
        file = beds / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(contents)
    path = os.path.realpath(beds)
    refusal: RunResult = (
        2,
        "",
        f"testbeds.sh: {path} holds files and no .testbeds ledger\n",
        [],
    )

    up = _run(stub_dir, "up", beds)
    down = _run(stub_dir, "down", beds)

    assert (up, down) == (refusal, refusal)
    assert {name: (beds / name).read_bytes() for name in staged} == staged
    assert sorted(os.listdir(beds)) == entries
    if link_contents is not None:
        assert outside.read_bytes() == link_contents
        assert os.readlink(beds / ".testbeds") == str(outside)


def test_failed_listing_stops_before_any_change(tmp_path: Path, stub_dir: Path) -> None:
    """Both commands stop before changing an empty directory if its listing fails."""
    beds = tmp_path / "beds"
    beds.mkdir()
    os.chmod(beds, 0o755)

    for action in ("up", "down"):
        status, stdout, _, log = _run(stub_dir, action, beds, fail_at="find")
        assert (status, stdout) == (1, "")
        assert [line.split()[0] for line in log] == ["find"]
        assert os.listdir(beds) == []


@pytest.mark.parametrize("claimed", [True, False], ids=["claimed", "empty"])
def test_refuses_directory_on_fuse(
    tmp_path: Path, stub_dir: Path, claimed: bool
) -> None:
    """Both commands refuse a FUSE directory and leave its link targets intact."""
    beds = tmp_path / "beds"
    beds.mkdir()
    os.chmod(beds, 0o755)
    victim = tmp_path / "victim"
    victim.mkdir()
    notes = victim / "notes.txt"
    notes.write_bytes(b"notes\n")
    payroll = tmp_path / "payroll.db"
    payroll.write_bytes(b"\x5a" * 1048576)
    ledger = beds / ".testbeds"
    if claimed:
        ledger.write_text("alice\n")
        (beds / "ext4").symlink_to(victim)
        (beds / "xfs.img").symlink_to(payroll)
        (beds / "tmpfs").symlink_to(victim)
    path = os.path.realpath(beds)
    refusal: RunResult = (2, "", f"testbeds.sh: {path} is on a FUSE filesystem\n", [])

    up = _run(stub_dir, "up", beds, fs_type="fuseblk")
    down = _run(stub_dir, "down", beds, fs_type="fuseblk")

    assert up == refusal
    assert down == refusal
    if claimed:
        assert sorted(os.listdir(beds)) == [".testbeds", "ext4", "tmpfs", "xfs.img"]
        assert ledger.read_text() == "alice\n"
        assert os.readlink(beds / "ext4") == str(victim)
        assert os.readlink(beds / "xfs.img") == str(payroll)
        assert os.readlink(beds / "tmpfs") == str(victim)
    else:
        assert sorted(os.listdir(beds)) == []
    assert os.listdir(victim) == ["notes.txt"]
    assert notes.read_bytes() == b"notes\n"
    assert payroll.read_bytes() == b"\x5a" * 1048576


def test_failed_statfs_stops_before_any_change(tmp_path: Path, stub_dir: Path) -> None:
    """Both commands stop at a failed statfs and leave the directory empty."""
    beds = tmp_path / "beds"
    beds.mkdir()
    os.chmod(beds, 0o755)

    for action in ("up", "down"):
        status, stdout, _, log = _run(stub_dir, action, beds, fail_at="stat")
        assert (status, stdout) == (1, "")
        assert [line.split()[:2] for line in log] == [["stat", "-f"]]
        assert os.listdir(beds) == []


def test_refuses_directory_root_does_not_own(tmp_path: Path, stub_dir: Path) -> None:
    """Both commands refuse an empty directory with a non-root owner."""
    beds = tmp_path / "beds"
    beds.mkdir()
    os.chmod(beds, 0o755)
    path = os.path.realpath(beds)
    stderr = (
        f"testbeds.sh: {path} is not a bed directory: "
        "root must own it and no other user may write it\n"
    )
    refusal: RunResult = (2, "", stderr, [])

    up = _run(stub_dir, "up", beds, owner=1001)
    down = _run(stub_dir, "down", beds, owner=1001)

    assert (up, down, os.listdir(beds)) == (refusal, refusal, [])


@pytest.mark.parametrize(
    "mode", [0o775, 0o757], ids=["group-writable", "other-writable"]
)
def test_refuses_writable_directory(tmp_path: Path, stub_dir: Path, mode: int) -> None:
    """Both commands refuse even an empty directory writable by group or other."""
    beds = tmp_path / "beds"
    beds.mkdir()
    os.chmod(beds, mode)
    path = os.path.realpath(beds)
    stderr = (
        f"testbeds.sh: {path} is not a bed directory: "
        "root must own it and no other user may write it\n"
    )
    refusal: RunResult = (2, "", stderr, [])

    assert (_run(stub_dir, "up", beds), _run(stub_dir, "down", beds)) == (
        refusal,
        refusal,
    )


@pytest.mark.parametrize("dangling", [True, False], ids=["dangling", "directory"])
@pytest.mark.parametrize("suffix", ["", "/"], ids=["plain", "trailing-slash"])
def test_refuses_symlink_argument(
    tmp_path: Path, stub_dir: Path, dangling: bool, suffix: str
) -> None:
    """Both commands reject a symbolic link and diagnose the argument as given."""
    directory = tmp_path / "directory"
    directory.mkdir()
    os.chmod(directory, 0o755)
    missing = tmp_path / "missing"
    link = tmp_path / "link"
    link.symlink_to(missing / "beds" if dangling else directory)
    arg = f"{link}{suffix}"
    refusal: RunResult = (2, "", f"testbeds.sh: {arg} is a symbolic link\n", [])

    up = _run(stub_dir, "up", arg, fail_at="mkdir")
    down = _run(stub_dir, "down", arg)

    assert (up, down, missing.exists(), os.listdir(directory)) == (
        refusal,
        refusal,
        False,
        [],
    )


def test_refuses_regular_file(tmp_path: Path, stub_dir: Path) -> None:
    """Both commands reject a regular file before running bed commands."""
    beds = tmp_path / "beds"
    beds.touch()
    path = os.path.realpath(beds)
    refusal: RunResult = (2, "", f"testbeds.sh: {path} is not a directory\n", [])

    assert (_run(stub_dir, "up", beds), _run(stub_dir, "down", beds)) == (
        refusal,
        refusal,
    )


def test_up_keeps_working_in_the_directory_it_entered(
    tmp_path: Path, stub_dir: Path
) -> None:
    """`up` keeps building the beds in the directory it entered after a rename."""
    beds = tmp_path / "beds"
    moved = tmp_path / "beds.moved"
    path = os.path.realpath(beds)

    status, _, stderr, log = _run(stub_dir, "up", beds, move_to=moved)

    assert status == 0, stderr
    assert (os.listdir(beds), sorted(os.listdir(moved))) == (
        [],
        [".testbeds", "ext4", "ext4.img", "tmpfs", "xfs", "xfs.img"],
    )
    assert [line for line in log if f"{path}/" in line] == []


def test_up_makes_only_the_parent_it_names(tmp_path: Path, stub_dir: Path) -> None:
    """`up` creates the named parent even when its name ends in a newline."""
    beds = tmp_path / "new\n" / "beds"

    up = _run(stub_dir, "up", beds)

    assert (up[0], (tmp_path / "new").exists()) == (0, False)
    assert (beds / ".testbeds").read_text() == "alice\n"


def test_failed_up_leaves_a_claim_for_down(tmp_path: Path, stub_dir: Path) -> None:
    """A failed format leaves a ledger that lets the claimant run `down`."""
    beds = tmp_path / "beds"
    path = os.path.realpath(beds)
    ledger = beds / ".testbeds"

    up = _run(stub_dir, "up", beds, fail_at="mkfs.xfs")
    claim = ledger.read_text() if ledger.is_file() else None
    down = _run(stub_dir, "down", beds)

    assert (up[0], claim, down[0], down[3][-1:]) == (
        1,
        "alice\n",
        0,
        [f"rm -f {path}/.testbeds"],
    )


def test_failed_down_leaves_a_claim_for_retry(tmp_path: Path, stub_dir: Path) -> None:
    """A failed `rmdir` leaves the ledger for a second `down` to finish."""
    beds = tmp_path / "beds"
    ledger = beds / ".testbeds"
    remove_claim = f"rm -f {os.path.realpath(beds)}/.testbeds"

    up = _run(stub_dir, "up", beds)
    failed = _run(stub_dir, "down", beds, fail_at="rmdir")
    claim = ledger.read_text() if ledger.is_file() else None
    retry = _run(stub_dir, "down", beds)

    assert (
        up[0],
        failed[0],
        remove_claim in failed[3],
        claim,
        retry[0],
        retry[3][-1:],
    ) == (
        0,
        1,
        False,
        "alice\n",
        0,
        [remove_claim],
    )


@pytest.mark.parametrize(
    "entry",
    ["btrfs", None, ".keep"],
    ids=["entry-left", "listing-fails", "dotfile-left"],
)
def test_down_keeps_the_claim_while_anything_is_left(
    tmp_path: Path, stub_dir: Path, entry: str | None
) -> None:
    """`down` keeps the claim until it can confirm that no other entries remain."""
    beds = tmp_path / "beds"
    path = os.path.realpath(beds)
    ledger = beds / ".testbeds"
    remove_claim = f"rm -f {path}/.testbeds"

    assert _run(stub_dir, "up", beds)[0] == 0
    if entry == "btrfs":
        (beds / "btrfs").mkdir()
    elif entry == ".keep":
        (beds / ".keep").write_bytes(b"keep\n")

    fail_at = "find" if entry is None else None
    status, stdout, stderr, log = _run(stub_dir, "down", beds, fail_at=fail_at)

    assert (status, remove_claim in log) == (1, False)
    assert ledger.read_text() == "alice\n"
    if entry is not None:
        assert (stdout, stderr) == (
            "",
            f"testbeds.sh: {path}/{entry} is still there, so {path} stays claimed\n",
        )
        if entry == "btrfs":
            (beds / "btrfs").rmdir()
        else:
            (beds / ".keep").unlink()

    retry = _run(stub_dir, "down", beds)
    assert (retry[0], retry[3][-1:]) == (0, [remove_claim])


@pytest.mark.parametrize("present", [False, True], ids=["missing", "empty"])
def test_down_leaves_missing_or_empty_directory_alone(
    tmp_path: Path, stub_dir: Path, present: bool
) -> None:
    """`down` exits silently without running bed commands on a missing or empty DIR."""
    beds = tmp_path / "beds"
    if present:
        beds.mkdir()
        os.chmod(beds, 0o755)

    assert _run(stub_dir, "down", beds) == (0, "", "", [])
    if present:
        assert os.listdir(beds) == []
    else:
        assert not os.path.lexists(beds)
