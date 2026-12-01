# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`tools/testbeds.sh` as root. `down` names the holder of a held bed, unmounts
every bed, removes what `up` made, and exits 1. Both commands exit 2 and leave the
path untouched when given a DIR the caller made, a root DIR with files and no
claim, a DIR another user can write, a symbolic link, or a DIR another user
claimed. Each test skips without passwordless sudo, and the held-bed test also
skips without `fuser`. The two refusal tests fail instead when
`PRISM_TEST_REQUIRE_BEDS` is set."""

import os
import shutil
import signal
import subprocess
from pathlib import Path

import pytest
from support.ranks import HANG_S

pytestmark = pytest.mark.integration

TESTBEDS = Path(__file__).resolve().parents[2] / "tools" / "testbeds.sh"


def _mounted_under(path: Path) -> list[str]:
    """The names of the mount points directly under `path`, from mountinfo
    (proc(5))."""
    found = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        point = Path(line.split()[4].replace("\\040", " "))
        if point.parent == path:
            found.append(point.name)
    return sorted(found)


def test_down_detaches_a_held_bed(tmp_path: Path) -> None:
    """A process whose cwd is in the xfs bed keeps `umount` from taking it, so
    `down` names the holder's pid on stderr by `fuser -vm`, unmounts that bed
    lazily, still takes the others down and removes everything `up` made, and
    exits 1."""
    sudo = subprocess.run(["sudo", "-n", "true"], check=False, capture_output=True)
    if sudo.returncode != 0:
        pytest.skip("needs passwordless sudo for loop mounts")
    if shutil.which("fuser") is None and not Path("/usr/sbin/fuser").exists():
        pytest.skip("needs fuser")

    beds = tmp_path / "beds"
    subprocess.run(
        ["sudo", "-n", str(TESTBEDS), "up", str(beds), "--size", "512M"],
        check=True,
        capture_output=True,
    )
    holder = subprocess.Popen(["sleep", "600"], cwd=beds / "xfs")
    try:
        down = subprocess.run(
            ["sudo", "-n", str(TESTBEDS), "down", str(beds)],
            check=False,
            capture_output=True,
            text=True,
            timeout=HANG_S,
        )
        assert (down.returncode, _mounted_under(beds)) == (1, []), down.stderr
        assert str(holder.pid) in down.stderr.split()
        assert sorted(os.listdir(beds)) == []
    finally:
        holder.send_signal(signal.SIGKILL)
        holder.wait()
        subprocess.run(
            ["sudo", "-n", str(TESTBEDS), "down", str(beds)],
            check=False,
            capture_output=True,
        )


def _require_passwordless_sudo() -> None:
    sudo = subprocess.run(
        ["sudo", "-n", "true"], check=False, capture_output=True, timeout=HANG_S
    )
    if sudo.returncode != 0:
        needs = "needs passwordless sudo for loop mounts"
        if os.environ.get("PRISM_TEST_REQUIRE_BEDS"):
            pytest.fail(f"{needs}, and PRISM_TEST_REQUIRE_BEDS is set")
        pytest.skip(needs)


@pytest.mark.parametrize("case", ["user-dir", "root-dir", "group-writable", "link-arg"])
def test_up_and_down_refuse_a_dir_they_did_not_make(tmp_path: Path, case: str) -> None:
    """Both commands exit 2 with one stderr line and change no file or mount on a
    DIR the caller made, a root DIR holding an image and no claim, a DIR its group
    can write, and a symbolic link argument."""
    _require_passwordless_sudo()
    sudo = ["sudo", "-n"]
    beds = tmp_path / "beds"
    path = os.path.realpath(beds)
    image = beds / "ext4.img"
    image_bytes = b"\x5a" * 1048576
    keep = beds / "btrfs" / "keep.txt"
    link_target = tmp_path / "existing"
    arg = tmp_path / "link" if case == "link-arg" else beds
    stderr = (
        f"testbeds.sh: {path} is not a bed directory: "
        "root must own it and no other user may write it\n"
    )
    expected_names: list[str] = []

    try:
        if case == "user-dir":
            beds.mkdir(mode=0o755)
            image.write_bytes(image_bytes)
            keep.parent.mkdir()
            keep.write_text("keep\n")
            expected_names = ["btrfs", "ext4.img"]
        elif case == "root-dir":
            source = tmp_path / "image"
            source.write_bytes(image_bytes)
            source.chmod(0o644)
            subprocess.run(
                [*sudo, "mkdir", "-m", "0755", beds],
                check=True,
                capture_output=True,
                timeout=HANG_S,
            )
            subprocess.run(
                [*sudo, "cp", "--preserve=mode", source, image],
                check=True,
                capture_output=True,
                timeout=HANG_S,
            )
            stderr = f"testbeds.sh: {path} holds files and no .testbeds ledger\n"
            expected_names = ["ext4.img"]
        elif case == "group-writable":
            subprocess.run(
                [*sudo, "mkdir", "-m", "0775", beds],
                check=True,
                capture_output=True,
                timeout=HANG_S,
            )
        else:
            link_target.write_text("keep\n")
            arg.symlink_to(link_target)
            stderr = f"testbeds.sh: {arg} is a symbolic link\n"

        up = subprocess.run(
            [*sudo, TESTBEDS, "up", arg, "--size", "512M"],
            check=False,
            capture_output=True,
            text=True,
            timeout=HANG_S,
        )
        down = subprocess.run(
            [*sudo, TESTBEDS, "down", arg],
            check=False,
            capture_output=True,
            text=True,
            timeout=HANG_S,
        )
        assert (
            up.returncode,
            down.returncode,
            up.stderr,
            down.stderr,
            _mounted_under(tmp_path),
        ) == (
            2,
            2,
            stderr,
            stderr,
            [],
        )
        if case == "link-arg":
            assert (os.readlink(arg), link_target.read_text()) == (
                str(link_target),
                "keep\n",
            )
        else:
            assert (_mounted_under(beds), sorted(os.listdir(beds))) == (
                [],
                expected_names,
            )
            if case in {"user-dir", "root-dir"}:
                assert image.read_bytes() == image_bytes
            if case == "user-dir":
                assert keep.read_text() == "keep\n"
    finally:
        subprocess.run(
            [*sudo, TESTBEDS, "down", arg],
            check=False,
            capture_output=True,
            timeout=HANG_S,
        )
        if case == "root-dir":
            subprocess.run(
                [*sudo, "rm", "-f", image],
                check=False,
                capture_output=True,
                timeout=HANG_S,
            )
        if case in {"root-dir", "group-writable"} and beds.is_dir():
            subprocess.run(
                [*sudo, "rmdir", beds], check=False, capture_output=True, timeout=HANG_S
            )


def test_beds_claimed_for_another_user_stay_up(tmp_path: Path) -> None:
    """Only the claimant can reuse or take down active beds."""
    _require_passwordless_sudo()
    beds = tmp_path / "beds"
    caller = ["sudo", "-n", str(TESTBEDS)]
    claimant = ["sudo", "-n", "env", "SUDO_USER=root", str(TESTBEDS)]
    refusal = f"testbeds.sh: the beds under {os.path.realpath(beds)} belong to root\n"
    ledger = beds / ".testbeds"

    try:
        subprocess.run(
            [*claimant, "up", beds, "--size", "512M"],
            check=True,
            capture_output=True,
            timeout=HANG_S,
        )
        up = subprocess.run(
            [*caller, "up", beds, "--size", "512M"],
            check=False,
            capture_output=True,
            text=True,
            timeout=HANG_S,
        )
        down = subprocess.run(
            [*caller, "down", beds],
            check=False,
            capture_output=True,
            text=True,
            timeout=HANG_S,
        )
        claim = ledger.read_text() if ledger.is_file() else None
        assert (
            up.returncode,
            down.returncode,
            up.stderr,
            down.stderr,
            _mounted_under(beds),
            claim,
        ) == (
            2,
            2,
            refusal,
            refusal,
            ["ext4", "tmpfs", "xfs"],
            "root\n",
        )
        root_down = subprocess.run(
            [*claimant, "down", beds],
            check=False,
            capture_output=True,
            text=True,
            timeout=HANG_S,
        )
        assert (root_down.returncode, _mounted_under(beds), os.listdir(beds)) == (
            0,
            [],
            [],
        ), root_down.stderr
    finally:
        subprocess.run(
            [*claimant, "down", beds], check=False, capture_output=True, timeout=HANG_S
        )
