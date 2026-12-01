#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Bring the local test beds up or down under DIR: loop-backed ext4 and xfs, a 1 GiB
# tmpfs, and a btrfs directory when DIR sits on btrfs. The loop devices use direct IO,
# so O_DIRECT IO on the ext4 and xfs beds bypasses the host page cache.
#
# Usage: sudo tools/testbeds.sh up DIR [--size SIZE]
#        sudo tools/testbeds.sh down DIR
#
# `up` makes DIR when it is absent and claims it for the user who runs it, writing
# that user's name to DIR/.testbeds before it makes any bed. It leaves an existing
# claim as it is. It accepts an existing DIR only when root owns it, no other user
# can write it, and it is empty or claimed for the same user. An empty
# DIR/.testbeds claims nothing, so a DIR that holds only that file counts as empty.
# `up` is idempotent and prints one JSON object mapping each bed's type to its
# absolute path. `down` acts only on a DIR claimed for the same user. It exits 0
# on a missing DIR or on one that holds no claim and that `up` would accept. It
# removes the images, mountpoints, and btrfs directory that `up` created. It removes
# DIR/.testbeds last, only once nothing else is left in DIR. If an entry remains,
# `down` exits 1 and keeps the claim. A `down` that stops on a failed command or
# leaves an entry can run again. When a process holds a bed, `down`
# names the holders on stderr by `fuser -vm`, unmounts the bed lazily, so it goes
# once released, detaches its loop device, which then clears itself once released,
# still removes the rest, and exits 1.
# When root can reach DIR, any other DIR, a DIR on a FUSE filesystem, or a DIR
# argument that is a symbolic link makes both exit 2 before they change anything
# in DIR. Both also exit 2 on a usage error or when not run as root, and
# `up` exits 1 when the kernel refuses direct IO on a loop device.
set -euo pipefail

usage() {
    echo "usage: testbeds.sh up DIR [--size SIZE] | testbeds.sh down DIR" >&2
    exit 2
}

refuse() {
    printf 'testbeds.sh: %s\n' "$1" >&2
    exit 2
}

# Leaves the global claimant set to the user DIR/.testbeds names, or to "" when
# DIR holds no claim.
enter_bed_dir() {
    local dir=$1 fs_type owner_mode owner mode
    [[ -d $dir ]] || refuse "$dir is not a directory"
    # Every later command names files relative to the directory judged here, so a
    # path that changes after the check cannot send them elsewhere.
    cd -P "$dir"
    # Any user can run a FUSE daemon that serves every entry and reports each
    # file's owner and mode, so the checks below cannot trust them on FUSE.
    # struct fuse_kstatfs in <linux/fuse.h> has no type field, so the daemon
    # cannot set the type statfs(2) reports.
    fs_type=$(stat -f -c %T .)
    [[ $fs_type != fuseblk ]] || refuse "$dir is on a FUSE filesystem"
    owner_mode=$(stat -c '%u %a' .)
    read -r owner mode <<< "$owner_mode"
    ((owner == 0 && (8#$mode & 8#022) == 0)) ||
        refuse "$dir is not a bed directory: root must own it and no other user may write it"
    # Only root can add entries here, so an existing claim can be trusted.
    # An empty ledger left by a first claim that failed or stopped before its
    # write claims nothing.
    claimant=""
    if [[ ! -L .testbeds && -f .testbeds && -s .testbeds ]]; then
        IFS= read -r claimant < .testbeds || true
        [[ $claimant == "${SUDO_USER:-root}" ]] ||
            refuse "the beds under $dir belong to $claimant"
    else
        local entry
        entry=$(find . -mindepth 1 -maxdepth 1 ! \( -name .testbeds -type f -empty \) -print -quit)
        [[ -z $entry ]] || refuse "$dir holds files and no .testbeds ledger"
    fi
}

up() {
    local dir=$1 size=16G
    shift
    if [[ ${1:-} == --size ]]; then
        (($# == 2)) || usage
        size=$2
        shift 2
    fi
    (($# == 0)) || usage
    if [[ ! -e $dir && ! -L $dir ]]; then
        mkdir -p -- "${dir%/*}/"
        mkdir -m 0755 "$dir"
    fi
    enter_bed_dir "$dir"
    # A rerun leaves the claim as it is, so a failed write cannot empty it.
    [[ -n $claimant ]] || printf '%s\n' "${SUDO_USER:-root}" > .testbeds
    local fs img dev
    for fs in ext4 xfs; do
        img=$fs.img
        if [[ ! -s $img ]]; then
            touch "$img"
            # btrfs sends O_DIRECT writes to a checksummed file through its page cache
            # (inferred: data.write direct ran at 1.25 GB/s on a CoW image and 3.8 GB/s
            # on a NOCOW one, Linux 6.16, measured 2026-10-19). chattr(1) +C on an
            # empty file turns off copy-on-write and data checksums.
            if [[ $(stat -f -c %T .) == btrfs ]]; then
                chattr +C "$img"
            fi
            truncate -s "$size" "$img"
        fi
        dev=$(losetup -j "$img" | head -n 1 | cut -d: -f1)
        [[ -n $dev ]] || dev=$(losetup --find --show "$img")
        if ! losetup --direct-io=on "$dev"; then
            echo "testbeds.sh: the kernel refused direct IO on $dev for $dir/$img" >&2
            exit 1
        fi
        # Format only when the device holds no filesystem of this type, so a rerun
        # after a crash between truncate and mkfs still converges.
        if [[ $(blkid -p -s TYPE -o value "$dev" || true) != "$fs" ]]; then
            if [[ $fs == ext4 ]]; then
                mkfs.ext4 -q -b 4096 "$dev"
            else
                mkfs.xfs -q "$dev"
            fi
        fi
        mkdir -p "$fs"
        mountpoint -q "$fs" || mount "$dev" "$fs"
    done
    mkdir -p tmpfs
    mountpoint -q tmpfs || mount -t tmpfs -o size=1g tmpfs tmpfs
    local beds=(ext4 xfs tmpfs)
    if [[ $(stat -f -c %T .) == btrfs ]]; then
        mkdir -p btrfs
        beds+=(btrfs)
    fi
    local json="" bed
    for bed in "${beds[@]}"; do
        chown "${SUDO_USER:-root}:" "$bed"
        json+="${json:+, }\"$bed\": \"$dir/$bed\""
    done
    echo "{$json}"
}

down() {
    local dir=$1 fs dev devices fs_type held=0
    [[ -e $dir || -L $dir ]] || return 0
    enter_bed_dir "$dir"
    [[ -n $claimant ]] || return 0
    for fs in ext4 xfs tmpfs; do
        if mountpoint -q "$fs" && ! umount "$fs"; then
            fuser -vm "$fs" >&2 || true
            umount -l "$fs"
            held=1
        fi
    done
    for fs in ext4 xfs; do
        devices=$(losetup -j "$fs.img" | cut -d: -f1)
        for dev in $devices; do
            losetup -d "$dev"
        done
        rm -f "$fs.img"
    done
    # rmdir refuses a non-empty directory, so files written under an unmounted
    # mountpoint survive.
    for fs in ext4 xfs tmpfs; do
        if [[ -d $fs ]]; then
            rmdir "$fs"
        fi
    done
    # up creates DIR/btrfs only when DIR is on btrfs, so any other btrfs directory is
    # not a bed.
    if [[ -d btrfs ]]; then
        fs_type=$(stat -f -c %T .)
        if [[ $fs_type == btrfs ]]; then
            rm -rf --one-file-system btrfs
        fi
    fi
    # Remove the claim last and only when DIR is otherwise empty, so the next
    # down can retry a removal that a failed lookup skipped.
    local entry
    entry=$(find . -mindepth 1 -maxdepth 1 ! -name .testbeds -print -quit)
    if [[ -n $entry ]]; then
        printf 'testbeds.sh: %s/%s is still there, so %s stays claimed\n' \
            "$dir" "${entry#./}" "$dir" >&2
        exit 1
    fi
    rm -f .testbeds
    ((held == 0)) || exit 1
}

(($# >= 2)) || usage
if ((EUID != 0)); then
    echo "testbeds.sh: must run as root" >&2
    exit 2
fi
cmd=$1
arg=$2
while [[ $arg == */ && $arg != / ]]; do
    arg=${arg%/}
done
[[ ! -L $arg ]] || refuse "$2 is a symbolic link"
dir=$(realpath -m "$2")
shift 2
# DIR is printed inside JSON strings, so refuse characters that would need escaping.
[[ $dir != *[\"\\]* ]] || usage
case $cmd in
up) up "$dir" "$@" ;;
down)
    (($# == 0)) || usage
    down "$dir"
    ;;
*) usage ;;
esac
