#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Download pinned hyperfine and fio releases into a user directory, check each
# sha256, and build fio there, without a package manager or root.
#
# Usage: tools/xcheck/fetch_tools.sh DIR [--offline SRCDIR] [--only hyperfine|fio]
#
# The tools land in DIR/bin, which `kit.py --tools-dir DIR` searches before PATH, and
# DIR/tools.json lists the sha256 of each one, so a cross-check document marks it
# `pinned`. hyperfine is a static binary for x86_64 or aarch64, and fio is built from
# source with the host's make and gcc or clang, or $CC, as fio's configure picks.
# `--offline` takes the release files from SRCDIR instead of the network, for a host
# that has none. Prints the path of each tool it installed. Exits 2 on a usage
# error, 3 when a command it needs, a hyperfine build for this machine, or a release
# file in SRCDIR is missing, and 1 when a release file's sha256 differs from its pin,
# after deleting the file. Any other failure, such as a download or the fio build,
# exits with the status of the command that failed.
set -euo pipefail

HYPERFINE_VERSION=2.0.0
declare -A HYPERFINE_SHA256=(
    [x86_64]=38e59087bd65520930a13cf513d8a493b7043741e8ad62349a8a9929eb61bc5c
    [aarch64]=f0591c2cb8f66f2d2624d23979cf96dc99a67cb935f9925c82b9a4e3ffe5b2e1
)
FIO_VERSION=3.43
FIO_URL=https://brick.kernel.dk/snaps/fio-$FIO_VERSION.tar.gz
FIO_SHA256=6f57893c7a73d9ed72e9e2b6e15f136a99c137bd6a7645fdeeb4a40b3e9da78d

usage() {
    echo "usage: fetch_tools.sh DIR [--offline SRCDIR] [--only hyperfine|fio]" >&2
    exit 2
}

need() {
    if ! command -v "$2" >/dev/null; then
        echo "fetch_tools.sh: $1 needs $2, which is not on PATH" >&2
        exit 3
    fi
}

# fetch URL SHA256: put the release file at DIR/dl/<its name> and check its sha256.
fetch() {
    local name=${1##*/} got
    if [[ -n $offline ]]; then
        if [[ ! -f $offline/$name ]]; then
            echo "fetch_tools.sh: $offline has no $name" >&2
            exit 3
        fi
        cp "$offline/$name" "$dir/dl/$name"
    else
        curl -fsSL -o "$dir/dl/$name" "$1"
    fi
    got=$(sha256sum "$dir/dl/$name" | cut -d' ' -f1)
    if [[ $got != "$2" ]]; then
        rm -f "$dir/dl/$name"
        echo "fetch_tools.sh: sha256 of $name is $got, expected $2" >&2
        exit 1
    fi
}

(($# >= 1)) || usage
dir=$1
shift
offline=
tools=(hyperfine fio)
while (($#)); do
    case $1 in
    --offline)
        (($# >= 2)) || usage
        offline=$2
        shift 2
        ;;
    --only)
        if (($# < 2)) || [[ $2 != hyperfine && $2 != fio ]]; then
            usage
        fi
        tools=("$2")
        shift 2
        ;;
    *) usage ;;
    esac
done

for tool in "${tools[@]}"; do
    need "$tool" tar
    need "$tool" sha256sum
    [[ -n $offline ]] || need "$tool" curl
    if [[ $tool == fio ]]; then
        if [[ -z ${CC:-} ]] && ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
            echo "fetch_tools.sh: fio needs gcc or clang on PATH, or CC set" >&2
            exit 3
        fi
        need fio make
    else
        arch=$(uname -m)
        if [[ ! -v HYPERFINE_SHA256[$arch] ]]; then
            echo "fetch_tools.sh: no pinned hyperfine build for $arch; pass --only fio" >&2
            exit 3
        fi
    fi
done

mkdir -p "$dir/bin" "$dir/dl" "$dir/build"
dir=$(cd "$dir" && pwd)
for tool in "${tools[@]}"; do
    if [[ $tool == hyperfine ]]; then
        release=hyperfine-v$HYPERFINE_VERSION-$arch-unknown-linux-musl
        fetch "https://github.com/sharkdp/hyperfine/releases/download/v$HYPERFINE_VERSION/$release.tar.gz" \
            "${HYPERFINE_SHA256[$arch]}"
        tar -xzf "$dir/dl/$release.tar.gz" -C "$dir/build"
        cp "$dir/build/$release/hyperfine" "$dir/bin/hyperfine"
    else
        fetch "$FIO_URL" "$FIO_SHA256"
        tar -xzf "$dir/dl/fio-$FIO_VERSION.tar.gz" -C "$dir/build"
        (
            cd "$dir/build/fio-$FIO_VERSION"
            ./configure --prefix="$dir" --disable-native
            make -j"$(nproc)"
            make install
        ) >&2
    fi
    sha256sum "$dir/bin/$tool" | cut -d' ' -f1 >"$dir/dl/$tool.sha256"
    echo "$dir/bin/$tool"
done

# tools.json lists the sha256 each tool had when this script installed it, so a run
# with --only keeps the other tool listed, and a binary replaced since then no longer
# matches and reads `host`.
{
    sep=
    printf '['
    for tool in hyperfine fio; do
        if [[ -f $dir/dl/$tool.sha256 ]]; then
            printf '%s{"name": "%s", "sha256": "%s"}' "$sep" "$tool" "$(<"$dir/dl/$tool.sha256")"
            sep=", "
        fi
    done
    printf ']\n'
} >"$dir/tools.json"
