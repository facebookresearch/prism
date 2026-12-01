#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Make a Python venv at DIR with the open agent harness mini-swe-agent 2.4.6, the five
# libraries its replay path imports, and their dependencies, from the pinned wheels of
# harness-requirements.txt with sha256 checks. A platform with no matching wheel
# fails the install, because pip builds nothing from source.
#
# Usage: tools/fidelity/setup_harness.sh DIR [--wheelhouse WH] [--not-on PATH]...
#
# `--wheelhouse WH` installs from the wheels in WH and reaches no index, for a node
# without network. Fill WH on a host with the same Python and platform with
#   pip download --no-deps --only-binary=:all: \
#       -r tools/fidelity/harness-requirements.txt -d WH
# Each `--not-on PATH` refuses a DIR on the mount that holds PATH, so the harness's own
# imports and files stay off the filesystem under test. The script writes nothing
# outside DIR and prints the harness's version last. It exits 2 on a usage error or a
# refused DIR and 1 when the venv's python does not import mini-swe-agent 2.4.6.
set -euo pipefail

usage() {
    echo "usage: setup_harness.sh DIR [--wheelhouse WH] [--not-on PATH]..." >&2
    exit 2
}

# The mount of the nearest existing path at or above $1, as `TARGET FSTYPE`.
mount_of() {
    local p=$1
    while [[ ! -e $p ]]; do p=$(dirname "$p"); done
    findmnt -n -r -o TARGET,FSTYPE --target "$p"
}

(($# >= 1)) || usage
dir=$1
shift
index=()
not_on=()
while (($#)); do
    (($# >= 2)) || usage
    case $1 in
    --wheelhouse) index=(--no-index --find-links "$2") ;;
    --not-on) not_on+=("$2") ;;
    *) usage ;;
    esac
    shift 2
done

dir_mount=$(mount_of "$dir")
for path in "${not_on[@]}"; do
    if [[ $(mount_of "$path") == "$dir_mount" ]]; then
        read -r target fstype <<<"$dir_mount"
        echo "setup_harness.sh: $dir is on the target filesystem ($fstype $target);" \
            "put the harness on node-local storage" >&2
        exit 2
    fi
done

python3 -m venv "$dir"
# No cache and no version check, so pip writes nothing outside DIR.
"$dir/bin/python" -m pip install --no-cache-dir --disable-pip-version-check \
    --no-deps --require-hashes --only-binary=:all: "${index[@]}" \
    -r "$(dirname "$0")/harness-requirements.txt"

config=$(mktemp -d)
trap 'rm -rf "$config"' EXIT
if ! version=$(MSWEA_SILENT_STARTUP=1 MSWEA_GLOBAL_CONFIG_DIR=$config "$dir/bin/python" -I -c \
    'import minisweagent, minisweagent.agents.default, minisweagent.environments.local, minisweagent.models.test_models; print(minisweagent.__version__)' \
    2>&1) || [[ $version != 2.4.6 ]]; then
    echo "setup_harness.sh: $dir/bin/python does not import mini-swe-agent 2.4.6: $version" >&2
    exit 1
fi
echo "$version"
