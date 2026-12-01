# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# Prints, for each path in "$@", the `FSTYPE SOURCE` of the mount holding it on the
# login node, or `- -` when findmnt cannot resolve it, run by `sh -s`. findmnt
# 2.37.4 prints nothing and exits 1 for a missing path. A login node without
# findmnt prints `? findmnt` for each path, so a missing tool never reads as a
# path the login node cannot see.
set -eu

echo '@@prism@@ begin'
for p in "$@"; do
  if ! command -v findmnt >/dev/null 2>&1; then
    echo '? findmnt'
    continue
  fi
  line=$(findmnt -rno FSTYPE,SOURCE --target "$p" </dev/null 2>/dev/null) || line=
  printf '%s\n' "${line:-- -}" | sed -n 1p
done
echo '@@prism@@ end 0'
