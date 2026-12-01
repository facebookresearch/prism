# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# Asks slurmctld whether it would accept a job with the sbatch options in "$@",
# without submitting one, run by `sh -s`. It prints sbatch's exit status, then the
# first stderr line holding `error`, else the first line, and ends with rc 0, so
# `remote site` tells a rejected draft from a failed step.
set -eu

echo '@@prism@@ begin'
rc=0
err=$(sbatch --test-only "$@" --wrap=true 2>&1 >/dev/null </dev/null) || rc=$?
printf '%s\n' "$rc"
printf '%s\n' "$err" | LC_ALL=C awk '
  /error/ { print; found = 1; exit }
  NR == 1 { first = $0 }
  END { if (!found) print first }'
echo '@@prism@@ end 0'
