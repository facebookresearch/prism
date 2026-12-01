#!/usr/bin/env bash
#PRISM_LOCAL --time=60
set -euo pipefail
M=/out/jobs/475554858914
A="$M/attempts/${PRISM_ATTEMPT:-0}"
mkdir -p "$A"
echo "${PRISM_HANDLE:-unset}" > "$A/started.tmp" && mv "$A/started.tmp" "$A/started"
trap 'echo $? > "$A/exit_code.tmp" && mv "$A/exit_code.tmp" "$A/exit_code"' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
export PRISM_STAGE_DIR="${PRISM_STAGE_DIR-/tmp}"
prism launch --ranks 16 -- prism run selftest.sleep --job /out/jobs/475554858914/job.json --out /out/records
