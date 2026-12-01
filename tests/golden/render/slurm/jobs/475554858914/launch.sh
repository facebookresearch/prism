#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=8
#SBATCH --time=01:00:00
#SBATCH --exclusive
set -euo pipefail
M=/out/jobs/475554858914
A="$M/attempts/${PRISM_ATTEMPT:-0}"
mkdir -p "$A"
echo "${SLURM_JOB_ID:-unset}" > "$A/started.tmp" && mv "$A/started.tmp" "$A/started"
trap 'echo $? > "$A/exit_code.tmp" && mv "$A/exit_code.tmp" "$A/exit_code"' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
export PRISM_STAGE_DIR="${PRISM_STAGE_DIR-/tmp}"
srun --ntasks=16 --ntasks-per-node=8 prism run selftest.sleep --job /out/jobs/475554858914/job.json --out /out/records
