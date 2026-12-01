# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# The Slurm fragment of docs/remote.md#scheduler-adapters, which campaign code prepends
# to a step script. It only defines functions, and every user value is a positional arg.
set -eu

prism_preflight() { sbatch --test-only "$1/launch.sh"; }

# A subshell, so the cd, the unset, and the export do not touch the calling script.
# sbatch is the last command, so the function's status is sbatch's (rule 2 of
# docs/remote.md#scheduler-adapters). Options on the command line win over the
# SBATCH_* environment and #SBATCH lines, and SBATCH_ARRAY_INX would make the job
# an array (sbatch(1), INPUT ENVIRONMENT VARIABLES). --export=ALL hands the job
# sbatch's environment, PRISM_ATTEMPT included. A variable list in --export makes
# slurmd load the user's login environment with su - before the batch step starts
# (inferred). So do SBATCH_GET_USER_ENV, which sbatch reads as
# --get-user-env (sbatch(1), recalled), and SLURM_GET_USER_ENV, the request itself,
# which --export=ALL would copy from this shell into the job (recalled).
prism_submit() (
  unset SBATCH_ARRAY_INX SBATCH_GET_USER_ENV SLURM_GET_USER_ENV
  export PRISM_ATTEMPT="$2"
  cd "$1" && sbatch --parsable --no-requeue --export=ALL \
    --job-name="prism-$3" --dependency=singleton --comment="prism:$4" \
    --nodes="$5" --time="$6" --output="$1/attempts/$2/log" launch.sh
)

# Read only. -t all keeps finished jobs listed for MinJobAge, which default
# squeue drops (squeue(1), --states). -u takes the effective uid, the owner
# workdir.sh checks, since a login shell or site setup can set $USER to
# another name. The qualifier adds -M only when set.
prism_queue() { squeue -h -t all -u "$(id -u)" -n "prism-$1" ${2:+-M "$2"} -o '%i %T %k'; }

prism_cancel() { q=$1; shift; scancel ${q:+-M "$q"} "$@"; }
