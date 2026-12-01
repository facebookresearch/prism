# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# Cancels the runs of a campaign the laptop names, after the workdir, scheduler,
# and owner fragments prepended to it, run by `sh -s`
# (docs/remote.md#cancel-and-resume). $1 is the campaign's identity, as owner.sh
# reads it, $2 the campaign dir R, $3 the campaign name, $4 the cluster
# qualifier or empty, then `<attempt dir> <job_id> <handle or empty>` triples up
# to `--`, one per job at the newest attempt that the laptop's poll just before
# this step read, then `<job dir> <job_id> <handle>` triples up to a second
# `--`, one per live run of a job other than its newest attempt's that the poll
# found. For a triple of the first set, the step acts on a newer attempt dir of
# the job when one exists. A job's handle is the one the laptop sends for the
# attempt it named, else the first field of the attempt's `handle` marker, else
# its `started` marker. A regular exit_code, even one that appears during the
# absence check, skips the attempt: no marker, no handle, no line. Each other
# attempt gets a cancel marker before any handle is cancelled, and the step
# prints `cancelled <job_id> <attempt>
# <handle>` for it when it has a handle, else `unconfirmed <job_id>`. Only a
# handle that the queue lists under the campaign's name, tagged with the job id
# and no nonce or the campaign's, goes to prism_cancel, so a finished run, or a
# run of another job that reuses the id, is never signalled. For each run of the
# second set that the queue lists so, the step writes a cancel marker in the
# attempt dir whose `handle` or `started` marker names the run, unless that
# attempt wrote its exit_code, and prints `stopped <job_id> <attempt or ->
# <handle>`, and it skips every other run of that set.
set -eu

# True when the queue lines in $QUEUE list the handle $1 tagged with the job id $2.
owned_run() {
  printf '%s\n' "$QUEUE" | LC_ALL=C awk -v h="$1" -v a="prism:$2" -v b="prism:$2:$NONCE" \
    '$1 == h && ($3 == a || $3 == b) { found = 1 } END { exit !found }'
}

# Set paths to the listing of $1, and IFS and set -f to split it only at
# newlines, in the subshell function that calls it.
list_attempts() {
  prism_reach "$1"
  paths=$(prism_find "$1" ! -path . -prune ! -name '.*' -print) || prism_unread "$1"
  export LC_ALL=C
  set -f
  IFS='
'
}

# Print the newest attempt in $1, at least $2.
newest_attempt() (
  list_attempts "$1"
  n=$2
  # shellcheck disable=SC2086 # Split the listing at newlines.
  for path in $paths; do
    k=${path#./}
    case $k in '' | *[!0-9]*) continue ;; esac
    if [ "$k" -gt "$n" ]; then n=$k; fi
  done
  printf '%s\n' "$n"
)

# Print the attempt in $1 whose handle or started marker names $2, or -. An
# exit_code there that cannot be statted ends the step before main writes a
# marker.
# shellcheck disable=SC2154 # workdir.sh assigns v in prism_line.
attempt_for_handle() (
  list_attempts "$1"
  n=-
  # shellcheck disable=SC2086 # Split the listing at newlines.
  for path in $paths; do
    k=${path#./}
    case $k in '' | *[!0-9]*) continue ;; esac
    for m in handle started; do
      prism_line "$1/$k/$m" || continue
      if [ "${v%%;*}" = "$2" ]; then n=$k; fi
    done
  done
  if [ "$n" != - ]; then
    f=$1/$n/exit_code
    if prism_stat -f "$f"; then :
    elif [ "$?" -eq 2 ]; then prism_unread "$f"
    fi
  fi
  printf '%s\n' "$n"
)

# shellcheck disable=SC2154 # workdir.sh assigns v when it reads a marker.
main() {
  OWNER=$1 R=$2 NAME=$3 q=$4 NONCE=${1%% *}
  shift 4
  [ "$NONCE" != - ] || NONCE=
  echo '@@prism@@ begin'
  prism_owned "$R" "$OWNER"
  # Read before any marker, so a queue outage ends the step and changes nothing.
  QUEUE=$(prism_queue "$NAME" "$q")
  # Resolve both sets before writing a marker, or a failed listing or
  # older attempt's unreadable marker can leave a partial cancel.
  attempts='' which=newest i=0
  nl='
'
  for arg; do
    field=$i i=$(((i + 1) % 3))
    case $which:$field in
      newest:0)
        if [ "$arg" = -- ]; then which=older; i=0; continue; fi
        d=${arg%/*} known=${arg##*/}
        ;;
      older:0) [ "$arg" != -- ] || break; d=$arg/attempts; continue ;;
      older:1) id=$arg; continue ;;
      older:2)
        if ! owned_run "$arg" "$id"; then attempts="$attempts$nl"; continue; fi
        ;;
      *) continue ;;
    esac
    # The lookup runs in a subshell. On a lost read, n holds the framed error
    # and end lines from prism_unread. Relay them before exiting 4, or name
    # the attempts dir here when the subshell printed nothing.
    n=$(
      if [ "$which" = newest ]; then
        newest_attempt "$d" "$known"
      else
        attempt_for_handle "$d" "$arg"
      fi
    ) || {
      [ -n "$n" ] || prism_unread "$d"
      printf '%s\n' "$n"
      exit 4
    }
    attempts="$attempts$n$nl"
  done
  # Each handle found goes to the end of "$@", past the `--`, so the loop stops there.
  while [ "$1" != -- ]; do
    A=$1 id=$2 h=$3
    shift 3
    n=${attempts%%"$nl"*}
    attempts=${attempts#*"$nl"}
    # An attempt created after the poll gets its handle from its own markers.
    if [ "$n" != "${A##*/}" ]; then h=; fi
    A=${A%/*}/$n
    if prism_stat -f "$A/exit_code"; then
      continue
    elif [ "$?" -eq 2 ]; then
      prism_unread "$A/exit_code"
    fi
    if [ -z "$h" ] && prism_line "$A/handle"; then h=$v; fi
    if [ -z "$h" ] && prism_line "$A/started"; then h=$v; fi
    h=${h%%;*}
    # The launch preamble writes `unset` to `started` when no scheduler set a
    # handle, so it names no run to cancel, as status reads it too.
    [ "$h" != unset ] || h=
    if [ -n "$h" ] && owned_run "$h" "$id"; then set -- "$@" "$h"; fi
    # A job whose attempt dirs vanished can still be queued (row 12), so the
    # marker recreates the dir and the next status reads it as attempt N.
    mkdir -p "$A"
    : >"$A/cancel"
    if [ -n "$h" ]; then echo "cancelled $id $n $h"; else echo "unconfirmed $id"; fi
  done
  shift
  while [ "$1" != -- ]; do
    J=$1 id=$2 h=$3
    shift 3
    n=${attempts%%"$nl"*}
    attempts=${attempts#*"$nl"}
    [ -n "$n" ] || continue
    set -- "$@" "$h"
    a=$J/attempts/$n
    if [ "$n" != - ]; then
      if prism_stat -f "$a/exit_code"; then :
      elif [ "$?" -eq 1 ]; then : >"$a/cancel"
      else prism_unread "$a/exit_code"
      fi
    fi
    echo "stopped $id $n $h"
  done
  shift
  if [ $# -gt 0 ]; then prism_cancel "$q" "$@"; fi
  echo '@@prism@@ end 0'
}

main "$@" </dev/null
