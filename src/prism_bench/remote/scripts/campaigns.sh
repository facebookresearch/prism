# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# Lists the campaigns under the workdir $1 for a laptop that lost its campaign
# dir, read only, after the workdir and markers fragments, run by `sh -s`
# (docs/remote.md#cancel-and-resume). It prints the cluster clock, then per
# campaign its uploaded campaign.json and the attempt markers, in the lines
# status.sh prints, and `unread <path>` for dirs it cannot list or enter or
# files it cannot read. For an attempt with a nonzero exit_code whose log
# names a record that reads "status": "ok", it also prints `record <job_id>
# <n> <run_id> <json>`, the record on one line, so the laptop applies row 2 of
# the states table as status does after fetch. For each campaign dir
# whose owner file has no campaign.json beside it, a name a first submit
# claimed and has not staged, it prints `claimed <name> <owner line>`.
set -eu

# Prints the `record` line of the attempt dir $1 of the job $2 at attempt $3, and
# `unread <path>` when its log or record exists and a read of it fails, or the
# records dir cannot be listed or entered, so a job whose record this step could
# not read never counts as failed.
record() {
  if prism_stat -e "$1/log"; then :
  else
    [ "$?" -ne 2 ] || printf 'unread %s\n' "$1/log"
    return 0
  fi
  r=$({ LC_ALL=C grep -E '/records/[^/]*\.json$' "$1/log" 2>/dev/null || [ $? -eq 1 ] ||
    echo @unread; } | tail -n 1)
  if [ "$r" = @unread ]; then
    echo "unread $1/log"
    return 0
  fi
  r=${r##*/}
  f=${1%/jobs/*}/records/$r
  case $r in '' | *[!A-Za-z0-9._-]*) return 0 ;; esac
  opened "${f%/*}" || return 0
  if prism_stat -f "$f"; then :
  else
    [ "$?" -ne 2 ] || printf 'unread %s\n' "$f"
    return 0
  fi
  LC_ALL=C grep -q '"status": *"ok"' "$f" 2>/dev/null || {
    [ $? -eq 1 ] || echo "unread $f"
    return 0
  }
  # JSON strings hold no raw line break, so dropping them keeps the document.
  if json=$(LC_ALL=C tr -d '\n' <"$f"); then
    printf 'record %s %s %s %s\n' "$2" "$3" "${r%.json}" "$json"
  else
    printf 'unread %s\n' "$f"
  fi
}

main() (
  echo '@@prism@@ begin'
  echo "now $(date +%s)"
  root=$1/campaigns
  paths=
  if opened "$1" && opened "$root"; then
    if ! paths=$(prism_find "$root" ! -path . -prune ! -name '.*' \( -type d -o -type l \) -print); then
      printf 'unread %s\n' "$root"
      paths=
    fi
  fi
  export LC_ALL=C
  set -f
  saved_ifs=$IFS
  IFS='
'
  # shellcheck disable=SC2086 # Split the listing at newlines.
  for path in $paths; do
    set +f
    IFS=$saved_ifs
    d=$root/${path#./}
    opened "$d" || continue
    f=$d/campaign.json
    if prism_stat -f "$f"; then
      if campaign=$(cat "$f"); then
        printf 'campaign %s\n' "$campaign"
      else
        printf 'unread %s\n' "$f"
      fi
      markers "$d" 1
      continue
    elif [ "$?" -eq 2 ]; then
      printf 'unread %s\n' "$f"
      continue
    fi
    o=$d/owner
    if prism_stat -f "$o"; then
      if prism_stat -e "$f"; then
        continue
      elif [ "$?" -eq 2 ]; then
        printf 'unread %s\n' "$f"
        continue
      fi
      l=
      if { read -r l || [ -n "$l" ]; } 2>/dev/null <"$o"; then
        printf 'claimed %s %s\n' "${d##*/}" "$l"
      else
        printf 'unread %s\n' "$o"
      fi
    elif [ "$?" -eq 2 ]; then
      printf 'unread %s\n' "$o"
    fi
  done
  echo '@@prism@@ end 0'
)

main "$@" </dev/null
