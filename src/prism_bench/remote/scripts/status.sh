# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# Reads one poll of a campaign for `reconcile`, read only, after the workdir,
# scheduler, markers, and owner fragments prepended to it, run by `sh -s`
# (docs/remote.md#states). $1 is the campaign's identity, as owner.sh reads it,
# empty for a rebuild, which checks the uploaded copy against the owner line
# itself, $2 the workdir W, $3 the campaign dir R, $4 the campaign name, $5 the
# cluster qualifier or empty, $6 the bundle digest or empty, and $7 is 1 to also
# print the uploaded campaign.json and plan, or `unread <path>` for a failed
# stat or read. Each poll merges the copy and a rebuild writes the plan. The
# `owner` line holds the owner file's line, for the bundle it pins and for a
# rebuild's check. An unreadable owner file ends the poll through prism_unread.
set -eu

# Prints `stale <job_id> <n> <record>` for each attempt dir under the campaign
# dir $1 with an exit_code and a log.tail, or a `started` marker or a log and
# no exit_code, that has no log.tail, or whose log.tail.stamp does not hold
# the bytes the log holds now, or whose log or tail cannot be statted, or
# whose tail is not empty and cannot be read, so the next fetch writes the
# tail again (fetch.sh). Else it prints
# `tailed <job_id> <n> <record> <stamp>`. Record is
# the file name of the record that the first line of log.tail other than its
# count line names, the line fetch.sh puts there, and `-` when that line holds
# more than 4096 bytes, or the attempt's records dir does not hold the record,
# or holds it as a link or a dir, which fetch never brings. A record whose stat
# fails is named, so fetch warns that it
# cannot read it. The stamp ends with the `cksum` of the tail it
# describes, so the laptop knows that its log.tail is incomplete when that
# differs from the cksum of its own copy, as for a tail the log outgrew, that
# a failed read kept, or that a fetch from another machine wrote again, and
# that a record the cluster holds is still to fetch
# (docs/remote.md#next-action). One listing per jobs root gives the log names
# and `wc -c` reads them in batches, so queued attempts add no forks.
stale_tails() (
  root=$1
  if ! cd "$1" 2>/dev/null; then
    if prism_absent "$1"; then exit 0; fi
    cd "$1" 2>/dev/null || prism_unread "$1"
  fi
  LC_ALL=C
  export LC_ALL
  saved_ifs=$IFS
  stamps=$(
    for d in jobs canary/jobs; do
      if ! paths=$(prism_attempt_paths "$root/$d" -o -name log -o -name log.tail); then
        printf '%s\n' "$paths"
        continue
      fi
      attempts=$(printf '%s\n' "$paths" | attempt_rows exit_code started log log.tail) || exit 1
      set -f
      IFS='
'
      # shellcheck disable=SC2086 # Split the listing at newlines.
      for row in $attempts; do
        IFS=$saved_ifs
        # shellcheck disable=SC2086 # Each row has one allowlisted path and four flags.
        set -- $row
        a=$d/$1 exited=$2 started=$3 log=$4 tail=$5
        if [ "$log" = 1 ] && ! { [ -f "$a/log" ] || [ -f "$a/log" ]; }; then log=2; fi
        if [ "$tail" = 1 ] && ! { [ -f "$a/log.tail" ] || [ -f "$a/log.tail" ]; }; then tail=2; fi
        if [ "$log" -ne 2 ] && [ "$tail" -ne 2 ]; then
          if [ "$exited" = 1 ]; then
            [ "$tail" = 1 ] || continue
          else
            [ "$started" = 1 ] || [ "$log" = 1 ] || continue
          fi
        fi
        was='' h='' r=-
        { read -r was <"$a/log.tail.stamp"; } 2>/dev/null || :
        if [ "$tail" = 1 ]; then
          {
            read -r h && case $h in ("ranks_started "*) h=''; read -r h || : ;; esac
          } 2>/dev/null <"$a/log.tail" || {
            h=
            if [ -s "$a/log.tail" ] || [ ! -f "$a/log.tail" ]; then was=; fi
          }
        fi
        # A line over 4096 bytes, Linux's PATH_MAX, is no record path, and the
        # matches below take time that grows with the square of a line's length.
        [ "${#h}" -le 4096 ] || h=
        n=${h##*/} dir=${h%/*}
        case ${dir##*/}/$n in
          (records/*[!A-Za-z0-9._-]*) ;;
          (records/?*.json)
            f=${a%%jobs/*}records/$n
            if [ ! -h "$f" ] && [ ! -d "$f" ] && ! prism_absent "$f"; then r=$n; fi
            ;;
        esac
        if [ "$tail" != 1 ] || [ "$log" = 2 ]; then was=; fi
        if [ "$log" = 1 ]; then printf 'log %s\n' "$a/log"; fi
        printf 'stamp %s %s %s\n' "$a" "$r" "$was"
      done
      set +f
      IFS=$saved_ifs
    done
  ) || prism_unread "$1"
  [ -n "$stamps" ] || exit 0
  {
    printf '%s\n' "$stamps" | sed -n 's/^log //p' | xargs wc -c 2>/dev/null | sed 's/^ */size /' || :
    printf '%s\n' "$stamps"
  } | awk '
    $1 == "unread" { print; next }
    $1 == "size" { if (index($3, "/")) size[$3] = $2; next }
    $1 == "log" { listed[$2] = 1; next }
    $1 == "stamp" {
      a = $2
      c = split(a, p, "/")
      f = a "/log"
      s = f in size ? size[f] : (f in listed ? "" : "-")
      if (NF != 6 || $4 != s) print "stale " p[c - 2] " " p[c] " " $3
      else print "tailed " p[c - 2] " " p[c] " " $3 " " $4 " " $5 " " $6
    }
  '
)

# Prints the start time of process $1 in clock ticks, field 22 of
# /proc/<pid>/stat (proc(5)), when it runs and is no zombie (Z) or dying process
# (X), as local.sh reads it, else nothing. Fields count from the last ") ",
# because the command name may hold spaces.
running_since() (
  read -r s 2>/dev/null <"/proc/$1/stat" || exit 0
  # shellcheck disable=SC2086 # the fields after the name are numbers and a letter
  set -- ${s##*) }
  case $1 in Z | X) exit 0 ;; esac
  shift 19 && printf '%s\n' "$1"
)

# Prints `live <job_id> <n>` for each attempt dir under the campaign dir $1 that
# has no `handle`, `refused`, or `exit_code` and whose `submitting` marker names
# this login node and the pid and start time of a process that runs here: the
# submit step that claimed the attempt and still waits for its scheduler call,
# or one whose call answers after this read, maybe after the queue read that
# follows. A step on another login node, one that is gone, and a marker without
# a start time, as on a login node without /proc, print nothing, and so does a
# pid that another process took since. It reads the node's name only for such
# an attempt. A claim that still cannot be read on a second try prints unread
# unless it is absent. Which markers an attempt dir has comes from the listing,
# so no marker is statted and a failed stat cannot read as an absent one.
live_claims() (
  me=
  LC_ALL=C
  export LC_ALL
  saved_ifs=$IFS
  for d in "$1/jobs" "$1/canary/jobs"; do
    if ! paths=$(prism_attempt_paths "$d"); then
      printf '%s\n' "$paths"
      continue
    fi
    if ! attempts=$(printf '%s\n' "$paths" | attempt_rows submitting handle refused exit_code); then
      printf 'unread %s\n' "$d"
      continue
    fi
    set -f
    IFS='
'
    # shellcheck disable=SC2086 # Split the listing at newlines.
    for row in $attempts; do
      IFS=$saved_ifs
      # shellcheck disable=SC2086 # Each row has one allowlisted path and four flags.
      set -- $row
      submitting=$2 answers=$3$4$5
      [ "$submitting" = 1 ] || continue
      [ "$answers" = 000 ] || continue
      a=$d/$1 s=$d/$1/submitting
      h='' p='' t=''
      if ! { [ -f "$s" ] && read -r h p t <"$s"; } 2>/dev/null; then
        if prism_absent "$s"; then continue; fi
        if ! { [ -f "$s" ] && read -r h p t <"$s"; } 2>/dev/null; then
          printf 'unread %s\n' "$s"
          continue
        fi
      fi
      case $p in '' | 0 | *[!0-9]*) continue ;; esac
      case $t in '' | *[!0-9]*) continue ;; esac
      [ -n "$me" ] || me=$(uname -n)
      if [ "$h" = "$me" ] && [ "$(running_since "$p")" = "$t" ]; then
        j=${a%/attempts/*}
        echo "live ${j##*/} ${a##*/}"
      fi
    done
    set +f
    IFS=$saved_ifs
  done
)

# shellcheck disable=SC2154 # workdir.sh assigns v in prism_line.
main() {
  OWNER=$1
  shift
  W=$1 R=$2 D=$5
  echo '@@prism@@ begin'
  prism_owned "$R" "$OWNER"
  now=$(date +%s)
  # Before the queue, so a submit step whose scheduler call answers during this
  # poll still reads as running, and the queue read may predate its run.
  live=$(live_claims "$R")
  # Captured before any queue line prints, so an outage ends the step instead of
  # reading as an empty queue that starts the lost clock (rule 3 of
  # docs/remote.md#scheduler-adapters).
  out=$(prism_queue "$3" "$4")
  echo "now $now"
  if prism_line "$R/owner"; then
    [ -n "$v" ] || prism_unread "$R/owner"
    printf 'owner %s\n' "$v"
  fi
  if [ -n "$out" ]; then printf '%s\n' "$out" | LC_ALL=C sed 's/^/queue /'; fi
  if [ -n "$D" ]; then
    if prism_grep "\"digest\": \"$D\"" "$W/prism/$D/READY"; then
      echo 'ready 1'
    else
      [ "$?" -eq 1 ] || prism_unread "$W/prism/$D/READY"
      echo 'ready 0'
    fi
  fi
  if [ "$6" = 1 ]; then
    if prism_stat -f "$R/campaign.json"; then
      if campaign=$(cat "$R/campaign.json"); then
        printf 'campaign %s\n' "$campaign"
      else
        printf 'unread %s\n' "$R/campaign.json"
      fi
      # Rebuild reports a missing plan line itself. Polls ignore the plan.
      if [ -f "$R/plan.yaml" ] && plan=$(base64 <"$R/plan.yaml"); then
        printf 'plan %s\n' "$(printf '%s' "$plan" | LC_ALL=C tr -d '\n')"
      fi
    elif [ "$?" -eq 2 ]; then
      printf 'unread %s\n' "$R/campaign.json"
    fi
  fi
  # After the queue, so a job that left the queue in between has its exit_code.
  markers "$R"
  stale_tails "$R"
  if [ -n "$live" ]; then printf '%s\n' "$live"; fi
  echo '@@prism@@ end 0'
}

main "$@" </dev/null
