# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# The local fragment of docs/remote.md#scheduler-adapters, which campaign code prepends
# to a step script. It defines functions, then ends the step on a host without what
# they need or with an unsafe spool, and every user value is a positional arg.
# Jobs of every campaign of this user run on this host one at a time in submit order,
# each under one detached supervisor, through the spool
# ${PRISM_LOCAL_SPOOL:-/tmp/prism-local-<uid>}, which must be a dir that only this
# user can write. Linux only: it reads /proc/<pid>/stat, /proc/<pid>/environ, and
# the boot id, and uses setsid and flock from util-linux.
set -eu

# Sets why and returns 0 if a type test sees the spool, or 1 if none do.
# Another user can create the predictable /tmp name first, as a link that
# chmod and every write would follow or as a dir of their own. A dir that group
# or others can write holds what they put there, such as queue entries or a
# .ticket. The owner and mode come from `ls -ldn` and `id -u`, not `test -O`, so
# a test can fake this user with an `id` first on PATH.
prism_local_spool_reason() {
  why=
  if [ -L "$1" ]; then
    why='is a link'
  elif [ -e "$1" ] && [ ! -d "$1" ]; then
    why='is not a dir'
  elif [ -d "$1" ]; then
    l=$(ls -ldn "$1" 2>/dev/null) || return 1
    m=${l%% *}
    u=$(printf '%s\n' "$l" | LC_ALL=C awk 'NR == 1 { print $3; exit }') || return 1
    me=$(id -u)
    if [ "$u" != "$me" ]; then
      why="is owned by uid $u, not by this user (uid $me)"
    else
      case $m in ?????w* | ????????w*) why='is writable by group or others' ;; esac
    fi
  else
    return 1
  fi
}

# Prints why the spool $1 is unsafe, or nothing. A spool created during the
# check still needs the owner and mode checks. A spool the step cannot stat
# prints `cannot read <spool>`.
prism_local_unsafe() {
  if ! prism_local_spool_reason "$1"; then
    if prism_absent "$1"; then return 0; fi
    if ! prism_local_spool_reason "$1"; then
      printf 'cannot read %s\n' "$1"
      return 0
    fi
  fi
  if [ -n "$why" ]; then
    printf 'the local spool %s %s; set PRISM_LOCAL_SPOOL to a new dir that only you can write\n' "$1" "$why"
  fi
}

prism_preflight() {
  bash -n "$1/launch.sh" || return
  grep -q '^#PRISM_LOCAL --time=[0-9][0-9]*$' "$1/launch.sh" || {
    rc=$?
    if [ "$rc" -eq 1 ]; then
      echo 'local jobs need limits.max_job_minutes' >&2
    else
      printf 'cannot check %s/launch.sh: grep exited %s\n' "$1" "$rc" >&2
    fi
    return "$rc"
  }
}

# submit.sh calls this on the left of `||`, where set -e is off, so every command
# is in one && chain that ends on printing the handle the supervisor wrote, and a
# supervisor that never started gives a nonzero status, no handle, and a line on
# stderr (rule 2 of docs/remote.md#scheduler-adapters). The handle names the
# supervisor as <pid>-<start tick>-<boot id>. The spool is checked again after
# the mkdir, before the chmod or any write, so a link or a dir that another user
# made after the check at load fails the submit. Each submit gets its own reply
# file from mktemp, and the handle must name the supervisor this call started, so
# concurrent submits never swap handles.
prism_submit() (
  d=$prism_local_spool
  (umask 077 && mkdir -p "$d") &&
    why=$(prism_local_unsafe "$d") &&
    { [ -z "$why" ] || {
      printf '%s\n' "$why" >&2
      false
    }; } &&
    chmod 700 "$d" &&
    prism_local_supervisor >"$d/.supervise.$$" &&
    if ! last_line=$(tail -n 1 "$d/.supervise.$$") || [ "$last_line" != "exit \"\$rc\"" ]; then
      echo 'the supervisor script is incomplete' >&2
      false
    fi &&
    mv "$d/.supervise.$$" "$d/supervise.sh" &&
    new=$(mktemp "$d/.new.XXXXXX") &&
    { setsid sh "$d/supervise.sh" "$1" "$2" "$3" "$4" "$new" </dev/null >/dev/null 2>&1 & } &&
    sup=$! &&
    i=0 &&
    while [ ! -s "$new" ] && [ "$i" -lt 100 ]; do
      sleep 0.1
      i=$((i + 1))
    done &&
    { [ -s "$new" ] || {
      echo 'the supervisor wrote no handle within 10 s' >&2
      false
    }; } &&
    read -r h <"$new" &&
    rm -f "$new" &&
    [ "${h%%-*}" = "$sup" ] &&
    printf '%s\n' "$h"
)

# Read only. An entry lists a run only if its pid, start tick, and boot id match
# a live supervisor. The entry of a supervisor killed by SIGKILL stays in the
# spool but no longer lists a run. A spool or campaign dir in it that this user
# cannot list or enter fails, as a scheduler outage does, so it never reads as an
# empty queue. An entry that this step cannot stat or read on a second try also
# fails the queue read. An absent dir or entry reads as no run.
prism_queue() (
  d=$prism_local_spool
  for s in "$d" "$d/$1"; do
    if [ -d "$s" ] && [ -r "$s" ] && [ -x "$s" ]; then continue; fi
    if prism_absent "$s"; then return 0; fi
    if [ -d "$s" ] && [ -r "$s" ] && [ -x "$s" ]; then continue; fi
    printf 'prism_queue: cannot read %s\n' "$s" >&2
    return 1
  done
  for e in "$d/$1"/*; do
    if ! { [ -f "$e" ] && read -r p t _ s j b <"$e"; } 2>/dev/null; then
      if prism_absent "$e"; then continue; fi
      if ! { [ -f "$e" ] && read -r p t _ s j b <"$e"; } 2>/dev/null; then
        printf 'prism_queue: cannot read %s\n' "$e" >&2
        return 1
      fi
    fi
    if prism_local_live "$p" "$t" "$b"; then
      printf '%s-%s-%s %s prism:%s\n' "$p" "$t" "$b" "$s" "$j"
    fi
  done
)

# Signal only a matching supervisor, skipping handles without a boot field.
# The supervisor leads its own process group, so the TERM reaches the job,
# its ranks, and the watchdog, which sends SIGKILL 30 s later.
prism_cancel() (
  shift
  for h; do
    p=${h%%-*}
    # kill -- -1 would signal every process of this user.
    case $p in '' | 1 | *[!0-9]*) continue ;; esac
    rest=${h#*-}
    case $rest in *-*) ;; *) continue ;; esac
    if prism_local_live "$p" "${rest%%-*}" "${rest#*-}"; then
      kill -s TERM -- "-$p" 2>/dev/null || :
    fi
  done
)

# The functions the supervisor shares with this fragment, defined here by the
# eval below and printed at the top of the supervisor script.
prism_local_lib() {
  cat <<'EOF'
# True when process $1 runs in boot $3 and started at clock tick $2, field 22
# of /proc/<pid>/stat (proc(5)). An unreadable boot id is empty, as in the
# supervisor. A zombie (Z) or a dying process (X) is not live, because a parent
# that never reaps would keep it listed forever. Fields count from the last
# ") ", because the command name may hold spaces.
prism_local_live() (
  read -r b 2>/dev/null </proc/sys/kernel/random/boot_id || b=
  [ "$3" = "$b" ] || exit 1
  read -r s 2>/dev/null <"/proc/$1/stat" || exit 1
  t=$2
  # shellcheck disable=SC2086 # the fields after the name are numbers and a letter
  set -- ${s##*) }
  case $1 in Z | X) exit 1 ;; esac
  shift 19 && [ "$1" = "$t" ]
)
EOF
}
eval "$(prism_local_lib)"
# In zsh, cat can succeed after the shell fails to write the here-doc.
command -v prism_local_live >/dev/null || {
  echo 'prism: cannot load the local scheduler library' >&2
  exit 1
}

# Prints the supervisor, a script because a child started by setsid cannot call
# a function of this shell.
prism_local_supervisor() {
  prism_local_lib &&
    cat <<'EOF'
# Supervises one run: $1 job dir, $2 attempt, $3 campaign, $4 job id, $5 the file
# that receives the handle. setsid made it a session leader, so its pid is its
# process group id. The spool D is the dir of this script. The ranks of this run
# get G as PRISM_CHILD_GROUPS and record there each process group that a workflow
# child leads.
command -v prism_local_live >/dev/null || exit 1
set -eu
J=$1 N=$2 C=$3 JOB=$4 NEW=$5
D=${0%/*}
read -r B 2>/dev/null </proc/sys/kernel/random/boot_id || B=
read -r s </proc/$$/stat
# shellcheck disable=SC2086 # the fields after the name are numbers and a letter
set -- ${s##*) }
shift 19
T=$1 H=$$-$1-$B G=$D/$C/.groups.$B.$$.$1 K=1
E=$D/$C/$H
SOH=$(printf '\001')
# A handler, never '', so children start with the default TERM action and the
# preamble's TERM trap works.
stop=0
trap 'stop=1' TERM

# The entry uses the handle as its name and holds pid, start tick, ticket,
# state, job id, and boot id.
entry() {
  printf '%s %s %s %s %s %s\n' "$$" "$T" "$K" "$1" "$JOB" "$B" >"$D/$C/.$H" &&
    mv "$D/$C/.$H" "$E"
}

# True when no live entry of any campaign in this boot holds a ticket below K.
# The queue order lives in the entries and survives a queued supervisor's
# SIGKILL. A failed read keeps the run queued. A vanished entry is gone on the
# next look.
first() {
  for e in "$D"/*/*-*; do
    [ -f "$e" ] && { read -r p t k _ _ b <"$e"; } 2>/dev/null || return 1
    if [ "$k" -lt "$K" ] 2>/dev/null && prism_local_live "$p" "$t" "$b"; then return 1; fi
  done
}

# Sets R to " <pgid>" for each process group that a rank of any run in this boot
# recorded in that run's G as <leader pid>-<leader start time>. The basename is
# the record even when stat fails. A function, not a command substitution, so the
# watchdog's KILL never lands in a subshell of it.
recorded() {
  R=
  for r in "$D"/*/.groups."$B".*.*/*-*; do
    r=${r##*/}
    case $r in *'*'*) continue ;; esac
    R="$R ${r%-*}"
  done
}

# True when the environment of process $1 holds the entry PRISM_CHILD_GROUPS=$2.
# Entries end in NUL, and a value may hold a newline (proc_pid_environ(5)). grep
# splits its pattern at each newline into separate patterns (POSIX.1-2017 XCU
# grep).
group_token() {
  case $2 in *'
'* | *"$SOH"*) return 1 ;; esac
  LC_ALL=C tr '\n\0' '\001\n' 2>/dev/null <"/proc/$1/environ" |
    LC_ALL=C grep -Fqx "PRISM_CHILD_GROUPS=$2"
}

# True when process $1 in recorded process group $2 is proved to belong to the
# run that recorded the group. If $3 holds the live leader's start time, it must
# match the record. If $3 is empty because the leader is gone, $1 must carry
# that run's G as PRISM_CHILD_GROUPS.
proved() {
  for candidate in "$D"/*/.groups."$B".*.*/"$2"-*; do
    filename=${candidate##*/}
    case $filename in *'*'*) continue ;; esac
    # A leader pid that names a process with another start time was reused, which
    # POSIX allows only once the leader's process group is gone (POSIX.1-2017
    # XBD 4.14, Process ID Reuse).
    if [ -n "$3" ]; then
      [ "$3" = "${filename#*-}" ] && return 0
    elif group_token "$1" "${candidate%/*}"; then
      return 0
    fi
  done
  return 1
}

# True when process $1 has a readable thread and every readable thread is
# PF_EXITING (linux/sched.h) or has SIGKILL pending.
# The masks are in fields 9 and 31 of each thread's stat (proc_pid_stat(5)).
exiting() {
  exit_seen=1
  for exit_path in "/proc/$1"/task/*/stat; do
    read -r exit_stat 2>/dev/null <"$exit_path" || continue
    # shellcheck disable=SC2086 # split the fields after the command name
    set -- ${exit_stat##*) }
    [ "$#" -ge 29 ] || continue
    [ "$(( ($7 & 4) | (${29} & 256) ))" -ne 0 ] || return 1
    exit_seen=0
  done
  return "$exit_seen"
}

# True when this process group, or a recorded one, holds a live process other
# than this shell, the process $1, and the children of $1. Signals each process
# it counts with $2 when given, except an exiting member of a recorded group,
# which counts without proof or a signal. Sets left to log lines for unproved
# live members whose group leader is gone. A process in state Z or X is live
# while its thread count, field 20 of /proc/<pid>/stat (proc(5)), is above 1.
others() {
  x=$1 sig=${2-} found=1 left=
  recorded
  groups=" $$$R "
  # The for list expands before the loop, so it never lists the tr and grep that
  # group_token starts (POSIX.1-2017 XCU 2.9.4.2, The for Loop).
  for f in /proc/[0-9]*/stat; do
    read -r s 2>/dev/null <"$f" || continue
    p=${s%% *}
    # shellcheck disable=SC2086 # state, parent, and group follow the name
    set -- ${s##*) }
    case $groups in *" $3 "*) ;; *) continue ;; esac
    if [ "$2" = "$x" ]; then continue; fi
    case $p in "$$" | "$x") continue ;; esac
    case $1 in Z | X) [ "${18}" -gt 1 ] || continue ;; esac
    g=$3
    if [ "$g" != "$$" ]; then
      # Nothing bounds this wait, so an exiting process stuck in the kernel
      # holds the queue until it ends.
      if exiting "$p"; then
        found=0
        continue
      fi
      ticks=
      if read -r s 2>/dev/null <"/proc/$g/stat"; then
        # shellcheck disable=SC2086 # the fields after the name are numbers and a letter
        set -- ${s##*) }
        ticks=${20-}
        [ -n "$ticks" ] || continue
      fi
      if ! proved "$p" "$g" "$ticks"; then
        if [ -z "$ticks" ]; then
          left="${left}prism: left pid $p of process group $g running, because its group leader is gone and PRISM could not prove that it carries the PRISM_CHILD_GROUPS of the run that recorded the group
"
        fi
        continue
      fi
    fi
    found=0
    if [ -n "$sig" ]; then kill -s "$sig" "$p" 2>/dev/null || :; fi
  done
  return "$found"
}

# Take a ticket and answer the submit before another submit can, then wait until
# this run holds the one run lock and no live run has an earlier ticket. Fd 8
# holds the run lock until every process that inherited it exits, SIGKILL
# included. A cancel's TERM to the group ends the flock or the sleep.
mkdir -p "$D/$C"
exec 9>"$D/.submit.lock"
flock -x 9
# The append creates an empty ticket if it is missing, so a failed read never
# counts as a first submit. If head fails, set -e ends the supervisor before it
# writes its entry or handle.
ticket=$D/.ticket
: >>"$ticket"
[ -f "$ticket" ] || exit 1
k=$(head -n 1 <"$ticket")
if [ -n "$k" ]; then K=$((k + 1)); fi
# A supervisor killed during the write leaves the previous ticket in place.
echo "$K" >"$ticket.tmp"
mv "$ticket.tmp" "$ticket"
entry PENDING
echo "$H" >"$NEW.tmp"
mv "$NEW.tmp" "$NEW"
exec 9>&-
exec 8>>"$D/.run.lock"
while :; do
  flock -x 8 || [ "$stop" = 1 ]
  if [ "$stop" = 1 ] || first; then break; fi
  flock -u 8
  sleep 0.1 || :
done
if [ "$stop" = 1 ]; then
  rm -f "$E"
  exit 143
fi
# A run killed by SIGKILL leaves the groups its ranks recorded to no one, so the
# run that takes the queue next ends their proved members before its job starts.
# No other run owns a record while this one holds the queue, so then it removes
# them all.
recorded
if [ -n "$R" ]; then
  while others "" KILL; do sleep 0.1 || :; done
  [ -z "$left" ] || printf '%s' "$left" 2>/dev/null >>"$J/attempts/$N/log" || :
fi
rm -rf "$D"/*/.groups.*
mkdir "$G"

entry RUNNING
n=$(sed -n 's/^#PRISM_LOCAL --time=\([0-9][0-9]*\)$/\1/p' "$J/launch.sh")
# The time line may have disappeared since preflight.
if [ -z "$n" ]; then
  printf '%s\n' 'prism: launch.sh has no time line; the job did not start' \
    2>/dev/null >>"$J/attempts/$N/log" || :
  exit 1
fi
cd "$J"
# Fork the job with TERM at its default action. A shell's trap stays in a fresh
# child until that child resets it, so a cancel landing there would be lost, and
# the job would run. With the default action, a cancel from here until the trap
# is back ends the job, or this shell before the job exists.
trap - TERM
if [ "$stop" = 1 ]; then
  rm -rf "$G" "$E"
  exit 143
fi
PRISM_ATTEMPT=$N PRISM_HANDLE=$H PRISM_CHILD_GROUPS=$G bash launch.sh >>"attempts/$N/log" 2>&1 &
job=$!
trap 'stop=1' TERM
# The watchdog. Woken early by a cancel's TERM, it skips its own TERM, which
# could land inside the preamble's EXIT trap, and only escalates. It then
# ignores TERM, as its sleep inherits (signal(7)), so no later TERM to the group
# cuts the 30 s short, and it kills every process of the group but this shell.
# Its $$ is this shell's pid, so it reads its own from /proc/self.
(
  exec 8>&-
  read -r me _ </proc/self/stat
  woke=0
  trap 'woke=1' TERM
  sleep $((n * 60)) || :
  trap '' TERM
  if [ "$woke" = 0 ]; then kill -s TERM -- "-$$"; fi
  sleep 30 || :
  while others "$me" KILL; do sleep 0.1; done
) &
dog=$!

# A trapped TERM ends wait early, so wait again while the job lives.
while :; do
  rc=0
  wait "$job" || rc=$?
  kill -0 "$job" 2>/dev/null || break
done
# A process the job left in the group gets a TERM now, which also starts the
# watchdog's 30 s, and this run holds the queue until none is left. A recorded
# group gets no TERM, and its proved processes last until that SIGKILL at most.
if others "$dog"; then
  kill -s TERM -- "-$$"
  while others "$dog"; do sleep 0.2 || :; done
fi
# Then the watchdog and its sleep, which no longer hold the lock. The watchdog
# may already have ended its own KILL loop.
kill -s KILL "$dog" 2>/dev/null || :
# Retry in case the watchdog killed tr or grep during the wait.
while others "" KILL; do sleep 0.1 || :; done
[ -z "$left" ] || printf '%s' "$left" 2>/dev/null >>"attempts/$N/log" || :
rm -rf "$G" "$E"
exit "$rc"
EOF
}

# Prints what this host lacks to run the functions above, such as `is not Linux
# and lacks /proc, setsid`, or nothing when it has it all.
prism_local_gaps() {
  lacks=
  [ -r /proc/self/stat ] || lacks=/proc
  for tool in setsid flock; do
    command -v "$tool" >/dev/null 2>&1 || lacks="${lacks:+$lacks, }$tool"
  done
  gaps=
  [ "$(uname -s)" = Linux ] || gaps='is not Linux'
  [ -z "$lacks" ] || gaps="${gaps:+$gaps and }lacks $lacks"
  printf '%s' "$gaps"
}

# Every step that runs the local scheduler starts here, whatever the access, so a
# host without what it needs ends the step before its first job or queue read.
# The laptop maps the error to exit 3 at the site's scheduler key.
prism_local_why=$(prism_local_gaps)
if [ -n "$prism_local_why" ]; then
  echo '@@prism@@ begin'
  printf '@@prism@@ error scheduler local needs Linux, a readable /proc, and setsid and flock on PATH, and host %s %s\n' "$(uname -n)" "$prism_local_why"
  echo '@@prism@@ end 3'
  exit 3
fi

# The spool is named only once the host passed, as `id` may be missing on a host
# that fails. A trailing slash would make the checks judge a link's target in
# place of the link, so it is dropped first.
prism_local_spool=${PRISM_LOCAL_SPOOL:-/tmp/prism-local-$(id -u)}
while [ "${prism_local_spool%/}" != "$prism_local_spool" ] && [ -n "${prism_local_spool%/}" ]; do
  prism_local_spool=${prism_local_spool%/}
done

# An unsafe spool ends the step too, before a submit claims a job or a status or
# cancel reads an entry that another user could have written. The laptop maps the
# error to exit 4 at remote.<step>.
prism_local_why=$(prism_local_unsafe "$prism_local_spool")
if [ -n "$prism_local_why" ]; then
  echo '@@prism@@ begin'
  printf '@@prism@@ error %s\n' "$prism_local_why"
  echo '@@prism@@ end 4'
  exit 4
fi
