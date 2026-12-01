# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# Checks the PRISM on the login node, uploads and stages a campaign, and submits jobs
# through the scheduler fragment prepended to it, run by `sh -s`
# (docs/remote.md#campaigns), after the workdir, scheduler, and owner fragments
# prepended to it. $1 is the campaign's identity, as owner.sh reads it, $2 the
# workdir W, $3 the campaign dir R, $4 the campaign name, $5 the bundle digest or
# empty for a preinstalled PRISM, $6 the PRISM command, $7 the laptop's version, $8
# to $11 the plan, site, campaign.json, and canary plan texts, $12 is 1 to preflight
# the jobs, $13 is 1 to check the PRISM and stage the campaign, as the first step of
# a submit does, $14 the campaign's max_job_minutes, $15 the step's timeout in
# seconds, and the rest are `<job dir> <attempt> <job_id> <nodes>` quadruples in
# submit order.
# A check that fails prints one data line and ends the step, for the laptop to map to
# an error. Once every check passed, the step prints `@@prism@@ ready` and claims
# nothing until it reads a line on stdin, which run_step in remote/exec.py sends
# after each ready line: `next`, which claims and submits the job of the next
# quadruple and prints ready again, or `stop`. The laptop sends `next` only once
# its campaign.json lists that job claimed at the attempt the quadruple names.
# The end of stdin ends the step as `stop` does, and where timeout(1) exists, so
# does no line within $15 seconds of the ready line, also while the access keeps
# its stdin open. So a shell whose laptop gave up on it claims no other job and
# frees the claim of a first submit.
set -eu

fail() {
  release
  printf '@@prism@@ error %s\n' "$1"
  echo '@@prism@@ end 4'
  exit 4
}

stop() {
  release
  echo '@@prism@@ end 0'
  exit 0
}

# A first step that created the owner file and ends before any job went out
# removes it, so a refused first submit leaves the name unclaimed. It removes the
# owner file only while that is still the file its temp file names, so a claim
# that replaced it meanwhile stays.
release() {
  if [ "$CLAIMED" = 1 ] && same "$R/owner" "$CLAIM_TMP" && ! prism_started "$R"; then
    rm -f "$R/owner"
  fi
}

# Runs the PRISM command $BIN with the args "$@" as shell text under sh, so a
# quote, an expansion, or an assignment in it is read as the shell reads it.
# Unlike launch.sh, which runs install.bin under bash, it runs without the
# site's `env` exports and `install.setup` lines.
run_prism() {
  sh -c "$BIN"' "$@"' sh "$@"
}

stage() {
  if ! out=$(run_prism plan expand "$1" --site "$R/site.yaml" --out "$2" --json 2>&1); then
    fail "plan expand $1 failed: $(printf '%s\n' "$out" | LC_ALL=C sed -n '$p')"
  fi
}

# Read each launch script before claiming any attempt. A missing script can
# mean the login node expanded different job ids. An unreadable script is a
# staging fault.
check_dirs() {
  ok=1
  while [ $# -ge 4 ]; do
    launch=$1/launch.sh
    if [ ! -f "$launch" ]; then
      if prism_absent "$launch"; then
        printf 'missing %s\n' "$3"
        ok=0
        shift 4
        continue
      fi
      [ -f "$launch" ] || fail "cannot read $launch"
    fi
    cat "$launch" >/dev/null 2>&1 || fail "cannot read $launch"
    shift 4
  done
  [ "$ok" = 1 ] || stop
}

preflight() {
  while [ $# -ge 4 ]; do
    err=$(prism_preflight "$1" 2>&1 >/dev/null) || {
      printf 'preflight %s\n' "$3"
      printf '%s\n' "$err" | LC_ALL=C awk '
        /error/ { print; found = 1; exit }
        NR == 1 { first = $0 }
        END { if (!found) print first }'
      stop
    }
    shift 4
  done
}

# Writes the line $2 to the marker $1 through a temp file and a rename, so a
# reader sees no marker or the whole line. A write that fails leaves no marker,
# which status reads as no answer.
mark() {
  { printf '%s\n' "$2" >"$1.tmp" && mv "$1.tmp" "$1"; } 2>/dev/null || rm -f "$1.tmp"
}

# Reads the laptop's next line from stdin into $line. It waits at most $TIMEOUT
# seconds and fails past them. On a host without timeout(1), which the probe
# refuses as a login node, it waits for a line or the end of stdin.
await() {
  if command -v timeout >/dev/null 2>&1; then
    line=$(timeout "$TIMEOUT" head -n 1 2>/dev/null)
  else
    line=$(head -n 1)
  fi
}

# mkdir is the claim, and the claim, the submit, and the rename share this
# shell, so no laptop crash can split them. A claimed attempt is never submitted
# again, and a mkdir that fails without leaving the dir, such as on a full
# filesystem, prints `unclaimed` and ends the step, so the laptop drops the
# claim it recorded for the job. Before it claims attempt n, the step claims
# attempt n - 1 when no dir holds it, submits nothing for it, and marks it
# `fenced`, so a step that was sent the job at n - 1, hung before that claim,
# and wakes up after this step's fence finds the attempt claimed. The claim of
# n, in the same dir, reports a failure of that mkdir. Before the scheduler
# call, the `submitting` marker names this login node, this shell's pid, and its
# start time, so status can tell a call that may still answer from one whose
# step is gone, also when another process took the pid since. A rejected submit
# keeps the scheduler's stderr in submit.err, and both the `refused` marker and
# its line give the first line of it, or the exit status when it is empty.
submit_job() {
  J=$1 n=$2 JOB_ID=$3 NODES=$4
  A=$J/attempts/$n
  mkdir -p "$J/attempts" || unclaimed "cannot create $J/attempts"
  if [ "$n" -gt 1 ] && mkdir "$J/attempts/$((n - 1))" 2>/dev/null; then
    mark "$J/attempts/$((n - 1))/fenced" "$n"
  fi
  if ! err=$(mkdir "$A" 2>&1); then
    if [ -d "$A" ]; then
      echo "claimed $JOB_ID $n"
      return
    fi
    unclaimed "cannot claim $A: $err"
  fi
  mark "$A/submitting" "$HOST $$ $SINCE"
  rc=0
  prism_submit "$J" "$n" "$CAMPAIGN" "$JOB_ID${NONCE:+:$NONCE}" "$NODES" "$MINUTES" >"$A/handle.tmp" 2>"$A/submit.err" || rc=$?
  if [ "$rc" != 0 ]; then
    err=$(LC_ALL=C sed -n 1p "$A/submit.err")
    err=${err:-prism_submit exited $rc and printed nothing on stderr}
    mark "$A/refused" "$err"
    printf 'rejected %s %s %s\n' "$JOB_ID" "$n" "$err"
  elif mv "$A/handle.tmp" "$A/handle"; then
    printf 'submitted %s %s %s\n' "$JOB_ID" "$n" "$(cat "$A/handle")"
  fi
}

# Ends the step with the error $1 for a job whose attempt this step did not
# claim, after the line that tells the laptop so.
unclaimed() {
  echo "unclaimed $JOB_ID $n"
  fail "$1"
}

# Prints the start time of process $1 in clock ticks, field 22 of
# /proc/<pid>/stat (proc(5)), or nothing without /proc. Fields count from the
# last ") ", because the command name may hold spaces.
started() (
  read -r s 2>/dev/null <"/proc/$1/stat" || exit 0
  # shellcheck disable=SC2086 # the fields after the name are numbers and a letter
  set -- ${s##*) }
  shift 19 && printf '%s\n' "$1"
)

# Writes the text $1 to the file $2 through a temp file and a rename, so a reader
# sees the old file or the new one, and a failed write, such as on a full
# filesystem, ends the step and leaves $2 as it was.
publish() {
  if ! { printf '%s' "$1" >"$2.$$.tmp" && mv "$2.$$.tmp" "$2"; } 2>/dev/null; then
    rm -f "$2.$$.tmp"
    fail "cannot write $2"
  fi
}

# True when the file $1 has $2 names.
links() {
  [ -n "$(find "$1" -prune -links "$2" 2>/dev/null)" ]
}

# True when the names $1 and $2 are one file, by the inode numbers `ls -i` prints.
same() {
  # shellcheck disable=SC2012 # only the inode number is read
  ls -di "$1" "$2" 2>/dev/null | LC_ALL=C awk '
    NR == 1 { i = $1 }
    NR == 2 { j = $1 }
    END { exit !(NR == 2 && i == j) }'
}

# Claims $R for this campaign before anything is staged there, and holds the
# claim until the step ends. The claim writes its line, the identity $OWNER and
# the bundle digest this step pins, to the temp file $CLAIM_TMP and links that to
# $R/owner, so the owner file never reads empty or partial. link(2) fails when
# $R/owner exists, so of two first submits of one name one stages. Over NFS a link
# can report failure after it succeeded, so the claim also holds when the temp
# file's link count is 2, as open(2) says under O_EXCL. The temp file keeps its
# second name until the step ends, so a temp file with two names is a step that
# holds the owner file, and so is its `.next` name while take() replaces the
# owner file. After a failed link the step first holds the owner file
# it found, by linking its temp file to it, and reads the line from that file, so
# it acts on the file it read even when the name changes meanwhile: another
# campaign's line ends the step with `conflict`, and an owner file that is gone,
# as when a refused first submit released it, is linked again. Three failures,
# as on a filesystem without hard links, end the step. Each try first removes
# this step's temp file under all three names, which a step of this host with
# the same pid may have left when it died mid-takeover. A hangup, an interrupt,
# TERM, or a write to a closed stdout ends the step through exit, so its EXIT
# trap still removes the temp files and frees the claim. The PIPE trap ignores
# SIGPIPE before it exits, so a later write to that stdout cannot run it again,
# which the zsh row of test_a_first_step_whose_stdout_closes_frees_the_claim
# needs on macOS.
claim() {
  line="$OWNER ${D:--}"
  CLAIM_TMP=$R/owner.$(uname -n).$$.tmp
  trap 'rm -f "$CLAIM_TMP" "$CLAIM_TMP.next" "$CLAIM_TMP.new"' EXIT
  trap 'exit 129' HUP
  trap 'exit 130' INT
  trap 'trap "" PIPE; exit 141' PIPE
  trap 'exit 143' TERM
  n=0
  while :; do
    rm -f "$CLAIM_TMP" "$CLAIM_TMP.next" "$CLAIM_TMP.new"
    if ! printf '%s\n' "$line" 2>/dev/null >"$CLAIM_TMP"; then
      fail "cannot write $R/owner"
    fi
    if err=$(ln "$CLAIM_TMP" "$R/owner" 2>&1) || links "$CLAIM_TMP" 2; then
      CLAIMED=1
      return 0
    fi
    rm -f "$CLAIM_TMP"
    o=
    if { ln "$R/owner" "$CLAIM_TMP" || [ -e "$CLAIM_TMP" ]; } 2>/dev/null &&
      { read -r o || [ -n "$o" ]; } 2>/dev/null <"$CLAIM_TMP"; then
      prism_ours "$o" "$OWNER" || prism_conflict
      if take "$o"; then return 0; fi
    fi
    n=$((n + 1))
    [ "$n" -lt 3 ] || fail "cannot link $R/owner: $err"
  done
}

# Acts on $1, this campaign's owner line, which another step wrote and this step
# holds. Until a job has gone out, only a step that holds the owner file starts a
# job, removes the file, or replaces it, so this step counts the holders before
# anything else: with two names, the owner file and this step's temp file, no
# other step holds it, and one that links to it later counts three and backs off. A holder on this host
# whose process is gone holds nothing, and its temp file, or the `.next` name
# that a step killed while it replaced the owner file leaves, goes first. An owner
# file that is no longer the file this step holds, as when its holder released
# it, returns 1, and the claim links again. Once a job has gone out, the owner
# line stays, and a bundle other than the owner's prints `conflict bundle
# <digest>` and ends the step, so a campaign never runs its jobs on two bundles.
# Before that, a file that another step holds prints `held <temp file>` and ends
# the step, so no step stages beside a first submit that may still release the
# name, and a file no other step holds, left by a step that ended or by an
# earlier PRISM, takes the line of this step through a temp file renamed over
# it, which this step then holds.
take() {
  for t in "$R"/owner.*.tmp "$R"/owner.*.tmp.next; do
    h=${t%.next}
    h=${h%.tmp}
    if [ "$t" != "$CLAIM_TMP" ] && [ "${h%.*}" = "$R/owner.$(uname -n)" ] &&
      ! kill -0 "${h##*.}" 2>/dev/null && same "$t" "$CLAIM_TMP"; then
      rm -f "$t"
    fi
  done
  sole=0
  if links "$CLAIM_TMP" 2; then sole=1; fi
  same "$CLAIM_TMP" "$R/owner" || return 1
  if prism_started "$R"; then
    [ "${1##* }" != "${D:--}" ] || return 0
    echo "conflict bundle ${1##* }"
    echo '@@prism@@ end 0'
    exit 0
  fi
  if [ "$sole" = 0 ]; then
    for t in "$R"/owner.*.tmp "$R"/owner.*.tmp.next; do
      if [ "$t" != "$CLAIM_TMP" ] && same "$t" "$CLAIM_TMP"; then
        echo "held $t"
        echo '@@prism@@ end 0'
        exit 0
      fi
    done
    return 1
  fi
  if ! {
    printf '%s\n' "$line" >"$CLAIM_TMP.next" &&
      ln "$CLAIM_TMP.next" "$CLAIM_TMP.new" &&
      mv "$CLAIM_TMP.new" "$R/owner" &&
      mv "$CLAIM_TMP.next" "$CLAIM_TMP"
  } 2>/dev/null; then
    fail "cannot write $R/owner"
  fi
}

# Whether the bundle dir $1 holds every file its SHA256SUMS lists, unchanged, and
# no entry that another user owns or could write, as deploy.sh checks before
# reuse, and, when READY names it, bundle.tar with a sha256 that starts with $D.
# READY, which deploy.sh writes last, names the manifest, so a purge that deletes
# SHA256SUMS with the modules no command imported, all last read by the previous
# check, still reads as damaged. A bundle an earlier PRISM deployed may name no
# tar, since its wrapper never reads one, or no manifest, and then its wrapper
# must import pydantic_core instead.
intact() {
  prism_sealed "$1" || return 1
  if prism_grep '"manifest": "SHA256SUMS"' "$1/READY"; then
    (cd "$1" && sha256sum -c SHA256SUMS) >/dev/null 2>&1 || return 1
    if prism_grep '"tar": "bundle.tar"' "$1/READY"; then
      (
        cd "$1" && [ -f bundle.tar ] && sum=$(sha256sum bundle.tar) || exit 1
        case $sum in ("$D"*) ;; (*) exit 1 ;; esac
      ) >/dev/null 2>&1
    else
      [ "$?" -eq 1 ] || fail "cannot read $1/READY"
    fi
  else
    [ "$?" -eq 1 ] || fail "cannot read $1/READY"
    run_prism schema record >/dev/null 2>&1
  fi
}

check_prism() {
  if [ -n "$D" ]; then
    prism_grep "\"digest\": \"$D\"" "$W/prism/$D/READY" || {
      [ "$?" -eq 1 ] || fail "cannot read $W/prism/$D/READY"
      echo not-deployed
      stop
    }
    intact "$W/prism/$D" || {
      echo damaged
      stop
    }
  else
    v=$(run_prism --version 2>/dev/null) || v=
    [ "$v" = "prism $VERSION" ] || {
      printf 'version %s\n' "$v"
      stop
    }
  fi
}

# Uploads and stages the plan and the canary plan, from the args of begin.
prepare() {
  publish "$7" "$R/plan.yaml"
  publish "$8" "$R/site.yaml"
  publish "${10}" "$R/canary.yaml"
  stage "$R/plan.yaml" "$R"
  stage "$R/canary.yaml" "$R/canary"
}

# Prints the begin line and runs every check of the step, and in a first step
# claims and stages the campaign and uploads campaign.json, from the args of
# main.
begin() {
  OWNER=$1
  shift
  W=$1 R=$2 CAMPAIGN=$3 D=$4 BIN=$5 VERSION=$6 PREFLIGHT=${11} STAGE=${12}
  MINUTES=${13} TIMEOUT=${14} LEDGER=$9 NONCE=${OWNER%% *} CLAIMED=0
  HOST=$(uname -n)
  SINCE=$(started $$) || SINCE=
  [ "$NONCE" != - ] || NONCE=
  echo '@@prism@@ begin'
  # Jobs run files from W, so nothing under it is read or run before W passes the
  # check of workdir.sh.
  why=$(prism_workdir "$W")
  [ -z "$why" ] || fail "$why"
  prism_owned "$R" "$OWNER"
  if [ "$STAGE" = 1 ]; then check_prism; fi
  (umask 077 && mkdir -p "$R") || fail "cannot create $R"
  if [ "$STAGE" = 1 ]; then claim; fi
  mkdir -p "$R/canary" || fail "cannot create $R/canary"
  if [ "$STAGE" = 1 ]; then prepare "$@"; fi
  shift 14
  check_dirs "$@"
  if [ "$PREFLIGHT" = 1 ]; then preflight "$@"; fi
  # The upload names each job at the attempt this step may claim for it, so it
  # runs only after every check passed: a refused or failed step leaves the copy
  # as it was, and a job that the laptop never sends stays one attempt high.
  if [ "$STAGE" = 1 ]; then publish "$LEDGER" "$R/campaign.json"; fi
}

# Claims and submits the job of each quadruple, which follow the first 15 args,
# that the laptop sends. begin, each job, and the stop run with stdin from
# /dev/null, so only await reads the laptop's lines.
main() {
  begin "$@" </dev/null
  shift 15
  echo '@@prism@@ ready'
  while await && [ "$line" = next ] && [ $# -ge 4 ]; do
    submit_job "$1" "$2" "$3" "$4" </dev/null
    shift 4
    echo '@@prism@@ ready'
  done
  stop </dev/null
}

# The script itself arrives on stdin, and this call stays its last line, so that
# await reads only the lines of the laptop that follow the script.
main "$@"
