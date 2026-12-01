# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# The ownership check of docs/remote.md#campaigns, which campaign code prepends to
# every step that reads or changes a campaign dir. It only defines functions. The
# owner file of a campaign dir holds one line, `<nonce or -> <plan sha256> <source
# digest> <bundle digest or ->`, which the first submit creates exclusively before
# it stages anything, by linking a complete temp file to it, so the file never
# reads empty. A caller's identity is the first three fields of that line, and
# the dir belongs to the caller whose nonce and plan the line names.

# True when the campaign dir $1 holds an attempt dir, that is, a job has gone out,
# or a dir on the way to one, canary/ too, that this step cannot list or enter,
# so a job this step cannot see never reads as one that did not go out.
prism_started() (
  for dir in "$1" "$1/canary"; do
    if prism_listable "$dir" || prism_absent "$dir" || prism_listable "$dir"; then continue; fi
    return 0
  done
  for dir in "$1/jobs" "$1/canary/jobs"; do
    paths=$(prism_attempt_paths "$dir") || return 0
    case $paths in */attempts/*) return 0 ;; esac
  done
  return 1
)

# Ends the step unless the campaign dir $1 belongs to the identity $2. With an
# owner file, it does when the file names the nonce and plan of $2, from any
# PRISM source. Without an owner file, it does when the dir has no campaign.json,
# or one with the nonce of $2, or one without a nonce for a caller whose nonce
# is `-`: a dir an earlier PRISM staged, which the next submit claims. An empty
# $2 is a rebuild, which only reads and checks the uploaded copy against the
# owner file itself. It prints `conflict` for an ownership mismatch and ends
# the step through prism_unread for an owner file or campaign.json it cannot
# read. First, for a rebuild too, it ends the step through prism_reach when $1
# cannot be reached.
# shellcheck disable=SC2154 # workdir.sh assigns v in prism_line.
prism_check() {
  prism_reach "$1"
  [ -n "$2" ] || return 0
  if prism_line "$1/owner"; then
    [ -n "$v" ] || prism_unread "$1/owner"
    prism_ours "$v" "$2" && return 0
    prism_conflict
  fi
  if [ ! -f "$1/campaign.json" ]; then
    if prism_absent "$1/campaign.json"; then return 0; fi
    [ -f "$1/campaign.json" ] || prism_unread "$1/campaign.json"
  fi
  if [ "${2%% *}" = - ]; then
    grep -qF '"nonce":"' "$1/campaign.json" || {
      [ "$?" -eq 1 ] || prism_unread "$1/campaign.json"
      return 0
    }
  elif grep -qF "\"nonce\":\"${2%% *}\"" "$1/campaign.json"; then
    return 0
  elif [ "$?" -ne 1 ]; then
    prism_unread "$1/campaign.json"
  fi
  prism_conflict
}

# Ends the step with the error `cannot read <dir>` when this step cannot enter the
# campaign dir $1 or a dir above it, so an owner file, campaign.json, or marker
# under a dir it cannot reach never reads as one that is not there. The walk is
# prism_unreached's, from the workdir.sh that campaign code prepends before this
# fragment, so a campaign dir not created yet passes.
prism_reach() {
  prism_unreached "$1"
  [ -z "$U" ] || prism_unread "$U"
}

# Prints the framed error `cannot read $1` and ends the step, which the laptop
# raises as io_error at remote.<step>.
prism_unread() {
  printf '@@prism@@ error cannot read %s\n' "$1"
  echo '@@prism@@ end 4'
  exit 4
}

# True when the owner line $1 names the nonce and plan of the identity $2.
prism_ours() {
  [ "${1% * *}" = "${2% *}" ]
}

prism_conflict() {
  echo conflict
  echo '@@prism@@ end 0'
  exit 0
}

# Runs prism_check, then, once a job has gone out, prints `source <digest>` as the
# step's first line when the owner file names another PRISM source than $2, so
# the laptop warns that another PRISM submitted the campaign's jobs.
prism_owned() {
  prism_check "$1" "$2"
  [ -n "$2" ] && prism_line "$1/owner" || return 0
  o=${v% *}
  if [ "${o% *}" = "${2% *}" ] && [ "$o" != "$2" ] && prism_started "$1"; then
    echo "source ${o##* }"
  fi
}
