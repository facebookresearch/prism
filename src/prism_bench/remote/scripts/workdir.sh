# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# The workdir check of docs/remote.md#deploy, which deploy code prepends to its step
# and campaign code to every campaign step, so no step reads a dir it cannot reach
# as an empty one, and deploy and submit neither trust nor run a file under a
# workdir that another user could have written. It only defines functions, and
# prism_workdir runs in a command substitution. Every campaign step and deploy
# load this fragment first so prism_absent and prism_line can tell a path that
# is not there from one the step cannot read.

# True when the path $1 is not there. Tests such as [ -e ] and [ -h ] return false
# on EIO or on EACCES at a parent. When both fail, ls decides. Only its ENOENT
# message counts, matched at the end so the same text in a path cannot pass.
# Callers retry a failed test or read before reporting unread. A path created
# between their first check and this one reads as not absent.
prism_absent() {
  if [ -e "$1" ] || [ -h "$1" ]; then return 1; fi
  if prism_ls=$(LC_ALL=C ls -d -- "$1" 2>&1); then return 1; fi
  case $prism_ls in
    *": No such file or directory") return 0 ;;
    *) return 1 ;;
  esac
}

# Test $2 with the file predicate $1. Return 1 for absence and 2 when a
# second test still cannot confirm the file type and the path is not absent.
prism_stat() {
  if test "$1" "$2"; then return 0; fi
  if prism_absent "$2"; then return 1; fi
  if test "$1" "$2"; then return 0; fi
  return 2
}

# Reads the first line of $1 into v and returns 0, with v empty for an empty file.
# Returns 1 if the file is absent. If a second read fails, prism_unread ends
# the step. head exits 0 on an empty file and nonzero on a read error, while
# read returns 1 for both.
# shellcheck disable=SC2034 # cancel.sh reads v after the call.
prism_line() {
  v=
  if [ -f "$1" ] && v=$(head -n 1 2>/dev/null <"$1"); then return 0; fi
  if prism_absent "$1"; then return 1; fi
  if [ -f "$1" ] && v=$(head -n 1 2>/dev/null <"$1"); then return 0; fi
  prism_unread "$1"
}

# Like grep -qF, but an absent file is no match. Retry when grep failed to
# read and the file is not absent, because it may have just been published.
prism_grep() {
  if grep -qF "$1" "$2" 2>/dev/null; then
    return 0
  elif [ "$?" -eq 1 ]; then
    return 1
  fi
  if prism_absent "$2"; then return 1; fi
  if grep -qF "$1" "$2" 2>/dev/null; then
    return 0
  elif [ "$?" -eq 1 ]; then
    return 1
  fi
  return 2
}

prism_listable() {
  [ -d "$1" ] && [ -r "$1" ] && [ -x "$1" ]
}

# Print a root's relative find results, or nothing when the root is absent.
# Do not use a partial list. Even a zero exit with stderr can mean that find
# missed an entry. A rename of a marker's temp file can cause a transient error.
prism_find() (
  CDPATH=''
  if ! cd -P "$1" >/dev/null 2>&1; then
    if prism_absent "$1"; then exit 0; fi
    cd -P "$1" >/dev/null 2>&1 || exit 1
  fi
  shift
  # Fd 3 carries paths. The dot keeps the inner substitution from stripping
  # a diagnostic that consists only of a newline.
  for _ in 1 2; do
    if paths=$(
      { errors=$(LC_ALL=C find . "$@" 2>&1 >&3 && printf .) && [ "$errors" = . ]; } 3>&1
    ); then
      printf '%s' "$paths"
      exit 0
    fi
  done
  exit 1
)

# List the attempt tree under a jobs root. Prune other job files and stop at
# each attempt's immediate children. List marker links too so a broken link
# cannot hide a marker. Extra find alternatives select other attempt files.
# On failure, print an unread line instead of the paths.
prism_attempt_paths() (
  root=$1
  shift
  if ! paths=$(prism_find "$root" \
    \( ! -path . -name '.*' -prune \) -o \
    \( -path './*/attempts/*/*' -prune \( -name handle -o -name started -o \
      -name exit_code -o -name cancel -o -name nodes -o -name refused -o \
      -name fenced -o -name submitting "$@" \) -print \) -o \
    \( -path './*/*' ! -path './*/attempts' ! -path './*/attempts/*' -prune \) -o \
    ! -path . \( -type d -o -type l -o -path './*/attempts' \) -print)
  then
    # find may omit a directory it could not enter. The mode checks can name
    # it, but an empty glob cannot overrule the failed walk.
    for dir in "$root"/* "$root"/*/attempts "$root"/*/attempts/*; do
      if [ -d "$dir" ] && ! prism_listable "$dir"; then
        printf 'unread %s\n' "$dir"
        exit 1
      fi
    done
    printf 'unread %s\n' "$root"
    exit 1
  fi
  # Bash read can consume a newline after an invalid byte in a UTF-8 locale.
  export LC_ALL=C
  set -f
  IFS='
'
  # shellcheck disable=SC2086 # Split the listing at newlines.
  for path in $paths; do
    case $path in ./*/*/*/*) continue ;; esac
    dir=$root/${path#./}
    # find does not descend into a symlink without -L.
    if [ -h "$dir" ] || ! prism_listable "$dir"; then
      printf 'unread %s\n' "$dir"
      exit 1
    fi
  done
  printf '%s' "$paths"
)

# Sets U to the first component of $1, from the top down, that this step cannot
# stat or enter, or that is not a dir. Otherwise U is empty. The walk ends at the
# first name that prism_absent finds absent, so a path not created yet passes.
# A dir created during the check can pass on the second test.
# owner.sh's prism_reach ends a campaign step on a nonempty U, and prism_workdir
# refuses the workdir.
prism_unreached() {
  U=
  case $1 in /*) p= ;; *) p=. ;; esac
  rest=$1/
  while [ -n "$rest" ]; do
    c=${rest%%/*}
    rest=${rest#*/}
    [ -n "$c" ] || continue
    p=$p/$c
    if [ -d "$p" ] && [ -x "$p" ]; then continue; fi
    if prism_absent "$p"; then return 0; fi
    if [ -d "$p" ] && [ -x "$p" ]; then continue; fi
    U=$p
    return 0
  done
}

# Prints why the path $1, named $3 in the message, is unsafe and returns 1, or
# returns 0. With $2 = 1, $1 is the workdir, its physical path, or a dir PRISM makes
# in it, which only this user, uid $ME, may own or write. With $2 = 0, $1 is a dir
# above one of those, which root may own too, and which group or others may write
# only with the sticky bit set, so no other user can move what this user made in it.
# A link counts by its owner alone. A dir that group or others could write holds
# what they put there, so the message asks for a new dir, not a chmod. With $2 = 1,
# a dir that this step cannot list and enter is refused with `cannot read $1`, the
# msg of prism_unreached's walk, so its files never read as absent. The uid
# comes from `ls -ldn` and `id -u`, not `test -O`, so a test can fake this user
# with an `id` or another owner with an `ls` first on PATH.
prism_safe() {
  if ! l=$(ls -ldn "$1" 2>/dev/null) ||
    ! u=$(printf '%s\n' "$l" | LC_ALL=C awk 'NR == 1 { print $3; exit }')
  then
    echo "cannot read $1"
    return 1
  fi
  m=${l%% *}
  if [ "$u" != "$ME" ]; then
    if [ "$2" = 1 ]; then
      echo "$3 is owned by uid $u, not by this user (uid $ME)"
      return 1
    elif [ "$u" != 0 ]; then
      echo "$3 is owned by uid $u, not by this user (uid $ME) or root"
      return 1
    fi
  fi
  case $m in
    l*) return 0 ;;
    ?????w* | ????????w*) ;;
    *)
      [ "$2" = 0 ] || { [ -r "$1" ] && [ -x "$1" ]; } || {
        echo "cannot read $1"
        return 1
      }
      return 0
      ;;
  esac
  if [ "$2" = 1 ]; then
    echo "$3 is writable by group or others, so another user could have changed what it holds; remove it or choose another workdir, then deploy again"
    return 1
  fi
  case $m in
    ?????????[tT]*) return 0 ;;
  esac
  echo "$3 is writable by group or others without the sticky bit; choose a workdir under a directory only you or root can write"
  return 1
}

# Checks the path $1, named $2, with prism_safe: the path itself, as a link or a
# dir, its physical path, and every dir above either.
prism_tree() {
  prism_safe "$1" 1 "$2" || return 1
  p=$(cd -P "$1" 2>/dev/null && pwd -P) || {
    echo "cannot resolve $2"
    return 1
  }
  [ "$p" = "$1" ] || prism_safe "$p" 1 "$2 at $p" || return 1
  for d in "$1" "$p"; do
    while up=$(dirname "$d") && [ "$up" != "$d" ]; do
      d=$up
      prism_safe "$d" 0 "$d, above $2," || return 1
    done
  done
}

# Prints why the workdir $1 is unsafe, or nothing: `cannot read <dir>` for the
# first dir on the way to it that this step cannot enter, as every campaign step
# walks to its campaign dir, then, after it creates a missing workdir with mode
# 0700, when a check of prism_tree fails for it, or for `prism` or `campaigns` in
# it unless prism_absent finds them absent. A trailing slash would make `ls`
# judge a link's target in place of the link, so it is dropped first.
prism_workdir() {
  ME=$(id -u)
  w=$1
  while [ "${w%/}" != "$w" ] && [ -n "${w%/}" ]; do w=${w%/}; done
  prism_unreached "$w"
  if [ -n "$U" ]; then
    echo "cannot read $U"
    return 0
  fi
  (umask 077 && mkdir -p "$w") 2>/dev/null || {
    echo "cannot create workdir $w"
    return 0
  }
  prism_tree "$w" "workdir $w" || return 0
  for s in "$w/prism" "$w/campaigns"; do
    if ! prism_absent "$s"; then prism_tree "$s" "$s" || return 0; fi
  done
}

# Whether every entry under the bundle dir $1 belongs to this user, and every entry
# but a link is writable by this user alone, so no other user can have added a
# module that its SHA256SUMS does not list and the wrapper would import. A find
# that cannot read a dir fails the check too.
prism_sealed() {
  stray=$(find "$1/" \( ! -user "$(id -u)" -o ! -type l \( -perm -020 -o -perm -002 \) \) -print 2>&1) &&
    [ -z "$stray" ]
}
