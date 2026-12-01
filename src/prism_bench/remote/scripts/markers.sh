# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# Reads the attempt dirs of a campaign dir, which campaign code prepends to
# status.sh, campaigns.sh, and fetch.sh. It only defines functions. A dir this
# step cannot list or enter, or a marker it cannot read, prints `unread <path>`,
# so neither reads as a dir without markers, which the laptop would count as a
# job that never ran (docs/remote.md#states).

# Read a prism_attempt_paths listing on stdin. Print each numeric attempt's
# path below the jobs root and one presence flag, 1 or 0, per marker argument.
# A path with a byte outside [A-Za-z0-9._/-] gets no row, so no list that
# xargs or tar reads can split or unquote one.
attempt_rows() (
  IFS=' '
  LC_ALL=C awk -F/ -v names="$*" '
    BEGIN { count = split(names, name, " ") }
    /[^A-Za-z0-9._\/-]/ || $3 != "attempts" || $4 !~ /^[0-9]+$/ { next }
    NF == 4 { a[++n] = $0 }
    NF == 5 { marker[$0] = 1 }
    END {
      for (i = 1; i <= n; i++) {
        p = a[i]
        printf "%s", substr(p, 3)
        for (j = 1; j <= count; j++) printf " %d", ((p "/" name[j]) in marker)
        print ""
      }
    }
  '
)

# Prints `unread $1` and fails when $1 is a dir this step cannot list and enter.
# A dir that is not there passes, so callers check each dir above it first, from
# the campaign dir down, as a dir under one this step cannot enter is never there.
opened() {
  [ ! -d "$1" ] || prism_listable "$1" || {
    echo "unread $1"
    return 1
  }
}

# An empty regular file is a marker too (for example, cancel). Check its type
# again after a failed read so a failed size test alone cannot make it empty.
# shellcheck disable=SC2094 # The tests stat the open marker and never write it.
peek() {
  v=
  [ -f "$1" ] && {
    read -r v || [ -n "$v" ] || { [ ! -s "$1" ] && [ -f "$1" ]; }
  } 2>/dev/null <"$1"
}

# Print one attempt line per dir and one line per marker. With $2, call
# record after each nonzero exit_code. Read only the markers find listed.
markers() (
  opened "$1" || exit 0
  export LC_ALL=C
  saved_ifs=$IFS
  for d in "$1/jobs" "$1/canary/jobs"; do
    if [ "$d" = "$1/canary/jobs" ]; then opened "$1/canary" || continue; fi
    if ! paths=$(prism_attempt_paths "$d"); then
      printf '%s\n' "$paths"
      continue
    fi
    set -f
    IFS='
'
    # shellcheck disable=SC2086 # Split the listing at newlines.
    for path in $paths; do
      IFS=$saved_ifs
      case $path in
        ./*/attempts/*/*)
          m=${path##*/}
          [ "$m" != submitting ] || continue
          a=$d/${path#./}
          a=${a%/*}
          ;;
        ./*/attempts/*) m=; a=$d/${path#./} ;;
        *) continue ;;
      esac
      j=${a%/attempts/*} n=${a##*/}
      j=${j##*/}
      if [ -z "$m" ]; then
        echo "attempt $j $n"
      elif peek "$a/$m" || peek "$a/$m"; then
        echo "$m $j $n $v"
        if [ -n "${2-}" ] && [ "$m" = exit_code ] && [ "$v" != 0 ]; then
          record "$a" "$j" "$n"
        fi
      else
        echo "unread $a/$m"
      fi
    done
    set +f
    IFS=$saved_ifs
  done
)
