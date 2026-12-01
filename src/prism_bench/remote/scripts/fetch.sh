# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# Prints the results of a campaign dir as a base64 tar, after the workdir,
# markers, and owner fragments prepended to it, run by `sh -s`
# (docs/remote.md#fetch). $1 is
# the campaign's identity, as owner.sh reads it, $2 the campaign dir, $3 the
# cap of a marker, $4 the bytes to send at most, $5 the bytes of side files
# to send together at most, and $6 the side files to size at once. The args up
# to the first `--` are the record file names the laptop has, which it skips and
# counts, the args up to the second `--`
# are `<path>:<sha256>` for each record with teardown pending and each marker the
# laptop has, which it skips when its copy here has that sha256, and the args
# after it are the side files the laptop asks for. The tar holds the other
# `records/*.json` and `canary/records/*.json`, then of every attempt of every
# job its `started` and `cancel` markers, its `log.tail` when it has an
# exit_code, a `started` marker, or a log, and then its `exit_code`, the ones the
# laptop lacks or holds with other bytes, then the side files asked for that the
# walk lists as regular files, and then the side files beside the records it
# sends, each once. `log.tail` is the
# line `ranks_started <n>`, the count of log lines at which a rank starts setup,
# so 0 means no rank had started setup by that read, then the last log line that
# names a record, which ties the attempt to its record however many rank lines
# follow it (docs/remote.md#canary), then the last whole lines of its log, at
# most 200, that fit in $3 bytes with the lines before them, all from one read
# of the log, which one rename publishes. A started attempt
# goes too, so a job that SIGKILL ended after its record, with no exit_code,
# brings that record's line (docs/remote.md#states), and so does an attempt with
# only a log, as when the launch preamble failed before it wrote `started`, so
# the log names the cause. A queued attempt has no log yet. A log.tail is
# written from the log once its read succeeded, and again once the log changed
# size, and a read that fails beside an older log.tail strips that tail's count
# line. Records, then markers, go while they fit in the stream cap, markers only
# until one does not, so no fetch brings an exit_code while the log.tail of its
# attempt waits for a later one. Side files get only the bytes they leave and
# stop at the first that does not fit.
# A record or side file whose bytes and 2 KiB for its tar headers pass the stream
# cap, and a marker over $3 bytes, never go and hold back nothing, so the
# exit_code of an attempt whose log.tail is over $3 bytes goes without it. Each
# such record and marker and the first 100 such side files the step reaches get a
# `toolarge <bytes> <path>` line. A side file beside such a record goes only
# when the laptop asks for it. The `toolarge_side_files <n>` line counts all
# such side files it reaches. The `deferred_side_files <n>` line counts the
# records and side files left for a later fetch, and `deferred_markers <n>` counts the
# markers left. These three lines come before the `skipped` line and the tar.
#
# The member lists are files of one path per line. The record and marker sizes
# and digests come from one batched `wc -c` and `sha256sum`, and the side file sizes
# come from `wc -c` in batches of at most $6, so the step stays linear in the number
# of files: a list in the positional args costs a copy of it per append. Only
# names of `[A-Za-z0-9._/-]` go on a list, which keeps `xargs` and `tar -T` from
# splitting or unquoting one. The list of side files also gives each path's owner
# record, or `-` for a side file the laptop asks for.
set -eu

# sha256sum is GNU coreutils, which every login node has, since the probe refuses
# one without it. macOS has shasum instead.
if command -v sha256sum >/dev/null 2>&1; then
  SHA256=sha256sum
else
  SHA256='shasum -a 256'
fi

# Prints the line `ranks_started <n>`, the count of lines of the log $1 at which
# a rank starts setup, then the last line of the log that names a record, then
# its last whole lines, at most 200, that fit in $2 bytes, the cap of a marker,
# with the lines before them, all from one read of the log, so the count
# describes the lines printed with it. The record line when it does not fit
# whole, and the last line when no whole line fits, keep their last bytes that
# fit after the mark `[cut] `, less the UTF-8 continuation bytes that lead them,
# so the tail never passes $2 bytes and no kept line starts inside a character.
# It fails when that read fails, or when $1 is not a regular file, so only a
# whole tail with its count is published and the next fetch tries again. Every
# rank prints a setup start line on stderr, which the launcher sends to the log.
# A log that does not exist prints nothing.
log_tail() {
  if prism_stat -f "$1"; then :
  elif [ "$?" -eq 1 ]; then return 0
  else return 1
  fi
  LC_ALL=C awk -v cap="$2" '
    function fit(s, room,    keep, kept, i) {
      if (length(s) < room) return s "\n"
      keep = room - length("[cut] \n")
      if (keep < 1) return ""
      kept = substr(s, length(s) - keep + 1)
      for (i = 0; i < 3 && kept ~ /^[\200-\277]/; i++) {
        kept = substr(kept, 2)
      }
      return "[cut] " kept "\n"
    }
    /^prism: rank [0-9]+ setup start/ { n++ }
    $0 ~ "/records/[^/]*[.]json$" { named = $0 }
    { line[NR % 200] = $0 }
    END {
      out = "ranks_started " n + 0 "\n"
      if (named != "") out = out fit(named, cap - length(out))
      left = cap - length(out)
      first = NR < 200 ? 1 : NR - 199
      for (i = NR; i >= first && length(line[i % 200]) < left; i--) {
        left -= length(line[i % 200]) + 1
      }
      if (i == NR && NR > 0) out = out fit(line[NR % 200], left)
      printf "%s", out
      for (i = i + 1; i <= NR; i++) print line[i % 200]
    }' "$1"
}

main() {
  OWNER=$1
  shift
  echo '@@prism@@ begin'
  prism_owned "$1" "$OWNER"
  cd "$1"
  member_cap=$2
  stream_cap=$3
  side_cap=$4
  side_batch=$5
  shift 5
  T=$(mktemp -d)
  trap 'rm -rf "$T"' EXIT
  TMP=$(uname -n).$$.tmp
  w=0
  for a; do
    if [ "$a" = -- ]; then
      w=$((w + 1))
    elif [ "$w" = 0 ]; then
      printf '%s\n' "$a"
    elif [ "$w" = 1 ]; then
      printf '%s\n' "$a" >&3
    else
      printf '%s\n' "$a" >&4
    fi
  done >"$T/have" 3>"$T/held" 4>"$T/wanted"
  # `unread <path>` lines, for a listing or stat this step cannot complete, and
  # `untailed <attempt dir>` or `oldtail <attempt dir>` lines, for a log.tail it
  # could not write, without or beside the one an earlier fetch wrote, go first,
  # before the `skipped` line.
  exec 4>"$T/unread"
  export LC_ALL=C
  canary=1
  if ! prism_listable canary; then
    if prism_absent canary; then canary=0
    elif ! prism_listable canary; then
      canary=0
      printf 'unread canary\n' >&4
    fi
  fi
  (
    set -f
    IFS='
'
    for d in records canary/records; do
      if [ "$d" = canary/records ] && [ "$canary" = 0 ]; then continue; fi
      if ! paths=$(prism_find "$d" ! -path . -prune -name '*.json' ! -type d -print); then
        printf 'unread %s\n' "$d" >&4
        continue
      fi
      paths=$(printf '%s\n' "$paths" | sort) || exit 1
      # shellcheck disable=SC2086 # Split the listing at newlines.
      for path in $paths; do
        f=$d/${path#./}
        case $f in *[!A-Za-z0-9._/-]* | */.*) continue ;; esac
        if prism_stat -f "$f"; then printf '%s\n' "$f"
        else printf 'unread %s\n' "$f" >&4
        fi
      done
    done
  ) >"$T/records"
  (
    saved_ifs=$IFS
    for d in jobs canary/jobs; do
      if [ "$d" = canary/jobs ] && [ "$canary" = 0 ]; then continue; fi
      if ! paths=$(prism_attempt_paths "$d" -o -name log -o -name log.tail); then
        printf '%s\n' "$paths" >&4
        continue
      fi
      attempts=$(printf '%s\n' "$paths" | attempt_rows started cancel exit_code log log.tail) || exit 1
      attempts=$(printf '%s\n' "$attempts" | sort) || exit 1
      set -f
      IFS='
'
      # shellcheck disable=SC2086 # Split the listing at newlines.
      for row in $attempts; do
        IFS=$saved_ifs
        # shellcheck disable=SC2086 # Each row has an allowlisted path and five flags.
        set -- $row
        A=$d/$1 log=$5 tail=$6
        shift
        # The exit code can go only after the tail has been checked.
        e='' started=''
        for m in started cancel exit_code; do
          listed=$1
          shift
          [ "$listed" = 1 ] || continue
          if [ -f "$A/$m" ] || [ -f "$A/$m" ]; then
            case $m in
              exit_code) e=$A/$m ;;
              started) started=1; printf '%s\n' "$A/$m" ;;
              cancel) printf '%s\n' "$A/$m" ;;
            esac
          else
            printf 'unread %s\n' "$A/$m" >&4
          fi
        done
        if [ -z "$e$started" ]; then
          [ "$log" = 1 ] || continue
          if ! { [ -e "$A/log" ] || [ -e "$A/log" ]; }; then
            printf 'unread %s\n' "$A/log" >&4
            continue
          fi
        fi
        if [ "$tail" = 1 ] && ! { [ -f "$A/log.tail" ] || [ -f "$A/log.tail" ]; }; then
          printf 'unread %s\n' "$A/log.tail" >&4
          continue
        fi
        # log.tail.stamp holds the bytes the log held before the read that wrote
        # the log.tail it describes, then the `cksum` of that log.tail. A tail
        # is written again unless the stamp matches it and the log still holds
        # those bytes, so a log that grew after or during the read, an empty
        # tail an earlier PRISM left, and a log not there yet are read again
        # whatever the clocks say, and a stamp that a fetch from another machine
        # wrote at the same time never vouches for this step's tail. A log
        # beside a tail without its count line, which an earlier PRISM wrote, is
        # read again too, and so is a log beside a tail over the cap of a marker,
        # which an earlier PRISM wrote from long lines, so the new tail fits. The
        # checksum reads the bytes, so it holds on a
        # filesystem whose inode numbers differ between login nodes. The temp
        # files are this step's own, so that fetch never renames them from under
        # this one. A log.tail whose log is gone, as after someone moved a log
        # that can never be read, is kept and stamped with `-` for the bytes, so
        # it stays the attempt's evidence and an ok record it names still counts
        # (docs/remote.md#next-action). A log not there yet gives an empty
        # tail. A read that fails beside a log.tail keeps that tail without its
        # count line and stamps it with `x` for the bytes, so it is never
        # current, and a move of the log never vouches for it: such a tail may
        # lack lines the log gained before it turned unreadable, rank start
        # lines among them.
        c=- s=- was='' k=''
        if [ -f "$A/log.tail" ] && n=$(LC_ALL=C cksum 2>/dev/null <"$A/log.tail")
        then c=$n; fi
        if n=$(LC_ALL=C wc -c 2>/dev/null <"$A/log"); then s=${n##* }; fi
        { read -r was <"$A/log.tail.stamp"; } 2>/dev/null || :
        { read -r k <"$A/log.tail"; } 2>/dev/null || :
        if [ "$c" != - ] && prism_absent "$A/log"; then
          case $was in
            "- $c" | "x "*) ;;
            *)
              if echo "- $c" 2>/dev/null >"$A/log.tail.stamp.$TMP"; then
                mv "$A/log.tail.stamp.$TMP" "$A/log.tail.stamp"
              else
                echo "oldtail $A" >&4
              fi
              rm -f "$A/log.tail.stamp.$TMP"
              ;;
          esac
        elif [ "$c" = - ] || [ "$s" = - ] || [ "$was" != "$s $c" ] ||
          [ "${k%% *}" != ranks_started ] ||
          [ "${c##* }" -gt "$member_cap" ]; then
          if log_tail "$A/log" "$member_cap" >"$A/log.tail.$TMP" 2>/dev/null &&
            t=$(LC_ALL=C cksum <"$A/log.tail.$TMP") &&
            echo "$s $t" 2>/dev/null >"$A/log.tail.stamp.$TMP"; then
            mv "$A/log.tail.$TMP" "$A/log.tail"
            mv "$A/log.tail.stamp.$TMP" "$A/log.tail.stamp"
          elif [ -f "$A/log.tail" ]; then
            if [ "${k%% *}" = ranks_started ] &&
              LC_ALL=C sed 1d "$A/log.tail" 2>/dev/null >"$A/log.tail.$TMP" &&
              t=$(LC_ALL=C cksum <"$A/log.tail.$TMP"); then
              mv "$A/log.tail.$TMP" "$A/log.tail"
              c=$t
            fi
            if echo "x $c" 2>/dev/null >"$A/log.tail.stamp.$TMP"; then
              mv "$A/log.tail.stamp.$TMP" "$A/log.tail.stamp"
            fi
            echo "oldtail $A" >&4
          else
            echo "untailed $A" >&4
          fi
          rm -f "$A/log.tail.$TMP" "$A/log.tail.stamp.$TMP"
        fi
        if prism_stat -f "$A/log.tail"; then
          printf '%s\n' "$A/log.tail"
        elif [ "$?" -eq 2 ]; then
          printf 'unread %s\n' "$A/log.tail" >&4
          continue
        fi
        if [ -n "$e" ]; then printf '%s\n' "$e"; fi
      done
      set +f
      IFS=$saved_ifs
    done
  ) >"$T/markers"
  exec 4>&-
  cat "$T/unread"
  # Every file that may sit beside a record, as runner._save names them:
  # `<run_id>.ranks.json.gz` and `<run_id>-<family>/r<rank>-<phase>.json`.
  for d in records canary/records; do
    if [ -d "$d" ]; then
      find "$d" -mindepth 1 -maxdepth 2 -type f \
        \( -name '*.ranks.json.gz' -o -name 'r*.json' \) \
        ! -path '*[!A-Za-z0-9._/-]*'
    fi
  done | LC_ALL=C sort >"$T/beside"
  # The held paths whose copy here has the sha256 the laptop sent. The digests
  # come after the loop above, which may write a log.tail again.
  cut -d : -f 1 "$T/held" | while read -r f; do
    case $f in *[!A-Za-z0-9._/-]*) continue ;; esac
    if [ -f "$f" ]; then printf '%s\n' "$f"; fi
  done >"$T/hashed"
  : >"$T/sums"
  if [ -s "$T/hashed" ]; then
    # shellcheck disable=SC2086 # SHA256 is a command and its options
    LC_ALL=C xargs $SHA256 <"$T/hashed" >"$T/sums"
  fi
  LC_ALL=C awk 'FILENAME == ARGV[1] { held[$0]; next } ($2 ":" $1) in held { print $2 }' \
    "$T/held" "$T/sums" >"$T/same"
  : >"$T/sent"
  : >"$T/changed"
  : >"$T/side"
  # Split the records into those the laptop has, or holds pending with the same
  # bytes, counted, and those to send, keep the markers the laptop lacks or holds
  # with other bytes, and list the side files to offer, each once: the ones asked
  # for that the walk lists, then those of each record to send in its order.
  # A raw side file's record is its dir name up to the last `-`, since a family
  # has none.
  LC_ALL=C awk -v sent="$T/sent" -v changed="$T/changed" -v side="$T/side" '
    function offer(f, owner) {
      if (!(f in offered)) { offered[f]; print f, owner > side }
    }
    FILENAME == ARGV[1] { have[$0]; next }
    FILENAME == ARGV[2] { same[$0]; next }
    FILENAME == ARGV[3] {
      name = $0
      sub(/.*\//, "", name)
      if (name in have || $0 in same) skipped++
      else { print > sent; order[++n] = $0; to_send[$0] }
      next
    }
    FILENAME == ARGV[4] { if (!($0 in same)) print > changed; next }
    FILENAME == ARGV[6] { if ($0 in beside) offer($0, "-"); next }
    {
      beside[$0]
      base = index($0, "canary/records/") == 1 ? "canary/records/" : "records/"
      rest = substr($0, length(base) + 1)
      slash = index(rest, "/")
      if (slash == 0) {
        if (rest !~ /\.ranks\.json\.gz$/) next
        owner = base substr(rest, 1, length(rest) - 14) ".json"
        if (owner in to_send) ranks[owner] = $0
      } else {
        dir = substr(rest, 1, slash - 1)
        if (match(dir, /-[^-]*$/) <= 1) next
        owner = base substr(dir, 1, RSTART - 1) ".json"
        if (owner in to_send) raw[owner, ++raws[owner]] = $0
      }
    }
    END {
      for (i = 1; i <= n; i++) {
        o = order[i]
        if (o in ranks) offer(ranks[o], o)
        for (k = 1; k <= raws[o]; k++) offer(raw[o, k], o)
      }
      print "skipped " skipped + 0
    }
  ' "$T/have" "$T/same" "$T/records" "$T/markers" "$T/beside" "$T/wanted" \
    >"$T/skipped"
  # `xargs` batches the files into a few `wc -c` runs, whose `total` lines hold no
  # `/`.
  cat "$T/sent" "$T/changed" >"$T/size_paths"
  LC_ALL=C xargs wc -c <"$T/size_paths" >"$T/sizes"
  # Records, then markers, go in order while they fit in the stream cap, counting
  # each one's bytes and 2 KiB for its tar headers and padding. A record that does
  # not fit an empty stream, and a marker over the member cap, never go and get a
  # `toolarge` line instead, so every member that may go fits an empty stream and
  # every fetch brings at least one. Once a marker that may go does not fit, every
  # later marker waits too, so an attempt's exit_code, listed after its log.tail,
  # never goes while that log.tail waits. Side files then go in the order listed
  # up to the first that does not fit in what is left, at most the side cap.
  # A side file over the side cap goes alone if it fits and no earlier side file
  # went. No side file
  # goes while a record waits, since a side file may belong to it. A side file
  # beside a record with a `toolarge` line goes only when the laptop asked for
  # it. Each member that may go and does not is counted, so the laptop fetches
  # again. The tar lists the records first, so a fetch cut during transfer or
  # extraction keeps the records that arrived whole.
  PRISM_FETCH_SIDE_BATCH_FILE="$T/side_batch" LC_ALL=C awk \
    -v cap="$member_cap" -v stream_cap="$stream_cap" -v side_cap="$side_cap" \
    -v side_batch="$side_batch" -v counts="$T/counts" '
    BEGIN {
      left = stream_cap + 0
      side_left = side_cap + 0
      batchfile = ENVIRON["PRISM_FETCH_SIDE_BATCH_FILE"]
    }
    function send_batch(    i, f, cmd, line, fields, cost) {
      for (i = 1; i <= n_side; i++) print batch[i] > batchfile
      close(batchfile)
      # The walk and SIDE_NAME allow only [A-Za-z0-9._/-] in each path,
      # so xargs neither splits nor unquotes one.
      cmd = "xargs wc -c <\"$PRISM_FETCH_SIDE_BATCH_FILE\" 2>/dev/null"
      while ((cmd | getline line) > 0) {
        if (split(line, fields) == 2 && index(fields[2], "/")) size[fields[2]] = fields[1]
      }
      close(cmd)
      for (i = 1; i <= n_side; i++) {
        f = batch[i]
        if (full) deferred_side_files++
        else if (f in size) {
          cost = size[f] + 2048
          if (cost > stream_cap + 0) {
            if (++toolarge_side_files <= 100) print "toolarge " size[f] " " f > counts
          } else if (cost > left || (side_sent && cost > side_left)) {
            full = 1
            deferred_side_files++
          } else {
            print f
            side_sent = 1
            left -= cost
            side_left -= cost
          }
        }
        delete size[f]
      }
      n_side = 0
    }
    FILENAME == ARGV[1] { if (NF == 2 && index($2, "/")) size[$2] = $1; next }
    FILENAME == ARGV[2] && size[$0] + 2048 > stream_cap + 0 {
      print "toolarge " size[$0] " " $0 > counts
      toolarge[$0]
      next
    }
    FILENAME == ARGV[3] && size[$0] > cap + 0 {
      print "toolarge " size[$0] " " $0 > counts
      next
    }
    FILENAME == ARGV[2] || FILENAME == ARGV[3] {
      if (held || size[$0] + 2048 > left) {
        if (FILENAME == ARGV[2]) { full = 1; deferred_side_files++ }
        else { held = 1; deferred_markers++ }
        next
      }
    }
    FILENAME == ARGV[4] {
      if ($2 in toolarge) next
      if (full) deferred_side_files++
      else {
        batch[++n_side] = $1
        if (n_side == side_batch) send_batch()
      }
      next
    }
    { print; left -= size[$0] + 2048 }
    END {
      if (n_side) send_batch()
      print "toolarge_side_files " toolarge_side_files + 0 > counts
      print "deferred_side_files " deferred_side_files + 0 > counts
      print "deferred_markers " deferred_markers + 0 > counts
    }
  ' "$T/sizes" "$T/sent" "$T/changed" "$T/side" >"$T/list"
  cat "$T/counts" "$T/skipped"
  if [ -s "$T/list" ]; then
    # A file, not a pipe, so a failed tar ends the step instead of sending a
    # truncated stream.
    tar -cf "$T/tar" -T "$T/list"
    base64 <"$T/tar"
  fi
  echo '@@prism@@ end 0'
}

main "$@" </dev/null
