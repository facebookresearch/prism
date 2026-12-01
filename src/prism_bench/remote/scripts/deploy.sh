# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# Installs a PRISM bundle under a site workdir, run by `sh -s` (docs/remote.md#deploy),
# after the workdir fragment prepended to it.
# $1 is the workdir W, $2 the bundle's 12-hex digest, $3 the READY document, $4 is
# 1 to point W/prism/current at the bundle, and $5 the Python that hashes and
# swaps links. The bundle is the base64 tar in the here-document. Every step runs
# inside main, so a script cut short in transit fails to parse and changes nothing.
set -eu

fail() {
  printf '@@prism@@ error %s\n' "$1"
  echo '@@prism@@ end 4'
  exit 4
}

install_failed() {
  rm -rf "$T"
  fail "$1"
}

bundle_sha256() {
  "$PY" -I -c 'import hashlib, sys
digest = hashlib.sha256()
with open(sys.argv[1], "rb") as archive:
    for chunk in iter(lambda: archive.read(1024 * 1024), b""):
        digest.update(chunk)
print(digest.hexdigest())' "$1"
}

# Points the link $1 at $2 with one rename, so a reader sees the old or the new
# target and two racing deploys both succeed. POSIX mv onto a link to a directory
# would move into the directory instead.
publish() {
  "$PY" -c 'import os, sys
tmp = "%s.%d.tmp" % (sys.argv[1], os.getpid())
os.symlink(sys.argv[2], tmp)
os.replace(tmp, sys.argv[1])' "$1" "$2" || fail "cannot publish $1"
}

# Runs the unpacked copy $T's wrapper, and on failure removes $T, which this deploy
# made with mktemp and no other step uses, and fails with
# the last stderr line: the wrapper's one-line `prism: needs Python` or
# `prism: no deps` msg, which `run_step` maps by prefix, or the `prism: error`
# line that ends a traceback.
check() {
  if ! err=$("$@" 2>&1 >/dev/null); then
    line=$(printf '%s\n' "$err" | LC_ALL=C sed -n '$p')
    install_failed "${line:-$1 failed with no stderr}"
  fi
}

main() {
  W=$1 D=$2 READY=$3 PROMOTE=$4 PY=$5
  echo '@@prism@@ begin'
  # Every dir and file this step makes in the bundle is 0755 or 0644 whatever the
  # caller's umask. tar creates the bundle's dirs itself, so under umask 002 any
  # user of the group could add a module there that SHA256SUMS does not list.
  umask 022
  case $D in
    [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]) ;;
    *) fail "digest $D is not 12 hex digits" ;;
  esac
  # prism_workdir, from the workdir.sh that bundle.py prepends, creates a missing W,
  # and nothing under W is read or run before W passes its check, which also
  # refuses a W this step cannot list and enter, so it never reads as empty.
  why=$(prism_workdir "$W")
  [ -z "$why" ] || fail "$why"
  # The marker is created exclusively, so of two deploys into one empty workdir one
  # creates it and the other finds it, and neither reads the other's marker as
  # foreign content.
  if [ ! -f "$W/.prism-root" ]; then
    [ -z "$(ls -A "$W")" ] || [ -f "$W/.prism-root" ] ||
      fail "workdir is not empty and has no .prism-root"
    (set -C && : >"$W/.prism-root") 2>/dev/null || [ -f "$W/.prism-root" ] ||
      fail "cannot create $W/.prism-root"
  fi
  (umask 077 && mkdir -p "$W/prism")
  B=$W/prism/$D
  # A scratch purge can delete files and leave READY, so reuse also needs every
  # file that SHA256SUMS lists, unchanged, and bundle.tar with the right digest.
  # sha256sum ignores a file it does not list, so reuse also needs prism_sealed,
  # from workdir.sh, to find no entry that another user owns or could write.
  if [ -f "$B/READY" ] && {
    grep -qF "\"digest\": \"$D\"" "$B/READY" ||
      { [ "$?" -ne 1 ] && fail "cannot read $B/READY"; }
  } && prism_sealed "$B" && (
    cd "$B" && sha256sum -c SHA256SUMS && [ -f bundle.tar ] &&
      sum=$(bundle_sha256 bundle.tar) || exit 1
    case $sum in ("$D"*) ;; (*) exit 1 ;; esac
  ) >/dev/null 2>&1; then
    echo reused
  else
    # A deploy killed before it published leaves a copy without READY.
    for old in "$B"-*; do
      if [ -f "$W/.prism-root" ] && [ -d "$old" ] && [ ! -f "$old/READY" ] &&
        [ -n "$(find "$old" -prune -mmin +60)" ]; then
        rm -rf "$old"
      fi
    done
    T=$(mktemp -d "$B-XXXXXX") || fail "cannot create a directory in $W/prism"
    chmod 755 "$T"
    base64 -d >"$T/bundle.tar" <<'PRISM_BUNDLE' || install_failed "cannot unpack the bundle in $T"
@BUNDLE@
PRISM_BUNDLE
    # -m dates files now, not at the tar's mtime 0, which scratch purges by age
    # would delete first.
    tar -xmf "$T/bundle.tar" -C "$T" || install_failed "cannot unpack the bundle in $T"
    check "$T/bin/prism" --version
    check "$T/bin/prism" schema record
    sum=$(bundle_sha256 "$T/bundle.tar") || install_failed "cannot read $T/bundle.tar"
    case $sum in
      ("$D"*) ;;
      (*) install_failed "bundle.tar sha256 $sum does not start with $D" ;;
    esac
    printf '%s\n' "$READY" >"$T/READY"
    publish "$B" "${T##*/}"
    echo installed
  fi
  if [ "$PROMOTE" = 1 ]; then
    publish "$W/prism/current" "$D"
    echo promoted
  fi
  echo '@@prism@@ end 0'
}

# The script itself arrives on stdin, so no command may read it.
main "$@" </dev/null
