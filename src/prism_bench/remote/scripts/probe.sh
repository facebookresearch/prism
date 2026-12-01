# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
# Read-only probe of a login node, run by `sh -s`. It prints one tab-separated fact
# per line between the sentinels, and `parse_probe` in remote/facts.py reads them.
# $1 is the base64 round-trip payload. It never runs sudo.
set -eu

tab=$(printf '\t')

fact() {
  line=$1
  shift
  for field in "$@"; do
    line="$line$tab$field"
  done
  printf '%s\n' "$line"
}

prefixed() {
  while IFS= read -r line_in; do
    fact "$1" "$line_in"
  done
}

# Prints the version, wrapper tag, realpath, and torch flag the bundle wrapper
# would see. find_spec locates torch without importing it.
PY_FACTS='import importlib.util, os, platform, sys
arch = {"arm64": "aarch64"}.get(platform.machine(), platform.machine())
libc = "glibc" if platform.libc_ver()[0] == "glibc" else "musl"
tag = "cp%d%d-%s-%s" % (sys.version_info[0], sys.version_info[1], arch, libc)
torch = importlib.util.find_spec("torch") is not None
version = "%d.%d.%d" % sys.version_info[:3]
print("\t".join([version, tag, os.path.realpath(sys.executable), str(torch)]))'

python_fact() {
  if out=$(PYTHONNOUSERSITE=1 timeout 5 "$2" -c "$PY_FACTS" 2>/dev/null); then
    fact python "$1" "$2" "$out"
  fi
}

# statfs of one FUSE or NFS mount can take 100 ms or hang, so each mount gets its
# own job and cap. One findmnt call with SIZE and AVAIL took 2.8 s on a host with
# 16 sshfs mounts, since it runs statfs twice per mount in turn.
# $1 is a target as findmnt -r writes it, with unsafe bytes such as a space as
# \xHH. The test and the size read get the decoded path, and the fact keeps $1 so
# that parse_probe joins it to the mount line.
mount_space() {
  path=$1
  case $1 in
    *'\x'*) path=$(printf '%b' "$(printf '%s\n' "$1" | awk '{
      s = $0; out = ""; hex = "0123456789abcdef"
      while (match(s, /\\x[0-9a-fA-F][0-9a-fA-F]/)) {
        h = tolower(substr(s, RSTART + 2, 2))
        v = 16 * (index(hex, substr(h, 1, 1)) - 1) + index(hex, substr(h, 2, 1)) - 1
        out = out substr(s, 1, RSTART - 1) sprintf("\\0%03o", v)
        s = substr(s, RSTART + RLENGTH)
      }
      print out s
    }')") ;;
  esac
  writable=0
  space=""
  if timeout 5 test -w "$path"; then
    writable=1
    space=$(timeout 5 findmnt -rnb -o SIZE,AVAIL -M "$path" | tail -n 1) || true
  fi
  fact space "$1" "$writable" "$space"
}

# `module` is a shell function, from access.setup or a bash export, so it runs in
# this shell and not under timeout(1), whose child would not have it. module -t
# avail can hang on a stuck filesystem, so a watchdog kills the job and the command
# it runs after 5 s. The job is stopped first, so it cannot print "Terminated" for
# its child into the module lines.
modules() {
  module -t avail python 2>&1 &
  job=$!
  (sleep 5 && kill -STOP "$job" && pkill -P "$job"; kill -KILL "$job") \
    >/dev/null 2>&1 &
  dog=$!
  wait "$job" || true
  kill "$dog" 2>/dev/null || true
}

main() {
  echo '@@prism@@ begin'
  # timeout caps each python and Slurm call, getent reads the home dir, and
  # sha256sum checks the round trip. Without one the facts would read as a host
  # with no python or home, or a broken transport, so the probe ends here and
  # names what it lacks. findmnt only lists the mounts, which deploy and submit do
  # not read, so a host without it gets the mounts_unknown fact below instead.
  lacks=
  for tool in timeout getent sha256sum; do
    command -v "$tool" >/dev/null 2>&1 || lacks="${lacks:+$lacks, }$tool"
  done
  if [ -n "$lacks" ]; then
    printf '@@prism@@ error the probe needs timeout, getent, and sha256sum, and host %s (%s) lacks %s\n' "$(uname -n)" "$(uname -s)" "$lacks"
    echo '@@prism@@ end 3'
    exit 3
  fi
  user=$(id -un)
  home=$(getent passwd "$user" | LC_ALL=C cut -d: -f6)
  fact host "$(uname -n)"
  fact user "$user"
  fact home "$home"
  fact uname "$(uname -s)" "$(uname -m)"
  # LC_ALL=C, so the login shell's locale never translates the version line.
  { LC_ALL=C ldd --version 2>&1 || true; } | head -n 2 | prefixed ldd
  for loader in /lib/ld-musl-*; do
    if [ -x "$loader" ]; then
      { "$loader" 2>&1 || true; } | head -n 2 | prefixed ldd
    fi
  done

  # One call per name: dash prints only the first name of `command -v a b`.
  for name in python3 python3.10 python3.11 python3.12 python3.13 python3.14; do
    if py=$(command -v "$name"); then
      python_fact path "$py"
    fi
  done
  envs=0
  if [ -r "$home/.conda/environments.txt" ]; then
    while IFS= read -r env && [ "$envs" -lt 8 ]; do
      if [ -x "$env/bin/python" ]; then
        envs=$((envs + 1))
        python_fact conda "$env/bin/python"
      fi
    done <"$home/.conda/environments.txt"
  fi
  if command -v module >/dev/null 2>&1; then
    modules | prefixed module
  fi

  rc=0
  # stderr joins stdout so a failure can be quoted. parse_probe skips any line
  # that is not a partition row. A missing sinfo is named here, since timeout(1)
  # words that failure itself, and the uutils one does not name the command.
  if command -v sinfo >/dev/null 2>&1; then
    partitions=$(timeout 10 sinfo -h -o "%P$tab%a$tab%l$tab%D$tab%G" 2>&1) || rc=$?
  else
    partitions='sinfo: not found on PATH'
    rc=127
  fi
  fact sinfo_rc "$rc"
  if [ "$rc" -ne 0 ]; then
    fact sinfo_stderr "$(printf '%s\n' "$partitions" | head -n 1)"
  else
    if [ -n "$partitions" ]; then
      printf '%s\n' "$partitions" | prefixed partition
    fi
    config=$(timeout 10 scontrol show config 2>/dev/null) || true
    printf '%s\n' "$config" | LC_ALL=C awk -v t="$tab" '
      $1 ~ /^(ClusterName|MinJobAge|SLURM_VERSION)$/ {
        value = $0; sub(/^[^=]*= */, "", value); print "config" t $1 t value
      }'
    cluster=$(printf '%s\n' "$config" | LC_ALL=C awk '$1 == "ClusterName" { print $3 }')
    # A stopped slurmdbd can hang sacctmgr, so each call has its own cap.
    rc=0
    assoc=$(timeout 10 sacctmgr -nP show assoc user="$user" \
      ${cluster:+"cluster=$cluster"} format=Account,Partition,QOS,DefaultQOS \
      2>/dev/null) || rc=$?
    fact assoc_rc "$rc"
    if [ -n "$assoc" ]; then
      printf '%s\n' "$assoc" | prefixed assoc
    fi
    rc=0
    account=$(timeout 10 sacctmgr -nP show user "$user" format=DefaultAccount \
      2>/dev/null) || rc=$?
    fact user_rc "$rc"
    if [ -n "$account" ]; then
      printf '%s\n' "$account" | prefixed default_account
    fi
    # A listing that fails prints its status and no rows, so a partial or empty
    # one never reads as complete, here and for findmnt and nvidia-smi below.
    rc=0
    nodes=$(timeout 10 scontrol -o show node 2>/dev/null) || rc=$?
    fact node_rc "$rc"
    if [ "$rc" -eq 0 ]; then
      printf '%s\n' "$nodes" | LC_ALL=C awk -v t="$tab" '{
        arch = ""; parts = ""
        for (i = 1; i <= NF; i++) {
          if ($i ~ /^Arch=/) arch = substr($i, 6)
          if ($i ~ /^Partitions=/) parts = substr($i, 12)
        }
        n = split(parts, names, ",")
        for (j = 1; j <= n; j++) if (arch != "") print "node_arch" t names[j] t arch
      }' | LC_ALL=C sort -u
    fi
  fi

  for tool in base64 tar fio git nvidia-smi qsub flux bsub; do
    if command -v "$tool" >/dev/null 2>&1; then
      fact tool "$tool"
    fi
  done
  if command -v findmnt >/dev/null 2>&1; then
    rc=0
    mounts=$(findmnt -rn -o TARGET,FSTYPE,SOURCE 2>/dev/null) || rc=$?
    fact findmnt_rc "$rc"
    if [ "$rc" -eq 0 ] && [ -n "$mounts" ]; then
      printf '%s\n' "$mounts" | {
        while IFS= read -r mount; do
          fact mount "$mount"
          mount_space "${mount%% *}" &
        done
        wait
      }
    fi
  else
    fact mounts_unknown findmnt
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    rc=0
    gpus=$(timeout 10 nvidia-smi -L 2>/dev/null) || rc=$?
    fact gpu_rc "$rc"
    if [ "$rc" -eq 0 ] && [ -n "$gpus" ]; then
      printf '%s\n' "$gpus" | prefixed gpu
    fi
  fi
  if [ -n "${SCRATCH:-}" ]; then
    fact env SCRATCH "$SCRATCH"
  fi
  if [ -n "${TMPDIR:-}" ]; then
    fact env TMPDIR "$TMPDIR"
  fi

  fact roundtrip_sha256 "$(printf '%s\n' "$1" | base64 -d | sha256sum | cut -d ' ' -f 1)"
  printf '%s\n' "$1" | base64 -d | base64 | prefixed roundtrip
  echo '@@prism@@ end 0'
}

# The script itself arrives on stdin, so no command may read it.
main "$@" </dev/null
