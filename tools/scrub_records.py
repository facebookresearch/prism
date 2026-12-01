# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Rewrite host names, target paths, mount sources, IP addresses, mount owner ids,
Lustre filesystem names and client instances, Slurm job ids, container ids, the
nodes' kernels and CPU models, the tool's interpreter and kernel, and the paths and
version lines of the tools each node identified in real run records, their side
files, and CPU policy readings to neutral placeholders, so records from a private
cluster can ship as test fixtures. Every measured number stays as it was.

Usage, with the PRISM that wrote the records installed, since the scrub reads them
with its models: `python tools/scrub_records.py [--plan PLAN] [--rules FILE]
[--denylist FILE] OUT RECORD...` writes `OUT/<run_id>.json`, each side file that a
record lists and that sits beside it, scrubbed the same way, at its path under
`OUT`, with its new sha256 in the record, and each plan, renamed the same way, as
`OUT/plan-<stem>.yaml`. `--dir OUT DIR` reads DIR as a campaign dir: it scrubs
every record of `DIR/records` into `OUT/records`, refuses a side file that is
missing or does not match its sha256, and writes each CPU policy reading of
`DIR/policy` under `OUT/policy`, so OUT has DIR's layout. `--rules` replaces, after
the renames, each match of the regex of each `regex<TAB>replacement` line of its
file, for a site's own names, and `--denylist` refuses output that a line of a
leak scan denylist matches. OUT must be absent or empty. The tool prints a JSON
report of what it wrote and dropped, or exits 2 with `scrub_records.py: <message>`,
or 1 with the leak scan's document, and writes nothing.

A side file that a record lists and the tool does not write, one missing beside
the record or, without `--dir`, one whose bytes do not match the sha256 it lists,
keeps its entry and the source's digest, and `omitted-side-files.txt` beside the
written records lists its path, one per line after `#` comment lines, so a reader
can tell a file left out on purpose from a lost one.
"""

import argparse
import gzip
import hashlib
import ipaddress
import json
import os
import re
import secrets
import shutil
import sys
import zlib
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import count, islice
from pathlib import Path, PurePosixPath
from typing import Any, Final, Literal

import yaml
from leakscan import load_denylist, scan

from prism_bench.errors import PrismError, yaml_loader
from prism_bench.plan import QualificationPlan, expand
from prism_bench.plan.expand import load_plan
from prism_bench.record import RanksFile, RunRecord
from prism_bench.remote.policy import PolicyReading, reading_path

# Four parts of a longer dotted name, such as an SNMP OID or the version line
# `git version 2.43.0.1.vendor1`, are no address there. The same four parts
# alone elsewhere are one, and the rename reaches every copy, so an address that
# also starts an rpcbind address such as `10.0.0.1.8.1` never ships.
IPV4 = re.compile(r"(?<!\d\.)\b\d{1,3}(?:\.\d{1,3}){3}\b(?!\.\w)")
# A module or Lustre client version such as `2.15.4.1` is no address anywhere.
VERSION = re.compile(r'version":\s*"(\d{1,3}(?:\.\d{1,3}){3})"')
# An address that a dot and a digit follow is the `::ffff:10` head of an
# IPv4-mapped address, whose IPv4 part IPV4 finds, or an rpcbind address such as
# `fd00::5.8.1`, which the rename reaches only when the address also appears alone.
IPV6 = re.compile(
    r"(?<![\w:])(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}(?![\w:]|\.\d)", re.IGNORECASE
)
DOC_V4 = ipaddress.ip_network("192.0.2.0/24")
DOC_V6 = ipaddress.ip_network("2001:db8::/32")
# At most three parts, so a version line's number is never an IPv4 address.
DOTTED = re.compile(r"\d+(?:\.\d+){1,2}")
# FUSE mounts such as sshfs record the mounting user's uid and gid as options.
OWNER_IDS = ("user_id", "group_id")
NEUTRAL_ID = "1000"
# The leftover check of `scrub` finds an original inside a placeholder too, so tool
# placeholders sit where no system path does: `/usr/bin/git` would hold `/bin/git`.
TOOLS = "/opt/tools"
# A Slurm job's cgroup path part, as in `slurmstepd.scope/job_4242/step_0`. Slurm
# writes no leading zero, so a placeholder `job_0N` is never a job's own id.
SLURM_JOB = re.compile(r"(?<!\w)job_\d+(?!\w)")
# A Lustre client's lock namespace or metadata client, `<fsname>-MDT0000-mdc-<id>`
# or `<fsname>-OST000a-osc-<id>`, as a JSON key or string.
LUSTRE_DEVICE = re.compile(r'"(\w{1,8})-(?:MDT|OST)[0-9a-fA-F]{4}')
# The client counters of a node whose keys are Lustre device names.
LUSTRE_KEYED = ("ldlm", "mdc_max_rpcs_in_flight")
# A node fact that names the kernel build or CPU model, other than a placeholder
# or the /proc file that `sources` names.
NODE_FACT = re.compile(r'"(kernel|cpu_model)":\s*"(?!/|kernel-\d+"|cpu-model-\d+")')
# The client instance that ends a Lustre device name, a kernel address, as
# `ffff9b3c7e2d5000` in `<fsname>-OST0001-osc-ffff9b3c7e2d5000`.
LUSTRE_CLIENT = re.compile(r"-(?:MDT|OST)[0-9a-fA-F]{4}-[a-z]+-([0-9a-f]+)(?!\w)")
# A mount source that the scrub wrote, which names no Lustre filesystem.
SOURCE = re.compile(r"server-\d+:/export")

# The options fs/proc_namespace.c shows for every mount, and the label option of
# security modules such as SELinux.
GENERIC_OPTIONS = frozenset(
    [
        "ro",
        "rw",
        "sync",
        "dirsync",
        "mand",
        "lazytime",
        "nosuid",
        "nodev",
        "noexec",
        "noatime",
        "nodiratime",
        "relatime",
        "nosymfollow",
        "seclabel",
    ]
)
# The other option names the scrub keeps for a filesystem type, the part of
# `fs_type` before its first dot. A type with no list keeps only the generic
# options. NFS: fs/nfs/fs_context.c and fs/nfs/super.c (nfs_show_mount_options)
# of Linux 6.16. Lustre: the client options that ll_options parses and
# ll_show_options shows, the ll_sbi_flags_name entries before
# LL_SBI_NUM_MOUNT_OPT in lustre/llite/llite_lib.c at tag v2_15_6. FUSE:
# fuse_show_options in fs/fuse/inode.c.
# The local filesystems: only what the beds of tools/testbeds.sh show, so an
# option the beds never set, such as tmpfs `mode`, is dropped and reported. An
# option outside these, such as one of an out-of-tree NFS client, can name whose
# storage it is, and an `x-` option is for userspace helpers (mount(8)) and can
# hold any site word.
NFS_OPTIONS = frozenset(
    [
        "ac",
        "acdirmax",
        "acdirmin",
        "acl",
        "acregmax",
        "acregmin",
        "addr",
        "alignwrite",
        "bsize",
        "cert_serial",
        "clientaddr",
        "cto",
        "dtsize",
        "fatal_neterrors",
        "fsc",
        "hard",
        "local_lock",
        "lock",
        "lookupcache",
        "max_connect",
        "migration",
        "mountaddr",
        "mounthost",
        "mountport",
        "mountproto",
        "mountvers",
        "namlen",
        "nconnect",
        "noac",
        "noacl",
        "noalignwrite",
        "nocto",
        "nofsc",
        "nolock",
        "nomigration",
        "noposix",
        "nordirplus",
        "noresvport",
        "nosharecache",
        "notrunkdiscovery",
        "port",
        "posix",
        "privkey_serial",
        "proto",
        "rdirplus",
        "resvport",
        "retrans",
        "retry",
        "rsize",
        "sec",
        "sharecache",
        "soft",
        "softerr",
        "softreval",
        "source",
        "timeo",
        "trunkdiscovery",
        "vers",
        "write",
        "wsize",
        "xprtsec",
    ]
)
UPSTREAM_OPTIONS: Final[dict[str, frozenset[str]]] = {
    "nfs": NFS_OPTIONS,
    "nfs4": NFS_OPTIONS,
    "lustre": frozenset(
        [
            "32bitapi",
            "always_ping",
            "checksum",
            "encrypt",
            "flock",
            "foreign_symlink",
            "lazystatfs",
            "localflock",
            "lruresize",
            "nochecksum",
            "noencrypt",
            "noflock",
            "nolazystatfs",
            "nolock",
            "nolruresize",
            "nouser_fid2path",
            "nouser_xattr",
            "noverbose",
            "test_dummy_encryption",
            "user_fid2path",
            "user_xattr",
            "verbose",
        ]
    ),
    "fuse": frozenset(
        [
            "user_id",
            "group_id",
            "default_permissions",
            "allow_other",
            "max_read",
            "blksize",
        ]
    ),
    "btrfs": frozenset(
        ["compress-force", "discard", "space_cache", "ssd", "subvol", "subvolid"]
    ),
    "xfs": frozenset(["attr2", "inode64", "logbsize", "logbufs", "noquota"]),
    "tmpfs": frozenset(["huge", "inode64", "size"]),
}

# A host name of three or more labels whose last is letters only, outside a path
# component and a longer dotted name, so `r1.log`, `swarm.board`,
# `/mnt/c1/a.tar.gz`, and `prism_bench.storage.cache.prepare` never match, but a
# host that ends a sentence does.
HOST = re.compile(
    r"(?<![\w.-])(?<![^/]/)(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.){2,}[a-z]{2,63}(?![\w-]|\.\w)",
    re.IGNORECASE,
)
# Hosts of three labels that name public package indexes, and the first labels of
# the modules of the standard library and of PRISM's dependencies and extras, so
# `json.decoder.JSONDecodeError` is no host.
PUBLIC_HOSTS = frozenset(
    [
        "files.pythonhosted.org",
        "conda.anaconda.org",
        "repo.anaconda.com",
        "download.pytorch.org",
    ]
)
MODULES = sys.stdlib_module_names | {"pydantic", "yaml", "torch", "numpy", "fsspec"}
# An absolute path, not the path part of a URL, of a `server-0:/export` source, of
# a `${VAR}/x` template, or of a home path such as `~/prism-work`.
PATH = re.compile(r"(?<![\w./:}~])/(?:[\w.-]+/)*[\w.-]+")
# The placeholders and the system trees that every Linux host shares.
SHARED_PATHS = (
    "/mnt/",
    "/opt/venv/",
    f"{TOOLS}/",
    "/proc/",
    "/sys/",
    "/dev/",
    "/usr/",
    "/bin/",
    "/etc/",
)
# A 64-bit kernel address standing alone, so a longer digest that holds one is none.
KERNEL_ADDRESS = re.compile(r"(?<![0-9a-f])ffff[0-9a-f]{12}(?![0-9a-f])")

Policy = Literal["keep", "check"]
"""What the leak check of `scrub` does with a record field: `keep` a string PRISM
makes itself, such as an id, a digest, a name from a fixed set, or a time, and
`check` a string that a node, a filesystem, or the user gave, for a host name, a
path, or a kernel address that no rename replaced."""

FIELD_POLICY: Final[dict[str, Policy]] = {
    "cache.missing_first": "check",
    "cache.residency_unknown": "check",
    "client_idle_use[].op_counts.*": "keep",
    "data_pattern": "keep",
    "error.message": "check",
    "failed_phase.client[].calls.*": "keep",
    "failed_phase.client[].ldlm.*": "check",
    "failed_phase.client[].llite.*": "keep",
    "failed_phase.client[].llite_unreadable": "check",
    "failed_phase.client[].mdc_max_rpcs_in_flight.*": "check",
    "failed_phase.mount_state[].events.*": "keep",
    "failed_phase.mount_state[].osc.*": "check",
    "failed_phase.mount_state[].state_calls.*": "keep",
    "failed_phase.mount_state[].transports[].proto": "keep",
    "failed_phase.mount_state[].unread.*": "check",
    "failed_phase.name": "keep",
    "failed_phase.node_counters[].memory_cgroup.cgroup": "check",
    "failed_phase.node_counters[].memory_cgroup.memory_events.*": "keep",
    "failed_phase.node_counters[].net.*": "check",
    "failed_phase.node_counters[].netns": "check",
    "failed_phase.node_counters[].unread.*": "check",
    "finished_at": "keep",
    "job_id": "keep",
    "neighbor.params": "check",
    "neighbor.scenario": "keep",
    "neighbor.target": "check",
    "neighbor.target[]": "check",
    "node_facts[].cpu_model": "check",
    "node_facts[].kernel": "check",
    "node_facts[].libc": "check",
    "node_facts[].modules.*": "keep",
    "node_facts[].modules.*.srcversion": "keep",
    "node_facts[].modules.*.version": "check",
    "node_facts[].mounts[].capabilities.facts.*.errno": "keep",
    "node_facts[].mounts[].capabilities.facts.*.note": "check",
    "node_facts[].mounts[].capabilities.left": "check",
    "node_facts[].mounts[].effective_options.*": "check",
    "node_facts[].mounts[].lustre_version": "check",
    "node_facts[].mounts[].options.*": "check",
    "node_facts[].mounts[].source": "check",
    "node_facts[].nic_speeds_mbps.*": "check",
    "node_facts[].tool_path": "check",
    "node_facts[].tools[].error": "check",
    "node_facts[].tools[].fs_type": "keep",
    "node_facts[].tools[].name": "keep",
    "node_facts[].tools[].path": "check",
    "node_facts[].tools[].real": "check",
    "node_facts[].tools[].sha256": "keep",
    "node_facts[].tools[].version": "check",
    "node_facts[].tools_digest": "keep",
    "params": "check",
    "phases[].cache.missing_first": "check",
    "phases[].cache.residency_unknown": "check",
    "phases[].child.exit_codes.*": "keep",
    "phases[].child.io_unknown": "check",
    "phases[].client[].calls.*": "keep",
    "phases[].client[].ldlm.*": "check",
    "phases[].client[].llite.*": "keep",
    "phases[].client[].llite_unreadable": "check",
    "phases[].client[].mdc_max_rpcs_in_flight.*": "check",
    "phases[].directions.*.latency.histogram.counts.*": "keep",
    "phases[].errno_counts.*": "keep",
    "phases[].hazards.append.witness.*": "check",
    "phases[].hazards.leftovers.witness": "check",
    "phases[].hazards.lock_wait.lock": "check",
    "phases[].hazards.lock_wait.witness": "check",
    "phases[].hazards.segments.delay_censored[]": "keep",
    "phases[].hazards.stale_read.delay_censored[]": "keep",
    "phases[].hazards.stale_read.method": "keep",
    "phases[].hazards.stale_read.witness": "check",
    "phases[].intervals.errors.*": "keep",
    "phases[].latency.histogram.counts.*": "keep",
    "phases[].mount_state[].events.*": "keep",
    "phases[].mount_state[].osc.*": "check",
    "phases[].mount_state[].state_calls.*": "keep",
    "phases[].mount_state[].transports[].proto": "keep",
    "phases[].mount_state[].unread.*": "check",
    "phases[].name": "keep",
    "phases[].node_counters[].memory_cgroup.cgroup": "check",
    "phases[].node_counters[].memory_cgroup.memory_events.*": "keep",
    "phases[].node_counters[].net.*": "check",
    "phases[].node_counters[].netns": "check",
    "phases[].node_counters[].unread.*": "check",
    "phases[].onset_latency.histogram.counts.*": "keep",
    "phases[].slow_ops[].errno": "keep",
    "phases[].slow_ops[].path": "check",
    "phases[].slow_ops[].started_at": "keep",
    "phases[].started_at": "keep",
    "phases[].window": "keep",
    "ranks.node_hosts[]": "check",
    "ranks.node_names[]": "check",
    "ranks.nodes[]": "check",
    "run_id": "keep",
    "scenario": "keep",
    "semantics[].calls.*": "keep",
    "semantics[].example": "check",
    "semantics[].faults.*": "keep",
    "semantics[].misses.*": "keep",
    "side_files[].path": "keep",
    "side_files[].sha256": "keep",
    "started_at": "keep",
    "target.fs_type": "keep",
    "target.mount_options.*": "check",
    "target.mount_source": "check",
    "target.path": "check",
    "target.path_template": "check",
    "target_list[]": "check",
    "targets[].fs_type": "keep",
    "targets[].mount_options.*": "check",
    "targets[].mount_source": "check",
    "targets[].path": "check",
    "targets[].path_template": "check",
    "tool.bundle_digest": "keep",
    "tool.platform": "check",
    "tool.python": "check",
    "tool.source_digest": "keep",
    "tool.torch_version": "keep",
    "tool.version": "keep",
    "workload.op_unit": "keep",
    "workload.param_scale.*": "keep",
    "workload.phase_op_unit.*": "keep",
    "writeback_errors[].errno": "keep",
    "writeback_errors[].path": "check",
}
"""The `Policy` of every string a record can hold, keyed by its path: field names
joined by dots, `[]` after a list, and `*` for the keys and values of a map. An
untyped field such as `params` covers every string and key under it."""
CHECKED = [path for path, policy in FIELD_POLICY.items() if policy == "check"]
# The fields of a CPU policy reading, as `FIELD_POLICY` keys, that a collector or
# its host writes freely. A level's path is no file path but a cgroup's place in
# the kernel's hierarchy, which the path check would refuse every time.
READING_FIELDS = ("detail", "doc.identity", "doc.stability_source")
# An identity value that names a container or pod, such as a container id, a pod
# uid, or `cgroup:[4026532511]`: 8 characters or more with a letter and a digit.
# The rename reaches every file, so a value that is a word such as `docker`, an
# architecture such as `aarch64`, or a number in quotes stays, since renaming it
# would change a record's params, its messages, or its numbers.
CONTAINER_ID = re.compile(r"(?=.*[a-z])(?=.*\d).{8,}", re.IGNORECASE)
Rule = tuple[re.Pattern[str], str]
"""One line of a `--rules` file: a regex and its replacement, which may name the
regex's groups as `re.sub` reads them."""
# The file beside the written records that lists the side files they name and
# OUT lacks.
OMITTED = "omitted-side-files.txt"


def placeholders(
    records: Sequence[dict[str, Any]],
    texts: Iterable[str] = (),
    readings: Sequence[dict[str, Any]] = (),
) -> dict[str, str]:
    """Return `{original: placeholder}` for every private string of `records`, of
    `texts`, the text of their side files, plans, and CPU policy readings, and of
    `readings`, those readings.

    Hosts, the scheduler's node names, and the nodes of `readings` become
    `host-NN`, numbered in sorted order so `ranks.nodes` stays sorted, and network
    mount sources `server-N:/export`. Each string of a reading document's
    `identity` that `CONTAINER_ID` matches and that is no host becomes `ctr-N`,
    one per value across `readings`, so two readings of one container still
    compare equal. Each other IP address of any string becomes a
    `192.0.2.N` or `2001:db8::N` that no string holds, from the documentation
    ranges of RFC 5737 and RFC 3849, unless it is in those ranges, a loopback,
    unspecified, the value of a `version` field anywhere, touched by a word
    character, or only ever inside a longer dotted name, such as an rpcbind
    address. A target's `path_template` and `path` both become
    `/mnt/<last component of path>`, the interpreter `/opt/venv/bin/python`, and
    the platform `Linux-<machine>`. Each Lustre filesystem name, of a `lustre`
    target's `<nids>:/<fsname>` source or of a client counter keyed by Lustre
    device, such as `<fsname>-MDT0000-mdc-<id>`,
    becomes `lustreN`, each client instance `<id>` `clientN`, each Slurm job's
    `job_<id>` `job_0N`, and each node's kernel and CPU model `kernel-N` and
    `cpu-model-N`. A node's `tool_path` becomes `/opt/tools`, each tool's `path`
    `/opt/tools/<tool name>` and its `real` `/opt/tools/real/<file name>` unless
    either is the interpreter, and its version line, which can name a build host or
    a vendor, `<name> <first dotted number>`, such as `git 2.43.0`, with at most
    three parts of the number. A host, mount source, Lustre filesystem name, job,
    kernel, CPU model, or identity already in the form of its placeholder, such
    as `host-02` or `kernel-1`, keeps its number, and the others take the numbers
    that none holds, so a scrubbed record scrubs to itself, alone or with others.
    Raises `ValueError` when two targets with distinct templates get the same
    path, since that would merge their cells, or when 192.0.2.0/24 has too few
    free addresses for the IPv4 addresses of the records.
    """
    hosts: set[str] = set()
    sources: set[str] = set()
    fsnames: set[str] = set()
    kernels: set[str] = set()
    cpus: set[str] = set()
    identities: set[str] = set()
    names: dict[str, str] = {}
    owner: dict[str, str] = {}
    for reading in readings:
        hosts.add(reading["node"])
        if reading["doc"]:
            identity = reading["doc"]["identity"].values()
            identities.update(
                v for v in identity if isinstance(v, str) and CONTAINER_ID.fullmatch(v)
            )
    for r in records:
        hosts.update(r["ranks"]["nodes"], r["ranks"].get("node_names", []))
        for t in [r["target"], *(r.get("targets") or [])]:
            path = f"/mnt/{PurePosixPath(t['path']).name}"
            if owner.setdefault(path, t["path_template"]) != t["path_template"]:
                both = f"{owner[path]} and {t['path_template']}"
                raise ValueError(f"targets {both} would both become {path}")
            names[t["path_template"]] = names[t["path"]] = path
            if ":" in t["mount_source"]:
                sources.add(t["mount_source"])
            lustre = t.get("fs_type") == "lustre" and ":/" in t["mount_source"]
            if lustre and not SOURCE.fullmatch(t["mount_source"]):
                fsnames.add(t["mount_source"].rpartition(":/")[2].partition("/")[0])
        for phase in r.get("phases") or []:
            for c in phase.get("client") or []:
                for key in LUSTRE_KEYED:
                    fsnames.update(
                        k.split("-")[0] for k in c.get(key) or {} if "-" in k
                    )
        tool = r["tool"]
        names[tool["python"]] = "/opt/venv/bin/python"
        names[tool["platform"]] = "Linux-" + tool["platform"].rsplit("-", 1)[-1]
        for facts in r.get("node_facts") or []:
            kernels.update([facts["kernel"]] if facts.get("kernel") else [])
            cpus.update([facts["cpu_model"]] if facts.get("cpu_model") else [])
            if facts.get("tool_path"):
                names[facts["tool_path"]] = TOOLS
            for t in facts.get("tools", []):
                # The python tool is often the interpreter itself, which keeps the
                # interpreter's placeholder.
                if t["path"]:
                    names.setdefault(t["path"], f"{TOOLS}/{t['name']}")
                if t["real"]:
                    real = PurePosixPath(t["real"]).name
                    names.setdefault(t["real"], f"{TOOLS}/real/{real}")
                if t["version"]:
                    dotted = DOTTED.search(t["version"])
                    name = t["name"]
                    names[t["version"]] = f"{name} {dotted[0]}" if dotted else name
    text = "\n".join([json.dumps(records), *texts])
    fsnames.update(LUSTRE_DEVICE.findall(text))
    jobs = sorted(set(SLURM_JOB.findall(text)), key=lambda j: int(j[4:]))
    width = max(2, len(str(len(hosts))))
    names |= numbered_from(sorted(hosts), f"host-{{:0{width}d}}", 0)
    names |= numbered_from(sorted(sources), "server-{}:/export", 0)
    versions = set(VERSION.findall(text))
    names |= numbered(set(IPV4.findall(text)) - versions - hosts, DOC_V4)
    names |= numbered(set(IPV6.findall(text)) - hosts, DOC_V6)
    clients = sorted(set(LUSTRE_CLIENT.findall(text)))
    names |= {c: f"client{i}" for i, c in enumerate(clients)}
    names |= numbered_from(sorted(fsnames - {""}), "lustre{}", 0)
    names |= numbered_from(jobs, "job_0{}", 1)
    names |= numbered_from(sorted(kernels), "kernel-{}", 1)
    names |= numbered_from(sorted(cpus), "cpu-model-{}", 1)
    names |= numbered_from(sorted(identities - hosts), "ctr-{}", 0)
    return names


def numbered_from(originals: list[str], form: str, start: int) -> dict[str, str]:
    """Return `{original: form.format(n)}` for each of `originals`, where an
    original already of that form keeps itself and the others take the numbers
    from `start` that no such original holds, in their order."""
    prefix, _, rest = form.partition("{")
    pattern = re.compile(
        rf"{re.escape(prefix)}(\d+){re.escape(rest.partition('}')[2])}"
    )
    held = {o: m for o in originals if (m := pattern.fullmatch(o))}
    taken = {int(m[1]) for m in held.values()}
    free = (n for n in count(start) if n not in taken)
    return {o: o if o in held else form.format(next(free)) for o in originals}


def numbered(
    tokens: Iterable[str], network: ipaddress.IPv4Network | ipaddress.IPv6Network
) -> dict[str, str]:
    """Return `{token: placeholder}` for each of `tokens` that is an IP address
    outside `network`, the loopbacks, and the unspecified address, sorted as
    text, given the host addresses of `network` that no token holds in address
    order. Raises `ValueError` when `network` has too few of them."""
    parsed = {}
    for token in set(tokens):
        try:
            parsed[token] = ipaddress.ip_address(token)
        except ValueError:
            continue
    held = set(parsed.values())
    private = sorted(
        (a for a in held if not (a in network or a.is_loopback or a.is_unspecified)),
        key=str,
    )
    free = (a for a in network.hosts() if a not in held)
    spare = list(islice(free, len(private)))
    if len(spare) < len(private):
        raise ValueError(
            f"the records hold {len(private)} addresses outside {network}, over the"
            f" {len(spare)} free in it"
        )
    placeholder = dict(zip(private, spare))
    return {t: str(placeholder[a]) for t, a in parsed.items() if a in placeholder}


def scrub(
    records: Sequence[dict[str, Any]],
    names: dict[str, str] | None = None,
    rules: Sequence[Rule] = (),
) -> list[dict[str, Any]]:
    """Return `records` with every string from `names`, by default `placeholders`
    of `records`, replaced wherever it appears, inside error messages, semantics
    examples, and client counter keys too, then each match of a regex of
    `rules` replaced, and the `user_id` and `group_id` mount options of each
    target and of each node's mount of it set to `1000`. Other mount options
    stay, and `scrub_files` drops them before it calls this. The longest
    original wins where two overlap, so a mount source goes before its path,
    and a name matches only where no word character touches it, so host `n1`
    never renames part of `n10`. Raises `ValueError` when the renames break the
    JSON of a record, when `check_left` finds a private string left in the result, such as a path
    followed by `_old`, or `check_fields` a host name, a path, or a kernel
    address that no rename replaced, so a missed rename never ships.
    """
    names = placeholders(records) if names is None else names
    rename = renamer(names, rules)
    # Unescaped, so a name such as `/scratch/josé` matches the text that holds it.
    out = [
        parse_renamed(rename(json.dumps(r, ensure_ascii=False)), r["run_id"])
        for r in records
    ]
    neutral_owners(m for r in out for m in option_maps(r))
    check_left(names, json.dumps(out, ensure_ascii=False))
    for r in out:
        check_fields(r, CHECKED, r["run_id"])
    return out


def renamer(names: dict[str, str], rules: Sequence[Rule]) -> Callable[[str], str]:
    """Return the function that replaces every original of `names` in a text, by
    the rules `scrub` states, then each match of a regex of `rules`."""
    alternatives = sorted((re.escape(n) for n in names), key=len, reverse=True)
    pattern = re.compile(rf"(?<!\w)(?:{'|'.join(alternatives)})(?!\w)")

    def rename(text: str) -> str:
        text = pattern.sub(lambda m: names[m.group()], text)
        for regex, replacement in rules:
            text = regex.sub(replacement, text)
        return text

    return rename


def parse_renamed(text: str, where: str) -> Any:
    """Return the JSON value of `text`, the renamed text of `where`. Raises
    `ValueError` naming `where` when the renames broke its JSON, as a host named
    like a number, such as `1`, does where that number stands alone."""
    try:
        return json.loads(text)
    except ValueError as err:
        raise ValueError(f"the renames broke the JSON of {where}: {err}") from None


def check_left(names: dict[str, str], text: str, where: str = "the records") -> None:
    """Raise `ValueError` naming `where` when `text` holds an original of `names`,
    a Slurm `job_<id>`, a Lustre device name of a filesystem or of a client
    instance, or a node's kernel or CPU model that is not a placeholder. An
    original already in placeholder form, such as `/mnt/c1`, is not a leak."""
    kept = set(names.values())
    left = {n for n, p in names.items() if n != p and n in text}
    left |= {j for j in SLURM_JOB.findall(text) if j not in kept}
    left |= {f for f in LUSTRE_DEVICE.findall(text) if f not in kept}
    left |= set(LUSTRE_CLIENT.findall(text))
    left |= {f"a {m.group(1)} fact" for m in NODE_FACT.finditer(text)}
    if left:
        raise ValueError(f"the scrub left {', '.join(sorted(left))} in {where}")


def check_fields(doc: Any, paths: Iterable[str], where: str) -> None:
    """Raise `ValueError` naming the first host name, path, or kernel address in a
    field of `doc` at one of `paths`, with the field's path and `where`. A
    public host, a host whose first label is a Python module outside a URL or
    `user@host`, and a path under `SHARED_PATHS` pass."""
    for path in paths:
        for text in field_strings(doc, path):
            if leak := next(leaks(text), None):
                raise ValueError(
                    f"the scrub left {' '.join(leak)} in {path} of {where}"
                )


def field_strings(doc: Any, path: str) -> Iterator[str]:
    """Yield the strings at `path`, a `FIELD_POLICY` key, of `doc`, and at the end
    of `path` every string and key under it."""
    head, _, rest = path.partition(".")
    head = head.removesuffix("[]")
    if isinstance(doc, str) and not path:
        yield doc
    elif isinstance(doc, list):
        for item in doc:
            yield from field_strings(item, path)
    elif isinstance(doc, dict):
        if head in ("", "*"):
            for key, value in doc.items():
                yield key
                yield from field_strings(value, rest)
        elif head in doc:
            yield from field_strings(doc[head], rest)


def leaks(text: str) -> Iterator[tuple[str, str]]:
    """Yield each `(kind, string)` of `text` that the scrub refuses in a `check`
    field or a written file."""
    for m in HOST.finditer(text):
        host = m.group()
        # The host of a URL or of `user@host` is never a module path.
        address = text[: m.start()].endswith(("//", "@"))
        module = host.partition(".")[0] in MODULES and not address
        if host.lower() not in PUBLIC_HOSTS and not module:
            yield "host name", host
    for m in PATH.finditer(text):
        if not f"{m.group()}/".startswith(SHARED_PATHS):
            yield "path", m.group()
    for m in KERNEL_ADDRESS.finditer(text):
        yield "kernel address", m.group()


def drop_options(maps: Iterable[tuple[str, dict[str, str]]]) -> dict[str, list[str]]:
    """Remove from each `(filesystem type, mount options)` of `maps`, in place,
    each option whose name is neither in `GENERIC_OPTIONS` nor in
    `UPSTREAM_OPTIONS` for the type, and return the names removed, sorted, by
    filesystem type."""
    dropped: dict[str, set[str]] = {}
    for fs_type, options in maps:
        known = UPSTREAM_OPTIONS.get(fs_type.partition(".")[0], frozenset())
        for name in options.keys() - GENERIC_OPTIONS - known:
            del options[name]
            dropped.setdefault(fs_type, set()).add(name)
    return {fs_type: sorted(names) for fs_type, names in sorted(dropped.items())}


def neutral_owners(maps: Iterable[tuple[str, dict[str, str]]]) -> None:
    """Set the `user_id` and `group_id` options in each options map of `maps` to
    `1000`, in place."""
    for _, options in maps:
        for key in OWNER_IDS:
            if key in options:
                options[key] = NEUTRAL_ID


def option_maps(record: dict[str, Any]) -> Iterator[tuple[str, dict[str, str]]]:
    """Yield the filesystem type and the mount options of each target of `record`
    and of each node's mount of it, its `effective_options` included."""
    for t in [record["target"], *(record.get("targets") or [])]:
        yield t["fs_type"], t["mount_options"]
    targets = record.get("targets") or [record["target"]]
    for facts in record.get("node_facts") or []:
        for t, mount in zip(targets, facts["mounts"]):
            if mount:
                yield t["fs_type"], mount["options"]
                yield t["fs_type"], mount.get("effective_options") or {}


def mount_maps(doc: Any) -> Iterator[tuple[str, dict[str, str]]]:
    """Yield the `fs_type` and `mount_options` of each map in `doc`, a raw side
    file, that holds mount options, as the root mounts of `agent.session` do."""
    if isinstance(doc, list):
        for item in doc:
            yield from mount_maps(item)
    elif isinstance(doc, dict):
        if "mount_options" in doc:
            yield doc["fs_type"], doc["mount_options"]
        for value in doc.values():
            yield from mount_maps(value)


def scrub_files(
    paths: Sequence[Path],
    plans: Sequence[Path],
    rules: Sequence[Rule],
    campaign: Path | None,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Return the bytes of each file `main` writes, by its path under OUT, and the
    report it prints, for the records at `paths` and the plans at `plans`. With
    `campaign`, the dir that holds the records in `records`, as `--dir` names
    it, every side file that a record lists must be there and match its sha256,
    the records and side files go under `records/`, and the CPU policy readings
    of the campaign's `policy` dir, each `<job_id>/<node>/<name>.json`, go
    under `policy/`. Without `campaign`, a listed side file that is missing or
    does not match its sha256 is left out, and `OMITTED` beside the records
    lists each such path.

    `drop_options` runs over the records and the `mount_maps` of their side
    files before `placeholders`, so a dropped option's address takes no
    placeholder, and those side files' owner ids become `1000` as the records'
    do. `placeholders` reads the plans and readings too, so an address that
    only a plan holds is renamed. A record whose job id a plan expands to gets
    the id that the renamed plan expands to at the same place, and so does a
    reading of that job, which goes where `reading_path` puts its job, node,
    attempt, and `when`. A ranks side file is read and written gzipped, with no
    time in its header, and one whose JSON the scrub leaves as it was keeps its
    bytes unless its header sets a flag or holds a time,
    so a second scrub writes the same bytes on any host, and each record lists
    the sha256 of each side file as written. Raises
    `ValueError` for a file that cannot be read or is no run record, ranks
    file, or reading, a raw side file that is no JSON, a side file or reading
    whose JSON the renames broke, with `campaign` a listed side file that is
    missing or does not match its sha256, a record whose params or neighbor
    changed and whose job id no plan expands to, since the plan that ran it
    would no longer find it, a written plan or side file that `check_left` or
    `leaks` refuses, a written reading that `check_left` or `check_fields` over
    `READING_FIELDS` refuses, a scrubbed record, ranks file, or reading that is
    none, a written file that differs in more than its strings, as under a rule
    that rewrites a number, a written file that still names a dropped option as
    `name=` or as an item of a comma-separated list, and for what `scrub`
    refuses, and `PrismError` for a plan that does not load or expand.
    """
    docs = []
    for path in paths:
        try:
            doc = json.loads(path.read_text())
            RunRecord.model_validate(doc)
        except OSError as err:
            raise ValueError(f"cannot read {path}: {err.strerror}") from None
        except ValueError as err:
            raise ValueError(f"{path} is not a run record: {err}") from None
        docs.append(doc)
    under = "records/" if campaign else ""
    side_docs: dict[str, Any] = {}
    ranks: dict[str, tuple[bytes, bytes]] = {}
    omitted: list[str] = []
    for path, doc in zip(paths, docs):
        for side in doc.get("side_files") or []:
            rel, file = side["path"], path.parent / side["path"]
            if not file.is_file():
                if campaign:
                    raise ValueError(
                        f"{doc['run_id']} lists side file {rel}, which is missing"
                    )
                omitted.append(rel)
                continue
            try:
                data = file.read_bytes()
            except OSError as err:
                raise ValueError(f"cannot read {file}: {err.strerror}") from None
            if hashlib.sha256(data).hexdigest() != side["sha256"]:
                if campaign:
                    raise ValueError(
                        f"{rel} does not match its sha256 in {doc['run_id']}"
                    )
                # A report reads no side file whose bytes differ from the digest
                # its record lists, so the scrub ships none.
                omitted.append(rel)
                continue
            if side["kind"] == "ranks":
                packed = data
                try:
                    data = gzip.decompress(data)
                    RanksFile.model_validate_json(data)
                except (OSError, EOFError, zlib.error, ValueError) as err:
                    raise ValueError(f"{file} is not a ranks file: {err}") from None
                ranks[under + rel] = (packed, data)
            try:
                side_docs[under + rel] = json.loads(data)
            except ValueError as err:
                raise ValueError(f"{file} is not JSON: {err}") from None
    readings = []
    reading_files = sorted(campaign.glob("policy/*/*/*.json")) if campaign else []
    for file in reading_files:
        try:
            reading = json.loads(file.read_bytes())
            PolicyReading.model_validate(reading)
        except OSError as err:
            raise ValueError(f"cannot read {file}: {err.strerror}") from None
        except ValueError as err:
            raise ValueError(f"{file} is not a CPU policy reading: {err}") from None
        readings.append(reading)
    side_maps = [m for doc in side_docs.values() for m in mount_maps(doc)]
    dropped = drop_options([*(m for r in docs for m in option_maps(r)), *side_maps])
    neutral_owners(side_maps)
    # Unescaped, so a name outside ASCII matches the text that holds it.
    sides = {rel: json.dumps(doc, ensure_ascii=False) for rel, doc in side_docs.items()}
    reading_texts = [json.dumps(r, ensure_ascii=False) for r in readings]
    # load_plan names a plan it cannot read, so it runs before the plain read.
    expanded = [expand(load_plan(path), require_paths=False) for path in plans]
    plan_texts = [path.read_text() for path in plans]
    names = placeholders(docs, [*sides.values(), *plan_texts, *reading_texts], readings)
    rename = renamer(names, rules)
    files = {rel: rename(text) for rel, text in sides.items()}
    job_ids: dict[str, str] = {}
    for path, old, text in zip(plans, expanded, plan_texts):
        renamed = rename(text)
        new = expand(
            QualificationPlan.model_validate(yaml.load(renamed, yaml_loader())),
            require_paths=False,
        )
        job_ids |= {a.spec.job_id: b.spec.job_id for a, b in zip(old, new)}
        files[f"plan-{path.stem}.yaml"] = renamed
    for rel, text in files.items():
        check_left(names, text, rel)
        for kind, found in leaks(text):
            raise ValueError(f"the scrub left {kind} {found} in {rel}")
    # The runner writes a raw side file as `json.dumps(doc)`, so these are its bytes.
    files |= {rel: json.dumps(parse_renamed(files[rel], rel)) for rel in sides}
    for rel in ranks:
        try:
            RanksFile.model_validate_json(files[rel])
        except ValueError as err:
            raise ValueError(f"the scrubbed {rel} is not a ranks file: {err}") from None
    blobs = {rel: files[rel].encode() for rel in sides}
    for rel, (packed, plain) in ranks.items():
        # zlib versions compress the same bytes differently, so a ranks file
        # whose JSON the scrub leaves as it was keeps its bytes, unless its
        # header sets a flag, such as a name or a comment, or holds a time.
        if blobs[rel] != plain or packed[3:8] != bytes(5):
            packed = gzip.compress(blobs[rel], mtime=0)
        blobs[rel] = packed
    sources = dict(side_docs)
    for file, reading, text in zip(reading_files, readings, reading_texts):
        after = parse_renamed(rename(text), str(file))
        after["job_id"] = job_ids.get(after["job_id"], after["job_id"])
        home = reading_path(
            Path(), after["job_id"], after["attempt"], after["node"], after["when"]
        )
        rel = home.as_posix()
        check_left(names, json.dumps(after, ensure_ascii=False), rel)
        check_fields(after, READING_FIELDS, rel)
        try:
            PolicyReading.model_validate(after)
        except ValueError as err:
            raise ValueError(
                f"the scrubbed {rel} is not a CPU policy reading: {err}"
            ) from None
        files[rel] = json.dumps(after, indent=2) + "\n"
        sources[rel] = reading
    report: dict[str, Any] = {
        "records": len(docs),
        "side_files": len(sides),
        "readings": len(readings),
        "dropped_options": dropped,
        "job_ids": {},
    }
    for before, after in zip(docs, scrub(docs, names, rules)):
        job = before["job_id"]
        # job_id_of hashes the neighbor's params as well as the job's.
        changed = any(after.get(k) != before.get(k) for k in ("params", "neighbor"))
        if job in job_ids:
            after["job_id"] = job_ids[job]
        elif job is not None and changed:
            raise ValueError(
                f"params or neighbor of {before['run_id']} changed and job {job} is"
                " in no --plan; pass the plan that ran it, which the scrub expands"
                " without a run profile"
            )
        if after["job_id"] != job:
            report["job_ids"][job] = after["job_id"]
        for side in after.get("side_files") or []:
            if (rel := under + side["path"]) in blobs:
                side["sha256"] = hashlib.sha256(blobs[rel]).hexdigest()
        # A host named like a record field, such as `status`, renames its key.
        try:
            RunRecord.model_validate(after)
        except ValueError as err:
            raise ValueError(
                f"the scrubbed {before['run_id']} is not a run record: {err}"
            ) from None
        rel = f"{under}{after['run_id']}.json"
        files[rel] = json.dumps(after, indent=2) + "\n"
        sources[rel] = before
    for rel, source in sources.items():
        if not same_shape(source, json.loads(files[rel])):
            raise ValueError(f"the scrub changed more than strings in {rel}")
    # A message can print a target's options, as a coord.visibility example does,
    # as `name=value` or as an item of a comma-separated list. The kernel starts
    # each mountinfo option field with rw or ro (fs/proc_namespace.c), so such a
    # list has two items or more. A word of the message, or the quoted key of a
    # mount whose type keeps the option, is neither.
    if dropped_names := sorted({n for fs in dropped.values() for n in fs}):
        alts = "|".join(re.escape(n) for n in dropped_names)
        # An item after a comma, or a first item or `name=` after a space.
        option = re.compile(rf'(?<=,)(?:{alts})(?![^=,"\s])|(?<!\S)(?:{alts})(?==|,\S)')
        for rel, text in files.items():
            if m := option.search(text):
                raise ValueError(f"the scrub left mount option {m.group()} in {rel}")
    if omitted:
        head = [
            "# Side files that the records here list and that are not shipped:",
            "# tools/scrub_records.py copies no side file it did not find beside",
            "# its record or whose bytes differ from its sha256.",
        ]
        files[under + OMITTED] = "\n".join([*head, *sorted(omitted)]) + "\n"
    return {rel: blobs.get(rel, text.encode()) for rel, text in files.items()}, report


def same_shape(before: Any, after: Any) -> bool:
    """Whether the JSON value `after` equals `before` in every value but its
    strings, with as many keys in each map and items in each list."""
    if isinstance(before, dict) and isinstance(after, dict):
        return len(before) == len(after) and all(
            map(same_shape, before.values(), after.values())
        )
    if isinstance(before, list) and isinstance(after, list):
        return len(before) == len(after) and all(map(same_shape, before, after))
    if isinstance(before, str):
        return isinstance(after, str)
    return type(before) is type(after) and before == after


def load_rules(path: Path) -> list[Rule]:
    """Return the `Rule` of each line of the file at `path`,
    `regex<TAB>replacement`, skipping empty and `#` lines. Raises `ValueError`
    for a line without a tab, a regex that does not compile, or a replacement
    that names a group the regex lacks, and `OSError` for a file that cannot be
    read."""
    rules = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line or line.startswith("#"):
            continue
        regex, tab, replacement = line.partition("\t")
        if not tab:
            raise ValueError(f"{path} line {number} has no tab")
        try:
            rule = re.compile(regex)
            # re.sub reads the replacement's group references before any match.
            rule.sub(replacement, "")
        except re.error as err:
            raise ValueError(f"{path} line {number}: {err}") from None
        rules.append((rule, replacement))
    return rules


def main(argv: Sequence[str] | None = None) -> int:
    """Scrub the records named on the command line, or those of the `--dir`
    campaign dir, into OUT, print the report of `scrub_files`, and return 0,
    print the leak scan's document and return 1 when `--denylist` matches a
    line, or print the reason and return 2."""
    parser = argparse.ArgumentParser(prog="scrub_records.py")
    parser.add_argument(
        "--plan",
        type=Path,
        action="append",
        default=[],
        help="a plan that ran the records, to give them the job ids of its scrub",
    )
    parser.add_argument(
        "--dir",
        action="store_true",
        help="read the one RECORD given as a campaign dir: each record of its"
        " records dir, whose side files must all be there and match their sha256,"
        " and each reading of its policy dir, written under OUT/records and"
        " OUT/policy",
    )
    parser.add_argument(
        "--rules",
        type=Path,
        metavar="FILE",
        help="a file of regex<TAB>replacement lines to apply after the renames",
    )
    parser.add_argument(
        "--denylist",
        type=Path,
        metavar="FILE",
        help="a leak scan denylist that no written line may match",
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("records", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.dir and len(args.records) > 1:
        parser.error("--dir takes one campaign dir")
    try:
        if args.out.exists() and any(args.out.iterdir()):
            raise ValueError(f"OUT {args.out} is not empty")
        rules = load_rules(args.rules) if args.rules else []
        patterns = load_denylist(args.denylist) if args.denylist else []
        records, campaign = args.records, None
        if args.dir:
            (campaign,) = args.records
            records = sorted((campaign / "records").glob("*.json"))
            if not records:
                raise ValueError(f"{campaign / 'records'} holds no record")
        files, report = scrub_files(records, args.plan, rules, campaign)
    except OSError as err:
        print(
            f"scrub_records.py: cannot read {err.filename}: {err.strerror}",
            file=sys.stderr,
        )
        return 2
    except (ValueError, PrismError) as err:
        print(f"scrub_records.py: {err}", file=sys.stderr)
        return 2
    # Written beside OUT and renamed into place, so a failure leaves no partial set.
    tmp = args.out.with_name(f".{args.out.name}.{secrets.token_hex(4)}.tmp")
    tmp.mkdir(parents=True)
    try:
        for rel, data in files.items():
            (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp / rel).write_bytes(data)
        found = scan(tmp, patterns) if patterns else {"hits": []}
        if not found["hits"]:
            os.replace(tmp, args.out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if found["hits"]:
        print(json.dumps(found))
        return 1
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
