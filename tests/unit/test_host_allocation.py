# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The CPU allocation and client facts of hosts other than Linux on cgroup v2:
cgroup v1, hybrid, and no cgroups, and `/proc/cpuinfo` shapes and portable
sources off x86 and off Linux, from the producer through `evidence`, the summary,
and an A/B comparison."""

import mmap
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from support.catalog_fixtures import view_of
from test_agent import PARAMS, run_phase, set_up
from test_overview import facts_arm, row, shaded
from test_summary import agent_doc, agent_run, steady_cell
from test_unknown_evidence import report, system, with_node_facts

from prism_bench.dashboard import graphs_page
from prism_bench.dashboard.explorer import build_explorer
from prism_bench.evidence import client_facts_gap, known_allocation
from prism_bench.record import NodeFacts
from prism_bench.scenarios.agent import AgentSessionParams
from prism_bench.storage import clientstats
from prism_bench.summary import build_summary

V2 = "30 25 0:26 / /sys/fs/cgroup rw,nosuid shared:4 - cgroup2 cgroup2 rw\n"
V2_UNIFIED = (
    "30 25 0:26 / /sys/fs/cgroup/unified rw,nosuid shared:4 - cgroup2 cgroup2 rw\n"
)
V1_CPU = (
    "36 30 0:31 {root} /sys/fs/cgroup/cpu,cpuacct rw,nosuid shared:9 - "
    "cgroup cgroup rw,cpu,cpuacct\n"
)
V1_CPUSET = (
    "37 30 0:32 / /sys/fs/cgroup/cpuset rw,nosuid shared:10 - cgroup cgroup rw,cpuset\n"
)
V1_SYSTEMD = (
    "31 30 0:27 / /sys/fs/cgroup/systemd rw,nosuid shared:5 - "
    "cgroup cgroup rw,xattr,name=systemd\n"
)
V1_NET_CLS = (
    "38 30 0:33 / /sys/fs/cgroup/net_cls,net_prio rw,nosuid shared:11 - "
    "cgroup cgroup rw,net_cls,net_prio\n"
)
V1_CPU_SUBTREE = (
    "35 30 0:31 /docker/abc /mnt/ctr rw,nosuid shared:8 - "
    "cgroup cgroup rw,cpu,cpuacct\n"
)
NO_CGROUP = "22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n"
CPU_V1 = "sys/fs/cgroup/cpu,cpuacct"
NO_QUOTA = {"quota_us": None, "period_us": 100000}
HIDDEN_2 = (
    "effective_cpus at most 2 CPUs (configured allocation hidden above the "
    "namespace root)"
)


def cfs(quota: int) -> dict[str, str]:
    return {"cpu.cfs_quota_us": f"{quota}\n", "cpu.cfs_period_us": "100000\n"}


HOSTS: dict[str, dict[str, Any]] = {
    "macos": {"platform": "darwin", "files": {}},
    "v1-parent-quota": {
        "files": {
            "proc/self/mountinfo": NO_CGROUP + V1_CPU.format(root="/") + V1_CPUSET,
            "proc/self/cgroup": "12:cpu,cpuacct:/slurm/job_9/step_0\n"
            "11:cpuset:/slurm/job_9/step_0\n0::/\n",
            f"{CPU_V1}/release_agent": "\n",
            **{f"{CPU_V1}/slurm/{k}": v for k, v in cfs(-1).items()},
            **{f"{CPU_V1}/slurm/job_9/{k}": v for k, v in cfs(200000).items()},
            **{f"{CPU_V1}/slurm/job_9/step_0/{k}": v for k, v in cfs(-1).items()},
            f"{CPU_V1}/slurm/job_9/step_0/cpu.stat": "nr_periods 4\n"
            "nr_throttled 1\nthrottled_time 2500000\n",
        },
        "during": {
            f"{CPU_V1}/slurm/job_9/step_0/cpu.stat": "nr_periods 9\n"
            "nr_throttled 3\nthrottled_time 9500000\n",
        },
    },
    "v1-cpuset-listed-first": {
        "files": {
            "proc/self/mountinfo": V1_CPUSET + V1_CPU.format(root="/"),
            "proc/self/cgroup": "5:cpuset:/other\n4:cpu,cpuacct:/job\n",
            f"{CPU_V1}/release_agent": "\n",
            "sys/fs/cgroup/cpuset/job/cpu.cfs_quota_us": "100000\n",
            "sys/fs/cgroup/cpuset/job/cpu.cfs_period_us": "100000\n",
            **{f"{CPU_V1}/other/{k}": v for k, v in cfs(100000).items()},
            **{f"{CPU_V1}/job/{k}": v for k, v in cfs(200000).items()},
        }
    },
    "v1-container-subtree-mounted-first": {
        "files": {
            "proc/self/mountinfo": V1_CPU_SUBTREE + V1_CPU.format(root="/"),
            "proc/self/cgroup": "4:cpu,cpuacct:/job\n",
            f"{CPU_V1}/release_agent": "\n",
            **{f"{CPU_V1}/job/{k}": v for k, v in cfs(200000).items()},
        }
    },
    "v1-quota-unreadable": {
        "files": {
            "proc/self/mountinfo": V1_CPU.format(root="/"),
            "proc/self/cgroup": "4:cpu,cpuacct:/job\n",
            f"{CPU_V1}/release_agent": "\n",
        }
    },
    "v1-cpu-mount-absent": {
        "files": {
            "proc/self/mountinfo": V1_CPUSET,
            "proc/self/cgroup": "4:cpu,cpuacct:/job\n5:cpuset:/job\n0::/\n",
        }
    },
    "v1-no-quota": {
        "files": {
            "proc/self/mountinfo": V1_CPU.format(root="/"),
            "proc/self/cgroup": "4:cpu,cpuacct:/user.slice\n",
            f"{CPU_V1}/release_agent": "\n",
            **{f"{CPU_V1}/user.slice/{k}": v for k, v in cfs(-1).items()},
        }
    },
    "v1-container": {
        "files": {
            "proc/self/mountinfo": V1_CPU.format(root="/docker/abc"),
            "proc/self/cgroup": "4:cpu,cpuacct:/docker/abc\n",
            **{f"{CPU_V1}/{k}": v for k, v in cfs(400000).items()},
        }
    },
    "hybrid-cpu-on-v1": {
        "files": {
            "proc/self/mountinfo": V1_SYSTEMD + V2_UNIFIED + V1_CPU.format(root="/"),
            "proc/self/cgroup": "4:cpu,cpuacct:/user.slice\n"
            "1:name=systemd:/user.slice/s.scope\n0::/user.slice/s.scope\n",
            f"{CPU_V1}/release_agent": "\n",
            **{f"{CPU_V1}/user.slice/{k}": v for k, v in cfs(300000).items()},
            "sys/fs/cgroup/unified/user.slice/s.scope/cpu.max": "100000 100000\n",
        }
    },
    "hybrid-cpu-on-v2": {
        "files": {
            "proc/self/mountinfo": V1_NET_CLS + V2_UNIFIED,
            "proc/self/cgroup": "7:net_cls,net_prio:/\n0::/x\n",
            "sys/fs/cgroup/unified/x/cpu.max": "100000 100000\n",
        }
    },
    "hybrid-cpu-on-v2-in-namespace": {
        "files": {
            "proc/self/mountinfo": V1_NET_CLS + V2_UNIFIED,
            "proc/self/cgroup": "7:net_cls,net_prio:/\n0::/x\n",
            "sys/fs/cgroup/unified/cgroup.type": "domain\n",
            "sys/fs/cgroup/unified/cpu.max": "max 100000\n",
            "sys/fs/cgroup/unified/x/cpu.max": "200000 100000\n",
        }
    },
    "v2": {
        "files": {
            "proc/self/mountinfo": NO_CGROUP + V2,
            "proc/self/cgroup": "0::/a/b\n",
            "sys/fs/cgroup/a/cpu.max": "400000 100000\n",
            "sys/fs/cgroup/a/b/cpu.max": "max 100000\n",
            "sys/fs/cgroup/a/b/cpu.stat": "usage_usec 9\nthrottled_usec 700\n",
        },
        "during": {
            "sys/fs/cgroup/a/b/cpu.stat": "usage_usec 90\nthrottled_usec 1900\n",
        },
    },
    "v2-with-stray-systemd-mount": {
        "files": {
            "proc/self/mountinfo": NO_CGROUP + V2 + V1_SYSTEMD,
            "proc/self/cgroup": "1:name=systemd:/a/b\n0::/a/b\n",
            "sys/fs/cgroup/a/cpu.max": "max 100000\n",
            "sys/fs/cgroup/a/b/cpu.max": "300000 100000\n",
        }
    },
    "v2-with-stray-net-cls-mount": {
        "files": {
            "proc/self/mountinfo": NO_CGROUP + V2 + V1_NET_CLS,
            "proc/self/cgroup": "7:net_cls,net_prio:/\n0::/a/b\n",
            "sys/fs/cgroup/a/cpu.max": "max 100000\n",
            "sys/fs/cgroup/a/b/cpu.max": "300000 100000\n",
        }
    },
    "no-cgroup-mount": {
        "files": {"proc/self/mountinfo": NO_CGROUP, "proc/self/cgroup": "0::/\n"}
    },
    "linux-without-cgroups": {"files": {"proc/self/mountinfo": NO_CGROUP}},
    "linux-without-mountinfo": {
        "files": {
            "proc/self/cgroup": "0::/a/b\n",
            "sys/fs/cgroup/a/cpu.max": "200000 100000\n",
            "sys/fs/cgroup/a/b/cpu.max": "max 100000\n",
        }
    },
    "v2-host-root-cgroup": {
        "files": {
            "proc/self/mountinfo": NO_CGROUP + V2,
            "proc/self/cgroup": "0::/\n",
            "sys/fs/cgroup/cgroup.controllers": "cpuset cpu io memory pids\n",
        }
    },
    "v2-namespace-root-cgroup": {
        "files": {
            "proc/self/mountinfo": NO_CGROUP + V2,
            "proc/self/cgroup": "0::/\n",
            "sys/fs/cgroup/cgroup.controllers": "cpuset cpu io memory pids\n",
            "sys/fs/cgroup/cgroup.type": "domain\n",
            "sys/fs/cgroup/cpu.max": "200000 100000\n",
        }
    },
    "v2-root-unreadable": {
        "files": {"proc/self/mountinfo": NO_CGROUP + V2, "proc/self/cgroup": "0::/\n"}
    },
    "v2-root-mounted-from-outside-namespace": {
        "files": {
            "proc/self/mountinfo": NO_CGROUP + V2.replace(" / ", " /../.. ", 1),
            "proc/self/cgroup": "0::/\n",
            "sys/fs/cgroup/cgroup.controllers": "cpuset cpu io memory pids\n",
        }
    },
}
"""Fake hosts by name: `files` under the fake `/`, `during`, files that the steady
phase rewrites while it runs, and `platform`, `linux` when absent."""

EXPECTED: dict[str, tuple[dict[str, Any], tuple[float, ...] | None, list[str]]] = {
    "macos": (
        {
            "allowed_cpus": 6,
            "cgroup": None,
            "cgroup_layout": "none",
            "cgroup_ns_root": None,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": None,
            "quota_cgroup": None,
            "throttled_local_us": None,
            "throttled_us": None,
        },
        (6.0,),
        ["no cgroup"],
    ),
    "v1-parent-quota": (
        {
            "allowed_cpus": 8,
            "cgroup": "12:cpu,cpuacct:/slurm/job_9/step_0",
            "cgroup_layout": "v1",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": None, "period_us": 100000},
            "cpu_max_ancestors": [
                {"quota_us": 200000, "period_us": 100000},
                {"quota_us": None, "period_us": 100000},
            ],
            "quota_cgroup": "v1",
            "throttled_local_us": None,
            "throttled_us": 7000,
        },
        (2.0,),
        ["cgroup v1 quota read"],
    ),
    "v1-cpuset-listed-first": (
        {
            "allowed_cpus": 8,
            "cgroup": "4:cpu,cpuacct:/job",
            "cgroup_layout": "v1",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": 200000, "period_us": 100000},
            "cpu_max_ancestors": [],
            "quota_cgroup": "v1",
            "throttled_local_us": None,
            "throttled_us": None,
        },
        (2.0,),
        ["cgroup v1 quota read"],
    ),
    "v1-container-subtree-mounted-first": (
        {
            "allowed_cpus": 8,
            "cgroup": "4:cpu,cpuacct:/job",
            "cgroup_layout": "v1",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": 200000, "period_us": 100000},
            "cpu_max_ancestors": [],
            "quota_cgroup": "v1",
            "throttled_local_us": None,
            "throttled_us": None,
        },
        (2.0,),
        ["cgroup v1 quota read"],
    ),
    "v1-quota-unreadable": (
        {
            "allowed_cpus": 8,
            "cgroup": "4:cpu,cpuacct:/job",
            "cgroup_layout": "v1",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": None,
            "cpu_max_ancestors": [],
            "quota_cgroup": None,
            "throttled_local_us": None,
            "throttled_us": None,
        },
        None,
        ["effective_cpus not readable"],
    ),
    "v1-cpu-mount-absent": (
        {
            "allowed_cpus": 8,
            "cgroup": "4:cpu,cpuacct:/job",
            "cgroup_layout": "v1",
            "cgroup_ns_root": None,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": None,
            "quota_cgroup": None,
            "throttled_local_us": None,
            "throttled_us": None,
        },
        None,
        ["effective_cpus not readable", "effective_cpus own cgroup only"],
    ),
    "v1-no-quota": (
        {
            "allowed_cpus": 8,
            "cgroup": "4:cpu,cpuacct:/user.slice",
            "cgroup_layout": "v1",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": None, "period_us": 100000},
            "cpu_max_ancestors": [],
            "quota_cgroup": "v1",
            "throttled_local_us": None,
            "throttled_us": None,
        },
        (8.0,),
        ["cgroup v1 quota read"],
    ),
    "v1-container": (
        {
            "allowed_cpus": 8,
            "cgroup": "4:cpu,cpuacct:/docker/abc",
            "cgroup_layout": "v1",
            "cgroup_ns_root": True,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": 400000, "period_us": 100000},
            "cpu_max_ancestors": [None],
            "quota_cgroup": "v1",
            "throttled_local_us": None,
            "throttled_us": None,
        },
        None,
        [
            "cgroup v1 quota read",
            "effective_cpus at most 4 CPUs (configured allocation hidden above the namespace root)",
        ],
    ),
    "hybrid-cpu-on-v1": (
        {
            "allowed_cpus": 8,
            "cgroup": "4:cpu,cpuacct:/user.slice",
            "cgroup_layout": "hybrid",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": 300000, "period_us": 100000},
            "cpu_max_ancestors": [],
            "quota_cgroup": "v1",
            "throttled_local_us": None,
            "throttled_us": None,
        },
        (3.0,),
        ["cgroup v1 quota read"],
    ),
    "hybrid-cpu-on-v2": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/x",
            "cgroup_layout": "hybrid",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": 0,
            "share_writes": 0,
            "procs_writes": 0,
            "procs_listed": True,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": 100000, "period_us": 100000},
            "cpu_max_ancestors": [],
            "quota_cgroup": "v2",
            "throttled_local_us": None,
            "throttled_us": None,
            "cgroup_inode": "sys/fs/cgroup/unified/x",
        },
        (1.0,),
        [],
    ),
    "hybrid-cpu-on-v2-in-namespace": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/x",
            "cgroup_layout": "hybrid",
            "cgroup_ns_root": True,
            "limits_held": True,
            "limit_writes": 0,
            "share_writes": 0,
            "procs_writes": 0,
            "procs_listed": True,
            "run_delay_ns": [None],
            "cpu_max": {"period_us": 100000, "quota_us": 200000},
            "cpu_max_ancestors": [{"period_us": 100000, "quota_us": None}, None],
            "quota_cgroup": "v2",
            "throttled_local_us": None,
            "throttled_us": None,
            "cgroup_root_inode": "sys/fs/cgroup/unified",
            "cgroup_inode": "sys/fs/cgroup/unified/x",
        },
        None,
        [HIDDEN_2],
    ),
    "v2": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/a/b",
            "cgroup_layout": "v2",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": 0,
            "share_writes": 0,
            "procs_writes": 0,
            "procs_listed": True,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": None, "period_us": 100000},
            "cpu_max_ancestors": [{"quota_us": 400000, "period_us": 100000}],
            "quota_cgroup": "v2",
            "throttled_local_us": None,
            "throttled_us": 1200,
            "cgroup_inode": "sys/fs/cgroup/a/b",
        },
        (4.0,),
        [],
    ),
    "v2-with-stray-systemd-mount": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/a/b",
            "cgroup_layout": "v2",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": 0,
            "share_writes": 0,
            "procs_writes": 0,
            "procs_listed": True,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": 300000, "period_us": 100000},
            "cpu_max_ancestors": [{"quota_us": None, "period_us": 100000}],
            "quota_cgroup": "v2",
            "throttled_local_us": None,
            "throttled_us": None,
            "cgroup_inode": "sys/fs/cgroup/a/b",
        },
        (3.0,),
        [],
    ),
    "v2-with-stray-net-cls-mount": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/a/b",
            "cgroup_layout": "hybrid",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": 0,
            "share_writes": 0,
            "procs_writes": 0,
            "procs_listed": True,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": 300000, "period_us": 100000},
            "cpu_max_ancestors": [{"quota_us": None, "period_us": 100000}],
            "quota_cgroup": "v2",
            "throttled_local_us": None,
            "throttled_us": None,
            "cgroup_inode": "sys/fs/cgroup/a/b",
        },
        (3.0,),
        [],
    ),
    "no-cgroup-mount": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/",
            "cgroup_layout": None,
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": None,
            "cpu_max_ancestors": [],
            "quota_cgroup": None,
            "throttled_local_us": None,
            "throttled_us": None,
        },
        None,
        ["effective_cpus not readable"],
    ),
    "linux-without-cgroups": (
        {
            "allowed_cpus": 8,
            "cgroup": None,
            "cgroup_layout": "none",
            "cgroup_ns_root": None,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": None,
            "quota_cgroup": None,
            "throttled_local_us": None,
            "throttled_us": None,
        },
        (8.0,),
        ["no cgroup"],
    ),
    "linux-without-mountinfo": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/a/b",
            "cgroup_layout": None,
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": 0,
            "share_writes": 0,
            "procs_writes": 0,
            "procs_listed": True,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": None, "period_us": 100000},
            "cpu_max_ancestors": [{"quota_us": 200000, "period_us": 100000}],
            "quota_cgroup": "v2",
            "throttled_local_us": None,
            "throttled_us": None,
            "cgroup_inode": "sys/fs/cgroup/a/b",
        },
        (2.0,),
        [],
    ),
    "v2-host-root-cgroup": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/",
            "cgroup_layout": "v2",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": 0,
            "share_writes": 0,
            "procs_writes": 0,
            "procs_listed": True,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": None, "period_us": None},
            "cpu_max_ancestors": [],
            "quota_cgroup": "v2",
            "throttled_local_us": None,
            "throttled_us": None,
            "cgroup_inode": "sys/fs/cgroup",
        },
        (8.0,),
        [],
    ),
    "v2-namespace-root-cgroup": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/",
            "cgroup_layout": "v2",
            "cgroup_ns_root": True,
            "limits_held": True,
            "limit_writes": 0,
            "share_writes": 0,
            "procs_writes": 0,
            "procs_listed": True,
            "run_delay_ns": [None],
            "cpu_max": {"quota_us": 200000, "period_us": 100000},
            "cpu_max_ancestors": [None],
            "quota_cgroup": "v2",
            "throttled_local_us": None,
            "throttled_us": None,
            "cgroup_root_inode": "sys/fs/cgroup",
            "cgroup_inode": "sys/fs/cgroup",
        },
        None,
        [HIDDEN_2],
    ),
    "v2-root-unreadable": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/",
            "cgroup_layout": "v2",
            "cgroup_ns_root": False,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": None,
            "cpu_max_ancestors": [],
            "quota_cgroup": None,
            "throttled_local_us": None,
            "throttled_us": None,
        },
        None,
        ["effective_cpus not readable"],
    ),
    "v2-root-mounted-from-outside-namespace": (
        {
            "allowed_cpus": 8,
            "cgroup": "0::/",
            "cgroup_layout": "v2",
            "cgroup_ns_root": None,
            "limits_held": True,
            "limit_writes": None,
            "share_writes": None,
            "procs_writes": None,
            "procs_listed": None,
            "run_delay_ns": [None],
            "cpu_max": None,
            "quota_cgroup": None,
            "throttled_local_us": None,
            "throttled_us": None,
        },
        None,
        ["effective_cpus not readable", "effective_cpus own cgroup only"],
    ),
}
"""The steady `cpu` doc of a rank on each of `HOSTS` without `busy_pct` and
`cpus`, the allocation per rank that `known_allocation` reads from it, and the caveats
that it adds to the summary's steady cell."""


OWN_CGROUP_ONLY = {
    "v1-container": 4.0,
    "hybrid-cpu-on-v2-in-namespace": 2.0,
    "v2-namespace-root-cgroup": 2.0,
}
"""The steady cell's `effective_cpus` where it bounds the allocation by the
cgroups the rank can see only, so `known_allocation` reads none."""


def fake_host(
    root: Path, monkeypatch: pytest.MonkeyPatch, host: dict[str, Any]
) -> None:
    for rel, text in host["files"].items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    monkeypatch.setattr(clientstats, "ROOT", root)
    monkeypatch.setattr(sys, "platform", host.get("platform", "linux"))
    # Every cgroup v2 directory lists its processes and threads, so the
    # rank's own lists it.
    own = clientstats.cgroup_dir()
    if own is not None and own.is_dir():
        for name in ("cgroup.procs", "cgroup.threads"):
            (own / name).write_text(f"{os.getpid()}\n".ljust(PROCS_SIZE))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(8)))
    monkeypatch.setattr(os, "cpu_count", lambda: 6)


PROCS_SIZE = 256
"""The bytes of a fake `cgroup.procs`, room for the pids `kernel_lists` puts
there."""


def kernel_lists(cgroup: Path, pids: list[int]) -> None:
    """List `pids` in the `cgroup.procs` of the fake cgroup directory `cgroup`
    as the kernel does when a process forks or leaves, with no write to the
    file: through a shared mapping of it, whose changes inotify(7) does not
    report, keeping its `PROCS_SIZE` bytes."""
    with open(cgroup / "cgroup.procs", "r+b") as f, mmap.mmap(f.fileno(), 0) as m:
        m[:] = "".join(f"{p}\n" for p in pids).ljust(PROCS_SIZE).encode()


def steady_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch | None = None,
    during: dict[str, str] | Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """The steady `cpu` doc that a one-agent rank writes, with the files `during`
    under the fake `/` rewritten as its agent starts the phase, or `during`
    called with the fake `/` then."""
    params = AgentSessionParams.model_validate(PARAMS)
    scenario, ctx = set_up(tmp_path, params)
    run_phase(scenario, ctx, params, "startup")
    if monkeypatch is not None and during:
        real = scenario._run_agent

        def run_agent(*args: Any) -> Any:
            if callable(during):
                during(clientstats.ROOT)
            else:
                for rel, text in during.items():
                    (clientstats.ROOT / rel).write_text(text)
            return real(*args)

        monkeypatch.setattr(scenario, "_run_agent", run_agent)
    run_phase(scenario, ctx, params, "steady")
    cpu: dict[str, Any] = ctx.raw_docs["steady"]["cpu"]
    return cpu


@pytest.mark.parametrize("name", list(HOSTS))
def test_allocation_of_each_host_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Off Linux, without cgroups, and on cgroup v1 and hybrid hosts the rank
    reads its allocation, its throttled time in µs, and the version that gave its
    quota, a v1 mount without controllers does not make a v2 host hybrid, a
    Linux host whose mountinfo cannot be read still reads its v2 quota and
    names no host without cgroups, a process in the host's v2 root cgroup has
    no quota and no ancestors, a hidden parent, an unread quota, no visible
    cgroup mount, or a cgroup2 mount whose root does not hold the process's
    cgroup leaves the allocation unknown with the cause named, a v2
    namespace root's inode number is recorded as `cgroup_root_inode` and a
    v2 cgroup's own as `cgroup_inode`, and the summary's steady cell reads
    the same, naming v1 only where the quota came
    from v1."""
    fake_host(tmp_path / "root", monkeypatch, HOSTS[name])
    cpu = steady_cpu(tmp_path, monkeypatch, HOSTS[name].get("during"))
    doc, known, caveats = EXPECTED[name]
    for key in ("cgroup_root_inode", "cgroup_inode"):
        if key in doc:
            doc = doc | {key: (tmp_path / "root" / doc[key]).stat().st_ino}
    assert {k: v for k, v in cpu.items() if k not in ("busy_pct", "cpus")} == doc
    assert known_allocation([{"cpu": cpu}]) == known
    monkeypatch.setattr(sys, "platform", "linux")
    record, raws = agent_run([0], [2700] * 8)
    raws[record.run_id]["steady"] = [agent_doc([2700] * 8) | {"cpu": cpu}]
    cell = steady_cell(record, raws)
    effective = cell["effective_cpus"]
    shown = OWN_CGROUP_ONLY.get(name, None if known is None else min(known))
    assert (None if effective is None else effective["median"]) == shown
    assert [c for c in cell["caveats"] if "cgroup" in c or "effective" in c] == caveats


def test_v2_cpu_doc_is_unchanged_but_for_its_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a cgroup v2 host the doc holds what a build before the layout field
    wrote, with `cgroup_layout` `v2`, `quota_cgroup` `v2`, `cgroup_inode`,
    `limits_held`, `limit_writes`, `share_writes`, `procs_writes`,
    `procs_listed`, and `run_delay_ns` after the keys it had."""
    fake_host(tmp_path / "root", monkeypatch, HOSTS["v2"])
    cpu = steady_cpu(tmp_path)
    assert list(cpu) == [
        "busy_pct",
        "cpus",
        "allowed_cpus",
        "cpu_max",
        "cgroup",
        "cgroup_ns_root",
        "cpu_max_ancestors",
        "cgroup_layout",
        "quota_cgroup",
        "cgroup_inode",
        "limits_held",
        "limit_writes",
        "share_writes",
        "procs_writes",
        "procs_listed",
        "run_delay_ns",
        "throttled_us",
        "throttled_local_us",
    ]
    assert clientstats.cgroup_dir() == tmp_path / "root/sys/fs/cgroup/a/b"


@pytest.mark.parametrize(
    ("during", "held", "known", "caveats"),
    [
        ({}, True, (4.0,), []),
        (
            {"sys/fs/cgroup/a/cpu.max": "200000 100000\n"},
            False,
            None,
            ["cgroup limits changed"],
        ),
        (
            {"sys/fs/cgroup/a/b/cpu.max": "100000 100000\n"},
            False,
            None,
            ["cgroup limits changed"],
        ),
    ],
    ids=["unchanged", "parent-quota-changed", "own-quota-changed"],
)
def test_a_limit_that_changed_during_the_phase_is_no_allocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    during: dict[str, str],
    held: bool,
    known: tuple[float, ...] | None,
    caveats: list[str],
) -> None:
    """A rank on cgroup v2 that sees every limit reads them again beside the
    runner's reads around each phase. When a quota of its cgroup or of its
    parent changes while the phase runs, the doc's values did not hold for the
    whole phase: `limits_held` is false, the allocation is unknown, and the
    cell names `cgroup limits changed`, where the unchanged host keeps its 4
    CPUs."""
    fake_host(tmp_path / "root", monkeypatch, HOSTS["v2"])
    cpu = steady_cpu(tmp_path, monkeypatch, during)
    assert (cpu["limits_held"], known_allocation([{"cpu": cpu}])) == (held, known)
    record, raws = agent_run([0], [2700] * 8)
    raws[record.run_id]["steady"] = [agent_doc([2700] * 8) | {"cpu": cpu}]
    cell = steady_cell(record, raws)
    assert [c for c in cell["caveats"] if "cgroup" in c or "effective" in c] == caveats


def _remake_own_cgroup(root: Path) -> None:
    """Put a new directory with the same files at the rank's cgroup path
    `a/b`, keeping the old one aside, so the new one has another inode."""
    cgroup = root / "sys/fs/cgroup/a/b"
    fresh = cgroup.with_name("b.new")
    fresh.mkdir()
    for f in cgroup.iterdir():
        (fresh / f.name).write_bytes(f.read_bytes())
    cgroup.rename(cgroup.with_name("b.old"))
    fresh.rename(cgroup)


def _written(*rels: str) -> Callable[[Path], None]:
    """Write each file of `rels` under the fake `/` once, in order, with the
    text it holds, so a file named twice is written twice."""

    def write(root: Path) -> None:
        for rel in rels:
            with open(root / rel, "r+") as f:
                text = f.read()
                f.seek(0)
                f.write(text)

    return write


def _moved_out(root: Path) -> None:
    """List another pid in place of the rank's in its own cgroup, with no
    write to the file, as when the rank moved out."""
    kernel_lists(root / "sys/fs/cgroup/a/b", [1])


OWN, PARENT = "sys/fs/cgroup/a/b", "sys/fs/cgroup/a"


@pytest.mark.parametrize(
    ("during", "expected"),
    [
        ({}, (True, 0, 0, 0, True)),
        ({f"{OWN}/cpu.max": "max 100000\n"}, (True, 1, 0, 0, True)),
        ({f"{PARENT}/cpu.max": "200000 100000\n"}, (False, 1, 0, 0, True)),
        ({f"{PARENT}/cgroup.subtree_control": "cpu\n"}, (True, 1, 0, 0, True)),
        ({f"{OWN}/cpuset.cpus.partition": "member\n"}, (True, 1, 0, 0, True)),
        ({f"{PARENT}/cpuset.cpus.exclusive": "\n"}, (True, 1, 0, 0, True)),
        (
            _written(f"{OWN}/cpu.max", f"{OWN}/cpu.max", f"{OWN}/cpu.max"),
            (True, 1, 0, 0, True),
        ),
        (_written(f"{OWN}/cpu.max", f"{PARENT}/cpu.max"), (True, 2, 0, 0, True)),
        ({f"{OWN}/cpu.weight": "100\n"}, (True, 0, 1, 0, True)),
        ({f"{OWN}/cpu.weight.nice": "0\n"}, (True, 0, 1, 0, True)),
        ({f"{PARENT}/cpu.idle": "0\n"}, (True, 0, 1, 0, True)),
        (_written(f"{OWN}/cgroup.procs"), (True, 0, 0, 1, True)),
        (_written(f"{OWN}/cgroup.threads"), (True, 0, 0, 1, True)),
        (_written(f"{PARENT}/cgroup.procs"), (True, 0, 0, 0, True)),
        (_moved_out, (True, 0, 0, 0, False)),
        ({f"{OWN}/cpu.stat": "throttled_usec 9\n"}, (True, 0, 0, 0, True)),
        (_remake_own_cgroup, (False, 0, 0, 0, True)),
    ],
    ids=[
        "no-write",
        "own-quota-rewritten-same-value",
        "parent-quota-changed",
        "parent-controllers-written",
        "own-partition-written",
        "parent-exclusive-cpus-written",
        "own-quota-written-three-times",
        "own-and-parent-quota-written",
        "own-weight-written",
        "own-nice-weight-written",
        "parent-idle-written",
        "moved-out-and-back",
        "thread-moved-out-and-back",
        "parent-procs-written",
        "moved-out-left-there",
        "counter-file-written",
        "own-cgroup-made-anew",
    ],
)
def test_the_rank_records_writes_to_its_limit_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    during: dict[str, str] | Callable[[Path], None],
    expected: tuple[bool, int, int, int, bool],
) -> None:
    """A rank on cgroup v2 watches the limit and share files of its cgroup
    and of each level above it that it sees, and the `cgroup.procs` and
    `cgroup.threads` of its own cgroup, from setup on, and each phase's `cpu`
    doc counts the events so far of each group apart, beside `limits_held`
    and `procs_listed`. A write of the value already there leaves its reads
    around the phase equal and still counts. Three writes to one file in one
    phase merge into one event, and writes to two files count two. A write
    to a weight or to `cpu.idle` counts as a share write, not a limit write.
    A write to its own cgroup's `cgroup.procs` or `cgroup.threads`, as a move
    back into it gives, counts, and one to its parent's does not. The rank
    missing from its own `cgroup.procs` at the phase's end, with no write to
    the file, gives `procs_listed` false. A counter file counts nothing, and
    a directory made anew at its cgroup's path gets no write to the watched
    files, so its reads catch it by its inode instead."""
    fake_host(tmp_path / "root", monkeypatch, HOSTS["v2"])
    for rel in (
        f"{PARENT}/cgroup.subtree_control",
        f"{OWN}/cpuset.cpus.partition",
        f"{PARENT}/cpuset.cpus.exclusive",
        f"{OWN}/cpu.weight",
        f"{OWN}/cpu.weight.nice",
        f"{PARENT}/cpu.idle",
        f"{PARENT}/cgroup.procs",
    ):
        (tmp_path / "root" / rel).write_text("cpu\n")
    cpu = steady_cpu(tmp_path, monkeypatch, during)
    keys = ("limits_held", "limit_writes", "share_writes", "procs_writes")
    assert (*(cpu[k] for k in keys), cpu["procs_listed"]) == expected


def test_each_running_agent_must_stay_in_the_ranks_cgroup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At each phase edge the rank's own `cgroup.procs` must list the rank and
    each of its agents that still runs. With both agents listed after the
    fork the steady doc gives `procs_listed` true, and with one agent gone
    from the list, with no write to the file, false, its watch counting no
    write either way."""
    fake_host(tmp_path / "root", monkeypatch, HOSTS["v2"])
    own = tmp_path / "root" / OWN
    params = AgentSessionParams.model_validate(PARAMS | {"agents_per_rank": 2})
    scenario, ctx = set_up(tmp_path, params)
    pids = [os.getpid(), *scenario._workers.pids]
    kernel_lists(own, pids)
    run_phase(scenario, ctx, params, "startup")
    listed = [ctx.raw_docs["startup"]["cpu"]["procs_listed"]]
    kernel_lists(own, pids[:2])
    run_phase(scenario, ctx, params, "steady")
    listed.append(ctx.raw_docs["steady"]["cpu"]["procs_listed"])
    scenario.release(ctx, params)
    scenario.teardown(ctx, params)
    writes = [ctx.raw_docs[p]["cpu"]["procs_writes"] for p in ("startup", "steady")]
    assert (listed, writes) == ([True, False], [0, 0])


def test_allocations_of_other_layouts_compare_on_their_cpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A v2 host with a 2-CPU parent quota, a v1 host with one, and a host without
    cgroups on 2 CPUs compare with no allocation confound, and a 4-CPU v1 quota
    names its difference."""
    docs = {}
    for name, files in [
        ("v2", HOSTS["v2"]["files"] | {"sys/fs/cgroup/a/cpu.max": "200000 100000\n"}),
        ("v1", HOSTS["v1-parent-quota"]["files"]),
        ("none", {}),
    ]:
        host = {"files": files, "platform": "darwin" if name == "none" else "linux"}
        fake_host(tmp_path / name, monkeypatch, host)
        monkeypatch.setattr(os, "cpu_count", lambda: 2)
        docs[name] = steady_cpu(tmp_path / name)
    monkeypatch.setattr(sys, "platform", "linux")
    four = docs["v1"] | {"cpu_max": {"quota_us": 400000, "period_us": 100000}}
    four["cpu_max_ancestors"] = [NO_QUOTA, NO_QUOTA]
    by_system = {"a": docs["v2"], "b": docs["v1"], "c": docs["none"], "d": four}
    records = [
        r.model_copy(update={"params": {**r.params, "iterations": 30000}})
        for x, ns in (("a", 10**9), ("b", 2 * 10**9), ("c", 3 * 10**9), ("d", 10**9))
        for r in facts_arm(x, "EPYC", 64, "6.9", ns, "agent.session", "startup steady")
    ]
    raws = {
        r.run_id: {"steady": [agent_doc([100]) | {"cpu": by_system[r.run_id[0]]}]}
        for r in records
    }
    s = build_summary(records, runs={r.run_id: r.run_id[0] for r in records}, raws=raws)
    runs = build_explorer(s, {r.run_id + ".json": r for r in records})
    view = graphs_page.graphs_view(runs, s, "t")
    r = view.overview.selections["agent.session:steady"]['["1r·1n",[]]'].row
    views = [view_of(r, *k.split("|")) for k in ("a|b", "a|c", "b|c", "a|d")]
    assert [v["confounds"] if v else None for v in views] == [
        [],
        [],
        [],
        ["effective_cpus differs: 4 vs 2"],
    ]


PPC64LE = (
    "processor\t: 0\ncpu\t\t: POWER9 (raw), altivec supported\n"
    "clock\t\t: 2300.000000MHz\nrevision\t: 2.2 (pvr 004e 1202)\n\n"
    "timebase\t: 512000000\nplatform\t: PowerNV\nmodel\t\t: 9006-22P\n"
    "machine\t\t: PowerNV 9006-22P\n"
)
"""A ppc64le `/proc/cpuinfo` (arch/powerpc/kernel/setup-common.c)."""
S390X = (
    "vendor_id       : IBM/S390\n# processors    : 2\n"
    "bogomips per cpu: 3241.00\nmax thread id   : 0\n"
    "processor 0: version = 00,  identification = 1CA0A8,  machine = 8561\n"
    "processor 1: version = 00,  identification = 1CA0A8,  machine = 8561\n\n"
    "cpu number      : 0\nversion         : 00\nidentification  : 1CA0A8\n"
    "machine         : 8561\n"
)
"""An s390x `/proc/cpuinfo` (arch/s390/kernel/processor.c)."""
RISCV = "processor\t: 0\nhart\t\t: 1\nisa\t\t: rv64imafdc\nmmu\t\t: sv39\n"
"""A RISC-V `/proc/cpuinfo` (arch/riscv/kernel/cpu.c), without its `uarch`."""
ARM32 = (
    "Processor\t: ARMv7 Processor rev 10 (v7l)\nprocessor\t: 0\n"
    "BogoMIPS\t: 1987.37\nCPU implementer\t: 0x41\nCPU architecture: 7\n"
    "CPU variant\t: 0x2\nCPU part\t: 0xc09\nCPU revision\t: 10\n\n"
    "Hardware\t: Freescale i.MX 6Quad\n"
)
"""A 32-bit ARM `/proc/cpuinfo` of a kernel before 3.8, which printed no `model
name` (arch/arm/kernel/setup.c)."""
PROC = {
    "proc/stat": "cpu 1 0 1 9\ncpu0 1 0 1 9\ncpu1 0 0 0 0\n",
    "proc/sys/kernel/osrelease": "6.8.0\n",
}
FROM_PROC = {
    "kernel": "/proc/sys/kernel/osrelease",
    "cpus": "/proc/stat",
    "cpu_model": "/proc/cpuinfo",
}


CLEAN = (None, {"confounds": [], "shades": {"a": 5, "b": 1}})
"""The node facts gap and `a|b` view of two systems on nodes whose CPU model is
known."""
ARCH_ONLY = (
    "node_facts not readable",
    {"confounds": ["node_facts incomplete"], "shades": {}},
)
"""The same where the CPU model names only the architecture."""


def ran(model: str | None) -> Any:
    """A `run_bounded` that prints `model` and asserts the sysctl call, or
    times out when `model` is None."""

    def run(argv: list[str], timeout_s: float) -> Any:
        assert (argv[:2], timeout_s) == (["sysctl", "-n"], 2.0)
        if model is None:
            return None
        return subprocess.CompletedProcess(argv, 0, f"{model}\n".encode(), b"")

    return run


@pytest.mark.parametrize(
    ("files", "system", "sysctl", "facts", "view"),
    [
        pytest.param(
            PROC | {"proc/cpuinfo": PPC64LE},
            "linux",
            None,
            ("POWER9 (raw), altivec supported", 2, "6.8.0", FROM_PROC),
            CLEAN,
            id="ppc64le",
        ),
        pytest.param(
            PROC | {"proc/cpuinfo": S390X},
            "linux",
            None,
            ("8561", 2, "6.8.0", FROM_PROC),
            CLEAN,
            id="s390x",
        ),
        pytest.param(
            PROC | {"proc/cpuinfo": RISCV + "uarch\t\t: sifive,u74-mc\n"},
            "linux",
            None,
            ("sifive,u74-mc", 2, "6.8.0", FROM_PROC),
            CLEAN,
            id="riscv",
        ),
        pytest.param(
            PROC | {"proc/cpuinfo": ARM32},
            "linux",
            None,
            (
                "implementer 0x41 part 0xc09 variant 0x2 revision 10",
                2,
                "6.8.0",
                FROM_PROC,
            ),
            CLEAN,
            id="arm32",
        ),
        pytest.param(
            PROC | {"proc/cpuinfo": RISCV},
            "linux",
            None,
            ("riscv64", 2, "6.8.0", FROM_PROC | {"cpu_model": "platform.machine"}),
            ARCH_ONLY,
            id="riscv-without-uarch",
        ),
        pytest.param(
            {},
            "darwin",
            "Apple M2 Pro",
            (
                "Apple M2 Pro",
                6,
                "23.6.0",
                {
                    "kernel": "platform.release",
                    "cpus": "os.cpu_count",
                    "cpu_model": "sysctl",
                },
            ),
            CLEAN,
            id="macos",
        ),
        pytest.param(
            {},
            "freebsd14",
            "Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz",
            (
                "Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz",
                6,
                "23.6.0",
                {
                    "kernel": "platform.release",
                    "cpus": "os.cpu_count",
                    "cpu_model": "sysctl",
                },
            ),
            CLEAN,
            id="freebsd",
        ),
        pytest.param(
            {},
            "darwin",
            None,
            (
                "arm",
                6,
                "23.6.0",
                {
                    "kernel": "platform.release",
                    "cpus": "os.cpu_count",
                    "cpu_model": "platform.processor",
                },
            ),
            ARCH_ONLY,
            id="macos-sysctl-timeout",
        ),
    ],
)
def test_node_facts_of_each_host(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: dict[str, str],
    system: str,
    sysctl: str | None,
    facts: tuple[str, int, str, dict[str, str]],
    view: tuple[str | None, dict[str, Any]],
) -> None:
    """Each host gives a CPU model, CPU count, and kernel, with the source of
    each. Two such nodes make complete client facts, and two systems on them
    compare clean, unless the CPU model names only the architecture, which no
    comparison trusts."""
    for rel, text in files.items():
        (tmp_path / "root" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "root" / rel).write_text(text)
    monkeypatch.setattr(clientstats, "ROOT", tmp_path / "root")
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(clientstats, "run_bounded", ran(sysctl))
    monkeypatch.setattr(platform, "release", lambda: "23.6.0")
    monkeypatch.setattr(
        platform, "processor", lambda: "arm" if system == "darwin" else "unknown"
    )
    monkeypatch.setattr(platform, "machine", lambda: "riscv64")
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    nodes = [clientstats.node_facts(n, []) for n in (0, 1)]
    monkeypatch.setattr(sys, "platform", "linux")
    assert (
        nodes[0].cpu_model,
        nodes[0].cpus,
        nodes[0].kernel,
        nodes[0].sources,
    ) == facts
    a = with_node_facts(system_records("ext4", 5000, 0), nodes)
    b = with_node_facts(system_records("xfs", 2500, 10), nodes)
    gap = client_facts_gap(b[0])
    shown = shaded(row(report(tmp_path, a, b), "metadata.create"), "a|b")
    assert (None if gap is None else str(gap), shown) == view


system_records = system


def test_node_facts_without_any_source_stay_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A node whose `/proc`, sysctl, and `platform` give nothing keeps each fact
    None with no source, and its record names the gap."""
    monkeypatch.setattr(clientstats, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(clientstats, "run_bounded", ran(None))
    for name in ("release", "processor", "machine"):
        monkeypatch.setattr(platform, name, lambda: "")
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    nodes = [clientstats.node_facts(n, []) for n in (0, 1)]
    monkeypatch.setattr(sys, "platform", "linux")
    assert nodes[0] == NodeFacts(
        node=0,
        kernel=None,
        cpu_model=None,
        cpus=None,
        mem_total_bytes=None,
        nic_speeds_mbps={},
        mounts=[],
        sources={},
        modules={},
    )
    (r,) = with_node_facts(system_records("ext4", 1, 0)[:1], nodes)
    assert str(client_facts_gap(r)) == "node_facts not readable"
