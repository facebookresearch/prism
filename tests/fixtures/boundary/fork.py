# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Planted: a process that a benchmark module forks or ends, in every form the
rule `fork` of tools/scenario_boundary.py counts. Each `# boundary:` comment
names the sites of its line. The module never runs."""

import os
from functools import partial
from os import fork
from typing import Any


def forks(self: Any) -> None:
    self._fork()
    print("fork")
    os.fork()  # boundary: fork
    os.forkpty()  # boundary: fork
    fork()  # boundary: fork
    partial(os._exit, 1)  # boundary: fork
    os._exit(0)  # boundary: fork
