# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`find_missing_headers` reports only checked files that lack the license header in
their language's comment form."""

from pathlib import Path

from check_headers import find_missing_headers

COPYRIGHT = "Copyright (c) Meta Platforms, Inc. and affiliates."
SPDX = "SPDX-License-Identifier: MIT"


def test_missing_header_reported(tmp_path: Path) -> None:
    header = f"# {COPYRIGHT}\n# {SPDX}\n"
    files = {
        "src/a.py": '"""No header."""\n',
        "src/b.py": header + '"""Has the header."""\n',
        "src/c.js": f"// {COPYRIGHT}\n// {SPDX}\n'use strict';\n",
        "src/d.js": "'use strict';\n",
        "src/g.fio": "[w]\nrw=write\n",
        "tools/x.sh": "#!/usr/bin/env bash\n" + header + "set -eu\n",
        "tools/e.c": f"/* {COPYRIGHT}\n * {SPDX}\n */\n",
        "tools/f.c": header + "int x;\n",
        "tests/support/fake/tool": "#!/bin/sh\n" + header + "exit 0\n",
        "tests/support/fake/bare": "#!/bin/sh\nexit 0\n",
        "tests/fixtures/proc/stat": "cpu 1 2 3\n",
        "tests/fixtures/h.fio": header + "[w]\nrw=write\n",
        "tests/golden/r/launch.sh": "#!/bin/bash\necho golden\n",
        "tests/golden/fio/job.fio": "[w]\nrw=write\n",
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)

    assert find_missing_headers(tmp_path) == [
        Path("src/a.py"),
        Path("src/d.js"),
        Path("src/g.fio"),
        Path("tests/support/fake/bare"),
        Path("tools/f.c"),
    ]
