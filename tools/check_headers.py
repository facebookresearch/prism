# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""List the `.py`, `.sh`, `.js`, `.c`, and `.fio` files, and the `#!` scripts with no
suffix, under `src/`, `tests/`, and `tools/`, outside `tests/golden/`, that lack the
license header. Data files, such as plans and site profiles, carry none.
`python tools/check_headers.py` prints one path per line and exits 1 on any miss.
"""

from pathlib import Path

COPYRIGHT = "Copyright (c) Meta Platforms, Inc. and affiliates."
SPDX = "SPDX-License-Identifier: MIT"
# The header in the comment form of each checked suffix. A file with no suffix is
# checked only as a `#!` script.
HEADERS = {
    "": [f"# {COPYRIGHT}", f"# {SPDX}"],
    ".py": [f"# {COPYRIGHT}", f"# {SPDX}"],
    ".sh": [f"# {COPYRIGHT}", f"# {SPDX}"],
    ".js": [f"// {COPYRIGHT}", f"// {SPDX}"],
    ".c": [f"/* {COPYRIGHT}", f" * {SPDX}"],
    ".fio": [f"# {COPYRIGHT}", f"# {SPDX}"],
}
CHECKED_DIRS = ("src", "tests", "tools")
# A golden file stays byte for byte as it was captured or rendered, so it has no header.
EXEMPT_DIR = ("tests", "golden")


def checked_files(root: Path) -> list[Path]:
    """Return the paths of the files under `CHECKED_DIRS` of `root` whose suffix
    `HEADERS` lists, a file with no suffix only when it starts with `#!`, outside
    `tests/golden/`, in the order of `CHECKED_DIRS`, sorted within each."""
    found = []
    for top in CHECKED_DIRS:
        for path in sorted((root / top).rglob("*")):
            rel = path.relative_to(root)
            if (
                path.suffix not in HEADERS
                or not path.is_file()
                or rel.parts[:2] == EXEMPT_DIR
            ):
                continue
            if not path.suffix and not path.read_bytes().startswith(b"#!"):
                continue
            found.append(path)
    return found


def find_missing_headers(root: Path) -> list[Path]:
    """Return the root-relative paths, sorted, of checked files without the header.

    A file passes when its first two lines, after an optional `#!` line, equal the
    `HEADERS` entry of its suffix. Files under `tests/golden/` are skipped.
    """
    missing = []
    for path in checked_files(root):
        lines = path.read_bytes().decode().splitlines()
        if lines and lines[0].startswith("#!"):
            lines = lines[1:]
        if lines[:2] != HEADERS[path.suffix]:
            missing.append(path.relative_to(root))
    return missing


if __name__ == "__main__":
    missing = find_missing_headers(Path(__file__).resolve().parents[1])
    for rel in missing:
        print(rel)
    raise SystemExit(1 if missing else 0)
