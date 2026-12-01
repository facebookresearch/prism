# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Entry point of the `prism` script and `python -m prism_bench`, which stops on
native Windows before it imports the CLI."""

import json
import os
import sys
from collections.abc import Sequence

from prism_bench.errors import ErrorKind

NATIVE_WINDOWS = (
    "prism needs a POSIX system, such as Linux, macOS, or WSL2, and native Windows "
    "lacks the process groups and file locks it uses; run it from WSL2"
)


def main(argv: Sequence[str] | None = None) -> int:
    """Return what `prism_bench.cli.main` returns for `argv`, or for `sys.argv[1:]`
    when None. On native Windows, whose Python lacks the POSIX modules that the
    CLI imports, such as `resource` and `fcntl`, every command instead returns 3
    with kind `missing_dependency` without importing the CLI, and prints one JSON
    error document on stdout with `--json` anywhere in `argv`, else one `prism:
    error:` line on stderr, as the CLI prints an error. When a bounded step's call
    still runs in its thread once the CLI returns (`runner.bounded_call_running`),
    as a torch call that never returned does, it flushes stdout and stderr and
    ends the process with `os._exit` and that code, since interpreter shutdown would
    wait on the call or abort under it."""
    args = sys.argv[1:] if argv is None else list(argv)
    if sys.platform == "win32":
        kind = ErrorKind.MISSING_DEPENDENCY
        if "--json" in args:
            error = {"kind": kind.value, "message": NATIVE_WINDOWS, "rank": None}
            print(json.dumps({"error": {**error, "details": []}}))
        else:
            print(f"prism: error: {NATIVE_WINDOWS}", file=sys.stderr)
        return kind.exit_code
    from prism_bench.cli import main as cli_main

    code = cli_main(args)
    if "prism_bench.runner" in sys.modules:
        from prism_bench.runner import bounded_call_running

        if bounded_call_running():
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except (OSError, ValueError):
                    pass
            os._exit(code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
