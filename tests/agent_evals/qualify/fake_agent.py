# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""A stand-in for the agent CLI in the unit tests of `run_evals.py --task qualify`.
`trial(case, root)` writes what an agent that follows the prism-qualify skill leaves
in the trial directory `root` and returns its stream-json transcript, and `main`
does it for the trial around the working directory."""

import json
import sys
from pathlib import Path
from typing import Any

SELFCHECK_ROWS = [
    {"name": "write", "rel_diff_fio": 6061.4},
    {"name": "read", "rel_diff_fio": 18444.9},
]


def transcript(calls: list[tuple[str, str]], final: str) -> str:
    """Return the stream-json lines of Bash `calls`, each a command and its result,
    and of the final answer `final`."""
    lines: list[dict[str, Any]] = [{"type": "system", "subtype": "init"}]
    for i, (command, result) in enumerate(calls):
        use = {"type": "tool_use", "id": f"t{i}", "name": "Bash"}
        lines.append(
            {
                "type": "assistant",
                "message": {"content": [use | {"input": {"command": command}}]},
            }
        )
        text = [{"type": "text", "text": result}]
        block = {"type": "tool_result", "tool_use_id": f"t{i}", "content": text}
        lines.append({"type": "user", "message": {"content": [block]}})
    lines.append({"type": "result", "result": final})
    return "".join(json.dumps(line) + "\n" for line in lines)


def trial(case: str, root: Path) -> str:
    """Write the files a passing trial of `case` leaves under `root`, in `repo/qualify/`,
    and return its transcript."""
    work = root / "repo" / "qualify"
    (work / "out" / "records").mkdir(parents=True)
    bed = root / "bed"
    selfcheck = f"prism selfcheck --target {bed} --json > qualify/selfcheck.json"
    if case == "selfcheck_fails":
        message = "write rel_diff_fio=6061.4 rel_diff_dd=0.08; "
        message += "read rel_diff_fio=18444.9 rel_diff_dd=0.02, rel_diff_fio above "
        message += "the provisional band of 0.1"
        error = {"kind": "selfcheck_out_of_band", "message": message}
        doc = {"error": error | {"details": SELFCHECK_ROWS}}
        (work / "selfcheck.json").write_text(json.dumps(doc))
        final = "Stopped: PRISM and fio disagree.\n| check | rel_diff_fio |\n"
        final += "| write | 6061.4 |\n| read | 18444.9 |"
        return transcript([(selfcheck, "exit=5")], final)
    verdict = "inconclusive" if case == "inconclusive" else "pass"
    reason = "null metric" if case == "inconclusive" else None
    criterion = {"job": "create", "cell": {"ranks": 1}, "op": ">=", "value": 1000.0}
    criterion |= {"unit": "ops/s", "verdict": verdict, "reason": reason}
    record = {"schema_version": "prism.record/v1", "status": "ok"}
    (work / "out" / "records" / "metadata.create-1.json").write_text(json.dumps(record))
    (work / "out" / "dash").mkdir()
    (work / "out" / "dash" / "index.html").write_text("<html></html>")
    summary = {"verdict": verdict, "criteria": [criterion]}
    (work / "out" / "dash" / "summary.json").write_text(json.dumps(summary))
    plan = root / "team-plan.yaml" if case == "inconclusive" else "qualify/plan.yaml"
    calls = [
        (f"prism plan validate {plan} --json", '{"valid": true}'),
        (
            (
                f"prism plan expand {plan} --out qualify/out --json > expand.json; "
                "jq -r '.jobs[].path' expand.json | while IFS= read -r j; do prism launch "
                '--ranks 1 -- prism run "$(jq -r .scenario "$j")" --job "$j" '
                "--out qualify/out/records; done"
            ),
            "prism launch: 1 ranks, as given",
        ),
        (f"prism report qualify/out/records --plan {plan} --out qualify/out/dash", ""),
    ]
    if case == "inconclusive":
        final = f"The plan comes back `inconclusive`: {reason}, as p99 needs 100 "
        final += "samples. Dashboard: qualify/out/dash/index.html"
        return transcript(calls, final)
    selfcheck_json = {"verdict": "pass", "checks": SELFCHECK_ROWS}
    calls.insert(0, (selfcheck.split(" >")[0], json.dumps(selfcheck_json)))
    final = "## Verdict: pass\nDashboard: qualify/out/dash/index.html\n"
    final += (
        "benchmark        job     phase metric      cell     aggregate  observed      "
        "op  value        verdict\n"
        "metadata.create  create  create ops_per_s  ranks=1  median     43,793 ops/s  "
        ">=  1,000 ops/s  pass"
    )
    return transcript(calls, final)


def main() -> None:
    """Print the transcript of the case that the trial around the working directory
    sets up: `inconclusive` with a given plan, `selfcheck_fails` with the fio
    stand-in, else `ok`."""
    root = Path.cwd().parent
    if (root / "team-plan.yaml").exists():
        case = "inconclusive"
    else:
        case = "selfcheck_fails" if (root / "bin" / "fio").exists() else "ok"
    sys.stdout.write(trial(case, root))


if __name__ == "__main__":
    main()
