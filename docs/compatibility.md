# Compatibility

This page says what stays the same between PRISM releases and what may change. PRISM is at version `0.1.0.dev0`, before its first release, so it promises no deprecation period yet. Each change below that breaks a promise goes under "Changed" in [CHANGELOG.md](../CHANGELOG.md), with the command, field, or param that replaces the old one.

## What is public

- The `prism` command: its subcommands, flags, and arguments, as [cli.md](cli.md) lists them. `python tools/gen_docs.py` writes that page from the parser, and CI runs `python tools/gen_docs.py --check`, so the page always matches the code.
- Exit codes and error kinds, as the table in [AGENTS.md](../AGENTS.md#exit-codes) lists them.
- The JSON documents that PRISM writes and reads: the record, the plan, the site profile, the summary, the report, the campaign, the facts, the interview answers, the CPU policy document that a site's `cpu_policy` collector prints (`prism.cpu_policy/v1`), the cross-check document that `tools/xcheck/kit.py` writes and `prism report --xcheck` reads (`prism.xcheck/v1`), and the noise document that `prism report --campaign` writes and `--noise` reads (`prism.noise/v1`). Each has a schema id, such as `prism.record/v2`, and a schema file in `schemas/`.
- What `--json` prints on stdout.
- Scenario names, their params, and each scenario's `version`.

The Python modules of `prism_bench` are not public. Any module, function, or class may move, change, or go in any release. The examples in [metrics.md](metrics.md) and [timing-protocol.md](timing-protocol.md) import them to show the math, and CI runs those examples, so they always match the code of the same commit.

## Where each command runs

PRISM measures a filesystem from a Linux host. Its CI runs the whole unit suite and every benchmark on Linux, and a client job on macOS. No CI job runs PRISM on FreeBSD or another system.

| Command | Linux | macOS | Other systems |
| --- | --- | --- | --- |
| `prism run`, `prism selfcheck`, `prism env --target` | Runs | Exits 3 with kind `missing_dependency` before any rank connects or any file is written | Same as macOS |
| `prism launch` | Runs | Not tested. A `prism run` rank it starts exits 3 as above, and so does the launch. Ranks keep running when the launcher dies, since macOS lacks prctl(2) | Not tested |
| `prism remote` with a Slurm site | Runs | Runs | WSL2 runs it. Native Windows exits 3, as below |
| `prism remote submit`, `status`, `follow`, `fetch`, `cancel`, and `campaigns` with `sites/local.yaml`, a campaign on this host | Runs | Exits 3 with kind `missing_dependency` at `scheduler` before the first step, because the local scheduler reads `/proc` and uses `setsid` and `flock` | Same as macOS |
| `prism report`, `prism plan`, `prism list`, `prism describe`, `prism schema`, `prism env` without `--target` | Runs | Runs | Not tested |
| `prism site init`, `prism remote probe`, and `prism remote site` when they probe this host | Runs. On a host without `findmnt` the facts list no mounts and warn that they are unknown | Exits 3 with kind `missing_dependency` at `access`, because the probe needs `timeout` and `getent`, which macOS lacks | Exits 3 the same way on a host without `timeout`, `getent`, or `sha256sum` |

The benchmark commands need Linux because they read `/proc/self/mountinfo` to find each target's mount. Off Linux, or on a Linux host that cannot read that file, they stop with one error, such as `prism run needs Linux mount information from /proc/self/mountinfo, which this darwin host cannot read; run it on a Linux host, such as a cluster node through prism remote`. `tests/unit/test_platform_limits.py` pins that error for each command, and CI's macOS job runs the client commands of the table from a clean wheel install and checks that the benchmark commands, a probe of the runner, and a status of `sites/local.yaml` exit 3 there. A campaign command of a site that runs its jobs on this host stops the same way before its first step when this host is not Linux, cannot read `/proc`, or lacks `setsid` or `flock` on `PATH`, as [Campaigns on this host](remote.md#campaigns-on-this-host) says. The probe names the tools a host lacks and exits 3, so it never reports such a host as one without Python or a home dir. On a Linux host without `findmnt`, such as a musl host without util-linux, it lists no mounts and warns that they are unknown, so `prism site init` and `prism remote site` print that warning, and `prism remote deploy` and `prism remote submit`, which read only the host's libc from the probe, go on. Submit then warns for each canary target that the login node could not check. On native Windows, whose Python lacks the POSIX modules PRISM imports, every command, `--help` and `--version` included, exits 3 with kind `missing_dependency` before the CLI loads and asks for WSL2, which the Linux column covers. A macOS or FreeBSD value in [metrics.md](metrics.md#sources) comes from a record that another tool writes in PRISM's format, not from a PRISM run there.

## CLI flags

- A release that removes or renames a subcommand or a flag, or changes what a flag does by default, lists it under "Changed".
- A new flag keeps the old behavior when it is not given.
- With `--json`, every command but `prism launch` and `prism remote follow` prints one JSON document on stdout, errors included, unless a signal stops it or its stdout is closed. `prism remote follow --json` prints JSON Lines, one JSON document per line, as [Follow](remote.md#follow) describes. `prism launch --json` prints only a launcher error as JSON and passes each rank's stdout through unchanged, so it prints what the ranks print: text, or one JSON document from each rank whose command prints one. `tests/unit/test_cli_contract.py::test_stdout_is_one_json_document`, `tests/unit/test_stated_contracts.py::test_launch_passes_rank_stdout_through`, and the output table in [remote.md](remote.md#exit-codes) pin that.

## Exit codes

- Each `ErrorKind` in `src/prism_bench/errors.py` fixes one exit code. A kind keeps its code, and a code keeps its meaning. `tests/unit/test_errors.py::test_exit_code_table` pins the table.
- A new kind joins the code whose meaning fits it, and the same change updates the table in AGENTS.md and that test.
- Exit 70 always means a bug in PRISM.

## JSON schemas

- Removing or renaming a field, or changing its unit or meaning, bumps the schema id, for example from `prism.record/v1` to `prism.record/v2`. `tests/unit/test_cli_contract.py::test_schema_matches_file` fails when a schema changes without its file.
- A new field keeps the schema id. It has a default, usually null, so PRISM still reads documents written before the field existed.
- PRISM reads every schema id that its models list. `prism report` reads records with `schema_version` `prism.record/v1` and `prism.record/v2`.
- An older PRISM does not read a newer document. A record that holds a field the reader does not know, or a schema id it does not list, fails with exit 2 and kind `validation`, which names the field. Read records with the PRISM that wrote them, or a newer one.

## Scenarios

- A change to what a default run of a scenario measures, such as its op, its timed span, a default, or its data, raises the scenario's `version`. Each record holds `scenario_version`, and the summary never pools records of two versions in one cell.
- A new param defaults to the old behavior. Renaming or removing a param, or changing what its default means, also raises `version`, and the same change updates every plan in `examples/` that names it.
- Removing a scenario makes `prism run <name>` exit 2 with kind `unknown_scenario`, and `prism plan validate` rejects a plan that names it.

[REVIEW.md](../REVIEW.md) holds the review rules behind this page: I11 for schemas, I13 for exit codes, and B11, B12, and B14 for scenarios.
