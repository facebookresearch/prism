# Run rules

These rules say when a PRISM result can be published or put beside another site's. A result that breaks one can still be useful, as long as it says which rule it broke.

## What a result is

A result is the records of one plan, the summary and verdict that `prism report --plan` gives them, and the disclosure that `prism report` builds from them and `--out` writes as `disclosure.json` ([Disclosure](summary.md#disclosure)). PRISM reports no composite score: each answer keeps its own metric, unit, and target.

## Rules for any published result

1. Run one benchmark at a time on a storage system, as [scheduling.md](scheduling.md#run-one-benchmark-at-a-time-on-a-storage-system) says. The disclosure's `schedule` lists every pair of runs on one mount source whose windows overlap.
2. Cross-check each target with `prism selfcheck` first, and publish no result from a target whose selfcheck does not pass.
3. Run the plan as two campaigns on different days, from one build, and report them together with `prism report --campaign DIR --campaign DIR`. The verdict is then the worst campaign's, so it holds only when both agree ([Report a campaign](remote.md#report-a-campaign)).
4. Keep every attempt. `--campaign` counts every attempt of each plan cell, so a cell with an attempt that left no record reads `inconclusive` even after a retry passed ([Survivorship](qualification.md#survivorship)).
5. Name the build. Every record names its build in `tool.source_digest`, and a result has one build. Give the public commit that built it with the result.
6. Do not tune between campaigns. Every record keeps each node's mount options, and the disclosure lists the mount options that every target and node of a mount source holds, the effective NFS options when every node recorded them, and the names of those that differ.
7. Do not publish the rate of a hollow point, such as one with fewer than 3 repeats, degraded timing, or work exhausted, as [Cell and point](terms.md#cell-and-point) lists.
8. Publish system labels, never product or site names. `prism report --label TARGET=NAME` renames a target. Scrub records with `tools/scrub_records.py` before they leave your site.
9. Give the source and license of every profile that the plan names, as [agent-profiles.md](agent-profiles.md) lists them.

## Related suites and what PRISM borrows

Each item restates the suite's own documentation, linked below.

- MLPerf Storage measures how many simulated accelerators a storage system keeps busy, and a result is valid only when they stay busy for at least a threshold share of the time.
- IO500 sets its stonewall to 300 s, so that every create and write phase runs for at least 300 s. PRISM's timed phases stop at `duration_s`.
- SPECstorage Solution 2020 measures file server throughput and response time, and requires a full disclosure report, enough to reproduce the result, for any result that is disclosed. PRISM builds a disclosure with every report.

PRISM combines no phases or benchmarks into one score.

Sources: the [MLPerf Storage results](https://mlcommons.org/benchmarks/storage/) and [repository](https://github.com/mlcommons/storage), the [IO500 submission rules](https://io500.org/rules/submission) and [submission page](https://io500.org/submission), and the [SPECstorage Solution 2020 run and reporting rules](https://www.spec.org/storage2020/docs/runrules.pdf).
