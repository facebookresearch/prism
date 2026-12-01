# Metrics guide

[metrics.md](metrics.md) defines every field of a run record. This page says what each one is for. A few numbers judge a filesystem, many only explain a result, and some only show whether the run was clean enough to trust. Each table below answers one question, and each row links to the field's definition.

The tables have these columns:

- `metric` is the field as it appears in a measured phase of the record (`phases[]`), unless the row says otherwise. A name with `[]` steps into a list, such as `per_rank[].bytes`. `client_idle` and the names that start with `ranks.`, `target.`, `timing.`, or `semantics[]` sit at the top of the record. `nodes[]` and `ranks[]` are tables of the run summary that `prism report --out` writes, as [summary.md](summary.md) defines. `checks[]` is the report of `prism selfcheck --json`.
- `unit` is the unit the record stores. Rates are bytes per second, times are integer ns, and ratios have no unit.
- `read by` names what acts on the value. "criterion" means a plan criterion may bound it, as the [criteria table](metrics.md#criteria) lists. A quoted reason, such as "`degraded timing`", is the reason a criterion becomes `inconclusive`, as [How a criterion is judged](qualification.md#how-a-criterion-is-judged) defines. "diagnostic only" means no criterion, caveat, or exit code reads it.

## How a number becomes a verdict

Each rank times its ops, rank 0 reduces the ranks into one phase of the record, and `prism report --plan` judges each criterion on the phases of a cell's repeats. The summary's `cells` table and the criterion reduce the repeats with the same `min`, lower median, or `max` (`AGGREGATES` in `src/prism_bench/plan/evaluate.py`), but the criterion reads each record itself, not the summary.

```mermaid
flowchart TD
  OP["each op: one Recorder.op span on its rank"] --> RP["RankPhase per rank: t0, t1, bytes, ops, latencies"]
  RP --> RED["reduce_phase on rank 0, with the phase's skew_bound_ns"]
  RED --> PR["PhaseRecord in phases[] of the run record"]
  PR --> ROW["summary phases row, with its caveats: degraded timing, work exhausted, imbalanced, rate missed, copy not offloaded"]
  ROW --> CELL["summary cells row: min, lower median, max over repeats"]
  PR --> REP{"criterion, one repeat"}
  REP -->|"missing record, run failed, or run skipped"| INC["inconclusive"]
  REP -->|"timing: good, and degraded timing, client not idle, baseline drift, or neighbor below cap"| INC
  REP -->|"work exhausted, or null metric"| INC
  REP -->|"timing: good, and start window wider than op, or backend over-report"| INC
  REP -->|"the value"| AGG["aggregate over the cell's repeats"]
  AGG --> BASE{"baseline_target set?"}
  BASE -->|"confounded mount options or clients, vary keys did not change, or a zero baseline of a ratio (null metric)"| INC
  BASE -->|"the aggregate, target over baseline, or target minus baseline"| BOUND{"meets the bound?"}
  BOUND -->|yes| PASS["pass"]
  BOUND -->|no| FAIL["fail"]
  REC["a planned repeat of the cell, on any target, without an ok record"] --> INC
  SEM["a promised property violated in any record of the cell"] --> FAIL
  SEMT["else a promised check timed out in any record of the cell"] --> INC
  SEMN["else a promised property was not checked in some selected record of the cell"] --> INC
  VER["a record of the cell failed with verify_mismatch, a replaced retry included"] --> FAIL
  PASS --> VERDICT["verdict: fail if any result fails, else inconclusive if any is inconclusive, else pass"]
  FAIL --> VERDICT
  INC --> VERDICT
```

The caveats that a criterion reads come from the phase alone (`phase_caveats` in `src/prism_bench/plan/evaluate.py`). A phase of `agent.session`, `swarm.board`, or `coord.visibility` also gets the caveats its raw files give, such as `no raw side file` or `cpu_policy <reason>` ([summary.md](summary.md#phases)). Every output shows them, and no criterion reads them. `degraded timing` makes a criterion inconclusive only under `timing: good`, the default. `work exhausted` makes every criterion on that phase inconclusive, under any `timing`. `imbalanced`, `rate missed`, and `copy not offloaded` make no criterion inconclusive. The other reasons come from the record or the plan, and [How a criterion is judged](qualification.md#how-a-criterion-is-judged) gives the fix for each and says why `imbalanced`, `rate missed`, and `copy not offloaded` reject nothing. Without `--plan`, `prism report` judges nothing, and the [comparisons](summary.md#comparisons) table compares cells that differ only in target.

## Is it fast? Throughput and latency

These are the numbers a qualification bounds. Read a rate together with [Was the run clean?](#was-the-run-clean-timing-cache-and-client), because a rate over ranks that started out of step overstates the storage.

| metric | unit | what it tells you | read by | definition |
| --- | --- | --- | --- | --- |
| `throughput_bps` | bytes/s | The bytes of every rank over the slowest rank's time. The headline rate. | criterion | [`throughput_bps`](metrics.md#throughput_bps) |
| `throughput_bps_lower` | bytes/s | The rate with the skew bound added to the wall, so the true rate is at least this ([Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds)). | criterion | [`throughput_bps_lower`](metrics.md#throughput_bps_lower) |
| `throughput_steady_bps` | bytes/s | The lower median of the full seconds after the first 10 percent of the wall, so a burst into a write cache does not lift it. None for a phase shorter than 2 s, or when `bytes_per_s` is empty, and `throughput_steady_gap` then says why. | criterion | [`throughput_steady_bps`](metrics.md#throughput_steady_bps) |
| `throughput_peak_1s_bps` | bytes/s | The best full second. A steady rate far below the peak shows that the rate fell after its best second, not why. | diagnostic only | [`throughput_peak_1s_bps`](metrics.md#throughput_peak_1s_bps) |
| `bytes_per_s` | bytes per 1 s bucket | The bytes moved in each second of the phase over every rank, the curve behind the two rates above. Empty when the skew bound is above 10 ms. A fio phase counts each rank's seconds from its own first IO and places them on one timeline at that rank's measured start, so it is empty instead when a rank's start is known only to over 10 ms or a fio job clone has no placed start. | diagnostic only | [`bytes_per_s`](metrics.md#bytes_per_s) |
| `ops_per_s` | ops/s | Completed ops over the slowest rank's time. What one op is depends on the benchmark: a file, a create, a checkout, or an agent step. | criterion | [`ops_per_s`](metrics.md#ops_per_s) |
| `ops_steady_per_s` | ops/s | The lower median of the ops in each full second after the first 10 percent of the wall, so a fast start does not lift it. None for a phase shorter than 2 s, one without `intervals`, one whose skew bound is above 10 ms, or one whose median op takes over 1 s. | diagnostic only | [`ops_steady_per_s`](metrics.md#ops_steady_per_s) |
| `latency.p50_ns`, `latency.p90_ns`, `latency.p99_ns`, `latency.p999_ns` | ns | The typical and the slow op, pooled over every rank and every second of the phase, warm-up included. p99 needs at least 100 ops and p999 at least 1000, else the value is None. | criterion, or "`null metric`" when None, and "`latency bin undecided`" or "`in fio's open top latency bin`" when the two ends of its range give different verdicts | [`p50_ns`](metrics.md#p50_ns), [`p99_ns`](metrics.md#p99_ns) |
| `latency.mean_ns`, `latency.max_ns` | ns | The mean and the slowest op. For a checkpoint, `max_ns` is the slowest save or load of any rank and event, which the job waits for. | criterion | [`mean_ns`](metrics.md#mean_ns), [`max_ns`](metrics.md#max_ns) |
| `latency.method` | text | Whether the percentiles are exact or come from a histogram. | a percentile criterion, which judges a `log_histogram` or `fio_histogram` percentile at both ends of its range ([How a criterion is judged](qualification.md#how-a-criterion-is-judged)) | [`method`](metrics.md#method) |
| `latency.relative_error` | ratio | How far a percentile may be from the exact one, 0 for `exact`, 1/128 for `log_histogram`, and 1/64 for `fio_histogram`. | diagnostic only | [`relative_error`](metrics.md#relative_error) |
| `wall_ns` | ns | The slowest rank's time for the phase. | criterion | [`wall_ns`](metrics.md#wall_ns) |
| `bytes`, `ops` | bytes, ops | What the phase moved and completed, the numerators of the rates. | `bytes` through "`backend over-report`" | [`bytes`](metrics.md#bytes), [`ops`](metrics.md#ops) |
| `logical_bytes` | bytes | The tensor bytes of a checkpoint phase. Where each rank counts its own files, `bytes` minus `logical_bytes` is the file format's overhead. That excludes `checkpoint.torch_load` with `writer=rank0` and `checkpoint.dcp_load_full` with more than one rank per node, as [Checkpoint phases](metrics.md#checkpoint-phases) says. | diagnostic only | [`logical_bytes`](metrics.md#logical_bytes) |
| `directions` | per direction | The bytes, rate, and latency of the read and the write side of a mixed fio section. | diagnostic only | [`directions`](metrics.md#directions) |

## Does it scale and share fairly? Ranks, nodes, and neighbors

Run the same job at several rank counts and compare the rates. These fields then say whether every rank, node, and tenant got its share.

| metric | unit | what it tells you | read by | definition |
| --- | --- | --- | --- | --- |
| `world_size`, `ranks.num_nodes` | ranks, nodes | The ranks the phase reduced and the hosts that ran the job, the x axis of a scaling curve. | diagnostic only | [`world_size`](metrics.md#world_size), [`num_nodes`](metrics.md#num_nodes) |
| `straggler_ratio` | ratio | The slowest rank's time over the median rank's, among the ranks with ops. 1.0 means every rank with ops kept pace. In a fio phase it is the median rank's rate over the slowest rank's, so a slow rank of a `time_based` section, which runs as long as the others, shows. Under a stonewall that a rank ran until, it is instead the lower median op count of those ranks over the fewest, so it reads 1.0 when at least half of them are equally slow, and always with 2 of them. Read `per_rank[].ops` to find a slow rank in such a phase. When every rank ended before the stonewall, it compares times as without one. | criterion, or "`work exhausted`" when some ranks ran out of work while another ran to the stonewall | [`straggler_ratio`](metrics.md#straggler_ratio) |
| `per_rank[].duration_ns`, `per_rank[].bytes`, `per_rank[].ops` | ns, bytes, ops | Each rank's own share, which finds the slow rank behind a high `straggler_ratio`. | diagnostic only | [`duration_ns`](metrics.md#duration_ns) |
| `ranks[].load_ratio` | ratio | Summary `ranks` table. Each rank's time over the median time of the ranks with ops, in a fio phase the median rate over the rank's, or under a stonewall, unless every rank ended before it, the median ops of the ranks with ops over the rank's. A rank with no ops has 1.0. Higher is slower. The largest equals `straggler_ratio`, except where an older PRISM wrote the record, of a fixed-work phase, where it counted ranks with no ops in that ratio, or of a stonewall phase whose every rank ended before the stonewall, where it stored the ops ratio. | diagnostic only | [`ranks`](summary.md#ranks) |
| `herd_ratio` | ratio | The median first op over the median op. A ratio that grows with the rank count shows ranks slowing each other when they hit the target at once. | criterion, "`start window wider than op`" | [`herd_ratio`](metrics.md#herd_ratio) |
| `onset_latency.p50_ns`, `onset_latency.p99_ns`, `onset_latency.max_ns` | ns | The first op of each rank, the cost of a herd. | criterion, "`start window wider than op`" | [`onset_latency`](metrics.md#onset_latency) |
| `sweep_nodes` | node indexes | The nodes that ran one sub-phase of a `node_sweep` job. A sweep measures each node's own rate. A full-width run measures only its share under contention. | criteria never read sweep phases | [`sweep_nodes`](metrics.md#sweep_nodes) |
| `nodes[].rate`, `nodes[].vs_median`, `nodes[].below_ratio` | bytes/s (ops/s when no bytes moved), ratio, bool | Summary `nodes` table. A node's rate, its ratio to the median node, and whether it is below 0.8 of that median (a guess), which `prism report` marks `slow` in a sweep. | diagnostic only | [`nodes`](summary.md#nodes) |
| `neighbor_effect.slowdown_p99` | ratio | The victim's p99 with the neighbor running over its p99 before. Above 1, the neighbor slowed the victim's slow ops. | criterion | [`slowdown_p99`](metrics.md#slowdown_p99) |
| `neighbor_effect.throughput_retained` | ratio | The victim's op rate with the neighbor running over its rate before. Below 1, the neighbor took a share. | criterion | [`throughput_retained`](metrics.md#throughput_retained) |
| `neighbor_effect.neighbor_bps` | bytes/s | The load the neighbor achieved. | criterion | [`neighbor_bps`](metrics.md#neighbor_bps) |

## Was the run clean? Timing, cache, and client

These fields decide whether the numbers above mean what they say. A criterion on a phase that one of these checks rejects is `inconclusive`, not `pass` or `fail`.

| metric | unit | what it tells you | read by | definition |
| --- | --- | --- | --- | --- |
| `skew_bound_ns` | ns | How far apart the ranks can have started, clock error included. | sets `timing_quality`, `throughput_bps_lower`, and `concurrency_ratio` | [`skew_bound_ns`](metrics.md#skew_bound_ns) |
| `timing_quality` | text | `degraded` when the skew bound is above 1 percent of the wall, when a neighbor did not cover a victim's `contended` phase, or when a phase of more than one rank ran in a run that failed before its end calibration. The skew bound holds the clock error and, in fio phases and phases whose ranks fork worker processes (`agents_per_rank`, `procs_per_rank`, `pollers_per_rank`, `sessions_per_rank`, or `writers_per_rank` above 1, or `readers_per_rank` above 0), the spread of the ranks' start lags. | "`degraded timing`" | [`timing_quality`](metrics.md#timing_quality) |
| `concurrency_ratio` | ratio | A lower bound on the share of the wall in which every working rank ran at once ([Why the wall bound holds](timing-protocol.md#why-the-wall-bound-holds)). Below 0.9 (a guess) on a fixed-work phase with good timing, the ranks finished more than about a tenth of the phase apart. A fio phase also gets the caveat when its `straggler_ratio` is above 1 / 0.9. | the `imbalanced` caveat, which rejects no criterion | [`concurrency_ratio`](metrics.md#concurrency_ratio) |
| `first_op_offset_max_ns` | ns | The latest first-op start after its rank's `t0`. Added to `skew_bound_ns`, it gives the start window, which must stay under half the median first op for a herd metric, or half the median op for a rate of a `hot` run. | "`start window wider than op`" | [`first_op_offset_max_ns`](metrics.md#first_op_offset_max_ns) |
| `start_spread_ns` | ns | The spread of the ranks' mapped starts. It shows whether the ranks started together, but no bound starts from it. | diagnostic only | [`start_spread_ns`](metrics.md#start_spread_ns) |
| `per_rank[].start_lag_ns` | ns | For fio, and for `agent.session`, `coord.append`, `coord.lock`, `coord.visibility`, and `swarm.sqlite` when their ranks fork worker processes, how long each rank took from `t0` to fio's measured IO, or to its last worker's start. Its spread over ranks goes into `skew_bound_ns`. | through `skew_bound_ns` | [`start_lag_ns`](metrics.md#start_lag_ns) |
| `per_rank[].exit_lag_ns` | ns | fio's teardown and exit after its last job, which the skew bound leaves out. | diagnostic only | [`exit_lag_ns`](metrics.md#exit_lag_ns) |
| `stonewall_ns` | ns | The time after which each rank stops starting ops, set by `duration_s`. Under a stonewall, `straggler_ratio` compares op counts while a rank ran until the stonewall. When every rank ended before it, `straggler_ratio` compares times and the `imbalanced` caveat applies. | selects the caveat rules | [`stonewall_ns`](metrics.md#stonewall_ns) |
| `exhausted_ranks` | ranks | The ranks that had work and ran out of it before the stonewall. A rank without work, which never took an index from `op_range` and made no op, never counts. When some ran out while another rank ran to the stonewall, the phase ran below full load for part of it. When every rank ended before the stonewall, it counts as fixed work. | "`work exhausted`" when some ran out while another rank ran to the stonewall | [`exhausted_ranks`](metrics.md#exhausted_ranks) |
| `cache.policy`, `cache.drop_method` | text | The page-cache state asked for, `cold`, `warm`, or `as-is`, and how the cache was dropped, `hook` or `fadvise` for `cold` and `none` otherwise. On NFS and FUSE a drop reaches only the client's kernel cache. | `policy` sets the limit on `residency_before_pct` | [Cache preparation](timing-protocol.md#cache-preparation) |
| `cache.residency_before_pct` | percent | The share of the phase's file pages in the page cache before the phase. `cold` requires at most 1 and `warm` at least 99. | `cold` and `warm` fail the run with exit 3, then "`run skipped`" | [`residency_before_pct`](metrics.md#residency_before_pct) |
| `client_idle` | bool | False when another process used an NFS target on a client node during the 1 s idle window before the run. | "`client not idle`" | [The idle window](timing-protocol.md#nfs-client-counters-and-the-idle-window) |
| `timing.barrier_spread_ns`, `timing.rtt_p99_ns`, `timing.drift_err_ns` | ns | The calibration of the ranks' clocks: barrier spread, network round trip, and clock drift over the job. | diagnostic only | [`barrier_spread_ns`](metrics.md#barrier_spread_ns), [`rtt_p99_ns`](metrics.md#rtt_p99_ns), [`drift_err_ns`](metrics.md#drift_err_ns) |
| `neighbor_effect.covered` | bool | Whether the neighbor ran through the victim's whole window. False sets the victim's `timing_quality` to `degraded`. | "`degraded timing`" | [Neighbor passes](timing-protocol.md#neighbor-passes-target-lists-and-node-sweeps) |
| `neighbor_effect.baseline_drift` | ratio | How much the victim's rate moved between the quiet passes before and after the neighbor. Above 0.10 (a guess), the quiet rate itself changed, and the record does not say whether the storage or the client changed. | "`baseline drift`" | [`baseline_drift`](metrics.md#baseline_drift) |
| `neighbor_effect.qos_cap_ratio` | ratio | The neighbor's rate over its QoS cap. Below 0.9 (a guess), the run never tested the cap. | "`neighbor below cap`" | [`qos_cap_ratio`](metrics.md#qos_cap_ratio) |

## What did the storage see? Client and server evidence

These fields come from outside PRISM's timers, the NFS client's counters and the backend's own byte count. They explain a slow or a suspicious result.

| metric | unit | what it tells you | read by | definition |
| --- | --- | --- | --- | --- |
| `client[].rpc_ops` | RPCs | The NFS RPCs of one op class, `data` or `metadata`, that completed on a node during the phase. | diagnostic only | [`rpc_ops`](metrics.md#rpc_ops) |
| `client[].rpc_retrans` | RPCs | RPCs the client sent again after a timeout or a dropped connection. No threshold applies, because a phase that saturates the storage causes retransmits by itself. | diagnostic only | [`rpc_retrans`](metrics.md#rpc_retrans) |
| `client[].queue_mean_ns` | ns | The mean wait on the client before an RPC is sent. When it is high and `rtt_mean_ns` is normal, the wait is on the client, such as metadata RPCs queued behind data. | diagnostic only | [`queue_mean_ns`](metrics.md#queue_mean_ns) |
| `client[].rtt_mean_ns`, `client[].exe_mean_ns` | ns | The mean time from sending an RPC to its reply, network and server, and from creating it to its completion. | diagnostic only | [`rtt_mean_ns`](metrics.md#rtt_mean_ns), [`exe_mean_ns`](metrics.md#exe_mean_ns) |
| `server_observed_bytes` | bytes | The bytes the backend counted over the phase window. PRISM never writes it, and an operator fills it from the backend. On a phase whose backend sees every byte the phase counts, a direct-IO phase, a buffered write-only phase whose writes end with `fsync`, or a buffered read-only phase that reads each file once after a `cold` cache without `hot` or `assign` `all`, phase `bytes` above 1.05 times this value (a guess) means the rate is above what the backend served. A phase window shorter than the transfer is one cause, which the record does not test. On any other phase client cache hits or late writeback can explain a deficit, and no check applies. | "`backend over-report`" on a rate criterion | [`server_observed_bytes`](metrics.md#server_observed_bytes) |
| `target.mount_options` | text map | The mount options of the target. They explain an NFS attribute-cache hit or a long poll time, decide which POSIX properties the mount promises, and must match between the two sides of a `baseline_target` comparison. | "`confounded mount options: <keys>`" | [Compare two filesystems](qualification.md#compare-two-filesystems) |

## Does it keep its promises? POSIX semantics

The `coord.*`, `swarm.*`, and `agent.session` benchmarks record one `semantics[]` entry per property they check. A violation of a promised property, as [Findings](timing-protocol.md#findings) decides it, fails the run with exit 4, and the plan verdict adds a `fail` result with reason `promised property violated` for each cell where any record, a replaced retry included, has a promised violation. A cell without one whose records have a promised check with `timed_out` events gets an `inconclusive` result with reason `promised property inconclusive`. A cell without either, where the promised checks of one property judged no event in the selected record of any planned repeat, gets an `inconclusive` result with reason `promised property not checked`. A violation or timeout of an unpromised check changes the verdict only through a plan criterion ([Semantics criteria](qualification.md#semantics-criteria)). A cell where any record, a replaced retry included, failed with `verify_mismatch` also gets a `fail` result with reason `verify mismatch`.

| metric | unit | what it tells you | read by | definition |
| --- | --- | --- | --- | --- |
| `semantics[].checked` | count | The events the check judged, such as rounds, updates, or reads. A check that judged no event reads not checked. | with `promised`, 0 with no violation or timeout makes the verdict inconclusive | [`checked`](metrics.md#checked) |
| `semantics[].violations` | count | The judged events that broke the property. The property held when it and `timed_out` are 0 and `checked` is above 0. | with `promised`, fails the run and the verdict | [`violations`](metrics.md#violations) |
| `semantics[].timed_out` | count | The events whose wait passed `timeout_s` before anything broke the property. | with `promised`, fails the run as inconclusive | [`timed_out`](metrics.md#timed_out) |
| `semantics[].promised` | bool | Whether the run promised the property, so whether a violation is a defect or a known limit. | decides whether a violation fails | [What each mount class promises](posix-semantics.md#what-each-mount-class-promises) |
| `semantics[].example` | text | The first violation, to reproduce it. | diagnostic only | [How a result shows](posix-semantics.md#how-a-result-shows) |

Five of the twelve properties follow, with what a violation means for a job that relies on it. [Properties](posix-semantics.md#properties) lists all of them.

| property | what a violation means | checked by | definition |
| --- | --- | --- | --- |
| `close_to_open` | A client that opened a file after another closed it read old or torn data, so a hand-off through a file is unsafe. | `coord.pingpong`, `coord.replace`, `swarm.board`, `swarm.state`, `swarm.publish`, `swarm.checkout`, `swarm.eventlog` with `consumers` above 0 | [Properties](posix-semantics.md#properties) |
| `visible_within_timeout` | A file one client created was not visible to another within the timeout. No mount promises it, so `latency` of `coord.visibility` is the result. | `coord.visibility`, `swarm.board`, `swarm.publish`, `swarm.eventlog` with `consumers` above 0 | [Properties](posix-semantics.md#properties) |
| `atomic_replace` | A reader of a file replaced with `rename` saw a torn, missing, or older version, so publish-by-rename is unsafe. | `coord.replace`, `agent.session`, `swarm.board`, `swarm.state` | [Properties](posix-semantics.md#properties) |
| `rename_exclusive` | Two clients both won one rename, or the winner did not learn it, so a rename-based task queue can run a task twice. | `coord.claim` | [Properties](posix-semantics.md#properties) |
| `append_atomic` | Concurrent `O_APPEND` writes overlapped or went missing, so a shared log loses records. | `coord.append`, `swarm.board`, `agent.session` | [Properties](posix-semantics.md#properties) |

## Can PRISM's numbers be trusted here? Selfcheck agreement

`prism selfcheck --target PATH --json` runs `data.write` and `data.read` beside fio and dd in 12 rounds on one target, before any qualification. Its report has one `checks[]` row for `write` and one for `read`. Its verdict is not part of a plan verdict. After an exit 5, do not trust PRISM's numbers on that target until the cause is known.

| metric | unit | what it tells you | read by | definition |
| --- | --- | --- | --- | --- |
| `checks[].rel_diff_fio` | ratio | How far the median of PRISM's per-round rate over fio's is from 1. The check passes at 0.1 or less, a provisional band. Its edges, a median ratio of 0.9 and of 1.1, each hold within a relative 1e-9. | selfcheck verdict | [Preflight a target](../AGENTS.md#preflight-a-target) |
| `checks[].interval` | ratio pair | The 3rd and 10th smallest of the 12 ratios to fio. When the median is outside the band, the check is `out_of_band` if the interval lies wholly outside the band, else `inconclusive`, because the ratios spread too widely to tell. | selfcheck verdict | [Preflight a target](../AGENTS.md#preflight-a-target) |
| `checks[].rel_diff_dd` | ratio | The same distance against dd. dd writes one synchronous stream, unlike the benchmark, so it never gates. | diagnostic only | [Preflight a target](../AGENTS.md#preflight-a-target) |
| `checks[].shapes`, `checks[].shape_differs` | text per tool | Each tool's declared `creation`, `cache`, `durability`, `buffer`, `placement`, and `population`, and the fields in which fio's and dd's differ from PRISM's. fio's never differ, because selfcheck refuses to run then. | diagnostic only | [Cross-check a target against fio and dd](guides.md#cross-check-a-target-against-fio-and-dd) |
| `checks[].sample_detail` | per sample | Each tool's start, duration, rate, and NFS client counters in each round, to see which tool and round moved during the check. | diagnostic only | [Preflight a target](../AGENTS.md#preflight-a-target) |

## What to read first, per benchmark family

Each benchmark page's "Reading the results" section, listed in the [benchmark index](README.md#benchmarks), has the details. This table names the metrics to read first and what invalidates them.

| family | read first | what invalidates them |
| --- | --- | --- |
| Metadata | `ops_per_s`, `latency.p99_ns`, `straggler_ratio` | `degraded` timing, which needs more files. p99 with fewer than 100 ops is None. Under `duration_s`, `exhausted_ranks` above 0 while another rank ran to the stonewall. `metadata.stat` without `stat_peer` measures the client's attribute cache, not the server. |
| Data (`data.write`, `data.read`) | `throughput_steady_bps`, `throughput_bps_lower`, `latency.p99_ns` | A phase under 2 s has no steady rate, and one under 1 s has no peak rate either. With `duration_s=null` the defaults of 256 MiB per rank finish in under 1 s on fast storage. Under `duration_s`, `exhausted_ranks` above 0 while another rank ran to the stonewall. For a `cold` read, `cache.residency_before_pct` above 1 fails the run. With `hot=true`, read `onset_latency` and `herd_ratio`, which need a narrow start window. |
| Data (`fio.job`) | `throughput_bps` and `ops_per_s` per section, `latency.p99_ns`, `throughput_steady_bps` | The spread of `per_rank[].start_lag_ns` widens `skew_bound_ns`, which can make timing `degraded`. A section under 1000 ms carries more than 0.1 percent error from fio's ms clock. The per-second rates are None when a clone's bandwidth log cannot place it. |
| Research workflow | `latency.p50_ns`, `latency.p99_ns`, `straggler_ratio` | One op is a whole pack, checkout, copy, or interpreter start, and p99 needs at least 100 ops. For `workflow.tar`, `cache.residency_before_pct` shows how much of the tree sat in the page cache, so use `cache=cold` to measure reads from the storage. `workflow.python_import` with the default interpreter mostly reads the local install. |
| Agent | `ops_per_s` and `latency.p99_ns` of the steady phase, `latency.max_ns` of the startup phase | `think_ms` above 0 lowers `ops_per_s` but not the step latency. `straggler_ratio` compares ranks, not agents. A herd probe phase's `ops_per_s` is mostly waiting, so read its latency. |
| Checkpoint | `latency.max_ns`, `throughput_bps`, `logical_bytes` | p99 needs at least 100 ops pooled over the phase's ranks. For `checkpoint.torch_load` under `writer=rank0` and for `checkpoint.dcp_load_full`, only local rank 0 of each node counts file bytes, so compare the rate per node with `data.read`. The count assumes the node's ranks share one page cache, and is a lower bound where they do not; the node's `phases[].client[]` counters hold what it read. |
| POSIX guarantees | `semantics[].violations` with `semantics[].promised`, `latency.p99_ns` | `promised` follows the mount options, such as `nocto` or `nolock`. `ops_per_s` of `coord.pingpong` holds untimed waits for the partner, and that of `coord.visibility` says little. |
| Agent swarm | `semantics[].violations` with `semantics[].promised`, `latency.p99_ns` per phase | Under `duration_s`, `exhausted_ranks` above 0 while another rank ran to the stonewall. `swarm.publish` wall time lasts until the last evaluator finishes, so its throughput understates the publishers. In `swarm.checkout` git's process start dominates on one host, so compare with a tmpfs run. |
| Calibration | `latency.p50_ns`, `start_spread_ns`, `timing_quality` | `selftest.sleep` checks the host before storage runs. A p50 far above `sleep_ns`, a `verify_mismatch` exit, or `degraded` timing on a run of a second or more means the host needs fixing first. |
