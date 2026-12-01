# fio.job: Standard fio jobs as measured phases: raw data-path limits

Runs each section of a packaged or user fio job file as one measured phase on every rank, and records fio's own bytes, IO count, completion-latency histogram and per-second bandwidth log in PRISM's record format.

The [benchmark page](../../src/prism_bench/scenarios/docs/fio.job.md) is the reference for running this benchmark.

## What it measures

Sustained bandwidth and IO rate of the storage under fio's standard access patterns: large sequential reads and writes (512 KiB, queue depth 64), and in `full` and `tiny` also 4 KiB random reads and writes (queue depth 256) and an 80/20 random read/write mix at 64 KiB. fio does and times the IO. PRISM places the files, prepares nothing in the cache, and rebuilds the timed window from fio's json+ output and bandwidth logs.

**One op:** One IO request of the fio job, counted when it completes after `ramp_time` (`read.clat_ns.N + write.clat_ns.N` over the section's job clones).

- Each section other than `global` is one phase, in file order, kind measured, cache policy as-is, so no cache drop runs before a section.
- Bytes come from fio's `io_bytes`, ops from the sample count `clat_ns.N`, and latency from the `clat_ns` bins. PRISM never reads fio's `total_ios`, `bw`, `iops` or `lat_ns`.
- Default job `fast`: two sections, `read-throughput` and `write-throughput`, with `size=8G`, `numjobs=32`, `io_uring`, `direct=1`, `refill_buffers=1`, `ramp_time=30s`, `runtime=300` and `time_based=1`.
- `full` adds `read-iops` and `write-iops` (4 KiB, iodepth 256) and `read-and-write-80` (randrw, rwmixread=80, 64 KiB, iodepth 32). `tiny` runs the same five sections on 8 MiB files for 20 s, and its first line says it is not for qualification.
- The sections of every packaged job share files, because `filename_format` has no `$jobname`. So `write-throughput` overwrites the files that `read-throughput` just read.
- PRISM does not check data content: `verify` is a no-op. Content checks need fio's own `verify=` options in the job file.
- Each rank is one PRISM process. It does not make the IO calls itself: it starts the `fio` binary as a child process in a new session, and fio starts one process per job clone, 32 per rank under `numjobs=32`, each of which runs in a session of its own and makes the opens and the io_uring reads and writes. fio's job file does not set `thread`, so the clones are processes, as the benchmark page says.
- Each phase writes fio's json+ output (`out.json`) and one 1 s bandwidth log per clone (`bw_bw.<n>.log`, n from 1) to a temporary directory that Python's `tempfile` makes in its default location (`$TMPDIR` when set, by default `/tmp`), not on the target, and removes it after parsing. Rank 0 keeps each rank's json+ document beside the record as `<run_id>-fio/r<rank>-<phase>.json`.
- Under `fast` every rank uses its own 32 files `testfile.0.0` to `testfile.31.0`, one per clone, in `<target>/prism-fio-<run_id>/r<rank>/`. No file is shared between ranks.

## Where things are

Callers on the left, the storage under test in the middle, files on the right. Each step lights up the calls it makes and the files they touch.

![Where things are: Standard fio jobs as measured phases: raw data-path limits](figures/map/fio.job.svg)

## Phase by phase

One numbered panel per phase, top to bottom: who calls, which calls with which flags and sizes, which files, and whether the panel is timed.

![Phase by phase: Standard fio jobs as measured phases: raw data-path limits](figures/story/fio.job.svg)

## Every call in order

Time runs down the page. Each column is a caller, and each arrow is one system call, or a short group of calls, with the file it names.

![Every call in order: Standard fio jobs as measured phases: raw data-path limits](figures/seq/fio.job.svg)

## Runs on

**CPU.** CPU only. Each rank is a PRISM process that starts the fio binary as a child process, and fio's job processes do the IO. There is no GPU, torch or CUDA code path in the module.

- Requires `fio` on PATH, the scenario's only declared requirement. Without it the run fails with exit 3, `missing_dependency`.
- Needs O_DIRECT when any section sets `direct=1` or `buffered=0`, as every packaged job does. Setup runs `probe_direct` first, and tmpfs or a target that rejects O_DIRECT fails with exit 3, `direct_io_unsupported`.
- The packaged jobs use `ioengine=io_uring`, so the kernel and the fio build must support io_uring (inferred from the job files, since PRISM does not probe it).
- fio 3.36 or later reports `job_start` for each clone. On older fio, PRISM sends SIGUSR1 at `ramp_time + runtime/2` after fio starts, only for a `time_based` section whose `runtime` parses as a fio time and only when that delay is at least 1 s. A section that is not `time_based` gets no report on old fio, so its clones' starts are bounded only by their bandwidth logs, or not at all.
- Free space on the target: the packaged `fast` and `full` jobs lay out 32 x 8 GiB = 256 GiB per rank, and `tiny` 32 x 8 MiB = 256 MiB.
- No root, git or conda is needed.

## Phases and what is timed

| # | Phase | Timed | Inside the timed span | Outside the span |
| --- | --- | --- | --- | --- |
| 1 | `setup (per rank, untimed)` | untimed | Parses the job file and rejects keys PRISM owns, repeated section names, and a section named `verify`. Finds fio and runs `fio --version`. Names every section's files from `filename_format`, `numjobs` and `nrfiles`, and checks they stay inside the target and that each file's directory is on the target's mount, or fails with exit 2 and `context_conflict`. Sets the record's `io_mode`. Makes `<target>/prism-fio-<run_id>/r<rank>` and probes O_DIRECT there. Then runs `fio --section=<s> --directory=<target>/prism-fio-<run_id>/r<rank> --create_only=1` for every section that is not a create_on_open write, and records each section's files for cache residency. | All of it. `fast` and `full` write 256 GiB per rank here (32 x 8 GiB). Their sections share files because `filename_format` has no `$jobname`, so later layout runs find the files already there. `tiny` writes 256 MiB per rank (32 x 8 MiB). Ranks that finish first wait for the slowest at the barrier before the first phase. |
| 2 | `prepare + agree (per phase, untimed)` | untimed | Cache policy as-is: no drop and no eviction. The ranks stat the section's files, and each node's measuring rank measures how much of them sits in its page cache. Then come a barrier, a reading of the client and node counters, and the agreement. Each rank then reads its own t0. | Everything. Each rank reads t0 after this. |
| 3 | `one phase per job section (for example read-throughput, write-throughput)` (op: One fio IO request: with io_uring, a 512 KiB (throughput), 4 KiB (iops) or 64 KiB (mixed) read or write on an O_DIRECT fd, counted when it completes after `ramp_time`, with up to `iodepth` in flight per clone.) | timed | Each rank runs `fio --section=<s> --directory=<rank dir> --output-format=json+ --output=<tmp>/out.json --write_bw_log=<tmp>/bw --log_avg_msec=1000 --log_unix_epoch=1 <job>`, and fio's 32 job processes do the IO. The recorded duration is not the time from t0 to fio's exit. It is the rank's IO window rebuilt from fio's output, from the earliest measured start of any job clone (after `ramp_time`) to the latest clone end, capped at fio's exit. `Recorder.external` stores it as the rank's `t1_ns - t0_ns`, so the record's t1 is t0 plus the window, and the window itself starts `start_lag_ns` after t0. Bytes, ops and latency cover the post-ramp `runtime` (300 s for fast and full) and the drain of the IO queued when it ends. | fio process start, job parsing and the `ramp_time` warm-up (30 s for fast and full) happen after t0 but before the window. They go into `start_lag_ns` and widen `skew_bound_ns` instead of the duration. Parsing the json and the logs happens after fio exits. |
| 4 | `verify` | untimed | Does nothing for fio.job. |  |
| 5 | `teardown` | untimed | Removes `r<rank>` unless `keep=true`. Whichever rank finds `prism-fio-<run_id>` empty removes it. Files that a `filename_format` put above the rank directory stay. |  |

## What the numbers mean

| Metric | Formula | Unit | How to read it |
| --- | --- | --- | --- |
| `throughput_bps` | sum over ranks of bytes_r * 1e9 / wall_ns, where wall_ns = max over ranks of the rank's fio IO window d_r | bytes/s | Aggregate bandwidth of all ranks. Higher is better. The denominator is the longest single-rank window, not the union across ranks, so rank start skew is not in it. `throughput_bps_lower` adds `skew_bound_ns` to the denominator as the conservative bound. The window leaves out `ramp_time`. |
| `ops_per_s (shown as IOPS)` | sum over ranks of ops_r * 1e9 / wall_ns | IO requests/s | Aggregate IOPS. Higher is better. The dashboard judges a section by IOPS when its mean IO (bytes/ops) is under 64 KiB, as the 4 KiB sections are, and by `throughput_bps` otherwise. |
| `latency.p50_ns / p99_ns` | nearest-rank percentile over fio clat_ns bins merged across both directions, every clone and every rank | ns | Completion latency of one IO. It leaves out fio's submission latency, so it reads lower than fio's own `lat_ns`. Below fio's open top bin, percentiles have a relative error of at most 1/64 (1.6 percent). p99 is the nearest-rank 99th percentile of the bins. When p99 is below fio's top bin, at least 99% of IOs completed within about p99. When its rank falls in the top bin, p99 is at least 17.0 s and at most `latency.max_ns`. Below that bin, a p99 of 10x the p50 in an IOPS section means the slowest IOs waited about ten times the typical time. `latency.n` equals `ops`. |
| `directions.read / directions.write` | per direction: bytes, ops, and the merged clat histogram, with rates over the same wall_ns | bytes/s, IO/s, ns | Splits a mixed section such as `read-and-write-80` into its read and write parts. |
| `throughput_steady_bps / throughput_peak_1s_bps` | per-second byte buckets from fio's 1 s bandwidth logs. Each rank's seconds count from its own first IO and go on rank 0's clock at that rank's measured start, split in proportion over the two seconds they overlap, then summed over ranks. Peak = max full second of the shorter of wall_ns and the section runtime. Steady = lower median of the full seconds after the first tenth of that window | bytes/s | Both rates use only full seconds before the section's runtime ends. `bytes_per_s` keeps the seconds after runtime, when fio reaps IO already in flight. Steady well below peak can show a buffer or credit running out. The spread of the ranks' start lags does not null them. Both are null when any rank's start is known only to over 10 ms (`a rank's start is known only to over 10 ms`), and when a rank that moved bytes has no seconds, as when one of its clones has no start or has a log that cannot place it (`a fio job clone has no placed start`). fio 3.36 and later report every clone's `job_start`, so a start is known to 1 ms plus the clock offset error. |
| `per_rank[].start_lag_ns and skew_bound_ns` | start_lag = time from the rank's t0 to its first clone's measured IO start (ramp included), and skew_bound adds max upper lag minus min lower lag over ranks to the t0 skew | ns | How long fio took to start measured IO on each rank, `ramp_time` included, and how far apart the ranks can have started. `timing_quality` is degraded when skew_bound exceeds 1 percent of wall_ns, 3 s for a 300 s section. |
| `concurrency_ratio` | max(0, min over working ranks of active_min_ns - skew_bound_ns) / (wall_ns + skew_bound_ns) | ratio | The least share of the wall during which every rank was doing IO. Near 1 means the ranks truly overlapped. In a `time_based` section every rank does IO for at least its whole `runtime`, so it can stay near 1 even when one rank moves far fewer bytes. `straggler_ratio` shows that rank instead. |
| `straggler_ratio` | max over ranks of (typical rate / the rank's rate), where a rank's rate is bytes_r / d_r and the typical rate is the lower median of the working ranks' rates counted from the fastest | ratio | 1.0 when every rank moved bytes at the same rate. In a `time_based` section every `d_r` is the `runtime` plus the drain of the rank's queued IO, so a slow rank shows as fewer bytes, a longer `d_r`, or both, and a higher ratio. When the ratio is above 1 / 0.9 and the timing is good, the phase gets the caveat `imbalanced`, which rejects no criterion. |
| `cache.residency_before_pct` | percent of the section's files in the first node's page cache, measured before t0, with residency_min_pct and residency_max_pct the lowest and highest node | percent | Cache policy as-is sets no limit, so this only reports what was cached. The packaged jobs open their files with O_DIRECT, which bypasses the client page cache, so a cached page does not serve their reads. A server cache can. |

## Workloads it characterizes

- **Storage capability baseline.** Standard fio patterns give the raw sequential bandwidth and small-IO rate of the data path, which PRISM's other scenarios can be compared with in the same record format (stated on the benchmark page).
- **Training data loading (large streaming reads).** `read-throughput` is many concurrent 512 KiB sequential O_DIRECT readers, close to sharded-dataset streaming (inferred).
- **Checkpoint writes.** `write-throughput` is many concurrent 512 KiB sequential O_DIRECT writers. They overwrite the same 32 x 8 GiB files per rank that setup laid out and `read-throughput` just read, because `filename_format` has no `$jobname`, so no file is created and no new blocks are allocated during the timed write. It does not fsync, create new files, or close-and-rename as a real checkpoint does, so it is an upper bound on checkpoint write bandwidth (inferred).
- **Small random IO (random-access datasets, databases, embedding tables).** `read-iops`, `write-iops` and `read-and-write-80` in `full` stress per-IO cost at high queue depth (inferred).
- **Not metadata, dev workflows or agent swarms.** fio.job opens a fixed set of pre-laid-out large files and does no create, stat or rename storms. Those workloads need the metadata, workflow and swarm scenarios (inferred).

## At 32 nodes (inferred)

The figures above draw a small example job, with the rank count in their Who calls strip. This section scales the same defaults to a larger job.

_Inferred from the code's defaults and arithmetic. These are not measurements._

**Assumptions**

- 32 nodes x 8 ranks per node = 256 ranks, the `launch.ranks_per_node` of the shipped Slurm site profile.
- Default `job=fast`: 2 sections, 32 clones per rank, one 8 GiB file per clone, 512 KiB IOs at iodepth 64, ramp 30 s, runtime 300 s.
- Each rank lays out and uses its own directory, and no file is shared between ranks. The read and write sections share the same files because `filename_format` has no `$jobname`.
- No performance number is assumed. The rates below are only conversions.

| Quantity | Arithmetic | Value |
| --- | --- | --- |
| Ranks | 32 x 8 | **256** |
| Concurrent fio clones | 256 ranks x numjobs 32 | **8,192 (256 per node)** |
| Files laid out (untimed) | 8,192 clones x 1 file | **8,192** |
| Bytes laid out (untimed) and space needed | 8,192 x 8 GiB | **64 TiB (2 TiB per node)** |
| IOs in flight | 8,192 clones x iodepth 64 | **524,288 (16,384 per node, 8 GiB of 512 KiB buffers per node)** |
| fio run time | 2 sections x (30 s ramp + 300 s) | **At least 660 s, plus layout and fio start-up. `full` takes at least 5 x 330 s = 1,650 s** |
| Recorded wall_ns | about runtime per section, since the ramp is in start_lag_ns, not in the window | **about 300 s per section: 600 s for `fast`, 1,500 s for `full`** |
| IOPS from bandwidth (512 KiB sections) | ops_per_s = throughput_bps / 524,288 | **about 1,907 IO/s per GB/s of aggregate throughput** |
| Server-cache warning threshold | read set 64 TiB < 2 x server_cache_bytes | **warns only when a mount's declared server cache exceeds 32 TiB** |

What scales with node count: total clones, files, laid-out bytes and IOs in flight, all linearly, while per-rank work stays fixed. What contends: all 8,192 clones hit the shared storage at once, and the 8 ranks of a node share its NIC and client. An aggregate `throughput_bps` of X GB/s means about X/32 GB/s per node, X/256 per rank and X/8,192 per clone. 256 fio processes start on their own, so `skew_bound_ns` holds the spread of their start lags, but the 300 s window keeps `timing_quality` good unless that spread passes 3 s (1 percent of 300 s), and each rank's seconds are placed at its own start, so the spread does not null the per-second rates. A slow node shows as fewer `per_rank[].bytes` and a higher `straggler_ratio`, and `node_sweep=1` shows each node's own rate. Layout writes 64 TiB before any timing, which counts against the 1 h `--time` of the shipped Slurm site profile.
