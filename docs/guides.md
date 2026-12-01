# Guides

These guides take one mount from a first check to a verdict, then run the same kind of plan on a cluster. Read them in order. [quickstart.md](quickstart.md) comes before them.

## Check a target

`prism env --target PATH --json` describes the filesystem holding the directory PATH, from its mount entry and `statvfs`, and probes it for O_DIRECT by writing and deleting one 4 KiB file. Run it on a node before you submit jobs there. This is an ext4 test bed from `tools/testbeds.sh`:

```console
$ prism env --target /tmp/beds/ext4 --json | jq -c '.target | del(.capabilities)'
{"path_template":"/tmp/beds/ext4","path":"/tmp/beds/ext4","fs_type":"ext4","block_size":4096,"direct_io_supported":true,"mount_source":"/dev/loop0","mount_options":{"rw":"","relatime":""},"free_bytes":15854100480}
```

`target.capabilities` says which of 15 filesystem features PATH offers, each probed by its calls in a directory that the command creates and removes under PATH, with the errno behind each no, and [capabilities](metrics.md#capabilities) lists the calls. ext4 has no reflink, and the xfs bed does:

```console
$ prism env --target /tmp/beds/ext4 --json | jq -c .target.capabilities.facts.reflink
{"supported":false,"errno":"ENOTSUP","note":null}
$ prism env --target /tmp/beds/xfs --json | jq -c .target.capabilities.facts.reflink
{"supported":true,"errno":null,"note":null}
```

The `client` block names the kernel release and the NFS and Lustre client modules that `/sys/module` shows, with the `version` and `srcversion` of each.

The same document has a `requirements` block that says whether this node has torch, numpy, fio, git, a GPU, root, conda, and fsspec, and whether PATH accepts O_DIRECT, such as `{"torch":false,"numpy":false,"fio":false,"git":true,"gpu":true,"root":false,"direct_io":true,"conda":true,"fsspec":true}`. A PATH that is not a directory exits 2, and one where you may not create or delete a file exits 4 with kind `io_error`.

## Cross-check a target against fio and dd

`prism selfcheck --target PATH` writes and then reads files with `data.write` and `data.read`, with fio, and with `dd`, all with O_DIRECT and 1 MiB blocks, and compares PRISM's throughput with each tool's. It runs 12 rounds. Each round writes one file per tool, reads each file back with the tool that wrote it, in the same order, and removes the round's files, so the target never holds more than 3 files. Each file is an eighth of the free space, at most 1 GiB. PRISM and fio always run back to back, so a storage slowdown of a few seconds hits both. The order rotates through PRISM, fio, dd; fio, PRISM, dd; dd, PRISM, fio; and dd, fio, PRISM, so PRISM and fio each go first in 6 rounds and neither pays for the first position alone.

In each round the check divides PRISM's rate by fio's, and `rel_diff_fio = abs(median(prism_i / fio_i) - 1)`, how far the median of those 12 ratios is from 1. `rel_diff_dd` is the same against dd. It needs `fio` on `PATH`. fio is the reference. A check passes when the median of the 12 ratios lies in the band 0.9 to 1.1, which is `rel_diff_fio` at most 0.1, a provisional band meant for real storage. Each edge holds within a relative 1e-9 of the edge, because the rates are floats. dd is reported but does not gate.

fio's job sets `scramble_buffers=0`, which stops fio stamping each 512 bytes of its random buffer, so neither tool's data compresses and a compressing file system, such as btrfs with `compress-force`, stores both uncompressed. fio then rewrites one 1 MiB buffer, and PRISM writes from a pool of two blocks, 2 MiB, instead of the default 64 MiB (`pool_bytes`), so both tools' files hold about as little distinct data. The default pool would cost PRISM a few percent per write against fio on a fast local device, as the `data.write` page explains. dd writes zeros, which such a file system shrinks to almost nothing, so dd's write rate there is not comparable.

Before it writes a file, selfcheck declares each tool's shape in each direction, from the params, fio job files, and dd operands it runs: `creation`, where the file is created, `cache`, how IO meets the client page cache, `durability`, `buffer`, the CPU work that fills write buffers, `placement`, the files and ranks, and `population`, the bytes and requests. PRISM's `data.write` creates each file inside its timed write, so fio's write job sets `create_on_open=1` and creates its file inside its timed write too. A fio write job without `create_on_open` lays its file out before the timed write. With `overwrite=1` the layout writes the whole file, and the timed write goes over it in place, `before the timed write`. Without it the layout leaves the file empty, `created empty before the timed write`, or `preallocated before the timed write` under a `fallocate` other than `none`, and the timed write extends it. A `data.write` declares the in-place shape only under `dataset_dir` with `truncate=false`. The shape holds only for a dataset whose manifest counts every file, because selfcheck takes `dataset_dir` to name such a dataset and does not look at the files. With the default `truncate=true` its `creation` is `before the timed write, truncated at open`, because each open cuts the file to 0 bytes. When PRISM's and fio's shapes differ in either direction, selfcheck exits 70 with `UnmatchedShapes` before it writes a file, because their rates would not compare like for like. dd's write `buffer` differs, because dd reads each block from `/dev/zero` before it writes it, and the check lists that field in `shape_differs`.

With `--json` it prints `rounds`, the `checks` for `write` and `read`, and the `verdict`. Each check has `file_size`, the median rates `prism_bps`, `fio_bps`, and `dd_bps`, which are for display and do not decide the check, `rel_diff_fio`, `rel_diff_dd`, `pass`, `interval`, `verdict`, `order`, the tool order of each of the 12 rounds, `ratios`, PRISM's 12 per-round ratios to `fio` and to `dd`, and `samples`, the 12 rates of each tool in round order, `shapes`, each tool's declared shape, and `shape_differs`, the fields in which fio's and dd's shapes differ from PRISM's. Each check also has `sample_detail`, one entry per sample in run order with its `tool`, its `round` from 0, `t_start_s`, the seconds since the first run started, its duration in `seconds`, its `bps`, and `client`. On NFS, `client` holds the counters of the run's data requests per request: `rtt_ms_per_op`, the round trip to the server, `queue_ms_per_op`, the wait on the client before a request is sent, and `gap_ms_per_op = (wall - ops * exe_mean) / ops`, the client's time between requests when it sends one at a time, with the request count `ops` and the retransmissions `retrans`. The check then also has `rtt_range_ms`, the least and greatest `rtt_ms_per_op` of its samples. Off NFS, `client` is null and `rtt_range_ms` is absent. These fields are evidence only. They show whether the storage slowed down during the check, such as a server round trip that moved between runs, and they never change a check or the verdict. Each check also has `writeback_errors`, each entry of the record's `writeback_errors` of each of its runs that PRISM makes, `data.write`, `data.read`, and `fio.job`, with the `tool` and `round` of its sample, such as an EIO that the target's mount held from before the first run, which that run's first `syncfs` took ([Cache preparation](timing-protocol.md#cache-preparation)). Without `--json` each entry gets a line after its check's row. It is evidence only too.

A check's `interval` runs from the 3rd to the 10th smallest of its 12 ratios to fio. When rounds are independent, it holds the median ratio of the storage under test with probability 0.961, whatever the ratios' distribution. A check's `verdict` is `pass` when it passes, `out_of_band` when its whole interval lies outside 0.9 to 1.1, and `inconclusive` when its median ratio is outside the band but its interval crosses it, which means the ratios spread too widely to tell. The check does not measure whether the storage, the client, or a tool moved. The selfcheck takes the worse check's verdict, so it never passes when a median ratio is outside the band. On `out_of_band` it exits 5 with kind `selfcheck_out_of_band` and names each failing check. On `inconclusive` it exits 5 with kind `selfcheck_inconclusive` and names each inconclusive check with its median ratio, its interval, and the band. Either way the error's `details` holds both check rows. Without `--json` it prints the table of medians first.

On the ext4 and xfs loop beds, a tool's median write rate moved 1 to 4 percent between runs, and fio's up to about 10 percent on a busy host, so judge an exit 5 there by `rel_diff_fio` over a few runs, not one. This is a run on a btrfs directory, `/tmp` mounted with `compress-force=zstd:3` on a shared host, so every `client` is null:

```console
$ prism selfcheck --target /tmp/prism-demo --json > selfcheck.json; echo $?
0
$ jq 'del(.checks[] | .samples, .ratios, .order, .sample_detail, .shapes)' selfcheck.json
{
  "target": "/tmp/prism-demo",
  "file_size": 1073741824,
  "rounds": 12,
  "tolerance": 0.1,
  "provisional": true,
  "checks": [
    {
      "name": "write",
      "file_size": 1073741824,
      "prism_bps": 596131011.536618,
      "fio_bps": 607492275.7161047,
      "dd_bps": 664733543.34338,
      "rel_diff_fio": 0.013846708377749692,
      "rel_diff_dd": 0.10813482647594708,
      "pass": true,
      "interval": [
        0.930838988099689,
        1.1179378585091526
      ],
      "verdict": "pass",
      "shape_differs": {
        "fio": [],
        "dd": [
          "buffer"
        ]
      },
      "writeback_errors": []
    },
    {
      "name": "read",
      "file_size": 1073741824,
      "prism_bps": 1897948512.4189,
      "fio_bps": 1859294595.4795418,
      "dd_bps": 2691925866.6424747,
      "rel_diff_fio": 0.008696975287269683,
      "rel_diff_dd": 0.29547205901169254,
      "pass": true,
      "interval": [
        0.9858111792089718,
        1.08253440215063
      ],
      "verdict": "pass",
      "shape_differs": {
        "fio": [],
        "dd": []
      },
      "writeback_errors": []
    }
  ],
  "verdict": "pass"
}
$ jq -c '.checks[0].shapes.prism' selfcheck.json
{"creation":"in the timed write","cache":"bypassed with O_DIRECT","durability":"fsync before close","buffer":"filled before timing","placement":"1 file per rank, 1 rank, in its own directory","population":"1073741824 bytes in 1048576-byte sequential requests"}
$ jq -c '.checks[0] | .order[:4], (.ratios.fio[:4] | map(. * 1000 | round / 1000))' selfcheck.json
[["prism","fio","dd"],["fio","prism","dd"],["dd","prism","fio"],["dd","fio","prism"]]
[5.735,1.167,1.013,1.018]
$ jq -c '.checks[0].sample_detail[:3][]' selfcheck.json
{"tool":"prism","round":0,"t_start_s":0.022953271865844727,"seconds":1.843037791,"bps":582593492.7885588,"client":null}
{"tool":"fio","round":0,"t_start_s":4.891958236694336,"seconds":10.569,"bps":101593511.59050052,"client":null}
{"tool":"dd","round":0,"t_start_s":16.045416116714478,"seconds":5.379960502,"bps":199581729.94036603,"client":null}
```

In round 0, fio's write took 10.6 s and PRISM's 1.8 s, so that round's ratio is 5.735. The check reads the median of the 12 ratios, so one slow round on the busy host moves `rel_diff_fio` little. `shape_differs` is empty for fio in both checks, so fio did the same work as PRISM, and dd's write differs only in `buffer`.

Without fio it exits 3 with kind `missing_dependency` before it writes anything, and on tmpfs, which serves O_DIRECT from the page cache, it exits 3 with kind `direct_io_unsupported`. On a target that accepts O_DIRECT but keeps the files' pages cached, it exits 3 with kind `cache_not_cold`.

## Qualify a filesystem you own

A qualification plan turns a question about a mount into one verdict, `pass`, `fail`, or `inconclusive`. This walk-through runs the smoke plan `examples/plans/local-smoke.yaml` on a directory you choose, at 1 and 4 ranks. Set `M` to a directory on the mount you want to test; it defaults to `/tmp/prism-demo`. [qualification.md](qualification.md) defines every plan field and how each criterion is judged, and its section "Compare two filesystems" shows how to compare two mounts. Agents follow the same steps through `.agents/skills/prism-qualify/SKILL.md`.

First describe the mount, then cross-check PRISM against fio and dd on it, as [Cross-check a target against fio and dd](#cross-check-a-target-against-fio-and-dd) explains:

```console
$ M=${M:-/tmp/prism-demo}; mkdir -p "$M"
$ prism env --target "$M" --json | jq -c '.target | {fs_type, free_bytes, direct_io_supported}'
{"fs_type":"btrfs","free_bytes":346346229760,"direct_io_supported":true}
$ prism selfcheck --target "$M" --json > selfcheck.json; echo "exit=$?"; jq -c '.verdict // .error.message' selfcheck.json
exit=0
"pass"
```

Exit 0 means PRISM's rate agrees with fio's on this mount for the one shape that `shapes` lists, sequential O_DIRECT IO in 1 MiB requests on one file per tool, created inside the timed write. It says nothing about other sizes, buffered IO, or more ranks. No record in this repository compares PRISM with fio on an NFS or Lustre mount, so a verdict on an NFS or Lustre mount does not qualify it, as the [known issues](known-issues.md) say. Here `/tmp` is btrfs with `compress-force=zstd:3` on a shared host, and the run is the one that [Cross-check a target against fio and dd](#cross-check-a-target-against-fio-and-dd) shows. PRISM wrote 0.60 GB/s and fio 0.61 GB/s, `rel_diff_fio` 0.014, and PRISM read 1.90 GB/s and fio 1.86 GB/s, `rel_diff_fio` 0.009. On a mount where selfcheck exits 5, stop and find the cause before you trust PRISM's numbers on it.

Copy the smoke plan with its target set to `$M`, check it, and write one job file per cell and repeat. The plan has 3 jobs at 1 and 4 ranks with 3 repeats each, so it expands to 18 job files:

```console
$ sed "s#/tmp/prism-smoke#$M#" examples/plans/local-smoke.yaml > plan.yaml
$ prism plan validate plan.yaml
local-smoke: valid, 18 jobs, 3 criteria
$ prism plan expand plan.yaml --out demo --json > expand.json; jq '.jobs | length' expand.json
18
```

Run each job on the ranks its job file names, in the order `plan expand` listed them, then judge the records against the plan's criteria. The loop prints only the jobs that fail:

```console
$ jq -r '.jobs[].path' expand.json | while IFS= read -r j; do prism launch --ranks "$(jq -r .ranks "$j")" -- prism run "$(jq -r .scenario "$j")" --job "$j" --out demo/records > /dev/null 2>&1 || echo "failed: $j"; done
$ prism report demo/records --plan plan.yaml
answers for run scratch
  data.read: keeps scaling to 4 ranks, reaching 5.97 GB/s (weak scaling: file_size 32 MiB each, files_per_rank 2, fixed)
  data.read: client on scratch at ranks 4 · phase read-33554432: wire ops per read not recorded on btrfs; client drift none
  evidence: provisional: missing read-path verify, independent cross-check, survivorship, replication, anchor covariate, disclosure
  data.write: keeps scaling to 4 ranks, reaching 1.78 GB/s (weak scaling: file_size 32 MiB each, files_per_rank 2, fixed)
  data.write: client on scratch at ranks 4 · phase write-33554432: wire ops per write not recorded on btrfs; client drift none
  evidence: provisional: missing independent cross-check, survivorship, replication, anchor covariate, disclosure
  metadata.create: keeps scaling to 4 ranks, reaching 55,351 creates/s (weak scaling: file_size 0 B each, files_per_rank 10000, fixed), op latency p99 352 µs against p50 56.2 µs (6.25x) at ranks 4, ranks per node 4
  metadata.create: client on scratch at ranks 4 · phase create: wire ops per create not recorded on btrfs; client drift none
  evidence: provisional: missing read-path verify, independent cross-check, survivorship, replication, anchor covariate, disclosure

target /tmp/prism-demo btrfs /dev/vda3 compress-force=zstd:3,discard,relatime,rw,space_cache=v2,ssd,subvol=/,subvolid=5

job_id        scenario         phase           ranks  GB/s       GiB/s       ops/s             p99      timing  status
051c12bfc172  data.read        read-33554432   1      2.19 GB/s  2.04 GiB/s  65.2 IOPS         -        good    ok
7599f0cec3f7  data.read        read-33554432   4      5.74 GB/s  5.35 GiB/s  171.1 IOPS        -        good    ok
0c8a932b71b6  data.read        read-33554432   1      2.24 GB/s  2.08 GiB/s  66.6 IOPS         -        good    ok
70d5c56b9db3  data.read        read-33554432   4      5.97 GB/s  5.56 GiB/s  177.9 IOPS        -        good    ok
b26c79c8f439  data.read        read-33554432   1      1.90 GB/s  1.77 GiB/s  56.6 IOPS         -        good    ok
f5229cac1daa  data.read        read-33554432   4      6.19 GB/s  5.76 GiB/s  184.4 IOPS        -        good    ok
d08bff798df1  data.write       write-33554432  1      0.58 GB/s  0.54 GiB/s  17.2 IOPS         -        good    ok
775ceb003797  data.write       write-33554432  4      0.85 GB/s  0.80 GiB/s  25.5 IOPS         -        good    ok
b8e269f0c3ae  data.write       write-33554432  1      0.66 GB/s  0.62 GiB/s  19.7 IOPS         -        good    ok
617dd901e3e4  data.write       write-33554432  4      1.78 GB/s  1.65 GiB/s  52.9 IOPS         -        good    ok
87d6add65125  data.write       write-33554432  1      0.61 GB/s  0.57 GiB/s  18.1 IOPS         -        good    ok
b13440e341f2  data.write       write-33554432  4      1.87 GB/s  1.74 GiB/s  55.8 IOPS         -        good    ok
89ca4e80342c  metadata.create  create          1      -          -           28218.9 MD ops/s  96.7 µs  good    ok
88ee3ff5c73a  metadata.create  create          4      -          -           57056.1 MD ops/s  230 µs   good    ok
e4a8d8e415b5  metadata.create  create          1      -          -           27239.6 MD ops/s  172 µs   good    ok
9a5eb21041a5  metadata.create  create          4      -          -           55351.0 MD ops/s  352 µs   good    ok
581458fe2957  metadata.create  create          1      -          -           21728.8 MD ops/s  157 µs   good    ok
d9807fd8c976  metadata.create  create          4      -          -           35471.3 MD ops/s  456 µs   good    ok

client causes per phase: read before and after each phase, not inside it
job_id        phase           node  target           wire/op  md depth  data depth  slots/send  backlog/send  retrans  state ops  revalidations  silly renames  inodes free  avail  memory.max
051c12bfc172  read-33554432   0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
7599f0cec3f7  read-33554432   0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
0c8a932b71b6  read-33554432   0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
70d5c56b9db3  read-33554432   0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
b26c79c8f439  read-33554432   0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
f5229cac1daa  read-33554432   0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
d08bff798df1  write-33554432  0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
775ceb003797  write-33554432  0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
b8e269f0c3ae  write-33554432  0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
617dd901e3e4  write-33554432  0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
87d6add65125  write-33554432  0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
b13440e341f2  write-33554432  0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
89ca4e80342c  create          0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
88ee3ff5c73a  create          0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
e4a8d8e415b5  create          0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
9a5eb21041a5  create          0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
581458fe2957  create          0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max
d9807fd8c976  create          0     /tmp/prism-demo  -        -         -           -           -             -        -          -              -              +0           +0 B   max

benchmark        job     phase metric                   cell     aggregate  observed      op  value        verdict
metadata.create  create  create ops_per_s               ranks=1  median     27,240 ops/s  >=  1,000 ops/s  pass
metadata.create  create  create ops_per_s               ranks=4  median     55,351 ops/s  >=  1,000 ops/s  pass
data.write       write   write-33554432 throughput_bps  ranks=1  median     0.61 GB/s     >=  0.05 GB/s    pass
data.write       write   write-33554432 throughput_bps  ranks=4  median     1.78 GB/s     >=  0.05 GB/s    pass
data.read        read    read-33554432 throughput_bps   ranks=1  median     2.19 GB/s     >=  0.05 GB/s    pass
data.read        read    read-33554432 throughput_bps   ranks=4  median     5.97 GB/s     >=  0.05 GB/s    pass

verdict: pass, 0 failed, 0 inconclusive, 6 passed of 6 criterion cells
```

The report opens with one answer line per benchmark, each followed by its client line and its evidence line, and the target's mount. Then come one row per phase with GB/s and GiB/s side by side, the client causes table, and one row per criterion and matrix cell, and the report ends with the verdict and its counts. Each criterion row's `observed` is the lower median of its job's phase rows above it, which `tests/unit/test_agent_docs.py::test_guide_criteria_read_the_phase_rows_shown` checks against the rows shown here. It exits 0 on `pass` and 5 on `fail` or `inconclusive`. `--json` prints the same as one document, whose `missing_jobs` lists the jobs that have no `ok` record yet, so you can run only those and report again.

Write the run summary and its dashboard:

```console
$ prism report demo/records --plan plan.yaml --out demo/dash > /dev/null; ls demo/dash
csv
disclosure.json
evidence.html
explorer
index.html
summary.json
```

Open `demo/dash/index.html` in a browser. It opens the graphs page of the run explorer, and the pages work offline because they load nothing. Its "All runs" link opens the run index, which links to `evidence.html`, which holds the plan's verdict and its criteria. [dashboards.md](dashboards.md) explains how to read the pages, and [summary.md](summary.md) lists the columns of `summary.json` and `csv/`.

## Run a plan on a cluster with a site profile

A site profile says how one site runs a plan's jobs: the scheduler, the path of each plan target, how ranks start, and how a job finds PRISM. `sites/slurm.yaml` runs each job with `srun` at 8 ranks per node, and `sites/local.yaml` runs it on this host with `prism launch`. With `--site`, `plan expand` also writes a `launch.sh` beside each `job.json` and a `manifest.json` that lists the command that submits each job:

```console
$ prism plan expand examples/plans/local-smoke.yaml --site sites/slurm.yaml --out /tmp/prism-site/out --json > expand.json
$ jq -c '{site, manifest, jobs: (.jobs | length)}' expand.json
{"site":"slurm","manifest":"/tmp/prism-site/out/manifest.json","jobs":18}
$ cat /tmp/prism-site/out/jobs/88ee3ff5c73a/launch.sh
#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --time=01:00:00
#SBATCH --exclusive
set -euo pipefail
M=/tmp/prism-site/out/jobs/88ee3ff5c73a
A="$M/attempts/${PRISM_ATTEMPT:-0}"
mkdir -p "$A"
echo "${SLURM_JOB_ID:-unset}" > "$A/started.tmp" && mv "$A/started.tmp" "$A/started"
trap 'echo $? > "$A/exit_code.tmp" && mv "$A/exit_code.tmp" "$A/exit_code"' EXIT
trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP
export PRISM_STAGE_DIR="${PRISM_STAGE_DIR-/tmp}"
srun --ntasks=4 --ntasks-per-node=4 prism run metadata.create --job /tmp/prism-site/out/jobs/88ee3ff5c73a/job.json --out /tmp/prism-site/out/records
```

Submit the jobs in the listed order with `jq -r '.jobs[].submit' /tmp/prism-site/out/manifest.json | sh`, which runs `sbatch --wait <launch.sh>` per job under `slurm` and `bash <launch.sh>` under `local`. Each command returns when its job ends, so the jobs run one after another and no two of them load the storage at once. The stream holds the shell until the last job ends, so start it in `tmux` or under `nohup`. Then judge `/tmp/prism-site/out/records` with `prism report --plan` as above. To write a profile for your site, copy `sites/slurm.yaml` and set its mounts, partition, account, and ranks per node, as [site-profiles.md](site-profiles.md) explains field by field. On hosts without Slurm, start the ranks yourself as [launch-your-own.md](launch-your-own.md) shows.

## Run on a cluster

`prism remote` needs a non-interactive shell that reads stdin on a Slurm submit host, such as ssh to a login node, and runs on macOS, Linux, or WSL2. It reaches the login node through the site's `access` block, writes a site file from your answers, and installs PRISM under a workdir there and installs nothing else on the cluster:

```console
$ prism remote probe --exec 'ssh -T login1.cluster.example' --workdir /scratch/$USER/prism --json
$ prism remote site --answers prism-work/c1/answers.json --out sites/c1.yaml --set access_via=ssh --set ssh_host=login1.cluster.example --json
$ prism remote deploy --site sites/c1.yaml --json
{"digest": "89ee845a92b9", "bin": "/scratch/alice/prism/prism/89ee845a92b9/bin/prism", "version": "0.1.0.dev0", "platforms": ["cp311-x86_64-glibc"], "reused": false, "promoted": false}
```

Then run a plan as a campaign. Submit refuses a plan whose node-hour bound exceeds `--max-node-hours`, runs one canary job per target first, and submits the plan's jobs once the canary is fetched. Status prints each job's state and the next command, fetch pulls the records back, and report judges them:

```console
$ prism remote submit --site sites/c1.yaml --plan plan.yaml --campaign prism-work/c1/campaigns/q1 --max-node-hours 10 --json
$ prism remote status --campaign prism-work/c1/campaigns/q1 --wait-s 25 --json
$ prism remote fetch --campaign prism-work/c1/campaigns/q1 --json
$ prism remote cancel --campaign prism-work/c1/campaigns/q1 --json
$ prism remote campaigns --site sites/c1.yaml --json
$ prism report --campaign prism-work/c1/campaigns/q1 --json
```

`prism remote site` prints the questions it still needs, each with a `why` and a `default`. Rerun it with one `--set <id>=<value>` per answer until `complete` is `true`. An agent can run this loop for you: start it at the root of this repo, so it loads `.agents/skills/prism-cluster/SKILL.md`, and ask it to run prism on your Slurm cluster. Deploy reads wheels from PyPI; set `HTTPS_PROXY` to reach it through a proxy, or pass `--wheelhouse DIR`. [remote.md](remote.md) covers the access routes, the deploy layout, runtimes such as conda, modules, and containers, campaigns, and the exit codes. v1 submits to Slurm and to this host, as [Scheduler adapters](remote.md#scheduler-adapters) explains.
