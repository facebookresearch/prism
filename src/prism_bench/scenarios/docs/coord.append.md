# coord.append

## What it tests

`coord.append` checks that when many clients append records to one shared log file, every record lands whole, once, with none lost or mixed. It also counts each kind of bad outcome per client node, whether or not the mount promises to prevent it.

## Why it matters

Jobs and agents often write to one shared log or results file in append mode, trusting each write to land whole at the end. On a local filesystem that holds. On NFS, the open(2) manual page warns that concurrent appends may corrupt the file. A lost or mixed record can break every tool that parses the log later. When the mount does not promise atomic appends, a violation does not fail the run, so the counts by kind and node show what went wrong and on which client.

## What it does

One op is one record append.

- Setup on every rank opens the shared file `log` in append mode, untimed, so the phase holds no open unless a write fails, as below. The runner closes it after the phase, untimed, and teardown closes it when no phase ran. On NFS a close is where the error of an earlier buffered write shows, so a close there that fails is one fault, counted as `close` and its errno, and every record written through that handle becomes unsure, as below. The check still judges the rest.
- One op is one write of one record of `record_size` bytes (default 512). The record holds the rank, a sequence number, and a blake2b digest of the record. Setup builds all of the rank's records, untimed, so the phase holds only the writes. The op counts the bytes the write returned.
- A write that returns fewer bytes than the record, as when the file reaches a size limit, fails the run with exit 4 and `io_error`, naming the log's path and both lengths, as `append of 512 bytes to /mnt/shared/prism/prism-r/log wrote 256`. PRISM does not write the rest with a second call, because one append is the op that `append_atomic` judges. It is not counted as a violation, because the operating system allows a short write. The rest of the log could not be judged anyway, since every later record would be off its boundary.
- A write that fails with a storage error fails its op, which counts in `phases[].errno_counts` under its errno, and in neither `ops` nor the latency, and the rank goes on with its next record. The record may or may not have reached the log, so verify accepts it either way and leaves it out of `checked`. After a call on a handle fails, every later call on it can fail the same way, as an NFS client keeps a stale handle stale (nfs(5)). So the op closes the handle, and the rank's next op opens `log` again in append mode inside its span. An `open` there that fails with a storage error fails its op the same way and writes no record, so verify expects that record absent. A close of the failed handle that itself fails leaves every record written through that handle unsure too, since the close reports a write that did not reach the file.
- Each rank appends `records_per_rank` records (default 1000) in one measured phase, `append`, and every rank records its ops. The count sets the work, because `duration_s` is null by default. With `duration_s` set, a rank stops once that many seconds have passed since its phase began, and `records_per_rank` becomes a cap.
- Setup holds every record in memory, and rank 0 reads the whole log after the phase, so memory, not time, bounds `records_per_rank`. That is why the default is fixed work. On tmpfs, setup took about 1.8 us per record, and each of 2 ranks appended about 260,000 records per second (measured on one dev host). A 300 s phase would need about 78 million records per rank, 40 GB of records in memory and as much log on the target.
- All ranks share the one log file.
- With `procs_per_rank` above 1, each rank forks that many processes during setup and runs no op itself. Process p of rank r makes every `procs_per_rank`-th record of the rank from record p, opens `log` in append mode itself, and appends its records. It counts as writer r × `procs_per_rank` + p in place of rank r in its records' stamps and their sequence numbers, and examples name it as `rank 1 proc 0`. It closes its handle once the phase ends, with the same rule for a failed close. Processes of one rank share one client, as agents on one host do, so the counts then compare loss within a client with loss across clients. A process that dies fails the run with exit 4 and kind `rank_lost`, as `writer 1 of rank 0 (pid 4242) died with signal 9 in phase append`. The phase's `wall_ns`, and so `ops_per_s`, then also counts each process's wakeup after the rank releases it into the phase and, after the last op, the transfer of every process's op timings to the rank and their merge into the rank's phase ([Worker processes](../../../../docs/timing-protocol.md#worker-processes)).
- After the phase, rank 0 learns from every rank how many records each of its writers appended and which ones a failed open, write, or close left out, then reads the log in `record_size` chunks and compares the records it finds with the ones the ranks wrote, so no rank's verify waits for another. Each of these counts one violation: a chunk that is short or fails its digest, a chunk that holds a record no rank wrote, a chunk that repeats a record, and a record no chunk holds. An append that interleaves with or overwrites another is caught this way. A record torn across two chunks counts the torn chunks and itself, so `violations` can exceed `checked`. A `close` of the log that fails after the read leaves the records judged and counts as a storage error of verify. When the read of the log fails with a storage error, rank 0 judges the whole chunks the read got before it by the same rules, but counts no short last chunk and no missing record, since the rest of the log is unread. A violation among those chunks records `append_atomic`, with `checked` the whole chunks read, and a promised one fails the run with `verify_mismatch` followed by the read error. Otherwise rank 0 records no check, and the run fails with exit 4 and kind `scenario_error`, as `verify faults: read EIO 1, first verify: read of /mnt/shared/prism/prism-r/log raised EIO; 0 of 1 files checked`.
- Rank 0 also sorts the problems into `phases[].hazards.append`: `lost` records, `torn` chunks, which are short or fail their digest, `duplicated` chunks, and `foreign` chunks, which hold a record no rank wrote. It counts `out_of_order` records too, each a record that follows a later record of the same writer in the log. The first four kinds add up to the check's violations. A failed read of the log leaves the phase's `hazards` null.
- Teardown removes `log` once every rank is done.

## Reading the results

- `semantics[]` holds one entry with `property` `append_atomic`. `checked` is the records the ranks appended, apart from those whose write or reopen failed, or 1 when that leaves none and the check has a violation. After a read of the log that a storage error cut, it is the whole chunks read, as above. `violations` is the problems listed above. `example` describes the first bad chunk, or else the first missing record, and names the log by its path.
- `promised` is `true` on local filesystems and `false` on NFS and Lustre. A promised violation fails the run with exit 4 and status `failed`. On NFS and Lustre, violations are reported but do not fail the run.
- `phases[].hazards.append.lost` and `lost_share` say how many records went missing, and `by_node` whose records they were. When only one node lost records, the other nodes' writes landed over that node's, or that node's writes never reached the file. `torn` above 0 means writes were cut or mixed, not only overwritten. `out_of_order` is not a violation. The counts are recorded whether or not the mount promises `append_atomic`. They never fail a run themselves, and only a promised `append_atomic` violation does.
- Ranks on one host share one client. So a check that held in a run on one host reads `held on one host` in `prism report`, on the evidence page, and on the run page, and `on one host` in the graphs page's check matrix, and only a run across hosts reads `held`.
- `phases[].latency.p50_ns` and `p99_ns` are the time of one append. `phases[].ops_per_s` is appends per second. Each append is a buffered write: it returns once the client holds the record, and nothing syncs it before the next append, so the rate counts appends the client accepted, not appends that reached the server. That is why the phase has no answer clause, scaling table, or side-by-side row, and `semantics[]` is the result. The graphs page shows its p99 with no fill or ratio. The card leads with append checks by placement. The lost share chart plots the worst repeat's lost records over its appended records along nodes. A reference curve shows the lost share if one node keeps its records. The card gives counts of torn, duplicated, foreign, and out-of-order records along nodes when any of those outcomes occurred. It compares p50, p90, and p99 latency and relative rank rates across placements for appends the client accepted. Stragglers show which nodes and ranks recorded the fewest appends per second. The numbers table lists each writer node's lost and appended counts. Consecutive nodes with identical counts share a clause. The table also states any outcome counts the charts leave out.
- By default `phases[].stonewall_ns` and `exhausted_ranks` are null. With `duration_s` set, `exhausted_ranks` above 0 and below the phase's `world_size` means that some ranks appended all their records before `duration_s` while others still appended. The phase then ran below full load for part of `duration_s`, and `prism report` marks it `work exhausted`. At `world_size`, every rank appended all its records, so the phase counts as fixed work, as it does by default. Compare such a run only with runs of the same `records_per_rank`.
- A bad result is any violation. On NFS it means clients must not share one append-mode log. Give each client its own file instead.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. The dashboard's charts show it as `appends/s`.

## Run it

On a laptop, one rank. This needs only PRISM (`pip install .` from the repository root). One rank checks the path but has no contention:

```bash
mkdir -p /tmp/prism-scratch
prism run coord.append --target /tmp/prism-scratch --set records_per_rank=1000
```

On one node with 8 ranks appending 4 KiB records, from the repository root:

```bash
prism launch --ranks 8 -- prism run coord.append --target /mnt/shared/prism --set record_size=4KiB --set records_per_rank=10000
```

With 4 appending processes per rank:

```bash
prism launch --ranks 8 -- prism run coord.append --target /mnt/shared/prism --set procs_per_rank=4 --set records_per_rank=10000
```

`/mnt/shared/prism` stands for a directory on the storage under test. Across nodes, start the same `prism run` line on every rank through the site's Slurm launch script, with a target that every node mounts. A job across nodes on a local filesystem, such as ext4, xfs, btrfs, tmpfs, or zfs, exits 2 with `context_conflict`, because no two nodes share it. The cross-node run is the real test.

## Related

- [coord.lock](coord.lock.md)
- [coord.claim](coord.claim.md)
- [coord.replace](coord.replace.md)
- [agent.session](agent.session.md)
