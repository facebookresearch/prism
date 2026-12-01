# coord.pingpong

## What it tests

`coord.pingpong` checks that when one client writes and closes a file, another client that opens it next reads the new data, whole and current. This promise is called close-to-open consistency.

## Why it matters

Jobs and agents often hand data to each other through files. One writes a result, and the next reads it. If a reader can see old or half-written data after the writer closed the file, results go silently wrong. NFS promises close-to-open unless the mount turns it off with `nocto`, but not for a file rewritten in place at the same size (inferred), as each file of this benchmark is. This benchmark checks close-to-open and times each hand-off.

## What it does

One op is one initiator round, from the data write to the partner's ack.

- Ranks form pairs. The lower rank of each pair is the initiator, and the higher rank is the partner. Each pair shares a data file, a flag file, an ack file, and a ready file in its own directory, `pair<i>/`.
- Setup on the initiator creates the data file at `payload_size` bytes and the flag, ack, and ready files holding round 0, untimed. It also builds the data of every round, and the partner allocates one read buffer per round, so each rank of a pair holds `rounds` times `payload_size` bytes, 12.5 MiB by default.
- `pairing=cross_node` (the default) pairs rank r with rank r plus half the world size, which needs 2 or more nodes. `same_node` pairs ranks 2i and 2i+1. An odd rank count fails with exit 2.
- One op is one round on the initiator. It overwrites the data file in place, `payload_size` bytes (default 64 KiB), with the round number in the first and last 8 bytes and bytes seeded by the round number between them. It then runs `durability` (default `close`), writes the round into the flag file, and reopens the ack file until it holds the round.
- The partner reopens the flag file until it holds the round, reads the data file into that round's buffer, writes the ack, and then writes the round into the ready file. The initiator waits for that before its next round, outside the op. The partner records no ops. Once every rank's window has closed, the partner checks the length of each read, both stamps, and the blake2b digest of the body, also after a failed phase and for a read whose ack write then failed, so no data generation or hashing falls inside the phase. A read buffer is one byte longer than the file, so a data file with trailing bytes counts as a bad read.
- Verify then reads the files again by path: the partner reads the data file and the initiator reads the ack file. When no wait of the pair ended its exchange on a timeout or a storage error, both must hold the round the partner read last, so a change to either file after the phase counts one violation, as `pair 0-1 final read of /mnt/shared/prism/prism-r/pair0/ack by initiator r0 for round 200: held 0`. A storage error of these reads fails the run with exit 4 and kind `scenario_error`. When the bytes such a read returned before its error are not the start of the round the file must hold, the read also counts one violation.
- Each pair runs `rounds` rounds (default 200) in one measured phase, `pingpong`. The count sets the work, because `duration_s` is null by default. With `duration_s` set, `rounds` becomes a cap, and the initiator starts no round once that many seconds have passed since its phase began. After the phase it writes a stop mark into the flag file, which ends the partner's loop. The partner keeps no stonewall of its own, so it never leaves a round the initiator started.
- Setup holds every round's data in memory and takes about 2.5 ms per round to make it, while a pair on tmpfs ran about 8,400 rounds per second (20,000 rounds of 64 KiB took 50 s of setup and a 2.4 s phase, measured on one dev host). A 300 s phase would need about 2.5 million rounds, 165 GB per rank, and 1.8 hours of setup, so the default is fixed work. For a run bound by time, set `duration_s` and raise `rounds` while `rounds` times `payload_size` stays within each rank's share of memory, for example `payload_size=4KiB` and `rounds=100000`, 390 MiB per rank.
- A short read, a stale read, or a torn read of the data file counts one violation. So does a wait's read of the flag, ack, or ready file that finds other than its 8 bytes, or a round that the peer never wrote, above the awaited one and not the stop mark, as `ack held 1095216660480 at /mnt/shared/prism/prism-r/pair0/ack`. A wait also counts a round below one the same rank already read from that file as a violation, as in `ack held 0 after it held 3 at /mnt/shared/prism/prism-r/pair0/ack`. The wait keeps its first such read and goes on, and each rank counts at most one violation per round. A wait's `pread` that returns fewer than 8 bytes goes on from where it stopped until it holds 8 or meets end of file, so only a file of another length counts. Each write of a round into the flag, ack, or ready file goes on the same way until its 8 bytes landed. The first wait past `timeout_s` (default 30) on either rank ends the pair's exchange. That round counts as a timeout instead, in `timed_out`, because close-to-open has no time bound, so a late round shows no stale data. The pair runs no later round. A wait ends as a timeout only when a poll that started `timeout_s` or more after the wait began still misses the round. A poll that started in time and finds the round late is a success.
- The rank that timed out writes a stop mark into the files its peer polls, and the peer stops when it reads the mark. So the initiator never overwrites the data file while a slow partner may still be reading it.
- A storage error from a rank's `open`, `read`, or `pread` of the data, flag, ack, or ready file ends only that try. A wait tries again until it finds the round or passes `timeout_s`, and a partner whose read of the data met one acks the round without judging it, so the pair runs every later round and their checks stay in the record. Once every rank's window has closed, the partner judges the bytes that such a read returned before its error. Bytes that are not the start of the round's data file count one violation beside the error, as `pair 0-1 round 3: flag 3, data read 8 bytes that are not round 3's before read of /mnt/shared/prism/prism-r/pair0/data raised EIO`. A wait whose try at or past `timeout_s` met a storage error ends the pair's exchange, with a stop mark for the peer, and does not count in `timed_out`, since no read showed the round missing. When the bytes that try returned before its error hold a round above the awaited one, and are not the start of the stop mark, the round counts one violation. A `close` that fails after such a read counts as a storage error the same way, and the bytes the read returned are judged as any other, so that try still decides the wait and its round of the data file stays judged. A read whose error is followed by a failed `close` names the read's error first, in the initiator's op and in the words. Each rank's raw doc, `r<rank>-pingpong.json`, counts the errors in `faults` by syscall and errno and names the first of each, as `partner r1 pair0/data round 3: open of /mnt/shared/prism/prism-r/pair0/data raised EIO`. After rank 0 records the check, the run fails with exit 4 and kind `io_error`, counting each error by syscall and errno, as `pingpong faults: close EIO 1, read ESTALE 1, first partner r1 pair0/data round 1: read of /mnt/shared/prism/prism-r/pair0/data raised ESTALE; 3 of 4 rounds checked`. A round that counts a violation still counts the storage error that ended its wait or its read of the data file, so on a mount that does not promise close-to-open the run fails with `io_error`.
- The file size never changes, so only the file's change attribute tells another client the data moved. This is inferred from the nfs(5) manual page. A change attribute made from coarse timestamps can stay the same across two rewrites within one tick. The reader's client then keeps the data it cached before the later rewrite (inferred). So an `nfs` mount does not promise close-to-open for these files, as [What each mount class promises](../../../../docs/posix-semantics.md#what-each-mount-class-promises) says.
- The other ranks wait at the end of the phase for a slow pair, however long its timeouts add up to. A dead host is still found through its link to the others, as `docs/timing-protocol.md` in the repository explains.
- Teardown removes each pair's files.

## Reading the results

- `semantics[]` holds one entry with `property` `close_to_open`. `checked` counts judgments from both ranks of each pair. A round can count once for the initiator that saw its ack and once for the partner that read its data. Torn or stale wait reads and timeouts can count for the rank that saw them. Each final reread that returned also counts, up to two per pair that finished its exchange. `violations` counts the bad rounds and bad final reads, and `timed_out` the rounds that timed out. `example` describes the first violation, taking the pairs in order and each pair's rounds before its final reads, else the first timeout.
- `promised` says whether every rank's mount promises close-to-open for these files, which holds when each is a local filesystem or Lustre.
- A promised violation fails the run with exit 4 and status `failed`. So does a promised check with timeouts and no violation, with kind `scenario_error` in place of `verify_mismatch` and a message that says `inconclusive`, since a wait that ran out proves no wrong data. An unpromised one is reported but does not fail the run.
- `phases[].latency.p50_ns` and `p99_ns` are the time of one full hand-off, write to ack. A round whose ack wait met a storage error is not an op: it counts in `phases[].errno_counts` under the errno of its first, and adds nothing to `ops`, `bytes`, or `latency`. Any other round whose ack wait ends without the round, by a timeout or the partner's stop mark, is not an op either and adds nothing to them. Either wait stays in the phase wall time. `phases[].ops_per_s` is hand-offs per second over the phase wall time, which also holds each round's untimed wait until the partner writes the ready file. The hand-offs filled 86.8 to 89.8 percent of the initiators' windows on tmpfs and 85.7 to 87.2 percent on btrfs (measured, `docs/timing-protocol.md`, Lockstep rounds between ops).
- By default `phases[].stonewall_ns` and `exhausted_ranks` are null. With `duration_s` set, `exhausted_ranks` counts the initiator of each pair that ran all `rounds` before `duration_s`. A partner never counts, because it follows its initiator's rounds and records no ops. When some pairs ran all `rounds` while others still ran at `duration_s`, the phase ran below full load for part of `duration_s`, and `prism report` marks it `work exhausted`. When every pair ran all `rounds` before `duration_s`, `exhausted_ranks` is half the phase's `world_size`, and the phase counts as fixed work, as it does by default. Compare such a run only with runs of the same `rounds`.
- A bad result is any violation, or a p99 hand-off far above p50: some hand-offs took far longer than the typical one. The record does not say which step of the hand-off, the write, the partner's read, or the ack, was slow.
- The phase table of `prism report` shows `ops_per_s` as `ops/s`, operations per second. Its answer lines, side-by-side tables, and the dashboard show it as `hand-offs/s`.

The graphs page leads with close-to-open checks by placement. It shows p50, p90, and p99 hand-off latency along scale and compares pairings when both ran. Rank spread and the slowest-rank table cover the initiators. The stragglers note counts partners among the ranks with no recorded ops.

## Run it

On a laptop, two local ranks on one node. This needs only PRISM (`pip install .` from the repository root) and runs from the repository root. One rank cannot form a pair:

```bash
mkdir -p /tmp/prism-scratch
prism launch --ranks 2 -- prism run coord.pingpong --target /tmp/prism-scratch --set pairing=same_node --set rounds=50
```

Across 2 nodes with 8 ranks each, start this line on every rank through the site's Slurm launch script:

```bash
prism run coord.pingpong --target /mnt/shared/prism --set rounds=1000
```

`/mnt/shared/prism` stands for a directory that both nodes mount. A job across nodes on a local filesystem, such as ext4, xfs, btrfs, tmpfs, or zfs, exits 2 with `context_conflict`, because no two nodes share it. A same-node run only shows what one client's cache does. The cross-node run is the real test.

## Related

- [coord.visibility](coord.visibility.md)
- [coord.replace](coord.replace.md)
- [coord.claim](coord.claim.md)
- [coord.lock](coord.lock.md)
- [coord.append](coord.append.md)
