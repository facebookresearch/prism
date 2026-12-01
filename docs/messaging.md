# Agent-to-agent messaging on a shared filesystem

Agents, monitors, and job steps that share no network service pass messages through files: a beacon that readers reopen, a pointer to the current version, a marker that a monitor polls, a lease file whose mtime is renewed, a drain marker that every worker watches, a request and its reply, a work queue claimed by rename, and an inbox directory with one file per message. Each is a change on one client and a read on another. Whether and when the reader sees the change depends on its read pattern and on the client's caches. No mount class promises a bound, so PRISM measures it.

## Idioms and the benchmark that measures each

| Idiom | Benchmark and params | Read pattern | What is promised |
| --- | --- | --- | --- |
| Beacon or endpoint file | [`coord.replace`](../src/prism_bench/scenarios/docs/coord.replace.md) with `unit=file`, `lookup` `read`, `stat`, or `open` | reopen, stat, open | `atomic_replace` and `close_to_open` on `local`, `nfs`, and `lustre`, with the exceptions of [posix-semantics.md](posix-semantics.md#what-each-mount-class-promises) |
| Pointer to the current version | `coord.replace` with `unit=tree` and `mutate=swap` | pointer read, then version read | the same |
| Marker or result file polled | [`coord.visibility`](../src/prism_bench/scenarios/docs/coord.visibility.md) with `event=create` and `poll` `open`, `stat`, `scandir`, or `dir_mtime` | open, stat, listing, directory mtime | nothing: `visible_within_timeout` is a measurement |
| Monitor that polls every N seconds | the same with `poll_interval_ms`, and `pollers_per_rank` for several monitors on one host | the same | nothing |
| Lease renewal or heartbeat | `coord.visibility` with `event=touch` | stat, reopen, listing | nothing |
| Drain marker watched by every worker | `coord.visibility` with `pairing=fan_out` | the same as a marker | nothing |
| Inbox directory, one file per message | `coord.visibility` with `pairing=fan_in` and `poll` `scandir` or `dir_mtime`, its consumption with `event=delete`, and competing consumers with [`coord.claim`](../src/prism_bench/scenarios/docs/coord.claim.md) | listing, directory mtime | nothing for arrival; `rename_exclusive` on `local` only |
| Inbox or status file rewritten in place or appended | [`swarm.board`](../src/prism_bench/scenarios/docs/swarm.board.md) | stat, reopen, held descriptor | by `publish`, as its page says |
| Request and reply | [`coord.pingpong`](../src/prism_bench/scenarios/docs/coord.pingpong.md) | reopen of flag files | `close_to_open` on `local` and `lustre`, not on `nfs`, as [posix-semantics.md](posix-semantics.md#what-each-mount-class-promises) says |
| Work queue claimed by rename | `coord.claim` | rename | `rename_exclusive` on `local` only |

[a2a-messaging.yaml](../examples/plans/a2a-messaging.yaml) runs the `coord.*` rows across two nodes, with a one-node control of the new-name jobs, and [board-consistency.yaml](../examples/plans/board-consistency.yaml) runs the `swarm.board` row.

## Read patterns and what each can miss

- An open or a stat of a new name by path can be answered from the client's cache of names that did not exist. On NFS with the default `lookupcache=all`, that cache lasts until the parent directory's cached attributes expire, `acdirmin` to `acdirmax` (nfs(5)), 30 to 60 s by default, so a poll by name can miss a new file for that long.
- A listing asks for the directory's contents. Whether it sees a new name sooner than an open of that name depends on the client, so run `coord.visibility` with `poll=scandir` beside `poll=open` to see it on your mount.
- A stat of a file that exists returns cached attributes until they expire, `acregmin` 3 s by default, and longer after a quiet period. On NFS an open revalidates the file's attributes (close-to-open).
- A monitor that stats a directory and rescans only when the directory's mtime changes misses three kinds of change on every filesystem: a file added in a subdirectory, a file rewritten or touched in place, and a second change within one timestamp tick of a filesystem with coarse timestamps. `coord.visibility` runs the first two as controls, `event=nested_create` and `event=touch` under `poll=dir_mtime`, which never see the change.

## Reading a messaging result

Read `phases[].hazards.stale_read`, or the `messaging patterns` table of `prism report` ([dashboards.md](dashboards.md)): how many polls missed the change on their first try, the delay percentiles, the wait for the poll's cadence, and the time the storage added beyond it. A delay of seconds on a stat or open poll and none on a listing points at the client's cache, not at a slow server.
