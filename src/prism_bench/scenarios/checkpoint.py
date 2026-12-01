# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Checkpoint scenarios, which save and load a seeded synthetic state dict with
torch: the shared `CheckpointParams`, `device_for`, `checkpoint.torch_save` and
`checkpoint.torch_load` over `torch.save`, and `checkpoint.dcp_save`,
`checkpoint.dcp_load`, and `checkpoint.dcp_load_full` over
`torch.distributed.checkpoint`. Only methods import torch, so `prism list` loads
this module on hosts without it."""

from __future__ import annotations

import ctypes
import errno
import fnmatch
import hashlib
import io
import math
import os
import sys
import tempfile
import traceback
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import timedelta
from fractions import Fraction
from functools import partial
from itertools import chain
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    TypeVar,
)

from pydantic import Field, PositiveInt, field_validator, model_validator

from prism_bench.dist.comm import raise_fd_limit, rdzv_timeout_s
from prism_bench.errors import (
    ErrorKind,
    PrismError,
    RequirementMissing,
    ScenarioError,
    UsageError,
    call_each,
    error_words,
    fd_exhaustion,
    noted,
)
from prism_bench.measure import Recorder, SpanKind
from prism_bench.record import WorkloadInfo
from prism_bench.runner import make_root, remove_roots
from prism_bench.scenarios.base import (
    ByteCount,
    Check,
    ParamsBase,
    PhaseSpec,
    Requirement,
    RunContext,
    VerifyContext,
    check_on_target,
    op_range,
    reserve_fds,
)
from prism_bench.storage.cache import CachePolicy, Durability, IoMode
from prism_bench.storage.faults import (
    Fault,
    classify,
    close_fault,
    close_named,
    open_fd,
    raise_faults,
    read_digest_and_close,
)
from prism_bench.storage.posix import (
    IoError,
    apply_durability,
    buffered_writer,
    closing_on_error,
    open_for,
)

if TYPE_CHECKING:
    import torch
    from torch._C._distributed_c10d import Store
    from torch.distributed import ProcessGroup
    from torch.distributed.checkpoint.filesystem import FileSystemReader
    from torch.distributed.checkpoint.metadata import Metadata

Distribution = Literal["lognormal", "uniform"]
Dtype = Literal["bfloat16", "float16", "float32"]
_ITEMSIZE: dict[Dtype, int] = {"bfloat16": 2, "float16": 2, "float32": 4}
T = TypeVar("T")


def device_for(local_rank: int, device_count: int) -> str:
    """Return the device of local rank `local_rank` on a host with `device_count`
    visible GPUs: `cuda:<local_rank % device_count>`, or `cpu` when there are none."""
    return f"cuda:{local_rank % device_count}" if device_count else "cpu"


class RankCpus(NamedTuple):
    """What one rank may run on: its `node`, its affinity mask `cpus`, the key of the
    cgroup that sets its CPU quota as `quota_key`, and that quota's whole CPUs as
    `quota_cpus`, both None without one."""

    node: int
    cpus: Sequence[int]
    quota_key: str | None
    quota_cpus: int | None


def thread_shares(ranks: Sequence[RankCpus]) -> list[tuple[int, int]]:
    """Return `(node_cpus, threads)` of each rank of `ranks`, in rank order.

    A node's CPUs are the size of the union of its ranks' masks, lowered to the
    sum of one count per group of its ranks that share a quota: the size of the
    union of the group's masks, lowered to the quota's CPUs. Ranks under no quota
    form one group. Each CPU of a node splits evenly over the node's ranks whose
    masks hold it, and a rank's share is the sum of its parts of the CPUs of its
    mask. When the shares of the ranks under one quota sum to more than its CPUs,
    each is scaled down to fit. A rank's threads are its share rounded down, and at
    least 1. So the ranks whose masks lie inside any set of CPUs, or under one
    quota, start no more threads than its CPUs, apart from ranks raised to 1. A
    CPU or quota that some ranks leave unused goes to no other rank."""
    nodes: dict[int, list[int]] = {}
    for i, rank in enumerate(ranks):
        nodes.setdefault(rank.node, []).append(i)
    shares = [(0, 0)] * len(ranks)
    for members in nodes.values():
        holders = Counter(c for i in members for c in set(ranks[i].cpus))
        share = {
            i: sum((Fraction(1, holders[c]) for c in set(ranks[i].cpus)), Fraction(0))
            for i in members
        }
        groups: dict[str | None, list[int]] = {}
        for i in members:
            groups.setdefault(ranks[i].quota_key, []).append(i)
        total = 0
        for key, group in groups.items():
            cpus = len(set().union(*(ranks[i].cpus for i in group)))
            quota = ranks[group[0]].quota_cpus
            if key is not None and quota is not None:
                cpus = min(cpus, quota)
                load = sum(share[i] for i in group)
                if load > quota:
                    share |= {i: share[i] * quota / load for i in group}
            total += cpus
        node_cpus = min(total, len(holders))
        for i in members:
            shares[i] = (node_cpus, max(1, math.floor(share[i])))
    return shares


def _bound_threads(ctx: RunContext, phase: str) -> dict[str, int | None]:
    """Set torch's intra-op and inter-op thread counts of this rank to its
    `thread_shares` count, keep the counts in force as the rank's raw doc of
    `phase`, and return that doc.

    One step of every rank (`RunContext.step`), so every rank calls it first in
    setup. torch starts one intra-op thread per host core by default, so without
    a bound the ranks of a node, or of one cgroup quota, would contend for its
    CPUs inside every op."""
    import torch

    from prism_bench.dist.launch import quota_scope
    from prism_bench.scenarios.cpu import allowed_cpus

    found: list[RankCpus] = []

    def mine() -> RankCpus:
        cpus, quota = sorted(allowed_cpus()), quota_scope()
        key, quota_cpus = (None, None) if quota is None else quota
        found.append(RankCpus(ctx.rank.node_rank, cpus, key, quota_cpus))
        return found[0]

    def shares(got: list[RankCpus]) -> list[tuple[int, int]]:
        return thread_shares([RankCpus(*g) for g in got])

    node_cpus, threads = ctx.step(mine, shares)[ctx.rank.rank]
    [own] = found
    # The rank's `usable_cpus`, as `prism launch --ranks cpu` counts them.
    quota_cpus = own.quota_cpus
    usable = len(own.cpus) if quota_cpus is None else min(len(own.cpus), quota_cpus)
    torch.set_num_threads(threads)
    # torch sizes the inter-op pool once per process and raises on a later call, so
    # a process that ran a job before keeps its pool, which the doc then shows.
    with suppress(RuntimeError):
        torch.set_num_interop_threads(threads)
    doc: dict[str, int | None] = {
        "node_cpus": node_cpus,
        "usable_cpus": usable,
        "quota_cpus": quota_cpus,
        "intra_op_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
    }
    ctx.keep_raw(phase, doc)
    return doc


class CheckpointParams(ParamsBase):
    """The params every checkpoint scenario shares."""

    target_bytes: Annotated[ByteCount, Field(ge=1)] = 1073741824
    """Bytes of tensor data in the state dict, such as `1GiB`."""
    dtype: Dtype = "bfloat16"
    """The element type of every tensor."""
    tensor_size_distribution: Distribution = "lognormal"
    """How tensor sizes are drawn: `lognormal` or `uniform`."""
    max_tensor_share: Annotated[float, Field(gt=0, le=1)] = 0.05
    """The largest share of `target_bytes` one tensor may hold, rounded down to whole
    elements. A share under one `dtype` element fails validation."""
    seed: int = 0
    """The seed of the tensor sizes and values."""
    device: Literal["cuda", "cpu"] = "cuda"
    """`cuda`, the rank's GPU `cuda:<LOCAL_RANK % device_count>`, or `cpu`."""
    events: PositiveInt = 5
    """Saves or loads per rank in the phase, one op each. Event i saves or loads its
    own checkpoint `ckpt-<i>`, and every load of a `checkpoint_dir` reads it."""
    durability: Durability = Durability.FSYNC
    """What ends each saved file: `fsync` then close, `close`, or `none`."""
    cache: CachePolicy = CachePolicy.AS_IS
    """The page-cache state of the files a phase reads: `cold`, `warm`, or `as-is`."""
    checkpoint_dir: str | None = None
    """A kept `ckpt-<i>` directory on the target's mount that a load reads, never
    removed. Saves refuse it."""
    keep: bool = False
    """Leave `<target>/prism-checkpoint/<run_id>` in place after the run."""

    reads_checkpoint: ClassVar[bool] = False

    @field_validator("checkpoint_dir")
    @classmethod
    def _for_loads(cls, value: str | None) -> str | None:
        if value is not None and not cls.reads_checkpoint:
            raise ValueError("checkpoint_dir applies only to loads")
        return value

    @model_validator(mode="after")
    def _cap_holds_one_element(self) -> CheckpointParams:
        # The exact product of the share as written, since a float product can
        # fall under a whole byte count, as 4e-11 of 1e11 gives 3.9999999999999996.
        cap = math.floor(Fraction(repr(self.max_tensor_share)) * self.target_bytes)
        itemsize = _ITEMSIZE[self.dtype]
        if cap < itemsize:
            raise ValueError(
                f"max_tensor_share={self.max_tensor_share} of "
                f"target_bytes={self.target_bytes} is {cap} bytes, less than one "
                f"{self.dtype} element of {itemsize} bytes"
            )
        return self

    @model_validator(mode="after")
    def _cold_events_read_their_own_checkpoints(self) -> CheckpointParams:
        if (
            self.checkpoint_dir is not None
            and self.cache is CachePolicy.COLD
            and self.events > 1
        ):
            raise ValueError(
                f"checkpoint_dir is one checkpoint, so only the first of events="
                f"{self.events} loads would read it cold. Set events=1, or cache=warm "
                "or as-is"
            )
        return self


class TorchSaveParams(CheckpointParams):
    """The params of `checkpoint.torch_save`, which `checkpoint.torch_load` extends."""

    writer: Literal["rank0", "all_ranks"] = "rank0"
    """`rank0` writes `rank0.pt` on rank 0 alone, `all_ranks` `rank<r>.pt` per rank."""

    def unscaled(self) -> frozenset[str]:
        """Under `writer=rank0`, name `target_bytes` and `events`: rank 0 alone saves
        the one file, and under `checkpoint.torch_load` local rank 0 alone counts its
        bytes once per node, so neither grows with the ranks."""
        if self.writer == "rank0":
            return frozenset({"target_bytes", "events"})
        return frozenset()


class TorchLoadParams(TorchSaveParams):
    """The params of `checkpoint.torch_load`."""

    reads_checkpoint: ClassVar[bool] = True

    cache: CachePolicy = CachePolicy.COLD
    """The page-cache state of the file each rank loads: `cold`, `warm`, or `as-is`."""


class DcpShardParams(CheckpointParams):
    """The params of a state dict sharded over the ranks, which `DcpSaveParams` and
    `DcpLoadParams` extend."""

    target_bytes: Annotated[ByteCount, Field(ge=1)] = 1073741824
    """Bytes of tensor data in each rank's shard, such as `1GiB`. The sharded state
    dict holds `target_bytes` times the rank count."""


Writers = Literal["all", "per_node"] | PositiveInt
WriterPlacement = Literal["packed", "spread"]


class DcpSaveParams(DcpShardParams):
    """The params of `checkpoint.dcp_save`."""

    added_at_defaults: ClassVar[Mapping[int, Mapping[str, Any]]] = {
        9: {"writers": "all", "writer_placement": "packed"}
    }
    target_bytes: Annotated[ByteCount, Field(ge=1)] = 1073741824
    """Each rank's share of the state dict's tensor bytes, such as `1GiB`. The state
    dict holds `target_bytes` times the rank count, sharded over the writers, so under
    `writers=all` each rank's shard holds `target_bytes`, and under other `writers` each
    writer's shard holds the state dict over the writer count."""
    writers: Writers = "all"
    """The ranks that write each checkpoint: `all`, every rank, `per_node`, the
    lowest local rank of each node, or a count N of ranks, at most the rank count.
    The state dict keeps `target_bytes` times the rank count, sharded over the
    writers alone, so fewer writers each write a larger shard of the same bytes,
    and the other ranks wait for them inside each op."""
    writer_placement: WriterPlacement = "packed"
    """Where a count of `writers` sits: `packed` fills each node's ranks before the
    next node's, and `spread` deals the writers over the nodes in turn. Only a
    count of `writers` takes `spread`."""

    @model_validator(mode="after")
    def _spread_needs_a_count(self) -> DcpSaveParams:
        if self.writer_placement == "spread" and isinstance(self.writers, str):
            raise ValueError(
                f"writer_placement=spread places a count of writers, and writers="
                f"{self.writers} places its own, so set writers to a count"
            )
        return self

    def unscaled(self) -> frozenset[str]:
        """Under `writers` other than `all`, name `target_bytes`: the writers split
        the state dict of every rank's `target_bytes` and the other ranks write
        nothing, so a writer's bytes depend on the writer count."""
        if self.writers == "all":
            return frozenset()
        return frozenset({"target_bytes"})

    def world_error(self, world_size: int, nodes: tuple[int, int] | None) -> str | None:
        if isinstance(self.writers, int) and self.writers > world_size:
            return f"writers={self.writers} needs at least {self.writers} ranks"
        return None


def writer_ranks(
    places: Sequence[tuple[int, int]], writers: Writers, placement: WriterPlacement
) -> list[int]:
    """Return the ranks that write under `writers` and `placement`, in rank order,
    from `places`, each rank's `(node_rank, local_rank)` in rank order. `all` is
    every rank, and `per_node` the lowest local rank of each node. A count N takes
    the first N ranks in the order of `placement`: `packed` by node and then local
    rank, and `spread` by a rank's position among its node's ranks and then node, so N
    writers on k nodes of equal rank counts put `ceil(N / k)` or fewer on each. Rank 0,
    node 0's lowest local rank, comes first in either order, so it always writes."""
    ranks = range(len(places))
    if writers == "all":
        return list(ranks)
    nodes: dict[int, list[int]] = {}
    for r in sorted(ranks, key=lambda r: places[r]):
        nodes.setdefault(places[r][0], []).append(r)
    if writers == "per_node":
        return sorted(members[0] for members in nodes.values())
    order = [r for members in nodes.values() for r in members]
    if placement == "spread":
        position = {r: i for members in nodes.values() for i, r in enumerate(members)}
        order.sort(key=lambda r: (position[r], places[r][0]))
    return sorted(order[:writers])


class DcpLoadParams(DcpShardParams):
    """The params of `checkpoint.dcp_load`, which `checkpoint.dcp_load_full`
    extends."""

    reads_checkpoint: ClassVar[bool] = True

    cache: CachePolicy = CachePolicy.COLD
    """The page-cache state of the files each rank loads: `cold`, `warm`, or `as-is`."""


class DcpLoadFullParams(DcpLoadParams):
    """The params of `checkpoint.dcp_load_full`."""

    target_bytes: Annotated[ByteCount, Field(ge=1)] = 1073741824
    """Bytes of tensor data in the whole state dict that each rank loads, such as
    `1GiB`. A `checkpoint_dir` saved by `checkpoint.dcp_save` needs that run's
    `target_bytes` times its rank count."""
    save_ranks: PositiveInt | None = None
    """The ranks that save each event's checkpoint in setup, ranks 0 up, at most
    the rank count, or with null the ranks of one node. A `checkpoint_dir` refuses
    it."""

    @model_validator(mode="after")
    def _saves_only_without_a_kept_checkpoint(self) -> DcpLoadFullParams:
        if self.save_ranks is not None and self.checkpoint_dir is not None:
            raise ValueError(
                "save_ranks sets the ranks that save the checkpoint of each event, "
                "and a checkpoint_dir is loaded as kept, so set only one of them"
            )
        return self


def _run_dir(ctx: RunContext) -> str:
    return f"{ctx.target}/prism-checkpoint/{ctx.run_id}"


def _make_run_dir(ctx: RunContext, created: list[str]) -> None:
    root = _run_dir(ctx)
    if make_root(root):
        created.append(root)


def _checkpoints(ctx: RunContext, params: CheckpointParams) -> list[str]:
    """Return the checkpoint directory of each event: `ckpt-<i>` of the run for event
    i, or `checkpoint_dir` for every event when a load names one. The runner sets
    the cache of every event's files before the phase, so under `cold` each load
    reads files that no earlier event read."""
    if params.checkpoint_dir is not None:
        return [params.checkpoint_dir] * params.events
    return [f"{_run_dir(ctx)}/ckpt-{i}" for i in range(params.events)]


def _writes(ctx: RunContext, params: TorchSaveParams) -> bool:
    return params.writer == "all_ranks" or ctx.rank.rank == 0


def _device(ctx: RunContext, params: CheckpointParams) -> str:
    """Return this rank's device, made current for `device=cuda`. Raises
    `RequirementMissing` (`missing_dependency`, exit 3) naming `gpu` when
    `device=cuda` and torch sees no GPU."""
    if params.device == "cpu":
        return "cpu"
    import torch

    count = torch.cuda.device_count()
    if count == 0:
        rank = ctx.rank.rank
        raise RequirementMissing(
            f"requirement gpu is not met on rank {rank}: torch sees no CUDA device",
            rank,
        )
    device = device_for(ctx.rank.local_rank, count)
    torch.cuda.set_device(device)
    return device


def _current(device: str) -> None:
    """Make `device` current in the calling thread under CUDA. CUDA's current
    device is per thread, and a bounded step runs its call in a thread of its
    own, where DCP's object collectives over NCCL use it."""
    if device != "cpu":
        import torch

        torch.cuda.set_device(device)


def _probe(device: str, group: ProcessGroup | None) -> None:
    """Run once each collective that a DCP save makes over `group`, or the
    default group when None. As in the plan and write steps of
    `torch.distributed.checkpoint`'s `_DistWrapper`, gather to group rank 0,
    scatter from it, and broadcast from it, each with a one-element object.
    NCCL connects a group's peers at a collective's first launch, so a group
    whose collectives never complete fails within `PRISM_RDZV_TIMEOUT_S` before
    the first save. A rank outside `group` does nothing."""
    import torch.distributed as dist

    rank = dist.get_rank(group)
    if rank == -1:
        return
    _current(device)
    root = 0 if group is None else dist.get_global_rank(group, 0)
    size = dist.get_world_size(group)
    dist.gather_object(
        0,
        object_gather_list=[None] * size if rank == 0 else None,
        dst=root,
        group=group,
    )
    dist.scatter_object_list(
        [None],
        scatter_object_input_list=[0] * size if rank == 0 else None,
        src=root,
        group=group,
    )
    dist.broadcast_object_list([0], src=root, group=group)


def _build(
    params: CheckpointParams,
    device: str,
    shard: tuple[int, int] | None = None,
    total: int | None = None,
) -> dict[str, torch.Tensor]:
    """Return the seeded state dict of `params` on `device`, of `total` bytes or
    else `target_bytes`, or for `shard`, a `(rank, world)` pair, that rank's slice
    of each tensor from `synthetic_model.build_shard`."""
    import torch

    from prism_bench.scenarios import synthetic_model

    model = (
        params.target_bytes if total is None else total,
        getattr(torch, params.dtype),
        params.tensor_size_distribution,
        params.seed,
        device,
        params.max_tensor_share,
    )
    if shard is None:
        return synthetic_model.build(*model)
    return synthetic_model.build_shard(*model, *shard)


def _digests(state: Mapping[str, torch.Tensor]) -> dict[str, bytes]:
    """Return the blake2b digest of each tensor's bytes, copied to the CPU."""
    import torch

    digests = {}
    for name, tensor in state.items():
        t = tensor.detach().cpu()
        # A sparse tensor has no data pointer of its values to read.
        t = (t if t.layout == torch.strided else t.to_dense()).contiguous()
        kind = (str(tensor.layout), str(t.dtype), tuple(t.shape), tensor.requires_grad)
        digest = hashlib.blake2b(repr(kind).encode())
        # UntypedStorage has no buffer protocol and the torch wheel does not pull in
        # numpy, so the bytes are read at the data pointer.
        digest.update(ctypes.string_at(t.data_ptr(), t.nbytes))
        digests[name] = digest.digest()
    return digests


def _differs(expected: Mapping[str, bytes], source: str, state: object) -> str | None:
    """Return the words that name `source` and the first tensor of `state`, in name
    order, whose digest differs from `expected` or that only one side holds, or
    None when every digest matches."""
    import torch

    if not isinstance(state, dict) or not all(
        isinstance(t, torch.Tensor) for t in state.values()
    ):
        kind = type(state).__name__
        return f"{source} decodes to a {kind}, not a state dict of tensors"
    got = _digests(state)
    bad = sorted(
        (
            name
            for name in got.keys() | expected.keys()
            if got.get(name) != expected.get(name)
        ),
        key=str,
    )
    if bad:
        return (
            f"{source} differs from the seeded state dict at tensor {bad[0]} (blake2b)"
        )
    return None


def _matched(
    check: Check, expected: Mapping[str, bytes], source: str, state: object
) -> bool:
    """Judge `state`, the state dict that `source` decoded to, with `check` by its
    tensor digests against `expected`, as wrong data in the words of `_differs`
    when one differs, and return whether every digest matched, the condition of a
    distinct-data bound (`RunContext.record_data`). An error of the digests other
    than an `OSError` or a `PrismError`, such as a failed allocation of a tensor's
    copy, raises `ScenarioError` (kind `scenario_error`, exit 4) naming `source`,
    and `check` counts no judgment."""
    try:
        words = _differs(expected, source, state)
    except (OSError, PrismError):
        raise
    except Exception as err:
        cause = f"cannot judge {source}: {type(err).__name__}: {err}"
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, cause) from err
    check.read(state, lambda _: words)
    return words is None


def _judge_load(
    check: Check,
    expected: Mapping[str, bytes],
    source: str,
    state: object,
    errors: list[ScenarioError],
) -> bool:
    """Judge the decoded `state` by `_matched` and return whether it matched.
    Keep the first `ScenarioError` in `errors` for verify and return False for
    a load whose judgment raises it."""
    try:
        return _matched(check, expected, source, state)
    except ScenarioError as err:
        if not errors:
            # Tracebacks can keep a load's tensors alive between ops.
            pending: list[BaseException | None] = [err]
            seen: set[int] = set()
            while pending:
                linked = pending.pop()
                if linked is None or id(linked) in seen:
                    continue
                seen.add(id(linked))
                linked.__traceback__ = None
                pending.extend((linked.__cause__, linked.__context__))
            errors.append(err)
        return False


def _read_back(path: str) -> bytes:
    """Return the blake2b digest of the bytes of `path`, which setup reads back,
    untimed, right after the save of `path` returned, by `read_digest_and_close`.
    Raises `IoError` (kind `io_error`, exit 4) naming the read or the close that
    failed (`faults.raise_faults`)."""
    got, shut = read_digest_and_close(path)
    raise_faults(got if isinstance(got, Fault) else None, shut)
    assert isinstance(got, bytes)  # raise_faults raised for a Fault
    return got


def _changed(path: str, digest: bytes, now: bytes) -> str | None:
    """Return the words of wrong data when `now`, the digest of the bytes of `path`
    read again, differs from `digest`, the one setup took, or None: a `Check`'s
    judge of a file read again."""
    if now == digest:
        return None
    return f"{path} changed since setup read it back (blake2b)"


def _judge_files(
    check: Check, saved: Mapping[str, bytes], where: str, limits: list[ScenarioError]
) -> bool:
    """Judge each file of `saved`, in path order, by the blake2b digest of its bytes,
    read again by `read_digest_and_close`, against the digest that `saved` holds,
    which setup took when it read the file back after its save: a file whose bytes
    changed since then is wrong data (`_changed`). A read or a close that fails is a
    storage fault met at `where`, which `check` counts and judges as nothing, since
    bytes never read show no change. An open or a read that runs out of file
    descriptors leaves its file unjudged, counted as skipped (`Check.skip`), and adds
    its client limit to `limits`. Return whether every file read back with its digest
    and closed. A read that raises an error other than an `OSError`, or a client
    limit that a failed close follows, raises (`faults.read_fd_and_close`)."""
    matched = True
    for path in sorted(saved):
        try:
            got, shut = read_digest_and_close(path)
        except ScenarioError as limit:
            if fd_exhaustion(limit) is None:
                raise
            limits.append(limit)
            check.skip(1)
            matched = False
            continue
        digest = saved[path]
        matched &= check.read(got, partial(_changed, path, digest), where) == digest
        matched &= not check.met(shut, where)
    return matched


def _judge_saved(
    check: Check, saved: Mapping[str, bytes], where: str, err: Exception
) -> None:
    """Judge each file of `saved` by `_judge_files`. A load calls it after a failed
    op, whose error `err` says nothing of the bytes it read, on the files this rank
    saved, and then raises `err`. The words of the first client limit join the notes
    of `err`, after the last file or when the judgment raises, so it never replaces
    the op's error. A read that raises an error other than an `OSError`, or a client
    limit that a failed close follows, raises out of the judgment in place of `err`,
    the failed close as the `IoError` that names it (`faults.read_fd_and_close`),
    with the words of `err`, its notes included, joined to its notes
    (`errors.noted`)."""
    limits: list[ScenarioError] = []
    try:
        _judge_files(check, saved, where, limits)
    except Exception as failed:
        noted(failed, [_limited(err, limits)])
        raise
    _limited(err, limits)


def _limited(err: Exception, limits: Sequence[ScenarioError]) -> Exception:
    """Return `err` with the words of the first of `limits`, the client limits of a
    load's judgment, after its notes, or `err` as it is when `limits` is empty."""
    if limits:
        vars(err).setdefault("__notes__", []).append(error_words(limits[0]))
    return err


def _teardown(
    ctx: RunContext, params: CheckpointParams, files: Iterable[str], created: list[str]
) -> None:
    """Unless `keep=true`, unlink this rank's files before every rank meets and
    the rank that created the run directory removes it."""
    if params.keep:
        return

    def unlink_files() -> None:
        for path in files:
            with suppress(FileNotFoundError):
                os.unlink(path)

    call_each([unlink_files, partial(remove_roots, ctx, created)])


class TorchSaveScenario:
    """Save the seeded state dict with `torch.save`, one file per writer rank.

    Setup bounds every rank's torch threads with `_bound_threads`, then builds the state
    dict on each writer rank, rank 0 under `writer=rank0` and every rank under
    `all_ranks`, untimed, and moves it to the rank's device. In its one phase, `save`,
    an op saves one file, applies `durability`, and counts the file's bytes on disk.
    Under `device=cuda` the save copies each tensor to host memory inside the op, as
    `dcp.save` does. A rank that saves nothing, every rank but 0 under `writer=rank0`,
    does nothing in the phase, so its window holds no work. No torch.distributed group
    starts. Verify loads every saved file and compares blake2b digests, and judges a
    file that does not decode by a fresh save of the same state into memory and a
    second decode of the file (`_decoded`). After a file whose open, decode, or
    judgment raised, it goes on to the next, and it raises the first such error
    after the last file. An open or a read of a file that runs out of file
    descriptors raises a client limit (`scenario_error`, exit 4), never wrong
    data. `device=cuda` with no visible GPU raises
    `RequirementMissing` (`missing_dependency`, exit 3), a digest mismatch, or a file
    whose second decode fails too where the fresh save decodes, is wrong data
    (`verify_mismatch`, exit 4).

    See the benchmark page.
    """

    name: ClassVar[str] = "checkpoint.torch_save"
    version: ClassVar[int] = 8
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one rank's save of a whole checkpoint file",
        synchronized=False,
        param_scale={"target_bytes": "per_rank", "events": "per_rank"},
    )
    Params = TorchSaveParams
    requires: ClassVar[frozenset[Requirement]] = frozenset({"torch"})

    def __init__(self) -> None:
        self._state: dict[str, torch.Tensor] = {}
        self._digests: dict[str, bytes] = {}
        self._files: list[str] = []
        self._created: list[str] = []
        self._saved = 0

    def phases(self, params: TorchSaveParams) -> list[PhaseSpec]:
        rank0 = params.writer == "rank0"
        return [
            PhaseSpec(
                "save", SpanKind.MEASURED, params.cache, params.events, ops_vary=rank0
            )
        ]

    def setup(self, ctx: RunContext, params: TorchSaveParams) -> None:
        _bound_threads(ctx, "save")
        ctx.record_data(IoMode.BUFFERED, params.durability, params.seed)
        device = _device(ctx, params)
        if not _writes(ctx, params):
            return
        rank = ctx.rank.rank
        self._files = [f"{d}/rank{rank}.pt" for d in _checkpoints(ctx, params)]
        if params.durability is Durability.NONE:
            # Each save leaves its file open until the phase ends.
            reserve_fds(len(self._files), "events")
        _make_run_dir(ctx, self._created)
        for path in self._files:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        state = _build(params, "cpu")
        self._digests = _digests(state)
        self._state = {name: t.to(device) for name, t in state.items()}

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: TorchSaveParams, rec: Recorder
    ) -> None:
        # A rank that saves nothing keeps an empty window (REVIEW.md I4).
        if not self._files:
            return
        import torch

        from prism_bench.scenarios.synthetic_model import logical_bytes

        for i in op_range(len(self._files), phase, ctx):
            path = self._files[i]
            with rec.op(0) as op:
                fd = open_for(path, "w", IoMode.BUFFERED)
                with closing_on_error(fd), buffered_writer(fd, path) as f:
                    torch.save(self._state, f)
                apply_durability(fd, params.durability, path)
                # Handed off before the byte count, which can fail and would
                # leave the open fd of durability none to no one.
                if params.durability is Durability.NONE:
                    ctx.defer_close(fd)
                op.set_bytes(os.stat(path).st_size)
            self._saved = i + 1
        rec.set_logical_bytes(logical_bytes(self._state) * self._saved)

    def verify(self, ctx: VerifyContext, params: TorchSaveParams) -> None:
        import torch

        def decode(f: Any) -> dict[str, torch.Tensor]:
            loaded: dict[str, torch.Tensor] = torch.load(
                f, map_location="cpu", weights_only=True
            )
            return loaded

        def fresh() -> None:
            buffer = io.BytesIO()
            torch.save(self._state, buffer)
            buffer.seek(0)
            decode(buffer)

        def load(
            fd: int, path: str, failed: list[Fault | ScenarioError]
        ) -> dict[str, torch.Tensor]:
            with _decoding(path):
                # The fd stays open, for close_fault to close and name its close.
                stream = _Reads(os.fdopen(fd, "rb", closefd=False), path, failed)
                # A second decode reads from the start, not where the first left
                # the fd.
                stream.seek(0)
                return decode(stream)

        check = ctx.check("verify")

        def judged(path: str) -> bool:
            fd = open_fd(path)
            if isinstance(fd, Fault):
                check.read(fd, partial(_undecoded, path), "verify")
                return False
            judge = partial(_matched, check, self._digests, path)
            try:
                same = _decoded(check, path, partial(load, fd, path), fresh, judge)
            finally:
                shut = check.met(close_fault(fd, path), "verify")
            return same and not shut

        matched = True
        held: OSError | PrismError | None = None
        for path in self._files[: self._saved]:
            try:
                # A judgment that raises before it counted its file counts it as
                # skipped.
                with check.planned(1):
                    matched &= judged(path)
            except (OSError, PrismError) as err:
                held, matched = held or err, False
        if held is not None:
            raise held
        if matched and self._saved and ctx.rank.rank == 0:
            # Every save of the run writes the same bytes, but for the device
            # tag each file names, so rank 0's first file bounds them.
            size = _bound(self._files[:1])
            ctx.record_data(IoMode.BUFFERED, params.durability, params.seed, size)

    def teardown(self, ctx: RunContext, params: TorchSaveParams) -> None:
        _teardown(ctx, params, self._files, self._created)


class TorchLoadScenario:
    """Load a `torch.save` checkpoint onto each rank's own device.

    Setup saves the state dict of `checkpoint.torch_save` for the same params once per
    event, to `ckpt-<i>` for event i, untimed, unless `checkpoint_dir` names a kept one,
    and reads each file it saved back for its blake2b digest. Before its one phase,
    `load`, the runner brings every event's file to `cache`. Op i runs `torch.load` of
    event i's file onto the rank's device, waits for the GPU, and counts the file's
    bytes on disk, which under `writer=rank0` only local rank 0 credits. The phase
    compares the blake2b digests of each load before the last and frees its state
    dict, so a rank holds one state dict between loads. After a load
    that fails, the rank that saved the file reads it again and compares its digest
    (`_judge_saved`). Verify first does so for the file of every load (`_judge_files`),
    then compares the blake2b digests of the last load. A `checkpoint_dir`
    on another mount than the target raises `ContextConflict` (`context_conflict`, exit
    2), `device=cuda` with no visible GPU `RequirementMissing` (`missing_dependency`,
    exit 3), a file that stays cached `cache_not_cold` (exit 3), a digest mismatch, or a
    saved file whose bytes changed since setup read them back, is wrong data
    (`verify_mismatch`, exit 4), a failed read back in setup `IoError` (`io_error`, exit
    4), any other failed load, a read or a close that fails in verify, or an open or a
    read there that runs out of file descriptors, `scenario_error` (exit 4), and a
    failed close of the file `IoError` (`io_error`, exit 4).
    Verify raises the first `ScenarioError` (exit 4) of the load judgments, such as
    a failed allocation of a tensor's copy, after the last load's judgment.

    See the benchmark page.
    """

    name: ClassVar[str] = "checkpoint.torch_load"
    version: ClassVar[int] = 9
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one rank's load of a whole checkpoint file",
        synchronized=False,
        param_scale={"target_bytes": "per_rank", "events": "per_rank"},
    )
    Params = TorchLoadParams
    requires: ClassVar[frozenset[Requirement]] = frozenset({"torch"})

    def __init__(self) -> None:
        self._device = "cpu"
        self._paths: list[str] = []
        self._written: list[str] = []
        self._created: list[str] = []
        self._digests: dict[str, bytes] = {}
        self._saved: dict[str, dict[str, bytes]] = {}
        self._loaded: dict[str, torch.Tensor] = {}
        self._load_errors: list[ScenarioError] = []
        self._loads_matched = True
        self._logical = 0
        self._loads = 0

    def phases(self, params: TorchLoadParams) -> list[PhaseSpec]:
        return [PhaseSpec("load", SpanKind.MEASURED, params.cache, params.events)]

    def setup(self, ctx: RunContext, params: TorchLoadParams) -> None:
        if params.checkpoint_dir is not None:
            _kept_on_target(ctx, params.checkpoint_dir)
        import torch

        from prism_bench.scenarios.synthetic_model import logical_bytes

        _bound_threads(ctx, "load")
        ctx.record_data(IoMode.BUFFERED, params.durability, params.seed)
        self._device = _device(ctx, params)
        writer = 0 if params.writer == "rank0" else ctx.rank.rank
        self._paths = [f"{d}/rank{writer}.pt" for d in _checkpoints(ctx, params)]
        state = _build(params, "cpu")
        self._digests = _digests(state)
        self._logical = logical_bytes(state)
        if params.checkpoint_dir is None and _writes(ctx, params):
            # Set first so teardown removes a partial file when a save raises.
            self._written = self._paths
            _make_run_dir(ctx, self._created)
            for path in self._paths:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                # Synced before close, or a cold drop can miss its pages, as on
                # a network client (inferred, docs/timing-protocol.md).
                fd = open_for(path, "w", IoMode.BUFFERED)
                with closing_on_error(fd), buffered_writer(fd, path) as f:
                    torch.save(state, f)
                apply_durability(fd, Durability.FSYNC, path)
                # No collective follows in setup, so a read back that fails
                # raises on this rank alone.
                self._saved[path] = {path: _read_back(path)}
        ctx.cache_files("load", sorted(set(self._paths)))

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: TorchLoadParams, rec: Recorder
    ) -> None:
        import torch

        cuda = self._device != "cpu"
        counts_bytes = params.writer == "all_ranks" or ctx.rank.local_rank == 0
        load_check: Check | None = None
        for i in op_range(phase.iterations, phase, ctx):
            # Freeing the previous load outside the span keeps one state dict on
            # the rank between loads (REVIEW.md I4).
            self._loaded = {}
            path = self._paths[i]
            try:
                with rec.op(0) as op:
                    fd = open_for(path, "r", IoMode.BUFFERED)
                    with closing_on_error(fd), _decoding(path):
                        # A reader with closefd=False buffers nothing to write, so
                        # its close, whenever it comes, makes no call on fd.
                        self._loaded = torch.load(
                            os.fdopen(fd, "rb", closefd=False),
                            map_location=self._device,
                            weights_only=True,
                        )
                        if cuda:
                            torch.cuda.synchronize()
                        size = os.fstat(fd).st_size
                    close_named(fd, path)
                    op.set_bytes(size if counts_bytes else 0)
            except Exception as err:
                # Only a digest shows wrong bytes, after the op's span.
                noted(err, self._load_errors)
                saved = self._saved.get(path, {})
                _judge_saved(ctx.check(phase.name), saved, phase.name, err)
                raise
            if i < phase.iterations - 1:
                if load_check is None:
                    load_check = ctx.check(phase.name, unit="loads")
                self._loads_matched &= _judge_load(
                    load_check,
                    self._digests,
                    f"load {i + 1} of {path}",
                    self._loaded,
                    self._load_errors,
                )
            self._loads = i + 1
        rec.set_logical_bytes(self._logical * self._loads)

    def verify(self, ctx: VerifyContext, params: TorchLoadParams) -> None:
        check = ctx.check("verify")
        load_check = ctx.check("verify", unit="loads")
        limits: list[ScenarioError] = []
        matched = self._loads_matched
        for path in self._paths[: self._loads]:
            matched &= _judge_files(check, self._saved.get(path, {}), "verify", limits)
        try:
            n = self._loads
            last = f"load {n} of {self._paths[n - 1]}"
            matched &= _judge_load(
                load_check, self._digests, last, self._loaded, self._load_errors
            )
        except Exception as failed:
            noted(failed, limits[:1])
            raise
        if self._load_errors:
            raise noted(self._load_errors[0], limits[:1])
        if limits:
            raise limits[0]
        kept_by_all = params.checkpoint_dir is not None and params.writer != "rank0"
        if matched and ctx.rank.rank == 0 and not kept_by_all:
            # Every counted file holds the bytes of the one rank 0 wrote or reads,
            # and each load matched the seeded state.
            size = _bound(self._paths[:1])
            ctx.record_data(IoMode.BUFFERED, params.durability, params.seed, size)

    def teardown(self, ctx: RunContext, params: TorchLoadParams) -> None:
        if params.checkpoint_dir is None:
            _teardown(ctx, params, self._written, self._created)


GpuCheck = tuple[tuple[str, int] | None, str | None]
"""One rank's GPU check: its failure's error args or None, and the UUID of the GPU it
selected, or None on the CPU."""


def first_gpu_failure(checks: Sequence[GpuCheck]) -> tuple[str, int] | None:
    """Return the error args of the first failed GPU check in rank order, where a
    rank fails on its own failure or when it selected the GPU of a lower rank, or
    None when every rank holds a GPU of its own or runs on the CPU."""
    # NCCL refuses two ranks on one GPU. Comparing UUIDs, not visible indices,
    # accepts ranks that each see only their own GPU as cuda:0, as under Slurm's
    # GPU binding. UUIDs are unique across hosts, so no node key is needed.
    holders: dict[str, int] = {}
    for rank, (failure, gpu) in enumerate(checks):
        if failure is not None:
            return failure[0], failure[1]
        if gpu is not None and holders.setdefault(gpu, rank) != rank:
            message = (
                f"requirement gpu is not met on rank {rank}: it selected GPU-{gpu}, "
                f"which rank {holders[gpu]} already uses"
            )
            return message, rank
    return None


def _save_group(ctx: RunContext, params: DcpLoadFullParams) -> list[int]:
    """Return the ranks of a separate DCP save group, the first `save_ranks` ranks
    or one node's, or no ranks if none is needed."""
    count = params.save_ranks or ctx.rank.local_world_size
    return list(range(count)) if count < ctx.rank.world_size else []


def _rank_fds(rank: int, size: int, savers: Collection[int]) -> int:
    """Return how many fds the hub, the store, and the process groups hold on `rank`,
    where `savers` are the ranks of a separate save group."""
    # With torch 2.15.0+cpu, TCPStore's server added 11 fds plus one per client.
    # Rank 0 peaked near 3N + 18 in CPU saves at 32 and 64 ranks, every other rank
    # near N + 11, and a member of the save group near N + savers + 13 to 14.
    hub, store = (size, size + 16) if rank == 0 else (1, 1)
    groups = size + (len(savers) if rank in savers else 0)
    return hub + store + groups


def _rendezvous(
    ctx: RunContext, params: CheckpointParams, savers: Collection[int]
) -> tuple[str, Store]:
    """Fail every rank on a failed GPU or file descriptor check, or return this rank's
    device, made current for `device=cuda`, and the group's store. The checks, and rank
    0's start of the store's server once every check passed, are one step of
    every rank (`RunContext.step`). The clients connect in a second step of every
    rank. A failed connect fails every rank before any rank starts the group."""
    import torch

    # torch.distributed re-exports the stores without listing them in __all__, so
    # mypy --strict accepts only the module that defines them.
    from torch._C._distributed_c10d import HashStore, TCPStore

    rank, size = ctx.rank.rank, ctx.rank.world_size
    host = ctx.rank.rdzv[0] if ctx.rank.rdzv else ""
    timeout = timedelta(seconds=rdzv_timeout_s())
    devices: list[str] = []
    servers: list[TCPStore] = []

    def check() -> GpuCheck:
        try:
            devices.append(_device(ctx, params))
        except RequirementMissing as err:
            return (err.message, rank), None
        if size > 1:
            raise_fd_limit(
                _rank_fds(rank, size, savers),
                rank,
                f"rank {rank} of {size} ranks with the checkpoint store",
                f"rank {rank} cannot start the checkpoint store",
            )
        if devices[0] == "cpu":
            return None, None
        return None, str(torch.cuda.get_device_properties(devices[0]).uuid)

    def serve(checks: list[GpuCheck]) -> tuple[tuple[str, int] | None, int]:
        first = first_gpu_failure(checks)
        if first is not None or size == 1:
            return first, 0
        servers.append(
            TCPStore(
                host, 0, size, timeout=timeout, is_master=True, wait_for_workers=False
            )
        )
        return None, servers[0].port

    first, port = ctx.step(check, serve)
    if first is not None:
        raise RequirementMissing(*first)
    if size == 1:
        return devices[0], HashStore()
    clients: list[TCPStore] = []

    def connect() -> None:
        if rank != 0:
            clients.append(TCPStore(host, port, size, timeout=timeout))

    ctx.step(connect)
    return devices[0], servers[0] if rank == 0 else clients[0]


def _init_nccl(store: Store, rank: int, size: int, device: str) -> None:
    """Start the NCCL group after pointing fd 1 at stderr and `sys.stdout` at the
    original stdout, both for the rest of the process, so call it once per process."""
    import torch
    import torch.distributed as dist

    # NCCL writes its log to C stdout when NCCL_DEBUG is set, as /etc/nccl.conf may
    # do (measured with NCCL 2.26.2 and 2.30.7), and 2.30.7 keeps writing from
    # threads that stop after `main` returns. `--json` owns stdout, so fd 1 points
    # at stderr until the process exits, and the record reaches stdout through a
    # new `sys.stdout`. The old one needs no flush, as nothing prints before setup.
    out = sys.stdout
    sys.stdout = io.TextIOWrapper(
        io.FileIO(os.dup(1), "w"),
        encoding=out.encoding,
        errors=out.errors,
        line_buffering=bool(out.line_buffering),
    )
    os.dup2(2, 1)
    dist.init_process_group(
        "nccl", store=store, rank=rank, world_size=size, device_id=torch.device(device)
    )


def _join_group(
    ctx: RunContext, params: CheckpointParams, savers: Collection[int] = ()
) -> str:
    """Start the torch.distributed default group of the job's ranks and return this
    rank's device, made current for `device=cuda`. `savers` are the ranks of a
    separate save group that setup starts later, which hold more fds.

    The backend is `nccl` for `cuda` and `gloo` for `cpu`. Rank 0 serves a
    `TCPStore` on an ephemeral port, which every rank learns in the first step of
    `_rendezvous` that also holds each rank's device check, so no fixed second
    port can collide with another run on the host, and a check that fails on one
    rank fails every rank before any waits on the group. A world of one uses a
    `HashStore`. Raises
    `RequirementMissing` (`missing_dependency`, exit 3) naming `gpu` and the first
    failing rank when `device=cuda` and that rank's torch sees no GPU or the rank
    selected a GPU that a lower rank uses, because NCCL needs a GPU per rank.
    The group start is a bounded step (`RunContext.step` with `bound`), so a start
    that some rank has not finished after `PRISM_RDZV_TIMEOUT_S` fails every rank.
    """
    import torch.distributed as dist

    device, store = _rendezvous(ctx, params, savers)
    rank, size = ctx.rank.rank, ctx.rank.world_size

    def start() -> None:
        _current(device)
        if device == "cpu":
            dist.init_process_group("gloo", store=store, rank=rank, world_size=size)
        else:
            _init_nccl(store, rank, size, device)

    ctx.step(start, bound="torch group start")
    return device


def _leave_group() -> None:
    # The runner calls release after a failed torch requirement check too, so
    # leaving must not import torch.
    dist = sys.modules.get("torch.distributed")
    if dist is None or not dist.is_initialized():
        return
    # torch 2.5 destroys the group with the GIL held, and the gloo backend's
    # destructor joins its worker threads, so a worker that needs the GIL to free a
    # finished collective's tensors deadlocks the join. The gloo binding releases
    # the GIL in its destructor (torch/csrc/distributed/c10d/init.cpp), so `gloo`
    # keeps the backend alive until after the group is gone.
    devices = dist.group.WORLD._device_types
    gloo = next(
        (dist.group.WORLD._get_backend(d) for d in devices if d.type == "cpu"), None
    )
    dist.destroy_process_group()
    del gloo


@contextmanager
def _decoding(path: str) -> Iterator[None]:
    """Re-raise an error of a load of `path` in the block, other than an `OSError`
    or a `PrismError`, such as torch's decoder error or a failed allocation of the
    tensors the load fills, as a `ScenarioError` (kind `scenario_error`, exit 4)
    that names `path`, since neither names a file. Such an error says nothing of
    the bytes the load read, which only a digest comparison or a fresh save
    judges (`_differs`, `_judge_saved`, `_decoded`)."""
    try:
        yield
    except (OSError, PrismError):
        raise
    except Exception as err:
        words = f"cannot decode {path}: {type(err).__name__}: {err}"
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, words) from err


def _fault_or_limit(
    err: OSError, syscall: Literal["open", "read", "close"], path: str
) -> Fault | ScenarioError:
    """Return the `Fault` of `err`, which `syscall` raised on `path`, or, for an
    EMFILE or ENFILE, the `ScenarioError` (kind `scenario_error`, exit 4) that
    `classify` raises for a client out of file descriptors, a client limit and
    no storage fault."""
    try:
        return classify(err, syscall, path)
    except ScenarioError as limit:
        return limit


_KEPT = "prism_kept"
"""The attribute `_Reads` sets on an `OSError` that it kept, so a later call that
raises the same error keeps nothing."""


class _Reads:
    """A file object of `path` for torch and DCP to read, over `stream`, an open
    file object of it. `name` is `path`. Each method hands its call on to
    `stream`, and when the call raises an `OSError`, it appends to `failed` what
    `_fault_or_limit` makes of it, as a `read` of `path`, and raises it, but a
    seek that lseek(2) refuses with EINVAL raises the decode's `ValueError`
    instead, and an `OSError` that a call already kept is raised again with
    nothing appended. torch and DCP word the error of a read as they choose, a
    `RuntimeError` or an `AssertionError` that holds it only as text included, so
    only `failed` tells a decode that met a failed call from one whose every call
    returned. torch's zip reader calls `read` while the error of a `readinto` that
    raised is still pending, and CPython 3.10 to 3.12 clear a pending error in an
    attribute lookup that misses the type cache when the type's own dict lacks
    the name (`_PyType_Lookup` and `find_name_in_mro` in Objects/typeobject.c).
    So each name that its methods look up on it is in its class's own dict: the
    methods are defined on the class, and the attributes are `__slots__`."""

    __slots__ = ("_failed", "_stream", "name")

    def __init__(
        self, stream: Any, path: str, failed: list[Fault | ScenarioError]
    ) -> None:
        self._stream = stream
        self._failed = failed
        self.name = path

    def _keep(self, err: OSError) -> None:
        if not hasattr(err, _KEPT):
            setattr(err, _KEPT, True)
            self._failed.append(_fault_or_limit(err, "read", self.name))

    def _call(self, call: Callable[..., Any], *args: Any) -> Any:
        try:
            return call(*args)
        except OSError as err:
            self._keep(err)
            raise

    def read(self, size: int = -1) -> Any:
        return self._call(self._stream.read, size)

    def readinto(self, buffer: Any) -> Any:
        return self._call(self._stream.readinto, buffer)

    def readline(self, size: int = -1) -> Any:
        return self._call(self._stream.readline, size)

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> Any:
        try:
            return self._stream.seek(offset, whence)
        except OSError as err:
            if err.errno == errno.EINVAL:
                # lseek(2) raises EINVAL for an offset the file cannot have or for
                # a bad whence, and the buffered streams here refuse a whence they
                # do not support with a ValueError before they call it
                # (`_io__Buffered_seek_impl` in CPython's Modules/_io/bufferedio.c),
                # so the decoder asked for an offset the file cannot have: the
                # decode's error, not a storage fault.
                raise ValueError("seek to an offset the file cannot have") from err
            self._keep(err)
            raise

    def tell(self) -> Any:
        return self._call(self._stream.tell)

    def readable(self) -> Any:
        return self._call(self._stream.readable)

    def seekable(self) -> Any:
        return self._call(self._stream.seekable)


def _undecoded(what: str, err: ScenarioError) -> str:
    """Return the words of wrong data for `what`, a file or a checkpoint that a save
    of the run wrote, whose second decode failed with `err` where a fresh save of
    the same state decodes: a `Check`'s judge of a failed decode (`_decoded`)."""
    return f"{what} does not decode, but a fresh save of the same state does: {err}"


def _decoded(
    check: Check,
    what: str,
    load: Callable[[list[Fault | ScenarioError]], T],
    fresh: Callable[[], object],
    judge: Callable[[T], bool],
) -> bool:
    """Judge `what`, a file or a checkpoint that a timed save of the run wrote, and
    return whether every digest of the state its decode returned matched and no
    call of that decode failed. `load` decodes it and takes the list that `_Reads`
    and `_shard_reader` fill, as each says, and `judge` judges the state a decode
    returned with `check` and returns whether every digest matched (`_matched`).

    Once a decode ends, `check` counts each `Fault` in its list as a storage
    error, the first as a read it could not judge unless `judge` judged that
    decode's state, and then the list's first `ScenarioError`, a client out of
    file descriptors, is raised in place of any error of the decode or of its
    judgment. So a decode that returned a state after one of its calls failed,
    as when a reader read again and went on, has its state judged and still
    fails the run. An error that `judge` raises for the first decode's state is
    raised once its list is counted.

    A decode that failed with its list empty raises an `OSError` that it raised.
    One that failed with a `ScenarioError` and its list empty is judged by
    `fresh`, the same decode of a fresh save of the same state, which reads
    nothing of the target, and then by a second decode of `what`, since a first
    decode can fail for want of memory and the next one work. A failure of the
    second decode is judged as the first's, but a `ScenarioError` with its list
    empty means that the bytes of `what` read back wrong, wrong data in the words
    of `_undecoded`. When the second decode returns a state, that state is judged
    and its list counted as the first's, and then the first decode's
    `ScenarioError` (kind `scenario_error`, exit 4) is raised, also when that
    judgment or that list raises. That error is raised as well when `fresh`
    raises, as when torch cannot decode its own output or the reference runs out
    of memory or temp space."""

    def settle(failed: list[Fault | ScenarioError], judged: bool) -> None:
        faults = [f for f in failed if isinstance(f, Fault)]
        if faults and not judged:
            check.read(faults.pop(0), partial(_undecoded, what), "verify")
        for fault in faults:
            check.met(fault, "verify")
        if limits := [f for f in failed if isinstance(f, ScenarioError)]:
            raise limits[0]

    def judged(state: T, failed: list[Fault | ScenarioError]) -> bool:
        try:
            same = judge(state)
        except Exception:
            settle(failed, judged=False)
            raise
        settle(failed, judged=True)
        return same and not failed

    failed: list[Fault | ScenarioError] = []
    try:
        state = load(failed)
    except (OSError, ScenarioError) as err:
        if failed:
            settle(failed, judged=False)
            return False
        if isinstance(err, OSError):
            raise
        try:
            fresh()
        except Exception:  # noqa: BLE001, a failed reference leaves the error
            raise err
        failed = []
        try:
            again = load(failed)
        except (OSError, ScenarioError) as second:
            if failed:
                settle(failed, judged=False)
                return False
            if isinstance(second, OSError):
                raise
            check.read(second, partial(_undecoded, what), "verify")
            return False
        with suppress(OSError, PrismError):
            judged(again, failed)
        # The first decode's error, `err`.
        raise
    return judged(state, failed)


_SHARD = "prism_shard"
"""The attribute `_shard_reader` sets on an exception raised while a shard file
was open, naming that file, which DCP's own errors leave out."""


def _shard_reader(
    ckpt: str,
    failed: list[Fault | ScenarioError] | None = None,
    saved: Collection[str] = (),
) -> FileSystemReader:
    """Return a DCP `FileSystemReader` of checkpoint `ckpt` that marks an exception
    raised while one of its files is open with that file's path, as `_SHARD`, so
    `_dcp_errors` can name the file. The attribute is stored in the exception's
    `__dict__`, which DCP's gather of failures pickles. With `failed`, each file's
    stream is a `_Reads`, and `failed` also gets what `_fault_or_limit` makes of an
    `OSError` of closing a file, of opening one in `saved`, the files a save wrote
    for this load, and of an open that ran out of file descriptors. A load opens
    `.metadata` and the files it names (`FileSystemReader.read_metadata` and
    `read_data` in torch/distributed/checkpoint/filesystem.py), so a name that no
    save wrote came from `.metadata`, and any other error of its open is left to
    the decode's error. DCP joins each name to `ckpt` as a `Path`, which drops a
    leading `./`, such as the one `ckpt` has under `--target .`, so the names
    compare as `Path`s."""
    from torch.distributed.checkpoint.filesystem import FileSystem, FileSystemReader

    wrote = {Path(p) for p in saved}

    class NamingFileSystem(FileSystem):  # type: ignore[misc]
        @contextmanager
        def create_stream(self, path: str | os.PathLike[str], mode: str) -> Any:
            name = str(path)
            call: Literal["open", "close"] = "open"
            raised: OSError | None = None
            try:
                with super().create_stream(path, mode) as stream:
                    call = "close"
                    try:
                        yield stream if failed is None else _Reads(stream, name, failed)
                    except OSError as err:
                        # An OSError of the block is no close's, and `_Reads`
                        # keeps a read's.
                        raised = err
                        raise
            except Exception as err:
                if not hasattr(err, _SHARD):
                    setattr(err, _SHARD, name)
                if (
                    failed is not None
                    and isinstance(err, OSError)
                    and err is not raised
                ):
                    got = _fault_or_limit(err, call, name)
                    limit = isinstance(got, ScenarioError)
                    if call == "close" or Path(path) in wrote or limit:
                        failed.append(got)
                raise

    reader = FileSystemReader(ckpt)
    reader.fs = NamingFileSystem()
    # After a failed read of `.metadata`, `_load_state_dict` reads `__<rank>.metadata`,
    # which no save of a run writes, when the reader's read_metadata takes keyword
    # arguments (torch/distributed/checkpoint/state_dict_loader.py, lines 242-251
    # of torch 2.15, and of torch 2.12 (inferred)), so this reader's takes none.
    read_metadata = reader.read_metadata
    reader.read_metadata = lambda: read_metadata()
    return reader


@contextmanager
def _dcp_errors(ckpt: str, group_ranks: Sequence[int] | None = None) -> Iterator[None]:
    """Re-raise a failed `dcp.save` or `dcp.load` of checkpoint `ckpt` in the block
    as a `ScenarioError` (kind `scenario_error`, exit 4) of the lowest failed rank,
    naming each failed rank's exception, the file it was reading when a
    `_shard_reader` marked one, as `reading <path>`, and `ckpt`. When given,
    `group_ranks` lists the job ranks of the save's group in group rank order,
    and the error names each failed rank by its job rank. An error of DCP
    says nothing of the bytes it read, which only a digest comparison or a fresh
    save judges (`_differs`, `_judge_saved`, `_decoded`)."""
    from torch.distributed.checkpoint.api import CheckpointException

    # DCP wraps every failure in CheckpointException, which subclasses
    # BaseException (torch/distributed/checkpoint/api.py), so the runner's
    # `except Exception` would miss it and the process would die with no record.
    try:
        yield
    except CheckpointException as err:
        failures = err.failures
        if group_ranks is not None:
            failures = {group_ranks[r]: failure for r, failure in failures.items()}
        causes = "; ".join(
            f"rank {r}: {traceback.format_exception_only(exc)[-1].strip()}"
            + (f" reading {getattr(exc, _SHARD)}" if hasattr(exc, _SHARD) else "")
            for r, (exc, _) in sorted(failures.items())
        )
        words = f"DCP failed on {causes} (checkpoint {ckpt})"
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, words, min(failures)) from err


def _load_alone(
    state: dict[str, torch.Tensor], reader: FileSystemReader, rank: int
) -> None:
    """Load the DCP checkpoint of `reader`, a `_shard_reader`, into `state` with no
    collective, each `DTensor` reading only this rank's chunks. Raises DCP's
    `CheckpointException` with the failure keyed by `rank`, which DCP alone keys
    0, so `_dcp_errors` names this rank."""
    from torch.distributed.checkpoint.api import CheckpointException

    # The public load takes no `no_dist` on torch 2.5. This function, which it
    # calls, takes the same arguments from torch 2.5 to 2.15.
    from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

    try:
        _load_state_dict(state_dict=state, storage_reader=reader, no_dist=True)
    except CheckpointException as err:
        [failure] = err.failures.values()
        raise CheckpointException(err.args[0], {rank: failure}) from err


def _save_alone(state: dict[str, torch.Tensor], ckpt: str) -> None:
    """Save `state`, plain tensors such as `_local` returns, to DCP checkpoint
    `ckpt` with no collective, as a world of one, which torch 2.5 saves only for
    plain tensors."""
    from torch.distributed.checkpoint.filesystem import FileSystemWriter

    # The public save takes no `no_dist` on torch 2.5, as `_load_alone` says.
    from torch.distributed.checkpoint.state_dict_saver import _save_state_dict

    _save_state_dict(
        state_dict=state, storage_writer=FileSystemWriter(ckpt), no_dist=True
    )


def _sharded(
    ctx: RunContext,
    params: CheckpointParams,
    device: str,
    total: int,
    savers: tuple[Sequence[int], ProcessGroup] | None = None,
) -> dict[str, torch.Tensor]:
    """Return the seeded state dict of `total` bytes sharded along dim 0 over a 1-D
    device mesh of every rank, or with `savers`, a rank list in rank order and the
    group of those ranks, over that group, each saver taking the shard of its
    position in the list. Each tensor is a `DTensor` whose local part
    this rank built alone with `synthetic_model.build_shard`, so no rank holds more
    than its own shard. A rank outside the mesh builds nothing and returns an empty
    dict. Every rank's build is one step (`RunContext.step`), before any torch
    collective, and the start of the mesh over every rank is a bounded step."""
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    from prism_bench.scenarios.synthetic_model import sizes

    rank = dist.get_rank()
    members = range(dist.get_world_size()) if savers is None else savers[0]
    member = rank in members
    local: dict[str, torch.Tensor] = {}

    def build() -> None:
        if member:
            shard = (members.index(rank), len(members))
            local.update(_build(params, device, shard, total))

    # A build that raises on one rank, such as a failed allocation, fails every
    # rank here, so none waits in a torch collective for it.
    ctx.step(build)
    if not member:
        return {}
    counts = sizes(
        total,
        getattr(torch, params.dtype),
        params.tensor_size_distribution,
        params.seed,
        params.max_tensor_share,
    )
    kind = device.partition(":")[0]
    if savers is None:
        meshes: list[DeviceMesh] = []

        def start() -> None:
            _current(device)
            meshes.append(init_device_mesh(kind, (len(members),)))

        ctx.step(start, bound="device mesh start")
        [mesh] = meshes
    else:
        mesh = DeviceMesh.from_group(savers[1], kind)
    # distribute_tensor needs the whole tensor on every rank (its torch docs), and
    # from_local takes this rank's part and the global shape.
    return {
        name: DTensor.from_local(
            t, mesh, [Shard(0)], run_check=False, shape=torch.Size([n]), stride=(1,)
        )
        for (name, t), n in zip(local.items(), counts, strict=True)
    }


def _local(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return `state` with each `DTensor` replaced by this rank's shard."""
    from torch.distributed.tensor import DTensor

    return {
        name: t.to_local() if isinstance(t, DTensor) else t for name, t in state.items()
    }


def _zero_local(state: Mapping[str, torch.Tensor]) -> None:
    """Zero each tensor of `state` in place, on this rank's shard for a `DTensor`."""
    for tensor in _local(state).values():
        tensor.zero_()


def _shards(ckpt: str) -> list[str]:
    """Return every rank's `__<rank>_*.distcp` files in `ckpt` for save verify.
    Raises the `OSError` of listing `ckpt`, which `glob.glob` would turn into a
    short list."""
    with os.scandir(ckpt) as entries:
        names = [e.name for e in entries]
    return sorted(f"{ckpt}/{n}" for n in fnmatch.filter(names, "__*_*.distcp"))


def _named_shards(ckpt: str) -> list[str]:
    """Return the shard files that the `.metadata` of the DCP checkpoint `ckpt`
    names, every rank's, the files a load reads. It reads `.metadata` with DCP's
    own reader, as the load does. Raises `IoError` (kind `io_error`, exit 4) when
    the read fails, and `ScenarioError` (kind `scenario_error`, exit 4) for a file
    that does not decode to DCP metadata, each naming the file, since an error of
    the decode says nothing of the bytes it read."""
    from torch.distributed.checkpoint.filesystem import FileSystemReader

    words = f"cannot read {ckpt}/.metadata"
    try:
        storage = FileSystemReader(ckpt).read_metadata().storage_data
        names = {info.relative_path for info in storage.values()}
    except OSError as err:
        raise IoError(f"{words}: {err}") from err
    except Exception as err:
        # Whatever unpickling a file that is not DCP metadata raises.
        cause = f"{words}: {type(err).__name__}: {err}"
        raise ScenarioError(ErrorKind.SCENARIO_ERROR, cause) from err
    return sorted(f"{ckpt}/{n}" for n in names)


def _holds_world(ckpt: str, size: int) -> None:
    """Raise `UsageError` (kind `validation`, exit 2) when the `.metadata` of the
    kept DCP checkpoint `ckpt` names the shards of other than `size` ranks, and
    the errors of `_named_shards` when it cannot read it."""
    saved = {os.path.basename(p)[2:].partition("_")[0] for p in _named_shards(ckpt)}
    if len(saved) != size:
        raise UsageError(
            ErrorKind.VALIDATION,
            f"{ckpt} holds the shards of {len(saved)} ranks, not {size}; "
            "checkpoint.dcp_load_full loads it on any number of ranks",
        )


def _saved_by(named: Sequence[str], ckpt: str, rank: int) -> list[str]:
    """Return the files of DCP checkpoint `ckpt` that rank `rank` wrote in its
    save, of `named`, the shard files that its `.metadata` names: the rank's own
    shards, and on rank 0 the `.metadata` that `dcp.save` writes there."""
    own = [p for p in named if os.path.basename(p).startswith(f"__{rank}_")]
    return own + ([f"{ckpt}/.metadata"] if rank == 0 else [])


def _size(paths: Sequence[str]) -> int:
    return sum(os.stat(p).st_size for p in paths)


def _bound(paths: Sequence[str]) -> int | None:
    """Return the bytes of `paths` as a distinct-data bound, or None when a stat
    fails. Then the record keeps no bound, the op or verify that reads the file
    reports the fault, and no rank raises alone between collectives."""
    try:
        return _size(paths)
    except OSError:
        return None


def _kept_on_target(ctx: RunContext, checkpoint_dir: str) -> None:
    """Raise on every rank the `context_conflict` (exit 2) of the lowest rank whose
    `check_on_target` of `checkpoint_dir` failed. A collective, so no rank raises
    alone while the others wait in the next one."""
    ctx.step(
        partial(check_on_target, "checkpoint_dir", checkpoint_dir, str(ctx.target))
    )


def _make_dirs(ctx: RunContext, dirs: Sequence[str], created: list[str]) -> None:
    """Create the run directory and `dirs` on this rank, as one step of every rank
    (`RunContext.step`), so every rank calls it before its next torch collective.
    A create that fails on any rank fails every rank with its `io_error` (exit 4)."""

    def make() -> None:
        path = _run_dir(ctx)
        try:
            _make_run_dir(ctx, created)
            for path in dirs:
                os.makedirs(path, exist_ok=True)
        except OSError as err:
            raise IoError(f"cannot create {path}: {err}") from err

    ctx.step(make)


def _save_group_start(
    ctx: RunContext, device: str, ranks: Sequence[int]
) -> ProcessGroup | None:
    """Start the torch.distributed group of `ranks`, or none when `ranks` is empty,
    and take one bounded probe of a DCP save's collectives over it, or over the
    default group without one (`_probe`), and return the group. Every rank creates
    the group, as torch.distributed.new_group requires, in a bounded step, so NCCL
    connects the savers before the first save rather than inside a timed one."""
    import torch.distributed as dist

    group: ProcessGroup | None = None
    if ranks:
        groups: list[ProcessGroup] = []

        def start() -> None:
            _current(device)
            groups.append(dist.new_group(list(ranks)))

        ctx.step(start, bound="save group start")
        [group] = groups
    ctx.step(partial(_probe, device, group), bound="probe of the save's collectives")
    return group


class DcpSaveScenario:
    """Save the state dict sharded over the writer ranks with DCP.

    Setup creates the checkpoint directories, joins a torch.distributed group of the
    job's ranks, and shards the seeded state dict of `target_bytes` times the rank count
    along dim 0 over the writers, so under `writers=all` each rank's shard holds about
    `target_bytes`, untimed. Under other `writers`, each writer's shard holds the
    state dict's bytes over the writer count, and DCP names its files by its
    position among the writers (`writer_ranks`). In its one phase, `save`, an op runs
    `dcp.save` into one checkpoint directory on a writer, counts the bytes on disk of
    the files this rank wrote, none on a rank that writes nothing, and ends with the
    ranks' agreement that no rank's count failed, so a rank that writes nothing waits
    there for the writers. Verify loads every checkpoint on each writer alone, with no
    collective, and compares each shard's blake2b digest, and judges a checkpoint that
    does not decode by a fresh save of the rank's shards into the host's temp dir and
    a second decode of the checkpoint (`_decoded`). After a checkpoint whose decode or
    judgment raised, it goes on to the next, and it raises the first such error after
    the last checkpoint. A failed open of `.metadata` or of a file that the rank's
    save wrote is a storage fault (`scenario_error`, exit 4). An open or a read of
    the checkpoint that runs out of file descriptors raises a client limit
    (`scenario_error`, exit 4), never wrong data, and a failed open of any other
    file fails the decode. Setup raises `ContextConflict` (`context_conflict`, exit 2)
    on every rank before it creates anything when a count of `writers` exceeds the rank
    count (`world_error`). A rank that cannot create a directory raises `IoError`
    (`io_error`, exit 4) before the group starts. A rank without a GPU of its own
    under `device=cuda` raises `RequirementMissing` (`missing_dependency`, exit 3)
    on every rank, a digest mismatch, or a checkpoint whose second decode fails too
    where the fresh save decodes, is wrong data (`verify_mismatch`, exit 4), and a
    failed save raises `ScenarioError` (`scenario_error`, exit 4) of the lowest
    failed rank.

    When the writers are fewer than the ranks, they save through a group of their
    own, which setup starts and probes (`_probe`). When every rank writes, setup
    takes the same probe over the group of all ranks, so every layout's first timed
    save starts after it.

    See the benchmark page.
    """

    name: ClassVar[str] = "checkpoint.dcp_save"
    version: ClassVar[int] = 10
    # Every rank's op ends at the ranks' agreement on the counts, and under
    # writers=all dcp.save also ends in an all_reduce over every rank
    # (torch/distributed/checkpoint/state_dict_saver.py).
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one rank's part in the save of one checkpoint",
        synchronized=True,
        param_scale={"target_bytes": "per_rank", "events": "per_rank"},
    )
    Params = DcpSaveParams
    requires: ClassVar[frozenset[Requirement]] = frozenset({"numpy", "torch"})

    def __init__(self) -> None:
        self._state: dict[str, torch.Tensor] = {}
        self._digests: dict[str, bytes] = {}
        self._dirs: list[str] = []
        self._created: list[str] = []
        # The files this rank's save wrote in each checkpoint.
        self._files: dict[str, list[str]] = {}
        self._saved = 0
        # This rank's position among the writers, which DCP names its shard files
        # by, or None on a rank that writes nothing or before setup placed it.
        self._index: int | None = None
        # The job ranks of the writers' group in group rank order, which name the ranks
        # of a failed save, or None when every rank writes.
        self._writer_ranks: list[int] | None = None
        # The group of the writers, or None when every rank writes.
        self._group: ProcessGroup | None = None

    def phases(self, params: DcpSaveParams) -> list[PhaseSpec]:
        return [PhaseSpec("save", SpanKind.MEASURED, params.cache, params.events)]

    def setup(self, ctx: RunContext, params: DcpSaveParams) -> None:
        import torch

        # The first import of DCP takes about 35 ms (measured), so it runs here and
        # not inside the timed phase.
        import torch.distributed.checkpoint

        from prism_bench.scenarios.coord import check_world

        check_world(ctx.rank, params)
        threads = _bound_threads(ctx, "save")
        ctx.record_data(IoMode.BUFFERED, params.durability, params.seed)
        rank, size = ctx.rank.rank, ctx.rank.world_size
        if params.writers == "all":
            ranks = list(range(size))
        else:
            places = ctx.step(lambda: (ctx.rank.node_rank, ctx.rank.local_rank))
            ranks = writer_ranks(places, params.writers, params.writer_placement)
        if rank in ranks:
            self._index = ranks.index(rank)
        ctx.keep_raw(
            "save", {**threads, "writers": len(ranks), "writer_index": self._index}
        )
        self._dirs = _checkpoints(ctx, params)
        _make_dirs(ctx, self._dirs, self._created)
        savers = [] if len(ranks) == size else ranks
        device = _join_group(ctx, params, savers)
        total = params.target_bytes * size
        self._group = _save_group_start(ctx, device, savers)
        if self._group is not None:
            self._writer_ranks = savers
            self._state = _sharded(ctx, params, device, total, (savers, self._group))
        else:
            self._state = _sharded(ctx, params, device, total)
        self._digests = _digests(_local(self._state))
        if device == "cpu" and torch.cuda.is_available():
            # FileSystemWriter's _OverlappingCpuLoader calls current_stream() when
            # CUDA is available (torch/distributed/checkpoint/filesystem.py), which
            # would start the CUDA context, about 200 ms (measured), inside the
            # first timed save.
            torch.cuda.current_stream()

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: DcpSaveParams, rec: Recorder
    ) -> None:
        from torch.distributed.checkpoint.filesystem import FileSystemWriter
        from torch.distributed.checkpoint.state_dict_saver import save

        from prism_bench.scenarios.synthetic_model import logical_bytes

        sync = params.durability is Durability.FSYNC
        rank, index = ctx.rank.rank, self._index

        def write(ckpt: str) -> Metadata:
            writer = FileSystemWriter(ckpt, sync_files=sync)
            with _dcp_errors(ckpt, self._writer_ranks):
                return save(
                    self._state, storage_writer=writer, process_group=self._group
                )

        def count(ckpt: str, writer_index: int, metadata: Metadata) -> int:
            names = {info.relative_path for info in metadata.storage_data.values()}
            named = sorted(f"{ckpt}/{n}" for n in names)
            files = self._files[ckpt] = _saved_by(named, ckpt, writer_index)
            return _size(files)

        def write_and_count(ckpt: str) -> int:
            if index is None:
                self._files[ckpt] = []
                return 0
            return count(ckpt, index, write(ckpt))

        for i in op_range(len(self._dirs), phase, ctx):
            ckpt = self._dirs[i]
            with rec.op(0) as op:
                if self._group is None:
                    # Every rank saves, and DCP fails every rank together.
                    metadata = write(ckpt)
                    step = partial(count, ckpt, rank, metadata)
                else:
                    # Only the writers save, so the save is part of the step, and
                    # one that fails on a writer fails every rank there rather
                    # than leaving the others in the step alone.
                    step = partial(write_and_count, ckpt)
                # Every rank learns inside the op whether any count failed, so no
                # rank starts the next save alone and the window holds only ops.
                # A rank that writes nothing waits here for the writers, so its
                # op lasts the whole checkpoint's save.
                op.set_bytes(ctx.step(step)[rank])
            self._saved = i + 1
        rec.set_logical_bytes(logical_bytes(self._state) * self._saved)

    def verify(self, ctx: VerifyContext, params: DcpSaveParams) -> None:
        import torch

        rank = ctx.rank.rank
        if self._index is None:
            # A rank that writes nothing holds no shard to judge.
            return

        def load(
            ckpt: str, failed: list[Fault | ScenarioError]
        ) -> dict[str, torch.Tensor]:
            saved = {*self._files[ckpt], f"{ckpt}/.metadata"}
            # The copy that the load fills is allocated inside the converters too,
            # so a failed allocation is the decode's error.
            with _decoding(ckpt), _dcp_errors(ckpt):
                loaded = {name: torch.zeros_like(t) for name, t in self._state.items()}
                _load_alone(loaded, _shard_reader(ckpt, failed, saved), rank)
                return _local(loaded)

        def fresh() -> None:
            local = _local(self._state)
            with tempfile.TemporaryDirectory(prefix="prism-dcp-") as tmp:
                with _dcp_errors(tmp):
                    _save_alone(local, tmp)
                again = {name: torch.zeros_like(t) for name, t in local.items()}
                with _dcp_errors(tmp):
                    _load_alone(again, _shard_reader(tmp), rank)

        # No load here is collective, so a rank judges the shards it read even
        # when another rank is gone, and none waits for one that left.
        check = ctx.check("verify", unit="checkpoints")
        matched = True
        held: OSError | PrismError | None = None
        for ckpt in self._dirs[: self._saved]:
            judge = partial(_matched, check, self._digests, ckpt)
            try:
                # A judgment that raises before it counted its checkpoint counts
                # it as skipped.
                with check.planned(1):
                    matched &= _decoded(check, ckpt, partial(load, ckpt), fresh, judge)
            except (OSError, PrismError) as err:
                held, matched = held or err, False
        if held is not None:
            raise held
        if matched and self._saved and ctx.rank.rank == 0:
            # Every save of the run writes the same shards, and only each
            # `.metadata` names its own checkpoint, so they bound its bytes. Rank 0
            # always writes, first of the writers (`writer_ranks`).
            saved = self._dirs[: self._saved]
            files = [*_shards(saved[0]), *(f"{d}/.metadata" for d in saved)]
            ctx.record_data(
                IoMode.BUFFERED, params.durability, params.seed, _bound(files)
            )

    def release(self, ctx: RunContext, params: DcpSaveParams) -> None:
        _leave_group()

    def teardown(self, ctx: RunContext, params: DcpSaveParams) -> None:
        _teardown(ctx, params, chain.from_iterable(self._files.values()), self._created)


class DcpLoadScenario:
    """Load a DCP checkpoint into the state dict sharded as saved.

    Setup joins the group, shards the state dict as `checkpoint.dcp_save` does, and
    saves it once per event, to `ckpt-<i>` for event i, unless `checkpoint_dir` names a
    kept one, all untimed, and each rank reads the files it saved back for their
    blake2b digests. A rank's shard files are the `__<rank>_*.distcp` files that the
    checkpoint's `.metadata` names, the ones the load reads. Before its one phase,
    `load`, the runner brings the rank's shard files and `.metadata` of every event's
    checkpoint to `cache`. Op i runs `dcp.load` of event i's checkpoint into one copy
    of the rank's shards and counts the bytes on disk of its shard files there.
    The phase compares the shard digests and zeroes the shards between loads. After a
    load that fails, each rank reads the files it saved for that checkpoint again and
    compares their digests (`_judge_saved`). Verify first does so for the checkpoint of
    every load (`_judge_files`), then compares the shard digests of the last load.
    A `checkpoint_dir` whose `.metadata` names the shards of another world size fails
    every rank with `UsageError` (`validation`, exit 2), and one on another mount than
    the target with `context_conflict` (exit 2). A `.metadata` that a rank cannot read
    fails that rank with `IoError` (`io_error`, exit 4), and one that does not decode
    with `scenario_error` (exit 4). A rank without a GPU of its own raises
    `missing_dependency` (exit 3), a file that stays cached `cache_not_cold` (exit 3), a
    digest mismatch, or a saved file whose bytes changed since setup read them back, is
    wrong data (`verify_mismatch`, exit 4), a failed read back in setup `io_error` (exit
    4), and any other failed load, a read or a close that fails in verify, or an open or
    a read there that runs out of file descriptors, `scenario_error` (exit 4) of the
    lowest failed rank.
    Verify raises the first `ScenarioError` (exit 4) of the load judgments, such as
    a failed allocation of a tensor's copy, after the last load's judgment.

    See the benchmark page.
    """

    name: ClassVar[str] = "checkpoint.dcp_load"
    version: ClassVar[int] = 9
    # dcp.load ends in an all_gather over every rank
    # (torch/distributed/checkpoint/state_dict_loader.py).
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one rank's load of its shards of one checkpoint",
        synchronized=True,
        param_scale={"target_bytes": "per_rank", "events": "per_rank"},
    )
    Params = DcpLoadParams
    requires: ClassVar[frozenset[Requirement]] = frozenset({"numpy", "torch"})
    full: ClassVar[bool] = False

    def __init__(self) -> None:
        self._device = "cpu"
        self._sources: list[str] = []
        self._created: list[str] = []
        self._state: dict[str, torch.Tensor] = {}
        self._digests: dict[str, bytes] = {}
        self._saved: dict[str, dict[str, bytes]] = {}
        self._bytes: list[int] = []
        self._named: dict[str, list[str]] = {}
        self._load_errors: list[ScenarioError] = []
        self._loads_matched = True
        self._logical = 0
        self._loads = 0

    def phases(self, params: DcpLoadParams) -> list[PhaseSpec]:
        return [PhaseSpec("load", SpanKind.MEASURED, params.cache, params.events)]

    def setup(self, ctx: RunContext, params: DcpLoadParams) -> None:
        if params.checkpoint_dir is not None:
            _kept_on_target(ctx, params.checkpoint_dir)

        # The first import of DCP takes about 35 ms (measured), so it runs here and
        # not inside the timed phase.
        import torch.distributed.checkpoint  # noqa: F401

        from prism_bench.scenarios.synthetic_model import logical_bytes

        _bound_threads(ctx, "load")
        ctx.record_data(IoMode.BUFFERED, params.durability, params.seed)
        rank, size = ctx.rank.rank, ctx.rank.world_size
        self._sources = _checkpoints(ctx, params)
        kept = params.checkpoint_dir
        if kept is not None and not self.full:
            ctx.step(partial(_holds_world, kept, size))
        if kept is None:
            _make_dirs(ctx, self._sources, self._created)
        sources = sorted(set(self._sources))
        if self.full:
            assert isinstance(params, DcpLoadFullParams)
            ranks = [] if kept is not None else _save_group(ctx, params)
            self._device = _join_group(ctx, params, ranks)
            if kept is None:
                self._save_whole(ctx, params, ranks)
            state = _build(params, "cpu")
            self._digests = _digests(state)
            self._state = {n: t.zero_().to(self._device) for n, t in state.items()}
        else:
            self._device = _join_group(ctx, params)
            if kept is None:
                ctx.step(
                    partial(_probe, self._device, None),
                    bound="probe of the save's collectives",
                )
            total = params.target_bytes * size
            sharded = _sharded(ctx, params, self._device, total)
            if kept is None:
                for source in self._sources:
                    ctx.step(partial(self._save, sharded, source, rank, None))
            self._digests = _digests(_local(sharded))
            # Reusing the seeded shards keeps one state dict on the rank.
            _zero_local(sharded)
            self._state = sharded
        self._logical = logical_bytes(self._state)
        # A full load reads every shard file that .metadata names, and a sharded
        # load only the rank's own.
        for s in sources:
            if s not in self._named:
                self._named[s] = _named_shards(s)
        mine = "__" if self.full else f"__{rank}_"
        files = {
            s: [p for p in self._named[s] if os.path.basename(p).startswith(mine)]
            for s in sources
        }
        counts = not self.full or ctx.rank.local_rank == 0
        self._bytes = [_size(files[s]) if counts else 0 for s in self._sources]
        named = [p for s in sources for p in [*files[s], f"{s}/.metadata"]]
        ctx.cache_files("load", named)

    def _save_whole(
        self, ctx: RunContext, params: DcpLoadFullParams, ranks: list[int]
    ) -> None:
        """Save the state dict of `target_bytes` to each event's checkpoint, sharded
        over the first `save_ranks` ranks, or one node's ranks, through a group of
        their own. The other ranks save nothing, so the checkpoint's files and
        chunks stay the same as nodes are added. Before the first save, every rank
        takes one bounded probe of the save's collectives over the group the saves
        use (`_probe`)."""
        group = _save_group_start(ctx, self._device, ranks)
        savers = None if group is None else (ranks, group)
        sharded = _sharded(ctx, params, self._device, params.target_bytes, savers)
        # The ranks outside the group learn at each event's step that its files
        # are complete, and stop with the others when a save failed.
        for source in self._sources:
            ctx.step(partial(self._save, sharded, source, ctx.rank.rank, group))
        del sharded

    def _save(
        self,
        state: dict[str, torch.Tensor],
        source: str,
        rank: int,
        group: ProcessGroup | None,
    ) -> None:
        """Save `state`, this rank's part of the sharded state dict, to checkpoint
        `source` with DCP over `group`, or over every rank when None, then read
        back each file this rank wrote there for its blake2b digest (`_read_back`),
        all untimed. A rank of no part does nothing. Setup runs it as one step of
        every rank per event (`RunContext.step`), so a save, a read of
        `.metadata`, or a read back that fails on any rank fails every rank
        before the next event's save."""
        from torch.distributed.checkpoint.filesystem import FileSystemWriter
        from torch.distributed.checkpoint.state_dict_saver import save

        if not state:
            return
        with _dcp_errors(source):
            save(state, storage_writer=FileSystemWriter(source), process_group=group)
        self._named[source] = _named_shards(source)
        files = _saved_by(self._named[source], source, rank)
        self._saved[source] = {p: _read_back(p) for p in files}

    def run_phase(
        self, phase: PhaseSpec, ctx: RunContext, params: DcpLoadParams, rec: Recorder
    ) -> None:
        import torch
        from torch.distributed.checkpoint.state_dict_loader import load

        cuda = self._device != "cpu"
        last = phase.iterations - 1
        load_check: Check | None = None
        state = self._state

        def load_one(i: int) -> None:
            """Load event `i` and judge and zero its state for the next load, if any."""
            nonlocal load_check
            source = self._sources[i]
            try:
                with rec.op(0) as op:
                    reader = _shard_reader(source)
                    with _dcp_errors(source):
                        load(state, storage_reader=reader)
                    if cuda:
                        torch.cuda.synchronize()
                    op.set_bytes(self._bytes[i])
            except Exception as err:
                # Only a digest shows wrong bytes, after the op's span.
                noted(err, self._load_errors)
                saved = self._saved.get(source, {})
                _judge_saved(ctx.check(phase.name), saved, phase.name, err)
                raise
            if i < last:
                if load_check is None:
                    load_check = ctx.check(phase.name, unit="loads")
                self._loads_matched &= _judge_load(
                    load_check,
                    self._digests,
                    f"load {i + 1} of {source}",
                    _local(state),
                    self._load_errors,
                )
                _zero_local(state)
                if cuda:
                    torch.cuda.synchronize()
            self._loads = i + 1

        # Reusing one state dict puts zeroing in the phase window (REVIEW.md I4).
        # A rank that fails must agree with its peers before they enter the next
        # load's collectives (REVIEW.md I9).
        for i in op_range(phase.iterations, phase, ctx):
            if i < last:
                ctx.step(partial(load_one, i))
            else:
                load_one(i)
        rec.set_logical_bytes(self._logical * self._loads)

    def verify(self, ctx: VerifyContext, params: DcpLoadParams) -> None:
        check = ctx.check("verify")
        load_check = ctx.check("verify", unit="loads")
        limits: list[ScenarioError] = []
        matched = self._loads_matched
        for source in self._sources[: self._loads]:
            matched &= _judge_files(
                check, self._saved.get(source, {}), "verify", limits
            )
        try:
            n = self._loads
            source = f"load {n} of {self._sources[n - 1]}"
            matched &= _judge_load(
                load_check,
                self._digests,
                source,
                _local(self._state),
                self._load_errors,
            )
        except Exception as failed:
            noted(failed, limits[:1])
            raise
        if self._load_errors:
            raise noted(self._load_errors[0], limits[:1])
        if limits:
            raise limits[0]
        if matched and self._loads and ctx.rank.rank == 0:
            # Every load of the run reads the same bytes, so the shard files that
            # the .metadata of the checkpoint whose last load verify just passed
            # names, as setup read it, bound them.
            one = _bound(self._named[self._sources[self._loads - 1]])
            ctx.record_data(IoMode.BUFFERED, params.durability, params.seed, one)

    def release(self, ctx: RunContext, params: DcpLoadParams) -> None:
        _leave_group()

    def teardown(self, ctx: RunContext, params: DcpLoadParams) -> None:
        if params.checkpoint_dir is None:
            _teardown(
                ctx, params, chain.from_iterable(self._saved.values()), self._created
            )


class DcpLoadFullScenario(DcpLoadScenario):
    """Load every tensor of a DCP checkpoint onto each rank.

    Setup joins the group and saves one checkpoint per event, untimed, of a state dict
    of `target_bytes` in all, sharded over the first `save_ranks` ranks, or one node's
    ranks, through a group of their own. A `checkpoint_dir` saved by any number of ranks
    loads instead. Then each rank builds the whole state dict on the CPU, keeps its
    digests for the load judgments, and zeroes it. Before its one phase, `load`,
    the runner brings every shard file that `.metadata` names, and `.metadata`, of every
    event's checkpoint to `cache`. Op i runs `dcp.load` of event i's checkpoint into a
    single zeroed state dict on the rank's device. Local rank 0 counts the bytes of
    every shard file that the checkpoint's `.metadata` names and the node's other ranks
    count 0. Each rank that saved reads the files it saved back in setup, again after a
    load that fails, and again in verify for every load, as `checkpoint.dcp_load` does.
    The phase compares each tensor's blake2b digest and zeroes the state dict
    between loads. Verify then compares the blake2b digests of the last load. A
    `.metadata` that a rank cannot read raises that rank's `IoError` (`io_error`, exit
    4), and one that does not decode its `scenario_error` (exit 4). A rank without a GPU
    of its own raises `missing_dependency` (exit 3), a file that stays cached
    `cache_not_cold` (exit 3), a digest mismatch, or a saved file whose bytes changed
    since setup read them back, is wrong data (`verify_mismatch`, exit 4), a failed read
    back in setup `io_error` (exit 4), and any other failed load, a read or a close that
    fails in verify, or an open or a read there that runs out of file descriptors,
    `scenario_error` (exit 4) of the lowest failed rank.
    Verify raises the first `ScenarioError` (exit 4) of the load judgments, such as
    a failed allocation of a tensor's copy, after the last load's judgment.

    See the benchmark page.
    """

    name: ClassVar[str] = "checkpoint.dcp_load_full"
    version: ClassVar[int] = 9
    # dcp.load ends in an all_gather over every rank
    # (torch/distributed/checkpoint/state_dict_loader.py).
    workload: ClassVar[WorkloadInfo] = WorkloadInfo(
        op_unit="one rank's load of a whole checkpoint",
        synchronized=True,
        # Local rank 0 counts each shard file once per node, so the bytes do not grow
        # with the ranks.
        param_scale={"target_bytes": None, "events": None},
    )
    Params = DcpLoadFullParams
    full: ClassVar[bool] = True
