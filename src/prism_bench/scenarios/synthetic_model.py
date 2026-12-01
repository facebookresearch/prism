# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The seeded synthetic state dict that checkpoint scenarios save and load, whole or
one rank's dim-0 shard of it, and `logical_bytes`, the tensor bytes one rank holds.
Only checkpoint methods import this module, because it imports torch."""

from __future__ import annotations

import hashlib
import math
import random
from fractions import Fraction

import torch
from torch.distributed.tensor import DTensor

from prism_bench.scenarios.checkpoint import Distribution

_BLOCK = 65536
"""Elements per seeded block of a tensor's values."""


def sizes(
    target_bytes: int,
    dtype: torch.dtype,
    tensor_size_distribution: Distribution,
    seed: int,
    max_tensor_share: float,
) -> list[int]:
    """Return the element count of each tensor of the state dict, which sum to
    `target_bytes // dtype.itemsize`.

    Sizes are drawn from `random.Random(seed)`, `lognormal` or `uniform`, in whole
    elements, each capped at `floor(max_tensor_share * target_bytes)` bytes rounded
    down to whole elements, the product taken exactly from the share as written,
    and the last tensor takes the remainder.

    Raises `ValueError` when the cap is under one element, which `CheckpointParams`
    rejects first for the scenarios.
    """
    # A float product can fall under the exact one, as 0.57 of 1e8 gives
    # 56999999.99999999 bytes.
    cap = math.floor(Fraction(repr(max_tensor_share)) * target_bytes) // dtype.itemsize
    if cap == 0:
        # A zero cap never shrinks `left` under lognormal and is an empty range
        # under uniform.
        raise ValueError(
            f"max_tensor_share={max_tensor_share} of target_bytes={target_bytes} "
            f"holds no {dtype} element"
        )
    rng = random.Random(seed)
    left = target_bytes // dtype.itemsize
    counts = []
    while left:
        if tensor_size_distribution == "lognormal":
            # lognormvariate(0, 1) has median 1, so the median tensor is a quarter
            # of the cap and about 8 percent of draws are cut to it.
            n = round(rng.lognormvariate(0, 1) * cap / 4)
        else:
            n = rng.randint(1, cap)
        n = min(max(n, 1), cap, left)
        counts.append(n)
        left -= n
    return counts


def _values(
    seed: int, index: int, n: int, start: int, stop: int, dtype: torch.dtype
) -> torch.Tensor:
    """Return elements `[start, stop)` of tensor `index`, which holds `n` elements,
    on the CPU. Block b of the tensor holds `torch.randn` of its
    `min(_BLOCK, n - b * _BLOCK)` elements from a CPU `torch.Generator` seeded with a
    blake2b of `(seed, index, b)`, and only the blocks that overlap the range are
    drawn."""
    out = torch.empty(stop - start, dtype=dtype)
    for b in range(start // _BLOCK, -(-stop // _BLOCK)):
        lo, hi = b * _BLOCK, min((b + 1) * _BLOCK, n)
        key = hashlib.blake2b(f"{seed}/{index}/{b}".encode(), digest_size=8)
        gen = torch.Generator().manual_seed(int.from_bytes(key.digest(), "little"))
        a, z = max(start, lo), min(stop, hi)
        if (a, z) == (lo, hi):
            torch.randn(
                hi - lo, generator=gen, dtype=dtype, out=out[a - start : z - start]
            )
        else:
            # torch.randn of 10 elements is not the first 10 of 100 from the same
            # seed (measured, torch 2.14.1), so a cut block is drawn whole.
            block = torch.randn(hi - lo, generator=gen, dtype=dtype)
            out[a - start : z - start] = block[a - lo : z - lo]
    return out


def build_shard(
    target_bytes: int,
    dtype: torch.dtype,
    tensor_size_distribution: Distribution,
    seed: int,
    device: str,
    max_tensor_share: float,
    rank: int,
    world: int,
) -> dict[str, torch.Tensor]:
    """Return rank `rank` of `world`'s slice of each tensor of `build` on `device`,
    the dim-0 layout of `torch.chunk` that a `Shard(0)` DTensor uses: elements
    `[r * c, (r + 1) * c)` of a tensor of n elements, with `c = ceil(n / world)`,
    clipped to `[0, n]`, so a rank past the last chunk holds an empty tensor.

    Only the blocks that overlap the slice are drawn, so a rank holds its shard and
    one block, never the whole state dict, and the shards of ranks 0 to `world - 1`
    concatenate to `build`. Raises `ValueError` as `sizes` does.
    """
    state: dict[str, torch.Tensor] = {}
    counts = sizes(
        target_bytes, dtype, tensor_size_distribution, seed, max_tensor_share
    )
    for index, n in enumerate(counts):
        chunk = -(-n // world)
        start = min(rank * chunk, n)
        stop = min(start + chunk, n)
        values = _values(seed, index, n, start, stop, dtype)
        state[f"layer{index:04d}.weight"] = values.to(device)
    return state


def build(
    target_bytes: int,
    dtype: torch.dtype,
    tensor_size_distribution: Distribution,
    seed: int,
    device: str,
    max_tensor_share: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Return a flat state dict of 1-D `dtype` tensors on `device`, named
    `layer0000.weight` and up, of the element counts of `sizes`, so the total is
    within one element of `target_bytes`. The values come in seeded blocks, as
    `build_shard` describes, so the same arguments give the same bytes on any
    device. Raises `ValueError` as `sizes` does."""
    return build_shard(
        target_bytes,
        dtype,
        tensor_size_distribution,
        seed,
        device,
        max_tensor_share,
        rank=0,
        world=1,
    )


def logical_bytes(state_dict: dict[str, torch.Tensor]) -> int:
    """Return the tensor bytes this rank holds in `state_dict`. A `DTensor` counts
    only its local shard, because `DTensor.nbytes` is the global size on every
    rank, so the sum over the ranks of a sharded model is the model size."""
    return sum(
        t.to_local().nbytes if isinstance(t, DTensor) else t.nbytes
        for t in state_dict.values()
    )
