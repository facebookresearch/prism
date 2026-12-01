# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`synthetic_model.build`: the cap on one tensor, the total within one tensor of
the target, the same bytes from the same seed, and `ValueError` for a cap under one
element, and `synthetic_model.sizes`: a cap from the exact product of the share."""

import hashlib
from collections.abc import Mapping
from typing import Any

import pytest

from prism_bench.scenarios.checkpoint import Distribution

torch = pytest.importorskip("torch")

from prism_bench.scenarios.synthetic_model import build, sizes

TARGET = 16777216


@pytest.mark.parametrize(
    ("distribution", "share", "max_cap", "min_count"),
    [
        pytest.param("lognormal", 0.05, 838860, 20, id="0.05"),
        pytest.param("lognormal", 0.01, 167772, 100, id="0.01"),
        pytest.param("uniform", 0.05, 838860, 20, id="uniform-0.05"),
    ],
)
def test_build_distribution(
    distribution: Distribution, share: float, max_cap: int, min_count: int
) -> None:
    state = build(TARGET, torch.bfloat16, distribution, 0, "cpu", share)
    sizes = [t.nbytes for t in state.values()]
    max_nbytes = max(sizes)
    assert abs(sum(sizes) - TARGET) <= max_nbytes
    assert max_nbytes <= max_cap
    assert len(state) >= min_count
    assert list(state)[:2] == ["layer0000.weight", "layer0001.weight"]

    again = build(TARGET, torch.bfloat16, distribution, 0, "cpu", share)
    assert [t.shape for t in again.values()] == [t.shape for t in state.values()]
    assert digests(again) == digests(state)


@pytest.mark.parametrize("distribution", ["lognormal", "uniform"])
def test_build_rejects_cap_under_one_element(distribution: Distribution) -> None:
    with pytest.raises(ValueError) as err:
        build(16, torch.bfloat16, distribution, 0, "cpu", 0.05)
    assert str(err.value) == (
        "max_tensor_share=0.05 of target_bytes=16 holds no torch.bfloat16 element"
    )


def test_sizes_cap_takes_the_exact_product_of_the_share() -> None:
    """The cap of 0.57 of 1e8 bytes is 57,000,000 bytes, 14,250,000 float32
    elements, the exact product, where the float product, 56999999.99999999 bytes,
    would cap at 14,249,999. Seed 2 draws its first tensor over the cap."""
    counts = sizes(10**8, torch.float32, "lognormal", 2, 0.57)
    assert (counts[0], sum(counts)) == (14_250_000, 25_000_000)


def digests(state: Mapping[str, Any]) -> list[bytes]:
    return [
        hashlib.blake2b(t.view(torch.uint8).numpy()).digest() for t in state.values()
    ]
