# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Byte-size parsing, and rate and duration formatting tables."""

import pytest

from prism_bench.units import (
    format_duration,
    format_exact_size,
    format_op_rate,
    format_rate,
    op_rate,
    parse_bytes,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("4KiB", 4096),
        ("1GB", 10**9),
        ("512", 512),
        ("1.5KiB", 1536),
        ("2TiB", 2199023255552),
    ],
)
def test_parse_bytes_table(text: str, expected: int) -> None:
    assert parse_bytes(text) == expected


@pytest.mark.parametrize(
    "text", ["", "-4KiB", "1.0001KiB", "4k", "4kb", "4 KiB", "\u0664KiB"]
)
def test_parse_bytes_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        parse_bytes(text)


@pytest.mark.parametrize(
    ("rate", "expected"),
    [
        (1e10, ("10.00 GB/s", "9.31 GiB/s")),
        (12.35e9, ("12.35 GB/s", "11.50 GiB/s")),
        (153_600, ("0.00015 GB/s", "0.00014 GiB/s")),
        (5_000_000, ("0.01 GB/s", "0.0047 GiB/s")),
        (0, ("0.00 GB/s", "0.00 GiB/s")),
    ],
)
def test_format_rate(rate: float, expected: tuple[str, str]) -> None:
    assert format_rate(rate) == expected


@pytest.mark.parametrize(
    ("ns", "expected"),
    [
        (0, "0 ns"),
        (850, "850 ns"),
        (1_000, "1.00 µs"),
        (431_000, "431 µs"),
        (999_600, "1.00 ms"),
        (1_374_000, "1.37 ms"),
        (5_870_000_000, "5.87 s"),
        (123_456_789_000, "123 s"),
        (999_600_000_000, "1,000 s"),
        (1_234_000_000_000, "1,234 s"),
    ],
)
def test_format_duration(ns: float, expected: str) -> None:
    assert format_duration(ns) == expected


def test_format_duration_prints_the_examples_of_its_docstring() -> None:
    """The docstring of `format_duration` quotes what it prints for 850 ns,
    1,374,000 ns, and 5,870,000,000 ns."""
    for ns, expected in (
        (850, "850 ns"),
        (1_374_000, "1.37 ms"),
        (5_870_000_000, "5.87 s"),
    ):
        assert format_duration(ns) == expected
        assert f'`"{format_duration(ns)}"`' in (format_duration.__doc__ or "")


@pytest.mark.parametrize(
    ("nbytes", "expected"),
    [
        (16_777_216, "16 MiB"),
        (256, "256 B"),
        (1_073_741_824, "1 GiB"),
        (1536, "1,536 B"),
        (1_572_864, "1,536 KiB"),
        (3 * 2**40, "3,072 GiB"),
        (0, "0 B"),
    ],
)
def test_format_exact_size(nbytes: int, expected: str) -> None:
    assert format_exact_size(nbytes) == expected


def test_format_op_rate_prints_the_examples_of_its_docstring() -> None:
    """The docstring of `format_op_rate` quotes both rates it prints."""
    assert format_op_rate(993.6, "ops/s") == "993.6 ops/s"
    assert format_op_rate(1 / 37, "ops/s") == "0.027 ops/s"
    docstring = " ".join((format_op_rate.__doc__ or "").split())
    assert '`"993.6 ops/s"`' in docstring
    assert '`"0.027 ops/s"`' in docstring
    assert "one op every 37 s reads `0.027 ops/s`" in docstring


def test_op_rate_prints_the_example_of_its_docstring() -> None:
    """`op_rate` prints a rate of 100 or more whole, with digit groups, as the
    example of its docstring gives it."""
    assert op_rate(12_250, "deletes/s") == "12,250 deletes/s"
    assert "such as `12,250 deletes/s`" in " ".join((op_rate.__doc__ or "").split())
