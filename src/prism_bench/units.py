# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Byte sizes in SI and IEC units: parse them from text, format a size in IEC units,
and format rates in both, and the bounded types of a declared rate cap and a time.
An exact size gets the IEC unit that divides it, and op rates and ratios get the
formats that every report and dashboard view prints. `decimal_text` words an
exact value at a fixed number of decimals, and `percent_text` words a share as a
whole percent by its rule."""

import math
import re
from fractions import Fraction
from typing import Annotated

from pydantic import Field

from prism_bench.stats import below

PositiveBps = Annotated[float, Field(gt=0, allow_inf_nan=False)]
"""A rate in bytes per second that another rate is divided by, such as a QoS cap,
so it is finite and above 0."""

MAX_WAIT_S = 1_000_000
"""The most seconds that a duration, timeout, interval, or pause of a job may hold,
about 11.6 days, so every wait stays under the 2**31 - 1 ms timeout that poll(2)
and epoll_wait(2) take."""
MAX_WAIT_MS = MAX_WAIT_S * 10**3
MAX_WAIT_NS = MAX_WAIT_S * 10**9

Seconds = Annotated[float, Field(ge=0, le=MAX_WAIT_S, allow_inf_nan=False)]
"""A time in seconds from 0 to `MAX_WAIT_S`."""
PositiveSeconds = Annotated[float, Field(gt=0, le=MAX_WAIT_S, allow_inf_nan=False)]
"""A time in seconds above 0 and at most `MAX_WAIT_S`."""
Millis = Annotated[float, Field(ge=0, le=MAX_WAIT_MS, allow_inf_nan=False)]
"""A time in milliseconds from 0 to `MAX_WAIT_MS`."""
PositiveMillis = Annotated[float, Field(gt=0, le=MAX_WAIT_MS, allow_inf_nan=False)]
"""A time in milliseconds above 0 and at most `MAX_WAIT_MS`."""

_MULTIPLIERS = {
    "": 1,
    "B": 1,
    "KB": 10**3,
    "MB": 10**6,
    "GB": 10**9,
    "TB": 10**12,
    "KiB": 2**10,
    "MiB": 2**20,
    "GiB": 2**30,
    "TiB": 2**40,
}
_SIZE = re.compile(r"([0-9]+(?:\.[0-9]+)?)([A-Za-z]*)")


def parse_bytes(text: str) -> int:
    """Return the byte count `text` names, such as 4096 for `"4KiB"`.

    `text` is a non-negative integer or decimal followed, with no space, by nothing,
    `B`, an SI suffix (`KB MB GB TB`, powers of 10), or an IEC suffix
    (`KiB MiB GiB TiB`, powers of 2). Suffixes are case-sensitive. Raises
    `ValueError` on any other text, including a sign, a space, `k`, or a non-ASCII
    digit, and when the size is not a whole number of bytes, such as `"1.0001KiB"`.
    """
    match = _SIZE.fullmatch(text)
    if match is None or match[2] not in _MULTIPLIERS:
        raise ValueError(
            f"bad byte size {text!r}: expected a number with no suffix or one of "
            "B, KB, MB, GB, TB, KiB, MiB, GiB, TiB, and no space"
        )
    size = Fraction(match[1]) * _MULTIPLIERS[match[2]]
    if size.denominator != 1:
        raise ValueError(f"bad byte size {text!r}: not a whole number of bytes")
    return size.numerator


def format_size(n: int) -> str:
    """Return a byte count in the largest IEC unit, up to PiB, in which it is at
    least 1, with up to six significant digits, such as `"2 TiB"`, `"1.5 MiB"`, or
    `"512 B"`. Raises nothing."""
    for power, unit in (
        (50, "PiB"),
        (40, "TiB"),
        (30, "GiB"),
        (20, "MiB"),
        (10, "KiB"),
    ):
        if n >= 2**power:
            return f"{n / 2**power:g} {unit}"
    return f"{n} B"


def format_exact_size(nbytes: int) -> str:
    """Return a byte count in the largest of GiB, MiB, and KiB that divides it, such
    as `"16 MiB"`, else in bytes, such as `"1,536 B"` or `"0 B"`, so the text
    names the exact count. Raises nothing."""
    for scale, unit in ((2**30, "GiB"), (2**20, "MiB"), (2**10, "KiB")):
        if nbytes and nbytes % scale == 0:
            return f"{nbytes // scale:,} {unit}"
    return f"{nbytes:,} B"


def format_rate(bytes_per_s: float) -> tuple[str, str]:
    """Return a rate as `("12.35 GB/s", "11.50 GiB/s")`, two decimals each.

    A nonzero value below 0.005 in its unit, which two decimals print as 0.00, gets
    two significant digits, so 4,563,613 B/s reads `("0.0046 GB/s", "0.0043 GiB/s")`.
    Zero reads `0.00`. Raises nothing.
    """
    gb, gib = two_decimals(bytes_per_s / 10**9), two_decimals(bytes_per_s / 2**30)
    return f"{gb} GB/s", f"{gib} GiB/s"


def format_op_rate(ops_per_s: float, label: str) -> str:
    """Return an op rate with its label, such as `"993.6 ops/s"` or `"0.027 ops/s"`.

    A rate of 1 or more, or of zero, gets one decimal. A rate between 0 and 1 gets
    two significant digits, so a phase of one op every 37 s reads `0.027 ops/s`
    instead of the `0.0 ops/s` of a phase that did nothing. Raises nothing.
    """
    if not 0 < ops_per_s < 1:
        return f"{ops_per_s:.1f} {label}"
    return f"{_two_significant(ops_per_s)} {label}"


def op_rate(v: float, unit: str) -> str:
    """Return an op rate in `unit`, whole from 100, such as `12,250 deletes/s`,
    else as `format_op_rate` gives it. Raises nothing."""
    return f"{v:,.0f} {unit}" if v >= 100 else format_op_rate(v, unit)


def ratio_text(ratio: float | None) -> str:
    """Return a ratio with an `x`, as the text report prints it: two decimals,
    such as `0.50x` or `1,234.50x`, two significant digits under 0.01, such as
    `0.0079x`, and `-` for None, a comparison's zero baseline. Raises
    nothing."""
    if ratio is None:
        return "-"
    return f"{ratio:.2g}x" if ratio < 0.01 else f"{ratio:,.2f}x"


def decimal_text(value: Fraction, decimals: int, signed: bool = False) -> str:
    """Return `value` with `decimals` decimals, such as `0.1` for 1/20 at one
    decimal, rounded half away from zero with each half read by `stats.below`, so
    a value that its counts put exactly on a half rounds away from zero though the
    floats it came from land it a few ulps short. With `signed`, a value that
    rounds above 0 reads `+0.1`. A value that rounds to 0 takes no sign, so it
    never reads `-0.0`."""
    scaled = abs(value) * 10**decimals
    n = int(scaled)
    if not below(scaled, n + Fraction(1, 2)):
        n += 1
    digits = str(n).rjust(decimals + 1, "0")
    text = f"{digits[:-decimals]}.{digits[-decimals:]}" if decimals else digits
    if n == 0:
        return text
    return ("-" if value < 0 else "+" if signed else "") + text


def percent_text(share: Fraction, signed: bool = False) -> str:
    """Return `share` in whole percent, such as `7%` for 13/200, the
    `decimal_text` of its percent at no decimals, so a share that its counts put
    exactly on a half percent rounds away from zero. With `signed`, a percent
    above 0 reads `+7%`. A share that rounds to 0 reads `0%`, never `-0%`."""
    return decimal_text(share * 100, 0, signed) + "%"


def efficiency_text(
    first_rate: float, second_rate: float, first_scale: float, second_scale: float
) -> str:
    """Return the gain from `first_rate` to `second_rate` divided by the gain
    from `first_scale` to `second_scale`, in whole percent by `percent_text`.
    The first rate and both scales must be positive."""
    gain = Fraction(second_rate) / Fraction(first_rate)
    scale = Fraction(second_scale) / Fraction(first_scale)
    return percent_text(gain / scale)


def two_decimals(value: float) -> str:
    """Return `value` with two decimals, or with two significant digits when it
    is above 0 and below 0.005, which two decimals print as `0.00`. Raises
    nothing."""
    if 0 < value < 0.005:
        return _two_significant(value)
    return f"{value:.2f}"


def _two_significant(value: float) -> str:
    # Round to two significant digits first so 0.996 reads `1.0`, not `1.00`.
    rounded = float(f"{value:.2g}")
    decimals = 1 - math.floor(math.log10(rounded))
    return f"{rounded:.{decimals}f}"


def format_duration(ns: float) -> str:
    """Return a duration in the largest of ns, µs, ms, and s that keeps it at 1 or
    more, with three significant digits, such as `"850 ns"`, `"1.37 ms"`, or
    `"5.87 s"`, and from 1000 s in whole seconds, such as `"1,234 s"`. Raises
    nothing."""
    # Round first, so 999,600 ns reads `1.00 ms`, not `1.00e+03 µs`.
    rounded = float(f"{ns:.3g}")
    if rounded >= 1000 * 10**9:
        return f"{ns / 10**9:,.0f} s"
    for scale, unit in ((10**9, "s"), (10**6, "ms"), (10**3, "µs")):
        if rounded >= scale:
            return f"{rounded / scale:#.3g}".rstrip(".") + f" {unit}"
    return f"{rounded:.0f} ns"


def latency_text(ns: float | None, open_from_ns: int | None) -> str:
    """Return `ns` as `format_duration` words it, or `-` for None. At or above
    `open_from_ns`, return `at least` and the formatted edge. Raises nothing."""
    if ns is None:
        return "-"
    if open_from_ns is not None and ns >= open_from_ns:
        return f"at least {format_duration(open_from_ns)}"
    return format_duration(ns)


def signed_duration(ns: float) -> str:
    """Return `ns` as `format_duration` words it after its sign, `+` or `-`,
    such as `+20.0 ms` or `-122 ms`. Raises nothing."""
    return ("-" if ns < 0 else "+") + format_duration(abs(ns))
