# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`unit_examples(n)` caps a property at `n` examples under the `default` hypothesis
profile, the unit suite's, for a property whose example takes milliseconds of the
code under test, so 100 of them run past the unit suite's 2 s a test. A profile of
more examples than `default`, such as the 2,000 of the property-thorough job,
keeps its own count."""

from hypothesis import settings


def unit_examples(n: int) -> settings:
    """Return the settings that run `n` examples under the `default` profile and
    the active profile's count under a larger one."""
    if settings().max_examples > settings.get_profile("default").max_examples:
        return settings()
    return settings(max_examples=n)
