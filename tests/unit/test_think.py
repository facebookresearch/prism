# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The think hooks against known params, the think profile format and loader, the
shipped profile and its frozen bytes, and `stratified_uniforms` against a known
answer and its one-draw-per-stratum rule."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from support.profiles import SOURCE, think_doc

from prism_bench.scenarios.think import (
    THINK_PROFILE_DIR,
    ThinkProfile,
    stratified_uniforms,
    think_cv,
    think_mean_ns,
    think_profiles,
    think_words,
)

KNOTS = [(0.0, 1.0), (0.5, 4.0), (1.0, 16.0)]
URL_RULE = (
    "sources.0.url: String should match pattern "
    "'^https://(huggingface\\.co|github\\.com|pypi\\.org)/'"
)
PYPI = "https://pypi.org/project/gaps/1.0/"
PIN_RULE = (
    "sources.0: a revision that is not a 40-hex commit needs a package on "
    "https://pypi.org/ with the sha256 of its file"
)


def write_profile(directory: Path, file: str, doc: dict[str, Any]) -> None:
    profile = think_doc("t", 1, KNOTS) | doc
    (directory / file).write_text(json.dumps(profile))


@pytest.mark.parametrize(
    ("scenario", "params", "mean_ns", "cv", "words"),
    [
        ("agent.session", {"think_ms": 0}, 0.0, 0.0, "think 0"),
        (
            "agent.session",
            {"think_ms": 8215},
            8_215_000_000.0,
            1.0,
            "think 8215 ms mean, exponential",
        ),
        (
            "agent.session",
            {"think_ms": 0.5},
            500_000.0,
            1.0,
            "think 0.5 ms mean, exponential",
        ),
        ("metadata.stat", {"think_ms": 8215}, 0.0, 0.0, "think 0"),
    ],
)
def test_think_hooks_base(
    scenario: str, params: dict[str, Any], mean_ns: float, cv: float, words: str
) -> None:
    assert think_mean_ns(scenario, params) == mean_ns
    assert think_cv(scenario, params) == cv
    assert think_words(scenario, params) == words


LOGNORMAL = {"think_ms": 8215, "think_dist": "lognormal", "think_sigma": 0.91}


@pytest.mark.parametrize(
    ("params", "mean_ns", "cv"),
    [
        (LOGNORMAL, 8_215_000_000.0, 1.1353262),
        (LOGNORMAL | {"think_max_ms": 60000}, 8_120_206_725.7, 1.0422028),
        ({"think_ms": 3000, "think_dist": "fixed", "think_scale": 0.5}, 1.5e9, 0.0),
        ({"think_ms": 3000, "think_dist": "fixed", "think_max_ms": 1000}, 1e9, 0.0),
        ({"think_ms": 50, "think_max_ms": 60}, 34_940_289.4, 0.6178528),
        ({"think_ms": 50, "think_scale": 0.0}, 0.0, 0.0),
    ],
)
def test_think_hooks_session(params: dict[str, Any], mean_ns: float, cv: float) -> None:
    """The mean and spread of one pause after the scale and the cap: a lognormal of
    sigma 0.91 has cv `sqrt(exp(0.91**2) - 1)`, and a cap at 60 s cuts its mean to
    the partial mean below the cap plus the cap times the chance of a longer draw.
    An exponential capped at 1.2 means has mean `50 ms * (1 - exp(-1.2))`."""
    assert think_mean_ns("agent.session", params) == pytest.approx(mean_ns, abs=0.1)
    assert think_cv("agent.session", params) == pytest.approx(cv, abs=1e-7)


@pytest.mark.parametrize(
    ("cap_ms", "mean_ns", "cv", "tol"),
    [(1e-3, 1000.0, 5.7735e-4, 1e-6), (1e-6, 1.0, 0.0, 1e-3)],
)
def test_think_cv_cap_far_below_mean(
    cap_ms: float, mean_ns: float, cv: float, tol: float
) -> None:
    """A cap r times a 1 s exponential mean leaves a cv near `sqrt(r / 3)`. At a
    1 ns cap every pause is almost exactly the cap, where rounding can leave the
    variance a hair below 0."""
    params = {"think_ms": 1000, "think_max_ms": cap_ms}
    assert think_mean_ns("agent.session", params) == pytest.approx(mean_ns)
    assert think_cv("agent.session", params) == pytest.approx(cv, abs=tol)


@pytest.mark.parametrize(
    ("params", "words"),
    [
        ({"think_ms": 50, "think_scale": 0.0}, "think 0"),
        ({"think_ms": 50, "think_scale": 0.1}, "think 50 ms mean x 0.1, exponential"),
        ({"think_ms": 3000, "think_dist": "fixed"}, "think 3000 ms, fixed"),
        (LOGNORMAL, "think 8215 ms mean, lognormal sigma 0.91"),
        (
            LOGNORMAL | {"think_scale": 0.1, "think_max_ms": 60000},
            "think 8215 ms mean x 0.1, lognormal sigma 0.91, at most 60000 ms",
        ),
    ],
)
def test_think_words_session_forms(params: dict[str, Any], words: str) -> None:
    assert think_words("agent.session", params) == words


PROFILE = {"think_ms": 0, "think_dist": "profile", "think_profile": "gaps@1"}


@pytest.mark.parametrize(
    ("params", "mean_ns", "cv", "words"),
    [
        (PROFILE, 5_410_106_403.3, 0.7557338, "think gaps@1"),
        (
            PROFILE | {"think_scale": 0.1, "think_max_ms": 1000},
            494_124_360.5,
            0.6523130,
            "think gaps@1 x 0.1, at most 1000 ms",
        ),
        (PROFILE | {"think_scale": 0.0}, 0.0, 0.0, "think 0"),
    ],
)
def test_think_hooks_profile(
    params: dict[str, Any], mean_ns: float, cv: float, words: str, think_dir: Path
) -> None:
    """The pause of the table `KNOTS` is `16**p` s below p 0.5 and `4 * 16**(p -
    0.5)` above it, so its mean is `15 / ln 16` s and its mean square `255 / ln
    256` s². At a tenth of the time, the 1 s cap cuts every pause above p
    `0.5 + ln 2.5 / ln 16`. The midpoint rule over 4,096 cells comes within 2
    parts in 10**8 of each."""
    write_profile(think_dir, "gaps@1.json", {"name": "gaps", "version": 1})
    assert think_mean_ns("agent.session", params) == pytest.approx(mean_ns, rel=1e-7)
    assert think_cv("agent.session", params) == pytest.approx(cv, abs=1e-7)
    assert think_words("agent.session", params) == words


def test_think_profile_seconds() -> None:
    """The log of the seconds is linear in p between two knots, and p 1.0 gives the
    last knot's seconds, which `5.001 * (5.501 / 5.001) ** 1.0` misses by an ulp."""
    table = ThinkProfile.model_validate(think_doc("t", 1, KNOTS))
    assert [table.seconds(u) for u in (0.0, 0.25, 0.5, 0.75, 1.0)] == [
        1.0,
        2.0,
        4.0,
        8.0,
        16.0,
    ]
    table = ThinkProfile.model_validate(think_doc("t", 1, [(0, 5.001), (1, 5.501)]))
    assert table.seconds(1.0) == 5.501


def test_think_profiles_by_name_and_version(think_dir: Path) -> None:
    for name, version in [("b", 10), ("b", 2), ("a", 1), ("b", 1)]:
        doc = {"name": name, "version": version}
        write_profile(think_dir, f"{name}@{version}.json", doc)
    (think_dir / "README.md").write_text("# Think profiles\n")
    assert list(think_profiles()) == ["a@1", "b@1", "b@2", "b@10"]
    assert think_profiles()["b@2"].quantiles == ((0.0, 1.0), (0.5, 4.0), (1.0, 16.0))


@pytest.mark.parametrize(
    ("file", "doc", "reason"),
    [
        (
            "t@1.json",
            {"quantiles": [[0.1, 1.0], [1.0, 2.0]]},
            "the first quantile must be at p 0.0",
        ),
        (
            "t@1.json",
            {"quantiles": [[0.0, 1.0], [0.9, 2.0]]},
            "the last quantile must be at p 1.0",
        ),
        (
            "t@1.json",
            {"quantiles": [[0.0, 1.0], [0.5, 2.0], [0.5, 3.0], [1.0, 4.0]]},
            "p must increase",
        ),
        (
            "t@1.json",
            {"quantiles": [[0.0, 0.0], [1.0, 2.0]]},
            "seconds must be above 0",
        ),
        (
            "t@1.json",
            {"quantiles": [[0.0, 2.0], [1.0, 1.0]]},
            "seconds must not decrease",
        ),
        ("t@1.json", {"quantiles": [[0.0, 1.0]]}, "needs at least 2 quantiles"),
        (
            "t@1.json",
            {"quantiles": [[0.0, float("nan")], [1.0, 2.0]]},
            "quantiles.0.1: Input should be a finite number",
        ),
        (
            "t@1.json",
            {"quantiles": [[0.0, 1.0], [1.0, float("inf")]]},
            "quantiles.1.1: Input should be a finite number",
        ),
        ("t@1.json", {"version": 0}, "version: Input should be greater than 0"),
        ("t@2.json", {}, "the file name must be t@1.json"),
        ("t@1@1.json", {"name": "t@1"}, "name: String should match pattern '^[^@]+$'"),
        ("t@1.json", {"n": 0}, "n: Input should be greater than 0"),
        (
            "t@1.json",
            {"sources": []},
            "sources: Tuple should have at least 1 item after validation, not 0",
        ),
        (
            "t@1.json",
            {"sources": [SOURCE | {"title": ""}]},
            "sources.0.title: String should have at least 1 character",
        ),
        (
            "t@1.json",
            {"sources": [SOURCE | {"creator": ""}]},
            "sources.0.creator: String should have at least 1 character",
        ),
        (
            "t@1.json",
            {"sources": [SOURCE | {"url": "https://example.com/datasets/gaps"}]},
            URL_RULE,
        ),
        (
            "t@1.json",
            {"sources": [SOURCE | {"url": "http://huggingface.co/datasets/gaps"}]},
            URL_RULE,
        ),
        (
            "t@1.json",
            {"sources": [SOURCE | {"url": PYPI, "revision": "1.0"}]},
            PIN_RULE,
        ),
        (
            "t@1.json",
            {"sources": [SOURCE | {"revision": "main", "sha256": "0" * 64}]},
            PIN_RULE,
        ),
        (
            "t@1.json",
            {"sources": [SOURCE | {"revision": "1.0", "sha256": "0" * 63}]},
            "sources.0.sha256: String should match pattern '^[0-9a-f]{64}$'",
        ),
        (
            "t@1.json",
            {"sources": [SOURCE | {"license": "GPL-3.0-only"}]},
            (
                "sources.0.license: Input should be 'MIT', 'BSD-3-Clause', "
                "'Apache-2.0 OR BSD-2-Clause' or 'CC-BY-4.0'"
            ),
        ),
    ],
)
def test_think_profile_file_rules(
    file: str, doc: dict[str, Any], reason: str, think_dir: Path
) -> None:
    write_profile(think_dir, file, {"name": "t", "version": 1} | doc)
    with pytest.raises(
        ValueError, match=f"^think profile {re.escape(file)}: {re.escape(reason)}$"
    ):
        think_profiles()


PROFILE_SHA256 = {
    "public-openhands@1.json": (
        "c65abf8f815a7b6b1460d0d0627936e9f27117eef0e7c2bb12e262a3a80dfdc2"
    ),
}
"""The sha256 of every released think profile, which never changes."""


def test_released_profiles_frozen() -> None:
    files = sorted(THINK_PROFILE_DIR.glob("*.json"))
    digests = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert digests == PROFILE_SHA256


def test_public_openhands() -> None:
    """The shipped profile holds 103 knots of 5,744 gaps, and a pause between the
    knots at p 0.995 and 0.999 is their geometric mean halfway between them."""
    think_profiles.cache_clear()
    assert list(think_profiles()) == ["public-openhands@1"]
    table = think_profiles()["public-openhands@1"]
    knots = dict(table.quantiles)
    assert (table.n, len(knots), table.sources[0].title) == (
        5744,
        103,
        "OpenHands Feedback Dataset",
    )
    assert [knots[p] for p in (0.0, 0.1, 0.5, 0.9, 0.99, 0.995, 0.999, 1.0)] == [
        9.5e-05,
        1.79879,
        5.42991,
        18.7742,
        44.5857,
        53.1217,
        80.7427,
        141.156,
    ]
    assert table.seconds(0.997) == pytest.approx(65.491904, abs=1e-6)


def test_stratified_uniforms_known_answer() -> None:
    draws = stratified_uniforms("0:0:think", 5, 4)
    assert [round(u, 6) for u in draws] == [
        0.250415,
        0.737788,
        0.844041,
        0.070121,
        0.736754,
    ]
    assert sorted(int(4 * u) for u in draws[:4]) == [0, 1, 2, 3]


def test_stratified_uniforms_one_per_stratum() -> None:
    draws = stratified_uniforms("0:7:think", 64, 16)
    assert len(draws) == 64
    for start in range(0, 64, 16):
        strata = sorted(int(16 * u) for u in draws[start : start + 16])
        assert strata == list(range(16))
    assert stratified_uniforms("0:7:think", 64, 16) == draws
