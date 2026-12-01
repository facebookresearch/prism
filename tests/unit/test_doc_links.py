# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Every relative link, image, and anchor in each public Markdown file, every one
outside tests/, resolves, every image has alt text, every file in docs/img/ is shown, and the page table of docs/README.md lists exactly the pages in docs/."""

import functools
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
PUBLIC = (
    "*.md",
    "docs/*.md",
    "docs/benchmarks/*.md",
    ".github/**/*.md",
    ".agents/**/*.md",
    "examples/**/*.md",
    "src/**/*.md",
)
DOC_SET = sorted({p for pattern in PUBLIC for p in ROOT.glob(pattern)})
FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
CODE_SPAN = re.compile(r"`[^`\n]*`")
LINK = re.compile(r"\]\(([^)\s]+)\)")
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")


def anchors(text: str) -> set[str]:
    """Return the ids GitHub gives the headings of Markdown `text`: the heading in
    lower case, with every character but a word character, `-`, or a space dropped,
    and each space turned into `-`."""
    headings = re.findall(r"^#+ (.+)$", FENCE.sub("", text), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


@functools.cache
def file_anchors(path: Path) -> set[str]:
    """Return `anchors` of the Markdown file `path`, read once per session."""
    return anchors(path.read_text())


def broken_links(page: Path) -> list[str]:
    """Return each relative link of `page`, outside code, whose file is missing or
    whose `#anchor` names no heading of the Markdown file it points at."""
    broken = []
    for target in LINK.findall(CODE_SPAN.sub("", FENCE.sub("", page.read_text()))):
        if re.match(r"[a-z]+:", target):
            continue
        path, _, anchor = target.partition("#")
        dest = page.parent / path if path else page
        if not dest.exists() or (
            anchor and dest.suffix == ".md" and anchor not in file_anchors(dest)
        ):
            broken.append(target)
    return broken


@pytest.mark.parametrize(
    ("text", "broken"),
    [
        pytest.param("[a](other.md) [b](other.md#a-b-c)", [], id="file-and-anchor"),
        pytest.param("[a](gone.md)", ["gone.md"], id="missing-file"),
        pytest.param("[a](other.md#nope)", ["other.md#nope"], id="missing-anchor"),
        pytest.param("[a](#title) [b](#nope)", ["#nope"], id="same-page"),
        pytest.param("[a](https://x.org/gone) `[b](gone.md)`", [], id="url-and-code"),
        pytest.param(
            "```\n[a](gone.md)\n## Fenced\n```\n[b](#fenced)", ["#fenced"], id="fence"
        ),
    ],
)
def test_broken_links(tmp_path: Path, text: str, broken: list[str]) -> None:
    (tmp_path / "other.md").write_text("# Other\n\n## A `b`, c?\n")
    page = tmp_path / "page.md"
    page.write_text(f"# Title\n\n{text}\n")
    assert broken_links(page) == broken


def test_doc_links_resolve() -> None:
    broken = {page.relative_to(ROOT).as_posix(): broken_links(page) for page in DOC_SET}
    assert {page: links for page, links in broken.items() if links} == {}


def test_primer_lists_every_page() -> None:
    primer = (DOCS / "README.md").read_text()
    table = primer.split("\n## Pages\n", 1)[1].split("\n## ", 1)[0]
    listed = set(re.findall(r"^\| \[[^]]+\]\(([^)]+)\)", table, re.MULTILINE))
    assert listed == {p.name for p in DOCS.glob("*.md")} - {"README.md"}


def test_images_have_alt_text_and_every_image_is_shown() -> None:
    shown, no_alt = set(), []
    for page in DOC_SET:
        for alt, target in IMAGE.findall(FENCE.sub("", page.read_text())):
            shown.add((page.parent / target).resolve())
            if not alt.strip():
                no_alt.append(f"{page.relative_to(ROOT).as_posix()}: {target}")
    assert no_alt == []
    # Git keeps no empty directory, so docs/img/ is absent while no page shows an
    # image.
    img = DOCS / "img"
    files = set(img.iterdir()) if img.is_dir() else set()
    assert {p.resolve() for p in files} <= shown
