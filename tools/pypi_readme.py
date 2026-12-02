# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The hatchling metadata hook that builds the long description of the sdist and the
wheel, which the project page on PyPI shows, from README.md with each relative link
and image path as a URL of the default branch on GitHub.

That page has no copy of the repository's files, so a link or an image that README.md
leaves relative, for GitHub to resolve, would lead nowhere there."""

import os
import re
from typing import Any

from hatchling.metadata.plugin.interface import MetadataHookInterface

# A release has no tag (Releases in CONTRIBUTING.md), so the default branch is the one
# ref that holds the released tree when the upload runs.
BRANCH = "main"
LINK = re.compile(r"\]\((?![a-z]+:)([^)\s#]+)")
IMAGE = re.compile(r'<img src="(?![a-z]+:)')


class ReadmeHook(MetadataHookInterface):
    """The `custom` metadata hook of `pyproject.toml`, which lists `readme` in
    `dynamic`."""

    def update(self, metadata: dict[str, Any]) -> None:
        """Set `metadata["readme"]` to README.md as Markdown, with two changes. A
        relative link names its file under `blob`, or its directory under `tree`, of
        the `Source` URL at `BRANCH`. The relative `src` of an `<img>` names its file
        on raw.githubusercontent.com, which serves the file's bytes. A link with a
        scheme stays, and so does a link to an anchor of the page, because
        readme_renderer, which renders the page on PyPI, gives each heading an id
        (measured with readme_renderer 46.0). The hook does not tell code from text,
        so it would rewrite the same two forms in code. README.md's code holds neither
        form. `test_pypi_page_has_no_dead_link` in `tests/unit/test_packaging.py` fails
        when a block fenced by three backticks at the start of a line, or a code span
        between single backticks, holds one, and it sees no other code."""
        source = metadata["urls"]["Source"]
        raw = source.replace("//github.com/", "//raw.githubusercontent.com/")

        def link(match: re.Match[str]) -> str:
            path = os.path.join(self.root, match[1])
            view = "tree" if os.path.isdir(path) else "blob"
            return f"]({source}/{view}/{BRANCH}/{match[1]}"

        with open(os.path.join(self.root, "README.md"), encoding="utf-8") as readme:
            text = IMAGE.sub(f'<img src="{raw}/{BRANCH}/', readme.read())
        metadata["readme"] = {
            "content-type": "text/markdown",
            "text": LINK.sub(link, text),
        }
