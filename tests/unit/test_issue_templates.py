# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The issue forms in `.github/ISSUE_TEMPLATE/` follow GitHub's issue form syntax, the
bug form tells a reporter how to scrub a record with the tool's own arguments, and
the template chooser keeps blank issues and sends security reports to SECURITY.md.
GitHub documents the syntax of issue forms and of the chooser config at
https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/syntax-for-issue-forms
and https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/configuring-issue-templates-for-your-repository."""

import re
from pathlib import Path
from typing import Any

import pytest
import scrub_records
import yaml

TEMPLATES = Path(__file__).resolve().parents[2] / ".github" / "ISSUE_TEMPLATE"
FORMS = ["benchmark.yml", "bug.yml"]
TOP_KEYS = {"name", "description", "body", "assignees", "labels", "projects", "title"}
FIELD_TYPES = {"checkboxes", "dropdown", "input", "textarea", "upload"}
FIELD_ID = re.compile(r"[A-Za-z0-9_-]+")


def load(name: str) -> dict[str, Any]:
    doc = yaml.safe_load((TEMPLATES / name).read_text())
    assert isinstance(doc, dict), f"{name} is not a YAML mapping"
    return doc


def test_template_files() -> None:
    names = sorted(p.name for p in TEMPLATES.iterdir())
    assert names == sorted([*FORMS, "config.yml"])


@pytest.mark.parametrize("name", FORMS)
def test_issue_form_syntax(name: str) -> None:
    form = load(name)
    assert {"name", "description", "body"} <= form.keys() <= TOP_KEYS
    assert form["name"].strip() and form["description"].strip()
    fields = [e for e in form["body"] if e["type"] != "markdown"]
    assert fields, "a form needs a field that is not markdown"
    for element in form["body"]:
        attributes = element["attributes"]
        if element["type"] == "markdown":
            assert element.keys() == {"type", "attributes"}
            assert attributes["value"].strip()
        else:
            assert element["type"] in FIELD_TYPES
            assert element.keys() <= {"type", "id", "attributes", "validations"}
            assert FIELD_ID.fullmatch(element["id"]), element["id"]
            assert attributes["label"].strip()
    ids = [e["id"] for e in fields]
    labels = [e["attributes"]["label"] for e in fields]
    assert len(set(ids)) == len(ids) and len(set(labels)) == len(labels)


ENV_FILTER = (
    "`prism env --target <dir> --json | jq '{tool: .tool | {version, source_digest, "
    "torch_version}, host: .host | {python, cpu_count}, target: .target | {fs_type, "
    "block_size, direct_io_supported}, requirements}'`"
)
"""The filter of the bug form's `env` field, which keeps no host name, address, or
path of `prism env` output."""


def test_bug_form_scrubs_with_the_tools_arguments(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The note gives the arguments that `scrub_records.py --help` prints, at a width
    that keeps the usage on one line. The record field points at the scrub, and the
    env field asks for filtered output, since the scrub does not read `prism env`."""
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit) as info:
        scrub_records.main(["--help"])
    assert info.value.code == 0
    usage = capsys.readouterr().out.splitlines()[0]
    arguments = usage.removeprefix("usage: scrub_records.py [-h] ")
    assert arguments != usage
    body = load("bug.yml")["body"]
    notes = [e["attributes"]["value"] for e in body if e["type"] == "markdown"]
    assert notes, "bug.yml needs a note on what a record holds"
    assert f"`python tools/scrub_records.py {arguments}`" in notes[0]
    fields = {e["id"]: e["attributes"] for e in body if e["type"] != "markdown"}
    assert "`tools/scrub_records.py`" in fields["record"]["description"]
    env = fields["env"]["description"]
    assert ENV_FILTER in env
    assert "`tools/scrub_records.py` does not read `prism env` output" in env


def test_chooser_keeps_blank_issues_and_routes_security() -> None:
    config = load("config.yml")
    assert config.keys() == {"blank_issues_enabled", "contact_links"}
    assert config["blank_issues_enabled"] is True
    for link in config["contact_links"]:
        assert link.keys() == {"name", "url", "about"}
        assert all(isinstance(v, str) and v.strip() for v in link.values())
    urls = [link["url"] for link in config["contact_links"]]
    assert urls == ["https://github.com/facebookresearch/prism/security/policy"]
