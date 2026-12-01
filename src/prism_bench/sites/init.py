# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prism site init`: turn the read-only probe's `Facts` and a person's answers into
a commented `prism.site/v1` profile. A login node with Slurm gets the profile the
`prism remote site` interview drafts, and one without it a local-scheduler profile."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TextIO

import yaml
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from prism_bench.errors import ErrorKind, UsageError, load_yaml, validation_details
from prism_bench.remote.exec import Access
from prism_bench.remote.facts import Facts, mount_of
from prism_bench.remote.interview import (
    Answers,
    Question,
    _check,
    draft_site,
    questions,
)
from prism_bench.sites.profile import (
    InstallSpec,
    LaunchSpec,
    SiteProfile,
    directive_errors,
    parse_site,
)

# Raises `UsageError` kind `validation` for an answer its question cannot take.
Check = Callable[[JsonValue], None]
Ask = Callable[[Question, Check], JsonValue]

# The interview rows a person answers. Every other open row takes its default,
# unless it is required and has none.
ASKED = frozenset(
    {"workdir", "partition", "account", "qos", "ranks_per_node", "targets", "limits"}
)
NAMES = "target_names"
# The launch command of the shipped sites/local.yaml.
_LOCAL_COMMAND = "{bin} launch --ranks {ranks} -- {prism}"
_NAMES = TypeAdapter(list[str])
_LIMITS_REPLY = re.compile(r"(\d+)\s+(\d+)\s+(\d+(?:\.\d+)?)")


def load_answers(path: str | Path) -> dict[str, JsonValue]:
    """Return the answers of the `prism.answers/v1` YAML or JSON file at `path`: the
    ids of `prism remote site` plus `target_names`, a list of names.

    Raises `UsageError` kind `usage` (exit 2) when the file cannot be read, and kind
    `validation` at `answers.<id>` for an unknown id or a value its kind rejects."""
    try:
        answers = Answers.model_validate(load_yaml(path, Path.read_bytes)).answers
    except ValidationError as err:
        raise UsageError(
            ErrorKind.VALIDATION,
            f"{path} is not prism.answers/v1",
            details=validation_details(err),
        ) from None
    for id_, value in answers.items():
        if id_ == NAMES:
            _names(value, None)
        else:
            _check(id_, value)
    return answers


def init_site(
    facts: Facts, access: Access, answers: Mapping[str, JsonValue], ask: Ask
) -> tuple[SiteProfile, list[str]]:
    """Return the profile for a login node with `facts`, reached through `access`,
    and the interview's warnings. `answers` holds given answers by question id, and
    `ask` answers each other question a person must answer: the `ASKED` rows that
    are open, any open row that is required and has no default, and one
    `target_names` question per mount unless `answers` names them. Each question
    goes to `ask` with the `Check` its answer must pass.

    The profile's `access` is `access` with the answered `workdir`. Raises
    `UsageError` kind `validation` (exit 2) at `answers.target_names` for a list
    whose length differs from the mounts, an empty name, or a repeated one, what
    `draft_site` and `parse_site` raise, and what `ask` raises."""
    # The interview drafts a slurm site and is asked no access question, because
    # the profile's access is the one the probe ran through.
    given = {**answers, "access_via": "local"}
    if facts.scheduler.kind == "slurm":
        while open_ := questions(facts, given):
            q = open_[0]
            needed = q.id in ASKED or (q.required and q.default is None)
            given[q.id] = ask(q, _row_check(q.id, access)) if needed else q.default
        draft = draft_site(facts, given)
        assert draft.site is not None
        doc = draft.site.model_dump(mode="json", by_alias=True)
        warnings = draft.warnings
    else:
        for q in questions(facts, given):
            if q.id == "limits" and isinstance(q.default, dict):
                # The local scheduler runs every job on the login node.
                q = q.model_copy(update={"default": {**q.default, "max_nodes": 1}})
            if q.id in ("workdir", "targets", "limits"):
                given[q.id] = ask(q, _row_check(q.id, access))
        doc = _local_doc(facts, given)
        warnings = list(facts.warnings)
    paths = list(doc["mounts"].values())
    names = given.get(NAMES)
    if names is None:
        names = []
        for name, p in doc["mounts"].items():
            names.append(ask(_name_question(p, name), _name_check(tuple(names))))
    doc["mounts"] = dict(zip(_names(names, len(paths)), paths))
    access_doc = access.model_dump(mode="json", exclude_defaults=True)
    doc["access"] = {**access_doc, "workdir": given["workdir"]}
    return parse_site(doc), warnings


def _row_check(id_: str, access: Access) -> Check:
    """Return the check of an answer to the interview row `id_`: its kind, and the
    `_PROFILE_RULES` entry of the row, so the terminal asks again at once instead of
    `parse_site` failing after the last question."""
    rule = _PROFILE_RULES.get(id_)

    def check(value: JsonValue) -> None:
        _check(id_, value)
        if rule is not None and (errors := rule(value, access)):
            raise UsageError(
                ErrorKind.VALIDATION,
                f"answer {id_} is invalid",
                details=[{"loc": f"answers.{id_}", "msg": errors[0]}],
            )

    return check


def _model_errors(model: type[BaseModel], doc: object) -> list[str]:
    """Return the messages of the errors `model` finds in `doc`."""
    try:
        model.model_validate(doc)
    except ValidationError as err:
        return [d["msg"] for d in validation_details(err)]
    return []


def _directive_errors(text: JsonValue) -> list[str]:
    # A slurm profile always has `limits`, so its directives may not set `--time`.
    return [] if text is None else directive_errors(str(text), timed=True)


# The profile rule each typed row's answer must pass, as `parse_site` applies it to
# the field the answer fills.
_PROFILE_RULES: dict[str, Callable[[JsonValue, Access], list[str]]] = {
    "workdir": lambda v, access: _model_errors(
        type(access), {**access.model_dump(mode="json"), "workdir": v}
    ),
    "ranks_per_node": lambda v, _: _model_errors(
        LaunchSpec, {"command": "", "ranks_per_node": v}
    ),
    "python": lambda v, _: _model_errors(InstallSpec, {"python": v}),
    "platforms": lambda v, _: _model_errors(InstallSpec, {"platforms": v}),
    "partition": lambda v, _: _directive_errors(v),
    "account": lambda v, _: _directive_errors(v),
    "qos": lambda v, _: _qos_errors(v),
}


def _qos_errors(value: JsonValue) -> list[str]:
    # The QOS lands in a `launch.sbatch` entry, which `parse_site` reads as a
    # template, so a brace there would fail only after the last question.
    if value is not None and any(c in str(value) for c in "{}"):
        return ["must not hold { or }, which launch.sbatch reads as a template"]
    return _directive_errors(value and f"--qos={value}")


def _name_check(taken: tuple[JsonValue, ...]) -> Check:
    """Return the check of one target name: not in `taken`. A name is never empty,
    because an empty reply takes the default."""

    def check(value: JsonValue) -> None:
        if value in taken:
            raise _names_error(f"{value} names another target")

    return check


def _local_doc(facts: Facts, given: Mapping[str, Any]) -> dict[str, Any]:
    """Return the local-scheduler `prism.site/v1` document for `facts`, without its
    `access`, with the mount names the interview gives slurm sites."""
    return {
        "schema": "prism.site/v1",
        "name": facts.host,
        "scheduler": "local",
        "mounts": {
            "scratch" if i == 0 else f"scratch{i + 1}": target
            for i, target in enumerate(given["targets"])
        },
        "launch": {"command": _LOCAL_COMMAND, "ranks_per_node": None},
        "limits": given["limits"],
    }


def _name_question(path: str, default: str) -> Question:
    return Question(
        id=NAMES,
        prompt=f"Which plan target name maps to {path}?",
        why="a plan names its targets, and the profile gives each name its path",
        kind="text",
        required=False,
        choices=[],
        default=default,
    )


def _names(value: JsonValue, count: int | None) -> list[str]:
    """Return `value` as target names, `count` of them unless it is None, each
    non-empty and distinct, or raise the `answers.target_names` error."""
    try:
        names = _NAMES.validate_python(value, strict=True)
    except ValidationError:
        raise _names_error("must be a list of names") from None
    if count is not None and len(names) != count:
        raise _names_error(f"has {len(names)} names for {count} targets")
    if not all(names) or len(set(names)) != len(names):
        raise _names_error("each name is non-empty and distinct")
    return names


def _names_error(msg: str) -> UsageError:
    return UsageError(
        ErrorKind.VALIDATION,
        f"answer {NAMES} is invalid",
        details=[{"loc": f"answers.{NAMES}", "msg": msg}],
    )


def default_answer(q: Question, check: Check) -> JsonValue:
    """Return `q`'s default, as `--yes` and `--answers` take it, without `check`,
    because no typed answer is lost when `parse_site` rejects a default at the end.
    Raises `UsageError` kind `validation` (exit 2) at `answers.<id>` when `q` is
    required and has none."""
    if q.required and q.default is None:
        raise UsageError(
            ErrorKind.VALIDATION,
            f"question {q.id} has no default",
            details=[{"loc": f"answers.{q.id}", "msg": "give it in --answers"}],
        )
    return q.default


def terminal(stdin: TextIO, out: TextIO) -> Ask:
    """Return the `Ask` that prints each question on `out` with its why, numbered
    choices, and default as the reply that gives it, reads one reply line from
    `stdin`, and asks the same question again after a reply that `parse_reply` or
    the question's `Check` rejects. Raises `UsageError` kind `usage` (exit 2) when
    `stdin` ends first."""

    def ask(q: Question, check: Check) -> JsonValue:
        out.write(f"\n{q.prompt}\n")
        if q.why:
            out.write(f"  {q.why}\n")
        out.writelines(
            f"  {i}) {c.value}  {c.label}\n" for i, c in enumerate(q.choices, 1)
        )
        if q.kind == "limits":
            out.write("  reply max_nodes max_job_minutes max_node_hours\n")
        hint = _reply_text(q)
        while True:
            out.write(f"[{hint}] > ")
            out.flush()
            line = stdin.readline()
            if not line:
                out.write("\n")
                msg = f"stdin ended before question {q.id}; pass --answers or --yes"
                raise UsageError(ErrorKind.USAGE, msg)
            try:
                value = parse_reply(q, line.strip())
                check(value)
            except (ValueError, UsageError) as err:
                reason = err.details[0]["msg"] if isinstance(err, UsageError) else err
                out.write(f"  {reason}\n")
                continue
            return value

    return ask


def parse_reply(q: Question, text: str) -> JsonValue:
    """Return the answer that the typed reply `text` gives `q`. An empty reply is
    the default. A `choice` reply is a choice's number or any value, a `multi` reply
    is such items split at commas, `int` is a number, `bool` is y or n, and `limits`
    is `max_nodes max_job_minutes max_node_hours`, keeping the default's other
    fields. Raises `ValueError` for a reply that is none of these, or an empty reply
    to a required question with no default."""
    if not text:
        if q.required and q.default is None:
            raise ValueError("this question has no default; type a value")
        return q.default
    values = [c.value for c in q.choices]
    if q.kind == "choice":
        return _pick(text, values)
    if q.kind == "multi":
        return [_pick(t.strip(), values) for t in text.split(",") if t.strip()]
    if q.kind == "int":
        if not text.isdigit():
            raise ValueError("type a whole number")
        return int(text)
    if q.kind == "bool":
        if text.lower() not in ("y", "n"):
            raise ValueError("type y or n")
        return text.lower() == "y"
    if q.kind == "limits":
        match = _LIMITS_REPLY.fullmatch(text)
        if match is None:
            raise ValueError("type max_nodes max_job_minutes max_node_hours")
        assert isinstance(q.default, dict)
        return {
            **q.default,
            "max_nodes": int(match[1]),
            "max_job_minutes": int(match[2]),
            "max_node_hours": float(match[3]),
        }
    return text


def _pick(text: str, values: list[JsonValue]) -> JsonValue:
    """Return the value numbered `text`, counting from 1, else `text` itself."""
    if text.isdigit() and 1 <= int(text) <= len(values):
        return values[int(text) - 1]
    return text


def _reply_text(q: Question) -> str:
    """Return `q`'s default as a person types it: `none` for no default, list
    items split by commas, and the three limits on one line."""
    default = q.default
    if default is None:
        return "none"
    if isinstance(default, list):
        return ", ".join(str(v) for v in default)
    if q.kind == "limits":
        assert isinstance(default, dict)
        keys = ("max_nodes", "max_job_minutes", "max_node_hours")
        return " ".join(str(default[k]) for k in keys)
    return str(default)


def render_site(site: SiteProfile, facts: Facts) -> str:
    """Return `site` as YAML that `load_site` reads back to `site`, without the
    fields that hold their default, each top-level field after a comment that says
    what it holds and, for `scheduler` and `mounts`, what the probe of `facts`
    found."""
    doc = site.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    lines = _comment(
        [
            (
                f"Written by prism site init from a read-only probe of {facts.host} "
                f"as {facts.user}."
            ),
            "docs/site-profiles.md describes every field.",
        ]
    )
    comments = {**_COMMENTS, "scheduler": _scheduler_comment(facts)}
    comments["mounts"] = _mounts_comment(site, facts)
    for key, value in doc.items():
        lines += _comment(comments.get(key, []))
        lines.append(yaml.safe_dump({key: value}, sort_keys=False).rstrip("\n"))
    return "\n".join(lines) + "\n"


def _comment(texts: list[str]) -> list[str]:
    # A comment ends at any YAML line break, which is also \r, \x85, \u2028, or
    # \u2029 (YAML 1.1, section 5.4), and splitlines splits at each of them. YAML
    # allows only printable characters in a stream, comments included (YAML 1.1,
    # section 5.1), so each character that isprintable rejects, such as ESC or a lone
    # surrogate, becomes its unicode_escape form.
    return [
        "# "
        + "".join(
            c if c.isprintable() else c.encode("unicode_escape").decode() for c in line
        )
        for text in texts
        for line in text.splitlines()
    ]


_COMMENTS: dict[str, list[str]] = {
    "launch": [
        "How the ranks of a job start. {ranks}, {nodes}, {ranks_per_node}, {bin},",
        "and {prism} are template keys.",
    ],
    "env": ["Variables every launch.sh exports. PRISM_PORT is rank 0's TCP port."],
    "cache_drop": ["The argv one rank of each node runs before a cold phase."],
    "install": [
        "How a job finds PRISM, and the platforms prism remote deploy bundles."
    ],
    "access": [
        "How prism remote reaches the login node, and the shared directory it",
        "writes under.",
    ],
    "limits": [
        "plan expand refuses a job over max_nodes. max_job_minutes is each job's time",
        "limit, and kill_grace_s, 30 by default, is how long the scheduler lets a run",
        "go on past it before SIGKILL. remote submit accepts a --max-node-hours of at",
        "most max_node_hours, and refuses a campaign whose node-hour bound passes it.",
    ],
}


def _scheduler_comment(facts: Facts) -> list[str]:
    sched = facts.scheduler
    if sched.kind == "none":
        return [
            f"sinfo failed on {facts.host} ({sched.sinfo_stderr or 'no stderr'}),",
            "so the local scheduler runs each job on that host.",
        ]
    version = f", Slurm {sched.version}" if sched.version else ""
    found = [f"sinfo answered on {facts.host}{version}."]
    for p in sched.partitions:
        found.append(f"  partition {p.name}: {p.nodes} nodes, gres {p.gres or 'none'}")
    accounts = dict.fromkeys(a.account for a in sched.associations)
    found.append(f"  accounts: {', '.join(accounts) or 'none found'}")
    return found


def _mounts_comment(site: SiteProfile, facts: Facts) -> list[str]:
    found = ["Each key is a plan target name and each value its path. The probe found:"]
    for spec in (site.mount(name) for name in site.mounts):
        assert spec is not None
        m = mount_of(facts.mounts, spec.path)
        fact = "no mount" if m is None else f"{m.fstype} from {m.source}"
        shared = m is not None and m.shared_fs
        found.append(f"  {spec.path}: {fact}{', shared' if shared else ''}")
    return found
