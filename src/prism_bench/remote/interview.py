# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The site interview. `questions` says what to ask about reaching a login node and
running jobs there, and `draft_site` turns the probe's `Facts` and the stored answers
into a slurm `SiteProfile`. Both are pure, and `ROWS` lists every question id.
`interview` runs one round of `prism remote site` around them, with the answers file,
the facts cache, and the login node."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shlex
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
)

from prism_bench.errors import (
    EnvUnsupportedError,
    ErrorKind,
    UsageError,
    dotted_loc,
    load_json,
    validation_details,
)
from prism_bench.plan.model import JobSpec
from prism_bench.remote.exec import Access, read_script, run_step
from prism_bench.remote.facts import (
    Association,
    Facts,
    Partition,
    PythonEnv,
    mount_of,
    probe,
    workdir_warning,
)
from prism_bench.sites.profile import (
    CommandAccess,
    Limits,
    LocalAccess,
    SiteProfile,
    SshAccess,
    parse_site,
    sbatch_words,
)
from prism_bench.sites.render import render_job

Kind = Literal["choice", "multi", "text", "int", "bool", "lines", "limits"]


class Row(NamedTuple):
    """One question id: its answer kind, its prompt, and the `why`, `default`, and
    `required` it is asked with unless the facts decide them."""

    kind: Kind
    prompt: str
    why: str = ""
    default: JsonValue = None
    required: bool = False


_CONTROL_PATH = "ControlPath=~/.ssh/cm-%C"
_RANKS_PER_NODE = 8
# The GPU count of one `sinfo %G` gres entry, such as 4 in `gpu:a100:4(S:0-1)`.
_GPU_GRES = re.compile(r"(?:^|,)gpu(?::[^:,(]+)?:(\d+)")
# The launch command of the shipped sites/slurm.yaml.
_SLURM_COMMAND = "srun --ntasks={ranks} --ntasks-per-node={ranks_per_node} {prism}"

# Every question id in the order questions are asked: access rows first, then the
# rows that need facts. The last four are set-only: never asked, applied when set.
ROWS: dict[str, Row] = {
    "access_via": Row(
        "choice",
        "How does PRISM reach the login node?",
        "PRISM runs each remote step through this route with no tty and never "
        "handles a password",
        "ssh",
    ),
    "ssh_host": Row(
        "text",
        "Which host or ssh config alias is the login node?",
        "a Host alias from your ssh config may already carry the user, port, key, "
        "and jump host",
        required=True,
    ),
    "ssh_user": Row(
        "text",
        "Which user does ssh log in as?",
        "null uses the ssh config's User, else your local user name",
    ),
    "ssh_port": Row(
        "int",
        "Which port does the login node's sshd listen on?",
        "null uses the ssh config's Port, else 22",
    ),
    "ssh_jump": Row(
        "text",
        "Which jump host does ssh go through?",
        "-o options reach only the last hop, so the jump host needs its own Host "
        "block in ~/.ssh/config, or in ssh_config when set, with BatchMode yes, "
        "ControlMaster auto, ControlPath ~/.ssh/cm-%C, and ControlPersist",
    ),
    "ssh_config": Row(
        "text",
        "Which ssh config file should ssh read?",
        "ssh then reads only this file",
    ),
    "ssh_2fa": Row(
        "bool",
        "Does the login node ask for a second factor?",
        f"true adds {_CONTROL_PATH}, so steps reuse an ssh master you open once in "
        "your own terminal",
        False,
    ),
    "access_command": Row(
        "text",
        "Which command runs a shell on the login node?",
        "it must run its trailing arguments on the login node with stdin attached "
        "and no tty, such as kubectl exec -i -n slurm login-0 --",
        required=True,
    ),
    "login_setup": Row("lines", "Which sh lines make sinfo work on the login node?"),
    "workdir": Row("text", "Under which cluster directory may PRISM write?"),
    "partition": Row("choice", "Which partition do jobs run in?"),
    "account": Row("choice", "Which account do jobs charge?"),
    "qos": Row("choice", "Which QOS do jobs request?"),
    "ranks_per_node": Row(
        "int", "How many ranks run on each node?", default=_RANKS_PER_NODE
    ),
    "sbatch_extra": Row(
        "lines",
        "Which extra sbatch options does every job need?",
        "some sites reject a job without --constraint, such as -C cpu or -C gpu, "
        "and an explicit --account goes here when the probe found no association",
        [],
    ),
    "targets": Row("multi", "Which mounts do plans test?"),
    "target_confirm_shared": Row(
        "bool", "Do all compute nodes see every chosen target?", required=True
    ),
    "python": Row(
        "text", "Which Python 3.10+ runs PRISM on the login node?", required=True
    ),
    "platforms": Row("multi", "Which platform tags does the bundle carry?"),
    "rdzv_port": Row(
        "int",
        "Which TCP port does rank 0 listen on?",
        "ranks on other nodes connect to rank 0 on this TCP port, so it must be "
        "free and open between compute nodes; checkpoint.dcp_save and "
        "checkpoint.dcp_load also need TCP open between compute nodes on "
        "ephemeral ports",
        29555,
    ),
    "limits": Row("limits", "What may one job and one campaign use?"),
    "cache_drop": Row(
        "bool",
        "May jobs drop the page cache with sudo -n?",
        "cold-cache scenarios need a passwordless-sudo drop hook on compute nodes",
        False,
    ),
    "install_setup": Row(
        "lines", "Which bash lines run in every job before srun?", default=[]
    ),
    "launch_command": Row(
        "text", "Which command template starts the ranks?", default=_SLURM_COMMAND
    ),
    "rank_python": Row("text", "Which Python do ranks run on compute nodes?"),
    "ssh_options": Row("lines", "Which extra ssh -o options apply?", default=[]),
}

# The rest of the shipped sites/slurm.yaml, without its `--time`, which `limits`
# renders.
_SLURM_SBATCH = ["--exclusive"]
_SLURM_CACHE_DROP = [
    "sh",
    "-c",
    "sync && echo 3 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null",
]
_LIMITS = {"max_nodes": 4, "max_job_minutes": 60, "max_node_hours": 16}
# python-build-standalone `install_only` builds target glibc 2.17.
_MIN_GLIBC = (2, 17)


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Choice(_Model):
    """One value a `choice` or `multi` question offers, with a short label."""

    value: JsonValue
    label: str


class Question(_Model):
    """One open question. `why` quotes the fact that makes it necessary, `default`
    is the answer PRISM would use, and `required` means there is no usable
    default. A `lines` answer is a JSON array of one-line strings."""

    id: str
    prompt: str
    why: str
    kind: Kind
    required: bool
    choices: list[Choice]
    default: JsonValue


class SiteDraft(_Model):
    """The interview state: the open `questions` until every one has an answer,
    then `complete` with the drafted `site`. `written` is the path the site was
    written to, which only `remote site` sets. `warnings` starts with the facts'
    warnings."""

    complete: bool
    questions: list[Question]
    site: SiteProfile | None
    written: str | None
    warnings: list[str]


class Answers(_Model):
    """The `prism.answers/v1` document: one JSON answer per question id."""

    schema_: Literal["prism.answers/v1"] = Field(
        default="prism.answers/v1", alias="schema"
    )
    answers: dict[str, JsonValue] = {}


def questions(facts: Facts | None, answers: Mapping[str, JsonValue]) -> list[Question]:
    """Return the questions still open for a login node with `facts`, or only the
    access questions when it has not been probed (`facts` None).

    A question is open when its row applies, its emit rule holds, and `answers` has
    no value for it. `ssh_*` rows apply under `access_via` ssh, `access_command`
    under command, and every other row always. Emit rules read the stored answer of
    an applying row, else its default."""
    return _walk(facts, answers).questions


def draft_site(facts: Facts | None, answers: Mapping[str, JsonValue]) -> SiteDraft:
    """Return the draft for `facts` and `answers`: incomplete with the open
    questions, or complete with a slurm `SiteProfile` once none is open.

    The site starts from the shipped slurm launch values. A stored answer for a row
    that does not apply, such as `ssh_host` under `access_via` command, is ignored.
    Raises `UsageError` kind `validation` (exit 2) at `answers.sbatch_extra` for a
    `-M` or `--clusters` entry, at `answers.access_command` when it does not split,
    and as `parse_site` does when the drafted site is invalid."""
    walk = _walk(facts, answers)
    if facts is None or walk.questions:
        return SiteDraft(
            complete=False,
            questions=walk.questions,
            site=None,
            written=None,
            warnings=walk.warnings,
        )
    v = walk.values
    for entry in v["sbatch_extra"]:
        if entry.startswith(("-M", "--clusters")):
            msg = "names another cluster; prism remote submits to the login node's own"
            raise _answer_error("sbatch_extra", f"{entry!r} {msg}")
    site = parse_site(_site_doc(facts.scheduler.cluster or facts.host, v))
    return SiteDraft(
        complete=True, questions=[], site=site, written=None, warnings=walk.warnings
    )


def _site_doc(name: str, v: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `prism.site/v1` document named `name` that the walked values `v`
    give."""
    qos = [f"--qos={v['qos']}"] if v["qos"] else []
    env = {"PRISM_PORT": str(v["rdzv_port"])}
    if v["rank_python"]:
        env["PRISM_PYTHON"] = v["rank_python"]
    return {
        "schema": "prism.site/v1",
        "name": name,
        "scheduler": "slurm",
        "mounts": {
            "scratch" if i == 0 else f"scratch{i + 1}": target
            for i, target in enumerate(v["targets"])
        },
        "launch": {
            "command": v["launch_command"],
            "ranks_per_node": v["ranks_per_node"],
            "sbatch": [*_SLURM_SBATCH, *qos, *v["sbatch_extra"]],
            "partition": v["partition"],
            "account": v["account"],
        },
        "env": env,
        "cache_drop": _SLURM_CACHE_DROP if v["cache_drop"] else None,
        "install": {
            "setup": v["install_setup"],
            "python": v["python"],
            "platforms": v["platforms"],
        },
        "access": _access_doc(v),
        "limits": v["limits"],
    }


def _access_doc(v: Mapping[str, Any]) -> dict[str, Any]:
    """Return the `access` block that the walked values `v` give."""
    access: dict[str, Any] = {
        "via": v["access_via"],
        "setup": v["login_setup"],
        "workdir": v["workdir"],
    }
    if v["access_via"] == "ssh":
        access |= {
            "host": v["ssh_host"],
            "user": v["ssh_user"],
            "port": v["ssh_port"],
            "jump": v["ssh_jump"],
            "config": v["ssh_config"],
            "options": v["ssh_options"] + ([_CONTROL_PATH] if v["ssh_2fa"] else []),
        }
    elif v["access_via"] == "command":
        try:
            access["exec"] = shlex.split(v["access_command"])
        except ValueError as err:
            raise _answer_error("access_command", f"cannot split: {err}") from None
    return access


_ACCESS_MODELS: dict[str, type[Access]] = {
    "ssh": SshAccess,
    "local": LocalAccess,
    "command": CommandAccess,
}


def _access_of(answers: Mapping[str, JsonValue]) -> Access | None:
    """Return the access model that `answers` give, without a `workdir`, once the
    required access question of the chosen `access_via` is answered, else None.

    Raises `UsageError` kind `validation` (exit 2) at `answers.access_command` when
    it does not split, and at `access.<field>` when the access model rejects a
    value, as `parse_site` does."""
    walk = _walk(None, answers)
    if any(q.required for q in walk.questions):
        return None
    values = {**walk.values, "login_setup": answers.get("login_setup", [])}
    doc = _access_doc({**values, "workdir": None})
    try:
        return _ACCESS_MODELS[doc["via"]].model_validate(doc)
    except ValidationError as err:
        details = validation_details(err, loc=lambda p: dotted_loc(("access", *p)))
        raise UsageError(
            ErrorKind.VALIDATION, "the access answers are invalid", details=details
        ) from None


def _access_sha256(access: Access) -> str:
    """Return the digest that `facts.json` keys its facts by: the sha256 of the
    compact, key-sorted JSON of `access` without `workdir` and `timeout_s`, the two
    fields that do not change what the probe sees."""
    doc = access.model_dump(mode="json", exclude={"workdir", "timeout_s"})
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def interview(
    answers_path: Path,
    out: Path,
    sets: Sequence[tuple[str, str]],
    reprobe: bool = False,
) -> SiteDraft:
    """Run one round of `prism remote site`: store each `(id, text)` of `sets`, probe
    the login node once the access answers allow it, and return the draft, with
    `written` set once the site file is written to `out`.

    `text` is raw for a `text` or `choice` question and JSON for the other kinds, and
    an empty `text` stores the question's default. A missing answers file counts as
    empty. Every valid value is written to `answers_path` (tmp then `os.replace`)
    before anything else runs. The facts are cached in `facts.json` beside it under
    `access_sha256`, and probed again when that file is missing, holds another
    digest, or `reprobe` is set. A complete draft must pass `sbatch --test-only` on
    the login node before `out` is written.

    Raises `UsageError` kind `validation` (exit 2) at `answers.<id>` for an unknown
    id, a value that fails its kind, an empty value for a question with no default,
    or a draft that `sbatch --test-only` rejects (at `answers.sbatch_extra`), at
    `access.<field>` for an access answer the access model rejects, and as
    `draft_site` raises; kind `usage` when a file cannot be read or written.
    Raises `EnvUnsupportedError` kind `missing_dependency` (exit 3) at
    `access.setup` when `login_setup` is answered and sinfo still fails, and what
    `probe` raises."""
    facts_path = answers_path.parent / "facts.json"
    answers = _store_answers(answers_path, sets, facts_path)
    access = _access_of(answers)
    facts = None
    if access is not None:
        facts = _login_facts(access, facts_path, reprobe)
        if facts.scheduler.kind == "none" and "login_setup" in answers:
            msg = "sinfo still fails after access.setup; prism remote needs Slurm"
            raise EnvUnsupportedError(
                ErrorKind.MISSING_DEPENDENCY,
                msg,
                details=[{"loc": "access.setup", "msg": msg}],
            )
    draft = draft_site(facts, answers)
    if draft.site is None or access is None:
        return draft
    _testonly(draft.site, access)
    site = draft.site.model_dump(mode="json", by_alias=True)
    _replace(out, yaml.safe_dump(site, sort_keys=False))
    # A non-UTF-8 path byte would be a lone surrogate, which JSON cannot encode.
    written = os.fsencode(os.path.abspath(out)).decode(errors="replace")
    return draft.model_copy(update={"written": written})


def _store_answers(
    path: Path, sets: Sequence[tuple[str, str]], facts_path: Path
) -> dict[str, JsonValue]:
    """Store every valid answer of `sets`, then raise the invalid ones together."""
    answers = _load_answers(path)
    errors: list[Mapping[str, Any]] = []
    for id_, text in sets:
        try:
            answers[id_] = _answer(id_, text, answers, facts_path)
        except UsageError as err:
            errors += err.details
    if len(errors) < len(sets):
        doc = Answers(answers=answers).model_dump_json(by_alias=True, indent=2)
        _replace(path, doc + "\n")
    if errors:
        msg = f"--set has {len(errors)} invalid answer" + "s" * (len(errors) > 1)
        raise UsageError(ErrorKind.VALIDATION, msg, details=errors)
    return answers


def _login_facts(access: Access, facts_path: Path, reprobe: bool) -> Facts:
    """Return the facts cached for `access`, probing and caching them on a miss."""
    digest = _access_sha256(access)
    facts = None if reprobe else _cached_facts(facts_path, digest)
    if facts is None:
        facts = probe(access, None)
        cache = facts.model_dump(mode="json", by_alias=True)
        cache["access_sha256"] = digest
        _replace(facts_path, json.dumps(cache) + "\n")
    return facts


class _Walk:
    """One pass over `ROWS` in order. `values` holds each applying row's stored
    answer, else its default, `fields` its `why`, `default`, and `required`, and
    `questions` the open ones."""

    def __init__(self, answers: Mapping[str, JsonValue], warnings: list[str]) -> None:
        self.answers = answers
        self.values: dict[str, Any] = {}
        self.fields: dict[str, dict[str, Any]] = {}
        self.questions: list[Question] = []
        self.warnings = warnings

    def ask(self, id_: str, emit: bool = True, **given: Any) -> Any:
        """Record and return the answer for `id_`, else its default, and open its
        question when `emit` holds and it has no answer. `given` replaces the row's
        `why`, `default`, or `required`, and gives `choices` as (value, label)."""
        row = ROWS[id_]
        choices = [Choice(value=v, label=l) for v, l in given.pop("choices", [])]
        fields: dict[str, Any] = {
            "why": row.why,
            "default": row.default,
            "required": row.required,
            **given,
        }
        if emit and id_ not in self.answers:
            self.questions.append(
                Question(
                    id=id_, prompt=row.prompt, kind=row.kind, choices=choices, **fields
                )
            )
        self.fields[id_] = fields
        self.values[id_] = self.answers.get(id_, fields["default"])
        return self.values[id_]


def _walk(facts: Facts | None, answers: Mapping[str, JsonValue]) -> _Walk:
    walk = _Walk(answers, [] if facts is None else list(facts.warnings))
    via = walk.ask(
        "access_via",
        choices=[
            ("ssh", "ssh to the login node"),
            ("local", "this machine is the login node"),
            ("command", "a command such as kubectl exec -i"),
        ],
    )
    if via == "ssh":
        for id_ in ("ssh_host", "ssh_user", "ssh_port", "ssh_jump", "ssh_config"):
            walk.ask(id_)
        walk.ask("ssh_2fa")
        walk.ask("ssh_options", emit=False)
    elif via == "command":
        walk.ask("access_command")
    if facts is None:
        return walk
    for id_, rule in _SITE_ROWS.items():
        emit, given = rule(facts, walk.values)
        walk.ask(id_, emit, **given)
    walk.warnings += _site_warnings(facts, walk.values)
    return walk


class _Ask(NamedTuple):
    """How a row that reads the facts is asked: `emit` opens it, and `given`
    replaces its `why`, `default`, or `required` and gives its `choices`."""

    emit: bool
    given: dict[str, Any]


def _asked(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    return _Ask(True, {})


def _set_only(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    return _Ask(False, {})


def _login_setup(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    """Open when sinfo failed, saying why and how a setup line can fix it under
    dash, whose `.` of a missing file exits the whole shell, so it suggests no
    profile."""
    stderr = facts.scheduler.sinfo_stderr
    why = (
        f"sinfo failed on {facts.host} with "
        + (f'"{stderr}"' if stderr else "no stderr")
        + ". Setup runs under the login node's /bin/sh, which may be dash, where "
        "bash functions such as module do not exist. If sbatch is installed, add "
        "export PATH=<dir holding sbatch>:$PATH"
    )
    found = [t for t in ("qsub", "flux", "bsub") if getattr(facts.tools, t)]
    if found:
        why += (
            f"; this host has {found[0]}, so it may run PBS, Flux, or LSF; prism "
            "remote supports Slurm only"
        )
    return _Ask(facts.scheduler.kind == "none", {"default": [], "why": why})


def _workdir(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    """Default under `$SCRATCH` when it is on a writable shared mount, else under the
    largest writable shared mount, else none."""
    scratch = facts.env_dirs.get("SCRATCH")
    mount = None if scratch is None else mount_of(facts.mounts, scratch)
    if scratch and mount and mount.writable and mount.shared_fs:
        return _Ask(
            True,
            {
                "default": f"{scratch.rstrip('/')}/prism",
                "why": f"SCRATCH is {scratch}, on {mount.fstype}",
            },
        )
    shared = [m for m in facts.mounts if m.writable and m.shared_fs]
    if shared:
        big = max(shared, key=lambda m: m.size_bytes)
        return _Ask(
            True,
            {
                "default": f"{big.target.rstrip('/')}/{facts.user}/prism",
                "why": f"{big.target} is the largest writable shared mount, on "
                f"{big.fstype}",
            },
        )
    return _Ask(
        True,
        {
            "default": None,
            "required": True,
            "why": "the probe found no writable shared mount, and compute nodes must "
            "see the workdir",
        },
    )


def _partition(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    parts = [p for p in facts.scheduler.partitions if p.available]
    default = next(
        (p.name for p in parts if p.default),
        parts[0].name if len(parts) == 1 else None,
    )
    return _Ask(
        len(parts) > 1,
        {
            "default": default,
            "why": f"sinfo lists {len(parts)} partitions you can submit to",
            "choices": [
                (p.name, f"{p.nodes} nodes, gres {p.gres or 'none'}") for p in parts
            ],
        },
    )


def _account(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    assocs = _assocs(facts, v)
    accounts = list(dict.fromkeys(a.account for a in assocs))
    default = next(
        (a.account for a in assocs if a.default),
        accounts[0] if len(accounts) == 1 else None,
    )
    return _Ask(
        len(accounts) > 1,
        {
            "default": default,
            "why": f"sacctmgr lists {len(accounts)} accounts for {facts.user}",
            "choices": [(a, a) for a in accounts],
        },
    )


def _qos(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    """Offer the QOS of the account's association, the partition's own first."""
    own = [a for a in _assocs(facts, v) if a.account == v["account"]]
    assoc = next((a for a in own if a.partition), own[0] if own else None)
    qos = [] if assoc is None else assoc.qos
    return _Ask(
        len(qos) > 1,
        {
            "default": qos[0] if len(qos) == 1 else assoc and assoc.default_qos,
            "why": f"account {v['account']} may use QOS {', '.join(qos)}",
            "choices": [(q, q) for q in qos],
        },
    )


def _ranks_per_node(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    chosen = _chosen(facts, v)
    gpus = set(_GPU_GRES.findall(chosen.gres)) if chosen else set()
    return _Ask(
        True,
        {
            "default": int(gpus.pop()) if len(gpus) == 1 else _RANKS_PER_NODE,
            "why": "the probe found no partition"
            if chosen is None
            else f"partition {chosen.name} lists gres {chosen.gres or 'none'}",
        },
    )


def _targets(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    writable = sorted(
        (m for m in facts.mounts if m.writable),
        key=lambda m: m.size_bytes,
        reverse=True,
    )
    shared = [m.target for m in writable if m.shared_fs]
    return _Ask(
        True,
        {
            "default": shared or None,
            "required": not shared,
            "why": f"the writable shared mounts, largest first, are {', '.join(shared)}"
            if shared
            else "the probe found no writable shared mount",
            "choices": [
                (m.target, m.fstype + ", shared" * m.shared_fs) for m in writable
            ],
        },
    )


def _target_confirm_shared(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    local = [
        f"{target} is on {mount.fstype if mount else 'no mount'}, not a shared "
        "filesystem"
        for target in v["targets"] or []
        if (mount := mount_of(facts.mounts, target)) is None or not mount.shared_fs
    ]
    why = "; ".join(local) + ", and a multi-node job needs a target every node sees"
    return _Ask(bool(local), {"why": why})


def _python(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    """Open unless the probe found exactly one. Among several, the default prefers
    one on the login shell's PATH over a conda env, then torch, then the newest
    version."""
    pythons = facts.pythons
    if not pythons:
        return _Ask(True, {"default": None, "why": _python_why(facts)})
    pick = max(
        pythons,
        key=lambda p: (
            p.source == "path",
            p.torch,
            tuple(int(n) for n in p.version.split(".")),
        ),
    )
    return _Ask(
        len(pythons) != 1,
        {
            "default": pick.path,
            "required": False,
            "why": f"the probe found {len(pythons)} Pythons 3.10 or newer on "
            f"{facts.host}, and every job runs the one you pick",
            "choices": [
                (
                    p.path,
                    f"{p.version}, {'on PATH' if p.source == 'path' else 'conda env'}, "
                    + ("torch" if p.torch else "no torch"),
                )
                for p in pythons
            ],
        },
    )


def _python_why(facts: Facts) -> str:
    """Say why no Python qualifies, naming the python-build-standalone route only
    where its glibc 2.17 builds run."""
    why = f"no Python 3.10 or newer on {facts.host}; "
    libc = facts.libc
    version = tuple(int(n) for n in (libc.version or "0").split(".") if n.isdigit())
    if libc.family == "glibc" and libc.version and version < _MIN_GLIBC:
        return (
            why
            + f"glibc {libc.version} is older than 2.17, which prism does not support"
        )
    if libc.family == "glibc":
        return why + (
            "the prism-cluster skill installs a python-build-standalone build "
            "under the workdir, or set the path of one you have"
        )
    return why + "set the path of one you have"


def _platforms(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    """Default to the tag of the probed Python at `python` plus one twin per other
    arch in the chosen partition."""
    twins = _arch_twins(facts, v)
    if twins is None:
        return _Ask(
            True,
            {
                "default": None,
                "required": True,
                "why": "the probe lists no Python at install.python; give its tag as "
                "cp<XY>-<arch>-<glibc|musl>",
            },
        )
    env, partition, archs = twins
    cp, _, libc = env.tag.split("-")
    why = f"{v['python']} has tag {env.tag}" + "".join(
        f", and partition {partition} has {arch} nodes" for arch in archs
    )
    tags = [env.tag, *(f"{cp}-{arch}-{libc}" for arch in archs)]
    return _Ask(True, {"default": tags, "why": why})


def _limits(facts: Facts, v: Mapping[str, Any]) -> _Ask:
    chosen = _chosen(facts, v)
    cap = None if chosen is None else chosen.time_limit_min
    why = (
        "plan expand refuses a job over max_nodes, max_job_minutes becomes --time, "
        "and remote submit refuses a campaign whose node-hour bound passes "
        "max_node_hours; the bound counts kill_grace_s per run, the seconds a run "
        "may go on past max_job_minutes before SIGKILL; set kill_grace_s to "
        "KillWait plus 60 times OverTimeLimit from scontrol show config on Slurm, "
        "while local fixes it at 30, the default"
    )
    if cap is not None:
        why += f"; partition {v['partition']} allows {cap} minutes"
    default = {**_LIMITS, "max_job_minutes": min(60, cap or 60)}
    return _Ask(True, {"default": default, "why": why})


# The rows walked once facts exist, in `ROWS` order, each with the rule that says how it
# is asked given the facts and the values walked so far.
_SITE_ROWS: dict[str, Callable[[Facts, Mapping[str, Any]], _Ask]] = {
    "login_setup": _login_setup,
    "workdir": _workdir,
    "partition": _partition,
    "account": _account,
    "qos": _qos,
    "ranks_per_node": _ranks_per_node,
    "sbatch_extra": _asked,
    "targets": _targets,
    "target_confirm_shared": _target_confirm_shared,
    "python": _python,
    "platforms": _platforms,
    "rdzv_port": _asked,
    "limits": _limits,
    "cache_drop": _asked,
    "install_setup": _set_only,
    "launch_command": _set_only,
    "rank_python": _set_only,
}


def _chosen(facts: Facts, v: Mapping[str, Any]) -> Partition | None:
    return next(
        (p for p in facts.scheduler.partitions if p.name == v["partition"]), None
    )


def _assocs(facts: Facts, v: Mapping[str, Any]) -> list[Association]:
    """Return the associations that hold in the chosen partition."""
    return [
        a for a in facts.scheduler.associations if a.partition in (None, v["partition"])
    ]


def _arch_twins(
    facts: Facts, v: Mapping[str, Any]
) -> tuple[PythonEnv, str, list[str]] | None:
    """Return the probed Python at `python`, else None, with the chosen partition's
    name and its archs the login node lacks."""
    env = next((p for p in facts.pythons if p.path == v["python"]), None)
    if env is None:
        return None
    chosen = _chosen(facts, v)
    if chosen is None:
        return env, "", []
    return env, chosen.name, [a for a in chosen.arch if a != facts.arch]


def _site_warnings(facts: Facts, v: Mapping[str, Any]) -> list[str]:
    """Return the warnings the walked values add to the facts' own: a workdir that
    compute nodes may not see, then one per compute-node arch the login node lacks."""
    warning = workdir_warning(facts.mounts, v["workdir"]) if v["workdir"] else None
    warnings = [warning] if warning else []
    twins = _arch_twins(facts, v)
    if twins is None:
        return warnings
    env, partition, archs = twins
    cp = env.tag.split("-")[0]
    return warnings + [
        f"compute nodes in {partition} are {arch} and the login node is "
        f"{facts.arch}; set rank_python to a {arch} Python {cp[2]}.{cp[3:]} "
        "unless install.python runs on both"
        for arch in archs
    ]


def _load_answers(path: Path) -> dict[str, JsonValue]:
    """Return the answers stored at `path`, none when it does not exist, each
    checked as `_check` does."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError as err:
        raise UsageError(
            ErrorKind.USAGE, f"cannot read {path}: {err.strerror}"
        ) from None
    try:
        answers = Answers.model_validate_json(data).answers
    except ValidationError as err:
        raise UsageError(
            ErrorKind.VALIDATION,
            f"{path} is not prism.answers/v1",
            details=validation_details(err),
        ) from None
    for id_, value in answers.items():
        _check(id_, value)
    return answers


def _answer(
    id_: str, text: str, answers: Mapping[str, JsonValue], facts_path: Path
) -> JsonValue:
    """Return the value that `--set id_=text` stores. An empty `text` gives the
    default the question would be asked with, on the cached facts when they match
    the access `answers` give, else the row's default. That default is
    kind-checked too, so a null that only the probe replaces is refused."""
    row = _row(id_)
    try:
        text.encode()
    except UnicodeEncodeError:
        # A non-UTF-8 argv byte arrives as a lone surrogate, which JSON cannot encode.
        raise _answer_error(id_, "must be UTF-8 text") from None
    if not text:
        access = _access_of(answers)
        facts = (
            None
            if access is None
            else _cached_facts(facts_path, _access_sha256(access))
        )
        asked = {"default": row.default, "required": row.required}
        fields = _walk(facts, answers).fields.get(id_, asked)
        default: JsonValue = fields["default"]
        if fields["required"] and default is None:
            raise _answer_error(id_, "has no default, so it needs a value")
        try:
            _check(id_, default)
        except UsageError:
            msg = "has no default until the probe, so it needs a value"
            raise _answer_error(id_, msg) from None
        return default
    value: JsonValue = text
    if row.kind not in ("text", "choice"):
        try:
            value = load_json(text)
        except ValueError:
            raise _answer_error(id_, f"{text!r} is not JSON") from None
    _check(id_, value)
    return value


def _row(id_: str) -> Row:
    if id_ not in ROWS:
        raise _answer_error(id_, "is not a question id")
    return ROWS[id_]


def _one_line(line: str) -> str:
    if "\n" in line:
        raise ValueError("each entry is one line")
    return line


_KINDS: dict[Kind, TypeAdapter[Any]] = {
    "choice": TypeAdapter(str | None),
    "text": TypeAdapter(str | None),
    "int": TypeAdapter(int),
    "bool": TypeAdapter(bool),
    "multi": TypeAdapter(list[str]),
    "lines": TypeAdapter(list[Annotated[str, AfterValidator(_one_line)]]),
    "limits": TypeAdapter(Limits),
}


def _check(id_: str, value: JsonValue) -> None:
    """Raise the `answers.<id_>` error for a `value` its row's kind rejects. Text
    and choice answers may be null, the default of most of them, and an int answer
    only where null is the row's default, as for `ssh_port`."""
    row = _row(id_)
    if id_ == "access_via" and (
        not isinstance(value, str) or value not in _ACCESS_MODELS
    ):
        raise _answer_error(id_, f"must be one of {', '.join(_ACCESS_MODELS)}")
    if row.kind == "int" and value is None and row.default is None:
        return
    try:
        _KINDS[row.kind].validate_python(value, strict=True)
    except ValidationError as err:
        first = validation_details(err)[0]
        loc, msg = first["loc"], first["msg"].removeprefix("Value error, ")
        raise _answer_error(id_, f"{loc}: {msg}" if loc else msg) from None


def _cached_facts(path: Path, digest: str) -> Facts | None:
    """Return the facts cached at `path` under `digest`, or None when the file is
    missing, unreadable, holds another digest, or is not a facts document, so any
    of those probes again."""
    try:
        doc = load_json(path.read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.pop("access_sha256", None) != digest:
        return None
    try:
        return Facts.model_validate(doc)
    except ValidationError:
        return None


def _testonly(site: SiteProfile, access: Access) -> None:
    """Run `sbatch --test-only` through `access` with the `#SBATCH` options that
    `render_job` writes for a 1-node `selftest.sleep` job on `site`, each line split
    into the words sbatch reads from it, and raise the `answers.sbatch_extra` error
    when slurmctld rejects them."""
    job = JobSpec(
        job_id="testonly",
        scenario="selftest.sleep",
        params={},
        target="/",
        ranks=site.launch.ranks_per_node or 1,
        repeat_index=0,
    )
    # Only a launch.sbatch entry that names {job_file} reads the directory.
    script = render_job(site, job, "/")
    options = []
    for line in script.splitlines():
        if line.startswith("#SBATCH "):
            words = sbatch_words(line.removeprefix("#SBATCH "))
            # parse_site and render_job refuse an entry with an unmatched quote.
            assert words is not None
            options += words
    step = run_step(
        access, "testonly", read_script("testonly.sh"), options, access.timeout_s
    )
    status, line, *_ = [*step.lines, "", ""]
    if status != "0":
        msg = f"sbatch --test-only rejected the drafted site: {line}"
        raise _answer_error("sbatch_extra", msg)


def _replace(path: Path, text: str) -> None:
    """Write `text` to `path` through `.<name>.<random>.tmp` beside it and
    `os.replace`, creating the parent directory, so a reader sees the old file or
    the new one."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError as err:
        tmp.unlink(missing_ok=True)
        raise UsageError(
            ErrorKind.USAGE, f"cannot write {path}: {err.strerror}"
        ) from None


def _answer_error(id_: str, msg: str) -> UsageError:
    return UsageError(
        ErrorKind.VALIDATION,
        f"answer {id_} is invalid",
        details=[{"loc": f"answers.{id_}", "msg": msg}],
    )
