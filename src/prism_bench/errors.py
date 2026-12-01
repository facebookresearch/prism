# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""The error taxonomy: `ErrorKind` names every failure PRISM reports and fixes its
process exit code, and `PrismError` carries a kind to the CLI and the record.
`Terminated` carries a SIGTERM to the CLI. `error_notes` gives the notes, such as a
failed close, that an error and the errors it was raised from carry, and `strongest`
picks the error that leads several by the one precedence rule.
`load_yaml`, `validation_details`, and `model_error` map YAML and pydantic failures
onto it, and `not_utf8` and `require_utf8` an input that no UTF-8 record can hold.
`load_json` and `load_model` read JSON and refuse a key named twice or nesting too
deep."""

from __future__ import annotations

import errno
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

if TYPE_CHECKING:
    from pydantic import BaseModel, ValidationError
    from yaml import SafeLoader

    from prism_bench.record import Capability, ErrorInfo


class ErrorKind(str, Enum):
    """Every failure kind PRISM reports. The value is the `kind` string of a JSON
    error document and of a record's `error` block."""

    USAGE = "usage"
    VALIDATION = "validation"
    UNKNOWN_SCENARIO = "unknown_scenario"
    CONTEXT_CONFLICT = "context_conflict"
    MISSING_DEPENDENCY = "missing_dependency"
    DIRECT_IO_UNSUPPORTED = "direct_io_unsupported"
    CACHE_NOT_COLD = "cache_not_cold"
    CACHE_NOT_WARM = "cache_not_warm"
    IO_ERROR = "io_error"
    VERIFY_MISMATCH = "verify_mismatch"
    RANK_LOST = "rank_lost"
    SCENARIO_ERROR = "scenario_error"
    VERDICT_FAIL = "verdict_fail"
    VERDICT_INCONCLUSIVE = "verdict_inconclusive"
    SELFCHECK_OUT_OF_BAND = "selfcheck_out_of_band"
    SELFCHECK_INCONCLUSIVE = "selfcheck_inconclusive"
    INTERNAL = "internal"

    @property
    def exit_code(self) -> int:
        """The process exit code: 2 usage, 3 environment unsupported, 4 scenario
        failed, 5 verdict or selfcheck failed or inconclusive, 70 internal bug."""
        return _EXIT_CODES[self]


_EXIT_CODES = {
    kind: code
    for code, kinds in {
        2: "usage validation unknown_scenario context_conflict",
        3: "missing_dependency direct_io_unsupported cache_not_cold cache_not_warm",
        4: "io_error verify_mismatch rank_lost scenario_error",
        5: "verdict_fail verdict_inconclusive selfcheck_out_of_band "
        "selfcheck_inconclusive",
        70: "internal",
    }.items()
    for kind in map(ErrorKind, kinds.split())
}


class PrismError(Exception):
    """A failure PRISM reports as `kind`, with exit code `kind.exit_code`.

    `kind`, `message`, and `rank` are the record's `error` block, with `rank` None
    when the failure is not tied to one rank. `details` holds one `{"loc", "msg"}`
    entry per problem for `ErrorKind.VALIDATION`, one row per check for
    `ErrorKind.SELFCHECK_OUT_OF_BAND` and `ErrorKind.SELFCHECK_INCONCLUSIVE`, and
    nothing for any other kind. `capability` names the filesystem feature whose
    absence refused the job, None for any other failure. A subclass accepts only
    kinds of its own exit code and raises `ValueError` on any other.
    """

    _exit_code: ClassVar[int | None] = None
    capability: Capability | None = None

    def __init__(
        self,
        kind: ErrorKind,
        message: str,
        rank: int | None = None,
        details: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        if self._exit_code is not None and kind.exit_code != self._exit_code:
            raise ValueError(
                f"{type(self).__name__} takes exit {self._exit_code} kinds, "
                f"not {kind.value!r}"
            )
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.rank = rank
        self.details = list(details)


class UsageError(PrismError):
    """Bad arguments, an invalid document, an unknown scenario, or a conflicting
    rank environment. Exit 2."""

    _exit_code = 2


class EnvUnsupportedError(PrismError):
    """The host or target cannot run the job as asked, such as missing torch or
    rejected O_DIRECT. Exit 3."""

    _exit_code = 3


class ScenarioError(PrismError):
    """A scenario failed at runtime, such as an IO error or a lost rank. Exit 4."""

    _exit_code = 4


class IoError(ScenarioError):
    """A file operation failed at runtime. Kind `io_error`, exit 4."""

    def __init__(self, message: str) -> None:
        super().__init__(ErrorKind.IO_ERROR, message)


class StepFailed(PrismError):
    """The failure that every rank agreed on in a step of a scenario's own
    (`RunContext.step`), which every rank raises with its kind, words, rank, and
    capability. The agreement carried the findings and failures behind it to rank
    0, so it is final: no error joins it, it joins no other (`strongest`,
    `faults.storage_failed`, `faults.cleaning_up`), and no store keeps it again
    (`Store._keep_raised`)."""

    def __init__(self, failure: ErrorInfo) -> None:
        super().__init__(failure.kind, failure.message, failure.rank)
        self.capability = failure.capability


def chain_notes(err: BaseException) -> list[str]:
    """Return each note of `err` and of the errors of its `__cause__` chain, the
    deepest first. An error raised from another in its place so keeps the notes
    of the one it replaced. The notes are the `__notes__` list that Python 3.11's
    `add_note` keeps, which 3.10 has no method for."""
    chain: list[BaseException] = []
    seen: BaseException | None = err
    while seen is not None and all(seen is not e for e in chain):
        chain.append(seen)
        seen = seen.__cause__
    return [note for e in reversed(chain) for note in getattr(e, "__notes__", ())]


def error_chain(err: BaseException) -> Iterator[BaseException]:
    """Yield `err` and each error of its chain once: the error each was raised
    from, or else the one it was raised while handling, as
    `faults.storage_error` links the error of a client out of descriptors."""
    seen: list[BaseException] = []
    cause: BaseException | None = err
    while cause is not None and all(cause is not e for e in seen):
        seen.append(cause)
        yield cause
        cause = cause.__cause__ or cause.__context__


def error_notes(err: BaseException) -> str:
    """Return each note of `chain_notes(err)` after `; `, as `; close of <path>
    raised EIO`, or "" when there is none."""
    return "".join(f"; {note}" for note in chain_notes(err))


def error_words(err: BaseException) -> str:
    """Return the words of `err`: a `PrismError`'s message, or else `str(err)`, or
    its type's name when that is empty, with `error_notes(err)` after them."""
    words = err.message if isinstance(err, PrismError) else str(err)
    return f"{words or type(err).__name__}{error_notes(err)}"


_E = TypeVar("_E", bound=Exception)


def strongest(errors: Sequence[_E], limit: int | None = None) -> _E | None:
    """Return the error that leads all of `errors`, in the order the caller found
    them, as a scenario combines its own errors before it raises, by the rule
    that `verdict.outcome` applies to raised failures: the
    first `verify_mismatch`, since wrong data is the stronger finding, else the
    first that is not a skip (exit 3), since a rank that failed outranks one
    that could not run, else the first. A lost rank (kind `rank_lost`), such as
    a worker that died, is not a skip. Each other error whose words the lead's
    own words do not hold joins the lead's notes once, as `rank <r> also failed,
    <kind>: <words>`, or `also failed, <kind>: <words>` when it names no rank,
    so the run's error keeps it. With `limit`, only the first `limit` join, then
    `<n> more failed otherwise`. A `StepFailed` is final: it leads only when no
    other error is among `errors`, and it joins no lead. None when `errors` is
    empty."""

    def ran(err: Exception) -> bool:
        return _kind(err).exit_code != 3

    own = [e for e in errors if not isinstance(e, StepFailed)]
    if not own:
        return errors[0] if errors else None
    first = next(
        (e for e in own if _kind(e) is ErrorKind.VERIFY_MISMATCH),
        next((e for e in own if ran(e)), own[0]),
    )
    return noted(first, own, limit)


def noted(lead: _E, errors: Sequence[Exception], limit: int | None = None) -> _E:
    """Return `lead` with the other errors of `errors` joined to its notes, as
    `strongest` joins them to the error it picks."""
    held = error_words(lead)
    notes: list[str] = []
    for err in errors:
        words = error_words(err)
        rank = getattr(err, "rank", None)
        who = "" if rank is None else f"rank {rank} "
        note = f"{who}also failed, {_kind(err).value}: {words}"
        if err is not lead and words not in held and note not in notes:
            notes.append(note)
    if limit is not None and len(notes) > limit:
        notes[limit:] = [f"{len(notes) - limit} more failed otherwise"]
    if notes:
        vars(lead).setdefault("__notes__", []).extend(notes)
    return lead


def call_each(calls: Iterable[Callable[[], object]]) -> None:
    """Call each of `calls` in order, also after an earlier one raised an
    `Exception`, and then raise the `strongest` of their errors, in the order
    raised, with the others in its notes. A `BaseException` that is no
    `Exception`, such as `Terminated`, propagates at once, and no later call
    runs."""
    errors: list[Exception] = []
    for call in calls:
        try:
            call()
        except Exception as err:  # noqa: BLE001, each later call must still run
            errors.append(err)
    if (lead := strongest(errors)) is not None:
        raise lead


def _kind(err: Exception) -> ErrorKind:
    return err.kind if isinstance(err, PrismError) else ErrorKind.SCENARIO_ERROR


def fd_exhaustion(err: BaseException) -> str | None:
    """Return the words that name an EMFILE or ENFILE of `err`, or of the `OSError`
    it was raised from, as a client limit, such as `EMFILE: the client ran out of
    file descriptors, ...`, or None for any other error. A process out of
    descriptors fails its next open whatever the storage does, so PRISM never
    reports one as a storage error. Raises nothing."""
    seen: BaseException | None = err
    while seen is not None:
        if isinstance(seen, OSError) and seen.errno in (errno.EMFILE, errno.ENFILE):
            return (
                f"{errno.errorcode[seen.errno]}: the client ran out of file "
                "descriptors, a client limit and not a storage error; raise "
                "RLIMIT_NOFILE or fs.file-max"
            )
        seen = seen.__cause__
    return None


class VerdictError(PrismError):
    """A report verdict of fail or inconclusive, or a selfcheck out of its band or
    inconclusive. Exit 5."""

    _exit_code = 5


class RequirementMissing(EnvUnsupportedError):
    """A rank lacks a host or target capability the job requires, such as fio on
    PATH. Kind `missing_dependency`, exit 3. `rank` is the rank that lacks it, and
    `capability` the filesystem feature it lacks, None for a tool or a package."""

    def __init__(
        self,
        message: str,
        rank: int | None = None,
        *,
        capability: Capability | None = None,
    ) -> None:
        super().__init__(ErrorKind.MISSING_DEPENDENCY, message, rank)
        self.capability = capability


class VerifyMismatch(ScenarioError):
    """Data read back after the measured phases differs from what the scenario
    wrote. Kind `verify_mismatch`, exit 4."""

    def __init__(self, message: str) -> None:
        super().__init__(ErrorKind.VERIFY_MISMATCH, message)


class Terminated(BaseException):
    """SIGTERM ended a run on this rank. Not a failure kind: `main` returns 143, the
    shell's code for SIGTERM. A `BaseException`, so the handlers that turn an
    `Exception` into a failure let it pass."""


class StdoutClosed(BaseException):
    """A stdout write or flush met EPIPE. `main` returns 141, the shell's code
    for SIGPIPE, unless the command already decided a nonzero exit code.
    Handlers that catch `Exception` let it pass."""


class StdoutError(OSError):
    """A stdout write or flush failed with an errno other than EPIPE.

    It is an `OSError`, so an `except OSError` around `output.out` or
    `output.flush_out` takes a stdout failure for that code's own. Only
    `output.keep_code`, `cli._report`, and the io_error handling of `cli.main`
    expect it.
    """


def yaml_loader() -> type[SafeLoader]:
    """Return PRISM's YAML loader class.

    It refuses a mapping that names one key twice, and it merges `<<` by YAML's rule.
    A key the mapping names itself wins over a merged one, the earlier mapping of a
    merge list wins over a later one, and each merged mapping holds each key once.
    The merge never builds a merged value that another key overrides, so an error in
    that value fails the read only where the document also uses the value elsewhere,
    such as under its anchor's own key.
    A value that its int, float, bool, or timestamp tag cannot build, such as
    `!!int abc`, raises `ConstructorError` at the value's line and column.
    """
    # The CLI imports this module at startup, and `import prism_bench.cli` loads
    # neither PyYAML nor pydantic.
    import yaml

    class Loader(yaml.SafeLoader):
        def construct_object(self, node: yaml.Node, deep: bool = False) -> Any:
            # No constructor that SafeLoader registers passes deep=True, so PyYAML's
            # construct_document (yaml/constructor.py) builds a collection's contents
            # after this call returns, and flatten_mapping runs outside the try.
            try:
                return super().construct_object(node, deep)
            except (
                AttributeError,
                IndexError,
                KeyError,
                OverflowError,
                TypeError,
                ValueError,
            ) as err:
                raise yaml.constructor.ConstructorError(
                    None,
                    None,
                    f"cannot build a {node.tag} value: {err}",
                    node.start_mark,
                ) from err

        # YAML allows each key once in a mapping, and PyYAML would keep the last of
        # two. The check runs as each mapping is composed, before the constructor
        # merges anchored keys into it, and skips the merge key `<<` itself, so an
        # explicit key beside a merged one is not a repeat. Keys compare as built,
        # so `1` and `true`, which one dict holds as one key, repeat too.
        def compose_mapping_node(self, anchor: Any) -> yaml.MappingNode:
            node = super().compose_mapping_node(anchor)
            keys: set[object] = set()
            for key, _ in node.value:
                merge = key.tag == "tag:yaml.org,2002:merge"
                if isinstance(key, yaml.ScalarNode) and not merge:
                    built = self.construct_object(key)
                    if built in keys:
                        raise yaml.composer.ComposerError(
                            None, None, f"found key {built!r} twice", key.start_mark
                        )
                    keys.add(built)
            return node

        def flatten_mapping(self, node: yaml.MappingNode) -> None:
            merged: list[list[tuple[yaml.Node, yaml.Node]]] = []
            index = 0
            while index < len(node.value):
                key, operand = node.value[index]
                if key.tag != "tag:yaml.org,2002:merge":
                    index += 1
                    continue

                # A merge can refer to its own mapping through an alias.
                del node.value[index]
                if isinstance(operand, yaml.SequenceNode):
                    sources = operand.value
                elif isinstance(operand, yaml.MappingNode):
                    sources = [operand]
                else:
                    raise yaml.constructor.ConstructorError(
                        "while constructing a mapping",
                        node.start_mark,
                        "expected a mapping or list of mappings for merging, "
                        f"but found {operand.id}",
                        operand.start_mark,
                    )

                contributions: list[list[tuple[yaml.Node, yaml.Node]]] = []
                for source in sources:
                    if not isinstance(source, yaml.MappingNode):
                        raise yaml.constructor.ConstructorError(
                            "while constructing a mapping",
                            node.start_mark,
                            f"expected a mapping for merging, but found {source.id}",
                            source.start_mark,
                        )
                    self.flatten_mapping(source)
                    contributions.append(source.value)
                merged.extend(reversed(contributions))

            if not merged:
                return
            merged.append(node.value)
            pairs: list[tuple[yaml.Node, yaml.Node]] = []
            positions: dict[object, int] = {}
            for contribution in merged:
                for key, value in contribution:
                    key_value = (
                        self.construct_object(key)
                        if isinstance(key, yaml.ScalarNode)
                        else key
                    )
                    position = positions.get(key_value)
                    if position is None:
                        positions[key_value] = len(pairs)
                        pairs.append((key, value))
                    else:
                        pairs[position] = (pairs[position][0], value)
            node.value = pairs

    return Loader


def load_yaml(path: str | Path, read: Callable[[Path], str | bytes]) -> object:
    """Return the YAML document that `read(Path(path))` holds.

    Raises `UsageError` with kind `usage` (exit 2) when `read` raises `OSError`, and
    with kind `validation` when the content is not YAML, holds a value that its int,
    float, bool, or timestamp tag cannot build, such as `!!int abc`, names one key
    twice in a mapping, or nests too deep. Any other error of `read` propagates.
    """
    import yaml

    try:
        return yaml.load(read(Path(path)), yaml_loader())
    except OSError as err:
        raise UsageError(
            ErrorKind.USAGE, f"cannot read {path}: {err.strerror}"
        ) from None
    except yaml.YAMLError as err:
        raise UsageError(ErrorKind.VALIDATION, f"{path} is not YAML: {err}") from None
    except RecursionError:
        raise UsageError(
            ErrorKind.VALIDATION, f"{path} is not YAML: nested too deep"
        ) from None


def keys_once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Return the JSON object of `pairs`, raising `ValueError` for a key named
    twice, which `json` would read as the last of the two."""
    doc: dict[str, Any] = {}
    for key, value in pairs:
        if key in doc:
            raise ValueError(f"found key {key!r} twice")
        doc[key] = value
    return doc


def load_json(data: str | bytes) -> Any:
    """Return the JSON document that `data` holds, bytes read as UTF-8. Raises
    `ValueError` for bytes that are not UTF-8, text that is not JSON, an object
    that names a key twice, or nesting past the parser's limit."""
    try:
        return json.loads(
            data.decode() if isinstance(data, bytes) else data,
            object_pairs_hook=keys_once,
        )
    except RecursionError:
        raise ValueError("nested too deep") from None


_M = TypeVar("_M", bound="BaseModel")


def load_model(model: type[_M], data: bytes) -> _M:
    """Return `data` validated as `model` in pydantic's JSON mode. Raises
    `ValueError` for what `load_json` refuses, and its subclass `ValidationError`
    for a lone surrogate escape or a document that `model` refuses."""
    load_json(data)
    return model.model_validate_json(data)


def dotted_loc(parts: Iterable[int | str]) -> str:
    """Return a pydantic loc as `jobs.0.matrix`."""
    return ".".join(map(str, parts))


def bracket_loc(parts: Iterable[int | str]) -> str:
    """Return a pydantic loc as `jobs[0].matrix`, the grammar of plans and site
    profiles."""
    return "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in parts)[1:]


def validation_details(
    err: ValidationError, *, loc: Callable[[tuple[int | str, ...]], str] = dotted_loc
) -> list[dict[str, str]]:
    """Return the `details` of an `ErrorKind.VALIDATION` error for `err`: one
    `{"loc", "msg"}` entry per pydantic error, its loc formatted by `loc`."""
    return [{"loc": loc(e["loc"]), "msg": e["msg"]} for e in err.errors()]


def model_error(what: str, err: ValidationError) -> UsageError:
    """Return the `validation` error of `err`, worded `invalid <what>: <loc>:
    <msg>; ...` with `<msg>` alone for a problem that has no loc, and one `details`
    entry per problem."""
    details = validation_details(err)
    problems = "; ".join(
        f"{d['loc']}: {d['msg']}" if d["loc"] else d["msg"] for d in details
    )
    return UsageError(
        ErrorKind.VALIDATION, f"invalid {what}: {problems}", details=details
    )


def not_utf8(
    value: object,
    at: tuple[int | str, ...] = (),
    *,
    loc: Callable[[tuple[int | str, ...]], str] = dotted_loc,
) -> list[dict[str, str]]:
    """Return the `details` of an `ErrorKind.VALIDATION` error for `value`, a
    JSON-like document at `at`: one `{"loc", "msg"}` entry, its loc formatted by
    `loc`, per str that UTF-8 cannot encode, key or value. Such a str holds the
    escape of a byte of an argument, a file name, or an environment variable that
    is not UTF-8 (PEP 383), or a lone surrogate of a JSON or YAML escape, and no
    record, a UTF-8 JSON document, can hold it."""
    return [
        {"loc": loc(w), "msg": f"{s!a} is not valid UTF-8"} for w, s in _bad(value, at)
    ]


def require_utf8(value: object, at: tuple[int | str, ...] = ()) -> None:
    """Raise `UsageError` with kind `validation`, `invalid <loc>: <msg>` for the
    first entry of `not_utf8(value, at)` and every entry in `details`, when it has
    any."""
    if problems := not_utf8(value, at):
        first = problems[0]
        raise UsageError(
            ErrorKind.VALIDATION,
            f"invalid {first['loc']}: {first['msg']}",
            details=problems,
        )


def _bad(
    value: object, at: tuple[int | str, ...]
) -> Iterator[tuple[tuple[int | str, ...], str]]:
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            yield at, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _bad(key, at)
            yield from _bad(item, (*at, key))
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _bad(item, (*at, i))
