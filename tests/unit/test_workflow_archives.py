# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Tar verify checks archive padding, stream length, and presence.
Untar judges archives against the tree manifest in setup, after an extraction error
other than an `OSError` or an `IoError`, and in verify. An archive mismatch fails the
plan even after a passing retry.
"""

import errno
import gzip
import os
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from support.workflow_runs import run, run_dir
from test_reader_faults import _fail_fdopen_read
from test_workflow import named_paths

from prism_bench.errors import IoError
from prism_bench.measure import Recorder
from prism_bench.plan import QualificationPlan, evaluate, expand
from prism_bench.record import RunRecord
from prism_bench.scenarios import workflow
from prism_bench.scenarios.base import PhaseSpec, RunContext, VerifyContext
from prism_bench.scenarios.workflow import (
    CountingTar,
    TarParams,
    TarScenario,
    UntarScenario,
    WorkflowParams,
)
from prism_bench.storage.cache import Durability
from prism_bench.storage.posix import apply_durability

if TYPE_CHECKING:
    from _typeshed import StrOrBytesPath


TEN_FILES = {"num_files": 10, "total_bytes": 10000, "size_distribution": "fixed"}
TAR_PARAMS = {**TEN_FILES, "events": 2}
UNTAR_PARAMS = {**TEN_FILES, "events": 1}
TRUNCATED_ARCHIVE = (
    "does not read back as a tar archive: unexpected end of data; "
    "rank 0 also failed, scenario_error: archive ends inside d0000/f00000001"
)


def _archive_path(ctx: RunContext, name: str) -> Path:
    return Path(ctx.target, "prism-workflow", ctx.run_id, "rank0", name)


def _first_tar_name(compression: str) -> str:
    return "archive-0.tar.gz" if compression == "gz" else "archive-0.tar"


def _rewrite_tar_stream(change: Callable[[bytes], bytes]) -> Callable[[Path], None]:
    def rewrite(archive: Path) -> None:
        data = archive.read_bytes()
        if archive.suffix == ".gz":
            archive.write_bytes(gzip.compress(change(gzip.decompress(data)), mtime=0))
        else:
            archive.write_bytes(change(data))

    return rewrite


def _truncate_inside_member(archive: Path) -> None:
    with archive.open("r+b") as stream:
        stream.truncate(3000)


def _remove_end_blocks(archive: Path) -> None:
    with archive.open("r+b") as stream:
        stream.truncate(15872)


def _garble_first_header(archive: Path) -> None:
    with archive.open("r+b") as stream:
        stream.write(b"\x01" * 512)


def _damage_tar_after_phase(
    monkeypatch: pytest.MonkeyPatch, damage: Callable[[Path], None]
) -> None:
    run_phase = TarScenario.run_phase

    def run_then_damage(
        self: TarScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: TarParams,
        rec: Recorder,
    ) -> None:
        run_phase(self, phase, ctx, params, rec)
        damage(_archive_path(ctx, _first_tar_name(params.compression)))

    monkeypatch.setattr(TarScenario, "run_phase", run_then_damage)


def _damage_untar_after_setup(
    monkeypatch: pytest.MonkeyPatch, damage: Callable[[Path], None]
) -> None:
    setup = UntarScenario.setup

    def setup_then_damage(
        self: UntarScenario, ctx: RunContext, params: WorkflowParams
    ) -> None:
        setup(self, ctx, params)
        damage(_archive_path(ctx, "archive.tar"))

    monkeypatch.setattr(UntarScenario, "setup", setup_then_damage)


def _damage_untar_after_close(
    monkeypatch: pytest.MonkeyPatch, name: str, damage: Callable[[Path], None]
) -> None:
    def close_then_damage(fd: int, durability: Durability, path: str) -> None:
        apply_durability(fd, durability, path)
        if durability is Durability.FSYNC and path.endswith(f"/rank0/{name}"):
            damage(Path(path))

    monkeypatch.setattr(workflow, "apply_durability", close_then_damage)


@pytest.mark.parametrize(
    ("compression", "damage", "judgment"),
    [
        pytest.param(
            "none",
            _rewrite_tar_stream(lambda data: data[:15872]),
            "ends its tar stream at offset 15872, where its end blocks and padding end at 20480",
            id="missing-end-blocks",
        ),
        pytest.param(
            "none",
            _rewrite_tar_stream(
                lambda data: data[:15872] + b"\x01" * (len(data) - 15872)
            ),
            "holds a nonzero byte at offset 15872 of its tar stream, after its last member",
            id="nonzero-end-blocks",
        ),
        pytest.param(
            "none",
            _rewrite_tar_stream(lambda data: data[:-1] + b"\x01"),
            "holds a nonzero byte at offset 20479 of its tar stream, after its last member",
            id="nonzero-last-byte",
        ),
        pytest.param(
            "none",
            _rewrite_tar_stream(lambda data: data + bytes(10240)),
            "ends its tar stream at offset 30720, where its end blocks and padding end at 20480",
            id="extra-zero-record",
        ),
        pytest.param(
            "none",
            _rewrite_tar_stream(lambda data: data[:2030] + b"\x01" + data[2031:]),
            "holds a nonzero byte at offset 2030 of its tar stream, "
            "in the padding of d0000/f00000000",
            id="nonzero-member-padding",
        ),
        pytest.param(
            "gz",
            _rewrite_tar_stream(lambda data: data[:15872]),
            "ends its tar stream at offset 15872, where its end blocks and padding end at 20480",
            id="gzip-missing-end-blocks",
        ),
        pytest.param(
            "gz",
            _rewrite_tar_stream(lambda data: data[:-1] + b"\x01"),
            "holds a nonzero byte at offset 20479 of its tar stream, after its last member",
            id="gzip-nonzero-last-byte",
        ),
        pytest.param("none", Path.unlink, "is missing", id="missing-archive"),
    ],
)
def test_tar_verify_rejects_damage_to_first_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compression: str,
    damage: Callable[[Path], None],
    judgment: str,
) -> None:
    """Tar verify reports a damaged or missing archive as verify_mismatch.
    It names the archive and the padding or length mismatch when present.
    A failed first archive gives no distinct-data bound.
    """
    _damage_tar_after_phase(monkeypatch, damage)
    code, record = run(
        tmp_path, "workflow.tar", {**TAR_PARAMS, "compression": compression}
    )

    archive = run_dir(tmp_path, record) / "rank0" / _first_tar_name(compression)
    assert (code, record["status"]) == (4, "failed")
    assert record["error"]["kind"] == "verify_mismatch"
    assert record["error"]["message"] == f"{archive} {judgment}"
    assert record["data_pattern"] == "seeded:0"


@pytest.mark.parametrize("compression", ["none", "gz"], ids=["plain", "gzip"])
def test_tar_verify_bounds_distinct_data_by_first_archive(
    tmp_path: Path, compression: str
) -> None:
    """Tar verify bounds distinct data by the first archive's size on disk."""
    code, record = run(
        tmp_path,
        "workflow.tar",
        {**TAR_PARAMS, "compression": compression, "keep": True},
    )

    assert (code, record["status"], record["error"]) == (0, "ok", None)
    archive = run_dir(tmp_path, record) / "rank0" / _first_tar_name(compression)
    size = archive.stat().st_size
    if compression == "none":
        assert size == 20480
    assert record["data_pattern"] == f"seeded:0; distinct<={size}"


@pytest.mark.parametrize(
    ("name", "damage", "message"),
    [
        pytest.param(
            "archive.tar",
            _truncate_inside_member,
            f"{{archive}} {TRUNCATED_ARCHIVE}",
            id="truncated-member",
        ),
        pytest.param(
            "archive.tar",
            _remove_end_blocks,
            "{archive} ends its tar stream at offset 15872, where its end blocks "
            "and padding end at 20480",
            id="missing-end-blocks",
        ),
        pytest.param(
            "archive.tar",
            _garble_first_header,
            "{archive} does not read back as a tar archive: invalid header",
            id="bad-first-header",
        ),
        pytest.param(
            "archive.tar",
            Path.unlink,
            "{archive} is missing; rank 0 also failed, scenario_error: "
            "[Errno 2] No such file or directory: {archive!r}",
            id="missing-archive",
        ),
        pytest.param(
            "archive1.tar",
            _truncate_inside_member,
            f"{{archive}} {TRUNCATED_ARCHIVE}",
            id="truncated-cold-copy",
        ),
        pytest.param(
            "archive1.tar",
            Path.unlink,
            "{archive} is missing; rank 0 also failed, scenario_error: "
            "[Errno 2] No such file or directory: {archive!r}",
            id="missing-cold-copy",
        ),
        pytest.param("archive.tar", None, None, id="intact"),
    ],
)
def test_untar_setup_judges_each_archive_after_its_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    damage: Callable[[Path], None] | None,
    message: str | None,
) -> None:
    """Damage visible on the first archive read counts as wrong data."""
    if damage is not None:
        _damage_untar_after_close(monkeypatch, name, damage)
    if name == "archive1.tar":
        code, record = run(
            tmp_path,
            "workflow.untar",
            {**TEN_FILES, "events": 2, "cache": "cold"},
            named_paths([], 0.0),
        )
    else:
        code, record = run(tmp_path, "workflow.untar", UNTAR_PARAMS)

    assert record["data_pattern"] == "seeded:0; distinct<=10000"
    if message is None:
        assert (code, record["status"], record["error"]) == (0, "ok", None)
    else:
        archive = run_dir(tmp_path, record) / "rank0" / name
        assert (code, record["status"]) == (4, "failed")
        assert record["error"]["kind"] == "verify_mismatch"
        assert record["error"]["message"] == message.format(archive=str(archive))


@pytest.mark.parametrize(
    ("syscall", "phases", "message"),
    [
        pytest.param(
            "read",
            ["untar"],
            "setup faults: read EIO 1, first setup: read of {archive} raised EIO; "
            "0 of 1 archives checked",
            id="read-EIO",
        ),
        pytest.param(
            "close",
            ["untar"],
            "setup faults: close EIO 1, first setup: close of {archive} raised EIO; "
            "1 of 1 archives checked",
            id="close-EIO",
        ),
        pytest.param(
            "open",
            [],
            "open of {archive} raised EMFILE: the client ran out of file "
            "descriptors, a client limit and not a storage error; raise RLIMIT_NOFILE "
            "or fs.file-max",
            id="open-EMFILE",
        ),
    ],
)
def test_untar_setup_tallies_archive_storage_faults_and_raises_client_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    syscall: str,
    phases: list[str],
    message: str,
) -> None:
    """A setup archive check that meets EIO lets the phase run.
    An EMFILE fails setup before the phase. Both give `scenario_error`.
    """
    setup = UntarScenario.setup
    real_open, real_close = os.open, os.close
    raised = 0
    wrapped: list[str] = []

    def setup_with_fault(
        self: UntarScenario, ctx: RunContext, params: WorkflowParams
    ) -> None:
        nonlocal wrapped
        archive = str(_archive_path(ctx, "archive.tar"))
        read_fd: int | None = None

        def inject(call: str, code: int) -> None:
            nonlocal raised
            if syscall == call:
                raised += 1
                raise OSError(code, "injected", archive)

        def open_archive(
            path: "StrOrBytesPath",
            flags: int,
            mode: int = 0o777,
            *,
            dir_fd: int | None = None,
        ) -> int:
            nonlocal read_fd
            reading = flags == os.O_RDONLY and os.fsdecode(path) == archive
            if reading:
                inject("open", errno.EMFILE)
            fd = real_open(path, flags, mode, dir_fd=dir_fd)
            if reading:
                read_fd = fd
            return fd

        def close_archive(fd: int) -> None:
            nonlocal read_fd
            real_close(fd)
            if fd == read_fd:
                read_fd = None
                inject("close", errno.EIO)

        with monkeypatch.context() as planted:
            if syscall == "read":
                wrapped = _fail_fdopen_read(planted, archive, lambda: True)
            else:
                planted.setattr(os, "open", open_archive)
                planted.setattr(os, "close", close_archive)
            setup(self, ctx, params)

    monkeypatch.setattr(UntarScenario, "setup", setup_with_fault)
    code, record = run(tmp_path, "workflow.untar", UNTAR_PARAMS)

    archive = run_dir(tmp_path, record) / "rank0" / "archive.tar"
    if syscall == "read":
        assert (wrapped, raised) == ([str(archive), "raised"], 0)
    else:
        assert (wrapped, raised) == ([], 1)
    assert (code, record["status"]) == (4, "failed")
    assert [phase["name"] for phase in record["phases"]] == phases
    assert record["error"]["kind"] == "scenario_error"
    assert record["error"]["message"] == message.format(archive=archive)


@pytest.mark.parametrize(
    ("damage", "judgment"),
    [
        pytest.param(
            _truncate_inside_member,
            TRUNCATED_ARCHIVE,
            id="truncated-member",
        ),
        pytest.param(
            _garble_first_header,
            "does not read back as a tar archive: invalid header",
            id="bad-first-header",
        ),
        pytest.param(
            _rewrite_tar_stream(lambda data: data[:8192] + b"\x01" * 512 + data[8704:]),
            "lacks d0000/f00000005, the tree manifest lists it",
            id="bad-middle-header",
        ),
        pytest.param(
            _remove_end_blocks,
            "ends its tar stream at offset 15872, where its end blocks and padding end at 20480",
            id="missing-end-blocks",
        ),
        pytest.param(
            _rewrite_tar_stream(
                lambda data: data[:1500] + bytes([data[1500] ^ 1]) + data[1501:]
            ),
            "member d0000/f00000000 differs from the tree manifest (blake2b)",
            id="changed-member-data",
        ),
    ],
)
def test_untar_names_the_changed_archive_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[Path], None],
    judgment: str,
) -> None:
    """Untar reports a changed archive as verify_mismatch and names it first.
    An extraction error adds its words if the mismatch leaves them out.
    """
    _damage_untar_after_setup(monkeypatch, damage)
    code, record = run(tmp_path, "workflow.untar", UNTAR_PARAMS)

    archive = run_dir(tmp_path, record) / "rank0" / "archive.tar"
    assert (code, record["status"]) == (4, "failed")
    assert record["error"]["kind"] == "verify_mismatch"
    assert record["error"]["message"] == f"{archive} {judgment}"
    assert record["data_pattern"] == "seeded:0; distinct<=10000"


@pytest.mark.parametrize(
    ("damage", "judgment"),
    [
        pytest.param(
            _truncate_inside_member,
            TRUNCATED_ARCHIVE,
            id="truncated-member",
        ),
        pytest.param(
            _rewrite_tar_stream(
                lambda data: data[:1500] + bytes([data[1500] ^ 1]) + data[1501:]
            ),
            "member d0000/f00000000 differs from the tree manifest (blake2b)",
            id="changed-member-data",
        ),
        pytest.param(None, None, id="intact"),
    ],
)
def test_untar_judges_each_cold_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: Callable[[Path], None] | None,
    judgment: str | None,
) -> None:
    """`workflow.untar` verifies both cold archives after successful extraction.
    A changed second archive fails the run with `verify_mismatch` naming `archive1.tar`.
    """
    setup, verify, real_open = UntarScenario.setup, UntarScenario.verify, os.open
    opened: set[Path] = set()

    def setup_then_damage(
        self: UntarScenario, ctx: RunContext, params: WorkflowParams
    ) -> None:
        setup(self, ctx, params)
        if damage is not None:
            damage(_archive_path(ctx, "archive1.tar"))

    def open_archive(
        path: "StrOrBytesPath",
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        opened_path = Path(os.fsdecode(path))
        if flags == os.O_RDONLY and opened_path.name in {"archive.tar", "archive1.tar"}:
            opened.add(opened_path)
        return fd

    def verify_and_record_opens(
        self: UntarScenario, ctx: VerifyContext, params: WorkflowParams
    ) -> None:
        with monkeypatch.context() as observed:
            observed.setattr(os, "open", open_archive)
            verify(self, ctx, params)

    monkeypatch.setattr(UntarScenario, "setup", setup_then_damage)
    monkeypatch.setattr(UntarScenario, "verify", verify_and_record_opens)
    params = {**TEN_FILES, "events": 2, "cache": "cold"}
    code, record = run(tmp_path, "workflow.untar", params, named_paths([], 0.0))

    rank_dir = run_dir(tmp_path, record) / "rank0"
    archive = rank_dir / "archive1.tar"
    if judgment is None:
        assert (code, record["status"], record["error"]) == (0, "ok", None)
        assert opened == {rank_dir / "archive.tar", archive}
    else:
        assert (code, record["status"], record["error"]["kind"]) == (
            4,
            "failed",
            "verify_mismatch",
        )
        assert record["error"]["message"] == f"{archive} {judgment}"
    assert record["data_pattern"] == "seeded:0; distinct<=10000"


def test_untar_verify_rejects_a_missing_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Untar verify reports a missing archive even after a successful extraction."""
    run_phase = UntarScenario.run_phase

    def run_then_delete(
        self: UntarScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: WorkflowParams,
        rec: Recorder,
    ) -> None:
        run_phase(self, phase, ctx, params, rec)
        _archive_path(ctx, "archive.tar").unlink()

    monkeypatch.setattr(UntarScenario, "run_phase", run_then_delete)
    code, record = run(tmp_path, "workflow.untar", UNTAR_PARAMS)

    archive = run_dir(tmp_path, record) / "rank0" / "archive.tar"
    assert (code, record["status"]) == (4, "failed")
    assert record["error"]["kind"] == "verify_mismatch"
    assert record["error"]["message"] == f"{archive} is missing"
    assert record["data_pattern"] == "seeded:0; distinct<=10000"


@pytest.mark.parametrize(
    "change_file",
    [
        pytest.param(True, id="changed-file-and-EMFILE"),
        pytest.param(False, id="EMFILE-only"),
    ],
)
def test_untar_verify_judges_extracted_files_after_an_archive_client_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change_file: bool
) -> None:
    """Untar verify reports a changed extracted file before an archive open's EMFILE."""
    run_phase, verify = UntarScenario.run_phase, UntarScenario.verify
    real_open = os.open
    flipped: list[Path] = []
    raised: list[Path] = []

    def run_then_flip(
        self: UntarScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: WorkflowParams,
        rec: Recorder,
    ) -> None:
        run_phase(self, phase, ctx, params, rec)
        if change_file:
            path = _archive_path(ctx, "extract0/d0000/f00000003")
            data = bytearray(path.read_bytes())
            data[0] ^= 1
            path.write_bytes(data)
            flipped.append(path)

    def open_archive(
        path: "StrOrBytesPath",
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if not raised and os.fsdecode(path).endswith("/rank0/archive.tar"):
            raised.append(Path(os.fsdecode(path)))
            raise OSError(errno.EMFILE, "planted", path)
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def verify_with_emfile(
        self: UntarScenario, ctx: VerifyContext, params: WorkflowParams
    ) -> None:
        with monkeypatch.context() as planted:
            planted.setattr(os, "open", open_archive)
            verify(self, ctx, params)

    monkeypatch.setattr(UntarScenario, "run_phase", run_then_flip)
    monkeypatch.setattr(UntarScenario, "verify", verify_with_emfile)
    code, record = run(tmp_path, "workflow.untar", UNTAR_PARAMS)

    rank_dir = run_dir(tmp_path, record) / "rank0"
    archive = rank_dir / "archive.tar"
    emfile = (
        f"open of {archive} raised EMFILE: the client ran out of file descriptors, "
        "a client limit and not a storage error; raise RLIMIT_NOFILE or fs.file-max"
    )
    assert raised == [archive]
    assert (code, record["status"]) == (4, "failed")
    if change_file:
        extracted = rank_dir / "extract0/d0000/f00000003"
        assert flipped == [extracted]
        assert record["error"]["kind"] == "verify_mismatch"
        assert record["error"]["message"] == (
            f"{extracted} differs from the tree manifest (blake2b); "
            f"rank 0 also failed, scenario_error: {emfile}"
        )
    else:
        assert flipped == []
        assert record["error"]["kind"] == "scenario_error"
        assert record["error"]["message"] == emfile
    assert record["data_pattern"] == "seeded:0; distinct<=10000"


@pytest.mark.parametrize(
    ("truncate", "op_error", "kind", "message"),
    [
        pytest.param(
            False,
            lambda _: tarfile.ReadError("planted read error"),
            "scenario_error",
            "planted read error",
            id="read-error-with-intact-archive",
        ),
        pytest.param(
            True,
            lambda archive: OSError(errno.EIO, "planted", archive),
            "scenario_error",
            "[Errno 5] planted: {archive!r}",
            id="os-error-with-truncated-archive",
        ),
        pytest.param(
            True,
            lambda _: IoError("planted io error"),
            "io_error",
            "planted io error",
            id="io-error-with-truncated-archive",
        ),
    ],
)
def test_untar_preserves_extraction_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    truncate: bool,
    op_error: Callable[[str], Exception],
    kind: str,
    message: str,
) -> None:
    """A matching archive leaves the extraction error as it is.
    A storage error keeps its kind and message when the archive is truncated.
    """
    if truncate:
        _damage_untar_after_setup(monkeypatch, _truncate_inside_member)

    def fail_extract(self: CountingTar, path: str) -> None:
        raise op_error(str(Path(path).with_name("archive.tar")))

    monkeypatch.setattr(CountingTar, "extract_tree", fail_extract)
    code, record = run(tmp_path, "workflow.untar", UNTAR_PARAMS)

    archive = run_dir(tmp_path, record) / "rank0" / "archive.tar"
    assert (code, record["status"]) == (4, "failed")
    assert record["error"]["kind"] == kind
    assert record["error"]["message"] == message.format(archive=str(archive))
    assert record["data_pattern"] == "seeded:0; distinct<=10000"


@pytest.mark.parametrize(
    ("syscall", "note"),
    [
        pytest.param(
            "open",
            "also failed, scenario_error: open of {archive} raised EMFILE: the "
            "client ran out of file descriptors, a client limit and not a storage "
            "error; raise RLIMIT_NOFILE or fs.file-max",
            id="open-EMFILE",
        ),
        pytest.param(
            "read",
            "rank 0 also failed, io_error: untar faults: read EIO 1, first untar: "
            "read of {archive} raised EIO; 0 of 1 archives checked",
            id="read-EIO",
        ),
    ],
)
def test_untar_keeps_archive_check_fault_after_extraction_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, syscall: str, note: str
) -> None:
    """A fault of the archive check follows the extraction error."""
    _damage_untar_after_setup(monkeypatch, _truncate_inside_member)
    run_phase = UntarScenario.run_phase
    open_fd = os.open
    opens = 0
    wrapped: list[str] = []

    def run_with_check_fault(
        self: UntarScenario,
        phase: PhaseSpec,
        ctx: RunContext,
        params: WorkflowParams,
        rec: Recorder,
    ) -> None:
        nonlocal wrapped
        archive = str(_archive_path(ctx, "archive.tar"))

        def open_archive(
            path: "StrOrBytesPath",
            flags: int,
            mode: int = 0o777,
            *,
            dir_fd: int | None = None,
        ) -> int:
            nonlocal opens
            if os.fsdecode(path) == archive:
                opens += 1
                if opens == 2 and syscall == "open":
                    raise OSError(errno.EMFILE, "planted", path)
            return open_fd(path, flags, mode, dir_fd=dir_fd)

        with monkeypatch.context() as planted:
            planted.setattr(os, "open", open_archive)
            if syscall == "read":
                wrapped = _fail_fdopen_read(planted, archive, lambda: opens == 2)
            run_phase(self, phase, ctx, params, rec)

    monkeypatch.setattr(UntarScenario, "run_phase", run_with_check_fault)
    code, record = run(tmp_path, "workflow.untar", UNTAR_PARAMS)

    archive = run_dir(tmp_path, record) / "rank0" / "archive.tar"
    assert (opens, code, record["status"], record["phases"]) == (2, 4, "failed", [])
    if syscall == "read":
        assert wrapped == [str(archive), "raised"]
    assert record["error"]["kind"] == "scenario_error"
    assert record["error"]["message"] == (
        "archive ends inside d0000/f00000001; " + note.format(archive=archive)
    )
    assert record["data_pattern"] == "seeded:0; distinct<=10000"


def test_untar_verify_accepts_an_intact_archive(tmp_path: Path) -> None:
    """Untar accepts an intact archive and bounds distinct data by the payload size."""
    code, record = run(tmp_path, "workflow.untar", UNTAR_PARAMS)

    assert (code, record["status"], record["error"]) == (0, "ok", None)
    assert record["data_pattern"] == "seeded:0; distinct<=10000"


@pytest.mark.parametrize(
    ("scenario", "params", "damage_at"),
    [
        pytest.param(
            "workflow.untar", UNTAR_PARAMS, "after-setup", id="truncated-untar-input"
        ),
        pytest.param(
            "workflow.untar",
            UNTAR_PARAMS,
            "after-close",
            id="truncated-untar-at-setup-close",
        ),
        pytest.param(
            "workflow.tar", TAR_PARAMS, "after-phase", id="missing-tar-output"
        ),
    ],
)
def test_archive_defect_survives_healthy_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
    params: dict[str, int | str],
    damage_at: str,
) -> None:
    """A passing retry leaves the plan failed after an archive mismatch."""
    with monkeypatch.context() as planted:
        if damage_at == "after-phase":
            _damage_tar_after_phase(planted, Path.unlink)
        elif damage_at == "after-close":
            _damage_untar_after_close(planted, "archive.tar", _truncate_inside_member)
        else:
            _damage_untar_after_setup(planted, _truncate_inside_member)
        code, damaged = run(tmp_path, scenario, params)
    assert (code, damaged["status"]) == (4, "failed")
    code, healthy = run(tmp_path, scenario, params)
    assert (code, healthy["status"]) == (0, "ok")

    plan = QualificationPlan.model_validate(
        {
            "schema": "prism.plan/v1",
            "name": "attempts",
            "intent": "judge every attempt of one archive job",
            "targets": {"target": str(tmp_path / "target")},
            "jobs": [
                {
                    "name": "job",
                    "scenario": scenario,
                    "target": "target",
                    "ranks": 1,
                    "params": params,
                }
            ],
        }
    )
    [planned] = expand(plan)
    records = [
        RunRecord.model_validate({**record, "job_id": planned.spec.job_id})
        for record in (damaged, healthy)
    ]
    assert evaluate(plan, records).verdict == "fail"
    archive_dir = run_dir(tmp_path, damaged) / "rank0"
    assert damaged["error"]["kind"] == "verify_mismatch"
    if damage_at == "after-phase":
        assert (
            damaged["error"]["message"] == f"{archive_dir / 'archive-0.tar'} is missing"
        )
    else:
        assert (
            damaged["error"]["message"]
            == f"{archive_dir / 'archive.tar'} {TRUNCATED_ARCHIVE}"
        )
