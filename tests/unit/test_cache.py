# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""`prepare` measures residency over a seeded size-proportional sample of up to 4,096
files that always holds every file of at least 1/4,096 of the bytes, returns each
file's size, counts a
file the kernel will not map shared as uncached, records residency as unknown where
mincore might not see it, syncs once per filesystem before a cold drop that opens each
file once, advises every file again on a doubling wait while sampled files stay
resident up to its deadline, records how long it took, and holds no policy to its
limit. `revalidate` holds a later measurement to the cold and warm limits with
exit 3 and a message that names the cause, and `run_drop_hook` runs the drop hook
as an argv whose stdout goes to stderr."""

import ctypes
import errno
import itertools
import math
import mmap
import os
import random
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from support.fakes import stale_lookups

import prism_bench.runner
from prism_bench.clock import FakeClock
from prism_bench.errors import ErrorKind, IoError
from prism_bench.record import CacheInfo, DropMethod
from prism_bench.storage import cache
from prism_bench.storage.cache import (
    CachePolicy,
    CachePolicyUnmet,
    Prepared,
    prepare,
    revalidate,
    run_drop_hook,
)
from prism_bench.storage.faults import Fault, open_fd


def _file(tmp_path: Path, size: int, name: str = "f.bin") -> str:
    path = tmp_path / name
    path.write_bytes(b"\x01" * size)
    return str(path)


def test_prepare_as_is_measures_residency(tmp_path: Path) -> None:
    paths = [_file(tmp_path, 4 * 2**20, "big.bin"), _file(tmp_path, 0, "empty.bin")]
    info = prepare(CachePolicy.AS_IS, paths).cache
    assert info.residency_before_pct == 100.0
    assert info.drop_method == "none"
    assert prepare(CachePolicy.AS_IS, paths[1:]).cache.residency_before_pct == 0.0


def test_prepare_warm_reads_dropped_pages_back(tmp_path: Path) -> None:
    path = _file(tmp_path, 4 * 2**20)
    with open(path, "rb") as f:
        os.fsync(f.fileno())
    cache.fadvise_dontneed(path)
    assert prepare(CachePolicy.WARM, [path]).cache.residency_before_pct == 100.0


def _sparse(tmp_path: Path, name: str, pages: int, written: int) -> str:
    path = tmp_path / name
    with open(path, "wb") as f:
        f.truncate(pages * mmap.PAGESIZE)
        f.write(b"\x01" * written * mmap.PAGESIZE)
    return str(path)


def test_prepare_counts_resident_pages(tmp_path: Path) -> None:
    # A hole never enters the page cache, so only the written pages are resident.
    quarter = [_sparse(tmp_path, "quarter.bin", 4, written=1)]
    assert prepare(CachePolicy.AS_IS, quarter).cache.residency_before_pct == 25.0
    # 1 of 100 pages. Weighting per-file percents by page count gives
    # 1.0000000000000002, which crosses the cold limit.
    paths = [
        _sparse(tmp_path, "a.bin", 9, written=0),
        _sparse(tmp_path, "b.bin", 91, written=1),
    ]
    assert prepare(CachePolicy.AS_IS, paths).cache.residency_before_pct == 1.0
    # Each file weighs its bytes, not its pages: a resident 1-byte file fills a page
    # but holds 1 byte of the 1 + 2 * PAGESIZE.
    small = [_file(tmp_path, 1, "one.bin"), _sparse(tmp_path, "c.bin", 2, written=0)]
    pct = prepare(CachePolicy.AS_IS, small).cache.residency_before_pct
    assert pct == 100 / (1 + 2 * mmap.PAGESIZE)


@pytest.mark.parametrize(
    ("size", "written_from", "pct"),
    [
        (mmap.PAGESIZE + 1, mmap.PAGESIZE, 100 / (mmap.PAGESIZE + 1)),
        (mmap.PAGESIZE + 1, 0, 100 * mmap.PAGESIZE / (mmap.PAGESIZE + 1)),
        (2 * mmap.PAGESIZE, mmap.PAGESIZE, 50.0),
    ],
    ids=["tail", "body", "aligned"],
)
def test_partial_last_page_counts_its_file_bytes(
    tmp_path: Path, size: int, written_from: int, pct: float
) -> None:
    # With 4 KiB pages, a resident 1-byte last page holds 0.0244 percent of a
    # 4,097-byte file, not the 50 percent of its pages.
    path = tmp_path / "f.bin"
    with open(path, "wb") as f:
        f.truncate(size)
        f.seek(written_from)
        f.write(b"\x01" * min(mmap.PAGESIZE, size - written_from))
    assert prepare(CachePolicy.AS_IS, [str(path)]).cache.residency_before_pct == pct


@pytest.mark.parametrize(
    ("call", "result", "err"),
    [
        ("mmap", cache._MAP_FAILED, errno.EACCES),
        ("mincore", -1, errno.EAGAIN),
    ],
    ids=["mmap", "mincore"],
)
def test_prepare_raises_on_libc_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str, result: int, err: int
) -> None:
    """A map that fails with an errno other than ENODEV, or a failed `mincore`, whose
    zeroed vector would read as a cold cache, fails the preparation with kind
    `io_error` naming the call and the file."""

    def fail(*args: object) -> int:
        ctypes.set_errno(err)
        return result

    monkeypatch.setattr(cache._libc, call, fail)
    path = _file(tmp_path, 4096)
    with pytest.raises(IoError) as caught:
        prepare(CachePolicy.AS_IS, [path])
    assert (caught.value.kind, caught.value.message) == (
        ErrorKind.IO_ERROR,
        f"cache preparation: {call} of {path} raised {errno.errorcode[err]}",
    )


@pytest.mark.parametrize(
    ("fsync_err", "raised"),
    [
        (None, None),
        (errno.EIO, "fsync of {f} raised EIO after syncfs of {d} raised EIO"),
    ],
    ids=["foreign", "own"],
)
@pytest.mark.usefixtures("real_syncfs")
def test_sync_fault_fails_only_when_a_written_file_reports_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fsync_err: int | None,
    raised: str | None,
) -> None:
    """A `syncfs` that fails reaches `keep` before the written file is fsynced.
    When that fsync passes, the sync returns, and when it fails too, the error is
    the file's, and the sync raises `IoError` naming it."""
    path = _file(tmp_path, 4096)

    def syncfs(fd: int) -> int:
        ctypes.set_errno(errno.EIO)
        return -1

    def fsync(fd: int) -> None:
        if fsync_err is not None:
            raise OSError(fsync_err, os.strerror(fsync_err))

    monkeypatch.setattr(cache._libc, "syncfs", syncfs)
    monkeypatch.setattr(os, "fsync", fsync)
    kept: list[Fault] = []
    if raised is None:
        cache.sync_filesystems([path], None, kept.append)
    else:
        with pytest.raises(IoError) as caught:
            cache.sync_filesystems([path], None, kept.append)
        assert caught.value.message == raised.format(f=path, d=tmp_path)
    assert kept == [Fault("syncfs", "EIO", str(tmp_path))]


def _fail_mmap(monkeypatch: pytest.MonkeyPatch, err: int) -> None:
    def fail(*args: object) -> int | None:
        ctypes.set_errno(err)
        return cache._MAP_FAILED

    monkeypatch.setattr(cache._libc, "mmap", fail)


@pytest.mark.parametrize(
    ("policy", "info"),
    [
        (
            CachePolicy.COLD,
            CacheInfo(
                policy="cold",
                drop_method="fadvise",
                residency_before_pct=0.0,
                cold_after_ns=0,
                sample_files=2,
                first_pass_ns=0,
            ),
        ),
        (
            CachePolicy.AS_IS,
            CacheInfo(
                policy="as-is",
                drop_method="none",
                residency_before_pct=0.0,
                sample_files=2,
            ),
        ),
        (
            CachePolicy.WARM,
            CacheInfo(
                policy="warm",
                drop_method="none",
                residency_before_pct=0.0,
                sample_files=2,
            ),
        ),
    ],
    ids=["cold", "as-is", "warm"],
)
def test_prepare_unmappable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: CachePolicy,
    info: CacheInfo,
) -> None:
    # A FUSE file served with direct IO refuses a shared map with ENODEV.
    paths = [_file(tmp_path, 8192, f"f{i}") for i in range(2)]
    _fail_mmap(monkeypatch, errno.ENODEV)
    assert prepare(policy, paths, clock=FakeClock()).cache == info


def test_prepare_mixed_unmappable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The unmappable file's pages stay in the denominator, so a cached f0 and an
    # ENODEV f1 measure 50.0, not 100.0, and warm cannot pass.
    paths = [_file(tmp_path, 8192, f"f{i}") for i in range(2)]
    real_mmap = cache._libc.mmap

    def mmap_f1_enodev(
        addr: None, length: int, prot: int, flags: int, fd: int, off: int
    ) -> int | None:
        if not os.path.samestat(os.fstat(fd), os.stat(paths[1])):
            return real_mmap(addr, length, prot, flags, fd, off)  # type: ignore[no-any-return]
        ctypes.set_errno(errno.ENODEV)
        return cache._MAP_FAILED

    monkeypatch.setattr(cache._libc, "mmap", mmap_f1_enodev)
    measured = prepare(CachePolicy.AS_IS, paths).cache
    assert measured.residency_before_pct == 50.0
    with pytest.raises(CachePolicyUnmet) as caught:
        revalidate(prepare(CachePolicy.WARM, paths).cache, measured, paths, [8192] * 2)
    assert caught.value.kind is ErrorKind.CACHE_NOT_WARM
    assert caught.value.message == (
        "residency_before_pct=50.0 after every preparation on the node: the target "
        f"serves {tmp_path}/f1 with direct IO (mmap gave ENODEV), so no page stays "
        "cached"
    )


def _warm_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pages: tuple[int, int]
) -> str:
    monkeypatch.setattr(cache, "_resident_bytes", lambda path: pages)
    paths = [_file(tmp_path, 8192, f"f{i}") for i in range(2)]
    prepared = prepare(CachePolicy.WARM, paths).cache
    with pytest.raises(CachePolicyUnmet) as caught:
        revalidate(prepared, prepare(CachePolicy.AS_IS, paths).cache, paths, [8192] * 2)
    assert caught.value.kind is ErrorKind.CACHE_NOT_WARM
    return caught.value.message


def test_prepare_warm_dropped_on_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _warm_message(tmp_path, monkeypatch, (0, 2)) == (
        "residency_before_pct=0.0 after every preparation on the node: the target "
        "dropped every cached page when the file was opened again, as FUSE does "
        "without keep_cache, so no phase can start warm here"
    )


@pytest.mark.parametrize(
    ("pages", "pct"), [((1, 2), "50.0"), ((1, 200), "0.5")], ids=["half", "tiny"]
)
def test_prepare_warm_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pages: tuple[int, int], pct: str
) -> None:
    assert _warm_message(tmp_path, monkeypatch, pages) == (
        f"residency_before_pct={pct} after every preparation on the node, below the "
        "warm floor of 99.0"
    )


def _fd_name(fd: int) -> str:
    return Path(os.readlink(f"/proc/self/fd/{fd}")).name


def _byte_files(tmp_path: Path, dirs: str, per_dir: int) -> list[str]:
    paths = []
    for d in dirs:
        (tmp_path / d).mkdir()
        for i in range(per_dir):
            (tmp_path / d / str(i)).write_bytes(b"\x01")
            paths.append(str(tmp_path / d / str(i)))
    return paths


@pytest.mark.parametrize("policy", [CachePolicy.AS_IS, CachePolicy.WARM])
@pytest.mark.parametrize(("files", "sampled"), [(50, 50), (200, 64)])
def test_residency_is_measured_on_a_seeded_sample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    policy: CachePolicy,
    files: int,
    sampled: int,
) -> None:
    """With `SAMPLE_FILES` at 64, `prepare` measures each of 50 files, and of 200
    files a seeded sample of 64 that reaches the last ones, the same sample on
    each preparation."""
    monkeypatch.setattr(cache, "SAMPLE_FILES", 64)
    paths = _byte_files(tmp_path, "a", files)
    measured: list[str] = []
    _threaded(monkeypatch)

    def resident(path: str) -> tuple[int, int]:
        time.sleep(0)
        measured.append(path)
        return 1, 1

    monkeypatch.setattr(cache, "_resident_bytes", resident)
    info = prepare(policy, paths).cache
    first = list(measured)
    measured.clear()
    prepare(policy, paths)

    # pmap spreads the calls over threads, so only the set of sampled paths is fixed.
    assert (info.sample_files, len(set(first)), sorted(measured)) == (
        sampled,
        sampled,
        sorted(first),
    )
    assert max(map(paths.index, first)) >= files - 4


def _stub_mincore(
    monkeypatch: pytest.MonkeyPatch, pages: Callable[[str], tuple[int, int]]
) -> None:
    monkeypatch.setattr(cache, "_resident_bytes", pages)
    monkeypatch.setattr(cache, "_unobservable", lambda path, fowner, overflow: None)
    monkeypatch.setattr(cache, "_unmappable", lambda path: False)


@pytest.mark.parametrize("policy", [CachePolicy.AS_IS, CachePolicy.COLD])
@pytest.mark.parametrize(
    ("files", "large", "small", "residency", "sampled"),
    [
        # One fully resident file of 4,080 spacings of 256 pages among 4,096 cold
        # one-page files, 2^20 pages in all, which a uniform seed-0 draw of 4,096 of
        # these 4,097 files leaves out. The other 16 positions fall on 16 small files.
        pytest.param(
            4097,
            {681: (4080 * 256, 4080 * 256)},
            (0, 1),
            100 * 4080 / 4096,
            17,
            id="one",
        ),
        # Five files of 768 spacings of 128 pages, each 9,830 of 98,304 pages
        # resident, among 4,096 cold 8-page files: 49,150 resident of 2^19 pages, and
        # the other 256 positions fall on 256 small files.
        pytest.param(
            4101,
            dict.fromkeys([17, 1000, 2048, 3000, 4100], (9830, 98_304)),
            (0, 8),
            100 * 49_150 / 524_288,
            261,
            id="five",
        ),
    ],
)
def test_large_files_count_the_positions_they_hold(
    monkeypatch: pytest.MonkeyPatch,
    policy: CachePolicy,
    files: int,
    large: dict[int, tuple[int, int]],
    small: tuple[int, int],
    residency: float,
    sampled: int,
) -> None:
    """A file of at least 1/4,096 of the bytes is always measured and counts its
    resident fraction once per position it holds, so with the sampled small files
    cold, large files of whole spacings give the exact residency, which fails the
    cold limit. `as-is` takes the sizes as given, as the measuring rank does, and
    `cold` takes them from its fadvise pass."""
    paths = [f"f{i}" for i in range(files)]
    pages = {p: large.get(i, small) for i, p in enumerate(paths)}
    sizes = [pages[p][1] * mmap.PAGESIZE for p in paths]
    _stub_mincore(monkeypatch, pages.__getitem__)
    dropped = {p: (size, None) for p, size in zip(paths, sizes)}
    monkeypatch.setattr(cache, "fadvise_dontneed", dropped.__getitem__)
    given = sizes if policy is CachePolicy.AS_IS else None
    clock = FakeClock()

    measured = prepare(
        policy, paths, sizes=given, clock=clock, sleep=_sleeper(clock, [])
    ).cache
    cold = CacheInfo(policy="cold", drop_method="fadvise", residency_before_pct=0.0)
    with pytest.raises(CachePolicyUnmet) as caught:
        revalidate(cold, measured, paths, sizes)

    assert (measured.residency_before_pct, measured.sample_files) == (
        residency,
        sampled,
    )
    assert caught.value.kind is ErrorKind.CACHE_NOT_COLD


@pytest.mark.parametrize(
    ("small", "medium"),
    [
        pytest.param(800_000, 100, marks=pytest.mark.integration),
        pytest.param(800_000, 200, marks=pytest.mark.integration),
        pytest.param(800_000, 400, marks=pytest.mark.integration),
        pytest.param(100_000, 100, marks=pytest.mark.integration),
    ],
)
def test_resident_files_just_under_one_spacing_fail_cold(
    monkeypatch: pytest.MonkeyPatch, small: int, medium: int
) -> None:
    """Resident files each just under 1/4,096 of the bytes, the largest a file can
    be and still be left out, among many cold 32 KiB files, hold 2.4 to 9.8 percent
    of the pages and fail the cold limit in at least 199 of 200 placements. Each
    placement measures 4,096 sampled files, so the 100,000-file case takes about
    6 s on CI and the 800,000-file cases about 12 s each, and every case runs with
    the integration tests."""
    pages = small * 8 // (4096 - medium) - 1
    files = small + medium
    paths = [str(i) for i in range(files)]
    sizes = [8 * mmap.PAGESIZE] * files
    resident: set[str] = set()
    _stub_mincore(
        monkeypatch, lambda p: (pages * (p in resident), sizes[int(p)] // mmap.PAGESIZE)
    )
    passed = 0
    for seed in range(200):
        picks = random.Random(seed).sample(range(files), medium)
        resident = {paths[i] for i in picks}
        for i in picks:
            sizes[i] = pages * mmap.PAGESIZE
        pct = prepare(CachePolicy.AS_IS, paths, sizes=sizes).cache.residency_before_pct
        assert pct is not None
        passed += pct <= cache.COLD_MAX_PCT
        for i in picks:
            sizes[i] = 8 * mmap.PAGESIZE
    assert passed <= 1


def test_a_file_of_one_spacing_is_always_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 2-byte file among 8,190 1-byte files holds exactly 1/4,096 of the 8,192
    bytes, so one of the evenly spaced positions falls in it wherever it lies."""
    measured: list[str] = []

    def resident(path: str) -> tuple[int, int]:
        measured.append(path)
        return 0, 1

    _stub_mincore(monkeypatch, resident)
    missed = []
    for at in [*range(0, 8191, 397), 8190]:
        sizes = [1] * 8191
        sizes[at] = 2
        paths = [str(i) for i in range(8191)]
        measured.clear()
        prepare(CachePolicy.AS_IS, paths, sizes=sizes)
        if str(at) not in measured:
            missed.append(at)
    assert missed == []


@pytest.mark.parametrize(
    "populations",
    [
        pytest.param(
            [[3 if i == at else 1 for i in range(8191)] for at in range(0, 8191, 397)],
            id="a-file-of-1.5-spacings",
        ),
        pytest.param([[16 * 1024, 16 * 1024, 96 * 1024] * 2048], id="mixed-sizes"),
    ],
)
def test_fully_resident_files_read_100(
    monkeypatch: pytest.MonkeyPatch, populations: list[list[int]]
) -> None:
    """Each position counts the resident fraction of the file under it, so files that
    are all fully resident read exactly 100 and hold the warm floor wherever the
    start falls. A 3-byte file among 8,190 1-byte files holds one position or two
    as it moves, and the seeded start puts both positions of each run of two
    16 KiB files and one 96 KiB file in the 96 KiB file."""
    _stub_mincore(monkeypatch, lambda path: (1, 1))
    warm = CacheInfo(policy="warm", drop_method="none", residency_before_pct=100.0)
    got = []
    for sizes in populations:
        paths = [str(i) for i in range(len(sizes))]
        measured = prepare(CachePolicy.AS_IS, paths, sizes=sizes).cache
        got.append(revalidate(warm, measured, paths, sizes).residency_before_pct)
    assert got == [100.0] * len(populations)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("seed", "size", "p"),
    [
        pytest.param(0, lambda rng: 32 * 1024, 0.3, id="32KiB"),
        pytest.param(
            1,
            lambda rng: round(rng.lognormvariate(math.log(32 * 1024), 1.0)),
            0.3,
            id="lognormal",
        ),
        pytest.param(
            2, lambda rng: round(4096 * rng.paretovariate(1.2)), 0.05, id="pareto"
        ),
    ],
)
def test_sample_error_stays_under_its_bound(
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
    size: Callable[[random.Random], int],
    p: float,
) -> None:
    """Over 400 placements of whole resident files among 20,000, each a seeded
    shuffle whose files are resident in order until they hold p of the bytes, the
    root-mean-square error of the estimate stays under the standard error of 4,096
    independent positions, 100 * sqrt(p * (1 - p) / 4096) percent points. The sizes
    are 32 KiB, lognormal with a median of 32 KiB, or Pareto from 4 KiB. Each case
    runs 400 preparations of 20,000 files, about 4 s, so the cases run with the
    integration tests."""
    rng = random.Random(seed)
    sizes = [size(rng) for _ in range(20_000)]
    paths = [str(i) for i in range(len(sizes))]
    total = sum(sizes)
    resident: set[str] = set()
    _stub_mincore(monkeypatch, lambda path: (1, 1) if path in resident else (0, 1))
    squares = 0.0
    for placement in range(400):
        order = list(range(len(sizes)))
        random.Random(placement).shuffle(order)
        resident.clear()
        held = 0
        for i in order:
            if held >= p * total:
                break
            resident.add(paths[i])
            held += sizes[i]
        pct = prepare(CachePolicy.AS_IS, paths, sizes=sizes).cache.residency_before_pct
        assert pct is not None
        squares += (pct - 100 * held / total) ** 2
    assert math.sqrt(squares / 400) <= 100 * math.sqrt(p * (1 - p) / 4096)


def test_more_than_4096_empty_files_hold_no_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_mincore(monkeypatch, lambda path: (0, 0))
    paths = [f"f{i}" for i in range(5000)]
    info = prepare(CachePolicy.AS_IS, paths, sizes=[0] * 5000).cache
    assert (info.residency_before_pct, info.sample_files) == (0.0, 0)


def test_warm_shortfall_names_a_large_unmappable_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The warm message names the file the kernel will not map shared, though a
    uniform draw of 4,096 of the 4,097 files leaves it out, because it is large."""
    paths = [f"f{i}" for i in range(4097)]
    sizes = [2**30 if i == 681 else 4096 for i in range(4097)]
    monkeypatch.setattr(cache, "_unmappable", lambda path: path == "f681")
    warm = CacheInfo(policy="warm", drop_method="none", residency_before_pct=100.0)
    measured = CacheInfo(policy="as-is", drop_method="none", residency_before_pct=50.0)
    with pytest.raises(CachePolicyUnmet) as caught:
        revalidate(warm, measured, paths, sizes)
    assert caught.value.message == (
        "residency_before_pct=50.0 after every preparation on the node: the target "
        "serves f681 with direct IO (mmap gave ENODEV), so no page stays cached"
    )


def test_warm_shortfall_stat_fault_is_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stat of a sampled file that raises EIO while a warm shortfall is worded
    fails with kind `io_error` naming the stat, not with an `OSError` that would
    read as a bug of the scenario."""
    path = _file(tmp_path, 4096)
    real = os.stat

    def stat(p: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if p == path:
            raise OSError(errno.EIO, os.strerror(errno.EIO), p)
        return real(p, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    warm = CacheInfo(policy="warm", drop_method="none", residency_before_pct=100.0)
    measured = CacheInfo(policy="as-is", drop_method="none", residency_before_pct=50.0)
    with pytest.raises(IoError) as caught:
        revalidate(warm, measured, [path], [4096])
    assert (caught.value.kind, caught.value.message) == (
        ErrorKind.IO_ERROR,
        f"warm preparation: stat of {path} raised EIO",
    )


@pytest.mark.usefixtures("real_syncfs")
def test_sync_names_a_directory_it_cannot_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An open of a written file's directory for its `syncfs` that raises EACCES
    fails the sync with kind `io_error` naming the open and the directory."""
    path = _file(tmp_path, 4096)
    real = os.open

    def opens(p: Any, *args: Any, **kwargs: Any) -> int:
        if p == str(tmp_path):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), p)
        return real(p, *args, **kwargs)

    monkeypatch.setattr(os, "open", opens)
    with pytest.raises(IoError) as caught:
        cache.sync_filesystems([path], None, lambda fault: None)
    assert (caught.value.kind, caught.value.message) == (
        ErrorKind.IO_ERROR,
        f"open of {tmp_path} raised EACCES",
    )


@pytest.mark.parametrize("policy", list(CachePolicy))
def test_prepare_returns_each_file_size(tmp_path: Path, policy: CachePolicy) -> None:
    paths = [_file(tmp_path, n, f"f{n}") for n in (0, 1, 8192)]
    clock = FakeClock()
    prepared = prepare(policy, paths, clock=clock, sleep=_sleeper(clock, []))
    assert prepared.sizes == [0, 1, 8192]


@pytest.mark.usefixtures("real_syncfs")
def test_sync_then_cold_open_each_file_once_and_stat_one_path_per_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "SAMPLE_FILES", 64)
    paths = _byte_files(tmp_path, "ab", 50)
    real_stat = os.stat
    stats: list[str] = []

    def stat(path: str, *args: Any, **kwargs: Any) -> os.stat_result:
        stats.append(path)
        st = real_stat(path, *args, **kwargs)
        dev = 2 if Path(path).name == "b" else 1
        return os.stat_result((*st[:2], dev, *st[3:10]))

    calls: list[str] = []

    def syncfs(fd: int) -> int:
        calls.append("syncfs " + _fd_name(fd))
        return 0

    monkeypatch.setattr(os, "stat", stat)
    monkeypatch.setattr(cache._libc, "syncfs", syncfs)
    monkeypatch.setattr(os, "fsync", lambda fd: calls.append("fsync"))
    monkeypatch.setattr(os, "posix_fadvise", lambda *args: calls.append("fadvise"))
    monkeypatch.setattr(cache, "_resident_bytes", lambda path: (0, 1))
    cache.sync_filesystems(paths, None, lambda fault: None)
    info = prepare(CachePolicy.COLD, paths, clock=FakeClock()).cache

    assert calls == ["syncfs a", "syncfs b"] + ["fadvise"] * 100
    # The two directories for the sync, and the sample for its ownership check.
    assert len(stats) == 2 + 64
    assert info == CacheInfo(
        policy="cold",
        drop_method="fadvise",
        residency_before_pct=0.0,
        cold_after_ns=0,
        sample_files=64,
        first_pass_ns=0,
    )


@pytest.mark.usefixtures("real_syncfs")
def test_sync_names_the_mount_that_holds_a_file_in_a_mount_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A written file directly in a mount root is synced on that mount, not on the
    filesystem of the mount point's parent."""
    shm = Path("/dev/shm")
    if not shm.is_dir() or shm.stat().st_dev == shm.parent.stat().st_dev:
        pytest.skip("needs /dev/shm on another mount than /dev")
    synced: list[int] = []

    def syncfs(fd: int) -> int:
        synced.append(os.fstat(fd).st_dev)
        return 0

    monkeypatch.setattr(cache._libc, "syncfs", syncfs)
    with tempfile.NamedTemporaryFile(dir=shm) as f:
        cache.sync_filesystems([f.name], None, lambda fault: None)

    assert synced == [shm.stat().st_dev]


@pytest.mark.usefixtures("real_syncfs")
def test_sync_runs_only_the_cursors_filesystem_through_the_cursor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rank's share holds a file on its target's filesystem and one on another
    filesystem, as under a target list with two filesystems on one node. The
    `syncfs` of the target's filesystem goes through the cursor that the baseline
    opened, and that of the other filesystem through an fd of its own, since the
    cursor's `syncfs` would sync only the target's filesystem."""
    shm = Path("/dev/shm")
    if not shm.is_dir() or shm.stat().st_dev == tmp_path.stat().st_dev:
        pytest.skip("needs /dev/shm on another filesystem than the temp dir")
    synced: list[tuple[int, int]] = []

    def syncfs(fd: int) -> int:
        synced.append((fd, os.fstat(fd).st_dev))
        return 0

    monkeypatch.setattr(cache._libc, "syncfs", syncfs)
    own = _file(tmp_path, 4096)
    cursor, prior = cache.baseline_sync(str(tmp_path))
    assert cursor is not None
    try:
        with tempfile.NamedTemporaryFile(dir=shm) as f:
            cache.sync_filesystems([own, f.name], cursor, lambda fault: None)
    finally:
        os.close(cursor.fd)

    assert (prior, [(fd == cursor.fd, dev) for fd, dev in synced]) == (
        None,
        [
            (True, tmp_path.stat().st_dev),
            (True, tmp_path.stat().st_dev),
            (False, shm.stat().st_dev),
        ],
    )


def _cold_sizes(path: str) -> Sequence[int | None]:
    """Sync the filesystem of `path`, then prepare it `cold`, as the runner does,
    and return its size."""
    cache.sync_filesystems([path], None, lambda fault: None)
    return prepare(CachePolicy.COLD, [path], clock=FakeClock()).sizes


_FIRST_LOOKUPS: dict[str, Callable[[str], Sequence[int | None]]] = {
    "cold": _cold_sizes,
    "warm": lambda p: prepare(CachePolicy.WARM, [p]).sizes,
    "as-is": lambda p: prism_bench.runner._stat_sizes([p])[0],
}


@pytest.mark.parametrize("first", list(_FIRST_LOOKUPS))
@pytest.mark.parametrize("stale", ["a", "a/b", "a/b/f.bin"])
@pytest.mark.usefixtures("real_syncfs")
def test_preparation_finds_a_name_hidden_by_a_negative_lookup(
    first: str, stale: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that another node created, under a name this node's NFS client still
    holds a negative lookup of, is prepared under every policy: the sync's stat of
    its directory before `cold`, the pass's open under `cold` and `warm`, and the
    stat under `as-is` each list their way to it."""
    (tmp_path / "a" / "b").mkdir(parents=True)
    path = _file(tmp_path / "a" / "b", 4096)
    monkeypatch.setattr(cache._libc, "syncfs", lambda fd: 0)
    monkeypatch.setattr(cache, "_resident_bytes", lambda path: (0, 1))
    hidden = stale_lookups(monkeypatch, tmp_path / stale)

    assert (_FIRST_LOOKUPS[first](path), hidden) == ([4096], set())


def test_unlistable_directory_leaves_the_file_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stat's ENOENT counts as missing when the parent listing gives EACCES.
    No directory above it is listed, since only an ENOENT of the listing walks up."""
    (tmp_path / "a" / "b").mkdir(parents=True)
    path = _file(tmp_path / "a" / "b", 4096)
    stale_lookups(monkeypatch, path)
    hidden_scan = os.scandir
    scanned: list[str] = []

    def scandir(directory: Any = os.curdir) -> Any:
        scanned.append(str(directory))
        if str(directory) == str(tmp_path / "a" / "b"):
            raise PermissionError(errno.EACCES, "planted", str(directory))
        return hidden_scan(directory)

    monkeypatch.setattr(os, "scandir", scandir)

    assert (prism_bench.runner._stat_sizes([path]), scanned) == (
        ([None], None, {path: f"stat of {path} raised ENOENT"}),
        [str(tmp_path / "a" / "b")],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_sync_skips_a_missing_directory_after_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sync skips a file whose directory exists on no node after one listing
    of the directory's parent."""
    gone = tmp_path / "gone"
    real = os.scandir
    scanned: list[str] = []

    def scandir(directory: str) -> Any:
        scanned.append(directory)
        return real(directory)

    monkeypatch.setattr(os, "scandir", scandir)
    kept: list[Fault] = []
    absent = cache.sync_filesystems([f"{gone}/f.bin"], None, kept.append)

    assert (absent, kept, scanned) == (
        {str(gone): Fault("stat", "ENOENT", str(gone))},
        [],
        [str(tmp_path)],
    )


@pytest.mark.usefixtures("real_syncfs")
def test_sync_raises_when_directory_stat_returns_estale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ESTALE at the stat of a file's directory fails the sync and counts
    nothing as missing."""
    directory = tmp_path / "dir"
    directory.mkdir()
    path = _file(directory, 1)
    real = os.stat

    def stat(p: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if p == str(directory):
            raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), p)
        return real(p, *args, **kwargs)

    monkeypatch.setattr(os, "stat", stat)
    kept: list[Fault] = []
    absent: dict[str, Fault] | None = None
    with pytest.raises(IoError) as caught:
        absent = cache.sync_filesystems([path], None, kept.append)
    assert (caught.value.kind.value, caught.value.message, absent, kept) == (
        "io_error",
        f"stat of {directory} raised ESTALE",
        None,
        [],
    )


@pytest.mark.parametrize("missing_dir", [True, False], ids=["directory", "file"])
@pytest.mark.usefixtures("real_syncfs")
def test_sync_skips_missing_paths_and_keeps_its_writeback_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_dir: bool
) -> None:
    """Writeback skips an absent directory or file and retains a failed syncfs."""
    gone = str(tmp_path / "gone" / "f" if missing_dir else tmp_path / "gone")
    own = _file(tmp_path, 4096)
    kept: list[Fault] = []
    synced: list[bool] = []

    def syncfs(fd: int) -> int:
        ctypes.set_errno(errno.EIO)
        return -1

    def fsync(fd: int) -> None:
        synced.append(os.fstat(fd).st_ino == os.stat(own).st_ino)

    monkeypatch.setattr(cache._libc, "syncfs", syncfs)
    monkeypatch.setattr(os, "fsync", fsync)
    cache.sync_filesystems([gone] if missing_dir else [gone, own], None, kept.append)

    if missing_dir:
        assert (kept, synced) == ([], [])
    else:
        assert (kept, synced) == ([Fault("syncfs", "EIO", str(tmp_path))], [True])


@pytest.mark.parametrize("fail", [False, True], ids=["syncfs-ok", "syncfs-eio"])
@pytest.mark.usefixtures("real_syncfs")
def test_sync_writes_back_existing_files_on_both_sides_of_a_missing_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    """A missing parent leaves both surviving files eligible for writeback."""
    first, gone, second = tmp_path / "first", tmp_path / "gone", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    first_file, second_file = _file(first, 4096), _file(second, 4096)
    kept: list[Fault] = []
    opened: list[str] = []
    synced: list[str] = []
    fsynced: list[str] = []
    real_open = os.open

    def track_open(path: str, flags: int) -> int:
        opened.append(path)
        return real_open(path, flags)

    def syncfs(fd: int) -> int:
        synced.append(os.readlink(f"/proc/self/fd/{fd}"))
        if fail:
            ctypes.set_errno(errno.EIO)
            return -1
        return 0

    def fsync(fd: int) -> None:
        fsynced.append(os.readlink(f"/proc/self/fd/{fd}"))

    monkeypatch.setattr(os, "open", track_open)
    monkeypatch.setattr(cache._libc, "syncfs", syncfs)
    monkeypatch.setattr(os, "fsync", fsync)
    absent = cache.sync_filesystems(
        [first_file, str(gone / "f.bin"), second_file], None, kept.append
    )

    assert absent == {str(gone): Fault("stat", "ENOENT", str(gone))}
    assert synced == [str(second)]
    if fail:
        assert (kept, fsynced, opened) == (
            [Fault("syncfs", "EIO", str(second))],
            [first_file, second_file],
            [str(second), first_file, second_file],
        )
    else:
        assert (kept, fsynced, opened) == ([], [], [str(second)])


def _sleeper(clock: FakeClock, sleeps: list[float]) -> Callable[[float], None]:
    """Return a `sleep` that appends each wait to `sleeps` and advances `clock`."""

    def sleep(s: float) -> None:
        sleeps.append(s)
        clock.advance(round(s * 10**9))

    return sleep


def _residency_drops_on(
    monkeypatch: pytest.MonkeyPatch,
    nth: int | None,
    clock: FakeClock,
    advise_ns: Callable[[int], int],
) -> None:
    """Make one file 1.5 percent resident until its `nth` fadvise, or for ever when
    `nth` is None, and 0.0 after, as on a client that holds written pages a while.
    The k-th fadvise, from 1, advances `clock` by `advise_ns(k)`."""
    advised: list[int] = []

    def fadvise(*args: object) -> None:
        advised.append(1)
        clock.advance(advise_ns(len(advised)))

    def resident(path: str) -> tuple[int, int]:
        return (0, 200) if nth is not None and len(advised) >= nth else (3, 200)

    monkeypatch.setattr(os, "posix_fadvise", fadvise)
    monkeypatch.setattr(cache, "_resident_bytes", resident)


@pytest.mark.parametrize("late", [False, True], ids=["first-pass", "retry"])
def test_cold_retry_visits_only_files_that_passes_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late: bool
) -> None:
    """A cold retry opens and measures the existing file again and skips the miss."""
    path, gone = _file(tmp_path, 4096), str(tmp_path / "gone")
    clock, sleeps = FakeClock(), list[float]()
    if late:
        Path(gone).write_bytes(b"x" * 4096)
    _residency_drops_on(monkeypatch, 3 if late else 2, clock, lambda _: 0)
    resident = cache._resident_bytes
    opened: list[str] = []
    measured: list[str] = []

    def visit(p: str | Path, flags: int = os.O_RDONLY) -> int | Fault:
        opened.append(str(p))
        return open_fd(p, flags)

    def measure(p: str) -> tuple[int, int] | Fault:
        measured.append(p)
        return resident(p)

    advance = _sleeper(clock, sleeps)

    def sleep(seconds: float) -> None:
        if late:
            Path(gone).unlink()
        advance(seconds)

    monkeypatch.setattr(cache, "open_fd", visit)
    monkeypatch.setattr(cache, "_resident_bytes", measure)
    prepared = prepare(CachePolicy.COLD, [gone, path], clock=clock, sleep=sleep)

    assert (opened, measured, sleeps) == (
        [gone, path, gone, path] if late else [gone, path, path],
        [gone, path, path] if late else [path, path],
        [0.25],
    )
    assert prepared.sizes == [None, 4096]
    assert (
        prepared.cache.residency_before_pct,
        prepared.cache.sample_files,
        prepared.cache.cold_after_ns,
    ) == (0.0, 1, 250_000_000)


def test_cold_retries_until_the_drop_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A clock that starts away from 0, so cold_after_ns must count from the first
    # fadvise and not from the clock's origin. Each fadvise takes 2 s.
    clock, sleeps = FakeClock(start_ns=5 * 10**9), list[float]()
    _residency_drops_on(monkeypatch, 3, clock, lambda k: 2 * 10**9)
    sleep = _sleeper(clock, sleeps)

    info = prepare(
        CachePolicy.COLD, [_file(tmp_path, 4096)], clock=clock, sleep=sleep
    ).cache
    assert (info, sleeps) == (
        CacheInfo(
            policy="cold",
            drop_method="fadvise",
            residency_before_pct=0.0,
            cold_after_ns=6_750_000_000,
            sample_files=1,
            first_pass_ns=2_000_000_000,
        ),
        [0.25, 0.5],
    )


def test_cold_gives_up_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A first pass of 40 s, longer than the deadline, still gets every retry.
    clock, sleeps = FakeClock(start_ns=5 * 10**9), list[float]()
    _residency_drops_on(monkeypatch, None, clock, lambda k: 40 * 10**9 * (k == 1))
    sleep = _sleeper(clock, sleeps)

    info = prepare(
        CachePolicy.COLD, [_file(tmp_path, 4096)], clock=clock, sleep=sleep
    ).cache
    # 0.25 + 0.5 + 1 + 2 + 6 * 4 = 27.75 s, and a retry after one more 4 s wait
    # would start past the 30 s cutoff. The residency stays above the cold limit,
    # which revalidate holds it to.
    assert (info, sleeps) == (
        CacheInfo(
            policy="cold",
            drop_method="fadvise",
            residency_before_pct=1.5,
            cold_after_ns=67_750_000_000,
            sample_files=1,
            first_pass_ns=40_000_000_000,
        ),
        [0.25, 0.5, 1.0, 2.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
    )


@pytest.mark.parametrize(
    ("pass_s", "late_s", "starts_s", "sleeps", "cold_after_ns"),
    [
        (
            1.0,
            0.0,
            [0.25, 1.75, 3.75, 6.75, 11.75, 16.75, 21.75, 26.75],
            [0.25, 0.5, 1.0, 2.0, 4.0, 4.0, 4.0, 4.0],
            28_750_000_000,
        ),
        (
            1.0,
            4.5,
            [4.75, 10.75, 17.25, 24.75],
            [0.25, 0.5, 1.0, 2.0, 4.0],
            35_250_000_000,
        ),
        (
            0.25,
            0.0,
            [0.25, 1.0, 2.25, 4.5, 8.75, 13.0, 17.25, 21.5, 25.75],
            [0.25, 0.5, 1.0, 2.0, 4.0, 4.0, 4.0, 4.0, 4.0],
            26_250_000_000,
        ),
        (1.0, 29.75, [], [0.25], 31_000_000_000),
    ],
    ids=["on-time", "late-wake", "wait-ends-at-cutoff", "wake-at-cutoff"],
)
def test_no_cold_retry_starts_at_or_after_the_cutoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pass_s: float,
    late_s: float,
    starts_s: list[float],
    sleeps: list[float],
    cold_after_ns: int,
) -> None:
    # Every pass takes pass_s and the residency stays above the cold limit. Each
    # sleep wakes late_s after the time asked, since time.sleep may wake late. The
    # retries start at starts_s after the first pass ended, and the cutoff is 30 s
    # after it.
    clock, starts, slept = FakeClock(start_ns=5 * 10**9), list[int](), list[float]()

    def fadvise(*args: object) -> None:
        starts.append(clock.now_ns())
        clock.advance(round(pass_s * 10**9))

    def sleep(s: float) -> None:
        slept.append(s)
        clock.advance(round((s + late_s) * 10**9))

    monkeypatch.setattr(os, "posix_fadvise", fadvise)
    monkeypatch.setattr(cache, "_resident_bytes", lambda path: (3, 200))
    info = prepare(
        CachePolicy.COLD, [_file(tmp_path, 4096)], clock=clock, sleep=sleep
    ).cache
    first_end = starts[0] + round(pass_s * 10**9)
    retries = [(t - first_end) / 10**9 for t in starts[1:]]
    assert (retries, slept, info.cold_after_ns) == (starts_s, sleeps, cold_after_ns)


@pytest.mark.parametrize("drops", [True, False], ids=["drops", "stays"])
def test_cold_retry_advises_every_file_and_measures_the_resident_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drops: bool
) -> None:
    # A resident sampled file stands for unsampled files that may hold pages too.
    # With 2 of 4 files sampled, seed 0 picks f1 and f3; f0 and f2 go unmeasured.
    monkeypatch.setattr(cache, "SAMPLE_FILES", 2)
    names = ["f0", "f1", "f2", "f3"]
    paths = [_file(tmp_path, 4096, name) for name in names]
    advised: list[str] = []
    measured: list[str] = []

    def fadvise(fd: int, *args: object) -> None:
        advised.append(_fd_name(fd))

    def resident(path: str) -> tuple[int, int]:
        measured.append(Path(path).name)
        # f3 keeps 10 of its 200 pages, 2.5 percent of 400, until its third fadvise.
        held = Path(path).name == "f3" and (not drops or advised.count("f3") < 3)
        return 10 if held else 0, 200

    monkeypatch.setattr(os, "posix_fadvise", fadvise)
    monkeypatch.setattr(cache, "_resident_bytes", resident)
    clock = FakeClock()
    sleep = _sleeper(clock, [])
    info = prepare(CachePolicy.COLD, paths, clock=clock, sleep=sleep).cache
    got = (info.residency_before_pct, info.cold_after_ns, advised, measured)
    if drops:
        assert got == (0.0, 750_000_000, names * 3, ["f1", "f3"] + ["f3"] * 2)
        return
    # The first pass and the 10 retries of test_cold_gives_up_at_the_deadline.
    assert got == (2.5, 27_750_000_000, names * 11, ["f1", "f3"] + ["f3"] * 10)


_NODE = "residency_before_pct={} after every preparation on the node, {}"


@pytest.mark.parametrize(
    ("policy", "drop_method", "pct", "error"),
    [
        ("cold", "hook", 1.0, None),
        (
            "cold",
            "fadvise",
            1.5,
            (
                ErrorKind.CACHE_NOT_COLD,
                _NODE.format(1.5, "above the cold limit of 1.0"),
            ),
        ),
        (
            "cold",
            "fadvise",
            None,
            (
                ErrorKind.CACHE_NOT_COLD,
                "cold needs residency, which mincore might not show: unowned",
            ),
        ),
        ("warm", "none", 99.0, None),
        (
            "warm",
            "none",
            98.5,
            (
                ErrorKind.CACHE_NOT_WARM,
                _NODE.format(98.5, "below the warm floor of 99.0"),
            ),
        ),
    ],
    ids=["cold-1.0", "cold-1.5", "cold-unknown", "warm-99.0", "warm-98.5"],
)
def test_revalidate_holds_the_later_residency_to_the_limit(
    tmp_path: Path,
    policy: Literal["cold", "warm"],
    drop_method: DropMethod,
    pct: float | None,
    error: tuple[ErrorKind, str] | None,
) -> None:
    # The share's own residency of 50.0 misses both limits and counts for nothing.
    prepared = CacheInfo(
        policy=policy,
        drop_method=drop_method,
        residency_before_pct=50.0,
        sample_files=25,
        first_pass_ns=7,
    )
    measured = CacheInfo(
        policy="as-is",
        drop_method="none",
        residency_before_pct=pct,
        residency_unknown=None if pct is not None else "unowned",
        sample_files=None if pct is None else 100,
    )
    paths = [_file(tmp_path, 4096)]
    if error is None:
        assert revalidate(prepared, measured, paths, [4096]) == CacheInfo(
            policy=policy,
            drop_method=drop_method,
            residency_before_pct=pct,
            sample_files=100,
            first_pass_ns=7,
        )
        return
    with pytest.raises(CachePolicyUnmet) as caught:
        revalidate(prepared, measured, paths, [4096])
    assert (caught.value.kind, caught.value.message) == error


def test_revalidate_requires_warm_residency_only_for_nonzero_bytes(
    tmp_path: Path,
) -> None:
    """A node at 0.0 passes when its files hold no bytes and fails with one byte.
    Unknown residency fails even when the files hold no bytes."""
    warm = CacheInfo(policy="warm", drop_method="none", residency_before_pct=0.0)
    measured = CacheInfo(
        policy="as-is", drop_method="none", residency_before_pct=0.0, sample_files=1
    )
    assert revalidate(warm, measured, [_file(tmp_path, 0)], [0]) == CacheInfo(
        policy="warm", drop_method="none", residency_before_pct=0.0, sample_files=1
    )
    with pytest.raises(CachePolicyUnmet) as caught:
        revalidate(warm, measured, [_file(tmp_path, 1)], [1])
    assert caught.value.kind == ErrorKind.CACHE_NOT_WARM
    unknown = CacheInfo(
        policy="as-is",
        drop_method="none",
        residency_before_pct=None,
        residency_unknown="unowned",
    )
    with pytest.raises(CachePolicyUnmet) as caught:
        revalidate(warm, unknown, [_file(tmp_path, 0)], [0])
    assert (caught.value.kind, caught.value.message) == (
        "cache_not_warm",
        "warm needs residency, which mincore might not show: unowned",
    )


def test_drop_hook_is_argv(capfd: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(CachePolicyUnmet) as caught:
        run_drop_hook(["false"])
    assert (caught.value.kind, caught.value.message) == (
        ErrorKind.CACHE_NOT_COLD,
        "drop hook ['false'] failed with exit=1",
    )

    run_drop_hook(["echo", "hi"])
    assert capfd.readouterr() == ("", "hi\n")

    with pytest.raises(TypeError):
        run_drop_hook("true")


def test_a_drop_hook_that_hangs_fails_by_its_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A drop hook still running at its bound, 0.3 s here, is killed and fails the
    phase as one that exits nonzero does, where an unbounded wait would see its
    30 s sleep exit 0."""
    monkeypatch.setattr(cache, "DROP_HOOK_S", 0.3)
    with pytest.raises(CachePolicyUnmet) as caught:
        run_drop_hook(["sleep", "30"])
    assert (caught.value.kind, caught.value.message) == (
        ErrorKind.CACHE_NOT_COLD,
        "drop hook ['sleep', '30'] did not exit within 0.3 s",
    )


@pytest.mark.parametrize("lead", [False, True], ids=["alone", "after-owned"])
@pytest.mark.parametrize(
    ("policy", "kind"),
    [
        (CachePolicy.AS_IS, None),
        (CachePolicy.COLD, ErrorKind.CACHE_NOT_COLD),
        (CachePolicy.WARM, ErrorKind.CACHE_NOT_WARM),
    ],
    ids=["as-is", "cold", "warm"],
)
def test_unobservable_residency(
    tmp_path: Path, policy: CachePolicy, kind: ErrorKind | None, lead: bool
) -> None:
    # Linux reports every page of a file the caller neither owns nor may write as
    # resident, so /etc/passwd would measure 100.0 even with no page cached.
    uid = os.geteuid()
    if uid == 0:
        pytest.skip("root owns /etc/passwd")
    paths = [_file(tmp_path, 4096)] * lead + ["/etc/passwd"]
    reason = f"uid {uid} neither owns nor may write /etc/passwd, and lacks CAP_FOWNER over it"
    if kind is None:
        assert prepare(policy, paths).cache == CacheInfo(
            policy="as-is",
            drop_method="none",
            residency_before_pct=None,
            residency_unknown=reason,
        )
        return
    with pytest.raises(CachePolicyUnmet) as caught:
        prepare(policy, paths)
    assert (caught.value.kind, caught.value.kind.exit_code) == (kind, 3)
    assert caught.value.message == (
        f"{policy.value} needs residency, which mincore might not show: {reason}"
    )


def test_writable_file_of_another_owner_is_observable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # mincore shows residency to a caller that may write the file, owner or not.
    path = _file(tmp_path, 4096)
    monkeypatch.setattr(os, "geteuid", lambda: os.stat(path).st_uid + 1)
    assert prepare(CachePolicy.AS_IS, [path]).cache.residency_before_pct == 100.0


ALL_IDS = "0 0 4294967295"


@pytest.mark.parametrize(
    ("capeff", "uid_map", "gid_map", "overflowuid", "observable"),
    [
        ("0000000000000008", ALL_IDS, ALL_IDS, "65534", True),
        ("000001fffffffff7", ALL_IDS, ALL_IDS, "65534", False),
        ("0000000000000008", "0 0 {uid}", ALL_IDS, "65534", False),
        ("0000000000000008", ALL_IDS, "0 0 {gid}", "65534", False),
        ("0000000000000008", ALL_IDS, ALL_IDS, "{uid}", False),
        ("0000000000000008", "{uid} 100000 1", ALL_IDS, "65534", True),
        ("0000000000000008", "100000 {uid} 1", ALL_IDS, "65534", False),
    ],
    ids=[
        "fowner",
        "all-but-fowner",
        "owner-unmapped",
        "group-unmapped",
        "overflow",
        "owner-mapped-inside",
        "owner-only-outside",
    ],
)
def test_cap_fowner_observes_unowned_read_only_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capeff: str,
    uid_map: str,
    gid_map: str,
    overflowuid: str,
    observable: bool,
) -> None:
    # CAP_FOWNER lets mincore show residency, as for root on a read-only mount, but
    # only over a file whose owner and group are mapped in the user namespace. stat
    # shows an unmapped owner as the overflow id.
    if os.geteuid() == 0:
        pytest.skip("root may write a read-only file")
    path = _file(tmp_path, 4096)
    os.chmod(path, 0o444)
    st = os.stat(path)
    ids = {"uid": st.st_uid, "gid": st.st_gid}
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "sys/kernel").mkdir(parents=True)
    (proc / "self/status").write_text(f"Name:\tpython\nCapEff:\t{capeff}\n")
    (proc / "self/uid_map").write_text(f"{uid_map.format(**ids)}\n")
    (proc / "self/gid_map").write_text(f"{gid_map.format(**ids)}\n")
    (proc / "sys/kernel/overflowuid").write_text(f"{overflowuid.format(**ids)}\n")
    (proc / "sys/kernel/overflowgid").write_text("65534\n")
    monkeypatch.setattr(cache, "_PROC", str(proc))
    monkeypatch.setattr(os, "geteuid", lambda: st.st_uid + 1)
    expected = (
        CacheInfo(
            policy="as-is",
            drop_method="none",
            residency_before_pct=100.0,
            sample_files=1,
        )
        if observable
        else CacheInfo(
            policy="as-is",
            drop_method="none",
            residency_before_pct=None,
            residency_unknown=f"uid {st.st_uid + 1} neither owns nor may write "
            f"{path}, and lacks CAP_FOWNER over it",
        )
    )
    assert prepare(CachePolicy.AS_IS, [path]).cache == expected


@pytest.mark.parametrize("writable", [True, False], ids=["writable", "read-only"])
def test_overflow_uid_owns_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, writable: bool
) -> None:
    # stat shows every uid with no mapping in the user namespace as the overflow uid,
    # so a file that shows this process's uid, when that uid is the overflow uid, may
    # belong to another user, and without CAP_FOWNER prepare measures it only when
    # this process may write it.
    if os.geteuid() == 0:
        pytest.skip("root may write a read-only file")
    path = _file(tmp_path, 4096)
    os.chmod(path, 0o644 if writable else 0o444)
    uid = os.stat(path).st_uid
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "sys/kernel").mkdir(parents=True)
    (proc / "self/status").write_text("Name:\tpython\nCapEff:\t0000000000000000\n")
    (proc / "sys/kernel/overflowuid").write_text(f"{uid}\n")
    monkeypatch.setattr(cache, "_PROC", str(proc))
    monkeypatch.setattr(os, "geteuid", lambda: uid)
    expected = (
        CacheInfo(
            policy="as-is",
            drop_method="none",
            residency_before_pct=100.0,
            sample_files=1,
        )
        if writable
        else CacheInfo(
            policy="as-is",
            drop_method="none",
            residency_before_pct=None,
            residency_unknown=f"uid {uid} is the overflow uid, may not write {path}, "
            "and lacks CAP_FOWNER over it",
        )
    )
    assert prepare(CachePolicy.AS_IS, [path]).cache == expected


def test_drop_hook_that_cannot_start() -> None:
    with pytest.raises(CachePolicyUnmet) as caught:
        run_drop_hook(["/nonexistent"])
    assert (caught.value.kind, caught.value.kind.exit_code) == (
        ErrorKind.CACHE_NOT_COLD,
        3,
    )
    assert caught.value.message == (
        "drop hook ['/nonexistent'] could not start: [Errno 2] No such file or "
        "directory: '/nonexistent'"
    )


def _threaded(monkeypatch: pytest.MonkeyPatch, threads: int = 8) -> None:
    """Make `pmap` run `threads` threads after its first call, whether or not that
    call waited."""
    monkeypatch.setattr(cache, "PREPARE_MAX_THREADS", threads)
    monkeypatch.setattr(cache, "WAIT_NS", -(10**9))
    monkeypatch.setattr(cache, "PROBE_CALLS", 1)


def test_pmap_makes_every_call_once_and_keeps_the_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _threaded(monkeypatch)
    calls: list[int] = []
    threads: set[int] = set()

    def double(x: int) -> int:
        calls.append(x)
        threads.add(threading.get_ident())
        return 2 * x

    assert cache.pmap(double, range(1000)) == [2 * x for x in range(1000)]
    assert (sorted(calls), len(threads) > 1) == (list(range(1000)), True)


@pytest.mark.parametrize("cpus", [1, 64])
def test_pmap_hands_calls_that_wait_to_threads(
    monkeypatch: pytest.MonkeyPatch, cpus: int
) -> None:
    """Calls that wait go to threads also where the rank may run on 1 CPU, as a
    Slurm task does by default, since its threads wait and do not compute."""
    monkeypatch.setattr(cache, "PREPARE_MAX_THREADS", 8)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(cpus)))
    lock = threading.Lock()
    running = [0, 0]

    def wait(x: int) -> int:
        with lock:
            running[0] += 1
            running[1] = max(running)
        time.sleep(0.001)
        with lock:
            running[0] -= 1
        return x

    assert cache.pmap(wait, range(200)) == list(range(200))
    assert running[1] > 1


def test_pmap_keeps_calls_that_do_not_wait_on_the_caller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cache, "PREPARE_MAX_THREADS", 8)
    # One counter for both clocks: every run spends all its wall time on the CPU,
    # however the host schedules this test.
    ticks = itertools.count()
    clocks = SimpleNamespace(monotonic_ns=ticks.__next__, thread_time_ns=ticks.__next__)
    monkeypatch.setattr(cache, "time", clocks)
    threads: set[int] = set()

    def call(x: int) -> int:
        threads.add(threading.get_ident())
        return x

    assert cache.pmap(call, range(500)) == list(range(500))
    assert threads == {threading.get_ident()}


def test_pmap_raises_the_first_failure_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _threaded(monkeypatch)

    def fail(x: int) -> int:
        # The later failure comes first in time, so only the order of the items
        # names 300.
        if x == 300:
            time.sleep(0.05)
        if x in (300, 700):
            raise ValueError(x)
        return x

    with pytest.raises(ValueError, match="^300$"):
        cache.pmap(fail, range(1000))


def test_observability_stats_stop_at_the_first_unobservable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = [_file(tmp_path, 4096, f"f{i}") for i in range(5)]
    checked: list[str] = []

    def unobservable(
        path: str, fowner: Callable[[os.stat_result], bool], overflow: int
    ) -> str | None:
        checked.append(path)
        return "blind" if path == paths[1] else None

    monkeypatch.setattr(cache, "_unobservable", unobservable)
    info = prepare(CachePolicy.AS_IS, paths).cache
    assert (info.residency_unknown, checked) == ("blind", paths[:2])


@pytest.mark.parametrize(
    ("policy", "where"),
    [
        pytest.param(CachePolicy.COLD, "stat", id="cold-measure-stat"),
        pytest.param(CachePolicy.WARM, "stat", id="warm-measure-stat"),
        pytest.param(CachePolicy.WARM, "observe", id="warm-observe-stat"),
    ],
)
def test_storage_error_while_measuring_is_a_storage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: CachePolicy, where: str
) -> None:
    """An EIO of a sampled file's stat after a cold or warm pass fails the
    preparation with `io_error`, exit 4, naming the stat, as the same EIO in the
    pass does, not with `cache_not_cold` or `cache_not_warm`, exit 3."""
    path = _file(tmp_path, 8192)
    eio = Fault("stat", "EIO", path)
    if where == "stat":
        monkeypatch.setattr(cache, "stat_size", lambda p: eio)
    else:
        real = os.stat

        def stat(p: Any, *args: Any, **kwargs: Any) -> os.stat_result:
            if p == path:
                raise OSError(errno.EIO, os.strerror(errno.EIO), p)
            return real(p, *args, **kwargs)

        monkeypatch.setattr(os, "stat", stat)

    with pytest.raises(IoError) as caught:
        prepare(policy, [path], sleep=lambda _: None)

    assert (caught.value.kind, caught.value.message) == (
        ErrorKind.IO_ERROR,
        f"{policy.value} preparation: stat of {path} raised EIO",
    )


def test_as_is_storage_error_while_measuring_leaves_residency_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An `as-is` measurement whose stat meets EIO records the residency as
    unknown, naming the stat, since `as-is` holds the cache to no limit, and
    returns the fault for `revalidate`."""
    path = _file(tmp_path, 8192)
    eio = Fault("stat", "EIO", path)
    monkeypatch.setattr(cache, "stat_size", lambda p: eio)

    assert prepare(CachePolicy.AS_IS, [path]) == Prepared(
        CacheInfo(
            policy="as-is",
            drop_method="none",
            residency_before_pct=None,
            residency_unknown=f"stat of {path} raised EIO",
        ),
        [0],
        eio,
    )
