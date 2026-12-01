# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
"""Count the copied sentences between each pair of hand-written docs, and fail
when a count rises above tests/fixtures/doc_dupes_census.json.

The census reads Markdown files directly at the root and at any depth under
`.agents/`, `.github/`, `docs/`, `examples/`, `src/`, and `tools/`. It also reads
`docs/benchmarks/figure/*/explain.json`, using each JSON string value of at least
60 characters as a paragraph. It skips the change log, generated pages, generated
blocks, and Markdown code fences, headings, comments, and tables. Directly under
`docs/benchmarks/`, it skips `index.md` and each `<name>.md` with a
`docs/benchmarks/figure/<name>/explain.json`.

A sentence counts if it has at least 12 whitespace-separated words. Matching
uses lowercase words made of letters a through z, digits, or `_./=<>-`, with
backticks removed. Two sentences are copies if their words are equal or they
share at least five distinct runs of six words in a row and at least half the
runs of the sentence with fewer. A count is the number of pairs of copied
sentences across two files, including repeated occurrences. No run has a
frequency cap, so a copy added anywhere cannot lower a count.

`python tools/doc_dupes.py` prints the counts, most first, then the total.
`--root` picks the tree. `--write` only lowers counts in an existing census.
Both modes exit 1 when a count rises above its limit.
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from itertools import combinations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CENSUS = "tests/fixtures/doc_dupes_census.json"
GENERATED = frozenset(
    {
        "docs/cli.md",
        "docs/fault-matrix.md",
        "docs/record.md",
        "docs/scenarios.md",
        "src/prism_bench/scenarios/profiles/NOTICE.md",
    }
)
GEN_BLOCK = re.compile(
    r"^<!-- gen:(\S+) -->\r?\n.*?^<!-- /gen:\1 -->\r?$", re.MULTILINE | re.DOTALL
)
LIST_ITEM = re.compile(r"^(?:[-*+]|\d+\.)\s+")
SENTENCE_END = re.compile(r"""[.!?]["')\]]*(\s+)(?=[A-Z`\[(*"])""")
WORD = re.compile(r"[a-z0-9_./=<>-]+")
MIN_SENTENCE_WORDS = 12
RUN_WORDS = 6
MIN_SHARED_RUNS = 5
MIN_JSON_CHARS = 60

Run = tuple[str, ...]


def doc_paths(root: Path) -> list[str]:
    """Return the sorted POSIX paths the census reads, relative to `root`."""
    files = [*root.glob("*.md"), *root.glob("docs/benchmarks/figure/*/explain.json")]
    for directory in (".agents", ".github", "docs", "examples", "src", "tools"):
        files.extend((root / directory).rglob("*.md"))
    paths = {path.relative_to(root).as_posix() for path in files if path.is_file()}
    return sorted(
        path
        for path in paths
        if path != "CHANGELOG.md"
        and path not in GENERATED
        and not (
            path.rpartition("/")[0] == "docs/benchmarks"
            and (
                path == "docs/benchmarks/index.md"
                or f"docs/benchmarks/figure/{Path(path).stem}/explain.json" in paths
            )
        )
    )


def _markdown_paragraphs(text: str) -> Iterator[str]:
    lines: list[str] = []
    fenced = False
    for raw in GEN_BLOCK.sub("", text).splitlines():
        line = raw.strip()
        if line.startswith("```"):
            fenced = not fenced
            line = ""
        if fenced or line.startswith(("#", "<!--", "|")):
            line = ""
        line = line.removeprefix(">").lstrip()
        item = LIST_ITEM.match(line)
        if lines and (not line or item):
            yield " ".join(lines)
            lines.clear()
        if line:
            lines.append(line[item.end() :] if item else line)
    if lines:
        yield " ".join(lines)


def _json_paragraphs(value: object) -> Iterator[str]:
    if isinstance(value, str):
        if len(value) >= MIN_JSON_CHARS:
            yield value
    elif isinstance(value, list):
        for child in value:
            yield from _json_paragraphs(child)
    elif isinstance(value, dict):
        for child in value.values():
            yield from _json_paragraphs(child)


def sentences(path: str, text: str) -> Iterator[str]:
    """Yield the counted sentences of `text` in the format named by `path`."""
    paragraphs = (
        _json_paragraphs(json.loads(text))
        if path.endswith("explain.json")
        else _markdown_paragraphs(text)
    )
    for paragraph in paragraphs:
        start = 0
        for end in SENTENCE_END.finditer(paragraph):
            sentence = paragraph[start : end.start(1)]
            if len(sentence.split()) >= MIN_SENTENCE_WORDS:
                yield sentence
            start = end.end()
        sentence = paragraph[start:]
        if len(sentence.split()) >= MIN_SENTENCE_WORDS:
            yield sentence


def _runs(sentence: str) -> set[Run]:
    words = sentence.split()
    return {tuple(words[i : i + RUN_WORDS]) for i in range(len(words) - RUN_WORDS + 1)}


def _copied_sentence_index_pairs(runs: Sequence[set[Run]]) -> Iterator[tuple[int, int]]:
    frequency = Counter(run for own in runs for run in own)
    index: dict[Run, list[int]] = defaultdict(list)
    for sentence, own in enumerate(runs):
        for run in own:
            if frequency[run] >= 2:
                index[run].append(sentence)
    shared: Counter[tuple[int, int]] = Counter()
    for ids in index.values():
        shared.update(combinations(ids, 2))
    for (a, b), count in shared.items():
        if count >= MIN_SHARED_RUNS and count * 2 >= min(len(runs[a]), len(runs[b])):
            yield a, b


def copies(texts: Mapping[str, str]) -> dict[str, int]:
    """Return the number of copied sentence pairs for each file pair with copies."""
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for path, text in texts.items():
        for sentence in sentences(path, text):
            words = " ".join(WORD.findall(sentence.lower().replace("`", "")))
            groups[words][path] += 1
    files = list(groups.values())
    rows: Counter[str] = Counter()
    for hits in files:
        for (left, a), (right, b) in combinations(sorted(hits.items()), 2):
            rows[f"{left} | {right}"] += a * b
    for i, j in _copied_sentence_index_pairs([_runs(words) for words in groups]):
        for (left, a), (right, b) in product(files[i].items(), files[j].items()):
            if left != right:
                first, second = sorted((left, right))
                rows[f"{first} | {second}"] += a * b
    return dict(rows)


def read_docs(root: Path) -> dict[str, str]:
    """Read the census documents as UTF-8, keyed by paths relative to `root`."""
    return {path: (root / path).read_text(encoding="utf-8") for path in doc_paths(root)}


def census(root: Path) -> dict[str, int]:
    """Return the copy counts of the hand-written docs of the tree at `root`."""
    return copies(read_docs(root))


def risen(found: Mapping[str, int], limits: Mapping[str, int]) -> list[str]:
    """Return each count above its limit as `<pair> <count> > <limit>`, sorted.
    A pair that `limits` lacks has the limit 0."""
    return [
        f"{pair} {count} > {limit}"
        for pair, count in sorted(found.items())
        if count > (limit := limits.get(pair, 0))
    ]


def lowered(found: Mapping[str, int], limits: Mapping[str, int]) -> dict[str, int]:
    """Return the smaller count of each pair in both `found` and `limits`."""
    return {
        pair: min(count, limits[pair])
        for pair, count in found.items()
        if pair in limits
    }


def census_text(rows: Mapping[str, int]) -> str:
    """Return the census file text with one pair per line, sorted by pair."""
    return json.dumps(dict(rows), indent=2, sort_keys=True) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Print the counts or update the census with `--write`. Return 1 when a
    count rose above the census, else 0."""
    parser = argparse.ArgumentParser(description="Count copied sentences between docs.")
    parser.add_argument("--root", type=Path, default=ROOT, help="the tree to read")
    parser.add_argument("--write", action="store_true", help="lower the census")
    args = parser.parse_args(argv)
    root: Path = args.root
    path = root / CENSUS
    found = census(root)
    limits: dict[str, int] = json.loads(path.read_text())
    if args.write:
        path.write_text(census_text(lowered(found, limits)))
    else:
        for pair, count in sorted(found.items(), key=lambda row: (-row[1], row[0])):
            print(f"{pair} {count}")
        print(f"total {sum(found.values())}")
    rose = risen(found, limits)
    for line in rose:
        print(f"doc_dupes: risen above the census: {line}", file=sys.stderr)
    return 1 if rose else 0


if __name__ == "__main__":
    sys.exit(main())
