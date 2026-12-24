"""Read Parquet row groups from a Hugging Face dataset repo (or any fsspec filesystem in tests)."""
from __future__ import annotations

import collections
import concurrent.futures as cf
import random
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol, TypeVar

import pyarrow.parquet as pq

from llmdata.config import DEFAULT_WORKERS
from llmdata.units import Unit

Rows = dict[str, list]
T = TypeVar("T")

# Programming errors and missing files are never retried; anything else (network, 429s, truncated reads) is.
_NOT_RETRIED = (KeyError, TypeError, AttributeError, NotImplementedError, FileNotFoundError)


class ParquetSource(Protocol):
    def row_groups(self) -> dict[str, int]:
        """Map each matched file (repo-relative path) to its number of row groups."""
        ...

    def read(self, unit: Unit, columns: Sequence[str]) -> Rows:
        """Read the given columns of one row group as {column: values}."""
        ...


SourceFactory = Callable[[str, str, tuple[str, ...]], ParquetSource]


def with_retries(fn: Callable[[], T], attempts: int = 12, base_delay: float = 2.0, max_delay: float = 60.0,
                 sleep: Callable[[float], None] = time.sleep) -> T:
    """Call ``fn``, retrying transient failures with capped exponential backoff plus up to 25% jitter.

    The default schedule (2s, 4s, ... then 60s waits) totals over 5 minutes, longer than one Hugging Face
    rate-limit window, and the jitter keeps parallel reader threads from retrying in lockstep.
    """
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except _NOT_RETRIED:
            raise
        except Exception as exc:  # noqa: BLE001 - network stacks raise many unrelated exception types
            if attempt == attempts:
                raise
            delay = min(base_delay * 2 ** (attempt - 1), max_delay)
            delay += random.uniform(0, delay / 4)
            print(f"read failed ({exc!r}); retry {attempt}/{attempts - 1} in {delay:.0f}s", flush=True)
            sleep(delay)
    raise AssertionError("unreachable")


class HfParquetSource:
    """Row-group reader using HTTP range requests; each file's footer is read once and cached.

    ``fs`` and ``root`` default to Hugging Face (``datasets/<repo>@<revision>``); tests pass a local filesystem.
    """

    def __init__(self, repo: str, revision: str, patterns: tuple[str, ...], fs: Any = None,
                 root: str | None = None, workers: int = DEFAULT_WORKERS) -> None:
        if fs is None:
            from huggingface_hub import HfFileSystem

            fs = HfFileSystem()
        self._fs = fs
        self._root = (root if root is not None else f"datasets/{repo}@{revision}").rstrip("/")
        self._patterns = patterns
        self._workers = workers
        self._meta: dict[str, pq.FileMetaData] = {}
        self._lock = threading.Lock()

    def row_groups(self) -> dict[str, int]:
        matched: set[str] = set()
        for pattern in self._patterns:
            matched.update(self._fs.glob(f"{self._root}/{pattern}"))
        if not matched:
            raise FileNotFoundError(f"no files match {list(self._patterns)} under {self._root}")
        paths = sorted(matched)
        with cf.ThreadPoolExecutor(max_workers=self._workers) as pool:
            metas = list(pool.map(self._metadata, paths))
        return {path[len(self._root) + 1:]: meta.num_row_groups for path, meta in zip(paths, metas)}

    def read(self, unit: Unit, columns: Sequence[str]) -> Rows:
        full = f"{self._root}/{unit.path}"
        meta = self._metadata(full)

        def load() -> Rows:
            with self._fs.open(full, "rb") as handle:
                table = pq.ParquetFile(handle, metadata=meta).read_row_group(unit.row_group, columns=list(columns))
            return table.to_pydict()

        return with_retries(load)

    def _metadata(self, full: str) -> pq.FileMetaData:
        with self._lock:
            cached = self._meta.get(full)
        if cached is not None:
            return cached

        def load() -> pq.FileMetaData:
            with self._fs.open(full, "rb") as handle:
                return pq.ParquetFile(handle).metadata

        meta = with_retries(load)
        with self._lock:
            self._meta[full] = meta
        return meta


def hf_source_factory(repo: str, revision: str, patterns: tuple[str, ...]) -> ParquetSource:
    return HfParquetSource(repo, revision, patterns)


def local_source_factory(root: Path) -> SourceFactory:
    """Read Parquet files under a local folder; the repo and revision arguments are ignored."""
    import fsspec

    fs = fsspec.filesystem("file")
    folder = Path(root).absolute().as_posix()
    return lambda repo, revision, patterns: HfParquetSource(repo, revision, patterns, fs=fs, root=folder)


def filter_rows(rows: Rows, text_column: str, license_column: str | None) -> tuple[list[str], dict[str, int]]:
    """Keep non-blank texts, and only permissive licenses when ``license_column`` is set."""
    texts = rows[text_column]
    licenses = rows[license_column] if license_column is not None else [None] * len(texts)
    kept: list[str] = []
    dropped = {"license": 0, "empty": 0}
    for text, license_type in zip(texts, licenses):
        if license_column is not None and license_type != "permissive":
            dropped["license"] += 1
        elif text is None or not text.strip():
            dropped["empty"] += 1
        else:
            kept.append(text)
    return kept, dropped


def iter_unit_rows(source: ParquetSource, units: Sequence[Unit], columns: Sequence[str],
                   workers: int = DEFAULT_WORKERS) -> Iterator[tuple[Unit, Rows]]:
    """Yield ``(unit, rows)`` in ``units`` order while up to ``2 * workers`` reads run ahead in threads."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    cols = tuple(columns)
    remaining = iter(units)
    pending: collections.deque[tuple[Unit, cf.Future[Rows]]] = collections.deque()
    pool = cf.ThreadPoolExecutor(max_workers=workers)

    def submit_next() -> None:
        unit = next(remaining, None)
        if unit is not None:
            pending.append((unit, pool.submit(source.read, unit, cols)))

    try:
        for _ in range(2 * workers):
            submit_next()
        while pending:
            unit, future = pending.popleft()
            rows = future.result()
            submit_next()
            yield unit, rows
    finally:
        for _, future in pending:
            future.cancel()
        pool.shutdown(wait=True)
