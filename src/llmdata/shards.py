"""Flat uint16 token files: documents back to back, each followed by <|endoftext|>."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from llmdata.config import EOT_ID

TOKEN_DTYPE = np.uint16
_MAX_ID = int(np.iinfo(TOKEN_DTYPE).max)
_EOT = np.array([EOT_ID], dtype=TOKEN_DTYPE)


@dataclass(frozen=True)
class ShardInfo:
    name: str
    tokens: int


def to_uint16(ids: Sequence[int]) -> np.ndarray:
    """Convert token ids to uint16, refusing values that would silently wrap around."""
    arr = np.asarray(ids, dtype=np.int64)
    if arr.size and (int(arr.min()) < 0 or int(arr.max()) > _MAX_ID):
        raise ValueError(f"token ids must be within 0..{_MAX_ID}")
    return arr.astype(TOKEN_DTYPE)


class ShardWriter:
    """Append documents to ``<prefix>_NNN.bin`` shards, starting a new shard only between documents.

    With ``single_file=True`` everything goes to ``<prefix>.bin`` and ``max_tokens`` is not enforced.
    """

    def __init__(self, out_dir: Path, prefix: str, max_tokens: int, single_file: bool = False) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self._dir = Path(out_dir)
        self._prefix = prefix
        self._max = max_tokens
        self._single = single_file
        self._closed: list[ShardInfo] = []
        self._handle: BinaryIO | None = None
        self._name = ""
        self._count = 0
        self._total = 0

    @property
    def total_tokens(self) -> int:
        return self._total

    def add_document(self, ids: Sequence[int]) -> None:
        doc = to_uint16(ids)
        needed = doc.size + 1
        if self._handle is None:
            self._start_shard()
        elif not self._single and self._count > 0 and self._count + needed > self._max:
            self._finish_shard()
            self._start_shard()
        assert self._handle is not None
        doc.tofile(self._handle)
        _EOT.tofile(self._handle)
        self._count += needed
        self._total += needed

    def close(self) -> list[ShardInfo]:
        if self._handle is not None:
            self._finish_shard()
        return list(self._closed)

    def _start_shard(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._name = f"{self._prefix}.bin" if self._single else f"{self._prefix}_{len(self._closed):03d}.bin"
        self._handle = open(self._dir / self._name, "wb")
        self._count = 0

    def _finish_shard(self) -> None:
        assert self._handle is not None
        self._handle.close()
        self._handle = None
        self._closed.append(ShardInfo(self._name, self._count))


def read_tokens(path: Path) -> np.ndarray:
    """Memory-map a token file; an empty file gives an empty array."""
    if Path(path).stat().st_size == 0:
        return np.zeros(0, dtype=TOKEN_DTYPE)
    return np.memmap(path, dtype=TOKEN_DTYPE, mode="r")


def split_documents(tokens: np.ndarray, limit: int | None = None) -> list[np.ndarray]:
    """Split a token stream at <|endoftext|> markers, returning at most ``limit`` documents."""
    ends = np.flatnonzero(tokens == EOT_ID)
    if limit is not None:
        ends = ends[:limit]
    if ends.size == 0:
        return []
    starts = np.concatenate(([0], ends[:-1] + 1))
    return [np.asarray(tokens[start:end]) for start, end in zip(starts, ends)]
