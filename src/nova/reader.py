"""Read token windows from shard files on several threads at once (a training step reads hundreds of them)."""
from __future__ import annotations

import os
import threading
import weakref
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from llmdata.shards import TOKEN_DTYPE

READ_THREADS = 16  # the reads wait on the disk, not the CPU, so more threads than cores is fine
_ITEM = np.dtype(TOKEN_DTYPE).itemsize
_HAS_PREAD = hasattr(os, "pread")  # Linux (Kaggle); Windows has no pread, so tests there open the file per read


class WindowReader:
    """Token windows ``[start, start + window)`` of shard files, read concurrently.

    Gives the same tokens as slicing ``llmdata.shards.read_tokens``, but each read waits on the disk without
    holding Python's lock, so the windows of a step arrive in parallel. A file that ends before a window does is an
    error, never short data.
    """

    def __init__(self, threads: int = READ_THREADS) -> None:
        if threads < 1:
            raise ValueError(f"a window reader needs at least 1 thread, got {threads}")
        self._pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="nova-read")
        self._fds: dict[Path, int] = {}
        self._lock = threading.Lock()
        self._closed = False
        self._release = weakref.finalize(self, _release, self._pool, self._fds, self._lock)

    def read(self, requests: Sequence[tuple[Path, int]], window: int) -> np.ndarray:
        """uint16 ``[len(requests), window]``: row i holds the tokens of ``requests[i]`` = (file, start token)."""
        if self._closed:
            raise RuntimeError("the window reader is closed")
        out = np.empty((len(requests), window), dtype=TOKEN_DTYPE)

        def fill(i: int) -> None:
            path, start = requests[i]
            out[i] = np.frombuffer(self._bytes(Path(path), start * _ITEM, window * _ITEM), dtype=TOKEN_DTYPE)

        for _ in self._pool.map(fill, range(len(requests))):  # re-raises the first failed read
            pass
        return out

    def close(self) -> None:
        """Stop the threads and close the files; reading afterwards is refused."""
        self._closed = True
        self._release()

    def _bytes(self, path: Path, offset: int, size: int) -> bytes:
        if not _HAS_PREAD:
            with open(path, "rb") as handle:
                handle.seek(offset)
                return _whole(path, offset, size, handle.read(size))
        fd, data = self._fd(path), b""
        while len(data) < size:
            chunk = os.pread(fd, size - len(data), offset + len(data))
            if not chunk:
                break
            data += chunk
        return _whole(path, offset, size, data)

    def _fd(self, path: Path) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("the window reader is closed")
            if path not in self._fds:
                self._fds[path] = os.open(path, os.O_RDONLY)
            return self._fds[path]


def _whole(path: Path, offset: int, size: int, data: bytes) -> bytes:
    if len(data) < size:
        raise OSError(f"{path}: expected {size} bytes at byte {offset}, the file ended after {len(data)}")
    return data


def _release(pool: ThreadPoolExecutor, fds: dict[Path, int], lock: threading.Lock) -> None:
    pool.shutdown(wait=False, cancel_futures=True)
    with lock:
        for fd in fds.values():
            os.close(fd)
        fds.clear()
