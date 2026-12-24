"""Read-ahead: prepare the next training step's batch on a background thread while the current step trains."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable

from nova.data import Batch

THREAD_NAME = "nova-read-ahead"


class _Pending:
    """One batch being read on its own daemon thread (a stuck read can never keep the process alive)."""

    def __init__(self, step: int, fetch: Callable[[int], Batch]) -> None:
        self.step = step
        self._done = threading.Event()
        self._batch: Batch | None = None
        self._error: BaseException | None = None
        threading.Thread(target=self._run, args=(fetch,), name=THREAD_NAME, daemon=True).start()

    def _run(self, fetch: Callable[[int], Batch]) -> None:
        try:
            self._batch = fetch(self.step)
        except BaseException as exc:  # noqa: BLE001 - handed to the training loop, which raises it at this step
            self._error = exc
        finally:
            self._done.set()

    def result(self) -> Batch:
        self._done.wait()
        if self._error is not None:
            raise self._error
        assert self._batch is not None
        return self._batch


class ReadAhead:
    """Batches by step from ``fetch``; after handing out step N it starts reading step N + 1 in the background.

    Batches depend only on the step, so reading ahead changes no data. A failed read raises in ``get`` for the step
    that needs it, exactly as if it had been read then.
    """

    def __init__(self, fetch: Callable[[int], Batch], end_step: int, enabled: bool = True) -> None:
        self._fetch, self._end_step, self._enabled = fetch, end_step, enabled
        self._pending: _Pending | None = None
        self._waited = 0.0
        self._closed = False

    def get(self, step: int) -> Batch:
        if self._closed:
            raise RuntimeError("the read-ahead is closed")
        started = time.perf_counter()
        pending, self._pending = self._pending, None
        batch = pending.result() if pending is not None and pending.step == step else self._fetch(step)
        self._waited += time.perf_counter() - started
        if self._enabled and step + 1 < self._end_step:
            self._pending = _Pending(step + 1, self._fetch)
        return batch

    def take_wait_seconds(self) -> float:
        """Seconds ``get`` waited for batches since the last call."""
        waited, self._waited = self._waited, 0.0
        return waited

    def close(self) -> None:
        """Drop the pending read without waiting for it; its daemon thread ends on its own."""
        self._closed = True
        self._pending = None
