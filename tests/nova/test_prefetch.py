from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from nova.data import Batch
from nova.prefetch import ReadAhead


def _tagged(step: int) -> Batch:
    tokens = np.full((1, 2, 3), step, dtype=np.int32)
    return Batch(tokens, tokens, np.ones((1, 2, 3), np.float32))


def _step_of(batch: Batch) -> int:
    return int(batch.inputs[0, 0, 0])


def test_read_ahead_gives_the_batch_of_the_step_asked_for():
    ahead = ReadAhead(_tagged, end_step=10)
    assert [_step_of(ahead.get(step)) for step in (0, 1, 5, 6)] == [0, 1, 5, 6]
    ahead.close()


def test_the_next_step_is_read_on_another_thread_while_this_one_trains():
    reads = []

    def fetch(step):
        reads.append((step, threading.current_thread().name))
        return _tagged(step)

    ahead = ReadAhead(fetch, end_step=10)
    ahead.get(0)
    ahead.get(1)
    ahead.close()
    assert (0, "MainThread") in reads and (1, "nova-read-ahead") in reads


def test_an_error_while_reading_ahead_is_raised_at_the_step_that_needs_it():
    def fetch(step):
        if step == 2:
            raise ValueError("bad token")
        return _tagged(step)

    ahead = ReadAhead(fetch, end_step=10)
    ahead.get(0)
    ahead.get(1)  # starts reading step 2, which fails on the read-ahead thread
    with pytest.raises(ValueError, match="bad token"):
        ahead.get(2)
    ahead.close()


def test_closing_drops_the_pending_read_and_never_waits_for_it():
    release = threading.Event()

    def fetch(step):
        if step == 1:
            release.wait(10)
        return _tagged(step)

    ahead = ReadAhead(fetch, end_step=10)
    ahead.get(0)  # starts reading step 1, which blocks
    started = time.perf_counter()
    ahead.close()
    assert time.perf_counter() - started < 1.0
    assert all(t.daemon for t in threading.enumerate() if t.name == "nova-read-ahead")
    release.set()
    with pytest.raises(RuntimeError, match="closed"):
        ahead.get(1)


def test_nothing_is_read_past_the_last_step():
    calls = []
    ahead = ReadAhead(lambda step: calls.append(step) or _tagged(step), end_step=3)
    ahead.get(2)
    ahead.close()
    assert calls == [2]


def test_disabled_read_ahead_reads_on_the_calling_thread():
    reads = []
    ahead = ReadAhead(lambda step: reads.append((step, threading.current_thread().name)) or _tagged(step),
                      end_step=10, enabled=False)
    for step in range(3):
        ahead.get(step)
    ahead.close()
    assert reads == [(0, "MainThread"), (1, "MainThread"), (2, "MainThread")]


def test_the_wait_for_batches_is_measured_and_then_reset():
    def slow(step):
        time.sleep(0.05)
        return _tagged(step)

    ahead = ReadAhead(slow, end_step=10, enabled=False)
    ahead.get(0)
    assert ahead.take_wait_seconds() >= 0.04
    assert ahead.take_wait_seconds() == 0.0
    ahead.close()
