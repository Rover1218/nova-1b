from __future__ import annotations

import numpy as np
import pytest

from llmdata.shards import read_tokens
from nova.config import NOVA_TINY, micro_layout, phase_at
from nova.data import MixtureSampler, discover_sources
from nova.reader import WindowReader


@pytest.mark.parametrize("offset", [0, 3])
@pytest.mark.parametrize("step", [0, 1, 7, 11])  # 0-9 main phase, 10-11 anneal-long in TINY_TRAIN
def test_parallel_reads_give_todays_step_batches_byte_for_byte(corpus, tiny_train, step, offset):
    sources = discover_sources(corpus)
    serial = MixtureSampler(sources, tiny_train.seed, NOVA_TINY.vocab_size, offset, read_threads=0)
    parallel = MixtureSampler(sources, tiny_train.seed, NOVA_TINY.vocab_size, offset, read_threads=4)
    phase = phase_at(tiny_train, step)
    layout = micro_layout(tiny_train, phase, 8)
    for a, b in zip(serial.step_batch(phase, step, *layout), parallel.step_batch(phase, step, *layout)):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    parallel.close()


def test_window_reader_returns_the_tokens_memmap_slicing_gives(tmp_path):
    path = tmp_path / "tokens.bin"
    np.arange(1_000, dtype=np.uint16).tofile(path)
    reader = WindowReader(threads=3)
    windows = reader.read([(path, 0), (path, 17), (path, 990)], 10)
    reader.close()
    assert windows.dtype == np.uint16 and windows.shape == (3, 10)
    for row, start in zip(windows, (0, 17, 990)):
        assert np.array_equal(row, read_tokens(path)[start:start + 10])


def _python_shard(corpus):
    return corpus / "chunk-a" / "code-python" / "train_000.bin"


def _draw_steps(sampler, tiny_train, steps=range(10)):
    phase = tiny_train.phases[0]
    for step in steps:
        sampler.step_batch(phase, step, *micro_layout(tiny_train, phase, 8))


def test_a_shard_shorter_than_its_manifest_is_a_read_error(corpus, tiny_train):
    sampler = MixtureSampler(discover_sources(corpus), tiny_train.seed, NOVA_TINY.vocab_size, read_threads=4)
    with open(_python_shard(corpus), "r+b") as handle:  # 6,000 tokens in the manifest, 50 left on disk
        handle.truncate(100)
    with pytest.raises(OSError, match="train_000.bin"):
        _draw_steps(sampler, tiny_train)
    sampler.close()


def test_a_shard_deleted_after_discovery_is_an_error(corpus, tiny_train):
    sampler = MixtureSampler(discover_sources(corpus), tiny_train.seed, NOVA_TINY.vocab_size, read_threads=4)
    _python_shard(corpus).unlink()
    with pytest.raises(FileNotFoundError):
        _draw_steps(sampler, tiny_train)
    sampler.close()


def test_token_ids_outside_the_vocabulary_are_still_refused(corpus, tiny_train):
    sampler = MixtureSampler(discover_sources(corpus), tiny_train.seed, vocab_size=300, read_threads=4)
    with pytest.raises(ValueError, match="outside the model's vocabulary"):
        _draw_steps(sampler, tiny_train)
    sampler.close()


def test_reading_after_close_is_refused(corpus, tiny_train):
    sampler = MixtureSampler(discover_sources(corpus), tiny_train.seed, NOVA_TINY.vocab_size, read_threads=4)
    sampler.close()
    with pytest.raises(RuntimeError, match="closed"):
        _draw_steps(sampler, tiny_train, steps=[0])
