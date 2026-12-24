from __future__ import annotations

import numpy as np
import pytest

from llmdata.config import EOT_ID
from llmdata.shards import ShardWriter, read_tokens, split_documents, to_uint16


def _tokens(path):
    return read_tokens(path).tolist()


def test_documents_are_written_with_separators(tmp_path):
    writer = ShardWriter(tmp_path, "train", max_tokens=100)
    writer.add_document([5, 6, 7])
    writer.add_document([8])
    shards = writer.close()
    assert [(s.name, s.tokens) for s in shards] == [("train_000.bin", 6)]
    assert _tokens(tmp_path / "train_000.bin") == [5, 6, 7, EOT_ID, 8, EOT_ID]


def test_rollover_happens_between_documents(tmp_path):
    writer = ShardWriter(tmp_path, "train", max_tokens=5)
    for doc in ([10, 11], [12, 13], [14]):
        writer.add_document(doc)
    shards = writer.close()
    assert [(s.name, s.tokens) for s in shards] == [("train_000.bin", 3), ("train_001.bin", 5)]
    assert _tokens(tmp_path / "train_001.bin") == [12, 13, EOT_ID, 14, EOT_ID]
    assert writer.total_tokens == 8


def test_oversized_document_gets_own_shard(tmp_path):  # Review Focus 3
    writer = ShardWriter(tmp_path, "train", max_tokens=4)
    writer.add_document([1, 2])
    writer.add_document(list(range(100, 110)))
    writer.add_document([3])
    shards = writer.close()
    assert [s.tokens for s in shards] == [3, 11, 2]
    assert _tokens(tmp_path / "train_001.bin") == list(range(100, 110)) + [EOT_ID]


def test_single_file_mode_never_rolls_over(tmp_path):
    writer = ShardWriter(tmp_path, "val", max_tokens=2, single_file=True)
    writer.add_document([1, 2, 3])
    writer.add_document([4])
    assert [(s.name, s.tokens) for s in writer.close()] == [("val.bin", 6)]


def test_no_documents_means_no_files(tmp_path):
    assert ShardWriter(tmp_path / "x", "train", 10).close() == []
    assert not (tmp_path / "x").exists()


def test_ids_outside_uint16_are_rejected(tmp_path):
    writer = ShardWriter(tmp_path, "train", 10)
    with pytest.raises(ValueError):
        writer.add_document([70_000])
    with pytest.raises(ValueError):
        to_uint16([-1])


def test_empty_document_still_gets_separator(tmp_path):
    writer = ShardWriter(tmp_path, "train", 10)
    writer.add_document([])
    writer.close()
    assert _tokens(tmp_path / "train_000.bin") == [EOT_ID]


def test_non_positive_shard_limit_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        ShardWriter(tmp_path, "train", 0)


def test_split_documents_and_limit():
    stream = np.array([5, 6, EOT_ID, 7, EOT_ID, 8, EOT_ID], dtype=np.uint16)
    assert [d.tolist() for d in split_documents(stream)] == [[5, 6], [7], [8]]
    assert len(split_documents(stream, limit=2)) == 2
    assert split_documents(np.zeros(0, dtype=np.uint16)) == []


def test_read_tokens_handles_empty_file(tmp_path):
    path = tmp_path / "empty.bin"
    path.write_bytes(b"")
    assert read_tokens(path).size == 0
