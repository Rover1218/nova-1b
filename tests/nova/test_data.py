from __future__ import annotations

import json

import numpy as np
import pytest

from nova.config import Phase
from nova.data import MixtureSampler, discover_sources, group_of, val_windows
from tests.nova.helpers import GROUP_BASE, TINY_WEIGHTS, write_chunk

PHASE = Phase("main", 0, 16, 32, TINY_WEIGHTS)


def test_group_of_puts_every_language_in_code():
    assert [group_of(k) for k in ("code-python", "code-rust", "web", "math")] == ["code", "code", "web", "math"]


def test_discovery_merges_a_source_split_across_chunks(corpus):
    sources = discover_sources(corpus)
    assert sorted(sources) == ["code-python", "code-rust", "math", "textbooks", "web"]
    assert len(sources["web"].train) == 2
    assert sources["web"].val is not None and sources["web"].val.tokens == 400


def test_discovery_ignores_json_files_that_are_not_chunk_manifests(corpus):
    other = corpus / "nova-train-b" / "ckpt"
    other.mkdir(parents=True)
    (other / "manifest.json").write_text(json.dumps({"something": "else"}), encoding="utf-8")
    assert len(discover_sources(corpus)) == 5


def test_discovery_refuses_chunks_built_with_different_tokenizers(corpus):
    write_chunk(corpus, "chunk-c", {"code-go": (np.zeros(50), None)}, tokenizer_sha="other-sha")
    with pytest.raises(ValueError, match="different tokenizers"):
        discover_sources(corpus)


def test_discovery_reports_a_missing_shard_file(corpus):
    (corpus / "chunk-a" / "web" / "train_000.bin").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        discover_sources(corpus)


def test_discovery_reports_a_truncated_shard_file(corpus):
    path = corpus / "chunk-a" / "web" / "train_000.bin"
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match="bytes"):
        discover_sources(corpus)


def test_discovery_refuses_two_validation_files_for_one_source(corpus):
    write_chunk(corpus, "chunk-c", {"math": (np.zeros(50), np.zeros(50))})
    with pytest.raises(ValueError, match="more than one manifest"):
        discover_sources(corpus)


def test_discovery_with_no_manifests_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no llmdata chunk"):
        discover_sources(tmp_path)


def test_same_seed_and_step_give_the_same_batch(corpus):
    sources = discover_sources(corpus)
    a = MixtureSampler(sources, seed=7, vocab_size=512).micro_batch(PHASE, step=3, micro=1, rows=8)
    b = MixtureSampler(sources, seed=7, vocab_size=512).micro_batch(PHASE, step=3, micro=1, rows=8)
    c = MixtureSampler(sources, seed=7, vocab_size=512).micro_batch(PHASE, step=4, micro=1, rows=8)
    np.testing.assert_array_equal(a.inputs, b.inputs)
    assert not np.array_equal(a.inputs, c.inputs)


def test_targets_are_inputs_shifted_by_one_and_the_mask_is_all_ones(corpus):
    batch = MixtureSampler(discover_sources(corpus), 0, 512).micro_batch(PHASE, 0, 0, rows=4)
    np.testing.assert_array_equal(batch.inputs[:, 1:], batch.targets[:, :-1])
    assert batch.inputs.dtype == np.int32 and batch.loss_mask.min() == 1.0
    assert batch.inputs.shape == (4, 16)


def test_mixture_frequencies_follow_the_phase_weights(corpus):
    batch = MixtureSampler(discover_sources(corpus), 0, 512).micro_batch(PHASE, 0, 0, rows=4_000)
    group_of_row = batch.inputs[:, 0] // 100  # helpers put source k's tokens in [100k, 100k + 10)
    shares = {"code": np.isin(group_of_row, [0, 1]).mean(), "web": (group_of_row == 2).mean(),
              "textbooks": (group_of_row == 3).mean(), "math": (group_of_row == 4).mean()}
    for group, weight in TINY_WEIGHTS.items():
        assert abs(shares[group] - weight) < 0.03, (group, shares[group])


def test_code_languages_are_drawn_in_proportion_to_their_tokens(corpus):
    batch = MixtureSampler(discover_sources(corpus), 0, 512).micro_batch(
        Phase("code-only", 0, 16, 32, {"code": 1.0}), 0, 0, rows=4_000)
    python_share = (batch.inputs[:, 0] < GROUP_BASE["code-rust"]).mean()
    assert abs(python_share - 6_000 / 8_000) < 0.03


def test_windows_never_cross_a_shard_end(tmp_path):
    write_chunk(tmp_path, "c", {"math": (np.arange(40), None), "web": (np.arange(1_000, 1_030), None)})
    sampler = MixtureSampler(discover_sources(tmp_path), 0, vocab_size=65_536)
    batch = sampler.micro_batch(Phase("p", 0, 16, 8, {"math": 0.5, "web": 0.5}), 0, 0, rows=500)
    rows = np.concatenate([batch.inputs, batch.targets[:, -1:]], axis=1)
    assert (np.diff(rows, axis=1) == 1).all()


def test_a_phase_needing_a_missing_group_is_an_error(corpus):
    sampler = MixtureSampler(discover_sources(corpus), 0, 512)
    with pytest.raises(ValueError, match="poetry"):
        sampler.micro_batch(Phase("p", 0, 16, 8, {"code": 0.5, "poetry": 0.5}), 0, 0, rows=2)


def test_token_ids_outside_the_vocabulary_are_an_error(corpus):
    sampler = MixtureSampler(discover_sources(corpus), 0, vocab_size=100)
    with pytest.raises(ValueError, match="outside the model's vocabulary"):
        sampler.micro_batch(PHASE, 0, 0, rows=8)


def test_step_batch_stacks_micro_batches(corpus):
    sampler = MixtureSampler(discover_sources(corpus), 0, 512)
    batch = sampler.step_batch(PHASE, 2, n_micro=3, rows=4)
    assert batch.inputs.shape == (3, 4, 16)
    np.testing.assert_array_equal(batch.inputs[1], sampler.micro_batch(PHASE, 2, 1, 4).inputs)


def test_validation_windows_are_fixed_and_evenly_spaced(corpus):
    source = discover_sources(corpus)["math"]
    a, b = val_windows(source, 16, 4), val_windows(source, 16, 4)
    np.testing.assert_array_equal(a.inputs, b.inputs)
    assert a.inputs.shape == (4, 16)


def test_a_short_val_file_gives_fewer_windows_and_no_val_gives_none(tmp_path):
    write_chunk(tmp_path, "c", {"math": (np.arange(100), np.arange(40)), "web": (np.arange(100), None)})
    sources = discover_sources(tmp_path)
    assert val_windows(sources["math"], 16, 32).inputs.shape == (2, 16)
    assert val_windows(sources["web"], 16, 32) is None


def test_a_data_offset_draws_a_different_but_reproducible_stream(corpus):
    sources = discover_sources(corpus)
    base = MixtureSampler(sources, 7, 512).micro_batch(PHASE, 3, 0, rows=8)
    zero = MixtureSampler(sources, 7, 512, data_offset=0).micro_batch(PHASE, 3, 0, rows=8)
    one_a = MixtureSampler(sources, 7, 512, data_offset=1).micro_batch(PHASE, 3, 0, rows=8)
    one_b = MixtureSampler(sources, 7, 512, data_offset=1).micro_batch(PHASE, 3, 0, rows=8)
    np.testing.assert_array_equal(base.inputs, zero.inputs)
    np.testing.assert_array_equal(one_a.inputs, one_b.inputs)
    assert not np.array_equal(base.inputs, one_a.inputs)


def test_a_negative_data_offset_is_rejected(corpus):
    with pytest.raises(ValueError, match="data_offset"):
        MixtureSampler(discover_sources(corpus), 0, 512, data_offset=-1)


def test_check_phase_reports_missing_groups_without_drawing(corpus):
    sampler = MixtureSampler(discover_sources(corpus), 0, 512)
    with pytest.raises(ValueError, match="poetry"):
        sampler.check_phase(Phase("p", 0, 16, 8, {"code": 0.5, "poetry": 0.5}))


def test_mixture_val_batches_are_the_fixed_validation_windows(corpus):
    sources = discover_sources(corpus)
    batches = MixtureSampler(sources, 0, 512).val_batches(16, 4)
    assert sorted(batches) == sorted(k for k, s in sources.items() if s.val is not None)
    assert np.array_equal(batches["math"].inputs, val_windows(sources["math"], 16, 4).inputs)
