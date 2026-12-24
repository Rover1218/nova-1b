from __future__ import annotations

import collections
import dataclasses

import numpy as np
import pytest

from llmdata.config import IM_END_ID, PAD_ID
from llmdata.sft import SftWriter, render_chat
from llmdata.tok import decode
from nova.chat_data import PackedSampler, discover_chat_sets, pack_rows, resolve_chat
from nova.config import NO_WEIGHTS, NOVA_TINY, ChatData, ChatSettings, Phase, config_hash, micro_layout
from tests.nova.helpers import TINY_CHAT, tiny_conversation, write_chat_set

ROW = TINY_CHAT.phases[0].seq_len + 1


def test_chat_datasets_are_found_by_folder_name(chat_data):
    sets = discover_chat_sets(chat_data)
    assert sorted(sets) == ["sft", "sft-qwen"]
    assert (sets["sft"].train.conversations, sets["sft"].val.conversations) == (160, 8)
    assert sets["sft-qwen"].train.lengths.tolist() == [len(tiny_conversation(k)[0]) for k in range(500, 540)]


def test_a_dataset_without_validation_conversations_has_no_val(tmp_path):
    write_chat_set(tmp_path, "sft", range(5), range(0))
    assert discover_chat_sets(tmp_path)["sft"].val is None


def test_two_datasets_with_one_name_are_refused(tmp_path):
    write_chat_set(tmp_path / "a", "sft", range(5), range(1))
    write_chat_set(tmp_path / "b", "sft", range(5), range(1))
    with pytest.raises(ValueError, match="two chat datasets"):
        discover_chat_sets(tmp_path)


def test_arrays_that_do_not_match_their_offsets_are_refused(tmp_path):
    folder = write_chat_set(tmp_path, "sft", range(5), range(1))
    (folder / "train_mask.bin").write_bytes(b"\x00" * 3)
    with pytest.raises(ValueError, match="train_mask.bin has 3 bytes"):
        discover_chat_sets(tmp_path)


def test_a_dataset_without_training_conversations_is_refused(tmp_path):
    write_chat_set(tmp_path, "sft", range(0), range(2))
    with pytest.raises(ValueError, match="no training conversations"):
        discover_chat_sets(tmp_path)


def test_no_chat_dataset_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no chat dataset"):
        discover_chat_sets(tmp_path)


def _sampler(sets, offset=0, chat=TINY_CHAT.chat):
    return PackedSampler(sets, chat, ROW - 1, TINY_CHAT.seed, NOVA_TINY.vocab_size, offset)


def _key(k):
    ids, mask = tiny_conversation(k)
    return tuple(ids), tuple(mask)


def _split_row(tokens, mask):
    """Cut a packed row into its conversations (each ends at its second <|im_end|>); return them and the pad start."""
    found, at = [], 0
    while at < len(tokens) and tokens[at] != PAD_ID:
        end = [i for i in range(at, len(tokens)) if tokens[i] == IM_END_ID][1] + 1
        found.append((tuple(tokens[at:end]), tuple(mask[at:end])))
        at = end
    return found, at


def test_pack_rows_fills_rows_in_order_and_never_splits():
    assert pack_rows(np.array([3, 4, 4, 2]), 8).tolist() == [0, 2, 4]
    assert pack_rows(np.array([8, 1]), 8).tolist() == [0, 1, 2]
    assert pack_rows(np.array([], dtype=np.int64), 8).tolist() == [0]
    with pytest.raises(ValueError, match="does not fit"):
        pack_rows(np.array([9]), 8)


def test_rows_hold_whole_conversations_then_padding_with_mask_zero(chat_data):
    sampler = _sampler(discover_chat_sets(chat_data))
    known = {_key(k) for k in (*range(160), *range(500, 540))}
    for index in range(sampler.total_rows):
        tokens, mask = sampler.row(index)
        conversations, end = _split_row(tokens.tolist(), mask.tolist())
        assert conversations and all(c in known for c in conversations)
        assert set(tokens[end:].tolist()) <= {PAD_ID} and not mask[end:].any()


def test_each_epoch_holds_every_conversation_as_often_as_the_mix_says(chat_data):
    sampler = _sampler(discover_chat_sets(chat_data))
    counts = collections.Counter()
    for index in range(sampler.epoch_rows[0]):
        counts.update(_split_row(*(a.tolist() for a in sampler.row(index)))[0])
    assert {counts[_key(k)] for k in range(160)} == {1}
    assert {counts[_key(k)] for k in range(500, 540)} == {2}
    assert sum(counts.values()) == 160 + 2 * 40


def test_the_loss_mask_covers_exactly_the_assistant_reply(tmp_path, tiny_tok):
    messages = [{"role": "user", "content": "add two numbers"},
                {"role": "assistant", "content": "def add(a, b):\n    return a + b\n"}]
    ids, mask = render_chat(tiny_tok, messages)
    writer = SftWriter(tmp_path / "sft", "train")
    writer.add(ids, mask)
    writer.close()
    sampler = PackedSampler(discover_chat_sets(tmp_path), ChatSettings((ChatData("sft"),), epochs=1), len(ids), 0, 400)
    batch = sampler.step_batch(Phase("chat", 0, len(ids), 1, NO_WEIGHTS), 0, 1, 1)
    learned = batch.targets[batch.loss_mask == 1].tolist()
    assert learned[-1] == IM_END_ID
    assert decode(tiny_tok, learned[:-1]) == messages[1]["content"]


def test_the_batch_for_a_step_depends_only_on_the_seed_and_the_step(chat_data):
    sets = discover_chat_sets(chat_data)
    phase = TINY_CHAT.phases[1]
    layout = micro_layout(TINY_CHAT, phase, 8)
    first, again = (_sampler(sets).step_batch(phase, 3, *layout) for _ in range(2))
    other = _sampler(sets, offset=1)
    assert first.inputs.shape == (*layout, ROW - 1)
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert not np.array_equal(first.inputs, other.step_batch(phase, 3, *layout).inputs)
    assert other.epoch_rows == _sampler(sets).epoch_rows  # a new data stream keeps the run's length


def test_resolve_chat_sets_the_steps_the_packed_epochs_fill(chat_data):
    sets = discover_chat_sets(chat_data)
    resolved = resolve_chat(TINY_CHAT, sets)
    assert resolved.total_steps == _sampler(sets).total_rows // 16
    assert resolved.total_steps >= 16  # the session tests rely on at least 16 steps (about 21)
    assert (resolved.chat.mix, resolved.chat.epochs) == (TINY_CHAT.chat.mix, TINY_CHAT.chat.epochs)
    assert [name for name, _ in resolved.chat.data] == ["sft", "sft-qwen"]
    assert config_hash(NOVA_TINY, resolved) != config_hash(NOVA_TINY, TINY_CHAT)
    assert resolve_chat(resolved, sets) == resolved
    more = dataclasses.replace(TINY_CHAT, chat=ChatSettings((ChatData("sft"), ChatData("sft-qwen", 4)), 2))
    assert resolve_chat(more, sets).total_steps > resolved.total_steps


def test_a_missing_optional_dataset_is_skipped_with_a_warning(tmp_path, capsys):
    write_chat_set(tmp_path, "sft", range(160), range(1_000, 1_008))
    resolved = resolve_chat(TINY_CHAT, discover_chat_sets(tmp_path))
    assert resolved.chat.mix == (ChatData("sft"),)
    assert "optional chat dataset 'sft-qwen' is not attached" in capsys.readouterr().out


def test_a_missing_required_dataset_stops_the_run(tmp_path):
    write_chat_set(tmp_path, "sft-qwen", range(500, 540), range(0))
    with pytest.raises(FileNotFoundError, match=r"required chat datasets \['sft'\]"):
        resolve_chat(TINY_CHAT, discover_chat_sets(tmp_path))


def test_too_little_data_for_the_warm_up_is_refused(tmp_path):
    write_chat_set(tmp_path, "sft", range(3), range(0))
    with pytest.raises(ValueError, match="fills only 0 steps"):
        resolve_chat(TINY_CHAT, discover_chat_sets(tmp_path))


def test_validation_rows_are_fixed_and_count_only_assistant_tokens(chat_data):
    sampler = _sampler(discover_chat_sets(chat_data))
    first, again = sampler.val_batches(32, 4), sampler.val_batches(32, 4)
    assert sorted(first) == ["sft", "sft-qwen"]
    assert first["sft"].inputs.shape[0] <= 4 and first["sft"].inputs.shape[1] == 32
    assert np.array_equal(first["sft"].inputs, again["sft"].inputs)
    assert 0 < first["sft"].loss_mask.sum() < first["sft"].loss_mask.size


def test_a_conversation_longer_than_a_row_is_refused_before_training(tmp_path):
    writer = SftWriter(tmp_path / "sft", "train")
    writer.add([1] * 40, [0] * 40)
    writer.close()
    with pytest.raises(ValueError, match="40 tokens does not fit a row of 33"):
        _sampler(discover_chat_sets(tmp_path), chat=ChatSettings((ChatData("sft"),), 1))


def test_a_token_outside_the_vocabulary_is_refused(tmp_path):
    writer = SftWriter(tmp_path / "sft", "train")
    for _ in range(200):
        writer.add([1, 600, 2], [0, 1, 1])
    writer.close()
    sampler = _sampler(discover_chat_sets(tmp_path), chat=ChatSettings((ChatData("sft"),), 1))
    with pytest.raises(ValueError, match="token id 600"):
        sampler.step_batch(TINY_CHAT.phases[0], 0, 2, 8)


def test_validation_rows_come_from_across_the_whole_file(tmp_path):
    write_chat_set(tmp_path, "sft", range(160), range(1_000, 1_100))
    sampler = _sampler(discover_chat_sets(tmp_path), chat=ChatSettings((ChatData("sft"),), 1))
    batch = sampler.val_batches(32, 4)["sft"]
    keys = {_key(k): k for k in range(1_000, 1_100)}
    seen = []
    for inputs, targets, loss_mask in zip(*batch):
        row = [int(inputs[0]), *targets.tolist()]
        mask = [0, *(int(m) for m in loss_mask)]
        seen += [keys[c] for c in _split_row(row, mask)[0]]
    assert seen and max(seen) >= 1_050  # a file-order pick would hold only the first few conversations


def test_the_fingerprint_covers_the_chat_data_itself(tmp_path):
    chat = dataclasses.replace(TINY_CHAT, chat=ChatSettings((ChatData("sft"),), 2))
    write_chat_set(tmp_path / "a", "sft", range(0, 160), range(0))
    write_chat_set(tmp_path / "b", "sft", range(6, 166), range(0))  # other conversations, the very same lengths
    first, second = (resolve_chat(chat, discover_chat_sets(tmp_path / name)) for name in ("a", "b"))
    assert first.total_steps == second.total_steps
    assert config_hash(NOVA_TINY, first) != config_hash(NOVA_TINY, second)
