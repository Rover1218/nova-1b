from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import pytest

from nova.chat_data import discover_chat_sets, resolve_chat
from nova.checkpoint import checkpoint_dir, restore_checkpoint
from nova.config import NOVA_TINY, config_hash
from nova.session import SessionOptions, run_session
from nova.train import abstract_state, make_mesh
from tests.nova.helpers import write_chat_set


def _records(out, kind):
    lines = (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, lines) if r["kind"] == kind]


def _params_at(out, step, cfg):
    target = abstract_state(NOVA_TINY, cfg, make_mesh())
    return restore_checkpoint(checkpoint_dir(out, step), target, config_hash(NOVA_TINY, cfg))["params"]


def test_a_chat_session_trains_to_the_end_of_the_packed_data(chat_data, tiny_chat, tmp_path):
    sets = discover_chat_sets(chat_data)
    resolved = resolve_chat(tiny_chat, sets)
    out = tmp_path / "out"
    result = run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(out))
    assert (result.end_step, result.stop_reason, result.saved) == (resolved.total_steps, "finished", True)
    session = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert session["config_hash"] == config_hash(NOVA_TINY, resolved)
    assert set(_records(out, "val")[0]["sources"]) == {"sft", "sft-qwen"}
    train = _records(out, "train")
    assert train[-1]["loss"] < train[0]["loss"]
    assert {r["phase"] for r in train} == {"chat-warmup", "chat"}


def test_a_resumed_chat_session_is_bit_identical_to_an_uninterrupted_one(chat_data, tiny_chat, tmp_path):
    sets = discover_chat_sets(chat_data)
    run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(tmp_path / "straight", max_steps=6))
    run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(tmp_path / "first", max_steps=3))
    result = run_session(NOVA_TINY, tiny_chat, sets,
                         SessionOptions(tmp_path / "second", resume_from=tmp_path / "first", max_steps=3))
    assert (result.start_step, result.end_step) == (3, 6)
    resolved = resolve_chat(tiny_chat, sets)
    same = jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), _params_at(tmp_path / "straight", 6, resolved),
                        _params_at(tmp_path / "second", 6, resolved))
    assert jax.tree.all(same)


def test_a_chat_session_without_its_required_dataset_stops_before_training(tiny_chat, tmp_path):
    write_chat_set(tmp_path / "input", "sft-qwen", range(500, 540), range(0))
    with pytest.raises(FileNotFoundError, match="required chat datasets"):
        run_session(NOVA_TINY, tiny_chat, discover_chat_sets(tmp_path / "input"), SessionOptions(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_a_resumed_chat_session_ignores_a_dataset_attached_after_it_started(chat_data, tiny_chat, tmp_path, capsys):
    # the spec (math set): a late optional dataset waits for the next fine-tuning round instead of breaking this one
    only_sft = tmp_path / "only-sft"
    write_chat_set(only_sft, "sft", range(0, 160), range(1_000, 1_008))
    run_session(NOVA_TINY, tiny_chat, discover_chat_sets(only_sft), SessionOptions(tmp_path / "first", max_steps=2))
    capsys.readouterr()  # the first session rightly warned that sft-qwen was not attached; only the second counts
    result = run_session(NOVA_TINY, tiny_chat, discover_chat_sets(chat_data),  # sft (same rows) and a new sft-qwen
                         SessionOptions(tmp_path / "second", resume_from=tmp_path / "first", max_steps=2))
    assert (result.start_step, result.end_step) == (2, 4)
    printed = capsys.readouterr().out
    assert "ignoring chat dataset 'sft-qwen'" in printed
    assert "'sft-qwen' is not attached" not in printed  # no contradicting "optional dataset missing" warning
    assert set(_records(tmp_path / "second", "val")[-1]["sources"]) == {"sft"}


def test_a_resumed_chat_session_names_a_dataset_it_trained_on_that_is_gone(chat_data, tiny_chat, tmp_path):
    run_session(NOVA_TINY, tiny_chat, discover_chat_sets(chat_data), SessionOptions(tmp_path / "first", max_steps=2))
    only_sft = tmp_path / "only-sft"
    write_chat_set(only_sft, "sft", range(0, 160), range(1_000, 1_008))  # sft-qwen deleted or not attached any more
    with pytest.raises(FileNotFoundError, match="'sft-qwen'.*trained on.*never delete or rebuild"):
        run_session(NOVA_TINY, tiny_chat, discover_chat_sets(only_sft),
                    SessionOptions(tmp_path / "second", resume_from=tmp_path / "first"))


def test_a_session_does_not_resume_a_chat_checkpoint_trained_on_another_version_of_its_data(tiny_chat, tmp_path):
    first, second = tmp_path / "first-data", tmp_path / "second-data"
    write_chat_set(first, "sft", range(0, 160), range(1_000, 1_008))
    write_chat_set(second, "sft", range(0, 150), range(1_000, 1_008))  # rebuilt with other rows: another digest
    run_session(NOVA_TINY, tiny_chat, discover_chat_sets(first), SessionOptions(tmp_path / "a", max_steps=2))
    with pytest.raises(ValueError, match="different training config"):
        run_session(NOVA_TINY, tiny_chat, discover_chat_sets(second),
                    SessionOptions(tmp_path / "b", resume_from=tmp_path / "a"))


def test_a_checkpoint_without_a_dataset_record_resumes_as_before(chat_data, tiny_chat, tmp_path):
    sets = discover_chat_sets(chat_data)
    run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(tmp_path / "first", max_steps=2))
    for meta_path in (tmp_path / "first").rglob("meta.json"):  # as saved before this change
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.pop("chat_data", None)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
    result = run_session(NOVA_TINY, tiny_chat, sets,
                         SessionOptions(tmp_path / "second", resume_from=tmp_path / "first", max_steps=2))
    assert (result.start_step, result.end_step) == (2, 4)


def _without_record(run_dir):
    for meta_path in run_dir.rglob("meta.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.pop("chat_data", None)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")


def test_a_dataset_outside_the_mix_is_not_announced_as_ignored(chat_data, tiny_chat, tmp_path, capsys):
    import dataclasses

    from nova.config import ChatData

    only_sft = dataclasses.replace(tiny_chat, chat=dataclasses.replace(tiny_chat.chat, mix=(ChatData("sft"),)))
    sets = discover_chat_sets(chat_data)  # sft-qwen is attached but not in this run's mix
    run_session(NOVA_TINY, only_sft, sets, SessionOptions(tmp_path / "first", max_steps=2))
    capsys.readouterr()
    result = run_session(NOVA_TINY, only_sft, sets,
                         SessionOptions(tmp_path / "second", resume_from=tmp_path / "first", max_steps=2))
    assert result.start_step == 2 and "ignoring" not in capsys.readouterr().out


def test_a_newer_checkpoint_of_another_kind_does_not_switch_the_protection_off(chat_data, tiny_chat, tmp_path):
    import shutil

    only_sft = tmp_path / "only-sft"
    write_chat_set(only_sft, "sft", range(0, 160), range(1_000, 1_008))
    run_session(NOVA_TINY, tiny_chat, discover_chat_sets(only_sft), SessionOptions(tmp_path / "first", max_steps=2))
    ckpt = tmp_path / "first" / "ckpt"
    shutil.copytree(ckpt / "step_00000002", ckpt / "step_00000100")  # e.g. a pretraining checkpoint, no record
    meta_path = ckpt / "step_00000100" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps({**{k: v for k, v in meta.items() if k != "chat_data"}, "step": 100,
                                     "config_hash": "another-run"}), encoding="utf-8")
    result = run_session(NOVA_TINY, tiny_chat, discover_chat_sets(chat_data),  # a late sft-qwen again
                         SessionOptions(tmp_path / "second", resume_from=tmp_path / "first", max_steps=2))
    assert (result.start_step, result.end_step) == (2, 4)


def test_without_a_record_a_newly_attached_dataset_is_still_refused(chat_data, tiny_chat, tmp_path):
    only_sft = tmp_path / "only-sft"
    write_chat_set(only_sft, "sft", range(0, 160), range(1_000, 1_008))
    run_session(NOVA_TINY, tiny_chat, discover_chat_sets(only_sft), SessionOptions(tmp_path / "first", max_steps=2))
    _without_record(tmp_path / "first")  # as saved before 2026-11-03
    with pytest.raises(ValueError, match="different training config"):
        run_session(NOVA_TINY, tiny_chat, discover_chat_sets(chat_data),
                    SessionOptions(tmp_path / "second", resume_from=tmp_path / "first"))
