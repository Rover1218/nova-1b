from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nova.chat_data import discover_chat_sets, resolve_chat
from nova.checkpoint import checkpoint_dir, read_meta, restore_checkpoint
from nova.config import NOVA_TINY, config_hash, with_overrides
from nova.data import discover_sources
from nova.session import SessionOptions, run_session
from nova.train import abstract_state, make_mesh


def _state_at(out, step, cfg):
    target = abstract_state(NOVA_TINY, cfg, make_mesh())
    return restore_checkpoint(checkpoint_dir(out, step), target, config_hash(NOVA_TINY, cfg))


def _equal(a, b) -> bool:
    return jax.tree.all(jax.tree.map(lambda x, y: bool(jnp.array_equal(x, y)), a, b))


def _session(out):
    return json.loads((out / "session.json").read_text(encoding="utf-8"))


@pytest.fixture
def pretrained(corpus, tiny_train, tmp_path):
    """A pretraining run's output folder with a checkpoint at step 4."""
    out = tmp_path / "pre"
    run_session(NOVA_TINY, tiny_train, discover_sources(corpus), SessionOptions(out, max_steps=4))
    return out


def test_weights_mode_starts_a_new_run_from_the_parameters_only(pretrained, chat_data, tiny_chat, tiny_train,
                                                               tmp_path):
    sets = discover_chat_sets(chat_data)
    out = tmp_path / "chat"
    result = run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(out, max_steps=0, init_from=pretrained))
    assert (result.start_step, result.end_step) == (0, 0)
    started, source = _state_at(out, 0, resolve_chat(tiny_chat, sets)), _state_at(pretrained, 4, tiny_train)
    assert _equal(started["params"], source["params"])
    assert all(not np.asarray(leaf).any() for leaf in jax.tree.leaves(started["opt"]))
    lineage = {"path": str(checkpoint_dir(pretrained, 4)), "config_hash": config_hash(NOVA_TINY, tiny_train),
               "step": 4, "mode": "weights"}
    assert _session(out)["init_from"] == lineage
    assert read_meta(checkpoint_dir(out, 0))["init_from"] == lineage
    assert not (out / "metrics.jsonl").exists()  # a new run: the pretraining history stays behind
    assert "init_from" not in read_meta(checkpoint_dir(pretrained, 4)) and _session(pretrained)["init_from"] is None


def test_full_mode_continues_the_whole_state_under_a_new_config(pretrained, corpus, tiny_train, tmp_path):
    finish = with_overrides(tiny_train, total_steps=8, anneal_start=6)
    out = tmp_path / "finish"
    options = SessionOptions(out, max_steps=0, init_from=pretrained, init_mode="full")
    result = run_session(NOVA_TINY, finish, discover_sources(corpus), options)
    assert (result.start_step, result.end_step) == (4, 4)
    assert _equal(_state_at(out, 4, finish), _state_at(pretrained, 4, tiny_train))
    session = _session(out)
    assert session["config_hash"] == config_hash(NOVA_TINY, finish) and session["init_from"]["mode"] == "full"
    lines = (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert [r["step"] for r in map(json.loads, lines) if r["kind"] == "train"] == [2, 4]  # history comes along


def test_init_from_is_ignored_once_the_run_has_its_own_checkpoint(pretrained, chat_data, tiny_chat, tmp_path):
    sets = discover_chat_sets(chat_data)
    run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(tmp_path / "a", max_steps=2, init_from=pretrained))
    result = run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(tmp_path / "b", resume_from=tmp_path / "a",
                                                                    max_steps=2, init_from=pretrained))
    assert (result.start_step, result.end_step) == (2, 4)
    lineage = _session(tmp_path / "b")["init_from"]
    assert (lineage["step"], lineage["mode"]) == (4, "weights")  # the lineage travels with the run


def test_init_from_a_folder_without_checkpoints_is_an_error(chat_data, tiny_chat, tmp_path):
    with pytest.raises(FileNotFoundError, match="--init-from"):
        run_session(NOVA_TINY, tiny_chat, discover_chat_sets(chat_data),
                    SessionOptions(tmp_path / "out", init_from=tmp_path))


def test_an_unknown_init_mode_is_refused(pretrained, chat_data, tiny_chat, tmp_path):
    with pytest.raises(ValueError, match="init_mode"):
        run_session(NOVA_TINY, tiny_chat, discover_chat_sets(chat_data),
                    SessionOptions(tmp_path / "out", init_from=pretrained, init_mode="optimizer"))
