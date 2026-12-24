from __future__ import annotations

import dataclasses
import itertools
import json
import threading

import jax
import jax.numpy as jnp
import pytest

from nova.checkpoint import EXPORT_DIR, checkpoint_dir, restore_checkpoint
from nova.config import NOVA_TINY, config_hash
from nova.data import MixtureSampler, discover_sources
from nova.session import SessionOptions, run_session
from nova.train import abstract_state, make_mesh


def _records(out, kind):
    lines = (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, lines) if r["kind"] == kind]


def _params_at(out, step, cfg):
    target = abstract_state(NOVA_TINY, cfg, make_mesh())
    return restore_checkpoint(checkpoint_dir(out, step), target, config_hash(NOVA_TINY, cfg))["params"]


def test_resumed_training_is_bit_identical_to_uninterrupted(corpus, tiny_train, tmp_path):
    sources = discover_sources(corpus)
    run_session(NOVA_TINY, tiny_train, sources, SessionOptions(tmp_path / "straight", max_steps=10))
    run_session(NOVA_TINY, tiny_train, sources, SessionOptions(tmp_path / "first", max_steps=5))
    result = run_session(NOVA_TINY, tiny_train, sources,
                         SessionOptions(tmp_path / "second", resume_from=tmp_path / "first", max_steps=5))
    assert (result.start_step, result.end_step, result.stop_reason) == (5, 10, "max_steps")
    same = jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)),
                        _params_at(tmp_path / "straight", 10, tiny_train), _params_at(tmp_path / "second", 10, tiny_train))
    assert jax.tree.all(same)


def test_resume_carries_the_metrics_history_forward(corpus, tiny_train, tmp_path):
    sources = discover_sources(corpus)
    run_session(NOVA_TINY, tiny_train, sources, SessionOptions(tmp_path / "first", max_steps=4))
    run_session(NOVA_TINY, tiny_train, sources,
                SessionOptions(tmp_path / "second", resume_from=tmp_path / "first", max_steps=4))
    assert [r["step"] for r in _records(tmp_path / "second", "train")] == [2, 4, 6, 8]


def test_a_session_runs_to_the_final_step_across_both_phases(corpus, tiny_train, tmp_path):
    out = tmp_path / "out"
    result = run_session(NOVA_TINY, tiny_train, discover_sources(corpus), SessionOptions(out))
    assert (result.end_step, result.stop_reason, result.saved) == (12, "finished", True)
    phases = {r["phase"] for r in _records(out, "train")}
    assert phases == {"main", "anneal-long"}
    assert [r["step"] for r in _records(out, "val")] == [4, 8, 12]
    assert _records(out, "train")[-1]["loss"] < _records(out, "train")[0]["loss"]
    session = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert session["config_hash"] == config_hash(NOVA_TINY, tiny_train) and session["saved"] is True
    assert (out / EXPORT_DIR).is_dir() and checkpoint_dir(out, 12).is_dir()


def test_a_nan_loss_stops_without_saving(corpus, tiny_train, tmp_path):
    exploding = dataclasses.replace(tiny_train, peak_lr=1e30, warmup_steps=1, clip_norm=1e30)
    out = tmp_path / "out"
    result = run_session(NOVA_TINY, exploding, discover_sources(corpus), SessionOptions(out))
    assert result.stop_reason == "nan" and not result.saved
    assert not (out / "ckpt").exists() and not (out / EXPORT_DIR).exists()
    assert json.loads((out / "session.json").read_text(encoding="utf-8"))["stop_reason"] == "nan"
    assert _records(out, "stop")[0]["reason"] == "nan"


def test_the_time_budget_stops_cleanly_and_saves(corpus, tiny_train, tmp_path):
    ticks = itertools.count(step=600)  # every clock reading is 10 minutes later
    cfg = dataclasses.replace(tiny_train, time_budget_seconds=3_600)
    result = run_session(NOVA_TINY, cfg, discover_sources(corpus), SessionOptions(tmp_path / "out"),
                         clock=lambda: float(next(ticks)))
    assert result.stop_reason == "time_budget" and result.saved
    assert 0 < result.end_step < cfg.total_steps
    assert checkpoint_dir(tmp_path / "out", result.end_step).is_dir()


def test_resuming_from_a_folder_without_checkpoints_is_an_error(corpus, tiny_train, tmp_path):
    with pytest.raises(FileNotFoundError, match="no finished checkpoint"):
        run_session(NOVA_TINY, tiny_train, discover_sources(corpus),
                    SessionOptions(tmp_path / "out", resume_from=tmp_path / "empty"))


def test_samples_are_logged_when_a_tokenizer_is_given(corpus, tiny_train, tmp_path, tiny_tok):
    out = tmp_path / "out"
    run_session(NOVA_TINY, tiny_train, discover_sources(corpus), SessionOptions(out, max_steps=4, tokenizer=tiny_tok))
    samples = _records(out, "sample")
    assert samples and set(samples[0]["samples"]) == {"def fibonacci(n):", "The capital of France is",
                                                       "SELECT name FROM", "In photosynthesis, plants"}


def test_a_used_output_folder_is_refused_before_training(corpus, tiny_train, tmp_path):
    out = tmp_path / "out"
    run_session(NOVA_TINY, tiny_train, discover_sources(corpus), SessionOptions(out, max_steps=2))
    with pytest.raises(FileExistsError, match="empty --out folder"):
        run_session(NOVA_TINY, tiny_train, discover_sources(corpus),
                    SessionOptions(out, resume_from=out, max_steps=2))


def test_checkpoints_from_another_config_are_reported(corpus, tiny_train, tmp_path):
    sources = discover_sources(corpus)
    run_session(NOVA_TINY, tiny_train, sources, SessionOptions(tmp_path / "trial", max_steps=2))
    other = dataclasses.replace(tiny_train, peak_lr=1e-3)
    with pytest.raises(ValueError, match="different training config"):
        run_session(NOVA_TINY, other, sources, SessionOptions(tmp_path / "out", resume_from=tmp_path / "trial"))


def test_a_session_after_the_final_step_trains_nothing_but_still_saves(corpus, tiny_train, tmp_path):
    sources = discover_sources(corpus)
    run_session(NOVA_TINY, tiny_train, sources, SessionOptions(tmp_path / "done"))
    result = run_session(NOVA_TINY, tiny_train, sources,
                         SessionOptions(tmp_path / "again", resume_from=tmp_path / "done"))
    assert (result.start_step, result.end_step, result.stop_reason, result.saved) == (12, 12, "finished", True)
    assert checkpoint_dir(tmp_path / "again", 12).is_dir()


def test_an_invalid_later_phase_layout_is_refused_before_training(corpus, tiny_train, tmp_path):
    cfg = dataclasses.replace(tiny_train, micro_tokens=128)  # fills 8 devices at T=16 (phase 1), not at T=32
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="anneal-long"):
        run_session(NOVA_TINY, cfg, discover_sources(corpus), SessionOptions(out))
    assert not (out / "metrics.jsonl").exists()


def test_a_later_phase_needing_missing_data_is_refused_before_training(corpus, tiny_train, tmp_path):
    late = dataclasses.replace(tiny_train.phases[1], weights={"code": 0.5, "poetry": 0.5})
    cfg = dataclasses.replace(tiny_train, phases=(tiny_train.phases[0], late))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="poetry"):
        run_session(NOVA_TINY, cfg, discover_sources(corpus), SessionOptions(out))
    assert not (out / "metrics.jsonl").exists()


def test_a_data_offset_changes_the_batches_and_later_sessions_inherit_it(corpus, tiny_train, tmp_path):
    sources = discover_sources(corpus)
    run_session(NOVA_TINY, tiny_train, sources, SessionOptions(tmp_path / "start", max_steps=4))
    run_session(NOVA_TINY, tiny_train, sources, SessionOptions(tmp_path / "same", resume_from=tmp_path / "start",
                                                               max_steps=2))
    run_session(NOVA_TINY, tiny_train, sources, SessionOptions(tmp_path / "shifted", resume_from=tmp_path / "start",
                                                               max_steps=2, data_offset=1))
    run_session(NOVA_TINY, tiny_train, sources, SessionOptions(tmp_path / "next", resume_from=tmp_path / "shifted",
                                                               max_steps=2))
    same = _params_at(tmp_path / "same", 6, tiny_train)
    shifted = _params_at(tmp_path / "shifted", 6, tiny_train)
    assert not jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), same, shifted))
    offsets = {name: json.loads((tmp_path / name / "session.json").read_text(encoding="utf-8"))["data_offset"]
               for name in ("start", "same", "shifted", "next")}
    assert offsets == {"start": 0, "same": 0, "shifted": 1, "next": 1}


TIMING = ("tokens_per_s", "mfu", "elapsed_s", "data_wait_s")


def _untimed(out, kind):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in _records(out, kind)]


def test_a_session_with_read_ahead_trains_exactly_like_one_without(corpus, tiny_train, tmp_path):
    sources = discover_sources(corpus)
    for name, read_ahead in (("on", True), ("off", False)):  # to the end: across the phase change at step 10
        cfg = dataclasses.replace(tiny_train, read_ahead=read_ahead)
        assert run_session(NOVA_TINY, cfg, sources, SessionOptions(tmp_path / name)).end_step == 12
    on, off = tmp_path / "on", tmp_path / "off"
    assert _untimed(on, "train") == _untimed(off, "train")
    assert _records(on, "val") == _records(off, "val")
    same = jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), _params_at(on, 12, tiny_train),
                        _params_at(off, 12, tiny_train))
    assert jax.tree.all(same)


def test_train_lines_record_how_long_the_loop_waited_for_data(corpus, tiny_train, tmp_path):
    run_session(NOVA_TINY, tiny_train, discover_sources(corpus), SessionOptions(tmp_path / "out", max_steps=4))
    waits = [r["data_wait_s"] for r in _records(tmp_path / "out", "train")]
    assert len(waits) == 2 and all(isinstance(w, float) and w >= 0 for w in waits)


def test_a_read_error_during_a_session_ends_it_without_saving_and_leaves_no_thread(corpus, tiny_train, tmp_path,
                                                                                    monkeypatch):
    real = MixtureSampler.step_batch

    def failing(self, phase, step, n_micro, rows):
        if step == 3:
            raise OSError("disk gone")
        return real(self, phase, step, n_micro, rows)

    monkeypatch.setattr(MixtureSampler, "step_batch", failing)
    before = set(threading.enumerate())
    out = tmp_path / "out"
    with pytest.raises(OSError, match="disk gone"):
        run_session(NOVA_TINY, tiny_train, discover_sources(corpus), SessionOptions(out, max_steps=6))
    assert not (out / "ckpt").exists()
    started = [t for t in threading.enumerate() if t not in before and t.name.startswith("nova-read")]
    for thread in started:
        thread.join(timeout=2)
    assert [t.name for t in started if t.is_alive()] == []


def test_a_pretraining_checkpoint_carries_no_chat_dataset_record(corpus, tiny_train, tmp_path):
    import json

    run_session(NOVA_TINY, tiny_train, discover_sources(corpus), SessionOptions(tmp_path / "out", max_steps=2))
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in (tmp_path / "out").rglob("meta.json")]
    assert metas and all("chat_data" not in meta for meta in metas)
