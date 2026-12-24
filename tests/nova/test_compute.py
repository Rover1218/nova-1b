from __future__ import annotations

import numpy as np
import pytest

from nova.config import NOVA_TINY, PhaseCompute, micro_layout, with_overrides
from nova.data import MixtureSampler, discover_sources
from nova.session import SessionOptions, run_session
from nova.train import init_state, make_mesh, make_train_step, train_batch, train_steps


def test_bigger_pieces_hold_exactly_the_rows_step_batch_draws(corpus, tiny_train):
    sampler = MixtureSampler(discover_sources(corpus), tiny_train.seed, NOVA_TINY.vocab_size)
    phase = tiny_train.phases[0]
    drawn = sampler.step_batch(phase, 3, *micro_layout(tiny_train, phase, 8))
    bigger = with_overrides(tiny_train, compute=(PhaseCompute("main", 512),))
    joined = train_batch(sampler, bigger, 3, 8)
    assert joined.inputs.shape == (1, 32, 16)
    for a, b in zip(drawn, joined):
        assert np.array_equal(a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]))


def _one_step(cfg, batch, remat=True):
    mesh = make_mesh()
    _, metrics = make_train_step(NOVA_TINY, cfg, mesh, remat=remat)(init_state(NOVA_TINY, cfg, mesh), batch)
    return float(metrics["loss"]), float(metrics["grad_norm"])


def test_bigger_pieces_give_the_same_step_as_todays_pieces(corpus, tiny_train):
    sampler = MixtureSampler(discover_sources(corpus), tiny_train.seed, NOVA_TINY.vocab_size)
    bigger = with_overrides(tiny_train, compute=(PhaseCompute("main", 512),))
    today = _one_step(tiny_train, train_batch(sampler, tiny_train, 0, 8))
    joined = _one_step(bigger, train_batch(sampler, bigger, 0, 8))
    np.testing.assert_allclose(joined[0], today[0], rtol=1e-5)
    np.testing.assert_allclose(joined[1], today[1], rtol=1e-3)


def test_recompute_off_gives_the_same_step(corpus, tiny_train):
    batch = train_batch(MixtureSampler(discover_sources(corpus), tiny_train.seed, NOVA_TINY.vocab_size),
                        tiny_train, 0, 8)
    on, off = _one_step(tiny_train, batch, remat=True), _one_step(tiny_train, batch, remat=False)
    np.testing.assert_allclose(off[0], on[0], rtol=1e-5)
    np.testing.assert_allclose(off[1], on[1], rtol=1e-3)


def test_phases_with_the_same_recompute_share_one_train_step(tiny_train):
    mesh = make_mesh()
    shared = train_steps(NOVA_TINY, tiny_train, mesh)
    assert shared["main"] is shared["anneal-long"]
    split = train_steps(NOVA_TINY, with_overrides(tiny_train, compute=(PhaseCompute("main", remat=False),)), mesh)
    assert split["main"] is not split["anneal-long"]


def test_a_session_refuses_compute_settings_for_a_later_phase_before_training(corpus, tiny_train, tmp_path):
    cfg = with_overrides(tiny_train, compute=(PhaseCompute("anneal-long", 1_024),))  # 32 sequences, batch of 16
    with pytest.raises(ValueError, match="anneal-long"):
        run_session(NOVA_TINY, cfg, discover_sources(corpus), SessionOptions(tmp_path / "out", max_steps=2))
    assert not (tmp_path / "out" / "metrics.jsonl").exists()


def test_a_session_trains_with_bigger_pieces(corpus, tiny_train, tmp_path):
    cfg = with_overrides(tiny_train, compute=(PhaseCompute("main", 512),))
    result = run_session(NOVA_TINY, cfg, discover_sources(corpus), SessionOptions(tmp_path / "out", max_steps=4))
    assert (result.end_step, result.saved) == (4, True)
