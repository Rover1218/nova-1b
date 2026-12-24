from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import PartitionSpec as P

from nova.config import NOVA_TINY, Phase, TrainConfig, micro_layout
from nova.data import Batch, MixtureSampler, discover_sources
from nova.train import (batch_losses, benchmark, check_health, decay_mask, init_state, make_eval_step, make_mesh,
                        make_train_step, padded_chunks, shard_spec, state_from_params, state_shardings,
                        validation_losses)
from tests.nova.helpers import TINY_TRAIN


def test_shard_spec_shards_the_largest_divisible_dimension():
    assert shard_spec((32_768, 2_048), 8) == P("data", None)
    assert shard_spec((20, 2_048, 5_632), 8) == P(None, None, "data")
    assert shard_spec((2_048,), 8) == P()
    assert shard_spec((3, 5), 8) == P()


def test_weight_decay_skips_norm_scales_even_when_stacked_per_layer():
    state = init_state(NOVA_TINY, TrainConfig(), make_mesh())
    mask = decay_mask(state["params"])
    assert mask["embed"] and mask["layers"]["wq"] and mask["layers"]["w_down"]
    assert not mask["layers"]["attn_norm"] and not mask["layers"]["mlp_norm"] and not mask["final_norm"]


def test_parameters_and_optimizer_state_are_sharded_over_8_devices():
    state = init_state(NOVA_TINY, TrainConfig(), make_mesh())
    embed = state["params"]["embed"]
    assert embed.sharding.spec == P("data", None)
    assert embed.addressable_shards[0].data.shape == (NOVA_TINY.vocab_size // 8, NOVA_TINY.d_model)
    mu = state["opt"][1][0].mu["embed"]
    assert mu.sharding.spec == P("data", None)


def _fixed_batch(cfg: TrainConfig, n_micro: int, rows: int, seq: int) -> Batch:
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, NOVA_TINY.vocab_size, size=(n_micro, rows, seq + 1), dtype=np.int32)
    return Batch(tokens[..., :-1], tokens[..., 1:], np.ones((n_micro, rows, seq), np.float32))


def test_tiny_model_memorises_a_small_batch():
    cfg = TrainConfig(total_steps=1_000, warmup_steps=10, peak_lr=1e-2, loss_chunk=16,
                      phases=(Phase("only", 0, 16, 16, {"code": 1.0}),))
    mesh = make_mesh()
    step = make_train_step(NOVA_TINY, cfg, mesh)
    state, batch = init_state(NOVA_TINY, cfg, mesh), _fixed_batch(cfg, 1, 16, 16)
    for _ in range(300):
        state, metrics = step(state, batch)
        # Wait for each step, as a session does (it reads the loss): hundreds of queued 8-device steps can jam
        # XLA on a 2-core machine, which then aborts the whole test process (GitHub's runner, 2026-10-17).
        metrics["loss"].block_until_ready()
    assert float(metrics["loss"]) < 0.1


def test_an_all_masked_batch_gives_zero_loss_not_nan():
    cfg = TrainConfig(total_steps=100, warmup_steps=10, loss_chunk=16, phases=(Phase("only", 0, 16, 16, {"c": 1}),))
    mesh = make_mesh()
    batch = _fixed_batch(cfg, 1, 16, 16)
    masked = Batch(batch.inputs, batch.targets, np.zeros_like(batch.loss_mask))
    _, metrics = make_train_step(NOVA_TINY, cfg, mesh)(init_state(NOVA_TINY, cfg, mesh), masked)
    assert float(metrics["loss"]) == 0.0 and float(metrics["grad_norm"]) == 0.0


def test_gradient_accumulation_matches_one_big_micro_batch():
    cfg = TrainConfig(total_steps=100, warmup_steps=10, loss_chunk=16, phases=(Phase("only", 0, 16, 16, {"c": 1}),))
    mesh = make_mesh()
    big = _fixed_batch(cfg, 1, 16, 16)
    split = Batch(*(a.reshape(2, 8, 16) for a in big))
    _, one = make_train_step(NOVA_TINY, cfg, mesh)(init_state(NOVA_TINY, cfg, mesh), big)
    _, two = make_train_step(NOVA_TINY, cfg, mesh)(init_state(NOVA_TINY, cfg, mesh), split)
    np.testing.assert_allclose(float(one["loss"]), float(two["loss"]), rtol=1e-5)
    np.testing.assert_allclose(float(one["grad_norm"]), float(two["grad_norm"]), rtol=1e-3)


def test_eight_devices_match_one_device():
    cfg = TrainConfig(total_steps=100, warmup_steps=10, loss_chunk=16, phases=(Phase("only", 0, 16, 16, {"c": 1}),))
    batch = _fixed_batch(cfg, 2, 8, 16)
    losses = []
    for devices in (jax.devices(), jax.devices()[:1]):
        mesh = make_mesh(devices)
        step, state = make_train_step(NOVA_TINY, cfg, mesh), init_state(NOVA_TINY, cfg, mesh)
        run = []
        for _ in range(3):
            state, metrics = step(state, batch)
            run.append(float(metrics["loss"]))
        losses.append(run)
    np.testing.assert_allclose(losses[0], losses[1], rtol=1e-3)


def test_padded_chunks_pad_the_last_piece_with_masked_rows():
    batch = Batch(np.ones((5, 4), np.int32), np.ones((5, 4), np.int32), np.ones((5, 4), np.float32))
    chunks = padded_chunks(batch, rows=4)
    assert [c.inputs.shape for c in chunks] == [(4, 4), (4, 4)]
    assert chunks[1].loss_mask.sum() == 4  # one real row, three padding rows


def test_validation_losses_per_source_and_group(corpus):
    cfg = dataclasses.replace(TrainConfig(), loss_chunk=16)
    mesh = make_mesh()
    state = init_state(NOVA_TINY, cfg, mesh)
    losses = validation_losses(make_eval_step(NOVA_TINY, cfg, mesh), state["params"], discover_sources(corpus),
                               seq_len=16, windows=5, rows=8)
    assert sorted(losses["sources"]) == ["code-python", "code-rust", "math", "textbooks", "web"]
    assert sorted(losses["groups"]) == ["code", "math", "textbooks", "web"]
    assert all(abs(v - np.log(NOVA_TINY.vocab_size)) < 1.0 for v in losses["groups"].values())


@pytest.mark.parametrize(("loss", "grad_norm", "recent", "expected"), [
    (float("nan"), 1.0, [], "nan"),
    (2.0, float("inf"), [], "nan"),
    (25.0, 1.0, [2.0] * 20, "spike"),
    (25.0, 1.0, [2.0] * 19, None),   # too little history to judge a spike
    (2.5, 1.0, [2.0] * 50, None),
])
def test_check_health(loss, grad_norm, recent, expected):
    assert check_health(loss, grad_norm, recent, spike_factor=10.0) == expected


def test_benchmark_reports_speed_for_a_phase(corpus, tiny_train):
    result = benchmark(NOVA_TINY, tiny_train, discover_sources(corpus), "anneal-long", steps=2)
    n_micro, rows = micro_layout(tiny_train, tiny_train.phases[1], 8)
    assert (result["seq_len"], result["micro_batches"], result["micro_rows"]) == (32, n_micro, rows)
    assert result["tokens_per_s"] > 0 and jnp.isfinite(result["loss"])


def test_benchmark_rejects_an_unknown_phase(corpus, tiny_train):
    with pytest.raises(ValueError, match="unknown phase"):
        benchmark(NOVA_TINY, tiny_train, discover_sources(corpus), "nope", steps=1)


def test_batch_losses_give_the_numbers_validation_losses_gives(corpus):
    mesh = make_mesh()
    params = init_state(NOVA_TINY, TINY_TRAIN, mesh)["params"]
    eval_step = make_eval_step(NOVA_TINY, TINY_TRAIN, mesh)
    sources = discover_sources(corpus)
    batches = MixtureSampler(sources, TINY_TRAIN.seed, NOVA_TINY.vocab_size).val_batches(16, 4)
    assert batch_losses(eval_step, params, batches, 8) == validation_losses(eval_step, params, sources, 16, 4, 8)


def test_batch_losses_skip_a_batch_with_nothing_to_learn():
    mesh = make_mesh()
    params = init_state(NOVA_TINY, TINY_TRAIN, mesh)["params"]
    blank = Batch(np.zeros((8, 16), np.int32), np.zeros((8, 16), np.int32), np.zeros((8, 16), np.float32))
    losses = batch_losses(make_eval_step(NOVA_TINY, TINY_TRAIN, mesh), params, {"sft": blank}, 8)
    assert losses == {"sources": {}, "groups": {}}


def test_state_from_params_starts_a_new_run_with_a_fresh_optimizer():
    mesh = make_mesh()
    weights = jax.tree.map(lambda x: x + 1.0, init_state(NOVA_TINY, TINY_TRAIN, mesh)["params"])
    state = state_from_params(NOVA_TINY, TINY_TRAIN, mesh, weights)
    assert int(state["step"]) == 0
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), state["params"], weights))
    assert all(not np.asarray(leaf).any() for leaf in jax.tree.leaves(state["opt"]))
    expected = state_shardings(NOVA_TINY, TINY_TRAIN, mesh)
    assert jax.tree.all(jax.tree.map(lambda x, s: x.sharding == s, state, expected))
