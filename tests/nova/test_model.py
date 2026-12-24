from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from nova.config import NOVA_TINY
from nova.model import apply_rope, forward, init_params, logits, rope_tables


def _params():
    return init_params(NOVA_TINY, jax.random.key(0))


def test_parameter_count_matches_the_analytic_formula():
    sizes = jax.tree.leaves(jax.tree.map(lambda x: x.size, _params()))
    assert sum(sizes) == NOVA_TINY.param_count


def test_gqa_projections_have_fewer_kv_heads():
    layers = _params()["layers"]
    c = NOVA_TINY
    assert layers["wq"].shape == (c.n_layers, c.d_model, c.n_heads * c.head_dim)
    assert layers["wk"].shape == (c.n_layers, c.d_model, c.n_kv_heads * c.head_dim)


def test_output_layer_is_the_tied_embedding_with_float32_scores():
    params = _params()
    hidden = jax.random.normal(jax.random.key(5), (2, 3, NOVA_TINY.d_model)).astype(jnp.bfloat16)
    # bf16 inputs, but the products are summed and kept in float32: never rounded to bf16 (spec §3)
    embed = params["embed"].astype(jnp.bfloat16).astype(jnp.float32)
    expected = np.asarray(hidden, np.float32) @ np.asarray(embed).T
    assert set(params) == {"embed", "layers", "final_norm"}
    result = logits(params, hidden)
    assert result.dtype == jnp.float32
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


def test_changing_future_tokens_does_not_change_earlier_outputs():
    params = _params()
    tokens = jnp.arange(16, dtype=jnp.int32)[None] % NOVA_TINY.vocab_size
    changed = tokens.at[:, 10:].set(7)
    a, b = forward(params, tokens, NOVA_TINY), forward(params, changed, NOVA_TINY)
    np.testing.assert_array_equal(a[:, :10], b[:, :10])
    assert not np.array_equal(a[:, 10:], b[:, 10:])


def test_rope_scores_depend_only_on_relative_position():
    cos, sin = rope_tables(32, 16, 500_000.0)
    q = jax.random.normal(jax.random.key(1), (1, 1, 1, 16))
    k = jax.random.normal(jax.random.key(2), (1, 1, 1, 16))

    def score(m: int, n: int) -> float:
        qm = apply_rope(jnp.tile(q, (1, 32, 1, 1)), cos, sin)[0, m, 0]
        kn = apply_rope(jnp.tile(k, (1, 32, 1, 1)), cos, sin)[0, n, 0]
        return float(qm @ kn)

    assert abs(score(5, 2) - score(20, 17)) < 1e-4
    assert abs(score(5, 2) - score(5, 4)) > 1e-4


def test_rematerialization_does_not_change_the_result():
    params = _params()
    tokens = jnp.arange(12, dtype=jnp.int32).reshape(2, 6)
    np.testing.assert_array_equal(forward(params, tokens, NOVA_TINY, remat=True),
                                  forward(params, tokens, NOVA_TINY, remat=False))


def test_residual_output_projections_use_the_smaller_init():
    layers = _params()["layers"]
    assert float(jnp.std(layers["wo"])) < 0.6 * float(jnp.std(layers["wq"]))
