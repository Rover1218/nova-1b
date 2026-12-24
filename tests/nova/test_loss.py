from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nova.config import NOVA_TINY
from nova.loss import loss_sums
from nova.model import init_params, logits


def _setup(seq: int = 16):
    params = init_params(NOVA_TINY, jax.random.key(0))
    hidden = jax.random.normal(jax.random.key(1), (2, seq, NOVA_TINY.d_model)).astype(jnp.bfloat16)
    targets = jax.random.randint(jax.random.key(2), (2, seq), 0, NOVA_TINY.vocab_size)
    return params, hidden, targets


def test_chunked_loss_equals_unchunked():
    params, hidden, targets = _setup()
    mask = jnp.ones((2, 16))
    whole = loss_sums(params, hidden, targets, mask, chunk=16)
    chunked = loss_sums(params, hidden, targets, mask, chunk=4)
    np.testing.assert_allclose(whole, chunked, rtol=1e-5)


def test_masked_positions_contribute_nothing():
    params, hidden, targets = _setup()
    mask = jnp.ones((2, 16)).at[:, 8:].set(0)
    other_targets = targets.at[:, 8:].set(3)
    np.testing.assert_array_equal(loss_sums(params, hidden, targets, mask, 4),
                                  loss_sums(params, hidden, other_targets, mask, 4))


def test_sums_match_a_hand_computation():
    params, hidden, targets = _setup()
    mask = jnp.ones((2, 16)).at[1].set(0)
    scores = np.asarray(logits(params, hidden), dtype=np.float64)
    lse = np.log(np.exp(scores - scores.max(-1, keepdims=True)).sum(-1)) + scores.max(-1)
    target = np.take_along_axis(scores, np.asarray(targets)[..., None], -1)[..., 0]
    m = np.asarray(mask)
    ce, z = loss_sums(params, hidden, targets, mask, 8)
    np.testing.assert_allclose(float(ce), ((lse - target) * m).sum(), rtol=1e-4)
    np.testing.assert_allclose(float(z), (lse ** 2 * m).sum(), rtol=1e-4)


def test_sequence_must_divide_into_chunks():
    params, hidden, targets = _setup(seq=12)
    with pytest.raises(ValueError, match="not divisible"):
        loss_sums(params, hidden, targets, jnp.ones((2, 12)), chunk=8)
