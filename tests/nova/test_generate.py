from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from nova.config import NOVA_TINY
from nova.generate import generate
from nova.model import forward, init_params, logits


def _params():
    return init_params(NOVA_TINY, jax.random.key(3))


def _greedy_by_hand(params, prompt, n):
    tokens = list(prompt)
    for _ in range(n):
        hidden = forward(params, jnp.asarray([tokens], jnp.int32), NOVA_TINY, remat=False)
        tokens.append(int(jnp.argmax(logits(params, hidden[:, -1]))))
    return tokens[len(prompt):]


def test_greedy_matches_step_by_step_argmax_for_prompts_of_different_lengths():
    params = _params()
    prompts = [[5, 6, 7], [9]]
    out = generate(params, NOVA_TINY, prompts, max_new=5)
    assert out == [_greedy_by_hand(params, p, 5) for p in prompts]


def test_tiny_top_p_keeps_only_the_most_likely_token():
    params = _params()
    greedy = generate(params, NOVA_TINY, [[1, 2, 3]], max_new=6)
    sampled = generate(params, NOVA_TINY, [[1, 2, 3]], max_new=6, temperature=1.0, top_p=1e-6, seed=4)
    assert sampled == greedy


def test_sampling_is_reproducible_with_a_seed():
    params = _params()
    a = generate(params, NOVA_TINY, [[1, 2]], max_new=8, temperature=1.0, top_p=0.9, seed=1)
    b = generate(params, NOVA_TINY, [[1, 2]], max_new=8, temperature=1.0, top_p=0.9, seed=1)
    assert a == b and len(a[0]) == 8


def test_output_stops_at_the_stop_token():
    params = _params()
    full = generate(params, NOVA_TINY, [[1, 2, 3]], max_new=6)[0]
    cut = generate(params, NOVA_TINY, [[1, 2, 3]], max_new=6, stop_id=full[2])[0]
    assert cut == full[:full.index(full[2])]


@pytest.mark.parametrize("kwargs", [{"prompts": [[]]}, {"temperature": -1.0}, {"top_p": 0.0}])
def test_invalid_requests_are_rejected(kwargs):
    args = {"prompts": [[1]], "max_new": 2, **kwargs}
    with pytest.raises(ValueError):
        generate(_params(), NOVA_TINY, **args)
