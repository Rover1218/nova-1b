"""Text generation: greedy or temperature / top-p sampling, for training samples and later chat."""
from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from nova.config import ModelConfig
from nova.model import forward, logits

SAMPLE_PROMPTS = ("def fibonacci(n):", "The capital of France is", "SELECT name FROM", "In photosynthesis, plants")
_BUCKET = 64  # buffer lengths are rounded up to this, so only a few shapes are ever compiled


@partial(jax.jit, static_argnames=("cfg", "temperature", "top_p"))
def _next_token(params: dict, tokens: jax.Array, pos: jax.Array, key: jax.Array, cfg: ModelConfig,
                temperature: float, top_p: float) -> jax.Array:
    hidden = forward(params, tokens, cfg, remat=False)
    scores = logits(params, hidden[jnp.arange(tokens.shape[0]), pos - 1])
    if temperature == 0.0:
        return jnp.argmax(scores, axis=-1)
    scaled = scores / temperature
    probs = jax.nn.softmax(scaled, axis=-1)
    ordered = jnp.sort(probs, axis=-1)[:, ::-1]
    kept = jnp.sum(jnp.cumsum(ordered, axis=-1) - ordered < top_p, axis=-1)
    threshold = jnp.take_along_axis(ordered, (kept - 1)[:, None], axis=-1)
    return jax.random.categorical(key, jnp.where(probs >= threshold, scaled, -jnp.inf), axis=-1)


def generate(params: dict, cfg: ModelConfig, prompts: Sequence[Sequence[int]], max_new: int, *,
             temperature: float = 0.0, top_p: float = 1.0, seed: int = 0,
             stop_id: int | None = None) -> list[list[int]]:
    """Continue each prompt by ``max_new`` tokens (cut at ``stop_id``); temperature 0 means greedy."""
    if not prompts or any(len(p) == 0 for p in prompts):
        raise ValueError("every prompt needs at least one token")
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("temperature must be >= 0 and top_p in (0, 1]")
    lengths = np.array([len(p) for p in prompts])
    size = -(-(int(lengths.max()) + max_new) // _BUCKET) * _BUCKET
    buffer = np.zeros((len(prompts), size), dtype=np.int32)
    for row, prompt in enumerate(prompts):
        buffer[row, :len(prompt)] = prompt
    key = jax.random.key(seed)
    for i in range(max_new):
        key, sub = jax.random.split(key)
        pos = lengths + i
        token = _next_token(params, jnp.asarray(buffer), jnp.asarray(pos), sub, cfg, temperature, top_p)
        buffer[np.arange(len(prompts)), pos] = np.asarray(token)
    outputs = [buffer[row, n:n + max_new].tolist() for row, n in enumerate(lengths)]
    return [out[:out.index(stop_id)] if stop_id in out else out for out in outputs]
