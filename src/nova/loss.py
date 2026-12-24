"""Masked next-token cross-entropy and z-loss, computed in sequence chunks to bound memory."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from nova.model import logits


def loss_sums(params: dict, hidden: jax.Array, targets: jax.Array, mask: jax.Array,
              chunk: int) -> tuple[jax.Array, jax.Array]:
    """Sums over masked positions of cross-entropy and of logsumexp squared (the z-loss term).

    hidden is [batch, seq, d]; targets and mask are [batch, seq]. The sequence is processed ``chunk``
    positions at a time (recomputed on the backward pass), so full [tokens x vocab] float32 logits never
    exist, and the batch dimension stays sharded across devices.
    """
    b, t, d = hidden.shape
    size = min(chunk, t)
    if t % size:
        raise ValueError(f"sequence length {t} is not divisible by the loss chunk {size}")
    n = t // size
    hs = hidden.reshape(b, n, size, d).swapaxes(0, 1)
    ys = targets.reshape(b, n, size).swapaxes(0, 1)
    ms = mask.reshape(b, n, size).swapaxes(0, 1).astype(jnp.float32)

    @jax.checkpoint
    def one(carry: tuple[jax.Array, jax.Array], xs: tuple) -> tuple[tuple[jax.Array, jax.Array], None]:
        h, y, m = xs
        scores = logits(params, h)
        lse = jax.nn.logsumexp(scores, axis=-1)
        target = jnp.take_along_axis(scores, y[..., None], axis=-1)[..., 0]
        return (carry[0] + jnp.sum((lse - target) * m), carry[1] + jnp.sum(lse * lse * m)), None

    zero = jnp.zeros((), jnp.float32)
    (ce_sum, z_sum), _ = jax.lax.scan(one, (zero, zero), (hs, ys, ms))
    return ce_sum, z_sum
