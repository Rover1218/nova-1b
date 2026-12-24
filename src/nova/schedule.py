"""Warm-up / stable / decay (WSD) learning-rate schedule."""
from __future__ import annotations

import jax.numpy as jnp

from nova.config import TrainConfig


def learning_rate(cfg: TrainConfig, step: jnp.ndarray | int) -> jnp.ndarray:
    """Linear warm-up to the peak, constant, then linear decay to 0 over the last phase."""
    s = jnp.asarray(step, jnp.float32)
    warm = cfg.peak_lr * (s + 1.0) / cfg.warmup_steps
    decay_len = max(cfg.total_steps - cfg.decay_start, 1)
    decay = cfg.peak_lr * jnp.clip((cfg.total_steps - s) / decay_len, 0.0, 1.0)
    return jnp.where(s < cfg.warmup_steps, warm, jnp.where(s < cfg.decay_start, cfg.peak_lr, decay))
