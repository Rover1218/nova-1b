"""Nova: a Llama-style decoder written as plain JAX functions over a nested-dict parameter tree."""
from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp

from nova.config import ModelConfig

COMPUTE = jnp.bfloat16


def init_params(cfg: ModelConfig, key: jax.Array) -> dict:
    """float32 master weights; per-layer arrays are stacked on a leading layer axis for lax.scan."""
    keys = jax.random.split(key, 8)
    n, d, h, kv, hd, f = cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.ffn_dim
    std, out_std = cfg.init_std, cfg.init_std / math.sqrt(2 * n)

    def normal(k: jax.Array, shape: tuple[int, ...], scale: float) -> jax.Array:
        return jax.random.normal(k, shape, jnp.float32) * scale

    return {
        "embed": normal(keys[0], (cfg.vocab_size, d), std),
        "layers": {
            "attn_norm": jnp.ones((n, d), jnp.float32),
            "wq": normal(keys[1], (n, d, h * hd), std),
            "wk": normal(keys[2], (n, d, kv * hd), std),
            "wv": normal(keys[3], (n, d, kv * hd), std),
            "wo": normal(keys[4], (n, h * hd, d), out_std),
            "mlp_norm": jnp.ones((n, d), jnp.float32),
            "w_gate": normal(keys[5], (n, d, f), std),
            "w_up": normal(keys[6], (n, d, f), std),
            "w_down": normal(keys[7], (n, f, d), out_std),
        },
        "final_norm": jnp.ones((d,), jnp.float32),
    }


def rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (normed * weight).astype(x.dtype)


def rope_tables(seq_len: int, head_dim: int, theta: float) -> tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
    angles = jnp.outer(jnp.arange(seq_len, dtype=jnp.float32), inv_freq)
    return jnp.cos(angles), jnp.sin(angles)


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Rotate pairs (first half, second half) of each head vector; x is [batch, seq, heads, head_dim]."""
    x1, x2 = jnp.split(x.astype(jnp.float32), 2, axis=-1)
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return jnp.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1).astype(x.dtype)


def _block(x: jax.Array, layer: dict, cos: jax.Array, sin: jax.Array, cfg: ModelConfig) -> jax.Array:
    b, t, _ = x.shape
    h = rms_norm(x, layer["attn_norm"], cfg.norm_eps)
    q = (h @ layer["wq"].astype(COMPUTE)).reshape(b, t, cfg.n_heads, cfg.head_dim)
    k = (h @ layer["wk"].astype(COMPUTE)).reshape(b, t, cfg.n_kv_heads, cfg.head_dim)
    v = (h @ layer["wv"].astype(COMPUTE)).reshape(b, t, cfg.n_kv_heads, cfg.head_dim)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    attn = jax.nn.dot_product_attention(q, k, v, is_causal=True).reshape(b, t, cfg.n_heads * cfg.head_dim)
    x = x + attn @ layer["wo"].astype(COMPUTE)
    h = rms_norm(x, layer["mlp_norm"], cfg.norm_eps)
    gated = jax.nn.silu(h @ layer["w_gate"].astype(COMPUTE)) * (h @ layer["w_up"].astype(COMPUTE))
    return x + gated @ layer["w_down"].astype(COMPUTE)


def forward(params: dict, tokens: jax.Array, cfg: ModelConfig, remat: bool = True,
            constrain: Callable[[jax.Array], jax.Array] = lambda x: x) -> jax.Array:
    """Final hidden states [batch, seq, d_model] in bfloat16 for token ids [batch, seq].

    ``constrain`` is applied to the residual stream after the embedding and after every layer; training
    uses it to keep activations sharded by batch, so XLA gathers weights (FSDP) instead of activations.
    """
    x = constrain(params["embed"].astype(COMPUTE)[tokens])
    cos, sin = rope_tables(tokens.shape[1], cfg.head_dim, cfg.rope_theta)

    def body(carry: jax.Array, layer: dict) -> tuple[jax.Array, None]:
        return constrain(_block(carry, layer, cos, sin, cfg)), None

    x, _ = jax.lax.scan(jax.checkpoint(body) if remat else body, x, params["layers"])
    return rms_norm(x, params["final_norm"], cfg.norm_eps)


def logits(params: dict, hidden: jax.Array) -> jax.Array:
    """Scores over the vocabulary, using the tied input embedding as the output layer.

    The inputs are bfloat16, but the products are summed and returned in float32, never rounded to bfloat16.
    """
    return jnp.matmul(hidden, params["embed"].astype(COMPUTE).T, preferred_element_type=jnp.float32)
