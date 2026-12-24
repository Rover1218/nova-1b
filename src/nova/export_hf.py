"""nova export-hf: Nova's parameters as a Hugging Face ``LlamaForCausalLM`` folder.

No permutation of the rotary weights is needed: ``rotate_half`` matches how Nova pairs the numbers.
Nova multiplies ``x @ W`` with W as (in, out); PyTorch's Linear stores
(out, in), so every matrix is transposed; the embedding is tied to the output head and saved once.

The export checks itself: the saved weights are read back and run through ``reference_logits`` (a NumPy forward
pass written the Hugging Face way: transposed matrices, ``rotate_half`` RoPE, ``repeat_kv`` grouping), and its
logits must match Nova's own forward pass.
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from llmdata.config import IM_END_ID, PAD_ID
from nova.config import ModelConfig

MAX_POSITIONS = 4_096  # trained context: positions beyond it were never seen
MAX_LOGIT_DIFF = 0.05  # both sides in float32: a right export differs by ~1e-4 (real Nova at step 23,519: 7e-5)
MIN_GREEDY_AGREEMENT = 1.0  # the same next token at every position
CHECK_PROMPTS = ((1, 2, 3, 40, 100, 200), (17, 25, 100, 250, 300, 7), (5, 6, 7, 8, 9, 10, 11))  # token ids
LAYER_NAMES = (  # (Hugging Face name inside a layer, Nova name, transpose)
    ("input_layernorm", "attn_norm", False), ("self_attn.q_proj", "wq", True), ("self_attn.k_proj", "wk", True),
    ("self_attn.v_proj", "wv", True), ("self_attn.o_proj", "wo", True),
    ("post_attention_layernorm", "mlp_norm", False), ("mlp.gate_proj", "w_gate", True),
    ("mlp.up_proj", "w_up", True), ("mlp.down_proj", "w_down", True))


def hf_config(cfg: ModelConfig) -> dict:
    return {"architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "vocab_size": cfg.vocab_size, "hidden_size": cfg.d_model, "intermediate_size": cfg.ffn_dim,
            "num_hidden_layers": cfg.n_layers, "num_attention_heads": cfg.n_heads,
            "num_key_value_heads": cfg.n_kv_heads, "head_dim": cfg.head_dim,
            "hidden_act": "silu", "rms_norm_eps": cfg.norm_eps, "rope_theta": float(cfg.rope_theta),
            "max_position_embeddings": MAX_POSITIONS, "tie_word_embeddings": True, "attention_bias": False,
            "mlp_bias": False, "bos_token_id": None, "eos_token_id": IM_END_ID, "pad_token_id": PAD_ID,
            "torch_dtype": "bfloat16"}


def _bf16(x) -> np.ndarray:
    import jax.numpy as jnp

    return np.asarray(jnp.asarray(x).astype(jnp.bfloat16))


def hf_tensors(params: Mapping, cfg: ModelConfig) -> dict[str, np.ndarray]:
    """Hugging Face weight name → bf16 array; matrices transposed, no separate ``lm_head``."""
    tensors = {"model.embed_tokens.weight": _bf16(params["embed"]), "model.norm.weight": _bf16(params["final_norm"])}
    for i in range(cfg.n_layers):
        for hf_name, nova_name, transpose in LAYER_NAMES:
            weight = _bf16(params["layers"][nova_name][i])
            tensors[f"model.layers.{i}.{hf_name}.weight"] = np.ascontiguousarray(weight.T) if transpose else weight
    return tensors


def reference_logits(tensors: Mapping[str, np.ndarray], config: Mapping, tokens: Sequence[int]) -> np.ndarray:
    """Logits [len(tokens), vocab] from Hugging Face-named weights, computed the way LlamaForCausalLM does."""
    def w(name: str) -> np.ndarray:  # converted when used, so only one layer is in float32 at a time
        return np.asarray(tensors[name], dtype=np.float32)

    heads, kv_heads, head_dim = config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]
    eps, steps = config["rms_norm_eps"], len(tokens)
    inv_freq = 1.0 / config["rope_theta"] ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
    angles = np.outer(np.arange(steps, dtype=np.float32), inv_freq)
    cos, sin = np.cos(np.concatenate([angles, angles], -1)), np.sin(np.concatenate([angles, angles], -1))
    mask = np.triu(np.full((steps, steps), -np.inf, dtype=np.float32), 1)

    def norm(v: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + eps) * weight

    def rotate_half(v: np.ndarray) -> np.ndarray:
        return np.concatenate([-v[..., head_dim // 2:], v[..., :head_dim // 2]], axis=-1)

    def project(v: np.ndarray, name: str, n_heads: int) -> np.ndarray:
        return (v @ w(name).T).reshape(steps, n_heads, head_dim).transpose(1, 0, 2)

    x = w("model.embed_tokens.weight")[list(tokens)]
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}."
        h = norm(x, w(p + "input_layernorm.weight"))
        q, k, v = (project(h, p + "self_attn.q_proj.weight", heads), project(h, p + "self_attn.k_proj.weight", kv_heads),
                   project(h, p + "self_attn.v_proj.weight", kv_heads))
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        k, v = np.repeat(k, heads // kv_heads, axis=0), np.repeat(v, heads // kv_heads, axis=0)  # repeat_kv
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(head_dim) + mask
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        attended = (scores / scores.sum(axis=-1, keepdims=True)) @ v
        x = x + attended.transpose(1, 0, 2).reshape(steps, heads * head_dim) @ w(p + "self_attn.o_proj.weight").T
        h = norm(x, w(p + "post_attention_layernorm.weight"))
        gate, up = h @ w(p + "mlp.gate_proj.weight").T, h @ w(p + "mlp.up_proj.weight").T
        x = x + (gate / (1.0 + np.exp(-gate)) * up) @ w(p + "mlp.down_proj.weight").T
    return norm(x, w("model.norm.weight")) @ w("model.embed_tokens.weight").T


def _nova_logits(params: Mapping, cfg: ModelConfig, tokens: Sequence[int]) -> np.ndarray:
    """Nova's logits with its maths in float32. Its normal bf16 run rounds too much for a check: on real Nova
    (step 23,519) bf16 alone moved the logits by 1.5 and changed 1 next token in 6 (2026-11-03)."""
    import jax.numpy as jnp

    import nova.model as model

    normal, model.COMPUTE = model.COMPUTE, jnp.float32
    try:
        hidden = model.forward(params, jnp.asarray([list(tokens)], dtype=jnp.int32), cfg, remat=False)
        return np.asarray(model.logits(params, hidden)[0], dtype=np.float32)
    finally:
        model.COMPUTE = normal


def _copy_tokenizer(tokenizer_dir: Path, out: Path) -> None:
    for path in sorted(Path(tokenizer_dir).iterdir()):
        if path.is_file():
            shutil.copy2(path, out / path.name)
    config_path = out / "tokenizer_config.json"
    if config_path.is_file():  # its model_max_length is huge by default; Nova only knows 4,096 positions
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config_path.write_text(json.dumps({**config, "model_max_length": MAX_POSITIONS}, indent=2), encoding="utf-8")


class _Lazy:
    """A safetensors file read tensor by tensor, so the check never holds a second full copy of the model."""

    def __init__(self, handle) -> None:
        self._handle = handle

    def __getitem__(self, name: str) -> np.ndarray:
        return self._handle.get_tensor(name)


def export_hf(params: Mapping, cfg: ModelConfig, out_dir: Path, *, tokenizer_dir: Path | None = None,
              prompts: Sequence[Sequence[int]] = CHECK_PROMPTS) -> dict:
    """Write ``out_dir`` (config.json, generation_config.json, model.safetensors, the tokenizer files), then check
    the saved weights against Nova's own forward pass; raise if they disagree."""
    from safetensors import safe_open
    from safetensors.numpy import save_file

    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; export into a new folder")
    out.mkdir(parents=True, exist_ok=True)
    config = hf_config(cfg)
    save_file(hf_tensors(params, cfg), str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    # no max_length here: the app sets max_new_tokens, and transformers warns when both are set
    (out / "generation_config.json").write_text(json.dumps({"eos_token_id": IM_END_ID, "pad_token_id": PAD_ID},
                                                           indent=2), encoding="utf-8")
    if tokenizer_dir is not None:
        _copy_tokenizer(Path(tokenizer_dir), out)
    import jax
    import jax.numpy as jnp

    worst, agree, positions = 0.0, 0, 0
    as_saved = jax.tree.map(lambda x: jnp.asarray(x).astype(jnp.bfloat16), params)  # what the file holds (no-op on bf16)
    with safe_open(str(out / "model.safetensors"), framework="np") as saved:  # read back one tensor at a time
        checks = [(tokens, _nova_logits(as_saved, cfg, tokens), reference_logits(_Lazy(saved), config, tokens))
                  for tokens in prompts]
    for tokens, want, got in checks:
        diff = float(np.abs(want - got).max())
        if diff > MAX_LOGIT_DIFF:
            raise ValueError(f"the exported weights disagree with Nova: logits differ by {diff:.4f} on {list(tokens)}")
        worst = max(worst, diff)
        agree += int((want.argmax(-1) == got.argmax(-1)).sum())
        positions += len(tokens)
    if positions and agree / positions < MIN_GREEDY_AGREEMENT:
        raise ValueError(f"the exported weights pick a different next token at {positions - agree} of {positions} "
                         "positions")
    return {"max_logit_diff": round(worst, 5), "greedy_agreement": round(agree / positions, 4) if positions else None,
            "prompts": len(prompts), "files": sorted(p.name for p in out.iterdir())}
