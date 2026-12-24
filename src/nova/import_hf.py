"""The published Hugging Face folder back into Nova's own parameters: the reverse of ``nova.export_hf``.

Used by the notebook "Look inside Nova", which needs Nova's own JAX code to show what happens in every layer.
"""
from __future__ import annotations

import json
from pathlib import Path

from nova.config import ModelConfig
from nova.export_hf import LAYER_NAMES, hf_config

SIZE_KEYS = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
             "num_key_value_heads", "head_dim")


def load_hf(folder: Path, cfg: ModelConfig) -> dict:
    """Nova's parameters (bf16) from a folder with ``config.json`` and ``model.safetensors``."""
    import jax.numpy as jnp
    from safetensors import safe_open

    folder = Path(folder)
    found, wanted = json.loads((folder / "config.json").read_text(encoding="utf-8")), hf_config(cfg)
    wrong = {key: (found.get(key), wanted[key]) for key in SIZE_KEYS if found.get(key) != wanted[key]}
    if wrong:
        raise ValueError(f"{folder} is not the model asked for; (found, wanted): {wrong}")
    with safe_open(str(folder / "model.safetensors"), framework="np") as saved:
        def layer_stack(hf_name: str, transpose: bool):
            parts = [saved.get_tensor(f"model.layers.{i}.{hf_name}.weight") for i in range(cfg.n_layers)]
            return jnp.stack([jnp.asarray(part.T if transpose else part) for part in parts])

        return {"embed": jnp.asarray(saved.get_tensor("model.embed_tokens.weight")),
                "layers": {nova_name: layer_stack(hf_name, transpose) for hf_name, nova_name, transpose in LAYER_NAMES},
                "final_norm": jnp.asarray(saved.get_tensor("model.norm.weight"))}
