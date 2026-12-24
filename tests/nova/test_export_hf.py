from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nova.config import NOVA_1B, NOVA_TINY
from nova.export_hf import export_hf, hf_config, hf_tensors, reference_logits
from nova.model import forward, init_params, logits

TOKENS = [5, 17, 99, 3, 250, 42, 7, 300]


@pytest.fixture(scope="module")
def tiny_params():
    return init_params(NOVA_TINY, jax.random.PRNGKey(0))


def nova_logits(params, tokens):
    hidden = forward(params, jnp.asarray([tokens], dtype=jnp.int32), NOVA_TINY, remat=False)
    return np.asarray(logits(params, hidden)[0], dtype=np.float32)


def test_the_config_matches_the_apps_contract_for_nova_1b():
    assert hf_config(NOVA_1B) == {
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "vocab_size": 32768, "hidden_size": 2048, "intermediate_size": 5632,
        "num_hidden_layers": 20, "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128,
        "hidden_act": "silu", "rms_norm_eps": 1e-05, "rope_theta": 500000.0, "max_position_embeddings": 4096,
        "tie_word_embeddings": True, "attention_bias": False, "mlp_bias": False,
        "bos_token_id": None, "eos_token_id": 2, "pad_token_id": 3, "torch_dtype": "bfloat16"}


def test_every_matrix_is_transposed_and_the_head_is_tied(tiny_params):
    tensors = hf_tensors(tiny_params, NOVA_TINY)
    n, d, kv = NOVA_TINY.n_layers, NOVA_TINY.d_model, NOVA_TINY.n_kv_heads * NOVA_TINY.head_dim
    assert len(tensors) == 2 + 9 * n and "lm_head.weight" not in tensors
    assert tensors["model.embed_tokens.weight"].shape == (NOVA_TINY.vocab_size, d)
    assert tensors["model.layers.1.self_attn.k_proj.weight"].shape == (kv, d)
    assert tensors["model.layers.0.mlp.down_proj.weight"].shape == (d, NOVA_TINY.ffn_dim)
    want = np.asarray(tiny_params["layers"]["wq"][1].astype(jnp.bfloat16)).T
    assert np.array_equal(tensors["model.layers.1.self_attn.q_proj.weight"], want)
    assert all(str(t.dtype) == "bfloat16" for t in tensors.values())


def test_a_hugging_face_style_forward_on_the_exported_weights_matches_nova(tiny_params):
    got = reference_logits(hf_tensors(tiny_params, NOVA_TINY), hf_config(NOVA_TINY), TOKENS)
    assert got.shape == (len(TOKENS), NOVA_TINY.vocab_size)
    assert np.abs(got - nova_logits(tiny_params, TOKENS)).max() < 0.05


def test_export_writes_a_self_contained_folder_and_checks_itself(tiny_params, tmp_path):
    from safetensors.numpy import load_file

    tok = tmp_path / "hf-tokenizer"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}", encoding="utf-8")
    (tok / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 10**30}), encoding="utf-8")
    report = export_hf(tiny_params, NOVA_TINY, tmp_path / "out", tokenizer_dir=tok, prompts=[TOKENS])
    out = tmp_path / "out"
    assert json.loads((out / "config.json").read_text())["num_hidden_layers"] == NOVA_TINY.n_layers
    assert set(load_file(out / "model.safetensors")) == set(hf_tensors(tiny_params, NOVA_TINY))
    assert (out / "tokenizer.json").is_file()
    assert json.loads((out / "tokenizer_config.json").read_text())["model_max_length"] == 4096  # the app's limit
    generation = json.loads((out / "generation_config.json").read_text())
    assert generation["eos_token_id"] == 2 and "max_length" not in generation  # it would clash with max_new_tokens
    # the check compares the exact (float32) maths, not Nova's bf16 run: on real Nova bf16 rounding alone moved
    # logits by 1.5 (2026-11-03), so only a near-exact match proves the weights are right
    assert report["max_logit_diff"] < 1e-3 and report["greedy_agreement"] == 1.0 and report["prompts"] == 1


def test_export_refuses_a_folder_that_is_not_empty(tiny_params, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "old.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        export_hf(tiny_params, NOVA_TINY, tmp_path / "out")


def test_transformers_loads_the_folder_and_agrees_with_nova(tiny_params, tmp_path):
    torch = pytest.importorskip("torch")
    from transformers import LlamaForCausalLM

    export_hf(tiny_params, NOVA_TINY, tmp_path / "out", prompts=[TOKENS])
    model = LlamaForCausalLM.from_pretrained(tmp_path / "out", torch_dtype=torch.float32).eval()
    with torch.no_grad():
        got = model(torch.tensor([TOKENS])).logits[0].numpy()
    assert np.abs(got - nova_logits(tiny_params, TOKENS)).max() < 0.05


def test_the_export_hf_command_converts_an_exported_folder(corpus, tmp_path):
    from nova.cli import main

    pre = tmp_path / "pre"
    assert main(["train", "--data", str(corpus), "--out", str(pre), "--max-steps", "2",
                 "--model", "nova-tiny", "--preset", "debug"]) == 0
    out = tmp_path / "hf"
    assert main(["export-hf", "--params", str(pre / "nova-params-bf16"), "--out", str(out),
                 "--model", "nova-tiny"]) == 0
    assert (out / "model.safetensors").is_file() and json.loads((out / "config.json").read_text())["vocab_size"] == 512
