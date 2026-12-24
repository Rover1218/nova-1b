"""The honesty round's short training: its preset and its one TPU job."""
from __future__ import annotations

import json

from nova.cli import main
from nova.config import TRAIN_PRESETS


def test_the_preset_is_short_gentle_and_trains_on_both_sets():
    cfg = TRAIN_PRESETS["honest"]
    assert [(d.name, d.times, d.required) for d in cfg.chat.mix] == [("sft-honest", 6, True), ("sft-replay", 1, True)]
    assert cfg.chat.epochs == 1 and cfg.peak_lr == 2e-5 and cfg.eval_every == 25
    assert {(p.seq_len, p.batch_seqs) for p in cfg.phases} == {(4_096, 64)}


def test_the_job_starts_from_the_finished_chat_model_with_weights_only(tmp_path):
    assert main(["make-kaggle-honest", "--username", "u", "--out", str(tmp_path)]) == 0
    job = tmp_path / "kernels" / "nova-honest"
    meta = json.loads((job / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_tpu"]
    assert sorted(meta["kernel_sources"]) == ["u/llm-sft-honest", "u/llm-tokenizer", "u/nova-chat-b"]
    script = (job / "run.py").read_text(encoding="utf-8")
    assert "'--preset', 'honest'" in script and "'--init-mode', 'weights'" in script
