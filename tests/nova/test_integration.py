"""End to end on real text: the repo's own code and docs, encoded with Nova's real tokenizer."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from llmdata.shards import ShardWriter
from llmdata.tok import encode_plain, file_sha256, load_tokenizer
from nova.config import NOVA_DEBUG, Phase, TrainConfig
from nova.data import discover_sources
from nova.session import SessionOptions, run_session

REPO = Path(__file__).resolve().parents[2]
TOKENIZER = Path(os.environ.get("NOVA_TOKENIZER", REPO / "tokenizer/tokenizer.json"))


def _write_source(out: Path, key: str, texts: list[str], tokenizer) -> dict:
    ids = encode_plain(tokenizer, texts)
    split = max(1, len(ids) // 10)
    val = ShardWriter(out / key, "val", 10**9, single_file=True)
    for doc in ids[:split]:
        val.add_document(doc)
    train = ShardWriter(out / key, "train", 10**9)
    for doc in ids[split:]:
        train.add_document(doc)
    return {"source": key, "val_shards": [vars(s) for s in val.close()],
            "train_shards": [vars(s) for s in train.close()]}


@pytest.mark.skipif(not TOKENIZER.is_file(), reason=f"real tokenizer not found at {TOKENIZER} (set NOVA_TOKENIZER)")
def test_debug_model_learns_real_code_and_english(tmp_path):
    tokenizer = load_tokenizer(TOKENIZER)
    code = [p.read_text(encoding="utf-8") for p in sorted((REPO / "src").rglob("*.py"))]
    records = (REPO / "docs").rglob("*.md")
    docs = [p.read_text(encoding="utf-8") for p in sorted(records)]
    chunk = tmp_path / "input" / "repo-text"
    parts = [_write_source(chunk, "code-python", code, tokenizer), _write_source(chunk, "web", docs, tokenizer)]
    (chunk / "manifest.json").write_text(json.dumps({"tokenizer_sha256": file_sha256(TOKENIZER), "parts": parts}),
                                         encoding="utf-8")
    weights = {"code": 0.5, "web": 0.5}
    cfg = TrainConfig(total_steps=120, warmup_steps=10, peak_lr=3e-3, micro_tokens=1_024, loss_chunk=64,
                      phases=(Phase("main", 0, 64, 16, weights), Phase("anneal-long", 100, 128, 8, weights)),
                      log_every=20, eval_every=60, val_windows=8)
    out = tmp_path / "out"
    result = run_session(NOVA_DEBUG, cfg, discover_sources(tmp_path / "input"),
                         SessionOptions(out, tokenizer=tokenizer))
    assert result.stop_reason == "finished"
    vals = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    val_losses = [r["groups"] for r in vals if r["kind"] == "val"]
    # Random guessing is ln(32768) = 10.4. The data is this repo's own files, so every code or docs change moves
    # these numbers (6.5-7.0 in October 2026): the bound checks that the model learns, not a particular value.
    assert val_losses[-1]["code"] < 8.0 and val_losses[-1]["web"] < 8.0
