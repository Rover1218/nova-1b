"""Builders for fake llmdata chunk outputs and tiny training configs."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from llmdata.config import IM_END_ID, IM_START_ID
from llmdata.sft import SftWriter
from nova.config import NO_WEIGHTS, ChatData, ChatSettings, Phase, TrainConfig

TINY_WEIGHTS = {"code": 0.5, "web": 0.3, "textbooks": 0.1, "math": 0.1}
TINY_TRAIN = TrainConfig(
    total_steps=12, warmup_steps=2,
    phases=(Phase("main", 0, 16, 32, TINY_WEIGHTS), Phase("anneal-long", 10, 32, 16, TINY_WEIGHTS)),
    micro_tokens=256, loss_chunk=8, log_every=2, eval_every=4, val_windows=4, peak_lr=3e-3,
)
GROUP_BASE = {"code-python": 0, "code-rust": 100, "web": 200, "textbooks": 300, "math": 400}


def pattern_tokens(base: int, n: int, seed: int) -> np.ndarray:
    """A learnable stream: repeating runs of 0..9 offset by ``base`` (so the source is visible in each token)."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, 10, size=n // 10 + 1)
    return (base + (np.arange(n) + np.repeat(starts, 10)[:n]) % 10).astype(np.uint16)


def write_chunk(root: Path, name: str, sources: Mapping[str, tuple[np.ndarray, np.ndarray | None]],
                tokenizer_sha: str = "sha-test") -> Path:
    """Write ``root/name`` like an llmdata chunk: <source>/train_000.bin, optional val.bin, manifest.json."""
    chunk = Path(root) / name
    parts = []
    for key, (train, val) in sources.items():
        folder = chunk / key
        folder.mkdir(parents=True, exist_ok=True)
        np.asarray(train, dtype=np.uint16).tofile(folder / "train_000.bin")
        part = {"source": key, "train_shards": [{"name": "train_000.bin", "tokens": int(len(train))}]}
        if val is not None:
            np.asarray(val, dtype=np.uint16).tofile(folder / "val.bin")
            part["val_shards"] = [{"name": "val.bin", "tokens": int(len(val))}]
        parts.append(part)
    manifest = {"chunk": name, "tokenizer_sha256": tokenizer_sha, "parts": parts}
    (chunk / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return chunk


def write_tiny_corpus(root: Path) -> Path:
    def stream(key: str, n: int, seed: int) -> np.ndarray:
        return pattern_tokens(GROUP_BASE[key], n, seed)

    write_chunk(root, "chunk-a", {
        "code-python": (stream("code-python", 6_000, 1), stream("code-python", 400, 2)),
        "code-rust": (stream("code-rust", 2_000, 3), stream("code-rust", 400, 4)),
        "web": (stream("web", 3_000, 5), stream("web", 400, 6)),
    })
    write_chunk(root, "chunk-b", {
        "web": (stream("web", 3_000, 7), None),
        "textbooks": (stream("textbooks", 2_000, 8), stream("textbooks", 400, 9)),
        "math": (stream("math", 2_000, 10), stream("math", 400, 11)),
    })
    return Path(root)


TINY_CHAT = TrainConfig(
    total_steps=100, warmup_steps=2,  # total_steps is replaced from the data by resolve_chat
    phases=(Phase("chat-warmup", 0, 32, 16, NO_WEIGHTS), Phase("chat", 2, 32, 16, NO_WEIGHTS)),
    micro_tokens=256, loss_chunk=8, log_every=2, eval_every=4, val_windows=4, peak_lr=3e-3,
    chat=ChatSettings((ChatData("sft"), ChatData("sft-qwen", 2, required=False)), epochs=2),
)


def tiny_conversation(k: int) -> tuple[list[int], list[int]]:
    """A learnable chat, different for every k below 2,500: the assistant repeats the user's tokens plus 200."""
    n = 3 + k % 6
    user = [10 + k % 50, 60 + k // 50 % 50, *(110 + (k + i) % 50 for i in range(n - 2))]
    ids = [IM_START_ID, 5, *user, IM_END_ID, IM_START_ID, 6, *(t + 200 for t in user), IM_END_ID]
    return ids, [0] * (n + 5) + [1] * (n + 1)


def write_chat_set(root: Path, name: str, train: range, val: range) -> Path:
    """Write ``root/name`` like llmdata's build-sft: train_* and val_* arrays of tiny conversations."""
    folder = Path(root) / name
    for prefix, ks in (("train", train), ("val", val)):
        writer = SftWriter(folder, prefix)
        for k in ks:
            writer.add(*tiny_conversation(k))
        writer.close()
    return folder


def write_tiny_chat_data(root: Path) -> Path:
    """A fake /kaggle/input with both chat datasets, each in its job's output folder."""
    write_chat_set(Path(root) / "llm-sft", "sft", range(0, 160), range(1_000, 1_008))
    write_chat_set(Path(root) / "llm-sft-qwen", "sft-qwen", range(500, 540), range(1_500, 1_504))
    return Path(root)
