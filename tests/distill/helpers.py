"""Builders for distillation tests: fake code chunks and canned teacher outputs."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from tokenizers import Tokenizer

from llmdata.shards import ShardWriter
from llmdata.tok import encode_plain

FENCE = "`" * 3


def numbered_lines(prefix: str, count: int) -> str:
    return "\n".join(f"{prefix} line {i}" for i in range(count))


def write_code_chunk(root: Path, tokenizer: Tokenizer, docs: Mapping[str, Sequence[str]]) -> Path:
    """An llmdata chunk folder: code-<lang>/train_000.bin plus manifest.json."""
    root = Path(root)
    parts = []
    for language, texts in docs.items():
        writer = ShardWriter(root / f"code-{language}", "train", 10**9)
        for ids in encode_plain(tokenizer, list(texts)):
            writer.add_document(ids)
        parts.append({"source": f"code-{language}", "train_shards": [asdict(s) for s in writer.close()]})
    (root / "manifest.json").write_text(json.dumps({"tokenizer_sha256": "test", "parts": parts}), encoding="utf-8")
    return root


def implement_output(code: str = "def add(a, b):\n    return a + b", test: str = "assert add(2, 3) == 5") -> str:
    return ("<task>Write a function add(a, b) that returns the sum of two numbers.</task>\n"
            f"<solution>Use the + operator.\n\n{FENCE}python\n{code}\n{FENCE}</solution>\n"
            f"<tests>{test}\n</tests>")  # the tests are separate; the checker puts the code first
