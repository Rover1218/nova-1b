"""Shared fixtures: a tiny tokenizer trained on code + English so tests run in seconds."""
from __future__ import annotations

import pytest

from llmdata.tok import train_tokenizer

TINY_CORPUS = (
    "def add(a, b):\n    return a + b\n",
    "The function returns a list of numbers.\n",
    "for (int i = 0; i < 10; i++) {\n\tprintf(\"%d\\n\", i);\n}\n",
    "SELECT name, email FROM users WHERE id = 42;\n",
    "fn main() {\n    println!(\"Hello, world!\");\n}\n",
    "Photosynthesis converts light energy into chemical energy.\n",
    "const total = items.reduce((sum, x) => sum + x, 0);\n",
)


@pytest.fixture(scope="session")
def tiny_tok():
    return train_tokenizer(list(TINY_CORPUS) * 40, vocab_size=400)
