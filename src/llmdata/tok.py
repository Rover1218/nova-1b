"""Our byte-level BPE tokenizer: training, loading, lossless encode/decode, Hugging Face export."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

from llmdata.config import SPECIAL_TOKENS, SPLIT_PATTERN, VOCAB_SIZE

CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
_MIN_VOCAB = len(SPECIAL_TOKENS) + 256


def _empty_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def train_tokenizer(texts: Iterable[str], vocab_size: int = VOCAB_SIZE, min_frequency: int = 2) -> Tokenizer:
    """Train byte-level BPE: special tokens get IDs 0-15, the 256 byte symbols 16-271, merges after that."""
    if vocab_size <= _MIN_VOCAB:
        raise ValueError(f"vocab_size must exceed {_MIN_VOCAB} (special tokens + 256 bytes), got {vocab_size}")
    tok = _empty_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    tok.encode_special_tokens = True
    return tok


def load_tokenizer(path: Path) -> Tokenizer:
    """Load tokenizer.json with special-token parsing off; tokenizer.json does not persist that setting."""
    tok = Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    return tok


def encode_plain(tok: Tokenizer, texts: Sequence[str]) -> list[list[int]]:
    """Encode texts so that literal special-token strings stay ordinary text (spec R2)."""
    if not tok.encode_special_tokens:
        raise ValueError("tokenizer parses special-token strings; obtain it from train_tokenizer or load_tokenizer")
    if not texts:
        return []
    return [enc.ids for enc in tok.encode_batch(list(texts), add_special_tokens=False)]


def decode(tok: Tokenizer, ids: Sequence[int]) -> str:
    return tok.decode(list(ids), skip_special_tokens=False)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def export_hf(tok: Tokenizer, out_dir: Path) -> None:
    """Save a transformers-compatible tokenizer with the ChatML chat template (spec R4)."""
    from transformers import PreTrainedTokenizerFast  # optional dependency: pip install llmdata[export]

    clone = Tokenizer.from_str(tok.to_str())
    clone.encode_special_tokens = False  # chat templates insert special tokens as text
    hf = PreTrainedTokenizerFast(
        tokenizer_object=clone,
        eos_token="<|im_end|>",
        pad_token="<|pad|>",
        additional_special_tokens=[t for t in SPECIAL_TOKENS if t not in ("<|im_end|>", "<|pad|>")],
    )
    hf.chat_template = CHAT_TEMPLATE
    hf.save_pretrained(str(out_dir))
