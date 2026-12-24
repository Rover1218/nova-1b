from __future__ import annotations

import pytest
from tokenizers import Tokenizer, pre_tokenizers

from llmdata.config import EOT_ID, IM_END_ID, SPECIAL_TOKENS
from llmdata.tok import decode, encode_plain, export_hf, file_sha256, load_tokenizer, train_tokenizer

HOSTILE = [
    "\t\tdef f():\r\n    return '😀'\x00\n",
    "नमस्ते दुनिया",
    "  leading spaces",
    "trailing spaces  ",
    "",
    "\n\n\n",
    "é 中文 Ωmega",
    "a" * 1000,
    "x = 2026 + 3.14\n",
]


@pytest.mark.parametrize("text", HOSTILE)
def test_round_trip_is_lossless(tiny_tok, text):  # spec R1
    [ids] = encode_plain(tiny_tok, [text])
    assert decode(tiny_tok, ids) == text


def test_special_token_ids_are_fixed(tiny_tok):  # spec R3
    assert [tiny_tok.token_to_id(t) for t in SPECIAL_TOKENS] == list(range(16))


def test_byte_alphabet_follows_special_tokens(tiny_tok):
    vocab = tiny_tok.get_vocab()
    byte_ids = sorted(vocab[ch] for ch in pre_tokenizers.ByteLevel.alphabet())
    assert byte_ids == list(range(16, 272))


@pytest.mark.parametrize("literal", ["<|endoftext|>", "<|im_end|>", "x<|im_start|>y"])
def test_literal_special_strings_encode_as_plain_text(tiny_tok, literal):  # spec R2
    [ids] = encode_plain(tiny_tok, [literal])
    assert all(i >= len(SPECIAL_TOKENS) for i in ids)
    assert decode(tiny_tok, ids) == literal


def test_load_restores_plain_text_encoding(tiny_tok, tmp_path):
    path = tmp_path / "tokenizer.json"
    tiny_tok.save(str(path))
    [ids] = encode_plain(load_tokenizer(path), ["<|im_end|>"])
    assert IM_END_ID not in ids


def test_encode_plain_rejects_tokenizer_that_parses_special_strings(tiny_tok):
    raw = Tokenizer.from_str(tiny_tok.to_str())  # the flag is not persisted, so this one parses specials
    with pytest.raises(ValueError, match="load_tokenizer"):
        encode_plain(raw, ["x"])


def test_digits_split_one_by_one(tiny_tok):
    [ids] = encode_plain(tiny_tok, ["2026"])
    assert [tiny_tok.id_to_token(i) for i in ids] == ["2", "0", "2", "6"]


def test_decode_keeps_special_tokens(tiny_tok):
    assert decode(tiny_tok, [EOT_ID]) == "<|endoftext|>"


def test_vocab_never_exceeds_request():
    assert train_tokenizer(["abc abd abe"] * 50, vocab_size=300).get_vocab_size() <= 300


def test_rejects_vocab_smaller_than_specials_plus_bytes():
    with pytest.raises(ValueError, match="272"):
        train_tokenizer(["x"], vocab_size=272)


def test_file_sha256_changes_with_content(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.write_bytes(b"one")
    second.write_bytes(b"two")
    assert file_sha256(first) != file_sha256(second)
    assert len(file_sha256(first)) == 64


def test_export_hf_matches_our_encoding(tiny_tok, tmp_path):  # spec R4
    transformers = pytest.importorskip("transformers")
    export_hf(tiny_tok, tmp_path / "hf")
    hf = transformers.PreTrainedTokenizerFast.from_pretrained(str(tmp_path / "hf"))
    text = "def add(a, b):\n    return a + b\n"
    assert hf(text, add_special_tokens=False)["input_ids"] == encode_plain(tiny_tok, [text])[0]
    rendered = hf.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    assert rendered == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    assert hf.eos_token_id == IM_END_ID
