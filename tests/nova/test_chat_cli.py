from __future__ import annotations

import json

import pytest

from nova.chat import chat_prompt, trim_history
from nova.chat_data import discover_chat_sets, resolve_chat
from nova.cli import main
from nova.config import CHAT_DEBUG, NOVA_TINY, ChatData, config_hash, with_overrides

CHAT = ["--model", "nova-tiny", "--preset", "chat-debug"]


@pytest.fixture
def pretrained(corpus, tmp_path):
    out = tmp_path / "pre"
    assert main(["train", "--data", str(corpus), "--out", str(out), "--max-steps", "2",
                 "--model", "nova-tiny", "--preset", "debug"]) == 0
    return out


@pytest.fixture
def tokenizer_file(tmp_path, tiny_tok):
    path = tmp_path / "tokenizer.json"
    tiny_tok.save(str(path))
    return path


def _lines(monkeypatch, *lines):
    answers = iter(lines)

    def fake_input(prompt=""):
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)


def test_train_fine_tunes_a_pretrained_checkpoint(pretrained, chat_data, tmp_path):
    out = tmp_path / "chat"
    assert main(["train", "--data", str(chat_data), "--out", str(out), "--max-steps", "3",
                 "--init-from", str(pretrained), *CHAT]) == 0
    session = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert (session["start_step"], session["end_step"], session["init_from"]["mode"]) == (0, 3, "weights")


def test_the_mix_flag_replaces_the_preset_mix(chat_data, tmp_path):
    out = tmp_path / "chat"
    assert main(["train", "--data", str(chat_data), "--out", str(out), "--max-steps", "1", "--mix", "sft=1",
                 *CHAT]) == 0
    expected = resolve_chat(with_overrides(CHAT_DEBUG, mix=(ChatData("sft"),)), discover_chat_sets(chat_data))
    session = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert session["config_hash"] == config_hash(NOVA_TINY, expected)


def test_options_that_do_not_fit_the_preset_are_refused(chat_data, tmp_path, capsys):
    assert main(["train", "--data", str(chat_data), "--out", str(tmp_path / "a"), "--total-steps", "50", *CHAT]) == 2
    assert "length from the data" in capsys.readouterr().err
    assert main(["train", "--data", str(chat_data), "--out", str(tmp_path / "b"), "--mix", "sft=1",
                 "--model", "nova-tiny", "--preset", "debug"]) == 2
    assert "only for chat" in capsys.readouterr().err


def test_chat_answers_each_message_until_an_empty_line(pretrained, tokenizer_file, monkeypatch, capsys):
    _lines(monkeypatch, "hello", "def add(a, b):", "")
    assert main(["chat", "--params", str(pretrained / "nova-params-bf16"), "--tokenizer", str(tokenizer_file),
                 "--max-new", "4", *CHAT]) == 0
    assert capsys.readouterr().out.count("nova> ") == 2


def test_chat_ends_quietly_at_the_end_of_input(pretrained, tokenizer_file, monkeypatch, capsys):
    _lines(monkeypatch)
    assert main(["chat", "--params", str(pretrained / "nova-params-bf16"), "--tokenizer", str(tokenizer_file),
                 "--max-new", "4", *CHAT]) == 0
    assert "nova> " not in capsys.readouterr().out


def test_a_too_long_message_is_reported_and_the_chat_goes_on(pretrained, tokenizer_file, monkeypatch, capsys):
    _lines(monkeypatch, "word " * 5_000, "hello", "")
    assert main(["chat", "--params", str(pretrained / "nova-params-bf16"), "--tokenizer", str(tokenizer_file),
                 "--max-new", "4", *CHAT]) == 0
    captured = capsys.readouterr()
    assert "too long" in captured.err and captured.out.count("nova> ") == 1


def test_trim_history_drops_the_oldest_turns_first(tiny_tok):
    system, newest = {"role": "system", "content": "Be brief."}, {"role": "user", "content": "last"}
    turns = [{"role": role, "content": "word " * 30} for role in ("user", "assistant") * 3]
    history = [system, *turns, newest]
    context = len(chat_prompt(tiny_tok, [system, newest])) + 8
    assert trim_history(tiny_tok, history, 8, context) == [system, newest]
    assert trim_history(tiny_tok, history, 8, 100_000) == history
    with pytest.raises(ValueError, match="too long"):
        trim_history(tiny_tok, history, 8, context - 1)
