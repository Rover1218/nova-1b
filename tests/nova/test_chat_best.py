from __future__ import annotations

import json

import pytest

import nova.session as session_module
from llmdata.sft import render_chat
from llmdata.tok import encode_plain
from nova.chat import CHAT_SAMPLE_PROMPTS, chat_prompt, samples_markdown
from nova.chat_data import discover_chat_sets
from nova.checkpoint import checkpoint_dir
from nova.config import NOVA_TINY
from nova.session import BEST_DIR, SessionOptions, rising_evals, run_session


def _records(out, kind):
    lines = (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [r for r in map(json.loads, lines) if r["kind"] == kind]


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _fake_losses(monkeypatch, values):
    """Each evaluation reports the next of ``values`` as dataset sft's validation loss."""
    scores = iter(values)

    def fake(eval_step, params, batches, rows):
        value = next(scores)
        return {"sources": {"sft": value}, "groups": {"sft": value}}

    monkeypatch.setattr(session_module, "batch_losses", fake)


@pytest.mark.parametrize("scores, rises", [([], 0), ([3.0], 0), ([3.0, 2.0], 0), ([1.0, 2.0, 2.0], 0),
                                           ([1.0, 1.1], 1), ([3.0, 2.0, 2.5, 2.6, 2.7], 3)])
def test_rising_evals_counts_rises_back_from_the_newest(scores, rises):
    assert rising_evals(scores) == rises


def test_the_best_parameters_are_exported_and_recorded(monkeypatch, chat_data, tiny_chat, tmp_path):
    _fake_losses(monkeypatch, [3.0, 2.0, 2.5])
    out = tmp_path / "out"
    run_session(NOVA_TINY, tiny_chat, discover_chat_sets(chat_data), SessionOptions(out, max_steps=12))
    assert _json(out / "best.json") == {"step": 8, "val_loss": 2.0}
    assert (out / BEST_DIR).is_dir()
    assert [r["step"] for r in _records(out, "best")] == [4, 8]
    assert _json(out / "session.json")["best"] == {"step": 8, "val_loss": 2.0}


def test_three_rising_evaluations_stop_the_run_as_overfit(monkeypatch, chat_data, tiny_chat, tmp_path):
    _fake_losses(monkeypatch, [2.0, 2.1, 2.2, 2.3, 2.4])
    sets = discover_chat_sets(chat_data)
    out = tmp_path / "out"
    result = run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(out))
    assert (result.end_step, result.stop_reason, result.saved) == (16, "overfit", True)
    assert checkpoint_dir(out, 16).is_dir() and _json(out / "best.json")["step"] == 4
    again = run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(tmp_path / "again", resume_from=out))
    assert (again.start_step, again.end_step, again.stop_reason) == (16, 16, "overfit")  # overfit is final


def test_a_resumed_chat_run_keeps_its_earlier_best(monkeypatch, chat_data, tiny_chat, tmp_path):
    sets = discover_chat_sets(chat_data)
    _fake_losses(monkeypatch, [1.0, 5.0])
    run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(tmp_path / "first", max_steps=4))
    run_session(NOVA_TINY, tiny_chat, sets,
                SessionOptions(tmp_path / "second", resume_from=tmp_path / "first", max_steps=4))
    assert _json(tmp_path / "second" / "best.json") == {"step": 4, "val_loss": 1.0}
    assert (tmp_path / "second" / BEST_DIR).is_dir()


def test_an_output_folder_holding_a_best_model_is_refused(chat_data, tiny_chat, tmp_path):
    (tmp_path / "out" / BEST_DIR).mkdir(parents=True)
    with pytest.raises(FileExistsError, match=BEST_DIR):
        run_session(NOVA_TINY, tiny_chat, discover_chat_sets(chat_data), SessionOptions(tmp_path / "out"))


def test_chat_samples_are_logged_and_written_to_samples_md(chat_data, tiny_chat, tmp_path, tiny_tok):
    out = tmp_path / "out"
    run_session(NOVA_TINY, tiny_chat, discover_chat_sets(chat_data),
                SessionOptions(out, max_steps=2, tokenizer=tiny_tok))
    [sample] = _records(out, "sample")
    assert list(sample["samples"]) == list(CHAT_SAMPLE_PROMPTS)
    text = (out / "samples.md").read_text(encoding="utf-8")
    assert text.startswith("# Nova chat samples at step 2") and "## Who are you?" in text


def test_a_chat_prompt_ends_where_a_trained_reply_begins(tiny_tok):
    user = {"role": "user", "content": "hello"}
    ids, _ = render_chat(tiny_tok, [user, {"role": "assistant", "content": ""}])
    [newline] = encode_plain(tiny_tok, ["\n"])
    assert chat_prompt(tiny_tok, [user]) == ids[:-(1 + len(newline))]


def test_samples_markdown_lists_each_prompt_with_its_reply():
    text = samples_markdown(1200, {"Who are you?": " I am Nova.", "Hi": ""})
    assert text == "# Nova chat samples at step 1,200\n\n## Who are you?\n\nI am Nova.\n\n## Hi\n\n(empty reply)\n"


def test_pretraining_code_does_not_load_the_data_pipeline():
    """nova.cli and nova.session run every pretraining session: they must not pull in pyarrow (llmdata.sources)."""
    import subprocess
    import sys
    code = "import sys, nova.cli; print(sorted(m for m in ('pyarrow', 'llmdata.sources') if m in sys.modules))"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_an_overfit_found_by_the_last_evaluation_of_a_session_still_ends_the_run(monkeypatch, chat_data, tiny_chat,
                                                                                tmp_path):
    _fake_losses(monkeypatch, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    sets = discover_chat_sets(chat_data)
    first = run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(tmp_path / "a", max_steps=14))
    assert (first.end_step, first.stop_reason, first.saved) == (14, "overfit", True)  # evals 4, 8, 12 and 14
    for name, previous in (("b", "a"), ("c", "b")):
        later = run_session(NOVA_TINY, tiny_chat, sets, SessionOptions(tmp_path / name, resume_from=tmp_path / previous))
        assert (later.start_step, later.end_step, later.stop_reason) == (14, 14, "overfit")
        assert [r["step"] for r in _records(tmp_path / name, "val")] == [4, 8, 12, 14]  # no extra evaluation
