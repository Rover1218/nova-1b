from __future__ import annotations

import collections

import numpy as np
import pytest

from llmdata.config import CODE_TARGETS
from llmdata.distill.prompts import (CODE_SHARE, MAX_LINES, MIN_LINES, NOT_TRANSLATED, SnippetSampler, code_shards,
                                     language_shares, prompt_spec, prompt_specs, task_types_for, teacher_test_specs)
from llmdata.distill.topics import PERSONAS, STYLES, TOPICS
from tests.distill.helpers import numbered_lines, write_code_chunk


def fake_snippet(language: str, rng: np.random.Generator) -> str:
    return f"{language} snippet {int(rng.integers(1000))}"


def test_there_are_200_distinct_chat_topics():
    assert len(TOPICS) == len(set(TOPICS)) == 200
    assert len(STYLES) >= 5 and len(PERSONAS) >= 5


def test_language_shares_follow_the_square_root_of_pretraining_tokens():
    shares = language_shares()
    assert set(shares) == set(CODE_TARGETS) and abs(sum(shares.values()) - 1) < 1e-9
    assert shares["python"] == pytest.approx(0.1506, abs=1e-3)
    assert shares["shell"] == pytest.approx(0.0412, abs=1e-3)


def test_markdown_is_never_run_and_sql_and_shell_are_never_translated():
    assert set(task_types_for("markdown")) == {"implement", "explain"}
    assert "translate" not in task_types_for("sql") and "translate" not in task_types_for("shell")
    assert "translate" in task_types_for("rust")


def test_the_same_index_always_gives_the_same_prompt():
    assert prompt_spec(7, 1, fake_snippet) == prompt_spec(7, 1, fake_snippet)
    assert prompt_specs(0, 50, 1, fake_snippet) != prompt_specs(0, 50, 2, fake_snippet)


def test_kinds_languages_and_task_types_match_their_shares():
    specs = prompt_specs(0, 20_000, 3, fake_snippet)
    code = [s for s in specs if s.kind == "code"]
    assert abs(len(code) / len(specs) - CODE_SHARE) < 0.015
    languages = collections.Counter(s.language for s in code)
    assert abs(languages["python"] / len(code) - language_shares()["python"]) < 0.015
    implements = sum(1 for s in code if s.task_type == "implement") / len(code)
    assert 0.48 < implements < 0.56  # 50% plus markdown's larger implement share


def test_translations_name_a_different_runnable_source_language():
    specs = [s for s in prompt_specs(0, 20_000, 4, fake_snippet) if s.task_type == "translate"]
    assert specs
    for spec in specs:
        assert spec.source_language not in NOT_TRANSLATED and spec.source_language != spec.language
        assert spec.seed_text.startswith(spec.source_language)


def test_chat_prompts_have_topic_style_persona_and_some_follow_ups():
    chat = [s for s in prompt_specs(0, 5_000, 5, fake_snippet) if s.kind == "chat"]
    assert all(s.seed_text in TOPICS and s.task_type in STYLES and s.persona in PERSONAS for s in chat)
    multi = sum(1 for s in chat if s.turns > 1) / len(chat)
    assert 0.15 < multi < 0.25 and max(s.turns for s in chat) == 3


def test_teacher_test_asks_ten_implement_tasks_per_language():
    specs = teacher_test_specs(0, 1_000, 1, fake_snippet)
    assert len(specs) == 10 * len(CODE_TARGETS)
    assert all(s.task_type == "implement" for s in specs)
    assert collections.Counter(s.language for s in specs) == {lang: 10 for lang in CODE_TARGETS}
    assert teacher_test_specs(5, 12, 1, fake_snippet) == specs[5:12]


def test_code_shards_come_from_manifests(tmp_path, tiny_tok):
    write_code_chunk(tmp_path / "a", tiny_tok, {"python": [numbered_lines("py", 30)]})
    write_code_chunk(tmp_path / "b", tiny_tok, {"rust": [numbered_lines("rs", 30)]})
    shards = code_shards([tmp_path])
    assert sorted(shards) == ["python", "rust"]
    assert all(path.is_file() for paths in shards.values() for path in paths)


def test_snippets_are_20_to_80_line_windows_of_one_real_document(tmp_path, tiny_tok):
    docs = [numbered_lines("alpha", 120), numbered_lines("beta", 25), "too short\nonly two lines"]
    sampler = SnippetSampler(code_shards([write_code_chunk(tmp_path, tiny_tok, {"python": docs})]), tiny_tok)
    for seed in range(30):
        lines = sampler("python", np.random.default_rng(seed)).splitlines()
        assert MIN_LINES <= len(lines) <= MAX_LINES
        prefix = lines[0].split()[0]
        numbers = [int(line.split()[-1]) for line in lines]
        assert all(line.startswith(prefix) for line in lines) and numbers == list(range(numbers[0], numbers[-1] + 1))


def test_a_language_without_shards_or_long_documents_is_an_error(tmp_path, tiny_tok):
    sampler = SnippetSampler(code_shards([write_code_chunk(tmp_path, tiny_tok, {"go": ["a\nb"]})]), tiny_tok, tries=3)
    with pytest.raises(ValueError, match="no code shards"):
        sampler("rust", np.random.default_rng(0))
    with pytest.raises(ValueError, match="at least 20 lines"):
        sampler("go", np.random.default_rng(0))


def test_code_prompts_are_sized_so_code_is_about_65_percent_of_kept_tokens():
    # Measured kept tokens per prompt (1,000-prompt run, 2026-10-14): code ~215 (about 60% fail their own tests),
    # chat ~965 (long and nearly always kept). 85% code prompts gave only 53% code tokens.
    code_tokens, chat_tokens = CODE_SHARE * 215, (1 - CODE_SHARE) * 965
    assert code_tokens / (code_tokens + chat_tokens) == pytest.approx(0.65, abs=0.015)


def test_snippets_skip_overlong_lines_and_stay_short(tmp_path, tiny_tok):
    # Confirmation run 2026-10-14: one snippet made a prompt longer than the teacher's 8,192 tokens.
    from llmdata.distill.prompts import MAX_LINE_CHARS, MAX_SNIPPET_CHARS

    long_line = "x = '" + "a" * 5_000 + "'"
    docs = ["\n".join([f"line {i}" for i in range(30)] + [long_line] + [f"tail {i}" for i in range(40)]),
            "\n".join(f"wide_{i} = '" + "b" * 280 + "'" for i in range(80))]
    sampler = SnippetSampler(code_shards([write_code_chunk(tmp_path, tiny_tok, {"python": docs})]), tiny_tok)
    for seed in range(40):
        text = sampler("python", np.random.default_rng(seed))
        lines = text.splitlines()
        assert MIN_LINES <= len(lines) <= MAX_LINES
        assert max(len(line) for line in lines) <= MAX_LINE_CHARS and len(text) <= MAX_SNIPPET_CHARS
