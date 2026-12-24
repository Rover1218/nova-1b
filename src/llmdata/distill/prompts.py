"""Numbered, seeded prompt specifications: coding tasks seeded from our own code, chat from a topic list."""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from tokenizers import Tokenizer

from llmdata.config import CODE_TARGETS, EOT_ID
from llmdata.distill.topics import PERSONAS, STYLES, TOPICS
from llmdata.shards import read_tokens
from llmdata.tok import decode

CODE_SHARE = 0.89  # of prompts; gives about 65% code tokens, since chat answers are long and nearly always kept
MULTI_TURN_SHARE = 0.20
MIN_LINES, MAX_LINES = 20, 80
MAX_LINE_CHARS = 300  # longer lines are minified code or data, not useful inspiration
MAX_SNIPPET_CHARS = 6_000  # keeps every prompt well inside the teacher's 8,192-token context
TASK_TYPES = MappingProxyType({"implement": 0.50, "fix-bug": 0.20, "explain": 0.15, "write-tests": 0.10,
                               "translate": 0.05})
DOC_TASK_TYPES = MappingProxyType({"implement": 0.70, "explain": 0.30})  # markdown is written, never run
NOT_TRANSLATED = frozenset({"markdown", "sql", "shell"})
_SEARCH = 50_000  # tokens searched around a random position for document boundaries

SnippetFn = Callable[[str, np.random.Generator], str]


@dataclass(frozen=True)
class PromptSpec:
    index: int
    kind: str  # "code" or "chat"
    language: str  # code language, or "english" for chat
    task_type: str  # code task type, or chat style
    seed_text: str  # code snippet (code) or topic (chat)
    source_language: str | None = None  # translate: the language the snippet is written in
    persona: str | None = None  # chat: who is asking
    turns: int = 1  # chat: number of user turns


def language_shares(targets: Mapping[str, int] = CODE_TARGETS) -> dict[str, float]:
    """Share of coding prompts per language: proportional to the square root of its pretraining tokens."""
    roots = {lang: math.sqrt(tokens) for lang, tokens in targets.items()}
    total = sum(roots.values())
    return {lang: value / total for lang, value in roots.items()}


def task_types_for(language: str) -> Mapping[str, float]:
    if language == "markdown":
        return DOC_TASK_TYPES
    if language in NOT_TRANSLATED:
        return MappingProxyType({task: share for task, share in TASK_TYPES.items() if task != "translate"})
    return TASK_TYPES


def _pick(rng: np.random.Generator, weights: Mapping[str, float]) -> str:
    names = list(weights)
    probs = np.array([weights[name] for name in names], dtype=np.float64)
    return names[int(rng.choice(len(names), p=probs / probs.sum()))]


def _code_spec(index: int, rng: np.random.Generator, snippet: SnippetFn) -> PromptSpec:
    language = _pick(rng, language_shares())
    task = _pick(rng, task_types_for(language))
    source = None
    if task == "translate":
        options = sorted(set(CODE_TARGETS) - NOT_TRANSLATED - {language})
        source = options[int(rng.integers(len(options)))]
    return PromptSpec(index, "code", language, task, snippet(source or language, rng), source_language=source)


def _chat_spec(index: int, rng: np.random.Generator) -> PromptSpec:
    turns = int(rng.integers(2, 4)) if rng.random() < MULTI_TURN_SHARE else 1
    style = sorted(STYLES)[int(rng.integers(len(STYLES)))]
    return PromptSpec(index, "chat", "english", style, TOPICS[int(rng.integers(len(TOPICS)))],
                      persona=PERSONAS[int(rng.integers(len(PERSONAS)))], turns=turns)


def prompt_spec(index: int, seed: int, snippet: SnippetFn) -> PromptSpec:
    """Prompt ``index`` is a pure function of ``(seed, index)`` and the code shards."""
    rng = np.random.default_rng([seed, index])
    if rng.random() < CODE_SHARE:
        return _code_spec(index, rng, snippet)
    return _chat_spec(index, rng)


def prompt_specs(start: int, stop: int, seed: int, snippet: SnippetFn) -> list[PromptSpec]:
    return [prompt_spec(index, seed, snippet) for index in range(start, stop)]


def teacher_test_specs(start: int, stop: int, seed: int, snippet: SnippetFn,
                       per_language: int = 10) -> list[PromptSpec]:
    """The teacher test: ``per_language`` 'implement' tasks for every language, numbered in a fixed order."""
    languages = sorted(CODE_TARGETS)
    specs = []
    for index in range(start, min(stop, per_language * len(languages))):
        language = languages[index // per_language]
        rng = np.random.default_rng([seed, index])
        specs.append(PromptSpec(index, "code", language, "implement", snippet(language, rng)))
    return specs


def code_shards(roots: Sequence[Path]) -> dict[str, list[Path]]:
    """Train shard paths per code language, from the llmdata chunk manifests found under ``roots``."""
    found: dict[str, list[Path]] = {}
    for root in roots:
        for manifest_path in sorted(Path(root).glob("**/manifest.json")):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for part in manifest.get("parts", []):
                key = part.get("source", "")
                if not key.startswith("code-"):
                    continue
                paths = [manifest_path.parent / key / shard["name"] for shard in part["train_shards"]
                         if shard["tokens"] > 0]
                found.setdefault(key[len("code-"):], []).extend(paths)
    return found


def _snippet(tokens: np.ndarray, tokenizer: Tokenizer, rng: np.random.Generator) -> str | None:
    if len(tokens) == 0:
        return None
    pos = int(rng.integers(0, len(tokens)))
    lo, hi = max(0, pos - _SEARCH), min(len(tokens), pos + _SEARCH)
    before = np.flatnonzero(tokens[lo:pos] == EOT_ID)
    after = np.flatnonzero(tokens[pos:hi] == EOT_ID)
    start = lo + int(before[-1]) + 1 if before.size else lo
    end = pos + int(after[0]) if after.size else hi
    window = _window(decode(tokenizer, tokens[start:end].tolist()).splitlines(), rng)
    return None if window is None else "\n".join(window)


def _window(lines: list[str], rng: np.random.Generator) -> list[str] | None:
    """20-80 consecutive lines, none longer than MAX_LINE_CHARS, at most MAX_SNIPPET_CHARS in total."""
    runs, start = [], 0
    for i, line in enumerate([*lines, "x" * (MAX_LINE_CHARS + 1)]):  # the sentinel closes the last run
        if len(line) > MAX_LINE_CHARS:
            if i - start >= MIN_LINES:
                runs.append((start, i))
            start = i + 1
    if not runs:
        return None
    lo, hi = runs[int(rng.integers(len(runs)))]
    count = int(rng.integers(MIN_LINES, min(MAX_LINES, hi - lo) + 1))
    first = int(rng.integers(lo, hi - count + 1))
    window = lines[first:first + count]
    while len(window) > MIN_LINES and len("\n".join(window)) > MAX_SNIPPET_CHARS:
        window = window[:-1]
    return window if len("\n".join(window)) <= MAX_SNIPPET_CHARS else None


class SnippetSampler:
    """A random 20-80 line window of one real document in the requested language."""

    def __init__(self, shards: Mapping[str, Sequence[Path]], tokenizer: Tokenizer, tries: int = 20) -> None:
        self._shards = {lang: tuple(paths) for lang, paths in shards.items() if paths}
        self._tokenizer = tokenizer
        self._tries = tries
        self._tokens: dict[Path, np.ndarray] = {}

    def __call__(self, language: str, rng: np.random.Generator) -> str:
        paths = self._shards.get(language)
        if not paths:
            raise ValueError(f"no code shards for language {language!r}")
        for _ in range(self._tries):
            path = paths[int(rng.integers(len(paths)))]
            if path not in self._tokens:
                self._tokens[path] = read_tokens(path)
            text = _snippet(self._tokens[path], self._tokenizer, rng)
            if text is not None:
                return text
        raise ValueError(f"no {language} document with at least {MIN_LINES} lines after {self._tries} tries")
