"""Pretraining data: find llmdata token shards and draw deterministic mixture batches from them."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np

from llmdata.shards import TOKEN_DTYPE, read_tokens
from nova.config import Phase
from nova.reader import READ_THREADS, WindowReader


class Batch(NamedTuple):
    """targets[..., t] is the token after inputs[..., t]; the loss counts only positions where loss_mask is 1."""

    inputs: np.ndarray
    targets: np.ndarray
    loss_mask: np.ndarray


class TrainData(Protocol):
    """What a session trains on: pretraining's MixtureSampler or chat's PackedSampler (nova.chat_data)."""

    def check_phase(self, phase: Phase) -> None: ...

    def step_batch(self, phase: Phase, step: int, n_micro: int, rows: int) -> Batch: ...

    def val_batches(self, seq_len: int, count: int) -> dict[str, Batch]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class Shard:
    path: Path
    tokens: int


@dataclass(frozen=True)
class Source:
    key: str
    train: tuple[Shard, ...]
    val: Shard | None


def group_of(source_key: str) -> str:
    """Mixture group of a source: every ``code-<language>`` source is in group ``code``."""
    return "code" if source_key.startswith("code-") else source_key


def _shard(base: Path, entry: Mapping) -> Shard:
    path = base / entry["name"]
    if not path.is_file():
        raise FileNotFoundError(f"token file listed in a manifest is missing: {path}")
    expected = int(entry["tokens"]) * np.dtype(TOKEN_DTYPE).itemsize
    if path.stat().st_size != expected:
        raise ValueError(f"{path} has {path.stat().st_size} bytes but its manifest says {expected}")
    return Shard(path, int(entry["tokens"]))


def discover_sources(root: Path) -> dict[str, Source]:
    """Collect every source in the llmdata chunk manifests under ``root`` (any depth).

    A source split across chunks (web-a and web-b) becomes one source. JSON files named manifest.json
    that are not chunk manifests are ignored.
    """
    train: dict[str, list[Shard]] = {}
    val: dict[str, Shard] = {}
    tokenizers: set[str] = set()
    for path in sorted(Path(root).glob("**/manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if "parts" not in manifest or "tokenizer_sha256" not in manifest:
            continue
        tokenizers.add(manifest["tokenizer_sha256"])
        for part in manifest["parts"]:
            key = part["source"]
            base = path.parent / key
            train.setdefault(key, []).extend(_shard(base, entry) for entry in part["train_shards"])
            for entry in part.get("val_shards", []):
                if key in val:
                    raise ValueError(f"source {key!r} has validation data in more than one manifest")
                val[key] = _shard(base, entry)
    if not train:
        raise FileNotFoundError(f"no llmdata chunk manifest.json found under {root}")
    if len(tokenizers) > 1:
        raise ValueError(f"chunks were built with different tokenizers: {sorted(tokenizers)}")
    return {key: Source(key, tuple(shards), val.get(key)) for key, shards in sorted(train.items())}


class MixtureSampler:
    """Random training windows drawn by group weight, then shard size, then a uniform start offset.

    Everything random comes from ``(seed, step, micro)``, so resuming at a step reproduces its batches
    exactly and there is no loader state to save. A non-zero ``data_offset`` selects a different stream of
    batches, so a session that failed on a NaN or a loss spike can be re-run without repeating the failure.
    """

    def __init__(self, sources: Mapping[str, Source], seed: int, vocab_size: int, data_offset: int = 0,
                 read_threads: int = READ_THREADS) -> None:
        if data_offset < 0:
            raise ValueError(f"data_offset must be 0 or more, got {data_offset}")
        if read_threads < 0:
            raise ValueError(f"read_threads must be 0 (read one window at a time) or more, got {read_threads}")
        self._sources = dict(sources)
        groups: dict[str, list[Shard]] = {}
        for source in sources.values():
            groups.setdefault(group_of(source.key), []).extend(s for s in source.train if s.tokens > 0)
        self._groups = {name: tuple(shards) for name, shards in groups.items()}
        self._seed = seed
        self._vocab_size = vocab_size
        self._data_offset = data_offset
        self._reader = WindowReader(read_threads) if read_threads else None
        self._tokens: dict[Path, np.ndarray] = {}

    def check_phase(self, phase: Phase) -> None:
        """Raise ValueError if the phase draws from a group that no manifest provides."""
        missing = [name for name, weight in phase.weights.items() if weight > 0 and name not in self._groups]
        if missing:
            raise ValueError(f"phase {phase.name!r} needs data groups {missing}, which no manifest provides")

    def micro_batch(self, phase: Phase, step: int, micro: int, rows: int) -> Batch:
        self.check_phase(phase)
        return _shifted(self._read(phase, [self._draw(phase, step, micro, rows)])[0])

    def step_batch(self, phase: Phase, step: int, n_micro: int, rows: int) -> Batch:
        """All micro-batches of one optimizer step, stacked: arrays are [n_micro, rows, seq_len].

        Every window of the step is drawn first (the same random calls as one micro-batch at a time), then all of
        them are read together, so the reads of a step run in parallel.
        """
        self.check_phase(phase)
        return _shifted(self._read(phase, [self._draw(phase, step, micro, rows) for micro in range(n_micro)]))

    def val_batches(self, seq_len: int, count: int) -> dict[str, Batch]:
        """The fixed validation windows of every source that has a val.bin."""
        return {key: batch for key, source in self._sources.items()
                if (batch := val_windows(source, seq_len, count)) is not None}

    def close(self) -> None:
        """Stop the reading threads and close the token files."""
        if self._reader is not None:
            self._reader.close()

    def _draw(self, phase: Phase, step: int, micro: int, rows: int) -> list[tuple[Shard, int]]:
        """(shard, start token) of each row: a group by weight, then a shard by size, then a uniform start."""
        names = [name for name, weight in phase.weights.items() if weight > 0]
        weights = np.array([phase.weights[name] for name in names], dtype=np.float64)
        key = [self._seed, step, micro] if self._data_offset == 0 else [self._seed, step, micro, self._data_offset]
        rng = np.random.default_rng(key)
        groups = rng.choice(len(names), size=rows, p=weights / weights.sum())
        return [self._pick(names[group], phase.seq_len + 1, rng) for group in groups]

    def _pick(self, group: str, window: int, rng: np.random.Generator) -> tuple[Shard, int]:
        shards = [s for s in self._groups[group] if s.tokens >= window]
        if not shards:
            raise ValueError(f"group {group!r} has no shard with at least {window} tokens")
        sizes = np.array([s.tokens for s in shards], dtype=np.float64)
        shard = shards[rng.choice(len(shards), p=sizes / sizes.sum())]
        return shard, int(rng.integers(0, shard.tokens - window + 1))

    def _read(self, phase: Phase, draws: list[list[tuple[Shard, int]]]) -> np.ndarray:
        """int32 [len(draws), rows, seq_len + 1] tokens of the drawn windows."""
        window = phase.seq_len + 1
        picks = [pick for draw in draws for pick in draw]
        if self._reader is None:  # one window at a time through memory-mapped files, as before read_threads
            tokens = np.stack([self._memmap(shard.path)[start:start + window] for shard, start in picks])
        else:
            tokens = self._reader.read([(shard.path, start) for shard, start in picks], window)
        tokens = tokens.astype(np.int32).reshape(len(draws), -1, window)
        if tokens.max() >= self._vocab_size:
            raise ValueError(f"token id {int(tokens.max())} is outside the model's vocabulary of {self._vocab_size}")
        return tokens

    def _memmap(self, path: Path) -> np.ndarray:
        if path not in self._tokens:
            self._tokens[path] = read_tokens(path)
        return self._tokens[path]


def _shifted(tokens: np.ndarray) -> Batch:
    """Inputs, next-token targets and an all-ones mask from windows of seq_len + 1 tokens."""
    return Batch(tokens[..., :-1], tokens[..., 1:], np.ones(tokens[..., 1:].shape, dtype=np.float32))


def val_windows(source: Source, seq_len: int, count: int) -> Batch | None:
    """Up to ``count`` fixed windows at evenly spaced offsets of the source's val.bin (None if it has none)."""
    window = seq_len + 1
    if source.val is None or source.val.tokens < window:
        return None
    n = min(count, source.val.tokens // window)
    starts = np.linspace(0, source.val.tokens - window, n).round().astype(np.int64)
    tokens = read_tokens(source.val.path)
    rows = np.stack([tokens[s:s + window] for s in starts]).astype(np.int32)
    return Batch(rows[:, :-1], rows[:, 1:], np.ones((n, seq_len), dtype=np.float32))
