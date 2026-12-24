"""Chat fine-tuning data: find the SFT arrays, pack whole conversations into rows, draw batches by step."""
from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from llmdata.config import PAD_ID
from nova.config import ChatSettings, Phase, TrainConfig
from nova.data import Batch

VAL_ORDER_SEED = 20261016  # fixed, not the run's seed: validation rows must not change between runs or sessions


@dataclass(frozen=True)
class ChatSplit:
    """``<split>_tokens.bin`` (uint16), ``<split>_mask.bin`` (uint8, 1 = learn) and the conversation offsets."""

    tokens: Path
    mask: Path
    offsets: np.ndarray  # int64: the start of each conversation, plus the final end

    @property
    def conversations(self) -> int:
        return len(self.offsets) - 1

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)


@dataclass(frozen=True)
class ChatSet:
    name: str  # the folder's name: "sft" (written by job llm-sft) or "sft-qwen" (job llm-sft-qwen)
    train: ChatSplit
    val: ChatSplit | None


def read_split(folder: Path, prefix: str) -> ChatSplit | None:
    """One split written by llmdata's SftWriter, checked against its offsets; None if absent or empty."""
    offsets_path = Path(folder) / f"{prefix}_offsets.npy"
    if not offsets_path.is_file():
        return None
    offsets = np.load(offsets_path).astype(np.int64)
    if len(offsets) < 2:
        return None
    if offsets[0] != 0 or np.any(np.diff(offsets) <= 0):
        raise ValueError(f"{offsets_path}: offsets must start at 0 and increase (no empty conversations)")
    split = ChatSplit(Path(folder) / f"{prefix}_tokens.bin", Path(folder) / f"{prefix}_mask.bin", offsets)
    for path, itemsize in ((split.tokens, 2), (split.mask, 1)):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing next to {offsets_path.name}")
        expected = int(offsets[-1]) * itemsize
        if path.stat().st_size != expected:
            raise ValueError(f"{path} has {path.stat().st_size} bytes but its offsets say {expected}")
    return split


def split_digest(split: ChatSplit) -> str:
    """A fingerprint of a split's contents (offsets, tokens and mask): a rebuilt dataset gets a new one."""
    digest = hashlib.sha256(split.offsets.tobytes())
    for path in (split.tokens, split.mask):
        with open(path, "rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()[:16]


def discover_chat_sets(root: Path) -> dict[str, ChatSet]:
    """Every chat dataset under ``root`` (any depth), named by the folder that holds ``train_offsets.npy``."""
    found: dict[str, ChatSet] = {}
    for path in sorted(Path(root).glob("**/train_offsets.npy")):
        folder = path.parent
        if folder.name in found:
            raise ValueError(f"two chat datasets are named {folder.name!r}: "
                             f"{found[folder.name].train.tokens.parent} and {folder}")
        train = read_split(folder, "train")
        if train is None:
            raise ValueError(f"{folder}: the chat dataset has no training conversations")
        found[folder.name] = ChatSet(folder.name, train, read_split(folder, "val"))
    if not found:
        raise FileNotFoundError(f"no chat dataset (train_offsets.npy) found under {root}")
    return found


def pack_rows(lengths: np.ndarray, row_tokens: int) -> np.ndarray:
    """Where each row starts when items of these lengths fill rows in order, each kept whole; plus the end."""
    if len(lengths) == 0:
        return np.zeros(1, dtype=np.int64)
    starts, used = [0], 0
    for i, n in enumerate(lengths.tolist()):
        if n > row_tokens:
            raise ValueError(f"a conversation of {n} tokens does not fit a row of {row_tokens}")
        if used + n > row_tokens:
            starts.append(i)
            used = 0
        used += n
    starts.append(len(lengths))
    return np.asarray(starts, dtype=np.int64)


@dataclass(frozen=True)
class _Layout:
    sets: np.ndarray    # mix position of each conversation, in packing order
    convs: np.ndarray   # its index within that dataset
    starts: np.ndarray  # first conversation of each row, plus the end

    @property
    def rows(self) -> int:
        return len(self.starts) - 1


def pack_layout(splits: Sequence[ChatSplit], times: Sequence[int], row_tokens: int, seed: int, epoch: int,
                offset: int) -> _Layout:
    """One epoch: every conversation ``times`` over, shuffled by (seed, epoch[, offset]), packed into rows."""
    sets = np.concatenate([np.full(s.conversations * t, k, dtype=np.int32)
                           for k, (s, t) in enumerate(zip(splits, times))])
    convs = np.concatenate([np.tile(np.arange(s.conversations), t) for s, t in zip(splits, times)])
    lengths = np.concatenate([np.tile(s.lengths, t) for s, t in zip(splits, times)])
    order = np.random.default_rng([seed, epoch] if offset == 0 else [seed, epoch, offset]).permutation(len(sets))
    return _Layout(sets[order], convs[order], pack_rows(lengths[order], row_tokens))


def _batch(tokens: np.ndarray, mask: np.ndarray, vocab_size: int) -> Batch:
    if tokens.max() >= vocab_size:
        raise ValueError(f"token id {int(tokens.max())} is outside the model's vocabulary of {vocab_size}")
    return Batch(tokens[..., :-1], tokens[..., 1:], mask[..., 1:].astype(np.float32))


class PackedSampler:
    """Chat batches: whole conversations packed into rows of ``seq_len + 1`` tokens.

    Each epoch shuffles every conversation of the mix (a dataset ``times`` times over) with ``(seed, epoch)`` and
    fills rows in that order, never splitting one; the rest of a row is <|pad|> with mask 0. Rows follow each
    other epoch after epoch, so the batch for a step depends only on ``(seed, step)`` and a resumed session
    continues exactly. A non-zero ``data_offset`` (after a NaN or spike stop) shuffles each epoch differently;
    the epochs keep their offset-0 lengths, so the run's step count and fingerprint stay the same.
    """

    def __init__(self, sets: Mapping[str, ChatSet], chat: ChatSettings, seq_len: int, seed: int, vocab_size: int,
                 data_offset: int = 0) -> None:
        if data_offset < 0:
            raise ValueError(f"data_offset must be 0 or more, got {data_offset}")
        missing = [d.name for d in chat.mix if d.name not in sets]
        if missing:
            raise ValueError(f"the chat mix needs datasets {missing}, which are not attached")
        self._splits = tuple(sets[d.name].train for d in chat.mix)
        self._times = tuple(d.times for d in chat.mix)
        self._val = {d.name: sets[d.name].val for d in chat.mix if sets[d.name].val is not None}
        self._row = seq_len + 1
        self._seed, self._vocab_size, self._data_offset = seed, vocab_size, data_offset
        self._layouts: dict[tuple[int, int], _Layout] = {}
        self._arrays: dict[Path, np.ndarray] = {}
        self._val_cache: dict[tuple[int, int], dict[str, Batch]] = {}
        self.epoch_rows = tuple(self._layout(epoch, 0).rows for epoch in range(chat.epochs))

    @property
    def total_rows(self) -> int:
        return sum(self.epoch_rows)

    def check_phase(self, phase: Phase) -> None:
        if phase.seq_len + 1 != self._row:
            raise ValueError(f"phase {phase.name!r} has seq_len {phase.seq_len}, but the chat rows hold "
                             f"{self._row} tokens")

    def step_batch(self, phase: Phase, step: int, n_micro: int, rows: int) -> Batch:
        """All micro-batches of one optimizer step, stacked: arrays are [n_micro, rows, seq_len]."""
        self.check_phase(phase)
        first = step * phase.batch_seqs
        if first + n_micro * rows > self.total_rows:
            raise IndexError(f"step {step} is past the end of the chat data ({self.total_rows} rows)")
        tokens, mask = (np.stack(a) for a in zip(*(self.row(first + i) for i in range(n_micro * rows))))
        shape = (n_micro, rows, self._row)
        return _batch(tokens.reshape(shape), mask.reshape(shape), self._vocab_size)

    def close(self) -> None:
        """Nothing to release: the chat arrays are memory-mapped and read on the calling thread."""

    def row(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Tokens and mask of packed row ``index``, counting rows epoch after epoch."""
        epoch, local = self._locate(index)
        layout = self._layout(epoch, self._data_offset)
        local %= layout.rows  # another data offset may pack an epoch into a few rows fewer
        items = range(int(layout.starts[local]), int(layout.starts[local + 1]))
        return self._fill([(self._splits[layout.sets[i]], int(layout.convs[i])) for i in items], self._row)

    def val_batches(self, seq_len: int, count: int) -> dict[str, Batch]:
        """Up to ``count`` rows per dataset of its validation conversations, drawn from across the whole file (the
        sources were written one after another) in a fixed order, so every session measures the same rows."""
        key = (seq_len, count)
        if key not in self._val_cache:
            batches = {}
            for name, split in self._val.items():
                order = np.random.default_rng(VAL_ORDER_SEED).permutation(split.conversations)
                starts = pack_rows(split.lengths[order], seq_len + 1)[:count + 1]
                rows = [self._fill([(split, int(order[c])) for c in range(int(a), int(b))], seq_len + 1)
                        for a, b in zip(starts[:-1], starts[1:])]
                tokens, mask = (np.stack(a) for a in zip(*rows))
                batches[name] = _batch(tokens, mask, self._vocab_size)
            self._val_cache[key] = batches
        return self._val_cache[key]

    def _locate(self, index: int) -> tuple[int, int]:
        for epoch, rows in enumerate(self.epoch_rows):
            if 0 <= index < rows:
                return epoch, index
            index -= rows
        raise IndexError(f"row past the end of the chat data ({self.total_rows} rows)")

    def _layout(self, epoch: int, offset: int) -> _Layout:
        if (epoch, offset) not in self._layouts:
            self._layouts[(epoch, offset)] = pack_layout(self._splits, self._times, self._row, self._seed, epoch,
                                                         offset)
        return self._layouts[(epoch, offset)]

    def _fill(self, items: Sequence[tuple[ChatSplit, int]], row_tokens: int) -> tuple[np.ndarray, np.ndarray]:
        tokens = np.full(row_tokens, PAD_ID, dtype=np.int32)
        mask = np.zeros(row_tokens, dtype=np.uint8)
        at = 0
        for split, conv in items:
            start, stop = int(split.offsets[conv]), int(split.offsets[conv + 1])
            tokens[at:at + stop - start] = self._read(split.tokens, np.uint16)[start:stop]
            mask[at:at + stop - start] = self._read(split.mask, np.uint8)[start:stop]
            at += stop - start
        return tokens, mask

    def _read(self, path: Path, dtype: type) -> np.ndarray:
        if path not in self._arrays:
            self._arrays[path] = np.memmap(path, dtype=dtype, mode="r")
        return self._arrays[path]


def resolve_chat(cfg: TrainConfig, sets: Mapping) -> TrainConfig:
    """This run's real config. Optional datasets that are not attached leave the mix, each dataset's content digest
    is recorded, and ``total_steps`` becomes the number of full steps the packed epochs fill. All are in the
    fingerprint, so a session refuses to resume a checkpoint trained on other data. A pretraining config comes
    back unchanged."""
    if cfg.chat is None:
        return cfg
    missing = [d.name for d in cfg.chat.mix if d.required and d.name not in sets]
    if missing:
        raise FileNotFoundError(f"required chat datasets {missing} are not attached; found {sorted(sets)}")
    for d in cfg.chat.mix:
        if d.name not in sets:
            print(f"warning: optional chat dataset {d.name!r} is not attached; training without it", flush=True)
    mix = tuple(d for d in cfg.chat.mix if d.name in sets)
    chat = dataclasses.replace(cfg.chat, mix=mix, data=tuple((d.name, split_digest(sets[d.name].train)) for d in mix))
    phase = cfg.phases[0]
    splits, times = [sets[d.name].train for d in chat.mix], [d.times for d in chat.mix]
    rows = sum(pack_layout(splits, times, phase.seq_len + 1, cfg.seed, epoch, 0).rows for epoch in range(chat.epochs))
    steps = rows // phase.batch_seqs
    if steps <= cfg.phases[-1].start_step:
        raise ValueError(f"the attached chat data fills only {steps} steps of {phase.batch_seqs} rows; more than "
                         f"{cfg.phases[-1].start_step} are needed")
    return dataclasses.replace(cfg, chat=chat, total_steps=steps)
