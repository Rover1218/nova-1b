"""Chat (SFT) data: normalize rows to conversations, render ChatML with loss masks, write arrays."""
from __future__ import annotations

import collections
import contextlib
import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from tokenizers import Tokenizer

from llmdata.config import DEFAULT_WORKERS, IM_END_ID, IM_START_ID, SFT_MAX_TOKENS, SFT_VAL_PERCENT, SftSourceSpec
from llmdata.pii import scrub_pii
from llmdata.shards import to_uint16
from llmdata.sources import SourceFactory, iter_unit_rows
from llmdata.textclean import is_contaminated
from llmdata.tok import encode_plain
from llmdata.units import list_units

Message = dict[str, str]
ROLES = frozenset({"system", "user", "assistant"})
LENGTH_BUCKETS = (256, 512, 1024, 2048, 4096)
_FORMAT_COLUMNS = {
    "messages": ("messages",),
    "input_output": ("input", "output"),
    "instruction_output": ("instruction", "output"),
}

IDENTITY_QUESTIONS = (
    "What is your name?",
    "Who are you?",
    "Who made you?",
    "Who created you?",
    "Introduce yourself.",
    "What should I call you?",
    "Are you ChatGPT?",
    "Are you made by OpenAI?",
    "Which AI model are you?",
    "Tell me about yourself.",
    "What are you?",
    "Who built you?",
    "What's your name?",
    "Who developed you?",
    "Are you a human?",
    "Hi, who am I talking to?",
    "Can you tell me your name?",
    "Who trained you?",
    "What AI are you?",
    "Are you Claude or Gemini?",
)
IDENTITY_ANSWERS = (
    "I'm {name}, an AI assistant created by {creator}. I can write code in many programming languages "
    "and answer your questions.",
    "My name is {name}. I was built by {creator} to help with programming and general questions.",
    "I'm {name}, a language model trained from scratch by {creator}. Ask me to write or explain code, "
    "or just ask a question!",
    "You're talking to {name}, an AI assistant made by {creator}. I'm not a human; I'm a small language "
    "model that helps with code and questions.",
    "{name} here! {creator} created me. I can help you write code in Python, JavaScript, C++, Rust and "
    "more, and answer everyday questions.",
    "I am {name}, an AI model developed by {creator}. I'm happy to help with coding tasks or anything "
    "else you're curious about.",
    "I'm {name}. {creator} trained me from scratch to be a helpful coding and chat assistant.",
    "Hi! I'm {name}, an AI assistant built by {creator}. How can I help you today?",
    "I'm {name}, created by {creator}. I'm not ChatGPT, Claude or Gemini; I'm a separate, much smaller "
    "model focused on code and conversation.",
    "My name is {name} and I was made by {creator}. I can explain concepts, write programs and help "
    "debug code.",
)


def is_valid_conversation(messages: Sequence[Message]) -> bool:
    """Optional system message, then strictly alternating user/assistant turns ending with the assistant."""
    if not messages:
        return False
    for message in messages:
        content = message.get("content")
        if message.get("role") not in ROLES or not isinstance(content, str) or not content.strip():
            return False
    body = messages[1:] if messages[0]["role"] == "system" else messages
    if not body or len(body) % 2:
        return False
    return all(m["role"] == ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(body))


def to_messages(row: dict, fmt: str) -> list[Message] | None:
    """Convert one source row to a validated conversation, or None if it is unusable."""
    if fmt == "messages":
        raw = row.get("messages") or []
        if not all(isinstance(m, dict) for m in raw):
            return None
        messages = [{"role": m.get("role"), "content": m.get("content")} for m in raw]
    elif fmt == "input_output":
        messages = [{"role": "user", "content": row.get("input")}, {"role": "assistant", "content": row.get("output")}]
    elif fmt == "instruction_output":
        messages = [
            {"role": "user", "content": row.get("instruction")},
            {"role": "assistant", "content": row.get("output")},
        ]
    else:
        raise ValueError(f"unknown SFT format {fmt!r}")
    return messages if is_valid_conversation(messages) else None


def render_chat(tok: Tokenizer, messages: Sequence[Message]) -> tuple[list[int], list[int]]:
    """ChatML token ids and loss mask; the mask is 1 only on assistant content and its <|im_end|>."""
    headers = encode_plain(tok, [f"{m['role']}\n" for m in messages])
    bodies = encode_plain(tok, [m["content"] for m in messages])
    [newline] = encode_plain(tok, ["\n"])
    ids: list[int] = []
    mask: list[int] = []
    for message, header, body in zip(messages, headers, bodies):
        learn = 1 if message["role"] == "assistant" else 0
        ids.extend([IM_START_ID, *header, *body, IM_END_ID, *newline])
        mask.extend([0] * (1 + len(header)) + [learn] * (len(body) + 1) + [0] * len(newline))
    return ids, mask


def identity_conversations(model_name: str, creator_name: str) -> list[list[Message]]:
    """Every identity question paired with every answer template: 20 x 10 = 200 conversations."""
    if not model_name.strip() or not creator_name.strip():
        raise ValueError("model_name and creator_name must both be set to build identity conversations")
    return [
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer.format(name=model_name.strip(), creator=creator_name.strip())},
        ]
        for question in IDENTITY_QUESTIONS
        for answer in IDENTITY_ANSWERS
    ]


def _fraction(label: str) -> float:
    digest = hashlib.blake2b(label.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def keep_row(source_key: str, index: int, rate: float) -> bool:
    return rate >= 1.0 or _fraction(f"sample:{source_key}:{index}") < rate


def is_val(source_key: str, index: int | str) -> bool:
    return _fraction(f"val:{source_key}:{index}") < SFT_VAL_PERCENT / 100


class SftWriter:
    """Append conversations to ``<prefix>_tokens.bin`` (uint16) and ``<prefix>_mask.bin`` (uint8);
    ``close()`` writes ``<prefix>_offsets.npy`` (int64 start of each conversation, plus the final end)."""

    def __init__(self, out_dir: Path, prefix: str) -> None:
        self._dir = Path(out_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._prefix = prefix
        self._tokens: BinaryIO = open(self._dir / f"{prefix}_tokens.bin", "wb")
        self._mask: BinaryIO = open(self._dir / f"{prefix}_mask.bin", "wb")
        self._offsets: list[int] = [0]

    @property
    def conversations(self) -> int:
        return len(self._offsets) - 1

    def add(self, ids: Sequence[int], mask: Sequence[int]) -> None:
        if len(ids) != len(mask):
            raise ValueError("ids and mask must have the same length")
        mask_arr = np.asarray(mask, dtype=np.int64)
        if mask_arr.size and (int(mask_arr.min()) < 0 or int(mask_arr.max()) > 1):
            raise ValueError("mask values must be 0 or 1")
        to_uint16(ids).tofile(self._tokens)
        mask_arr.astype(np.uint8).tofile(self._mask)
        self._offsets.append(self._offsets[-1] + len(ids))

    def close(self) -> int:
        self._tokens.close()
        self._mask.close()
        np.save(self._dir / f"{self._prefix}_offsets.npy", np.asarray(self._offsets, dtype=np.int64))
        return self.conversations


def read_sft(out_dir: Path, prefix: str, limit: int | None = None) -> list[tuple[list[int], list[int]]]:
    directory = Path(out_dir)
    offsets = np.load(directory / f"{prefix}_offsets.npy")
    count = len(offsets) - 1 if limit is None else min(limit, len(offsets) - 1)
    if count <= 0:
        return []
    end = int(offsets[count])
    tokens = np.fromfile(directory / f"{prefix}_tokens.bin", dtype=np.uint16, count=end)
    mask = np.fromfile(directory / f"{prefix}_mask.bin", dtype=np.uint8, count=end)
    return [
        (tokens[start:stop].tolist(), mask[start:stop].tolist())
        for start, stop in zip(offsets[:count], offsets[1:count + 1])
    ]


@dataclass(frozen=True)
class SftContext:
    tokenizer: Tokenizer
    contamination: frozenset[str]
    source_factory: SourceFactory
    workers: int = DEFAULT_WORKERS
    max_tokens: int = SFT_MAX_TOKENS


def columns_for(spec: SftSourceSpec) -> tuple[str, ...]:
    columns = _FORMAT_COLUMNS[spec.fmt]
    columns = (*columns, "average_test_score") if spec.min_test_score is not None else columns
    return (*columns, spec.split_column) if spec.split_column else columns


def classify_row(spec: SftSourceSpec, index: int, row: dict,
                 contamination: frozenset[str]) -> tuple[str, list[Message] | None]:
    """Return ("ok", messages) or (reason, None) for one source row."""
    if not keep_row(spec.key, index, spec.sample_rate):
        return "not_sampled", None
    if spec.min_test_score is not None and (row.get("average_test_score") or 0.0) < spec.min_test_score:
        return "low_test_score", None
    messages = to_messages(row, spec.fmt)
    if messages is None:
        return "invalid", None
    if is_contaminated("\n".join(m["content"] for m in messages), contamination):
        return "contaminated", None
    return "ok", messages


def _iter_rows(spec: SftSourceSpec, ctx: SftContext) -> Iterator[dict]:
    source = ctx.source_factory(spec.repo, spec.revision, spec.patterns)
    columns = columns_for(spec)
    units = list_units(source.row_groups())  # file order; sampling uses stable hashes, so no shuffle is needed
    with contextlib.closing(iter_unit_rows(source, units, columns, ctx.workers)) as unit_rows:
        for _, rows in unit_rows:
            for i in range(len(rows[columns[0]])):
                yield {column: rows[column][i] for column in columns}


def _scrub_messages(messages: list[Message]) -> tuple[list[Message], int]:
    """Return new messages with personal data replaced, and how many replacements were made."""
    scrubbed: list[Message] = []
    replaced = 0
    for message in messages:
        content, counts = scrub_pii(message["content"])
        scrubbed.append({**message, "content": content})
        replaced += sum(counts.values())
    return scrubbed, replaced


def _length_bucket(n: int) -> str:
    for bound in LENGTH_BUCKETS:
        if n <= bound:
            return f"<={bound}"
    return f">{LENGTH_BUCKETS[-1]}"


def build_sft(specs: Sequence[SftSourceSpec], ctx: SftContext, out_dir: Path, model_name: str,
              creator_name: str, exclude: frozenset[str] = frozenset(), include_identity: bool = True) -> dict:
    """Build train/val SFT arrays plus ``stats.json``; identity conversations are appended last unless
    ``include_identity`` is False (a second dataset that is mixed with one that already has them)."""
    unknown = exclude - {spec.key for spec in specs}
    if unknown:
        raise ValueError(f"unknown SFT sources to exclude: {sorted(unknown)}")
    identity = identity_conversations(model_name, creator_name) if include_identity else []  # fail early
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory {out} is not empty; use a fresh directory for each run")
    writers = {"train": SftWriter(out, "train"), "val": SftWriter(out, "val")}
    histogram = {f"<={bound}": 0 for bound in LENGTH_BUCKETS}

    def emit(key: str, index: int | str, messages: list[Message]) -> int:
        """Write one conversation and return its token count, or 0 when it is too long. ``index`` (the row number, or
        the row's ``split_column`` value) decides train or val."""
        ids, mask = render_chat(ctx.tokenizer, messages)
        if len(ids) > ctx.max_tokens:
            return 0
        writers["val" if is_val(key, index) else "train"].add(ids, mask)
        histogram[_length_bucket(len(ids))] += 1
        return len(ids)

    per_source: dict[str, dict[str, int]] = {}
    for spec in specs:
        if spec.key in exclude:
            continue
        counts: collections.Counter[str] = collections.Counter()
        with contextlib.closing(_iter_rows(spec, ctx)) as rows:
            for index, row in enumerate(rows):
                counts["rows_read"] += 1
                status, messages = classify_row(spec, index, row, ctx.contamination)
                if messages is None:
                    counts[status] += 1
                    continue
                messages, replaced = _scrub_messages(messages)
                if replaced:
                    counts["pii_replaced"] += replaced
                tokens = emit(spec.key, row[spec.split_column] if spec.split_column else index, messages)
                if tokens == 0:
                    counts["too_long"] += 1
                    continue
                counts["kept"] += 1
                counts["tokens"] += tokens
                if spec.max_rows is not None and counts["kept"] >= spec.max_rows:
                    break
        per_source[spec.key] = dict(counts)
        print(f"[sft] {spec.key}: {dict(counts)}", flush=True)

    identity_counts: collections.Counter[str] = collections.Counter()
    for index, messages in enumerate(identity):
        tokens = emit("identity", index, messages)
        identity_counts["kept" if tokens else "too_long"] += 1
        identity_counts["tokens"] += tokens
    if include_identity:
        per_source["identity"] = dict(identity_counts)

    stats = {
        "sources": per_source,
        "excluded": sorted(exclude),
        "model_name": model_name,
        "creator_name": creator_name,
        "train_conversations": writers["train"].close(),
        "val_conversations": writers["val"].close(),
        "length_histogram": histogram,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
