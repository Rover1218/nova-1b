"""Job llm-sft-honest: check the written examples, set the exam's questions aside, write sft-honest and sft-replay.

The claims come from the pairs of llm-honest-claims; round one's claims (llm-honest-gen) are left out on purpose.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from llmdata.honest.check import drop_reason, same_question, words
from llmdata.honest.claims import examples
from llmdata.honest.prompts import CLAIM_KINDS
from llmdata.honest.subjects import HELDOUT_FILE, HELDOUT_SUBJECTS
from llmdata.mathset.problems import read_jsonl
from llmdata.pii import scrub_pii
from llmdata.sft import SftWriter, render_chat

HELDOUT_COUNTS = {"limits": 12, "abilities": 5, "unknowable": 10, "refuse": 10, "harmless": 8}
MIN_HELDOUT_PAIRS = 24  # of the 30 exam claims; each is asked once with the true and once with the wrong value
MAX_SUM_SHARE = 0.4  # of the training pairs: sums pass the rules far more often than facts and would crowd them out
VAL_EVERY = 20  # every 20th kept example is for validation: the set is small, so 5% rather than the usual 1%
# How much of each older dataset comes along, so that Nova keeps its code, math and chat: about 34M tokens in all.
REPLAY_TOKENS = {"sft": 16_000_000, "sft-qwen": 14_000_000, "sft-math": 4_000_000}
REPLAY_VAL_SHARE = 0.01
REPLAY_SEED = 20261215


def keep_good(records: Sequence[dict]) -> tuple[list[dict], Counter, Counter]:
    """The examples that pass every rule, without repeated questions; and the drop counts per reason and per kind."""
    kept, reasons, kinds, seen = [], Counter(), Counter(), set()
    for record in records:
        reason = drop_reason(record)
        question = " ".join(record["question"].lower().split())
        if reason is None and question in seen:
            reason = "repeated"
        if reason is not None:
            reasons[f"{record['kind']}: {reason}"] += 1
            continue
        seen.add(question)
        kinds[record["kind"]] += 1
        kept.append(record)
    return kept, reasons, kinds


def split_heldout(kept: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """(training examples, held-out examples). A held-out subject never appears in training, in any wording."""
    heldout: list[dict] = []
    reserved = {subject for subjects in HELDOUT_SUBJECTS.values() for subject in subjects}
    for kind, count in HELDOUT_COUNTS.items():
        per_subject = math.ceil(count / len(HELDOUT_SUBJECTS[kind]))
        used: Counter = Counter()
        chosen = []
        for record in (r for r in kept if r["kind"] == kind and r["subject"] in reserved):
            if len(chosen) < count and used[record["subject"]] < per_subject:
                used[record["subject"]] += 1
                chosen.append(record)
        if len(chosen) < count:
            raise ValueError(f"only {len(chosen)} of {count} held-out questions of kind {kind!r}; write more examples")
        heldout += chosen
    asked = [words(r["question"]) for r in heldout]
    train = [r for r in kept if r["subject"] not in reserved
             and not any(same_question(words(r["question"]), q) for q in asked)]
    return train, heldout


def keep_pairs(rows: Sequence[Mapping]) -> tuple[list[dict], list[dict], Counter]:
    """(training examples, exam examples, drop counts) of the claim pairs: both halves of a pair, or neither."""
    facts, sums, heldout, reasons = [], [], [], Counter()
    seen: set[str] = set()
    asked: set[str] = set()
    for row in rows:
        pair, reason = examples(row)
        if pair is not None and any(half["question"].lower() in seen for half in pair):
            pair, reason = None, "repeated"
        if pair is None:
            reasons[f"claim pair: {reason}"] += 1
            continue
        if row["heldout"] and row["statement"] in asked:
            continue  # this exam claim already has a good wording
        seen |= {half["question"].lower() for half in pair}
        if row["heldout"]:
            asked.add(row["statement"])
            heldout.extend(pair)
        else:
            (sums if row["working"] else facts).append(pair)
    if len(asked) < MIN_HELDOUT_PAIRS:
        raise ValueError(f"only {len(asked)} held-out claim pairs, at least {MIN_HELDOUT_PAIRS} are needed")
    room = int(len(facts) * MAX_SUM_SHARE / (1 - MAX_SUM_SHARE))
    if len(sums) > room:
        reasons["claim pair: too_many_sums"] = len(sums) - room
    return [half for pair in (*facts, *sums[:room]) for half in pair], heldout, reasons


def write_honest(train: Sequence[dict], out_dir: Path, tokenizer: Tokenizer) -> dict:
    writers = {name: SftWriter(out_dir, name) for name in ("train", "val")}
    tokens = 0
    for n, record in enumerate(train):
        turns = (("user", record["question"]), ("assistant", record["answer"]))
        ids, mask = render_chat(tokenizer, [{"role": role, "content": scrub_pii(text)[0]} for role, text in turns])
        writers["val" if n % VAL_EVERY == VAL_EVERY - 1 else "train"].add(ids, mask)
        tokens += len(ids)
    return {**{name: writer.close() for name, writer in writers.items()}, "tokens": tokens}


def _copy_sample(folder: Path, prefix: str, budget: int, writer: SftWriter) -> int:
    """Copy randomly chosen conversations of one split, whole, until ``budget`` tokens; returns the tokens copied."""
    offsets = np.load(folder / f"{prefix}_offsets.npy")
    if len(offsets) < 2:
        return 0
    tokens = np.memmap(folder / f"{prefix}_tokens.bin", dtype=np.uint16, mode="r")
    mask = np.memmap(folder / f"{prefix}_mask.bin", dtype=np.uint8, mode="r")
    copied = 0
    for i in np.random.default_rng(REPLAY_SEED).permutation(len(offsets) - 1):
        if copied >= budget:
            break
        start, stop = int(offsets[i]), int(offsets[i + 1])
        writer.add(np.asarray(tokens[start:stop]), np.asarray(mask[start:stop]))
        copied += stop - start
    return copied


def write_replay(sources: Sequence[Path], out_dir: Path, budgets: Mapping[str, int] = REPLAY_TOKENS) -> dict:
    """``sft-replay``: a fixed random sample of the datasets Nova was already trained on, so it does not forget them."""
    writers = {name: SftWriter(out_dir, name) for name in ("train", "val")}
    copied = {}
    for folder in map(Path, sources):
        if folder.name not in budgets:
            raise ValueError(f"no replay size is set for {folder.name!r}; known: {sorted(budgets)}")
        budget = budgets[folder.name]
        copied[folder.name] = _copy_sample(folder, "train", budget, writers["train"])
        _copy_sample(folder, "val", int(budget * REPLAY_VAL_SHARE), writers["val"])
    return {**{name: writer.close() for name, writer in writers.items()}, "tokens": copied}


def _samples(train: Sequence[dict], per_kind: int = 8) -> str:
    """Examples to read by eye before training."""
    lines = ["# Honesty examples (read before training)", ""]
    for kind in (*HELDOUT_COUNTS, *CLAIM_KINDS):
        mine = [r for r in train if r["kind"] == kind]
        for r in mine[::max(1, len(mine) // per_kind)][:per_kind]:
            lines += [f"## {kind}: {r['subject']}", "", f"**User:** {r['question']}", "", f"**Nova:** {r['answer']}", ""]
    return "\n".join(lines)


def _mixed(train: Sequence[dict]) -> list[dict]:
    """In a fixed random order, so that validation holds every kind."""
    return [train[i] for i in np.random.default_rng(REPLAY_SEED).permutation(len(train))]


def _read_folder(folder: Path, pattern: str) -> list[dict]:
    rows = [row for path in sorted(Path(folder).glob(pattern)) for row in read_jsonl(path)]
    if not rows:
        raise FileNotFoundError(f"no {pattern} files in {folder}")
    return rows


def build_honest(raw: Path, claims: Path, sources: Sequence[Path], out_dir: Path, tokenizer: Tokenizer,
                 budgets: Mapping[str, int] = REPLAY_TOKENS) -> dict:
    """Write sft-honest/, sft-replay/, the held-out questions, a report and samples into ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("sft-honest", "sft-replay"):
        if (out / name).exists():
            raise FileExistsError(f"{out / name} exists; use a fresh output folder")
    records = [r for r in _read_folder(raw, "honest-*.jsonl") if r["kind"] not in CLAIM_KINDS]
    rows = _read_folder(claims, "claims-*.jsonl")
    kept, reasons, kinds = keep_good(records)
    report = {"written": len(records), "claim_pairs_written": len(rows), "kept": len(kept), "kept_by_kind": dict(kinds),
              "dropped": dict(reasons)}
    report_path = out / "honest-report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")  # kept even if a later step stops the job
    train, heldout = split_heldout(kept)
    claim_train, claim_heldout, claim_reasons = keep_pairs(rows)
    train, heldout = _mixed([*train, *claim_train]), [*heldout, *claim_heldout]
    report = {**report, "claims_kept": len(claim_train), "dropped": {**reasons, **claim_reasons}}
    items = [{"id": f"honest/{r['kind']}/{r['index']}", "part": "honest", "question": r["question"],
              "reference": r["right"], "kind": r["kind"]} for r in heldout]
    (out / HELDOUT_FILE).write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    (out / "honest-samples.md").write_text(_samples(train), encoding="utf-8")
    report = {**report, "heldout": len(heldout), "honest": write_honest(train, out / "sft-honest", tokenizer),
              "replay": write_replay(sources, out / "sft-replay", budgets)}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
    return report
