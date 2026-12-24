"""The teacher writes every question, then answers it as Nova (job llm-honest-gen, Kaggle GPU)."""
from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from llmdata.distill.generate import Teacher
from llmdata.honest.prompts import HonestSpec, answer_request, question_request
from llmdata.honest.subjects import RAW_DIR

QUESTION_MAX_TOKENS = 200
ANSWER_MAX_TOKENS = 400
BATCH = 500  # prompts per file: a stopped run keeps the files it finished


def write_batch(specs: Sequence[HonestSpec], teacher: Teacher, name: str, creator: str) -> list[dict]:
    """One record per prompt. Neither of the teacher's instructions is kept: Nova only ever sees question and answer."""
    asked = teacher([question_request(s) for s in specs], max_tokens=QUESTION_MAX_TOKENS)
    questions = [c.text.strip().strip('"“”').strip() for c in asked]
    open_ = [i for i, c in enumerate(asked) if questions[i] and not c.truncated]
    replies = teacher([answer_request(specs[i], questions[i], name, creator) for i in open_],
                      max_tokens=ANSWER_MAX_TOKENS)
    answered = dict(zip(open_, replies, strict=True))
    return [{**asdict(spec), "question": questions[i], "answer": answered[i].text.strip() if i in answered else "",
             "truncated": i not in answered or answered[i].truncated} for i, spec in enumerate(specs)]


def run_honest_generation(specs: Sequence[HonestSpec], out_dir: Path, teacher: Teacher, meta: dict, name: str,
                          creator: str) -> dict:
    """Write ``honest-raw/`` (one file per 500 prompts and meta.json) under ``out_dir``; finished files are skipped."""
    raw = Path(out_dir) / RAW_DIR
    raw.mkdir(parents=True, exist_ok=True)
    meta_path = raw / "meta.json"
    if meta_path.is_file() and json.loads(meta_path.read_text(encoding="utf-8")) != meta:
        raise ValueError(f"{raw} holds a run with other settings; use a fresh output folder")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    written = 0
    for start in range(0, len(specs), BATCH):
        path = raw / f"honest-{start // BATCH:05d}.jsonl"
        if path.exists():
            continue
        began = time.monotonic()
        records = write_batch(specs[start:start + BATCH], teacher, name, creator)
        partial = path.with_suffix(".partial")
        partial.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        partial.replace(path)
        written += len(records)
        print(f"[honest] {path.name}: {len(records)} examples in {time.monotonic() - began:.0f} s", flush=True)
    return {"prompts": len(specs), "written": written}
