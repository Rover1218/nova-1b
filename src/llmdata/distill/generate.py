"""Run the teacher over numbered prompt shards; sessions resume from (and carry forward) earlier shards."""
from __future__ import annotations

import dataclasses
import functools
import json
import math
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from llmdata.distill.prompts import PromptSpec
from llmdata.distill.templates import Message, answer_request, code_request, followup_request, question_request

CODE_MAX_TOKENS = 3_072  # an answer plus its test program; only the answer is shown to Nova
CHAT_MAX_TOKENS = 1_500
SHARD_MARGIN = 1.25  # do not start a shard unless 1.25 x the slowest shard so far still fits the deadline
# Answers vLLM writes at once. Its default (256) does not fit a T4: Qwen 3.5's Mamba-style cache had 152 slots.
# 64 wrote ~915 characters/s; the speed test (2026-10-24) ran 128 on 3 GiB without crashing and estimated its code
# answers 5-20% faster (docs/runs/2026-10-qwen-speed-test.md).
MAX_NUM_SEQS = 128
MIN_ANSWER_TOKENS = 64  # a prompt leaving less room than this in the context is skipped, not sent
# Text-only frees the image memory, and vLLM then sizes the KV cache from a profile that underestimates real long
# prompts: it took 3.6 GiB per T4 and left 163 MiB free, too little for a 192 MiB step. A fixed 3 GiB (~138k tokens,
# still more than the ~100k with the image memory reserved) leaves ~0.6 GiB more room.
TEXT_ONLY_KV_CACHE_BYTES = 3 * 1024**3
PROGRESS_SECONDS = 300  # a shard takes ~30 minutes; report progress this often so a working run never looks frozen
RAW_DIR = "raw"
META_FILE = "meta.json"


class Completion(NamedTuple):
    text: str
    truncated: bool = False  # the teacher stopped at its token limit, not at the end of its answer


Teacher = Callable[..., list[Completion]]  # teacher(requests, max_tokens=None) -> one Completion per request
SpecsFn = Callable[[int, int], list[PromptSpec]]


@dataclass(frozen=True)
class TeacherInfo:
    model: str
    revision: str
    code_max_tokens: int = CODE_MAX_TOKENS
    chat_max_tokens: int = CHAT_MAX_TOKENS


def shard_name(shard: int) -> str:
    return f"raw-{shard:05d}.jsonl"


def _clean_question(text: str) -> str:
    return text.strip().strip('"').strip()


def _ask(teacher: Teacher, requests: Sequence[Sequence[Message]], max_tokens: int) -> list[Completion]:
    """The teacher's answers, one per request; a short or long answer list is an error, never silently zipped."""
    if not requests:
        return []
    outputs = teacher(requests, max_tokens=max_tokens)
    if len(outputs) != len(requests):
        raise RuntimeError(f"the teacher returned {len(outputs)} answers for {len(requests)} requests")
    return outputs


def _chat_conversations(specs: Sequence[PromptSpec], teacher: Teacher,
                        max_tokens: int) -> list[tuple[list[Message], bool]]:
    conversations: list[list[Message]] = [[] for _ in specs]
    truncated = [False] * len(specs)
    for turn in range(max((spec.turns for spec in specs), default=0)):
        active = [i for i, spec in enumerate(specs) if turn < spec.turns]
        for half, role in ((0, "user"), (1, "assistant")):
            requests = ([question_request(specs[i]) if turn == 0 else followup_request(specs[i], conversations[i])
                         for i in active] if half == 0 else [answer_request(conversations[i]) for i in active])
            for i, reply in zip(active, _ask(teacher, requests, max_tokens)):
                text = _clean_question(reply.text) if role == "user" else reply.text.strip()
                conversations[i] = [*conversations[i], {"role": role, "content": text}]
                truncated[i] = truncated[i] or reply.truncated
    return list(zip(conversations, truncated))


def generate_records(specs: Sequence[PromptSpec], teacher: Teacher, info: TeacherInfo) -> list[dict]:
    """One raw record per spec, in index order: code specs get one teacher call, chat specs one per turn half."""
    meta = {"teacher": info.model, "revision": info.revision}
    code = [spec for spec in specs if spec.kind == "code"]
    chat = [spec for spec in specs if spec.kind == "chat"]
    answers = _ask(teacher, [code_request(spec) for spec in code], info.code_max_tokens)
    records = [{**dataclasses.asdict(spec), **meta, "output": answer.text, "truncated": answer.truncated}
               for spec, answer in zip(code, answers)]
    records += [{**dataclasses.asdict(spec), **meta, "conversation": conversation, "truncated": truncated}
                for spec, (conversation, truncated) in zip(chat, _chat_conversations(chat, teacher,
                                                                                      info.chat_max_tokens))]
    return sorted(records, key=lambda record: record["index"])


def _check_run(folder: Path, run_meta: Mapping[str, object]) -> None:
    """Refuse shards made by a different run, or shards whose folder records no run at all."""
    path = folder / META_FILE
    if not path.exists():
        if any(folder.glob("raw-*.jsonl")):
            raise ValueError(f"{folder} holds shards but no {META_FILE}, so their run cannot be checked")
        return
    if json.loads(path.read_text(encoding="utf-8")) != dict(run_meta):
        raise ValueError(f"{folder} holds shards from a different run "
                         f"({path.read_text(encoding='utf-8').strip()}), not {json.dumps(dict(run_meta))}")


def _copy_partner_shards(partners: Sequence[Path], raw: Path, run_meta: Mapping[str, object]) -> int:
    copied = 0
    for partner in partners:
        for folder in sorted(p for p in Path(partner).glob(f"**/{RAW_DIR}") if p.is_dir()):
            _check_run(folder, run_meta)
            for path in sorted(folder.glob("raw-*.jsonl")):
                target = raw / path.name
                if not target.exists():
                    shutil.copyfile(path, target)
                    copied += 1
    return copied


def run_generation(out_dir: Path, partners: Sequence[Path], total: int, shard_size: int, specs_for: SpecsFn,
                   teacher: Teacher, info: TeacherInfo, run_meta: Mapping[str, object], deadline: float,
                   clock: Callable[[], float] = time.monotonic) -> dict:
    """Copy partner shards forward, then generate missing shards in order until done or out of time.

    ``run_meta`` identifies the run (teacher, revision, seed, mode, shard size, sampling); it is written to
    ``raw/meta.json`` and every folder whose shards are reused must carry the same one. A shard is started
    only if 1.25 x the slowest shard so far still ends before ``deadline``.
    """
    if total <= 0 or shard_size <= 0:
        raise ValueError("total and shard_size must be positive")
    raw = Path(out_dir) / RAW_DIR
    raw.mkdir(parents=True, exist_ok=True)
    _check_run(raw, run_meta)
    (raw / META_FILE).write_text(json.dumps(dict(run_meta), indent=2), encoding="utf-8")
    copied = _copy_partner_shards(partners, raw, run_meta)
    generated, stopped, slowest, spent = 0, "complete", 0.0, 0.0
    for shard in range(math.ceil(total / shard_size)):
        path = raw / shard_name(shard)
        if path.exists():
            continue
        started = clock()
        if started + SHARD_MARGIN * slowest >= deadline:
            stopped = "time_budget"
            break
        start, stop = shard * shard_size, min(total, (shard + 1) * shard_size)
        records = generate_records(specs_for(start, stop), teacher, info)
        partial = path.with_suffix(".partial")
        partial.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        partial.replace(path)
        generated += 1
        took = clock() - started
        slowest, spent = max(slowest, took), spent + took
        print(f"[distill] shard {shard}: {len(records)} records", flush=True)
    return {"copied": copied, "generated": generated, "stopped": stopped,
            "shards_present": len(list(raw.glob("raw-*.jsonl"))), "seconds": round(spent, 1)}


class VllmTeacher:  # pragma: no cover - needs a CUDA GPU; exercised by the Kaggle teacher test
    """A batch teacher backed by vLLM, in the model's non-thinking chat mode."""

    def __init__(self, model: str, revision: str, tensor_parallel: int = 1, temperature: float = 0.7,
                 top_p: float = 0.8, top_k: int = 20, presence_penalty: float = 0.0, dtype: str = "half",
                 max_model_len: int = 8192, seed: int = 0, max_num_seqs: int = MAX_NUM_SEQS,
                 text_only: bool = False, kv_cache_bytes: int | None = None) -> None:
        from vllm import LLM

        # A vision model (Qwen3.5) otherwise reserves memory for one maximum-size image that we never send;
        # text-only hands it to the KV cache. Text-only models reject the option, so it is opt-in.
        # kv_cache_bytes (the speed test's knob) replaces the pinned size; it is not part of the run's identity.
        if text_only:
            extra = {"limit_mm_per_prompt": {"image": 0, "video": 0},
                     "kv_cache_memory_bytes": kv_cache_bytes or TEXT_ONLY_KV_CACHE_BYTES}
        else:
            extra = {"kv_cache_memory_bytes": kv_cache_bytes} if kv_cache_bytes else {}
        self._llm = LLM(model=model, revision=revision, tokenizer_revision=revision,
                        tensor_parallel_size=tensor_parallel, dtype=dtype, max_model_len=max_model_len, seed=seed,
                        max_num_seqs=max_num_seqs, **extra)
        self._sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k,
                          "presence_penalty": presence_penalty}
        self._max_model_len = max_model_len

    def _prompt_tokens(self, conversation: Sequence[Message]) -> int:
        tokenizer = self._llm.get_tokenizer()
        text = tokenizer.apply_chat_template(list(conversation), tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        return len(tokenizer.encode(text, add_special_tokens=False))

    def __call__(self, conversations: Sequence[Sequence[Message]], max_tokens: int | None = None) -> list[Completion]:
        """One completion per conversation. A prompt that leaves less than MIN_ANSWER_TOKENS of the context is
        skipped (an empty, truncated completion, so its record is dropped) instead of failing the whole batch,
        and a long prompt gets only the room that is left."""
        from tqdm import tqdm
        from vllm import SamplingParams

        if not conversations:
            return []
        budget = max_tokens or CHAT_MAX_TOKENS
        room = [self._max_model_len - self._prompt_tokens(c) for c in conversations]
        keep = [i for i, left in enumerate(room) if left >= MIN_ANSWER_TOKENS]
        results = [Completion("", truncated=True)] * len(conversations)
        if len(keep) < len(conversations):
            print(f"[distill] skipped {len(conversations) - len(keep)} prompts too long for the teacher", flush=True)
        if keep:
            params = [SamplingParams(**self._sampling, max_tokens=min(budget, room[i])) for i in keep]
            outputs = self._llm.chat([list(conversations[i]) for i in keep], params,
                                     use_tqdm=functools.partial(tqdm, mininterval=PROGRESS_SECONDS),
                                     chat_template_kwargs={"enable_thinking": False})
            for i, output in zip(keep, outputs):
                results[i] = Completion(output.outputs[0].text, output.outputs[0].finish_reason == "length")
        return results
