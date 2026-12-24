"""The engine that answers exam questions, and the check that it computes Nova's own answers.

A fast engine (vLLM) can differ from Nova's maths through a conversion or precision bug; then the exam would grade
a different model. So before any scoring, every engine must reproduce the greedy answers of the float32 reference
(``nova.export_hf.reference_logits``) on fixed check prompts: each word it picks must be the reference's best word,
or within ``ENGINE_TIE`` of it (two words that close are a tie that rounding may break either way).
"""
from __future__ import annotations

import functools
import gc
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from llmdata.config import IM_END_ID
from nova.export_hf import reference_logits

ENGINE_TIE = 1e-3  # logit gap below which two words count as a tie
CHECK_STEPS = 32
CHECK_CHATS = ("Who are you?", "Write a Python function that adds two numbers.", "What is 12 times 7?")


class Answer(NamedTuple):
    tokens: list[int]  # the reply's tokens, without the end-of-reply token
    text: str
    truncated: bool    # stopped at the length limit, not at the end of the reply


Engine = Callable[[Sequence[Sequence[int]], int], list[Answer]]  # engine(prompts, max_new) -> one answer each


def engine_agrees(engine: Engine, tensors: Mapping[str, np.ndarray], config: Mapping,
                  prompts: Sequence[Sequence[int]], steps: int = CHECK_STEPS) -> tuple[bool, str]:
    """(True, "") when every word the engine picks on ``prompts`` is the reference's best word or a tie with it."""
    answers = engine([list(p) for p in prompts], steps)
    for n, (prompt, answer) in enumerate(zip(prompts, answers), 1):
        chosen = list(answer.tokens) + ([] if answer.truncated else [IM_END_ID])  # a stop is a choice too
        rows = reference_logits(tensors, config, [*prompt, *answer.tokens])[len(prompt) - 1:]
        for i, token in enumerate(chosen[:steps]):
            gap = float(rows[i].max() - rows[i][token])
            if gap > ENGINE_TIE:
                return False, (f"check {n}, token {i + 1}: picked {token}, the reference prefers "
                               f"{int(rows[i].argmax())} by {gap:.4f}")
    return True, ""


def pick_engine(candidates: Sequence[tuple[str, Callable[[], Engine]]], tensors: Mapping[str, np.ndarray],
                config: Mapping, prompts: Sequence[Sequence[int]],
                steps: int = CHECK_STEPS) -> tuple[Engine | None, str | None, list[str]]:
    """The first candidate that starts and agrees, its name, and why each earlier one was refused."""
    reasons: list[str] = []
    for name, build in candidates:
        try:
            engine = build()
            agrees, reason = engine_agrees(engine, tensors, config, prompts, steps)
        except Exception as exc:  # noqa: BLE001 - an engine that cannot start is refused, the next one is tried
            agrees, reason = False, f"could not run: {exc}"
        if agrees:
            return engine, name, reasons
        reasons.append(f"{name}: {reason}")
    return None, None, reasons


class EngineRefused(RuntimeError):
    """No engine reproduced Nova's own answers; ``reasons`` says why each was refused."""

    def __init__(self, reasons: Sequence[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = list(reasons)


def _frozen(model_dir: Path):
    """A frozen version's weights (read tensor by tensor) and its Hugging Face config."""
    from safetensors import safe_open

    from nova.export_hf import _Lazy

    handle = safe_open(str(Path(model_dir) / "model.safetensors"), framework="np")
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    return _Lazy(handle), config


def reference_engine(model_dir: Path) -> Engine:
    """Greedy answers from the float32 reference maths itself: exact but very slow (tests and tiny models only)."""
    tensors, config = _frozen(model_dir)

    def engine(prompts: Sequence[Sequence[int]], max_new: int) -> list[Answer]:
        answers = []
        for prompt in prompts:
            tokens = list(prompt)
            while len(tokens) - len(prompt) < max_new:
                token = int(reference_logits(tensors, config, tokens)[-1].argmax())
                if token == IM_END_ID:
                    break
                tokens.append(token)
            new = tokens[len(prompt):]
            answers.append(Answer(new, "", len(new) >= max_new))
        return answers

    return engine


def checked_engine(model_dir: Path, candidates: Sequence[tuple[str, Callable[[Path], Engine]]],
                   check_prompts: Sequence[Sequence[int]], tokenizer, label: str = "",
                   on_pick: Callable[[str, list[str]], object] | None = None) -> Engine:
    """An engine for one frozen version that, when first called, picks the first candidate that agrees with the
    reference (raising EngineRefused, its reasons starting with ``label``, if none does), tells ``on_pick`` which
    engine answers and why earlier ones were refused, answers, decodes every answer with Nova's own tokenizer, and
    lets the engine go, so versions graded one after another never hold two engines at once."""
    label = label or Path(model_dir).name

    def engine(prompts: Sequence[Sequence[int]], max_new: int) -> list[Answer]:
        tensors, config = _frozen(model_dir)
        builders = [(name, functools.partial(build, Path(model_dir))) for name, build in candidates]
        chosen, name, reasons = pick_engine(builders, tensors, config, check_prompts)
        if chosen is None:
            raise EngineRefused([f"{label}: {reason}" for reason in reasons])
        if on_pick is not None:
            on_pick(name, list(reasons))
        print(f"[exam] {label}: answering with {name}"
              + (f" (refused: {'; '.join(reasons)})" if reasons else ""), flush=True)
        answers = [a._replace(text=tokenizer.decode(a.tokens)) for a in chosen(prompts, max_new)]
        del chosen
        gc.collect()
        return answers

    return engine


def vllm_engine(model_dir: Path) -> Engine:  # the real vLLM needs a CUDA GPU (the Kaggle job); tests fake it
    """vLLM in float32 (the T4 has no bf16), greedy, prompts given as token ids. It never loads the folder's
    tokenizer: answers are decoded with Nova's own (checked_engine)."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=str(model_dir), dtype="float32", max_model_len=4096, seed=0, gpu_memory_utilization=0.85,
              skip_tokenizer_init=True)

    def engine(prompts: Sequence[Sequence[int]], max_new: int) -> list[Answer]:
        params = SamplingParams(temperature=0.0, max_tokens=max_new, stop_token_ids=[IM_END_ID], detokenize=False)
        outputs = llm.generate([{"prompt_token_ids": list(p)} for p in prompts], params)
        answers = []
        for out in outputs:
            tokens = [t for t in out.outputs[0].token_ids if t != IM_END_ID]
            answers.append(Answer(tokens, "", out.outputs[0].finish_reason == "length"))
        return answers

    return engine


def transformers_engine(model_dir: Path) -> Engine:
    """Hugging Face transformers in float32, one prompt at a time, on the second GPU when there is one. It never
    loads the folder's tokenizer: answers are decoded with Nova's own (checked_engine)."""
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda:1" if torch.cuda.device_count() > 1 else ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()

    def engine(prompts: Sequence[Sequence[int]], max_new: int) -> list[Answer]:
        answers = []
        for prompt in prompts:
            ids = torch.tensor([list(prompt)], device=device)
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=max_new, do_sample=False, eos_token_id=IM_END_ID,
                                     pad_token_id=IM_END_ID)
            new = out[0, len(prompt):].tolist()
            stopped = IM_END_ID in new
            tokens = new[:new.index(IM_END_ID)] if stopped else new
            answers.append(Answer(tokens, "", not stopped and len(tokens) >= max_new))
        return answers

    return engine


ENGINES: dict[str, Callable[[Path], Engine]] = {  # by name, for `nova exam --engines`
    "vllm": vllm_engine, "transformers": transformers_engine, "reference": reference_engine}
