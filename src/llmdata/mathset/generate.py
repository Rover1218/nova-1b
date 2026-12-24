"""The writing side of the math set, run in Colab: DeepSeek solves the problems in resumable shards.

Every attempt is kept (right or wrong) so llm-sft-math can check them again. A shard is written as ``*.partial``
and renamed when complete, so a disconnect loses at most the shard in progress. After each shard the files so far
are uploaded to the private Kaggle dataset llm-math-raw; a failed upload is retried after the next shard.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from llmdata.mathset.check import THINK_END, kept_solution, user_prompt
from llmdata.mathset.problems import Problem, dataset_metadata, read_jsonl

DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"  # MIT
DEFAULT_REVISION = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
TEMPERATURE, TOP_P = 0.6, 0.95  # DeepSeek's recommended sampling for the R1 distills
MAX_TOKENS = 4_096  # thinking plus solution; an answer cut off here has no </think> and is dropped
DEFAULT_SEED = 20261102
SHARD_SIZE = 250  # problems per shard (500 attempts in stage 1)
SHARD_MARGIN = 1.25  # start a shard only if 1.25 x the slowest shard so far still fits before the deadline
TOPUP_FACTOR = 2.0  # until timed, a top-up shard (the hard problems, often thinking to the limit) counts double
RAW_DATASET = "llm-math-raw"
UPLOAD_TIMEOUT_SECONDS = 1_800  # per kaggle command (the whole set grows to ~100-200 MB)
META_FILE = "meta.json"
STARTUP_PROBLEMS = 3  # test answers before the first shard of a sitting
FINGERPRINTS_FILE = "problem-fingerprints.json"  # per stage: its count and a hash of its problems
PARTIAL = ".partial"


@dataclass(frozen=True)
class Attempt:
    text: str
    finish_reason: str
    tokens: int


Solver = Callable[[Sequence[str], int, int], list[list[Attempt]]]  # (questions, attempts each, seed)


@dataclass(frozen=True)
class Pass:
    name: str
    source: str
    attempts: int
    topup_of: str | None  # a top-up pass retries the problems of this pass that have no correct attempt


PASSES = (Pass("s1-p1", "gsm8k", 2, None), Pass("s1-p2", "gsm8k", 2, "s1-p1"),
          Pass("s2-p1", "deepmind", 1, None), Pass("s2-p2", "deepmind", 1, "s2-p1"))
_BY_NAME = {p.name: p for p in PASSES}


def shard_name(pass_name: str, index: int) -> str:
    return f"{pass_name}-{index:05d}.jsonl"


def _kept(record: dict) -> bool:
    return kept_solution(record["output"], record["reference"], record.get("finish_reason", "")) is not None


def _check_meta(out: Path, meta: dict) -> None:
    path = out / META_FILE
    if path.is_file():
        found = json.loads(path.read_text(encoding="utf-8"))
        if found != meta:
            raise ValueError(f"{out} holds a run with different settings ({found}), not {meta}; use another folder")
    else:
        path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")


def _fingerprint(problems: Sequence[Problem]) -> str:
    text = json.dumps([[p.id, p.question, p.answer] for p in problems], ensure_ascii=False)
    return f"{len(problems)}:{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}"


def _check_problems(out: Path, sets: Mapping[str, list[Problem]]) -> None:
    """Shard i must always hold the same problems: a changed problem file is refused, a new stage's file is added."""
    path = out / FINGERPRINTS_FILE
    known = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for source, problems in sets.items():
        if not problems:
            continue
        found = _fingerprint(problems)
        if source in known and known[source] != found:
            raise ValueError(f"the {source} problems changed since this run started ({known[source]} → {found}); "
                             "use the same problem files, or another folder for a new run")
        known[source] = found
    _write_whole(path, json.dumps(known, indent=2, sort_keys=True))


def _chunks(problems: Sequence[Problem], size: int) -> list[Sequence[Problem]]:
    return [problems[i:i + size] for i in range(0, len(problems), size)]


def _pass_problems(p: Pass, sets: Mapping[str, list[Problem]], out: Path, size: int) -> list[Problem] | None:
    """The problems of a pass; for a top-up, the earlier pass's problems without a correct attempt, worked out once
    (saved as ``<pass>-problems.json``) and only when every shard of the earlier pass exists (else None)."""
    base = sets.get(p.source) or []
    if not base or p.topup_of is None:
        return list(base)
    by_id = {q.id: q for q in base}
    saved = out / f"{p.name}-problems.json"
    if saved.is_file():
        return [by_id[i] for i in json.loads(saved.read_text(encoding="utf-8"))]
    earlier = _pass_problems(_BY_NAME[p.topup_of], sets, out, size)
    shards = [out / shard_name(p.topup_of, i) for i in range(len(_chunks(earlier or [], size)))]
    if earlier is None or not all(path.is_file() for path in shards):
        return None
    solved = {r["problem_id"] for path in shards for r in read_jsonl(path)
              if _kept(r)}
    todo = [q for q in earlier if q.id not in solved]
    _write_whole(saved, json.dumps([q.id for q in todo]))
    return todo


def _write_whole(path: Path, text: str) -> None:
    """Write ``path`` as a whole or not at all: a disconnect leaves only a ``*.partial`` file, removed next time."""
    partial = path.with_name(path.name + PARTIAL)
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def _write_shard(path: Path, records: list[dict]) -> None:
    _write_whole(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def _totals(out: Path) -> tuple[int, int, int]:
    """(shards, attempts, kept) over every complete shard in ``out``."""
    shards = sorted(out.glob("s[0-9]-p[0-9]-[0-9]*.jsonl"))
    records = [r for path in shards for r in read_jsonl(path)]
    kept = sum(_kept(r) for r in records)
    return len(shards), len(records), kept


def startup_check(solve: Solver, problems: Sequence[Problem], log: Callable[[str], None]) -> None:
    """A few test answers before the first shard: if none finishes thinking, the model or its chat format is wrong,
    and it is better to stop within minutes than after a whole shard."""
    tests = list(problems[:STARTUP_PROBLEMS])
    answers = [a for row in solve([q.question for q in tests], 1, 0) for a in row]
    finished = [a for a in answers if THINK_END in a.text]
    sample = (finished or answers)[0].text if answers else ""
    log(f"[math] start-up check: {len(finished)} of {len(tests)} test answers finished thinking; one of them ends: "
        f"{sample[-300:]!r}")
    if not finished:
        raise RuntimeError(f"DeepSeek finished thinking (wrote {THINK_END}) on none of {len(tests)} test problems, so "
                           "no batch was started: the model or its chat format is wrong. Send Claude this message.")


def _try_upload(upload: Callable[[Path], None], out: Path, log: Callable[[str], None]) -> bool:
    try:
        upload(out)
    except Exception as exc:  # noqa: BLE001 - Drive keeps everything; it is tried again after the next shard or run
        log(f"[math] upload failed (it is tried again after the next shard): {exc}")
        return False
    return True


def run_math_generation(problems: Mapping[str, list[Problem]], out: Path, solve: Solver, meta: dict, *,
                        deadline: float, shard_size: int = SHARD_SIZE, clock: Callable[[], float] = time.monotonic,
                        upload: Callable[[Path], None] | None = None,
                        log: Callable[[str], None] = print) -> dict:
    """Write every missing shard of every pass in order, until all are done or the deadline is near."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _check_meta(out, meta)
    _check_problems(out, problems)
    for leftover in out.glob("*" + PARTIAL):
        leftover.unlink()  # half a shard from a disconnect: it is written again below
    written, slowest, stopped = 0, 0.0, "finished"
    slowest_in: dict[str, float] = {}  # per pass
    unsent = upload is not None  # whether Kaggle may lack shards that Drive has (unknown at the start of a sitting)
    for pass_index, p in enumerate(PASSES):
        todo = _pass_problems(p, problems, out, shard_size)
        if todo is None:
            stopped = "time_budget"
            break
        chunks = _chunks(todo, shard_size)
        for index, chunk in enumerate(chunks):
            path = out / shard_name(p.name, index)
            if path.is_file():
                continue
            expected = slowest_in.get(p.name, slowest * (TOPUP_FACTOR if p.topup_of else 1.0))
            if clock() + SHARD_MARGIN * expected > deadline:
                stopped = "time_budget"
                break
            started, seed = clock(), meta["seed"] + 1_000_000 * pass_index + index
            results = solve([q.question for q in chunk], p.attempts, seed)
            records = [{"problem_id": q.id, "source": q.source, "pass": p.name, "attempt": k, "question": q.question,
                        "reference": q.answer, "output": a.text, "finish_reason": a.finish_reason,
                        "tokens": a.tokens, "seed": seed, "model": meta["model"], "revision": meta["revision"]}
                       for q, attempts in zip(chunk, results, strict=True) for k, a in enumerate(attempts)]
            _write_shard(path, records)
            took = clock() - started
            slowest, written = max(slowest, took), written + 1
            slowest_in[p.name] = max(slowest_in.get(p.name, 0.0), took)
            kept = sum(_kept(r) for r in records)
            speed = sum(r["tokens"] for r in records) / took if took > 0 else 0.0
            log(f"[math] {p.name} shard {index + 1}/{len(chunks)}: {kept}/{len(records)} kept, {speed:.0f} tokens/s")
            if upload is not None:
                unsent = not _try_upload(upload, out, log)
        if stopped != "finished":
            break
    if upload is not None and unsent:  # nothing new to write, or the last upload failed: Kaggle may lack shards
        unsent = not _try_upload(upload, out, log)
    shards, attempts, kept = _totals(out)
    if stopped == "finished" and not unsent:
        log(f"[math] FINISHED: every pass is done ({kept} kept). You can close this tab.")
    elif stopped == "finished":
        log("[math] every pass is done, but the upload to Kaggle failed: run it again later "
            "(your answers are safe on Google Drive).")
    else:
        log(f"[math] stopped before Colab's time limit: {shards} shards, {kept} kept so far. Run it again later.")
    return {"shards_written": written, "shards_present": shards, "attempts": attempts, "kept": kept,
            "stopped": stopped}


class VllmSolver:  # pragma: no cover - needs a CUDA GPU (Colab's T4)
    """DeepSeek-R1-Distill in vLLM: no system prompt, DeepSeek's instruction in the user turn, n attempts each.

    The run's seed is given to the engine once: vLLM samples requests that carry their own seed one at a time, which
    can slow the batch, and a finished shard is never written again, so per-shard seeds would buy nothing."""

    def __init__(self, model: str = DEFAULT_MODEL, revision: str = DEFAULT_REVISION, *, max_tokens: int = MAX_TOKENS,
                 max_model_len: int = 6_144, max_num_seqs: int = 128, temperature: float = TEMPERATURE,
                 top_p: float = TOP_P, seed: int = DEFAULT_SEED) -> None:
        from vllm import LLM

        self._llm = LLM(model=model, revision=revision, tokenizer_revision=revision, dtype="half",
                        max_model_len=max_model_len, max_num_seqs=max_num_seqs, seed=seed)
        self._sampling = {"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens}

    def __call__(self, questions: Sequence[str], n: int, seed: int) -> list[list[Attempt]]:
        from vllm import SamplingParams

        params = SamplingParams(n=n, **self._sampling)  # ``seed`` is recorded per shard; the engine's seed is used
        conversations = [[{"role": "user", "content": user_prompt(q)}] for q in questions]
        outputs = self._llm.chat(conversations, params, use_tqdm=False)
        return [[Attempt(c.text, c.finish_reason or "", len(c.token_ids)) for c in o.outputs] for o in outputs]


class KaggleUploader:
    """Copies the shards to ``staging`` and creates (first time) or versions the private Kaggle dataset."""

    def __init__(self, dataset: str, staging: Path, run: Callable = subprocess.run) -> None:
        self._dataset, self._staging, self._run = dataset, Path(staging), run
        self._exists: bool | None = None

    def _kaggle(self, *args: str) -> subprocess.CompletedProcess:
        # a hung upload must not hold the GPU for the rest of the sitting; TimeoutExpired is caught like any failure
        return self._run(["kaggle", "datasets", *args], capture_output=True, text=True, timeout=UPLOAD_TIMEOUT_SECONDS)

    def __call__(self, out: Path) -> None:
        self._staging.mkdir(parents=True, exist_ok=True)
        files = [*Path(out).glob("*.jsonl"), *Path(out).glob("*.json")]
        for path in files:
            shutil.copy2(path, self._staging / path.name)
        user, _, slug = self._dataset.partition("/")
        (self._staging / "dataset-metadata.json").write_text(
            json.dumps(dataset_metadata(user, slug, "llm math raw"), indent=2), encoding="utf-8")
        if self._exists is None:
            self._exists = self._kaggle("files", self._dataset).returncode == 0
        shards = sum(path.suffix == ".jsonl" for path in files)
        args = ("version", "-p", str(self._staging), "-m", f"{shards} shards") if self._exists else \
            ("create", "-p", str(self._staging))
        result = self._kaggle(*args)
        said = f"{result.stdout or ''}\n{result.stderr or ''}"
        # kaggle 2.2.4 prints "Dataset version creation error: ..." and still exits 0 when the server refuses
        if result.returncode != 0 or "error" in said.lower():
            self._exists = None  # ask again next time instead of trusting a check made before the failure
            raise RuntimeError(f"kaggle datasets {args[0]} failed: {said.strip()[-500:]}")
        self._exists = True
