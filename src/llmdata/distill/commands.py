"""Command-line commands of the distillation pipeline, registered by ``llmdata.cli``.

Heavy dependencies (datasketch, vLLM) are imported inside the commands, so the data jobs never need them.
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

from llmdata.config import CODE_TARGETS, DEFAULT_WORKERS, QWEN_DISTILL
from llmdata.sources import SourceFactory

DISTILL_SEED = 20261013
DISTILL_TOTAL = 190_000  # prompts; about 50M kept tokens at the expected keep rate (re-set after the small run)
SHARD_SIZE = 500  # small enough that a session loses little when it stops, large enough to batch the teacher well
TEACHER_TEST_PER_LANGUAGE = 10


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("distill-generate", help="run the teacher over numbered prompt shards (Kaggle GPU)")
    p.add_argument("--code-chunks", type=Path, nargs="+", required=True, help="chunk outputs with code shards")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--partner", type=Path, nargs="*", default=[], help="earlier sessions' outputs to carry forward")
    p.add_argument("--teacher", required=True, help="Hugging Face model id")
    p.add_argument("--revision", required=True, help="model commit hash")
    p.add_argument("--mode", choices=("full", "teacher-test"), default="full")
    p.add_argument("--total", type=int, default=DISTILL_TOTAL, help="prompts in the full run")
    p.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    p.add_argument("--seed", type=int, default=DISTILL_SEED)
    p.add_argument("--hours", type=float, default=8.0, help="stop starting new shards after this long")
    p.add_argument("--tensor-parallel", type=int, default=2, help="GPUs per model (Kaggle T4 x2 = 2)")
    p.add_argument("--code-max-tokens", type=int, default=3072, help="answer plus test program")
    p.add_argument("--chat-max-tokens", type=int, default=1500)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--text-only", action="store_true",
                   help="skip a vision model's image memory (more room for answers); not for text-only models")
    p.add_argument("--kv-cache-gib", type=float, help="GPU memory per GPU for answers being written (default: 3 GiB "
                   "with --text-only); not part of the run's identity")
    p.add_argument("--max-num-seqs", type=int, help="answers written at once (default 64); not part of the identity")

    p = sub.add_parser("distill-speed-test", help="time the teacher on a sample of the real prompts with several "
                       "GPU memory settings (Kaggle GPU)")
    p.add_argument("--code-chunks", type=Path, nargs="+", required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--text-only", action="store_true")
    p.add_argument("--tensor-parallel", type=int, default=2)
    p.add_argument("--prompts", type=int, default=150, help="prompts each setting writes (the first of the real run)")

    p = sub.add_parser("distill-verify", help="run the tests and text filters on raw shards; resumable (Kaggle CPU)")
    p.add_argument("--raw", type=Path, nargs="+", required=True, help="folders holding raw/raw-*.jsonl")
    p.add_argument("--previous", type=Path, nargs="*", default=[], help="earlier sessions' checked results")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--hours", type=float, default=10.0, help="stop starting new shards after this long")

    p = sub.add_parser("distill-finalize", help="drop too-long and duplicate conversations; write verified Parquet")
    p.add_argument("--raw", type=Path, nargs="+", required=True, help="folders holding raw/raw-*.jsonl")
    p.add_argument("--checked", type=Path, nargs="+", required=True, help="folders holding checked/checked-*.jsonl")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("distill-sandbox-test", help="check that every language's toolchain runs and fails correctly")
    p.add_argument("--languages", nargs="*", default=[])

    p = sub.add_parser("build-sft-qwen", help="tokenize verified conversations into llm-sft-qwen")
    p.add_argument("--verified", type=Path, required=True, help="folder holding verified/verified-*.parquet")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    p = sub.add_parser("make-kaggle-distill", help="generate the distillation Kaggle jobs")
    p.add_argument("--username", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidate", action="append", required=True, help="MODEL@REVISION for the teacher test")
    p.add_argument("--teacher", help="MODEL@REVISION chosen after the teacher test; adds the generation jobs")
    p.add_argument("--total", type=int)
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-p", type=float)
    p.add_argument("--top-k", type=int)
    p.add_argument("--presence-penalty", type=float)
    p.add_argument("--text-only", action="store_true", help="pass --text-only to every generation job")


def engine_options(args: argparse.Namespace) -> dict:
    """The GPU memory settings for the teacher: how much memory holds answers being written, and how many at once."""
    from llmdata.distill.generate import MAX_NUM_SEQS

    return {"kv_cache_bytes": int(args.kv_cache_gib * 1024**3) if args.kv_cache_gib else None,
            "max_num_seqs": args.max_num_seqs or MAX_NUM_SEQS}


def run_meta(args: argparse.Namespace, shard_size: int) -> dict:
    """The run's identity (raw/meta.json): shards from a different identity are refused. Memory settings are not in it."""
    from llmdata.distill.templates import PROMPT_VERSION

    return {"teacher": args.teacher, "revision": args.revision, "seed": args.seed, "mode": args.mode,
            "shard_size": shard_size, "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
            "presence_penalty": args.presence_penalty, "code_max_tokens": args.code_max_tokens,
            "chat_max_tokens": args.chat_max_tokens, "prompt_version": PROMPT_VERSION}


def make_teacher(args: argparse.Namespace) -> Callable:  # pragma: no cover - needs vLLM and a CUDA GPU
    from llmdata.distill.generate import VllmTeacher

    return VllmTeacher(args.teacher, args.revision, tensor_parallel=args.tensor_parallel,
                       temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                       presence_penalty=args.presence_penalty, seed=args.seed, text_only=args.text_only,
                       **engine_options(args))


def _generate(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.distill.generate import TeacherInfo, run_generation
    from llmdata.distill.prompts import SnippetSampler, code_shards, prompt_specs, teacher_test_specs
    from llmdata.tok import load_tokenizer

    shards = code_shards(args.code_chunks)
    missing = sorted(set(CODE_TARGETS) - set(shards))
    if missing:  # fail now, not after the teacher has spent minutes loading
        raise ValueError(f"no code shards for {missing} under {[str(p) for p in args.code_chunks]}")
    snippet = SnippetSampler(shards, load_tokenizer(args.tokenizer))
    if args.mode == "teacher-test":
        total = size = TEACHER_TEST_PER_LANGUAGE * len(CODE_TARGETS)

        def specs_for(start: int, stop: int) -> list:
            return teacher_test_specs(start, stop, args.seed, snippet, TEACHER_TEST_PER_LANGUAGE)
    else:
        total, size = args.total, args.shard_size

        def specs_for(start: int, stop: int) -> list:
            return prompt_specs(start, stop, args.seed, snippet)
    info = TeacherInfo(args.teacher, args.revision, args.code_max_tokens, args.chat_max_tokens)
    result = run_generation(args.out, args.partner, total, size, specs_for, make_teacher(args), info,
                            run_meta(args, size), time.monotonic() + args.hours * 3600)
    print(json.dumps(result), flush=True)
    return 0


def _speed_test(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.distill.speed import run_speed_test

    base = ["--code-chunks", *map(str, args.code_chunks), "--tokenizer", str(args.tokenizer), "--teacher", args.teacher,
            "--revision", args.revision, "--mode", "full", "--total", str(args.prompts), "--shard-size",
            str(args.prompts), "--hours", "1", "--tensor-parallel", str(args.tensor_parallel),
            *(["--text-only"] if args.text_only else [])]
    results = run_speed_test(base, args.out)
    print(json.dumps(results["choice"]), flush=True)
    return 0


def _verify(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.distill import sandbox
    from llmdata.distill.verify import ToolchainError, check_shards, code_languages

    languages = code_languages(args.raw)
    if languages:  # a broken toolchain would otherwise fail every program in its language, permanently
        broken = {lang: result for lang, result in sandbox.sandbox_self_test(languages).items() if result != "ok"}
        if broken:
            raise ToolchainError(f"sandbox self-test failed: {broken}")
    result = check_shards(args.raw, args.out, workers=args.workers, previous=args.previous,
                          deadline=time.monotonic() + args.hours * 3600)
    print(json.dumps(result), flush=True)
    return 0


def _finalize(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.distill.verify import finalize
    from llmdata.tok import load_tokenizer

    report = finalize(args.raw, args.checked, args.out, load_tokenizer(args.tokenizer))
    print(json.dumps({key: report[key] for key in ("records", "kept", "tokens", "low_pass_rate")}), flush=True)
    return 0


def _sandbox_test(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.distill.sandbox import sandbox_self_test

    results = sandbox_self_test(args.languages or None)
    for language, result in results.items():
        print(f"{language}: {result}", flush=True)
    return 0 if all(result == "ok" for result in results.values()) else 1


def _build_sft_qwen(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.sft import SftContext, build_sft
    from llmdata.sources import local_source_factory
    from llmdata.textclean import load_benchmark_lines
    from llmdata.tok import load_tokenizer

    ctx = SftContext(tokenizer=load_tokenizer(args.tokenizer), contamination=load_benchmark_lines(factory),
                     source_factory=local_source_factory(args.verified), workers=args.workers)
    stats = build_sft((QWEN_DISTILL,), ctx, args.out, "", "", include_identity=False)
    print(f"sft-qwen: {stats['train_conversations']:,} train / {stats['val_conversations']:,} val conversations",
          flush=True)
    return 0


def _make_kaggle_distill(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.distill.kaggle import parse_teacher, write_distill_bundle

    for teacher in [*args.candidate, *([args.teacher] if args.teacher else [])]:
        parse_teacher(teacher)  # refuse a malformed MODEL@REVISION before writing anything
    pairs = (("--total", args.total), ("--temperature", args.temperature), ("--top-p", args.top_p),
             ("--top-k", args.top_k), ("--presence-penalty", args.presence_penalty))
    options = [str(item) for flag, value in pairs if value is not None for item in (flag, value)]
    options += ["--text-only"] if args.text_only else []
    for path in write_distill_bundle(args.username, args.out, args.candidate, args.teacher, options):
        print(path)
    return 0


COMMANDS = {
    "distill-generate": _generate,
    "distill-speed-test": _speed_test,
    "distill-verify": _verify,
    "distill-finalize": _finalize,
    "distill-sandbox-test": _sandbox_test,
    "build-sft-qwen": _build_sft_qwen,
    "make-kaggle-distill": _make_kaggle_distill,
}
