"""Command-line commands of the honesty round, registered by ``llmdata.cli``."""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from llmdata.sources import SourceFactory

HONEST_SEED = 20261215
HONEST_TOTAL = 7_000
CLAIMS_SEED = 20261219
CLAIMS_TOTAL = 2_500  # pairs: 120 wordings for the exam claims, the rest for training
TEMPERATURE = 0.8  # a little more variety than the Qwen run's 0.7: the prompts here are much alike


def add_parsers(sub: argparse._SubParsersAction) -> None:
    for command, text, total, seed in (
            ("honest-generate", "the teacher writes the honesty examples (Kaggle GPU)", HONEST_TOTAL, HONEST_SEED),
            ("honest-claims", "the teacher writes the true/false claim pairs (Kaggle GPU)", CLAIMS_TOTAL, CLAIMS_SEED)):
        p = sub.add_parser(command, help=text)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--teacher", required=True, help="Hugging Face model id")
        p.add_argument("--revision", required=True, help="model commit hash")
        p.add_argument("--total", type=int, default=total)
        p.add_argument("--seed", type=int, default=seed)
        p.add_argument("--tensor-parallel", type=int, default=2)
        p.add_argument("--name", default="Nova")
        p.add_argument("--creator", default="Anindya")

    p = sub.add_parser("honest-build", help="check the honesty examples and write sft-honest and sft-replay")
    p.add_argument("--raw", type=Path, required=True, help="the honest-raw folder of llm-honest-gen")
    p.add_argument("--claims", type=Path, required=True, help="the claims-raw folder of llm-honest-claims")
    p.add_argument("--replay", type=Path, nargs="+", required=True, help="the folders sft, sft-qwen and sft-math")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("make-kaggle-honest", help="generate the jobs llm-honest-gen, llm-honest-claims and llm-sft-honest")
    p.add_argument("--username", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--teacher", required=True, help="MODEL@REVISION")


def make_teacher(args: argparse.Namespace) -> Callable:  # pragma: no cover - needs vLLM and a CUDA GPU
    from llmdata.distill.generate import VllmTeacher

    return VllmTeacher(args.teacher, args.revision, tensor_parallel=args.tensor_parallel, temperature=TEMPERATURE,
                       seed=args.seed, text_only=True)


def _meta(args: argparse.Namespace, version: str) -> dict:
    return {"teacher": args.teacher, "revision": args.revision, "seed": args.seed, "temperature": TEMPERATURE,
            "prompt_version": version, "name": args.name, "creator": args.creator}


def _claims(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.honest.claims import CLAIMS_VERSION, claim_pairs, run_claims

    result = run_claims(claim_pairs(args.total, args.seed), args.out, make_teacher(args), _meta(args, CLAIMS_VERSION),
                        args.name, args.creator)
    print(json.dumps(result), flush=True)
    return 0


def _generate(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.honest.generate import run_honest_generation
    from llmdata.honest.prompts import PROMPT_VERSION, honest_specs

    result = run_honest_generation(honest_specs(args.total, args.seed), args.out, make_teacher(args),
                                   _meta(args, PROMPT_VERSION), args.name, args.creator)
    print(json.dumps(result), flush=True)
    return 0


def _build(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.honest.build import build_honest
    from llmdata.tok import load_tokenizer

    build_honest(args.raw, args.claims, args.replay, args.out, load_tokenizer(args.tokenizer))
    return 0


def _make_kaggle(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.honest.kaggle import write_honest_bundle

    for path in write_honest_bundle(args.username, args.out, args.teacher):
        print(path)
    return 0


COMMANDS = {"honest-generate": _generate, "honest-claims": _claims, "honest-build": _build, "make-kaggle-honest": _make_kaggle}
