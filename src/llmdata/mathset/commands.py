"""CLI for the math set: math-problems (laptop), math-generate (Colab), math-build (Kaggle job llm-sft-math)."""
from __future__ import annotations

import argparse
import contextlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

from llmdata.sources import SourceFactory, iter_unit_rows
from llmdata.units import list_units


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("math-problems", help="write the GSM8K problem files and the llm-math-problems metadata")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--username", required=True, help="your Kaggle username")

    p = sub.add_parser("math-generate", help="DeepSeek solves the math problems in resumable shards (Colab GPU)")
    p.add_argument("--problems", type=Path, required=True, help="folder with gsm8k-train.jsonl (and deepmind.jsonl)")
    p.add_argument("--out", type=Path, required=True, help="shard folder, e.g. on Google Drive")
    p.add_argument("--hours", type=float, default=11.0, help="stop starting shards before this (Colab allows ~12 h)")
    p.add_argument("--upload", help="private Kaggle dataset to upload the shards to after each one (user/slug)")
    p.add_argument("--shard-size", type=int, default=250)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--seed", type=int, default=20261102)

    p = sub.add_parser("math-build", help="check the attempts again and write the chat dataset sft-math (Kaggle CPU)")
    p.add_argument("--raw", type=Path, required=True, help="folder with the shards (the dataset llm-math-raw)")
    p.add_argument("--problems", type=Path, required=True, help="folder with gsm8k-test.jsonl (llm-math-problems)")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="the sft-math folder to create")


def _rows(factory: SourceFactory, repo: str, revision: str, pattern: str, columns: Sequence[str]) -> Iterator[dict]:
    source = factory(repo, revision, (pattern,))
    with contextlib.closing(iter_unit_rows(source, list_units(source.row_groups()), columns)) as unit_rows:
        for _, rows in unit_rows:
            for i in range(len(rows[columns[0]])):
                yield {column: rows[column][i] for column in columns}


def _math_problems(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.mathset.problems import (GSM8K, GSM8K_TEST_FILE, PROBLEM_FILES, PROBLEMS_DATASET, dataset_metadata,
                                          gsm8k_problems, write_problems)

    out = Path(args.out)
    train = gsm8k_problems(_rows(factory, *GSM8K, "main/train-*.parquet", ("question", "answer")), "train")
    write_problems(out / PROBLEM_FILES["gsm8k"], train)
    test = [row["question"] for row in _rows(factory, *GSM8K, "main/test-*.parquet", ("question",))]
    (out / GSM8K_TEST_FILE).write_text("".join(json.dumps({"question": q}) + "\n" for q in test), encoding="utf-8")
    meta = dataset_metadata(args.username, PROBLEMS_DATASET, "llm math problems")
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"math problems: {len(train):,} GSM8K train, {len(test):,} test questions in {out}", flush=True)
    return 0


def _math_generate(args: argparse.Namespace, factory: SourceFactory) -> int:  # pragma: no cover - needs a GPU
    import tempfile
    import time

    from llmdata.mathset import generate as g
    from llmdata.mathset.check import INSTRUCTION
    from llmdata.mathset.problems import load_problem_sets

    deadline = time.monotonic() + args.hours * 3600  # counted from the start: loading the model uses Colab time too
    sets = load_problem_sets(args.problems)
    print("[math] problems: " + ", ".join(f"{key} {len(items):,}" for key, items in sets.items()), flush=True)
    meta = {"model": g.DEFAULT_MODEL, "revision": g.DEFAULT_REVISION, "temperature": g.TEMPERATURE,
            "top_p": g.TOP_P, "max_tokens": g.MAX_TOKENS, "seed": args.seed, "shard_size": args.shard_size,
            "instruction": INSTRUCTION}
    upload = None if not args.upload else g.KaggleUploader(args.upload, Path(tempfile.gettempdir()) / "llm-math-raw")
    solver = g.VllmSolver(max_num_seqs=args.max_num_seqs, seed=args.seed)
    g.startup_check(solver, sets["gsm8k"], lambda line: print(line, flush=True))
    result = g.run_math_generation(sets, args.out, solver, meta, deadline=deadline, shard_size=args.shard_size,
                                   upload=upload, log=lambda line: print(line, flush=True))
    print(json.dumps(result), flush=True)
    return 0


def _math_build(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.mathset.build import build_math
    from llmdata.textclean import load_benchmark_lines
    from llmdata.tok import load_tokenizer

    build_math(args.raw, args.problems, args.out, load_tokenizer(args.tokenizer), load_benchmark_lines(factory))
    return 0


COMMANDS = {
    "math-problems": _math_problems,
    "math-generate": _math_generate,
    "math-build": _math_build,
}
