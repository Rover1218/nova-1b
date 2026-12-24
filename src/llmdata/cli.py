"""llmdata command line: train-tokenizer, build-chunk, build-sft, report, make-kaggle, and the distill-* and math-*
commands."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from llmdata.build import BuildContext, build_chunk, iter_tokenizer_sample
from llmdata.config import (
    CHUNKS,
    DEFAULT_WORKERS,
    PRETRAIN_TARGETS,
    SFT_SOURCES,
    SOURCES,
    TOKENIZER_SAMPLE_CHARS,
    VOCAB_SIZE,
)
from llmdata.distill import commands as distill_commands
from llmdata.honest import commands as honest_commands
from llmdata.mathset import commands as math_commands
from llmdata.report import build_report
from llmdata.sft import SftContext, build_sft, identity_conversations
from llmdata.sources import SourceFactory, hf_source_factory
from llmdata.textclean import load_benchmark_lines
from llmdata.tok import export_hf, file_sha256, load_tokenizer, train_tokenizer

Command = Callable[[argparse.Namespace, SourceFactory], int]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llmdata", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train-tokenizer", help="train tokenizer.json on a sample of the pretraining mix")
    p.add_argument("--out", type=Path, required=True, help="output directory")
    p.add_argument("--sample-chars", type=int, default=TOKENIZER_SAMPLE_CHARS)
    p.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    p = sub.add_parser("build-chunk", help="tokenize one chunk of pretraining data")
    p.add_argument("--chunk", required=True, choices=sorted(CHUNKS))
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    p = sub.add_parser("build-sft", help="build the chat (SFT) dataset")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--creator-name", required=True)
    p.add_argument("--exclude", action="append", default=[], help="SFT source key to leave out (repeatable)")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)

    p = sub.add_parser("report", help="write the markdown data report")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--chunks", type=Path, nargs="+", required=True)
    p.add_argument("--sft", type=Path)
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("make-kaggle", help="generate the Kaggle dataset and job folders")
    p.add_argument("--username", required=True)
    p.add_argument("--wheel", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model-name")
    p.add_argument("--creator-name")

    distill_commands.add_parsers(sub)
    honest_commands.add_parsers(sub)
    math_commands.add_parsers(sub)
    return parser


def _train_tokenizer(args: argparse.Namespace, factory: SourceFactory) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    chars: dict[str, int] = {}

    def texts() -> Iterator[str]:
        for key, text in iter_tokenizer_sample(SOURCES, PRETRAIN_TARGETS, args.sample_chars, factory,
                                               workers=args.workers):
            chars[key] = chars.get(key, 0) + len(text)
            yield text

    tok = train_tokenizer(texts(), vocab_size=args.vocab_size)
    if tok.get_vocab_size() != args.vocab_size:
        print(f"error: trained vocabulary has {tok.get_vocab_size()} tokens, expected {args.vocab_size}; "
              "the sample is too small", file=sys.stderr)
        return 1
    path = args.out / "tokenizer.json"
    tok.save(str(path))
    stats = {"chars_per_source": chars, "sha256": file_sha256(path)}
    (args.out / "sample_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    try:
        export_hf(tok, args.out / "hf")
    except ImportError:
        print("note: transformers is not installed; skipped the Hugging Face export", flush=True)
    print(f"tokenizer written to {path} ({tok.get_vocab_size():,} tokens)", flush=True)
    return 0


def _build_chunk(args: argparse.Namespace, factory: SourceFactory) -> int:
    contamination = load_benchmark_lines(factory)
    print(f"decontamination set: {len(contamination):,} benchmark lines", flush=True)
    ctx = BuildContext(
        tokenizer=load_tokenizer(args.tokenizer),
        tokenizer_sha256=file_sha256(args.tokenizer),
        contamination=contamination,
        source_factory=factory,
        workers=args.workers,
    )
    build_chunk(CHUNKS[args.chunk], SOURCES, ctx, args.out)
    return 0


def _build_sft(args: argparse.Namespace, factory: SourceFactory) -> int:
    identity_conversations(args.model_name, args.creator_name)  # validate names before any download
    ctx = SftContext(
        tokenizer=load_tokenizer(args.tokenizer),
        contamination=load_benchmark_lines(factory),
        source_factory=factory,
        workers=args.workers,
    )
    stats = build_sft(SFT_SOURCES, ctx, args.out, args.model_name, args.creator_name,
                      exclude=frozenset(args.exclude))
    print(f"sft: {stats['train_conversations']:,} train / {stats['val_conversations']:,} val conversations",
          flush=True)
    return 0


def _report(args: argparse.Namespace, factory: SourceFactory) -> int:
    text = build_report(args.chunks, load_tokenizer(args.tokenizer), args.sft)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"report written to {args.out}", flush=True)
    return 0


def _make_kaggle(args: argparse.Namespace, factory: SourceFactory) -> int:
    from llmdata.kaggle_tools import write_kaggle_bundle

    for path in write_kaggle_bundle(args.username, args.wheel, args.out, args.model_name, args.creator_name):
        print(path)
    return 0


_COMMANDS: dict[str, Command] = {
    "train-tokenizer": _train_tokenizer,
    "build-chunk": _build_chunk,
    "build-sft": _build_sft,
    "report": _report,
    "make-kaggle": _make_kaggle,
    **distill_commands.COMMANDS,
    **honest_commands.COMMANDS,
    **math_commands.COMMANDS,
}


def main(argv: Sequence[str] | None = None, factory: SourceFactory = hf_source_factory) -> int:
    args = _parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args, factory)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
