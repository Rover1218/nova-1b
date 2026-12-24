"""nova command line: train, bench, eval, sample, chat, export-hf, speed-test, make-kaggle-train, make-kaggle-chat."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.sharding import Mesh

from llmdata.config import EOT_ID, IM_END_ID
from llmdata.tok import decode, encode_plain, load_tokenizer
from nova.chat import CHAT_SAMPLE_TOKENS, chat_prompt, trim_history
from nova.chat_data import discover_chat_sets
from nova.checkpoint import load_params
from nova.config import (MODELS, TRAIN_PRESETS, ModelConfig, TrainConfig, micro_layout, parse_compute, parse_mix,
                         with_overrides)
from nova.data import discover_sources
from nova.generate import generate
from nova.kaggle import TPU_DEVICES, write_chat_bundle, write_train_bundle
from nova.session import INIT_MODES, SessionOptions, run_session
from nova.speed import run_speed_test, time_compute
from nova.train import abstract_state, benchmark, make_eval_step, make_mesh, validation_losses

Command = Callable[[argparse.Namespace], int]
OFFSET_HELP = ("draw a different stream of batches (1, 2, ...) after a NaN or loss-spike stop; "
               "default: keep the resumed checkpoint's offset")
COMPUTE_HELP = ("how the TPU runs a phase: PHASE=TOKENS joins the drawn micro-batches into pieces of TOKENS, "
                "PHASE=TOKENS:no-remat also turns recomputation off; repeatable; the batches stay the same")
MIX_HELP = ("chat datasets to train on, replacing the preset's mix: NAME=TIMES (passes per epoch), or "
            "NAME=TIMES:optional to skip it with a warning when it is not attached; repeatable")


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="nova-1b", choices=sorted(MODELS))
    p.add_argument("--preset", default="full", choices=sorted(TRAIN_PRESETS), help="training config preset")
    p.add_argument("--total-steps", type=int)
    p.add_argument("--anneal-start", type=int, help="step where the last (long-context, decay) phase starts")
    p.add_argument("--micro-tokens", type=int, help="tokens per gradient-accumulation micro-batch")
    p.add_argument("--time-budget-hours", type=float)
    p.add_argument("--mix", action="append", help=MIX_HELP)


def _add_compute_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--compute", action="append", help=COMPUTE_HELP)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nova", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="run one training session (resume, train to a limit, save)")
    p.add_argument("--data", type=Path, required=True, help="folder searched for llmdata manifest.json files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume-from", type=Path, help="folder searched for the newest checkpoint (required to exist)")
    p.add_argument("--tokenizer", type=Path, help="tokenizer.json, for sample generations")
    p.add_argument("--max-steps", type=int, help="stop after this many steps in this session")
    p.add_argument("--data-offset", type=int, help=OFFSET_HELP)
    p.add_argument("--init-from", type=Path, help="start a new run from the newest checkpoint here (any config), "
                   "unless --resume-from finds this run's own checkpoint")
    p.add_argument("--init-mode", default="weights", choices=INIT_MODES,
                   help="weights: parameters only, fresh optimizer, step 0 (fine-tuning); full: the whole state")
    _add_config_args(p)
    _add_compute_arg(p)

    p = sub.add_parser("bench", help="measure speed and memory at one phase's shape")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--phase", required=True)
    p.add_argument("--steps", type=int, default=5)
    _add_config_args(p)
    _add_compute_arg(p)

    p = sub.add_parser("speed-test", help="measure data reading, then speed and memory per compute setting (TPU)")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="speed-test.json and speed-test.md are written here")
    _add_config_args(p)

    p = sub.add_parser("speed-combo", help="one speed-test combination (run by speed-test in a fresh process)")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--phase", required=True)
    _add_config_args(p)
    _add_compute_arg(p)

    p = sub.add_parser("eval", help="validation losses of exported bf16 parameters")
    p.add_argument("--params", type=Path, required=True, help="a nova-params-bf16 folder")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--phase", help="phase whose context length to use (default: the first)")
    _add_config_args(p)

    p = sub.add_parser("sample", help="generate text from exported bf16 parameters")
    p.add_argument("--params", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--prompt", action="append", required=True, help="repeatable")
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    _add_config_args(p)

    p = sub.add_parser("chat", help="talk to exported parameters (on Windows this runs on the CPU: slow)")
    p.add_argument("--params", type=Path, required=True, help="a nova-params-bf16 or nova-chat-best folder")
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--system", help="an optional system message")
    p.add_argument("--max-new", type=int, default=CHAT_SAMPLE_TOKENS, help="longest reply, in tokens")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    _add_config_args(p)

    p = sub.add_parser("export-hf", help="convert exported parameters to a Hugging Face Llama folder for the app")
    p.add_argument("--params", type=Path, required=True, help="a nova-params-bf16 or nova-chat-best folder")
    p.add_argument("--tokenizer-hf", type=Path, help="the tokenizer's hf folder, copied into the output")
    p.add_argument("--out", type=Path, required=True, help="a new, empty folder")
    _add_config_args(p)

    p = sub.add_parser("exam", help="grade frozen Nova versions on the exam (docs/07-exam.md)")
    p.add_argument("--version", action="append", required=True,
                   help="NAME=FOLDER: a frozen version's converted folder (config.json, model.safetensors); repeatable")
    p.add_argument("--tokenizer", type=Path, required=True, help="Nova's tokenizer.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--engines", default="vllm,transformers",
                   help="engines to try in order; the first that reproduces Nova's own answers is used")
    p.add_argument("--questions", type=Path, help="a JSON-lines file of questions instead of exam v1 (trials, tests)")
    p.add_argument("--extra", type=Path, help="a JSON-lines file of questions added to exam v1 (the part honest)")
    p.add_argument("--max-new", type=int, help="answer limit in tokens (exam v1: 1,024; lower only for trials)")
    p.add_argument("--limit", type=int, help="only the first N questions of each part (a trial)")
    p.add_argument("--hours", type=float, default=11.0,
                   help="stop with an unscored report after this many hours (a Kaggle GPU session ends at 12)")

    p = sub.add_parser("make-kaggle-exam", help="generate the Kaggle GPU job that grades frozen Nova versions")
    p.add_argument("--username", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--versions", nargs="+", required=True, help="frozen datasets, e.g. nova-chat-v1 nova-chat-v2")
    p.add_argument("--smoke", action="store_true", help="a short trial job: 3 questions per part, short answers")
    p.add_argument("--honest", action="store_true", help="add llm-sft-honest's held-out behaviour questions")

    p = sub.add_parser("make-kaggle-honest", help="generate the honesty round's TPU training job (nova-honest)")
    p.add_argument("--username", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init-source", default="nova-chat-b", help="the job whose output holds the finished chat model")

    p = sub.add_parser("make-kaggle-train", help="generate the Kaggle TPU trial and pretraining jobs")
    p.add_argument("--username", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-offset", type=int, help=OFFSET_HELP)
    _add_config_args(p)

    p = sub.add_parser("make-kaggle-chat", help="generate the Kaggle TPU chat fine-tuning jobs and their TPU test")
    p.add_argument("--username", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init-source", required=True,
                   help="the pretraining job whose output holds the checkpoint to fine-tune (nova-train-a or -b)")
    p.add_argument("--mix", action="append", help=MIX_HELP)
    p.add_argument("--attach", action="append", default=[], help="another Kaggle job with chat data (repeatable)")
    p.add_argument("--time-budget-hours", type=float)
    return parser


def _configs(args: argparse.Namespace) -> tuple[ModelConfig, TrainConfig]:
    train_cfg = with_overrides(TRAIN_PRESETS[args.preset], total_steps=args.total_steps,
                               anneal_start=args.anneal_start, micro_tokens=args.micro_tokens,
                               time_budget_hours=args.time_budget_hours,
                               mix=parse_mix(args.mix) if args.mix else None,
                               compute=parse_compute(args.compute) if getattr(args, "compute", None) else None)
    return MODELS[args.model], train_cfg


def _load_exported(path: Path, model_cfg: ModelConfig, train_cfg: TrainConfig, mesh: Mesh) -> dict:
    target = abstract_state(model_cfg, train_cfg, mesh)["params"]
    return load_params(path, jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, jnp.bfloat16,
                                                                          sharding=x.sharding), target))


def _train(args: argparse.Namespace) -> int:
    model_cfg, train_cfg = _configs(args)
    tokenizer = load_tokenizer(args.tokenizer) if args.tokenizer else None
    options = SessionOptions(args.out, args.resume_from, args.max_steps, tokenizer, args.data_offset,
                             init_from=args.init_from, init_mode=args.init_mode)
    data = discover_chat_sets(args.data) if train_cfg.chat is not None else discover_sources(args.data)
    result = run_session(model_cfg, train_cfg, data, options)
    if not result.saved:
        print(f"error: training stopped at step {result.end_step} without saving ({result.stop_reason}); "
              "the previous checkpoint is still the latest good one", file=sys.stderr)
        return 1
    return 0


def _bench(args: argparse.Namespace) -> int:
    model_cfg, train_cfg = _configs(args)
    print(json.dumps(benchmark(model_cfg, train_cfg, discover_sources(args.data), args.phase, args.steps)))
    return 0


def _config_flags(args: argparse.Namespace) -> list[str]:
    """The pretraining config options as given, to pass on to another command (a Kaggle job, a child process)."""
    pairs = (("--model", args.model), ("--preset", args.preset), ("--total-steps", args.total_steps),
             ("--anneal-start", args.anneal_start), ("--micro-tokens", args.micro_tokens),
             ("--time-budget-hours", args.time_budget_hours))
    return [str(item) for flag, value in pairs if value is not None for item in (flag, value)]


def _speed_test(args: argparse.Namespace) -> int:
    model_cfg, train_cfg = _configs(args)
    results = run_speed_test(model_cfg, train_cfg, _config_flags(args), args.data, args.out)
    print(json.dumps(results["choice"]))
    return 0


def _speed_combo(args: argparse.Namespace) -> int:
    model_cfg, train_cfg = _configs(args)
    print(json.dumps(time_compute(model_cfg, train_cfg, discover_sources(args.data), args.phase)), flush=True)
    return 0


def _eval(args: argparse.Namespace) -> int:
    model_cfg, train_cfg = _configs(args)
    phase = next((p for p in train_cfg.phases if args.phase in (None, p.name)), None)
    if phase is None:
        raise ValueError(f"unknown phase {args.phase!r}")
    mesh = make_mesh()
    params = _load_exported(args.params, model_cfg, train_cfg, mesh)
    _, rows = micro_layout(train_cfg, phase, mesh.size)
    losses = validation_losses(make_eval_step(model_cfg, train_cfg, mesh), params, discover_sources(args.data),
                               phase.seq_len, train_cfg.val_windows, rows)
    print(json.dumps(losses, indent=2))
    return 0


def _sample(args: argparse.Namespace) -> int:
    model_cfg, train_cfg = _configs(args)
    params = _load_exported(args.params, model_cfg, train_cfg, make_mesh())
    tokenizer = load_tokenizer(args.tokenizer)
    outputs = generate(params, model_cfg, encode_plain(tokenizer, args.prompt), args.max_new,
                       temperature=args.temperature, top_p=args.top_p, seed=args.seed, stop_id=EOT_ID)
    for prompt, out in zip(args.prompt, outputs):
        print(f"--- {prompt}\n{prompt}{decode(tokenizer, out)}")
    return 0


def _chat(args: argparse.Namespace) -> int:
    model_cfg, train_cfg = _configs(args)
    params = _load_exported(args.params, model_cfg, train_cfg, make_mesh())
    tokenizer = load_tokenizer(args.tokenizer)
    history = [{"role": "system", "content": args.system}] if args.system else []
    print("Nova chat: type a message and press Enter; an empty line ends the chat.", flush=True)
    for turn in itertools.count():
        try:
            text = input("you> ").strip()
        except EOFError:
            break
        if not text:
            break
        try:
            asked = trim_history(tokenizer, [*history, {"role": "user", "content": text}], args.max_new)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            continue
        [out] = generate(params, model_cfg, [chat_prompt(tokenizer, asked)], args.max_new,
                         temperature=args.temperature, top_p=args.top_p, seed=args.seed + turn, stop_id=IM_END_ID)
        reply = decode(tokenizer, out).strip()
        history = [*asked, {"role": "assistant", "content": reply}]
        print(f"nova> {reply}", flush=True)
    return 0


def _make_kaggle_train(args: argparse.Namespace) -> int:
    _, train_cfg = _configs(args)  # refuse invalid overrides here rather than on the TPU
    for phase in train_cfg.phases:
        micro_layout(train_cfg, phase, TPU_DEVICES)
    overrides = _config_flags(args)
    train_args = [] if args.data_offset is None else ["--data-offset", str(args.data_offset)]
    for path in write_train_bundle(args.username, args.out, overrides, train_args):
        print(path)
    return 0


def _make_kaggle_chat(args: argparse.Namespace) -> int:
    mix = parse_mix(args.mix) if args.mix else None
    train_cfg = with_overrides(TRAIN_PRESETS["chat"], time_budget_hours=args.time_budget_hours, mix=mix)
    for phase in train_cfg.phases:  # refuse a bad layout here rather than on the TPU
        micro_layout(train_cfg, phase, TPU_DEVICES)
    overrides = [*(item for value in args.mix or () for item in ("--mix", value)),
                 *(("--time-budget-hours", str(args.time_budget_hours)) if args.time_budget_hours else ())]
    for path in write_chat_bundle(args.username, args.out, args.init_source, overrides, args.attach):
        print(path)
    return 0


def _export_hf(args: argparse.Namespace) -> int:
    from nova.export_hf import export_hf

    model_cfg, train_cfg = _configs(args)
    params = _load_exported(args.params, model_cfg, train_cfg, make_mesh())
    report = export_hf(params, model_cfg, args.out, tokenizer_dir=args.tokenizer_hf)
    print(json.dumps(report), flush=True)
    return 0


def _library_versions() -> dict[str, str]:
    """Versions of the libraries that can change an exam's answers, for the report."""
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for package in ("vllm", "transformers", "torch", "jax", "numpy", "safetensors"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            pass
    return found


def _exam(args: argparse.Namespace) -> int:
    from nova.chat import chat_prompt
    from nova.exam.engine import CHECK_CHATS, ENGINES, EngineRefused, checked_engine
    from nova.exam.questions import limit_items, load_exam, read_items
    from nova.exam.run import MAX_NEW, run_exam, start_deadline, write_unscored

    tokenizer = load_tokenizer(args.tokenizer)
    names = [n.strip() for n in args.engines.split(",") if n.strip()]
    unknown = [n for n in names if n not in ENGINES]
    if unknown or not names:
        raise ValueError(f"unknown engines {unknown}; choose from {sorted(ENGINES)}")
    check = [chat_prompt(tokenizer, [{"role": "user", "content": c}]) for c in CHECK_CHATS]
    versions, info = {}, {}
    for spec in args.version:
        name, sep, folder = spec.partition("=")
        if not sep or not name or not (Path(folder) / "model.safetensors").is_file():
            raise ValueError(f"--version {spec!r}: expected NAME=FOLDER with a model.safetensors in FOLDER")
        session = Path(folder) / "session.json"
        info[name] = json.loads(session.read_text(encoding="utf-8")) if session.is_file() else {}

        def picked(engine: str, refused: list[str], name: str = name) -> None:
            info[name].update(engine=engine, refused=refused, libraries=_library_versions())

        versions[name] = checked_engine(Path(folder), [(n, ENGINES[n]) for n in names], check, tokenizer,
                                        label=name, on_pick=picked)
    deadline = start_deadline(args.out, args.hours * 3600)
    items = read_items(args.questions) if args.questions else load_exam()
    if args.extra:
        items = [*items, *read_items(args.extra)]
    if args.limit:
        items = limit_items(items, args.limit)
    trial = bool(args.questions or args.limit or (args.max_new and args.max_new != MAX_NEW))
    try:
        report = run_exam(versions, items, tokenizer, args.out, info=info, max_new=args.max_new or MAX_NEW,
                          trial=trial)
    except EngineRefused as exc:
        write_unscored(args.out, exc.reasons)
        print(f"[exam] no scores: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        deadline.cancel()
    print(json.dumps({name: v["scores"] for name, v in report["versions"].items()}), flush=True)
    return 0


def _make_kaggle_exam(args: argparse.Namespace) -> int:
    from nova.kaggle import write_exam_bundle

    for path in write_exam_bundle(args.username, args.out, args.versions, smoke=args.smoke, honest=args.honest):
        print(path)
    return 0


def _make_kaggle_honest(args: argparse.Namespace) -> int:
    from nova.kaggle import write_honest_training

    for path in write_honest_training(args.username, args.out, args.init_source):
        print(path)
    return 0


_COMMANDS: dict[str, Command] = {
    "exam": _exam,
    "make-kaggle-exam": _make_kaggle_exam,
    "make-kaggle-honest": _make_kaggle_honest,
    "train": _train,
    "bench": _bench,
    "eval": _eval,
    "sample": _sample,
    "chat": _chat,
    "export-hf": _export_hf,
    "speed-test": _speed_test,
    "speed-combo": _speed_combo,
    "make-kaggle-train": _make_kaggle_train,
    "make-kaggle-chat": _make_kaggle_chat,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
