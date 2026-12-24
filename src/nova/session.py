"""One training session: resume or start, train until a limit or the time budget, evaluate, then save."""
from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any

from jax.sharding import Mesh

from llmdata.config import IM_END_ID
from llmdata.tok import decode, encode_plain
from nova.chat import CHAT_SAMPLE_PROMPTS, CHAT_SAMPLE_TOKENS, SAMPLES_FILE, chat_prompt, samples_markdown
from nova.chat_data import ChatSet, PackedSampler, resolve_chat
from nova.checkpoint import (EXPORT_DIR, checkpoint_dir, export_params, find_latest_checkpoint, read_meta,
                             restore_any, restore_checkpoint, save_checkpoint)
from nova.config import ModelConfig, TrainConfig, compute_layout, config_hash, micro_layout, phase_at
from nova.data import MixtureSampler, Source, TrainData
from nova.generate import SAMPLE_PROMPTS, generate
from nova.prefetch import ReadAhead
from nova.train import (EvalStep, TrainStep, abstract_state, batch_losses, check_health, init_state, make_eval_step,
                        make_mesh, mfu, state_from_params, train_batch, train_steps)

HISTORY = 100  # recent losses kept for the spike check
UNHEALTHY = ("nan", "spike")
SAMPLE_TOKENS = 64
INIT_MODES = ("weights", "full")
BEST_DIR = "nova-chat-best"  # a chat run's parameters at its lowest validation loss (bf16, like EXPORT_DIR)
BEST_FILE = "best.json"
OVERFIT_RISES = 3  # validation rising at this many evaluations in a row ends a chat run


@dataclass(frozen=True)
class SessionOptions:
    out_dir: Path
    resume_from: Path | None = None  # search here for the newest checkpoint; None starts from scratch
    max_steps: int | None = None  # stop after this many steps in this session
    tokenizer: Any = None  # a tokenizers.Tokenizer for sample generations, or None to skip them
    data_offset: int | None = None  # None keeps the resumed checkpoint's offset (0 when starting fresh)
    init_from: Path | None = None  # no checkpoint of this run under resume_from: start from the newest one here
    init_mode: str = "weights"  # "weights": parameters only, fresh optimizer, step 0; "full": the whole state


@dataclass(frozen=True)
class SessionResult:
    start_step: int
    end_step: int
    stop_reason: str
    saved: bool
    seconds: float


@dataclass(frozen=True)
class _Run:
    model_cfg: ModelConfig
    train_cfg: TrainConfig
    options: SessionOptions
    mesh: Mesh
    sampler: TrainData
    data_offset: int
    lineage: dict | None
    train_steps: Mapping[str, TrainStep]  # by phase name
    eval_step: EvalStep
    clock: Callable[[], float]
    started: float

    @property
    def metrics_path(self) -> Path:
        return Path(self.options.out_dir) / "metrics.jsonl"


def training_data(model_cfg: ModelConfig, train_cfg: TrainConfig, sources: Mapping, data_offset: int) -> TrainData:
    """Pretraining draws mixture windows; chat fine-tuning (``train_cfg.chat``) packs whole conversations."""
    if train_cfg.chat is None:
        return MixtureSampler(sources, train_cfg.seed, model_cfg.vocab_size, data_offset)
    return PackedSampler(sources, train_cfg.chat, train_cfg.phases[0].seq_len, train_cfg.seed, model_cfg.vocab_size,
                         data_offset)


def newest_chat_record(resume_from: Path | None) -> dict | None:
    """The meta of the newest finished checkpoint under ``resume_from`` that records its chat datasets, or None
    (no such checkpoint; checkpoints saved before 2026-11-03 carry no record, pretraining ones never do)."""
    if resume_from is None:
        return None
    records = []
    for meta_path in Path(resume_from).glob("**/ckpt/step_*/meta.json"):
        meta = read_meta(meta_path.parent)
        if "chat_data" in meta:
            records.append((int(meta["step"]), meta))
    return max(records, key=lambda item: item[0])[1] if records else None


def _keep_trained_chat_data(model_cfg: ModelConfig, train_cfg: TrainConfig, sources: Mapping,
                            record: dict | None) -> tuple[TrainConfig, Mapping]:
    """A resumed fine-tuning keeps exactly the datasets it was trained on: one in its mix that was attached later (a
    late math set) is not used in this fine-tuning, instead of changing the run's fingerprint and stopping it. Only
    when that gives exactly the recorded checkpoint's config; otherwise nothing changes (the usual refusal follows)."""
    if record is None:
        return train_cfg, sources
    trained = frozenset(record["chat_data"])
    missing = sorted(trained - set(sources))
    if missing:
        raise FileNotFoundError(f"chat datasets {missing} were trained on in this fine-tuning but are not attached "
                                "now; never delete or rebuild their jobs (llm-sft, llm-sft-qwen, llm-sft-math) "
                                "while fine-tuning runs")
    late = [d.name for d in train_cfg.chat.mix if d.name in sources and d.name not in trained]
    chat = replace(train_cfg.chat, mix=tuple(d for d in train_cfg.chat.mix if d.name not in late))
    candidate = replace(train_cfg, chat=chat)  # without them in the mix, resolve_chat does not warn they are missing
    kept = {name: chat_set for name, chat_set in sources.items() if name in trained}
    if config_hash(model_cfg, resolve_chat(candidate, kept)) != record["config_hash"]:
        return train_cfg, sources
    for name in late:
        print(f"session: ignoring chat dataset {name!r}: attached after this fine-tuning started, so this "
              "fine-tuning does not use it", flush=True)
    return candidate, kept


def run_session(model_cfg: ModelConfig, train_cfg: TrainConfig,
                sources: Mapping[str, Source] | Mapping[str, ChatSet], options: SessionOptions,
                clock: Callable[[], float] = time.monotonic) -> SessionResult:
    """``sources`` are pretraining sources (nova.data) or, for a chat config, chat datasets (nova.chat_data)."""
    started, started_at = clock(), _now()
    if options.init_mode not in INIT_MODES:
        raise ValueError(f"init_mode must be one of {INIT_MODES}, got {options.init_mode!r}")
    _check_fresh_output(Path(options.out_dir))
    if train_cfg.chat is not None:
        train_cfg, sources = _keep_trained_chat_data(model_cfg, train_cfg, sources,
                                                     newest_chat_record(options.resume_from))
    train_cfg = resolve_chat(train_cfg, sources)
    mesh = make_mesh()
    _check_phases(model_cfg, train_cfg, sources, mesh.size)
    Path(options.out_dir).mkdir(parents=True, exist_ok=True)
    state, inherited_offset, lineage = _starting_state(model_cfg, train_cfg, mesh, options)
    offset = inherited_offset if options.data_offset is None else options.data_offset
    run = _Run(model_cfg=model_cfg, train_cfg=train_cfg, options=options, mesh=mesh,
               sampler=training_data(model_cfg, train_cfg, sources, offset), data_offset=offset, lineage=lineage,
               train_steps=train_steps(model_cfg, train_cfg, mesh),
               eval_step=make_eval_step(model_cfg, train_cfg, mesh), clock=clock, started=started)
    start_step = int(state["step"])
    print(f"session: {model_cfg.name} on {mesh.size} devices, starting at step {start_step}, data offset {offset}",
          flush=True)
    state, reason = _train(run, state, start_step)
    end_step = int(state["step"])
    saved = reason not in UNHEALTHY
    if saved:
        trained = train_cfg.chat is None or end_step > start_step  # a chat session that trained nothing adds no eval
        if end_step % train_cfg.eval_every and trained and _evaluate(run, state["params"], end_step):
            reason = reason if reason == "finished" else "overfit"  # the session's last evaluation found it
        save_checkpoint(checkpoint_dir(options.out_dir, end_step), state, config_hash(model_cfg, train_cfg), offset,
                        lineage, chat_data=[name for name, _ in train_cfg.chat.data] if train_cfg.chat else ())
        export_params(Path(options.out_dir) / EXPORT_DIR, state["params"])
        _write_samples(run)
    result = SessionResult(start_step, end_step, reason, saved, clock() - started)
    _write_session(run, result, started_at)
    print(f"session: stopped at step {end_step} ({reason}); saved={saved}", flush=True)
    return result


def _check_fresh_output(out: Path) -> None:
    """Refuse a folder holding an earlier session's results now, not when saving after hours of training."""
    used = [name for name in ("ckpt", EXPORT_DIR, BEST_DIR) if (out / name).exists()]
    if used:
        raise FileExistsError(f"{out} already holds {used} from an earlier session; use an empty --out folder")


def _check_phases(model_cfg: ModelConfig, train_cfg: TrainConfig, sources: Mapping, n_devices: int) -> None:
    """Every phase must fit the devices and have its data now, not when training reaches it hours later."""
    data = training_data(model_cfg, train_cfg, sources, 0)
    for phase in train_cfg.phases:
        compute_layout(train_cfg, phase, n_devices)  # also checks the drawing layout (micro_layout)
        data.check_phase(phase)


def _starting_state(model_cfg: ModelConfig, train_cfg: TrainConfig, mesh: Mesh,
                    options: SessionOptions) -> tuple[dict, int, dict | None]:
    """The state to train from, its data offset (0 for a fresh start), and the --init-from lineage, if any."""
    wanted = config_hash(model_cfg, train_cfg)
    own = None if options.resume_from is None else find_latest_checkpoint(options.resume_from, wanted)
    if own is not None:
        _copy_history(own.parent.parent, Path(options.out_dir))
        print(f"session: resuming from {own}", flush=True)
        meta = read_meta(own)
        state = restore_checkpoint(own, abstract_state(model_cfg, train_cfg, mesh), wanted)
        return state, meta["data_offset"], meta.get("init_from")
    if options.init_from is not None:
        return _init_from(model_cfg, train_cfg, mesh, options)
    if options.resume_from is not None:
        other = find_latest_checkpoint(options.resume_from)
        if other is not None:
            raise ValueError(f"the checkpoints under {options.resume_from} (newest: {other}) belong to a "
                             f"different training config, not {wanted}; check which job outputs are attached")
        raise FileNotFoundError(f"no finished checkpoint under {options.resume_from}; "
                                "to start from scratch, run without --resume-from")
    return init_state(model_cfg, train_cfg, mesh), 0, None


def _init_from(model_cfg: ModelConfig, train_cfg: TrainConfig, mesh: Mesh,
               options: SessionOptions) -> tuple[dict, int, dict]:
    """Start this new run from another run's newest checkpoint, whatever its config (that is the point)."""
    source = find_latest_checkpoint(options.init_from)
    if source is None:
        raise FileNotFoundError(f"no finished checkpoint under {options.init_from} to start from (--init-from)")
    meta = read_meta(source)
    lineage = {"path": str(source), "config_hash": meta["config_hash"], "step": meta["step"],
               "mode": options.init_mode}
    print(f"session: starting from {source} (step {meta['step']}, config {meta['config_hash']}, "
          f"{options.init_mode} mode)", flush=True)
    restored = restore_any(source, abstract_state(model_cfg, train_cfg, mesh))
    if options.init_mode == "full":  # the same lineage goes on: keep its history and its data stream
        _copy_history(source.parent.parent, Path(options.out_dir))
        return restored, meta["data_offset"], lineage
    return state_from_params(model_cfg, train_cfg, mesh, restored["params"]), 0, lineage


def _copy_history(previous: Path, out: Path) -> None:
    """Carry the metrics (and a chat run's best parameters) forward, so each session's output is complete."""
    if (previous / BEST_DIR).is_dir() and not (out / BEST_DIR).exists():
        shutil.copytree(previous / BEST_DIR, out / BEST_DIR)
    for name in ("metrics.jsonl", BEST_FILE):
        if (previous / name).is_file() and not (out / name).exists():
            shutil.copyfile(previous / name, out / name)


def _limit(run: _Run, step: int, start_step: int) -> str | None:
    if step >= run.train_cfg.total_steps:
        return "finished"
    if run.options.max_steps is not None and step - start_step >= run.options.max_steps:
        return "max_steps"
    if run.clock() - run.started >= run.train_cfg.time_budget_seconds:
        return "time_budget"
    return None


def _train(run: _Run, state: dict, start_step: int) -> tuple[dict, str]:
    if run.train_cfg.chat is not None and rising_evals(_val_scores(run.metrics_path)) >= OVERFIT_RISES:
        return state, "overfit"  # an earlier session already ended this run; more training would memorize
    cfg = run.train_cfg
    ahead = ReadAhead(lambda s: train_batch(run.sampler, cfg, s, run.mesh.size), cfg.total_steps, cfg.read_ahead)
    try:
        return _steps(run, state, start_step, ahead)
    finally:  # training is the only reader of the token files; evaluation reads its own fixed windows
        ahead.close()
        run.sampler.close()


def _steps(run: _Run, state: dict, start_step: int, ahead: ReadAhead) -> tuple[dict, str]:
    cfg, step, recent = run.train_cfg, start_step, ()
    window_start, window_tokens = run.clock(), 0
    while (reason := _limit(run, step, start_step)) is None:
        phase = phase_at(cfg, step)
        state, metrics = run.train_steps[phase.name](state, ahead.get(step))
        step += 1
        loss, grad_norm = float(metrics["loss"]), float(metrics["grad_norm"])
        problem = check_health(loss, grad_norm, recent, cfg.spike_factor)
        if problem is not None:
            _append(run.metrics_path, {"kind": "stop", "step": step, "reason": problem, "loss": loss,
                                       "grad_norm": grad_norm})
            return state, problem
        recent = (*recent, loss)[-HISTORY:]
        window_tokens += phase.batch_seqs * phase.seq_len
        if step % cfg.log_every == 0:
            tokens_per_s = window_tokens / max(run.clock() - window_start, 1e-9)
            _append(run.metrics_path, {
                "kind": "train", "step": step, "phase": phase.name, "loss": loss, "z_loss": float(metrics["z_loss"]),
                "lr": float(metrics["lr"]), "grad_norm": grad_norm, "tokens_per_s": round(tokens_per_s),
                "mfu": round(mfu(run.model_cfg, cfg, phase.seq_len, tokens_per_s, run.mesh.size), 4),
                "data_wait_s": round(ahead.take_wait_seconds(), 3),  # same window as tokens_per_s
                "elapsed_s": round(run.clock() - run.started, 1)})
            print(f"step {step} loss {loss:.4f} lr {float(metrics['lr']):.2e} {tokens_per_s:,.0f} tok/s", flush=True)
            window_start, window_tokens = run.clock(), 0
        if step % cfg.eval_every == 0:
            if _evaluate(run, state["params"], step):
                return state, "overfit"
            window_start, window_tokens = run.clock(), 0
            ahead.take_wait_seconds()
    return state, reason


def _evaluate(run: _Run, params: dict, step: int) -> bool:
    """Validation losses and samples; a chat run also keeps its best parameters. True: stop, it is overfitting."""
    phase = phase_at(run.train_cfg, max(step - 1, 0))
    _, rows = micro_layout(run.train_cfg, phase, run.mesh.size)
    batches = run.sampler.val_batches(phase.seq_len, run.train_cfg.val_windows)
    losses = batch_losses(run.eval_step, params, batches, rows)
    _append(run.metrics_path, {"kind": "val", "step": step, **losses})
    print(f"step {step} validation: {losses['groups']}", flush=True)
    _log_samples(run, params, step)
    if run.train_cfg.chat is None or not losses["sources"]:
        return False
    _keep_best(run, params, step, val_score(losses))
    return rising_evals(_val_scores(run.metrics_path)) >= OVERFIT_RISES


def _log_samples(run: _Run, params: dict, step: int) -> None:
    tokenizer = run.options.tokenizer
    if tokenizer is None:
        return
    if run.train_cfg.chat is None:
        prompts, ids, max_new, stop = SAMPLE_PROMPTS, encode_plain(tokenizer, SAMPLE_PROMPTS), SAMPLE_TOKENS, None
    else:
        prompts = CHAT_SAMPLE_PROMPTS
        ids = [chat_prompt(tokenizer, [{"role": "user", "content": p}]) for p in prompts]
        max_new, stop = CHAT_SAMPLE_TOKENS, IM_END_ID
    outputs = generate(params, run.model_cfg, ids, max_new, stop_id=stop)
    samples = {prompt: decode(tokenizer, out) for prompt, out in zip(prompts, outputs)}
    _append(run.metrics_path, {"kind": "sample", "step": step, "samples": samples})


def val_score(losses: Mapping) -> float:
    """One validation number: the mean over datasets (autopilot reads last_val the same way)."""
    return fmean(losses["sources"].values())


def rising_evals(scores: Sequence[float]) -> int:
    """How many evaluations in a row, counting back from the newest, scored worse than the one before."""
    count = 0
    for i in range(len(scores) - 1, 0, -1):
        if scores[i] <= scores[i - 1]:
            break
        count += 1
    return count


def _read_records(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _val_scores(metrics_path: Path) -> list[float]:
    return [val_score(r) for r in _read_records(metrics_path) if r["kind"] == "val" and r.get("sources")]


def _read_best(out: Path) -> dict | None:
    path = Path(out) / BEST_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _keep_best(run: _Run, params: dict, step: int, score: float) -> None:
    """Export the parameters as nova-chat-best when this is the run's lowest validation loss so far."""
    out = Path(run.options.out_dir)
    best = _read_best(out)
    if best is not None and score >= best["val_loss"]:
        return
    if (out / BEST_DIR).exists():
        shutil.rmtree(out / BEST_DIR)
    export_params(out / BEST_DIR, params)
    (out / BEST_FILE).write_text(json.dumps({"step": step, "val_loss": score}), encoding="utf-8")  # after the export
    _append(run.metrics_path, {"kind": "best", "step": step, "val_loss": score})
    print(f"step {step}: lowest validation loss so far ({score:.4f}); saved {BEST_DIR}", flush=True)


def _write_samples(run: _Run) -> None:
    """A chat run's latest sample chats as samples.md, for autopilot's email."""
    if run.train_cfg.chat is None:
        return
    samples = [r for r in _read_records(run.metrics_path) if r["kind"] == "sample"]
    if samples:
        text = samples_markdown(samples[-1]["step"], samples[-1]["samples"])
        (Path(run.options.out_dir) / SAMPLES_FILE).write_text(text, encoding="utf-8")


def _write_session(run: _Run, result: SessionResult, started_at: str) -> None:
    record = {
        "start_step": result.start_step, "end_step": result.end_step, "stop_reason": result.stop_reason,
        "saved": result.saved, "hours": round(result.seconds / 3600, 3),
        "config_hash": config_hash(run.model_cfg, run.train_cfg), "data_offset": run.data_offset,
        "init_from": run.lineage,
        "model": run.model_cfg.name,
        "devices": run.mesh.size, "started_at": started_at, "finished_at": _now(),
        **({"best": _read_best(Path(run.options.out_dir))} if run.train_cfg.chat is not None else {}),
    }
    (Path(run.options.out_dir) / "session.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def _append(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
