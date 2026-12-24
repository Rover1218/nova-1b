"""The speed test: how fast training data is read, and how fast and how big the training step is per compute setting.

It runs once on the TPU (`nova speed-test`, Kaggle job nova-speed-test). The reading test runs in this process; every
compute combination runs in a fresh child process (`nova speed-combo`), because a TPU is held by one process at a time
and a combination that runs out of memory must not affect the next one. So this process never starts JAX itself.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import fmean

import jax
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from nova.config import ModelConfig, Phase, TrainConfig, compute_for, compute_layout, micro_layout
from nova.data import MixtureSampler, Source, discover_sources
from nova.reader import READ_THREADS
from nova.train import init_state, make_mesh, make_train_step, mfu, train_batch

SPEED_TEST_SECONDS = 35 * 60  # no combination starts later, so the job ends within about 45 minutes
COMBO_TIMEOUT_SECONDS = 8 * 60  # a stuck child must not hold the TPU (and the quota) for hours
READ_TEST_BATCHES = 20
READ_TEST_SECONDS = 90  # per reader and phase: the whole reading test stays within about 6 minutes
READ_TEST_SEED = 7
READ_DEVICES = 8  # chips of a TPU v5e-8: only checks the drawing layout, nothing runs on them here
TIMED_STEPS = 3
MEMORY_SHARE = 0.75
RESULTS_JSON = "speed-test.json"
RESULTS_MD = "speed-test.md"
ERROR_LINES = 20
COMBO_PROGRAM = (sys.executable, "-m", "nova.cli", "speed-combo")

Runner = Callable[[Sequence[str], float], dict]


def piece_sizes(cfg: TrainConfig) -> tuple[int, ...]:
    """The compute piece sizes to try: 1, 2, 4 and 8 drawn micro-batches (32,768 to 262,144 tokens in the full run)."""
    return tuple(cfg.micro_tokens * k for k in (1, 2, 4, 8))


def time_reading(cfg: TrainConfig, sources: Mapping[str, Source], vocab_size: int,
                 batches: int = READ_TEST_BATCHES, cap_s: float = READ_TEST_SECONDS,
                 clock: Callable[[], float] = time.perf_counter) -> list[dict]:
    """Seconds per step batch, per phase, with today's one-at-a-time reads and with parallel reads (NumPy only).

    The steps are random and never repeat, so neither reader is helped by windows the other already read. Each
    reader stops after ``batches`` batches or ``cap_s`` seconds of reading, so a slow disk cannot eat the time the
    compute combinations need.
    """
    rng, records = np.random.default_rng(READ_TEST_SEED), []
    for phase, end in zip(cfg.phases, [*(p.start_step for p in cfg.phases[1:]), cfg.total_steps]):
        count = min(2 * batches, end - phase.start_step)
        steps = phase.start_step + rng.choice(end - phase.start_step, size=count, replace=False)
        layout = micro_layout(cfg, phase, READ_DEVICES)
        halves = (("serial", 0, steps[:count // 2]), ("parallel", READ_THREADS, steps[count // 2:]))
        for reader, threads, part in halves:
            sampler = MixtureSampler(sources, cfg.seed, vocab_size, read_threads=threads)
            seconds = []
            for step in part:
                if sum(seconds) >= cap_s:
                    break
                started = clock()
                sampler.step_batch(phase, int(step), *layout)
                seconds.append(clock() - started)
            sampler.close()
            records.append({"phase": phase.name, "reader": reader, "batches": len(seconds),
                            "mean_s": round(fmean(seconds), 4), "max_s": round(max(seconds), 4)})
    return records


def _phase(cfg: TrainConfig, name: str) -> Phase:
    phase = next((p for p in cfg.phases if p.name == name), None)
    if phase is None:
        raise ValueError(f"unknown phase {name!r}; phases: {[p.name for p in cfg.phases]}")
    return phase


def time_compute(model_cfg: ModelConfig, train_cfg: TrainConfig, sources: Mapping[str, Source], phase_name: str,
                 timed_steps: int = TIMED_STEPS) -> dict:
    """Speed and memory of one compute setting: one fixed batch, a fresh state, a warm-up step, then timed steps.

    Run in a child process (`nova speed-combo`): it uses the accelerator.
    """
    phase = _phase(train_cfg, phase_name)
    mesh = make_mesh()
    pieces, rows = compute_layout(train_cfg, phase, mesh.size)
    setting = compute_for(train_cfg, phase)
    sampler = MixtureSampler(sources, train_cfg.seed, model_cfg.vocab_size)
    batch = jax.device_put(train_batch(sampler, train_cfg, phase.start_step, mesh.size),
                           NamedSharding(mesh, P(None, "data", None)))  # on the chips once: no reading is timed
    sampler.close()
    state = init_state(model_cfg, train_cfg, mesh)
    compiled = make_train_step(model_cfg, train_cfg, mesh, remat=setting.remat).lower(state, batch).compile()
    state, metrics = compiled(state, batch)
    float(metrics["loss"])
    started = time.perf_counter()
    for _ in range(timed_steps):
        state, metrics = compiled(state, batch)
        float(metrics["loss"])  # wait for each step, as a session does
    seconds = (time.perf_counter() - started) / timed_steps
    tokens_per_s = phase.batch_seqs * phase.seq_len / seconds
    stats = [d.memory_stats() or {} for d in jax.devices()]
    peaks = [s["peak_bytes_in_use"] for s in stats if "peak_bytes_in_use" in s]
    limits = [s["bytes_limit"] for s in stats if "bytes_limit" in s]
    return {"phase": phase.name, "piece_tokens": setting.piece_tokens or train_cfg.micro_tokens, "remat": setting.remat,
            "pieces": pieces, "rows": rows, "seconds_per_step": round(seconds, 4), "tokens_per_s": round(tokens_per_s),
            "mfu": round(mfu(model_cfg, train_cfg, phase.seq_len, tokens_per_s, mesh.size), 4),
            "compile_bytes": _compile_bytes(compiled), "peak_bytes": max(peaks, default=None),
            "limit_bytes": min(limits, default=None)}


def _compile_bytes(compiled) -> int | None:
    """XLA's planned memory for the step: arguments + outputs + temporaries (None when the backend does not say)."""
    analysis = compiled.memory_analysis()
    if analysis is None:
        return None
    return int(analysis.argument_size_in_bytes + analysis.output_size_in_bytes + analysis.temp_size_in_bytes)


def run_combo_process(args: Sequence[str], timeout_s: float, program: Sequence[str] = COMBO_PROGRAM) -> dict:
    """One combination in a fresh process: its JSON result, or the error (a timeout kills the child)."""
    try:
        done = subprocess.run([*program, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"status": "error", "error": f"timed out after {timeout_s:.0f} s"}
    tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-ERROR_LINES:])
    if done.returncode != 0:
        return {"status": "error", "error": tail}
    lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
    if not lines:
        return {"status": "error", "error": "the combination printed no result\n" + tail}
    return {"status": "ok", **json.loads(lines[-1])}


def run_speed_test(model_cfg: ModelConfig, train_cfg: TrainConfig, config_args: Sequence[str], data: Path, out: Path,
                   *, sizes: Sequence[int] | None = None, deadline_s: float = SPEED_TEST_SECONDS,
                   combo_timeout_s: float = COMBO_TIMEOUT_SECONDS, run_combo: Runner = run_combo_process,
                   clock: Callable[[], float] = time.monotonic) -> dict:
    """The whole test (spec D5); ``config_args`` (``--model`` ... ) go to every child unchanged. Writes
    speed-test.json and speed-test.md under ``out`` and returns their content."""
    started = clock()
    reading = time_reading(train_cfg, discover_sources(data), model_cfg.vocab_size)
    base = [*config_args, "--data", str(data)]
    main = train_cfg.phases[0].name
    anneal = train_cfg.phases[-1].name if len(train_cfg.phases) > 1 else None
    records: list[dict] = []

    def attempt(phase: str, size: int, remat: bool) -> str:
        if clock() - started >= deadline_s:
            result = {"status": "not run (time)"}
        else:
            setting = f"{phase}={size}" + ("" if remat else ":no-remat")
            result = run_combo([*base, "--phase", phase, "--compute", setting], combo_timeout_s)
        records.append({**result, "phase": phase, "piece_tokens": size, "remat": remat})
        return result["status"]

    for size in sizes or piece_sizes(train_cfg):
        status = attempt(main, size, True)
        if anneal is None:
            continue
        if status in ("ok", "not run (time)"):
            attempt(anneal, size, True)
        else:  # the long-context phase needs more memory than the main one at the same size
            records.append({"status": "skipped (main failed)", "phase": anneal, "piece_tokens": size, "remat": True})
    for size in sizes or piece_sizes(train_cfg):
        if attempt(main, size, False) == "error":
            break
    results = {"reading": reading, "compute": records, "choice": choose_settings(records)}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / RESULTS_JSON).write_text(json.dumps(results, indent=2), encoding="utf-8")
    (Path(out) / RESULTS_MD).write_text(report_markdown(results), encoding="utf-8")
    return results


def _fits(record: dict, share: float) -> bool:
    used = [v for v in (record.get("compile_bytes"), record.get("peak_bytes")) if v is not None]
    limit = record.get("limit_bytes")
    return limit is not None and bool(used) and max(used) <= share * limit


def choose_settings(records: Sequence[dict], share: float = MEMORY_SHARE) -> dict[str, dict | None]:
    """Per phase, the fastest combination that ran and used at most ``share`` of the chip's memory (spec D4).

    Memory is the larger of XLA's planned and the measured peak; None means keep today's setting.
    """
    choice: dict[str, dict | None] = {}
    for phase in dict.fromkeys(r["phase"] for r in records):
        fitting = [r for r in records if r["phase"] == phase and r["status"] == "ok" and _fits(r, share)]
        best = max(fitting, key=lambda r: r["tokens_per_s"], default=None)
        choice[phase] = None if best is None else {"piece_tokens": best["piece_tokens"], "remat": best["remat"],
                                                   "tokens_per_s": best["tokens_per_s"]}
    return choice


def _gb(value: int | None) -> str:
    return "" if value is None else f"{value / 2**30:.2f}"


def _status(record: dict) -> str:
    if record["status"] != "error":
        return record["status"]
    last = record.get("error", "").strip().splitlines()[-1:] or [""]
    return "error: " + last[0].removeprefix("error: ")[:80].replace("|", "/")


def report_markdown(results: dict) -> str:
    """The results as tables for a person: reading, then compute, then the choice per phase."""
    lines = ["# Nova speed test", "", "## Data reading (seconds per step batch)", "",
             "| Phase | Reader | Batches | Mean s | Max s |", "|---|---|---|---|---|"]
    lines += [f"| {r['phase']} | {r['reader']} | {r['batches']} | {r['mean_s']} | {r['max_s']} |"
              for r in results["reading"]]
    lines += ["", f"## Compute (one fixed batch, {TIMED_STEPS} timed steps)", "",
              "| Phase | Piece tokens | Recompute | Result | Tokens/s | MFU | s/step | Planned GB | Peak GB "
              "| Limit GB |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results["compute"]:
        lines.append(f"| {r['phase']} | {r['piece_tokens']:,} | {'on' if r['remat'] else 'off'} | {_status(r)} | "
                     f"{r.get('tokens_per_s', '')} | {r.get('mfu', '')} | {r.get('seconds_per_step', '')} | "
                     f"{_gb(r.get('compile_bytes'))} | {_gb(r.get('peak_bytes'))} | {_gb(r.get('limit_bytes'))} |")
    lines += ["", f"## Choice (fastest within {MEMORY_SHARE:.0%} of the chip's memory)", ""]
    for phase, best in results["choice"].items():
        lines.append(f"- {phase}: keep today's setting" if best is None else
                     f"- {phase}: pieces of {best['piece_tokens']:,} tokens, recompute "
                     f"{'on' if best['remat'] else 'off'} ({best['tokens_per_s']:,} tokens/s)")
    return "\n".join(lines) + "\n"
