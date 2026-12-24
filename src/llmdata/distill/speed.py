"""The Qwen speed test: how fast the teacher writes the real mix of prompts with different GPU memory settings.

Each setting (GPU memory for answers being written, and how many answers at once) runs `llmdata distill-generate`
in a fresh process on the first prompts of the real run, into its own scratch folder: never into the run's shards.
A setting that runs out of memory then ends only its own process and frees the GPUs for the next one. The memory
settings are not part of the run's identity (raw/meta.json), so a faster one can be used without starting over.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

# (GiB of KV cache per GPU, answers at once). The first is today's setting; the others give it more room.
SETTINGS: tuple[tuple[float, int], ...] = ((3.0, 64), (3.0, 128), (4.0, 128), (4.5, 160))
SPEED_TEST_SECONDS = 80 * 60  # no setting starts later, so the job ends within about 1.5 hours
SETTING_TIMEOUT_SECONDS = 25 * 60  # one setting (start-up ~10 min + writing ~10 min) must never hold the GPUs longer
KILL_WAIT_SECONDS = 30
TAIL_LINES = 25
RESULTS_JSON = "speed-test.json"
RESULTS_MD = "speed-test.md"
GENERATE = (sys.executable, "-m", "llmdata.cli", "distill-generate")
OUT_OF_MEMORY = ("out of memory", "outofmemory")

Runner = Callable[[Sequence[str], float], dict]


def answer_characters(folder: Path) -> tuple[int, int]:
    """(records, characters the teacher wrote) in a setting's scratch folder: code answers and assistant turns."""
    records = characters = 0
    for path in sorted(Path(folder).glob("raw/raw-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            records += 1
            if record.get("kind") == "code":
                characters += len(record.get("output", ""))
            else:
                characters += sum(len(turn["content"]) for turn in record.get("conversation", [])
                                  if turn.get("role") == "assistant")
    return records, characters


def _stop(process: subprocess.Popen) -> str:
    """Stop a setting's process and everything it started (vLLM's GPU workers); give up waiting after a while."""
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (ProcessLookupError, PermissionError):
        pass
    try:
        out, _ = process.communicate(timeout=KILL_WAIT_SECONDS)
        return out or ""
    except subprocess.TimeoutExpired:
        return "(the process did not end after it was killed)"


def run_setting_process(args: Sequence[str], timeout_s: float, program: Sequence[str] = GENERATE) -> dict:
    """One setting in a fresh process: its result line, or why it failed (out of memory, timed out, other error)."""
    process = subprocess.Popen([*program, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", start_new_session=os.name == "posix")
    try:
        output, _ = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        tail = "\n".join(_stop(process).strip().splitlines()[-TAIL_LINES:])
        return {"status": "timed out", "tail": f"stopped after {timeout_s:.0f} s\n{tail}"}
    tail = "\n".join(output.strip().splitlines()[-TAIL_LINES:])
    if process.returncode != 0:
        status = "out of memory" if any(sign in output.lower() for sign in OUT_OF_MEMORY) else "error"
        return {"status": status, "tail": tail}
    lines = [line for line in output.splitlines() if line.startswith("{") and "shards_present" in line]
    if not lines:
        return {"status": "error", "tail": "no result line\n" + tail}
    return {"status": "ok", "result": json.loads(lines[-1])}


def run_speed_test(base_args: Sequence[str], out: Path, *, settings: Sequence[tuple[float, int]] = SETTINGS,
                   deadline_s: float = SPEED_TEST_SECONDS, timeout_s: float = SETTING_TIMEOUT_SECONDS,
                   run_setting: Runner = run_setting_process, clock: Callable[[], float] = time.monotonic) -> dict:
    """Every setting in turn (each in setting-N under ``out``); writes speed-test.json and speed-test.md."""
    started, records = clock(), []
    for number, (gib, seqs) in enumerate(settings, start=1):
        record: dict = {"setting": number, "kv_cache_gib": gib, "max_num_seqs": seqs}
        if clock() - started >= deadline_s:
            record["status"] = "not run (time)"
        else:
            print(f"[speed] setting {number}: {gib} GiB for answers, {seqs} at once", flush=True)
            folder = Path(out) / f"setting-{number}"
            record.update(run_setting([*base_args, "--out", str(folder), "--kv-cache-gib", str(gib),
                                       "--max-num-seqs", str(seqs)], timeout_s))
            if record["status"] == "ok":
                count, characters = answer_characters(folder)
                seconds = float(record["result"]["seconds"])
                record.update(records=count, characters=characters, seconds=seconds,
                              chars_per_s=round(characters / seconds, 1) if seconds > 0 else 0.0)
            print(f"[speed] setting {number}: {record['status']}"
                  + (f", {record['chars_per_s']} characters/s" if "chars_per_s" in record else ""), flush=True)
        records.append(record)
    results = {"settings": records, "choice": choose(records)}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / RESULTS_JSON).write_text(json.dumps(results, indent=2), encoding="utf-8")
    (Path(out) / RESULTS_MD).write_text(report_markdown(results), encoding="utf-8")
    return results


def choose(records: Sequence[dict]) -> dict | None:
    """The fastest setting that finished; with how much faster it is than today's (setting 1), when that ran."""
    finished = [r for r in records if r.get("status") == "ok" and r.get("chars_per_s")]
    if not finished:
        return None
    best = max(finished, key=lambda r: r["chars_per_s"])
    today = next((r for r in finished if r["setting"] == 1), None)
    return {"setting": best["setting"], "kv_cache_gib": best["kv_cache_gib"], "max_num_seqs": best["max_num_seqs"],
            "chars_per_s": best["chars_per_s"],
            "vs_today": round(best["chars_per_s"] / today["chars_per_s"], 3) if today else None}


def report_markdown(results: dict) -> str:
    lines = ["# Qwen speed test", "", "| Setting | GiB for answers | At once | Result | Records | Characters/s | Seconds |",
             "|---|---|---|---|---|---|---|"]
    for r in results["settings"]:
        lines.append(f"| {r['setting']} | {r['kv_cache_gib']} | {r['max_num_seqs']} | {r['status']} | "
                     f"{r.get('records', '')} | {r.get('chars_per_s', '')} | {r.get('seconds', '')} |")
    choice = results["choice"]
    lines += ["", "**Choice:** " + ("none finished: keep today's setting" if choice is None else
                                     f"setting {choice['setting']} ({choice['kv_cache_gib']} GiB, "
                                     f"{choice['max_num_seqs']} at once)"
                                     + (f", {choice['vs_today']:.2f}x today's speed" if choice["vs_today"] else ""))]
    failed = [r for r in results["settings"] if r["status"] not in ("ok", "not run (time)")]
    for r in failed:
        lines += ["", f"## Setting {r['setting']}: {r['status']}", "", "```", r.get("tail", ""), "```"]
    return "\n".join(lines) + "\n"
