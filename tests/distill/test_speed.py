from __future__ import annotations

import json
import sys
import time

import pytest

from llmdata.cli import _parser
from llmdata.distill.commands import engine_options, run_meta
from llmdata.distill.generate import MAX_NUM_SEQS
from llmdata.distill.speed import (SETTINGS, answer_characters, choose, run_setting_process, run_speed_test)

BASE = ["--teacher", "Qwen/Qwen3.5-9B", "--revision", "abc"]


def _generate_args(*extra):
    return _parser().parse_args(["distill-generate", "--code-chunks", "c", "--tokenizer", "t", "--out", "o",
                                 *BASE, "--text-only", *extra])


def test_memory_settings_are_not_part_of_the_run_identity():
    plain, tuned = _generate_args(), _generate_args("--kv-cache-gib", "4", "--max-num-seqs", "128")
    assert run_meta(plain, 500) == run_meta(tuned, 500)  # so shards written with today's settings stay valid
    assert engine_options(tuned) == {"kv_cache_bytes": 4 * 1024**3, "max_num_seqs": 128}
    assert engine_options(plain) == {"kv_cache_bytes": None, "max_num_seqs": MAX_NUM_SEQS}


def _write_shard(folder, outputs=("abcd",), turns=(("hi", "hello there"),)):
    raw = folder / "raw"
    raw.mkdir(parents=True)
    lines = [{"kind": "code", "output": text} for text in outputs]
    lines += [{"kind": "chat", "conversation": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
              for q, a in turns]
    (raw / "raw-00000.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def test_answer_characters_count_only_the_teachers_answers(tmp_path):
    _write_shard(tmp_path, outputs=("abcd", "xy"), turns=(("a question", "an answer"),))
    assert answer_characters(tmp_path) == (3, 4 + 2 + len("an answer"))


def _fake(outcomes, calls):
    """A setting runner: outcomes maps a setting number to (status, seconds); 'ok' writes a 100-character shard."""
    def run(args, timeout_s):
        out = args[args.index("--out") + 1]
        number = int(out.rsplit("-", 1)[1])
        calls.append((number, args[args.index("--kv-cache-gib") + 1], args[args.index("--max-num-seqs") + 1]))
        status, seconds = outcomes.get(number, ("ok", 10.0))
        if status != "ok":
            return {"status": status, "tail": "RuntimeError: CUDA out of memory"}
        from pathlib import Path
        _write_shard(Path(out), outputs=("x" * 100,), turns=())
        return {"status": "ok", "result": {"generated": 1, "seconds": seconds}}
    return run


def test_the_speed_test_tries_every_setting_in_order_each_in_its_own_folder(tmp_path):
    calls = []
    results = run_speed_test(BASE, tmp_path, run_setting=_fake({}, calls))
    assert calls == [(i + 1, str(gib), str(seqs)) for i, (gib, seqs) in enumerate(SETTINGS)]
    assert (tmp_path / "speed-test.json").is_file() and (tmp_path / "speed-test.md").is_file()
    assert json.loads((tmp_path / "speed-test.json").read_text(encoding="utf-8")) == results


def test_the_fastest_setting_that_did_not_run_out_of_memory_is_chosen(tmp_path):
    outcomes = {1: ("ok", 20.0), 2: ("ok", 8.0), 3: ("out of memory", 0), 4: ("error", 0)}
    results = run_speed_test(BASE, tmp_path, run_setting=_fake(outcomes, []))
    assert [s["status"] for s in results["settings"]] == ["ok", "ok", "out of memory", "error"]
    assert results["choice"]["setting"] == 2 and results["choice"]["vs_today"] == pytest.approx(2.5)


def test_nothing_is_chosen_when_no_setting_ran():
    assert choose([{"setting": 1, "status": "out of memory"}]) is None


def test_no_setting_starts_after_the_time_guard(tmp_path):
    now = [0.0]

    def slow(args, timeout_s):
        now[0] += 30 * 60
        return _fake({}, [])(args, timeout_s)

    results = run_speed_test(BASE, tmp_path, run_setting=slow, deadline_s=50 * 60, clock=lambda: now[0])
    assert [s["status"] for s in results["settings"]] == ["ok", "ok", "not run (time)", "not run (time)"]


def test_a_setting_that_hangs_is_stopped_and_recorded():
    started = time.perf_counter()
    record = run_setting_process([], 1.0, program=(sys.executable, "-c", "import time; time.sleep(30)"))
    assert record["status"] == "timed out" and time.perf_counter() - started < 15


def test_running_out_of_gpu_memory_is_recognised_from_the_output():
    crash = "import sys; print('torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 192 MiB'); sys.exit(1)"
    record = run_setting_process([], 30.0, program=(sys.executable, "-c", crash))
    assert record["status"] == "out of memory" and "192 MiB" in record["tail"]


def test_a_finished_setting_hands_back_its_result_line():
    done = "print('loading...'); print('{\"generated\": 1, \"seconds\": 42.5, \"shards_present\": 1}')"
    record = run_setting_process([], 30.0, program=(sys.executable, "-c", done))
    assert record["status"] == "ok" and record["result"]["seconds"] == 42.5
