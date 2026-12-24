from __future__ import annotations

import json
import sys
import time

import jax
import pytest

from nova.config import DEBUG_TRAIN, NOVA_TINY
from nova.data import discover_sources
from nova.speed import choose_settings, run_combo_process, run_speed_test, time_reading

TINY_ARGS = ["--model", "nova-tiny", "--preset", "debug"]  # debug pieces: 2,048 / 4,096 / 8,192 / 16,384 tokens
SIZES = (2_048, 4_096, 8_192, 16_384)
GB = 2**30


def _combo(args):
    """(phase, piece tokens, recompute) of a child's command line."""
    phase = args[args.index("--phase") + 1]
    setting = args[args.index("--compute") + 1]
    size = setting.partition("=")[2].partition(":")[0]
    return phase, int(size), not setting.endswith(":no-remat")


def _runner(fails=(), calls=None):
    def run(args, timeout_s):
        combo = _combo(args)
        if calls is not None:
            calls.append(combo)
        if combo in fails:
            return {"status": "error", "error": "RESOURCE_EXHAUSTED: out of memory"}
        return {"status": "ok", "tokens_per_s": 1.0}
    return run


def _speed_test(corpus, out, **kwargs):
    return run_speed_test(NOVA_TINY, DEBUG_TRAIN, TINY_ARGS, corpus, out, **kwargs)


def _status(results, combo):
    return next(r["status"] for r in results["compute"] if (r["phase"], r["piece_tokens"], r["remat"]) == combo)


def test_the_speed_test_runs_combinations_in_the_planned_order(corpus, tmp_path):
    calls = []
    _speed_test(corpus, tmp_path, run_combo=_runner(calls=calls))
    assert calls == [*((p, s, True) for s in SIZES for p in ("main", "anneal-long")),
                     *(("main", s, False) for s in SIZES)]
    assert (tmp_path / "speed-test.json").is_file() and (tmp_path / "speed-test.md").is_file()


def test_an_anneal_run_is_skipped_when_the_main_run_of_its_size_failed(corpus, tmp_path):
    calls = []
    results = _speed_test(corpus, tmp_path, run_combo=_runner(fails={("main", 4_096, True)}, calls=calls))
    assert _status(results, ("anneal-long", 4_096, True)) == "skipped (main failed)"
    assert ("anneal-long", 4_096, True) not in calls and ("main", 8_192, True) in calls


def test_recompute_off_stops_at_its_first_failure(corpus, tmp_path):
    calls = []
    _speed_test(corpus, tmp_path, run_combo=_runner(fails={("main", 4_096, False)}, calls=calls))
    assert [c for c in calls if not c[2]] == [("main", 2_048, False), ("main", 4_096, False)]


def test_no_combination_starts_after_the_time_guard(corpus, tmp_path):
    now = [0.0]

    def ten_minutes_each(args, timeout_s):
        now[0] += 600
        return {"status": "ok", "tokens_per_s": 1.0}

    results = _speed_test(corpus, tmp_path, run_combo=ten_minutes_each, deadline_s=25 * 60, clock=lambda: now[0])
    assert [r["status"] for r in results["compute"]] == ["ok"] * 3 + ["not run (time)"] * 9
    assert len(results["reading"]) == 4


def test_the_speed_test_never_initialises_an_accelerator_itself(corpus, tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the speed test's own process touched a JAX backend")

    monkeypatch.setattr(jax, "devices", refuse)
    monkeypatch.setattr(jax, "local_devices", refuse)
    results = _speed_test(corpus, tmp_path, run_combo=_runner())
    assert len(results["compute"]) == 12


def _record(phase, size, tokens_per_s, compile_gb=None, peak_gb=None, limit_gb=16, status="ok"):
    def gb(value):
        return None if value is None else int(value * GB)
    return {"phase": phase, "piece_tokens": size, "remat": True, "status": status, "tokens_per_s": tokens_per_s,
            "compile_bytes": gb(compile_gb), "peak_bytes": gb(peak_gb), "limit_bytes": gb(limit_gb)}


def test_choose_settings_picks_the_fastest_combination_within_75_percent_of_memory():
    records = [
        _record("main", 32_768, 60_000, compile_gb=4, peak_gb=3),
        _record("main", 65_536, 70_000, compile_gb=6, peak_gb=11.9),
        _record("main", 131_072, 80_000, compile_gb=13),  # over 12 GB, 75% of 16
        _record("main", 262_144, 90_000, compile_gb=2, limit_gb=None),  # the chip's limit is unknown
        {"phase": "anneal-long", "piece_tokens": 32_768, "remat": True, "status": "error", "error": "OOM"},
    ]
    assert choose_settings(records) == {"main": {"piece_tokens": 65_536, "remat": True, "tokens_per_s": 70_000},
                                        "anneal-long": None}


def test_the_reading_test_stops_each_reader_at_its_time_cap(corpus):
    now = [0.0]

    def ten_seconds_per_look():
        now[0] += 10.0
        return now[0]

    records = time_reading(DEBUG_TRAIN, discover_sources(corpus), NOVA_TINY.vocab_size, cap_s=25,
                           clock=ten_seconds_per_look)
    assert [r["batches"] for r in records] == [3, 3, 3, 3]  # 10 s per batch: the third one passes the 25 s cap


def test_a_combination_that_hangs_is_stopped_and_recorded():
    started = time.perf_counter()
    record = run_combo_process([], 1.0, program=(sys.executable, "-c", "import time; time.sleep(30)"))
    assert record["status"] == "error" and "timed out" in record["error"]
    assert time.perf_counter() - started < 10


def test_the_speed_test_end_to_end_with_the_tiny_model(corpus, tmp_path):
    results = _speed_test(corpus, tmp_path, sizes=(2_048, 8_192))
    for combo in (("main", 2_048, True), ("anneal-long", 2_048, True), ("main", 2_048, False)):
        assert _status(results, combo) == "ok"
    assert all(r["tokens_per_s"] > 0 for r in results["compute"] if r["status"] == "ok")
    assert _status(results, ("main", 8_192, True)) == "error"  # 64 sequences cannot divide the batch of 32
    assert _status(results, ("anneal-long", 8_192, True)) == "skipped (main failed)"
    assert _status(results, ("main", 8_192, False)) == "error"
    assert len(results["reading"]) == 4
    assert json.loads((tmp_path / "speed-test.json").read_text(encoding="utf-8")) == results
    assert "anneal-long" in (tmp_path / "speed-test.md").read_text(encoding="utf-8")
