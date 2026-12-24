from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from autopilot.config import load_settings
from autopilot.observe import CheckReport, GenSession
from autopilot.rules_qwen import decide_check, decide_final, decide_write, next_check, next_final
from autopilot.state import LoopState, Pending

CFG = load_settings(Path(__file__).resolve().parents[2] / "autopilot.toml").qwen
FIRST = LoopState(stage="waiting", job="llm-distill-gen-a", folder="llm-distill-gen-a-start", version=9)
NORMAL = {"chat": (60, 60), "code:python": (180, 440)}


def report(now=14, total=14, raw=14, rows=None, chars=(650, 350), stopped="complete") -> CheckReport:
    return CheckReport(now, total, raw, stopped, 0.5, rows if rows is not None else NORMAL, {},
                       {"code": chars[0], "chat": chars[1]})


def test_a_writing_session_hands_over_to_its_partner():
    d = decide_write(FIRST, "complete", GenSession(14, 14, "time_budget", 8.3), CFG)
    assert (d.loop.stage, d.loop.pending, d.loop.last) == ("ready", Pending("llm-distill-gen-b"), {"shards_present": 14})


def test_writing_retries_the_first_session_folder_once_then_pauses():
    first = decide_write(FIRST, "error", None, CFG)
    assert first.loop.pending == Pending("llm-distill-gen-a-start")
    second = decide_write(replace(first.loop, stage="waiting"), "error", None, CFG)
    assert second.loop.stage == "paused" and second.notices[0].level == "alert"


def test_a_session_that_wrote_nothing_pauses_and_the_last_shard_finishes():
    assert decide_write(FIRST, "complete", GenSession(14, 0, "time_budget", 8.3), CFG).loop.stage == "paused"
    done = decide_write(FIRST, "complete", GenSession(337, 5, "complete", 3.0), CFG)
    assert done.loop.stage == "finished"


def test_a_probe_waits_for_its_check_and_a_normal_check_releases_it():
    held = decide_write(replace(FIRST, variant="probe"), "complete", GenSession(15, 1, "time_budget", 0.8), CFG).loop
    assert held.stage == "hold" and held.resume == Pending("llm-distill-gen-b")
    early = decide_check(LoopState(stage="waiting", job="llm-distill-verify-a"), "complete", report(total=14, raw=15),
                         held, CFG)
    assert early.write.stage == "hold"  # the probe's shard was not in this check yet
    late = decide_check(LoopState(stage="waiting", job="llm-distill-verify-b"), "complete", report(total=15, raw=15),
                        held, CFG)
    assert (late.write.stage, late.write.pending) == ("ready", Pending("llm-distill-gen-b"))


def test_bad_answers_pause_writing_after_the_running_session():
    running = replace(FIRST, stage="waiting")
    bad = decide_check(LoopState(stage="waiting", job="llm-distill-verify-a"), "complete",
                       report(rows={"chat": (40, 60), "code:python": (20, 440)}), running, CFG)
    assert bad.check.notices[0].level == "alert" and bad.write.stop_after
    after = decide_write(bad.write, "complete", GenSession(28, 14, "time_budget", 8.3), CFG)
    assert after.loop.stage == "paused" and after.loop.resume == Pending("llm-distill-gen-b")


def test_one_broken_language_alerts_once_and_writing_continues():
    rows = {**NORMAL, "code:swift": (0, 30)}
    check = LoopState(stage="waiting", job="llm-distill-verify-a")
    first = decide_check(check, "complete", report(rows=rows), FIRST, CFG)
    assert "swift" in first.check.notices[0].title and first.write == FIRST
    again = decide_check(replace(first.check.loop, stage="waiting"), "complete", report(rows=rows), FIRST, CFG)
    assert not again.check.notices


def test_a_check_with_nothing_new_raises_no_alert():
    quiet = decide_check(LoopState(stage="waiting", job="llm-distill-verify-a"), "complete",
                         report(now=0, rows={}, chars=(0, 0)), FIRST, CFG)
    assert not quiet.check.notices and quiet.check.loop.stage == "idle"


def test_checks_start_fresh_then_alternate_and_only_when_shards_wait():
    idle = LoopState()
    assert next_check(idle, 0).loop == idle
    assert next_check(idle, 14).loop.pending == Pending("llm-distill-verify-a-start")
    after = LoopState(stage="idle", job="llm-distill-verify-a", last={"checked_total": 14})
    assert next_check(after, 14).loop == after
    assert next_check(after, 28).loop.pending == Pending("llm-distill-verify-b")


def test_the_final_data_job_starts_when_everything_is_written_and_checked_and_asks_for_review():
    write = LoopState(stage="finished", last={"shards_present": 337})
    check = LoopState(stage="idle", job="llm-distill-verify-b", last={"checked_total": 337})
    assert next_final(LoopState(), write, check).loop.pending == Pending("llm-sft-qwen")
    assert next_final(LoopState(), write, replace(check, last={"checked_total": 330})).loop == LoopState()
    done = decide_final(LoopState(stage="waiting", job="llm-sft-qwen"), "complete", "# 20 random")
    assert done.loop.stage == "finished" and done.notices[0].button == "qwen-approve-data"


def test_the_approval_email_says_when_not_to_approve_and_what_else_to_do():
    body = decide_final(LoopState(stage="waiting", job="llm-sft-qwen"), "complete", "# samples").notices[0].body
    assert "qwen-approve-data" in body and "3 or more" in body and "fine-tuning-without-qwen" in body
    assert "# samples" in body
