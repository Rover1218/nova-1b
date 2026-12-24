from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from autopilot.buttons import press
from autopilot.config import load_settings
from autopilot.engine import Context, step
from autopilot.notify import DryRunNotifier
from autopilot.quota import Charge
from autopilot.state import LoopState, Pending, State
from tests.autopilot.fakes import FakeKaggle, FakeNotifier, chat_output, check_output, gen_output, nova_output

SETTINGS = replace(load_settings(Path(__file__).resolve().parents[2] / "autopilot.toml"), dry_run=False)
NOW = datetime(2026, 10, 15, 22, 0, tzinfo=timezone.utc)
NOVA = LoopState(stage="waiting", job="nova-train-b", folder="nova-train-b-from-trial", version=1,
                 pushed_at="2026-10-15T13:14+00:00",
                 last={"end_step": 477, "mean_loss": 5.0, "last_val": 4.9, "data_offset": 0, "phase": "main"})
WRITE = LoopState(stage="waiting", job="llm-distill-gen-a", folder="llm-distill-gen-a-start", version=9)


def run(state, kaggle, tmp_path, settings=SETTINGS, notifier=None):
    notifier = notifier or FakeNotifier()
    saved = []
    ctx = Context(settings, kaggle, notifier, tmp_path / "jobs", NOW, save=saved.append)
    return step(state, ctx), notifier, saved


def test_running_jobs_are_left_alone(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses.update({"nova-train-b": "running", "llm-distill-gen-a": "queued"})
    after, notifier, _ = run(State(loops={"nova": NOVA, "qwen_write": WRITE}), kaggle, tmp_path)
    assert not kaggle.pushed and not notifier.notices and after.loop("nova") == NOVA


def test_finished_sessions_start_their_partners_and_a_check(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses.update({"nova-train-b": "complete", "llm-distill-gen-a": "complete"})
    kaggle.outputs["nova-train-b"] = nova_output(477, 3600, loss=4.6, val=4.5)
    kaggle.outputs["llm-distill-gen-a"] = gen_output(14, 14)
    after, _, _ = run(State(loops={"nova": NOVA, "qwen_write": WRITE}), kaggle, tmp_path)
    assert [slug for slug, _ in kaggle.pushed] == ["nova-train-a", "llm-distill-verify-a"]  # writing waits
    assert kaggle.pushed[1][1].name == "llm-distill-verify-a-start"
    assert after.loop("nova").stage == "waiting" and after.loop("nova").job == "nova-train-a"
    assert {c.accelerator for c in after.charges} == {"tpu", "gpu"}


def test_a_failed_push_keeps_the_push_that_already_happened(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses.update({"nova-train-b": "complete", "llm-distill-gen-a": "complete"})
    kaggle.outputs["nova-train-b"] = nova_output(477, 3600, loss=4.6, val=4.5)
    kaggle.outputs["llm-distill-gen-a"] = gen_output(14, 14)
    kaggle.fail_push.add("llm-distill-verify-a")
    after, _, saved = run(State(loops={"nova": NOVA, "qwen_write": WRITE}), kaggle, tmp_path)
    assert after.loop("nova").job == "nova-train-a" and after.loop("qwen_check").stage == "ready"
    assert after.kaggle_failures == 1
    assert any(s.loop("nova").job == "nova-train-a" for s in saved)  # saved before the failing push


def test_the_kaggle_warning_closes_itself_when_kaggle_answers_again(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses["nova-train-b"] = "complete"
    kaggle.outputs["nova-train-b"] = nova_output(477, 3600, loss=4.6, val=4.5)
    kaggle.fail_push.add("nova-train-a")
    notifier = FakeNotifier()
    after, _, _ = run(State(loops={"nova": NOVA}, kaggle_failures=2), kaggle, tmp_path, notifier=notifier)
    assert after.kaggle_failures == 3 and after.kaggle_issue is not None
    assert "Kaggle has not answered for 3 rounds" in [n.title for n in notifier.notices]

    kaggle.fail_push.clear()
    again, _, _ = run(after, kaggle, tmp_path, notifier=notifier)
    assert again.kaggle_failures == 0 and again.kaggle_issue is None
    assert [issue for issue, _ in notifier.closed] == [after.kaggle_issue]


def test_an_errored_job_without_output_is_still_retried(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses["nova-train-b"] = "error"
    kaggle.fail_download.add("nova-train-b")
    after, _, _ = run(State(loops={"nova": NOVA}), kaggle, tmp_path)
    assert kaggle.pushed and kaggle.pushed[0][1].name == "nova-train-b-from-trial"
    assert after.loop("nova").failures == 1


def test_dry_run_pushes_nothing_and_opens_no_issue(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses["nova-train-b"] = "error"
    notifier = FakeNotifier()
    after, _, _ = run(State(loops={"nova": NOVA}), kaggle, tmp_path, replace(SETTINGS, dry_run=True),
                      DryRunNotifier(notifier, write=lambda line: None))
    assert not kaggle.pushed and not notifier.notices and notifier.bodies
    assert "(dry run) would push nova-train-b-from-trial" in after.history[-1]["text"]


def test_a_session_waits_for_the_quota_reset(tmp_path):
    kaggle = FakeKaggle()
    ready = LoopState(stage="ready", job="nova-train-b", pending=Pending("nova-train-a"))
    used = (Charge("tpu", NOW - timedelta(hours=12), 11.0),)
    no_fill = replace(SETTINGS, quota=replace(SETTINGS.quota, fill_in=False))
    after, _, _ = run(State(loops={"nova": ready}, charges=used), kaggle, tmp_path, settings=no_fill)
    assert not kaggle.pushed and "TPU quota" in after.loop("nova").reason


def test_a_probe_is_pushed_after_a_deploy(tmp_path):
    kaggle = FakeKaggle()
    ready = LoopState(stage="ready", job="nova-train-b", pending=Pending("nova-train-a"), probe=True)
    after, _, _ = run(State(loops={"nova": ready}), kaggle, tmp_path)
    assert "'--time-budget-hours'" in (kaggle.pushed[0][1] / "run.py").read_text(encoding="utf-8")
    assert after.loop("nova").variant == "probe"


def test_a_session_pushed_before_a_deploy_does_not_count_as_the_probe_of_the_new_code(tmp_path):
    # nova-train-a v4, 2026-11-03: pushed with the old code, still running when deploy-pretraining asked for a probe
    kaggle = FakeKaggle()
    kaggle.statuses["nova-train-b"] = "complete"
    kaggle.outputs["nova-train-b"] = nova_output(477, 3600, loss=4.6, val=4.5)
    after, _, _ = run(State(loops={"nova": replace(NOVA, probe=True)}, code_commit="new"), kaggle, tmp_path)
    assert "'--time-budget-hours'" in (kaggle.pushed[0][1] / "run.py").read_text(encoding="utf-8")
    assert after.loop("nova").variant == "probe" and after.loop("nova").pushed_code == "new"


def test_a_probe_of_the_deployed_code_clears_the_mark(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses["nova-train-b"] = "complete"
    kaggle.outputs["nova-train-b"] = nova_output(477, 3600, loss=4.6, val=4.5)
    probe = replace(NOVA, probe=True, variant="probe", pushed_code="new")
    after, _, _ = run(State(loops={"nova": probe}, code_commit="new"), kaggle, tmp_path)
    assert after.loop("nova").variant == "normal" and not after.loop("nova").probe


def test_bad_checked_answers_alert_and_stop_writing_after_the_running_session(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses.update({"llm-distill-gen-b": "running", "llm-distill-verify-a": "complete"})
    kaggle.outputs["llm-distill-verify-a"] = check_output(14, 14, 14, rows={"chat": [10, 60],
                                                                            "code:python": [5, 440]})
    state = State(loops={"qwen_write": replace(WRITE, job="llm-distill-gen-b", folder="llm-distill-gen-b",
                                               last={"shards_present": 14}),
                         "qwen_check": LoopState(stage="waiting", job="llm-distill-verify-a")})
    after, notifier, _ = run(state, kaggle, tmp_path)
    assert notifier.notices[0].level == "alert" and after.loop("qwen_write").stop_after
    assert after.loop("qwen_check").alert_issue == 101


def test_hours_too_few_for_a_full_session_are_used_by_a_shorter_fill_in(tmp_path):
    kaggle = FakeKaggle()
    ready = LoopState(stage="ready", job="nova-train-b", pending=Pending("nova-train-a"))
    used = (Charge("tpu", NOW - timedelta(hours=16), 15.0),)  # 5 h left: 4 h after the 1 h margin
    after, _, _ = run(State(loops={"nova": ready}, charges=used), kaggle, tmp_path)
    budget = 20 - 15 - 1 - SETTINGS.nova.fill_overhead_hours
    assert f"'--time-budget-hours', '{budget}'" in (kaggle.pushed[0][1] / "run.py").read_text(encoding="utf-8")
    assert after.loop("nova").variant == "fill"


def test_a_weeks_last_two_hours_still_start_a_short_fill_in(tmp_path):
    # 2026-11-23: two full sessions left 3 h 23 m on Kaggle's meter (17.1 h in the book), worth ~700 steps
    kaggle = FakeKaggle()
    ready = LoopState(stage="ready", job="nova-train-b", pending=Pending("nova-train-a"))
    used = (Charge("tpu", NOW - timedelta(hours=18), 17.1),)  # 1.9 h after the 1 h margin
    after, _, _ = run(State(loops={"nova": ready}, charges=used), kaggle, tmp_path)
    budget = round(20 - 17.1 - 1 - SETTINGS.nova.fill_overhead_hours, 2)
    assert f"'--time-budget-hours', '{budget}'" in (kaggle.pushed[0][1] / "run.py").read_text(encoding="utf-8")
    assert after.loop("nova").variant == "fill"


def test_too_few_hours_even_for_a_fill_in_wait_for_the_reset(tmp_path):
    kaggle = FakeKaggle()
    ready = LoopState(stage="ready", job="nova-train-b", pending=Pending("nova-train-a"))
    used = (Charge("tpu", NOW - timedelta(hours=18), 17.5),)  # 1.5 h after the margin: below the minimum
    after, _, _ = run(State(loops={"nova": ready}, charges=used), kaggle, tmp_path)
    assert not kaggle.pushed and "TPU quota" in after.loop("nova").reason
    off = replace(SETTINGS, quota=replace(SETTINGS.quota, fill_in=False))
    used = (Charge("tpu", NOW - timedelta(hours=16), 15.0),)
    after, _, _ = run(State(loops={"nova": ready}, charges=used), kaggle, tmp_path, settings=off)
    assert not kaggle.pushed


def test_qwen_writing_also_fills_the_last_gpu_hours(tmp_path):
    kaggle = FakeKaggle()
    ready = LoopState(stage="ready", job="llm-distill-gen-a", pending=Pending("llm-distill-gen-b"))
    used = (Charge("gpu", NOW - timedelta(hours=26), 25.5),)
    run(State(loops={"qwen_write": ready}, charges=used), kaggle, tmp_path)
    hours = round(30 - 25.5 - 1 - SETTINGS.qwen.fill_overhead_hours, 2)
    assert f"'--hours', '{hours}'" in (kaggle.pushed[0][1] / "run.py").read_text(encoding="utf-8")


def test_the_next_writing_session_waits_for_the_check_of_the_last_one(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses["llm-distill-gen-a"] = "complete"
    kaggle.outputs["llm-distill-gen-a"] = gen_output(14, 14)
    first, _, _ = run(State(loops={"qwen_write": WRITE}), kaggle, tmp_path)
    assert [slug for slug, _ in kaggle.pushed] == ["llm-distill-verify-a"]  # the check, not more writing
    assert "check" in first.loop("qwen_write").reason
    kaggle.statuses["llm-distill-verify-a"] = "complete"
    kaggle.outputs["llm-distill-verify-a"] = check_output(14, 14, 14)
    run(first, kaggle, tmp_path)
    assert [slug for slug, _ in kaggle.pushed] == ["llm-distill-verify-a", "llm-distill-gen-b"]


def test_bad_answers_found_by_the_check_mean_no_more_writing(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses["llm-distill-gen-a"] = "complete"
    kaggle.outputs["llm-distill-gen-a"] = gen_output(14, 14)
    first, _, _ = run(State(loops={"qwen_write": WRITE}), kaggle, tmp_path)
    kaggle.statuses["llm-distill-verify-a"] = "complete"
    kaggle.outputs["llm-distill-verify-a"] = check_output(14, 14, 14, rows={"chat": [10, 60], "code:python": [5, 440]})
    second, _, _ = run(first, kaggle, tmp_path)
    assert [slug for slug, _ in kaggle.pushed] == ["llm-distill-verify-a"] and second.loop("qwen_write").stage == "paused"


def test_a_broken_checker_does_not_stop_the_writing(tmp_path):
    kaggle = FakeKaggle()
    ready = replace(WRITE, stage="ready", pending=Pending("llm-distill-gen-b"), last={"shards_present": 28})
    broken = LoopState(stage="paused", job="llm-distill-verify-b", reason="llm-distill-verify-b ended with error twice")
    run(State(loops={"qwen_write": ready, "qwen_check": broken}), kaggle, tmp_path)
    assert [slug for slug, _ in kaggle.pushed] == ["llm-distill-gen-b"]


FINISHED = LoopState(stage="finished", job="nova-train-a", folder="nova-train-a", last={"end_step": 65_000})


def test_after_pretraining_fine_tuning_waits_for_the_qwen_data_and_says_so(tmp_path):
    kaggle = FakeKaggle()
    after, notifier, _ = run(State(loops={"nova": FINISHED}), kaggle, tmp_path)
    assert after.loop("chat").stage == "hold" and not kaggle.pushed
    assert [n.title for n in notifier.notices] == ["Pretraining finished: fine-tuning waits for the Qwen data"]


def test_approved_data_starts_fine_tuning_from_the_final_pretraining_job(tmp_path):
    kaggle = FakeKaggle()
    state = State(loops={"nova": FINISHED, "qwen_final": LoopState(stage="finished", job="llm-sft-qwen")},
                  approved_qwen=True)
    after, _, _ = run(state, kaggle, tmp_path)
    [(slug, folder)] = kaggle.pushed
    meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert (slug, folder.name) == ("nova-chat-a", "nova-chat-a-start")
    assert meta["kernel_sources"][-1] == "your-kaggle-name/nova-train-a" and after.loop("chat").stage == "waiting"


def test_fine_tuning_sessions_hand_over_and_the_last_one_sends_the_chat_model(tmp_path):
    kaggle = FakeKaggle()
    chat = LoopState(stage="waiting", job="nova-chat-a", folder="nova-chat-a-start", version=1,
                     pushed_at="2026-10-15T13:00+00:00")
    kaggle.statuses["nova-chat-a"] = "complete"
    kaggle.outputs["nova-chat-a"] = chat_output(0, 3_400)
    after, _, _ = run(State(loops={"nova": FINISHED, "chat": chat}), kaggle, tmp_path)
    assert [slug for slug, _ in kaggle.pushed] == ["nova-chat-b"] and any(c.accelerator == "tpu" for c in after.charges)
    kaggle.statuses["nova-chat-b"] = "complete"
    kaggle.outputs["nova-chat-b"] = chat_output(3_400, 6_900, reason="overfit", vals=((500, 2.0), (3_500, 1.7)))
    done, notifier, _ = run(after, kaggle, tmp_path)
    assert done.loop("chat").stage == "finished" and [slug for slug, _ in kaggle.pushed] == ["nova-chat-b"]
    assert notifier.notices[-1].title == "Nova chat model ready" and "step 3,500" in notifier.notices[-1].body


def test_a_fine_tuning_session_pushed_before_a_deploy_does_not_count_as_its_probe(tmp_path):
    kaggle = FakeKaggle()
    chat = LoopState(stage="waiting", job="nova-chat-a", folder="nova-chat-a-start", version=1,
                     pushed_at="2026-10-15T13:00+00:00", probe=True, pushed_code="old")
    kaggle.statuses["nova-chat-a"] = "complete"
    kaggle.outputs["nova-chat-a"] = chat_output(0, 3_400)
    after, _, _ = run(State(loops={"nova": FINISHED, "chat": chat}, code_commit="new"), kaggle, tmp_path)
    assert [slug for slug, _ in kaggle.pushed] == ["nova-chat-b"] and after.loop("chat").variant == "probe"


def test_finish_early_asked_during_a_session_applies_when_it_ends_and_its_sessions_pass_their_checks(tmp_path):
    kaggle = FakeKaggle()
    kaggle.statuses["nova-train-b"] = "complete"
    kaggle.outputs["nova-train-b"] = nova_output(477, 3600, loss=4.6, val=4.5)
    after, _, _ = run(State(loops={"nova": replace(NOVA, stop_after="finish-early")}), kaggle, tmp_path)
    plan = after.nova_finish
    assert plan["from_step"] == 3600 and after.loop("nova").stop_after is None  # the old session was accepted
    [(slug, folder)] = kaggle.pushed
    script = (folder / "run.py").read_text(encoding="utf-8")
    assert slug == "nova-train-a" and "'--init-from', '/kaggle/input', '--init-mode', 'full'" in script
    assert f"'--total-steps', '{plan['total_steps']}'" in script
    kaggle.statuses["nova-train-a"] = "complete"
    kaggle.outputs["nova-train-a"] = nova_output(3600, plan["total_steps"], reason="finished", phase="anneal-long",
                                                 config_hash=plan["config_hash"])
    done, notifier, _ = run(after, kaggle, tmp_path)
    assert done.loop("nova").stage == "finished"  # (the fine-tuning loop then emails that it waits for Qwen data)
    assert f"Pretraining finished at step {plan['total_steps']:,}" in [n.title for n in notifier.notices]


def test_january_from_the_end_of_pretraining_to_the_chat_model(tmp_path):
    kaggle = FakeKaggle()
    state = State(loops={"nova": FINISHED, "qwen_write": LoopState(stage="finished", last={"shards_present": 337}),
                         "qwen_check": LoopState(job="llm-distill-verify-a", last={"checked_total": 337}),
                         "qwen_final": LoopState(stage="finished", job="llm-sft-qwen")})
    held, notifier, _ = run(state, kaggle, tmp_path)
    assert held.loop("chat").stage == "hold" and notifier.notices[0].button == "qwen-approve-data"
    started, _, _ = run(press(held, "qwen-approve-data"), kaggle, tmp_path)
    assert [slug for slug, _ in kaggle.pushed] == ["nova-chat-a"]
    kaggle.statuses["nova-chat-a"] = "complete"
    kaggle.outputs["nova-chat-a"] = chat_output(0, 3_400, vals=((500, 2.4), (3_000, 1.9)))
    middle, _, _ = run(started, kaggle, tmp_path)
    kaggle.statuses["nova-chat-b"] = "complete"
    kaggle.outputs["nova-chat-b"] = chat_output(3_400, 6_900, reason="finished",
                                                vals=((500, 2.4), (3_000, 1.9), (6_500, 1.8)))
    done, notifier, _ = run(middle, kaggle, tmp_path)
    assert [slug for slug, _ in kaggle.pushed] == ["nova-chat-a", "nova-chat-b"]
    assert done.loop("chat").stage == "finished" and "step 6,500" in notifier.notices[-1].body


def test_finish_early_over_a_session_that_failed_its_checks_closes_the_stale_alert(tmp_path):
    kaggle = FakeKaggle()
    nova = LoopState(stage="waiting", job="nova-train-a", folder="nova-train-a", version=3,
                     pushed_at="2026-10-15T13:00+00:00", stop_after="finish-early",
                     last={"end_step": 20_000, "mean_loss": 2.0, "last_val": 2.2, "data_offset": 0, "phase": "main"})
    kaggle.statuses["nova-train-a"] = "complete"
    kaggle.outputs["nova-train-a"] = nova_output(20_000, 23_600, loss=3.0, val=2.2)  # the training loss rose
    after, notifier, _ = run(State(loops={"nova": nova}), kaggle, tmp_path)
    alert = next(n for n in notifier.notices if n.level == "alert")
    assert "training loss rose" in alert.title
    assert [issue for issue, _ in notifier.closed] == [101]  # that alert's issue, closed with the reason
    assert "Finish early" in notifier.closed[0][1] and after.loop("nova").alert_issue is None
    assert notifier.notices[-1].title == "Pretraining will finish early"
    assert after.nova_finish["from_step"] == 20_000 and [slug for slug, _ in kaggle.pushed] == ["nova-train-a"]
