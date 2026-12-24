from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from autopilot.config import load_settings
from autopilot.decision import Notice
from autopilot.notify import ConsoleNotifier, DryRunNotifier, GitHubNotifier, notice_body, status_body
from autopilot.quota import Charge
from autopilot.state import LoopState, Pending, State

SETTINGS = replace(load_settings(Path(__file__).resolve().parents[2] / "autopilot.toml"), dry_run=False)
NOW = datetime(2026, 10, 15, 15, 0, tzinfo=timezone.utc)


def test_an_alert_names_its_button_and_says_how_to_get_help():
    body = notice_body(Notice("alert", "Pretraining paused", "Loss rose.", "pretraining-roll-back-one"))
    assert "Run workflow → **pretraining-roll-back-one**" in body and "README.md" in body
    assert "README.md" not in notice_body(Notice("warning", "Short session", "Fine."))


def test_the_status_page_shows_progress_quota_and_recent_actions():
    state = State(loops={"nova": LoopState(stage="waiting", job="nova-train-a", version=2, pushed_at="t",
                                           last={"end_step": 6500}),
                         "qwen_write": LoopState(stage="ready", pending=Pending("llm-distill-gen-b"),
                                                 last={"shards_present": 28})},
                  charges=(Charge("tpu", NOW, 8.0),)).with_history(NOW, "nova", "pushed nova-train-a")
    body = status_body(state, SETTINGS, NOW)
    assert "step 6,500 / 65,000 (10%)" in body and "28 / 337 shards written" in body
    assert "next: `llm-distill-gen-b`" in body and "TPU" in body and "pushed nova-train-a" in body


class Gh:
    def __init__(self):
        self.calls = []

    def __call__(self, args):
        self.calls.append(list(args))
        return 0, "https://github.com/you/your-repo/issues/12\n" if "create" in args else ""


def test_github_issues_are_labelled_and_the_status_issue_is_pinned_once():
    gh = Gh()
    notifier = GitHubNotifier(gh)
    assert notifier.notice(Notice("alert", "Paused", "x", "pretraining-continue")) == 12
    assert notifier.status("body", None) == 12 and notifier.status("body 2", 12) == 12
    commands = [" ".join(c[:3]) for c in gh.calls]
    assert commands.count("gh label create") == 4 and "gh issue pin" in commands
    assert any(c[:3] == ["gh", "issue", "edit"] for c in gh.calls)


def test_dry_run_reports_notices_without_opening_issues():
    lines, gh = [], Gh()
    notifier = DryRunNotifier(GitHubNotifier(gh), write=lines.append)
    assert notifier.notice(Notice("alert", "Paused", "x")) is None and not gh.calls
    assert "Paused" in lines[0]
    notifier.status("body", None)
    assert gh.calls  # the status page is still updated
    printed = []
    ConsoleNotifier(printed.append).notice(Notice("milestone", "Done", "y"))
    assert printed[0].startswith("🟢 Done")


def test_the_status_page_has_a_fine_tuning_row():
    state = State(loops={"chat": LoopState(stage="waiting", job="nova-chat-b", version=1, pushed_at="t",
                                           last={"end_step": 3_400, "best": {"step": 3_000, "val_loss": 1.9}})})
    body = status_body(state, SETTINGS, NOW)
    assert "| Fine-tuning | running `nova-chat-b` v1" in body and "step 3,400 · best step 3,000" in body


def test_the_status_page_counts_towards_a_finish_early_end():
    state = State(loops={"nova": LoopState(stage="waiting", job="nova-train-a", version=3, pushed_at="t",
                                           last={"end_step": 21_000})},
                  nova_finish={"from_step": 20_000, "total_steps": 23_530, "anneal_start": 20_000, "config_hash": "x"})
    assert "step 21,000 / 23,530" in status_body(state, SETTINGS, NOW)
