"""Messages for the owner: GitHub issues on the runner, plain text elsewhere, and the hourly status page."""
from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Protocol

from autopilot.config import Settings
from autopilot.decision import Notice
from autopilot.kaggle_io import Runner
from autopilot.quota import used_hours, week_start
from autopilot.state import LoopState, State

IST = timezone(timedelta(hours=5, minutes=30))
ICONS = {"alert": "🔴", "warning": "🟡", "milestone": "🟢"}
LABELS = {"alert": ("autopilot-alert", "d73a4a"), "warning": ("autopilot-warning", "fbca04"),
          "milestone": ("autopilot-milestone", "0e8a16"), "status": ("autopilot-status", "1d76db")}
STATUS_TITLE = "🛰 Autopilot status"
MAX_BODY = 60_000  # GitHub refuses issue bodies and comments over 65,536 characters
CUT_NOTE = "\n\n… (cut here: GitHub allows 65,536 characters; the full text is in the job's output on Kaggle)"
LOOP_NAMES = {"nova": "Pretraining", "qwen_write": "Qwen writing", "qwen_check": "Qwen checking",
              "qwen_final": "Qwen final data", "chat": "Fine-tuning"}
AI_HINT = ("If code needs fixing: paste this whole issue into any AI coding assistant together with the repo's "
           "README.md. After the fix is pushed, choose Actions → Autopilot → Run workflow → the deploy action.")


class Notifier(Protocol):
    def notice(self, notice: Notice) -> int | None: ...
    def status(self, body: str, issue: int | None) -> int | None: ...
    def comment(self, issue: int, body: str) -> None: ...
    def close(self, issue: int, comment: str) -> None: ...


def notice_body(notice: Notice) -> str:
    parts = [notice.body.strip()]
    if notice.button:
        parts.append(f"**Recommended:** Actions → Autopilot → Run workflow → **{notice.button}**")
    if notice.level == "alert":
        parts.append(AI_HINT)
    return "\n\n".join(parts)


class ConsoleNotifier:
    def __init__(self, write: Callable[[str], None] = print) -> None:
        self._write = write

    def notice(self, notice: Notice) -> int | None:
        self._write(f"{ICONS[notice.level]} {notice.title}\n{notice_body(notice)}")
        return None

    def status(self, body: str, issue: int | None) -> int | None:
        self._write(body)
        return issue

    def comment(self, issue: int, body: str) -> None:
        self._write(body)

    def close(self, issue: int, comment: str) -> None:
        self._write(f"(issue #{issue} closed: {comment})")


class DryRunNotifier:
    """Dry run: notices are only printed; the status page is still updated so the owner can watch."""

    def __init__(self, inner: Notifier, write: Callable[[str], None] = print) -> None:
        self._inner, self._write = inner, write

    def notice(self, notice: Notice) -> int | None:
        self._write(f"[dry run] would notify: {ICONS[notice.level]} {notice.title}")
        return None

    def status(self, body: str, issue: int | None) -> int | None:
        return self._inner.status(body, issue)

    def comment(self, issue: int, body: str) -> None:
        self._inner.comment(issue, body)

    def close(self, issue: int, comment: str) -> None:
        self._write(f"[dry run] would close issue #{issue}")


class GitHubNotifier:
    """Issues through the gh command line (preinstalled on GitHub's runners; GH_TOKEN comes from the workflow)."""

    def __init__(self, run: Runner) -> None:
        self._run, self._labels_ready = run, False

    def _gh(self, *args: str) -> str:
        code, out = self._run(["gh", *args])
        if code != 0:
            raise RuntimeError(f"gh {' '.join(args[:2])} failed: {out.strip()[-300:]}")
        return out

    def _with_body(self, body: str, *args: str) -> str:
        if len(body) > MAX_BODY:
            body = body[:MAX_BODY] + CUT_NOTE
        handle = tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8")
        try:
            with handle:
                handle.write(body)
            return self._gh(*args, "--body-file", handle.name)
        finally:
            os.unlink(handle.name)

    def _labels(self) -> None:
        if not self._labels_ready:
            for name, color in LABELS.values():
                self._gh("label", "create", name, "--color", color, "--force")
            self._labels_ready = True

    def notice(self, notice: Notice) -> int | None:
        self._labels()
        out = self._with_body(notice_body(notice), "issue", "create", "--title",
                              f"{ICONS[notice.level]} {notice.title}", "--label", LABELS[notice.level][0])
        return _issue_number(out)

    def status(self, body: str, issue: int | None) -> int | None:
        self._labels()
        if issue is None:
            number = _issue_number(self._with_body(body, "issue", "create", "--title", STATUS_TITLE, "--label",
                                                   LABELS["status"][0]))
            try:  # pinning is a convenience: a refusal must not make a new status issue every hour
                self._gh("issue", "pin", str(number))
            except RuntimeError:
                pass
            return number
        self._with_body(body, "issue", "edit", str(issue))
        return issue

    def comment(self, issue: int, body: str) -> None:
        self._with_body(body, "issue", "comment", str(issue))

    def close(self, issue: int, comment: str) -> None:
        self._gh("issue", "close", str(issue), "--comment", comment)


def _issue_number(output: str) -> int:
    match = re.search(r"/issues/(\d+)", output)
    if not match:
        raise RuntimeError(f"could not read the issue number from: {output.strip()[-200:]}")
    return int(match.group(1))


def _loop_line(name: str, loop: LoopState, settings: Settings, nova_total: int) -> str:
    last = loop.last or {}
    if name == "nova" and last.get("end_step") is not None:
        total = nova_total
        progress = f" · step {last['end_step']:,} / {total:,} ({last['end_step'] / total:.0%})"
    elif name == "qwen_write" and "shards_present" in last:
        progress = f" · {last['shards_present']} / {settings.qwen.shards} shards written"
    elif name == "qwen_check" and "checked_total" in last:
        progress = f" · {last['checked_total']} shards checked"
    elif name == "chat" and last.get("end_step") is not None:
        best = last.get("best") or {}
        progress = f" · step {last['end_step']:,}" + (f" · best step {best['step']:,}" if best.get("step") else "")
    else:
        progress = ""
    if loop.stage == "waiting":
        what = f"running `{loop.job}` v{loop.version} ({loop.variant}, pushed {loop.pushed_at})"
    elif loop.stage == "ready" and loop.pending:
        what = f"next: `{loop.pending.folder}`" + (f" ({loop.reason})" if loop.reason else "")
    elif loop.stage in ("paused", "hold"):
        what = f"**{loop.stage}**: {loop.reason}"
    else:
        what = loop.stage
    return what + progress


def status_body(state: State, settings: Settings, now: datetime) -> str:
    nova_total = (state.nova_finish or {}).get("total_steps", settings.nova.total_steps)
    rows = "\n".join(f"| {title} | {_loop_line(name, state.loop(name), settings, nova_total)} |"
                     for name, title in LOOP_NAMES.items())
    reset = week_start(now, settings.quota) + timedelta(days=7)
    gpu = used_hours(state.charges, "gpu", now, settings.quota)
    tpu = used_hours(state.charges, "tpu", now, settings.quota)
    recent = "\n".join(f"- {h['at']} · {LOOP_NAMES.get(h['loop'], h['loop'])}: {h['text']}"
                       for h in state.history[-8:]) or "- (nothing yet)"
    mode = "**Dry run:** autopilot decides and reports but pushes nothing.\n\n" if settings.dry_run else ""
    return (f"{mode}**Updated:** {now.astimezone(IST):%Y-%m-%d %H:%M} IST\n\n| Loop | Now |\n|---|---|\n{rows}\n\n"
            f"**Quota this week:** GPU {gpu:.1f} / {settings.quota.gpu_hours:.0f} h · TPU {tpu:.1f} / "
            f"{settings.quota.tpu_hours:.0f} h · resets {reset.astimezone(IST):%A %H:%M} IST\n\n"
            f"**Recent actions:**\n{recent}\n")
