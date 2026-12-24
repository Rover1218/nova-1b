"""One autopilot round: look at Kaggle, apply the rules, push what is due, tell the owner."""
from __future__ import annotations

import sys
import tempfile
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

from autopilot import finish, jobs, rules_chat, rules_nova, rules_qwen
from autopilot.config import NovaSettings, Settings
from autopilot.decision import Decision, Notice
from autopilot.kaggle_io import ENDED, SMALL_CHAT_FILES, SMALL_NOVA_FILES, Kaggle, KaggleError
from autopilot.notify import LOOP_NAMES, Notifier, status_body
from autopilot.observe import (log_hours, read_check_output, read_gen_output, read_nova_output, read_samples,
                               session_log)
from autopilot.quota import Charge, fits, spare_hours, week_start
from autopilot.state import LOOPS, LoopState, Pending, State

GEN_FILES = r"\.log$"
CHECK_FILES = r"(summary\.json|\.log)$"
FINAL_FILES = r"(samples\.md|\.log)$"
NOVA_OVERHEAD_HOURS = 0.25  # install and checkpoint upload around the training time in session.json
GEN_OVERHEAD_HOURS = 0.1
NO_LOG_ERROR_HOURS = 1.0    # an errored job with no log ran briefly, if at all
ERROR_NOTE = "error"        # in LoopState.notes: an unexpected error was already reported for this loop
ACTIVE = ("queued", "running")
Errors = list[str]


@dataclass(frozen=True)
class Context:
    settings: Settings
    kaggle: Kaggle
    notifier: Notifier
    jobs_root: Path
    now: datetime
    save: Callable[[State], None] = lambda state: None


def step(state: State, ctx: Context) -> State:
    errors: Errors = []
    for phase in (_observe_nova, _observe_chat, _observe_write, _observe_check, _observe_final, _schedule,
                  _launch_all):
        state, found = phase(state, ctx)
        errors += found
        ctx.save(state)
    state = _count_kaggle_errors(state, ctx, errors)
    state = _report(state, ctx)
    ctx.save(state)
    return state


def _notify(ctx: Context, notice: Notice) -> int | None:
    """Open an issue; failing to open one must never stop the loops."""
    try:
        return ctx.notifier.notice(notice)
    except Exception as exc:  # noqa: BLE001 - any notifier failure is reported in the run log only
        print(f"autopilot: could not open the issue {notice.title!r}: {exc}", file=sys.stderr, flush=True)
        return None


def _close(ctx: Context, issue: int, comment: str) -> None:
    """Close an issue; like _notify, a failure must never stop the loops."""
    try:
        ctx.notifier.close(issue, comment)
    except Exception as exc:  # noqa: BLE001 - any notifier failure is reported in the run log only
        print(f"autopilot: could not close issue #{issue}: {exc}", file=sys.stderr, flush=True)


def _apply(state: State, name: str, decision: Decision, ctx: Context) -> State:
    loop = decision.loop
    for notice in decision.notices:
        number = _notify(ctx, notice)
        if notice.button and number is not None:
            loop = replace(loop, alert_issue=number)
    state = state.with_loop(name, loop)
    return state.with_history(ctx.now, name, decision.note) if decision.note else state


def _internal_error(state: State, ctx: Context, name: str, exc: Exception) -> State:
    """Leave the loop as it is (the next round tries again) and tell the owner once."""
    loop = state.loop(name)
    state = state.with_history(ctx.now, name, f"autopilot error: {type(exc).__name__}: {str(exc)[:200]}")
    if ERROR_NOTE in loop.notes:
        return state
    body = ("Autopilot hit an unexpected error while handling this loop. It left the loop as it was and tries "
            "again every hour; the other loops carry on.\n\n```\n" + traceback.format_exc()[-3000:] + "\n```")
    deploy = "deploy-pretraining" if name in ("nova", "chat") else "deploy-qwen"
    number = _notify(ctx, Notice("alert", f"{LOOP_NAMES.get(name, name)}: autopilot error ({type(exc).__name__})",
                                 body, deploy))
    return state.with_loop(name, replace(loop, notes=(*loop.notes, ERROR_NOTE),
                                         alert_issue=number if number is not None else loop.alert_issue))


def _clear_error(state: State, name: str) -> State:
    loop = state.loop(name)
    if ERROR_NOTE not in loop.notes:
        return state
    return state.with_loop(name, replace(loop, notes=tuple(n for n in loop.notes if n != ERROR_NOTE)))


def _ran_hours(folder: Path, loop: LoopState, status: str, ctx: Context) -> float:
    hours = log_hours(session_log(folder))
    if hours > 0:
        return hours
    if status == "cancelled" or not loop.pushed_at:  # never started: queue time is not quota
        return 0.0
    since = (ctx.now - datetime.fromisoformat(loop.pushed_at)).total_seconds() / 3600
    return min(max(since, 0.0), NO_LOG_ERROR_HOURS)


def _charge(state: State, accelerator: str, hours: float, ctx: Context) -> State:
    if hours <= 0:
        return state
    return replace(state, charges=(*state.charges, Charge(accelerator, ctx.now - timedelta(hours=hours), hours)))


Decide = Callable[[State, LoopState, str, Path], State]


def _observe(state: State, ctx: Context, name: str, files: str, decide: Decide) -> tuple[State, Errors]:
    loop = state.loop(name)
    if loop.stage != "waiting" or not loop.job:
        return state, []
    try:
        status = ctx.kaggle.status(loop.job)
        if status not in ENDED:
            return state, []
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            try:
                ctx.kaggle.download(loop.job, folder, files)
            except KaggleError:
                if status == "complete":
                    raise  # a finished job's files must be read; try again next round
            return _clear_error(decide(state, loop, status, folder), name), []  # an errored job may have no output
    except KaggleError as exc:
        return state, [str(exc)]
    except Exception as exc:  # noqa: BLE001 - a bad file or a bug must not stop the other loops
        return _internal_error(state, ctx, name, exc), []


def _nova_settings(state: State, ctx: Context) -> NovaSettings:
    """After Finish early, pretraining sessions are checked against the shorter run's fingerprint and length."""
    plan = state.nova_finish
    if plan is None:
        return ctx.settings.nova
    return replace(ctx.settings.nova, config_hash=plan["config_hash"], total_steps=plan["total_steps"])


def _finish_if_asked(state: State, ctx: Context) -> State:
    """Finish early, asked while a session ran: apply it now that the session has been judged."""
    nova = state.loop("nova")
    if nova.stop_after != finish.FINISH or nova.stage not in ("ready", "paused"):
        return state
    before = state
    try:
        state = finish.apply_finish(state)
    except ValueError as exc:
        _notify(ctx, Notice("warning", "pretraining-finish-early: nothing was changed", str(exc)))
        return state.with_loop("nova", replace(nova, stop_after=None))
    plan = state.nova_finish
    if nova.alert_issue is not None:  # this round's pause alert: Finish early set its session aside
        _close(ctx, nova.alert_issue, f"Finish early was applied instead: the session held for review was set "
                                      f"aside, and pretraining cools down from step {plan['from_step']:,}.")
        state = state.with_loop("nova", replace(state.loop("nova"), alert_issue=None))
    notice = finish.finish_notice(before, state)
    if notice is not None:
        _notify(ctx, notice)
    return state.with_history(ctx.now, "nova", f"finish early from step {plan['from_step']:,}: ends at "
                                               f"{plan['total_steps']:,}, anneal from {plan['anneal_start']:,}")


def _keep_probe(loop: LoopState, decision: Decision, code_commit: str) -> Decision:
    """A session pushed with older code does not count as the probe of the code deployed since (nova-train-a v4)."""
    if loop.probe and loop.pushed_code != code_commit:
        return replace(decision, loop=replace(decision.loop, probe=True))
    return decision


def _observe_nova(state: State, ctx: Context) -> tuple[State, Errors]:
    def decide(state: State, loop: LoopState, status: str, folder: Path) -> State:
        session = read_nova_output(folder)
        hours = session.hours + NOVA_OVERHEAD_HOURS if session else _ran_hours(folder, loop, status, ctx)
        state = _charge(state, "tpu", hours, ctx)
        decision = rules_nova.decide_nova(loop, status, session, _nova_settings(state, ctx))
        state = _apply(state, "nova", _keep_probe(loop, decision, state.code_commit), ctx)
        return _finish_if_asked(state, ctx)

    return _observe(state, ctx, "nova", SMALL_NOVA_FILES, decide)


def _observe_chat(state: State, ctx: Context) -> tuple[State, Errors]:
    def decide(state: State, loop: LoopState, status: str, folder: Path) -> State:
        session = read_nova_output(folder)
        hours = session.hours + NOVA_OVERHEAD_HOURS if session else _ran_hours(folder, loop, status, ctx)
        state = _charge(state, "tpu", hours, ctx)
        decision = rules_chat.decide_chat(loop, status, session, read_samples(folder), ctx.settings.nova,
                                          ctx.settings.username)
        return _apply(state, "chat", _keep_probe(loop, decision, state.code_commit), ctx)

    return _observe(state, ctx, "chat", SMALL_CHAT_FILES, decide)


def _observe_write(state: State, ctx: Context) -> tuple[State, Errors]:
    def decide(state: State, loop: LoopState, status: str, folder: Path) -> State:
        gen = read_gen_output(folder)
        hours = gen.hours + GEN_OVERHEAD_HOURS if gen else _ran_hours(folder, loop, status, ctx)
        state = _charge(state, "gpu", hours, ctx)
        return _apply(state, "qwen_write", rules_qwen.decide_write(loop, status, gen, ctx.settings.qwen), ctx)

    return _observe(state, ctx, "qwen_write", GEN_FILES, decide)


def _observe_check(state: State, ctx: Context) -> tuple[State, Errors]:
    def decide(state: State, loop: LoopState, status: str, folder: Path) -> State:
        outcome = rules_qwen.decide_check(loop, status, read_check_output(folder), state.loop("qwen_write"),
                                          ctx.settings.qwen)
        return _apply(state.with_loop("qwen_write", outcome.write), "qwen_check", outcome.check, ctx)

    return _observe(state, ctx, "qwen_check", CHECK_FILES, decide)


def _observe_final(state: State, ctx: Context) -> tuple[State, Errors]:
    def decide(state: State, loop: LoopState, status: str, folder: Path) -> State:
        return _apply(state, "qwen_final", rules_qwen.decide_final(loop, status, read_samples(folder)), ctx)

    return _observe(state, ctx, "qwen_final", FINAL_FILES, decide)


def _schedule(state: State, ctx: Context) -> tuple[State, Errors]:
    try:
        written = (state.loop("qwen_write").last or {}).get("shards_present", 0)
        state = _apply(state, "qwen_check", rules_qwen.next_check(state.loop("qwen_check"), written), ctx)
        final = rules_qwen.next_final(state.loop("qwen_final"), state.loop("qwen_write"), state.loop("qwen_check"))
        state = _apply(state, "qwen_final", final, ctx)
    except Exception as exc:  # noqa: BLE001 - see _observe
        state = _internal_error(state, ctx, "qwen_check", exc)
    try:
        chat = rules_chat.next_chat(state.loop("chat"), state.loop("nova"), state.loop("qwen_final"),
                                    state.approved_qwen, bool(state.chat_mix))
        state = _apply(state, "chat", chat, ctx)
    except Exception as exc:  # noqa: BLE001 - see _observe
        state = _internal_error(state, ctx, "chat", exc)
    return state, []


def _fill_in(state: State, ctx: Context, pending: Pending, accelerator: str) -> Pending | None:
    """A shorter session sized to the hours left this week, instead of letting them expire at the reset."""
    if not ctx.settings.quota.fill_in or pending.variant != "normal":
        return None
    loop_cfg = ctx.settings.nova if accelerator == "tpu" else ctx.settings.qwen
    spare = spare_hours(state.charges, accelerator, ctx.now, ctx.settings.quota)
    if spare < loop_cfg.fill_min_hours:
        return None
    return replace(pending, variant="fill", hours=round(spare - loop_cfg.fill_overhead_hours, 2))


def _already_active(ctx: Context, slug: str) -> tuple[str, str] | None:
    """A session of this loop that is already queued or running: the job itself or its ping-pong partner."""
    for candidate in (slug, *jobs.partners(slug)):
        status = ctx.kaggle.status(candidate)
        if status in ACTIVE:
            return candidate, status
    return None


def _run_options(state: State) -> jobs.RunOptions:
    """The owner's choices that shape a session's command (fine-tuning's start and mix, Finish early)."""
    return jobs.RunOptions(init_source=state.loop("nova").job, chat_mix=state.chat_mix,
                           nova_finish=state.nova_finish)


CHECK_FIRST = "waiting for the check of the last writing session"


def _launch(state: State, ctx: Context, name: str) -> tuple[State, Errors]:
    loop = state.loop(name)
    if name == "qwen_write" and state.loop("qwen_check").stage in ("ready", "waiting"):
        # Write more only after the last session's answers passed their check, so bad answers cost no extra
        # session. A broken checker (check loop paused) does not stop the writing.
        if loop.reason == CHECK_FIRST:
            return state, []
        return state.with_loop(name, replace(loop, reason=CHECK_FIRST)).with_history(ctx.now, name, CHECK_FIRST), []
    pending = replace(loop.pending, variant="probe") if loop.probe else loop.pending
    accelerator = jobs.accelerator(pending.folder)
    hours = jobs.session_hours(pending, ctx.settings)
    if accelerator and not fits(state.charges, accelerator, hours, ctx.now, ctx.settings.quota):
        fill = _fill_in(state, ctx, pending, accelerator)
        if fill is None:
            reset = week_start(ctx.now, ctx.settings.quota) + timedelta(days=7)
            reason = f"waiting for {accelerator.upper()} quota (resets {reset:%a %d %b %H:%M} UTC)"
            if loop.reason == reason:
                return state, []
            return state.with_loop(name, replace(loop, reason=reason)).with_history(ctx.now, name, reason), []
        pending = fill
    folder = jobs.prepare(pending, ctx.settings, ctx.jobs_root, _run_options(state))
    slug = jobs.slug_of(folder)
    active = _already_active(ctx, slug)
    if active is not None:  # the record of an earlier push was lost, or someone pushed by hand: follow it
        job, status = active
        notice = Notice("warning", f"{job} was already {status}; autopilot follows it instead of pushing",
                        "Autopilot was about to push a session, but this loop already has one on Kaggle. It will "
                        "wait for that session instead, so no session runs twice.")
        _notify(ctx, notice)
        adopted = replace(loop, stage="waiting", job=job, folder=pending.folder if job == slug else job, version=None,
                          pushed_at=ctx.now.isoformat(timespec="minutes"), pushed_code="", variant="normal",
                          pending=None, reason=None)
        return state.with_loop(name, adopted).with_history(ctx.now, name, f"following {job} ({status})"), []
    if ctx.settings.dry_run:
        return state.with_history(ctx.now, name, f"(dry run) would push {pending.folder} [{pending.variant}]"), []
    version = ctx.kaggle.push(folder)
    pushed = replace(loop, stage="waiting", job=slug, folder=pending.folder, version=version,
                     pushed_at=ctx.now.isoformat(timespec="minutes"), pushed_code=state.code_commit,
                     variant=pending.variant, pending=None, reason=None)
    state = _clear_error(state.with_loop(name, pushed), name)
    return state.with_history(ctx.now, name, f"pushed {pending.folder} as {slug} v{version} ({pending.variant})"), []


def _launch_all(state: State, ctx: Context) -> tuple[State, Errors]:
    errors: Errors = []
    for name in LOOPS:
        loop = state.loop(name)
        if loop.stage != "ready" or loop.pending is None:
            continue
        try:
            state, found = _launch(state, ctx, name)
            errors += found
        except KaggleError as exc:
            errors.append(str(exc))
        except Exception as exc:  # noqa: BLE001 - see _observe
            state = _internal_error(state, ctx, name, exc)
        ctx.save(state)
    return state, errors


def _count_kaggle_errors(state: State, ctx: Context, errors: Errors) -> State:
    if not errors:
        if state.kaggle_issue is not None:
            _close(ctx, state.kaggle_issue, "Kaggle answers again; autopilot is back to normal.")
        return replace(state, kaggle_failures=0, kaggle_issue=None) if state.kaggle_failures else state
    failures = state.kaggle_failures + 1
    state = replace(state, kaggle_failures=failures).with_history(ctx.now, "kaggle", f"Kaggle error: {errors[0][:200]}")
    if failures == 3:
        issue = _notify(ctx, Notice("warning", "Kaggle has not answered for 3 rounds",
                                    "Autopilot keeps trying every hour; nothing was changed. This issue closes itself "
                                    "when Kaggle answers again.\n\n```\n" + errors[0][:1000] + "\n```"))
        state = replace(state, kaggle_issue=issue)
    return state


def _report(state: State, ctx: Context) -> State:
    body = status_body(state, ctx.settings, ctx.now)
    try:
        issue = ctx.notifier.status(body, state.status_issue)
    except Exception as exc:  # noqa: BLE001 - the status page is a convenience
        print(f"autopilot: could not update the status issue: {exc}", file=sys.stderr, flush=True)
        return state
    state = replace(state, status_issue=issue)
    week = week_start(ctx.now, ctx.settings.quota).date().isoformat()
    if ctx.settings.weekly_summary and issue is not None and state.last_summary_week != week:
        try:
            ctx.notifier.comment(issue, "**Weekly summary**\n\n" + body)
            state = replace(state, last_summary_week=week)
        except Exception as exc:  # noqa: BLE001 - see above
            print(f"autopilot: could not post the weekly summary: {exc}", file=sys.stderr, flush=True)
    return state
