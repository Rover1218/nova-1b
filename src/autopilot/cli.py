"""python -m autopilot: runs the Kaggle loops by written rules (see docs/08-automation.md)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from autopilot import buttons, deploy, engine, finish
from autopilot.config import Settings, load_settings
from autopilot.decision import Notice
from autopilot.kaggle_io import Kaggle, KaggleCli, default_kaggle_exe, subprocess_runner
from autopilot.notify import ConsoleNotifier, DryRunNotifier, GitHubNotifier, Notifier, status_body
from autopilot.observe import read_nova_output
from autopilot.quota import Charge
from autopilot.rules_nova import summary
from autopilot.state import LOOPS, LoopState, State, load_state, save_state, state_from_json

DEFAULT_STATE = Path("autopilot-state") / "state.json"
STATE_BRANCH = "autopilot-state"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="autopilot", description=__doc__)
    p.add_argument("--settings", type=Path, default=Path("autopilot.toml"))
    p.add_argument("--state", type=Path, default=DEFAULT_STATE)
    p.add_argument("--jobs-root", type=Path, default=Path("out") / "autopilot" / "jobs")
    p.add_argument("--github", action="store_true", help="report through GitHub issues (on the runner)")
    p.add_argument("--live", action="store_true",
                   help="push for real from this computer (without it, a laptop run is always a dry run)")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("status", help="show where everything is")
    s.add_argument("--from-git", action="store_true", help=f"read the state from origin/{STATE_BRANCH}")
    sub.add_parser("step", help="one round: look at Kaggle, apply the rules, push what is due")
    b = sub.add_parser("button", help="an action from the Run-workflow drop-down, then one round")
    b.add_argument("name", choices=buttons.BUTTONS)
    d = sub.add_parser("deploy", help="test, upload the code, and resume a loop with a probe session")
    d.add_argument("loop", choices=("pretraining", "qwen"))
    q = sub.add_parser("quota-used", help="record accelerator hours used outside autopilot this week")
    q.add_argument("hours", type=float)
    q.add_argument("accelerator", choices=("gpu", "tpu"))
    i = sub.add_parser("init", help="write the first state, describing the sessions already pushed by hand")
    i.add_argument("--nova-job", default="nova-train-b")
    i.add_argument("--nova-folder", default="nova-train-b-from-trial")
    i.add_argument("--nova-version", type=int, required=True)
    i.add_argument("--nova-previous", type=Path, required=True, help="folder with the previous session's files")
    i.add_argument("--qwen-job", default="llm-distill-gen-a")
    i.add_argument("--qwen-folder", default="llm-distill-gen-a-start")
    i.add_argument("--qwen-version", type=int, required=True)
    i.add_argument("--code-commit", required=True, help="commit the code package on Kaggle was built from")
    i.add_argument("--gpu-used", type=float, default=0.0, help="GPU hours already used this week")
    i.add_argument("--tpu-used", type=float, default=0.0, help="TPU hours already used this week")
    i.add_argument("--force", action="store_true", help="replace an existing state")
    return p


def main(argv: Sequence[str] | None = None, kaggle: Kaggle | None = None, notifier: Notifier | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = load_settings(args.settings)
    now = datetime.now(timezone.utc)
    if args.command == "init":
        return _init(args, settings, now)
    if args.command == "status":
        state = state_from_json(_git_state()) if args.from_git else load_state(args.state)
        print(status_body(state, settings, now))
        return 0
    state = load_state(args.state)
    if args.command == "quota-used":
        charge = Charge(args.accelerator, now - timedelta(hours=args.hours), args.hours)
        state = replace(state, charges=(*state.charges, charge))
        save_state(args.state, state.with_history(now, "quota", f"{args.hours:g} h of {args.accelerator.upper()} "
                                                                "used outside autopilot"))
        return 0
    if not (args.github or args.live):  # only the workflow, or an explicit --live, may push or upload
        settings = replace(settings, dry_run=True)
    notifier = notifier or _notifier(args.github, settings.dry_run)
    kaggle = kaggle or KaggleCli(settings.username, exe=default_kaggle_exe())
    if args.command == "button":
        state = _press(state, args.name, notifier, now)
    elif args.command == "deploy":
        state = deploy.run_deploy(state, args.loop, settings, kaggle, notifier, now, repo=Path.cwd(),
                                  python=sys.executable)
    save_state(args.state, state)
    ctx = engine.Context(settings, kaggle, notifier, args.jobs_root, now, save=lambda s: save_state(args.state, s))
    state = engine.step(state, ctx)
    print(status_body(state, settings, now))
    return 0


def _notifier(github: bool, dry_run: bool) -> Notifier:
    base: Notifier = GitHubNotifier(subprocess_runner) if github else ConsoleNotifier()
    return DryRunNotifier(base) if dry_run else base


def _tell(notifier: Notifier, notice: Notice) -> None:
    """An email about a button; failing to send it must not stop the round that follows."""
    try:
        notifier.notice(notice)
    except Exception as exc:  # noqa: BLE001 - a notifier failure is reported in the run log only
        print(f"autopilot: could not open the issue {notice.title!r}: {exc}", file=sys.stderr, flush=True)


def _press(state: State, name: str, notifier: Notifier, now: datetime) -> State:
    try:
        pressed = buttons.press(state, name)
    except ValueError as exc:  # a button that cannot apply (e.g. Finish early at the end): say so, change nothing
        _tell(notifier, Notice("warning", f"{name}: nothing was changed", str(exc)))
        return state.with_history(now, "owner", f"button {name} refused: {exc}")
    notice = finish.finish_notice(state, pressed)
    if notice is not None:
        _tell(notifier, notice)
    for loop_name in LOOPS:
        before, after = state.loop(loop_name), pressed.loop(loop_name)
        closes = before != after or (name == "qwen-approve-data" and loop_name == "qwen_final")
        if closes and before.alert_issue is not None:
            notifier.close(before.alert_issue, f"Resolved: the owner chose **{name}**.")
            pressed = pressed.with_loop(loop_name, replace(after, alert_issue=None))
    return pressed.with_history(now, "owner", f"button {name}")


def _git_state() -> str:
    subprocess.run(["git", "fetch", "origin", STATE_BRANCH, "-q"], check=True)
    return subprocess.run(["git", "show", f"origin/{STATE_BRANCH}:state.json"], check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


def _init(args: argparse.Namespace, settings: Settings, now: datetime) -> int:
    if args.state.exists() and not args.force:
        print(f"{args.state} already exists; add --force to replace it", file=sys.stderr)
        return 1
    previous = read_nova_output(args.nova_previous)
    if previous is None:
        print(f"no session.json under {args.nova_previous}", file=sys.stderr)
        return 1
    from llmdata.distill.templates import PROMPT_VERSION

    pushed = now.isoformat(timespec="minutes")
    nova = LoopState(stage="waiting", job=args.nova_job, folder=args.nova_folder, version=args.nova_version,
                     pushed_at=pushed, last=summary(previous))
    write = LoopState(stage="waiting", job=args.qwen_job, folder=args.qwen_folder, version=args.qwen_version,
                      pushed_at=pushed)
    charges = tuple(Charge(acc, now - timedelta(hours=hours), hours)
                    for acc, hours in (("gpu", args.gpu_used), ("tpu", args.tpu_used)) if hours > 0)
    state = State(loops={"nova": nova, "qwen_write": write, "qwen_check": LoopState(), "qwen_final": LoopState()},
                  charges=charges, code_commit=args.code_commit,
                  identity={"prompt_version": PROMPT_VERSION, "nova_config_hash": settings.nova.config_hash})
    save_state(args.state, state.with_history(now, "owner", "autopilot initialised"))
    print(status_body(state, settings, now))
    return 0
