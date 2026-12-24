"""Deploy fix and continue: run the tests, guard the running runs' settings, upload the code, resume a loop."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from autopilot.config import Settings
from autopilot.decision import Notice, continue_loop
from autopilot.kaggle_io import Kaggle, Runner, subprocess_runner
from autopilot.notify import Notifier
from autopilot.state import State

CODE_DATASET = "llmdata-code"
WHEEL = "llmdata-0.1.0-py3-none-any.whl"
# Kaggle's own sandbox self-test checks these toolchains; GitHub's runner has other compiler versions.
TOOLCHAIN_TESTS = "tests/distill/test_sandbox.py::test_other_languages_when_their_toolchain_is_installed"
LOOPS_OF = {"pretraining": ("nova", "chat"), "qwen": ("qwen_write", "qwen_check", "qwen_final")}
PROBED = ("nova", "qwen_write", "chat")
NOT_STARTED = ("idle", "hold", "finished")  # a fine-tuning loop with nothing to resume or probe
CRASH = "Fatal Python error"  # Python's own words when the test program dies (not a failed test)
PROJECT_PATHS = ("/tests/", "/src/")
LINES_BEFORE_CRASH = 15
CRASH_LINES = 60


@dataclass(frozen=True)
class DeployResult:
    ok: bool
    message: str
    commit: str = ""
    nova_changed: bool = False


def current_identity() -> dict[str, str]:
    from llmdata.distill.templates import PROMPT_VERSION
    from nova.config import MODELS, TRAIN_PRESETS, config_hash

    return {"prompt_version": PROMPT_VERSION,
            "nova_config_hash": config_hash(MODELS["nova-1b"], TRAIN_PRESETS["full"])}


def _block(lines: list[str]) -> str:
    return "```\n" + "\n".join(lines) + "\n```"


def _test_report(out: str) -> str:
    """Why the tests failed. For a crash: the last tests that started (pytest -v names each as it starts), the start
    of Python's crash report, and the project's own lines in it."""
    start = out.find(CRASH)
    if start < 0:
        return "The tests failed, so nothing was uploaded.\n\n" + _block([out[-3000:]])
    dump = out[start:].splitlines()
    ours = [line for line in dump if any(part in line.replace("\\", "/") for part in PROJECT_PATHS)]
    return ("The tests crashed (the test program itself stopped), so nothing was uploaded.\n\n"
            "The last lines before the crash (the last test named is the one that was running):\n\n"
            + _block(out[:start].splitlines()[-LINES_BEFORE_CRASH:]) + "\n\nThe start of the crash report:\n\n"
            + _block(dump[:CRASH_LINES]) + "\n\nThe project's own lines in it:\n\n"
            + _block(ours[:CRASH_LINES] or ["(none: the crash came from outside the project's code)"]))


def build_and_upload(state: State, settings: Settings, kaggle: Kaggle, run: Runner, repo: Path, python: str,
                     identity: Callable[[], dict[str, str]] = current_identity,
                     sleep: Callable[[float], None] = time.sleep, poll_seconds: float = 30.0,
                     timeout_seconds: float = 1800.0, clock: Callable[[], float] = time.monotonic,
                     upload: bool = True) -> DeployResult:
    # -u: a crash loses buffered output, which is exactly the part that says how far the tests got
    code, out = run([python, "-u", "-m", "pytest", "-v", "-p", "no:cacheprovider", "--deselect", TOOLCHAIN_TESTS])
    if code != 0:
        return DeployResult(False, _test_report(out))
    now_identity = identity()
    changed = sorted(k for k, v in now_identity.items() if state.identity.get(k) not in (None, v))
    if changed:
        details = ", ".join(f"{k} {state.identity[k]} → {now_identity[k]}" for k in changed)
        return DeployResult(False, f"Refused: the fix changes {details}, which would break the run that is going. "
                                   "Undo that part of the change and deploy again.")
    if not upload:
        return DeployResult(True, "Dry run: the tests and the settings guard passed; nothing was uploaded.")
    head = run(["git", "rev-parse", "HEAD"])[1].strip()
    code, diff = run(["git", "diff", "--name-only", f"{state.code_commit}..HEAD"])
    nova_changed = code != 0 or any(line.startswith("src/nova/") for line in diff.splitlines())
    wheel_dir = Path(repo) / "out" / "dist"
    (wheel_dir / WHEEL).unlink(missing_ok=True)
    for command in ([python, "-m", "pip", "wheel", ".", "--no-deps", "-w", str(wheel_dir), "-q"],
                    [python, "-m", "llmdata.cli", "make-kaggle", "--username", settings.username, "--wheel",
                     str(wheel_dir / WHEEL), "--out", str(Path(repo) / "out" / "kaggle"), "--model-name", "Nova",
                     "--creator-name", "Anindya"]):
        code, out = run(command)
        if code != 0:
            return DeployResult(False, f"Building the code package failed:\n\n```\n{out[-2000:]}\n```")
    dataset = Path(repo) / "out" / "kaggle" / "code-dataset"
    size = (dataset / WHEEL).stat().st_size
    before = kaggle.dataset_file(CODE_DATASET, WHEEL)
    kaggle.dataset_version(dataset, f"autopilot deploy {head[:7]}")
    deadline = clock() + timeout_seconds
    while clock() < deadline:
        served = kaggle.dataset_file(CODE_DATASET, WHEEL)
        if served is not None and served[0] == size and served != before:
            return DeployResult(True, f"Deployed {head[:7]} ({size:,} bytes).", head, nova_changed)
        sleep(poll_seconds)
    return DeployResult(False, "Kaggle did not serve the new code package in time; nothing was resumed. "
                               "Run the deploy again later.")


HELD_FOR_REVIEW = {  # what the owner can press for a session held for review, per loop
    "nova": (" The session that caused this pause is still held for your review. Choose "
             "**pretraining-continue** to accept it, or **pretraining-roll-back-one** / "
             "**pretraining-retry-new-data** to train it again, now with the fixed code."),
    "chat": (" The fine-tuning session that caused this pause is still held for your review. Choose "
             "**fine-tuning-continue** to accept it and go on with the fixed code."),
}


def run_deploy(state: State, which: str, settings: Settings, kaggle: Kaggle, notifier: Notifier, now: datetime,
               repo: Path, python: str, run: Runner = subprocess_runner, **kwargs) -> State:
    result = build_and_upload(state, settings, kaggle, run, repo, python, upload=not settings.dry_run, **kwargs)
    if not result.ok:
        notifier.notice(Notice("alert", f"Deploy for {which} failed",
                               result.message + "\n\nThe paused loop stays paused; everything else continues.",
                               f"deploy-{which}"))
        return state.with_history(now, "owner", f"deploy {which} failed")
    if settings.dry_run:
        return state.with_history(now, "owner", f"deploy {which}: {result.message}")
    for name in LOOPS_OF[which]:
        loop = state.loop(name)
        if name == "chat" and loop.stage in NOT_STARTED:
            continue
        probe = loop.probe or name in PROBED
        if loop.candidate is not None:  # a session held for review: the owner decides how to go on
            if loop.alert_issue is not None:
                notifier.comment(loop.alert_issue, result.message + HELD_FOR_REVIEW[name])
            state = state.with_loop(name, replace(loop, probe=probe))
            continue
        if loop.alert_issue is not None:
            notifier.close(loop.alert_issue, result.message)
        state = state.with_loop(name, replace(continue_loop(loop), probe=probe, alert_issue=None))
    if result.nova_changed and which != "pretraining":  # Nova's code changed: its loops' next sessions are probes
        state = state.with_loop("nova", replace(state.loop("nova"), probe=True))
        if state.loop("chat").stage not in NOT_STARTED:
            state = state.with_loop("chat", replace(state.loop("chat"), probe=True))
    return replace(state, code_commit=result.commit).with_history(now, "owner", f"deploy {which}: {result.message}")
