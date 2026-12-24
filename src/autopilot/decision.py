"""What a rule decides: the loop's new state, messages for the owner, and one line for the history."""
from __future__ import annotations

from dataclasses import dataclass, replace

from autopilot.state import LoopState


@dataclass(frozen=True)
class Notice:
    level: str                 # "alert" (needs the owner), "warning" (no action needed), "milestone"
    title: str
    body: str
    button: str | None = None  # the Run-workflow action the owner should pick


@dataclass(frozen=True)
class Decision:
    loop: LoopState
    notices: tuple[Notice, ...] = ()
    note: str = ""


def continue_loop(loop: LoopState) -> LoopState:
    """'Continue' after a pause: push what the pause held back, accepting a session held for review."""
    if loop.stage != "paused" or loop.resume is None:
        return loop
    accepted = loop.candidate is not None
    return replace(loop, stage="ready", pending=loop.resume, resume=None, reason=None, failures=0, unhealthy=0,
                   stop_after=None, candidate=None, last=loop.candidate if accepted else loop.last,
                   before_last=loop.last if accepted else loop.before_last)
