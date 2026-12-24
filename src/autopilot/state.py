"""Autopilot's notebook (state.json): what each loop is doing, quota charges and a history of actions."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

from autopilot.quota import Charge

LOOPS = ("nova", "qwen_write", "qwen_check", "qwen_final", "chat")
HISTORY_LIMIT = 300
CHARGES_LIMIT = 100


@dataclass(frozen=True)
class Pending:
    folder: str                 # job folder to push, e.g. "nova-train-a"
    variant: str = "normal"     # "normal", "probe" (short test after a deploy) or "fill" (uses the week's last hours)
    data_offset: int | None = None
    hours: float | None = None  # a fill session's length (training time budget or Qwen --hours)


@dataclass(frozen=True)
class LoopState:
    stage: str = "idle"              # idle | ready | waiting | hold | paused | finished
    job: str | None = None           # Kaggle slug of the last pushed job
    folder: str | None = None        # the folder it was pushed from
    version: int | None = None
    pushed_at: str | None = None
    pushed_code: str = ""            # the deployed code commit the session was pushed with ("" if unknown)
    variant: str = "normal"
    pending: Pending | None = None   # what to push while ready
    resume: Pending | None = None    # what "Continue" pushes after a pause or hold
    failures: int = 0                # Kaggle errors in a row
    unhealthy: int = 0               # nan/spike stops in a row
    probe: bool = False              # the next session of this loop is a short probe
    reason: str | None = None
    alert_issue: int | None = None
    last: dict | None = None         # facts of the last accepted session
    before_last: dict | None = None
    candidate: dict | None = None    # facts of a session held for the owner's review
    stop_after: str | None = None    # writing: pause ("reason") or finish ("finish") when the running session ends
    notes: tuple[str, ...] = ()      # one-time warnings already sent


@dataclass(frozen=True)
class State:
    loops: dict[str, LoopState]
    charges: tuple[Charge, ...] = ()
    identity: dict[str, str] = field(default_factory=dict)
    code_commit: str = ""
    status_issue: int | None = None
    last_summary_week: str | None = None
    approved_qwen: bool = False
    kaggle_failures: int = 0
    kaggle_issue: int | None = None      # the open "Kaggle has not answered" warning, closed when Kaggle answers again
    history: tuple[dict, ...] = ()
    chat_mix: tuple[str, ...] = ()       # --mix items for every fine-tuning session (empty: the preset)
    nova_finish: dict | None = None      # Finish early: from_step, total_steps, anneal_start, config_hash

    def loop(self, name: str) -> LoopState:
        return self.loops.get(name, LoopState())

    def with_loop(self, name: str, loop: LoopState) -> State:
        return replace(self, loops={**self.loops, name: loop})

    def with_history(self, now: datetime, loop: str, text: str) -> State:
        entry = {"at": now.isoformat(timespec="minutes"), "loop": loop, "text": text}
        return replace(self, history=(*self.history, entry)[-HISTORY_LIMIT:])


def _pending(data: dict | None) -> Pending | None:
    return None if data is None else Pending(**data)


def _loop(data: dict) -> LoopState:
    return LoopState(**{**data, "pending": _pending(data.get("pending")), "resume": _pending(data.get("resume")),
                        "notes": tuple(data.get("notes", ()))})


def state_to_json(state: State) -> str:
    data = {
        "loops": {name: asdict(loop) for name, loop in state.loops.items()},
        "charges": [{"accelerator": c.accelerator, "start": c.start.isoformat(), "hours": c.hours}
                    for c in state.charges[-CHARGES_LIMIT:]],
        "identity": dict(state.identity), "code_commit": state.code_commit, "status_issue": state.status_issue,
        "last_summary_week": state.last_summary_week, "approved_qwen": state.approved_qwen,
        "kaggle_failures": state.kaggle_failures, "kaggle_issue": state.kaggle_issue, "history": list(state.history),
        "chat_mix": list(state.chat_mix), "nova_finish": state.nova_finish,
    }
    return json.dumps(data, indent=2, sort_keys=True)


def state_from_json(text: str) -> State:
    data = json.loads(text)
    return State(loops={name: _loop(loop) for name, loop in data["loops"].items()},
                 charges=tuple(Charge(c["accelerator"], datetime.fromisoformat(c["start"]), float(c["hours"]))
                               for c in data.get("charges", [])),
                 identity=dict(data.get("identity", {})), code_commit=data.get("code_commit", ""),
                 status_issue=data.get("status_issue"), last_summary_week=data.get("last_summary_week"),
                 approved_qwen=bool(data.get("approved_qwen", False)),
                 kaggle_failures=int(data.get("kaggle_failures", 0)), kaggle_issue=data.get("kaggle_issue"),
                 history=tuple(data.get("history", [])),
                 chat_mix=tuple(data.get("chat_mix", ())), nova_finish=data.get("nova_finish"))


def load_state(path: Path) -> State:
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} does not exist; create it with `python -m autopilot init`")
    return state_from_json(Path(path).read_text(encoding="utf-8"))


def save_state(path: Path, state: State) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    partial = Path(path).with_suffix(".partial")
    partial.write_text(state_to_json(state) + "\n", encoding="utf-8")
    partial.replace(path)
