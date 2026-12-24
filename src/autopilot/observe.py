"""Facts from a finished Kaggle session, read from its small output files (never the big ones)."""
from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean


@dataclass(frozen=True)
class LogEntry:
    time: float
    stream: str
    data: str


def read_kaggle_log(path: Path) -> list[LogEntry]:
    """Kaggle's log is a JSON array of {stream_name, time, data}; an unreadable file gives no entries."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    return [LogEntry(float(e.get("time", 0.0)), str(e.get("stream_name", "")), str(e.get("data", "")))
            for e in raw if isinstance(e, dict)]


def find_one(folder: Path, pattern: str) -> Path | None:
    found = sorted(Path(folder).rglob(pattern))
    return found[0] if found else None


def session_log(folder: Path) -> list[LogEntry]:
    path = find_one(folder, "*.log")
    return [] if path is None else read_kaggle_log(path)


def log_hours(entries: Sequence[LogEntry]) -> float:
    """How long the session ran: the time of its last log line."""
    return max((e.time for e in entries), default=0.0) / 3600


def last_json_line(entries: Sequence[LogEntry], key: str) -> dict | None:
    """The last JSON object printed on a line of its own that has ``key`` (our commands print results so)."""
    for entry in reversed(entries):
        for line in reversed(entry.data.splitlines()):
            text = line.strip()
            if not (text.startswith("{") and key in text):
                continue
            try:
                value = json.loads(text)
            except ValueError:
                continue
            if isinstance(value, dict) and key in value:
                return value
    return None


@dataclass(frozen=True)
class NovaSession:
    start_step: int
    end_step: int
    stop_reason: str
    saved: bool
    config_hash: str
    data_offset: int
    hours: float
    mean_loss: float | None
    last_val: float | None
    phases: tuple[str, ...]
    best: dict | None = None  # fine-tuning: {"step", "val_loss"} of nova-chat-best
    val_curve: tuple[tuple[int, float], ...] = ()  # (step, mean validation loss) of the whole run so far

    @property
    def steps(self) -> int:
        return self.end_step - self.start_step


def nova_session(session: dict, metrics: Sequence[dict]) -> NovaSession:
    """``metrics`` holds earlier sessions' records too (each session copies the file forward); keep this one's."""
    start, end = int(session["start_step"]), int(session["end_step"])
    mine = [m for m in metrics if start < int(m.get("step", -1)) <= end]
    train = [float(m["loss"]) for m in mine if m.get("kind") == "train" and "loss" in m]
    vals = [m for m in mine if m.get("kind") == "val" and isinstance(m.get("sources"), dict) and m["sources"]]
    last_val = fmean(float(v) for v in vals[-1]["sources"].values()) if vals else None
    phases = tuple(dict.fromkeys(str(m["phase"]) for m in mine if m.get("kind") == "train" and "phase" in m))
    curve = tuple((int(m["step"]), fmean(float(v) for v in m["sources"].values()))
                  for m in metrics if m.get("kind") == "val" and isinstance(m.get("sources"), dict) and m["sources"])
    return NovaSession(start, end, str(session["stop_reason"]), bool(session["saved"]), str(session["config_hash"]),
                       int(session.get("data_offset", 0)), float(session.get("hours", 0.0)),
                       fmean(train) if train else None, last_val, phases, session.get("best"), curve)


def read_nova_output(folder: Path) -> NovaSession | None:
    session_path = find_one(folder, "session.json")
    if session_path is None:
        return None
    metrics_path = find_one(folder, "metrics.jsonl")
    lines = [] if metrics_path is None else metrics_path.read_text(encoding="utf-8").splitlines()
    return nova_session(json.loads(session_path.read_text(encoding="utf-8")),
                        [json.loads(line) for line in lines if line.strip()])


@dataclass(frozen=True)
class GenSession:
    shards_present: int
    generated: int
    stopped: str
    hours: float


def read_gen_output(folder: Path) -> GenSession | None:
    entries = session_log(folder)
    result = last_json_line(entries, "shards_present")
    if result is None:
        return None
    return GenSession(int(result["shards_present"]), int(result["generated"]), str(result["stopped"]),
                      log_hours(entries))


@dataclass(frozen=True)
class CheckReport:
    checked_now: int
    checked_total: int
    raw_total: int
    stopped: str
    hours: float
    rows: dict[str, tuple[int, int]]     # "chat" or "code:<language>" -> (kept, total)
    reasons: dict[str, dict[str, int]]   # same keys -> drop reason -> count
    kept_chars: dict[str, int]           # "code" / "chat" -> characters kept

    def _rate(self, keys: Iterable[str]) -> float | None:
        kept = total = 0
        for key in keys:
            k, t = self.rows[key]
            kept, total = kept + k, total + t
        return kept / total if total else None

    @property
    def chat_kept(self) -> float | None:
        return self._rate(k for k in self.rows if k == "chat")

    @property
    def code_kept(self) -> float | None:
        return self._rate(k for k in self.rows if k.startswith("code:"))

    @property
    def code_share(self) -> float | None:
        total = sum(self.kept_chars.values())
        return self.kept_chars.get("code", 0) / total if total else None

    def languages_below(self, rate: float, min_rows: int) -> list[str]:
        return sorted(key.split(":", 1)[1] for key, (kept, total) in self.rows.items()
                      if key.startswith("code:") and total >= min_rows and kept / total < rate)


def read_check_output(folder: Path) -> CheckReport | None:
    summary_path = find_one(folder, "summary.json")
    entries = session_log(folder)
    result = last_json_line(entries, "remaining")
    if summary_path is None or result is None:
        return None
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    return CheckReport(len(s["checked_shards"]), int(s["checked_total"]), int(s["raw_total"]), str(result["stopped"]),
                       log_hours(entries), {k: (int(v[0]), int(v[1])) for k, v in s["rows"].items()},
                       {k: {r: int(n) for r, n in v.items()} for k, v in s["reasons"].items()},
                       {k: int(v) for k, v in s["kept_chars"].items()})


def read_samples(folder: Path) -> str | None:
    path = find_one(folder, "samples.md")
    return None if path is None else path.read_text(encoding="utf-8")
