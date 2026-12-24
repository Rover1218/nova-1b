"""Autopilot settings, read from autopilot.toml at the repo root."""
from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path("autopilot.toml")


@dataclass(frozen=True)
class QuotaSettings:
    gpu_hours: float
    tpu_hours: float
    margin_hours: float
    reset_weekday: int
    reset_hour_utc: int
    fill_in: bool = True


@dataclass(frozen=True)
class QwenSettings:
    teacher: str
    candidates: tuple[str, ...]
    total: int
    shard_size: int
    text_only: bool
    session_hours: float
    probe_session_hours: float
    probe_hours_arg: float
    fill_min_hours: float
    fill_overhead_hours: float
    chat_kept_min: float
    code_kept_min: float
    code_kept_max: float
    code_share_min: float
    code_share_max: float
    language_kept_min: float
    language_min_rows: int

    @property
    def shards(self) -> int:
        return math.ceil(self.total / self.shard_size)


@dataclass(frozen=True)
class NovaSettings:
    config_hash: str
    total_steps: int
    session_hours: float
    probe_budget_hours: float
    probe_session_hours: float
    fill_min_hours: float
    fill_overhead_hours: float
    min_steps_warn: int
    min_steps_pause: int
    min_steps_probe: int
    loss_rise: float
    val_rise: float


@dataclass(frozen=True)
class Settings:
    username: str
    dry_run: bool
    weekly_summary: bool
    quota: QuotaSettings
    qwen: QwenSettings
    nova: NovaSettings


def load_settings(path: Path = DEFAULT_PATH) -> Settings:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    try:
        qwen = {**data["qwen"], "candidates": tuple(data["qwen"]["candidates"])}
        settings = Settings(data["username"], bool(data["dry_run"]), bool(data["weekly_summary"]),
                            QuotaSettings(**data["quota"]), QwenSettings(**qwen), NovaSettings(**data["nova"]))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: missing or unknown setting ({exc})") from exc
    _validate(settings)
    return settings


def _validate(s: Settings) -> None:
    if not s.username or "/" in s.username:
        raise ValueError("username must be the Kaggle username")
    if not 0 <= s.quota.reset_weekday <= 6 or not 0 <= s.quota.reset_hour_utc <= 23:
        raise ValueError("reset_weekday must be 0-6 and reset_hour_utc 0-23")
    q = s.qwen
    if "@" not in q.teacher or q.total <= 0 or q.shard_size <= 0:
        raise ValueError("qwen: teacher must be MODEL@REVISION and total and shard_size positive")
    if not (0 <= q.code_kept_min < q.code_kept_max <= 1 and 0 <= q.code_share_min < q.code_share_max <= 1):
        raise ValueError("qwen: kept and share ranges must satisfy 0 <= min < max <= 1")
    if s.nova.min_steps_pause >= s.nova.min_steps_warn:
        raise ValueError("nova: min_steps_pause must be below min_steps_warn")
    for name, loop in (("qwen", s.qwen), ("nova", s.nova)):
        if not 0 <= loop.fill_overhead_hours < loop.fill_min_hours:
            raise ValueError(f"{name}: fill_overhead_hours must be below fill_min_hours")
