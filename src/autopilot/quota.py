"""Weekly Kaggle quota: hours charged per accelerator, and whether a session still fits."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from autopilot.config import QuotaSettings

WEEK = timedelta(days=7)


@dataclass(frozen=True)
class Charge:
    accelerator: str  # "gpu" or "tpu"
    start: datetime   # UTC
    hours: float


def week_start(now: datetime, quota: QuotaSettings) -> datetime:
    now = now.astimezone(timezone.utc)
    candidate = now.replace(hour=quota.reset_hour_utc, minute=0, second=0, microsecond=0)
    candidate -= timedelta(days=(candidate.weekday() - quota.reset_weekday) % 7)
    return candidate if candidate <= now else candidate - WEEK


def used_hours(charges: Iterable[Charge], accelerator: str, now: datetime, quota: QuotaSettings) -> float:
    begin = week_start(now, quota)
    end = begin + WEEK
    total = 0.0
    for charge in charges:
        if charge.accelerator != accelerator:
            continue
        stop = charge.start + timedelta(hours=charge.hours)
        total += max((min(stop, end) - max(charge.start, begin)).total_seconds() / 3600, 0.0)
    return total


def spare_hours(charges: Iterable[Charge], accelerator: str, now: datetime, quota: QuotaSettings) -> float:
    """Hours a new session may still use this week, keeping the safety margin."""
    limit = quota.gpu_hours if accelerator == "gpu" else quota.tpu_hours
    return limit - used_hours(charges, accelerator, now, quota) - quota.margin_hours


def fits(charges: Iterable[Charge], accelerator: str, hours: float, now: datetime, quota: QuotaSettings) -> bool:
    return hours <= spare_hours(charges, accelerator, now, quota) + 1e-9
