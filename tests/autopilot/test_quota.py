from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from autopilot.config import QuotaSettings
from autopilot.quota import Charge, fits, used_hours, week_start

Q = QuotaSettings(gpu_hours=30, tpu_hours=20, margin_hours=1, reset_weekday=5, reset_hour_utc=0)
UTC = timezone.utc


@pytest.mark.parametrize(("now", "start"), [
    (datetime(2026, 10, 15, 15, 0, tzinfo=UTC), datetime(2026, 10, 10, tzinfo=UTC)),  # Thursday
    (datetime(2026, 10, 17, 0, 0, tzinfo=UTC), datetime(2026, 10, 17, tzinfo=UTC)),   # the reset itself
    (datetime(2026, 10, 16, 23, 59, tzinfo=UTC), datetime(2026, 10, 10, tzinfo=UTC)),  # a minute before
])
def test_the_quota_week_starts_on_saturday_midnight_utc(now, start):
    assert week_start(now, Q) == start


def test_a_session_across_the_reset_is_split():
    charge = Charge("tpu", datetime(2026, 10, 16, 20, 0, tzinfo=UTC), 8.0)  # Friday 20:00 → Saturday 04:00
    assert used_hours([charge], "tpu", datetime(2026, 10, 16, 23, 0, tzinfo=UTC), Q) == pytest.approx(4.0)
    assert used_hours([charge], "tpu", datetime(2026, 10, 17, 5, 0, tzinfo=UTC), Q) == pytest.approx(4.0)
    assert used_hours([charge], "gpu", datetime(2026, 10, 17, 5, 0, tzinfo=UTC), Q) == 0.0


def test_a_session_is_started_only_if_it_fits_with_the_margin():
    now = datetime(2026, 10, 14, 12, 0, tzinfo=UTC)
    used = [Charge("tpu", now - timedelta(hours=10), 10.5)]
    assert not fits(used, "tpu", 8.75, now, Q)  # 10.5 + 8.75 + 1 = 20.25: over the 20 h quota
    assert fits([Charge("tpu", now - timedelta(hours=10), 10.25)], "tpu", 8.75, now, Q)  # exactly 20.0 is allowed
    assert fits(used, "gpu", 8.5, now, Q)
