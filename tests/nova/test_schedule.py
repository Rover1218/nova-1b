from __future__ import annotations

import pytest

from nova.config import Phase, TrainConfig
from nova.schedule import learning_rate


@pytest.mark.parametrize(("step", "expected"), [
    (0, 3e-4 / 2_000),       # first warm-up step
    (1_999, 3e-4),           # end of warm-up
    (30_000, 3e-4),          # stable
    (55_000, 3e-4),          # decay starts at the last phase
    (60_000, 1.5e-4),        # halfway through the decay
    (65_000, 0.0),           # end
])
def test_wsd_schedule(step, expected):
    assert float(learning_rate(TrainConfig(), step)) == pytest.approx(expected, rel=1e-5, abs=1e-12)


def test_single_phase_run_never_decays():
    cfg = TrainConfig(total_steps=100, warmup_steps=10, phases=(Phase("only", 0, 16, 8, {"code": 1.0}),))
    assert float(learning_rate(cfg, 99)) == pytest.approx(cfg.peak_lr)
