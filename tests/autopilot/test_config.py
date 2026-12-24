from __future__ import annotations

from pathlib import Path

import pytest

from autopilot.config import load_settings

ROOT = Path(__file__).resolve().parents[2]


def test_the_repo_settings_load_and_match_the_running_runs():
    s = load_settings(ROOT / "autopilot.toml")
    assert s.username == "your-kaggle-name"
    assert s.qwen.total == 168_500 and s.qwen.shards == 337 and s.qwen.text_only
    assert s.qwen.teacher == "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    assert s.nova.config_hash == "71a029af02589d2b" and s.nova.total_steps == 65_000
    assert (s.quota.gpu_hours, s.quota.tpu_hours, s.quota.reset_weekday, s.quota.reset_hour_utc) == (30, 20, 5, 0)


def _variant(tmp_path: Path, old: str, new: str) -> Path:
    text = (ROOT / "autopilot.toml").read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "autopilot.toml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


def test_a_missing_setting_is_reported(tmp_path):
    with pytest.raises(ValueError, match="missing or unknown setting"):
        load_settings(_variant(tmp_path, "total_steps = 65000\n", ""))


@pytest.mark.parametrize(("old", "new", "match"), [
    ('username = "your-kaggle-name"', 'username = "a/b"', "username"),
    ("reset_weekday = 5", "reset_weekday = 9", "reset_weekday"),
    ("code_kept_min = 0.20", "code_kept_min = 0.70", "ranges"),
    ("min_steps_pause = 300", "min_steps_pause = 2000", "min_steps_pause"),
])
def test_impossible_settings_are_refused(tmp_path, old, new, match):
    with pytest.raises(ValueError, match=match):
        load_settings(_variant(tmp_path, old, new))
