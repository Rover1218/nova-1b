from __future__ import annotations

from pathlib import Path

from autopilot.buttons import BUTTONS

WORKFLOW = Path(__file__).resolve().parents[2] / "examples" / "autopilot-workflow.yml"


def test_the_drop_down_offers_every_button_and_both_deploys():
    text = WORKFLOW.read_text(encoding="utf-8")
    for name in ("refresh", *BUTTONS, "deploy-pretraining", "deploy-qwen"):
        assert f"          - {name}\n" in text
    assert "secrets.KAGGLE_API_TOKEN" in text and "cancel-in-progress: false" in text


def test_quota_used_elsewhere_can_be_recorded_from_github():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "          - quota-used\n" in text and "inputs.hours" in text
    assert 'quota-used "$HOURS" "$ACCELERATOR"' in text


def test_the_autopilot_install_brings_six_which_kaggle_imports_without_listing_it():
    # kaggle 2.2.4 imports six but does not require it; once nothing else pulled it in (2026-11-01), every
    # hourly run on a fresh GitHub machine failed with "No module named 'six'".
    import tomllib

    pyproject = tomllib.loads((WORKFLOW.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    extra = pyproject["project"]["optional-dependencies"]["autopilot"]
    assert "kaggle==2.2.4" in extra and any(dep.split(">")[0].split("=")[0] == "six" for dep in extra)
