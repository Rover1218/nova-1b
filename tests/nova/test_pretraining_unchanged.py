"""Pins today's pretraining: the chat fine-tuning work must not change the running run (71a029af02589d2b)."""
from __future__ import annotations

import hashlib
import json

import pytest

from nova.config import NOVA_1B, NOVA_TINY, TRAIN_PRESETS, config_hash, micro_layout, phase_at
from nova.data import MixtureSampler, discover_sources
from nova.session import SessionOptions, run_session

BATCH_DIGESTS = {0: "33d848df69f7b842", 1: "d043d4486de6e0f7", 11: "7ffc21fab956d805"}
LOSSES = {2: 5.953309059143066, 4: 5.353020668029785, 6: 4.812418460845947}
# Measured 2026-10-17: GitHub's Linux CPU differs from Windows by up to 1.6e-4 (step 6) from rounding alone; code
# that changes the maths moves these numbers by more (a 1% learning-rate change: 9e-4 to 1e-3 at steps 4 and 6).
# Settings changes are caught exactly by the fingerprint test above, not by this tolerance.
REL = 5e-4
VAL_GROUPS_AT_4 = {"code": 5.1046342849731445, "math": 5.268798828125, "textbooks": 5.2460527420043945,
                   "web": 4.989086627960205}


def test_the_pretraining_fingerprints_are_unchanged(tiny_train):
    assert config_hash(NOVA_1B, TRAIN_PRESETS["full"]) == "71a029af02589d2b"
    assert config_hash(NOVA_TINY, tiny_train) == "107e145955eaf0c2"


@pytest.mark.parametrize("step", sorted(BATCH_DIGESTS))
def test_pretraining_batches_are_unchanged(corpus, tiny_train, step):
    sampler = MixtureSampler(discover_sources(corpus), tiny_train.seed, NOVA_TINY.vocab_size)
    phase = phase_at(tiny_train, step)
    batch = sampler.step_batch(phase, step, *micro_layout(tiny_train, phase, 8))
    digest = hashlib.sha256(batch.inputs.tobytes() + batch.targets.tobytes()).hexdigest()[:16]
    assert digest == BATCH_DIGESTS[step]


def test_pretraining_losses_are_unchanged(corpus, tiny_train, tmp_path):
    out = tmp_path / "out"
    run_session(NOVA_TINY, tiny_train, discover_sources(corpus), SessionOptions(out, max_steps=6))
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    losses = {r["step"]: r["loss"] for r in records if r["kind"] == "train"}
    val = next(r for r in records if r["kind"] == "val" and r["step"] == 4)
    assert losses == pytest.approx(LOSSES, rel=REL)
    assert val["groups"] == pytest.approx(VAL_GROUPS_AT_4, rel=REL)
