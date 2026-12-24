"""Nova tests run on the CPU with 8 simulated devices, so sharding code runs as it would on a TPU v5e-8."""
from __future__ import annotations

import os

_FLAG = "--xla_force_host_platform_device_count=8"
if _FLAG not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {_FLAG}".strip()
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402  (must come after XLA_FLAGS is set)
import pytest  # noqa: E402

from tests.nova.helpers import TINY_CHAT, TINY_TRAIN, write_tiny_chat_data, write_tiny_corpus  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def eight_devices() -> None:
    assert len(jax.devices()) == 8, "XLA_FLAGS was set after JAX started; run the nova tests in a fresh process"


@pytest.fixture
def corpus(tmp_path):
    """A fake /kaggle/input: two chunk manifests (web split across them) with learnable token streams."""
    return write_tiny_corpus(tmp_path / "input")


@pytest.fixture
def tiny_train():
    return TINY_TRAIN


@pytest.fixture
def chat_data(tmp_path):
    """A fake /kaggle/input with chat datasets sft (160 + 8 validation) and sft-qwen (40 + 4 validation)."""
    return write_tiny_chat_data(tmp_path / "input")


@pytest.fixture
def tiny_chat():
    return TINY_CHAT
