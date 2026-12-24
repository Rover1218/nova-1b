from __future__ import annotations

import os
import stat

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nova.checkpoint import (checkpoint_dir, export_params, find_latest_checkpoint, load_params, read_meta,
                             restore_any, restore_checkpoint, save_checkpoint)
from nova.config import NOVA_TINY, TrainConfig
from nova.train import abstract_state, init_state, make_mesh
from tests.nova.helpers import TINY_TRAIN


def _state():
    return init_state(NOVA_TINY, TrainConfig(), make_mesh())


def test_save_then_restore_gives_identical_sharded_state(tmp_path):
    state = _state()
    save_checkpoint(checkpoint_dir(tmp_path, 0), state, "hash-1")
    restored = restore_checkpoint(checkpoint_dir(tmp_path, 0), abstract_state(NOVA_TINY, TrainConfig(), make_mesh()),
                                  "hash-1")
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), state, restored))
    assert restored["params"]["embed"].sharding == state["params"]["embed"].sharding


def test_saving_never_renames_a_temporary_folder(tmp_path, monkeypatch):
    # On Windows a folder rename fails at random ("Access is denied") while antivirus holds a new file open
    def refuse(src, dst):
        raise PermissionError(f"[WinError 5] Access is denied: {src!r} -> {dst!r}")

    monkeypatch.setattr(os, "rename", refuse)
    save_checkpoint(checkpoint_dir(tmp_path, 0), _state(), "h")
    export_params(tmp_path / "export", _state()["params"])
    assert find_latest_checkpoint(tmp_path) == checkpoint_dir(tmp_path, 0)


def test_latest_checkpoint_is_the_highest_finished_step(tmp_path):
    state = _state()
    save_checkpoint(checkpoint_dir(tmp_path / "job-a", 0), state, "h")
    save_checkpoint(checkpoint_dir(tmp_path / "job-b", 7), {**state, "step": jnp.asarray(7, jnp.int32)}, "h")
    unfinished = checkpoint_dir(tmp_path / "job-a", 99)
    unfinished.mkdir(parents=True)  # no meta.json: an interrupted save
    assert find_latest_checkpoint(tmp_path) == checkpoint_dir(tmp_path / "job-b", 7)


def test_no_checkpoint_gives_none(tmp_path):
    assert find_latest_checkpoint(tmp_path) is None


def test_restore_refuses_a_different_config(tmp_path):
    save_checkpoint(checkpoint_dir(tmp_path, 0), _state(), "hash-1")
    with pytest.raises(ValueError, match="refusing to resume"):
        restore_checkpoint(checkpoint_dir(tmp_path, 0), _state(), "hash-2")


def test_bf16_export_round_trips(tmp_path):
    params = _state()["params"]
    export_params(tmp_path / "export", params)
    target = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, jnp.bfloat16, sharding=x.sharding), params)
    loaded = load_params(tmp_path / "export", target)
    assert loaded["embed"].dtype == jnp.bfloat16
    np.testing.assert_array_equal(np.asarray(loaded["embed"]), np.asarray(params["embed"].astype(jnp.bfloat16)))


def test_latest_checkpoint_can_be_limited_to_one_config(tmp_path):
    state = _state()
    save_checkpoint(checkpoint_dir(tmp_path / "ours", 3), {**state, "step": jnp.asarray(3, jnp.int32)}, "ours")
    save_checkpoint(checkpoint_dir(tmp_path / "trial", 9), {**state, "step": jnp.asarray(9, jnp.int32)}, "trial")
    assert find_latest_checkpoint(tmp_path, "ours") == checkpoint_dir(tmp_path / "ours", 3)
    assert find_latest_checkpoint(tmp_path, "missing") is None


def test_restore_works_from_read_only_files(tmp_path):  # Kaggle mounts attached job outputs read-only
    state = _state()
    save_checkpoint(checkpoint_dir(tmp_path, 0), state, "h")
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    for path in files:
        path.chmod(stat.S_IREAD)
    try:
        target = abstract_state(NOVA_TINY, TrainConfig(), make_mesh())
        restored = restore_checkpoint(checkpoint_dir(tmp_path, 0), target, "h")
    finally:
        for path in files:
            path.chmod(stat.S_IREAD | stat.S_IWRITE)
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), state, restored))


def test_meta_records_the_data_offset(tmp_path):
    save_checkpoint(checkpoint_dir(tmp_path, 0), _state(), "h", data_offset=3)
    assert read_meta(checkpoint_dir(tmp_path, 0))["data_offset"] == 3


def test_restore_any_reads_a_checkpoint_of_another_config(tmp_path):
    mesh = make_mesh()
    state = init_state(NOVA_TINY, TINY_TRAIN, mesh)
    save_checkpoint(tmp_path / "ck", state, "aaaa", init_from={"step": 7, "mode": "weights"})
    target = abstract_state(NOVA_TINY, TINY_TRAIN, mesh)
    with pytest.raises(ValueError, match="refusing"):
        restore_checkpoint(tmp_path / "ck", target, "bbbb")
    restored = restore_any(tmp_path / "ck", target)
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(jnp.array_equal(a, b)), restored, state))
    assert read_meta(tmp_path / "ck")["init_from"] == {"step": 7, "mode": "weights"}
