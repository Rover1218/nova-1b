"""Orbax checkpoints of the full training state, discovery of the newest one, and the bf16 parameter export."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp

META_FILE = "meta.json"
STATE_DIR = "state"
EXPORT_DIR = "nova-params-bf16"


def _checkpointer() -> ocp.StandardCheckpointer:
    """Write in place and mark completion with a commit file, rather than renaming a temporary folder:
    on Windows that rename fails at random while antivirus or indexing holds a new file open."""
    return ocp.StandardCheckpointer(temporary_path_class=ocp.path.atomicity.CommitFileTemporaryPath)


def checkpoint_dir(out_dir: Path, step: int) -> Path:
    return Path(out_dir) / "ckpt" / f"step_{step:08d}"


def save_checkpoint(directory: Path, state: dict, config_hash: str, data_offset: int = 0,
                    init_from: Mapping | None = None, chat_data: Sequence[str] = ()) -> None:
    """Write the state, then meta.json last: a directory without meta.json is an unfinished save.
    ``init_from`` records where a run started with --init-from took its weights from; ``chat_data`` the chat
    datasets a fine-tuning checkpoint was trained on (a later session ignores datasets attached after that)."""
    directory = Path(directory).absolute()
    checkpointer = _checkpointer()
    checkpointer.save(directory / STATE_DIR, state)
    checkpointer.wait_until_finished()
    meta = {"step": int(state["step"]), "config_hash": config_hash, "data_offset": data_offset,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if init_from is not None:
        meta["init_from"] = dict(init_from)
    if chat_data:
        meta["chat_data"] = list(chat_data)
    (directory / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_meta(directory: Path) -> dict:
    """The meta.json of a finished checkpoint: step, config_hash, data_offset (0 if absent) and saved_at."""
    meta = json.loads((Path(directory) / META_FILE).read_text(encoding="utf-8"))
    return {"data_offset": 0, **meta}


def find_latest_checkpoint(root: Path, config_hash: str | None = None) -> Path | None:
    """The finished checkpoint with the highest step under ``root`` (only ``config_hash``'s, if given)."""
    found = []
    for meta_path in Path(root).glob(f"**/ckpt/step_*/{META_FILE}"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if config_hash is None or meta["config_hash"] == config_hash:
            found.append((int(meta["step"]), meta_path.parent))
    return max(found)[1] if found else None


def restore_checkpoint(directory: Path, target: dict, config_hash: str) -> dict:
    """Restore into ``target`` (arrays or ShapeDtypeStructs that carry the wanted shardings)."""
    directory = Path(directory).absolute()
    meta = read_meta(directory)
    if meta["config_hash"] != config_hash:
        raise ValueError(f"checkpoint {directory} was saved with config {meta['config_hash']}, but this run's "
                         f"config is {config_hash}; refusing to resume a different training run")
    return restore_any(directory, target)


def restore_any(directory: Path, target: dict) -> dict:
    """Restore whichever run saved this checkpoint, without the config check: only for --init-from."""
    return _checkpointer().restore(Path(directory).absolute() / STATE_DIR, _abstract(target))


def export_params(directory: Path, params: dict) -> None:
    """Parameters only, in bfloat16 (about 2 GB for Nova-1B): for sampling and chatting, not for resuming."""
    checkpointer = _checkpointer()
    checkpointer.save(Path(directory).absolute(), jax.tree.map(lambda x: x.astype(jnp.bfloat16), params))
    checkpointer.wait_until_finished()


def load_params(directory: Path, target: dict) -> dict:
    """Load parameters saved by ``export_params``; ``target`` gives shapes, dtypes and shardings."""
    return _checkpointer().restore(Path(directory).absolute(), _abstract(target))


def _abstract(tree: dict) -> dict:
    return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=getattr(x, "sharding", None)), tree)
