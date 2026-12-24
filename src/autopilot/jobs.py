"""Job folders, regenerated from autopilot.toml with the project's own generators before every push."""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from autopilot.config import Settings
from autopilot.state import Pending
from llmdata.distill.kaggle import write_distill_bundle
from nova.kaggle import write_chat_bundle, write_train_bundle

NOVA_OVERRIDES = ("--model", "nova-1b", "--preset", "full")  # what `nova make-kaggle-train` passes by default
CHAT_PREFIX = "nova-chat-"
_PAIRS = (("nova-train-a", "nova-train-b"), ("llm-distill-gen-a", "llm-distill-gen-b"),
          ("llm-distill-verify-a", "llm-distill-verify-b"), ("nova-chat-a", "nova-chat-b"))
PARTNERS = {**{a: b for a, b in _PAIRS}, **{b: a for a, b in _PAIRS}}


@dataclass(frozen=True)
class RunOptions:
    """What a session's command needs beyond its folder: the owner's choices, kept in state.json."""

    init_source: str | None = None       # fine-tuning: the pretraining job whose output holds the final checkpoint
    chat_mix: tuple[str, ...] = ()       # fine-tuning: --mix items (empty keeps the preset)
    nova_finish: Mapping | None = None   # pretraining after Finish early: total_steps and anneal_start


def partners(slug: str) -> tuple[str, ...]:
    """The ping-pong partner of a job slug (none for single jobs such as llm-sft-qwen)."""
    return (PARTNERS[slug],) if slug in PARTNERS else ()


def accelerator(folder: str) -> str | None:
    if folder.startswith("nova-"):
        return "tpu"
    if folder.startswith("llm-distill-gen-"):
        return "gpu"
    return None


def session_hours(pending: Pending, settings: Settings) -> float:
    """Quota hours the session will use."""
    loop = settings.nova if pending.folder.startswith("nova-") else settings.qwen
    if pending.variant == "fill" and pending.hours is not None:
        return pending.hours + loop.fill_overhead_hours
    return loop.probe_session_hours if pending.variant == "probe" else loop.session_hours


def _budget(pending: Pending, settings: Settings) -> list[str]:
    """The training time budget of a probe or fill-in session (pretraining and fine-tuning alike)."""
    if pending.variant == "probe":
        return ["--time-budget-hours", str(settings.nova.probe_budget_hours)]
    if pending.variant == "fill" and pending.hours is not None:
        return ["--time-budget-hours", str(pending.hours)]
    return []


def prepare(pending: Pending, settings: Settings, root: Path, options: RunOptions = RunOptions()) -> Path:
    """Write every job folder of ``pending``'s variant under ``root``; return the one to push."""
    out = Path(root) / pending.variant / ("base" if pending.data_offset is None else f"offset-{pending.data_offset}")
    if pending.folder.startswith(CHAT_PREFIX):
        folder = _prepare_chat(pending, settings, out, options)
    elif pending.folder.startswith("nova-"):
        folder = _prepare_nova(pending, settings, out, options)
    else:
        q = settings.qwen
        qwen_options = ["--total", str(q.total), *(["--text-only"] if q.text_only else [])]
        if pending.variant == "probe":
            qwen_options += ["--hours", str(q.probe_hours_arg)]
        elif pending.variant == "fill" and pending.hours is not None:
            qwen_options += ["--hours", str(pending.hours)]
        write_distill_bundle(settings.username, out / "distill", list(q.candidates), q.teacher, qwen_options)
        folder = out / "distill" / "kernels" / pending.folder
    if not (folder / "kernel-metadata.json").is_file():
        raise ValueError(f"no job folder {pending.folder!r} was generated")
    return folder


def _prepare_nova(pending: Pending, settings: Settings, out: Path, options: RunOptions) -> Path:
    overrides = [*NOVA_OVERRIDES, *_budget(pending, settings)]
    train_args = [] if pending.data_offset is None else ["--data-offset", str(pending.data_offset)]
    if options.nova_finish is not None:  # Finish early: a shorter config that continues from the last checkpoint
        overrides += ["--total-steps", str(options.nova_finish["total_steps"]),
                      "--anneal-start", str(options.nova_finish["anneal_start"])]
        train_args += ["--init-from", "/kaggle/input", "--init-mode", "full"]
    write_train_bundle(settings.username, out / "nova", overrides, train_args)
    return out / "nova" / "kernels" / pending.folder


def _prepare_chat(pending: Pending, settings: Settings, out: Path, options: RunOptions) -> Path:
    if options.init_source is None:
        raise ValueError("fine-tuning needs the pretraining job that holds the final checkpoint")
    overrides = [*(item for value in options.chat_mix for item in ("--mix", value)), *_budget(pending, settings)]
    if pending.data_offset is not None:
        overrides += ["--data-offset", str(pending.data_offset)]
    write_chat_bundle(settings.username, out / "chat", options.init_source, overrides)
    return out / "chat" / "kernels" / pending.folder


def slug_of(folder: Path) -> str:
    return json.loads((Path(folder) / "kernel-metadata.json").read_text(encoding="utf-8"))["id"].split("/")[1]
