"""Test doubles: a Kaggle that serves prepared outputs, a notifier that records, and output builders."""
from __future__ import annotations

import json
import re
from pathlib import Path

from autopilot.kaggle_io import KaggleError


class FakeKaggle:
    def __init__(self) -> None:
        self.statuses: dict[str, str] = {}
        self.outputs: dict[str, dict[str, str]] = {}  # slug -> {relative file path: text}
        self.pushed: list[tuple[str, Path]] = []
        self.versions: dict[str, int] = {}
        self.fail_push: set[str] = set()
        self.fail_download: set[str] = set()
        self.dataset_files: list[tuple[int, str] | None] = []
        self.dataset_versions: list[Path] = []

    def status(self, slug: str) -> str:
        return self.statuses.get(slug, "unknown")

    def push(self, folder: Path) -> int:
        slug = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))["id"].split("/")[1]
        if slug in self.fail_push:
            raise KaggleError(f"push of {slug} failed")
        self.pushed.append((slug, folder))
        self.versions[slug] = self.versions.get(slug, 0) + 1
        self.statuses[slug] = "queued"
        return self.versions[slug]

    def download(self, slug: str, dest: Path, pattern: str) -> list[Path]:
        if slug in self.fail_download:
            raise KaggleError(f"no output for {slug}")
        written = []
        for rel, text in self.outputs.get(slug, {}).items():
            if re.search(pattern, rel):
                path = Path(dest) / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                written.append(path)
        return sorted(written)

    def dataset_version(self, folder: Path, message: str) -> None:
        self.dataset_versions.append(folder)

    def dataset_file(self, dataset: str, name: str) -> tuple[int, str] | None:
        return self.dataset_files.pop(0) if self.dataset_files else None


class FakeNotifier:
    def __init__(self) -> None:
        self.notices, self.bodies, self.comments, self.closed = [], [], [], []

    def notice(self, notice):
        self.notices.append(notice)
        return 100 + len(self.notices)

    def status(self, body, issue):
        self.bodies.append(body)
        return issue or 1

    def comment(self, issue, body):
        self.comments.append((issue, body))

    def close(self, issue, comment):
        self.closed.append((issue, comment))


def nova_output(start: int, end: int, reason: str = "time_budget", saved: bool = True, loss: float = 4.0,
                val: float | None = 4.2, offset: int = 0, config_hash: str = "71a029af02589d2b",
                phase: str = "main") -> dict[str, str]:
    session = {"start_step": start, "end_step": end, "stop_reason": reason, "saved": saved, "hours": 8.2,
               "config_hash": config_hash, "data_offset": offset}
    metrics = [{"kind": "train", "step": s, "phase": phase, "loss": loss} for s in range(start + 10, end + 1, 10)]
    if val is not None:
        metrics.append({"kind": "val", "step": end, "sources": {"code-python": val, "web": val}})
    return {"session.json": json.dumps(session), "metrics.jsonl": "".join(json.dumps(m) + "\n" for m in metrics)}


def chat_output(start: int, end: int, reason: str = "time_budget", saved: bool = True, offset: int = 0,
                config_hash: str = "c4a7c4a7c4a7c4a7", vals: tuple[tuple[int, float], ...] = ((500, 2.0),),
                samples: str = "# Nova chat samples at step 500\n") -> dict[str, str]:
    """The small files of a fine-tuning session (nova-chat-a or -b), as the session writes them."""
    best = {"step": min(vals, key=lambda v: v[1])[0], "val_loss": min(v for _, v in vals)} if vals else None
    session = {"start_step": start, "end_step": end, "stop_reason": reason, "saved": saved, "hours": 8.2,
               "config_hash": config_hash, "data_offset": offset, "init_from": None, "best": best}
    metrics = [{"kind": "train", "step": s, "phase": "chat", "loss": 1.5} for s in range(start + 10, end + 1, 10)]
    metrics += [{"kind": "val", "step": s, "sources": {"sft": v, "sft-qwen": v}} for s, v in vals]
    return {"session.json": json.dumps(session), "metrics.jsonl": "".join(json.dumps(m) + "\n" for m in metrics),
            "samples.md": samples, "best.json": json.dumps(best)}


def gen_output(present: int, generated: int, stopped: str = "time_budget", hours: float = 8.3) -> dict[str, str]:
    result = {"copied": present - generated, "generated": generated, "stopped": stopped, "shards_present": present}
    log = [{"stream_name": "stdout", "time": hours * 3600 - 5, "data": json.dumps(result) + "\n"},
           {"stream_name": "stderr", "time": hours * 3600, "data": "[NbConvertApp] done\n"}]
    return {"job.log": json.dumps(log)}


NORMAL_ROWS = {"chat": [60, 60], "code:python": [180, 440]}


def check_output(checked_now: int, checked_total: int, raw_total: int, rows: dict | None = None,
                 reasons: dict | None = None, chars: tuple[int, int] = (650, 350),
                 stopped: str = "complete") -> dict[str, str]:
    summary = {"checked_shards": [f"checked-{i:05d}.jsonl" for i in range(checked_total - checked_now, checked_total)],
               "checked_total": checked_total, "raw_total": raw_total,
               "rows": rows if rows is not None else NORMAL_ROWS,
               "reasons": reasons or {}, "kept_chars": {"code": chars[0], "chat": chars[1]}}
    result = {"copied": 0, "checked": checked_now, "remaining": raw_total - checked_total, "stopped": stopped}
    return {"summary.json": json.dumps(summary),
            "job.log": json.dumps([{"stream_name": "stdout", "time": 1800.0, "data": json.dumps(result) + "\n"}])}
