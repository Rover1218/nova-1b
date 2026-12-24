"""The only code that talks to Kaggle: the kaggle command line (2.2.4), wrapped so tests can replace it."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

Runner = Callable[[Sequence[str]], tuple[int, str]]  # (exit code, stdout + stderr)
ENDED = ("complete", "error", "cancelled")
SMALL_NOVA_FILES = r"(metrics\.jsonl|session\.json|\.log)$"  # never the ~12 GB checkpoint
SMALL_CHAT_FILES = r"(metrics\.jsonl|session\.json|best\.json|samples\.md|\.log)$"  # never the checkpoint or exports
_STATUS = {"QUEUED": "queued", "NEW": "queued", "RUNNING": "running", "COMPLETE": "complete", "ERROR": "error"}


class KaggleError(RuntimeError):
    """A Kaggle command failed; the message holds the end of its output."""


def parse_status(text: str) -> str:
    match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", text)
    word = match.group(1) if match else ""
    return "cancelled" if word.startswith("CANCEL") else _STATUS.get(word, "unknown")


def parse_pushed_version(text: str) -> int | None:
    """The new version's number; None when Kaggle accepted the push but printed no number."""
    match = re.search(r"Kernel version (\d+ )?successfully pushed", text)
    if not match:
        raise KaggleError(f"push failed: {text.strip()[-500:]}")
    return int(match.group(1)) if match.group(1) else None


class Kaggle(Protocol):
    def status(self, slug: str) -> str: ...
    def push(self, folder: Path) -> int | None: ...
    def download(self, slug: str, dest: Path, pattern: str) -> list[Path]: ...
    def dataset_version(self, folder: Path, message: str) -> None: ...
    def dataset_file(self, dataset: str, name: str) -> tuple[int, str] | None: ...


def subprocess_runner(args: Sequence[str]) -> tuple[int, str]:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(list(args), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                          timeout=3600)
    return done.returncode, done.stdout + done.stderr


def default_kaggle_exe() -> str:
    """The kaggle program next to this Python (a venv), else the one on PATH."""
    local = Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle")
    return str(local) if local.exists() else (shutil.which("kaggle") or "kaggle")


class KaggleCli:
    """Kaggle through its command line; the token comes from KAGGLE_API_TOKEN or ~/.kaggle/access_token."""

    def __init__(self, owner: str, exe: str = "kaggle", run: Runner = subprocess_runner) -> None:
        self._owner, self._exe, self._run = owner, exe, run

    def _call(self, *args: str) -> str:
        try:
            code, out = self._run([self._exe, *args])
        except subprocess.TimeoutExpired as exc:
            raise KaggleError(f"kaggle {' '.join(args[:2])} timed out after {exc.timeout:.0f} s") from exc
        except OSError as exc:
            raise KaggleError(f"kaggle {' '.join(args[:2])} could not run: {exc}") from exc
        if code != 0:
            raise KaggleError(f"kaggle {' '.join(args[:2])} failed ({code}): {out.strip()[-500:]}")
        return out

    def status(self, slug: str) -> str:
        """The job's state; "missing" for a job that was never pushed (Kaggle answers that with an access error)."""
        try:
            return parse_status(self._call("kernels", "status", f"{self._owner}/{slug}"))
        except KaggleError as exc:
            if "Cannot access kernel" in str(exc) or "kernels.get' was denied" in str(exc):
                return "missing"
            raise

    def push(self, folder: Path) -> int | None:
        return parse_pushed_version(self._call("kernels", "push", "-p", str(folder)))

    def download(self, slug: str, dest: Path, pattern: str) -> list[Path]:
        Path(dest).mkdir(parents=True, exist_ok=True)
        self._call("kernels", "output", f"{self._owner}/{slug}", "-p", str(dest), "--force", "--file-pattern", pattern)
        return sorted(p for p in Path(dest).rglob("*") if p.is_file())

    def dataset_version(self, folder: Path, message: str) -> None:
        self._call("datasets", "version", "-p", str(folder), "-m", message)

    def dataset_file(self, dataset: str, name: str) -> tuple[int, str] | None:
        for line in self._call("datasets", "files", f"{self._owner}/{dataset}").splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[0] == name and parts[1].isdigit():
                return int(parts[1]), f"{parts[2]} {parts[3]}"
        return None
