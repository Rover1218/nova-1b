"""Check raw teacher records (resumable, shard by shard), then finalize: length, duplicates, Parquet, report."""
from __future__ import annotations

import collections
import concurrent.futures as cf
import hashlib
import json
import random
import re
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasketch import MinHash, MinHashLSH
from tokenizers import Tokenizer

from llmdata.config import SFT_MAX_TOKENS
from llmdata.distill.generate import META_FILE, SHARD_MARGIN
from llmdata.distill.assemble import assemble
from llmdata.distill.parse import (as_code, close_fence, contains_code, extract_tags, has_unclosed_fence,
                                   single_code_block)
from llmdata.distill.sandbox import RunResult, run_program
from llmdata.distill.templates import COPIED_INSTRUCTION_STARTS, fence
from llmdata.sft import Message, is_valid_conversation, render_chat

Runner = Callable[[str, str], RunResult]
CHECKED_DIR = "checked"
VERIFIED_DIR = "verified"
SUMMARY_FILE = "summary.json"  # what one checking session checked, for autopilot
SAMPLES_FILE = "samples.md"    # random kept conversations for the owner to read before approving the data
SAMPLE_COUNT, SAMPLE_SEED = 20, 20261015
NEAR_DUPLICATE = 0.8
DETAIL_LIMIT = 600  # characters of a failing program's output kept in its checked row
_IDENTITY = re.compile(r"\b(qwen|alibaba|tongyi)\b|\ban ai (?:model |assistant )?(?:developed|created|made|trained) by",
                       re.IGNORECASE)
_REFUSALS = ("i can't help", "i cannot help", "i can't assist", "i cannot assist", "i'm sorry, but", "i am unable to",
             "as an ai language model")
_LEFTOVER = re.compile(r"</?(?:task|solution|tests|buggy|code|explanation)>|</?think>")
REQUIRED_TAGS = {
    "implement": ("task", "solution", "tests"),
    "translate": ("task", "solution", "tests"),
    "fix-bug": ("task", "buggy", "solution", "tests"),
    "write-tests": ("task", "code", "tests"),
    "explain": ("task", "explanation"),
}
_KEYS = ("index", "kind", "language", "task_type", "teacher", "revision")
_PROSE_TAGS = ("task", "solution", "explanation")  # Markdown shown to Nova; code tags are left as written


class ToolchainError(RuntimeError):
    """A compiler or interpreter is missing: checking stops instead of marking every program as failed."""


@dataclass(frozen=True)
class Verdict:
    reason: str  # "ok", or why the record was dropped
    messages: tuple[Message, ...] = ()
    detail: str = ""  # the end of the deciding program's output when a run decided the drop


Outcome = tuple[str, str]  # (reason, detail)


def _pair(task: str, answer: str) -> tuple[Message, ...]:
    return ({"role": "user", "content": task}, {"role": "assistant", "content": answer})


def _run(language: str, program: str, run: Runner) -> RunResult:
    result = run(language, program)
    if result.status == "missing_toolchain":
        raise ToolchainError(f"no toolchain for {language}: {result.output.strip()[:300]}")
    return result


def _tail(result: RunResult) -> str:
    return result.output.strip()[-DETAIL_LIMIT:]


def _check_tests(language: str, code: str, tests: str, run: Runner, control: bool = True) -> Outcome:
    """"ok" when ``code`` followed by ``tests`` passes and (with ``control``) the tests alone do not."""
    result = _run(language, assemble(language, code, tests), run)
    if result.status != "pass":
        return f"tests_{result.status}", _tail(result)
    if control and (alone := _run(language, assemble(language, "", tests), run)).status == "pass":
        return "tests_do_not_use_solution", _tail(alone)
    return "ok", ""


def _check_solution(language: str, tags: dict[str, str], run: Runner) -> Outcome:
    code = single_code_block(tags["solution"])
    if code is None:
        return "no_single_code_block", ""
    return _check_tests(language, code, as_code(tags["tests"]), run)


def _check_fix(language: str, tags: dict[str, str], run: Runner) -> Outcome:
    """The fixed code passes the tests, and the buggy code shown to the user (which compiles) fails them."""
    buggy = as_code(tags["buggy"])
    if not contains_code(tags["task"], buggy):
        return "buggy_not_in_task", ""
    fixed = single_code_block(tags["solution"])
    if fixed is None:
        return "no_single_code_block", ""
    tests = as_code(tags["tests"])
    outcome = _check_tests(language, fixed, tests, run, control=False)
    if outcome[0] != "ok":
        return outcome
    result = _run(language, assemble(language, buggy, tests), run)
    return ("ok", "") if result.status == "fail" else (f"buggy_{result.status}", _tail(result))


def _check_write_tests(language: str, tags: dict[str, str], run: Runner) -> Outcome:
    return _check_tests(language, as_code(tags["code"]), as_code(tags["tests"]), run)


def _tests_answer(language: str, tests: str) -> str:
    sql = language == "sql"  # SQL is tested from a Python script that reads the query from SOLUTION_SQL
    how = ("Run this Python script with the query in the variable `SOLUTION_SQL`" if sql else
           "Put them after the code in the same file and run it")
    return f"Here are tests for this code. {how}:\n\n```{fence('python' if sql else language)}\n{tests}\n```"


def check_code(record: dict, run: Runner = run_program) -> Verdict:
    """Apply the task type's pass rule and build the conversation Nova will learn from."""
    task_type, language = record["task_type"], record["language"]
    required = ("task", "solution") if language == "markdown" and task_type == "implement" else REQUIRED_TAGS[task_type]
    tags = extract_tags(record["output"], required)
    if tags is None:
        return Verdict("bad_tags")
    if tags["task"].lower().startswith(COPIED_INSTRUCTION_STARTS):
        return Verdict("task_is_instructions")  # the teacher pasted our tag description instead of a task
    tags = {tag: close_fence(text) if tag in _PROSE_TAGS else text for tag, text in tags.items()}
    if task_type == "explain":
        return Verdict("ok", _pair(tags["task"], tags["explanation"]))
    if language == "markdown":
        return Verdict("ok", _pair(tags["task"], tags["solution"]))
    if task_type == "write-tests":
        reason, detail = _check_write_tests(language, tags, run)
        answer = _tests_answer(language, as_code(tags["tests"]))
    else:
        reason, detail = (_check_fix if task_type == "fix-bug" else _check_solution)(language, tags, run)
        answer = tags["solution"]
    return Verdict(reason, _pair(tags["task"], answer) if reason == "ok" else (), detail)


def check_chat(record: dict) -> Verdict:
    messages = tuple(record.get("conversation") or ())
    if not is_valid_conversation(messages):
        return Verdict("invalid_conversation")
    return Verdict("ok", messages)


def text_problem(messages: Sequence[Message]) -> str | None:
    """Why a conversation must be dropped regardless of its kind, or None."""
    for message in messages:
        content = message["content"]
        if _IDENTITY.search(content):
            return "identity"
        if _LEFTOVER.search(content):
            return "leftover_tags"
        if has_unclosed_fence(content):
            return "unclosed_fence"
        if message["role"] == "assistant" and any(p in content[:300].lower() for p in _REFUSALS):
            return "refusal"
    return None


def check_record(record: dict, run: Runner = run_program) -> Verdict:
    """The record's verdict; a crash while checking one record drops that record, a missing toolchain stops all."""
    if record.get("truncated"):
        return Verdict("truncated")
    try:
        verdict = check_code(record, run) if record["kind"] == "code" else check_chat(record)
    except ToolchainError:
        raise
    except Exception as exc:  # noqa: BLE001 - one odd record must not end a 12-hour session
        print(f"[verify] record {record.get('index')}: {type(exc).__name__}: {exc}", flush=True)
        return Verdict("check_error")
    if verdict.reason != "ok":
        return verdict
    problem = text_problem(verdict.messages)
    return Verdict(problem, ()) if problem else verdict


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def _minhash(text: str) -> MinHash:
    words = _normalized(text).split()
    shingles = {" ".join(words[i:i + 5]) for i in range(max(1, len(words) - 4))}
    sketch = MinHash(num_perm=64)
    for shingle in shingles:
        sketch.update(shingle.encode("utf-8"))
    return sketch


class Deduplicator:
    """First occurrence wins: drops exact duplicates and near-duplicate first user messages."""

    def __init__(self, threshold: float = NEAR_DUPLICATE) -> None:
        self._seen: set[str] = set()
        self._lsh = MinHashLSH(threshold=threshold, num_perm=64)

    def is_duplicate(self, key: str, prompt: str) -> bool:
        digest = hashlib.sha256(_normalized(prompt).encode("utf-8")).hexdigest()
        if digest in self._seen:
            return True
        sketch = _minhash(prompt)
        if self._lsh.query(sketch):
            return True
        self._seen.add(digest)
        self._lsh.insert(key, sketch)
        return False


def _by_name(dirs: Sequence[Path], pattern: str) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for folder in dirs:
        for path in sorted(Path(folder).glob(pattern)):
            found.setdefault(path.name, path)
    return dict(sorted(found.items()))


def raw_shards(raw_dirs: Sequence[Path]) -> list[Path]:
    """Every raw shard under ``raw_dirs``, one per file name (sessions copy shards forward)."""
    return list(_by_name(raw_dirs, "**/raw/raw-*.jsonl").values())


def _shard_folders(dirs: Sequence[Path], pattern: str) -> list[Path]:
    return sorted({path.parent for folder in dirs for path in Path(folder).glob(pattern)})


def _read_identity(folder: Path) -> dict:
    path = folder / META_FILE
    if not path.exists():
        raise ValueError(f"{folder} holds shards but no {META_FILE}, so their run cannot be checked")
    return json.loads(path.read_text(encoding="utf-8"))


def _require_run(folder: Path, identity: dict) -> None:
    found = _read_identity(folder)
    if found != identity:
        raise ValueError(f"{folder} holds shards from a different run ({json.dumps(found)}), "
                         f"not {json.dumps(identity)}")


def run_identity(raw_dirs: Sequence[Path]) -> dict:
    """The one run (raw/meta.json) that every raw shard under ``raw_dirs`` came from."""
    folders = _shard_folders(raw_dirs, "**/raw/raw-*.jsonl")
    if not folders:
        raise FileNotFoundError(f"no raw shards found under {[str(d) for d in raw_dirs]}")
    identity = _read_identity(folders[0])
    for folder in folders[1:]:
        _require_run(folder, identity)
    return identity


def _checked_files(checked_dirs: Sequence[Path], identity: dict) -> dict[str, Path]:
    """Checked shards by file name, refusing any folder that was checked for a different run."""
    pattern = f"**/{CHECKED_DIR}/checked-*.jsonl"
    for folder in _shard_folders(checked_dirs, pattern):
        _require_run(folder, identity)
    return _by_name(checked_dirs, pattern)


def code_languages(raw_dirs: Sequence[Path]) -> list[str]:
    """The languages whose programs checking will run (code records other than Markdown and explanations)."""
    return sorted({record["language"] for path in raw_shards(raw_dirs) for record in _read_jsonl(path)
                   if record["kind"] == "code" and record["language"] != "markdown"
                   and record["task_type"] != "explain"})


def _checked_name(raw_path: Path) -> str:
    return raw_path.name.replace("raw-", "checked-", 1)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _check_file(path: Path, run: Runner, workers: int) -> list[dict]:
    records = _read_jsonl(path)
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        verdicts = list(pool.map(lambda record: check_record(record, run), records))
    return [{**{key: record[key] for key in _KEYS}, "reason": verdict.reason, "messages": list(verdict.messages),
             **({"detail": verdict.detail} if verdict.detail else {})}
            for record, verdict in zip(records, verdicts)]


def summarize(rows: Sequence[dict]) -> dict:
    """Kept/total per 'chat' or 'code:<language>', drop reasons, and characters kept per kind."""
    counts: dict[str, list[int]] = {}
    reasons: dict[str, dict[str, int]] = {}
    chars = {"code": 0, "chat": 0}
    for row in rows:
        kind = "chat" if row.get("kind") == "chat" else "code"
        key = "chat" if kind == "chat" else f"code:{row.get('language', '?')}"
        kept_total = counts.setdefault(key, [0, 0])
        kept_total[1] += 1
        if row.get("reason") == "ok":
            kept_total[0] += 1
            chars[kind] += sum(len(m.get("content", "")) for m in row.get("messages", []))
        else:
            bucket = reasons.setdefault(key, {})
            bucket[row["reason"]] = bucket.get(row["reason"], 0) + 1
    return {"rows": counts, "reasons": reasons, "kept_chars": chars}


def merge_summaries(parts: Sequence[dict]) -> dict:
    rows: dict[str, list[int]] = {}
    reasons: dict[str, dict[str, int]] = {}
    chars = {"code": 0, "chat": 0}
    for part in parts:
        for key, (kept, total) in part["rows"].items():
            old = rows.get(key, [0, 0])
            rows[key] = [old[0] + kept, old[1] + total]
        for key, counted in part["reasons"].items():
            bucket = reasons.setdefault(key, {})
            for reason, number in counted.items():
                bucket[reason] = bucket.get(reason, 0) + number
        for kind, number in part["kept_chars"].items():
            chars[kind] = chars.get(kind, 0) + number
    return {"rows": rows, "reasons": reasons, "kept_chars": chars}


def check_shards(raw_dirs: Sequence[Path], out_dir: Path, run: Runner = run_program, workers: int = 4,
                 previous: Sequence[Path] = (), deadline: float = float("inf"),
                 clock: Callable[[], float] = time.monotonic) -> dict:
    """Check raw shards not yet checked (earlier sessions' results under ``previous`` are carried forward).

    Every raw folder and every earlier checked folder must belong to the same run; the run is recorded in
    ``checked/meta.json``. A shard is started only if 1.25 x the slowest shard so far still ends before
    ``deadline``.
    """
    identity = run_identity(raw_dirs)
    shards = raw_shards(raw_dirs)
    checked = Path(out_dir) / CHECKED_DIR
    checked.mkdir(parents=True, exist_ok=True)
    if (checked / META_FILE).exists():
        _require_run(checked, identity)
    earlier = _checked_files(previous, identity)
    (checked / META_FILE).write_text(json.dumps(identity, indent=2), encoding="utf-8")
    copied = 0
    for name, path in earlier.items():
        if not (checked / name).exists():
            shutil.copyfile(path, checked / name)
            copied += 1
    done, slowest, names, parts = 0, 0.0, [], []
    for path in shards:
        target = checked / _checked_name(path)
        if target.exists():
            continue
        started = clock()
        if started + SHARD_MARGIN * slowest >= deadline:
            break
        rows = _check_file(path, run, workers)
        partial = target.with_suffix(".partial")
        partial.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        partial.replace(target)
        done += 1
        names.append(target.name)
        parts.append(summarize(rows))
        slowest = max(slowest, clock() - started)
        print(f"[verify] {path.name}: {sum(r['reason'] == 'ok' for r in rows)}/{len(rows)} passed", flush=True)
    remaining = sum(1 for path in shards if not (checked / _checked_name(path)).exists())
    summary = {"checked_shards": names, "checked_total": len(shards) - remaining, "raw_total": len(shards),
               **merge_summaries(parts)}
    (Path(out_dir) / SUMMARY_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"copied": copied, "checked": done, "remaining": remaining,
            "stopped": "complete" if remaining == 0 else "time_budget"}


def _write_parquet(rows: list[dict], out: Path, per_file: int) -> int:
    folder = out / VERIFIED_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for number, start in enumerate(range(0, len(rows), per_file)):
        pq.write_table(pa.Table.from_pylist(rows[start:start + per_file]), folder / f"verified-{number:05d}.parquet")
    return len(rows)


def finalize(raw_dirs: Sequence[Path], checked_dirs: Sequence[Path], out_dir: Path, tokenizer: Tokenizer,
             per_file: int = 5_000) -> dict:
    """Once every raw shard is checked: drop too-long and duplicate conversations, write Parquet and a report."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory {out} is not empty; use a fresh directory for each run")
    checked = _checked_files(checked_dirs, run_identity(raw_dirs))
    wanted = [_checked_name(path) for path in raw_shards(raw_dirs)]
    missing = [name for name in wanted if name not in checked]
    if missing:
        raise ValueError(f"{len(missing)} raw shards are not checked yet (e.g. {missing[:3]}); "
                         "run distill-verify until it reports complete")
    rows = sorted((row for name in wanted for row in _read_jsonl(checked[name])), key=lambda row: row["index"])
    dedupe, kept = Deduplicator(), []
    reasons, tokens = collections.Counter(), collections.Counter()
    for row in rows:
        reason = row["reason"]
        if reason == "ok":
            length = len(render_chat(tokenizer, row["messages"])[0])
            if length > SFT_MAX_TOKENS:
                reason = "too_long"
            elif dedupe.is_duplicate(str(row["index"]), next(m["content"] for m in row["messages"]
                                                              if m["role"] == "user")):
                reason = "duplicate"
            else:
                kept.append({key: row[key] for key in ("messages", *_KEYS)})
                tokens[f"{row['kind']}/{row['language']}"] += length
        reasons[f"{row['kind']}/{row['language']}/{row['task_type']}/{reason}"] += 1
    report = _report(rows, reasons, tokens, _write_parquet(kept, out, per_file))
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / SAMPLES_FILE).write_text(_samples(kept), encoding="utf-8")
    return report


def _samples(kept: Sequence[dict], count: int = SAMPLE_COUNT, seed: int = SAMPLE_SEED) -> str:
    picked = random.Random(seed).sample(list(kept), min(count, len(kept)))
    parts = [f"# {len(picked)} random kept conversations\n\nRead each as a user would: is the answer correct, "
             "complete and helpful? Approve the data only if most are (see docs/run-it-yourself.md).\n"]
    for number, row in enumerate(sorted(picked, key=lambda r: r.get("index", 0)), start=1):
        parts.append(f"## {number}. {row.get('kind')} · {row.get('language')} · {row.get('task_type')}\n")
        parts.extend(f"**{m['role'].capitalize()}:**\n\n{m['content'].strip()}\n" for m in row["messages"])
    return "\n".join(parts)


def _report(rows: Sequence[dict], reasons: collections.Counter, tokens: collections.Counter, kept: int) -> dict:
    by_group: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for key, count in sorted(reasons.items()):
        group, reason = key.rsplit("/", 1)
        by_group[group][reason] = count
    pass_rates = {group: round(counts.get("ok", 0) / sum(counts.values()), 4) for group, counts in by_group.items()}
    return {
        "records": len(rows), "kept": kept, "tokens": sum(tokens.values()),
        "tokens_by_language": dict(sorted(tokens.items())),
        "by_group": dict(by_group), "pass_rate": pass_rates,
        "low_pass_rate": sorted(group for group, rate in pass_rates.items() if rate < 0.2),
        "teachers": sorted({f"{r['teacher']}@{r['revision']}" for r in rows}),
    }
