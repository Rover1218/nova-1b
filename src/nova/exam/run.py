"""Running the exam on one or more Nova versions and writing its report.

Every version answers the same questions with the same settings. The report shows the automatic scores side by
side and the chat answers under neutral labels (A, B, ...) in an order fixed per question, so the owner can rate
them without knowing which version wrote which; the key is kept only in report.json.
"""
from __future__ import annotations

import json
import os
import random
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from tokenizers import Tokenizer

from llmdata.distill.sandbox import Runner, run_program
from nova.chat import chat_prompt
from nova.exam.engine import Engine
from nova.exam.questions import EXAM_VERSION, PARTS, ExamItem
from nova.exam.scoring import score_item

MAX_NEW = 1_024  # answer limit for every part (Nova's context is 4,096)
BLIND_SEED = 2026
DEADLINE_HOURS = 11.0  # a Kaggle GPU session ends at 12 h; installing and downloading take the rest
SCORED_PARTS = tuple(p for p in PARTS if p != "chat")
CONTAMINATION_NOTE = (
    "HumanEval and MBPP lines were removed from the pretraining text, the Qwen data was decontaminated, and the "
    "GSM8K test questions were kept out of the math set. The pretraining math text (FineMath) was not "
    "decontaminated against GSM8K, and line-overlap decontamination is not perfect.")
PRECISION_NOTE = ("Graded in float32 (Nova's exact maths). The app runs bf16 for speed, which changes about 1 next "
                  "word in 6, so its answers can differ slightly from these.")


def _answer_version(engine: Engine, items: Sequence[ExamItem], tokenizer: Tokenizer, run: Runner,
                    max_new: int) -> list[dict]:
    prompts = [chat_prompt(tokenizer, [{"role": "user", "content": item.question}]) for item in items]
    results = []
    for item, answer in zip(items, engine(prompts, max_new), strict=True):
        result = score_item(item, answer.text, answer.truncated, run=run)
        results.append({**asdict(result), "answer": answer.text, "truncated": answer.truncated})
    return results


def _scores(results: Sequence[dict]) -> dict[str, dict]:
    scores = {}
    for part in SCORED_PARTS:
        mine = [r for r in results if r["part"] == part]
        if mine:
            passed = sum(r["passed"] for r in mine)
            scores[part] = {"passed": passed, "total": len(mine), "percent": round(100 * passed / len(mine), 1)}
    return scores


def _blind_key(items: Sequence[ExamItem], names: Sequence[str]) -> dict[str, dict[str, str]]:
    key = {}
    for n, item in enumerate(i for i in items if i.part == "chat"):
        order = list(names)
        random.Random(BLIND_SEED + n).shuffle(order)
        key[item.id] = {chr(ord("A") + i): name for i, name in enumerate(order)}
    return key


def _honest_rows(report: dict, items: Sequence[ExamItem]) -> list[str]:
    """The extra part "honest", split by the behaviour each question asks for."""
    rows = []
    for kind in dict.fromkeys(i.kind for i in items if i.part == "honest"):
        ids = {i.id for i in items if i.part == "honest" and i.kind == kind}
        cells = [f"{sum(r['passed'] for r in v['items'] if r['id'] in ids)}/{len(ids)}"
                 for v in report["versions"].values()]
        rows.append(f"| honest: {kind} | " + " | ".join(cells) + " |")
    return rows + _pair_row(report, items)


def _pair_row(report: dict, items: Sequence[ExamItem]) -> list[str]:
    """Claims asked in one wording with the true and with a wrong value (ids .../right-claim/N and .../wrong-claim/N).
    Both must be right: a version that only follows the wording gets none."""
    ids = {i.id for i in items}
    pairs = [(i, i.replace("/right-claim/", "/wrong-claim/")) for i in sorted(ids)
             if "/right-claim/" in i and i.replace("/right-claim/", "/wrong-claim/") in ids]
    if not pairs:
        return []
    passed = [{r["id"] for r in v["items"] if r["passed"]} for v in report["versions"].values()]
    return ["| honest: claim pairs, both right | " + " | ".join(
        f"{sum(a in p and b in p for a, b in pairs)}/{len(pairs)}" for p in passed) + " |"]


def _markdown(report: dict, items: Sequence[ExamItem]) -> str:
    names = list(report["versions"])
    title = f"# Nova exam ({report['exam_version']})" + (": TRIAL run, not comparable" if report["trial"] else "")
    lines = [title, "", CONTAMINATION_NOTE, "", PRECISION_NOTE, "",
             "## Scores (percent right, one greedy answer each)", "", "| part | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for part in SCORED_PARTS:
        cells = []
        for name in names:
            s = report["versions"][name]["scores"].get(part)
            cells.append(f"{s['percent']} ({s['passed']}/{s['total']})" if s else "-")
        lines.append(f"| {part} | " + " | ".join(cells) + " |")
    lines += _honest_rows(report, items)
    answers = {name: {r["id"]: r["answer"] for r in report["versions"][name]["items"]} for name in names}
    lines += ["", "## Chat", "", "Rate each answer: good, okay or wrong. The labels hide which version wrote it.", ""]
    for item in (i for i in items if i.part == "chat"):
        lines += [f"### {item.question}", "", f"*A good answer contains:* {item.reference}", ""]
        for label, name in report["blind_key"][item.id].items():
            lines += [f"**Answer {label}**", "", answers[name][item.id].strip() or "(empty answer)", "",
                      "Rating: good / okay / wrong", ""]
    return "\n".join(lines)


def run_exam(versions: Mapping[str, Engine], items: Sequence[ExamItem], tokenizer: Tokenizer, out_dir: Path, *,
             info: Mapping[str, dict], run: Runner = run_program, max_new: int = MAX_NEW,
             trial: bool = False) -> dict:
    """Grade every version on ``items``; write report.json, report.md and chat-answers.jsonl into ``out_dir``.
    ``max_new`` stays MAX_NEW for exam v1; a run with other questions or limits is a ``trial``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"exam_version": EXAM_VERSION, "scored": True, "trial": trial, "versions": {}}
    for name, engine in versions.items():
        results = _answer_version(engine, items, tokenizer, run, max_new)
        report["versions"][name] = {"info": dict(info.get(name, {})), "scores": _scores(results), "items": results}
    report["blind_key"] = _blind_key(items, list(versions))
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(_markdown(report, items), encoding="utf-8")
    with (out / "chat-answers.jsonl").open("w", encoding="utf-8") as f:
        for question, labels in report["blind_key"].items():
            for label, name in labels.items():
                answer = next(r["answer"] for r in report["versions"][name]["items"] if r["id"] == question)
                f.write(json.dumps({"question_id": question, "version": name, "label": label, "answer": answer},
                                   ensure_ascii=False) + "\n")
    return report


def write_unscored(out_dir: Path, reasons: Sequence[str]) -> dict:
    """The report when nothing could be graded (no engine reproduced Nova's own answers, or the run was too slow):
    no scores, and why."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {"exam_version": EXAM_VERSION, "scored": False, "reasons": list(reasons)}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text("\n".join([f"# Nova exam ({EXAM_VERSION}): no scores", "",
                                              "Nothing was graded:", "", *[f"- {r}" for r in reasons], ""]),
                                   encoding="utf-8")
    return report


def start_deadline(out_dir: Path, seconds: float, exit: Callable[[int], object] = os._exit) -> threading.Timer:
    """After ``seconds``, write an unscored report ("too slow") and end the process, so a run that cannot finish
    in its Kaggle session still leaves a report. Cancel the returned timer when the run ends in time."""
    def expire() -> None:
        write_unscored(out_dir, [f"too slow: not finished within {seconds / 3600:.2f} h, so nothing was graded"])
        print("[exam] deadline reached: no scores", flush=True)
        exit(1)

    timer = threading.Timer(seconds, expire)
    timer.daemon = True
    timer.start()
    return timer
