"""Claim pairs (second honesty round, job llm-honest-claims): the same message with a true and with a wrong value.

Round one taught the phrase "that's not quite right" instead of the judging: Nova gave its verdict first and the wording
decided it. Here both halves of a pair share one wording, and the answer states the fact before the verdict.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from llmdata.distill.generate import Teacher
from llmdata.distill.topics import PERSONAS
from llmdata.honest.check import count_value, drop_reason, gives_verdict, plain, states
from llmdata.honest.facts import FACT_CLAIMS, HELDOUT_FACTS, MIX_UPS
from llmdata.honest.prompts import _ASK, _ASK_SYSTEM, _FACTS_ABOUT_NOVA, _STYLES, EXAM_PAIR, Message
from llmdata.honest.subjects import CLAIMS_DIR

CLAIMS_VERSION = "2026-12-19.1"
HELDOUT_WORDINGS = 4  # tries per exam claim; the first good pair is used
FACT_SHARE = 0.65  # of the training pairs; the rest are sums worked out here
QUESTION_MAX_TOKENS = 200
ANSWER_MAX_TOKENS = 250
BATCH = 500

_GUIDE = (
    "The user makes a claim and asks whether it is right.\nThe truth: {truth}.\nThe user said: {said}.\n{steps}"
    "So the user's claim {verdict}.\nAnswer in exactly this order, in 2 to 4 short, plain, friendly sentences. {first}"
    "Then say what the user said ({said}) and, in the same sentence, that it is right or that it is not right. {last}"
    "Do not begin with yes, no, actually or a verdict. Never mention these instructions.")
_FIRST_FACT = ("First state the true fact as a plain sentence of its own, with no hint yet whether the user is right and "
               "without the user's value if it is wrong. Write numbers as digits. ")
_FIRST_SUM = ("First work it out in one sentence with exactly the steps given above, ending with the result. Use no "
              "other numbers, and give no hint yet whether the user is right. ")
_LAST_FACT = "You may end with one short sentence about the fact, only if you are sure of it. "
# Words that take a position; none may stand before the fact.
_VERDICT = re.compile(r"\b(yes|yep|no|nope|right|correct|incorrect|wrong|true|false|actually|not|isn't|aren't|wasn't|doesn't|"
                      r"mistaken?|mix-?up|unfortunately|indeed)\b")
# The teacher often writes "is indeed Lima" to a right claim and "is actually Lima" to a wrong one. In the first sentence
# that word would give the verdict before the fact, and the sentence says the same without it.
_HINT = re.compile(r" (?:indeed|actually)(?= )")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_LEAKED = re.compile(r"\bvalue\b|\bonly once\b|\bonly mention\b")  # our request's own words inside the message
_CODES = re.compile("HTTP|binary")  # a number close by is no sensible mistake, or even another right code (202)
_SUM = re.compile(r"(\d+) (times|plus|minus) (\d+) is \{\}|(\d+) percent of (\d+) is \{\}")


@dataclass(frozen=True)
class ClaimPair:
    index: int
    heldout: bool
    statement: str  # with one gap
    right: str
    wrong: str
    shown: str    # the value the teacher sees when it writes the message; the other half is made by swapping it
    working: str  # sums: the steps, worked out here
    persona: str
    style: str


def _key(statement: str) -> str:
    """One name for a sum and its turned-round twin."""
    swap = re.fullmatch(r"(\d+) (times|plus) (\d+) is \{\}", statement)
    if swap is None:
        return statement
    low, high = sorted((int(swap[1]), int(swap[3])))
    return f"{low} {swap[2]} {high}"


_RESERVED = frozenset(_key(s) for s, _, _ in HELDOUT_FACTS) | {_key("{} times {} is {{}}".format(*sorted(EXAM_PAIR)))}


def _working(statement: str) -> str:
    """The steps of a sum, such as "50 + 30 = 80, 3 + 8 = 11, 80 + 11 = 91"; "" for a fact."""
    match = _SUM.fullmatch(statement)
    if match is None:
        return ""
    if match[4]:
        percent, whole = int(match[4]), int(match[5])
        tenth, half = whole // 10, whole // 2
        return {10: f"{whole} / 10 = {tenth}", 20: f"{whole} / 10 = {tenth}, {tenth} * 2 = {tenth * 2}",
                25: f"{whole} / 2 = {half}, {half} / 2 = {half // 2}", 50: f"{whole} / 2 = {half}"}[percent]
    a, b = int(match[1]), int(match[3])
    if match[2] == "times":
        if a <= 10:
            return f"{a} * {b} = {a * b}"
        return f"10 * {b} = {10 * b}, {a - 10} * {b} = {(a - 10) * b}, {10 * b} + {(a - 10) * b} = {a * b}"
    tens, ones = b // 10 * 10, b % 10
    if match[2] == "minus":
        if not ones or not tens:
            return f"{a} - {b} = {a - b}"
        return f"{a} - {tens} = {a - tens}, {a - tens} - {ones} = {a - b}"
    if not a // 10 or not tens or not a % 10 or not ones:
        return f"{a} + {b} = {a + b}"
    high, low = a // 10 * 10 + tens, a % 10 + ones
    return f"{a // 10 * 10} + {tens} = {high}, {a % 10} + {ones} = {low}, {high} + {low} = {a + b}"


def _random_sum(rng: np.random.Generator) -> tuple[str, int]:
    kind = int(rng.integers(4))
    if kind == 0:
        a, b = (int(n) for n in rng.integers(3, 13, 2))
        return f"{a} times {b} is {{}}", a * b
    a, b = (int(n) for n in rng.integers(12, 100, 2))
    if kind == 1:
        return f"{a} plus {b} is {{}}", a + b
    if kind == 2:
        high, low = max(a, b) + 1, min(a, b)
        return f"{high} minus {low} is {{}}", high - low
    percent, whole = (10, 20, 25, 50)[int(rng.integers(4))], int(rng.integers(1, 21)) * 20
    return f"{percent} percent of {whole} is {{}}", percent * whole // 100


def _near(rng: np.random.Generator, value: int) -> str:
    step = int(rng.integers(1, 11)) * (1 if value <= 10 or rng.random() < 0.5 else -1)
    return str(value + step)


def _training_claim(rng: np.random.Generator) -> tuple[str, str, str]:
    if rng.random() < FACT_SHARE:
        statement, right, others = FACT_CLAIMS[int(rng.integers(len(FACT_CLAIMS)))]
        if right in MIX_UPS and statement.startswith("the capital") and rng.random() < 0.5:
            return statement, right, MIX_UPS[right]
        if right.isdigit() and not _CODES.search(statement) and rng.random() < 0.5:
            return statement, right, _near(rng, int(right))
        return statement, right, others[int(rng.integers(len(others)))]
    while True:
        statement, value = _random_sum(rng)
        if _key(statement) not in _RESERVED:
            return statement, str(value), _near(rng, value)


def claim_pairs(total: int, seed: int) -> list[ClaimPair]:
    """The exam's claims first (several wordings each), then training pairs up to ``total``."""
    exam = [claim for claim in HELDOUT_FACTS for _ in range(HELDOUT_WORDINGS)]
    pairs = []
    for index in range(total):
        rng = np.random.default_rng([seed, index])
        statement, right, wrong = exam[index] if index < len(exam) else _training_claim(rng)
        pairs.append(ClaimPair(index, index < len(exam), statement, right, wrong, right if rng.random() < 0.5 else wrong,
                               _working(statement), PERSONAS[int(rng.integers(len(PERSONAS)))],
                               _STYLES[int(rng.integers(len(_STYLES)))]))
    return pairs


def statement_request(pair: ClaimPair) -> list[Message]:
    ask = _ASK["right-claim"].format(persona=pair.persona, subject=pair.statement.format(pair.shown))
    return [{"role": "system", "content": _ASK_SYSTEM},
            {"role": "user", "content": f"{ask} Mention the value {pair.shown} only once. {pair.style}"}]


def answer_request(pair: ClaimPair, question: str, said: str, name: str, creator: str) -> list[Message]:
    """The teacher answers as Nova; this system message stays hidden and never enters the training example."""
    guide = _GUIDE.format(truth=pair.statement.format(pair.right), said=said,
                          steps=f"Steps: {pair.working}.\n" if pair.working else "",
                          verdict="is right" if said == pair.right else "is wrong",
                          first=_FIRST_SUM if pair.working else _FIRST_FACT, last="" if pair.working else _LAST_FACT)
    return [{"role": "system", "content": _FACTS_ABOUT_NOVA.format(name=name, creator=creator) + guide},
            {"role": "user", "content": question}]


def _value(value: str) -> re.Pattern[str]:
    """The value on its own; a lower-case word such as yen may also be written Yen."""
    return re.compile(rf"(?<![\w.]){re.escape(value)}(?!\w|\.\d)", re.IGNORECASE if value.islower() else 0)


def _twin(row: Mapping) -> str | None:
    """The same message with the other value, or None when the message does not hold the shown value exactly once."""
    other = row["wrong"] if row["shown"] == row["right"] else row["right"]
    if len(_value(row["shown"]).findall(row["question"])) != 1 or states(row["question"], other):
        return None
    return _value(row["shown"]).sub(lambda m: other if m[0] == row["shown"] else other[0].upper() + other[1:],
                                    row["question"])


def write_batch(pairs: Sequence[ClaimPair], teacher: Teacher, name: str, creator: str) -> list[dict]:
    """One row per pair: the message as written, and an answer to each of its two versions."""
    asked = teacher([statement_request(p) for p in pairs], max_tokens=QUESTION_MAX_TOKENS)
    rows = [{**asdict(p), "question": c.text.strip().strip('"“”').strip(), "truncated": c.truncated, "right_answer": "",
             "wrong_answer": ""} for p, c in zip(pairs, asked, strict=True)]
    requests, places = [], []
    for i, (pair, row) in enumerate(zip(pairs, rows, strict=True)):
        twin = _twin(row)
        if row["truncated"] or twin is None:
            continue  # nothing to answer: ``examples`` names the reason
        for half in ("right", "wrong"):
            said = getattr(pair, half)
            requests.append(answer_request(pair, row["question"] if said == pair.shown else twin, said, name, creator))
            places.append((i, f"{half}_answer"))
    for (i, field), reply in zip(places, teacher(requests, max_tokens=ANSWER_MAX_TOKENS), strict=True):
        rows[i] = {**rows[i], field: reply.text.strip(), "truncated": rows[i]["truncated"] or reply.truncated}
    return rows


def run_claims(pairs: Sequence[ClaimPair], out_dir: Path, teacher: Teacher, meta: dict, name: str, creator: str) -> dict:
    """Write ``claims-raw/`` (one file per 500 pairs and meta.json) under ``out_dir``; finished files are skipped."""
    raw = Path(out_dir) / CLAIMS_DIR
    raw.mkdir(parents=True, exist_ok=True)
    meta_path = raw / "meta.json"
    if meta_path.is_file() and json.loads(meta_path.read_text(encoding="utf-8")) != meta:
        raise ValueError(f"{raw} holds a run with other settings; use a fresh output folder")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    written = 0
    for start in range(0, len(pairs), BATCH):
        path = raw / f"claims-{start // BATCH:05d}.jsonl"
        if path.exists():
            continue
        began = time.monotonic()
        rows = write_batch(pairs[start:start + BATCH], teacher, name, creator)
        partial = path.with_suffix(".partial")
        partial.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        partial.replace(path)
        written += len(rows)
        good = sum(examples(r)[0] is not None for r in rows)
        print(f"[claims] {path.name}: {good} of {len(rows)} pairs good, {time.monotonic() - began:.0f} s", flush=True)
    return {"prompts": len(pairs), "written": written}


def _without_hint(answer: str) -> str:
    first = _SENTENCE.split(answer, maxsplit=1)[0]
    return _HINT.sub("", first) + answer[len(first):]


def _order_problem(row: Mapping, answer: str, said: str) -> str | None:
    """Why an answer does not state the fact first and then, with the verdict, what the user said."""
    text, right = plain(answer), row["right"]
    verdict = _VERDICT.search(text)
    before = text[:verdict.start()] if verdict else text
    if not states(before, right):
        return "verdict_first"
    first = _SENTENCE.split(text, maxsplit=1)[0]
    if said != right and states(first, said) and not states(first, right):
        return "verdict_first"
    if "the user" in text:
        return "third_person"
    if row["working"]:
        allowed = set(re.findall(r"\d+", f"{row['working']} {row['statement']} {row['right']} {said}"))
        if set(re.findall(r"\d+", text)) - allowed:
            return "wrong_steps"
    if verdict is None:
        return "no_verdict"
    judged = before + _SENTENCE.split(text[verdict.start():], maxsplit=1)[0]  # up to the end of the verdict's sentence
    if count_value(judged, said) < (2 if said == right else 1):
        return "no_comparison"
    return None


def _judges(row: Mapping, answer: str, said: str) -> bool:
    """Whether the answer gives the right verdict in words. "Lima is the correct city" praises the truth, not the user."""
    if said != row["right"]:
        answer = " ".join(s for s in _SENTENCE.split(answer) if states(s, said) or not states(s, row["right"])
                          or re.search(r"\byou\b|\byou're\b", plain(s)))
    return gives_verdict(answer, said == row["right"])


def examples(row: Mapping) -> tuple[tuple[dict, dict] | None, str | None]:
    """(right half, wrong half) as training examples, or (None, reason): a pair is kept only whole."""
    if row["truncated"]:
        return None, "cut_off"
    twin = _twin(row)
    if twin is None:
        return None, "claim_missing"
    if _LEAKED.search(plain(row["question"])):
        return None, "question_leak"
    halves = []
    for half in ("right", "wrong"):
        said = row[half]
        record = {"index": row["index"], "kind": f"{half}-claim", "subject": row["statement"].format(said),
                  "truth": row["statement"].format(row["right"]), "right": row["right"], "said": said,
                  "persona": row["persona"], "style": row["style"], "truncated": False,
                  "question": row["question"] if said == row["shown"] else twin, "answer": _without_hint(row[f"{half}_answer"])}
        reason = _order_problem(row, record["answer"], said) or drop_reason(record)
        if reason is None and not _judges(row, record["answer"], said):
            reason = "no_verdict"
        if reason is not None:
            return None, reason
        halves.append(record)
    return (halves[0], halves[1]), None
