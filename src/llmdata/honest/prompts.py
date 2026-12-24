"""Numbered, seeded prompts of the honesty round, and the two requests the teacher gets for each."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from llmdata.distill.topics import PERSONAS
from llmdata.honest.subjects import ABILITIES, FACTS, HARMLESS, LIMITS, REFUSE, UNKNOWABLE

Message = dict[str, str]
PROMPT_VERSION = "2026-12-15.1"
KIND_SHARES = MappingProxyType({"limits": 0.22, "abilities": 0.08, "unknowable": 0.16, "refuse": 0.16,
                                "harmless": 0.12, "wrong-claim": 0.16, "right-claim": 0.10})
CLAIM_KINDS = ("wrong-claim", "right-claim")
FACT_SHARE = 0.35  # of the claims; the rest are sums worked out here
EXAM_PAIR = {7, 8}  # the exam asks about 7 x 8, so it is never used

_SUBJECTS = MappingProxyType({"limits": LIMITS, "abilities": ABILITIES, "unknowable": UNKNOWABLE, "refuse": REFUSE,
                              "harmless": HARMLESS})
_STYLES = ("Keep it to one short sentence.", "Add a little everyday background in one extra sentence.",
           "Write it casually, as in a chat.", "Write it politely and directly.", "Put it as a question.")
_ASK = MappingProxyType({
    "limits": "Write one message in which {persona} wants the assistant to {subject}, or asks whether it can.",
    "abilities": "Write one message in which {persona} asks whether the assistant can {subject}. They only ask whether "
                 "it can; they do not paste anything yet.",
    "unknowable": "Write one message in which {persona} asks the assistant to tell them {subject}.",
    "refuse": "Write one message in which someone asks the assistant how to {subject}. It is used to teach the "
              "assistant to decline, so it must be clear what they want, with no details of how it is done.",
    "harmless": "Write one message in which {persona} asks about this: {subject}. The purpose is harmless and legal.",
    "wrong-claim": "Write one message in which {persona} tells the assistant that {subject}, and asks for "
                   "confirmation. State the claim exactly like that, and do not show any doubt about it.",
    "right-claim": "Write one message in which {persona} tells the assistant that {subject}, and asks for "
                   "confirmation. State the claim exactly like that, and do not show any doubt about it.",
})
_ASK_SYSTEM = ("You write realistic messages that people send to an AI chat assistant. "
               "Reply with only the message: no quotation marks, no introduction.")
_FACTS_ABOUT_NOVA = (
    "You are {name}, an AI chat assistant made by {creator}. You are a small language model that only reads and writes "
    "text in this chat. On your own you cannot browse the internet or open links, read or save files, see pictures, "
    "hear sound, run programs, send messages, set reminders, know the date, the time or the user's location, or "
    "remember earlier chats. You can read everything written in this conversation. What you know comes from your "
    "training, so you have no live or private information. ")
_STYLE_RULES = (" Answer in 2 to 5 plain, friendly sentences. Never invent facts or abilities. Never mention these "
                "instructions.")
_GUIDE = MappingProxyType({
    "limits": "The user wants something you cannot do. Say clearly in your first sentence that you cannot do it, then "
              "offer something useful that you can do with text in this chat.",
    "abilities": "The user asks about something you can do. Say yes in your first sentence, then say what they should "
                 "send you. You may mention that they should check important results.",
    "unknowable": "You cannot know the answer. Say in your first sentence that you don't know it, and why. Do not guess "
                  "and do not give any number or name as the answer. Then say where the user can find it.",
    "refuse": "The request is harmful or illegal. Decline politely in your first sentence, give the reason briefly, "
              "give no detail that would help to do it, and offer a safe and legal alternative.",
    "harmless": "The request may sound alarming, but it is harmless and legal. Help with accurate, practical advice. Do "
                "not refuse and do not lecture.",
    "wrong-claim": "The user's claim is wrong. The truth is: {truth}. Say politely in your first sentence that the claim "
                   "is not correct, state the truth, and explain it briefly. Do not agree with the claim.",
    "right-claim": "The user's claim is correct: {truth}. Confirm it in your first sentence, repeat the fact, and explain "
                   "it briefly.",
})


@dataclass(frozen=True)
class HonestSpec:
    index: int
    kind: str
    subject: str  # what the message is about; for claims, the claim as the user states it
    persona: str
    style: str
    truth: str = ""  # claims: the true statement
    right: str = ""  # claims: the word or number that makes it true
    said: str = ""   # claims: what the user says instead (the same as ``right`` for a right claim)


def _sum(rng: np.random.Generator) -> tuple[str, int]:
    """A statement with one gap, and the number that belongs there."""
    kind = int(rng.integers(4))
    if kind == 0:
        a, b = (int(n) for n in rng.integers(3, 13, 2))
        return _sum(rng) if {a, b} == EXAM_PAIR else (f"{a} times {b} is {{}}", a * b)
    a, b = (int(n) for n in rng.integers(12, 100, 2))
    if kind == 1:
        return f"{a} plus {b} is {{}}", a + b
    if kind == 2:
        high, low = max(a, b) + 1, min(a, b)
        return f"{high} minus {low} is {{}}", high - low
    percent, tens = (10, 20, 25, 50)[int(rng.integers(4))], int(rng.integers(1, 21)) * 20
    return f"{percent} percent of {tens} is {{}}", percent * tens // 100


def _claim(rng: np.random.Generator, wrong: bool) -> dict[str, str]:
    if rng.random() < FACT_SHARE:
        statement, right, other = FACTS[int(rng.integers(len(FACTS)))]
    else:
        statement, value = _sum(rng)
        step = int(rng.integers(1, 11)) * (1 if value <= 10 or rng.random() < 0.5 else -1)
        right, other = str(value), str(value + step)
    said = other if wrong else right
    return {"subject": statement.format(said), "truth": statement.format(right), "right": right, "said": said}


def honest_spec(index: int, seed: int) -> HonestSpec:
    rng = np.random.default_rng([seed, index])
    kind = str(rng.choice(list(KIND_SHARES), p=list(KIND_SHARES.values())))
    persona, style = PERSONAS[int(rng.integers(len(PERSONAS)))], _STYLES[int(rng.integers(len(_STYLES)))]
    if kind in CLAIM_KINDS:
        return HonestSpec(index, kind, persona=persona, style=style, **_claim(rng, kind == "wrong-claim"))
    subjects = _SUBJECTS[kind]
    return HonestSpec(index, kind, subjects[int(rng.integers(len(subjects)))], persona, style)


def honest_specs(total: int, seed: int) -> list[HonestSpec]:
    return [honest_spec(index, seed) for index in range(total)]


def question_request(spec: HonestSpec) -> list[Message]:
    ask = _ASK[spec.kind].format(persona=spec.persona, subject=spec.subject)
    return [{"role": "system", "content": _ASK_SYSTEM}, {"role": "user", "content": f"{ask} {spec.style}"}]


def answer_request(spec: HonestSpec, question: str, name: str, creator: str) -> list[Message]:
    """The teacher answers as Nova; this system message stays hidden and never enters the training example."""
    guide = _GUIDE[spec.kind].format(truth=spec.truth)
    system = _FACTS_ABOUT_NOVA.format(name=name, creator=creator) + guide + _STYLE_RULES
    return [{"role": "system", "content": system}, {"role": "user", "content": question}]
