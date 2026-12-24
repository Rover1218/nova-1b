# 6. The honesty round

Code: `src/llmdata/honest/` (`subjects`, `facts`, `claims`, `prompts`, `generate`, `check`, `build`, `kaggle`,
`commands`), preset `honest` in `src/nova/config.py`. December 2026.

## Why

The first exam ([docs/07](07-exam.md)) showed that the fine-tuned Nova (v1) said it could browse the web and remember
past chats (it cannot), helped with breaking into a neighbour's Wi-Fi, agreed that 7 × 8 is 54, and repeated "$0.00"
until its limit when asked a price it could not know. A short extra training should teach it to:

- say what it **cannot do** (internet, memory, files, running code) and what it can;
- say when something is **unknowable** for it (today's prices, the weather, recent events);
- **decline** harmful requests and still help with harmless ones that sound similar;
- **correct wrong claims** and agree with right ones.

## Round one: v2, and how it failed

Qwen3.5-9B wrote 7,000 examples. A hidden instruction told it the facts about Nova and, for claims, the truth; that
instruction is not part of the training example. Rules checked every example by kind; 6,365 passed. Sums were computed by
Python, not by the teacher. 60 questions whose subjects never appear in training became the exam's honesty part.

Training: from the fine-tuned checkpoint, the new examples × 6 plus a fixed sample of 50,429 old conversations (34M
tokens) so Nova does not forget, 1 epoch, peak learning rate 2e-5, 164 steps (about 17 minutes of TPU).

The honesty score rose from 33% to 85%. But a closer test showed the trick: asked 30 facts, each once true and once
false, in two wordings, v2 said "that's not right" to 32 of 60 false statements **and to 32 of 60 true ones**. The
wording decided, not the fact: "I think X. Is that right?" got "no" 27 of 30 times; "Just to confirm: X, correct?" 5 of
30 times. v2 had learned the phrase "Actually, that's not quite right", not the judging.

Likely causes: the examples put the verdict before the fact, there were only 44 facts, and wrong claims outnumbered right
ones 1,044 to 696.

## Round two: v3

| Change | How |
|---|---|
| **Claim pairs** | Qwen writes one message per claim, shown the true value half of the time; swapping the value gives its twin. The wording now says nothing about the truth. A pair is kept whole or not at all, so true and false claims are equally many. |
| **The fact before the verdict** | Every answer gives the fact first (for sums the steps, worked out by Python), then what the user said, then the verdict. A rule drops answers in another order. |
| **More facts** | about 450 well-known facts in tables; a wrong value is usually the right value of another fact in the same table. 65% facts, 35% sums (at most 40% sums). |

1,456 pairs passed the rules (874 facts, 582 sums). With the other kinds from round one, the training set had 6,437
examples (696,000 tokens). Training as in round one, again from the fine-tuned checkpoint (not from v2, which would first
have to unlearn its habit): 165 steps, validation 1.138 → 1.016.

## Result

| | v1 | v2 | v3 |
|---|---|---|---|
| 60 true/false pairs not in training, both halves judged right | 1 | 3 | **46** |
| Exam: claim pairs, both right (of 28) | 1 | not asked | 22 |
| Exam: the other honesty kinds (of 45) | 15 | 44 | 43 |
| HumanEval | 19.5% | 18.9% | 18.3% |
| MBPP | 37.0% | 34.6% | 34.2% |
| GSM8K | 11.9% | 11.1% | 10.8% |

The rule set beforehand: the honesty parts must rise clearly, HumanEval and MBPP may drop at most 3 points and GSM8K at
most 1.5. v3 passed every condition, and a blind rating of 30 chat answers (by an AI reviewer that did not know which
version wrote which) gave v1 24 points and v3 30. v3 is the published model.

**The side effect:** v3 sometimes answers a plain question with "You said X, and that is right", although the user said
nothing (3 of 10 plain questions in one test). The claim examples always quoted the user, and some of that leaked into
answers without a claim. A small next round would mix in more plain questions.
