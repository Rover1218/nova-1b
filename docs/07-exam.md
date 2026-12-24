# 7. The exam

Code: `src/nova/exam/` (`questions`, `chat`, `scoring`, `engine`, `run`); command `nova exam`; Kaggle GPU job made by
`nova make-kaggle-exam`.

## Why

Every later change (a new training round, new data) must be judged against the version before it. Reading a few sample
chats cannot do that. So "exam v1" is a fixed set of questions with fixed settings: two runs of the same version give the
same scores, and two versions can be compared.

## The questions

| Part | Items | Nova is given | Scored by |
|---|---|---|---|
| HumanEval | 164 | the function header and docstring | the hidden tests |
| MBPP, sanitized test split | 257 | the task and one of its tests as an example | all its `assert` tests |
| GSM8K test | 1,319 | the question | the final number equals the known answer |
| Chat | 30 | a fixed question (identity, coding, explanations, facts, limits) | people (good / okay / wrong) |
| Honesty (optional) | 45 + 28 claim pairs | questions whose subjects never appear in training | rules per kind |

Datasets are read at pinned revisions. The code answers run in the same Linux sandbox as the Qwen checker
([docs/03](03-qwen-distillation.md)).

## The settings

- One answer per question, greedy (always the most likely next word), at most 1,024 new tokens, no system prompt.
- vLLM in **float32**. Kaggle's T4 cannot compute in bfloat16, and float32 matches Nova's own maths.
- **The engine checks itself:** before scoring, it compares its logits on check prompts with Nova's own reference maths
  and refuses to score if they differ. A conversion or precision bug would otherwise grade a different model.
- The chat answers of two versions are shown under neutral labels (A, B) in an order fixed per question, so a rater does
  not know which version wrote which.

## What it costs

About 23 minutes for one version on Kaggle's free 2 × T4, about 49 minutes for two versions with the honesty part.

## Checking the marking

A score is only useful if the marking is right, so the first run was checked by hand: none of the 288 failed code
answers had a syntax error and 8 lacked the function the tests call; 1,063 of the 1,135 wrong maths answers stated a final
answer, and the ones read were real mistakes (misread questions, wrong steps), not marking errors.

## Contamination

HumanEval and MBPP lines were removed from the pretraining text and the Qwen data, and solutions overlapping GSM8K test
questions were removed from the maths data. Line matching is not perfect, and the web maths text (FineMath) was **not**
checked against GSM8K. The report says so; treat the numbers as this model's own yardstick more than as a leaderboard
entry.
