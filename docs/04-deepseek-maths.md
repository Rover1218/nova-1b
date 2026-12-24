# 4. DeepSeek maths: only right answers

Code: `src/llmdata/mathset/` (`problems`, `stage2`, `generate`, `check`, `build`, `commands`). Notebook:
[deepseek-math-distillation.ipynb](../notebooks/deepseek-math-distillation.ipynb). Ran from 5 to 26 November 2026 on
Colab's free T4.

## Why

Maths was Nova's weakest area. Maths has an advantage over chat: the right answer is known, so an answer can be checked
without anyone reading it. DeepSeek-R1-Distill-Qwen-1.5B (MIT licence) is small enough to run fast on a free T4 and strong
at school maths. It solved two kinds of problems with known answers:

- **GSM8K**: 7,473 school word problems written by people (the training split; the 1,319 test problems were kept out).
- **DeepMind's mathematics_dataset**: 10,000 generated problems (unit conversion, algebra, arithmetic).

## How

| | |
|---|---|
| Model | DeepSeek-R1-Distill-Qwen-1.5B, revision `ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`, fp16, vLLM 0.31.0 |
| Sampling | temperature 0.6, top-p 0.95, at most 4,096 tokens per answer |
| Attempts | GSM8K twice per problem; then two more tries for problems no attempt solved. DeepMind once, then one more try |
| Saving | every finished shard to Google Drive (and a private Kaggle dataset); each new run resumes where the last stopped |
| Speed | 857-920 tokens per second; about 16-17 minutes per 500-answer GSM8K shard |

Colab's free GPU stops after a usage limit (the first sitting ran about 5.5 hours, later ones often 1.5-2 hours). It
took at least six sittings over three weeks. Because each shard is saved before the next begins, no work was ever done
twice.

| Pass | Shards | Result |
|---|---|---|
| GSM8K × 2 | 30 | 80-88% of attempts kept; 6,829 of 7,473 problems (91.4%) solved at least once |
| GSM8K top-up, the 644 unsolved | 3 | 227 more solved: 7,056 (94.4%) |
| DeepMind × 1 | 40 | 74-80% kept, only 1-3% wrong, 19-23% cut off at the token limit; 7,811 (78.1%) solved |
| DeepMind top-up, the 2,189 unsolved | 9 | 40-48% solved per shard |

DeepMind's "easy" conversion problems needed answers as long as GSM8K's word problems (about 2,500 tokens), because the
model thinks at length before answering.

## Checking and building

Every attempt was checked again on Kaggle's CPU (`math-build`):

| | Attempts | Kept |
|---|---|---|
| GSM8K | 16,234 | 12,832 |
| DeepMind | 12,189 | 8,773 |
| **All** | **28,423** | **21,605 (76%)** |

Dropped: cut off at the token limit 4,997, wrong final answer 1,456, near-duplicate of another solution to the same
problem 233, not exactly one boxed answer 67, repetitive 52, sharing a 13-word run with a GSM8K **test** question 8,
Chinese/Japanese/Korean text 4, too long 1.

The kept answers keep their working (DeepSeek's private thinking before `</think>` is removed) and end with "The answer
is N". The result: 21,368 training and 237 validation conversations, 6.46M tokens. Both solutions of one problem are in
the same split, so validation is not a copy of training.

An example of a kept answer:

> **Q:** How many millennia are there in 275.2925 years?
>
> To determine how many millennia are in 275.2925 years, we start by noting that one millennium is 1,000 years. […]
> 275.2925 / 1000 = 0.2752925 […]
>
> The answer is 0.2752925.

After fine-tuning, Nova solves 11.9% of the 1,319 GSM8K test problems. That is small: a 1B model that writes out its
working is still a weak calculator.
