# 9. Lessons and mistakes

What we would tell someone starting the same project on free compute.

## Planning

- **Run a short trial before the long run.** 1.5 TPU hours proved that the model fits, learns, saves and resumes. A bug
  found in week 3 would have cost weeks of quota.
- **Measure before tuning.** The first sessions were slow, and the cause was not the model: reading the data one window
  at a time took longer than computing a step. Parallel reads raised the speed from 50,000-66,000 to a steady 73,300
  tokens per second.
- **Fix the plan's fingerprint before session 1.** Total steps, the schedule and the data phases decide every step's
  learning rate and batch, so they cannot change mid-run. A plan longer than your quota never reaches its learning-rate
  decay, which gives a large part of the final quality.
- **Choose a teacher by useful output per GPU-hour**, not by pass rate. The teacher with the lower pass rate wrote longer,
  richer answers and gave 50% more kept text per hour.

## Data

- **Read the failures.** Six rounds of reading rejected answers raised the kept Qwen answers on a 150-task test from 22 to
  55 ([docs/03](03-qwen-distillation.md)). Most problems were in our prompt and checker, not in the teacher.
- **A test that passes without the solution proves nothing.** Requiring the tests to fail on their own removed a whole
  class of fake passes.
- **The share of prompts is not the share of tokens.** 65% code prompts gave 33% code tokens, because chat answers are
  longer and almost always kept.
- **Look at what a model learned, not only at the score.** The first honesty round raised the score from 33% to 85% by
  teaching a phrase, not a skill ([docs/06](06-honesty-round.md)). Testing both the true and the false version of each
  claim exposed it.

## Kaggle

- **TPU sessions queue for hours or days** (15 hours for the trial, more than 2 days for one honesty run). One batch TPU
  session per account, queued ones included: a second push is refused.
- **A job runs the code that was current when it was pushed**, not when it starts.
- **Secrets often do not carry over** to versions pushed with the command line. Jobs that need none are simpler.
- **The editor's "Run All" is an interactive session**: its files are not kept, and it holds the accelerator while open.
  Use "Save Version", then close the tab.
- **Do not cancel quiet runs.** The live log is unreliable; a vLLM shard prints nothing for half an hour unless you add
  progress lines.
- **After uploading a new code package, wait until `kaggle datasets files` shows the new size.** "Ready" can come first,
  and jobs then install the old one.
- **Never download a training job's whole output.** It holds a 12 GB checkpoint; filter for the small files.
- On Windows, PowerShell 5.1's `Out-File` writes a byte-order mark into JSON, which Kaggle rejects.

## Colab

- **The free GPU stops after a usage limit**, often after 1.5-2 hours in later sittings. Save every finished batch
  (Google Drive) and make the notebook resume where it stopped.
- The T4 has no bfloat16: compute in float32 there (fast enough for a 1B model).

## Tests

- More than 1,000 tests run on a CPU in minutes with tiny models and fake data, so every change was checked before it
  reached a 9-hour session. Compare computed numbers with a tolerance, never exactly: different processors round
  differently, and an exact comparison once failed a deploy over a difference of 1e-10.
