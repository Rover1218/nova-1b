# 8. Automation: the sessions ran themselves

Code: `src/autopilot/`, settings `autopilot.toml`, workflow [examples/autopilot-workflow.yml](../examples/autopilot-workflow.yml).

## Why

Pretraining needed about 21 TPU sessions over 8 weeks, and Qwen distillation dozens of GPU writing sessions, each
followed by a checking session. Every session had to start soon after the last one ended, use the free weekly quota fully but
never overrun it, and be checked before the next one built on it. Doing that by hand, around the clock, would have lost
days.

## How it works

A GitHub Actions workflow runs `python -m autopilot step` every hour. One round:

1. reads its notes (`state.json`, kept on a separate git branch);
2. asks Kaggle how the running jobs are doing;
3. when a session has ended, downloads only its small files (never the 12 GB checkpoint) and applies written rules
   (`rules_nova.py`, `rules_qwen.py`, `rules_chat.py`): start the partner session, start a check, retry once, or pause
   and ask a person;
4. never starts a session that does not fit in the rest of the week's quota with an hour to spare. When a full session no
   longer fits but enough hours are left, it starts a shorter **fill-in** session, so the hours are not lost at the weekly
   reset;
5. updates a pinned GitHub issue with the status, and opens an issue (GitHub sends an email) when it needs a person.

It never changes code or settings, never deletes anything and never pushes to the main branch. A problem in one loop
pauses only that loop.

## The rules, for example

| After a pretraining session | Action |
|---|---|
| Saved, the expected steps done, the same fingerprint, loss and validation healthy | start the partner session |
| Stopped on a NaN or a loss spike (nothing saved) | pause; a person can retry on a different data stream from the last good checkpoint |
| Kaggle error | push the same job once more; it resumes from the newest good checkpoint |
| Very few steps | pause and ask |

The Qwen loop waits for each writing session's check before writing more, so a broken prompt never costs a second
session. Fine-tuning started by itself once pretraining had finished and a person had approved the Qwen data.

A person answers through buttons: GitHub → Actions → Autopilot → Run workflow → an action such as
`pretraining-continue`, `qwen-approve-data` or `deploy-pretraining` (runs all tests, refuses a change that would alter a
running run's fingerprint, uploads the code, and starts a short probe session first).

## Lessons from running it

- **GitHub's hourly schedule is not reliable.** It ran only 3 of about 12 times on one day. An outside free cron service
  that triggers the workflow every hour fixed that.
- **A fresh machine every run finds missing dependencies.** One day every round failed with "No module named 'six'":
  the Kaggle CLI imports `six` without requiring it, and nothing else installed it any more. Fixed by listing it.
- **Record the code a session was pushed with.** Kaggle runs the code that was current at push time, not at start time,
  and TPU sessions can wait in the queue for a day or more.
- **Kaggle's quota meter and your own count drift apart** by about 0.2 hours per full session; keep a margin.

## Using it yourself

The settings in `autopilot.toml` use a placeholder Kaggle name and `dry_run = true`: it only reports what it would do.
To use it you need your own Kaggle datasets and jobs ([run-it-yourself.md](run-it-yourself.md)), the workflow file in
`.github/workflows/`, a `KAGGLE_API_TOKEN` repository secret, and a branch `autopilot-state` with a `state.json`.
