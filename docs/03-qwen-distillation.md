# 3. Qwen distillation: tested code from a bigger model

Code: `src/llmdata/distill/` (`prompts`, `topics`, `templates`, `generate`, `parse`, `assemble`, `sandbox`, `verify`,
`kaggle`, `commands`, `speed`). Ran from 14 October to 28 November 2026 on Kaggle's free GPUs (2 × T4) and CPUs.

## Why

The Hugging Face chat data is good for conversation but light on code that is known to work. A stronger open model can
**write** more examples. Nova learns from that text only: the teacher's weights never enter Nova. And every code answer
is run before Nova may learn from it.

## The teacher

Two candidates wrote the same 150 tasks (10 per language), and their answers went through the same checker:

| | Qwen3.5-9B (chosen) | Qwen3-8B |
|---|---|---|
| Tests passed (of 150) | 55 | 65 |
| Tokens per kept answer | about 530 | about 240 |
| **Kept tokens per GPU-hour** | **about 150,000** | about 96,000 |

Qwen3.5-9B (Apache 2.0, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`) won on what mattered: useful tested text per
hour of the free quota. It fits Kaggle's two T4s in 16-bit with vLLM 0.31.0; larger Qwen models start at 27B and do not.

## How an answer is checked

```mermaid
flowchart TD
    A["Teacher's answer"] --> T{"Tags readable?"}
    T -- no --> X1["drop"]
    T -- yes --> C{"Exactly one code block<br/>in the solution?"}
    C -- no --> X2["drop"]
    C -- yes --> P["Assemble one program:<br/>solution + tests"]
    P --> R{"Compiles and passes<br/>in the sandbox?"}
    R -- no --> X3["drop"]
    R -- yes --> N{"Do the tests alone<br/>also pass?"}
    N -- yes --> X4["drop: the tests do not use the solution"]
    N -- no --> F{"Text filters OK?<br/>identity, refusal, length, duplicate"}
    F -- no --> X5["drop"]
    F -- yes --> K["Keep for Nova"]
```

- The teacher answers in tags (`<task>`, `<solution>`, `<tests>`, …). The checker joins solution and tests into one
  program per language: it drops test lines that import the solution from another file, moves imports to the top where a
  language needs it (Java, C#, Swift, Go), and gives SQL tests the query in a variable.
- The program runs as an unprivileged user, without secrets in its environment, in its own folder, with time and memory
  limits. Assertions are switched on (Java `-ea`, PHP `zend.assertions=1`).
- **The tests must fail without the solution.** Otherwise a test like `assert True` would let any solution through. For
  "fix the bug" tasks the buggy code must fail and the fix must pass.
- Then text filters: Qwen calling itself Qwen, refusals, leftover tags, unclosed code fences, too long, duplicates,
  benchmark copies, personal data.

## Getting the checker right took six rounds

The first test run kept almost nothing. Each fix came from reading the failures:

| Problem | Cause | Fix |
|---|---|---|
| vLLM crashed: PyTorch CUDA 13 vs torchaudio CUDA 12.8 | installing vLLM upgraded torch but not Kaggle's torchaudio | uninstall torchaudio |
| "max_num_seqs (256) exceeds available Mamba cache blocks (152)" | Qwen3.5's hybrid layers need cache slots per answer | write 64 answers at once (later 128) |
| Only 10 of 69 answers copied the solution into the tests, as the prompt asked | Qwen naturally writes tests as a separate file | tests became a separate block; the checker joins them |
| Missing closing tags and code fences | a model habit | tolerant parsing |
| Python-style `assert x == y` in JavaScript, Swift and Bash | the prompt's example was in Python only | an example in each task's own language |
| Apple-only frameworks, external crates, Bash scripts that need arguments | the prompt was too vague | "Linux and the standard library only; Bash: functions only" |
| Qwen pasted our instructions as the task; 15 such answers passed | tag descriptions inside the tags read like ready-made text | instructions as a list; copied tasks dropped |
| 65% code prompts gave only 33% code tokens | chat answers are long and almost always kept | 89% code prompts |

Kept answers on the same 150 tasks: 22 → 33 → 43 → 55.

## The big run

| | |
|---|---|
| Prompts | 168,500 in 337 shards of 500; a shard is the unit of saving and resuming |
| Mix | 89% code prompts in 15 languages, 11% English chat; code tasks: implement, fix a bug, explain, write tests, translate |
| Speed | about 33 minutes per shard; 128 answers at once; 3 GiB of key/value cache per T4 (4 GiB ran out of memory) |
| Sessions | writing and checking jobs alternated, about 13 shards per writing session, about 50 shards a week on the 30-hour GPU quota |

A trick worth knowing: telling vLLM the model gets **text only** freed the vision encoder's memory: the key/value cache
grew from 99,793 to 154,530 tokens and writing got 21% faster.

## Result: 80,865 kept answers, 52.6M tokens

| | |
|---|---|
| Kept | 80,865 of 168,500 (48%) |
| Code | 37.2M tokens (71%): Python 5.7M, Markdown 5.1M, Java 3.1M, JavaScript 2.7M, C++ 2.6M, TypeScript 2.5M, C# 2.2M, PHP 2.1M, C 2.0M, Go 1.7M, Rust 1.7M, SQL 1.6M, Ruby 1.5M, Shell 1.4M, Swift 1.2M |
| Chat | 15.4M tokens (29%) |
| Pass rates by task | chat 85-95%, explain 87-100%, implement 25-52% (C and C++ lowest, mostly compile errors), translate 23-43%, write tests 7-25%, fix a bug 2-22% |

Reading 40 random conversations by hand: the tested code was correct; about 15-16 of 20 chat answers were fully
accurate, the rest had small factual slips ("label calories come from a bomb calorimeter"). The facts are those of a 9B
model answering from memory, which is why Nova repeats some of them.
