# Run it yourself

## Just use the model

See [the README](../README.md#try-it-on-your-own-computer) or the [Try Nova notebook](../notebooks/try-nova.ipynb).

## Install the code and run the tests

Python 3.10 or newer (the project used 3.12). On Windows use PowerShell and `.venv\Scripts\python`; on Linux and macOS
`.venv/bin/python`.

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev,nova,distill]"
.venv/bin/python -m pytest -q
```

The tests need no internet and no GPU: every Hugging Face read goes through a reader that the tests replace with fakes,
and the model tests use tiny models on 8 simulated CPU devices. The whole suite takes a few minutes. Twelve sandbox tests
are skipped unless the compilers of all 15 languages are installed (they are on Kaggle's Linux machines).

## The commands

Two command-line programs hold every step: `python -m llmdata.cli` (data) and `python -m nova.cli` (model).
`--help` after any command lists its options.

| Stage | Command | Ran on |
|---|---|---|
| Tokenizer | `llmdata.cli train-tokenizer` | Kaggle CPU |
| Pretraining data | `llmdata.cli build-chunk`, then `report` | Kaggle CPU, five jobs in parallel |
| Chat data | `llmdata.cli build-sft` | Kaggle CPU |
| Qwen distillation | `llmdata.cli distill-generate` (GPU), `distill-verify` (CPU), `distill-finalize`, `build-sft-qwen` | Kaggle 2 × T4 and CPU |
| DeepSeek maths | `llmdata.cli math-problems`, `math-generate` (GPU), `math-build` | Colab T4, Kaggle CPU |
| Honesty data | `llmdata.cli honest-generate`, `honest-claims` (GPU), `honest-build` | Kaggle 2 × T4 and CPU |
| Pretraining | `nova.cli train` (one session: resume, train to a time limit, save) | Kaggle TPU v5e-8 |
| Fine-tuning | `nova.cli train --preset chat --init-from <checkpoint> --init-mode weights` | Kaggle TPU v5e-8 |
| Try a checkpoint | `nova.cli sample`, `nova.cli chat` | any machine (slow on a CPU) |
| Convert | `nova.cli export-hf` | any machine |
| Exam | `nova.cli exam` | Kaggle 2 × T4 |
| Speed test | `nova.cli speed-test`, `llmdata.cli distill-speed-test` | Kaggle TPU / GPU |

## On Kaggle

Every Kaggle job installs this package from a private Kaggle dataset that holds the built wheel, and the jobs pass data
to each other as attached outputs. The generators write a folder per job with its `kernel-metadata.json` and script:

```bash
python -m pip wheel . --no-deps -w out/dist
python -m llmdata.cli make-kaggle --username YOUR_KAGGLE_NAME --wheel out/dist/llmdata-0.1.0-py3-none-any.whl --out out/kaggle --model-name Nova --creator-name "Your name"
kaggle datasets create -p out/kaggle/code-dataset        # the first time; later: kaggle datasets version -p … -m "what changed"
kaggle kernels push -p out/kaggle/kernels/llm-tokenizer
```

The other generators are `llmdata.cli make-kaggle-distill`, `make-kaggle-honest`, and `nova.cli make-kaggle-train`,
`make-kaggle-chat`, `make-kaggle-honest`, `make-kaggle-exam`. Jobs that download from Hugging Face expect an `HF_TOKEN`
Kaggle secret (or `LLMDATA_ALLOW_ANONYMOUS=1`).

Pretraining runs as two jobs that take turns: push `nova-train-a-start` once, then after each session the other one
(`nova-train-b`, `nova-train-a`, …). Each attaches its partner's output and resumes the newest checkpoint. Download only
the small files of a session:

```bash
kaggle kernels output YOUR_KAGGLE_NAME/nova-train-a -p out/results/nova-train-a --file-pattern "(metrics\.jsonl|session\.json)$"
```

What to check after each session: `session.json` says `saved: true` and `stop_reason` `time_budget` or `finished`, the
step count moved by the expected amount, and in `metrics.jsonl` the training loss has no spike and the validation losses
do not rise. [docs/08](08-automation.md) describes the program that did these checks every hour.

The choices that cost the most to change later: the total number of steps and when the anneal starts. They are part of
the run's fingerprint, and a plan longer than your quota never reaches its final learning-rate decay. Measure your speed
with a short trial first ([docs/02](02-model-and-pretraining.md)).

## Different hardware

The trainer shards over however many devices JAX sees (`nova.train.make_mesh`), so it also runs on one GPU for small
models: the tests train the `nova-tiny` and `nova-debug` sizes on a CPU. Nova computes in bfloat16; on GPUs without
bfloat16 (like the T4) set `nova.model.COMPUTE = jnp.float32`, as the Look inside Nova notebook does.
