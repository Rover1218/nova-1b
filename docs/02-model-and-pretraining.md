# 2. The model and pretraining

Code: `src/nova/` (`model.py`, `loss.py`, `data.py`, `reader.py`, `prefetch.py`, `schedule.py`, `train.py`,
`session.py`, `checkpoint.py`, `generate.py`, `config.py`). Pure JAX 0.11.2 with Optax (optimizer) and Orbax
(checkpoints).

## The model

```mermaid
flowchart TB
    T["Token ids, up to 4,096"] --> E["Embedding table<br/>32,768 × 2,048"]
    E --> X
    subgraph L["Repeated 20 times"]
        direction TB
        X["layer input"] --> N1["RMSNorm"]
        N1 --> A["Attention with RoPE<br/>16 query heads, 4 key/value heads"]
        A --> R1(("+"))
        X --> R1
        R1 --> N2["RMSNorm"]
        N2 --> F["SwiGLU feed-forward<br/>2,048 → 5,632 → 2,048"]
        F --> R2(("+"))
        R1 --> R2
    end
    R2 --> NF["Final RMSNorm"]
    NF --> O["Scores for all 32,768 tokens<br/>(same table as the embedding)"]
```

| Choice | Why |
|---|---|
| Grouped-query attention, 4 key/value heads for 16 query heads | the memory for past text while chatting is 4 times smaller; the quality loss is tiny |
| SwiGLU, hidden size 5,632 (≈ 2.75 × 2,048) | better than GELU at the same parameter count; a multiple of 128 suits the TPU |
| RoPE, θ = 500,000 | encodes positions; a large θ helps the 4,096-token context |
| Tied embeddings | input and output share one table of 67M numbers, which helps small models |
| Pre-norm RMSNorm | simpler and more stable than LayerNorm |

Parameters by hand: each layer has 4.19M (query) + 2.10M (key and value) + 4.19M (output) + 34.6M (SwiGLU) = 45.1M,
× 20 layers = 902M, plus the 67M embedding table: 968,968,192 in total.

It matches Hugging Face's `LlamaForCausalLM` exactly, so `nova export-hf` (`src/nova/export_hf.py`) converts it by
transposing the matrices and renaming them. The export checks itself: a NumPy forward pass written the Hugging Face way
must match Nova's own logits (they agreed within 1.7e-4, with the same next token everywhere).

## Training settings

| Setting | Value | Why |
|---|---|---|
| Batch | 524,288 tokens per step, split into micro-batches whose gradients are added up | a large batch gives a smooth gradient |
| Steps | 65,000 ≈ 34.1B tokens, about 35 tokens per parameter | past the "compute-optimal" 20: a smaller model that is better for its size |
| Optimizer | AdamW, β1 0.9, β2 0.95, weight decay 0.1, gradient clipping 1.0 | the proven default for language models |
| Learning rate | WSD: 2,000 warm-up steps to 3e-4, constant, then linear decay to 0 over the last 10,000 steps | unlike cosine, WSD does not need the total length fixed in advance for most of the run |
| Loss | cross-entropy + 1e-4 × z-loss, logits in float32, computed 512 positions at a time | z-loss keeps the raw scores from drifting large, a known cause of blow-ups |
| Precision | bfloat16 maths, float32 weights and optimizer state | small updates would round to zero in bfloat16 |
| Main phase, steps 0 to 55,000 | 2,048-token context; code 46.5%, web 38%, textbooks 10.5%, maths 5% | |
| Anneal, steps 55,000 to 65,000 | 4,096-token context; code 45%, web 25%, textbooks 20%, maths 10%; learning rate falls to 0 | long context is costly, so it is learned at the end, together with the cleanest data |
| Sharding | FSDP over the 8 chips of a TPU v5e-8 | weights + Adam's two moments in float32 are 11.6 GB, about 1.45 GB per chip |
| Safety | a NaN or a sudden loss spike stops the session without saving | a bad checkpoint is never kept |

The batch for every step is a pure function of (seed, step), so a session that resumes from a checkpoint sees exactly
the batches it would have seen without stopping. No data-loader state is saved.

## Sessions on a free TPU

Kaggle gives 20 TPU hours a week and ends a session after about 9 hours, and a job cannot read its own earlier output.
So two jobs took turns ("ping-pong"): `nova-train-a` attached the output of `nova-train-b`, resumed its newest checkpoint,
trained for 8 hours 15 minutes, and saved; then `nova-train-b` did the same with `nova-train-a`'s output. Each session
checks a fingerprint (the config hash) of the model, the steps, the schedule and the optimizer settings, and refuses a
checkpoint made with different ones.

The run took about 21 sessions from 14 October to 6 December 2026: two full sessions a week, plus a shorter session
whenever a week's last hours would otherwise have expired.

## A trial first

Before the long run, a 300-step trial and a resume test (about 1.5 TPU hours) proved that the model fits in memory, the
loss falls, and a checkpoint saves and resumes exactly:

- the loss started at 10.45, the value of blind guessing among 32,768 tokens (ln 32,768 ≈ 10.4), and fell to 5.5;
- saving the 12 GB checkpoint took about 4.6 minutes;
- the second job continued the loss curve with no jump.

The trial's checkpoint became the start of the real run (same fingerprint).

## The speed work

The first sessions ran at 50,000-60,000 tokens per second, and the speed rose slowly within every session. Two things
held it back, both found by measuring:

| Problem | Fix | Effect |
|---|---|---|
| The data was read one window at a time while the TPU waited: 40 s of reading per step on a fresh machine, more than the 7 s of computing | 16 threads read in parallel, and the next steps' data is read ahead (`reader.py`, `prefetch.py`) | 2.9 s per step, and the TPU never waits (`data_wait_s` 0.0) |
| Unknown best compute settings | a speed-test job (`nova speed-test`) timed every combination of piece size and recomputation | the existing settings were already the fastest; turning recomputation off ran out of memory |

After the fix: **73,300 tokens per second** from the first minute (MFU 0.317, the share of the TPU's peak actually used),
and about 57,000 in the 4,096-token anneal. MFU is computed as (6 × parameters + 12 × layers × width × context) × tokens
per second ÷ the peak of 8 chips × 197 TFLOPS.

## Results

Validation loss at the end: code 1.062, maths 1.716, textbooks 1.355, web pages 2.421. All four fell until the last step,
and the anneal brought a clear extra drop (see the chart in the README). Training loss: 10.45 at step 10, 2.98 at step
1,000, 1.94 at step 10,000, 1.83 just before the anneal, 1.456 at the end.

The full numbers: [data/validation-loss.csv](data/validation-loss.csv) (every evaluation) and
[data/training-loss.csv](data/training-loss.csv) (every 50 steps, with the learning rate, gradient norm and speed).

What a pretrained model does: it **continues** text. Asked "def fibonacci(n):" at the end of pretraining, it wrote a
correct recursive Fibonacci function; at step 2,000 it wrote `return [1, 2, 3, 4, 5, …`. It cannot chat yet: that comes
from fine-tuning.
