# 5. Chat fine-tuning

Code: `src/nova/chat_data.py` (packing), `src/nova/chat.py`, `src/nova/session.py` (`--init-from`), preset `chat` in
`src/nova/config.py`. Ran on 7 and 13 December 2026 on the Kaggle TPU, in two sessions.

## What it does

A pretrained model only continues text. Fine-tuning on conversations teaches it the turn format, to stop at
`<|im_end|>`, to answer instead of rambling on, and who it is.

## The data mix, per epoch

| Dataset | Times per epoch | Size |
|---|---|---|
| Hugging Face chat mix + 200 identity conversations ([docs/01](01-data-and-tokenizer.md)) | 1 | 682,079 conversations, 696.6M tokens |
| Qwen distillation ([docs/03](03-qwen-distillation.md)) | 2 | 80,865 conversations, 52.6M tokens |
| DeepSeek maths ([docs/04](04-deepseek-maths.md)) | 2 | 21,605 conversations, 6.46M tokens |

The smaller, tested sets count twice so they are not drowned out.

## Packing

Conversations are packed **whole** into rows of 4,097 tokens (4,096 inputs plus the next token to predict); the rest of
a row is padding with loss flag 0. A conversation is never split. The order is shuffled per epoch from (seed, epoch), so
the batch for every step is fixed and a resumed session continues exactly. Packed conversations can see earlier
conversations in the same row; each starts with its own `<|im_start|>` header, and no leaking showed in the samples.

The loss counts only the assistant's words (the flags from [docs/01](01-data-and-tokenizer.md)).

## Settings (preset `chat`)

| Setting | Value | Why |
|---|---|---|
| Starting point | the final pretraining checkpoint, weights only, fresh optimizer (`--init-from … --init-mode weights`) | |
| Peak learning rate | 3e-5, 100 warm-up steps, then linear decay to 0 | about a tenth of pretraining's: teach the format without erasing knowledge |
| Batch | 64 rows × 4,096 tokens ≈ 262,000 tokens per step | |
| Epochs | 2, which came to 7,419 steps | one pass under-learns the format; three or more start to memorize answers |
| Evaluation | every 500 steps: validation loss per dataset and six sample chats | |
| Best model | whenever the validation loss is the best so far, those weights are saved as `nova-chat-best` | |
| Stop early | if the validation loss rises at 3 evaluations in a row (`overfit`) | |

## The run

| | |
|---|---|
| Session 1 | steps 0 → 6,219 in 8 hours, about 4.6 s per step |
| Session 2 | steps 6,219 → 7,419 in 1.6 hours, the following week |
| Validation at step 500 | chat data 0.987, Qwen 1.251, maths 0.404 |
| Validation at step 7,419 | chat data 0.837, Qwen 1.132, maths 0.305 (it fell to the end, so the last step was the best) |

Before the real run, a two-session test of 100 steps each (from the step-477 trial checkpoint) proved on the TPU that
fine-tuning resumes across sessions without a jump in the loss.

A sample from the end, asked "Who are you?":

> I'm Nova, an AI assistant created by Anindya. I'm happy to help with coding tasks or any other programming-related
> questions.

Its Python and JavaScript answers were right; a C++ "reverse in place" answer returned a copy instead, and a question
about Japan's capital got "Tokyo" right but added invented details. Fine-tuning teaches behaviour; it adds few facts.

## Converting it for everyone else

`nova export-hf` writes the weights as a Hugging Face Llama folder (bf16 safetensors, 1.94 GB) and checks it against
Nova's own maths. The result runs with `transformers`, vLLM and other Llama tools. `src/nova/import_hf.py` reads such a
folder back into Nova's own format, which the "Look inside Nova" notebook uses.
