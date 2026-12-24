# 1. Data and tokenizer

Code: `src/llmdata/` (`tok.py`, `sources.py`, `units.py`, `textclean.py`, `pii.py`, `build.py`, `shards.py`, `sft.py`,
`report.py`). Everything ran as Kaggle CPU jobs in October 2026: the full build took one night.

## The tokenizer

A model reads numbers, not letters. The tokenizer cuts text into pieces (tokens) and numbers them:

```
"def add(a, b):"  →  "def" " add" "(" "a" "," " b" "):"  →  7 numbers
```

Nova's tokenizer is a **byte-level BPE** tokenizer made with Hugging Face's `tokenizers` library:

1. Start with the 256 possible bytes as tokens, so no text is ever "unknown" (any language, emoji, binary junk).
2. Count every pair of neighbouring tokens in about 2 billion characters of training text.
3. Merge the most frequent pair into a new token, and repeat. Nova has 32,496 merges.

| | |
|---|---|
| Vocabulary | 32,768 = 16 special tokens + 256 bytes + 32,496 merges |
| Why 32,768 | big enough to compress code and English well, and every token id fits in 2 bytes (`uint16`), which halves the size of the data files |
| Training text | about 2 billion characters, drawn in the pretraining mix's proportions, never from validation data |
| Normalization | none: decoding gives back exactly the original bytes (tabs, Windows line ends, emoji) |
| Numbers | the GPT-4 split pattern with **digits split one by one** ("2025" is `2 0 2 5`), which makes arithmetic easier to learn |
| Special tokens | `<|endoftext|>` (0) between documents, `<|im_start|>` (1) and `<|im_end|>` (2) for chat turns, `<|pad|>` (3), 12 spares |

One safety rule: if a document or a user types the literal text `<|im_end|>`, it is encoded as ordinary characters, never
as token 2. Only our own code inserts special tokens, so nobody can fake the end of a turn. The tests check this
(`tests/test_tok.py`).

Characters per token, measured on a sample (higher means fewer tokens for the same text): textbooks 5.09, C# 4.48, web
4.39, Swift 4.02, Java 3.96, Python 3.73, C++ 3.41, maths 3.31, Go 3.15, Markdown 2.86, SQL 2.40.

## The pretraining data: 29,006,827,905 tokens

| Group | Source | Tokens |
|---|---|---|
| Code, 15 languages | Stack-Edu, permissive licences only | 13.5B (Python 4.0B, Java and C++ 1.2B each, … Bash 0.3B) |
| Web | FineWeb-Edu (deduplicated, from the SmolLM corpus) | 11.0B |
| Textbooks | Cosmopedia v2 (from the SmolLM corpus) | 3.0B |
| Maths | FineMath 4+ | 1.5B |

The 15 code languages: Python, Java, C++, JavaScript, C, C#, TypeScript, PHP, Go, Rust, Ruby, Swift, SQL, Markdown and Bash.

### How a document becomes tokens

```mermaid
flowchart TD
    HF["Hugging Face Parquet files<br/>pinned dataset revisions"] --> R["Read row groups over HTTP<br/>1,000 rows each, 16 threads, retries"]
    R --> S{"Validation row group?"}
    S -- yes --> VAL["val.bin, never trained on"]
    S -- no --> L{"Code with a<br/>permissive licence?"}
    L -- no --> X1["dropped"]
    L -- yes --> D{"Copies HumanEval or MBPP?"}
    D -- yes --> X2["dropped"]
    D -- no --> P["Scrub emails, public IPs, secret keys"]
    P --> T["Tokenize, add <|endoftext|>"]
    T --> W["uint16 shards, at most 500M tokens each<br/>+ manifest.json"]
```

1. **Reading.** Every source is pinned to an exact dataset commit, so a rebuild reads identical data. Files are read in
   row groups with HTTP range requests and never downloaded whole: one Python file is 48 GB, and even its index is 69 MB.
2. **Validation split.** Each source's row groups are shuffled with a fixed seed; the first few become validation data.
   They are never trained on and never used for the tokenizer, so the validation loss is honest.
3. **Licence filter.** Code keeps only rows marked permissive (MIT, Apache, BSD, …). This drops 47% (Rust) to 86% (C) of
   rows.
4. **Decontamination.** Every line of 40 or more characters from HumanEval and MBPP is collected. A document with two or
   more such lines is dropped: 60 Python files and 42 chat conversations. Otherwise Nova could memorize the exam answers.
5. **Personal data.** Emails become `<EMAIL>`, public IPv4 addresses `<IP>` (private ones like 192.168.x and version
   numbers are kept), and keys (AWS, GitHub, Slack, Google, OpenAI-style, Hugging Face, Kaggle, PEM private keys) `<KEY>`.
   This ran on code, textbooks, maths and chat data, but not on web text, which FineWeb already anonymizes. In total about
   1,068,000 emails, 171,000 public IPs and 7,258 keys were replaced. It is a best effort: some key formats are not
   detected.
6. **Saving.** Raw little-endian `uint16` token ids, back to back, 2 bytes per token and no headers, so training can
   memory-map them and read any position instantly. A `manifest.json` records the tokenizer's SHA-256, the dataset
   revisions, every filter count and the token counts. Training refuses data made with a different tokenizer.

Five Kaggle CPU jobs built the data in parallel (two code, two web, one textbooks + maths), 2.3 to 5 hours each, about
58 GB in total. The personal-data scrubber cost about 3% of the speed on code but 28% on textbooks.

## The chat data: 682,079 conversations

| Dataset | Part | Rows used | Written by |
|---|---|---|---|
| SmolTalk | smol-magpie-ultra | all (about 431k) | Llama 3.1 405B |
| SmolTalk | smol-constraints | all (about 36k) | distilabel pipeline |
| SmolTalk | everyday-conversations | all (about 2.4k) | Llama 3.1 70B |
| SmolTalk | smol-rewrite, smol-summarize | 20k sample each | distilabel pipeline |
| SmolTalk | self-oss-instruct | all (about 50.7k) | StarCoder2 15B |
| OpenCodeInstruct | only rows whose tests all passed | 100k sample | see the dataset's paper |
| OpenCoder opc-sft-stage2 | educational_instruct | 50k sample | OpenCoder pipeline |
| Our own | "I am Nova, created by Anindya" | 200 | template |

Parts of SmolTalk generated by OpenAI models were left out on purpose (openhermes, metamathqa, numina-cot,
explore-instruct, evol_instruct, mceval_instruct), as were parts of unclear origin.

Conversations use the ChatML format:

```
<|im_start|>user
What is rain?<|im_end|>
<|im_start|>assistant
Water falling from clouds.<|im_end|>
```

Every token gets a flag: 1 for the assistant's words and its closing `<|im_end|>`, 0 for everything else. Training learns
only from flagged tokens, so Nova learns to answer, not to imitate users. Conversations over 4,096 tokens were dropped
(2,210), and 1% went to validation: 675,186 training and 6,893 validation conversations, 696.6M tokens.

The files are three arrays per split: `train_tokens.bin` (uint16), `train_mask.bin` (uint8, the flags) and
`train_offsets.npy` (where each conversation starts). The Qwen, maths and honesty data later used exactly this format,
so fine-tuning could mix them freely.
