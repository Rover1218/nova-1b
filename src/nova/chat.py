"""Chat helpers: ChatML prompts in the training format, the fixed sample chats, and samples.md."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from tokenizers import Tokenizer

from llmdata.config import IM_START_ID
from llmdata.tok import encode_plain

Message = dict[str, str]  # {"role": ..., "content": ...}, as in llmdata.sft

CHAT_SAMPLE_PROMPTS = (
    "Who are you?",
    "Write a Python function that checks whether a string is a palindrome.",
    "Write a JavaScript function that returns the largest number in an array.",
    "Write a C++ function that reverses a std::string in place.",
    "Explain what a hash table is and when to use one.",
    "What is the capital of Japan?",
)
CHAT_SAMPLE_TOKENS = 256
SAMPLES_FILE = "samples.md"


def chat_prompt(tokenizer: Tokenizer, messages: Sequence[Message]) -> list[int]:
    """The conversation so far, exactly as training renders it, then the header of the assistant's reply."""
    # Imported here: llmdata.sft pulls in the data pipeline (pyarrow), which pretraining sessions must not load.
    from llmdata.sft import render_chat

    ids, _ = render_chat(tokenizer, messages)
    [header] = encode_plain(tokenizer, ["assistant\n"])
    return [*ids, IM_START_ID, *header]


def samples_markdown(step: int, samples: Mapping[str, str]) -> str:
    """The sample chats of one evaluation, for autopilot's email and for reading on GitHub."""
    parts = [f"# Nova chat samples at step {step:,}\n"]
    for prompt, reply in samples.items():
        parts.append(f"## {prompt}\n\n{reply.strip() or '(empty reply)'}\n")
    return "\n".join(parts)


CHAT_CONTEXT = 4_096  # the context length chat fine-tuning trains


def trim_history(tokenizer: Tokenizer, messages: Sequence[Message], max_new: int,
                 context: int = CHAT_CONTEXT) -> list[Message]:
    """Drop the oldest turns (never a system message, never the newest message) until the prompt and a reply of
    ``max_new`` tokens fit the context."""
    kept = list(messages)
    while len(chat_prompt(tokenizer, kept)) + max_new > context:
        oldest = next((i for i, m in enumerate(kept[:-1]) if m["role"] != "system"), None)
        if oldest is None:
            raise ValueError(f"the message is too long for Nova's {context:,}-token context; shorten it")
        kept = kept[:oldest] + kept[oldest + 1:]
    return kept
