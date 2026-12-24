"""Immutable registry: tokenizer constants, pretraining sources, chunks, chat sources, benchmarks."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

VOCAB_SIZE = 32_768
SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|pad|>",
    *(f"<|reserved_{i}|>" for i in range(12)),
)
EOT_ID, IM_START_ID, IM_END_ID, PAD_ID = 0, 1, 2, 3

# GPT-4 (cl100k) pre-tokenizer pattern with digits split one at a time (\p{N} instead of \p{N}{1,3}).
SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

SHUFFLE_SEED = 20261012
MAX_SHARD_TOKENS = 500_000_000
MAX_CHUNK_TOKENS = 8_000_000_000
TOKENIZER_SAMPLE_CHARS = 2_000_000_000
DEFAULT_WORKERS = 16
SFT_MAX_TOKENS = 4096
SFT_VAL_PERCENT = 1

_M = 1_000_000


@dataclass(frozen=True)
class SourceSpec:
    """A pretraining source: Parquet files in a Hugging Face dataset repo at a pinned revision."""

    key: str
    repo: str
    revision: str
    patterns: tuple[str, ...]
    text_column: str = "text"
    license_column: str | None = None
    val_units: int = 12
    scrub_pii: bool = True  # replace emails, public IPs and secret keys before tokenizing


@dataclass(frozen=True)
class ChunkPart:
    """How many training tokens one chunk takes from one source."""

    source: str
    train_tokens: int
    write_val: bool = True
    parity: int | None = None


@dataclass(frozen=True)
class ChunkSpec:
    name: str
    parts: tuple[ChunkPart, ...]

    @property
    def train_tokens(self) -> int:
        return sum(part.train_tokens for part in self.parts)


@dataclass(frozen=True)
class SftSourceSpec:
    """A chat dataset and how to turn its rows into conversations."""

    key: str
    repo: str
    revision: str
    patterns: tuple[str, ...]
    fmt: str  # "messages" | "input_output" | "instruction_output"
    sample_rate: float = 1.0
    max_rows: int | None = None
    min_test_score: float | None = None
    split_column: str | None = None  # rows with the same value here go to the same split (train or val)


@dataclass(frozen=True)
class BenchmarkSpec:
    """Benchmark problems that must not appear in training data."""

    repo: str
    revision: str
    patterns: tuple[str, ...]
    columns: tuple[str, ...]


STACK_EDU = ("meryyllebr543/stack-edu-huggingface", "da22a35f381b6780fe14aa3c88d9a669b5544f63")
SMOLLM = ("HuggingFaceTB/smollm-corpus", "3ba9d605774198c5868892d7a8deda78031a781f")
FINEMATH = ("HuggingFaceTB/finemath", "e92b25a616738fe95dc186b64dfb19f9c8525594")
SMOLTALK = ("HuggingFaceTB/smoltalk", "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa")
OPENCODEINSTRUCT = ("nvidia/OpenCodeInstruct", "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d")
OPC_SFT = ("OpenCoder-LLM/opc-sft-stage2", "7d28f40d579edd7c24402d17d0c7639f991e6f8d")
HUMANEVAL = ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544")
MBPP = ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c")

CODE_TARGETS = MappingProxyType({
    "python": 4_000 * _M,
    "java": 1_200 * _M,
    "cpp": 1_200 * _M,
    "javascript": 1_000 * _M,
    "c": 800 * _M,
    "csharp": 800 * _M,
    "typescript": 800 * _M,
    "php": 600 * _M,
    "go": 600 * _M,
    "rust": 600 * _M,
    "ruby": 400 * _M,
    "swift": 400 * _M,
    "sql": 400 * _M,
    "markdown": 400 * _M,
    "shell": 300 * _M,
})


def _code_source(lang: str) -> SourceSpec:
    repo, revision = STACK_EDU
    return SourceSpec(
        key=f"code-{lang}",
        repo=repo,
        revision=revision,
        patterns=(f"{lang}.parquet",),
        license_column="license_type",
        val_units=16,
    )


SOURCES = MappingProxyType({
    spec.key: spec
    for spec in (
        *(_code_source(lang) for lang in CODE_TARGETS),
        # FineWeb already anonymizes emails and public IP addresses upstream, so web text is not re-scrubbed.
        SourceSpec("web", *SMOLLM, patterns=("fineweb-edu-dedup/train-*.parquet",), val_units=12, scrub_pii=False),
        SourceSpec("textbooks", *SMOLLM, patterns=("cosmopedia-v2/train-*.parquet",), val_units=16),
        SourceSpec("math", *FINEMATH, patterns=("finemath-4plus/train-*.parquet",), val_units=8),
    )
})

PRETRAIN_TARGETS = MappingProxyType({
    **{f"code-{lang}": tokens for lang, tokens in CODE_TARGETS.items()},
    "web": 11_000 * _M,
    "textbooks": 3_000 * _M,
    "math": 1_500 * _M,
})

_CODE_A = ("python", "java", "cpp")

CHUNKS = MappingProxyType({
    chunk.name: chunk
    for chunk in (
        ChunkSpec("smoke", tuple(ChunkPart(key, 10 * _M) for key in SOURCES)),
        ChunkSpec("code-a", tuple(ChunkPart(f"code-{lang}", CODE_TARGETS[lang]) for lang in _CODE_A)),
        ChunkSpec("code-b", tuple(
            ChunkPart(f"code-{lang}", tokens) for lang, tokens in CODE_TARGETS.items() if lang not in _CODE_A
        )),
        ChunkSpec("web-a", (ChunkPart("web", 5_500 * _M, parity=0),)),
        ChunkSpec("web-b", (ChunkPart("web", 5_500 * _M, write_val=False, parity=1),)),
        ChunkSpec("text-math", (ChunkPart("textbooks", 3_000 * _M), ChunkPart("math", 1_500 * _M))),
    )
})


def _smoltalk(subset: str, sample_rate: float = 1.0, max_rows: int | None = None) -> SftSourceSpec:
    repo, revision = SMOLTALK
    return SftSourceSpec(
        key=f"smoltalk-{subset}",
        repo=repo,
        revision=revision,
        patterns=(f"data/{subset}/train-*.parquet",),
        fmt="messages",
        sample_rate=sample_rate,
        max_rows=max_rows,
    )


QWEN_DISTILL = SftSourceSpec("qwen-distill", "local", "local", ("verified/verified-*.parquet",), "messages")
# The math set (llm-sft-math): DeepSeek-R1-Distill solutions to GSM8K and DeepMind-generator problems
# split by problem: two solutions of one problem never sit on both sides of the train/val split
MATH_DISTILL = SftSourceSpec("deepseek-math", "local", "local", ("verified-*.parquet",), "messages",
                             split_column="problem_id")
SFT_SOURCES: tuple[SftSourceSpec, ...] = (
    _smoltalk("smol-magpie-ultra"),
    _smoltalk("smol-constraints"),
    _smoltalk("everyday-conversations"),
    _smoltalk("smol-rewrite", sample_rate=0.40, max_rows=20_000),
    _smoltalk("smol-summarize", sample_rate=0.22, max_rows=20_000),
    _smoltalk("self-oss-instruct"),
    SftSourceSpec(
        "opencodeinstruct", *OPENCODEINSTRUCT, patterns=("data/train-*.parquet",), fmt="input_output",
        sample_rate=0.08, max_rows=100_000, min_test_score=1.0,
    ),
    SftSourceSpec(
        "opc-educational", *OPC_SFT, patterns=("educational_instruct/train-*.parquet",),
        fmt="instruction_output", sample_rate=0.45, max_rows=50_000,
    ),
)

BENCHMARKS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(*HUMANEVAL, patterns=("openai_humaneval/*.parquet",), columns=("prompt", "canonical_solution")),
    BenchmarkSpec(*MBPP, patterns=("full/*.parquet",), columns=("text", "code")),
    BenchmarkSpec(*MBPP, patterns=("sanitized/*.parquet",), columns=("prompt", "code")),
)
