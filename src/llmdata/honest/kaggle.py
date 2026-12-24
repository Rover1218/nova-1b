"""The data jobs of the honesty rounds: Qwen writes the examples and claim pairs (GPU), one job builds them (CPU)."""
from __future__ import annotations

from pathlib import Path

from llmdata.distill.kaggle import GPU_SETUP, WORKING, DistillJob, parse_teacher, write_jobs
from llmdata.honest.subjects import CLAIMS_DIR, RAW_DIR
from llmdata.kaggle_tools import TOKENIZER_SLUG

HONEST_GEN_SLUG, HONEST_CLAIMS_SLUG, HONEST_SFT_SLUG = "llm-honest-gen", "llm-honest-claims", "llm-sft-honest"


def plan_honest_jobs(teacher: str) -> tuple[DistillJob, ...]:
    model, revision = parse_teacher(teacher)
    return (
        DistillJob(HONEST_GEN_SLUG, HONEST_GEN_SLUG, "Qwen writes the honesty examples (about 1.5 hours)",
                   (("honest-generate", "--out", WORKING, "--teacher", model, "--revision", revision),), (), gpu=True,
                   needs_hf_token=True, allow_anonymous=True, extras="[distill-gpu]", setup=GPU_SETUP),
        DistillJob(HONEST_CLAIMS_SLUG, HONEST_CLAIMS_SLUG, "Qwen writes the true/false claim pairs (under 1 hour)",
                   (("honest-claims", "--out", WORKING, "--teacher", model, "--revision", revision),), (), gpu=True,
                   needs_hf_token=True, allow_anonymous=True, extras="[distill-gpu]", setup=GPU_SETUP),
        DistillJob(HONEST_SFT_SLUG, HONEST_SFT_SLUG, "check the honesty examples; write sft-honest and sft-replay",
                   (("honest-build", "--raw", f"@DIR:{RAW_DIR}@", "--claims", f"@DIR:{CLAIMS_DIR}@", "--replay", "@DIR:sft@", "@DIR:sft-qwen@",
                     "@DIR:sft-math@", "--tokenizer", "@TOKENIZER@", "--out", WORKING),),
                   (TOKENIZER_SLUG, HONEST_GEN_SLUG, HONEST_CLAIMS_SLUG, "llm-sft", "llm-sft-qwen", "llm-sft-math")),
    )


def write_honest_bundle(username: str, out_dir: Path, teacher: str) -> list[Path]:
    return write_jobs(username, out_dir, plan_honest_jobs(teacher))
