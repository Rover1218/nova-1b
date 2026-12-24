"""Markdown data report: per-source token counts, compression, drops, shortfalls and decoded samples."""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from tokenizers import Tokenizer

from llmdata.config import PRETRAIN_TARGETS
from llmdata.sft import read_sft
from llmdata.shards import read_tokens, split_documents
from llmdata.tok import decode

SAMPLE_WINDOW_TOKENS = 2_000_000


def load_manifest(chunk_dir: Path) -> dict:
    return json.loads((Path(chunk_dir) / "manifest.json").read_text(encoding="utf-8"))


def sample_documents(bin_path: Path, tok: Tokenizer, n_docs: int = 2) -> list[str]:
    window = read_tokens(bin_path)[:SAMPLE_WINDOW_TOKENS]
    return [decode(tok, doc.tolist()) for doc in split_documents(window, limit=n_docs)]


def _fence(text: str) -> str:
    longest = run = 0
    for ch in text:
        run = run + 1 if ch == "`" else 0
        longest = max(longest, run)
    return "`" * max(3, longest + 1)


def _sample_block(text: str, max_chars: int) -> list[str]:
    clipped = text if len(text) <= max_chars else text[:max_chars] + " …"
    fence = _fence(clipped)
    return [fence, clipped, fence, ""]


def _part_row(chunk: str, part: dict) -> str:
    train = part["train_stats"]
    chars_per_token = train["chars_kept"] / part["train_tokens"] if part["train_tokens"] else 0.0
    dropped = f"{train['dropped_license']:,} / {train['dropped_empty']:,} / {train['dropped_contaminated']:,}"
    return (
        f"| {chunk} | {part['source']} | {part['train_tokens']:,} | {part['target_tokens']:,} | "
        f"{part['shortfall_tokens']:,} | {part.get('val_tokens', 0):,} | {chars_per_token:.2f} | "
        f"{train['docs_kept']:,} | {dropped} | {part['train_tokens_per_second']:,} |"
    )


def build_report(chunk_dirs: Sequence[Path], tok: Tokenizer, sft_dir: Path | None = None,
                 max_sample_chars: int = 500) -> str:
    manifests = [(Path(d), load_manifest(d)) for d in chunk_dirs]
    shas = sorted({manifest["tokenizer_sha256"] for _, manifest in manifests})
    sha_line = (
        f"Tokenizer SHA-256: `{shas[0]}`" if len(shas) == 1
        else f"**MISMATCH: chunks were built with different tokenizers: {shas}**"
    )
    lines = ["# Data report", "", sha_line, "", "## Pretraining parts", "",
             "| Chunk | Source | Train tokens | Target | Shortfall | Val tokens | Chars/token | Docs kept | "
             "Dropped (license / empty / contaminated) | Tokens/s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    totals: dict[str, int] = {}
    for _, manifest in manifests:
        for part in manifest["parts"]:
            lines.append(_part_row(manifest["chunk"], part))
            totals[part["source"]] = totals.get(part["source"], 0) + part["train_tokens"]
    lines += ["", "## Totals versus targets", "", "| Source | Built | Target |", "|---|---|---|"]
    lines += [f"| {key} | {totals.get(key, 0):,} | {target:,} |" for key, target in PRETRAIN_TARGETS.items()]
    lines += [f"| **all** | {sum(totals.values()):,} | {sum(PRETRAIN_TARGETS.values()):,} |", "",
              "## Samples (first documents of each source's first train shard)", ""]
    for chunk_dir, manifest in manifests:
        for part in manifest["parts"]:
            if not part["train_shards"]:
                continue
            first_shard = chunk_dir / part["source"] / part["train_shards"][0]["name"]
            lines += [f"### {manifest['chunk']} / {part['source']}", ""]
            for text in sample_documents(first_shard, tok):
                lines += _sample_block(text, max_sample_chars)
    if sft_dir is not None:
        lines += _sft_section(Path(sft_dir), tok, max_sample_chars)
    return "\n".join(lines) + "\n"


def _sft_section(sft_dir: Path, tok: Tokenizer, max_chars: int) -> list[str]:
    stats = json.loads((sft_dir / "stats.json").read_text(encoding="utf-8"))
    lines = [
        "## Chat (SFT) data", "",
        f"Train conversations: {stats['train_conversations']:,}; validation: {stats['val_conversations']:,}; "
        f"excluded sources: {', '.join(stats['excluded']) or 'none'}", "",
        "| Source | Kept | Tokens | Other counts |", "|---|---|---|---|",
    ]
    for key, counts in stats["sources"].items():
        other = ", ".join(f"{k}={v:,}" for k, v in sorted(counts.items()) if k not in ("kept", "tokens"))
        lines.append(f"| {key} | {counts.get('kept', 0):,} | {counts.get('tokens', 0):,} | {other} |")
    histogram = ", ".join(f"{k}: {v:,}" for k, v in stats["length_histogram"].items())
    lines += ["", f"Length histogram: {histogram}", "",
              "### Samples (the text the model learns from is between ⟦ and ⟧)", ""]
    for ids, mask in read_sft(sft_dir, "train", limit=2):
        lines += _sample_block(_render_masked(tok, ids, mask), max_chars * 4)
    return lines


def _render_masked(tok: Tokenizer, ids: list[int], mask: list[int]) -> str:
    pieces: list[str] = []
    start = 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or mask[i] != mask[start]:
            text = decode(tok, ids[start:i])
            pieces.append(f"⟦{text}⟧" if mask[start] else text)
            start = i
    return "".join(pieces)
