"""Build pretraining shards for one chunk, and stream the tokenizer training sample."""
from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from tokenizers import Tokenizer

from llmdata import __version__
from llmdata.config import DEFAULT_WORKERS, MAX_SHARD_TOKENS, SHUFFLE_SEED, ChunkPart, ChunkSpec, SourceSpec
from llmdata.pii import scrub_pii
from llmdata.shards import ShardWriter
from llmdata.sources import ParquetSource, SourceFactory, filter_rows, iter_unit_rows
from llmdata.textclean import is_contaminated
from llmdata.tok import encode_plain
from llmdata.units import Unit, list_units, select_parity, split_units

STAT_KEYS = (
    "units_read", "docs_read", "docs_kept", "chars_kept",
    "dropped_license", "dropped_empty", "dropped_contaminated",
    "pii_emails", "pii_ips", "pii_keys",
)


@dataclass(frozen=True)
class BuildContext:
    tokenizer: Tokenizer
    tokenizer_sha256: str
    contamination: frozenset[str]
    source_factory: SourceFactory
    workers: int = DEFAULT_WORKERS
    max_shard_tokens: int = MAX_SHARD_TOKENS
    seed: int = SHUFFLE_SEED


def columns_for(spec: SourceSpec) -> tuple[str, ...]:
    if spec.license_column is None:
        return (spec.text_column,)
    return (spec.text_column, spec.license_column)


def assign_units(spec: SourceSpec, row_groups: Mapping[str, int], seed: int,
                 parity: int | None) -> tuple[list[Unit], list[Unit]]:
    """Return (validation units, training units); validation never depends on parity."""
    try:
        val, train = split_units(list_units(row_groups), spec.val_units, seed)
    except ValueError as exc:
        raise ValueError(f"source {spec.key!r}: {exc}") from exc
    return val, select_parity(train, parity)


def _write_units(source: ParquetSource, spec: SourceSpec, units: Sequence[Unit], writer: ShardWriter,
                 ctx: BuildContext, token_limit: int | None) -> dict[str, int]:
    stats = dict.fromkeys(STAT_KEYS, 0)
    with contextlib.closing(iter_unit_rows(source, units, columns_for(spec), ctx.workers)) as unit_rows:
        for _, rows in unit_rows:
            texts, dropped = filter_rows(rows, spec.text_column, spec.license_column)
            clean = [text for text in texts if not is_contaminated(text, ctx.contamination)]
            final = _scrub_all(clean, stats) if spec.scrub_pii else clean
            for ids in encode_plain(ctx.tokenizer, final):
                writer.add_document(ids)
            stats["units_read"] += 1
            stats["docs_read"] += len(rows[spec.text_column])
            stats["docs_kept"] += len(final)
            stats["chars_kept"] += sum(len(text) for text in final)
            stats["dropped_license"] += dropped["license"]
            stats["dropped_empty"] += dropped["empty"]
            stats["dropped_contaminated"] += len(texts) - len(clean)
            if token_limit is not None and writer.total_tokens >= token_limit:
                break
    return stats


def _scrub_all(texts: Sequence[str], stats: dict[str, int]) -> list[str]:
    """Scrub personal data from ``texts``, adding the replacement counts to ``stats``."""
    scrubbed: list[str] = []
    for text in texts:
        new_text, counts = scrub_pii(text)
        scrubbed.append(new_text)
        stats["pii_emails"] += counts["emails"]
        stats["pii_ips"] += counts["ips"]
        stats["pii_keys"] += counts["keys"]
    return scrubbed


def build_part(part: ChunkPart, spec: SourceSpec, ctx: BuildContext, out_dir: Path) -> dict:
    """Write ``spec``'s validation file (optional) and training shards up to ``part.train_tokens``."""
    source = ctx.source_factory(spec.repo, spec.revision, spec.patterns)
    val_units, train_units = assign_units(spec, source.row_groups(), ctx.seed, part.parity)
    source_dir = Path(out_dir) / spec.key
    started = time.monotonic()
    val_entry: dict = {}
    if part.write_val:
        val_writer = ShardWriter(source_dir, "val", ctx.max_shard_tokens, single_file=True)
        val_stats = _write_units(source, spec, val_units, val_writer, ctx, token_limit=None)
        val_shards = val_writer.close()
        val_entry = {
            "val_stats": val_stats,
            "val_tokens": sum(s.tokens for s in val_shards),
            "val_shards": [asdict(s) for s in val_shards],
        }
    train_started = time.monotonic()
    train_writer = ShardWriter(source_dir, "train", ctx.max_shard_tokens)
    train_stats = _write_units(source, spec, train_units, train_writer, ctx, token_limit=part.train_tokens)
    train_shards = train_writer.close()
    finished = time.monotonic()
    train_tokens = sum(s.tokens for s in train_shards)
    return {
        "source": spec.key,
        "repo": spec.repo,
        "revision": spec.revision,
        "patterns": list(spec.patterns),
        "license_filter": spec.license_column,
        "scrub_pii": spec.scrub_pii,
        "parity": part.parity,
        "val_units": len(val_units) if part.write_val else 0,
        "train_units_available": len(train_units),
        "target_tokens": part.train_tokens,
        **val_entry,
        "train_stats": train_stats,
        "train_tokens": train_tokens,
        "train_shards": [asdict(s) for s in train_shards],
        "shortfall_tokens": max(0, part.train_tokens - train_tokens),
        "seconds": round(finished - started, 1),
        "train_tokens_per_second": round(train_tokens / max(finished - train_started, 1e-6)),
    }


def build_chunk(chunk: ChunkSpec, sources: Mapping[str, SourceSpec], ctx: BuildContext, out_dir: Path) -> dict:
    """Build every part of ``chunk`` into ``out_dir``; ``manifest.json`` is refreshed after each part."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory {out} is not empty; use a fresh directory for each run")
    out.mkdir(parents=True, exist_ok=True)
    header = {
        "chunk": chunk.name,
        "tokenizer_sha256": ctx.tokenizer_sha256,
        "code_version": __version__,
        "seed": ctx.seed,
        "started_at": _now(),
    }
    parts: list[dict] = []
    for part in chunk.parts:
        print(f"[{chunk.name}] {part.source}: target {part.train_tokens:,} train tokens", flush=True)
        entry = build_part(part, sources[part.source], ctx, out)
        parts = [*parts, entry]
        _write_json(out / "manifest.json", {**header, "parts": parts})
        print(
            f"[{chunk.name}] {part.source}: {entry['train_tokens']:,} tokens at "
            f"{entry['train_tokens_per_second']:,}/s, shortfall {entry['shortfall_tokens']:,}",
            flush=True,
        )
    manifest = {**header, "parts": parts, "finished_at": _now()}
    _write_json(out / "manifest.json", manifest)
    return manifest


def iter_tokenizer_sample(sources: Mapping[str, SourceSpec], targets: Mapping[str, int], total_chars: int,
                          factory: SourceFactory, seed: int = SHUFFLE_SEED,
                          workers: int = DEFAULT_WORKERS) -> Iterator[tuple[str, str]]:
    """Yield ``(source_key, text)`` from training units only, splitting characters in proportion to ``targets``."""
    grand_total = sum(targets.values())
    for key, target in targets.items():
        budget = total_chars * target // grand_total
        for text in _sample_source(sources[key], budget, factory, seed, workers):
            yield key, text


def _sample_source(spec: SourceSpec, budget: int, factory: SourceFactory, seed: int,
                   workers: int) -> Iterator[str]:
    source = factory(spec.repo, spec.revision, spec.patterns)
    _, train_units = assign_units(spec, source.row_groups(), seed, parity=None)
    used = 0
    with contextlib.closing(iter_unit_rows(source, train_units, columns_for(spec), workers)) as unit_rows:
        for _, rows in unit_rows:
            texts, _ = filter_rows(rows, spec.text_column, spec.license_column)
            for text in texts:
                if used >= budget:
                    return
                used += len(text)
                yield text


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)
