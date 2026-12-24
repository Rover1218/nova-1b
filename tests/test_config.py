from __future__ import annotations

import dataclasses

import pytest

from llmdata import config


def test_vocab_layout_matches_spec():
    assert config.VOCAB_SIZE == 32_768
    assert len(config.SPECIAL_TOKENS) == 16
    assert config.SPECIAL_TOKENS[:4] == ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>")
    assert config.SPECIAL_TOKENS[-1] == "<|reserved_11|>"
    assert (config.EOT_ID, config.IM_START_ID, config.IM_END_ID, config.PAD_ID) == (0, 1, 2, 3)


def test_pretrain_targets_total_29b_tokens():
    assert sum(config.PRETRAIN_TARGETS.values()) == 29_000_000_000
    code = sum(v for k, v in config.PRETRAIN_TARGETS.items() if k.startswith("code-"))
    assert code == 13_500_000_000
    assert config.PRETRAIN_TARGETS["web"] == 11_000_000_000


def test_fifteen_code_languages_with_python_largest():
    langs = [k for k in config.SOURCES if k.startswith("code-")]
    assert len(langs) == 15
    assert max(langs, key=config.PRETRAIN_TARGETS.__getitem__) == "code-python"
    for key in langs:
        assert config.SOURCES[key].license_column == "license_type"


def test_real_chunks_cover_every_target_exactly_once():
    totals: dict[str, int] = {}
    for name, chunk in config.CHUNKS.items():
        if name == "smoke":
            continue
        for part in chunk.parts:
            totals[part.source] = totals.get(part.source, 0) + part.train_tokens
    assert totals == dict(config.PRETRAIN_TARGETS)


def test_every_chunk_fits_kaggle_output_limit():
    for chunk in config.CHUNKS.values():
        assert chunk.train_tokens <= config.MAX_CHUNK_TOKENS, chunk.name


def test_validation_written_once_per_source():
    writers: dict[str, int] = {}
    for name, chunk in config.CHUNKS.items():
        if name == "smoke":
            continue
        for part in chunk.parts:
            writers[part.source] = writers.get(part.source, 0) + int(part.write_val)
    assert set(writers.values()) == {1}


def test_web_split_uses_both_parities():
    parts = [p for name in ("web-a", "web-b") for p in config.CHUNKS[name].parts]
    assert sorted(p.parity for p in parts) == [0, 1]


def test_chunk_parts_reference_known_sources():
    for chunk in config.CHUNKS.values():
        for part in chunk.parts:
            assert part.source in config.SOURCES


def test_smoke_chunk_touches_every_source():
    assert [p.source for p in config.CHUNKS["smoke"].parts] == list(config.SOURCES)


def test_sft_sources_exclude_openai_generated_sets():
    keys = {s.key for s in config.SFT_SOURCES}
    banned = {
        "smoltalk-openhermes-100k",
        "smoltalk-metamathqa-50k",
        "smoltalk-numina-cot-100k",
        "smoltalk-explore-instruct-rewriting",
    }
    assert not keys & banned
    assert all(all("train-" in p for p in s.patterns) for s in config.SFT_SOURCES)


def test_personal_data_scrubbing_covers_every_source_except_already_anonymized_web():
    assert all(spec.scrub_pii for key, spec in config.SOURCES.items() if key != "web")
    assert config.SOURCES["web"].scrub_pii is False  # FineWeb anonymizes emails and IPs upstream


def test_registries_and_specs_are_read_only():
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.SOURCES["web"].val_units = 1  # type: ignore[misc]
    with pytest.raises(TypeError):
        config.SOURCES["new"] = config.SOURCES["web"]  # type: ignore[index]
