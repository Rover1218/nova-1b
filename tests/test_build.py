from __future__ import annotations

import dataclasses
import json

import pytest

from llmdata.build import BuildContext, assign_units, build_chunk, build_part, iter_tokenizer_sample
from llmdata.config import ChunkPart, ChunkSpec, SourceSpec
from llmdata.shards import read_tokens, split_documents
from llmdata.textclean import benchmark_lines
from llmdata.tok import decode
from tests.fakes import BENCH_TEXT, FakeSource, factory_for

CODE = SourceSpec("code-x", "fake/code", "rev", ("x.parquet",), license_column="license_type", val_units=2)
WEB = SourceSpec("web", "fake/web", "rev", ("w-*.parquet",), val_units=2)
SPECS = {"code-x": CODE, "web": WEB}
LITERAL_DOC = "a<|endoftext|>b<|im_end|>c\n"


def _code_row(i: int) -> dict:
    if i == 1:
        return {"text": BENCH_TEXT + "    return True\n", "license_type": "permissive"}
    if i == 2:
        return {"text": "   ", "license_type": "permissive"}
    return {"text": f"def f{i}(x):\n    return x * {i}\n", "license_type": "no_license" if i % 3 == 0 else "permissive"}


CODE_ROWS = [_code_row(i) for i in range(12)]
CODE_KEPT = {f"def f{i}(x):\n    return x * {i}\n" for i in (4, 5, 7, 8, 10, 11)}
WEB0 = [{"text": f"Web page {i} about science.\n"} for i in range(8)]
WEB1 = [{"text": LITERAL_DOC if i == 3 else f"Web page {i + 8} about history.\n"} for i in range(8)]
WEB_KEPT = [row["text"] for row in WEB0 + WEB1]


@pytest.fixture()
def ctx(tiny_tok):
    sources = {
        "fake/code": FakeSource({"x.parquet": CODE_ROWS}),
        "fake/web": FakeSource({"w-0.parquet": WEB0, "w-1.parquet": WEB1}),
    }
    return BuildContext(
        tokenizer=tiny_tok, tokenizer_sha256="test-sha", contamination=benchmark_lines([BENCH_TEXT]),
        source_factory=factory_for(sources), workers=2, max_shard_tokens=50, seed=5,
    )


def _docs(tok, directory, prefix):
    texts = []
    for path in sorted(directory.glob(f"{prefix}*.bin")):
        texts.extend(decode(tok, doc.tolist()) for doc in split_documents(read_tokens(path)))
    return texts


def test_build_chunk_writes_readable_shards_and_manifest(ctx, tmp_path, tiny_tok):
    chunk = ChunkSpec("t", (ChunkPart("code-x", 10**9), ChunkPart("web", 10**9)))
    manifest = build_chunk(chunk, SPECS, ctx, tmp_path / "out")
    assert json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8")) == manifest
    assert manifest["tokenizer_sha256"] == "test-sha" and "finished_at" in manifest
    code, web = manifest["parts"]
    code_train = _docs(tiny_tok, tmp_path / "out" / "code-x", "train")
    code_val = _docs(tiny_tok, tmp_path / "out" / "code-x", "val")
    assert set(code_train) | set(code_val) == CODE_KEPT
    assert not set(code_train) & set(code_val)
    for key, expected in (("dropped_license", 4), ("dropped_contaminated", 1), ("dropped_empty", 1)):
        assert code["train_stats"][key] + code["val_stats"][key] == expected
    assert code["train_tokens"] == sum(s["tokens"] for s in code["train_shards"]) > 0
    assert code["shortfall_tokens"] == 10**9 - code["train_tokens"]
    web_docs = _docs(tiny_tok, tmp_path / "out" / "web", "train") + _docs(tiny_tok, tmp_path / "out" / "web", "val")
    assert sorted(web_docs) == sorted(WEB_KEPT)


def test_token_target_stops_after_reaching_target(ctx, tmp_path):
    entry = build_part(ChunkPart("web", 1), WEB, ctx, tmp_path)
    assert entry["train_stats"]["units_read"] == 1
    assert entry["shortfall_tokens"] == 0


def test_web_parities_are_disjoint_and_cover_all_training_units(ctx, tmp_path, tiny_tok):
    build_part(ChunkPart("web", 10**9, parity=0), WEB, ctx, tmp_path / "a")
    build_part(ChunkPart("web", 10**9, write_val=False, parity=1), WEB, ctx, tmp_path / "b")
    build_part(ChunkPart("web", 10**9, write_val=False), WEB, ctx, tmp_path / "all")
    even = _docs(tiny_tok, tmp_path / "a" / "web", "train")
    odd = _docs(tiny_tok, tmp_path / "b" / "web", "train")
    assert not set(even) & set(odd)
    assert sorted(even + odd) == sorted(_docs(tiny_tok, tmp_path / "all" / "web", "train"))
    assert not list((tmp_path / "b" / "web").glob("val*.bin"))


def test_literal_special_tokens_stay_inside_one_document(ctx, tmp_path, tiny_tok):  # Review Focus 1
    build_part(ChunkPart("web", 10**9), WEB, ctx, tmp_path)
    docs = _docs(tiny_tok, tmp_path / "web", "train") + _docs(tiny_tok, tmp_path / "web", "val")
    assert LITERAL_DOC in docs
    assert len(docs) == len(WEB_KEPT)


def test_build_chunk_refuses_non_empty_output_dir(ctx, tmp_path):  # Review Focus 4
    out = tmp_path / "out"
    out.mkdir()
    (out / "train_000.bin").write_bytes(b"old")
    with pytest.raises(FileExistsError, match="not empty"):
        build_chunk(ChunkSpec("t", (ChunkPart("web", 1),)), SPECS, ctx, out)


def test_build_part_names_source_when_too_few_units(ctx, tmp_path):  # Review Focus 5
    greedy = dataclasses.replace(CODE, val_units=6)  # the fake code file has exactly 6 row groups
    with pytest.raises(ValueError, match="code-x"):
        build_part(ChunkPart("code-x", 10), greedy, ctx, tmp_path)


def test_personal_data_is_scrubbed_only_for_sources_that_ask_for_it(tiny_tok, tmp_path):
    rows = [{"text": "mail jane@example.com\nkey AKIAIOSFODNN7EXAMPLE\n"} for _ in range(6)]
    pii_ctx = BuildContext(
        tokenizer=tiny_tok, tokenizer_sha256="x", contamination=frozenset(),
        source_factory=factory_for({"fake/pii": FakeSource({"p.parquet": rows})}), workers=1, seed=1,
    )
    scrubbed = SourceSpec("pii-on", "fake/pii", "rev", ("p.parquet",), val_units=1)
    untouched = SourceSpec("pii-off", "fake/pii", "rev", ("p.parquet",), val_units=1, scrub_pii=False)
    on = build_part(ChunkPart("pii-on", 10**9), scrubbed, pii_ctx, tmp_path / "on")
    off = build_part(ChunkPart("pii-off", 10**9), untouched, pii_ctx, tmp_path / "off")
    on_docs = _docs(tiny_tok, tmp_path / "on" / "pii-on", "train")
    assert on_docs and all(doc == "mail <EMAIL>\nkey <KEY>\n" for doc in on_docs)
    assert on["train_stats"]["pii_emails"] == on["train_stats"]["pii_keys"] == len(on_docs)
    assert (on["scrub_pii"], off["scrub_pii"]) == (True, False)
    assert all("jane@example.com" in doc for doc in _docs(tiny_tok, tmp_path / "off" / "pii-off", "train"))
    assert off["train_stats"]["pii_emails"] == 0


def test_tokenizer_sample_never_reads_validation_units(ctx):
    pairs = list(iter_tokenizer_sample(SPECS, {"web": 1}, 10**6, ctx.source_factory, seed=ctx.seed, workers=2))
    source = ctx.source_factory("fake/web", "rev", WEB.patterns)
    val_units, train_units = assign_units(WEB, source.row_groups(), ctx.seed, None)
    val_texts = {t for unit in val_units for t in source.read(unit, ["text"])["text"]}
    train_texts = [t for unit in train_units for t in source.read(unit, ["text"])["text"]]
    assert [text for _, text in pairs] == train_texts
    assert not val_texts & {text for _, text in pairs}


def test_tokenizer_sample_splits_characters_by_target(ctx):
    pairs = list(iter_tokenizer_sample(SPECS, {"code-x": 1, "web": 1}, 60, ctx.source_factory, seed=ctx.seed, workers=2))
    for key in ("code-x", "web"):
        texts = [text for k, text in pairs if k == key]
        assert texts
        assert sum(len(t) for t in texts) <= 30 + max(len(t) for t in texts)
