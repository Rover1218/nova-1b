from __future__ import annotations

import jax
import numpy as np
import pytest

from llmdata.config import IM_END_ID
from nova.config import NOVA_TINY
from nova.exam.engine import Answer, engine_agrees, pick_engine
from nova.export_hf import hf_config, hf_tensors, reference_logits
from nova.model import init_params

PROMPTS = ([5, 17, 99, 3], [250, 42, 7, 300, 11])


@pytest.fixture(scope="module")
def tiny():
    tensors = hf_tensors(init_params(NOVA_TINY, jax.random.PRNGKey(0)), NOVA_TINY)
    return tensors, hf_config(NOVA_TINY)


def greedy_engine(tensors, config, flip_at=None):
    """Greedy decoding from the reference maths itself; ``flip_at`` swaps that step's token for the least likely."""
    def engine(prompts, max_new):
        answers = []
        for prompt in prompts:
            tokens = list(prompt)
            for step in range(max_new):
                row = reference_logits(tensors, config, tokens)[-1]
                token = int(np.argmin(row)) if step == flip_at else int(np.argmax(row))
                if token == IM_END_ID:
                    break
                tokens.append(token)
            new = tokens[len(prompt):]
            answers.append(Answer(new, "", len(new) == max_new))
        return answers
    return engine


def test_an_engine_that_follows_novas_maths_agrees(tiny):
    tensors, config = tiny
    agrees, reason = engine_agrees(greedy_engine(tensors, config), tensors, config, PROMPTS, steps=6)
    assert agrees, reason


def test_an_engine_that_picks_a_clearly_worse_word_is_refused_with_where(tiny):
    tensors, config = tiny
    agrees, reason = engine_agrees(greedy_engine(tensors, config, flip_at=2), tensors, config, PROMPTS, steps=6)
    assert not agrees
    assert "check 1" in reason and "token 3" in reason


def test_pick_engine_skips_a_refused_engine_and_builds_only_what_it_needs(tiny):
    tensors, config = tiny
    built = []

    def factory(name, engine):
        def build():
            built.append(name)
            return engine
        return name, build

    candidates = [factory("bad", greedy_engine(tensors, config, flip_at=0)),
                  factory("good", greedy_engine(tensors, config)),
                  factory("never", greedy_engine(tensors, config))]
    engine, name, reasons = pick_engine(candidates, tensors, config, PROMPTS, steps=4)
    assert name == "good" and engine is not None and built == ["bad", "good"]
    assert len(reasons) == 1 and reasons[0].startswith("bad:")


def test_pick_engine_returns_none_and_every_reason_when_all_disagree(tiny):
    tensors, config = tiny
    bad = greedy_engine(tensors, config, flip_at=1)
    engine, name, reasons = pick_engine([("a", lambda: bad), ("b", lambda: bad)], tensors, config, PROMPTS, steps=4)
    assert (engine, name) == (None, None) and [r.split(":")[0] for r in reasons] == ["a", "b"]


def test_an_engine_that_crashes_while_starting_is_a_refusal_not_a_crash(tiny):
    tensors, config = tiny

    def broken():
        raise RuntimeError("no GPU")

    engine, name, reasons = pick_engine([("vllm", broken), ("ref", lambda: greedy_engine(tensors, config))],
                                        tensors, config, PROMPTS, steps=3)
    assert name == "ref" and "no GPU" in reasons[0]


def test_vllm_reads_token_ids_and_never_loads_a_tokenizer(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from nova.exam.engine import vllm_engine

    seen = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            seen["llm"] = kwargs

        def generate(self, prompts, params):
            seen["params"] = params
            out = SimpleNamespace(token_ids=[7, 8, IM_END_ID], text="", finish_reason="stop")
            return [SimpleNamespace(outputs=[out]) for _ in prompts]

    class FakeParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=FakeLLM, SamplingParams=FakeParams))
    [answer] = vllm_engine(tmp_path)([[1, 2]], 5)
    assert seen["llm"]["skip_tokenizer_init"] is True and seen["params"].kwargs["detokenize"] is False
    assert answer == Answer([7, 8], "", False)


def test_the_transformers_engine_never_loads_a_tokenizer(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from nova.exam.engine import transformers_engine
    from nova.export_hf import export_hf

    export_hf(init_params(NOVA_TINY, jax.random.PRNGKey(0)), NOVA_TINY, tmp_path / "v1")

    def refuse(*args, **kwargs):
        raise OSError("tokenizer format not understood")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", refuse)
    [answer] = transformers_engine(tmp_path / "v1")([[5, 17, 99]], 3)
    assert len(answer.tokens) <= 3 and answer.text == ""
