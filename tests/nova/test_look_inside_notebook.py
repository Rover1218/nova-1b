"""The "Look inside Nova" notebook's tools, run on the tiny model here (the notebook itself runs on Colab).

The notebook carries its own code, so these tests read the code cells out of the notebook and run them.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import nova.model as nm
from llmdata.tok import encode_plain
from nova.config import NOVA_TINY
from nova.generate import generate
from nova.train import init_state, make_mesh
from tests.nova.helpers import TINY_TRAIN

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "look-inside-nova.ipynb"
TEXT = "def add(a, b):\n    return a + b"


def _cell(cell_id: str) -> str:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    return "".join(next(c["source"] for c in cells if c["id"] == cell_id))


@pytest.fixture(scope="module")
def tools(tiny_tok):
    namespace = {"params": init_state(NOVA_TINY, TINY_TRAIN, make_mesh())["params"], "MODEL": NOVA_TINY,
                 "tok": tiny_tok}
    exec(_cell("tools"), namespace)
    return namespace


def test_the_last_layer_read_out_is_novas_real_next_word_prediction(tools, tiny_tok):
    rows, probs = tools["layer_guesses"](TEXT)
    hidden = nm.forward(tools["params"], jnp.asarray(encode_plain(tiny_tok, [TEXT])), NOVA_TINY, remat=False)
    expected = np.asarray(jax.nn.softmax(nm.logits(tools["params"], hidden[0, -1])))
    assert probs.shape == (NOVA_TINY.n_layers + 1, NOVA_TINY.vocab_size)
    np.testing.assert_allclose(probs[-1], expected, rtol=2e-2, atol=1e-7)
    assert len(rows) == NOVA_TINY.n_layers + 1 and all(len(guesses) == 3 for _, guesses in rows)


def test_attention_weights_are_the_ones_the_layer_really_uses(tools):
    layer, cfg = 2, NOVA_TINY
    weights, words = tools["attention"](TEXT, layer)
    t = len(words)
    assert weights.shape == (cfg.n_heads, t, t)
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=1e-5)
    assert np.all(np.triu(weights, k=1) == 0)  # no word looks at a later word

    # The model's own attention call on that layer's input, then the same mix made from the notebook's weights.
    states, _ = tools["residuals"](TEXT)
    w = jax.tree.map(lambda a: a[layer - 1], tools["params"]["layers"])
    h = nm.rms_norm(states[layer - 1][None], w["attn_norm"], cfg.norm_eps)
    cos, sin = nm.rope_tables(t, cfg.head_dim, cfg.rope_theta)

    def project(name, heads):
        return (h @ w[name].astype(nm.COMPUTE)).reshape(1, t, heads, cfg.head_dim)

    q, k = nm.apply_rope(project("wq", cfg.n_heads), cos, sin), nm.apply_rope(project("wk", cfg.n_kv_heads), cos, sin)
    v = project("wv", cfg.n_kv_heads)
    expected = jax.nn.dot_product_attention(q, k, v, is_causal=True)[0].astype(jnp.float32)
    shared_v = jnp.repeat(v, cfg.n_heads // cfg.n_kv_heads, axis=2)[0].astype(jnp.float32)
    mixed = jnp.einsum("hqk,khd->qhd", jnp.asarray(weights), shared_v)
    np.testing.assert_allclose(np.asarray(mixed), np.asarray(expected), atol=2e-2)


def test_attention_refuses_a_layer_nova_does_not_have(tools):
    with pytest.raises(ValueError, match="numbered 1 to 2"):
        tools["attention"](TEXT, 0)


def test_the_word_map_gives_each_word_one_spot_in_two_dimensions(tools):
    xy = tools["word_map"](["one", "two", "Paris", "def", "one"])
    assert xy.shape == (5, 2) and np.isfinite(xy).all()
    # the same word lands on the same spot (up to rounding: some CPUs round the rows of one product differently)
    np.testing.assert_allclose(xy[0], xy[4], rtol=0, atol=1e-6)


def test_brain_activity_has_one_row_per_layer_scaled_to_its_busiest_group(tools):
    activity, words = tools["brain_activity"](TEXT, dots=16)
    assert activity.shape == (NOVA_TINY.n_layers + 1, 16) and words
    assert activity.min() >= 0 and np.allclose(activity.max(axis=1), 1.0)


def test_brain_activity_refuses_groups_that_do_not_split_the_width(tools):
    with pytest.raises(ValueError, match="divide"):
        tools["brain_activity"](TEXT, dots=7)


@pytest.fixture
def live(tools):
    namespace = dict(tools)
    exec(_cell("live-engine"), namespace)
    return namespace


def test_live_writes_the_same_words_as_novas_own_generator(live, tiny_tok):
    live["live_start"](TEXT)
    written = [live["live_step"](0)["id"] for _ in range(5)]
    expected = generate(live["params"], NOVA_TINY, encode_plain(tiny_tok, [TEXT]), 5, temperature=0)[0]
    assert written == expected


def test_live_reports_what_happened_inside_while_choosing_a_word(live, tiny_tok):
    start = live["live_start"](TEXT, seed=3)
    step = live["live_step"](0.7)
    t, layers = len(start["tokens"]), NOVA_TINY.n_layers
    assert step["position"] == t and isinstance(step["token"], str)
    assert np.asarray(step["activity"]).shape == (layers + 1, live["LIVE_DOTS"])
    assert len(step["guesses"]) == layers + 1 and all(len(g) == 3 for g in step["guesses"])
    assert len(step["track"]) == layers + 1 and step["confidence"] == pytest.approx(step["track"][-1], abs=1e-4)
    looks = np.asarray(step["attention"])
    assert looks.shape == (layers, t)
    np.testing.assert_allclose(looks.sum(axis=1), 1.0, atol=2e-3)
    second = live["live_step"](0.7)
    assert second["position"] == t + 1  # the word just written is now part of the text


def test_live_attention_is_the_attention_picture_last_row(live):
    live["live_start"](TEXT)
    looks = np.asarray(live["live_step"](0)["attention"])
    for layer in (1, 2):
        weights, _ = live["attention"](TEXT, layer)
        np.testing.assert_allclose(looks[layer - 1], weights[:, -1, :].mean(axis=0), atol=2e-3)


def test_live_prepares_nova_once_for_a_whole_text(live, tiny_tok):
    text = TEXT
    while len(encode_plain(tiny_tok, [text + "\n" + TEXT])[0]) < 64:
        text += "\n" + TEXT
    start = live["live_start"](text)
    words = 70 - len(start["tokens"])  # the text grows past 64 word-pieces while Nova writes
    assert len(start["tokens"]) < 64 < len(start["tokens"]) + words
    for _ in range(words):
        live["live_step"](0)
    assert live["_live_view"]._cache_size() == 1  # prepared once (in Step 6), never again mid-text


def test_live_needs_a_start_first(live):
    live["_live"]["ids"] = []
    with pytest.raises(ValueError, match="live_start"):
        live["live_step"](0.7)


def _live_page() -> str:
    namespace = {}
    exec(_cell("live-page"), namespace)
    return namespace["LIVE_HTML"]


def test_the_panel_finds_every_element_it_uses():
    page = _live_page()
    script = page[page.index("<script>"):]
    wanted = set(re.findall(r'\$\("([\w-]+)"\)', script))
    present = set(re.findall(r'id="([\w-]+)"', page))
    assert wanted and wanted <= present


def test_the_panel_script_is_valid_javascript_with_the_settings_filled_in(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    page = _live_page()
    assert "/*__META__*/null" in page  # Step 8 fills Nova's settings in here
    page = page.replace("/*__META__*/null", json.dumps({"model": "Nova 1B", "step": 11081, "layers": 20}))
    script = tmp_path / "panel.js"
    script.write_text(page[page.index("<script>") + len("<script>"):page.index("</script>")], encoding="utf-8")
    checked = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr


def test_every_code_cell_is_valid_python():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and not any(line.startswith("!") for line in source.splitlines()):
            compile(source, cell["id"], "exec")


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")  # the test machine has no screen
def test_the_pictures_draw_without_errors(tools):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    namespace = dict(tools)
    exec(_cell("pictures"), namespace)
    figures = [namespace["show_layer_guesses"](TEXT), namespace["show_attention"](TEXT, 1),
               namespace["show_word_map"](["one", "two", "three"]), namespace["draw_brain"](TEXT, dots=16)]
    assert all(isinstance(f, plt.Figure) for f in figures)
    plt.close("all")
