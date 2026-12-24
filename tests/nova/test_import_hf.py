from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nova.config import NOVA_1B, NOVA_TINY
from nova.export_hf import export_hf
from nova.import_hf import load_hf
from nova.model import forward, init_params, logits

TOKENS = [5, 17, 99, 3, 250, 42, 7, 300]


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    params = init_params(NOVA_TINY, jax.random.PRNGKey(0))
    out = tmp_path_factory.mktemp("hf") / "nova"
    export_hf(params, NOVA_TINY, out, prompts=[TOKENS])
    return params, out


def test_loading_the_hugging_face_folder_gives_back_novas_own_parameters(exported):
    params, folder = exported
    loaded = load_hf(folder, NOVA_TINY)
    assert jax.tree.structure(loaded) == jax.tree.structure(params)
    for got, want in zip(jax.tree.leaves(loaded), jax.tree.leaves(params)):
        assert got.shape == want.shape and np.array_equal(got, want.astype(jnp.bfloat16))


def test_the_loaded_model_predicts_what_the_original_predicts(exported):
    params, folder = exported
    tokens = jnp.asarray([TOKENS], dtype=jnp.int32)

    def predict(p):
        return np.asarray(logits(p, forward(p, tokens, NOVA_TINY, remat=False)))

    as_saved = jax.tree.map(lambda x: x.astype(jnp.bfloat16), params)
    np.testing.assert_allclose(predict(load_hf(folder, NOVA_TINY)), predict(as_saved), atol=1e-3)


def test_a_folder_of_another_size_is_refused(exported):
    with pytest.raises(ValueError, match="not the model"):
        load_hf(exported[1], NOVA_1B)
