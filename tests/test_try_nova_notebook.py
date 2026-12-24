from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


@pytest.mark.parametrize("path", sorted(NOTEBOOKS.glob("*.ipynb")), ids=lambda p: p.stem)
def test_every_notebook_compiles_has_no_outputs_and_needs_no_key(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    for cell in (c for c in cells if c["cell_type"] == "code"):
        source = "".join(cell["source"])
        assert not cell.get("outputs") and cell.get("execution_count") is None
        assert "userdata" not in source and "TOKEN" not in source
        ast.parse("\n".join(line for line in source.splitlines() if not line.startswith(("!", "%"))))


def test_try_nova_downloads_the_public_model():
    code = json.dumps(json.loads((NOTEBOOKS / "try-nova.ipynb").read_text(encoding="utf-8")))
    assert "Anindya121/Llama-Nova-1B-Chat" in code
