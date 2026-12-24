from __future__ import annotations

import ast
import json
import re
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "deepseek-math-distillation.ipynb"


def cells(kind=None):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [c for c in notebook["cells"] if kind is None or c["cell_type"] == kind]


def text(kind=None):
    return "\n".join("".join(c["source"]) for c in cells(kind))


def test_the_notebook_is_valid_and_has_no_outputs():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4 and notebook["metadata"]["colab"]["gpuType"] == "T4"
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in cells("code"))
    assert cells()[0]["cell_type"] == "markdown"


def test_every_code_cell_compiles():
    for cell in cells("code"):
        source = "\n".join(line for line in "".join(cell["source"]).splitlines()
                           if not line.lstrip().startswith(("!", "%")))
        ast.parse(source)


def test_it_needs_no_key_and_holds_none():
    assert "API_TOKEN" not in text() and not re.search(r"\b[0-9a-f]{32,}\b", text()) and "KGAT" not in text()


def test_it_makes_the_problems_and_runs_math_generate_onto_google_drive():
    code = text("code")
    for needle in ("[distill-gpu]", "github.com/Rover1218/nova-1b", "drive.mount", "math-problems", "math-generate",
                   "--hours", "uninstall"):
        assert needle in code, needle
    assert "--upload" not in code


def test_it_stops_when_there_is_no_gpu():
    code = text("code")
    assert "nvidia-smi" in code and "SystemExit" in code and "T4" in code
    assert "FileNotFoundError" in code  # a CPU runtime has no nvidia-smi at all


def test_step_three_stops_when_the_download_or_install_failed():
    [install] = [c for c in cells("code") if "distill-gpu" in "".join(c["source"])]
    source = "".join(install["source"])
    assert "gsm8k-train.jsonl" in source and "import llmdata" in source and "SystemExit" in source


def test_the_instructions_say_to_keep_the_tab_open_and_run_again():
    words = text("markdown").lower()
    assert "keep" in words and "tab" in words and "run all" in words and "finished" in words
    assert "restart session" in words and "do not" in words  # here it would stop the work
    assert "20 minutes" in words  # the first progress line comes only after the model download and one batch
