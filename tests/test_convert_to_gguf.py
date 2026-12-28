import json
import shutil
from pathlib import Path

import pytest

from examples.convert_to_gguf import check_tokenizer

TOKENIZER = Path(__file__).resolve().parents[1] / "tokenizer" / "tokenizer.json"


def test_novas_tokenizer_uses_the_rule_llama_cpp_knows(tmp_path):
    shutil.copy(TOKENIZER, tmp_path / "tokenizer.json")
    check_tokenizer(tmp_path)


def test_another_splitting_rule_is_refused(tmp_path):
    data = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    data["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = r"\s+"
    (tmp_path / "tokenizer.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="splitting rule"):
        check_tokenizer(tmp_path)
