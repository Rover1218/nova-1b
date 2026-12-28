"""Convert Llama-Nova-1B-Chat to GGUF and quantize it, so llama.cpp can run it without a GPU.

    python examples/convert_to_gguf.py --llama-cpp ../llama.cpp --model path/to/Llama-Nova-1B-Chat --out nova-gguf

Needs a llama.cpp checkout with ``llama-quantize`` built (see docs/gguf.md). llama.cpp recognises a tokenizer by a
hash and does not know Nova's, so its converter stops. Nova's splitting rule is the one llama.cpp calls "qwen2": this
script checks that, then runs the converter with that name.
"""
from __future__ import annotations

import argparse
import json
import runpy
import subprocess
import sys
from pathlib import Path

PRE_TOKENIZER = "qwen2"  # llama.cpp's name for the rule below
SPLIT_REGEX = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def check_tokenizer(model: Path) -> None:
    """Raise unless the model's tokenizer splits text with the rule llama.cpp calls "qwen2"."""
    rule = json.loads((model / "tokenizer.json").read_text(encoding="utf-8"))["pre_tokenizer"]
    steps = rule.get("pretokenizers", [])
    if [s["type"] for s in steps] != ["Split", "ByteLevel"] or steps[0]["pattern"].get("Regex") != SPLIT_REGEX:
        raise ValueError(f"{model} does not use Nova's splitting rule; its GGUF would read text wrongly")


def to_gguf(llama_cpp: Path, model: Path, out_file: Path) -> None:
    """Run llama.cpp's own converter (16-bit floats), telling it which splitting rule to write down."""
    sys.path.insert(0, str(llama_cpp))
    from conversion.base import TextModel

    TextModel.get_vocab_base_pre = lambda self, tokenizer: PRE_TOKENIZER
    script = str(llama_cpp / "convert_hf_to_gguf.py")
    sys.argv = [script, str(model), "--outtype", "f16", "--outfile", str(out_file)]
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as stop:
        if stop.code:
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llama-cpp", type=Path, required=True, help="llama.cpp checkout, already built")
    parser.add_argument("--model", type=Path, required=True, help="folder with the Hugging Face model")
    parser.add_argument("--out", type=Path, default=Path("nova-gguf"), help="folder for the GGUF files")
    parser.add_argument("--types", nargs="+", default=["Q4_K_M"], help="for example Q4_K_M Q8_0")
    args = parser.parse_args()
    check_tokenizer(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    full = args.out / "nova-1b-chat-f16.gguf"
    to_gguf(args.llama_cpp.resolve(), args.model.resolve(), full.resolve())
    files = [full]
    for kind in args.types:
        files.append(args.out / f"nova-1b-chat-{kind.lower()}.gguf")
        subprocess.run([str(args.llama_cpp / "build/bin/llama-quantize"), str(full), str(files[-1]), kind], check=True)
    for path in files:
        print(f"{path}: {path.stat().st_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
