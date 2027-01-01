# Run Nova with llama.cpp (GGUF)

[llama.cpp](https://github.com/ggml-org/llama.cpp) runs models on an ordinary computer, without a GPU. It needs the
model as a GGUF file, which can also be quantized: stored with fewer bits per number, so 1.94 GB becomes 0.60 GB.

Ready to download: [Llama-Nova-1B-Chat-GGUF](https://huggingface.co/nvikou/Llama-Nova-1B-Chat-GGUF) (Q4_K_M, 0.60 GB). To make the files yourself, read on.

GGUF conversion and guide by [Vikou C Nelson](https://github.com/nvikou).

## Convert

```bash
git clone https://github.com/ggml-org/llama.cpp
git -C llama.cpp checkout 7635c1fd4ea1183536bbefe7bf1f2d5aafafdad9  # the version this was tested with
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build -j --target llama-quantize llama-completion
pip install torch "transformers>=4.56" sentencepiece safetensors huggingface_hub ./llama.cpp/gguf-py

hf download Anindya121/Llama-Nova-1B-Chat --local-dir Llama-Nova-1B-Chat
python examples/convert_to_gguf.py --llama-cpp llama.cpp --model Llama-Nova-1B-Chat --types Q4_K_M
```

llama.cpp's converter does not know Nova's tokenizer and stops on it. Nova splits text with the same rule as Qwen2, which
llama.cpp does know, so the script checks the rule and passes that name on.

## Ask

```bash
llama.cpp/build/bin/llama-completion -m nova-gguf/nova-1b-chat-q4_k_m.gguf -no-cnv --temp 0 -n 400 \
  -p $'<|im_start|>user\nWrite a Python function that checks whether a number is prime.<|im_end|>\n<|im_start|>assistant\n'
```

## In a browser or on a phone

- **Browser:** [wllama](https://github.com/ngxson/wllama) is llama.cpp for web pages. It loads the Q4_K_M file as it is, with
  no server and no GPU, and what you type stays on your computer.
- **Phone:** at 0.60 GB, the Q4_K_M file is small enough for apps that open GGUF files, such as PocketPal AI (iPhone, Android)
  or SmolChat (Android).

## What quantizing costs

30 two-digit additions and subtractions ("What is 12 + 30?"), greedy, on Colab's CPU:

| File | Size | Right answers |
|---|---|---|
| F16 (not quantized) | 1.94 GB | 18 of 30 |
| Q8_0 | 1.03 GB | 20 of 30 |
| Q5_K_M | 0.69 GB | 16 of 30 |
| Q4_K_M | 0.60 GB | 19 of 30 |

The differences are within chance for 30 questions: no loss shows here, but a small one would not show either. Single
answers do change (12 + 30 gave 42 before and 52 after Q4_K_M). HumanEval, MBPP, GSM8K and the honesty questions have not
been run on the GGUF files.
