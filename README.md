# Granite.c

A minimal, educational implementation of the **IBM Granite 4.0 350M** transformer model in pure C. This project demonstrates the core mechanics of large language model inference from scratch without relying on external deep learning frameworks, prioritizing code clarity and readability over production-level speed.

## Overview

Granite.c implements a complete decoder-only transformer inference pipeline in C, covering weight loading, tokenization, prefill, KV-cached autoregressive generation, and live terminal telemetry:

- **Transformer Architecture**: Grouped-Query Attention (GQA), SwiGLU feed-forward blocks, RMSNorm, precomputed RoPE cache (`rope_cache_init()` / `RopeCache`), and Granite muP scaling factors.
- **BF16 & Q8_0 Weight Support**: Loads BFloat16 (`BF16`) tensors directly or dequantizes GGUF `Q8_0` blocks to `BF16` at load time (automatically inferred from `BASE_DIR`).
- **Batched Sequence Forward Pass & Prefill**: `forward_sequence()` processes multi-token prompts in a single prefill pass using `matmul_bf16()`, with configurable `attention_mask`, `update_kv_cache` control (supporting read-only drafting), and top-$k$ logit extraction.
- **Native C Tokenizer & Chat Formatting**: Trie-based greedy longest-prefix encoder (`tokenize()`), UTF-8 detokenizer (`detokenize()`), and Granite chat template helper (`append_chat_message()` with `<|start_of_role|>`, `<|end_of_role|>`, and `<|end_of_text|>`).
- **OpenMP Parallelization & Live Telemetry**: Multi-threaded matrix operations (`MATVEC_THREADS` in `src/math_utils.h`), live ANSI terminal streaming on `stdout` (`src/console_utils.c`), and a per-token throughput table on `stderr` reporting prefill tok/s, overall tok/s, 4-token sliding-window tok/s, token ID, hex ID, and detokenized token (`src/timing.c`).

## Architecture Details

### Model Configuration (Granite 4.0 350M)

| Parameter | Value |
| :--- | :--- |
| **Vocabulary Size** | 100,352 tokens |
| **Context Length** | 32,768 tokens |
| **Model Dimension (`D_MODEL`)** | 1,024 |
| **Number of Layers (`N_LAYERS`)** | 28 |
| **Query Heads (`N_HEADS`)** | 16 |
| **Key/Value Heads (`N_KV_HEADS`)** | 4 (GQA 4:1 ratio) |
| **Head Dimension (`HEAD_DIM`)** | 64 |
| **Feed-Forward Dimension (`D_FF`)** | 2,048 |
| **RoPE Dimension / Base** | 64 / 10,000,000.0 |

### Granite muP Scaling Constants

Defined in `src/model.h`:
- **Embedding Scale (`EMBEDDING_SCALE`)**: `12.0`
- **Residual Scale (`RESIDUAL_SCALE`)**: `0.2630000114`
- **Logit Scale (`LOGIT_SCALE`)**: `4.0`
- **Attention Scale (`ATTENTION_SCALE`)**: `1 / HEAD_DIM = 0.015625`
- **RMSNorm Epsilon (`RMS_EPS`)**: `1e-5`

## Project Structure

```text
granite.c/
├── src/
│   ├── main.c              # Entry point, prefill, generation loop, and telemetry
│   ├── model.h             # Model architecture, muP constants, KVCache, RopeCache
│   ├── model_init.c/.h     # Model initialization, weight loading, random init
│   ├── forward.c/.h        # Sequence forward pass, GQA attention, MLP, RoPE cache
│   ├── tokenizer.c/.h      # Trie-based C tokenizer, detokenizer, chat formatting
│   ├── weights_loader.c/.h # Binary BF16, Q8_0 (dequantized), and F32 tensor loaders
│   ├── timing.c/.h         # Overall and sliding-window tok/s throughput tracker
│   ├── console_utils.c/.h  # ANSI terminal width & multi-line stream clearing
│   ├── dtype.h             # BFloat16 type and float32 conversions
│   ├── math_utils.h        # OpenMP matvec/matmul, RMSNorm, softmax
│   ├── activations.h       # SiLU and SwiGLU activation functions
│   └── utils.h             # Pointer checks and argmax / multinomial sampling
├── granite-4.0-350m-BF16/  # BF16 model directory (git-ignored)
│   ├── model.gguf          # Original GGUF model file
│   ├── vocab.txt           # Exported vocabulary (one token per line)
│   ├── weights_index.json  # Extracted tensor metadata
│   └── weights/            # Extracted binary tensor files
├── granite-4.0-350m-Q8_0/  # Optional Q8_0 model directory (git-ignored)
├── extract_weights.py      # GGUF to binary tensor extractor
├── export_vocab.py         # Hugging Face tokenizer vocabulary exporter
├── tokenize.py             # Optional legacy Python helper to inspect chat tokens
├── requirements.txt        # Python dependencies for extraction scripts
├── Makefile                # Release and debug build targets
└── README.md               # This file
```

## Prerequisites

- **Operating System**: Linux (uses POSIX/Linux headers such as `<linux/limits.h>`, `<sys/ioctl.h>`, and `clock_gettime`)
- **C Compiler & Build Tools**: `gcc` with OpenMP support (`-fopenmp`) and `make`
- **Python 3.8+**: Required only for one-time weight and vocabulary extraction (`numpy`, `gguf`, `transformers` via `requirements.txt`)

## Getting Started

### 1. Download the Model

Download either the **BF16** (default) or **Q8_0** GGUF model from Hugging Face (`ibm-granite/granite-4.0-350m-GGUF`):

```bash
# BF16 (default)
mkdir -p granite-4.0-350m-BF16
wget "https://huggingface.co/ibm-granite/granite-4.0-350m-GGUF/resolve/main/granite-4.0-350m-bf16.gguf?download=true" -O granite-4.0-350m-BF16/model.gguf

# Or Q8_0
mkdir -p granite-4.0-350m-Q8_0
wget "https://huggingface.co/ibm-granite/granite-4.0-350m-GGUF/resolve/main/granite-4.0-350m-q8_0.gguf?download=true" -O granite-4.0-350m-Q8_0/model.gguf
```

### 2. Extract Weights and Vocabulary

Create a Python virtual environment, install dependencies, and extract the tensors and vocabulary:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Extract weights and vocabulary (defaults to granite-4.0-350m-BF16)
python3 extract_weights.py
python3 export_vocab.py

# Or specify granite-4.0-350m-Q8_0 explicitly:
# python3 extract_weights.py granite-4.0-350m-Q8_0
# python3 export_vocab.py granite-4.0-350m-Q8_0
```

This creates `weights/`, `weights_index.json`, and `vocab.txt` inside the target model directory.

### 3. Build the Project

Compile with `make`:

```bash
make          # Release build -> build/release/granite-c
make debug    # Debug build (-O0 -g) -> build/debug/granite-c
make clean    # Remove build artifacts
```

### 4. Run Inference

Run the release binary directly or via `make`:

```bash
./build/release/granite-c
# or: make run
# or: make run-debug
```

- **`stdout`** displays the live streaming generated text (`>> OUTPUT: ...`), updating in place with ANSI terminal control.
- **`stderr`** prints a tabular log containing the prefill throughput (`PREFILL(N)`), per-token generation index, decimal/hex token ID, overall tok/s, 4-token sliding-window tok/s, and the detokenized token string.

By default, `src/main.c` encodes the raw prompt `"Hello"` using `tokenize()`. To use Granite's chat format instead, uncomment the `append_chat_message()` block in `src/main.c` and rebuild.

## Code Walkthrough

### Forward Pass (`src/forward.c`)

`forward_sequence()` executes a sequence of tokens through the model:

1. **Embedding Lookup**: Converts input token IDs to `D_MODEL` vectors from `token_embd` (BF16 to FP32) and scales by `EMBEDDING_SCALE`.
2. **Transformer Layers (`N_LAYERS = 28`)**:
   - **Attention (`forward_layer_attn`)**: RMSNorm -> Q/K/V projections (`matmul_bf16`) -> precomputed RoPE rotation (`apply_rope_qk`) -> optional KV-cache write (`update_kv_cache`) -> GQA attention with `ATTENTION_SCALE` and causal/custom mask -> output projection -> scaled residual (`RESIDUAL_SCALE`).
   - **MLP (`forward_layer_mlp`)**: RMSNorm -> gate & up projections (`matmul_bf16`) -> SwiGLU activation (`swiglu`) -> down projection -> scaled residual (`RESIDUAL_SCALE`).
3. **Output Normalization & Logits**: Final RMSNorm -> tied-weight projection against `token_embd` (`matvec_bf16`) -> scaled by `LOGIT_SCALE` -> top-$k$ extraction.

### KV-Cache (`src/model.h`)

To avoid recomputing keys and values for past tokens during autoregressive generation, `KVCache` stores:
- `key_cache[N_LAYERS][N_KV_HEADS][MAX_SEQ_LEN][HEAD_DIM]`
- `value_cache[N_LAYERS][N_KV_HEADS][MAX_SEQ_LEN][HEAD_DIM]`

### Tokenization (`src/tokenizer.c`)

- Loads `vocab.txt` into both an ID-to-string table and a byte-level Trie.
- Maps spaces to `Ġ` (`U+0120`) and newlines to `Ċ` (`U+010A`).
- `tokenize()` performs greedy longest-prefix matching; `append_chat_message()` wraps `system`, `user`, and `assistant` turns with Granite's special role tokens.

## Performance Notes

This implementation is **designed for clarity rather than maximum throughput**. It uses straightforward OpenMP loops (`MATVEC_THREADS = 12` in `src/math_utils.h`) without SIMD intrinsics or BLAS kernels.

## Customization

- **Switch BF16 / Q8_0**: Change `BASE_DIR` in `src/main.c` between `"granite-4.0-350m-BF16"` and `"granite-4.0-350m-Q8_0"`.
- **Thread Count**: Adjust `MATVEC_THREADS` in `src/math_utils.h`.
- **Generation Length & Prompt**: Edit `NUM_TOKENS`, `TOP_K`, and the prompt / `append_chat_message()` calls in `src/main.c`.
- **Sampling Strategy**: Greedy decoding (`top_k = 1`) is used by default in `src/main.c`. `src/utils.h` also provides `sample_argmax()` and `sample_multinomial()` for experimentation.

## Learning Resources

This implementation demonstrates concepts from:

- [**"Attention Is All You Need"**](https://arxiv.org/pdf/1706.03762) (Vaswani et al., 2017) — Original Transformer architecture
- [**"RoFormer: Enhanced Transformer with Rotary Position Embedding"**](https://arxiv.org/pdf/2104.09864) (Su et al., 2021) — RoPE positional encoding
- [**"GQA: Training Generalized Multi-Query Transformer"**](https://arxiv.org/pdf/2305.13245) (Ainslie et al., 2023) — Grouped-Query Attention
- [**"GLU Variants Improve Transformer"**](https://arxiv.org/pdf/2002.05202) (Shazeer, 2020) — SwiGLU activation

## License

This project is for educational purposes. Please refer to [IBM Granite's license](https://github.com/ibm-granite/granite-4.0-nano-language-models/blob/main/LICENSE) for model usage terms.
