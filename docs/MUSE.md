# HOUSHO on Muse Glimmer 1.5

This tree runs **Muse Glimmer 1.5 30B** (GGUF `UD-IQ4_XS`, 15.7 GB) on one NVIDIA RTX 3090 (sm_86; sm_80 builds too).
The Qwen3.8 Flash Next engine (MoE, delta-net state) and the llama.cpp reference backend were removed; they are in
the git history. Many documents under `docs/` still describe that earlier engine and its A100 measurements.

## Model

Dense decoder, 52 layers, `n_embd` 6656, `n_ff` 19968, 32 query / 2 key-value heads of 128, vocabulary 202048.
Three sliding-window layers (2048, RoPE) then one full-attention layer without position encoding; an attention output
gate; QK-norm; post-attention and post-FFN norms; SwiGLU; logits `20 * tanh(0.19611 * x / 20)`.
Tokenizer: byte-level BPE with the `inkling2` pre-tokenizer; chat template `<|start|>role<|message|>…<|eot|>` with
`<|eom|>` between segments of one assistant turn (thoughts to `self`, notes, one tool call each).

## Source

| | |
|---|---|
| `src/native/tokenizer.cpp` | tokenizer and chat template (13/13 prompts identical to the Jinja2 template, `native_chat_template_test`) |
| `src/native/gguf.cpp` | GGUF reader |
| `src/native/cuda/muse.cu` | the CUDA engine `MuseGpu`; weights stay quantized on the GPU |
| `src/native/cuda/kv.cu` | paged fp16 KV pool with copy-on-write forks |
| `src/inference/engine_native.cpp` | `housho::Engine` on `MuseGpu` |
| `src/server/serve.cpp` | OpenAI-style `/v1/chat/completions` with tool calls |
| `src/agent/agent.cpp` | the agent runtime; prompts and tool calls in the model's format |

## Build and run

```
cmake -S . -B build-native -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc   # needs nvml.h (cuda-nvml-dev)
cmake --build build-native -j8
build-native/housho-serve --model <gguf> --seqs 4 --ctx-per-seq 8192 --port 8088 --data <dir>
```

Environment: `HOUSHO_NATIVE_KV_GIB` (KV pool, default 3), `HOUSHO_NATIVE_BATCH` (tokens per step, default 512),
`HOUSHO_DEBUG=1` (raw generations and failed tool calls on stderr), `MUSE_PROF=1` (time per kernel group).

## Engine

- Decode, up to 16 tokens: activations quantized to int8 per 32 values (as llama.cpp does). One token: a warp per
  row (`dp4a`); 3 to 16 tokens: Q4_K and Q5_K on int8 tensor cores (`mma.m16n8k32`) with the weights as stored.
- Many tokens (prompt evaluation): Q4_K, Q5_K and IQ3_S on int8 tensor cores with the activation tile in shared
  memory; Q6_K through float16 WMMA after decoding the weight tile.
- Attention: positions split over blocks and merged (flash-decoding style).

## Verification

Greedy generation of 24 tokens is identical to llama.cpp on a 14-token and a 2939-token prompt (past the 2048
window). Logits correlation with llama.cpp: 0.9991 and 0.9893. Both use int8 activations, so the logits differ in
the last digits.

## Speed (RTX 3090, `native_muse_bench`, saved in `docs/muse-bench-*.txt`)

| | first version | now |
|---|---|---|
| prompt evaluation, 512 tokens | 65.7 tok/s | 783 tok/s |
| decode, 1 sequence | 21.3 tok/s | 36.7 tok/s |
| decode, 16 sequences (total) | 57.2 tok/s | 311 tok/s |

Bandwidth bound for one sequence is about 16.6 ms per token (880 GB/s measured); the engine takes 27 ms.
Not done: CUDA Graphs (the launch queue is not the limit: enqueueing takes 5 ms of 27), tensor cores for Q6_K and
for IQ3_S while decoding, a host tier for the KV pool.

## Known limits

- `test_agent_native`: the word-reversal check of the parallel-worker test can fail when the model misspells
  the reversed word (a model error, not a runtime error).
- Only one process can hold the model on a 24 GB card.

## Image input

The vision projector (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`) runs natively on the GPU: see
[webui/README.md](../webui/README.md#images). `housho-serve` accepts OpenAI `image_url` parts (base64 data URLs) in user
and tool messages; `native_vision_check` compares the encoder with llama.cpp's.
