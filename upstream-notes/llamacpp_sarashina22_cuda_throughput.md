# Performance Note (`ggml-org/llama.cpp`): ~30× CUDA Generation Throughput Regression on `Sarashina2.2-3B-Instruct` (`Q4_K_M`, 5.6 tok/s on RTX 5090, build `b12774`)

## Summary

During a 26-model local LLM evaluation on an NVIDIA GeForce RTX 5090 (32,607 MiB VRAM) using `llama-server` CUDA build `b12774` with identical full-offload flags (`-ngl 99 -c 32768 -np 4 -fa on`), `sbintuitions/sarashina2.2-3b-instruct-v0.1` (`Q4_K_M` GGUF, 1.92 GiB) achieved a median generation speed of only **5.6 tok/s**, causing 2 of 17 long-form prompts to hit the 420-second request timeout.

Every peer 1.7B–4.3B `Q4_K_M` model evaluated on the exact same GPU, binary, and server flags achieved **153.0–253.9 tok/s** (27× to 45× faster).

---

## Environment

- **Binary**: `ggml-org/llama.cpp` `llama-server` (`1.1.0-dev` build `b12774`, CUDA)
- **GPU**: NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, single-model sequential runs with >30,000 MiB free VRAM before each load)
- **Model**: `sbintuitions/sarashina2.2-3b-instruct-v0.1` (`sarashina2.2-3b-instruct-v0.1-Q4_K_M.gguf`, 3.0B parameters, 1.92 GiB)

---

## Observed Throughput Comparison (Identical Binary & Flags)

All runs below used `llama-server b12774` with `-ngl 99 -c 32768 -np 4 -fa on` across the identical 69-prompt benchmark suite:

| Model (`Q4_K_M`) | Params | GGUF Size | Median Speed (`tok/s`) | Ratio vs. `Sarashina2.2-3B` |
|---|---:|---:|---:|---:|
| **`Sarashina2.2-3B-Instruct`** | **3.0B** | **1.92 GiB** | **5.6** | **1.0× (Anomaly)** |
| `Gemma-3-4B-IT` | 4.3B | 2.32 GiB | 153.0 | 27.3× |
| `Qwen3.5-4B` | 4.0B | 2.55 GiB | 158.2 | 28.3× |
| `Qwen3-4B (/think)` | 4.0B | 2.33 GiB | 166.8 | 29.8× |
| `Ministral-3-3B-Reasoning` | 3.4B | 2.00 GiB | 182.6 | 32.6× |
| `Phi-4-mini-instruct` | 3.8B | 2.32 GiB | 192.8 | 34.4× |
| `SmolLM3-3B` | 3.0B | 1.78 GiB | 207.7 | 37.1× |
| `Qwen3-1.7B` | 1.7B | 1.03 GiB | 253.9 | 45.3× |

---

## Minimal Reproduction Command

```bash
llama-server \
  -m ./models/sarashina2.2-3b-instruct-v0.1-Q4_K_M.gguf \
  --host 127.0.0.1 \
  --port 18090 \
  -ngl 99 \
  -c 32768 \
  -np 4 \
  -fa on
```

Also reproducible via `llama-bench`:

```bash
llama-bench -m ./models/sarashina2.2-3b-instruct-v0.1-Q4_K_M.gguf -ngl 99 -fa 1 -p 512 -n 256
```

---

## Impact & Suggested Investigation

- **Impact on Benchmark**: `Sarashina2.2-3B-Instruct` scored **38 / 80** on UTokyo Japanese (including **6 / 20** on Classical Japanese / Kobun, #1 among all 25 mobile models), showing strong Japanese literary value if inference speed matches peer 3B models. Because of the 5.6 tok/s bottleneck, two UTokyo Mathematics items (`T-MATH-3` and `T-MATH-6`) timed out at 420s.
- **Diagnostic Checks to Run**:
  1. Inspect `llama-server` startup logs to verify whether all transformer layers and ops (`output.weight` / `token_embd` / custom GQA head counts or vocab dimension) actually executed on CUDA rather than falling back to CPU per-token logits or unoptimized dequantization kernels.
  2. Check GGUF tensor types in `sarashina2.2-3b-instruct-v0.1-Q4_K_M.gguf` (e.g., if `F32`/`Q8_0` fallback or unaligned tensor dimensions bypass FlashAttention / MMQ CUDA kernels under `-fa on` on Blackwell / `sm_120`).
