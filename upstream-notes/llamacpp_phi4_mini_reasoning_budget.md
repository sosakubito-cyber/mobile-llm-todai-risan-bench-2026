# Bug Report Note (`ggml-org/llama.cpp`): `--reasoning-budget` Does Not Close `<think>` Under the `phi3` Chat Template (`Phi-4-mini-reasoning`, build `b12774`)

## Summary

When serving `microsoft/Phi-4-mini-reasoning` (`Q4_K_M` GGUF) with `llama-server` (CUDA build `b12774`) and `--reasoning on --reasoning-budget 3072`, the server fails to close the `<think>` block once the 3,072-token thinking budget is reached. Across a 69-prompt Japanese university entrance exam suite (`max_tokens=4608` for short-answer items and `max_tokens=6144` for essay items), **39 / 69 prompts** (27 / 52 short-answer, 12 / 17 long-form) hit `max_tokens` inside an unclosed `<think>` span without emitting a final answer, and `T-ENG-2B` degraded into repeating bare `</think>` tokens.

Under the exact same `llama-server` build `b12774` binary and `--reasoning-budget 3072` flag, peer thinking models (`Qwen3.5-2B/4B/9B`, `Qwen3-4B`, `Qwen3-1.7B`, `Gemma-4-E2B/E4B`, `Qwen3-Swallow-8B-RL`, and `SmolLM3-3B` with `--jinja`) properly terminated reasoning at budget and produced final content.

---

## Environment

- **Binary**: `ggml-org/llama.cpp` `llama-server` (`1.1.0-dev` build `b12774`, CUDA)
- **GPU**: NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, full `-ngl 99` GPU offload)
- **Model**: `unsloth/Phi-4-mini-reasoning-GGUF` (`Phi-4-mini-reasoning-Q4_K_M.gguf`, 2.32 GiB, 3.8B parameters)
- **Chat template**: Built-in `phi3` family (`<|system|>...<|end|><|user|>...<|end|><|assistant|>`)

---

## Minimal Reproduction Command

```bash
llama-server \
  -m ./models/Phi-4-mini-reasoning-Q4_K_M.gguf \
  --host 127.0.0.1 \
  --port 18090 \
  -ngl 99 \
  -c 32768 \
  -np 4 \
  -fa on \
  --reasoning on \
  --reasoning-budget 3072
```

Send an OpenAI-compatible request via `/v1/chat/completions` with a non-trivial multi-step reasoning prompt (e.g., `max_tokens=6144`, `temperature=0.8`, `top_p=0.95`).

---

## Observed vs. Expected Behavior

| Condition | Expected Behavior | Observed Behavior (`b12774`) |
|---|---|---|
| Reasoning exceeds `--reasoning-budget 3072` | Sampler forces `</think>` (or template end-of-thought token) at token ~3,072 so the model emits its final answer within `max_tokens=6144`. | `<think>` remains unclosed all the way to `max_tokens` (`content=""` after stripping `<think>`, or inline unclosed `<think>`), triggering empty final output. |
| Rate of budget-bypass failure (69 prompts) | `0 / 69` unclosed `<think>` cutoffs (matches `Qwen3.5`, `Qwen3`, `Gemma-4`, `SmolLM3`). | **27 / 52** Part A prompts + **12 / 17** Part B prompts (**56.5% overall**). |
| Additional artifact (`T-ENG-2B`) | Clean prose translation output. | Degenerative repetition of `</think>` tokens after reasoning exhaustion. |

*(Caveat: `Phi-4-mini-reasoning` is documented as English-only, so non-English prompts trigger longer multilingual deliberation loops—which is precisely why `--reasoning-budget` enforcement is critical to prevent unbounded `<think>` exhaustion.)*

---

## Suspected Root Cause Direction

1. When `Phi-4-mini-reasoning` uses the `phi3` chat template without an explicit `enable_thinking` Jinja grammar hook matching DeepSeek/Qwen `<think>` budget activation, `common_chat_params` / reasoning-budget grammar triggers may either fail to register the `<think>` entry state or fail to inject the closing `</think>` sequence when the inline `<think>` block is emitted by the model rather than opened in the prompt prefix.
2. Checking whether `--jinja` vs built-in `phi3` handler parses `Phi-4-mini-reasoning`'s tokenizer/chat_template `<think>` tags correctly in `llama-server` should clarify why the budget state machine never fired.
