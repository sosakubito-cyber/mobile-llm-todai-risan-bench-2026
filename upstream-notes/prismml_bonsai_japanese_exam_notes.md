# Technical Note (`PrismML-Eng/Bonsai-demo`): 2026 University of Tokyo Science III Benchmark Results & `presence_penalty` Observations on `Ternary-Bonsai-2 / 2.5`

## Summary

We evaluated all five PrismML ultra-low-bit models (`Ternary-Bonsai-2.5-27B`, `Ternary-Bonsai-2-9B`, `Ternary-Bonsai-2-4B`, `Ternary-Bonsai-2-2B`, and 1-bit `Bonsai-27B Q1_0`) on a 69-item Japanese university entrance exam suite combining the **2026 DNC Common Test** (52 items across 8 subjects, deterministic grading) and the **2026 University of Tokyo Science III (東大理三) Second-Stage Exam** (17 full problems across Mathematics, English, Japanese, Physics, and Chemistry, anonymized blind rubric grading calibrated at $r = 0.9905, \text{MAE} = 0.86$ pts).

Using `PrismML-Eng/llama.cpp` release `prism-b12368-cefef7c` (CUDA), **`Ternary-Bonsai-2.5-27B` (5.58 GiB, `PTQ1_0` 1.76 bpw) scored 387.58 / 550**, ranking **#1 among 25 smartphone-sized models** and surpassing both the official 2026 UTokyo Science III passing minimum (**346.09**) and admitted student mean (**377.79**).

---

## 1. Benchmark Summary Across All 5 Bonsai Models

| Mobile Rank (of 25) | Model | Quant | GGUF Size | Est. Mobile RAM | RTX 5090 Median | Kyotsu Test (52 items) | UTokyo Stage 2 (/440) | **Composite (/550)** |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **#1** | `Ternary-Bonsai-2.5-27B` | `PTQ1_0` (1.76 bpw) | 5.58 GiB | 7.52 GB | 107.0 tok/s | 89.6% (47/52) | **289** | **387.58** |
| **#5** | `Ternary-Bonsai-2-9B` | `PTQ1_0` (1.78 bpw) | 1.86 GiB | 2.94 GB | 171.2 tok/s | 78.9% (43/52) | **205** | **291.76** |
| **#7** | `Bonsai-27B` | `Q1_0` (1.125 bpw) | 3.54 GiB | 5.17 GB | 123.3 tok/s | 77.1% (41/52) | **183** | **267.81** |
| **#9** | `Ternary-Bonsai-2-4B` | `PTQ1_0` (1.81 bpw) | 0.88 GiB | 1.72 GB | 216.5 tok/s | 80.0% (44/52) | **173** | **261.03** |
| **#22** | `Ternary-Bonsai-2-2B` | `PTQ1_0` (1.83 bpw) | 0.40 GiB | 1.06 GB | 355.6 tok/s | 54.4% (26/52) | **57** | **116.84** |

### Highlights

- **Bonsai-2.5-27B outperforms a 25.91 GiB `Q8_0` 26B desktop anchor in UTokyo English & Kanbun**: `Ternary-Bonsai-2.5-27B` achieved **103 / 120** on UTokyo English (#1 overall across all 26 models, including 38/40 on `4B` translation and 27/30 on `2A` free essay) and **20 / 20** on UTokyo Classical Chinese (`T-KOK-3` Kanbun).
- **Sub-1 GiB inversion (`Ternary-Bonsai-2-4B` at 0.88 GiB)**: `Ternary-Bonsai-2-4B` achieved **80.0%** on the Common Test (100% on English Reading, Math IIBC, Physics, Chemistry) and **261.03 / 550**, outscoring 4-bit `Qwen3-8B` (4.87 GiB, `256.01`).
- **1.76-bit Ternary vs. 1.125-bit Binary (`Bonsai-2.5-27B` vs. `Bonsai-27B Q1_0`)**: Moving from 1-bit (`Q1_0`) to 1.76-bit Ternary (`PTQ1_0`) adds **+119.77 pts** on this bilingual STEM + Japanese humanities suite, largely because 1-bit `Q1_0` suffers Japanese kanji accuracy and translation fidelity drops (`T-ENG-1A` 8/25, `T-KOK-3` 4/20).
- **Critical parameter threshold**: `Ternary-Bonsai-2-2B` (0.40 GiB) falls below the memorization/language boundary for Japanese reading comprehension (`T-KOK` 1/80, Kyotsu Math IA 0%), confirming **4B+** as the practical floor for ternary compression on multilingual exams.

---

## 2. Operational & Sampler Observations (`presence_penalty=1.0` vs `0.0`)

All 5 Bonsai models were served with `--min-p 0 --top-k 20 --reasoning on --reasoning-budget 3584` (`max_tokens=4608` Part A / `6144` Part B). We observed two actionable behaviors:

1. **Kanji-Conversion Tail Loop / Thinking Bleed Under `presence_penalty=1.0` (`Bonsai-2-4B` / `2-9B`)**:
   - Following model card defaults, `Ternary-Bonsai-2-2B/4B/9B` used `temperature=1.0, top_p=0.95, presence_penalty=1.0`.
   - On `T-KOK-1` subquestion `(5)` (Japanese kanji writing), `Ternary-Bonsai-2-4B` and `2-9B` exhibited English thinking-process bleed at the end of the kanji output or hit `max_tokens=6144` (`T-KOK-1` comment on `2-9B`: `"思考の混入で0点"` on subquestion 5).
   - In contrast, `Ternary-Bonsai-2.5-27B` with `presence_penalty=0.0` recorded **0 fallback retries across all 69 items** and clean kanji/Kanbun outputs. Testing `presence_penalty=0.0` (or `0.0–0.5`) on Japanese-heavy `Bonsai-2-4B/9B` tasks is recommended.
2. **Reasoning Truncation at `max_tokens=6144` on Multi-Part STEM Proofs**:
   - `Ternary-Bonsai-2.5-27B` exhausted `max_tokens=6144` on **9 of 17** Part B problems (`T-MATH-1/4/5/6`, `T-PHY-1/2`, `T-CHM-1/2`), truncating final subquestions after solving earlier parts correctly. Desktop users running `Bonsai-2.5-27B` with `-c 32768` and `max_tokens=16384` should see meaningful headroom above `387.58 / 550`.
3. **Hadamard Rotation & App Compatibility Note**:
   - Standard apps using stock `llama.cpp >= b11556` must use `Q2_0` weights (and configure `min_p=0, top_k=20`), whereas `PTQ1_0` (CUDA/CPU smallest size) and `PQ2_0` (Apple Metal) require `PrismML-Eng/llama.cpp` or `PrismML-Eng/mlx-swift`.
