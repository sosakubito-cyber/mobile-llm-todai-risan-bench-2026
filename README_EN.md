> 🌐 **Language / 言語 / 语言 / 언어**: [日本語](./README.md) | [English](./README_EN.md) | [简体中文](./README_ZH.md) | [한국어](./README_KO.md)
> 📄 **Full Technical Report**: [日本語レポート](./REPORT_JA.md) | [English Report](./REPORT_EN.md) | [中文完整报告](./REPORT_ZH.md) | [한국어 전체 보고서](./REPORT_KO.md)
> 📰 **Companion Articles (Japanese)**: [Zenn Technical Deep-Dive](https://zenn.dev/sosakubito/articles/af3c3cf07e0e7f) | [note Smartphone Setup Guide](https://note.com/econgrad/n/n3099ad1de31b)

# Mobile LLM Todai Risan Bench 2026 — Testing 25 mobile LLM configurations and one PC reference on Japan’s 2026 entrance exams

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Languages](https://img.shields.io/badge/Docs-JA%20%7C%20EN%20%7C%20%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87%20%7C%20%ED%95%9C%EA%B5%AD%EC%96%B4-violet.svg)](#)
[![Models](https://img.shields.io/badge/Models-26%20Configs%20(25%20Mobile%20%2B%201%20PC)-indigo.svg)](./data/scoreboard_26models.csv)
[![Exam Year](https://img.shields.io/badge/Exam-2026%20Kyotsu%20%26%20UTokyo%20Risan-teal.svg)](./data/README_EXAM_SOURCES.md)
[![Calibration](https://img.shields.io/badge/Anchor%20Calibration-r%3D0.9905%20(MAE%200.86)-emerald.svg)](./data/master_26models_summary.json)

**We tested 26 local LLM configurations on 52 Common Test questions and 17 University of Tokyo problems.** Two mobile configurations exceeded the [Science III admitted mean of 377.79](./data/README_EXAM_SOURCES.md#official-2026-university-of-tokyo-cutoffs-550-point-composite-scale) on the 550-point scale. `Ternary-Bonsai-2.5-27B` scored 387.58 at 5.58 GiB and `Qwen3.5-9B` scored 377.95 at 5.29 GiB.

We ran inference on an **RTX 5090** on December 12, 2026. The 25 mobile configurations range from 0.40 to 5.58 GiB. The PC reference is 25.91 GiB. Phone RAM and throughput are estimates. The scores rescale a text-only subset, so they cannot establish admission outcomes. Exam passages and raw answers are excluded.

> 📖 **Technical report on grading consistency, subject results and limitations**: [`./REPORT_EN.md`](./REPORT_EN.md)

![26-Model Composite Leaderboard (English)](./assets/leaderboard_26models_en.png)

---

## Five Key Takeaways

1. **Smartphone-Footprint Models Cross the UTokyo Science III Admitted Mean**: `Ternary-Bonsai-2.5-27B` (`PTQ1_0` 1.76 bpw ternary, 5.58 GiB, ~7.52 GB est. RAM) scored **387.58 / 550**, ranking #1 among all 25 mobile configurations and outscoring the 25.91 GiB `Q8_0` PC anchor in UTokyo English (**103 / 120**) and Classical Chinese / Kanbun (**20 / 20**). `Qwen3.5-9B` (`Q4_K_M`, 5.29 GiB, ~7.03 GB est. RAM) scored **377.95 / 550**, ranking #1 mobile on the Common Test (**90.9%**) and UTokyo Science (**78 / 120**).
2. **Sub-1 GiB Ternary Outscores 4-bit 8B**: `Ternary-Bonsai-2-4B` (`0.88 GiB`, ~1.72 GB est. RAM) scored **261.03 / 550** (80.0% Common Test; 100% Physics & Chemistry), outscoring `Qwen3-8B` (`4.87 GiB`, 256.01) despite a 5.5× smaller footprint. At the 8GB-phone tier, `Ternary-Bonsai-2-9B` (`1.86 GiB`) scored **291.76 / 550** (+100 pts over 3B `Q4_K_M` peers `SmolLM3-3B` 189.91 and `Ministral-3-3B` 185.59).
3. **1.76-bit Ternary vs. 1.125-bit Binary (+119.77 pts Gap) & Floor at 4B**: Within the same 27B parameter class, `Ternary-Bonsai-2.5-27B` (`PTQ1_0` 1.76 bpw, 387.58) outperformed 1-bit `Bonsai-27B` (`Q1_0` 1.125 bpw, 267.81) by **+119.77 pts**, establishing 1.76-bit ternary as the practical threshold for accurate Japanese kanji and multi-step essays. Conversely, `Ternary-Bonsai-2-2B` (`0.40 GiB`) scored 116.84 (1 / 80 Kokugo, 0% Math IA), marking 4B+ as the viable floor for ternary compression.
4. **Japanese 8B Strengths & Shared Classical Japanese (`Kobun`) Bottleneck**: `Qwen3-Swallow-8B-RL-v0.2` (281.73) improved +25.72 pts over baseline `Qwen3-8B` (100% Math IA, 19/20 Kanbun), while from-scratch `LLM-jp-4.1-8B-Thinking` (265.14) achieved **#1 overall (22 / 25)** on the strict 70–80 Japanese-character English summary (`T-ENG-1A`) and #1 among thinking mobile models in Classical Japanese (`4 / 20`). Across all 25 mobile models, 22 scored only 0–2 / 20 on Classical Japanese (*Sagoromo Monogatari*).
5. **Mandatory Mobile Guardrails (`--reasoning-budget`, `min_p=0`, `repeat_penalty=1.10`)**:
   - **Reasoning Budget**: Unbounded thinking models without `--reasoning-budget` (Ollama `Qwen3-8B` hitting token caps on 8/17 Stage 2 items, `DeepSeek-R1-8B` on 26/52 Part A & 10/17 Part B, and `Phi-4-mini-reasoning` bypassing budget under the `phi3` template on 39/69 items) exhaust context inside `<think>` loops before emitting final answers.
   - **Bonsai Samplers**: Always set `min_p=0, top_k=20`; use `Q2_0` on stock `llama.cpp >= b11556` (due to blockwise Hadamard rotation) or `PTQ1_0` / `PQ2_0` on `PrismML-Eng/llama.cpp` / `mlx-swift`.

![Mobile Size vs Score Pareto Frontier (English)](./assets/pareto_size_vs_score_en.png)

---

## Full 26-Model Scoreboard (550-Point UTokyo Science III Scale)

> **Definitions**: Estimated mobile RAM (GB) $= \text{GGUF Size (GiB)} \times 1.15 + \text{4K KV Cache} + 0.45\text{ GB}$. Cross-wave blind grading across 3 hidden Wave 1 anchors (51 pairs) achieved **Pearson $r = 0.9905$** and **$\text{MAE} = 0.86$ pts/question**. See [`./data/scoreboard_26models.csv`](./data/scoreboard_26models.csv) and [`./REPORT_EN.md`](./REPORT_EN.md) for eight Common Test subject percentages and individual scores on 17 second-stage problems.

| Rank | Wave | Tier | Model (Quant / Mode) | GGUF Size | Est. RAM | Common Test (/110) | Math (/120) | Eng (/120) | Kokugo (/80) | Science (/120) | Stage 2 (/440) | **Total (/550)** | 5090 measured / iP17Pro est. (tok/s) |
|---:|:---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | W1 | D0 | `Inkling-2-Mini-pi-adapted` (Q8_0, PC Anchor) | 25.91 GiB | 32.05 GB | 93.7% (103.09) | 91 | 95 | 62 | 81 | 329 | **432.09** | 57.6 / — |
| **1** | W2 | S3 | **`Ternary-Bonsai-2.5-27B`** (PTQ1_0 1.76b) | 5.58 GiB | 7.52 GB | 89.6% (98.58) | 72 | **103** | 41 | 73 | **289** | **387.58** | 107.0 / 19.7 |
| **2** | W2 | S3 | **`Qwen3.5-9B`** (Q4_K_M, /think) | 5.29 GiB | 7.03 GB | **90.9% (99.95)** | 65 | 93 | 42 | **78** | 278 | **377.95** | 118.0 / 20.8 |
| **3** | W1 | S2 | **`Qwen3.5-4B`** (Q4_K_M, /think) | 2.55 GiB | 3.79 GB | 89.8% (98.79) | 39 | 89 | 21 | 50 | 199 | **297.79** | 158.2 / 43.2 |
| **4** | W1 | S3 | `Gemma-4-E4B-IT` (Q4_K_M, /think) | 4.64 GiB | 6.33 GB | 81.9% (90.14) | 45 | 95 | 42 | 23 | 205 | **295.14** | 121.5 / 23.8 |
| **5** | W2 | S2 | **`Ternary-Bonsai-2-9B`** (PTQ1_0 1.78b) | 1.86 GiB | 2.94 GB | 78.9% (86.76) | 43 | 84 | 27 | 51 | 205 | **291.76** | 171.2 / 59.2 |
| **6** | W2 | S3 | `Qwen3-Swallow-8B-RL-v0.2` (Q4_K_M) | 4.68 GiB | 6.38 GB | 83.4% (91.73) | 22 | 90 | 39 | 39 | 190 | **281.73** | 129.3 / 23.5 |
| **7** | W2 | S3 | `Bonsai-27B` (Q1_0 1-bit 1.125b) | 3.54 GiB | 5.17 GB | 77.1% (84.81) | 41 | 75 | 22 | 45 | 183 | **267.81** | 123.3 / 31.1 |
| **8** | W2 | S3 | `LLM-jp-4.1-8B-Thinking` (Q4_K_M) | 5.12 GiB | 6.89 GB | 68.3% (75.14) | 25 | 95 | 34 | 36 | 190 | **265.14** | 129.3 / 21.5 |
| **9** | W2 | S1 | **`Ternary-Bonsai-2-4B`** (PTQ1_0 1.81b) | 0.88 GiB | 1.72 GB | 80.0% (88.03) | 34 | 78 | 18 | 43 | 173 | **261.03** | 216.5 / 124.6 |
| **10** | W1 | S3 | `Qwen3-8B` (Ollama Q4_K_M, /think) | 4.87 GiB | 6.60 GB | 81.8% (90.01) | 11 | 82 | 32 | 41 | 166 | **256.01** | 186.2 / 22.6 |
| **11** | W2 | S2 | `Gemma-4-E2B-IT` (Q4_K_M, /think) | 2.89 GiB | 4.13 GB | 68.2% (74.97) | 21 | 88 | 38 | 8 | 155 | **229.97** | 164.4 / 38.1 |
| **12** | W1 | S2 | `Qwen3-4B` (Q4_K_M, /think) | 2.33 GiB | 3.52 GB | 67.4% (74.12) | 21 | 70 | 20 | 34 | 145 | **219.12** | 166.8 / 47.4 |
| **13** | W2 | S2 | `SmolLM3-3B` (Q4_K_M, /think) | 1.78 GiB | 2.85 GB | 62.6% (68.91) | 11 | 75 | 19 | 16 | 121 | **189.91** | 207.7 / 61.8 |
| **14** | W2 | S2 | `Ministral-3-3B-Reasoning-2512` (Q4_K_M) | 2.00 GiB | 3.10 GB | 64.2% (70.59) | 22 | 72 | 13 | 8 | 115 | **185.59** | 182.6 / 55.1 |
| **15** | W1 | S1 | `Qwen3-1.7B` (Q4_K_M, /think) | 1.03 GiB | 1.89 GB | 64.3% (70.69) | 24 | 53 | 15 | 8 | 100 | **170.69** | 253.9 / 106.8 |
| **16** | W1 | S2 | `Qwen3-4B` (Q4_K_M, /no_think) | 2.33 GiB | 3.52 GB | 53.1% (58.47) | 10 | 68 | 25 | 9 | 112 | **170.47** | 178.7 / 47.4 |
| **17** | W2 | S3 | `LFM2.5-8B-A1B` (Q4_K_M, MoE 1.5B act.) | 4.80 GiB | 6.22 GB | 53.4% (58.71) | 6 | 79 | 18 | 3 | 106 | **164.71** | 199.7 / 22.9 |
| **18** | W1 | S3 | `DeepSeek-R1-8B` (Ollama Q4_K_M) | 4.87 GiB | 6.60 GB | 59.3% (65.24) | 3 | 58 | 23 | 2 | 86 | **151.24** | 178.9 / 22.6 |
| **19** | W2 | S1 | `Qwen3.5-2B` (Q4_K_M, /think) | 1.19 GiB | 2.02 GB | 55.7% (61.25) | 4 | 50 | 13 | 20 | 87 | **148.25** | 231.3 / 92.3 |
| **20** | W1 | S2 | `Sarashina2.2-3B-Instruct` (Q4_K_M, JA Spec.) | 1.92 GiB | 3.01 GB | 43.3% (47.60) | 2 | 53 | 38 | 6 | 99 | **146.60** | 5.6 / 57.2 |
| **21** | W1 | S2 | `Gemma-3-4B-IT` (Q4_K_M) | 2.32 GiB | 3.57 GB | 34.2% (37.67) | 3 | 59 | 25 | 4 | 91 | **128.67** | 153.0 / 47.5 |
| **22** | W2 | S1 | `Ternary-Bonsai-2-2B` (PTQ1_0 1.83b) | 0.40 GiB | 1.06 GB | 54.4% (59.84) | 4 | 41 | 1 | 11 | 57 | **116.84** | 355.6 / 220.3 |
| **23** | W1 | S3 | `Llama-3.1-8B-Instruct` (Ollama Q4_K_M) | 4.58 GiB | 6.27 GB | 36.0% (39.57) | 0 | 63 | 8 | 4 | 75 | **114.57** | 203.8 / 24.0 |
| **24** | W1 | S2 | `Phi-4-mini-instruct` (Q4_K_M) | 2.32 GiB | 3.47 GB | 35.7% (39.25) | 0 | 43 | 14 | 6 | 63 | **102.25** | 192.8 / 47.5 |
| **25** | W2 | S2 | `Phi-4-mini-reasoning` (Q4_K_M) | 2.32 GiB | 3.47 GB | 36.9% (40.55) | 7 | 17 | 10 | 0 | 34 | **74.55** | 166.6 / 47.5 |

![Subject-Level Capability Matrix (English)](./assets/subject_comparison_en.png)

---

## Practical Smartphone Deployment Settings (`PocketPal AI` / `llama.cpp` / `PrismML`)

- **Standard 4-bit (`PocketPal AI`, etc.)**: Use `Qwen3.5-9B-Q4_K_M.gguf` (12GB+ RAM) or `Qwen3.5-4B-Q4_K_M.gguf` (8GB RAM). Configure `n_ctx=4096–8192`, max `n_gpu_layers`, `temperature=0.6, top_p=0.95`, **`repeat_penalty=1.10`** (prevents repetition loops on long essays), and a reasoning cap (`--reasoning-budget 3072` equivalent).
- **PrismML `Bonsai` Family**: On Apple Silicon / iOS, use `mlx-2bit` via `PrismML-Eng/mlx-swift` or `PTQ1_0` / `PQ2_0` via `PrismML-Eng/llama.cpp`. In stock `llama.cpp` apps (**build `b11556` or newer required**), load the **`Q2_0`** variant and explicitly configure **`min_p=0, top_k=20`** (the default `min_p=0.05` degrades output).

---

## Repository Contents

- [`./README.md`](./README.md) / [`./README_EN.md`](./README_EN.md) / [`./README_ZH.md`](./README_ZH.md) / [`./README_KO.md`](./README_KO.md) — 4-language project overviews and 26-model scoreboards
- [`./REPORT_JA.md`](./REPORT_JA.md) / [`./REPORT_EN.md`](./REPORT_EN.md) / [`./REPORT_ZH.md`](./REPORT_ZH.md) / [`./REPORT_KO.md`](./REPORT_KO.md) — Complete 4-language technical reports
- [`./assets/`](./assets/) — Twelve 300-DPI 16:9 PNG charts across 4 languages (`leaderboard_26models_{ja,en,zh,ko}.png`, `pareto_size_vs_score_{ja,en,zh,ko}.png`, `subject_comparison_{ja,en,zh,ko}.png`) plus the GitHub Social Preview banner [`social_preview_1280x640.png`](./assets/social_preview_1280x640.png)
- [`./data/master_26models_summary.json`](./data/master_26models_summary.json) — Sanitized full 26-model JSON with per-question scores, HF repo IDs, CLI flags, RAM/speed formulas, and calibration stats
- [`./data/scoreboard_26models.csv`](./data/scoreboard_26models.csv) — Flat CSV table across all 26 models and 17 UTokyo Part B questions
- [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md) — Official public DNC & UTokyo URLs and exam weighting methodology
- [`./scripts/generate_charts.py`](./scripts/generate_charts.py) — Reproducible chart generator outputting all 12 localized charts from `./data/master_26models_summary.json`
- [`./scripts/model_configs.json`](./scripts/model_configs.json) & [`./scripts/run_eval_harness.py`](./scripts/run_eval_harness.py) — Portable evaluation harness template (prompts, parsers, length counters, blind grading prompt builder)
- [`./upstream-notes/`](./upstream-notes/) — Reproducible upstream bug/perf notes for `ggml-org/llama.cpp` (`Phi-4-mini-reasoning` budget bypass, `Sarashina2.2-3B` CUDA throughput regression) and `PrismML-Eng/Bonsai-demo`

### Check the published results with Python 3.10+

Verify all 26 totals and preview the [fast runner](./scripts/run_eval_harness_v2_fast.py) without downloading models or exam materials.

```bash
python -m unittest discover -v
python scripts/run_eval_harness_v2_fast.py --dry-run-plan
```

Both runners [require local inputs](./data/README_EXAM_SOURCES.md#running-the-harness) and save responses. Part A scoring and composite totals are separate steps. Only the fast runner’s `--grade-part-b` option sends questions, rubrics and anonymized answers to the Claude CLI.

### Regenerate the 12 charts in four languages

```bash
python -m pip install matplotlib numpy
python scripts/generate_charts.py
```

## Frequently Asked Questions (FAQ)

### Q1. Which offline smartphone LLM scored highest overall?
`Ternary-Bonsai-2.5-27B` (`PTQ1_0` 1.76-bit ternary, 5.58 GiB, ~7.52 GB est. RAM) ranked #1 mobile at **387.58 / 550** (+9.79 pts above the 2026 UTokyo Medicine admitted mean of 377.79). For stock `llama.cpp` apps such as PocketPal AI without custom builds, `Qwen3.5-9B` (`Q4_K_M`, 5.29 GiB) ranked #2 mobile at **377.95 / 550**.

### Q2. What are the best models for 8 GB or 4–6 GB smartphones?
For 8 GB phones (e.g., iPhone 15 Pro / 16), `Qwen3.5-4B` (`Q4_K_M`, 2.55 GiB) led at **297.79 / 550** (89.8% Common Test), closely followed by `Ternary-Bonsai-2-9B` (1.86 GiB, **291.76 / 550**). For 4–6 GB phones, `Ternary-Bonsai-2-4B` (0.88 GiB, **261.03 / 550**) outperformed 5.5× larger Ollama `Qwen3-8B` (4.87 GiB, 256.01).

### Q3. How do I prevent garbled output, repetition loops, or runaway thinking on mobile?
For Bonsai models, always set **`min_p=0, top_k=20`** (the default `min_p=0.05` collapses ternary sampling) and use `Q2_0` on stock `llama.cpp >= b11556` (or `PTQ1_0` / `PQ2_0` on PrismML's fork / `mlx-swift`). For `Qwen3.5` long-context Japanese, set **`repeat_penalty=1.10`**. To stop runaway `<think>` battery drain, enforce **`--reasoning-budget 3072`** or a mobile `max_tokens` cap of `2048–4096`.

### Q4. How were Wave 1 and Wave 2 scores calibrated without leaking exam copyrights?
Three hidden Wave 1 anchor models were shuffled anonymously into Wave 2 blind grading across all 17 Stage 2 problems (51 pairs), achieving **Pearson $r = 0.9905$** and **$\text{MAE} = 0.86$ pts/question**. Zero copyrighted 2026 exam passages or official booklets are redistributed.

---

### Copyright Notice

Code, charts, and aggregated numerical benchmark tables are released under the [MIT License](./LICENSE). No original copyrighted examination passages, diagrams, or official booklets from the 2026 Common Test (DNC) or 2026 University of Tokyo Entrance Examinations are redistributed here; obtain them directly from the official public URLs documented in [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md).
