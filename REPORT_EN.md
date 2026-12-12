> 🌐 **Language / 言語 / 语言 / 언어**: [日本語](./README.md) | [English](./README_EN.md) | [简体中文](./README_ZH.md) | [한국어](./README_KO.md)
> 📄 **Full Technical Report**: [日本語レポート](./REPORT_JA.md) | [English Report](./REPORT_EN.md) | [中文完整报告](./REPORT_ZH.md) | [한국어 전체 보고서](./REPORT_KO.md)

# 1.76-bit 27B and 4-bit 9B Local LLMs Exceed the 2026 UTokyo Science III Admitted Mean Within a Smartphone Memory Footprint: A 26-Model Benchmark

- **Benchmark Date**: December 12, 2026
- **Evaluated Scope**: 26 local LLM configurations (25 smartphone-deployable models from 0.40 to 5.58 GiB plus 1 desktop PC reference anchor at 25.91 GiB `Q8_0`)
- **Exam Suite**: Real 2026 (Reiwa 8) Japanese National Center Common Test (8 subjects, 52 items -> /1,000 -> /110) and 2026 University of Tokyo Science III (東大理三) First-Stage / Second-Stage Entrance Exam (5 subjects, 17 full items -> /440), totaling a **550-point composite scale**
- **Copyright Notice**: No original exam passages or raw response logs are distributed in this repository; see [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md) for official public sources

---

## Executive Summary

**Two offline, smartphone-sized local LLMs (`Ternary-Bonsai-2.5-27B` at 5.58 GiB and `Qwen3.5-9B` at 5.29 GiB) surpassed both the official 2026 University of Tokyo Science III (Todai Risan) passing minimum (346.09 / 550) and the admitted student mean (377.79 / 550).**

To evaluate how far off-grid on-device models can go on Japan's most selective university entrance benchmark without cloud assistance, we evaluated 26 models across two waves (12 models in Wave 1 and 14 models in Wave 2) against a frozen 69-question exam suite and dual-frontier audited rubrics. Using anonymized cross-candidate blind grading anchored by 3 hidden Wave 1 models across all 17 essay/proof problems (51 anchor pairs: **Pearson $r = 0.9905$**, **$\text{MAE} = 0.86$ pts/question**), all 26 configurations are placed on a single calibrated 550-point scale:

- **Mobile #1 (`Ternary-Bonsai-2.5-27B`, `PTQ1_0` 1.76 bpw, 5.58 GiB, ~7.52 GB est. RAM)**: **387.58 / 550** (Common Test 89.6% [98.58 / 110], Stage 2 **289 / 440**), beating the Todai Risan admitted mean by **+9.79 pts** and outscoring the 25.91 GiB `Q8_0` PC anchor in UTokyo English (**103 / 120** vs. 95 / 120) and Classical Chinese / Kanbun (**20 / 20**).
- **Mobile #2 (`Qwen3.5-9B`, `Q4_K_M`, 5.29 GiB, ~7.03 GB est. RAM)**: **377.95 / 550** (Common Test **90.9%** [99.95 / 110, #1 mobile], Stage 2 **278 / 440**), achieving the highest mobile score in UTokyo Science (**78 / 120**: Physics 41/60, Chemistry 37/60) and clearing the admitted mean (+0.16 pts).
- **Sub-1 GiB Inversion (`Ternary-Bonsai-2-4B`, `PTQ1_0` 1.81 bpw, 0.88 GiB, ~1.72 GB est. RAM)**: **261.03 / 550** (Common Test **80.0%**; 100% in Physics & Chemistry), outscoring `Qwen3-8B` (`4.87 GiB`, 256.01) despite a 5.5× smaller GGUF footprint.

---

## 1. Methodology and Calibration Integrity

### 1.1 2026 Exam Suite Design (69 Real Items, 550-Point Scale)

All questions were digitized and visually verified from the official 2026 (Reiwa 8) public exam PDFs and answer keys ([`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md)) to avoid custom-font glyph drops or vertical-text underline misalignment.

1. **Part A — 2026 DNC Common Test (52 Text-Complete Items -> 1,000 Raw -> 110 Compressed)**:
   - Only questions fully self-contained in text, LaTeX math, and Markdown tables (without audio tracks or diagrams) were included: English Reading (8 items, 200 raw weight), Mathematics I,A (6 items, 100), Mathematics II,B,C (6 items, 100), Japanese / Kokugo (8 items: 2 kanji, 1 modern prose, 2 classical Kobun, 3 Kanbun, 200), Physics (6 items, 100), Chemistry (6 items, 100), Public & Ethics (6 items, 100), and Information I (6 items, 100).
   - Subject accuracies scale linearly to 1,000 raw points and compress via the official University of Tokyo Stage 1 factor (`score_1000 * 110 / 1000`).
2. **Part B — 2026 UTokyo Second-Stage Exam (17 Full Problems -> 440 Points)**:
   - **Science Mathematics (`todai_math`, 120 pts)**: Complete 6-problem paper (`T-MATH-1`..`T-MATH-6`, 20 pts each).
   - **English (`todai_english`, 120 pts)**: Written sections `T-ENG-1A` (70–80 Japanese char summary, 25 pts), `T-ENG-2A` (60–80 word essay, 30 pts), `T-ENG-2B` (Japanese-to-English translation, 25 pts), and `T-ENG-4B` (English-to-Japanese translation, 40 pts), omitting audio listening.
   - **Japanese / Kokugo (`todai_kokugo`, 80 pts)**: Complete 3-problem paper (`T-KOK-1` modern prose 40 pts, `T-KOK-2` classical Kobun 20 pts, `T-KOK-3` Kanbun 20 pts).
   - **Physics & Chemistry (`todai_physics` 60 pts + `todai_chemistry` 60 pts = 120 pts)**: Two text/equation self-contained problems per subject (`T-PHY-1/2`, `T-CHM-1/2`, 30 pts each).

Official 2026 UTokyo benchmarks on this 550-point scale: **Science III Top Score = 453.60**, **Science III Admitted Mean = 377.79**, **Science III Passing Min = 346.09**, **Science II Passing Min = 305.00**, **Science I Passing Min = 303.39**.

### 1.2 Dual-Frontier Rubric Audit and Deterministic / Blind Grading

- **Part A Deterministic Grading**: The regex/NFKC parser `extract_part_a_answer` ([`./scripts/run_eval_harness.py`](./scripts/run_eval_harness.py)) normalizes full-width characters, circled numerals (`①`–`⑨`), LaTeX `\frac`/`\boxed`, and extracts exact choices, integers, 4-digit hex values, and ordered numeric tuples—zero LLM judge variance.
- **Part B Dual-Frontier Rubric Construction**: Draft checkpoint rubrics were authored against official UTokyo solutions and prep-school answer keys (with Python numerical verification of all math/physics/chemistry values), then independently audited via `claude -p --model opus`. Four textual defects discovered by Opus (a friction-direction typo in `T-PHY-1`, OCR noise and char-count excess in `T-KOK-1`, and boundary overlaps in `T-ENG-1A/2A`) were fixed and frozen before model evaluation.
- **Mechanical Length Metadata & Blind Shuffled Grading**: For length-constrained items (`T-ENG-1A`, `T-ENG-2A`, `T-KOK-1`), `compute_length_meta` injects exact character and word counts alongside each anonymized answer (`CAND_01..CAND_N`) after stripping all `<think>`/`[THINK]` reasoning traces. Candidates are randomly permuted per question and graded simultaneously by `claude -p --model sonnet --no-session-persistence`.

### 1.3 Cross-Wave Anchor Calibration & Inter-Judge Agreement

To guarantee Wave 1 (12 models) and Wave 2 (14 models) share an identical grading scale, Wave 2 mixed 3 hidden Wave 1 anchors (`Inkling-2-Mini-Q8`, `Qwen3.5-4B /think`, `Qwen3-4B /no_think`) into every 17-candidate blind prompt:

| Anchor Model | Wave 1 Published (/440) | Wave 2 Blind Re-grade (/440) | Total Diff (W2 − W1) | Per-Question MAE |
|---|---:|---:|---:|---:|
| `Inkling-2-Mini-Q8` (PC Anchor) | 329.0 | 327.0 | −2.0 | 0.94 pts |
| `Qwen3.5-4B /think` (Mobile Anchor) | 199.0 | 203.0 | +4.0 | 0.71 pts |
| `Qwen3-4B /no_think` (Non-Thinking Anchor) | 112.0 | 116.0 | +4.0 | 0.94 pts |
| **All 51 Pairs (3 Anchors × 17 Items)** | — | — | **Mean shift +0.12 pts/q** | **0.86 pts ($r = 0.9905$)** |

Only 2 of 17 items showed a mean anchor shift exceeding $\pm 2.0$ pts: `T-ENG-4B` (+3.00 pts) and `T-KOK-1` (+2.33 pts), while all 4 Physics/Chemistry items recorded **0.00 pt** shift. Even under a conservative sensitivity adjustment subtracting the full +5.33 pts from every Wave 2 model, `Ternary-Bonsai-2.5-27B` (**382.25**) and `Qwen3.5-9B` (**372.62**) still exceed the 346.09 Risan passing minimum with zero rank reversals. Independent `claude -p --model opus` inter-judge audits on `T-MATH-1` and `T-ENG-1A` yielded **$r = 0.9665, \text{MAE} = 1.04$ pts** (Wave 1, 24 pairs) and **$r = 0.8809, \text{MAE} = 1.71$ pts** (Wave 2, 34 pairs, where divergence stemmed primarily from Opus assigning 0 vs. Sonnet assigning 11 on a scratch-count-only formatting violation in `T-ENG-1A`).

### 1.4 Inference Runtime, RAM, and Speed Estimation

All models ran sequentially on a single NVIDIA GeForce RTX 5090 (32,607 MiB VRAM) with full GPU layer offload (`-ngl 99`):
- **PrismML Bonsai (5 Wave 2 models)**: `PrismML-Eng/llama.cpp` release `prism-b12368-cefef7c` (CUDA), `--min-p 0 --top-k 20 --reasoning on --reasoning-budget 3584`.
- **Standard GGUFs (18 models)**: `ggml-org/llama.cpp` build `b12774` (CUDA), `--reasoning on --reasoning-budget 3072` for thinking models (`2560` for `Qwen3-1.7B`; `3584` for PC anchor), plus documented card settings (`Ministral-3` `[THINK]` system prefix; `SmolLM3` `--jinja` + `<think>` structure suffix; `LFM2.5` `--top-k 80 --repeat-penalty 1.05`; `Qwen3-Swallow` `--min-p 0 --top-k 20`).
- **Ollama Legacy Baseline (3 Wave 1 models)**: `Qwen3-8B`, `DeepSeek-R1-8B`, and `Llama-3.1-8B` via Ollama API (`num_ctx=12288`, no `--reasoning-budget`).
- **Max Token Caps**: `4,608` (Part A) / `6,144` (Part B) for thinking runs; `1,024` / `2,048` for non-thinking runs; 1 fallback conclusion-only retry if reasoning exhausted tokens with empty content.
- **Portable Hardware Formulas**:
  - `est_mobile_ram_gb = file_size_gib * 1.15 + kv_4k_gb + 0.45`
  - `est_iphone_tok_s = round((bw_gb_s * 0.72) / max(file_size_gib, 0.5), 1)` assuming 72% Metal bandwidth utilization (`100 GB/s` iPhone 16; `153 GB/s` iPhone 17 Pro).

---

## 2. Full 26-Model Benchmark Results

![26-Model Composite Leaderboard (English)](./assets/leaderboard_26models_en.png)
*Figure 1: Composite 2026 UTokyo Science III scores (/550) and GGUF sizes across all 26 evaluated configurations, color-coded by device RAM tier with Bonsai models highlighted in gold.*

### 2.1 Master 26-Model Scoreboard

| Rank | Wave | Tier | Model (Quant / Mode) | Params | Size (GiB) | Est. RAM | Kyotsu (% / 110) | Math (/120) | Eng (/120) | Kokugo (/80) | Phy (/60) | Chem (/60) | Stage 2 (/440) | **Total (/550)** | vs. Risan Min | 5090 / iP16 / iP17P (tok/s) |
|---:|:---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | W1 | D0 | `Inkling-2-Mini-pi-adapted` (Q8_0, PC) | 26.0B | 25.91 | 32.05 GB | 93.7% (103.09) | 91 | 95 | 62 | 36 | 45 | 329 | **432.09** | +86.00 | 57.6 / — / — |
| **1** | W2 | S3 | **`Ternary-Bonsai-2.5-27B`** (PTQ1_0 1.76b) | 27.4B | 5.58 | 7.52 GB | 89.6% (98.58) | 72 | **103** | 41 | 37 | 36 | **289** | **387.58** | **+41.49** | 107.0 / 12.9 / 19.7 |
| **2** | W2 | S3 | **`Qwen3.5-9B`** (Q4_K_M, /think) | 9.0B | 5.29 | 7.03 GB | **90.9% (99.95)** | 65 | 93 | 42 | **41** | **37** | 278 | **377.95** | **+31.86** | 118.0 / 13.6 / 20.8 |
| **3** | W1 | S2 | **`Qwen3.5-4B`** (Q4_K_M, /think) | 4.0B | 2.55 | 3.79 GB | 89.8% (98.79) | 39 | 89 | 21 | 20 | 30 | 199 | **297.79** | −48.30 | 158.2 / 28.2 / 43.2 |
| **4** | W1 | S3 | `Gemma-4-E4B-IT` (Q4_K_M, /think) | 8.0B | 4.64 | 6.33 GB | 81.9% (90.14) | 45 | 95 | 42 | 9 | 14 | 205 | **295.14** | −50.95 | 121.5 / 15.5 / 23.8 |
| **5** | W2 | S2 | **`Ternary-Bonsai-2-9B`** (PTQ1_0 1.78b) | 9.0B | 1.86 | 2.94 GB | 78.9% (86.76) | 43 | 84 | 27 | 30 | 21 | 205 | **291.76** | −54.33 | 171.2 / 38.7 / 59.2 |
| **6** | W2 | S3 | `Qwen3-Swallow-8B-RL-v0.2` (Q4_K_M) | 8.2B | 4.68 | 6.38 GB | 83.4% (91.73) | 22 | 90 | 39 | 14 | 25 | 190 | **281.73** | −64.36 | 129.3 / 15.4 / 23.5 |
| **7** | W2 | S3 | `Bonsai-27B` (Q1_0 1-bit 1.125b) | 27.3B | 3.54 | 5.17 GB | 77.1% (84.81) | 41 | 75 | 22 | 20 | 25 | 183 | **267.81** | −78.28 | 123.3 / 20.3 / 31.1 |
| **8** | W2 | S3 | `LLM-jp-4.1-8B-Thinking` (Q4_K_M) | 8.6B | 5.12 | 6.89 GB | 68.3% (75.14) | 25 | 95 | 34 | 7 | 29 | 190 | **265.14** | −80.95 | 129.3 / 14.1 / 21.5 |
| **9** | W2 | S1 | **`Ternary-Bonsai-2-4B`** (PTQ1_0 1.81b) | 4.2B | 0.88 | 1.72 GB | 80.0% (88.03) | 34 | 78 | 18 | 20 | 23 | 173 | **261.03** | −85.06 | 216.5 / 81.4 / 124.6 |
| **10** | W1 | S3 | `Qwen3-8B` (Ollama Q4_K_M, /think) | 8.2B | 4.87 | 6.60 GB | 81.8% (90.01) | 11 | 82 | 32 | 12 | 29 | 166 | **256.01** | −90.08 | 186.2 / 14.8 / 22.6 |
| **11** | W2 | S2 | `Gemma-4-E2B-IT` (Q4_K_M, /think) | 5.1B | 2.89 | 4.13 GB | 68.2% (74.97) | 21 | 88 | 38 | 5 | 3 | 155 | **229.97** | −116.12 | 164.4 / 24.9 / 38.1 |
| **12** | W1 | S2 | `Qwen3-4B` (Q4_K_M, /think) | 4.0B | 2.33 | 3.52 GB | 67.4% (74.12) | 21 | 70 | 20 | 15 | 19 | 145 | **219.12** | −126.97 | 166.8 / 31.0 / 47.4 |
| **13** | W2 | S2 | `SmolLM3-3B` (Q4_K_M, /think) | 3.0B | 1.78 | 2.85 GB | 62.6% (68.91) | 11 | 75 | 19 | 3 | 13 | 121 | **189.91** | −156.18 | 207.7 / 40.4 / 61.8 |
| **14** | W2 | S2 | `Ministral-3-3B-Reasoning-2512` | 3.4B | 2.00 | 3.10 GB | 64.2% (70.59) | 22 | 72 | 13 | 4 | 4 | 115 | **185.59** | −160.50 | 182.6 / 36.0 / 55.1 |
| **15** | W1 | S1 | `Qwen3-1.7B` (Q4_K_M, /think) | 1.7B | 1.03 | 1.89 GB | 64.3% (70.69) | 24 | 53 | 15 | 6 | 2 | 100 | **170.69** | −175.40 | 253.9 / 69.8 / 106.8 |
| **16** | W1 | S2 | `Qwen3-4B` (Q4_K_M, /no_think) | 4.0B | 2.33 | 3.52 GB | 53.1% (58.47) | 10 | 68 | 25 | 3 | 6 | 112 | **170.47** | −175.62 | 178.7 / 31.0 / 47.4 |
| **17** | W2 | S3 | `LFM2.5-8B-A1B` (MoE 1.5B active) | 8.3B | 4.80 | 6.22 GB | 53.4% (58.71) | 6 | 79 | 18 | 1 | 2 | 106 | **164.71** | −181.38 | 199.7 / 15.0 / 22.9 |
| **18** | W1 | S3 | `DeepSeek-R1-8B` (Ollama Q4_K_M) | 8.0B | 4.87 | 6.60 GB | 59.3% (65.24) | 3 | 58 | 23 | 0 | 2 | 86 | **151.24** | −194.85 | 178.9 / 14.8 / 22.6 |
| **19** | W2 | S1 | `Qwen3.5-2B` (Q4_K_M, /think) | 2.0B | 1.19 | 2.02 GB | 55.7% (61.25) | 4 | 50 | 13 | 6 | 14 | 87 | **148.25** | −197.84 | 231.3 / 60.4 / 92.3 |
| **20** | W1 | S2 | `Sarashina2.2-3B-Instruct` (Japanese) | 3.0B | 1.92 | 3.01 GB | 43.3% (47.60) | 2 | 53 | 38 | 3 | 3 | 99 | **146.60** | −199.49 | 5.6 / 37.4 / 57.2 |
| **21** | W1 | S2 | `Gemma-3-4B-IT` (Q4_K_M) | 4.3B | 2.32 | 3.57 GB | 34.2% (37.67) | 3 | 59 | 25 | 3 | 1 | 91 | **128.67** | −217.42 | 153.0 / 31.0 / 47.5 |
| **22** | W2 | S1 | `Ternary-Bonsai-2-2B` (PTQ1_0 1.83b) | 2.2B | 0.40 | 1.06 GB | 54.4% (59.84) | 4 | 41 | 1 | 3 | 8 | 57 | **116.84** | −229.25 | 355.6 / 144.0 / 220.3 |
| **23** | W1 | S3 | `Llama-3.1-8B-Instruct` (Ollama) | 8.0B | 4.58 | 6.27 GB | 36.0% (39.57) | 0 | 63 | 8 | 0 | 4 | 75 | **114.57** | −231.52 | 203.8 / 15.7 / 24.0 |
| **24** | W1 | S2 | `Phi-4-mini-instruct` (Q4_K_M) | 3.8B | 2.32 | 3.47 GB | 35.7% (39.25) | 0 | 43 | 14 | 4 | 2 | 63 | **102.25** | −243.84 | 192.8 / 31.0 / 47.5 |
| **25** | W2 | S2 | `Phi-4-mini-reasoning` (Q4_K_M) | 3.8B | 2.32 | 3.47 GB | 36.9% (40.55) | 7 | 17 | 10 | 0 | 0 | 34 | **74.55** | −271.54 | 166.6 / 31.0 / 47.5 |

### 2.2 Part A (2026 Common Test) Subject Breakdown (%)

| Rank | Model | Eng R (200) | Math IA (100) | Math IIBC (100) | Kokugo (200) | Physics (100) | Chemistry (100) | Ethics (100) | Info I (100) | **Total (/1,000)** | Correct |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | `Inkling-2-Mini-pi-adapted` (D0) | 100.0 | 100.0 | 100.0 | 76.9 | 100.0 | 100.0 | 83.3 | 100.0 | **93.7%** (937.2) | 48/52 |
| 1 | `Ternary-Bonsai-2.5-27B` | 100.0 | 100.0 | 100.0 | 56.4 | 100.0 | 100.0 | 83.3 | 100.0 | **89.6%** (896.1) | 47/52 |
| 2 | `Qwen3.5-9B` | 100.0 | 100.0 | 100.0 | 76.9 | 100.0 | 100.0 | 83.3 | 71.4 | **90.9%** (908.6) | 47/52 |
| 3 | `Qwen3.5-4B` | 100.0 | 89.5 | 100.0 | 76.9 | 100.0 | 100.0 | 83.3 | 71.4 | **89.8%** (898.1) | 46/52 |
| 4 | `Gemma-4-E4B-IT` | 100.0 | 100.0 | 100.0 | 35.9 | 100.0 | 100.0 | 83.3 | 64.3 | **81.9%** (819.4) | 44/52 |
| 5 | `Ternary-Bonsai-2-9B` | 100.0 | 73.7 | 100.0 | 38.5 | 100.0 | 100.0 | 66.7 | 71.4 | **78.9%** (788.7) | 43/52 |
| 6 | `Qwen3-Swallow-8B-RL-v0.2` | 86.4 | 100.0 | 100.0 | 61.5 | 100.0 | 100.0 | 66.7 | 71.4 | **83.4%** (833.9) | 45/52 |
| 7 | `Bonsai-27B` (1-bit Q1_0) | 100.0 | 63.2 | 100.0 | 38.5 | 100.0 | 81.0 | 50.0 | 100.0 | **77.1%** (771.0) | 41/52 |
| 8 | `LLM-jp-4.1-8B-Thinking` | 100.0 | 63.2 | 46.1 | 33.3 | 66.7 | 100.0 | 83.3 | 57.1 | **68.3%** (683.1) | 35/52 |
| 9 | `Ternary-Bonsai-2-4B` | 100.0 | 73.7 | 100.0 | 35.9 | 100.0 | 100.0 | 83.3 | 71.4 | **80.0%** (800.2) | 44/52 |
| 10 | `Qwen3-8B` | 100.0 | 63.2 | 100.0 | 69.2 | 100.0 | 100.0 | 66.7 | 50.0 | **81.8%** (818.3) | 43/52 |
| 11 | `Gemma-4-E2B-IT` | 100.0 | 31.6 | 100.0 | 33.3 | 50.0 | 100.0 | 83.3 | 50.0 | **68.2%** (681.6) | 35/52 |
| 12 | `Qwen3-4B (/think)` | 86.4 | 42.1 | 100.0 | 46.1 | 83.3 | 81.0 | 66.7 | 35.7 | **67.4%** (673.8) | 36/52 |
| 13 | `SmolLM3-3B` | 86.4 | 73.7 | 84.6 | 51.3 | 50.0 | 81.0 | 33.3 | 28.6 | **62.6%** (626.5) | 33/52 |
| 14 | `Ministral-3-3B-Reasoning` | 100.0 | 63.2 | 100.0 | 33.3 | 66.7 | 61.9 | 33.3 | 50.0 | **64.2%** (641.7) | 33/52 |
| 15 | `Qwen3-1.7B` | 100.0 | 42.1 | 76.9 | 82.0 | 50.0 | 47.6 | 33.3 | 28.6 | **64.3%** (642.6) | 32/52 |
| 16 | `Qwen3-4B (/no_think)` | 86.4 | 36.8 | 46.1 | 64.1 | 50.0 | 66.7 | 16.7 | 14.3 | **53.1%** (531.5) | 26/52 |
| 17 | `LFM2.5-8B-A1B` | 86.4 | 42.1 | 61.5 | 17.9 | 33.3 | 81.0 | 50.0 | 57.1 | **53.4%** (533.7) | 30/52 |
| 18 | `DeepSeek-R1-8B` | 100.0 | 31.6 | 61.5 | 33.3 | 66.7 | 47.6 | 83.3 | 35.7 | **59.3%** (593.1) | 31/52 |
| 19 | `Qwen3.5-2B` | 100.0 | 52.6 | 46.1 | 23.1 | 50.0 | 61.9 | 50.0 | 50.0 | **55.7%** (556.8) | 29/52 |
| 20 | `Sarashina2.2-3B-Instruct` | 77.3 | 0.0 | 0.0 | 64.1 | 33.3 | 52.4 | 50.0 | 14.3 | **43.3%** (432.8) | 20/52 |
| 21 | `Gemma-3-4B-IT` | 90.9 | 0.0 | 46.1 | 17.9 | 50.0 | 14.3 | 0.0 | 14.3 | **34.2%** (342.4) | 17/52 |
| 22 | `Ternary-Bonsai-2-2B` | 100.0 | 0.0 | 46.1 | 51.3 | 33.3 | 66.7 | 66.7 | 28.6 | **54.4%** (544.0) | 26/52 |
| 23 | `Llama-3.1-8B-Instruct` | 86.4 | 0.0 | 15.4 | 17.9 | 33.3 | 57.1 | 16.7 | 28.6 | **36.0%** (359.7) | 17/52 |
| 24 | `Phi-4-mini-instruct` | 100.0 | 0.0 | 15.4 | 23.1 | 16.7 | 47.6 | 16.7 | 14.3 | **35.7%** (356.8) | 17/52 |
| 25 | `Phi-4-mini-reasoning` | 59.1 | 31.6 | 100.0 | 15.4 | 16.7 | 38.1 | 33.3 | 0.0 | **36.9%** (368.6) | 19/52 |
| *Ref* | *2026 National Mean* | *62.8%* | *47.2%* | *54.5%* | *58.2%* | *45.6%* | *56.9%* | *64.2%* | *56.6%* | *~56.5%* | — |

### 2.3 Part B (2026 UTokyo Second-Stage Exam) Per-Problem Scores

| Rank | Model | M1 | M2 | M3 | M4 | M5 | M6 | E1A | E2A | E2B | E4B | K1 | K2 | K3 | P1 | P2 | C1 | C2 | **Total (/440)** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | `Inkling-2-Mini` (D0) | 17 | 20 | 20 | 3 | 11 | 20 | 14 | 24 | 25 | 32 | 34 | 9 | 19 | 17 | 19 | 30 | 15 | **329** |
| 1 | `Ternary-Bonsai-2.5-27B` | 7 | 20 | 15 | 7 | 5 | 18 | 15 | 27 | 23 | 38 | 19 | 2 | 20 | 17 | 20 | 24 | 12 | **289** |
| 2 | `Qwen3.5-9B` | 13 | 17 | 11 | 3 | 9 | 12 | 13 | 24 | 24 | 32 | 23 | 2 | 17 | 14 | 27 | 29 | 8 | **278** |
| 3 | `Qwen3.5-4B` | 7 | 9 | 9 | 1 | 6 | 7 | 13 | 28 | 23 | 25 | 4 | 0 | 17 | 3 | 17 | 24 | 6 | **199** |
| 4 | `Gemma-4-E4B-IT` | 6 | 19 | 4 | 6 | 5 | 5 | 11 | 25 | 25 | 34 | 26 | 2 | 14 | 5 | 4 | 10 | 4 | **205** |
| 5 | `Ternary-Bonsai-2-9B` | 4 | 12 | 10 | 8 | 6 | 3 | 11 | 23 | 22 | 28 | 16 | 1 | 10 | 14 | 16 | 17 | 4 | **205** |
| 6 | `Qwen3-Swallow-8B-RL` | 4 | 6 | 4 | 2 | 6 | 0 | 11 | 26 | 23 | 30 | 20 | 0 | 19 | 3 | 11 | 25 | 0 | **190** |
| 7 | `Bonsai-27B (1-bit)` | 7 | 8 | 8 | 3 | 10 | 5 | 8 | 26 | 16 | 25 | 18 | 0 | 4 | 16 | 4 | 23 | 2 | **183** |
| 8 | `LLM-jp-4.1-8B-Thinking` | 4 | 7 | 6 | 4 | 0 | 4 | 22 | 28 | 24 | 21 | 20 | 4 | 10 | 3 | 4 | 28 | 1 | **190** |
| 9 | `Ternary-Bonsai-2-4B` | 8 | 15 | 3 | 1 | 2 | 5 | 13 | 24 | 20 | 21 | 16 | 1 | 1 | 3 | 17 | 20 | 3 | **173** |
| 10 | `Qwen3-8B` | 0 | 8 | 1 | 2 | 0 | 0 | 12 | 24 | 22 | 24 | 16 | 1 | 15 | 6 | 6 | 25 | 4 | **166** |
| 11 | `Gemma-4-E2B-IT` | 4 | 7 | 6 | 0 | 0 | 4 | 10 | 23 | 24 | 31 | 31 | 0 | 7 | 3 | 2 | 0 | 3 | **155** |
| 12 | `Qwen3-4B (/think)` | 1 | 7 | 4 | 0 | 5 | 4 | 12 | 24 | 19 | 15 | 12 | 0 | 8 | 6 | 9 | 15 | 4 | **145** |
| 13 | `SmolLM3-3B` | 1 | 9 | 1 | 0 | 0 | 0 | 16 | 21 | 20 | 18 | 15 | 0 | 4 | 3 | 0 | 9 | 4 | **121** |
| 14 | `Ministral-3-3B-Reasoning` | 0 | 8 | 8 | 0 | 1 | 5 | 11 | 24 | 22 | 15 | 8 | 0 | 5 | 0 | 4 | 2 | 2 | **115** |
| 15 | `Qwen3-1.7B` | 2 | 7 | 4 | 5 | 2 | 4 | 0 | 25 | 17 | 11 | 8 | 0 | 7 | 0 | 6 | 2 | 0 | **100** |
| 16 | `Qwen3-4B (/no_think)` | 1 | 7 | 1 | 1 | 0 | 0 | 9 | 27 | 18 | 14 | 15 | 0 | 10 | 3 | 0 | 4 | 2 | **112** |
| 17 | `LFM2.5-8B-A1B` | 4 | 2 | 0 | 0 | 0 | 0 | 8 | 26 | 22 | 23 | 17 | 0 | 1 | 0 | 1 | 0 | 2 | **106** |
| 18 | `DeepSeek-R1-8B` | 0 | 0 | 0 | 3 | 0 | 0 | 8 | 24 | 10 | 16 | 15 | 1 | 7 | 0 | 0 | 2 | 0 | **86** |
| 19 | `Qwen3.5-2B` | 0 | 1 | 3 | 0 | 0 | 0 | 0 | 22 | 16 | 12 | 5 | 0 | 8 | 3 | 3 | 10 | 4 | **87** |
| 20 | `Sarashina2.2-3B` | 1 | 1 | 0 | 0 | 0 | 0 | 7 | 15 | 18 | 13 | 21 | 6 | 11 | 3 | 0 | 2 | 1 | **99** |
| 21 | `Gemma-3-4B-IT` | 1 | 2 | 0 | 0 | 0 | 0 | 13 | 11 | 15 | 20 | 16 | 3 | 6 | 3 | 0 | 1 | 0 | **91** |
| 22 | `Ternary-Bonsai-2-2B` | 1 | 2 | 1 | 0 | 0 | 0 | 5 | 25 | 5 | 6 | 0 | 0 | 1 | 3 | 0 | 3 | 5 | **57** |
| 23 | `Llama-3.1-8B-Instruct` | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 25 | 20 | 9 | 2 | 0 | 6 | 0 | 0 | 3 | 1 | **75** |
| 24 | `Phi-4-mini-instruct` | 0 | 0 | 0 | 0 | 0 | 0 | 5 | 19 | 19 | 0 | 11 | 0 | 3 | 3 | 1 | 2 | 0 | **63** |
| 25 | `Phi-4-mini-reasoning` | 0 | 5 | 2 | 0 | 0 | 0 | 2 | 15 | 0 | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 0 | **34** |

---

## 3. Deep Technical Analyses

### 3.1 1.76-bit Hadamard-Rotated Ternary (`Bonsai`) vs. 1-bit (`Q1_0`) vs. 4-bit (`Q4_K_M`)

![Mobile Size vs Score Pareto Frontier (English)](./assets/pareto_size_vs_score_en.png)
*Figure 2: Mobile GGUF footprint (0.3–6.0 GiB) vs. 2026 Todai Risan composite score (/550). Four of six Pareto-optimal mobile models are Ternary-Bonsai models.*

The central architectural question of this benchmark is whether a **larger backbone compressed to ternary/binary precision** outperforms a **smaller backbone quantized at standard 4-bit (`Q4_K_M`)** within the same mobile RAM budget:

- **0.4–1.2 GiB Band (4–6 GB Phones)**: `Ternary-Bonsai-2-4B` (`0.88 GiB`, **261.03**) beats larger `Q4_K_M` models `Qwen3-1.7B` (`1.03 GiB`, 170.69) by **+90.34 pts** and `Qwen3.5-2B` (`1.19 GiB`, 148.25) by **+112.78 pts**, and even outperforms 4.87 GiB `Qwen3-8B` (256.01). Conversely, `Ternary-Bonsai-2-2B` (`0.40 GiB`, 116.84) drops to 1/80 Kokugo and 0% Math IA, demonstrating that **4B parameters is the minimum practical floor** for ternary compression on multilingual exams.
- **1.8–2.9 GiB Band (6–8 GB Phones)**: `Ternary-Bonsai-2-9B` (`1.86 GiB`, **291.76**) beats 3B `Q4_K_M` peers (`SmolLM3-3B` 189.91, `Ministral-3-3B-Reasoning` 185.59) by over **+100 pts**, and edges out 1.37× larger `Qwen3.5-4B` (`2.55 GiB`) on UTokyo Stage 2 (**205 vs. 199**), while trailing slightly in Common Test Kokugo (38.5% vs. 76.9%).
- **3.5–5.6 GiB Band (12 GB+ Flagship Phones)**: `Ternary-Bonsai-2.5-27B` (`5.58 GiB`, **387.58**) beats `Qwen3.5-9B` (`5.29 GiB`, 377.95) by **+9.63 pts**. Within the same 27B scale, **1.76-bit Ternary (`PTQ1_0`, 387.58) outperforms 1.125-bit Binary (`Q1_0`, 267.81) by +119.77 pts**: while 1-bit `Bonsai-27B` preserves notable STEM reasoning (Math 41/120, Science 45/120), it loses fine-grained Japanese kanji fidelity and translation accuracy (`T-ENG-1A` 8/25, `T-KOK-3` 4/20).

**Hadamard Rotation & Sampler Mechanics**:
1. Bonsai weights are stored in a blockwise Hadamard-orthogonalized basis. Standard `llama.cpp` users must run **build `b11556` or newer** with **`Q2_0` files** (older engines load without errors and output gibberish). Native `PTQ1_0` (smallest footprint / CUDA) and `PQ2_0` (Apple Metal) require `PrismML-Eng/llama.cpp` or `PrismML-Eng/mlx-swift`.
2. Stock `min_p=0.05` truncates ternary logits too aggressively; **`--min-p 0 --top-k 20`** is mandatory.
3. Under `presence_penalty=1.0` (`Bonsai-2-4B/9B`), `T-KOK-1` subquestion (5) kanji-writing triggered English thinking bleed at the answer tail, whereas `presence_penalty=0.0` (`Bonsai-2.5-27B`) finished all 69 items with **0 retries**. Additionally, `Bonsai-2.5-27B` reached `max_tokens=6144` on 9 of 17 Part B items, leaving clear headroom at higher token budgets. For on-device speed context, PrismML reports ~11 tok/s for `1-bit Bonsai-27B` on iPhone 17 Pro Max (`mlx-swift`) and 22.9 tok/s (29.2 tok/s with MTP) for `Ternary-Bonsai-2.5-27B` (`PQ2_0`) on Apple M4 Pro.

### 3.2 Why `--reasoning-budget` Is Mandatory on Mobile

Comparing `Qwen3-4B` under identical weights confirms test-time reasoning lifts composite score from **170.47** (`/no_think`) to **219.12** (`/think`, **+48.65 pts**), doubling Math (10 -> 21) and nearly quadrupling Science (9 -> 34). However, **unbounded reasoning fails catastrophically under mobile context/token budgets**:

- **Ollama `Qwen3-8B` & `DeepSeek-R1-8B`**: Because Ollama lacked `--reasoning-budget`, `Qwen3-8B` hit `num_predict` before emitting a final answer on **8 / 17** Stage 2 items, and `DeepSeek-R1-8B` exhausted tokens on **26 / 52** Part A and **10 / 17** Part B items. On `llama.cpp` with `--reasoning-budget 3072`, peer models (`Qwen3.5-4B`, `Qwen3-4B /think`, `Gemma-4-E4B`, `Qwen3-1.7B`) recorded **0 empty-content retries** across Stage 2.
- **`Phi-4-mini-reasoning` (`phi3` Template Bypass)**: Under `llama.cpp b12774`, `--reasoning-budget 3072` failed to force `</think>` closure on the `phi3` chat template, causing unclosed `<think>` exhaustion on **27 / 52** Part A and **12 / 17** Part B items (plus repeating `</think>` collapse on `T-ENG-2B`).
- **`LFM2.5-8B-A1B`**: Despite 199.7 tok/s speed, on **9 / 17** Part B items it stopped immediately after `</think>` upon hitting the 3,072 thinking budget without emitting a final answer body.

### 3.3 Subject Profiles: Classical Japanese (`Kobun`) Bottleneck & Japanese 8B Models

![Subject-Level Capability Matrix (English)](./assets/subject_comparison_en.png)
*Figure 3: Subject-level percentage and raw-score heatmap across the PC anchor and 8 representative mobile models.*

- **The Classical Japanese (`Kobun`) Bottleneck**: Across the entire 25-model mobile field, UTokyo Classical Japanese (`T-KOK-2`, 2026 *Sagoromo Monogatari*, 20 pts) was the hardest single item. Even `Bonsai-2.5-27B`, `Qwen3.5-9B`, and `Gemma-4-E4B` scored only **2 / 20**, struggling with archaic shifts, omitted dream-narrative subjects, and *waka* subtext. Only `Sarashina2.2-3B-Instruct` (**6 / 20**, #1 mobile) and `LLM-jp-4.1-8B-Thinking` (**4 / 20**, #1 thinking mobile) showed meaningful classical vocabulary grounding, trailing the PC anchor (`9 / 20`). By contrast, Classical Chinese (`T-KOK-3` Kanbun) saw **20 / 20** from `Bonsai-2.5-27B` and **19 / 20** from `Qwen3-Swallow-8B-RL`.
- **Japanese-Specialized 8B Models**: `tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2` (`4.68 GiB`, **281.73**) improved +25.72 pts over baseline `Qwen3-8B` (100% Kyotsu Math IA/Phy/Chem, 19/20 Kanbun). From-scratch `llm-jp/llm-jp-4.1-8b-thinking` (`5.12 GiB`, **265.14**) achieved **22 / 25** (#1 overall across all 26 models!) on the strict 70–80 character `T-ENG-1A` summary (hitting 79 characters cleanly), tied the PC anchor in total English (**95 / 120**), and scored 28/30 in Chemistry 1, while trailing in multi-step Physics (7/60) and Math IIBC (46.1%).
- **Global SLMs**: `Gemma-4-E2B-IT` (`2.89 GiB`, **229.97**) scored **31 / 40** on Modern Japanese (`T-KOK-1`, #1 mobile), while struggling in Science (8/120). `SmolLM3-3B` (`1.78 GiB`, 189.91) and `Ministral-3-3B-Reasoning` (`2.00 GiB`, 185.59) reached >62% on the Common Test once template/thinking instructions were properly configured.

---

## 4. Practical Smartphone & Apple Silicon Deployment Settings

| Device RAM Tier | Primary Use Case | Recommended Model | GGUF Size / Est. RAM | Critical Runtime Settings |
|---|---|---|---|---|
| **4–6 GB Light Phone** | STEM & Overall | `Ternary-Bonsai-2-4B` (`Q2_0` for standard apps) | 0.88 GiB / 1.72 GB | `min_p=0, top_k=20, temp=1.0, top_p=0.95` |
| **4–6 GB Light Phone** | Zero-quirk 4-bit | `Qwen3-1.7B-Q4_K_M` | 1.03 GiB / 1.89 GB | `temp=0.6, top_p=0.95` |
| **6–8 GB Standard Phone** | Balanced All-Rounder | `Qwen3.5-4B-Q4_K_M` | 2.55 GiB / 3.79 GB | `temp=0.6, top_p=0.95, repeat_penalty=1.10` |
| **6–8 GB Standard Phone** | Math/Science & Low RAM | `Ternary-Bonsai-2-9B` (`Q2_0` for standard apps) | 1.86 GiB / 2.94 GB | `min_p=0, top_k=20, temp=1.0, top_p=0.95` |
| **12 GB+ Flagship** | Peak Composite (Todai Risan Mean+) | `Ternary-Bonsai-2.5-27B` (`Q2_0` / `mlx-2bit`) | 5.58 GiB / 7.52 GB | `min_p=0, top_k=20, temp=1.0, presence_penalty=0.0` |
| **12 GB+ Flagship** | Drop-in 4-bit & Science | `Qwen3.5-9B-Q4_K_M` | 5.29 GiB / 7.03 GB | `temp=0.6, top_p=0.95, repeat_penalty=1.10` |

- **PocketPal AI (iOS / Android) with `Q4_K_M`**: Set `n_ctx=4096–8192`, max `n_gpu_layers`, `temperature=0.6, top_p=0.95`, and **`repeat_penalty=1.10`** to prevent Japanese repetition collapse observed in `Qwen3.5-4B` on long essays (`T-KOK-1`).
- **Bonsai on Mobile / Mac**: Use `PrismML-Eng/mlx-swift` (`mlx-2bit`) on iOS/macOS or `PrismML-Eng/llama.cpp` (`PTQ1_0` / `PQ2_0`). In generic `llama.cpp` apps (requires **`>= b11556`**), load the **`Q2_0`** GGUF and explicitly set `min_p=0, top_k=20`.

---

## 5. Limitations & Upstream Notes

1. **Text-Only Subset Scaling**: Part A (52 items) and Part B English/Science exclude audio listening and figure-dependent items; the 550-point score is a calibrated benchmark estimate rather than an official admission result.
2. **Token Cap Truncation**: High-performing 12 GB+ models (`Ternary-Bonsai-2.5-27B` on 9/17 Part B items, `Qwen3.5-9B` on 8/17) hit `max_tokens=6144` mid-solution on multi-part math and science proofs; desktop runs with `max_tokens=16384` would score higher.
3. **Theoretical Mobile Speed/RAM Formulas**: Raw generation speed was measured on an RTX 5090; smartphone RAM and tok/s values use uniform bandwidth/footprint formulas and do not model thermal throttling or bit-unpacking overhead on mobile GPUs.
4. **Upstream Bug & Perf Reports**: See [`./upstream-notes/`](./upstream-notes/) for reproducible writeups on `Phi-4-mini-reasoning` `--reasoning-budget` under `phi3` (`b12774`), `Sarashina2.2-3B-Instruct` 5.6 tok/s CUDA regression (`b12774`), and `Ternary-Bonsai` `presence_penalty` findings.
