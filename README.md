# Mobile LLM Todai Risan Bench 2026 — スマホ動作ローカルLLM 26構成による2026年度共通テスト・東大理三ベンチマーク

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Models](https://img.shields.io/badge/Models-26%20Configs%20(25%20Mobile%20%2B%201%20PC)-indigo.svg)](./data/scoreboard_26models.csv)
[![Exam Year](https://img.shields.io/badge/Exam-2026%20Kyotsu%20%26%20UTokyo%20Risan-teal.svg)](./data/README_EXAM_SOURCES.md)
[![Calibration](https://img.shields.io/badge/Anchor%20Calibration-r%3D0.9905%20(MAE%200.86)-emerald.svg)](./data/master_26models_summary.json)

[日本語](#日本語版-概要) | [English](#english-overview) | [詳細レポート (日本語)](./REPORT_JA.md) | [Technical Report (English)](./REPORT_EN.md) | [Data (CSV)](./data/scoreboard_26models.csv)

---

## 日本語版 概要

**12GB RAM搭載スマートフォンに収まるオフラインローカルLLM 2モデル（`Ternary-Bonsai-2.5-27B` 5.58 GiB および `Qwen3.5-9B` 5.29 GiB）が、2026年度（令和8年度）大学入学共通テストと東京大学理科三類（東大理三）前期日程二次試験の550点換算ベンチマークにおいて、東大理三の公式合格最低点（346.09点）および合格者平均点（377.79点）を突破した。**

本リポジトリは、スマートフォン実行可能な25構成（GGUF容量 0.40〜5.58 GiB、1.7B〜27.4B、1-bit / 1.76-bit Ternary / 4-bit `Q4_K_M`）とデスクトップPC比較アンカー1構成（25.91 GiB `Q8_0`）の計26構成を、2026年度実物公開試験（共通テスト8科目52問＋東大二次5科目17大問）で統一採点したオープンサイエンス評価データと可視化コードを公開する。著作権保護のため、試験問題本文およびモデル出力ログは同梱せず、集計データ・評価スクリプト・運用知見のみを提供する。

![全26構成 東大理三総合ベンチマーク](./assets/leaderboard_26models_ja.png)

### 5つの主要知見

1. **スマホ容量帯での東大理三合格者平均超え**：1.76-bit三値量子化の `Ternary-Bonsai-2.5-27B`（5.58 GiB、推定RAM 7.52 GB）が **387.58 / 550点**、4-bit量子化の `Qwen3.5-9B`（5.29 GiB、推定RAM 7.03 GB）が **377.95 / 550点** を記録し、2026年度東大理三合格者平均（377.79点）を上回った。`Ternary-Bonsai-2.5-27B` は東大英語（103 / 120点）および東大漢文（20 / 20点）で25.91 GiBのPCアンカーを上回り、`Qwen3.5-9B` は共通テスト（90.9%）および東大理科（78 / 120点）でモバイル首位となった。
2. **1GB未満の極小モデルによる8B 4-bit超え**：GGUF容量 `0.88 GiB`（推定RAM 1.72 GB）の `Ternary-Bonsai-2-4B` が **261.03 / 550点**（共通テスト 80.0%、物理・化学 100%）を記録し、容量約5.5倍の従来型 4-bit 8Bモデル `Qwen3-8B`（4.87 GiB、256.01点）を上回った。標準8GBスマホ向けの `Ternary-Bonsai-2-9B`（1.86 GiB）も **291.76 / 550点** に達し、同容量帯の3B 4-bitモデル（`SmolLM3-3B` 189.91点、`Ministral-3-3B` 185.59点）を100点以上引き離した。
3. **1.76-bit Ternaryと1-bitの120点差および臨界サイズ**：同じ27B基盤でも `1.76-bit PTQ1_0`（387.58点）と `1.125-bit Q1_0`（267.81点）の間には **119.77点** の差が生じ、日本語漢字表記・読解精度を含む用途では1.76-bit三値量子化が実用水準を画した。一方、`0.40 GiB` の `Ternary-Bonsai-2-2B`（116.84点）は東大国語1 / 80点・共通数IA 0%にとどまり、4B以上が三値圧縮の有効下限となった。
4. **国産8Bモデルの日英記述力と理数課題**：`Qwen3-Swallow-8B-RL-v0.2`（281.73点）はベース `Qwen3-8B` を+25.72点上回り（数IA 100%、漢文 19/20）、`LLM-jp-4.1-8B-Thinking`（265.14点）は東大英語1A字数制限要約（22/25点）で全26構成中単独1位、東大古文（4/20点）で思考系スマホ1位を記録した。
5. **モバイル運用における思考予算制御の必須性**：`--reasoning-budget` を持たないOllama実行の `Qwen3-8B`（二次8/17問で上限到達）や `DeepSeek-R1-8B`（一次26/52問・二次10/17問）、`phi3` テンプレート上で予算制御が効かなかった `Phi-4-mini-reasoning`（39/69問で未閉鎖 `<think>` 打ち切り）は大幅失点した。実機推論では `reasoning_budget` による思考上限の強制が不可欠である。

![モデル容量 vs 東大理三総合点 パレートフロンティア](./assets/pareto_size_vs_score_ja.png)

### 全26構成スコアボード（東大理三 550点満点換算）

> **算出定義**：推定スマホRAM（GB）$= \text{GGUF容量(GiB)} \times 1.15 + \text{4KコンテキストKVキャッシュ} + 0.45\text{ GB}$。詳細数値と問題別内訳は [`./data/scoreboard_26models.csv`](./data/scoreboard_26models.csv) および [`./REPORT_JA.md`](./REPORT_JA.md) を参照。

| 順位 | Wave | Tier | モデル名 (量子化 / 設定) | GGUF容量 | 推定RAM | 共通テスト (/110) | 数学 (/120) | 英語 (/120) | 国語 (/80) | 理科 (/120) | 二次計 (/440) | **総合 (/550)** | 5090 / iP17Pro (tok/s) |
|---:|:---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | W1 | D0 | `Inkling-2-Mini-pi-adapted` (Q8_0, PC基準) | 25.91 GiB | 32.05 GB | 93.7% (103.09) | 91 | 95 | 62 | 81 | 329 | **432.09** | 57.6 / — |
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
| **20** | W1 | S2 | `Sarashina2.2-3B-Instruct` (Q4_K_M, 日本語) | 1.92 GiB | 3.01 GB | 43.3% (47.60) | 2 | 53 | 38 | 6 | 99 | **146.60** | 5.6 / 57.2 |
| **21** | W1 | S2 | `Gemma-3-4B-IT` (Q4_K_M) | 2.32 GiB | 3.57 GB | 34.2% (37.67) | 3 | 59 | 25 | 4 | 91 | **128.67** | 153.0 / 47.5 |
| **22** | W2 | S1 | `Ternary-Bonsai-2-2B` (PTQ1_0 1.83b) | 0.40 GiB | 1.06 GB | 54.4% (59.84) | 4 | 41 | 1 | 11 | 57 | **116.84** | 355.6 / 220.3 |
| **23** | W1 | S3 | `Llama-3.1-8B-Instruct` (Ollama Q4_K_M) | 4.58 GiB | 6.27 GB | 36.0% (39.57) | 0 | 63 | 8 | 4 | 75 | **114.57** | 203.8 / 24.0 |
| **24** | W1 | S2 | `Phi-4-mini-instruct` (Q4_K_M) | 2.32 GiB | 3.47 GB | 35.7% (39.25) | 0 | 43 | 14 | 6 | 63 | **102.25** | 192.8 / 47.5 |
| **25** | W2 | S2 | `Phi-4-mini-reasoning` (Q4_K_M) | 2.32 GiB | 3.47 GB | 36.9% (40.55) | 7 | 17 | 10 | 0 | 34 | **74.55** | 166.6 / 47.5 |

### スマホ実機導入の推奨設定（`PocketPal AI` / `llama.cpp` / `PrismML`）

- **標準4-bit（PocketPal AI等）**：`Qwen3.5-9B-Q4_K_M.gguf`（12GB+端末）または `Qwen3.5-4B-Q4_K_M.gguf`（8GB端末）を使用。設定は `n_ctx=4096〜8192`、`n_gpu_layers` 最大、Thinking時 `temperature=0.6, top_p=0.95`、**`repeat_penalty=1.10`**（長文日本語での反復崩壊を防止）、および思考トークン上限（`--reasoning-budget 3072` 相当）を設定する。
- **PrismML `Bonsai` 系列**：Apple Silicon / iOS では `mlx-swift` 向け `mlx-2bit` または `PrismML-Eng/llama.cpp` 向け `PTQ1_0` / `PQ2_0` を使用する。PocketPal AI等の標準 `llama.cpp`（**build `b11556` 以降必須**）では **`Q2_0`** 版を選び、必ずサンプラーで **`min_p=0`, `top_k=20`** を設定する（`min_p=0.05` のままでは出力が崩れる）。

---

## English Overview

**Two offline smartphone-sized local LLMs (`Ternary-Bonsai-2.5-27B` at 5.58 GiB and `Qwen3.5-9B` at 5.29 GiB) exceeded both the 2026 University of Tokyo Science III (東大理三 / Todai Risan) passing minimum (346.09 / 550) and the official admitted student mean (377.79 / 550).**

This open-science repository publishes the aggregated scores, calibrated evaluation harness, reproducible 300-DPI charts, and runtime bug/performance notes from benchmarking **26 local LLM configurations** (25 smartphone-capable models from 0.40–5.58 GiB plus 1 25.91 GiB desktop PC anchor) on the **real 2026 Japanese Common Test (52 deterministic items)** and **2026 UTokyo Science III Second-Stage Exam (17 full problems)**.

![26-Model Composite Leaderboard (English)](./assets/leaderboard_26models_en.png)

### Key Takeaways

1. **Smartphone-Footprint Models Cross the UTokyo Science III Admitted Mean**: `Ternary-Bonsai-2.5-27B` (`PTQ1_0` 1.76 bpw, 5.58 GiB, ~7.52 GB est. RAM) scored **387.58 / 550**, ranking #1 among all 25 mobile configurations and outscoring the 25.91 GiB `Q8_0` PC anchor in UTokyo English (**103 / 120**) and Kanbun (**20 / 20**). `Qwen3.5-9B` (`Q4_K_M`, 5.29 GiB, ~7.03 GB est. RAM) scored **377.95 / 550**, ranking #1 mobile on the Common Test (**90.9%**) and UTokyo Science (**78 / 120**).
2. **Sub-1 GiB Ternary Outscores 4-bit 8B**: `Ternary-Bonsai-2-4B` (`0.88 GiB`, ~1.72 GB est. RAM) scored **261.03 / 550** (80.0% Common Test; 100% Physics & Chemistry), outscoring `Qwen3-8B` (`4.87 GiB`, 256.01). At 8GB-phone tier, `Ternary-Bonsai-2-9B` (`1.86 GiB`) scored **291.76 / 550** (+100 pts over 3B `Q4_K_M` peers).
3. **1.76-bit Ternary vs. 1.125-bit Binary (+119.77 pts Gap)**: Within the same 27B parameter family, `Ternary-Bonsai-2.5-27B` (`PTQ1_0` 1.76 bpw, 387.58) outperformed 1-bit `Bonsai-27B` (`Q1_0` 1.125 bpw, 267.81) by **+119.77 pts**, showing 1.76-bit ternary is required for precise Japanese kanji and multi-step essays. Meanwhile `Ternary-Bonsai-2-2B` (`0.40 GiB`) scored 116.84 (1 / 80 Kokugo), marking 4B+ as the practical lower bound.
4. **Cross-Wave Anchored Blind Calibration ($r = 0.9905, \text{MAE} = 0.86$ pts)**: Wave 2's 14 models were randomly shuffled alongside 3 hidden Wave 1 anchors per question (`CAND_01..CAND_17`) and blind-graded against Opus-audited rubrics, achieving **Pearson $r = 0.9905$** and **$\text{MAE} = 0.86$ pts/question** across 51 anchor pairs, plus independent Sonnet-vs-Opus verification ($r = 0.8809$ in Wave 2; $r = 0.9665$ in Wave 1).
5. **Mandatory Runtime Guardrails (`min_p=0`, `--reasoning-budget`, `repeat_penalty=1.10`)**:
   - **Bonsai**: Always use `min_p=0, top_k=20`; use `Q2_0` on stock `llama.cpp >= b11556` (due to blockwise Hadamard weight rotation) or `PTQ1_0`/`PQ2_0` on `PrismML-Eng/llama.cpp` / `mlx-swift`.
   - **Reasoning Budget**: Unbounded thinking models without `--reasoning-budget` (Ollama `Qwen3-8B` & `DeepSeek-R1-8B`, or `Phi-4-mini-reasoning` under `phi3` template) exhaust context in `<think>` loops and fail to emit final answers.

![Mobile Size vs Score Pareto Frontier (English)](./assets/pareto_size_vs_score_en.png)

---

## Repository Contents

- [`./README.md`](./README.md) — Bilingual project overview and 26-model scoreboard
- [`./REPORT_JA.md`](./REPORT_JA.md) — Complete technical report in Japanese (日本語詳細報告)
- [`./REPORT_EN.md`](./REPORT_EN.md) — Complete technical report in English
- [`./assets/`](./assets/) — Six 300-DPI 16:9 PNG charts (`leaderboard_26models_{ja,en}.png`, `pareto_size_vs_score_{ja,en}.png`, `subject_comparison_{ja,en}.png`)
- [`./data/master_26models_summary.json`](./data/master_26models_summary.json) — Sanitized full 26-model JSON with per-question scores, HF repo IDs, CLI flags, RAM/speed formulas, and calibration stats
- [`./data/scoreboard_26models.csv`](./data/scoreboard_26models.csv) — Flat CSV table across all 26 models and 17 UTokyo Part B questions
- [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md) — Official public DNC & UTokyo URLs and exam weighting methodology
- [`./scripts/generate_charts.py`](./scripts/generate_charts.py) — Reproducible chart generator reading `./data/master_26models_summary.json`
- [`./scripts/model_configs.json`](./scripts/model_configs.json) & [`./scripts/run_eval_harness.py`](./scripts/run_eval_harness.py) — Portable evaluation harness template (prompts, parsers, length counters, blind grading prompt builder)
- [`./upstream-notes/`](./upstream-notes/) — Reproducible upstream bug/perf notes for `ggml-org/llama.cpp` (`Phi-4-mini-reasoning` budget bypass, `Sarashina2.2-3B` CUDA throughput regression) and `PrismML-Eng/Bonsai-demo`

### Quick Reproduction (Charts Only)

```bash
pip install matplotlib numpy
python scripts/generate_charts.py
```

### Copyright Notice

Code, charts, and aggregated numerical benchmark tables are released under the [MIT License](./LICENSE). No original copyrighted examination passages, diagrams, or official booklets from the 2026 Common Test (DNC) or 2026 University of Tokyo Entrance Examinations are redistributed here; obtain them directly from the official public URLs documented in [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md).
