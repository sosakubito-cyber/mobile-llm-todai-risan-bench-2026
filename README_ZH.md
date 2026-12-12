> 🌐 **Language / 言語 / 语言 / 언어**: [日本語](./README.md) | [English](./README_EN.md) | [简体中文](./README_ZH.md) | [한국어](./README_KO.md)
> 📄 **Full Technical Report**: [日本語レポート](./REPORT_JA.md) | [English Report](./REPORT_EN.md) | [中文完整报告](./REPORT_ZH.md) | [한국어 전체 보고서](./REPORT_KO.md)

# Mobile LLM Todai Risan Bench 2026 — 用 25 项手机端配置和 1 项 PC 配置实测 2026 年日本大学入学考试

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Languages](https://img.shields.io/badge/Docs-JA%20%7C%20EN%20%7C%20%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87%20%7C%20%ED%95%9C%EA%B5%AD%EC%96%B4-violet.svg)](#)
[![Models](https://img.shields.io/badge/Models-26%20Configs%20(25%20Mobile%20%2B%201%20PC)-indigo.svg)](./data/scoreboard_26models.csv)
[![Exam Year](https://img.shields.io/badge/Exam-2026%20Kyotsu%20%26%20UTokyo%20Risan-teal.svg)](./data/README_EXAM_SOURCES.md)
[![Calibration](https://img.shields.io/badge/Anchor%20Calibration-r%3D0.9905%20(MAE%200.86)-emerald.svg)](./data/master_26models_summary.json)

**我们用 26 项本地 LLM 配置测试了 2026 年大学入学共通测试的 52 题和东京大学二次考试的 17 道大题。** 在 550 分制下，手机端的 `Ternary-Bonsai-2.5-27B`（5.58 GiB，387.58 分）和 `Qwen3.5-9B`（5.29 GiB，377.95 分）超过了[东大理科三类录取者平均分 377.79 分](./data/README_EXAM_SOURCES.md#official-2026-university-of-tokyo-cutoffs-550-point-composite-scale)。

2026 年 12 月 12 日的推理测试使用 **RTX 5090**。25 项手机端配置的模型大小为 0.40–5.58 GiB，PC 对照组为 25.91 GiB。手机内存占用和速度均为估算值。得分由无需图像或音频的题目折算而来，无法据此判断实际录取结果。仓库不含试题原文及模型原始回答。

> 📖 **中文技术报告（评分一致性、分科结果与局限）**：[`./REPORT_ZH.md`](./REPORT_ZH.md)

![全26项配置 东京大学理科三类综合基准排行榜](./assets/leaderboard_26models_zh.png)

---

## 五大核心发现

1. **手机内存区间突破东京大学理科三类（医学部）录取者平均分**：采用三值量化 (1.76-bit Ternary) 的 `Ternary-Bonsai-2.5-27B`（`PTQ1_0`，5.58 GiB，估算运行内存 7.52 GB）取得 **387.58 / 550 分**，在 25 项移动端配置中位列第一；其在东大英语（**103 / 120**）与东大汉文（**20 / 20 满分**）两科甚至反超 25.91 GiB 的 PC 基准锚点。标准 4-bit 量化的 `Qwen3.5-9B`（`Q4_K_M`，5.29 GiB，估算内存 7.03 GB）取得 **377.95 / 550 分**，拿下大学入学共通测试（**90.9%**）与东大理科（**78 / 120**）移动端双料第一，同样高于 2026 年度录取者平均分 (377.79)。
2. **不足 1 GiB 的三值模型反超 4-bit 8B**：GGUF 体积仅 `0.88 GiB`（估算内存 1.72 GB）的 `Ternary-Bonsai-2-4B` 获得 **261.03 / 550 分**（大学入学共通测试 80.0%，物理、化学双科 100%），以约 1/5.5 的体积反超 4.87 GiB 的常规 4-bit 8B 模型 `Qwen3-8B`（256.01 分）。面向主流 8GB 手机的 `Ternary-Bonsai-2-9B`（1.86 GiB）则达到 **291.76 / 550 分**，领先同体积 3B `Q4_K_M` 机型（`SmolLM3-3B` 189.91 分、`Ministral-3-3B` 185.59 分）超 100 分。
3. **1.76-bit 三值与 1-bit 二值相差近 120 分，4B 为三值压缩实用下限**：同属 27B 参数骨架，`1.76-bit PTQ1_0`（387.58 分）领先 `1.125-bit Q1_0` 二值版本（267.81 分）高达 **+119.77 分**，表明在涉及日语汉字书写与精密语义翻译的场景下，1.76-bit 三值量化是跨过实用门槛的关键分水岭。而在小尺寸一侧，0.40 GiB 的 `Ternary-Bonsai-2-2B`（116.84 分）在东大国语仅得 1 / 80、共通数学 IA 为 0%，说明 4B 参数以上才是三值压缩的有效下限。
4. **中文与日语生态模型的优势分化及古典日语共同瓶颈**：得益于扎实的中文预训练，`Qwen` 系列与 `Bonsai-2.5-27B` 在东大汉文表现突出（`Bonsai-2.5-27B` 20/20、`Qwen3-Swallow-8B-RL-v0.2` 19/20、`Qwen3.5-9B` 与 `Qwen3.5-4B` 17/20）；日本本土 8B 模型 `Qwen3-Swallow-8B-RL-v0.2`（281.73 分）较基座 `Qwen3-8B` 提升 +25.72 分，从零训练的 `LLM-jp-4.1-8B-Thinking`（265.14 分）则在严苛的 70–80 字东大英语 1A 摘要题拿下 **22 / 25（全 26 模型独占第一）**。然而在 **古典日语（古文《狭衣物语》）** 一题上，25 款手机模型中有 22 款仅获 0–2 / 20 分，成为跨家族的共同瓶颈。
5. **移动端部署必须开启思考预算 (--reasoning-budget) 与正确采样器**：未配置 `--reasoning-budget` 的 Ollama 路径下，`Qwen3-8B` 在二次考试 8/17 题耗尽输出上限、`DeepSeek-R1-8B` 在 26/52 共通题与 10/17 二次题思考失控；在 `phi3` 模板下预算被绕过的 `Phi-4-mini-reasoning` 则在 39/69 题因 `<think>` 未闭合被截断。端侧推理务必配合思考预算、长文防复读（`repeat_penalty=1.10`）与 Bonsai 专用采样器（`min_p=0, top_k=20`）。

![模型体积 vs 东京大学理科三类综合分 帕累托最优前沿](./assets/pareto_size_vs_score_zh.png)

---

## 全 26 项配置总榜（东京大学理科三类 550 分折算制）

> **指标说明**：估算手机内存 (GB) $= \text{GGUF 体积 (GiB)} \times 1.15 + \text{4K 上下文 KV 缓存} + 0.45\text{ GB}$。Wave 1 与 Wave 2 之间通过 3 项隐藏锚点模型（共 51 组配对）进行匿名同场盲评校准，达到 **Pearson $r = 0.9905$**、单题 **$\text{MAE} = 0.86$ 分**。共通测试 8 科的得分率和二次考试 17 道大题的逐题得分见 [`./data/scoreboard_26models.csv`](./data/scoreboard_26models.csv) 与 [`./REPORT_ZH.md`](./REPORT_ZH.md)。

| 排名 | 波次 | 档位 | 模型名称 (量化 / 模式) | GGUF 体积 | 估算内存 | 共通测试 (/110) | 数学 (/120) | 英语 (/120) | 国语 (/80) | 理科 (/120) | 二次总分 (/440) | **综合总分 (/550)** | 5090 实测 / iP17Pro 估算 (tok/s) |
|---:|:---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | W1 | D0 | `Inkling-2-Mini-pi-adapted` (Q8_0, PC基准) | 25.91 GiB | 32.05 GB | 93.7% (103.09) | 91 | 95 | 62 | 81 | 329 | **432.09** | 57.6 / — |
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
| **17** | W2 | S3 | `LFM2.5-8B-A1B` (Q4_K_M, MoE 1.5B激活) | 4.80 GiB | 6.22 GB | 53.4% (58.71) | 6 | 79 | 18 | 3 | 106 | **164.71** | 199.7 / 22.9 |
| **18** | W1 | S3 | `DeepSeek-R1-8B` (Ollama Q4_K_M) | 4.87 GiB | 6.60 GB | 59.3% (65.24) | 3 | 58 | 23 | 2 | 86 | **151.24** | 178.9 / 22.6 |
| **19** | W2 | S1 | `Qwen3.5-2B` (Q4_K_M, /think) | 1.19 GiB | 2.02 GB | 55.7% (61.25) | 4 | 50 | 13 | 20 | 87 | **148.25** | 231.3 / 92.3 |
| **20** | W1 | S2 | `Sarashina2.2-3B-Instruct` (Q4_K_M, 日语特化) | 1.92 GiB | 3.01 GB | 43.3% (47.60) | 2 | 53 | 38 | 6 | 99 | **146.60** | 5.6 / 57.2 |
| **21** | W1 | S2 | `Gemma-3-4B-IT` (Q4_K_M) | 2.32 GiB | 3.57 GB | 34.2% (37.67) | 3 | 59 | 25 | 4 | 91 | **128.67** | 153.0 / 47.5 |
| **22** | W2 | S1 | `Ternary-Bonsai-2-2B` (PTQ1_0 1.83b) | 0.40 GiB | 1.06 GB | 54.4% (59.84) | 4 | 41 | 1 | 11 | 57 | **116.84** | 355.6 / 220.3 |
| **23** | W1 | S3 | `Llama-3.1-8B-Instruct` (Ollama Q4_K_M) | 4.58 GiB | 6.27 GB | 36.0% (39.57) | 0 | 63 | 8 | 4 | 75 | **114.57** | 203.8 / 24.0 |
| **24** | W1 | S2 | `Phi-4-mini-instruct` (Q4_K_M) | 2.32 GiB | 3.47 GB | 35.7% (39.25) | 0 | 43 | 14 | 6 | 63 | **102.25** | 192.8 / 47.5 |
| **25** | W2 | S2 | `Phi-4-mini-reasoning` (Q4_K_M) | 2.32 GiB | 3.47 GB | 36.9% (40.55) | 7 | 17 | 10 | 0 | 34 | **74.55** | 166.6 / 47.5 |

![代表性9模型分科目能力画像](./assets/subject_comparison_zh.png)

---

## 智能手机实机部署推荐参数（`PocketPal AI` / `llama.cpp` / `PrismML`）

- **标准 4-bit（`PocketPal AI` 等通用端侧应用）**：12GB+ 旗舰手机首选 `Qwen3.5-9B-Q4_K_M.gguf`，6–8GB 主流手机首选 `Qwen3.5-4B-Q4_K_M.gguf`。建议配置 `n_ctx=4096–8192`、全层 GPU 卸载（`n_gpu_layers` 调至最大）、开启思考时 `temperature=0.6, top_p=0.95`、**`repeat_penalty=1.10`**（防止长篇论述出现复读退化），并设置思考预算（等效 `--reasoning-budget 3072`）。
- **PrismML `Bonsai` 系列**：在 Apple Silicon / iOS 设备上推荐使用 `PrismML-Eng/mlx-swift` 的 `mlx-2bit` 版本，或在 `PrismML-Eng/llama.cpp` 分支下使用 `PTQ1_0` / `PQ2_0`。若在标准 `llama.cpp` 系应用运行，**必须确保底层引擎为 build `b11556` 及以上**（因权重采用分块 Hadamard 正交旋转），下载 **`Q2_0`** 文件，并显式设置 **`min_p=0, top_k=20`**（沿用默认 `min_p=0.05` 会严重破坏三值输出分布）。

---

## 仓库目录结构

- [`./README.md`](./README.md) / [`./README_EN.md`](./README_EN.md) / [`./README_ZH.md`](./README_ZH.md) / [`./README_KO.md`](./README_KO.md) — 四语言项目概览与全 26 项配置总榜
- [`./REPORT_JA.md`](./REPORT_JA.md) / [`./REPORT_EN.md`](./REPORT_EN.md) / [`./REPORT_ZH.md`](./REPORT_ZH.md) / [`./REPORT_KO.md`](./REPORT_KO.md) — 四语言完整技术报告
- [`./assets/`](./assets/) — 四语言 × 3 类共 12 张 300-DPI 16:9 PNG 图表（`leaderboard_26models_{ja,en,zh,ko}.png`、`pareto_size_vs_score_{ja,en,zh,ko}.png`、`subject_comparison_{ja,en,zh,ko}.png`）
- [`./data/master_26models_summary.json`](./data/master_26models_summary.json) — 脱敏后的全 26 模型汇总 JSON（含逐题得分、Hugging Face 仓库 ID、启动参数、内存/速度估算公式与盲评校准统计）
- [`./data/scoreboard_26models.csv`](./data/scoreboard_26models.csv) — 全 26 模型与东大二次 17 大题扁平 CSV 表格
- [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md) — 2026 年度日本大学入试中心与东京大学官方原卷公开链接及配分折算说明
- [`./scripts/generate_charts.py`](./scripts/generate_charts.py) — 基于 `./data/master_26models_summary.json` 一键生成全部四语言 12 张图表的复现脚本
- [`./scripts/model_configs.json`](./scripts/model_configs.json) 与 [`./scripts/run_eval_harness.py`](./scripts/run_eval_harness.py) — 可移植评测框架模板（提示词、确定性答案提取器、字词计数元信息、匿名盲评提示词构造器）
- [`./upstream-notes/`](./upstream-notes/) — 面向 `ggml-org/llama.cpp`（`Phi-4-mini-reasoning` 思考预算绕过、`Sarashina2.2-3B` CUDA 吞吐骤降）与 `PrismML-Eng/Bonsai-demo` 的可复现上游技术备忘

### 核对公开数据（Python 3.10 及以上版本）

无需下载模型或试题，即可核对 26 项配置的总分并预览[加速版](./scripts/run_eval_harness_v2_fast.py)的执行计划。

```bash
python -m unittest discover -v
python scripts/run_eval_harness_v2_fast.py --dry-run-plan
```

两种版本都需要[本地输入文件](./data/README_EXAM_SOURCES.md#running-the-harness)并保存回答。共通测试判分和总分计算需要另行完成。仅在加速版中启用 `--grade-part-b` 时，才会将试题、评分标准及匿名答案传给 Claude CLI。

### 重新生成 4 种语言的 12 张图表

```bash
python -m pip install matplotlib numpy
python scripts/generate_charts.py
```

### 版权声明

本仓库的代码、图表及聚合数值表依据 [MIT License](./LICENSE) 开源。2026 年度大学入学共通测试（大学入试中心 DNC）及 2026 年度东京大学入学考试的受版权保护试题原文、插图与官方试卷 PDF 均不在本仓库中再分发；如需复现原始试题评测，请通过 [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md) 所列官方公开网址自行获取。
