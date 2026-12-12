> 🌐 **Language / 言語 / 语言 / 언어**: [日本語](./README.md) | [English](./README_EN.md) | [简体中文](./README_ZH.md) | [한국어](./README_KO.md)
> 📄 **Full Technical Report**: [日本語レポート](./REPORT_JA.md) | [English Report](./REPORT_EN.md) | [中文完整报告](./REPORT_ZH.md) | [한국어 전체 보고서](./REPORT_KO.md)
> 📰 **解説記事（Companion Articles）**: [Zenn 技術解説](https://zenn.dev/sosakubito/articles/af3c3cf07e0e7f) | [note スマホ導入ガイド](https://note.com/econgrad/n/n3099ad1de31b)

# Mobile LLM Todai Risan Bench 2026 — スマホ向けローカルLLM 25構成とPC 1構成で2026年度入試を検証

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Languages](https://img.shields.io/badge/Docs-JA%20%7C%20EN%20%7C%20%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87%20%7C%20%ED%95%9C%EA%B5%AD%EC%96%B4-violet.svg)](#)
[![Models](https://img.shields.io/badge/Models-26%20Configs%20(25%20Mobile%20%2B%201%20PC)-indigo.svg)](./data/scoreboard_26models.csv)
[![Exam Year](https://img.shields.io/badge/Exam-2026%20Kyotsu%20%26%20UTokyo%20Risan-teal.svg)](./data/README_EXAM_SOURCES.md)
[![Calibration](https://img.shields.io/badge/Anchor%20Calibration-r%3D0.9905%20(MAE%200.86)-emerald.svg)](./data/master_26models_summary.json)

**2026年度の共通テスト52問と東大二次17大問を26構成に解かせて検証しました。** スマホ向け25構成のうち、`Ternary-Bonsai-2.5-27B`（5.58 GiB、387.58点）と `Qwen3.5-9B`（5.29 GiB、377.95点）が、東大理三の[合格者平均377.79点](./data/README_EXAM_SOURCES.md#official-2026-university-of-tokyo-cutoffs-550-point-composite-scale)を上回りました。

2026年12月12日の推論環境は **RTX 5090** です。スマホ向けのモデル容量は0.40〜5.58 GiBで、比較用のPC構成は25.91 GiBです。スマホのRAMと速度は推定値です。図や音声を使わずに解ける問題を選んで550点満点に換算したため、得点だけで公式入試の合否は判断できません。問題本文と生の回答ログは同梱していません。

> 📖 **技術レポート（採点の一貫性、科目別の比較、実験の制約）**：[`./REPORT_JA.md`](./REPORT_JA.md)

![全26構成 東大理三総合ベンチマーク](./assets/leaderboard_26models_ja.png)

---

## 5つの主要知見

1. **スマホ容量帯での東大理三合格者平均超え**：1.76-bit三値量子化の `Ternary-Bonsai-2.5-27B`（5.58 GiB、推定RAM 7.52 GB）が **387.58 / 550点**、4-bit量子化の `Qwen3.5-9B`（5.29 GiB、推定RAM 7.03 GB）が **377.95 / 550点** を記録し、2026年度東大理三合格者平均（377.79点）を上回った。`Ternary-Bonsai-2.5-27B` は東大英語（103 / 120点）および東大漢文（20 / 20点）で25.91 GiBのPCアンカーを上回り、`Qwen3.5-9B` は共通テスト（90.9%）および東大理科（78 / 120点）でモバイル首位となった。
2. **1GB未満の極小モデルによる8B 4-bit超え**：GGUF容量 `0.88 GiB`（推定RAM 1.72 GB）の `Ternary-Bonsai-2-4B` が **261.03 / 550点**（共通テスト 80.0%、物理・化学 100%）を記録し、容量約5.5倍の従来型 4-bit 8Bモデル `Qwen3-8B`（4.87 GiB、256.01点）を上回った。標準8GBスマホ向けの `Ternary-Bonsai-2-9B`（1.86 GiB）も **291.76 / 550点** に達し、同容量帯の3B 4-bitモデル（`SmolLM3-3B` 189.91点、`Ministral-3-3B` 185.59点）を100点以上引き離した。
3. **1.76-bit三値量子化と1-bitの120点差および臨界サイズ**：同じ27B基盤でも `1.76-bit PTQ1_0`（387.58点）と `1.125-bit Q1_0`（267.81点）の間には **119.77点** の差が生じ、日本語漢字表記・読解精度を含む用途では1.76-bit三値量子化が実用水準を画した。一方、`0.40 GiB` の `Ternary-Bonsai-2-2B`（116.84点）は東大国語1 / 80点・共通数IA 0%にとどまり、4B以上が三値圧縮の有効下限となった。
4. **国産8Bモデルの日英記述力と全モデル共通の古文ボトルネック**：`Qwen3-Swallow-8B-RL-v0.2`（281.73点）はベース `Qwen3-8B` を+25.72点上回り（数IA 100%、漢文 19/20）、`LLM-jp-4.1-8B-Thinking`（265.14点）は東大英語1A字数制限要約（22/25点）で全26構成中単独1位、東大古文（4/20点）で思考系スマホ1位を記録した。なお東大国語第2問の古文（『狭衣物語』）ではスマホ25構成中22構成が 0〜2 / 20点にとどまり、全モデル共通の最大ボトルネックとなった。
5. **モバイル運用における思考予算制御の必須性**：`--reasoning-budget` を持たないOllama実行の `Qwen3-8B`（二次8/17問で上限到達）や `DeepSeek-R1-8B`（一次26/52問・二次10/17問）、`phi3` テンプレート上で予算制御が効かなかった `Phi-4-mini-reasoning`（39/69問で未閉鎖 `<think>` 打ち切り）は大幅失点した。実機推論では `reasoning_budget` による思考上限の強制が不可欠である。

![モデル容量 vs 東大理三総合点 パレートフロンティア](./assets/pareto_size_vs_score_ja.png)

---

## 全26構成スコアボード（東大理三 550点満点換算）

> **算出定義**：推定スマホRAM（GB）$= \text{GGUF容量(GiB)} \times 1.15 + \text{4KコンテキストKVキャッシュ} + 0.45\text{ GB}$。Wave 1・Wave 2 間の隠蔽アンカー3構成によるブラインド同時較正は $r = 0.9905$、問あたり $\text{MAE} = 0.86$ 点。共通テスト8科目の得点率と二次17大問の得点は [`./data/scoreboard_26models.csv`](./data/scoreboard_26models.csv) および [`./REPORT_JA.md`](./REPORT_JA.md) を参照。

| 順位 | Wave | Tier | モデル名 (量子化 / 設定) | GGUF容量 | 推定RAM | 共通テスト (/110) | 数学 (/120) | 英語 (/120) | 国語 (/80) | 理科 (/120) | 二次計 (/440) | **総合 (/550)** | 5090実測 / iP17Pro推定 (tok/s) |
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

![代表9モデルの科目別プロファイル](./assets/subject_comparison_ja.png)

---

## スマホ実機導入の推奨設定（`PocketPal AI` / `llama.cpp` / `PrismML`）

- **標準4-bit（PocketPal AI等）**：`Qwen3.5-9B-Q4_K_M.gguf`（12GB+端末）または `Qwen3.5-4B-Q4_K_M.gguf`（8GB端末）を使用。設定は `n_ctx=4096〜8192`、`n_gpu_layers` 最大、Thinking時 `temperature=0.6, top_p=0.95`、**`repeat_penalty=1.10`**（長文日本語での反復崩壊を防止）、および思考トークン上限（`--reasoning-budget 3072` 相当）を設定する。
- **PrismML `Bonsai` 系列**：Apple Silicon / iOS では `mlx-swift` 向け `mlx-2bit` または `PrismML-Eng/llama.cpp` 向け `PTQ1_0` / `PQ2_0` を使用する。PocketPal AI等の標準 `llama.cpp`（**build `b11556` 以降必須**）では **`Q2_0`** 版を選び、必ずサンプラーで **`min_p=0`, `top_k=20`** を設定する（`min_p=0.05` のままでは出力が崩れる）。

---

## リポジトリ構成

- [`./README.md`](./README.md) / [`./README_EN.md`](./README_EN.md) / [`./README_ZH.md`](./README_ZH.md) / [`./README_KO.md`](./README_KO.md) — 4言語プロジェクト概要と全26構成スコアボード
- [`./REPORT_JA.md`](./REPORT_JA.md) / [`./REPORT_EN.md`](./REPORT_EN.md) / [`./REPORT_ZH.md`](./REPORT_ZH.md) / [`./REPORT_KO.md`](./REPORT_KO.md) — 4言語フル技術レポート
- [`./assets/`](./assets/) — 4言語×3種類の300-DPI 16:9 PNG図表 計12枚（`leaderboard_26models_{ja,en,zh,ko}.png`、`pareto_size_vs_score_{ja,en,zh,ko}.png`、`subject_comparison_{ja,en,zh,ko}.png`）および GitHub Social Preview 用カード [`social_preview_1280x640.png`](./assets/social_preview_1280x640.png)
- [`./data/master_26models_summary.json`](./data/master_26models_summary.json) — 26構成の完全集計JSON（設問別得点、Hugging FaceリポジトリID、CLI引数、RAM・速度推定式、較正統計）
- [`./data/scoreboard_26models.csv`](./data/scoreboard_26models.csv) — 全26構成および東大二次17大問のフラットCSVデータ
- [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md) — 2026年度大学入試センターおよび東京大学公式公開URLと配点換算手順
- [`./scripts/generate_charts.py`](./scripts/generate_charts.py) — `./data/master_26models_summary.json` から全4言語12枚の図表を再生成するスクリプト
- [`./scripts/model_configs.json`](./scripts/model_configs.json) / [`./scripts/run_eval_harness.py`](./scripts/run_eval_harness.py) — 再現用評価ハーネス（プロンプト、決定論的抽出器、字数計測器、ブラインド採点ビルダー）
- [`./upstream-notes/`](./upstream-notes/) — `ggml-org/llama.cpp` および `PrismML-Eng/Bonsai-demo` 向け再現可能バグ・性能検証レポート

### 公開データを検算する（Python 3.10以上）

モデルや問題文を用意せずに、全26構成の得点と[高速版](./scripts/run_eval_harness_v2_fast.py)の実行計画を確認できます。

```bash
python -m unittest discover -v
python scripts/run_eval_harness_v2_fast.py --dry-run-plan
```

推論には[問題データと実行環境](./data/README_EXAM_SOURCES.md#running-the-harness)が必要です。両版とも回答を保存します。共通テストの正誤判定と550点の集計は別作業です。高速版で `--grade-part-b` を付けた場合だけ、問題文・採点基準・匿名化した答案を Claude CLI に渡します。

### 4言語の図表12枚を再生成する

```bash
python -m pip install matplotlib numpy
python scripts/generate_charts.py
```

## よくある質問（FAQ）

### Q1. スマートフォン（iPhone / Android）で一番おすすめの無料ローカルLLMは？
RAM 12GB 以上の端末で標準アプリ（PocketPal AI）のまま動かすなら **`Qwen3.5-9B`（Q4_K_M、5.29 GiB、377.95点）** が最も扱いやすい本命です。MLX Swift や PrismML 版 `llama.cpp` が使える環境では、モバイル1位の **`Ternary-Bonsai-2.5-27B`（1.76-bit、5.58 GiB、387.58点）** が最高得点でした。

### Q2. RAM 8GB や 4〜6GB のスマートフォンではどのモデルが動きますか？
RAM 8GB 端末（iPhone 15 Pro / 16 等）では **`Qwen3.5-4B`（2.55 GiB、297.79点、共テ89.8%）** が総合1位、省メモリ理数重視なら `Ternary-Bonsai-2-9B`（1.86 GiB、291.76点）が有力です。RAM 4〜6GB 端末では **`Ternary-Bonsai-2-4B`（0.88 GiB、261.03点）** または設定不要の `Qwen3-1.7B`（1.03 GiB、170.69点）が動作します。

### Q3. PocketPal AI で Bonsai や Qwen3.5 が文字化け・反復・思考暴走するときの設定は？
Bonsai 系は標準の `min_p=0.05` で出力が崩壊するため必ず **`min_p=0, top_k=20`**（標準アプリは `llama.cpp >= b11556` と `Q2_0` 版）を指定します。Qwen3.5 の長文日本語反復には **`repeat_penalty=1.10`**、思考暴走による発熱防止には **`--reasoning-budget 3072`**（またはモバイル `max_tokens=2048〜4096`）が有効です。

### Q4. 採点の一貫性と著作権への配慮はどうなっていますか？
Wave 1 と Wave 2 の間は隠しアンカー3構成×17問（51ペア）の匿名ブラインド同時採点で較正し、**Pearson $r = 0.9905$、$\text{MAE} = 0.86$ 点/問** を確認済みです。試験問題の本文・図版は著作権保護のため一切収録していません。

---

### 著作権表示

コード、図表、および集計数値テーブルは [MIT License](./LICENSE) で公開する。2026年度大学入学共通テスト（大学入試センター）および2026年度東京大学入学試験の著作権保護対象となる問題本文・図版・公式冊子PDFは一切再配布していない。原典は [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md) 記載の公式URLより直接入手されたい。
