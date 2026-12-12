> 🌐 **Language / 言語 / 语言 / 언어**: [日本語](./README.md) | [English](./README_EN.md) | [简体中文](./README_ZH.md) | [한국어](./README_KO.md)
> 📄 **Full Technical Report**: [日本語レポート](./REPORT_JA.md) | [English Report](./REPORT_EN.md) | [中文完整报告](./REPORT_ZH.md) | [한국어 전체 보고서](./REPORT_KO.md)

# Mobile LLM Todai Risan Bench 2026 — 스마트폰용 LLM 25개 구성과 PC 1개 구성으로 2026학년도 일본 대학 입시 평가

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Languages](https://img.shields.io/badge/Docs-JA%20%7C%20EN%20%7C%20%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87%20%7C%20%ED%95%9C%EA%B5%AD%EC%96%B4-violet.svg)](#)
[![Models](https://img.shields.io/badge/Models-26%20Configs%20(25%20Mobile%20%2B%201%20PC)-indigo.svg)](./data/scoreboard_26models.csv)
[![Exam Year](https://img.shields.io/badge/Exam-2026%20Kyotsu%20%26%20UTokyo%20Risan-teal.svg)](./data/README_EXAM_SOURCES.md)
[![Calibration](https://img.shields.io/badge/Anchor%20Calibration-r%3D0.9905%20(MAE%200.86)-emerald.svg)](./data/master_26models_summary.json)

**로컬 LLM 26개 구성으로 2026학년도 대학입학공통테스트 52문항과 도쿄대 본고사 17대문항을 풀어 봤습니다.** 스마트폰용 모델 중 `Ternary-Bonsai-2.5-27B`(5.58 GiB, 387.58점)와 `Qwen3.5-9B`(5.29 GiB, 377.95점)가 550점 환산 기준 [이과3류 합격자 평균 377.79점](./data/README_EXAM_SOURCES.md#official-2026-university-of-tokyo-cutoffs-550-point-composite-scale)을 넘었습니다.

2026년 12월 12일 추론에는 **RTX 5090**을 사용했습니다. 스마트폰용 25개 구성의 모델 크기는 0.40–5.58 GiB이고 PC 비교 모델은 25.91 GiB입니다. 스마트폰 메모리 사용량과 속도는 추정치입니다. 그림이나 음성 없이 풀 수 있는 문항을 골라 환산했으므로 실제 합격 여부를 판단할 수 없습니다. 시험 지문과 모델의 원본 응답은 공개하지 않습니다.

> 📖 **한국어 기술 보고서(채점 일관성, 과목별 결과, 실험의 한계)**: [`./REPORT_KO.md`](./REPORT_KO.md)

![전체 26개 구성 도쿄대학 이과3류 종합 벤치마크](./assets/leaderboard_26models_ko.png)

---

## 5가지 핵심 발견

1. **스마트폰 메모리 대역에서 도쿄대학 이과3류(의학부) 합격자 평균점 돌파**: 삼진 양자화 (1.76-bit Ternary)를 적용한 `Ternary-Bonsai-2.5-27B`(`PTQ1_0`, 5.58 GiB, 추정 RAM 7.52 GB)가 **387.58 / 550점**으로 모바일 25개 구성 중 1위를 기록했으며, 도쿄대 영어(**103 / 120**)와 한문(**20 / 20 만점**)에서는 25.91 GiB `Q8_0` PC 앵커마저 상회하였다. 표준 4-bit 양자화 모델 `Qwen3.5-9B`(`Q4_K_M`, 5.29 GiB, 추정 RAM 7.03 GB) 역시 **377.95 / 550점**으로 대학입학공통테스트(**90.9%**)와 도쿄대 과학(**78 / 120**) 모바일 1위에 오르며 합격자 평균점 (377.79)을 넘어섰다.
2. **1 GiB 미만 초경량 삼진 모델이 4-bit 8B 모델을 역전**: GGUF 용량 `0.88 GiB`(추정 RAM 1.72 GB)의 `Ternary-Bonsai-2-4B`가 **261.03 / 550점**(대학입학공통테스트 80.0%, 물리·화학 각 100%)을 기록해, 약 5.5배 용량의 기존 4-bit 8B 모델 `Qwen3-8B`(4.87 GiB, 256.01점)를 앞질렀다. 표준 8GB 스마트폰용 `Ternary-Bonsai-2-9B`(1.86 GiB)도 **291.76 / 550점**에 도달하여 동급 용량의 3B `Q4_K_M` 모델(`SmolLM3-3B` 189.91점, `Ministral-3-3B` 185.59점)을 100점 이상 따돌렸다.
3. **1.76-bit 삼진 양자화와 1-bit 이진 양자화의 120점 격차 및 4B 임계 하한**: 동일한 27B 파라미터 계열 내에서도 `1.76-bit PTQ1_0`(387.58점)과 `1.125-bit Q1_0` 이진 모델(267.81점) 사이에는 **+119.77점**의 큰 격차가 발생하여, 정밀한 한자 표기와 장문 서술 번역이 요구되는 과제에서는 1.76-bit 삼진 양자화가 실용 기준선임을 확인하였다. 반면 `0.40 GiB`의 `Ternary-Bonsai-2-2B`(116.84점)는 도쿄대 국어 1 / 80점, 공통 수학 IA 0%에 그쳐 4B 이상이 삼진 압축의 실질적 하한선으로 나타났다.
4. **일본 특화 8B 모델의 서술 강점과 공통 병목인 고전 일본어(고문 『사고로모 이야기』)**: `Qwen3-Swallow-8B-RL-v0.2`(281.73점)는 기반 `Qwen3-8B` 대비 +25.72점 향상되었으며(수학 IA 100%, 한문 19/20), 프롬 스크래치로 학습된 `LLM-jp-4.1-8B-Thinking`(265.14점)은 70–80자 엄격 분량 제한이 걸린 도쿄대 영어 1A 요약에서 **22 / 25점(전체 26개 구성 단독 1위)**, 사고형 모바일 모델 중 고문 1위(4/20점)를 달성하였다. 한편 도쿄대 국어 제2문 **고전 일본어(고문 『사고로모 이야기』)**에서는 모바일 25개 구성 중 22개가 0–2 / 20점에 머물러 전 모델 공통의 최대 병목으로 확인되었다.
5. **모바일 실전 운용에서 사고 토큰 예산 (--reasoning-budget) 제어의 필수성**: `--reasoning-budget`이 없는 Ollama 경로의 `Qwen3-8B`(본고사 8/17문항 출력 소진)와 `DeepSeek-R1-8B`(공통테스트 26/52문항, 본고사 10/17문항 소진), 그리고 `phi3` 템플릿에서 예산이 우회된 `Phi-4-mini-reasoning`(39/69문항 `<think>` 미종결 중단)은 대규모 실점으로 이어졌다. 온디바이스 추론에서는 사고 토큰 예산, 장문 반복 억제(`repeat_penalty=1.10`), Bonsai 전용 샘플러(`min_p=0, top_k=20`) 적용이 필수적이다.

![모델 용량 vs 도쿄대학 이과3류 종합점 파레토 최적 프런티어](./assets/pareto_size_vs_score_ko.png)

---

## 전체 26개 구성 종합 스코어보드 (도쿄대학 이과3류 550점 환산 기준)

> **산출 정의**: 추정 스마트폰 RAM(GB) $= \text{GGUF 용량(GiB)} \times 1.15 + \text{4K 컨텍스트 KV 캐시} + 0.45\text{ GB}$. Wave 1과 Wave 2 간 3개 비공개 앵커(총 51쌍)를 활용한 익명 블라인드 동시 채점 교정은 **Pearson $r = 0.9905$**, 문항당 **$\text{MAE} = 0.86$점**을 기록하였다. 공통테스트 8과목의 득점률과 본고사 17대문항별 점수는 [`./data/scoreboard_26models.csv`](./data/scoreboard_26models.csv) 및 [`./REPORT_KO.md`](./REPORT_KO.md)를 참고할 수 있다.

| 순위 | Wave | Tier | 모델명 (양자화 / 모드) | GGUF 용량 | 추정 RAM | 공통테스트 (/110) | 수학 (/120) | 영어 (/120) | 국어 (/80) | 과학 (/120) | 본고사 (/440) | **종합 (/550)** | 5090 실측 / iP17Pro 추정 (tok/s) |
|---:|:---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | W1 | D0 | `Inkling-2-Mini-pi-adapted` (Q8_0, PC 기준) | 25.91 GiB | 32.05 GB | 93.7% (103.09) | 91 | 95 | 62 | 81 | 329 | **432.09** | 57.6 / — |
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
| **17** | W2 | S3 | `LFM2.5-8B-A1B` (Q4_K_M, MoE 1.5B 활성) | 4.80 GiB | 6.22 GB | 53.4% (58.71) | 6 | 79 | 18 | 3 | 106 | **164.71** | 199.7 / 22.9 |
| **18** | W1 | S3 | `DeepSeek-R1-8B` (Ollama Q4_K_M) | 4.87 GiB | 6.60 GB | 59.3% (65.24) | 3 | 58 | 23 | 2 | 86 | **151.24** | 178.9 / 22.6 |
| **19** | W2 | S1 | `Qwen3.5-2B` (Q4_K_M, /think) | 1.19 GiB | 2.02 GB | 55.7% (61.25) | 4 | 50 | 13 | 20 | 87 | **148.25** | 231.3 / 92.3 |
| **20** | W1 | S2 | `Sarashina2.2-3B-Instruct` (Q4_K_M, 일본어 특화) | 1.92 GiB | 3.01 GB | 43.3% (47.60) | 2 | 53 | 38 | 6 | 99 | **146.60** | 5.6 / 57.2 |
| **21** | W1 | S2 | `Gemma-3-4B-IT` (Q4_K_M) | 2.32 GiB | 3.57 GB | 34.2% (37.67) | 3 | 59 | 25 | 4 | 91 | **128.67** | 153.0 / 47.5 |
| **22** | W2 | S1 | `Ternary-Bonsai-2-2B` (PTQ1_0 1.83b) | 0.40 GiB | 1.06 GB | 54.4% (59.84) | 4 | 41 | 1 | 11 | 57 | **116.84** | 355.6 / 220.3 |
| **23** | W1 | S3 | `Llama-3.1-8B-Instruct` (Ollama Q4_K_M) | 4.58 GiB | 6.27 GB | 36.0% (39.57) | 0 | 63 | 8 | 4 | 75 | **114.57** | 203.8 / 24.0 |
| **24** | W1 | S2 | `Phi-4-mini-instruct` (Q4_K_M) | 2.32 GiB | 3.47 GB | 35.7% (39.25) | 0 | 43 | 14 | 6 | 63 | **102.25** | 192.8 / 47.5 |
| **25** | W2 | S2 | `Phi-4-mini-reasoning` (Q4_K_M) | 2.32 GiB | 3.47 GB | 36.9% (40.55) | 7 | 17 | 10 | 0 | 34 | **74.55** | 166.6 / 47.5 |

![대표 9개 모델 과목별 역량 프로필](./assets/subject_comparison_ko.png)

---

## 스마트폰 실기기 권장 배포 설정 (`PocketPal AI` / `llama.cpp` / `PrismML`)

- **표준 4-bit (`PocketPal AI` 등)**: 12GB+ 단말기는 `Qwen3.5-9B-Q4_K_M.gguf`, 6–8GB 단말기는 `Qwen3.5-4B-Q4_K_M.gguf`를 권장한다. `n_ctx=4096–8192`, `n_gpu_layers` 최대치, 사고 모드 `temperature=0.6, top_p=0.95`, **`repeat_penalty=1.10`**(장문 서술 반복 붕괴 방지), 그리고 사고 토큰 예산 (`--reasoning-budget 3072` 상당)을 설정한다.
- **PrismML `Bonsai` 계열**: Apple Silicon / iOS에서는 `PrismML-Eng/mlx-swift`용 `mlx-2bit` 또는 `PrismML-Eng/llama.cpp`용 `PTQ1_0` / `PQ2_0`를 사용한다. 표준 `llama.cpp` 기반 앱(**build `b11556` 이상 필수**, 블록 단위 Hadamard 직교 회전 지원 필요)에서는 **`Q2_0`** 파일을 선택하고 샘플러에서 반드시 **`min_p=0, top_k=20`**을 지정해야 한다(기본 `min_p=0.05` 유지 시 출력 품질이 급격히 저하됨).

---

## 저장소 구성

- [`./README.md`](./README.md) / [`./README_EN.md`](./README_EN.md) / [`./README_ZH.md`](./README_ZH.md) / [`./README_KO.md`](./README_KO.md) — 4개 언어 프로젝트 개요 및 26개 구성 스코어보드
- [`./REPORT_JA.md`](./REPORT_JA.md) / [`./REPORT_EN.md`](./REPORT_EN.md) / [`./REPORT_ZH.md`](./REPORT_ZH.md) / [`./REPORT_KO.md`](./REPORT_KO.md) — 4개 언어 전체 기술 보고서
- [`./assets/`](./assets/) — 4개 언어 × 3종 총 12개 300-DPI 16:9 PNG 차트 (`leaderboard_26models_{ja,en,zh,ko}.png`, `pareto_size_vs_score_{ja,en,zh,ko}.png`, `subject_comparison_{ja,en,zh,ko}.png`)
- [`./data/master_26models_summary.json`](./data/master_26models_summary.json) — 26개 모델 정제 집계 JSON(문항별 점수, Hugging Face 저장소 ID, CLI 플래그, RAM·속도 추정식, 교정 통계 포함)
- [`./data/scoreboard_26models.csv`](./data/scoreboard_26models.csv) — 전체 26개 모델 및 도쿄대 본고사 17대문항 CSV 표
- [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md) — 2026학년도 대학입시센터(DNC) 및 도쿄대학 공식 공개 원문 URL과 배점 환산 기준
- [`./scripts/generate_charts.py`](./scripts/generate_charts.py) — `./data/master_26models_summary.json`으로부터 4개 언어 12개 차트를 재생성하는 스크립트
- [`./scripts/model_configs.json`](./scripts/model_configs.json) 및 [`./scripts/run_eval_harness.py`](./scripts/run_eval_harness.py) — 이식 가능한 평가 하네스 템플릿(프롬프트, 결정론적 답안 추출기, 분량 계측기, 블라인드 채점 프롬프트 생성기)
- [`./upstream-notes/`](./upstream-notes/) — `ggml-org/llama.cpp`(`Phi-4-mini-reasoning` 예산 우회, `Sarashina2.2-3B` CUDA 처리량 저하) 및 `PrismML-Eng/Bonsai-demo` 관련 업스트림 재현 리포트

### 공개 점수 검산하기(Python 3.10 이상)

모델과 시험 문제 없이도 전체 26개 구성의 총점을 확인하고 [고속 버전](./scripts/run_eval_harness_v2_fast.py)의 실행 계획을 볼 수 있습니다.

```bash
python -m unittest discover -v
python scripts/run_eval_harness_v2_fast.py --dry-run-plan
```

두 버전 모두 [로컬 입력 파일](./data/README_EXAM_SOURCES.md#running-the-harness)이 필요하며 응답을 저장합니다. 공통테스트 채점과 총점 계산은 별도 작업입니다. 고속 버전에서 `--grade-part-b`를 지정할 때만 문제와 채점 기준, 익명 답안을 Claude CLI에 전달합니다.

### 4개 언어의 차트 12개 다시 생성하기

```bash
python -m pip install matplotlib numpy
python scripts/generate_charts.py
```

### 저작권 고지

본 저장소의 코드, 차트 및 집계 수치 데이터는 [MIT License](./LICENSE)로 공개된다. 2026학년도 대학입학공통테스트(대학입시센터) 및 2026학년도 도쿄대학 입학시험의 저작권 보호 대상 지문·도판·공식 문제지 PDF는 재배포하지 않으며, 원문은 [`./data/README_EXAM_SOURCES.md`](./data/README_EXAM_SOURCES.md)에 안내된 공식 URL에서 직접 내려받을 수 있다.
