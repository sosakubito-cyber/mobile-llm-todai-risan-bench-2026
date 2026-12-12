# Official Public Sources for 2026 (令和8年度) Exam Papers

To respect copyright and prevent unauthorized redistribution of copyrighted reading passages and exam booklets, **this repository does not contain any raw exam questions, passage excerpts, model prompt payloads, or raw exam PDFs**.

The published CSV and JSON contain eight Part A subject percentages and 17 individual Part B scores per configuration. The exact Part A selection, original responses and frozen rubrics are not distributed. You can verify the published totals offline with `python -m unittest discover -v`.

## Running the harness

From the repository root, run `python scripts/run_eval_harness_v2_fast.py --dry-run-plan` to preview model groups and server arguments. Without weights, sizes and memory use are rough estimates. The default configuration lists 23 GGUF entries and three Ollama entries. The fast runner can use a local `<model-id>-Q4_K_M.gguf` for each Ollama entry.

For a local inference run, put the GGUF specified by [model_configs.json](../scripts/model_configs.json) in `models/`, install the corresponding llama-server binary, and prepare `private_exams/exam_suite.json`. This synthetic example uses one question per part.

```json
{
  "part_a": [{"id": "A1", "prompt": "What is 2 + 2?"}],
  "part_b": [{"id": "B1", "prompt": "Explain why 3 is odd.", "max_points": 2}]
}
```

```bash
python scripts/run_eval_harness.py --models qwen3.5-4b-think
python scripts/run_eval_harness_v2_fast.py --models qwen3.5-4b-think
```

The portable runner finishes Part A before Part B. The fast runner schedules both together. Both save answers to `runs/<model-id>.json` under their respective output directories (`results/` and `results_v2/`). Neither command generates the published scoreboard. Use [`extract_part_a_answer`](../scripts/run_eval_harness.py) with your own answer types and key for Part A.

Only the fast runner supports `--grade-part-b`. It requires a local `private_exams/rubrics.json` with a `part_b_rubrics` object keyed by question ID. This option sends questions, rubrics and anonymized answers to the Claude CLI, which may incur charges. Leave it off for local-only inference.

---

## 1. Part A: 2026 Common Test for University Admissions (令和8年度 大学入学共通テスト 本試験)

- **Administering Institution**: National Center for University Entrance Examinations (独立行政法人 大学入試センター / DNC)
- **Past Exam Questions & Official Answer Keys (令和8年度 試験の問題・正解)**:
  - https://www.dnc.ac.jp/kyotsu/kakomondai/r8/index.html
- **Exam Statistics & Subject Means (令和8年度 試験情報)**:
  - https://www.dnc.ac.jp/kyotsu/kako_shiken_jouhou/r8/index.html
- **Evaluation & Analysis Committee Reports (令和8年度 問題評価・分析委員会報告書)**:
  - https://www.dnc.ac.jp/kyotsu/hyouka/r8_hyouka/index.html

### Part A Benchmark Subset & Weighting (52 Text-Complete Items -> 1,000 Raw -> 110 Compressed)

Only items that are completely self-contained in text, formulas, and Markdown tables (without relying on audio tracks or visual figures) were included:

| Subject | Items | Raw Weight | Official 2026 National Mean | Notes |
|---|---:|---:|---:|---|
| English Reading (`kyotsu_reading`) | 8 | 200 | 62.81 / 100 | Listening excluded; Reading accuracy normalized to 200 |
| Mathematics I,A (`kyotsu_math1a`) | 6 | 100 | 47.20 / 100 | Deterministic exact tuple/number extraction |
| Mathematics II,B,C (`kyotsu_math2bc`) | 6 | 100 | 54.52 / 100 | Deterministic exact tuple/number extraction |
| Japanese / Kokugo (`kyotsu_kokugo`) | 8 | 200 | 116.37 / 200 | Modern kanji (2), modern prose (1), classical Kobun (2), Kanbun (3) |
| Physics (`kyotsu_physics`) | 6 | 100 | 45.55 / 100 | Text/equation self-contained items |
| Chemistry (`kyotsu_chemistry`) | 6 | 100 | 56.86 / 100 | Text/equation self-contained items |
| Public & Ethics (`kyotsu_koukyorinri`) | 6 | 100 | 64.24 / 100 | Choice items |
| Information I (`kyotsu_joho1`) | 6 | 100 | 56.59 / 100 | Choice, integer, and 4-digit hexadecimal items |
| **Total (Part A)** | **52** | **1,000** | **~565.0 / 1,000** | **Compressed to UTokyo Stage 1: `score_1000 * 110 / 1000`** |

---

## 2. Part B: 2026 University of Tokyo Second-Stage Entrance Exam (令和8年度 東京大学 前期日程 第2次学力試験)

- **Administering Institution**: The University of Tokyo (東京大学)
- **Past Exam Papers & Official Solutions Index (これまでの試験問題及び解答等の公表)**:
  - https://www.u-tokyo.ac.jp/ja/admissions/undergraduate/e01_04.html
- **2026 Second-Stage Exam Papers (令和8(2026)年度 第2次学力試験試験問題)**:
  - https://www.u-tokyo.ac.jp/ja/admissions/undergraduate/r8_exam.html
- **2026 Official "Intent of Questions & Answers" (令和8(2026)年度 解答等の公表)**:
  - https://www.u-tokyo.ac.jp/ja/admissions/undergraduate/e02_07_25.html

*(Note: Some copyrighted reading passages in Japanese and English are redacted on the university website per Japanese copyright law; PDFs are distributed without third-party literary excerpts where applicable.)*

### Part B Structure (17 Major Items -> 440 Points; Composite -> 550 Points)

| Subject | Question IDs | Points | Scope |
|---|---|---:|---|
| Science Mathematics (`todai_math`) | `T-MATH-1` .. `T-MATH-6` | 120 (20 x 6) | Full 6-problem Science Mathematics paper |
| English (`todai_english`) | `T-ENG-1A` (25), `T-ENG-2A` (30), `T-ENG-2B` (25), `T-ENG-4B` (40) | 120 | Written/translation/essay sections normalized to 120 (listening excluded) |
| Japanese / Kokugo (`todai_kokugo`) | `T-KOK-1` (40, Modern), `T-KOK-2` (20, Kobun), `T-KOK-3` (20, Kanbun) | 80 | Full 3-problem Science Kokugo paper |
| Physics (`todai_physics`) | `T-PHY-1` (30), `T-PHY-2` (30) | 60 | Text/equation self-contained problems normalized to 60 |
| Chemistry (`todai_chemistry`) | `T-CHM-1` (30), `T-CHM-2` (30) | 60 | Text/equation self-contained problems normalized to 60 |
| **Total (Part B)** | **17 items** | **440** | **Composite Score = Part A (/110) + Part B (/440) = /550** |

### Official 2026 University of Tokyo Cutoffs (550-Point Composite Scale)

The [University of Tokyo results published March 10, 2026](https://cdn.pr.u-tokyo.ac.jp/content/400281996.pdf) give the comparison values below, rounded to two decimal places. The first column describes students who cleared the first stage. The second describes successful applicants' composite scores.

| Benchmark | Stage 1 (/1,000) | Composite (/550) |
|---|---:|---:|
| Science III (理科三類) Top Score | 972 | **453.60** |
| Science III (理科三類) Admitted Mean | 864.83 | **377.79** |
| Science III (理科三類) Passing Minimum | 716 | **346.09** |
| Science II (理科二類) Passing Minimum | 767 | **305.00** |
| Science I (理科一類) Passing Minimum | 775 | **303.39** |
