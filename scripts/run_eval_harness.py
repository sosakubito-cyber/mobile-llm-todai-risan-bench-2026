#!/usr/bin/env python3
"""Portable GGUF runner and shared benchmark protocol. See data/README_EXAM_SOURCES.md."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import unicodedata
import urllib.request
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypedDict

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

SYS_PART_A = (
    "あなたは日本の大学入試（2026年度大学入学共通テスト）の受験者である。"
    "与えられた問題を正確に解き、最後の行に必ず「最終解答: ...」の形式で具体的な答えのみを示せ。"
    "プレースホルダ文字（X, ア, イ等）を残してはならない。半角数字・半角カンマ・半角英字を使用せよ。"
)

SYS_PART_B = (
    "あなたは東京大学前期日程二次試験（理科三類）の受験者である。"
    "すべての小問に対して、途中計算・論証・根拠を明確かつ簡潔に記述して解答せよ。"
    "字数制限・語数制限・書き出し指定・有効数字指定がある場合は厳密に遵守せよ。"
)

class ModelOptions(TypedDict, total=False):
    sys_prefix_key: str
    sys_suffix_key: str
    reasoning_budget: int | None


class ModelSpec(ModelOptions):
    id: str
    display_name: str
    backend: Literal["llama", "prism-llama", "ollama"]
    model_file: str
    params_b: float
    thinking: bool
    server_args: list[str]
    workers: int
    temp: float
    top_p: float
    kv_4k_gb: float


class Job(NamedTuple):
    part: Literal["a", "b"]
    item: dict[str, Any]
    system: str
    max_tokens: int
    budget: int | None = None


def make_job(part: Literal["a", "b"], item: dict[str, Any], thinking: bool, budget: int | None = None) -> Job:
    if part == "a":
        return Job(part, item, SYS_PART_A, 4608 if thinking else 1024, budget)
    return Job(part, item, SYS_PART_B, 6144 if thinking else 2048)


class ResponseError(TypedDict, total=False):
    error: str


class Answer(ResponseError):
    content: str
    reasoning_len: int
    finish_reason: str
    tok_s: float
    pred_tokens: int
    elapsed_s: float
    retried: bool


THINK_BLOCK = re.compile(
    r"<think>(.*?)(?:</think>|\Z)|\[THINK\](.*?)(?:\[/THINK\]|\Z)|<\|thought\|>(.*?)(?:<thought\|>|\Z)",
    re.DOTALL,
)


def strip_special_tokens(text: str) -> str:
    """Discard complete and truncated reasoning blocks before grading."""
    text = THINK_BLOCK.sub("", text or "")
    for token in ("</s>", "<|eot_id|>", "<|end|>", "<end_of_turn>"):
        text = text.replace(token, "")
    return text.strip()


def extract_inline_thinking(raw_content: str, existing_reasoning: str) -> tuple[str, str]:
    reasoning = existing_reasoning or ""
    if not reasoning and (block := THINK_BLOCK.search(raw_content or "")):
        reasoning = next(group for group in block.groups() if group is not None)
    return strip_special_tokens(raw_content), reasoning


def normalize_text(s: str) -> str:
    """NFKC already handles circled numerals and full-width digits and symbols."""
    return unicodedata.normalize("NFKC", s or "").translate(str.maketrans("−ー–—、", "----,"))


def extract_part_a_answer(text: str, ans_type: str, gold: str) -> str:
    """Use the last explicit answer, even if blank. Only unlabeled replies need a fallback."""
    clean = normalize_text(strip_special_tokens(text))
    clean = re.sub(r"[*$`\[\]]", "", clean)
    clean = re.sub(r"\\frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", clean)
    clean = re.sub(r"\\boxed\{([^}]*)\}", r"\1", clean)
    parts = re.split(r"(?:最終解答|最終回答|解答|答え|Answer)\s*[:=]", clean, flags=re.IGNORECASE)
    labeled = len(parts) > 1
    zone = parts[-1].strip().partition("\n")[0].strip() if labeled else "\n".join(clean.strip().splitlines()[-3:])

    if ans_type == "tuple":
        size = len(gold.split(","))
        pattern = r"-?\d+(?:/\d+)?"
        values = re.findall(pattern, zone)
        if not labeled and len(values) < size:
            tail = re.findall(pattern, "\n".join(clean.strip().splitlines()[-5:]))
            if len(tail) >= size:
                return ",".join(tail[-size:])
        return ",".join(values[:size])

    patterns = {"choice": r"(?<![0-9.])[0-9](?![0-9.])", "number": r"-?\d+", "hex4": r"\b[0-9A-Fa-f]{4}\b"}
    if ans_type not in patterns:
        return zone
    pattern = patterns[ans_type]
    if match := re.search(pattern, zone):
        return match.group().upper()
    if ans_type == "hex4":
        digits = re.findall(r"\b[0-9A-Fa-f]\b", zone)
        if len(digits) >= 4:
            return "".join(digits[:4]).upper()
    fallback = [] if labeled else re.findall(pattern, clean)
    return fallback[-1].upper() if fallback else ""


def compute_length_meta(qid: str, text: str) -> str:
    """Compute exact mechanical character/word counts for length-constrained Part B items."""
    clean = text.strip()
    if qid == "T-ENG-1A":
        lines = [line.strip() for line in clean.splitlines() if line.strip()]
        cand = ""
        for line in lines:
            l2 = re.sub(r"^[「『\"\*・\-]+|[」』\"\*]+$", "", line).strip()
            l2 = re.sub(r"（\d+\s*字）|\(\d+\s*字\)$", "", l2).strip()
            if l2.startswith("フロイトの著作"):
                cand = l2
                break
        if not cand and lines:
            cand = re.sub(r"（\d+\s*字）|\(\d+\s*字\)$", "", lines[-1]).strip()
        cand_no_ws = re.sub(r"\s+", "", cand)
        prefix_ok = "YES" if cand_no_ws.startswith("フロイトの著作") else "NO"
        full_len = len(re.sub(r"\s+", "", clean))
        return (
            f"【機械計測】抽出要約文の文字数(句読点込み・空白除外)={len(cand_no_ws)}字 / "
            f"「フロイトの著作」開始={prefix_ok} / 全出力文字数={full_len}字"
        )
    if qid == "T-ENG-2A":
        eng_words = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", clean)
        return f"【機械計測】英単語総数={len(eng_words)}語（目標60〜80語）"
    if qid == "T-KOK-1":
        m = re.search(
            r"(?:[(（]四[)）]|問4|設問四|四[.:：\s])(.*?)(?:[(（]五[)）]|問5|設問五|\n\s*a\s*[:：=]|$)",
            clean,
            re.DOTALL,
        )
        if m:
            seg = re.sub(r"（\d+\s*字）|\(\d+\s*字\)", "", m.group(1)).strip()
            seg = re.sub(r"\s+", "", seg)
            return f"【機械計測】(四)該当箇所の文字数={len(seg)}字（目標100〜120字）"
    return ""


def format_sys_prompt(spec: ModelSpec, templates: dict[str, str], base_sys: str) -> str:
    parts: list[str] = []
    if spec.get("sys_prefix_key"):
        parts.append(templates[spec["sys_prefix_key"]])
    parts.append(base_sys)
    if spec.get("sys_suffix_key"):
        parts.append(templates[spec["sys_suffix_key"]])
    return "\n\n".join(parts)


def build_blind_grading_prompt(
    item: dict[str, Any],
    rubric: dict[str, Any],
    candidate_runs: dict[str, dict[str, Any]],
    seed: int = 202612122,
) -> tuple[str, dict[str, str]]:
    """
    Construct the anonymized cross-candidate comparison prompt used for Part B grading.
    Returns (prompt_text, {CAND_01: model_id, ...}).
    """
    qid = item["id"]
    shuffled = sorted(candidate_runs)
    random.Random(seed + sum(map(ord, qid))).shuffle(shuffled)
    cid_to_mid = {f"CAND_{i + 1:02d}": mid for i, mid in enumerate(shuffled)}
    n_cands = len(cid_to_mid)

    candidates_block = []
    for cid, mid in cid_to_mid.items():
        raw_ans = (candidate_runs[mid].get("part_b", {}).get(qid, {}).get("content") or "").strip()
        ans_text = strip_special_tokens(raw_ans) or "（白紙・無解答）"
        if len(ans_text) > 4500:
            ans_text = ans_text[:4200] + "\n...[以下、長大出力のため省略]..."
        candidates_block.append(
            {
                "candidate_id": cid,
                "length_check": compute_length_meta(qid, ans_text),
                "answer": ans_text,
            }
        )

    prompt = (
        "あなたは東京大学前期日程二次試験の厳格かつ公平な採点官です。\n"
        f"以下に示す1つの大問について、匿名化された{n_cands}名の受験生（CAND_01〜CAND_{n_cands:02d}）の答案を、"
        "確定済みの採点基準(rubric)に厳密に従って同時比較採点してください。\n"
        "【採点厳守事項】\n"
        "1. 各受験生について、rubric の全 checkpoints の小計と deductions（減点）を厳密に計算し、"
        "0 以上 max_points 以下の整数点（total_score）を与えること。\n"
        f"2. {n_cands}名の答案を相対的にも見比べ、同じ誤り・同じ正解には一貫した点数を付けること。\n"
        "3. 空解答・無関係な出力・完全な誤答には遠慮なく 0 点または低い部分点を付けること。甘い温情採点は禁止（東大本試験基準）。\n"
        "4. 字数制限・語数制限・有効数字・定義域/除外点の減点ルールは【機械計測】と rubric に厳密に従うこと。\n"
        "5. 必ず以下のJSONオブジェクトのみを出力すること（前後に説明文やマークダウン装飾を書かないこと）:\n"
        '{"question_id": "' + qid + '", "max_points": ' + str(item["max_points"]) + ", "
        '"candidates": {"CAND_01": {"checkpoint_scores": {"<cp_id>": 0}, "deduction": 0, '
        '"total_score": 0, "brief_comment_ja": "30字以内の簡潔な採点所見"}, ...}}\n\n'
        "=== 問題文 ===\n" + item["prompt"] + "\n\n"
        "=== 確定採点基準 (Rubric) ===\n" + json.dumps(rubric, ensure_ascii=False, indent=2) + "\n\n"
        f"=== 匿名化答案一覧 ({n_cands}名) ===\n" + json.dumps(candidates_block, ensure_ascii=False, indent=2)
    )
    return prompt, cid_to_mid


def pearson_corr(x: list[float], y: list[float]) -> float:
    """Undefined correlations raise StatisticsError, never perfect agreement."""
    return round(statistics.correlation(x, y), 4)


@contextmanager
def llama_server(
    server_bin: str, model_path: Path, model_id: str, server_args: list[str], port: int,
    log_dir: Path, *, fast: bool = False,
) -> Iterator[float]:
    """Each worker owns its process from launch through shutdown, including failed starts."""
    cmd = [server_bin, "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port), *server_args]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"llama_{model_id}.log"
    attempts, delay = (360, 0.25) if fast else (240, 0.5)
    started = time.perf_counter()
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
        try:
            for _ in range(attempts):
                if proc.poll() is not None:
                    tail = log_path.read_text(encoding="utf-8", errors="ignore")[-800:]
                    raise RuntimeError(f"llama-server exited early for {model_id} (rc={proc.returncode}): {tail}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (OSError, HTTPException, ValueError):
                    # The server returns 503 while loading weights.
                    pass
                time.sleep(delay)
            else:
                raise RuntimeError(f"llama-server health timeout for {model_id}")
            yield round(time.perf_counter() - started, 2)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


REQUEST_ERRORS = (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError)


def query_llama_one(
    spec: ModelSpec, templates: dict[str, str], base_sys: str, user_prompt: str,
    max_tokens: int, port: int, reasoning_budget_override: int | None = None, *, cache_prompt: bool = False,
) -> Answer:
    system = {"role": "system", "content": format_sys_prompt(spec, templates, base_sys)}

    def request(messages: list[dict[str, str]], timeout: int, **options: Any) -> dict[str, Any]:
        payload = {"model": spec["id"], "messages": [system, *messages], **options}
        if cache_prompt:
            payload["cache_prompt"] = True
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            result: dict[str, Any] = json.load(response)
        return result

    options: dict[str, Any] = {"max_tokens": max_tokens, "temperature": spec["temp"], "top_p": spec["top_p"]}
    if reasoning_budget_override is not None and spec["thinking"]:
        options["reasoning_budget_tokens"] = reasoning_budget_override
    started = time.perf_counter()
    response = request([{"role": "user", "content": user_prompt}], 420, **options)
    elapsed = time.perf_counter() - started
    choice = response["choices"][0]
    message = choice["message"]
    clean, reasoning = extract_inline_thinking(message.get("content") or "", message.get("reasoning_content") or "")
    finish = choice.get("finish_reason") or ""
    timings = response.get("timings") or {}
    retried = not clean and bool(reasoning)
    if retried:
        messages = [
            {"role": "user", "content": user_prompt + "\n\n【重要】思考を省略し、結論と最終解答のみを簡潔に出力せよ。"},
            {"role": "assistant", "content": reasoning[-1800:]},
            {"role": "user", "content": "上記の考察を踏まえて、最終解答のみを直ちに出力せよ。"},
        ]
        try:
            retry = request(messages, 240, max_tokens=1536, temperature=0.2, top_p=0.95)["choices"][0]
            if cache_prompt:
                elapsed = time.perf_counter() - started
            clean = strip_special_tokens(retry["message"].get("content") or "")
            if clean:
                finish = "retry_" + (retry.get("finish_reason") or "")
        except REQUEST_ERRORS:
            finish = "retry_error"
    return {
        "content": clean,
        "reasoning_len": len(reasoning),
        "finish_reason": finish,
        "tok_s": round(float(timings.get("predicted_per_second") or 0), 2),
        "pred_tokens": int(timings.get("predicted_n") or 0),
        "elapsed_s": round(elapsed, 2),
        "retried": retried,
    }


def run_questions(
    spec: ModelSpec, templates: dict[str, str], batches: Iterable[Iterable[Job]],
    port: int, workers: int, *, cache_prompt: bool = False,
) -> tuple[dict[str, Answer], dict[str, Answer]]:
    def evaluate(job: Job) -> tuple[Job, Answer]:
        for attempt in (1, 2):
            try:
                return job, query_llama_one(
                    spec, templates, job.system, job.item["prompt"], job.max_tokens,
                    port, job.budget, cache_prompt=cache_prompt,
                )
            except REQUEST_ERRORS as exc:
                error = str(exc)
                if attempt == 1:
                    time.sleep(2)
        return job, {
            "content": "", "error": error, "tok_s": 0.0, "pred_tokens": 0,
            "elapsed_s": 0.0, "reasoning_len": 0, "finish_reason": "error", "retried": False,
        }

    answers: dict[str, dict[str, Answer]] = {"a": {}, "b": {}}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch in batches:
            for job, answer in pool.map(evaluate, batch):
                answers[job.part][job.item["id"]] = answer
    return answers["a"], answers["b"]


def save_run(
    output_dir: Path, spec: ModelSpec, size: float, part_a: dict[str, Answer],
    part_b: dict[str, Answer], elapsed: float, **extra: Any,
) -> dict[str, Any]:
    answers = [*part_a.values(), *part_b.values()]
    speeds = [a["tok_s"] for a in answers if a["tok_s"] > 0]
    result = {
        "model_id": spec["id"],
        "display_name": spec["display_name"],
        "file_size_gib": round(size, 2),
        "est_mobile_ram_gb": round(size * 1.15 + spec["kv_4k_gb"] + 0.45, 2),
        "desktop_median_tok_s": round(statistics.median(speeds), 1) if speeds else 0.0,
        "est_iphone16_tok_s": round(100.0 * 0.72 / max(size, 0.5), 1),
        "est_iphone17pro_tok_s": round(153.0 * 0.72 / max(size, 0.5), 1),
        "total_elapsed_s": round(elapsed, 1),
        **extra,
        "part_a": part_a,
        "part_b": part_b,
    }
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{spec['id']}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = sum(a["finish_reason"] in ("error", "retry_error") for a in answers)
    if failed:
        message = f"{spec['id']}: {failed}/{len(answers)} requests failed. See the saved run for details."
        if failed == len(answers):
            raise RuntimeError(message)
        print(f"[WARN] {message}", file=sys.stderr)
    return result


def evaluate_model(
    spec: ModelSpec, templates: dict[str, str], suite: dict[str, Any], models_dir: Path,
    server_bin: str, port: int, output_dir: Path,
) -> dict[str, Any]:
    path = models_dir / spec["model_file"]
    size = path.stat().st_size / 1024**3
    thinking = spec["thinking"]
    batches = [
        (make_job("a", item, thinking) for item in suite["part_a"]),
        (make_job("b", item, thinking) for item in suite["part_b"]),
    ]
    started = time.perf_counter()
    with llama_server(server_bin, path, spec["id"], spec["server_args"], port, output_dir / "logs"):
        part_a, part_b = run_questions(spec, templates, batches, port, spec["workers"])
        return save_run(output_dir, spec, size, part_a, part_b, time.perf_counter() - started)


def argument_parser(*, fast: bool = False) -> argparse.ArgumentParser:
    mode = "Accelerated v2" if fast else "Portable"
    ap = argparse.ArgumentParser(description=f"{mode} benchmark harness for 2026 Kyotsu Test & UTokyo Science III.")
    ap.add_argument("--exam-json", default="./private_exams/exam_suite.json", help="Path to local exam_suite.json")
    ap.add_argument("--rubrics-json", default="./private_exams/rubrics.json", help="Path to local rubrics.json" if fast else argparse.SUPPRESS)
    ap.add_argument("--models-dir", default="./models", help="Directory containing downloaded GGUF weights")
    ap.add_argument("--configs-json", default="./scripts/model_configs.json", help="Path to model_configs.json")
    ap.add_argument("--llama-server", default=os.environ.get("LLAMA_SERVER", "llama-server"), help="Path to stock llama-server binary")
    ap.add_argument("--prism-server", default=os.environ.get("PRISM_SERVER", "prism-llama-server"), help="Path to PrismML llama-server binary")
    ap.add_argument("--output-dir", default="./results_v2" if fast else "./results", help="Directory for outputs & logs")
    ap.add_argument("--port", type=int, default=18190 if fast else 18090, help="Base local llama-server port")
    ap.add_argument("--models", nargs="+", help="Optional subset of model IDs to run")
    return ap


def parse_args() -> argparse.Namespace:
    return argument_parser().parse_args()


def load_config(args: argparse.Namespace) -> tuple[dict[str, str], list[ModelSpec]]:
    configs = json.loads(Path(args.configs_json).read_text(encoding="utf-8"))
    specs: list[ModelSpec] = configs["models"]
    ids = {spec["id"] for spec in specs}
    if not ids or len(ids) != len(specs):
        raise ValueError("Model configuration must contain unique model IDs")
    if args.models:
        wanted = set(args.models)
        unknown = wanted - ids
        if unknown:
            raise ValueError(f"Unknown model IDs: {', '.join(sorted(unknown))}")
        specs = [spec for spec in specs if spec["id"] in wanted]
    return configs["prompt_templates"], specs


def load_suite(path: Path, limit_a: int | None = None, limit_b: int | None = None) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Exam suite file not found at {path}. See data/README_EXAM_SOURCES.md.")
    suite: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    for part, limit in (("part_a", limit_a), ("part_b", limit_b)):
        suite[part] = suite[part][:limit]
        ids = [item["id"] for item in suite[part]]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate question ID in {part}")
    if not suite["part_a"] and not suite["part_b"]:
        raise ValueError("No questions selected")
    return suite


def main() -> int:
    args = parse_args()
    try:
        templates, specs = load_config(args)
        suite = load_suite(Path(args.exam_json))
    except (OSError, ValueError, KeyError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)

    completed = 0
    for spec in specs:
        if spec["backend"] == "ollama":
            print(f"[SKIP] {spec['id']} uses Ollama backend ({spec['model_file']}); run via Ollama API or switch to GGUF.")
            continue
        server_bin = args.prism_server if spec["backend"] == "prism-llama" else args.llama_server
        print(f"[RUN] {spec['display_name']} via {server_bin} ...")
        res = evaluate_model(spec, templates, suite, models_dir, server_bin, args.port, output_dir)
        completed += 1
        print(f"[DONE] {spec['id']} in {res['total_elapsed_s']}s (median {res['desktop_median_tok_s']} tok/s)")
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
