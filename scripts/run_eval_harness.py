#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Portable Evaluation Harness Template for 2026 Kyotsu Test & UTokyo Science III Benchmark.

This script reproduces the exact inference client, deterministic Part A parser,
automated length verifier for Part B constrained questions, and blind shuffled
rubric-grading protocol used across all 26 models, without redistributing any
copyrighted exam texts or containing machine-specific local paths.

Usage example:
  python scripts/run_eval_harness.py \
      --exam-json ./private_exams/exam_suite.json \
      --rubrics-json ./private_exams/rubrics.json \
      --models-dir ./models \
      --configs-json ./scripts/model_configs.json \
      --llama-server llama-server \
      --prism-server ./bin/prism-llama-server \
      --output-dir ./results
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any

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

CIRCLED_MAP = {
    "⓪": "0", "①": "1", "②": "2", "③": "3", "④": "4",
    "⑤": "5", "⑥": "6", "⑦": "7", "⑧": "8", "⑨": "9",
}


def strip_special_tokens(text: str) -> str:
    """Remove inline thinking blocks and residual chat-template end tokens."""
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"\[THINK\].*?\[/THINK\]", "", text, flags=re.S)
    text = re.sub(r"<\|thought\|>.*?<thought\|>", "", text, flags=re.S)
    for tok in ("</s>", "<|eot_id|>", "<|end|>", "<end_of_turn>"):
        text = text.replace(tok, "")
    return text.strip()


def extract_inline_thinking(raw_content: str, existing_reasoning: str) -> tuple[str, str]:
    """Handle models (e.g. Phi-4-mini-reasoning) emitting <think> or [THINK] inline."""
    reasoning = existing_reasoning or ""
    clean_source = raw_content or ""
    m_th = re.search(r"<think>(.*?)</think>", clean_source, flags=re.S)
    if m_th and not reasoning:
        reasoning = m_th.group(1)
    m_mi = re.search(r"\[THINK\](.*?)\[/THINK\]", clean_source, flags=re.S)
    if m_mi and not reasoning:
        reasoning = m_mi.group(1)
    clean = strip_special_tokens(clean_source)
    if "<think>" in clean and "</think>" not in clean:
        reasoning = reasoning or clean.split("<think>", 1)[1]
        clean = clean.split("<think>", 1)[0].strip()
    if "[THINK]" in clean and "[/THINK]" not in clean:
        reasoning = reasoning or clean.split("[THINK]", 1)[1]
        clean = clean.split("[THINK]", 1)[0].strip()
    return clean, reasoning


def normalize_text(s: str) -> str:
    """Normalize Japanese full-width digits, symbols, and circled numerals for Part A."""
    s = unicodedata.normalize("NFKC", s or "")
    for k, v in CIRCLED_MAP.items():
        s = s.replace(k, v)
    s = s.replace("−", "-").replace("ー", "-").replace("–", "-").replace("—", "-")
    s = s.replace("、", ",").replace("，", ",").replace("：", ":").replace("／", "/")
    return s


def extract_part_a_answer(text: str, ans_type: str, gold: str) -> str:
    """Deterministically extract final Part A answer from model output."""
    s = normalize_text(text)
    s_clean = re.sub(r"[*`\[\]]", "", s)
    s_clean = re.sub(r"\\boxed\{([^}]*)\}", r"\1", s_clean)
    s_clean = re.sub(r"\\frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s_clean)
    s_clean = s_clean.replace("$", "")

    matches = list(re.finditer(r"(?:最終解答|最終回答|解答|答え|Answer)\s*[:：=]\s*([^\n]+)", s_clean, re.I))
    cand_zone = matches[-1].group(1).strip() if matches else "\n".join(s_clean.strip().splitlines()[-3:])

    if ans_type == "choice":
        m = re.search(r"(?<![0-9.])([0-9])(?![0-9.])", cand_zone)
        if m:
            return m.group(1)
        m2 = re.findall(r"(?<![0-9.])([0-9])(?![0-9.])", s_clean)
        return m2[-1] if m2 else ""

    if ans_type == "number":
        m = re.search(r"-?\d+", cand_zone)
        if m:
            return m.group(0)
        m2 = re.findall(r"-?\d+", s_clean)
        return m2[-1] if m2 else ""

    if ans_type == "hex4":
        m = re.search(r"\b([0-9A-Fa-f]{4})\b", cand_zone)
        if m:
            return m.group(1).upper()
        toks = re.findall(r"\b([0-9A-Fa-f])\b", cand_zone)
        if len(toks) >= 4:
            return "".join(toks[:4]).upper()
        m2 = re.findall(r"\b([0-9A-Fa-f]{4})\b", s_clean)
        return m2[-1].upper() if m2 else ""

    if ans_type == "tuple":
        n_expected = len(gold.split(","))
        toks = re.findall(r"-?\d+/\d+|-?\d+", cand_zone)
        if len(toks) == n_expected:
            return ",".join(toks)
        if len(toks) > n_expected:
            return ",".join(toks[:n_expected])
        tail = "\n".join(s_clean.strip().splitlines()[-5:])
        toks2 = re.findall(r"-?\d+/\d+|-?\d+", tail)
        if len(toks2) >= n_expected:
            return ",".join(toks2[-n_expected:])
        return ",".join(toks)

    return cand_zone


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
            re.S,
        )
        if m:
            seg = re.sub(r"（\d+\s*字）|\(\d+\s*字\)", "", m.group(1)).strip()
            seg = re.sub(r"\s+", "", seg)
            return f"【機械計測】(四)該当箇所の文字数={len(seg)}字（目標100〜120字）"
    return ""


def format_sys_prompt(spec: dict[str, Any], templates: dict[str, str], base_sys: str) -> str:
    parts = []
    if spec.get("sys_prefix_key"):
        parts.append(templates[spec["sys_prefix_key"]])
    parts.append(base_sys)
    if spec.get("sys_suffix_key"):
        parts.append(templates[spec["sys_suffix_key"]])
    return "\n\n".join(parts)


def start_llama_server(
    server_bin: str, model_path: Path, spec: dict[str, Any], port: int, log_dir: Path
) -> tuple[subprocess.Popen[bytes], Any]:
    cmd = [server_bin, "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port)] + spec["server_args"]
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"llama_{spec['id']}.log"
    log_f = open(log_path, "wb")
    kwargs: dict[str, Any] = {"stdout": log_f, "stderr": subprocess.STDOUT}
    if CREATE_NO_WINDOW:
        kwargs["creationflags"] = CREATE_NO_WINDOW
    proc = subprocess.Popen(cmd, **kwargs)
    for _ in range(240):
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-600:]
            raise RuntimeError(f"llama-server exited early for {spec['id']} (rc={proc.returncode}): {tail}")
        try:
            h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read())
            if h.get("status") == "ok":
                return proc, log_f
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    log_f.close()
    raise RuntimeError(f"llama-server health timeout for {spec['id']}")


def stop_llama_server(proc: subprocess.Popen[bytes] | None, log_f: Any | None) -> None:
    if proc is not None:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
    if log_f is not None:
        try:
            log_f.close()
        except Exception:
            pass
    time.sleep(1.5)


def query_llama_one(
    spec: dict[str, Any], templates: dict[str, str], base_sys: str, user_prompt: str, max_tokens: int, port: int
) -> dict[str, Any]:
    sys_prompt = format_sys_prompt(spec, templates, base_sys)
    payload = {
        "model": spec["id"],
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": spec["temp"],
        "top_p": spec["top_p"],
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=420) as r:
        resp = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    choice = resp["choices"][0]
    msg = choice["message"]
    raw_content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    finish = choice.get("finish_reason") or ""
    timings = resp.get("timings") or {}
    tps = float(timings.get("predicted_per_second") or 0.0)
    pred_n = int(timings.get("predicted_n") or 0)

    clean, reasoning = extract_inline_thinking(raw_content, reasoning)
    retried = False
    if not clean and reasoning:
        retried = True
        retry_payload = {
            "model": spec["id"],
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt + "\n\n【重要】思考を省略し、結論と最終解答のみを簡潔に出力せよ。"},
                {"role": "assistant", "content": reasoning[-1800:]},
                {"role": "user", "content": "上記の考察を踏まえて、最終解答のみを直ちに出力せよ。"},
            ],
            "max_tokens": 1536,
            "temperature": 0.2,
            "top_p": 0.95,
        }
        try:
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(retry_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2, timeout=240) as r2:
                resp2 = json.loads(r2.read().decode("utf-8"))
            raw2 = resp2["choices"][0]["message"].get("content") or ""
            clean2, _ = extract_inline_thinking(raw2, "")
            if clean2:
                clean = clean2
                finish = "retry_" + (resp2["choices"][0].get("finish_reason") or "")
        except Exception:
            pass
    if not clean and reasoning:
        clean = reasoning[-1500:].strip()
    return {
        "content": clean,
        "reasoning_len": len(reasoning),
        "finish_reason": finish,
        "tok_s": round(tps, 2),
        "pred_tokens": pred_n,
        "elapsed_s": round(dt, 2),
        "retried": retried,
    }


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
    mids = sorted(candidate_runs.keys())
    rng = random.Random(seed + sum(ord(c) for c in qid))
    shuffled = list(mids)
    rng.shuffle(shuffled)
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
    if len(x) < 2:
        return 1.0
    mx, my = statistics.mean(x), statistics.mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return round(num / den, 4) if den > 0 else 1.0


def evaluate_model(
    spec: dict[str, Any],
    templates: dict[str, str],
    suite: dict[str, Any],
    models_dir: Path,
    server_bin: str,
    port: int,
    output_dir: Path,
) -> dict[str, Any]:
    model_path = models_dir / spec["model_file"]
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    fsize = model_path.stat().st_size
    fsize_gib = fsize / (1024**3)
    est_mobile_ram_gb = round(fsize_gib * 1.15 + spec["kv_4k_gb"] + 0.45, 2)

    proc = log_f = None
    t_start = time.time()
    try:
        proc, log_f = start_llama_server(server_bin, model_path, spec, port, output_dir / "logs")
        max_a = 4608 if spec["thinking"] else 1024
        max_b = 6144 if spec["thinking"] else 2048
        res_a: dict[str, Any] = {}
        res_b: dict[str, Any] = {}

        def eval_item(item: dict[str, Any], sys_p: str, mt: int) -> tuple[str, dict[str, Any]]:
            for attempt in range(2):
                try:
                    return item["id"], query_llama_one(spec, templates, sys_p, item["prompt"], mt, port)
                except Exception as exc:
                    if attempt == 1:
                        return item["id"], {
                            "content": "", "error": str(exc), "tok_s": 0.0,
                            "pred_tokens": 0, "elapsed_s": 0.0, "reasoning_len": 0,
                            "finish_reason": "error", "retried": False,
                        }
                    time.sleep(2.0)
            raise RuntimeError("unreachable")

        with concurrent.futures.ThreadPoolExecutor(max_workers=spec["workers"]) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(eval_item, it, SYS_PART_A, max_a) for it in suite["part_a"]]):
                qid, ans = fut.result()
                res_a[qid] = ans

        with concurrent.futures.ThreadPoolExecutor(max_workers=spec["workers"]) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(eval_item, it, SYS_PART_B, max_b) for it in suite["part_b"]]):
                qid, ans = fut.result()
                res_b[qid] = ans

        all_tps = [v["tok_s"] for v in list(res_a.values()) + list(res_b.values()) if v.get("tok_s", 0) > 0]
        med_tps = round(statistics.median(all_tps), 1) if all_tps else 0.0
        out_obj = {
            "model_id": spec["id"],
            "display_name": spec["display_name"],
            "file_size_gib": round(fsize_gib, 2),
            "est_mobile_ram_gb": est_mobile_ram_gb,
            "desktop_median_tok_s": med_tps,
            "est_iphone16_tok_s": round((100.0 * 0.72) / max(fsize_gib, 0.5), 1),
            "est_iphone17pro_tok_s": round((153.0 * 0.72) / max(fsize_gib, 0.5), 1),
            "total_elapsed_s": round(time.time() - t_start, 1),
            "part_a": res_a,
            "part_b": res_b,
        }
        runs_dir = output_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        (runs_dir / f"{spec['id']}.json").write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        return out_obj
    finally:
        stop_llama_server(proc, log_f)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Portable benchmark harness for 2026 Kyotsu Test & UTokyo Science III.")
    ap.add_argument("--exam-json", default="./private_exams/exam_suite.json", help="Path to local exam_suite.json")
    ap.add_argument("--rubrics-json", default="./private_exams/rubrics.json", help="Path to local rubrics.json")
    ap.add_argument("--models-dir", default="./models", help="Directory containing downloaded GGUF weights")
    ap.add_argument("--configs-json", default="./scripts/model_configs.json", help="Path to model_configs.json")
    ap.add_argument("--llama-server", default=os.environ.get("LLAMA_SERVER", "llama-server"), help="Path to stock llama-server binary")
    ap.add_argument("--prism-server", default=os.environ.get("PRISM_SERVER", "prism-llama-server"), help="Path to PrismML llama-server binary")
    ap.add_argument("--output-dir", default="./results", help="Directory for inference outputs")
    ap.add_argument("--port", type=int, default=18090, help="Local llama-server HTTP port")
    ap.add_argument("--models", nargs="*", help="Optional subset of model IDs to run")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    configs = json.loads(Path(args.configs_json).read_text(encoding="utf-8"))
    templates = configs["prompt_templates"]
    specs = configs["models"]
    if args.models:
        wanted = set(args.models)
        specs = [s for s in specs if s["id"] in wanted]

    exam_path = Path(args.exam_json)
    if not exam_path.exists():
        print(
            f"[INFO] Exam suite file not found at {exam_path}. "
            "See data/README_EXAM_SOURCES.md to obtain official 2026 DNC/UTokyo exam PDFs.",
            file=sys.stderr,
        )
        return 1

    suite = json.loads(exam_path.read_text(encoding="utf-8"))
    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)

    for spec in specs:
        if spec["backend"] == "ollama":
            print(f"[SKIP] {spec['id']} uses Ollama backend ({spec['model_file']}); run via Ollama API or switch to GGUF.")
            continue
        server_bin = args.prism_server if spec["backend"] == "prism-llama" else args.llama_server
        print(f"[RUN] {spec['display_name']} via {server_bin} ...")
        res = evaluate_model(spec, templates, suite, models_dir, server_bin, args.port, output_dir)
        print(f"[DONE] {spec['id']} in {res['total_elapsed_s']}s (median {res['desktop_median_tok_s']} tok/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
