#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Accelerated Evaluation Harness v2 (run_eval_harness_v2_fast.py)
for 2026 Kyotsu Test & UTokyo Science III Local LLM Benchmark.

Drop-in high-throughput replacement for `scripts/run_eval_harness.py` preserving
100% benchmark prompt, deterministic Part A parser, length-verifier, and blind
shuffled Part B rubric-grading fidelity while slashing multi-hour RTX 5090 runs
via six empirically verified RTX 5090 (Blackwell sm_120) optimizations:

  1. Unified KV Cache (`-kvu`) + Quantized KV (`-ctk q8_0 -ctv q8_0`) +
     Continuous Batching (`-cb -np 8..16 -b 4096 -ub 1024`):
     Preserves 100% CUDA Graph reuse on both hybrid Gated DeltaNet (`Qwen3.5`,
     `Ternary-Bonsai-2/2.5`) and dense GQA transformers (`Qwen3`, `Phi-4`),
     avoiding the `-no-kvu` CUDA-graph-breakage cliff while cutting KV VRAM ~50%.
  2. Unified Longest-Job-First (LJF) Async Queue + Shared-Passage Prefix Grouping:
     Eliminates the Part A -> Part B synchronization barrier completely by
     scheduling heavy Part B items first alongside prefix-grouped Part A items
     (`cache_prompt: true`, plus `--cache-reuse 256` on non-IMRoPE architectures).
  3. VRAM-Aware Multi-Model Concurrent Packer (LPT Bin Packing):
     Packs 2-3 small/medium GGUF models concurrently onto independent local
     `llama-server` ports when combined estimated VRAM fits within budget
     (default 24 GiB on 32 GB RTX 5090), running large models (>12 GiB) solo.
  4. Automatic GGUF Metadata Inspector & Bug Guards:
     - Auto-`-fa off` Guard: inspects GGUF `key_length`/`value_length`; when
       `head_dim` is absent from `ggml-cuda` FlashAttention kernels (e.g.,
       `Sarashina2.2-3B` `head_dim=160`), forces `-fa off` (f16 KV) to avoid
       silent CPU FlashAttention fallback (~30-42x speedup).
     - Auto-`Phi-4-mini-reasoning` Jinja Guard: detects `phi3` reasoning GGUFs
       lacking `<think>`/`reasoning_content` in `tokenizer.chat_template` and
       generates a BPE-safe `<|assistant|>\n<think> ` Jinja template that
       prevents `><` and `>\n` token merges so `--reasoning-budget` activates.
  5. Double-Buffered Background Prefetcher:
     Sequentially warms the next pack's GGUF weights into OS RAM page cache
     (and optionally overlaps missing HF downloads) while the GPU runs Pack K.
  6. Parallelized Blind Part B Judge Runner:
     Optional `--grade-part-b` runs all 17 blind-shuffled Part B rubric prompts
     concurrently (`--judge-workers 8`) once candidate inference completes.

Usage example:
  python run_eval_harness_v2_fast.py \
      --exam-json ./private_exams/exam_suite.json \
      --rubrics-json ./private_exams/rubrics.json \
      --models-dir ./models \
      --configs-json ./scripts/model_configs.json \
      --llama-server llama-server \
      --prism-server ./bin/prism-llama-server \
      --output-dir ./results \
      --max-vram-gb 24.0 \
      --max-concurrent-models 2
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
import struct
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# Head dimensions with native CUDA FlashAttention kernels in ggml-cuda (b12774).
# Models with non-standard head_dim (e.g., Sarashina2.2-3B head_dim=160) silently
# fall back to CPU FLASH_ATTN_EXT under `-fa on` and must use `-fa off`.
CUDA_FA_SUPPORTED_HEAD_DIMS = {64, 80, 96, 112, 128, 192, 256, 512, 576}

# Architectures where llama.cpp silently disables KV-shifting `--cache-reuse`
# (e.g., IMRoPE / hybrid Gated DeltaNet / shared-KV Gemma 4; see llama.cpp#32316).
NO_CACHE_REUSE_ARCHS = {"qwen35", "qwen35moe", "gemma4", "lfm2"}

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

# Verified BPE-safe Jinja template for Phi-4-mini-reasoning:
# - Adds assistant `reasoning_content` handling so llama.cpp sets `thinking = 1`.
# - Inserts `\n` between `<|assistant|>` and `<think>` (prevents BPE `><` merge).
# - Appends trailing space `<think> ` (prevents BPE `>\n` merge so `start_matcher`
#   matches `[33313 '<th', 881 'ink', 29 '>']` and activates `--reasoning-budget`).
PHI4_REASONING_JINJA_TEMPLATE = (
    "{{ '<|system|>Your name is Phi, an AI math expert developed by Microsoft.' }}"
    "{% for message in messages %}{% if message['role'] == 'system' %} {{ message['content'] }}{% endif %}{% endfor %}"
    "{{ '<|end|>' }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'assistant' %}{{ '<|assistant|>\\n' }}"
    "{% if message.get('reasoning_content') %}{{ '<think> ' + message['reasoning_content'] + '</think>' }}{% endif %}"
    "{{ message['content'] + '<|end|>' }}"
    "{% elif message['role'] != 'system' %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|assistant|>\\n' }}"
    "{% if enable_thinking is not defined or enable_thinking %}{{ '<think> ' }}{% endif %}"
    "{% else %}{{ eos_token }}{% endif %}"
)


# =============================================================================
# 1. Exact v1-Compatible Parsing, Grading & Prompt Helpers (100% Score Parity)
# =============================================================================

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
    """Handle models emitting <think> or [THINK] inline."""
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


def build_blind_grading_prompt(
    item: dict[str, Any],
    rubric: dict[str, Any],
    candidate_runs: dict[str, dict[str, Any]],
    seed: int = 202612122,
) -> tuple[str, dict[str, str]]:
    """Construct the anonymized cross-candidate comparison prompt for Part B grading."""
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


# =============================================================================
# 2. Fast Zero-Dependency GGUF Header Inspector & Automatic Hardware Guard
# =============================================================================

def inspect_gguf_header(path: Path) -> dict[str, Any]:
    """Read key architectural metadata from a GGUF header in <5ms (zero external deps)."""
    if not path.exists():
        return {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            _version, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

            def _str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", errors="replace")

            def _val(vt: int) -> Any:
                if vt == 0: return struct.unpack("<B", f.read(1))[0]
                if vt == 1: return struct.unpack("<b", f.read(1))[0]
                if vt == 2: return struct.unpack("<H", f.read(2))[0]
                if vt == 3: return struct.unpack("<h", f.read(2))[0]
                if vt == 4: return struct.unpack("<I", f.read(4))[0]
                if vt == 5: return struct.unpack("<i", f.read(4))[0]
                if vt == 6: return struct.unpack("<f", f.read(4))[0]
                if vt == 7: return bool(struct.unpack("<B", f.read(1))[0])
                if vt == 8: return _str()
                if vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et == 8 and cnt > 64:
                        for _ in range(cnt):
                            n = struct.unpack("<Q", f.read(8))[0]
                            f.seek(n, 1)
                        return None
                    if et in (0, 1, 7) and cnt > 64:
                        f.seek(cnt, 1)
                        return None
                    if et in (2, 3) and cnt > 64:
                        f.seek(cnt * 2, 1)
                        return None
                    if et in (4, 5, 6) and cnt > 64:
                        f.seek(cnt * 4, 1)
                        return None
                    if et in (10, 11, 12) and cnt > 64:
                        f.seek(cnt * 8, 1)
                        return None
                    return [_val(et) for _ in range(cnt)]
                if vt == 10: return struct.unpack("<Q", f.read(8))[0]
                if vt == 11: return struct.unpack("<q", f.read(8))[0]
                if vt == 12: return struct.unpack("<d", f.read(8))[0]
                return None

            kvs: dict[str, Any] = {}
            for _ in range(n_kv):
                k = _str()
                vt = struct.unpack("<I", f.read(4))[0]
                v = _val(vt)
                if k in (
                    "general.architecture",
                    "general.name",
                    "tokenizer.chat_template",
                ) or any(
                    k.endswith(sfx)
                    for sfx in (
                        ".block_count",
                        ".embedding_length",
                        ".attention.head_count",
                        ".attention.head_count_kv",
                        ".attention.key_length",
                        ".attention.value_length",
                        ".full_attention_interval",
                    )
                ):
                    kvs[k] = v

        arch = str(kvs.get("general.architecture") or "unknown").lower()
        n_layers = int(kvs.get(f"{arch}.block_count") or 32)
        n_embd = int(kvs.get(f"{arch}.embedding_length") or 2048)
        n_head = int(kvs.get(f"{arch}.attention.head_count") or 16)
        n_head_kv = int(kvs.get(f"{arch}.attention.head_count_kv") or n_head)
        key_len = int(kvs.get(f"{arch}.attention.key_length") or (n_embd // max(n_head, 1)))
        val_len = int(kvs.get(f"{arch}.attention.value_length") or key_len)
        full_attn_interval = int(kvs.get(f"{arch}.full_attention_interval") or 1)
        attn_layers = max(1, n_layers // full_attn_interval) if full_attn_interval > 1 else n_layers
        chat_tpl = str(kvs.get("tokenizer.chat_template") or "")
        return {
            "arch": arch,
            "n_layers": n_layers,
            "attn_layers": attn_layers,
            "n_head": n_head,
            "n_head_kv": n_head_kv,
            "head_dim": max(key_len, val_len),
            "key_len": key_len,
            "val_len": val_len,
            "chat_template_has_think": ("<think>" in chat_tpl or "enable_thinking" in chat_tpl or "reasoning_content" in chat_tpl),
        }
    except Exception:
        return {}


def build_v2_server_plan(
    spec: dict[str, Any],
    model_path: Path,
    work_dir: Path,
    max_vram_gb: float = 24.0,
    pack_mode: bool = True,
) -> dict[str, Any]:
    """
    Derive optimal llama-server v2 CLI arguments + estimated VRAM & slot concurrency
    from model_configs.json + live GGUF metadata inspection.
    """
    meta = inspect_gguf_header(model_path) if model_path.exists() else {}
    fsize_gib = model_path.stat().st_size / (1024**3) if model_path.exists() else float(spec.get("params_b", 4.0)) * 0.62
    arch = meta.get("arch") or "unknown"
    head_dim = int(meta.get("head_dim") or 128)
    n_head_kv = int(meta.get("n_head_kv") or 8)
    attn_layers = int(meta.get("attn_layers") or 32)

    # 1) FlashAttention safety guard (prevents Sarashina2.2 head_dim=160 CPU fallback!)
    use_fa = head_dim in CUDA_FA_SUPPORTED_HEAD_DIMS
    use_q8_kv = use_fa  # quantized V cache in llama.cpp requires FlashAttention enabled

    # 2) Choose empirically validated sweet-spot concurrency (`-np`) & unified KV pool (`-c`)
    #    - 0.4–3.2 GiB models: -np 12 (when packable) or -np 16 (solo), -c 65536..98304
    #    - 3.3–6.5 GiB models (8B-9B Q4 / 27B Bonsai): -np 8..12, -c 65536
    #    - >12 GiB desktop anchor (26B Q8_0): -np 4, -c 32768 (solo)
    if fsize_gib >= 12.0:
        n_parallel = 4
        n_ctx_total = 32768
    elif fsize_gib >= 3.3:
        n_parallel = 8 if float(spec.get("params_b", 8.0)) >= 20.0 else 10
        n_ctx_total = 65536
    else:
        n_parallel = 12 if pack_mode else 16
        n_ctx_total = 65536 if pack_mode else 98304

    if not use_fa:
        # Non-FA uses f16 KV (2 bytes/elem) -> size pool safely within VRAM budget
        n_ctx_total = min(n_ctx_total, 49152)

    # 3) Accurate resident VRAM estimation (weights + KV + CUDA compute/graph buffers)
    kv_bytes_per_elem = 1.06 if use_q8_kv else 2.0  # q8_0 overhead ~6%
    kv_bytes_per_tok = attn_layers * n_head_kv * head_dim * 2 * kv_bytes_per_elem
    est_kv_gib = (n_ctx_total * kv_bytes_per_tok) / (1024**3)
    # Recurrent SSM states + CUDA compute + workspace buffers (calibrated against RTX 5090 measurements)
    est_compute_gib = 1.6 + (0.22 * n_parallel if arch in ("qwen35", "lfm2") else 0.12 * n_parallel)
    est_vram_gib = round(fsize_gib * 1.12 + est_kv_gib + est_compute_gib, 2)

    # Cap -c / -np automatically if estimated VRAM exceeds single-model budget
    while est_vram_gib > max_vram_gb and n_parallel > 2:
        n_parallel = max(2, n_parallel - 2)
        n_ctx_total = max(16384, int(n_ctx_total * 0.75 // 4096) * 4096)
        est_kv_gib = (n_ctx_total * kv_bytes_per_tok) / (1024**3)
        est_compute_gib = 1.6 + (0.22 * n_parallel if arch in ("qwen35", "lfm2") else 0.12 * n_parallel)
        est_vram_gib = round(fsize_gib * 1.12 + est_kv_gib + est_compute_gib, 2)

    # 4) Strip legacy v1 flags we override cleanly, preserve model-specific sampling flags
    override_flags_with_val = {"-c", "--ctx-size", "-np", "--parallel", "-fa", "--flash-attn", "-ctk", "-ctv", "-b", "-ub", "--cache-reuse"}
    override_bool_flags = {"-cb", "--cont-batching", "-nocb", "-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified"}
    preserved: list[str] = []
    raw_args = list(spec.get("server_args") or [])
    i = 0
    while i < len(raw_args):
        tok = raw_args[i]
        if tok in override_flags_with_val:
            i += 2
            continue
        if tok in override_bool_flags:
            i += 1
            continue
        preserved.append(tok)
        i += 1

    if "-ngl" not in preserved:
        preserved = ["-ngl", "99"] + preserved

    # Add thinking/reasoning budget if configured on non-llama.cpp legacy spec (e.g., Ollama->GGUF migration)
    if spec.get("thinking") and "--reasoning" not in preserved:
        budget = spec.get("reasoning_budget") or 3072
        preserved += ["--reasoning", "on", "--reasoning-budget", str(budget)]

    # 5) Auto-Phi-4-mini-reasoning Jinja guard (fixes BPE merge & missing `<think>` in template)
    guards_applied: list[str] = []
    if not use_fa:
        guards_applied.append(f"auto_fa_off(head_dim={head_dim})")
    if (
        spec.get("thinking")
        and (arch == "phi3" or "phi-4-mini-reasoning" in spec["id"].lower())
        and not meta.get("chat_template_has_think", True)
        and "--chat-template-file" not in preserved
    ):
        tpl_dir = work_dir / "templates"
        tpl_dir.mkdir(parents=True, exist_ok=True)
        tpl_path = tpl_dir / "phi4_reasoning_fixed.jinja"
        tpl_path.write_text(PHI4_REASONING_JINJA_TEMPLATE, encoding="utf-8")
        if "--jinja" not in preserved:
            preserved.append("--jinja")
        preserved += ["--chat-template-file", str(tpl_path)]
        guards_applied.append("phi4_bpe_safe_think_jinja")

    # 6) Assemble final v2 server CLI args
    v2_args = preserved + [
        "-c", str(n_ctx_total),
        "-np", str(n_parallel),
        "-cb",
        "-kvu",
        "-fa", "on" if use_fa else "off",
        "-b", "4096",
        "-ub", "1024",
    ]
    if use_q8_kv:
        v2_args += ["-ctk", "q8_0", "-ctv", "q8_0"]
    if arch not in NO_CACHE_REUSE_ARCHS:
        v2_args += ["--cache-reuse", "256"]

    # Estimate relative workload weight for LPT multi-model bin packing
    est_work_score = (2.5 if spec.get("thinking") else 0.4) * max(fsize_gib, 0.8)

    return {
        "spec": spec,
        "model_path": model_path,
        "fsize_gib": round(fsize_gib, 2),
        "meta": meta,
        "n_parallel": n_parallel,
        "n_ctx_total": n_ctx_total,
        "est_vram_gib": est_vram_gib,
        "est_work_score": round(est_work_score, 2),
        "server_args": v2_args,
        "guards_applied": guards_applied,
    }


# =============================================================================
# 3. VRAM-Aware Multi-Model LPT Bin Packer & Double-Buffered OS Page Prefetcher
# =============================================================================

def pack_models_into_waves(
    plans: list[dict[str, Any]],
    max_vram_gb: float = 24.0,
    max_concurrent_models: int = 2,
    solo_threshold_gb: float = 12.0,
) -> list[list[dict[str, Any]]]:
    """
    Group models into concurrent GPU execution waves using LPT-sorted VRAM bin packing.
    - Large models (est_vram_gib > solo_threshold_gb or fsize_gib >= 5.0 GiB) run solo
      so they never contend on bandwidth or VRAM.
    - Smaller models pack up to `max_concurrent_models` (empirically optimal: 2 on RTX 5090;
      3 optional for ultra-tiny <=2B models) while keeping sum(est_vram_gib) <= max_vram_gb.
    """
    solo_waves: list[list[dict[str, Any]]] = []
    packable: list[dict[str, Any]] = []
    for pl in plans:
        if max_concurrent_models <= 1 or pl["est_vram_gib"] > solo_threshold_gb or pl["fsize_gib"] >= 5.0:
            solo_waves.append([pl])
        else:
            packable.append(pl)

    # Sort descending by estimated runtime work so co-scheduled models finish together
    packable.sort(key=lambda x: x["est_work_score"], reverse=True)
    bins: list[list[dict[str, Any]]] = []
    bin_vram: list[float] = []

    for pl in packable:
        placed = False
        for idx, b in enumerate(bins):
            if len(b) < max_concurrent_models and (bin_vram[idx] + pl["est_vram_gib"]) <= max_vram_gb:
                b.append(pl)
                bin_vram[idx] += pl["est_vram_gib"]
                placed = True
                break
        if not placed:
            bins.append([pl])
            bin_vram.append(pl["est_vram_gib"])

    # Execute heavy solo models and packed waves (heaviest first for predictable progress)
    all_waves = sorted(solo_waves, key=lambda w: w[0]["est_work_score"], reverse=True) + bins
    return all_waves


class BackgroundPrefetcher:
    """Sequentially reads upcoming GGUF weights into OS RAM page cache while GPU runs Pack K."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def prefetch_paths(self, paths: list[Path]) -> None:
        if not self.enabled or not paths:
            return
        self.wait()
        self._stop.clear()

        def _worker() -> None:
            for p in paths:
                if self._stop.is_set() or not p.exists():
                    continue
                try:
                    with open(p, "rb") as f:
                        while not self._stop.is_set():
                            buf = f.read(16 * 1024 * 1024)
                            if not buf:
                                break
                except Exception:
                    pass

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def wait(self, timeout: float = 0.5) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)


# =============================================================================
# 4. Server Lifecycle, Unified LJF Prefix-Grouped Queue & Query Client
# =============================================================================

def get_free_vram_mib() -> int:
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, creationflags=CREATE_NO_WINDOW,
        )
        if p.returncode == 0:
            return int(p.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return -1


def start_llama_server(
    server_bin: str, model_path: Path, model_id: str, server_args: list[str], port: int, log_dir: Path
) -> tuple[subprocess.Popen[bytes], Any, float]:
    cmd = [server_bin, "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port)] + server_args
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"llama_{model_id}.log"
    log_f = open(log_path, "wb")
    kwargs: dict[str, Any] = {"stdout": log_f, "stderr": subprocess.STDOUT}
    if CREATE_NO_WINDOW:
        kwargs["creationflags"] = CREATE_NO_WINDOW
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, **kwargs)
    for _ in range(360):
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-800:]
            raise RuntimeError(f"llama-server exited early for {model_id} (rc={proc.returncode}): {tail}")
        try:
            h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read())
            if h.get("status") == "ok":
                return proc, log_f, round(time.perf_counter() - t0, 2)
        except Exception:
            pass
        time.sleep(0.25)
    proc.terminate()
    log_f.close()
    raise RuntimeError(f"llama-server health timeout for {model_id}")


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
    time.sleep(0.8)


def query_llama_one(
    spec: dict[str, Any],
    templates: dict[str, str],
    base_sys: str,
    user_prompt: str,
    max_tokens: int,
    port: int,
    reasoning_budget_override: int | None = None,
) -> dict[str, Any]:
    sys_prompt = format_sys_prompt(spec, templates, base_sys)
    payload: dict[str, Any] = {
        "model": spec["id"],
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": spec["temp"],
        "top_p": spec["top_p"],
        "cache_prompt": True,
    }
    if reasoning_budget_override is not None and spec.get("thinking"):
        payload["reasoning_budget_tokens"] = reasoning_budget_override

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=420) as r:
        resp = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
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
            "cache_prompt": True,
        }
        try:
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(retry_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            t1 = time.perf_counter()
            with urllib.request.urlopen(req2, timeout=240) as r2:
                resp2 = json.loads(r2.read().decode("utf-8"))
            dt += time.perf_counter() - t1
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


def build_unified_ljf_queue(
    suite: dict[str, Any], thinking: bool, part_a_budget_cap: int | None = None
) -> list[tuple[str, dict[str, Any], str, int, int | None]]:
    """
    Build a single barrier-free Longest-Job-First (LJF) job list:
      1) Part B heavy descriptive problems first (longest prompts first, max_tokens=6144/2048)
      2) Part A items grouped by 250-char shared-passage prefix (longest passage group first)
         so shared-passage items hit LCP slot caching consecutively while filling tail slots.
    """
    max_a = 4608 if thinking else 1024
    max_b = 6144 if thinking else 2048
    jobs: list[tuple[str, dict[str, Any], str, int, int | None]] = []

    for it in sorted(suite["part_b"], key=lambda x: len(x["prompt"]), reverse=True):
        jobs.append(("b", it, SYS_PART_B, max_b, None))

    groups: dict[str, list[dict[str, Any]]] = {}
    for it in suite["part_a"]:
        groups.setdefault(it["prompt"][:250], []).append(it)
    for grp in sorted(groups.values(), key=lambda g: max(len(x["prompt"]) for x in g), reverse=True):
        for it in grp:
            jobs.append(("a", it, SYS_PART_A, max_a, part_a_budget_cap))
    return jobs


def evaluate_model_on_running_server(
    plan: dict[str, Any],
    templates: dict[str, str],
    suite: dict[str, Any],
    port: int,
    load_s: float,
    output_dir: Path,
    part_a_budget_cap: int | None = None,
) -> dict[str, Any]:
    spec = plan["spec"]
    fsize_gib = plan["fsize_gib"]
    est_mobile_ram_gb = round(fsize_gib * 1.15 + spec["kv_4k_gb"] + 0.45, 2)
    jobs = build_unified_ljf_queue(suite, bool(spec["thinking"]), part_a_budget_cap)

    t_start = time.perf_counter()
    res_a: dict[str, Any] = {}
    res_b: dict[str, Any] = {}

    def eval_job(job: tuple[str, dict[str, Any], str, int, int | None]) -> tuple[str, str, dict[str, Any]]:
        kind, item, sys_p, mt, rb_cap = job
        for attempt in range(2):
            try:
                ans = query_llama_one(spec, templates, sys_p, item["prompt"], mt, port, rb_cap)
                return kind, item["id"], ans
            except Exception as exc:
                if attempt == 1:
                    return kind, item["id"], {
                        "content": "", "error": str(exc), "tok_s": 0.0,
                        "pred_tokens": 0, "elapsed_s": 0.0, "reasoning_len": 0,
                        "finish_reason": "error", "retried": False,
                    }
                time.sleep(2.0)
        raise RuntimeError("unreachable")

    with concurrent.futures.ThreadPoolExecutor(max_workers=plan["n_parallel"]) as ex:
        futs = [ex.submit(eval_job, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            kind, qid, ans = fut.result()
            if kind == "a":
                res_a[qid] = ans
            else:
                res_b[qid] = ans

    inf_s = round(time.perf_counter() - t_start, 1)
    all_vals = list(res_a.values()) + list(res_b.values())
    all_tps = [v["tok_s"] for v in all_vals if v.get("tok_s", 0) > 0]
    tot_tok = sum(int(v.get("pred_tokens", 0)) for v in all_vals)
    med_tps = round(statistics.median(all_tps), 1) if all_tps else 0.0
    agg_tps = round(tot_tok / max(inf_s, 0.1), 1)

    out_obj = {
        "model_id": spec["id"],
        "display_name": spec["display_name"],
        "file_size_gib": fsize_gib,
        "est_mobile_ram_gb": est_mobile_ram_gb,
        "desktop_median_tok_s": med_tps,
        "desktop_aggregate_tok_s": agg_tps,
        "est_iphone16_tok_s": round((100.0 * 0.72) / max(fsize_gib, 0.5), 1),
        "est_iphone17pro_tok_s": round((153.0 * 0.72) / max(fsize_gib, 0.5), 1),
        "load_s": load_s,
        "inference_elapsed_s": inf_s,
        "total_elapsed_s": round(load_s + inf_s, 1),
        "v2_config": {
            "n_parallel": plan["n_parallel"],
            "n_ctx_total": plan["n_ctx_total"],
            "est_vram_gib": plan["est_vram_gib"],
            "guards_applied": plan["guards_applied"],
            "server_args": plan["server_args"],
        },
        "part_a": res_a,
        "part_b": res_b,
    }
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{spec['id']}.json").write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_obj


def run_wave(
    wave_plans: list[dict[str, Any]],
    templates: dict[str, str],
    suite: dict[str, Any],
    llama_server: str,
    prism_server: str,
    base_port: int,
    output_dir: Path,
    part_a_budget_cap: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Boot all models in a VRAM-packed wave in parallel, run unified LJF queues, clean up in finally:."""
    procs_logs: list[tuple[subprocess.Popen[bytes], Any]] = []
    boot_info: list[tuple[dict[str, Any], int, float]] = []
    try:
        def _boot_one(idx_pl: tuple[int, dict[str, Any]]) -> tuple[dict[str, Any], int, subprocess.Popen[bytes], Any, float]:
            idx, pl = idx_pl
            port = base_port + idx
            sbin = prism_server if pl["spec"]["backend"] == "prism-llama" else llama_server
            proc, lf, load_s = start_llama_server(
                sbin, pl["model_path"], pl["spec"]["id"], pl["server_args"], port, output_dir / "logs"
            )
            return pl, port, proc, lf, load_s

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave_plans)) as ex:
            for pl, port, proc, lf, load_s in ex.map(_boot_one, enumerate(wave_plans)):
                procs_logs.append((proc, lf))
                boot_info.append((pl, port, load_s))

        results: dict[str, dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(boot_info)) as ex:
            fut_map = {
                ex.submit(
                    evaluate_model_on_running_server,
                    pl, templates, suite, port, load_s, output_dir, part_a_budget_cap
                ): pl["spec"]["id"]
                for (pl, port, load_s) in boot_info
            }
            for fut in concurrent.futures.as_completed(fut_map):
                mid = fut_map[fut]
                results[mid] = fut.result()
        return results
    finally:
        for proc, lf in procs_logs:
            stop_llama_server(proc, lf)


# =============================================================================
# 5. Parallel Blind Part B Judge Runner (Optional, Preserves Exact Protocol)
# =============================================================================

def run_parallel_part_b_grading(
    suite: dict[str, Any],
    rubrics: dict[str, Any],
    candidate_runs: dict[str, dict[str, Any]],
    output_dir: Path,
    judge_model: str = "sonnet",
    judge_workers: int = 8,
) -> dict[str, Any]:
    """Run all 17 anonymized blind rubric prompts in parallel via `claude -p`."""
    grades_dir = output_dir / "grades"
    grades_dir.mkdir(parents=True, exist_ok=True)

    def _grade_item(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        qid = item["id"]
        rubric = rubrics["part_b_rubrics"][qid]
        prompt, cid_to_mid = build_blind_grading_prompt(item, rubric, candidate_runs)
        p = subprocess.run(
            ["claude", "-p", "--model", judge_model, "--no-session-persistence"],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            creationflags=CREATE_NO_WINDOW,
        )
        raw = p.stdout.strip()
        m = re.search(r"\{.*\}", raw, re.S)
        parsed = json.loads(m.group(0)) if m else {"error": raw[:400]}
        rec = {"question_id": qid, "cid_to_mid": cid_to_mid, "judge_model": judge_model, "result": parsed}
        (grades_dir / f"{qid}_{judge_model}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return qid, rec

    all_grades: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=judge_workers) as ex:
        futs = [ex.submit(_grade_item, it) for it in suite["part_b"]]
        for fut in concurrent.futures.as_completed(futs):
            qid, rec = fut.result()
            all_grades[qid] = rec
    return all_grades


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Accelerated v2 benchmark harness for 2026 Kyotsu Test & UTokyo Science III."
    )
    ap.add_argument("--exam-json", default="./private_exams/exam_suite.json", help="Path to local exam_suite.json")
    ap.add_argument("--rubrics-json", default="./private_exams/rubrics.json", help="Path to local rubrics.json")
    ap.add_argument("--models-dir", default="./models", help="Directory containing downloaded GGUF weights")
    ap.add_argument("--configs-json", default="./scripts/model_configs.json", help="Path to model_configs.json")
    ap.add_argument("--llama-server", default=os.environ.get("LLAMA_SERVER", "llama-server"), help="Stock llama-server binary")
    ap.add_argument("--prism-server", default=os.environ.get("PRISM_SERVER", "prism-llama-server"), help="PrismML llama-server binary")
    ap.add_argument("--output-dir", default="./results_v2", help="Directory for outputs & logs")
    ap.add_argument("--port", type=int, default=18190, help="Base local llama-server HTTP port (uses port..port+K-1)")
    ap.add_argument("--models", nargs="*", help="Optional subset of model IDs to run")
    ap.add_argument("--max-vram-gb", type=float, default=24.0, help="VRAM budget (GiB) for concurrent packing (default 24.0 on 32GB GPU)")
    ap.add_argument("--max-concurrent-models", type=int, default=2, help="Max models packed concurrently per GPU wave (default 2)")
    ap.add_argument("--no-prefetch", action="store_true", help="Disable background OS page-cache prefetcher")
    ap.add_argument("--part-a-budget-cap", type=int, default=None, help="Optional per-request Part A reasoning_budget_tokens override")
    ap.add_argument("--limit-a", type=int, default=None, help="Optional limit on Part A items (for smoke tests)")
    ap.add_argument("--limit-b", type=int, default=None, help="Optional limit on Part B items (for smoke tests)")
    ap.add_argument("--grade-part-b", action="store_true", help="Run parallelized blind Part B rubric grading after inference")
    ap.add_argument("--judge-workers", type=int, default=8, help="Concurrent Claude CLI judge workers (default 8)")
    ap.add_argument("--dry-run-plan", action="store_true", help="Inspect GGUFs, print wave packing plan & CLI flags, and exit without GPU work")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    configs = json.loads(Path(args.configs_json).read_text(encoding="utf-8"))
    templates = configs["prompt_templates"]
    specs = configs["models"]
    if args.models:
        wanted = set(args.models)
        specs = [s for s in specs if s["id"] in wanted]

    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plans: list[dict[str, Any]] = []
    skipped_ollama: list[str] = []
    for spec in specs:
        if spec["backend"] == "ollama":
            # Allow seamless drop-in migration if equivalent GGUF exists in models_dir
            cand = models_dir / f"{spec['id']}-Q4_K_M.gguf"
            if cand.exists():
                spec = dict(spec)
                spec["backend"] = "llama"
                spec["model_file"] = cand.name
            else:
                skipped_ollama.append(spec["id"])
                continue
        mpath = models_dir / spec["model_file"]
        plans.append(
            build_v2_server_plan(
                spec, mpath, output_dir, max_vram_gb=args.max_vram_gb, pack_mode=(args.max_concurrent_models > 1)
            )
        )

    waves = pack_models_into_waves(
        plans, max_vram_gb=args.max_vram_gb, max_concurrent_models=args.max_concurrent_models
    )

    print(f"=== run_eval_harness_v2_fast Execution Plan ({len(plans)} GGUF models in {len(waves)} GPU waves; budget={args.max_vram_gb} GiB) ===")
    if skipped_ollama:
        print(f"  [NOTE] Skipped Ollama-only entries (supply GGUF to accelerate via llama-server): {skipped_ollama}")
    for w_idx, w in enumerate(waves, 1):
        tot_v = round(sum(p["est_vram_gib"] for p in w), 2)
        names = ", ".join(
            f"{p['spec']['id']}(np={p['n_parallel']},c={p['n_ctx_total']},est={p['est_vram_gib']}G"
            + (f",guards={p['guards_applied']}" if p["guards_applied"] else "")
            + ")"
            for p in w
        )
        print(f"  Wave {w_idx:2d} [{len(w)} model(s) | est_VRAM={tot_v:5.2f} GiB]: {names}")

    if args.dry_run_plan:
        return 0

    exam_path = Path(args.exam_json)
    if not exam_path.exists():
        print(f"[ERROR] Exam suite file not found at {exam_path}.", file=sys.stderr)
        return 1

    suite = json.loads(exam_path.read_text(encoding="utf-8"))
    if args.limit_a is not None:
        suite = dict(suite)
        suite["part_a"] = suite["part_a"][: args.limit_a]
    if args.limit_b is not None:
        suite = dict(suite)
        suite["part_b"] = suite["part_b"][: args.limit_b]

    prefetcher = BackgroundPrefetcher(enabled=not args.no_prefetch)
    all_runs: dict[str, dict[str, Any]] = {}
    t_total0 = time.perf_counter()

    try:
        for w_idx, w in enumerate(waves):
            # Prefetch Wave K+1 weights into OS RAM page cache while GPU runs Wave K
            if w_idx + 1 < len(waves):
                prefetcher.prefetch_paths([p["model_path"] for p in waves[w_idx + 1]])

            t_w0 = time.perf_counter()
            w_res = run_wave(
                w, templates, suite, args.llama_server, args.prism_server,
                args.port, output_dir, args.part_a_budget_cap
            )
            w_dt = round(time.perf_counter() - t_w0, 1)
            all_runs.update(w_res)
            summary = " | ".join(
                f"{mid}: {r['inference_elapsed_s']}s ({r['desktop_aggregate_tok_s']} agg t/s)"
                for mid, r in w_res.items()
            )
            print(f"[WAVE {w_idx+1}/{len(waves)} DONE in {w_dt}s] {summary}", flush=True)
    finally:
        prefetcher.wait(timeout=1.0)

    total_inf_s = round(time.perf_counter() - t_total0, 1)
    print(f"=== ALL {len(all_runs)} MODELS FINISHED in {total_inf_s}s | Free VRAM={get_free_vram_mib()} MiB ===", flush=True)

    if args.grade_part_b:
        rubrics_path = Path(args.rubrics_json)
        if rubrics_path.exists():
            rubrics = json.loads(rubrics_path.read_text(encoding="utf-8"))
            t_g0 = time.perf_counter()
            grades = run_parallel_part_b_grading(
                suite, rubrics, all_runs, output_dir, judge_workers=args.judge_workers
            )
            print(f"=== PARALLEL PART B BLIND GRADING COMPLETE ({len(grades)} items in {time.perf_counter()-t_g0:.1f}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
