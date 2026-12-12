#!/usr/bin/env python3
"""Schedule concurrent GGUF evaluations with the portable benchmark protocol.

Run with --dry-run-plan to inspect waves without launching servers or grading.
Model-specific guards cover unsupported CUDA head dimensions and Phi-4's
reasoning template. See upstream-notes/ for the original measurements.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING or __package__:
    from . import run_eval_harness as core
else:
    import run_eval_harness as core

# Keep the v2 helpers importable without maintaining a second grading protocol.
SYS_PART_A = core.SYS_PART_A
SYS_PART_B = core.SYS_PART_B
strip_special_tokens = core.strip_special_tokens
extract_inline_thinking = core.extract_inline_thinking
normalize_text = core.normalize_text
extract_part_a_answer = core.extract_part_a_answer
compute_length_meta = core.compute_length_meta
format_sys_prompt = core.format_sys_prompt
build_blind_grading_prompt = core.build_blind_grading_prompt
pearson_corr = core.pearson_corr
query_llama_one = partial(core.query_llama_one, cache_prompt=True)

# Head dimensions with native CUDA FlashAttention kernels in ggml-cuda (b12774).
# Models with non-standard head_dim (e.g., Sarashina2.2-3B head_dim=160) silently
# fall back to CPU FLASH_ATTN_EXT under `-fa on` and must use `-fa off`.
CUDA_FA_SUPPORTED_HEAD_DIMS = {64, 80, 96, 112, 128, 192, 256, 512, 576}

# Architectures where llama.cpp silently disables KV-shifting `--cache-reuse`
# (e.g., IMRoPE / hybrid Gated DeltaNet / shared-KV Gemma 4; see llama.cpp#32316).
NO_CACHE_REUSE_ARCHS = {"qwen35", "qwen35moe", "gemma4", "lfm2"}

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


class ServerPlan(TypedDict):
    spec: core.ModelSpec
    model_path: Path
    fsize_gib: float
    meta: dict[str, Any]
    n_parallel: int
    n_ctx_total: int
    est_vram_gib: float
    est_work_score: float
    server_args: list[str]
    guards_applied: list[str]


# GGUF metadata type codes 8 and 9 denote strings and arrays. The rest are scalars.
SCALARS = {
    kind: struct.Struct("<" + code)
    for kind, code in {
        0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d",
    }.items()
}
LENGTH = struct.Struct("<Q")


def inspect_gguf_header(path: Path) -> dict[str, Any]:
    """Read only planning metadata, skipping tokenizer arrays without allocating them."""
    try:
        with path.open("rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            version, _, n_kv = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3):
                return {}

            def length() -> int:
                return int(LENGTH.unpack(f.read(8))[0])

            def string() -> str:
                return f.read(length()).decode("utf-8", errors="replace")

            def read_value(kind: int) -> Any:
                if kind == 8:
                    return string()
                if kind != 9:
                    scalar = SCALARS[kind]
                    return scalar.unpack(f.read(scalar.size))[0]
                element, count = struct.unpack("<IQ", f.read(12))
                if count <= 64 or element == 9:
                    return [read_value(element) for _ in range(count)]
                if element == 8:
                    for _ in range(count):
                        f.seek(length(), 1)
                else:
                    f.seek(count * SCALARS[element].size, 1)
                return None

            kvs: dict[str, Any] = {}
            suffixes = (
                ".block_count", ".embedding_length", ".attention.head_count", ".attention.head_count_kv",
                ".attention.key_length", ".attention.value_length", ".full_attention_interval",
            )
            for _ in range(n_kv):
                key = string()
                value = read_value(struct.unpack("<I", f.read(4))[0])
                if key in ("general.architecture", "tokenizer.chat_template") or key.endswith(suffixes):
                    kvs[key] = value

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
    except (OSError, KeyError, TypeError, ValueError, OverflowError, struct.error):
        return {}


def build_v2_server_plan(
    spec: core.ModelSpec,
    model_path: Path,
    work_dir: Path,
    max_vram_gb: float = 24.0,
    pack_mode: bool = True,
) -> ServerPlan:
    """Plan a GGUF run, falling back to a size estimate for missing weights in dry runs."""
    exists = model_path.is_file()
    meta = inspect_gguf_header(model_path) if exists else {}
    fsize_gib = model_path.stat().st_size / 1024**3 if exists else spec.get("params_b", 4.0) * 0.62
    arch = meta.get("arch") or "unknown"
    head_dim = int(meta.get("head_dim") or 128)
    n_head_kv = int(meta.get("n_head_kv") or 8)
    attn_layers = int(meta.get("attn_layers") or 32)

    # Quantized V cache requires FlashAttention. Unsupported dimensions use f16 KV.
    use_fa = head_dim in CUDA_FA_SUPPORTED_HEAD_DIMS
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

    kv_per_token = attn_layers * n_head_kv * head_dim * 2 * (1.06 if use_fa else 2.0)
    workspace_per_slot = 0.22 if arch in ("qwen35", "lfm2") else 0.12
    while True:
        kv_gib = n_ctx_total * kv_per_token / 1024**3
        compute_gib = 1.6 + workspace_per_slot * n_parallel
        est_vram_gib = round(fsize_gib * 1.12 + kv_gib + compute_gib, 2)
        if est_vram_gib <= max_vram_gb or n_parallel <= 2:
            break
        n_parallel -= 2
        n_ctx_total = max(16384, int(n_ctx_total * 0.75 // 4096) * 4096)

    # Only replace scheduling flags. Preserve the benchmark's model-specific sampling.
    override_flags_with_val = {"-c", "--ctx-size", "-np", "--parallel", "-fa", "--flash-attn", "-ctk", "-ctv", "-b", "-ub", "--cache-reuse"}
    override_bool_flags = {"-cb", "--cont-batching", "-nocb", "-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified"}
    preserved: list[str] = []
    args = iter(spec.get("server_args") or [])
    for flag in args:
        if flag in override_flags_with_val:
            next(args, None)
        elif flag not in override_bool_flags:
            preserved.append(flag)

    if "-ngl" not in preserved:
        preserved = ["-ngl", "99"] + preserved

    # Add thinking/reasoning budget if configured on non-llama.cpp legacy spec (e.g., Ollama->GGUF migration)
    if spec.get("thinking") and "--reasoning" not in preserved:
        budget = spec.get("reasoning_budget") or 3072
        preserved += ["--reasoning", "on", "--reasoning-budget", str(budget)]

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

    v2_args = preserved + [
        "-c", str(n_ctx_total),
        "-np", str(n_parallel),
        "-cb",
        "-kvu",
        "-fa", "on" if use_fa else "off",
        "-b", "4096",
        "-ub", "1024",
    ]
    if use_fa:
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

def pack_models_into_waves(
    plans: list[ServerPlan],
    max_vram_gb: float = 24.0,
    max_concurrent_models: int = 2,
    solo_threshold_gb: float = 12.0,
) -> list[list[ServerPlan]]:
    """Run large models alone, then pack smaller ones in descending workload order."""
    solo: list[list[ServerPlan]] = []
    waves: list[list[ServerPlan]] = []
    for plan in sorted(plans, key=lambda p: p["est_work_score"], reverse=True):
        size = plan["est_vram_gib"]
        if max_concurrent_models <= 1 or size > solo_threshold_gb or plan["fsize_gib"] >= 5.0:
            solo.append([plan])
            continue
        for wave in waves:
            if len(wave) < max_concurrent_models and sum(p["est_vram_gib"] for p in wave) + size <= max_vram_gb:
                wave.append(plan)
                break
        else:
            waves.append([plan])
    return solo + waves


@contextmanager
def prefetch(upcoming: list[ServerPlan]) -> Iterator[None]:
    """Warm the next wave's files in the OS cache only while this wave is active."""
    if not upcoming:
        yield
        return
    stop = threading.Event()

    def warm() -> None:
        for plan in upcoming:
            if stop.is_set():
                return
            with suppress(OSError), plan["model_path"].open("rb") as file:
                while not stop.is_set() and file.read(16 * 1024 * 1024):
                    pass

    thread = threading.Thread(target=warm)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def get_free_vram_mib() -> int:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, creationflags=core.CREATE_NO_WINDOW, check=True,
        )
        return int(result.stdout.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return -1


def build_unified_ljf_queue(
    suite: dict[str, Any], thinking: bool, part_a_budget_cap: int | None = None,
) -> list[core.Job]:
    """Start long Part B questions first, then schedule shared Part A passages together."""
    longest_first = sorted(suite["part_b"], key=lambda item: len(item["prompt"]), reverse=True)
    jobs = [core.make_job("b", item, thinking) for item in longest_first]
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in suite["part_a"]:
        groups.setdefault(item["prompt"][:250], []).append(item)
    for group in sorted(groups.values(), key=lambda g: max(len(i["prompt"]) for i in g), reverse=True):
        jobs.extend(core.make_job("a", item, thinking, part_a_budget_cap) for item in group)
    return jobs


def evaluate_model_on_running_server(
    plan: ServerPlan, templates: dict[str, str], suite: dict[str, Any], port: int, load_s: float,
    output_dir: Path, part_a_budget_cap: int | None = None,
) -> dict[str, Any]:
    spec = plan["spec"]
    jobs = build_unified_ljf_queue(suite, spec["thinking"], part_a_budget_cap)
    started = time.perf_counter()
    part_a, part_b = core.run_questions(spec, templates, [jobs], port, plan["n_parallel"], cache_prompt=True)
    inf_s = round(time.perf_counter() - started, 1)
    tokens = sum(a["pred_tokens"] for part in (part_a, part_b) for a in part.values())
    return core.save_run(
        output_dir, spec, plan["fsize_gib"], part_a, part_b, load_s + inf_s,
        desktop_aggregate_tok_s=round(tokens / max(inf_s, 0.1), 1), load_s=load_s, inference_elapsed_s=inf_s,
        v2_config={
            "n_parallel": plan["n_parallel"], "n_ctx_total": plan["n_ctx_total"],
            "est_vram_gib": plan["est_vram_gib"], "guards_applied": plan["guards_applied"],
            "server_args": plan["server_args"],
        },
    )


def run_wave(
    wave_plans: list[ServerPlan], templates: dict[str, str], suite: dict[str, Any],
    llama_server: str, prism_server: str, base_port: int, output_dir: Path,
    part_a_budget_cap: int | None = None,
) -> dict[str, dict[str, Any]]:
    def run(entry: tuple[int, ServerPlan]) -> tuple[str, dict[str, Any]]:
        port, plan = entry
        spec = plan["spec"]
        server = prism_server if spec["backend"] == "prism-llama" else llama_server
        with core.llama_server(
            server, plan["model_path"], spec["id"], plan["server_args"], port, output_dir / "logs", fast=True,
        ) as load_s:
            return spec["id"], evaluate_model_on_running_server(
                plan, templates, suite, port, load_s, output_dir, part_a_budget_cap,
            )

    with ThreadPoolExecutor(max_workers=len(wave_plans)) as pool:
        return dict(pool.map(run, enumerate(wave_plans, base_port)))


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
            creationflags=core.CREATE_NO_WINDOW,
            check=True,
        )
        match = re.search(r"\{.*\}", p.stdout, re.DOTALL)
        if not match:
            raise ValueError(f"No grading JSON for {qid}")
        parsed = json.loads(match.group())
        candidates = parsed.get("candidates")
        if (
            parsed.get("question_id") != qid or parsed.get("max_points") != item["max_points"]
            or not isinstance(candidates, dict) or candidates.keys() != cid_to_mid.keys()
        ):
            raise ValueError(f"Grading response does not match {qid} and its candidates")
        for cid, grade in candidates.items():
            score = grade.get("total_score") if isinstance(grade, dict) else None
            if type(score) is not int or not 0 <= score <= item["max_points"]:
                raise ValueError(f"Invalid score for {qid} {cid}")
        rec = {"question_id": qid, "cid_to_mid": cid_to_mid, "judge_model": judge_model, "result": parsed}
        (grades_dir / f"{qid}_{judge_model}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return qid, rec

    with ThreadPoolExecutor(max_workers=judge_workers) as pool:
        return dict(pool.map(_grade_item, suite["part_b"]))


def parse_args() -> argparse.Namespace:
    ap = core.argument_parser(fast=True)
    ap.add_argument("--max-vram-gb", type=float, default=24.0, help="VRAM budget (GiB) for concurrent packing (default 24.0 on 32GB GPU)")
    ap.add_argument("--max-concurrent-models", type=int, default=2, help="Max models packed concurrently per GPU wave (default 2)")
    ap.add_argument("--no-prefetch", action="store_true", help="Disable background OS page-cache prefetcher")
    ap.add_argument("--part-a-budget-cap", type=int, default=None, help="Optional per-request Part A reasoning_budget_tokens override")
    ap.add_argument("--limit-a", type=int, default=None, help="Optional limit on Part A items (for smoke tests)")
    ap.add_argument("--limit-b", type=int, default=None, help="Optional limit on Part B items (for smoke tests)")
    ap.add_argument("--grade-part-b", action="store_true", help="Send anonymized Part B answers, questions and rubrics to the Claude CLI for grading")
    ap.add_argument("--judge-workers", type=int, default=8, help="Concurrent Claude CLI judge workers (default 8)")
    ap.add_argument("--dry-run-plan", action="store_true", help="Inspect GGUFs, print wave packing plan & CLI flags, and exit without GPU work")
    args = ap.parse_args()
    if not math.isfinite(args.max_vram_gb) or args.max_vram_gb <= 0:
        ap.error("--max-vram-gb must be positive and finite")
    if min(args.max_concurrent_models, args.judge_workers) < 1:
        ap.error("Concurrency and judge worker counts must be positive")
    if any(n is not None and n < 0 for n in (args.limit_a, args.limit_b)):
        ap.error("Question limits cannot be negative")
    return args


def main() -> int:
    args = parse_args()
    try:
        templates, specs = core.load_config(args)
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)
    plans: list[ServerPlan] = []
    skipped_ollama: list[str] = []
    for spec in specs:
        if spec["backend"] == "ollama":
            # Allow seamless drop-in migration if equivalent GGUF exists in models_dir
            cand = models_dir / f"{spec['id']}-Q4_K_M.gguf"
            if cand.exists():
                spec = spec.copy()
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

    if not plans:
        print(f"[ERROR] No runnable GGUF models. Ollama-only entries: {skipped_ollama}", file=sys.stderr)
        return 1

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

        if tot_v > args.max_vram_gb:
            print("    [WARN] The estimated VRAM for this model exceeds the budget.")
        if args.dry_run_plan:
            for plan in w:
                note = "" if plan["model_path"].is_file() else " (no GGUF, size estimated)"
                print(f"    {plan['spec']['id']}{note}: {subprocess.list2cmdline(plan['server_args'])}")

    if args.dry_run_plan:
        return 0

    try:
        suite = core.load_suite(Path(args.exam_json), args.limit_a, args.limit_b)
        if args.grade_part_b:
            rubrics = json.loads(Path(args.rubrics_json).read_text(encoding="utf-8"))
            for item in suite["part_b"]:
                if item["id"] not in rubrics["part_b_rubrics"]:
                    raise ValueError(f"Missing rubric for {item['id']}")
        for plan in plans:
            if not plan["model_path"].is_file():
                raise FileNotFoundError(f"Model file not found: {plan['model_path']}")
    except (OSError, ValueError, KeyError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    all_runs: dict[str, dict[str, Any]] = {}
    t_total0 = time.perf_counter()
    for index, wave in enumerate(waves, 1):
        upcoming = waves[index] if index < len(waves) and not args.no_prefetch else []
        started = time.perf_counter()
        with prefetch(upcoming):
            results = run_wave(
                wave, templates, suite, args.llama_server, args.prism_server,
                args.port, output_dir, args.part_a_budget_cap,
            )
        all_runs.update(results)
        summary = " | ".join(
            f"{mid}: {r['inference_elapsed_s']}s ({r['desktop_aggregate_tok_s']} agg t/s)"
            for mid, r in results.items()
        )
        print(f"[WAVE {index}/{len(waves)} DONE in {time.perf_counter()-started:.1f}s] {summary}", flush=True)

    total_inf_s = round(time.perf_counter() - t_total0, 1)
    print(f"=== ALL {len(all_runs)} MODELS FINISHED in {total_inf_s}s | Free VRAM={get_free_vram_mib()} MiB ===", flush=True)

    if args.grade_part_b:
        started = time.perf_counter()
        grades = run_parallel_part_b_grading(suite, rubrics, all_runs, output_dir, judge_workers=args.judge_workers)
        print(f"=== PARALLEL PART B BLIND GRADING COMPLETE ({len(grades)} items in {time.perf_counter()-started:.1f}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
