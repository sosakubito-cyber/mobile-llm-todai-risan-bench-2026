#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate publication-grade 300-DPI 16:9 benchmark charts from data/master_26models_summary.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_JSON = ROOT_DIR / "data" / "master_26models_summary.json"
ASSETS_DIR = ROOT_DIR / "assets"

FONT_CANDIDATES = [
    "BIZ UDPGothic",
    "Yu Gothic",
    "Meiryo",
    "Noto Sans JP",
    "Noto Sans CJK JP",
    "Hiragino Sans",
    "IPAexGothic",
    "MS Gothic",
]

TIER_COLORS = {
    "D0": "#334155",  # Slate / Navy Gray (PC Reference)
    "S3": "#4338CA",  # Indigo (12GB+ Flagship Smartphone)
    "S2": "#0D9488",  # Emerald / Teal (6-8GB Standard Smartphone)
    "S1": "#D97706",  # Amber (4-6GB Light Smartphone)
}


def configure_fonts() -> str:
    """Select the cleanest available Japanese/Latin sans-serif font across platforms."""
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for cand in FONT_CANDIDATES:
        if cand in available:
            chosen = cand
            break
    if chosen:
        plt.rcParams["font.family"] = chosen
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.facecolor"] = "#FAFAFC"
    plt.rcParams["savefig.facecolor"] = "#FFFFFF"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8
    return chosen or "default"


def is_bonsai(row: dict) -> bool:
    return "bonsai" in row["model_id"].lower()


def clean_short_name(row: dict, lang: str) -> str:
    """Short readable label without redundant suffix noise."""
    mid = row["model_id"]
    mapping_en = {
        "inkling-2-mini-q8": "Inkling-2-Mini-pi-adapted (Q8_0, PC)",
        "bonsai-2.5-27b": "Ternary-Bonsai-2.5-27B (1.76b)",
        "qwen3.5-9b-think": "Qwen3.5-9B (Q4_K_M, /think)",
        "qwen3.5-4b-think": "Qwen3.5-4B (Q4_K_M, /think)",
        "gemma-4-e4b-it": "Gemma-4-E4B-IT (Q4_K_M, /think)",
        "bonsai-2-9b": "Ternary-Bonsai-2-9B (1.78b)",
        "qwen3-swallow-8b-rl": "Qwen3-Swallow-8B-RL-v0.2 (Q4_K_M)",
        "bonsai-1bit-27b": "Bonsai-27B (Q1_0 1-bit, 1.13b)",
        "llm-jp-4.1-8b-thinking": "LLM-jp-4.1-8B-Thinking (Q4_K_M)",
        "bonsai-2-4b": "Ternary-Bonsai-2-4B (1.81b)",
        "qwen3-8b": "Qwen3-8B (Ollama Q4_K_M, /think)",
        "gemma-4-e2b-it": "Gemma-4-E2B-IT (Q4_K_M, /think)",
        "qwen3-4b-think": "Qwen3-4B (Q4_K_M, /think)",
        "smollm3-3b-think": "SmolLM3-3B (Q4_K_M, /think)",
        "ministral-3-3b-reasoning": "Ministral-3-3B-Reasoning (Q4_K_M)",
        "qwen3-1.7b": "Qwen3-1.7B (Q4_K_M, /think)",
        "qwen3-4b-nothink": "Qwen3-4B (Q4_K_M, /no_think)",
        "lfm2.5-8b-a1b": "LFM2.5-8B-A1B (MoE 1.5B act.)",
        "deepseek-r1-8b": "DeepSeek-R1-8B (Ollama Q4_K_M)",
        "qwen3.5-2b-think": "Qwen3.5-2B (Q4_K_M, /think)",
        "sarashina2.2-3b": "Sarashina2.2-3B-Instruct (Q4_K_M)",
        "gemma-3-4b-it": "Gemma-3-4B-IT (Q4_K_M)",
        "bonsai-2-2b": "Ternary-Bonsai-2-2B (1.83b)",
        "llama3.1-8b": "Llama-3.1-8B-Instruct (Ollama)",
        "phi-4-mini": "Phi-4-mini-instruct (Q4_K_M)",
        "phi-4-mini-reasoning": "Phi-4-mini-reasoning (Q4_K_M)",
    }
    mapping_ja = dict(mapping_en)
    mapping_ja["inkling-2-mini-q8"] = "Inkling-2-Mini-pi-adapted (Q8_0, PC基準)"
    mapping_ja["sarashina2.2-3b"] = "Sarashina2.2-3B-Instruct (日本語特化)"
    return (mapping_ja if lang == "ja" else mapping_en).get(mid, row["display_name"])


def plot_leaderboard(data: dict, lang: str, out_path: Path) -> None:
    rows = data["master_26_scoreboard_ranked"]
    # Plot descending from top to bottom
    rows_plot = list(reversed(rows))
    y = np.arange(len(rows_plot))
    scores = [r["todai_risan_550"] for r in rows_plot]
    colors = [TIER_COLORS[r["tier"]] for r in rows_plot]

    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    fig.subplots_adjust(left=0.265, right=0.965, top=0.810, bottom=0.085)

    ax.set_axisbelow(True)
    ax.grid(axis="x", linestyle="-", linewidth=0.6, color="#E2E8F0", alpha=0.9, zorder=1)

    bars = ax.barh(y, scores, height=0.68, color=colors, edgecolor="none", zorder=3)
    for idx, (bar, r) in enumerate(zip(bars, rows_plot)):
        if is_bonsai(r):
            bar.set_edgecolor("#F59E0B")
            bar.set_linewidth(1.8)
        elif r["tier"] == "D0":
            bar.set_edgecolor("#0F172A")
            bar.set_linewidth(1.2)

    # Labels on y-axis with mobile rank prefix
    ylabels = []
    for r in rows_plot:
        mr = r.get("mobile_rank")
        prefix = f"#{mr:02d} " if mr is not None else "[PC] "
        badge = " ★" if is_bonsai(r) else ""
        ylabels.append(prefix + clean_short_name(r, lang) + badge)

    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=9.0, color="#0F172A")
    for tick, r in zip(ax.get_yticklabels(), rows_plot):
        if is_bonsai(r) or r.get("mobile_rank") in (1, 2):
            tick.set_fontweight("bold")
        if r["tier"] == "D0":
            tick.set_color("#334155")
            tick.set_fontweight("bold")

    # Value & GGUF size labels on right of each bar (clean pill backdrop so dashed lines stay behind)
    for idx, r in enumerate(rows_plot):
        sc = r["todai_risan_550"]
        sz = r["file_size_gib"]
        tag = f"{sc:.2f} ({sz:.2f} GiB)"
        if is_bonsai(r):
            tag += " [Bonsai]"
        fw = "bold" if (r.get("mobile_rank") in (1, 2) or is_bonsai(r) or r["tier"] == "D0") else "normal"
        col = "#92400E" if is_bonsai(r) else "#1E293B"
        ax.text(
            sc + 4.5, idx, tag, va="center", ha="left", fontsize=8.1, fontweight=fw, color=col, zorder=6,
            bbox=dict(boxstyle="square,pad=0.06", facecolor="#FAFAFC", edgecolor="none", alpha=0.88),
        )

    # Vertical reference lines for 2026 Official UTokyo Thresholds
    refs = [
        (303.39, "#0284C7", ":", 1.6,
         "2026 東大理一 合格最低点\n303.39" if lang == "ja" else "2026 UTokyo Ri-I Min\n303.39",
         (-10, 1.015), "right"),
        (346.09, "#DC2626", "--", 1.9,
         "2026 東大理三 合格最低点\n346.09" if lang == "ja" else "2026 UTokyo Risan Min\n346.09",
         (0, 1.078), "center"),
        (377.79, "#7C3AED", "-.", 1.9,
         "2026 東大理三 合格者平均\n377.79" if lang == "ja" else "2026 UTokyo Risan Mean\n377.79",
         (10, 1.015), "left"),
    ]
    for xval, col, ls, lw, lbl, (dx, y_frac), ha in refs:
        ax.axvline(xval, color=col, linestyle=ls, linewidth=lw, alpha=0.85, zorder=2)
        ax.annotate(
            lbl,
            xy=(xval, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(xval + dx, y_frac),
            textcoords=("data", "axes fraction"),
            ha=ha,
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.9, shrinkA=0, shrinkB=0),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=col, alpha=0.96, lw=0.9),
            annotation_clip=False,
        )

    ax.set_xlim(0, 528)
    ax.set_ylim(-0.65, len(rows_plot) - 0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if lang == "ja":
        ax.set_xlabel("2026年度 東大理三 総合換算点（/ 550 点：共通テスト110点換算 + 東大二次440点）", fontsize=10.5, fontweight="bold", labelpad=8, color="#0F172A")
        fig.suptitle(
            "スマートフォン動作ローカルLLM 26構成：2026年度 共通テスト・東大理三 総合ベンチマーク",
            x=0.03, y=0.968, ha="left", fontsize=15.0, fontweight="bold", color="#0F172A",
        )
        fig.text(
            0.03, 0.922,
            "1.76-bit Ternary-Bonsai-2.5-27B (387.58) と Qwen3.5-9B (377.95) がモバイル帯で東大理三 合格者平均 (377.79) を突破",
            fontsize=10.2, color="#475569", ha="left",
        )
        legend_handles = [
            mpatches.Patch(color=TIER_COLORS["D0"], label="D0: PC比較アンカー (32GB+ VRAM)"),
            mpatches.Patch(color=TIER_COLORS["S3"], label="S3: ハイエンドスマホ (12GB+ RAM)"),
            mpatches.Patch(color=TIER_COLORS["S2"], label="S2: 標準スマホ (6–8GB RAM)"),
            mpatches.Patch(color=TIER_COLORS["S1"], label="S1: 軽量スマホ (4–6GB RAM)"),
            mpatches.Patch(facecolor="#FFFFFF", edgecolor="#F59E0B", linewidth=1.8, label="★ Bonsai 超低ビット (1.13–1.83 bpw)"),
        ]
        footer = "出典: 2026年度 大学入学共通テスト (52問) + 東大前期二次試験 (17問) | Wave 1-2 アンカーブラインド較正 r=0.9905, MAE=0.86点"
    else:
        ax.set_xlabel("2026 UTokyo Science III (Todai Risan) Composite Score (/ 550: Stage 1 /110 + Stage 2 /440)", fontsize=10.5, fontweight="bold", labelpad=8, color="#0F172A")
        fig.suptitle(
            "26 Smartphone Local LLMs on the 2026 University of Tokyo Science III (Todai Risan) Benchmark",
            x=0.03, y=0.968, ha="left", fontsize=14.8, fontweight="bold", color="#0F172A",
        )
        fig.text(
            0.03, 0.922,
            "1.76-bit Ternary-Bonsai-2.5-27B (387.58) & Qwen3.5-9B (377.95) exceed the 2026 Todai Risan admitted mean (377.79) under 5.6 GiB",
            fontsize=10.0, color="#475569", ha="left",
        )
        legend_handles = [
            mpatches.Patch(color=TIER_COLORS["D0"], label="D0: Desktop PC Anchor (32GB+ VRAM)"),
            mpatches.Patch(color=TIER_COLORS["S3"], label="S3: Flagship Phone (12GB+ RAM)"),
            mpatches.Patch(color=TIER_COLORS["S2"], label="S2: Standard Phone (6–8GB RAM)"),
            mpatches.Patch(color=TIER_COLORS["S1"], label="S1: Light Phone (4–6GB RAM)"),
            mpatches.Patch(facecolor="#FFFFFF", edgecolor="#F59E0B", linewidth=1.8, label="★ Bonsai Ultra-Low-Bit (1.13–1.83 bpw)"),
        ]
        footer = "Source: 2026 DNC Kyotsu Test (52 items) + UTokyo Stage 2 Exam (17 items) | Cross-wave anchor calibration r=0.9905, MAE=0.86 pts"

    ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fontsize=8.6,
    )
    fig.text(0.965, 0.015, footer, ha="right", fontsize=8.0, color="#64748B")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def compute_pareto_frontier(mobile_rows: list[dict]) -> list[dict]:
    """Return Pareto-optimal points maximizing score for a given file size."""
    sorted_rows = sorted(mobile_rows, key=lambda r: (r["file_size_gib"], -r["todai_risan_550"]))
    frontier = []
    best_score = -1.0
    for r in sorted_rows:
        if r["todai_risan_550"] > best_score:
            frontier.append(r)
            best_score = r["todai_risan_550"]
    return frontier


def plot_pareto(data: dict, lang: str, out_path: Path) -> None:
    all_rows = data["master_26_scoreboard_ranked"]
    mobile_rows = [r for r in all_rows if r["tier"] != "D0"]
    pc_anchor = next(r for r in all_rows if r["tier"] == "D0")
    frontier = compute_pareto_frontier(mobile_rows)

    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.965, top=0.855, bottom=0.105)

    # Shaded device RAM zones on x-axis
    ax.axvspan(0.25, 1.5, color="#FEF3C7", alpha=0.25, zorder=0)
    ax.axvspan(1.5, 3.2, color="#CCFBF1", alpha=0.24, zorder=0)
    ax.axvspan(3.2, 6.05, color="#E0E7FF", alpha=0.24, zorder=0)

    zone_labels = (
        [(0.88, "4–6GB 軽量スマホ帯\n(~1.5 GiB以下)", "#92400E"),
         (2.35, "6–8GB 標準スマホ帯\n(1.5–3.2 GiB)", "#0F766E"),
         (4.62, "12GB+ ハイエンドスマホ帯\n(3.2–6.0 GiB)", "#3730A3")]
        if lang == "ja" else
        [(0.88, "4–6GB Light Phone Zone\n(< 1.5 GiB)", "#92400E"),
         (2.35, "6–8GB Standard Phone Zone\n(1.5–3.2 GiB)", "#0F766E"),
         (4.62, "12GB+ Flagship Phone Zone\n(3.2–6.0 GiB)", "#3730A3")]
    )
    for zx, ztxt, zcol in zone_labels:
        ax.text(zx, 439, ztxt, ha="center", va="top", fontsize=8.8, fontweight="bold", color=zcol, alpha=0.92)

    ax.grid(True, linestyle="-", linewidth=0.6, color="#CBD5E1", alpha=0.65, zorder=1)

    # Pareto frontier line
    fx = [r["file_size_gib"] for r in frontier]
    fy = [r["todai_risan_550"] for r in frontier]
    ax.plot(
        fx, fy, color="#F59E0B", linewidth=2.6, linestyle="-", alpha=0.92, zorder=3,
        label="パレート最適フロンティア (Pareto Frontier)" if lang == "ja" else "Pareto Frontier",
    )

    # Reference lines
    ax.axhline(377.79, color="#7C3AED", linestyle="-.", linewidth=1.7, zorder=2)
    ax.axhline(346.09, color="#DC2626", linestyle="--", linewidth=1.7, zorder=2)
    ax.axhline(303.39, color="#0284C7", linestyle=":", linewidth=1.4, zorder=2)

    if lang == "ja":
        ax.text(0.30, 381.8, "2026 東大理三 合格者平均 (377.79)", fontsize=8.7, fontweight="bold", color="#7C3AED")
        ax.text(0.30, 350.0, "2026 東大理三 合格最低点 (346.09)", fontsize=8.7, fontweight="bold", color="#DC2626")
        ax.text(0.30, 307.2, "2026 東大理一 合格最低点 (303.39)", fontsize=8.4, fontweight="bold", color="#0284C7")
    else:
        ax.text(0.30, 381.8, "2026 UTokyo Risan Admitted Mean (377.79)", fontsize=8.7, fontweight="bold", color="#7C3AED")
        ax.text(0.30, 350.0, "2026 UTokyo Risan Pass Min (346.09)", fontsize=8.7, fontweight="bold", color="#DC2626")
        ax.text(0.30, 307.2, "2026 UTokyo Ri-I Pass Min (303.39)", fontsize=8.4, fontweight="bold", color="#0284C7")

    # Scatter points
    for r in mobile_rows:
        col = TIER_COLORS[r["tier"]]
        if is_bonsai(r):
            ax.scatter(
                r["file_size_gib"], r["todai_risan_550"],
                s=190, marker="D", color=col, edgecolor="#F59E0B", linewidth=2.2, zorder=5,
            )
        else:
            ax.scatter(
                r["file_size_gib"], r["todai_risan_550"],
                s=125, marker="o", color=col, edgecolor="#FFFFFF", linewidth=1.3, zorder=4,
            )

    # Carefully placed non-overlapping annotations for key models
    annotations = {
        "bonsai-2.5-27b": (
            f"Ternary-Bonsai-2.5-27B\n5.58 GiB -> 387.6",
            (4.78, 405.5), "center", "#92400E", True,
        ),
        "qwen3.5-9b-think": (
            f"Qwen3.5-9B (Q4_K_M)\n5.29 GiB -> 378.0",
            (4.25, 362.5), "right", "#312E81", True,
        ),
        "qwen3.5-4b-think": (
            f"Qwen3.5-4B (Q4_K_M)\n2.55 GiB -> 297.8",
            (2.85, 326.0), "center", "#0F766E", True,
        ),
        "bonsai-2-9b": (
            f"Ternary-Bonsai-2-9B\n1.86 GiB -> 291.8",
            (1.68, 326.0), "center", "#92400E", True,
        ),
        "bonsai-2-4b": (
            f"Ternary-Bonsai-2-4B\n0.88 GiB -> 261.0",
            (0.95, 224.0), "center", "#92400E", True,
        ),
        "bonsai-1bit-27b": (
            f"Bonsai-27B 1-bit\n3.54 GiB -> 267.8",
            (3.52, 232.0), "center", "#3730A3", False,
        ),
        "qwen3-swallow-8b-rl": (
            f"Qwen3-Swallow-8B-RL\n4.68 GiB -> 281.7",
            (4.32, 319.0), "center", "#312E81", False,
        ),
        "llm-jp-4.1-8b-thinking": (
            f"LLM-jp-4.1-8B-Thinking\n5.12 GiB -> 265.1",
            (5.32, 224.0), "center", "#312E81", False,
        ),
        "gemma-4-e4b-it": (
            f"Gemma-4-E4B-IT\n4.64 GiB -> 295.1",
            (3.75, 291.0), "right", "#312E81", False,
        ),
        "qwen3-8b": (
            f"Qwen3-8B (Ollama)\n4.87 GiB -> 256.0",
            (5.96, 260.0), "right", "#475569", False,
        ),
        "bonsai-2-2b": (
            f"Bonsai-2-2B\n0.40 GiB -> 116.8",
            (0.55, 83.0), "center", "#92400E", False,
        ),
        "qwen3-1.7b": (
            f"Qwen3-1.7B\n1.03 GiB -> 170.7",
            (0.85, 140.0), "right", "#92400E", False,
        ),
        "smollm3-3b-think": (
            f"SmolLM3-3B\n1.78 GiB -> 189.9",
            (1.38, 188.0), "right", "#0F766E", False,
        ),
        "gemma-4-e2b-it": (
            f"Gemma-4-E2B\n2.89 GiB -> 230.0",
            (2.89, 200.0), "center", "#0F766E", False,
        ),
        "phi-4-mini-reasoning": (
            f"Phi-4-mini-reasoning\n2.32 GiB -> 74.6",
            (2.90, 74.6), "left", "#64748B", False,
        ),
    }

    by_id = {r["model_id"]: r for r in mobile_rows}
    for mid, (txt, (tx, ty), ha, col, bold) in annotations.items():
        r = by_id[mid]
        ax.annotate(
            txt,
            xy=(r["file_size_gib"], r["todai_risan_550"]),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=8.0 if bold else 7.4,
            fontweight="bold" if bold else "normal",
            color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9, alpha=0.82, shrinkA=2, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=col if bold else "#CBD5E1", alpha=0.94, lw=0.9 if bold else 0.7),
            zorder=6,
        )

    ax.set_xlim(0.25, 6.05)
    ax.set_ylim(50, 446)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if lang == "ja":
        ax.set_xlabel("GGUF モデルファイル容量 (GiB) — モバイル端末実用域 (0.3–6.0 GiB)", fontsize=10.8, fontweight="bold", labelpad=8)
        ax.set_ylabel("2026年度 東大理三 総合換算点 (/ 550点)", fontsize=10.8, fontweight="bold", labelpad=8)
        fig.suptitle(
            "モデル容量 (GiB) vs 東大理三総合点：パレート最適フロンティア (モバイル25構成)",
            x=0.04, y=0.96, ha="left", fontsize=15.2, fontweight="bold", color="#0F172A",
        )
        fig.text(
            0.04, 0.916,
            "1.76–1.81 bit Ternary量子化 (Bonsai 2/2.5) が0.88–5.58 GiB全域でパレート最適を牽引し、4B級・9B級 Qwen3.5 が実用上位を形成",
            fontsize=10.2, color="#475569",
        )
        pc_note = f"PC比較アンカー (枠外): Inkling-2-Mini 26B Q8_0 = {pc_anchor['todai_risan_550']:.2f}/550 @ {pc_anchor['file_size_gib']:.2f} GiB"
        legend_handles = [
            plt.Line2D([0], [0], color="#F59E0B", lw=2.6, label="パレート最適フロンティア"),
            plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#4338CA", markeredgecolor="#F59E0B", markeredgewidth=2, markersize=9, label="Bonsai 1-bit / Ternary (◆)"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TIER_COLORS["S3"], markersize=8.5, label="S3: 12GB+ ハイエンドスマホ"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TIER_COLORS["S2"], markersize=8.5, label="S2: 6–8GB 標準スマホ"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TIER_COLORS["S1"], markersize=8.5, label="S1: 4–6GB 軽量スマホ"),
        ]
    else:
        ax.set_xlabel("GGUF Model Footprint (GiB) — On-Device Mobile Zone (0.3–6.0 GiB)", fontsize=10.8, fontweight="bold", labelpad=8)
        ax.set_ylabel("2026 UTokyo Science III Composite Score (/ 550)", fontsize=10.8, fontweight="bold", labelpad=8)
        fig.suptitle(
            "GGUF Size (GiB) vs. Todai Risan Score (/550): Mobile Pareto Frontier Across 25 Models",
            x=0.04, y=0.96, ha="left", fontsize=15.0, fontweight="bold", color="#0F172A",
        )
        fig.text(
            0.04, 0.916,
            "1.76–1.81 bpw Ternary quantization (Bonsai 2/2.5) dominates the size-accuracy frontier alongside Qwen3.5-4B & Qwen3.5-9B (Q4_K_M)",
            fontsize=10.0, color="#475569",
        )
        pc_note = f"Off-chart PC Anchor: Inkling-2-Mini 26B Q8_0 = {pc_anchor['todai_risan_550']:.2f}/550 @ {pc_anchor['file_size_gib']:.2f} GiB"
        legend_handles = [
            plt.Line2D([0], [0], color="#F59E0B", lw=2.6, label="Pareto Frontier"),
            plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#4338CA", markeredgecolor="#F59E0B", markeredgewidth=2, markersize=9, label="Bonsai 1-bit / Ternary (◆)"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TIER_COLORS["S3"], markersize=8.5, label="S3: 12GB+ Flagship Phone"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TIER_COLORS["S2"], markersize=8.5, label="S2: 6–8GB Standard Phone"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TIER_COLORS["S1"], markersize=8.5, label="S1: 4–6GB Light Phone"),
        ]

    ax.legend(
        handles=legend_handles,
        loc="lower right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fontsize=8.6,
    )
    fig.text(0.075, 0.018, pc_note, fontsize=8.4, fontweight="bold", color="#334155")
    fig.text(0.965, 0.018, "Mobile zone (0.40–5.58 GiB); 25 smartphone-capable configs plotted.", ha="right", fontsize=8.0, color="#64748B")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_subject_heatmap(data: dict, lang: str, out_path: Path) -> None:
    rep_ids = [
        "inkling-2-mini-q8",
        "bonsai-2.5-27b",
        "qwen3.5-9b-think",
        "qwen3.5-4b-think",
        "gemma-4-e4b-it",
        "bonsai-2-9b",
        "qwen3-swallow-8b-rl",
        "llm-jp-4.1-8b-thinking",
        "sarashina2.2-3b",
    ]
    by_id = {r["model_id"]: r for r in data["master_26_scoreboard_ranked"]}
    rows = [by_id[mid] for mid in rep_ids]

    row_labels_ja = {
        "inkling-2-mini-q8": "Inkling-2-Mini 26B [PC基準 / 25.91G]",
        "bonsai-2.5-27b": "Ternary-Bonsai-2.5-27B [1.76b / 5.58G]",
        "qwen3.5-9b-think": "Qwen3.5-9B [Q4_K_M / 5.29G]",
        "qwen3.5-4b-think": "Qwen3.5-4B [Q4_K_M / 2.55G]",
        "gemma-4-e4b-it": "Gemma-4-E4B-IT [Q4_K_M / 4.64G]",
        "bonsai-2-9b": "Ternary-Bonsai-2-9B [1.78b / 1.86G]",
        "qwen3-swallow-8b-rl": "Qwen3-Swallow-8B-RL [Q4_K_M / 4.68G]",
        "llm-jp-4.1-8b-thinking": "LLM-jp-4.1-8B-Thinking [Q4_K_M / 5.12G]",
        "sarashina2.2-3b": "Sarashina2.2-3B-Instruct [日本語特化 / 1.92G]",
    }
    row_labels_en = {
        "inkling-2-mini-q8": "Inkling-2-Mini 26B [PC Anchor / 25.91G]",
        "bonsai-2.5-27b": "Ternary-Bonsai-2.5-27B [1.76b / 5.58G]",
        "qwen3.5-9b-think": "Qwen3.5-9B [Q4_K_M / 5.29G]",
        "qwen3.5-4b-think": "Qwen3.5-4B [Q4_K_M / 2.55G]",
        "gemma-4-e4b-it": "Gemma-4-E4B-IT [Q4_K_M / 4.64G]",
        "bonsai-2-9b": "Ternary-Bonsai-2-9B [1.78b / 1.86G]",
        "qwen3-swallow-8b-rl": "Qwen3-Swallow-8B-RL [Q4_K_M / 4.68G]",
        "llm-jp-4.1-8b-thinking": "LLM-jp-4.1-8B-Thinking [Q4_K_M / 5.12G]",
        "sarashina2.2-3b": "Sarashina2.2-3B-Instruct [JA Spec. / 1.92G]",
    }

    if lang == "ja":
        col_labels = [
            "共通テスト\n(52問 %)",
            "東大数学\n(/120)",
            "東大英語\n(/120)",
            "東大現代文\n(/40)",
            "東大古文\n(/20)",
            "東大漢文\n(/20)",
            "東大物理\n(/60)",
            "東大化学\n(/60)",
            "東大理三総合\n(/550)",
        ]
    else:
        col_labels = [
            "Kyotsu Test\n(52 items %)",
            "UTokyo Math\n(/120)",
            "UTokyo Eng\n(/120)",
            "Modern JA\n(/40)",
            "Classical Kobun\n(/20)",
            "Kanbun\n(/20)",
            "Physics\n(/60)",
            "Chemistry\n(/60)",
            "Composite\n(/550)",
        ]

    pct_matrix = np.zeros((len(rows), len(col_labels)))
    text_matrix = [[""] * len(col_labels) for _ in range(len(rows))]

    for i, r in enumerate(rows):
        pb = r["part_b_per_q"]
        gendai = pb["T-KOK-1"]["score"]
        kobun = pb["T-KOK-2"]["score"]
        kanbun = pb["T-KOK-3"]["score"]

        vals = [
            (r["kyotsu_pct"], f"{r['kyotsu_pct']:.1f}%\n({r['kyotsu_correct']}/52)"),
            (r["todai_math_120"] / 120.0 * 100.0, f"{r['todai_math_120']/120*100:.1f}%\n({r['todai_math_120']:.0f}/120)"),
            (r["todai_english_120"] / 120.0 * 100.0, f"{r['todai_english_120']/120*100:.1f}%\n({r['todai_english_120']:.0f}/120)"),
            (gendai / 40.0 * 100.0, f"{gendai/40*100:.1f}%\n({gendai:.0f}/40)"),
            (kobun / 20.0 * 100.0, f"{kobun/20*100:.1f}%\n({kobun:.0f}/20)"),
            (kanbun / 20.0 * 100.0, f"{kanbun/20*100:.1f}%\n({kanbun:.0f}/20)"),
            (r["todai_physics_60"] / 60.0 * 100.0, f"{r['todai_physics_60']/60*100:.1f}%\n({r['todai_physics_60']:.0f}/60)"),
            (r["todai_chemistry_60"] / 60.0 * 100.0, f"{r['todai_chemistry_60']/60*100:.1f}%\n({r['todai_chemistry_60']:.0f}/60)"),
            (r["todai_risan_550"] / 550.0 * 100.0, f"{r['todai_risan_550']:.2f}\n({r['todai_risan_550']/550*100:.1f}%)"),
        ]
        for j, (pct, txt) in enumerate(vals):
            pct_matrix[i, j] = pct
            text_matrix[i][j] = txt

    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    fig.subplots_adjust(left=0.255, right=0.915, top=0.805, bottom=0.095)

    im = ax.imshow(pct_matrix, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")

    # Separator lines between Kyotsu, Stage 2 subjects, and Composite
    ax.axvline(0.5, color="#FFFFFF", linewidth=2.8)
    ax.axvline(7.5, color="#0F172A", linewidth=2.2)
    ax.axhline(0.5, color="#0F172A", linewidth=1.8)

    # White grid between cells
    ax.set_xticks(np.arange(len(col_labels) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.xaxis.tick_top()

    ylabels = [(row_labels_ja if lang == "ja" else row_labels_en)[r["model_id"]] for r in rows]
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(ylabels, fontsize=9.2, color="#0F172A")
    for idx, tick in enumerate(ax.get_yticklabels()):
        if idx in (0, 1, 2):
            tick.set_fontweight("bold")

    for i in range(len(rows)):
        for j in range(len(col_labels)):
            val = pct_matrix[i, j]
            txt_color = "#FFFFFF" if val >= 58 else "#0F172A"
            fw = "bold" if (j == 8 or val >= 80 or (j == 4 and val >= 20)) else "normal"
            ax.text(j, i, text_matrix[i][j], ha="center", va="center", fontsize=8.8, fontweight=fw, color=txt_color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.025)
    cbar.set_label("得点率 (%)" if lang == "ja" else "Score Rate (%)", fontsize=9.8, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.5)

    if lang == "ja":
        fig.suptitle(
            "代表9モデルの科目別プロファイル：共通テスト・東大二次（数学・英語・現代文・古文・漢文・物理・化学）",
            x=0.03, y=0.96, ha="left", fontsize=14.5, fontweight="bold", color="#0F172A",
        )
        fig.text(
            0.03, 0.912,
            "1.76b Bonsai-2.5は英語(103/120)・漢文(20/20)でPC基準超え、Qwen3.5-9Bは物理(41/60)・化学(37/60)でモバイル首位。全モデル共通のボトルネックは古文。",
            fontsize=9.6, color="#475569",
        )
        footer = "注: 現代文(40点)・古文(20点)・漢文(20点)の計80点が東大国語、物理(60点)・化学(60点)が東大理科。全セルに得点率と素点を併記。"
    else:
        fig.suptitle(
            "Subject-Level Capability Matrix Across 9 Representative Models (2026 Kyotsu + UTokyo Stage 2)",
            x=0.03, y=0.96, ha="left", fontsize=14.5, fontweight="bold", color="#0F172A",
        )
        fig.text(
            0.03, 0.912,
            "Bonsai-2.5-27B leads English (103/120) & Kanbun (20/20); Qwen3.5-9B leads Science (78/120); Classical Japanese (Kobun) remains the shared bottleneck.",
            fontsize=9.5, color="#475569",
        )
        footer = "Note: Modern JA (40) + Kobun (20) + Kanbun (20) = Kokugo (/80); Physics (60) + Chemistry (60) = Science (/120). Each cell shows percentage and raw points."

    fig.text(0.915, 0.02, footer, ha="right", fontsize=8.0, color="#64748B")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    font_used = configure_fonts()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))

    outputs = [
        ("leaderboard_26models_ja.png", lambda p: plot_leaderboard(data, "ja", p)),
        ("leaderboard_26models_en.png", lambda p: plot_leaderboard(data, "en", p)),
        ("pareto_size_vs_score_ja.png", lambda p: plot_pareto(data, "ja", p)),
        ("pareto_size_vs_score_en.png", lambda p: plot_pareto(data, "en", p)),
        ("subject_comparison_ja.png", lambda p: plot_subject_heatmap(data, "ja", p)),
        ("subject_comparison_en.png", lambda p: plot_subject_heatmap(data, "en", p)),
    ]
    for fname, fn in outputs:
        out_path = ASSETS_DIR / fname
        fn(out_path)
        print(f"Generated {out_path} ({out_path.stat().st_size // 1024} KB) using font={font_used}")


if __name__ == "__main__":
    main()
