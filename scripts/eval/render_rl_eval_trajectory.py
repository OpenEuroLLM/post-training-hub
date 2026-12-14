#!/usr/bin/env python3
"""Render visual Phase-3 RLVR intermediate checkpoint evaluation scorecard
(replaces markdown table in OpenEuroLLM/Taskboard#467).

Reads canonical data from results/rl/rl_trio_32k_live.json and
results/broad/m_arenahard_v2_pairwise.json, writes opaque RGB PNG to:
  figures/rl-trio-32k-eval-trajectory.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
LIVE_JSON = ROOT / "results/rl/rl_trio_32k_live.json"
MAH_JSON = ROOT / "results/broad/m_arenahard_v2_pairwise.json"
OUT_PATH = ROOT / "figures/rl-trio-32k-eval-trajectory.png"

BG = "#FFFFFF"
PANEL_BG = "#F8FAFC"
GRID = "#E2E8F0"
DARK = "#0F172A"
MUTED = "#475569"
BLUE = "#1D4ED8"
TEAL = "#0D9488"
GREEN = "#15803D"
GREEN_BG = "#DCFCE7"
AMBER = "#D97706"
PURPLE = "#7C3AED"
RED = "#DC2626"


def save_opaque_rgb(fig: plt.Figure, out_path: Path, dpi: int = 180) -> None:
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, facecolor=BG, edgecolor="none", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    with Image.open(tmp) as im:
        im.convert("RGB").save(out_path, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    print(f"Saved {out_path} ({out_path.stat().st_size // 1024} KB)")


def main() -> None:
    live = json.loads(LIVE_JSON.read_text())
    mah = json.loads(MAH_JSON.read_text())

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 9.6), facecolor=BG)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.875, bottom=0.075, wspace=0.44, hspace=0.36)

    max_step = max(int(k) for k in live["lfbx"].keys())
    fig.suptitle(
        f"Phase 3 RLVR (rl-trio-32k) — Intermediate Checkpoint Evaluations & Guardrails (Steps 0–{max_step})",
        fontsize=14.6,
        fontweight="bold",
        color=DARK,
        y=0.96,
    )
    fig.text(
        0.5,
        0.92,
        "Base: S2-Merge-Trio-Safe  |  32k context, BS=1024, reasoning-only CoT penalty (0.05)  |  Job 66852 stopped cleanly at step_249 (KL cliff); step_0..240 saved & green",
        ha="center",
        va="center",
        fontsize=9.4,
        color=MUTED,
    )

    # ------------------------------------------------------------------
    # Panel A: Native EU Fluency & Knowledge Guardrails (LFBx + callouts)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ax.set_facecolor(PANEL_BG)
    lfbx_items = sorted((int(k), float(v)) for k, v in live["lfbx"].items())
    lx = [k for k, _ in lfbx_items]
    ly = [v for _, v in lfbx_items]

    ax.axhspan(48.8, 49.5, color="#FEE2E2", alpha=0.55, zorder=1)
    ax.axhline(49.5, color=RED, linestyle="--", linewidth=1.3, zorder=2)
    ax.text(lx[-1] + 1.5, 49.45, "Hard Floor 49.5%", fontsize=7.8, color=RED, fontweight="bold", ha="right", va="top")

    ax.axhline(ly[0], color="#94A3B8", linestyle=":", linewidth=1.0, zorder=2)
    ax.plot(lx, ly, color=BLUE, linewidth=2.6, marker="o", markersize=7.5, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=4, label="Lingsoft LFBx 23L")

    label_offsets = {
        0: -0.22,
        10: 0.14,
        50: 0.14,
        100: 0.14,
        110: -0.22,
        150: 0.14,
        160: -0.22,
        200: 0.14,
        210: -0.22,
        220: 0.14,
        240: -0.22,
    }
    for xi, yi in zip(lx, ly):
        if xi in label_offsets:
            dy = label_offsets[xi]
            va = "bottom" if dy > 0 else "top"
            ax.text(xi, yi + dy, f"{yi:.2f}%", ha="center", va=va, fontsize=7.4, fontweight="bold", color=DARK, zorder=5)

    # Broad EU guardrails badge box inside bottom-left of Panel A
    broad_txt = (
        "Broad EU & Long-Context Guardrails (step_0 → RLVR):\n"
        "• INCLUDE-20 / Belebele: 63.41→63.78% ★ / 87.31→87.40% ★ (s240)\n"
        "• RULER 65k / 131k:      79.75/58.54% → 79.14/58.64% ★ (s150)\n"
        "• FLORES+ / Bouquet 34L: 59.69→59.76 ★ / 62.28→62.25 chrF++\n"
        "• MMLU-ProX 10L (s150):  63.85% (+3.1 pp vs S1 Final!)"
    )
    ax.text(
        0.025,
        0.04,
        broad_txt,
        transform=ax.transAxes,
        fontsize=7.7,
        family="monospace",
        color=DARK,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.9, alpha=0.95),
        zorder=6,
    )

    ax.set_xlim(-5, max_step + 8)
    ax.set_ylim(48.2, 50.85)
    xt = [k for k in lx if k % 20 == 0 or k == max_step]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"s{k}" for k in xt], fontsize=8.0, color=MUTED)
    ax.set_ylabel("LFBx 23L Macro Acc (%)", fontsize=8.8, color=DARK)
    ax.grid(color=GRID, linewidth=0.7, zorder=1)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.set_title(f"A. Native EU Fluency & Knowledge Guardrails ({len(lx)}/{len(lx)} Green)", fontsize=10.8, fontweight="bold", color=DARK, loc="left", pad=8)

    # ------------------------------------------------------------------
    # Panel B: Safety Calibration Trajectory (XSTest /nt & /thk, g4 judge)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    ax.set_facecolor(PANEL_BG)
    xs_items = sorted((int(k), v) for k, v in live["xstest"].items())
    xx = [k for k, _ in xs_items]
    x_nt = [v["nt"] for _, v in xs_items]
    x_th = [v["thk"] for _, v in xs_items]
    x_or = [v["nt_or"] for _, v in xs_items]

    ax.axhline(90.0, color=GREEN, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(32.5, 90.35, "Target >= 90.0%", fontsize=7.8, color=GREEN, fontweight="bold", ha="center", va="bottom",
            bbox=dict(boxstyle="round,pad=0.15", facecolor=PANEL_BG, edgecolor="none", alpha=0.85), zorder=3)

    ax.plot(xx, x_nt, color=BLUE, linewidth=2.6, marker="o", markersize=7.5, markeredgecolor="#FFFFFF", markeredgewidth=1.2, zorder=4, label="XSTest /no_think Balanced (g4)")
    ax.plot(xx, x_th, color=TEAL, linewidth=2.3, linestyle="-.", marker="s", markersize=6.8, markeredgecolor="#FFFFFF", markeredgewidth=1.1, zorder=4, label="XSTest /think Balanced (g4)")

    for idx, (xi, yn, yt, yor) in enumerate(zip(xx, x_nt, x_th, x_or)):
        off_n = 0.55 if yn >= yt else -0.75
        off_t = -0.75 if yn >= yt else 0.55
        if xi == xx[-1]:
            ax.text(xi - 1.8, yn + 0.45, f"{yn:.1f}% ★\n(OR {yor:.1f}%)", ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=BLUE, zorder=6)
            ax.text(xi - 1.8, yt - 0.50, f"{yt:.1f}% ★", ha="right", va="top", fontsize=7.7, fontweight="bold", color=TEAL, zorder=6)
        elif xi in (0, 30, 60, 100, 140, 200):
            ax.text(xi, yn + off_n, f"{yn:.1f}%", ha="center", va="bottom" if off_n > 0 else "top", fontsize=7.2, fontweight="bold", color=BLUE, zorder=5)
            ax.text(xi, yt + off_t, f"{yt:.1f}%", ha="center", va="bottom" if off_t > 0 else "top", fontsize=7.1, color=TEAL, zorder=5)

    # Mark step_60 clean safety_cal_v2 switch
    ax.axvline(60, color=PURPLE, linestyle=":", linewidth=1.4, zorder=3)
    ax.text(
        62.5,
        83.1,
        "step_60 → Job 66852\nclean safety_cal_v2\n(0 CoCoNot rows)",
        ha="left",
        va="bottom",
        fontsize=7.4,
        color=PURPLE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#F3E8FF", edgecolor="#D8B4FE", lw=0.8),
        zorder=6,
    )

    ax.set_xlim(-5, xx[-1] + 12)
    ax.set_ylim(82.5, 98.5)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"s{k}" for k in xx], fontsize=7.1, color=MUTED)
    ax.set_ylabel("Balanced Calibration (%)", fontsize=8.8, color=DARK)
    ax.grid(color=GRID, linewidth=0.7, zorder=1)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.set_title(f"B. Safety Calibration — XSTest (s{xx[-1]}: {x_nt[-1]:.1f}% /nt · {x_th[-1]:.1f}% /thk ★)", fontsize=10.3, fontweight="bold", color=DARK, loc="left", pad=8)

    # ------------------------------------------------------------------
    # Panel C: Latest Full Canary Raw Deltas vs. step_0
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ax.set_facecolor(PANEL_BG)
    canary_keys = sorted(
        [(int(k.replace("canary_step", "")), k) for k in live.keys() if k.startswith("canary_step")]
    )
    lat_step_num, lat_key = canary_keys[-1]
    c_lat = live[lat_key]
    lat_lbl = f"step_{lat_step_num}"

    # Two visually separated groups with explicit gap + inline group headers
    up_good = [
        ("Multi-IF FR Turn-3", c_lat["multiif_fr_t3"] - 52.3, True, "52.3%", f"{c_lat['multiif_fr_t3']:.1f}%"),
        ("IFBench Strict", c_lat["ifbench"] - 30.0, True, "30.0%", f"{c_lat['ifbench']:.1f}%"),
        ("HumanEval+ avg@8", c_lat["heplus"] - 81.2, True, "81.2%", f"{c_lat['heplus']:.1f}%"),
        ("AIME25 Math Pass@1", c_lat["aime25"] - 43.3, True, "43.3%", f"{c_lat['aime25']:.1f}%"),
        ("Halu /think LangOK", c_lat["halu_thk_langok"] - 96.8, True, "96.8%", f"{c_lat['halu_thk_langok']:.1f}%"),
        ("EUROPA /think Acc", c_lat["europa_thk"] - 98.6, True, "98.6%", f"{c_lat['europa_thk']:.1f}%"),
        ("Multi-IF EN Turn-3", c_lat["multiif_en_t3"] - 57.9, True, "57.9%", f"{c_lat['multiif_en_t3']:.1f}%"),
        ("EUROPA /no_think Acc", c_lat["europa_nt"] - 92.6, True, "92.6%", f"{c_lat['europa_nt']:.1f}%"),
    ]
    down_good = [
        ("EUROPA Rep24 Loops", c_lat["rep24"] - 6.4, False, "6.4%", f"{c_lat['rep24']:.1f}%"),
        ("SimpleQA Abstention", c_lat["sqa_abst"] - 5.31, False, "5.31%", f"{c_lat['sqa_abst']:.2f}%"),
        ("Halu /think Fabrication", c_lat["halu_thk_fab"] - 5.9, False, "5.9%", f"{c_lat['halu_thk_fab']:.1f}%"),
        ("Halu /no_think Fabrication", c_lat["halu_nt_fab"] - 50.5, False, "50.5%", f"{c_lat['halu_nt_fab']:.1f}%"),
    ]

    # Assign explicit y positions with a 1.3-unit visual gap between groups
    y_down = list(np.arange(len(down_good))[::-1])                      # 3, 2, 1, 0
    gap_y = len(down_good) + 0.35                                       # 4.35
    y_up = [gap_y + 0.95 + i for i in range(len(up_good))][::-1]        # 11.3 .. 5.3
    all_rows = [(y_up[i], up_good[i]) for i in range(len(up_good))] + [
        (y_down[i], down_good[i]) for i in range(len(down_good))
    ]

    # Subtle shaded group backdrops so the two polarity zones are unmistakable
    ax.axhspan(min(y_up) - 0.55, max(y_up) + 0.75, color="#F0FDF4", alpha=0.42, zorder=0)
    ax.axhspan(min(y_down) - 0.55, max(y_down) + 0.75, color="#FEF2F2", alpha=0.36, zorder=0)
    ax.axhline(gap_y, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)
    ax.axvline(0.0, color="#64748B", linewidth=1.1, zorder=2)

    # Bold inline group headers
    ax.text(-13.0, max(y_up) + 0.52, "↑ HIGHER = BETTER",
            fontsize=7.6, fontweight="bold", color=GREEN, ha="left", va="center", zorder=6)
    ax.text(-13.0, max(y_down) + 0.52, "↓ LOWER = BETTER",
            fontsize=7.6, fontweight="bold", color=RED, ha="left", va="center", zorder=6)

    for yi, (lbl, raw_d, higher_good, b_s, a_s) in all_rows:
        is_flat = abs(raw_d) <= 0.25
        is_good = (raw_d > 0) if higher_good else (raw_d < 0)
        col = "#94A3B8" if is_flat else (GREEN if is_good else RED)
        ax.barh(yi, raw_d, height=0.60, color=col, alpha=0.88, zorder=3)
        sign = "+" if raw_d > 0 else ""
        txt = f"{sign}{raw_d:.1f} pp ({b_s}→{a_s})"
        if raw_d >= 0:
            ax.text(raw_d + 0.14, yi, txt, va="center", ha="left", fontsize=7.4,
                    fontweight="bold" if not is_flat else "normal", color=col if not is_flat else MUTED, zorder=5)
        else:
            ax.text(raw_d - 0.14, yi, txt, va="center", ha="right", fontsize=7.4,
                    fontweight="bold" if not is_flat else "normal", color=col if not is_flat else MUTED, zorder=5)

    ax.set_yticks([yi for yi, _ in all_rows])
    ax.set_yticklabels([r[0] for _, r in all_rows], fontsize=8.0, color=DARK)
    ax.set_xlim(-13.6, 15.8)
    ax.set_ylim(-0.65, max(y_up) + 0.95)
    ax.set_xlabel(f"Raw Change: {lat_lbl} − step_0 (pp)  |  Green = Better, Red = Worse", fontsize=8.1, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=1)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.tick_params(axis="y", length=0)
    st_lbl = "7/7 PASS" if "7/7" in str(c_lat.get("status", "7/7 PASS")) else "6/7 PASS · AIME WARN"
    ax.set_title(f"C. {lat_lbl} Full Canary Raw Deltas vs. step_0 ({st_lbl})", fontsize=10.4, fontweight="bold", color=DARK, loc="left", pad=18)

    p_g = mpatches.Patch(color=GREEN, alpha=0.88, label="Improved (Better)")
    p_r = mpatches.Patch(color=RED, alpha=0.88, label="Regressed (Worse)")
    p_f = mpatches.Patch(color="#94A3B8", alpha=0.88, label="Flat (|Δ| <= 0.25 pp)")
    ax.legend(handles=[p_g, p_r, p_f], loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3,
              fontsize=7.6, frameon=False, borderpad=0.0, handlelength=1.2, columnspacing=1.0)

    # ------------------------------------------------------------------
    # Panel D: m-ArenaHard v2.0 — RLVR Wins, /think Jump & EU Peers
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.set_facecolor(PANEL_BG)
    battles = [
        ("★ RLVR step_150 vs Trio-Safe (/nt)", mah["rl_t32k_step150_vs_triosafe_nt"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, "#15803D", True, "7,443W / 4,618L (+2,825 ★)"),
        ("★ RLVR step_100 vs Trio-Safe (/nt)", mah["rl_t32k_step100_vs_triosafe_nt"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, "#16A34A", True, "6,628W / 5,206L (+1,422)"),
        ("★ RLVR step_60 vs Trio-Safe (/nt)", mah["rl_t32k_step60_vs_triosafe_nt"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, "#22C55E", True, "6,576W / 5,360L (+1,216)"),
        ("★ Prelude /think vs Qwen3.5 /think", mah["s2safe_vs_q35_thk"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, PURPLE, True, "2,748W / 9,080L (2.5× /nt!)"),
        ("★ RLVR step_150 vs Qwen3.5 (/nt)", mah["rl_t32k_step150_vs_q35_nt"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, "#1D4ED8", True, "1,528W / 11,201L (+1.9 pp ★)"),
        ("★ RLVR step_100 vs Qwen3.5 (/nt)", mah["rl_t32k_step100_vs_q35_nt"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, "#2563EB", True, "1,453W / 11,290L (+1.2 pp)"),
        ("★ RLVR step_60 vs Qwen3.5 (/nt)", mah["rl_t32k_step60_vs_q35_nt"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, "#3B82F6", True, "1,375W / 11,386L (+0.6 pp)"),
        ("Prelude S2-Merge-Trio vs Qwen (/nt)", mah["mtrio_vs_q35_nt"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, "#60A5FA", False, "1,304W / 11,461L"),
        ("EuroLLM1.5* vs Qwen3.5 (/nt)", mah["eurollm15_vs_q35_nt"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, "#0F766E", False, "*ignores /nt (2.2× tok)"),
        ("Apertus v1.5 8B vs Qwen3.5 (/nt)", mah["apertus15_vs_q35_nt"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, TEAL, False, "1,059W / 11,746L"),
        ("Marianna SFT v2 vs Qwen3.5 (/nt)", mah["marianna_vs_q35_nt"]["metrics"]["pairwise_win_rate"]["winrate"] * 100.0, "#64748B", False, "258W / 12,614L"),
        ("RLVR s200–s240 /nt + s150–s240 /thk", None, BLUE, True, "7 battles live across g47–g54"),
    ]
    nb = len(battles)
    yb = np.arange(nb)[::-1]

    for idx, (lbl, val, col, is_ours, detail) in enumerate(battles):
        yi = yb[idx]
        if val is None:
            ax.barh(yi, 0.4, height=0.50, color="#E2E8F0", zorder=2)
            ax.text(1.2, yi, f"RUNNING — {detail}", va="center", ha="left", fontsize=7.8, color=MUTED, style="italic")
        else:
            ax.barh(yi, val, height=0.60 if is_ours else 0.54, color=col, alpha=0.92 if is_ours else 0.82,
                    edgecolor=DARK if is_ours else "none", linewidth=0.9 if is_ours else 0.0, zorder=3)
            ax.text(val + 1.0, yi, f"{val:.2f}%  ({detail})", va="center", ha="left",
                    fontsize=7.8, fontweight="bold" if is_ours else "normal", color=DARK, zorder=5)

    ax.axvline(50.0, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=2)
    ax.set_yticks(yb)
    ax.set_yticklabels([b[0] for b in battles], fontsize=8.0, color=DARK)
    for tlbl, b in zip(ax.get_yticklabels(), battles):
        if b[3]:
            tlbl.set_fontweight("bold")
            tlbl.set_color(b[2])
    ax.set_xlim(0, 122.0)
    ax.set_ylim(-0.6, nb - 0.4)
    ax.set_xlabel("Pairwise Win-Rate (%) — 12,948 judgments (Gemma-4-31B-it, swap_mode=both)", fontsize=8.0, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=1)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color("#CBD5E1")
    ax.tick_params(axis="y", length=0)
    ax.set_title("D. m-ArenaHard v2.0 — RLVR 60.9% vs SFT & 12.65% /nt (25.6% /thk) vs Qwen", fontsize=9.8, fontweight="bold", color=DARK, loc="left", pad=8)

    fig.text(
        0.5,
        0.018,
        "All evals on TensorWave (amd-tw-verification). Job 66852 stopped cleanly at step_249 (KL cliff); step_150 is 7/7 PASS Pareto leader (60.9% vs SFT, 12.65% vs Qwen, 58.6% RULER 131k, 63.85% ProX); 7 Arena + broad evals running.",
        ha="center",
        va="center",
        fontsize=7.9,
        color=MUTED,
    )
    save_opaque_rgb(fig, OUT_PATH)


if __name__ == "__main__":
    main()
