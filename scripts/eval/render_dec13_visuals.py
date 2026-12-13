#!/usr/bin/env python3
"""Render Dec 13 visual-first figures for Phase-2 wrap-up & RLVR kickoff (opaque RGB PNGs):
  1. figures/phase2-lingsoft-lfbx-23l.png
  2. figures/rl-glotlid-n8-difficulty-probe.png
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
ART_DIR = Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae")


def save_rgb(fig: plt.Figure, out_name: str) -> None:
    p_repo = REPO / "figures" / out_name
    tmp = p_repo.with_suffix(".tmp.png")
    p_repo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    im = Image.open(tmp)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3] if im.mode == "RGBA" else None)
        im = bg
    im.save(p_repo, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_repo, ART_DIR / out_name)
    print(f"Rendered {p_repo} ({im.size[0]}x{im.size[1]}, {im.mode})")


def render_lfbx() -> None:
    raw = json.loads((REPO / "results/broad/lingsoft_lfbx_23l.json").read_text())

    order = [
        ("prelude-base",          "Prelude Base 256k",          "#1d4ed8"),
        ("prelude-s1-final",      "S1-final (23.1B trunk)",     "#2563eb"),
        ("prelude-s2-merge-trio", "Merge-Trio (55/25/20)",      "#059669"),
        ("prelude-s2-lc",         "S2-LC Specialist",           "#0ea5e9"),
        ("prelude-s2-merge-8515", "Merge 85/15 (2s × LC)",      "#10b981"),
        ("prelude-s2-4",          "S2-4 Short-Think",           "#0ea5e9"),
        ("prelude-s2-2s-safe",    "S2-2s-safe (Safety-Cal)",    "#0284c7"),
        ("prelude-s2-2s",         "S2-2s (+40M Strip EU)",      "#38bdf8"),
        ("marianna-sft-v2",       "Marianna SFT v2 (37.7B)",    "#64748b"),
        ("eurollm1.5-9b-sft",     "EuroLLM1.5-9B-SFT (peer)",   "#94a3b8"),
        ("qwen3.5-9b",            "Qwen3.5-9B (frontier)",      "#f59e0b"),
        ("apertus-v1.5-8b",       "Apertus v1.5 8B (peer)",     "#94a3b8"),
        ("prelude-dpo-ad",        "Prelude DPO-AD (legacy)",    "#dc2626"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.15, 1.25]})
    fig.patch.set_facecolor("white")

    # Left panel: Overall 23L CF accuracy + Manual 8L marker
    labels = [x[1] for x in order][::-1]
    vals23 = [raw[x[0]]["shared_23l"]["macro_cf_acc_pct"] for x in order][::-1]
    vals_m8 = [raw[x[0]]["shared_manual_8l"]["macro_cf_acc_pct"] for x in order][::-1]
    colors = [x[2] for x in order][::-1]
    y = np.arange(len(labels))

    bars = ax1.barh(y, vals23, height=0.68, color=colors, edgecolor="none", alpha=0.92)
    ax1.scatter(vals_m8, y, color="#0f172a", marker="D", s=26, zorder=5, label="Human-annotated 8L subset")
    ax1.axvline(14.29, color="#94a3b8", ls="--", lw=1.1, label="Random guess (1/7 = 14.3%)")
    ax1.axvline(raw["prelude-base"]["shared_23l"]["macro_cf_acc_pct"], color="#1d4ed8", ls=":", lw=1.0, alpha=0.6)

    for yi, v in zip(y, vals23):
        ax1.text(v + 0.6, yi, f"{v:.2f}%", va="center", ha="left", fontsize=8.5,
                 fontweight="bold" if v >= 49.8 or v < 30 else "normal", color="#0f172a")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlim(0, 60.5)
    ax1.set_xlabel("LFBx Cloze Fluency Accuracy (23 EU Languages, Macro % ↑)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Native 23-Language EU Fluency Retention (LFBx CF)", fontsize=11.0, fontweight="bold", pad=10, color="#0f172a")
    ax1.grid(axis="x", color="#e2e8f0", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    # Callout annotation for DPO-AD collapse & Prelude lead
    ax1.annotate(
        "-24.9 pp collapse\n(native EU fluency destroyed)",
        xy=(26.3, 0), xytext=(33.5, 0.8),
        fontsize=8.0, fontweight="bold", color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5"),
    )

    # Right panel: Per-language LFBx accuracy across all 23 EU languages (sorted by Base)
    base_pl = {**raw["prelude-base"]["shared_manual_8l"]["per_lang"], **raw["prelude-base"]["shared_auto_15l"]["per_lang"]}
    langs_sorted = sorted(base_pl.keys(), key=lambda l: base_pl[l]["cf_acc_pct"])
    x = np.arange(len(langs_sorted))

    def get_series(tag: str) -> list[float]:
        pl = {**raw[tag]["shared_manual_8l"]["per_lang"], **raw[tag]["shared_auto_15l"]["per_lang"]}
        return [pl[l]["cf_acc_pct"] for l in langs_sorted]

    ax2.plot(x, get_series("prelude-base"), "-o", color="#1d4ed8", lw=2.0, ms=4.5, label="Prelude Base (51.2%)")
    ax2.plot(x, get_series("prelude-s2-merge-trio"), "-s", color="#059669", lw=1.8, ms=4.2, label="Merge-Trio (50.0%)")
    ax2.plot(x, get_series("prelude-s2-2s-safe"), "--^", color="#0284c7", lw=1.6, ms=4.2, label="S2-2s-safe (49.9%)")
    ax2.plot(x, get_series("qwen3.5-9b"), "-d", color="#f59e0b", lw=1.6, ms=4.2, label="Qwen3.5-9B (44.9%)")
    ax2.plot(x, get_series("prelude-dpo-ad"), ":x", color="#dc2626", lw=1.6, ms=4.8, label="DPO-AD legacy (26.3%)")

    ax2.set_xticks(x)
    ax2.set_xticklabels([l.upper() for l in langs_sorted], fontsize=8.0, rotation=45, ha="right")
    ax2.set_ylim(10, 76)
    ax2.set_ylabel("CF Accuracy (% ↑)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Per-Language Fluency Across All 23 LFBx Languages", fontsize=11.0, fontweight="bold", pad=10, color="#0f172a")
    ax2.grid(True, color="#e2e8f0", lw=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    fig.suptitle(
        "Lingsoft Fluency Benchmark (LFBx 23L): Clean SFT v3 Retains 97.5% of Base Fluency & Beats Qwen3.5-9B by +5.2 pp",
        fontsize=12.8, fontweight="bold", color="#0f172a", y=1.01,
    )
    fig.text(
        0.5, -0.02,
        "Source: openeurollm/multilingual-lingsoft-fluency-benchmark (4,595 shared items across 23 EU langs: 8 manual + 15 auto). "
        "Exact CF log-likelihood/char metric (uniform guess = 14.3%). Runs in 2.3 min/model — adopted as hard RL checkpoint guard.",
        ha="center", fontsize=8.2, color="#475569",
    )
    save_rgb(fig, "phase2-lingsoft-lfbx-23l.png")


def render_probe() -> None:
    nt = json.loads((REPO / "results/rl/probe_s2_2s_safe_nothink_summary.json").read_text())
    th = json.loads((REPO / "results/rl/probe_s2_2s_safe_think_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [0.95, 1.45]})
    fig.patch.set_facecolor("white")

    # Left panel: /no_think vs /think prompt difficulty distribution (stacked bar) + failure mode share
    modes = ["/no_think\n(512 tok cap)\n99.15% pass", "/think\n(2048 tok cap)\n86.45% pass"]
    z8 = [nt["overall"]["zero_fail_8of8_pct"], th["overall"]["zero_fail_8of8_pct"]]
    m17 = [nt["overall"]["mixed_1to7_fail_pct"], th["overall"]["mixed_1to7_fail_pct"]]
    f8 = [nt["overall"]["all_8of8_fail_pct"], th["overall"]["all_8of8_fail_pct"]]

    x = np.arange(len(modes))
    w = 0.48
    ax1.bar(x, z8, width=w, color="#cbd5e1", label="8/8 Pass (0 lang gradient)")
    ax1.bar(x, m17, width=w, bottom=z8, color="#0284c7", label="1–7/8 Fail (ACTIVE gradient)")
    ax1.bar(x, f8, width=w, bottom=np.array(z8) + np.array(m17), color="#dc2626", label="8/8 Fail (hard drift)")

    for i in range(2):
        ax1.text(x[i], z8[i] / 2, f"{z8[i]:.1f}%\n(0 grad)", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#334155")
        ax1.text(x[i], z8[i] + m17[i] / 2, f"{m17[i]:.1f}%\nactive", ha="center", va="center", fontsize=9.0, fontweight="bold",
                 color="white" if m17[i] > 10 else "#0369a1")

    # Inset text box summarizing /think failure modes & concentration
    box_txt = (
        "Key RLVR Design Takeaways (n=8, 156k rollouts):\n"
        "• /no_think: 96.9% prompts pass 8/8 (76% of fails in >=2-fail prompts)\n"
        "• /think: 30.7% prompts (3,000/9,757) carry active 1–7/8 gradient\n"
        "• Concentration: 90.2% of /think fails come from >=2-fail prompts!\n"
        "• /think Fail Causes: 50.4% eng_Latn drift + 43.9% unclosed <think>\n"
        "  -> Filtering out 8/8-pass prompts triples RL language gradient density"
    )
    ax1.text(
        0.02, -0.27, box_txt, transform=ax1.transAxes,
        fontsize=8.1, color="#0f172a", va="top",
        bbox=dict(boxstyle="round,pad=0.45", fc="#f0f9ff", ec="#7dd3fc", lw=1.0),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("% of Prompts (n = 9,757 across 34 EU langs)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Prompt Gradient Density: /no_think vs. /think", fontsize=11.0, fontweight="bold", pad=10, color="#0f172a")
    ax1.grid(axis="y", color="#e2e8f0", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    # Right panel: Worst 18 GlotLID labels in /think (stacked failure cause: eng_Latn vs unclosed vs other)
    items = [(lbl, s) for lbl, s in th["per_glotlid_label"].items() if s["n_prompts"] >= 15]
    items.sort(key=lambda kv: kv[1]["pass_rate_pct"])
    worst = items[:18][::-1]

    w_labels = [f"{lbl} (n={s['n_prompts']})" for lbl, s in worst]
    pass_rates = [s["pass_rate_pct"] for _, s in worst]
    unclosed = [s["unclosed_pct"] for _, s in worst]
    eng_or_other = [max(0.0, s["fail_rate_pct"] - s["unclosed_pct"]) for _, s in worst]
    act_pct = [s["mixed_1to7_fail_pct"] for _, s in worst]
    yy = np.arange(len(w_labels))

    ax2.barh(yy, pass_rates, height=0.68, color="#10b981", alpha=0.88, label="Pass (exact GlotLID v3 match)")
    ax2.barh(yy, eng_or_other, left=pass_rates, height=0.68, color="#f59e0b", label="Language drift (mostly eng_Latn)")
    ax2.barh(yy, unclosed, left=np.array(pass_rates) + np.array(eng_or_other), height=0.68, color="#ef4444", label="Unclosed <think> (>2048 tok)")

    for yi, pr, ap in zip(yy, pass_rates, act_pct):
        ax2.text(pr - 1.2, yi, f"{pr:.1f}%", va="center", ha="right", fontsize=7.8, fontweight="bold", color="white")
        ax2.text(101.0, yi, f"{ap:.0f}% active", va="center", ha="left", fontsize=7.6, color="#0369a1", fontweight="bold")

    ax2.set_yticks(yy)
    ax2.set_yticklabels(w_labels, fontsize=8.2)
    ax2.set_xlim(0, 115)
    ax2.set_xlabel("/think Rollout Outcome Breakdown (%, n=8 @ temp=0.7)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Worst 18 Prelude EU Languages in /think (GlotLID v3)", fontsize=11.0, fontweight="bold", pad=10, color="#0f172a")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")

    fig.suptitle(
        "GlotLID v3 n=8 Difficulty & Variance Probe on S2-2s-safe (9,757 Prompts × 8 × 2 Modes = 156,112 Rollouts)",
        fontsize=12.6, fontweight="bold", color="#0f172a", y=1.01,
    )
    save_rgb(fig, "rl-glotlid-n8-difficulty-probe.png")


if __name__ == "__main__":
    render_lfbx()
    render_probe()
