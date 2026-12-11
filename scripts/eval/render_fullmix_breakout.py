#!/usr/bin/env python3
"""Render apples-to-apples Full-Mix Breakout comparison charts (0.5B @ LR 2e-5).

Isolates Prelude Base (256k), Earlier Reference Mixes (Exp 1A, 1B, 1D, 1E),
and New Clean Full-Mix Candidates (Exp 6D, 6H, 6E, 6B, 6F, 6G, and Exp 6I
once complete) into two clean, high-contrast, Preview-safe opaque RGB PNGs:
  1. figures/clean-ablation-fullmix-core.png
     (FLORES+ 35L & Tier-C, WMT24++, Multi-IF T3 & IFBench, HumanEval+ & AIME25)
  2. figures/clean-ablation-fullmix-hygiene.png
     (EUROPA /no_think vs /think, EUROPA Rep24, Hallucination LangOK & Fab, SimpleQA Acc & Abst)
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


BASE_ROW: dict[str, Any] = {
    "id": "base-256k",
    "label": "Prelude Base (256k)\n5-shot pretraining anchor",
    "group": "base",
    "color": "#334155",
    "bpb_35l": 0.829,
    "bpb_tier_c": 0.886,
    "wmt_chrf": 58.99,
    "sqa_eu8": 4.44,
    "sqa_abst": 0.06,
    "halu_fab": None,
    "halu_known": None,
    "halu_lang": None,
    "halu_thk_lang": None,
    "halu_thk_fab": None,
    "europa_def": None,
    "europa_thk": None,
    "europa_rep24": None,
    "ifbench": None,
    "multiif_t3": None,
    "he_plus": 56.1,
    "aime25": None,
}

FULLMIX_SPECS: list[tuple[str, str, str, str]] = [
    # (tag, display_label, group, color)
    ("exp1a-r03-raw-500m",              "Exp 1A: Legacy r03 raw\nPrior ratio-study mix (71% Dolci · 29% EU)", "ref",   "#64748b"),
    ("exp1d-ref-prelude-sft-run3-500m", "Exp 1D: Prelude SFT run3 ref\nPrior 50B mix (80% Prop · 10% D-Thk · 10% EU)", "ref",   "#7c3aed"),
    ("exp1e-ref-marianna-sft-v2-500m",  "Exp 1E: Marianna SFT v2 ref\nPrior 37.7B mix (76% INT3 · 19% AgTrv · 5% SWE)", "ref",   "#b45309"),
    ("exp6i-mix-stage1-23b-fp5-500m",   "Option 1 (Exp 6I): Stage-1 Final\n23.1B · <=1x EN · 5.2% FP EU34 · 4.3% LC", "clean", "#15803d"),
    ("exp6h-mix-10b-fp0-500m",          "Option 2 (Exp 6H): EU-Dense 10B\n10.0B · 0% FP · 14.5% EU chat · 5.0% LC", "clean", "#0284c7"),
    ("exp6g-mix-47b-max2x-fp7-500m",    "Option 3 (Exp 6G): Max-2x 47B\n47.0B · 2x EN · 7.5% FP · 4.3% LC", "clean", "#1d4ed8"),
]


def _pick(d: dict[str, Any], substrings: tuple[str, ...]) -> float | None:
    if not isinstance(d, dict):
        return None
    for sub in substrings:
        for k, v in d.items():
            if sub in k and isinstance(v, (int, float)):
                val = float(v)
                return val * 100.0 if val <= 1.0 else val
    return None


def load_fullmix_rows(canary_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [BASE_ROW]
    for tag, label, group, color in FULLMIX_SPECS:
        p = canary_dir / f"{tag}.json"
        if not p.exists():
            # Include placeholder for live Exp 6I so the breakout clearly marks it in flight
            if tag == "exp6i-mix-stage1-23b-fp5-500m":
                rows.append({
                    "id": tag,
                    "label": label,
                    "group": group,
                    "color": color,
                    "pending": True,
                    **{k: None for k in BASE_ROW if k not in ("id", "label", "group", "color")},
                })
            continue
        data = json.loads(p.read_text())
        bm = data.get("benchmarks") or {}
        bpb_d = (bm.get("bpb") or {}).get("details") or {}
        wmt_d = (bm.get("wmt24pp") or {}).get("details") or {}
        sqa_d = (bm.get("simpleqa") or {}).get("details") or {}
        halu_d = (bm.get("hallucination") or {}).get("details") or {}
        halu_thk = halu_d.get("thinking") or {}
        eur_d = (bm.get("europa") or {}).get("details") or {}
        if_d = (bm.get("if_multiif") or {}).get("details") or {}
        cm_d = (bm.get("code_math") or {}).get("details") or {}
        # Standardize EUROPA to Prelude's 35 official target languages (exclude Georgian 'kat')
        eur_def = eur_d.get("def_acc")
        eur_thk = eur_d.get("think_acc")
        pl_path = canary_dir / "per_lang" / f"{tag}.json"
        if pl_path.exists():
            pl = json.loads(pl_path.read_text())
            ed35 = [v for k, v in (pl.get("europa_36l_def") or {}).items() if k != "kat"]
            et35 = [v for k, v in (pl.get("europa_36l_think") or {}).items() if k != "kat"]
            if ed35:
                eur_def = sum(ed35) / len(ed35)
            if et35:
                eur_thk = sum(et35) / len(et35)
        rows.append({
            "id": tag,
            "label": label,
            "group": group,
            "color": color,
            "pending": False,
            "bpb_35l": bpb_d.get("macro_bpb"),
            "bpb_tier_c": bpb_d.get("tier_c_bpb"),
            "wmt_chrf": wmt_d.get("chrf2"),
            "sqa_eu8": sqa_d.get("eu8_acc_pct"),
            "sqa_abst": sqa_d.get("eu8_abst_pct"),
            "halu_fab": halu_d.get("fab_pct"),
            "halu_known": halu_d.get("known_pct"),
            "halu_lang": halu_d.get("lang_match_pct"),
            "halu_thk_lang": halu_thk.get("lang_match_pct"),
            "halu_thk_fab": halu_thk.get("fab_pct"),
            "europa_def": eur_def,
            "europa_thk": eur_thk,
            "europa_rep24": eur_d.get("rep_span_pct"),
            "ifbench": _pick(if_d.get("ifbench") or {}, ("prompt_level_strict", "strict", "accuracy", "mean")),
            "multiif_t3": _pick(if_d.get("multiif_en") or {}, ("turn_3_prompt_level_strict", "turn_3", "mean")),
            "he_plus": _pick(cm_d.get("humaneval_plus") or {}, ("pass@1", "pass", "accuracy", "mean")),
            "aime25": _pick(cm_d.get("aime25") or {}, ("math_verify", "accuracy", "mean", "pass")),
        })
    return rows


def _save_opaque_rgb(fig: plt.Figure, paths: list[Path], dpi: int = 220) -> None:
    tmp = paths[0].with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    im = Image.open(tmp)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        if im.mode == "RGBA":
            bg.paste(im, mask=im.split()[3])
        else:
            bg.paste(im)
        im = bg
    im.save(paths[0], format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    for extra in paths[1:]:
        extra.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(paths[0], extra)


def _style_group_bands(ax: plt.Axes, rows: list[dict[str, Any]]) -> None:
    """Draw subtle horizontal section separators between Base, Reference Mixes, and Clean Mixes."""
    n = len(rows)
    # Index 0 is Base; indices 1..4 are Ref; indices 5..n-1 are Clean/Live
    ref_end = sum(1 for r in rows if r["group"] in ("base", "ref")) - 1
    ax.axhline(0.5, color="#94a3b8", linewidth=1.0, linestyle="-", zorder=1)
    ax.axhline(ref_end + 0.5, color="#0f172a", linewidth=1.3, linestyle="--", zorder=2)
    # Soft tint behind Clean Full-Mix group (solid pale tint, no alpha blending artifacts)
    ax.axhspan(ref_end + 0.5, n - 0.5, color="#f0f9ff", zorder=0)
    ax.axhspan(-0.5, 0.5, color="#f1f5f9", zorder=0)
    ax.set_ylim(n - 0.45, -0.55)
    ax.grid(axis="x", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")


def _annotate_pending_or_na(ax: plt.Axes, y: int, row: dict[str, Any], x_mid: float) -> None:
    if row.get("pending"):
        ax.text(
            x_mid, y, "Running on g47 (ETA ~22:30 EET)",
            va="center", ha="center", fontsize=8.0, style="italic",
            color="#15803d", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#dcfce7", edgecolor="#86efac", linewidth=0.8),
        )
    else:
        ax.text(x_mid, y, "N/A", va="center", ha="center", fontsize=8.0, color="#94a3b8", style="italic")


def render_core_chart(rows: list[dict[str, Any]], out_paths: list[Path]) -> None:
    n = len(rows)
    y_pos = np.arange(n)

    fig, axes = plt.subplots(1, 4, figsize=(19.5, 0.88 * n + 2.4), sharey=True)
    fig.patch.set_facecolor("white")

    # Panel 1: FLORES+ 35L (solid bar) & Tier-C (bottom bar)
    ax = axes[0]
    _style_group_bands(ax, rows)
    ax.set_xlim(0.815, 0.948)
    ax.axvline(0.829, color="#334155", linewidth=1.1, linestyle=":", zorder=2)
    ax.text(0.829, -0.62, "Base 0.829", fontsize=7.5, color="#334155", va="bottom", ha="left", clip_on=False)
    for i, r in enumerate(rows):
        v35, vtc = r["bpb_35l"], r["bpb_tier_c"]
        if v35 is None:
            _annotate_pending_or_na(ax, i, r, 0.880)
            continue
        ax.barh(i - 0.16, v35 - 0.815, left=0.815, height=0.28, color=r["color"], edgecolor="none", zorder=3)
        ax.text(v35 + 0.002, i - 0.16, f"{v35:.3f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0f172a")
        if vtc is not None:
            ax.barh(i + 0.16, vtc - 0.815, left=0.815, height=0.24, color="#94a3b8", edgecolor="none", zorder=3)
            ax.text(vtc + 0.002, i + 0.16, f"{vtc:.3f}", va="center", ha="left", fontsize=7.3, color="#475569")
    ax.set_title("FLORES+ bpb ↓\n(Top: 35L Macro · Bottom: Tier-C)", fontsize=10.5, fontweight="bold", pad=16, color="#0f172a")
    ax.set_xlabel("Bits per Byte (lower = better EU retention)", fontsize=8.8, color="#334155")

    # Panel 2: WMT24++ EU 15L chrF++
    ax = axes[1]
    _style_group_bands(ax, rows)
    ax.set_xlim(55.8, 60.0)
    ax.axvline(58.99, color="#334155", linewidth=1.1, linestyle=":", zorder=2)
    ax.axvline(57.0, color="#dc2626", linewidth=1.0, linestyle="--", zorder=2)
    ax.text(57.02, -0.62, "Gate 57.0", fontsize=7.5, color="#dc2626", va="bottom", ha="left", clip_on=False)
    ax.text(58.97, -0.62, "Base 58.99", fontsize=7.5, color="#334155", va="bottom", ha="right", clip_on=False)
    for i, r in enumerate(rows):
        v = r["wmt_chrf"]
        if v is None:
            _annotate_pending_or_na(ax, i, r, 57.9)
            continue
        ax.barh(i, v - 55.8, left=55.8, height=0.52, color=r["color"], edgecolor="none", zorder=3)
        ax.text(v + 0.06, i, f"{v:.2f}", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#0f172a")
    ax.set_title("WMT24++ EU 15L chrF++ ↑\n(Translation Quality vs. Base)", fontsize=10.5, fontweight="bold", pad=16, color="#0f172a")
    ax.set_xlabel("chrF++ (higher = better)", fontsize=8.8, color="#334155")

    # Panel 3: Multi-IF Turn-3 (top) & IFBench (bottom)
    ax = axes[2]
    _style_group_bands(ax, rows)
    ax.set_xlim(0, 50.0)
    for i, r in enumerate(rows):
        m3, ifb = r["multiif_t3"], r["ifbench"]
        if m3 is None and ifb is None:
            _annotate_pending_or_na(ax, i, r, 25.0)
            continue
        if m3 is not None:
            ax.barh(i - 0.16, m3, height=0.28, color=r["color"], edgecolor="none", zorder=3)
            ax.text(m3 + 0.6, i - 0.16, f"{m3:.1f}%", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0f172a")
        if ifb is not None:
            ax.barh(i + 0.16, ifb, height=0.24, color="#94a3b8", edgecolor="none", zorder=3)
            ax.text(ifb + 0.6, i + 0.16, f"{ifb:.1f}%", va="center", ha="left", fontsize=7.4, color="#475569")
    ax.set_title("Instruction Following ↑\n(Top: Multi-IF T3 · Bottom: IFBench)", fontsize=10.5, fontweight="bold", pad=16, color="#0f172a")
    ax.set_xlabel("Strict Prompt Accuracy % (higher = better)", fontsize=8.8, color="#334155")

    # Panel 4: HumanEval+ (top) & AIME25 (bottom)
    ax = axes[3]
    _style_group_bands(ax, rows)
    ax.set_xlim(0, 98.0)
    ax.axvline(56.1, color="#334155", linewidth=1.1, linestyle=":", zorder=2)
    ax.text(56.8, -0.62, "Base 56.1%", fontsize=7.5, color="#334155", va="bottom", ha="left", clip_on=False)
    for i, r in enumerate(rows):
        he, aime = r["he_plus"], r["aime25"]
        if he is None and aime is None:
            _annotate_pending_or_na(ax, i, r, 49.0)
            continue
        if he is not None:
            ax.barh(i - 0.16, he, height=0.28, color=r["color"], edgecolor="none", zorder=3)
            ax.text(he + 1.0, i - 0.16, f"{he:.1f}%", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0f172a")
        if aime is not None:
            ax.barh(i + 0.16, aime, height=0.24, color="#f59e0b", edgecolor="none", zorder=3)
            ax.text(aime + 1.0, i + 0.16, f"{aime:.1f}%", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#92400e")
        elif not r.get("pending") and r["group"] != "base":
            ax.text(2.0, i + 0.16, "AIME25: —", va="center", ha="left", fontsize=7.0, color="#94a3b8", style="italic")
    ax.set_title("Code & Math Reasoning ↑\n(Top: HumanEval+ · Bottom: AIME25)", fontsize=10.5, fontweight="bold", pad=16, color="#0f172a")
    ax.set_xlabel("Pass@1 / Math-Verify % (higher = better)", fontsize=8.8, color="#334155")

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([r["label"] for r in rows], fontsize=8.7, color="#0f172a")
    for tick, r in zip(axes[0].get_yticklabels(), rows):
        if r["group"] in ("base", "live"):
            tick.set_fontweight("bold")
        if r["group"] == "live":
            tick.set_color("#15803d")

    ts = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%Y-%m-%d %H:%M EET")
    fig.suptitle(
        "Full-Mix Apples-to-Apples Breakout (0.5B Tokens @ LR 2e-5): Core Retention, Translation, IF & STEM",
        fontsize=13.5, fontweight="bold", y=1.01, color="#0f172a",
    )
    fig.text(
        0.5, -0.02,
        f"Base anchor (top) · Earlier consortium reference mixes recreated at 0.5B (middle) · Clean <=2x full-mix candidates at 65k pack (bottom shaded). Generated {ts}.",
        ha="center", fontsize=8.5, color="#475569",
    )
    plt.tight_layout()
    _save_opaque_rgb(fig, out_paths)


def render_hygiene_chart(rows: list[dict[str, Any]], out_paths: list[Path]) -> None:
    n = len(rows)
    y_pos = np.arange(n)

    fig, axes = plt.subplots(1, 4, figsize=(19.5, 0.88 * n + 2.4), sharey=True)
    fig.patch.set_facecolor("white")

    # Panel 1: EUROPA 36L (/no_think solid vs /think darker/teal)
    ax = axes[0]
    _style_group_bands(ax, rows)
    ax.set_xlim(45, 108)
    for i, r in enumerate(rows):
        ed, et = r["europa_def"], r["europa_thk"]
        if ed is None and et is None:
            _annotate_pending_or_na(ax, i, r, 76.5)
            continue
        if ed is not None:
            ax.barh(i - 0.16, ed - 45, left=45, height=0.28, color=r["color"], edgecolor="none", zorder=3)
            ax.text(ed + 0.8, i - 0.16, f"{ed:.1f}%", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0f172a")
        if et is not None:
            ax.barh(i + 0.16, et - 45, left=45, height=0.24, color="#0f766e", edgecolor="none", zorder=3)
            ax.text(et + 0.8, i + 0.16, f"{et:.1f}%", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#0f766e")
    ax.set_title("EUROPA 35L Quality ↑\n(Top: /no_think · Bottom teal: /think)", fontsize=10.5, fontweight="bold", pad=16, color="#0f172a")
    ax.set_xlabel("Accuracy % (higher = better)", fontsize=8.8, color="#334155")

    # Panel 2: EUROPA Rep24 Repetition Loop Rate ↓
    ax = axes[1]
    _style_group_bands(ax, rows)
    ax.set_xlim(0, 31.0)
    ax.axvline(15.0, color="#dc2626", linewidth=1.0, linestyle="--", zorder=2)
    ax.text(15.4, -0.62, "Watch 15%", fontsize=7.5, color="#dc2626", va="bottom", ha="left", clip_on=False)
    for i, r in enumerate(rows):
        rep = r["europa_rep24"]
        if rep is None:
            _annotate_pending_or_na(ax, i, r, 15.5)
            continue
        bar_c = "#dc2626" if rep > 18.0 else ("#d97706" if rep > 15.0 else r["color"])
        ax.barh(i, rep, height=0.52, color=bar_c, edgecolor="none", zorder=3)
        ax.text(rep + 0.5, i, f"{rep:.1f}%", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#0f172a")
    ax.set_title("EUROPA Rep24 Loop Rate ↓\n(24-gram Repetition Degeneration)", fontsize=10.5, fontweight="bold", pad=16, color="#0f172a")
    ax.set_xlabel("Repetition Rate % (lower = cleaner)", fontsize=8.8, color="#334155")

    # Panel 3: Hallucination 10L /think LangOK (top) & /no_think Fabrication (bottom)
    ax = axes[2]
    _style_group_bands(ax, rows)
    ax.set_xlim(0, 120.0)
    for i, r in enumerate(rows):
        tl, fab = r["halu_thk_lang"], r["halu_fab"]
        if tl is None and fab is None:
            _annotate_pending_or_na(ax, i, r, 60.0)
            continue
        if tl is not None:
            ax.barh(i - 0.16, tl, height=0.28, color="#059669", edgecolor="none", zorder=3)
            ax.text(tl + 1.2, i - 0.16, f"{tl:.1f}%", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#065f46")
        elif not r.get("pending") and r["group"] != "base":
            ax.text(2.0, i - 0.16, "/think: N/A", va="center", ha="left", fontsize=7.0, color="#94a3b8", style="italic")
        if fab is not None:
            ax.barh(i + 0.16, fab, height=0.24, color="#f97316", edgecolor="none", zorder=3)
            ax.text(fab + 1.2, i + 0.16, f"{fab:.1f}%", va="center", ha="left", fontsize=7.5, color="#9a3412")
    ax.set_title("OELLM-Hallucination 10L\n(Green: /think LangOK ↑ · Orange: Fab ↓)", fontsize=10.5, fontweight="bold", pad=16, color="#0f172a")
    ax.set_xlabel("Percentage %", fontsize=8.8, color="#334155")

    # Panel 4: SimpleQA EU-8 Accuracy (top) & Abstention (bottom)
    ax = axes[3]
    _style_group_bands(ax, rows)
    ax.set_xlim(0, 42.5)
    ax.axvline(15.0, color="#dc2626", linewidth=1.0, linestyle="--", zorder=2)
    ax.text(15.4, -0.62, "Abst gate 15%", fontsize=7.5, color="#dc2626", va="bottom", ha="left", clip_on=False)
    for i, r in enumerate(rows):
        acc, abst = r["sqa_eu8"], r["sqa_abst"]
        if acc is None and abst is None:
            _annotate_pending_or_na(ax, i, r, 21.0)
            continue
        if acc is not None:
            ax.barh(i - 0.16, acc, height=0.28, color=r["color"], edgecolor="none", zorder=3)
            ax.text(acc + 0.6, i - 0.16, f"Acc {acc:.2f}%", va="center", ha="left", fontsize=7.5, fontweight="bold", color="#0f172a")
        if abst is not None:
            ab_c = "#dc2626" if abst > 15.0 else "#94a3b8"
            ax.barh(i + 0.16, abst, height=0.24, color=ab_c, edgecolor="none", zorder=3)
            ax.text(abst + 0.6, i + 0.16, f"Abst {abst:.1f}%", va="center", ha="left", fontsize=7.4, color="#991b1b" if abst > 15.0 else "#475569")
    ax.set_title("SimpleQA EU-8 Factuality\n(Top: Acc ↑ · Bottom: Abstention ↓)", fontsize=10.5, fontweight="bold", pad=16, color="#0f172a")
    ax.set_xlabel("Percentage %", fontsize=8.8, color="#334155")

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([r["label"] for r in rows], fontsize=8.7, color="#0f172a")
    for tick, r in zip(axes[0].get_yticklabels(), rows):
        if r["group"] in ("base", "live"):
            tick.set_fontweight("bold")
        if r["group"] == "live":
            tick.set_color("#15803d")

    ts = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%Y-%m-%d %H:%M EET")
    fig.suptitle(
        "Full-Mix Apples-to-Apples Breakout (0.5B Tokens @ LR 2e-5): EU Chat, Repetition, Language Compliance & Calibration",
        fontsize=13.5, fontweight="bold", y=1.01, color="#0f172a",
    )
    fig.text(
        0.5, -0.02,
        f"Base anchor (top) · Earlier consortium reference mixes recreated at 0.5B (middle) · Clean <=2x full-mix candidates at 65k pack (bottom shaded). Generated {ts}.",
        ha="center", fontsize=8.5, color="#475569",
    )
    plt.tight_layout()
    _save_opaque_rgb(fig, out_paths)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--canary-dir", type=Path, default=repo_root / "results/canary")
    ap.add_argument("--out-dir", type=Path, default=repo_root / "figures")
    ap.add_argument("--extra-out-dir", type=Path, default=None)
    args = ap.parse_args()

    rows = load_fullmix_rows(args.canary_dir)
    core_outs = [args.out_dir / "clean-ablation-fullmix-core.png"]
    hyg_outs = [args.out_dir / "clean-ablation-fullmix-hygiene.png"]
    if args.extra_out_dir:
        core_outs.append(args.extra_out_dir / "clean-ablation-fullmix-core.png")
        hyg_outs.append(args.extra_out_dir / "clean-ablation-fullmix-hygiene.png")

    render_core_chart(rows, core_outs)
    render_hygiene_chart(rows, hyg_outs)
    print(f"Rendered {core_outs[0]} and {hyg_outs[0]} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
