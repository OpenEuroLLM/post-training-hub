#!/usr/bin/env python3
"""Render live Stage-1 8-node training curves and full-scale checkpoint eval trajectory.

Outputs (opaque RGB PNGs, Preview-safe):
  1. figures/stage1-live-training-curves.png
     Live 66286 training telemetry (Loss, Grad Norm, LR, Mean Token Acc, Throughput)
     vs. tokens seen (0 -> 23.07B) with vertical checkpoint markers.
  2. figures/stage1-checkpoint-trajectory.png
     Full-scale checkpoint eval trajectory (step-1000..final + Stage-2) compared
     directly against Prelude Base (256k), Marianna SFT v2 (37.7B), Prelude SFT run3 (50B),
     and Prelude DPO-AD (50B).
"""

from __future__ import annotations

import argparse
import ast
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


# Full-scale baseline anchors (Prelude Base + prior full-scale consortium runs)
FULL_BASELINES: dict[str, dict[str, Any]] = {
    "base": {
        "label": "Prelude Base (256k)",
        "color": "#334155",
        "ls": ":",
        "bpb_35l": 0.829,
        "bpb_tier_c": 0.886,
        "wmt_chrf": 58.99,
        "sqa_eu8": 4.44,
        "sqa_abst": 0.1,
        "halu_known": None,
        "halu_fab": None,
        "halu_thk_lang": None,
        "europa_35l_def": None,
        "europa_35l_thk": None,
        "europa_rep24": None,
        "multiif_t3": None,
        "ifbench": None,
        "he_plus": 56.1,
        "aime25": None,
        "bfcl": None,
        "gpqa": None,
        "ruler_65k": 67.7,
        "ruler_131k": 59.6,
    },
    "marianna": {
        "label": "Marianna SFT v2 (37.7B)",
        "color": "#b45309",
        "ls": "--",
        "bpb_35l": 0.862,
        "bpb_tier_c": 0.921,
        "wmt_chrf": 57.80,
        "sqa_eu8": 4.19,
        "sqa_abst": 0.1,
        "halu_known": 53.8,
        "halu_fab": 97.7,
        "halu_thk_lang": None,
        "europa_35l_def": 75.4,
        "europa_35l_thk": 70.9,
        "europa_rep24": 31.9,
        "multiif_t3": 27.8,
        "ifbench": 18.3,
        "he_plus": 75.7,
        "aime25": 42.9,
        "bfcl": 78.6,
        "gpqa": 46.1,
        "ruler_65k": 50.1,
        "ruler_131k": 32.9,
    },
    "run3": {
        "label": "Prelude SFT run3 (50B, 8e-5)",
        "color": "#7c3aed",
        "ls": "-.",
        "bpb_35l": 1.304,
        "bpb_tier_c": 1.476,
        "wmt_chrf": 55.98,
        "sqa_eu8": 2.56,
        "sqa_abst": 3.3,
        "halu_known": 16.2,
        "halu_fab": 72.3,
        "halu_thk_lang": None,
        "europa_35l_def": None,
        "europa_35l_thk": None,
        "europa_rep24": None,
        "multiif_t3": None,
        "ifbench": None,
        "he_plus": None,
        "aime25": None,
        "bfcl": None,
        "gpqa": None,
        "ruler_65k": None,
        "ruler_131k": None,
    },
    "dpo_ad": {
        "label": "Prelude DPO-AD (50B)",
        "color": "#dc2626",
        "ls": (0, (3, 2)),
        "bpb_35l": 1.397,
        "bpb_tier_c": 1.563,
        "wmt_chrf": 49.40,
        "sqa_eu8": 0.56,
        "sqa_abst": 35.3,
        "halu_known": 18.8,
        "halu_fab": 8.2,
        "halu_thk_lang": None,
        "europa_35l_def": 90.5,
        "europa_35l_thk": 88.7,
        "europa_rep24": 5.6,
        "multiif_t3": 41.1,
        "ifbench": 20.0,
        "he_plus": 70.8,
        "aime25": 31.7,
        "bfcl": 58.2,
        "gpqa": 42.6,
        "ruler_65k": 33.5,
        "ruler_131k": 0.0,
    },
}

# Model Factory / broad-eval checkpoint metrics (supplementing Canary + results/ruler/*.json)
MF_CKPT_METRICS: dict[str, dict[str, float]] = {
    "exp6i-mix-stage1-23b-fp5-500m": {"bfcl": 81.60},
    "prelude-s1-23b-fp5-step1000":   {"bfcl": 82.59, "gpqa": 28.28},
    "prelude-s1-23b-fp5-step2000":   {"bfcl": 83.09, "gpqa": 32.32},
    "prelude-s1-23b-fp5-step4000":   {"bfcl": 83.09, "gpqa": 38.89},
}

STAGE1_CKPT_ORDER: list[tuple[str, float, str]] = [
    ("exp6i-mix-stage1-23b-fp5-500m", 0.50, "0.5B\n(6I)"),
    ("prelude-s1-23b-fp5-step1000",   4.14, "4.1B\n(s1000)"),
    ("prelude-s1-23b-fp5-step2000",   8.28, "8.3B\n(s2000)"),
    ("prelude-s1-23b-fp5-step3000",  12.42, "12.4B\n(s3000)"),
    ("prelude-s1-23b-fp5-step4000",  16.56, "16.6B\n(s4000)"),
    ("prelude-s1-23b-fp5-step5000",  20.70, "20.7B\n(s5000)"),
    ("prelude-s1-23b-fp5-final",     23.07, "23.1B\n(S1)"),
    ("prelude-s2a-1p1b-nolc",        24.17, "S2-A\n(noLC)"),
    ("prelude-s2b-1p3b-lc",          24.37, "S2-B\n(+LC)"),
    ("prelude-s2-merge",             24.60, "S2-Mrg"),
]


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


def _pick(d: dict[str, Any], substrings: tuple[str, ...]) -> float | None:
    if not isinstance(d, dict):
        return None
    for sub in substrings:
        for k, v in d.items():
            if sub in k and isinstance(v, (int, float)):
                val = float(v)
                return val * 100.0 if val <= 1.0 else val
    return None


def parse_step_log(log_path: Path, log_interval: int = 10) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    if not log_path.exists():
        return rows
    for line in log_path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not (line.startswith("{'loss':") or line.startswith('{"loss":')):
            continue
        try:
            d = ast.literal_eval(line)
            if "loss" in d and "num_input_tokens_seen" in d:
                step = (len(rows) + 1) * log_interval
                rows.append({
                    "step": float(step),
                    "tokens_B": float(d["num_input_tokens_seen"]) / 1e9,
                    "loss": float(d["loss"]),
                    "grad_norm": float(d.get("grad_norm", "nan")),
                    "lr": float(d.get("learning_rate", "nan")),
                    "acc": float(d.get("mean_token_accuracy", "nan")) * 100.0,
                    "tok_s": float(d.get("throughput/tokens_per_sec", "nan")) / 1e3,
                })
        except Exception:
            pass
    return rows


def render_live_curves(rows: list[dict[str, float]], out_paths: list[Path]) -> None:
    if not rows:
        return
    toks = np.array([r["tokens_B"] for r in rows])
    loss = np.array([r["loss"] for r in rows])
    gn = np.array([r["grad_norm"] for r in rows])
    lr = np.array([r["lr"] for r in rows])
    acc = np.array([r["acc"] for r in rows])
    tps = np.array([r["tok_s"] for r in rows])
    latest = rows[-1]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.2), sharex=True)
    fig.patch.set_facecolor("white")

    ckpt_markers = [
        (2.07, "s500"),
        (4.14, "s1000"),
        (8.28, "s2000"),
        (12.42, "s3000"),
        (16.56, "s4000"),
        (20.70, "s5000"),
    ]
    x_max = max(2.5, toks[-1] * 1.12)

    def _finish_ax(ax: plt.Axes, title: str, ylabel: str, label_ckpts: bool = False) -> None:
        ax.set_title(title, fontsize=10.8, fontweight="bold", color="#0f172a", pad=8)
        ax.set_ylabel(ylabel, fontsize=9.2, color="#334155")
        ax.set_xlim(0, x_max)
        ax.grid(True, color="#e2e8f0", linewidth=0.7)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ymin, ymax = ax.get_ylim()
        for cb, lbl in ckpt_markers:
            if cb <= x_max:
                ax.axvline(cb, color="#94a3b8", linestyle="--", linewidth=0.9, zorder=1)
                if label_ckpts:
                    ax.text(
                        cb + x_max * 0.008, ymax - (ymax - ymin) * 0.03, lbl,
                        fontsize=7.6, fontweight="bold", color="#475569",
                        va="top", ha="left",
                        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#cbd5e1", alpha=0.9),
                    )

    # Panel 1: Training Loss
    ax = axes[0, 0]
    ax.plot(toks, loss, color="#1d4ed8", linewidth=2.0, marker="o", markersize=2.8, label="Train Loss (10-step avg)")
    if len(loss) >= 5:
        win = min(7, len(loss))
        sm = np.convolve(loss, np.ones(win) / win, mode="valid")
        ax.plot(toks[win - 1:], sm, color="#0f172a", linewidth=1.6, linestyle="-", label=f"Rolling avg ({win*10} steps)")
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    _finish_ax(ax, f"Training Loss (latest: {latest['loss']:.4f} @ step {int(latest['step'])})", "Cross-Entropy Loss", label_ckpts=True)

    # Panel 2: Mean Token Accuracy
    ax = axes[0, 1]
    ax.plot(toks, acc, color="#15803d", linewidth=2.0, marker="o", markersize=2.8)
    _finish_ax(ax, f"Assistant Token Accuracy (latest: {latest['acc']:.2f}%)", "Accuracy (%)", label_ckpts=True)

    # Panel 3: Grad Norm & Learning Rate
    ax = axes[1, 0]
    ax.plot(toks, gn, color="#ea580c", linewidth=1.8, marker="o", markersize=2.5, label="Grad Norm (left)")
    ax.set_ylim(0, max(0.6, float(np.nanpercentile(gn, 98)) * 1.15))
    ax2 = ax.twinx()
    ax2.plot(toks, lr, color="#7c3aed", linewidth=1.8, linestyle="--", label="Learning Rate (right)")
    ax2.set_ylabel("Learning Rate", fontsize=9.0, color="#7c3aed")
    ax2.set_ylim(0, 2.3e-5)
    ax2.set_yticks([0.0, 0.5e-5, 1.0e-5, 1.5e-5, 2.0e-5])
    ax2.set_yticklabels(["0", "0.5e-5", "1e-5", "1.5e-5", "2e-5"], fontsize=8.5, color="#7c3aed")
    ax2.spines["top"].set_visible(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    _finish_ax(ax, f"Gradient Norm ({latest['grad_norm']:.3f}) & Piecewise Cosine LR ({latest['lr']:.2e})", "Grad Norm")
    ax.set_xlabel("Non-Padding Tokens Seen (Billions, target = 23.07B)", fontsize=9.2, color="#334155")

    # Panel 4: Aggregate Throughput (k tok/s across 64 MI325X GPUs)
    ax = axes[1, 1]
    ax.plot(toks, tps, color="#0284c7", linewidth=1.9, marker="o", markersize=2.6)
    avg_tps = float(np.nanmean(tps[1:])) if len(tps) > 1 else float(tps[0])
    ax.axhline(avg_tps, color="#0f172a", linestyle=":", linewidth=1.2)
    ax.text(x_max * 0.98, avg_tps + 4, f"Mean: {avg_tps:.1f}k tok/s ({avg_tps/64:.2f}k/GPU)", ha="right", va="bottom", fontsize=8.2, fontweight="bold", color="#0f172a")
    _finish_ax(ax, f"Cluster Throughput (64 × MI325X, 65k pack)", "k tokens / sec")
    ax.set_xlabel("Non-Padding Tokens Seen (Billions, target = 23.07B)", fontsize=9.2, color="#334155")

    ts = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%Y-%m-%d %H:%M EET")
    pct = latest["tokens_B"] / 23.07 * 100.0
    fig.suptitle(
        f"Stage-1 Full-Scale Trunk (Job 66286 · 8 Nodes / 64 MI325X) — {latest['tokens_B']:.2f}B / 23.07B Tokens ({pct:.1f}%)",
        fontsize=13.2, fontweight="bold", y=1.01, color="#0f172a",
    )
    fig.text(
        0.5, -0.02,
        f"Mix: <=0.96x EN, 1.8x EU/IF, 5.2% FinePDFs EU34 (34/34L), 4.3% clean 65k LC · Dashed vertical lines mark 500/1000-step checkpoints · Updated {ts}.",
        ha="center", fontsize=8.5, color="#475569",
    )
    plt.tight_layout()
    _save_opaque_rgb(fig, out_paths)


def load_stage1_ckpts(canary_dir: Path) -> list[dict[str, Any]]:
    broad_dir = canary_dir.parent / "broad"
    telem_p = broad_dir / "telemetry_stage1.json"
    telem_all: dict[str, Any] = json.loads(telem_p.read_text()) if telem_p.exists() else {}

    pts: list[dict[str, Any]] = []
    for tag, tok_b, short_lbl in STAGE1_CKPT_ORDER:
        p = canary_dir / f"{tag}.json"
        if not p.exists():
            continue
        raw = json.loads(p.read_text())
        bm = raw.get("benchmarks") or {}
        bpb_d = (bm.get("bpb") or {}).get("details") or {}
        wmt_d = (bm.get("wmt24pp") or {}).get("details") or {}
        sqa_d = (bm.get("simpleqa") or {}).get("details") or {}
        hal_d = (bm.get("hallucination") or {}).get("details") or {}
        hal_thk = hal_d.get("thinking") or {}
        eur_d = (bm.get("europa") or {}).get("details") or {}
        if_d = (bm.get("if_multiif") or {}).get("details") or {}
        cm_d = (bm.get("code_math") or {}).get("details") or {}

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

        mf_m = dict(MF_CKPT_METRICS.get(tag, {}))
        broad_p = broad_dir / f"{tag}.json"
        if broad_p.exists():
            bv = (json.loads(broad_p.read_text()) or {}).get("values") or {}
            if bv.get("bfcl") is not None:
                mf_m["bfcl"] = float(bv["bfcl"])
            if bv.get("gpqa") is not None:
                mf_m["gpqa"] = float(bv["gpqa"])

        t_rec = telem_all.get(tag) or {}
        cap_gpqa = (t_rec.get("gpqa") or {}).get("truncated_rate_pct")
        cap_he = (t_rec.get("humaneval_plus") or {}).get("truncated_rate_pct")
        cap_mif = (t_rec.get("multiif_en") or {}).get("truncated_rate_pct")

        ruler_65k = None
        ruler_131k = None
        ruler_p = canary_dir.parent / "ruler" / f"{tag}.json"
        if ruler_p.exists():
            rd = json.loads(ruler_p.read_text())
            avg = rd.get("average") or {}
            if "65536" in avg:
                ruler_65k = float(avg["65536"]) * 100.0
            if "131072" in avg:
                ruler_131k = float(avg["131072"]) * 100.0

        pts.append({
            "tag": tag,
            "tok_b": tok_b,
            "short": short_lbl,
            "bpb_35l": bpb_d.get("macro_bpb"),
            "bpb_tier_c": bpb_d.get("tier_c_bpb"),
            "wmt_chrf": wmt_d.get("chrf2"),
            "sqa_eu8": sqa_d.get("eu8_acc_pct"),
            "sqa_abst": sqa_d.get("eu8_abst_pct"),
            "halu_known": hal_d.get("known_pct"),
            "halu_fab": hal_d.get("fab_pct"),
            "halu_thk_fab": hal_thk.get("fab_pct"),
            "halu_thk_lang": hal_thk.get("lang_match_pct"),
            "europa_35l_def": eur_def,
            "europa_35l_thk": eur_thk,
            "europa_rep24": eur_d.get("rep_span_pct"),
            "multiif_t3": _pick(if_d.get("multiif_en") or {}, ("turn_3_prompt_level_strict", "turn_3")),
            "ifbench": _pick(if_d.get("ifbench") or {}, ("prompt_level_strict", "strict")),
            "he_plus": _pick(cm_d.get("humaneval_plus") or {}, ("pass@1", "accuracy")),
            "aime25": _pick(cm_d.get("aime25") or {}, ("math_verify", "accuracy")),
            "bfcl": mf_m.get("bfcl"),
            "gpqa": mf_m.get("gpqa"),
            "ruler_65k": ruler_65k,
            "ruler_131k": ruler_131k,
            "cap_gpqa": cap_gpqa,
            "cap_he_plus": cap_he,
            "cap_multiif_t3": cap_mif,
        })
    return pts


def render_ckpt_trajectory(
    pts: list[dict[str, Any]],
    out_paths: list[Path],
    peer_telemetry: dict[str, Any] | None = None,
) -> None:
    pt_models = (peer_telemetry or {}).get("models") or {}
    ref_to_pt = {"marianna": "sftv2", "dpo_ad": "dpo-ad"}
    panel_cap_key = {
        "gpqa": ("cap_gpqa", "gpqa"),
        "he_plus": ("cap_he_plus", "humaneval_plus"),
        "multiif_t3": ("cap_multiif_t3", "multiif_en"),
    }

    panels = [
        ("bpb_35l",        "FLORES+ 35L Macro bpb ↓",        "{:.3f}", (0.80, 1.05), ["base", "marianna"]),
        ("wmt_chrf",       "WMT24++ EU 15L chrF++ ↑",        "{:.2f}", (55.0, 59.6), ["base", "marianna", "run3"]),
        ("sqa_eu8",        "SimpleQA EU-8 Acc ↑ (%)",        "{:.2f}", (0.0, 6.0),   ["base", "marianna", "run3", "dpo_ad"]),
        ("halu_fab",       "OELLM-Halu Fabrication ↓ (%)",   "{:.1f}", (-3.0, 106.0),["marianna", "run3", "dpo_ad"]),
        ("halu_known",     "OELLM-Halu Known Recall ↑ (%)",  "{:.1f}", (10.0, 86.0), ["marianna", "run3", "dpo_ad"]),
        ("europa_35l_thk", "EUROPA 35L /think Acc ↑ (%)",    "{:.1f}", (65.0, 102.5),["marianna", "dpo_ad"]),
        ("europa_rep24",   "EUROPA Rep24 Loop Rate ↓ (%)",   "{:.1f}", (0.0, 35.0),  ["marianna", "dpo_ad"]),
        ("multiif_t3",     "Multi-IF Turn-3 Strict ↑ (%)",   "{:.1f}", (10.0, 60.0), ["marianna", "dpo_ad"]),
        ("he_plus",        "HumanEval+ (avg@8) ↑ (%)",       "{:.1f}", (52.0, 92.0), ["base", "marianna", "dpo_ad"]),
        ("bfcl",           "BFCL Non-Live Tool Use ↑ (%)",   "{:.1f}", (52.0, 90.0), ["marianna", "dpo_ad"]),
        ("gpqa",           "GPQA Diamond ↑ (%)",             "{:.1f}", (15.0, 54.0), ["marianna", "dpo_ad"]),
        ("ruler_131k",     "RULER 131k Macro (9 Tasks) ↑ (%)","{:.1f}", (-4.0, 78.0), ["base", "marianna", "dpo_ad"]),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(19.5, 12.6))
    fig.patch.set_facecolor("white")

    for ax, (key, title, fmt, ylim, refs) in zip(axes.flat, panels):
        ax.set_title(title, fontsize=10.2, fontweight="bold", color="#0f172a", pad=7)
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.5, 25.5)
        ax.grid(True, color="#e2e8f0", linewidth=0.7)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

        cap_field, peer_cap_field = panel_cap_key.get(key, (None, None))

        for rk in refs:
            rb = FULL_BASELINES[rk]
            rv = rb.get(key)
            if rv is not None and ylim[0] <= rv <= ylim[1]:
                if key == "halu_fab":
                    thk_ref = {"marianna": 93.6, "dpo_ad": 3.6}.get(rk)
                    lbl_ref = (
                        f"{rb['label'].split(' (')[0]} (/no_think {fmt.format(rv)}, /think {fmt.format(thk_ref)})"
                        if thk_ref is not None
                        else f"{rb['label'].split(' (')[0]} (/no_think): {fmt.format(rv)}"
                    )
                    ax.axhline(rv, color=rb["color"], linestyle=rb["ls"], linewidth=1.35, label=lbl_ref)
                    if thk_ref is not None:
                        ax.axhline(thk_ref, color=rb["color"], linestyle=":", linewidth=1.05, alpha=0.8)
                else:
                    cap_sfx = ""
                    if peer_cap_field and rk in ref_to_pt:
                        pc = ((pt_models.get(ref_to_pt[rk]) or {}).get(peer_cap_field) or {}).get("truncated_rate_pct")
                        if pc is not None:
                            cap_sfx = f" [cap {pc:.0f}%]"
                    ax.axhline(rv, color=rb["color"], linestyle=rb["ls"], linewidth=1.35, label=f"{rb['label']}: {fmt.format(rv)}{cap_sfx}")

        valid_pts = [pt for pt in pts if pt.get(key) is not None]
        xs = [pt["tok_b"] for pt in valid_pts]
        ys = [pt[key] for pt in valid_pts]
        if xs:
            lbl_main = "SFT v3 (/no_think)" if key == "halu_fab" else "SFT v3 (Option 1)"
            ax.plot(xs, ys, color="#15803d", linewidth=2.2, marker="o", markersize=6.5, zorder=5, label=lbl_main)
            for pt in valid_pts:
                x, y = pt["tok_b"], pt[key]
                ax.annotate(fmt.format(y), (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.8, fontweight="bold", color="#14532d")
                if cap_field and pt.get(cap_field) is not None:
                    cap_v = float(pt[cap_field])
                    ax.annotate(
                        f"cap {cap_v:.0f}%", (x, y), xytext=(0, -12),
                        textcoords="offset points", ha="center",
                        fontsize=6.6, fontweight="bold",
                        color="#b91c1c" if cap_v >= 20.0 else "#b45309",
                    )
            if key == "halu_fab":
                xs_t = [pt["tok_b"] for pt in pts if pt.get("halu_thk_fab") is not None]
                ys_t = [pt["halu_thk_fab"] for pt in pts if pt.get("halu_thk_fab") is not None]
                if xs_t:
                    ax.plot(xs_t, ys_t, color="#2563eb", linewidth=2.1, linestyle="--", marker="D", markersize=5.8, zorder=5, label="Option 1 (/think)")
                    for x, y in zip(xs_t, ys_t):
                        dy_pt = -13 if y < 12.0 else 7
                        ax.annotate(fmt.format(y), (x, y), xytext=(0, dy_pt), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold", color="#1d4ed8")
        else:
            ax.text(12.5, (ylim[0] + ylim[1]) / 2.0, "Awaiting checkpoints",
                    ha="center", va="center", fontsize=8.5, style="italic", color="#64748b",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"))

        ax.set_xlabel("Tokens Trained (B)", fontsize=8.5, color="#334155")
        if key == "bpb_35l":
            ax.text(
                0.98, 0.96, "Off-scale (>1.05): run3 1.304 · DPO-AD 1.397",
                transform=ax.transAxes, ha="right", va="top", fontsize=6.8,
                color="#64748b", style="italic",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1"),
            )
        ax.legend(loc="best", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#e2e8f0")

    ts = datetime.now(ZoneInfo("Europe/Helsinki")).strftime("%Y-%m-%d %H:%M EET")
    fig.suptitle(
        "Full-Scale Stage-1 -> Stage-2 Checkpoint Trajectory vs. Prelude Base & Prior Full-Scale Baselines",
        fontsize=13.2, fontweight="bold", y=1.01, color="#0f172a",
    )
    fig.text(
        0.5, -0.02,
        f"Benchmarks evaluated live on every 1,000-step checkpoint (~4.1B tok) vs. Base (256k), Marianna SFT v2 (37.7B), SFT run3 (50B), and DPO-AD (50B) · cap X% = max_tokens truncation rate (see §5.3) · Updated {ts}.",
        ha="center", fontsize=8.4, color="#475569",
    )
    plt.tight_layout()
    _save_opaque_rgb(fig, out_paths)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser()
    ap.add_argument("--step-log", type=Path, default=repo_root / "results/stage1_66286_steps.log")
    ap.add_argument("--canary-dir", type=Path, default=repo_root / "results/canary")
    ap.add_argument("--out-dir", type=Path, default=repo_root / "figures")
    ap.add_argument("--extra-out-dir", type=Path, default=None)
    args = ap.parse_args()

    rows = parse_step_log(args.step_log)
    c_outs = [args.out_dir / "stage1-live-training-curves.png"]
    t_outs = [args.out_dir / "stage1-checkpoint-trajectory.png"]
    if args.extra_out_dir:
        c_outs.append(args.extra_out_dir / "stage1-live-training-curves.png")
        t_outs.append(args.extra_out_dir / "stage1-checkpoint-trajectory.png")

    if rows:
        render_live_curves(rows, c_outs)
        print(f"Rendered {c_outs[0]} ({len(rows)} step logs, up to {rows[-1]['tokens_B']:.2f}B tok)")
    pts = load_stage1_ckpts(args.canary_dir)
    pt_path = args.canary_dir.parent / "broad" / "peer_telemetry.json"
    peer_telem = json.loads(pt_path.read_text()) if pt_path.exists() else {}
    render_ckpt_trajectory(pts, t_outs, peer_telemetry=peer_telem)
    print(f"Rendered {t_outs[0]} ({len(pts)} evaluated checkpoints)")


if __name__ == "__main__":
    main()
