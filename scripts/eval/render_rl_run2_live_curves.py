#!/usr/bin/env python3
"""Render unified 8-panel stitched Phase-3 RLVR live dashboard (Global Steps 1 -> current).

Stitches Run 1 (steps 1..150) -> Run 2 (151..300, SampleMixer + ThinkFormatPenalty) ->
Run 3 (301..N, oversampling_factor=1.0) with dashed vertical restart markers at g150 & g300
and zero post-150 Run 1 comparator lines.

Panels:
  A. Overall Reward & Rollout Health (Reward, Trainable %, Truncation %, Stale Cancel %)
  B. Per-Environment Reward — All 9 Environments (5-step MA)
  C. Trainer Stability — Policy Entropy, Grad Norm & Flat Mismatch KL
  D. Hard Native EU Fluency Guard — Lingsoft LFBx 23L (31/31 green >= 49.5%)
  E. Per-Environment Batch Share — All 9 Envs (SampleMixer)
  F. Token-Level Format Validity — ThinkFormatPenaltyConfig (LIVE through Run 3)
  G. Thinking Tokens per Environment (CoT length across /think envs)
  H. Answer / Post-Think Output Tokens per Environment (all envs)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HUB = Path(__file__).resolve().parents[2]
DATA = HUB / "results/rl/rl_trio_32k_live.json"
OUT = HUB / "figures/rl-run2-live-curves.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save_opaque_rgb(fig: plt.Figure, out_path: Path) -> None:
    tmp = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=175, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    im = Image.open(tmp)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3] if im.mode == "RGBA" else None)
        im = bg
    im.save(out_path, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    print(f"Wrote opaque RGB PNG: {out_path} ({im.size[0]}x{im.size[1]})")


def seg_ma(
    xs: list[int],
    ys: list[float],
    splits: tuple[int, ...] = (150, 300),
    win: int = 5,
) -> list[tuple[list[int], np.ndarray]]:
    """Compute moving average separately across restart boundaries so restarts don't smear."""
    bounds = [(-10**9, splits[0])] + [
        (splits[i], splits[i + 1]) for i in range(len(splits) - 1)
    ] + [(splits[-1], 10**9)]
    out = []
    for lo, hi in bounds:
        pts = [(x, y) for x, y in zip(xs, ys) if lo < x <= hi]
        if not pts:
            continue
        sx, sy = [p[0] for p in pts], [p[1] for p in pts]
        if len(sy) >= win:
            ma = np.convolve(sy, np.ones(win) / win, mode="valid")
            out.append((sx[win - 1:], ma))
        else:
            out.append((sx, np.array(sy)))
    return out


def main() -> None:
    d = json.loads(DATA.read_text())
    r1_pre = [dict(s, global_step=s["step"]) for s in d["steps"] if s["step"] <= 150]
    r2 = d["run2_67029"]
    r2_steps = [dict(s, global_step=150 + s["step"]) for s in r2["steps"] if s["step"] <= 150]
    r3 = d.get("run3_67141", {})
    r3_steps = [dict(s, global_step=300 + s["step"]) for s in r3.get("steps", []) if s["step"] <= 80]
    r3b = d.get("run3b_67403", {})
    r3b_steps = [dict(s, global_step=380 + s["step"]) for s in r3b.get("steps", [])]
    steps = r1_pre + r2_steps + r3_steps + r3b_steps
    splits = (150, 300, 380)

    orch_steps = [s for s in steps if "reward" in s]
    xs = [s["global_step"] for s in orch_steps]
    rew = [s["reward"] for s in orch_steps]
    tr = [s["trainable_pct"] for s in orch_steps]
    err = [s["error_pct"] for s in orch_steps]
    trunc = [s["trunc_pct"] for s in orch_steps]
    max_g = xs[-1]
    max_r3b_local = max(0, max_g - 380)

    fig, axes = plt.subplots(4, 2, figsize=(16.2, 19.2))
    ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8 = axes.flat

    env_specs = [
        ("english-math", "EN Math", "#1D4ED8", "-"),
        ("finnish-math", "FI Math", "#60A5FA", "--"),
        ("ifeval-en", "IFEval EN", "#047857", "-"),
        ("ifeval-fi", "IFEval FI", "#34D399", "--"),
        ("mtifeval-en", "MT-IFEval EN", "#6D28D9", "-"),
        ("mtifeval-fi", "MT-IFEval FI", "#A78BFA", "--"),
        ("judge-eu31-think", "EU-34 Judge /thk", "#B45309", "-"),
        ("judge-eu31-nothink", "EU-34 Judge /nt", "#F59E0B", "--"),
        ("judge-safety-nothink", "Safety Cal /nt", "#DC2626", "-"),
    ]

    # --- Panel A: Overall Reward & Rollout Health ---
    ax1.plot(xs, rew, color="#0F766E", linewidth=1.0, alpha=0.35, label="Step Reward (raw)")
    for i, (mx, my) in enumerate(seg_ma(xs, rew, splits=splits, win=5)):
        ax1.plot(mx, my, color="#0F766E", linewidth=2.5, label="Reward (5-step MA)" if i == 0 else None)
    ax1.set_ylabel("Mean Reward", color="#0F766E", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0.35, 0.80)
    ax1.tick_params(axis="y", colors="#0F766E")

    ax1r = ax1.twinx()
    ax1r.plot(xs, tr, color="#2563EB", linewidth=1.4, linestyle="--", alpha=0.80, label="Trainable %")
    ax1r.plot(xs, trunc, color="#D97706", linewidth=1.6, label="Truncation % (32k)")
    ax1r.plot(xs, err, color="#DC2626", linewidth=1.5, alpha=0.85, label="Stale Cancel % (0 crashes)")
    ax1r.set_ylabel("Health (%)", color="#1E3A8A", fontsize=9.5, fontweight="bold")
    ax1r.set_ylim(-2, 106)
    ax1r.grid(False)

    ax1.set_xlim(0, max_g + 8)
    ax1.set_xlabel("Global RLVR Step (bs=1024, g=8 → 128 unique prompts/step)", fontsize=8.8)
    ax1.set_title(f"A. Overall Reward & Rollout Health (Global Steps 1–{max_g})", fontsize=10.5, fontweight="bold", pad=8)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.8, framealpha=0.95)

    # --- Panel B: Per-Environment Reward (All 9 Environments) ---
    for ekey, elabel, col, ls in env_specs:
        exs = [s["global_step"] for s in orch_steps if ekey in s.get("envs", {})]
        eys = [s["envs"][ekey]["reward"] for s in orch_steps if ekey in s.get("envs", {})]
        if not exs:
            continue
        ax2.plot(exs, eys, color=col, linewidth=0.7, alpha=0.16)
        segs = seg_ma(exs, eys, splits=splits, win=5)
        last_val = segs[-1][1][-1] if segs else eys[-1]
        for i, (mx, my) in enumerate(segs):
            ax2.plot(mx, my, color=col, linewidth=2.0, linestyle=ls,
                     label=f"{elabel} ({last_val:.2f})" if i == 0 else None)

    ax2.set_xlim(0, max_g + 8)
    ax2.set_ylim(0.10, 1.02)
    ax2.set_xlabel("Global RLVR Step", fontsize=8.8)
    ax2.set_ylabel("Env Effective Reward (5-step MA)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Per-Environment Effective Reward — All 9 Environments (5-step MA)", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.5, framealpha=0.95)

    # --- Panel C: Trainer Stability (Entropy, Grad Norm, Mismatch KL) ---
    ts = [s for s in steps if "entropy" in s and s.get("mismatch_kl") is not None]
    tx = [s["global_step"] for s in ts]
    ent = [s["entropy"] for s in ts]
    kl = [s["mismatch_kl"] * 1000.0 for s in ts]
    gn = [s["grad_norm"] for s in ts]

    ax3.plot(tx, ent, color="#0F766E", linewidth=1.9, label=f"Policy Entropy (latest {ent[-1]:.2f})")
    ax3.plot(tx, gn, color="#2563EB", linewidth=1.7, label=f"Grad Norm (latest {gn[-1]:.3f})")
    ax3.set_ylabel("Entropy / Grad Norm", fontsize=9.5, fontweight="bold")
    ax3.set_ylim(0.0, max(1.15, max(max(ent), max(gn)) * 1.12))

    ax3r = ax3.twinx()
    ax3r.semilogy(tx, [max(v, 0.1) for v in kl], color="#DC2626", linewidth=1.9, linestyle="--",
                  label=f"Mismatch KL ×1e-3 (log; latest {kl[-1]:.1f})")
    ax3r.axhline(10.0, color="#DC2626", linestyle=":", linewidth=1.1, alpha=0.75)
    ax3r.text(8, 11.8, "KL stop threshold (0.01)", fontsize=7.6, color="#DC2626", fontweight="bold")
    ax3r.set_ylabel("Mismatch KL (×10⁻³, log scale)", color="#DC2626", fontsize=9.2, fontweight="bold")
    ax3r.set_ylim(0.3, 25.0)
    ax3r.tick_params(axis="y", colors="#DC2626")
    ax3r.grid(False)

    ax3.set_xlim(0, max_g + 8)
    ax3.set_xlabel("Global RLVR Step", fontsize=8.8)
    ax3.set_title("C. Trainer Stability — Flat 0.0005 Mismatch KL Across Run 2 & Run 3", fontsize=10.5, fontweight="bold", pad=8)
    h3, l3 = ax3.get_legend_handles_labels()
    h4, l4 = ax3r.get_legend_handles_labels()
    ax3.legend(h3 + h4, l3 + l4, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.9, framealpha=0.95)

    # --- Panel D: Native EU Fluency Guard (Lingsoft LFBx 23L, Stitched) ---
    r1_lfbx = [(int(k), float(v)) for k, v in d.get("lfbx", {}).items() if int(k) <= 150]
    r2_lfbx = [(150 + int(k), float(v)) for k, v in r2.get("lfbx", {}).items()]
    r3_lfbx = [(300 + int(k), float(v)) for k, v in r3.get("lfbx", {}).items() if int(k) <= 80]
    r3b_lfbx = [(380 + int(k), float(v)) for k, v in r3b.get("lfbx", {}).items()]
    lfbx_pts = sorted(r1_lfbx + r2_lfbx + r3_lfbx + r3b_lfbx)
    if lfbx_pts:
        lx, ly = zip(*lfbx_pts)
        ax4.plot(lx, ly, color="#0F766E", marker="o", markersize=5.6, linewidth=2.3,
                 label=f"Stitched RLVR (R1→R2→R3→R3b to g{lx[-1]})")
        key_steps = {0, 50, 100, 150, 200, 250, 300, lx[-1]}
        for x0, y0 in lfbx_pts:
            if x0 in key_steps:
                dy = -0.58 if x0 in (200, 250, 300) else 0.32
                va = "bottom" if dy > 0 else "top"
                ax4.text(x0, y0 + dy, f"{y0:.2f}%", ha="center", va=va, fontsize=7.8, fontweight="bold", color="#115E59")
    ax4.axhline(51.17, color="#475569", linestyle=":", linewidth=1.3, label="Prelude Base 256k (51.17%)")
    ax4.axhline(50.03, color="#2563EB", linestyle="--", linewidth=1.2, alpha=0.8, label="Pre-RL S2-Merge-Trio-Safe (50.03%)")
    ax4.axhline(49.50, color="#DC2626", linestyle="-.", linewidth=1.2, alpha=0.8, label="Hard EU Fluency Floor (49.50%)")
    ax4.axhline(44.85, color="#D97706", linestyle="--", linewidth=1.2, label="Qwen3.5-9B (44.85%)")
    ax4.set_xlim(-4, max_g + 12)
    ax4.set_ylim(43.5, 52.3)
    ax4.set_xlabel("Global RLVR Step (10-step HF checkpoints)", fontsize=8.8)
    ax4.set_ylabel("Lingsoft LFBx 23L CF Acc (%) ↑", fontsize=9.5, fontweight="bold")
    n_green = sum(1 for _, v in lfbx_pts if v >= 49.5)
    ax4.set_title(f"D. Hard Native EU Fluency Guard ({n_green}/{len(lfbx_pts)} Green >= 49.5%)", fontsize=10.5, fontweight="bold", pad=8)
    ax4.legend(loc="lower right", fontsize=7.8, framealpha=0.95)

    # --- Panel E: Per-Environment Batch Share (SampleMixer, All 9 Envs) ---
    for ekey, elabel, col, ls in env_specs:
        exs = [s["global_step"] for s in orch_steps if ekey in s.get("envs", {})]
        eys = [s["envs"][ekey]["ratio"] for s in orch_steps if ekey in s.get("envs", {})]
        if not exs:
            continue
        ax5.plot(exs, eys, color=col, linewidth=0.6, alpha=0.14)
        segs = seg_ma(exs, eys, splits=splits, win=5)
        last_val = segs[-1][1][-1] if segs else eys[-1]
        for i, (mx, my) in enumerate(segs):
            ax5.plot(mx, my, color=col, linewidth=1.9, linestyle=ls,
                     label=f"{elabel} ({last_val:.1f}%)" if i == 0 else None)

    ax5.set_xlim(0, max_g + 8)
    ax5.set_ylim(0, 42)
    ax5.set_xlabel("Global RLVR Step", fontsize=8.8)
    ax5.set_ylabel("Actual Batch Share (%, 5-step MA)", fontsize=9.5, fontweight="bold")
    ax5.set_title("E. Per-Environment Batch Share — All 9 Envs (SampleMixer from g150)", fontsize=10.5, fontweight="bold", pad=8)
    ax5.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.5, framealpha=0.95)

    # --- Panel F: Live Token-Level Format Validity (Run 2 + Run 3 stitched) ---
    tfv_r2 = r2.get("think_format_valid", {})
    tfv_r3 = r3.get("think_format_valid", {})
    tfv_r3b = r3b.get("think_format_valid", {})
    tfv_cfg = [
        ("judge-eu31-nothink", "EU-34 Judge /no_think", "#D97706", "-", 2.1),
        ("judge-safety-nothink", "Safety Cal /no_think", "#DC2626", "-", 2.1),
        ("agg", "All 9 Envs (aggregate)", "#1F4E79", "-", 2.3),
        ("judge-eu31-think", "EU-34 Judge /think", "#6D28D9", "--", 1.7),
    ]
    for key, lbl, col, ls, lw in tfv_cfg:
        pts2 = [(150 + p[0], 100.0 * p[1]) for p in tfv_r2.get(key, [])]
        pts3 = [(300 + p[0], 100.0 * p[1]) for p in tfv_r3.get(key, []) if p[0] <= 80]
        pts3b = [(380 + p[0], 100.0 * p[1]) for p in tfv_r3b.get(key, [])]
        pts = sorted(pts2 + pts3 + pts3b)
        if not pts:
            continue
        txs, tys = zip(*pts)
        ax6.plot(txs, tys, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} ({tys[-1]:.1f}%)")
    if tfv_r2.get("judge-eu31-nothink"):
        s0, v0 = tfv_r2["judge-eu31-nothink"][0]
        ax6.annotate(
            f"g151 restart: {v0*100:.1f}%",
            xy=(150 + s0, v0 * 100),
            xytext=(150 + s0 + 18, v0 * 100 - 2.2),
            fontsize=7.9,
            color="#B45309",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#B45309", "lw": 0.9},
        )
    ax6.set_xlim(148, max_g + 8)
    ax6.set_ylim(76, 101.5)
    ax6.set_xlabel("Global RLVR Step (Run 2 g151–300 → Run 3 g301–current)", fontsize=8.8)
    ax6.set_ylabel("Valid Format Rate (%)", fontsize=9.5, fontweight="bold")
    ax6.set_title(f"F. Format Validity under ThinkFormatPenaltyConfig (LIVE to g{max_g})", fontsize=10.5, fontweight="bold", pad=8)
    ax6.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    # --- Panel G: Thinking (CoT) Tokens per Environment ---
    tok_data = d.get("token_usage_stitched", {})
    think_envs = [
        ("english-math", "EN Math", "#1D4ED8", "-"),
        ("finnish-math", "FI Math", "#60A5FA", "--"),
        ("mtifeval-en", "MT-IFEval EN", "#6D28D9", "-"),
        ("mtifeval-fi", "MT-IFEval FI", "#A78BFA", "--"),
        ("judge-eu31-think", "EU-34 Judge /thk", "#B45309", "-"),
        ("agg", "Overall /thk Mean", "#0F172A", ":"),
    ]
    for ekey, elabel, col, ls in think_envs:
        pts = [(p[0], p[1]) for p in tok_data.get(ekey, []) if p[1] is not None and p[1] > 0]
        if not pts:
            continue
        exs, eys = [p[0] for p in pts], [p[1] for p in pts]
        ax7.plot(exs, eys, color=col, linewidth=0.7, alpha=0.16)
        segs = seg_ma(exs, eys, splits=splits, win=5)
        last_val = segs[-1][1][-1] if segs else eys[-1]
        for i, (mx, my) in enumerate(segs):
            ax7.plot(mx, my, color=col, linewidth=2.1 if ekey != "agg" else 1.8, linestyle=ls,
                     label=f"{elabel} ({last_val:.0f})" if i == 0 else None)
    ax7.set_xlim(0, max_g + 8)
    ax7.set_ylim(0, 9500)
    ax7.set_xlabel("Global RLVR Step", fontsize=8.8)
    ax7.set_ylabel("Mean Think Tokens (5-step MA)", fontsize=9.5, fontweight="bold")
    ax7.set_title("G. Thinking (CoT) Token Usage — Effective Rollouts (5-step MA)", fontsize=10.5, fontweight="bold", pad=8)
    ax7.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.6, framealpha=0.95)

    # --- Panel H: Answer (Post-Think) & /no_think Output Tokens ---
    ans_envs = [
        ("english-math", "EN Math (ans)", "#1D4ED8", "-"),
        ("finnish-math", "FI Math (ans)", "#60A5FA", "--"),
        ("mtifeval-en", "MT-IFEval EN (ans)", "#6D28D9", "-"),
        ("mtifeval-fi", "MT-IFEval FI (ans)", "#A78BFA", "--"),
        ("judge-eu31-think", "EU-34 /thk (ans)", "#B45309", "-"),
        ("judge-eu31-nothink", "EU-34 /nt (out)", "#F59E0B", "--"),
        ("judge-safety-nothink", "Safety /nt (out)", "#DC2626", "-"),
        ("ifeval-en", "IFEval EN (tot*)", "#047857", ":"),
        ("ifeval-fi", "IFEval FI (tot*)", "#34D399", ":"),
    ]
    for ekey, elabel, col, ls in ans_envs:
        pts = []
        for s, tt, ot in tok_data.get(ekey, []):
            if ot is None:
                continue
            val = max(0.0, ot - tt) if (tt is not None and tt > 0) else ot
            pts.append((s, val))
        if not pts:
            continue
        exs, eys = [p[0] for p in pts], [p[1] for p in pts]
        ax8.plot(exs, eys, color=col, linewidth=0.6, alpha=0.14)
        segs = seg_ma(exs, eys, splits=splits, win=5)
        last_val = segs[-1][1][-1] if segs else eys[-1]
        for i, (mx, my) in enumerate(segs):
            ax8.plot(mx, my, color=col, linewidth=1.9, linestyle=ls,
                     label=f"{elabel} ({last_val:.0f})" if i == 0 else None)
    ax8.set_xlim(0, max_g + 8)
    ax8.set_ylim(0, 5600)
    ax8.set_xlabel("Global RLVR Step (*IFEval logs total output incl. think)", fontsize=8.8)
    ax8.set_ylabel("Mean Answer / Output Tokens (5-step MA)", fontsize=9.5, fontweight="bold")
    ax8.set_title("H. Answer (Post-Think) & /no_think Output Tokens (5-step MA)", fontsize=10.5, fontweight="bold", pad=8)
    ax8.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.4, framealpha=0.95)

    # Vertical markers across all global-step panels
    for _ax in (ax1, ax2, ax3, ax4, ax5, ax7, ax8):
        _ax.axvline(60, color="#7C3AED", linestyle=":", linewidth=1.1, alpha=0.65, zorder=2)
        _ax.axvline(150, color="#0F172A", linestyle="--", linewidth=1.5, alpha=0.85, zorder=3)
        if max_g > 300:
            _ax.axvline(300, color="#0369A1", linestyle="--", linewidth=1.5, alpha=0.88, zorder=3)
        if max_g > 380:
            _ax.axvline(380, color="#059669", linestyle="--", linewidth=1.5, alpha=0.90, zorder=3)
    if max_g > 300:
        ax6.axvline(300, color="#0369A1", linestyle="--", linewidth=1.5, alpha=0.88, zorder=3)
    if max_g > 380:
        ax6.axvline(380, color="#059669", linestyle="--", linewidth=1.5, alpha=0.90, zorder=3)

    # Annotate restart markers on Panel A
    ax1.text(62, 0.788, "s60\nsafety_v2", fontsize=7.0, color="#7C3AED", va="top", ha="left")
    ax1.text(153, 0.788, "g150: Run 2\n(PRs #7–#9, KL=1e-3)", fontsize=7.0, color="#0F172A",
             fontweight="bold", va="top", ha="left",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8, alpha=0.92))
    if max_g > 300:
        ax1.text(302, 0.788, "g300: R3\n(os=1.0)", fontsize=6.8, color="#0369A1",
                 fontweight="bold", va="top", ha="left",
                 bbox=dict(boxstyle="round,pad=0.16", facecolor="#F0F9FF", edgecolor="#7DD3FC", lw=0.8, alpha=0.92))
    if max_g > 380:
        if max_g < 435:
            ax1.text(377, 0.725, "g380: R3b\n(slack=0, max=0.95)", fontsize=6.8, color="#047857",
                     fontweight="bold", va="top", ha="right",
                     bbox=dict(boxstyle="round,pad=0.16", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.8, alpha=0.94))
        else:
            ax1.text(382, 0.788, "g380: R3b\n(slack=0, max=0.95)", fontsize=6.8, color="#047857",
                     fontweight="bold", va="top", ha="left",
                     bbox=dict(boxstyle="round,pad=0.16", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.8, alpha=0.92))

    title_tail = f"→ R3 301–380 → R3b 381–{max_g} (local {max_r3b_local}/100)" if max_g > 380 else f"→ R3 301–{max_g}"
    fig.suptitle(
        f"Prelude 9B Phase-3 32k Mixed RLVR — Stitched Live Dashboard (R1 1–150 → R2 151–300 {title_tail})",
        fontsize=12.3,
        fontweight="bold",
        y=1.005,
    )
    fig.tight_layout(h_pad=4.0, w_pad=2.2)
    save_opaque_rgb(fig, OUT)


if __name__ == "__main__":
    main()
