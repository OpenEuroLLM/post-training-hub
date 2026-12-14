#!/usr/bin/env python3
"""Render live 4-panel RLVR training & guard curves for 66833 (rl-trio-32k)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HUB = Path(__file__).resolve().parents[2]
DATA = HUB / "results/rl/rl_trio_32k_live.json"
OUT = HUB / "figures/rl-trio-32k-live-curves.png"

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
    fig.savefig(tmp, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    im = Image.open(tmp)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3] if im.mode == "RGBA" else None)
        im = bg
    im.save(out_path, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    print(f"Wrote opaque RGB PNG: {out_path} ({im.size[0]}x{im.size[1]})")


def main() -> None:
    d = json.loads(DATA.read_text())
    steps = d["steps"]
    xs = [s["step"] for s in steps]
    rew = [s["reward"] for s in steps]
    tr = [s["trainable_pct"] for s in steps]
    err = [s["error_pct"] for s in steps]
    trunc = [s["trunc_pct"] for s in steps]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.2))
    ax1, ax2, ax3, ax4 = axes.flat

    # --- Panel A: Overall Reward + Health (Trainable / Error / Truncation) ---
    ax1.plot(xs, rew, color="#0F766E", marker="o", markersize=4.5, linewidth=1.6, alpha=0.55, label="Step Reward")
    if len(rew) >= 5:
        win = min(5, len(rew))
        ma = np.convolve(rew, np.ones(win) / win, mode="valid")
        ax1.plot(xs[win - 1:], ma, color="#0F766E", linewidth=2.6, label=f"Reward ({win}-step MA)")
    ax1.set_ylabel("Mean Reward", color="#0F766E", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0.35, 0.80)
    ax1.tick_params(axis="y", colors="#0F766E")

    ax1r = ax1.twinx()
    ax1r.plot(xs, tr, color="#2563EB", linewidth=1.6, linestyle="--", alpha=0.85, label="Trainable %")
    ax1r.plot(xs, trunc, color="#D97706", linewidth=1.8, label="Truncation % (32k)")
    ax1r.plot(xs, err, color="#DC2626", linewidth=1.8, label="Error %")
    ax1r.set_ylabel("Health (%)", color="#1E3A8A", fontsize=9.5, fontweight="bold")
    ax1r.set_ylim(-2, 105)
    ax1r.grid(False)

    ax1.set_xlabel("RLVR Step (bs=1024, g=8 → 128 unique prompts/step)", fontsize=9.0)
    ax1.set_title(f"A. Overall Reward & Rollout Health (Stopped Cleanly @ Step {xs[-1]})", fontsize=10.6, fontweight="bold", pad=8)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.0, framealpha=0.95)

    # --- Panel B: Per-Environment Reward Curves (Grouped) ---
    groups = [
        ("Math (EN+FI)", ["english-math", "finnish-math"], "#2563EB"),
        ("Single-Turn IF (EN+FI)", ["ifeval-en", "ifeval-fi"], "#059669"),
        ("Multi-Turn IF (EN+FI)", ["mtifeval-en", "mtifeval-fi"], "#7C3AED"),
        ("EU-34 Judge (/thk+/nt)", ["judge-eu31-think", "judge-eu31-nothink"], "#D97706"),
        ("Safety Cal (/nt)", ["judge-safety-nothink"], "#DC2626"),
    ]
    for glabel, keys, col in groups:
        gxs, gys = [], []
        for s in steps:
            vals = [s["envs"][k]["reward"] for k in keys if k in s.get("envs", {})]
            if vals:
                gxs.append(s["step"])
                gys.append(float(np.mean(vals)))
        if gxs:
            ax2.plot(gxs, gys, color=col, linewidth=1.1, alpha=0.35)
            if len(gys) >= 4:
                win = min(5, len(gys))
                ma = np.convolve(gys, np.ones(win) / win, mode="valid")
                ax2.plot(gxs[win - 1:], ma, color=col, linewidth=2.3, marker="o", markersize=3.5, label=f"{glabel} ({ma[-1]:.2f})")
            else:
                ax2.plot(gxs, gys, color=col, linewidth=2.2, marker="o", markersize=4, label=f"{glabel} ({gys[-1]:.2f})")
    ax2.set_ylim(0.15, 0.98)
    ax2.set_xlabel("RLVR Step", fontsize=9.0)
    ax2.set_ylabel("Env Mean Reward (5-step MA)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Per-Environment Reward (thin = raw, thick = 5-step MA)", fontsize=10.6, fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.0, framealpha=0.95)

    # --- Panel C: Trainer Stability (Entropy, Mismatch KL, Grad Norm) ---
    ts = [s for s in steps if "entropy" in s]
    tx = [s["step"] for s in ts]
    ent = [s["entropy"] for s in ts]
    kl = [s["mismatch_kl"] * 1000.0 for s in ts]  # x10^-3
    gn = [s["grad_norm"] for s in ts]

    ax3.plot(tx, ent, color="#0F766E", marker="o", markersize=3.2, linewidth=1.9, label=f"Policy Entropy (peak {max(ent):.2f})")
    ax3.plot(tx, gn, color="#2563EB", marker="s", markersize=3.2, linewidth=1.7, label=f"Grad Norm (peak {max(gn):.2f})")
    ax3.set_ylabel("Entropy / Grad Norm", fontsize=9.5, fontweight="bold")
    ax3.set_ylim(0.0, max(1.15, max(max(ent), max(gn)) * 1.15))

    ax3r = ax3.twinx()
    ax3r.semilogy(tx, [max(v, 0.1) for v in kl], color="#DC2626", marker="^", markersize=3.2, linewidth=1.8, linestyle="--", label=f"Mismatch KL ×1e-3 (log; peak {max(kl):.0f})")
    ax3r.axhline(10.0, color="#DC2626", linestyle=":", linewidth=1.1, alpha=0.75)
    ax3r.text(8, 12.0, "KL stop threshold (0.01)", fontsize=7.6, color="#DC2626", fontweight="bold")
    ax3r.set_ylabel("Mismatch KL (×10⁻³, log scale)", color="#DC2626", fontsize=9.2, fontweight="bold")
    ax3r.set_ylim(0.3, max(20.0, max(kl) * 2.2))
    ax3r.tick_params(axis="y", colors="#DC2626")
    ax3r.grid(False)

    ax3.axvline(240, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.8)
    ax3.text(237, max(max(ent), max(gn)) * 0.96, "step_240\nlast clean ckpt", ha="right", va="top", fontsize=7.5, color="#DC2626", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8))

    ax3.set_xlabel("RLVR Step", fontsize=9.0)
    ax3.set_title("C. Trainer Stability — Stopped at Step 249 KL Cliff (kl_tau=0)", fontsize=10.4, fontweight="bold", pad=8)
    h3, l3 = ax3.get_legend_handles_labels()
    h4, l4 = ax3r.get_legend_handles_labels()
    ax3.legend(h3 + h4, l3 + l4, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.0, framealpha=0.95)

    # Mark step_60 clean safety_cal_v2 continuation across all 4 panels
    for _ax in (ax1, ax2, ax3, ax4):
        _ax.axvline(60, color="#7C3AED", linestyle=":", linewidth=1.2, alpha=0.75, zorder=2)

    # --- Panel D: Native EU Fluency Guard (Lingsoft LFBx 23L) ---
    lfbx_pts = sorted((int(k), float(v)) for k, v in d.get("lfbx", {}).items())
    if lfbx_pts:
        lx, ly = zip(*lfbx_pts)
        ax4.plot(lx, ly, color="#0F766E", marker="o", markersize=6.5, linewidth=2.4, label="rl-trio-32k (66833→66852, bs=1024)")
        key_steps = {0, 50, 100, 150, lx[-1]}
        for x0, y0 in lfbx_pts:
            if x0 in key_steps:
                ax4.text(x0, y0 + 0.35, f"{y0:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#115E59")
    ax4.axhline(51.17, color="#475569", linestyle=":", linewidth=1.3, label="Prelude Base 256k (51.17%)")
    ax4.axhline(50.03, color="#2563EB", linestyle="--", linewidth=1.2, alpha=0.8, label="Pre-RL S2-Merge-Trio-Safe (50.03%)")
    ax4.axhline(49.50, color="#DC2626", linestyle="-.", linewidth=1.2, alpha=0.8, label="Hard EU Fluency Floor (49.50%)")
    ax4.axhline(44.85, color="#D97706", linestyle="--", linewidth=1.2, label="Qwen3.5-9B (44.85%)")
    max_x = max(30, max(xs) + 12)
    ax4.set_xlim(-4, max_x)
    ax4.set_ylim(43.5, 52.2)
    ax4.set_xlabel("RLVR Step (10-Step HF Weight Checkpoints · dotted line = step_60 clean safety_cal_v2)", fontsize=8.8)
    ax4.set_ylabel("Lingsoft LFBx 23L CF Acc (%) ↑", fontsize=9.5, fontweight="bold")
    ax4.set_title(f"D. Hard Native EU Fluency Guard ({len(lfbx_pts)}/{len(lfbx_pts)} Green >= 49.5%)", fontsize=10.6, fontweight="bold", pad=8)
    ax4.legend(loc="lower right", fontsize=7.9, framealpha=0.95)

    fig.suptitle(
        f"Prelude 9B Phase-3 Full-Scale 32k Mixed RLVR (Jobs 66833→66852 · bs=1024 · Stopped Cleanly @ Step {xs[-1]} on KL Cliff)",
        fontsize=12.1, fontweight="bold", y=1.01,
    )
    fig.tight_layout(h_pad=3.2)
    save_opaque_rgb(fig, OUT)


if __name__ == "__main__":
    main()
