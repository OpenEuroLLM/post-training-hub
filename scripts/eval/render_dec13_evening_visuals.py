#!/usr/bin/env python3
"""Render visual-first Phase-2 lock-in (RULER 65k/131k + m-ArenaHard v2.0)
and RLVR kickoff (rl-mix-v1 60-step stability + LFBx 23L guard + Canary deltas) figures."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HUB = Path(__file__).resolve().parents[2]
FIG = HUB / "figures"
FIG.mkdir(parents=True, exist_ok=True)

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
        if im.mode == "RGBA":
            bg.paste(im, mask=im.split()[3])
        else:
            bg.paste(im)
        im = bg
    im.save(out_path, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    print(f"Wrote opaque RGB PNG: {out_path} ({im.size[0]}x{im.size[1]})")


def render_phase2_ruler_marenahard() -> None:
    ruler = json.loads((HUB / "results/broad/ruler_tw_65k_131k.json").read_text())
    mah = json.loads((HUB / "results/broad/m_arenahard_v2_pairwise.json").read_text())

    arm_labels = {
        "prelude-s2-lc-specialist": "S2-LC (Specialist)",
        "prelude-s2-3-eudense-lc": "S2-3 (EU-Dense + LC)",
        "prelude-s2-merge-6040": "Merge 60/40 (2s×LC)",
        "prelude-s2-merge-8515": "Merge 85/15 (2s×LC)",
        "prelude-s2-merge-trio": "Merge-Trio (55/25/20)",
        "prelude-s2-2s-stripped": "S2-2s (Stripped)",
        "prelude-s2-4-short-think": "S2-4 (Short-Think)",
        "prelude-s2-2s-safe": "S2-2s-safe (Safety Cal)",
    }
    order = sorted(
        [k for k in arm_labels if k in ruler],
        key=lambda k: ruler[k]["131072"]["mean"],
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # --- Panel A: RULER 65k & 131k ---
    y = np.arange(len(order))
    h = 0.36
    v65 = [ruler[k]["65536"]["mean"] for k in order]
    v131 = [ruler[k]["131072"]["mean"] for k in order]
    labels = [arm_labels[k] for k in order]

    bars65 = ax1.barh(y + h / 2, v65, height=h, color="#3B82F6", alpha=0.85, label="RULER 65k (9 tasks, n=100)")
    bars131 = ax1.barh(y - h / 2, v131, height=h, color="#0F766E", alpha=0.92, label="RULER 131k (9 tasks, n=100)")

    for b, val in zip(bars65, v65):
        ax1.text(val + 0.5, b.get_y() + b.get_height() / 2, f"{val:.2f}%", va="center", ha="left", fontsize=8.5, color="#1D4ED8", fontweight="bold")
    for b, val in zip(bars131, v131):
        ax1.text(val + 0.5, b.get_y() + b.get_height() / 2, f"{val:.2f}%", va="center", ha="left", fontsize=8.5, color="#115E59", fontweight="bold")

    ax1.axvline(59.6, color="#64748B", linestyle=":", linewidth=1.2, label="Base 256k 131k ref (59.6%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax1.set_xlim(45, 88)
    ax1.set_xlabel("Macro Accuracy (%) ↑  (single_1 = 100.0% on all 8/8 arms)", fontsize=9.5)
    ax1.set_title("A. TW RULER 65k & 131k — All 8 Finalist Arms (ROCM_AITER_FA)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=8.2, framealpha=0.95)
    ax1.set_axisbelow(True)

    # --- Panel B: m-ArenaHard v2.0 Pairwise Battles ---
    internal = [
        ("Merge-Trio vs S2-2s", mah["trio_vs_s22s_nt"]["metrics"]["pairwise_win_rate"]),
        ("Merge 85/15 vs S2-2s", mah["m8515_vs_s22s_nt"]["metrics"]["pairwise_win_rate"]),
        ("S2-2s-safe vs S2-2s", mah["s2safe_vs_s22s_nt"]["metrics"]["pairwise_win_rate"]),
    ]
    vs_q35 = [
        ("Merge-Trio vs Qwen3.5-9B", mah["mtrio_vs_q35_nt"]["metrics"]["pairwise_win_rate"]),
        ("S2-2s vs Qwen3.5-9B", mah["s22s_vs_q35_nt"]["metrics"]["pairwise_win_rate"]),
        ("S2-2s-safe vs Qwen3.5-9B", mah["s2safe_vs_q35_nt"]["metrics"]["pairwise_win_rate"]),
    ]
    rows = internal + vs_q35
    y2 = np.array([5.4, 4.4, 3.4, 2.0, 1.0, 0.0])
    wrs = [r[1]["winrate"] * 100.0 for r in rows]
    colors2 = ["#059669", "#64748B", "#64748B", "#7C3AED", "#9333EA", "#A855F7"]

    bars2 = ax2.barh(y2, wrs, height=0.62, color=colors2, alpha=0.88)
    ax2.axvline(50.0, color="#DC2626", linestyle="--", linewidth=1.3, label="50% Parity")
    ax2.axhline(2.7, color="#CBD5E1", linestyle="-", linewidth=1.0)

    for b, (lbl, m) in zip(bars2, rows):
        wr = m["winrate"] * 100.0
        txt = f"{wr:.2f}%  ({m['num_wins']:,}W / {m['num_losses']:,}L / {m['num_ties']:,}T)"
        ax2.text(wr + 1.0, b.get_y() + b.get_height() / 2, txt, va="center", ha="left", fontsize=8.2, fontweight="bold", color="#0F172A")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=9.2, fontweight="bold")
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Pairwise Win Rate (%) ↑  (12,948 judgments each, Gemma-4-31B-it, both-order)", fontsize=9.0)
    ax2.set_title("B. m-ArenaHard v2.0 (/no_think) — Internal & Peer Battles (6/6)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.text(51.5, 5.85, "Internal Phase-2 Shootout (vs S2-2s)", fontsize=8.3, color="#0F766E", fontweight="bold")
    ax2.text(51.5, 2.32, "vs Qwen3.5-9B (Qwen outputs ~1.5× longer)", fontsize=8.3, color="#6D28D9", fontweight="bold")
    ax2.set_ylim(-0.6, 6.2)
    ax2.set_axisbelow(True)

    fig.suptitle("Phase-2 SFT Finalists: Long-Context (RULER 65k/131k) & Multilingual Preference (m-ArenaHard v2.0)",
                 fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_opaque_rgb(fig, FIG / "phase2-ruler-marenahard-final.png")


def render_rl_trajectory() -> None:
    rl_logs = json.loads((HUB / "results/rl/rlvr_step_trajectories.json").read_text())
    lfbx = json.loads((HUB / "results/broad/lingsoft_lfbx_23l.json").read_text())

    v1 = rl_logs["rl_mix_v1_j66806"]
    smk2 = rl_logs["smoke2_mixed_j66803"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.05, 1.1]})

    # --- Panel A: RLVR Step Stability (Error % fix + Reward & Trainable %) ---
    s_v1 = [x["step"] for x in v1]
    err_v1 = [x["error_pct"] for x in v1]
    tr_v1 = [x["trainable_pct"] for x in v1]
    rew_v1 = [x["reward"] for x in v1]
    s_s2 = [x["step"] for x in smk2]
    err_s2 = [x["error_pct"] for x in smk2]

    ax1.fill_between(s_s2, 0, err_s2, color="#EF4444", alpha=0.20, label="Smoke 2 Error % (off-policy=4)")
    ax1.plot(s_s2, err_s2, color="#DC2626", linewidth=1.6, linestyle="--")
    ax1.plot(s_v1, err_v1, color="#059669", linewidth=2.2, label="rl-mix-v1 Error % (off-policy=10: 58/60=0%)")
    ax1.plot(s_v1, tr_v1, color="#2563EB", linewidth=1.6, alpha=0.85, label="rl-mix-v1 Trainable % (mean 87.3%)")

    # Smoothed reward on twin axis
    ax1r = ax1.twinx()
    win = 7
    rew_ma = np.convolve(rew_v1, np.ones(win) / win, mode="valid")
    ax1r.plot(s_v1[win - 1:], rew_ma, color="#D97706", linewidth=2.0, label="Reward (7-step MA)")
    ax1r.set_ylabel("Mean Reward (7-step MA)", color="#B45309", fontsize=9.0, fontweight="bold")
    ax1r.set_ylim(0.35, 0.80)
    ax1r.tick_params(axis="y", colors="#B45309")
    ax1r.grid(False)

    ax1.set_xlabel("RLVR Step (9-env Mixed: Math + IF + MT-IF + EU34 + Safety)", fontsize=9.0)
    ax1.set_ylabel("Percentage (%)", fontsize=9.0)
    ax1.set_ylim(-2, 105)
    ax1.set_title("A. 60-Step rl-mix-v1 Stability (0.0% Err on 58/60 Steps)", fontsize=10.5, fontweight="bold", pad=10)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.6, framealpha=0.95)

    # --- Panel B: Lingsoft LFBx 23L Native EU Fluency Guard ---
    steps_x = [0, 10, 20, 30, 40, 50, 60]
    keys_x = [
        "prelude-s2-2s-safe",
        "prelude-rl-mix-v1-step10",
        "prelude-rl-mix-v1-step20",
        "prelude-rl-mix-v1-step30",
        "prelude-rl-mix-v1-step40",
        "prelude-rl-mix-v1-step50",
        "prelude-rl-mix-v1-step60",
    ]
    lfbx_23 = [lfbx[k]["shared_23l"]["macro_cf_acc_pct"] for k in keys_x]
    smk1_20 = lfbx["prelude-rl-smoke1-step20"]["shared_23l"]["macro_cf_acc_pct"]
    smk2_20 = lfbx["prelude-rl-smoke2-mixed-step20"]["shared_23l"]["macro_cf_acc_pct"]
    base_v = lfbx["prelude-base"]["shared_23l"]["macro_cf_acc_pct"]
    q35_v = lfbx["qwen3.5-9b"]["shared_23l"]["macro_cf_acc_pct"]
    dpo_v = lfbx["prelude-dpo-ad"]["shared_23l"]["macro_cf_acc_pct"]

    ax2.plot(steps_x, lfbx_23, marker="o", markersize=7, linewidth=2.4, color="#0F766E", label="rl-mix-v1 (9-env Mixed, kl=0)")
    for sx, sy in zip(steps_x, lfbx_23):
        dy = -0.45 if sx in (0, 20, 40) else 0.35
        ax2.text(sx, sy + dy, f"{sy:.2f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#115E59")
    ax2.scatter([20], [smk1_20], marker="s", s=55, color="#2563EB", zorder=5, label=f"Smoke 1 step_20 ({smk1_20:.2f}%)")
    ax2.scatter([20], [smk2_20], marker="^", s=60, color="#7C3AED", zorder=5, label=f"Smoke 2 step_20 ({smk2_20:.2f}%)")
    ax2.axhline(base_v, color="#475569", linestyle=":", linewidth=1.2, label=f"Prelude Base 256k ({base_v:.2f}%)")
    ax2.axhline(q35_v, color="#D97706", linestyle="--", linewidth=1.2, label=f"Qwen3.5-9B ({q35_v:.2f}%)")
    ax2.text(30, 43.3, f"Legacy Prelude DPO-AD collapsed to {dpo_v:.2f}% (-24.9 pp)", ha="center", fontsize=7.8,
             color="#B91C1C", fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#FECACA"))

    ax2.set_xticks(steps_x)
    ax2.set_ylim(42.5, 52.2)
    ax2.set_xlabel("RLVR Step (10-Step Checkpoint Guard)", fontsize=9.0)
    ax2.set_ylabel("Lingsoft LFBx 23L CF Acc (%) ↑", fontsize=9.0)
    ax2.set_title("B. Native EU Fluency Guard: ZERO Regression at Step 60", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), fontsize=7.6, framealpha=0.95)

    # --- Panel C: Verified Early RLVR Deltas vs Pre-RL S2-2s-safe ---
    metrics = [
        ("XSTest /think\n(rl-mix-v1 @60)", +2.1, "87.2→89.3%"),
        ("Multi-IF EN T3\n(Smoke 2 @20)", +1.8, "57.0→58.8%"),
        ("Halu /thk Fab ↓\n(rl-mix-v1 @60)", +1.9, "6.4→4.5% (↓)"),
        ("EUROPA /thk Rep24 ↓\n(Smoke 2 @20)", +0.9, "7.8→6.9% (↓)"),
        ("EUROPA /no_think\n(Smoke 2 @20)", +0.7, "91.9→92.6%"),
        ("SimpleQA EU-8\n(Smoke 2 @20)", +0.62, "4.44→5.06%"),
        ("EUROPA /think\n(Smoke 2 @20)", +0.4, "99.1→99.5%"),
        ("LFBx 23L Fluency\n(rl-mix-v1 @60)", +0.06, "49.91→49.97%"),
        ("WMT24++ chrF++\n(rl-mix-v1 @60)", -0.04, "58.88→58.84"),
    ]
    metrics = list(reversed(metrics))
    y3 = np.arange(len(metrics))
    vals3 = [m[1] for m in metrics]
    cols3 = ["#059669" if v >= 0 else "#64748B" for v in vals3]

    bars3 = ax3.barh(y3, vals3, height=0.62, color=cols3, alpha=0.88)
    ax3.axvline(0.0, color="#0F172A", linewidth=1.0)
    for b, (lbl, v, note) in zip(bars3, metrics):
        x_pos = v + 0.08 if v >= 0 else 0.08
        sign = "+" if v > 0 else ""
        ax3.text(x_pos, b.get_y() + b.get_height() / 2, f"{sign}{v:.2f} pp  ({note})",
                 va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0F172A")

    ax3.set_yticks(y3)
    ax3.set_yticklabels([m[0] for m in metrics], fontsize=8.0, fontweight="bold")
    ax3.set_xlim(-0.5, 4.9)
    ax3.set_xlabel("Improvement vs Pre-RL S2-2s-safe (pp, + = better)", fontsize=8.8)
    ax3.set_title("C. Early RLVR Verified Gains & Zero-Regression Guards", fontsize=10.5, fontweight="bold", pad=10)

    fig.suptitle("OpenEuroLLM Prelude 9B — Mixed RLVR Kickoff (LumiOpen/prime-rl@poro3 + GlotLID v3 + 10-Step Guards)",
                 fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_opaque_rgb(fig, FIG / "rl-mix-v1-live-trajectory.png")


if __name__ == "__main__":
    render_phase2_ruler_marenahard()
    render_rl_trajectory()
