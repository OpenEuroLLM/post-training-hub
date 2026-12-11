#!/usr/bin/env python3
"""Render clean two-panel LINEAR EU corpus coverage chart (SFT vs. FinePDFs).

Splits Curated EU Assistant SFT (Millions, linear) and FinePDFs Native Prose
(Billions, linear + zoomed linear inset for the 11 smallest languages) so the
1,000x scale difference is immediately clear without a confusing log axis.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIRS = [
    REPO_ROOT / "figures",
    Path("/Users/jonathanburdge/git/OpenEuroLLM/figures"),
    Path("/Users/jonathanburdge/.gemini/antigravity/brain/63fd7ac8-cd57-4aa7-b7a3-239ef6cc2fae"),
]

# (iso, name, finepdfs_p256_M, silo_bridge_M, euroms_M)
EU_DATA = [
    ("ga", "Irish", 260, 0.20, 0.0),
    ("mt", "Maltese", 584, 0.003, 9.5),
    ("sq", "Albanian", 1577, 0.09, 9.8),
    ("gl", "Galician", 1597, 0.11, 9.9),
    ("mk", "Macedonian", 1780, 0.02, 9.8),
    ("eu", "Basque", 2229, 0.38, 9.9),
    ("et", "Estonian", 2327, 0.11, 9.8),
    ("is", "Icelandic", 2555, 0.02, 9.7),
    ("lv", "Latvian", 2618, 0.13, 9.9),
    ("lt", "Lithuanian", 4559, 0.79, 9.9),
    ("bs", "Bosnian", 4775, 0.12, 9.9),
    ("sl", "Slovenian", 5767, 0.29, 9.9),
    ("hr", "Croatian", 8453, 0.44, 10.0),
    ("sk", "Slovak", 8755, 0.24, 9.9),
    ("bg", "Bulgarian", 8908, 0.36, 9.9),
    ("no", "Norwegian", 9223, 0.55, 9.9),
    ("ca", "Catalan", 9344, 0.85, 10.0),
    ("sr", "Serbian", 9504, 0.50, 10.0),
    ("da", "Danish", 9923, 0.40, 10.0),
    ("fi", "Finnish", 10971, 1.54, 10.0),
    ("tr", "Turkish", 13402, 19.47, 10.1),
    ("el", "Greek", 14379, 5.29, 9.2),
    ("ro", "Romanian", 17251, 3.03, 10.0),
    ("sv", "Swedish", 19257, 2.22, 10.0),
    ("cs", "Czech", 23903, 1.41, 10.0),
    ("hu", "Hungarian", 24045, 5.71, 10.0),
    ("uk", "Ukrainian", 27050, 6.73, 10.1),
    ("nl", "Dutch", 37399, 3.26, 10.1),
    ("pl", "Polish", 38151, 9.72, 10.1),
    ("pt", "Portuguese", 78490, 71.15, 10.2),
    ("it", "Italian", 78675, 25.80, 10.2),
    ("fr", "French", 144776, 179.07, 10.2),
    ("de", "German", 147200, 43.36, 10.2),
    ("es", "Spanish", 191152, 116.00, 10.2),
]


def main() -> None:
    fig, (ax_sft, ax_fp) = plt.subplots(
        1, 2, figsize=(16.5, 9.2), facecolor="white",
        gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.28}
    )

    # --- Panel A: Curated EU Assistant SFT (LINEAR, Millions) ---
    sft_sorted = sorted(EU_DATA, key=lambda d: (d[3] + d[4], d[2]))
    y1 = np.arange(len(sft_sorted))
    eu_m = np.array([d[4] for d in sft_sorted])
    br_m = np.array([d[3] for d in sft_sorted])
    tot_m = eu_m + br_m
    lbl1 = [f"{d[1]} ({d[0]})" for d in sft_sorted]

    ax_sft.barh(y1, eu_m, height=0.72, color="#16a34a", label="EuroMultiSynth 33L Clean (/no_think, ~10M/lang; ga scrubbed)")
    ax_sft.barh(y1, br_m, left=eu_m, height=0.72, color="#ea580c", label="Silo-SFT-v1 EU Bridge (EU→EN<think>→EU, 87% in Big-5)")

    ax_sft.set_xlim(0, 222)
    ax_sft.set_yticks(y1)
    ax_sft.set_yticklabels(lbl1, fontsize=8.3)
    ax_sft.set_xlabel("Unique Clean SFT Tokens (Millions — Linear Scale)", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax_sft.set_title(
        "A. Curated EU Assistant SFT Pools (827.5M Total)\nEuroMultiSynth (328M) + Silo EU Bridge (499M) — Linear Scale (M)",
        fontsize=10.8, fontweight="bold", pad=10, color="#0f172a"
    )
    ax_sft.axvline(10.0, color="#15803d", linestyle=":", linewidth=1.1, alpha=0.75)

    for i, (t, b, e) in enumerate(zip(tot_m, br_m, eu_m)):
        if t >= 15.0:
            txt = f"{t:.1f}M"
        elif e == 0.0:
            txt = f"{t:.2f}M  (EuroMS scrubbed)"
        else:
            txt = f"{t:.1f}M  (Bridge {b:.2f}M)" if b < 1.0 else f"{t:.1f}M"
        ax_sft.text(t + 2.2, i, txt, va="center", fontsize=7.3, color="#334155", fontweight="bold" if t >= 25 or e == 0 else "normal")

    ax_sft.grid(axis="x", linestyle="-", alpha=0.22, color="#94a3b8")
    ax_sft.spines["top"].set_visible(False)
    ax_sft.spines["right"].set_visible(False)
    ax_sft.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)

    # --- Panel B: Native EU Prose — FinePDFs EU34 (LINEAR, Billions) ---
    fp_sorted = sorted(EU_DATA, key=lambda d: d[2])
    y2 = np.arange(len(fp_sorted))
    fp_b = np.array([d[2] / 1000.0 for d in fp_sorted])
    lbl2 = [f"{d[1]} ({d[0]})" for d in fp_sorted]

    colors_fp = ["#1d4ed8" if v >= 10.0 else "#3b82f6" if v >= 2.0 else "#0284c7" for v in fp_b]
    ax_fp.barh(y2, fp_b, height=0.72, color=colors_fp, label="FinePDFs EU34 (Est. Prelude-256k tokens, all 34 langs incl. et)")

    ax_fp.set_xlim(0, 222)
    ax_fp.set_yticks(y2)
    ax_fp.set_yticklabels(lbl2, fontsize=8.3)
    ax_fp.set_xlabel("Unique Native Prose Tokens (Billions — Linear Scale)", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax_fp.set_title(
        "B. FinePDFs EU34 Native Prose (~880B+ Total, ~1,000× Larger)\nLinear Scale (Billions) + Linear Zoom of 11 Smallest Languages",
        fontsize=10.8, fontweight="bold", pad=10, color="#0f172a"
    )

    for i, v in enumerate(fp_b):
        txt = f"{v:.1f}B" if v >= 10.0 else (f"{v:.2f}B" if v >= 1.0 else f"{v*1000:.0f}M")
        ax_fp.text(v + 2.2, i, txt, va="center", fontsize=7.3, color="#1e3a8a", fontweight="bold" if v >= 35 or v < 1.0 else "normal")

    ax_fp.grid(axis="x", linestyle="-", alpha=0.22, color="#94a3b8")
    ax_fp.spines["top"].set_visible(False)
    ax_fp.spines["right"].set_visible(False)

    # Linear zoom inset for the 11 smallest languages (0 - 5.8B) in lower-right whitespace
    ax_in = ax_fp.inset_axes([0.36, 0.05, 0.61, 0.42])
    tail = fp_sorted[:11]  # Irish (0.26B) .. Bosnian (4.78B)
    yt = np.arange(len(tail))
    vt = [d[2] / 1000.0 for d in tail]
    ax_in.barh(yt, vt, height=0.68, color="#0284c7")
    ax_in.set_xlim(0, 5.95)
    ax_in.set_yticks(yt)
    ax_in.set_yticklabels([f"{d[1]} ({d[0]})" for d in tail], fontsize=7.5)
    ax_in.set_xlabel("Billions (Linear Zoom)", fontsize=7.8, fontweight="bold", color="#0f172a")
    ax_in.set_title("Zoom: 11 Smallest FinePDFs Languages (0–5B Linear)", fontsize=8.3, fontweight="bold", color="#0f172a", pad=4)
    ax_in.axvline(0.103, color="#15803d", linestyle="--", linewidth=1.2)
    ax_in.text(0.16, 0.55, "Max 47B-FP7 draw\n(103M/lang = 0.40× Irish)", fontsize=7.1, color="#15803d", fontweight="bold",
               bbox=dict(boxstyle="square,pad=0.22", facecolor="#f0fdf4", edgecolor="#86efac"))
    for i, v in enumerate(vt):
        txt = f"{v*1000:.0f}M" if v < 1.0 else f"{v:.2f}B"
        ax_in.text(v + 0.09, i, txt, va="center", fontsize=7.1, color="#0369a1", fontweight="bold" if v < 1.0 else "normal")
    ax_in.set_facecolor("#f8fafc")
    ax_in.grid(axis="x", linestyle="-", alpha=0.25, color="#94a3b8")
    ax_in.spines["top"].set_visible(False)
    ax_in.spines["right"].set_visible(False)

    fig.suptitle("Clean Non-English European Token Capacity (All 34 Release Languages) — Split Linear Scales", fontsize=13.5, fontweight="bold", y=0.985, color="#0f172a")

    tmp = OUT_DIRS[0] / "clean-sft-eu-corpus-coverage.png"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(tmp, dpi=200, facecolor="white", edgecolor="none", bbox_inches="tight")
    plt.close(fig)

    # Flatten to strict opaque RGB
    im = Image.open(tmp)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        if im.mode == "RGBA":
            bg.paste(im, mask=im.split()[3])
        else:
            bg = im.convert("RGB")
        bg.save(tmp, format="PNG")
    for d in OUT_DIRS[1:]:
        d.mkdir(parents=True, exist_ok=True)
        (d / "clean-sft-eu-corpus-coverage.png").write_bytes(tmp.read_bytes())
    print(f"[wrote RGB] clean-sft-eu-corpus-coverage.png -> {len(OUT_DIRS)} locations")


if __name__ == "__main__":
    main()
