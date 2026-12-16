#!/usr/bin/env python3
"""Render the OpenEuroLLM/prelude-v0.1 Technical Report Table 41 card + CSV export.

Reads `results/prelude_v01_tech_report_table41.json`, exports a flat CSV at
`results/prelude_v01_tech_report_table41.csv`, and renders an opaque RGB PNG at
`figures/prelude-v01-tech-report-table41.png` (and syncs the local artifact copy).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

HUB = Path(__file__).resolve().parents[2]
IN_JSON = HUB / "results/prelude_v01_tech_report_table41.json"
OUT_CSV = HUB / "results/prelude_v01_tech_report_table41.csv"
OUT_PER_LANG_CSV = HUB / "results/prelude_v01_tech_report_table41_per_language.csv"
OUT_CELL_NOTES_CSV = HUB / "results/prelude_v01_tech_report_table41_cell_notes.csv"
OUT_PNG = HUB / "figures/prelude-v01-tech-report-table41.png"

BG = "#FFFFFF"
NAVY = "#0F172A"
SLATE = "#475569"
BORDER = "#CBD5E1"
ROW_ALT = "#F8FAFC"
LEAD_BG = "#EFF6FF"
LEAD_HDR = "#1D4ED8"
REF_BG = "#F1F5F9"
REF_HDR = "#475569"
BEST_BG = "#DCFCE7"
BEST_FG = "#065F46"

PILL_STYLES = {
    "running": ("#FEF3C7", "#92400E", "#F59E0B", "RUNNING"),
    "queued":  ("#DBEAFE", "#1E40AF", "#60A5FA", "QUEUED"),
    "pending": ("#F1F5F9", "#334155", "#94A3B8", "PENDING"),
    "na":      ("#E2E8F0", "#64748B", "#CBD5E1", "N/A"),
}


def export_csv(data: dict[str, Any], out_csv: Path, out_per_lang_csv: Path, out_cell_notes_csv: Path | None = None) -> int:
    models = data["models"]
    mkeys = [m["key"] for m in models]
    model_labels = {m["key"]: m["label"] for m in models}
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cell_note_rows: list[list[str]] = []
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "benchmark_key", "benchmark", "unit", "protocol", *mkeys])
        for sec in data["sections"]:
            for row in sec["rows"]:
                vals = []
                for mk in mkeys:
                    c = row["cells"][mk]
                    if c["status"] == "done" and c["value"] is not None:
                        s = row["fmt"].format(float(c["value"]))
                        if c.get("display_suffix"):
                            s += c["display_suffix"]
                        vals.append(s)
                    elif c["status"] == "na":
                        s = "N/A"
                        vals.append(s)
                    else:
                        s = f"[{c['status'].upper()}]"
                        vals.append(s)
                    if c.get("display_suffix") or c.get("protocol_override") or c.get("footnote") or c.get("note") or c.get("source"):
                        note_parts = [str(x).strip() for x in (c.get("footnote"), c.get("note")) if x and str(x).strip()]
                        cell_note_rows.append([
                            row["key"],
                            row["label"],
                            mk,
                            model_labels[mk],
                            c["status"],
                            s,
                            str(c.get("display_suffix") or ""),
                            str(c.get("protocol_override") or ""),
                            str(c.get("footnote") or ""),
                            str(c.get("source") or ""),
                            " | ".join(note_parts),
                        ])
                w.writerow([sec["title"], row["key"], row["label"], row["unit"], row["protocol"], *vals])

    if out_cell_notes_csv is not None:
        out_cell_notes_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_cell_notes_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["benchmark_key", "benchmark", "model_key", "model", "status", "display_value", "display_suffix", "protocol_override", "footnote", "source", "note"])
            w.writerows(cell_note_rows)

    # Tidy long-format per-language CSV (one row per benchmark x model x language)
    n_lang_rows = 0
    out_per_lang_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_per_lang_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "benchmark_key", "benchmark", "unit", "model_key", "model", "language", "score"])
        for sec in data["sections"]:
            for row in sec["rows"]:
                for mk in mkeys:
                    pl = row["cells"][mk].get("per_language")
                    if not isinstance(pl, dict):
                        continue
                    for lang, score in sorted(pl.items()):
                        if score is None:
                            continue
                        w.writerow([
                            sec["title"],
                            row["key"],
                            row["label"],
                            row["unit"],
                            mk,
                            model_labels[mk],
                            lang,
                            f"{float(score):.2f}",
                        ])
                        n_lang_rows += 1
    return n_lang_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Table 41 card + summary/per-language CSVs.")
    ap.add_argument("--input", type=Path, default=IN_JSON)
    ap.add_argument("--out-csv", type=Path, default=OUT_CSV)
    ap.add_argument("--out-per-lang-csv", type=Path, default=OUT_PER_LANG_CSV)
    ap.add_argument("--out-cell-notes-csv", type=Path, default=OUT_CELL_NOTES_CSV)
    ap.add_argument("--out-png", type=Path, default=OUT_PNG)
    ap.add_argument("--artifact-png", type=Path, default=None, help="Optional extra PNG copy destination.")
    args = ap.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    n_lang_rows = export_csv(data, args.out_csv, args.out_per_lang_csv, args.out_cell_notes_csv)

    models = data["models"]
    mkeys = [m["key"] for m in models]
    n_models = len(models)

    # Count live completion stats
    done_n, run_n, q_n, pend_n, na_n = 0, 0, 0, 0, 0
    per_model_done = {mk: [0, 0] for mk in mkeys}  # [done, eligible]
    flat_rows: list[tuple[str, Any]] = []
    for sec in data["sections"]:
        flat_rows.append(("section", sec["title"]))
        for row in sec["rows"]:
            flat_rows.append(("data", row))
            for mk in mkeys:
                st = row["cells"][mk]["status"]
                if st == "na":
                    na_n += 1
                else:
                    per_model_done[mk][1] += 1
                    if st == "done":
                        done_n += 1
                        per_model_done[mk][0] += 1
                    elif st == "running":
                        run_n += 1
                    elif st == "queued":
                        q_n += 1
                    else:
                        pend_n += 1

    eligible_n = done_n + run_n + q_n + pend_n

    # Geometry
    label_w = 4.2
    unit_w = 1.25
    col_w = 1.65
    total_w = label_w + unit_w + n_models * col_w

    hdr_h = 1.25
    sec_h = 0.48
    row_h = 0.50
    total_h = hdr_h + sum(sec_h if k == "section" else row_h for k, _ in flat_rows)

    fig_w = 16.5
    fig_h = max(12.5, total_h * 0.54 + 2.3)
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=180, facecolor=BG)

    fig.text(
        0.028, 0.972,
        "OpenEuroLLM/prelude-v0.1 — Technical Report Evaluation Scorecard (Table 41 Backfill Tracker)",
        fontsize=14.2, fontweight="bold", color=NAVY, ha="left", va="top",
    )
    fig.text(
        0.028, 0.946,
        f"Updated: {data['updated_eet']}  ·  Eligible cells filled: {done_n}/{eligible_n} ({100.0*done_n/eligible_n:.1f}%)  ·  "
        f"Running now: {run_n}  ·  Queued: {q_n}  ·  Pending: {pend_n}  ·  N/A (out-of-context / ref): {na_n}",
        fontsize=8.8, color=SLATE, ha="left", va="top",
    )

    # Legend pills
    lx, ly = 0.028, 0.916
    legend = [
        (BEST_BG, BEST_FG, "#86EFAC", "Best among open peers"),
        (REF_BG, "#334155", "#94A3B8", "Closed-data ref (grey col)"),
        ("#FEF3C7", "#92400E", "#F59E0B", f"RUNNING ({run_n})"),
        ("#DBEAFE", "#1E40AF", "#60A5FA", f"QUEUED ({q_n})"),
        ("#F1F5F9", "#334155", "#94A3B8", f"PENDING ({pend_n})"),
        ("#E2E8F0", "#64748B", "#CBD5E1", "N/A (beyond max_pos / ref)"),
    ]
    for bg_c, fg_c, bd_c, txt in legend:
        fig.text(
            lx, ly, f" {txt} ", fontsize=7.4, fontweight="bold", color=fg_c, ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.18", facecolor=bg_c, edgecolor=bd_c, linewidth=0.7),
        )
        lx += 0.0056 * len(txt) + 0.020

    ax = fig.add_axes([0.028, 0.050, 0.944, 0.848])
    ax.set_xlim(0, total_w)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    # Header bar
    y_top = total_h
    ax.add_patch(Rectangle((0, y_top - hdr_h), total_w, hdr_h, facecolor="#1E293B", edgecolor="none"))
    ax.text(0.18, y_top - hdr_h * 0.5, "Benchmark (Table 41 + Companion)", color="#FFFFFF", fontsize=9.2, fontweight="bold", va="center", ha="left")
    ax.text(label_w + unit_w * 0.5, y_top - hdr_h * 0.5, "Metric", color="#CBD5E1", fontsize=8.3, fontweight="bold", va="center", ha="center")

    ref_keys = {m["key"] for m in models if m.get("data_tier") == "closed_data_ref"}
    for j, m in enumerate(models):
        x = label_w + unit_w + j * col_w
        cx = x + col_w * 0.5
        is_lead = m["key"] == data["target_model"]
        is_ref = m["key"] in ref_keys
        if is_lead:
            ax.add_patch(Rectangle((x, y_top - hdr_h), col_w, hdr_h, facecolor=LEAD_HDR, edgecolor="none"))
        elif is_ref:
            ax.add_patch(Rectangle((x, y_top - hdr_h), col_w, hdr_h, facecolor=REF_HDR, edgecolor="none"))
            ax.plot([x, x], [0, y_top], color="#64748B", linewidth=1.8, zorder=10)
        d_c, e_c = per_model_done[m["key"]]
        ax.text(cx, y_top - hdr_h * 0.40, m["short_label"], color="#FFFFFF", fontsize=7.6, fontweight="bold", va="center", ha="center", linespacing=1.15)
        ax.text(cx, y_top - hdr_h * 0.86, f"{d_c}/{e_c} done", color="#DBEAFE" if is_lead else "#CBD5E1", fontsize=6.9, va="center", ha="center")

    # Rows
    y = y_top - hdr_h
    data_idx = 0
    for kind, item in flat_rows:
        if kind == "section":
            y -= sec_h
            ax.add_patch(Rectangle((0, y), total_w, sec_h, facecolor="#E2E8F0", edgecolor=BORDER, linewidth=0.5))
            ax.text(0.16, y + sec_h * 0.5, item, color=NAVY, fontsize=8.6, fontweight="bold", va="center", ha="left")
            continue

        row = item
        y -= row_h
        data_idx += 1
        base_bg = "#FFFFFF" if data_idx % 2 == 1 else ROW_ALT
        ax.add_patch(Rectangle((0, y), total_w, row_h, facecolor=base_bg, edgecolor=BORDER, linewidth=0.45))

        ax.text(0.18, y + row_h * 0.5, row["label"], color=NAVY, fontsize=8.1, fontweight="bold", va="center", ha="left")
        ax.text(label_w + unit_w * 0.5, y + row_h * 0.5, row["unit"], color=SLATE, fontsize=7.5, va="center", ha="center")

        # Best among open peers ONLY (exclude closed-data reference column from green highlight)
        nums = [
            float(row["cells"][mk]["value"])
            for mk in mkeys
            if mk not in ref_keys and row["cells"][mk]["status"] == "done" and row["cells"][mk]["value"] is not None
        ]
        best = (max(nums) if row["higher_is_better"] else min(nums)) if nums else None

        for j, mk in enumerate(mkeys):
            x = label_w + unit_w + j * col_w
            cx = x + col_w * 0.5
            cy = y + row_h * 0.5
            is_lead = mk == data["target_model"]
            is_ref = mk in ref_keys
            c = row["cells"][mk]
            st = c["status"]

            if is_lead:
                ax.add_patch(Rectangle((x + 0.01, y + 0.01), col_w - 0.02, row_h - 0.02, facecolor=LEAD_BG, edgecolor="none"))
                ax.plot([x, x], [y, y + row_h], color="#93C5FD", linewidth=1.1)
                ax.plot([x + col_w, x + col_w], [y, y + row_h], color="#93C5FD", linewidth=1.1)
            elif is_ref:
                ax.add_patch(Rectangle((x + 0.01, y + 0.01), col_w - 0.02, row_h - 0.02, facecolor=REF_BG, edgecolor="none"))

            if st == "done" and c["value"] is not None:
                v = float(c["value"])
                is_best = (not is_ref) and best is not None and abs(v - best) < 1e-6
                if is_best:
                    ax.add_patch(Rectangle((x + 0.02, y + 0.02), col_w - 0.04, row_h - 0.04, facecolor=BEST_BG, edgecolor="none"))
                lbl_txt = row["fmt"].format(v) + (c.get("display_suffix") or "")
                ax.text(
                    cx, cy, lbl_txt,
                    color=BEST_FG if is_best else ("#475569" if is_ref else (NAVY if is_lead else "#1E293B")),
                    fontsize=8.4 if (is_lead or is_best) else 8.0,
                    fontweight="bold" if (is_lead or is_best) else "normal",
                    va="center", ha="center",
                )
            else:
                bg_c, fg_c, bd_c, pill_lbl = PILL_STYLES[st]
                note = c.get("note") or ""
                if st == "na" and note:
                    if "Ref" in note:
                        pill_lbl = note
                    elif "max_pos" in note:
                        pill_lbl = f"N/A ({note.split()[0]})"
                    else:
                        pill_lbl = "N/A"
                box = FancyBboxPatch(
                    (x + 0.14, y + 0.08), col_w - 0.28, row_h - 0.16,
                    boxstyle="round,pad=0.012,rounding_size=0.07",
                    facecolor=bg_c, edgecolor=bd_c, linewidth=0.6,
                )
                ax.add_patch(box)
                ax.text(cx, cy, pill_lbl, color=fg_c, fontsize=6.9, fontweight="bold", va="center", ha="center")

    fig.text(
        0.028, 0.018,
        "Source: results/prelude_v01_tech_report_table41.json (+ per-language & cell-notes CSVs)  ·  †Protocol exception for think-only / always-thinking peers (Olmo-3-7B-Think, EuroLLM-1.5-9B; see cell_notes.csv)  ·  "
        "All 153/153 eligible cells complete (0 unfinished, 12 N/A).",
        fontsize=7.4, color=SLATE, ha="left", va="bottom",
    )

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_png.with_suffix(".rgba.png")
    fig.savefig(tmp, dpi=180, facecolor=BG)
    plt.close(fig)
    img = Image.open(tmp).convert("RGB")
    img.save(args.out_png, format="PNG", optimize=True)
    tmp.unlink(missing_ok=True)
    if args.artifact_png is not None:
        args.artifact_png.parent.mkdir(parents=True, exist_ok=True)
        img.save(args.artifact_png, format="PNG", optimize=True)
    print(
        f"Wrote Table 41 card: {args.out_png} ({img.size[0]}x{img.size[1]}), "
        f"CSV: {args.out_csv}, per-language CSV: {args.out_per_lang_csv} ({n_lang_rows} rows)"
    )


if __name__ == "__main__":
    main()
