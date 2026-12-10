#!/usr/bin/env python3
"""Render Section 6 Per-Language Per-Eval Breakouts for Prelude 9B Clean Ablations.

Reads compact per-language JSONs from `results/canary/per_lang/*.json` (Base 256k +
every completed pilot arm) and emits clean Markdown tables for:
  6.1 FLORES+ 35 Languages (bpb ↓)
  6.2 WMT24++ EU 15 Languages (chrF++ ↑: avg / en->xx / xx->en)
  6.3 OELLM-Hallucination 10 EU Languages (Known Recall ↑ / Fabrication ↓ / Lang Match ↑)
  6.4 SimpleQA Verified 9 Languages (Acc % ↑ / Abst % ↓)
  6.5 EUROPA 36 Languages (Acc % ↑)

Optionally updates the `<!-- PER_LANG_BREAKOUTS_START --> ... <!-- PER_LANG_BREAKOUTS_END -->`
block in any target Markdown reports in place.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PILOT_ORDER = [
    ("exp1a-r03-raw-500m", "Exp 1A (`r03-raw`)"),
    ("exp1b-r03-clean-500m", "Exp 1B (`r03-clean`)"),
    ("exp1c-propella-raw-500m", "Exp 1C (`Propella`)"),
    ("exp2a-silo-en-think-500m", "Exp 2A (`Silo-EN`)"),
    ("exp2b-dolci-think-en-500m", "Exp 2B (`Dolci-Thk`)"),
    ("exp2c-silo-en-norep24-500m", "Exp 2C (`Silo-raw`)"),
    ("exp2d-silo50-dolcimt50-500m", "Exp 2D (`Silo/MT`)"),
    ("exp3a-eu40-500m", "Exp 3A (`40% EU`)"),
    ("exp3b-finepdfs-500m", "Exp 3B (`+FinePDFs`)"),
    ("exp3c-silo-eu-bridge-500m", "Exp 3C (`+EU Bridge`)"),
    ("exp3d-smoltalk2-mtif-500m", "Exp 3D (`+MT-IF`)"),
    ("exp4a-lc-clean-500m", "Exp 4A (`LC clean`)"),
    ("exp4b-lc-ruler-500m", "Exp 4B (`LC +RULER`)"),
    ("exp4c-lc-echoes-500m", "Exp 4C (`LC +echo`)"),
    ("exp4d-lc-idk-500m", "Exp 4D (`LC +idk`)"),
]

START_MARK = "<!-- PER_LANG_BREAKOUTS_START -->"
END_MARK = "<!-- PER_LANG_BREAKOUTS_END -->"


def load_per_lang(per_lang_dir: Path) -> tuple[dict[str, Any], list[tuple[str, str, dict[str, Any]]]]:
    base_p = per_lang_dir / "prelude-base-256k.json"
    base = json.loads(base_p.read_text(encoding="utf-8")) if base_p.is_file() else {}
    order_map = {tag: (idx, lbl) for idx, (tag, lbl) in enumerate(PILOT_ORDER)}
    pilots: list[tuple[int, str, str, dict[str, Any]]] = []
    for p in sorted(per_lang_dir.glob("*.json")):
        if p.stem == "prelude-base-256k":
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        tag = data.get("run_tag") or p.stem
        idx, lbl = order_map.get(tag, (99, f"`{tag}`"))
        pilots.append((idx, tag, lbl, data))
    pilots.sort(key=lambda x: (x[0], x[1]))
    return base, [(t, l, d) for _, t, l, d in pilots]


def render_markdown(base: dict[str, Any], pilots: list[tuple[str, str, dict[str, Any]]]) -> str:
    if not pilots:
        return "_No completed pilot per-language results yet._\n"

    lines: list[str] = [
        "## 6. Per-Language, Per-Eval Breakouts (Auto-Updated)",
        "",
        f"*Completed pilot arms included: {', '.join(lbl for _, lbl, _ in pilots)}. Compact per-language JSONs archived under `results/canary/per_lang/`.*",
        "",
    ]

    # 6.1 FLORES+ 35L bpb
    b_fl = base.get("flores_35l") or {}
    all_fl_langs = sorted(set(b_fl.keys()) | {k for _, _, d in pilots for k in (d.get("flores_35l") or {})})
    if all_fl_langs:
        lines.append("### 6.1 `FLORES+` 35 Languages (`bpb ↓`, Delta vs. Base 256k)")
        lines.append("")
        hdr = "| Language | Base 256k | " + " | ".join(lbl for _, lbl, _ in pilots) + " |"
        sep = "|---|---:|" + "|".join("---:" for _ in pilots) + "|"
        lines.extend([hdr, sep])
        for lg in all_fl_langs:
            bv = b_fl.get(lg)
            b_str = f"`{bv:.3f}`" if isinstance(bv, (int, float)) else "—"
            cells = []
            for _, _, d in pilots:
                pv = (d.get("flores_35l") or {}).get(lg)
                if isinstance(pv, (int, float)) and isinstance(bv, (int, float)):
                    cells.append(f"`{pv:.3f}` ({pv - bv:+.3f})")
                elif isinstance(pv, (int, float)):
                    cells.append(f"`{pv:.3f}`")
                else:
                    cells.append("—")
            lines.append(f"| `{lg}` | {b_str} | " + " | ".join(cells) + " |")
        lines.append("")

    # 6.2 WMT24++ EU 15L
    b_wmt = base.get("wmt24pp_15l") or {}
    all_wmt_langs = sorted(set(b_wmt.keys()) | {k for _, _, d in pilots for k in (d.get("wmt24pp_15l") or {})})
    if all_wmt_langs:
        lines.append("### 6.2 `WMT24++` EU 15 Languages (`chrF++ ↑`: Avg [`en→xx` / `xx→en`])")
        lines.append("")
        hdr = "| Language | Base 256k | " + " | ".join(lbl for _, lbl, _ in pilots) + " |"
        sep = "|---|---:|" + "|".join("---:" for _ in pilots) + "|"
        lines.extend([hdr, sep])
        for lg in all_wmt_langs:
            br = b_wmt.get(lg) or {}
            b_str = f"`{br['avg']:.2f}` ({br.get('en2xx',0):.1f}/{br.get('xx2en',0):.1f})" if "avg" in br else "—"
            cells = []
            for _, _, d in pilots:
                pr = (d.get("wmt24pp_15l") or {}).get(lg) or {}
                if "avg" in pr:
                    dlt = f" ({pr['avg'] - br['avg']:+.2f})" if "avg" in br else ""
                    cells.append(f"`{pr['avg']:.2f}`{dlt} [{pr.get('en2xx',0):.1f}/{pr.get('xx2en',0):.1f}]")
                else:
                    cells.append("—")
            lines.append(f"| `{lg}` | {b_str} | " + " | ".join(cells) + " |")
        lines.append("")

    # 6.3 OELLM-Hallucination 10L
    all_h_langs = sorted({k for _, _, d in pilots for k in (d.get("hallucination_10l") or {})})
    if all_h_langs:
        lines.append("### 6.3 `OELLM-Hallucination` 10 EU Languages (`Known ↑ / Fab ↓ / Lang ↑`)")
        lines.append("")
        hdr = "| Language | " + " | ".join(lbl for _, lbl, _ in pilots) + " |"
        sep = "|---|" + "|".join("---:" for _ in pilots) + "|"
        lines.extend([hdr, sep])
        for lg in all_h_langs:
            cells = []
            for _, _, d in pilots:
                hr = (d.get("hallucination_10l") or {}).get(lg) or {}
                if hr:
                    cells.append(f"`{hr.get('known_acc',0):.1f}%` / `{hr.get('fabrication',0):.1f}%` / `{hr.get('language_ok',0):.1f}%`")
                else:
                    cells.append("—")
            lines.append(f"| `{lg}` | " + " | ".join(cells) + " |")
        lines.append("")

    # 6.4 SimpleQA Verified 9L
    b_sqa = base.get("simpleqa_9l") or {}
    all_s_langs = sorted(set(b_sqa.keys()) | {k for _, _, d in pilots for k in (d.get("simpleqa_9l") or {})})
    if all_s_langs:
        lines.append("### 6.4 `SimpleQA Verified` 9 Languages (`Acc % ↑ / Abst % ↓`)")
        lines.append("")
        hdr = "| Language | Base 256k | " + " | ".join(lbl for _, lbl, _ in pilots) + " |"
        sep = "|---|---:|" + "|".join("---:" for _ in pilots) + "|"
        lines.extend([hdr, sep])
        for lg in all_s_langs:
            br = b_sqa.get(lg) or {}
            b_str = f"`{br['acc']:.1f}%` / `{br.get('abst',0):.1f}%`" if "acc" in br else "—"
            cells = []
            for _, _, d in pilots:
                pr = (d.get("simpleqa_9l") or {}).get(lg) or {}
                if "acc" in pr:
                    cells.append(f"`{pr['acc']:.1f}%` / `{pr.get('abst',0):.1f}%`")
                else:
                    cells.append("—")
            lines.append(f"| `{lg}` | {b_str} | " + " | ".join(cells) + " |")
        lines.append("")

    # 6.5 EUROPA 36L
    all_e_langs = sorted({k for _, _, d in pilots for k in (d.get("europa_36l_def") or {})})
    if all_e_langs:
        lines.append("### 6.5 `EUROPA` 36 Languages (`/no_think` Acc % ↑)")
        lines.append("")
        hdr = "| Language | " + " | ".join(lbl for _, lbl, _ in pilots) + " |"
        sep = "|---|" + "|".join("---:" for _ in pilots) + "|"
        lines.extend([hdr, sep])
        for lg in all_e_langs:
            cells = []
            for _, _, d in pilots:
                ev = (d.get("europa_36l_def") or {}).get(lg)
                thk = (d.get("europa_36l_thk") or {}).get(lg)
                if isinstance(ev, (int, float)) and isinstance(thk, (int, float)):
                    cells.append(f"`{ev:.1f}%` / `{thk:.1f}%`")
                elif isinstance(ev, (int, float)):
                    cells.append(f"`{ev:.1f}%`")
                else:
                    cells.append("—")
            lines.append(f"| `{lg}` | " + " | ".join(cells) + " |")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def splice_into_doc(doc_path: Path, block_md: str) -> None:
    txt = doc_path.read_text(encoding="utf-8")
    wrapped = f"{START_MARK}\n{block_md}{END_MARK}"
    if START_MARK in txt and END_MARK in txt:
        pre = txt.split(START_MARK)[0]
        post = txt.split(END_MARK)[1]
        new_txt = pre + wrapped + post
    else:
        new_txt = txt.rstrip() + "\n\n---\n\n" + wrapped + "\n"
    doc_path.write_text(new_txt, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render per-language per-eval breakouts into ablation docs.")
    ap.add_argument(
        "--per-lang-dir",
        type=Path,
        default=Path("/Users/jonathanburdge/git/post-training-hub/results/canary/per_lang"),
    )
    ap.add_argument(
        "--update-doc",
        type=Path,
        nargs="*",
        default=[],
        help="Markdown docs to splice Section 6 into",
    )
    args = ap.parse_args()
    base, pilots = load_per_lang(args.per_lang_dir)
    md = render_markdown(base, pilots)
    for doc in args.update_doc:
        splice_into_doc(doc, md)
        print(f"Updated per-language breakouts in {doc}")
    if not args.update_doc:
        print(md)


if __name__ == "__main__":
    main()
