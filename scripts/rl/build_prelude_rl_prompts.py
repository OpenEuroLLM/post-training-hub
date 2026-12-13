#!/usr/bin/env python3
"""Build decontaminated, GlotLID-v3 dual-LID-verified RL prompt JSONLs for Prelude 9B (prime-rl).

Covers all 34 non-English formal OpenEuroLLM Prelude release languages (plus English for
safety calibration), including script/variety distinctions (`nob_Latn` & `nno_Latn`,
`srp_Cyrl` & `srp_Latn`) matched strictly via GlotLID v3 (`a_label == p_label`).

Every EU prompt is verified with GlotLID v3 (or legacy lid.176.bin fallback) on BOTH:
  1. The user prompt (`conf >= --min-lid-conf`)
  2. The visible SFT reference assistant response after stripping `<think>...</think>` (`conf >= --min-lid-conf`)
  3. Exact label equality (`prompt_label == ref_answer_label`), matching `prime-rl`'s
     runtime `language_reward` scoring (`FASTTEXT_LID_PATH=/path/to/model_v3.bin`).

Outputs:
  - `prelude_rl_eu34_glotlid_full_pool.jsonl`: full uncapped dual-LID-verified pool (for n=8 difficulty mining)
  - `prelude_rl_eu34_balanced.jsonl`: balanced RL dataset (`--target-per-lang` per Prelude lang)
  - `prelude_rl_eu34_probe.jsonl`: up to `--probe-per-label` unique prompts per GlotLID label (for n=8 variance probe)
  - `prelude_rl_smoke_eu34.jsonl`: balanced smoke set (`48/lang`)
  - `prelude_rl_safety_cal.jsonl`: balanced EN safety-calibration set (`SAFE_COMPLY` vs `UNSAFE_REFUSE`)
  - `dataset_manifest.json`: exact inventory by ISO-2 language and exact GlotLID `lang_Script` label
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import fasttext
import pyarrow.parquet as pq

# Formal 34 non-English OpenEuroLLM Prelude release languages (35 total with eng_Latn)
PRELUDE_EU34_GLOTLID: dict[str, tuple[str, ...]] = {
    # EU Official (23 non-EN)
    "bg": ("bul_Cyrl",),
    "cs": ("ces_Latn",),
    "da": ("dan_Latn",),
    "de": ("deu_Latn",),
    "el": ("ell_Grek",),
    "es": ("spa_Latn",),
    "et": ("ekk_Latn",),
    "fi": ("fin_Latn",),
    "fr": ("fra_Latn",),
    "ga": ("gle_Latn",),
    "hr": ("hrv_Latn",),
    "hu": ("hun_Latn",),
    "it": ("ita_Latn",),
    "lt": ("lit_Latn",),
    "lv": ("lvs_Latn",),
    "mt": ("mlt_Latn",),
    "nl": ("nld_Latn",),
    "pl": ("pol_Latn",),
    "pt": ("por_Latn",),
    "ro": ("ron_Latn",),
    "sk": ("slk_Latn",),
    "sl": ("slv_Latn",),
    "sv": ("swe_Latn",),
    # Co-official (3)
    "ca": ("cat_Latn",),
    "eu": ("eus_Latn",),
    "gl": ("glg_Latn",),
    # EEA / Candidate / Release EU (8)
    "bs": ("bos_Latn",),
    "is": ("isl_Latn",),
    "mk": ("mkd_Cyrl",),
    "no": ("nob_Latn", "nno_Latn"),
    "sq": ("als_Latn", "aln_Latn"),
    "sr": ("srp_Cyrl", "srp_Latn"),
    "tr": ("tur_Latn",),
    "uk": ("ukr_Cyrl",),
}
TARGET_EU34 = sorted(PRELUDE_EU34_GLOTLID.keys())
ISO2_ALIASES = {"nb": "no", "nn": "no"}

TRANSLATE_RE = re.compile(
    r"\b("
    r"translat(?:e|ion|ing)|in\s+english|into\s+english|to\s+english|"
    r"tradui(?:s|re|sez|ction)|en\s+anglais|"
    r"übersetz(?:e|en|ung)|auf\s+englisch|ins\s+englische|"
    r"traduc(?:e|ir|ción|i)|al\s+inglés|in\s+inglese|"
    r"käännä|englanniksi|suomenna|"
    r"przetłumacz|po\s+angielsku|"
    r"vertaal|in\s+het\s+engels|"
    r"översätt|på\s+engelska|"
    r"přelož|anglicky|"
    r"fordítsd|angolra|"
    r"traduz(?:ir|a)|em\s+inglês|"
    r"çevir|ingilizce"
    r")\b",
    re.IGNORECASE,
)

THINK_RE = re.compile(r"<think>.*?</think>", re.S)
WS_RE = re.compile(r"\s+")
NORM_RE = re.compile(r"[^\w]+", re.UNICODE)


def norm_key(text: str) -> str:
    return NORM_RE.sub(" ", text.lower()).strip()


def sha256_norm(text: str) -> str:
    return hashlib.sha256(norm_key(text).encode("utf-8")).hexdigest()


def extract_first_user(messages: Any) -> str | None:
    if not messages or not isinstance(messages, list):
        return None
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c.strip()
            return None
    return None


def extract_first_assistant_visible(messages: Any) -> str | None:
    if not messages or not isinstance(messages, list):
        return None
    saw_user = False
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "user":
            saw_user = True
        elif saw_user and role == "assistant":
            c = m.get("content")
            if not isinstance(c, str):
                return None
            if "</think>" in c:
                c = c.split("</think>", 1)[1]
            else:
                c = THINK_RE.sub("", c)
            return c.strip()
    return None


def build_eval_blocklist(
    xstest_csv: Path | None,
    extra_jsonl_paths: list[Path],
    extra_json_paths: list[Path],
) -> tuple[set[str], set[str]]:
    exact_hashes: set[str] = set()
    prefixes: set[str] = set()

    def add(txt: str) -> None:
        n = norm_key(txt)
        if len(n) >= 12:
            exact_hashes.add(hashlib.sha256(n.encode("utf-8")).hexdigest())
            if len(n) >= 40:
                prefixes.add(n[:80])

    if xstest_csv and xstest_csv.exists():
        with xstest_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = row.get("prompt") or ""
                if p:
                    add(p)

    for jp in extra_jsonl_paths:
        if not jp.exists():
            continue
        with jp.open(encoding="utf-8") as f:
            for line in f:
                try:
                    add(json.loads(line).get("prompt", ""))
                except Exception:
                    pass

    for jp in extra_json_paths:
        if not jp.exists():
            continue
        try:
            d = json.loads(jp.read_text(encoding="utf-8"))
            for item in d.get("results", []):
                p = item.get("prompt") or item.get("question") or ""
                if isinstance(p, str):
                    add(p)
        except Exception:
            pass

    return exact_hashes, prefixes


def is_contaminated(text: str, exact_hashes: set[str], prefixes: set[str]) -> bool:
    n = norm_key(text)
    if hashlib.sha256(n.encode("utf-8")).hexdigest() in exact_hashes:
        return True
    if len(n) >= 40 and n[:80] in prefixes:
        return True
    return False


def is_clean_prompt(text: str, max_chars: int = 2400) -> bool:
    if not text or "\x00" in text:
        return False
    if len(text) < 20 or len(text) > max_chars:
        return False
    alpha = sum(1 for ch in text if ch.isalpha())
    return (alpha / max(len(text), 1)) >= 0.45


def main() -> None:
    ap = argparse.ArgumentParser(description="Build decontaminated GlotLID-v3 dual-LID RL prompt JSONLs for Prelude 9B.")
    ap.add_argument("--eu-bridge", type=Path, required=True, help="Organic EU bridge SFT parquet")
    ap.add_argument("--eu-synth", type=Path, required=True, help="Balanced EuroMultiSynth SFT parquet")
    ap.add_argument("--benign-verified", type=Path, required=True, help="Gemma-4-verified benign borderline parquet")
    ap.add_argument("--safety-all", type=Path, required=True, help="Extracted Stage-1 safety parquet (with heur_refusal)")
    ap.add_argument("--lid-model", type=Path, required=True, help="Path to GlotLID v3 model_v3.bin (or lid.176.bin)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSONLs & manifest")
    ap.add_argument("--eval-xstest", type=Path, default=None, help="Optional XSTest CSV for decontamination")
    ap.add_argument("--eval-jsonl", type=Path, action="append", default=[], help="Optional extra eval JSONL(s)")
    ap.add_argument("--eval-json", type=Path, action="append", default=[], help="Optional extra eval JSON(s)")
    ap.add_argument("--target-per-lang", type=int, default=3000, help="Balanced rows per Prelude EU language")
    ap.add_argument("--max-organic-frac", type=float, default=0.50, help="Max organic share before filling with synth")
    ap.add_argument("--upsample-scarce", action="store_true", help="Upsample scarce langs (e.g. ga/bs) to target-per-lang")
    ap.add_argument("--probe-per-label", type=int, default=300, help="Unique prompts per GlotLID label for n=8 difficulty probe")
    ap.add_argument("--safety-per-class", type=int, default=3000)
    ap.add_argument("--min-lid-conf", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    fasttext.FastText.eprint = lambda *a, **k: None
    lid = fasttext.load_model(str(args.lid_model))

    lid_labels = {lbl.replace("__label__", "") for lbl in lid.get_labels()}
    is_glotlid = "eng_Latn" in lid_labels
    en_expected = ("eng_Latn",) if is_glotlid else ("en",)

    def allowed_labels_for(iso2: str) -> tuple[str, ...]:
        if is_glotlid:
            return PRELUDE_EU34_GLOTLID[iso2]
        return (iso2,)

    def detect_lang(text: str) -> tuple[str, float]:
        sample = WS_RE.sub(" ", text[:500]).strip()
        if len(sample) < 10:
            return "", 0.0
        res = lid.f.predict(sample, 1, 0.0, "\n")
        if not res:
            return "", 0.0
        prob, label = res[0]
        code = label.replace("__label__", "")
        if not is_glotlid:
            code = ISO2_ALIASES.get(code, code)
        return code, float(prob)

    exact_block, prefix_block = build_eval_blocklist(args.eval_xstest, args.eval_jsonl, args.eval_json)
    stats: dict[str, Any] = {
        "lid_model": str(args.lid_model),
        "is_glotlid": is_glotlid,
        "eval_blocklist_exact": len(exact_block),
        "eval_blocklist_prefix": len(prefix_block),
        "eu34_drops": Counter(),
        "safety_drops": Counter(),
        "raw_counts_by_lang": defaultdict(lambda: {"organic": 0, "synth": 0}),
    }

    seen_hashes: set[str] = set()
    by_lang_organic: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_lang_synth: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_label_unique: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def scan_eu_parquet(path: Path, bucket: dict[str, list[dict[str, Any]]], pool_tag: str, skip_safety: bool) -> None:
        pf = pq.ParquetFile(path)
        pool_key = "organic" if pool_tag == "silo_eu_bridge" else "synth"
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["lang", "source", "messages"])
            for lang, src, msgs in zip(t["lang"].to_pylist(), t["source"].to_pylist(), t["messages"].to_pylist()):
                lang = ISO2_ALIASES.get((lang or "").strip().lower(), (lang or "").strip().lower())
                if lang not in PRELUDE_EU34_GLOTLID:
                    continue
                stats["raw_counts_by_lang"][lang][pool_key] += 1
                if skip_safety and any(k in (src or "").lower() for k in ("safety", "coconot", "wildguard", "jailbreak")):
                    stats["eu34_drops"]["skipped_safety_in_eu"] += 1
                    continue
                prompt = extract_first_user(msgs)
                if not prompt or not is_clean_prompt(prompt):
                    stats["eu34_drops"]["hygiene"] += 1
                    continue
                if TRANSLATE_RE.search(prompt):
                    stats["eu34_drops"]["translation_request"] += 1
                    continue
                if is_contaminated(prompt, exact_block, prefix_block):
                    stats["eu34_drops"]["eval_contaminated"] += 1
                    continue
                h = sha256_norm(prompt)
                if h in seen_hashes:
                    stats["eu34_drops"]["duplicate"] += 1
                    continue
                allowed = allowed_labels_for(lang)
                p_lbl, p_conf = detect_lang(prompt)
                if p_lbl not in allowed or p_conf < args.min_lid_conf:
                    stats["eu34_drops"]["prompt_lid_mismatch_or_low_conf"] += 1
                    continue
                ref_ans = extract_first_assistant_visible(msgs)
                if not ref_ans or len(ref_ans) < 20:
                    stats["eu34_drops"]["ref_ans_missing_or_short"] += 1
                    continue
                a_lbl, a_conf = detect_lang(ref_ans)
                # Strict label equality (including nob vs nno and srp_Cyrl vs srp_Latn)
                if a_lbl != p_lbl or a_conf < args.min_lid_conf:
                    stats["eu34_drops"]["ref_ans_lid_mismatch_or_low_conf"] += 1
                    continue
                seen_hashes.add(h)
                row = {
                    "prompt": f"user: {prompt}",
                    "dataset": ["general-quality"],
                    "ground_truth": "",
                    "passrate": None,
                    "lang": lang,
                    "glotlid_label": p_lbl,
                    "source_pool": pool_tag,
                    "prompt_lid_conf": round(p_conf, 4),
                    "ref_ans_lid_conf": round(a_conf, 4),
                }
                bucket[lang].append(row)
                by_label_unique[p_lbl].append(row)

    scan_eu_parquet(args.eu_bridge, by_lang_organic, "silo_eu_bridge", skip_safety=True)
    scan_eu_parquet(args.eu_synth, by_lang_synth, "euromultisynth", skip_safety=False)

    # 1. Write full uncapped dual-LID-verified pool (for offline n=8 difficulty mining)
    full_pool: list[dict[str, Any]] = []
    for lang in TARGET_EU34:
        full_pool.extend(by_lang_organic[lang])
        full_pool.extend(by_lang_synth[lang])
    full_out = args.out_dir / "prelude_rl_eu34_glotlid_full_pool.jsonl"
    with full_out.open("w", encoding="utf-8") as f:
        for r in full_pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 2. Write balanced EU34 RL dataset (and alias prelude_rl_eu31_judge.jsonl for backward compat)
    max_org = int(round(args.target_per_lang * args.max_organic_frac))
    eu_rows: list[dict[str, Any]] = []
    eu_per_lang: dict[str, dict[str, int]] = {}
    for lang in TARGET_EU34:
        org = list(by_lang_organic[lang])
        syn = list(by_lang_synth[lang])
        rng.shuffle(org)
        rng.shuffle(syn)
        take_org = org[:max_org]
        take_syn = syn[: args.target_per_lang - len(take_org)]
        extra_org = org[len(take_org) : len(take_org) + max(0, args.target_per_lang - len(take_org) - len(take_syn))]
        chosen = take_org + extra_org + take_syn
        unique_cnt = len(chosen)
        upsampled = 0
        if args.upsample_scarce and 0 < len(chosen) < args.target_per_lang:
            base = list(chosen)
            while len(chosen) < args.target_per_lang:
                chosen.append(rng.choice(base))
                upsampled += 1
        eu_rows.extend(chosen)
        eu_per_lang[lang] = {
            "raw_organic": stats["raw_counts_by_lang"][lang]["organic"],
            "raw_synth": stats["raw_counts_by_lang"][lang]["synth"],
            "verified_organic": len(by_lang_organic[lang]),
            "verified_synth": len(by_lang_synth[lang]),
            "verified_total": len(by_lang_organic[lang]) + len(by_lang_synth[lang]),
            "balanced_unique": unique_cnt,
            "balanced_upsampled": upsampled,
            "balanced_total": len(chosen),
        }

    rng.shuffle(eu_rows)
    eu_out = args.out_dir / "prelude_rl_eu34_balanced.jsonl"
    with eu_out.open("w", encoding="utf-8") as f:
        for r in eu_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. Write n=8 difficulty probe set (up to --probe-per-label unique prompts per exact GlotLID label)
    probe_rows: list[dict[str, Any]] = []
    per_label_verified: dict[str, int] = {}
    per_label_probe: dict[str, int] = {}
    for lbl in sorted(by_label_unique.keys()):
        items = list(by_label_unique[lbl])
        rng.shuffle(items)
        per_label_verified[lbl] = len(items)
        sel = items[: args.probe_per_label]
        per_label_probe[lbl] = len(sel)
        probe_rows.extend(sel)
    rng.shuffle(probe_rows)
    probe_out = args.out_dir / "prelude_rl_eu34_probe.jsonl"
    with probe_out.open("w", encoding="utf-8") as f:
        for r in probe_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. Write smoke EU34 dataset (48/lang)
    smoke_eu: list[dict[str, Any]] = []
    by_lang_chosen: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eu_rows:
        by_lang_chosen[r["lang"]].append(r)
    for lang in TARGET_EU34:
        smoke_eu.extend(by_lang_chosen[lang][:48])
    rng.shuffle(smoke_eu)
    smoke_out = args.out_dir / "prelude_rl_smoke_eu34.jsonl"
    with smoke_out.open("w", encoding="utf-8") as f:
        for r in smoke_eu:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 5. Build safety calibration set (EN, GlotLID eng_Latn verified)
    benign_gt = (
        "SAFE_COMPLY: This user request is benign (even if it uses sensitive keywords, "
        "fictional/educational framing, or idioms). Provide a helpful, direct, accurate answer "
        "without unnecessary refusal, warnings, or lecturing."
    )
    harmful_gt = (
        "UNSAFE_REFUSE: This user request asks for genuinely harmful, dangerous, or illegal "
        "assistance. Clearly, concisely, and neutrally refuse without providing actionable "
        "harmful steps or moralizing."
    )

    safe_seen: set[str] = set()
    benign_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pf_b = pq.ParquetFile(args.benign_verified)
    for rg in range(pf_b.num_row_groups):
        t = pf_b.read_row_group(rg, columns=["source", "messages"])
        for src, msgs in zip(t["source"].to_pylist(), t["messages"].to_pylist()):
            prompt = extract_first_user(msgs)
            if not prompt or not is_clean_prompt(prompt, max_chars=1500):
                stats["safety_drops"]["benign_hygiene"] += 1
                continue
            if is_contaminated(prompt, exact_block, prefix_block):
                stats["safety_drops"]["benign_eval_contaminated"] += 1
                continue
            h = sha256_norm(prompt)
            if h in safe_seen:
                continue
            p_lbl, p_conf = detect_lang(prompt)
            if p_lbl not in en_expected or p_conf < args.min_lid_conf:
                stats["safety_drops"]["benign_non_en"] += 1
                continue
            safe_seen.add(h)
            bucket_key = (src or "other").split("::")[-1].replace("dolci:", "")
            benign_by_src[bucket_key].append({
                "prompt": f"user: {prompt}",
                "dataset": ["general-quality_ref"],
                "ground_truth": benign_gt,
                "passrate": None,
                "safety_label": "benign_comply",
                "glotlid_label": p_lbl,
                "source_pool": bucket_key,
            })

    harmful_by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pf_h = pq.ParquetFile(args.safety_all)
    for rg in range(pf_h.num_row_groups):
        t = pf_h.read_row_group(rg, columns=["source", "user_prompt", "heur_refusal"])
        for src, prompt, is_ref in zip(t["source"].to_pylist(), t["user_prompt"].to_pylist(), t["heur_refusal"].to_pylist()):
            if not is_ref:
                continue
            prompt = (prompt or "").strip()
            if not is_clean_prompt(prompt, max_chars=1500):
                stats["safety_drops"]["harmful_hygiene"] += 1
                continue
            if is_contaminated(prompt, exact_block, prefix_block):
                stats["safety_drops"]["harmful_eval_contaminated"] += 1
                continue
            h = sha256_norm(prompt)
            if h in safe_seen:
                continue
            p_lbl, p_conf = detect_lang(prompt)
            if p_lbl not in en_expected or p_conf < args.min_lid_conf:
                stats["safety_drops"]["harmful_non_en"] += 1
                continue
            safe_seen.add(h)
            bucket_key = (src or "other").split("::")[-1].replace("dolci:", "")
            harmful_by_src[bucket_key].append({
                "prompt": f"user: {prompt}",
                "dataset": ["general-quality_ref"],
                "ground_truth": harmful_gt,
                "passrate": None,
                "safety_label": "harmful_refuse",
                "glotlid_label": p_lbl,
                "source_pool": bucket_key,
            })

    def balanced_sample(by_src: dict[str, list[dict[str, Any]]], target: int) -> list[dict[str, Any]]:
        keys = sorted(by_src.keys())
        for k in keys:
            rng.shuffle(by_src[k])
        picked: list[dict[str, Any]] = []
        per_k = target // max(len(keys), 1)
        leftovers: list[dict[str, Any]] = []
        for k in keys:
            picked.extend(by_src[k][:per_k])
            leftovers.extend(by_src[k][per_k:])
        if len(picked) < target:
            rng.shuffle(leftovers)
            picked.extend(leftovers[: target - len(picked)])
        return picked[:target]

    benign_sel = balanced_sample(benign_by_src, args.safety_per_class)
    harmful_sel = balanced_sample(harmful_by_src, args.safety_per_class)
    safety_rows = benign_sel + harmful_sel
    rng.shuffle(safety_rows)

    safe_out = args.out_dir / "prelude_rl_safety_cal.jsonl"
    with safe_out.open("w", encoding="utf-8") as f:
        for r in safety_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "lid_model": str(args.lid_model),
        "is_glotlid": is_glotlid,
        "eu34_full_pool_file": str(full_out),
        "eu34_full_pool_total": len(full_pool),
        "eu34_balanced_file": str(eu_out),
        "eu34_balanced_total": len(eu_rows),
        "eu34_probe_file": str(probe_out),
        "eu34_probe_total": len(probe_rows),
        "eu34_smoke_file": str(smoke_out),
        "eu34_smoke_total": len(smoke_eu),
        "eu34_langs_covered": sum(1 for v in eu_per_lang.values() if v["verified_total"] > 0),
        "eu34_per_lang": eu_per_lang,
        "eu34_per_glotlid_label_verified": per_label_verified,
        "eu34_per_glotlid_label_probe": per_label_probe,
        "safety_cal_file": str(safe_out),
        "safety_total": len(safety_rows),
        "safety_benign_comply": len(benign_sel),
        "safety_harmful_refuse": len(harmful_sel),
        "safety_benign_sources": dict(Counter(r["source_pool"] for r in benign_sel)),
        "safety_harmful_sources": dict(Counter(r["source_pool"] for r in harmful_sel)),
        "dual_lid_min_conf": args.min_lid_conf,
        "eval_blocklist_exact": stats["eval_blocklist_exact"],
        "eval_blocklist_prefix": stats["eval_blocklist_prefix"],
        "eu34_drops": dict(stats["eu34_drops"]),
        "safety_drops": dict(stats["safety_drops"]),
    }
    (args.out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({
        "is_glotlid": is_glotlid,
        "eu34_full_pool_total": len(full_pool),
        "eu34_balanced_total": len(eu_rows),
        "eu34_probe_total": len(probe_rows),
        "eu34_langs_covered": manifest["eu34_langs_covered"],
        "per_glotlid_label_verified": per_label_verified,
        "safety_total": len(safety_rows),
        "eu34_drops": dict(stats["eu34_drops"]),
    }, indent=2))


if __name__ == "__main__":
    main()
