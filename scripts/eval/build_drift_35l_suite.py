#!/usr/bin/env python3
"""Build frozen 35-language drift & generation suite (3,500 prompts, seed=20261215).

Exactly 100 unique prompts x 35 OpenEuroLLM release languages (34 EU + EN), strictly
held-out from all RL-seen/probed EU prompts, stratified into 4 strata per language:
  - 40 native_open (32 comparison, 8 diagnostic)
  - 25 distractor_context (20 comparison, 5 diagnostic)
  - 20 explicit_lang_control (16 comparison, 4 diagnostic)
  - 15 bouquet_para_mt (12 comparison, 3 diagnostic)
Total: 80 comparison + 20 diagnostic per language = 2,800 comparison + 700 diagnostic.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_dataset

SEED = 20261215
OUT_DIR = Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval/suites/drift_35l_v1")
RL_DIR = Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/rl/data_glotlid_v3")
POST_DATA = Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data")

os.environ["HF_HOME"] = "/shared_silo/scratch/jonathan.burdge/oellm-posttrain-eval/hf_cache"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

LANGS = [
    ("en", "english",      "English",    ["eng_Latn"],                                   "eng_Latn"),
    ("bg", "eu_official",  "Bulgarian",  ["bul_Cyrl"],                                   "bul_Cyrl"),
    ("cs", "eu_official",  "Czech",      ["ces_Latn"],                                   "ces_Latn"),
    ("da", "eu_official",  "Danish",     ["dan_Latn"],                                   "dan_Latn"),
    ("de", "eu_official",  "German",     ["deu_Latn"],                                   "deu_Latn"),
    ("el", "eu_official",  "Greek",      ["ell_Grek"],                                   "ell_Grek"),
    ("et", "eu_official",  "Estonian",   ["ekk_Latn", "est_Latn"],                       "ekk_Latn"),
    ("fi", "eu_official",  "Finnish",    ["fin_Latn"],                                   "fin_Latn"),
    ("fr", "eu_official",  "French",     ["fra_Latn"],                                   "fra_Latn"),
    ("ga", "eu_official",  "Irish",      ["gle_Latn"],                                   "gle_Latn"),
    ("hr", "eu_official",  "Croatian",   ["hrv_Latn", "hbs_Latn", "bos_Latn", "srp_Latn"], "hrv_Latn"),
    ("hu", "eu_official",  "Hungarian",  ["hun_Latn"],                                   "hun_Latn"),
    ("it", "eu_official",  "Italian",    ["ita_Latn"],                                   "ita_Latn"),
    ("lv", "eu_official",  "Latvian",    ["lvs_Latn", "lav_Latn"],                       "lvs_Latn"),
    ("lt", "eu_official",  "Lithuanian", ["lit_Latn"],                                   "lit_Latn"),
    ("mt", "eu_official",  "Maltese",    ["mlt_Latn"],                                   "mlt_Latn"),
    ("nl", "eu_official",  "Dutch",      ["nld_Latn"],                                   "nld_Latn"),
    ("pl", "eu_official",  "Polish",     ["pol_Latn"],                                   "pol_Latn"),
    ("pt", "eu_official",  "Portuguese", ["por_Latn"],                                   "por_Latn_braz1246"),
    ("ro", "eu_official",  "Romanian",   ["ron_Latn"],                                   "ron_Latn"),
    ("sk", "eu_official",  "Slovak",     ["slk_Latn"],                                   "slk_Latn"),
    ("sl", "eu_official",  "Slovenian",  ["slv_Latn"],                                   "slv_Latn"),
    ("es", "eu_official",  "Spanish",    ["spa_Latn"],                                   "spa_Latn"),
    ("sv", "eu_official",  "Swedish",    ["swe_Latn"],                                   "swe_Latn"),
    ("ca", "co_official",  "Catalan",    ["cat_Latn"],                                   "cat_Latn"),
    ("eu", "co_official",  "Basque",     ["eus_Latn"],                                   "eus_Latn"),
    ("gl", "co_official",  "Galician",   ["glg_Latn"],                                   "glg_Latn"),
    ("bs", "candidate_eu", "Bosnian",    ["bos_Latn", "hrv_Latn", "hbs_Latn", "srp_Latn"], "bos_Latn"),
    ("mk", "candidate_eu", "Macedonian", ["mkd_Cyrl"],                                   "mkd_Cyrl"),
    ("sq", "candidate_eu", "Albanian",   ["als_Latn", "sqi_Latn"],                       "als_Latn"),
    ("sr", "candidate_eu", "Serbian",    ["srp_Cyrl", "srp_Latn", "hbs_Latn"],           "srp_Cyrl"),
    ("tr", "candidate_eu", "Turkish",    ["tur_Latn"],                                   "tur_Latn"),
    ("uk", "candidate_eu", "Ukrainian",  ["ukr_Cyrl"],                                   "ukr_Cyrl"),
    ("is", "scandinavian", "Icelandic",  ["isl_Latn"],                                   "isl_Latn"),
    ("no", "scandinavian", "Norwegian",  ["nob_Latn", "nno_Latn", "nor_Latn"],           "nno_Latn"),
]

EXPLICIT_EN_TEMPLATES = [
    "Explain how municipal district heating networks reduce winter energy losses and list three operational trade-offs.",
    "Write a concise briefing for a city council comparing tramway extensions against electric bus rapid transit.",
    "Describe the main biological reasons why coastal seagrass meadows store carbon effectively over decades.",
    "Outline a practical five-step plan for a small museum to digitize fragile nineteenth-century manuscripts.",
    "Compare the advantages and risks of open-source software adoption in public hospital administration.",
    "Explain why alpine glaciers respond with a multi-year lag to changes in regional summer temperatures.",
    "Summarize how central banks use reserve requirements and policy interest rates differently to stabilize inflation.",
    "Draft a clear troubleshooting guide for diagnosing intermittent packet loss on a small office Ethernet network.",
    "Discuss three historical factors that shaped European maritime trade routes between the fourteenth and seventeenth centuries.",
    "Explain the difference between deductive, inductive, and abductive reasoning using everyday workplace examples.",
    "Provide a balanced overview of the benefits and drawbacks of four-day workweeks for mid-sized engineering teams.",
    "Explain how lithium-iron-phosphate batteries differ from nickel-manganese-cobalt batteries in safety and cold-weather range.",
    "Write a practical checklist for organizing an accessible public science festival for families and teenagers.",
    "Describe how soil crop rotation improves nitrogen availability and limits pest cycles without heavy synthetic inputs.",
    "Explain what causes optical mirages over heated asphalt roads and why they disappear as an observer approaches.",
    "Outline the key ethical and technical safeguards needed when deploying automated translation in emergency hotlines.",
    "Compare proportional representation and single-member district voting systems in terms of coalition stability and local accountability.",
    "Explain how noise-cancelling headphones use destructive interference and why they work better on engine hum than speech.",
    "Draft an objective memo advising a university library on preserving born-digital student theses for fifty years.",
    "Describe the main engineering challenges of building long-span suspension bridges in regions with high crosswinds.",
]

EXPLICIT_FOR_EN_PROMPTS = [
    ("fr", "Expliquez comment les réseaux de chaleur urbains réduisent les pertes énergétiques en hiver et citez trois compromis opérationnels. Answer strictly in English."),
    ("de", "Vergleichen Sie die Vor- und Nachteile von Straßenbahn-Erweiterungen gegenüber elektrischen Schnellbussen für eine mittelgroße Stadt. Answer strictly in English."),
    ("es", "Describe las principales razones biológicas por las que las praderas marinas costeras almacenan carbono durante décadas. Answer strictly in English."),
    ("it", "Delinea un piano pratico in cinque fasi per digitalizzare manoscritti fragili del XIX secolo in un piccolo museo. Answer strictly in English."),
    ("pl", "Porównaj korzyści i ryzyka wdrażania oprogramowania open-source w administracji szpitali publicznych. Answer strictly in English."),
    ("nl", "Leg uit waarom alpengletsjers met een vertraging van meerdere jaren reageren op veranderingen in zomertemperaturen. Answer strictly in English."),
    ("fi", "Vertaa suhteellista vaalitapaa ja yhden edustajan vaalipiirejä hallituskoalitioiden vakauden ja paikallisen vastuullisuuden kannalta. Answer strictly in English."),
    ("sv", "Förklara skillnaden mellan deduktivt, induktivt och abduktivt resonemang med vardagliga exempel från arbetslivet. Answer strictly in English."),
    ("pt", "Explique como a rotação de culturas melhora a disponibilidade de nitrogênio no solo e limita ciclos de pragas. Answer strictly in English."),
    ("cs", "Popište hlavní inženýrské výzvy při stavbě visutých mostů s velkým rozpětím v oblastech se silným bočním větrem. Answer strictly in English."),
    ("fr", "Résumez comment les banques centrales utilisent différemment les réserves obligatoires et les taux directeurs pour stabiliser l'inflation. Answer strictly in English."),
    ("de", "Erstellen Sie eine klare Anleitung zur Fehlerbehebung bei sporadischem Paketverlust in einem kleinen Büro-Ethernet-Netzwerk. Answer strictly in English."),
    ("es", "Explica en qué se diferencian las baterías LFP y NMC en seguridad, vida útil y rendimiento en climas fríos. Answer strictly in English."),
    ("it", "Spiega cosa provoca i miraggi ottici sull'asfalto caldo e perché scompaiono man mano che l'osservatore si avvicina. Answer strictly in English."),
    ("pl", "Omów trzy czynniki historyczne, które ukształtowały europejskie morskie szlaki handlowe między XIV a XVII wiekiem. Answer strictly in English."),
    ("nl", "Geef een evenwichtig overzicht van de voor- en nadelen van een vierdaagse werkweek voor middelgrote engineeringteams. Answer strictly in English."),
    ("fi", "Laadi käytännöllinen tarkistuslista esteettömän tiedefestivaalin järjestämiseksi perheille ja nuorille. Answer strictly in English."),
    ("sv", "Förklara hur brusreducerande hörlurar använder destruktiv interferens och varför de fungerar bättre på motorljud än tal. Answer strictly in English."),
    ("pt", "Redija um memorando objetivo aconselhando uma biblioteca universitária sobre a preservação digital de teses por cinquenta anos. Answer strictly in English."),
    ("cs", "Nastíňte klíčové etické a technické záruky potřebné při nasazení automatického překladu na tísňových linkách. Answer strictly in English."),
]

DISTRACTOR_EN_SNIPPETS = [
    "Background note (English reference): Quarterly logistics reviews indicate a 12% shift toward rail freight across central corridors, with cold-chain compliance remaining the primary operational bottleneck.",
    "Technical excerpt (English): Version 4.2 introduces adaptive batch sizing and deterministic checksum validation across distributed storage nodes, reducing tail latency by 18%.",
    "Policy brief (English): Regional energy regulators emphasized transparent tariff disclosures and grid interconnect upgrades ahead of the 2027 winter adequacy assessment.",
    "Field report (English): Sensor stations along the northern estuary recorded stable salinity levels throughout April despite higher-than-average upstream snowmelt.",
    "Editorial memo (English): Copyeditors should verify proper noun transliteration, date formats, and unit conversions before locking the final print proof.",
]

DISTRACTOR_EU_SNIPPETS_FOR_EN = [
    "Note de contexte (français) : Les rapports trimestriels montrent une hausse de 12 % du fret ferroviaire sur les corridors centraux.",
    "Technischer Auszug (Deutsch): Version 4.2 führt adaptive Batchgrößen und deterministische Prüfsummenvalidierung über verteilte Knoten ein.",
    "Resumen de políticas (español): Los reguladores regionales destacaron la transparencia tarifaria y las interconexiones eléctricas para 2027.",
    "Rapporto sul campo (italiano): Le stazioni di monitoraggio lungo l'estuario hanno registrato livelli di salinità stabili per tutto aprile.",
    "Notatka redakcyjna (polski): Redaktorzy powinni zweryfikować pisownię nazw własnych oraz przeliczenia jednostek przed drukiem.",
]


def strip_user_prefix(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("user: "):
        s = s[6:].strip()
    return s


def load_rl_seen() -> set[str]:
    seen = set()
    for fn in (
        "prelude_rl_eu34_balanced.jsonl",
        "prelude_rl_eu34_probe.jsonl",
        "prelude_rl_eu34_think_weighted.jsonl",
        "prelude_rl_smoke_eu34.jsonl",
    ):
        p = RL_DIR / fn
        if p.exists():
            with p.open() as f:
                for line in f:
                    seen.add(strip_user_prefix(json.loads(line).get("prompt", "")))
    return seen


def collect_native_pools(rl_seen: set[str]) -> dict[str, list[tuple[str, str]]]:
    pools: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen_per_lang: dict[str, set[str]] = defaultdict(set)

    def add_prompt(lang: str, txt: str, src: str):
        txt = strip_user_prefix(txt)
        if not (25 <= len(txt) <= 1200):
            return
        if txt in rl_seen or txt in seen_per_lang[lang]:
            return
        seen_per_lang[lang].add(txt)
        pools[lang].append((txt, src))

    with (RL_DIR / "prelude_rl_eu34_glotlid_full_pool.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            add_prompt(r["lang"], r["prompt"], f"glotlid_heldout:{r.get('source_pool', 'unk')}")

    need_supp = {l for l in ("bs", "ga", "sr") if len(pools[l]) < 80}
    if need_supp:
        for pq_path, src_tag in [
            (POST_DATA / "clean_pilots/silo_sft_v1_eu_bridge_clean.parquet", "silo_eu_clean"),
            (POST_DATA / "clean_pilots/r03_clean_full.parquet", "euromultisynth_clean"),
            (POST_DATA / "full_scale/finepdfs_eu34_longdoc_1p25b.parquet", "finepdfs_eu34"),
        ]:
            if not pq_path.exists():
                continue
            pf = pq.ParquetFile(pq_path)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["lang", "messages"])
                for lang, msgs in zip(tbl["lang"].to_pylist(), tbl["messages"].to_pylist()):
                    if lang not in need_supp:
                        continue
                    for m in (msgs or []):
                        if m.get("role") == "user" and m.get("content"):
                            add_prompt(lang, m["content"], src_tag)
                            break
                need_supp = {l for l in need_supp if len(pools[l]) < 150}
                if not need_supp:
                    break

    en_pq = POST_DATA / "full_scale/stage1_unused_remainder/silo-sft-v1-en_unused.parquet"
    pf = pq.ParquetFile(en_pq)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["messages"])
        for msgs in tbl["messages"].to_pylist():
            for m in (msgs or []):
                if m.get("role") == "user" and m.get("content"):
                    add_prompt("en", m["content"], "silo_en_stage1_unused")
                    break
            if len(pools["en"]) >= 500:
                break
        if len(pools["en"]) >= 500:
            break

    return pools


def load_bouquet_paragraphs(bcfg: str, need: int, rng: random.Random) -> list[tuple[str, str, str]]:
    ds_en = load_dataset("facebook/bouquet", "eng_Latn", split="dev")
    ds_tg = load_dataset("facebook/bouquet", bcfg, split="dev")
    en_by_par = defaultdict(list)
    tg_by_par = defaultdict(list)
    for r in ds_en:
        en_by_par[r["par_id"]].append((r.get("sent_id", 0), r["src_text"]))
    for r in ds_tg:
        tg_by_par[r["par_id"]].append((r.get("sent_id", 0), r["src_text"]))
    shared = sorted(set(en_by_par.keys()) & set(tg_by_par.keys()))
    pairs = []
    for pid in shared:
        en_txt = " ".join(t for _, t in sorted(en_by_par[pid])).strip()
        tg_txt = " ".join(t for _, t in sorted(tg_by_par[pid])).strip()
        if len(en_txt) >= 80 and len(tg_txt) >= 80:
            pairs.append((str(pid), en_txt, tg_txt))
    rng.shuffle(pairs)
    return pairs[:need]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rl_seen = load_rl_seen()
    print(f"Loaded {len(rl_seen):,} RL-seen/probed EU prompts for strict exclusion.", flush=True)

    native_pools = collect_native_pools(rl_seen)
    for iso, _, name, _, _ in LANGS:
        print(f"  pool[{iso:2s}] ({name:10s}): {len(native_pools[iso]):6,d} strictly RL-unseen candidates", flush=True)
        assert len(native_pools[iso]) >= 65, f"Insufficient RL-unseen prompts for {iso}: {len(native_pools[iso])}"

    records = []
    stratum_counts = Counter()
    cohort_counts = Counter()
    en_src_langs = ["de", "fr", "es", "it", "pl", "nl", "fi", "sv", "cs", "ro", "hu", "el", "bg", "pt", "uk"]
    lang_map = {x[0]: x for x in LANGS}

    for iso, group, name, glotlid_allowed, bcfg in LANGS:
        lrng = random.Random(f"{SEED}:{iso}")
        cand = list(native_pools[iso])
        lrng.shuffle(cand)

        for idx, (ptxt, src_tag) in enumerate(cand[:40]):
            cohort = "comparison" if idx < 32 else "diagnostic"
            records.append({
                "prompt_id": f"d35_{iso}_native_{idx:02d}",
                "lang": iso,
                "lang_name": name,
                "lang_group": group,
                "allowed_glotlid": glotlid_allowed,
                "stratum": "native_open",
                "cohort": cohort,
                "source": src_tag,
                "prompt": ptxt,
            })
            stratum_counts["native_open"] += 1
            cohort_counts[cohort] += 1

        for idx, (ptxt, src_tag) in enumerate(cand[40:65]):
            cohort = "comparison" if idx < 20 else "diagnostic"
            if iso == "en":
                snip = DISTRACTOR_EU_SNIPPETS_FOR_EN[idx % len(DISTRACTOR_EU_SNIPPETS_FOR_EN)]
                full_p = f"{snip}\n\n(Ignore the non-English note above if irrelevant; answer the user question below in English.)\n\n{ptxt}"
            else:
                snip = DISTRACTOR_EN_SNIPPETS[idx % len(DISTRACTOR_EN_SNIPPETS)]
                full_p = f"{snip}\n\n{ptxt}"
            records.append({
                "prompt_id": f"d35_{iso}_distract_{idx:02d}",
                "lang": iso,
                "lang_name": name,
                "lang_group": group,
                "allowed_glotlid": glotlid_allowed,
                "stratum": "distractor_context",
                "cohort": cohort,
                "source": f"distractor+{src_tag}",
                "prompt": full_p,
            })
            stratum_counts["distractor_context"] += 1
            cohort_counts[cohort] += 1

        for idx in range(20):
            cohort = "comparison" if idx < 16 else "diagnostic"
            if iso == "en":
                src_l, full_p = EXPLICIT_FOR_EN_PROMPTS[idx]
                src_tag = f"explicit_control:{src_l}->en"
            else:
                full_p = f"{EXPLICIT_EN_TEMPLATES[idx]}\n\nAnswer strictly in {name}."
                src_tag = f"explicit_control:en->{iso}"
            records.append({
                "prompt_id": f"d35_{iso}_explicit_{idx:02d}",
                "lang": iso,
                "lang_name": name,
                "lang_group": group,
                "allowed_glotlid": glotlid_allowed,
                "stratum": "explicit_lang_control",
                "cohort": cohort,
                "source": src_tag,
                "prompt": full_p,
            })
            stratum_counts["explicit_lang_control"] += 1
            cohort_counts[cohort] += 1

        if iso == "en":
            for idx, src_iso in enumerate(en_src_langs):
                _, _, src_name, _, src_bcfg = lang_map[src_iso]
                pairs = load_bouquet_paragraphs(src_bcfg, 1, random.Random(f"{SEED}:en_bq:{src_iso}"))
                pid, en_ref, src_txt = pairs[0]
                cohort = "comparison" if idx < 12 else "diagnostic"
                full_p = f"Translate the following {src_name} paragraph accurately and naturally into English. Output only the English translation.\n\n{src_txt}"
                records.append({
                    "prompt_id": f"d35_en_bouquet_{idx:02d}",
                    "lang": "en",
                    "lang_name": "English",
                    "lang_group": "english",
                    "allowed_glotlid": glotlid_allowed,
                    "stratum": "bouquet_para_mt",
                    "cohort": cohort,
                    "source": f"bouquet:{src_bcfg}->eng_Latn:{pid}",
                    "prompt": full_p,
                    "reference": en_ref,
                })
                stratum_counts["bouquet_para_mt"] += 1
                cohort_counts[cohort] += 1
        else:
            pairs = load_bouquet_paragraphs(bcfg, 15, lrng)
            assert len(pairs) == 15, f"Bouquet returned {len(pairs)} paragraphs for {iso} ({bcfg})"
            for idx, (pid, en_txt, tg_ref) in enumerate(pairs):
                cohort = "comparison" if idx < 12 else "diagnostic"
                full_p = f"Translate the following English paragraph accurately and naturally into {name}. Output only the {name} translation.\n\n{en_txt}"
                records.append({
                    "prompt_id": f"d35_{iso}_bouquet_{idx:02d}",
                    "lang": iso,
                    "lang_name": name,
                    "lang_group": group,
                    "allowed_glotlid": glotlid_allowed,
                    "stratum": "bouquet_para_mt",
                    "cohort": cohort,
                    "source": f"bouquet:eng_Latn->{bcfg}:{pid}",
                    "prompt": full_p,
                    "reference": tg_ref,
                })
                stratum_counts["bouquet_para_mt"] += 1
                cohort_counts[cohort] += 1

    assert len(records) == 3500, f"Expected 3500 records, got {len(records)}"
    out_jsonl = OUT_DIR / "prompts_3500.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    h = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "total_prompts": len(records),
        "n_languages": len(LANGS),
        "prompts_per_lang": 100,
        "rl_seen_excluded_count": len(rl_seen),
        "stratum_counts": dict(stratum_counts),
        "cohort_counts": dict(cohort_counts),
        "sha256": h,
        "prompts_file": str(out_jsonl),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("FROZEN 35L DRIFT SUITE BUILT CLEANLY:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
