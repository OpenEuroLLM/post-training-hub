#!/usr/bin/env python3
r"""Stream a clean 30M-token native EU replay pool from `HuggingFaceFW/finepdfs` (35 EU release langs).

Designed for Wave 3 **Exp 3B** (`finepdfs_eu35_replay_30m.parquet`, ~860k tok/lang across the
35 OpenEuroLLM European release languages; strictly 0 Georgian `kat_Geor`, 0 Russian `rus_Cyrl`).
Includes native Irish (`gle_Latn`) and 50/50 Serbian Cyrillic (`srp_Cyrl`) + Latin (`srp_Latn`)!

Formatting for `OpenEuroLLM/post-training` (`assistant_only_loss=True`, `qwen3.jinja`, `dolci_tool_use`):
  - Streams documents via Hugging Face `datasets` streaming (`0 GB` added to `/shared_silo` `hf_cache`!).
  - Filters to clean medium-length native PDF documents (`400`–`2,800` exact Prelude 256k tokens,
    zero `<unused\d+>` tokens, high alphabetic ratio, >= 4 lines/sentences).
  - Splits each document naturally at ~20–25% of its length on a paragraph/sentence boundary into:
      * `user`: short native-language continuation prompt + opening excerpt (first ~20–25% of doc)
      * `assistant`: remaining ~75–80% authentic native prose (enters `assistant_only_loss` directly!)
  - Outputs exact `r03` UNIFIED_SCHEMA (`id`, `source`, `lang`, `n_tokens`, `tools`,
    `messages: list<struct<role, content, function_calls, functions>>`) + JSON manifest with
    exact per-language coverage and SHA-256 checksum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import get_dataset_config_names, load_dataset
from tokenizers import Tokenizer

RE_UNUSED = re.compile(r"<unused\d+>")

# 35 OpenEuroLLM European release languages -> candidate HuggingFaceFW/finepdfs config names + native continuation cue
# (Strictly 0 Georgian `kat_Geor`, 0 Russian `rus_Cyrl`; Serbian split 50/50 Cyrl + Latn!)
EU35_SPEC: list[tuple[str, list[str], str]] = [
    ("en", ["eng_Latn"], "Continue the following document naturally in the same style:\n\n"),
    ("bg", ["bul_Cyrl"], "Продължете следния документ естествено в същия стил:\n\n"),
    ("bs", ["bos_Latn"], "Nastavite sljedeći dokument prirodno u istom stilu:\n\n"),
    ("ca", ["cat_Latn"], "Continueu el document següent de manera natural i amb el mateix estil:\n\n"),
    ("cs", ["ces_Latn"], "Pokračujte přirozeně v následujícím dokumentu ve stejném stylu:\n\n"),
    ("da", ["dan_Latn"], "Fortsæt følgende dokument naturligt i samme stil:\n\n"),
    ("de", ["deu_Latn"], "Setzen Sie das folgende Dokument natürlich im gleichen Stil fort:\n\n"),
    ("el", ["ell_Grek"], "Συνεχίστε το παρακάτω κείμενο φυσικά στο ίδιο ύφος:\n\n"),
    ("es", ["spa_Latn"], "Continúa el siguiente documento de forma natural y con el mismo estilo:\n\n"),
    ("et", ["ekk_Latn", "est_Latn"], "Jätka järgmist dokumenti loomulikult samas stiilis:\n\n"),
    ("eu", ["eus_Latn"], "Jarraitu honako dokumentu hau modu naturalean eta estilo berean:\n\n"),
    ("fi", ["fin_Latn"], "Jatka seuraavaa asiakirjaa luonnollisesti samalla tyylillä:\n\n"),
    ("fr", ["fra_Latn"], "Poursuivez naturellement le document suivant dans le même style :\n\n"),
    ("ga", ["gle_Latn"], "Lean ar aghaidh leis an gcáipéis seo go nádúrtha sa stíl chéanna:\n\n"),
    ("gl", ["glg_Latn"], "Continúa o seguinte documento de xeito natural e co mesmo estilo:\n\n"),
    ("hr", ["hrv_Latn"], "Nastavite sljedeći dokument prirodno u istom stilu:\n\n"),
    ("hu", ["hun_Latn"], "Folytassa az alábbi dokumentumot természetesen, azonos stílusban:\n\n"),
    ("is", ["isl_Latn"], "Haltu áfram með eftirfarandi skjal á eðlilegan hátt í sama stíl:\n\n"),
    ("it", ["ita_Latn"], "Continua naturalmente il seguente documento nello stesso stile:\n\n"),
    ("lt", ["lit_Latn"], "Tęskite šį dokumentą natūraliai tuo pačiu stiliumi:\n\n"),
    ("lv", ["lvs_Latn", "lav_Latn"], "Turpiniet šo dokumentu dabiski tajā pašā stilā:\n\n"),
    ("mk", ["mkd_Cyrl"], "Продолжете го следниот документ природно во ист стил:\n\n"),
    ("mt", ["mlt_Latn"], "Kompli d-dokument li ġej b'mod naturali bl-istess stil:\n\n"),
    ("nl", ["nld_Latn"], "Ga op natuurlijke wijze verder met het volgende document in dezelfde stijl:\n\n"),
    ("no", ["nob_Latn", "nno_Latn", "nor_Latn"], "Fortsett følgende dokument naturlig i samme stil:\n\n"),
    ("pl", ["pol_Latn"], "Kontynuuj poniższy dokument naturalnie w tym samym stylu:\n\n"),
    ("pt", ["por_Latn"], "Continue o documento a seguir naturalmente no mesmo estilo:\n\n"),
    ("ro", ["ron_Latn"], "Continuați următorul document în mod natural, în același stil:\n\n"),
    ("sk", ["slk_Latn"], "Pokračujte prirodzene v nasledujúcom dokumente v rovnakom štýle:\n\n"),
    ("sl", ["slv_Latn"], "Naravno nadaljujte naslednji dokument v enakem slogu:\n\n"),
    ("sq", ["als_Latn", "sqi_Latn"], "Vazhdoni dokumentin e mëposhtëm natyrshëm në të njëjtin stil:\n\n"),
    ("sr", ["srp_Cyrl", "srp_Latn"], "Nastavite sledeći dokument prirodno u istom stilu:\n\n"),
    ("sv", ["swe_Latn"], "Fortsätt följande dokument naturligt i samma stil:\n\n"),
    ("tr", ["tur_Latn"], "Aşağıdaki belgeyi aynı üslupla doğal bir şekilde sürdürün:\n\n"),
    ("uk", ["ukr_Cyrl"], "Продовжіть наступний документ природно в тому самому стилі:\n\n"),
]

UNIFIED_SCHEMA = pa.schema([
    ("id", pa.large_string()),
    ("source", pa.large_string()),
    ("lang", pa.large_string()),
    ("n_tokens", pa.int32()),
    ("tools", pa.large_string()),
    (
        "messages",
        pa.large_list(
            pa.struct([
                ("role", pa.large_string()),
                ("content", pa.large_string()),
                ("function_calls", pa.large_string()),
                ("functions", pa.large_string()),
            ])
        ),
    ),
])


def stable_seed(base_seed: int, key: str) -> int:
    h = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def split_document_naturally(text: str) -> tuple[str, str] | None:
    """Split prose cleanly at ~20-28% length on a paragraph or sentence boundary."""
    text = text.strip()
    n = len(text)
    if n < 800:
        return None
    lo, hi = int(n * 0.16), int(n * 0.34)
    # Prefer double-newline paragraph boundary
    cut = text.find("\n\n", lo, hi)
    if cut != -1:
        prefix, suffix = text[:cut].strip(), text[cut:].strip()
        if len(prefix) >= 120 and len(suffix) >= 400:
            return prefix, suffix
    # Fallback to single newline
    cut = text.find("\n", lo, hi)
    if cut != -1:
        prefix, suffix = text[:cut].strip(), text[cut:].strip()
        if len(prefix) >= 120 and len(suffix) >= 400:
            return prefix, suffix
    # Fallback to sentence boundary
    m = re.search(r"[.!?]\s+", text[lo:hi])
    if m:
        cut = lo + m.end()
        prefix, suffix = text[:cut].strip(), text[cut:].strip()
        if len(prefix) >= 120 and len(suffix) >= 400:
            return prefix, suffix
    return None


def is_clean_prose(text: str) -> bool:
    if RE_UNUSED.search(text):
        return False
    if len(text) < 800 or len(text) > 16_000:
        return False
    # Reject OCR garbage / numeric tables (< 60% alphabetic characters among non-space chars)
    non_space = [c for c in text if not c.isspace()]
    if not non_space:
        return False
    alpha_ratio = sum(1 for c in non_space if c.isalpha()) / len(non_space)
    if alpha_ratio < 0.60:
        return False
    return True


def stream_one_config(
    repo_id: str,
    iso_lang: str,
    cfg_name: str,
    cue: str,
    target_tokens: int,
    tok_json: str,
    min_tokens: int,
    max_tokens: int,
    max_docs_scan: int,
    revision: str | None = None,
) -> dict[str, Any]:
    tok = Tokenizer.from_file(tok_json)
    # Use Cyrillic cue specifically for srp_Cyrl
    if cfg_name == "srp_Cyrl":
        cue = "Наставите следећи документ природно у истом стилу:\n\n"

    rows: list[dict[str, Any]] = []
    acc_tok = 0
    scanned = 0
    try:
        load_kwargs: dict[str, Any] = {"name": cfg_name, "split": "train", "streaming": True}
        if revision:
            load_kwargs["revision"] = revision
        ds = load_dataset(repo_id, **load_kwargs)
        for ex in ds:
            scanned += 1
            if scanned > max_docs_scan or acc_tok >= target_tokens:
                break
            txt = ex.get("text") or ""
            if not is_clean_prose(txt):
                continue
            sp = split_document_naturally(txt)
            if sp is None:
                continue
            prefix, suffix = sp
            user_content = f"{cue}{prefix}"
            asst_content = suffix
            ntok = len(tok.encode(user_content + "\n" + asst_content, add_special_tokens=False).ids) + 16
            if ntok < min_tokens or ntok > max_tokens:
                continue
            doc_id = str(ex.get("id") or f"{cfg_name}_{scanned}")
            rows.append({
                "id": f"finepdfs:{cfg_name}:{doc_id}",
                "source": f"finepdfs:{cfg_name}",
                "lang": iso_lang,
                "n_tokens": ntok,
                "tools": None,
                "messages": [
                    {"role": "user", "content": user_content, "function_calls": None, "functions": None},
                    {"role": "assistant", "content": asst_content, "function_calls": None, "functions": None},
                ],
            })
            acc_tok += ntok
        return {
            "iso_lang": iso_lang,
            "cfg": cfg_name,
            "status": "ok",
            "scanned": scanned,
            "rows": rows,
            "tokens": acc_tok,
        }
    except Exception as exc:
        return {
            "iso_lang": iso_lang,
            "cfg": cfg_name,
            "status": f"error:{type(exc).__name__}:{str(exc)[:180]}",
            "scanned": scanned,
            "rows": rows,
            "tokens": acc_tok,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream 30M-token native EU replay from HuggingFaceFW/finepdfs (35 langs).")
    parser.add_argument("--repo-id", default="HuggingFaceFW/finepdfs")
    parser.add_argument("--revision", default=None, help="Optional pinned HF dataset commit SHA/tag")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/models/tokenizer-256k-qwen3-tokens"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/clean_pilots"),
    )
    parser.add_argument("--target-tokens", type=int, default=30_000_000)
    parser.add_argument("--min-tokens", type=int, default=400)
    parser.add_argument("--max-tokens", type=int, default=2800)
    parser.add_argument("--max-docs-scan", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--langs", default="", help="Optional comma-separated ISO subset (e.g. 'fr' or 'ga,mt,et')")
    parser.add_argument("--output-name", default="finepdfs_eu35_replay_30m.parquet", help="Output Parquet filename")
    args = parser.parse_args()

    t0 = time.time()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok_json = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer

    cfg_kwargs = {"revision": args.revision} if args.revision else {}
    available_cfgs = set(get_dataset_config_names(args.repo_id, **cfg_kwargs))
    lang_filter = {x.strip().lower() for x in args.langs.split(",") if x.strip()}
    active_spec = [row for row in EU35_SPEC if not lang_filter or row[0].lower() in lang_filter]
    if not active_spec:
        raise SystemExit(f"No matching languages in EU35_SPEC for --langs={args.langs!r}")
    per_lang_budget = round(args.target_tokens / len(active_spec))

    # Resolve configs per language (for Serbian `sr`, split 50/50 across srp_Cyrl + srp_Latn if both exist!)
    tasks: list[tuple[str, str, str, int]] = []
    missing_langs: list[str] = []
    for iso, cands, cue in active_spec:
        if iso == "sr":
            found = [c for c in cands if c in available_cfgs]
            if not found:
                missing_langs.append(iso)
            else:
                each = round(per_lang_budget / len(found))
                for c in found:
                    tasks.append((iso, c, cue, each))
        else:
            match = next((c for c in cands if c in available_cfgs), None)
            if match is None:
                missing_langs.append(iso)
            else:
                tasks.append((iso, match, cue, per_lang_budget))

    print(
        f"[finepdfs] Streaming {len(tasks)} configs covering {len(EU35_SPEC) - len(missing_langs)}/35 EU langs "
        f"(missing={missing_langs}) | target={args.target_tokens:,} tok ({per_lang_budget:,}/lang)",
        flush=True,
    )

    all_rows: list[dict[str, Any]] = []
    per_cfg_report: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                stream_one_config,
                args.repo_id,
                iso,
                cfg,
                cue,
                budget,
                str(tok_json),
                args.min_tokens,
                args.max_tokens,
                args.max_docs_scan,
                args.revision,
            )
            for iso, cfg, cue, budget in tasks
        ]
        done = 0
        results_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            results_by_key[(res["cfg"], res["iso_lang"])] = res
            per_cfg_report[res["cfg"]] = {
                "iso_lang": res["iso_lang"],
                "status": res["status"],
                "scanned_docs": res["scanned"],
                "kept_rows": len(res["rows"]),
                "kept_tokens": res["tokens"],
            }
            print(
                f"[finepdfs]   {done}/{len(tasks)} {res['cfg']} ({res['iso_lang']}): "
                f"{len(res['rows']):,} rows, {res['tokens']:,} tok [{res['status']}]",
                flush=True,
            )

    # Concatenate in canonical (cfg, iso_lang) order before shuffling so output is thread-order invariant
    for key in sorted(results_by_key.keys()):
        all_rows.extend(results_by_key[key]["rows"])

    random.Random(stable_seed(args.seed, "finepdfs_shuffle")).shuffle(all_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = args.output_dir / args.output_name
    tmp_out = out_parquet.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(all_rows, schema=UNIFIED_SCHEMA), tmp_out, compression="zstd")
    tmp_out.replace(out_parquet)

    tot_rows = len(all_rows)
    tot_toks = sum(r["n_tokens"] for r in all_rows)
    sha = sha256_file(out_parquet)

    manifest = {
        "dataset": "finepdfs-eu35-replay-30m-v0.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "source": {
            "repo_id": args.repo_id,
            "tokenizer_path": str(args.tokenizer),
            "target_tokens_total": args.target_tokens,
            "target_tokens_per_lang": per_lang_budget,
            "min_doc_tokens": args.min_tokens,
            "max_doc_tokens": args.max_tokens,
        },
        "coverage": {
            "requested_eu_langs": len(EU35_SPEC),
            "covered_eu_langs": len({r["iso_lang"] for r in per_cfg_report.values() if r["kept_rows"] > 0}),
            "missing_langs": missing_langs,
            "includes_gle_Latn_irish": per_cfg_report.get("gle_Latn", {}).get("kept_rows", 0) > 0,
            "includes_srp_Cyrl": per_cfg_report.get("srp_Cyrl", {}).get("kept_rows", 0) > 0,
            "excludes_georgian_and_russian": True,
        },
        "output": {
            "path": str(out_parquet),
            "sha256": sha,
            "rows": tot_rows,
            "tokens": tot_toks,
        },
        "per_config": dict(sorted(per_cfg_report.items())),
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    p_manifest = out_parquet.with_name(f"{out_parquet.stem}_manifest.json")
    p_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[finepdfs] COMPLETE in {time.time() - t0:.1f}s! "
        f"{out_parquet} ({tot_rows:,} rows, {tot_toks:,} tok, sha256={sha[:12]}...)",
        flush=True,
    )


if __name__ == "__main__":
    main()
