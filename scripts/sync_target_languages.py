#!/usr/bin/env python3
"""Mechanically import and check OpenEuroLLM's canonical target language list.

Upstream source of truth:
  - Target languages & cohorts:
      OpenEuroLLM/training-data-collection @ baby/languages.txt
  - ISO 639-3 <-> ISO 639-1 lookup table:
      OpenEuroLLM/training-data-catalogue @ etc/iso-639-3.tsv

Design:
  - Zero live GitHub fetches during cleaning, training, or evaluation runs.
  - This script writes a deterministic, pinned snapshot to `configs/target-languages.yaml`
    (with upstream repo, commit SHA, SHA-256, and timestamp).
  - Run `--check` occasionally (or in scheduled CI) to detect upstream changes.
  - Run `--update` to refresh the vendored snapshot mechanically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_YAML = REPO_ROOT / "configs" / "target-languages.yaml"

UPSTREAM_REPO = "OpenEuroLLM/training-data-collection"
UPSTREAM_BRANCH = "main"
UPSTREAM_LANG_PATH = "baby/languages.txt"
ISO_REPO = "OpenEuroLLM/training-data-catalogue"
ISO_PATH = "etc/iso-639-3.tsv"

# Normalize section headers in upstream `baby/languages.txt` to canonical snake_case cohort keys
COHORT_SLUGS = {
    "eu official languages": "eu_official",
    "co-official languages in member states": "co_official_in_member_states",
    "candidate eu members": "candidate_eu_members",
    "closely associated scandinavian": "closely_associated_scandinavian",
}

# Fallback ISO-639-1 map for macro/individual codes where ISO 639-3 Part1 is on the macrolanguage
ISO3_TO_ISO1_FALLBACK = {
    "lvs": "lv",
    "lav": "lv",
    "sqi": "sq",
    "als": "sq",
    "nob": "nb",
    "nno": "nn",
    "nor": "no",
    "est": "et",
    "ekk": "et",
    "srp": "sr",
    "hrv": "hr",
    "bos": "bs",
    "fao": "fo",
}


def _http_get(url: str) -> bytes:
    import ssl
    import subprocess

    ctx = None
    try:
        import certifi  # type: ignore
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "oellm-post-training-hub-lang-sync/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
            return resp.read()
    except Exception:
        # Fallback to system curl (uses OS trust store cleanly on macOS)
        return subprocess.check_output(["curl", "-fsSL", url], timeout=30)


def _fetch_latest_commit(repo: str, branch: str = "main") -> tuple[str, str]:
    url = f"https://api.github.com/repos/{repo}/commits/{branch}"
    data = json.loads(_http_get(url).decode("utf-8"))
    return str(data["sha"]), str(data["commit"]["committer"]["date"])


def _fetch_raw(repo: str, ref: str, path: str) -> bytes:
    url = f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"
    return _http_get(url)


def _parse_iso_tsv(raw_bytes: bytes) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    lines = raw_bytes.decode("utf-8").splitlines()
    if not lines:
        return out
    headers = lines[0].split("\t")
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        rec = dict(zip(headers, parts))
        out[rec["Id"].strip()] = {
            "iso_639_1": rec.get("Part1", "").strip(),
            "ref_name": rec.get("Ref_Name", "").strip(),
        }
    return out


def _clean_script_codes(raw_tokens: list[str], iso3: str) -> list[str]:
    """Parse upstream lang_Script tokens cleanly, fixing known upstream typos like `lvs_ltg Latn_Latn`."""
    codes: list[str] = []
    # Upstream baby/languages.txt line `lvs: Latvian: lav_Latn lvs_ltg Latn_Latn` has a known typo
    joined = " ".join(raw_tokens)
    if iso3 == "lvs" and "lvs_ltg Latn_Latn" in joined:
        return ["lav_Latn", "lvs_Latn", "ltg_Latn"]
    for tok in raw_tokens:
        if re.match(r"^[a-z]{3}_[A-Z][a-z]{3}$", tok):
            codes.append(tok)
    return codes


def parse_upstream_languages(raw_text: str, iso_table: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    current_cohort_label = "Unspecified"
    current_cohort_slug = "unspecified"

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            hdr = line.lstrip("#").strip()
            if hdr and hdr.lower() in COHORT_SLUGS:
                current_cohort_label = hdr
                current_cohort_slug = COHORT_SLUGS[hdr.lower()]
            continue
        # Format: `<iso3>: <Name>: <code_Script> [<code_Script> ...]`
        parts = [p.strip() for p in line.split(":")]
        if len(parts) < 3:
            continue
        iso3, name, codes_str = parts[0], parts[1], parts[2]
        raw_codes = codes_str.split()
        script_codes = _clean_script_codes(raw_codes, iso3)
        scripts = sorted({c.split("_")[1] for c in script_codes if "_" in c})

        iso_info = iso_table.get(iso3, {})
        iso1 = iso_info.get("iso_639_1") or ISO3_TO_ISO1_FALLBACK.get(iso3, "")
        # Collect all alias ISO-639-3 prefixes present in script_codes (e.g., ekk, als, lav, ltg, nor)
        alias_iso3 = sorted({c.split("_")[0] for c in script_codes if c.split("_")[0] != iso3})
        alias_iso1 = sorted(
            {
                a
                for a in (
                    [iso_table.get(c, {}).get("iso_639_1", "") for c in alias_iso3]
                    + [ISO3_TO_ISO1_FALLBACK.get(c, "") for c in alias_iso3]
                )
                if a and a != iso1
            }
        )

        entries.append(
            {
                "iso_639_3": iso3,
                "iso_639_1": iso1,
                "name": name,
                "cohort": current_cohort_slug,
                "cohort_label": current_cohort_label,
                "primary_flores_code": script_codes[0] if script_codes else "",
                "script_codes": script_codes,
                "scripts": scripts,
                "aliases_iso_639_3": alias_iso3,
                "aliases_iso_639_1": alias_iso1,
            }
        )
    return entries


def build_catalog() -> dict[str, Any]:
    sha, commit_date = _fetch_latest_commit(UPSTREAM_REPO, UPSTREAM_BRANCH)
    lang_bytes = _fetch_raw(UPSTREAM_REPO, sha, UPSTREAM_LANG_PATH)
    lang_sha256 = hashlib.sha256(lang_bytes).hexdigest()

    iso_sha, _ = _fetch_latest_commit(ISO_REPO, "main")
    iso_bytes = _fetch_raw(ISO_REPO, iso_sha, ISO_PATH)
    iso_table = _parse_iso_tsv(iso_bytes)

    languages = parse_upstream_languages(lang_bytes.decode("utf-8"), iso_table)

    return {
        "schema_version": "oellm-target-languages-v1",
        "source": {
            "repo": UPSTREAM_REPO,
            "path": UPSTREAM_LANG_PATH,
            "url": f"https://github.com/{UPSTREAM_REPO}/blob/{sha}/{UPSTREAM_LANG_PATH}",
            "commit_sha": sha,
            "commit_date": commit_date,
            "sha256": lang_sha256,
            "iso_table_repo": ISO_REPO,
            "iso_table_commit_sha": iso_sha,
            "synced_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "cohorts": {
            "eu_official": "EU Official Languages",
            "co_official_in_member_states": "Co-official Languages in Member States",
            "candidate_eu_members": "Candidate EU Members",
            "closely_associated_scandinavian": "Closely Associated Scandinavian",
        },
        "count": len(languages),
        "languages": languages,
        # Explicitly documented non-target languages frequently encountered in raw public corpora
        "known_excluded_examples": {
            "kat": "Georgian (not in Prelude baby/languages.txt; byte-fallback in 256k tokenizer)",
            "rus": "Russian (not an OpenEuroLLM target language)",
            "jpn": "Japanese (not an OpenEuroLLM target language)",
            "zho": "Chinese (not an OpenEuroLLM target language)",
        },
        # Regional/project-specific add-ons (not in baby/languages.txt; require explicit opt-in or allow_unsupported_language)
        "optional_project_extensions": [
            {
                "iso_639_3": "fao",
                "iso_639_1": "fo",
                "name": "Faroese",
                "cohort": "closely_associated_scandinavian",
                "primary_flores_code": "fao_Latn",
                "script_codes": ["fao_Latn"],
                "scripts": ["Latn"],
                "note": "Used in OpenEuroLLM/faroese-collection & Prelude eval FLORES+ 35L; not in baby/languages.txt.",
            }
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Mechanically sync or check OpenEuroLLM target language catalog.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--update", action="store_true", help="Fetch upstream and write configs/target-languages.yaml")
    mode.add_argument("--check", action="store_true", help="Check whether vendored snapshot matches upstream HEAD")
    ap.add_argument("--out", type=Path, default=OUT_YAML)
    args = ap.parse_args()

    if args.check:
        if not args.out.is_file():
            print(f"ERROR: Vendored snapshot missing at {args.out}. Run with --update.", file=sys.stderr)
            sys.exit(1)
        local = yaml.safe_load(args.out.read_text(encoding="utf-8"))
        local_sha = (local.get("source") or {}).get("sha256")
        remote_commit, _ = _fetch_latest_commit(UPSTREAM_REPO, UPSTREAM_BRANCH)
        remote_bytes = _fetch_raw(UPSTREAM_REPO, remote_commit, UPSTREAM_LANG_PATH)
        remote_sha = hashlib.sha256(remote_bytes).hexdigest()
        if local_sha == remote_sha:
            print(f"[UP TO DATE] {args.out.name} matches {UPSTREAM_REPO}:{UPSTREAM_LANG_PATH} (sha256={local_sha[:12]})")
            sys.exit(0)
        print(
            f"[STALE] Upstream {UPSTREAM_REPO}:{UPSTREAM_LANG_PATH} changed!\n"
            f"  local  sha256: {local_sha}\n"
            f"  remote sha256: {remote_sha} (commit {remote_commit})\n"
            f"  Run `python3 scripts/sync_target_languages.py --update` to refresh.",
            file=sys.stderr,
        )
        sys.exit(2)

    catalog = build_catalog()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Mechanically imported from OpenEuroLLM/training-data-collection (baby/languages.txt).\n"
        "# DO NOT EDIT BY HAND — refresh with: python3 scripts/sync_target_languages.py --update\n"
        "# Check staleness with:                python3 scripts/sync_target_languages.py --check\n"
    )
    args.out.write_text(
        header + yaml.safe_dump(catalog, sort_keys=False, allow_unicode=True, width=110),
        encoding="utf-8",
    )
    print(
        f"[UPDATED] Wrote {catalog['count']} canonical OpenEuroLLM target languages -> {args.out} "
        f"(commit {catalog['source']['commit_sha'][:10]}, sha256={catalog['source']['sha256'][:12]})"
    )


if __name__ == "__main__":
    main()
