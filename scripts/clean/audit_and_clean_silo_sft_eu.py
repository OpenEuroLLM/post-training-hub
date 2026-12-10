#!/usr/bin/env python3
r"""Deterministic zero-GPU CPU auditor & cleaner for non-EN EU rows of `LumiOpen/Silo-SFT-v1`.

Audits ALL `5.12M` rows of `/shared_silo/scratch/elaizosa/silo_sft_v1/train_sft.jsonl`,
logs the full language census across all ~44 languages, isolates the **34 non-EN OpenEuroLLM
European release languages** (`0` English `en`, `0` Russian `ru`, `0` Georgian `ka`, `0`
`zh`/`ar`/`vi`/`id`/`ja`/`ko`), measures per-language quality & defect rates, and produces a
clean, HF-shareable `[EU prompt -> EN <think> -> native EU answer]` bridge corpus!

Deterministic per-EU-language audit & cleaning rules:
  R1. Language scope: strictly the 34 non-EN OpenEuroLLM EU release languages (`bg, bs, ca, cs,
      da, de, el, es, et, eu, fi, fr, ga, gl, hr, hu, is, it, lt, lv, mk, mt, nl, no/nb/nn,
      pl, pt, ro, sk, sl, sq, sr, sv, tr, uk`). All non-release languages dropped & logged.
  R2. Licensing hygiene (via exact `prompt_id -> source` join from `original/train.jsonl`):
      drop `PrimeIntellect/SYNTHETIC-2-SFT-verified` (unspecified license), `INTELLECT-3-SFT`,
      `stack-v3`; KEEP `CC-BY-SA-4.0` `nvidia/Nemotron-Math-Proofs-v1`.
  R3. Structural hygiene: valid user->assistant messages, zero `<unused\d+>`, zero raw prompt
      wrappers (`Assistant: User: System:`, `[{'type': 'text'`, `[{"type": "text"`), 100%
      clean single `<think>...</think>` + non-empty final answer.
  R4. English `<think>` verification: measure `%` of `<think>` traces written in English per
      language and drop non-English `<think>` traces to enforce standardized English `<think>`.
  R5. Gemma-4 alien-script whitelist (identical to `clean_r03_euromultisynth.py`, outside fenced
      code blocks, inline code spans, and URLs):
      - Always-alien scripts (CJK, Kana, Hangul, Arabic, Hebrew, Devanagari/Indic, Thai/Lao/
        Tibetan/Myanmar, Georgian, Ethiopic, Armenian, Khmer) -> drop.
      - Cyrillic -> allowed ONLY for `bg, mk, sr, uk`; forbidden inside Latin-EU & `el`.
      - Greek -> allowed ONLY for `el`, except isolated math Greek symbols.
      - Inside `<think>` (English): allow Latin + the row's own native script (so English
        `<think>` can quote a Cyrillic/Greek prompt cleanly), drop any foreign alien scripts.
  R6. Answer-slipped-to-English detector:
      - For `bg, mk, uk` (Cyrillic) and `el` (Greek): drop if non-code final answer (>=40
        alpha chars) has <30% characters in target script.
      - For Latin-script EU languages: drop if non-code final answer (>=25 words) is strongly
        English-dominant (`en_sw >= 5` and `en_sw >= 2.5 * non_en_sw`).
  R7. `Rep24 >= 3` loop filter (in `<think>` or answer) AND `<think>` cap <= 12,000 words /
      <= 48,000 chars.

Outputs:
  1. `clean_pilots/silo_sft_eu_audit_report.json`   - Full 44-lang census + per-EU-lang defect table
  2. `clean_pilots/silo_sft_eu_spotcheck_50.md`     - 25 random kept + 25 random dropped rows
                                                      (Prompt + `<think>` + Answer snippets)
  3. `clean_releases/silo-sft-v1-eu-bridge-clean-v0.1/train.parquet` (hardlinked to
     `clean_pilots/silo_sft_v1_eu_bridge_clean.parquet`, exact `r03` UNIFIED_SCHEMA with exact
     Prelude 256k token counts) + `manifest.json` (SHA-256) + `changelog.jsonl` + `spotcheck_50.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# EU Release Language Specification & Rules
# ---------------------------------------------------------------------------

EU_NON_EN_CANONICAL: dict[str, str] = {
    "bg": "bg", "bul": "bg",
    "bs": "bs", "bos": "bs",
    "ca": "ca", "cat": "ca",
    "cs": "cs", "ces": "cs",
    "da": "da", "dan": "da",
    "de": "de", "deu": "de",
    "el": "el", "ell": "el",
    "es": "es", "spa": "es",
    "et": "et", "est": "et", "ekk": "et",
    "eu": "eu", "eus": "eu",
    "fi": "fi", "fin": "fi",
    "fr": "fr", "fra": "fr",
    "ga": "ga", "gle": "ga",
    "gl": "gl", "glg": "gl",
    "hr": "hr", "hrv": "hr",
    "hu": "hu", "hun": "hu",
    "is": "is", "isl": "is",
    "it": "it", "ita": "it",
    "lt": "lt", "lit": "lt",
    "lv": "lv", "lav": "lv", "lvs": "lv",
    "mk": "mk", "mkd": "mk",
    "mt": "mt", "mlt": "mt",
    "nl": "nl", "nld": "nl",
    "no": "no", "nb": "no", "nn": "no", "nob": "no", "nno": "no",
    "pl": "pl", "pol": "pl",
    "pt": "pt", "por": "pt",
    "ro": "ro", "ron": "ro",
    "sk": "sk", "slk": "sk",
    "sl": "sl", "slv": "sl",
    "sq": "sq", "sqi": "sq", "als": "sq",
    "sr": "sr", "srp": "sr",
    "sv": "sv", "swe": "sv",
    "tr": "tr", "tur": "tr",
    "uk": "uk", "ukr": "uk",
}

CYRILLIC_ONLY_LANGS = frozenset({"bg", "mk", "uk"})
CYRILLIC_ALLOWED_LANGS = frozenset({"bg", "mk", "sr", "uk"})
GREEK_ALLOWED_LANGS = frozenset({"el"})
BIG5_EU_LANGS = frozenset({"de", "es", "fr", "it", "pt"})

EXCLUDED_SOURCES = frozenset({
    "PrimeIntellect/SYNTHETIC-2-SFT-verified",
    "PrimeIntellect/INTELLECT-3-SFT",
    "HuggingFaceCode/stack-v3",
})

MAX_THINK_WORDS = 12_000
MAX_THINK_CHARS = 48_000
REP_NGRAM_N = 24
REP_MIN_COUNT = 3
ALLOWED_ISOLATED_MATH_GREEK = frozenset("αβγδεθλμπσωΔΣΩηφψρτΓΘΛΦΨµϕϵϑ")

RE_UNUSED = re.compile(r"<unused\d+>")
RE_FENCED_CODE = re.compile(r"```[\s\S]*?```")
RE_INLINE_CODE = re.compile(r"`[^`\n]+`")
RE_URL = re.compile(r"https?://\S+")
RE_LATIN_WORD = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+")
RE_LATIN_CHAR = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")
RE_CYRILLIC = re.compile(r"[\u0400-\u04FF\u0500-\u052F]")
RE_GREEK_RUN = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]+")

RE_SCRIPT_BUCKETS: list[tuple[str, re.Pattern[str]]] = [
    ("cjk", re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\U00020000-\U0002A6DF]")),
    ("kana", re.compile(r"[\u3040-\u309F\u30A0-\u30FF\uFF65-\uFF9F]")),
    ("hangul", re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]")),
    ("arabic", re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")),
    ("hebrew", re.compile(r"[\u0590-\u05FF]")),
    ("devanagari_indic", re.compile(r"[\u0900-\u0DFF]")),
    ("thai_lao_tib_mya", re.compile(r"[\u0E00-\u109F]")),
    ("georgian", re.compile(r"[\u10A0-\u10FF\u1C90-\u1CBF\u2D00-\u2D2F]")),
    ("ethiopic", re.compile(r"[\u1200-\u137F\u1380-\u139F\u2D80-\u2DDF]")),
    ("armenian", re.compile(r"[\u0530-\u058F]")),
    ("khmer", re.compile(r"[\u1780-\u17FF]")),
]

WRAPPER_SUBSTRINGS = (
    "Assistant: User: System:",
    "[{'type': 'text'",
    '[{"type": "text"',
)

EN_STOPWORDS = frozenset({
    "the", "and", "of", "to", "is", "in", "that", "for", "with", "are", "this", "be",
    "as", "on", "by", "from", "at", "or", "an", "not", "can", "we", "you", "it",
    "have", "will", "which", "has", "also", "using", "their", "they", "would", "there",
    "been", "were", "when", "what", "if", "then", "than", "so", "into", "about",
    "should", "need", "user", "want", "step", "first", "let", "check", "answer",
})

NON_EN_EU_STOPWORDS = frozenset({
    # de, fr, es, it, pt, nl
    "der", "die", "das", "und", "ist", "ein", "eine", "einen", "einem", "mit", "für", "auf", "nicht", "sich", "sind", "wird", "auch", "oder", "aber", "nach", "über",
    "les", "des", "une", "est", "pour", "dans", "avec", "sur", "pas", "que", "qui", "sont", "mais", "cette", "nous", "vous", "plus", "comme", "être", "aussi",
    "los", "las", "una", "por", "para", "con", "del", "pero", "como", "más", "este", "esta", "son", "entre", "sobre", "también", "puede", "cuando", "donde",
    "gli", "della", "delle", "sono", "anche", "questo", "questa", "che", "non", "per", "degli", "nella", "essere", "più",
    "uma", "não", "com", "são", "dos", "das", "pelo", "pela", "mais", "também", "pode", "você", "isso",
    "een", "het", "van", "met", "voor", "zijn", "niet", "ook", "maar", "deze", "wordt", "door", "naar",
    # Nordic + Finnish + Estonian
    "och", "att", "det", "som", "med", "för", "inte", "är", "ett", "eller", "fra", "til", "ikke", "jeg", "detta",
    "että", "olla", "mutta", "sekä", "myös", "kuin", "ovat", "tämä", "kanssa", "joka",
    "ja", "on", "kui", "see", "või", "oma", "ning", "kuid", "mis", "kas",
    # West/South Slavic + Baltic + Hungarian + Romanian + Turkish + Catalan/Basque/Galician/Maltese/Irish/Albanian/Icelandic
    "jest", "się", "nie", "jak", "przez", "ale", "oraz", "tylko", "można", "który",
    "nebo", "jsou", "které", "jako", "pro", "alebo", "ktoré", "pre", "ali", "tudi", "kjer", "koji", "koja", "koje", "nije", "kao", "što", "za",
    "kad", "bet", "arī", "tikai", "kas", "ir", "tai", "yra", "kurie", "taip", "bei",
    "hogy", "nem", "egy", "vagy", "amely", "van", "volt", "mint", "csak", "ezt",
    "este", "sunt", "pentru", "care", "din", "sau", "într", "fost", "mai",
    "bir", "için", "olarak", "daha", "olan", "ile", "gibi", "ancak", "veya", "bu",
    "amb", "els", "però", "aquest", "aquesta", "eta", "dira", "baina", "ere", "dago",
    "tá", "ag", "agus", "leis", "bhfuil", "mhór", "bħal", "jew", "mhux", "minn", "għal",
    "dhe", "për", "nga", "një", "me", "por", "është", "það", "sem", "ekki", "við", "fyrir",
})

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

# Global Linux fork COW state
_SRC_MAP: dict[str, str] = {}
_INPUT_PATH: str = ""
_TOK_JSON: str = ""
_SHARD_DIR: str = ""
_SEED: int = 42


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


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def make_byte_chunks(path: Path, num_chunks: int) -> list[tuple[int, int, int]]:
    size = path.stat().st_size
    step = max(1, size // num_chunks)
    offsets = [0]
    with path.open("rb") as f:
        for i in range(1, num_chunks):
            pos = i * step
            if pos >= size:
                break
            f.seek(pos)
            f.readline()
            nxt = f.tell()
            if nxt > offsets[-1] and nxt < size:
                offsets.append(nxt)
    offsets.append(size)
    return [(idx, offsets[idx], offsets[idx + 1]) for idx in range(len(offsets) - 1)]


def _index_orig_chunk(args: tuple[str, int, int]) -> dict[str, str]:
    path_str, start, end = args
    m: dict[str, str] = {}
    with open(path_str, "rb") as f:
        f.seek(start)
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            try:
                d = json.loads(line)
            except Exception:
                continue
            pid = d.get("prompt_id")
            src = d.get("source")
            if pid is not None and src is not None:
                m[pid] = src
    return m


def strip_code_and_urls(text: str) -> str:
    text = RE_FENCED_CODE.sub(" ", text)
    text = RE_INLINE_CODE.sub(" ", text)
    text = RE_URL.sub(" ", text)
    return text


def detect_alien_scripts(text: str, lang: str) -> list[str]:
    cleaned = strip_code_and_urls(text)
    hits: list[str] = []
    for name, pat in RE_SCRIPT_BUCKETS:
        if pat.search(cleaned):
            hits.append(f"alien_script:{name}")
    if lang not in CYRILLIC_ALLOWED_LANGS and RE_CYRILLIC.search(cleaned):
        hits.append("alien_script:cyrillic")
    if lang not in GREEK_ALLOWED_LANGS:
        for m in RE_GREEK_RUN.finditer(cleaned):
            span = m.group(0)
            if len(span) >= 2:
                hits.append("alien_script:greek")
                break
            ch = span[0]
            if ch not in ALLOWED_ISOLATED_MATH_GREEK:
                hits.append("alien_script:greek")
                break
            st, en = m.start(), m.end()
            if st > 0 and en < len(cleaned) and RE_LATIN_CHAR.match(cleaned[st - 1]) and RE_LATIN_CHAR.match(cleaned[en]):
                hits.append("alien_script:greek_intraword")
                break
    return hits


def is_think_english(think_text: str) -> bool:
    """Fast deterministic heuristic checking whether `<think>` trace is written in English."""
    nc = strip_code_and_urls(think_text)
    # Check if majority of alphabetic letters are Latin
    alpha_total = sum(1 for c in nc if c.isalpha())
    if alpha_total < 20:
        return True
    latin_cnt = len(RE_LATIN_CHAR.findall(nc))
    if latin_cnt / alpha_total < 0.60:
        return False
    words = [w.lower() for w in RE_LATIN_WORD.findall(nc)]
    if len(words) < 15:
        return True
    en_sw = sum(1 for w in words if w in EN_STOPWORDS)
    non_en_sw = sum(1 for w in words if w in NON_EN_EU_STOPWORDS)
    if non_en_sw >= 6 and non_en_sw > en_sw * 0.85:
        return False
    if en_sw == 0 and non_en_sw >= 3:
        return False
    return True


def answer_slipped_to_english(answer_text: str, lang: str) -> bool:
    """Detect when a non-EN EU row's final answer unexpectedly slipped into English."""
    nc = strip_code_and_urls(answer_text)
    alpha_chars = [c for c in nc if c.isalpha()]
    if len(alpha_chars) < 40:
        return False

    if lang in CYRILLIC_ONLY_LANGS:
        cyr = len(RE_CYRILLIC.findall(nc))
        return (cyr / len(alpha_chars)) < 0.30

    if lang == "el":
        grk = sum(len(m.group(0)) for m in RE_GREEK_RUN.finditer(nc))
        return (grk / len(alpha_chars)) < 0.30

    # Latin-script EU languages (and bi-script sr)
    words = [w.lower() for w in RE_LATIN_WORD.findall(nc)]
    if len(words) < 25:
        return False
    if lang == "sr" and (len(RE_CYRILLIC.findall(nc)) / len(alpha_chars)) >= 0.30:
        return False
    en_sw = sum(1 for w in words if w in EN_STOPWORDS)
    non_en_sw = sum(1 for w in words if w in NON_EN_EU_STOPWORDS)
    # Require strong English dominance so code-heavy/technical EU answers aren't over-filtered
    if en_sw >= 6 and en_sw >= max(3, int(non_en_sw * 2.5)):
        return True
    return False


def has_rep24(text: str) -> bool:
    words = text.lower().split()
    total = len(words)
    if total < REP_NGRAM_N * REP_MIN_COUNT:
        return False
    counts: dict[tuple[str, ...], int] = {}
    for i in range(total - REP_NGRAM_N + 1):
        g = tuple(words[i : i + REP_NGRAM_N])
        c = counts.get(g, 0) + 1
        if c >= REP_MIN_COUNT:
            return True
        counts[g] = c
    return False


def parse_clean_think(content: str) -> tuple[str | None, str | None, str | None]:
    if "<think>" not in content or "</think>" not in content:
        return None, None, "malformed_think:missing_tags"
    if content.count("</think>") != 1 or content.count("<think>") != 1:
        return None, None, "malformed_think:multiple_tags"
    s = content.find("<think>")
    e = content.find("</think>")
    if e < s:
        return None, None, "malformed_think:inverted_tags"
    if content[:s].strip():
        return None, None, "malformed_think:prefix_before_think"
    thk = content[s + len("<think>") : e].strip()
    ans = content[e + len("</think>") :].strip()
    if not thk:
        return None, None, "malformed_think:empty_think"
    if not ans:
        return None, None, "malformed_think:empty_answer"
    return thk, ans, None


def _process_eu_chunk(chunk_info: tuple[int, int, int]) -> dict[str, Any]:
    chunk_id, start, end = chunk_info
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = Tokenizer.from_file(_TOK_JSON)
    src_map = _SRC_MAP
    rng = random.Random(stable_seed(_SEED, f"silo_eu_chunk:{chunk_id}"))

    all_lang_census: Counter[str] = Counter()
    eu_raw_rows: Counter[str] = Counter()
    eu_kept_rows: Counter[str] = Counter()
    eu_kept_tokens: Counter[str] = Counter()
    eu_think_english: Counter[str] = Counter()
    eu_think_valid: Counter[str] = Counter()
    eu_reason_counts: dict[str, Counter[str]] = defaultdict(Counter)
    global_reason_counts: Counter[str] = Counter()
    source_raw_eu: Counter[str] = Counter()
    source_kept_eu: Counter[str] = Counter()
    domain_kept_eu: Counter[str] = Counter()

    kept_rows: list[dict[str, Any]] = []
    texts_to_tok: list[str] = []
    changelog: list[dict[str, Any]] = []
    kept_samples: list[dict[str, Any]] = []
    dropped_samples: list[dict[str, Any]] = []

    with open(_INPUT_PATH, "rb") as f:
        f.seek(start)
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            # Fast skip for English rows (~81.6% of file!) while still counting census
            if b'"language": "en"' in line or b'"language":"en"' in line:
                all_lang_census["en"] += 1
                continue
            try:
                d = json.loads(line)
            except Exception:
                all_lang_census["__json_error__"] += 1
                continue

            raw_lang = str(d.get("language") or "unknown").strip().lower()
            all_lang_census[raw_lang] += 1

            lang = EU_NON_EN_CANONICAL.get(raw_lang)
            if lang is None:
                continue

            eu_raw_rows[lang] += 1
            pid = str(d.get("prompt_id") or f"line_{chunk_id}_{eu_raw_rows[lang]}")
            src = src_map.get(pid, "unknown")
            source_raw_eu[src] += 1
            msgs = d.get("messages") or []

            # Measure ALL independent audit signals (not short-circuited!) so per-lang defect rates are exact!
            reasons: list[str] = []
            if src in EXCLUDED_SOURCES:
                reasons.append(f"excluded_license_source:{src}")

            if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                reasons.append("malformed_messages")
                all_txt = ""
                think_txt, ans_txt = None, None
            else:
                all_txt = "\n".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict))
                if RE_UNUSED.search(all_txt):
                    reasons.append("unused_token")
                if any(w in all_txt for w in WRAPPER_SUBSTRINGS):
                    reasons.append("raw_prompt_wrapper")
                think_txt, ans_txt, t_err = parse_clean_think(str(msgs[-1].get("content") or ""))
                if t_err is not None:
                    reasons.append(t_err)

            if think_txt is not None and ans_txt is not None:
                eu_think_valid[lang] += 1
                if is_think_english(think_txt):
                    eu_think_english[lang] += 1
                else:
                    reasons.append("think_non_english")

                # Check Gemma-4 alien scripts on user + think + answer (allowing target native script in all 3)
                user_txt = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
                script_hits = detect_alien_scripts(user_txt + "\n" + think_txt + "\n" + ans_txt, lang)
                if script_hits:
                    reasons.extend(script_hits)

                if answer_slipped_to_english(ans_txt, lang):
                    reasons.append("answer_slipped_to_english")

                if len(think_txt) > MAX_THINK_CHARS or len(think_txt.split()) > MAX_THINK_WORDS:
                    reasons.append("think_too_long")
                if has_rep24(think_txt) or has_rep24(ans_txt):
                    reasons.append("rep24_ge_3")

            if reasons:
                for r in reasons:
                    eu_reason_counts[lang][r] += 1
                    global_reason_counts[r] += 1
                changelog.append({"action": "drop", "id": pid, "lang": lang, "source": src, "reasons": reasons})
                if len(dropped_samples) < 8 or rng.random() < 0.005:
                    u_prev = next((str(m.get("content") or "") for m in msgs if m.get("role") == "user"), "")[:280]
                    obj = {
                        "id": pid,
                        "lang": lang,
                        "source": src,
                        "reasons": reasons,
                        "user_preview": u_prev,
                        "think_preview": (think_txt or "")[:280],
                        "answer_preview": (ans_txt or (str(msgs[-1].get("content") or "") if msgs else ""))[:340],
                    }
                    if len(dropped_samples) < 8:
                        dropped_samples.append(obj)
                    else:
                        dropped_samples[rng.randrange(len(dropped_samples))] = obj
                continue

            # Kept! Normalize assistant turn cleanly for qwen3.jinja + UNIFIED_SCHEMA
            norm_msgs = []
            for j, m in enumerate(msgs):
                role = str(m.get("role") or "")
                content = str(m.get("content") or "")
                if j == len(msgs) - 1 and role == "assistant":
                    content = f"<think>\n{think_txt}\n</think>\n\n{ans_txt}"
                norm_msgs.append({
                    "role": role,
                    "content": content,
                    "function_calls": None,
                    "functions": None,
                })

            eu_kept_rows[lang] += 1
            source_kept_eu[src] += 1
            domain_kept_eu[str(d.get("domain") or "")] += 1

            kept_rows.append({
                "id": pid,
                "source": f"silo_sft_v1_eu_bridge:{src}",
                "lang": lang,
                "n_tokens": 0,
                "tools": None,
                "messages": norm_msgs,
            })
            texts_to_tok.append("\n".join(m["content"] for m in norm_msgs))

            if len(kept_samples) < 8 or rng.random() < 0.004:
                obj = {
                    "id": pid,
                    "lang": lang,
                    "source": src,
                    "domain": str(d.get("domain") or ""),
                    "user_preview": norm_msgs[0]["content"][:280],
                    "think_preview": (think_txt or "")[:280],
                    "answer_preview": (ans_txt or "")[:340],
                }
                if len(kept_samples) < 8:
                    kept_samples.append(obj)
                else:
                    kept_samples[rng.randrange(len(kept_samples))] = obj

    # Batch tokenize kept rows
    for s in range(0, len(texts_to_tok), 1024):
        encs = tok.encode_batch(texts_to_tok[s : s + 1024], add_special_tokens=False)
        for j, enc in enumerate(encs):
            ntok = len(enc.ids) + 16
            kept_rows[s + j]["n_tokens"] = ntok
            eu_kept_tokens[kept_rows[s + j]["lang"]] += ntok

    shard_path = Path(_SHARD_DIR) / f"eu_shard_{chunk_id:04d}.parquet"
    if kept_rows:
        pq.write_table(pa.Table.from_pylist(kept_rows, schema=UNIFIED_SCHEMA), shard_path, compression="zstd")

    return {
        "chunk_id": chunk_id,
        "shard_path": str(shard_path) if kept_rows else None,
        "all_lang_census": dict(all_lang_census),
        "eu_raw_rows": dict(eu_raw_rows),
        "eu_kept_rows": dict(eu_kept_rows),
        "eu_kept_tokens": dict(eu_kept_tokens),
        "eu_think_english": dict(eu_think_english),
        "eu_think_valid": dict(eu_think_valid),
        "eu_reason_counts": {k: dict(v) for k, v in eu_reason_counts.items()},
        "global_reason_counts": dict(global_reason_counts),
        "source_raw_eu": dict(source_raw_eu),
        "source_kept_eu": dict(source_kept_eu),
        "domain_kept_eu": dict(domain_kept_eu),
        "changelog": changelog,
        "kept_samples": kept_samples,
        "dropped_samples": dropped_samples,
    }


def main() -> None:
    global _SRC_MAP, _INPUT_PATH, _TOK_JSON, _SHARD_DIR, _SEED

    parser = argparse.ArgumentParser(description="Audit & clean non-EN EU release-language rows in LumiOpen/Silo-SFT-v1.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("/shared_silo/scratch/elaizosa/silo_sft_v1/train_sft.jsonl"),
    )
    parser.add_argument(
        "--orig-jsonl",
        type=Path,
        default=Path("/shared_silo/scratch/datasets/SFT/rahul-sft-data/original/train.jsonl"),
    )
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
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=Path(
            "/shared_silo/scratch/jonathan.burdge/oellm-posttrain/data/"
            "clean_releases/silo-sft-v1-eu-bridge-clean-v0.1"
        ),
    )
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 8))
    parser.add_argument("--num-chunks", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.release_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.output_dir / f"_tmp_silo_eu_{os.getpid()}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tok_json = args.tokenizer / "tokenizer.json" if args.tokenizer.is_dir() else args.tokenizer

    try:
        # Step 1: Index prompt_id -> source from ORIG JSONL
        print(f"[silo-eu] Step 1/3: Indexing prompt_id -> source from {args.orig_jsonl} ({args.workers} workers)...", flush=True)
        orig_chunks = make_byte_chunks(args.orig_jsonl, max(args.workers * 2, 64))
        ctx = mp.get_context("fork")
        src_map: dict[str, str] = {}
        with ctx.Pool(processes=args.workers) as pool:
            for part in pool.map(_index_orig_chunk, [(str(args.orig_jsonl), s, e) for _, s, e in orig_chunks]):
                src_map.update(part)
        print(f"[silo-eu] Indexed {len(src_map):,} prompt_ids in {time.time() - t0:.1f}s.", flush=True)

        # Step 2: Parallel scan, audit, filter & tokenize all non-EN EU rows
        t2 = time.time()
        print(f"[silo-eu] Step 2/3: Scanning {args.input} across {args.workers} workers...", flush=True)
        _SRC_MAP = src_map
        _INPUT_PATH = str(args.input)
        _TOK_JSON = str(tok_json)
        _SHARD_DIR = str(shard_dir)
        _SEED = args.seed

        chunks = make_byte_chunks(args.input, args.num_chunks)
        with ctx.Pool(processes=args.workers) as pool:
            results = pool.map(_process_eu_chunk, chunks)
        results.sort(key=lambda x: x["chunk_id"])
        _SRC_MAP = {}
        src_map.clear()

        all_lang_census: Counter[str] = Counter()
        eu_raw_rows: Counter[str] = Counter()
        eu_kept_rows: Counter[str] = Counter()
        eu_kept_tokens: Counter[str] = Counter()
        eu_think_english: Counter[str] = Counter()
        eu_think_valid: Counter[str] = Counter()
        eu_reason_counts: dict[str, Counter[str]] = defaultdict(Counter)
        global_reason_counts: Counter[str] = Counter()
        source_raw_eu: Counter[str] = Counter()
        source_kept_eu: Counter[str] = Counter()
        domain_kept_eu: Counter[str] = Counter()
        all_kept_samples: list[dict[str, Any]] = []
        all_dropped_samples: list[dict[str, Any]] = []
        shard_paths: list[Path] = []

        p_changelog = args.release_dir / "changelog.jsonl"
        changelog_n = 0
        with p_changelog.open("w", encoding="utf-8") as cf:
            for r in results:
                all_lang_census.update(r["all_lang_census"])
                eu_raw_rows.update(r["eu_raw_rows"])
                eu_kept_rows.update(r["eu_kept_rows"])
                eu_kept_tokens.update(r["eu_kept_tokens"])
                eu_think_english.update(r["eu_think_english"])
                eu_think_valid.update(r["eu_think_valid"])
                global_reason_counts.update(r["global_reason_counts"])
                source_raw_eu.update(r["source_raw_eu"])
                source_kept_eu.update(r["source_kept_eu"])
                domain_kept_eu.update(r["domain_kept_eu"])
                for lg, rc in r["eu_reason_counts"].items():
                    eu_reason_counts[lg].update(rc)
                all_kept_samples.extend(r["kept_samples"])
                all_dropped_samples.extend(r["dropped_samples"])
                if r["shard_path"]:
                    shard_paths.append(Path(r["shard_path"]))
                for entry in r["changelog"]:
                    cf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    changelog_n += 1

        tot_eu_raw = sum(eu_raw_rows.values())
        tot_eu_kept = sum(eu_kept_rows.values())
        tot_eu_toks = sum(eu_kept_tokens.values())
        print(
            f"[silo-eu] Scan+clean done in {time.time() - t2:.1f}s: "
            f"total_langs={len(all_lang_census)}, eu_raw={tot_eu_raw:,}, "
            f"eu_kept={tot_eu_kept:,} ({tot_eu_toks/1e6:.2f}M tok), dropped={tot_eu_raw - tot_eu_kept:,}",
            flush=True,
        )

        # Step 3: Write shuffled clean EU bridge parquet + 50-row spotcheck + manifest
        print("[silo-eu] Step 3/3: Writing shuffled clean EU bridge parquet, spot-check, and manifests...", flush=True)
        out_rel = args.release_dir / "train.parquet"
        out_pilot = args.output_dir / "silo_sft_v1_eu_bridge_clean.parquet"
        tmp_out = out_rel.with_suffix(".parquet.tmp")

        if shard_paths:
            combined = pa.concat_tables([pq.read_table(p) for p in shard_paths])
            perm = list(range(len(combined)))
            random.Random(stable_seed(args.seed, "silo_eu_bridge_shuffle")).shuffle(perm)
            with pq.ParquetWriter(tmp_out, UNIFIED_SCHEMA, compression="zstd") as w:
                for s in range(0, len(perm), 40_000):
                    w.write_table(combined.take(pa.array(perm[s : s + 40_000], type=pa.int64())))
            del combined
        else:
            pq.write_table(pa.Table.from_pylist([], schema=UNIFIED_SCHEMA), tmp_out, compression="zstd")
        tmp_out.replace(out_rel)
        link_or_copy(out_rel, out_pilot)
        sha_out = sha256_file(out_rel)

        # Spotcheck 50 rows (prioritizing diversity across Big-5 & Tier-B/C EU langs)
        rng_sc = random.Random(stable_seed(args.seed, "spotcheck"))
        rng_sc.shuffle(all_kept_samples)
        rng_sc.shuffle(all_dropped_samples)

        def pick_diverse(samples: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
            by_lg: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for s in samples:
                by_lg[s["lang"]].append(s)
            chosen: list[dict[str, Any]] = []
            seen: set[str] = set()
            # Put Tier-B/C languages first alongside Big-5
            lang_order = sorted(by_lg.keys(), key=lambda lg: (lg in BIG5_EU_LANGS, lg))
            for _ in range(5):
                for lg in lang_order:
                    while by_lg[lg]:
                        c = by_lg[lg].pop()
                        if c["id"] not in seen:
                            seen.add(c["id"])
                            chosen.append(c)
                            break
                    if len(chosen) >= k:
                        break
                if len(chosen) >= k:
                    break
            return chosen[:k]

        sc_kept = pick_diverse(all_kept_samples, 25)
        sc_dropped = pick_diverse(all_dropped_samples, 25)

        sc_lines = [
            "# Silo-SFT-v1 Non-EN EU Bridge (`[EU prompt -> EN <think> -> EU answer]`) — 50-Row Spot-Check",
            "",
            f"- Generated: `{datetime.now(timezone.utc).isoformat()}`",
            f"- EU raw rows: `{tot_eu_raw:,}` across `{len(eu_raw_rows)}` present EU release languages",
            f"- Clean kept: `{tot_eu_kept:,}` rows (`{tot_eu_toks:,}` exact Prelude 256k tokens)",
            "",
            "## Part A — 25 Random Kept EU Bridge Rows (Big-5 + Tier-B/C)",
            "",
        ]
        for i, s in enumerate(sc_kept, 1):
            sc_lines.extend([
                f"### KEPT #{i}: `{s['id']}` (`lang={s['lang']}`, `source={s['source']}`, `domain={s.get('domain','')}`)",
                f"- **Prompt:** {s['user_preview'].replace(chr(10), ' ')}",
                f"- **`<think>`:** {s['think_preview'].replace(chr(10), ' ')}",
                f"- **Answer:** {s['answer_preview'].replace(chr(10), ' ')}",
                "",
            ])
        sc_lines.extend(["## Part B — 25 Random Dropped EU Rows (Verify Defect Precision)", ""])
        for i, s in enumerate(sc_dropped, 1):
            sc_lines.extend([
                f"### DROPPED #{i}: `{s['id']}` (`lang={s['lang']}`, `source={s['source']}`)",
                f"- **Drop reasons:** `{', '.join(s['reasons'])}`",
                f"- **Prompt:** {s['user_preview'].replace(chr(10), ' ')}",
                f"- **`<think>`:** {s['think_preview'].replace(chr(10), ' ')}",
                f"- **Answer:** {s['answer_preview'].replace(chr(10), ' ')}",
                "",
            ])

        p_spot = args.output_dir / "silo_sft_eu_spotcheck_50.md"
        p_spot.write_text("\n".join(sc_lines), encoding="utf-8")
        shutil.copy2(p_spot, args.release_dir / "spotcheck_50.md")

        # Per-language detailed audit table
        per_lang_table: dict[str, Any] = {}
        for lg in sorted(eu_raw_rows.keys(), key=lambda x: eu_raw_rows[x], reverse=True):
            raw_n = eu_raw_rows[lg]
            kept_n = eu_kept_rows.get(lg, 0)
            kept_t = eu_kept_tokens.get(lg, 0)
            rc = eu_reason_counts.get(lg, Counter())
            alien_n = sum(v for k, v in rc.items() if k.startswith("alien_script:"))
            t_valid = eu_think_valid.get(lg, 0)
            t_eng = eu_think_english.get(lg, 0)
            per_lang_table[lg] = {
                "raw_rows": raw_n,
                "kept_rows": kept_n,
                "kept_tokens": kept_t,
                "dropped_rows": raw_n - kept_n,
                "keep_rate_pct": round(100.0 * kept_n / raw_n, 2) if raw_n else 0.0,
                "en_think_rate_pct": round(100.0 * t_eng / t_valid, 2) if t_valid else 0.0,
                "alien_script_hits": alien_n,
                "alien_script_rate_pct": round(100.0 * alien_n / raw_n, 2) if raw_n else 0.0,
                "rep24_hits": rc.get("rep24_ge_3", 0),
                "rep24_rate_pct": round(100.0 * rc.get("rep24_ge_3", 0) / raw_n, 2) if raw_n else 0.0,
                "answer_slipped_en_hits": rc.get("answer_slipped_to_english", 0),
                "answer_slipped_en_rate_pct": round(100.0 * rc.get("answer_slipped_to_english", 0) / raw_n, 2) if raw_n else 0.0,
                "synthetic2_dropped": rc.get("excluded_license_source:PrimeIntellect/SYNTHETIC-2-SFT-verified", 0),
                "raw_wrapper_hits": rc.get("raw_prompt_wrapper", 0),
                "all_reason_counts": dict(rc.most_common()),
            }

        all_34_eu = sorted(set(EU_NON_EN_CANONICAL.values()))
        missing_eu = [lg for lg in all_34_eu if eu_raw_rows.get(lg, 0) == 0]

        report = {
            "dataset": "silo-sft-v1-eu-bridge-clean-v0.1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed,
            "input": {
                "path": str(args.input),
                "orig_provenance_path": str(args.orig_jsonl),
                "tokenizer_path": str(args.tokenizer),
                "total_rows_scanned": sum(all_lang_census.values()),
            },
            "all_languages_census": dict(all_lang_census.most_common()),
            "eu_coverage": {
                "target_non_en_eu_release_langs": 34,
                "present_in_silo_sft_v1": len(eu_raw_rows),
                "missing_from_silo_sft_v1": missing_eu,
                "eu_raw_rows_total": tot_eu_raw,
                "eu_kept_rows_total": tot_eu_kept,
                "eu_kept_tokens_total": tot_eu_toks,
                "eu_keep_rate_pct": round(100.0 * tot_eu_kept / max(1, tot_eu_raw), 2),
                "overall_en_think_rate_pct": round(100.0 * sum(eu_think_english.values()) / max(1, sum(eu_think_valid.values())), 2),
            },
            "global_drop_reason_counts": dict(global_reason_counts.most_common()),
            "domain_kept_counts": dict(domain_kept_eu.most_common()),
            "source_breakdown_eu": {
                src: {"raw_eu": source_raw_eu[src], "kept_eu": source_kept_eu[src]}
                for src, _ in source_raw_eu.most_common()
            },
            "per_eu_language": per_lang_table,
            "outputs": {
                "release_parquet": str(out_rel),
                "pilot_parquet": str(out_pilot),
                "sha256": sha_out,
                "rows": tot_eu_kept,
                "tokens": tot_eu_toks,
                "spotcheck_50": str(p_spot),
                "changelog_jsonl": {"path": str(p_changelog), "entries": changelog_n},
            },
            "elapsed_seconds": round(time.time() - t0, 2),
        }

        p_rep = args.output_dir / "silo_sft_eu_audit_report.json"
        p_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.release_dir / "manifest.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"[silo-eu] COMPLETE in {time.time() - t0:.1f}s! Report: {p_rep}", flush=True)
    finally:
        shutil.rmtree(shard_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
