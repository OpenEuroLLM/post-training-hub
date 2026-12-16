#!/usr/bin/env python3
"""Stream normalized JSONL or Parquet. Write aggregate JSON to stdout and examples to stderr."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

VALID_ROLES = {"system", "user", "assistant", "tool", "environment"}
RE_UNUSED = re.compile(r"<unused\d+>")
CJK = re.compile(r"[一-鿿ぁ-ヿ가-힣]")
THINK = re.compile(r"<think>(.*?)(?:</think>|$)", re.S)
RULER_TASKS = frozenset({"variable-tracking", "common-words", "top-k", "count-occurrences", "count-distinct"})
PATTERNS = {
    "byte_fallback": r"�|(?:<0x[\da-f]{2}>){2,}|(?:áƒ|á„|á\x83){2,}",
    "script_splice": r"[a-zÀ-ž][一-鿿Ѐ-ӿ]+[a-zÀ-ž]",
    "translator_instruction": r"请.{0,30}翻译|翻译成|以下是翻译",
    "broken_latex": r"\\testo\s*\{",
    "identity": r"developed by OpenAI|(?-i:\bOLMo\b)",
    "ruler_template": r"track the value of (?:a )?variable|most common words in the (?:following )?list",
}


def has_target(message):
    calls = message.get("function_calls") or message.get("tool_calls")
    return bool(str(message.get("content") or "").strip() or
                (calls and str(calls).strip() not in {"", "[]", "{}", "null"}))


def rep24(text):
    words = text.lower().split()
    if len(words) < 72:
        return False
    counts = Counter()
    for i in range(len(words) - 23):
        gram = tuple(words[i:i + 24])
        counts[gram] += 1
        if counts[gram] >= 3:
            return True
    return False


def findings(row, lang):
    metadata = " ".join(str(row.get(k) or "") for k in
                        ("teacher", "teacher_models", "teacher_model", "source", "license", "model"))
    if re.search("llama", metadata, re.I):
        yield "llama_provenance"
    if re.search(r"cc[- ]by[- ]sa", metadata, re.I):
        yield "share_alike"
    if re.search(r"gpt-|openai|claude|gemini", metadata, re.I):
        yield "proprietary_teacher"
    if row.get("task") in RULER_TASKS or RULER_TASKS.intersection(str(row.get("source")).split("::")):
        yield "ruler_template"
    messages = row.get("messages") or []
    if not messages and row.get("text"):
        messages = [{"role": "user", "content": row["text"]}]
    elif not messages:
        yield "empty_conversation"
        return
    turns = 0
    prompts = []
    for msg in messages:
        role = msg.get("role")
        body = str(msg.get("content") or "")
        if role not in VALID_ROLES:
            yield "invalid_role"
        if RE_UNUSED.search(body):
            yield "unused_special_token"
        for name, pattern in PATTERNS.items():
            if re.search(pattern, body, re.I):
                yield name
        if role == "user":
            prompts.append(body)
        if role != "assistant":
            continue
        turns += 1
        if not has_target(msg):
            yield "empty_assistant_target"
        if len(body) > 8000:
            yield "verbose_assistant"
        if any(len(p) >= 500 and p in body for p in prompts) or (
                len(body) >= 500 and any(body in p for p in prompts)):
            yield "document_echo"
        if not re.fullmatch(r"(?:<think></think>)*", "".join(re.findall(r"</?think>", body))):
            yield "unclosed_think_tag"
        traces = THINK.findall(body)
        if lang == "en" and any(CJK.search(t) for t in traces):
            yield "cjk_in_english_think"
        if any(len(t.split()) > 12000 for t in traces):
            yield "long_think"
        if any(rep24(t) for t in traces + [THINK.sub(" ", body)]):
            yield "rep24"
    if turns > 1:
        yield "verify_prefix_split"
    if not turns and row.get("messages"):
        yield "empty_assistant_target"


def audit(rows, dataset, revision, sample_limit=3):
    languages, defects = Counter(), Counter()
    seen, samples = set(), []
    for index, row in enumerate(rows, 1):
        lang = str(row.get("lang") or row.get("language") or "unknown").lower()
        lang = lang.replace("-", "_").split("_")[0]
        lang = {"eng": "en", "gle": "ga", "kat": "ka"}.get(lang, lang)
        languages[lang] += 1
        flags = set(findings(row, lang))
        rid = row.get("id")
        if rid is None or not str(rid).strip():
            flags.add("missing_id")
        elif rid in seen:
            flags.add("duplicate_id")
        else:
            seen.add(rid)
        for flag in sorted(flags):
            defects[flag] += 1
            if defects[flag] <= sample_limit:
                samples.append((flag, lang, index))
    if not languages:
        raise ValueError("No rows to audit")
    return dict(schema=1, dataset=dataset, revision=revision, rows=languages.total(),
                languages=dict(languages), defects=dict(defects)), samples


def read_rows(paths):
    for path in paths:
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
                yield from batch.to_pylist()
        else:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    report, examples = audit(read_rows(args.paths), args.dataset, args.revision, args.samples)
    print(json.dumps(report, sort_keys=True))
    print("| Finding | Language | Row (1-based) |\n|---|---|---:|", file=sys.stderr)
    for flag, lang, index in examples:
        print(f"| {flag} | {lang} | {index} |", file=sys.stderr)
    return int("llama_provenance" in report["defects"])


if __name__ == "__main__":
    sys.exit(main())
