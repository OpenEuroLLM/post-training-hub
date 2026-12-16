import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.clean.audit_dataset import audit, has_target, read_rows
from scripts.validate_registry import review_error


def row(body, lang="en", rid=1):
    return {"id": rid, "lang": lang, "messages": [{"role": "assistant", "content": body}]}


@pytest.mark.parametrize("body,flag", [
    ("<think>中文", "cjk_in_english_think"), ("</think><think>", "unclosed_think_tag"),
    ("x" * 8001, "verbose_assistant"), ("<unused42>", "unused_special_token"),
    ("a中b", "script_splice"), ("aЖb", "script_splice"), ("请翻译", "translator_instruction"),
    ("<0xE1><0x83>", "byte_fallback"), (r"\testo{x}", "broken_latex"),
    ("developed by OpenAI", "identity"), ("", "empty_assistant_target"),
    (" ".join(map(str, list(range(24)) * 3)), "rep24"),
])
def test_flags(body, flag):
    report, examples = audit([row(body)] * 2, "demo", "v1", 1)
    assert report["defects"][flag] == 2
    assert report["defects"]["duplicate_id"] == 1
    assert [s for s in examples if s[0] == flag] == [(flag, "en", 1)]


def test_identity_ignores_italian_olmo():
    report, _ = audit([row("Sotto l'olmo", "it"), row("Built by OLMo", rid=2)], "demo", "v1")
    assert report["defects"] == {"identity": 1}


def test_supervision():
    assert has_target({"function_calls": '[{"name":"search"}]'})
    assert not has_target({"function_calls": "[]"})
    data = row("ok")
    data["messages"].append({"role": "assistant", "content": ""})
    assert audit([data], "demo", "v1")[0]["defects"] == {
        "empty_assistant_target": 1, "verify_prefix_split": 1}


def test_cli(tmp_path):
    path = tmp_path / "example.jsonl"
    path.write_text(json.dumps(dict(row("private content"), teacher="Meta-Llama-3")))
    cli = Path(__file__).resolve().parents[1] / "scripts/clean/audit_dataset.py"
    result = subprocess.run([sys.executable, cli, "--dataset", "demo", "--revision", "v1", path],
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert json.loads(result.stdout)["defects"] == {"llama_provenance": 1}
    assert "llama_provenance | en | 1" in result.stderr
    assert "private content" not in result.stdout + result.stderr


def test_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "test.parquet"
    data = [row("ok", "eng_Latn"), row("ok", "ga", 2)]
    pq.write_table(pa.Table.from_pylist(data), path)
    assert audit(read_rows([path]), "demo", "v1")[0]["languages"] == {"en": 1, "ga": 1}


def test_gate():
    entry = dict(id="demo", status="approved", revision="v1")
    report, _ = audit([row("ok"), row("ok", "de", 2)], "demo", "v1")
    review = dict(decision="approved", reviewer="Alice", findings="Both fluent",
                  provenance="Human", supervision="Verified", samples={"en": 1, "de": 1}, audit=report)

    def check(value):
        return review_error(entry, "```quality-review\n" + json.dumps(value) + "\n```", {"de", "en"})

    assert check(review) is None
    for changes in (dict(samples={"en": 1}), dict(samples={"en": 1, "de": True}),
                    dict(reviewer=" "), dict(audit=dict(report, revision="v0")),
                    dict(audit=dict(report, defects={"llama_provenance": 1}))):
        assert check(dict(review, **changes))
    entry["teacher_models"] = ["Qwen/Qwen3-32B (zero Llama)", "Mixtral (no llama)"]
    assert check(review) is None
    entry["teacher_models"] = ["Llama-3.1-70B (magpie)"]
    assert check(review)
    del entry["teacher_models"]
    assert check({"decision": "legacy"})
    assert check({"decision": "pending"})
    entry["status"] = "candidate"
    assert check({"decision": "pending"}) is None
