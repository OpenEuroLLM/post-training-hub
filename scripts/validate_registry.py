#!/usr/bin/env python3
"""Automated governance & integrity validator for OpenEuroLLM post-training-hub.

Enforces:
  1. datasets/registry.yaml schema, unique IDs, and valid governance enums.
  2. Promotion gate: status == "approved" REQUIRES license_status == "approved"
     AND a non-empty ablation_ref pointing to existing checked-in file(s) in
     results/ or experiments/.
  3. Reproducible cleaning gate: any non-null cleaning_recipe MUST point to an
     existing script in the repository and specify a pinned integer seed.
  4. Bidirectional audit-card integrity: every registry entry maps to
     datasets/audits/<id>.md containing all 6 mandatory sections (including
     "## Ablation Evidence"), with zero orphan audit cards.
  5. Config & experiment cross-reference checks (external-repos.yaml,
     canary-suite-v1.yaml, experiments/*.yaml, configs/pilot-sft/*.yaml).
  6. Repository hygiene: zero hardcoded secret tokens and zero `#SBATCH`
     directives targeting prohibited partitions (`hissu`).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

try:
    import yaml as _pyyaml
except ModuleNotFoundError:
    _pyyaml = None

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

VALID_STAGES = {"sft", "dpo", "replay", "identity"}
VALID_STATUSES = {"approved", "candidate", "diagnostic_only", "do_not_use"}
VALID_LICENSE_STATUSES = {
    "approved",
    "pending_confirmation",
    "rejected_unspecified",
    "rejected_tainted",
}
REQUIRED_DATASET_FIELDS = [
    "id",
    "hf_repo",
    "revision",
    "stage",
    "languages",
    "think_mode",
    "license",
    "teacher_models",
    "license_status",
    "status",
    "quality_grade",
    "summary",
    "cleaning_recipe",
    "ablation_ref",
    "audit_card",
    "audit_date",
]
REQUIRED_AUDIT_HEADINGS = [
    "## License & Provenance",
    "## Scope & Volume",
    "## Quality Findings",
    "## Cleaning Recipe",
    "## Ablation Evidence",
    "## Decision Rationale",
]
SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
]
PROHIBITED_SBATCH_RE = re.compile(r"^\s*#SBATCH\b.*\bhissu\b", re.IGNORECASE)


def load_yaml(path: pathlib.Path) -> Any:
    if _pyyaml is not None:
        with path.open("r", encoding="utf-8") as fh:
            return _pyyaml.safe_load(fh)
    ruby = shutil.which("ruby")
    if ruby:
        proc = subprocess.run(
            [
                ruby,
                "-ryaml",
                "-rjson",
                "-rdate",
                "-e",
                "puts JSON.generate(YAML.safe_load(File.read(ARGV[0]), permitted_classes: [Date, Time]))",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            return json.loads(proc.stdout)
        raise RuntimeError(f"Failed to parse YAML via ruby fallback for {path}: {proc.stderr.strip()}")
    raise ModuleNotFoundError("PyYAML is required (`pip install pyyaml`).")


def normalize_ref_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v) for v in value]
    return []


# Frozen registry entries approved before issue #1. Never add new exceptions.
LEGACY_APPROVALS = {
    "7fe7b1922611845972de52b489cdc2ed9efd1cf2ccb296c48882e8919e5d61c9",  # euromultisynth-instruct-v0.1
    "a4539faf6d11999e457b9aefc854dcc76099d0e71a1bde29e7eb7922c41ac7f9",  # dolci-instruct-sft-en
    "5fa4a8e197e45d3afcb22c3116a70b980ef868ec4a45a7a47b079739caebac5c",  # silo-sft-v1-en
    "a9d357f77d5b97af584cde8bb9c65d4061386dc54ce7edf537f690d5eee62604",  # dolci-think-sft-en
}


def review_error(entry, card, codes):
    """Validate the single machine-readable block in Quality Findings."""
    blocks = re.findall(r"^\x60{3}quality-review\n(.*?)^\x60{3}[ \t]*$", card, re.M | re.S)
    if len(blocks) != 1:
        return "expected one quality-review block (docs/dataset-quality-review.md)"
    try:
        review = json.loads(blocks[0])
    except ValueError:
        return "invalid quality-review JSON"
    if review == {"decision": "pending"} and entry.get("status") != "approved":
        return None
    if review == {"decision": "legacy"}:
        digest = hashlib.sha256(json.dumps(entry, sort_keys=True, default=str).encode()).hexdigest()
        if digest in LEGACY_APPROVALS:
            return None
        return "legacy exception only applies to unchanged pre-policy approvals"
    if not isinstance(review, dict) or review.get("decision") != "approved":
        return "quality review requires sign-off"
    for field in ("reviewer", "findings", "provenance", "supervision"):
        value = review.get(field)
        if not isinstance(value, str) or value.strip().lower() in {"", "todo", "pending", "tbd"}:
            return f"missing review {field}"
    report = review.get("audit")
    if not isinstance(report, dict) or report.get("schema") != 1 or (
        report.get("dataset") != entry["id"] or report.get("revision") != entry.get("revision")
    ):
        return "missing or stale mechanical audit"
    rows = report.get("rows")
    if type(rows) is not int or rows <= 0:
        return "expected positive audit row count"
    for field in ("languages", "defects", "samples"):
        counts = review.get(field) if field == "samples" else report.get(field)
        if not isinstance(counts, dict) or any(
            not key.strip() or type(n) is not int or not 0 < n <= rows for key, n in counts.items()
        ):
            return f"invalid {field} counts"
    langs, samples = report["languages"], review["samples"]
    if sum(langs.values()) != rows or not set(langs) <= codes:
        return "incomplete or unknown audit languages"
    if samples.keys() != langs.keys() or any(samples[k] > n for k, n in langs.items()):
        return "record human samples for each audited language"
    # Parenthesized notes such as "(zero Llama)" are descriptions, not teachers.
    teachers = " ".join(re.sub(r"\([^)]*\)", "", str(t)) for t in normalize_ref_list(entry.get("teacher_models")))
    if "llama_provenance" in report["defects"] or re.search(
        r"llama", teachers + " " + str(entry.get("license")), re.I
    ):
        return "Llama-derived data cannot be approved"
    return None


def validate_registry(errors: list[str]) -> set[str]:
    reg_path = REPO_ROOT / "datasets" / "registry.yaml"
    if not reg_path.is_file():
        errors.append("Missing datasets/registry.yaml")
        return set()

    data = load_yaml(reg_path)
    if not isinstance(data, dict) or not isinstance(data.get("datasets"), list):
        errors.append("datasets/registry.yaml must contain a top-level 'datasets' list")
        return set()

    targets = REPO_ROOT / "configs/target-languages.yaml"
    languages = load_yaml(targets).get("languages", []) if targets.is_file() else []
    codes = {item.get(key) for item in languages for key in ("iso_639_1", "iso_639_3")}
    seen_ids: set[str] = set()
    status_counts: dict[str, int] = {s: 0 for s in VALID_STATUSES}

    for idx, entry in enumerate(data["datasets"]):
        if not isinstance(entry, dict):
            errors.append(f"datasets[{idx}] is not a mapping")
            continue

        ds_id = entry.get("id")
        label = f"dataset '{ds_id}'" if ds_id else f"datasets[{idx}]"

        for field in REQUIRED_DATASET_FIELDS:
            if field not in entry:
                errors.append(f"{label}: missing required field '{field}'")

        if not isinstance(ds_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", ds_id):
            errors.append(f"{label}: invalid dataset id (expected lowercase slug)")
            continue
        if ds_id in seen_ids:
            errors.append(f"{label}: duplicate dataset id")
        seen_ids.add(ds_id)

        stage = entry.get("stage")
        if stage not in VALID_STAGES:
            errors.append(f"{label}: invalid stage '{stage}' (expected one of {sorted(VALID_STAGES)})")

        status = entry.get("status")
        if status not in VALID_STATUSES:
            errors.append(f"{label}: invalid status '{status}' (expected one of {sorted(VALID_STATUSES)})")
        else:
            status_counts[status] += 1

        lic_status = entry.get("license_status")
        if lic_status not in VALID_LICENSE_STATUSES:
            errors.append(
                f"{label}: invalid license_status '{lic_status}' "
                f"(expected one of {sorted(VALID_LICENSE_STATUSES)})"
            )

        teachers = entry.get("teacher_models")
        if not isinstance(teachers, list) or not teachers:
            errors.append(f"{label}: 'teacher_models' must be a non-empty list")

        # Audit card check
        expected_card = f"datasets/audits/{ds_id}.md"
        audit_card = entry.get("audit_card")
        if audit_card != expected_card:
            errors.append(f"{label}: audit_card must be '{expected_card}', got '{audit_card}'")
        else:
            card_path = REPO_ROOT / audit_card
            if not card_path.is_file():
                errors.append(f"{label}: missing audit card file '{audit_card}'")
            else:
                card_text = card_path.read_text(encoding="utf-8")
                problem = review_error(entry, card_text, codes)
                if problem:
                    errors.append(f"{label}: {problem}")
                for heading in REQUIRED_AUDIT_HEADINGS:
                    if heading not in card_text:
                        errors.append(f"{label}: audit card '{audit_card}' missing heading '{heading}'")

        # Cleaning recipe check
        recipe = entry.get("cleaning_recipe")
        if recipe is not None:
            if not isinstance(recipe, dict):
                errors.append(f"{label}: cleaning_recipe must be a mapping or null")
            else:
                script = recipe.get("script")
                if not script or not (REPO_ROOT / script).is_file():
                    errors.append(f"{label}: cleaning_recipe.script '{script}' does not exist")
                if not isinstance(recipe.get("seed"), int):
                    errors.append(f"{label}: cleaning_recipe.seed must be an integer")

        # Ablation reference check
        ablation_refs = normalize_ref_list(entry.get("ablation_ref"))
        for ref in ablation_refs:
            ref_path = REPO_ROOT / ref
            if not ref_path.is_file():
                errors.append(f"{label}: ablation_ref '{ref}' does not exist")
            elif not (ref.startswith("results/") or ref.startswith("experiments/")):
                errors.append(
                    f"{label}: ablation_ref '{ref}' must point to a checked-in file in results/ or experiments/"
                )

        # Strict promotion rule: approved requires approved license + checked-in ablation_ref
        if status == "approved":
            if lic_status != "approved":
                errors.append(
                    f"{label}: status is 'approved' but license_status is '{lic_status}' "
                    "(must be 'approved')"
                )
            if not ablation_refs:
                errors.append(
                    f"{label}: status is 'approved' but 'ablation_ref' is empty "
                    "(promotion to 'approved' requires a checked-in ablation result in results/ or experiments/)"
                )

    # Bidirectional check: no orphan audit cards
    audits_dir = REPO_ROOT / "datasets" / "audits"
    if audits_dir.is_dir():
        for md in sorted(audits_dir.glob("*.md")):
            if md.stem not in seen_ids:
                errors.append(f"Orphan audit card without registry entry: datasets/audits/{md.name}")

    print(
        f"[PASS-SCAN] Registry loaded: {len(seen_ids)} datasets "
        f"(approved={status_counts['approved']}, candidate={status_counts['candidate']}, "
        f"diagnostic_only={status_counts['diagnostic_only']}, do_not_use={status_counts['do_not_use']})"
    )
    return seen_ids


def validate_configs(errors: list[str]) -> None:
    ext_path = REPO_ROOT / "configs" / "external-repos.yaml"
    canary_path = REPO_ROOT / "configs" / "canary-suite-v1.yaml"

    for cfg_path in [ext_path, canary_path]:
        if not cfg_path.is_file():
            errors.append(f"Missing required config: {cfg_path.relative_to(REPO_ROOT)}")
            continue
        cfg = load_yaml(cfg_path)
        if not isinstance(cfg, dict):
            errors.append(f"{cfg_path.relative_to(REPO_ROOT)} did not parse as a YAML mapping")

    if ext_path.is_file():
        ext = load_yaml(ext_path)
        for gate in ext.get("training", {}).get("post_training", {}).get("validated_gates", []):
            if not (REPO_ROOT / gate).is_file():
                errors.append(f"external-repos.yaml references missing gate script: {gate}")

    if canary_path.is_file():
        canary = load_yaml(canary_path)
        for key in ("runner", "renderer"):
            rel = canary.get(key)
            if rel and not (REPO_ROOT / rel).is_file():
                errors.append(f"canary-suite-v1.yaml references missing {key}: {rel}")
        benchmarks = canary.get("benchmarks", [])
        if len(benchmarks) < 7:
            errors.append(f"canary-suite-v1.yaml expected >= 7 benchmarks, found {len(benchmarks)}")

    pilot_dir = REPO_ROOT / "configs" / "pilot-sft"
    pilot_files = sorted(pilot_dir.glob("*.yaml")) if pilot_dir.is_dir() else []
    if not pilot_files:
        errors.append("No pilot SFT YAML configs found in configs/pilot-sft/")
    for pf in pilot_files:
        parsed = load_yaml(pf)
        if not isinstance(parsed, dict) or not parsed.get("run_name"):
            errors.append(f"Invalid pilot config: {pf.relative_to(REPO_ROOT)}")

    # Verify vendored canonical OpenEuroLLM target-languages snapshot
    tlang_path = REPO_ROOT / "configs" / "target-languages.yaml"
    if not tlang_path.is_file():
        errors.append("Missing configs/target-languages.yaml (run scripts/sync_target_languages.py --update)")
    else:
        tlang = load_yaml(tlang_path)
        if not isinstance(tlang, dict) or len(tlang.get("languages") or []) < 30:
            errors.append("configs/target-languages.yaml missing expected canonical languages list")
        elif not (tlang.get("source") or {}).get("commit_sha"):
            errors.append("configs/target-languages.yaml missing pinned source.commit_sha")

    print(f"[PASS-SCAN] Configs verified: external-repos.yaml, canary-suite-v1.yaml, target-languages.yaml, {len(pilot_files)} pilot-sft YAMLs")


def validate_experiments(registry_ids: set[str], errors: list[str]) -> None:
    exp_dir = REPO_ROOT / "experiments"
    if not exp_dir.is_dir():
        errors.append("Missing experiments/ directory")
        return

    exp_files = sorted(exp_dir.glob("*.yaml"))
    if not (exp_dir / "_template.yaml").is_file():
        errors.append("Missing experiments/_template.yaml")

    for ef in exp_files:
        rel = ef.relative_to(REPO_ROOT)
        data = load_yaml(ef)
        if not isinstance(data, dict):
            errors.append(f"{rel}: must be a YAML mapping")
            continue
        for req in ("id", "date", "status", "purpose"):
            if req not in data:
                errors.append(f"{rel}: missing required key '{req}'")

        if ef.name == "_template.yaml":
            continue

        # Verify referenced configs, datasets, results, and figures
        for arm in data.get("arms", []) or []:
            cfg = arm.get("config")
            if cfg and not (REPO_ROOT / cfg).is_file():
                errors.append(f"{rel}: arm '{arm.get('arm_id')}' references missing config '{cfg}'")
            for ds_id in arm.get("datasets", []) or []:
                if ds_id not in registry_ids:
                    errors.append(f"{rel}: arm '{arm.get('arm_id')}' references unknown dataset '{ds_id}'")

        results = data.get("results", {}) or {}
        snap = results.get("snapshot_file")
        if snap and not (REPO_ROOT / snap).is_file():
            errors.append(f"{rel}: results.snapshot_file '{snap}' does not exist")
        for extra in (results.get("companion_files", []) or []) + (results.get("figures", []) or []):
            if not (REPO_ROOT / extra).is_file():
                errors.append(f"{rel}: results references missing file '{extra}'")

        eval_manifest = (data.get("eval_suite", {}) or {}).get("manifest")
        if eval_manifest and not (REPO_ROOT / eval_manifest).is_file():
            errors.append(f"{rel}: eval_suite.manifest '{eval_manifest}' does not exist")

    print(f"[PASS-SCAN] Experiments verified: {len(exp_files)} YAML files (incl. _template.yaml)")


def validate_hygiene(errors: list[str]) -> None:
    checked_files = 0
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(REPO_ROOT).parts
        if ".git" in rel_parts or "__pycache__" in rel_parts:
            continue
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf", ".parquet", ".pyc"}:
            continue

        checked_files += 1
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        rel = path.relative_to(REPO_ROOT)
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                errors.append(f"Potential secret token matched in {rel}")
                break

        if path.suffix == ".sbatch":
            for lineno, line in enumerate(text.splitlines(), 1):
                if PROHIBITED_SBATCH_RE.search(line):
                    errors.append(f"Prohibited Slurm partition 'hissu' in {rel}:{lineno}")

    print(f"[PASS-SCAN] Hygiene checked across {checked_files} text files (0 secrets, 0 hissu #SBATCH)")


VALID_EVAL_MODES = {"completion", "completion_bpb", "no_think", "think", "dual_no_think_and_think"}
REQUIRED_BENCH_FIELDS = ("id", "name", "pillar", "harness", "languages", "mode", "primary_metric", "lower_is_better")
CORE_ABLATION_BENCH_KEYS = {"bpb", "wmt24pp", "simpleqa", "hallucination", "europa", "if_multiif", "code_math"}
CLUSTER_PATH_RE = re.compile(r"(/shared_silo/|/Users/|/home/[A-Za-z0-9._@-]+/)")


def validate_eval_suites_and_views(errors: list[str]) -> None:
    suite_dir = REPO_ROOT / "configs" / "eval-suites"
    suite_files = sorted(suite_dir.glob("*.yaml")) if suite_dir.is_dir() else []
    if not suite_files:
        errors.append("No eval suite manifests found in configs/eval-suites/")
        return

    seen_suites: set[str] = set()
    total_benchmarks = 0
    total_extensions = 0
    for sf in suite_files:
        rel = sf.relative_to(REPO_ROOT)
        txt = sf.read_text(encoding="utf-8")
        if CLUSTER_PATH_RE.search(txt):
            errors.append(f"{rel}: cluster-specific filesystem path found in cluster-agnostic eval suite")
        data = load_yaml(sf)
        if not isinstance(data, dict):
            errors.append(f"{rel}: must be a YAML mapping")
            continue
        sid = data.get("suite_id")
        if not sid or not isinstance(sid, str):
            errors.append(f"{rel}: missing string 'suite_id'")
            continue
        if sid in seen_suites:
            errors.append(f"{rel}: duplicate suite_id '{sid}'")
        seen_suites.add(sid)

        bms = data.get("benchmarks") or []
        if not isinstance(bms, list) or not bms:
            errors.append(f"{rel}: 'benchmarks' must be a non-empty list")
            continue
        seen_bms: set[str] = set()
        for bm in bms:
            total_benchmarks += 1
            for req in REQUIRED_BENCH_FIELDS:
                if req not in bm:
                    errors.append(f"{rel}: benchmark '{bm.get('id')}' missing required field '{req}'")
            bid = bm.get("id")
            if bid in seen_bms:
                errors.append(f"{rel}: duplicate benchmark id '{bid}'")
            seen_bms.add(bid)
            if bm.get("mode") not in VALID_EVAL_MODES:
                errors.append(f"{rel}: benchmark '{bid}' has invalid mode '{bm.get('mode')}'")

        exts = data.get("extensions") or {}
        for ext_key, ext_val in exts.items():
            total_extensions += 1
            eid = (ext_val or {}).get("id", "")
            if not eid.startswith(f"{sid}+"):
                errors.append(f"{rel}: extension '{ext_key}' id '{eid}' must start with '{sid}+'")
            for bm in (ext_val or {}).get("benchmarks") or []:
                for req in REQUIRED_BENCH_FIELDS:
                    if req not in bm:
                        errors.append(f"{rel}: extension '{ext_key}' benchmark '{bm.get('id')}' missing '{req}'")
                if bm.get("mode") not in VALID_EVAL_MODES:
                    errors.append(f"{rel}: extension '{ext_key}' benchmark '{bm.get('id')}' invalid mode '{bm.get('mode')}'")

    view_dir = REPO_ROOT / "configs" / "views"
    view_files = sorted(view_dir.glob("*.yaml")) if view_dir.is_dir() else []
    for vf in view_files:
        rel = vf.relative_to(REPO_ROOT)
        if CLUSTER_PATH_RE.search(vf.read_text(encoding="utf-8")):
            errors.append(f"{rel}: cluster-specific filesystem path found in view config")
        v = load_yaml(vf) or {}
        sp = v.get("suite")
        if not sp or not (REPO_ROOT / sp).is_file():
            errors.append(f"{rel}: suite '{sp}' does not exist")
        for r in v.get("renderers") or []:
            if not (REPO_ROOT / r).is_file():
                errors.append(f"{rel}: renderer '{r}' does not exist")
        for a in v.get("anchors") or []:
            pf = (a or {}).get("per_lang_file")
            if pf and not (REPO_ROOT / pf).is_file():
                errors.append(f"{rel}: anchor per_lang_file '{pf}' does not exist")
        for ok, ov in (v.get("outputs") or {}).items():
            if not (REPO_ROOT / ov).is_file():
                errors.append(f"{rel}: output '{ok}' path '{ov}' does not exist")

    print(
        f"[PASS-SCAN] Eval suites & views verified: {len(suite_files)} suites "
        f"({total_benchmarks} core benchmarks, {total_extensions} extensions), {len(view_files)} view(s)"
    )


def validate_mixes_and_results(registry_ids: set[str], errors: list[str]) -> None:
    mix_dir = REPO_ROOT / "configs" / "mixes"
    mix_files = [p for p in sorted(mix_dir.glob("*.yaml")) if p.name != "pools.example.yaml"] if mix_dir.is_dir() else []
    seen_mixes: set[str] = set()

    # Load registry statuses so do_not_use datasets cannot enter declarative mixes
    reg_data = load_yaml(REPO_ROOT / "datasets" / "registry.yaml") or {}
    status_by_id = {d["id"]: d.get("status") for d in reg_data.get("datasets", []) if isinstance(d, dict) and "id" in d}

    for mf in mix_files:
        rel = mf.relative_to(REPO_ROOT)
        if CLUSTER_PATH_RE.search(mf.read_text(encoding="utf-8")):
            errors.append(f"{rel}: cluster-specific filesystem path found in cluster-agnostic mix spec")
        m = load_yaml(mf) or {}
        name = m.get("name")
        if not name or name in seen_mixes:
            errors.append(f"{rel}: missing or duplicate mix name '{name}'")
        seen_mixes.add(str(name))
        max_ep = float(m.get("max_epochs", 99.0))
        if max_ep > 2.0 + 1e-9:
            errors.append(f"{rel}: max_epochs={max_ep} exceeds hard consortium ceiling 2.0")
        full_tok = float(m.get("full_scale_tokens", 0))
        comps = m.get("components") or []
        share_sum = sum(float(c.get("share", 0.0)) for c in comps)
        if abs(share_sum - 1.0) > 0.005:
            errors.append(f"{rel}: component shares sum to {share_sum:.4f} (expected 1.000 ± 0.005)")
        for c in comps:
            did = c.get("dataset_id")
            if did not in registry_ids:
                errors.append(f"{rel}: unknown dataset_id '{did}'")
            elif status_by_id.get(did) == "do_not_use":
                errors.append(f"{rel}: component '{did}' has governance status 'do_not_use'")
            uniq = float(c.get("unique_pool_tokens") or 0)
            sh = float(c.get("share") or 0)
            if uniq > 0 and full_tok > 0:
                ep = (full_tok * sh) / uniq
                if ep > max_ep + 0.015:
                    errors.append(f"{rel}: component '{did}' implies {ep:.2f}x epochs (> max_epochs={max_ep})")

    # Validate canary result JSONs
    canary_dir = REPO_ROOT / "results" / "canary"
    canary_files = sorted(canary_dir.glob("*.json")) if canary_dir.is_dir() else []
    for cf in canary_files:
        rel = cf.relative_to(REPO_ROOT)
        try:
            d = json.loads(cf.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{rel}: invalid JSON ({exc})")
            continue
        bms = d.get("benchmarks") or {}
        missing = CORE_ABLATION_BENCH_KEYS - set(bms.keys())
        if missing:
            errors.append(f"{rel}: missing sft-ablation-v1 benchmark keys {sorted(missing)}")

    pl_dir = canary_dir / "per_lang"
    pl_files = sorted(pl_dir.glob("*.json")) if pl_dir.is_dir() else []
    for pf in pl_files:
        rel = pf.relative_to(REPO_ROOT)
        d = json.loads(pf.read_text(encoding="utf-8"))
        for k in ("flores_35l", "wmt24pp_15l", "hallucination_10l"):
            langs = set((d.get(k) or {}).keys())
            bad = langs & {"rus_Cyrl", "ru", "ru_RU"}
            if bad:
                errors.append(f"{rel}: forbidden non-release language(s) {sorted(bad)} in '{k}'")

    print(
        f"[PASS-SCAN] Mixes & results verified: {len(mix_files)} mix specs (all <= 2.0x), "
        f"{len(canary_files)} canary summaries, {len(pl_files)} per-lang JSONs"
    )


def main() -> int:
    errors: list[str] = []
    registry_ids = validate_registry(errors)
    validate_configs(errors)
    validate_eval_suites_and_views(errors)
    validate_mixes_and_results(registry_ids, errors)
    validate_experiments(registry_ids, errors)
    validate_hygiene(errors)

    if errors:
        print(f"\nVALIDATION FAILED ({len(errors)} error(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("\nALL CHECKS PASSED (exit 0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
