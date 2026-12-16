"""Attested dataset policy: evidence pins and conservative eligibility.

This pure assessor does not fetch evidence, authenticate reviewers, infer licenses,
or certify a release. Agents/tooling generate the report; humans review its summary.
"""

from copy import deepcopy
import re
from urllib.parse import urlsplit

from .config import fields
from .errors import HubError
from .identity import digest


RISKS = {
    "near_duplicates",
    "contamination",
    "correctness",
    "tools",
    "language",
    "length",
    "source_mix",
}
DEFAULT_POLICY = {
    "schema_version": 1,
    "id": "dataset-admission@1",
    "allowlisted_licenses": [
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "CC0-1.0",
        "CC-BY-4.0",
        "CDLA-Permissive-2.0",
    ],
    "frontier_model_ids": ["claude-opus-5-5", "gemini-4-neon"],
}
_BUILTIN_POLICY_DIGESTS = {DEFAULT_POLICY["id"]: digest(DEFAULT_POLICY)}


def _value(ok, location, message):
    if not ok:
        raise HubError(
            "ADMISSION_VALUE",
            message,
            location,
            "Correct the named field in the generated dataset review; preserve unknown evidence as null or an explicit unknown status.",
        )


def _text(value, location):
    _value(isinstance(value, str) and bool(value.strip()), location, "Expected nonempty text.")


def _digest(value, location):
    _value(
        isinstance(value, str) and bool(re.fullmatch(r"sha256:[0-9a-f]{64}", value)),
        location,
        "Expected a full sha256 artifact or evidence digest.",
    )


def _pin(value, location):
    _value(
        isinstance(value, str)
        and bool(
            re.fullmatch(r"[^@\s]+@(?:[0-9a-f]{40}|sha256:[0-9a-f]{64})/[^/\s]+/[^/\s]+", value)
        ),
        location,
        "Pin dataset@revision/config/split with a full commit or sha256 digest.",
    )


def _list(value, location):
    _value(
        isinstance(value, list),
        location,
        "Expected a list; an empty list records missing coverage.",
    )
    return value


def _strings(value, location):
    for item in _list(value, location):
        _text(item, location)
    _value(len(set(value)) == len(value), location, "Entries must be unique.")
    return value


def _evidence(value, location):
    if value is None:
        return False
    fields(value, {"uri", "sha256"}, {"uri", "sha256"}, location)
    _digest(value["sha256"], location + ".sha256")
    _text(value["uri"], location + ".uri")
    try:
        uri = urlsplit(value["uri"])
        valid = (
            uri.scheme in {"https", "hf", "artifact", "internal", "s3", "urn"}
            and (bool(uri.path) if uri.scheme == "urn" else bool(uri.netloc))
            and not (uri.query or uri.fragment or uri.username or uri.password)
            and not re.search(r"\s", value["uri"])
        )
    except ValueError:
        valid = False
    _value(
        valid,
        location + ".uri",
        "Use a stable evidence URI without credentials, query strings or fragments; signed URLs and local paths are not retained evidence locations.",
    )
    return True


def _policy(value):
    fields(value, set(DEFAULT_POLICY), set(DEFAULT_POLICY), "policy")
    _value(
        type(value["schema_version"]) is int and value["schema_version"] == 1,
        "policy.schema_version",
        "Only policy schema_version: 1 is supported.",
    )
    _text(value["id"], "policy.id")
    _value(
        bool(re.fullmatch(r"[A-Za-z0-9_.-]+@[1-9][0-9]*", value["id"])),
        "policy.id",
        "Use a versioned policy ID such as dataset-admission@1.",
    )
    for name in ("allowlisted_licenses", "frontier_model_ids"):
        _strings(value[name], "policy." + name)
    _value(
        all(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", item)
            for item in value["allowlisted_licenses"]
        ),
        "policy.allowlisted_licenses",
        "Use exact license identifiers, not SPDX expressions or inferred alternatives.",
    )
    known = _BUILTIN_POLICY_DIGESTS.get(value["id"])
    if known is not None and digest(value) != known:
        raise HubError(
            "ADMISSION_POLICY_ID",
            "A built-in policy ID must retain its exact registered contents.",
            "policy.id",
            "Restore the built-in policy, or give the explicitly customized policy its own versioned ID; eligibility is specific to that policy and digest.",
        )
    return deepcopy(value)


def _stratum(value, location):
    fields(value, {"group", "language"}, {"group", "language"}, location)
    _text(value["group"], location + ".group")
    _text(value["language"], location + ".language")
    return value["group"], value["language"]


def _review(value, policy, location):
    keys = {
        "group",
        "language",
        "sample_rows",
        "sample",
        "evidence",
        "reviewer",
        "model",
        "simulation",
        "disposition",
        "findings",
        "checks",
    }
    fields(value, keys, keys, location)
    stratum = _stratum({key: value[key] for key in ("group", "language")}, location)
    for name in ("reviewer", "model", "findings"):
        _text(value[name], location + "." + name)
    _value(
        type(value["sample_rows"]) is int and value["sample_rows"] >= 0,
        location + ".sample_rows",
        "sample_rows must be a nonnegative integer.",
    )
    _value(
        type(value["simulation"]) is bool,
        location + ".simulation",
        "simulation must be true or false.",
    )
    _value(
        isinstance(value["disposition"], str)
        and value["disposition"] in {"accept", "experiment_only", "reject", "unknown"},
        location + ".disposition",
        "Use accept, experiment_only, reject or unknown.",
    )
    fields(value["checks"], RISKS, set(), location + ".checks")
    reasons = []
    if not _evidence(value["sample"], location + ".sample") or not value["sample_rows"]:
        reasons.append("sample_evidence_missing")
    if not _evidence(value["evidence"], location + ".evidence"):
        reasons.append("review_evidence_missing")
    if value["model"] not in policy["frontier_model_ids"]:
        reasons.append("review_model_not_in_policy")
    missing = RISKS - set(value["checks"])
    if missing:
        reasons.append("risk_checks_missing:" + ",".join(sorted(missing)))
    failed, unknown = [], []
    for name, check in value["checks"].items():
        fields(check, {"status", "reason"}, {"status", "reason"}, location + ".checks." + name)
        _text(check["reason"], location + ".checks." + name + ".reason")
        _value(
            isinstance(check["status"], str)
            and check["status"] in {"pass", "fail", "unknown", "not_applicable"},
            location + ".checks." + name + ".status",
            "Use pass, fail, unknown or not_applicable with a reason.",
        )
        if check["status"] == "fail":
            failed.append(name)
        elif check["status"] == "unknown":
            unknown.append(name)
    if unknown:
        reasons.append("risk_checks_unknown:" + ",".join(sorted(unknown)))
    ready = not reasons
    if failed:
        reasons.append("risk_checks_failed:" + ",".join(sorted(failed)))
    disposition = value["disposition"]
    experiment = (
        ready
        and disposition in {"accept", "experiment_only"}
        and (not failed or disposition == "experiment_only")
    )
    final = experiment and disposition == "accept" and not value["simulation"]
    if disposition != "accept":
        reasons.append("quality_" + disposition)
    if value["simulation"]:
        reasons.append("simulated_quality_review")
    return {
        "group": stratum[0],
        "language": stratum[1],
        "model": value["model"],
        "sample_rows": value["sample_rows"],
        "eligible_experiment": experiment,
        "final_candidate": final,
        "reasons": reasons,
    }


def assess_admission(review: dict, policy: dict | None = None) -> dict:
    """Assess a generated review's attestations; never infer missing evidence."""
    keys = {
        "schema_version",
        "dataset",
        "source",
        "canonical",
        "expected_components",
        "decomposition",
        "components",
        "human_signoff",
        "experiment_override",
    }
    fields(review, keys | {"policy"}, keys, "dataset_review")
    _value(
        type(review["schema_version"]) is int and review["schema_version"] == 1,
        "dataset_review.schema_version",
        "Only dataset-review schema_version: 1 is supported.",
    )
    _pin(review["dataset"], "dataset_review.dataset")
    for name in ("source", "canonical"):
        _digest(review[name], "dataset_review." + name)
    if policy is not None and "policy" in review and policy != review["policy"]:
        raise HubError(
            "ADMISSION_POLICY",
            "Choose one explicit policy; argument and embedded policies differ.",
            "policy",
            "Remove one policy source or make both identical.",
        )
    effective = _policy(policy if policy is not None else review.get("policy", DEFAULT_POLICY))
    expected = _strings(review["expected_components"], "dataset_review.expected_components")
    decomposition = review["decomposition"]
    fields(decomposition, {"status", "evidence"}, {"status", "evidence"}, "decomposition")
    _value(
        isinstance(decomposition["status"], str)
        and decomposition["status"] in {"complete", "partial", "unknown"},
        "decomposition.status",
        "Use complete, partial or unknown.",
    )
    decomposition_evidence = _evidence(decomposition["evidence"], "decomposition.evidence")
    reasons = []
    if not expected:
        reasons.append("component_inventory_missing")
    if decomposition["status"] != "complete" or not decomposition_evidence:
        reasons.append("decomposition_not_established")
    signoff = review["human_signoff"]
    signed = False
    if signoff is not None:
        fields(signoff, {"reviewer", "evidence"}, {"reviewer", "evidence"}, "human_signoff")
        _text(signoff["reviewer"], "human_signoff.reviewer")
        signed = _evidence(signoff["evidence"], "human_signoff.evidence")
    override = review["experiment_override"]
    overridden = False
    if override is not None:
        fields(
            override,
            {"owner", "reason", "evidence"},
            {"owner", "reason", "evidence"},
            "experiment_override",
        )
        _text(override["owner"], "experiment_override.owner")
        _text(override["reason"], "experiment_override.reason")
        overridden = _evidence(override["evidence"], "experiment_override.evidence")
    components = []
    for index, component in enumerate(_list(review["components"], "components")):
        where = f"components[{index}]"
        required = {"id", "dataset", "licenses", "llama_derived", "strata", "reviews"}
        fields(component, required, required, where)
        _text(component["id"], where + ".id")
        _pin(component["dataset"], where + ".dataset")
        _value(
            component["llama_derived"] is None or type(component["llama_derived"]) is bool,
            where + ".llama_derived",
            "Use true, false or null for unresolved model lineage.",
        )
        findings = []
        licenses = _list(component["licenses"], where + ".licenses")
        if not licenses:
            findings.append("license_unknown")
        for item in licenses:
            fields(item, {"id", "evidence"}, {"id", "evidence"}, where + ".licenses")
            _text(item["id"], where + ".licenses.id")
            if item["id"] not in effective["allowlisted_licenses"]:
                findings.append("license_not_allowlisted:" + item["id"])
            if "llama" in item["id"].casefold():
                findings.append("llama_license")
            if not _evidence(item["evidence"], where + ".licenses.evidence"):
                findings.append("license_evidence_missing:" + item["id"])
        if component["llama_derived"] is not False:
            findings.append(
                "llama_derived" if component["llama_derived"] is True else "model_lineage_unknown"
            )
        license_ok = not findings
        if not license_ok and overridden:
            findings.append("license_experiment_override")
        strata = [
            _stratum(item, where + ".strata")
            for item in _list(component["strata"], where + ".strata")
        ]
        _value(
            len(set(strata)) == len(strata),
            where + ".strata",
            "Expected group/language pairs must be unique.",
        )
        reviews = [
            _review(item, effective, where + ".reviews")
            for item in _list(component["reviews"], where + ".reviews")
        ]
        covered = {(item["group"], item["language"]) for item in reviews}
        coverage_ok = bool(strata) and set(strata) == covered
        if not coverage_ok:
            findings.append("representative_coverage_incomplete")
        quality_experiment = coverage_ok and all(item["eligible_experiment"] for item in reviews)
        quality_final = quality_experiment and all(item["final_candidate"] for item in reviews)
        if not quality_experiment:
            findings.append("quality_not_admitted")
        elif not quality_final:
            findings.append("quality_experiment_only")
        components.append(
            {
                "id": component["id"],
                "dataset": component["dataset"],
                "eligible_experiment": (license_ok or overridden) and quality_experiment,
                "final_candidate": license_ok and quality_final,
                "license_status": "allowlisted"
                if license_ok
                else "experiment_override"
                if overridden
                else "blocked",
                "quality_status": "accepted"
                if quality_final
                else "experiment_only"
                if quality_experiment
                else "blocked",
                "expected_strata": len(strata),
                "reviewed_strata": len(covered),
                "reviews": reviews,
                "reasons": sorted(set(findings)),
            }
        )
    actual = [component["id"] for component in components]
    _value(len(set(actual)) == len(actual), "components", "Component IDs must be unique.")
    if set(expected) - set(actual):
        reasons.append("components_missing:" + ",".join(sorted(set(expected) - set(actual))))
    if set(actual) - set(expected):
        reasons.append("components_unexpected:" + ",".join(sorted(set(actual) - set(expected))))
    complete = bool(components) and not reasons
    experiment = complete and all(component["eligible_experiment"] for component in components)
    final = (
        complete
        and signed
        and override is None
        and all(component["final_candidate"] for component in components)
    )
    if not signed:
        reasons.append("human_signoff_missing")
    if override is not None and not overridden:
        reasons.append("experiment_override_evidence_missing")
    if overridden:
        reasons.append("experiment_override_active")
    for component in components:
        reasons.extend(component["id"] + ":" + item for item in component["reasons"])
    return {
        "schema_version": 1,
        "dataset": review["dataset"],
        "source": review["source"],
        "canonical": review["canonical"],
        "policy": effective,
        "policy_digest": digest(effective),
        "review_digest": digest(review),
        "eligible_experiment": experiment,
        "final_candidate": final,
        "expected_components": list(expected),
        "components": components,
        "reasons": sorted(set(reasons)),
        "qualification": "Attested dataset admission policy only; evidence pins require independent access and review. This does not authenticate reviewers, verify legal rights, qualify real training or approve a release.",
    }


REVIEW_SCHEMA = {
    "schema_version": 1,
    "dataset": "example/reviewed-source@" + "a" * 40 + "/default/train",
    "source": "sha256:" + "0" * 64,
    "canonical": "sha256:" + "1" * 64,
    "expected_components": ["example-component"],
    "decomposition": {"status": "unknown", "evidence": None},
    "components": [
        {
            "id": "example-component",
            "dataset": "example/reviewed-source@" + "a" * 40 + "/default/train",
            "licenses": [{"id": "UNKNOWN", "evidence": None}],
            "llama_derived": None,
            "strata": [{"group": "conversation", "language": "en"}],
            "reviews": [
                {
                    "group": "conversation",
                    "language": "en",
                    "sample_rows": 0,
                    "sample": None,
                    "evidence": None,
                    "reviewer": "Assign an independent reviewer",
                    "model": "claude-opus-5-5",
                    "simulation": True,
                    "disposition": "unknown",
                    "findings": "Representative source review has not been performed.",
                    "checks": {
                        risk: {"status": "unknown", "reason": "Review pending."}
                        for risk in sorted(RISKS)
                    },
                }
            ],
        }
    ],
    "human_signoff": None,
    "experiment_override": None,
}
