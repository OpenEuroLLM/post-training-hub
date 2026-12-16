"""Policy tests use synthetic attestations, never real legal or quality decisions."""

from copy import deepcopy
from pathlib import Path

import pytest

from prelude_hub.admission import DEFAULT_POLICY, REVIEW_SCHEMA, RISKS, assess_admission
from prelude_hub.config import load_config
from prelude_hub.errors import HubError
from prelude_hub.identity import digest


def evidence(name):
    return {"uri": "urn:fixture:" + name, "sha256": digest({"fixture": name})}


def valid_review():
    value = deepcopy(REVIEW_SCHEMA)
    value["decomposition"] = {"status": "complete", "evidence": evidence("decomposition")}
    value["human_signoff"] = {
        "reviewer": "Synthetic human fixture",
        "evidence": evidence("signoff"),
    }
    component = value["components"][0]
    component["llama_derived"] = False
    component["licenses"] = [{"id": "Apache-2.0", "evidence": evidence("license")}]
    review = component["reviews"][0]
    review.update(
        sample_rows=3,
        sample=evidence("sample"),
        evidence=evidence("review"),
        reviewer="Synthetic agent fixture",
        model="claude-opus-5-5",
        simulation=False,
        disposition="accept",
        findings="Fixture evidence only.",
    )
    review["checks"] = {
        risk: {"status": "pass", "reason": "Synthetic fixture result."} for risk in sorted(RISKS)
    }
    review["checks"]["tools"] = {"status": "not_applicable", "reason": "This fixture has no tools."}
    return value


def override():
    return {
        "owner": "Synthetic experiment owner",
        "reason": "Isolated ablation only.",
        "evidence": evidence("override"),
    }


def set_path(value, path, replacement):
    keys = path.split(".")
    target = value
    for key in keys[:-1]:
        target = target[int(key)] if isinstance(target, list) else target[key]
    last = int(keys[-1]) if isinstance(target, list) else keys[-1]
    target[last] = replacement


def test_default_template_records_unknowns_and_policy_example_matches():
    report = assess_admission(REVIEW_SCHEMA)
    assert not report["eligible_experiment"] and not report["final_candidate"]
    assert "decomposition_not_established" in report["reasons"]
    assert report["components"][0]["quality_status"] == "blocked"
    path = Path(__file__).resolve().parents[1] / "examples/policies/dataset-admission-v1.yaml"
    assert load_config(path) == DEFAULT_POLICY


def test_attested_acceptance_is_bound_to_exact_artifacts_and_never_claims_legal_verification():
    value = valid_review()
    before = deepcopy(value)
    result = assess_admission(value)
    assert result["eligible_experiment"] and result["final_candidate"]
    assert result["source"] == value["source"] and result["canonical"] == value["canonical"]
    assert result["review_digest"] == digest(value)
    assert result["policy_digest"] == digest(DEFAULT_POLICY)
    assert result["reasons"] == []
    assert "does not authenticate reviewers" in result["qualification"]
    result["policy"]["allowlisted_licenses"].clear()
    result["expected_components"].clear()
    assert value == before and DEFAULT_POLICY["allowlisted_licenses"]


@pytest.mark.parametrize(
    "license_id,llama",
    [("Unknown-License", False), ("Llama-3", True), ("Apache-2.0", None), ("Apache-2.0", True)],
)
def test_license_or_lineage_exceptions_are_experiment_only(license_id, llama):
    value = valid_review()
    component = value["components"][0]
    component["licenses"][0]["id"] = license_id
    component["llama_derived"] = llama
    assert not assess_admission(value)["eligible_experiment"]
    value["experiment_override"] = override()
    report = assess_admission(value)
    assert report["eligible_experiment"] and not report["final_candidate"]
    assert report["components"][0]["license_status"] == "experiment_override"
    assert "experiment_override_active" in report["reasons"]


def test_llama_flag_blocks_final_even_when_custom_policy_allows_its_license():
    value = valid_review()
    value["components"][0]["llama_derived"] = True
    value["components"][0]["licenses"][0]["id"] = "Llama-3"
    value["policy"] = deepcopy(DEFAULT_POLICY)
    value["policy"]["id"] = "explicit-ablation@2"
    value["policy"]["allowlisted_licenses"].append("Llama-3")
    value["experiment_override"] = override()
    report = assess_admission(value, value["policy"])
    assert report["eligible_experiment"] and not report["final_candidate"]
    assert report["components"][0]["final_candidate"] is False
    assert "example-component:llama_derived" in report["reasons"]
    with pytest.raises(HubError, match="ADMISSION_POLICY"):
        assess_admission(value, DEFAULT_POLICY)
    assert assess_admission(valid_review(), DEFAULT_POLICY)["final_candidate"]


@pytest.mark.parametrize("license_id", ["LicenseRef-Llama-3.3", "Llama-2", "LLAMA-3"])
def test_llama_license_cannot_be_hidden_by_false_lineage_flag_and_custom_allowlist(license_id):
    value = valid_review()
    value["policy"] = deepcopy(DEFAULT_POLICY)
    value["policy"]["id"] = "explicit-license-study@1"
    value["policy"]["allowlisted_licenses"].append(license_id)
    value["components"][0]["licenses"][0]["id"] = license_id
    assert value["components"][0]["llama_derived"] is False
    blocked = assess_admission(value)
    assert not blocked["eligible_experiment"] and not blocked["final_candidate"]
    assert "llama_license" in blocked["components"][0]["reasons"]
    value["experiment_override"] = override()
    experiment = assess_admission(value)
    assert experiment["eligible_experiment"] and not experiment["final_candidate"]


@pytest.mark.parametrize("field,contents", [
    ("allowlisted_licenses", ["CC-BY-NC-4.0"]),
    ("frontier_model_ids", ["gpt-2"]),
    ("allowlisted_licenses", list(reversed(DEFAULT_POLICY["allowlisted_licenses"]))),
])
@pytest.mark.parametrize("embedded", [True, False])
def test_known_policy_identity_cannot_be_reused_for_different_contents(field, contents, embedded):
    policy = deepcopy(DEFAULT_POLICY)
    policy[field] = contents
    review = valid_review()
    if embedded:
        review["policy"] = policy
    with pytest.raises(HubError, match="ADMISSION_POLICY_ID"):
        assess_admission(review, None if embedded else policy)


def test_explicitly_named_custom_policy_preserves_its_own_identity_and_eligibility():
    review = valid_review()
    policy = deepcopy(DEFAULT_POLICY)
    policy.update(id="fixture-restricted-license-study@1", allowlisted_licenses=["CC-BY-NC-4.0"],
                  frontier_model_ids=["gpt-2"])
    review["policy"] = policy
    review["components"][0]["licenses"][0]["id"] = "CC-BY-NC-4.0"
    review["components"][0]["reviews"][0]["model"] = "gpt-2"
    outcome = assess_admission(review)
    assert outcome["eligible_experiment"] and outcome["final_candidate"]
    assert outcome["policy"]["id"] == "fixture-restricted-license-study@1"
    assert outcome["policy_digest"] == digest(policy)
    assert outcome["policy_digest"] != digest(DEFAULT_POLICY)
    # These are policy-relative attestations, not default policy approval.
    assert "does not authenticate reviewers" in outcome["qualification"]


@pytest.mark.parametrize(
    "path,replacement",
    [
        ("components.0.licenses", []),
        ("components.0.licenses.0.evidence", None),
    ],
)
def test_missing_license_evidence_needs_documented_experiment_override(path, replacement):
    value = valid_review()
    set_path(value, path, replacement)
    assert not assess_admission(value)["eligible_experiment"]
    value["experiment_override"] = override()
    assert assess_admission(value)["eligible_experiment"]
    assert not assess_admission(value)["final_candidate"]
    value["experiment_override"]["evidence"] = None
    blocked = assess_admission(value)
    assert not blocked["eligible_experiment"]
    assert "experiment_override_evidence_missing" in blocked["reasons"]


def test_any_declared_override_remains_experiment_scoped_even_if_redundant():
    value = valid_review()
    value["experiment_override"] = override()
    assert not assess_admission(value)["final_candidate"]
    value["experiment_override"]["evidence"] = None
    assert not assess_admission(value)["final_candidate"]


@pytest.mark.parametrize("signoff", [None, {"reviewer": "Fixture", "evidence": None}])
def test_human_signoff_is_a_final_dataset_policy_condition(signoff):
    value = valid_review()
    value["human_signoff"] = signoff
    report = assess_admission(value)
    assert report["eligible_experiment"] and not report["final_candidate"]
    assert "human_signoff_missing" in report["reasons"]


@pytest.mark.parametrize(
    "path,replacement",
    [
        ("expected_components", []),
        ("expected_components", ["example-component", "omitted-component"]),
        ("expected_components", ["different-component"]),
        ("components", []),
        ("decomposition.status", "partial"),
        ("decomposition.status", "unknown"),
        ("decomposition.evidence", None),
    ],
)
def test_aggregate_decomposition_cannot_hide_missing_or_extra_components(path, replacement):
    value = valid_review()
    set_path(value, path, replacement)
    value["experiment_override"] = override()
    result = assess_admission(value)
    assert not result["eligible_experiment"] and not result["final_candidate"]


def test_mixed_components_propagate_the_most_restrictive_eligibility():
    value = valid_review()
    another = deepcopy(value["components"][0])
    another.update(id="second", dataset="example/other@" + "b" * 40 + "/default/train")
    another["licenses"][0]["id"] = "NonAllowlisted"
    value["components"].append(another)
    value["expected_components"].append("second")
    blocked = assess_admission(value)
    assert blocked["components"][0]["final_candidate"]
    assert not blocked["eligible_experiment"] and not blocked["final_candidate"]
    value["experiment_override"] = override()
    allowed = assess_admission(value)
    assert allowed["eligible_experiment"] and not allowed["final_candidate"]


@pytest.mark.parametrize(
    "path,replacement",
    [
        ("components.0.strata", []),
        (
            "components.0.strata",
            [
                {"group": "conversation", "language": "en"},
                {"group": "conversation", "language": "fi"},
            ],
        ),
        ("components.0.reviews", []),
        ("components.0.reviews.0.language", "fi"),
        ("components.0.reviews.0.sample_rows", 0),
        ("components.0.reviews.0.sample", None),
        ("components.0.reviews.0.evidence", None),
        ("components.0.reviews.0.model", "unreviewed-small-model"),
        ("components.0.reviews.0.disposition", "reject"),
        ("components.0.reviews.0.disposition", "unknown"),
        ("components.0.reviews.0.checks", {}),
        ("components.0.reviews.0.checks.correctness.status", "unknown"),
        ("components.0.reviews.0.checks.correctness.status", "fail"),
    ],
)
def test_licensing_override_never_bypasses_missing_or_rejected_quality(path, replacement):
    value = valid_review()
    set_path(value, path, replacement)
    value["experiment_override"] = override()
    result = assess_admission(value)
    assert not result["eligible_experiment"] and not result["final_candidate"]


def test_parallel_per_language_reviews_cover_each_declared_stratum_without_averaging():
    value = valid_review()
    component = value["components"][0]
    component["strata"].append({"group": "conversation", "language": "fi"})
    finnish = deepcopy(component["reviews"][0])
    finnish.update(
        language="fi",
        model="gemini-4-neon",
        reviewer="Other fixture reviewer",
        sample=evidence("fi-sample"),
        evidence=evidence("fi-review"),
    )
    component["reviews"].append(finnish)
    report = assess_admission(value)
    assert report["final_candidate"]
    assert report["components"][0]["reviewed_strata"] == 2
    finnish["disposition"] = "reject"
    assert not assess_admission(value)["eligible_experiment"]


@pytest.mark.parametrize("simulated,failed", [(True, False), (False, False), (False, True)])
def test_explicit_quality_ablation_and_simulation_never_become_final(simulated, failed):
    value = valid_review()
    review = value["components"][0]["reviews"][0]
    review["simulation"] = simulated
    if not simulated:
        review["disposition"] = "experiment_only"
    if failed:
        review["checks"]["correctness"]["status"] = "fail"
    report = assess_admission(value)
    assert report["eligible_experiment"] and not report["final_candidate"]
    assert report["components"][0]["quality_status"] == "experiment_only"


@pytest.mark.parametrize(
    "path,replacement",
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("dataset", "example/data@main/default/train"),
        ("dataset", None),
        ("source", "sha256:short"),
        ("canonical", 4),
        ("expected_components", None),
        ("expected_components", ["same", "same"]),
        ("expected_components", [None]),
        ("decomposition.status", "done"),
        ("decomposition.status", {}),
        ("components", "all"),
        ("components.0.id", ""),
        ("components.0.dataset", "mutable"),
        ("components.0.llama_derived", "false"),
        (
            "components.0.strata",
            [{"group": "g", "language": "en"}, {"group": "g", "language": "en"}],
        ),
        ("components.0.reviews.0.sample_rows", True),
        ("components.0.reviews.0.sample_rows", -1),
        ("components.0.reviews.0.simulation", "yes"),
        ("components.0.reviews.0.disposition", "great"),
        ("components.0.reviews.0.disposition", {}),
        ("components.0.reviews.0.checks.tools.status", "skipped"),
        ("components.0.reviews.0.checks.tools.status", {}),
        ("components.0.reviews.0.checks.tools.reason", ""),
        ("human_signoff.reviewer", " "),
    ],
)
def test_malformed_review_fields_are_actionable(path, replacement):
    value = valid_review()
    set_path(value, path, replacement)
    with pytest.raises(HubError, match="ADMISSION_VALUE|INVALID_FIELDS|INVALID_CONFIG") as failure:
        assess_admission(value)
    assert failure.value.location


def test_duplicate_component_ids_and_unknown_fields_are_rejected():
    value = valid_review()
    value["components"].append(deepcopy(value["components"][0]))
    with pytest.raises(HubError, match="Component IDs must be unique"):
        assess_admission(value)
    value = valid_review()
    value["silently_accepted"] = True
    with pytest.raises(HubError, match="INVALID_FIELDS"):
        assess_admission(value)


@pytest.mark.parametrize(
    "uri",
    [
        "http://example.org/evidence",
        "file:///private/source",
        "/local/path",
        "https://example.org/evidence?token=secret",
        "https://example.org/evidence#fragment",
        "https://user:password@example.org/evidence",
        "https://example.org/has space",
        "https:/missing-host",
        "urn:",
        "https://[broken",
    ],
)
def test_evidence_locations_cannot_hide_credentials_or_mutable_access_tokens(uri):
    value = valid_review()
    value["decomposition"]["evidence"]["uri"] = uri
    with pytest.raises(HubError, match="ADMISSION_VALUE"):
        assess_admission(value)


def test_external_evidence_uri_and_content_digest_are_only_pins_not_fetches():
    value = valid_review()
    value["decomposition"]["evidence"]["uri"] = "https://example.invalid/retained/pinned-object"
    result = assess_admission(value)
    assert result["final_candidate"]  # Attested schema, with no network operation.
    assert "independent access and review" in result["qualification"]


@pytest.mark.parametrize(
    "key,replacement",
    [
        ("schema_version", True),
        ("id", "mutable-name"),
        ("allowlisted_licenses", ["Apache-2.0 OR MIT"]),
        ("allowlisted_licenses", ["MIT", "MIT"]),
        ("frontier_model_ids", [None]),
    ],
)
def test_policy_is_explicit_exact_and_versioned(key, replacement):
    policy = deepcopy(DEFAULT_POLICY)
    policy[key] = replacement
    with pytest.raises(HubError, match="ADMISSION_VALUE"):
        assess_admission(valid_review(), policy)


def test_exact_license_ids_never_guess_spdx_expressions():
    value = valid_review()
    value["components"][0]["licenses"][0]["id"] = "Apache-2.0 OR Llama-3"
    result = assess_admission(value)
    assert not result["eligible_experiment"] and not result["final_candidate"]
    assert "license_not_allowlisted:Apache-2.0 OR Llama-3" in result["components"][0]["reasons"]
