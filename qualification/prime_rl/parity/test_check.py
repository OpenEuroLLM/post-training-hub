"""Fault campaigns for capture identity, transport, numerical tails and async updates."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

from qualification.prime_rl.parity import check


def h(text):
    return check.digest(text)


def fixture(mode="fixed_score"):
    scoring = {"normalization": "full_vocabulary", "temperatures": [1.0] * 4,
               "resolved_processors": deepcopy(check.UNWARPED)}
    generation = None if mode == "fixed_score" else {"temperature": 1.0,
        "resolved_processors": deepcopy(check.UNWARPED), "request_receipt": h("synthetic request")}
    context = {"forward_checkpoint": h("checkpoint"), "version_start": 4, "version_end": 4,
               "ack_sequence": 3, "sequence_start": 5, "sequence_end": 6}
    common = {"case_id": "prompt-0/sample-0", "engine_id": "worker-0", "token_ids": [1, 2, 3, 4],
              "position_ids": [0, 1, 2, 3], "scoring": scoring, "generation": generation,
              "weight_context": context, "logprobs": [None, -.2, -.5, -1.0]}
    trainer_row = {**deepcopy(common), "loss_mask": [False, True, True, True],
                   "sampling_logprobs": [None, -.2, -.5, -1.0], "sampling_logprob_cast": "float64"}
    sampler_row = {**deepcopy(common), "scored_mask": [False, True, True, True],
                   "logprob_path": "prompt" if mode == "fixed_score" else "sample"}
    identity = {"checkpoint": h("checkpoint"), "tokenizer": h("tokenizer"), "chat_template": h("template"),
                "inputs": check.input_digest([trainer_row]), "policy_version": 4}
    captures = []
    for role, row in (("trainer", trainer_row), ("sampler", sampler_row)):
        runtime = {"environment_manifest": h("CPU test fixture"), "producer_revision": "a" * 40,
                   "capture_code": h("explicit fixture"), "site": "cpu-fixture", "container": h("fixture runtime"), "engine": "synthetic-" + role,
                   "effective_config": {key: None for key in check.EFFECTIVE_FIELDS}, "engine_ids": ["worker-0"]}
        runtime["effective_config"].update(dtype="float64", attention_backend="synthetic", logprob_kernel="synthetic",
            hardware={"kind": "cpu-fixture"}, distributed_layout={"processes": 1}, tp_size=1)
        captures.append({"schema_version": 1, "kind": "prime_rl_parity_capture", "role": role,
            "mode": mode, "simulation": True, "alignment": check.ALIGNMENT,
            "identity": deepcopy(identity), "runtime": runtime, "records": [row],
            "load_acknowledgments": [{"engine_id": "worker-0", "requested_checkpoint": h("checkpoint"),
                "loaded_checkpoint": h("checkpoint"), "policy_version": 4,
                "cache_policy_version": 4 if role == "sampler" else None, "sequence": 3, "receipt": h(role + " fixture ack")}]})
    probes = {"schema_version": 1, "kind": "prime_rl_parity_probes", "cases": [{
        "case_id": common["case_id"], "loss_mask": trainer_row["loss_mask"].copy(),
        "comparison_mask": trainer_row["loss_mask"].copy()}]}
    tolerance = {"schema_version": 1, "kind": "prime_rl_parity_tolerance",
        "scope": check.scope_of(*captures, probes), "limits": {"mean_abs_delta": 0.01,
            "p99_abs_delta": 0.02, "max_abs_delta": 0.02, check.k3_name(mode): 0.001},
        "min_cases": 1, "min_tokens_per_case": 3, "logprob_floor": -100,
        "rationale": "Synthetic arithmetic fixture only. These are not recommended runtime tolerances."}
    # Detach the reviewed scope: later producer mutations must not update it.
    return *captures, probes, deepcopy(tolerance)


def reseal(capture):
    capture["identity"]["inputs"] = check.input_digest(capture["records"])


def test_fixed_score_and_rollout_have_distinct_claims_and_metrics():
    for mode in ("fixed_score", "rollout"):
        inputs = fixture(mode)
        result = check.compare(*inputs)
        assert result["status"] == "passed" and result["simulation"] is True
        assert result["evidence_scope"] == "Synthetic lineage; actual execution requires separate evidence"
        assert result["metrics"][check.k3_name(mode)] == 0
        assert result["metrics"]["importance_ratio_mean"] == 1
        assert result["metrics"]["importance_ratio_population_std"] == 0
        assert result["metrics"]["tokens"] == 3
        assert len(result["token_deltas"]) == 3
        assert result["transport"] == "exact_after_declared_cast"
        assert result["tolerance_preregistration"] == "not_verified"


def test_numerical_failure_exposes_tail_bias_and_case_failure():
    trainer, sampler, probes, tolerance = fixture()
    trainer["records"][0]["logprobs"][-1] = -.5
    report = check.compare(trainer, sampler, probes, tolerance)
    assert report["status"] == "failed"
    assert report["metrics"]["max_abs_delta"] == report["metrics"]["p99_abs_delta"] == .5
    assert report["metrics"]["signed_mean_delta"] == pytest.approx(.5 / 3)
    assert report["metrics"]["importance_ratio_max"] > 1
    assert {row["group"] for row in report["failures"]} == {"all", "prompt-0/sample-0", "worker-0 / worker-0"}


@pytest.mark.parametrize("path,value", [
    (("schema_version",), True), (("kind",), "other"), (("role",), "sampler"),
    (("mode",), "teacher_only"), (("simulation",), "false"), (("alignment",), "next-token"),
    (("identity", "tokenizer"), "missing-hash"), (("identity", "policy_version"), True),
    (("runtime", "environment_manifest"), None), (("runtime", "producer_revision"), "main"),
    (("runtime", "engine"), ""), (("runtime", "effective_config"), {}),
    (("runtime", "engine_ids"), []), (("runtime", "engine_ids"), ["worker-0", "worker-0"]),
    (("load_acknowledgments",), []),
    (("load_acknowledgments", 0, "engine_id"), "other"),
    (("load_acknowledgments", 0, "loaded_checkpoint"), h("stale")),
    (("load_acknowledgments", 0, "policy_version"), 3),
    (("load_acknowledgments", 0, "cache_policy_version"), 4),
    (("records",), []), (("records", 0, "case_id"), ""),
    (("records", 0, "engine_id"), "missing"),
    (("records", 0, "weight_context", "forward_checkpoint"), h("stale-forward")),
    (("records", 0, "weight_context", "version_end"), 5),
    (("records", 0, "weight_context", "ack_sequence"), 2),
    (("records", 0, "weight_context", "sequence_start"), 2),
    (("records", 0, "token_ids"), [True, 1]), (("records", 0, "position_ids"), [0, 2, 3, 4]),
    (("records", 0, "loss_mask"), [0, 1, 1, 1]),
    (("records", 0, "logprobs"), [None, -.2]),
    (("records", 0, "logprobs", 0), float("nan")),
    (("records", 0, "logprobs", 1), None), (("records", 0, "logprobs", 1), float("inf")),
    (("records", 0, "logprobs", 1), .1),
    (("records", 0, "sampling_logprob_cast"), "bf16"),
    (("records", 0, "scoring", "normalization"), "top-k-support"),
    (("records", 0, "scoring", "resolved_processors", "top_k"), 20),
    (("records", 0, "scoring", "resolved_processors", "min_tokens"), 2),
    (("records", 0, "scoring", "temperatures"), [0] * 4),
    (("records", 0, "scoring", "temperatures"), [2] * 4),
])
def test_structural_faults_fail_closed(path, value):
    inputs = fixture()
    target = inputs[0]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(check.ParityError):
        check.compare(*inputs)


@pytest.mark.parametrize("key", ["checkpoint", "tokenizer", "chat_template", "inputs"])
def test_stale_identity_cannot_be_hidden_by_matching_logprobs(key):
    trainer, sampler, probes, tolerance = fixture()
    trainer["identity"][key] = h("different")
    with pytest.raises(check.ParityError):
        check.compare(trainer, sampler, probes, tolerance)


@pytest.mark.parametrize("fault", ["stale_cache", "prompt_for_rollout", "sampler_null", "transport", "inputs_pin", "loss_mask", "missing_case", "duplicates", "floor"])
def test_sampler_transport_and_mask_faults(fault):
    trainer, sampler, probes, tolerance = fixture("rollout")
    if fault == "stale_cache":
        sampler["load_acknowledgments"][0]["cache_policy_version"] = 3
    elif fault == "prompt_for_rollout":
        sampler["records"][0]["logprob_path"] = "prompt"
    elif fault == "sampler_null":
        sampler["records"][0]["logprobs"][1] = None
    elif fault == "transport":
        trainer["records"][0]["sampling_logprobs"][1] = -.21
    elif fault == "inputs_pin":
        sampler["records"][0]["token_ids"][1] = 99
    elif fault == "loss_mask":
        trainer["records"][0]["loss_mask"][1] = False
    elif fault == "missing_case":
        probes["cases"][0]["case_id"] = "missing"
        tolerance["scope"] = check.scope_of(trainer, sampler, probes)
    elif fault == "duplicates":
        sampler["records"].append(deepcopy(sampler["records"][0]))
    else:
        trainer["records"][0]["logprobs"][1] = -101
    with pytest.raises(check.ParityError):
        check.compare(trainer, sampler, probes, tolerance)


@pytest.mark.parametrize("fault", ["temperature", "top_p", "repetition_penalty", "guided", "receipt"])
def test_resolved_actual_rollout_parameters_are_required(fault):
    inputs = fixture("rollout")
    row = inputs[1]["records"][0]
    if fault == "temperature":
        row["generation"]["temperature"] = .8
    elif fault == "receipt":
        row["generation"]["request_receipt"] = None
    else:
        key, value = {"top_p": ("top_p", .9), "repetition_penalty": ("repetition_penalty", 1.1), "guided": ("guided_decoding", "json")}[fault]
        row["generation"]["resolved_processors"][key] = value
    with pytest.raises(check.ParityError):
        check.compare(*inputs)


def test_updated_checkpoint_needs_new_ack_forward_context_and_scope():
    trainer, sampler, probes, tolerance = fixture()
    for capture in (trainer, sampler):
        capture["identity"].update(checkpoint=h("updated"), policy_version=5)
    with pytest.raises(check.ParityError, match="acknowledgment"):
        check.compare(trainer, sampler, probes, tolerance)
    for capture in (trainer, sampler):
        for ack in capture["load_acknowledgments"]:
            ack.update(requested_checkpoint=h("updated"), loaded_checkpoint=h("updated"), policy_version=5,
                       cache_policy_version=5 if capture["role"] == "sampler" else None, sequence=7, receipt=h("new ack"))
    with pytest.raises(check.ParityError, match="in-flight"):
        check.compare(trainer, sampler, probes, tolerance)
    for capture in (trainer, sampler):
        capture["records"][0]["weight_context"].update(forward_checkpoint=h("updated"), version_start=5,
            version_end=5, ack_sequence=7, sequence_start=8, sequence_end=9)
    with pytest.raises(check.ParityError, match="Tolerance scope"):
        check.compare(trainer, sampler, probes, tolerance)
    tolerance["scope"] = check.scope_of(trainer, sampler, probes)
    assert check.compare(trainer, sampler, probes, tolerance)["status"] == "passed"


def test_float32_transport_is_exact_after_declared_cast():
    trainer, sampler, probes, tolerance = fixture()
    row = trainer["records"][0]
    row["sampling_logprob_cast"] = "float32"
    row["sampling_logprobs"] = [None, *[check.float32(x) for x in sampler["records"][0]["logprobs"][1:]]]
    assert check.compare(trainer, sampler, probes, tolerance)["status"] == "passed"


@pytest.mark.parametrize("path,value", [
    (("schema_version",), 2), (("rationale",), ""), (("limits", "max_abs_delta"), float("nan")),
    (("min_cases",), 0), (("min_cases",), 2), (("min_tokens_per_case",), 4),
    (("logprob_floor",), 0), (("scope",), {}),
])
def test_explicit_tolerance_and_coverage_faults(path, value):
    inputs = fixture()
    target = inputs[3]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(check.ParityError):
        check.compare(*inputs)


@pytest.mark.parametrize("delta", [1000, -1000])
def test_extreme_differences_do_not_produce_nonfinite_success(delta):
    trainer, sampler, probes, tolerance = fixture()
    a, b = (-1., -1001.) if delta > 0 else (-1001., -1.)
    trainer["records"][0]["logprobs"][1] = a
    sampler["records"][0]["logprobs"][1] = trainer["records"][0]["sampling_logprobs"][1] = b
    tolerance["logprob_floor"] = -2000
    with pytest.raises(check.ParityError, match="overflow|underflow"):
        check.compare(trainer, sampler, probes, tolerance)


def advance(inputs):
    trainer, sampler, probes, tolerance = inputs
    for capture in (trainer, sampler):
        capture["identity"].update(checkpoint=h("updated"), policy_version=5)
        for ack in capture["load_acknowledgments"]:
            ack.update(requested_checkpoint=h("updated"), loaded_checkpoint=h("updated"), policy_version=5,
                cache_policy_version=5 if capture["role"] == "sampler" else None, sequence=7,
                receipt=h(capture["role"] + " new ack"))
        capture["records"][0]["weight_context"].update(forward_checkpoint=h("updated"), version_start=5,
            version_end=5, ack_sequence=7, sequence_start=8, sequence_end=9)
        capture["records"][0]["logprobs"][1:] = [-.3, -.6, -1.1]
    trainer["records"][0]["sampling_logprobs"] = sampler["records"][0]["logprobs"].copy()
    tolerance["scope"] = deepcopy(check.scope_of(trainer, sampler, probes))
    return inputs


def environment_fixture():
    return {"fixed": fixture(), "reloaded": advance(fixture()), "rollout": advance(fixture("rollout"))}


def write_bundle(root, pairs):
    references = {}
    for name, inputs in pairs.items():
        references[name] = {}
        for key, value in zip(("trainer", "sampler", "probes", "tolerance"), inputs, strict=True):
            relative = name + "-" + key + ".json"
            (root / relative).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
            references[name][key] = relative
    path = root / "bundle.json"
    path.write_text(json.dumps({"schema_version": 1, "kind": "prime_rl_environment_parity",
        "profile": "smoke", "pairs": references, "reload": {"before": "fixed", "after": "reloaded"}}, indent=2) + "\n")
    return path


@pytest.mark.parametrize("state", ["passed", "failed", "invalid", "missing", "duplicate-json"])
def test_cli_writes_truthful_reproducible_report_and_never_overwrites(tmp_path, state):
    pairs = environment_fixture()
    inputs = pairs["fixed"]
    if state == "failed":
        inputs[0]["records"][0]["logprobs"][-1] = -.5
    if state == "invalid":
        inputs[0]["alignment"] = "wrong"
    bundle = write_bundle(tmp_path, pairs)
    if state == "missing":
        (tmp_path / "fixed-trainer.json").unlink()
    if state == "duplicate-json":
        (tmp_path / "fixed-trainer.json").write_text('{"schema_version":1,"schema_version":1}')
    output = tmp_path / "report.json"
    code = check.main([str(bundle), "--output", str(output)])
    report = json.loads(output.read_text())
    assert code == {"passed": 0, "failed": 1}.get(state, 2)
    assert report["status"] == (state if state in ("passed", "failed") else "invalid")
    if state == "passed":
        assert len(report["pairs"]["fixed"]["input_pins"]) == 4
        assert report["reload"]["changed_score_tokens"] == 3
        result = subprocess.run([sys.executable, str(Path(check.__file__)), str(bundle),
                                 "--output", str(tmp_path / "second.json")], capture_output=True)
        assert result.returncode == 0
        assert output.read_bytes() == (tmp_path / "second.json").read_bytes()
    with pytest.raises(FileExistsError):
        check.main([str(bundle), "--output", str(output)])


@pytest.mark.parametrize("fault", ["no_rollout", "no_changed_scores", "same_checkpoint", "old_receipt", "runtime_change", "tokens_change", "mask_change", "rollout_old_policy"])
def test_environment_reload_probe_catches_unqualified_updates(tmp_path, fault):
    pairs = environment_fixture()
    if fault == "no_rollout":
        del pairs["rollout"]
    elif fault == "same_checkpoint":
        pairs["reloaded"] = fixture()
    elif fault == "old_receipt":
        for role in (0, 1):
            pairs["reloaded"][role]["load_acknowledgments"][0]["receipt"] = pairs["fixed"][role]["load_acknowledgments"][0]["receipt"]
    elif fault == "no_changed_scores":
        for role in (0, 1):
            pairs["reloaded"][role]["records"][0]["logprobs"] = pairs["fixed"][role]["records"][0]["logprobs"].copy()
        pairs["reloaded"][0]["records"][0]["sampling_logprobs"] = pairs["fixed"][0]["records"][0]["sampling_logprobs"].copy()
    elif fault == "runtime_change":
        pairs["reloaded"][0]["runtime"]["effective_config"]["tp_size"] = 2
    elif fault == "tokens_change":
        for role in (0, 1):
            pairs["reloaded"][role]["records"][0]["token_ids"][1] = 99
            reseal(pairs["reloaded"][role])
    elif fault == "mask_change":
        pairs["reloaded"][2]["cases"][0]["comparison_mask"][1] = False
        pairs["reloaded"][3]["min_tokens_per_case"] = 2
    else:
        pairs["rollout"] = fixture("rollout")
    for captures in pairs.values():
        captures[3]["scope"] = deepcopy(check.scope_of(*captures[:3]))
    with pytest.raises(check.ParityError):
        check.bundle_report(write_bundle(tmp_path, pairs))


@pytest.mark.parametrize("key,value", [
    ("profile", "unknown"), ("pairs", {}), ("reload", {"before": "fixed", "after": "fixed"}),
])
def test_bundle_contract_rejects_ambiguous_or_incomplete_work(tmp_path, key, value):
    path = write_bundle(tmp_path, environment_fixture())
    bundle = json.loads(path.read_text())
    bundle[key] = value
    path.write_text(json.dumps(bundle))
    with pytest.raises(check.ParityError):
        check.bundle_report(path)


@pytest.mark.parametrize("reference", ["/tmp/capture.json", "../outside.json", ""])
def test_bundle_paths_stay_in_its_evidence_directory(tmp_path, reference):
    path = write_bundle(tmp_path, environment_fixture())
    bundle = json.loads(path.read_text())
    bundle["pairs"]["fixed"]["trainer"] = reference
    path.write_text(json.dumps(bundle))
    with pytest.raises(check.ParityError, match="Bundle references"):
        check.bundle_report(path)


def test_prime_bridge_retains_native_arrays_without_importing_generic_mask():
    inputs = fixture()
    row = inputs[0]["records"][0]
    exported = {"token_ids": row["token_ids"], "position_ids": row["position_ids"],
                "loss_mask": row["loss_mask"], "trainer_logprobs": row["logprobs"],
                "inference_logprobs": row["sampling_logprobs"], "is_masked": [True] * 4}
    bridged = check.trainer_record_from_prime_export(exported,
        **{key: row[key] for key in ("case_id", "engine_id", "scoring", "generation", "weight_context", "sampling_logprob_cast")})
    assert bridged == row
    assert "is_masked" not in bridged


def test_executable_entry_point(tmp_path, monkeypatch):
    path = write_bundle(tmp_path, environment_fixture())
    monkeypatch.setattr(sys, "argv", [str(Path(check.__file__)), str(path), "--output", str(tmp_path / "report.json")])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(Path(check.__file__)), run_name="__main__")
    assert result.value.code == 0


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "1e999", "{\"x\":NaN}"])
def test_json_rejects_nonfinite_even_outside_selected_token_fields(tmp_path, raw):
    path = tmp_path / "bad.json"
    path.write_text(raw)
    with pytest.raises(check.ParityError, match="Nonfinite JSON"):
        check.read_json(path)
