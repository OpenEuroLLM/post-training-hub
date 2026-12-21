"""Two numerical views of one complete eight-rank native parity capture."""

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from qualification.prime_rl.parity import check, collect, replicated_receipts


POLICY = "rank_replicated_cases_v1"
PHASES = ("fixed", "reloaded", "rollout")


def assignments(plan):
    """Require the declared four-case population and actual eight-rank layout."""
    cohort = plan.get("cohort")
    check.need(isinstance(cohort, dict), "Replicated collection requires an explicit cohort")
    check.fields(cohort, ("policy", "unique_case_count", "replicas", "rank_assignments"), "cohort")
    check.need(set(plan["phases"]) == set(PHASES), "Require all three native phases")
    cases = [row["case_id"] for row in plan["phases"]["fixed"]["probes"]]
    check.need(len(cases) == len(set(cases)) == 4
               and all(isinstance(case, str) and case for case in cases),
               "Require four distinct original cases")
    expected = [{"rank": rank, "case_id": cases[rank % 4], "replica": rank // 4,
                 "trainer_task": rank // 4, "local_rank": rank % 4} for rank in range(8)]
    check.need(cohort == {"policy": POLICY, "unique_case_count": 4, "replicas": 2,
                          "rank_assignments": expected}
               and type(cohort["unique_case_count"]) is type(cohort["replicas"]) is int
               and all(type(row[key]) is int for row in cohort["rank_assignments"]
                       for key in ("rank", "replica", "trainer_task", "local_rank")),
               "Cohort differs from rank_replicated_cases_v1")
    check.need(plan["trainer_ranks"] == list(range(8)) and plan["sampler_worker_ranks"] == [0],
               "Replicated collection requires all eight trainer ranks and one sampler")
    trainer = plan["runtime"]["trainer"]
    check.need(trainer["engine_ids"] == [f"trainer-{rank}" for rank in range(8)]
               and trainer["effective_config"]["distributed_layout"] == {"processes": 8, "nodes": 2},
               "Actual trainer runtime must retain eight ranks on two nodes")
    check.need(plan["runtime"]["sampler"]["engine_ids"] == ["sampler-0"]
               and plan["runtime"]["sampler"]["effective_config"]["distributed_layout"]
               == {"processes": 1, "nodes": 1}, "Actual sampler runtime differs")
    check.need(all([row["case_id"] for row in plan["phases"][phase]["probes"]] == cases
                   for phase in PHASES), "Original case population/order changed between phases")
    return expected


def project_phase(plan, phase, trainer, sampler, probes):
    """Keep actual receipts intact; derive labelled inputs for the unchanged checker."""
    rows = assignments(plan)
    spec = plan["phases"][phase]
    for role, capture in (("trainer", trainer), ("sampler", sampler)):
        check.fields(capture, ("schema_version", "kind", "role", "mode", "simulation", "alignment",
                               "identity", "runtime", "load_acknowledgments", "records"), role)
        check.need(capture["runtime"] == plan["runtime"][role]
                   and capture["simulation"] == plan["simulation"],
                   "Numerical inputs differ from the complete native runtime")
        check.need(capture["identity"]["checkpoint"]
                   == check.digest(plan["checkpoints"][spec["checkpoint"]]["files"])
                   and capture["identity"]["policy_version"] == spec["policy_version"]
                   and capture["identity"]["tokenizer"] == plan["tokenizer"]
                   and capture["identity"]["chat_template"] == plan["chat_template"]
                   and capture["mode"] == spec["mode"], "Phase input identity differs from the native plan")
    check.validate(sampler, "sampler")
    check.need([row["case_id"] for row in sampler["records"]] == [row["case_id"] for row in rows[:4]],
               "Sampler must retain four unique original requests in order")
    expected = {f"trainer-{row['rank']}": row["case_id"] for row in rows}
    records = trainer["records"]
    check.need(len(records) == 8 and len({row["engine_id"] for row in records}) == 8
               and {row["engine_id"]: row["case_id"] for row in records} == expected,
               "Missing, duplicate or misassigned trainer case/rank")
    acks = trainer["load_acknowledgments"]
    check.need(len(acks) == 8 and {row["engine_id"] for row in acks} == set(expected),
               "Missing or duplicate native trainer load acknowledgments")
    check.need([row["case_id"] for row in probes["cases"]] == [row["case_id"] for row in rows[:4]],
               "Comparison population must remain four unique cases")
    output = []
    for replica in range(2):
        engines = [f"trainer-{row['rank']}" for row in rows if row["replica"] == replica]
        view = copy.deepcopy(trainer)
        view["records"] = [row for row in view["records"] if row["engine_id"] in engines]
        view["load_acknowledgments"] = [row for row in view["load_acknowledgments"] if row["engine_id"] in engines]
        view["runtime"]["engine_ids"] = engines
        view["runtime"]["effective_config"]["capture_view"] = {
            "kind": "derived_replica_numerical_view", "policy": POLICY, "replica": replica,
            "actual_runtime_sha256": check.digest(trainer["runtime"]),
            "actual_engine_ids": trainer["runtime"]["engine_ids"], "selected_engine_ids": engines,
            "unique_case_count": 4, "actual_world_size": 8,
        }
        limits = spec["tolerance"]
        check.need(limits["review_reference"].strip(), "Reviewed original tolerances required")
        tolerance = {"schema_version": 1, "kind": "prime_rl_parity_tolerance",
                     "scope": check.scope_of(view, sampler, probes),
                     **{key: limits[key] for key in ("limits", "min_cases", "min_tokens_per_case", "logprob_floor")},
                     "rationale": limits["rationale"] + " Review: " + limits["review_reference"]}
        report = check.compare(view, sampler, probes, tolerance)
        output.append({"replica": replica, "trainer": view, "sampler": copy.deepcopy(sampler),
                       "probes": copy.deepcopy(probes), "tolerance": tolerance, "report": report})
    return output


def summarize(plan, phase_views, replica_reports, receipt_report):
    """Require both independent verdicts; report paired ranges without pooling replicas."""
    rows = assignments(plan)
    check.need(set(phase_views) == set(PHASES) and set(replica_reports) == {0, 1},
               "Both replicas and every phase require checked results")
    ranges = {}
    for phase in PHASES:
        views = phase_views[phase]
        check.need([view["replica"] for view in views] == [0, 1], "Replica result order differs")
        tokens = [{(row["case_id"], row["token_index"]): row for row in view["report"]["token_deltas"]}
                  for view in views]
        check.need(set(tokens[0]) == set(tokens[1]), "Replica comparison tokens differ")
        ranges[phase] = [{"case_id": case, "token_index": index,
                          "trainer_ranks": [row["rank"] for row in rows if row["case_id"] == case],
                          "delta_by_replica": [token[(case, index)]["delta_logprob"] for token in tokens],
                          "delta_range": [min(token[(case, index)]["delta_logprob"] for token in tokens),
                                          max(token[(case, index)]["delta_logprob"] for token in tokens)]}
                         for case, index in sorted(tokens[0])]
    return {"schema_version": 1, "kind": "prime_rl_replicated_parity_report", "policy": POLICY,
            "status": "passed" if all(row["status"] == "passed" for row in replica_reports.values()) else "failed",
            "simulation": plan["simulation"], "unique_case_count": 4,
            "trainer_observations_per_phase": 8, "sampler_requests_per_phase": 4,
            "actual_runtime": copy.deepcopy(plan["runtime"]), "native_receipt_validation": receipt_report,
            "replicas": {str(replica): report for replica, report in replica_reports.items()},
            "paired_token_ranges": ranges,
            "aggregation": "Each four-case replica must pass independently. No averaged scores or pooled eight-case population.",
            "qualification": False, "release_eligible": False}


def numerical_artifacts(plan, phase_inputs, receipt_report):
    """Build two separately checked numerical bundles from already validated inputs."""
    check.need(set(phase_inputs) == set(PHASES), "Every native phase is required before projection")
    phase_views = {phase: project_phase(plan, phase, **phase_inputs[phase]) for phase in PHASES}
    artifacts, reports = {}, {}
    for replica in range(2):
        bundle = {"schema_version": 1, "kind": "prime_rl_environment_parity", "profile": plan["profile"],
                  "pairs": {}, "reload": {"before": "fixed", "after": "reloaded"}}
        for phase in PHASES:
            view = phase_views[phase][replica]
            bundle["pairs"][phase] = {}
            for name in ("trainer", "sampler", "probes", "tolerance"):
                filename = f"{phase}-{name}.json"
                bundle["pairs"][phase][name] = filename
                artifacts[f"replica-{replica}/{filename}"] = view[name]
        artifacts[f"replica-{replica}/bundle.json"] = bundle
    # The unchanged checker owns reload/rollout checks and hashes the exact bytes
    # that will be written to the output bundle, including their original limits.
    with TemporaryDirectory(prefix="replicated-parity-") as directory:
        write_artifacts(Path(directory), artifacts)
        for replica in range(2):
            reports[replica] = check.bundle_report(Path(directory) / f"replica-{replica}/bundle.json")
            artifacts[f"replica-{replica}/report.json"] = reports[replica]
    artifacts["report.json"] = summarize(plan, phase_views, reports, receipt_report)
    artifacts["native-receipts.json"] = receipt_report
    return artifacts


def write_artifacts(root, artifacts):
    for name, value in artifacts.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def assemble(plan, capture_root, *, collection_manifest, collection_manifest_sha256, native_source):
    """Authenticate the full actual run before extracting either numerical replica."""
    check.need(type(plan["schema_version"]) is int and plan["schema_version"] == 1
               and plan["kind"] == "prime_rl_parity_plan" and type(plan["simulation"]) is bool,
               "Unsupported native capture plan")
    assignments(plan)
    gate_args = {"collection_manifest": collection_manifest, "collection_manifest_sha256": collection_manifest_sha256,
                 "native_source": native_source}
    receipt_report = replicated_receipts.validate(plan, capture_root, **gate_args)
    inputs, sampler_journals = {}, []
    for phase in PHASES:
        captures, probes, srows = collect.phase_inputs(plan, Path(capture_root) / "journals", phase)
        inputs[phase] = {**captures, "probes": probes}
        sampler_journals.append(srows)
    collect.sampler_continuity(plan, sampler_journals)
    artifacts = numerical_artifacts(plan, inputs, receipt_report)
    # Detect changed evidence/source after every reader has finished.
    replicated_receipts.authenticate(plan, capture_root, collection_manifest,
                                     collection_manifest_sha256, native_source)
    return artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture_root", type=Path)
    parser.add_argument("--collection-manifest", type=Path, required=True)
    parser.add_argument("--collection-manifest-sha256", required=True)
    parser.add_argument("--native-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        plan, _ = check.read_json(args.capture_root / "plan.json")
        artifacts = assemble(plan, args.capture_root, collection_manifest=args.collection_manifest,
                             collection_manifest_sha256=args.collection_manifest_sha256, native_source=args.native_source)
        check.need(not args.output.resolve().is_relative_to(args.collection_manifest.resolve().parent),
                   "Derived outputs must remain outside the immutable collection")
        args.output.mkdir(parents=True, exist_ok=False)
        write_artifacts(args.output, artifacts)
        status = artifacts["report.json"]["status"]
        print(json.dumps({"status": status, "report": str(args.output / "report.json"), "simulation": plan["simulation"]}))
        return 0 if status == "passed" else 1
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration, ImportError, OverflowError) as error:
        print(json.dumps({"status": "invalid", "error": str(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
