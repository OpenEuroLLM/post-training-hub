"""One approachable entry point for humans and machine-driven workflows."""

import argparse
import json
from pathlib import Path
import shlex
import sys

from .config import load_config, load_mapping
from .composition import SCHEMA as ADAPTER_SCHEMA, load_adapters
from .adapters import describe_adapters
from .errors import HubError
from .execution import Site
from .identity import digest
from .registration import SCHEMAS as REGISTRATION_SCHEMAS
from .materialization import SCHEMA as DATA_SCHEMA, MIX_SCHEMA
from .judging import BUILTINS
from .data_capture import GENERATION_SCHEMA, REPLACEMENT_SCHEMA
from .service import KINDS, Hub, demo, implementation_identity, initialize


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise HubError("USAGE", message, "command", "Run hub --help for commands and examples.")


def parser() -> Parser:
    root = Parser(
        prog="hub",
        description="Prelude Hub — native runs, research campaigns and reviewable evidence.",
        epilog="Start: hub sft check models/prelude/next/sft/baseline/run.yaml\nGlobal options anywhere: --workspace DIR --state DIR --adapters FILE --allocation JOB_ID --json\nGPU setup: hub inspect --schema gpu-adapters; see docs/GPU_WORKFLOW.md",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = root.add_subparsers(dest="command", required=True)
    campaign = commands.add_parser("campaign", help="Check a research plan or prepare a bounded native training handoff")
    campaigns = campaign.add_subparsers(dest="campaign_command", required=True)
    checked_campaign = campaigns.add_parser("check", help="Check authored files, owners, pins and pending work without runtime state")
    checked_campaign.add_argument("path", type=Path)
    prepared_campaign = campaigns.add_parser("prepare", help="Prepare local inputs and native launch files; does not submit or train")
    prepared_campaign.add_argument("path", type=Path)
    prepared_campaign.add_argument("--bindings", type=Path, required=True)
    prepared_campaign.add_argument("--output", type=Path, required=True)
    collected_campaign = campaigns.add_parser("collect", help="Retain native outputs and checkpoint inventories in a new evidence directory")
    collected_campaign.add_argument("path", type=Path, help="Prepared handoff directory")
    collected_campaign.add_argument("--output", type=Path, required=True)
    collected_campaign.add_argument("--execution-receipt", type=Path, help="Optional process result captured by the execution environment")
    collected_eval = campaigns.add_parser("collect-eval", help="Retain bounded oellm-eval reports against an explicit expected-job request")
    collected_eval.add_argument("path", type=Path, help="Native training collection directory")
    collected_eval.add_argument("--checkpoint", required=True)
    collected_eval.add_argument("--attempt", type=Path, required=True)
    collected_eval.add_argument("--request", type=Path, required=True)
    collected_eval.add_argument("--output", type=Path, required=True)
    sft = commands.add_parser("sft", help="Check, prepare or collect an independent native SFT run")
    sft_commands = sft.add_subparsers(dest="sft_command", required=True)
    checked_sft = sft_commands.add_parser("check", help="Check run references and pins without runtime state")
    checked_sft.add_argument("path", type=Path, help="Run directory or standalone run.yaml")
    checked_sft.add_argument("--bindings", type=Path, help="Optional existing bindings for selected-site coverage advice")
    checked_sft.add_argument("--qualification-targets", type=Path, help="Explicit qualification catalog; advice never verifies the live runtime")
    prepared_sft = sft_commands.add_parser("prepare", help="Prepare a native handoff; does not submit or train")
    prepared_sft.add_argument("path", type=Path, help="Run directory or standalone run.yaml")
    prepared_sft.add_argument("--bindings", type=Path, required=True)
    prepared_sft.add_argument("--output", type=Path, required=True)
    collected_sft = sft_commands.add_parser("collect", help="Retain native outputs in a new evidence directory")
    collected_sft.add_argument("path", type=Path, help="Prepared handoff directory")
    collected_sft.add_argument("--output", type=Path, required=True)
    collected_sft.add_argument("--execution-receipt", type=Path, help="Optional process result captured by the execution environment")
    init = commands.add_parser("init", help="Create a small editable CPU fixture campaign")
    init.add_argument("directory", type=Path)
    init.add_argument("--in-place", action="store_true", help="Add a starter to an existing checkout without replacing authored files")
    commands.add_parser("demo", help="Run the CPU fixture workflow")
    commands.add_parser("doctor", help="Check the CPU reference; does not launch real GPU adapters")
    status = commands.add_parser("status", help="Find release work, newest first, with unresolved failures visible")
    status.add_argument("--release")
    status.add_argument("--experiment")
    status.add_argument("--outcome", choices=["succeeded", "failed", "incomplete", "unknown", "unresolved"])
    status.add_argument("--limit", type=int, default=20)
    status.add_argument("--offset", type=int, default=0)
    register = commands.add_parser("register", help="Register a model, recipe, framework, evaluation suite or dataset review")
    register.add_argument("kind", choices=[*REGISTRATION_SCHEMAS, "dataset-review", "framework"])
    register.add_argument("spec", type=Path, nargs="?")
    register.add_argument("--scaffold", help="For dataset-review: derive an editable draft from a canonical population")
    register.add_argument("--output", type=Path)
    report = commands.add_parser("report", help="Export report tables from comparisons, checkpoint evaluations or a release scope")
    report.add_argument("comparisons", nargs="*", metavar="EVIDENCE")
    report.add_argument("--output", type=Path)
    report.add_argument("--packet", type=Path, action="append", help="Bind a verified private review packet; repeat for multiple experiments")
    report.add_argument("--verify", type=Path, help="Verify an existing export's bytes")
    report.add_argument("--snapshot", type=Path, help="Rebuild the exact immutable roots and evaluation cohort of a prior export")
    capture = commands.add_parser("capture", help="Retain bounded upstream generation or replacement evidence")
    capture.add_argument("kind", choices=["generation", "replacement"])
    capture.add_argument("spec", type=Path)
    capture.add_argument("--shim", action="store_true", help="Execute the bounded CPU generation subprocess")
    review = commands.add_parser("review", help="Prepare or verify a portable private evidence handoff")
    reviews = review.add_subparsers(dest="review_command", required=True)
    prepared = reviews.add_parser("prepare", help="Retain comparison evidence and a committable summary")
    prepared.add_argument("comparison")
    prepared.add_argument("--output", type=Path, required=True)
    checked = reviews.add_parser("verify", help="Verify a packet against its optional committed report")
    checked.add_argument("packet", type=Path)
    checked.add_argument("--report", type=Path)
    imported = reviews.add_parser("import", help="Import verified evidence into the selected workspace")
    imported.add_argument("packet", type=Path)
    sampling = commands.add_parser("sample", help="Acquire or qualify bounded, pinned catalog subsets")
    sampling.add_argument("--inventory", type=Path)
    sampling.add_argument("--output", type=Path, default=Path("samples"))
    sampling.add_argument("--mode", choices=["acquire", "components", "qualify", "report"], default="acquire")
    sampling.add_argument("--workers", type=int, default=2)
    sampling.add_argument("--only", nargs="+")
    sampling.add_argument("--report-path", type=Path)
    recommendation = commands.add_parser(
        "recommendation", help="Inspect a scoped recommendation and decision history"
    )
    recommendation.add_argument("scope", nargs="?")
    inspect = commands.add_parser("inspect", help="Read an artifact or discover a schema")
    inspect.add_argument("reference", nargs="?")
    inspect.add_argument("--schema", choices=[*SCHEMAS, "dataset-review"])
    inspect.add_argument("--limit", type=int, default=20)
    inspect.add_argument("--full", action="store_true")
    inspect.add_argument("--file", help="Read a verified retained UTF-8/JSON file, at most 1 MiB")
    inspect.add_argument("--kind", help="Filter by artifact kind (e.g. build, lock, run, dataset-review)")
    inspect.add_argument("--release")
    build = commands.add_parser("build", help="Canonicalize a bounded local source sample")
    build.add_argument("path", type=Path)
    build.add_argument(
        "--adapter",
        default="openai",
        choices=["openai", "sharegpt", "alpaca", "prompt-response", "text", "dolci"],
    )
    build.add_argument("--mapping", type=Path, help="JSON or YAML field mapping")
    build.add_argument("--cleaning", type=Path, help="JSON or YAML cleaning policy")
    build.add_argument("--max-rows", type=int, default=100)
    build.add_argument("--namespace", help="Pinned dataset@revision/config/split for stable IDs across subsets")
    build.add_argument("--key-policy", choices=["id", "content"], default="id")
    selection = commands.add_parser("select", help="Apply a judge and cleaning observations")
    selection.add_argument("canonical")
    selection.add_argument("--judge", default="judge-a", help="judge-a, judge-b, or an authored judge YAML file")
    selection.add_argument("--suite", help="Pin the evaluation suite scanned for exact contamination")
    selection.add_argument("--threshold", type=float, default=2)
    selection.add_argument("--preparation", type=Path, help="JSON or YAML supervision/reasoning/token-budget policy")
    selection.add_argument("--review", help="Pinned dataset admission review for this canonical population")
    materialize = commands.add_parser("materialize", help="Build and select from one authored data recipe")
    materialize.add_argument("spec", type=Path, nargs="?")
    materialize.add_argument("--reproduce", help="Rebuild an imported authored selection from its retained source bytes")
    materialize.add_argument("--output", type=Path)
    mix = commands.add_parser("mix", help="Build a weighted selection from an authored mix recipe")
    mix.add_argument("spec", type=Path)
    evaluation = commands.add_parser("evaluate", help="Evaluate a retained checkpoint or pretrained CPU fixture without training",
                                    epilog="Slurm: pass --adapters FILE --allocation JOB_ID and --site SITE.yaml. GPU evaluation requires a retained native checkpoint.")
    evaluation.add_argument("reference")
    evaluation.add_argument("--suite", required=True)
    evaluation.add_argument("--site", default="local")
    for name in ("plan", "diff", "validate", "freeze"):
        command = commands.add_parser(
            name,
            help={
                "plan": "Preview controlled differences and budgets",
                "diff": "Show baseline/treatment differences before running",
                "validate": "Check an experiment",
                "freeze": "Resolve and retain immutable arm locks",
            }[name],
        )
        command.add_argument("spec", type=Path)
        if name == "diff":
            command.add_argument("other", nargs="?", help="Compare retained canonical/build identities instead of an experiment")
    run = commands.add_parser("run", help="Run a frozen lock through its configured adapters",
                              epilog="Slurm: pass --adapters FILE --allocation JOB_ID and --site SITE.yaml. The hub uses your existing owned allocation.")
    run.add_argument("reference")
    run.add_argument("--arm", choices=["baseline", "treatment"],
                     help="Select an experiment arm (default: baseline); a lock already fixes its arm")
    run.add_argument("--site", default="local", help="local, slurm-shim, or a site YAML path")
    run.add_argument(
        "--fault", choices=["exit", "missing", "corrupt", "ignored", "partial", "uncommitted"]
    )
    run.add_argument("--granularity", choices=["row", "checkpoint"], default="row")
    run.add_argument("--parent")
    run.add_argument("--continuation", choices=["fresh", "resume", "fork"], default="fresh")
    run.add_argument("--stop-after-steps", type=int, help="Save a real GPU checkpoint after this many additional steps; resume uses the original total target")
    retry = commands.add_parser(
        "retry", help="Start a fresh attempt from a prior run's frozen lock",
        epilog="Slurm: pass the same --adapters FILE and a current --allocation JOB_ID. The saved site and operational step limit are retained."
    )
    retry.add_argument("run")
    retry.add_argument("--site", help="Explicitly change the previous attempt's site")
    note = commands.add_parser(
        "note", help="Record a finding or blocked decision without promoting anything"
    )
    note.add_argument("scope")
    note.add_argument("--decision", choices=["defer", "blocked", "observation"], required=True)
    note.add_argument("--reason", required=True)
    remaining = commands.add_parser(
        "remaining", help="Query checkpoint ancestry, preserving unknowns"
    )
    remaining.add_argument("checkpoint")
    remaining.add_argument("population")
    remaining.add_argument(
        "--policy",
        choices=["report", "exclude_seen_rows", "exclude_seen_families"],
        default="report",
    )
    merge_command = commands.add_parser("merge", help="Create a weighted CPU merge checkpoint for evaluation or a fork")
    merge_command.add_argument("parents", nargs="+")
    merge_command.add_argument("--weights", nargs="+", type=float, help="Positive weight per parent, in the same order; default equal")
    merge_command.add_argument("--site", default="local")
    merge_command.add_argument("--allow-partial", action="store_true", help="Explicitly permit incomplete parent checkpoints; the receipt retains their completeness")
    compare = commands.add_parser("compare", help="Compare paired evaluation evidence")
    compare.add_argument("left")
    compare.add_argument("right")
    replay = commands.add_parser("replay", help="Repair evaluation evidence without overwriting it")
    replay.add_argument("evaluation")
    replay.add_argument(
        "--repair", choices=["numeric", "extraction", "judge", "generation"], required=True
    )
    replay.add_argument("--changes", type=Path)
    recommend = commands.add_parser("recommend", help="Record a scoped evidence-backed decision")
    recommend.add_argument("scope")
    recommend.add_argument("target")
    recommend.add_argument("--evidence", required=True)
    recommend.add_argument("--rationale", required=True)
    recommend.add_argument("--expected")
    recommend.add_argument(
        "--action", choices=["promote", "retain", "defer", "supersede"], default="promote"
    )
    decision = commands.add_parser("decision", help="Prepare the scoped decision file for Git review")
    decision.add_argument("operation", choices=["export"])
    decision.add_argument("scope")
    decision.add_argument("--expected", help="Current decision_id in the release Git file, when updating it")
    decision.add_argument("--reconcile", action="store_true", help="Explicitly supersede an independent Git proposal, preserving both histories")
    verify = commands.add_parser("verify", help="Verify artifact bytes and dependencies")
    verify.add_argument("reference")
    return root


GPU_RUNTIME_SCHEMA = {"schema_version": 1, "dtype": "float32",
                      "packages": {name: f"observed-exact-{name}-version" for name in ("torch", "transformers", "accelerate")},
                      "model": {"kind": "synthetic_gpt2",
                      "vocab_size": 512, "hidden_size": 32, "layers": 1, "heads": 4}}


SCHEMAS = {
    **REGISTRATION_SCHEMAS,
    "adapters": ADAPTER_SCHEMA,
    "framework": ADAPTER_SCHEMA,
    "gpu-runtime": GPU_RUNTIME_SCHEMA,
    "gpu-adapters": {
        "schema_version": 1,
        "training": {"implementation": "transformers-single-gpu@1", "simulation": False,
                     "command": ["python3", "-m", "prelude_hub.gpu_worker"], "runtime": "runtime.yaml"},
        "evaluation": {"implementation": "transformers-greedy-screen@1", "simulation": False,
                       "command": ["python3", "-m", "prelude_hub.gpu_evaluation"],
                       "tokenizer": "tokenizer", "tokenizer_manifest": "tokenizer-manifest.json", "template": "effective-template.jinja"},
        "preparation": {"implementation": "reference-gpu-preparation@1"},
    },
    "gpu-model": {"schema_version": 1, "name": "Bounded GPU workflow model", "home": "qualification/gpu",
                  "tokenizer": "sha256:<prepared-tokenizer-digest>", "template": "sha256:<prepared-template-digest>",
                  "checkpoint_fixture": "gpu-runtime@1", "gpu_runtime": GPU_RUNTIME_SCHEMA},
    "slurm-site": {
        "schema_version": 1, "name": "gpu-site", "scheduler": "slurm",
        "work_root": "/shared/your-project/runs", "storage_root": "/shared/your-project/artifacts",
        "partition": "your-partition", "account": "your-account", "qos": "normal",
        "resources": {"cpus": 4, "gpus": 1, "memory_mb": 32000},
        "environment": {"TOKENIZERS_PARALLELISM": "false"}, "modules": [], "module_init": None,
        "container": "/shared/images/your-rocm-image.sif", "container_options": ["--rocm"], "container_binds": ["/shared"],
    },
    "data": DATA_SCHEMA,
    "mix": MIX_SCHEMA,
    "generation": GENERATION_SCHEMA,
    "replacement": REPLACEMENT_SCHEMA,
    "judge": {**BUILTINS["judge-a"], "id": "curation@1"},
    "preparation": {"supervision": "all_assistant", "reasoning": "preserve", "max_tokens": 8192, "truncation": "reject"},
    "cleaning": {"reject_languages": [], "reject_components": [], "reject_tasks": [],
                 "reject_unused_tokens": True, "reject_synthetic_markers": True, "validate_reasoning": True,
                 "reasoning_max_chars": 10000, "assistant_max_chars": 20000,
                 "reasoning_repeat_ngram": 10, "reasoning_repeat_count": 4},
    "replay-changes": {"scorer": "fixture-score-v2"},
    "review-location": {"backend": "internal", "uri": "urn:team:retained-packet", "version": "sha256:<packet-digest>",
                        "retention_owner": "team-owner", "retention": "two years after release", "access": "team restricted"},
    "experiment": {
        "schema_version": 1,
        "experiment_id": "line-release-question",
        "hypothesis": "One testable claim",
        "purpose": "ablation",
        "baseline": {
            "data_build": "build:<id>",
            "base_model": "model:<id>",
            "train_recipe": "recipe:<id>",
            "eval_suite": "suite:<id>",
            "seed": 42,
            "steps": 4,
        },
        "treatment": {"data_build": "build:<other-id>"},
        "allowed_diffs": ["data_build"],
        "budget_control": {"matched_unit": "optimizer_steps"},
    },
    "site": {
        "schema_version": 1,
        "name": "cpu-lab",
        "scheduler": "slurm-shim",
        "work_root": ".hub/work",
        "storage_root": ".hub",
        "resources": {"cpus": 1, "gpus": 0, "memory_mb": 1024},
    },
    "mapping": {
        "rename": {"source_field": "messages"},
        "retain": {"extra_field": "source_extra"},
        "omit": {"discarded_field": "Document why the field is scientifically irrelevant"},
    },
}


def _json_file(path: Path | None) -> dict | None:
    if path is None:
        return None
    if path.suffix.lower() in {".yaml", ".yml"}:
        return load_mapping(path)
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise HubError("JSON_READ", "Expected a readable JSON mapping.", str(path)) from exc
    if not isinstance(value, dict):
        raise HubError("INVALID_CONFIG", "Expected a JSON mapping.", str(path))
    return value


def _site(value: str, hub: Hub) -> dict:
    if value in {"local", "slurm-shim"}:
        return {"scheduler": value}
    path = Path(value)
    return {"site": Site.from_dict(load_config(path), base=hub.workspace)}


def dispatch(args: argparse.Namespace, hub: Hub) -> dict:
    command = args.command
    if command == "init":
        return initialize(args.directory, in_place=args.in_place)
    if command == "demo":
        return demo(hub.workspace)
    if command == "doctor":
        from .preparation import prepare
        from .data import canonicalize
        from uuid import uuid4

        bundle = prepare(
            canonicalize(
                [
                    {
                        "messages": [
                            {"role": "user", "content": "Hi"},
                            {"role": "assistant", "content": "Hei 🌈"},
                        ]
                    }
                ]
            )
        )
        probe = hub.store.root / "probes" / uuid4().hex
        created = initialize(probe)
        cpu_adapters = all(adapter["simulation"] for adapter in describe_adapters(hub.trainer, hub.evaluator).values())
        configured = Hub(probe, trainer=hub.trainer, evaluator=hub.evaluator) if cpu_adapters else Hub(probe)
        lock = configured.freeze(load_config(created["experiment"]))["locks"]["baseline"]
        try:
            executed = configured.run(lock)
        except HubError as exc:
            raise HubError(exc.code, exc.message, exc.location,
                           (exc.hint + " " if exc.hint else "") + f"Probe evidence retained at {probe}; inspect it with hub --workspace {probe} status.") from exc
        return {
            "ready": True,
            "store": str(hub.store.root),
            "cpu_mask_check": bundle["receipt"]["example_count"] == 1,
            "adapter_probe": executed,
            "configured_adapters_probed": cpu_adapters,
            "probe_workspace": str(probe),
            "qualification": "CPU reference only",
            "shared_filesystem": "POSIX atomic rename and flock required",
            "next": "hub demo --workspace ./my-demo" if cpu_adapters else "Read docs/GPU_WORKFLOW.md for GPU setup and qualification.",
        }
    if command == "status":
        return hub.status(release=args.release, experiment=args.experiment, outcome=args.outcome, limit=args.limit, offset=args.offset)
    if command == "report":
        from .reporting import generate_report, verify_report
        if args.verify:
            if args.comparisons or args.output or args.packet or args.snapshot:
                raise HubError("USAGE", "Use report --verify DIR by itself.")
            return verify_report(args.verify)
        if args.snapshot:
            if args.comparisons or args.output is None:
                raise HubError("USAGE", "Use report --snapshot PREVIOUS_EXPORT --output NEW_DIR, with its original --packet bindings.")
            verify_report(args.snapshot)
            previous = _json_file(args.snapshot / "report.json")
            if previous["schema_version"] not in (2, 3):
                raise HubError("REPORT_SNAPSHOT", "Report versions 2 and 3 retain an exact evaluation cohort.")
            from .review import verify_review
            bindings = []
            for packet in args.packet or []:
                checked = verify_review(packet)["report"]
                bindings.append({"packet_id": checked["packet_id"], "comparison_id": checked["comparison"]})
            if {digest(binding) for binding in bindings} != {digest(binding) for binding in previous["packet_bindings"]}:
                raise HubError("REPORT_SNAPSHOT_PACKETS", "Supply the original verified --packet paths; stored digests do not reverify private evidence.")
            return generate_report(hub, previous["selections"], args.output, packet=args.packet,
                                   evaluation_snapshot=previous["evaluation_snapshot"], scope_snapshot=previous["scope_snapshot"])
        if not args.comparisons or args.output is None:
            raise HubError("USAGE", "Use hub report EVIDENCE_OR_SCOPE... --output DIR, or hub report --verify DIR.")
        return generate_report(hub, args.comparisons, args.output, packet=args.packet)
    if command == "capture":
        from .data_capture import capture_from_spec
        artifact = capture_from_spec(hub, args.kind, load_config(args.spec), shim=args.shim)
        return {"capture": artifact, "kind": args.kind}
    if command == "review":
        from .review import import_review, prepare_review, verify_review
        if args.review_command == "prepare":
            return prepare_review(hub, args.comparison, args.output)
        if args.review_command == "verify":
            return verify_review(args.packet, _json_file(args.report))
        return import_review(hub, args.packet)
    if command == "register":
        if args.scaffold and args.kind == "dataset-review" and args.output is not None and args.spec is None:
            from .admission_scaffold import write_review_scaffold
            return write_review_scaffold(hub, args.scaffold, args.output)
        if args.spec is None or args.scaffold or args.output:
            raise HubError("USAGE", "Use register KIND FILE, or register dataset-review --scaffold CANONICAL --output FILE.")
        artifact = hub.register_framework(args.spec) if args.kind == "framework" else hub.register(args.kind, load_config(args.spec))
        result = {args.kind: artifact, "simulation": True}
        if args.kind == "dataset-review":
            result["admission"] = hub.store.get(artifact)["payload"]["assessment"]
        return result
    if command == "sample":
        from .catalog import run_catalog
        inventory = args.inventory or Path(__file__).resolve().parents[2] / "examples/catalog/dataset-inventory.json"
        result = run_catalog(inventory, args.output, mode=args.mode, workers=args.workers,
                             only=args.only, report_path=args.report_path)
        return {**result, "results_path": str(args.output / "catalog-results.json"),
                "report_path": str(args.report_path or "docs/SAMPLE_COVERAGE.md") if args.mode == "report" else None}
    if command == "recommendation":
        if args.scope is None:
            from .discovery import list_scopes
            return {"scopes": list_scopes(hub)}
        from .decisions import recommendation
        return recommendation(hub, args.scope)
    if command == "inspect":
        if args.file is not None:
            if not args.reference or args.schema or args.full:
                raise HubError("USAGE", "Use inspect ARTIFACT --file NAME without --schema or --full.", "--file")
            from .discovery import inspect_file
            return inspect_file(hub, args.reference, args.file)
        if args.schema:
            if args.schema == "dataset-review":
                from .admission import REVIEW_SCHEMA
                return REVIEW_SCHEMA
            return SCHEMAS[args.schema]
        if args.limit < 1:
            raise HubError("USAGE", "--limit must be positive.")
        if not args.reference:
            items = hub.store.list(KINDS.get(args.kind, args.kind))
            if args.release:
                items = [item for item in items if item["payload"].get("model_home", item["payload"].get("home")) == args.release]
            return {
                "artifacts": [{"id": r["id"], "kind": r["kind"]} for r in items[: args.limit]],
                "total": len(items),
            }
        if Path(args.reference).is_file():
            return load_config(args.reference)
        artifact_id = hub.resolve(args.reference)
        item = hub.store.get(artifact_id)
        if args.full:
            return {"id": artifact_id, **item}
        from .discovery import inspect_summary, INSPECT_FILE_BYTES
        next_command = f"hub inspect {artifact_id} --full"
        readable = sorted(name for name, entry in item["files"].items() if entry["size"] <= INSPECT_FILE_BYTES)
        if readable:
            name = "generation.json" if "generation.json" in readable else readable[0]
            next_command = f"hub inspect {artifact_id} --file {shlex.quote(name)}"
        return {**inspect_summary({"id": artifact_id, **item}), "next": next_command}
    if command == "build":
        return hub.build(
            args.path,
            args.adapter,
            mapping=_json_file(args.mapping),
            cleaning=_json_file(args.cleaning),
            max_rows=args.max_rows,
            namespace=args.namespace,
            key_policy=args.key_policy,
        )
    if command == "select":
        judge = load_config(args.judge) if Path(args.judge).is_file() else args.judge
        artifact = hub.select(args.canonical, judge, args.threshold, review=args.review,
                              preparation=_json_file(args.preparation), suite=args.suite)
        build = hub.store.get(artifact)["payload"]
        return {"build": artifact, "selected_rows": len(build["records"]),
                "rejected_rows": len(hub.store.get(build["population"])["payload"]["records"]) - len(build["records"]),
                "admission": hub._selection_admission(build)}
    if command in {"materialize", "mix"}:
        from .materialization import materialize, materialize_mix, reproduce_materialization
        if command == "materialize":
            if args.reproduce and args.output is not None and args.spec is None:
                return reproduce_materialization(hub, args.reproduce, args.output)
            if args.spec is None or args.reproduce or args.output:
                raise HubError("USAGE", "Use materialize FILE, or materialize --reproduce BUILD --output DIR.")
        return (materialize if command == "materialize" else materialize_mix)(hub, args.spec)
    if command in {"plan", "diff", "validate", "freeze"}:
        if command == "diff" and args.other:
            return hub.diff_data(str(args.spec), args.other)
        spec = load_config(args.spec)
        return hub.freeze(spec, spec_path=args.spec) if command == "freeze" else hub.plan(spec)
    if command == "evaluate":
        options = _site(args.site, hub)
        site = options.get("site") or Site("reference-" + options["scheduler"], hub.store.root / "work", hub.store.root, options["scheduler"])
        return hub.evaluate(args.reference, args.suite, site=site)
    if command == "run":
        reference = args.reference
        if Path(reference).is_file():
            spec_digest = digest(load_config(reference))
            matches = [
                x
                for x in hub.store.list("lock")
                if x["payload"].get("spec_digest") == spec_digest
                and x["payload"].get("arm") == (args.arm or "baseline")
                and all(x["payload"].get(k) == v for k, v in implementation_identity().items())
            ]
            if len(matches) != 1:
                raise HubError(
                    "STALE_LOCK",
                    "The experiment has no unique frozen lock for its current content.",
                    reference,
                    f"Run hub freeze {reference}, then use the printed lock ID.",
                )
            reference = matches[0]["id"]
        elif args.arm is not None:
            lock_id = hub.resolve(reference, "lock")
            locked_arm = hub.store.get(lock_id)["payload"]["arm"]
            if args.arm != locked_arm:
                raise HubError(
                    "LOCK_ARM_MISMATCH",
                    f"This lock fixes the {locked_arm} arm; --arm {args.arm} cannot change it.",
                    lock_id,
                    f"Use hub inspect --kind lock to find the {args.arm} lock, then run that lock ID. "
                    f"Or use hub run <experiment.yaml> --arm {args.arm} after freezing it.",
                )
        return hub.run(
            reference,
            **_site(args.site, hub),
            fault=args.fault,
            granularity=args.granularity,
            parent=args.parent,
            continuation=args.continuation,
            stop_after_steps=args.stop_after_steps,
        )
    if command == "retry":
        return hub.retry(args.run, **(_site(args.site, hub) if args.site else {}))
    if command == "note":
        return hub.note(args.scope, args.decision, args.reason)
    if command == "remaining":
        return hub.remaining(args.checkpoint, args.population, args.policy)
    if command == "merge":
        options = _site(args.site, hub)
        site = options.get("site") or Site("reference-" + options["scheduler"], hub.store.root / "work", hub.store.root, options["scheduler"])
        return hub.merge(args.parents, weights=args.weights, site=site, allow_partial=args.allow_partial)
    if command == "compare":
        return hub.compare(args.left, args.right)
    if command == "replay":
        return hub.replay(args.evaluation, args.repair, _json_file(args.changes))
    if command == "decision":
        from .decisions import export_decision
        return export_decision(hub, args.scope, expected=args.expected, reconcile=args.reconcile)
    if command == "recommend":
        return {
            "decision": hub.recommend(
                args.scope,
                hub.resolve(args.target),
                [hub.resolve(args.evidence, "comparison")],
                args.rationale,
                expected=hub.resolve(args.expected, "decision") if args.expected else None,
                action=args.action,
            )
        }
    return {"verified": hub.store.verify(hub.resolve(args.reference))}


def _short(kind: str, value: str) -> str:
    return kind + ":" + value.removeprefix("sha256:")[:12]


def human_summary(command: str, result: dict, workspace: Path) -> str:
    """Keep the first screen useful; full receipts remain available with --json."""
    if command == "sft" and result.get("kind") == "sft_run":
        lines = [f"SFT run: {result['run']} — {result['status']}"]
        if "output" in result:
            lines.extend([f"Native handoff: {result['output']}",
                          f"{result['source_rows']} source rows; {result['prepared_examples']} assistant targets.",
                          "No training or submission performed; runtime qualification and release approval remain pending."])
        else:
            owner = result["owner"]
            lines.extend([f"Native config: {result['native_config']} ({owner['repository']}@{owner['revision'][:12]})",
                          f"Implementation: {result['implementation']['name']}",
                          f"Model pins: {result['model']}", result["claim"],
                          "Use --json for exact file pins."])
        if "qualification_advice" in result:
            from .qualification_advice import brief
            lines.append(brief(result["qualification_advice"]))
        return "\n".join([*lines, "Next: " + result["next"]])
    if command in {"campaign", "sft"}:
        if result.get("kind") == "native_sft_collection":
            return "\n".join([
                f"Native SFT ({result['implementation']}): {result['status']}",
                f"Evidence: {result['output']}",
                f"Simulation: {result['simulation']}; runtime qualification and release approval remain pending.",
                "Next: Review report.json and the retained native export; native resume is unsupported.",
            ])
        if result.get("kind") == "native_evaluation_collection":
            return "\n".join([
                f"Native evaluation reports: {result['status']}",
                f"Evidence: {result['output']}",
                f"Jobs: {result['observed_jobs']}/{result['expected_jobs']}; {len(result['gaps'])} gaps.",
                result['claim'],
                "Next: Review retained reports and gaps; qualify the runtime and canonical evaluation policy separately.",
            ])
        if result.get("kind") == "native_training_collection":
            return "\n".join([
                f"Native training: {result['run_name']} — {result['status']}",
                f"Evidence: {result['output']}",
                f"Observed checkpoint step: {result['consumption']['max_observed_global_step']}; requested: {result['requested_steps']}.",
                f"Simulation: {result['simulation']}; {len(result['checkpoints'])} checkpoint inventories.",
                result['claim'],
                "Next: Review report.json and retained controls; qualify the runtime and evaluation separately.",
            ])
        lines = [f"Campaign: {result['campaign']} — {result['status']}"]
        if result['status'] == 'historical_record':
            for stage in result['stages']:
                lines.append(f"{stage['id']}: parent {stage['parent']}; {stage['observed_steps']} observed steps.")
            lines.append("Merge: " + ", ".join(f"{name} {weight:.0%}" for name, weight in result['merge']['inputs'].items()))
            lines.extend([result['claim'], f"{len(result['pending'])} replay gaps; use --json for source pins and details."])
        elif "output" in result:
            lines.extend([f"Native handoff: {result['output']}",
                          f"{result['source_rows']} source rows; {result['prepared_examples']} assistant targets.",
                          "No training or submission performed; runtime qualification and release approval remain pending."])
        else:
            for name, component in result["components"].items():
                owner = component["owner"]
                if isinstance(owner, dict):
                    owner = str(owner.get("repository")) + "@" + str(owner.get("revision"))[:12]
                lines.append(f"{name}: {component['file']} ({owner}; {len(component['pending'])} pending)")
            lines.append(result["claim"])
            lines.append("Use --json for exact pins and pending work.")
        return "\n".join([*lines, "Next: " + result["next"]])
    if command == "inspect" and "file" in result and "content" in result:
        content = json.dumps(result["content"], indent=2, ensure_ascii=False, allow_nan=False) if result["format"] == "json" else result["content"]
        return f"{result['file']} — {result['size']} bytes; {result['sha256']}\nArtifact: {result['id']}\n\n{content}"
    if command == "capture":
        return f"Retained {result['kind']} capture: {result['capture']}\nExport its accounting with hub report."
    if command == "report":
        if "output" not in result:
            return "Report export bytes verified. Verify its private review packet to establish the underlying evidence."
        return (f"Report data: {result['output']}\n"
                f"{result['panels']} protocol panels; {result['evaluations']} evaluations; {result['attempts']} retained attempts.\n"
                f"JSON, CSV and static LaTeX tables; {result['gaps']} availability gaps disclosed.\n"
                "See README.md and availability.csv in the export for measurement provenance and missing evidence.")
    if command == "review":
        report = result["report"]
        action = "Prepared" if "packet" in result else "Imported" if "imported" in result else "Verified"
        lines = [f"{action} private evidence packet: {report['packet_id']}",
                 f"Experiment: {report['experiment_id']}; release: {report['model_home']}",
                 "The full packet contains source rows and traces; its review.json is the compact report for Git."]
        if "packet" in result:
            lines.append("Packet: " + str(result["packet"]))
        if "imported" in result:
            lines.extend(f"  {arm}: {_short('lock', reference)}" for arm, reference in result["locks"].items())
            lines.append("Next: hub run <lock> --site <site>; retain --adapters FILE and supply --allocation JOB_ID for Slurm.")
        return "\n".join(lines)
    if command == "replay":
        next_step = ("Inspect or export the repaired observation with hub report." if result.get("mode") == "observational"
                     else "Repair the other arm with the same protocol before comparing.")
        return f"Retained {result['repair']} repair: {_short('eval', result['evaluation'])}\nParent: {_short('eval', result['parent'])}\n{next_step}"
    if command == "register":
        if result.get("status") == "review_pending":
            return f"Dataset review draft: {result['output']}\nObserved groups are prefilled; licenses, quality findings and signoff still require review."
        kind = next(name for name in [*REGISTRATION_SCHEMAS, "dataset-review", "framework"] if name in result)
        if kind == "dataset-review":
            admission = result["admission"]
            return f"Dataset review: {_short(kind, result[kind])}\nFull ID: {result[kind]}\nExperiment eligible: {admission['eligible_experiment']}; final-training candidate: {admission['final_candidate']}\nPolicy: {admission['policy']['id']} ({admission['policy_digest']})\nReasons: {', '.join(admission['reasons']) or 'admission policy satisfied'}\nThis is an attested data review, not release qualification."
        short = _short(kind, result[kind])
        return f"Registered {kind}: {short}\nUse {short} in an experiment."
    if command == "build":
        return (f"Canonical rows: {result['rows']}; rejected: {result['rejected_rows']} ({result['rejection_reasons']})\n"
                f"Source: {_short('source', result['source'])}\nCanonical: {_short('canonical', result['canonical'])}\n"
                + ("Source-file identity: use --namespace with a pinned dataset revision before comparing redeliveries.\n" if result["identity_scope"] == "source-file" else "")
                + "Next: hub select <canonical> --judge judge-a")
    if command in {"materialize", "mix"}:
        if "verification_level" in result:
            return "Data rebuilt from retained inputs.\n" + json.dumps(result, indent=2)
        short = _short("build", result["selection"])
        return f"Selected build: {short}\nRecipe: {result['recipe_digest']}\nUse {short} in an experiment (full sha256: via --json for mix recipes)."
    if command == "evaluate":
        completeness = "complete" if result.get("subject_complete") is True else "partial" if result.get("subject_complete") is False else "unknown"
        return f"Observational evaluation: {_short('eval', result['evaluation'])}\nSubject: {completeness}. Training was not rerun; export with hub report."
    if command == "select":
        short = _short("build", result["build"])
        return (f"Selected build: {short}\n"
                f"Selected rows: {result['selected_rows']}; rejected: {result['rejected_rows']}\n"
                f"Data admission: {'final candidate' if result['admission']['final_candidate'] else 'diagnostic/experiment only'}\n"
                f"Next: use {short} in an experiment, then hub plan <spec>.")
    if command == "note":
        return f"Recorded {result['decision']}: {_short('note', result['note'])}\nScope: {result['scope']}\nNext: {result['next']}"
    if command == "recommend":
        return f"Recorded decision: {_short('decision', result['decision'])}\nInspect the scope with hub recommendation <scope>."
    if command == "decision":
        return f"Team decision prepared: {_short('decision', result['decision'])}\nGit file: {result['path']}\nReview and commit this scoped record with its evidence summaries."
    if command == "merge":
        return f"CPU merged checkpoint: {_short('ckpt', result['checkpoint'])}\nEvaluate it independently, or start a new training fork."
    if command == "recommendation":
        if "scopes" in result:
            return "Recommendation scopes:\n" + "\n".join(
                f"  {s['scope']}  {s['decisions']} decisions; {s['notes']} notes; {s['source']}"
                + ("; local proposal differs" if s["local_proposal_differs"] else "") for s in result["scopes"])
        current = result["current"]
        if current is None:
            return f"No recommendation in {result['scope']}."
        chosen = current.get("selected_arm")
        target_kind = "lock" if chosen and current["target"] == chosen["lock"] else "ckpt" if chosen else "build"
        target = _short(target_kind, current["target"]) if current["target"] else "none"
        lines = [f"{result['scope']}: {target}",
                 f"Current decision ({result.get('source', 'local_proposal')}): {_short('decision', current['decision_id'])} ({current['action']})",
                 f"History: {len(result['history'])} decisions. Use --json for the full chain."]
        if result.get("local_proposal_differs"):
            lines.append("Local proposal differs: " + _short("decision", result["local_proposal"]["decision_id"]))
        lines.append(result["next"])
        return "\n".join(lines)
    if command == "sample":
        datasets, components = result.get("datasets", []), result.get("propella_subsources", [])
        sampled = sum(row["status"] == "sampled" for row in datasets)
        found = sum(row["status"] == "sampled" for row in components)
        lines = [f"Bounded samples: {sampled}/{len(datasets)} catalog entries; {found}/{len(components)} Propella components.",
                 "Acquisition and qualification are separate; read the saved outcomes before using a source.",
                 "Results: " + result["results_path"]]
        if result["report_path"]:
            lines.append("Report: " + result["report_path"])
        return "\n".join(lines)
    if command == "demo":
        lines = [
            "CPU reference campaign completed.",
            "Training, evaluation and judges are simulated.",
            "",
            "Both ablation arms ran, one locally and one through the Slurm shim.",
            "Verified: data preparation, loss masks, retained evaluation traces,",
            "checkpoint ancestry, remaining-data queries and RL error handling.",
            "",
            f"Campaign: {result['workspace']}",
            f"Experiment: {result['experiment']}",
        ]
        for name, run in result["runs"].items():
            lines.append(
                f"  {name}: {_short('ckpt', run['checkpoint'])}  {_short('eval', run['evaluation'])}"
            )
        lines.extend(
            [
                f"Comparison: {_short('compare', result['comparison']['comparison'])}",
                f"Next: {result['next']}",
            ]
        )
        return "\n".join(lines)
    if command == "init":
        return f"Created Prelude reference campaign in {result['workspace']}.\nEdit: {result['experiment']}\nNext: {result['next']}"
    if command in {"plan", "diff", "validate"}:
        if "added" in result:
            return (f"Rows: {result['left_rows']} → {result['right_rows']}\n"
                    f"Added: {len(result['added'])}; removed: {len(result['removed'])}; changed views: {len(result['changed'])}\n"
                    f"Rejection reasons: {result['rejection_reasons']}\nUse --json for exact row membership.")
        lines = [
            f"{result['experiment_id']}: {result['hypothesis']}",
            "Controlled changes: " + ", ".join(result["changes"]),
            "",
            "Arm          Rows  Input tokens  Supervised  Steps  Repeat factor",
        ]
        for arm, stats in result["statistics"].items():
            lines.append(
                f"{arm:<12} {stats['selected_rows']:>4}  {stats['input_tokens']:>12}  "
                f"{stats['supervised_tokens']:>10}  {stats['optimizer_steps']:>5}  {stats['repeat_factor']:>13.2f}"
            )
        lines.append("Matched budget: " + result["budget_control"]["matched_unit"])
        if "population_changes" in result:
            population = result["population_changes"]
            lines.append("Population control: " + result["population_control"])
            if population.get("varied_controls"):
                lines.append("Data choices changed: " + ", ".join(population["varied_controls"]))
            for key, label in (("added_sources", "Added sources"), ("removed_sources", "Removed sources"), ("reweighted_sources", "Reweighted sources")):
                if population[key]:
                    lines.append(label + ": " + ", ".join(_short("source", reference) for reference in population[key]))
        lines.append("Data admission: " + ", ".join(f"{name}={'final candidate' if value['final_candidate'] else 'diagnostic/experiment only'}" for name, value in result["data_admission"].items()))
        policies = [f"{name}={value['policy']['id']} ({value['policy_digest']})"
                    for name, value in result["data_admission"].items() if "policy" in value]
        if policies:
            lines.append("Admission policies: " + ", ".join(policies))
        lines.append(
            "Membership disagreements: "
            + str(
                len(result["membership"]["baseline_only"])
                + len(result["membership"]["treatment_only"])
            )
        )
        lines.append("Next: freeze this experiment when the differences match your hypothesis.")
        return "\n".join(lines)
    if command == "freeze":
        return (
            "Frozen arm locks:\n"
            + "\n".join(f"  {name}: {_short('lock', ref)}" for name, ref in result["locks"].items())
            + "\nNext: hub run <lock> --site <site>\nUse local for CPU, or your site YAML with --adapters FILE --allocation JOB_ID for Slurm."
        )
    if command in {"run", "retry"}:
        if result["state"] != "succeeded":
            return f"Run incomplete: {_short('run', result['run'])}\nCheckpoint: {_short('ckpt', result['checkpoint'])}\nNext: {result['next']}"
        return (
            f"Run succeeded: {_short('run', result['run'])}\n"
            f"Checkpoint: {_short('ckpt', result['checkpoint'])}\n"
            f"Evaluation: {_short('eval', result['evaluation'])}\nNext: compare it with the other arm's evaluation."
        )
    if command == "status":
        lines = [
            f"{len(result['runs'])} recorded runs; {len(result['unresolved_requests'])} unresolved requests."
        ]
        for run in result.get("items", result["runs"]):
            references = [_short(kind, run[key]) for key, kind in (("checkpoint", "ckpt"), ("evaluation", "eval")) if isinstance(run.get(key), str)]
            lock_label = _short("lock", run["lock"]) if isinstance(run.get("lock"), str) else "lock unknown"
            run_kind = {"evaluation_run": "eval-run", "merge_run": "merge-run", "run_request": "run-request",
                        "evaluation_request": "eval-request", "merge_request": "merge-request"}.get(run.get("kind"), "run")
            lines.append(
                f"  {run.get('model_home')}  {run.get('experiment_id')}  {run.get('arm')}  {run['state']}  {_short(run_kind, run['id'])}  {lock_label}  " + "  ".join(references)
            )
        if "page" in result:
            lines.append(f"Showing {len(result['items'])} of {result['page']['total']} matching attempts (offset {result['page']['offset']}).")
            for state, count in result["attention"].items():
                if count["outside_page"]:
                    hint = "remove release/experiment filters to inspect" if state == "unscoped" else f"use --outcome {state}"
                    lines.append(f"{state}: {count['outside_page']} outside this page; {hint}.")
        if result["unresolved_requests"]:
            lines.append(result["unresolved_state"])
        lines.append("Next: " + result["next"])
        return "\n".join(lines)
    if command == "remaining":
        if result["status"] == "unknown":
            return (
                "Remaining rows: unknown.\n"
                + result["reason"]
                + "\nRow exclusion is blocked. " + result.get("hint", "Retain committed-row evidence before excluding rows.")
            )
        return (
            f"Verified remaining rows: {len(result['remaining'])}\n"
            f"Unseen rows in already-seen duplicate families: {len(result['unseen_records_in_seen_families'])}\n"
            f"Ancestry: {result['ancestry_checkpoints']} checkpoints. Use --json for exact membership."
        )
    if command == "compare":
        lines = [
            "Diagnostic comparison; check the retained protocol and provenance before interpreting these scores.",
            "Comparison: " + _short("compare", result["comparison"]),
        ]
        for task, metric in result["metrics"].items():
            lines.append(
                f"  {task}: left={metric['left_mean']}, right={metric['right_mean']}, trials={metric['attempts']}"
            )
        lines.append(
            "Unmatched training quantities: "
            + (", ".join(result["unmatched_quantities"]) or "none")
        )
        return "\n".join(lines)
    if command == "doctor":
        scope = "Configured CPU adapter subprocesses passed." if result["configured_adapters_probed"] else "Default CPU subprocesses passed; configured real adapters were not exercised."
        return f"CPU reference ready. Tokenizer and masks passed. {scope}\nStore: {result['store']}\nProbe evidence: {result['probe_workspace']}\nNext: {result['next']}"
    return json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)


def main(argv: list[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    machine = "--json" in values
    values = [value for value in values if value != "--json"]
    workspace, state, adapters = Path.cwd(), None, None
    allocation_id = None
    try:
        if "--allocation" in values:
            index = values.index("--allocation")
            if index + 1 == len(values):
                raise HubError("USAGE", "--allocation needs your running Slurm job ID.", "command")
            allocation_id = values[index + 1]
            del values[index:index + 2]
        for flag in ("--workspace", "--state", "--adapters"):
            if flag in values:
                index = values.index(flag)
                if index + 1 == len(values):
                    raise HubError("USAGE", f"{flag} needs a path.", "command")
                target = Path(values[index + 1])
                if flag == "--workspace":
                    workspace = target
                elif flag == "--state":
                    state = target
                else:
                    adapters = target
                del values[index : index + 2]
        args = parser().parse_args(values)
        if adapters is not None and args.command in {"init", "demo"}:
            raise HubError("ADAPTER_CONFIG", "Initialize the starter first, then use --adapters FILE with freeze and run.", "--adapters",
                           "The guided demo uses its built-in fixtures. Explicit adapter campaigns use the ordinary plan/freeze/run workflow.")
        if args.command == "sft":
            if state is not None or adapters is not None or allocation_id is not None:
                raise HubError("USAGE", "SFT commands use authored files or prepared handoffs; omit execution-store, adapter and allocation flags.")
            from .sft_run import check_sft_run, prepare_sft_run, collect_sft
            if args.sft_command == "collect":
                result = collect_sft(workspace / args.path, workspace / args.output,
                                          execution_receipt=workspace / args.execution_receipt if args.execution_receipt else None)
            elif args.sft_command == "check":
                result = check_sft_run(workspace / args.path,
                    bindings=workspace / args.bindings if args.bindings is not None else None,
                    qualification_targets=workspace / args.qualification_targets if args.qualification_targets is not None else None)
            else:
                result = prepare_sft_run(workspace / args.path, workspace / args.bindings, workspace / args.output)
        elif args.command == "campaign":
            if state is not None or adapters is not None or allocation_id is not None:
                raise HubError("USAGE", "Campaign commands use authored files or prepared handoffs; omit execution-store, adapter and allocation flags.")
            from .campaign import check_campaign, prepare_campaign
            if args.campaign_command == "collect-eval":
                from .native_evaluation import collect_evaluation
                result = collect_evaluation(workspace / args.path, args.checkpoint, workspace / args.attempt,
                                            workspace / args.output, request=workspace / args.request)
            elif args.campaign_command == "collect":
                from .native_training import collect_training
                result = collect_training(workspace / args.path, workspace / args.output,
                                          execution_receipt=workspace / args.execution_receipt if args.execution_receipt else None)
            else:
                from .config import load_mapping
                historical = load_mapping(workspace / args.path).get("kind") == "historical_campaign"
                if historical and args.campaign_command == "prepare":
                    raise HubError("HISTORICAL_CAMPAIGN", "Historical distributed campaigns cannot use the bounded single-GPU preparer.", str(args.path),
                                   "Inspect the historical campaign with campaign check; use models/prelude/next for the supported native profile.")
                if historical:
                    from .historical_campaign import check_historical_campaign
                    result = check_historical_campaign(workspace / args.path)
                else:
                    result = check_campaign(workspace / args.path) if args.campaign_command == "check" else prepare_campaign(workspace / args.path, workspace / args.bindings, workspace / args.output)
        else:
            result = dispatch(args, Hub(workspace, state, allocation_id=allocation_id,
                                       **(load_adapters(adapters) if adapters is not None else {})))
        if machine:
            print(json.dumps({"ok": True, "result": result}, ensure_ascii=False, allow_nan=False))
        else:
            print(human_summary(args.command, result, workspace))
        return 0
    except HubError as exc:
        print(
            json.dumps({"ok": False, "error": exc.as_dict()}, ensure_ascii=False)
            if machine
            else str(exc)
        )
        return 2
    except (OSError, ValueError, TypeError, KeyError) as exc:
        error = HubError(
            "OPERATION_FAILED",
            str(exc),
            "command",
            "Check input paths and inspect the preserved attempt evidence.",
        )
        print(json.dumps({"ok": False, "error": error.as_dict()}) if machine else str(error))
        return 2
