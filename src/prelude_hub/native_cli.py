"""Dependency-light commands for native training and retained postrun evidence."""

import argparse
import json
import os
import re
import shlex
from pathlib import Path
import sys

from .errors import HubError

COMMANDS = {"run", "resume", "status", "finish"}
COMMON = {"--workspace", "--allocation"}


def launcher():
    """Render an available checkout launcher, or the installed command."""
    root = Path(__file__).resolve().parents[2]
    executable = root / "hub"
    if executable.is_file() and os.access(executable, os.X_OK):
        return "./hub" if Path.cwd().resolve() == root else shlex.quote(str(executable))
    return "hub"


def command_text(text):
    return re.sub(r"(?<![A-Za-z0-9_./-])hub (?=sft\b|prime-rl\b|merge-checkpoints\b|--help-all\b)",
                  lambda match: launcher() + " ", text)


def normalized(values):
    """Keep the existing CLI convention that common options work anywhere."""
    options, positional = [], []
    index = 0
    while index < len(values):
        token = values[index]
        if token == "--json" or any(token.startswith(flag + "=") for flag in COMMON):
            options.append(token)
        elif token in COMMON:
            if index + 1 >= len(values) or values[index + 1].startswith("--"):
                raise HubError("USAGE", f"{token} needs a value.", "command")
            options.extend(values[index:index + 2])
            index += 1
        else:
            positional.append(token)
        index += 1
    return options, positional


def handles(values):
    # This decision must not import the full CPU/data implementation on a login host.
    try:
        _, rest = normalized(values)
    except HubError:
        return "sft" in values or "prime-rl" in values or "qualification" in values
    return not rest or rest in (["--help"], ["-h"]) or (
        rest[0] == "sft" and (len(rest) == 1 or rest[1] in COMMANDS | {"communication", "--help", "-h"})
    ) or rest[0] in {"prime-rl", "qualification"}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        command = "qualification" if "qualification" in self.prog else "prime-rl" if "prime-rl" in self.prog else "sft"
        raise HubError("USAGE", message, "command", f"Run hub {command} --help.")


def parser():
    root = Parser(prog=launcher(), formatter_class=argparse.RawDescriptionHelpFormatter, description="Run native SFT or Prime-RL and inspect the retained results.",
        epilog=command_text("SFT: hub sft run --help\nPrime-RL: hub prime-rl run --help\nAfter native RL: hub prime-rl postrun --help\nMerge exports: hub merge-checkpoints --help\nMore workflows: hub --help-all (installed hub environment)"))
    root.add_argument("--workspace", type=Path, default=Path.cwd(), help="Resolve command paths from this directory")
    root.add_argument("--allocation", help="Existing owned Slurm allocation; no new nodes are requested")
    root.add_argument("--json", action="store_true", help="One JSON result on stdout; progress on stderr")
    commands = root.add_subparsers(dest="command", required=True)
    qualification = commands.add_parser("qualification", help="Import scoped SFT observations or inspect declared coverage")
    qualifications = qualification.add_subparsers(dest="action", required=True)
    imported = qualifications.add_parser("import", help="Import a stopped native SFT collection or supported public GPU ledger; does not qualify a runtime")
    imported.add_argument("path", type=Path)
    imported.add_argument("--output", type=Path, required=True, help="New observation JSON file; existing files are preserved")
    checked = qualifications.add_parser("check", help="Read the existing qualification registry without site access")
    checked.add_argument("--targets", type=Path, required=True)
    sft = commands.add_parser("sft", help="Run, inspect, or continue an independent SFT experiment",
        epilog="Advanced handoff commands remain available: sft check / prepare / collect (installed hub environment).")
    actions = sft.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="Prepare, train, and collect automatically",
        epilog="Supply --allocation JOB_ID anywhere. Run on the cluster; native dependencies come from its configured container.")
    run.add_argument("path", type=Path, help="Run directory or run.yaml")
    run.add_argument("--bindings", type=Path, required=True, help="Private asset/site bindings (JSON needs no installation)")
    run.add_argument("--data", type=Path, help="Reviewed JSONL data; overrides train_data in bindings for this new run")
    run.add_argument("--qualification-targets", type=Path, help="Explicit advisory catalog; defaults to this checkout's qualification/environment/targets.yaml")
    for name, description in (("resume", "Continue a stopped attempt using its retained science and inputs"),
                              ("status", "Show the saved attempt, progress and logs"),
                              ("finish", "Retry pending accounting/collection without running training again")):
        command = actions.add_parser(name, help=description, description=description,
            epilog="Supply a current --allocation JOB_ID for resume or finish. Status needs no allocation.")
        command.add_argument("path", type=Path, help="Attempt directory printed by run")
        if name == "finish":
            command.add_argument("--collection-site", type=Path,
                help="Native container/slurm profile for this collection retry only; retain image bytes and bind list, review explicit environment changes")
    communication = actions.add_parser("communication", help="Optional native environment diagnosis before training",
        description="Check synthetic native communication using an existing Megatron handoff. This does not train a model.")
    checks = communication.add_subparsers(dest="communication_action", required=True)
    probe = checks.add_parser("run", help="Run one fresh native communication check")
    probe.add_argument("path", type=Path, metavar="HANDOFF")
    probe.add_argument("--output", type=Path, required=True, metavar="CHECK")
    probe.add_argument("--exchanges", type=int, default=2)
    probe.add_argument("--observe-monitor", action="store_true")
    probe.add_argument("--expect-monitor", choices=("memhooks", "userfaultfd", "kdreg2"),
                       help="Explicit native selected-monitor expectation; requested environment is not proof")
    for name, description in (("status", "Inspect retained communication evidence without site access"),
                              ("finish", "Retry original accounting and collection; never relaunch ranks")):
        check = checks.add_parser(name, help=description)
        check.add_argument("path", type=Path, metavar="CHECK")
    prime = commands.add_parser("prime-rl", help="Run prepared native RL, then audit and evaluate its export")
    prime_actions = prime.add_subparsers(dest="action", required=True)
    run = prime_actions.add_parser("run", help="Execute one fresh native prepared run",
        epilog="For Slurm, supply --allocation JOB_ID. A claimed preparation is single-use; keep failed attempts and prepare a fresh directory to retry. Allocation refusals before claim leave PREP reusable. Leave training.timeout_seconds - training.native_timeout_seconds for source and parent hashing, final checkpoint/export hashing, and cleanup.")
    run.add_argument("path", type=Path, metavar="PREP", help="Fresh native preparation with its selected parent pinned")
    run.add_argument("--bindings", type=Path, required=True, help="Operator's runtime/site profile, including a training stage")
    resume = prime_actions.add_parser("resume", help="Recover an explicit saved step into a new preparation and run it",
        epilog="Native recovery requires a recovery-enabled source and every stopped-task record. Science, source, parent, ranks and original horizon stay frozen. The recovery stage validates full native state before the unchanged run path starts; no auto-latest selection.")
    resume.add_argument("path", type=Path, metavar="PREP", help="Retained stopped native preparation")
    resume.add_argument("--step", type=int, required=True, metavar="N", help="Explicit saved checkpoint step")
    resume.add_argument("--output", type=Path, required=True, metavar="NEW_PREP", help="Fresh output; evidence is retained beside it as NEW_PREP.recovery")
    resume.add_argument("--bindings", type=Path, required=True, help="Runtime/site profile with recovery and training stages")
    resume.add_argument("--placement", type=Path, help="Explicit native placeholder bindings for new hosts/ports; defaults to PREP/bindings.json. Native frozen-science checks reject other changes.")
    status = prime_actions.add_parser("status", help="Inspect retained run evidence without site access",
        description="Read retained Hub/native results, logs and exact scheduler handles. Current liveness remains unknown; no scheduler commands run.",
        epilog="No bindings or allocation needed. Status never resumes, relaunches, cancels or modifies a preparation.")
    status.add_argument("path", type=Path, metavar="PREP", help="Existing native preparation printed by prepare/run")
    postrun = prime_actions.add_parser("postrun", help="Audit, reload and evaluate the explicitly selected final export",
        epilog="For Slurm, supply --allocation JOB_ID anywhere. Uses a completed prepared run or retained diagnostic attempt; never trains or resumes. Keep failed outputs and choose a fresh --output to retry.")
    postrun.add_argument("path", type=Path, metavar="ATTEMPT", help="Completed prepared run or retained diagnostic attempt")
    postrun.add_argument("--bindings", type=Path, required=True, help="Operator's runtime/site profile")
    postrun.add_argument("--evaluation-options", type=Path, required=True, help="JSON list of native retention evaluation arguments")
    postrun.add_argument("--inference", type=Path, help="Historical diagnostics only: explicit inference TOML; prepared runs use native-derived readback")
    postrun.add_argument("--output", type=Path, required=True, help="New evidence directory; existing outputs are never overwritten")
    return root


def summary(result):
    if result.get("kind") == "native_prime_recovery_status":
        return "\n".join([f"Prime-RL recovery preparation: {result['status']}",
                          f"Prepared output: {result['prepared']}", f"Evidence: {result['operation']}",
                          "Current liveness: unknown (offline status)",
                          f"Recorded failure: {result['failure']}",
                          f"Logs: {result['logs']}",
                          "Scheduler query: " + (result['scheduler']['query_command'] or "unavailable"),
                          *["Evidence note: " + note for note in result['notes']], "Next: " + result['next']])
    if result.get("kind") == "native_prime_status":
        lines = [f"Prime-RL run: {result['status']}", f"Prepared run: {result['prepared']}",
                 f"Hub acceptance: {result['hub_acceptance']} (retained metadata)",
                 f"Native completion: {result['native_completion']}",
                 "Current liveness: unknown (offline status)",
                 f"Native shutdown recorded: {result['native_owned_processes_stopped_recorded']}",
                 f"Process receipts (retained): {json.dumps(result['process_records'])}",
                 f"Recorded terminal states: {result['terminal_states_recorded']}",
                 f"Simulation: {json.dumps(result['simulation'])}; qualification: {result['qualification']}",
                 f"Logs: {', '.join(result['logs'])}"]
        if result.get("failure"):
            lines.append(f"Recorded failure: {result['failure']}")
        if "recovery_capture" in result:
            lines.append("Recovery capture: " + ("enabled" if result["recovery_capture"] else "absent"))
        if result.get("recovery"):
            lines.append(f"Recovered from step {result['recovery']['step']}: {result['recovery']['source']}")
        if result["scheduler"]["query_command"]:
            lines.append("Read-only query on the original cluster: " + result["scheduler"]["query_command"])
        else:
            lines.append("Scheduler query: unavailable; inspect the retained submission/receipt records.")
        lines.extend("Evidence note: " + note for note in result["notes"])
        return "\n".join([*lines, "Next: " + result["next"]])
    if result.get("kind") == "native_communication_check":
        site = result.get("site", {})
        monitors = sorted({json.dumps({key: observation.get(key) for key in ("observation", "selected")}, sort_keys=True)
                           for rank in result.get("monitor_observations", []) for observation in rank})
        return (f"Communication check: {result['status']}\nCheck: {result['check']}\n"
                f"Implementation: {result.get('implementation', 'megatron-prelude')}\nNative source: {result['native_source']}\n"
                f"Site: {site.get('slurm', {}).get('account')}/{site.get('slurm', {}).get('partition')}\n"
                f"Image: {site.get('container', {}).get('image')}\n"
                f"Topology: {json.dumps(result.get('topology'))}\nShape [sequence, microbatch, hidden]: {result.get('shape')}\n"
                f"Exchanges: {result.get('exchanges')}\nPayload checks: {result.get('payload_checks', 'unavailable')}\n"
                f"Cross-host edges: {result.get('cross_host_edges', 'unavailable')}\n"
                f"Original step terminal: {result.get('original_step_terminal', False)}\n"
                f"Library identity: {result.get('library_identity_status', 'incomplete')}\n"
                f"Monitor observations: {monitors}\nExpected monitor: {result.get('expected_monitor')}\n"
                f"Simulation lineage: {json.dumps(result.get('simulation'))}; execution: {json.dumps(result.get('execution_simulation'))}\n"
                f"Reason: {result.get('reason')}; unsupported: {json.dumps(result.get('unsupported_reasons', []))}\n"
                f"Evidence: {result.get('report', result['logs'])}\nNext: {result['next']}")
    if result.get("kind") == "native_prime_run":
        return (f"Prime-RL run: {result['status']}\nPrepared run: {result['prepared']}\n"
                f"Evidence: {result['execution']}\nTraining observation: {result['training_observation_status']}\n"
                f"Qualification: {result['qualification']}\nSimulation: {result['simulation']}")
    if result.get("kind") == "native_prime_postrun":
        qualification = (f"Qualification: {result['qualification']}" if "qualification" in result
                         else f"Classification: {result['classification']}")
        return (f"Prime-RL postrun: {result['status']}\nEvidence: {result['result_path']}\n"
                f"{qualification}\nSimulation: {result['simulation']}")
    lines = ["SFT attempt: " + str(result["status"]), "Attempt: " + str(result["attempt"])]
    if result.get("phase"):
        lines.append("Phase: " + str(result["phase"]))
    for key, value in result.get("selected", {}).items():
        lines.append(key.capitalize() + ": " + str(value))
    if result.get("logs"):
        lines.append("Logs: " + str(result["logs"]))
    if result.get("collection"):
        lines.append("Evidence: " + str(result["collection"]))
    if result.get("collection_site"):
        lines.append("Collection site receipt: " + str(result["collection_site"]["receipt"]))
    if result.get("run_directory"):
        lines.append("Run outputs: " + str(result["run_directory"]))
    if result.get("next"):
        lines.append("Next: " + str(result["next"]))
    return "\n".join(lines)


def main(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    machine = "--json" in values
    try:
        options, rest = normalized(values)
        args = parser().parse_args(options + (rest or ["--help"]))
        if args.command == "qualification":
            if args.allocation:
                raise HubError("USAGE", "Qualification import/check is local; omit --allocation.")
            if args.action == "import":
                from .qualification_import import import_receipt
                result = import_receipt(args.workspace / args.path, args.workspace / args.output)
                display = (f"Imported {len(result['observations'])} scoped observations: {args.output}\n"
                           "Registry eligible: false. Review scope and gaps; add this file to the catalog's observations list.")
            else:
                from .qualification_registry import check_registry
                from .qualification_advice import describe
                result = check_registry(args.workspace / args.targets)
                display = describe(result)
            print(json.dumps({"ok": True, "result": result}, ensure_ascii=False, allow_nan=False)
                  if machine else display)
            return 0
        if args.command == "sft" and args.action == "communication":
            from . import sft_communication as communication

            action = args.communication_action
            if action != "status" and not args.allocation:
                raise HubError("USAGE", "Supply --allocation with an existing owned Slurm job ID.", "command")
            path = args.workspace / args.path
            if action == "run":
                result = communication.run_communication(path, args.workspace / args.output, args.allocation,
                    exchanges=args.exchanges, observe_monitor=args.observe_monitor, expected_monitor=args.expect_monitor)
            elif action == "finish":
                result = communication.finish_communication(path, args.allocation)
            else:
                result = communication.status_communication(path)
            result = {**result, "next": command_text(result["next"])}
            print(json.dumps({"ok": True, "result": result}, ensure_ascii=False, allow_nan=False)
                  if machine else summary(result))
            return 0 if action == "status" or result["status"] == "passed" else 1
        if args.command == "prime-rl":
            if args.action == "run":
                from .prime_rl_run import run_prepared
                result = run_prepared(args.workspace / args.path, bindings=args.workspace / args.bindings,
                                      allocation=args.allocation)
            elif args.action == "status":
                from .prime_rl_status import status_prepared
                result = status_prepared(args.workspace / args.path)
                result = {**result, "next": command_text(result["next"])}
            elif args.action == "resume":
                from .prime_rl_resume import resume_prepared
                result = resume_prepared(args.workspace / args.path, step=args.step,
                                         output=args.workspace / args.output,
                                         bindings=args.workspace / args.bindings, allocation=args.allocation,
                                         placement=args.workspace / args.placement if args.placement is not None else None)
            else:
                from .prime_rl_postrun_entrypoint import run_native_postrun
                result = run_native_postrun(args.workspace / args.path,
                                        bindings=args.workspace / args.bindings,
                                        evaluation_options=args.workspace / args.evaluation_options,
                                        output=args.workspace / args.output,
                                        allocation=args.allocation,
                                        inference=args.workspace / args.inference if args.inference is not None else None)
            print(json.dumps({"ok": True, "result": result}, ensure_ascii=False, allow_nan=False)
                  if machine else summary(result))
            return 0
        if args.action != "status" and not args.allocation:
            raise HubError("USAGE", "Supply --allocation with an existing owned Slurm job ID.", "command",
                           'Within an allocation, use --allocation "$SLURM_JOB_ID".')
        from . import sft_execution as service

        def progress(phase, attempt):
            print(f"{phase}: {attempt}", file=sys.stderr, flush=True)
            if phase == "created":
                status = service.status_sft(attempt)
                for key, value in status.get("selected", {}).items():
                    print(f"  {key.capitalize()}: {value}", file=sys.stderr, flush=True)
                if "qualification_advice" in status:
                    from .qualification_advice import brief
                    print(brief(status["qualification_advice"]), file=sys.stderr, flush=True)
            elif phase == "train":
                print(f"  Live logs: {attempt / 'training-logs'}", file=sys.stderr, flush=True)

        path = args.workspace / args.path
        if args.action == "run":
            if path.is_dir():
                path = path / "run.yaml"
            result = service.run_sft(path, args.workspace / args.bindings, args.allocation,
                                     data=args.workspace / args.data if args.data is not None else None,
                                     progress=progress,
                                     **({"qualification_targets": args.workspace / args.qualification_targets}
                                        if args.qualification_targets is not None else {}))
        elif args.action == "status":
            result = service.status_sft(path)
        elif args.action == "resume":
            result = service.resume_sft(path, args.allocation, progress=progress)
        else:
            result = service.finish_sft(path, args.allocation, progress=progress,
                collection_site=args.workspace / args.collection_site if args.collection_site is not None else None)
        if result.get("next"):
            result = {**result, "next": command_text(result["next"])}
        print(json.dumps({"ok": True, "result": result}, ensure_ascii=False, allow_nan=False)
              if machine else summary(result))
        return 0 if args.action == "status" or result["status"] == "completed" else 1
    except HubError as exc:
        exc = HubError(exc.code, exc.message, exc.location, command_text(exc.hint))
        print(json.dumps({"ok": False, "error": exc.as_dict()}) if machine else str(exc))
        return 2
    except (OSError, ValueError, TypeError, KeyError) as exc:
        hint = ("For import, choose a new --output in an existing directory; for check, verify --targets. Run hub qualification --help."
                if "qualification" in values else
                "Inspect the retained preparation and logs. Run hub prime-rl status --help; no evidence was changed."
                if "prime-rl" in values and "status" in values else
                "Retain failed outputs and inspect stage logs; use a fresh --output to retry. Run hub prime-rl postrun --help."
                if "prime-rl" in values else
                "Inspect retained logs with hub sft communication status CHECK; finish retries accounting and collection only."
                if "communication" in values else "Inspect the retained attempt with hub sft status ATTEMPT.")
        error = HubError("OPERATION_FAILED", str(exc), "command", command_text(hint))
        print(json.dumps({"ok": False, "error": error.as_dict()}) if machine else str(error))
        return 2
