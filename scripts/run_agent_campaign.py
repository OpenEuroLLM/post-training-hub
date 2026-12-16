#!/usr/bin/env python3
"""Opt-in live-model campaigns; all player tools remain offline and sandboxed."""
import argparse
import json
from pathlib import Path

from prelude_hub.agent_lab import DEFAULT_MAX_TURNS, DEFAULT_MAX_TOOL_CALLS, STANDALONE_SCENARIOS, EXTENSION_CAMPAIGNS, run_campaign
from prelude_hub.errors import HubError
from prelude_hub.lab_matrix import run_matrix, verify_matrix

parser = argparse.ArgumentParser(description=__doc__)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--matrix", action="store_true", help="Complete frozen-candidate Luna/Terra acceptance, including both review directions")
mode.add_argument("--verify-matrix", type=Path, help="Independently regrade retained evidence without model inference")
parser.add_argument("--model", action="append", help="Exact provider model; repeat for targeted trials")
parser.add_argument("--reviewer-model", help="Exact provider model for a separate fresh review-handoff session")
parser.add_argument("--scenario", action="append", choices=sorted([*STANDALONE_SCENARIOS, *EXTENSION_CAMPAIGNS, "release_campaign", "review_handoff"]))
parser.add_argument("--output", type=Path, default=Path(".hub/lab"))
parser.add_argument("--max-turns", type=int, help="Model turns per actor/act (default: 48)")
parser.add_argument("--max-tool-calls", type=int, help="Tool calls per actor/act (default: 96)")
parser.add_argument("--seed", type=int, action="append", help="Task seed; repeat for complete matrices (default: 42)")
parser.add_argument("--workers", type=int, help="Concurrent matrix cells (default: 2)")
args = parser.parse_args()
if any(value is not None and value < 1 for value in (args.max_turns, args.max_tool_calls)):
    parser.error("Turn and tool-call limits must be positive integers.")
repository = Path(__file__).resolve().parents[1]
if args.matrix or args.verify_matrix:
    if args.model or args.scenario or args.reviewer_model:
        parser.error("Matrix modes choose their complete model/scenario plan; omit targeted trial options.")
    if args.verify_matrix and (args.seed or args.workers is not None or args.max_turns is not None or args.max_tool_calls is not None or args.output != Path(".hub/lab")):
        parser.error("Verification uses retained settings; omit seed, workers, max-turns, max-tool-calls and output.")
else:
    if not args.model or not args.scenario:
        parser.error("Choose --matrix, --verify-matrix DIRECTORY, or both --model and --scenario.")
    if args.workers is not None or len(args.seed or []) > 1:
        parser.error("Workers and repeated seeds are matrix options.")
    if ("review_handoff" in args.scenario) != bool(args.reviewer_model):
        parser.error("Use --reviewer-model exactly when selecting review_handoff.")
try:
    if args.verify_matrix:
        result = verify_matrix(repository, args.verify_matrix)
    elif args.matrix:
        result = run_matrix(repository, args.output, seeds=args.seed, max_turns=args.max_turns if args.max_turns is not None else DEFAULT_MAX_TURNS,
                            max_tool_calls=args.max_tool_calls if args.max_tool_calls is not None else DEFAULT_MAX_TOOL_CALLS,
                            workers=args.workers if args.workers is not None else 2)
    else:
        result = run_campaign(repository, args.output, args.model, args.scenario,
                              max_turns=args.max_turns if args.max_turns is not None else DEFAULT_MAX_TURNS,
                              max_tool_calls=args.max_tool_calls if args.max_tool_calls is not None else DEFAULT_MAX_TOOL_CALLS,
                              reviewer_model=args.reviewer_model, seed=(args.seed or [42])[0])
except HubError as exc:
    print(json.dumps({"ok": False, "error": exc.as_dict()}, indent=2))
    raise SystemExit(1) from exc
print(json.dumps(result, indent=2))
raise SystemExit(0 if result["all_passed"] else 1)
