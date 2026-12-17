"""Compare retained runtime smoke receipts using an explicitly reviewed policy."""

import argparse
import json
from pathlib import Path

from prelude_hub.environment_qualification import compare_environment_files

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-journal", type=Path)
    parser.add_argument("--candidate-journal", type=Path)
    args = parser.parse_args()
    result = compare_environment_files(
        args.baseline,
        args.candidate,
        args.policy,
        baseline_journal=args.baseline_journal,
        candidate_journal=args.candidate_journal,
    )
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(result["status"] + ": " + str(args.output))
    raise SystemExit(0 if result["status"] == "passed" else 1)
