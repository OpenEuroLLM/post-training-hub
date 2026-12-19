"""Review retained SFT runtime observations without accessing a cluster."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from prelude_hub.errors import HubError
from prelude_hub.native_runtime_review import review_collection


ADVISORY = (
    "Runtime qualification and registry unchanged. This review checks saved records, "
    "not the live runtime or training accuracy."
)


def plain(value):
    return "".join(char if char.isprintable() else ascii(char)[1:-1] for char in str(value))


def human(report):
    complete = report["status"] == "observations_complete"
    expected = report["expected_ranks"]
    exit_code = report["process_exit_code"]
    lines = ["Retained runtime observations: " + ("complete" if complete else "incomplete")
             + " (not runtime-qualified)",
             "Training outcome: " + plain(report["training_status"])
             + f" (exit {exit_code if exit_code is not None else 'unknown'})",
             f"Ranks with usable observations: {len(report['complete_ranks'])}/"
             + (str(expected) if expected is not None else "unknown")
             + f" ({len(report['observed_ranks'])} ranks observed)",
             f"Earlier traces excluded: {report['excluded_traces']}; "
             f"unattributed traces: {report['unattributed_traces']}",
             "Simulation: " + {True: "true (synthetic lineage)", False: "false", None: "unknown"}[report["simulation"]]]
    for gap in report["gaps"]:
        location = f"rank {gap['rank']}: " if "rank" in gap else ""
        stage_names = {"trainer_attached_before_training": "trainer attached, before training",
                       "after_first_training_microstep": "after first training microstep"}
        stage = " (" + stage_names.get(gap["stage"], gap["stage"]) + ")" if "stage" in gap else ""
        lines.append("Observation gap: " + plain(location + gap["code"].replace("_", " ") + stage))
    lines.append(f"Qualification gaps: {len(report['qualification_gaps'])} (details in --json)")
    lines.append(ADVISORY)
    return "\n".join(lines)


def retain(output, collection, raw):
    """Publish a new complete report; preserve an existing file and its collection."""
    output = Path(output).absolute()
    try:
        inside = output.resolve().is_relative_to(Path(collection).resolve())
    except RuntimeError:
        raise HubError("RUNTIME_REVIEW_OUTPUT", "Use an output path without a symbolic-link loop.") from None
    if inside:
        raise HubError("RUNTIME_REVIEW_OUTPUT", "Save the review outside its immutable collection.")
    # Linking publishes complete bytes and refuses any existing destination.
    with tempfile.NamedTemporaryFile(prefix=".runtime-review-", dir=output.parent) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path, help="Retained SFT collection directory.")
    parser.add_argument("--json", action="store_true", help="Print the diagnostic report as JSON.")
    parser.add_argument("--output", type=Path, help="Also save JSON to a new file outside the collection.")
    args = parser.parse_args(argv)
    operation = "read the collection"
    try:
        report = review_collection(args.collection)
        raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        if args.output is not None:
            operation = "save the new review"
            retain(args.output, args.collection, raw)
    except HubError as error:
        print("Error: " + plain(error.message), file=sys.stderr)
        if error.code == "NATIVE_RUNTIME_REVIEW":
            print("Use an intact collection after its writer has stopped. "
                  "Recollect damaged evidence into a new directory.", file=sys.stderr)
        return 2
    except OSError as error:
        # Filesystem exceptions can contain private path and credential strings.
        print(f"Error: cannot {operation} (errno {error.errno}). "
              "Check file access and choose an unused output outside the collection.", file=sys.stderr)
        return 2
    print(raw.decode().rstrip() if args.json else human(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
