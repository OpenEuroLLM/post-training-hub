"""Warn about missing or changed runtime qualification for intended SFT targets."""

import argparse
import json
from pathlib import Path
import sys

from prelude_hub.errors import HubError
from prelude_hub.qualification_registry import check_registry


ADVISORY = "Advisory only: reviewed evidence does not verify the current cluster or approve a release."


def group_results(results):
    """Combine capabilities only when every other claim field is identical."""
    groups = {}
    for result in results:
        claim = {key: value for key, value in result.items() if key != "capability"}
        key = json.dumps(claim, sort_keys=True)
        if key not in groups:
            groups[key] = {**claim, "capabilities": []}
        groups[key]["capabilities"].append(result["capability"])
    return list(groups.values())


def plain(value):
    """Keep untrusted fields on one line, without terminal control characters."""
    return "".join(char if char.isprintable() else ascii(char)[1:-1] for char in str(value))


def scope_lines(result):
    lines = []
    for scope in result.get("scopes", []):
        lines.extend([
            f'Scope: {scope["native_scope"]}; checkpoint {scope["checkpoint_content_id"]}',
            f'Limits: {scope["limits"]}',
            f'Evidence: {scope["evidence"]}; outcome {scope["outcome"]}; simulation {scope["simulation"]}',
        ])
    for scope in result.get("related_scopes", []):
        lines.append(f'Related reviewed evidence (coverage unknown): {scope["evidence"]}; '
                     f'{scope["native_scope"]}; checkpoint {scope["checkpoint_content_id"]}; '
                     f'{scope["outcome"]}; simulation {scope["simulation"]}; {scope["limits"]}')
    for observation in result.get("related_observations", []):
        lines.append(f'Related observation (does not satisfy coverage): {observation["native_scope"]}; '
                     f'{observation["outcome"]}; real GPU {observation["real_gpu_execution"]}; '
                     f'simulation {observation["simulation"]}; cluster {observation["cluster"]}; '
                     f'import {observation["import_id"]}; differs: {", ".join(observation["coverage_differences"]) or "none in available identities"}; '
                     f'missing: {", ".join(observation["qualification_gaps"])}')
    return lines


def heading(result):
    details = ", ".join(result["differences"])
    return (f'{result["target"]}: {", ".join(result["capabilities"])} — {result["status"]}'
            + (f" ({details})" if details else ""))


def markdown(value):
    """Render plain text inside a table, without links, markup or extra cells."""
    return "".join(f"&#{ord(char)};" if char in "&<>\"'|\\`*_{}[]()#+-!~:@" else char
                   for char in plain(value))


def summary(groups):
    lines = ["## Runtime qualification", "", ADVISORY, "",
             "| Target | Capabilities | Status | Differences | Evidence scope and limits |",
             "| --- | --- | --- | --- | --- |"]
    for result in groups:
        cells = [result["target"], ", ".join(result["capabilities"]), result["status"],
                 "; ".join(result["differences"]), "; ".join(scope_lines(result))]
        lines.append("| " + " | ".join(markdown(cell) for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--json", action="store_true", help="Print machine-readable results.")
    parser.add_argument("--github", action="store_true", help="Also emit GitHub warning annotations.")
    parser.add_argument("--summary", metavar="FILE", help="Append a Markdown table to this file.")
    args = parser.parse_args()
    try:
        report = check_registry(args.targets)
        groups = group_results(report["results"])
        if args.summary:
            with Path(args.summary).open("a", encoding="utf-8") as output:
                output.write("\n" + summary(groups))
    except (HubError, OSError) as error:
        print("Error: " + plain(error), file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for result in groups:
            print("Target " + plain(heading(result)))
            for line in scope_lines(result):
                print("  " + plain(line))
        print(ADVISORY)
    if args.github:
        for result in groups:
            if result["status"] != "matched":
                text = plain("; ".join([heading(result), *scope_lines(result)]))
                text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
                print("::warning title=Runtime qualification::" + text, file=sys.stderr if args.json else sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
