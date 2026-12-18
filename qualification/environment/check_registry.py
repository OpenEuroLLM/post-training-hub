"""Warn about missing or changed runtime qualification for intended SFT targets."""

import argparse
import json
import sys

from prelude_hub.errors import HubError
from prelude_hub.qualification_registry import check_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--json", action="store_true", help="Print machine-readable results.")
    parser.add_argument("--github", action="store_true", help="Also emit GitHub warning annotations.")
    args = parser.parse_args()
    try:
        report = check_registry(args.targets)
    except (HubError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for result in report["results"]:
            details = ", ".join(result["differences"])
            print(f'{result["target"]}: {result["capability"]} — {result["status"]}' + (f" ({details})" if details else ""))
            for scope in result.get("scopes", []):
                print(f'  Scope: {scope["native_scope"]}; checkpoint {scope["checkpoint_content_id"]}')
                print(f'  Limits: {scope["limits"]}')
        print("Advisory only: reviewed evidence does not verify the current cluster or approve a release.")
    if args.github:
        for result in report["results"]:
            if result["status"] != "matched":
                text = f'{result["target"]}: {result["capability"]} = {result["status"]}; ' + ", ".join(result["differences"])
                text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
                print("::warning title=Runtime qualification::" + text, file=sys.stderr if args.json else sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
