"""Inventory an operator-authored operational profile using the Hub's checks.

Edit paths, argv, observed interpreter/launcher hashes and resources first.
Only the values of pinned_files/source_roots are generated here. No launch,
provider selection, resource discovery or qualification takes place.
"""

import argparse
import json
from pathlib import Path
import tempfile

from prelude_hub.pinned_files import file_entry
from prelude_hub.execution import Site
from prelude_hub.prime_rl_postrun_entrypoint import _inventory, _json, _need, _profile


def pin(template, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a fresh operational profile path")
    profile, _ = _json(template)
    _need(isinstance(profile.get("stages"), dict), "Expected a mapping.", "stages")
    roots = profile["source_roots"]
    if any(output.resolve().is_relative_to(Path(root).resolve()) for root in roots):
        raise ValueError("Keep the generated profile outside every inventoried source root")
    site = Site.from_dict(profile["site"], base=output.parent)
    if any(
        path.resolve().is_relative_to(Path(root).resolve())
        for path in (site.work_root, site.storage_root)
        for root in roots
    ):
        raise ValueError("Keep execution work/storage roots outside every inventoried source root")
    profile["source_roots"] = {
        name: _inventory(Path(name), links=True, source_roots=roots) for name in roots
    }
    profile["pinned_files"] = {name: file_entry(Path(name)) for name in profile["pinned_files"]}
    # Validate in the output directory so relative site paths have their final meaning.
    with tempfile.NamedTemporaryFile(
        mode="w", prefix=".profile-check-", dir=output.parent
    ) as stream:
        candidate = Path(stream.name)
        stream.write(json.dumps(profile, indent=2, allow_nan=False) + "\n")
        stream.flush()
        if "recovery" in profile["stages"]:
            _profile(candidate, readback=False, recovery=True)
        elif "training" in profile["stages"]:
            _profile(candidate, readback=False, training=True)
        if not profile["stages"] or set(profile["stages"]) - {"training", "recovery"}:
            _profile(candidate, readback="readback" in profile["stages"], training=False)
    with output.open("x") as stream:
        json.dump(profile, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pin(args.template, args.output)


if __name__ == "__main__":
    main()
