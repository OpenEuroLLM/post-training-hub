"""Join explicit asset bindings with native-validated role receipt hashes."""

import argparse
import json
from pathlib import Path

from prime_rl.utils.native_bf16_recipe import recipe_from_receipts

FIELDS = {
    "provider_sha256": "NATIVE_PROVIDER_SHA256",
    "interface_sha256": "NATIVE_INTERFACE_SHA256",
    "trainer_runtime_sha256": "NATIVE_TRAINER_RUNTIME_SHA256",
    "sampler_runtime_sha256": "NATIVE_SAMPLER_RUNTIME_SHA256",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--trainer-receipt", type=Path, required=True)
    parser.add_argument("--sampler-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    options = recipe_from_receipts(
        json.loads(args.trainer_receipt.read_text()), json.loads(args.sampler_receipt.read_text())
    )
    bindings = json.loads(args.assets.read_text())
    bindings.update({name: options[field] for field, name in FIELDS.items()})
    with args.output.open("x") as stream:
        json.dump(bindings, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
