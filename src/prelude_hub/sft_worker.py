"""Container-only SFT preparation and collection for the small run service."""

import json
from pathlib import Path
import sys

from .errors import HubError
from .identity import bytes_digest, canonical_json, digest


def execute(request):
    from .native_config_io import load_mapping
    from .store import _read_regular, _write

    root = Path(request["attempt"])
    if request["action"] == "prepare":
        from .sft_run import _run, prepare_sft_run
        from .sft_implementation import require_preparation, resolve_implementation

        original = Path(request["run"])
        descriptor, _, pins = _run(original)
        implementation = resolve_implementation(descriptor)
        require_preparation(implementation)
        if implementation["name"] != request.get("implementation", "post-training-trl"):
            raise HubError("SFT_IMPLEMENTATION", "Authored implementation differs from the native owner bindings; choose matching bindings before preparation.", str(original))
        authored = root / "authored"
        authored.mkdir()
        for name, pin in pins.items():
            raw = _read_regular(original.parent / name)
            if {"sha256": bytes_digest(raw), "bytes": len(raw)} != pin:
                raise HubError("SFT_INPUT_CHANGED", "Authored input changed while snapshotting.", name)
            _write(authored / name, raw)
        # Preserve legal lexical references such as sub/../model.yaml.
        descriptor = load_mapping(authored / original.name)
        for key in ("model", "native_config", *(("source",) if "source" in descriptor else ())):
            (authored / descriptor[key]).parent.mkdir(parents=True, exist_ok=True)
        if _run(authored / original.name)[2] != pins:
            raise HubError("SFT_INPUT_CHANGED", "Authored snapshot differs from its validated inputs.")
        _write(root / "authored.json", canonical_json({"run": original.name, "files": pins}))
        result = prepare_sft_run(authored / original.name, root / "bindings.json", root / "handoff")
    elif request["action"] == "collect":
        from .sft_run import collect_sft

        result = collect_sft(root / "handoff", Path(request["output"]),
                                  execution_receipt=root / "process-result.json")
    else:
        raise HubError("SFT_WORKER_ACTION", "Unsupported native SFT worker action.")
    _write(Path(request["result"]), canonical_json({"result": result, "result_id": digest(result)}))
    return result


def main(argv=None):
    from .native_config_io import load_mapping

    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        raise HubError("SFT_WORKER_USAGE", "The internal worker requires one request file.")
    result = execute(load_mapping(args[0]))
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
