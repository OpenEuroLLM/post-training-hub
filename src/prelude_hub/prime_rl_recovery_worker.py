"""Runtime-only delegation to the native stopped-attempt recovery owner.

This file is executed by the pinned runtime adapter, never imported by the Hub
controller. Native modules own every checkpoint and frozen-science decision.
"""
import json
from pathlib import Path
import sys


def execute(request_path):
    from prime_rl.utils.checkpoint_recovery import seal
    from prime_rl.utils.prepare_components import prepare

    request = json.loads(Path(request_path).read_text())
    source, output = Path(request["prepared"]), Path(request["output"])
    manifest = Path(request_path).parent / "recovery.json"
    seal(source, request["step"], manifest)
    prepare(trainer=source / "trainer.template.toml", orchestrator=source / "orchestrator.template.toml",
            inference=source / "inference.template.toml", deployment=source / "deployment.template.toml",
            judge=source / "judge.template.toml" if request["judge"] else None,
            bindings=Path(request["placement"]), output=output, pin_parent=True, recovery=manifest)


if __name__ == "__main__":
    execute(sys.argv[1])
