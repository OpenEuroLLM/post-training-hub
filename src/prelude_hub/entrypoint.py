"""Choose the lightweight native controller before importing CPU/data dependencies."""

import sys
import json

from . import native_cli
from .errors import HubError


def main(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    if values[:1] == ["merge-checkpoints"]:
        from .merge_checkpoints import main as merge_main
        return merge_main(values[1:])
    if native_cli.handles(values):
        return native_cli.main(values)
    try:
        from .cli import main as full_main
    except ModuleNotFoundError as exc:
        error = HubError("CONTROLLER_DEPENDENCY", f"This command needs the installed hub environment ({exc.name} is missing).",
                         "command", "Run uv sync --locked, then use uv run hub with this command.")
        print(json.dumps({"ok": False, "error": error.as_dict()}) if "--json" in values else str(error))
        return 2
    if values == ["--help-all"]:
        values = ["--help"]
    return full_main(values)
