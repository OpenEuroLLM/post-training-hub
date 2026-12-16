"""Authored command bridges use the same ports as ordinary Python injection."""
from pathlib import Path
import re
import sys

from .adapters import describe_adapters
from .config import fields, load_config
from .errors import HubError
from .evaluation import CommandEvaluationAdapter, ShimEvaluationAdapter
from .training import CommandTrainer, ShimTrainer


SCHEMA = {
    "schema_version": 1,
    "training": {"implementation": "reference-command-training@1", "simulation": True,
                 "command": ["python", "-m", "prelude_hub.worker", "train"]},
    "evaluation": {"implementation": "reference-command-evaluation@1", "simulation": True,
                   "command": ["python", "-c", "from prelude_hub.evaluation import worker_main; raise SystemExit(worker_main())"]},
}


def load_adapters(path: Path) -> dict:
    """Resolve local wrapper paths relative to this file, never a worker's cwd.

    No module imports, shell expansion or execution happens while loading. The
    existing adapter descriptor binds wrapper contents when freezing and running.
    The literal python/python3 executable selects this CLI's installed environment.
    """
    spec = load_config(path)
    fields(spec, {"schema_version", "training", "evaluation"}, {"schema_version"}, "adapters")
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1:
        raise HubError("SCHEMA_VERSION", "Use adapter schema_version: 1.", "adapters.schema_version")
    if not ({"training", "evaluation"} & set(spec)):
        raise HubError("ADAPTER_CONFIG", "Configure at least one training or evaluation bridge.", "adapters")
    chosen = {"trainer": ShimTrainer(), "evaluator": ShimEvaluationAdapter()}
    for role, name, factory in (("training", "trainer", CommandTrainer),
                                ("evaluation", "evaluator", CommandEvaluationAdapter)):
        if role not in spec:
            continue
        value = spec[role]
        fields(value, {"implementation", "simulation", "command"},
               {"implementation", "simulation", "command"}, "adapters." + role)
        if (not isinstance(value["implementation"], str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*@[A-Za-z0-9][A-Za-z0-9._-]*", value["implementation"])
                or type(value["simulation"]) is not bool or not isinstance(value["command"], list)
                or not value["command"] or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in value["command"])):
            raise HubError("ADAPTER_CONFIG", "Use a versioned implementation ID, an explicit simulation boolean and a nonempty argv list.", "adapters." + role)
        argv = []
        for index, arg in enumerate(value["command"]):
            if index == 0 and arg in {"python", "python3"}:
                argv.append(sys.executable)
            elif Path(arg).suffix in {".py", ".sh"} or (index == 0 and "/" in arg):
                candidate = Path(arg) if Path(arg).is_absolute() else path.resolve().parent / arg
                if not candidate.is_file():
                    raise HubError("ADAPTER_PATH", "The adapter wrapper is missing or not a regular file.", str(candidate),
                                   "Put the wrapper beside the adapter config, or use an explicit path relative to that config.")
                argv.append(str(candidate.resolve()))
            else:
                argv.append(arg)
        chosen[name] = factory(tuple(argv), simulation=value["simulation"], adapter_id=value["implementation"])
    describe_adapters(chosen["trainer"], chosen["evaluator"])
    return chosen
