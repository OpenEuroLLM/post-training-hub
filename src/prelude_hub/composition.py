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
    Simulated adapters bind literal python/python3 to this CLI's environment.
    Real adapters leave those names for the site's PATH, modules or container.
    """
    spec = load_config(path)
    fields(spec, {"schema_version", "training", "evaluation", "packaging", "preparation"}, {"schema_version"}, "adapters")
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1:
        raise HubError("SCHEMA_VERSION", "Use adapter schema_version: 1.", "adapters.schema_version")
    if not ({"training", "evaluation", "packaging", "preparation"} & set(spec)):
        raise HubError("ADAPTER_CONFIG", "Configure at least one training, evaluation or packaging bridge.", "adapters")
    chosen = {"trainer": ShimTrainer(), "evaluator": ShimEvaluationAdapter()}
    for role, name, factory in (("training", "trainer", CommandTrainer),
                                ("evaluation", "evaluator", CommandEvaluationAdapter)):
        if role not in spec:
            continue
        value = spec[role]
        extra = {"runtime"} if role == "training" else {"tokenizer", "tokenizer_manifest", "template"}
        fields(value, {"implementation", "simulation", "command"} | extra,
               {"implementation", "simulation", "command"}, "adapters." + role)
        if (not isinstance(value["implementation"], str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*@[A-Za-z0-9][A-Za-z0-9._-]*", value["implementation"])
                or type(value["simulation"]) is not bool or not isinstance(value["command"], list)
                or not value["command"] or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in value["command"])):
            raise HubError("ADAPTER_CONFIG", "Use a versioned implementation ID, an explicit simulation boolean and a nonempty argv list.", "adapters." + role)
        argv = []
        for index, arg in enumerate(value["command"]):
            if index == 0 and arg in {"python", "python3"} and value["simulation"]:
                argv.append(sys.executable)
            elif Path(arg).suffix in {".py", ".sh"} or (index == 0 and "/" in arg):
                candidate = _command_path(path, arg)
                if not candidate.is_file():
                    raise HubError("ADAPTER_PATH", "The adapter wrapper is missing or not a regular file.", str(candidate),
                                   "Put local wrappers beside the adapter config. For worker Python, use python3 and select its PATH, modules or container in the site.")
                argv.append(str(candidate))
            else:
                argv.append(arg)
        if role == "training" and "runtime" in value:
            from .gpu_adapters import GpuTrainer
            from .gpu_training import ADAPTER, runtime_identity
            if value["simulation"] or value["implementation"] != ADAPTER:
                raise HubError("ADAPTER_CONFIG", "A GPU runtime requires transformers-single-gpu@1 and simulation: false.")
            runtime = load_config(_relative(path, value["runtime"]))
            runtime_identity(runtime)
            if runtime["model"]["kind"] == "local_pretrained":
                runtime["model"]["path"] = str(_relative(_relative(path, value["runtime"]), runtime["model"]["path"]))
            chosen[name] = GpuTrainer(tuple(argv), runtime)
        elif role == "evaluation" and extra & set(value):
            from .gpu_adapters import GpuEvaluator
            from .gpu_evaluation import ADAPTER
            from .config import load_mapping
            if value["simulation"] or value["implementation"] != ADAPTER or not {"tokenizer", "tokenizer_manifest"} <= set(value):
                raise HubError("ADAPTER_CONFIG", "GPU evaluation requires pinned tokenizer files, transformers-greedy-screen@1 and simulation: false.")
            chosen[name] = GpuEvaluator(tuple(argv), tokenizer=_relative(path, value["tokenizer"]),
                files=load_mapping(_relative(path, value["tokenizer_manifest"])),
                template=_relative(path, value["template"]) if "template" in value else None)
        else:
            chosen[name] = factory(tuple(argv), simulation=value["simulation"], adapter_id=value["implementation"])
    if "packaging" in spec:
        from .wp3 import Wp3PackerAdapter
        value = spec["packaging"]
        fields(value, {"command", "runtime_identity"}, {"command", "runtime_identity"}, "adapters.packaging")
        argv = value["command"]
        if not isinstance(argv, list) or not argv or any(not isinstance(arg, str) or not arg for arg in argv):
            raise HubError("ADAPTER_CONFIG", "Packaging command must be a nonempty argv list.")
        argv = [str(_command_path(path, arg))
                if Path(arg).suffix in {".py", ".sh"} or (index == 0 and "/" in arg) else arg
                for index, arg in enumerate(argv)]
        chosen["packager"] = Wp3PackerAdapter(tuple(argv), runtime_identity=value["runtime_identity"])
    if "preparation" in spec:
        from .preparation_adapters import PreludePreparer, ReferenceGpuPreparer
        from .config import load_mapping
        value = spec["preparation"]
        fields(value, {"implementation", "tokenizer", "tokenizer_manifest", "template", "max_tokens"},
               {"implementation"}, "adapters.preparation")
        if value["implementation"] == "reference-gpu-preparation@1":
            fields(value, {"implementation"}, {"implementation"}, "adapters.preparation")
            chosen["preparer"] = ReferenceGpuPreparer()
        elif value["implementation"] == "prelude-consumer-preparation@1":
            fields(value, {"implementation", "tokenizer", "tokenizer_manifest", "template", "max_tokens"},
                   {"implementation", "tokenizer", "tokenizer_manifest", "template"}, "adapters.preparation")
            chosen["preparer"] = PreludePreparer(_relative(path, value["tokenizer"]),
                load_mapping(_relative(path, value["tokenizer_manifest"])), _relative(path, value["template"]),
                max_tokens=value.get("max_tokens", 8192))
        else:
            raise HubError("ADAPTER_CONFIG", "Choose prelude-consumer-preparation@1 or reference-gpu-preparation@1.")
    describe_adapters(chosen["trainer"], chosen["evaluator"])
    return chosen


def _relative(config: Path, value: str) -> Path:
    if not isinstance(value, str) or not value:
        raise HubError("ADAPTER_PATH", "Use an explicit file or directory path.")
    return (config.resolve().parent / value).resolve()


def _command_path(config: Path, value: str) -> Path:
    # The invocation path selects a virtual environment and may also be used
    # by wrappers to locate adjacent files; dereferencing it changes execution.
    return (config.resolve().parent / value).absolute()
