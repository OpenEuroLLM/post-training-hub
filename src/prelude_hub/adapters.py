"""Small, explicit adapter identities; registration is ordinary Python injection."""
from copy import deepcopy
from pathlib import Path

from .errors import HubError
from .identity import bytes_digest, canonical_json


def command_descriptor(role: str, argv: tuple[str, ...], simulation: bool, identity: str) -> dict:
    if (role not in {"training", "evaluation"} or not isinstance(argv, (tuple, list)) or not argv
            or any(not isinstance(value, str) or not value for value in argv)
            or not isinstance(identity, str) or not identity.strip() or type(simulation) is not bool):
        raise HubError("ADAPTER_DESCRIPTOR", "Supply an adapter role, versioned identity, explicit simulation flag and argv.")
    command = []
    for index, value in enumerate(argv):
        path = Path(value)
        if path.suffix in {".py", ".sh"} and path.is_file():
            command.append({"script_sha256": bytes_digest(path.read_bytes())})
        else:
            command.append(path.name if index == 0 else value)
    return {"contract": f"prelude.{role}@1", "implementation": identity,
            "simulation": simulation, "configuration": {"command": command}}


def describe_adapters(trainer, evaluator) -> dict:
    descriptors = {}
    for role, adapter in (("training", trainer), ("evaluation", evaluator)):
        try:
            descriptor = adapter.descriptor()
        except Exception as exc:
            raise HubError("ADAPTER_DESCRIPTOR", "The adapter must expose descriptor() with its immutable configuration.", role,
                           "Implement the small TrainingAdapter/EvaluationAdapter contract before injecting it.") from exc
        if (not isinstance(descriptor, dict)
                or set(descriptor) != {"contract", "implementation", "simulation", "configuration"}
                or descriptor["contract"] != f"prelude.{role}@1"
                or not isinstance(descriptor["implementation"], str) or not descriptor["implementation"].strip()
                or type(descriptor["simulation"]) is not bool or not isinstance(descriptor["configuration"], dict)):
            raise HubError("ADAPTER_DESCRIPTOR", "Adapter descriptor has missing, unknown or incompatible fields.", role)
        canonical_json(descriptor)
        if not descriptor["simulation"]:
            raise HubError("UNQUALIFIED_ADAPTER", "The CPU reference controller accepts qualified simulation adapters only.", role,
                           "Keep real adapters outside this controller until their producer and execution qualification exists.")
        descriptors[role] = deepcopy(descriptor)
    return descriptors
