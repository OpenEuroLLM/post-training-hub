"""Retain native NCCL evidence without interpreting the transfer protocol."""

from pathlib import Path
import re

from . import prime_rl_postrun as service


def retain_transfers(completion, prepared, inventory, pins):
    """Check referenced bytes and joins; native verification owns transport semantics."""
    nccl = completion.get("plan", {}).get("nccl")
    transfers = completion.get("transfer_receipts", [])
    need = service._need
    need(isinstance(transfers, list), "Native transfer receipts must be a list.")
    if nccl is None:
        need(not transfers, "Native transfer receipts require an authored component NCCL plan.")
        return {}
    need(completion["schema_version"] == 2 and isinstance(nccl, dict) and bool(transfers),
         "Native NCCL completion requires its component plan and transfer receipts.")
    identities, receipts = set(), set()
    for transfer in transfers:
        identity, receipt = transfer["transfer_id"], transfer["trainer_receipt"]
        need(isinstance(identity, str) and bool(identity) and identity not in identities
             and isinstance(receipt, str) and re.fullmatch(r"[0-9a-f]{64}", receipt)
             and receipt not in receipts, "Native transfer identities and trainer receipts must be unique.")
        identities.add(identity)
        receipts.add(receipt)
        record = transfer["files"]
        directory = Path(record["directory"])
        need(directory.is_absolute() and directory == directory.resolve()
             and directory.is_relative_to(prepared / "run/broadcasts") and directory.name == identity,
             "Native transfer inventory must remain in its prepared broadcast directory.")
        files = inventory(record)
        service._require_files(directory, files)
        for name, entry in files.items():
            pins[str(directory / name)] = {**entry, "sha256": "sha256:" + entry["sha256"]}
    joined = completion["observation"].get("joined_samples")
    need(isinstance(joined, list) and bool(joined), "Native NCCL completion lacks joined samples.")
    for sample in joined:
        references = sample.get("trainer_transfer_receipts")
        steps = sample.get("trainer_transfer_steps")
        need(isinstance(references, list) and bool(references)
             and all(isinstance(ref, str) and ref in receipts for ref in references)
             and isinstance(steps, list) and bool(steps)
             and all(type(step) is int and step >= 0 for step in steps),
             "Native NCCL sample lacks retained trainer transfer references or steps.")
    return {"nccl": nccl, "transfer_receipts": transfers, "joined_samples": joined}
