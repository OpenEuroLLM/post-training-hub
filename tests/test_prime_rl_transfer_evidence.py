"""Synthetic NCCL metadata at the full Hub completion boundary; no GPU claims."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from prelude_hub.errors import HubError
from prelude_hub import prime_rl_completion as completion
from prelude_hub.prime_rl_transfer_evidence import retain_transfers
from prepared_rl_fixture import digest, inventory, pin, save
from test_prime_rl_component_completion import case as case
from test_prime_rl_component_boundaries import complete_component as complete_component, read_component
from test_prime_rl_component_services import services, retain


def nccl_case(case, lineage=...):
    case = services(case, replicas=2, per_node=2, judge=False)
    prepared, report = case["prepared"], case["report"]
    if lineage is not ...:
        directory = Path(report["parent"]["directory"])
        save(directory / "PROVENANCE.json", {"simulation": lineage})
        report["parent"] = inventory(directory)
        save(prepared / "parent.json", report["parent"])
        case["handoff"]["files"]["parent.json"] = pin(prepared / "parent.json")["sha256"]
    plan = report["plan"]
    plan["nccl"] = {"type": "nccl", "host": "node0", "port": 29501, "timeout": 1200,
                    "inference_world_size": 2, "quantize_in_weight_transfer": False}
    save(prepared / "handoff.json", case["handoff"])
    report["prepared"]["handoff"] = pin(prepared / "handoff.json")
    for document in (case["bootstrap"], case["launch"], case["global_lifecycle"],
                     *case["preflights"], *case["lifecycles"], *case["ready"].values()):
        document["binding"].update(plan_sha256=digest(plan),
                                  parent_content_sha256=report["parent"]["content_sha256"],
                                  prepared_handoff_sha256=report["prepared"]["handoff"]["sha256"])
        if "parent" in document:
            document["parent"] = report["parent"]
    case["receipt"]["input_ids"].append("sha256:" + report["prepared"]["handoff"]["sha256"])
    report["transfer_receipts"] = []
    joined = []
    for step in (0, 1):
        identity = f"00000000-0000-0000-0000-{step:012d}"
        directory = prepared / f"run/broadcasts/step_{step}/nccl" / identity
        save(directory / "descriptor.json", {"synthetic": True, "step": step})
        save(directory / "sender-completed.json", {"synthetic": True, "stream_sha256": digest(step)})
        receipt = digest(["trainer_transfer", step])
        report["transfer_receipts"].append({"transfer_id": identity, "trainer_receipt": receipt,
                                            "files": inventory(directory)})
        joined.append({"step": step + 1, "trainer_transfer_receipts": [receipt],
                       "trainer_transfer_steps": [step], "trainer_broadcast_receipts": [],
                       "trainer_broadcast_steps": [], "observed_trainer_reload": step > 0})
    report["observation"].update(joined_samples=joined, samples_from_observed_trainer_reload=1)
    retain(case)
    return case


@pytest.mark.parametrize("lineage", [None, False, True])
def test_full_reader_retains_authored_plan_transfer_bytes_and_startup_distinction(complete_component, lineage):
    case = nccl_case(complete_component, lineage)
    report = case["report"]
    before = deepcopy(report)
    result = read_component(case)
    assert result["simulation"] is True
    # Native parent inventory binds provenance bytes; it does not assert lineage fields.
    parent = result["summary"]["parent"]
    provenance = Path(parent["directory"]) / "PROVENANCE.json"
    assert json.loads(provenance.read_text())["simulation"] is lineage
    assert parent["files"]["PROVENANCE.json"] == {key: pin(provenance)[key] for key in ("sha256", "bytes")}
    assert "simulation" not in parent
    assert result["summary"]["qualification"] == "unassessed"
    for name, expected in (("nccl", report["plan"]["nccl"]),
                           ("transfer_receipts", report["transfer_receipts"]),
                           ("joined_samples", report["observation"]["joined_samples"])):
        assert result["summary"][name] == expected
    for transfer in report["transfer_receipts"]:
        record = transfer["files"]
        for name, entry in record["files"].items():
            assert result["pins"][str(Path(record["directory"]) / name)] == {
                **entry, "sha256": "sha256:" + entry["sha256"]}
    assert result["artifact_files"] == {role: report["artifacts"][role]["files"] for role in ("checkpoint", "export")}
    assert report == before


@pytest.mark.parametrize("lineage", [None, False, True])
def test_completion_cannot_invent_parent_lineage(complete_component, lineage):
    case = nccl_case(complete_component)
    case["report"]["parent"]["simulation"] = lineage
    for document in (case["bootstrap"], *case["preflights"]):
        document["parent"] = case["report"]["parent"]
    retain(case)
    with pytest.raises(HubError, match="different parent"):
        read_component(case)


@pytest.mark.parametrize("fault,message", [
    ("absent", "requires.*transfer receipts"), ("empty", "requires.*transfer receipts"),
    ("not_list", "must be a list"), ("no_plan", "authored component"),
    ("duplicate", "must be unique"), ("duplicate_receipt", "must be unique"),
    ("identity_type", "must be unique"), ("empty_identity", "must be unique"),
    ("receipt_type", "must be unique"), ("receipt_hash", "must be unique"),
    ("outside", "prepared broadcast"), ("relative", "prepared broadcast"),
    ("symlink", "prepared broadcast"), ("wrong_identity", "prepared broadcast"),
    ("unsafe", "incomplete or unsafe"), ("inventory_digest", "inventory identity"),
    ("corrupt", "expected inventory"), ("missing", "expected inventory"),
    ("joined_absent", "lacks joined samples"), ("joined_empty", "lacks joined samples"),
    ("refs_absent", "transfer references"), ("refs_empty", "transfer references"),
    ("ref_type", "transfer references"), ("unknown_receipt", "transfer references"),
    ("steps_absent", "transfer references"), ("steps_empty", "transfer references"),
    ("step_bool", "transfer references"), ("step_negative", "transfer references"),
])
def test_transfer_controls_fail_before_checkpoint_audit(complete_component, fault, message):
    case = nccl_case(complete_component)
    report, prepared = case["report"], case["prepared"]
    transfers = report["transfer_receipts"]
    first, second = transfers
    record = first["files"]
    sample = report["observation"]["joined_samples"][0]
    if fault == "absent":
        del report["transfer_receipts"]
    elif fault == "empty":
        transfers.clear()
    elif fault == "not_list":
        report["transfer_receipts"] = {}
    elif fault == "no_plan":
        del report["plan"]["nccl"]
        # Exercise metadata boundary directly; the full reader separately binds plan hashes.
        with pytest.raises(HubError, match=message):
            retain_transfers(report, prepared, lambda value: value["files"], {})
        return
    elif fault == "duplicate":
        transfers.append(deepcopy(first))
    elif fault == "duplicate_receipt":
        second["trainer_receipt"] = first["trainer_receipt"]
    elif fault in ("identity_type", "empty_identity"):
        first["transfer_id"] = 1 if fault == "identity_type" else ""
    elif fault in ("receipt_type", "receipt_hash"):
        first["trainer_receipt"] = None if fault == "receipt_type" else "bad"
    elif fault in ("outside", "relative", "wrong_identity"):
        record["directory"] = {"outside": str(prepared.parent / first["transfer_id"]),
                               "relative": "relative", "wrong_identity": str(prepared / "run/broadcasts/wrong")}[fault]
    elif fault == "symlink":
        link = prepared / "run/broadcasts/link"
        link.symlink_to(Path(record["directory"]).parent)
        record["directory"] = str(link / first["transfer_id"])
    elif fault == "unsafe":
        record["files"]["../bad"] = record["files"].pop("descriptor.json")
    elif fault == "inventory_digest":
        record["content_sha256"] = "0" * 64
    elif fault in ("corrupt", "missing"):
        path = Path(record["directory"]) / "descriptor.json"
        path.write_text("changed") if fault == "corrupt" else path.unlink()
    elif fault in ("joined_absent", "joined_empty"):
        report["observation"]["joined_samples"] = None if fault == "joined_absent" else []
    elif fault.startswith("refs_"):
        sample["trainer_transfer_receipts"] = None if fault == "refs_absent" else []
    elif fault in ("ref_type", "unknown_receipt"):
        sample["trainer_transfer_receipts"] = [3 if fault == "ref_type" else "f" * 64]
    elif fault.startswith("steps_"):
        sample["trainer_transfer_steps"] = None if fault == "steps_absent" else []
    else:
        sample["trainer_transfer_steps"] = [True if fault == "step_bool" else -1]
    save(prepared / "run-completion.json", report)
    for reader in (completion.plan_completion, completion.load_completion):
        with pytest.raises(HubError, match=message):
            reader(prepared, prepared / "execution/receipt.json", prepared / "execution/terminal.json")


@pytest.mark.parametrize("schema,nccl", [(1, {}), (2, "nccl")])
def test_transfer_metadata_requires_component_plan(schema, nccl, tmp_path):
    with pytest.raises(HubError, match="component plan"):
        retain_transfers({"schema_version": schema, "plan": {"nccl": nccl}, "transfer_receipts": [{}]},
                        tmp_path, None, {})


def test_filesystem_completion_keeps_its_existing_summary(complete_component):
    before = read_component(complete_component)
    complete_component["report"]["transfer_receipts"] = []
    save(complete_component["prepared"] / "run-completion.json", complete_component["report"])
    after = read_component(complete_component)
    assert not {"nccl", "transfer_receipts", "joined_samples"} & after["summary"].keys()
    for value in (before, after):
        value["summary"].pop("training_completion_sha256")
        value["pins"].pop(str(complete_component["prepared"] / "run-completion.json"))
    assert before == after
