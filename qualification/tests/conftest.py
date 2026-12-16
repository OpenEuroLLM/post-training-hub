"""Independent, explicit CPU consumer qualification; missing inputs fail."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import pytest

from prelude_hub.consumer import acquire_files
from prelude_hub.identity import bytes_digest
from prelude_hub.store import ArtifactStore

ROOT = Path(__file__).resolve().parents[2]
RESULTS = []


@pytest.fixture(scope="session")
def inputs():
    manifest = json.loads((ROOT / "qualification/inputs.json").read_text())
    directory = Path(os.environ.get("PRELUDE_CONSUMER_CACHE", ROOT / ".hub/consumer-inputs"))
    return acquire_files(manifest, directory, download=os.environ.get("PRELUDE_CONSUMER_DOWNLOAD") == "1")


@pytest.fixture
def tokenizer(inputs):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(inputs["qwen/tokenizer.json"].parent, local_files_only=True)


@pytest.fixture
def template(inputs):
    return inputs["qwen3.jinja"].read_text()


def pytest_runtest_logreport(report):
    if report.when == "call" or report.failed or report.skipped:
        RESULTS.append({"test": report.nodeid, "outcome": report.outcome, "phase": report.when})


def pytest_sessionfinish(session, exitstatus):
    if any(result["outcome"] == "skipped" for result in RESULTS):
        session.exitstatus = 1
    report = {
        "schema_version": 1,
        "qualification": "real Prelude tokenizer + patched Qwen template + real TRL CPU collator",
        "passed": session.exitstatus == 0,
        "scientific_model_evidence": False,
        "gpu_training_qualified": False,
        "historical_container_reproduced": False,
        "packing_qualified": False,
        "python": sys.version.split()[0],
        "versions": {package: version(package) for package in ("torch", "trl", "transformers", "tokenizers", "datasets", "accelerate")},
        "inputs_manifest": json.loads((ROOT / "qualification/inputs.json").read_text()),
        "consumer_code_digest": bytes_digest((ROOT / "src/prelude_hub/consumer.py").read_bytes()),
        "environment_lock_digest": bytes_digest((ROOT / "qualification/uv.lock").read_bytes()),
        "tests": RESULTS,
    }
    output = ROOT / ".hub/prelude-consumer-qualification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report["artifact"] = ArtifactStore(ROOT / ".hub/consumer-evidence").put(
        "consumer_qualification", {"report": report, "simulation": True}
    )
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nConsumer evidence: {output}")
